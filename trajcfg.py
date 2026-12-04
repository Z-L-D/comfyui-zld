# trajcfg.py
#
# TrajCFG: token-wise classifier-free guidance from denoising-trajectory feedback.
# Liu et al., "TrajCFG: Token-Wise Classifier-Free Guidance via Denoising
# Trajectory Feedback", arXiv 2610.14153. Official code: github.com/jyliu-98/TrajCFG
#
# Per latent site p (one channel vector of the latent), at step k >= 2:
#   q_k,p   = cos(v_{k-2,p}, v_{k-1,p})                         Eq. 6-7
#   g(q)    = s_min + (s_max - s_min) * clip((1 - q)/(1 - rho_lo), 0, 1)   Eq. 8
#   s_k,p   = 0.8 g(q_adjacent) + 0.2 g(q_stride2_normalised)   Eq. 11, A.1.3
#   x0_k    = x0_uncond + s_k,p (x0_cond - x0_uncond)            Eq. 10
# v_j is the guided velocity actually handed to the solver at step j. Steps 0
# and 1 use the base cfg to seed the history. No extra model calls.
#
# ComfyUI notes
#   * Guidance is combined in x0 space (what a guider returns). For flow models
#     v = (x - x0)/sigma is affine in x0, so the per-token mix is identical in
#     velocity space, which is what the paper uses.
#   * History is recorded once per sampler step (the call at sigmas[k]), so
#     multi-call samplers (Heun, RF-Solver-2, SA-RF rf_solver_2) see the same
#     feedback the paper's Euler loop would.
#   * NestedTensor AV latents (LTX-2, MiniMax H3) keep one history per modality,
#     as in the official LTX-2.3 script (separate video and audio guiders).

from collections import deque

import torch
import comfy.samplers

from .guidance_utils import (
    schedule_position, split, join, apply_post_cfg, latent_shapes_of,
    velocity_from_denoised, flatten_sites, site_cosine,
)
from .guidance_utils import ranged

LOG = "[TrajCFG]"


def trajcfg_scale_map(q, s_min, s_max, rho_lo):
    """Eq. 8: bounded linear map from historical cosine to guidance scale."""
    frac = ((1.0 - q) / max(1.0 - rho_lo, 1e-6)).clamp(0.0, 1.0)
    return s_min + (s_max - s_min) * frac


class TrajCFGGuiderImpl(comfy.samplers.CFGGuider):

    def __init__(self, model_patcher, cfg, s_min, s_max, rho_lo, long_weight=0.2,
                 start_step=2, log_every=1):
        super().__init__(model_patcher)
        self.cfg = cfg
        self.s_min = float(min(s_min, s_max))
        self.s_max = float(max(s_min, s_max))
        self.rho_lo = float(rho_lo)
        self.long_weight = float(long_weight)
        self.start_step = max(2, int(start_step))
        self.log_every = int(log_every)
        self._reset()

    # ---------------------------------------------------------------- state
    def _reset(self):
        self._vel = None            # list (per modality) of deque[[B, P, C]]
        self._sig = deque(maxlen=3)
        self._last_step = None
        self._fallback_step = -1    # used when ComfyUI gives no sample_sigmas
        self._scale_cache = {}      # step -> list of [B, 1, *sites] or None
        self._recorded_step = None  # Heun-type samplers evaluate sigmas[k+1] twice; keep the last one

    def _locate(self, timestep, model_options):
        step, total, boundary = schedule_position(timestep, model_options)
        if step is None:
            self._fallback_step += 1
            return self._fallback_step, None, True
        if self._last_step is not None and step < self._last_step:
            self._reset()  # new run (cached guider reused, or a new sigma chain)
        if step == 0 and boundary and self._last_step not in (None, 0):
            self._reset()
        return step, total, boundary

    # ---------------------------------------------------------------- scales
    def _scales_for_step(self, step, shapes):
        if step in self._scale_cache:
            return self._scale_cache[step]
        scales = None
        if (step >= self.start_step or getattr(self, '_ranged', False)) and self._vel is not None and len(self._vel[0]) >= 2:
            scales = []
            for m, hist in enumerate(self._vel):
                q_adj = site_cosine(hist[-2], hist[-1])
                s = trajcfg_scale_map(q_adj, self.s_min, self.s_max, self.rho_lo)
                if len(hist) == 3 and self.long_weight > 0.0 and len(self._sig) == 3:
                    q_long = site_cosine(hist[-3], hist[-1])
                    d_adj = abs(self._sig[-1] - self._sig[-2])
                    d_long = abs(self._sig[-1] - self._sig[-3])
                    if d_adj > 0.0 and d_long > 0.0:
                        q_long = torch.cos(torch.acos(q_long) * (d_adj / d_long)).clamp(-1.0, 1.0)
                    s_long = trajcfg_scale_map(q_long, self.s_min, self.s_max, self.rho_lo)
                    s = (1.0 - self.long_weight) * s + self.long_weight * s_long
                b = shapes[m][0]
                scales.append(s.reshape(b, 1, *shapes[m][2:]))
        self._scale_cache = {step: scales}
        return scales

    def _record(self, x, denoised, timestep, step):
        replace = (step == self._recorded_step)
        self._recorded_step = step
        shapes = latent_shapes_of(self)
        xs, ds = split(x, shapes), split(denoised, shapes)
        if self._vel is None or len(self._vel) != len(xs):
            self._vel = [deque(maxlen=3) for _ in xs]
        for m, (xm, dm) in enumerate(zip(xs, ds)):
            v = flatten_sites(velocity_from_denoised(xm, dm, timestep))
            if len(self._vel[m]) and self._vel[m][-1].shape != v.shape:
                self._vel[m].clear()
            elif replace and len(self._vel[m]):
                self._vel[m].pop()
            self._vel[m].append(v)
        if replace and len(self._sig):
            self._sig.pop()
        self._sig.append(float(timestep.detach().float().flatten()[0].cpu()) if isinstance(timestep, torch.Tensor) else float(timestep))

    # ---------------------------------------------------------------- main
    def predict_noise(self, x, timestep, model_options={}, seed=None):
        self._ranged = ranged(model_options)
        step, total, boundary = self._locate(timestep, model_options)
        self._last_step = step

        positive = self.conds.get("positive", None)
        negative = self.conds.get("negative", None)
        out = comfy.samplers.calc_cond_batch(self.inner_model, [positive, negative], x, timestep, model_options)
        cond_pred, uncond_pred = out[0], out[1]

        shapes = latent_shapes_of(self)
        cps, ups = split(cond_pred, shapes), split(uncond_pred, shapes)
        scales = self._scales_for_step(step, [c.shape for c in cps])
        parts = []
        for m, (c, u) in enumerate(zip(cps, ups)):
            s = self.cfg if scales is None else scales[m].to(device=c.device, dtype=c.dtype)
            parts.append(u + s * (c - u))
        denoised = join(parts, cond_pred, shapes)

        denoised = apply_post_cfg(self.inner_model, denoised, cond_pred, uncond_pred, positive, negative,
                                  self.cfg, x, timestep, model_options)

        if boundary:
            first = step != self._recorded_step
            self._record(x, denoised, timestep, step)
            if first and self.log_every > 0 and step % self.log_every == 0:
                if scales is None:
                    print(f"{LOG} step {step}{'/' + str(total) if total else ''}: base cfg {self.cfg:.2f} (seeding history)")
                else:
                    msg = []
                    for m, s in enumerate(scales):
                        name = ("video", "audio")[m] if len(scales) == 2 else f"m{m}"
                        msg.append(f"{name} mean {s.mean().item():.2f} [{s.min().item():.2f}, {s.max().item():.2f}]")
                    print(f"{LOG} step {step}{'/' + str(total) if total else ''}: " + " | ".join(msg))
        return denoised
