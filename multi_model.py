# multi_model.py
#
# Guiders that use more than one diffusion model inside one sampling loop.
# All models must share a latent space (same VAE / latent format), e.g.
#   LTX-2 full + LTX-2 distilled, MOSS + FLUX.2 Klein, a base model + the same
#   model with a LoRA, H3 + an H3 finetune.
#
#   DeltaSamplingGuider   Delta Sampling (arXiv 2512.03056): carry what an
#                         adapter (LoRA / finetune) learned on an old base over
#                         to a new target model at inference time.
#   TRACKCalibrateGuider  TRACK (arXiv 2609.30096) offline step: run the large
#                         model and measure, per step, how far the small
#                         model's prediction is from it. Saves a profile.
#   TRACKRouterGuider     TRACK routing: the K steps where the small model
#                         agrees best are run by the small model.
#   HybridStitchGuider    HybridStitch (arXiv 2603.07815): large -> hybrid ->
#                         small stages; in the hybrid stage the large model's
#                         prediction is kept only on the tokens where the two
#                         models disagree most.
#
# The extra models are registered as additional models of the main patcher,
# so ComfyUI loads them together (partially, if VRAM is short) and every
# model call happens inside one ordinary sampling loop.

import json
import math
import os

import torch

import comfy.model_patcher
import comfy.sampler_helpers
import comfy.samplers

from .guidance_utils import schedule_position, split, join, latent_shapes_of, no_prefix_cache

LOG = "[ZLD]"


def _sig(t):
    return float(t.detach().float().flatten()[0]) if isinstance(t, torch.Tensor) else float(t)


class ExtraModel:
    def __init__(self, patcher, positive, negative, cfg):
        self.patcher = patcher
        self.original = {}
        if positive is not None:
            self.original["positive"] = comfy.sampler_helpers.convert_cond(positive)
        if negative is not None:
            self.original["negative"] = comfy.sampler_helpers.convert_cond(negative)
        self.cfg = cfg
        self.conds = None

    @property
    def model(self):
        return self.patcher.model


class MultiModelGuider(comfy.samplers.CFGGuider):
    """CFGGuider for the main model plus named extra models (patcher, conds, cfg)."""

    def __init__(self, model_patcher):
        super().__init__(model_patcher.clone())
        self.extras = {}

    def add_extra(self, name, patcher, positive, negative, cfg):
        """positive/negative None -> reuse the main guider's conds (set_conds must be called first)."""
        self.extras[name] = (patcher, positive, negative, cfg)

    def _build_extras(self):
        built = {}
        for name, (patcher, pos, neg, cfg) in self.extras.items():
            if pos is None:
                pos = self._main_raw.get("positive")
            if neg is None:
                neg = self._main_raw.get("negative")
            built[name] = ExtraModel(patcher, pos, neg, cfg if cfg is not None else self.cfg)
        return built

    def set_conds(self, positive, negative):
        self._main_raw = {"positive": positive, "negative": negative}
        super().set_conds(positive, negative)

    def outer_sample(self, noise, latent_image, sampler, sigmas, denoise_mask=None, callback=None,
                     disable_pbar=False, seed=None, latent_shapes=None):
        self._x = self._build_extras()
        uniq = []
        main_mod = self.model_patcher.model
        mods = [main_mod]
        for e in self._x.values():
            # patchers that share weights (base + LoRA clone) cannot be resident at the same time;
            # register one of them and swap the others in with _activate()
            if e.patcher.model in [m for m in mods]:
                continue
            uniq.append(e.patcher)
            mods.append(e.patcher.model)
        self._shared = {}
        for e in self._x.values():
            same = [o for o in self._x.values() if o.patcher.model is e.patcher.model and o.patcher is not e.patcher]
            if same or e.patcher.model is main_mod and e.patcher is not self.model_patcher:
                self._shared[id(e.patcher)] = True
        self._active = {}
        self.model_patcher.set_additional_models("zld_multi_model", uniq)
        return super().outer_sample(noise, latent_image, sampler, sigmas, denoise_mask, callback, disable_pbar,
                                    seed, latent_shapes=latent_shapes)

    def inner_sample(self, noise, latent_image, device, sampler, sigmas, denoise_mask, callback, disable_pbar, seed,
                     latent_shapes=None):
        lat = latent_image
        if lat is not None and torch.count_nonzero(lat) > 0:
            lat = self.model_patcher.model.process_latent_in(lat)
        for name, e in self._x.items():
            e.model.latent_shapes = latent_shapes
            conds = {k: [a.copy() for a in v] for k, v in e.original.items()}
            e.conds = comfy.samplers.process_conds(e.model, noise, conds, device, lat, denoise_mask, seed,
                                                   latent_shapes=latent_shapes)
            e.patcher.pre_run()
        self.on_start(sigmas)
        try:
            return super().inner_sample(noise, latent_image, device, sampler, sigmas, denoise_mask, callback,
                                        disable_pbar, seed, latent_shapes=latent_shapes)
        finally:
            for e in self._x.values():
                e.patcher.cleanup()
            self.on_end()

    # hooks for subclasses
    def on_start(self, sigmas):
        pass

    def on_end(self):
        pass

    def _activate(self, e):
        """Swap e's weight patches in when its weights are shared with another participating patcher."""
        if not self._shared.get(id(e.patcher)):
            return
        key = id(e.patcher.model)
        if self._active.get(key) is e.patcher:
            return
        import comfy.model_management
        comfy.model_management.load_models_gpu([e.patcher])
        self._active[key] = e.patcher

    def _extra_options(self, e, model_options):
        mo = comfy.model_patcher.create_model_options_clone(e.patcher.model_options)
        to = mo.setdefault("transformer_options", {})
        src = model_options.get("transformer_options", {})
        for k in ("sample_sigmas",):
            if k in src:
                to[k] = src[k]
        return no_prefix_cache(mo)

    def _one(self, model, cond, x, timestep, mo):
        return comfy.samplers.calc_cond_batch(model, [cond], x, timestep, mo)[0]

    def main_branches(self, x, timestep, model_options):
        """(cond x0, uncond x0 or None) of the main model, one call per cond."""
        self._activate_main()
        mo = no_prefix_cache(model_options)
        c = self._one(self.inner_model, self.conds.get("positive"), x, timestep, mo)
        neg = self.conds.get("negative")
        u = self._one(self.inner_model, neg, x, timestep, mo) if neg is not None and self.cfg != 1.0 else None
        return c, u

    def extra_branches(self, name, x, timestep, model_options, cond_key="positive"):
        e = self._x[name]
        self._activate(e)
        mo = self._extra_options(e, model_options)
        c = self._one(e.model, e.conds.get(cond_key), x, timestep, mo)
        neg = e.conds.get("negative")
        u = self._one(e.model, neg, x, timestep, mo) if neg is not None and e.cfg != 1.0 else None
        return c, u

    @staticmethod
    def combine(c, u, cfg):
        return c if u is None else u + (c - u) * cfg

    def _activate_main(self):
        key = id(self.model_patcher.model)
        if key in self._active and self._active[key] is not self.model_patcher:
            import comfy.model_management
            comfy.model_management.load_models_gpu([self.model_patcher])
            self._active[key] = self.model_patcher

    def main_guided(self, x, timestep, model_options, seed=None):
        self._activate_main()
        return super().predict_noise(x, timestep, model_options, seed)

    def extra_guided(self, name, x, timestep, model_options):
        e = self._x[name]
        c, u = self.extra_branches(name, x, timestep, model_options)
        return self.combine(c, u, e.cfg)


# ----------------------------------------------------------------------------
# Delta Sampling
# ----------------------------------------------------------------------------

def delta_lambda(frac, lam_max, lam_min, schedule):
    s = min(max(frac, 0.0), 1.0)
    if schedule == "constant":
        return lam_max
    if schedule == "linear":
        return lam_max - (lam_max - lam_min) * s
    return lam_min + 0.5 * (lam_max - lam_min) * (1.0 + math.cos(math.pi * s))


class DeltaSamplingGuider(MultiModelGuider):
    """
    eps^ = eps_T(c) + lambda (eps_A(c') - eps_base(c))           (paper Eq. 6)
    T = target model (this guider's model, normal CFG), A = adapted model
    (old base + LoRA / finetune), base = the old base without it. c' is the
    adapter's prompt (e.g. with its trigger word); defaults to c. The delta is
    taken between conditional predictions (delta_cfg off, 2 extra calls) or
    between CFG-guided predictions (delta_cfg on, 4 extra calls). In flow
    models eps, v and x0 are affine in each other at fixed (x, sigma) with the
    same coefficients, so the combination is applied to x0 directly.
    """

    def __init__(self, model_patcher, lam_max, lam_min, schedule, delta_cfg, start_percent, end_percent):
        super().__init__(model_patcher)
        self.lam_max, self.lam_min, self.schedule = lam_max, lam_min, schedule
        self.delta_cfg = delta_cfg
        self.start, self.end = start_percent, end_percent

    def predict_noise(self, x, timestep, model_options={}, seed=None):
        step, total, _ = schedule_position(timestep, model_options)
        frac = step / max(total - 1, 1) if step is not None else 0.0
        out = self.main_guided(x, timestep, no_prefix_cache(model_options), seed)
        pos_frac = step / total if step is not None else 0.0
        if not (self.start <= pos_frac < self.end + 1e-9):
            return out
        lam = delta_lambda(frac, self.lam_max, self.lam_min, self.schedule)
        if lam == 0.0:
            return out
        if self.delta_cfg:
            a = self.extra_guided("adapted", x, timestep, model_options)
            b = self.extra_guided("base", x, timestep, model_options)
        else:
            a = self.extra_branches("adapted", x, timestep, model_options)[0]
            b = self.extra_branches("base", x, timestep, model_options)[0]
        return out + lam * (a - b)


# ----------------------------------------------------------------------------
# TRACK
# ----------------------------------------------------------------------------

def profile_dir():
    try:
        import folder_paths
        d = os.path.join(folder_paths.get_output_directory(), "zld_track")
    except Exception:
        d = os.path.join(os.getcwd(), "zld_track")
    os.makedirs(d, exist_ok=True)
    return d


def profile_path(name):
    safe = "".join(ch for ch in name if ch.isalnum() or ch in "-_.") or "default"
    return os.path.join(profile_dir(), safe + ".json")


def load_profile(name):
    p = profile_path(name)
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)


def _velocity(x, x0, s):
    return (x.float() - x0.float()) / max(s, 1e-6)


class TRACKCalibrateGuider(MultiModelGuider):
    """
    Runs the large model as the real trajectory. At the first call of every
    step it also asks the small model for its guided prediction at the same x
    and records  r_k = |v_small - v_large| / |v_large|  (paper Eq. 3).
    Runs are averaged into the named profile (json in output/zld_track/),
    so calibrating on several prompts just means running this several times.
    """

    def __init__(self, model_patcher, profile_name, reset_profile):
        super().__init__(model_patcher)
        self.profile_name = profile_name
        self.reset_profile = reset_profile

    def on_start(self, sigmas):
        self.r = [None] * (len(sigmas) - 1)
        self.run_sigmas = [float(s) for s in sigmas]

    def predict_noise(self, x, timestep, model_options={}, seed=None):
        mo = no_prefix_cache(model_options)
        out = self.main_guided(x, timestep, mo, seed)
        step, total, first = schedule_position(timestep, model_options)
        if step is not None and first and self.r[step] is None:
            small = self.extra_guided("small", x, timestep, model_options)
            s = _sig(timestep)
            vl, vs = _velocity(x, out, s), _velocity(x, small, s)
            self.r[step] = float((vs - vl).norm() / vl.norm().clamp_min(1e-8))
        return out

    def on_end(self):
        if not any(v is not None for v in self.r):
            return
        prof = None if self.reset_profile else load_profile(self.profile_name)
        n = len(self.r)
        if prof is None or len(prof.get("q", [])) != n:
            prof = {"q": [0.0] * n, "runs": 0, "sigmas": self.run_sigmas}
        runs = prof["runs"]
        q = []
        for k in range(n):
            rk = self.r[k] if self.r[k] is not None else prof["q"][k]
            q.append((prof["q"][k] * runs + rk) / (runs + 1))
        prof["q"], prof["runs"] = q, runs + 1
        with open(profile_path(self.profile_name), "w") as f:
            json.dump(prof, f, indent=1)
        print(f"{LOG}[TRACK] profile '{self.profile_name}' updated ({prof['runs']} runs): "
              + " ".join(f"{v:.3f}" for v in q))


def route_steps(q, total, small_steps):
    """Indices (0..total-1) of the small_steps steps with the lowest disagreement."""
    if small_steps <= 0:
        return set()
    if q is None:
        # no profile: disagreement is highest at the first and last steps (paper Fig. 2), use the middle
        order = sorted(range(total), key=lambda k: abs((k + 0.5) / total - 0.55))
    else:
        if len(q) != total:
            # resample the profile over normalised step position
            qq = []
            for k in range(total):
                p = (k + 0.5) / total * len(q) - 0.5
                i0 = int(math.floor(max(0, min(len(q) - 1, p))))
                i1 = min(i0 + 1, len(q) - 1)
                w = min(max(p - i0, 0.0), 1.0)
                qq.append(q[i0] * (1 - w) + q[i1] * w)
            q = qq
        order = sorted(range(total), key=lambda k: q[k])
    return set(order[:min(small_steps, total)])


class TRACKRouterGuider(MultiModelGuider):
    def __init__(self, model_patcher, profile_name, small_steps, small_fraction):
        super().__init__(model_patcher)
        self.profile_name = profile_name
        self.small_steps = small_steps
        self.small_fraction = small_fraction

    def on_start(self, sigmas):
        total = len(sigmas) - 1
        prof = load_profile(self.profile_name) if self.profile_name else None
        k = self.small_steps if self.small_steps > 0 else int(round(self.small_fraction * total))
        self.small_set = route_steps(prof["q"] if prof else None, total, k)
        self.counts = [0, 0]
        src = f"profile '{self.profile_name}'" if prof else "no profile (middle steps)"
        print(f"{LOG}[TRACK] {len(self.small_set)}/{total} steps on the small model, {src}: "
              f"{sorted(self.small_set)}")

    def predict_noise(self, x, timestep, model_options={}, seed=None):
        step, total, _ = schedule_position(timestep, model_options)
        if step is not None and step in self.small_set:
            self.counts[1] += 1
            return self.extra_guided("small", x, timestep, model_options)
        self.counts[0] += 1
        return self.main_guided(x, timestep, no_prefix_cache(model_options), seed)

    def on_end(self):
        print(f"{LOG}[TRACK] model calls: large {self.counts[0]}, small {self.counts[1]}")


# ----------------------------------------------------------------------------
# HybridStitch
# ----------------------------------------------------------------------------

class HybridStitchGuider(MultiModelGuider):
    """
    Stage L: large model only.  Stage H: both models; the large model's x0 is
    kept on the top `rho` fraction of latent sites ranked by
        g(i) = mean_channels |x0_L(i) - x0_S(i)|
    and the small model's x0 is used elsewhere.  Stage S: small model only.
    Stage changes when the relative change of the guided x0 between steps
        D = |x0_k - x0_{k-1}| / |x0_k|
    drops below eta_hybrid (L -> H) and then eta_small (H -> S). Optional hard
    step limits (as fractions) make the switch points predictable.
    Note: the paper also skips the large model's compute on the unselected
    tokens with a sparse KV path; here the large model runs on the full
    latent in stage H, so the speedup comes from stage S.
    """

    def __init__(self, model_patcher, rho, eta_hybrid, eta_small, min_large_fraction, max_hybrid_fraction):
        super().__init__(model_patcher)
        self.rho = rho
        self.eta_h = eta_hybrid
        self.eta_s = eta_small
        self.min_large = min_large_fraction
        self.max_hybrid = max_hybrid_fraction

    def on_start(self, sigmas):
        self.stage = "L"
        self.prev_x0 = None
        self.prev_step = None
        self.D = None
        self.log = []

    def _site_mask(self, xl, xs, shapes):
        parts_l, parts_s = split(xl, shapes), split(xs, shapes)
        masks = []
        for pl, ps in zip(parts_l, parts_s):
            g = (pl.float() - ps.float()).abs().mean(1, keepdim=True)          # [B, 1, *sites]
            flat = g.reshape(g.shape[0], -1)
            k = max(1, int(round(self.rho * flat.shape[1])))
            thr = flat.topk(k, dim=1).values[:, -1:]
            m = (flat >= thr).float().reshape(g.shape)
            masks.append(m.expand_as(pl).to(pl.dtype))
        return join(masks, xl, shapes)

    def predict_noise(self, x, timestep, model_options={}, seed=None):
        step, total, first = schedule_position(timestep, model_options)
        frac = step / total if step is not None else 0.0
        if first and step is not None and step != self.prev_step:
            # decide the stage for this step from the last step's D
            if self.stage == "L" and frac >= self.min_large and self.D is not None and self.D < self.eta_h:
                self.stage = "H"
            elif self.stage == "H" and ((self.D is not None and self.D < self.eta_s) or frac >= self.max_hybrid):
                self.stage = "S"
            self.log.append(self.stage)
        mo = no_prefix_cache(model_options)
        if self.stage == "L":
            out = self.main_guided(x, timestep, mo, seed)
        elif self.stage == "S":
            out = self.extra_guided("small", x, timestep, model_options)
        else:
            xl = self.main_guided(x, timestep, mo, seed)
            xs = self.extra_guided("small", x, timestep, model_options)
            m = self._site_mask(xl, xs, latent_shapes_of(self))
            out = m * xl + (1 - m) * xs
        if first and step is not None and step != self.prev_step:
            if self.prev_x0 is not None and self.prev_x0.shape == out.shape:
                self.D = float((out.float() - self.prev_x0.float()).norm() / out.float().norm().clamp_min(1e-8))
            self.prev_x0 = out.detach()
            self.prev_step = step
        return out

    def on_end(self):
        print(f"{LOG}[HybridStitch] stages per step: {''.join(self.log)}")
