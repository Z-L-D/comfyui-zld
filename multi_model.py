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
from .guidance_utils import ranged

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
        if not (ranged(model_options) or self.start <= pos_frac < self.end + 1e-9):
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


# ----------------------------------------------------------------------------
# Divide-and-Denoise
# ----------------------------------------------------------------------------

def _site_energy(d):
    """[B, C, *sites] -> [*sites] squared norm over batch and channels."""
    return d.float().pow(2).sum(dim=(0, 1))


def _blur(u, k):
    if k <= 1:
        return u
    import torch.nn.functional as F
    if u.ndim >= 2:
        sh = u.shape
        h = u.reshape(-1, 1, sh[-2], sh[-1])
        h = F.avg_pool2d(F.pad(h, (k // 2,) * 4, mode="replicate"), k, stride=1)
        return h.reshape(sh)
    h = u.reshape(1, 1, -1)
    return F.avg_pool1d(F.pad(h, (k // 2, k // 2), mode="replicate"), k, stride=1).reshape(u.shape)


def fair_allocation(Q_prev, U, beta, fair, fictitious, iters=100):
    """
    Divide-and-Denoise allocation step (Thm 3.1), proportional fairness.
    Q_prev [P, m] (P = n players + 1 fictitious if used), U [n, m] utilities (rows sum to 1).
    Q_ij  ~  Q_prev_ij * exp(lambda_i u_ij + u_ij / beta), normalised over players at each site j.
    lambda >= 0 maximises the concave dual  sum_i lambda_i / n - sum_j log Z_j(lambda).
    """
    n, m = U.shape
    Uf = torch.cat([U, torch.full((1, m), 1.0 / m, device=U.device, dtype=U.dtype)]) if fictitious else U
    logp = torch.log(Q_prev.clamp_min(1e-30))
    lam = torch.zeros(n, device=U.device, dtype=U.dtype)

    def alloc(lam):
        e = logp + Uf / beta
        e[:n] = e[:n] + lam[:, None] * U
        return torch.softmax(e, dim=0)

    if fair:
        lr = 1.0 / U.pow(2).sum(1).clamp_min(1e-12)       # safe step (dual curvature <= sum_j u_ij^2)
        for _ in range(iters):
            Q = alloc(lam)
            got = (Q[:n] * U).sum(1)
            g = 1.0 / n - got
            if float(g.clamp_min(0).max()) < 1e-4 / n:
                break
            lam = (lam + lr * g).clamp_min(0)
    return alloc(lam), lam


class DivideDenoiseGuider(MultiModelGuider):
    """
    Several prompts (and optionally several models sharing the latent space) split
    the canvas between them at every step. Each player's utility for a site is its
    share of that player's guidance energy |c_i - u_i|^2 (score-based utility); the
    allocation Q is a per-site softmax over players with the previous step's Q as
    prior and a proportional-fairness dual variable. The step's x0 is
        x0 = sum_i Q_i * x0_i + Q_fict * mean_i(x0_i)
    """

    def __init__(self, model_patcher, players, beta, fair, fictitious, blur, division_end):
        super().__init__(model_patcher)
        self.players = players            # [(kind, key)]: ("main", cond key) or ("extra", extra name)
        self.beta, self.fair, self.fictitious = beta, fair, fictitious
        self.blur, self.division_end = int(blur), division_end
        self.Q = None
        self.last_sigma = None

    def on_start(self, sigmas):
        self.Q = None
        self.last_sigma = None

    def _main_cond(self, key, x, timestep, mo, u):
        c = self._one(self.inner_model, self.conds.get(key), x, timestep, mo)
        return c if u is None else u + (c - u) * self.cfg, c

    def predict_noise(self, x, timestep, model_options={}, seed=None):
        s = _sig(timestep)
        if self.last_sigma is not None and s > self.last_sigma + 1e-6:
            self.Q = None
        self.last_sigma = s
        mo = no_prefix_cache(model_options)
        self._activate_main()
        neg = self.conds.get("negative")
        u_main = self._one(self.inner_model, neg, x, timestep, mo) if neg is not None and self.cfg != 1.0 else None
        guided, energy = [], []
        for kind, key in self.players:
            if kind == "main":
                g, c = self._main_cond(key, x, timestep, mo, u_main)
                d = c - u_main if u_main is not None else c - x
            else:
                c, u = self.extra_branches(key, x, timestep, model_options)
                g = self.combine(c, u, self._x[key].cfg)
                d = c - u if u is not None else c - x
                self._activate_main()
            guided.append(g)
            energy.append(d)
        shapes = latent_shapes_of(self)
        gp = [split(g, shapes) for g in guided]
        dp = [split(d, shapes)[0] for d in energy]
        site_shape = gp[0][0].shape[2:]
        m = 1
        for v in site_shape:
            m *= v
        U = []
        for d in dp:
            e = _blur(_site_energy(d), self.blur).reshape(-1).clamp_min(0)
            U.append(e / e.sum().clamp_min(1e-12))
        U = torch.stack(U)
        n = len(self.players)
        P = n + (1 if self.fictitious else 0)
        step, total, _ = schedule_position(timestep, model_options)
        frac = step / total if step is not None else 0.0
        if self.Q is None or self.Q.shape != (P, m):
            self.Q = torch.full((P, m), 1.0 / P, device=U.device, dtype=U.dtype)
        if frac <= self.division_end + 1e-9:
            self.Q, lam = fair_allocation(self.Q, U, self.beta, self.fair, self.fictitious)
        Q = self.Q.reshape(P, 1, 1, *site_shape).to(gp[0][0].dtype)
        main = sum(Q[i] * gp[i][0] for i in range(n))
        mean = sum(g[0] for g in gp) / n
        if self.fictitious:
            main = main + Q[n] * mean
        parts = [main] + [sum(g[j] for g in gp) / n for j in range(1, len(gp[0]))]
        return join(parts, guided[0], shapes)


# ----------------------------------------------------------------------------
# Heterogeneous experts (HDD)
# ----------------------------------------------------------------------------

def _hdd_scale(t):
    """Paper Eq. 30 velocity scale for experts converted from a cosine-schedule eps model."""
    return 0.88 if t > 0.85 else (0.93 if t > 0.6 else 0.96)


class HeterogeneousExpertGuider(MultiModelGuider):
    """
    Heterogeneous Decentralized Diffusion (arXiv 2603.06741), inference side: a
    flow-matching run that hands the low-noise steps to an expert of any
    parameterisation (eps / v-prediction / flow) that shares the latent space.
    The flow state x = (1 - s) x0 + s eps is converted for the expert:
        eps / v experts:  sigma_e = s / max(1 - s, 0.01),  x_e = x / max(1 - s, 0.01)
        flow experts:     sigma_e = s,                       x_e = x
    and the expert's x0 is clamped to +-clamp and blended in by the schedule.
    """

    def __init__(self, model_patcher, switch_sigma, mode, weight, clamp, velocity_scale):
        super().__init__(model_patcher)
        self.tau, self.mode, self.w = switch_sigma, mode, weight
        self.clamp, self.vscale = clamp, velocity_scale
        self.calls = [0, 0]

    def on_start(self, sigmas):
        import comfy.model_sampling as MS
        e = self._x["expert"]
        ms = e.model.model_sampling
        self.e_flow = isinstance(ms, MS.CONST)
        self.e_min, self.e_max = float(ms.sigma_min), float(ms.sigma_max)
        lm, le = self.model_patcher.model.latent_format, e.model.latent_format
        self.same_fmt = type(lm) is type(le) and getattr(lm, "scale_factor", 1) == getattr(le, "scale_factor", 1) \
            and getattr(lm, "shift_factor", 0) == getattr(le, "shift_factor", 0)
        if getattr(lm, "latent_channels", None) != getattr(le, "latent_channels", None):
            raise ValueError(f"Heterogeneous experts: latent channels differ ({getattr(lm, 'latent_channels', '?')} vs "
                             f"{getattr(le, 'latent_channels', '?')}); the two models must share a VAE latent space.")
        self.calls = [0, 0]

    def on_end(self):
        print(f"{LOG}[HDD] main model {self.calls[0]} steps, expert {self.calls[1]} steps "
              f"({'flow' if self.e_flow else 'eps/v'} expert)")

    def _to_e(self, y):
        if self.same_fmt:
            return y
        return self._x["expert"].model.process_latent_in(self.model_patcher.model.process_latent_out(y))

    def _from_e(self, y):
        if self.same_fmt:
            return y
        return self.model_patcher.model.process_latent_in(self._x["expert"].model.process_latent_out(y))

    def expert_x0(self, x, timestep, model_options):
        s = _sig(timestep)
        c0 = self._to_e(torch.zeros_like(x[:1]))
        xe = self._to_e(x) - s * c0                    # affine format change applied to the signal part only
        if self.e_flow:
            se = s
        else:
            a = max(1.0 - s, 0.01)
            se = s / a
            xe = xe / a
        se_c = min(max(se, self.e_min), self.e_max)
        x0e = self.extra_guided("expert", xe, timestep * 0 + se_c, model_options)
        x0 = self._from_e(x0e).clamp(-self.clamp, self.clamp)
        if self.vscale and not self.e_flow and s > 0:
            v = (x - x0) / s
            x0 = x - s * (v * _hdd_scale(s))
        return x0

    def predict_noise(self, x, timestep, model_options={}, seed=None):
        s = _sig(timestep)
        w = 0.0
        if s <= self.tau + 1e-9:
            w = 1.0 if self.mode == "switch" else self.w
        if w >= 1.0:
            self.calls[1] += 1
            return self.expert_x0(x, timestep, model_options)
        out = self.main_guided(x, timestep, no_prefix_cache(model_options), seed)
        self.calls[0] += 1
        if w <= 0.0:
            return out
        self.calls[1] += 1
        return (1.0 - w) * out + w * self.expert_x0(x, timestep, model_options)


# ----------------------------------------------------------------------------
# Speculative drafting (small model drafts, large model checks)
# ----------------------------------------------------------------------------

class SpeculativeDraftGuider(MultiModelGuider):
    """
    The small model drafts a block of L Euler steps; the large model is called once, at the
    block's end point x_e, and its velocity is compared with the small model's there:
        err = |v_L(x_e) - v_S(x_e)| / |v_L(x_e)|
    err <= tolerance: the block is accepted and the next step is taken with the large
    model's prediction (so that call is used); L grows by 1 up to max_block.
    err >  tolerance: the block is thrown away, one large-model step is taken from the
    block start, and L is halved.
    The first `large_fraction` of the steps always run on the large model (layout).
    Approximate, like Draft-and-Target Sampling (arXiv 2603.13438), but it saves large-model
    calls rather than relying on batched verification.
    """

    def __init__(self, model_patcher, block, max_block, tolerance, large_fraction):
        super().__init__(model_patcher)
        self.block, self.max_block = int(block), int(max_block)
        self.tol = float(tolerance)
        self.large_fraction = large_fraction

    def inner_sample(self, noise, latent_image, device, sampler, sigmas, denoise_mask, callback, disable_pbar, seed,
                     latent_shapes=None):
        from .edit_guiders import _OwnLoop
        return super().inner_sample(noise, latent_image, device, _OwnLoop(self._loop_noise), sigmas, denoise_mask,
                                    callback, disable_pbar, seed, latent_shapes=latent_shapes)

    def _loop_noise(self, model_wrap, sigmas, extra_args, callback, noise, latent):
        ms = self.inner_model.model_sampling
        x = ms.noise_scaling(sigmas[0], noise, latent, True)
        return self._loop(sigmas, extra_args, callback, x)

    def _big(self, x, s, mo, seed):
        return self.main_guided(x, s, mo, seed)

    def _small(self, x, s, mo):
        return self.extra_guided("draft", x, s, mo)

    def _loop(self, sigmas, extra_args, callback, x):
        mo = no_prefix_cache(extra_args.get("model_options", {}))
        seed = extra_args.get("seed", None)
        n = len(sigmas) - 1
        s_in = x.new_ones([x.shape[0]])
        L = max(1, self.block)
        n_large = int(math.ceil(n * self.large_fraction))
        big_calls = small_calls = accepted = rejected = 0
        i = 0

        def step(x, x0, a, b):
            return x0 if float(sigmas[b]) == 0 else x + (float(sigmas[b]) - float(sigmas[a])) * (x - x0) / float(sigmas[a])

        while i < n:
            if i < n_large or L <= 0 or i + 1 >= n:
                x0 = self._big(x, sigmas[i] * s_in, mo, seed)
                big_calls += 1
                if callback is not None:
                    callback(i, x0, x, n)
                x = step(x, x0, i, i + 1)
                i += 1
                continue
            j = min(n - 1, i + L)               # leave the final step to the large model
            xd = x
            for k in range(i, j):
                x0s = self._small(xd, sigmas[k] * s_in, mo)
                small_calls += 1
                xd = step(xd, x0s, k, k + 1)
            se = sigmas[j] * s_in
            x0_big = self._big(xd, se, mo, seed)
            x0_small = self._small(xd, se, mo)
            big_calls += 1
            small_calls += 1
            vb = (xd - x0_big) / float(sigmas[j])
            vs = (xd - x0_small) / float(sigmas[j])
            err = float((vb - vs).float().norm() / vb.float().norm().clamp_min(1e-8))
            if err <= self.tol:
                accepted += j - i
                if callback is not None:
                    callback(j, x0_big, xd, n)
                x = step(xd, x0_big, j, j + 1)
                i = j + 1
                L = min(self.max_block, L + 1)
            else:
                rejected += j - i
                x0 = self._big(x, sigmas[i] * s_in, mo, seed)
                big_calls += 1
                if callback is not None:
                    callback(i, x0, x, n)
                x = step(x, x0, i, i + 1)
                i += 1
                L = max(1, L // 2)
        print(f"{LOG}[Speculative] {n} steps: large model {big_calls} calls, small model {small_calls} calls; "
              f"{accepted} drafted steps accepted, {rejected} rejected")
        self.stats = {"big": big_calls, "small": small_calls, "accepted": accepted, "rejected": rejected}
        return x


# ----------------------------------------------------------------------------
# Late Activation (base model composes, tuned model refines)
# ----------------------------------------------------------------------------

def noise_level_t(model_sampling, sigma):
    """Flow time t in [0, 1] for a sigma: sigma itself for flow (CONST) models, timestep/1000-style otherwise."""
    import comfy.model_sampling as cms
    s = float(sigma)
    if isinstance(model_sampling, cms.CONST):
        return s
    try:
        ts = float(model_sampling.timestep(torch.tensor([s])).flatten()[0])
        n = len(getattr(model_sampling, "sigmas", [])) or 1000
        return min(max(ts / max(n - 1, 1), 0.0), 1.0)
    except Exception:
        return min(max(s, 0.0), 1.0)


def late_activation_alpha(t, tau, ramp):
    """Weight of the tuned model: 1 for t <= tau, 0 for t >= tau + ramp, linear in between."""
    if t <= tau + 1e-9:
        return 1.0
    if ramp <= 0 or t >= tau + ramp:
        return 0.0
    return 1.0 - (t - tau) / ramp


class LateActivationGuider(MultiModelGuider):
    """
    Late Activation (arXiv 2612.02142). The main model is the tuned one
    (RL-tuned checkpoint, or base + LoRA); the extra "base" model is the
    untuned one. Above noise level tau the base model's prediction is used,
    so each seed keeps the base model's composition and diversity; at and
    below tau the tuned model takes over from the base model's own state.
    With ramp > 0 the two x0 predictions are blended linearly over
    (tau, tau + ramp] (paper: a ramp from 0.93 to 0.99 lands next to tau 0.96).
    One model pass per step outside the ramp, so no extra cost.
    """

    def __init__(self, model_patcher, tau, ramp):
        super().__init__(model_patcher)
        self.tau = float(tau)
        self.ramp = float(ramp)

    def on_start(self, sigmas):
        ms = self.inner_model.model_sampling
        ts = [noise_level_t(ms, s) for s in sigmas[:-1].tolist()]
        al = [late_activation_alpha(t, self.tau, self.ramp) for t in ts]
        base_only = sum(1 for a in al if a <= 0)
        mixed = sum(1 for a in al if 0 < a < 1)
        self.counts = [0, 0]
        msg = f"{LOG}[LateActivation] tau {self.tau:.3f}: first {base_only} of {len(ts)} steps on the base model"
        if mixed:
            msg += f", {mixed} blended (ramp {self.ramp:.3f}, 2 model passes each)"
            if self._shared:
                msg += "; base and tuned share weights, so each blended step swaps the weight patches twice"
        print(msg)

    def predict_noise(self, x, timestep, model_options={}, seed=None):
        t = noise_level_t(self.inner_model.model_sampling, _sig(timestep))
        a = late_activation_alpha(t, self.tau, self.ramp)
        mo = no_prefix_cache(model_options)
        if a >= 1.0:
            self.counts[0] += 1
            return self.main_guided(x, timestep, mo, seed)
        self.counts[1] += 1
        base = self.extra_guided("base", x, timestep, mo)
        if a <= 0.0:
            return base
        self.counts[0] += 1
        tuned = self.main_guided(x, timestep, mo, seed)
        return base + a * (tuned - base)

    def on_end(self):
        print(f"{LOG}[LateActivation] model calls (guided): tuned {self.counts[0]}, base {self.counts[1]}")
