# vmg.py
#
# Variance-Matched Guidance (VMG, arXiv 2611.34801, "Guidance as Variance
# Matching"). The CFG scale w is chosen so that the variance of the guided
# x0 prediction over noised data matches the variance of the data itself:
#
#     D_w = D0 + w (D1 - D0)                       (D1 cond, D0 uncond)
#     Var_xt[D_w] = Var_x0[x0]                     (Eq. 17, trace of covariance)
#  -> a w^2 - 2 b w + c = 0  with                   (Eq. 18)
#     a = Var[D1 - D0]
#     b = Var[D0] - tr Cov(D0, D1)
#     c = Var[D0] - Var[x0]
#     w = (b + sqrt(b^2 - a c)) / a                 (Eq. 19, positive root)
#
# Algorithm 1: at every sampler noise level, noise a calibration set of real
# latents (x_t = noise_scaling(sigma, eps, x0)), evaluate both branches, and
# solve for w(sigma). A constant scale averages (a, b, c) over the levels
# (Eq. 21). No sampling, no metric sweeps; the paper's fits use a few hundred
# to a few thousand examples (SD3.5-M: std of w is 0.06 from 256 photos).
#
#   VMGCalibrationSampler  a SAMPLER that runs Algorithm 1 instead of sampling;
#                          the "latent" it is given is the calibration batch.
#   CFGSchedule            the fitted w(sigma) (+ constant); save/load JSON.
#   ScheduledCFGGuider     plain CFG whose scale follows a CFGSchedule.
#   apply_schedule         wraps any CFGGuider-based guider (EMAG, EMASync,
#                          TrajCFG ...) so its self.cfg follows the schedule.

import copy
import json
import math
import os

import torch

import comfy.samplers

from .guidance_utils import split, no_prefix_cache

LOG = "[ZLD][VMG]"


# ----------------------------------------------------------------------------
# schedule
# ----------------------------------------------------------------------------

def schedule_dir():
    try:
        import folder_paths
        d = os.path.join(folder_paths.get_output_directory(), "zld_vmg")
    except Exception:
        d = os.path.join(os.getcwd(), "zld_vmg")
    os.makedirs(d, exist_ok=True)
    return d


def schedule_path(name):
    safe = "".join(ch for ch in name if ch.isalnum() or ch in "-_.") or "default"
    return os.path.join(schedule_dir(), safe + ".json")


def solve_w(a, b, c):
    """Positive root of a w^2 - 2 b w + c = 0. (w, ok). When there is no real root, w = b / a (closest match)."""
    if a <= 1e-20:
        return 1.0, False
    disc = b * b - a * c
    if disc < 0:
        return b / a, False
    return (b + math.sqrt(disc)) / a, True


def negative_root(a, b, c):
    disc = b * b - a * c
    if a <= 1e-20 or disc < 0:
        return None
    return (b - math.sqrt(disc)) / a


class CFGSchedule:
    """w as a function of sigma, from calibration points (sigma descending)."""

    def __init__(self, sigmas, ws, w_const, coeffs=None, meta=None):
        self.sigmas = [float(s) for s in sigmas]
        self.ws = [float(w) for w in ws]
        self.w_const = float(w_const)
        self.coeffs = coeffs or []
        self.meta = meta or {}

    def at(self, sigma):
        """Interpolated w at sigma (linear in log sigma; clamped at the ends)."""
        s = float(sigma)
        xs, ys = self.sigmas, self.ws
        if not xs:
            return self.w_const
        if len(xs) == 1:
            return ys[0]
        if s >= xs[0]:
            return ys[0]
        if s <= xs[-1]:
            return ys[-1]
        for i in range(len(xs) - 1):
            hi, lo = xs[i], xs[i + 1]
            if lo <= s <= hi:
                if hi <= 0 or lo <= 0:
                    f = (hi - s) / max(hi - lo, 1e-12)
                else:
                    f = (math.log(hi) - math.log(max(s, 1e-12))) / max(math.log(hi) - math.log(lo), 1e-12)
                return ys[i] + f * (ys[i + 1] - ys[i])
        return ys[-1]

    def to_json(self):
        return {"sigmas": self.sigmas, "ws": self.ws, "w_const": self.w_const, "coeffs": self.coeffs,
                "meta": self.meta}

    @classmethod
    def from_json(cls, d):
        return cls(d["sigmas"], d["ws"], d["w_const"], d.get("coeffs"), d.get("meta"))

    def save(self, name):
        p = schedule_path(name)
        with open(p, "w") as f:
            json.dump(self.to_json(), f, indent=1)
        return p

    @classmethod
    def load(cls, name):
        p = schedule_path(name)
        if not os.path.exists(p):
            raise FileNotFoundError(f"{LOG} no saved schedule '{name}' at {p}. Run VMG Calibrate with this name first.")
        with open(p) as f:
            return cls.from_json(json.load(f))

    def report(self):
        lines = [f"VMG constant w = {self.w_const:.3f}"]
        if not (0.0 < self.w_const < 30.0) or any(not (0.0 < w < 50.0) for w in self.ws):
            lines.append("WARNING: some fitted scales are negative or very large. The fit is unreliable: use more (and real) "
                         "calibration images, captions that match them, and the same resolution/schedule you sample with. "
                         "cfg_min/cfg_max clamp the guider meanwhile.")
        if self.meta:
            lines.append("calibration: " + ", ".join(f"{k}={v}" for k, v in self.meta.items()))
        lines.append("sigma -> w(sigma)" + ("  [*] = no real root, used b/a" if any(not c.get("ok", True) for c in self.coeffs) else ""))
        for i, (s, w) in enumerate(zip(self.sigmas, self.ws)):
            ok = self.coeffs[i].get("ok", True) if i < len(self.coeffs) else True
            neg = self.coeffs[i].get("w_neg") if i < len(self.coeffs) else None
            lines.append(f"  {s:8.4f} -> {w:7.3f}" + ("" if ok else " [*]") + (f"   (negative root {neg:.3f})" if neg is not None else ""))
        return "\n".join(lines)


def shaped(sched, mode, multiplier, w_min, w_max):
    """A callable sigma -> cfg from a schedule and the guider options. f.hits_one: the cfg can reach 1.0."""
    def f(sigma):
        w = sched.at(sigma) if mode == "schedule" else sched.w_const
        return float(min(max(w * multiplier, w_min), w_max))
    pts = sched.ws if mode == "schedule" else [sched.w_const]
    vals = [float(min(max(w * multiplier, w_min), w_max)) for w in pts] or [1.0]
    f.hits_one = min(vals) <= 1.0 + 1e-6 and max(vals) > 1.0 + 1e-6
    return f


# ----------------------------------------------------------------------------
# calibration (Algorithm 1)
# ----------------------------------------------------------------------------

class _Moments:
    """Running per-dimension sums for the trace variances of Eq. 18."""

    def __init__(self):
        self.n = 0
        self.s0 = self.s1 = self.s00 = self.s11 = self.s01 = None

    def add(self, d0, d1):
        d0 = d0.detach().float().reshape(d0.shape[0], -1).cpu()
        d1 = d1.detach().float().reshape(d1.shape[0], -1).cpu()
        if self.s0 is None:
            z = torch.zeros(d0.shape[1], dtype=torch.float64)
            self.s0, self.s1, self.s00, self.s11, self.s01 = z.clone(), z.clone(), z.clone(), z.clone(), z.clone()
        d0, d1 = d0.double(), d1.double()
        self.n += d0.shape[0]
        self.s0 += d0.sum(0)
        self.s1 += d1.sum(0)
        self.s00 += (d0 * d0).sum(0)
        self.s11 += (d1 * d1).sum(0)
        self.s01 += (d0 * d1).sum(0)

    def stats(self):
        """Mean-over-dimensions (trace / dims) of Var[D0], Var[D1], Cov(D0, D1)."""
        n = max(self.n, 1)
        m0, m1 = self.s0 / n, self.s1 / n
        v0 = (self.s00 / n - m0 * m0).mean().item()
        v1 = (self.s11 / n - m1 * m1).mean().item()
        c01 = (self.s01 / n - m0 * m1).mean().item()
        return v0, v1, c01


def data_variance(x0):
    """Mean-over-dimensions variance of the calibration set over examples."""
    f = x0.detach().float().reshape(x0.shape[0], -1).double()
    return f.var(0, unbiased=False).mean().item()


class VMGCalibrationSampler(comfy.samplers.Sampler):
    """
    Runs Algorithm 1 inside the normal sampling call so ComfyUI loads the
    model and processes the conditioning as usual. The latent passed to the
    sampler is the calibration batch (B real latents); the output is that
    latent, unchanged. Results go to `self.result` (a CFGSchedule).
    """

    def __init__(self, noise_draws=1, batch_size=4, per_example_conds=None, seed=0, max_examples=0):
        self.noise_draws = max(1, int(noise_draws))
        self.batch_size = max(1, int(batch_size))
        self.per_example = per_example_conds      # list of raw CONDITIONING or None
        self.seed = int(seed)
        self.max_examples = int(max_examples)
        self.result = None

    def max_denoise(self, model_wrap, sigmas):
        return True

    def _branches(self, guider, x, sigma, model_options, cond_pos):
        neg = guider.conds.get("negative")
        mo = no_prefix_cache(model_options)
        batch1 = getattr(self, "_batch1", False)
        if batch1:
            d1 = comfy.samplers.calc_cond_batch(guider.inner_model, [cond_pos], x, sigma, mo)[0]
            d0 = comfy.samplers.calc_cond_batch(guider.inner_model, [neg], x, sigma, mo)[0]
        else:
            d1, d0 = comfy.samplers.calc_cond_batch(guider.inner_model, [cond_pos, neg], x, sigma, mo)
        return d0, d1

    def sample(self, model_wrap, sigmas, extra_args, callback, noise, latent_image=None, denoise_mask=None,
               disable_pbar=False):
        from .search import guider_of, process_cond
        from .h3 import is_h3_model
        guider = guider_of(model_wrap)
        if latent_image is None or torch.count_nonzero(latent_image) == 0:
            raise ValueError(f"{LOG} the calibration latent is empty. Feed VAE-encoded real images/videos "
                             "(a batch, ideally hundreds) into the sampler's latent input.")
        if guider.conds.get("negative") is None:
            raise ValueError(f"{LOG} needs a negative (unconditional) conditioning.")
        shapes = getattr(guider.inner_model, "latent_shapes", None)
        if shapes is not None and len(shapes) > 1:
            print(f"{LOG} multi-latent model (AV): variances are taken over all parts together.")
        self._batch1 = is_h3_model(guider.model_patcher)
        ms = guider.inner_model.model_sampling
        mo = extra_args.get("model_options", {})
        x0_all = latent_image
        n_ex = x0_all.shape[0]
        if self.max_examples > 0:
            n_ex = min(n_ex, self.max_examples)
        bs = 1 if (self._batch1 or self.per_example is not None) else self.batch_size
        pos_default = guider.conds.get("positive")
        conds = []
        if self.per_example is not None:
            if len(self.per_example) < n_ex:
                raise ValueError(f"{LOG} {n_ex} calibration latents but only {len(self.per_example)} captions.")
            for i in range(n_ex):
                conds.append(process_cond(guider, self.per_example[i], x0_all[i:i + 1], x0_all[i:i + 1],
                                          None, self.seed))
        x0_var = data_variance(x0_all[:n_ex])
        levels = [s for s in sigmas.tolist() if s > 0]
        gen = torch.Generator(device="cpu").manual_seed(self.seed)
        coeffs, ws = [], []
        total = len(levels) * self.noise_draws * math.ceil(n_ex / bs)
        done = 0
        import comfy.utils
        pbar = comfy.utils.ProgressBar(total)
        for k, s in enumerate(levels):
            mom = _Moments()
            sig = torch.tensor([s], device=x0_all.device, dtype=torch.float32)
            for r in range(self.noise_draws):
                for a in range(0, n_ex, bs):
                    x0 = x0_all[a:a + bs]
                    eps = torch.randn(x0.shape, generator=gen, dtype=torch.float32).to(x0.device, x0.dtype)
                    xt = ms.noise_scaling(sig.expand(x0.shape[0]).reshape(-1), eps, x0)
                    cp = conds[a] if conds else pos_default
                    d0, d1 = self._branches(guider, xt, sig.expand(x0.shape[0]), mo, cp)
                    mom.add(d0, d1)
                    done += 1
                    pbar.update_absolute(done, total)
            v0, v1, c01 = mom.stats()
            a_ = v1 + v0 - 2 * c01
            b_ = v0 - c01
            c_ = v0 - x0_var
            w, ok = solve_w(a_, b_, c_)
            coeffs.append({"a": a_, "b": b_, "c": c_, "ok": ok, "w_neg": negative_root(a_, b_, c_)})
            ws.append(w)
            print(f"{LOG} sigma {s:.4f}: a={a_:.4g} b={b_:.4g} c={c_:.4g} -> w={w:.3f}" + ("" if ok else " (no real root)"))
        ab = sum(c["a"] for c in coeffs) / len(coeffs)
        bb = sum(c["b"] for c in coeffs) / len(coeffs)
        cb = sum(c["c"] for c in coeffs) / len(coeffs)
        w_const, okc = solve_w(ab, bb, cb)
        meta = {"examples": n_ex, "noise_draws": self.noise_draws, "levels": len(levels),
                "captions": "per-example" if conds else "shared prompt", "data_var": round(x0_var, 6)}
        self.result = CFGSchedule(levels, ws, w_const, coeffs, meta)
        print(f"{LOG} constant w = {w_const:.3f}" + ("" if okc else " (no real root, used b/a)")
              + f" from {n_ex} examples x {self.noise_draws} draws x {len(levels)} levels")
        return latent_image


# ----------------------------------------------------------------------------
# guiders
# ----------------------------------------------------------------------------

def _sigma_of(timestep):
    return float(timestep.detach().float().flatten()[0]) if isinstance(timestep, torch.Tensor) else float(timestep)


class ScheduledCFGGuider(comfy.samplers.CFGGuider):
    """CFGGuider whose scale is cfg_fn(sigma) at every model call."""

    def __init__(self, model_patcher, cfg_fn, log_every=True):
        super().__init__(model_patcher)
        self.cfg_fn = cfg_fn
        self._seen = set()
        self._log = log_every

    def predict_noise(self, x, timestep, model_options={}, seed=None):
        s = _sigma_of(timestep)
        self.cfg = self.cfg_fn(s)
        if self._log and round(s, 5) not in self._seen:
            self._seen.add(round(s, 5))
            print(f"{LOG} sigma {s:.4f}: cfg {self.cfg:.3f}")
        if getattr(self.cfg_fn, "hits_one", False):
            # cfg 1 skips the uncond pass; switching the set of conds mid-run trips Qwen-Image 2.1's prefix cache
            model_options = no_prefix_cache(model_options)
        return super().predict_noise(x, timestep, model_options, seed)


def apply_schedule(guider, cfg_fn):
    """
    Shallow copy of a CFGGuider-based guider whose self.cfg is set from
    cfg_fn(sigma) before every predict_noise. Works for guiders that read
    self.cfg when they combine branches (CFGGuider, EMAG, EMASync, TrajCFG...).
    """
    g = copy.copy(guider)
    inner = type(guider).predict_noise

    def predict_noise(x, timestep, model_options={}, seed=None):
        g.cfg = cfg_fn(_sigma_of(timestep))
        if getattr(cfg_fn, "hits_one", False):
            model_options = no_prefix_cache(model_options)
        return inner(g, x, timestep, model_options, seed)

    g.predict_noise = predict_noise
    return g
