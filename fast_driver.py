# fast_driver.py
#
# Fast-Driver Sampler (FDS, arXiv 2612.41046, "A Favorable Regime Between ODE and SDE for Few-Step Diffusion Sampling",
# NeurIPS 2026) and the pair correction for SDE sampling of straightened flows (PAIRADD, arXiv 2612.40989).
#
# FDS: after a deterministic step, in the middle of the run (0.3 <= (k + 1) / N <= 0.7), add a small kick made from bounded,
# structured noise instead of Gaussian noise:
#     zeta = draws from the Lorenz attractor, centred and scaled to unit RMS over the tensor
#     u    = sqrt(1 / N) * tau0 * (1 - beta)^k * sigma_k * zeta,  then scaled down so that RMS(u) <= r * RMS(x)
#     r falls linearly from cap to cap / 2 over the window.   tau0 0.3, beta 0.01, cap 0.02 .. 0.09
#
# What the paper leaves open and what is done here: it says the three Lorenz coordinates are projected onto the latent and
# that the driver is shuffled, not how the triples are laid out. Its table of normalised maxima (2.92 for d = 4096) only fits
# many separate draws, so here ceil(d / 3) separate attractor states fill the flattened latent in order. The pool is
# collected from 1,000 trajectories side by side instead of one long one. Presets in the paper are for image models
# (DiT, EDM2, SD 1.5); nothing there covers video or audio.
#
# PAIRADD: a flow model trained on paired noise and data (reflow, optimal transport, most few-step distillations) has
# the wrong score when its velocity is converted the usual way, so SDE steps lose contrast. One extra velocity call at the
# negated starting noise gives a correction per scale band:
#     W+- = +-z + v(+-z, 0);  C_i = max(0, <P_i z, P_i (W+ - W-)> / 2);  D_i = max(mean ||P_i W||^2, C_i^2 / r_i)
#     b_i(t) = t C_i / (k^2 r_i + 2 k t C_i + t^2 D_i),   k = 1 - t = sigma
#     dy = [ v + eta^2 (t v - y + sum b_i P_i y) ] dt + eta sqrt(2 k) dW
# P_i are block-average (Haar) bands over height and width.

import math

import torch
import torch.nn.functional as F

LOG = "[ZLD][FastDriver]"
DRIVERS = ("shuffled Lorenz (paper)", "Lorenz in order", "tiled Gaussian", "Gaussian")
MODES = ("kick (FDS)", "SDE", "SDE + pair correction")
BACKBONES = ("dpmpp_2m", "euler")
_POOL = {}


def lorenz_pool(size=500_000, dt=0.005, burn=10_000, width=1000):
    """[size, 3] states of the Lorenz attractor (10, 28, 8/3), centred."""
    if size not in _POOL:
        g = torch.Generator().manual_seed(20)
        s = torch.randn(width, 3, generator=g, dtype=torch.float64) + torch.tensor([1.0, 1.0, 25.0], dtype=torch.float64)
        out = []
        for i in range(burn // 4 + math.ceil(size / width)):      # side by side, so each needs a shorter run-in
            x, y, z = s.unbind(1)
            s = s + dt * torch.stack([10 * (y - x), x * (28 - z) - y, x * y - 8 / 3 * z], 1)
            if i >= burn // 4:
                out.append(s)
        p = torch.stack(out, 1).reshape(-1, 3)[:size]             # trajectory by trajectory
        _POOL[size] = (p - p.mean(0)).float()
    return _POOL[size]


class Driver:
    """Noise tensors with zero mean and unit RMS per sample."""

    def __init__(self, kind=DRIVERS[0], seed=0, pool=500_000):
        self.kind, self.pool = kind, pool
        self.gen = torch.Generator().manual_seed((int(seed) + 0x10AE) % (1 << 63))
        self.pos = 0

    def __call__(self, like):
        B, d = like.shape[0], like[0].numel()
        n = -(-d // 3)
        if self.kind == "Gaussian":
            z = torch.randn(B, d, generator=self.gen)
        elif self.kind == "tiled Gaussian":
            z = torch.randn(B, 3, generator=self.gen).repeat(1, n)[:, :d]
        else:
            p = lorenz_pool(self.pool)
            if self.kind.startswith("shuffled"):
                idx = torch.randint(len(p), (B, n), generator=self.gen)
            else:
                idx = (torch.arange(B * n).view(B, n) + self.pos) % len(p)
                self.pos += B * n
            z = p[idx].reshape(B, -1)[:, :d]
        z = z - z.mean(1, keepdim=True)
        z = z / z.pow(2).mean(1, keepdim=True).sqrt().clamp_min(1e-8)
        return z.reshape(like.shape).to(like)


def rms(x):
    return x.float().pow(2).mean(dim=tuple(range(1, x.ndim)), keepdim=True).sqrt()


def kick(x, zeta, sigma, k, n, cap=0.06, tau=0.3, beta=0.01, start=0.3, end=0.7):
    """x after the kick of step k (0-based) of n, or None outside the window."""
    p = (k + 1) / n
    if not (start - 1e-9 <= p <= end + 1e-9):
        return None
    u = math.sqrt(1 / n) * tau * (1 - beta) ** k * sigma * zeta
    r = cap - 0.5 * cap * (p - start) / max(end - start, 1e-9)
    return x + u * (r * rms(x) / rms(u).clamp_min(1e-12)).clamp(max=1.0).to(u.dtype)


# --------------------------------------------------------------------------- pair correction

def _blocks(x, s):
    """Mean over s x s blocks of the last two axes, written back to every cell."""
    H, W = x.shape[-2:]
    y = F.avg_pool2d(x.reshape(-1, 1, H, W), (min(s, H), min(s, W)), ceil_mode=True, count_include_pad=False)
    return y.repeat_interleave(min(s, H), -2)[..., :H, :].repeat_interleave(min(s, W), -1)[..., :W].reshape(x.shape)


def bands(x):
    """Orthogonal scale bands that sum to x (finest first)."""
    v = x.float()
    if v.ndim == 3:
        v = v.unsqueeze(-2)
    out, cur, s = [], v, 2
    top = max(v.shape[-2:])
    while s < 2 * top:
        nxt = _blocks(v, s)
        out.append((cur - nxt).reshape(x.shape))
        cur, s = nxt, s * 2
    return out + [cur.reshape(x.shape)]


def band_ranks(x):
    """Number of free values per band, per sample."""
    H, W = (1, x.shape[-1]) if x.ndim == 3 else x.shape[-2:]
    rest = x[0].numel() // (H * W)
    n = [H * W]
    s = 2
    while s < 2 * max(H, W):
        n.append(-(-H // min(s, H)) * -(-W // min(s, W)))
        s *= 2
    return [rest * (a - b) for a, b in zip(n, n[1:])] + [rest * n[-1]]


class PairMoments:
    def __init__(self, z, v_plus, v_minus):
        wp, wm = z.float() + v_plus.float(), -z.float() + v_minus.float()
        dot = lambda a, b: (a * b).flatten(1).sum(1)
        self.r = band_ranks(z)
        self.C, self.D = [], []
        for zi, pi, mi, r in zip(bands(z), bands(wp), bands(wm), self.r):
            c = (0.5 * dot(zi, pi - mi)).clamp_min(0)
            self.C.append(c)
            self.D.append(torch.maximum(0.5 * (dot(pi, pi) + dot(mi, mi)), c * c / max(r, 1)))

    def term(self, y, t):
        k = 1 - t
        out = torch.zeros_like(y, dtype=torch.float32)
        for p, c, d, r in zip(bands(y), self.C, self.D, self.r):
            if r:
                b = t * c / (k * k * r + 2 * k * t * c + t * t * d).clamp_min(1e-12)
                out += b.view(-1, *[1] * (y.ndim - 1)) * p
        return out.to(y.dtype)

    def shares(self):
        """How much of each band is already decided by the noise (0 = independent pairs, 1 = fully tied)."""
        return [float((c / (r * d).clamp_min(1e-12).sqrt()).mean()) if r else 0.0 for c, d, r in zip(self.C, self.D, self.r)]


# --------------------------------------------------------------------------- samplers

def make_sampler(mode=MODES[0], backbone="dpmpp_2m", driver=DRIVERS[0], cap=0.06, tau=0.3, start=0.3, end=0.7, eta=1.0, seed=0, log_tag=""):
    import comfy.model_sampling
    import comfy.samplers
    from .guidance_utils import join, split

    @torch.no_grad()
    def sample(model, x, sigmas, extra_args=None, callback=None, disable=None):
        extra = extra_args or {}
        inner = model.inner_model
        base = inner.inner_model
        flow = isinstance(base.model_sampling, comfy.model_sampling.CONST)
        shapes = getattr(base, "latent_shapes", None) or getattr(inner, "latent_shapes", None)
        n = len(sigmas) - 1
        ones = x.new_ones([x.shape[0]])
        run_seed = seed if seed else (extra.get("seed") or 0)
        drv = Driver(driver, run_seed)
        sde = not mode.startswith("kick")
        if sde and not flow:
            raise ValueError(f"{LOG} the SDE modes are written for flow-matching models; use '{MODES[0]}' with this one.")
        S = lambda t: split(t, shapes)
        lam = lambda s: math.inf if s <= 0 else ((math.log(max(1 - s, 1e-12)) if flow else 0.0) - math.log(s))
        prev, h_last, kicks, pair, calls = None, None, [], None, 0
        for i in range(n):
            s, s1 = float(sigmas[i]), float(sigmas[i + 1])
            x0 = model(x, sigmas[i] * ones, **extra)
            calls += 1
            if callback is not None:
                callback({"x": x, "i": i, "sigma": sigmas[i], "sigma_hat": sigmas[i], "denoised": x0})
            if sde:
                if i == 0 and mode == MODES[2]:
                    if s < 0.999:
                        print(f"{LOG} the run does not start from pure noise, so the pair correction is off.")
                    else:
                        x0m = model(-x, sigmas[i] * ones, **extra)
                        calls += 1
                        pair = [PairMoments(z, a - z, b + z) for z, a, b in zip(S(x), S(x0), S(x0m))]
                t, d = 1 - s, s - s1
                parts = []
                for j, (y, q) in enumerate(zip(S(x), S(x0))):
                    v = (q - y) / max(s, 1e-8)
                    drift = v + eta ** 2 * (t * v - y + (pair[j].term(y, t) if pair else 0))
                    y = y + d * drift
                    if s1 > 0:
                        y = y + eta * math.sqrt(2 * s * d) * drv(y)
                    parts.append(y)
                x = join(parts, x, shapes)
                if s1 <= 0:
                    x = x0
                continue
            D = x0
            h = lam(s1) - lam(s)
            if backbone == "dpmpp_2m" and prev is not None and s1 > 0 and h_last and math.isfinite(h_last):
                D = x0 + (x0 - prev) * (h / (2 * h_last))
            x = x0 if s1 <= 0 else (s1 / s) * x + (1 - s1 / s) * D
            prev, h_last = x0, h
            if cap > 0 and s1 > 0:
                parts, hit = [], False
                for y in S(x):
                    k = kick(y, drv(y), s, i, n, cap, tau, start=start, end=end)
                    hit = hit or k is not None
                    if k is not None:
                        kicks.append(float((rms(k - y) / rms(y)).mean()))
                    parts.append(y if k is None else k)
                if hit:
                    x = join(parts, x, shapes)
        line = (f"{LOG} {mode}, {driver}: " + (f"{n} steps, eta {eta:g}" if sde else f"{len(kicks)} kicks in {n} steps, mean size "
                f"{100 * sum(kicks) / max(len(kicks), 1):.1f}% of the latent"))
        if pair:
            line += "; share tied to the noise per band " + ", ".join(f"{v:.2f}" for v in pair[0].shares())
        if not sde and cap > 0 and not kicks:
            line += " (too few steps for the window)"
        print(line)
        if log_tag:
            from . import runlog
            runlog.emit(log_tag, "FastDriverSampler", headline=line, compute_fraction=calls / max(n, 1),
                        metrics=dict(calls=calls, steps=n, kick=float(sum(kicks) / max(len(kicks), 1))),
                        settings=dict(mode=mode, backbone=backbone, driver=driver, cap=cap, tau=tau, start=start, end=end, eta=eta))
        return x
    return comfy.samplers.KSAMPLER(sample)


def drive(sampler, driver=DRIVERS[0], seed=0):
    """A copy of an ancestral or SDE sampler that draws its noise from `driver`."""
    import inspect

    import comfy.samplers
    from .guidance_utils import join, split
    from .sampler_wrappers import WrappedSampler

    class Driven(WrappedSampler):
        def sample(self, model_wrap, sigmas, extra_args, callback, noise, latent_image=None, denoise_mask=None, disable_pbar=False):
            args = (model_wrap, sigmas, extra_args, callback, noise, latent_image, denoise_mask, disable_pbar)
            fn = getattr(self.inner, "sampler_function", None)
            if fn is None or "noise_sampler" not in inspect.signature(fn).parameters:
                print(f"{LOG} the connected sampler draws no noise of its own (euler, dpmpp_2m, ...), so nothing changes. Use an ancestral, SDE or LCM sampler.")
                return self.inner.sample(*args)
            shapes = getattr(getattr(model_wrap, "inner_model", None), "latent_shapes", None)
            drv = Driver(driver, seed if seed else (extra_args.get("seed") or 0))
            like = noise
            self.draws = 0

            def noise_sampler(a, b):
                self.draws += 1
                return join([drv(p) for p in split(like, shapes)], like, shapes)
            k = comfy.samplers.KSAMPLER(fn, {**self.inner.extra_options, "noise_sampler": noise_sampler}, self.inner.inpaint_options)
            out = k.sample(*args)
            print(f"{LOG} {self.draws} noise draws from: {driver}")
            return out
    return Driven(sampler)
