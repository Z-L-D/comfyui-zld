# Uncertainty Splats (latent-splatting concept C6)
#
# Each token carries a covariance, not only a mean. Tweedie's second-order identity puts the posterior
# covariance of x0 given x_t at sigma^2 times the denoiser's Jacobian; two cheap per-token estimates:
#   history  the variance of each token's x0 prediction over the last few steps (no extra calls);
#   probe    |D(x + e) - D(x)|^2 for a small random e, a finite-difference Jacobian-vector product
#            (1 extra model call per step).
# The estimate is splatted with a Gaussian footprint and turned into a per-token noise gain
# w = (u / mean u)^(contrast / 2), clipped and renormalised so mean(w^2) = 1 per stream: the injected
# energy (and so the noise level) is unchanged on average, but confident tokens get less fresh noise
# and uncertain ones more. Applied to every stochastic sampler that takes a noise_sampler (ancestral,
# SDE, ER-SDE, ...).

import inspect

import torch
import torch.nn.functional as F

import comfy.samplers
import comfy.k_diffusion.sampling as kds

from .guidance_utils import split, join
from .sampler_wrappers import WrappedSampler, GuiderProxy

LOG = "[ZLD][UncertaintySplats]"


def _blur_sites(t, s):
    """Gaussian blur of [B, 1, *sites] over the last 1-2 site dims (std s sites)."""
    if s <= 0:
        return t
    import math
    r = max(1, int(math.ceil(2.5 * s)))
    k = torch.exp(-0.5 * (torch.arange(-r, r + 1, dtype=torch.float32, device=t.device) / s) ** 2)
    k = k / k.sum()
    shp = t.shape
    nd = min(2, t.ndim - 2)
    y = t.float()
    for d in range(1, nd + 1):
        ax = t.ndim - d
        n = y.shape[ax]
        rr = min(r, n - 1)
        if rr <= 0:
            continue
        kk = k[r - rr:r + rr + 1]
        kk = kk / kk.sum()
        y = y.movedim(ax, -1)
        s2 = y.shape
        y2 = y.reshape(-1, 1, n)
        y2 = F.conv1d(F.pad(y2, (rr, rr), mode="replicate"), kk.view(1, 1, -1))
        y = y2.reshape(s2).movedim(-1, ax)
    return y.reshape(shp)


def gains(u, contrast=1.0, footprint=1.0, lo=0.25, hi=2.5):
    """Per-token noise gain [B, 1, *sites] from uncertainty u [B, 1, *sites]; mean(w^2) = 1."""
    u = _blur_sites(u.float().clamp_min(0), footprint)
    dims = tuple(range(1, u.ndim))
    r = u / u.mean(dim=dims, keepdim=True).clamp_min(1e-12)
    w = r.clamp_min(1e-6) ** (0.5 * contrast)
    for _ in range(3):                                  # clip, renormalise energy, repeat
        w = w / w.pow(2).mean(dim=dims, keepdim=True).sqrt().clamp_min(1e-8)
        w = w.clamp(lo, hi)
    return w / w.pow(2).mean(dim=dims, keepdim=True).sqrt().clamp_min(1e-8)


class _State:
    def __init__(self, mode, history, probe_eps, shapes):
        self.mode, self.K, self.eps, self.shapes = mode, history, probe_eps, shapes
        self.hist = []
        self.u = None
        self.calls = self.probes = self.shaped = 0
        self.spread = []

    def record(self, guider, x, sigma, model_options, seed):
        x0 = guider(x, sigma, model_options, seed)
        self.calls += 1
        parts = [p.float() for p in split(x0, self.shapes)]
        if self.mode == "probe":
            s = float(sigma.flatten()[0])
            g = torch.Generator(device="cpu").manual_seed(1234 + self.calls)
            e = torch.randn(x.shape, generator=g, dtype=torch.float32).to(x.device, x.dtype) * (self.eps * s)
            x0p = guider(x + e, sigma, model_options, seed)
            self.probes += 1
            pp = [p.float() for p in split(x0p, self.shapes)]
            self.u = [(a - b).pow(2).mean(1, keepdim=True) for a, b in zip(pp, parts)]
        else:
            self.hist.append(parts)
            self.hist = self.hist[-self.K:]
            if len(self.hist) >= 2:
                self.u = [torch.stack([h[j] for h in self.hist]).var(0).mean(1, keepdim=True)
                          for j in range(len(parts))]
        return x0


class UncertaintySplatSampler(WrappedSampler):
    def __init__(self, inner, mode="history", history=3, probe_eps=0.1, contrast=1.0, footprint=1.0,
                 min_gain=0.25, max_gain=2.5):
        super().__init__(inner)
        self.mode, self.history, self.probe_eps = mode, int(history), float(probe_eps)
        self.contrast, self.footprint, self.lo, self.hi = contrast, footprint, min_gain, max_gain
        self.last = None

    def sample(self, model_wrap, sigmas, extra_args, callback, noise, latent_image=None, denoise_mask=None,
               disable_pbar=False):
        inner = self.inner
        fn = getattr(inner, "sampler_function", None)
        if not isinstance(inner, comfy.samplers.KSAMPLER) or fn is None or \
                "noise_sampler" not in inspect.signature(fn).parameters:
            print(f"{LOG} the wrapped sampler takes no noise_sampler (deterministic or custom); nothing to shape.")
            return inner.sample(model_wrap, sigmas, extra_args, callback, noise, latent_image, denoise_mask,
                                disable_pbar)
        shapes = getattr(model_wrap.inner_model, "latent_shapes", None)
        st = _State(self.mode, self.history, self.probe_eps, shapes)
        self.last = st
        proxy = GuiderProxy(model_wrap, st.record)
        seed = extra_args.get("seed", None)
        base = {}

        def noise_sampler(sigma, sigma_next):
            if "fn" not in base:
                base["fn"] = kds.default_noise_sampler(base["x"], seed=seed)
            z = base["fn"](sigma, sigma_next)
            if st.u is None:
                return z
            zp = split(z, shapes)
            out = []
            for j, p in enumerate(zp):
                w = gains(st.u[j], self.contrast, self.footprint, self.lo, self.hi).to(p.device, p.dtype)
                out.append(p * w)
                if j == 0:
                    st.spread.append(float(w.std()))
            st.shaped += 1
            return join(out, z, shapes)

        opts = dict(inner.extra_options)
        opts["noise_sampler"] = noise_sampler
        k = comfy.samplers.KSAMPLER(_bind_x(fn, base), opts, inner.inpaint_options)
        out = k.sample(proxy, sigmas, extra_args, callback, noise, latent_image, denoise_mask, disable_pbar)
        if st.shaped:
            sp = sum(st.spread) / len(st.spread)
            print(f"{LOG} shaped {st.shaped} noise draws ({self.mode}"
                  + (f", {st.probes} probe calls" if st.probes else "") + f"); mean gain spread {sp:.3f}")
        return out


def _bind_x(fn, base):
    """Wrap a k-diffusion sampler function so the noise sampler can see x's shape/device first."""
    def f(model, x, sigmas, *a, **kw):
        base["x"] = x
        return fn(model, x, sigmas, *a, **kw)
    f.__name__ = getattr(fn, "__name__", "sampler")
    return f
