# memory_anchor.py
#
# Memory Anchor Canvas: MemAnchor's sampling-side half (arXiv 2612.40151). Earlier pictures of a place, moved into the new camera
# view, are noised to the current level and blended into the latent on the cells they cover, strongly at first and not at
# all after about the first tenth of the steps:
#     z <- (1 - l m) z + l m ((1 - s) c + s eps),   l = strength * ((s - s_hi) / (1 - s_hi))^gamma,  0 below s_hi = 0.952
#
# The paper fine-tunes Wan 2.1 1.3B with this in the loop, but also reports it on a model that was not trained for it:
# +0.9 dB on revisits, and up to +0.95 dB where the model has no good context frames. That untrained use is what this is.
# The strength s and the exponent are not given; 1 and 1 are used (gamma 1 is in its ablation).
#
# Cells count as covered when at least `min_cover` of their pixels are (0.95, from WorldGPT, arXiv 2612.41293).

import torch
import torch.nn.functional as F

from .guidance_utils import join, split
from .sampler_wrappers import GuiderProxy, WrappedSampler

LOG = "[ZLD][MemoryAnchor]"


def strength_at(sigma, strength=1.0, until=0.952, gamma=1.0):
    if sigma <= until:
        return 0.0
    return strength * ((sigma - until) / max(1 - until, 1e-9)) ** gamma


def cell_mask(mask, T, H, W, min_cover=0.95):
    """MASK [F, h, w] in pictures -> [1, 1, T, H, W] of 0 / 1 on the latent grid. Latent frame 0 is picture 0, the rest share the others evenly."""
    m = mask.reshape(-1, 1, *mask.shape[-2:]).float()
    m = F.adaptive_avg_pool2d(m, (H, W)) if m.shape[-2] >= H and m.shape[-1] >= W else F.interpolate(m, size=(H, W), mode="nearest")
    n = m.shape[0]
    if n != T:
        if n == 1 or T == 1:
            m = m[:1].expand(T, -1, -1, -1)
        elif n < T:
            m = m[torch.linspace(0, n - 1, T).round().long()]
        else:
            e = [1 + round(i * (n - 1) / (T - 1)) for i in range(T)]
            m = torch.stack([m[0]] + [m[a:max(b, a + 1)].mean(0) for a, b in zip(e[:-1], e[1:])])
    return (m >= min_cover).float().permute(1, 0, 2, 3)[None]


class MemoryAnchor(WrappedSampler):
    def __init__(self, inner, canvas, mask=None, strength=1.0, until=0.952, gamma=1.0, min_cover=0.95, noise_mode="fresh", seed=0):
        super().__init__(inner)
        self.canvas, self.mask, self.strength, self.until, self.gamma = canvas, mask, float(strength), float(until), float(gamma)
        self.min_cover, self.noise_mode, self.seed = float(min_cover), noise_mode, int(seed)
        self.used = 0

    def _prepare(self, base, like):
        c = self.canvas["samples"] if isinstance(self.canvas, dict) else self.canvas
        if getattr(c, "is_nested", False):
            c = c.tensors[0]
        c = c.float()
        if like.ndim == 5 and c.ndim == 4:
            c = c.unsqueeze(2)
        if c.shape[1] != like.shape[1] or c.shape[-2:] != like.shape[-2:]:
            raise ValueError(f"{LOG} the canvas latent is {tuple(c.shape)}, the run needs {tuple(like.shape)}. Encode it with this model's VAE at the same width and height.")
        fn = getattr(base, "process_latent_in", None)
        c = fn(c) if fn is not None else c
        T = like.shape[2] if like.ndim == 5 else 1
        m = None
        if like.ndim == 5 and c.shape[2] != T:
            print(f"{LOG} the canvas has {c.shape[2]} latent frames, the run {T}: the first {min(T, c.shape[2])} are used.")
            m = torch.zeros(1, 1, T, 1, 1)
            m[:, :, :c.shape[2]] = 1
            c = torch.cat([c[:, :, :T], c.new_zeros(*c.shape[:2], max(0, T - c.shape[2]), *c.shape[3:])], 2)
        cov = torch.ones(1, 1, T, *like.shape[-2:]) if self.mask is None else cell_mask(self.mask, T, *like.shape[-2:], self.min_cover)
        if m is not None:
            cov = cov * m
        if like.ndim == 4:
            cov = cov[:, :, 0]
        return c.to(like.device), cov.to(like.device)

    def sample(self, model_wrap, sigmas, extra_args, callback, noise, latent_image=None, denoise_mask=None, disable_pbar=False):
        base = getattr(model_wrap, "inner_model", None)
        shapes = getattr(base, "latent_shapes", None)
        ms = getattr(base, "model_sampling", None)
        first = split(noise, shapes)[0]
        c, m = self._prepare(base, first)
        gen = torch.Generator().manual_seed((self.seed or int(extra_args.get("seed") or 0)) + 77)
        flow = float(getattr(ms, "sigma_max", 1.0)) <= 1.0 + 1e-6
        self.used = 0

        def fn(g, x, sigma, model_options, seed):
            s = float(sigma.flatten()[0])
            level = s if flow else s / (1 + s * s) ** 0.5           # noise share of a variance-preserving model
            lam = strength_at(level, self.strength, self.until, self.gamma)
            i = int((sigmas - s).abs().argmin())
            if lam > 0 and abs(float(sigmas[i]) - s) <= 1e-4 * max(s, 1e-3):
                p = list(split(x, shapes))
                eps = first if self.noise_mode == "same as run" else torch.randn(first.shape, generator=gen)
                eps = eps.to(p[0])
                cs = ((1 - s) * c.to(p[0]) + s * eps) if flow else c.to(p[0]) + s * eps
                w = lam * m.to(p[0])
                p[0] = p[0] + w * (cs - p[0])
                new = join(p, x, shapes)
                self.used += 1
                if denoise_mask is None:
                    x.copy_(new)            # the sampler steps on from the blended latent, whatever its order
                else:                       # ComfyUI hands us a masked copy here: report an estimate that leads to the same step
                    s1 = float(sigmas[i + 1]) if i + 1 < len(sigmas) else 0.0
                    return g(new, sigma, model_options=model_options, seed=seed) + (new - x) * (s1 / max(s - s1, 1e-6))
            return g(x, sigma, model_options=model_options, seed=seed)
        out = self.inner.sample(GuiderProxy(model_wrap, fn), sigmas, extra_args, callback, noise, latent_image, denoise_mask, disable_pbar)
        n = len(sigmas) - 1
        print(f"{LOG} canvas covers {100 * float(m.mean()):.0f}% of the latent, blended in on {self.used} of {n} steps"
              + ("" if self.used else f": no step is above sigma {self.until:g}, lower 'until_sigma'"))
        return out
