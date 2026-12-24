# maxcd.py
#
# MaxCD: maximal-noise transitions where overlapping windows meet (arXiv 2612.34797, "Compositional Diffusion
# with Maximal-Noise Transitions for Long-Horizon Planning", ICLR 2027; official code MIT, panorama/maxcd_imagegen.py).
#
# When a long video or large picture is made from overlapping windows, the averaged prediction in an overlap is too smooth
# and a deterministic step carries that error on. MaxCD throws the predicted noise away there and draws a new one:
#
#     y(next) = signal * x0 + noise * (L z + H e_hat)          on overlaps, while t / T > gamma
#
# z is fresh noise, e_hat the predicted noise, L the low band |f| <= rho (radial, fraction of Nyquist, height and width
# axes) and H the rest, so fine detail keeps its original path. Paper: gamma 0.2, rho 0.25. No extra model calls.
#
# Differences from the paper: it treats DDIM / DDPM models and names flow matching as future work. Here the same rule is
# written for flow models (signal 1 - sigma, noise sigma), where t / T is taken as sigma. For models with the other
# parametrisation signal is 1, noise sigma, and t / T is the model's own timestep.

import torch
import torch.nn.functional as F

LOG = "[ZLD][MaxCD]"


def lowband(x, rho):
    """Radial low band |f| <= rho * Nyquist over the last two axes."""
    H, W = x.shape[-2:]
    fy = torch.fft.fftfreq(H, device=x.device)[:, None] * 2
    fx = torch.fft.rfftfreq(W, device=x.device)[None] * 2
    keep = ((fy ** 2 + fx ** 2).sqrt() <= rho).float()
    return torch.fft.irfft2(torch.fft.rfft2(x.float()) * keep, s=(H, W)).to(x.dtype)


def renoise_overlap(e_hat, mask, rho, gen):
    """e_hat with its low band replaced by fresh noise where mask (broadcastable, 0..1) is set."""
    z = torch.randn(e_hat.shape, generator=gen, dtype=torch.float32).to(e_hat)
    return e_hat + mask * lowband(z - e_hat, rho)


def coverage(starts_y, starts_x, th, tw, H, W, device=None):
    """1 where more than one tile covers a cell."""
    n = torch.zeros(H, W, device=device)
    for y in starts_y:
        for x in starts_x:
            n[y:y + th, x:x + tw] += 1
    return (n > 1).float()


def window_overlap(handler, base_model, video, model_options):
    """Frame coverage (> 1 window) of ComfyUI's context windows for this step, shaped to broadcast on `video`."""
    dim = handler.dim
    n = video.shape[dim]
    if n <= handler.context_length:
        return None
    count = torch.zeros(n)
    for w in handler.get_context_windows(base_model, video, model_options):
        for k in set(int(i) for i in w.index_list):
            count[k] += 1
    shape = [1] * video.ndim
    shape[dim] = n
    return (count > 1).float().reshape(shape).to(video.device)


def _fit_mask(mask, video):
    """MASK [T or 1, h, w] -> [1, 1, (T,) H, W] on the latent grid."""
    m = mask.reshape(-1, *mask.shape[-2:]).float()[:, None]
    m = F.interpolate(m, size=video.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
    if video.ndim == 5:
        T = video.shape[2]
        if m.shape[0] not in (1, T):
            m = m[torch.linspace(0, m.shape[0] - 1, T).round().long()]
        return m[None, None].to(video)
    return m[:1, None].to(video)


def make_sampler(rho=0.25, gamma=0.2, seed=0, mask=None):
    """Euler with MaxCD's transition on overlaps."""
    import comfy.model_sampling
    import comfy.samplers
    from .guidance_utils import join, split

    @torch.no_grad()
    def sample(model, x, sigmas, extra_args=None, callback=None, disable=None):
        extra = extra_args or {}
        opts = extra.get("model_options", {})
        guider = model.inner_model
        base = guider.inner_model
        ms = base.model_sampling
        flow = isinstance(ms, comfy.model_sampling.CONST)
        shapes = getattr(base, "latent_shapes", None) or getattr(guider, "latent_shapes", None)
        handler = opts.get("context_handler")
        gen = torch.Generator().manual_seed(int(seed))
        ones = x.new_ones([x.shape[0]])
        n, used, share = len(sigmas) - 1, 0, 0.0
        for i in range(n):
            s, s1 = sigmas[i], sigmas[i + 1]
            x0 = model(x, s * ones, **extra)
            if callback is not None:
                callback({"x": x, "i": i, "sigma": s, "sigma_hat": s, "denoised": x0})
            sig, sig1 = float(s), float(s1)
            a, a1 = (1 - sig, 1 - sig1) if flow else (1.0, 1.0)
            level = sig if flow else float(ms.timestep(s)) / max(float(getattr(ms, "num_timesteps", 1000)), 1.0)
            xp, op = split(x, shapes), split(x0, shapes)
            nxt = []
            for k, (p, q) in enumerate(zip(xp, op)):
                e = (p - a * q) / max(sig, 1e-8)
                if k == 0 and sig1 > 0 and level > gamma and p.ndim >= 4:
                    m = _fit_mask(mask, p) if mask is not None else (
                        window_overlap(handler, base, p, opts) if handler is not None and hasattr(handler, "get_context_windows") else None)
                    if m is not None and float(m.max()) > 0:
                        e = renoise_overlap(e, m, rho, gen)
                        used += 1
                        share = float(m.mean())
                nxt.append(a1 * q + sig1 * e)
            x = join(nxt, x, shapes)
        print(f"{LOG} new low-band noise on overlaps in {used} of {n} steps"
              + (f" ({100 * share:.0f}% of the {'frames' if mask is None else 'picture'})" if used else
                 ": no overlap found (connect a mask, or use a model with Context Windows)"))
        return x
    return comfy.samplers.KSAMPLER(sample)
