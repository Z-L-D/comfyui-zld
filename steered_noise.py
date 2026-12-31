# steered_noise.py
#
# Zero-call steered noise, after the noise-selection idea of DDCM / Foresight-DDCM
# (arXiv 2612.01787): when a sampler injects fresh noise, it does not have to take
# the first Gaussian draw. It can draw K candidates and keep the one that points
# where it wants the trajectory to go. Choosing needs only an inner product with a
# direction, so it costs no model call.
#
# The choice is made per latent site (per pixel / token, over its channel vector),
# independently. That matters: over a whole latent (hundreds of thousands of
# dimensions) the best of K random draws is almost exactly orthogonal to any given
# direction, so selecting whole tensors steers almost nothing. Per site, with C
# channels, the kept draw's projection on the direction is about sqrt(2 ln K) of a
# C-dimensional unit vector, which is a real push (C = 16, K = 64: about 0.7 of
# the draw's length). Sites stay independent, so the field stays spatially white.
# K = 1 is the plain draw exactly.
#
#   pick_toward(like, K, gen, direction)  draw that best follows `direction`
#   pick_diverse(like, K, gen, siblings)  draw least aligned with the noise already
#                                         given to siblings (copies of one particle)
#   SteeredNoiseSampler                   flow sampler with eta-controlled noise
#                                         injection whose noise is steered toward
#                                         the input latent (img2img fidelity) or a
#                                         reference latent

import math

import torch

import comfy.samplers

from .guidance_utils import split, join
from .sampler_wrappers import masked

LOG = "[ZLD][SteeredNoise]"


def _draws(like, K, gen):
    z = torch.randn((K,) + tuple(like.shape), generator=gen, dtype=torch.float32)
    return z.to(like.device)


def _select(z, score):
    """z [K, B, C, *sites], score [K, B, *sites] -> [B, C, *sites] taking the argmax per site."""
    idx = score.argmax(0)                                    # [B, *sites]
    idx = idx.unsqueeze(0).unsqueeze(2).expand(1, z.shape[1], z.shape[2], *z.shape[3:])
    return torch.gather(z, 0, idx)[0]


def _per_site(like):
    """[B, C, *sites] view (1-D latents such as audio [B, C, L] work too)."""
    return like if like.ndim >= 3 else like.unsqueeze(-1)


def pick_toward(like, K, gen, direction, sign=1.0, shapes=None):
    """Unit-Gaussian noise shaped like `like`, chosen per site from K draws by projection on `direction`.
    Packed AV latents ([B, 1, N] with `shapes`) are steered per modality."""
    if K <= 1 or direction is None:
        return torch.randn(like.shape, generator=gen, dtype=torch.float32).to(like.device, like.dtype)
    parts = split(like, shapes)
    if len(parts) > 1 or parts[0] is not like:
        dparts = split(direction, shapes)
        return join([pick_toward(p, K, gen, d, sign) for p, d in zip(parts, dparts)], like, shapes)
    d = _per_site(direction.float())
    z = _draws(_per_site(like), K, gen)
    dn = d / d.norm(dim=1, keepdim=True).clamp_min(1e-8)
    score = sign * (z * dn.unsqueeze(0)).sum(2)
    out = _select(z, score)
    # selection favours longer draws; rescale per sample so the injected noise keeps unit variance
    b = out.shape[0]
    out = out / out.reshape(b, -1).std(1).clamp_min(1e-6).view(b, *([1] * (out.ndim - 1)))
    return out.reshape(like.shape).to(like.dtype)


def pick_diverse(like, K, gen, siblings, shapes=None):
    """Noise least aligned (per site) with the sum of the siblings' noise; plain draw without siblings."""
    sib = [s for s in (siblings or []) if s is not None and s.shape == like.shape]
    if K <= 1 or not sib:
        return torch.randn(like.shape, generator=gen, dtype=torch.float32).to(like.device, like.dtype)
    ref = torch.stack([s.float() for s in sib]).sum(0)
    return pick_toward(like, K, gen, ref, sign=-1.0, shapes=shapes)


def projection_stats(eps, direction, shapes=None):
    """Mean per-site cosine between eps and direction (0 for plain noise); a diagnostic (first modality)."""
    e, d = _per_site(split(eps, shapes)[0].float()), _per_site(split(direction, shapes)[0].float())
    c = (e * d).sum(1) / (e.norm(dim=1) * d.norm(dim=1)).clamp_min(1e-8)
    return float(c.mean())


class SteeredNoiseSampler(comfy.samplers.Sampler):
    """
    Flow sampler (x_s = (1 - s) x0 + s eps). Each step:
        x0      = D(x, s)
        eps_hat = (x - (1 - s) x0) / s                     (the noise the state carries)
        eps'    = sqrt(1 - eta^2) eps_hat + eta z            (z: fresh unit noise)
        x'      = (1 - s') x0 + s' eps'
    eta = 0 is a deterministic (DDIM-style) flow step, equal to Euler. With K > 1 and a target, z is the
    per-site best of K draws toward (target - x0), so the injected noise nudges the next prediction toward
    the target at no extra model calls.
    """

    def __init__(self, eta=0.5, k=16, target="input latent", reference=None, start=0.0, end=0.8,
                 audio="steer"):
        self.eta = float(eta)
        self.K = int(k)
        self.target = target
        self.reference = reference
        self.start, self.end = float(start), float(end)
        self.audio = audio

    def sample(self, model_wrap, sigmas, extra_args, callback, noise, latent_image=None, denoise_mask=None,
               disable_pbar=False):
        ms = model_wrap.inner_model.model_sampling
        shapes = getattr(model_wrap.inner_model, "latent_shapes", None)
        seed = int(extra_args.get("seed", 0) or 0)
        gen = torch.Generator(device="cpu").manual_seed(seed + 4242)
        lat = latent_image if latent_image is not None else torch.zeros_like(noise)
        x = ms.noise_scaling(sigmas[0], noise, lat, self.max_denoise(model_wrap, sigmas))
        model_wrap = masked(model_wrap, sigmas, noise, latent_image, denoise_mask)
        tgt = None
        if self.target == "input latent" and latent_image is not None:
            tgt = latent_image
        elif self.target == "reference latent" and self.reference is not None:
            ref = model_wrap.inner_model.process_latent_in(self.reference.to(x.device, torch.float32))
            parts = split(x, shapes)
            if tuple(ref.shape) != tuple(parts[0].shape):
                raise ValueError(f"{LOG} reference latent {tuple(ref.shape)} does not match the video/image latent "
                                 f"{tuple(parts[0].shape)}")
            tgt = join([ref] + list(split(lat, shapes)[1:]), x, shapes)
        if self.K > 1 and tgt is None:
            print(f"{LOG} no target ({self.target}); the injected noise is a plain draw")
        n = len(sigmas) - 1
        s_in = x.new_ones([x.shape[0]])
        cos_log = []
        for i in range(n):
            s, s1 = float(sigmas[i]), float(sigmas[i + 1])
            x0 = model_wrap(x, sigmas[i] * s_in, **extra_args)
            if callback is not None:
                callback(i, x0, x, n)
            if s1 <= 0:
                x = x0
                break
            eps_hat = (x - (1.0 - s) * x0) / max(s, 1e-8)
            frac = i / max(1, n - 1)
            eta = self.eta
            if eta <= 0:
                x = (1.0 - s1) * x0 + s1 * eps_hat
                continue
            steer = self.K > 1 and tgt is not None and self.start <= frac <= self.end
            if steer:
                d = tgt - x0
                if self.audio == "plain" and shapes is not None and len(shapes) > 1:
                    dp = split(d, shapes)
                    d = join([dp[0]] + [torch.zeros_like(t) for t in dp[1:]], d, shapes)
                z = pick_toward(x, self.K, gen, d, shapes=shapes)
                cos_log.append(projection_stats(z, d, shapes))
            else:
                z = torch.randn(x.shape, generator=gen, dtype=torch.float32).to(x.device, x.dtype)
            e2 = math.sqrt(max(0.0, 1.0 - eta * eta)) * eps_hat + eta * z
            x = (1.0 - s1) * x0 + s1 * e2
        if cos_log:
            print(f"{LOG} steered {len(cos_log)} of {n} steps (K={self.K}, eta={self.eta}); mean per-site cosine "
                  f"of the injected noise with the target direction {sum(cos_log) / len(cos_log):.3f} (plain noise: 0)")
        return x
