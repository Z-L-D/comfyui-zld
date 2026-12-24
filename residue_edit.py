# residue_edit.py
#
# Residue-Free Edit: FlowEdit with two add-ons for the usual leftovers of inversion-free editing.
#
# Loop (FlowEdit): starting from the source latent, per step
#     z_src = (1 - s) x + s eps,   z_tar = z + z_src - x,   dV = v(z_tar | target prompt) - v(z_src | source prompt)
#
# Dual-PAG (arXiv 2612.36471, no code released): inside the edited region
#     dV += M * (l_tar d_tar_perp - l_src d_src),     d = v_cond - v_cond with identity self-attention in a few blocks
#     d_tar_perp has the part along the predicted clean target removed. d_src takes the old object's structure out,
#     d_tar builds the new one. M = channel norm of dV divided by its maximum (paper's supplement).
#     Paper: blocks 14, 16, 18, 20 of the 30-block Wan 2.1 1.3B; l_src / l_tar 0.6 / 0.8 on Wan-Edit and FlowAlign,
#     0.1 / 0.5 on FlowDirector and FlowAnchor, 0.3 / 0.5 on VEFlow; source CFG 3, target CFG 6, last 35 of 50 steps.
#
# DriftRect (arXiv 2612.37181, no code released), its exterior damping part:
#     support from sqrt(mean_c (v_tar - v_src)^2) at the first active step: quantile threshold, dilate, blur -> m
#     dV *= 1 - k_i (1 - m) with k_i = 0 before an onset, rising to k at the end.
#     The paper does not publish q, r, s, k or the onset; the defaults here are ours. Its source pullback, channel-time
#     release and changed-token boost need a separate inversion pass and are not included.
#
# Choices of ours: the PAG difference uses the prompt-conditioned prediction without CFG; k_i rises linearly; on
# audio-video models the damping support is taken from the picture only and the sound is not damped.

import torch
import torch.nn.functional as F

import comfy.samplers

from .edit_guiders import _OwnLoop, _one
from .guidance_utils import join, no_prefix_cache, split
from .perturb_guidance import SoftPAGState, _with_flag, make_softpag_override, parse_heads, prepare_perturbed

LOG = "[ZLD][ResidueFreeEdit]"
PAPER_BLOCKS = (14, 16, 18, 20)      # of 30


def pick_blocks(spec, n):
    if (spec or "auto").strip().lower() == "auto":
        return {min(n - 1, int(round(b * n / 30))): "all" for b in PAPER_BLOCKS}
    return parse_heads(spec)


def orthogonal(d, x0):
    """d without its component along x0 (one inner product per sample, as in the paper)."""
    dims = list(range(1, d.ndim))
    a, b = d.float(), x0.float()
    return (a - (a * b).sum(dims, keepdim=True) / ((b * b).sum(dims, keepdim=True) + 1e-8) * b).to(d.dtype)


def velocity_mask(dv, threshold=0.0):
    m = dv.float().norm(dim=1, keepdim=True)
    m = m / (m.amax(dim=list(range(1, m.ndim)), keepdim=True) + 1e-8)
    return (m >= threshold).to(dv.dtype) if threshold > 0 else m.to(dv.dtype)


def exterior_support(dv, q=0.8, r=2, s=1.5):
    """Soft support m in 0..1 of the edited region, per frame, from the first prompt response."""
    a = dv.float().square().mean(1, keepdim=True).sqrt()
    shape = a.shape
    flat = a.reshape(shape[0], -1)
    k = max(1, min(flat.shape[1], int(round(q * flat.shape[1]))))
    th = flat.kthvalue(k, dim=1).values.reshape(-1, *[1] * (a.ndim - 1))
    m = (a > th).float().reshape(-1, 1, *shape[-2:])
    if r > 0:
        m = F.max_pool2d(m, 2 * r + 1, 1, r)
    if s > 0:
        w = max(1, int(3 * s + 0.5))
        g = torch.exp(-torch.arange(-w, w + 1, device=m.device).float() ** 2 / (2 * s * s))
        g = g / g.sum()
        m = F.conv2d(F.pad(m, (w, w, 0, 0), mode="replicate"), g[None, None, None])
        m = F.conv2d(F.pad(m, (0, 0, w, w), mode="replicate"), g[None, None, :, None])
    return m.reshape(shape).to(dv.dtype)


class ResidueFreeEditGuider(comfy.samplers.CFGGuider):
    def __init__(self, model_patcher, cfg_source, start, l_src, l_tar, blocks="auto", mask_threshold=0.0, damping=0.0, onset=0.5,
                 quantile=0.8, dilate=2, blur=1.5, seed=0):
        from .loop_blocks import find_blocks
        n = len(find_blocks(model_patcher.model.diffusion_model)) or 30
        self.pag = SoftPAGState(pick_blocks(blocks, n), 1.0)
        super().__init__(prepare_perturbed(model_patcher, self.pag, make_softpag_override))
        self.cfg_source, self.start, self.l_src, self.l_tar = cfg_source, start, l_src, l_tar
        self.mask_threshold, self.damping, self.onset = mask_threshold, damping, onset
        self.q, self.r, self.s, self.seed = quantile, dilate, blur, int(seed)
        self.edit_mask = None

    def inner_sample(self, noise, latent_image, device, sampler, sigmas, denoise_mask, callback, disable_pbar, seed, latent_shapes=None):
        if latent_image is None or torch.count_nonzero(latent_image) == 0:
            raise ValueError(f"{LOG} connect the source picture's or video's latent as latent_image")
        return super().inner_sample(noise, latent_image, device, _OwnLoop(self._loop), sigmas, denoise_mask, callback, disable_pbar, seed,
                                    latent_shapes=latent_shapes)

    def _user_mask(self, v):
        m = self.edit_mask.reshape(-1, 1, *self.edit_mask.shape[-2:]).float()
        m = F.interpolate(m, size=v.shape[-2:], mode="bilinear", align_corners=False)
        if v.ndim == 5:
            m = m[torch.linspace(0, m.shape[0] - 1, v.shape[2]).round().long()].permute(1, 0, 2, 3)[None]
        else:
            m = m[:1]
        return m.to(v)

    def _loop(self, model_wrap, sigmas, extra_args, callback, noise, src):
        mo = no_prefix_cache(extra_args.get("model_options", {}))
        pos, neg = self.conds.get("positive"), self.conds.get("negative")
        spos, sneg = self.conds.get("source_positive"), self.conds.get("source_negative", neg)
        inner = self.inner_model
        ms, shapes = inner.model_sampling, getattr(inner, "latent_shapes", None)
        gen = torch.Generator().manual_seed(self.seed)
        z, n = src.clone(), len(sigmas) - 1
        first = min(n - 1, int(round(self.start * n)))
        ones, support, calls, hits = z.new_ones([z.shape[0]]), None, 0, self.pag.hits
        parts = lambda t: split(t, shapes)

        def pred(cond, negative, cfg, x, sig):
            """(guided clean estimate, conditional clean estimate)"""
            nonlocal calls
            c = _one(inner, cond, x, sig, mo)
            calls += 1
            if negative is None or cfg == 1.0:
                return c, c
            calls += 1
            u = _one(inner, negative, x, sig, mo)
            return u + cfg * (c - u), c

        for i in range(first, n):
            s, s1 = float(sigmas[i]), float(sigmas[i + 1])
            if s <= 0:
                break
            sig = sigmas[i] * ones
            zs = ms.noise_scaling(sigmas[i], torch.randn(z.shape, generator=gen).to(z), src)
            zt = z + zs - src
            x0s, cs = pred(spos, sneg, self.cfg_source, zs, sig)
            x0t, ct = pred(pos, neg, self.cfg, zt, sig)
            dv = parts((zt - x0t) / s - (zs - x0s) / s)
            if support is None:
                support = [exterior_support(dv[0], self.q, self.r, self.s)] + [torch.ones_like(p[:, :1]) for p in dv[1:]]
                if self.edit_mask is not None:
                    support[0] = self._user_mask(dv[0])
            out = [d.clone() for d in dv]
            if self.l_src or self.l_tar:
                flag = _with_flag(mo, self.pag)
                masks = [velocity_mask(d, self.mask_threshold) for d in dv]
                if self.edit_mask is not None:
                    masks[0] = masks[0] * support[0]
                # x0 = z - s v, so a difference of velocities is -(difference of clean estimates) / s
                if self.l_src:
                    p = _one(inner, spos, zs, sig, flag)
                    calls += 1
                    for k, d in enumerate(parts((p - cs) / s)):
                        out[k] = out[k] - self.l_src * masks[k] * d
                if self.l_tar:
                    p = _one(inner, pos, zt, sig, flag)
                    calls += 1
                    for k, (d, c) in enumerate(zip(parts((p - ct) / s), parts(ct))):
                        out[k] = out[k] + self.l_tar * masks[k] * orthogonal(d, c)
            t = (i - first) / max(n - 1 - first, 1)
            k_i = self.damping * max(0.0, t - self.onset) / max(1.0 - self.onset, 1e-6) if t > self.onset else 0.0
            if k_i > 0:
                out[0] = out[0] * (1 - k_i * (1 - support[0]))
            step = join(out, z, shapes)
            if callback is not None:
                callback(i, z - s * step, z, n)
            z = z + (s1 - s) * step
        if (self.l_src or self.l_tar) and self.pag.hits == hits:
            print(f"{LOG} the identity-attention pass changed nothing: this model's self-attention could not be reached")
        print(f"{LOG} {n - first} of {n} steps, {calls} model calls; edit region covers {100 * float(support[0].mean()):.0f}% of the picture")
        return z
