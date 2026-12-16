# splat_vae.py
#
# Splat VAE Decode: decode a latent at a different pixel scale by splatting the
# decoder's conv kernels.
#
#   A latent resampled by s (EWA, as Splat Resample does for x0) is a finer sampling
#   of the same smooth signal. A conv kernel acts on the signal, so to give the same
#   response on the finer grid it has to be stretched by the adjoint of that
#   resample: every tap K_i at offset i is splatted onto the fine grid as a tent of
#   width s centred on s*i, keeping its mass. A 3x3 kernel at s = 2 becomes 7x7.
#
#   Running the whole decoder this way renders the same picture at s times the size.
#   It is not new detail (the kernels still carry the band they learned), but every
#   nonlinearity (GroupNorm, SiLU, attention, the upsamplers' convs) runs at the
#   target resolution, so edges and lines are drawn there instead of being
#   interpolated afterwards: the "render a splat scene at a higher resolution" effect.
#
# Temporal splats (frame_scale > 1), after GaMEnhancer (arXiv 2612.24557): the
# decoded frames are canonical timestamps; frames in between are rendered as 2-D
# Gaussians moved along the motion between the two neighbours, as their
# time-conditioned motion module (TCMM) does: estimate flows coarse-to-fine,
# warp both neighbours to the query time eta, blend them with a mask. Theirs is
# trained (frozen IFRNet-style motion blocks, learned context adapters, slot
# activation and Gaussian attribute heads); this one is training-free:
#   flows     block matching on a pyramid (Flow Splat Consistency's matcher),
#             coarse level then a radius-1 refinement at each finer level
#   warp      forward EWA splat of every pixel as a Gaussian whose covariance
#             follows the flow's Jacobian (Flow Splat's splatter), frame i by
#             eta * F(i->i+1), frame i+1 by (1 - eta) * F(i+1->i)
#   mask      blend weights (1 - eta) * gate_i and eta * gate_i+1, gate =
#             splat coverage x forward-backward consistency x brightness
#             constancy |I_i(p) - I_i+1(p + F)| (as softmax splatting); where neither
#             side covers a pixel, the two frames are cross-faded
# Values not in the paper (ours): pyramid depth, search radius, footprint,
# the consistency tau. frame_scale = beta: beta - 1 new frames per interval,
# so T frames become (T - 1) * beta + 1.
#
# Spatial part: convs with stride 1 and 'same' spatial padding are stretched (that is
# every k > 1 conv of the SD / Flux / Flux2 / Qwen / Wan-style decoders); anything else
# is left as is and reported. Temporal (frame-rate) stretching is not done: video VAEs
# run causal temporal convs with chunk caches, which need per-VAE handling.

import math

import torch

try:
    import comfy.model_management
except Exception:  # standalone use
    pass

LOG = "[ZLD][SplatVAE]"


def stretch_matrix(n, s, device="cpu"):
    """[n', n] tent splat of n taps at spacing s onto an odd fine grid; columns sum to 1."""
    half = int(math.ceil((n - 1) / 2 * s + s - 1 - 1e-6))
    n2 = 2 * half + 1
    u = torch.arange(n2, dtype=torch.float32, device=device) - half
    p = (torch.arange(n, dtype=torch.float32, device=device) - (n - 1) / 2) * s
    w = (1 - (u.view(-1, 1) - p.view(1, -1)).abs() / s).clamp_min(0)
    return w / w.sum(0, keepdim=True).clamp_min(1e-12)


def stretch_kernel(K, s):
    """K [O, I, (kt,) kh, kw] -> spatially splatted kernel."""
    Kf = K.float()
    Mh = stretch_matrix(K.shape[-2], s, K.device)
    Mw = stretch_matrix(K.shape[-1], s, K.device)
    Kf = torch.einsum("...hw,ah,bw->...ab", Kf, Mh, Mw)
    return Kf.to(K.dtype)


def _decoder_of(vae):
    fsm = getattr(vae, "first_stage_model", vae)
    for name in ("decoder", "dec"):
        d = getattr(fsm, name, None)
        if isinstance(d, torch.nn.Module):
            return d
    return fsm


class StretchedDecoder:
    """Context manager: stretch the decoder's spatial convs by s, restore on exit."""

    def __init__(self, module, s):
        self.m = module
        self.s = float(s)
        self.saved = []
        self.skipped = 0
        self.stretched = 0

    def __enter__(self):
        if abs(self.s - 1.0) < 1e-6:
            return self
        for mod in self.m.modules():
            if not isinstance(mod, (torch.nn.Conv2d, torch.nn.Conv3d)):
                continue
            k = mod.kernel_size[-2:]
            if max(k) <= 1:
                continue
            stride = mod.stride[-2:]
            pad = mod.padding[-2:] if not isinstance(mod.padding, str) else None
            if tuple(stride) != (1, 1) or pad is None or tuple(pad) != (k[0] // 2, k[1] // 2) or \
                    tuple(mod.dilation[-2:]) != (1, 1):
                self.skipped += 1
                continue
            W = mod.weight
            K2 = stretch_kernel(W.data, self.s)
            new_pad = (K2.shape[-2] // 2, K2.shape[-1] // 2)
            self.saved.append((mod, W, mod.padding, mod.kernel_size, getattr(mod, "_reversed_padding_repeated_twice", None)))
            mod.weight = torch.nn.Parameter(K2, requires_grad=False)
            mod.padding = tuple(mod.padding[:-2]) + new_pad
            mod.kernel_size = tuple(mod.kernel_size[:-2]) + tuple(K2.shape[-2:])
            if hasattr(mod, "_reversed_padding_repeated_twice"):
                rp = []
                for p_ in reversed(mod.padding):
                    rp += [p_, p_]
                mod._reversed_padding_repeated_twice = rp
            self.stretched += 1
        return self

    def __exit__(self, *a):
        for mod, W, pad, ks, rp in reversed(self.saved):
            mod.weight = W
            mod.padding = pad
            mod.kernel_size = ks
            if rp is not None:
                mod._reversed_padding_repeated_twice = rp
        self.saved = []
        return False


def upsample_latent(lat, s, recon_sigma=0.5):
    from .splat_resample import resample_clean
    H, W = lat.shape[-2:]
    oh, ow = int(round(H * s)), int(round(W * s))
    return resample_clean(lat.float(), (0, 0, W, H), (oh, ow), "ewa", recon_sigma=recon_sigma).to(lat.dtype)


def splat_decode(vae, samples, scale, recon_sigma=0.5):
    lat = samples
    if getattr(lat, "is_nested", False):
        lat = lat.unbind()[0]
    up = upsample_latent(lat, scale, recon_sigma)
    dec = _decoder_of(vae)
    with StretchedDecoder(dec, scale) as sd:
        img = vae.decode(up)
    print(f"{LOG} x{scale:g}: latent {tuple(lat.shape[-2:])} -> {tuple(up.shape[-2:])}, {sd.stretched} convs splatted"
          + (f", {sd.skipped} left as they are (stride / padding)" if sd.skipped else ""))
    return img


# --------------------------------------------------------------------------- temporal splats (GaMEnhancer-style)

def _pyr_flow(a, b, radius, levels):
    """Coarse-to-fine motion a -> b for [1, C, H, W]: flow [1, 2, H, W] (dy, dx) in pixels of a."""
    import torch.nn.functional as F
    from .flow_splat import match_flow, _sample
    a_full, b_full = a, b
    pyr = [(a, b)]
    for _ in range(levels - 1):
        a, b = F.avg_pool2d(a, 2), F.avg_pool2d(b, 2)
        pyr.append((a, b))
    flow = None
    for li, (pa, pb) in enumerate(reversed(pyr)):
        if flow is None:
            flow = match_flow(pa, pb, radius)
            continue
        H, W = pa.shape[-2:]
        flow = F.interpolate(flow, size=(H, W), mode="bilinear", align_corners=False) * 2
        warped = _sample(pb, flow)
        flow = flow + match_flow(pa, warped, 1)
    return _propagate(a_full, b_full, flow)


def _propagate(a, b, flow, reach=(4, 2, 1), iters=2):
    """PatchMatch-style clean-up of block-matching flow at motion boundaries: each pixel takes the
    flow (its own, a neighbour's at `reach` pixels, or zero) with the lowest 3x3 photometric cost."""
    import torch.nn.functional as F
    from .flow_splat import _sample, _shift

    def cost(fl):
        e = (a - _sample(b, fl)).abs().mean(1, keepdim=True)
        return F.avg_pool2d(F.pad(e, (1, 1, 1, 1), mode="replicate"), 3, stride=1)

    for _ in range(iters):
        for r in reach:
            cands = [flow, torch.zeros_like(flow)] + [_shift(flow, dy, dx) for dy, dx in
                                                     ((-r, 0), (r, 0), (0, -r), (0, r))]
            cs = torch.cat([cost(c) for c in cands], 1)
            best = cs.argmin(1, keepdim=True)
            stack = torch.stack(cands, 1)                                  # [1, K, 2, H, W]
            flow = stack.gather(1, best.unsqueeze(2).expand(-1, 1, 2, -1, -1)).squeeze(1)
    return flow


def temporal_splat(frames, beta, radius=4, footprint=0.5, fb_tau=1.0, work=320, speed_z=1.0, photo_tau=0.05):
    """frames [T, H, W, C] (0..1) -> [(T - 1) * beta + 1, H, W, C] with splatted in-between frames."""
    import torch.nn.functional as F
    from .flow_splat import splat, fb_confidence, _sample
    beta = int(beta)
    T = frames.shape[0]
    if beta <= 1 or T < 2:
        return frames
    dev = comfy.model_management.get_torch_device() if _has_comfy() else frames.device
    out = [frames[0:1]]
    H, W = frames.shape[1:3]
    f = max(1.0, max(H, W) / work)
    h, w = max(8, int(round(H / f))), max(8, int(round(W / f)))
    levels = max(1, min(3, int(math.log2(max(1, min(h, w) // 32))) + 1))
    for i in range(T - 1):
        A = frames[i:i + 1].permute(0, 3, 1, 2).to(dev).float()
        B = frames[i + 1:i + 2].permute(0, 3, 1, 2).to(dev).float()
        a_s = F.interpolate(A, size=(h, w), mode="area")
        b_s = F.interpolate(B, size=(h, w), mode="area")
        fwd = _pyr_flow(a_s, b_s, radius, levels)
        bwd = _pyr_flow(b_s, a_s, radius, levels)
        # occlusion weight: forward-backward consistency x brightness constancy (softmax-splatting style)
        ca = fb_confidence(fwd, bwd, fb_tau) * torch.exp(-(a_s - _sample(b_s, fwd)).abs().mean(1, keepdim=True) / photo_tau)
        cb = fb_confidence(bwd, fwd, fb_tau) * torch.exp(-(b_s - _sample(a_s, bwd)).abs().mean(1, keepdim=True) / photo_tau)
        sy, sx = H / h, W / w
        def up(fl):
            fl = F.interpolate(fl, size=(H, W), mode="bilinear", align_corners=False)
            return torch.stack([fl[:, 0] * sy, fl[:, 1] * sx], 1)
        fwd, bwd = up(fwd), up(bwd)
        ca = F.interpolate(ca, size=(H, W), mode="bilinear", align_corners=False)
        cb = F.interpolate(cb, size=(H, W), mode="bilinear", align_corners=False)
        for j in range(1, beta):
            eta = j / beta
            va, ga = splat(A, eta * fwd, ca, footprint=footprint, speed_z=speed_z)
            vb, gb = splat(B, (1 - eta) * bwd, cb, footprint=footprint, speed_z=speed_z)
            wa, wb = (1 - eta) * ga, eta * gb
            tot = wa + wb
            mix = (wa * va + wb * vb) / tot.clamp_min(1e-6)
            fade = (1 - eta) * A + eta * B
            k = (ga + gb).clamp(0, 1)          # trust the splats wherever either side covers the pixel
            fr = k * mix + (1 - k) * fade
            out.append(fr.clamp(0, 1).permute(0, 2, 3, 1).to(frames.device, frames.dtype))
        out.append(frames[i + 1:i + 2])
    return torch.cat(out, 0)


def _has_comfy():
    try:
        import comfy.model_management  # noqa: F401
        return True
    except Exception:
        return False
