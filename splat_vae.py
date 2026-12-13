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
# Spatial only. Convs with stride 1 and 'same' spatial padding are stretched (that is
# every k > 1 conv of the SD / Flux / Flux2 / Qwen / Wan-style decoders); anything else
# is left as is and reported. Temporal (frame-rate) stretching is not done: video VAEs
# run causal temporal convs with chunk caches, which need per-VAE handling.

import math

import torch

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
