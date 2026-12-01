"""
Splat Resample: crop / zoom / shrink a *noisy* latent without breaking its noise statistics.

A noisy latent y = x0 + d, where d is the (scaled) noise part. Resizing y with bilinear or bicubic
filtering averages neighbouring noise samples, so the result has less noise than its sigma says and the
noise is spatially correlated; the sampler then treats real noise as image detail.

We split y into the clean estimate x0 (resampled with an EWA Gaussian filter, as in splatting renderers)
and the noise part d (resampled with integral noise, Chang et al. 2504.03072 / Deng et al. 2411.01212):

  upsampling (one source cell -> n children along an axis):
      child_i = d_parent / sqrt(n) + (Z_i - mean_parent(Z)),   Z ~ N(0, 1)
      children are exactly white unit-variance noise and sum to sqrt(n) * d_parent,
      so integrating them back gives the original sample.
  downsampling (n source cells -> one target cell):
      target = sum(d_sources) / sqrt(n)     (unit variance again)

Axes are processed one after another, which gives the same statistics as the 2-D construction.
Everything is model-free: d = y - x0 is standardised per channel before resampling and scaled back after,
so it works whatever latent scale / shift the model uses and for flow or EDM models alike.

The recovered noise is only white if x0 is a good estimate. x0 errors enter it scaled by about (1 - sigma) /
sigma, so late handoffs (low sigma) carry image structure in d. We measure it (spectral flatness relative to
white noise, 1.0 = white) and, with leak_lowfreq > 0, move the excess low-frequency energy of d into x0 before
resampling: the white remainder is resampled as noise, the structure as image (y itself is unchanged).
"""
import math

import torch

LOG = "[SplatResample]"


# ----------------------------------------------------------------------------
# 1-D building blocks
# ----------------------------------------------------------------------------

def _shape_for(dim, ndim, n):
    s = [1] * ndim
    s[dim] = n
    return s


def integral_noise_axis(d, dim, start, length, n_out, generator=None):
    """
    Resample unit-variance white noise `d` along `dim`: the window [start, start+length) in source cells
    maps onto n_out output cells. Output stays unit-variance white noise.
    """
    n_src = d.shape[dim]
    dev = d.device
    s = float(length) / float(n_out)  # source cells per output cell
    if s <= 1.0 + 1e-6:
        p = float(start) + (torch.arange(n_out, device=dev, dtype=torch.float64) + 0.5) * s
        parent = torch.floor(p).long().clamp(0, n_src - 1)
        counts = torch.bincount(parent, minlength=n_src).to(d.dtype)
        e = d.index_select(dim, parent)
        n = counts.index_select(0, parent).view(_shape_for(dim, d.ndim, n_out))
        if bool((n == 1).all()):
            return e.clone()
        z = torch.randn(e.shape, generator=generator, device="cpu", dtype=torch.float32).to(dev, d.dtype)
        zshape = list(d.shape)
        sum_z = torch.zeros(zshape, device=dev, dtype=d.dtype).index_add_(dim, parent, z)
        mean_z = (sum_z / counts.clamp_min(1).view(_shape_for(dim, d.ndim, n_src))).index_select(dim, parent)
        return e / n.sqrt() + (z - mean_z)
    # downsampling: aggregate source cells whose centre falls in each output cell
    src_c = torch.arange(n_src, device=dev, dtype=torch.float64) + 0.5
    j = torch.floor((src_c - float(start)) / s).long()
    ok = (j >= 0) & (j < n_out)
    idx = torch.nonzero(ok).flatten()
    jj = j[ok]
    oshape = list(d.shape)
    oshape[dim] = n_out
    out = torch.zeros(oshape, device=dev, dtype=d.dtype).index_add_(dim, jj, d.index_select(dim, idx))
    counts = torch.bincount(jj, minlength=n_out).to(d.dtype)
    empty = counts == 0
    out = out / counts.clamp_min(1).sqrt().view(_shape_for(dim, d.ndim, n_out))
    if bool(empty.any()):
        z = torch.randn(oshape, generator=generator, device="cpu", dtype=torch.float32).to(dev, d.dtype)
        m = empty.view(_shape_for(dim, d.ndim, n_out)).to(d.dtype)
        out = out * (1 - m) + z * m
    return out


def ewa_matrix(n_src, start, length, n_out, recon_sigma=0.5, prefilter_sigma=0.5, device="cpu"):
    """
    [n_out, n_src] row-normalised EWA weights. Footprint variance = recon^2 + (prefilter * s)^2 when
    shrinking (s > 1) and recon^2 + (prefilter * s)^2 (small) when enlarging. An exact integer-aligned 1:1
    mapping returns the identity.
    """
    s = float(length) / float(n_out)
    if abs(s - 1.0) < 1e-6 and abs(start - round(start)) < 1e-6 and n_out <= n_src:
        st = int(round(start))
        m = torch.zeros(n_out, n_src, device=device)
        idx = torch.arange(n_out, device=device)
        m[idx, (idx + st).clamp(0, n_src - 1)] = 1.0
        return m
    sig = math.sqrt(recon_sigma ** 2 + (prefilter_sigma * s) ** 2)
    p = float(start) + (torch.arange(n_out, device=device, dtype=torch.float32) + 0.5) * s - 0.5
    i = torch.arange(n_src, device=device, dtype=torch.float32)
    dist = i.view(1, -1) - p.view(-1, 1)
    w = torch.exp(-0.5 * (dist / sig) ** 2) * (dist.abs() <= 3.0 * sig + 1.0)
    w = w / w.sum(1, keepdim=True).clamp_min(1e-12)
    return w


def _apply_axis_matrix(x, dim, m):
    x = x.movedim(dim, -1)
    y = torch.matmul(x, m.t().to(x.dtype))
    return y.movedim(-1, dim)


def resample_clean(x0, box, out_hw, mode="ewa", recon_sigma=0.5, prefilter_sigma=0.5):
    """x0 [..., H, W]; box = (x, y, w, h) in latent cells -> [..., oh, ow]."""
    bx, by, bw, bh = [float(v) for v in box]
    oh, ow = out_hw
    H, W = x0.shape[-2], x0.shape[-1]
    if mode == "ewa":
        mh = ewa_matrix(H, by, bh, oh, recon_sigma, prefilter_sigma, x0.device)
        mw = ewa_matrix(W, bx, bw, ow, recon_sigma, prefilter_sigma, x0.device)
        return _apply_axis_matrix(_apply_axis_matrix(x0.float(), -2, mh), -1, mw).to(x0.dtype)
    # bicubic / bilinear through grid_sample (align_corners=False, border padding)
    import torch.nn.functional as F
    lead = x0.shape[:-2]
    flat = x0.reshape(-1, 1, H, W).float()
    u = (torch.arange(ow, device=x0.device, dtype=torch.float32) + 0.5) / ow
    v = (torch.arange(oh, device=x0.device, dtype=torch.float32) + 0.5) / oh
    gx = (bx + u * bw) / W * 2 - 1
    gy = (by + v * bh) / H * 2 - 1
    gy, gx = torch.meshgrid(gy, gx, indexing="ij")
    g = torch.stack([gx, gy], -1)[None].expand(flat.shape[0], -1, -1, -1)
    r = F.grid_sample(flat, g, mode=mode, padding_mode="border", align_corners=False)
    return r.reshape(*lead, oh, ow).to(x0.dtype)


def standardise(d, channel_dim=1):
    dims = [i for i in range(d.ndim) if i != channel_dim]
    std = d.float().std(dim=dims, keepdim=True).clamp_min(1e-8)
    mean = d.float().mean(dim=dims, keepdim=True)
    return (d.float() - mean) / std, mean, std


def resample_noise(eps, box, out_hw, mode="splat", generator=None):
    """eps: unit-variance noise [..., H, W] -> [..., oh, ow] (unit variance)."""
    bx, by, bw, bh = [float(v) for v in box]
    oh, ow = out_hw
    if mode == "splat":
        r = integral_noise_axis(eps.float(), eps.ndim - 2, by, bh, oh, generator)
        r = integral_noise_axis(r, eps.ndim - 1, bx, bw, ow, generator)
        return r.to(eps.dtype)
    if mode == "fresh":
        shape = list(eps.shape[:-2]) + [oh, ow]
        return torch.randn(shape, generator=generator, device="cpu").to(eps.device, eps.dtype)
    # naive: what a plain image resize does to the noise (kept for comparison)
    return resample_clean(eps, box, out_hw, mode="bilinear")


def splat_crop_noise(eps_full, box, out_hw, share=1.0, generator=None):
    """
    Crop noise for a zoomed branch that matches the full frame's noise inside the box.
    eps_full [B, C, (T,) H, W] unit variance; share in [0, 1] mixes with fresh noise (variance kept at 1).
    """
    sp = resample_noise(eps_full, box, out_hw, "splat", generator)
    share = float(min(1.0, max(0.0, share)))
    if share >= 1.0:
        return sp
    fr = resample_noise(eps_full, box, out_hw, "fresh", generator)
    return math.sqrt(share) * sp + math.sqrt(1.0 - share) * fr


WHITE_FLATNESS = math.exp(-0.5772156649)   # expected spectral flatness of white Gaussian noise


def whiteness(eps):
    """Spectral flatness of eps [..., H, W] over the last two axes, relative to white noise (1.0 = white,
    lower = coloured / structured), and the mean lag-1 neighbour correlation."""
    e = eps.float()
    if e.shape[-1] < 4 or e.shape[-2] < 4:
        return 1.0, 0.0
    P = torch.fft.fft2(e - e.mean((-2, -1), keepdim=True)).abs().pow(2)
    P = P.flatten(-2)[..., 1:]                    # drop DC
    flat = torch.exp(P.clamp_min(1e-20).log().mean(-1)) / P.mean(-1).clamp_min(1e-20)
    nb = ((e[..., :, 1:] * e[..., :, :-1]).mean() / e.var().clamp_min(1e-12))
    return float(flat.mean()) / WHITE_FLATNESS, float(nb)


def _gauss_blur(x, sigma):
    r = max(1, int(math.ceil(2.5 * sigma)))
    k = torch.exp(-torch.arange(-r, r + 1, dtype=torch.float32, device=x.device) ** 2 / (2 * sigma * sigma))
    k = k / k.sum()
    lead = x.shape[:-2]
    H, W = x.shape[-2:]
    y = x.reshape(-1, 1, H, W)
    import torch.nn.functional as F
    y = F.conv2d(F.pad(y, (r, r, 0, 0), mode="reflect" if W > r else "replicate"), k.view(1, 1, 1, -1))
    y = F.conv2d(F.pad(y, (0, 0, r, r), mode="reflect" if H > r else "replicate"), k.view(1, 1, -1, 1))
    return y.reshape(*lead, H, W), float(k.pow(2).sum()) ** 2


def leak_lowfreq(eps, amount, sigma=1.5, channel_dim=1):
    """Split unit-variance eps into (white part, structure moved out). The low-pass of white noise has a known
    variance; per channel, whatever the low-pass carries beyond that is treated as image structure, and
    `amount` (0..1) of it is moved out."""
    if amount <= 0:
        return eps, torch.zeros_like(eps)
    L, expect = _gauss_blur(eps.float(), sigma)
    dims = [i for i in range(L.ndim) if i != channel_dim]
    var = L.var(dim=dims, keepdim=True).clamp_min(1e-12)
    f = (1.0 - (expect / var).sqrt()).clamp(0.0, 1.0)
    moved = float(min(1.0, amount)) * f * L
    return eps.float() - moved, moved


def noise_from_state(y, x0, channel_dim=1, warn=True):
    """Unit-variance noise estimate from a noisy latent and its clean estimate (any scale / model)."""
    eps, _, _ = standardise((y.float() - x0.float()), channel_dim)
    if warn:
        fl, nb = whiteness(eps)
        if fl < 0.8 or abs(nb) > 0.2:
            print(f"{LOG} warning: the recovered noise is not white (flatness {fl:.2f} of white, neighbour corr "
                  f"{nb:.2f}); the handoff is probably late (low sigma) or the x0 estimate is poor")
    return eps


# ----------------------------------------------------------------------------
# node entry
# ----------------------------------------------------------------------------

def splat_resample(noisy, denoised, crop_x, crop_y, crop_w, crop_h, scale, noise_mode, x0_filter, seed,
                   recon_sigma=0.5, prefilter_sigma=0.5, leak=0.0):
    """
    noisy / denoised: latents [B, C, (T,) H, W] in the same space. Returns (noisy_out, denoised_out).
    """
    if noisy.shape != denoised.shape:
        raise ValueError(f"{LOG} noisy {tuple(noisy.shape)} and denoised {tuple(denoised.shape)} differ in shape")
    if noisy.ndim not in (4, 5):
        raise ValueError(f"{LOG} expected a 4-D or 5-D latent, got {tuple(noisy.shape)}")
    H, W = noisy.shape[-2], noisy.shape[-1]
    cx = min(max(float(crop_x), 0.0), 1.0)
    cy = min(max(float(crop_y), 0.0), 1.0)
    cw = min(max(float(crop_w), 1e-3), 1.0 - cx)
    ch = min(max(float(crop_h), 1e-3), 1.0 - cy)
    box = (cx * W, cy * H, cw * W, ch * H)
    ow = max(1, int(round(box[2] * scale)))
    oh = max(1, int(round(box[3] * scale)))
    gen = torch.Generator(device="cpu").manual_seed(int(seed))

    d = noisy.float() - denoised.float()
    eps, mean, std = standardise(d, 1)
    if float(std.max()) < 1e-6:
        print(f"{LOG} noisy and denoised are identical; resampling the clean latent only")
        x = resample_clean(denoised.float(), box, (oh, ow), x0_filter, recon_sigma, prefilter_sigma)
        return x.to(noisy.dtype), x.to(denoised.dtype)
    fl, nb = whiteness(eps)
    x0_in = denoised.float()
    leak_note = ""
    if leak > 0 and noise_mode != "naive":
        white, moved = leak_lowfreq(eps, leak)
        x0_in = x0_in + moved * std
        eps, s2, std2 = standardise(white, 1)
        mean, std = mean + s2 * std, std * std2
        fl2, _ = whiteness(eps)
        leak_note = f"; leaked {float(moved.std()):.3f} std of structure into x0 (flatness {fl:.2f} -> {fl2:.2f})"
    elif fl < 0.8 or abs(nb) > 0.2:
        leak_note = "; noise is not white: late handoff or poor x0 estimate, try leak_lowfreq"
    eps_r = resample_noise(eps, box, (oh, ow), noise_mode, gen)
    if noise_mode == "naive":
        # naive bilinear of the whole noisy latent, as a plain resize would do
        y = resample_clean(noisy.float(), box, (oh, ow), "bilinear")
        x = resample_clean(denoised.float(), box, (oh, ow), "bilinear")
        return y.to(noisy.dtype), x.to(denoised.dtype)
    x = resample_clean(x0_in, box, (oh, ow), x0_filter, recon_sigma, prefilter_sigma)
    y = x + eps_r * std + mean
    print(f"{LOG} {W}x{H} box ({box[0]:.1f},{box[1]:.1f},{box[2]:.1f}x{box[3]:.1f}) -> {ow}x{oh}; "
          f"noise {noise_mode}, clean {x0_filter}; out noise std {float(eps_r.std()):.3f}; input noise flatness "
          f"{fl:.2f} of white, neighbour corr {nb:.2f}{leak_note}")
    return y.to(noisy.dtype), x.to(denoised.dtype)
