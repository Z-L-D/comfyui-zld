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

What "noisy" means here (ComfyUI's convention, checked against comfy/samplers.py): a sampling run that stops at
sigma returns model_sampling.inverse_noise_scaling(sigma, x_sigma). For flow (CONST) models that is
x_sigma / (1 - sigma) = x0 + sigma / (1 - sigma) * eps; for EPS / V models it is x_sigma = x0 + sigma * eps. Either
way the returned latent is ADDITIVE in its noise, so d = noisy - denoised is exactly a multiple of eps (in latent
"in" coordinates; process_latent_out is a per-channel affine map that cancels in the difference). The next run
with add_noise off multiplies by (1 - sigma) again. The formula (x_sigma - (1 - sigma) x0) / sigma applies to the
raw state x_sigma (the sampler's internal x), not to this output.

Normalisation of d:
  empirical    (default, the original behaviour) standardise d per sample and per channel, resample, scale back.
               Works without knowing sigma or the model.
  theoretical  needs the model and the handoff sigma: eps = k(sigma) * (in(noisy) - in(denoised)) with
               k = (1 - sigma) / (sigma * noise_scale) for flow and 1 / sigma for EPS / V. Exact scale, no
               statistics, and the measured std of eps becomes a check that noisy and denoised match (about 1.0).
Statistics are never pooled across the batch.

Matched states: denoised should be the x0 of the last model call of the run that produced noisy. For Euler /
DDIM-type (first-order) samplers the last step keeps that x0 fixed, so noisy lies exactly on the line through it
and the decomposition is exact; multistep samplers (dpmpp_2m, ...) mix earlier x0's into the last step, and
ancestral / SDE samplers add fresh noise, so the split is approximate. Use euler for the last high-sigma step
when it matters; the diagnostics (correlation with x0, theoretical std) show a mismatch.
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
    if mode == "aniso":
        return aniso_splat(x0, box, out_hw, recon_sigma=recon_sigma)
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


def standardise(d, channel_dim=1, per_sample=True):
    """Zero mean / unit std per channel and (per_sample) per batch item; never pools independent samples."""
    dims = [i for i in range(d.ndim) if i != channel_dim and not (per_sample and i == 0 and d.ndim > 1)]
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
    dims = [i for i in range(L.ndim) if i != channel_dim and i != 0]   # per sample and channel
    var = L.var(dim=dims, keepdim=True).clamp_min(1e-12)
    f = (1.0 - (expect / var).sqrt()).clamp(0.0, 1.0)
    moved = float(min(1.0, amount)) * f * L
    return eps.float() - moved, moved


def noise_scale_factor(model, sigma):
    """k with eps = k * (in(noisy) - in(denoised)) for a ComfyUI run output at `sigma` (see module docstring).
    Returns (k, kind) or (None, reason)."""
    if sigma is None or model is None:
        return None, "no sigma / model"
    ms = getattr(model, "model_sampling", None)
    sigma = float(sigma)
    if ms is None or sigma <= 0:
        return None, "no model_sampling or sigma <= 0"
    import comfy.model_sampling as cms
    if isinstance(ms, (getattr(cms, "X0", ()), getattr(cms, "IMG_TO_IMG", ()), getattr(cms, "IMG_TO_IMG_VELOCITY", ()))):
        return None, f"{type(ms).__name__} does not add noise"
    if isinstance(ms, cms.CONST):
        if sigma >= 1.0:
            return None, "flow sigma >= 1 (pure noise, no x0 left)"
        return (1.0 - sigma) / (sigma * float(getattr(ms, "noise_scale", 1.0))), "flow"
    return 1.0 / sigma, "additive"


def recover_noise(y, x0, sigma=None, model=None, normalization="empirical", channel_dim=1):
    """
    Unit-variance noise from a ComfyUI run output y and its clean estimate x0 (both out-space LATENT samples).
    Returns (eps, to_y, info): eps in latent in-space units (theoretical) or standardised units (empirical);
    to_y(x0_new, eps_new) rebuilds an output latent in y's convention.
    """
    yf, xf = y.float(), x0.float()
    if normalization == "theoretical":
        k, kind = noise_scale_factor(model, sigma)
        if k is None:
            raise ValueError(f"{LOG} theoretical normalisation needs a noise-adding model and its handoff sigma ({kind})")
        p_in, p_out = model.process_latent_in, model.process_latent_out
        eps = (p_in(yf) - p_in(xf)) * k

        def to_y(x0_new, eps_new):
            return p_out(p_in(x0_new.float()) + eps_new.float() / k)
        return eps, to_y, {"mode": "theoretical", "kind": kind, "k": k}
    eps, mean, std = standardise(yf - xf, channel_dim)

    def to_y(x0_new, eps_new):
        return x0_new.float() + eps_new.float() * std + mean
    return eps, to_y, {"mode": "empirical", "std": std, "mean": mean}


def noise_diagnostics(eps, x0=None, channel_dim=1):
    """Whiteness checks on recovered noise [B, C, (T,) H, W]: returns a dict and a one-line summary."""
    e = eps.float()
    fl, hc = whiteness(e)
    lag = lambda a, b: float((a * b).mean() / e.var().clamp_min(1e-12))
    vc = lag(e[..., 1:, :], e[..., :-1, :]) if e.shape[-2] > 1 else 0.0
    tc = lag(e[:, :, 1:], e[:, :, :-1]) if e.ndim == 5 and e.shape[2] > 1 else None
    C = e.shape[channel_dim]
    flatc = e.movedim(channel_dim, 0).reshape(C, -1)
    flatc = flatc - flatc.mean(1, keepdim=True)
    if C > 1:
        nrm = flatc.norm(dim=1).clamp_min(1e-12)
        cc = (flatc @ flatc.t()) / (nrm.view(-1, 1) * nrm.view(1, -1))
        xch = float((cc - torch.eye(C, device=cc.device)).abs().max())
    else:
        xch = 0.0
    xc = None
    if x0 is not None and x0.shape == e.shape:
        a = flatc
        b = x0.float().movedim(channel_dim, 0).reshape(C, -1)
        b = b - b.mean(1, keepdim=True)
        xc = float(((a * b).sum(1) / (a.norm(dim=1) * b.norm(dim=1)).clamp_min(1e-12)).abs().mean())
    std_ps = [round(float(v), 3) for v in e.flatten(1).std(1)]
    d = {"flatness": fl, "h_corr": hc, "v_corr": vc, "t_corr": tc, "max_cross_channel_corr": xch,
         "x0_corr": xc, "std_per_sample": std_ps, "mean": float(e.mean())}
    line = (f"flatness {fl:.2f} of white, neighbour corr h {hc:.3f} v {vc:.3f}"
            + (f" t {tc:.3f}" if tc is not None else "") + f", max cross-channel corr {xch:.3f}"
            + (f", |corr with x0| {xc:.3f}" if xc is not None else "") + f", std per sample {std_ps}")
    return d, line


def noise_from_state(y, x0, channel_dim=1, warn=True, sigma=None, model=None):
    """Unit-variance noise estimate from a run output and its clean estimate (empirical normalisation, per
    sample and channel). With sigma and model, also prints the exact (theoretical) noise scale as a check."""
    eps, _, _ = standardise((y.float() - x0.float()), channel_dim)
    if warn:
        fl, nb = whiteness(eps)
        if fl < 0.8 or abs(nb) > 0.2:
            print(f"{LOG} warning: the recovered noise is not white (flatness {fl:.2f} of white, neighbour corr "
                  f"{nb:.2f}); the handoff is probably late (low sigma) or the x0 estimate is poor")
        if sigma is not None and model is not None:
            try:
                et, _, info = recover_noise(y, x0, sigma, model, "theoretical", channel_dim)
                print(f"{LOG} check: exact-scale noise std at sigma {float(sigma):.4f} ({info['kind']}) = "
                      f"{float(et.std()):.3f} (1.0 = noisy and denoised match)")
            except Exception as ex:  # diagnostics only
                print(f"{LOG} exact-scale check skipped: {ex}")
    return eps


# ----------------------------------------------------------------------------
# node entry
# ----------------------------------------------------------------------------

def _box(shape, crop_x, crop_y, crop_w, crop_h, scale):
    H, W = shape[-2], shape[-1]
    cx = min(max(float(crop_x), 0.0), 1.0)
    cy = min(max(float(crop_y), 0.0), 1.0)
    cw = min(max(float(crop_w), 0.0), 1.0 - cx)
    ch = min(max(float(crop_h), 0.0), 1.0 - cy)
    box = (cx * W, cy * H, cw * W, ch * H)
    if box[2] < 0.5 or box[3] < 0.5:
        raise ValueError(f"{LOG} the crop box ({box[2]:.2f} x {box[3]:.2f} latent cells after clamping to the frame) "
                         f"is smaller than half a latent cell; check crop_x / crop_w and crop_y / crop_h")
    ow = max(1, int(round(box[2] * scale)))
    oh = max(1, int(round(box[3] * scale)))
    return box, (oh, ow)


def splat_resample(noisy, denoised, crop_x, crop_y, crop_w, crop_h, scale, noise_mode, x0_filter, seed,
                   recon_sigma=0.5, prefilter_sigma=0.5, leak=0.0, sigma=None, model=None,
                   normalization="empirical"):
    """
    noisy / denoised: latents [B, C, (T,) H, W] in the same (out) space; noisy is a ComfyUI run output (see the
    module docstring). Returns (noisy_out, denoised_out).
    """
    if noisy.shape != denoised.shape:
        raise ValueError(f"{LOG} noisy {tuple(noisy.shape)} and denoised {tuple(denoised.shape)} differ in shape")
    if noisy.ndim not in (4, 5):
        raise ValueError(f"{LOG} expected a 4-D or 5-D latent, got {tuple(noisy.shape)}")
    H, W = noisy.shape[-2], noisy.shape[-1]
    box, (oh, ow) = _box(noisy.shape, crop_x, crop_y, crop_w, crop_h, scale)
    gen = torch.Generator(device="cpu").manual_seed(int(seed))

    if float((noisy.float() - denoised.float()).abs().max()) < 1e-6:
        print(f"{LOG} noisy and denoised are identical; resampling the clean latent only")
        x = resample_clean(denoised.float(), box, (oh, ow), x0_filter, recon_sigma, prefilter_sigma)
        return x.to(noisy.dtype), x.to(denoised.dtype)
    if noise_mode == "naive":
        # naive bilinear of the whole noisy latent, as a plain resize would do (comparison baseline)
        y = resample_clean(noisy.float(), box, (oh, ow), "bilinear")
        x = resample_clean(denoised.float(), box, (oh, ow), "bilinear")
        return y.to(noisy.dtype), x.to(denoised.dtype)

    eps, to_y, info = recover_noise(noisy, denoised, sigma, model, normalization)
    _, diag = noise_diagnostics(eps, denoised)
    note = f"; {normalization} normalisation" + (f" ({info['kind']}, sigma {float(sigma):.4f})" if "kind" in info else "")
    if normalization == "empirical" and sigma is None:
        note += " (no sigma given: scale estimated from the latent itself)"
    elif normalization == "empirical" and model is not None:
        try:
            et, _, _ = recover_noise(noisy, denoised, sigma, model, "theoretical")
            note += f"; exact-scale noise std {float(et.std()):.3f} (1.0 = noisy and denoised match)"
        except Exception as ex:
            note += f"; exact-scale check skipped ({ex})"
    x0_in = denoised.float()
    fl, nb = whiteness(eps)
    if leak > 0:
        white, moved = leak_lowfreq(eps, leak)
        # y = x0 + r(eps) with r linear in eps (empirical: eps * std; theoretical: out(eps / k) - out(0)), so
        # x0 + r(m) + r(eps - m) = y: the structure m moves from the noise part to the clean part, y unchanged
        x0_in = to_y(x0_in, moved) if normalization == "theoretical" else x0_in + moved * info["std"]
        eps = white
        if normalization == "empirical":
            eps, s2, std2 = standardise(white, 1)
            info["mean"], info["std"] = info["mean"] + s2 * info["std"], info["std"] * std2
            to_y = (lambda m_, s_: (lambda x0_new, e_new: x0_new.float() + e_new.float() * s_ + m_))(info["mean"], info["std"])
        fl2, _ = whiteness(eps)
        note += f"; leaked {float(moved.std()):.3f} std of structure into x0 (flatness {fl:.2f} -> {fl2:.2f})"
    elif fl < 0.8 or abs(nb) > 0.2:
        note += "; noise is not white: late handoff, mismatched denoised, or poor x0 estimate; try leak_lowfreq"
    eps_r = resample_noise(eps, box, (oh, ow), noise_mode, gen)
    x = resample_clean(x0_in, box, (oh, ow), x0_filter, recon_sigma, prefilter_sigma)
    y = to_y(x, eps_r)
    print(f"{LOG} {W}x{H} box ({box[0]:.1f},{box[1]:.1f},{box[2]:.1f}x{box[3]:.1f}) -> {ow}x{oh}; "
          f"noise {noise_mode}, clean {x0_filter}; out noise std {float(eps_r.std()):.3f}{note}")
    print(f"{LOG} input noise: {diag}")
    return y.to(noisy.dtype), x.to(denoised.dtype)


# ----------------------------------------------------------------------------
# Structure-tensor splat lift (latent-splat concept C4)
# ----------------------------------------------------------------------------

def _blur3(t, sigma=1.0):
    """Separable Gaussian blur of t [N, K, H, W] (replicate edges)."""
    import torch.nn.functional as F
    r = 2
    k = torch.exp(-0.5 * (torch.arange(-r, r + 1, dtype=torch.float32, device=t.device) / sigma) ** 2)
    k = k / k.sum()
    N, K, H, W = t.shape
    x = F.pad(t.reshape(N * K, 1, H, W), (r, r, r, r), mode="replicate")
    x = F.conv2d(x, k.view(1, 1, 1, -1))
    x = F.conv2d(x, k.view(1, 1, -1, 1))
    return x.view(N, K, H, W)


def structure_tensor(planes, sigma=1.0):
    """planes [N, C, H, W] -> (Jxx, Jxy, Jyy) [N, H, W], summed over channels and Gaussian-smoothed."""
    import torch.nn.functional as F
    p = F.pad(planes.float(), (1, 1, 1, 1), mode="replicate")
    gx = 0.5 * (p[..., 1:-1, 2:] - p[..., 1:-1, :-2])
    gy = 0.5 * (p[..., 2:, 1:-1] - p[..., :-2, 1:-1])
    J = torch.stack([(gx * gx).sum(1), (gx * gy).sum(1), (gy * gy).sum(1)], 1)     # [N, 3, H, W]
    J = _blur3(J, sigma)
    return J[:, 0], J[:, 1], J[:, 2]


def aniso_splat(x0, box, out_hw, recon_sigma=0.5, stretch=3.0, min_sigma=0.3, radius=2):
    """Edge-aligned splat resample: every source cell is a Gaussian whose covariance follows the local structure
    tensor (long along an edge, thin across it, round where flat); output = normalised sum of the footprints
    (splat and normalise). x0 [..., C, H, W] (channels at dim 1 for 4-D / 5-D latents)."""
    bx, by, bw, bh = [float(v) for v in box]
    oh, ow = out_hw
    H, W = x0.shape[-2], x0.shape[-1]
    shp = x0.shape
    if x0.ndim == 5:                                   # [B, C, T, H, W] -> planes per frame
        planes = x0.permute(0, 2, 1, 3, 4).reshape(-1, shp[1], H, W)
    elif x0.ndim == 4:
        planes = x0
    else:
        planes = x0.reshape(1, -1, H, W)
    planes = planes.float()
    N, C = planes.shape[:2]
    Jxx, Jxy, Jyy = structure_tensor(planes)
    tr = Jxx + Jyy
    det_term = torch.sqrt(((Jxx - Jyy) * 0.5) ** 2 + Jxy ** 2)
    l1 = 0.5 * tr + det_term                           # across-edge energy
    l2 = 0.5 * tr - det_term
    A = ((l1 - l2) / (l1 + l2 + 1e-8)).clamp(0, 1)     # anisotropy 0 (flat / corner) .. 1 (straight edge)
    # gradient direction e1 = (cos t, sin t); the edge runs along e2
    theta = 0.5 * torch.atan2(2 * Jxy, Jxx - Jyy)
    c, s_ = torch.cos(theta), torch.sin(theta)
    f = 1.0 + stretch * A
    s_across = (recon_sigma / f.sqrt()).clamp_min(min_sigma)
    s_along = recon_sigma * f.sqrt()
    # inverse covariance in (x, y): R diag(1/s_across^2, 1/s_along^2) R^T, R = [e1 e2]
    ia, ib = 1.0 / s_across ** 2, 1.0 / s_along ** 2
    Ixx = c * c * ia + s_ * s_ * ib
    Iyy = s_ * s_ * ia + c * c * ib
    Ixy = c * s_ * (ia - ib)
    # output pixel centres in source cell coordinates
    px = bx + (torch.arange(ow, device=x0.device, dtype=torch.float32) + 0.5) * (bw / ow) - 0.5
    py = by + (torch.arange(oh, device=x0.device, dtype=torch.float32) + 0.5) * (bh / oh) - 0.5
    PY, PX = torch.meshgrid(py, px, indexing="ij")
    base_x, base_y = PX.round().long(), PY.round().long()
    acc = torch.zeros(N, C, oh, ow, device=x0.device)
    wsum = torch.zeros(N, 1, oh, ow, device=x0.device)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            ix = (base_x + dx).clamp(0, W - 1)
            iy = (base_y + dy).clamp(0, H - 1)
            ex = PX - ix.float()
            ey = PY - iy.float()
            flat = (iy * W + ix).view(-1)
            g = lambda t: t.reshape(N, -1)[:, flat].view(N, oh, ow)
            q = g(Ixx) * ex * ex + 2 * g(Ixy) * ex * ey + g(Iyy) * ey * ey
            w = torch.exp(-0.5 * q).unsqueeze(1)                                   # [N, 1, oh, ow]
            vals = planes.reshape(N, C, -1)[:, :, flat].view(N, C, oh, ow)
            acc += w * vals
            wsum += w
    out = acc / wsum.clamp_min(1e-12)
    if x0.ndim == 5:
        out = out.view(shp[0], shp[2], C, oh, ow).permute(0, 2, 1, 3, 4)
    elif x0.ndim < 4:
        out = out.reshape(*shp[:-2], oh, ow)
    return out.to(x0.dtype)
