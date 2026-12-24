# loophr.py
#
# LoopHR (arXiv 2612.09152, "LoopHR: Efficient High-Resolution Image Generation via Detail-Aware Loop Allocation",
# code github.com/YeyingLab/LoopHR, MIT licence). The window geometry, the Hann blend window with its 1e-2 floor,
# the reflect-padded ideal FFT low-pass, the timestep-aligned reference trajectory with linear interpolation,
# the structure guidance, the velocity-change alignment, the flat-region mask and the detail-carrying reference
# follow loophr/highres.py (MIT, copyright the LoopHR authors).
#
# The model only ever sees its native size; a larger canvas is built in stages (2x, 4x ...):
#   1. Reference: the normal run at the native size; the clean prediction of every step is kept.
#   2. Each stage starts from the previous stage's clean prediction at sigma_s re-noised with fresh noise, then at
#      every step predicts the clean canvas from overlapping native windows (stride 1/2, Hann-weighted), and
#         P <- P + alpha (LP(P_ref) - LP(P))                 alpha = alpha0 * sigma / sigma_s (fades out)
#         d <- d + beta ((d_ref - d_ref_prev) - (d - d_prev))  velocity-change alignment, beta = beta0 * sigma/sigma_s
#      with P_ref the previous stage's clean prediction at the same sigma (upsampled) and an ideal low-pass whose
#      cutoff decays linearly over the stage. One Euler step is taken on the whole canvas.
#   3. Flat regions (window-scale |Laplacian| of the luminance below a threshold) take the reference instead of new
#      content in the later stages, so empty backgrounds don't fill with miniature copies of the subject; the last
#      stage returns the clean prediction there.
#   4. The next stage's reference keeps this stage's trajectory below the cutoff and takes the detail above it from
#      the image this stage produced.
#   Adaptive loop depth (the paper's Looped-DiT): every window runs min_loops passes; the top-q windows (q grows from
#   q_min to q_max over the stage) continue to max_loops.
#
# What differs here (ours, documented):
#   * Latent space instead of the paper's pixel-space model. The cutoff is given as a fraction of the reference's
#     Nyquist frequency on the stage canvas (the paper's pixel cutoffs 0.15 -> 0.05 at 1024 from a 512 reference are
#     0.6 -> 0.2 of that Nyquist; 0.10 -> 0.03 at 2048 are 0.4 -> 0.12; 0.075 -> 0.02 at 4096 are 0.3 -> 0.08).
#   * Times: the paper's t (0 = noise) is 1 - sigma; t_start 0.4 / 0.7 are sigma_start 0.6 / 0.3. The Euler step is
#     written on ComfyUI's derivative d = (x - P) / sigma, which is the paper's step for flow models and also works
#     for eps models.
#   * Adaptive depth works with a model patched by Loop Blocks (the pack's looped-block node): the windows that get
#     max_loops are those whose clean prediction changed most since the previous step (the paper ranks by the change
#     of the loop state between the last two passes, which ComfyUI doesn't expose). Without Loop Blocks every window
#     runs the model once. The loop-convergence alpha map (lam, alpha_max) is not available for the same reason.
#   * "whole canvas" mode runs one call on the full canvas per step (for models that handle large sizes) and keeps
#     the guidance; "native windows" is the paper.
#   * The flat mask needs the VAE (luminance); without it the flat rule is off.

import math

import torch
import torch.nn.functional as F

from .stereo import _coeffs, _euler, _reenter, renoise
from .canvas import to_raw

LOG = "[ZLD][LoopHR]"
WINDOW_FLOOR = 1e-2
MODES = ("native windows (paper)", "whole canvas")


# --------------------------------------------------------------------------------------------- helpers (ported)
def axis_starts(length, tile, stride):
    last = length - tile
    if last <= 0:
        return [0]
    s = list(range(0, last + 1, stride))
    if s[-1] != last:
        s.append(last)
    return s


def blend_window(h, w, device):
    def one(n):
        t = torch.arange(n, device=device, dtype=torch.float32)
        return (0.5 * (1.0 - torch.cos(2 * math.pi * (t + 0.5) / n))).clamp_min(WINDOW_FLOOR)
    return one(h)[:, None] * one(w)[None, :]


def lowpass(x, cutoff):
    """Ideal circular low-pass over the last two axes (cycles per cell, Nyquist 0.5), reflect-padded."""
    if cutoff <= 0:
        return torch.zeros_like(x)
    if cutoff >= math.sqrt(0.5):
        return x
    shp = x.shape
    x2 = x.float().reshape(-1, 1, shp[-2], shp[-1])
    H, W = shp[-2:]
    ph, pw = min(64, max(H // 4, 1)), min(64, max(W // 4, 1))
    ph, pw = min(ph, H - 1), min(pw, W - 1)
    p = F.pad(x2, (pw, pw, ph, ph), mode="reflect") if ph > 0 and pw > 0 else x2
    PH, PW = p.shape[-2:]
    fy = torch.fft.fftfreq(PH, device=x.device)[:, None]
    fx = torch.fft.rfftfreq(PW, device=x.device)[None, :]
    m = ((fy ** 2 + fx ** 2) <= cutoff ** 2).float()
    out = torch.fft.irfft2(torch.fft.rfft2(p) * m, s=(PH, PW))
    if ph > 0 and pw > 0:
        out = out[..., ph:ph + H, pw:pw + W]
    return out.reshape(shp).to(x.dtype)


def resize_hw(x, hw, mode="bicubic"):
    if tuple(x.shape[-2:]) == tuple(hw):
        return x
    shp = x.shape
    y = F.interpolate(x.float().reshape(-1, 1, shp[-2], shp[-1]) if x.ndim == 5 else x.float(), size=hw, mode=mode,
                      align_corners=False)
    if x.ndim == 5:
        return y.reshape(shp[0], shp[1], shp[2], hw[0], hw[1]).to(x.dtype)
    return y.to(x.dtype)


class Trajectory:
    """sigma -> clean prediction, linear in sigma, clamped at the ends."""

    def __init__(self, items):
        it = sorted(items.items())
        self.s = [k for k, _ in it]
        self.v = [v for _, v in it]

    def at(self, sigma, hw=None):
        s = float(sigma)
        if len(self.s) == 1 or s <= self.s[0]:
            v = self.v[0]
        elif s >= self.s[-1]:
            v = self.v[-1]
        else:
            import bisect
            i = bisect.bisect_right(self.s, s)
            s0, s1 = self.s[i - 1], self.s[i]
            w = (s - s0) / (s1 - s0)
            v = self.v[i - 1].float() * (1 - w) + self.v[i].float() * w
        v = v.float()
        return resize_hw(v, hw) if hw is not None else v


def flat_keep_mask(rgb, threshold):
    """rgb [N, H, W, 3] in 0..1 -> keep weight [1, 1, H, W] (0 = flat: take the reference)."""
    g = (rgb[:1, ..., :3].float() * torch.tensor([0.299, 0.587, 0.114])).sum(-1)[:, None]
    lap = (4 * g - g.roll(1, 2) - g.roll(-1, 2) - g.roll(1, 3) - g.roll(-1, 3)).abs()
    h = F.avg_pool2d(lap, 65, 1, 32, count_include_pad=False)
    w = ((h - threshold) / threshold).clamp(0, 1)
    for _ in range(3):
        w = F.avg_pool2d(w, 17, 1, 8, count_include_pad=False)
    return w


def detail_carrying(ref, image, cutoff):
    high = image.float() - lowpass(image.float(), cutoff)
    return Trajectory({s: lowpass(v.float(), cutoff) + resize_hw(high, v.shape[-2:]) for s, v in zip(ref.s, ref.v)})


# --------------------------------------------------------------------------------------------- loop depth
def loop_state_of(guider):
    try:
        from .loop_blocks import STATE_KEY
        return guider.model_patcher.model_options.get("transformer_options", {}).get(STATE_KEY)
    except Exception:  # noqa: BLE001
        return None


# --------------------------------------------------------------------------------------------- one stage
def _denoise(guider, ms, model, x, hint, sigma, seed):
    h = _reenter(guider, _euler(), ms, model, [x], [hint], torch.tensor([float(sigma), 0.0]), seed)
    return model.process_latent_in(h["out"].float()) if not getattr(h["out"], "is_nested", False) else None


def predict_canvas(guider, ms, model, x, hint, sigma, seed, native_hw, mode, stride_frac, loops=None, prev_pred=None,
                   q=1.0, stats=None):
    """Clean prediction of the whole canvas [B, C, (F,) H, W] at sigma."""
    H, W = x.shape[-2:]
    if mode == MODES[1] or (H <= native_hw[0] and W <= native_hw[1]):
        return _denoise(guider, ms, model, x, hint, sigma, seed)
    th, tw = min(native_hw[0], H), min(native_hw[1], W)
    ys = axis_starts(H, th, max(1, int(round(th * stride_frac))))
    xs = axis_starts(W, tw, max(1, int(round(tw * stride_frac))))
    coords = [(y, x0) for y in ys for x0 in xs]
    win = blend_window(th, tw, x.device)
    acc = torch.zeros_like(x, dtype=torch.float32)
    wsum = torch.zeros(H, W, device=x.device)
    hard = set()
    if loops is not None:
        st, kmin, kmax = loops
        if prev_pred is not None and kmax > kmin and q > 0:
            sc = []
            for (y, x0) in coords:
                a = prev_pred[0][..., y:y + th, x0:x0 + tw].float()
                b = prev_pred[1][..., y:y + th, x0:x0 + tw].float()
                sc.append(float((a - b).norm() / (b.norm() + 1e-8)))
            n_hard = min(len(coords), int(math.ceil(q * len(coords))))
            hard = set(sorted(range(len(coords)), key=lambda k: -sc[k])[:n_hard])
        elif prev_pred is None:
            hard = set(range(len(coords)))   # first step: no ranking yet, full depth everywhere
    for k, (y, x0) in enumerate(coords):
        if loops is not None:
            loops[0].k_override = loops[2] if k in hard else loops[1]
        try:
            p = _denoise(guider, ms, model, x[..., y:y + th, x0:x0 + tw].contiguous(),
                         hint[..., y:y + th, x0:x0 + tw].contiguous(), sigma, seed)
        finally:
            if loops is not None:
                loops[0].k_override = None
        acc[..., y:y + th, x0:x0 + tw] += p.float() * win
        wsum[y:y + th, x0:x0 + tw] += win
    if stats is not None:
        stats["windows"] = len(coords)
        stats["calls"] = stats.get("calls", 0) + len(coords)
        stats["hard"] = stats.get("hard", 0) + len(hard)
    return acc / wsum.clamp_min(1e-6)


def refine_stage(guider, ms, model, ref, canvas_hw, native_hw, sigma_start, steps, alpha0, beta0, cut0, cut1,
                 ref_scale, seed, mode, stride_frac, keep=None, final_blend=False, loops=None, q_range=(0.25, 1.0),
                 like=None, renoise_band=0.0):
    """One stage sigma_start -> 0 on the canvas. Returns (x, trajectory, info)."""
    ss = torch.linspace(float(sigma_start), 0.0, int(steps) + 1)
    r0 = ref.at(ss[0], canvas_hw)
    gen = torch.Generator().manual_seed(int(seed) + 4099)
    eps = torch.randn(r0.shape, generator=gen).to(r0)
    x = renoise(ms, float(ss[0]), r0, eps)
    nyq = 0.5 / max(ref_scale, 1.0)            # the reference's Nyquist on this canvas, cycles per cell
    prev_d = prev_dref = None
    traj = {}
    hist = []
    stats = {}
    pred = r0
    cover = None
    if renoise_band > 0 and mode != MODES[1] and (canvas_hw[0] > native_hw[0] or canvas_hw[1] > native_hw[1]):
        from .maxcd import coverage
        th, tw = min(native_hw[0], canvas_hw[0]), min(native_hw[1], canvas_hw[1])
        cover = coverage(axis_starts(canvas_hw[0], th, max(1, int(round(th * stride_frac)))),
                         axis_starts(canvas_hw[1], tw, max(1, int(round(tw * stride_frac)))), th, tw, *canvas_hw, x.device)
    for i in range(int(steps)):
        s0, s1 = float(ss[i]), float(ss[i + 1])
        prog = (sigma_start - s0) / max(sigma_start, 1e-6)
        q = q_range[0] + (q_range[1] - q_range[0]) * prog
        p_ref = ref.at(s0, canvas_hw).to(x)
        pr = predict_canvas(guider, ms, model, x, pred, s0, seed, native_hw, mode, stride_frac, loops,
                            (hist[-1], hist[-2]) if len(hist) >= 2 else None, q, stats)
        hist.append(pr.detach())
        del hist[:-2]
        if keep is not None:
            pr = keep * pr + (1 - keep) * p_ref
        a = alpha0 * s0 / max(sigma_start, 1e-6)
        c = (cut1 + (cut0 - cut1) * (1 - min(max(prog, 0.0), 1.0))) * nyq
        pred = pr + a * (lowpass(p_ref, c) - lowpass(pr, c)) if (alpha0 > 0 and c > 0) else pr
        d = (x - pred) / max(s0, 1e-6)
        d_ref = (x - p_ref) / max(s0, 1e-6)
        b = beta0 * s0 / max(sigma_start, 1e-6)
        if b > 0 and prev_d is not None:
            d = d + b * ((d_ref - prev_dref) - (d - prev_d))
        prev_d, prev_dref = d, d_ref
        x = x + (s1 - s0) * d
        if cover is not None and s1 > 0 and s0 > 0.2:
            # MaxCD (arXiv 2612.34797): fresh low-band noise where windows overlap; e = noise part of the state
            from .maxcd import renoise_overlap
            e = x + (1 - s1) * d
            x = x + s1 * (renoise_overlap(e, cover, renoise_band, gen) - e)
        traj[s0] = pred.detach()
    traj[0.0] = x.detach()
    stats["last_pred"] = pred.detach()
    if final_blend and keep is not None:
        x = keep * x + (1 - keep) * pred
    return x, Trajectory(traj), stats


# --------------------------------------------------------------------------------------------- the sampler
def _parse_list(text, n, default):
    vals = [v.strip() for v in str(text).split(",") if v.strip()]
    out = []
    for i in range(n):
        v = vals[i] if i < len(vals) else (vals[-1] if vals else None)
        out.append(float(v) if v is not None else default[min(i, len(default) - 1)])
    return out


PRESETS = {"steps": [30, 15, 15], "sigma_start": [0.6, 0.3, 0.3], "alpha0": [0.8, 0.4, 0.4],
           "beta0": [0.2, 0.15, 0.15], "cutoff": [0.6, 0.4, 0.3], "cutoff_end": [0.2, 0.12, 0.08]}


def loophr_sample(guider, sampler, sigmas, noise, latent, seed, scales="2,4", steps="", sigma_start="", alpha0="",
                  beta0="", cutoff="", cutoff_end="", mode=MODES[0], stride_frac=0.5, vae=None, flat_threshold=0.006,
                  min_loops=2, max_loops=4, q_min=0.25, q_max=1.0, callback=None, renoise_band=0.0):
    if getattr(latent, "is_nested", False):
        raise ValueError(f"{LOG} audio-video latents are not supported; use an image or video model")
    from .stereo import _run
    sc = [float(v) for v in str(scales).split(",") if v.strip()]
    if not sc:
        raise ValueError(f"{LOG} give at least one scale, e.g. '2' or '2,4'")
    n_st = len(sc)

    def pick(txt, key):
        if str(txt).strip():
            return _parse_list(txt, n_st, PRESETS[key])
        return [PRESETS[key][min(i, 2)] for i in range(n_st)]
    st_steps = [int(v) for v in pick(steps, "steps")]
    st_sig = pick(sigma_start, "sigma_start")
    st_a = pick(alpha0, "alpha0")
    st_b = pick(beta0, "beta0")
    st_c0 = pick(cutoff, "cutoff")
    st_c1 = pick(cutoff_end, "cutoff_end")

    rec = {}
    sig = sigmas.detach().clone().float()

    def cb(i, x0, x, tot):
        rec[float(sig[i])] = x0.detach().float()
        if callback is not None:
            callback(i, x0, x, tot)
    h = _run(guider, sampler, noise, latent, sig, seed, cb)
    ms, model = h["ms"], h["model"]
    base = model.process_latent_in(h["out"].float())
    rec[0.0] = base
    ref = Trajectory(rec)
    native = tuple(base.shape[-2:])
    loops = None
    lst = loop_state_of(guider)
    if lst is not None and mode == MODES[0] and max_loops > min_loops:
        loops = (lst, int(min_loops), int(max_loops))
    report = [f"reference {native[1]}x{native[0]} latent, {len(sig) - 1} steps"]
    keep_mask = None
    prev_scale = 1.0
    x = base
    for k, s in enumerate(sc):
        hw = (max(1, int(round(native[0] * s))), max(1, int(round(native[1] * s))))
        keep = None
        if keep_mask is not None and k >= 1:
            keep = F.interpolate(keep_mask, size=hw, mode="bilinear", align_corners=False)[0, 0].to(x)
        x, traj, stats = refine_stage(guider, ms, model, ref, hw, native, st_sig[k], st_steps[k], st_a[k], st_b[k],
                                      st_c0[k], st_c1[k], s / prev_scale, seed + 7 * (k + 1), mode, stride_frac,
                                      keep, final_blend=(k == n_st - 1 and keep is not None), loops=loops,
                                      q_range=(q_min, q_max), renoise_band=renoise_band)
        report.append(f"stage {k + 1}: {hw[1]}x{hw[0]} latent from sigma {st_sig[k]:.2f}, {st_steps[k]} steps, "
                      f"{stats.get('windows', 1)} window(s)/step, {stats.get('calls', st_steps[k])} model calls"
                      + (f", {stats.get('hard', 0)} at {max_loops} loops" if loops else ""))
        if k == 0 and vae is not None and flat_threshold > 0 and n_st > 1:
            try:
                img = vae.decode(model.process_latent_out(stats["last_pred"].float()))
                img = img.reshape(-1, *img.shape[-3:])
                keep_mask = flat_keep_mask(img.float().clamp(0, 1), flat_threshold)
                report.append(f"flat mask: {100 * float((keep_mask < 1e-3).float().mean()):.1f}% of the canvas "
                              f"takes the reference in later stages")
            except Exception as e:  # noqa: BLE001
                report.append(f"flat mask skipped ({e})")
        if k < n_st - 1:
            nyq = 0.5 / max(s / prev_scale, 1.0)
            ref = detail_carrying(traj, x, st_c0[k] * nyq)
        prev_scale = s
    return model.process_latent_out(x.float()), "\n".join(report)
