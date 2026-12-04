# h3_split_detail.py
#
# MiniMax H3 split-trajectory face detailer for ZLD node pack.
# Node classes live in node.py (H3SplitDetailSampler, H3EncodeToTemplate);
# this module holds the implementation they call.
#
# H3 Split Detail Sampler
#   Stage 1  full frame, sigma_max -> split_sigma (shared trajectory)
#   Detect   x0 prediction at the split -> H3 video VAE decode -> SAM3 video track
#            -> smoothed, fixed-size crop track with the frame's own aspect ratio
#   Branch   crop x0 -> upscale to the full canvas -> encode -> re-noise to split_sigma
#            (flow: x_t = (1 - s) x0 + s eps); the face branch inherits the full
#            branch's audio state so both see the same soundtrack
#   Stage 2  both branches run split_sigma -> 0 in lockstep chunks. H3's DiT
#            raises on batch > 1, so "batch 2" is realised as interleaved runs.
#            Every `sync_every` steps the face branch's x0 is warped back into the
#            full branch inside the mask (noise component preserved), so the
#            full frame's neck / hair / lighting adapts to the refined face.
#   Stitch   decode both, optional SAM3 re-track on the final frame, colour match,
#            feathered sub-pixel composite.
#
# H3 Encode To Template
#   V2V init for H3: encodes video onto the 17k+5 frame grid and returns a proper
#   NestedTensor AV latent (optionally with real audio encoded into the audio slot).
#
# Facts this file relies on (ComfyUI core, comfy_extras/nodes_minimax_h3.py and
# comfy/ldm/minimax/model.py):
#   * latent = NestedTensor((video [B,24,T,H/16,W/16], audio [B,32,2,T_a]))
#   * pixel frames per video latent cycle (1,4,4,4,4); valid lengths are 17k+5
#   * MiniMaxH3Model._forward raises for batch size != 1
#   * CONST sampling: a run ending at sigma s returns x_s / (1 - s), and a run
#     starting at s with zero noise multiplies its input by (1 - s), so split runs
#     chain exactly like SplitSigmas.

import copy
import json
import math

import torch
import torch.nn.functional as F

import comfy.model_management
import comfy.nested_tensor
import comfy.sample
import comfy.sampler_helpers
import comfy.utils
import latent_preview

from .h3 import (
    H3_VIDEO_LATENT_CHANNELS, H3_VAE_SPATIAL_FACTOR,
    h3_pixel_starts, h3_frame_count,
)

LOG = "[H3SplitDetail]"
LOG_ENCODE = "[H3EncodeToTemplate]"


# ----------------------------------------------------------------------------
# nested AV latent helpers
# ----------------------------------------------------------------------------
def _nested(tensors):
    return comfy.nested_tensor.NestedTensor(list(tensors))


def _is_nested(x):
    return getattr(x, "is_nested", False) and hasattr(x, "tensors")


def _split_av(samples):
    if _is_nested(samples):
        t = samples.unbind()
        return t[0], list(t[1:])
    return samples, []


# ----------------------------------------------------------------------------
# small tensor utils
# ----------------------------------------------------------------------------

def _gauss_kernel1d(sigma, device, dtype):
    r = max(1, int(math.ceil(3.0 * sigma)))
    x = torch.arange(-r, r + 1, device=device, dtype=dtype)
    k = torch.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum()


def gaussian_blur_2d(m, sigma):
    """m: [N,1,H,W] -> blurred, reflect padded, separable."""
    if sigma <= 0:
        return m
    k = _gauss_kernel1d(sigma, m.device, m.dtype)
    r = (k.numel() - 1) // 2
    r_h = min(r, m.shape[-2] - 1)
    r_w = min(r, m.shape[-1] - 1)
    kh = k[r - r_h: r + r_h + 1]
    kw = k[r - r_w: r + r_w + 1]
    m = F.pad(m, (r_w, r_w, 0, 0), mode="reflect") if r_w > 0 else m
    m = F.conv2d(m, (kw / kw.sum()).view(1, 1, 1, -1))
    m = F.pad(m, (0, 0, r_h, r_h), mode="reflect") if r_h > 0 else m
    m = F.conv2d(m, (kh / kh.sum()).view(1, 1, -1, 1))
    return m


def smooth_1d(values, sigma):
    """values: [N] float tensor -> gaussian smoothed with edge replication."""
    if sigma <= 0 or values.numel() < 2:
        return values
    k = _gauss_kernel1d(sigma, values.device, values.dtype)
    r = (k.numel() - 1) // 2
    v = F.pad(values.view(1, 1, -1), (r, r), mode="replicate")
    return F.conv1d(v, k.view(1, 1, -1)).view(-1)


def interp_missing(values, valid):
    """Linear interpolation over invalid entries, edge hold. values/valid: [N]."""
    n = values.numel()
    idx = torch.arange(n, dtype=torch.float64)
    vi = idx[valid]
    if vi.numel() == 0:
        return values
    vv = values[valid].double()
    out = torch.empty(n, dtype=torch.float64)
    for i in range(n):
        if valid[i]:
            out[i] = values[i]
            continue
        right = torch.searchsorted(vi, torch.tensor(float(i), dtype=torch.float64))
        if right <= 0:
            out[i] = vv[0]
        elif right >= vi.numel():
            out[i] = vv[-1]
        else:
            x0, x1 = vi[right - 1], vi[right]
            w = (i - x0) / (x1 - x0)
            out[i] = vv[right - 1] * (1 - w) + vv[right] * w
    return out.to(values.dtype)


# ----------------------------------------------------------------------------
# crop track
# ----------------------------------------------------------------------------

def compute_crop_track(masks, frame_w, frame_h, padding=1.5, min_frac=0.18, max_frac=0.9,
                       smooth_sigma=6.0, size_percentile=0.95, min_area_frac=0.0005):
    """
    masks: [N,H,W] (any res, normalised coords used) -> boxes [N,4] (x0,y0,cw,ch) in
    frame pixels, a fixed size with the frame's aspect ratio, smoothed centres.
    Returns (boxes, valid [N] bool) or (None, valid) if nothing was detected.
    """
    n, mh, mw = masks.shape
    sx, sy = frame_w / mw, frame_h / mh
    aspect = frame_w / frame_h

    cx = torch.zeros(n)
    cy = torch.zeros(n)
    need = torch.zeros(n)
    valid = torch.zeros(n, dtype=torch.bool)
    binm = masks > 0.5
    min_px = min_area_frac * mh * mw
    for i in range(n):
        m = binm[i]
        if m.sum() < max(1.0, min_px):
            continue
        ys = torch.nonzero(m.any(dim=1)).flatten()
        xs = torch.nonzero(m.any(dim=0)).flatten()
        x0, x1 = float(xs[0]) * sx, float(xs[-1] + 1) * sx
        y0, y1 = float(ys[0]) * sy, float(ys[-1] + 1) * sy
        cx[i], cy[i] = (x0 + x1) / 2, (y0 + y1) / 2
        need[i] = max(x1 - x0, (y1 - y0) * aspect)  # width of an aspect-matched box
        valid[i] = True

    if not bool(valid.any()):
        return None, valid

    cx = smooth_1d(interp_missing(cx, valid), smooth_sigma)
    cy = smooth_1d(interp_missing(cy, valid), smooth_sigma)

    nv = need[valid]
    q = float(torch.quantile(nv, size_percentile)) if nv.numel() > 1 else float(nv[0])
    cw = min(max(q * padding, min_frac * frame_w), max_frac * frame_w, float(frame_w))
    ch = cw / aspect
    if ch > frame_h:
        ch = float(frame_h)
        cw = ch * aspect

    x0 = (cx - cw / 2).clamp(0.0, frame_w - cw)
    y0 = (cy - ch / 2).clamp(0.0, frame_h - ch)
    boxes = torch.stack([x0, y0, torch.full_like(x0, cw), torch.full_like(y0, ch)], dim=1)
    return boxes, valid


# ----------------------------------------------------------------------------
# sub-pixel crop / paste via grid_sample
# ----------------------------------------------------------------------------

def _crop_grid(box, out_h, out_w, src_h, src_w, device):
    """grid sampling `box` of a src image onto an out_h x out_w canvas (align_corners=False)."""
    x0, y0, cw, ch = [float(v) for v in box]
    u = (torch.arange(out_w, device=device, dtype=torch.float32) + 0.5) / out_w
    v = (torch.arange(out_h, device=device, dtype=torch.float32) + 0.5) / out_h
    px = x0 + u * cw
    py = y0 + v * ch
    gx = px / src_w * 2.0 - 1.0
    gy = py / src_h * 2.0 - 1.0
    gy, gx = torch.meshgrid(gy, gx, indexing="ij")
    return torch.stack([gx, gy], dim=-1).unsqueeze(0)


def _paste_grid(box, dst_h, dst_w, device):
    """grid for sampling a box-sized source (normalised [-1,1] over the box) at every dst pixel."""
    x0, y0, cw, ch = [float(v) for v in box]
    px = torch.arange(dst_w, device=device, dtype=torch.float32) + 0.5
    py = torch.arange(dst_h, device=device, dtype=torch.float32) + 0.5
    gx = (px - x0) / cw * 2.0 - 1.0
    gy = (py - y0) / ch * 2.0 - 1.0
    gy, gx = torch.meshgrid(gy, gx, indexing="ij")
    return torch.stack([gx, gy], dim=-1).unsqueeze(0)


def crop_frames(frames, boxes, out_w, out_h, chunk=8, mode="bicubic"):
    """frames [N,H,W,C] -> per-frame box crops resampled to [N,out_h,out_w,C]."""
    n, h, w, c = frames.shape
    dev = comfy.model_management.get_torch_device()
    out = torch.empty((n, out_h, out_w, c), dtype=frames.dtype, device=frames.device)
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        src = frames[s:e].to(dev, torch.float32).movedim(-1, 1)
        grids = torch.cat([_crop_grid(boxes[i], out_h, out_w, h, w, dev) for i in range(s, e)], 0)
        r = F.grid_sample(src, grids, mode=mode, padding_mode="border", align_corners=False)
        out[s:e] = r.movedim(1, -1).clamp(0, 1).to(out.device, out.dtype)
    return out


def edge_window(h, w, margin_frac, device):
    """soft rectangular window, 1 inside and smoothly 0 at the borders. [1,1,h,w]"""
    if margin_frac <= 0:
        return torch.ones(1, 1, h, w, device=device)
    def ramp(n):
        m = max(1.0, margin_frac * n)
        x = torch.arange(n, device=device, dtype=torch.float32) + 0.5
        d = torch.minimum(x, n - x) / m
        d = d.clamp(0, 1)
        return d * d * (3 - 2 * d)
    return (ramp(h).view(-1, 1) * ramp(w).view(1, -1)).view(1, 1, h, w)


def paste_frames(base, face, boxes, masks, edge_margin=0.06, color_stats=None, chunk=8):
    """
    base [N,H,W,C], face [N,h,w,C] (crop canvas), boxes [N,4] in base pixels,
    masks [N,H,W] composite mask in base pixels -> composited [N,H,W,C].
    """
    n, H, W, C = base.shape
    dev = comfy.model_management.get_torch_device()
    out = torch.empty_like(base)
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        for i in range(s, e):
            x0, y0, cw, ch = [float(v) for v in boxes[i]]
            bw, bh = max(2, int(round(cw))), max(2, int(round(ch)))
            f = face[i:i + 1].to(dev, torch.float32).movedim(-1, 1)
            f = F.interpolate(f, size=(bh, bw), mode="bilinear", antialias=True, align_corners=False)
            win = edge_window(bh, bw, edge_margin, dev)
            src = torch.cat([f, win], 1)
            g = _paste_grid(boxes[i], H, W, dev)
            warped = F.grid_sample(src, g, mode="bilinear", padding_mode="zeros", align_corners=False)
            wf, wv = warped[:, :C], warped[:, C:C + 1]
            if color_stats is not None:
                mu_f, sd_f, mu_t, sd_t, strength = color_stats
                matched = (wf - mu_f.view(1, -1, 1, 1)) / sd_f.view(1, -1, 1, 1) * sd_t.view(1, -1, 1, 1) + mu_t.view(1, -1, 1, 1)
                wf = wf + strength * (matched - wf)
            b = base[i:i + 1].to(dev, torch.float32).movedim(-1, 1)
            m = masks[i:i + 1].to(dev, torch.float32).unsqueeze(1) * wv
            r = b * (1 - m) + wf.clamp(0, 1) * m
            out[i] = r[0].movedim(0, -1).to(out.device, out.dtype)
    return out


def color_match_stats(base, face, boxes, masks, strength, sample_every=4):
    """clip-level per-channel mean/std of the warped face vs the base inside the mask."""
    n, H, W, C = base.shape
    dev = comfy.model_management.get_torch_device()
    fs, ts = [], []
    for i in range(0, n, max(1, sample_every)):
        x0, y0, cw, ch = [float(v) for v in boxes[i]]
        bw, bh = max(2, int(round(cw))), max(2, int(round(ch)))
        f = face[i:i + 1].to(dev, torch.float32).movedim(-1, 1)
        f = F.interpolate(f, size=(bh, bw), mode="bilinear", antialias=True, align_corners=False)
        g = _paste_grid(boxes[i], H, W, dev)
        wf = F.grid_sample(torch.cat([f, torch.ones_like(f[:, :1])], 1), g, mode="bilinear",
                           padding_mode="zeros", align_corners=False)
        sel = (masks[i].to(dev) > 0.5) & (wf[0, C] > 0.99)
        if sel.sum() < 16:
            continue
        fs.append(wf[0, :C][:, sel])
        ts.append(base[i].to(dev, torch.float32).movedim(-1, 0)[:, sel])
    if not fs:
        return None
    fcat, tcat = torch.cat(fs, 1), torch.cat(ts, 1)
    return (fcat.mean(1), fcat.std(1).clamp(min=1e-4), tcat.mean(1), tcat.std(1).clamp(min=1e-4), strength)


def prepare_composite_mask(masks, grow_px, feather_px, temporal=1):
    """masks [N,H,W] -> grown, feathered, temporally averaged [N,H,W] in 0..1."""
    m = (masks > 0.5).float().unsqueeze(1)
    if grow_px > 0:
        k = 2 * int(grow_px) + 1
        m = F.max_pool2d(m, k, stride=1, padding=int(grow_px))
    if feather_px > 0:
        m = gaussian_blur_2d(m, feather_px / 2.0)
    m = m[:, 0]
    if temporal > 0 and m.shape[0] > 1:
        p = F.pad(m.unsqueeze(0).unsqueeze(0), (0, 0, 0, 0, temporal, temporal), mode="replicate")
        m = F.avg_pool3d(p, (2 * temporal + 1, 1, 1), stride=1)[0, 0]
    return m.clamp(0, 1)


# ----------------------------------------------------------------------------
# latent-space sync (face x0 -> full x0 inside the mask, noise preserved)
# ----------------------------------------------------------------------------

def latent_face_delta(x0_full, x0_face, boxes, masks, stride=H3_VAE_SPATIAL_FACTOR, edge_margin=0.08):
    """
    x0_full/x0_face: video latents [1,C,T,h,w] (out-space). boxes in pixels [N,4],
    masks [N,H,W] pixel composite mask (any res). Returns delta [1,C,T,h,w] such that
    x0_full + delta has the face branch's prediction inside the mask.
    """
    _, c, t, h, w = x0_full.shape
    dev = x0_full.device
    starts = h3_pixel_starts(t)
    nfr = boxes.shape[0]
    delta = torch.zeros_like(x0_full)
    for k in range(t):
        a, b = starts[k], min(starts[k + 1], nfr)
        a = min(a, nfr - 1)
        b = max(b, a + 1)
        mid = (a + b - 1) // 2
        x0, y0, cw, ch = [float(v) / stride for v in boxes[mid]]
        lb = (x0, y0, cw, ch)
        bw, bh = max(1, int(round(cw))), max(1, int(round(ch)))
        src = x0_face[:, :, k].to(dev, torch.float32)
        src = F.interpolate(src, size=(bh, bw), mode="area")
        win = edge_window(bh, bw, edge_margin, dev)
        warped = F.grid_sample(torch.cat([src, win], 1), _paste_grid(lb, h, w, dev),
                               mode="bilinear", padding_mode="zeros", align_corners=False)
        wsrc, wwin = warped[:, :c], warped[:, c:]
        mk = masks[a:b].to(dev, torch.float32).amax(0, keepdim=True).unsqueeze(1)
        mk = F.adaptive_avg_pool2d(mk, (h, w)) if mk.shape[-2:] != (h, w) else mk
        weight = (mk * wwin).clamp(0, 1)
        delta[:, :, k] = (weight * (wsrc - x0_full[:, :, k].float())).to(delta.dtype)
    return delta


# ----------------------------------------------------------------------------
# SAM3
# ----------------------------------------------------------------------------

def _sam3_text_prompts(conditioning, device, dtype):
    try:
        from comfy_extras.nodes_sam3 import _extract_text_prompts
        return [(e, m) for e, m, _ in _extract_text_prompts(conditioning, device, dtype)]
    except Exception:
        emb = conditioning[0][0].to(device=device, dtype=dtype)
        mask = conditioning[0][1].get("attention_mask")
        mask = mask.to(device) if mask is not None else torch.ones(emb.shape[0], emb.shape[1], dtype=torch.int64, device=device)
        return [(emb, mask)]


def sam3_track_masks(sam3_model, sam3_cond, frames, threshold=0.5, object_index=-1, detect_interval=1, max_objects=4):
    """frames [N,H,W,C] -> masks [N,H,W] for one tracked object (largest by default)."""
    from comfy.ldm.sam3.tracker import unpack_masks
    n, h, w, _ = frames.shape
    comfy.model_management.load_model_gpu(sam3_model)
    device = comfy.model_management.get_torch_device()
    dtype = sam3_model.model.get_dtype()
    net = sam3_model.model.diffusion_model
    prompts = _sam3_text_prompts(sam3_cond, device, dtype)
    result = net.forward_video(images=frames[..., :3].movedim(-1, 1), initial_masks=None,
                               pbar=comfy.utils.ProgressBar(n), text_prompts=prompts,
                               new_det_thresh=threshold, max_objects=max_objects,
                               detect_interval=detect_interval, target_device=device, target_dtype=dtype)
    packed = result.get("packed_masks")
    out_dev = comfy.model_management.intermediate_device()
    if packed is None or packed.shape[1] == 0:
        return torch.zeros(n, h, w, device=out_dev), 0
    n_obj = packed.shape[1]
    per = [unpack_masks(packed[:, j]).float() for j in range(n_obj)]
    if 0 <= object_index < n_obj:
        sel = per[object_index]
    else:
        sel = max(per, key=lambda m: float(m.sum()))
    m = F.interpolate(sel.unsqueeze(1), size=(h, w), mode="bilinear", align_corners=False)[:, 0]
    return m.to(out_dev), n_obj


# ----------------------------------------------------------------------------
# sampling helpers
# ----------------------------------------------------------------------------

def strip_keyframes(conds):
    """drop full-frame keyframe guides (they would fight the crop); keep refs/text."""
    out = []
    for c in conds:
        c = c.copy()
        c.pop("minimax_keyframes", None)
        out.append(c)
    return out


def make_face_guider(guider, face_positive=None, keep_keyframes=False):
    g = copy.copy(guider)
    g.original_conds = dict(guider.original_conds)
    if face_positive is not None:
        g.original_conds["positive"] = comfy.sampler_helpers.convert_cond(face_positive)
    elif not keep_keyframes and "positive" in g.original_conds:
        g.original_conds["positive"] = strip_keyframes(g.original_conds["positive"])
    if not keep_keyframes and "negative" in g.original_conds:
        g.original_conds["negative"] = strip_keyframes(g.original_conds["negative"])
    return g


def run_segment(guider, latent, noise, sampler, sigmas, seed, store):
    """
    One sampling run on a nested AV latent. latent / returned samples are in
    out-space and follow comfy's split convention (y = x_s / (1 - s)).
    store["x0"] receives the last out-space x0 prediction (nested).
    """
    model = guider.model_patcher.model
    preview = latent_preview.prepare_callback(guider.model_patcher, sigmas.shape[-1] - 1, None)

    def callback(step, x0, x, total):
        store["x0_raw"] = x0
        preview(step, x0, x, total)

    out = guider.sample(noise, latent, sampler, sigmas, denoise_mask=None, callback=callback,
                        disable_pbar=not comfy.utils.PROGRESS_BAR_ENABLED, seed=seed)
    out = out.to(comfy.model_management.intermediate_device())
    if "x0_raw" in store:
        x0 = store.pop("x0_raw")
        if out.is_nested and not x0.is_nested:
            x0 = _nested(comfy.utils.unpack_latents(x0, [t.shape for t in out.unbind()]))
        store["x0"] = model.process_latent_out(x0.to(torch.float32)).to(comfy.model_management.intermediate_device())
    return out


def decode_video(vae, video_latent):
    img = vae.decode(video_latent)
    if img.ndim == 5:
        img = img.reshape(-1, img.shape[-3], img.shape[-2], img.shape[-1])
    return img[..., :3]


def encode_video_to(vae, frames, latent_t):
    """encode frames onto exactly latent_t video latents (pads/trims on the 17k+5 grid)."""
    need = h3_frame_count(latent_t)
    if frames.shape[0] < need:
        frames = torch.cat([frames, frames[-1:].repeat(need - frames.shape[0], 1, 1, 1)], 0)
    frames = frames[:need]
    z = vae.encode(frames[..., :3])
    if z.ndim == 4:
        z = z.unsqueeze(0)
    if z.shape[2] > latent_t:
        z = z[:, :, :latent_t]
    elif z.shape[2] < latent_t:
        z = torch.cat([z, z[:, :, -1:].repeat(1, 1, latent_t - z.shape[2], 1, 1)], 2)
    return z


# ----------------------------------------------------------------------------
# H3 Split Detail Sampler
# ----------------------------------------------------------------------------

def h3_split_detail_sample(noise, guider, sampler, sigmas, latent_image, vae, sam3_model, sam3_conditioning,
                           split_sigma, crop_padding, min_crop_frac, track_smoothing, sync_every, sync_strength,
                           share_audio, mask_grow, mask_feather, retrack_final, color_match, sam3_threshold,
                           object_index, face_positive=None, face_mask=None, crop_noise="fresh", noise_share=1.0,
                           crop_source="vae"):
    """Returns (latent, face_latent, images, face_images, composite_mask, crop_info)."""

    samples = latent_image["samples"]
    if not _is_nested(samples) or samples.tensors[0].ndim != 5 or samples.tensors[0].shape[1] != H3_VIDEO_LATENT_CHANNELS:
        raise ValueError(f"{LOG} expects a MiniMax H3 AV latent (NestedTensor video+audio).")
    if samples.tensors[0].shape[0] != 1:
        raise ValueError(f"{LOG} H3 supports batch size 1.")

    sig = sigmas.detach().float().cpu()
    if sig.numel() < 3:
        raise ValueError(f"{LOG} need at least 2 steps.")
    idx = next((i for i in range(1, sig.numel()) if float(sig[i]) <= split_sigma), None)
    if idx is None or idx >= sig.numel() - 1:
        # Short / distilled schedules can jump straight from above split_sigma to 0.
        # Split at the last nonzero sigma instead so stage 2 still gets one step.
        idx = sig.numel() - 2
        print(f"{LOG} no sigma between {split_sigma} and 0 in this schedule; splitting at the last "
              f"nonzero sigma {float(sig[idx]):.4f} instead (stage 2 gets 1 step).")
    s_split = float(sig[idx])
    stage1, stage2 = sigmas[: idx + 1], sigmas[idx:]
    seed = int(getattr(noise, "seed", 0))
    inter = comfy.model_management.intermediate_device()

    # ---------------- stage 1 ----------------
    print(f"{LOG} stage 1: {idx} steps to sigma {s_split:.4f}; stage 2: {stage2.numel() - 1} steps")
    store = {}
    base = latent_image.copy()
    y_full = run_segment(guider, samples, noise.generate_noise(base), sampler, stage1, seed, store)
    x0_split = store.get("x0", y_full)
    x0_video, _ = _split_av(x0_split)
    _, T, lh, lw = x0_video.shape[1:]

    # ---------------- detect ----------------
    frames_x0 = decode_video(vae, x0_video.to(inter)).to(inter)
    N, H, W, _ = frames_x0.shape
    if face_mask is not None:
        det = face_mask
        if det.ndim == 2:
            det = det.unsqueeze(0)
        if det.shape[0] != N:
            ii = torch.linspace(0, det.shape[0] - 1, N).round().long()
            det = det[ii]
        det = det.to(inter).float()
        n_obj = 1
    else:
        det, n_obj = sam3_track_masks(sam3_model, sam3_conditioning, frames_x0, sam3_threshold, object_index)
    boxes, valid = compute_crop_track(det, W, H, padding=crop_padding, min_frac=min_crop_frac,
                                      smooth_sigma=track_smoothing)

    if boxes is None:
        print(f"{LOG} no face found at the split; finishing the full frame only.")
        y_full = run_segment(guider, y_full, comfy.sample.prepare_empty_noise(y_full), sampler, stage2, seed + 1, {})
        img = decode_video(vae, _split_av(y_full)[0].to(inter))
        out = latent_image.copy()
        out["samples"] = y_full
        zeros = torch.zeros(img.shape[0], img.shape[1], img.shape[2], device=inter)
        return (out, out, img, img, zeros, json.dumps({"detected": False}))

    zoom = W / float(boxes[0, 2])
    print(f"{LOG} tracked {n_obj} object(s); face in {int(valid.sum())}/{N} frames; crop "
          f"{float(boxes[0, 2]):.0f}x{float(boxes[0, 3]):.0f}px -> {W}x{H} ({zoom:.2f}x zoom)")
    if zoom < 1.4:
        print(f"{LOG} warning: face already fills the frame; the face branch adds little detail.")

    # missing-face frames: zero the mask so the full branch shows through there
    det = det * valid.view(-1, 1, 1).to(det.dtype)
    sync_mask = prepare_composite_mask(det, mask_grow, mask_feather, temporal=1)

    # ---------------- branch ----------------
    # latent frame t <- pixel frame ii[t]; latent boxes in latent cells
    ii = torch.linspace(0, boxes.shape[0] - 1, T).round().long()
    fx, fy = lw / float(W), lh / float(H)
    lboxes = [(float(boxes[k, 0]) * fx, float(boxes[k, 1]) * fy, float(boxes[k, 2]) * fx, float(boxes[k, 3]) * fy)
              for k in ii.tolist()]
    if crop_source == "latent_ewa":
        from .splat_resample import resample_clean
        del frames_x0
        xv = x0_video.to(inter, torch.float32)
        face_x0 = torch.stack([resample_clean(xv[:, :, t], lboxes[t], (lh, lw), "ewa") for t in range(T)], 2)
    else:
        face_frames = crop_frames(frames_x0, boxes, W, H)
        del frames_x0
        face_x0 = encode_video_to(vae, face_frames, T).to(inter, torch.float32)
    full_video_y, full_rest = _split_av(y_full)
    if crop_noise == "splat":
        from .splat_resample import noise_from_state, splat_crop_noise
        e_full = noise_from_state(full_video_y.to(inter, torch.float32), x0_video.to(inter, torch.float32),
                                  sigma=s_split, model=guider.model_patcher.model)
        gen = torch.Generator(device="cpu").manual_seed(int(seed) + 7)
        eps = torch.stack([splat_crop_noise(e_full[:, :, t], lboxes[t], (lh, lw), noise_share, gen) for t in range(T)], 2)
        eps = eps.to(face_x0.dtype)
        print(f"{LOG} face noise: splat-resampled from the full frame (share {noise_share:.2f})")
    else:
        eps = comfy.sample.prepare_noise(face_x0, seed + 7)
    face_latent = _nested([face_x0] + [t.clone() for t in full_rest])
    face_noise = _nested([eps] + [torch.zeros_like(t) for t in full_rest])
    face_guider = make_face_guider(guider, face_positive)

    # ---------------- stage 2 (lockstep) ----------------
    steps2 = stage2.numel() - 1
    chunk = steps2 if sync_every <= 0 else max(1, sync_every)
    y_face = None
    pos, ci = 0, 0
    while pos < steps2:
        end = min(steps2, pos + chunk)
        seg = stage2[pos: end + 1]
        s_end = float(seg[-1])
        sf, sc = {}, {}
        y_full = run_segment(guider, y_full, comfy.sample.prepare_empty_noise(y_full), sampler, seg,
                             seed + 1000 + 2 * ci, sf)
        if y_face is None:
            y_face = run_segment(face_guider, face_latent, face_noise, sampler, seg, seed + 1001, sc)
        else:
            y_face = run_segment(face_guider, y_face, comfy.sample.prepare_empty_noise(y_face), sampler, seg,
                                 seed + 1001 + 2 * ci, sc)
        pos, ci = end, ci + 1

        if sync_every > 0 and pos < steps2 and s_end > 0 and "x0" in sf and "x0" in sc and sync_strength > 0:
            fv, frest = _split_av(y_full)
            x0f = _split_av(sf["x0"])[0]
            x0c = _split_av(sc["x0"])[0]
            d = latent_face_delta(x0f.to(inter, torch.float32), x0c.to(inter, torch.float32), boxes, sync_mask)
            fv = fv + sync_strength * d.to(fv.dtype)
            y_full = _nested([fv] + frest)
            if share_audio:
                cv, crest = _split_av(y_face)
                y_face = _nested([cv] + [t.clone() for t in frest])
            print(f"{LOG} sync @ sigma {s_end:.4f}")

    # ---------------- stitch ----------------
    full_v, _ = _split_av(y_full)
    face_v, _ = _split_av(y_face)
    full_img = decode_video(vae, full_v.to(inter)).to(inter)
    face_img = decode_video(vae, face_v.to(inter)).to(inter)
    n = min(full_img.shape[0], face_img.shape[0], boxes.shape[0])
    full_img, face_img, boxes_n = full_img[:n], face_img[:n], boxes[:n]

    comp_src = det[:n]
    if retrack_final and face_mask is None:
        fm, _ = sam3_track_masks(sam3_model, sam3_conditioning, full_img, sam3_threshold, object_index)
        if float(fm.sum()) > 0:
            _, v2 = compute_crop_track(fm, W, H)
            comp_src = fm * v2.view(-1, 1, 1).to(fm.dtype)
    comp_mask = prepare_composite_mask(comp_src, mask_grow, mask_feather, temporal=1)

    stats = color_match_stats(full_img, face_img, boxes_n, comp_mask, color_match) if color_match > 0 else None
    stitched = paste_frames(full_img, face_img, boxes_n, comp_mask, color_stats=stats)

    out = latent_image.copy()
    out.pop("noise_mask", None)
    out["samples"] = y_full
    face_out = latent_image.copy()
    face_out.pop("noise_mask", None)
    face_out["samples"] = y_face
    info = {"detected": True, "split_sigma": s_split, "zoom": zoom, "frames": n,
            "crop_w": float(boxes[0, 2]), "crop_h": float(boxes[0, 3]),
            "boxes": [[round(float(v), 2) for v in b] for b in boxes_n],
            "crop_noise": crop_noise, "crop_source": crop_source}
    return (out, face_out, stitched, face_img, comp_mask, json.dumps(info))


# ----------------------------------------------------------------------------
# H3 Encode To Template
# ----------------------------------------------------------------------------

def h3_encode_to_template(pixels, vae, template_latent, pad_mode, audio=None, audio_vae=None):
    """Returns (latent, source_frames)."""
    tmpl = template_latent["samples"]
    video_t, rest = _split_av(tmpl)
    if video_t.ndim != 5:
        raise ValueError(f"{LOG_ENCODE} template must be an H3 latent, got {tuple(video_t.shape)}")
    _, _, T, lh, lw = video_t.shape
    need = h3_frame_count(T)
    src = pixels.shape[0]

    H, W = lh * H3_VAE_SPATIAL_FACTOR, lw * H3_VAE_SPATIAL_FACTOR
    px = pixels[..., :3]
    if px.shape[1] != H or px.shape[2] != W:
        print(f"{LOG_ENCODE} resizing {px.shape[2]}x{px.shape[1]} -> {W}x{H}")
        px = comfy.utils.common_upscale(px.movedim(-1, 1), W, H, "lanczos", "center").movedim(1, -1).clamp(0, 1)
    if px.shape[0] > need:
        print(f"{LOG_ENCODE} {src} frames > template's {need}; trimming (raise the template length to keep all).")
        px = px[:need]
    elif px.shape[0] < need:
        extra = need - px.shape[0]
        if pad_mode == "reflect" and px.shape[0] > 1:
            pad = px.flip(0)[1:]
            while pad.shape[0] < extra:
                pad = torch.cat([pad, pad.flip(0)], 0)
            pad = pad[:extra]
        else:
            pad = px[-1:].repeat(extra, 1, 1, 1)
        px = torch.cat([px, pad], 0)

    z = encode_video_to(vae, px, T).to(video_t.device, video_t.dtype)
    out_rest = [t.clone() for t in rest]
    if audio is not None and audio_vae is not None and out_rest:
        from comfy_extras.nodes_minimax_h3 import _encode_ref_audio
        a, _ = _encode_ref_audio(audio_vae, audio)
        ta = out_rest[0].shape[-1]
        a = a[..., :ta] if a.shape[-1] >= ta else torch.cat([a, torch.zeros(*a.shape[:-1], ta - a.shape[-1], dtype=a.dtype, device=a.device)], -1)
        out_rest[0] = a.to(out_rest[0].device, out_rest[0].dtype)

    out = dict(template_latent)
    out.pop("noise_mask", None)
    out["samples"] = _nested([z] + out_rest) if rest else z
    return (out, src)
