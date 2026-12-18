"""Helpers that connect this pack to the ObsSplat video upscaler
(latrixlabs/ComfyUI-ObsSplat, Apache-2.0). Nothing from ObsSplat is copied or
imported here: these nodes only compute the numbers its nodes need.

ObsSplat facts relied on (from its README and nodes.py, 17 Dec 2026):
  * ObsSplatUpscaleROI takes a static low-res box y0, x0, y1, x1 (pixels,
    end-exclusive) and returns a (y1-y0)*scale x (x1-x0)*scale video.
  * time_scale ts turns T frames into (T-1)*ts + 1 frames, so the frame rate
    becomes fps*ts and the clip loses (ts-1)/(fps*ts) seconds at the end.
  * MiniMax H3 / LTX video lengths are 1 + 4k frames (k >= 0) at the latent
    temporal stride of 4.
"""
import math

import torch


def roi_from_mask(mask, threshold=0.5, pad=0.1, aspect="free", multiple=8,
                  min_size=32, frame_h=None, frame_w=None):
    """Union box over every frame of a [T,H,W] (or [H,W]) mask.

    pad is a fraction of the box size added on each side. aspect "frame"
    keeps the video's aspect ratio, "square" makes it square, "free" keeps
    the padded box. The box is grown to a multiple of `multiple` pixels and
    to at least min_size, then shifted (not shrunk) to stay inside the frame.
    Returns (y0, x0, y1, x1) and a note.
    """
    m = mask if mask.ndim == 3 else mask[None]
    H, W = int(m.shape[1]), int(m.shape[2])
    if frame_h:
        H = int(frame_h)
    if frame_w:
        W = int(frame_w)
    on = (m > threshold).any(0)
    if not bool(on.any()):
        return (0, 0, H, W), "mask is empty: using the whole frame"
    ys = torch.nonzero(on.any(1)).flatten()
    xs = torch.nonzero(on.any(0)).flatten()
    y0, y1 = float(ys.min()), float(ys.max()) + 1
    x0, x1 = float(xs.min()), float(xs.max()) + 1
    return fit_box(y0, x0, y1, x1, H, W, pad, aspect, multiple, min_size)


def fit_box(y0, x0, y1, x1, H, W, pad=0.1, aspect="free", multiple=8, min_size=32):
    cy, cx = (y0 + y1) / 2, (x0 + x1) / 2
    h = (y1 - y0) * (1 + 2 * pad)
    w = (x1 - x0) * (1 + 2 * pad)
    if aspect == "square":
        h = w = max(h, w)
    elif aspect == "frame":
        r = W / H
        if w / h < r:
            w = h * r
        else:
            h = w / r
    mult = max(1, int(multiple))

    def snap(v, lim):
        v = max(float(min_size), v)
        v = math.ceil(v / mult) * mult
        return int(min(v, lim - lim % mult if lim >= mult else lim))

    h, w = snap(h, H), snap(w, W)
    Y0 = int(round(cy - h / 2))
    X0 = int(round(cx - w / 2))
    Y0 = min(max(0, Y0), H - h)
    X0 = min(max(0, X0), W - w)
    note = f"box y0={Y0} x0={X0} y1={Y0 + h} x1={X0 + w} ({w}x{h} of {W}x{H})"
    return (Y0, X0, Y0 + h, X0 + w), note


def timing(frames, fps, time_scale):
    ts = max(1, int(time_scale))
    out = (int(frames) - 1) * ts + 1
    return out, float(fps) * ts


def frames_for_target(target_frames, time_scale, stride=4):
    """Smallest 1 + stride*k input length whose ObsSplat output reaches target."""
    ts = max(1, int(time_scale))
    need = math.ceil((int(target_frames) - 1) / ts) + 1
    k = max(0, math.ceil((need - 1) / stride))
    t = 1 + stride * k
    return t, (t - 1) * ts + 1


def fit_audio(audio, seconds):
    """Trim or zero-pad an AUDIO dict to exactly `seconds`."""
    wav = audio["waveform"]
    sr = int(audio["sample_rate"])
    n = int(round(seconds * sr))
    if wav.shape[-1] >= n:
        wav = wav[..., :n]
    else:
        wav = torch.nn.functional.pad(wav, (0, n - wav.shape[-1]))
    return {"waveform": wav, "sample_rate": sr}
