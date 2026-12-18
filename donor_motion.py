# donor_motion.py
#
# Donor Motion Window: borrow the motion of an earlier MiniMax H3 clip for a new one, training-free.
#
# Clean-room re-implementation of the idea published as "H3 Latent Steer" (randallvollen-boop/h3-latent-steer,
# write-up of 16 Dec 2026). That repository is GPL-3.0; nothing here is taken from its code. Only the idea, as
# described in its README and write-up, is re-implemented on ComfyUI's own MiniMax H3 keyframe payload:
#
#   1. The donor clip's saved latent is added to the sequence as keyframe conditioning tokens at the same time
#      positions as the clip being made (all of it, or chosen latent frames: "slots").
#   2. The new clip starts from pure noise with its own prompt (and optional reference image).
#   3. The donor is present only for a window of sampling steps (write-up default: steps 0-2 of 8), then dropped.
#   4. Inside the window, only the listed blocks (default 0-19 of 50) can see the donor. In the other blocks the
#      clip's own tokens (text, audio, video, references) are masked from the donor rows.
# The rationale in the write-up: early steps and early blocks set layout and motion, later ones set the look.
# Write-up numbers (one render each, 8-step distilled H3, 864x480, 192 frames): motion match 0.42 -> 0.64 (monk,
# lag removed), 0.51 -> 0.56 (clown, hard cut kept); render time ~1.6x a plain run.
#
# How it works here:
#   * A DIFFUSION_MODEL wrapper appends the donor keyframes to the call's minimax_payload (keyframe list, the
#     packed condition latents and a rebuilt PackedLayout) only while the step is inside the window. Outside the
#     window the call is untouched, so those steps cost nothing extra.
#   * An optimized_attention_override hides the donor rows outside the listed blocks: non-donor queries attend
#     over the non-donor keys only (an exact key mask, done by slicing, no dense mask), donor queries attend over
#     everything. Any override already installed by another node runs inside it.
#   * Step index: from the sigma being evaluated against the run's sigmas. Inside a Ranged Guider the whole run's
#     sigmas are used, so the window keeps its meaning (this is a model patch, not a guider).
#
# Pack additions: donor audio (off by default; the write-up uses video only), a strength-free "slots" syntax with
# ranges ("0-8,12"), and the Motion Match measure (motion_match()) from the write-up's description: frame
# differences averaged over a 4x4 grid, correlated between the clips across all frames, plus a lag search.

import re

import torch

import comfy.patcher_extension

LOG = "[ZLD][DonorMotion]"
WRAPPER_KEY = "zld_donor_motion"
ROWS_KEY = "zld_donor_rows"


def parse_index_list(text, n, name="slots"):
    """'all' | '0,5,10' | '0-19' | '' -> sorted list of indices in [0, n) (None for 'all')."""
    t = (text or "").strip().lower()
    if t in ("", "all", "*"):
        return None
    out = set()
    for part in re.split(r"[,\s]+", t):
        if not part:
            continue
        m = re.fullmatch(r"(-?\d+)\s*-\s*(-?\d+)", part)
        if m:
            a, b = int(m.group(1)), int(m.group(2))
            out.update(range(min(a, b), max(a, b) + 1))
        elif re.fullmatch(r"-?\d+", part):
            out.add(int(part))
        else:
            raise ValueError(f"{LOG} can't read {name} '{text}' (use 'all', '0,5,10' or '0-19').")
    bad = [i for i in out if i < 0 or i >= n]
    if bad:
        raise ValueError(f"{LOG} {name} {sorted(bad)} out of range 0-{n - 1}.")
    return sorted(out)


def _h3_latents(latent):
    s = latent["samples"]
    if getattr(s, "is_nested", False):
        ts = list(s.tensors)
    elif isinstance(s, (list, tuple)):
        ts = list(s)
    else:
        ts = [s]
    v = ts[0]
    if v.ndim != 5 or v.shape[1] != 24:
        raise ValueError(f"{LOG} the donor must be a MiniMax H3 latent (24-channel video stream); got {tuple(v.shape)}.")
    a = ts[1] if len(ts) > 1 else None
    return v, a


def _pixel_starts(latent_t):
    from .h3 import h3_pixel_starts
    return h3_pixel_starts(latent_t)


class DonorMotion:
    def __init__(self, donor_video, donor_audio, slots, start_step, end_step, blocks, hide_outside, use_audio):
        self.video = donor_video.float().cpu()
        self.audio = donor_audio.float().cpu() if (donor_audio is not None and use_audio) else None
        self.slots_text = slots
        self.start, self.end = int(start_step), int(end_step)
        self.blocks_text = blocks
        self.hide = bool(hide_outside)
        self._kf_cache = {}
        self._layout_cache = {}
        self.log = {}

    # ---------------------------------------------------------------- donor keyframes for a target shape
    def keyframes(self, latent_t, lat_h, lat_w):
        key = (latent_t, lat_h, lat_w)
        if key in self._kf_cache:
            return self._kf_cache[key]
        v = self.video
        if v.shape[3] != lat_h or v.shape[4] != lat_w:
            raise ValueError(f"{LOG} donor is {v.shape[4] * 16}x{v.shape[3] * 16}, the clip is {lat_w * 16}x{lat_h * 16}: "
                             f"they must match (H3 places the donor rows on the clip's own spatial grid).")
        T = min(v.shape[2], latent_t)
        slots = parse_index_list(self.slots_text, T)
        starts = _pixel_starts(latent_t)
        kfs = []
        if slots is None:
            kf = {"resolved_frame_index": 0, "latent": v[:, :, :T].contiguous(), "zld_donor": True}
            if self.audio is not None:
                kf["audio_latent"] = self.audio
            kfs.append(kf)
        else:
            for j, k in enumerate(slots):
                kf = {"resolved_frame_index": starts[k], "latent": v[:, :, k:k + 1].contiguous(), "zld_donor": True}
                kfs.append(kf)
            if self.audio is not None:
                kfs.append({"resolved_frame_index": 0, "audio_latent": self.audio, "zld_donor": True})
        if T < v.shape[2]:
            print(f"{LOG} donor has {v.shape[2]} latent frames, the clip {latent_t}: using the first {T}.")
        self._kf_cache[key] = kfs
        return kfs

    def step_of(self, transformer_options):
        to = transformer_options
        sig = to.get("sigmas")
        run = to.get("zld_run_sigmas") if to.get("zld_ranged") else None
        sched = run if run is not None else to.get("sample_sigmas")
        if sig is None or sched is None:
            return 0
        s = float(sig.flatten()[0])
        sched = sched.flatten().float().cpu()
        return int(torch.argmin((sched[:-1] - s).abs()))

    # ---------------------------------------------------------------- wrapper
    def wrapper(self, executor, x, timestep, context, transformer_options, **kwargs):
        step = self.step_of(transformer_options)
        if not (self.start <= step <= self.end):
            self.log.setdefault(step, False)
            return executor(x, timestep, context, transformer_options, **kwargs)
        import comfy.ldm.minimax.model as mm
        import comfy.model_base as mb
        payload = dict(kwargs.get("minimax_payload") or {})
        video_x = x[0]
        lt, lh, lw = video_x.shape[2], (video_x.shape[3] + 1) // 2 * 2, (video_x.shape[4] + 1) // 2 * 2
        donor = self.keyframes(lt, video_x.shape[3], video_x.shape[4])
        base_kfs = [k for k in (payload.get("keyframes") or []) if not k.get("zld_donor")]
        kfs = base_kfs + donor
        payload["keyframes"] = kfs
        payload.update(mb.MiniMaxH3._cond_latents(kfs, payload.get("refs")))
        sig = (context.shape[1], lt, lh, lw, x[1].shape[-1], len(base_kfs), id(payload.get("refs")))
        lay = self._layout_cache.get(sig)
        if lay is None:
            lay = mm.PackedLayout(context.shape[1], lt, lh, lw, x[1].shape[-1], keyframes=kfs, refs=payload.get("refs"))
            self._layout_cache = {sig: lay}
        payload["layout"] = lay
        # donor rows: the cond / cond_audio segments added for the donor (they follow the base keyframes' segments)
        cond_segs = [(a, b, k) for a, b, k in lay.segments if k in ("cond", "cond_audio")]
        n_base = sum((1 if kf.get("latent") is not None else 0) + (1 if kf.get("audio_latent") is not None else 0)
                     for kf in base_kfs)
        rows = [(a, b) for a, b, _ in cond_segs[n_base:]]
        kwargs["minimax_payload"] = payload
        to = dict(transformer_options)
        to[ROWS_KEY] = (rows, lay.seq_len)
        blocks = parse_index_list(self.blocks_text, 100000, "blocks")
        to["zld_donor_blocks"] = None if blocks is None else set(blocks)
        if self.hide and blocks is not None:
            prev = to.get("optimized_attention_override")
            to["optimized_attention_override"] = make_override(prev)
        self.log[step] = True
        return executor(x, timestep, context, to, **kwargs)


def make_override(prev=None):
    def call(func, *a, **kw):
        if prev is not None:
            return prev(func, *a, **kw)
        return func(*a, **kw)

    def override(func, *args, **kwargs):
        to = kwargs.get("transformer_options") or {}
        info = to.get(ROWS_KEY)
        blocks = to.get("zld_donor_blocks")
        bi = to.get("block_index")
        if info is None or blocks is None or bi is None or bi in blocks or len(args) < 4:
            return call(func, *args, **kwargs)
        rows, S = info
        q, k, v, heads = args[:4]
        sr = bool(kwargs.get("skip_reshape", False))
        dim = 2 if sr else 1
        if q.shape[dim] != S or k.shape[dim] != S or not rows:
            return call(func, *args, **kwargs)
        dev = q.device
        is_d = torch.zeros(S, dtype=torch.bool, device=dev)
        for a, b in rows:
            is_d[a:b] = True
        keep = (~is_d).nonzero().flatten()
        don = is_d.nonzero().flatten()
        sel = lambda t, idx: t.index_select(dim, idx)
        kw = dict(kwargs)
        out_keep = call(func, sel(q, keep), sel(k, keep), sel(v, keep), heads, *args[4:], **kw)
        out_don = call(func, sel(q, don), k, v, heads, *args[4:], **kw)
        # output layout: [B, S, inner] unless skip_output_reshape ([B, heads, S, d])
        odim = 2 if kwargs.get("skip_output_reshape", False) else 1
        shape = list(out_keep.shape)
        shape[odim] = S
        out = out_keep.new_empty(shape)
        out.index_copy_(odim, keep, out_keep)
        out.index_copy_(odim, don, out_don)
        return out

    return override


def patch_model(model, donor_latent, slots="all", start_step=0, end_step=2, blocks="0-19", hide_outside=True,
                use_audio=False):
    v, a = _h3_latents(donor_latent)
    dm = DonorMotion(v, a, slots, start_step, end_step, blocks, hide_outside, use_audio)
    m = model.clone()
    m.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, WRAPPER_KEY, dm.wrapper)
    print(f"{LOG} donor {tuple(v.shape)}, slots '{slots}', steps {start_step}-{end_step}, blocks '{blocks}'"
          f"{' (hidden elsewhere)' if hide_outside else ''}{', with audio' if (use_audio and a is not None) else ''}")
    return m, dm


# --------------------------------------------------------------------------- motion match measure

def _motion_series(frames, grid=4):
    """frames [T, H, W, C] in 0..1 -> [T-1, grid*grid] mean absolute frame difference per cell."""
    x = frames[..., :3].float().mean(-1)                     # luma-ish [T, H, W]
    d = (x[1:] - x[:-1]).abs().unsqueeze(1)                  # [T-1, 1, H, W]
    return torch.nn.functional.adaptive_avg_pool2d(d, grid).flatten(1)


def _corr(a, b):
    a = a.flatten().double()
    b = b.flatten().double()
    a = a - a.mean()
    b = b - b.mean()
    den = (a.norm() * b.norm()).clamp_min(1e-12)
    return float((a * b).sum() / den)


def motion_match(a, b, grid=4, max_lag=24):
    """Correlation of where movement happens, frame by frame (1 = identical, 0 = unrelated), at lag 0 and the
    best lag in [-max_lag, max_lag] (positive lag: b moves later than a)."""
    if a.shape[1:3] != b.shape[1:3]:
        b = torch.nn.functional.interpolate(b.movedim(-1, 1).float(), size=a.shape[1:3], mode="bilinear",
                                            align_corners=False).movedim(1, -1)
    sa, sb = _motion_series(a, grid), _motion_series(b, grid)
    n = min(sa.shape[0], sb.shape[0])
    sa, sb = sa[:n], sb[:n]
    score0 = _corr(sa, sb)
    best, best_lag = score0, 0
    for lag in range(-max_lag, max_lag + 1):
        if lag == 0 or n - abs(lag) < 8:
            continue
        x, y = (sa[:n - lag], sb[lag:]) if lag > 0 else (sa[-lag:], sb[:n + lag])
        c = _corr(x, y)
        if c > best:
            best, best_lag = c, lag
    return score0, best, best_lag, n
