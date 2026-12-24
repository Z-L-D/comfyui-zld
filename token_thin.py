# Masked Token Thinning for MiniMax H3 (video and image models).
#
# In a masked edit (inpaint, clothing swap, object replace) only the masked area is regenerated; the rest is
# pasted back from the source. Yet every block still runs every background token. This patch keeps all tokens in
# the mask (plus a margin and a soft falloff, plus neighbouring latent frames) and only a fraction of the far
# background, on a fixed ordered-dither pattern, inside a middle range of blocks. Text, reference, condition and
# audio rows are never dropped. The shortened sequence keeps each row's own RoPE position and modulation row.
#
# Idea credit: knoic/ComfyUI-H3-MaskAcceleration (read 20 Dec 2026). That repository has no licence file, so this
# is an independent implementation of the idea, not a port of its code. Additions here:
#   * skipped_rows = "reuse_delta": a skipped row does not just carry its pre-range features through the range; it
#     gets the change (out - in) the same row received across the range on the last full step for the same
#     condition, which keeps the background's evolution instead of freezing it (costs memory for those rows).
#   * full_first_steps (needed by reuse_delta, and it lets the layout settle) as well as full_last_steps.
#   * chains with any earlier double_block patch on the same blocks instead of refusing to run.
#   * mask source "auto" reads the sampler's video denoise mask; a MASK input overrides it.
#   * run log (output/zld_runs/<log_tag>.jsonl): compute_fraction = rows actually run in the range / total.
#
# Values the original leaves fixed and that are exposed here: background density (1/16 steps of a 4x4 Bayer
# matrix), margin, fade width, temporal radius, the block range.

import logging
import math

import torch
import torch.nn.functional as F

from . import runlog

TAG = "[TokenThin]"
BAYER4 = torch.tensor([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]], dtype=torch.float32)


def _h3_frame_spans(t):
    """Pixel frames per latent frame in H3's repeating 1/4/4/4/4 grouping."""
    return [1 if i % 5 == 0 else 4 for i in range(t)]


def _grid_from_frames(frames, t, h, w, per_frame):
    """frames [F,1,H,W] (1 = protect) -> [t or 1, h, w] max-pooled onto the token grid."""
    g = F.adaptive_max_pool2d(frames.float(), (h, w))[:, 0]
    if not per_frame or g.shape[0] == 1:
        return g.amax(0, keepdim=True)
    if g.shape[0] == t:
        return g
    spans = _h3_frame_spans(t)
    if sum(spans) == g.shape[0]:
        return torch.stack([p.amax(0) for p in g.split(spans)])
    logging.warning(f"{TAG} mask has {g.shape[0]} frames, which matches neither {t} latent frames nor "
                    f"{sum(spans)} pixel frames; using the union of all frames")
    return g.amax(0, keepdim=True)


def protection(fg, margin, fade, curve="cosine", radius=0):
    """fg [T,h,w] bool -> weights in [0,1]: 1 inside the mask and its margin, falling to 0 over `fade` tokens,
    then spread to `radius` neighbouring latent frames with linearly falling strength."""
    T, h, w = fg.shape
    x = fg.float()[:, None]
    # chessboard-free Euclidean-ish distance by repeated 3x3 dilation (distance in tokens, capped)
    cap = margin + fade + 1
    dist = torch.full((T, h, w), float(cap))
    cur = x
    dist[fg] = 0.0
    for d in range(1, cap):
        cur = F.max_pool2d(cur, 3, 1, 1)
        newly = (cur[:, 0] > 0) & (dist >= cap)
        dist[newly] = float(d)
    if fade <= 0:
        wgt = (dist <= margin).float()
    else:
        u = ((dist - margin) / (fade + 1)).clamp(0, 1)
        wgt = (1 + torch.cos(math.pi * u)) / 2 if curve == "cosine" else 1 - u
    wgt[~fg.any(-1).any(-1)] = 0.0
    out = wgt.clone()
    for off in range(1, min(radius + 1, T)):
        s = 1 - off / (radius + 1)
        out[off:] = torch.maximum(out[off:], wgt[:-off] * s)
        out[:-off] = torch.maximum(out[:-off], wgt[off:] * s)
    return out


def keep_rows(grid, t, h, w, background_keep, margin, fade, curve, radius):
    """grid [t or 1, h, w] protection source -> LongTensor of kept video row indices (row-major t,h,w),
    or None when nothing would be dropped / the mask is empty or full."""
    fg = grid > 0.01
    if not bool(fg.any()) or bool(fg.all()):
        return None
    wgt = protection(fg, margin, fade, curve, radius)
    by, bx = torch.arange(h)[:, None] % 4, torch.arange(w)[None, :] % 4
    pattern = BAYER4[by, bx]
    density = background_keep + (1 - background_keep) * wgt              # [T', h, w]
    keep = pattern[None] < torch.round(16 * density)
    keep = keep.expand(t, h, w) if keep.shape[0] == 1 else keep
    if bool(keep.all()):
        return None
    return torch.nonzero(keep.reshape(-1)).flatten()


class _State:
    def __init__(self):
        self.reset()

    def reset(self):
        self.calls = self.thinned = 0
        self.rows_run = self.rows_total = 0
        self.delta = {}          # cond key -> (skip_idx tensor, delta rows)
        self.events = []


def patch_model(model, background_keep=0.25, margin_tokens=1, fade_tokens=5, fade_curve="cosine",
                temporal_radius=1, per_frame_mask=True, start_percent=10, end_percent=90,
                full_first_steps=1, full_last_steps=1, skipped_rows="reuse_delta", mask=None,
                invert_mask=False, log_tag=""):
    import comfy.patcher_extension as pe
    try:
        import comfy.model_prefetch as prefetch
        pause = getattr(prefetch, "pause_malloc_graph", None)
    except Exception:
        pause = None

    net = model.get_model_object("diffusion_model")
    if not any(c.__name__ == "MiniMaxH3Model" for c in type(net).__mro__):
        raise ValueError(f"{TAG} needs a native MiniMax H3 model (video or image)")
    if tuple(getattr(net, "patch_size", (1, 2, 2))) != (1, 2, 2):
        raise ValueError(f"{TAG} expects patch size (1, 2, 2)")
    n = len(net.blocks)
    first, end = round(n * start_percent / 100), round(n * end_percent / 100)
    end = min(max(end, first + 1), n)

    manual = None
    if mask is not None:
        m = mask.detach().reshape(-1, *mask.shape[-2:]).float().cpu()
        manual = (1 - m) if invert_mask else m
        if not torch.isfinite(manual).all() or float(manual.max()) <= 0.01 or float(manual.min()) > 0.01:
            logging.warning(f"{TAG} mask is empty, full or invalid; the patch does nothing")
            return model

    st = _State()
    key = "_zld_token_thin"
    cache = {}

    def selection(t, h, w, auto_mask):
        if manual is not None:
            ck = ("manual", t, h, w)
            if ck not in cache:
                g = _grid_from_frames(manual[:, None], t, h, w, per_frame_mask)
                cache[ck] = keep_rows(g, t, h, w, background_keep, margin_tokens, fade_tokens, fade_curve, temporal_radius)
            return cache[ck]
        if not torch.is_tensor(auto_mask) or auto_mask.ndim != 5:
            return None
        am = auto_mask[0, 0].detach().float()
        if am.shape[0] != t:
            return None
        am = 1 - am if invert_mask else am
        ck = ("auto", t, h, w, am.shape, float(am.sum()), float((am * torch.arange(am.numel()).reshape(am.shape)).sum()))
        if ck not in cache:
            if len(cache) > 8:
                cache.clear()
            g = F.pad(am[:, None], (0, 2 * w - am.shape[-1], 0, 2 * h - am.shape[-2]), mode="replicate")
            g = _grid_from_frames(g.cpu(), t, h, w, per_frame_mask)
            cache[ck] = keep_rows(g, t, h, w, background_keep, margin_tokens, fade_tokens, fade_curve, temporal_radius)
        return cache[ck]

    def capture(executor, x, timestep, context, transformer_options, *args, **kwargs):
        opts = dict(transformer_options)
        opts["_zld_thin_mask"] = kwargs.get("denoise_mask")
        return executor(x, timestep, context, opts, *args, **kwargs)

    def step_of(opts):
        sched, sig = opts.get("sample_sigmas"), opts.get("sigmas")
        if sched is None or sig is None:
            return None, None
        s = int((sched.float().cpu() - float(sig.max())).abs().argmin())
        return s, len(sched) - 1

    def cond_key(opts):
        u = opts.get("uuids")
        if u:
            return tuple(str(v) for v in u)
        return tuple(opts.get("cond_or_uncond", []) or [0])

    def compact(args, vid):
        lay = args["layout"]
        a, b, kind = lay.segments[-1]
        x, mods, rope = args["img"], args["mod_segments"], args["rope_freqs"]
        if kind != "video" or b != x.shape[0] or tuple(mods[-1][:2]) != (a, b) or rope.shape[1] != b:
            raise ValueError(f"{TAG} unexpected packed layout (other model build?)")
        idx = torch.cat((torch.arange(a, device=x.device), vid + a))
        row = mods[-1][2]
        if torch.is_tensor(row) and row.ndim:
            row = row.index_select(0, vid.to(row.device))
        return idx, mods[:-1] + [(a, a + vid.numel(), row)], rope.index_select(1, idx)

    def make_route(i, prev):
        def run(args, extra):
            if prev is not None:
                return prev(args, extra)
            return extra["original_block"](args)

        def route(args, extra):
            opts = args["transformer_options"]
            if i == first:
                opts.pop(key, None)
                if opts.get("seamless_tiling") or opts.get("torus"):
                    return run(args, extra)
                st.calls += 1
                lay = args["layout"]
                t, hh, ww = lay.signature[1], lay.signature[2] // 2, lay.signature[3] // 2
                vid = selection(t, hh, ww, opts.get("_zld_thin_mask"))
                a, b, _ = lay.segments[-1]
                step, total = step_of(opts)
                full_step = vid is None or step is None or step < full_first_steps or step > total - 1 - full_last_steps
                ck = cond_key(opts)
                if full_step:
                    st.rows_run += b
                    st.rows_total += b
                    if vid is not None and skipped_rows == "reuse_delta":
                        keepm = torch.zeros(b - a, dtype=torch.bool)
                        keepm[vid.cpu()] = True
                        skip = torch.nonzero(~keepm).flatten().to(args["img"].device) + a
                        opts[key] = ("record", ck, skip, args["img"].index_select(0, skip))
                    return run(args, extra)
                st.thinned += 1
                dev = args["img"].device
                ctx = pause() if pause is not None else None
                if ctx is not None:
                    ctx.__enter__()
                try:
                    vid_d = vid.to(dev)
                    idx, mods, rope = compact(args, vid_d)
                    full = args["img"]
                finally:
                    if ctx is not None:
                        ctx.__exit__(None, None, None)
                st.rows_run += idx.numel()
                st.rows_total += b
                opts[key] = ("thin", ck, full, idx, mods, rope)
                if len(st.events) < runlog.MAX_EVENTS:
                    st.events.append({"step": step, "kept": int(idx.numel()), "rows": int(b)})
            state = opts.get(key)
            if state is None:
                return run(args, extra)
            if state[0] == "record":
                out = run(args, extra)
                if i == end - 1:
                    _, ck, skip, before = state
                    st.delta[ck] = (skip, (out["img"].index_select(0, skip) - before))
                    opts.pop(key, None)
                return out
            _, ck, full, idx, mods, rope = state
            try:
                img = full.index_select(0, idx) if i == first else args["img"]
                out = run(dict(args, img=img, mod_segments=mods, rope_freqs=rope), extra)
                if i == end - 1:
                    res = full
                    if skipped_rows == "reuse_delta" and ck in st.delta:
                        skip, d = st.delta[ck]
                        if skip.numel() and int(skip.max()) < res.shape[0]:
                            res.index_add_(0, skip, d.to(res.dtype))
                    out = dict(out)
                    out["img"] = res.index_copy_(0, idx, out["img"])
                return out
            finally:
                if i == end - 1:
                    opts.pop(key, None)
        return route

    patched = model.clone()
    existing = patched.model_options.get("transformer_options", {}).get("patches_replace", {}).get("dit", {})
    for i in range(first, end):
        patched.set_model_patch_replace(make_route(i, existing.get(("double_block", i))), "dit", "double_block", i)
    if manual is None:
        patched.add_wrapper_with_key(pe.WrappersMP.DIFFUSION_MODEL, "zld_token_thin_mask", capture)

    settings = dict(background_keep=background_keep, margin_tokens=margin_tokens, fade_tokens=fade_tokens,
                    fade_curve=fade_curve, temporal_radius=temporal_radius, per_frame_mask=per_frame_mask,
                    blocks=[first, end], full_first_steps=full_first_steps, full_last_steps=full_last_steps,
                    skipped_rows=skipped_rows, mask="manual" if manual is not None else "auto")

    def on_end():
        frac_rows = st.rows_run / max(st.rows_total, 1)
        span = (end - first) / n
        frac = 1 - span * (1 - frac_rows)
        head = (f"{TAG} {st.thinned}/{st.calls} model calls thinned; rows run in blocks [{first},{end}) "
                f"{frac_rows:.1%}; estimated compute {frac:.1%} of full")
        print(head)
        runlog.emit(log_tag, "MaskedTokenThinning", head, metrics={"calls": st.calls, "thinned": st.thinned,
                    "row_fraction": frac_rows}, compute_fraction=frac, settings=settings, events=st.events)
        st.reset()

    runlog.attach_flush(patched, "zld_token_thin", on_start=st.reset, on_end=on_end)
    return patched
