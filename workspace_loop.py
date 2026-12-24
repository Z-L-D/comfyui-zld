# workspace_loop.py
#
# Workspace Loop: repeat the middle blocks of a video model as one group during the first denoising calls.
# From "A Place to Think: The Reasoning Workspace of Video Generators" (arXiv 2612.32314; no code released).
#
# The paper finds a band of blocks (blocks 9-14 of a 30-block model) and the first calls of the run where the model works
# out what will happen, and gives it more passes:   h <- blocks_a..b(h), R times, where only the middle frames are carried
# from pass to pass and the first and last latent frames are set back to what they were when they entered the band.
#
# What to expect: with frozen weights, as here, the paper measures a small gain (46.0 -> 49.3% of mazes solved at eight
# passes, inside the error bars). Its large gains (82-86%) come from training the loop. This node is the frozen version.
#
# Loop Blocks (LoopHR and others) repeats each block on its own; this node repeats the whole band in order.

import torch

from .loop_blocks import _as_list, _grid_candidates, _match_grid, _rebuild, _split_out, find_blocks, parse_blocks

LOG = "[ZLD][WorkspaceLoop]"


class State:
    def __init__(self, passes, frac, keep_ends):
        self.passes, self.frac, self.keep_ends = int(passes), float(frac), bool(keep_ends)
        self.active = False
        self.grid = None
        self.calls = {}
        self.first = None           # hidden state entering the band
        self.note = None
        self.loops = 0


def _locate(args, kwargs):
    """Where a block takes its hidden state: ('arg', 0), a keyword, or the (img, txt) pair of double blocks."""
    if args and (torch.is_tensor(args[0]) or isinstance(args[0], (tuple, list))):
        return 0
    if "img" in kwargs and "txt" in kwargs:
        return ("img", "txt")
    return next((k for k in ("hidden_states", "x", "img") if k in kwargs), None)


def _get(where, args, kwargs):
    return args[0] if where == 0 else tuple(kwargs[k] for k in where) if isinstance(where, tuple) else kwargs[where]


def _call(rec, state):
    fwd, block, where, args, kwargs, idx = rec
    state = _rebuild(state, [t.clone() for t in _as_list(state)])        # some blocks add in place
    if idx is not None:         # the options dict is shared by all blocks; give each block its own index back
        fix = lambda v: dict(v, block_index=idx) if isinstance(v, dict) and "block_index" in v else v
        args, kwargs = tuple(fix(v) for v in args), {k: fix(v) for k, v in kwargs.items()}
    if where == 0:
        return fwd(block, state, *args[1:], **kwargs)
    if isinstance(where, tuple):
        return fwd(block, *args, **{**kwargs, **dict(zip(where, _as_list(state)))})
    return fwd(block, *args, **{**kwargs, where: state})


def _reset_ends(st, state, first):
    """Put the first and last latent frame back to their values at the entry of the band."""
    out = []
    for t, t0 in zip(_as_list(state), _as_list(first)):
        L = t.shape[1] if t.ndim == 3 else (t.shape[0] if t.ndim == 2 else 0)
        g = _match_grid(st, L) if L else None
        if g is None or g[1] < 3:
            out.append(t)
            continue
        off, gt, gh, gw = g[:4]
        n = gh * gw
        ix = torch.cat([torch.arange(off, off + n), torch.arange(off + (gt - 1) * n, off + gt * n)]).to(t.device)
        t = t.clone()
        t.index_copy_(t.ndim - 2, ix, t0.index_select(t.ndim - 2, ix))
        out.append(t)
        st.note = "first and last latent frame reset each pass"
    return _rebuild(state, out)


def make_forward(block, st, j, lo, hi):
    fwd = type(block).forward

    def forward(*args, **kwargs):
        if not st.active:
            return fwd(block, *args, **kwargs)
        where = _locate(args, kwargs)
        if where is None:
            return fwd(block, *args, **kwargs)
        state = _get(where, args, kwargs)
        L = _as_list(state)[0].shape[-2]
        if any(isinstance(v, int) and not isinstance(v, bool) and v == L for v in list(args) + list(kwargs.values())):
            return fwd(block, *args, **kwargs)      # a text / reference prefix run on its own (Qwen-Image 2.1), cached for later
        if j == lo:
            st.calls = {}
            st.first = _rebuild(state, [t.detach().clone() for t in _as_list(state)])
        idx = next((v["block_index"] for v in list(args) + list(kwargs.values()) if isinstance(v, dict) and "block_index" in v), None)
        st.calls[j] = (fwd, block, where, args, kwargs, idx)
        out = fwd(block, *args, **kwargs)
        if j != hi or len(st.calls) != hi - lo + 1:
            return out
        calls, st.calls = st.calls, {}
        z, pack = _split_out(out, state)
        if z is None:
            print(f"{LOG} {type(block).__name__}: the block output does not match its input; no loop")
            st.active = False
            return out
        for _ in range(st.passes - 1):
            if st.keep_ends:
                z = _reset_ends(st, z, st.first)
            for k in range(lo, hi + 1):
                z, pack = _split_out(_call(calls[k], z), z)
        st.loops += 1
        st.first = None
        return pack(z)
    return forward


def make_wrapper(st, prev):
    from .guidance_utils import schedule_position

    def wrapper(apply_model, args):
        x, t, c = args["input"], args["timestep"], args["c"]
        i, n, _ = schedule_position(t, {"transformer_options": c.get("transformer_options", {})})
        st.active = i is None or i < max(1, round(st.frac * n))
        if st.active:
            shapes = getattr(getattr(apply_model, "__self__", None), "latent_shapes", None)
            v = x
            if shapes and len(shapes) > 1 and x.ndim == 3:
                import comfy.utils
                v = comfy.utils.unpack_latents(x, shapes)[0]
            st.grid = _grid_candidates(v)
        try:
            return prev(apply_model, args) if prev is not None else apply_model(x, t, **c)
        finally:
            st.active = False
            st.calls, st.first = {}, None
    return wrapper


def band(found, blocks, start, end):
    """Block positions of the band; it stays inside one block list (double and single blocks can't be mixed)."""
    n = len(found)
    if (blocks or "").strip().lower() not in ("", "auto"):
        sel = parse_blocks(blocks, n)
        if not sel:
            raise ValueError(f"{LOG} no such block")
        lo, hi = sel[0], sel[-1]
    else:
        lo = min(n - 1, int(round(start * n)))
        hi = max(lo, min(n - 1, int(round(end * n)) - 1))
    paths = [p for p, _, _ in found]
    main = max(set(paths[lo:hi + 1]), key=paths[lo:hi + 1].count)
    inside = [j for j in range(lo, hi + 1) if paths[j] == main]
    return inside[0], inside[-1]


def apply_workspace_loop(model, passes=2, steps=0.22, start=0.3, end=0.5, blocks="auto", keep_ends=True):
    m = model.clone()
    found = find_blocks(m.model.diffusion_model)
    if not found:
        raise ValueError(f"{LOG} could not find this model's transformer blocks")
    lo, hi = band(found, blocks, start, end)
    st = State(passes, steps, keep_ends)
    for j in range(lo, hi + 1):
        path, i, mod = found[j]
        m.add_object_patch(f"diffusion_model.{path}.{i}.forward", make_forward(mod, st, j, lo, hi))
    m.set_model_unet_function_wrapper(make_wrapper(st, m.model_options.get("model_function_wrapper")))
    print(f"{LOG} blocks {lo}-{hi} of {len(found)} run {passes} times in the first {100 * steps:.0f}% of the steps")
    return m, st
