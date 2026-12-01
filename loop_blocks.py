# loop_blocks.py
#
# Training-free hidden-state refinement ("looped flow matching", arXiv 2608.29160).
#
#   Dense Token Loop: each selected transformer block is re-run on its own
#   output K times with a damped residual update,
#       Z(0) = h,  Z(r) = Z(r-1) + (lambda / K) * (Block(Z(r-1)) - Z(r-1)),  h' = Z(K)
#   (K = 1, lambda = 1 is the ordinary block). Blocks are looped one after the
#   other (layerwise). Only on the early part of sampling: progress i/(N-1) <= end.
#
#   Loop Guidance: v = v_base + g * (v_loop - v_base), two forwards per call.
#
# The block's own call signature is kept: the "state" is the block's first
# hidden-state argument (a tensor, or a tuple of tensors for LTX-2's A/V
# blocks); every other argument (time embedding, RoPE, masks, KV caches) is
# passed unchanged on every round.

import torch

import comfy.patcher_extension

LOG = "[ZLD]"
STATE_KEY = "zld_loop_state"
WRAPPER_KEY = "zld_loop_blocks"

# (attribute path, how to count) in the order they run; the first ones found are used
BLOCK_PATHS = [
    ["double_blocks", "single_blocks"],     # Flux / Flux.2 / Klein
    ["joint_blocks"],                       # SD3
    ["transformer_blocks"],                 # Qwen-Image, LTX-2
    ["layers"],                             # MOSS
    ["blocks"],                             # MiniMax H3, Wan
    ["decoder.layers"],                     # ACE-Step
    ["model.layers"],                       # YuE 2
]


def find_blocks(dm):
    """[(path, index, module)] of the denoiser's main block list(s), in execution order."""
    for paths in BLOCK_PATHS:
        out = []
        for p in paths:
            try:
                ml = dm.get_submodule(p)
            except AttributeError:
                ml = None
            if isinstance(ml, torch.nn.ModuleList) and len(ml) > 0:
                out.extend((p, i, m) for i, m in enumerate(ml))
        if len(out) >= 2:
            return out
    return []


def parse_blocks(spec, n):
    """'auto' -> about 37.5%..87.5% of the depth (paper: 12-27 of 32); '12-27', '3,5,7-9' -> indices."""
    spec = (spec or "auto").strip().lower()
    if spec in ("auto", ""):
        a = int(round(n * 0.375))
        b = max(a, int(round(n * 0.875)) - 1)
        return list(range(a, min(b, n - 1) + 1))
    if spec == "all":
        return list(range(n))
    idx = set()
    for part in spec.replace(" ", "").split(","):
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            idx.update(range(int(a), int(b) + 1))
        else:
            idx.add(int(part))
    return sorted(i for i in idx if 0 <= i < n)


class LoopState:
    def __init__(self, k, lam, start, end, guidance):
        self.k, self.lam, self.start, self.end, self.g = int(k), float(lam), start, end, guidance
        self.active = False       # set per model call by the wrapper
        self.loop_calls = 0
        self.warned = False


def _as_list(state):
    return list(state) if isinstance(state, (tuple, list)) else [state]


def _rebuild(like, items):
    if isinstance(like, tuple):
        return tuple(items)
    if isinstance(like, list):
        return list(items)
    return items[0]


def _split_out(out, state):
    """(new state, function(new_state) -> block output) or (None, None) if the output can't be matched."""
    st = _as_list(state)
    if isinstance(out, torch.Tensor):
        if len(st) == 1 and out.shape == st[0].shape:
            return out, lambda s: s
        return None, None
    if isinstance(out, (tuple, list)):
        o = list(out)
        if len(o) >= len(st) and all(isinstance(a, torch.Tensor) and a.shape == b.shape for a, b in zip(o, st)):
            if len(st) == 1 and not isinstance(state, (tuple, list)):
                return o[0], lambda s, o=o, t=type(out): t([s] + o[1:])
            return _rebuild(state, o[:len(st)]), lambda s, o=o, t=type(out): t(_as_list(s) + o[len(st):])
    return None, None


def make_looped_forward(block, state_obj):
    cls_forward = type(block).forward

    def forward(*args, **kwargs):
        st = state_obj
        if not st.active or st.k <= 1 and st.lam == 1.0:
            return cls_forward(block, *args, **kwargs)
        # locate the hidden-state argument
        if args:
            key, h = 0, args[0]
        else:
            key = next((k for k in ("hidden_states", "x") if k in kwargs), None)
            if key is None:
                return cls_forward(block, *args, **kwargs)
            h = kwargs[key]

        def call(z):
            if key == 0:
                return cls_forward(block, z, *args[1:], **kwargs)
            kw = dict(kwargs)
            kw[key] = z
            return cls_forward(block, *args, **kw)

        eta = st.lam / st.k
        z = h
        out = None
        for _ in range(st.k):
            # some blocks update their input in place (x += ...): keep z intact for the blend
            z_in = _rebuild(z, [a.clone() for a in _as_list(z)])
            out = call(z_in)
            new, pack = _split_out(out, z)
            if new is None:
                if not st.warned:
                    print(f"{LOG}[LoopBlocks] {type(block).__name__}: could not match the block output to its input; "
                          f"this block runs normally.")
                    st.warned = True
                return out
            zl, nl = _as_list(z), _as_list(new)
            z = _rebuild(z, [a + eta * (b - a) for a, b in zip(zl, nl)])
        st.loop_calls += 1
        return pack(z)

    return forward


def _progress(to, timestep):
    sig = to.get("sample_sigmas", None)
    if sig is None:
        return 0.0
    s = float(timestep.flatten()[0]) if isinstance(timestep, torch.Tensor) else float(timestep)
    ss = sig.flatten().float().cpu()
    n = ss.numel() - 1
    if n <= 1:
        return 0.0
    i = 0
    for j in range(n):
        if float(ss[j]) >= s - 1e-5:
            i = j
        else:
            break
    return i / (n - 1)


def make_wrapper(st, prev=None):
    def wrapper(apply_model, args):
        x, t, c = args["input"], args["timestep"], args["c"]
        to = c.get("transformer_options", {})
        p = _progress(to, t)

        def run(on):
            st.active = on
            try:
                if prev is not None:
                    return prev(apply_model, args)
                return apply_model(x, t, **c)
            finally:
                st.active = False

        inside = st.start - 1e-9 <= p <= st.end + 1e-9
        if not inside:
            return run(False)
        if st.g == 1.0:
            return run(True)
        base = run(False)
        loop = run(True)
        return base + st.g * (loop - base)
    return wrapper


def apply_loop(model, blocks, k, lam, start, end, guidance):
    m = model.clone()
    dm = m.model.diffusion_model
    found = find_blocks(dm)
    if not found:
        raise ValueError("LoopBlocks: could not find this model's transformer block list.")
    sel = parse_blocks(blocks, len(found))
    st = LoopState(k, lam, start, end, guidance)
    for gi in sel:
        path, i, mod = found[gi]
        m.add_object_patch(f"diffusion_model.{path}.{i}.forward", make_looped_forward(mod, st))
    prev = m.model_options.get("model_function_wrapper", None)
    m.set_model_unet_function_wrapper(make_wrapper(st, prev))
    print(f"{LOG}[LoopBlocks] looping blocks {sel[0] if sel else '-'}..{sel[-1] if sel else '-'} of {len(found)} "
          f"x{k} (lambda {lam}) for progress {start:.2f}-{end:.2f}"
          + (f", loop guidance {guidance}" if guidance != 1.0 else ""))
    return m
