# spectral_blocks.py
#
# Spectral Block Reweight: a FreeU-style patch for DiTs (a ZLD contribution;
# no published training-free method does this for DiT hidden states).
#
# FreeU (arXiv 2309.11497) works on a U-Net decoder: it amplifies the backbone
# features (structure) on half the channels and damps the low frequencies of
# the skip features. A DiT has no skips, so here the "skip" is each selected
# block's residual update d = block(h) - h, taken on the image/video tokens
# and reshaped to the token grid:
#
#   1. backbone factor (FreeU Eq. 3-5) on the update:
#        a = 1 + (b - 1) * minmax(mean_C(d)),   d[..., :C/2] *= a
#   2. spectral reweight (FreeU Eq. 6-9 generalised to two gains):
#        D = FFT2(d) per frame over (h, w);  D *= low_gain  (radius <= cutoff)
#                                             D *= high_gain (radius >  cutoff)
#        d' = IFFT2(D)
#   3. h_out = h + d'
#
# Audio token streams (ACE-Step, YuE 2, the audio part of LTX-2 / H3) use a 1-D
# FFT over time when `audio` is on. Text tokens are never touched. A sigma
# window limits it to part of the run.

import math

import torch

LOG = "[ZLD]"


class SpectralState:
    def __init__(self, b, low, high, cutoff, start, end, audio, kind):
        self.b, self.low, self.high, self.cutoff = b, low, high, cutoff
        self.start, self.end = start, end
        self.audio = audio
        self.kind = kind
        self.active = False
        self.base = None
        self.layout = None
        self.hits = 0
        self.grid_cache = {}


def _freq_mask(shape, cutoff, device):
    """Radial mask (1 = low band) for a 2-D or 1-D FFT of the given spatial shape (normalised to Nyquist)."""
    axes = [torch.fft.fftfreq(n, device=device) * 2 for n in shape]   # [-1, 1)
    if len(axes) == 1:
        r = axes[0].abs()
    else:
        g = torch.meshgrid(*axes, indexing="ij")
        r = torch.sqrt(sum(a ** 2 for a in g)) / math.sqrt(len(axes))
    return (r <= cutoff).float()


def reweight(d, grid, st):
    """d: [B, N, C] update on N = prod(grid) tokens -> reweighted update."""
    B, N, C = d.shape
    x = d.float().reshape(B, *grid, C)
    if st.b != 1.0:
        m = x.mean(-1, keepdim=True)
        dims = tuple(range(1, m.ndim))
        lo, hi = m.amin(dim=dims, keepdim=True), m.amax(dim=dims, keepdim=True)
        a = 1.0 + (st.b - 1.0) * (m - lo) / (hi - lo).clamp_min(1e-6)
        x = torch.cat([x[..., :C // 2] * a, x[..., C // 2:]], -1)
    if st.low != 1.0 or st.high != 1.0:
        sp = grid[-2:] if len(grid) >= 2 else grid
        fdims = tuple(range(1 + len(grid) - len(sp), 1 + len(grid)))
        X = torch.fft.fftn(x, dim=fdims)
        mask = _freq_mask(sp, st.cutoff, x.device)
        gain = st.high + (st.low - st.high) * mask
        shape = [1] * (1 + len(grid) - len(sp)) + list(sp) + [1]
        X = X * gain.reshape(shape)
        x = torch.fft.ifftn(X, dim=fdims).real
    return x.reshape(B, N, C).to(d.dtype)


def _video_grids(part):
    sp = part.shape[2:]
    if len(sp) == 2:
        T, H, W = 1, sp[0], sp[1]
    elif len(sp) == 3:
        T, H, W = sp
    else:
        return []
    out = []
    for p in (1, 2, 4):
        g = (T, (H + p - 1) // p, (W + p - 1) // p)
        out.append(g)
    return out


def _rows(st, n, j):
    """(slice, grid) of the tokens to reweight in a state tensor of n rows (stream j), or None."""
    shapes = getattr(st.base, "latent_shapes", None)
    if st.kind in ("ace15", "yue2"):
        return (slice(0, n), (n,)) if st.audio else None
    if shapes is not None and len(shapes) > 1:
        vid_shape, aud_shape = shapes[0], shapes[1]
    else:
        vid_shape, aud_shape = (shapes[0] if shapes else st.vid_shape), None
    if vid_shape is None:
        return None
    if st.kind == "cross" and j == 1:            # LTX-2 audio stream
        return (slice(0, n), (n,)) if st.audio else None
    if st.kind == "h3":
        lay = st.layout
        if lay is None:
            return None
        v = [(a, b) for a, b, k in lay.segments if k == "video"]
        if not v:
            return None
        a, b = v[0]
        for g in _video_grids(torch.empty(vid_shape, device="meta")):
            if g[0] * g[1] * g[2] == b - a:
                return slice(a, b), g
        return None
    for g in _video_grids(torch.empty(vid_shape, device="meta")):
        ni = g[0] * g[1] * g[2]
        grid = g if g[0] > 1 else g[1:]
        if n == ni:
            return slice(0, n), grid
        if n > ni:
            if st.kind == "moss":
                return slice(0, ni), grid
            if st.kind == "qwen21":
                return slice(n - ni, n), grid
    return None


def _apply(st, h_in, h_out, j):
    squeeze = h_in.ndim == 2
    if squeeze:
        h_in, h_out = h_in[None], h_out[None]
    if h_in.ndim != 3:
        return h_out[0] if squeeze else h_out
    r = _rows(st, h_in.shape[1], j)
    if r is None:
        return h_out[0] if squeeze else h_out
    sl, grid = r
    d = h_out[:, sl] - h_in[:, sl]
    nd = reweight(d, grid, st)
    out = h_out.clone()
    out[:, sl] = h_in[:, sl] + nd
    st.hits += 1
    return out[0] if squeeze else out


def make_spectral_forward(block, st):
    from .loop_blocks import _split_out, _as_list, _rebuild
    cls_forward = type(block).forward

    def forward(*args, **kwargs):
        if not st.active:
            return cls_forward(block, *args, **kwargs)
        if args:
            h_live = args[0]
        else:
            key = next((k for k in ("hidden_states", "x") if k in kwargs), None)
            if key is None:
                return cls_forward(block, *args, **kwargs)
            h_live = kwargs[key]
        # some blocks update their input in place (x += ...), so keep a copy of it
        h = tuple(t.clone() for t in h_live) if isinstance(h_live, (tuple, list)) else h_live.clone()
        out = cls_forward(block, *args, **kwargs)
        new, pack = _split_out(out, h)
        if new is None:
            return out
        ins, outs = _as_list(h), _as_list(new)
        res = [_apply(st, a, b, j) for j, (a, b) in enumerate(zip(ins, outs))]
        return pack(_rebuild(new, res))

    return forward


def _layout_recorder(st, prev=None):
    def override(func, *args, **kwargs):
        to = kwargs.get("transformer_options") or {}
        lay = to.get("minimax_h3_layout", None)
        if lay is not None:
            st.layout = lay
        return prev(func, *args, **kwargs) if prev is not None else func(*args, **kwargs)
    return override


def _wrapper(st, prev=None):
    def wrapper(apply_model, args):
        to = args["c"].get("transformer_options", {})
        sig = to.get("sample_sigmas", None)
        t = args["timestep"]
        s = float(t.flatten()[0]) if isinstance(t, torch.Tensor) else float(t)
        frac = 0.0
        if sig is not None:
            ss = sig.flatten().float().cpu()
            n = ss.numel() - 1
            i = 0
            for j in range(n):
                if float(ss[j]) >= s - 1e-5:
                    i = j
            frac = i / max(1, n - 1)
        x = args["input"]
        st.vid_shape = tuple(x.shape) if x.ndim >= 4 else None
        st.active = st.start - 1e-9 <= frac <= st.end + 1e-9
        try:
            if prev is not None:
                return prev(apply_model, args)
            return apply_model(args["input"], args["timestep"], **args["c"])
        finally:
            st.active = False
    return wrapper


def apply_spectral(model, blocks, backbone, low_gain, high_gain, cutoff, start, end, audio):
    from .loop_blocks import find_blocks, parse_blocks
    from .refam import model_kind
    m = model.clone()
    dm = m.model.diffusion_model
    found = find_blocks(dm)
    if not found:
        raise ValueError("Spectral Block Reweight: could not find this model's transformer block list.")
    mod = type(dm).__module__
    kind = "ace15" if "ace" in mod else "yue2" if "yue2" in mod else model_kind(m)
    st = SpectralState(backbone, low_gain, high_gain, cutoff, start, end, audio, kind)
    st.base = m.model
    st.vid_shape = None
    sel = parse_blocks(blocks, len(found))
    for gi in sel:
        path, i, mdl = found[gi]
        m.add_object_patch(f"diffusion_model.{path}.{i}.forward", make_spectral_forward(mdl, st))
    if kind == "h3":
        to = dict(m.model_options.get("transformer_options", {}))
        to["optimized_attention_override"] = _layout_recorder(st, to.get("optimized_attention_override"))
        m.model_options["transformer_options"] = to
    m.set_model_unet_function_wrapper(_wrapper(st, m.model_options.get("model_function_wrapper")))
    print(f"{LOG}[SpectralBlocks] blocks {sel[0] if sel else '-'}..{sel[-1] if sel else '-'} of {len(found)}: "
          f"backbone {backbone}, low {low_gain}, high {high_gain}, cutoff {cutoff}")
    m.zld_spectral = st
    return m
