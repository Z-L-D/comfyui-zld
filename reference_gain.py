# reference_gain.py
#
# Reference Gain: make an edit model look harder at its reference images. FaceRoute (arXiv 2612.30379; no code released).
#
# FaceRoute adds log(alpha) to the attention logits from every generated-image token to the reference tokens (all of
# them, or only those inside a face / subject mask), in every layer and step. Unnormalised attention to those tokens is
# multiplied by alpha; the relative weights among them stay as they are. Paper: alpha 1.5 on Qwen-Image-Edit-2511 and
# FLUX.2 Klein: identity rises on every split, and so does copying the reference, with a small aesthetic cost at 2.5.
#
# How it is done here: a bias that is one value for a set of (query row, key column) pairs is an outer product, so it fits
# in one extra channel of the dot product and no attention mask is needed (fast attention kernels stay usable):
#     q' = [q sqrt(D/d), r],  k' = [k, sqrt(D) log(alpha) c],   q'.k' / sqrt(D) = q.k / sqrt(d) + r c log(alpha)
# with r = 1 on generated rows, c = 1 on the chosen reference columns (or the mask's coverage) and D the padded width.
#
# Works on FLUX.1 Kontext / FLUX.2 / Klein, Qwen-Image-Edit, Qwen-Image 2.1, Krea 2, Ideogram 4.6 and MiniMax H3 with
# reference images. Audio references are left alone.

import math

import torch
import torch.nn.functional as F

import comfy.patcher_extension as pe

from .refkv_edit import _arg, _grid, _to_heads, detect_family, target_span

LOG = "[ZLD][ReferenceGain]"


def family(dm):
    f = detect_family(dm)
    if f is None and type(dm).__name__ == "QwenImageTransformer2DModel":
        f = "qwen_edit"
    if f is None and type(dm).__name__ == "MiniMaxH3Model":
        f = "h3"
    return f


def reference_spans(dm, fam, args, kwargs):
    """(target start, target count, [(start, frames, grid h, grid w)] of the references, sequence length)."""
    x = args[0]
    ctx = _arg(args, kwargs, 2, "context")
    L = ctx.shape[1] if ctx is not None else 0
    if fam == "flux":
        refs = list(_arg(args, kwargs, 5, "ref_latents") or [])
    elif fam == "qwen_edit":
        refs = list(_arg(args, kwargs, 4, "ref_latents") or [])
    elif fam == "krea2":
        refs = list(_arg(args, kwargs, 4, "ref_latents") or [])
    elif fam == "qwen21":
        refs = list(_arg(args, kwargs, 3, "ref_latents") or [])
    else:
        refs = list(kwargs.get("ref_latents") or [])
    if not refs:
        return None
    if fam in ("flux", "krea2", "qwen_edit"):
        p = dm.patch if fam == "krea2" else dm.patch_size
        frames = x.shape[2] if x.ndim == 5 and fam != "krea2" else 1      # Krea 2 treats frames as a batch
        n = frames * _grid(x.shape[-2], p) * _grid(x.shape[-1], p)
        out, at = [], L + n
        for r in refs:
            t, h, w = (r.shape[2] if r.ndim == 5 and fam != "krea2" else 1), _grid(r.shape[-2], p), _grid(r.shape[-1], p)
            out.append((at, t, h, w))
            at += t * h * w
        return L, n, out, at
    a, n = target_span(dm, fam, args, kwargs)
    if fam == "qwen21":
        slots = (list(_arg(args, kwargs, 4, "image_slots") or []) + [L] * len(refs))[:len(refs)]
        out, at, prev = [], 0, 0
        for s, r in zip(slots, refs):
            at += max(s - prev, 0)
            prev = s
            out.append((at, 1, r.shape[-2], r.shape[-1]))
            at += r.shape[-2] * r.shape[-1]
        return a, n, out, a + n
    if fam == "ideogram4":
        sizes = [((r.shape[-2] + 1) // 2, (r.shape[-1] + 1) // 2) for r in refs]
        at = a - sum(h * w for h, w in sizes)
        out = []
        for h, w in sizes:
            out.append((at, 1, h, w))
            at += h * w
        return a, n, out, a + n
    return None


def h3_spans(layout):
    va, vb, _ = layout.segments[-1]
    out = []
    for a, b, kind in layout.segments:
        if kind == "ref_img":
            p = layout.position_ids[a:b]
            h, w = p[:, 1].unique().numel(), p[:, 2].unique().numel()
            out.append((a, max(1, (b - a) // max(h * w, 1)), h, w))
    return (va, vb - va, out, layout.seq_len) if out else None


def key_weights(refs, which, mask, L):
    """[L] 0..1: how much each key column takes part."""
    c = torch.zeros(L)
    for i, (a, t, h, w) in enumerate(refs):
        if which and i != which - 1:
            continue
        if mask is None:
            c[a:a + t * h * w] = 1
        else:
            m = mask.reshape(-1, 1, *mask.shape[-2:]).float().cpu()
            m = m[torch.linspace(0, m.shape[0] - 1, t).round().long()] if t > 1 else m[:1]
            c[a:a + t * h * w] = F.adaptive_avg_pool2d(m, (h, w)).flatten().clamp(0, 1)
    return c


def biased(q, k, v, rows, cols, gain):
    """q, k, v [B, H, L, d] with one extra group of channels that adds gain * rows * cols to the scaled logits."""
    d = q.shape[-1]
    D = d + 8
    q2 = F.pad(q * math.sqrt(D / d), (0, 8))
    k2 = F.pad(k, (0, 8))
    q2[..., d] = rows.to(q2)
    k2[..., d] = (cols * (gain * math.sqrt(D))).to(k2)
    return q2, k2, F.pad(v, (0, 8))


class State:
    def __init__(self, alpha, which, mask, start, end):
        self.gain, self.which, self.mask = math.log(max(alpha, 1e-4)), int(which), mask
        self.start, self.end = start, end
        self.on = False
        self.spans = None
        self.cols = None
        self.hits = 0
        self.told = False


def make_override(st, prev):
    def override(func, *args, **kwargs):
        run = (lambda *a, **k: prev(func, *a, **k)) if prev is not None else func
        if not st.on or len(args) < 3 or kwargs.get("scale") is not None:
            return run(*args, **kwargs)
        to = kwargs.get("transformer_options") or {}
        if to.get("minimax_h3_layout") is not None:
            st.spans = h3_spans(to["minimax_h3_layout"])
        if st.spans is None:
            return run(*args, **kwargs)
        a, n, refs, L = st.spans
        heads = args[3] if len(args) > 3 else kwargs.get("heads")
        sk = kwargs.get("skip_reshape", False)
        q, k, v = (_to_heads(t, heads if i == 0 or t.shape[-1] == args[0].shape[-1] else heads * t.shape[-1] // args[0].shape[-1], sk)
                   for i, t in enumerate(args[:3]))
        Lq, Lk = q.shape[2], k.shape[2]
        qa = a - (Lk - Lq)          # Qwen-Image 2.1: image queries against [cached prefix | image] keys
        if Lk != L or qa < 0 or Lq < qa + n:
            return run(*args, **kwargs)
        if st.cols is None or st.cols[0] != (L, tuple(refs)):
            st.cols = ((L, tuple(refs)), key_weights(refs, st.which, st.mask, L))
        rows = torch.zeros(Lq)
        rows[qa:qa + n] = 1
        B, H, d = q.shape[0], q.shape[1], q.shape[-1]
        q2, k2, v2 = biased(q, k, v, rows, st.cols[1], st.gain)
        kw = dict(kwargs, skip_reshape=True)
        out = run(q2, k2, v2, *args[3:], **kw)
        st.hits += 1
        if kwargs.get("skip_output_reshape", False):
            return out[..., :d]
        return out.view(B, Lq, H, d + 8)[..., :d].reshape(B, Lq, H * d)
    return override


def make_wrapper(st):
    from .guidance_utils import schedule_position

    def wrapper(executor, *args, **kwargs):
        dm = getattr(executor, "class_obj", None)
        fam = family(dm) if dm is not None else None
        to = next((v for v in list(args) + list(kwargs.values()) if isinstance(v, dict) and "sample_sigmas" in v), {})
        i, n, _ = schedule_position(args[1], {"transformer_options": to}) if to else (None, None, True)
        # the model is called with its own timestep; the position comes from the sigma list published for the run
        sig = to.get("sigmas")
        if sig is not None:
            i, n, _ = schedule_position(sig, {"transformer_options": to})
        frac = 0.0 if i is None else i / max(n, 1)
        st.on = fam is not None and st.start <= frac < max(st.end, 1e-9) + (1e-6 if st.end >= 1 else 0)
        st.spans = None
        if st.on and fam != "h3":
            st.spans = reference_spans(dm, fam, list(args), kwargs)
        try:
            return executor(*args, **kwargs)
        finally:
            st.on = False
    return wrapper


def apply_reference_gain(model, alpha=1.5, which=0, mask=None, start=0.0, end=1.0):
    fam = family(model.model.diffusion_model)
    if fam is None or fam == "fibo2":
        raise ValueError(f"{LOG} {type(model.model.diffusion_model).__name__} is not supported: it needs reference images in its attention "
                         "(FLUX Kontext / FLUX.2 / Klein, Qwen-Image-Edit, Qwen-Image 2.1, Krea 2, Ideogram 4.6, MiniMax H3)")
    m = model.clone()
    st = State(alpha, which, mask, start, end)
    to = dict(m.model_options.get("transformer_options", {}))
    to["optimized_attention_override"] = make_override(st, to.get("optimized_attention_override"))
    m.model_options["transformer_options"] = to
    m.add_wrapper_with_key(pe.WrappersMP.DIFFUSION_MODEL, f"zld_reference_gain_{id(st)}", make_wrapper(st))
    from .runlog import attach_flush

    def report():
        if not st.hits:
            print(f"{LOG} no effect: the model was given no reference image in the chosen part of the run (Krea 2 only reads references when a reference method is set)")
        st.hits = 0
    attach_flush(m, f"zld_reference_gain_{id(st)}", None, report)
    return m, st
