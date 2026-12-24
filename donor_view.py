# donor_view.py
#
# Donor View: consistent views from one source (Camsistency, arXiv 2612.37715; no code released).
#
# You re-shoot a picture or clip from several cameras. What the source shows stays consistent; what it does not show (the
# far side of a building, whatever a turning camera reveals) is invented afresh for every view. Camsistency gives each
# new view an earlier one, the donor, and lets only the parts that the SOURCE cannot explain look at the donor.
#
#   grounding score  g_i = share of attention that generated token i gives to the source's tokens, averaged over heads, at
#                    one layer. Low = the source does not show this.
#   gate             per frame a two-part Gaussian mixture splits the scores; the threshold is where the weighted parts
#                    are equal. A frame counts only if its parts are further apart (Ashman's D) than in the first frame,
#                    which starts at the source's own camera and hides nothing.
#   routing          r_i = below the threshold AND the donor explains the token better than the source (g_donor > g_source).
#                    In every self-attention layer, routed tokens take the attention output computed against the donor, all
#                    others the one computed against the source. The mask of the previous step is used; the first step
#                    routes nothing. With CFG the mask comes from the positive pass.
#
# The paper runs two copies of the model that differ only in the conditioning video. Because the routed output replaces
# the target tokens in BOTH copies, those tokens are the same in both all the way through. So one pass is enough: give the
# model both references, hide the donor from every other row, hide the source from the donor, and compute the donor's
# attention only for the rows that need it. The prompt rows of joint-attention models have no counterpart in the paper
# (there the prompt is read by cross-attention); they follow the source.
#
# The paper's backbones (ReCamMaster, Vista4D, AnyView) are not in ComfyUI. This works on models that take references as
# tokens: FLUX Kontext / FLUX.2 / Klein, Qwen-Image-Edit, Qwen-Image 2.1, Krea 2, Ideogram 4.6, MiniMax H3 (pictures and videos).
# A single picture has no first frame to compare with: there the parts must be apart by Ashman's usual D > 2.

import copy
import math

import torch
import torch.nn.functional as F

import comfy.patcher_extension as pe

from .reference_gain import family, h3_spans, reference_spans
from .refkv_edit import _to_heads

LOG = "[ZLD][DonorView]"


def mixture(x, iters=50):
    """Two-component 1-D Gaussian mixture (EM) -> weights, means, stds with means ascending."""
    x = x.double()
    lo, hi = torch.quantile(x, 0.25), torch.quantile(x, 0.75)
    mu = torch.stack([lo, hi])
    sd = x.std().clamp_min(1e-9).repeat(2)
    w = torch.full((2,), 0.5, dtype=torch.float64, device=x.device)
    floor = (x.std() * 1e-3).clamp_min(1e-9)
    for _ in range(iters):
        logp = torch.log(w.clamp_min(1e-12)) - torch.log(sd) - 0.5 * ((x[:, None] - mu) / sd) ** 2
        r = torch.softmax(logp, 1)
        n = r.sum(0).clamp_min(1e-9)
        w, mu = n / x.numel(), (r * x[:, None]).sum(0) / n
        sd = ((r * (x[:, None] - mu) ** 2).sum(0) / n).sqrt().clamp_min(floor)
    o = mu.argsort()
    return w[o], mu[o], sd[o]


def threshold(x):
    """(score where the two weighted parts are equal, or the lower mean; Ashman's D)."""
    if float(x.max() - x.min()) < 1e-12:
        return float(x.min()), 0.0
    w, mu, sd = (t.tolist() for t in mixture(x))
    D = math.sqrt(2) * abs(mu[0] - mu[1]) / math.sqrt(sd[0] ** 2 + sd[1] ** 2)
    a = 0.5 / sd[1] ** 2 - 0.5 / sd[0] ** 2
    b = mu[0] / sd[0] ** 2 - mu[1] / sd[1] ** 2
    c = 0.5 * mu[1] ** 2 / sd[1] ** 2 - 0.5 * mu[0] ** 2 / sd[0] ** 2 + math.log(max(w[0], 1e-12) * sd[1] / (max(w[1], 1e-12) * sd[0]))
    if abs(a) < 1e-9 * (abs(b) + 1e-12):
        roots = [-c / b] if b else []
    else:
        disc = b * b - 4 * a * c
        roots = [] if disc < 0 else [(-b + s * math.sqrt(disc)) / (2 * a) for s in (1, -1)]
    inside = [r for r in roots if mu[0] < r < mu[1]]
    return (inside[0] if inside else mu[0]), D


def unseen(g, frames, min_d=2.0):
    """g [n] grounding scores -> bool [n], and Ashman's D per frame."""
    per = g.reshape(frames, -1)
    t = [threshold(f) for f in per]
    ref = t[0][1] if frames > 1 else min_d
    h = torch.stack([(f < th) if D > ref else torch.zeros_like(f, dtype=torch.bool) for f, (th, D) in zip(per, t)])
    return h.flatten(), [D for _, D in t]


def _pick(mask, rows, cols, Lq, Lk):
    if mask is None:
        return None
    if mask.shape[-1] == Lk:
        mask = mask.index_select(-1, cols)
    if mask.ndim >= 2 and mask.shape[-2] == Lq and Lq > 1:
        mask = mask.index_select(-2, rows)
    return mask


def _mass(q, k, col, mask, chunk=1024):
    """Head-averaged attention that each query gives to the marked key columns. q [B,H,n,d], k [B,H,m,d], col bool [m]."""
    out = []
    k = k.float()
    for a in range(0, q.shape[2], chunk):
        s = q[:, :, a:a + chunk].float() @ k.transpose(-1, -2) / math.sqrt(q.shape[-1])
        if mask is not None:
            m = mask if mask.shape[-2] == 1 or mask.ndim < 2 else mask[..., a:a + chunk, :]
            m = m if m.ndim == 4 else m.reshape(-1, 1, *m.shape[-2:])
            s = s.masked_fill(~m, float("-inf")) if m.dtype == torch.bool else s + m.to(s)
        out.append(torch.softmax(s, -1)[..., col].sum(-1).mean(1))
    return torch.cat(out, 1)


class State:
    def __init__(self, source, donor, depth, start, end, min_d):
        self.src, self.don, self.depth, self.start, self.end, self.min_d = source - 1, donor - 1, depth, start, end, min_d
        self.on, self.spans, self.frames = False, None, 1
        self.calls = 0
        self.layer = 0
        self.route = None            # [nb, n] bool, from the previous step
        self.next = None
        self.sigma = None
        self.cu = None
        self.trace = []

    def new_run(self):
        self.route = self.next = self.sigma = None
        self.trace = []


def _attention(run, st, q, k, v, rest, kw, mask):
    a, n, refs, L = st.spans
    Lq, Lk = q.shape[2], k.shape[2]
    qa = a - (Lk - Lq)
    dev = q.device
    s0, d0 = refs[st.src], refs[st.don]
    src = torch.zeros(Lk, dtype=torch.bool, device=dev)
    don = src.clone()
    src[s0[0]:s0[0] + s0[1] * s0[2] * s0[3]] = True
    don[d0[0]:d0[0] + d0[1] * d0[2] * d0[3]] = True
    off = Lk - Lq
    don_rows = don[off:]                                    # rows present as queries
    main_r, main_c = torch.nonzero(~don_rows)[:, 0], torch.nonzero(~don)[:, 0]
    don_r, don_c = torch.nonzero(don_rows)[:, 0], torch.nonzero(~src)[:, 0]
    B, H, _, d = q.shape
    out = q.new_zeros(B, Lq, H * d)
    sub = lambda t, i: t.index_select(2, i)

    def part(rows, cols):
        return run(sub(q, rows), sub(k, cols), sub(v, cols), *rest, **dict(kw, mask=_pick(mask, rows, cols, Lq, Lk)))
    out = out.index_copy(1, main_r, part(main_r, main_c).to(out))
    nb = B // max(1, len(st.cu))
    want = None
    if st.route is not None and st.route.shape == (nb, n) and bool(st.route.any()):
        want = st.route.to(dev).repeat(len(st.cu), 1)
    x_rows = torch.arange(qa, qa + n, device=dev)
    pick = x_rows[want.any(0)] if want is not None else x_rows[:0]
    rows = torch.cat([don_r, pick])
    if rows.numel():
        got = part(rows, don_c).to(out)
        if don_r.numel():
            out = out.index_copy(1, don_r, got[:, :don_r.numel()])
        if pick.numel():
            use = want[:, pick - qa][..., None]
            out = out.index_copy(1, pick, torch.where(use, got[:, don_r.numel():], out.index_select(1, pick)))
    if st.calls == st.layer and 0 in st.cu:
        i = st.cu.index(0)
        s = slice(i * nb, (i + 1) * nb)
        km = lambda c: k.index_select(2, c)[s]
        kk = lambda c: km(c).repeat_interleave(H // k.shape[1], 1) if k.shape[1] != H else km(c)
        qx = q.index_select(2, x_rows)[s]
        bm = _pick(mask, x_rows, main_c, Lq, Lk)
        dm = _pick(mask, x_rows, don_c, Lq, Lk)
        cut = lambda m: m[s] if m is not None and m.ndim >= 3 and m.shape[0] == B else m
        g = _mass(qx, kk(main_c), src[main_c], cut(bm))
        gd = _mass(qx, kk(don_c), don[don_c], cut(dm))
        res = []
        for b in range(nb):
            h, D = unseen(g[b], st.frames, st.min_d)
            res.append(h & (gd[b] > g[b]))
        st.next = torch.stack(res)
        st.trace.append((float(st.next.float().mean()), max(D)))
    return out


def make_override(st, prev):
    def override(func, *args, **kwargs):
        run = (lambda *a, **k: prev(func, *a, **k)) if prev is not None else func
        if not st.on or len(args) < 3 or kwargs.get("scale") is not None:
            return run(*args, **kwargs)
        to = kwargs.get("transformer_options") or {}
        if to.get("minimax_h3_layout") is not None and st.spans is None:
            lay = to["minimax_h3_layout"]
            st.spans = h3_spans(lay)
            if st.spans is not None:
                va, vb, _ = lay.segments[-1]
                st.frames = int(lay.position_ids[va:vb, 0].unique().numel())
        if st.spans is None or max(st.src, st.don) >= len(st.spans[2]):
            return run(*args, **kwargs)
        a, n, _, L = st.spans
        heads = args[3] if len(args) > 3 else kwargs.get("heads")
        sk = kwargs.get("skip_reshape", False)
        q, k, v = (_to_heads(t, heads if i == 0 or t.shape[-1] == args[0].shape[-1] else heads * t.shape[-1] // args[0].shape[-1], sk)
                   for i, t in enumerate(args[:3]))
        Lq, Lk = q.shape[2], k.shape[2]
        qa = a - (Lk - Lq)
        if Lk != L or qa < 0 or Lq < qa + n:
            return run(*args, **kwargs)
        kw = {x: y for x, y in kwargs.items() if x not in ("mask", "skip_output_reshape")}
        kw["skip_reshape"] = True
        mask = args[4] if len(args) > 4 else kwargs.get("mask")
        out = _attention(run, st, q, k, v, args[3:4], kw, mask)
        st.calls += 1
        if kwargs.get("skip_output_reshape", False):
            return out.reshape(q.shape[0], Lq, q.shape[1], -1).transpose(1, 2)
        return out
    return override


def _count_layers(dm):
    n = sum(len(getattr(dm, x)) for x in ("double_blocks", "single_blocks") if hasattr(dm, x))
    for x in ("blocks", "transformer_blocks", "layers"):
        if not n and hasattr(dm, x):
            n = len(getattr(dm, x))
    return max(1, n)


def align_h3(payload, src, don):
    """Donor at the source's place on the timeline, the target where it would be with one reference."""
    lay, refs = payload.get("layout"), payload.get("refs")
    if lay is None or not refs:
        return payload
    seg = [(a, b) for a, b, kind in lay.segments if kind == "ref_img"]
    if max(src, don) >= len(seg):
        return payload
    from comfy.ldm.minimax.model import _ref_t_span
    visual = [r for r in refs if r["kind"] != "audio"]
    p = lay.position_ids.clone()
    (sa, _), (da, db) = seg[src], seg[don]
    start = float(p[da, 0])
    p[db:, 0] -= float(_ref_t_span(visual[don]))
    own = [(da, db)]
    for a, b, kind in lay.segments:                        # the donor's own sound sits just before its frames
        if kind == "ref_audio" and b == da and visual[don].get("ref_audio_t", 0) > 0:
            own.append((a, b))
    for a, b in own:
        p[a:b, 0] += float(p[sa, 0]) - start
    new = copy.copy(lay)
    new.position_ids = p
    return dict(payload, layout=new)


def make_post_input(st):
    def fn(args):
        if not st.on or st.spans is None or st.fam not in ("flux", "krea2") or args.get("img_ids") is None:
            return args
        refs, L = st.spans[2], st.spans[0]
        if max(st.src, st.don) >= len(refs):
            return args
        (sa, st_, sh, sw), (da, dt, dh, dw) = refs[st.src], refs[st.don]
        ids = args["img_ids"].clone()
        s, d = slice(sa - L, sa - L + st_ * sh * sw), slice(da - L, da - L + dt * dh * dw)
        if (st_, sh, sw) == (dt, dh, dw):
            ids[:, d] = ids[:, s]
        elif st_ == dt:
            ids[:, d, 0] = ids[:, s, 0][:, :1]
        return dict(args, img_ids=ids)
    return fn


def make_wrapper(st):
    from .guidance_utils import schedule_position

    def wrapper(executor, *args, **kwargs):
        dm = getattr(executor, "class_obj", None)
        fam = family(dm) if dm is not None else None
        to = next((v for v in list(args) + list(kwargs.values()) if isinstance(v, dict) and "sample_sigmas" in v), {})
        sig = to.get("sigmas")
        i, n, _ = schedule_position(sig, {"transformer_options": to}) if sig is not None else (None, None, True)
        frac = 0.0 if i is None else i / max(n, 1)
        now = float(sig.flatten()[0]) if sig is not None else None
        if now != st.sigma:
            st.route, st.next, st.sigma = st.next if st.next is not None else st.route, None, now
        st.on = fam not in (None, "fibo2") and st.start <= frac < max(st.end, 1e-9) + (1e-6 if st.end >= 1 else 0)
        st.fam, st.spans, st.calls = fam, None, 0
        st.cu = list(to.get("cond_or_uncond") or [0])
        st.layer = min(_count_layers(dm) - 1, max(0, int(round(st.depth * _count_layers(dm))) - 1)) if dm is not None else 0
        args = list(args)
        if st.on and fam == "h3":
            for j, v in enumerate(args):
                if isinstance(v, dict) and "refs" in v:
                    args[j] = align_h3(v, st.src, st.don)
            if isinstance(kwargs.get("minimax_payload"), dict):
                kwargs["minimax_payload"] = align_h3(kwargs["minimax_payload"], st.src, st.don)
        elif st.on:
            st.spans = reference_spans(dm, fam, args, kwargs)
            x = args[0]
            st.frames = x.shape[2] if x.ndim == 5 and fam != "krea2" else 1
        try:
            return executor(*args, **kwargs)
        finally:
            st.on = False
    return wrapper


def apply_donor_view(model, source=1, donor=2, depth=0.62, start=0.0, end=1.0, min_separation=2.0):
    fam = family(model.model.diffusion_model)
    if fam is None or fam == "fibo2":
        raise ValueError(f"{LOG} {type(model.model.diffusion_model).__name__} is not supported: it needs references as tokens "
                         "(FLUX Kontext / FLUX.2 / Klein, Qwen-Image-Edit, Qwen-Image 2.1, Krea 2, Ideogram 4.6, MiniMax H3)")
    if source == donor:
        raise ValueError(f"{LOG} the source and the donor must be two different references")
    m = model.clone()
    st = State(source, donor, depth, start, end, min_separation)
    to = dict(m.model_options.get("transformer_options", {}))
    to["optimized_attention_override"] = make_override(st, to.get("optimized_attention_override"))
    m.model_options["transformer_options"] = to
    if fam in ("flux", "krea2"):
        m.set_model_patch(make_post_input(st), "post_input")
    m.add_wrapper_with_key(pe.WrappersMP.DIFFUSION_MODEL, f"zld_donor_view_{id(st)}", make_wrapper(st))
    from .runlog import attach_flush

    def report():
        if not st.trace:
            print(f"{LOG} no effect: the model was not given both references (Krea 2 only reads references when a reference method is set)")
        else:
            s = [t for t, _ in st.trace]
            print(f"{LOG} {100 * sum(s) / len(s):.1f}% of the picture looked at the donor on average, {100 * s[-1]:.1f}% at the last step; "
                  f"largest separation {max(D for _, D in st.trace):.2f}")
        st.new_run()
    attach_flush(m, f"zld_donor_view_{id(st)}", None, report)
    return m, st
