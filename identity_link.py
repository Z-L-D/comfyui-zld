# identity_link.py
#
# Identity Link Bias: FreeID (arXiv 2612.43222; no code released). Keeps a face like its reference by strengthening, only
# for the generated tokens that draw the face, the attention they already pay to the matching reference tokens.
#
#   1. Match. In one middle block, M_k(i) = attention of generated token i to the reference tokens of keypoint k (left eye,
#      right eye, nose, mouth), averaged over heads. Otsu's threshold on each M_k gives the face tokens of this step.
#   2. Choose keys. For every face token the reference tokens are sorted by attention and the strongest are kept until they
#      hold r = 0.8 of its reference attention; the union is the key set, shared by all layers.
#   3. Bias, in every layer and head. p = attention mass on the key set, v_in / v_out = the expected value inside / outside
#      it, D = |v_in - v_out|. The mass is raised by delta = min(tau / (D + eps), 1 - p - eps), i.e. by just enough to move
#      the token's output by tau. Adding beta = log[(p + delta)(1 - p) / (p (1 - p - delta))] to those logits does exactly
#      that, and the result has a closed form, which is what is computed here:
#          out' = out + delta * (v_in - v_out)
#      so the attention call itself stays as it is (any fast kernel) and only the face tokens cost extra.
#   The first step only matches. From step 2 on, the tokens and keys found on the step before are used, then refreshed.
#
# tau: the paper's values follow 1.5 / (blocks x steps): FLUX.2 Klein, 4 steps 2e-2; LongCat, 8 steps 1e-2; FLUX.2 dev,
# 28 steps 1e-3. 0 = that rule.
#
# Ours: where the keypoints come from (ComfyUI's MediaPipe Face Landmarker, or painted masks, one per keypoint; the paper
# used the face_recognition library); averaging heads in step 1; models beyond the paper's (Qwen-Image 2.1, Krea 2,
# Ideogram 4.6, MiniMax H3), where the middle of the block list is used.

import torch
import torch.nn.functional as F

import comfy.patcher_extension as pe

from .guidance_utils import schedule_position
from .loop_blocks import find_blocks
from .reference_gain import _to_heads, family, h3_spans, reference_spans

LOG = "[ZLD][IdentityLink]"
KEYPOINTS = ("left_eye", "right_eye", "nose", "lips")
EPS = 1e-4


def otsu(x, bins=256):
    """Otsu's threshold of a vector."""
    x = x.float().flatten()
    lo, hi = float(x.min()), float(x.max())
    if hi - lo < 1e-12:
        return hi
    h = torch.histc(x, bins, lo, hi).cpu()
    p = h / h.sum()
    c = lo + (torch.arange(bins) + 0.5) * (hi - lo) / bins
    w0, m0 = p.cumsum(0), (p * c).cumsum(0)
    mt = m0[-1]
    v = (mt * w0 - m0).square() / (w0 * (1 - w0)).clamp_min(1e-12)
    v[(w0 <= 0) | (w0 >= 1)] = 0
    return lo + (int(v.argmax()) + 1) * (hi - lo) / bins


def masks_from_landmarks(landmarks, face=0, frame=0):
    """[4, H, W] soft dots on the landmarks of the eyes, nose and lips of one detected face."""
    faces = landmarks["frames"][min(frame, len(landmarks["frames"]) - 1)]
    if not faces:
        raise ValueError("Identity Link Bias: no face was found in the reference picture. Paint keypoint masks instead.")
    f = faces[min(face, len(faces) - 1)]
    H, W = landmarks["image_size"]
    xy = torch.as_tensor(f["landmarks_xy"]).float()
    out = torch.zeros(len(KEYPOINTS), H, W)
    for k, part in enumerate(KEYPOINTS):
        idx = sorted({int(i) for pair in landmarks["connection_sets"][part] for i in pair})
        for x, y in xy[idx].round().long().tolist():
            if 0 <= y < H and 0 <= x < W:
                out[k, y, x] = 1.0
    return out


def keypoint_tokens(masks, h, w):
    """[K, h * w] bool: the reference tokens each keypoint falls in."""
    return F.adaptive_max_pool2d(masks[:, None].float(), (h, w)).flatten(1) > 0.5


class State:
    def __init__(self, masks, tau, mass, which, blocks, mid, start, end):
        self.masks, self.tau, self.mass, self.which = masks, float(tau), float(mass), int(which)
        self.blocks, self.mid, self.start, self.end = blocks, mid, start, end
        self.reset()

    def reset(self):
        self.found, self.last = {}, None             # stream -> (step, face rows [B, n], key set [B, L])
        self.on, self.spans, self.nth, self.step, self.steps = False, None, 0, 0, 1
        self.stats = {"hits": 0, "tokens": 0, "keys": 0, "n": 0}


def rows_attention(q, k, scale, mask, rows, Lq):
    """Softmax weights [H, rows, Lk] of the chosen query rows of one batch item."""
    lg = torch.matmul(q[:, rows].float(), k.float().transpose(-1, -2)) * scale
    if mask is not None:
        m = mask
        m = torch.zeros_like(m, dtype=lg.dtype).masked_fill(~m, float("-inf")) if m.dtype == torch.bool else m.to(lg.dtype)
        while m.ndim < 3:
            m = m.unsqueeze(0)
        lg = lg + (m[:, rows] if m.shape[-2] == Lq and Lq > 1 else m)
    return lg.softmax(-1)


def match(st, q, k, scale, mask, qa, n, refs, L):
    """Face rows and key set of one batch item from this step's attention in the matching block."""
    ref = refs[max(st.which - 1, 0)] if st.which <= len(refs) else refs[0]
    a, t, h, w = ref
    kp = keypoint_tokens(st.masks, h, w).to(q.device)
    span = torch.arange(a, a + h * w, device=q.device)
    M, R = [], []
    for s in range(0, n, 512):
        rows = torch.arange(qa + s, qa + min(n, s + 512), device=q.device)
        A = rows_attention(q, k, scale, mask, rows, q.shape[1])[..., span].mean(0)
        R.append(A)
        M.append(A @ kp.float().T)
    R, M = torch.cat(R), torch.cat(M)                   # [n, reference tokens], [n, K]
    face = torch.zeros(n, dtype=torch.bool, device=q.device)
    for j in range(M.shape[1]):
        if kp[j].any():
            face |= M[:, j] > otsu(M[:, j])
    keys = torch.zeros(L, dtype=torch.bool, device=q.device)
    if face.any():
        v, o = R[face].sort(-1, descending=True)
        c = v.cumsum(-1)
        keep = (c - v) < st.mass * c[:, -1:]            # up to and including the token that reaches the share
        sel = torch.zeros_like(keep).scatter(1, o, keep).any(0)
        keys[span[sel]] = True
    return face, keys


def push(q, k, v, out, scale, mask, rows, keys, tau):
    """out [H, rows, d] moved by delta (v_in - v_out)."""
    A = rows_attention(q, k, scale, mask, rows, q.shape[1])
    vf = v.float()
    p = A[..., keys].sum(-1, keepdim=True).clamp(EPS, 1 - EPS)
    inside = A[..., keys] @ vf[:, keys]
    v_in = inside / p
    v_out = (A @ vf - inside) / (1 - p)
    D = (v_in - v_out).norm(dim=-1, keepdim=True)
    delta = torch.minimum(tau / (D + 1e-6), 1 - p - EPS).clamp_min(0)
    return out + (delta * (v_in - v_out)).to(out.dtype)


def make_override(st, prev):
    def override(func, *args, **kwargs):
        run = (lambda *a, **k: prev(func, *a, **k)) if prev is not None else func
        if not st.on or len(args) < 3:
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
        qa = a - (Lk - Lq)
        if Lk != L or qa < 0 or Lq < qa + n:
            return run(*args, **kwargs)
        out = run(*args, **kwargs)
        nth, st.nth = st.nth, st.nth + 1
        B, H, d = q.shape[0], q.shape[1], q.shape[-1]
        if k.shape[1] != H:
            k, v = (t.repeat_interleave(H // t.shape[1], 1) for t in (k, v))
        scale = kwargs.get("scale") or d ** -0.5
        mask = kwargs.get("mask", args[4] if len(args) > 4 else None)
        mrow = lambda b: None if mask is None else (mask[b if mask.shape[0] > 1 else 0] if mask.ndim > 2 else mask)
        key = tuple(str(u) for u in (to.get("uuids") or ())) + tuple(to.get("cond_or_uncond") or ()) + (B,)
        got = st.found.get(key)
        if got is not None and got[0] < st.step and st.start <= st.step / max(st.steps, 1) <= st.end:
            heads_out = kwargs.get("skip_output_reshape", False)
            o = out if heads_out else out.view(B, Lq, H, d).transpose(1, 2)
            o = o.clone()
            tau = st.tau if st.tau > 0 else 1.5 / (st.blocks * st.steps)
            for b in range(B):
                face, keys = got[1][b], got[2][b]
                rows = face.nonzero().flatten() + qa
                for s in range(0, rows.numel(), 512):
                    if keys.any():
                        r = rows[s:s + 512]
                        o[b][:, r] = push(q[b], k[b], v[b], o[b][:, r], scale, mrow(b), r, keys, tau)
                st.stats["tokens"] += int(rows.numel())
                st.stats["keys"] += int(keys.sum())
                st.stats["n"] += 1
            st.stats["hits"] += 1
            out = o if heads_out else o.transpose(1, 2).reshape(B, Lq, H * d)
        if nth == st.mid:
            m = [match(st, q[b], k[b], scale, mrow(b), qa, n, refs, L) for b in range(B)]
            st.next = (key, (st.step, [f for f, _ in m], [c for _, c in m]))
        return out
    return override


def make_wrapper(st):
    def wrapper(executor, *args, **kwargs):
        dm = getattr(executor, "class_obj", None)
        fam = family(dm) if dm is not None else None
        to = next((v for v in list(args) + list(kwargs.values()) if isinstance(v, dict) and "sample_sigmas" in v), {})
        i, n = None, None
        if to:
            i, n, _ = schedule_position(to.get("sigmas", args[1]), {"transformer_options": to})
        if i is not None and st.last is not None and i < st.last:
            st.reset()
        st.on, st.nth, st.next = fam is not None and i is not None, 0, None
        st.step, st.steps, st.last = i or 0, n or 1, i
        st.spans = reference_spans(dm, fam, list(args), kwargs) if st.on and fam != "h3" else None
        try:
            return executor(*args, **kwargs)
        finally:
            st.on = False
            if st.next is not None:
                st.found[st.next[0]] = st.next[1]
                st.next = None
    return wrapper


def apply_identity_link(model, masks, tau=0.0, mass=0.8, which=1, match_block=-1, start=0.0, end=1.0):
    dm = model.model.diffusion_model
    fam = family(dm)
    if fam is None or fam == "fibo2":
        raise ValueError(f"{LOG} {type(dm).__name__} is not supported: it needs a reference picture in its attention "
                         "(FLUX Kontext / FLUX.2 / Klein, Qwen-Image-Edit, Qwen-Image 2.1, Krea 2, Ideogram 4.6, MiniMax H3)")
    found = find_blocks(dm)
    n, singles = len(found), sum(p == "single_blocks" for p, _, _ in found)
    # the paper: block 10 of Klein 4B's 20 single blocks, 24 of FLUX.2 dev's 48
    mid = min(int(match_block), n - 1) if match_block >= 0 else (n - singles + singles // 2 if singles else n // 2)
    m = model.clone()
    st = State(masks, tau, mass, which, max(n, 1), mid, start, end)
    to = dict(m.model_options.get("transformer_options", {}))
    to["optimized_attention_override"] = make_override(st, to.get("optimized_attention_override"))
    m.model_options["transformer_options"] = to
    m.add_wrapper_with_key(pe.WrappersMP.DIFFUSION_MODEL, f"zld_identity_link_{id(st)}", make_wrapper(st))
    from .runlog import attach_flush

    def report():
        s = st.stats
        if s["hits"]:
            print(f"{LOG} {s['hits']} attention calls steered; on average {s['tokens'] / s['n']:.0f} face tokens and {s['keys'] / s['n']:.0f} reference tokens")
        else:
            print(f"{LOG} no effect: the model was given no reference picture, or the run had a single step")
        st.reset()
    attach_flush(m, f"zld_identity_link_{id(st)}", None, report)
    return m, st
