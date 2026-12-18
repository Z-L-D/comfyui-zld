# coract.py
#
# CoRAct: Co-Required Action realization (arXiv 2612.26978, "Timing Is Not Enough: Mitigating Concurrent Action
# Omission in Video Generation"). Training-free. A prompt asks a subject to do several things at once (talk while
# lifting sheet music while giving a high five); temporal binding places each action at its time but many still
# never appear, or appear on the wrong subject. The paper traces this to two causes and fixes each:
#
#   Temporal binding (paper's "interval masking"): every frame reads the whole prompt, except the verbs of actions
#   not requested at that time, which are hidden from it.
#
#   Text side (sec. 4.1, event-anchored subject): the subject's encoded token mixes all of its events. For every
#   action a of event k, the direction in which a would move the subject's encoding is a Jacobian-vector product of
#   the frozen text encoder at the subject's row:
#       c_ka = [J_F(E) Delta_ka]_{p_k},  Delta_ka = sum of the input embeddings of a's verb and object tokens,
#              placed on the subject row p_k                                                       (eq. 1)
#   keep its part orthogonal to the subject and bound it:  d = c - <c, h^> h^,  b = d / sqrt(|d|^2 + (rho |h|)^2) (2)
#   average the co-required actions:  m_k = mean_a b_ka;  rotate the (multi-subject orthogonalised) subject row
#   toward m_k, keeping its norm:  H_pk = |h| (cos phi h^ + sin phi m / |m|),  phi = phi_max |m|          (3)
#   Each segment of frames (cut at every interval boundary) gets its own copy of H with its own events rotated in.
#
#   Attention side (sec. 4.2, concurrent action guidance): at early steps the latent is updated so that all
#   actions requested together are attended to where their subject is:
#       q_af = max_x S^_s,f(x) V_a,f(x)     (subject map normalised to max 1 per frame, detached; verb map V)
#       L_bind = sum_s sum_a v_a / |W_a| sum_{f in W_a} -log q_af                                         (4)
#           W_a = the ceil(alpha |F_u|) frames where a is weakest, v_a = soft minimum over the subject's actions
#       L_excl = sum_a sum_{s' != s_a} 1/|F_u| sum_f max_x S^_s',f V_a,f / q_af                            (5)
#       z <- z - eta gamma_t |z| g~ / |g~|,  g~ = the per-segment gradient, smoothed along time in the segment (6)
#
# How it maps onto ComfyUI here:
#   * The JVP is taken by central finite differences through the user's CLIP (a forward hook on the input
#     embedding adds +/- eps Delta to the subject row; two encodes per action). eps is a share of the subject
#     embedding's norm (fd_step), small enough for the linear response.
#   * Interval masking: the hidden verb columns are removed from the keys of every attention call that reads the
#     prompt (cross-attention: Wan, LTX-2; joint attention: MiniMax H3, whose text rows lead the sequence).
#     Removing keys is an exact key mask.
#   * Segments: each sampling step runs one model call per segment with that segment's prompt copy and hidden
#     verbs, and each segment's frames are taken from its own call (the paper does all segments in one pass with
#     per-frame masks; the result per frame is the same, the cost here is one call per segment).
#   * The latent update needs a backward pass through the guided blocks (the forward stops after the last guided
#     block). On models with joint attention (H3) the attention normaliser over the whole sequence is detached;
#     the maps' columns keep their gradient. Inference-mode weights are unfrozen as in ReSeed.
#   * Solvers: the update changes x before the step's prediction. For ODE samplers (euler) the returned x0 is
#     corrected so the step continues from the updated latent (D' + sigma_next (x' - x) / (sigma - sigma_next));
#     for samplers that rebuild each state from x0 and fresh noise (H3 distilled, lcm) no correction is needed.
#
# Values the paper leaves to its (unpublished) appendix I, exposed as inputs with our defaults: phi_max, rho, alpha,
# lambda_e, the soft-minimum temperature, eta, the set S of guided steps (guide_until), the guided blocks, the
# spatial smoothing (3x3 Gaussian) and the temporal smoothing of the gradient (Gaussian, 1 latent frame), and the
# multistep-solver correction. Subject orthogonalisation follows the cited token-orthogonalisation idea with a
# symmetric (Loewdin) orthogonalisation that keeps each row's norm. CoRActBench and its VLM judge are not ported.
#
# Events are written one per line:   subject | action | start-end
#   subject  a phrase from the prompt naming the subject; mark the mention word with *stars* ("*man* in a suit"),
#            otherwise its last word is the mention. Add #2 to use the 2nd occurrence ("he#2").
#   action   a phrase from the prompt ("lifting sheet music"); its verb is its first word unless one is *marked*.
#   start-end seconds (when clip_seconds > 0) or fractions of the clip (0-1).

import math
import re

import torch
import torch.nn.functional as F

import comfy.model_management
import comfy.samplers

from . import guidance_utils as gu

LOG = "[ZLD][CoRAct]"
STATE_KEY = "zld_coract"
STOP = {"a", "an", "the", "his", "her", "their", "its", "to", "of", "with", "and", "while", "in", "on", "at", "by",
        "for", "from", "into", "onto", "other", "him", "them", "it", "as", "then", "also", "simultaneously"}


class _Stop(Exception):
    pass


class _DifferentiableRope:
    """Makes MiniMax H3's forward differentiable for the guidance backward pass: comfy_kitchen's fused
    rms_rope_split_half custom op (no autograd formula) is swapped for comfy_kitchen's own eager version, and the
    in-place adaLN modulation / gated residual helpers for out-of-place ones (same arithmetic)."""

    def __enter__(self):
        self.saved = None
        self.saved_mm = None
        try:
            import comfy.ldm.minimax.model as mm

            def scale_shift(h, shift, scale, segments):
                return torch.cat([h[a:b] * (1.0 + mm._mod_row(scale, row, h.dtype)) + mm._mod_row(shift, row, h.dtype)
                                  for a, b, row in segments], dim=0)

            def gate(x, g, other, segments):
                return x + torch.cat([other[a:b] * mm._mod_row(g, row, x.dtype) for a, b, row in segments], dim=0)

            self.saved_mm = (mm, mm._mod_scale_shift, mm._mod_gate, mm.MLP_CHUNK_TOKENS)
            mm._mod_scale_shift, mm._mod_gate, mm.MLP_CHUNK_TOKENS = scale_shift, gate, 1 << 62
        except Exception:  # noqa: BLE001
            self.saved_mm = None
        try:
            import comfy.quant_ops as qo
            from comfy_kitchen.backends.eager import rope as eager
            ck = qo.ck
            if hasattr(ck, "rms_rope_split_half") and hasattr(eager, "rms_rope_split_half"):
                self.saved = (ck, ck.rms_rope_split_half)
                ck.rms_rope_split_half = eager.rms_rope_split_half
        except Exception:  # noqa: BLE001
            self.saved = None
        return self

    def __exit__(self, *a):
        if self.saved_mm is not None:
            mm, f1, f2, n = self.saved_mm
            mm._mod_scale_shift, mm._mod_gate, mm.MLP_CHUNK_TOKENS = f1, f2, n
        if self.saved is not None:
            ck, fn = self.saved
            ck.rms_rope_split_half = fn
        return False


# ============================================================================ events and token positions

def parse_events(text, clip_seconds=0.0):
    evs = []
    for raw in (text or "").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = [p.strip() for p in line.split("|")]
        if len(parts) != 3:
            raise ValueError(f"{LOG} can't read '{line}': use 'subject | action | start-end'.")
        m = re.fullmatch(r"([\d.]+)\s*(?:-|to|–)\s*([\d.]+)\s*s?", parts[2])
        if not m:
            raise ValueError(f"{LOG} can't read the time '{parts[2]}' in '{line}' (use e.g. 2-4).")
        a, b = float(m.group(1)), float(m.group(2))
        if clip_seconds > 0:
            a, b = a / clip_seconds, b / clip_seconds
        if not (0 <= a < b):
            raise ValueError(f"{LOG} empty interval in '{line}'.")
        evs.append(dict(subject=parts[0], action=parts[1], a=max(0.0, a), b=min(1.0, b)))
    if not evs:
        raise ValueError(f"{LOG} no events.")
    return evs


def _norm_word(w):
    return re.sub(r"[^\w']", "", w.lower())


def _words(text):
    """[(start, end, word)] split on whitespace, like ComfyUI's tokenizers do."""
    out = []
    for m in re.finditer(r"\S+", text):
        w = m.group(0)
        a, b = m.start(), m.end()
        while b > a + 1 and not (text[b - 1].isalnum() or text[b - 1] in "'*"):
            b -= 1                      # trailing punctuation is not part of the word's tokens
        while a < b - 1 and not (text[a].isalnum() or text[a] in "'*"):
            a += 1
        out.append((a, b, text[a:b]))
    return out


def find_phrase(prompt, phrase):
    """Char spans of the phrase's words in the prompt. phrase: words, optional *marked* words, optional '#n'.
    Returns (spans of all words, spans of marked words)."""
    occ = 1
    m = re.search(r"#(\d+)\s*$", phrase)
    if m:
        occ = int(m.group(1))
        phrase = phrase[:m.start()]
    pw = _words(phrase)
    marked = [i for i, (_, _, w) in enumerate(pw) if w.startswith("*") and w.rstrip(",.;:!?").endswith("*")]
    target = [_norm_word(w.replace("*", "")) for _, _, w in pw]
    target_idx = [i for i, t in enumerate(target) if t]
    target = [t for t in target if t]
    if not target:
        raise ValueError(f"{LOG} empty phrase.")
    words = _words(prompt)
    norm = [_norm_word(w) for _, _, w in words]
    hits = [i for i in range(len(norm) - len(target) + 1) if norm[i:i + len(target)] == target]
    if len(hits) < occ:
        raise ValueError(f"{LOG} '{phrase.strip()}' is not in the prompt" + (f" {occ} times" if occ > 1 else "") + ".")
    i0 = hits[occ - 1]
    spans = [(words[i0 + j][0], words[i0 + j][1]) for j in range(len(target))]
    mk = [spans[target_idx.index(i)] for i in marked if i in target_idx]
    return spans, mk


class TokenMap:
    """Maps prompt character spans to rows of the tokenised prompt (embedding rows) by counting the tokens of
    word-boundary prefixes. Works for SentencePiece and byte-level BPE tokenizers."""

    def __init__(self, clip, prompt):
        self.clip, self.prompt = clip, prompt
        tok = clip.tokenize(prompt)
        self.key = next(iter(tok))
        if len(tok[self.key]) != 1:
            raise ValueError(f"{LOG} the prompt is longer than one chunk of this text encoder; shorten it.")
        self.tokens = tok
        self.n_rows = len(tok[self.key][0])
        sd = getattr(clip.tokenizer, getattr(clip.tokenizer, "clip", ""), None)
        self.start = 1 if (sd is not None and getattr(sd, "start_token", None) is not None and
                           getattr(sd, "tokens_start", 1) == 1) else 0
        self.pad = getattr(sd, "pad_token", None)
        self.end = getattr(sd, "end_token", None)
        self._cache = {}

    def _count(self, s):
        if s in self._cache:
            return self._cache[s]
        if not s.strip():
            return 0
        ids = [e[0] for e in self.clip.tokenize(s)[self.key][0]]
        while ids and self.pad is not None and ids[-1] == self.pad:
            ids.pop()
        if ids and self.end is not None and ids[-1] == self.end:
            ids.pop()
        n = len(ids) - self.start
        self._cache[s] = n
        return n

    def rows(self, c0, c1):
        a = self._count(self.prompt[:c0].rstrip())
        b = self._count(self.prompt[:c1])
        return list(range(self.start + a, self.start + max(b, a + 1)))


# ============================================================================ encoder with an input perturbation

def _embedding(clip):
    best = None
    for m in clip.cond_stage_model.modules():
        if isinstance(m, torch.nn.Embedding) and (best is None or m.num_embeddings > best.num_embeddings):
            best = m
    if best is None:
        raise ValueError(f"{LOG} could not find this text encoder's input embedding.")
    return best


def encode(clip, tokens, perturb=None, capture=None):
    """Encoder output [L, D] (float32). perturb = (row, vector) added to that input embedding row; capture = list
    of rows whose input embeddings are stored in capture_out."""
    emb = _embedding(clip)
    store = {}

    def hook(mod, inp, out):
        if out.ndim != 3:
            return out
        if capture is not None:
            store["rows"] = out[0, capture].detach().float().clone()
        if perturb is not None:
            out = out.clone()
            r, vec = perturb
            out[:, r] = out[:, r] + vec.to(out.device, out.dtype)
        return out

    h = emb.register_forward_hook(hook)
    try:
        cond = clip.encode_from_tokens(tokens)
    finally:
        h.remove()
    if isinstance(cond, (list, tuple)):
        cond = cond[0]
    return cond[0].float(), store.get("rows")


def _loewdin(rows):
    """Symmetric orthogonalisation of rows [m, D], each keeping its norm."""
    if rows.shape[0] < 2:
        return rows
    n = rows.norm(dim=1, keepdim=True).clamp_min(1e-12)
    S = rows @ rows.T
    w, V = torch.linalg.eigh(0.5 * (S + S.T))
    inv_sqrt = (V * w.clamp_min(1e-12 * float(w.max())).rsqrt()) @ V.T
    Q = inv_sqrt @ rows
    return Q / Q.norm(dim=1, keepdim=True).clamp_min(1e-12) * n


def build_plan(clip, prompt, events_text, clip_seconds=0.0, phi_max=0.8, rho=0.5, fd_step=0.01,
               mask_scope="verb", rotate=True):
    """Everything the guider needs that depends only on the text: base encoding, per-event rotated rows, hidden
    verb columns, map columns."""
    evs = parse_events(events_text, clip_seconds)
    tm = TokenMap(clip, prompt)
    tokens = tm.tokens
    # base encoding: output rows vs embedding rows (an encoder may add or drop rows in front)
    H, _ = encode(clip, tokens)
    off = H.shape[0] - tm.n_rows if H.shape[0] != tm.n_rows else 0
    subj_ids, subjects = {}, []
    for e in evs:
        spans, mk = find_phrase(prompt, e["subject"])
        mention = mk[-1] if mk else spans[-1]
        key = re.sub(r"\s*#\d+\s*$", "", e["subject"].replace("*", "")).strip().lower()
        if key not in subj_ids:
            subj_ids[key] = len(subjects)
            subjects.append(dict(name=key, mention_in=tm.rows(*mention)[-1],
                                 phrase_in=sorted({r for s in spans for r in tm.rows(*s)})))
        e["s"] = subj_ids[key]
        aspans, amk = find_phrase(prompt, e["action"])
        content = [s for s in aspans if _norm_word(prompt[s[0]:s[1]]) not in STOP] or aspans
        verb = amk if amk else [content[0]]
        e["verb_in"] = sorted({r for s in verb for r in tm.rows(*s)})
        e["obj_in"] = sorted({r for s in content for r in tm.rows(*s)})
        e["hide_in"] = e["verb_in"] if mask_scope == "verb" else e["obj_in"]
    to_out = lambda r: r + off
    for s in subjects:
        s["mention"] = to_out(s["mention_in"])
        s["phrase"] = [to_out(r) for r in s["phrase_in"]]
    for e in evs:
        e["verb"] = [to_out(r) for r in e["verb_in"]]
        e["hide"] = [to_out(r) for r in e["hide_in"]]
    for r in [s["mention"] for s in subjects] + [r for e in evs for r in e["verb"]]:
        if not (0 <= r < H.shape[0]):
            raise ValueError(f"{LOG} token position {r} is outside the encoded prompt ({H.shape[0]} rows); this text "
                             f"encoder adds or drops rows in a way the token map can't follow.")
    # orthogonalised subject rows
    rows = torch.stack([H[s["mention"]] for s in subjects])
    hbar = _loewdin(rows)
    # action directions b_ka by central finite differences of the encoder (eq. 1-2)
    report = []
    for e in evs:
        s = subjects[e["s"]]
        _, Ein = encode(clip, tokens, capture=e["obj_in"] + [s["mention_in"]])
        delta = Ein[:-1].sum(0)
        hp_in = Ein[-1]
        eps = fd_step * float(hp_in.norm()) / max(float(delta.norm()), 1e-12)
        Hp, _ = encode(clip, tokens, perturb=(s["mention_in"], eps * delta))
        Hm, _ = encode(clip, tokens, perturb=(s["mention_in"], -eps * delta))
        c = (Hp[s["mention"]] - Hm[s["mention"]]) / (2 * eps)
        h = hbar[e["s"]]
        hh = h / h.norm().clamp_min(1e-12)
        d = c - (c @ hh) * hh
        e["dir"] = d / torch.sqrt(d.pow(2).sum() + (rho * h.norm()) ** 2)
    # segments at all interval boundaries (fractions of the clip)
    cuts = sorted({0.0, 1.0} | {e["a"] for e in evs} | {e["b"] for e in evs})
    segs = []
    for a, b in zip(cuts, cuts[1:]):
        if b - a <= 1e-9:
            continue
        mid = 0.5 * (a + b)
        active = [i for i, e in enumerate(evs) if e["a"] <= mid < e["b"]]
        Hu = H.clone()
        for si, s in enumerate(subjects):
            Hu[s["mention"]] = hbar[si]
        rot = {}
        for si, s in enumerate(subjects):
            acts = [i for i in active if evs[i]["s"] == si]
            if not acts or not rotate:
                continue
            m = torch.stack([evs[i]["dir"] for i in acts]).mean(0)
            mn = float(m.norm())
            if mn < 1e-9:
                continue
            h = hbar[si]
            hn = h.norm()
            phi = phi_max * mn
            Hu[s["mention"]] = hn * (math.cos(phi) * h / hn + math.sin(phi) * m / mn)
            rot[s["name"]] = round(math.degrees(phi), 1)
        hidden = sorted({r for i, e in enumerate(evs) if i not in active for r in e["hide"]})
        segs.append(dict(a=a, b=b, active=active, H=Hu, hidden=hidden, rot=rot))
        report.append(f"{a:.2f}-{b:.2f}: " + (", ".join(f"{subjects[evs[i]['s']]['name']}: {evs[i]['action']}"
                                                           for i in active) or "no action")
                      + (f" | rotation {rot}" if rot else "") + (f" | hides {len(hidden)} verb token(s)" if hidden else ""))
    return dict(H=H, events=evs, subjects=subjects, segments=segs, report=report)


# ============================================================================ attention override

def _heads_of(args, kwargs):
    if len(args) > 3:
        return args[3]
    return kwargs.get("heads")


def _bhnd(t, heads, sr):
    if sr:
        return t
    b, n, inner = t.shape
    return t.reshape(b, n, heads, inner // heads).transpose(1, 2)


class State:
    def __init__(self):
        self.seg = None              # current segment dict
        self.n_ctx = 0
        self.kind = "cross"
        self.collect = False
        self.blocks = None           # guided blocks (set) or None for all
        self.stop_after = None
        self.groups = {}             # name -> list of context rows
        self.acc = {}                # name -> [sum map [N], count]
        self.n_video = None
        self.video_rows = None       # (a, b) query rows of the video (H3)
        self.warned = False
        self.matched = False


def make_override(st, prev=None):
    def call(func, *a, **kw):
        if prev is not None:
            return prev(func, *a, **kw)
        return func(*a, **kw)

    def override(func, *args, **kwargs):
        to = kwargs.get("transformer_options") or {}
        if to.get(STATE_KEY) is not st or st.seg is None or len(args) < 3:
            return call(func, *args, **kwargs)
        heads = _heads_of(args, kwargs)
        q, k, v = args[:3]
        sr = bool(kwargs.get("skip_reshape", False))
        sdim = 2 if sr else 1
        nq, nk = q.shape[sdim], k.shape[sdim]
        bi = to.get("block_index")
        if st.stop_after is not None and bi is not None and int(bi) > st.stop_after:
            raise _Stop()
        # where the prompt sits among the keys
        if st.kind == "h3":
            lay = to.get("minimax_h3_layout")
            if lay is None or nq != nk:
                return call(func, *args, **kwargs)
            t0 = 0
            vids = [(a, b) for a, b, kd in lay.segments if kd == "video"]
            st.video_rows = vids[0] if vids else None
        else:
            if nk != st.n_ctx or nq == nk:
                return call(func, *args, **kwargs)
            t0 = 0
            st.video_rows = (0, nq)
        st.matched = True
        # attention maps for the guidance (before hiding: the hidden verbs belong to other segments)
        if st.collect and (st.blocks is None or (bi is not None and int(bi) in st.blocks)) and st.video_rows:
            qh = _bhnd(q, heads, sr).float()
            kh = _bhnd(k, heads, sr).float()
            a, b = st.video_rows
            qv = qh[:, :, a:b]
            d = qv.shape[-1]
            keep = None
            if st.seg["hidden"]:
                mask = torch.ones(nk, dtype=torch.bool, device=k.device)
                mask[torch.tensor(st.seg["hidden"], device=k.device) + t0] = False
                keep = mask.nonzero().flatten()
            with torch.no_grad():   # normaliser (detached; exact value)
                kk = kh if keep is None else kh.index_select(2, keep)
                lse = torch.cat([torch.logsumexp(qv[:, :, i:i + 4096].detach() @ kk.transpose(-1, -2) * d ** -0.5, -1)
                                 for i in range(0, qv.shape[2], 4096)], dim=2)
            for name, cols in st.groups.items():
                idx = torch.tensor([c + t0 for c in cols], device=k.device)
                logit = qv @ kh.index_select(2, idx).transpose(-1, -2) * d ** -0.5
                p = torch.exp(logit - lse.unsqueeze(-1)).mean(-1).mean((0, 1))      # mean over tokens, heads
                e = st.acc.get(name)
                st.acc[name] = [p, 1] if e is None else [e[0] + p, e[1] + 1]
        if st.seg["hidden"]:
            mask = torch.ones(nk, dtype=torch.bool, device=k.device)
            mask[torch.tensor(st.seg["hidden"], device=k.device) + t0] = False
            keep = mask.nonzero().flatten()
            k = k.index_select(sdim, keep)
            v = v.index_select(sdim, keep)
            if kwargs.get("mask") is not None:
                kwargs = dict(kwargs, mask=None)
            args = (q, k, v) + tuple(args[3:])
        return call(func, *args, **kwargs)

    return override


# ============================================================================ guider

def _gauss1d(n_sigma=1.0):
    r = max(1, int(math.ceil(2 * n_sigma)))
    x = torch.arange(-r, r + 1, dtype=torch.float32)
    w = torch.exp(-0.5 * (x / n_sigma) ** 2)
    return w / w.sum()


def _smooth_frames(m, grid):
    """m [N] map -> [T, h, w] smoothed with a 3x3 Gaussian per frame (sigma 0.5), or [T, n] when no 2D grid."""
    T, h, w = grid
    if h * w * T != m.numel():
        return m.reshape(T, -1)
    x = m.reshape(T, 1, h, w)
    k1 = torch.exp(-0.5 * (torch.arange(-1, 2, dtype=torch.float32, device=m.device) / 0.5) ** 2)
    k2 = (k1[:, None] * k1[None, :])
    k2 = (k2 / k2.sum()).to(m.dtype)[None, None]
    return F.conv2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), k2)[:, 0].reshape(T, -1)


class CoRActGuider(comfy.samplers.CFGGuider):
    def __init__(self, model_patcher, plan, kind, guide_until, eta, alpha, lambda_e, tau, blocks, solver):
        super().__init__(model_patcher)
        self.plan = plan
        self.st = State()
        self.st.kind = kind
        self.st.n_ctx = plan["H"].shape[0]
        self.guide_until, self.eta, self.alpha, self.lambda_e, self.tau = guide_until, eta, alpha, lambda_e, tau
        self.block_spec = blocks
        self.solver = solver
        self.log = dict(updates=0, losses=[])
        self._frames = None

    # ---------------------------------------------------------------- helpers
    def _mo(self, model_options, seg):
        mo = gu.no_prefix_cache(model_options)
        to = dict(mo.get("transformer_options", {}))
        to[STATE_KEY] = self.st
        to["optimized_attention_override"] = make_override(self.st, to.get("optimized_attention_override"))
        mo["transformer_options"] = to
        return mo

    def _seg_frames(self, T):
        out = []
        for s in self.plan["segments"]:
            a = int(round(s["a"] * T))
            b = int(round(s["b"] * T))
            out.append((a, max(b, a + 1) if s["b"] >= 1.0 or b > a else b))
        # make it a partition of [0, T)
        fixed, cur = [], 0
        for i, (a, b) in enumerate(out):
            b = T if i == len(out) - 1 else min(max(b, cur), T)
            fixed.append((cur, b))
            cur = b
        return fixed

    def _blocks(self):
        n = None
        dm = self.inner_model.diffusion_model
        for name in ("blocks", "transformer_blocks", "layers"):
            if hasattr(dm, name):
                n = len(getattr(dm, name))
                break
        if n is None:
            return None
        t = str(self.block_spec).strip().lower()
        if t in ("", "auto"):
            return set(range(int(round(n * 0.375)), max(int(round(n * 0.875)), int(round(n * 0.375)) + 1)))
        if t == "all":
            return set(range(n))
        from .donor_motion import parse_index_list
        return set(parse_index_list(t, n, "blocks"))

    def _cond(self, j):
        return self.conds.get(f"seg_{j}")

    # ---------------------------------------------------------------- prediction
    def predict_noise(self, x, timestep, model_options={}, seed=None):
        shapes = getattr(self.inner_model, "latent_shapes", None)
        parts = gu.split(x, shapes)
        vid = parts[0]
        T = vid.shape[2] if vid.ndim == 5 else 1
        frames = self._seg_frames(T)
        n_steps, i_step = self._step(timestep, model_options)
        guided = (self.eta > 0 and i_step is not None and bool(n_steps)
                  and i_step < math.ceil(self.guide_until * n_steps))
        x_used = x
        if guided:
            n_s = max(1, math.ceil(self.guide_until * n_steps))
            gamma = 1.0 - i_step / n_s
            try:
                x_used = self._update(x, timestep, model_options, frames, shapes, gamma)
            except torch.OutOfMemoryError:
                comfy.model_management.soft_empty_cache()
                print(f"{LOG} out of memory in the guidance backward pass; this step runs without it.")
                x_used = x
        out = self._denoise(x_used, timestep, model_options, frames, shapes)
        if x_used is not x and self.solver == "ODE (euler)":
            sig = float(timestep.flatten()[0])
            nxt = self._next_sigma(sig, model_options)
            if nxt is not None and sig - nxt > 1e-8:
                out = out + (nxt / (sig - nxt)) * (x_used - x)
        return out

    def _step(self, timestep, model_options):
        to = model_options.get("transformer_options", {})
        sched = to.get("zld_run_sigmas") if gu.ranged(model_options) else to.get("sample_sigmas")
        if sched is None:
            return None, None
        sched = sched.flatten().float().cpu()
        s = float(timestep.flatten()[0])
        return len(sched) - 1, int(torch.argmin((sched[:-1] - s).abs()))

    def _next_sigma(self, s, model_options):
        sched = model_options.get("transformer_options", {}).get("sample_sigmas")
        if sched is None:
            return None
        sched = sched.flatten().float().cpu()
        i = int(torch.argmin((sched[:-1] - s).abs()))
        return float(sched[i + 1])

    def _denoise(self, x, timestep, model_options, frames, shapes):
        from .edit_guiders import _one
        neg = self.conds.get("negative")
        outs = []
        for j, seg in enumerate(self.plan["segments"]):
            self.st.seg = seg
            mo = self._mo(model_options, seg)
            try:
                c = _one(self.inner_model, self._cond(j), x, timestep, mo)
                if neg is not None and self.cfg != 1.0:
                    u = _one(self.inner_model, neg, x, timestep, gu.no_prefix_cache(model_options))
                    c = u + self.cfg * (c - u)
            finally:
                self.st.seg = None
            outs.append(c)
        if not self.st.matched and not self.st.warned:
            self.st.warned = True
            print(f"{LOG} note: no attention call of this model reads the prompt as {self.st.n_ctx} keys, so verb hiding "
                  f"and the attention guidance can't act here (the text side still does). Supported: Wan, MiniMax H3, "
                  f"LTX-2 when its prompt keeps its token count.")
        if len(outs) == 1:
            return outs[0]
        ps = [gu.split(o, shapes) for o in outs]
        res = [p.clone() for p in ps[0]]
        v = res[0]
        if v.ndim == 5:
            for j, (a, b) in enumerate(frames):
                v[:, :, a:b] = ps[j][0][:, :, a:b]
        # other streams (audio): from the segment that covers most of the clip at that time -> use proportional
        # blend over the audio's own time axis
        for si in range(1, len(res)):
            p = res[si]
            n = p.shape[-1]
            acc = torch.zeros_like(p)
            for j, (a, b) in enumerate(frames):
                T = v.shape[2]
                ta, tb = int(round(a / T * n)), int(round(b / T * n))
                acc[..., ta:tb] = ps[j][si][..., ta:tb]
            res[si] = acc
        return gu.join(res, outs[0], shapes)

    # ---------------------------------------------------------------- latent update (eq. 4-6)
    def _update(self, x, timestep, model_options, frames, shapes, gamma):
        from .edit_guiders import _one
        from .reseed import _Unfreeze
        st = self.st
        blocks = self._blocks()
        st.blocks = blocks
        st.stop_after = max(blocks) if blocks else None
        subj = self.plan["subjects"]
        evs = self.plan["events"]
        grad_total = None
        losses = []
        was = getattr(comfy.model_management, "in_training", False)
        comfy.model_management.in_training = True
        try:
            for j, seg in enumerate(self.plan["segments"]):
                if not seg["active"]:
                    continue
                st.groups = {f"s{si}": s["phrase"] for si, s in enumerate(subj)}
                for i in seg["active"]:
                    st.groups[f"a{i}"] = evs[i]["verb"]
                with torch.inference_mode(False), torch.enable_grad():
                    xg = x.detach().clone().requires_grad_(True)
                    with _Unfreeze(), _DifferentiableRope():
                        st.acc, st.collect, st.seg = {}, True, seg
                        mo = self._mo(model_options, seg)
                        try:
                            _one(self.inner_model, self._cond(j), xg, timestep, mo)
                        except _Stop:
                            pass
                        finally:
                            st.collect, st.seg = False, None
                        loss = self._loss(seg, frames[j], gu.split(xg, shapes)[0])
                    if loss is None:
                        continue
                    (g,) = torch.autograd.grad(loss, xg)
                losses.append(float(loss))
                gp = gu.split(g.detach(), shapes)
                gv = gp[0].float()
                a, b = frames[j]
                m = torch.zeros_like(gv)
                if gv.ndim == 5:
                    seg_g = gv[:, :, a:b]
                    if seg_g.shape[2] > 1:
                        k = _gauss1d(1.0).to(gv.device)
                        r = (k.numel() - 1) // 2
                        y = seg_g.movedim(2, -1).reshape(-1, 1, seg_g.shape[2])
                        y = F.conv1d(F.pad(y, (r, r), mode="replicate"), k[None, None])
                        seg_g = y.reshape(*seg_g.movedim(2, -1).shape).movedim(-1, 2)
                    m[:, :, a:b] = seg_g
                else:
                    m = gv
                grad_total = m if grad_total is None else grad_total + m
        finally:
            comfy.model_management.in_training = was
            st.acc, st.groups = {}, {}
        if grad_total is None:
            return x
        parts = gu.split(x, shapes)
        v = parts[0]
        gn = grad_total.norm().clamp_min(1e-12)
        step = self.eta * gamma * float(v.float().norm()) * grad_total / gn
        parts = [v - step.to(v.dtype)] + list(parts[1:])
        self.log["updates"] += 1
        self.log["losses"].append(sum(losses))
        return gu.join(parts, x, shapes)

    def _grid(self, vid, n):
        T, H, W = vid.shape[2], vid.shape[3], vid.shape[4]
        for p in (2, 1):
            if T * (H // p) * (W // p) == n:
                return T, H // p, W // p
        return T, 1, n // max(T, 1)

    def _loss(self, seg, fr, vid):
        st = self.st
        if not st.acc or vid.ndim != 5:
            return None
        any_map = next(iter(st.acc.values()))[0]
        grid = self._grid(vid, any_map.numel())
        if grid[0] * grid[1] * grid[2] != any_map.numel():
            return None
        maps = {k: _smooth_frames(v[0] / v[1], grid) for k, v in st.acc.items()}    # [T, n_site]
        a, b = fr
        subj = self.plan["subjects"]
        evs = self.plan["events"]
        Shat = {}
        for si in range(len(subj)):
            S = maps[f"s{si}"][a:b].detach()
            Shat[si] = S / S.amax(dim=1, keepdim=True).clamp_min(1e-12)
        L_bind = 0.0
        L_excl = 0.0
        nF = b - a
        by_s = {}
        for i in seg["active"]:
            by_s.setdefault(evs[i]["s"], []).append(i)
        for si, acts in by_s.items():
            qs = {i: (Shat[si] * maps[f"a{i}"][a:b]).amax(dim=1).clamp_min(1e-12) for i in acts}   # [nF]
            means = torch.stack([qs[i].detach().mean() for i in acts])
            vw = torch.softmax(-means / max(self.tau * float(means.mean().clamp_min(1e-12)), 1e-12), dim=0)
            for wi, i in zip(vw, acts):
                q = qs[i]
                nW = max(1, math.ceil(self.alpha * nF))
                W = torch.topk(-q.detach(), nW).indices
                L_bind = L_bind + float(wi) * len(acts) / nW * (-torch.log(q[W])).sum()
                for so in range(len(subj)):
                    if so == si:
                        continue
                    other = (Shat[so] * maps[f"a{i}"][a:b]).amax(dim=1)
                    L_excl = L_excl + (other / q.detach()).mean()
        return L_bind + self.lambda_e * L_excl


def model_kind(model):
    n = type(model.model.diffusion_model).__name__.lower()
    m = type(model.model.diffusion_model).__module__
    if "minimax" in m or "h3" in n:
        return "h3"
    return "cross"
