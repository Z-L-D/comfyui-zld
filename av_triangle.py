# av_triangle.py
#
# The Attention Triangle (arXiv 2609.03586): bind a sound to the object that
# makes it in a joint audio-video model by adding pre-softmax biases to the
# three cross-modal attention paths (text<->video, text<->audio, audio<->video).
#
#   G_VA   = mV_src mA_snd^T + (1 - mV_src)(1 - mA_snd)^T
#   B_A->V = -lambda (1 - G_VA)          (video queries, audio keys)
#   B_V->A = B_A->V^T                    (audio queries, video keys)
#   B_T->V = beta mV_src mT_src^T - gamma (mV_src mT_cmp^T + mV_cmp mT_src^T)
#   B_T->A = beta mA_snd mT_snd^T - gamma (mA_snd mT_csnd^T + mA_csnd mT_snd^T)
#
#   mV_src / mV_cmp   source / competitor object region on the video tokens
#   mA_snd / mA_csnd  where the sound / competitor sound is in the audio tokens
#   mT_*              text-token indicators for the matching prompt words
#
# The paper builds mV with SAM3 on a decoded baseline and mA from the
# audio->sound-word attention of that baseline. Here:
#   * mV comes from optional MASK inputs (e.g. SAM3 on a baseline decode), or,
#     if none is given, from the video->object-word attention recorded during
#     the first `record_steps` steps of the same run (normalised, threshold
#     video_threshold);
#   * mA always comes from the audio->sound-word attention recorded the same
#     way (threshold audio_threshold, paper 0.3).
# During the recording steps only the biases whose masks are already known
# are applied.
#
# LTX-2: the six attention modules of each block are tagged with a forward
#   pre-hook so the attention override knows which path it is serving. The
#   text biases are applied to conditional batch rows only.
# MiniMax H3: one joint self-attention; the video and audio query rows are run
#   through SDPA with the bias in query chunks (slower; block_stride > 1 uses
#   every n-th block only).

import math

import torch
import torch.nn.functional as F

import comfy.patcher_extension

LOG = "[ZLD][AttnTriangle]"
STATE_KEY = "zld_triangle"
SITE_KEY = "zld_site"
GRID_KEY = "zld_triangle_grid"
WRAPPER_KEY = "zld_attention_triangle"

LTX_SITES = {"attn1": "v_self", "attn2": "t2v", "audio_attn1": "a_self", "audio_attn2": "t2a",
             "audio_to_video_attn": "a2v", "video_to_audio_attn": "v2a"}


# ----------------------------------------------------------------------------
# state
# ----------------------------------------------------------------------------

class TriangleState:
    def __init__(self, rows, lam, beta, gamma, record_steps, audio_threshold, video_threshold,
                 mask_src=None, mask_cmp=None, start_percent=0.0, end_percent=1.0, block_stride=1,
                 query_chunk=2048):
        self.rows = rows      # dict name -> (list[int], anchor) for src, snd, cmp, csnd
        self.lam, self.beta, self.gamma = lam, beta, gamma
        self.record_steps = record_steps
        self.thr_a, self.thr_v = audio_threshold, video_threshold
        self.user_src, self.user_cmp = mask_src, mask_cmp
        self.start, self.end = start_percent, end_percent
        self.block_stride = max(1, int(block_stride))
        self.chunk = query_chunk
        self.reset()

    def reset(self):
        self.acc = {}         # name -> accumulated attention mass [N]
        self.masks = {}       # name -> [N] float in [0, 1]
        self.last_sigma = None
        self.logged = False
        self.applied = 0

    # text indicator over k_len text rows
    def text_vec(self, name, n_text, device):
        rows, anchor = self.rows.get(name, ([], "start"))
        if not rows:
            return None
        idx = [(n_text - r) if anchor == "end" else r for r in rows]
        idx = [i for i in idx if 0 <= i < n_text]
        if not idx:
            return None
        v = torch.zeros(n_text, device=device)
        v[idx] = 1.0
        return v

    def video_mask(self, name, grid, device):
        """[Nv] mask for 'src'/'cmp' from the user MASK, else the recorded one."""
        user = self.user_src if name == "src" else self.user_cmp
        key = "v_" + name
        if user is not None and grid is not None:
            ck = ("user", name, tuple(grid))
            if ck not in self.masks:
                t, h, w = grid
                m = user.float()
                if m.ndim == 2:
                    m = m[None]
                m = F.interpolate(m[None, None], size=(t, h, w), mode="trilinear", align_corners=False)[0, 0]
                self.masks[ck] = (m > 0.5).float().flatten()
            return self.masks[ck].to(device)
        return self.masks.get(key, None)

    def record(self, name, mass):
        mass = mass.detach().float()
        if name in self.acc and self.acc[name].shape == mass.shape:
            self.acc[name] += mass
        else:
            self.acc[name] = mass.clone()

    def finalize(self):
        for name, thr in (("a_snd", self.thr_a), ("a_csnd", self.thr_a), ("v_src", self.thr_v), ("v_cmp", self.thr_v)):
            if name in self.acc and name not in self.masks:
                a = self.acc[name]
                a = (a - a.min()) / (a.max() - a.min()).clamp_min(1e-8)
                self.masks[name] = (a > thr).float()
        if not self.logged:
            s = ", ".join(f"{k}={int(v.sum())}/{v.numel()}" for k, v in self.masks.items() if isinstance(k, str))
            print(f"{LOG} masks ready: {s or 'none'}")
            self.logged = True


def _step(to):
    ss, cur = to.get("sample_sigmas", None), to.get("sigmas", None)
    if ss is None or cur is None:
        return None, None
    ss = ss.flatten().float().cpu()
    n = max(1, ss.numel() - 1)
    c = float(cur.flatten()[0])
    idx = 0
    for i in range(n):
        if float(ss[i]) >= c - 1e-5:
            idx = i
        else:
            break
    return idx, n


def _cond_rows(to, batch):
    """[batch] 1.0 for conditional rows (cond_or_uncond == 0)."""
    cu = to.get("cond_or_uncond", None)
    if not cu:
        return torch.ones(batch)
    per = max(1, batch // len(cu))
    return torch.tensor([1.0 if c == 0 else 0.0 for c in cu]).repeat_interleave(per)[:batch]


def _bhnd(t, heads, skip_reshape):
    if skip_reshape:
        return t
    b, n, inner = t.shape
    return t.reshape(b, n, heads, inner // heads).transpose(1, 2)


def _attn_mass(q, k, heads, skip_reshape, col_vec, max_rows=4096):
    """Mean over heads/batch of the softmax attention mass each query row puts on col_vec columns. -> [Nq]"""
    qh, kh = _bhnd(q, heads, skip_reshape).float(), _bhnd(k, heads, skip_reshape).float()
    d = qh.shape[-1]
    out = []
    for a in range(0, qh.shape[2], max_rows):
        p = torch.softmax(qh[:, :, a:a + max_rows] @ kh.transpose(-1, -2) * d ** -0.5, dim=-1)
        out.append((p * col_vec[None, None, None]).sum(-1).mean((0, 1)))
    return torch.cat(out)


def _merge_mask(existing, bias):
    """bias [B or 1, 1, N, M] (float) + an existing mask in ComfyUI attention conventions."""
    if existing is None:
        return bias
    m = existing
    if m.dtype == torch.bool:
        m = torch.zeros(m.shape, device=bias.device, dtype=bias.dtype).masked_fill(~m.to(bias.device), float("-inf"))
    if m.ndim == 2:
        m = m.unsqueeze(0)
    if m.ndim == 3:
        m = m.unsqueeze(1)
    return m.to(bias.dtype) + bias


def _masked_call(q, k, v, heads, bias, kwargs):
    from comfy.ldm.modules.attention import attention_pytorch
    kw = dict(kwargs)
    existing = kw.pop("mask", None)
    mask = _merge_mask(existing, bias.to(q.dtype if q.dtype in (torch.float16, torch.bfloat16, torch.float32) else torch.float32))
    return attention_pytorch(q, k, v, heads, mask=mask, **kw)


# ----------------------------------------------------------------------------
# bias builders
# ----------------------------------------------------------------------------

def b_av(st, mV, mA):
    g = mV[:, None] * mA[None, :] + (1 - mV)[:, None] * (1 - mA)[None, :]
    return -st.lam * (1.0 - g)                                              # [Nv, Na]


def b_tx(st, m_obj, m_other_obj, t_obj, t_cmp):
    """beta m_obj t_obj^T - gamma (m_obj t_cmp^T + m_other t_obj^T)."""
    b = st.beta * m_obj[:, None] * t_obj[None, :]
    if t_cmp is not None:
        b = b - st.gamma * m_obj[:, None] * t_cmp[None, :]
    if m_other_obj is not None:
        b = b - st.gamma * m_other_obj[:, None] * t_obj[None, :]
    return b


# ----------------------------------------------------------------------------
# LTX-2
# ----------------------------------------------------------------------------

def install_ltx_site_hooks(dm):
    for blk in getattr(dm, "transformer_blocks", []):
        for name, site in LTX_SITES.items():
            mod = getattr(blk, name, None)
            if mod is None or getattr(mod, "_zld_site_hook", None) is not None:
                continue

            def hook(module, args, kwargs, _site=site):
                to = kwargs.get("transformer_options", None)
                if to is not None and STATE_KEY in to:
                    to[SITE_KEY] = _site
                return None

            mod._zld_site_hook = mod.register_forward_pre_hook(hook, with_kwargs=True)


def ltx_grid_wrapper(executor, *args, **kwargs):
    x = args[0] if args else kwargs.get("x")
    to = args[5] if len(args) > 5 else kwargs.get("transformer_options")
    try:
        if to is not None and isinstance(x, (list, tuple)) and len(x) >= 2:
            vx, ax = x[0], x[1]
            ps = getattr(getattr(executor.class_obj, "patchifier", None), "patch_size", (1, 1, 1))
            to[GRID_KEY] = ((vx.shape[2] // ps[0], vx.shape[3] // ps[1], vx.shape[4] // ps[2]), int(ax.shape[2]))
    except Exception:
        pass
    return executor(*args, **kwargs)


def make_ltx_override(st, prev=None):
    def call(func, *a, **kw):
        if prev is not None:
            return prev(func, *a, **kw)
        return func(*a, **kw)

    def override(func, *args, **kwargs):
        to = kwargs.get("transformer_options") or {}
        site = to.get(SITE_KEY, None)
        if len(args) < 4 or STATE_KEY not in to or site not in ("t2v", "t2a", "a2v", "v2a"):
            return call(func, *args, **kwargs)
        q, k, v, heads = args[:4]
        sr = bool(kwargs.get("skip_reshape", False))
        nq = q.shape[2] if sr else q.shape[1]
        nk = k.shape[2] if sr else k.shape[1]
        step, total = _step(to)
        if step is None:
            return call(func, *args, **kwargs)
        cur = float(to["sigmas"].flatten()[0])
        if st.last_sigma is not None and cur > st.last_sigma + 1e-6:
            st.reset()
        st.last_sigma = cur
        grid = to.get(GRID_KEY, (None, None))[0]
        frac = step / total
        recording = step < st.record_steps
        dev = q.device
        cond = _cond_rows(to, q.shape[0]).to(dev)

        if recording and float(cond.sum()) > 0:
            ci = cond.nonzero().flatten()
            qc, kc = q[ci], k[ci]
            if site == "t2a":
                for nm, tn in (("a_snd", "snd"), ("a_csnd", "csnd")):
                    tv = st.text_vec(tn, nk, dev)
                    if tv is not None:
                        st.record(nm, _attn_mass(qc, kc, heads, sr, tv))
            elif site == "t2v":
                for nm, tn in (("v_src", "src"), ("v_cmp", "cmp")):
                    tv = st.text_vec(tn, nk, dev)
                    user = st.user_src if tn == "src" else st.user_cmp
                    if tv is not None and user is None:
                        st.record(nm, _attn_mass(qc, kc, heads, sr, tv))
        if not recording:
            st.finalize()
        if not (st.start <= frac < st.end + 1e-9):
            return call(func, *args, **kwargs)

        bias = None
        mV = st.video_mask("src", grid, dev)
        mVc = st.video_mask("cmp", grid, dev)
        mA = st.masks.get("a_snd", None)
        mAc = st.masks.get("a_csnd", None)
        if site == "t2v" and mV is not None and mV.numel() == nq:
            tsrc, tcmp = st.text_vec("src", nk, dev), st.text_vec("cmp", nk, dev)
            if tsrc is not None:
                b = b_tx(st, mV, mVc if (mVc is not None and mVc.numel() == nq) else None, tsrc, tcmp)
                bias = b[None, None] * cond.reshape(-1, 1, 1, 1)
        elif site == "t2a" and mA is not None and mA.numel() == nq:
            tsnd, tcs = st.text_vec("snd", nk, dev), st.text_vec("csnd", nk, dev)
            if tsnd is not None:
                b = b_tx(st, mA, mAc if (mAc is not None and mAc.numel() == nq) else None, tsnd, tcs)
                bias = b[None, None] * cond.reshape(-1, 1, 1, 1)
        elif site == "a2v" and mV is not None and mA is not None and mV.numel() == nq and mA.numel() == nk:
            bias = b_av(st, mV, mA)[None, None]
        elif site == "v2a" and mV is not None and mA is not None and mA.numel() == nq and mV.numel() == nk:
            bias = b_av(st, mV, mA).t()[None, None]
        if bias is None:
            return call(func, *args, **kwargs)
        st.applied += 1
        return _masked_call(q, k, v, heads, bias, kwargs)

    return override


# ----------------------------------------------------------------------------
# MiniMax H3
# ----------------------------------------------------------------------------

def _seg(layout, kinds):
    return [(a, b) for a, b, kd in layout.segments if kd in kinds]


def make_h3_override(st, prev=None):
    def call(func, *a, **kw):
        if prev is not None:
            return prev(func, *a, **kw)
        return func(*a, **kw)

    def override(func, *args, **kwargs):
        to = kwargs.get("transformer_options") or {}
        layout = to.get("minimax_h3_layout", None)
        if len(args) < 4 or layout is None or STATE_KEY not in to or not kwargs.get("skip_reshape", False):
            return call(func, *args, **kwargs)
        q, k, v, heads = args[:4]
        if q.shape[2] != k.shape[2]:
            return call(func, *args, **kwargs)
        bi = int(to.get("block_index", 0) or 0)
        step, total = _step(to)
        if step is None:
            return call(func, *args, **kwargs)
        cur = float(to["sigmas"].flatten()[0])
        if st.last_sigma is not None and cur > st.last_sigma + 1e-6:
            st.reset()
        st.last_sigma = cur
        dev = q.device
        n = q.shape[2]
        text = _seg(layout, ("text",))
        vid = _seg(layout, ("video",))
        aud = _seg(layout, ("audio",))
        if not text or not vid or not aud:
            return call(func, *args, **kwargs)
        (ta, tb), (va, vb), (aa, ab) = text[0], vid[0], aud[0]
        nt = tb - ta
        cond = float(_cond_rows(to, q.shape[0])[0]) > 0
        recording = step < st.record_steps
        if recording and cond:
            def tv_full(name):
                tv = st.text_vec(name, nt, dev)
                if tv is None:
                    return None
                full = torch.zeros(n, device=dev)
                full[ta:tb] = tv
                return full
            for nm, tn in (("a_snd", "snd"), ("a_csnd", "csnd")):
                tvf = tv_full(tn)
                if tvf is not None:
                    st.record(nm, _attn_mass(q[:, :, aa:ab], k, heads, True, tvf))
            for nm, tn in (("v_src", "src"), ("v_cmp", "cmp")):
                user = st.user_src if tn == "src" else st.user_cmp
                tvf = tv_full(tn)
                if tvf is not None and user is None:
                    st.record(nm, _attn_mass(q[:, :, va:vb], k, heads, True, tvf, max_rows=1024))
        if not recording:
            st.finalize()
        frac = step / total
        if not (st.start <= frac < st.end + 1e-9) or bi % st.block_stride != 0:
            return call(func, *args, **kwargs)
        sig = getattr(layout, "signature", None)
        grid = (sig[1], sig[2] // 2, sig[3] // 2) if sig is not None else None
        mV = st.video_mask("src", grid, dev)
        mVc = st.video_mask("cmp", grid, dev)
        mA = st.masks.get("a_snd", None)
        mAc = st.masks.get("a_csnd", None)
        nv, na = vb - va, ab - aa
        if mV is not None and mV.numel() != nv:
            mV = None
        if mVc is not None and mVc.numel() != nv:
            mVc = None
        if mA is not None and mA.numel() != na:
            mA = None
        if mAc is not None and mAc.numel() != na:
            mAc = None
        if mV is None and mA is None:
            return call(func, *args, **kwargs)
        out = call(func, *args, **kwargs)
        vec = lambda name: st.text_vec(name, nt, dev)
        rows_done = []
        for (ra, rb), kind in (((va, vb), "v"), ((aa, ab), "a")):
            for c0 in range(ra, rb, st.chunk):
                c1 = min(rb, c0 + st.chunk)
                bias = torch.zeros(c1 - c0, n, device=dev)
                if kind == "v" and mV is not None:
                    mv = mV[c0 - va:c1 - va]
                    mvc = mVc[c0 - va:c1 - va] if mVc is not None else None
                    if mA is not None:
                        bias[:, aa:ab] += b_av(st, mv, mA)
                    if cond and vec("src") is not None:
                        bias[:, ta:tb] += b_tx(st, mv, mvc, vec("src"), vec("cmp"))
                elif kind == "a" and mA is not None:
                    ma = mA[c0 - aa:c1 - aa]
                    mac = mAc[c0 - aa:c1 - aa] if mAc is not None else None
                    if mV is not None:
                        bias[:, va:vb] += b_av(st, mV, ma).t()
                    if cond and vec("snd") is not None:
                        bias[:, ta:tb] += b_tx(st, ma, mac, vec("snd"), vec("csnd"))
                if not bool((bias != 0).any()):
                    continue
                sub = _masked_call(q[:, :, c0:c1], k, v, heads, bias[None, None], kwargs)
                out = out.clone() if not rows_done else out
                rows_done.append((c0, c1))
                if out.dim() == 3:
                    out[:, c0:c1] = sub.to(out.dtype)
                else:
                    out[:, :, c0:c1] = sub.to(out.dtype)
        if rows_done:
            st.applied += 1
        return out

    return override


# ----------------------------------------------------------------------------
# install
# ----------------------------------------------------------------------------

def apply_triangle(model, kind, st):
    m = model.clone()
    to = m.model_options.setdefault("transformer_options", {})
    to = dict(to)
    m.model_options["transformer_options"] = to
    prev = to.get("optimized_attention_override")
    to[STATE_KEY] = st
    if kind == "ltxav":
        dm = m.model.diffusion_model
        install_ltx_site_hooks(dm)
        to["optimized_attention_override"] = make_ltx_override(st, prev)
        m.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, WRAPPER_KEY, ltx_grid_wrapper)
    elif kind == "h3":
        to["optimized_attention_override"] = make_h3_override(st, prev)
    else:
        raise ValueError("Attention Triangle needs a joint audio-video model (LTX-2 or MiniMax H3)")
    return m
