# estra.py
#
# ESTRA sparse attention (arXiv 2611.10448, code github.com/gaogaobaibai/estra), in plain PyTorch.
#
# Per attention call and head:
#   1. k-means on the queries (C_q groups) and on the keys (C_k clusters), warm-started from the previous
#      call's centroids (more iterations on the first call).
#   2. Each query group g scores every key with its centroid, a_gj = q_g . k_j / sqrt(d), and keeps its top
#      rho fraction T_g. Those keys get exact attention.
#   3. The keys a group did not keep are represented by their cluster means: for cluster c the remainder
#      R_gc = C_c \ T_g enters the softmax once, as logit q_i . k_c / sqrt(d) + log |R_gc| + delta_gc, with
#      value v_c. The log-count makes a representative stand for |R_gc| keys.
#   4. Variance-calibrated mean (VCM): delta_gc = min(alpha m2_gc, delta_max), m2_gc the mean squared distance
#      of the remaining keys to the cluster centre and alpha = mean_i |q_i|^2 / (2 d^2): the second-order
#      term of log E[exp(q . k / sqrt(d))] that a plain mean leaves out.
#   5. Exact and representative terms share one softmax.
#
# The paper runs this with FlashInfer / Triton kernels. Here it is gathers and batched matmuls, so it shows
# the method's quality and lets you compare settings; whether it is faster than your dense attention kernel
# depends on the sequence length and the GPU (ComfyUI's own Sparse Attention node has fused kernels).
#
# Rows that are not video tokens (text, references, audio) are kept exact: for MiniMax H3 they are read from
# the packed layout; elsewhere every row of a call shorter than min_tokens runs dense.

import math

import torch

LOG = "[ZLD][ESTRA]"


class ESTRAState:
    def __init__(self, density=0.05, q_clusters=64, k_clusters=256, iters_first=8, iters=2, delta_max=1.0,
                 min_tokens=4096, dense_first=0.0, dense_last=0.0, group_chunk=16, check_every=0, moments=0, log_tag=""):
        self.log_tag = str(log_tag or "")
        self.density = float(density)
        self.moments = int(moments)      # >0: Moment Splat representatives with this covariance rank (concept C3)
        self.Cq = int(q_clusters)
        self.Ck = int(k_clusters)
        self.it0 = int(iters_first)
        self.it = int(iters)
        self.delta_max = float(delta_max)
        self.min_tokens = int(min_tokens)
        self.dense_first = float(dense_first)
        self.dense_last = float(dense_last)
        self.group_chunk = int(group_chunk)
        self.check_every = int(check_every)
        self.cent = {}
        self.stats = {"sparse": 0, "dense": 0, "err": []}
        self.calls = 0
        self.wrapped = False      # True when an OUTER_SAMPLE wrapper reports at the end of each run

    def new_run(self):
        self.cent.clear()
        self.stats = {"sparse": 0, "dense": 0, "err": []}

    def end_run(self):
        if not self.stats.get("reported"):
            self.report()

    def reset_if_new_run(self, to):
        sig = to.get("sigmas")
        if sig is None:
            return
        cur = float(sig.flatten()[0])
        last = self.stats.get("last_sigma")
        if last is not None and cur > last + 1e-6:     # sigma went back up: a new sampling run
            if not self.stats.get("reported"):
                self.report()
            self.cent.clear()
            self.stats = {"sparse": 0, "dense": 0, "err": []}
        self.stats["last_sigma"] = cur
        ss = to.get("sample_sigmas")
        if ss is not None and not self.stats.get("reported") and not self.wrapped:
            nz = [float(v) for v in ss.flatten() if float(v) > 0]
            if nz and abs(cur - nz[-1]) < 1e-6:
                self.stats["reported"] = True
                self.report()

    def report(self):
        st = self.stats
        if st["sparse"] or st["dense"]:
            st["reported"] = True
            e = st["err"]
            es = f"; checked relative error mean {sum(e) / len(e):.4f}, max {max(e):.4f}" if e else ""
            msg = (f"{LOG} {st['sparse']} attention calls sparse, {st['dense']} dense (density {self.density}, "
                   f"C_q {self.Cq}, C_k {self.Ck}){es}")
            print(msg)
            if self.log_tag:
                from .runlog import emit
                n = st["sparse"] + st["dense"]
                m = {"calls_sparse": st["sparse"], "calls_dense": st["dense"], "density": self.density}
                if e:
                    m["check_rel_err"] = sum(e) / len(e)
                    m["check_rel_err_max"] = max(e)
                    m["checks"] = len(e)
                emit(self.log_tag, "ESTRASparseAttention", msg, metrics=m,
                     compute_fraction=(st["sparse"] * self.density + st["dense"]) / n,
                     settings={"density": self.density, "q_clusters": self.Cq, "k_clusters": self.Ck,
                               "delta_max": self.delta_max, "moments": self.moments,
                               "dense_first": self.dense_first, "dense_last": self.dense_last})

    def step_dense(self, to):
        ss, sig = to.get("sample_sigmas"), to.get("sigmas")
        if ss is None or sig is None or (self.dense_first <= 0 and self.dense_last <= 0):
            return False
        s = ss.flatten().float().cpu()
        i = int(torch.argmin((s[:-1] - float(sig.flatten()[0])).abs()))
        n = len(s) - 1
        f = i / max(1, n)
        return f < self.dense_first or f >= 1.0 - self.dense_last


def _kmeans(x, C, iters, init=None, gen=None):
    """x [N, d] float -> (centroids [C, d], assignment [N])."""
    N = x.shape[0]
    C = min(C, N)
    if init is not None and init.shape == (C, x.shape[1]):
        c = init.to(x.device, x.dtype)
    else:
        idx = torch.randperm(N, generator=gen)[:C].to(x.device)
        c = x[idx].clone()
    for _ in range(max(1, iters)):
        d = (c * c).sum(1).view(1, -1) - 2.0 * (x @ c.t())          # |x - c|^2 up to |x|^2
        a = d.argmin(1)
        s = torch.zeros_like(c).index_add_(0, a, x)
        n = torch.bincount(a, minlength=C).to(x.dtype)
        empty = n == 0
        c = torch.where(empty.view(-1, 1), c, s / n.clamp_min(1).view(-1, 1))
    d = (c * c).sum(1).view(1, -1) - 2.0 * (x @ c.t())
    return c, d.argmin(1)


def estra_core(q, k, v, st, key, scale=None, gen=None):
    """One head: q [Nq, d], k / v [Nk, d] -> (out [Nq, d] float32, log-sum-exp of each query's logits [Nq])."""
    Nq, d = q.shape
    Nk = k.shape[0]
    sc = scale if scale is not None else 1.0 / math.sqrt(d)
    qf, kf, vf = q.float(), k.float(), v.float()
    first = key not in st.cent
    cq0, ck0 = st.cent.get(key, (None, None))
    cq, aq = _kmeans(qf, st.Cq, st.it0 if first else st.it, cq0, gen)
    ck, ak = _kmeans(kf, st.Ck, st.it0 if first else st.it, ck0, gen)
    st.cent[key] = (cq.detach(), ck.detach())
    Cq, Ck = cq.shape[0], ck.shape[0]
    # key cluster statistics
    cnt = torch.bincount(ak, minlength=Ck).to(torch.float32)
    kbar = torch.zeros(Ck, d, device=k.device).index_add_(0, ak, kf) / cnt.clamp_min(1).view(-1, 1)
    vbar = torch.zeros(Ck, d, device=k.device).index_add_(0, ak, vf) / cnt.clamp_min(1).view(-1, 1)
    dev = ((kf - kbar[ak]) ** 2).sum(1)                                   # [Nk]
    Ssum = torch.zeros(Ck, device=k.device).index_add_(0, ak, dev)
    # selection per query group: centroid scores, exact top-rho
    budget = max(1, min(Nk, int(math.ceil(st.density * Nk))))
    sel = ((cq @ kf.t()) * sc).topk(budget, dim=1).indices               # [Cq, budget]
    sel_c = ak[sel]
    n_sel = torch.zeros(Cq, Ck, device=k.device).scatter_add_(1, sel_c, torch.ones_like(sel_c, dtype=torch.float32))
    d_sel = torch.zeros(Cq, Ck, device=k.device).scatter_add_(1, sel_c, dev[sel])
    r = (cnt.view(1, -1) - n_sel).clamp_min(0)                            # remaining keys per (group, cluster)
    m2 = (Ssum.view(1, -1) - d_sel).clamp_min(0) / r.clamp_min(1)         # their spread around the centre
    alpha = float((qf * qf).sum(1).mean()) * sc * sc / (2.0 * d)          # = mean |q|^2 / (2 d^2) at sc = 1/sqrt(d)
    if st.moments > 0:
        # Moment Splat: the representative carries the cluster's covariance (logit) and its key-value
        # cross-covariance (query-dependent value); the per-query quadratic term replaces VCM's alpha m2
        from .moment_attn import cluster_moments, rep_terms, rep_values
        mU, mlam, mres, mW = cluster_moments(kf, vf, ak, Ck, kbar, vbar, cnt, st.moments, gen=gen)
        bias = torch.where(r > 0, r.clamp_min(1).log(), torch.full_like(r, float("-inf")))
    else:
        bias = torch.where(r > 0, r.clamp_min(1).log() + (alpha * m2).clamp(max=st.delta_max),
                           torch.full_like(r, float("-inf")))
    out = torch.empty(Nq, d, device=q.device, dtype=torch.float32)
    lse = torch.empty(Nq, device=q.device, dtype=torch.float32)
    order = torch.argsort(aq)
    counts = torch.bincount(aq, minlength=Cq)
    starts = torch.cumsum(counts, 0) - counts
    G = max(1, st.group_chunk)
    for g0 in range(0, Cq, G):
        g1 = min(Cq, g0 + G)
        cs = counts[g0:g1]
        mq = int(cs.max()) if cs.numel() else 0
        if mq == 0:
            continue
        ar = torch.arange(mq, device=q.device).view(1, -1)
        valid = ar < cs.view(-1, 1)
        rows = (starts[g0:g1].view(-1, 1) + ar.clamp(max=mq - 1)).clamp(max=Nq - 1)
        qi = order[rows]                                                  # [ng, mq]
        Q = qf[qi]
        Ks, Vs = kf[sel[g0:g1]], vf[sel[g0:g1]]
        if st.moments > 0:
            rl, P = rep_terms(Q, kbar, mU, mlam, mres, mW, sc, st.delta_max)
            logits = torch.cat([torch.bmm(Q, Ks.transpose(1, 2)) * sc, rl + bias[g0:g1].unsqueeze(1)], -1)
            w = torch.softmax(logits, -1)
            o = torch.bmm(w[..., :budget], Vs) + rep_values(w[..., budget:], P, vbar, mW, sc)
        else:
            logits = torch.cat([torch.bmm(Q, Ks.transpose(1, 2)) * sc,
                                torch.matmul(Q, kbar.t()) * sc + bias[g0:g1].unsqueeze(1)], -1)
            w = torch.softmax(logits, -1)
            o = torch.bmm(w[..., :budget], Vs) + torch.matmul(w[..., budget:], vbar)
        out[qi[valid]] = o[valid]
        lse[qi[valid]] = torch.logsumexp(logits, -1)[valid]
    return out, lse


def estra_head(q, k, v, st, key, scale=None, gen=None):
    return estra_core(q, k, v, st, key, scale, gen)[0].to(q.dtype)


def _to_heads(t, heads, skip_reshape):
    if skip_reshape:
        return t
    b, L, hd = t.shape
    return t.view(b, L, heads, hd // heads).transpose(1, 2)


def _layout_rows(to, L):
    """(video rows, other rows) for an H3 packed sequence of length L, else None."""
    lay = to.get("minimax_h3_layout") if to else None
    if lay is None or getattr(lay, "seq_len", None) != L:
        return None
    va, vb, _ = next(s for s in lay.segments if s[2] == "video")
    vid = torch.arange(va, vb)
    other = torch.cat([torch.arange(0, va), torch.arange(vb, L)])
    return vid, other


def make_override(st, prev=None):
    gen = torch.Generator().manual_seed(1234)

    def call_prev(func, *args, **kwargs):
        return prev(func, *args, **kwargs) if prev is not None else func(*args, **kwargs)

    def override(func, *args, **kwargs):
        if len(args) < 4 or not torch.is_tensor(args[0]):
            return call_prev(func, *args, **kwargs)
        q, k, v, heads = args[0], args[1], args[2], args[3]
        mask = kwargs.get("mask", args[4] if len(args) > 4 else None)
        skip_reshape = kwargs.get("skip_reshape", False)
        skip_out = kwargs.get("skip_output_reshape", False)
        to = kwargs.get("transformer_options", {}) or {}
        st.reset_if_new_run(to)
        Lq = q.shape[2] if skip_reshape else q.shape[1]
        Lk = k.shape[2] if skip_reshape else k.shape[1]
        if mask is not None or Lk < st.min_tokens or Lq < 64 or kwargs.get("enable_gqa", False) \
                or st.step_dense(to):
            st.stats["dense"] += 1
            return call_prev(func, *args, **kwargs)
        qh, kh, vh = _to_heads(q, heads, skip_reshape), _to_heads(k, heads, skip_reshape), _to_heads(v, heads, skip_reshape)
        if kh.shape[1] != qh.shape[1]:
            st.stats["dense"] += 1
            return call_prev(func, *args, **kwargs)
        B, H, _, d = qh.shape
        rows = _layout_rows(to, Lq) if Lq == Lk else None
        out = torch.empty(B, H, Lq, d, device=q.device, dtype=q.dtype)
        st.calls += 1
        blk = to.get("block_index", -1)
        uu = tuple(to.get("uuids", ()))
        for b in range(B):
            for h in range(H):
                key = (blk, h, b, Lq, Lk, uu)
                if rows is None:
                    out[b, h] = estra_head(qh[b, h], kh[b, h], vh[b, h], st, key, kwargs.get("scale"), gen)
                else:
                    vid, other = rows
                    vid, other = vid.to(q.device), other.to(q.device)
                    # video queries: sparse over video keys, exact over the other rows (text, refs, audio);
                    # done as one softmax by giving the other rows to every group as extra exact keys
                    out[b, h, vid] = _with_exact_rows(qh[b, h, vid], kh[b, h], vh[b, h], vid, other, st, key,
                                                      kwargs.get("scale"), gen)
                    # the other rows' queries: dense
                    sc = kwargs.get("scale") or 1.0 / math.sqrt(d)
                    w = torch.softmax((qh[b, h, other].float() @ kh[b, h].float().t()) * sc, -1)
                    out[b, h, other] = (w @ vh[b, h].float()).to(q.dtype)
        st.stats["sparse"] += 1
        if st.check_every > 0 and st.stats["sparse"] % st.check_every == 0:
            ref = torch.softmax((qh.float() @ kh.float().transpose(-1, -2)) * (kwargs.get("scale") or 1.0 / math.sqrt(d)), -1) @ vh.float()
            st.stats["err"].append(float((out.float() - ref).norm() / ref.norm().clamp_min(1e-8)))
        if skip_out:
            return out
        return out.transpose(1, 2).reshape(B, Lq, H * d)

    return override


def _with_exact_rows(q, k, v, vid, other, st, key, scale, gen):
    """Video queries: ESTRA over the video keys, plus the `other` rows (text, references, audio) as exact keys
    for every query, merged into one softmax through the two log-sum-exps."""
    if other.numel() == 0:
        return estra_head(q, k[vid], v[vid], st, key, scale, gen)
    d = q.shape[-1]
    sc = scale if scale is not None else 1.0 / math.sqrt(d)
    o_s, lse_s = estra_core(q, k[vid], v[vid], st, key, sc, gen)
    lo = (q.float() @ k[other].float().t()) * sc
    lse_o = torch.logsumexp(lo, -1)
    o_o = torch.softmax(lo, -1) @ v[other].float()
    m = torch.maximum(lse_s, lse_o)
    ws, wo = torch.exp(lse_s - m), torch.exp(lse_o - m)
    return ((o_s * ws.unsqueeze(-1) + o_o * wo.unsqueeze(-1)) / (ws + wo).unsqueeze(-1)).to(q.dtype)


def patch_model(model, **opts):
    st = ESTRAState(**opts)
    m = model.clone()
    to = dict(m.model_options.get("transformer_options", {}))
    to["optimized_attention_override"] = make_override(st, to.get("optimized_attention_override"))
    m.model_options["transformer_options"] = to
    try:
        from .runlog import attach_flush
        attach_flush(m, "zld_estra", st.new_run, st.end_run)
        st.wrapped = True
    except Exception:
        pass
    return m, st
