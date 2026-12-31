# quasar.py
#
# QUASAR: Query-Adaptive Sparse Attention with Recovery (arXiv 2612.14231), in PyTorch.
#
# Per attention call, over the "domain" tokens (video tokens):
#   1. Queries are cut into blocks of block_q tokens, keys/values into blocks of block_kv tokens. Each block
#      is summarised: mean query q_r, mean key k_b, summed value V_b and its valid-token count n_b.
#   2. Block scores a_rb = q_r . k_b / sqrt(d) (Eq. 1); each query block keeps its top-K key blocks (Eq. 2)
#      and attends to their tokens exactly.
#   3. Recovery: every key block that was NOT kept still enters the same softmax through its summary,
#      once per query i, as logit q_i . k_b / sqrt(d) + log n_b with value V_b / n_b (Eq. 35, the per-query
#      variant, the paper's best). That is the same as attending to one extra "summary token" per
#      unselected block, so exact and recovered terms share one softmax with one max subtraction
#      (the paper's Eqs. 33-34 merge, done by SDPA here).
#   4. Rows outside the domain stay exact: on MiniMax H3 the text / reference / audio rows are read from the
#      packed layout (the paper keeps H3's 419-token prefix exact); they are extra exact keys for every video
#      query block, and their own queries run dense.
#
# Backends:
#   reference - gathers + batched SDPA, chunked over query blocks. Correct everywhere; it shows the method's
#               quality and lets you tune it. It is usually NOT faster than a fused dense kernel.
#   flex      - torch FlexAttention with a BlockMask built from the selection (the paper also lists
#               FlexAttention as an executor). This is the path that can be faster on a GPU. Needs
#               torch >= 2.5 and a working torch.compile; falls back to reference on any error.
#
# Diagnostics for tuning (probe_every > 0): on every n-th sparse call, a sample of video query rows is also
# computed densely and the node records, per call: relative L2 error of the sparse output, the true softmax
# mass that fell in the kept blocks, and how well the recovery estimate matched the true unkept mass
# (Jensen ratio, <= 1). A summary per sampling run is printed and appended to
# output/zld_runs/<log_tag>.jsonl so a batch runner can collect it.

import json
import math
import os
import time

import torch
import torch.nn.functional as F

LOG = "[ZLD][QUASAR]"
WRAPPER_KEY = "zld_quasar"


class QuasarState:
    def __init__(self, block_q=128, block_kv=128, keep_blocks=52, keep_fraction=0.0, recovery=True,
                 force_local=False, min_tokens=4096, dense_first=0.0, dense_last=0.0, dense_layers="",
                 backend="reference", chunk_mb=512, probe_every=0, probe_rows=256, log_tag="", fp32=False,
                 timing=False, blockfit=False, fit_probes=0, fit_ridge=0.0):
        self.bq = int(block_q)
        self.bk = int(block_kv)
        self.keep = int(keep_blocks)
        self.keep_frac = float(keep_fraction)
        self.recovery = bool(recovery)
        self.force_local = bool(force_local)
        self.min_tokens = int(min_tokens)
        self.dense_first = float(dense_first)
        self.dense_last = float(dense_last)
        self.dense_layers = _parse_layers(dense_layers)
        self.backend = backend
        self.chunk_bytes = int(chunk_mb) * (1 << 20)
        self.probe_every = int(probe_every)
        self.probe_rows = int(probe_rows)
        self.log_tag = str(log_tag or "").strip()
        self.fp32 = bool(fp32)
        self.timing = bool(timing)
        self.blockfit, self.fit_probes, self.fit_ridge = bool(blockfit), int(fit_probes), float(fit_ridge)
        self.flex_failed = None
        self.new_run()

    label = LOG
    node = "QUASARSparseAttention"

    # spade.py, tes_attn.py and astra_attn.py replace these
    def token_order(self, to, n, h3):
        return None

    def wants_dense_output(self, to, layer):
        """True when `observe` should see this full call (request-time calibration on the last full step)."""
        return False

    def observe(self, q, k, v, out, scale, extra_k, extra_v):
        pass

    def run(self, attend, q, k, v, scale, extra_k, extra_v, gen):
        info = self.fitted(select_blocks(q, k, self, scale), q, k, v, scale, extra_k, extra_v)
        out, used = attend(info)
        return out, used, info

    def fitted(self, info, q, k, v, scale, extra_k, extra_v):
        """BlockFit (blockfit.py): adjusts the block summaries to a few fully computed queries, when switched on."""
        if self.blockfit and self.recovery and info["nK"] > 1:
            from .blockfit import fit
            fit(self, info, q, k, v, scale, extra_k, extra_v)
        return info

    def layer_of(self, to):
        bi = to.get("block_index", None)
        if bi is not None:
            return int(bi)
        return self.fwd_calls          # models that don't publish block_index (LTX-2): order within the forward

    def new_run(self):
        self.fwd_calls = 0
        self.stats = {"sparse": 0, "dense": 0, "sparse_s": 0.0, "dense_s": 0.0, "probes": [], "steps": set(),
                      "density": [], "backend_used": {}}
        self.calls = 0

    # --- which calls run dense -------------------------------------------------------------------
    def step_frac(self, to):
        ss, sig = to.get("sample_sigmas"), to.get("sigmas")
        if ss is None or sig is None:
            return None, None
        s = ss.flatten().float().cpu()
        i = int(torch.argmin((s[:-1] - float(sig.flatten()[0])).abs()))
        n = max(1, len(s) - 1)
        return i, i / n

    def dense_call(self, to, layer):
        if layer in self.dense_layers:
            return True
        if self.dense_first <= 0 and self.dense_last <= 0:
            return False
        _, f = self.step_frac(to)
        if f is None:
            return False
        return f < self.dense_first - 1e-9 or f >= 1.0 - self.dense_last - 1e-9

    def keep_for(self, nK):
        if self.keep_frac > 0:
            return max(1, min(nK, int(math.ceil(self.keep_frac * nK))))
        return max(1, min(nK, self.keep))

    # --- reporting -------------------------------------------------------------------------------
    def summary(self):
        st = self.stats
        out = {"tag": self.log_tag, "time": time.strftime("%Y-%m-%d %H:%M:%S"),
               "settings": {"block_q": self.bq, "block_kv": self.bk, "keep_blocks": self.keep,
                            "keep_fraction": self.keep_frac, "recovery": self.recovery,
                            "force_local": self.force_local, "dense_first": self.dense_first,
                            "dense_last": self.dense_last, "dense_layers": sorted(self.dense_layers),
                            "backend": self.backend, "min_tokens": self.min_tokens},
               "calls_sparse": st["sparse"], "calls_dense": st["dense"],
               "backend_used": st["backend_used"], "steps_seen": len(st["steps"])}
        if st.get("fit"):
            before, after = (float(sum(float(p[i]) for p in st["fit"])) for i in (0, 1))
            out["blockfit_error_left"] = (after / before) ** 0.5 if before > 0 else 1.0
        if st["density"]:
            out["mean_kept_fraction"] = sum(st["density"]) / len(st["density"])
        if self.timing:
            out["attn_seconds_sparse"] = round(st["sparse_s"], 4)
            out["attn_seconds_dense"] = round(st["dense_s"], 4)
        pr = st["probes"]
        if pr:
            def mean(key, rows=pr):
                v = [p[key] for p in rows if p.get(key) is not None]
                return sum(v) / len(v) if v else None
            out["probe"] = {"n": len(pr), "rel_err": mean("rel_err"), "rel_err_no_recovery": mean("rel_err_norec"),
                            "kept_mass": mean("kept_mass"), "jensen_ratio": mean("jensen")}
            # by thirds of the run and by layer, where error usually concentrates
            buckets = {}
            for p in pr:
                if p.get("frac") is None:
                    continue
                b = "early" if p["frac"] < 1 / 3 else ("mid" if p["frac"] < 2 / 3 else "late")
                buckets.setdefault(b, []).append(p)
            out["probe_by_phase"] = {k: {"n": len(v), "rel_err": mean("rel_err", v), "kept_mass": mean("kept_mass", v)}
                                     for k, v in buckets.items()}
            layers = {}
            for p in pr:
                layers.setdefault(str(p.get("layer")), []).append(p)
            worst = sorted(((mean("rel_err", v) or 0.0, k) for k, v in layers.items()), reverse=True)[:5]
            out["probe_worst_layers"] = [{"layer": k, "rel_err": e} for e, k in worst]
        return out

    def report(self):
        st = self.stats
        if not (st["sparse"] or st["dense"]):
            return None
        s = self.summary()
        msg = f"{self.label} {st['sparse']} calls sparse, {st['dense']} dense"
        if "mean_kept_fraction" in s:
            msg += f", kept {100 * s['mean_kept_fraction']:.1f}% of key blocks"
        if "blockfit_error_left" in s:
            msg += f"; BlockFit left {100 * s['blockfit_error_left']:.0f}% of the error on its own test queries"
        if "probe" in s:
            p = s["probe"]
            msg += (f"; probe n={p['n']} rel_err {p['rel_err']:.4f}"
                    + (f" (no recovery {p['rel_err_no_recovery']:.4f})" if p["rel_err_no_recovery"] is not None else "")
                    + (f", kept mass {p['kept_mass']:.3f}" if p["kept_mass"] is not None else "")
                    + (f", jensen {p['jensen_ratio']:.3f}" if p["jensen_ratio"] is not None else ""))
        if self.timing:
            msg += f"; attention time sparse {st['sparse_s']:.2f}s, dense {st['dense_s']:.2f}s"
        print(msg)
        if self.log_tag:
            from .runlog import emit
            n = st["sparse"] + st["dense"]
            cf = None
            if n:
                kf = s.get("mean_kept_fraction", 1.0)
                cf = (st["sparse"] * kf + st["dense"]) / n
            m = {"calls_sparse": st["sparse"], "calls_dense": st["dense"]}
            if "blockfit_error_left" in s:
                m["blockfit_error_left"] = s["blockfit_error_left"]
            if "mean_kept_fraction" in s:
                m["kept_fraction"] = s["mean_kept_fraction"]
            if "probe" in s:
                for k in ("rel_err", "rel_err_no_recovery", "kept_mass", "jensen_ratio"):
                    m["probe_" + k] = s["probe"].get(k)
            emit(self.log_tag, self.node, msg, metrics=m, compute_fraction=cf,
                 **{k: v for k, v in s.items() if k != "tag"})
        return s


def _parse_layers(s):
    out = set()
    for part in str(s or "").replace(" ", "").split(","):
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.update(range(int(a), int(b) + 1))
        else:
            out.add(int(part))
    return out


# =================================================================================================
# core
# =================================================================================================

def _blockify(x, bs):
    """x [B,H,N,d] -> padded blocks [B,H,nb,bs,d], valid counts [nb], token-valid mask [nb*bs]."""
    B, H, N, d = x.shape
    nb = (N + bs - 1) // bs
    pad = nb * bs - N
    if pad:
        x = F.pad(x, (0, 0, 0, pad))
    valid = torch.arange(nb * bs, device=x.device) < N
    cnt = valid.view(nb, bs).sum(1)
    return x.view(B, H, nb, bs, d), cnt, valid


def select_blocks(q, k, st, scale):
    """Block summaries and the top-K selection. Returns a dict used by both backends."""
    B, H, N, d = q.shape
    qb, qcnt, _ = _blockify(q, st.bq)
    kb, kcnt, kvalid = _blockify(k, st.bk)
    nQ, nK = qb.shape[2], kb.shape[2]
    qbar = qb.float().sum(3) / qcnt.view(1, 1, -1, 1).float()
    kbar = kb.float().sum(3) / kcnt.view(1, 1, -1, 1).float()
    scores = torch.matmul(qbar, kbar.transpose(-1, -2)) * scale             # [B,H,nQ,nK]
    K = st.keep_for(nK)
    if st.force_local:
        # the key block that holds each query block's first token is always kept
        local = (torch.arange(nQ, device=q.device) * st.bq) // st.bk
        scores = scores.clone()
        scores.scatter_(3, local.view(1, 1, nQ, 1).expand(B, H, nQ, 1), float("inf"))
    # ties broken by ascending block id (topk on a stable sorted copy)
    idx = torch.topk(scores, K, dim=-1, sorted=True).indices                 # [B,H,nQ,K]
    sel = torch.zeros(B, H, nQ, nK, dtype=torch.bool, device=q.device)
    sel.scatter_(3, idx, True)
    return {"qb": qb, "kb": kb, "kcnt": kcnt, "kvalid": kvalid, "kbar": kbar, "idx": idx, "sel": sel,
            "nQ": nQ, "nK": nK, "K": K, "N": N}


def _value_summaries(v, st):
    vb, vcnt, _ = _blockify(v, st.bk)
    return vb, vb.float().sum(3) / vcnt.view(1, 1, -1, 1).float()            # [B,H,nK,bk,d], vbar [B,H,nK,d]


def quasar_reference(q, k, v, st, scale, extra_k=None, extra_v=None, sel_info=None):
    """q,k,v [B,H,N,d] (domain tokens), extra_k/v [B,H,E,d] exact keys for every query (or None).
    Returns out [B,H,N,d] in q's dtype (or float32 when st.fp32)."""
    B, H, N, d = q.shape
    info = sel_info or select_blocks(q, k, st, scale)
    qb, kb, idx, sel = info["qb"], info["kb"], info["idx"], info["sel"]
    nQ, nK, K = info["nQ"], info["nK"], info["K"]
    bq, bk = st.bq, st.bk
    vb, vbar = _value_summaries(v, st)
    tail = info.get("tail")                      # (keys, values, biases [B,H,nK]) in place of the plain means (spade.py)
    if tail is not None:
        vbar = tail[1]
    cdt = torch.float32 if st.fp32 else q.dtype
    kvalid_b = info["kvalid"].view(nK, bk)
    logn = info["kcnt"].float().clamp_min(1).log()                           # [nK]
    E = 0 if extra_k is None else extra_k.shape[2]
    knum = info.get("knum")                      # [B,H,nQ] kept blocks per row, when it varies (astra_attn.py)
    rec = st.recovery and (nK > K or knum is not None)
    Lk = K * bk + E + (nK if rec else 0)
    per_qblock = B * H * (Lk * d * 2 + bq * d + Lk) * (4 if cdt == torch.float32 else 2)
    cq = max(1, min(nQ, st.chunk_bytes // max(1, per_qblock)))
    out = torch.empty(B, H, nQ, bq, d, device=q.device, dtype=cdt)
    kbar_c = (tail[0] if tail is not None else info["kbar"]).to(cdt)
    vbar_c = vbar.to(cdt)
    neg = torch.finfo(cdt).min if cdt != torch.float32 else float("-inf")
    for r0 in range(0, nQ, cq):
        r1 = min(nQ, r0 + cq)
        c = r1 - r0
        ix = idx[:, :, r0:r1]                                                # [B,H,c,K]
        g = ix.reshape(B, H, c * K, 1, 1).expand(B, H, c * K, bk, d)
        ks = torch.gather(kb, 2, g).view(B, H, c, K * bk, d).to(cdt)
        vs = torch.gather(vb, 2, g).view(B, H, c, K * bk, d).to(cdt)
        tok_ok = kvalid_b[ix]                                                # [B,H,c,K,bk]
        if knum is not None:                                                 # rows that keep fewer than K blocks
            tok_ok = tok_ok & (torch.arange(K, device=q.device) < knum[:, :, r0:r1, None])[..., None]
        bias = torch.zeros(B, H, c, K * bk, device=q.device, dtype=cdt)
        bias.masked_fill_(~tok_ok.view(B, H, c, K * bk), neg)
        keys, vals, biases = [ks], [vs], [bias]
        if E:
            keys.append(extra_k.to(cdt).unsqueeze(2).expand(B, H, c, E, d))
            vals.append(extra_v.to(cdt).unsqueeze(2).expand(B, H, c, E, d))
            biases.append(torch.zeros(B, H, c, E, device=q.device, dtype=cdt))
        if rec:
            keys.append(kbar_c.unsqueeze(2).expand(B, H, c, nK, d))
            vals.append(vbar_c.unsqueeze(2).expand(B, H, c, nK, d))
            sb = (logn.view(1, 1, 1, nK) if tail is None else tail[2].unsqueeze(2)).to(cdt).expand(B, H, c, nK).clone()
            sb.masked_fill_(sel[:, :, r0:r1], neg)
            biases.append(sb)
        Kc = torch.cat(keys, 3) if len(keys) > 1 else keys[0]
        Vc = torch.cat(vals, 3) if len(vals) > 1 else vals[0]
        Bc = (torch.cat(biases, 3) if len(biases) > 1 else biases[0]).unsqueeze(3)   # [B,H,c,1,Lk]
        Qc = qb[:, :, r0:r1].to(cdt)                                         # [B,H,c,bq,d]
        out[:, :, r0:r1] = F.scaled_dot_product_attention(Qc, Kc, Vc, attn_mask=Bc, scale=scale)
    return out.view(B, H, nQ * bq, d)[:, :, :N]


# ------------------------------------------------------------------------------------------------
# FlexAttention backend
# ------------------------------------------------------------------------------------------------

_FLEX = {}


def _flex_fn():
    if "fn" not in _FLEX:
        from torch.nn.attention.flex_attention import flex_attention
        try:
            _FLEX["fn"] = torch.compile(flex_attention, dynamic=False)
        except Exception:
            _FLEX["fn"] = flex_attention
    return _FLEX["fn"]


def quasar_flex(q, k, v, st, scale, extra_k=None, extra_v=None, sel_info=None):
    """Same maths as quasar_reference, executed by FlexAttention over one concatenated key sequence:
    [domain keys (nK blocks) | extra exact keys (nE blocks) | block summaries (nS blocks)], with a BlockMask
    that lists, per query block, its K selected blocks + all extra blocks + all summary blocks."""
    from torch.nn.attention.flex_attention import BlockMask
    B, H, N, d = q.shape
    info = sel_info or select_blocks(q, k, st, scale)
    idx, sel = info["idx"], info["sel"]
    nQ, nK, K = info["nQ"], info["nK"], info["K"]
    bq, bk = st.bq, st.bk
    if bq != bk:
        raise RuntimeError("flex backend needs block_q == block_kv")
    dev = q.device
    dt = torch.float32 if st.fp32 else q.dtype
    vb, vbar = _value_summaries(v, st)
    tail = info.get("tail")
    if tail is not None:
        vbar = tail[1]
    kd = info["kb"].reshape(B, H, nK * bk, d)
    vd = vb.reshape(B, H, nK * bk, d)
    E = 0 if extra_k is None else extra_k.shape[2]
    nE = (E + bk - 1) // bk
    knum = info.get("knum")
    rec = st.recovery and (nK > K or knum is not None)
    nS = (nK + bk - 1) // bk if rec else 0
    parts_k, parts_v = [kd], [vd]
    if nE:
        parts_k.append(F.pad(extra_k, (0, 0, 0, nE * bk - E)))
        parts_v.append(F.pad(extra_v, (0, 0, 0, nE * bk - E)))
    if nS:
        parts_k.append(F.pad((tail[0] if tail is not None else info["kbar"]).to(k.dtype), (0, 0, 0, nS * bk - nK)))
        parts_v.append(F.pad(vbar.to(v.dtype), (0, 0, 0, nS * bk - nK)))
    Ka = torch.cat(parts_k, 2).to(dt).contiguous()
    Va = torch.cat(parts_v, 2).to(dt).contiguous()
    Qa = info["qb"].reshape(B, H, nQ * bq, d).to(dt).contiguous()
    base_e, base_s = nK * bk, nK * bk + nE * bk
    # block list per query block
    extra_ids = torch.arange(nK, nK + nE + nS, device=dev, dtype=torch.int32)
    nKV = nK + nE + nS
    kv_idx = torch.zeros(B, H, nQ, nKV, device=dev, dtype=torch.int32)   # BlockMask wants the full width
    kv_idx[..., :K] = idx.to(torch.int32)
    kv_idx[..., K:K + nE + nS] = extra_ids.view(1, 1, 1, -1)
    kv_num = torch.full((B, H, nQ), K + nE + nS, device=dev, dtype=torch.int32)
    if knum is not None:                                                  # every row lists its own blocks first, then the shared ones
        used = torch.cat([sel, sel.new_ones(B, H, nQ, nE + nS)], -1)
        kv_idx = (~used).to(torch.uint8).argsort(dim=-1, stable=True).to(torch.int32)
        kv_num = (knum + nE + nS).to(torch.int32)
    kvalid = info["kvalid"]
    logn = torch.zeros(B, H, nS * bk, device=dev, dtype=torch.float32)
    if nS:
        logn[..., :nK] = info["kcnt"].float().clamp_min(1).log() if tail is None else tail[2]
    selc = sel.contiguous()

    def mask_mod(b, h, qi, ki):
        in_dom = ki < base_e
        in_ext = (ki >= base_e) & (ki < base_s)
        si = (ki - base_s).clamp(min=0, max=max(0, nS * bk - 1))
        dom_ok = kvalid[ki.clamp(max=nK * bk - 1)]
        ext_ok = (ki - base_e) < E
        s_ok = (si < nK) & ~selc[b, h, qi // bq, si.clamp(max=nK - 1)]
        return torch.where(in_dom, dom_ok, torch.where(in_ext, ext_ok, s_ok))

    def score_mod(score, b, h, qi, ki):
        si = (ki - base_s).clamp(min=0, max=max(0, nS * bk - 1))
        return torch.where(ki >= base_s, score + logn[b, h, si].to(score.dtype), score)

    bm = BlockMask.from_kv_blocks(kv_num, kv_idx, BLOCK_SIZE=(bq, bk), mask_mod=mask_mod,
                                  seq_lengths=(nQ * bq, Ka.shape[2]))
    out = _flex_fn()(Qa, Ka, Va, score_mod=score_mod if nS else None, block_mask=bm, scale=scale)
    return out[:, :, :N]


# =================================================================================================
# probe (diagnostics)
# =================================================================================================

def probe(q, k, v, out, st, scale, info, extra_k=None, extra_v=None, gen=None):
    """Dense check on a sample of domain query rows (batch 0, all heads)."""
    N = q.shape[2]
    m = min(st.probe_rows, N)
    rows = torch.randperm(N, generator=gen)[:m].to(q.device)
    qr = q[0][:, rows].float()                                               # [H,m,d]
    kk = k[0].float()
    vv = v[0].float()
    lg = torch.matmul(qr, kk.transpose(-1, -2)) * scale                      # [H,m,N]
    if extra_k is not None:
        lge = torch.matmul(qr, extra_k[0].float().transpose(-1, -2)) * scale
        lg_all = torch.cat([lg, lge], -1)
        v_all = torch.cat([vv, extra_v[0].float()], 1)
    else:
        lg_all, v_all = lg, vv
    p = torch.softmax(lg_all, -1)
    ref = torch.matmul(p, v_all)                                             # [H,m,d]
    got = out[0][:, rows].float()
    rel = float((got - ref).norm() / ref.norm().clamp_min(1e-8))
    # kept mass and Jensen ratio of the recovery estimate
    bk, nK = st.bk, info["nK"]
    blk = rows // st.bq
    sel_rows = info["sel"][0][:, blk]                                        # [H,m,nK]
    tok_blk = torch.arange(N, device=q.device) // bk
    kept_tok = torch.gather(sel_rows, 2, tok_blk.view(1, 1, N).expand(sel_rows.shape[0], m, N))
    pdom = p[..., :N]
    kept_mass = float((pdom * kept_tok).sum(-1).mean())
    mx = lg_all.max(-1, keepdim=True).values
    e = torch.exp(lg - mx)
    true_un = (e * (~kept_tok)).sum(-1)                                     # [H,m]
    tail = info.get("tail")
    kbar = (info["kbar"] if tail is None else tail[0])[0].float()            # [H,nK,d]
    lift = info["kcnt"].float().log().view(1, 1, -1) if tail is None else tail[2][0].unsqueeze(1)
    mu = torch.matmul(qr, kbar.transpose(-1, -2)) * scale                    # [H,m,nK]
    est = (torch.exp(mu + lift - mx) * (~sel_rows)).sum(-1)
    ok = true_un > 1e-12
    jensen = float((est[ok] / true_un[ok]).mean()) if ok.any() else None
    # error without recovery, same rows: renormalise over kept + extra only
    keep_mask = torch.cat([kept_tok, torch.ones(*kept_tok.shape[:2], lg_all.shape[-1] - N, dtype=torch.bool,
                                                device=q.device)], -1)
    pn = torch.softmax(lg_all.masked_fill(~keep_mask, float("-inf")), -1)
    norec = torch.matmul(pn, v_all)
    rel_norec = float((norec - ref).norm() / ref.norm().clamp_min(1e-8))
    return {"rel_err": rel, "rel_err_norec": rel_norec, "kept_mass": kept_mass, "jensen": jensen}


# =================================================================================================
# override
# =================================================================================================

def _to_heads(t, heads, skip_reshape):
    if skip_reshape:
        return t
    b, L, hd = t.shape
    return t.view(b, L, heads, hd // heads).transpose(1, 2)


def _h3_rows(to, L):
    lay = to.get("minimax_h3_layout") if to else None
    if lay is None or getattr(lay, "seq_len", None) != L:
        return None
    seg = next((s for s in lay.segments if s[2] == "video"), None)
    if seg is None:
        return None
    return int(seg[0]), int(seg[1])


def _sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def make_override(st, prev=None):
    gen = torch.Generator().manual_seed(4321)

    def call_prev(func, *args, **kwargs):
        return prev(func, *args, **kwargs) if prev is not None else func(*args, **kwargs)

    def dense(func, args, kwargs):
        st.stats["dense"] += 1
        if not st.timing:
            return call_prev(func, *args, **kwargs)
        dev = args[0].device if torch.is_tensor(args[0]) else torch.device("cpu")
        _sync(dev)
        t0 = time.perf_counter()
        r = call_prev(func, *args, **kwargs)
        _sync(dev)
        st.stats["dense_s"] += time.perf_counter() - t0
        return r

    def override(func, *args, **kwargs):
        heads = args[3] if len(args) > 3 else kwargs.get("heads")
        if len(args) < 3 or heads is None or not torch.is_tensor(args[0]):
            return call_prev(func, *args, **kwargs)
        q, k, v = args[0], args[1], args[2]
        mask = kwargs.get("mask", args[4] if len(args) > 4 else None)
        skip_reshape = kwargs.get("skip_reshape", False)
        skip_out = kwargs.get("skip_output_reshape", False)
        to = kwargs.get("transformer_options", {}) or {}
        Lq = q.shape[2] if skip_reshape else q.shape[1]
        Lk = k.shape[2] if skip_reshape else k.shape[1]
        if Lq != Lk or mask is not None or kwargs.get("enable_gqa", False):
            return call_prev(func, *args, **kwargs)          # cross-attention etc.: not ours, not counted
        h3 = _h3_rows(to, Lq)
        dom = h3 if h3 is not None else (0, Lq)
        if dom[1] - dom[0] < st.min_tokens:
            return call_prev(func, *args, **kwargs)
        step, frac = st.step_frac(to)
        if step is not None:
            st.stats["steps"].add(step)
        layer = st.layer_of(to)
        st.fwd_calls += 1
        if st.dense_call(to, layer):
            if not st.wants_dense_output(to, layer):
                return dense(func, args, kwargs)
            qh, kh, vh = (_to_heads(t, heads, skip_reshape) for t in (q, k, v))
            if kh.shape[1] != qh.shape[1]:
                return dense(func, args, kwargs)
            qh, kh, vh = qh.clone(), kh.clone(), vh.clone()      # a backend may consume its inputs
            r = dense(func, args, kwargs)
            a, b = dom
            ref = _to_heads(r, heads, skip_out)[:, :, a:b]
            ek = torch.cat([kh[:, :, :a], kh[:, :, b:]], 2) if h3 is not None and (a > 0 or b < Lq) else None
            ev = torch.cat([vh[:, :, :a], vh[:, :, b:]], 2) if ek is not None else None
            order = st.token_order(to, b - a, h3)
            pick = (lambda t: t) if order is None else (lambda t: t[:, :, order.to(t.device)])
            st.observe(pick(qh[:, :, a:b]), pick(kh[:, :, a:b]), pick(vh[:, :, a:b]), pick(ref),
                       kwargs.get("scale") or 1.0 / math.sqrt(qh.shape[-1]), ek, ev)
            return r
        qh, kh, vh = (_to_heads(t, heads, skip_reshape) for t in (q, k, v))
        if kh.shape[1] != qh.shape[1]:
            return dense(func, args, kwargs)
        B, H, L, d = qh.shape
        scale = kwargs.get("scale") or 1.0 / math.sqrt(d)
        if st.timing:
            _sync(q.device)
        t0 = time.perf_counter()
        a, b = dom
        qd, kd, vd = qh[:, :, a:b], kh[:, :, a:b], vh[:, :, a:b]
        if h3 is not None and (a > 0 or b < L):
            other = torch.cat([torch.arange(0, a, device=q.device), torch.arange(b, L, device=q.device)])
            ek, ev = kh[:, :, other], vh[:, :, other]
        else:
            other, ek, ev = None, None, None
        def attend(info):
            if st.backend in ("flex", "auto") and st.flex_failed is None and (q.device.type == "cuda" or st.backend == "flex"):
                try:
                    return quasar_flex(qd, kd, vd, st, scale, ek, ev, info), "flex"
                except Exception as e:
                    st.flex_failed = repr(e)
                    print(f"{st.label} flex backend failed, using reference from now on: {e}")
            return quasar_reference(qd, kd, vd, st, scale, ek, ev, info), "reference"

        order = st.token_order(to, b - a, h3)
        if order is not None:
            order = order.to(q.device)
            qd, kd, vd = qd[:, :, order], kd[:, :, order], vd[:, :, order]
        od, used, info = st.run(attend, qd, kd, vd, scale, ek, ev, gen)
        st.stats["density"].append(info["K"] / info["nK"])
        st.stats["backend_used"][used] = st.stats["backend_used"].get(used, 0) + 1
        done = od
        if order is not None:
            done = torch.empty_like(od)
            done[:, :, order] = od
        if other is None:
            out = done.to(q.dtype)
        else:
            out = torch.empty(B, H, L, d, device=q.device, dtype=q.dtype)
            out[:, :, a:b] = done.to(q.dtype)
            # rows outside the domain (text / references / audio) attend densely to everything
            out[:, :, other] = F.scaled_dot_product_attention(qh[:, :, other], kh, vh, scale=scale).to(q.dtype)
        st.stats["sparse"] += 1
        st.calls += 1
        if st.timing:
            _sync(q.device)
        st.stats["sparse_s"] += time.perf_counter() - t0
        if st.probe_every > 0 and st.stats["sparse"] % st.probe_every == 0:
            try:
                pr = (st.check_call(qd, kd, vd, od, scale, ek, ev, gen) if hasattr(st, "check_call")
                      else st.check(qd, kd, vd, od, scale, ek, ev, gen) if hasattr(st, "check") and callable(st.check)
                      else probe(qd, kd, vd, od, st, scale, info, ek, ev, gen))
                pr["frac"], pr["layer"], pr["step"] = frac, layer, step
                st.stats["probes"].append(pr)
            except Exception as e:
                print(f"{LOG} probe failed: {e}")
        if skip_out:
            return out
        return out.transpose(1, 2).reshape(B, L, H * d)

    return override


def make_forward_wrapper(st):
    def fwd(executor, *args, **kwargs):
        st.fwd_calls = 0
        x = args[0] if args else None
        x = x[0] if isinstance(x, (list, tuple)) and x else x          # audio-video models pass [video, audio]
        st.shape = tuple(x.shape) if torch.is_tensor(x) else None
        return executor(*args, **kwargs)
    return fwd


def make_outer_wrapper(st):
    def outer(executor, *args, **kwargs):
        st.new_run()
        try:
            return executor(*args, **kwargs)
        finally:
            st.report()
    return outer


def patch_model(model, state=None, **opts):
    import comfy.patcher_extension
    st = state if state is not None else QuasarState(**opts)
    m = model.clone()
    to = dict(m.model_options.get("transformer_options", {}))
    to["optimized_attention_override"] = make_override(st, to.get("optimized_attention_override"))
    m.model_options["transformer_options"] = to
    m.remove_wrappers_with_key(comfy.patcher_extension.WrappersMP.OUTER_SAMPLE, WRAPPER_KEY)
    m.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.OUTER_SAMPLE, WRAPPER_KEY, make_outer_wrapper(st))
    m.remove_wrappers_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, WRAPPER_KEY)
    m.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, WRAPPER_KEY, make_forward_wrapper(st))
    try:  # ACE-Step / YuE call attention without transformer_options; harmless elsewhere
        from .attn_bridge import install_attention_bridge
        install_attention_bridge(m)
    except Exception:
        pass
    return m, st
