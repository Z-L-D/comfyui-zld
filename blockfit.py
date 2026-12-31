# blockfit.py
#
# BlockFit: better stand-ins for the skipped blocks of a block-sparse attention call (arXiv 2612.46412; no code released,
# written from the paper). Works on any of the pack's nodes that give every skipped key block one summary token.
#
#   probes     a few queries, spread over the query blocks, are also computed against every key. Y = their full output,
#              E = the exact part of their sparse output, W = the softmax weight they give each summary, U = the summary values
#   fit        summary values U + dU and one factor s for all summary weights of the head are fitted together, so that
#              (E + s W (U + dU)) / (1 + (s - 1) W1) comes close to Y. With s = 1 + u or 1 / (1 + u), 0 <= u <= 1, and a small
#              penalty this has a closed form (their theorem 1): one Cholesky factorisation per head, size probes x probes.
#              Of the two directions the one with the smaller error on the probes is used.
#   safety     a head is changed only when its error on the probes went down.
#
# The routing and the summary keys stay as they are, so it can't fix a badly chosen block, and an update can hurt queries
# that no probe resembles (the paper's own caveat). The paper says that the two penalties scale with the mean squared row norm
# of W and with the squared residuals, but not by how much; `ridge` is that factor for both. Our own choice for the gap, ridge 0:
# four sizes are tried, each probe is predicted from the others (closed form as well), and a weaker one
# is taken only where that error clearly drops. A head where no size beats the plain summaries stays unchanged. With ridge above 0 only the paper's test on the probes
# themselves applies. The probe positions follow the paper's description (even over the blocks, rotating offset), the exact pattern is ours.
# Left out: the INT8 write-back, which belongs to their CUDA kernel, and the history correction for uneven schedules
# (+0.2 dB, slightly worse LPIPS in their ablation), which changes the sampler and not the attention.

import torch

RIDGES = (100.0, 10.0, 1.0, 0.1)


def probe_rows(n, bq, r):
    """r query positions: evenly spread blocks, offset inside the block rotating from one to the next."""
    nb = (n + bq - 1) // bq
    i = torch.arange(r)
    block = ((i + 0.5) * nb / r).long().clamp(max=nb - 1)
    return (block * bq + (i * max(1, round(0.382 * bq))) % bq).clamp(max=n - 1)


def probe_terms(q, k, v, info, bq, bk, rows, scale, ek=None, ev=None, tail=None):
    """(Y, E, W, U, keys, biases) for the probe rows, everything float32."""
    B, H, N, d = q.shape
    nK = info["nK"]
    qp = q[:, :, rows].float()
    kf, vf = k.float(), v.float()
    full = torch.matmul(qp, kf.transpose(-1, -2)) * scale                                     # [B,H,r,N]
    extra = None if ek is None else torch.matmul(qp, ek.float().transpose(-1, -2)) * scale
    p = torch.softmax(full if extra is None else torch.cat([full, extra], -1), -1)
    Y = torch.matmul(p[..., :N], vf)
    if extra is not None:
        Y = Y + torch.matmul(p[..., N:], ev.float())
    block = torch.arange(N, device=q.device) // bk
    cnt = info["kcnt"].float()
    if tail is None:
        U = v.new_zeros(B, H, nK, d, dtype=torch.float32).index_add_(2, block, vf) / cnt.view(-1, 1)
        keys, bias = info["kbar"].float(), cnt.log().expand(B, H, nK)
    else:
        keys, U, bias = tail
    kept = info["sel"][:, :, rows // bq]                                                       # [B,H,r,nK]
    parts = [full.masked_fill(~kept[..., block], float("-inf")),
             (torch.matmul(qp, keys.transpose(-1, -2)) * scale + bias.unsqueeze(2)).masked_fill(kept, float("-inf"))]
    if extra is not None:
        parts.append(extra)
    w = torch.softmax(torch.cat(parts, -1), -1)
    E = torch.matmul(w[..., :N], vf)
    if extra is not None:
        E = E + torch.matmul(w[..., N + nK:], ev.float())
    return Y, E, w[..., N:N + nK], U.float(), keys, bias


def fitted_output(E, W, U, s):
    """The probes' sparse output with summary weights times s [B,H]."""
    s = s[..., None, None]
    return (E + s * torch.matmul(W, U)) / (1 + (s - 1) * W.sum(-1, keepdim=True))


def solve(Y, E, W, U, ridge=0.0):
    """Joint fit of the summary values and their common weight. Returns (dU, s [B,H], squared errors before and after [B,H]).
    ridge 0: the penalty (RIDGES) and the direction are chosen per head by leave-one-out error, see the header."""
    ip = lambda a, b: (a * b).sum((-1, -2))
    r = W.shape[-2]
    eye = torch.eye(r, device=W.device, dtype=W.dtype)
    WU, m = torch.matmul(W, U), W.sum(-1, keepdim=True)
    R = Y - E - WU
    before = ip(R, R)
    row, gram = W.square().sum(-1).mean(-1), torch.matmul(W, W.transpose(-1, -2))
    Dp = WU - m * Y
    best = None
    for rho in (RIDGES if ridge <= 0 else (ridge,)):
        lam = (rho * row).clamp_min(1e-12)[..., None, None]
        gam = (rho * before).clamp_min(1e-20)
        inv = torch.cholesky_inverse(torch.linalg.cholesky_ex(gram + lam * eye)[0])
        Ri, Dpi = torch.matmul(inv, R), torch.matmul(inv, Dp)
        left = (lam * torch.diagonal(inv, dim1=-2, dim2=-1)[..., None]).clamp_min(1e-6)       # 1 - leverage of each probe
        for up in (True, False):
            D, Di = (Dp, Dpi) if up else (-R - Dp, -Ri - Dpi)
            u = (ip(D, Ri) / (ip(D, Di) + gam / lam[..., 0, 0])).clamp(0, 1)
            uu = u[..., None, None]
            F = Ri - uu * Di
            dU = torch.matmul(W.transpose(-1, -2), F) / (1 + uu if up else 1)
            s = 1 + u if up else 1 / (1 + u)
            err = (Y - fitted_output(E, W, U + dU, s)).square().sum((-1, -2))
            each = (lam * F / left / (1 + uu * (m if up else 1 - m))).square().sum(-1)            # [B,H,r], left-one-out
            new = (dU, s, err, each)
            if best is None:
                best = new
            else:
                gain = best[3] - each
                # a weaker penalty has to be better by more than the uncertainty of that comparison
                take = err < best[2] if ridge > 0 else gain.mean(-1) > gain.std(-1) / r ** 0.5
                best = tuple(torch.where(take.view(*take.shape, *[1] * (a.dim() - 2)), a, b) for a, b in zip(new, best))
    dU, s, after, rate = best
    rate = after if ridge > 0 else rate.sum(-1)
    ok = torch.isfinite(rate) & (rate < before) & (after < before) & torch.isfinite(dU).flatten(2).all(-1)
    return torch.where(ok[..., None, None], dU, torch.zeros_like(dU)), torch.where(ok, s, torch.ones_like(s)), before, torch.where(ok, after, before)


@torch.no_grad()
def fit(st, info, q, k, v, scale, ek=None, ev=None):
    """Replaces info["tail"] by fitted summaries. st.fit_probes: how many probes, 0 = as many as exact blocks per query."""
    r = st.fit_probes or max(16, int(round(float(info["K"] if info.get("knum") is None else info["knum"].float().mean()))))
    r = min(r, q.shape[2])
    rows = probe_rows(q.shape[2], st.bq, r).to(q.device)
    with torch.autocast(q.device.type, enabled=False):
        Y, E, W, U, keys, bias = probe_terms(q, k, v, info, st.bq, st.bk, rows, scale, ek, ev, info.get("tail"))
        dU, s, before, after = solve(Y, E, W, U, st.fit_ridge)
    info["tail"] = (keys, U + dU, bias + s.log()[..., None])
    st.stats.setdefault("fit", []).append((before.sum(), after.sum()))
    return info
