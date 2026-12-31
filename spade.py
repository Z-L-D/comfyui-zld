# spade.py
#
# SPADE: sparse attention whose skipped blocks are summarised around the call's own queries (arXiv 2612.33740; no code
# released). It runs on the block-sparse machinery of quasar.py; what differs from QUASAR:
#
#   selection   every row of every head gets the same number k = ceil((1 - sparsity) n) of exact key blocks: the block of the
#               row and its two neighbours always, the rest by mean query . mean key
#   tail        each skipped block enters the softmax once, through a summary taken at an anchor r, the head's mean query:
#               w_j ~ exp(s r.k_j) inside the block,  k* = sum w k,  v* = sum w v,  c = log mass(r) - s r.k*
#               and stands in with logit s q.k* + c. That is the tangent of the block's log-mass at r: exact there, never
#               too large anywhere. QUASAR's and Sol-Attn's plain means are the same thing with r = 0.
#   check       optional: 64 random queries are computed exactly; if the share of queries that are off by more than 0.4
#               could be above 0.2 (Clopper-Pearson bound at 99%), k is doubled, up to three times, then the call runs dense
#
# Paper settings kept as defaults: blocks of 64, the first 4 of 20 steps and the first layer dense. Prompt, reference and
# sound rows of MiniMax H3 stay exact, as in quasar.py.
# Not from the paper: `tiles`, which puts tokens in the order of 4 x 4 x 4 space-time tiles before cutting blocks, so
# that a block is a compact piece of the video and not a run along a row. (Tiled block attention for H3 is also what
# FL-H3-Wave does; nothing is copied from it.)
# The paper's CUDA kernel is not public. `flex` is the fast path here; `reference` shows the quality, not the speed.

import math

import torch

from .quasar import QuasarState, _blockify, patch_model, select_blocks


def failure_bound(failed, n, delta):
    """Clopper-Pearson upper bound for the failure share."""
    if failed >= n:
        return 1.0
    lo, hi = failed / n, 1.0
    for _ in range(60):
        p = (lo + hi) / 2
        cdf = sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(failed + 1))
        lo, hi = (p, hi) if cdf > delta else (lo, p)
    return hi


def anchored(kb, vb, kvalid, r, scale):
    """kb, vb [B,H,nK,bk,d], anchor r [B,H,d] -> k*, v* [B,H,nK,d], c [B,H,nK]."""
    kf, B, H = kb.float(), kb.shape[0], kb.shape[1]
    lg = scale * torch.einsum("bhnkd,bhd->bhnk", kf, r)
    lg = lg.masked_fill(~kvalid, float("-inf"))
    w = torch.softmax(lg, -1)
    ks = torch.einsum("bhnk,bhnkd->bhnd", w, kf)
    vs = torch.einsum("bhnk,bhnkd->bhnd", w, vb.float())
    c = torch.logsumexp(lg, -1) - scale * torch.einsum("bhnd,bhd->bhn", ks, r)
    return ks, vs, c


class SpadeState(QuasarState):
    label = "[ZLD][SPADE]"
    node = "SPADESparseAttention"

    def __init__(self, sparsity=0.9, block=64, anchor=1.0, tiles=False, check=False, tolerance=0.4, max_failing=0.2, **kw):
        super().__init__(block_q=block, block_kv=block, keep_fraction=max(1e-6, 1.0 - float(sparsity)), recovery=True, **kw)
        self.anchor, self.tiles, self.check = float(anchor), bool(tiles), bool(check)
        self.tolerance, self.max_failing = float(tolerance), float(max_failing)
        self._order = {}
        self.shape = None

    def new_run(self):
        super().new_run()
        self.stats.update(escalated=0, gave_up=0, checked=0)

    def summary(self):
        s = super().summary()
        s["settings"].update(sparsity=1 - self.keep_frac, anchor=self.anchor, tiles=self.tiles, check=self.check)
        if self.check:
            s["checked"], s["escalated"], s["fell_back_to_dense"] = (self.stats[k] for k in ("checked", "escalated", "gave_up"))
        return s

    def report(self):
        s = super().report()
        if s and self.check:
            print(f"{self.label} checked {self.stats['checked']} calls: {self.stats['escalated']} needed more blocks, {self.stats['gave_up']} ran dense")
        return s

    def keep_for(self, nK):
        k = getattr(self, "_k", None)
        return max(1, min(nK, k if k is not None else max(3, math.ceil(self.keep_frac * nK - 1e-9))))

    def token_order(self, to, n, h3):
        if not self.tiles:
            return None
        grid = self._grid(to, n, h3)
        if grid is None:
            return None
        if grid not in self._order:
            t, h, w = torch.meshgrid(*[torch.arange(g) for g in grid], indexing="ij")
            key = torch.zeros_like(t)
            for x, g in ((t // 4, grid[0] // 4 + 1), (h // 4, grid[1] // 4 + 1), (w // 4, grid[2] // 4 + 1), (t % 4, 4), (h % 4, 4), (w % 4, 4)):
                key = key * g + x
            self._order[grid] = key.flatten().argsort()
        return self._order[grid]

    def _grid(self, to, n, h3):
        if h3 is not None:
            p = to["minimax_h3_layout"].position_ids[h3[0]:h3[1]]
            g = tuple(int(p[:, i].unique().numel()) for i in range(3))
            return g if g[0] * g[1] * g[2] == n else None
        s = self.shape
        if s is None or len(s) not in (4, 5):
            return None
        T, H, W = (s[2] if len(s) == 5 else 1), s[-2], s[-1]
        for p in (1, 2, 4):
            g = (T, -(-H // p), -(-W // p))
            if g[0] * g[1] * g[2] == n:
                return g
        return None

    def run(self, attend, q, k, v, scale, extra_k, extra_v, gen):
        B, H, N, d = q.shape
        nK = (N + self.bk - 1) // self.bk
        self._k = None
        base = self.keep_for(nK)
        r = q.float().mean(2) * self.anchor
        tail = None
        try:
            for e in range(4):
                self._k = min(nK, base * 2 ** e)
                info = self.select(q, k, scale)
                if tail is None:
                    vb, _, _ = _blockify(v, self.bk)
                    tail = anchored(info["kb"], vb, info["kvalid"].view(info["nK"], self.bk), r, scale)
                info["tail"] = tail
                self.fitted(info, q, k, v, scale, extra_k, extra_v)
                out, used = attend(info)
                if not self.check or info["K"] >= nK:
                    return out, used, info
                if e == 0:
                    self.stats["checked"] += 1
                if self.certified(q, k, v, out, scale, extra_k, extra_v, gen):
                    self.stats["escalated"] += e > 0
                    return out, used, info
            self.stats["gave_up"] += 1
            self._k = nK
            info = self.select(q, k, scale)
            kk, vv = (k, v) if extra_k is None else (torch.cat([k, extra_k], 2), torch.cat([v, extra_v], 2))
            return torch.nn.functional.scaled_dot_product_attention(q, kk, vv, scale=scale), "dense", info
        finally:
            self._k = None

    def select(self, q, k, scale):
        """quasar's selection with the row's own block and its neighbours always in."""
        info = select_blocks(q, k, self, scale)
        nQ, nK, K = info["nQ"], info["nK"], info["K"]
        at = torch.arange(nQ, device=q.device)
        near = (at[:, None] - torch.arange(nK, device=q.device)[None]).abs() <= 1
        score = torch.matmul(_mean(info["qb"], q.shape[2]), info["kbar"].transpose(-1, -2)) * scale
        idx = score.masked_fill(near, float("inf")).topk(K, dim=-1).indices
        info["idx"] = idx.sort(-1).values
        info["sel"] = torch.zeros_like(info["sel"]).scatter_(3, idx, True)
        return info

    def certified(self, q, k, v, out, scale, extra_k, extra_v, gen, probes=64, delta=0.01):
        B, H, N, d = q.shape
        pick = torch.randint(0, B * H * N, (probes,), generator=gen).to(q.device)
        b, h, i = pick // (H * N), pick // N % H, pick % N
        kk, vv = (k, v) if extra_k is None else (torch.cat([k, extra_k], 2), torch.cat([v, extra_v], 2))
        bad = 0
        for a in range(0, probes, 8):
            s = slice(a, a + 8)
            x = q[b[s], h[s], i[s]].float()
            p = torch.softmax(torch.einsum("pd,pnd->pn", x, kk[b[s], h[s]].float()) * scale, -1)
            true = torch.einsum("pn,pnd->pd", p, vv[b[s], h[s]].float())
            err = (out[b[s], h[s], i[s]].float() - true).norm(dim=1) / true.norm(dim=1).clamp_min(1e-12)
            bad += int((err > self.tolerance).sum())
        return failure_bound(bad, probes, delta) <= self.max_failing


def _mean(blocks, n):
    """Mean of padded blocks [B,H,nb,bs,d] holding n real tokens."""
    nb, bs = blocks.shape[2:4]
    cnt = torch.full((nb,), float(bs), device=blocks.device)
    cnt[-1] = n - (nb - 1) * bs
    return blocks.float().sum(3) / cnt.view(1, 1, -1, 1)


def patch_spade(model, **opts):
    return patch_model(model, state=SpadeState(**opts))
