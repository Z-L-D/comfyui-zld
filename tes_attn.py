# tes_attn.py
#
# TES-Attn: sparse attention over spatial cells, with two stand-in tokens per cell (arXiv 2612.39026; no code released).
#
#   grouping    tokens are put in the order of a Hilbert curve through (time, height, width); runs of 128 of them are the
#               query groups, small boxes of the grid are the key cells
#   selection   per group and head: (1) every query scores every cell by q.mean_key + log count, normalised over cells; a
#               cell's mass is shared among its tokens and the best 3B tokens become candidates; (2) the candidates are
#               scored one by one with exp(q.k - log normaliser of stage 1), summed over the group, and the best B stay
#   stand-ins   the rest of each cell enters the same softmax as two tokens k_mean +- dk, v_mean +- dv, each counting for half
#               the remaining tokens. dk, dv pool the key and value deviations with the same weights, the key projections on
#               the cell's direction of greatest key spread (three power iterations), so a query that prefers one side of a
#               cell also gets that side's values
#   reuse       the chosen tokens are kept for several steps; weights and stand-ins come from the current step every time
#
# Paper settings kept as defaults: 20% of the video tokens, 3B candidates, first layer dense, cells of 2x4x8 on Wan with the
# first latent frame on its own, 1x8x8 on MiniMax H3, whose text and sound tokens stay exact. Its refreshes (calls 10 and 26
# of 50) become "every 40% of the sparse steps" here.
# Not from the paper: LTX uses Wan's cells; three power iterations on every step (the paper warm-starts later steps
# with one: 4.248% against 4.243% error in its table S1); selections are held as packed bits in system memory up to
# `index_gb`, and picked again every step beyond that; `head_budget`, which spreads the tokens over the heads the way
# Astra-Attn does (astra_attn.py); and the logit offsets of the stand-ins are folded into two extra key channels on CUDA, so the
# fused attention kernels can run without a mask.

import math

import torch
import torch.nn.functional as F

from .astra_attn import SAMPLED, HeadBudget, head_errors, out_projection
from .quasar import QuasarState, patch_model
from .spade import SpadeState

DENSITY_STEPS = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0)


def hilbert_index(xyz):
    """Position along a 3D Hilbert curve (Skilling's transform). xyz [N,3] non-negative ints -> [N]."""
    x = [xyz[:, i].long().clone() for i in range(3)]
    bits = max(1, int(xyz.max()).bit_length())
    m = 1 << (bits - 1)
    q = m
    while q > 1:
        p = q - 1
        for i in range(3):
            hit = (x[i] & q) != 0
            t = (x[0] ^ x[i]) & p
            x0 = torch.where(hit, x[0] ^ p, x[0] ^ t)
            if i:
                x[i] = torch.where(hit, x[i], x[i] ^ t)
            x[0] = x0
        q >>= 1
    for i in range(1, 3):
        x[i] ^= x[i - 1]
    t = torch.zeros_like(x[0])
    q = m
    while q > 1:
        t = torch.where((x[2] & q) != 0, t ^ (q - 1), t)
        q >>= 1
    x = [a ^ t for a in x]
    out = torch.zeros_like(x[0])
    for b in range(bits - 1, -1, -1):
        for a in x:
            out = (out << 1) | ((a >> b) & 1)
    return out


def tessellate(grid, cell, first_alone):
    """Hilbert order of a (T,H,W) grid and the cell of every token in that order: (order [N], cells [N])."""
    t, h, w = (g.flatten() for g in torch.meshgrid(*[torch.arange(g) for g in grid], indexing="ij"))
    order = hilbert_index(torch.stack([t, h, w], 1)).argsort()
    tc = torch.where(t == 0, 0, 1 + (t - 1) // cell[0]) if first_alone else t // cell[0]
    c = (tc * (grid[1] // cell[1] + 1) + h // cell[1]) * (grid[2] // cell[2] + 1) + w // cell[2]
    return order, torch.unique(c, return_inverse=True)[1][order]


class Cells:
    """Means and stand-ins of the key cells. k, v [B,H,N,d], cell [N]."""

    def __init__(self, k, v, cell, pairs=True, iters=3):
        self.n = torch.bincount(cell).float()
        self.cell, self.C = cell, len(self.n)
        k, v = k.float(), v.float()
        self.k, self.v = self.mean(k), self.mean(v)
        self.pairs = pairs
        if not pairs:
            return
        dk = k - self.k[:, :, cell]
        u = torch.randn(k.shape[-1], generator=torch.Generator().manual_seed(0)).to(k)
        u = (u / u.norm()).expand(*self.k.shape)
        for _ in range(iters):
            u = F.normalize(self.mean(dk * (dk * u[:, :, cell]).sum(-1, keepdim=True)), dim=-1, eps=1e-20)
        p = (dk * u[:, :, cell]).sum(-1, keepdim=True)
        sd = self.mean(p.square()).sqrt()
        w = torch.where(sd > 1e-6, 1 / sd.clamp_min(1e-6), 0)[:, :, cell] * p
        self.dk = self.mean(dk * w)
        self.dv = self.mean((v - self.v[:, :, cell]) * w)

    def mean(self, x):
        out = x.new_zeros(*x.shape[:2], self.C, x.shape[-1]).index_add_(2, self.cell, x)
        return out / self.n[:, None]

    def tokens(self):
        """(keys, values, tokens per cell)."""
        if not self.pairs:
            return self.k, self.v, 1
        return torch.cat([self.k + self.dk, self.k - self.dk], 2), torch.cat([self.v + self.dv, self.v - self.dv], 2), 2


def pack_bits(mask):
    """bool [...,N] -> uint8 [...,ceil(N/8)]"""
    mask = F.pad(mask, (0, -mask.shape[-1] % 8)).view(*mask.shape[:-1], -1, 8)
    return (mask.to(torch.uint8) << torch.arange(8, device=mask.device, dtype=torch.uint8)).sum(-1, dtype=torch.uint8)


def unpack_indices(bits, k):
    """The k set positions of every row, ascending."""
    on = (bits[..., None] >> torch.arange(8, device=bits.device, dtype=torch.uint8)) & 1
    return on.flatten(-2).nonzero()[:, -1].view(*bits.shape[:-1], k)


def joint_softmax(q, k, v, bias, scale, fold):
    """Attention with one logit offset per key. q [...,Q,d], k, v [...,K,d], bias [...,K]."""
    if not fold:
        return F.scaled_dot_product_attention(q, k, v, attn_mask=bias.unsqueeze(-2).to(q.dtype), scale=scale)
    # offset = scale * 1 * (hi + lo): two extra channels hold it exactly enough in half precision; padded to 8
    b = (bias / scale).float()
    hi = b.to(k.dtype)
    lo = (b - hi.float()).to(k.dtype)
    q = torch.cat([q, q.new_ones(*q.shape[:-1], 2), q.new_zeros(*q.shape[:-1], 6)], -1)
    k = torch.cat([k, hi[..., None], lo[..., None], k.new_zeros(*k.shape[:-1], 6)], -1)
    return F.scaled_dot_product_attention(q, k, F.pad(v, (0, 8)), scale=scale)[..., :-8]


class TesState(HeadBudget, QuasarState):
    label = "[ZLD][TES]"
    node = "TESSparseAttention"

    def __init__(self, density=0.2, candidates=3.0, stand_ins="pairs", group=128, cell="auto", refresh_every=0,
                 head_budget=False, index_gb=8.0, fold="auto", model=None, **kw):
        super().__init__(block_q=group, block_kv=group, keep_fraction=density, recovery=True, **kw)
        self.candidates, self.pairs = float(candidates), stand_ins == "pairs"
        self.cell = None if str(cell).strip().lower() in ("", "auto") else tuple(max(1, int(c)) for c in str(cell).lower().split("x"))
        if self.cell is not None and len(self.cell) != 3:
            raise ValueError("cell: write three numbers as frames x height x width, e.g. 2x4x8, or auto")
        self.refresh_every, self.head_budget = int(refresh_every), bool(head_budget)
        self.index_bytes, self.fold, self.model = float(index_gb) * (1 << 30), fold, model
        self._orders, self.shape = {}, None

    def new_run(self):
        super().new_run()
        self.reset_budget()
        self._picked, self._held, self._cells = {}, 0, None
        self.stats.update(selections=0, reused=0, not_held=0)

    def summary(self):
        s = super().summary()
        s["settings"].update(density=self.keep_frac, stand_ins="pairs" if self.pairs else "means", candidates=self.candidates,
                             head_budget=self.head_budget)
        s.update({k: self.stats[k] for k in ("selections", "reused", "not_held")}, index_mb=round(self._held / (1 << 20), 1))
        if self.predicted:
            s["predicted_kept"], s["predicted_error"] = self.predicted["kept"], self.predicted["error"]
        return s

    def wants_dense_output(self, to, layer):
        return self.head_budget and super().wants_dense_output(to, layer)

    def token_order(self, to, n, h3):
        self._to, self._layer = to, self.layer_of(to) if to.get("block_index") is not None else max(0, self.fwd_calls - 1)
        grid = SpadeState._grid(self, to, n, h3)
        key = (grid, n, h3 is not None)
        if key not in self._orders:
            if grid is None:                                 # unknown layout: runs of 64 tokens
                self._orders[key] = (None, torch.arange(n) // 64)
            else:
                cell = self.cell or ((1, 8, 8) if h3 is not None or grid[0] == 1 else (2, 4, 8))
                self._orders[key] = tessellate(grid, cell, h3 is None and grid[0] > 1)
        order, self._cells = self._orders[key]
        return order

    def run(self, attend, q, k, v, scale, extra_k, extra_v, gen):
        N, H = q.shape[2], q.shape[1]
        cell = self._cells.to(q.device)
        got = self.head_choice(self._layer, self.keep_frac) if self.head_budget else None
        share = [self.keep_frac] * H if got is None or len(got) != H else [min(1.0, DENSITY_STEPS[j] * self.keep_frac) for j in got]
        out = torch.empty_like(q)
        for d in sorted(set(share)):
            hs = [h for h in range(H) if share[h] == d]
            part = (lambda t: t) if len(hs) == H else (lambda t: None if t is None else t[:, hs])
            o = self.solve(part(q), part(k), part(v), cell, d, scale, part(extra_k), part(extra_v), hs[0])
            if len(hs) == H:
                out = o
            else:
                out[:, hs] = o.to(out.dtype)
        kept = sum(share) / H
        # `probe` reads the selection block by block, which doesn't exist here; see TesState.check
        return out, "fused" if self._folds(q) else "masked", {"K": kept, "nK": 1, "tes": (cell, share)}

    def _folds(self, q):
        return q.device.type == "cuda" if self.fold == "auto" else bool(self.fold)

    def refresh(self):
        """Is this a step on which tokens are picked again? (step index, yes/no)"""
        step, _ = self.step_frac(self._to)
        if step is None:
            return None, True
        n = len(self._to["sample_sigmas"]) - 1
        first = sum(i / n < self.dense_first - 1e-9 for i in range(n))
        every = self.refresh_every or max(1, math.ceil(0.4 * (n - first)))
        return step, (step - first) % every == 0

    def solve(self, q, k, v, cell, density, scale, ek, ev, head0=0, groups=None):
        """Attention of all query groups, or of the listed ones (q then holds only those)."""
        B, H, Nq, d = q.shape
        N, bq = k.shape[2], self.bq
        keep = max(1, min(N, round(density * N)))
        cells = Cells(k, v, cell, self.pairs)
        G = -(-Nq // bq)
        key, held, redo = None, None, True
        if groups is None:
            step, redo = self.refresh()
            branch = tuple(self._to.get("cond_or_uncond", ()) or ())
            key = (self._layer, branch, head0, density, N, B)
            held = self._picked.get(key)
            if held is None or held[0] is None or (step is not None and redo and held[1] != step):
                held = None
        size = B * H * G * (-(-N // 8))
        store = None
        if key is not None and held is None and step is not None:
            old = self._picked.pop(key, None)
            self._held -= size if old is not None else 0
            if self._held + size <= self.index_bytes:
                store = torch.empty(B, H, G, -(-N // 8), dtype=torch.uint8)
            else:
                self.stats["not_held"] += 1
        if groups is None:
            self.stats["reused" if held is not None else "selections"] += 1
        sk, sv, copies = cells.tokens()
        dt = torch.float32 if self.fp32 else q.dtype
        kc, vc, sk, sv = k.to(dt), v.to(dt), sk.to(dt), sv.to(dt)
        E = 0 if ek is None else ek.shape[2]
        per = B * H * (keep + E + sk.shape[2] + bq) * d * 2 * (4 if dt == torch.float32 else 2)
        if held is None:
            per = max(per, B * H * (int(self.candidates * keep) * (d + bq) + N + cells.C * bq) * 4)
        step_g = max(1, min(G, self.chunk_bytes // max(1, per)))
        out = torch.empty(B, H, Nq, d, dtype=dt, device=q.device)
        if E:
            ekc, evc = ek.to(dt), ev.to(dt)
        for g0 in range(0, G, step_g):
            g1 = min(G, g0 + step_g)
            c = g1 - g0
            part = q[:, :, g0 * bq:g1 * bq]
            real = part.shape[2]
            qg = F.pad(part, (0, 0, 0, c * bq - real)).view(B, H, c, bq, d)
            if held is None:
                live = (torch.arange(c * bq, device=q.device) < real).view(c, bq)
                idx = self.select(qg.float(), live, k, cells, keep, scale, ek)
                if store is not None:
                    store[:, :, g0:g1] = pack_bits(torch.zeros(B, H, c, N, dtype=torch.bool, device=q.device).scatter_(3, idx, True)).to("cpu")
            else:
                idx = unpack_indices(held[0][:, :, g0:g1].to(q.device), keep)
            left = cells.n - torch.zeros(B, H, c, cells.C, device=q.device).scatter_add_(3, cell[idx], torch.ones_like(idx, dtype=torch.float32))
            bias = torch.where(left > 0, (left.clamp_min(1) / copies).log(), -1e4 if dt != torch.float16 else -40.0)
            flat = idx.view(B, H, c * keep, 1).expand(-1, -1, -1, d)
            ks = [kc.gather(2, flat).view(B, H, c, keep, d), sk.unsqueeze(2).expand(B, H, c, -1, d)]
            vs = [vc.gather(2, flat).view(B, H, c, keep, d), sv.unsqueeze(2).expand(B, H, c, -1, d)]
            bs = [bias.new_zeros(B, H, c, keep), bias.repeat(1, 1, 1, copies)]
            if E:
                ks.append(ekc.unsqueeze(2).expand(B, H, c, E, d))
                vs.append(evc.unsqueeze(2).expand(B, H, c, E, d))
                bs.append(bias.new_zeros(B, H, c, E))
            o = joint_softmax(qg.to(dt), torch.cat(ks, 3), torch.cat(vs, 3), torch.cat(bs, 3), scale, self._folds(q))
            out[:, :, g0 * bq:g0 * bq + real] = o.reshape(B, H, c * bq, d)[:, :, :real]
        if store is not None:
            self._picked[key] = (store, step)
            self._held += size
        return out

    def select(self, qg, live, k, cells, keep, scale, ek):
        """Tokens each query group reads exactly: [B,H,c,keep]. qg [B,H,c,bq,d], live [c,bq] marks real queries."""
        B, H, c, bq, d = qg.shape
        N = k.shape[2]
        s = scale * torch.einsum("bhgqd,bhcd->bhgqc", qg, cells.k) + cells.n.log()
        norm = torch.logsumexp(s, -1)
        if ek is not None:
            norm = torch.logaddexp(norm, torch.logsumexp(scale * torch.einsum("bhgqd,bhed->bhgqe", qg, ek.float()), -1))
        mass = ((s - norm[..., None]).exp() * live[..., None]).sum(3)                    # [B,H,c,C]
        if self.candidates <= 1:                                                         # no refinement
            return (mass / cells.n)[..., cells.cell].topk(keep, dim=-1).indices
        pool = min(N, int(self.candidates * keep))
        cand = (mass / cells.n)[..., cells.cell].topk(pool, dim=-1).indices              # [B,H,c,pool]
        kk = k.gather(2, cand.view(B, H, c * pool, 1).expand(-1, -1, -1, d)).view(B, H, c, pool, d).float()
        m = ((scale * torch.einsum("bhgqd,bhgpd->bhgqp", qg, kk) - norm[..., None]).exp() * live[..., None]).sum(3)
        return cand.gather(3, m.topk(keep, dim=-1).indices)

    def measure(self, q, k, v, out, scale, extra_k, extra_v):
        cell, N, bq = self._cells.to(q.device), q.shape[2], self.bq
        whole = max(1, N // bq)
        n = min(SAMPLED, whole)
        rows = ((torch.arange(n, device=q.device) + 0.5) * whole / n).long()
        tok = (rows[:, None] * bq + torch.arange(bq, device=q.device)).flatten()
        tok = tok[tok < N]
        ref, w = out[:, :, tok], out_projection(getattr(getattr(self.model, "model", None), "diffusion_model", None), self._layer, q.shape[1] * q.shape[3])
        cost, err = [], []
        for f in DENSITY_STEPS:
            d = min(1.0, f * self.keep_frac)
            got = self.solve(q[:, :, tok], k, v, cell, d, scale, extra_k, extra_v, groups=rows)
            cost.append(torch.full((q.shape[1],), d))
            err.append(head_errors(got - ref, ref, w).cpu())
        return torch.stack(cost), torch.stack(err)

    def check(self, q, k, v, out, scale, extra_k, extra_v, gen):
        """Error on random tokens against the full answer, for probe_every."""
        rows = torch.randperm(q.shape[2], generator=gen)[:self.probe_rows].to(q.device)
        kk, vv = (k, v) if extra_k is None else (torch.cat([k, extra_k], 2), torch.cat([v, extra_v], 2))
        ref = F.scaled_dot_product_attention(q[:, :, rows].float(), kk.float(), vv.float(), scale=scale)
        return {"rel_err": float((out[:, :, rows].float() - ref).norm() / ref.norm().clamp_min(1e-8)),
                "rel_err_norec": None, "kept_mass": None, "jensen": None}


def patch_tes(model, **opts):
    return patch_model(model, state=TesState(model=model, **opts))
