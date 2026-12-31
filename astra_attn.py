# astra_attn.py
#
# Astra-Attn: sparse attention that measures, on the request being generated, how many exact blocks each head needs
# (arXiv 2612.40216; official code yuang-chen/Astra-Attn, Apache-2.0, read for the details below; this is a
# separate implementation on the block-sparse machinery of quasar.py). It keeps QUASAR's split into exact blocks and
# block averages inside one softmax. What it changes:
#
#   allocation  on the last full step, every head tries a grid of cutoffs. For each one it notes the cost (share of block
#               pairs above the cutoff) and the error against the full output on 32 sampled query blocks, measured after the
#               head's slice of the layer's output projection. A greedy pass over the lower convex hulls of those curves
#               spends one shared budget where it removes the most error. A cutoff is mean + beta * deviation of the row's
#               block scores (the deviation from the diagonal covariance of the block means); each head keeps its beta.
#   routing     the cutoff fixes how many blocks a row gets; which ones is decided by
#                   s_ij + log n_j + 2 log(0.001 + scale^2 sum_c qbar_ic^2 Var_c(K_j)),
#               attention mass raised where a block's keys spread along the query, since that is where an average is wrong.
#
# Differences from the paper: the budget is given directly as `sparsity` (theirs comes from a reference cutoff);
# the unconditional pass picks its own blocks (theirs reuses the conditional pass's on Wan); prompt, reference and sound rows
# of MiniMax H3 stay exact, as in quasar.py, and don't count toward the budget. The paper's kernel needs one GPU family
# and Triton; `flex` is the fast path here.
#
# `allocate` and `out_projection` are shared with tes_attn.py.

import heapq
import math

import torch

from .quasar import QuasarState, _blockify, _value_summaries, patch_model, quasar_flex, quasar_reference
from .spade import SpadeState, _mean

LAMBDA, EPS, SAMPLED = 2.0, 1e-3, 32


def _hull(cost, err):
    """Indices on the lower convex hull of (cost, error), cheapest first."""
    front = []
    for j in sorted(range(len(cost)), key=lambda j: (cost[j], err[j])):
        if front and err[j] >= err[front[-1]]:
            continue
        while len(front) >= 2:
            a, b = front[-2], front[-1]
            if (cost[b] - cost[a]) * (err[j] - err[a]) <= (err[b] - err[a]) * (cost[j] - cost[a]):
                front.pop()
            else:
                break
        front.append(j)
    return front


def allocate(cost, err, budget):
    """cost, err {key: [n options]} -> {key: option}. Every key starts at its cheapest useful option; the upgrade that
    removes the most error per unit of cost is bought while the mean cost stays within `budget`."""
    hulls = {k: _hull(cost[k], err[k]) for k in cost}
    level = dict.fromkeys(hulls, 0)
    total, cap = sum(cost[k][h[0]] for k, h in hulls.items()), budget * len(hulls)
    heap = []

    def offer(k):
        h, n = hulls[k], level[k]
        if n + 1 < len(h):
            dc, de = cost[k][h[n + 1]] - cost[k][h[n]], err[k][h[n]] - err[k][h[n + 1]]
            heapq.heappush(heap, (-de / max(dc, 1e-12), k, dc))
    for k in hulls:
        offer(k)
    while heap:
        _, k, dc = heapq.heappop(heap)
        if total + dc <= cap + 1e-9:
            total += dc
            level[k] += 1
            offer(k)
    return {k: h[level[k]] for k, h in hulls.items()}


def out_projection(dm, layer, width):
    """Weight [C, width] of the linear layer behind this block's video self-attention, or None (then errors are compared
    before the projection)."""
    for name in ("blocks", "layers", "transformer_blocks"):
        blocks = getattr(dm, name, None)
        if blocks is None or not 0 <= layer < len(blocks):
            continue
        for path in ("self_attn.o", "self_attn.out_proj", "attn.out_proj", "attn1.to_out.0", "attn.to_out.0"):
            m = blocks[layer]
            for p in path.split("."):
                m = m[int(p)] if p.isdigit() and hasattr(m, "__getitem__") else getattr(m, p, None)
                if m is None:
                    break
            w = getattr(m, "weight", None)
            if torch.is_tensor(w) and w.dim() == 2 and w.shape[1] == width and w.is_floating_point():
                return w
    return None


def head_errors(diff, ref, w):
    """Share of the layer's output energy each head's error has: diff, ref [B,H,R,d] -> [H]."""
    diff, ref = diff.float(), ref.float()
    B, H, R, d = diff.shape
    if w is None:
        return (diff.square().sum((2, 3)) / ref.square().sum((1, 2, 3)).clamp_min(1e-30)[:, None]).mean(0)
    wh = w.detach().to(diff.device, torch.float32).reshape(w.shape[0], H, d)
    gram = torch.einsum("chd,che->hde", wh, wh)
    e = torch.einsum("bhrd,hde,bhre->bh", diff, gram, diff)
    full = torch.einsum("bhrd,chd->brc", ref, wh).square().sum((1, 2))
    return (e / full.clamp_min(1e-30)[:, None]).mean(0)


class HeadBudget:
    """Mixin for a QuasarState: calibrate on the last full step of every run, then hand each head its option.
    `options` lists the choices; `measure(q, k, v, out, scale, ek, ev)` returns ([options, H] cost, error)."""

    def reset_budget(self):
        self._curves, self._choice, self.predicted = {}, None, None

    def last_dense_step(self, to):
        ss = to.get("sample_sigmas")
        if ss is None or self.dense_first <= 0:
            return None
        n = max(1, len(ss) - 1)
        last = max((i for i in range(n) if i / n < self.dense_first - 1e-9), default=None)
        return last if last is not None and last + 1 < n else None

    def wants_dense_output(self, to, layer):
        if layer in self.dense_layers or self._choice is not None:
            return False
        step, _ = self.step_frac(to)
        self._layer = layer
        return step is not None and step == self.last_dense_step(to)

    def observe(self, q, k, v, out, scale, extra_k, extra_v):
        c, e = self.measure(q, k, v, out, scale, extra_k, extra_v)
        self._curves.setdefault(self._layer, []).append((c.double().cpu(), e.double().cpu()))

    def head_choice(self, layer, budget):
        if self._choice is None and self._curves:
            cost, err = {}, {}
            for l, passes in self._curves.items():
                c = torch.stack([p[0] for p in passes]).mean(0)
                e = torch.stack([p[1] for p in passes]).mean(0)
                for h in range(c.shape[1]):
                    cost[l, h], err[l, h] = c[:, h].tolist(), e[:, h].tolist()
            self._choice = allocate(cost, err, budget)
            n = len(cost)
            self.predicted = {"kept": sum(cost[k][j] for k, j in self._choice.items()) / n,
                              "error": sum(err[k][j] for k, j in self._choice.items()) / n}
            print(f"{self.label} measured {n} heads: {100 * self.predicted['kept']:.1f}% of the pairs exact on average, "
                  f"from {100 * min(cost[k][j] for k, j in self._choice.items()):.1f}% to {100 * max(cost[k][j] for k, j in self._choice.items()):.1f}% per head")
        if not self._choice:
            return None
        got = [self._choice.get((layer, h)) for h in range(1 + max((h for l, h in self._choice if l == layer), default=-1))]
        return got if got and None not in got else None


class AstraState(HeadBudget, SpadeState):
    label = "[ZLD][ASTRA]"
    node = "AstraSparseAttention"

    def __init__(self, sparsity=0.85, block=64, tiles=True, routing=True, max_beta=4.0, model=None, **kw):
        self.betas = [0.5 * i for i in range(int(2 * max_beta) + 1)]
        self.routing, self.model = bool(routing), model
        super().__init__(sparsity=sparsity, block=block, tiles=tiles, **kw)

    def new_run(self):
        super().new_run()
        self.reset_budget()

    def layer_of(self, to):
        self._layer = super().layer_of(to)
        return self._layer

    def summary(self):
        s = super().summary()
        s["settings"].update(routing=self.routing)
        if self.predicted:
            s["measured_heads"], s["predicted_kept"], s["predicted_error"] = len(self._choice), self.predicted["kept"], self.predicted["error"]
        return s

    def scores(self, q, k, scale):
        """Everything selection needs: block scores, cutoff parts, routing score, blocks that are always in."""
        N = q.shape[2]
        qb, _, _ = _blockify(q, self.bq)
        kb, kcnt, kvalid = _blockify(k, self.bk)
        nQ, nK = qb.shape[2], kb.shape[2]
        qbar, kbar = _mean(qb, N), _mean(kb, N)
        s = torch.matmul(qbar, kbar.transpose(-1, -2)) * scale
        mean = s.mean(-1)
        dev = (torch.matmul(qbar.square(), kbar.var(2, unbiased=False).unsqueeze(-1)).squeeze(-1) * scale ** 2 + 1e-6).sqrt()
        at = torch.arange(nQ, device=q.device)
        near = (at[:, None] - at[None, :nK]).abs() <= 1
        rank = s
        if self.routing:
            d = (kb.float() - kbar.unsqueeze(3)) * kvalid.view(nK, self.bk, 1)
            var = d.square().sum(3) / kcnt.view(-1, 1).float()
            spread = torch.matmul(qbar.square(), var.transpose(-1, -2)) * scale ** 2
            rank = s + kcnt.float().log() + LAMBDA * torch.log(EPS + spread)
        return {"qb": qb, "kb": kb, "kcnt": kcnt, "kvalid": kvalid, "kbar": kbar, "nQ": nQ, "nK": nK, "N": N,
                "s": s, "mean": mean, "dev": dev, "near": near, "rank": rank.masked_fill(near, float("inf"))}

    def pick(self, info, count):
        """The `count` [B,H,nQ] best-ranked blocks of every row."""
        K = int(count.max())
        idx = info["rank"].topk(K, dim=-1).indices
        on = torch.arange(K, device=idx.device) < count[..., None]
        sel = torch.zeros_like(info["rank"], dtype=torch.bool).scatter_(3, idx, on)
        return {**info, "idx": idx, "sel": sel, "K": K, "knum": count}

    def counts(self, info, beta):
        """Blocks above the cutoff (neighbours included), beta [H] -> [B,H,nQ]."""
        cut = info["mean"] + beta.view(1, -1, 1) * info["dev"]
        return ((info["s"] > cut[..., None]) | info["near"]).sum(-1)

    def measure(self, q, k, v, out, scale, extra_k, extra_v):
        info = self.scores(q, k, scale)
        whole = q.shape[2] // self.bq                    # sample full blocks only
        n = min(SAMPLED, whole)
        rows = ((torch.arange(n, device=q.device) + 0.5) * whole / n).long()
        tok = (rows[:, None] * self.bq + torch.arange(self.bq, device=q.device)).flatten()
        ref, dm = out[:, :, tok], getattr(getattr(self.model, "model", None), "diffusion_model", None)
        w = out_projection(dm, self._layer, q.shape[1] * q.shape[3])
        cost, err = [], []
        for beta in self.betas:
            cnt = self.counts(info, torch.full((q.shape[1],), beta, device=q.device))
            cost.append(cnt.float().mean((0, 2)) / info["nK"])
            part = {**info, "rank": info["rank"][:, :, rows], "qb": info["qb"][:, :, rows], "nQ": n}
            got = attend_heads(q[:, :, tok], k, v, self, scale, extra_k, extra_v, self.pick(part, cnt[:, :, rows]))
            err.append(head_errors(got - ref, ref, w))
        return torch.stack(cost), torch.stack(err)

    def run(self, attend, q, k, v, scale, extra_k, extra_v, gen):
        info = self.scores(q, k, scale)
        got = self.head_choice(self._layer, self.keep_frac)
        if got is None:                                  # no full step to measure on: the same count for every row
            count = torch.full(info["mean"].shape, self.keep_for(info["nK"]), device=q.device)
        else:
            count = self.counts(info, torch.tensor([self.betas[j] for j in got], device=q.device))
        info = self.fitted(self.pick(info, count), q, k, v, scale, extra_k, extra_v)
        if self.backend != "reference" and self.flex_failed is None and (q.device.type == "cuda" or self.backend == "flex"):
            try:
                out, used = quasar_flex(q, k, v, self, scale, extra_k, extra_v, info), "flex"
            except Exception as e:
                self.flex_failed = repr(e)
                print(f"{self.label} flex backend failed, using reference from now on: {e}")
        if self.backend == "reference" or self.flex_failed is not None or (q.device.type != "cuda" and self.backend != "flex"):
            out, used = attend_heads(q, k, v, self, scale, extra_k, extra_v, info), "reference"
        return out, used, {**info, "K": float(count.float().mean())}      # what the log calls kept blocks


def attend_heads(q, k, v, st, scale, extra_k, extra_v, info):
    """quasar_reference head by head, so that one hungry head doesn't pad the others."""
    out = []
    for h in range(q.shape[1]):
        s = slice(h, h + 1)
        K = int(info["knum"][:, s].max())
        sub = {**info, "K": K, "idx": info["idx"][:, s, :, :K], "sel": info["sel"][:, s], "knum": info["knum"][:, s],
               "qb": info["qb"][:, s], "kb": info["kb"][:, s], "kbar": info["kbar"][:, s]}
        if info.get("tail") is not None:
            sub["tail"] = tuple(t[:, s] for t in info["tail"])
        e = (None, None) if extra_k is None else (extra_k[:, s], extra_v[:, s])
        out.append(quasar_reference(q[:, s], k[:, s], v[:, s], st, scale, *e, sub))
    return torch.cat(out, 1)


def patch_astra(model, **opts):
    return patch_model(model, state=AstraState(model=model, **opts))
