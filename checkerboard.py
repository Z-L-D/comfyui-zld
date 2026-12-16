"""
Checkerboard Splat Sampler: compute a rotating subset of the image / video tokens each step and rebuild the
rest, like checkerboard rendering + TAA in real-time graphics and Just-in-Time (JiT, arXiv 2603.10744).

How a sparse step works (a DIFFUSION_MODEL wrapper, so any sampler and guider keep working):
  1. Pick the tokens to compute: a rotating checkerboard (1/2) or 2x2 Bayer quarter (1/4) pattern, offset
     per video frame, plus "rescue" tokens flagged on the previous step, minus frozen tokens (optional).
  2. Gather them into a smaller latent and run the model on it. Their RoPE positions are replaced by their
     true positions in the full grid (Qwen-Image 2.1: the id table; LTX-2: the patchifier's coords;
     MiniMax H3: the packed layout), so the model sees a sparse but correctly placed set of tokens.
     Text, audio, reference and keyframe tokens are always computed.
  3. Convert every output to the clean estimate x0 = x - sigma * v. For the skipped tokens, estimate x0 from
       a) their history: the last fresh x0 plus a damped first-order forecast in sigma (TAA history), and
       b) a joint-bilateral fill from fresh neighbours (spatial Gaussian x range weight against the history),
     clamp the history to the fresh neighbours' mean +- gamma * std (TAA neighbourhood clamp), blend, and
     turn it back into a velocity with the token's own x, so its noise stays exactly its own.
  4. Tokens whose history was clamped hard are computed on the next step (rescue). The forecast error on
     the computed tokens is a free hold-out check: above max_error the next step runs in full.
Full steps: the first ones, the last ones, and every refresh_every steps.

Attention context on sparse steps (`context`):
  drop       the skipped tokens are left out of the sequence entirely (JiT style; cheapest, but the computed
             tokens then attend to a thinned-out image).
  cached_kv  the skipped tokens stay in every attention call as keys / values cached from the last step that
             computed them (RAS, arXiv 2502.10389). Only the queries are sparse. Costs one K and V copy per
             attention layer for the whole image / video (large for long video).
  pooled_kv  pooled ATTENTION over a dense cache: storage is the same per-token K / V cache as cached_kv
             (refreshed per token, RAS-style); at each sparse attention call the skipped tokens' cached keys /
             values are averaged per 2x2 cell and each pooled key gets a +log(count) logit bias, so its attention
             mass matches the cell it stands for. Fewer keys per call, NOT less memory.
  pooled_cells  compressed storage: only the 2x2 cell means of K / V are kept (about 1/4 of cached_kv's
             memory), captured on full steps and NOT refreshed on sparse steps (a cell mixes computed and skipped
             tokens, so its mean cannot be updated from half of them). Skipped tokens are represented by their
             cell's mean from the last full step, with the same log(count) bias.
The report prints the peak cache size. Limits of the KV modes: attention calls are matched to the cache by their
order inside one model call plus the key length and batch size, not by layer name, so they assume every model
call runs the same attention calls in the same order (one evaluation per sampler step, the same cond / uncond
batching on every step; multi-evaluation samplers such as Heun or dpmpp_sde, or guiders that change batching
between steps, can mismatch, and mismatched calls run without the extra context and are counted in the report).
Masks are extended with zeros (or the bias) over the appended keys; positional embeddings of the cached keys are
the ones applied when they were captured.

Freezing (early termination) is reversible: a frozen token is still computed on every full step and stays frozen
only if its x0 is still calm there; it wakes when it is rescued by the TAA clamp, and (wake_factor > 0) when the
whole image's x0 suddenly moves more than wake_factor x its running average change.
Rescue budget: when more tokens are flagged than rescue_budget allows, rescue_order "error" keeps the ones with
the largest clamp displacement ("raster", the original behaviour, keeps the first in raster order).
clamp "off" reuses the history forecast unclamped (baseline for measuring what the TAA clamp does).
"""
import copy
import math

import torch
import torch.nn.functional as F

import comfy.patcher_extension

LOG = "[Checkerboard]"
WRAPPER_KEY = "zld_checkerboard"

BAYER = [(0, 0), (1, 1), (0, 1), (1, 0)]


# ----------------------------------------------------------------------------
# token grid helpers
# ----------------------------------------------------------------------------

def to_tokens(lat, p):
    """[B, C, T, H, W] -> [B, C*p*p, T, h*w]"""
    B, C, T, H, W = lat.shape
    if p == 1:
        return lat.reshape(B, C, T, H * W)
    x = lat.reshape(B, C, T, H // p, p, W // p, p).permute(0, 1, 4, 6, 2, 3, 5)
    return x.reshape(B, C * p * p, T, (H // p) * (W // p))


def from_tokens(tok, p, C, h, w):
    """[B, C*p*p, T, h*w] -> [B, C, T, h*p, w*p]"""
    B, Cp, T, _ = tok.shape
    if p == 1:
        return tok.reshape(B, C, T, h, w)
    x = tok.reshape(B, C, p, p, T, h, w).permute(0, 1, 4, 5, 2, 6, 3)
    return x.reshape(B, C, T, h * p, w * p)


def gather_tokens(tok, sel):
    """tok [B, Cp, T, N], sel [T, k] -> [B, Cp, T, k]"""
    B, Cp, T, _ = tok.shape
    idx = sel.to(tok.device).view(1, 1, T, -1).expand(B, Cp, T, sel.shape[1])
    return torch.gather(tok, 3, idx)


def scatter_tokens(full, sel, vals):
    B, Cp, T, _ = full.shape
    idx = sel.to(full.device).view(1, 1, T, -1).expand(B, Cp, T, sel.shape[1])
    return full.scatter(3, idx, vals.to(full.dtype))


def sub_shape(k, h, w):
    """rectangle (hs, ws) with hs * ws >= k and roughly the grid's aspect."""
    hs = max(1, min(h, int(round(h * math.sqrt(k / float(h * w))))))
    ws = int(math.ceil(k / hs))
    if ws > w:
        ws = w
        hs = int(math.ceil(k / ws))
    return hs, ws


# ----------------------------------------------------------------------------
# reconstruction (in x0 space, on the token grid)
# ----------------------------------------------------------------------------

def _spatial_kernel(radius, sigma_s, device):
    r = torch.arange(-radius, radius + 1, device=device, dtype=torch.float32)
    yy, xx = torch.meshgrid(r, r, indexing="ij")
    return torch.exp(-(yy ** 2 + xx ** 2) / (2.0 * sigma_s ** 2)).reshape(-1)


def reconstruct(fresh, known, guide, h, w, radius=1, sigma_s=1.0, sigma_r=0.5, gamma=1.0,
                spatial_mix=0.25, chunk_elems=1 << 26, clamp=True):
    """
    fresh [B, Cp, T, N] (valid where known), known [T, N] bool, guide [B, Cp, T, N] or None (history forecast).
    Returns (x0 estimate for every token, clamp displacement [T, N] in channel-std units).
    """
    B, Cp, T, N = fresh.shape
    dev = fresh.device
    K = (2 * radius + 1) ** 2
    ws = _spatial_kernel(radius, sigma_s, dev).view(1, 1, K, 1)
    m = known.to(dev, torch.float32).view(1, 1, T, N).expand(B, 1, T, N)
    chan_var = (fresh.float() * m).pow(2).sum((0, 2, 3)) / m.sum().clamp_min(1) \
        - ((fresh.float() * m).sum((0, 2, 3)) / m.sum().clamp_min(1)) ** 2
    chan_std = chan_var.clamp_min(1e-8).sqrt().view(1, Cp, 1, 1)

    out = torch.empty(B, Cp, T, N, device=dev, dtype=torch.float32)
    disp = torch.zeros(B, T, N, device=dev, dtype=torch.float32)
    # process frames in chunks to bound the unfold memory
    per_frame = B * Cp * K * N
    step = max(1, int(chunk_elems // max(1, per_frame)))
    for t0 in range(0, T, step):
        t1 = min(T, t0 + step)
        tt = t1 - t0
        f = fresh[:, :, t0:t1].float().permute(0, 2, 1, 3).reshape(B * tt, Cp, h, w)
        mm = m[:, :, t0:t1].permute(0, 2, 1, 3).reshape(B * tt, 1, h, w)
        uf = F.unfold(f * mm, 2 * radius + 1, padding=radius).view(B * tt, Cp, K, N)
        um = F.unfold(mm, 2 * radius + 1, padding=radius).view(B * tt, 1, K, N)
        cnt = um.sum(2)                                                  # [BT, 1, N]
        mean = (uf * um).sum(2) / cnt.clamp_min(1e-6)
        var = ((uf ** 2) * um).sum(2) / cnt.clamp_min(1e-6) - mean ** 2
        std = var.clamp_min(0).sqrt()
        cs = chan_std.view(1, Cp, 1).expand(1, Cp, 1)
        if guide is not None:
            g = guide[:, :, t0:t1].float().permute(0, 2, 1, 3).reshape(B * tt, Cp, N)
            d2 = (((uf - g.unsqueeze(2)) / cs.unsqueeze(2)) ** 2).mean(1, keepdim=True)  # [BT, 1, K, N]
            wr = torch.exp(-d2 / (2.0 * sigma_r ** 2))
        else:
            g = None
            wr = 1.0
        wsum_w = ws * um * wr
        den = wsum_w.sum(2)
        spatial = (uf * wsum_w).sum(2) / den.clamp_min(1e-12)
        # no range support (all neighbours disagree with the guide): plain spatial weights
        plain = (uf * ws * um).sum(2) / (ws * um).sum(2).clamp_min(1e-12)
        spatial = torch.where(den > 1e-6, spatial, plain)
        has_nb = cnt > 0
        if g is not None:
            if clamp:
                lo, hi = mean - gamma * std, mean + gamma * std
                gc = torch.maximum(torch.minimum(g, hi), lo)
                gc = torch.where(has_nb, gc, g)
            else:
                gc = g
            est = (1.0 - spatial_mix) * gc + spatial_mix * torch.where(has_nb, spatial, g)
            dd = ((gc - g) / cs).abs().mean(1)                            # [BT, N]
            disp[:, t0:t1] = dd.view(B, tt, N)
        else:
            est = torch.where(has_nb, spatial, mean)
        out[:, :, t0:t1] = est.view(B, tt, Cp, N).permute(0, 2, 1, 3)
    out = torch.where(m.bool().expand(B, Cp, T, N), fresh.float(), out)
    return out, disp.amax(0)


# ----------------------------------------------------------------------------
# attention context for skipped tokens (cached / pooled keys and values)
# ----------------------------------------------------------------------------

def _mask_arg(args, kwargs):
    if "mask" in kwargs:
        return kwargs["mask"], "kw"
    if len(args) > 4:
        return args[4], "pos"
    return None, None


def _extend_mask(mask, n_app, bias_row, dtype):
    """Extend an attention mask over n_app appended keys; bias_row [n_app] float (or None = 0)."""
    m = mask
    if m.dtype == torch.bool:
        m = torch.zeros(m.shape, dtype=dtype, device=m.device).masked_fill(~m, float("-inf"))
    else:
        m = m.to(dtype)
    if m.ndim == 2:            # [Q, K] -> [1, 1, Q, K]
        m = m.view(1, 1, *m.shape)
    elif m.ndim == 3:          # [B, Q, K] -> [B, 1, Q, K] (heads broadcast, as attention_pytorch does)
        m = m.unsqueeze(1)
    app = torch.zeros(*m.shape[:-1], n_app, dtype=dtype, device=m.device)
    if bias_row is not None:
        app = app + bias_row.to(dtype=dtype, device=m.device).view(*([1] * (m.ndim - 1)), n_app)
    return torch.cat([m, app], -1)


class KVContext:
    """Per-stream record of each attention call's keys / values for the image / video tokens."""

    def __init__(self, cells=False, rank=0):
        self.rank = int(rank) if not cells else 0
        self.lr_err = []
        self.recs = {}      # stream key -> {call index: {"K", "V", "Lk", "dim"}}
        self.calls = 0      # running call counter inside one forward
        self.injected = 0
        self.missed = 0
        self.cells = cells  # pooled_cells: store 2x2 cell means only
        self.cell_all = None  # (cell index per token [n_tok], number of cells), set by the wrapper
        self.peak_bytes = 0

    def nbytes(self):
        tot = 0
        for recs in self.recs.values():
            for r in recs.values():
                for t in (r["K"], r["V"]):
                    tot += t.nbytes() if isinstance(t, LowRank) else t.numel() * t.element_size()
        return tot

    def _track(self):
        self.peak_bytes = max(self.peak_bytes, self.nbytes())

    @staticmethod
    def _cell_mean(t, dim, cell, n_cells):
        shp = list(t.shape); shp[dim] = n_cells
        idx = cell.view(*([1] * dim), -1, *([1] * (t.ndim - dim - 1))).expand_as(t)
        cnt = torch.bincount(cell, minlength=n_cells).to(torch.float32)
        cs = [1] * t.ndim; cs[dim] = n_cells
        return (torch.zeros(shp, device=t.device, dtype=torch.float32).scatter_add_(dim, idx, t.float())
                / cnt.clamp_min(1).view(cs)).to(t.dtype)

    def capture_override(self, key, n_tok, prev):
        recs = self.recs.setdefault(key, {})
        self.calls = 0

        def override(func, *args, **kwargs):
            c = self.calls
            self.calls += 1
            q, k, v = args[0], args[1], args[2]
            dim = 2 if kwargs.get("skip_reshape", False) else 1
            Lk = k.shape[dim]
            if Lk >= n_tok and v.shape[dim] == Lk:
                kk, vv = k.narrow(dim, Lk - n_tok, n_tok).detach(), v.narrow(dim, Lk - n_tok, n_tok).detach()
                if self.cells and self.cell_all is not None:
                    cell, nc = self.cell_all
                    cell = cell.to(kk.device)
                    recs[c] = {"K": self._cell_mean(kk, dim, cell, nc), "V": self._cell_mean(vv, dim, cell, nc),
                               "Lk": Lk, "dim": dim, "cells": True}
                elif self.rank > 0:
                    # Checkerboard 2: keep the full-step keys / values as a rank-r factorisation (LiteCa's
                    # observation that cached DiT features are low rank), rows rebuilt on demand
                    K_lr, V_lr = LowRank(kk, self.rank), LowRank(vv, self.rank)
                    if len(self.lr_err) < 64:
                        self.lr_err.append(0.5 * (K_lr.rel_err + V_lr.rel_err))
                    recs[c] = {"K": K_lr, "V": V_lr, "Lk": Lk, "dim": dim, "lowrank": True}
                else:
                    recs[c] = {"K": kk.clone(), "V": vv.clone(), "Lk": Lk, "dim": dim}
                self._track()
            else:
                recs.pop(c, None)
            return prev(func, *args, **kwargs) if prev is not None else func(*args, **kwargs)
        return override

    def inject_override(self, key, n_tok, n_sub, gidx, inact, pool, prev):
        """gidx: global indices of the computed tokens (sequence order); inact: skipped token indices;
        pool: None or (cell index per skipped token [n_inact], number of cells, counts [cells])."""
        recs = self.recs.get(key, {})
        self.calls = 0

        def override(func, *args, **kwargs):
            c = self.calls
            self.calls += 1
            rec = recs.get(c)
            call = (lambda f, *a, **kw: prev(f, *a, **kw)) if prev is not None else (lambda f, *a, **kw: f(*a, **kw))
            if rec is None:
                return call(func, *args, **kwargs)
            q, k, v = args[0], args[1], args[2]
            dim = rec["dim"]
            Lk = k.shape[dim]
            if dim != (2 if kwargs.get("skip_reshape", False) else 1) or Lk != rec["Lk"] - (n_tok - n_sub) \
                    or rec["K"].shape[0] != k.shape[0]:
                self.missed += 1
                return call(func, *args, **kwargs)
            K, V = rec["K"], rec["V"]
            bias = None
            pool_ = pool
            if rec.get("lowrank"):
                ii = inact.to(k.device)
                k_in = K.rows(ii).to(k.dtype)
                v_in = V.rows(ii).to(v.dtype)
                # no partial refresh in low-rank mode: the cache is rebuilt on the next full step
            elif rec.get("cells"):
                # compressed cache: one mean key / value per cell that holds skipped tokens (from the last full step)
                cell, n_cells, counts, uniq = pool_
                uq = uniq.to(K.device)
                k_in = K.index_select(dim, uq).to(k.dtype)
                v_in = V.index_select(dim, uq).to(v.dtype)
                bias = torch.cat([torch.zeros(Lk, device=k.device), counts.to(k.device, torch.float32).log()])
                pool_ = None
            else:
                ii = inact.to(K.device)
                k_in = K.index_select(dim, ii).to(k.dtype)
                v_in = V.index_select(dim, ii).to(v.dtype)
                # refresh the cache with this step's keys / values for the computed tokens (RAS-style partial update)
                gi = gidx.to(K.device)
                K.index_copy_(dim, gi, k.narrow(dim, Lk - n_sub, n_sub).detach().to(K.dtype))
                V.index_copy_(dim, gi, v.narrow(dim, Lk - n_sub, n_sub).detach().to(V.dtype))
            if pool_ is not None:
                cell, n_cells, counts = pool_[:3]
                cell = cell.to(k_in.device)
                shp_k = list(k_in.shape); shp_k[dim] = n_cells
                shp_v = list(v_in.shape); shp_v[dim] = n_cells
                idx_k = cell.view(*([1] * dim), -1, *([1] * (k_in.ndim - dim - 1))).expand_as(k_in)
                idx_v = cell.view(*([1] * dim), -1, *([1] * (v_in.ndim - dim - 1))).expand_as(v_in)
                cnt = counts.to(k_in.device, torch.float32)
                cshape = [1] * k_in.ndim; cshape[dim] = n_cells
                k_in = (torch.zeros(shp_k, device=k.device, dtype=torch.float32).scatter_add_(dim, idx_k, k_in.float())
                        / cnt.view(cshape)).to(k.dtype)
                v_in = (torch.zeros(shp_v, device=v.device, dtype=torch.float32).scatter_add_(dim, idx_v, v_in.float())
                        / cnt.view(cshape)).to(v.dtype)
                bias = torch.cat([torch.zeros(Lk, device=k.device), cnt.log()])
            n_app = k_in.shape[dim]
            args = list(args)
            args[1] = torch.cat([k, k_in], dim)
            args[2] = torch.cat([v, v_in], dim)
            mask, where = _mask_arg(args, kwargs)
            if mask is not None and mask.shape[-1] != Lk:
                self.missed += 1
                args[1], args[2] = k, v
                return call(func, *args, **kwargs)
            if mask is None:
                new_mask = bias.to(q.dtype).view(1, 1, 1, -1) if bias is not None else None
            else:
                new_mask = _extend_mask(mask, n_app, bias[Lk:] if bias is not None else None, q.dtype)
            if where == "pos":
                args[4] = new_mask
            elif new_mask is not None:
                kwargs["mask"] = new_mask
            self.injected += 1
            if bias is not None:
                # a per-key bias needs a backend that takes an additive mask: plain SDPA
                import comfy.ldm.modules.attention as cattn
                return call(cattn.attention_pytorch, *args, **kwargs)
            return call(func, *args, **kwargs)
        return override


class LowRank:
    """Rank-r factorisation of a key / value tensor [..., L, D] along D: X ~ U P^T + mu (PCA per leading index)."""

    def __init__(self, X, rank):
        Xf = X.float()
        self.dtype = X.dtype
        self.mu = Xf.mean(-2, keepdim=True)
        Xc = Xf - self.mu
        D = Xc.shape[-1]
        r = int(min(rank, D))
        G = Xc.transpose(-1, -2) @ Xc                                     # [..., D, D]
        evals, evecs = torch.linalg.eigh(G)
        self.P = evecs[..., -r:].contiguous()                              # top-r directions
        self.U = (Xc @ self.P).to(X.dtype)                                 # [..., L, r]
        self.P = self.P.to(X.dtype)
        tot = float(evals.clamp_min(0).sum())
        self.rel_err = math.sqrt(max(0.0, tot - float(evals[..., -r:].clamp_min(0).sum())) / max(tot, 1e-12))
        self.shape = X.shape

    def rows(self, idx):
        u = self.U.index_select(-2, idx.to(self.U.device))
        return (u.float() @ self.P.float().transpose(-1, -2) + self.mu).to(self.dtype)

    def nbytes(self):
        return sum(t.numel() * t.element_size() for t in (self.U, self.P, self.mu))


class RefKV:
    """Checkerboard 2, role-aware (DnA): keys / values of MiniMax H3 reference and keyframe rows, captured on
    the steps that compute them and prepended to every attention call on the steps that leave them out."""

    def __init__(self):
        self.recs = {}
        self.calls = 0
        self.injected = 0

    def capture_override(self, key, rows, prev):
        recs = self.recs.setdefault(key, {})
        self.calls = 0

        def override(func, *args, **kwargs):
            c = self.calls
            self.calls += 1
            q, k, v = args[0], args[1], args[2]
            dim = 2 if kwargs.get("skip_reshape", False) else 1
            if k.shape[dim] > int(rows.max()):
                r = rows.to(k.device)
                recs[c] = (k.index_select(dim, r).detach().clone(), v.index_select(dim, r).detach().clone(), dim)
            return prev(func, *args, **kwargs) if prev is not None else func(*args, **kwargs)
        return override

    def inject_override(self, key, prev):
        recs = self.recs.get(key, {})
        self.calls = 0

        def override(func, *args, **kwargs):
            c = self.calls
            self.calls += 1
            rec = recs.get(c)
            if rec is not None and kwargs.get("mask", args[4] if len(args) > 4 else None) is None:
                K, V, dim = rec
                if K.shape[0] == args[1].shape[0]:
                    args = list(args)
                    # prepended, so the target video stays the last rows of the key sequence
                    args[1] = torch.cat([K.to(args[1].dtype), args[1]], dim)
                    args[2] = torch.cat([V.to(args[2].dtype), args[2]], dim)
                    self.injected += 1
            return prev(func, *args, **kwargs) if prev is not None else func(*args, **kwargs)
        return override


COND_KINDS = ("cond", "cond_audio", "ref_img", "ref_audio")


def h3_cond_rows(lay):
    rows = [torch.arange(a, b) for a, b, kind in lay.segments if kind in COND_KINDS]
    return torch.cat(rows) if rows else None


def h3_drop_cond(lay):
    """H3 PackedLayout without the reference / keyframe rows (their positions are not reused)."""
    keep_rows = []
    segs = []
    off = 0
    for a, b, kind in lay.segments:
        if kind in COND_KINDS:
            continue
        keep_rows.append(torch.arange(a, b))
        segs.append((off, off + (b - a), kind))
        off += b - a
    keep = torch.cat(keep_rows)
    new = copy.copy(lay)
    new.position_ids = lay.position_ids[keep]
    va = next(s for s in segs if s[2] == "video")
    vid_rows = torch.arange(va[0], va[1])
    au = [s for s in segs if s[2] == "audio"]
    new.img_pos = vid_rows
    new.img_update = torch.ones(vid_rows.numel(), dtype=torch.bool)
    if au:
        new.audio_pos = torch.arange(au[0][0], au[0][1])
        new.audio_update = torch.ones(au[0][1] - au[0][0], dtype=torch.bool)
    else:
        new.audio_pos = torch.zeros(0, dtype=torch.long)
        new.audio_update = torch.zeros(0, dtype=torch.bool)
    new.seq_len = off
    new.segments = segs
    return new


# ----------------------------------------------------------------------------
# per-run state
# ----------------------------------------------------------------------------

class CheckerState:
    def __init__(self, opts):
        self.o = opts
        self.reset()
        self.estra = None
        if opts.get("key_density", 0.0) > 0:
            from . import estra as _estra
            self.estra = _estra.ESTRAState(density=opts["key_density"], min_tokens=opts.get("key_min_tokens", 4096))

    def ref_compute(self, i, n):
        """Checkerboard 2 role-aware: whether the reference / keyframe rows are run on step i (else their
        cached keys / values stand in). Run on the first full steps, the last full steps and every
        ref_refresh steps in between."""
        if i in self.ref_steps:
            return self.ref_steps[i]
        k = max(1, int(self.o.get("ref_refresh", 0)))
        last = max((s for s, c in self.ref_steps.items() if c and s < i), default=None)
        c = (i < max(1, self.o["full_first"]) or i >= n - self.o["full_last"] or last is None or i - last >= k)
        self.ref_steps[i] = c
        if not c:
            self.stats["ref_skipped"] += 1
        return c

    def reset(self):
        self.sched = None
        self.geom = None
        self.plans = {}          # step -> plan (None = full)
        self.hist = {}           # stream key -> dict
        self.rescue = None       # [T, N] bool for the next step
        self.rescue_score = None # [T, N] clamp displacement behind the rescue flags
        self.force_full = False
        self.last_fresh = None   # [T, N] step index of last fresh compute (min over streams)
        self.last_step = -1
        self.stats = {"tokens": 0, "computed": 0, "steps": 0, "sparse": 0, "err": [], "printed": False, "wakes": 0}
        ctx = self.o.get("context", "drop")
        self.kv = KVContext(cells=(ctx == "pooled_cells"), rank=self.o.get("kv_rank", 0)) if ctx != "drop" else None
        self.refkv = RefKV() if self.o.get("ref_refresh", 0) > 0 else None
        self.ref_steps = {}      # step -> True (references computed) / False (left out)
        self.stats["ref_skipped"] = 0

    # -- schedule ------------------------------------------------------------------
    def step_of(self, sigma, sample_sigmas):
        if sample_sigmas is None:
            return None, None
        ss = sample_sigmas.flatten().float().cpu()
        if self.sched is None or self.sched.shape != ss.shape or not torch.allclose(self.sched, ss):
            self.reset()
            self.sched = ss
        i = int(torch.argmin((ss[:-1] - sigma).abs()))
        if i < self.last_step:
            # a new run with the same schedule
            self.reset()
            self.sched = ss
        return i, len(ss) - 1

    def is_full_step(self, i, n):
        o = self.o
        if i < o["full_first"] or i >= n - o["full_last"]:
            return True
        if o["refresh_every"] > 0 and (i - o["full_first"]) % o["refresh_every"] == o["refresh_every"] - 1:
            return True
        return False

    def plan(self, i, n, T, h, w):
        if i in self.plans:
            return self.plans[i]
        N = h * w
        if self.last_fresh is None or self.geom != (T, h, w):
            self.geom = (T, h, w)
            self.last_fresh = torch.full((T, N), -1, dtype=torch.long)
            self.rescue = None
        if self.is_full_step(i, n) or self.force_full or self.hist == {} or bool((self.last_fresh < 0).any()):
            self.force_full = False
            self.plans[i] = None
            self.rescue = None
            return None
        o = self.o
        ii = torch.arange(h).view(h, 1).expand(h, w).reshape(-1)
        jj = torch.arange(w).view(1, w).expand(h, w).reshape(-1)
        mask = torch.zeros(T, N, dtype=torch.bool)
        ph = 0 if o.get("pattern_lock") else i
        for t in range(T):
            if o["pattern"] == "checkerboard":
                mask[t] = ((ii + jj + t + ph) % 2) == 0
            else:
                a, b = BAYER[(ph + t) % 4]
                mask[t] = ((ii % 2) == a) & ((jj % 2) == b)
        frozen = self._frozen()
        if frozen is not None:
            mask &= ~frozen
        if self.rescue is not None:
            r = self.rescue.clone()
            budget = int(o["rescue_budget"] * N)
            if budget > 0:
                for t in range(T):
                    idx = torch.nonzero(r[t] & ~mask[t]).flatten()
                    if idx.numel() > budget:
                        if o.get("rescue_order", "error") == "error" and self.rescue_score is not None \
                                and self.rescue_score.shape == r.shape:
                            order = torch.argsort(self.rescue_score[t, idx], descending=True, stable=True)
                            idx = idx[order]
                        r[t] = False
                        r[t, idx[:budget]] = True
                mask |= r
                # a rescued token is awake: it has to earn its freeze again
                for hst in self.hist.values():
                    if hst.get("stable") is not None and hst["stable"].shape == r.shape:
                        hst["stable"] = torch.where(r, torch.zeros_like(hst["stable"]), hst["stable"])
        self.rescue = None
        self.rescue_score = None
        k = int(mask.sum(1).max())
        hs, ws = sub_shape(max(k, 1), h, w)
        ks = hs * ws
        if ks >= o["max_fraction"] * N:
            self.plans[i] = None
            return None
        stale = (i - self.last_fresh).float()
        sel = torch.empty(T, ks, dtype=torch.long)
        for t in range(T):
            chosen = torch.nonzero(mask[t]).flatten()
            extra = ks - chosen.numel()
            if extra > 0:
                rest = torch.nonzero(~mask[t]).flatten()
                order = torch.argsort(stale[t, rest], descending=True, stable=True)
                chosen = torch.cat([chosen, rest[order[:extra]]])
            sel[t] = torch.sort(chosen).values
        pl = {"sel": sel, "hs": hs, "ws": ws}
        self.plans[i] = pl
        return pl

    def _frozen(self):
        o = self.o
        if o["freeze_tol"] <= 0 or not self.hist:
            return None
        fr = None
        for hst in self.hist.values():
            s = hst.get("stable")
            if s is None:
                return None
            f = s >= 2
            fr = f if fr is None else fr & f
        return fr

    # -- history -------------------------------------------------------------------
    def forecast(self, key, sigma):
        hst = self.hist.get(key)
        if hst is None:
            return None
        hb, ha, sb, sa = hst["hb"], hst["ha"], hst["sb"], hst["sa"]
        ds = (sb - sa)
        slope_w = torch.where(ds.abs() > 1e-6, (sigma - sb) / ds.where(ds.abs() > 1e-6, torch.ones_like(ds)),
                              torch.zeros_like(ds))
        slope_w = slope_w.to(hb.device).view(1, 1, *slope_w.shape)
        return hb + self.o["forecast"] * slope_w * (hb - ha)

    def update(self, key, x0_tok, known, sigma, step):
        """x0_tok [B, Cp, T, N] fresh where known [T, N]."""
        T, N = known.shape
        hst = self.hist.get(key)
        kn = known.to(x0_tok.device).view(1, 1, T, N)
        sig = torch.full((T, N), float(sigma))
        if hst is None or hst["hb"].shape != x0_tok.shape:
            self.hist[key] = {"hb": x0_tok.float().clone(), "ha": x0_tok.float().clone(),
                              "sb": sig.clone(), "sa": sig.clone(), "stable": torch.zeros(T, N, dtype=torch.long)}
            return
        hb_old = hst["hb"]
        if self.o["freeze_tol"] > 0:
            rel = ((x0_tok.float() - hb_old).pow(2).mean((0, 1)).sqrt()
                   / hb_old.pow(2).mean((0, 1)).sqrt().clamp_min(1e-6)).cpu()
            st = hst["stable"]
            calm = (rel < self.o["freeze_tol"]) & (sigma < self.o["freeze_sigma"])
            st = torch.where(known, torch.where(calm, st + 1, torch.zeros_like(st)), st)
            # global wake: the whole image's x0 suddenly moves much more than usual (a late semantic change)
            if bool(known.any()):
                g = float(rel[known].mean())
                ema = hst.get("wake_ema")
                if self.o.get("wake_factor", 0) > 0 and ema is not None and g > self.o["wake_factor"] * ema \
                        and bool((st >= 2).any()):
                    st = torch.zeros_like(st)
                    self.stats["wakes"] += 1
                    print(f"{LOG} step {step}: x0 change {g:.4f} is {g / max(ema, 1e-12):.1f}x the running average; "
                          f"waking all frozen tokens")
                hst["wake_ema"] = g if ema is None else 0.7 * ema + 0.3 * g
            hst["stable"] = st
        hst["ha"] = torch.where(kn, hb_old, hst["ha"])
        hst["sa"] = torch.where(known, hst["sb"], hst["sa"])
        hst["hb"] = torch.where(kn, x0_tok.float(), hb_old)
        hst["sb"] = torch.where(known, sig, hst["sb"])


# ----------------------------------------------------------------------------
# model families
# ----------------------------------------------------------------------------

def detect_family(dm):
    mod = type(dm).__module__
    if hasattr(dm, "build_sequence") and hasattr(dm, "pe_embedder") and "qwen_image21" in mod:
        return "qwen21"
    if "lightricks" in mod and hasattr(dm, "patchifier"):
        return "ltx"
    if "minimax" in mod:
        return "h3"
    if "krea2" in mod and hasattr(dm, "pe_embedder") and hasattr(dm, "process_img"):
        return "krea2"
    return None


class _Krea2IdsOverride(torch.nn.Module):
    """Krea 2 builds RoPE ids as [text (zeros) | target (0, row, col) | references]. On a sparse call the target
    part comes from the gathered sub-latent; put the computed tokens' true full-grid positions back."""

    def __init__(self, inner, txt_len, tgt_ids):
        super().__init__()
        self.inner = inner
        self.txt_len = txt_len
        self.tgt_ids = tgt_ids

    def forward(self, ids):
        n = self.tgt_ids.shape[0]
        if ids.shape[-2] >= self.txt_len + n:
            ids = ids.clone()
            ids[:, self.txt_len:self.txt_len + n] = self.tgt_ids.to(ids.device, ids.dtype)
        return self.inner(ids)


def krea2_target_ids(h, w, device):
    """(0, row, col) per target token in raster order, as Krea 2's process_img builds them."""
    ii = torch.arange(h, device=device, dtype=torch.float32)
    jj = torch.arange(w, device=device, dtype=torch.float32)
    return torch.stack([torch.zeros(h, w, device=device), ii[:, None].expand(h, w), jj[None, :].expand(h, w)],
                       dim=-1).reshape(h * w, 3)


class _IdsOverride(torch.nn.Module):
    def __init__(self, inner, ids):
        super().__init__()
        self.inner = inner
        self.ids = ids

    def forward(self, ids):
        if ids.shape[-2] == self.ids.shape[-2]:
            ids = self.ids.to(ids.device, ids.dtype).view_as(ids)
        return self.inner(ids)


def qwen21_ids(x_shape, txt_len, ref_latents, image_slots, device):
    """Replicates QwenImage21 build_sequence's id table for a full-size target (pure arithmetic)."""
    ref_latents = list(ref_latents or [])
    image_slots = list(image_slots or [])
    slots = (image_slots + [txt_len] * len(ref_latents))[:len(ref_latents)]
    bounds = [0] + slots + [txt_len]
    ids = []
    pos = 0
    for (start, end), shp in zip(zip(bounds[:-1], bounds[1:]), [r.shape for r in ref_latents] + [x_shape]):
        n = end - start
        if n > 0:
            ids.append(torch.arange(pos, pos + n, device=device, dtype=torch.float32).unsqueeze(1).expand(n, 3))
            pos += n
        h, w = shp[-2:]
        hh = torch.arange(h, device=device, dtype=torch.float32) - (h - h // 2) + 0.5 * (h % 2 - x_shape[-2] % 2)
        ww = torch.arange(w, device=device, dtype=torch.float32) - (w - w // 2) + 0.5 * (w % 2 - x_shape[-1] % 2)
        ids.append(torch.stack([torch.full((h, w), pos, device=device, dtype=torch.float32),
                                hh[:, None].expand(h, w), ww[None, :].expand(h, w)], dim=-1).flatten(0, 1))
        pos += max(h, w)
    return torch.cat(ids, 0)


def _arg(args, kwargs, idx, name, default=None):
    if name in kwargs:
        return kwargs[name]
    if len(args) > idx:
        return args[idx]
    return default


def _set_arg(args, kwargs, idx, name, value):
    if name in kwargs or len(args) <= idx:
        kwargs[name] = value
    else:
        args[idx] = value


def make_wrapper(state):
    o = state.o

    def wrapper(executor, *args, **kwargs):
        dm = getattr(executor, "class_obj", None)
        fam = detect_family(dm) if dm is not None else None
        if fam is None:
            return executor(*args, **kwargs)
        args = list(args)
        to_idx = {"qwen21": 5, "ltx": 5, "h3": 3, "krea2": 5}[fam]
        topts = _arg(args, kwargs, to_idx, "transformer_options", {}) or {}
        sig_t = topts.get("sigmas")
        if sig_t is None:
            return executor(*args, **kwargs)
        sigma = float(sig_t.flatten().max())
        step, n = state.step_of(sigma, topts.get("sample_sigmas"))
        if step is None or sigma <= 0:
            return executor(*args, **kwargs)
        state.last_step = max(state.last_step, step)

        x = args[0]
        # ---- the video / image stream as [B, C, T, H, W] and the token patch size ----
        if fam == "qwen21":
            if not torch.is_tensor(x) or x.ndim != 4:
                return executor(*args, **kwargs)
            lat = x.unsqueeze(2)
            p = 1
        elif fam == "krea2":
            # image model with Wan 2.1 latents: [B, C, 1, H, W] (also accepts a plain [B, C, H, W])
            if not torch.is_tensor(x) or x.ndim not in (4, 5) or (x.ndim == 5 and x.shape[2] != 1):
                return executor(*args, **kwargs)
            lat = x if x.ndim == 5 else x.unsqueeze(2)
            p = dm.patch
            if lat.shape[-1] % p or lat.shape[-2] % p:
                return executor(*args, **kwargs)
        elif fam == "ltx":
            vx = x[0] if isinstance(x, (list, tuple)) else x
            if vx.ndim != 5:
                return executor(*args, **kwargs)
            kf = _arg(args, kwargs, 6, "keyframe_idxs")
            if kf is not None and torch.is_tensor(kf) and kf.numel() > 0 and kf.shape[2] > 0:
                return executor(*args, **kwargs)
            ps = dm.patchifier.patch_size
            if tuple(ps) != (1, 1, 1):
                return executor(*args, **kwargs)
            lat = vx
            p = 1
        else:  # h3
            lat = x[0]
            p = 2
            if lat.shape[-1] % 2 or lat.shape[-2] % 2 or lat.shape[0] != 1:
                return executor(*args, **kwargs)
            dmask = kwargs.get("denoise_mask")
            if dmask is not None and not bool((dmask >= 1.0 - 1e-3).all()):
                return executor(*args, **kwargs)

        B, C, T, H, W = lat.shape
        h, w = H // p, W // p
        key = tuple(topts.get("uuids", ())) or tuple(topts.get("cond_or_uncond", ()))
        pl = state.plan(step, n, T, h, w)
        st = state.stats
        new_step = (step != st.get("cur_step"))
        if new_step:
            st["cur_step"] = step
            st["steps"] += 1
            st["tokens"] += T * h * w
            st["computed"] += T * h * w if pl is None else int(pl["sel"].numel())
            st["sparse"] += 0 if pl is None else 1

        kv = state.kv
        if fam == "krea2" and _arg(args, kwargs, 4, "ref_latents"):
            # the KV-context modes assume the image tokens end the key sequence; Krea 2 puts reference tokens
            # after the target, so with references the skipped tokens are dropped instead (JiT style)
            kv = None
        prev_ov = topts.get("optimized_attention_override")
        n_tok = T * h * w

        # ---- Checkerboard 2, role-aware (H3): reference / keyframe rows run only on refresh steps ----
        ref_mode, crow, lay_full = None, None, None
        if fam == "h3":
            import comfy.ldm.minimax.model as mm
            payload0 = kwargs.get("minimax_payload") or {}
            ctx0 = _arg(args, kwargs, 2, "context")
            full_sig = (ctx0.shape[1], T, H, W, x[1].shape[-1])
            lay_full = payload0.get("layout")
            if lay_full is None or lay_full.signature != full_sig:
                lay_full = mm.PackedLayout(ctx0.shape[1], T, H, W, x[1].shape[-1],
                                           keyframes=payload0.get("keyframes"), refs=payload0.get("refs"))
            if state.refkv is not None:
                crow = h3_cond_rows(lay_full)
                if crow is not None and crow.numel() > 0:
                    ref_mode = "capture" if (state.ref_compute(step, n) or key not in state.refkv.recs) else "inject"
            if ref_mode == "inject":
                payload1 = dict(payload0)
                payload1["cond_video_latents"] = []
                payload1["cond_audio_latents"] = []
                payload1["layout"] = h3_drop_cond(lay_full)
                kwargs["minimax_payload"] = payload1

        # attention override chain, innermost first: key-sparse (sparse steps) -> skipped-token context -> refs
        ov = prev_ov
        if pl is not None and state.estra is not None:
            from . import estra as _estra
            ov = _estra.make_override(state.estra, ov)

        def _install(ov_):
            if ref_mode == "capture":
                ov_ = state.refkv.capture_override(key, crow, ov_)
            elif ref_mode == "inject":
                ov_ = state.refkv.inject_override(key, ov_)
            if ov_ is not prev_ov:
                t2 = dict(_arg(args, kwargs, to_idx, "transformer_options", {}) or {})
                t2["optimized_attention_override"] = ov_
                _set_arg(args, kwargs, to_idx, "transformer_options", t2)

        if pl is None:
            if kv is not None:
                if kv.cells:
                    kv.cell_all = _cell_index(torch.arange(n_tok), h, w)
                ov = kv.capture_override(key, n_tok, ov)
            _install(ov)
            out = executor(*args, **kwargs)
            if fam == "krea2":
                vout5 = out if out.ndim == 5 else out.unsqueeze(2)
            else:
                vout = out if fam == "qwen21" else out[0]
                vout5 = vout.unsqueeze(2) if fam == "qwen21" else vout
            x0 = to_tokens(lat.float() - sigma * vout5.float(), p)
            state.update(key, x0, torch.ones(T, h * w, dtype=torch.bool), sigma, step)
            if new_step:
                state.last_fresh[:] = step
            _maybe_report(state, step, n)
            return out

        sel = pl["sel"]
        hs, ws = pl["hs"], pl["ws"]
        tok = to_tokens(lat, p)
        sub_tok = gather_tokens(tok, sel)
        sub_lat = from_tokens(sub_tok, p, C, hs, ws)
        gidx = (torch.arange(T).view(T, 1) * (h * w) + sel).reshape(-1)   # global token order (t, h, w)
        if kv is not None:
            if "inact" not in pl:
                keep = torch.zeros(n_tok, dtype=torch.bool)
                keep[gidx] = True
                inact = torch.nonzero(~keep).flatten()
                pool = None
                if o["context"] in ("pooled_kv", "pooled_cells") and inact.numel() > 0:
                    cell_full, _ = _cell_index(inact, h, w)
                    uniq, cell = torch.unique(cell_full, return_inverse=True)
                    counts = torch.bincount(cell, minlength=uniq.numel())
                    pool = (cell, int(uniq.numel()), counts, uniq)
                pl["inact"], pl["pool"] = inact, pool
            if pl["inact"].numel() > 0 and key in kv.recs:
                ov = kv.inject_override(key, n_tok, int(gidx.numel()), gidx, pl["inact"], pl["pool"], ov)
        _install(ov)

        restore = []
        try:
            if fam == "qwen21":
                ctx = _arg(args, kwargs, 2, "context")
                refs = _arg(args, kwargs, 3, "ref_latents")
                slots = _arg(args, kwargs, 4, "image_slots")
                full_ids = qwen21_ids(x.shape, ctx.shape[1], refs, slots, x.device)
                nf = H * W
                ids = torch.cat([full_ids[:-nf], full_ids[-nf:][gidx.to(full_ids.device)]], 0).unsqueeze(0)
                inner = dm.pe_embedder
                dm.pe_embedder = _IdsOverride(inner, ids)
                restore.append(lambda: setattr(dm, "pe_embedder", inner))
                # the text-prefix cache key includes the target shape (reference ids are centred on it);
                # the prefix ids are the full-size ones here, so key it on the full shape
                import comfy.ldm.qwen_image21.model as qm
                key_fn = qm.prefix_cache_key
                qm.prefix_cache_key = lambda _x, c, r, s_, _k=key_fn, _full=x: _k(_full, c, r, s_)
                restore.append(lambda: setattr(qm, "prefix_cache_key", key_fn))
                args[0] = sub_lat[:, :, 0]
            elif fam == "krea2":
                ctx = _arg(args, kwargs, 2, "context")
                tgt = krea2_target_ids(h, w, x.device)[gidx.to(x.device)]
                inner = dm.pe_embedder
                dm.pe_embedder = _Krea2IdsOverride(inner, ctx.shape[1], tgt)
                restore.append(lambda: setattr(dm, "pe_embedder", inner))
                args[0] = sub_lat if x.ndim == 5 else sub_lat[:, :, 0]
            elif fam == "ltx":
                pf = dm.patchifier
                orig = pf.patchify

                def patchify(latents, _orig=orig, _pf=pf):
                    toks, coords = _orig(latents)
                    if latents.shape[-2:] == (hs, ws) and latents.shape[2] == T:
                        full = _pf.get_latent_coords(T, H, W, latents.shape[0], latents.device)
                        coords = full[:, :, gidx.to(full.device)]
                    return toks, coords
                pf.patchify = patchify
                restore.append(lambda: delattr(pf, "patchify") if "patchify" in pf.__dict__ else None)
                if isinstance(x, (list, tuple)):
                    args[0] = [sub_lat] + list(x[1:])
                else:
                    args[0] = sub_lat
                ts = args[1]
                if torch.is_tensor(ts) and ts.ndim >= 2 and ts.shape[1] == T * H * W:
                    args[1] = ts[:, gidx.to(ts.device)]
                dm_ = _arg(args, kwargs, 7, "denoise_mask")
                if torch.is_tensor(dm_) and dm_.ndim == 5 and tuple(dm_.shape[-3:]) == (T, H, W):
                    _set_arg(args, kwargs, 7, "denoise_mask", from_tokens(gather_tokens(to_tokens(dm_, 1), sel), 1, dm_.shape[1], hs, ws))
            else:
                payload = dict(kwargs.get("minimax_payload") or {})
                lay = h3_drop_cond(lay_full) if ref_mode == "inject" else lay_full
                payload["layout"] = _sub_layout(lay, gidx, T, hs * p, ws * p)
                kwargs["minimax_payload"] = payload
                kwargs.pop("denoise_mask", None)
                args[0] = [sub_lat] + list(x[1:])
            out = executor(*args, **kwargs)
        finally:
            for r in restore:
                r()

        # ---- scatter + reconstruct ----
        if fam == "qwen21":
            vsub = out.unsqueeze(2)
        elif fam == "krea2":
            vsub = out if out.ndim == 5 else out.unsqueeze(2)
        else:
            vsub = out[0]
        fresh_v = to_tokens(vsub.float(), p)                               # [B, Cp, T, ks]
        x_tok = to_tokens(lat.float(), p)
        x_sub = gather_tokens(x_tok, sel)
        fresh_x0 = x_sub - sigma * fresh_v
        known = torch.zeros(T, h * w, dtype=torch.bool)
        known.scatter_(1, sel, True)
        full_x0 = scatter_tokens(torch.zeros_like(x_tok), sel, fresh_x0)
        guide = state.forecast(key, sigma)
        if guide is not None:
            # hold-out check: how well the history forecast matched the computed tokens
            g_sub = gather_tokens(guide, sel)
            err = float((g_sub - fresh_x0).norm() / fresh_x0.norm().clamp_min(1e-8))
            st["err"].append(err)
            if o["max_error"] > 0 and err > o["max_error"]:
                state.force_full = True
        est, disp = reconstruct(full_x0, known, guide, h, w, radius=o["radius"], sigma_s=o["sigma_s"],
                                sigma_r=o["sigma_r"], gamma=o["clamp_gamma"], spatial_mix=o["spatial_mix"],
                                clamp=o.get("clamp", True))
        if o["rescue_threshold"] > 0 and guide is not None:
            dc = disp.cpu().float()
            r = (dc > o["rescue_threshold"]) & ~known
            state.rescue = r if state.rescue is None else (state.rescue | r)
            sc = torch.where(r, dc, torch.zeros_like(dc))
            state.rescue_score = sc if state.rescue_score is None or state.rescue_score.shape != sc.shape \
                else torch.maximum(state.rescue_score, sc)
        state.update(key, est, known, sigma, step)
        if new_step:
            state.last_fresh = torch.where(known, torch.full_like(state.last_fresh, step), state.last_fresh)
        v_full = (x_tok - est) / sigma
        v_lat = from_tokens(v_full, p, C, h, w).to(vsub.dtype)
        _maybe_report(state, step, n)
        if fam == "qwen21" or (fam == "krea2" and x.ndim == 4):
            return v_lat[:, :, 0]
        if fam == "krea2":
            return v_lat
        res = list(out)
        res[0] = v_lat
        return res

    return wrapper


def _sub_layout(lay, gidx, T, Hs, Ws):
    """H3 PackedLayout with the target video segment cut down to the selected tokens (true positions kept)."""
    va, vb, _ = next(s for s in lay.segments if s[2] == "video")
    if vb != lay.seq_len:
        raise RuntimeError(f"{LOG} H3 layout: the video segment is not last")
    n_sub = gidx.numel()
    new = copy.copy(lay)
    new.position_ids = torch.cat([lay.position_ids[:va], lay.position_ids[va:vb][gidx]], 0)
    keep = lay.img_pos < va
    new.img_pos = torch.cat([lay.img_pos[keep], torch.arange(va, va + n_sub)])
    new.img_update = torch.cat([lay.img_update[keep], torch.ones(n_sub, dtype=torch.bool)])
    new.seq_len = va + n_sub
    new.segments = [s for s in lay.segments if s[2] != "video"] + [(va, va + n_sub, "video")]
    sig = list(lay.signature)
    sig[1], sig[2], sig[3] = T, Hs, Ws
    new.signature = tuple(sig)
    return new


def _cell_index(tok_idx, h, w):
    """2x2 cell id per global token index (order t, h, w) and the total number of cells."""
    tt = tok_idx // (h * w)
    rem = tok_idx % (h * w)
    ci, cj = (rem // w) // 2, (rem % w) // 2
    ch, cw = (h + 1) // 2, (w + 1) // 2
    T = int(tt.max()) + 1 if tok_idx.numel() else 1
    return tt * (ch * cw) + ci * cw + cj, T * ch * cw


def _maybe_report(state, step, n):
    st = state.stats
    if step >= n - 1 and not st["printed"] and st["steps"] > 0:
        st["printed"] = True
        frac = st["computed"] / max(1, st["tokens"])
        e = st["err"]
        es = f"; forecast error mean {sum(e) / len(e):.3f}, max {max(e):.3f}" if e else ""
        kvs = ""
        if state.kv is not None:
            kvs = (f"; {state.o['context']}: {state.kv.injected} attention calls got the skipped tokens' context"
                   + (f", {state.kv.missed} did not match and ran without it" if state.kv.missed else "")
                   + f"; KV cache peak {state.kv.peak_bytes / 2 ** 20:.1f} MiB")
        wk = f"; {st['wakes']} global wakes" if st.get("wakes") else ""
        if state.kv is not None and state.kv.lr_err:
            le = state.kv.lr_err
            kvs += f"; rank-{state.kv.rank} cache rel. error mean {sum(le) / len(le):.3f}"
        rf = ""
        if state.refkv is not None and state.ref_steps:
            rf = (f"; references run on {sum(1 for c in state.ref_steps.values() if c)} of {len(state.ref_steps)} "
                  f"steps ({state.refkv.injected} attention calls used their cached keys / values)")
        ks = ""
        if state.estra is not None:
            es_ = state.estra.stats
            ks = f"; key-sparse attention on {es_.get('sparse', 0)} calls"
        print(f"{LOG} {st['sparse']} of {st['steps']} steps sparse; computed {100 * frac:.0f}% of the image tokens"
              f"{es}{kvs}{wk}{rf}{ks}")


def log_run(state):
    """End of a sampling run (OUTER_SAMPLE wrapper): the run log for comfy-compare (see runlog.py)."""
    st = state.stats
    if not state.log_tag or not st.get("steps"):
        return
    from .runlog import emit
    frac = st["computed"] / max(1, st["tokens"])
    e = st["err"]
    m = {"steps": st["steps"], "steps_sparse": st["sparse"], "tokens_computed_fraction": frac,
         "wakes": st.get("wakes", 0)}
    if e:
        m["forecast_err_mean"], m["forecast_err_max"] = sum(e) / len(e), max(e)
    if state.kv is not None:
        m["kv_injected"], m["kv_missed"] = state.kv.injected, state.kv.missed
        m["kv_peak_mib"] = state.kv.peak_bytes / 2 ** 20
        if state.kv.lr_err:
            m["kv_lowrank_err_mean"] = sum(state.kv.lr_err) / len(state.kv.lr_err)
    if state.refkv is not None and state.ref_steps:
        m["ref_steps_computed"] = sum(1 for c in state.ref_steps.values() if c)
        m["ref_steps"] = len(state.ref_steps)
    if state.estra is not None:
        m["key_sparse_calls"] = state.estra.stats.get("sparse", 0)
    msg = (f"{LOG} {st['sparse']} of {st['steps']} steps sparse; computed {100 * frac:.0f}% of the image tokens")
    settings = {k: v for k, v in state.o.items() if isinstance(v, (int, float, str, bool))}
    emit(state.log_tag, "CheckerboardSplatSampler", msg, metrics=m, compute_fraction=frac, settings=settings)


def patch_model(model, pattern="checkerboard", full_first=2, full_last=2, refresh_every=4, forecast=0.5,
                clamp_gamma=1.0, spatial_mix=0.5, sigma_r=0.5, radius=1, rescue_threshold=1.5,
                rescue_budget=0.05, max_error=0.0, freeze_tol=0.0, freeze_sigma=0.3, max_fraction=0.9,
                context="drop", pattern_lock=False, wake_factor=0.0, rescue_order="error", clamp=True,
                kv_rank=0, ref_refresh=0, key_density=0.0, key_min_tokens=4096, log_tag=""):
    opts = dict(pattern=pattern, full_first=int(full_first), full_last=int(full_last),
                refresh_every=int(refresh_every), forecast=float(forecast), clamp_gamma=float(clamp_gamma),
                spatial_mix=float(spatial_mix), sigma_r=float(sigma_r), sigma_s=1.0, radius=int(radius),
                rescue_threshold=float(rescue_threshold), rescue_budget=float(rescue_budget),
                max_error=float(max_error), freeze_tol=float(freeze_tol), freeze_sigma=float(freeze_sigma),
                max_fraction=float(max_fraction), context=str(context), pattern_lock=bool(pattern_lock),
                wake_factor=float(wake_factor), rescue_order=str(rescue_order), clamp=bool(clamp),
                kv_rank=int(kv_rank), ref_refresh=int(ref_refresh), key_density=float(key_density),
                key_min_tokens=int(key_min_tokens))
    fam = detect_family(model.model.diffusion_model)
    if fam is None:
        print(f"{LOG} {type(model.model.diffusion_model).__name__} is not supported (Qwen-Image 2.1, LTX-2, "
              f"MiniMax H3, Krea 2); the model is returned unchanged.")
        return model
    m = model.clone()
    state = CheckerState(opts)
    state.log_tag = str(log_tag or "")
    m.remove_wrappers_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, WRAPPER_KEY) \
        if hasattr(m, "remove_wrappers_with_key") else None
    m.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, WRAPPER_KEY, make_wrapper(state))
    if state.log_tag:
        from .runlog import attach_flush
        attach_flush(m, "zld_checkerboard", None, lambda: log_run(state))
    print(f"{LOG} {fam}: {pattern} pattern, full on the first {full_first} / last {full_last} steps"
          + (f" and every {refresh_every}" if refresh_every > 0 else "")
          + f"; context {context}" + ("; pattern locked" if pattern_lock else "")
          + (f"; rank-{kv_rank} context cache" if kv_rank > 0 and context in ("cached_kv", "pooled_kv") else "")
          + (f"; references every {ref_refresh} steps" if ref_refresh > 0 and fam == "h3" else "")
          + (f"; key-sparse attention at {key_density:.2f} density on sparse steps" if key_density > 0 else ""))
    if ref_refresh > 0 and fam != "h3":
        print(f"{LOG} reference_refresh applies to MiniMax H3 only (Qwen-Image 2.1 already caches its reference "
              f"tokens); ignored for {fam}.")
    return m
