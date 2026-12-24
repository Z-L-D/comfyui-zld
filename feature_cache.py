# feature_cache.py
#
# Grouped Residual Cache: a model-agnostic, LiteCa-style block cache.
#
# LiteCa (arXiv 2612.06318) caches the transformer's block outputs at "anchor"
# steps and forecasts them on the steps between (TaylorSeer / HiCache host). Its
# point is memory: instead of one cache per module it keeps one summed residual
# cache plus K low-rank components (from an SVD of the AdaLN gate trajectories),
# and at each anchor it refits K coefficients lambda (test-time correction) so the
# forecast matches the real update. The paper reports 95-98% less cache memory than
# TaylorSeer at the same speed-up, MiniMax H3 included.
#
# This version works on any model whose blocks go through ComfyUI's
# patches_replace["dit"] (MOSS, Qwen-Image 2.1, FIBO 2, LTX-2, MiniMax H3, Flux
# family) and, through an object patch, on models whose blocks map a hidden-state
# tensor to a tensor of the same shape (ACE-Step 1.5). It has no access to the
# model's gates, so the K low-rank components become G contiguous block groups:
#
#   anchor step a      every block runs; per group g the residual
#                      R_g(a) = group output - group input is stored (per stream)
#   skip step t        the group's first block returns  input + forecast_g(t)
#                      and the rest of the group passes its input through
#   forecast_g(t)      order 0:  R_g(a)
#                      order 1:  R_g(a) + lambda_g * D_g * (sigma_t - sigma_a),
#                                D_g = (R_g(a) - R_g(p)) / (sigma_a - sigma_p)
#   lambda_g           refit at each anchor (when two earlier anchors exist): the
#                      value that would have made the previous forecast hit the
#                      real R_g(a), least squares in hidden space (LiteCa fits it
#                      through the readout Jacobian), clipped to [0, lambda_max].
#                      lambda = 0 is plain residual caching, 1 is plain Taylor.
#
# Memory: 2 residuals per group per stream (G = 4 on a 50-block H3 is 8 hidden
# states, against 100 for a per-module first-order cache). The embedder and the
# final layer always run on the current input, so the step's timestep and text
# conditioning still reach the output on skip steps.

import inspect
import sys

import torch

import comfy.patcher_extension

from .loop_blocks import BLOCK_PATHS, find_blocks

LOG = "[ZLD][ResidualCache]"


def _flat(v):
    if isinstance(v, (tuple, list)):
        return list(v)
    return [v]


def _rebuild(like, items):
    if isinstance(like, tuple):
        return tuple(items)
    if isinstance(like, list):
        return list(items)
    return items[0]


def _shape_key(ts):
    return tuple(tuple(t.shape) for t in ts)


def partition_groups(segments, groups):
    """Contiguous block groups that never straddle two block lists (Flux double / single blocks).

    segments: block counts of the consecutive block lists. Each list gets at least one group; the rest are
    handed out in proportion to list length. Returns [(first, last)] global block indices.
    (Idea from MisterChief95/sd-forge-liteca, the Forge Neo port of this node.)"""
    n = sum(segments)
    G = max(len(segments), min(int(groups), n))
    alloc = [1] * len(segments)
    for _ in range(G - len(segments)):
        cand = [i for i in range(len(segments)) if alloc[i] < segments[i]]
        if not cand:
            break
        best = max(cand, key=lambda i: G * segments[i] / n - alloc[i])
        alloc[best] += 1
    out, start = [], 0
    for L, g in zip(segments, alloc):
        b = [start + round(k * L / g) for k in range(g + 1)]
        out.extend((b[k], b[k + 1] - 1) for k in range(g))
        start += L
    return out


class CacheState:
    def __init__(self, n_blocks, groups=4, interval=3, warmup=3, final=1, order=1, calibrate=True,
                 lambda_max=1.5, log_tag="", segments=None, pace_anchors=None):
        self.log_tag = str(log_tag or "")
        self.pace = pace_anchors
        self.n = int(n_blocks)
        ranges = partition_groups(segments or [self.n], groups)
        self.gstart, self.gend, self.group_of = {}, {}, {}
        for g, (a, b) in enumerate(ranges):
            self.gstart[g], self.gend[g] = a, b
            for j in range(a, b + 1):
                self.group_of[j] = g
        self.G = len(ranges)
        self.interval = max(1, int(interval))
        self.warmup = max(1, int(warmup))
        self.final = max(0, int(final))
        self.order = int(order)
        self.calibrate = bool(calibrate)
        self.lambda_max = float(lambda_max)
        self.cur = None
        self.okeys = {}      # block -> output keys of the replace dict ("img", "txt")
        self.otype = {}      # block -> (tuple type, length) for object-patched blocks that return tuples
        self.reset()

    def reset(self):
        self.sched = None
        self.hist = {}       # stream key -> {g: [(sigma, [R tensors]) newest last, at most 2]}
        self.lam = {}        # stream key -> {g: lambda}
        self.last_step = {}  # stream key -> last step index seen
        self.bad_groups = set()
        self.stats = {"anchor": 0, "skip": 0, "lam": [], "peak": 0, "printed": False, "orig_calls": 0}

    # -- per model call ------------------------------------------------------------
    @torch.compiler.disable
    def begin(self, to, sigma_t, shape=()):
        ss = to.get("sample_sigmas")
        sigma = float(sigma_t.flatten()[0]) if torch.is_tensor(sigma_t) else float(sigma_t)
        # the latent shape is part of the stream key: a second pass at another size never reuses this history
        key = tuple(to.get("cond_or_uncond", ()) or ()) + tuple(str(u) for u in (to.get("uuids", ()) or ())) + (tuple(shape),)
        if ss is None or sigma <= 0:
            self.cur = None
            return
        ss = ss.flatten().float().cpu()
        if self.sched is None or self.sched.shape != ss.shape or not torch.allclose(self.sched, ss):
            self.reset()
            self.sched = ss
        n = ss.numel() - 1
        i = int(torch.argmin((ss[:-1] - sigma).abs()))
        if i < self.last_step.get(key, -1):
            self.reset()
            self.sched = ss
        self.last_step[key] = i
        h = self.hist.get(key + (0,), {})
        have = all(len(h.get(g, [])) > 0 for g in range(self.G))
        anchor = self.is_anchor(i, n) or not have
        self.cur = {"key": key, "base": key, "step": i, "n": n, "sigma": sigma, "anchor": anchor, "inp": {}, "pass": -1}
        self.stats["anchor" if anchor else "skip"] += 1

    @torch.compiler.disable
    def enter_block(self, j):
        """Called on every block entry; a pass over the block list starts at block 0."""
        cur = self.cur
        if j == 0:
            cur["pass"] += 1
            cur["key"] = cur["base"] + (cur["pass"],)
            if not cur["anchor"] and any(len(self.hist.get(cur["key"], {}).get(g, [])) == 0 for g in range(self.G)):
                # a pass this stream has no history for (YuE 2 chunk count changed): run it
                cur["pass_full"] = True
            else:
                cur["pass_full"] = False
        return cur["anchor"] or cur.get("pass_full", False)

    def is_anchor(self, i, n):
        if self.pace is not None:
            # PACE anchor table (arXiv 2612.29356): the full steps are fixed offline; warm-up / interval unused
            from .pace import anchors_for
            return i in anchors_for(self.pace, n) or i >= n - 1 or i == 0
        if i < self.warmup or i >= n - self.final:
            return True
        return (i - self.warmup) % self.interval == 0

    @torch.compiler.disable
    def end(self):
        cur = self.cur
        self.cur = None
        if cur is not None and cur["step"] >= cur["n"] - 1 and not self.stats["printed"]:
            self.report()

    # -- residual history ------------------------------------------------------------
    @torch.compiler.disable
    def record(self, key, g, sigma, R):
        h = self.hist.setdefault(key, {}).setdefault(g, [])
        if self.calibrate and self.order >= 1 and len(h) >= 2:
            (s_pp, R_pp), (s_p, R_p) = h[-2], h[-1]
            ds = s_p - s_pp
            if abs(ds) > 1e-8:
                num = den = 0.0
                for a, p, pp in zip(R, R_p, R_pp):
                    u = (p.float() - pp.float()) / ds * (sigma - s_p)
                    y = a.float() - p.float()
                    num += float((u * y).sum())
                    den += float((u * u).sum())
                if den > 0:
                    lam = min(max(num / den, 0.0), self.lambda_max)
                    self.lam.setdefault(key, {})[g] = lam
                    if len(self.stats["lam"]) < 4096:
                        self.stats["lam"].append(lam)
        h.append((sigma, [r.detach() for r in R]))
        keep = 2 if self.order >= 1 else 1
        del h[:-keep]
        self.stats["peak"] = max(self.stats["peak"], self.nbytes())

    @torch.compiler.disable
    def forecast(self, key, g, sigma, like):
        h = self.hist.get(key, {}).get(g, [])
        if not h:
            return None
        s_a, R_a = h[-1]
        if _shape_key(R_a) != _shape_key(like):
            return None
        if self.order < 1 or len(h) < 2:
            return R_a
        s_p, R_p = h[-2]
        ds = s_a - s_p
        if abs(ds) < 1e-8:
            return R_a
        lam = self.lam.get(key, {}).get(g, 1.0)
        f = lam * (sigma - s_a) / ds
        return [(a.float() + f * (a.float() - p.float())).to(a.dtype) for a, p in zip(R_a, R_p)]

    def nbytes(self):
        tot = 0
        for hk in self.hist.values():
            for lst in hk.values():
                for _, R in lst:
                    tot += sum(t.numel() * t.element_size() for t in R)
        return tot

    def report(self):
        st = self.stats
        st["printed"] = True
        tot = st["anchor"] + st["skip"]
        lam = st["lam"]
        ls = f"; fitted lambda mean {sum(lam) / len(lam):.2f} (min {min(lam):.2f}, max {max(lam):.2f})" if lam else ""
        bad = f"; groups {sorted(self.bad_groups)} could not be cached (shape change) and always ran" if self.bad_groups else ""
        msg = (f"{LOG} {st['skip']} of {tot} model calls skipped the blocks ({self.G} groups, order {self.order})"
               f"{ls}; cache peak {st['peak'] / 2 ** 20:.1f} MiB{bad}")
        print(msg)
        return msg

    def log_run(self):
        """End of a sampling run (OUTER_SAMPLE wrapper): write the run log with the complete counts."""
        st = self.stats
        tot = st["anchor"] + st["skip"]
        if not self.log_tag or not tot:
            return
        from .runlog import emit
        lam = st["lam"]
        msg = (f"{LOG} {st['skip']} of {tot} model calls skipped the blocks ({self.G} groups, order {self.order}); "
               f"cache peak {st['peak'] / 2 ** 20:.1f} MiB")
        m = {"calls_full": st["anchor"], "calls_skipped": st["skip"], "cache_peak_mib": st["peak"] / 2 ** 20,
             "groups_uncacheable": len(self.bad_groups)}
        if lam:
            m["lambda_mean"], m["lambda_min"], m["lambda_max"] = sum(lam) / len(lam), min(lam), max(lam)
        emit(self.log_tag, "GroupedResidualCache", msg, metrics=m, compute_fraction=st["anchor"] / tot,
             settings={"groups": self.G, "interval": self.interval, "warmup": self.warmup, "final": self.final,
                       "order": self.order, "calibrate": self.calibrate, "lambda_max": self.lambda_max})


# ----------------------------------------------------------------------------
# block hooks
# ----------------------------------------------------------------------------

def _state_of(d, keys):
    """Flatten the hidden-state entries of a block-replace dict ("img", and "txt" when the block returns it)."""
    items, struct = [], []
    for k in keys:
        v = d.get(k)
        if v is None:
            continue
        f = _flat(v)
        struct.append((k, v, len(f)))
        items.extend(f)
    return items, struct


def _unflatten(items, struct):
    out, o = {}, 0
    for k, like, n in struct:
        out[k] = _rebuild(like, items[o:o + n])
        o += n
    return out


def make_replace(st, j, inner=None):
    g = st.group_of[j]
    first, last = (j == st.gstart[g]), (j == st.gend[g])

    def blk(args, extra):
        # an earlier replace patch on this block (another node) runs in place of the plain block
        orig = (lambda a: inner(a, extra)) if inner is not None else extra["original_block"]
        cur = st.cur
        if cur is None:
            return orig(args)
        full = st.enter_block(j)
        if g in st.bad_groups:
            st.stats["orig_calls"] += 1
            return orig(args)
        if full:
            if first:
                ins, _ = _state_of(args, ("img", "txt"))
                cur["inp"][g] = [t.detach().clone() for t in ins]
            st.stats["orig_calls"] += 1
            out = orig(args)
            keys = tuple(k for k in ("img", "txt") if k in out)
            st.okeys[j] = keys
            if last and g in cur["inp"]:
                outs, _ = _state_of(out, keys)
                ins = cur["inp"].pop(g)
                if _shape_key(outs) != _shape_key(ins):
                    if g not in st.bad_groups:
                        print(f"{LOG} group {g}: the block output does not match the group input; it always runs.")
                    st.bad_groups.add(g)
                else:
                    st.record(cur["key"], g, cur["sigma"], [o.detach().float().to(o.dtype) - i_ for o, i_ in zip(outs, ins)])
            return out
        # skip step
        keys = st.okeys.get(j, ("img",))
        ins, struct = _state_of(args, keys)
        if first:
            r = st.forecast(cur["key"], g, cur["sigma"], ins)
            if r is None:
                st.stats["orig_calls"] += 1
                return orig(args)
            ins = [a + b.to(a.dtype) for a, b in zip(ins, r)]
        return _unflatten(ins, struct)
    return blk


def make_object_forward(block, st, j):
    """Fallback for block lists that bypass patches_replace: the block maps a hidden-state tensor (first argument,
    or hidden_states= / x=) to a tensor of the same shape."""
    cls_forward = type(block).forward
    g = st.group_of[j]
    first, last = (j == st.gstart[g]), (j == st.gend[g])

    def forward(*args, **kwargs):
        cur = st.cur
        if cur is None:
            return cls_forward(block, *args, **kwargs)
        full = st.enter_block(j)
        if g in st.bad_groups:
            return cls_forward(block, *args, **kwargs)
        if args:
            h, put = args[0], None
        else:
            kk = next((k for k in ("hidden_states", "x") if k in kwargs), None)
            if kk is None:
                st.bad_groups.add(g)
                return cls_forward(block, *args, **kwargs)
            h = kwargs[kk]
        if not torch.is_tensor(h):
            st.bad_groups.add(g)
            return cls_forward(block, *args, **kwargs)
        if full:
            if first:
                cur["inp"][g] = h.detach().clone()
            st.stats["orig_calls"] += 1
            out = cls_forward(block, *args, **kwargs)
            # a tensor like the input, or a tuple whose first item is (LLM layers: (state, present_kv))
            o0 = out[0] if isinstance(out, (tuple, list)) and len(out) > 0 else out
            if not torch.is_tensor(o0) or o0.shape != h.shape:
                if g not in st.bad_groups:
                    print(f"{LOG} group {g}: {type(block).__name__} does not return a tensor like its input; it always runs.")
                st.bad_groups.add(g)
                return out
            st.otype[j] = (type(out), len(out)) if isinstance(out, (tuple, list)) else None
            if last and g in cur["inp"]:
                st.record(cur["key"], g, cur["sigma"], [o0.detach() - cur["inp"].pop(g)])
            return out
        if first:
            r = st.forecast(cur["key"], g, cur["sigma"], [h])
            if r is None:
                st.stats["orig_calls"] += 1
                return cls_forward(block, *args, **kwargs)
            h = h + r[0].to(h.dtype)
        ot = st.otype.get(j)
        if ot is None:
            return h
        # the extra outputs (a KV-cache entry) are not produced on skipped blocks
        return ot[0]([h] + [None] * (ot[1] - 1))
    return forward


def make_wrapper(st, prev=None):
    def wrapper(apply_model, args):
        x, t, c = args["input"], args["timestep"], args["c"]
        st.begin(c.get("transformer_options", {}), t, getattr(x, "shape", ()))
        try:
            if prev is not None:
                return prev(apply_model, args)
            return apply_model(x, t, **c)
        finally:
            st.end()
    return wrapper


def _uses_replace(dm):
    try:
        src = inspect.getsource(sys.modules[type(dm).__module__])
    except Exception:
        return False
    return "patches_replace" in src


def _kind_of(path):
    if path == "double_blocks":
        return ("double_block",)
    if path == "single_blocks":
        return ("single_block",)
    return ("double_block", "single_block")


def apply_cache(model, groups=4, interval=3, warmup=3, final=1, order=1, calibrate=True, lambda_max=1.5, log_tag="",
                pace_anchors=None, state_cls=CacheState):
    m = model.clone()
    dm = m.model.diffusion_model
    found = find_blocks(dm)
    if not found:
        print(f"{LOG} {type(dm).__name__}: no transformer block list found; the model is returned unchanged.")
        return model
    segs = []
    for path, i, mod in found:
        if segs and segs[-1][0] == path:
            segs[-1][1] += 1
        else:
            segs.append([path, 1])
    if any("nunchaku" in type(mod).__module__.lower() or "svdq" in type(mod).__name__.lower() for _, _, mod in found[:2]):
        print(f"{LOG} {type(dm).__name__}: Nunchaku / SVDQ blocks are not supported; the model is returned unchanged.")
        return model
    st = state_cls(len(found), groups, interval, warmup, final, order, calibrate, lambda_max, log_tag,
                    segments=[c for _, c in segs], pace_anchors=pace_anchors)
    if _uses_replace(dm):
        # replace-patch index per kind: lists named double_blocks / single_blocks count separately
        existing = m.model_options.get("transformer_options", {}).get("patches_replace", {}).get("dit", {})
        for j, (path, i, mod) in enumerate(found):
            for kind in _kind_of(path):
                m.set_model_patch_replace(make_replace(st, j, existing.get((kind, i))), "dit", kind, i)
        how = "block replace patches"
    else:
        for j, (path, i, mod) in enumerate(found):
            m.add_object_patch(f"diffusion_model.{path}.{i}.forward", make_object_forward(mod, st, j))
        how = "block forward patches"
    prev = m.model_options.get("model_function_wrapper", None)
    m.set_model_unet_function_wrapper(make_wrapper(st, prev))
    if st.log_tag:
        from .runlog import attach_flush
        attach_flush(m, "zld_liteca", None, st.log_run)
    sched = (f"PACE anchors {pace_anchors['anchors']} of {pace_anchors['steps']} steps" if pace_anchors is not None else
             f"anchors on the first {st.warmup} / last {st.final} steps and every {st.interval}")
    print(f"{LOG} {type(dm).__name__}: {len(found)} blocks in {st.G} groups ({how}); {sched}; order {order}"
          + (", lambda refit at anchors" if calibrate and order >= 1 else ""))
    return m
