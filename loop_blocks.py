# loop_blocks.py
#
# Training-free hidden-state refinement ("looped flow matching", arXiv 2608.29160).
#
#   Dense Token Loop: each selected transformer block is re-run on its own
#   output K times with a damped residual update,
#       Z(0) = h,  Z(r) = Z(r-1) + (lambda / K) * (Block(Z(r-1)) - Z(r-1)),  h' = Z(K)
#   (K = 1, lambda = 1 is the ordinary block). Blocks are looped one after the
#   other (layerwise). Only on the early part of sampling: progress i/(N-1) <= end.
#
#   Loop Guidance: v = v_base + g * (v_loop - v_base), two forwards per call.
#
#   Token budget (C-Looped-DiTs, arXiv 2612.23492, training-free reading):
#   the first round is dense (h1 = Z(1)); the remaining K-1 rounds run on a
#   compressed sequence. Image tokens are grouped into regions: an 8x8 grid
#   per frame, then the highest-complexity region is split 2x2 until the
#   budget M = token_budget * N is reached (the paper's greedy quadtree).
#   Each region becomes one token (average pooling, q_R = mean_i h1_i); the
#   paper's learned MLP terms F1..F4 have no training-free equivalent and are
#   left out. Decompression keeps the paper's skip from h1:
#       h_K,i = h1_i + (q_R^K - q_R^1)
#   Complexity: 'x0 entropy' = the paper's 8-bucket patch entropy, computed on
#   the previous step's x0 latent (all channels of the patch, globally
#   min-max scaled) instead of RGB pixels; 'loop change' = |h1 - h0| per token
#   (used on the first step and whenever the token grid is unknown).
#   Each region's RoPE / per-token arguments come from its centre token.
#   When the image grid can't be matched to the block's sequence (packed A/V
#   latents, tuple states) the budget keeps the top-M tokens and freezes the
#   rest at h1. Not given by the paper (ours): the region-to-token mapping on
#   latents, the centre-token RoPE, the frozen-token fallback.
#
#   Per-call depth (used by OptLoop and LoopHR): k_override (set by other ZLD nodes) runs this call with that
#   many loops regardless of the progress window; an OptLoop schedule {step: k} gives every step its own depth,
#   and k = 0 skips the model and reuses the last active step's velocity d = (x - denoised) / sigma of the same
#   stream (OptLoop, arXiv 2612.28420; see optloop.py).
#
#   Carry (Don't Restart the Loop, arXiv 2612.24815, vertical carry): the
#   loop at step k starts from where step k-1's loop ended instead of a cold
#   start,  Z(0) = h + alpha * D_prev,  D_prev = Z(K) - h of the same block
#   and model call at the previous step, then runs carry_loops rounds
#   (fewer than K). 'full' = alpha 1 (the paper's full reuse); 'adaptive'
#   is our analogue of three-state reuse: alpha_i = exp(-r_i / (2 mean r)),
#   r_i = |h_i - h_prev,i| / |h_prev,i|, so tokens whose input barely moved
#   keep the carry and fast-changing tokens start nearly cold. The paper
#   applies both rules at inference to models trained with cold starts.
#   Memory: stores the block input and the loop displacement per looped block
#   and model call.
#
# The block's own call signature is kept: the "state" is the block's first
# hidden-state argument (a tensor, or a tuple of tensors for LTX-2's A/V
# blocks); every other argument (time embedding, RoPE, masks, KV caches) is
# passed unchanged on every round.

import torch

import comfy.patcher_extension

LOG = "[ZLD]"
STATE_KEY = "zld_loop_state"
MIN_GRID_TOKENS = 64      # smallest image grid accepted when the sequence also holds other tokens
WRAPPER_KEY = "zld_loop_blocks"
SCHEDULE_KEY = "zld_optloop_schedule"

# (attribute path, how to count) in the order they run; the first ones found are used
BLOCK_PATHS = [
    ["double_blocks", "single_blocks"],     # Flux / Flux.2 / Klein
    ["joint_blocks"],                       # SD3
    ["transformer_blocks"],                 # Qwen-Image, LTX-2
    ["layers"],                             # MOSS
    ["blocks"],                             # MiniMax H3, Wan
    ["decoder.layers"],                     # ACE-Step
    ["model.layers"],                       # YuE 2
]


def find_blocks(dm):
    """[(path, index, module)] of the denoiser's main block list(s), in execution order."""
    for paths in BLOCK_PATHS:
        out = []
        for p in paths:
            try:
                ml = dm.get_submodule(p)
            except AttributeError:
                ml = None
            if isinstance(ml, torch.nn.ModuleList) and len(ml) > 0:
                out.extend((p, i, m) for i, m in enumerate(ml))
        if len(out) >= 2:
            return out
    return []


def parse_blocks(spec, n):
    """'auto' -> about 37.5%..87.5% of the depth (paper: 12-27 of 32); '12-27', '3,5,7-9' -> indices."""
    spec = (spec or "auto").strip().lower()
    if spec in ("auto", ""):
        a = int(round(n * 0.375))
        b = max(a, int(round(n * 0.875)) - 1)
        return list(range(a, min(b, n - 1) + 1))
    if spec == "all":
        return list(range(n))
    idx = set()
    for part in spec.replace(" ", "").split(","):
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            idx.update(range(int(a), int(b) + 1))
        else:
            idx.add(int(part))
    return sorted(i for i in idx if 0 <= i < n)


class LoopState:
    def __init__(self, k, lam, start, end, guidance, token_budget=1.0, complexity="x0 entropy",
                 carry="off", carry_loops=0):
        self.k, self.lam, self.start, self.end, self.g = int(k), float(lam), start, end, guidance
        self.budget = float(token_budget)
        self.complexity = complexity
        self.carry = carry
        self.carry_loops = int(carry_loops)
        self.active = False       # set per model call by the wrapper
        self.k_override = None    # per-call depth set by OptLoop / LoopHR
        self.schedule = None      # OptLoop: {"steps": n, "k": [k per step]}
        self.vcache = {}          # OptLoop: stream key -> last active velocity parts
        self.sched_stats = {"skip": 0, "run": 0}
        self.loop_calls = 0
        self.warned = False
        self.warned_budget = False
        # per model call
        self.call_seq = 0
        self.grid = None          # (offset-free image token grid info) set by the wrapper
        self.entropy = {}         # call_seq -> {"x0": previous step's x0, (pt, p): entropy grid}
        self.carry_store = {}     # (block id, call_seq) -> (h, D)
        self.last_sigma = None
        self.stats = {"carried": 0, "budget": 0, "tokens_in": 0, "tokens_loop": 0}

    def reset_run(self):
        self.entropy.clear()
        self.carry_store.clear()
        self.vcache.clear()


def _as_list(state):
    return list(state) if isinstance(state, (tuple, list)) else [state]


def _rebuild(like, items):
    if isinstance(like, tuple):
        return tuple(items)
    if isinstance(like, list):
        return list(items)
    return items[0]


def _split_out(out, state):
    """(new state, function(new_state) -> block output) or (None, None) if the output can't be matched."""
    st = _as_list(state)
    if isinstance(out, torch.Tensor):
        if len(st) == 1 and out.shape == st[0].shape:
            return out, lambda s: s
        return None, None
    if isinstance(out, (tuple, list)):
        o = list(out)
        if len(o) >= len(st) and all(isinstance(a, torch.Tensor) and a.shape == b.shape for a, b in zip(o, st)):
            if len(st) == 1 and not isinstance(state, (tuple, list)):
                return o[0], lambda s, o=o, t=type(out): t([s] + o[1:])
            return _rebuild(state, o[:len(st)]), lambda s, o=o, t=type(out): t(_as_list(s) + o[len(st):])
    return None, None


# ---------------------------------------------------------------- token budget helpers

class _SkipBudget(Exception):
    pass


def _tok_norm(a):
    return a.float().norm(dim=-1)                      # [B, L]


def _grid_candidates(x):
    """Possible image-token grids (gt, gh, gw) for the latent x."""
    if x.ndim == 4:
        _, _, H, W = x.shape
        T = 1
    elif x.ndim == 5:
        _, _, T, H, W = x.shape
    else:
        return []
    out = []
    for pt in ((1,) if T == 1 else (1, 2, 4)):
        for p in (2, 1, 4, 8, 16):
            if H % p == 0 and W % p == 0:
                gt = (T + pt - 1) // pt if pt > 1 else T
                out.append((gt, H // p, W // p, pt, p))
    return out


def _match_grid(st, L):
    """(offset, gt, gh, gw, pt, p) if L tokens contain the image grid (exactly, or at the end)."""
    for gt, gh, gw, pt, p in (st.grid or []):
        n = gt * gh * gw
        if n == L:
            return (0, gt, gh, gw, pt, p)
    for gt, gh, gw, pt, p in (st.grid or []):
        n = gt * gh * gw
        if MIN_GRID_TOKENS <= n < L:
            return (L - n, gt, gh, gw, pt, p)   # e.g. Flux single blocks: [text | image]
    return None


def latent_entropy_grid(x0, pt, p, bins=8):
    """8-bucket entropy per (pt x p x p) latent patch, all channels, global min-max scaling -> [gt, gh, gw]."""
    x = x0.float()
    if x.ndim == 4:
        x = x.unsqueeze(2)
    B, C, T, H, W = x.shape
    if pt > 1 and T % pt:
        x = torch.cat([x, x[:, :, -1:].expand(B, C, pt - T % pt, H, W)], 2)
        T = x.shape[2]
    lo, hi = x.amin(), x.amax()
    q = ((x - lo) / (hi - lo + 1e-8) * bins).clamp(0, bins - 1e-4).floor().long()
    q = q.reshape(B, C, T // pt, pt, H // p, p, W // p, p).permute(0, 2, 4, 6, 1, 3, 5, 7)
    q = q.reshape(B, T // pt, H // p, W // p, -1)
    oh = torch.nn.functional.one_hot(q, bins).float().mean(-2)          # [B, gt, gh, gw, bins]
    ent = -(oh * (oh + 1e-12).log()).sum(-1)
    return ent.mean(0)                                                  # [gt, gh, gw]


def quadtree_regions(score, budget_tokens, base=8):
    """Greedy quadtree on each frame (paper 3.3): start from a base x base grid, split the
    highest-scoring splittable region 2x2 until the token budget is reached.
    score: [gt, gh, gw]. Returns a list of (t, y0, y1, x0, x1)."""
    gt, gh, gw = score.shape
    import heapq
    def cuts(n, k):
        k = min(k, n)
        return [round(i * n / k) for i in range(k + 1)]
    ys, xs = cuts(gh, base), cuts(gw, base)
    heap, final = [], []
    for t in range(gt):
        for a in range(len(ys) - 1):
            for b in range(len(xs) - 1):
                r = (t, ys[a], ys[a + 1], xs[b], xs[b + 1])
                heapq.heappush(heap, (-float(score[t, r[1]:r[2], r[3]:r[4]].mean()), r))
    count = len(heap)
    while heap and count + 3 <= budget_tokens:
        s, r = heapq.heappop(heap)
        t, y0, y1, x0, x1 = r
        if y1 - y0 < 2 and x1 - x0 < 2:
            final.append(r)
            continue
        ym = (y0 + y1) // 2 if y1 - y0 >= 2 else y1
        xm = (x0 + x1) // 2 if x1 - x0 >= 2 else x1
        kids = [(t, a0, a1, b0, b1) for a0, a1 in ((y0, ym), (ym, y1)) for b0, b1 in ((x0, xm), (xm, x1))
                if a1 > a0 and b1 > b0]
        count += len(kids) - 1
        for k in kids:
            heapq.heappush(heap, (-float(score[t, k[1]:k[2], k[3]:k[4]].mean()), k))
    final.extend(r for _, r in heap)
    return final


def build_groups(st, h0, h1, L, prefix_keep=0):
    """Region assignment for the compressed rounds.
    Returns (group_of_token [L] long (-1 = frozen at h1), n_groups, centre index per group [G])."""
    dev = h1.device
    change = (h1.float() - h0.float()).norm(dim=-1).mean(0)            # [L]
    M = max(1, int(round(st.budget * L)))
    g = _match_grid(st, L)
    if g is not None:
        off, gt, gh, gw, pt, p = g
        n = gt * gh * gw
        score = None
        if st.complexity == "x0 entropy":
            ent = st.entropy.get(st.call_seq)
            if ent is not None:
                kk = (pt, p)
                if kk not in ent:
                    try:
                        ent[kk] = latent_entropy_grid(ent["x0"], pt, p).cpu()
                    except Exception:
                        ent[kk] = None
                e = ent[kk]
                if e is not None and tuple(e.shape) == (gt, gh, gw):
                    score = e
        if score is None:
            score = change[off:off + n].reshape(gt, gh, gw).cpu()
        img_budget = max(1, M - off)
        regions = quadtree_regions(score.float().cpu(), img_budget)
        # keep regions in sequence order (causal / prefix-cached models care about order)
        regions.sort(key=lambda r: (r[0], (r[1] + r[2]) // 2 * 1_000_000 + r[3]))
        grp = torch.empty(L, dtype=torch.long)
        grp[:off] = torch.arange(off)                                   # text tokens stay single
        centres = list(range(off))
        idx = torch.arange(n).reshape(gt, gh, gw)
        for gi, (t, y0, y1, x0, x1) in enumerate(regions):
            cell = idx[t, y0:y1, x0:x1]
            grp[off + cell.flatten()] = off + gi
            centres.append(off + int(cell[(y1 - y0) // 2, (x1 - x0) // 2]))
        return grp.to(dev), off + len(regions), torch.tensor(centres, device=dev)
    # no grid: keep any prefix (e.g. Qwen-Image 2.1's prefix_len) plus the top-M changing tokens,
    # freeze the rest at h1
    pk = min(int(prefix_keep), L)
    rest = change[pk:]
    top = rest.topk(max(1, min(M - pk, rest.numel()))).indices + pk if rest.numel() else rest.long()
    top = torch.cat([torch.arange(pk, device=change.device), top]).sort().values
    grp = torch.full((L,), -1, dtype=torch.long, device=dev)
    grp[top] = torch.arange(top.numel(), device=dev)
    return grp, top.numel(), top


def _pool(h, grp, G):
    B, L, C = h.shape
    keep = grp >= 0
    out = torch.zeros(B, G, C, device=h.device, dtype=torch.float32)
    cnt = torch.zeros(G, device=h.device, dtype=torch.float32)
    out.index_add_(1, grp[keep], h[:, keep].float())
    cnt.index_add_(0, grp[keep], torch.ones(int(keep.sum()), device=h.device))
    return (out / cnt.clamp_min(1)[None, :, None]).to(h.dtype)


def _gather_tree(obj, idx, L, state):
    """Gather every tensor axis of length L (sequence-aligned RoPE, masks, per-token modulation)."""
    if obj is state:
        return obj
    if isinstance(obj, torch.Tensor):
        if obj.ndim == 0:
            return obj
        out = obj
        for d in range(obj.ndim):
            if out.shape[d] == L and (d > 0 or obj.ndim <= 2):
                out = out.index_select(d, idx.to(out.device))
        return out
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, int) and obj == L:
        return int(idx.numel())          # sequence-length arguments (e.g. prefix_len of a prefix-only call)
    if isinstance(obj, tuple):
        return tuple(_gather_tree(o, idx, L, state) for o in obj)
    if isinstance(obj, list):
        return [_gather_tree(o, idx, L, state) for o in obj]
    return obj


def make_looped_forward(block, state_obj):
    cls_forward = type(block).forward

    def forward(*args, **kwargs):
        st = state_obj
        kk = st.k_override if st.k_override is not None else st.k
        if not st.active or kk <= 1 and st.lam == 1.0:
            return cls_forward(block, *args, **kwargs)
        # locate the hidden-state argument
        if args:
            key, h = 0, args[0]
        else:
            key = next((k for k in ("hidden_states", "x") if k in kwargs), None)
            if key is None:
                return cls_forward(block, *args, **kwargs)
            h = kwargs[key]

        def call(z):
            if key == 0:
                return cls_forward(block, z, *args[1:], **kwargs)
            kw = dict(kwargs)
            kw[key] = z
            return cls_forward(block, *args, **kw)

        eta = st.lam / max(1, kk)
        k_run = max(1, kk)
        z = h
        hl = _as_list(h)
        ckey = (id(block), st.call_seq)
        if st.carry != "off":
            prev = st.carry_store.get(ckey)
            if prev is not None and len(prev[0]) == len(hl) and all(
                    a.shape == b.shape for a, b in zip(prev[0], hl)):
                zl = []
                for a, hp, d in zip(hl, prev[0], prev[1]):
                    if st.carry == "adaptive" and a.ndim == 3:
                        r = (a.float() - hp.float()).norm(dim=-1) / (_tok_norm(hp) + 1e-6)
                        alpha = torch.exp(-r / (2 * r.mean().clamp_min(1e-8)))[..., None]
                        zl.append(a + (alpha * d.float()).to(a.dtype))
                    else:
                        zl.append(a + d.to(a.dtype))
                z = _rebuild(h, zl)
                if st.carry_loops > 0:
                    k_run = st.carry_loops
                st.stats["carried"] += 1

        def step(zz, fn):
            z_in = _rebuild(zz, [a.clone() for a in _as_list(zz)])
            out = fn(z_in)
            new, pack = _split_out(out, zz)
            if new is None:
                return None, out, None
            return _rebuild(zz, [a + eta * (b - a) for a, b in zip(_as_list(zz), _as_list(new))]), out, pack

        # round 1 (always dense)
        z0 = z
        z, out, pack = step(z, call)
        if z is None:
            if not st.warned:
                print(f"{LOG}[LoopBlocks] {type(block).__name__}: could not match the block output to its input; "
                      f"this block runs normally.")
                st.warned = True
            return out

        rest = k_run - 1
        if rest > 0 and st.budget < 1.0 and isinstance(z, torch.Tensor) and z.ndim == 3:
            try:
                L = z.shape[1]
                ints = [a for a in list(args[1:]) + list(kwargs.values())
                        if isinstance(a, int) and not isinstance(a, bool)]
                if L in ints:      # a prefix-only call (e.g. Qwen-Image 2.1's cached text/reference prefix)
                    raise _SkipBudget()
                pk = max([a for a in ints if 0 < a < L] or [0])
                grp, G, centres = build_groups(st, _as_list(z0)[0], z, L, pk)
                q1 = _pool(z, grp, G)
                cargs = _gather_tree(args, centres, L, h)
                ckw = {kk: _gather_tree(v, centres, L, h) for kk, v in kwargs.items()}

                def ccall(qq):
                    if key == 0:
                        return cls_forward(block, qq, *cargs[1:], **ckw)
                    kw2 = dict(ckw)
                    kw2[key] = qq
                    return cls_forward(block, *cargs, **kw2)

                q = q1
                for _ in range(rest):
                    q, o2, _p = step(q, ccall)
                    if q is None:
                        raise RuntimeError("compressed output did not match")
                dq = (q - q1)
                keep = grp >= 0
                zk = z.clone()
                zk[:, keep] = z[:, keep] + dq[:, grp[keep]]
                z = zk
                rest = 0
                st.stats["budget"] += 1
                st.stats["tokens_in"] += L
                st.stats["tokens_loop"] += G
            except _SkipBudget:
                pass
            except Exception as e:  # model-specific argument layouts: fall back to dense rounds
                if not st.warned_budget:
                    print(f"{LOG}[LoopBlocks] token_budget not usable on {type(block).__name__} ({e}); "
                          f"looping all tokens on this block.")
                    st.warned_budget = True
        elif rest > 0 and st.budget < 1.0 and not st.warned_budget:
            print(f"{LOG}[LoopBlocks] token_budget needs a single [B, L, C] hidden state; "
                  f"{type(block).__name__} loops all tokens.")
            st.warned_budget = True
        for _ in range(rest):
            z, out, _p = step(z, call)
            if z is None:
                return out
        if st.carry != "off":
            st.carry_store[ckey] = ([a.detach() for a in hl],
                                    [(b - a).detach() for a, b in zip(hl, _as_list(z))])
        st.loop_calls += 1
        return pack(z)

    return forward


def _progress(to, timestep):
    sig = to.get("sample_sigmas", None)
    if sig is None:
        return 0.0
    s = float(timestep.flatten()[0]) if isinstance(timestep, torch.Tensor) else float(timestep)
    ss = sig.flatten().float().cpu()
    n = ss.numel() - 1
    if n <= 1:
        return 0.0
    i = 0
    for j in range(n):
        if float(ss[j]) >= s - 1e-5:
            i = j
        else:
            break
    return i / (n - 1)


def make_wrapper(st, prev=None):
    def wrapper(apply_model, args):
        x, t, c = args["input"], args["timestep"], args["c"]
        to = c.get("transformer_options", {})
        p = _progress(to, t)
        s = float(t.flatten()[0]) if isinstance(t, torch.Tensor) else float(t)
        if st.last_sigma is None or s > st.last_sigma + 1e-6:
            st.reset_run()                 # a new sampling run
        if st.last_sigma is None or abs(s - st.last_sigma) > 1e-6:
            st.call_seq = 0                # a new step
        else:
            st.call_seq += 1               # another model call within the same step
        st.last_sigma = s
        st.grid = _grid_candidates(x) if st.budget < 1.0 else None

        def run(on):
            st.active = on
            try:
                if prev is not None:
                    return prev(apply_model, args)
                return apply_model(x, t, **c)
            finally:
                st.active = False

        sched = to.get(SCHEDULE_KEY) or st.schedule
        if sched is not None:
            from .guidance_utils import schedule_position
            i, n, on = schedule_position(t, {"transformer_options": to})
            if i is not None and n == sched["steps"]:
                a = int(sched["k"][i])
                key = tuple(to.get("cond_or_uncond", ()) or ()) + tuple(str(u) for u in (to.get("uuids", ()) or ())) \
                    + (tuple(x.shape),)
                if a == 0 and key in st.vcache and on:
                    st.sched_stats["skip"] += 1
                    return x - s * st.vcache[key].to(x)
                st.k_override = max(1, a)
                try:
                    out = run(True)
                finally:
                    st.k_override = None
                if on:
                    st.vcache[key] = ((x - out) / max(s, 1e-8)).detach()
                    st.sched_stats["run"] += 1
                return out
        if st.k_override is not None:
            return run(True)
        inside = st.start - 1e-9 <= p <= st.end + 1e-9
        if not inside:
            return run(False)
        if st.g == 1.0:
            out = run(True)
        else:
            base = run(False)
            loop = run(True)
            out = base + st.g * (loop - base)
        if st.budget < 1.0 and st.complexity == "x0 entropy" and st.grid:
            # apply_model returns x0; its patch entropy groups tokens at the next step
            st.entropy[st.call_seq] = {"x0": out.detach()}
        return out
    return wrapper


def apply_loop(model, blocks, k, lam, start, end, guidance, token_budget=1.0, complexity="x0 entropy",
               carry="off", carry_loops=0):
    m = model.clone()
    dm = m.model.diffusion_model
    found = find_blocks(dm)
    if not found:
        raise ValueError("LoopBlocks: could not find this model's transformer block list.")
    sel = parse_blocks(blocks, len(found))
    st = LoopState(k, lam, start, end, guidance, token_budget, complexity, carry, carry_loops)
    for gi in sel:
        path, i, mod = found[gi]
        m.add_object_patch(f"diffusion_model.{path}.{i}.forward", make_looped_forward(mod, st))
    prev = m.model_options.get("model_function_wrapper", None)
    m.set_model_unet_function_wrapper(make_wrapper(st, prev))
    to = dict(m.model_options.get("transformer_options", {}))
    to[STATE_KEY] = st
    m.model_options["transformer_options"] = to
    print(f"{LOG}[LoopBlocks] looping blocks {sel[0] if sel else '-'}..{sel[-1] if sel else '-'} of {len(found)} "
          f"x{k} (lambda {lam}) for progress {start:.2f}-{end:.2f}"
          + (f", loop guidance {guidance}" if guidance != 1.0 else "")
          + (f", token budget {token_budget:.2f} ({complexity})" if token_budget < 1.0 else "")
          + (f", carry {carry}" + (f" ({carry_loops} loops)" if carry_loops else "") if carry != "off" else ""))
    return m
