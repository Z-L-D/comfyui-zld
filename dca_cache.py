# dca_cache.py
#
# DCA2 Cache: direction-corrected adaptive caching, also called Corrected Cache Reuse (DCA^2, arXiv 2612.46222).
#
# Mechanism from the paper and the public repository Direction-Corrected-Adaptive-Cache. The repository has no licence, so
# this is a reimplementation for ComfyUI and no code is copied.
#
#   full step      every block runs; the raw output of each block's attention and feed-forward module is kept
#   gate           block 0 runs on every step. Before it does, its output is also predicted from its own features of the
#                  last full step (never corrected, not refreshed by reused steps, so drift adds up until it is noticed)
#                  under this step's modulation; score = rms(real change - predicted change) / rms(real change) * sigma,
#                  on 64 random tokens. score >= threshold: full step. The first stream (cond or uncond) to arrive
#                  decides for all streams of the step.
#   reused step    the blocks between the first and the last replay their kept module outputs, but with this step's own
#                  norms, scales and gates; the last block runs for real
#   correction     when a full step replaces a kept feature x by a new one y, the drift e = y - x is fitted per channel
#                  over the tokens, e ~ beta * x + bias, with a ridge term; what gets stored is
#                  y + strength * (beta * y + bias), i.e. the feature moved ahead along the direction it has been
#                  drifting. The step's own output is not touched.
#
# Defaults are the paper's: threshold 0.1 (quality) or 0.2 (fast; on MiniMax H3 1.39x and 1.94x, but on FLUX.1-dev 0.2
# costs visible quality), strength 0.75, ridge 0.3 x the mean channel variance, steps 0-3 and the last one always full,
# correction from step 4 on.
#
# Ours (not in the source): which modules to keep on models it does not cover (KEEP below); models whose blocks have no
# separate attention / feed-forward modules (MOSS, ACE-Step, YuE 2) keep one residual per block instead, which has no
# fresh modulation; the 64 gate tokens are drawn from the second half of the sequence, where the packed models hold
# their picture or video tokens; max_reuse, an optional cap on reused steps in a row;
# drawing new gate tokens every step (the paper keeps one set for the whole run: tokens = "fixed (paper)"); keeping the features in system RAM.

import torch

from .block_hooks import StepClock, hook_blocks, make_out, read_out, read_state, wrap_calls, write_state

LOG = "[ZLD][DCA2]"
KEEP = ("attn", "self_attn", "cross_attn", "attention", "cross_attention", "attn1", "attn2", "audio_attn1", "audio_attn2",
        "audio_to_video_attn", "video_to_audio_attn", "mlp", "img_mlp", "ff", "audio_ff", "ffn", "feed_forward")
FLUX_DOUBLE = ("img_attn.proj", "img_mlp", "txt_attn.proj", "txt_mlp")
GATE_TOKENS = 64


def correct(old, new, strength, ridge):
    """The feature to store after a refresh (per-channel ridge fit of the drift, over all tokens)."""
    x, y = old.float().flatten(0, -2), new.float().flatten(0, -2)
    e = y - x
    mx, me = x.mean(0), e.mean(0)
    xc = x - mx
    var = xc.square().mean(0)
    beta = (xc * (e - me)).mean(0) / (var + ridge * var.mean()).clamp_min(1e-12)
    bias = me - beta * mx
    return (new.float() + strength * (beta * new.float() + bias)).to(new.dtype)


def _gated(x, kept, gate, dims):
    """x + gate * kept, with Flux's optional per-span gates."""
    if dims is None:
        return x + kept * gate
    r = kept.clone()
    for a, b, k in dims:
        r[:, a:b] *= gate[:, k:k + 1]
    return x + r


class DCAState:
    def __init__(self, threshold=0.1, strength=0.75, ridge=0.3, full_first=4, full_last=1, full_extra="", correct_from=4,
                 max_reuse=0, store="model device", seed=0, log_tag="", tokens="new every step"):
        self.threshold, self.strength, self.ridge = float(threshold), float(strength), float(ridge)
        self.first, self.last = max(1, int(full_first)), max(0, int(full_last))
        self.extra = {int(p) for p in str(full_extra or "").replace(" ", "").split(",") if p.lstrip("-").isdigit()}
        self.correct_from, self.max_reuse = int(correct_from), int(max_reuse)
        self.cpu, self.seed, self.log_tag = store == "system RAM", int(seed), str(log_tag or "")
        self.fixed_tokens = str(tokens).startswith("fixed")
        self.clock = StepClock(self.reset)
        self.kinds = {}
        self.cur = None
        self.reset()

    def reset(self):
        self.kept = {}       # (stream, pass, block, module, nth call) -> feature
        self.full = {}       # step -> decision
        self.score = {}
        self.cur = None
        self.stats = {"blocks_run": 0, "blocks_reused": 0, "peak": 0, "sub": 0}

    # -- one model call -------------------------------------------------------------------------------------------
    def begin(self, x, t, to):
        self.cur = self.clock.tick(to, t, getattr(x, "shape", ()))
        cur = self.cur
        if cur is None:
            return
        cur["mode"] = None
        i, n = cur["step"], cur["n"]
        if not cur["on_grid"]:
            self.stats["sub"] += 1
            cur["mode"] = "plain"
        elif i < self.first or i >= n - self.last or i in self.extra or (i - n) in self.extra:
            self.full[i] = True
        elif i not in self.full and self.max_reuse > 0 and i >= self.max_reuse and \
                all(self.full.get(k) is False for k in range(i - self.max_reuse, i)):
            self.full[i] = True

    def end(self):
        self.cur = None

    def nth(self, j, name):
        c = self.cur["calls"]
        c[(j, name)] = c.get((j, name), -1) + 1
        return c[(j, name)]

    def get(self, j, name, k, like=None):
        v = self.kept.get((self.cur["key"], self.cur["pass"], j, name, k))
        return None if v is None else (v.to(like.device) if like is not None else v)

    @torch.compiler.disable
    def put(self, j, name, k, v):
        key, i = (self.cur["key"], self.cur["pass"], j, name, k), self.cur["step"]
        new = v.detach()
        if j == 0:                      # the gate's reference: raw, and only replaced when the step turns out to be full
            self.cur.setdefault("anchor", {})[key] = new.cpu() if self.cpu else new.clone()
            return
        old = self.kept.get(key)
        if (old is not None and self.strength > 0 and i >= self.correct_from and i < self.cur["n"] - 1 and old.shape == new.shape):
            new = correct(old.to(new.device), new, self.strength, self.ridge)
        else:
            new = new.clone()
        self.kept[key] = new.cpu() if self.cpu else new

    def settle(self):
        """After block 0: keep its features if this step runs in full, drop them otherwise."""
        new = self.cur.pop("anchor", None)
        if new and self.full.get(self.cur["step"]):
            self.kept.update(new)

    def nbytes(self):
        return sum(v.numel() * v.element_size() for v in self.kept.values())

    # -- the gate -------------------------------------------------------------------------------------------------
    @torch.compiler.disable
    def gate(self, x0, real, pred):
        cur = self.cur
        num = den = 0.0
        g = torch.Generator().manual_seed(self.seed + (0 if self.fixed_tokens else cur["step"]))
        for a, r, p in zip(x0[:1], real[:1], pred[:1]):       # Flux: the picture stream; one-tensor models: the sequence
            L = a.shape[-2]
            lo = 0 if len(x0) > 1 else L // 2
            idx = (lo + torch.randperm(L - lo, generator=g)[:GATE_TOKENS]).to(a.device)
            d = (r.index_select(-2, idx) - a.index_select(-2, idx)).float()
            num += float((r.index_select(-2, idx).float() - p.index_select(-2, idx).float()).square().mean())
            den += float(d.square().mean())
        s = (num / max(den, 1e-20)) ** 0.5 * cur["sigma"]
        self.score[cur["step"]] = s
        return s

    def report(self):
        steps = sorted(self.full)
        tot = self.stats["blocks_run"] + self.stats["blocks_reused"]
        if not steps or not tot:
            self.clock.clear()
            self.reset()
            return
        pat = "".join("#" if self.full[k] else "." for k in steps)
        peak = self.nbytes() / 2 ** 20
        msg = (f"{LOG} {sum(self.full.values())} of {len(steps)} steps ran in full [{pat}]; "
               f"{100 * self.stats['blocks_run'] / tot:.0f}% of block runs; kept features {peak:.0f} MiB"
               + (" in system RAM" if self.cpu else ""))
        print(msg)
        if self.log_tag:
            from .runlog import emit
            emit(self.log_tag, "DCA2Cache", msg, compute_fraction=self.stats["blocks_run"] / tot,
                 metrics={"steps_full": sum(self.full.values()), "steps_reused": len(steps) - sum(self.full.values()), "cache_mib": peak},
                 settings={"threshold": self.threshold, "strength": self.strength, "ridge": self.ridge, "max_reuse": self.max_reuse},
                 events=[{"step": k, "full": bool(self.full[k]), "score": self.score.get(k)} for k in steps])
        self.clock.clear()
        self.reset()


def _module_forward(st, j, name, mod, prev):
    """Keeps the module's output on full steps, returns the kept one on replays."""
    def forward(*args, **kwargs):
        real = prev if prev is not None else (lambda *a, **k: type(mod).forward(mod, *a, **k))
        cur = st.cur
        mode = cur["mode"] if cur is not None else None
        if mode not in ("record", "replay"):
            return real(*args, **kwargs)
        k = st.nth(j, name)
        if mode == "replay":
            v = st.get(j, name, k, args[0] if args and torch.is_tensor(args[0]) else None)
            if v is not None and args and torch.is_tensor(args[0]) and v.shape[:-1] == args[0].shape[:-1]:
                return v.clone()                 # some models scale the module output in place
            cur["missed"] = True
        out = real(*args, **kwargs)
        if torch.is_tensor(out) and mode == "record":
            st.put(j, name, k, out)
        return out
    return forward


def _flux_replay(st, j, block, tensors, kwargs):
    """A Flux block from its kept projections; None when something is missing."""
    vec = kwargs["vec"]
    L = [t.shape[1] for t in tensors]

    def kept(name, x):
        parts, k = [], 0
        while (v := st.get(j, name, k, x)) is not None:       # long sequences are projected in chunks
            parts.append(v)
            k += 1
        v = torch.cat(parts, 1) if len(parts) > 1 else (parts[0] if parts else None)
        return v if v is not None and v.shape == x.shape else None
    if len(tensors) == 2:
        img, txt = tensors
        (i1, i2), (t1, t2) = (block.img_mod(vec), block.txt_mod(vec)) if block.modulation else vec
        for name, mod in zip(FLUX_DOUBLE, (i1, i2, t1, t2)):
            pic = name.startswith("img")
            v = kept(name, img if pic else txt)
            if v is None:
                return None
            if pic:
                img = _gated(img, v, mod.gate, kwargs.get("modulation_dims_img"))
            else:
                txt = _gated(txt, v, mod.gate, kwargs.get("modulation_dims_txt"))
        return [img, txt]
    x = tensors[0]
    mod = block.modulation(vec)[0] if block.modulation else vec
    v = kept("linear2", x)
    return None if v is None else [_gated(x, v, mod.gate, kwargs.get("modulation_dims"))]


def _kind(block):
    if hasattr(block, "img_attn") and hasattr(block, "txt_attn") and hasattr(getattr(block, "img_attn"), "proj") and hasattr(block, "img_mlp"):
        return "flux", FLUX_DOUBLE
    if hasattr(block, "linear1") and hasattr(block, "linear2") and hasattr(block, "pre_norm"):
        return "flux", ("linear2",)
    names = tuple(n for n in KEEP if isinstance(getattr(block, n, None), torch.nn.Module))
    return ("modules", names) if len(names) >= 2 else ("residual", ())


def _block_forward(st, j, n, block, kind):
    def predict(call, tensors, args, kwargs, where):
        """This block's output from kept features under this step's modulation (inputs untouched), or None."""
        cur = st.cur
        tensors = [t.clone() for t in tensors]
        if kind == "residual":
            kept = [st.get(j, "residual", q, t) for q, t in enumerate(tensors)]
            return [t + r for t, r in zip(tensors, kept)] if all(r is not None and r.shape == t.shape for r, t in zip(kept, tensors)) else None
        if kind == "flux":
            return _flux_replay(st, j, block, tensors, {**kwargs, **({"vec": args[1]} if "vec" not in kwargs and len(args) > 1 else {})})
        if not any(a == cur["key"] and p == cur["pass"] and b == j for a, p, b, _, _ in st.kept):
            return None
        for q in [q for q in cur["calls"] if q[0] == j]:
            del cur["calls"][q]
        before, cur["mode"], cur["missed"] = cur["mode"], "replay", False
        try:
            a, k = write_state(args, kwargs, where, tensors)
            out, st.kinds[j] = read_out(call(*a, **k), len(tensors))
        finally:
            cur["mode"] = before
            for q in [q for q in cur["calls"] if q[0] == j]:
                del cur["calls"][q]
        return out

    def real(call, tensors, args, kwargs, keep):
        cur = st.cur
        x0 = [t.clone() for t in tensors] if kind == "residual" and keep else None
        before, cur["mode"] = cur["mode"], "record" if keep else "plain"
        try:
            out = call(*args, **kwargs)
        finally:
            cur["mode"] = before
        st.stats["blocks_run"] += 1
        o, st.kinds[j] = read_out(out, len(tensors))
        if x0 is not None and o is not None:
            for q, (a, b) in enumerate(zip(o, x0)):
                if a.shape == b.shape:
                    st.put(j, "residual", q, a - b)
        return out, o

    def forward(call, args, kwargs):
        cur = st.cur
        if cur is None or cur["mode"] == "plain":
            return call(*args, **kwargs)
        tensors, where = read_state(args, kwargs)
        if tensors is None:
            return call(*args, **kwargs)
        i = cur["step"]
        if j == 0:
            cur["pass"] = cur.get("pass", -1) + 1        # YuE 2 runs its block list once per chunk
            cur["calls"].clear()
            if i not in st.full:
                x0 = [t.clone() for t in tensors]
                pred = predict(call, tensors, args, kwargs, where)
                out, o = real(call, tensors, args, kwargs, True)
                if pred is None or o is None or any(a.shape != b.shape for a, b in zip(pred, o)):
                    st.full[i] = True
                else:
                    st.full[i] = st.gate(x0, o, pred) >= st.threshold
            else:
                out = real(call, tensors, args, kwargs, True)[0]
            st.settle()
            return out
        if st.full.get(i, True) or j == n - 1:
            return real(call, tensors, args, kwargs, j != n - 1)[0]
        out = predict(call, tensors, args, kwargs, where)
        if out is None:                          # a stream or shape that has no kept features yet
            return real(call, tensors, args, kwargs, True)[0]
        st.stats["blocks_reused"] += 1
        return make_out(st.kinds.get(j), out)
    return forward


def apply_dca(model, **settings):
    m = model.clone()
    st = DCAState(**settings)
    kinds = {}

    def make(j, block, path, i, n):
        kind, names = _kind(block)
        kinds[kind] = kinds.get(kind, 0) + 1
        for name in names:
            mod = block.get_submodule(name)
            key = f"diffusion_model.{path}.{i}.{name}.forward"
            m.add_object_patch(key, _module_forward(st, j, name, mod, m.object_patches.get(key)))
        return _block_forward(st, j, n, block, kind)
    found = hook_blocks(m, make, LOG)
    if not found:
        return model
    if len(found) < 3:
        print(f"{LOG} fewer than three blocks: nothing to reuse; the model is returned unchanged.")
        return model
    wrap_calls(m, st.begin, st.end)
    from .runlog import attach_flush
    attach_flush(m, "zld_dca2", None, st.report)
    what = {"flux": "attention and feed-forward outputs", "modules": "attention and feed-forward outputs", "residual": "one residual per block"}
    print(f"{LOG} {type(m.model.diffusion_model).__name__}: {len(found)} blocks, keeping {what[max(kinds, key=kinds.get)]}")
    return m
