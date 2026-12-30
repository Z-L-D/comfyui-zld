# cache_adapter.py
#
# Cache Adapter: small learned corrections for reused steps (CacheAdapter, arXiv 2612.43732; no code released).
#
#   residual reuse     X_out = X_in + X_cache            X_cache = the block stack's change on the last full step
#   with an adapter    X_out = X_in + A_t(X_cache)       A_t(X) = X + B(A(LayerNorm(X)))
#
# There is one adapter per chosen reuse step t. A is initialised normally and B with zeros, so an untrained adapter is
# plain residual reuse. The teacher is the frozen model's own full pass from the same X_in on the accelerated
# trajectory; the loss is the mean squared error between the two X_out. Only the k most sensitive reuse steps get an
# adapter: sensitivity of step t = L1 change of the final latent when only that step is run in full (Algorithm 1).
#
# From the paper: the adapter's shape, its width (the feature dimension), k = 4, the targets, the learning rate 8e-6
# (2e-7 on video) with 500 prompts for 4 (2) epochs and 10 prompts for the sensitivity.
# Ours: training happens while you generate. In 'learn' mode every queued picture is one training example, sampled on
# the accelerated trajectory exactly as the paper trains; the optimiser (Adam; the paper names none), several updates
# per example and a higher default learning rate make up for the far smaller number of examples; the width can be cut;
# B's output is multiplied by the residual's size, so that one learning rate suits every model.
# The paper reads as if the two layers have no activation between them ("inspired by LoRA"), so there is none.
# Pure residual reuse here means one residual for the whole block stack (as in TeaCache).

import hashlib
import json
import os

import torch

from .block_hooks import StepClock, hook_blocks, make_out, read_out, read_state, wrap_calls
from .runlog import safe_tag

LOG = "[ZLD][CacheAdapter]"
SUB = "zld_adapters"


def adapter_path(name):
    import folder_paths
    root = os.path.realpath(os.path.join(folder_paths.get_output_directory(), SUB))
    p = os.path.realpath(os.path.join(root, (safe_tag(name) or "adapter") + ".safetensors"))
    if os.path.dirname(p) != root:
        raise ValueError("bad adapter name")
    return p


def grid_id(kind, ss, interval, first, last):
    s = json.dumps([kind, [round(float(v), 5) for v in ss], interval, first, last])
    return hashlib.sha256(s.encode()).hexdigest()[:16]


class Adapter(torch.nn.Module):
    def __init__(self, dim, width):
        super().__init__()
        self.norm = torch.nn.LayerNorm(dim, elementwise_affine=True)
        self.a = torch.nn.Linear(dim, width)
        self.b = torch.nn.Linear(width, dim)
        torch.nn.init.normal_(self.a.weight, std=0.02)
        for w in (self.a.bias, self.b.weight, self.b.bias):
            torch.nn.init.zeros_(w)
        self.register_buffer("scale", torch.ones(()))       # size of the residual, so one learning rate suits every model

    def forward(self, x):
        return x + self.scale * self.b(self.a(self.norm(x)))


class AdapterState:
    def __init__(self, mode, name, interval, first, last, top_k, width, lr, updates, tokens, kind, log_tag=""):
        self.mode, self.name, self.kind = mode, name, kind
        self.interval, self.first, self.last = max(1, int(interval)), max(1, int(first)), max(0, int(last))
        self.top_k, self.width, self.lr = int(top_k), int(width), float(lr)
        self.updates, self.tokens, self.log_tag = max(1, int(updates)), int(tokens), str(log_tag or "")
        self.clock = StepClock(self.new_run)
        self.adapters, self.opt = {}, {}         # (step, stream tensor) -> module / optimiser
        self.meta = None
        self.force = set()
        self.measuring = False
        self.kinds = {}
        self.cur = None
        self.new_run()

    def new_run(self):
        self.res = {}                            # stream -> [residual per state tensor]
        self.cur = None
        self.stats = {"full": 0, "reuse": 0, "corrected": 0, "loss": [], "steps": set()}

    def is_full(self, i, n):
        return i < self.first or i >= n - self.last or (i - self.first + 1) % self.interval == 0

    def reuse_steps(self, n):
        return [i for i in range(n) if not self.is_full(i, n)]

    # -- files ----------------------------------------------------------------------------------------------------
    def open(self, ss):
        """Loads the adapters made for this model class, sigma schedule and reuse interval."""
        gid = grid_id(self.kind, ss, self.interval, self.first, self.last)
        if self.meta is not None and self.meta["grid"] == gid:
            return
        self.adapters, self.opt = {}, {}
        self.meta = {"schema": 1, "grid": gid, "model": self.kind, "sensitivity": {}, "prompts": 0, "loss": {}, "steps": []}
        p = adapter_path(self.name)
        if not os.path.exists(p):
            if self.mode == "apply":
                print(f"{LOG} no adapter named '{self.name}' yet: reused steps are not corrected. Run once in learn mode.")
            return
        import comfy.utils
        from safetensors import safe_open
        with safe_open(p, framework="pt") as f:
            meta = json.loads((f.metadata() or {}).get("zld_adapter", "{}"))
        if meta.get("grid") != gid:
            print(f"{LOG} '{self.name}' was trained for another model, sigma schedule or interval; "
                  + ("not used." if self.mode == "apply" else "this run would replace it, so give the new one another name."))
            self.meta["blocked"] = True
            return
        self.meta = meta
        sd = comfy.utils.load_torch_file(p, safe_load=True)
        for key in sorted({k.split("/")[0] for k in sd}):
            step, q = (int(v) for v in key.split("."))
            part = {k.split("/")[1]: v.float() for k, v in sd.items() if k.startswith(key + "/")}
            ad = Adapter(part["b.weight"].shape[0], part["a.weight"].shape[0])
            ad.load_state_dict(part)
            self.adapters[(step, q)] = ad

    def save(self):
        if self.meta is None or self.meta.get("blocked") or not self.adapters:
            return
        from safetensors.torch import save_file
        sd = {f"{t}.{q}/{k}": v.detach().cpu().half().contiguous().clone() for (t, q), ad in self.adapters.items() for k, v in ad.state_dict().items()}
        p = adapter_path(self.name)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        save_file(sd, p + ".tmp", metadata={"zld_adapter": json.dumps(self.meta)})
        os.replace(p + ".tmp", p)

    # -- a reused step --------------------------------------------------------------------------------------------
    def corrected(self, i, q, r):
        ad = self.adapters.get((i, q))
        if ad is None or self.measuring:
            return r
        if next(ad.parameters()).device != r.device:
            ad.to(r.device)
        with torch.no_grad():
            return ad(r.float()).to(r.dtype)

    def learn(self, i, q, r, target):
        """A few updates of A_t toward the true residual of the full pass; returns nothing, the caller applies A_t."""
        key, dim = (i, q), r.shape[-1]
        with torch.inference_mode(False), torch.enable_grad():
            x, y = r.detach().float().flatten(0, -2).clone(), target.detach().float().flatten(0, -2).clone()
            if key not in self.adapters:
                self.adapters[key] = Adapter(dim, self.width or dim)
                self.adapters[key].scale.copy_(x.square().mean().sqrt().clamp_min(1e-8).cpu())
            ad = self.adapters[key]
            if any(p.is_inference() for p in ad.parameters()):       # loaded inside ComfyUI's inference mode
                sd = {k: v.clone() for k, v in ad.state_dict().items()}
                ad = self.adapters[key] = Adapter(dim, sd["a.weight"].shape[0])
                ad.load_state_dict(sd)
            ad.to(x.device)
            if key not in self.opt:
                self.opt[key] = torch.optim.Adam(ad.parameters(), lr=self.lr)
            first = None
            for _ in range(self.updates):
                idx = torch.randperm(x.shape[0], device=x.device)[:self.tokens] if 0 < self.tokens < x.shape[0] else slice(None)
                loss = ((ad(x[idx]) - y[idx]) / ad.scale).square().mean()
                self.opt[key].zero_grad(set_to_none=True)
                loss.backward()
                self.opt[key].step()
                first = float(loss) * float(ad.scale) ** 2 if first is None else first
            base = float((x - y).square().mean())
        self.stats["loss"].append((i, base, first))

    def report(self):
        s = self.stats
        tot = s["full"] + s["reuse"]
        if tot and not self.measuring:
            msg = f"{LOG} {self.mode}: {s['full']} of {tot} model calls ran the blocks; {s['corrected']} reused calls were corrected"
            if s["loss"]:
                rel = sum(a[2] for a in s["loss"]) / max(sum(a[1] for a in s["loss"]), 1e-20)
                msg += f"; error before this run's updates: {100 * rel:.0f}% of plain reuse (prompt {self.meta['prompts'] + 1})"
                self.meta["prompts"] += 1
                self.meta["loss"] = {str(k): [a[2] / max(a[1], 1e-20) for a in s["loss"] if a[0] == k][-1] for k in sorted({a[0] for a in s["loss"]})}
                self.save()
            print(msg)
            if self.log_tag:
                from .runlog import emit
                emit(self.log_tag, "CacheAdapter", msg, compute_fraction=s["full"] / tot,
                     metrics={"calls_full": s["full"], "calls_reused": s["reuse"], "calls_corrected": s["corrected"]},
                     settings={"mode": self.mode, "interval": self.interval, "steps": self.meta["steps"] if self.meta else []})
        self.clock.clear()
        self.new_run()


def apply_cache_adapter(model, mode="learn", name="adapter", interval=3, first=3, last=1, top_k=4, width=0, lr=1e-4, updates=8,
                        tokens=4096, log_tag=""):
    m = model.clone()
    st = AdapterState(mode, name, interval, first, last, top_k, width, lr, updates, tokens, type(model.model).__name__, log_tag)

    def make(j, block, path, i, n):
        def forward(call, args, kwargs):
            cur = st.cur
            if cur is None:
                return call(*args, **kwargs)
            tensors, where = read_state(args, kwargs)
            if tensors is None:
                st.cur = None
                return call(*args, **kwargs)
            if j == 0:
                cur["pass"] = cur.get("pass", -1) + 1
                cur["stream"] = cur["key"] + (cur["pass"],)
                have = cur["stream"] in st.res
                cur["skip"] = cur["reuse"] and have
                cur["learn"] = cur["skip"] and mode == "learn" and not st.measuring and cur["step"] in st.meta["steps"] and not st.meta.get("blocked")
                cur["x0"] = None if cur["skip"] and not cur["learn"] else [t.detach().clone() for t in tensors]
                st.stats["reuse" if cur["skip"] and not cur["learn"] else "full"] += 1
            if cur["skip"] and not cur["learn"]:
                if j < n - 1:
                    return make_out(st.kinds.get(j), tensors)
                # nothing ran, so the last block's input is the stack's input (Flux: text and picture already joined)
                r = st.res[cur["stream"]]
                if any(a.shape != b.shape for a, b in zip(r, tensors)):
                    raise RuntimeError("Cache Adapter: the sequence length changed between steps; turn the node off for this workflow.")
                st.stats["corrected"] += any((cur["step"], q) in st.adapters for q in range(len(r))) and not st.measuring
                return make_out(st.kinds.get(j), [t + st.corrected(cur["step"], q, a.to(t.device)).to(t.dtype) for q, (t, a) in enumerate(zip(tensors, r))])
            out = call(*args, **kwargs)
            o, st.kinds[j] = read_out(out, len(tensors))
            if j < n - 1 or o is None:
                return out
            x0 = cur["x0"]
            if len(x0) == 2 and len(o) == 1:
                x0 = [torch.cat((x0[1], x0[0]), 1)]             # Flux single blocks see [text | picture]
            if any(a.shape != b.shape for a, b in zip(o, x0)):
                return out
            true = [a.detach() - b for a, b in zip(o, x0)]
            if not cur["learn"]:
                st.res[cur["stream"]] = true
                return out
            r, res = st.res[cur["stream"]], []
            for q, (a, b) in enumerate(zip(r, true)):
                if a.shape != b.shape:
                    return out
                pred = st.corrected(cur["step"], q, a)          # the student stays on the accelerated trajectory
                st.learn(cur["step"], q, a, b)
                res.append(x0[q] + pred.to(b.dtype))
            return make_out(st.kinds.get(j), res)
        return forward
    if not hook_blocks(m, make, LOG):
        return model

    def before(x, t, to):
        cur = st.clock.tick(to, t, getattr(x, "shape", ()))
        if cur is not None:
            st.open(st.clock.sched.tolist())
            cur["reuse"] = cur["on_grid"] and not st.is_full(cur["step"], cur["n"]) and cur["step"] not in st.force
        st.cur = cur

    def after():
        st.cur = None
    wrap_calls(m, before, after)

    def outer(executor, *args, **kwargs):
        """The run itself; the first learn run on a schedule measures the steps' sensitivity before it."""
        guider = executor.class_obj

        def once():
            conds = {k: list(v) for k, v in guider.conds.items()}      # a run replaces the guider's conds
            try:
                return _parts(executor(*args, **kwargs))
            finally:
                guider.conds = conds
        try:
            sig = next((a for a in list(args) + list(kwargs.values()) if torch.is_tensor(a) and a.ndim == 1 and a.numel() > 2), None)
            if mode == "learn" and sig is not None:
                st.open(sig.float().cpu().tolist())
                n = sig.numel() - 1
                if not st.meta["steps"] and not st.meta.get("blocked"):
                    S = st.reuse_steps(n)
                    if len(S) <= st.top_k:
                        st.meta["steps"] = S
                    else:
                        st.measuring = True
                        try:
                            st.clock.clear()
                            ref = once()
                            for t in S:
                                st.force = {t}
                                st.clock.clear()
                                st.new_run()
                                one = once()
                                st.meta["sensitivity"][str(t)] = float(sum((a.float() - b.float()).abs().mean() for a, b in zip(ref, one)))
                        finally:
                            st.force, st.measuring = set(), False
                            st.clock.clear()
                            st.new_run()
                        st.meta["steps"] = sorted(sorted(S, key=lambda t: -st.meta["sensitivity"][str(t)])[:st.top_k])
                        print(f"{LOG} measured {len(S)} reused steps; adapters go on steps {[t + 1 for t in st.meta['steps']]}")
            return executor(*args, **kwargs)
        finally:
            st.report()
    import comfy.patcher_extension as pe
    m.remove_wrappers_with_key(pe.WrappersMP.OUTER_SAMPLE, "zld_cache_adapter")
    m.add_wrapper_with_key(pe.WrappersMP.OUTER_SAMPLE, "zld_cache_adapter", outer)
    return m


def _parts(out):
    return [t.detach().cpu() for t in (out.unbind() if getattr(out, "is_nested", False) and hasattr(out, "unbind") else
                                       out.tensors if getattr(out, "is_nested", False) else [out])]
