# race_cache.py
#
# RACE Cache: Refresh-Anchored Cache (arXiv 2612.21869), whole-model step caching for any ComfyUI model.
#
# Written from the paper's equations (sec. 4.1, 4.2 and app. G). The official code (github.com/ysng123/RACE)
# was read for its conventions but carries no licence file, so nothing is copied from it.
#
# On a refresh step the model runs and its derivative d = (x - denoised) / sigma (the ODE derivative ComfyUI's
# samplers integrate; for flow models this is the velocity in sigma) is stored together with the state x. On a
# reuse step the model is skipped:
#
#   SGVE   lambda_i = <x_b - x_a, x_i - x_b> / ||x_b - x_a||^2          (a, b = the last two refresh steps)
#          d_i      = d_b + lambda_i (d_b - d_a)                         (eq. 7-8; only d_b with one refresh so far)
#
#   RAIC   at the next refresh c the endpoint error e_c = d_c - d_hat(x_c) estimates the error accumulated over the
#          reuse interval:  C = e_c * sum_j h_j (sigma_j - sigma_b) / (sigma_c - sigma_b),  j = b..c-1  (eq. 10-12)
#          and C is added to the refresh step's own update (eq. 13). Here it is folded into the refresh output as
#          d_c + C / h_c, which is exact for Euler-type samplers (one call per step) and a first-order
#          approximation for multistep ones.
#
# lambda is fitted per batch row and per modality (MiniMax H3 / LTX-2 AV latents arrive packed; the paper's H3
# adapter keeps separate video and audio trajectories). Each CFG branch / cond keeps its own history.
#
# Refresh rule. The paper uses SeaCache's spectral criterion on the first block's modulated input. That input is
# model specific, so this node applies the same SeaCache filter (a Wiener gain a*P/(a^2 P + b^2), a = 1 - sigma,
# b = sigma, P = 1/|f|^power, mean-normalised, per spatial/temporal axis) to the noisy latent itself and refreshes
# when the accumulated relative L1 change reaches `threshold`. Because the metric differs from the paper's,
# the paper's thresholds (0.2-0.3) do NOT transfer; the run log prints the per-step distances so the threshold
# can be set from a real run. The default 0.25 was set on synthetic flow trajectories (1/f latents, shift 3):
# about every 2nd-4th step refreshes in the middle of a 30-step schedule and every early step refreshes. `interval` mode refreshes on a fixed schedule instead. The first and last steps
# always refresh (as in the paper); `max_reuse` caps consecutive skipped steps.
#
# Not specified by the paper (exposed): the latent-space gate metric, max_reuse, the sigma mapping for non-flow
# models (sigma / (1 + sigma) for sigma > 1), and the treatment of extra sub-step calls of multi-call samplers
# (they run in full and are not recorded).

import math

import torch

LOG = "[ZLD][RACE]"


def _sig(t):
    return float(t.detach().flatten()[0]) if torch.is_tensor(t) else float(t)


def _segments(x, shapes):
    """Return (flat parts [B, n_k] float32 views, rebuild fn, spatial shape of the first part)."""
    if getattr(x, "is_nested", False) and hasattr(x, "tensors"):
        ts = list(x.tensors)

        def rebuild(parts):
            import comfy.nested_tensor
            return comfy.nested_tensor.NestedTensor([p.reshape(t.shape).to(t.dtype) for p, t in zip(parts, ts)])
        return [t.reshape(t.shape[0], -1).float() for t in ts], rebuild, tuple(ts[0].shape[1:])
    if shapes is not None and len(shapes) > 1 and x.ndim == 3 and x.shape[1] == 1:
        sizes = [math.prod(s[1:]) for s in shapes]
        flat = x.reshape(x.shape[0], -1).float()
        parts = list(torch.split(flat, sizes, dim=1))

        def rebuild(parts):
            return torch.cat(parts, dim=1).reshape(x.shape).to(x.dtype)
        return parts, rebuild, tuple(shapes[0][1:])

    def rebuild(parts):
        return parts[0].reshape(x.shape).to(x.dtype)
    return [x.reshape(x.shape[0], -1).float()], rebuild, tuple(x.shape[1:])


def seacache_filter(z, sigma, power=3.0, axes=(-1, -2)):
    """SeaCache's separable, mean-normalised Wiener-like spectral filter over `axes` (sigma in [0, 1])."""
    s = min(max(float(sigma), 1e-6), 1.0 - 1e-6)
    a, b = 1.0 - s, s
    spec = torch.fft.fftn(z.float(), dim=axes)
    resp = 1.0
    for ax in axes:
        n = z.shape[ax]
        f = torch.fft.fftfreq(n, device=z.device, dtype=torch.float32)
        prior = 1.0 / (f.abs().pow(power) + 1e-16)
        g = (a * prior) / (a * a * prior + b * b + 1e-16)
        shp = [1] * z.ndim
        shp[ax] = n
        resp = resp * g.reshape(shp)
    m = resp.mean() if torch.is_tensor(resp) else torch.tensor(1.0)
    if torch.is_tensor(resp) and torch.isfinite(m) and m > 0:
        resp = resp / m
    return torch.fft.ifftn(spec * resp, dim=axes).real


class Trajectory:
    """Two refresh observations (state, derivative) for one stream, per modality part."""

    def __init__(self):
        self.hist = []          # [(sigma, [x parts], [d parts])], at most 2, newest last
        self.anchor_sigma = None
        self.sum_h = 0.0
        self.sum_sh = 0.0
        self.reuse = 0

    def predict(self, xs, sgve=True):
        s_b, xb, db = self.hist[-1]
        if not sgve or len(self.hist) < 2:
            return [d.clone() for d in db]
        _, xa, da = self.hist[0]
        out = []
        for x, xb_k, db_k, xa_k, da_k in zip(xs, xb, db, xa, da):
            dx = xb_k - xa_k
            g = (dx * dx).sum(1, keepdim=True)
            lam = torch.where(g > 0, (dx * (x - xb_k)).sum(1, keepdim=True) / g.clamp_min(1e-30), torch.zeros_like(g))
            out.append(db_k + lam * (db_k - da_k))
        return out

    def refresh(self, sigma, h, xs, ds, sgve=True, correct=True):
        corr = None
        if self.reuse and correct and self.anchor_sigma is not None:
            span = sigma - self.anchor_sigma
            if span != 0:
                w = (self.sum_sh - self.anchor_sigma * self.sum_h) / span
                pred = self.predict(xs, sgve)
                corr = [(d - p) * w for d, p in zip(ds, pred)]
        self.hist.append((sigma, [x.clone() for x in xs], [d.clone() for d in ds]))
        del self.hist[:-2]
        self.anchor_sigma = sigma
        self.sum_h = h
        self.sum_sh = sigma * h
        self.reuse = 0
        return corr

    def skip(self, sigma, h, xs, sgve=True):
        out = self.predict(xs, sgve)
        self.sum_h += h
        self.sum_sh += sigma * h
        self.reuse += 1
        return out


class RaceState:
    def __init__(self, gate="spectral", threshold=0.25, interval=2, max_reuse=3, sgve=True, correct=True,
                 power=3.0, log_tag=""):
        self.gate = gate
        self.threshold = float(threshold)
        self.interval = max(1, int(interval))
        self.max_reuse = max(1, int(max_reuse))
        self.sgve = bool(sgve)
        self.correct = bool(correct)
        self.power = float(power)
        self.log_tag = str(log_tag or "")
        self.reset()

    def reset(self):
        self.sched = None
        self.traj = {}        # stream key -> Trajectory
        self.last_i = -1
        self.decision = {}    # step -> bool refresh
        self.prev_metric = None
        self.acc = 0.0
        self.run_reuse = 0
        self.stats = {"full": 0, "skip": 0, "sub": 0, "corr": 0, "dist": []}

    def _metric(self, x, sigma, shapes, flow):
        parts, _, shp = _segments(x, shapes)
        z = parts[0][:1].reshape((1,) + shp)
        s = sigma if (flow or sigma <= 1) else sigma / (1.0 + sigma)
        axes = tuple(range(-1, -min(3, z.ndim - 2) - 1, -1))
        return seacache_filter(z, s, self.power, axes)

    def decide(self, i, n, x, sigma, shapes, flow):
        if i in self.decision:
            return self.decision[i]
        endpoint = i == 0 or i >= n - 1
        refresh = endpoint
        if self.gate == "spectral":
            m = self._metric(x, sigma, shapes, flow)
            if self.prev_metric is not None and self.prev_metric.shape == m.shape and not endpoint:
                dist = float((m - self.prev_metric).abs().mean() / (self.prev_metric.abs().mean() + 1e-16))
                self.acc += dist
                if len(self.stats["dist"]) < 400:
                    self.stats["dist"].append(round(dist, 5))
                refresh = not self.acc < self.threshold
            elif not endpoint:
                refresh = True
            self.prev_metric = m
        elif not endpoint:
            refresh = (i % self.interval) == 0
        if not refresh and self.run_reuse >= self.max_reuse:
            refresh = True
        if refresh:
            self.acc = 0.0
            self.run_reuse = 0
        else:
            self.run_reuse += 1
        self.decision[i] = refresh
        return refresh

    def summary(self):
        st = self.stats
        tot = st["full"] + st["skip"]
        steps = sorted(self.decision)
        ref = [i for i in steps if self.decision[i]]
        msg = (f"{LOG} {st['skip']} of {tot} model calls skipped ({len(ref)} of {len(steps)} steps refreshed: {ref}); "
               f"{st['corr']} RAIC corrections" + (f"; {st['sub']} sub-step calls ran in full" if st["sub"] else ""))
        return msg, tot

    def finish(self):
        msg, tot = self.summary()
        if tot:
            print(msg)
            if self.gate == "spectral" and self.stats["dist"]:
                d = self.stats["dist"]
                print(f"{LOG} gate distances per step (sum to {self.threshold} triggers a refresh): {d[:60]}")
        if self.log_tag and tot:
            from .runlog import emit
            st = self.stats
            ev = [{"step": i, "refresh": bool(self.decision[i])} for i in sorted(self.decision)]
            m = {"calls_full": st["full"], "calls_skipped": st["skip"], "corrections": st["corr"], "substep_calls": st["sub"]}
            if st["dist"]:
                m["gate_distance_mean"] = sum(st["dist"]) / len(st["dist"])
            emit(self.log_tag, "RACECache", msg, metrics=m, compute_fraction=st["full"] / tot, events=ev,
                 settings={"gate": self.gate, "threshold": self.threshold, "interval": self.interval,
                           "max_reuse": self.max_reuse, "sgve": self.sgve, "raic": self.correct})
        self.reset()


def make_wrapper(st, flow, prev=None):
    def run(apply_model, args):
        if prev is not None:
            return prev(apply_model, args)
        return apply_model(args["input"], args["timestep"], **args["c"])

    def wrapper(apply_model, args):
        x, t, c = args["input"], args["timestep"], args["c"]
        to = c.get("transformer_options", {})
        ss = to.get("sample_sigmas")
        sigma = _sig(t)
        if ss is None or sigma <= 0:
            return run(apply_model, args)
        ss = ss.detach().flatten().float().cpu()
        n = ss.numel() - 1
        if st.sched is None or st.sched.shape != ss.shape or not torch.allclose(st.sched, ss):
            st.reset()
            st.sched = ss
        i = int(torch.argmin((ss[:-1] - sigma).abs()))
        on_grid = abs(float(ss[i]) - sigma) <= max(1e-5, 1e-4 * abs(sigma))
        if not on_grid:
            st.stats["sub"] += 1
            st.stats["full"] += 1
            return run(apply_model, args)
        if i < st.last_i:
            st.finish()
            st.sched = ss
        st.last_i = i
        shapes = getattr(getattr(apply_model, "__self__", None), "latent_shapes", None)
        key = tuple(to.get("cond_or_uncond", args.get("cond_or_uncond", ())) or ()) + \
            tuple(str(u) for u in (to.get("uuids", ()) or ()))
        refresh = st.decide(i, n, x, sigma, shapes, flow)
        h = float(ss[i + 1]) - sigma
        tr = st.traj.get(key)
        parts, rebuild, _ = _segments(x, shapes)
        if not refresh and tr is not None and tr.hist and [p.shape for p in tr.hist[-1][1]] == [p.shape for p in parts]:
            d = tr.skip(sigma, h, parts, st.sgve)
            st.stats["skip"] += 1
            den = [p - sigma * dk for p, dk in zip(parts, d)]
            return rebuild(den)
        den_raw = run(apply_model, args)
        st.stats["full"] += 1
        dparts, _, _ = _segments(den_raw, shapes)
        ds = [(p - q) / sigma for p, q in zip(parts, dparts)]
        if tr is None or (tr.hist and [p.shape for p in tr.hist[-1][1]] != [p.shape for p in parts]):
            tr = st.traj[key] = Trajectory()
        corr = tr.refresh(sigma, h, parts, ds, st.sgve, st.correct)
        if corr is None or h == 0:
            return den_raw
        st.stats["corr"] += 1
        # fold C into this step's update: d' = d + C / h  ->  denoised' = x - sigma * d'
        den = [p - sigma * (dk + ck / h) for p, dk, ck in zip(parts, ds, corr)]
        return rebuild(den)
    return wrapper


def apply_race(model, gate="spectral", threshold=0.25, interval=2, max_reuse=3, sgve=True, correct=True,
               power=3.0, log_tag=""):
    m = model.clone()
    st = RaceState(gate, threshold, interval, max_reuse, sgve, correct, power, log_tag)
    try:
        import comfy.model_sampling as ms
        flow = isinstance(m.get_model_object("model_sampling"), ms.CONST)
    except Exception:
        flow = True
    prev = m.model_options.get("model_function_wrapper", None)
    m.set_model_unet_function_wrapper(make_wrapper(st, flow, prev))
    from .runlog import attach_flush
    attach_flush(m, "zld_race", st.reset, st.finish)
    print(f"{LOG} {gate} refresh" + (f" (threshold {threshold})" if gate == "spectral" else f" (every {interval} steps)")
          + f", max {max_reuse} reused steps in a row; SGVE {'on' if sgve else 'off'}, RAIC {'on' if correct else 'off'}")
    return m
