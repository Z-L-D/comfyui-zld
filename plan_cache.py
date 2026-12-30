# plan_cache.py
#
# Two whole-model step caches that plan from a short calibration they do by themselves: the first run on a new sampling
# schedule is a normal, uncached run; what it records is saved and every later run on that schedule is cached.
#
# Budget Cache
#   When to skip: PRICE (arXiv 2612.33015, github.com/Westlake-AGI-Lab/PRICE, Apache-2.0). An exact number of full steps. Steps
#   0, 1, 2 and the last always run. Offline: L_i, the median secant ||v_i - v_i-1|| / ||x_i - x_i-1||, and
#   w_i = prod_{j>i} (1 + |h_j| L_j), how much an error at step i grows until the end. Online, a skippable step gets the
#   risk R_i = L_i ||x_i - x_q|| |h_i| w_i (x_q = the latent at the last full step) and is skipped when R_i is at or below
#   the m/n quantile of the calibration risks of the remaining steps (m skips still owed, n skippable steps left), so the
#   budget is always met exactly.
#   What to use instead: HoltSeer (arXiv 2612.34558, github.com/Alibaba-VELLDEPTH/HoltSeer, Apache-2.0). Holt double exponential smoothing
#   over the last 3 outputs (alpha .8, beta .3, gamma .3); the forecast itself goes back into the window. Also: plain hold,
#   and PRICE's own choice, reusing the residual of the whole block stack.
#
# Hold Schedule Cache: fixed schedules, plain hold of the last output.
#   dart       DARTCache (arXiv 2612.31063, github.com/yiming-l21/DARTCache, MIT): score = mean absolute change between adjacent outputs; the full steps
#              are placed at equal shares of the cumulative score. For inversion + sampling pairs the total budget is split
#              between the two passes by the smallest sum of squared interval scores.
#   risk / distributed / localized   Fresh-or-Hold (arXiv 2612.30296; no code released, written from the paper):
#              CMER_j = d(O_j, O_j-1) / d(O_final, O_j-1) over the clean estimates O, 95th percentile over runs, ranked over
#              ten equal regions of the run; only regions in the lowest-ranked share may hold, at most max_hold in a row.
#
# Differences from the papers
#   - PRICE builds one risk bank per budget from real uniform-schedule runs. Here the uniform schedule is replayed on the
#     recorded uncached run, so any budget works without calibrating again. Risks on a cached run drift slightly from that.
#   - PRICE and DARTCache calibrate on a separate prompt set (DARTCache: 70 examples; PRICE finds the
#     sensitivity profile nearly identical from 4 to 256 runs). One run is the default here; calibration_runs raises it.
#   - Distances use root mean squares over a strided sample of the latent (65536 values), so the picture size cancels out.
#   - Fresh-or-Hold also compares schedules on a quality score of its own field (molecules) before choosing; that step has
#     no equivalent here, the three placements are offered as options.
#   - "output" is the derivative d = (x - denoised) / sigma (the velocity of flow models), one history per CFG branch; the
#     skip decision is shared by the branches of a step.
#   - Extra evaluations of multi-call samplers that fall between steps always run.

import hashlib
import json
import math
import os

import torch

from .race_cache import _segments, _sig

LOG = "[ZLD][PlanCache]"
SUB = "zld_budget"
SIG = 65536
MAX_RUNS = 16
MAX_STEPS = 400
TINY = 1e-3               # below this sigma the derivative is lost in rounding (Flip Sigmas starts at 0.0001)
FORCED = (0, 1, 2, -1)


# ----------------------------------------------------------------------------------------------- PRICE planning

def eligible_steps(T):
    forced = {i % T for i in FORCED}
    return [i for i in range(T) if i not in forced]


def uniform_skips(T, B):
    E, M = eligible_steps(T), T - B
    return {E[(2 * r + 1) * len(E) // (2 * M)] for r in range(M)} if M > 0 else set()


def propagation_weights(L, h):
    w = [1.0] * len(L)
    for i in range(len(L) - 2, -1, -1):
        w[i] = (1 + abs(h[i + 1]) * L[i + 1]) * w[i + 1]
    return w


def clamp_budget(T, B):
    return max(T - len(eligible_steps(T)), min(int(B), T))


def _median(rows):
    return torch.tensor(rows, dtype=torch.float64).quantile(0.5, dim=0).tolist()


def price_table(profile, B):
    """L, h, w and the bank [K][|E|] of risks under the uniform schedule replayed on the recorded runs."""
    h = profile["h"]
    T = len(h)
    L = _median([r["secant"] for r in profile["runs"]])
    w = propagation_weights(L, h)
    skips, E = uniform_skips(T, B), eligible_steps(T)
    last, q = 0, {}
    for i in range(T):
        q[i] = last
        if i not in skips:
            last = i
    bank = [[L[i] * r["dist"][i][q[i]] * h[i] * w[i] for i in E] for r in profile["runs"]]
    return {"L": L, "h": h, "w": w, "bank": torch.tensor(bank, dtype=torch.float64).reshape(len(bank), len(E)), "E": E}


class PricePlan:
    def __init__(self, table, B):
        self.t, self.m = table, len(table["h"]) - B
        self.x_q = None
        self.risks = {}

    def step(self, i, x_sig):
        """True = run the model."""
        t, E = self.t, self.t["E"]
        if i not in E:
            self.x_q = x_sig
            return True
        R = t["L"][i] * float((x_sig - self.x_q).square().mean().sqrt()) * t["h"][i] * t["w"][i]
        self.risks[i] = R
        j = E.index(i)
        n = len(E) - j
        if self.m <= 0:
            skip = False
        elif self.m >= n:
            skip = True
        else:
            skip = R <= float(t["bank"][:, j:].flatten().kthvalue(t["bank"].shape[0] * self.m).values)
        self.m -= int(skip)
        if not skip:
            self.x_q = x_sig
        return not skip


# ----------------------------------------------------------------------------------------------- DARTCache planning

def _nearest_free(c, used, cand):
    for s in sorted(cand, key=lambda k: (abs(k - c), k)):
        if s not in used:
            return s
    return None


def quantile_anchors(score, budget, forced):
    """Full steps at equal shares of the cumulative score (score[i] = change from step i-1 to i)."""
    T = len(score)
    forced = sorted(set(forced))
    budget = max(len(forced), min(int(budget), T))
    cand = [s for s in range(T) if s not in forced]
    need, used, chosen = budget - len(forced), set(forced), []
    total = sum(score[s] for s in cand)
    if total > 0:
        for k in range(1, need + 1):
            target, run, pick = total * k / (need + 1), 0.0, cand[-1]
            for s in cand:
                run += score[s]
                if run >= target:
                    pick = s
                    break
            s = _nearest_free(pick, used, cand)
            if s is not None:
                used.add(s)
                chosen.append(s)
    for s in sorted(cand, key=lambda k: (-score[k], k)):
        if len(chosen) >= need:
            break
        if s not in used:
            used.add(s)
            chosen.append(s)
    return sorted(forced + chosen)


def interval_phi(anchors, score):
    """Sum of squared score per interval between full steps (tail after the last one included)."""
    T = len(score)
    edges = list(anchors) + ([T - 1] if anchors[-1] < T - 1 else [])
    return sum(sum(score[a + 1:b + 1]) ** 2 for a, b in zip(edges[:-1], edges[1:]))


def dart_scores(profile):
    s = _median([r["change"] for r in profile["runs"]])
    tot = max(sum(s), 1e-12)
    return [v / tot for v in s]


def dart_forced(profile):
    T = len(profile["h"])
    # sigma ~0 has no usable output to hold, so an inversion's second step has to run too
    return [0, T - 1] + ([1] if profile["sigma0"] <= TINY else [])


def dart_schedule(profile, budget, twin=None):
    s, f = dart_scores(profile), dart_forced(profile)
    if twin is None or len(twin["h"]) != len(profile["h"]):
        return quantile_anchors(s, budget, f), None
    s2, f2 = dart_scores(twin), dart_forced(twin)
    T, total = len(s), 2 * int(budget)
    best = None
    for b in range(max(2, len(f)), T + 1):
        c = total - b
        if c < max(2, len(f2)) or c > T:
            continue
        a = quantile_anchors(s, b, f)
        key = (interval_phi(a, s) + interval_phi(quantile_anchors(s2, c, f2), s2), abs(b - c))
        if best is None or key < best[0]:
            best = (key, a, (b, c))
    return (best[1], best[2]) if best else (quantile_anchors(s, budget, f), None)


# ----------------------------------------------------------------------------------------------- Fresh-or-Hold planning

def region_ranks(cmer, regions=10):
    """Ten equal regions; a region's score is the largest CMER of the steps overlapping it. Midranks, scaled integers."""
    T = len(cmer)
    score = []
    for b in range(regions):
        over = [cmer[j] for j in range(T) if j * regions < (b + 1) * T and (j + 1) * regions > b * T]
        score.append(max(over))
    mid = [sum(o < s for o in score) + (sum(o == s for o in score) - 1) / 2 for s in score]
    return [int(math.floor(1e6 * r / (regions - 1) + 0.5)) for r in mid]


def _step_rank(j, T, ranks):
    n = len(ranks)
    return max(ranks[b] for b in range(n) if j * n < (b + 1) * T and (j + 1) * n > b * T)


def _runs(ok):
    out, n = [], 0
    for v in list(ok) + [False]:
        if v:
            n += 1
        elif n:
            out.append(n)
            n = 0
    return out


def most_holds(ok, A):
    return sum(n - n // (A + 1) for n in _runs(ok))


def _solve(ok, H, cap, cost):
    """Cheapest hold pattern with exactly H holds, at most `cap` in a row; ties prefer the earliest holds.
    cost(j, held_after, hold) -> tuple, added up over the steps. Returns (total, pattern) or None."""
    T = len(ok)
    memo = {}

    def best(j, used, run):
        if used > H or H - used > T - j:
            return None
        if j == T:
            return ()
        k = (j, used, run)
        if k not in memo:
            memo[k] = None
            opts = []
            if ok[j] and run < cap:
                r = best(j + 1, used + 1, run + 1)
                if r is not None:
                    opts.append((_add(cost(j, used + 1, True), r), True))
            r = best(j + 1, used, 0)
            if r is not None:
                opts.append((_add(cost(j, used, False), r), False))
            if opts:
                memo[k] = min(opts, key=lambda o: (o[0], not o[1]))
        return memo[k][0] if memo[k] else None

    total = best(0, 0, 0)
    if total is None:
        return None
    pat, used, run = [], 0, 0
    for j in range(T):
        hold = memo[(j, used, run)][1]
        pat.append(hold)
        used, run = (used + 1, run + 1) if hold else (used, 0)
    return total, pat


def _add(a, b):
    return tuple(x + y for x, y in zip(a, b)) if b else a


def _place(ok, rank, H, A, spread):
    """Smallest peak rank, then (spread only) the most even spacing, then rank sum, then the shortest longest hold."""
    T = len(ok)
    if spread:
        def cost(j, held, hold):
            return (abs(held * T - H * (j + 1)), rank[j] if hold else 0)
    else:
        def cost(j, held, hold):
            return (rank[j] if hold else 0,)
    for peak in sorted({rank[j] for j in range(T) if ok[j]}):
        sub = [ok[j] and rank[j] <= peak for j in range(T)]
        if most_holds(sub, A) < H:
            continue
        full = _solve(sub, H, A, cost)
        for cap in range(1, A + 1):
            got = _solve(sub, H, cap, cost)
            if got is not None and got[0] == full[0]:
                return peak, got[0], got[1]
    return None


def foh_schedule(profile, quantile, max_hold, placement):
    """Fresh-or-Hold: the steps that run."""
    T = len(profile["h"])
    rows = torch.tensor([r["cmer"] for r in profile["runs"]], dtype=torch.float64)
    ranks = region_ranks(torch.quantile(rows, 0.95, dim=0).tolist())
    A, n = max(1, int(max_hold)), len(ranks)
    limit = sorted(ranks)[max(1, math.ceil(n * float(quantile))) - 1]
    rank = [_step_rank(j, T, ranks) for j in range(T)]
    ok = [j > 0 and rank[j] <= limit for j in range(T)]
    if profile["sigma0"] <= TINY and T > 1:
        ok[1] = False
    H = most_holds(ok, A)
    if H == 0:
        return list(range(T)), ranks
    got = None
    if placement == "localized":
        for length in range(1, n + 1):
            found = []
            for b in range(n - length + 1):
                sub = [ok[j] and j * n >= b * T and (j + 1) * n <= (b + length) * T for j in range(T)]
                if most_holds(sub, A) >= H:
                    p = _place(sub, rank, H, A, False)
                    if p is not None:
                        found.append((p[0], p[1], b, [not v for v in p[2]], p[2]))
            if found:
                got = min(found)[4]
                break
    if got is None:
        got = _place(ok, rank, H, A, placement == "distributed")[2]
    return [j for j in range(T) if not got[j]], ranks


# ----------------------------------------------------------------------------------------------- calibration profiles

def grid_hash(ss):
    ss = [0.0 if abs(v) <= TINY else v for v in ss]     # an inversion grid and its reverse are matched by this name
    return hashlib.sha256(",".join(f"{float(v):.5f}" for v in ss).encode()).hexdigest()[:12]


def profile_path(name, kind, ss):
    import folder_paths
    from .runlog import safe_tag
    root = os.path.realpath(os.path.join(folder_paths.get_output_directory(), SUB))
    p = os.path.realpath(os.path.join(root, f"{safe_tag(name)[:80] or 'auto'}-{safe_tag(kind)[:40]}-{len(ss) - 1}-{grid_hash(ss)}.json"))
    if os.path.dirname(p) != root:
        raise ValueError(f"{LOG} bad profile name")
    return p


def _numbers(v, n):
    return isinstance(v, list) and len(v) == n and all(isinstance(a, (int, float)) and math.isfinite(a) for a in v)


def load_profile(path, T):
    """The saved calibration, or None when there is none or it does not have the expected shape."""
    try:
        with open(path, encoding="utf-8") as f:
            p = json.load(f)
        ok = _numbers(p["h"], T) and isinstance(p["sigma0"], (int, float)) and len(p["runs"]) > 0 and all(
            _numbers(r["secant"], T) and _numbers(r["change"], T) and _numbers(r["cmer"], T) and len(r["dist"]) == T
            and all(_numbers(d, T) for d in r["dist"]) for r in p["runs"])
        return p if ok else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def save_profile(path, prof):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(prof, f)
    os.replace(tmp, path)


def _strided(parts):
    flat = torch.cat([p.detach().reshape(-1).float() for p in parts])
    step = max(1, flat.numel() // SIG)
    return flat[::step][:SIG].clone()


def _rms(a, b):
    return float((a - b).square().mean().sqrt())


def summarize_run(xs, vs, os_, ss):
    """One uncached run -> its calibration row. xs[i]; vs[stream][i], os_[stream][i]: signatures of v and clean estimate."""
    T = len(ss) - 1
    X = torch.stack(xs).double()
    dist = (torch.cdist(X, X) / math.sqrt(X.shape[1])).tolist()
    sec, chg, cm = [0.0] * T, [0.0] * T, [0.0] * T
    for key in vs:
        v, o = vs[key], os_[key]
        for i in range(1, T):
            if v[i] is not None and v[i - 1] is not None:
                sec[i] += _rms(v[i], v[i - 1]) / max(dist[i][i - 1], 1e-8) / len(vs)
                chg[i] += float((v[i] - v[i - 1]).abs().mean()) / len(vs)
            cm[i] += _rms(o[i], o[i - 1]) / (_rms(o[-1], o[i - 1]) + 1e-8) / len(vs)
    if T > 2 and ss[0] <= TINY:        # no usable output near sigma 0: the first change is taken from the next one
        sec[1], chg[1] = sec[2], chg[2]
    r = lambda row: [float(f"{a:.6g}") for a in row]
    return {"secant": r(sec), "change": r(chg), "cmer": r(cm), "dist": [r(d) for d in dist]}


# ----------------------------------------------------------------------------------------------- output forecasts

class Outputs:
    """The last outputs of one stream (lists of parts). forecast() follows HoltSeer; hold() is the last output."""

    def __init__(self, holt, window=3, alpha=0.8, beta=0.3, gamma=0.3):
        self.holt, self.window, self.a, self.b, self.g = holt, window, alpha, beta, gamma
        self.hist = []

    def push(self, i, parts):
        if self.hist and self.hist[-1][0] == i:
            self.hist.pop()
        self.hist.append((i, [p.detach().clone() for p in parts]))
        del self.hist[:-(self.window if self.holt else 1)]

    def forecast(self, i):
        H = [h[1] for h in self.hist]
        if not self.holt or len(H) < self.window:
            return [p.clone() for p in H[-1]]
        out = []
        for parts in zip(*H):
            level, trend = parts[0], (parts[-1] - parts[0]) / (self.window - 1)
            for y in parts[1:]:
                new = self.a * y + (1 - self.a) * (level + trend)
                trend = self.b * (new - level) + (1 - self.b) * trend
                level = new
            out.append(level + self.g * trend)
        self.push(i, out)
        return out


# ----------------------------------------------------------------------------------------------- the cache

class PlanState:
    def __init__(self, planner, full_steps, reuse, profile_name, kind, calibration_runs, recalibrate, log_tag="",
                 node="BudgetCache", quantile=0.5, max_hold=3, split_inversion=True, max_consecutive=0):
        self.cap = max(0, int(max_consecutive))
        self.planner, self.full_steps, self.reuse = planner, int(full_steps), reuse
        self.name, self.kind = str(profile_name or "auto"), kind
        self.need = max(1, int(calibration_runs))
        self.fresh = bool(recalibrate)
        self.log_tag, self.node = str(log_tag or ""), node
        self.quantile, self.max_hold, self.split = quantile, max_hold, split_inversion
        self.block = None               # feature_cache state for the block residual mode
        self.reset()

    def reset(self):
        self.ss = None
        self.last_i = -1
        self.decision = {}
        self.out = {}
        self.stats = {"full": 0, "skip": 0, "sub": 0}
        self.rec = None
        self.plan = None
        self.note = ""

    def start(self, ss):
        self.reset()
        self.ss = ss
        T = len(ss) - 1
        self.T = T
        self.h = [abs(ss[i + 1] - ss[i]) for i in range(T)]
        self.path = profile_path(self.name, self.kind, ss)
        if self.planner == "uniform":
            self.plan = ("fixed", self._uniform(T))
            return
        prof = None if self.fresh else load_profile(self.path, T)
        self.prof = prof
        if T < 5 or T > MAX_STEPS:
            self.note = f"{T} steps: nothing to plan, every step runs"
            self.plan = ("fixed", set(range(T)))
            return
        if prof is None or len(prof["runs"]) < self.need:
            have = 0 if prof is None else len(prof["runs"])
            self.rec = {"x": [None] * T, "v": {}, "o": {}}
            self.note = f"calibration run {have + 1} of {self.need} (every step runs)"
            self.plan = ("fixed", set(range(T)))
            return
        if self.planner == "price":
            B = clamp_budget(T, self.full_steps)
            self.plan = ("price", PricePlan(price_table(prof, B), B))
        elif self.planner == "dart":
            twin = load_profile(profile_path(self.name, self.kind, ss[::-1]), T) if self.split else None
            a, pair = dart_schedule(prof, self.full_steps, twin)
            if pair:
                self.note = f"budget shared with the reverse pass: {pair[0]} here, {pair[1]} there"
            self.plan = ("fixed", set(a))
        else:
            a, _ = foh_schedule(prof, self.quantile, self.max_hold, self.planner)
            self.plan = ("fixed", set(a))

    def _uniform(self, T):
        if T < 5:
            return set(range(T))
        return set(range(T)) - uniform_skips(T, clamp_budget(T, self.full_steps))

    def decide(self, i, parts):
        if i not in self.decision:
            kind, p = self.plan
            run = 0
            while self.decision.get(i - 1 - run) is False:
                run += 1
            if self.cap and run >= self.cap:        # the skip cap; the planner keeps the skip for a later step
                if kind == "price":
                    p.x_q = _strided(parts)
                self.decision[i] = True
            else:
                self.decision[i] = p.step(i, _strided(parts)) if kind == "price" else i in p
        return self.decision[i]

    def record(self, key, i, parts, d, den):
        r = self.rec
        r["x"][i] = _strided(parts).cpu()
        r["v"].setdefault(key, [None] * self.T)[i] = None if d is None else _strided(d).cpu()
        r["o"].setdefault(key, [None] * self.T)[i] = _strided(den).cpu()

    def finish(self):
        st = self.stats
        tot = st["full"] + st["skip"]
        if not tot:
            self.reset()
            return
        if self.rec is not None:
            streams = {k: v for k, v in self.rec["o"].items() if all(a is not None for a in v)}
            if streams and all(a is not None for a in self.rec["x"]):
                row = summarize_run(self.rec["x"], {k: self.rec["v"][k] for k in streams}, streams, self.ss)
                prof = self.prof or {"schema": 1, "model": self.kind, "h": self.h, "sigma0": self.ss[0], "runs": []}
                prof["runs"] = (prof["runs"] + [row])[-MAX_RUNS:]
                save_profile(self.path, prof)
                self.fresh = False      # "calibrate again" replaces the old profile once per queued run
                self.note += f"; saved to {SUB}/{os.path.basename(self.path)}"
            else:
                self.note += "; not saved (the run did not cover every step)"
        steps = sorted(self.decision)
        extra = sum(self.decision.values()) - clamp_budget(self.T, self.full_steps) if self.cap and self.rec is None and self.T >= 5 else 0
        if extra > 0:
            self.note = (self.note + "; " if self.note else "") + f"the skip cap of {self.cap} added {extra} full steps to the budget"
        pat = "".join("#" if self.decision[k] else "." for k in steps)
        msg = (f"{LOG} {self.node}: {sum(self.decision.values())} of {len(steps)} steps ran in full [{pat}]"
               + (f"; {st['sub']} in-between calls ran in full" if st["sub"] else "") + (f"; {self.note}" if self.note else ""))
        print(msg)
        if self.log_tag:
            from .runlog import emit
            emit(self.log_tag, self.node, msg, compute_fraction=st["full"] / tot,
                 metrics={"calls_full": st["full"], "calls_skipped": st["skip"], "calibration": self.rec is not None},
                 settings={"planner": self.planner, "full_steps": self.full_steps, "reuse": self.reuse},
                 events=[{"step": k, "full": bool(self.decision[k])} for k in steps])
        self.reset()


def make_wrapper(st, prev=None):
    def run(apply_model, args):
        return prev(apply_model, args) if prev is not None else apply_model(args["input"], args["timestep"], **args["c"])

    def wrapper(apply_model, args):
        x, c = args["input"], args["c"]
        to = c.get("transformer_options", {})
        grid, sigma = to.get("sample_sigmas"), _sig(args["timestep"])
        if grid is None:
            return run(apply_model, args)
        ss = [float(v) for v in grid.detach().flatten().float().cpu()]
        if len(ss) < 2:
            return run(apply_model, args)
        i = min(range(len(ss) - 1), key=lambda k: abs(ss[k] - sigma))
        if abs(ss[i] - sigma) > max(1e-5, 1e-4 * abs(sigma)):
            if st.block is not None:
                st.block.forced = True
            st.stats["sub"] += 1
            st.stats["full"] += 1
            return run(apply_model, args)
        if st.ss != ss or i < st.last_i:
            st.finish()
            st.start(ss)
        st.last_i = i
        parts, rebuild, _ = _segments(x, getattr(getattr(apply_model, "__self__", None), "latent_shapes", None))
        key = tuple(to.get("cond_or_uncond", ()) or ()) + tuple(str(u) for u in (to.get("uuids", ()) or ()))
        full = st.decide(i, parts)
        if st.block is not None:
            st.block.forced = full
            st.stats["full" if full else "skip"] += 1
            out = run(apply_model, args)
            if st.rec is not None:
                q = _segments(out, getattr(getattr(apply_model, "__self__", None), "latent_shapes", None))[0]
                st.record(key, i, parts, [(a - b) / sigma for a, b in zip(parts, q)] if sigma > TINY else None, q)
            return out
        hist = st.out.get(key)
        fits = hist is not None and hist.hist and [p.shape for p in hist.hist[-1][1]] == [p.shape for p in parts]
        if not full and fits and sigma > TINY:
            st.stats["skip"] += 1
            return rebuild([p - sigma * d.to(p) for p, d in zip(parts, hist.forecast(i))])
        st.decision[i] = True
        out = run(apply_model, args)
        st.stats["full"] += 1
        q = _segments(out, getattr(getattr(apply_model, "__self__", None), "latent_shapes", None))[0]
        d = [(a - b) / sigma for a, b in zip(parts, q)] if sigma > TINY else None
        if st.rec is not None:
            st.record(key, i, parts, d, q)
        if d is not None:
            if not fits:
                hist = st.out[key] = Outputs(st.reuse == "output forecast (Holt)")
            hist.push(i, d)
        return out
    return wrapper


def apply_plan_cache(model, planner, full_steps, reuse="output forecast (Holt)", profile="auto", calibration_runs=1,
                     recalibrate=False, log_tag="", node="BudgetCache", quantile=0.5, max_hold=3, split_inversion=True,
                     max_consecutive=0):
    kind = type(model.model).__name__
    st = PlanState(planner, full_steps, reuse, profile, kind, calibration_runs, recalibrate, log_tag, node, quantile,
                   max_hold, split_inversion, max_consecutive)
    if reuse == "block residual (PRICE)":
        from .feature_cache import CacheState, apply_cache

        class Forced(CacheState):
            forced = True

            def is_anchor(self, i, n):
                return self.forced
        made = []

        def factory(*a, **k):
            made.append(Forced(*a, **k))
            return made[0]
        m = apply_cache(model, groups=1, order=0, calibrate=False, state_cls=factory)
        if made:
            st.block = made[0]
        else:
            m = model.clone()
            print(f"{LOG} no block list on this model; using the output forecast instead")
            st.reuse = "output forecast (Holt)"
    else:
        m = model.clone()
    m.set_model_unet_function_wrapper(make_wrapper(st, m.model_options.get("model_function_wrapper")))
    from .runlog import attach_flush
    attach_flush(m, "zld_plan_cache", st.reset, st.finish)
    return m
