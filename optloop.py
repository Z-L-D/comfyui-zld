# optloop.py
#
# OptLoop (arXiv 2612.28420): a static schedule that decides, for every step, how many loops a looped transformer
# runs (k in K_train) or whether the step is skipped and the previous active step's velocity reused (k = 0),
# under a latency budget. No official code was released; this follows the paper's Algorithm 1 (sec. 4.2).
#
#   Single-pass calibration on M prompts (12 in the paper), one full-depth Euler rollout each:
#       e_act_i(k)        += || v_i(k) - v_i(Kmax) ||^2                 for every k in K_train
#       e_cache_i(D, kl)  += || H[-D][kl] - v_i(Kmax) ||^2              D = 1..min(i-1, R_max), kl in K_train
#       (H = ring buffer of the last R_max steps' velocities at every depth), then averaged over M.
#   Latencies c(k) are measured and quantised so c(Kmax) = 100, c(0) = 0; budget B = floor(100 rho T).
#   Exact Markov DP over (step i, used budget b, skip run r, last active depth kl):
#       DP[1, c(k), 0, k]   = a_1 e_act_1(k)
#       DP[i, b, 0, k]      = min_{r', kl'} DP[i-1, b - c(k), r', kl'] + a_i e_act_i(k)
#       DP[i, b, r, kl]     = DP[i-1, b, r-1, kl] + a_i e_cache_i(r, kl)          (r >= 1)
#   then backtrack from the minimum over b <= B. Weights a_i = 1 (the paper's uniform choice).
#
# Here the "looped transformer" is any model patched by Loop Blocks (the pack's training-free looped blocks): each
# depth k is a separate forward with Loop Blocks' per-call depth, so calibration costs |K_train| calls per step
# (a native Looped-DiT reads every depth from one pass; that difference only affects calibration time). The run
# itself is the full-depth Euler rollout. At sampling time the schedule is applied by Loop Blocks' wrapper: depth k
# per step, and k = 0 returns x - sigma * d_cached for each stream (cond / uncond).

import json
import os
import re
import time

import torch
from tqdm.auto import trange

from .guidance_utils import split

LOG = "[ZLD][OptLoop]"
SUB = "zld_optloop"


def _safe(name):
    s = re.sub(r"[^A-Za-z0-9._-]", "_", (name or "").strip())[:80].strip("._")
    return s or "default"


def profile_path(name):
    try:
        import folder_paths
        base = folder_paths.get_output_directory()
    except Exception:  # noqa: BLE001
        base = os.path.join(os.getcwd(), "output")
    d = os.path.join(base, SUB)
    os.makedirs(d, exist_ok=True)
    p = os.path.realpath(os.path.join(d, _safe(name) + ".json"))
    if not p.startswith(os.path.realpath(d) + os.sep):
        raise ValueError(f"{LOG} bad profile name")
    return p


def parse_k(text):
    ks = sorted({int(v) for v in str(text).replace(" ", "").split(",") if v and int(v) > 0})
    if not ks:
        raise ValueError(f"{LOG} K_train needs at least one depth >= 1, e.g. '1,2,3,4'")
    return ks


def loop_state(extra_args):
    from .loop_blocks import STATE_KEY
    st = (extra_args.get("model_options", {}) or {}).get("transformer_options", {}).get(STATE_KEY)
    if st is None:
        raise ValueError(f"{LOG} the model must be patched by Loop Blocks first (Loop Blocks -> guider)")
    return st


def make_calibration_sampler(name, k_train="1,2,3,4", r_max=10):
    """A KSAMPLER (Euler at full depth) that records the OptLoop error tables and latencies into <name>.json."""
    import comfy.samplers
    ks = parse_k(k_train)
    kmax = ks[-1]
    r_max = max(1, int(r_max))

    @torch.no_grad()
    def sample(model, x, sigmas, extra_args=None, callback=None, disable=None):
        extra_args = {} if extra_args is None else extra_args
        st = loop_state(extra_args)
        s_in = x.new_ones([x.shape[0]])
        T = len(sigmas) - 1
        e_act = [[0.0] * len(ks) for _ in range(T)]
        e_cache = [[[0.0] * len(ks) for _ in range(r_max)] for _ in range(T)]
        times = {k: [] for k in ks}
        H = []
        for i in trange(T, disable=disable):
            sig = sigmas[i]
            v = {}
            den_full = None
            for k in ks:
                st.k_override = k
                try:
                    t0 = time.perf_counter()
                    d = model(x, sig * s_in, **extra_args)
                    if x.is_cuda:
                        torch.cuda.synchronize()
                    times[k].append(time.perf_counter() - t0)
                finally:
                    st.k_override = None
                v[k] = ((x - d) / sig).detach().float()
                if k == kmax:
                    den_full = d
            vf = v[kmax]
            for a, k in enumerate(ks):
                e_act[i][a] = float((v[k] - vf).pow(2).sum())
            for D in range(1, min(i, r_max) + 1):
                for a, k in enumerate(ks):
                    e_cache[i][D - 1][a] = float((H[-D][k] - vf).pow(2).sum())
            H.append(v)
            del H[:-r_max]
            if callback is not None:
                callback({"x": x, "i": i, "sigma": sigmas[i], "sigma_hat": sigmas[i], "denoised": den_full})
            x = x + (sigmas[i + 1] - sig) * vf.to(x)
        _accumulate(name, ks, r_max, T, e_act, e_cache, {k: sum(t) / len(t) for k, t in times.items()})
        return x

    return comfy.samplers.KSAMPLER(sample)


def _accumulate(name, ks, r_max, T, e_act, e_cache, lat):
    p = profile_path(name)
    data = None
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            data = json.load(f)
        if data.get("k_train") != ks or data.get("steps") != T or data.get("r_max") != r_max:
            print(f"{LOG} '{name}' was recorded with other settings (K {data.get('k_train')}, {data.get('steps')} "
                  f"steps, R_max {data.get('r_max')}); starting it again")
            data = None
    if data is None:
        data = {"format": 1, "k_train": ks, "steps": T, "r_max": r_max, "runs": 0,
                "e_act": [[0.0] * len(ks) for _ in range(T)],
                "e_cache": [[[0.0] * len(ks) for _ in range(r_max)] for _ in range(T)],
                "latency": {str(k): 0.0 for k in ks}}
    m = data["runs"]
    for i in range(T):
        for a in range(len(ks)):
            data["e_act"][i][a] += e_act[i][a]
            for D in range(r_max):
                data["e_cache"][i][D][a] += e_cache[i][D][a]
    for k in ks:
        data["latency"][str(k)] = (data["latency"][str(k)] * m + lat[k]) / (m + 1)
    data["runs"] = m + 1
    with open(p, "w", encoding="utf-8") as f:
        json.dump(data, f)
    print(f"{LOG} recorded run {m + 1} into '{name}' ({T} steps, K {ks}); latency per call: "
          + ", ".join(f"k={k}: {lat[k] * 1000:.1f} ms" for k in ks))


def quantised_costs(latency, ks):
    lk = {k: float(latency[str(k)]) for k in ks}
    top = max(lk[ks[-1]], 1e-12)
    return {k: max(1, int(round(100.0 * lk[k] / top))) for k in ks}


def solve(data, rho, weights=None, allow_skip=True, costs=None):
    """Exact Markov DP. Returns (schedule list of k per step (0 = skip), total error, used budget)."""
    ks = data["k_train"]
    T = data["steps"]
    R = data["r_max"] if allow_skip else 0
    M = max(1, data["runs"])
    ea = [[v / M for v in row] for row in data["e_act"]]
    ec = [[[v / M for v in row] for row in blk] for blk in data["e_cache"]]
    c = costs or quantised_costs(data["latency"], ks)
    B = int(100 * float(rho) * T)
    a = weights or [1.0] * T
    INF = float("inf")
    nk = len(ks)
    # DP over b as a dense tensor: [b, r, kl]
    dp = torch.full((B + 1, R + 1, nk), INF, dtype=torch.float64)
    back = []
    for j, k in enumerate(ks):
        if c[k] <= B:
            dp[c[k], 0, j] = min(float(dp[c[k], 0, j]), a[0] * ea[0][j])
    back.append(None)
    for i in range(1, T):
        new = torch.full_like(dp, INF)
        bp = {}
        best_prev, arg_prev = dp.reshape(B + 1, -1).min(1)        # min over (r', kl') for each b
        for j, k in enumerate(ks):
            ck = c[k]
            if ck > B:
                continue
            cand = best_prev[:B + 1 - ck] + a[i] * ea[i][j]
            new[ck:, 0, j] = cand
            bp[(0, j)] = arg_prev[:B + 1 - ck].clone()
        for r in range(1, R + 1):
            if r > i:
                break
            for j in range(nk):
                new[:, r, j] = dp[:, r - 1, j] + a[i] * ec[i][r - 1][j]
        dp = new
        back.append(bp)
    flat = dp.reshape(B + 1, -1)
    best = float(flat.min())
    if best == INF:
        raise ValueError(f"{LOG} budget {rho:.2f} is too small for even the cheapest schedule")
    idx = int(flat.argmin())
    b, rest = divmod(idx, (R + 1) * nk)
    r, j = divmod(rest, nk)
    sched = [0] * T
    for i in range(T - 1, -1, -1):
        if r == 0:
            sched[i] = ks[j]
            if i == 0:
                break
            prev = int(back[i][(0, j)][b - c[ks[j]]])
            b = b - c[ks[j]]
            r, j = divmod(prev, nk)
        else:
            sched[i] = 0
            r -= 1
    return sched, best, sum(c[k] for k in sched if k > 0)


def make_schedule(name, rho, allow_skip=True):
    p = profile_path(name)
    if not os.path.exists(p):
        raise ValueError(f"{LOG} no calibration '{name}': run OptLoop Calibrate first")
    with open(p, encoding="utf-8") as f:
        data = json.load(f)
    sched, err, used = solve(data, rho, allow_skip=allow_skip)
    c = quantised_costs(data["latency"], data["k_train"])
    T = data["steps"]
    rep = (f"{LOG} '{name}' ({data['runs']} calibration runs, {T} steps, K {data['k_train']}, costs {c}): budget "
           f"{rho:.0%} -> used {used / (100.0 * T):.0%} of full-depth latency; {sched.count(0)} skipped steps; "
           f"schedule {sched}")
    return {"steps": T, "k": sched}, rep


def apply_schedule(model, schedule):
    from .loop_blocks import STATE_KEY, SCHEDULE_KEY
    if model.model_options.get("transformer_options", {}).get(STATE_KEY) is None:
        raise ValueError(f"{LOG} the model must be patched by Loop Blocks first")
    m = model.clone()
    to = dict(m.model_options.get("transformer_options", {}))
    to[SCHEDULE_KEY] = {"steps": int(schedule["steps"]), "k": [int(k) for k in schedule["k"]]}
    m.model_options["transformer_options"] = to
    return m
