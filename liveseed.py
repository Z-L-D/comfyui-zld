# liveseed.py
#
# LiveSeed (arXiv 2612.00114): the entropy of a diffusion model's self- or
# joint-attention in the first denoising steps predicts how good a seed's
# finished image will be. One scalar per attention call ("block") b and
# step t:
#
#     eta_{b,t,h,i} = -1/ln K * sum_j A_ij ln A_ij        (row entropy, Eq. 2)
#     E_{b,t}      = mean over heads h and query rows i   (in [0, 1])
#
# The two CFG branches are averaged. At an exit step s the readings with
# t <= s are standardised across the candidate pool (Eq. 3) and combined
# with calibrated weights (LiveSeed-Max, Eq. 5: ridge regression fitted on
# pools of seeds so that the top-scored seed is the one a judge rates best,
# Eq. 6). Readings, signs and weights are backbone-specific, so the scorer
# needs a calibration profile made on the same model:
#
#   LiveSeedCalibrationSampler  runs every candidate to the end, records the
#       readings, scores the finished x0 with a judge (the Seed Pruning
#       scorers), appends the pool to output/zld_liveseed/<name>.json and
#       returns the judge's best candidate. Run it on many prompts (paper:
#       200 prompts x 10 seeds).
#   LiveSeedScorer  used by the Seed Pruning Sampler: fits the ridge weights
#       from the profile for the exit step, scores the whole pool at once.
#
# Differences from the paper:
#   * entropy is computed exactly, but on a fixed, evenly spaced subset of
#     query rows (query_rows) instead of all rows, and the attention mask is
#     ignored;
#   * attention calls are numbered in call order inside each model forward,
#     so a profile only fits the model (and block layout) it was made on;
#   * judges are the pack's proxy scorers (latent / decoded detail, CLIP
#     vision similarity), not HPSv2.1.

import json
import math
import os

import torch

LOG = "[ZLD][LiveSeed]"

RECORDER_KEY = "zld_liveseed_recorder"


# ----------------------------------------------------------------------------
# entropy reading
# ----------------------------------------------------------------------------

def _bhnd(t, heads, skip_reshape):
    if skip_reshape:
        return t
    b, n, inner = t.shape
    return t.reshape(b, n, heads, inner // heads).transpose(1, 2)


def row_entropy(q, k, heads, skip_reshape, rows, scale=None, max_keys_chunk=8192):
    """
    Normalised Shannon entropy of softmax(q k^T * scale) rows, averaged over
    batch, heads and the selected query rows. Exact per row (logsumexp form),
    keys processed in chunks.
    """
    qh = _bhnd(q, heads, skip_reshape)
    kh = _bhnd(k, heads, skip_reshape)
    if kh.shape[1] != qh.shape[1]:          # grouped-query attention
        kh = kh.repeat_interleave(qh.shape[1] // kh.shape[1], dim=1)
    n_q, n_k, d = qh.shape[2], kh.shape[2], qh.shape[3]
    if n_k < 2:
        return None
    idx = rows_index(n_q, rows, qh.device)
    qs = qh[:, :, idx].float() * (scale if scale is not None else d ** -0.5)
    kf = kh.float()
    # pass 1: row max and logsumexp over key chunks
    m = None
    for a in range(0, n_k, max_keys_chunk):
        l = qs @ kf[:, :, a:a + max_keys_chunk].transpose(-1, -2)
        cm = l.amax(-1)
        m = cm if m is None else torch.maximum(m, cm)
    z = torch.zeros_like(m)
    el = torch.zeros_like(m)
    for a in range(0, n_k, max_keys_chunk):
        l = qs @ kf[:, :, a:a + max_keys_chunk].transpose(-1, -2)
        e = torch.exp(l - m[..., None])
        z += e.sum(-1)
        el += (e * l).sum(-1)
    lse = m + torch.log(z)
    ent = lse - el / z                       # -sum p ln p
    ent = ent / math.log(n_k)
    return float(ent.mean())


def rows_index(n, rows, device):
    if rows <= 0 or rows >= n:
        return torch.arange(n, device=device)
    return torch.linspace(0, n - 1, rows, device=device).round().long()


class EntropyRecorder:
    """
    Collects E[cand][step][block]. Installed through model_options: an
    attention override (chained onto any existing one) records readings,
    a model_function_wrapper resets the per-forward call counter.
    """

    def __init__(self, max_step, query_rows=256, self_only=True):
        self.max_step = int(max_step)
        self.rows = int(query_rows)
        self.self_only = bool(self_only)
        self.current = None
        self.data = {}            # cand -> {step: [sum per block], ...}
        self.counts = {}          # cand -> {step: [n per block]}
        self._call = 0
        self._step = None
        self.n_blocks = 0

    # -- state ---------------------------------------------------------------
    def set_candidate(self, cid):
        self.current = cid

    def readings(self, cid, up_to_step):
        """{(step, block): value} for steps <= up_to_step."""
        out = {}
        for t, vals in self.data.get(cid, {}).items():
            if t > up_to_step:
                continue
            cnt = self.counts[cid][t]
            for b, v in enumerate(vals):
                if cnt[b] > 0:
                    out[(t, b)] = v / cnt[b]
        return out

    def drop(self, cid):
        self.data.pop(cid, None)
        self.counts.pop(cid, None)

    # -- hooks ---------------------------------------------------------------
    def _locate(self, to):
        from .guidance_utils import schedule_position
        sig = to.get("sigmas")
        if sig is None:
            return None
        step, total, on_boundary = schedule_position(sig, {"transformer_options": to})
        if step is None or not on_boundary or step > self.max_step:
            return None
        return step

    def begin_forward(self, transformer_options):
        self._call = 0
        self._step = self._locate(transformer_options or {}) if self.current is not None else None

    def record(self, q, k, heads, kwargs):
        b = self._call
        self._call += 1
        if self._step is None or self.current is None:
            return
        sr = bool(kwargs.get("skip_reshape", False))
        nq = q.shape[2] if sr else q.shape[1]
        nk = k.shape[2] if sr else k.shape[1]
        if self.self_only and nq != nk:
            return
        with torch.no_grad():
            e = row_entropy(q, k, heads, sr, self.rows, kwargs.get("scale"))
        if e is None:
            return
        d = self.data.setdefault(self.current, {}).setdefault(self._step, [])
        c = self.counts.setdefault(self.current, {}).setdefault(self._step, [])
        while len(d) <= b:
            d.append(0.0)
            c.append(0)
        d[b] += e
        c[b] += 1
        self.n_blocks = max(self.n_blocks, b + 1)

    def install(self, model_options):
        """Copy of model_options with the recorder hooks chained in."""
        mo = dict(model_options or {})
        to = dict(mo.get("transformer_options", {}))
        prev = to.get("optimized_attention_override")
        rec = self

        def override(func, *args, **kwargs):
            if len(args) >= 4 and isinstance(args[0], torch.Tensor):
                try:
                    rec.record(args[0], args[1], args[3], kwargs)
                except Exception as ex:  # never break sampling for a reading
                    print(f"{LOG} reading skipped: {ex!r}"[:200])
            if prev is not None:
                return prev(func, *args, **kwargs)
            return func(*args, **kwargs)

        to["optimized_attention_override"] = override
        to[RECORDER_KEY] = self
        mo["transformer_options"] = to
        prev_wrap = mo.get("model_function_wrapper")

        def wrapper(apply_model, args):
            c = args.get("c", {})
            rec.begin_forward(c.get("transformer_options", {}))
            if prev_wrap is not None:
                return prev_wrap(apply_model, args)
            return apply_model(args["input"], args["timestep"], **c)

        mo["model_function_wrapper"] = wrapper
        return mo


# ----------------------------------------------------------------------------
# profile (calibration pools) and ridge fit
# ----------------------------------------------------------------------------

def profile_dir():
    try:
        import folder_paths
        d = os.path.join(folder_paths.get_output_directory(), "zld_liveseed")
    except Exception:
        d = os.path.join(os.getcwd(), "zld_liveseed")
    os.makedirs(d, exist_ok=True)
    return d


def profile_path(name):
    safe = "".join(ch for ch in name if ch.isalnum() or ch in "-_.") or "default"
    return os.path.join(profile_dir(), safe + ".json")


def load_profile(name):
    p = profile_path(name)
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)


def save_pool(name, pool, reset=False):
    prof = None if reset else load_profile(name)
    if prof is None:
        prof = {"pools": []}
    prof["pools"].append(pool)
    with open(profile_path(name), "w") as f:
        json.dump(prof, f)
    return len(prof["pools"])


def _zscore(v, eps=1e-6):
    """Standardise along dim 0 (across the pool)."""
    return (v - v.mean(0, keepdim=True)) / (v.std(0, unbiased=False, keepdim=True) + eps)


def _map_step(sig_use, cal_sigmas):
    """Calibration step index with the sigma nearest to sig_use."""
    best, bi = None, 0
    for i, s in enumerate(cal_sigmas):
        d = abs(float(s) - sig_use)
        if best is None or d < best:
            best, bi = d, i
    return bi


def pool_features(readings, steps_cal, n_blocks):
    """readings: list over candidates of {(t_cal, b): value}. -> [N, F] tensor (missing = pool mean)."""
    keys = [(t, b) for t in steps_cal for b in range(n_blocks)]
    X = torch.full((len(readings), len(keys)), float("nan"), dtype=torch.float64)
    for i, r in enumerate(readings):
        for j, key in enumerate(keys):
            if key in r:
                X[i, j] = r[key]
    col_mean = torch.nanmean(X, 0)
    X = torch.where(torch.isnan(X), col_mean.expand_as(X), X)
    X = torch.nan_to_num(X, nan=0.0)
    return _zscore(X)


def _gain(scores, y):
    return float(y[int(torch.argmax(scores))] - y.mean())


def fit_ridge(pools, exit_cal_step, n_blocks, lambdas=(0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)):
    """
    Within-pool ridge (LiveSeed-Max) on readings with t <= exit_cal_step.
    Lambda by leave-one-pool-out within-prompt gain (Eq. 6). -> (weights [F], lambda, cv_gain)
    """
    steps = list(range(exit_cal_step + 1))
    Xs, ys = [], []
    pools = [p for p in pools if all(math.isfinite(t) for t in p["targets"]) and len(set(p["targets"])) > 1]
    if not pools:
        raise ValueError(f"{LOG} the profile has no usable pools (judge scores were all equal or not finite).")
    for p in pools:
        rd = [{(int(k.split(",")[0]), int(k.split(",")[1])): v for k, v in c.items()} for c in p["readings"]]
        X = pool_features(rd, steps, n_blocks)
        y = _zscore(torch.tensor(p["targets"], dtype=torch.float64)[:, None])[:, 0]
        Xs.append(X)
        ys.append(y)

    def solve(idx, lam):
        X = torch.cat([Xs[i] for i in idx])
        y = torch.cat([ys[i] for i in idx])
        f = X.shape[1]
        return torch.linalg.solve(X.T @ X + lam * torch.eye(f, dtype=X.dtype), X.T @ y)

    best = None
    if len(Xs) >= 3:
        for lam in lambdas:
            g = 0.0
            for i in range(len(Xs)):
                w = solve([j for j in range(len(Xs)) if j != i], lam)
                g += _gain(Xs[i] @ w, ys[i])
            g /= len(Xs)
            if best is None or g > best[1]:
                best = (lam, g)
        lam, cv = best
    else:
        lam, cv = 10.0, float("nan")
    w = solve(list(range(len(Xs))), lam)
    return w, lam, cv


class LiveSeedScorer:
    """Pool scorer for the Seed Pruning Sampler (needs the EntropyRecorder installed)."""

    kind = "attention entropy (LiveSeed)"

    def __init__(self, profile_name, query_rows=256, self_only=True):
        self.profile_name = profile_name
        self.prof = load_profile(profile_name)
        if self.prof is None or not self.prof.get("pools"):
            raise ValueError(f"{LOG} no calibration profile '{profile_name}' at {profile_path(profile_name)}. "
                             "LiveSeed's weights are model-specific: run the LiveSeed Calibrate sampler on this model first.")
        self.rows = query_rows
        self.self_only = self_only
        self._cache = {}

    def recorder(self, max_step):
        return EntropyRecorder(max_step, self.rows, self.self_only)

    def score_pool(self, rec, cand_ids, exit_step, sigmas):
        pools = self.prof["pools"]
        cal_sig = pools[0]["sigmas"]
        n_blocks = pools[0]["n_blocks"]
        if rec.n_blocks and rec.n_blocks != n_blocks:
            raise ValueError(f"{LOG} profile '{self.profile_name}' was recorded with {n_blocks} attention calls per "
                             f"forward, this model makes {rec.n_blocks}. Use a profile made on this model.")
        exit_cal = _map_step(float(sigmas[exit_step]), cal_sig)
        exit_cal = min(exit_cal, min(p["max_step"] for p in pools))
        if exit_cal not in self._cache:
            self._cache[exit_cal] = fit_ridge(pools, exit_cal, n_blocks)
            w, lam, cv = self._cache[exit_cal]
            print(f"{LOG} ridge for calibration step {exit_cal}: {len(pools)} pools, lambda {lam}, "
                  f"leave-one-pool-out gain {cv:.3f} (judge std units)")
        w = self._cache[exit_cal][0]
        readings = []
        for cid in cand_ids:
            r = {}
            for (t, b), v in rec.readings(cid, exit_step).items():
                tc = _map_step(float(sigmas[t]), cal_sig)
                r[(tc, b)] = v
            readings.append(r)
        X = pool_features(readings, list(range(exit_cal + 1)), n_blocks)
        return [float(s) for s in (X @ w)]


# ----------------------------------------------------------------------------
# calibration sampler
# ----------------------------------------------------------------------------

from .sampler_wrappers import WrappedSampler  # noqa: E402


class LiveSeedCalibrationSampler(WrappedSampler):
    """
    Runs `candidates` seeds to the end (one after another), records attention
    entropy up to max_step, scores every finished x0 with `judge`, appends the
    pool to the profile and returns the judge's best sample.
    """

    def __init__(self, inner, candidates, max_step_fraction, judge, profile_name, reset, query_rows=256,
                 self_only=True, log_tag=""):
        super().__init__(inner)
        self.log_tag = str(log_tag or "")
        self.n = int(candidates)
        self.max_frac = float(max_step_fraction)
        self.judge = judge
        self.profile_name = profile_name
        self.reset = reset
        self.rows = query_rows
        self.self_only = self_only

    def sample(self, model_wrap, sigmas, extra_args, callback, noise, latent_image=None, denoise_mask=None,
               disable_pbar=False):
        from .guidance_utils import no_prefix_cache
        total = len(sigmas) - 1
        max_step = max(0, min(total - 1, int(round(self.max_frac * total))))
        rec = EntropyRecorder(max_step, self.rows, self.self_only)
        ea = dict(extra_args)
        ea["model_options"] = rec.install(no_prefix_cache(extra_args.get("model_options", {})))
        seed = int(extra_args.get("seed", 0) or 0)
        shapes = getattr(model_wrap.inner_model, "latent_shapes", None)
        outs, scores = [], []
        for i in range(self.n):
            if i == 0:
                z = noise
            else:
                gen = torch.Generator(device="cpu").manual_seed(seed + 1000003 * i)
                z = torch.randn(noise.shape, generator=gen, dtype=torch.float32).to(noise.device, noise.dtype)
            rec.set_candidate(i)
            store = {}

            def cb(step, x0, x, tot, _s=store):
                _s["x0"] = x0
                if callback is not None and i == 0:
                    callback(step, x0, x, tot)

            ea_i = dict(ea)
            ea_i["seed"] = seed + i
            y = self.inner.sample(model_wrap, sigmas, ea_i, cb, z, latent_image, denoise_mask, disable_pbar)
            scores.append(float(self.judge(y, shapes, model_wrap.inner_model)))
            if not math.isfinite(scores[-1]):
                print(f"{LOG}[calibrate] WARNING: judge returned {scores[-1]} for candidate {i}; this pool will be ignored by the fit")
            outs.append(y)
            print(f"{LOG}[calibrate] candidate {i}: judge {scores[-1]:.4f}, "
                  f"{len(rec.readings(i, max_step))} readings")
        rec.set_candidate(None)
        pool = {
            "sigmas": [float(s) for s in sigmas[:max_step + 1].tolist()],
            "max_step": max_step,
            "n_blocks": rec.n_blocks,
            "targets": scores,
            "readings": [{f"{t},{b}": v for (t, b), v in rec.readings(i, max_step).items()} for i in range(self.n)],
            "judge": getattr(self.judge, "kind", "custom"),
        }
        if rec.n_blocks == 0:
            print(f"{LOG}[calibrate] WARNING: no attention readings were recorded (does this model route attention "
                  "through ComfyUI's optimized_attention? ACE-Step / YuE need the attention bridge).")
        n_pools = save_pool(self.profile_name, pool, self.reset)
        best = max(range(self.n), key=lambda j: scores[j] if math.isfinite(scores[j]) else -1e30)
        print(f"{LOG}[calibrate] profile '{self.profile_name}' now has {n_pools} pools "
              f"({rec.n_blocks} attention calls per forward, readings to step {max_step}); returning candidate {best}")
        if self.log_tag:
            from .runlog import emit
            fin = [v for v in scores if math.isfinite(v)]
            emit(self.log_tag, "LiveSeedCalibrateSampler",
                 f"{LOG}[calibrate] {self.n} candidates, best {best}; profile '{self.profile_name}' has {n_pools} pools",
                 metrics={"candidates": self.n, "best_candidate": best,
                          "best_score": scores[best] if math.isfinite(scores[best]) else None,
                          "mean_score": sum(fin) / len(fin) if fin else None, "pools_in_profile": n_pools,
                          "attention_calls_per_forward": rec.n_blocks, "max_step": max_step,
                          "readings_per_candidate": sum(len(r) for r in pool["readings"]) / max(1, self.n)},
                 settings={"max_step_fraction": self.max_frac, "profile": self.profile_name, "reset": self.reset,
                           "query_rows": self.rows, "self_only": self.self_only, "judge": pool["judge"]},
                 events=[{"candidate": i, "score": v} for i, v in enumerate(scores)])
        return outs[best]
