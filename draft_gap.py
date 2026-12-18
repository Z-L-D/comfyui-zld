# draft_gap.py
#
# Draft the Gap (arXiv 2612.26392, "Faster Diffusion Sampling by Predicting the Response to Noise").
#
# Samplers that rebuild every state from a clean estimate and fresh noise (MiniMax H3's distilled 8-call
# schedule, LCM-style samplers) can skip model calls by reusing the last clean estimate c_k. The paper adds a
# tiny linear "Draft Head" that predicts the clean estimate the skipped calls would have produced, using the
# sampler's own already-drawn noise:
#
#     h = [c_k, c_k - c_{k-1}, x_{k+1}, z_{k+2}]            per latent site, 4 x C features (C = 24 on H3)
#     c^_{k+2} = c_k + h B*                                  one (4C x C) matrix shared over sites and durations
#     x_{k+3} = (1 - sigma_{k+3}) c^_{k+2} + sigma_{k+3} z_{k+3}
#
# On H3 the paper keeps calls 1, 2, 3, 4, 7, 8 of 8 (skips 5 and 6), so k is call 4 and the head replaces c6.
# Because H3 re-noises the clean estimate from scratch, the interval weights of eq. (2) are (0, 1): only the last
# skipped estimate matters, and the correction has to reach the model *before* call 7, which is what this
# sampler does.
#
# Fitting (paper eq. 6-7), all from sufficient statistics so recording runs can be accumulated:
#     G = X^T X,  B = (G + lambda diag(G))^-1 X^T (Y - X A),  M = A + B       (A selects c_k; lambda = 1e-3)
#     P = M^T G M,  Q = Y^T Y,  C = P^-1/2 (P^1/2 Q P^1/2)^1/2 P^-1/2         (symmetric transport map)
#     B* = 1/2 (M + M C) - A                                                   ("midpoint" calibration)
# The paper fits in double precision on 32 trajectories (16 development scenes x 2 seeds).
#
# How to use it here:
#   1. Run the sampler with mode "record" on your own prompts (full calls; it saves G, X^T Y, Y^T Y to
#      output/zld_draftgap/<head_name>.safetensors and accumulates over runs). The output of a record run is
#      identical to ComfyUI's "lcm" sampler with the same seed.
#   2. Switch to mode "draft": it loads the statistics, fits B* and skips the gap calls.
#   "matched reuse" is the paper's control (c^ = c_k, same positions, same draws).
#
# Audio (H3): the paper reuses the audio clean estimate from call k and re-noises it at a modified audio time
# (5/12 at call 7 and 5/24 at call 8, instead of the stock 1/4 and 1/8). ComfyUI carries H3's audio stream on
# the video schedule inside the sampler (ModelSamplingAV), so a per-call audio time can't be set without
# bypassing that carry. Here the audio clean estimate from call k is reused (as in the paper) but re-noised at
# the stock audio time. This is the one known difference from the paper's H3 configuration.
#
# Generalisations (ours): any call count and gap position (gap_start), a one-call gap (skip_calls = 1: features
# [c_k, c_k - c_{k-1}, x_{k+1}], no internal draw), and single-stream models (the head then covers all channels).
# The head file records the channel count, gap and call count; a mismatch is refused.

import math
import os
import re

import torch
from tqdm.auto import trange

import comfy.samplers
from comfy.k_diffusion.sampling import default_noise_sampler

from . import guidance_utils as gu

LOG = "[ZLD][DraftGap]"
SUB = "zld_draftgap"
MODES = ("draft", "record", "matched reuse", "full (no record)")
CALIBRATIONS = ("midpoint (paper)", "none", "full transport")
FORMAT = 1


def _safe(name):
    s = re.sub(r"[^A-Za-z0-9._-]", "_", (name or "").strip())[:80].strip("._")
    return s or "default"


def head_path(name):
    try:
        import folder_paths
        base = folder_paths.get_output_directory()
    except Exception:  # noqa: BLE001
        base = os.path.join(os.getcwd(), "output")
    d = os.path.join(base, SUB)
    os.makedirs(d, exist_ok=True)
    p = os.path.realpath(os.path.join(d, _safe(name) + ".safetensors"))
    if not p.startswith(os.path.realpath(d) + os.sep):
        raise ValueError(f"{LOG} bad head name")
    return p


# --------------------------------------------------------------------------- statistics + fit

class Stats:
    """Running sums for the ridge fit, in float64."""

    def __init__(self, F, C, meta):
        self.F, self.C = F, C
        self.G = torch.zeros(F, F, dtype=torch.float64)
        self.XtY = torch.zeros(F, C, dtype=torch.float64)
        self.YtY = torch.zeros(C, C, dtype=torch.float64)
        self.n = 0
        self.runs = 0
        self.meta = dict(meta)

    def add(self, X, Y):
        X = X.detach().double().cpu()
        Y = Y.detach().double().cpu()
        self.G += X.T @ X
        self.XtY += X.T @ Y
        self.YtY += Y.T @ Y
        self.n += X.shape[0]

    def save(self, path):
        from safetensors.torch import save_file
        meta = {k: str(v) for k, v in self.meta.items()}
        meta.update(format=str(FORMAT), rows=str(self.n), runs=str(self.runs), F=str(self.F), C=str(self.C))
        save_file({"G": self.G.contiguous(), "XtY": self.XtY.contiguous(), "YtY": self.YtY.contiguous()}, path,
                  metadata=meta)

    @classmethod
    def load(cls, path):
        from safetensors import safe_open
        with safe_open(path, framework="pt") as f:
            meta = dict(f.metadata() or {})
            G, XtY, YtY = f.get_tensor("G"), f.get_tensor("XtY"), f.get_tensor("YtY")
        s = cls(int(meta["F"]), int(meta["C"]), {k: v for k, v in meta.items()
                                                  if k not in ("format", "rows", "runs", "F", "C")})
        s.G, s.XtY, s.YtY = G.double(), XtY.double(), YtY.double()
        s.n, s.runs = int(meta.get("rows", 0)), int(meta.get("runs", 0))
        return s


def _psd_pow(S, p, eps=1e-12):
    S = 0.5 * (S + S.T)
    w, V = torch.linalg.eigh(S)
    w = w.clamp_min(eps * max(float(w.max()), 1e-30))
    return (V * w.pow(p)) @ V.T


def fit(stats, ridge=1e-3, calibration="midpoint (paper)"):
    """Returns B* (F x C) such that c^ = c_k + h B*, plus a report dict (training residuals from the sums)."""
    F, C = stats.F, stats.C
    G, XtY, YtY = stats.G, stats.XtY, stats.YtY
    A = torch.zeros(F, C, dtype=torch.float64)
    A[:C, :C] = torch.eye(C, dtype=torch.float64)
    reg = G + ridge * torch.diag(torch.diagonal(G))
    B = torch.linalg.solve(reg, XtY - G @ A)
    M = A + B

    def sse(Mx):   # ||Y - X Mx||^2 from the sums
        return float(torch.trace(YtY) - 2 * torch.trace(Mx.T @ XtY) + torch.trace(Mx.T @ G @ Mx))

    if calibration == "none":
        Mf = M
    else:
        P = M.T @ G @ M
        Ph = _psd_pow(P, 0.5)
        Pih = _psd_pow(P, -0.5)
        Cm = Pih @ _psd_pow(Ph @ YtY @ Ph, 0.5) @ Pih
        Mf = 0.5 * (M + M @ Cm) if calibration.startswith("midpoint") else M @ Cm
    n = max(stats.n, 1)
    rep = dict(rows=stats.n, runs=stats.runs, rmse_reuse=math.sqrt(max(sse(A), 0) / (n * C)),
               rmse_fit=math.sqrt(max(sse(M), 0) / (n * C)), rmse_calibrated=math.sqrt(max(sse(Mf), 0) / (n * C)))
    return (Mf - A).float(), rep


# --------------------------------------------------------------------------- sampler

def _rows(t):
    """[B, C, *sites] -> [B * sites, C]"""
    return t.movedim(1, -1).reshape(-1, t.shape[1])


def _features(ck, ckm1, xk1, zk2):
    feats = [ck, ck - ckm1, xk1] + ([zk2] if zk2 is not None else [])
    return torch.cat([_rows(f.float()) for f in feats], dim=1)


def _expected_meta(shapes, C, n_calls, gap_start, skip):
    return dict(channels=C, n_calls=n_calls, gap_start=gap_start, skip=skip,
                streams=(len(shapes) if shapes else 1))


def make_sampler(mode, head_name, gap_start, skip, ridge, calibration, log_tag=""):
    return comfy.samplers.KSAMPLER(run, extra_options=dict(mode=mode, head_name=head_name, gap_start=int(gap_start),
                                                           skip=int(skip), ridge=float(ridge),
                                                           calibration=calibration, log_tag=log_tag))


@torch.no_grad()
def run(model, x, sigmas, extra_args=None, callback=None, disable=None, mode="draft", head_name="h3_draft",
        gap_start=5, skip=2, ridge=1e-3, calibration="midpoint (paper)", log_tag=""):
    """The sampling loop (also records rows in mode 'record')."""
    import time
    t0 = time.time()
    extra_args = {} if extra_args is None else extra_args
    seed = extra_args.get("seed", None)
    noise_sampler = default_noise_sampler(x, seed=seed)
    s_in = x.new_ones([x.shape[0]])
    n = len(sigmas) - 1
    model_sampling = model.inner_model.model_patcher.get_model_object("model_sampling")
    shapes = getattr(getattr(model.inner_model, "inner_model", None), "latent_shapes", None)
    shapes = shapes if shapes is not None and len(shapes) > 1 else None

    k = gap_start - 2
    skipped = list(range(k + 1, k + 1 + skip))
    if skip not in (1, 2):
        raise ValueError(f"{LOG} skip_calls must be 1 or 2.")
    if k < 1 or skipped[-1] >= n - 1:
        raise ValueError(f"{LOG} gap_start {gap_start} with {skip} skipped call(s) does not fit {n} calls: the gap "
                         f"needs two computed calls before it and at least one after it.")
    target = k + skip
    C = gu.split(x, shapes)[0].shape[1]
    F = (4 if skip == 2 else 3) * C
    path = head_path(head_name)
    meta = _expected_meta(shapes, C, n, gap_start, skip)

    def check(st):
        for kk, v in meta.items():
            if str(st.meta.get(kk)) != str(v):
                raise ValueError(f"{LOG} head '{_safe(head_name)}' was recorded with {kk}={st.meta.get(kk)}, this run "
                                 f"has {kk}={v}. Use a head recorded for this configuration (or another head_name).")

    head, rep = None, None
    if mode == "draft":
        if not os.path.exists(path):
            raise ValueError(f"{LOG} no head '{_safe(head_name)}' yet: run mode 'record' first.")
        st = Stats.load(path)
        check(st)
        head, rep = fit(st, ridge=ridge, calibration=calibration)
        head = head.to(x.device)
        print(f"{LOG} head '{_safe(head_name)}': {rep['rows']} rows from {rep['runs']} runs; train RMSE "
              f"reuse {rep['rmse_reuse']:.4f}, fit {rep['rmse_fit']:.4f}, {calibration} {rep['rmse_calibrated']:.4f}")

    drafting = mode in ("draft", "matched reuse")
    c_hist, x_hist, z_hist = {}, {}, {}
    calls = 0
    for i in trange(n, disable=disable):
        denoised = None
        x_hist[i] = x
        if drafting and i in skipped:
            if i == target:
                pk = gu.split(c_hist[k], shapes)
                v0 = pk[0]
                if mode == "matched reuse":
                    vid = v0
                else:
                    zk2 = gu.split(z_hist[k + 2], shapes)[0] if skip == 2 else None
                    h = _features(v0, gu.split(c_hist[k - 1], shapes)[0], gu.split(x_hist[k + 1], shapes)[0], zk2)
                    pred = _rows(v0.float()) + h @ head
                    vid = pred.reshape(v0.shape[0], *v0.shape[2:], v0.shape[1]).movedim(-1, 1).to(v0.dtype)
                denoised = gu.join([vid] + pk[1:], x, shapes)    # other streams (H3 audio): reuse c_k
                c_hist[i] = denoised
        else:
            denoised = model(x, sigmas[i] * s_in, **extra_args)
            calls += 1
            c_hist[i] = denoised
            if callback is not None:
                callback({"x": x, "i": i, "sigma": sigmas[i], "sigma_hat": sigmas[i], "denoised": denoised})
        if sigmas[i + 1] > 0:
            z = noise_sampler(sigmas[i], sigmas[i + 1])
            z_hist[i + 1] = z
            # an internal skipped call (skip = 2, first of the pair) builds no state the model ever sees
            x = model_sampling.noise_scaling(sigmas[i + 1], z, denoised if denoised is not None else c_hist[k])
        else:
            x = denoised

    if mode == "record":
        st = Stats.load(path) if os.path.exists(path) else Stats(F, C, meta)
        check(st)
        zk2 = gu.split(z_hist[k + 2], shapes)[0] if skip == 2 else None
        X = _features(gu.split(c_hist[k], shapes)[0], gu.split(c_hist[k - 1], shapes)[0],
                      gu.split(x_hist[k + 1], shapes)[0], zk2)
        Y = _rows(gu.split(c_hist[target], shapes)[0].float())
        st.add(X, Y)
        st.runs += 1
        st.save(path)
        print(f"{LOG} recorded run {st.runs} into head '{_safe(head_name)}' ({st.n} rows).")
    dt = time.time() - t0
    head_line = f"{LOG} mode {mode}: {calls}/{n} model calls, {dt:.1f}s"
    print(head_line)
    if log_tag:
        from . import runlog
        runlog.emit(log_tag, "DraftGapSampler", headline=head_line, compute_fraction=calls / max(n, 1),
                    metrics=dict(calls=calls, steps=n, seconds=float(dt)),
                    settings=dict(mode=mode, head=_safe(head_name), gap_start=gap_start, skip=skip, ridge=ridge,
                                  calibration=calibration))
    return x


def head_report(head_name, ridge=1e-3, calibration="midpoint (paper)"):
    path = head_path(head_name)
    if not os.path.exists(path):
        return f"No head '{_safe(head_name)}' yet. Run Draft the Gap Sampler in mode 'record' first."
    st = Stats.load(path)
    _, rep = fit(st, ridge=ridge, calibration=calibration)
    gain = 100.0 * (1.0 - rep["rmse_calibrated"] / max(rep["rmse_reuse"], 1e-12))
    return (f"Draft head '{_safe(head_name)}'\n"
            f"  recorded: {st.runs} runs, {st.n} latent sites, {st.F} features -> {st.C} channels "
            f"({st.F * st.C} coefficients)\n"
            f"  configuration: {st.meta.get('n_calls')} calls, gap starts at call {st.meta.get('gap_start')}, "
            f"skips {st.meta.get('skip')}, streams {st.meta.get('streams')}\n"
            f"  training RMSE of the target clean estimate: reuse {rep['rmse_reuse']:.4f}, ridge fit "
            f"{rep['rmse_fit']:.4f}, after {calibration} {rep['rmse_calibrated']:.4f} ({gain:+.1f}% vs reuse)\n"
            f"  The paper fitted 32 trajectories; calibration trades a little RMSE for channel moments.")
