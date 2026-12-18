# pace.py
#
# PACE: Phase-dispersion Anchored Cache schEduling (arXiv 2612.29356). No official code was released; this is
# written from the paper (sec. 3, app. F Algorithms A1-A2).
#
# A static cache schedule decides at which steps the model runs in full ("anchors") and where a cache operator
# reuses or forecasts. PACE places the anchors where the predicted clean image changes its Fourier phase the most:
#
#   calibration (A1), per full trajectory p:
#       x^_t     the clean estimate at sampling position t = 0..T (the guided denoised output of each step here)
#       F_p(t)   = FFT2(x^_t) per channel / frame
#       r_p(t)   = sum_Omega |F(t+1) - 2 F(t) + F(t-1)|  /  sum_Omega |F(t)|          (t = 1..T-1; Omega = the
#                  structure band, normalised radius >= kappa = 0.06; endpoints copy their neighbour)
#       profile  r^(t) = mean_p r_p(t) / mean_t r_p(t)                                 (6 trajectories in the paper)
#   schedule (A2), for an NFE budget B:
#       R_n = sum_{l<=n} r^_l;  a_j = min{n : R_n >= j / (B - 1) R_T}, j = 1..B-2
#       A = {0, T} u W u {a_j}   (W = warm-up positions {0, 1, 2} for order-1 predictors)
#       while |A| > B: drop the non-mandatory anchor with the smallest adjacent gap
#       while |A| < B: add the position with the largest r^ not in A
#
# Here the calibration is a SAMPLER wrapper (record the denoised output of every step, the paper's x^ = x - t v);
# profiles are saved per step count in output/zld_pace/<name>.json and averaged. The anchor table drives the
# Grouped Residual Cache and RACE Cache (their `pace_anchors` input). Not in the paper (ours): a profile recorded
# at one step count can be used at another by linear resampling of r^ (the report says when that happens); the
# "smallest adjacent gap" tie-break picks the earliest such anchor; the radius is normalised by the Nyquist
# frequency per axis (the paper says "normalized radial extent" without the norm).

import json
import os
import re

import torch

from .guidance_utils import split
from .sampler_wrappers import WrappedSampler

LOG = "[ZLD][PACE]"
SUB = "zld_pace"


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


def load_profiles(name):
    p = profile_path(name)
    if not os.path.exists(p):
        return {"format": 1, "profiles": {}}
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def save_profiles(name, data):
    with open(profile_path(name), "w", encoding="utf-8") as f:
        json.dump(data, f)


# --------------------------------------------------------------------------------------------- calibration
def band_mask(h, w, kappa, device=None):
    fy = torch.fft.fftfreq(h, device=device) / 0.5
    fx = torch.fft.fftfreq(w, device=device) / 0.5
    return (fy[:, None] ** 2 + fx[None, :] ** 2).sqrt() >= kappa


def dispersion_profile(x0s, kappa=0.06):
    """x0s: list of clean estimates [B, C, (F,) H, W] for positions 0..T -> r_p (list of T+1 floats),
    one profile per batch row averaged (each row normalised by its own mean first)."""
    T = len(x0s) - 1
    if T < 2:
        raise ValueError(f"{LOG} need at least 3 sampling positions")
    spec = [torch.fft.fft2(x.float()) for x in x0s]
    h, w = x0s[0].shape[-2:]
    m = band_mask(h, w, kappa, spec[0].device)
    B = x0s[0].shape[0]
    rows = []
    for b in range(B):
        r = [0.0] * (T + 1)
        for t in range(1, T):
            d2 = spec[t + 1][b] - 2 * spec[t][b] + spec[t - 1][b]
            num = d2.abs()[..., m].sum()
            den = spec[t][b].abs()[..., m].sum().clamp_min(1e-12)
            r[t] = float(num / den)
        r[0], r[T] = r[1], r[T - 1]
        mu = sum(r) / (T + 1)
        rows.append([v / max(mu, 1e-12) for v in r])
    return [sum(c) / len(c) for c in zip(*rows)]


class PaceRecorder(WrappedSampler):
    """Runs the inner sampler and adds the run's normalised dispersion profile to the named profile file."""

    def __init__(self, inner, name, kappa=0.06):
        super().__init__(inner)
        self.name = name
        self.kappa = float(kappa)

    def sample(self, model_wrap, sigmas, extra_args, callback, noise, latent_image=None, denoise_mask=None,
               disable_pbar=False):
        shapes = getattr(model_wrap.inner_model, "latent_shapes", None)
        rec = {}

        def cb(i, x0, x, tot):
            parts = split(x0, shapes)
            big = max(range(len(parts)), key=lambda k: parts[k].numel() if parts[k].ndim >= 4 else -1)
            rec[i] = parts[big].detach().float().cpu()
            if callback is not None:
                callback(i, x0, x, tot)
        out = self.inner.sample(model_wrap, sigmas, extra_args, cb, noise, latent_image, denoise_mask, disable_pbar)
        n = len(sigmas) - 1
        if len(rec) >= 3 and sorted(rec) == list(range(len(rec))):
            prof = dispersion_profile([rec[i] for i in sorted(rec)], self.kappa)
            data = load_profiles(self.name)
            key = str(len(prof))
            data.setdefault("profiles", {}).setdefault(key, []).append(prof)
            data["kappa"] = self.kappa
            save_profiles(self.name, data)
            print(f"{LOG} recorded a {len(prof)}-position profile into '{self.name}' "
                  f"({len(data['profiles'][key])} runs at {key} positions). Profile: "
                  + ", ".join(f"{v:.2f}" for v in prof))
        else:
            print(f"{LOG} the sampler reported {len(rec)} of {n} steps; nothing recorded")
        return out


# --------------------------------------------------------------------------------------------- schedule
def mean_profile(name, positions):
    data = load_profiles(name)
    profs = data.get("profiles", {})
    if not profs:
        raise ValueError(f"{LOG} profile '{name}' is empty: run PACE Calibrate first")
    key = str(positions)
    note = ""
    if key in profs:
        rows = profs[key]
    else:
        src = max(profs, key=lambda k: len(profs[k]))
        rows = [_resample(r, positions) for r in profs[src]]
        note = f" (resampled from {src} positions)"
    prof = [sum(c) / len(c) for c in zip(*rows)]
    return prof, len(rows), note


def _resample(r, n):
    t = torch.tensor(r, dtype=torch.float64)[None, None]
    return torch.nn.functional.interpolate(t, size=n, mode="linear", align_corners=True)[0, 0].tolist()


def equal_mass_anchors(profile, budget, warmup=3):
    """Algorithm A2: anchor positions (sorted) for an NFE budget B over positions 0..T."""
    T = len(profile) - 1
    B = max(2, min(int(budget), T + 1))
    R = []
    acc = 0.0
    for v in profile:
        acc += float(v)
        R.append(acc)
    RT = R[-1]
    a = set()
    for j in range(1, B - 1):
        target = j / (B - 1) * RT
        a.add(next(n for n in range(T + 1) if R[n] >= target - 1e-12))
    mandatory = {0, T} | set(range(min(int(warmup), T + 1)))
    A = mandatory | a
    while len(A) > B:
        s = sorted(A)
        cands = [(min(s[k] - s[k - 1], s[k + 1] - s[k]), s[k]) for k in range(1, len(s) - 1) if s[k] not in mandatory]
        if not cands:
            break
        A.discard(min(cands)[1])
    order = sorted(range(T + 1), key=lambda n: -float(profile[n]))
    for n in order:
        if len(A) >= B:
            break
        A.add(n)
    return sorted(A)


def anchors_for(anchors, n):
    """The anchor set for a run with n steps (positions 0..n-1); rescaled when the table was built for another n."""
    if anchors is None:
        return None
    if int(anchors["steps"]) == int(n):
        return set(anchors["anchors"])
    T0 = max(1, int(anchors["steps"]) - 1)
    T1 = max(1, int(n) - 1)
    return {int(round(a * T1 / T0)) for a in anchors["anchors"]}


def make_anchors(name, steps, budget, warmup=3):
    prof, runs, note = mean_profile(name, int(steps))
    A = equal_mass_anchors(prof, budget, warmup)
    rep = (f"{LOG} '{name}': {runs} calibration runs{note}; {len(A)} of {steps} steps run in full "
           f"(NFE budget {budget}, warm-up {warmup}): {A}")
    return {"steps": int(steps), "anchors": A, "profile": prof}, rep
