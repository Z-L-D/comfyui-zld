# velocity_variation.py
#
# Velocity-variation-guided steps for flow matching (method: github.com/cangyingpa/Flow-Matching-Sampling, a study on small
# 2D and MNIST models; the repository has no licence, so this is written from its description, no code taken).
#
# One slow run records how fast the velocity turns: A_i = mean |v_i+1 - v_i| / |t_i+1 - t_i|. An Euler step of size h makes
# an error of about h^2 A / 2, so steps should be placed with density (A + 1e-6)^alpha, alpha = 0.5.
#
# Where this differs: it averages over 1,024 samples of a tiny model; here every recorded run is averaged, and one run of a
# large latent already averages over thousands of cells. Velocities are compared per latent stream (video, audio).
# The study's own numbers are small (2 to 3% better distance at 8 steps, sometimes worse at 4) and a second-order
# solver beat it at the same cost.

import json
import math
import os

import torch

LOG = "[ZLD][VelocityVariation]"


def folder():
    try:
        import folder_paths
        base = folder_paths.get_output_directory()
    except Exception:
        base = "output"
    d = os.path.join(base, "zld_velocity")
    os.makedirs(d, exist_ok=True)
    return d


def _safe(name):
    s = "".join(c if c.isalnum() or c in "-_." else "_" for c in str(name)).strip("._")
    return s or "profile"


def load(name):
    p = os.path.join(folder(), _safe(name) + ".json")
    if not os.path.exists(p):
        raise ValueError(f"{LOG} no profile '{_safe(name)}' yet. Run Velocity Variation Probe with that name first.")
    with open(p) as f:
        return json.load(f)


def save_run(name, sigmas, variation, reset=False):
    """Add one run (variation per interval of the descending sigmas) to a profile."""
    p = os.path.join(folder(), _safe(name) + ".json")
    d = {"runs": []}
    if os.path.exists(p) and not reset:
        with open(p) as f:
            d = json.load(f)
    d["runs"].append({"sigmas": [float(s) for s in sigmas], "variation": [float(v) for v in variation]})
    with open(p, "w") as f:
        json.dump(d, f)
    return d


def curve(profile, points=512):
    """(sigma edges, descending; variation per interval) averaged over the runs."""
    runs = profile["runs"]
    if len(runs) == 1:
        return runs[0]["sigmas"], runs[0]["variation"]
    hi, lo = max(r["sigmas"][0] for r in runs), min(r["sigmas"][-1] for r in runs)
    edges = torch.linspace(hi, lo, points + 1, dtype=torch.float64)
    mid = (edges[1:] + edges[:-1]) / 2
    tot, cnt = torch.zeros(points, dtype=torch.float64), torch.zeros(points, dtype=torch.float64)
    for r in runs:
        s = torch.tensor(r["sigmas"], dtype=torch.float64)
        v = torch.tensor(r["variation"], dtype=torch.float64)
        i = torch.searchsorted(-s, -mid, right=True) - 1
        ok = (i >= 0) & (i < len(v))
        tot[ok] += v[i[ok]]
        cnt[ok] += 1
    return edges.tolist(), (tot / cnt.clamp_min(1)).tolist()


def schedule(profile, steps, alpha=0.5, start=None, end=0.0):
    """steps + 1 sigmas with step density variation^alpha between start and end."""
    s, v = curve(profile)
    s = torch.tensor(s, dtype=torch.float64)
    w = (torch.tensor(v, dtype=torch.float64) + 1e-6) ** float(alpha) * (s[:-1] - s[1:])
    cdf = torch.cat([torch.zeros(1, dtype=torch.float64), w.cumsum(0)])
    at = lambda sig: _interp(-torch.tensor([float(sig)], dtype=torch.float64), -s, cdf)[0]
    a = cdf[0] if start is None else at(min(float(start), float(s[0])))
    b = at(max(float(end), float(s[-1])))
    out = _interp(a + (b - a) * torch.linspace(0, 1, steps + 1, dtype=torch.float64), cdf, s)
    if end <= 0:
        out[-1] = 0.0
    return out.float()


def _interp(x, xp, fp):
    i = (torch.searchsorted(xp, x, right=True) - 1).clamp(0, len(xp) - 2)
    f = ((x - xp[i]) / (xp[i + 1] - xp[i]).clamp_min(1e-30)).clamp(0, 1)
    return fp[i] + f * (fp[i + 1] - fp[i])


def plot(profile, sigmas=None, w=768, h=384):
    """IMAGE: variation over sigma, chosen steps as ticks."""
    from PIL import Image, ImageDraw
    import numpy as np
    s, v = curve(profile)
    im = Image.new("RGB", (w, h), (24, 26, 30))
    d = ImageDraw.Draw(im)
    x0, y0, x1, y1 = 48, 28, w - 16, h - 36
    top = sorted(v)[int(0.98 * (len(v) - 1))] or 1.0
    X = lambda q: x0 + (s[0] - q) / max(s[0] - s[-1], 1e-9) * (x1 - x0)
    pts = [(X((a + b) / 2), y1 - min(q / top, 1.0) * (y1 - y0)) for a, b, q in zip(s, s[1:], v)]
    d.line([(x0, y1), (x1, y1)], fill=(110, 115, 125))
    if len(pts) > 1:
        d.line(pts, fill=(98, 170, 255), width=2)
    for q in ([] if sigmas is None else sigmas.tolist()):
        d.line([(X(q), y1 - 10), (X(q), y1 + 6)], fill=(255, 176, 84), width=2)
    d.text((x0, 8), "how fast the velocity changes; orange = chosen steps", fill=(220, 222, 228))
    d.text((x0, h - 24), f"sigma {s[0]:.3g}", fill=(170, 174, 182))
    d.text((x1 - 60, h - 24), f"sigma {s[-1]:.3g}", fill=(170, 174, 182))
    return torch.from_numpy(np.array(im)).float()[None] / 255


def make_probe(name="model", reset=False):
    """Euler sampler that also records the velocity change of its own run."""
    import comfy.samplers
    from .guidance_utils import split

    @torch.no_grad()
    def sample(model, x, sigmas, extra_args=None, callback=None, disable=None):
        extra = extra_args or {}
        base = getattr(model.inner_model, "inner_model", None)
        shapes = getattr(base, "latent_shapes", None)
        ones = x.new_ones([x.shape[0]])
        n, last, var, edges = len(sigmas) - 1, None, [], []
        for i in range(n):
            s, s1 = float(sigmas[i]), float(sigmas[i + 1])
            x0 = model(x, sigmas[i] * ones, **extra)
            if callback is not None:
                callback({"x": x, "i": i, "sigma": sigmas[i], "sigma_hat": sigmas[i], "denoised": x0})
            v = (x - x0) / max(s, 1e-8)
            if last is not None:
                num = [(a.float() - b.float()).flatten(1).norm(dim=1) / math.sqrt(a[0].numel()) for a, b in zip(split(v, shapes), split(last[0], shapes))]
                var.append(float(torch.stack(num).mean()) / max(last[1] - s, 1e-9))
            edges.append(s)
            last = (v, s)
            x = x + (s1 - s) * v
        if len(var) >= 2:                       # the last interval has no velocity at its end: carry the last value on
            edges.append(float(sigmas[-1]))
            var.append(var[-1])
            d = save_run(name, edges, var, reset)
            print(f"{LOG} recorded {n} steps into '{_safe(name)}' ({len(d['runs'])} runs); fastest change near sigma "
                  f"{edges[max(range(len(var)), key=var.__getitem__)]:.3f}")
        else:
            print(f"{LOG} needs at least 3 steps, better 30 to 100; nothing recorded.")
        return x
    return comfy.samplers.KSAMPLER(sample)
