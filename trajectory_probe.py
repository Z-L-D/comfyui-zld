# trajectory_probe.py
#
# Trajectory Probe: a diagnostic that records, at every sampler step, where the
# sampler is still revising its answer. It tests the "closed-loop guidance"
# idea: if these maps line up with where artifacts appear in the decoded video,
# they are a usable free error signal for steering guidance, noise and steps.
#
# Signals (per latent site, i.e. per channel vector of the latent):
#   x0_drift        || x0_k - x0_{k-1} ||   revision of the clean-image estimate
#                   between consecutive steps (TrajCFG Eq. 4 relates this to
#                   the change in guided velocity).
#   velocity_angle  1 - cos(v_{k-1}, v_k)    direction change of the guided
#                   velocity (the signal TrajCFG feeds back into its scale).
#   cfg_gap         || x0_cond - x0_uncond ||  how much the prompt is still
#                   pulling (SAMG's signal). Only available for guiders that run
#                   ComfyUI's post-CFG hooks (CFGGuider, TrajCFG, MotionCFG).
#
# No extra model calls; everything is read from predictions the guider already
# made. Maps are kept at latent resolution on the CPU (batch item 0, first
# modality = video for LTX-2 / H3 AV latents).

import copy
import math

import torch
import torch.nn.functional as F

from .guidance_utils import schedule_position, split, velocity_from_denoised, latent_shapes_of

LOG = "[TrajProbe]"
METRICS = ("x0_drift", "velocity_angle", "cfg_gap")


class TrajectoryProbeData:
    def __init__(self):
        self.reset()

    def reset(self):
        self.records = []      # dicts: step, total, sigma, maps{metric: [T,H,W]}, stats{...}
        self._prev_x0 = None
        self._prev_v = None
        self._prev_prev = None
        self._last_step = None
        self._pending_gap = None
        self.runs = getattr(self, "runs", 0) + 1

    def __repr__(self):
        return f"TrajectoryProbeData({len(self.records)} steps)"


def _site_map(t):
    """[B, C, *sp] -> [T, H, W] for batch item 0 (norm over channels)."""
    m = t[0].float().norm(dim=0)
    if m.ndim == 1:      # audio-like [T] -> [T, 1, 1]
        m = m[:, None, None]
    elif m.ndim == 2:    # image [H, W] -> [1, H, W]
        m = m[None]
    elif m.ndim > 3:
        m = m.reshape(-1, *m.shape[-2:])
    return m


def _angle_map(v_prev, v):
    a = v_prev[0].float()
    b = v[0].float()
    num = (a * b).sum(0)
    den = a.norm(dim=0).clamp_min(1e-8) * b.norm(dim=0).clamp_min(1e-8)
    m = 1.0 - (num / den).clamp(-1.0, 1.0)
    if m.ndim == 1:
        m = m[:, None, None]
    elif m.ndim == 2:
        m = m[None]
    elif m.ndim > 3:
        m = m.reshape(-1, *m.shape[-2:])
    return m


def wrap_guider(guider, probe):
    g = copy.copy(guider)
    inner_predict = g.predict_noise

    def capture(args):
        try:
            c, u = args.get("cond_denoised"), args.get("uncond_denoised")
            if c is not None and u is not None:
                shapes = latent_shapes_of(g)
                probe._pending_gap = split(c, shapes)[0] - split(u, shapes)[0]
        except Exception:
            probe._pending_gap = None
        return args["denoised"]

    def predict_noise(x, timestep, model_options={}, seed=None):
        step, total, boundary = schedule_position(timestep, model_options)
        if step is not None and (probe._last_step is None or step < probe._last_step or
                                 (step == 0 and boundary and probe._last_step != 0)):
            if probe.records or probe._prev_x0 is not None:
                probe.reset()
        mo = dict(model_options)
        mo["sampler_post_cfg_function"] = list(model_options.get("sampler_post_cfg_function", [])) + [capture]
        probe._pending_gap = None
        denoised = inner_predict(x, timestep, mo, seed)
        if boundary:
            try:
                _record(probe, x, denoised, timestep, step, total, latent_shapes_of(g))
            except Exception as e:  # diagnostics must never break a render
                print(f"{LOG} could not record step {step}: {e}")
        probe._last_step = step if step is not None else (probe._last_step or 0) + 1
        return denoised

    g.predict_noise = predict_noise
    return g


def _record(probe, x, denoised, timestep, step, total, shapes=None):
    sigma = float(timestep.detach().float().flatten()[0].cpu()) if isinstance(timestep, torch.Tensor) else float(timestep)
    xs, ds = split(x, shapes), split(denoised, shapes)
    x0 = [d.detach().float() for d in ds]
    v = [velocity_from_denoised(xm, dm, timestep) for xm, dm in zip(xs, ds)]

    maps, stats = {}, {}
    if probe._prev_x0 is not None and len(probe._prev_x0) == len(x0) and probe._prev_x0[0].shape == x0[0].shape:
        maps["x0_drift"] = _site_map(x0[0] - probe._prev_x0[0]).cpu()
        maps["velocity_angle"] = _angle_map(probe._prev_v[0], v[0]).cpu()
        for m in range(len(x0)):
            name = ("video", "audio")[m] if len(x0) == 2 else ("latent" if len(x0) == 1 else f"m{m}")
            dm = (x0[m] - probe._prev_x0[m])[0].float().norm(dim=0)
            am = _angle_map(probe._prev_v[m], v[m])
            stats[name] = {
                "drift_mean": float(dm.mean()), "drift_p95": float(dm.flatten().quantile(0.95)) if dm.numel() < 16_000_000 else float(dm.max()),
                "angle_mean_deg": float(torch.rad2deg(torch.acos((1.0 - am).clamp(-1, 1))).mean()),
            }
    if probe._pending_gap is not None:
        maps["cfg_gap"] = _site_map(probe._pending_gap).cpu()
    if probe.records and probe.records[-1]["step"] == step and step is not None:
        # Heun-type samplers evaluate sigmas[k+1] twice; the later call is the real step
        probe.records.pop()
        if getattr(probe, "_prev_prev", None) is not None:
            probe._prev_x0, probe._prev_v = probe._prev_prev
            return _record(probe, x, denoised, timestep, step, total, shapes)
    probe._prev_prev = (probe._prev_x0, probe._prev_v)
    probe.records.append({"step": step, "total": total, "sigma": sigma, "maps": {k: t.half() for k, t in maps.items()}, "stats": stats})
    probe._prev_x0 = x0
    probe._prev_v = v


# ----------------------------------------------------------------------------- viewing

def _turbo(t):
    """Google Turbo colormap (polynomial fit). t in [0,1] -> [..., 3]."""
    t = t.clamp(0, 1)
    r = 0.13572138 + t * (4.61539260 + t * (-42.66032258 + t * (132.13108234 + t * (-152.94239396 + t * 59.28637943))))
    g = 0.09140261 + t * (2.19418839 + t * (4.84296658 + t * (-14.18503333 + t * (4.27729857 + t * 2.82956604))))
    b = 0.10667330 + t * (12.64194608 + t * (-60.58204836 + t * (110.36276771 + t * (-89.90310912 + t * 27.34824973))))
    return torch.stack([r, g, b], dim=-1).clamp(0, 1)


def _aggregate(probe, metric, aggregate, step, skip_first):
    recs = [r for r in probe.records if metric in r["maps"]]
    if skip_first > 0:
        recs = recs[skip_first:]
    if not recs:
        return None, []
    if aggregate == "single_step":
        pick = min(recs, key=lambda r: abs((r["step"] or 0) - step))
        return pick["maps"][metric].float(), [pick]
    stack = []
    for r in recs:
        m = r["maps"][metric].float()
        if aggregate == "mean_normalized":
            m = m / m.mean().clamp_min(1e-12)   # every step counts equally
        stack.append(m)
    stack = torch.stack(stack)
    if aggregate == "max":
        return stack.max(0).values, recs
    return stack.mean(0), recs


def _corr(a, b):
    a = a.flatten().float()
    b = b.flatten().float()
    if a.numel() < 2:
        return float("nan")
    a = a - a.mean()
    b = b - b.mean()
    den = a.norm() * b.norm()
    return float((a * b).sum() / den) if den > 0 else float("nan")


def render_probe(probe, metric, aggregate, step, skip_first, normalize_percentile, scale,
                 images=None, overlay_alpha=0.55):
    m, recs = _aggregate(probe, metric, aggregate, step, skip_first)
    report = build_report(probe, metric)
    if m is None:
        blank = torch.zeros(1, 64, 64, 3)
        return blank, report + f"\nNo '{metric}' maps recorded (see notes above)."

    hi = float(torch.quantile(m.flatten(), min(max(normalize_percentile, 0.5), 1.0))) if m.numel() < 16_000_000 else float(m.max())
    norm = (m / max(hi, 1e-12)).clamp(0, 1)          # [T, H, W]
    T, H, W = norm.shape

    if images is not None:
        F_, IH, IW = images.shape[0], images.shape[1], images.shape[2]
        ratio = (F_ - 1) / max(T - 1, 1) if T > 1 else 1.0
        idx = [0 if T == 1 else min(T - 1, math.ceil(f / ratio - 1e-6)) if ratio > 0 else 0 for f in range(F_)]
        frames = norm[idx]                              # [F, H, W]
        up = F.interpolate(frames[:, None], size=(IH, IW), mode="bilinear", align_corners=False)[:, 0]
        heat = _turbo(up)
        a = overlay_alpha * up[..., None].clamp(0.15, 1.0)
        out = images[..., :3].float() * (1 - a) + heat * a
    else:
        up = F.interpolate(norm[:, None], scale_factor=scale, mode="nearest")[:, 0] if scale > 1 else norm
        out = _turbo(up)
    return out.clamp(0, 1), report


def build_report(probe, metric):
    lines = [f"Trajectory probe: {len(probe.records)} recorded steps (metric shown: {metric})"]
    if not probe.records:
        lines.append("Nothing recorded yet. Wire the probe's GUIDER into the sampler that produced `samples`.")
        return "\n".join(lines)
    has_gap = any("cfg_gap" in r["maps"] for r in probe.records)
    if not has_gap:
        lines.append("cfg_gap: not available for this guider (it does not run ComfyUI post-CFG hooks, "
                     "or cfg = 1 skipped the uncond pass).")
    lines.append("step  sigma    stream  drift_mean  drift_p95  angle_mean")
    for r in probe.records:
        for name, s in r["stats"].items():
            lines.append(f"{r['step']!s:>4}  {r['sigma']:.4f}  {name:<6}  {s['drift_mean']:10.5f}  {s['drift_p95']:9.5f}  {s['angle_mean_deg']:7.2f} deg")
    # spatial agreement of the signals, averaged over steps
    pairs = (("x0_drift", "velocity_angle"), ("x0_drift", "cfg_gap"), ("velocity_angle", "cfg_gap"))
    for a, b in pairs:
        cs = [_corr(r["maps"][a], r["maps"][b]) for r in probe.records if a in r["maps"] and b in r["maps"]]
        cs = [c for c in cs if not math.isnan(c)]
        if cs:
            lines.append(f"corr({a}, {b}) per step, mean over {len(cs)} steps: {sum(cs) / len(cs):+.3f}")
    return "\n".join(lines)
