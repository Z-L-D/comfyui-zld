# Prompt Splats (latent-splatting concept C2)
#
# A subject is a Gaussian primitive on the latent canvas: centre, footprint (size, aspect, rotation),
# opacity, depth rank and a prompt. In video the centre / size / angle can be keyframed, so the
# footprint moves along a path. Every step each subject's guided x0 prediction is composited front to
# back with transmittance, exactly like splat rendering:
#
#   x0 = sum_k T_k a_k G_k x0_k + T_end x0_global,   T_k = prod_{j<k} (1 - a_j G_j)
#
# so overlapping subjects occlude instead of averaging. Optional adaptive opacity: the ellipse is a
# prior and per-token evidence (DiffEdit-style: where does subject k's prediction differ from the
# global prediction, relative to the rest of its footprint?) moves the footprint's logit toward the
# subject's real silhouette.

import math
import re

import torch
import torch.nn.functional as F

import comfy.samplers

from .guidance_utils import no_prefix_cache, split, join
from .edit_guiders import _one

LOG = "[ZLD][PromptSplats]"


def parse_path(text):
    """'t: cx, cy[, w, h, angle]' lines (t = fraction of the clip) -> sorted [(t, dict)]."""
    out = []
    for line in re.split(r"[\n;]", text or ""):
        m = re.match(r"\s*([\d.]+)\s*[:=]\s*(.+)", line)
        if not m:
            continue
        vals = [float(v) for v in re.findall(r"-?[\d.]+", m.group(2))]
        if len(vals) < 2:
            continue
        d = {"cx": vals[0], "cy": vals[1]}
        for k, v in zip(("width", "height", "angle"), vals[2:5]):
            d[k] = v
        out.append((float(m.group(1)), d))
    return sorted(out, key=lambda e: e[0])


def splat_at(sp, t):
    """Parameters of splat `sp` at clip fraction t (linear interpolation of the path keys)."""
    p = {k: sp[k] for k in ("cx", "cy", "width", "height", "angle")}
    keys = sp.get("path") or []
    if not keys:
        return p
    full = [(tk, {**p, **d}) for tk, d in keys]
    if t <= full[0][0]:
        return full[0][1]
    if t >= full[-1][0]:
        return full[-1][1]
    for (t0, a), (t1, b) in zip(full, full[1:]):
        if t0 <= t <= t1:
            w = 0.0 if t1 <= t0 else (t - t0) / (t1 - t0)
            return {k: a[k] + w * (b[k] - a[k]) for k in p}
    return full[-1][1]


_HALF = math.sqrt(2.0 * math.log(2.0))     # diameter at G = 0.5 is 2 * sigma * _HALF


def footprint_2d(p, H, W, hardness=1.0):
    """[H, W] footprint; width/height are the diameters (fractions of the canvas) where G = 0.5."""
    ys = (torch.arange(H, dtype=torch.float32) + 0.5) / H
    xs = (torch.arange(W, dtype=torch.float32) + 0.5) / W
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    u, v = (xx - p["cx"]) * W, (yy - p["cy"]) * H            # in cells, so rotation is isotropic
    a = math.radians(p["angle"])
    ru = math.cos(a) * u + math.sin(a) * v
    rv = -math.sin(a) * u + math.cos(a) * v
    su = max(p["width"] * W / (2 * _HALF), 1e-3)
    sv = max(p["height"] * H / (2 * _HALF), 1e-3)
    r2 = 0.5 * ((ru / su) ** 2 + (rv / sv) ** 2)
    return torch.exp(-(r2 ** hardness) * math.log(2.0) / (math.log(2.0) ** hardness))


def footprint_1d(p, L, hardness=1.0):
    t = (torch.arange(L, dtype=torch.float32) + 0.5) / L
    s = max(p["width"] * L / (2 * _HALF), 1e-3)
    r2 = 0.5 * (((t - p["cx"]) * L / s) ** 2)
    return torch.exp(-(r2 ** hardness) * math.log(2.0) / (math.log(2.0) ** hardness))


def footprint(sp, part, hardness=1.0):
    """Footprint broadcastable to `part`: [1,1,H,W], [1,1,T,H,W] or [1,1,L]."""
    if part.ndim == 3:
        return footprint_1d(splat_at(sp, 0.0), part.shape[-1], hardness)[None, None]
    H, W = part.shape[-2:]
    if part.ndim == 4:
        return footprint_2d(splat_at(sp, 0.0), H, W, hardness)[None, None]
    T = part.shape[2]
    fr = [footprint_2d(splat_at(sp, (t + 0.5) / T), H, W, hardness) for t in range(T)]
    return torch.stack(fr)[None, None]


def target_index(parts):
    for j, p in enumerate(parts):
        if p.ndim >= 4:
            return j
    return 0


def composite(preds, glob, alphas):
    """Front-to-back transmittance composite. preds/alphas sorted front first; alphas = a_k G_k."""
    T = torch.ones_like(alphas[0]) if alphas else None
    out = torch.zeros_like(glob)
    for p, a in zip(preds, alphas):
        out = out + T * a * p
        T = T * (1 - a)
    if T is None:
        return glob
    return out + T * glob


def evidence(pk, pg, G):
    """DiffEdit-style localisation: where does subject k's prediction differ from the global one?
    Channel-mean |x0_k - x0_g|, 3x3 smoothed, standardised with footprint-weighted statistics, clipped to
    [-3, 3]. Positive = this token is where the subject's content lives."""
    d = _smooth((pk - pg).abs().mean(1, keepdim=True))
    w = G / G.sum().clamp_min(1e-8)
    mu = (w * d).sum()
    sd = ((w * (d - mu) ** 2).sum()).sqrt().clamp_min(1e-8)
    return ((d - mu) / sd).clamp(-3, 3)


def _smooth(m):
    """Spatial 3x3 mean of a [1,1,...] map."""
    if m.ndim == 4:
        return F.avg_pool2d(F.pad(m, (1, 1, 1, 1), mode="replicate"), 3, stride=1)
    if m.ndim == 5:
        B, C, T, H, W = m.shape
        r = m.permute(0, 2, 1, 3, 4).reshape(B * T, C, H, W)
        r = F.avg_pool2d(F.pad(r, (1, 1, 1, 1), mode="replicate"), 3, stride=1)
        return r.reshape(B, T, C, H, W).permute(0, 2, 1, 3, 4)
    return F.avg_pool1d(F.pad(m, (1, 1), mode="replicate"), 3, stride=1)


class PromptSplatGuider(comfy.samplers.CFGGuider):
    def __init__(self, model_patcher, splats, hardness=1.0, adaptive=0.0, evidence_sharpness=4.0):
        super().__init__(model_patcher)
        self.splats = sorted(splats, key=lambda s: s["depth"])     # front (low depth) first
        self.hardness, self.adaptive, self.sharp = hardness, adaptive, evidence_sharpness
        self._fp = None
        self._state = None
        self.last_alphas = None

    def _footprints(self, x, shapes):
        key = tuple(x.shape)
        if self._fp is None or self._fp[0] != key:
            parts = split(x, shapes)
            ti = target_index(parts)
            G = [footprint(s, parts[ti], self.hardness).to(parts[ti].device, torch.float32)
                 for s in self.splats]
            self._fp = (key, ti, G)
        return self._fp[1], self._fp[2]

    def predict_noise(self, x, timestep, model_options={}, seed=None):
        mo = no_prefix_cache(model_options)
        shapes = getattr(self.inner_model, "latent_shapes", None)
        ti, G = self._footprints(x, shapes)
        neg = self.conds.get("negative")
        u = _one(self.inner_model, neg, x, timestep, mo) if neg is not None and self.cfg != 1.0 else None

        def g(cond):
            c = _one(self.inner_model, cond, x, timestep, mo)
            return c if u is None else u + self.cfg * (c - u)

        glob = g(self.conds.get("positive"))
        gp = split(glob, shapes)
        tgt = gp[ti].float()
        preds = []
        for k, s in enumerate(self.splats):
            c = self.conds.get(f"splat_{s['index']}")
            preds.append(tgt if c is None else split(g(c), shapes)[ti].float())

        sig = float(timestep.flatten()[0])
        st = self._state
        if st is None or st["shape"] != tuple(x.shape) or sig > st["sigma"] + 1e-6:
            st = self._state = {"shape": tuple(x.shape), "sigma": sig, "z": [None] * len(self.splats)}
        alphas = []
        for k, s in enumerate(self.splats):
            Gk = G[k]
            if self.adaptive > 0:
                z = evidence(preds[k], tgt, Gk)
                z = z if st["z"][k] is None else 0.5 * st["z"][k] + 0.5 * z
                st["z"][k] = z
                Gk = torch.sigmoid(torch.logit(Gk.clamp(1e-4, 1 - 1e-4)) + self.adaptive * self.sharp * z)
            alphas.append((s["opacity"] * Gk).clamp(0, 1))
        out = composite(preds, tgt, alphas)
        st["sigma"] = sig
        self.last_alphas = alphas
        gp[ti] = out.to(glob.dtype)
        return join(gp, glob, shapes)


def render_preview(splats, width, height, frames, hardness=1.0):
    """[frames, H, W, 3] image: each splat drawn in its own colour, front-to-back with transmittance."""
    pal = [(0.95, 0.35, 0.3), (0.3, 0.65, 0.95), (0.4, 0.85, 0.4), (0.95, 0.8, 0.3),
           (0.75, 0.45, 0.95), (0.3, 0.9, 0.85), (0.95, 0.55, 0.8), (0.6, 0.6, 0.6)]
    ss = sorted(splats, key=lambda s: s["depth"])
    part = torch.zeros(1, 1, frames, height, width) if frames > 1 else torch.zeros(1, 1, height, width)
    bg = torch.full((3,), 0.12)
    imgs = []
    Gs = [footprint(s, part, hardness) for s in ss]
    for t in range(frames):
        T = torch.ones(height, width)
        out = torch.zeros(height, width, 3)
        for s, G in zip(ss, Gs):
            g = G[0, 0, t] if frames > 1 else G[0, 0]
            a = (s["opacity"] * g).clamp(0, 1)
            col = torch.tensor(pal[s["index"] % len(pal)])
            out = out + (T * a)[..., None] * col
            T = T * (1 - a)
        imgs.append(out + T[..., None] * bg)
    return torch.stack(imgs).clamp(0, 1)
