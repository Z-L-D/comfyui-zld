# latent_color.py
#
# Latent Color Subspace (arXiv 2603.12261, code github.com/ExplainableML/LCS).
#
# The colour of a flat image patch lives in a 3-D subspace of the latent
# channel vectors: one axis for lightness (black -> white) and a plane where
# the hues sit on a ring (a bicone, like HSL). Knowing it, the colour of the
# picture can be read and set during sampling, with no training and no extra
# model calls.
#
# Calibration (once per VAE, cached): encode flat colour swatches with the
# workflow's own VAE, average each latent over its sites, and fit PCA with 3
# components. The six hue anchors (R Y G C B M) plus black and white give the
# bicone. This replaces the paper's pre-computed FLUX tables, so it works for
# any image/video VAE (MOSS / FLUX.2, Qwen-Image 2.1, LTX-2, H3 video).
#
# Steering acts on the x0 prediction (post-CFG), so it needs no per-timestep
# normalisation tables:
#   Type I    shift the mean LCS coordinate of the (masked) region onto the
#             target colour, keeping each site's offset from the mean
#   Type II   convert every site to HSL, rotate hue / shift saturation and
#             lightness by the region's mean difference to the target
#   Type I+II average of the two edits
# x0' = x0 + strength * (C_new - C) B      (B = the 3 PCA directions)
#
# Differences from the reference code: the hue-ring centre is the mean anchor
# position per axis (the reference takes the scalar mean of all coordinates),
# and the HSL conversion is vectorised in the hue plane instead of looping
# over sites.

import colorsys
import math

import torch
import torch.nn.functional as F

from .guidance_utils import schedule_position, split, join

LOG = "[ZLD][LatentColor]"
MODES = ["Type I (mean shift)", "Type II (HSL shift)", "Type I + II"]

ANCHOR_HEX = ["#FF0000", "#FFFF00", "#00FF00", "#00FFFF", "#0000FF", "#FF00FF", "#000000", "#FFFFFF"]
_CACHE = {}


def hex_to_rgb(h):
    h = h.strip().lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    return tuple(int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4))


def hex_to_hsl(h):
    r, g, b = hex_to_rgb(h)
    hh, l, s = colorsys.rgb_to_hls(r, g, b)
    return hh, s, l


def _swatches(n_random=56, seed=0, size=64):
    g = torch.Generator().manual_seed(seed)
    cols = [hex_to_rgb(h) for h in ANCHOR_HEX]
    for _ in range(n_random):
        h, s, v = torch.rand(3, generator=g).tolist()
        cols.append(colorsys.hsv_to_rgb(h, 0.25 + 0.75 * s, 0.2 + 0.8 * v))
    t = torch.tensor(cols, dtype=torch.float32)
    return t[:, None, None, :].expand(-1, size, size, 3).contiguous()


def _site_mean(lat):
    lat = lat.float()
    return lat.reshape(lat.shape[0], lat.shape[1], -1).mean(-1)


class LCS:
    """PCA basis B [3, C], mean mu [C], anchors [8, 3] in LCS coordinates, and a hue-plane frame."""

    def __init__(self, B, mu, anchors):
        self.B, self.mu, self.anchors = B, mu, anchors
        b, w = anchors[6], anchors[7]
        self.b, self.a = b, w - b
        self.a_unit = self.a / self.a.norm().clamp_min(1e-8)
        hue = anchors[:6]
        self.o = hue.mean(0)
        # plane frame orthogonal to the lightness axis
        e1 = hue[0] - self.o
        e1 = e1 - (e1 @ self.a_unit) * self.a_unit
        e1 = e1 / e1.norm().clamp_min(1e-8)
        e2 = torch.linalg.cross(self.a_unit, e1)
        self.e1, self.e2 = e1, e2
        th = torch.stack([self._angle(h) for h in hue])
        # make the ring increase with hue (R Y G C B M)
        d = torch.remainder(th[1] - th[0] + math.pi, 2 * math.pi) - math.pi
        if d < 0:
            self.e2 = -self.e2
            th = -th
        th = torch.remainder(th - th[0], 2 * math.pi)
        for i in range(1, 6):
            while th[i] < th[i - 1]:
                th[i] = th[i] + 2 * math.pi
        self.theta = torch.cat([th, th[:1] + 2 * math.pi])                  # 7
        self.hue_vals = torch.tensor([0, 1, 2, 3, 4, 5, 6], dtype=torch.float32) / 6.0
        rad = torch.stack([self._plane(h - self.o).norm() for h in hue])
        self.radius = torch.cat([rad, rad[:1]])

    def _plane(self, v):
        return torch.stack([v @ self.e1, v @ self.e2], -1)

    def _angle(self, p):
        q = self._plane(p - self.o)
        return torch.atan2(q[..., 1], q[..., 0])

    def to(self, device):
        for k in ("B", "mu", "anchors", "b", "a", "a_unit", "o", "e1", "e2", "theta", "hue_vals", "radius"):
            setattr(self, k, getattr(self, k).to(device))
        return self

    # --- coordinates
    def enter(self, x):
        """x [N, C] -> [N, 3]"""
        return (x - self.mu) @ self.B.t()

    def leave_delta(self, dC):
        return dC @ self.B

    # --- HSL <-> LCS (vectorised)
    def _seg(self, ang):
        ang = torch.remainder(ang, 2 * math.pi)
        th = self.theta
        k = torch.searchsorted(th[1:].contiguous(), ang.contiguous(), right=True).clamp(0, 5)
        a0, a1 = th[k], th[k + 1]
        alpha = ((ang - a0) / (a1 - a0).clamp_min(1e-6)).clamp(0, 1)
        return k, alpha

    def to_hsl(self, C):
        rel = C - self.b
        l = ((rel @ self.a) / (self.a @ self.a).clamp_min(1e-8)).clamp(0, 1)
        cL = self.b + l[:, None] * self.a
        q = self._plane(C - cL + self.o - self.o)
        ang = torch.remainder(torch.atan2(q[:, 1], q[:, 0]), 2 * math.pi)
        k, alpha = self._seg(ang)
        h = torch.remainder(self.hue_vals[k] + alpha / 6.0, 1.0)
        R = (1 - alpha) * self.radius[k] + alpha * self.radius[k + 1]
        s = q.norm(dim=-1) / (R * (1 - (2 * l - 1).abs())).clamp_min(1e-6)
        return h, s, l

    def from_hsl(self, h, s, l):
        cL = self.b + l[:, None] * self.a
        hv = torch.remainder(h, 1.0) * 6.0
        k = hv.floor().long().clamp(0, 5)
        alpha = hv - k.float()
        ang = self.theta[k] + alpha * (self.theta[k + 1] - self.theta[k])
        R = (1 - alpha) * self.radius[k] + alpha * self.radius[k + 1]
        rad = s * R * (1 - (2 * l - 1).abs())
        return cL + rad[:, None] * (torch.cos(ang)[:, None] * self.e1 + torch.sin(ang)[:, None] * self.e2)


def calibrate(vae, model, size=64):
    key = (id(vae), id(model))
    if key in _CACHE:
        return _CACHE[key]
    imgs = _swatches(size=size)
    with torch.no_grad():
        lat = vae.encode(imgs)
        if isinstance(lat, (list, tuple)):
            lat = lat[0]
        lat = model.process_latent_in(lat.float())
    v = _site_mean(lat).cpu()                                               # [N, C]
    mu = v.mean(0)
    _, _, Vt = torch.linalg.svd(v - mu, full_matrices=False)
    B = Vt[:3].contiguous()                                                 # [3, C]
    ev = ((v - mu) @ B.t()).var(0)
    tot = (v - mu).pow(2).sum(1).mean()
    anchors = (v[:8] - mu) @ B.t()
    lcs = LCS(B, mu, anchors)
    print(f"{LOG} calibrated on {v.shape[0]} swatches, {v.shape[1]} channels; 3 PCs explain "
          f"{float(ev.sum() * (v.shape[0] - 1) / v.shape[0] / tot.clamp_min(1e-8)) * 100:.0f}% of colour variance")
    _CACHE[key] = lcs
    return lcs


class ColorSteerState:
    def __init__(self, lcs, target_hex, mode, strength, start_percent, end_percent, mask=None,
                 lightness=True, saturation=True):
        self.lcs = lcs
        self.target = hex_to_hsl(target_hex)
        self.mode = mode
        self.strength = strength
        self.start, self.end = start_percent, end_percent
        self.mask = mask
        self.lightness, self.saturation = lightness, saturation
        self.logged = set()

    def _mask_for(self, part):
        if self.mask is None:
            return None
        m = self.mask.float()
        if m.ndim == 2:
            m = m[None]
        sites = part.shape[2:]
        if len(sites) == 2:
            m = F.interpolate(m[:1, None], size=sites, mode="bilinear", align_corners=False)[0, 0]
        elif len(sites) == 3:
            m = F.interpolate(m[None, None], size=sites, mode="trilinear", align_corners=False)[0, 0]
        else:
            return None
        return m.flatten().to(part.device)

    def edit(self, part):
        """part [B, C, *sites] x0 -> edited."""
        lcs = self.lcs.to(part.device)
        if part.shape[1] != lcs.B.shape[1]:
            return part
        out = []
        m = self._mask_for(part)
        for b in range(part.shape[0]):
            x = part[b].float().reshape(part.shape[1], -1).t()                   # [N, C]
            C = lcs.enter(x)
            w = m if m is not None else torch.ones(C.shape[0], device=C.device)
            wsum = w.sum().clamp_min(1e-6)
            Cbar = (C * w[:, None]).sum(0) / wsum
            h_t, s_t, l_t = self.target
            dev = C.device
            new = []
            if self.mode in ("Type I (mean shift)", "Type I + II"):
                c_star = lcs.from_hsl(torch.tensor([h_t], device=dev), torch.tensor([s_t], device=dev),
                                      torch.tensor([l_t], device=dev))[0]
                if not self.lightness:
                    # keep the region's lightness coordinate
                    c_star = c_star + ((Cbar - c_star) @ lcs.a_unit) * lcs.a_unit
                new.append(C + (c_star - Cbar))
            if self.mode in ("Type II (HSL shift)", "Type I + II"):
                h, s, l = lcs.to_hsl(C)
                ang = h * 2 * math.pi
                mh = torch.atan2((torch.sin(ang) * w).sum(), (torch.cos(ang) * w).sum()) / (2 * math.pi)
                ms = (s * w).sum() / wsum
                ml = (l * w).sum() / wsum
                dh = torch.remainder(h_t - mh + 0.5, 1.0) - 0.5
                h2 = torch.remainder(h + dh, 1.0)
                s2 = (s + (s_t - ms)).clamp(0, 1) if self.saturation else s
                l2 = (l + (l_t - ml)).clamp(0, 1) if self.lightness else l
                new.append(lcs.from_hsl(h2, s2, l2))
            Cn = sum(new) / len(new)
            dC = (Cn - C) * w[:, None] * self.strength
            x2 = x + lcs.leave_delta(dC)
            out.append(x2.t().reshape(part[b].shape).to(part.dtype))
        return torch.stack(out)

    def post_cfg(self, args):
        x0 = args["denoised"]
        mo = args.get("model_options", {})
        sigma = args["sigma"]
        step, total, first = schedule_position(sigma, mo)
        frac = step / total if step is not None else 0.0
        if not (self.start <= frac < self.end + 1e-9) or self.strength == 0:
            return x0
        shapes = None
        cond = args.get("cond", None)
        try:
            shapes = cond[0]["model_conds"]["latent_shapes"].cond
        except Exception:
            shapes = None
        parts = split(x0, shapes)
        parts[0] = self.edit(parts[0])              # colour lives in the image / video stream
        if not self.logged and first:
            self.logged.add(step)
            print(f"{LOG} from step {step}/{total} to {self.end:.0%}: {self.mode} toward HSL "
                  f"({self.target[0]:.2f}, {self.target[1]:.2f}, {self.target[2]:.2f}) x{self.strength}")
        return join(parts, x0, shapes)


def read_color(lcs, latent_part):
    """Mean colour of a latent [B, C, *sites] as hex (diagnostic)."""
    lcs = lcs.to(latent_part.device)
    x = latent_part[0].float().reshape(latent_part.shape[1], -1).t()
    C = lcs.enter(x).mean(0, keepdim=True)
    h, s, l = lcs.to_hsl(C)
    r, g, b = colorsys.hls_to_rgb(float(h[0]), float(l[0]), float(s[0]))
    return "#{:02X}{:02X}{:02X}".format(*(max(0, min(255, round(c * 255))) for c in (r, g, b)))
