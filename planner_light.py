"""
A keyframed sun for the box world planner, with shadows, for steering the light of a generated video.

The idea is a community technique (Reddit, r/StableDiffusion, "Blocking can also control lighting", December 2026): block a
room with plain boxes, move a sun lamp over the clip, render that, and give the render to MiniMax H3 as a reference video
whose light the prompt asks it to follow. Plain boxes are enough, because the model only needs to see where the bright
patches and the shadows fall; neutral grey surfaces work best, since box colours leak into the result.

What this file adds to the planner's scene (all optional; a scene without "sun" renders exactly as before):

    "sun": {"keys": [{"f", "azimuth", "elevation", "strength"}], "ease", "ambient", "softness"}

azimuth is the direction the sun shines FROM, in degrees, 0 = from +y, 90 = from +x, as in Box World Guide Render.
elevation is its height above the horizon; below 0 the sun gives no light. softness is the half-angle of the sun in degrees
(the real sun is 0.27); shadow edges widen with distance from the caster, as they do outdoors.

Shadows are exact rays from every visible surface point to the sun, tested against every box, so light falls through any gap
between boxes. A box with "casts_shadow": false (window glass, a backdrop) lets the light through. There is no bounced light:
"ambient" fills the shade, a little brighter on surfaces that face up than on ceilings, so a grey room keeps readable corners.
"""
import math

import numpy as np
import torch

from .jit_world import _sample_keys, box_rotation, box_state, plan_camera

DEFAULTS = dict(azimuth=-150.0, elevation=50.0, strength=1.0)
FIELDS = ("azimuth", "elevation", "strength")


def has_sun(plan):
    s = plan.get("sun") if isinstance(plan, dict) else None
    return bool(s and s.get("keys"))


def sun_at(plan, frame):
    s = plan["sun"]
    keys = [dict(DEFAULTS, **k) for k in s["keys"]]
    o = _sample_keys(keys, frame, FIELDS, s.get("ease", "linear"))
    o["ambient"] = min(1.0, max(0.0, float(s.get("ambient", 0.25))))
    o["softness"] = max(0.0, float(s.get("softness", 0.5)))
    o["strength"] = max(0.0, float(o["strength"])) if o["elevation"] > 0 else 0.0
    return o


def direction(azimuth, elevation):
    a, e = math.radians(azimuth), math.radians(elevation)
    return np.array([math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), math.sin(e)])


def _disc(L, softness, n):
    """n directions spread evenly over the sun's disc (sunflower layout)."""
    if n <= 1 or softness <= 0:
        return [L]
    a = np.cross(L, [0.0, 0.0, 1.0] if abs(L[2]) < 0.9 else [1.0, 0.0, 0.0])
    a /= np.linalg.norm(a)
    b, r = np.cross(L, a), math.tan(math.radians(softness))
    out = []
    for i in range(n):
        q, t = r * math.sqrt((i + 0.5) / n), i * 2.399963
        d = L + q * (math.cos(t) * a + math.sin(t) * b)
        out.append(d / np.linalg.norm(d))
    return out


def casters(plan, frame, only=None):
    out = []
    for b in plan["boxes"]:
        if b.get("hidden") or b.get("casts_shadow") is False or (b.get("image") and b.get("casts_shadow") is not True):
            continue
        st = box_state(b, frame)
        out.append((np.asarray(st["center"], float), box_rotation(st), np.maximum(np.abs(np.asarray(st["size"], float)) / 2, 1e-4)))
    return out


def lit(points, normals, L, boxes, softness=0.0, samples=1, chunk=400000):
    """Share of the sun each point sees, 0 to 1. points, normals: [N,3] tensors in world space."""
    dirs = _disc(np.asarray(L, float), softness, samples)
    big = sorted(boxes, key=lambda b: -float(np.sort(b[2])[1:].prod()))     # largest faces first
    out = torch.zeros(len(points), dtype=torch.float32, device=points.device)
    for i in range(0, len(points), chunk):
        p, n = points[i:i + chunk].float(), normals[i:i + chunk].float()
        o = p + n * 2e-3                                             # off the surface, so it does not shade itself
        tot = torch.zeros(len(p), device=p.device)
        for d in dirs:
            dt = torch.tensor(d, dtype=torch.float32, device=p.device)
            idx = ((n @ dt) > 0).nonzero()[:, 0]                      # points not shaded yet; most drop out at the first walls
            for c, R, h in big:
                if not len(idx):
                    break
                Rt = torch.tensor(R, dtype=torch.float32, device=p.device)
                hh = torch.tensor(h, dtype=torch.float32, device=p.device)
                q = (o[idx] - torch.tensor(c, dtype=torch.float32, device=p.device)) @ Rt
                v = dt @ Rt
                v = torch.where(v.abs() < 1e-7, torch.full_like(v, 1e-7), v)
                t0, t1 = (-hh - q) / v, (hh - q) / v
                near, far = torch.minimum(t0, t1).amax(1), torch.maximum(t0, t1).amin(1)
                idx = idx[~((far > near) & (far > 1e-3))]
            tot[idx] += 1.0
        out[i:i + chunk] = tot / len(dirs)
    return out


def shade(normals):
    """Relative brightness of the shade by surface direction, 1 on average: floors 1.2, ceilings 0.8, side walls between."""
    return 1.0 + 0.2 * normals[..., 2] + 0.1 * normals[..., 0]


def indoors(plan, frame=0):
    """Is there a box over the camera?"""
    pos = torch.tensor([plan_camera(plan, frame)["position"]], dtype=torch.float32)
    return float(lit(pos, torch.tensor([[0.0, 0.0, 1.0]]), [0.0, 0.0, 1.0], casters(plan, frame))[0]) < 0.5


def moves(plan):
    T = max(1, int(plan.get("frames", 1)))
    a, b = [np.array([sun_at(plan, f)[k] for k in ("azimuth", "elevation")]) for f in (0, T - 1)]
    m = np.array([sun_at(plan, T // 2)[k] for k in ("azimuth", "elevation")])
    return max(np.abs(a - b).max(), np.abs(a - m).max()) > 1.0


def prompt(plan, video=1, picture=0):
    """The prompt lines that ask a reference-to-video model to take only the light from the guide."""
    if not has_sun(plan):
        return ""
    v, mov, room = f"<Video {int(video)}>", moves(plan), indoors(plan)
    where = "Lit only by the sun through the windows" if room else "Lit only by the sun"
    out = [f"{v} also provides the sunlight: where the bright patches and the shadows lie in every frame" + (" and how they travel." if mov else "."),
           f"Every bright patch and every shadow lies where it lies in the same frame of {v}" + (", and moves as it moves there." if mov else ", and stays there.")]
    if int(picture) > 0:
        out.append(f"Use the layout, furniture and materials of <Picture {int(picture)}> but not its lighting.")
    out.append(where + (f"; the sunlight and the shadows change all through the take exactly as in {v}." if mov else f", exactly as in {v}."))
    if mov:
        out.append("Time runs fast outside: the sun crosses the sky within the take.")
    return "\n".join(out)
