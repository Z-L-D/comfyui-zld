"""
CSVR pieces for ComfyUI (arXiv 2612.25010, "CSVR: Code as a World Simulator, Video Models as Real-Time Renderers").

CSVR keeps the world as executable code, renders each camera's view of the simulator state as a *shaded coarse RGB*
guide video, and has a causal LTX-2.5 renderer turn the guide into photoreal video. Two parts of that carry over to a
ComfyUI box world without the paper's live streaming server:

  * Guide rendering. The paper's ablation (Table 5) ranks guide styles: shaded coarse RGB (EPE 0.89 px) beats a white
    mesh (1.30) and a structural proxy (1.53). render_guides() draws the JiT-World box plan as shaded coarse RGB (each
    box in its planner colour, Lambert shading, a ground plane), as a white mesh, as JiT-style outlines, or as depth.
    Projection and camera conventions are jit_world's, so the same plan drives both renderers.
  * State-Prioritized Causal Rendering (SPCR, paper sec. 3.3): at denoising step i every target query adds log(gamma_i)
    to its attention logits on the current guide's keys, alpha_j = softmax(q.k_j/sqrt(d) + log(gamma_i) 1[j in R_k]).
    The paper's schedules: 2 steps (4, 1), 3 steps (4, 4, 1), 4 steps (4, 4, 1, 1); the released code duplicates the
    reference K/V gamma times, which is the same thing. ComfyUI's LTX guide attention mask already adds
    log(strength) on guide keys, so spcr_entries() rescales each guide entry's strength per step.

What differs from the paper: CSVR encodes the guide in a separate reference pass and caches its K/V, so guide tokens
never attend to the target. ComfyUI's LTX guides are in-sequence tokens, and its mask applies the same weight to
guide queries reading target keys. Values the paper does not give (light direction, ambient level, ground colour)
are exposed as inputs. The chunk-causal streaming renderer (sink + window KV history, pipelined decode) is not
ported. The CSVR code is under a non-commercial academic licence and is not vendored here; nothing below is copied
from it.
"""
import math
import re

import numpy as np
import torch

from .jit_world import (FACES, _clip_depth, box_colors, box_corners, box_state, camera_basis, intrinsics, parse_plan,
                        plan_camera, project_plan, render_box_video)

LOG = "[CSVR]"
STYLES = ("shaded coarse RGB", "white mesh", "outline (JiT-World)", "depth", "DUVF (Design2Real)")
PAPER_SCHEDULES = {2: (4.0, 1.0), 3: (4.0, 4.0, 1.0), 4: (4.0, 4.0, 1.0, 1.0)}

# Design2Real's DUVF proxy (d2r/proxy/duvf.py, Apache-2.0; constants re-stated, not copied): R = log depth over
# 0.3..256 m (near bright, no hit 0), G/B = one of Code World Model's 12 semantic IDs on a 4x3 chroma grid.
DUVF_NEAR, DUVF_FAR = 0.3, 256.0
DUVF_U, DUVF_V = (32, 96, 160, 224), (43, 128, 213)
DUVF_VOID, DUVF_STRUCTURE, DUVF_FRONT, DUVF_PROP = 0, 6, 8, 11
_ARCH = re.compile(r"\b(wall|floor|ceiling|baseboard|skirting|doors?|doorframe|windows?|stairs?|staircase|beam|column|pillar)\b")


def _hex(c, fallback):
    try:
        c = str(c).lstrip("#")
        if len(c) == 3:
            c = "".join(ch * 2 for ch in c)
        return tuple(int(c[i:i + 2], 16) / 255.0 for i in (0, 2, 4))
    except Exception:  # noqa: BLE001
        return fallback


def _face_normals(corners):
    centre = corners.mean(0)
    out = []
    for face in FACES:
        p = corners[list(face)]
        n = np.cross(p[1] - p[0], p[2] - p[0])
        ln = np.linalg.norm(n)
        if ln < 1e-12:
            n = np.cross(p[2] - p[0], p[3] - p[0])
            ln = np.linalg.norm(n)
        n = n / max(ln, 1e-12)
        if np.dot(n, p.mean(0) - centre) < 0:
            n = -n
        out.append(n)
    return out


def _front_face(box):
    """Index into FACES of the face coded as 'front' in DUVF, or None. A box's "front" field picks it in the box's
    own axes: "-y" (default for furniture: faces the planner's default camera), "+y", "+x", "-x", or "none"."""
    f = str(box.get("front", "-y")).strip().lower()
    return {"-z": 0, "+z": 1, "-y": 2, "+x": 3, "+y": 4, "-x": 5}.get(f)


def _raster(tris, owners, K, W, H):
    """Per-triangle bounding-box z-buffer at pixel centres. tris [M,3,3] camera space (x right, y up, z forward).
    Returns owner map [H,W] (-1 = empty) and depth [H,W] (inf = empty)."""
    depth = torch.full((H, W), float("inf"), dtype=torch.float32)
    own = torch.full((H, W), -1, dtype=torch.long)
    if not len(tris):
        return own, depth
    t = np.asarray(tris, dtype=np.float64)
    xs = K["fx"] * t[..., 0] / t[..., 2] + K["cx"]
    ys = K["cy"] - K["fy"] * t[..., 1] / t[..., 2]
    for i in range(len(t)):
        x, y, z = xs[i], ys[i], t[i, :, 2]
        x0, x1 = max(0, int(math.floor(x.min() - 0.5))), min(W - 1, int(math.ceil(x.max() - 0.5)))
        y0, y1 = max(0, int(math.floor(y.min() - 0.5))), min(H - 1, int(math.ceil(y.max() - 0.5)))
        if x0 > x1 or y0 > y1:
            continue
        den = (y[1] - y[2]) * (x[0] - x[2]) + (x[2] - x[1]) * (y[0] - y[2])
        if abs(den) < 1e-12:
            continue
        py, px = torch.meshgrid(torch.arange(y0, y1 + 1, dtype=torch.float64) + 0.5,
                                torch.arange(x0, x1 + 1, dtype=torch.float64) + 0.5, indexing="ij")
        a = ((y[1] - y[2]) * (px - x[2]) + (x[2] - x[1]) * (py - y[2])) / den
        b = ((y[2] - y[0]) * (px - x[2]) + (x[0] - x[2]) * (py - y[2])) / den
        c = 1.0 - a - b
        inside = (a >= -1e-9) & (b >= -1e-9) & (c >= -1e-9)
        if not bool(inside.any()):
            continue
        inv = a / z[0] + b / z[1] + c / z[2]
        d = torch.where(inside & (inv > 0), 1.0 / inv.clamp(min=1e-12), torch.full_like(inv, float("inf"))).float()
        reg = depth[y0:y1 + 1, x0:x1 + 1]
        upd = d < reg
        depth[y0:y1 + 1, x0:x1 + 1] = torch.where(upd, d, reg)
        own[y0:y1 + 1, x0:x1 + 1] = torch.where(upd, torch.full_like(upd, owners[i], dtype=torch.long),
                                                own[y0:y1 + 1, x0:x1 + 1])
    return own, depth


def _backdrop_image(info):
    """RGB float [H,W,3] for a planner backdrop {filename, subfolder, type}, read with PIL from ComfyUI's input /
    output / temp folder only (path must stay inside it). None if missing."""
    try:
        import os
        import folder_paths
        from PIL import Image
        typ = str((info or {}).get("type") or "input")
        if typ not in ("input", "output", "temp"):
            return None
        base = os.path.abspath(folder_paths.get_directory_by_type(typ))
        name = os.path.basename(str(info.get("filename") or ""))
        path = os.path.abspath(os.path.join(base, str(info.get("subfolder") or ""), name))
        if not name or os.path.commonpath([path, base]) != base or not os.path.isfile(path):
            return None
        with Image.open(path) as im:
            return torch.from_numpy(np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0)
    except Exception as e:  # noqa: BLE001
        print(f"{LOG} backdrop image not loaded: {e}")
        return None


def _paint_backdrops(img, own, cards, pos, R, K):
    """Texture backdrop cards: cards = {owner index: (corners, image)}; the image spans the box's -y face, upright."""
    H, W = own.shape
    for o, (c, tex) in cards.items():
        m = own == o
        if not bool(m.any()):
            continue
        py, px = torch.nonzero(m, as_tuple=True)
        dx = (px.double() + 0.5 - K["cx"]) / K["fx"]
        dy = -(py.double() + 0.5 - K["cy"]) / K["fy"]
        dirs = torch.stack([dx, dy, torch.ones_like(dx)], -1) @ torch.from_numpy(R)
        c0 = torch.from_numpy(c[0]); ex = torch.from_numpy(c[1] - c[0]); ez = torch.from_numpy(c[4] - c[0])
        n = torch.linalg.cross(ex, ez)
        den = dirs @ n
        t = ((c0 - torch.from_numpy(pos)) @ n) / torch.where(den.abs() < 1e-12, torch.full_like(den, 1e-12), den)
        hit = torch.from_numpy(pos) + t.unsqueeze(-1) * dirs - c0
        u = (hit @ ex) / float(ex @ ex)
        v = (hit @ ez) / float(ez @ ez)
        grid = torch.stack([u * 2 - 1, (1 - v) * 2 - 1], -1).float().view(1, 1, -1, 2)
        smp = torch.nn.functional.grid_sample(tex.permute(2, 0, 1).unsqueeze(0), grid, mode="bilinear",
                                              padding_mode="border", align_corners=False)
        img[py, px] = smp[0, :, 0].t()


def _shadow_device():
    try:
        import comfy.model_management as mm
        d = mm.get_torch_device()
        return d if d.type == "cuda" else torch.device("cpu")
    except Exception:  # noqa: BLE001
        return torch.device("cpu")


def render_guides(plan, W, H, style="shaded coarse RGB", ground="checker", light_azimuth=-150.0, light_elevation=50.0,
                  ambient=0.35, ground_color="#8c8a84", sky_color="#b9c7d6", ground_extent=80.0, near=0.08, far=200.0,
                  progress=None, use_sun=False, shadow_samples=8):
    """Box plan -> guide video. Returns frames float32 [T,H,W,3] in 0..1, depth float32 [T,H,W] (camera z in metres,
    inf = sky) and a box mask [T,H,W] (1 where a box is the nearest surface). use_sun: light the scene with the plan's
    own keyframed sun and its shadows (planner_light.py) when it has one, instead of light_azimuth / light_elevation."""
    from . import planner_light as PL
    plan = parse_plan(plan)
    use_sun = use_sun and PL.has_sun(plan) and style in ("shaded coarse RGB", "white mesh")
    if style not in STYLES:
        raise ValueError(f"{LOG} unknown style {style}")
    boxes = [b for b in plan["boxes"] if not b.get("hidden")]
    T = int(plan["frames"])
    if style == "outline (JiT-World)":
        ann, _, ids = project_plan(plan, W, H, plan.get("occlusion", True))
        vid = render_box_video(ann, ids)
        return vid, torch.full((T, H, W), float("inf")), (vid.amax(-1) > 0).float()
    pal = box_colors(len(boxes))
    base = []
    for j, b in enumerate(boxes):
        fb = tuple(v / 255.0 for v in pal[j])
        base.append((0.86, 0.86, 0.86) if style == "white mesh" else _hex(b.get("color"), fb))
    az, el = math.radians(light_azimuth), math.radians(light_elevation)
    L = np.array([math.sin(az) * math.cos(el), math.cos(az) * math.cos(el), math.sin(el)])
    gcol = np.array((0.80, 0.80, 0.80) if style == "white mesh" else _hex(ground_color, (0.55, 0.54, 0.52)))
    scol = np.array(_hex(sky_color, (0.72, 0.78, 0.84)))
    frames, depths, masks = [], [], []
    textures = {}
    for f in range(T):
        cam = plan_camera(plan, f)
        K = intrinsics(W, H, cam["fov"])
        right, up, fwd = camera_basis(cam["yaw"], cam["pitch"])
        R = np.stack([right, up, fwd])
        pos = np.asarray(cam["position"], dtype=np.float64)
        tris, owners, shade, sem, nrm = [], [], [], [], []
        cards = {}
        sun = PL.sun_at(plan, f) if use_sun else None
        if sun:
            L = PL.direction(sun["azimuth"], sun["elevation"])
        for j, b in enumerate(boxes):
            corners = box_corners(box_state(b, f))
            normals = _face_normals(corners)
            pts = (corners - pos) @ R.T
            for fi, face in enumerate(FACES):
                poly = _clip_depth(pts[list(face)], near, True)
                if len(poly) < 3:
                    continue
                poly = _clip_depth(poly, far, False)
                # with a sun, faces keep their plain colour here and are lit pixel by pixel below
                lam = 1.0 if sun else ambient + (1.0 - ambient) * max(0.0, float(np.dot(normals[fi], L)))
                nrm.append(normals[fi])
                col = np.clip(np.array(base[j]) * lam, 0, 1)
                for i in range(1, len(poly) - 1):
                    tris.append(poly[[0, i, i + 1]])
                    owners.append(len(shade))
                if fi == 2 and b.get("image") and style == "shaded coarse RGB":
                    if id(b) not in textures:
                        textures[id(b)] = _backdrop_image(b["image"])
                    if textures[id(b)] is not None:
                        cards[len(shade)] = (corners, textures[id(b)])
                shade.append(col)
                arch = bool(_ARCH.search(str(b.get("label") or "").lower())) or b.get("structure", False)
                front = (not arch) and fi == _front_face(b)
                sem.append(DUVF_FRONT if front else (DUVF_STRUCTURE if arch else DUVF_PROP))
        gidx = -2
        if ground != "none":
            e = float(ground_extent)
            quad = np.array([[pos[0] - e, pos[1] - e, 0.0], [pos[0] + e, pos[1] - e, 0.0],
                             [pos[0] + e, pos[1] + e, 0.0], [pos[0] - e, pos[1] + e, 0.0]])
            poly = _clip_depth((quad - pos) @ R.T, near, True)
            if len(poly) >= 3:
                poly = _clip_depth(poly, far, False)
                gidx = len(shade)
                shade.append(gcol * (1.0 if sun else ambient + (1.0 - ambient) * max(0.0, L[2])))
                nrm.append(np.array([0.0, 0.0, 1.0]))
                sem.append(DUVF_STRUCTURE)
                for i in range(1, len(poly) - 1):
                    tris.append(poly[[0, i, i + 1]])
                    owners.append(gidx)
        own, dep = _raster(tris, owners, K, W, H)
        if style == "DUVF (Design2Real)":
            valid = torch.isfinite(dep)
            dcl = dep.clamp(DUVF_NEAR, DUVF_FAR)
            nd = (math.log(DUVF_FAR) - torch.log(dcl)) / (math.log(DUVF_FAR) - math.log(DUVF_NEAR))
            dch = torch.where(valid, torch.floor(nd.clamp(0, 1) * 255.0 + 0.5), torch.zeros_like(nd))
            semt = torch.tensor(sem if sem else [0], dtype=torch.long)
            sid = torch.where(own >= 0, semt[own.clamp(min=0)], torch.full_like(own, DUVF_VOID))
            u = torch.tensor(DUVF_U, dtype=torch.float32)[sid % 4]
            v = torch.tensor(DUVF_V, dtype=torch.float32)[sid // 4]
            img = torch.stack([dch, u, v], -1) / 255.0
        elif style == "depth":
            inv = torch.where(torch.isfinite(dep), 1.0 / dep.clamp(min=1e-3), torch.zeros_like(dep))
            mx = float(inv.max()) if float(inv.max()) > 0 else 1.0
            img = (inv / mx).unsqueeze(-1).expand(H, W, 3)
        else:
            # sky: vertical gradient, lighter toward the horizon
            v = torch.linspace(0, 1, H).view(H, 1, 1)
            sky = torch.tensor(scol, dtype=torch.float32).view(1, 1, 3) * (0.85 + 0.15 * v)
            if sun:   # the sky dims as the sun sets
                dim = 0.2 + 0.8 * min(1.0, max(0.0, (sun["elevation"] + 6.0) / 20.0))
                sky = sky * dim
            img = sky.expand(H, W, 3).clone()
            cols = torch.tensor(np.array(shade) if shade else np.zeros((1, 3)), dtype=torch.float32)
            hit = own >= 0
            img[hit] = cols[own[hit]]
            if cards:
                _paint_backdrops(img, own, cards, pos, R, K)
            if gidx >= 0 and ground == "checker":
                g = own == gidx
                if bool(g.any()):
                    py, px = torch.nonzero(g, as_tuple=True)
                    dx = (px.double() + 0.5 - K["cx"]) / K["fx"]
                    dy = -(py.double() + 0.5 - K["cy"]) / K["fy"]
                    dirs = (torch.stack([dx, dy, torch.ones_like(dx)], -1) @ torch.from_numpy(R))
                    tt = -pos[2] / dirs[:, 2].clamp(max=-1e-9)
                    wx, wy = pos[0] + tt * dirs[:, 0], pos[1] + tt * dirs[:, 1]
                    chk = ((torch.floor(wx) + torch.floor(wy)) % 2 == 0).float()
                    fade = torch.exp(-(tt / 40.0))   # checker fades with distance, avoids moire
                    img[py, px] = img[py, px] * (1.0 - 0.12 * (chk * fade)).float().unsqueeze(-1)
            if sun and bool(hit.any()):
                py, px = torch.nonzero(hit, as_tuple=True)
                dev = _shadow_device()
                z = dep[py, px].double()
                cam_pts = torch.stack([(px + 0.5 - K["cx"]) / K["fx"] * z, -(py + 0.5 - K["cy"]) / K["fy"] * z, z], -1)
                world = (cam_pts @ torch.from_numpy(R) + torch.from_numpy(pos)).to(dev, torch.float32)
                n = torch.tensor(np.array(nrm), dtype=torch.float32)[own[py, px]].to(dev)
                lam = (n @ torch.tensor(L, dtype=torch.float32, device=dev)).clamp(min=0) * sun["strength"]
                if sun["strength"] > 0:
                    lam = lam * PL.lit(world, n, L, PL.casters(plan, f), sun["softness"], shadow_samples)
                # light adds up in linear space; the shade differs a little by direction, so corners stay readable
                shade_l = sun["ambient"] * PL.shade(n)
                img[py, px] = img[py, px] * (shade_l + (1.0 - sun["ambient"]) * lam).clamp(min=0).pow(1 / 2.2).cpu().unsqueeze(-1)
            if gidx >= 0:
                g = own == gidx
                fog = (1.0 - torch.exp(-dep[g] / 60.0)).unsqueeze(-1)
                img[g] = img[g] * (1 - fog) + torch.tensor(scol, dtype=torch.float32) * (dim if sun else 1.0) * fog
        frames.append(img.clamp(0, 1))
        depths.append(dep)
        masks.append(((own >= 0) & (own != gidx)).float())
        if progress is not None:
            progress(f + 1, T)
    return torch.stack(frames), torch.stack(depths), torch.stack(masks)


# --------------------------------------------------------------------------------------------- SPCR

def parse_schedule(text):
    vals = []
    for tok in str(text).replace(";", ",").split(","):
        tok = tok.strip()
        if tok:
            v = float(tok)
            if v <= 0:
                raise ValueError(f"{LOG} priority values must be > 0 (got {v})")
            vals.append(v)
    if not vals:
        raise ValueError(f"{LOG} empty priority schedule")
    return vals


def step_index(sigma, sample_sigmas):
    if sample_sigmas is None:
        return 0
    s = sample_sigmas.flatten().float().cpu()
    return int((s - float(sigma)).abs().argmin())


def gamma_for_step(schedule, i):
    return schedule[min(max(i, 0), len(schedule) - 1)]


def spcr_entries(entries, gamma, guides=None):
    """Guide entries with strength multiplied by gamma. guides: indices to prioritise (None = all)."""
    out = []
    for k, e in enumerate(entries):
        if guides is None or k in guides:
            e = dict(e)
            e["strength"] = float(e.get("strength", 1.0)) * gamma
        out.append(e)
    return out
