# surface_memory.py
#
# Box World Surface Memory: what earlier clips of a box world looked like, moved onto the next camera path.
# After WorldGPT (arXiv 2612.41293), which keeps an appearance memory for programmable worlds: for every pixel of the new view
# take the surface point under it, look for the earliest earlier frame that saw the same point (inside the picture, right
# depth, same object, valid surface) and copy its colour; what nobody saw is filled with the plain box render. A token
# counts as remembered when at least 95 % of its pixels are.
#
# WorldGPT then trains Wan to read that memory. Here the picture goes to Memory Anchor Canvas (MemAnchor's untrained sampling
# side), to a masked video-to-video run, or to any model that takes a guide video.
#
# Points are kept in each box's own coordinates, so a box that has moved, turned or changed size carries its surface along.
# Added here: a choice between the earliest and the best view (largest on screen, seen from a similar side), and a limit
# on how steeply a surface may have been seen.
#
# Limit: the generated picture only matches the boxes roughly. Whatever sticks out of its box is not remembered, and a
# picture that drifted from its boxes is remembered with that error.

import math

import numpy as np
import torch
import torch.nn.functional as F

from .csvr import _raster
from .jit_world import (FACES, _clip_depth, box_corners, box_rotation, box_state, camera_basis, intrinsics, parse_plan, plan_camera)

LOG = "[ZLD][SurfaceMemory]"
PICK = ("earliest (paper)", "best view")


def frame_of(i, n_pictures, n_plan):
    return i * (n_plan - 1) / max(1, n_pictures - 1) if n_pictures != n_plan else float(i)


class View:
    """Which surface each pixel shows, and where. owner: -1 nothing, 0.. box index, len(boxes) ground."""

    def __init__(self, plan, boxes, frame, W, H, ground=True, extent=80.0, device="cpu"):
        cam = plan_camera(plan, frame)
        self.K, self.W, self.H = intrinsics(W, H, cam["fov"]), W, H
        right, up, fwd = camera_basis(cam["yaw"], cam["pitch"])
        R, pos = np.stack([right, up, fwd]), np.asarray(cam["position"], dtype=np.float64)
        tris, owners = [], []
        self.states = []

        def add(quad, o):
            poly = _clip_depth(quad, 0.08, True)
            poly = _clip_depth(poly, 200.0, False) if len(poly) >= 3 else poly
            for i in range(1, len(poly) - 1):
                tris.append(poly[[0, i, i + 1]])
                owners.append(o)
        for j, b in enumerate(boxes):
            st = box_state(b, frame)
            self.states.append((torch.tensor(np.asarray(st["center"], dtype=np.float64)), torch.tensor(box_rotation(st)),
                                torch.tensor(np.abs(np.asarray(st["size"], dtype=np.float64)).clip(1e-6))))
            pts = (box_corners(st) - pos) @ R.T
            for face in FACES:
                add(pts[list(face)], j)
        if ground:
            e = extent
            q = np.array([[pos[0] - e, pos[1] - e, 0.0], [pos[0] + e, pos[1] - e, 0.0], [pos[0] + e, pos[1] + e, 0.0], [pos[0] - e, pos[1] + e, 0.0]])
            add((q - pos) @ R.T, len(boxes))
        own, dep = _raster(tris, owners, self.K, W, H)
        self.owner, self.depth = own.to(device), dep.to(device)
        self.R, self.pos = torch.tensor(R, dtype=torch.float32, device=device), torch.tensor(pos, dtype=torch.float32, device=device)
        self.states = [tuple(a.to(device, torch.float32) for a in s) for s in self.states]

    def points(self):
        """World points and outward normals of the covered pixels: (pixel index, owner, point, normal)."""
        idx = torch.nonzero(self.owner.flatten() >= 0)[:, 0]
        y, x = idx // self.W, idx % self.W
        z = self.depth.flatten()[idx]
        cam = torch.stack([(x + 0.5 - self.K["cx"]) / self.K["fx"] * z, -(y + 0.5 - self.K["cy"]) / self.K["fy"] * z, z], -1)
        return idx, self.owner.flatten()[idx], cam @ self.R + self.pos

    def project(self, p):
        c = (p - self.pos) @ self.R.T
        z = c[:, 2]
        zz = z.clamp_min(1e-6)
        return self.K["fx"] * c[:, 0] / zz + self.K["cx"], self.K["cy"] - self.K["fy"] * c[:, 1] / zz, z


def fill_holes(img, mask):
    """Pull-push: uncovered pixels take a smooth continuation of their surroundings. img [H,W,3], mask [H,W]."""
    a, m = (img * mask[..., None]).permute(2, 0, 1)[None], mask[None, None].float()
    if float(m.sum()) == 0:
        return torch.full_like(img, 0.5)
    levels = [(a, m)]
    while min(a.shape[-2:]) > 1:
        a, m = F.avg_pool2d(a, 2, ceil_mode=True), F.avg_pool2d(m, 2, ceil_mode=True)
        levels.append((a, m))
        if float(m.min()) > 0:
            break
    a, m = levels[-1]
    cur = torch.where(m > 0, a / m.clamp_min(1e-8), (a.sum((-2, -1), keepdim=True) / m.sum().clamp_min(1e-8)))
    for a, m in reversed(levels[:-1]):
        cur = F.interpolate(cur, size=a.shape[-2:], mode="bilinear", align_corners=False)
        cur = torch.where(m > 0, a / m.clamp_min(1e-8), cur)
    return cur[0].permute(1, 2, 0)


def recall(images, history_plan, next_plan, W, H, pick=PICK[0], depth_tol=0.02, max_angle=80.0, max_views=24, ground=True, fill="box render",
           earlier=None, earlier_mask=None, device="cpu", progress=None):
    """images [N,h,w,3] of the earlier clip -> canvas [T,H,W,3], mask [T,H,W], source index [T,H,W] (-1 = none)."""
    hp, np_ = parse_plan(history_plan), parse_plan(next_plan)
    boxes = [b for b in np_["boxes"] if not b.get("hidden")]
    ids = {b["id"]: j for j, b in enumerate(boxes)}
    old = [b for b in hp["boxes"] if not b.get("hidden")]
    remap = torch.full((len(old) + 2,), -2, dtype=torch.long, device=device)            # old owner -> new owner
    for j, b in enumerate(old):
        remap[j] = ids.get(b["id"], -2)
    remap[len(old)] = len(boxes)
    N, h, w = images.shape[0], images.shape[1], images.shape[2]
    take = sorted({int(round(i)) for i in np.linspace(0, N - 1, min(N, max(1, max_views)))})
    views = []
    for i in take:
        v = View(hp, old, frame_of(i, N, int(hp["frames"])), w, h, ground, device=device)
        v.owner = remap[v.owner] if len(old) else torch.where(v.owner == 0, len(boxes), -2)
        v.pos_of = {ids[b["id"]]: v.states[j] for j, b in enumerate(old) if b["id"] in ids}
        views.append((i, v, images[i, ..., :3].to(device, torch.float32).permute(2, 0, 1)[None]))
    T = int(np_["frames"])
    canvas, masks, src = [], [], []
    cos_min = math.cos(math.radians(max_angle))
    base = None
    if fill == "box render":
        from .csvr import render_guides
        base = render_guides(np_, W, H, "white mesh", "plain" if ground else "none")[0]
    for f in range(T):
        t = View(np_, boxes, f, W, H, ground, device=device)
        idx, own, P = t.points()
        out, best = torch.zeros(H * W, 3, device=device), torch.zeros(H * W, device=device)
        frm = torch.full((H * W,), -1, dtype=torch.long, device=device)
        # box coordinates of every point, and the face it lies on
        local, nrm = P.clone(), torch.zeros_like(P)
        nrm[:, 2] = 1.0
        for j in range(len(boxes)):
            m = own == j
            if bool(m.any()):
                c, R, s = t.states[j]
                q = (P[m] - c) @ R / s                                       # -0.5 .. 0.5
                local[m] = q
                a = q.abs().argmax(1)
                nrm[m] = F.one_hot(a, 3).float() * q.gather(1, a[:, None]).sign()
        for i, v, pic in views:
            todo = torch.ones(len(idx), dtype=torch.bool, device=device) if pick == PICK[1] else frm[idx] < 0
            if not bool(todo.any()):
                break
            pt, nw = local.clone(), nrm.clone()
            known = own == len(boxes)
            for j in range(len(boxes)):
                m = own == j
                if j in v.pos_of and bool(m.any()):
                    c, R, s = v.pos_of[j]
                    pt[m] = (local[m] * s) @ R.T + c
                    nw[m] = nrm[m] @ R.T
                    known = known | m
            sel = torch.nonzero(todo & known)[:, 0]
            if not len(sel):
                continue
            x, y, z = v.project(pt[sel])
            inside = (z > 0.05) & (x >= 0.5) & (y >= 0.5) & (x <= w - 0.5) & (y <= h - 0.5)
            xi, yi = x.long().clamp(0, w - 1), y.long().clamp(0, h - 1)
            to_cam = v.pos - pt[sel]
            cosv = (to_cam * nw[sel]).sum(-1) / to_cam.norm(dim=-1).clamp_min(1e-6)
            tol = depth_tol + 1.5 / v.K["fx"] / cosv.clamp_min(0.02)       # a slanted surface changes depth within one pixel
            ok = inside & (v.owner[yi, xi] == own[sel]) & ((v.depth[yi, xi] - z).abs() <= tol * z) & (cosv >= cos_min)
            sel, x, y, z, cosv = sel[ok], x[ok], y[ok], z[ok], cosv[ok]
            if not len(sel):
                continue
            score = cosv / z ** 2 if pick == PICK[1] else torch.ones_like(z)
            up = score > best[idx[sel]]
            sel, x, y, score = sel[up], x[up], y[up], score[up]
            if not len(sel):
                continue
            g = torch.stack([x / w * 2 - 1, y / h * 2 - 1], -1)[None, None]
            col = F.grid_sample(pic, g, mode="bilinear", padding_mode="border", align_corners=False)[0, :, 0].T
            px = idx[sel]
            out[px], best[px], frm[px] = col, score, i
        out, frm = out.view(H, W, 3), frm.view(H, W)
        m = (frm >= 0).float()
        if earlier is not None:
            k = min(f, earlier.shape[0] - 1)
            e = earlier[k, ..., :3].to(device, torch.float32)
            em = (earlier_mask[min(k, earlier_mask.shape[0] - 1)].to(device) > 0.5) if earlier_mask is not None else torch.ones(H, W, dtype=torch.bool, device=device)
            if e.shape[:2] != (H, W) or em.shape != (H, W):
                raise ValueError(f"{LOG} the earlier canvas is {tuple(e.shape[:2])}, this one {(H, W)}. Use the same width and height in every plan.")
            out, m = torch.where(em[..., None], e, out), torch.where(em, 1.0, m)
        if base is not None:
            out = torch.where(m[..., None] > 0, out, base[f].to(out))
        elif fill == "smooth":
            out = fill_holes(out, m)
        else:
            out = torch.where(m[..., None] > 0, out, torch.full_like(out, 0.5))
        canvas.append(out.clamp(0, 1).cpu())
        masks.append(m.cpu())
        src.append(frm.cpu())
        if progress is not None:
            progress(f + 1, T)
    return torch.stack(canvas), torch.stack(masks), torch.stack(src)
