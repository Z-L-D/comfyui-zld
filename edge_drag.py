# edge_drag.py
#
# Drag Edges: bends an edge map (Canny, line art) the way the drag paths say, for a ControlNet or an edge-control LoRA. The
# geometry is CannyDrag's (arXiv 2612.43825, section 3.3 and B.1; code not released). Its sampler, latent optimisation on
# Stable Diffusion 1.5, is not included: the warped map is what carries over to today's edge-controlled models, and a map per
# frame drives a video model.
#
#   points   every edge pixel in the mask moves by sum_i w_i lambda_i d_i, w_i = inverse distance to handle i (normalised),
#            lambda_i = |q_i - p| / |q_i - h_i|, q_i = where the ray from the handle through the pixel leaves the mask.
#   line     the masked strip becomes a centreline; a spline through the handles (zero at both ends) bends it and each pixel
#            keeps its offset from the nearest point of the centreline.
#   region   the masked pixels move together: the least-squares scale + rotation + shift of the handles.
# Neighbouring edge pixels stay joined after the move. Not given in the paper and chosen here: the kind of spline (cubic for
# three or more handles' worth of points), how the centreline is found (the longest path through the middle of the mask), and
# plain least squares where the paper says "robust fitting". Handles follow their drawn paths, not only a straight line.

import json
import math

import numpy as np
import torch
import torch.nn.functional as F

LOG = "[ZLD][DragEdges]"


def handles(text, width, height, rho, timed=False):
    """(start [N,2], shift at rho [N,2]) in pixels"""
    from .dragav import _along, _path_keys
    data = json.loads(text) if (text or "").strip() else {}
    drags = [d if isinstance(d, dict) else {"points": d} for d in (data if isinstance(data, list) else data.get("drags", []))]
    size = np.array([width, height], dtype=np.float64)
    a, b = [], []
    for d in drags:
        if not d.get("points"):
            continue
        s0, s1 = float(d.get("start", 0.0)), float(d.get("end", 1.0))
        u = np.array([np.clip((rho - s0) / max(s1 - s0, 1e-6), 0.0, 1.0)])
        p = _along(d["points"], u, timed)[0] * size + _path_keys(d, np.array([rho]))[1][0] * size
        h = np.asarray(d["points"][0][:2], dtype=np.float64) * size
        a.append(h)
        b.append(p - h)
    if isinstance(data, dict):
        for q in data.get("hold") or []:
            a.append(np.asarray(q[:2], dtype=np.float64) * size)
            b.append(np.zeros(2))
    if not a:
        raise ValueError("Drag Edges: draw at least one path, from where an edge is to where it should go.")
    return np.stack(a), np.stack(b)


def _exits(p, h, mask, step=0.5):
    """Where the ray h -> p leaves the mask, for each p. [N,2]"""
    d = p - h
    r = np.linalg.norm(d, axis=1)
    u = d / np.maximum(r, 1e-6)[:, None]
    H, W = mask.shape
    t, live = r.copy(), np.ones(len(p), bool)
    for _ in range(int(2 * math.hypot(H, W) / step)):
        q = p + (t - r + step)[:, None] * u
        x, y = np.round(q[:, 0]).astype(int), np.round(q[:, 1]).astype(int)
        inside = (x >= 0) & (y >= 0) & (x < W) & (y < H)
        ok = np.zeros(len(p), bool)
        ok[inside] = mask[y[inside], x[inside]]
        live &= ok
        if not live.any():
            break
        t[live] += step
    return h + (t[:, None]) * u


def move_points(p, h, d, mask):
    dist = np.maximum(np.linalg.norm(p[:, None] - h[None], axis=2), 1e-3)
    w = 1 / dist
    w /= w.sum(1, keepdims=True)
    out = np.zeros_like(p)
    for i in range(len(h)):
        q = _exits(p, h[i], mask)
        lam = np.linalg.norm(q - p, axis=1) / np.maximum(np.linalg.norm(q - h[i], axis=1), 1e-6)
        lam = np.where(np.linalg.norm(p - h[i], axis=1) < 0.5, 1.0, np.clip(lam, 0, 1))
        out += (w[:, i] * lam)[:, None] * d[i]
    return p + out


def centreline(mask, n=256):
    """Ordered points through the middle of a strip, evenly spaced. [n,2]"""
    from scipy import ndimage, sparse
    from scipy.sparse.csgraph import dijkstra
    lab, k = ndimage.label(mask, np.ones((3, 3)))
    if k > 1:
        mask = lab == 1 + np.argmax(ndimage.sum(mask, lab, range(1, k + 1)))
    f = max(1, int(math.sqrt(mask.sum() / 40000)))                 # a very large mask is thinned out first
    m = mask[::f, ::f]
    depth = ndimage.distance_transform_edt(np.pad(m, 1))[1:-1, 1:-1]
    idx = -np.ones(m.shape, int)
    ys, xs = np.nonzero(m)
    if len(ys) < 8:
        raise ValueError("Drag Edges: the line mask is nearly empty.")
    idx[ys, xs] = np.arange(len(ys))
    r, c, near, far = [], [], [], []
    top = depth.max()
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        y2, x2 = ys + dy, xs + dx
        ok = (y2 < m.shape[0]) & (x2 >= 0) & (x2 < m.shape[1])
        j = np.full(len(ys), -1)
        j[ok] = idx[y2[ok], x2[ok]]
        ok = j >= 0
        i = np.nonzero(ok)[0]
        length = math.hypot(dy, dx)
        r.append(i), c.append(j[ok]), far.append(np.full(len(i), length))
        near.append(length * (1 + 8 * (1 - np.minimum(depth[ys[i], xs[i]], depth[ys[j[ok]], xs[j[ok]]]) / top) ** 2))
    g = lambda v: sparse.csr_matrix((np.concatenate(v), (np.concatenate(r), np.concatenate(c))), shape=(len(ys), len(ys)))
    plain = g(far)
    a = int(np.argmax(np.where(np.isfinite(x := dijkstra(plain, False, indices=0)), x, -1)))
    b = int(np.argmax(np.where(np.isfinite(x := dijkstra(plain, False, indices=a)), x, -1)))
    prev = dijkstra(g(near), False, indices=a, return_predecessors=True)[1]
    path = [b]
    while path[-1] != a and prev[path[-1]] >= 0:
        path.append(int(prev[path[-1]]))
    line = np.stack([xs[path], ys[path]], 1).astype(float) * f
    s = max(1.0, len(line) / 40)
    ends = line[0].copy(), line[-1].copy()
    line = ndimage.gaussian_filter1d(line, s, axis=0, mode="nearest")
    line[0], line[-1] = ends
    cum = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))])
    t = np.linspace(0, cum[-1], n)
    return np.stack([np.interp(t, cum, line[:, 0]), np.interp(t, cum, line[:, 1])], 1)


def bend_line(p, h, d, line):
    from scipy.interpolate import CubicSpline, PchipInterpolator
    n = len(line)
    s = [int(np.argmin(((line - q) ** 2).sum(1))) / (n - 1) for q in h]
    keys = {0.0: np.zeros(2), 1.0: np.zeros(2)}
    for si in sorted(set(s)):
        keys[float(np.clip(si, 1 / n, 1 - 1 / n))] = np.mean([d[i] for i in range(len(h)) if s[i] == si], 0)      # two handles on one spot
    ks = np.array(sorted(keys))
    vs = np.stack([keys[k] for k in ks])
    u = (CubicSpline(ks, vs) if len(ks) > 3 else PchipInterpolator(ks, vs))(np.linspace(0, 1, n))
    out = np.empty_like(p)
    for a in range(0, len(p), 20000):
        q = p[a:a + 20000]
        j = ((q[:, None] - line[None]) ** 2).sum(2).argmin(1)
        out[a:a + 20000] = q + u[j]
    return out


def similarity(h, d):
    """(2x2 scale-rotation, shift): the least-squares similarity h -> h + d; one handle = a shift"""
    t = h + d
    if len(h) < 2 or np.ptp(h, axis=0).max() < 1e-6:
        return np.eye(2), d.mean(0)
    a, b = h - h.mean(0), t - t.mean(0)
    n = (a ** 2).sum()
    c, s = (a * b).sum() / n, (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum() / n
    A = np.array([[c, -s], [s, c]])
    return A, t.mean(0) - A @ h.mean(0)


def _draw(canvas, p, q, val):
    """Joined strokes p -> q"""
    H, W = canvas.shape
    n = int(np.ceil(np.abs(q - p).max())) + 1 if len(p) else 0
    n = min(max(n, 1), 64)
    for t in np.linspace(0, 1, n + 1):
        xy = p + t * (q - p)
        x, y = np.round(xy[:, 0]).astype(int), np.round(xy[:, 1]).astype(int)
        ok = (x >= 0) & (y >= 0) & (x < W) & (y < H)
        np.maximum.at(canvas, (y[ok], x[ok]), val[ok])


def warp(edges, mask, h, d, mode, threshold=0.2):
    """edges [H,W] 0..1, mask bool [H,W] -> warped map"""
    H, W = edges.shape
    ys, xs = np.nonzero((edges > threshold) & mask)
    out = np.where(mask, 0.0, edges)
    if not len(ys):
        return out
    p = np.stack([xs, ys], 1).astype(float)
    if mode == "line":
        q = bend_line(p, h, d, warp.line if getattr(warp, "key", None) == mask.tobytes() else _keep_line(mask))
    elif mode == "region":
        A, b = similarity(h, d)
        q = p @ A.T + b
    else:
        q = move_points(p, h, d, mask)
    idx = -np.ones((H, W), int)
    idx[ys, xs] = np.arange(len(ys))
    val = edges[ys, xs]
    _draw(out, q, q, val)
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        y2, x2 = ys + dy, xs + dx
        ok = (y2 < H) & (x2 >= 0) & (x2 < W)
        j = np.full(len(ys), -1)
        j[ok] = idx[y2[ok], x2[ok]]
        if dy and dx:                                    # a diagonal step only where no straight one joins the two
            side = np.zeros(len(ys), bool)
            side[ok] = (idx[ys[ok], x2[ok]] >= 0) | (idx[y2[ok], xs[ok]] >= 0)
            j[side] = -1
        i = np.nonzero(j >= 0)[0]
        _draw(out, q[i], q[j[i]], np.minimum(val[i], val[j[i]]))
    return out


def _keep_line(mask):
    warp.line, warp.key = centreline(mask), mask.tobytes()       # the same mask serves every frame
    return warp.line


def drag_edges(image, drags, mode="points", mask=None, frames=1, timing="even speed"):
    """[frames, H, W, 3] and the mask of where the edges were moved to"""
    x = image[:1, ..., :3].float().mean(-1)[0].cpu().numpy()
    H, W = x.shape
    if mask is None:
        if mode == "line":
            raise ValueError("Drag Edges: line mode needs a mask that covers the line.")
        m = np.ones((H, W), bool)
    else:
        m = F.interpolate(mask.reshape(-1, 1, *mask.shape[-2:])[:1].float(), size=(H, W), mode="bilinear")[0, 0].cpu().numpy() > 0.5
        if not m.any():
            raise ValueError("Drag Edges: the mask is empty.")
    out = []
    for rho in ([1.0] if frames <= 1 else np.linspace(0, 1, frames)):
        h, d = handles(drags, W, H, float(rho), timing != "even speed")
        out.append(x if np.abs(d).max() < 1e-9 else warp(x, m, h, d, mode))
    v = torch.from_numpy(np.stack(out).astype(np.float32))
    changed = F.max_pool2d(((v - torch.from_numpy(x)[None]).abs() > 0.1).float()[:, None], 9, 1, 4)[:, 0]
    return v[..., None].expand(-1, -1, -1, 3).contiguous(), changed
