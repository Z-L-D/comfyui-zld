# DragAV: drag-controlled joint audio-video generation on MiniMax H3 (arXiv 2612.34078, github.com/guangzhaoli/DragAV,
# code Apache-2.0; the adapter weights have their own terms, see the model page guangzhaoli/DragAV).
#
# The official code runs on a diffusers style H3 (VideoX-Fun). This is a port to ComfyUI's native H3, so quantised
# checkpoints, offloading, samplers and the other H3 patches keep working. What the adapter adds, and where it goes:
#
#   LoRA (rank 128)      on q / k / v / out / both feed-forward layers of the 50 blocks and the token refiner. Added as
#                        normal ComfyUI weight patches. ComfyUI keeps q, k, v in one matrix (three offsets) and stores the
#                        gated feed-forward as [gate; value] where diffusers has [value; gate] (the halves are swapped).
#   memory rows          the tracks are drawn as coloured dots on black, encoded with the video VAE, projected to tokens
#                        and averaged twice: per motion group and latent frame (k-means over start position and path, 16
#                        groups) and over 2 x 2 cells of every frame. These rows sit next to the first frame as clean
#                        (t = 0.999) conditions with their own AdaLN offset.
#   warp                 before blocks 0, 10, 20, 30, 40 every video row a track passes over is pulled toward the
#                        first-frame row the track came from: h += (gate + scale) * cover * (carried - h).
#   kinematics rows      16 motion statistics (speed, acceleration, reversals, screen position, ...) at the 40 Hz audio
#                        rate, encoded by a small conv net. Only audio rows read them, through a second attention whose
#                        change is gated per head; they read only themselves, so here they run as a separate short stream.
#   audio guidance       optional second pass without the controls, a += w (a - a_null), audio only.
#
# Trained at 704 x 384, 124 frames, 24 fps with a first frame. Other sizes run but are outside the training range.
#
# Track sources: ComfyUI's own TRACKS type (Generate Tracks, coordinates from spline editors), a drawing widget, the
# project's .npz files, or a Box World plan (this pack's addition: rays through the first frame are attached to boxes,
# ground or far background and re-projected along the camera and actor paths, so one plan gives 3D-consistent tracks).

import copy
import json
import math

import numpy as np
import torch
import torch.nn.functional as F

LOG = "[ZLD][DragAV]"
FPS = 24
AUDIO_RATE = 40
AUDIO_FEATURES = 16
TOKEN_PX = 32
COLOR_IDS = 16384


# ----------------------------------------------------------------------------------------------- tracks

def make_tracks(xy, vis, size=None):
    """ComfyUI's TRACKS dict. size (width, height) is the picture the pixels refer to; Apply DragAV rescales by it."""
    out = {"track_path": torch.as_tensor(xy, dtype=torch.float32), "track_visibility": torch.as_tensor(vis, dtype=torch.bool)}
    if size is not None:
        out["picture_size"] = (int(size[0]), int(size[1]))
    return out


def read_tracks(tracks):
    """Native TRACKS dict -> xy [T, K, 2] (pixels), visible [T, K]."""
    xy = torch.as_tensor(tracks["track_path"], dtype=torch.float32).cpu()
    vis = tracks.get("track_visibility")
    if xy.ndim == 4:
        xy = xy[0]
    if vis is None:
        vis = torch.ones(xy.shape[:2], dtype=torch.bool)
    vis = torch.as_tensor(vis).cpu()
    if vis.ndim == 3:
        vis = vis[0] if vis.shape[0] == 1 else vis[..., 0]
    return xy, vis.bool() & torch.isfinite(xy).all(-1)


def fit_length(xy, vis, frames):
    """Resample tracks in time to `frames` (linear; a frame counts as visible when both neighbours are)."""
    T = xy.shape[0]
    if T == frames:
        return xy, vis
    pos = torch.linspace(0, T - 1, frames, dtype=torch.float64)
    lo = pos.floor().long().clamp(max=T - 1)
    hi = (lo + 1).clamp(max=T - 1)
    w = (pos - lo.double()).float()[:, None, None]
    return torch.lerp(torch.nan_to_num(xy[lo]), torch.nan_to_num(xy[hi]), w), vis[lo] & vis[hi]


def _along(points, u, timed):
    """Position on a polyline at progress u [T] (0..1): by arc length, or by the recorded times of the points."""
    p = np.asarray([q[:2] for q in points], dtype=np.float64)
    if len(p) == 1:
        return np.repeat(p, len(u), 0)
    if timed and all(len(q) > 2 for q in points):
        s = np.asarray([q[2] for q in points], dtype=np.float64)
        s = np.maximum.accumulate(s - s[0])
    else:
        s = np.concatenate([[0.0], np.linalg.norm(np.diff(p, axis=0), axis=1).cumsum()])
    if s[-1] <= 0:
        return np.repeat(p[:1], len(u), 0)
    s = s / s[-1]
    return np.stack([np.interp(u, s, p[:, 0]), np.interp(u, s, p[:, 1])], 1)


def limb_pose(rest, keys, t):
    """Joints [J, 2] of a chain at clip time t. Every bone's angle and length move between the keys (the drawn chain is
    the key at 0), so a bone swings around its joint and keeps its length instead of sliding in a straight line."""
    times = [0.0] + [k[0] for k in keys]
    poses = [rest] + [k[1] for k in keys]
    i = max(j for j, a in enumerate(times) if a <= t)
    if i == len(times) - 1:
        return poses[i]
    w = (t - times[i]) / (times[i + 1] - times[i])
    A, B = poses[i], poses[i + 1]
    da, db = np.diff(A, axis=0), np.diff(B, axis=0)
    a0 = np.arctan2(da[:, 1], da[:, 0])
    turn = (np.arctan2(db[:, 1], db[:, 0]) - a0 + np.pi) % (2 * np.pi) - np.pi
    ang = a0 + w * turn
    ln = (1 - w) * np.linalg.norm(da, axis=1) + w * np.linalg.norm(db, axis=1)
    root = (1 - w) * A[:1] + w * B[:1]
    return np.concatenate([root, root + np.cumsum(np.stack([np.cos(ang), np.sin(ang)], 1) * ln[:, None], 0)])


def _bone_distance(p, J):
    """Points [N, 2] to bones [J - 1]: distance, and the position along each bone in pixels (not clamped)."""
    d = np.diff(J, axis=0)
    ln = np.maximum(np.linalg.norm(d, axis=1), 1e-6)
    e = d / ln[:, None]
    rel = p[:, None] - J[None, :-1]
    along = (rel * e[None]).sum(-1)
    near = np.clip(along, 0, ln[None])[..., None] * e[None]
    return np.linalg.norm(rel - near, axis=-1), along


def _on_limb(p, J, radius):
    """Within radius of the chain, and not behind the first joint (that is the body the limb hangs on)."""
    d, along = _bone_distance(p, J)
    b = d.argmin(1)
    return (d.min(1) <= radius) & ~((b == 0) & (along[:, 0] < 0))


def _skin(p, poses, radius):
    """Carry points [N, 2] with the chain: poses [T, J, 2], poses[0] is where the points were taken. Near a joint the two
    bones share a point, so the bend stays closed."""
    J = poses[0]
    dist, along = _bone_distance(p, J)
    w = np.clip(1.0 - (dist - dist.min(1, keepdims=True)) / (0.5 * radius), 0, 1)
    w = w / w.sum(1, keepdims=True)
    def frame(P):
        d = np.diff(P, axis=1)
        ln = np.maximum(np.linalg.norm(d, axis=-1), 1e-6)
        return d / ln[..., None], ln
    e, ln = frame(poses)
    n = np.stack([-e[..., 1], e[..., 0]], -1)
    side = ((p[:, None] - J[None, :-1]) * n[0][None]).sum(-1)
    stretch = ln / ln[:1]
    q = poses[:, None, :-1] + (along[None] * stretch[:, None])[..., None] * e[:, None] + side[None, ..., None] * n[:, None]
    return (q * w[None, ..., None]).sum(2)


def _read_limbs(data, size):
    limbs = data.get("limbs") or []
    ok = isinstance(limbs, list) and len(limbs) <= 64
    out = []
    for l in limbs if ok else []:
        ok = ok and isinstance(l, dict) and isinstance(l.get("joints"), list) and 2 <= len(l["joints"]) <= 32 and len(l.get("keys") or []) <= 256
        if not ok:
            break
        try:
            J = np.array([q[:2] for q in l["joints"]], dtype=np.float64)
            keys = {round(float(k["t"]), 6): np.array([q[:2] for q in k["joints"]], dtype=np.float64) for k in l.get("keys") or []}
            r = float(l.get("radius", 0.05))
        except (TypeError, ValueError, KeyError, IndexError):
            ok = False
            break
        ok = J.shape == (len(J), 2) and np.isfinite(J).all() and math.isfinite(r) and r > 0 and all(
            math.isfinite(t) and 0 < t <= 1 and k.shape == J.shape and np.isfinite(k).all() for t, k in keys.items())
        out.append((J * size, [(t, keys[t] * size) for t in sorted(keys)], r * size[0]))
        if not ok:
            break
    if not ok:
        raise ValueError(f"{LOG} each limb needs 2 to 32 joints as [x, y] numbers, and poses with the same joints at times above 0, up to 1")
    return out


def _path_keys(d, tt):
    """Keys of a path on the clip's timeline -> turn [T] in degrees and offset [T, 2] in shares of the picture. Each channel
    ("turn", "move") runs in a straight line between its own keys, from 0 in the first frame, and holds after the last one."""
    keys = d.get("keys") or []
    if not isinstance(keys, list) or len(keys) > 1024:
        raise ValueError(f"{LOG} a path's keys must be a list of at most 1024")
    turn, move = {0.0: 0.0}, {0.0: (0.0, 0.0)}
    try:
        for k in keys:
            t = float(k["t"])
            v = [t] + ([float(k["turn"])] if k.get("turn") is not None else []) + ([float(a) for a in k["move"]] if k.get("move") is not None else [])
            if not all(math.isfinite(a) for a in v) or not 0 < t <= 1:
                raise ValueError
            if k.get("turn") is not None:
                turn[t] = float(k["turn"])
            if k.get("move") is not None:
                x, y = k["move"]
                move[t] = (float(x), float(y))
    except (TypeError, ValueError, KeyError, AttributeError):
        raise ValueError(f"{LOG} each key of a path needs a time above 0, up to 1, with turn (degrees) and / or move [x, y]") from None
    a, b = sorted(turn), sorted(move)
    m = np.array([move[t] for t in b])
    return np.interp(tt, a, [turn[t] for t in a]), np.stack([np.interp(tt, b, m[:, 0]), np.interp(tt, b, m[:, 1])], 1)


def paths_to_tracks(text, width, height, frames, points_per_drag=200, hold_background=True, spacing=32, mask=None,
                    timing="even speed", seed=0, free_zone=2.0):
    """Drags as JSON -> TRACKS. {"drags": [{"points": [[x, y(, t)], ...] in 0..1, "radius": 0.08, "start": 0, "end": 1,
    "scale": 1, "keys": [{"t": 1, "turn": 90, "move": [dx, dy]}]}], "limbs": [{"joints": [[x, y], ...], "radius": 0.05, "keys": [{"t": 1, "joints": [...]}]}],
    "hold": [[x, y], ...]}. Each drag moves a disc of points (or the mask pixels nearest to its start)
    along its path; its keys turn it around its centre (degrees) and push it off the path (shares of the picture); a limb is a chain of joints whose bones pivot; the rest of the picture can be held still by a lattice of fixed points. Those fixed points stay out of
    free_zone x the disc's radius around the moving disc: one that sits on an uncovered part of the object pins it down.
    With a mask the object's outline is known, and only the mask itself is kept clear."""
    data = json.loads(text) if (text or "").strip() else {}
    if isinstance(data, list):
        data = {"drags": data}
    drags = [d if isinstance(d, dict) else {"points": d} for d in data.get("drags", [])]
    for d in drags:      # spline editors give [{"x": px, "y": px}, ...]
        d["points"] = [[p["x"] / width, p["y"] / height] if isinstance(p, dict) else p for p in d.get("points", [])]
    drags = [d for d in drags if d["points"]]
    flat = [v for d in drags for q in d["points"] for v in q[:3]] + [v for q in data.get("hold") or [] for v in q[:2]]
    if len(drags) > 256 or len(flat) > 2_000_000 or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in flat):
        raise ValueError(f"{LOG} the drag paths must be lists of [x, y] numbers")
    rng = np.random.default_rng(int(seed))
    size = np.array([width, height], dtype=np.float64)
    tt = np.linspace(0.0, 1.0, frames)
    limbs = _read_limbs(data, size)
    starts = np.array([np.asarray(d["points"][0][:2]) * size for d in drags]).reshape(-1, 2)
    inside = None
    if mask is not None and (drags or limbs):
        m = mask.reshape(-1, *mask.shape[-2:])[:1].float()[None]
        m = F.interpolate(m, size=(height, width), mode="bilinear", align_corners=False)[0, 0].numpy() > 0.5
        ys, xs = np.nonzero(m)
        inside = np.stack([xs, ys], 1).astype(np.float64)
        on_limb = [_on_limb(inside, J, r) for J, _, r in limbs] if len(inside) else []
        free = ~np.any(on_limb, 0) if on_limb else np.ones(len(inside), bool)
        owner = ((inside[:, None] - starts[None]) ** 2).sum(-1).argmin(1) if len(inside) and drags else np.zeros(len(inside), int)
        owner = np.where(free, owner, -1)
    xy, vis, blockers = [], [], []
    for i, d in enumerate(drags):
        r = float(d.get("radius", 0.08)) * width
        off = None
        if inside is not None:
            mine = inside[owner == i]
            if len(mine):
                off = mine[rng.choice(len(mine), min(points_per_drag, len(mine)), replace=False)] - starts[i]
        if off is None:
            a, q = rng.uniform(0, 2 * np.pi, points_per_drag), np.sqrt(rng.uniform(0, 1, points_per_drag)) * r
            off = np.stack([np.cos(a) * q, np.sin(a) * q], 1)
            off[0] = 0
        s0, s1 = float(d.get("start", 0.0)), float(d.get("end", 1.0))
        u = np.clip((tt - s0) / max(s1 - s0, 1e-6), 0.0, 1.0)
        c = _along(d["points"], u, timing != "even speed") * size
        k = 1.0 + (float(d.get("scale", 1.0)) - 1.0) * u
        spin, push = _path_keys(d, tt)
        c = c + push * size
        turn = np.deg2rad(spin + float(d.get("turn", 0.0)) * u)      # "turn": saved before paths had keys
        co, si = np.cos(turn)[:, None], np.sin(turn)[:, None]
        spun = np.stack([off[None, :, 0] * co - off[None, :, 1] * si, off[None, :, 0] * si + off[None, :, 1] * co], -1)
        path = c[:, None] + spun * k[:, None, None]
        first = ((path[0] >= 0) & (path[0] < size)).all(-1)
        if not first.any():
            continue
        path = path[:, first]
        xy.append(path)
        vis.append(np.ones(path.shape[:2], bool))
        reach = np.sqrt((off[first] ** 2).sum(-1).max()) + 1.0
        near = min(reach, 1.5 * float(np.sqrt(np.pi * reach * reach / max(int(first.sum()), 1))) + 2.0)
        blockers.append((path, near * k, lambda p, f, c=c, z=free_zone * reach * k: ((p - c[f]) ** 2).sum(-1) <= z[f] ** 2))
    for i, (J, keys, r) in enumerate(limbs):
        poses = np.stack([limb_pose(J, keys, t) for t in tt])
        if inside is not None and len(inside) and on_limb[i].any():
            mine = inside[on_limb[i]]
            p, area = mine[rng.choice(len(mine), min(points_per_drag, len(mine)), replace=False)], float(len(mine))
        else:
            lo, hi = J.min(0) - r, J.max(0) + r
            p = rng.uniform(lo, hi, (max(20000, 20 * points_per_drag), 2))
            hit = _on_limb(p, J, r)
            p, area = p[hit][:points_per_drag], float(hit.mean() * np.prod(hi - lo))
        p = p[((p >= 0) & (p < size)).all(-1)]
        if not len(p):
            continue
        path = _skin(p, poses, r)
        xy.append(path)
        vis.append(np.ones(path.shape[:2], bool))
        near = min(r, 1.5 * math.sqrt(area / len(p)) + 2.0)
        blockers.append((path, np.full(frames, near), lambda p, f, P=poses, z=free_zone * r: _bone_distance(p, P[f])[0].min(1) <= z))
    still = []
    if hold_background:
        gx = np.arange(spacing / 2, width, spacing)
        gy = np.arange(spacing / 2, height, spacing)
        still.append(np.stack(np.meshgrid(gx, gy), -1).reshape(-1, 2))
    if data.get("hold"):
        still.append(np.asarray([p[:2] for p in data["hold"]], dtype=np.float64) * size)
    if still:
        g = np.concatenate(still)
        cover = np.zeros((frames, len(g)), bool)
        n_lattice = len(still[0]) if hold_background else 0          # points pinned by hand are never cleared by the zone
        if inside is not None and len(inside) and n_lattice:
            grown = F.max_pool2d(torch.from_numpy(m.astype(np.float32))[None, None], 17, 1, 8)[0, 0].numpy() > 0
            cover[0, :n_lattice] = grown[g[:n_lattice, 1].astype(int), g[:n_lattice, 0].astype(int)]
        for path, near, zone in blockers:      # a moving object hides the fixed points it passes over
            for f in range(frames):
                if free_zone > 1 and inside is None and n_lattice:
                    cover[f, :n_lattice] |= zone(g[:n_lattice], f)
                box = ((g >= path[f].min(0) - near[f]) & (g <= path[f].max(0) + near[f])).all(-1)
                if box.any():
                    dd = ((g[box][:, None] - path[f][None]) ** 2).sum(-1).min(1)
                    cover[f, np.nonzero(box)[0][dd <= near[f] ** 2]] = True
        keep = ~cover[0]
        xy.append(np.repeat(g[None][:, keep], frames, 0))
        vis.append(~cover[:, keep])
    if not xy:
        raise ValueError(f"{LOG} no tracks: draw at least one path (or hold the background)")
    return make_tracks(np.concatenate(xy, 1), np.concatenate(vis, 1), (width, height))


def load_npz(path, width, height, frames=0, source=(0, 0)):
    """The project's track files: tracks_xy [T, K, 2] pixels and valid [T, K]. Never unpickles."""
    with np.load(path, allow_pickle=False) as d:
        if "tracks_xy" in d:
            xy, valid = d["tracks_xy"], d["valid"]
            sw, sh = source if source[0] > 0 else (704, 384)
        elif "object_xy" in d:                       # benchmark layout, 0..1
            xy = np.concatenate([d["object_xy"], d["lattice_xy"]], 1) * (np.array([1344, 768], np.float32) - 1)
            valid = np.concatenate([d["object_ok"], d["lattice_ok"]], 1)
            sw, sh = 1344, 768
        else:
            raise ValueError(f"{LOG} the .npz needs tracks_xy and valid")
    scale = np.array([width / sw, height / sh], np.float32)
    xy = (np.asarray(xy, np.float32) + 0.5) * scale - 0.5
    xy, vis = torch.from_numpy(np.ascontiguousarray(xy)), torch.from_numpy(np.ascontiguousarray(valid).astype(bool))
    vis &= torch.isfinite(xy).all(-1)
    if frames:
        xy, vis = fit_length(xy, vis, frames)
    return make_tracks(xy, vis, (width, height))


def _ray_boxes(o, d, states):
    """Nearest hit of rays o + s d with oriented boxes: distances [N] (inf = miss) and box index [N]."""
    from .jit_world import box_rotation
    best = np.full(len(d), np.inf)
    who = np.full(len(d), -1)
    for j, s in enumerate(states):
        R = box_rotation(s)
        lo = (o - np.asarray(s["center"], dtype=np.float64)) @ R
        ld = d @ R
        h = np.abs(np.asarray(s["size"], dtype=np.float64)) / 2
        ld = np.where(np.abs(ld) < 1e-12, 1e-12, ld)
        a, b = (-h - lo) / ld, (h - lo) / ld
        t0 = np.minimum(a, b).max(-1)
        t1 = np.maximum(a, b).min(-1)
        hit = (t1 >= t0) & (t0 > 1e-4) & (t0 < best)
        best[hit], who[hit] = t0[hit], j
    return best, who


def plan_to_tracks(plan, width, height, frames, spacing=16, far=100.0):
    """Box World plan -> TRACKS. A lattice of rays through frame 0 lands on boxes, the ground (z = 0) or a far shell;
    each point then follows its box and the camera, and is hidden where another box is in front of it."""
    from .jit_world import box_rotation, box_state, camera_basis, intrinsics, parse_plan, plan_camera, _bare_backdrop
    plan = parse_plan(plan)
    boxes = [b for b in plan["boxes"] if not b.get("hidden") and not _bare_backdrop(b)]
    n = max(int(plan["frames"]), 1)
    at = np.linspace(0, n - 1, frames)
    gx, gy = np.arange(spacing / 2, width, spacing), np.arange(spacing / 2, height, spacing)
    px = np.stack(np.meshgrid(gx, gy), -1).reshape(-1, 2)

    def view(f):
        cam = plan_camera(plan, f)
        right, up, fwd = camera_basis(cam["yaw"], cam["pitch"])
        return np.asarray(cam["position"], dtype=np.float64), np.stack([right, up, fwd]), intrinsics(width, height, cam["fov"])

    def size_of(st):
        return np.maximum(np.abs(np.asarray(st["size"], dtype=np.float64)), 1e-6)

    o, R, K = view(0)
    d = np.stack([(px[:, 0] - K["cx"]) / K["fx"], -(px[:, 1] - K["cy"]) / K["fy"], np.ones(len(px))], 1) @ R
    states = [box_state(b, 0) for b in boxes]
    dist, who = _ray_boxes(o, d, states)
    ground = np.where(d[:, 2] < -1e-6, -o[2] / np.minimum(d[:, 2], -1e-6), np.inf)
    ground = np.where((ground > 0) & (ground < far), ground, far)
    on_box = dist < ground
    world = o + d * np.where(on_box, dist, ground)[:, None]
    who = np.where(on_box, who, -1)
    local = np.zeros_like(world)
    for j, st in enumerate(states):
        sel = who == j
        local[sel] = ((world[sel] - np.asarray(st["center"])) @ box_rotation(st)) / size_of(st)
    xy = np.zeros((frames, len(px), 2), np.float32)
    vis = np.zeros((frames, len(px)), bool)
    for i, f in enumerate(at):
        o, R, K = view(float(f))
        states = [box_state(b, float(f)) for b in boxes]
        w = world.copy()
        for j, st in enumerate(states):
            sel = who == j
            w[sel] = (local[sel] * size_of(st)) @ box_rotation(st).T + np.asarray(st["center"])
        c = (w - o) @ R.T
        ok = c[:, 2] > 0.08
        z = np.where(ok, c[:, 2], 1.0)
        xy[i, :, 0] = K["fx"] * c[:, 0] / z + K["cx"]
        xy[i, :, 1] = K["cy"] - K["fy"] * c[:, 1] / z
        ok &= (xy[i] >= 0).all(-1) & (xy[i, :, 0] < width) & (xy[i, :, 1] < height)
        hit, _ = _ray_boxes(o, w - o, states)
        vis[i] = ok & (hit > 0.99)
    keep = vis[0]
    return make_tracks(xy[:, keep], vis[:, keep], (width, height))


# ----------------------------------------------------------------------------------------------- controls (official maths)

def identity_colors(ids):
    code = torch.as_tensor(ids, dtype=torch.int64) + 1
    code = ((code ^ (code >> 13)) * 0x5BD1E995) & 0xFFFFFF
    code = ((code ^ (code >> 11)) * 0x27D4EB2D) & 0xFFFFFF
    code = code ^ (code >> 15)
    return torch.stack(((code >> 16) & 255, (code >> 8) & 255, code & 255), 1).float() / 255


def render_dots(xy, vis, colors, width, height, radius=3):
    """Weighted-average bilinear splat of a disc per point: [T, H, W, 3] in 0..1, black background."""
    T = xy.shape[0]
    disk = torch.tensor([(x, y) for y in range(-radius, radius + 1) for x in range(-radius, radius + 1)
                         if x * x + y * y <= radius * radius])
    corner = torch.tensor([(0, 0), (1, 0), (0, 1), (1, 1)])
    out = torch.zeros(T, height, width, 3)
    for f in range(T):
        p = xy[f]
        ok = vis[f] & (p[:, 0] >= -0.5) & (p[:, 0] < width - 0.5) & (p[:, 1] >= -0.5) & (p[:, 1] < height - 0.5)
        p, c = p[ok], colors[ok]
        lo = p.floor().long()
        fx, fy = (p - lo).unbind(-1)
        w = torch.stack(((1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy), -1)      # [k, 4]
        pos = lo[:, None, None] + disk[None, :, None] + corner[None, None]                      # [k, disc, 4, 2]
        w = w[:, None].expand(-1, len(disk), -1)
        keep = (pos[..., 0] >= 0) & (pos[..., 0] < width) & (pos[..., 1] >= 0) & (pos[..., 1] < height) & (w > 0)
        idx = (pos[..., 1] * width + pos[..., 0])[keep]
        cs = torch.zeros(height * width, 3).index_add_(0, idx, (c[:, None, None] * w[..., None])[keep])
        ws = torch.zeros(height * width).index_add_(0, idx, w[keep])
        out[f] = (cs / ws.clamp_min(1)[:, None]).reshape(height, width, 3)
    return out


def audio_motion_features(xy, vis, width, height, audio_frames, fps=FPS, rate=AUDIO_RATE):
    """[audio_frames, 16]: the left-channel row of the official trajectory statistics (the only one the adapter reads)."""
    def logs(v):
        return torch.log1p(10 * v)
    xy = xy / float(width)
    T = xy.shape[0]
    d = torch.zeros_like(xy)
    d[1:] = xy[1:] - xy[:-1]
    both = torch.zeros_like(vis)
    both[1:] = vis[1:] & vis[:-1]
    d = torch.where(both[..., None], d, torch.zeros_like(d))
    speed = d.norm(dim=-1) * fps
    acc = torch.zeros_like(speed)
    acc[2:] = (d[2:] - d[1:-1]).norm(dim=-1) * fps
    acc = torch.where(both & torch.roll(both, 1, 0), acc, torch.zeros_like(acc))
    decel = torch.zeros_like(speed)
    decel[1:] = (speed[:-1] - speed[1:]).clamp_min(0)
    moving = (speed > 0.05) & both
    cos = torch.zeros_like(speed)
    cos[1:] = F.cosine_similarity(d[1:], d[:-1], dim=-1, eps=1e-8)
    reversal = moving & torch.roll(moving, 1, 0) & (cos < 0)
    count = both.float().sum(1).clamp_min(1)
    masked = torch.where(both, speed, torch.zeros_like(speed))
    nan = torch.full_like(speed, float("nan"))
    p90 = torch.nanquantile(torch.where(both, speed, nan), 0.9, dim=1)
    p90a = torch.nanquantile(torch.where(both, acc, nan), 0.9, dim=1)
    w = masked + 1e-6
    cx = ((xy[..., 0] - 0.5) * 2 * w).sum(1) / w.sum(1)
    cy = ((xy[..., 1] * width / height - 0.5) * 2 * w).sum(1) / w.sum(1)
    prev = torch.roll(vis, 1, 0)
    prev[0] = vis[0]
    z = torch.zeros_like(speed)
    pf = torch.stack([
        logs(masked.sum(1) / count), logs(torch.nan_to_num(p90)), moving.float().sum(1) / count,
        logs(torch.where(both, acc, z).sum(1) / count), logs(torch.nan_to_num(p90a)),
        logs(torch.where(both, decel, z).sum(1) / count),
        reversal.float().sum(1) / moving.float().sum(1).clamp_min(1), cx.clamp(-1, 1), cy.clamp(-1, 1),
        vis.float().mean(1), (vis & ~prev).float().mean(1) * 10, (~vis & prev).float().mean(1) * 10], 1)
    onset = torch.zeros(T, 1)
    onset[1:, 0] = pf[1:, 0] - pf[:-1, 0]
    pf = torch.cat([pf, onset], 1)
    pos = ((torch.arange(audio_frames, dtype=torch.float64) + 0.5) / rate * fps).clamp(0, T - 1)
    lo = pos.floor().long().clamp(max=T - 1)
    hi = (lo + 1).clamp(max=T - 1)
    fr = (pos - lo.double()).float()[:, None]
    s = pf[lo] * (1 - fr) + pf[hi] * fr
    return torch.cat([s, -s[:, 7:8], -torch.ones(audio_frames, 1), torch.ones(audio_frames, 1)], 1)


def frame_to_latent(n):
    if n < 5 or (n - 5) % 17:
        raise ValueError(f"{LOG} H3 clips have 17 n + 5 frames, got {n}")
    f = torch.arange(n)
    r = f % 17
    return (f // 17) * 5 + torch.where(r == 0, 0, (r - 1) // 4 + 1)


def latent_path(xy, vis, lt):
    m = frame_to_latent(xy.shape[0])
    span = (m[None] == torch.arange(lt)[:, None]).float()
    xy = torch.nan_to_num(xy)
    count = span @ vis.float()
    seen = torch.einsum("tf,fk,fkc->tkc", span, vis.float(), xy) / count.clamp_min(1)[..., None]
    every = torch.einsum("tf,fkc->tkc", span, xy) / span.sum(1)[:, None, None]
    return torch.where((count > 0)[..., None], seen, every), count


def motion_groups(path, groups, diagonal, iterations=10, motion_weight=2.0):
    T, K = path.shape[:2]
    n = min(groups, K)
    feat = torch.cat([motion_weight * ((path - path[:1]).permute(1, 0, 2).flatten(1) / diagonal) / T ** 0.5,
                      path[0] / diagonal], -1)
    pick, dist, j = [], torch.full((K,), float("inf")), 0
    for _ in range(n):
        pick.append(j)
        dist = torch.minimum(dist, (feat - feat[j]).square().sum(-1))
        j = int(dist.argmax())
    cen = feat[pick].clone()
    for _ in range(iterations):
        one = F.one_hot(torch.cdist(feat, cen).argmin(1), n).float()
        size = one.sum(0)
        cen = torch.where((size > 0)[:, None], one.T @ feat / size.clamp_min(1)[:, None], cen)
    return torch.cdist(feat, cen).argmin(1)


def _bilinear(p, gw, gh):
    u = p / TOKEN_PX - 0.5
    lo = u.floor()
    fr = u - lo
    lo = lo.long()
    c, w = [], []
    for dy in (0, 1):
        for dx in (0, 1):
            c.append((lo[:, 1] + dy).clamp(0, gh - 1) * gw + (lo[:, 0] + dx).clamp(0, gw - 1))
            w.append((fr[:, 0] if dx else 1 - fr[:, 0]) * (fr[:, 1] if dy else 1 - fr[:, 1]))
    return torch.stack(c, 1), torch.stack(w, 1)


def memory_layout(xy, vis, lt, gh, gw, groups):
    """Rows of the motion memory (one per motion group and latent frame it is visible in) and the track carry."""
    path, seen = latent_path(xy, vis, lt)
    canvas = path.new_tensor([gw * TOKEN_PX, gh * TOKEN_PX])
    label = motion_groups(path, groups, float(canvas.norm()))
    use = (seen > 0) & ((path >= 0) & (path < canvas)).all(-1)
    if not bool(use.any()):
        return None
    cell = (path / TOKEN_PX).floor().long()
    cell[..., 0].clamp_(0, gw - 1)
    cell[..., 1].clamp_(0, gh - 1)
    t, k = use.nonzero(as_tuple=True)
    present, slot = torch.unique(label[k] * lt + t, return_inverse=True)
    n = torch.zeros(len(present)).index_add_(0, slot, torch.ones(len(t)))
    cen = torch.zeros(len(present), 2).index_add_(0, slot, path[t, k]) / n[:, None]
    avg = torch.zeros(len(present), lt * gh * gw)
    avg.index_put_((slot, t * gw * gh + cell[t, k, 1] * gw + cell[t, k, 0]), torch.ones(len(t)), accumulate=True)
    avg /= avg.sum(1, keepdim=True).clamp_min(1)
    both = use & use[:1]
    t, k = both.nonzero(as_tuple=True)
    tc, tw = _bilinear(path[t, k], gw, gh)
    sc, sw = _bilinear(path[0, k], gw, gh)
    cells = gw * gh
    idx = ((tc + (t * cells)[:, None])[:, :, None] * cells + sc[:, None]).flatten()
    carry = torch.zeros(lt * cells * cells).index_add_(0, idx, (tw[:, :, None] * sw[:, None]).flatten()).view(lt * cells, cells)
    cover = carry.sum(1)
    return {"average": avg, "frame": present % lt, "xy": cen, "group": present // lt,
            "carry": carry / cover.clamp_min(1e-6)[:, None], "cover": cover.clamp(max=1.0)}


def pool_ids(lt, gh, gw, size):
    ph, pw = -(-gh // size), -(-gw // size)
    cell = ((torch.arange(gh) // size)[:, None] * pw + (torch.arange(gw) // size)[None]).flatten()
    return (torch.arange(lt)[:, None] * (ph * pw) + cell[None]).flatten(), lt * ph * pw


def pool_mean(v, ids, n):
    tot = v.new_zeros(n, v.shape[-1]).index_add_(0, ids, v)
    return tot / v.new_zeros(n).index_add_(0, ids, v.new_ones(len(ids)))[:, None]


# ----------------------------------------------------------------------------------------------- adapter

def split_adapter(sd):
    """(lora {module: {A, B}}, extras {name: tensor}) from the official DragAV.safetensors."""
    lora, extra = {}, {}
    for k, v in sd.items():
        k = k[len("backbone."):] if k.startswith("backbone.") else k
        if k.endswith((".lora_A", ".lora_B")):
            lora.setdefault(k[:-7], {})[k[-1]] = v
        else:
            extra[k] = v
    if "control_token_projection.weight" not in extra or "kin_encoder.out.weight" not in extra:
        raise ValueError(f"{LOG} this is not a DragAV adapter (expected DragAV.safetensors from guangzhaoli/DragAV)")
    return lora, extra


def lora_patches(lora, state_dict, alpha=None):
    """ComfyUI weight patches for the native H3 layout. alpha None: alpha = rank (as released)."""
    import comfy.weight_adapter as wa
    names = {"attn.to_out.0": "attn.out_proj", "ff.net.2": "mlp.fc2"}
    out = {}

    def add(key, a, b, offset=None):
        if key not in state_dict:
            raise ValueError(f"{LOG} the model has no {key}; the adapter needs MiniMax H3 (FL2VA)")
        ad = wa.LoRAAdapter(set(), (b, a, float(alpha or a.shape[0]), None, None, None))
        out[key if offset is None else (key, offset)] = ad

    for mod, g in lora.items():
        a, b = g["A"], g["B"]
        base, tail = mod, None
        for pre, new in (("transformer_blocks.", "blocks."), ("token_refiner.refiner_blocks.", "token_refiner.blocks.")):
            if mod.startswith(pre):
                i, tail = mod[len(pre):].split(".", 1)
                base = f"diffusion_model.{new}{i}."
        if tail in ("attn.to_q", "attn.to_k", "attn.to_v"):
            n = b.shape[0]
            add(base + "attn.qkv_proj.weight", a, b, (0, "qkv".index(tail[-1]) * n, n))
        elif tail == "ff.net.0.proj":       # diffusers [value; gate] -> native [gate; value]
            n = b.shape[0] // 2
            add(base + "mlp.fc1.weight", a, b[n:], (0, 0, n))
            add(base + "mlp.fc1.weight", a, b[:n], (0, n, n))
        elif tail in names:
            add(base + names[tail] + ".weight", a, b)
        else:
            raise ValueError(f"{LOG} unknown adapter module {mod}")
    return out


class DragState:
    """Everything the forward pass needs; tensors live on the CPU until the first call."""

    def __init__(self, extra, tracks_xy, vis, motion_rows, grid, groups=16, pool=2):
        self.extra = extra
        self.xy, self.vis = tracks_xy, vis
        self.rows = motion_rows                       # [N, 96] patchified control latent
        self.grid = grid                              # lt, gh, gw
        self.groups, self.pool = groups, pool
        self.layers = sorted(int(k.split(".")[-1]) for k in extra if k.startswith("resmem.warp_gate."))
        self.on = True
        self.dev = None
        self.kin = {}
        self.active = None                            # (time rows, clean time row) of the running forward

    def _get(self, name, device):
        return self.extra[name].to(device, torch.float32)

    def to(self, device):
        if self.dev == device:
            return
        self.dev = device
        lt, gh, gw = self.grid
        controls = F.linear(self.rows.to(device), self._get("control_token_projection.weight", device),
                            self._get("control_token_projection.bias", device)) + self._get("control_type_embedding", device)
        mem = memory_layout(self.xy, self.vis, lt, gh, gw, self.groups)
        if mem is None:
            raise ValueError(f"{LOG} no track is visible inside the picture")
        ids, n = pool_ids(lt, gh, gw, self.pool)
        rows = mem["average"].to(device) @ controls + self._get("resmem.group_embedding", device)[mem["group"].to(device)]
        self.memory = torch.cat([rows, pool_mean(controls, ids.to(device), n)]) if self.pool > 1 else rows
        self.mem = mem
        self.pool_ids = (ids, n)
        self.carry, self.cover = mem["carry"].to(device), mem["cover"].to(device)
        self.gate = {i: self._get(f"resmem.warp_gate.{i}", device) + self._get(f"resmem.warp_scale.{i}", device)
                     for i in self.layers}
        self.delta = {}
        self.kin = {}

    def deltas(self, i, device):
        if i not in self.delta:
            p = f"transformer_blocks.{i}."
            self.delta[i] = (self._get(p + "adaln_proj.delta", device), self._get(p + "adaln_proj.kin_delta", device),
                             torch.tanh(self._get(p + "attn.kin_gate", device)))
        return self.delta[i]

    def kin_rows(self, audio_frames, device):
        if audio_frames not in self.kin:
            lt, gh, gw = self.grid
            h = audio_motion_features(self.xy, self.vis, gw * TOKEN_PX, gh * TOKEN_PX, audio_frames).to(device).T[None]
            for j in (0, 2):
                h = F.silu(F.conv1d(h, self._get(f"kin_encoder.net.{j}.weight", device),
                                    self._get(f"kin_encoder.net.{j}.bias", device), padding=4))
            self.kin[audio_frames] = (F.linear(h[0].T, self._get("kin_encoder.out.weight", device),
                                               self._get("kin_encoder.out.bias", device))
                                      + self._get("kin_encoder.type_embedding", device))
        return self.kin[audio_frames]


def memory_positions(mem, origin, gh, gw):
    from comfy.ldm.minimax.model import _video_t_grid
    times = _video_t_grid(int(mem["frame"].max()) + 1, origin)
    h, w = gh * 2, gw * 2
    root = math.sqrt(h * w)
    out = [times[mem["frame"]]]
    for axis, size in ((1, h), (0, w)):
        ratio = size / root
        out.append(((1 - ratio) / 2 + ratio * ((mem["xy"][:, axis].double() - 15.5) / TOKEN_PX) / (size // 2)) * 32.0)
    return torch.stack(out, -1)


def _qkv(attn, x, rope):
    """The projections of native H3 attention (same kernel as Attention.forward): [1, heads, S, head_dim] each."""
    import comfy.model_management as mm
    import comfy.quant_ops
    s = x.shape[0]
    q, k, v = attn.qkv_proj(x).split(attn.heads * attn.head_dim, dim=-1)
    q, k = q.view(1, s, attn.heads, attn.head_dim), k.view(1, s, attn.heads, attn.head_dim)
    comfy.quant_ops.ck.rms_rope_split_half_(q, k, rope, mm.cast_to(attn.q_norm.weight, device=x.device),
                                            mm.cast_to(attn.k_norm.weight, device=x.device),
                                            epsilon=attn.q_norm.eps, rot_dim=rope.shape[-3] * 2)
    return q.transpose(1, 2), k.transpose(1, 2), v.view(1, s, attn.heads, attn.head_dim).transpose(1, 2)


def _attend(attn, q, k, v, to):
    from comfy.ldm.modules.attention import optimized_attention
    return optimized_attention(q, k, v, attn.heads, preferred_attention=attn.comfy_attention, mask=None, skip_reshape=True,
                               transformer_options=to)[0]


def make_run_blocks(dm, inner, st):
    from comfy.ldm.minimax.model import rope_rotation_table

    def run_blocks(h, t_emb, mod_segments, layout, transformer_options):
        if not st.on:
            return inner(h, t_emb, mod_segments, layout, transformer_options)
        dev, dt = h.device, h.dtype
        lt, gh, gw = st.grid
        va, vb, kind = layout.segments[-1]
        if kind != "video" or vb - va != lt * gh * gw:
            raise ValueError(f"{LOG} the tracks were prepared for another latent size; use the same latent in Apply DragAV and the sampler")
        first = next(((a, b) for a, b, k in layout.segments if k == "cond" and b - a >= gh * gw), None)
        if first is None:
            raise ValueError(f"{LOG} DragAV needs a first frame: use MiniMax H3 Image to Video with first_frame connected")
        first = (first[0], first[0] + gh * gw)
        st.to(dev)
        aa, ab, _ = next(s for s in layout.segments if s[2] == "audio")
        n_mem = st.memory.shape[0]
        t_row = next(int(r) for a, b, r in mod_segments if a <= first[0] < b) // 3
        M = t_emb.shape[0]

        # rows [.. first frame | memory | audio | video]; the layout other patches see carries the extra segment
        h = torch.cat([h[:aa], st.memory.to(dt), h[aa:]])
        ext = copy.copy(layout)
        ext.segments = ([s for s in layout.segments if s[1] <= aa] + [(aa, aa + n_mem, "drag")]
                        + [(a + n_mem, b + n_mem, k) for a, b, k in layout.segments if a >= aa])
        pos = layout.position_ids
        mpos = memory_positions(st.mem, float(pos[va, 0]), gh, gw)
        if st.pool > 1:
            mpos = torch.cat([mpos, pool_mean(pos[va:vb], *st.pool_ids)])
        ext.position_ids = torch.cat([pos[:aa], mpos.to(pos), pos[aa:]])
        ext.seq_len = layout.seq_len + n_mem
        ext.img_pos = torch.where(layout.img_pos >= aa, layout.img_pos + n_mem, layout.img_pos)
        ext.audio_pos = torch.where(layout.audio_pos >= aa, layout.audio_pos + n_mem, layout.audio_pos)
        mods = ([s for s in mod_segments if s[1] <= aa] + [(aa, aa + n_mem, M * 3)]
                + [(a + n_mem, b + n_mem, r) for a, b, r in mod_segments if a >= aa])
        aud = (aa + n_mem, ab + n_mem)
        vid = (va + n_mem, vb + n_mem)

        # kinematics stream: one row per audio latent frame, halfway between the stereo channels
        at = (ab - aa) // 2
        kpos = pos[aa:aa + at].clone()
        kpos[:, 2] = (pos[aa:aa + at, 2] + pos[aa + at:ab, 2]) / 2
        krope = rope_rotation_table(dm.rope_freqs(kpos, dev), dt)
        stream = {"h": st.kin_rows(at, dev).to(dt).clone()}

        def route(i, prev):
            block = dm.blocks[i]

            def fn(args, extra):
                x = args["img"]
                if i in st.gate:
                    tgt = x[vid[0]:vid[1]].float()
                    delta = st.cover[:, None] * (st.carry @ x[first[0]:first[1]].float() - tgt)
                    x = x.clone()
                    x[vid[0]:vid[1]] = (tgt + st.gate[i] * delta).to(dt)
                kin = {}

                def kin_attention(y, rope_freqs=None, transformer_options={}):
                    q, k, v = _qkv(block.attn, y, rope_freqs)
                    kin["k"], kin["v"] = k, v
                    return block.attn.out_proj(_attend(block.attn, q, k, v, {}))

                stream["h"] = block(stream["h"], args["t_emb"], [(0, at, M * 3 + 1)], krope, transformer_options={},
                                    attention=kin_attention)

                def attention(y, rope_freqs=None, transformer_options={}):
                    attn = block.attn
                    q, k, v = _qkv(attn, y, rope_freqs)
                    qa = q[:, :, aud[0]:aud[1]].clone()
                    kk, vv = torch.cat([k, kin["k"]], 2), torch.cat([v, kin["v"]], 2)
                    out = _attend(attn, q, k, v, transformer_options).clone()
                    a = out[aud[0]:aud[1]]
                    gate = st.deltas(i, dev)[2].to(out.dtype).repeat_interleave(attn.head_dim)
                    out[aud[0]:aud[1]] = a + gate * (_attend(attn, qa, kk, vv, {}) - a)
                    return attn.out_proj(out)

                args = dict(args, img=x, attention=attention)
                return prev(args, extra) if prev is not None else extra["original_block"](args)
            return fn

        to = transformer_options
        old_layout, old_replace = to.get("minimax_h3_layout"), to.get("patches_replace", {})
        dit = dict(old_replace.get("dit", {}))
        for i in range(len(dm.blocks)):
            dit[("double_block", i)] = route(i, dit.get(("double_block", i)))
        to["patches_replace"] = dict(old_replace, dit=dit)
        to["minimax_h3_layout"] = ext
        st.active = (M, t_row)
        try:
            h = inner(h, t_emb, mods, ext, to)
        finally:
            st.active = None
            to["patches_replace"] = old_replace
            if old_layout is not None:
                to["minimax_h3_layout"] = old_layout
        return torch.cat([h[:aa], h[aa + n_mem:]])

    return run_blocks


def make_adaln(prev, st, i):
    """Two more modulation rows after the native table: memory = visual row + delta, kinematics = audio row + delta."""
    def forward(t_emb):
        out = prev(t_emb)
        if st.active is None:
            return out
        _, r = st.active
        mem, kin, _ = st.deltas(i, t_emb.device)
        return tuple(torch.cat([t, (t[r * 3:r * 3 + 1] + mem[j]).to(t.dtype), (t[r * 3 + 2:r * 3 + 3] + kin[j]).to(t.dtype)])
                     for j, t in enumerate(out))
    return forward


def prepare(vae, tracks, latent, radius=3, max_points=1500, seed=0):
    """Resample, subsample, colour, draw and encode the tracks for this latent.
    Returns xy, vis, patchified control latent [N, 96], grid, dot video."""
    from comfy.ldm.minimax.model import patchify_video
    lat = latent["samples"]
    if not getattr(lat, "is_nested", False) or lat.tensors[0].shape[1] != 24:
        raise ValueError(f"{LOG} connect a MiniMax H3 AV latent")
    lt, lh, lw = lat.tensors[0].shape[2:]
    if lh % 2 or lw % 2:
        raise ValueError(f"{LOG} width and height must be multiples of 32")
    frames = 5 + 17 * ((lt - 2) // 5)
    W, H = lw * 16, lh * 16
    xy, vis = fit_length(*read_tracks(tracks), frames)
    size = tracks.get("picture_size")
    if size and tuple(size) != (W, H):
        print(f"{LOG} tracks drawn at {size[0]}x{size[1]}, scaled to the latent's {W}x{H}")
        xy = (xy + 0.5) * torch.tensor([W / size[0], H / size[1]]) - 0.5
    ok = torch.nonzero(vis[0]).flatten()          # training tracks start visible
    if not len(ok):
        raise ValueError(f"{LOG} no track is visible in the first frame")
    gen = torch.Generator().manual_seed(int(seed))
    if len(ok) > max_points:
        ok = ok[torch.randperm(len(ok), generator=gen)[:max_points]].sort().values
    xy, vis = torch.nan_to_num(xy[:, ok]), vis[:, ok]
    far = torch.where(vis, (xy - xy[:1]).norm(dim=-1), torch.zeros(vis.shape)).amax(0)
    moving = far > 0.02 * W
    print(f"{LOG} {int(moving.sum())} of {len(ok)} tracks move"
          + (f", typically {float(far[moving].median()):.0f} px" if moving.any() else ". Nothing will be dragged: check the paths or the plan's keys"))
    ids = torch.randperm(COLOR_IDS, generator=gen)[:len(ok)]
    dots = render_dots(xy, vis, identity_colors(ids), W, H, radius)
    enc = vae.encode(dots)
    if enc.shape[1] != 24 or tuple(enc.shape[2:]) != (lt, lh, lw):
        raise ValueError(f"{LOG} the VAE gave {tuple(enc.shape)} for the track video, expected 24 x {lt} x {lh} x {lw}; use the H3 video VAE")
    return xy, vis, patchify_video(enc.float().cpu()), (lt, lh // 2, lw // 2), dots


def apply_dragav(model, sd, prepared, strength=1.0, audio_guidance=0.0, groups=16, pool=2):
    import comfy.patcher_extension as pe
    dm = model.get_model_object("diffusion_model")
    if type(dm).__name__ != "MiniMaxH3Model":
        raise ValueError(f"{LOG} needs the MiniMax H3 audio-video model")
    lora, extra = split_adapter(sd)
    hidden = extra["control_type_embedding"].shape[0]
    if hidden != dm.hidden_size:
        raise ValueError(f"{LOG} the adapter is for hidden size {hidden}, the model has {dm.hidden_size}")
    xy, vis, rows, grid = prepared[:4]
    m = model.clone()
    if strength != 0:
        patches = lora_patches(lora, m.model.state_dict())
        done = m.add_patches(patches, strength)
        if len(done) != len(patches):
            print(f"{LOG} {len(patches) - len(done)} LoRA patches were not applied")
    st = DragState(extra, xy, vis, rows, grid, groups, pool)
    st.layers = [i for i in st.layers if i < len(dm.blocks)]
    m.add_object_patch("diffusion_model._run_blocks",
                       make_run_blocks(dm, m.get_model_object("diffusion_model._run_blocks"), st))
    for i in range(len(dm.blocks)):
        name = f"diffusion_model.blocks.{i}.adaln_proj.forward"
        m.add_object_patch(name, make_adaln(m.get_model_object(name), st, i))
    if audio_guidance > 0:
        def guide(executor, *args, **kwargs):
            out = executor(*args, **kwargs)
            st.on = False
            try:
                null = executor(*args, **kwargs)
            finally:
                st.on = True
            return [out[0], out[1] + audio_guidance * (out[1] - null[1])]
        m.add_wrapper_with_key(pe.WrappersMP.DIFFUSION_MODEL, "zld_dragav", guide)
    lt, gh, gw = grid
    print(f"{LOG} {xy.shape[1]} tracks over {xy.shape[0]} frames at {gw * TOKEN_PX}x{gh * TOKEN_PX}"
          + ("" if (gw * TOKEN_PX, gh * TOKEN_PX, xy.shape[0]) == (704, 384, 124) else " (trained at 704x384, 124 frames)"))
    return m, st
