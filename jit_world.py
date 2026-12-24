"""
JiT-World box-world rendering for MiniMax-H3 inside ComfyUI (arXiv 2612.22951, TencentARC/JiT-World, code Apache-2.0).

JiT-World keeps the world as labelled 3D boxes. Each 17-frame block is rendered by MiniMax-H3 Ref2VA with the
JiT-World rank-128 LoRA (the "Generated History DMD" student: 4 steps, shift 3) from
  * the 3D boxes projected under the camera and drawn as a box-outline video (a 5-latent reference video),
  * the scene prompt plus one description per box, bound to the box's video tokens by regional attention,
  * the first frame, the previous generated block, and up to two older generated blocks picked by camera pose.
This module ports that renderer onto ComfyUI's own H3 weights (no DiffSynth): the packing, the attention mask and the
rollout follow renderer/native_h3/model.py, stage1_attention.py, dmd/h3_scene_model.py, dmd/recording_dmd.py and
source/camera_history.py of the official code. Ported functions keep the official names where possible.

What is the same as the official renderer:
  - sequence per window: [text+labels | box rows | silent audio rows | previous clean block] for the previous block
    and [text+labels | box rows | audio rows | noisy target] for the current one, then references
    (first frame at block -1, history at -3/-2), positions shifted along one timeline;
  - block-causal + regional mask (memory_allows + regional rule), time embedding 0.75*te(t) + 0.25*te(r) with r = 1,
    timesteps text 1 / boxes 0.999 / audio 1 / clean history 1 / target t / references 0.999;
  - 4-step DMD rollout with fresh noise between steps, schedule shift 3;
  - camera-pose retrieval of two non-recent history blocks (camera_generated_two_blocks_v4).
What differs, and why:
  - Label padding rows (official pads labels to 512 tokens) are dropped. They only ever attend to themselves and
    nothing attends to them, so outputs are unchanged.
  - Text goes through ComfyUI's H3 text encoder and ref2va tokenizer presentation ("<Video 1>: <0.0 seconds>...").
    The official DiffSynth presentation may differ in small ways; the paper does not specify it.
  - Attention is dense masked SDPA in query chunks (the official code compiles FlexAttention). Same mask.
  - On "curve-form" H3 checkpoints (adaln_t_table, no time embedder) the 0.75/0.25 time mix is applied to the
    curve coordinates. That is an approximation; on checkpoints with a time embedder it is exact.
  - Any resolution that is a multiple of 32 is accepted; the LoRA was trained at 832x480 only.
Not ported: the DeepSeek world-building agent, NPC programs and the 4-GPU live server. The box planner node and the
Box World nodes replace them for hand-made scenes.
"""

import colorsys
import json
import math
import random

import numpy as np
import torch
import torch.nn.functional as F

LOG = "[JiT-World]"

REFERENCE = 5
FRAME_PER_TOKEN = (1, 4, 4, 4, 4)
FRAME_RESCALE = 5.0 / 3.0
INTERP = 32
BLOCK_FRAMES = 17
AUDIO_SILENT_FRAMES = 124          # official: silent audio for a 124-frame clip, encoded once
DEFAULT_LABEL_TOKENS = 512
CAMERA_POLICY = dict(mode='camera_generated_two_blocks_v4', history_blocks=2, max_view_angle_degrees=90.,
                     representative_rgb_offsets=[0, 2, 6, 10, 14])


# ======================================================================================== plan -> per-frame cameras/boxes

def _lerp(a, b, u):
    return [x + (y - x) * u for x, y in zip(a, b)]


def _ease(u, mode):
    return 0.5 - 0.5 * math.cos(math.pi * u) if mode == "ease" else u


def _sample_keys(keys, frame, fields, ease="linear"):
    """Piecewise interpolation of keyframes [{f:int, field:value}]. Angles (yaw) unwrap to the short way round."""
    keys = sorted(keys, key=lambda k: k["f"])
    if frame <= keys[0]["f"]:
        return {k: keys[0][k] for k in fields}
    if frame >= keys[-1]["f"]:
        return {k: keys[-1][k] for k in fields}
    for a, b in zip(keys, keys[1:]):
        if a["f"] <= frame <= b["f"]:
            u = _ease((frame - a["f"]) / max(b["f"] - a["f"], 1e-9), ease)
            out = {}
            for k in fields:
                va, vb = a[k], b[k]
                if isinstance(va, (list, tuple)):
                    out[k] = _lerp(va, vb, u)
                elif k == "yaw":
                    d = (vb - va + 180.0) % 360.0 - 180.0
                    out[k] = va + d * u
                else:
                    out[k] = va + (vb - va) * u
            return out
    return {k: keys[-1][k] for k in fields}


def parse_plan(plan):
    if isinstance(plan, str):
        plan = json.loads(plan) if plan.strip() else {}
    plan = dict(plan or {})
    plan.setdefault("fps", 24)
    plan.setdefault("frames", 85)
    plan.setdefault("boxes", [])
    plan.setdefault("camera", {"keys": [{"f": 0, "position": [0, -6, 1.6], "yaw": 0, "pitch": -5, "fov": 75}]})
    if not plan["camera"].get("keys"):
        plan["camera"]["keys"] = [{"f": 0, "position": [0, -6, 1.6], "yaw": 0, "pitch": -5, "fov": 75}]
    return plan


def plan_camera(plan, frame):
    c = _sample_keys(plan["camera"]["keys"], frame, ("position", "yaw", "pitch", "fov"), plan["camera"].get("ease", "linear"))
    return c


def camera_basis(yaw, pitch):
    """JiT-World world convention: right-handed, z up, metres; yaw 0 looks along +y, positive yaw turns toward +x."""
    y, p = math.radians(yaw), math.radians(pitch)
    fwd = np.array([math.sin(y) * math.cos(p), math.cos(y) * math.cos(p), math.sin(p)])
    right = np.cross(fwd, [0.0, 0.0, 1.0])
    n = np.linalg.norm(right)
    right = np.array([math.cos(y), -math.sin(y), 0.0]) if n < 1e-8 else right / n
    up = np.cross(right, fwd)
    return right, up, fwd


def camera_c2w_opencv(cam):
    """OpenCV c2w (x right, y down, z forward), as camera_from_world_annotation builds it."""
    right, up, fwd = camera_basis(cam["yaw"], cam["pitch"])
    pose = np.eye(4)
    pose[:3, :3] = np.column_stack([right, -up, fwd])
    pose[:3, 3] = cam["position"]
    return pose


def intrinsics(W, H, fov):
    fx = 0.5 * W / math.tan(math.radians(fov) / 2.0)
    return dict(fx=fx, fy=fx, cx=W / 2.0, cy=H / 2.0)


def box_state(box, frame):
    """Interpolated {center, size, yaw[, pitch, roll]} at a frame. pitch / roll (degrees, about the box's own x then
    y axis; rotation R = Rz(yaw) Rx(pitch) Ry(roll)) are optional: boxes without them stay upright, as in JiT-World.
    Articulated actors (codeworld.py) use them for limbs."""
    keys = box.get("keys") or []
    tilt = "pitch" in box or "roll" in box or any(("pitch" in k or "roll" in k) for k in keys)
    base = {"center": box["center"], "size": box["size"], "yaw": box.get("yaw", 0.0)}
    fields = ("center", "size", "yaw")
    if tilt:
        base.update(pitch=box.get("pitch", 0.0), roll=box.get("roll", 0.0))
        fields = fields + ("pitch", "roll")
    if not keys:
        return base
    keys = [dict(base, **k) for k in keys]
    return _sample_keys(keys, frame, fields, box.get("ease", "linear"))


def box_rotation(state):
    """R = Rz(yaw) Rx(pitch) Ry(roll), degrees (three.js Euler order 'ZXY' with (pitch, roll, yaw))."""
    y, p, r = (math.radians(state.get(k, 0.0)) for k in ("yaw", "pitch", "roll"))
    cz, sz_, cx, sx_, cy, sy_ = math.cos(y), math.sin(y), math.cos(p), math.sin(p), math.cos(r), math.sin(r)
    Rz = np.array([[cz, -sz_, 0], [sz_, cz, 0], [0, 0, 1.0]])
    Rx = np.array([[1.0, 0, 0], [0, cx, -sx_], [0, sx_, cx]])
    Ry = np.array([[cy, 0, sy_], [0, 1.0, 0], [-sy_, 0, cy]])
    return Rz @ Rx @ Ry


def box_corners(state):
    cx, cy, cz = state["center"]
    sx, sy, sz = [abs(v) / 2.0 for v in state["size"]]
    if state.get("pitch", 0.0) or state.get("roll", 0.0):
        local = np.array([[x, y, z] for z in (-sz, sz) for x, y in ((-sx, -sy), (sx, -sy), (sx, sy), (-sx, sy))])
        return local @ box_rotation(state).T + np.array([cx, cy, cz], dtype=np.float64)
    a = math.radians(state.get("yaw", 0.0))
    c, s = math.cos(a), math.sin(a)
    pts = []
    for z in (-sz, sz):
        for x, y in ((-sx, -sy), (sx, -sy), (sx, sy), (-sx, sy)):
            pts.append([cx + c * x - s * y, cy + s * x + c * y, cz + z])
    return np.array(pts)   # 0-3 bottom, 4-7 top, same order as the official OBB faces


FACES = [(0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]


def _clip_depth(poly, plane, keep_greater):
    out = []
    n = len(poly)
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        ia = a[2] >= plane if keep_greater else a[2] <= plane
        ib = b[2] >= plane if keep_greater else b[2] <= plane
        if ia:
            out.append(a)
        if ia != ib:
            out.append(a + (b - a) * ((plane - a[2]) / (b[2] - a[2])))
    return np.asarray(out, dtype=np.float64).reshape(-1, 3)


def _raster_ids(tris, owners, K, W, H, device="cpu"):
    """Z-buffer raster of camera-space triangles at pixel centres. tris [M,3,3] (x right, y up, z forward)."""
    ids = torch.zeros(H, W, dtype=torch.long)
    if len(tris) == 0:
        return ids
    t = torch.as_tensor(np.asarray(tris), dtype=torch.float64)
    z = t[..., 2]
    x = K["fx"] * t[..., 0] / z + K["cx"]
    y = K["cy"] - K["fy"] * t[..., 1] / z
    py, px = torch.meshgrid(torch.arange(H, dtype=torch.float64) + 0.5, torch.arange(W, dtype=torch.float64) + 0.5, indexing="ij")
    px, py = px.reshape(-1), py.reshape(-1)
    depth = torch.full((H * W,), float("inf"), dtype=torch.float64)
    best = torch.zeros(H * W, dtype=torch.long)
    own = torch.as_tensor(np.asarray(owners), dtype=torch.long)
    for s in range(0, len(t), 64):
        xs, ys, zs = x[s:s + 64], y[s:s + 64], z[s:s + 64]
        den = (ys[:, 1] - ys[:, 2]) * (xs[:, 0] - xs[:, 2]) + (xs[:, 2] - xs[:, 1]) * (ys[:, 0] - ys[:, 2])
        ok = den.abs() > 1e-12
        den = torch.where(ok, den, torch.ones_like(den))
        a = ((ys[:, 1:2] - ys[:, 2:3]) * (px[None] - xs[:, 2:3]) + (xs[:, 2:3] - xs[:, 1:2]) * (py[None] - ys[:, 2:3])) / den[:, None]
        b = ((ys[:, 2:3] - ys[:, 0:1]) * (px[None] - xs[:, 2:3]) + (xs[:, 0:1] - xs[:, 2:3]) * (py[None] - ys[:, 2:3])) / den[:, None]
        c = 1 - a - b
        inside = (a >= -1e-10) & (b >= -1e-10) & (c >= -1e-10) & ok[:, None]
        inv = a / zs[:, 0:1] + b / zs[:, 1:2] + c / zs[:, 2:3]
        cand = torch.where(inside & (inv > 0), 1.0 / inv.clamp(min=1e-12), torch.full_like(inv, float("inf")))
        dmin, arg = cand.min(0)
        upd = dmin < depth
        depth = torch.where(upd, dmin, depth)
        best = torch.where(upd, own[s:s + 64][arg], best)
    return best.reshape(H, W)


def _bare_backdrop(b):
    """An image backdrop card with no description: scenery for guide renders, not an object to caption."""
    return bool(b.get("backdrop")) and not str(b.get("label") or "").strip()


def project_plan(plan, W=832, H=480, occlusion=True, raster_scale=0.5, near=0.08, far=200.0, full_view=0.95):
    """Per-frame records in the official annotation format (schema worldos-live-boxes-v1) plus OpenCV c2w poses.

    occlusion=True follows the official exporter: nearest box face wins on an ID raster, a box's 2D box is the extent
    of its visible pixels, boxes covering >= 95 % of the frame are left out. occlusion=False uses the projected extent
    of the whole box (cheaper; hidden boxes still appear)."""
    plan = parse_plan(plan)
    boxes = [b for b in plan["boxes"] if not b.get("hidden") and not _bare_backdrop(b)]
    ids = [b["id"] for b in boxes]
    frames, poses = [], []
    rw, rh = max(8, int(round(W * raster_scale))), max(8, int(round(H * raster_scale)))
    for f in range(int(plan["frames"])):
        cam = plan_camera(plan, f)
        K = intrinsics(W, H, cam["fov"])
        right, up, fwd = camera_basis(cam["yaw"], cam["pitch"])
        R = np.stack([right, up, fwd])
        pos = np.asarray(cam["position"], dtype=np.float64)
        objects = []
        if occlusion:
            Kr = intrinsics(rw, rh, cam["fov"])
            tris, owners = [], []
            for j, b in enumerate(boxes):
                pts = (box_corners(box_state(b, f)) - pos) @ R.T
                for face in FACES:
                    poly = _clip_depth(pts[list(face)], near, True)
                    if len(poly) < 3:
                        continue
                    poly = _clip_depth(poly, far, False)
                    for i in range(1, len(poly) - 1):
                        tris.append(poly[[0, i, i + 1]])
                        owners.append(j + 1)
            idm = _raster_ids(tris, owners, Kr, rw, rh).numpy()
            ys, xs = np.nonzero(idm)
            own = idm[ys, xs]
            for j, b in enumerate(boxes):
                sel = own == j + 1
                if not sel.any():
                    continue
                x0, x1, y0, y1 = xs[sel].min(), xs[sel].max(), ys[sel].min(), ys[sel].max()
                box = [x0 / (rw - 1), y0 / (rh - 1), x1 / (rw - 1), y1 / (rh - 1)]
                if x0 == x1:
                    box[0], box[2] = x0 / rw, (x1 + 1) / rw
                if y0 == y1:
                    box[1], box[3] = y0 / rh, (y1 + 1) / rh
                box = [min(max(v, 0.0), 1.0) for v in box]
                if (box[2] - box[0]) * (box[3] - box[1]) >= full_view or not (box[0] < box[2] and box[1] < box[3]):
                    continue
                objects.append(dict(track_id=b["id"], category=b.get("label") or b["id"], xyxy=box,
                                    visible_pixels=int(sel.sum() / (raster_scale ** 2))))
        else:
            for b in boxes:
                pts = (box_corners(box_state(b, f)) - pos) @ R.T
                clipped = []
                for face in FACES:
                    poly = _clip_depth(pts[list(face)], near, True)
                    if len(poly):
                        clipped.append(poly)
                if not clipped:
                    continue
                p = np.concatenate(clipped)
                u = (K["fx"] * p[:, 0] / p[:, 2] + K["cx"]) / (W - 1)
                v = (K["cy"] - K["fy"] * p[:, 1] / p[:, 2]) / (H - 1)
                box = [float(np.clip(u.min(), 0, 1)), float(np.clip(v.min(), 0, 1)), float(np.clip(u.max(), 0, 1)), float(np.clip(v.max(), 0, 1))]
                if box[0] >= box[2] or box[1] >= box[3] or (box[2] - box[0]) * (box[3] - box[1]) >= full_view:
                    continue
                objects.append(dict(track_id=b["id"], category=b.get("label") or b["id"], xyxy=box, visible_pixels=0))
        frames.append(dict(frame_index=f, time_seconds=f / float(plan["fps"]),
                           camera=dict(position=list(map(float, cam["position"])), yaw=float(cam["yaw"]), pitch=float(cam["pitch"]),
                                       roll=0.0, horizontal_fov_deg=float(cam["fov"]), near=near, far=far,
                                       source_render_size=[W, H], intrinsics=K),
                           objects=objects))
        poses.append(camera_c2w_opencv(cam))
    return dict(schema="worldos-live-boxes-v1", width=W, height=H, fps=plan["fps"], frames=frames), np.stack(poses), ids


# ======================================================================================== box conditions (grounding.py)

def frame_groups(count):
    groups, start, i = [], 0, 0
    while start < count:
        stop = min(count, start + FRAME_PER_TOKEN[i % 5])
        groups.append(list(range(start, stop)))
        start, i = stop, i + 1
    return groups


def box_colors(n, color_seed=42):
    colors = [tuple(round(c * 255) for c in colorsys.hsv_to_rgb(i / max(n, 1), .72, 1.)) for i in range(n)]
    if color_seed is not None and n:
        rng = random.Random(color_seed)
        offset = rng.random()
        colors = [tuple(round(c * 255) for c in colorsys.hsv_to_rgb((offset + i / n) % 1., .72, 1.)) for i in range(n)]
        rng.shuffle(colors)
    return colors


def box_conditions(frames, object_ids, width=832, height=480, color_seed=42):
    """Official grounding.box_conditions: outline frames + per-token binary masks from the same boxes.
    Returns uint8 frames [T,H,W,3] and masks [groups*gh*gw, objects] (bool)."""
    from PIL import Image, ImageDraw
    if width % 32 or height % 32:
        raise ValueError(f"{LOG} width and height must be multiples of 32")
    lookup = {t: i for i, t in enumerate(object_ids)}
    colors = box_colors(len(lookup), color_seed)
    gh, gw = height // 32, width // 32
    x0, y0 = np.arange(gw) / gw, np.arange(gh) / gh
    masks = np.zeros((len(frames), gh, gw, max(len(lookup), 1)), np.bool_)
    out = []
    for t, frame in enumerate(frames):
        image = Image.new('RGB', (width, height), 'black')
        draw = ImageDraw.Draw(image)
        for obj in frame['objects']:
            j = lookup.get(obj['track_id'])
            if j is None:
                continue
            a, b, c, d = obj['xyxy']
            dx = np.maximum(0, np.minimum(x0 + 1 / gw, c) - np.maximum(x0, a)) * gw
            dy = np.maximum(0, np.minimum(y0 + 1 / gh, d) - np.maximum(y0, b)) * gh
            masks[t, :, :, j] = (dy[:, None] * dx[None, :]) > 0
            draw.rectangle((round(a * (width - 1)), round(b * (height - 1)), round(c * (width - 1)), round(d * (height - 1))),
                           outline=colors[j], width=max(2, round(height / 120)))
        out.append(np.asarray(image))
    weights = np.stack([masks[g].any(axis=0) for g in frame_groups(len(frames))])
    m = torch.from_numpy(weights.reshape(len(weights) * gh * gw, masks.shape[-1]))
    return np.stack(out), m[:, :len(lookup)]


def render_box_video(annotation, ids, color_seed=42):
    W, H = annotation["width"], annotation["height"]
    frames, _ = box_conditions(annotation["frames"], ids, W, H, color_seed)
    return torch.from_numpy(frames).float() / 255.0


# ======================================================================================== positions (DiffSynth builder)

def _axis(dim, patch, sqrt_area):
    ratio = dim / sqrt_area
    left = (1.0 - ratio) * 0.5
    return torch.from_numpy(np.linspace(left, left + ratio, dim // patch, endpoint=False) * INTERP).to(torch.float64)


def frame_grid(lh, lw):
    s = math.sqrt(lh * lw)
    hg, wg = _axis(lh, 2, s), _axis(lw, 2, s)
    hh, ww = torch.meshgrid(hg, wg, indexing="ij")
    return torch.stack([hh.reshape(-1), ww.reshape(-1)], -1), wg


def video_t_grid(n, origin):
    spans = torch.tensor([FRAME_RESCALE * FRAME_PER_TOKEN[k % 5] for k in range(n)], dtype=torch.float64)
    return origin + torch.cat([torch.zeros(1, dtype=torch.float64), spans[:-1].cumsum(0)])


def video_t_span(n):
    return sum(FRAME_RESCALE * FRAME_PER_TOKEN[k % 5] for k in range(n))


def video_grid(lt, frame, origin):
    g = torch.empty(lt, frame.shape[0], 3, dtype=torch.float64)
    g[:, :, 0] = video_t_grid(lt, origin)[:, None]
    g[:, :, 1:] = frame[None]
    return g.reshape(-1, 3)


def ref2va_positions(ntext, nbox_t, lh, lw, audio_t):
    """Positions of [text | box ref video | audio | target video] (official _build_packed_ref2va, one video ref)."""
    frame, wg = frame_grid(lh, lw)
    text = torch.zeros(ntext, 3, dtype=torch.float64)
    text[:, 0] = torch.arange(ntext, dtype=torch.float64)
    t = float(ntext)
    box = video_grid(nbox_t, frame, t)
    t += video_t_span(nbox_t)
    arows = audio_t * 2
    audio = torch.zeros(arows, 3, dtype=torch.float64)
    audio[:, 0] = (t + torch.arange(audio_t, dtype=torch.float64)).repeat(2)
    audio[:, 2] = torch.cat([torch.full((audio_t,), float(wg[0]), dtype=torch.float64),
                             torch.full((arows - audio_t,), float(wg[-1]), dtype=torch.float64)])
    video = video_grid(5, frame, t)
    return text, box, audio, video


# ======================================================================================== mask (stage1_attention.py)

def allows(qrole, qblock, krole, kblock):
    own = qblock == kblock
    return ((own & (qrole <= 1) & (krole <= qrole)) |
            ((qrole == 2) & ((own & (krole <= 1)) | ((krole == 2) & (kblock <= qblock)))) |
            ((qrole == 3) & ((own & (krole <= 1)) |
                             ((krole == 2) & (kblock < qblock) & (kblock >= qblock - 5)) |
                             (own & (krole == 3)))))


def memory_allows(qrole, qblock, krole, kblock):
    reference = (krole == REFERENCE) & (((qrole == 3) & (kblock < qblock)) | ((qrole == REFERENCE) & (qblock == kblock)))
    return allows(qrole, qblock, krole, kblock) | reference


class MaskSpec:
    """Row metadata; the boolean [Sq,Sk] mask is built per query chunk (no token-square matrix kept around)."""

    def __init__(self, roles, blocks, groups, regions, device):
        self.roles, self.blocks, self.groups = roles.to(device), blocks.to(device), groups.to(device)
        self.regions = regions.to(device)

    def rows(self, start, stop):
        q = torch.arange(start, stop, device=self.roles.device)
        a, b = self.groups[q][:, None], self.groups[None]
        reg = (((a < 0) & (b < 0)) | ((a >= 0) & (a == b)) |
               ((a >= 0) & self.regions[:, a.clamp(min=0)[:, 0]].T) |
               ((b >= 0) & self.regions[q][:, b.clamp(min=0)[0]]))
        valid = memory_allows(self.roles[q][:, None], self.blocks[q][:, None], self.roles[None], self.blocks[None]) & reg
        valid = valid | (q[:, None] == torch.arange(len(self.roles), device=q.device)[None])   # no empty softmax rows
        return valid

    def dense(self):
        return self.rows(0, len(self.roles))


# ======================================================================================== the DiT pass

def _rotate_half(x):
    x1, x2 = torch.chunk(x, 2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def _apply_rope(x, cos, sin):
    r = cos.shape[-1]
    xr, xp = x[..., :r], x[..., r:]
    return torch.cat((xr * cos + _rotate_half(xr) * sin, xp), dim=-1)


def masked_attention(q, k, v, mask, chunk=1024):
    """q,k,v [S,H,D] -> [S,H*D] with a MaskSpec (dense bool per query chunk)."""
    S, Hh, D = q.shape
    qt, kt, vt = q.transpose(0, 1)[None], k.transpose(0, 1)[None], v.transpose(0, 1)[None]
    out = torch.empty(1, Hh, S, D, dtype=q.dtype, device=q.device)
    for s in range(0, S, chunk):
        e = min(S, s + chunk)
        m = mask.rows(s, e)[None, None]
        out[:, :, s:e] = F.scaled_dot_product_attention(qt[:, :, s:e], kt, vt, attn_mask=m)
    return out[0].transpose(0, 1).reshape(S, Hh * D)


def _block_forward(blk, x, temb, idx, cos, sin, mask):
    shift, scale, gate, ms, mc, mg = blk.adaln_proj(temb)
    dt = x.dtype
    h = (blk.norm1(x) * (1 + scale[idx].to(dt)) + shift[idx].to(dt)).to(dt)
    at = blk.attn
    S = h.shape[0]
    inner = at.heads * at.head_dim
    q, k, v = at.qkv_proj(h).split(inner, dim=-1)
    q = at.q_norm(q.reshape(S, at.heads, at.head_dim))
    k = at.k_norm(k.reshape(S, at.heads, at.head_dim))
    v = v.reshape(S, at.heads, at.head_dim)
    q, k = _apply_rope(q, cos, sin), _apply_rope(k, cos, sin)
    o = masked_attention(q, k, v, mask)
    x = x + gate[idx].to(dt) * at.out_proj(o)
    h = (blk.norm2(x) * (1 + mc[idx].to(dt)) + ms[idx].to(dt)).to(dt)
    return x + mg[idx].to(dt) * blk.mlp(h)


def _temb(dm, values, r_values, device, dtype, delta_mix=0.25):
    """official: temb = 0.75*time_embedder(t) + 0.25*delta_embedding(r), delta_embedding = a frozen copy."""
    if getattr(dm, "use_adaln_curves", False):
        # curve-form checkpoint: mix the curve coordinates (approximation, see module header)
        def table(vals):
            tab = dm.adaln_t_table.to(device)
            pos = torch.tensor(vals, dtype=torch.float32, device=device).clamp(0, 1) * (tab.shape[0] - 1)
            i0 = pos.floor().long().clamp(max=tab.shape[0] - 2)
            return torch.lerp(tab[i0], tab[i0 + 1], (pos - i0).unsqueeze(1))
        return ((1 - delta_mix) * table(values) + delta_mix * table(r_values)).to(dtype)
    te = dm.time_embedder
    tv = torch.tensor(values, dtype=torch.float32, device=device)
    rv = torch.tensor(r_values, dtype=torch.float32, device=device)
    return ((1 - delta_mix) * te(tv) + delta_mix * te(rv)).to(dtype)


def _patchify_rows(latent):
    """[1,C,T,H,W] -> [T*h*w, C*4] (same order as patchify_video / full_block_reference)."""
    from comfy.ldm.minimax.model import patchify_video
    return patchify_video(latent.float(), (1, 2, 2))


class BoxWorldRenderer:
    """One window pass of the JiT-World student on ComfyUI's H3 DiT."""

    def __init__(self, dm, device, dtype, delta_mix=0.25, attn_chunk=1024):
        self.dm, self.device, self.dtype = dm, device, dtype
        self.delta_mix, self.attn_chunk = delta_mix, attn_chunk
        self.text_cache = {}

    def _text(self, cond):
        """condition_proj + token refiner, each segment (prompt, every label) refined on its own (cu_seqlens)."""
        key = id(cond)
        if key not in self.text_cache:
            dm = self.dm
            x = cond["prompt"].to(self.device, self.dtype)
            parts, o = [], 0
            for n in cond["text_lengths"]:
                seg = dm.condition_proj(x[o:o + n])
                parts.append(dm.token_refiner(seg))
                o += n
            self.text_cache[key] = (torch.cat(parts).to(self.dtype), cond)
        return self.text_cache[key][0]

    def forward(self, window, noisy, t, first_frame=None, history=None, r=1.0, local_start=0):
        """window: list of conditions [previous?, current]; noisy [1,24,5,h,w] for the last one;
        window[i]['clean'] holds the clean latent for earlier entries. Returns data-ward velocity [1,24,5,h,w]."""
        dm, dev, dt = self.dm, self.device, self.dtype
        _, C, T, Hl, Wl = noisy.shape
        pieces, roles, blocks, tids, tags, pos, groups, regions_rows = [], [], [], [], [], [], [], []
        vid_pieces = []          # (index into pieces, rows float) for one video_patch_proj call
        n_obj = window[-1]["object_spatial_mask"].shape[1]
        origin = len(window[0]["prompt"]) + video_t_span(5)
        out_slice = None
        cursor = 0

        def add(val, role, block, tid, tag, p, grp, reg=None, video=False):
            nonlocal cursor
            n = len(val)
            if video:
                vid_pieces.append(len(pieces))
            pieces.append(val)
            roles.append(torch.full((n,), role, dtype=torch.long))
            blocks.append(torch.full((n,), block, dtype=torch.long))
            tids.append(torch.full((n,), tid, dtype=torch.long))
            tags.append(tag if torch.is_tensor(tag) else torch.full((n,), tag, dtype=torch.long))
            pos.append(p)
            groups.append(grp if torch.is_tensor(grp) else torch.full((n,), grp, dtype=torch.long))
            regions_rows.append(reg if reg is not None else torch.zeros(n, max(n_obj, 1), dtype=torch.bool))
            cursor += n
            return cursor - n, cursor

        last = len(window) - 1
        for i, c in enumerate(window):
            slot = local_start + i
            ntext = len(c["prompt"])
            audio_t = len(c["audio"]) // 2
            ptext, pbox, paud, pvid = ref2va_positions(ntext, 5, Hl, Wl, audio_t)
            shift_t = origin - (ntext + video_t_span(5)) + slot * video_t_span(5)
            for p in (ptext, pbox, paud, pvid):
                p[:, 0] += shift_t
            spatial = c["object_spatial_mask"].bool()
            reg = torch.zeros(len(spatial), max(n_obj, 1), dtype=torch.bool)
            reg[:, :spatial.shape[1]] = spatial
            add(self._text(c), 0, slot, 0, c["text_token_tags"].long().reshape(-1), ptext, c["text_groups"].long())
            add(c["boxes"].float(), 0, slot, 1, 0, pbox, -1, video=True)
            aud = dm.audio_patch_proj(c["audio"].to(dev, torch.float32)).to(dt)
            add(aud, 1, slot, 2, 2, paud, -1)
            if i < last:
                add(_patchify_rows(c["clean"]), 2, slot, 0, 0, pvid, -1, reg=reg, video=True)
            else:
                out_slice = add(_patchify_rows(noisy), 3, slot, 3, 0, pvid, -1, reg=reg, video=True)

        refs = []
        if first_frame is not None:
            refs.append(dict(rows=_patchify_rows(first_frame[:, :, :1]), block=-1, kind="first_frame"))
        for slot, h in enumerate(history or []):
            refs.append(dict(rows=_patchify_rows(h), block=-3 + slot, kind="static_scene_block"))
        frame, _ = frame_grid(Hl, Wl)
        for k, ref in enumerate(refs):
            if ref["kind"] == "static_scene_block":
                tg = video_t_grid(5, origin + ref["block"] * video_t_span(5))
                p = torch.cat((tg.repeat_interleave(frame.shape[0]).reshape(-1, 1), frame.repeat(5, 1)), 1)
            else:
                p = torch.cat((torch.full((frame.shape[0], 1), origin - 1. - k, dtype=torch.float64), frame), 1)
            add(ref["rows"], REFERENCE, ref["block"], 1, 0, p, -1, video=True)

        # the video rows come from three places: the box rows (built on CPU by encode_conditions),
        # the noisy latent and the reference rows (both on the device). torch.cat refuses mixed
        # devices, so move every piece to the device first.
        vrows = torch.cat([pieces[j].to(dev, torch.float32) for j in vid_pieces])
        proj = dm.video_patch_proj(vrows).to(dt)
        o = 0
        for j in vid_pieces:
            n = len(pieces[j])
            pieces[j] = proj[o:o + n]
            o += n
        x = torch.cat([p.to(dev, dt) for p in pieces])
        tid, tag = torch.cat(tids).to(dev), torch.cat(tags).to(dev)
        idx = tid * 3 + tag
        temb = _temb(dm, [1.0, 0.999, 1.0, float(t)], [1.0, 0.999, 1.0, float(r)], dev, dt, self.delta_mix)
        angles = dm.rope_freqs(torch.cat(pos), dev)
        cos, sin = torch.cos(angles).to(dt)[:, None], torch.sin(angles).to(dt)[:, None]
        mask = MaskSpec(torch.cat(roles), torch.cat(blocks), torch.cat(groups), torch.cat(regions_rows), dev)
        for blk in dm.blocks:
            x = _block_forward(blk, x, temb, idx, cos, sin, mask)
        fl = dm.final_layer
        s, e = out_slice
        shift, scale = fl.adaln_proj(temb)
        h = fl.norm(x[s:e])
        h = (h * (1 + scale[3].to(h.dtype)) + shift[3].to(h.dtype))
        v = fl.video_out(h.float())
        v = v[:, :fl.video_dim]
        from comfy.ldm.minimax.model import unpatchify_video
        return unpatchify_video(v.float(), 5, Hl // 2, Wl // 2, C, (1, 2, 2))


# ======================================================================================== camera retrieval

def select_blocks(c2w, target_block, valid_frames=17):
    """Official camera_history.select_blocks: two non-recent completed blocks closest in camera pose."""
    poses = np.asarray(c2w)
    candidates = np.arange(max(0, target_block - 1))
    if not len(candidates) or len(poses) < 17 * target_block + valid_frames:
        return [], {}
    offsets = np.asarray(CAMERA_POLICY['representative_rgb_offsets'])
    query = poses[17 * target_block + np.minimum(offsets, valid_frames - 1)]
    history = poses[17 * candidates[:, None] + offsets[None, :]]
    view_dot = np.einsum('qi,nhi->nqh', query[:, :3, 2], history[:, :, :3, 2])
    compatible = view_dot >= np.cos(np.deg2rad(CAMERA_POLICY['max_view_angle_degrees'])) - 1e-12
    eligible = compatible.any(axis=2).all(axis=1)
    rejected = candidates[~eligible].tolist()
    if not eligible.any():
        sel = candidates[-2:].tolist()
        return sel, dict(fallback='recent_nonprevious', source_blocks=sel)
    candidates, history, compatible = candidates[eligible], history[eligible], compatible[eligible]
    distances = np.linalg.norm(query[None, :, None, :3, 3] - history[:, None, :, :3, 3], axis=-1)
    nonzero = distances[compatible & (distances > 0)]
    scale = float(np.median(nonzero)) if len(nonzero) else 1.
    rotation_dot = np.einsum('qij,nhij->nqh', query[:, :3, :3], history[:, :, :3, :3])
    angles = np.arccos(np.clip((rotation_dot - 1) / 2, -1, 1))
    scores = np.where(compatible, distances / scale + angles / np.pi, np.inf).min(axis=2).mean(axis=1)
    ranked = sorted(range(len(candidates)), key=lambda i: (float(scores[i]), -int(candidates[i])))[:2]
    sel = sorted(int(candidates[i]) for i in ranked)
    if len(sel) == 1 and rejected:
        sel = sorted([*sel, rejected[-1]])
    return sel, dict(source_blocks=sel, scores={str(int(candidates[i])): float(scores[i]) for i in ranked})


# ======================================================================================== rollout

def shifted_timesteps(steps, shift):
    base = torch.linspace(1.0, 0.0, steps + 1)
    sig = shift * base / (1.0 + (shift - 1.0) * base)
    sig = torch.unique_consecutive(sig)
    return (1.0 - sig[:-1]).tolist()


def rollout_block(renderer, window, first_frame, history, gen, shape, steps=4, shift=3.0, local_start=0, progress=None):
    """Official recording_dmd.rollout: x0 = z + (1-t) v at each step, re-noised to the next t with fresh noise."""
    times = shifted_timesteps(steps, shift)
    dev = renderer.device
    z = torch.randn(shape, generator=gen, dtype=torch.float32).to(dev)
    x0 = None
    for i, t in enumerate(times):
        v = renderer.forward(window, z, t, first_frame, history, r=1.0, local_start=local_start)
        x0 = z + (1.0 - t) * v.to(z)
        if progress:
            progress()
        if i + 1 < len(times):
            n = torch.randn(shape, generator=gen, dtype=torch.float32).to(dev)
            tn = times[i + 1]
            z = tn * x0 + (1.0 - tn) * n
    return x0


# ======================================================================================== LoRA (lora.pt / converted file)

def lora_patches(sd, model, strength=1.0):
    """JiT-World student (PEFT, split q/k/v adapters on H3's packed qkv) -> ComfyUI weight patches.
    q/k/v adapters land on the thirds of qkv_proj.weight through patch offsets; ComfyUI's H3 splits qkv as
    [q | k | v], each head-major, which is the order of the split projections (h3_model.SplitQKV)."""
    import comfy.lora
    import comfy.weight_adapter as wa
    msd = model.model.state_dict()
    norm = {}
    for k, v in sd.items():
        k2 = k
        changed = True
        while changed:
            changed = False
            for pre in ("generator.", "dit.", "base_model.model.", "model.diffusion_model.", "diffusion_model."):
                if k2.startswith(pre):
                    k2, changed = k2[len(pre):], True
        k2 = k2.replace(".default.weight", ".weight").replace(".lora_A.default", ".lora_A").replace(".lora_B.default", ".lora_B")
        norm[k2] = v
    patches, used, missing = {}, 0, []
    groups = {}
    for k, v in norm.items():
        for tag in (".lora_A.weight", ".lora_B.weight", ".alpha"):
            if k.endswith(tag):
                groups.setdefault(k[:-len(tag)], {})[tag] = v
    for base, g in groups.items():
        if ".lora_A.weight" not in g or ".lora_B.weight" not in g:
            continue
        down, up = g[".lora_A.weight"], g[".lora_B.weight"]
        alpha = float(g[".alpha"]) if ".alpha" in g else float(down.shape[0])   # lora_alpha = rank in the release
        target, offset = base, None
        for j, name in enumerate(("q_proj", "k_proj", "v_proj")):
            if base.endswith(".qkv_proj." + name):
                target = base[:-len("." + name)]
                inner = up.shape[0]
                offset = (0, j * inner, inner)
        key = "diffusion_model." + target + ".weight"
        if key not in msd:
            missing.append(key)
            continue
        adapter = wa.LoRAAdapter(set(), (up, down, alpha, None, None, None))
        patches[(key, offset) if offset is not None else key] = adapter
        used += 1
    return patches, used, missing


def load_student_state(path):
    """lora.pt (torch.load weights_only=True, schema h3-recording-single-block-dmd-v1) or a converted .safetensors."""
    if str(path).endswith(".safetensors"):
        import comfy.utils
        sd, meta = comfy.utils.load_torch_file(path, safe_load=True, return_metadata=True)
        return sd, dict(meta or {})
    saved = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if not isinstance(saved, dict) or saved.get("schema") != "h3-recording-single-block-dmd-v1":
        raise ValueError(f"{LOG} {path} is not a JiT-World Generated History DMD checkpoint")
    cfg = saved.get("configuration", {})
    meta = {"schema": saved["schema"], "step": str(saved.get("step")), "history_mode": str(cfg.get("history_mode"))}
    return saved["roles"]["adapters"]["student"], meta


# ======================================================================================== conditions (prepare.py)

def _encode_text(clip, text, ref_items=None):
    tokens = clip.tokenize(text, minimax_ref_items=ref_items) if ref_items else clip.tokenize(text)
    cond = clip.encode_from_tokens_scheduled(tokens)
    emb = cond[0][0][0]
    tags = cond[0][1].get("minimax_token_tags")
    tags = torch.ones(len(emb), dtype=torch.long) if tags is None else torch.as_tensor(tags).reshape(-1).long()[:len(emb)]
    return emb.float().cpu(), tags.cpu()


def silent_audio_rows(audio_vae, frames=AUDIO_SILENT_FRAMES):
    """Official: silent audio for a 124-frame clip through the audio VAE, used (clean) for every block."""
    from comfy.ldm.minimax.model import pack_audio
    audio_t = round(frames / 24 * 40)
    if audio_vae is None:
        print(f"{LOG} no audio VAE: using a zero audio latent instead of encoded silence (less faithful)")
        return torch.zeros(2 * audio_t, 32)
    sr = getattr(audio_vae, "audio_sample_rate", 32000)
    wave = torch.zeros(1, 2, int(round(audio_t * sr / 40)))
    z = audio_vae.encode(wave.movedim(1, -1))
    return pack_audio(z.float().cpu()[:, :, :, :audio_t])


def truncate_labels(c, token_limit=DEFAULT_LABEL_TOKENS, object_limit=512):
    """Official stage1_data.truncate_labels."""
    lengths = c['text_lengths']
    if sum(lengths[1:]) <= token_limit and len(lengths) - 1 <= object_limit:
        return c
    kept, remaining = [], token_limit
    for length in lengths[1:1 + object_limit]:
        if remaining <= 0:
            break
        kept.append(min(length, remaining))
        remaining -= kept[-1]
    stop = lengths[0] + sum(kept)
    return dict(c, prompt=c['prompt'][:stop], text_token_tags=c['text_token_tags'][:stop],
                text_groups=c['text_groups'][:stop], text_lengths=[lengths[0], *kept],
                object_spatial_mask=c['object_spatial_mask'][:, :len(kept)])


def encode_conditions(clip, vae, audio_vae, annotation, ids, descriptions, prompt, label_tokens=DEFAULT_LABEL_TOKENS,
                      color_seed=42, progress=None):
    """Per 17-frame block: box-outline video -> VAE reference rows, prompt with the box video shown to Qwen,
    one text segment per box description, regional masks. Mirrors prepare.py + block_conditions.py."""
    W, H = annotation["width"], annotation["height"]
    frames = list(annotation["frames"])
    while len(frames) % BLOCK_FRAMES:
        frames.append(dict(frames[-1], frame_index=len(frames)))
    label_cache = {}
    labels = []
    for d in descriptions:
        if d not in label_cache:
            label_cache[d] = _encode_text(clip, d)
        labels.append(label_cache[d])
    audio = silent_audio_rows(audio_vae)
    out = []
    nb = len(frames) // BLOCK_FRAMES
    for b in range(nb):
        chunk = frames[b * BLOCK_FRAMES:(b + 1) * BLOCK_FRAMES]
        box_frames, regions = box_conditions(chunk, ids, W, H, color_seed)
        padded = np.concatenate([box_frames, np.repeat(box_frames[-1:], 5, 0)])
        pix = torch.from_numpy(padded).float() / 255.0
        z = vae.encode(pix)
        if z.ndim == 4:
            z = z[:, :, None]
        z = z[:, :24, :5].float().cpu()
        if z.shape[2] < 5:
            z = torch.cat([z, z[:, :, -1:].repeat(1, 1, 5 - z.shape[2], 1, 1)], 2)
        rows = _patchify_rows(z)
        qwen = pix[[0, 12]]
        emb, tags = _encode_text(clip, prompt, [{"type": "video", "data": qwen, "timestamps": [0.0, 0.5]}])
        parts = [emb, *[e for e, _ in labels]]
        lengths = [len(p) for p in parts]
        c = dict(prompt=torch.cat(parts), text_token_tags=torch.cat([tags, *[t for _, t in labels]]),
                 text_lengths=lengths,
                 text_groups=torch.repeat_interleave(torch.arange(-1, len(labels)), torch.tensor(lengths)),
                 object_spatial_mask=regions.bool(), boxes=rows.float(), box_h=z.shape[-2], box_w=z.shape[-1],
                 audio=audio, audio_t=1.0, block_index=b, track_ids=list(ids))
        out.append(truncate_labels(c, label_tokens))
        if progress:
            progress(b + 1, nb)
    return out


def encode_first_frame(vae, image, W, H):
    import comfy.utils
    img = image[:1, ..., :3]
    if img.shape[1] != H or img.shape[2] != W:
        img = comfy.utils.common_upscale(img.movedim(-1, 1), W, H, "lanczos", "center").movedim(1, -1)
    z = vae.encode(img)
    if z.ndim == 4:
        z = z[:, :, None]
    return z[:, :24, :1].float().cpu()


# ======================================================================================== sampler (infer.py)

def generate(model_patcher, jit, seed=42, steps=4, shift=3.0, history="camera retrieval", blocks=0,
             delta_mix=0.25, attn_chunk=1024, state=None, progress=None):
    """Block-by-block generation. state (from an earlier run) continues the same world: its blocks are the clean
    history, its cameras join the retrieval pool and block numbering carries on."""
    import comfy.model_management as mm
    mm.load_models_gpu([model_patcher])
    dm = model_patcher.model.diffusion_model
    dev = mm.get_torch_device()
    dtype = model_patcher.model.get_dtype_inference() if hasattr(model_patcher.model, "get_dtype_inference") else torch.bfloat16
    renderer = BoxWorldRenderer(dm, dev, dtype, delta_mix=delta_mix, attn_chunk=attn_chunk)
    conds = jit["conditions"]
    if blocks:
        conds = conds[:blocks]
    prev_blocks = list(state["blocks"]) if state else []
    prev_conds = list(state["conditions"]) if state else []
    c2w = np.concatenate([state["c2w"], jit["c2w"]]) if state else np.asarray(jit["c2w"])
    first = jit.get("first_latent")
    if first is None and state is not None:
        first = state.get("first_latent")
    first_dev = None if first is None else first.to(dev)
    if first is None:
        print(f"{LOG} no first frame: rendering without the first-frame reference (the release always has one)")
    gen = torch.Generator().manual_seed(int(seed))
    _, _, _, hl, wl = (1, 24, 5, conds[0]["box_h"], conds[0]["box_w"])
    shape = (1, 24, 5, hl, wl)
    new_blocks, selections = [], []
    total = len(conds) * len(shifted_timesteps(steps, shift))
    done = [0]

    def tick():
        done[0] += 1
        if progress:
            progress(done[0], total)

    with torch.no_grad():
        for c in conds:
            all_blocks = prev_blocks + new_blocks
            target = len(all_blocks)
            window, hist, local_start, sel = [], [], 0, []
            if history != "none" and target > 0:
                pc = (prev_conds + conds)[target - 1]
                window.append(dict(pc, clean=all_blocks[-1].to(dev)))
            if history == "camera retrieval" and target > 1:
                sel, _info = select_blocks(c2w, target)
                hist = [all_blocks[i].to(dev) for i in sel]
            if not window and target > 0:
                local_start = 1
            window.append(c)
            x0 = rollout_block(renderer, window, first_dev, hist, gen, shape, steps, shift, local_start, tick)
            if not torch.isfinite(x0).all():
                raise FloatingPointError(f"{LOG} non-finite block {target}")
            new_blocks.append(x0.float().cpu())
            selections.append(sel)
            print(f"{LOG} block {target}: history {('previous' if len(window) > 1 else 'none')}"
                  + (f", retrieved {sel}" if sel else ""))
    video = torch.cat(new_blocks, 2)
    new_state = dict(blocks=prev_blocks + new_blocks, conditions=prev_conds + conds, c2w=c2w,
                     first_latent=first, selections=(state or {}).get("selections", []) + selections)
    return video, new_state


# ======================================================================================== planner -> SurfShot / clouds

def plan_surfshot_path(plan, units="metres"):
    """Planner camera keys -> SurfShot per-frame motion relative to the planner's frame-0 camera (OpenCV axes):
    M_k = inv(C_0) @ C_k, so the source camera of the reshoot sits where planner frame 0 sits."""
    plan = parse_plan(plan)
    n = int(plan["frames"])
    cams = [plan_camera(plan, f) for f in range(n)]
    C = np.stack([camera_c2w_opencv(c) for c in cams])
    M = np.linalg.inv(C[0])[None] @ C
    t0 = math.tan(math.radians(cams[0]["fov"]) / 2)
    zoom = [t0 / math.tan(math.radians(c["fov"]) / 2) for c in cams]
    return {"motion": torch.tensor(M, dtype=torch.float32), "zoom": torch.tensor(zoom, dtype=torch.float32),
            "anchor": "first frame", "units": units, "source": "box world planner"}


def geometry_cloud(geom, images=None, frame=0, max_points=150000, fov=60.0):
    """DA3_GEOMETRY frame -> points in that camera's OpenCV frame (x right, y down, z forward) + colours."""
    from .surfshot import parse_geometry
    depth = geom["depth"]
    T, Hd, Wd = depth.shape[0], depth.shape[-2], depth.shape[-1]
    if images is not None:
        H, W = images.shape[1], images.shape[2]
    else:
        H, W = Hd, Wd
    d, K, w2c, sky = parse_geometry(geom, H, W, fov)
    f = min(frame, d.shape[0] - 1)
    dep = d[f]
    ys, xs = torch.meshgrid(torch.arange(H, dtype=torch.float32), torch.arange(W, dtype=torch.float32), indexing="ij")
    k = K[f]
    z = dep
    x = (xs - k[0, 2]) / k[0, 0] * z
    y = (ys - k[1, 2]) / k[1, 1] * z
    pts = torch.stack([x, y, z], -1).reshape(-1, 3)
    valid = torch.isfinite(pts).all(1) & (z.reshape(-1) > 0)
    if sky is not None:
        valid &= sky[f].reshape(-1) < 0.5
    if images is not None:
        col = (images[min(f, images.shape[0] - 1), ..., :3].reshape(-1, 3).clamp(0, 1) * 255).byte()
    else:
        col = torch.full((H * W, 3), 200, dtype=torch.uint8)
    idx = torch.nonzero(valid)[:, 0]
    if len(idx) > max_points:
        idx = idx[torch.randperm(len(idx), generator=torch.Generator().manual_seed(0))[:max_points]]
    return pts[idx].float(), col[idx]


def write_cloud(pts, col, prefix="cloud"):
    """Binary file for the planner widget: uint32 count, float32 xyz * n, uint8 rgb * n."""
    import os
    import uuid
    import folder_paths
    sub = "zld_planner"
    d = os.path.join(folder_paths.get_output_directory(), sub)
    os.makedirs(d, exist_ok=True)
    name = f"{prefix}_{uuid.uuid4().hex[:10]}.bin"
    with open(os.path.join(d, name), "wb") as fh:
        fh.write(np.array([len(pts)], dtype=np.uint32).tobytes())
        fh.write(pts.numpy().astype(np.float32).tobytes())
        fh.write(col.numpy().astype(np.uint8).tobytes())
    return {"filename": name, "subfolder": sub, "type": "output", "count": int(len(pts))}


# ======================================================================================== official recording export

def export_recording(folder, plan, annotation, prompt, first_image, W, H):
    """Write a recording the official renderer accepts (jit-world-request-v1: 832x480, 24 fps, seed 42, complete
    17-frame blocks, annotation with five repeated tail frames, provided reference image)."""
    import os
    from PIL import Image
    plan = parse_plan(plan)
    os.makedirs(folder, exist_ok=True)
    frames = list(annotation["frames"])
    while len(frames) % BLOCK_FRAMES:
        frames.append(dict(frames[-1], frame_index=len(frames)))
    count = len(frames)
    tail = [dict(frames[-1], frame_index=count + i) for i in range(5)]
    ann = dict(annotation, frames=frames + tail)
    boxes = [b for b in plan["boxes"] if not b.get("hidden")]
    with open(os.path.join(folder, "annotation.json"), "w") as fh:
        json.dump(ann, fh)
    if first_image is not None:
        img = (first_image[0, ..., :3].clamp(0, 1) * 255).byte().cpu().numpy()
        Image.fromarray(img).resize((W, H), Image.LANCZOS).save(os.path.join(folder, "reference.png"))
    req = {"schema": "jit-world-request-v1", "request_id": os.path.basename(os.path.normpath(folder)),
           "prompt": prompt, "objects": [{"track_id": b["id"], "description": b.get("label") or b["id"]} for b in boxes],
           "width": W, "height": H, "fps": 24, "seed": 42, "video_frames": count,
           "annotation": "annotation.json", "reference_image": "reference.png"}
    with open(os.path.join(folder, "request.json"), "w") as fh:
        json.dump(req, fh, indent=2)
    return req
