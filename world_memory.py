"""World write-back: what a generated clip revealed is written back into the box world (after "Code as Memory",
arXiv 2612.36366, no code released).

The paper keeps the scene as an executable Blender script: store, read (render a proxy video in which unmodelled space
is neutral grey), generate, write (a coding agent inspects the frames, the script and the cameras and proposes a code
change; established anchors are kept and the script must run before the change is committed).

Here the memory is the pack's box plan instead of a Blender script, and the agent is any vision-language model:
  build_request  picks frames, tells the model which boxes exist and where they are seen, and asks for new ones as JSON
  apply_reply    turns the JSON into boxes, checks each one, and returns the new plan (or the old one, unchanged)
Boxes that already exist are never moved, resized, renamed or removed. The model answers with a rectangle in the
picture rather than 3D numbers, which vision models are poor at; the 3D box follows from the known camera: from the
point where the object meets the ground, or from the model's distance estimate when it does not.
"""

import copy
import json
import math
import re

import numpy as np
import torch

from .jit_world import (box_corners, box_state, camera_basis, intrinsics, parse_plan, plan_camera, project_plan)

LOG = "[ZLD][WorldMemory]"
MAX_REPLY = 200_000


def _frozen(plan, frame):
    """The plan as a still at one frame."""
    out = dict(plan, frames=1, camera={"keys": [dict(plan_camera(plan, frame), f=0)]}, boxes=[])
    for b in plan["boxes"]:
        c = {k: v for k, v in b.items() if k != "keys"}
        c.update(box_state(b, frame))
        out["boxes"].append(c)
    return out


def visible_boxes(plan, frame, W, H):
    """[(id, label, [x0, y0, x1, y1] in 0..1000)] at a frame."""
    ann, _, _ = project_plan(_frozen(plan, frame), W, H, occlusion=False)
    return [(o["track_id"], o["category"], [round(v * 1000) for v in o["xyxy"]]) for o in ann["frames"][0]["objects"]]


def _size(plan):
    return int(plan.get("width", 832)), int(plan.get("height", 480))


def build_request(plan, images, count=4, max_new=6, mark=True, focus=""):
    plan = parse_plan(plan)
    W, H = _size(plan)
    n, N = int(plan["frames"]), images.shape[0]
    take = sorted({int(round(i)) for i in np.linspace(0, N - 1, max(1, min(int(count), N)))}) if count > 1 else [N - 1]
    shown = images[take, ..., :3].clone()
    lines = []
    for j, i in enumerate(take):
        f = int(round(i * (n - 1) / max(1, N - 1)))
        cam = plan_camera(plan, f)
        seen = visible_boxes(plan, f, W, H)
        lines.append(f"Picture {j + 1}: frame {f}, camera height {cam['position'][2]:.2f} m. Known objects here: "
                     + ("; ".join(f"{label} {box}" for _, label, box in seen) if seen else "none") + ".")
        if mark:
            h, w = shown.shape[1:3]
            t = max(1, h // 240)
            for _, _, (x0, y0, x1, y1) in seen:
                a, b = min(w - 1, x0 * w // 1000), min(h - 1, y0 * h // 1000)
                c, d = max(a + 1, x1 * w // 1000), max(b + 1, y1 * h // 1000)
                col = torch.tensor([1.0, 0.85, 0.1], dtype=shown.dtype, device=shown.device)
                shown[j, b:d, a:a + t] = col
                shown[j, b:d, max(0, c - t):c] = col
                shown[j, b:b + t, a:c] = col
                shown[j, max(0, d - t):d, a:c] = col
    text = (
        "These pictures are frames of one video of a scene. We keep a list of the scene's objects so that they stay the same when the "
        "camera returns. Find important objects or structures that are clearly visible but NOT in the list yet.\n\n"
        + "\n".join(lines)
        + ("\nKnown objects are outlined in yellow." if mark else "")
        + "\nRectangles are [left, top, right, bottom], each from 0 to 1000 across the picture.\n\n"
        + (f"Pay attention to: {focus.strip()}\n\n" if focus.strip() else "")
        + f"Answer with JSON only, at most {int(max_new)} new objects, largest and most lasting first (buildings, furniture, trees, vehicles; "
        "no shadows, reflections, sky or ground). List each object once, in the frame that shows it best. Use an empty list if nothing is new.\n"
        '{"add": [{"label": "short description with colour and material", "frame": 0, "rect": [0, 0, 1000, 1000], '
        '"on_ground": true, "distance": 5.0, "depth": 1.0, "color": "#808080"}]}\n'
        "frame is the frame number given above. on_ground is true when the bottom of the rectangle is where the object touches the ground. "
        "distance is your estimate in metres from the camera to the object, depth is how thick it is from front to back in metres.")
    return text, shown


def find_json(text):
    """The first JSON value in a model's reply that lists additions."""
    text = str(text or "")[:MAX_REPLY]
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    dec = json.JSONDecoder()
    for tries, m in enumerate(re.finditer(r"[\[{]", text)):
        if tries > 200:
            break
        try:
            v, _ = dec.raw_decode(text, m.start())
        except (ValueError, RecursionError):
            continue
        if isinstance(v, dict) and isinstance(v.get("add"), list):
            return v["add"]
        if isinstance(v, dict) and ("rect" in v or "center" in v):
            return [v]
        if isinstance(v, list) and (not v or isinstance(v[0], dict)):
            return v
    return None


def _nums(v, n):
    if not isinstance(v, (list, tuple)) or len(v) != n:
        raise ValueError(f"needs {n} numbers")
    out = [float(x) for x in v]
    if not all(math.isfinite(x) for x in out):
        raise ValueError("has a number that is not finite")
    return out


def lift(plan, item, W, H):
    """A picture rectangle + the plan's camera -> {center, size, yaw}."""
    f = int(item.get("frame", 0))
    if not 0 <= f < int(plan["frames"]):
        raise ValueError(f"frame {f} is outside the clip")
    x0, y0, x1, y1 = [min(1000.0, max(0.0, v)) / 1000 for v in _nums(item["rect"], 4)]
    if x1 - x0 < 0.005 or y1 - y0 < 0.005:
        raise ValueError("the rectangle is empty")
    cam = plan_camera(plan, f)
    K = intrinsics(W, H, cam["fov"])
    right, up, fwd = camera_basis(cam["yaw"], cam["pitch"])
    pos = np.asarray(cam["position"], dtype=np.float64)

    def ray(u, v):           # direction with unit depth along the view axis
        return fwd + right * ((u * W - K["cx"]) / K["fx"]) - up * ((v * H - K["cy"]) / K["fy"])

    depth = min(50.0, max(0.05, float(item.get("depth", 1.0) or 1.0)))
    if not math.isfinite(depth):
        raise ValueError("depth is not finite")
    flat = np.array([math.sin(math.radians(cam["yaw"])), math.cos(math.radians(cam["yaw"])), 0.0])
    u = (x0 + x1) / 2
    foot = ray(u, y1)
    grounded = item.get("on_ground") is True and y1 < 0.995 and pos[2] > 0.05 and foot[2] < -1e-3
    if grounded:
        z = -pos[2] / foot[2]
        grounded = z < 150
    if grounded:
        base = pos + foot * z                                    # front edge on the ground
        # the top edge: height at which the ray through y0 passes over the front edge
        top = ray(u, y0)
        horiz = float(top @ flat)
        height = pos[2] + top[2] * float((base - pos) @ flat) / horiz if horiz > 1e-3 else (y1 - y0) * H / K["fy"] * z
        width = (x1 - x0) * W / K["fx"] * z
        center = base + flat * depth / 2
        center[2] = height / 2
        how = "ground"
    else:
        z = float(item.get("distance", 0) or 0)
        if not (math.isfinite(z) and 0.1 < z < 150):
            raise ValueError("it does not touch the ground in view and has no usable distance")
        center = pos + ray(u, (y0 + y1) / 2) * z
        width, height = (x1 - x0) * W / K["fx"] * z, (y1 - y0) * H / K["fy"] * z
        how = "distance"
    state = {"center": center.tolist(), "size": [width, depth, height], "yaw": -float(cam["yaw"])}
    # The rectangle also contains the side the camera sees of an off-centre box: refit until the projection matches.
    if min(x0, y0) > 0.002 and max(x1, y1) < 0.998:
        view, best = np.stack([right, up, fwd]), None
        c, s = center.copy(), np.array([width, height])
        side = np.array([flat[1], -flat[0], 0.0])
        for _ in range(12):
            q = (box_corners({"center": c.tolist(), "size": [s[0], depth, s[1]], "yaw": state["yaw"]}) - pos) @ view.T
            if q[:, 2].min() < 0.08 or s.min() <= 0.01:
                break
            u_, v_ = K["fx"] * q[:, 0] / q[:, 2] + K["cx"], K["cy"] - K["fy"] * q[:, 1] / q[:, 2]
            got = np.array([u_.min() / W, v_.min() / H, u_.max() / W, v_.max() / H])
            err = np.array([x0, y0, x1, y1]) - got
            if best is None or np.abs(err).max() < best[0]:
                best = (np.abs(err).max(), c.copy(), s.copy())
            zc = float((c - pos) @ fwd)
            mx, my = W / K["fx"] * zc, H / K["fy"] * zc
            dw, dh = 0.7 * (err[2] - err[0]) * mx, 0.7 * (err[3] - err[1]) * my
            s = np.maximum(s + [dw, dh], 0.01)
            c = c + side * 0.7 * (err[0] + err[2]) / 2 * mx
            c[2] = s[1] / 2 if grounded else c[2] - 0.7 * (err[1] + err[3]) / 2 * my
        if best is not None:
            state.update(center=best[1].tolist(), size=[float(best[2][0]), depth, float(best[2][1])])
    return state, f, how


def _aabb(state):
    p = box_corners(state)
    return p.min(0), p.max(0)


def _iou3(a, b):
    (a0, a1), (b0, b1) = _aabb(a), _aabb(b)
    i = np.clip(np.minimum(a1, b1) - np.maximum(a0, b0), 0, None).prod()
    return float(i / max(1e-9, (a1 - a0).prod() + (b1 - b0).prod() - i))


def _iou2(a, b):
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    i = max(0, w) * max(0, h)
    return i / max(1e-9, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)


def apply_reply(plan, reply, max_new=6, max_overlap=0.5, next_plan=None):
    """-> (plan, report). The old plan comes back unchanged when the reply has no usable JSON."""
    plan = copy.deepcopy(parse_plan(plan))
    W, H = _size(plan)
    items, report, added = find_json(reply), [], []
    if items is None:
        report.append("The reply holds no JSON list of additions; nothing was written.")
        items = []
    ids = {str(b["id"]) for b in plan["boxes"]}
    for i, item in enumerate(items):
        name = f"item {i + 1}"
        try:
            if len(added) >= max_new:
                report.append(f"{len(items) - i} more left out: the limit is {max_new} new boxes.")
                break
            if not isinstance(item, dict):
                raise ValueError("is not an object")
            label = " ".join(re.sub(r"[\x00-\x1f<>]", " ", str(item.get("label") or "")).split())[:200]
            if not label:
                raise ValueError("has no label")
            name = f'"{label}"'
            if "rect" in item:
                state, f, how = lift(plan, item, W, H)
            else:
                state, f, how = {"center": _nums(item.get("center"), 3), "size": _nums(item.get("size"), 3),
                                 "yaw": float(item.get("yaw", 0) or 0)}, None, "given in 3D"
                if not math.isfinite(state["yaw"]):
                    raise ValueError("yaw is not finite")
            if not all(0.01 <= s <= 200 for s in state["size"]) or not all(abs(c) <= 1000 for c in state["center"]):
                raise ValueError(f"would be {', '.join(f'{s:.2f}' for s in state['size'])} m, which cannot be right")
            at = f if f is not None else 0
            for b in plan["boxes"]:
                if _iou3(state, box_state(b, at)) > max_overlap:
                    raise ValueError(f'is already known as "{b.get("label") or b["id"]}"')
            if f is not None:
                for _, known, box in visible_boxes(plan, f, W, H):
                    if _iou2(box, _nums(item["rect"], 4)) > max(max_overlap, 0.7):
                        raise ValueError(f'covers the same part of the picture as "{known}"')
            stem = re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")[:24] or "object"
            bid, k = stem, 2
            while bid in ids:
                bid, k = f"{stem}_{k}", k + 1
            color = str(item.get("color") or "")
            box = {"id": bid, "label": label, **{k_: [round(v, 4) for v in state[k_]] for k_ in ("center", "size")},
                   "yaw": round(state["yaw"], 3), "color": color if re.fullmatch(r"#[0-9a-fA-F]{6}", color) else "#808080"}
            trial = dict(plan, boxes=plan["boxes"] + [box])
            project_plan(_frozen(trial, at), W, H, occlusion=False)          # it must render before it is kept
            plan["boxes"].append(box)
            ids.add(bid)
            added.append(bid)
            report.append(f"Added {name}: {', '.join(f'{s:.2f}' for s in box['size'])} m at "
                          f"({', '.join(f'{c:.2f}' for c in box['center'])}), placed by {how}.")
        except (ValueError, TypeError, KeyError, OverflowError) as e:
            report.append(f"Skipped {name}: {e}.")
    if next_plan is not None:
        nxt = copy.deepcopy(parse_plan(next_plan))
        have = {str(b["id"]) for b in nxt["boxes"]}
        carried = [b for b in _frozen(plan, int(plan["frames"]) - 1)["boxes"] if str(b["id"]) not in have]
        nxt["boxes"] += carried                                             # moving boxes continue from where they stopped
        report.append(f"Carried {len(carried)} boxes into the next plan.")
        plan = nxt
    if not added and items:
        report.append("Nothing new was written.")
    elif not items and not report:
        report.append("The model found nothing new.")
    print(f"{LOG} {len(added)} boxes added, {len(plan['boxes'])} in the plan")
    return plan, "\n".join(report)
