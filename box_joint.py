"""
Door, lid and drawer joints for box-world plans.

RISE (arXiv 2612.38588) rebuilds a room as separate objects whose moving parts carry a joint: a type (revolute or prismatic),
an origin, an axis and a range. Its generation models are trained and are not here. What carries over is the description: a
revolute part turns rigidly about an axis through a pivot, x' = R(angle * u)(x - p) + p, and a prismatic part slides along an
axis. This module applies such a joint to a planner box and writes the motion as ordinary keyed boxes, so every node that
reads a BOX_PLAN sees the door open.

RISE finds the pivot by fitting two scans of the part. A planner box has known edges, so you name the hinge edge instead.
"front" is the box's own -y side, the side that faces the planner's default camera.
"""
import copy
import math

import numpy as np

from .jit_world import box_rotation, box_state, parse_plan

# name -> (pivot in half sizes, axis, sign that opens toward the front / up)
HINGES = {
    "door, hinge on its left": ((-1, 0, 0), (0, 0, 1), -1),
    "door, hinge on its right": ((1, 0, 0), (0, 0, 1), 1),
    "lid, hinge at the back": ((0, 1, -1), (1, 0, 0), -1),
    "oven door, hinge at the bottom": ((0, 0, -1), (1, 0, 0), 1),
    "flap, hinge at the top": ((0, 0, 1), (1, 0, 0), -1),
}
SLIDES = {
    "drawer, slides to the front": (0, -1, 0),
    "slides to the back": (0, 1, 0),
    "sliding door, to the left": (-1, 0, 0),
    "sliding door, to the right": (1, 0, 0),
    "slides up": (0, 0, 1),
    "slides down": (0, 0, -1),
}
JOINTS = tuple(HINGES) + tuple(SLIDES)


def euler(R):
    """Inverse of jit_world.box_rotation: R = Rz(yaw) Rx(pitch) Ry(roll), in degrees."""
    p = math.asin(max(-1.0, min(1.0, R[2, 1])))
    if abs(R[2, 1]) > 1 - 1e-9:
        return math.degrees(math.atan2(R[1, 0], R[0, 0])), math.degrees(p), 0.0
    return math.degrees(math.atan2(-R[0, 1], R[1, 1])), math.degrees(p), math.degrees(math.atan2(-R[2, 0], R[2, 2]))


def _turn(axis, deg):
    u, a = np.asarray(axis, float), math.radians(deg)
    K = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]])
    return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K


def opening(f, start, end, close_start, close_end):
    """How far open at frame f, 0 to 1, with a soft start and stop."""
    def ramp(a, b):
        u = min(1.0, max(0.0, (f - a) / max(b - a, 1e-9))) if b > a else float(f >= a)
        return 0.5 - 0.5 * math.cos(math.pi * u)
    o = ramp(start, end)
    return o * (1 - ramp(close_start, close_end)) if close_start >= 0 else o


def joint_transform(state, joint, amount):
    """World rotation M and translation t of the moving part: x' = M x + t."""
    R, c, h = box_rotation(state), np.asarray(state["center"], float), np.abs(np.asarray(state["size"], float)) / 2
    if joint in HINGES:
        piv, ax, sign = HINGES[joint]
        p, M = c + R @ (np.asarray(piv) * h), R @ _turn(ax, sign * amount) @ R.T
        return M, p - M @ p
    return np.eye(3), R @ (np.asarray(SLIDES[joint], float) * amount)


def bake(plan, box_id, joint, amount, start, end, close_start=-1, close_end=-1, attached=()):
    plan = copy.deepcopy(parse_plan(plan))
    ids = {b["id"]: b for b in plan["boxes"]}
    for i in (box_id, *attached):
        if i not in ids:
            raise ValueError(f"[BoxJoint] no box called '{i}'. The plan has: {', '.join(ids) or 'no boxes'}")
    if joint not in JOINTS:
        raise ValueError(f"[BoxJoint] unknown joint '{joint}'")
    T = int(plan["frames"])
    end = T - 1 if end < 0 else end
    close_end = T - 1 if close_start >= 0 and close_end < 0 else close_end
    moved = {i: [] for i in (box_id, *attached)}
    for f in range(T):
        s0, a = box_state(ids[box_id], f), opening(f, start, end, close_start, close_end)
        M, t = joint_transform(s0, joint, amount * a)
        for i in moved:
            s = box_state(ids[i], f)
            y, p, r = euler(M @ box_rotation(s))
            moved[i].append({"f": f, "center": [round(float(v), 5) for v in M @ np.asarray(s["center"], float) + t],
                             "size": list(s["size"]), "yaw": y, "pitch": p, "roll": r})
    for i, keys in moved.items():
        for n in ("yaw", "pitch", "roll"):                                    # keep angles continuous between frames
            v = np.degrees(np.unwrap(np.radians([k[n] for k in keys])))
            for k, x in zip(keys, v):
                k[n] = round(float(x), 4)
        keep = [k for j, k in enumerate(keys) if j in (0, T - 1) or _differs(keys[j - 1], k) or _differs(k, keys[j + 1])]
        b = ids[i]
        b.update(center=keys[0]["center"], size=keys[0]["size"], yaw=keys[0]["yaw"], pitch=keys[0]["pitch"], roll=keys[0]["roll"],
                 keys=keep, ease="linear")
    st = box_state(next(b for b in parse_plan(plan)["boxes"] if b["id"] == box_id), 0)
    unit = "degrees" if joint in HINGES else "m"
    kind = "revolute" if joint in HINGES else "prismatic"
    plan.setdefault("joints", []).append(dict(part=box_id, type=kind, joint=joint, range=[0, amount], unit=unit, frames=[start, end],
                                              close=[close_start, close_end] if close_start >= 0 else None, attached=list(attached), rest=st["center"]))
    return plan


def _differs(a, b):
    return any(abs(a[n] - b[n]) > 1e-4 for n in ("yaw", "pitch", "roll")) or max(abs(x - y) for x, y in zip(a["center"], b["center"])) > 1e-5
