# codeworld.py
#
# Code-world -> video diffusion concepts for the box-world planner (fanedit). Three papers from 16 Dec 2026 keep a
# film's world as an executable program and render coarse proxy videos that guide a video model. This module
# brings their training-free parts to the pack's BOX_PLAN (the same plan JiT-World, CSVR guides and SurfShot use):
#
#   * Box Actor Program (Agentic Programming of Articulated Motion, arXiv 2612.25288; WorldMax 2612.25832):
#     an articulated stand-in driven by a procedural motion program, baked into ordinary keyed boxes.
#       - 2612.25288 represents the actor as parts with parent-child pivots, writes the motion as code (walk cycles,
#         contact phases, scene-relative targets) and keeps the program as persistent state; edits change only the
#         affected motion, and "semantic sliders" expose motion parameters (amplitude, speed) for re-rendering
#         without an LLM. On H3 its articulated geometry beat tight per-frame boxes (visible-mask IoU 0.472 vs 0.329).
#       - WorldMax (Table 1) found that for root kinematics (depth recession, onset timing, crossings, camera travel)
#         a real-scale cylinder with a head sphere (L0) works as well as an articulated block figure (L2); limb
#         gestures need text either way. Both levels are offered ("L0 column + head", "L2 articulated").
#     The root trajectory comes from an existing box (the actor's stand-in): its keys give path and facing. The
#     motion programs here are our own simple procedural cycles (the paper's 114-entry motion library is not
#     public); every parameter is a widget, which is the paper's slider idea.
#   * Box World Shot Graph (WorldMax sec. 3.3): for every cut, the visible entities over the last second before
#     and the first second after (M = 5 samples each, kept if visible in >= 20 % of samples) give a
#     prominence-weighted Jaccard overlap O(b). O <= tau_par (0.20): the next shot can be generated in parallel;
#     tau_par < O < tau_ser (0.60): "anchor" cut, give it the previous shot's last frame as an appearance reference
#     only; O >= tau_ser: "serial" cut, its opening frame continues the previous last frame. Waves follow eq. (8).
#     The paper's prominence weight w(e) is only described (increases with the entity's max screen coverage,
#     category order chr > prop > str > loc); ours is w = prio(cat) * (0.05 + coverage), prio 8/4/2/1.
#     Visibility: an entity is visible in a sample when the occlusion-aware box raster shows any of its pixels
#     (the paper ray-casts camera-to-box); coverage is its visible 2D box area over the frame.
#   * Scale Lock Reference (WorldMax sec. 3.2): a repainted reference frame drifts toward portrait proportions
#     (up to 2.8x the proxy height), which made 34.7 % of the paper's clips diverge. The lock accepts a reference
#     when the subject's height ratio to its proxy box is within [0.98, 1.10] and the foot contact lines up within
#     3 % of the frame height; the paper repaints until it passes, this node rescales and shifts the picture
#     about the foot point instead (deterministic, no image model), or just reports.
# AuraWorld (2612.26709) trains a per-world renderer adapter in agent-reviewed rounds; the training part is out of
# scope for a training-free pack. Its review rubric (camera/event order, layout and state, appearance and identity,
# subject motion) is used by the shot graph's report as a checklist line.

import json
import math
import re

import numpy as np
import torch

from .jit_world import box_state, parse_plan, plan_camera, project_plan

LOG = "[CodeWorld]"
MOTIONS = ("walk", "run", "idle", "wave", "jump", "sit")
BODIES = ("biped (person)", "quadruped (dog, horse)")
DETAIL = ("L2 articulated", "L0 column + head")

# biped proportions as fractions of the stand-in box height (ours, close to common figure-drawing ratios)
_B = dict(hip=0.53, shoulder=0.82, head_c=0.935, head=0.13, thigh=0.255, shin=0.255, upper_arm=0.18, forearm=0.17,
          torso_w=0.62, limb_w=0.16, arm_w=0.13, hip_off=0.22, shoulder_off=0.46)


def _num(x, default=0.0):
    try:
        return float(x)
    except Exception:  # noqa: BLE001
        return default


def _rot(yaw, pitch=0.0, roll=0.0):
    y, p, r = math.radians(yaw), math.radians(pitch), math.radians(roll)
    Rz = np.array([[math.cos(y), -math.sin(y), 0], [math.sin(y), math.cos(y), 0], [0, 0, 1.0]])
    Rx = np.array([[1.0, 0, 0], [0, math.cos(p), -math.sin(p)], [0, math.sin(p), math.cos(p)]])
    Ry = np.array([[math.cos(r), 0, math.sin(r)], [0, 1.0, 0], [-math.sin(r), 0, math.cos(r)]])
    return Rz @ Rx @ Ry


# --------------------------------------------------------------------------------------------- actor program

class _Pose:
    """Per-frame joint angles (degrees) and root offsets for one motion program."""

    def __init__(self, **kw):
        self.__dict__.update(dict(hip_l=0.0, hip_r=0.0, knee_l=0.0, knee_r=0.0, sh_l=0.0, sh_r=0.0, el_l=0.0,
                                  el_r=0.0, arm_out_l=0.0, arm_out_r=0.0, lean=0.0, bob=0.0, head=0.0))
        self.__dict__.update(kw)


def biped_pose(motion, t, phase, u, p):
    """t: seconds since motion start, phase: gait phase (rad), u: 0..1 progress in the motion window."""
    A, K, S, Bz = p["stride_deg"], p["knee_deg"], p["arm_swing_deg"], p["bounce"]
    if motion in ("walk", "run"):
        run = motion == "run"
        s = math.sin(phase)
        return _Pose(hip_l=A * s, hip_r=-A * s,
                     knee_l=K * max(0.0, -math.sin(phase - 0.5)) + (10 if run else 4),
                     knee_r=K * max(0.0, math.sin(phase - 0.5)) + (10 if run else 4),
                     sh_l=-S * s, sh_r=S * s, el_l=(70 if run else 15), el_r=(70 if run else 15),
                     lean=p["lean_deg"] + (8 if run else 0), bob=Bz * (0.5 - 0.5 * math.cos(2 * phase)))
    if motion == "idle":
        b = math.sin(2 * math.pi * 0.25 * t)
        return _Pose(sh_l=2 * b, sh_r=-2 * b, el_l=8, el_r=8, bob=0.25 * Bz * b, arm_out_l=4, arm_out_r=4)
    if motion == "wave":
        w = math.sin(2 * math.pi * p["cadence"] * t)
        raise_ = min(1.0, t / 0.4)
        return _Pose(sh_r=0.0, arm_out_r=raise_ * 150.0, el_r=raise_ * (20 + 25 * w), sh_l=0, el_l=10, arm_out_l=4)
    if motion == "jump":
        # crouch (0-0.25), flight (0.25-0.75, parabola), land (0.75-1)
        if u < 0.25:
            c = u / 0.25
            return _Pose(hip_l=40 * c, hip_r=40 * c, knee_l=80 * c, knee_r=80 * c, sh_l=-30 * c, sh_r=-30 * c,
                         bob=-0.12 * c * p["height"], lean=10 * c)
        if u < 0.75:
            f = (u - 0.25) / 0.5
            return _Pose(hip_l=10, hip_r=10, knee_l=20, knee_r=20, sh_l=150 * math.sin(math.pi * f),
                         sh_r=150 * math.sin(math.pi * f), bob=4 * p["jump_m"] * f * (1 - f))
        c = 1 - (u - 0.75) / 0.25
        return _Pose(hip_l=35 * c, hip_r=35 * c, knee_l=70 * c, knee_r=70 * c, bob=-0.1 * c * p["height"])
    if motion == "sit":
        c = min(1.0, u / 0.35) if p["sit_ramp"] else 1.0
        return _Pose(hip_l=90 * c, hip_r=90 * c, knee_l=90 * c, knee_r=90 * c, sh_l=20 * c, sh_r=20 * c, el_l=40 * c,
                     el_r=40 * c, bob=-c * (_B["hip"] - _B["shin"] - 0.02) * p["height"] * 0.55)
    return _Pose()


def _segment(pivot, yaw, pitch, length, width, depth, roll=0.0):
    """Box hanging from `pivot` along -z of R(yaw, pitch, roll)."""
    R = _rot(yaw, pitch, roll)
    d = R @ np.array([0.0, 0.0, -1.0])
    c = pivot + d * length / 2.0
    return dict(center=[float(v) for v in c], size=[float(width), float(depth), float(length)],
                yaw=float(yaw), pitch=float(pitch), roll=float(roll)), pivot + d * length


def biped_parts(root, yaw, H, Wd, pose, detail):
    """root: ground point under the pelvis. Returns {part: box_state}."""
    fwd_lean = pose.lean
    up = np.array([0.0, 0.0, 1.0])
    hip_c = root + up * (_B["hip"] * H + pose.bob)
    parts = {}
    if detail.startswith("L0"):
        col_h = _B["head_c"] * H - _B["head"] * H / 2
        c = root + up * (col_h / 2 + pose.bob)
        parts["body"] = dict(center=c.tolist(), size=[Wd * 0.7, Wd * 0.7, col_h], yaw=yaw, pitch=0.0, roll=0.0)
        hc = root + up * (_B["head_c"] * H + pose.bob)
        parts["head"] = dict(center=hc.tolist(), size=[_B["head"] * H] * 3, yaw=yaw, pitch=0.0, roll=0.0)
        return parts
    R = _rot(yaw, fwd_lean)
    torso_len = (_B["shoulder"] - _B["hip"]) * H
    tw = _B["torso_w"] * Wd
    sh_c = hip_c + R @ np.array([0, 0, torso_len])
    parts["torso"] = dict(center=((hip_c + sh_c) / 2).tolist(), size=[tw, tw * 0.55, torso_len], yaw=yaw,
                          pitch=fwd_lean, roll=0.0)
    neck = sh_c + R @ np.array([0, 0, (_B["head_c"] - _B["shoulder"]) * H])
    parts["head"] = dict(center=neck.tolist(), size=[_B["head"] * H * 0.85, _B["head"] * H, _B["head"] * H],
                         yaw=yaw + pose.head, pitch=fwd_lean, roll=0.0)
    Ryaw = _rot(yaw)
    lw, aw = _B["limb_w"] * Wd, _B["arm_w"] * Wd
    for side, sgn in (("l", -1.0), ("r", 1.0)):
        hip = hip_c + Ryaw @ np.array([sgn * _B["hip_off"] * Wd, 0, 0])
        th = getattr(pose, "hip_" + side)
        kn = getattr(pose, "knee_" + side)
        parts["thigh_" + side], knee = _segment(hip, yaw, th, _B["thigh"] * H, lw, lw)
        parts["shin_" + side], ankle = _segment(knee, yaw, th - kn, _B["shin"] * H, lw * 0.85, lw * 0.85)
        foot_c = ankle + Ryaw @ np.array([0, 0.35 * _B["head"] * H, 0]) + up * 0.02 * H
        parts["foot_" + side] = dict(center=foot_c.tolist(), size=[lw * 0.9, _B["head"] * H * 1.1, 0.04 * H],
                                     yaw=yaw, pitch=0.0, roll=0.0)
        sh = sh_c + R @ np.array([sgn * _B["shoulder_off"] * Wd, 0, -0.02 * H])
        s_ang = getattr(pose, "sh_" + side)
        out = getattr(pose, "arm_out_" + side)
        parts["upper_arm_" + side], elbow = _segment(sh, yaw, s_ang, _B["upper_arm"] * H, aw, aw, roll=-sgn * out)
        parts["forearm_" + side], _ = _segment(elbow, yaw, s_ang + getattr(pose, "el_" + side), _B["forearm"] * H,
                                               aw * 0.85, aw * 0.85, roll=-sgn * out)
    return parts


def quadruped_parts(root, yaw, H, L, Wd, phase, motion, p, detail):
    """root: ground point under the body centre; H = height at the shoulder box top; L = body length."""
    up = np.array([0.0, 0.0, 1.0])
    Ryaw = _rot(yaw)
    gait = motion in ("walk", "run")
    A = p["stride_deg"] * (1.3 if motion == "run" else 1.0) if gait else 0.0
    bob = p["bounce"] * (0.5 - 0.5 * math.cos(2 * phase)) if gait else 0.0
    leg = 0.55 * H
    body_h = 0.35 * H
    bc = root + up * (leg + body_h / 2 + bob)
    parts = {}
    if detail.startswith("L0"):
        parts["body"] = dict(center=(root + up * (0.5 * (leg + body_h) + bob)).tolist(), size=[Wd, L, leg + body_h],
                             yaw=yaw, pitch=0.0, roll=0.0)
        hc = bc + Ryaw @ np.array([0, 0.55 * L, 0.25 * H])
        parts["head"] = dict(center=hc.tolist(), size=[0.25 * H] * 3, yaw=yaw, pitch=0.0, roll=0.0)
        return parts
    parts["body"] = dict(center=bc.tolist(), size=[Wd, L, body_h], yaw=yaw, pitch=0.0, roll=0.0)
    hc = bc + Ryaw @ np.array([0, 0.58 * L, 0.3 * H])
    parts["head"] = dict(center=hc.tolist(), size=[0.22 * H, 0.32 * H, 0.22 * H], yaw=yaw, pitch=0.0, roll=0.0)
    lw = 0.13 * H
    # diagonal gait (walk / trot): front-left with back-right
    legs = (("front_l", 0.4, -1, 0.0), ("front_r", 0.4, 1, math.pi), ("back_l", -0.4, -1, math.pi),
            ("back_r", -0.4, 1, 0.0))
    for name, fy, sgn, ph in legs:
        hip = bc + Ryaw @ np.array([sgn * 0.35 * Wd, fy * L, -body_h / 2])
        ang = A * math.sin(phase + ph)
        if motion == "sit" and name.startswith("back"):
            ang = 70.0
        parts["leg_" + name], _ = _segment(hip, yaw, ang, leg, lw, lw)
    return parts


def bake_actor(plan, actor_id, body, motion, detail, start_frame, end_frame, cadence, stride_deg, knee_deg,
               arm_swing_deg, bounce, lean_deg, jump_m, face_motion, hide_stand_in, prefix=""):
    plan = parse_plan(plan)
    plan = json.loads(json.dumps(plan))           # deep copy
    boxes = plan["boxes"]
    src = next((b for b in boxes if b.get("id") == actor_id), None)
    if src is None:
        ids = ", ".join(b.get("id", "?") for b in boxes) or "none"
        raise ValueError(f"{LOG} no box '{actor_id}' in the plan (boxes: {ids}).")
    frames = int(plan["frames"])
    fps = float(plan.get("fps", 24))
    a = max(0, int(start_frame))
    b = frames - 1 if end_frame < 0 else min(frames - 1, int(end_frame))
    pref = prefix or (actor_id + "_")
    states = [box_state(src, f) for f in range(frames)]
    H = abs(states[0]["size"][2])
    Wd = abs(states[0]["size"][0])
    Ld = abs(states[0]["size"][1])
    # facing: the stand-in's yaw, or its direction of travel (smoothed)
    yaws = []
    for f, st in enumerate(states):
        y = st.get("yaw", 0.0)
        if face_motion:
            f0, f1 = max(0, f - 2), min(frames - 1, f + 2)
            d = np.array(states[f1]["center"][:2]) - np.array(states[f0]["center"][:2])
            if np.linalg.norm(d) > 1e-4 * max(f1 - f0, 1):
                # yaw 0 faces +y; positive yaw turns toward +x  ->  yaw = atan2(dx, dy)... in the box convention a
                # box's +y axis rotated by yaw is (-sin, cos): facing direction d -> yaw = atan2(-dx, dy)
                y = math.degrees(math.atan2(-d[0], d[1]))
        yaws.append(y)
    # gait phase from cadence or from distance travelled (auto)
    leg_len = (_B["thigh"] + _B["shin"]) * H if body.startswith("biped") else 0.55 * H
    stride_len = max(2 * leg_len * math.sin(math.radians(max(stride_deg, 1.0))), 1e-3)
    phase, ph = [], 0.0
    for f in range(frames):
        if f > 0:
            if cadence > 0:
                ph += 2 * math.pi * cadence / 2.0 / fps          # cadence = steps / s; one cycle = two steps
            else:
                dist = float(np.linalg.norm(np.array(states[f]["center"][:2]) - np.array(states[f - 1]["center"][:2])))
                ph += 2 * math.pi * dist / (2 * stride_len)
        phase.append(ph)
    p = dict(stride_deg=stride_deg, knee_deg=knee_deg, arm_swing_deg=arm_swing_deg, bounce=bounce, lean_deg=lean_deg,
             cadence=max(cadence, 1.5), height=H, jump_m=jump_m, sit_ramp=True)
    keys = {}
    for f in range(frames):
        st = states[f]
        root = np.array(st["center"], dtype=np.float64) - np.array([0, 0, H / 2.0])
        m = motion if a <= f <= b else "idle"
        u = (f - a) / max(b - a, 1) if a <= f <= b else (0.0 if f < a else 1.0)
        if motion == "sit" and f > b:
            m, u = "sit", 1.0
        t = (f - a) / fps
        if body.startswith("biped"):
            parts = biped_parts(root, yaws[f], H, Wd, biped_pose(m, t, phase[f], u, p), detail)
        else:
            parts = quadruped_parts(root, yaws[f], H, Ld, Wd, phase[f], m, p, detail)
        for name, s in parts.items():
            keys.setdefault(name, []).append(dict(f=f, center=[round(v, 5) for v in s["center"]],
                                                  size=[round(v, 5) for v in s["size"]], yaw=round(s["yaw"], 3),
                                                  pitch=round(s.get("pitch", 0.0), 3), roll=round(s.get("roll", 0.0), 3)))
    taken = {bb.get("id") for bb in boxes}
    color = src.get("color", "#d9a6a1")
    label = src.get("label") or actor_id
    added = []
    for name, ks in keys.items():
        bid = pref + name
        while bid in taken:
            bid += "_"
        taken.add(bid)
        k0 = ks[0]
        boxes.append(dict(id=bid, label=f"{label} {name.replace('_', ' ')}", color=color, center=k0["center"],
                          size=k0["size"], yaw=k0["yaw"], pitch=k0["pitch"], roll=k0["roll"], keys=ks,
                          category=src.get("category", "chr"), actor=actor_id, part=name))
        added.append(bid)
    if hide_stand_in:
        src["hidden"] = True
    plan.setdefault("programs", []).append(dict(kind="box_actor", actor=actor_id, body=body, motion=motion,
                                                detail=detail, frames=[a, b], cadence=cadence, stride_deg=stride_deg,
                                                knee_deg=knee_deg, arm_swing_deg=arm_swing_deg, bounce=bounce,
                                                lean_deg=lean_deg, jump_m=jump_m, parts=added))
    return plan, added


# --------------------------------------------------------------------------------------------- shot graph

_CAT = [("chr", r"\b(person|people|man|woman|men|women|boy|girl|child|kid|actor|character|hero|villain|dancer|"
                r"fighter|dog|cat|horse|bird|animal|creature|robot|body|head|torso|arm|leg|hand)\b"),
        ("str", r"\b(wall|floor|ceiling|door|doorframe|window|stairs?|staircase|column|pillar|beam|building|house|"
                r"roof|bridge|fence|arch)\b"),
        ("loc", r"\b(ground|terrain|room|sky|street|road|location|field|landscape|backdrop|set)\b")]
PRIO = {"chr": 8.0, "prop": 4.0, "str": 2.0, "loc": 1.0}


def category(box):
    c = str(box.get("category") or "").lower()
    if c in PRIO:
        return c
    text = f"{box.get('label') or ''} {box.get('id') or ''}".lower().replace("_", " ")
    for cat, rx in _CAT:
        if re.search(rx, text):
            return cat
    return "prop"


def auto_cuts(plan):
    """Camera keys one frame apart mark a hard cut (the planner's convention for a jump)."""
    ks = sorted(plan["camera"]["keys"], key=lambda k: k["f"])
    return sorted({int(b["f"]) for a, b in zip(ks, ks[1:]) if int(b["f"]) - int(a["f"]) == 1 or b.get("cut")})


def parse_cuts(text, plan):
    t = (text or "").strip().lower()
    if t in ("", "auto"):
        return auto_cuts(plan)
    out = []
    for p in re.split(r"[,\s]+", t):
        if p:
            out.append(int(p))
    return sorted({c for c in out if 0 < c < int(plan["frames"])})


def shot_graph(plan, cuts_text="auto", tau_par=0.20, tau_ser=0.60, samples=5, min_visible=0.20, width=832,
               height=480):
    plan = parse_plan(plan)
    frames, fps = int(plan["frames"]), float(plan.get("fps", 24))
    cuts = parse_cuts(cuts_text, plan)
    bounds = [0] + cuts + [frames]
    shots = [(bounds[i], bounds[i + 1] - 1) for i in range(len(bounds) - 1)]
    ann, _, _ = project_plan(plan, width, height, occlusion=True)
    # an actor's baked parts count as one entity (its stand-in's id, label and category)
    by_id = {b["id"]: b for b in plan["boxes"]}
    ent = {b["id"]: (b.get("actor") or b["id"]) for b in plan["boxes"]}
    cats = {e: category(by_id.get(e, {"label": e})) for e in set(ent.values())}
    label = {e: (by_id.get(e, {}).get("label") or e) for e in set(ent.values())}

    def boundary_set(f_from, f_to):
        idx = sorted({int(round(v)) for v in np.linspace(f_from, f_to, samples)})
        seen_f, cover, acc = {}, {}, set()
        for f in idx:
            for o in ann["frames"][f]["objects"]:
                x0, y0, x1, y1 = o["xyxy"]
                cov = max(0.0, x1 - x0) * max(0.0, y1 - y0)
                if o.get("visible_pixels", 1) <= 0 or cov <= 0:
                    continue
                e = ent.get(o["track_id"], o["track_id"])
                seen_f.setdefault(e, set()).add(f)
                cover[e] = cover.get(e, 0.0) + cov if (e, f) in acc else max(cover.get(e, 0.0), cov)
                acc.add((e, f))
        keep = {e for e, fs in seen_f.items() if len(fs) / len(idx) >= min_visible}
        return keep, cover

    second = max(1, int(round(fps)))
    out_cuts, waves = [], [0]
    for k in range(1, len(shots)):
        (pa, pb), (na, nb) = shots[k - 1], shots[k]
        before, cb = boundary_set(max(pa, pb - second + 1), pb)
        after, ca = boundary_set(na, min(nb, na + second - 1))
        w = lambda e: PRIO[cats.get(e, "prop")] * (0.05 + max(cb.get(e, 0.0), ca.get(e, 0.0)))
        union = before | after
        inter = before & after
        O = (sum(w(e) for e in inter) / sum(w(e) for e in union)) if union else 0.0
        mode = "parallel" if O <= tau_par else ("serial" if O >= tau_ser else "anchor")
        waves.append(waves[-1] + 1 if O > tau_par else 0)
        out_cuts.append(dict(frame=bounds[k], overlap=round(O, 3), mode=mode, shared=sorted(label[e] for e in inter),
                             before=sorted(label[e] for e in before), after=sorted(label[e] for e in after)))
    shot_rows = []
    for i, (a, b) in enumerate(shots):
        prompt = ""
        if i > 0:
            m = out_cuts[i - 1]["mode"]
            if m == "serial":
                prompt = ("The opening frame continues directly from the reference frame (the previous shot's last "
                          "frame); keep the same characters, costumes and set.")
            elif m == "anchor":
                prompt = ("Use the reference frame only for the appearance of the characters, costumes and set; keep "
                          "this shot's own framing, camera and motion.")
        shot_rows.append(dict(shot=i + 1, frames=[a, b], seconds=[round(a / fps, 3), round((b + 1) / fps, 3)],
                              wave=waves[i], depends_on=(i if i > 0 and out_cuts[i - 1]["mode"] != "parallel" else None),
                              reference_wording=prompt))
    sched = dict(cuts=out_cuts, shots=shot_rows, tau_par=tau_par, tau_ser=tau_ser,
                 waves=max(waves) + 1 if waves else 1)
    lines = [f"{LOG} shot graph: {len(shots)} shot(s), {len(cuts)} cut(s), {sched['waves']} generation wave(s)"]
    for i, s in enumerate(shot_rows):
        dep = f", after shot {s['depends_on']} ({out_cuts[i - 1]['mode']})" if s["depends_on"] else ""
        lines.append(f"  shot {s['shot']}: frames {s['frames'][0]}-{s['frames'][1]}, wave {s['wave']}{dep}")
    for c in out_cuts:
        lines.append(f"  cut @ {c['frame']}: overlap {c['overlap']:.2f} -> {c['mode']}; shared: "
                     f"{', '.join(c['shared']) or 'nothing'}")
    lines.append("  Review each shot against its proxy for: camera and event order; layout, count and state; "
                 "appearance and identity; subject motion and scale (AuraWorld's rubric).")
    return sched, "\n".join(lines)


# --------------------------------------------------------------------------------------------- scale lock

def _mask_bbox(m):
    ys, xs = torch.nonzero(m > 0.5, as_tuple=True)
    if ys.numel() == 0:
        return None
    return float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)


def proxy_bbox(plan, box_id, W, H, frame=0):
    plan = parse_plan(plan)
    ids = [b["id"] for b in plan["boxes"]]
    sub = dict(plan)
    # the stand-in and its baked parts (actor programs) together make the subject's proxy
    members = [b for b in plan["boxes"] if b["id"] == box_id or b.get("actor") == box_id]
    if not members:
        raise ValueError(f"{LOG} no box '{box_id}' in the plan (boxes: {', '.join(ids)}).")
    sub["boxes"] = [dict(b, hidden=False) if b in members else b for b in plan["boxes"]]
    sub["frames"] = frame + 1
    ann, _, _ = project_plan(sub, W, H, occlusion=False)
    objs = [o for o in ann["frames"][frame]["objects"] if o["track_id"] in {m["id"] for m in members}]
    if not objs:
        raise ValueError(f"{LOG} box '{box_id}' is not in view at frame {frame}.")
    x0 = min(o["xyxy"][0] for o in objs) * (W - 1)
    y0 = min(o["xyxy"][1] for o in objs) * (H - 1)
    x1 = max(o["xyxy"][2] for o in objs) * (W - 1)
    y1 = max(o["xyxy"][3] for o in objs) * (H - 1)
    return x0, y0, x1, y1


def scale_lock(image, subject_mask, proxy_box, lo=0.98, hi=1.10, foot_tol=0.03, target_ratio=1.0, apply=True):
    """image [B,H,W,C], subject_mask [H',W'] or [B,H',W'], proxy_box (x0,y0,x1,y1) in pixels of image size."""
    img = image[:1]
    H, W = img.shape[1], img.shape[2]
    m = subject_mask[0] if subject_mask.ndim == 3 else subject_mask
    if m.shape != (H, W):
        m = torch.nn.functional.interpolate(m[None, None].float(), size=(H, W), mode="nearest")[0, 0]
    bb = _mask_bbox(m)
    if bb is None:
        raise ValueError(f"{LOG} the subject mask is empty.")
    sx0, sy0, sx1, sy1 = bb
    px0, py0, px1, py1 = proxy_box
    h_img, h_px = sy1 - sy0, max(py1 - py0, 1e-6)
    ratio = h_img / h_px
    foot = (sy1 - py1) / H
    passed = lo <= ratio <= hi and abs(foot) <= foot_tol
    rep = (f"subject height {h_img:.0f}px vs proxy {h_px:.0f}px -> ratio {ratio:.3f} (band {lo:.2f}-{hi:.2f}); "
           f"foot offset {foot * 100:+.1f}% of the frame height (tolerance {foot_tol * 100:.0f}%) -> "
           f"{'PASS' if passed else 'FAIL'}")
    if passed or not apply:
        return img, m[None], ratio, foot, passed, rep
    s = target_ratio / ratio                                  # scale about the subject's foot point
    fx, fy = (sx0 + sx1) / 2.0, sy1
    tx, ty = (px0 + px1) / 2.0, py1                           # proxy foot point
    # output pixel (u, v) samples input at ((u - tx) / s + fx, (v - ty) / s + fy)
    us = torch.arange(W, dtype=torch.float32)
    vs = torch.arange(H, dtype=torch.float32)
    gx = ((us - tx) / s + fx) / (W - 1) * 2 - 1
    gy = ((vs - ty) / s + fy) / (H - 1) * 2 - 1
    grid = torch.stack(torch.meshgrid(gy, gx, indexing="ij")[::-1], dim=-1)[None]
    out = torch.nn.functional.grid_sample(img.movedim(-1, 1).float(), grid, mode="bilinear", padding_mode="border",
                                          align_corners=True).movedim(1, -1)
    mo = torch.nn.functional.grid_sample(m[None, None].float(), grid, mode="nearest", padding_mode="zeros",
                                         align_corners=True)[0]
    bb2 = _mask_bbox(mo[0])
    if bb2 is not None:
        r2 = (bb2[3] - bb2[1]) / h_px
        f2 = (bb2[3] - py1) / H
        ok2 = lo <= r2 <= hi and abs(f2) <= foot_tol
        rep += f"\n  locked: scaled x{s:.3f} about the foot point -> ratio {r2:.3f}, foot {f2 * 100:+.1f}% -> " \
               f"{'PASS' if ok2 else 'FAIL'}"
        passed = ok2
    return out.clamp(0, 1), mo, ratio, foot, passed, rep
