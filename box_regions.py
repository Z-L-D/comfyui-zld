# Box World Regions: the Box World planner's boxes drive per-box LoRAs and captions on MOSS-Image and Krea 2.
#
# Engine: Stagehand (Asaghon/ComfyUI-Stagehand, MIT, vendored in ./stagehand). A LoRA is applied per token, only to
# the image tokens under its box and the prompt tokens of that box's caption, so the model still runs once per step;
# `separation` keeps one box's tokens from reading another box's caption; `follow_bodies` segments people in the x0
# preview a few steps in and swaps the boxes for body masks. MOSS-Image reads the boxes as its layout JSON; Krea 2
# cannot, so the captions are written in words and held in their boxes for the first `placement` share of steps.
#
# What this file adds: the boxes come from a BOX_PLAN (3D boxes + camera) at one frame, projected through the plan's
# camera (visible extent when occlusion is on), ordered back to front by distance. Per-box kind / caption / LoRAs
# come from the planner's box fields ("kind", "caption", "text", "loras": [{name, strength}]) or from the node's
# box_loras text, which wins.

import importlib.util
import logging
import math
import re

import numpy as np
import torch

from .stagehand import layout as L

TAG = "[BoxRegions]"
PERSON_WORDS = re.compile(r"\b(person|man|woman|men|women|boy|girl|child|kid|people|character|actor|guy|lady|he|she)\b", re.I)


def parse_box_loras(text):
    """Lines 'id_or_label: lora.safetensors:0.8, other.safetensors' and 'scene: ...' -> {key: [(name, strength)]}.
    Keys are matched case-insensitively against box id, then label."""
    out = {}
    for line in (text or "").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or ":" not in line:
            continue
        key, rest = line.split(":", 1)
        items = []
        for part in rest.split(","):
            part = part.strip()
            if not part:
                continue
            m = re.match(r"^(.*?)(?::\s*(-?[0-9.]+))?$", part)
            name, s = m.group(1).strip(), m.group(2)
            if name:
                items.append((name, float(s) if s else 1.0))
        out[key.strip().lower()] = items
    return out


def _kind(box):
    k = box.get("kind")
    if k in L.KINDS:
        return k
    return "character" if PERSON_WORDS.search(f"{box.get('label', '')} {box.get('id', '')}") else "object"


def plan_layout(plan, frame, width, height, occlusion=True, box_loras="", scene_scope="everywhere", only_ids=""):
    """Returns (stagehand Layout, [box ids in layout order], report lines)."""
    from .jit_world import parse_plan, project_plan, plan_camera, camera_basis, box_state
    plan = parse_plan(plan)
    frame = int(min(max(frame, 0), int(plan["frames"]) - 1))
    sub = dict(plan, frames=frame + 1)
    ann, _, _ = project_plan(sub, width, height, occlusion)
    objs = {o["track_id"]: o for o in ann["frames"][frame]["objects"]}
    cam = plan_camera(plan, frame)
    pos = np.asarray(cam["position"], dtype=np.float64)
    _, _, fwd = camera_basis(cam["yaw"], cam["pitch"])
    overrides = parse_box_loras(box_loras)
    wanted = {s.strip().lower() for s in (only_ids or "").split(",") if s.strip()}
    rows, rep = [], []
    for b in plan["boxes"]:
        if b.get("hidden") or b["id"] not in objs:
            continue
        if wanted and b["id"].lower() not in wanted:
            continue
        st = box_state(b, frame)
        depth = float(np.dot(np.asarray(st["center"], dtype=np.float64) - pos, fwd))
        x0, y0, x1, y1 = objs[b["id"]]["xyxy"]
        loras = overrides.get(str(b["id"]).lower())
        if loras is None and b.get("label"):
            loras = overrides.get(str(b["label"]).lower())
        if loras is None:
            loras = [(d.get("name"), float(d.get("strength", 1.0))) for d in (b.get("loras") or [])
                     if isinstance(d, dict) and d.get("name") and d.get("on", True) is not False]
        lo = [L.Lora(n, s) for n, s in loras if n and n != "None" and s != 0]
        caption = str(b.get("caption") or b.get("label") or "").strip()
        kind = _kind(b)
        box = L.Box(kind, caption, str(b.get("text", "")), tuple(float(v) for v in (x0, y0, x1, y1)), lo, b["id"], 0)
        rows.append((depth, box))
    rows.sort(key=lambda r: -r[0])     # back to front
    boxes = []
    for n, (depth, box) in enumerate(rows, 1):
        box.number = n
        boxes.append(box)
        rep.append(f"{n}. {box.id} [{box.kind}] depth {depth:.1f} m rect "
                   f"{tuple(round(v, 3) for v in box.rect)} loras {[(l.name, l.strength) for l in box.loras]}")
    scene_l = [L.Lora(n, s) for n, s in overrides.get("scene", []) if n and s != 0]
    lay = L.Layout(boxes, scene_l, "outside" if scene_scope == "outside" else "everywhere", {})
    return lay, [b.id for b in boxes], rep


def _byte_lengths(clip, tokens):
    wrapper = clip.tokenizer
    inner = getattr(getattr(wrapper, getattr(wrapper, "clip", ""), None), "tokenizer", None)
    first = next(iter(tokens.values()))[0][0][0]
    if inner is None or inner.convert_ids_to_tokens(first) != "<|im_start|>":
        raise ValueError(f"{TAG} the text encoder does not fit: MOSS-Image needs Qwen3.5 9B loaded as type moss_image, "
                         "Krea 2 needs Qwen3-VL 4B loaded as type krea2.")
    special = set(inner.all_special_tokens) | set(inner.get_added_vocab())
    lengths = []
    for entry in next(iter(tokens.values()))[0]:
        if not isinstance(entry[0], int):
            lengths.append(0)
            continue
        piece = inner.convert_ids_to_tokens(entry[0])
        lengths.append(len(piece.encode("utf-8")) if piece in special else len(piece))
    return lengths


def encode(clip, prompt, spans=None, scene=None):
    """Stagehand's encoder step: text spans of each box -> token ranges carried on the conditioning."""
    import node_helpers
    from .stagehand.regions import KEY
    tokens = clip.tokenize(prompt)
    cond = clip.encode_from_tokens_scheduled(tokens)
    if spans is None:
        return cond
    lengths = _byte_lengths(clip, tokens)
    template = getattr(clip.tokenizer, "llama_template", "<|im_start|>user\n{}")
    head = len(template.split("{}")[0].encode("utf-8"))
    ranges = L.token_ranges(lengths, head, list(spans) + [scene])
    cut = len(lengths) - cond[0][0].shape[1]
    ranges = tuple((max(a - cut, 0), max(b - cut, 0)) for a, b in ranges)
    return node_helpers.conditioning_set_values(cond, {KEY: (ranges[:-1], ranges[-1])})


def family_of(model):
    import comfy.model_base as mb
    from .stagehand import families
    if hasattr(mb, "MOSSImage") and isinstance(model.model, mb.MOSSImage):
        return families.Moss
    if hasattr(mb, "Krea2") and isinstance(model.model, mb.Krea2):
        return families.Krea2
    raise ValueError(f"{TAG} needs a MOSS-Image or Krea 2 model, got {type(model.model).__name__}")


def prepare(model, layout, width, height, separation, softness, follow_bodies, scan_step, draft, segmenter,
            placement=0.0, plan_steps=0):
    """Stagehand's _prepare without the canvas: loads the box LoRAs as token-limited adapters and patches the model."""
    from .stagehand import bodies, lora_store
    from .stagehand.regions import Regions, Source, patch
    fam = family_of(model)
    people = [b for b in layout.boxes if b.kind == "character"]
    follow = follow_bodies and people and (len(people) > 1 or any(b.loras for b in layout.boxes) or layout.scene_scope == "outside")
    detect = bodies.yolo
    if follow and segmenter == bodies.SAM:
        path = bodies.find_sam()
        if path is None:
            raise ValueError(f"{TAG} no SAM 3.1 checkpoint in models/checkpoints; put one there or use YOLO")
        detect = bodies.Sam(path)
    elif follow and importlib.util.find_spec("ultralytics") is None:
        logging.warning(f"{TAG} follow_bodies with YOLO needs the ultralytics package (pip install ultralytics); "
                        "following the boxes instead")
        follow = False
    elif follow and bodies.find_detector() is None:
        logging.warning(f"{TAG} follow_bodies needs a person segmentation model (e.g. person_yolov8m-seg.pt) in "
                        "models/ultralytics/segm; following the boxes instead")
        follow = False
    wanted = [(None, l) for l in layout.scene_loras] + [(i, l) for i, b in enumerate(layout.boxes) for l in b.loras]
    patchers = lora_store.load(list(dict.fromkeys(l.name for _, l in wanted)), model, fam) if wanted else {}
    sources = [Source(i, patchers[l.name], l.strength) for i, l in wanted]
    patched = patch(model, Regions(layout, width, height, sources, separation, softness, scan_step if follow else 0,
                                   None, fam, placement, plan_steps, detect, draft))
    masks = [L.box_coverage(b, width, height, height, width) for b in layout.boxes]
    return fam, patched, (torch.stack(masks) if masks else torch.zeros(1, height, width))


def build_prompt(fam, layout, scene, width, height, prompt_style="words"):
    if fam.name == "moss":
        return L.build_prompt(layout, scene, width, height)
    if prompt_style == "bbox tags":
        return L.build_tags(layout, scene, width, height)
    return L.build_prose(layout, scene)
