"""The layout: what the canvas draws, turned into the Moss prompt and the LoRA masks.

Both come from the same integer pixel edges (`Box.edges`), so a box in the prompt and the
mask of its LoRAs can never drift apart.

No ComfyUI imports here, so this file can be tested on its own.
"""
import json
import math
from dataclasses import dataclass, field

import torch

KINDS = ("character", "object", "text")
FALLBACK_CAPTION = {"character": "A person.", "object": "An object.", "text": "Clearly readable text."}
TOKEN = 16  # one Moss image token covers 16x16 pixels


@dataclass
class Lora:
    name: str
    strength: float = 1.0


@dataclass
class Box:
    kind: str
    caption: str
    text: str
    rect: tuple  # x0, y0, x1, y1 as fractions of the canvas
    loras: list = field(default_factory=list)
    id: str = None
    number: int = 0  # as shown on the canvas, counted from 1

    def edges(self, width, height):
        """Integer pixel edges (x0, y0, x1, y1) that enclose the box."""
        x0, y0, x1, y1 = self.rect
        return (math.floor(round(x0 * width, 6)), math.floor(round(y0 * height, 6)),
                math.ceil(round(x1 * width, 6)), math.ceil(round(y1 * height, 6)))

    @property
    def claims_area(self):
        """Characters and boxes with LoRAs own their pixels, plain objects and text do not."""
        return self.kind == "character" or len(self.loras) > 0


@dataclass
class Layout:
    boxes: list
    scene_loras: list
    scene_scope: str  # "everywhere" or "outside"
    owners: dict = field(default_factory=dict)  # {frozenset of two box indices: the one that owns their overlap}

    def is_active(self, i):
        """Does box i take part in sharing out the picture? A plain object does once it was given an overlap."""
        return self.boxes[i].claims_area or i in self.owners.values()

    def owner(self, i, j):
        """Which of two overlapping boxes gets the overlap: the chosen one, else the one that claims area, else the front one."""
        chosen = self.owners.get(frozenset((i, j)))
        if chosen is not None:
            return chosen
        if self.boxes[i].claims_area != self.boxes[j].claims_area:
            return i if self.boxes[i].claims_area else j
        return max(i, j)


def _loras(raw):
    out = []
    for item in raw or []:
        if not isinstance(item, dict) or item.get("on", True) is False:
            continue
        name = item.get("name")
        strength = float(item.get("strength", 1.0))
        if name and name != "None" and strength != 0:
            out.append(Lora(name, strength))
    return out


def parse(data):
    """Read the canvas widget's value. Boxes are ordered back to front."""
    if isinstance(data, str):
        data = json.loads(data) if data.strip() else {}
    data = data or {}
    boxes, index = [], {}
    for number, raw in enumerate(data.get("boxes", []), 1):
        if raw.get("on", True) is False:
            continue
        x0, y0 = float(raw["x"]), float(raw["y"])
        x1, y1 = x0 + float(raw["w"]), y0 + float(raw["h"])
        x0, y0, x1, y1 = (min(max(v, 0.0), 1.0) for v in (x0, y0, x1, y1))
        if x1 - x0 <= 0 or y1 - y0 <= 0:
            continue
        if raw.get("id") is not None:
            index[raw["id"]] = len(boxes)
        kind = raw.get("kind") if raw.get("kind") in KINDS else "object"
        boxes.append(Box(kind, str(raw.get("caption", "")).strip(), str(raw.get("text", "")),
                         (x0, y0, x1, y1), _loras(raw.get("loras")), raw.get("id"), number))
    owners = {}
    for item in data.get("overlaps") or []:
        a, b, owner = (index.get(item.get(k)) for k in ("a", "b", "owner"))
        if a is not None and b is not None and a != b and owner in (a, b):
            owners[frozenset((a, b))] = owner
    scope = data.get("scene_scope")
    return Layout(boxes, _loras(data.get("scene_loras")), scope if scope == "outside" else "everywhere", owners)


def _dumps(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def build_prompt(layout, scene, width, height):
    """Returns (prompt, box spans, scene span); a span is a (start, end) range of UTF-8 bytes in the prompt.

    The format is the one documented by MOSS-Image: pixel coordinates from the canvas centre, y before x.
    """
    scene = scene.strip()
    if not layout.boxes:
        return scene, [], (0, len(scene.encode("utf-8")))

    prompt = '{"summary":'
    start = len(prompt)
    prompt += _dumps({"canvas": "single", "caption": scene or "An image."})  # single: one picture, not panels
    scene_span = (start, len(prompt.encode("utf-8")))
    prompt += ',"items":['
    spans = []
    for i, box in enumerate(layout.boxes):
        x0, y0, x1, y1 = box.edges(width, height)
        item = {"label": box.kind, "caption": box.caption or FALLBACK_CAPTION[box.kind]}
        if box.kind == "text":
            item["text"] = box.text or box.caption or "TEXT"
        item["bbox"] = [y0 - height // 2, x0 - width // 2, y1 - height // 2, x1 - width // 2]
        if i:
            prompt += ","
        start = len(prompt.encode("utf-8"))
        prompt += _dumps(item)
        spans.append((start, len(prompt.encode("utf-8"))))
    prompt += '],"bbox_coord_space":"abs_centralized","bbox_format":"yxyx"}'
    return prompt, spans, scene_span


def place(rect):
    """Where a box is, in words."""
    x0, y0, x1, y1 = rect
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    across = "in the middle"
    if x1 - x0 < 0.8:
        across = next((words for limit, words in ((0.18, "on the far left"), (0.42, "on the left"), (0.58, "in the middle"), (0.82, "on the right")) if cx < limit), "on the far right")
    if y1 - y0 < 0.5:
        if cy < 0.36:
            return "at the top " + across
        if cy > 0.64:
            return "at the bottom " + across
    return across


def build_prose(layout, scene):
    """Like build_prompt, for models that read plain language: every caption gets its place in words."""
    prompt = scene.strip()
    scene_span = (0, len(prompt.encode("utf-8")))
    spans = []
    for box in layout.boxes:
        prompt += "\n" if prompt else ""
        where = place(box.rect)
        caption = box.caption or FALLBACK_CAPTION[box.kind]
        start = len(prompt.encode("utf-8"))
        if box.kind == "text":
            prompt += '{}, the text "{}". {}'.format(where[0].upper() + where[1:], box.text or box.caption or "TEXT", box.caption).strip()
        else:
            prompt += "{}: {}".format(where[0].upper() + where[1:], caption)
        spans.append((start, len(prompt.encode("utf-8"))))
    return prompt, spans, scene_span


def build_tags(layout, scene, width, height):
    """Like build_prompt, in the line format of the community model Krea 2 BBOX: tag[x0,y0,x1,y1], 0 to 1000 from the top left."""
    prompt = " ".join(scene.split())
    scene_span = (0, len(prompt.encode("utf-8")))
    spans = []
    for box in layout.boxes:
        prompt += "\n" if prompt else ""
        x0, y0, x1, y1 = box.edges(width, height)
        at = "[{},{},{},{}]".format(*(round(v * 1000 / size) for v, size in ((x0, width), (y0, height), (x1, width), (y1, height))))
        caption = " ".join((box.caption or ("" if box.kind == "text" else FALLBACK_CAPTION[box.kind])).split())
        start = len(prompt.encode("utf-8"))
        if box.kind == "text":
            words = (box.text or box.caption or "TEXT").replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
            prompt += 't{}"{}" {}'.format(at, words, caption).strip()
        else:
            prompt += "{}{} {}".format("pe" if box.kind == "character" else "o", at, caption)
        spans.append((start, len(prompt.encode("utf-8"))))
    return prompt, spans, scene_span


def _axis_coverage(lo, hi, size, cells, softness):
    """How much of each cell lies in [lo, hi] pixels, with an optional soft ramp centred on inner edges."""
    sub = 16 if cells < size else 1
    pos = (torch.arange(cells * sub, dtype=torch.float32) + 0.5) * (size / (cells * sub))
    if softness <= 0:
        inside = ((pos >= lo) & (pos < hi)).float()
    else:
        # a box edge on the canvas border has nothing behind it to blend with
        left = torch.ones_like(pos) if lo <= 0 else ((pos - lo) / softness + 0.5).clamp(0, 1)
        right = torch.ones_like(pos) if hi >= size else ((hi - pos) / softness + 0.5).clamp(0, 1)
        inside = torch.minimum(left, right)
    return inside.view(cells, sub).mean(dim=1)


def box_coverage(box, width, height, rows, cols, softness=0.0):
    x0, y0, x1, y1 = box.edges(width, height)
    return _axis_coverage(y0, y1, height, rows, softness)[:, None] * _axis_coverage(x0, x1, width, cols, softness)[None, :]


def region_weights(layout, width, height, rows, cols, softness=0.0, outlines=None):
    """Per-box weight maps [box, rows, cols] plus the area no box claims.

    An overlap goes to its owner and the other box is blocked there, so a spot is never under two boxes' LoRAs.
    outlines: {box: coverage [rows, cols]} replaces the boxes of people whose body was found.
    """
    outlines = outlines or {}

    def owner(i, j):
        # a body that was seen beats the mere box of a person that was not
        for a, b in ((i, j), (j, i)):
            if a in outlines and b not in outlines and layout.boxes[b].kind == "character":
                return a
        return layout.owner(i, j)

    active = [i for i in range(len(layout.boxes)) if layout.is_active(i)]
    cover = {i: outlines[i] if i in outlines else box_coverage(layout.boxes[i], width, height, rows, cols, softness) for i in active}
    free = torch.ones(rows, cols)
    weights = torch.zeros(len(layout.boxes), rows, cols)
    for i in active:
        free = free * (1 - cover[i])
        weights[i] = cover[i]
        for j in active:
            if j != i and owner(i, j) == j:
                weights[i] = weights[i] * (1 - cover[j])
    # three boxes can be set to beat each other in a circle; where all three meet, the front one gets the spot
    rest = (1 - free - weights.sum(0)).clamp(min=0)
    for i in reversed(active):
        take = rest * (cover[i] > 0)
        weights[i] += take
        rest = rest - take
    return weights, free


def token_ranges(byte_lengths, prompt_offset, spans):
    """Map byte spans of the prompt to token ranges. byte_lengths[i] is the number of bytes token i stands for."""
    starts = [0]
    for n in byte_lengths:
        starts.append(starts[-1] + n)
    out = []
    for lo, hi in spans:
        lo, hi = lo + prompt_offset, hi + prompt_offset
        # a token that straddles the border belongs to the span holding most of it
        inside = [i for i, n in enumerate(byte_lengths)
                  if n > 0 and (min(starts[i + 1], hi) - max(starts[i], lo)) * 2 > n]
        out.append((inside[0], inside[-1] + 1) if inside else (0, 0))
    return out
