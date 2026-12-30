# world_ledger.py
#
# World Ledger: the state of a story's world, kept between clips. After EverMem (arXiv 2612.37775).
#
#   state     scenes, characters and things, each with a text state, reference pictures and a mark if something is still going on
#             there (water running, tea steeping); links: thing in scene, character holds thing
#   read      a language model picks what the next event needs and writes the clip's prompt from the current states
#   observe   after the clip, a vision model says what really changed; only that is written, the rest is inherited
#   off-screen  processes in scenes nobody is looking at go on: the plan also asks for a short side clip of them, which is
#             read back the same way and never shown
#
# EverMem runs all of this inside one agent. Here every language-model step is a prompt for ComfyUI's Generate Text node and its
# answer is checked before anything is stored, so any model can do it and you can correct an answer by hand. The ledger is a folder of JSON
# versions and pictures: version n is the world after clip n, pictures are shared between versions.
#
# Differences: frames shown to the model are evenly spaced (EverMem ranks them with HPSv3 and CLIP); reference pictures come
# from the clip as crops, and redrawing one with an image model is a separate step (the plan's edit notes say what to draw). A
# side clip may only change what was marked as going on and what is linked to it.

import json
import os
import re

import numpy as np
import torch

from .world_memory import MAX_REPLY

LOG = "[ZLD][WorldLedger]"
KINDS = ("scene", "character", "thing")
LINKS = ("in", "holds")
ASK = ("plan the next clip", "record a clip", "record a side clip")


def folder(name):
    try:
        import folder_paths
        base = folder_paths.get_output_directory()
    except Exception:
        base = "output"
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in str(name)).strip("_") or "world"
    d = os.path.join(base, "zld_ledger", safe)
    os.makedirs(d, exist_ok=True)
    return d


def _id(s):
    return re.sub(r"[^a-z0-9]+", "_", str(s).lower()).strip("_")[:60]


def versions(name):
    return sorted(int(f[7:-5]) for f in os.listdir(folder(name)) if re.fullmatch(r"ledger_\d+\.json", f))


def empty(name):
    return {"name": name, "version": 0, "nodes": {}, "links": [], "log": []}


def load(name, version=-1):
    v = versions(name)
    if not v or version == 0:
        return empty(name)
    k = v[-1] if version < 0 else version
    if k not in v:
        raise ValueError(f"{LOG} '{name}' has no version {k}. Saved: {v}")
    with open(os.path.join(folder(name), f"ledger_{k:04d}.json"), encoding="utf-8") as f:
        return json.load(f)


def save(led):
    with open(os.path.join(folder(led["name"]), f"ledger_{led['version']:04d}.json"), "w", encoding="utf-8") as f:
        json.dump(led, f, ensure_ascii=False, indent=1)


def save_picture(name, im):
    from PIL import Image
    d = folder(name)
    n = 1 + max([int(f[4:-4]) for f in os.listdir(d) if re.fullmatch(r"ref_\d+\.png", f)] or [0])
    fn = f"ref_{n:04d}.png"
    Image.fromarray((im[..., :3].clamp(0, 1).cpu().numpy() * 255).round().astype(np.uint8)).save(os.path.join(d, fn))
    return fn


def picture(name, fn):
    from PIL import Image
    if not re.fullmatch(r"ref_\d+\.png", str(fn)):
        raise ValueError(f"{LOG} bad picture name.")
    with Image.open(os.path.join(folder(name), fn)) as im:
        return torch.from_numpy(np.asarray(im.convert("RGB"), dtype=np.float32) / 255)


def sheet(pics, W, H):
    """Pictures of any size -> one batch, letterboxed."""
    out = []
    for p in pics:
        s = min(W / p.shape[1], H / p.shape[0])
        w, h = max(1, round(p.shape[1] * s)), max(1, round(p.shape[0] * s))
        q = torch.nn.functional.interpolate(p.permute(2, 0, 1)[None], size=(h, w), mode="bicubic", antialias=True)[0].permute(1, 2, 0).clamp(0, 1)
        c = torch.full((H, W, 3), 0.5)
        y, x = (H - h) // 2, (W - w) // 2
        c[y:y + h, x:x + w] = q
        out.append(c)
    return torch.stack(out) if out else torch.full((1, H, W, 3), 0.5)


def describe(led):
    if not led["nodes"]:
        return "The ledger is empty."
    out = []
    for i, n in led["nodes"].items():
        ls = [f"{r} {b}" for a, r, b in led["links"] if a == i]
        out.append(f'- {i} ({n["kind"]}): {n["state"]}' + (f' [{"; ".join(ls)}]' if ls else "") + (f' STILL GOING ON: {n["ongoing"]}' if n.get("ongoing") else "")
                   + f' ({len(n["pictures"])} picture(s))')
    return "\n".join(out)


def json_of(text, key):
    """The first JSON object in a reply that has `key`."""
    text = re.sub(r"<think>.*?</think>", "", str(text or "")[:MAX_REPLY], flags=re.S)
    dec = json.JSONDecoder()
    for tries, m in enumerate(re.finditer(r"\{", text)):
        if tries > 200:
            break
        try:
            v, _ = dec.raw_decode(text, m.start())
        except (ValueError, RecursionError):
            continue
        if isinstance(v, dict) and key in v:
            return v
    return None


def ask(led, what, event, images=None, count=6):
    """-> (prompt, pictures or None)"""
    head = "We keep a ledger of a story's world so that every clip agrees with the ones before it.\n\nLedger:\n" + describe(led) + "\n\n"
    if what == ASK[0]:
        return (head + f"Next event: {event.strip()}\n\n"
                "Pick what this event needs and write the prompt for the video model. The prompt describes the action, the camera, and the present state of everything "
                "that is visible, exactly as the ledger has it: what was moved, broken, taken or changed stays that way. Do not mention the ledger.\n"
                "Then look for something marked STILL GOING ON that this event does not show. If there is one, write a short second prompt that shows only how it goes on "
                "for as long as the event takes, with the same view and nothing else changing.\n"
                'Answer with JSON only:\n{"prompt": "...", "use": ["ledger ids whose pictures the video model should see, most important first"], '
                '"side": {"id": "ledger id or empty", "prompt": "..."}}'), None
    if images is None:
        raise ValueError(f"{LOG} connect the clip to record it.")
    N = images.shape[0]
    take = sorted({int(round(i)) for i in np.linspace(0, N - 1, max(1, min(count, N)))})
    side = what == ASK[2]
    return (head + (f"The pictures show a side clip nobody will see: {event.strip()}\n" if side else f"The pictures are frames of the newest clip. It was meant to show: {event.strip()}\n")
            + f"Frame numbers, in order: {', '.join(map(str, take))}.\n\n"
            "Write down what the frames really show, even where it differs from the plan. List only what is new or has changed; everything else is kept as it is.\n"
            + ("Change only what is marked STILL GOING ON and things directly touched by it.\n" if side else
               "Add scenes, characters and lasting things that are not in the ledger yet. If a thing was picked up, put down or carried away, change its links. "
               "Set ongoing when a process has started that goes on without anyone (water running, something burning or growing, traffic), and to an empty text when it has ended.\n")
            + "State is one or two sentences: looks, place, condition. For a new entry, or when the looks changed, give the frame and rectangle that show it best, "
            "rectangle as [left, top, right, bottom] from 0 to 1000. For a scene use the whole picture, best without people.\n"
            "Answer with JSON only:\n"
            '{"changes": [{"id": "short_name", "kind": "scene | character | thing", "state": "...", "ongoing": "", "frame": 0, "rect": [0, 0, 1000, 1000], '
            '"redraw": "optional: how the older picture of it must be edited to be true again"}], '
            '"link": [["thing", "in", "scene"], ["character", "holds", "thing"]], "unlink": [], "gone": ["ids that no longer exist"]}'), images[take, ..., :3]


def read_plan(led, reply, max_pictures=4):
    v = json_of(reply, "prompt")
    if v is None:
        raise ValueError(f"{LOG} the answer has no JSON with a prompt in it. First words: {str(reply)[:200]!r}")
    use = [i for i in v.get("use") or [] if isinstance(i, str) and i in led["nodes"]]
    pics = [led["nodes"][i]["pictures"][-1] for i in use if led["nodes"][i]["pictures"]][:max_pictures]
    s = v.get("side") if isinstance(v.get("side"), dict) else {}
    sid = s.get("id") if s.get("id") in led["nodes"] else ""
    if sid and not led["nodes"][sid].get("ongoing"):
        print(f"{LOG} '{sid}' is not marked as going on: no side clip.")
        sid = ""
    side_pics = []
    if sid:
        near = [sid] + [b for a, r, b in led["links"] if a == sid] + [a for a, r, b in led["links"] if b == sid]
        side_pics = [led["nodes"][i]["pictures"][-1] for i in near if led["nodes"][i]["pictures"]][:1]
    return str(v["prompt"]), pics, str(s.get("prompt") or "") if sid else "", side_pics


def record(led, reply, images, event="", side=False, crop_min=64):
    """-> new ledger (saved), report"""
    v = json_of(reply, "changes")
    if v is None:
        raise ValueError(f"{LOG} the answer has no JSON with changes in it. First words: {str(reply)[:200]!r}")
    new = json.loads(json.dumps(led))
    nodes, notes = new["nodes"], []
    allowed = None
    if side:
        allowed = {i for i, n in nodes.items() if n.get("ongoing")}
        allowed |= {b for a, r, b in led["links"] if a in allowed} | {a for a, r, b in led["links"] if b in allowed}
    N = images.shape[0]
    for c in v["changes"] if isinstance(v["changes"], list) else []:
        if not isinstance(c, dict) or not _id(c.get("id", "")):
            notes.append("skipped an entry without a name")
            continue
        i = _id(c["id"])
        known = i in nodes
        if allowed is not None and i not in allowed:
            notes.append(f"{i}: left alone, it was not part of the side clip")
            continue
        kind = str(c.get("kind", "")).strip().lower()
        kind = nodes[i]["kind"] if known else (kind if kind in KINDS else "thing")
        n = nodes.setdefault(i, {"kind": kind, "state": "", "ongoing": "", "pictures": []})
        if str(c.get("state") or "").strip():
            n["state"] = " ".join(str(c["state"]).split())[:1000]
        if "ongoing" in c:
            n["ongoing"] = " ".join(str(c["ongoing"] or "").split())[:500]
        got = ""
        r = c.get("rect")
        try:
            f, r = int(c.get("frame")), [min(1000.0, max(0.0, float(q))) for q in r]
            if len(r) == 4 and 0 <= f < N:
                H, W = images.shape[1:3]
                x0, y0, x1, y1 = int(r[0] * W / 1000), int(r[1] * H / 1000), int(round(r[2] * W / 1000)), int(round(r[3] * H / 1000))
                if x1 - x0 >= min(crop_min, W) and y1 - y0 >= min(crop_min, H):
                    n["pictures"] = n["pictures"] + [save_picture(new["name"], images[f, y0:y1, x0:x1])]
                    got = ", new picture"
                else:
                    got = ", picture too small to keep"
        except (TypeError, ValueError):
            pass
        if str(c.get("redraw") or "").strip():
            n["redraw"] = " ".join(str(c["redraw"]).split())[:1000]
        else:
            n.pop("redraw", None)
        notes.append(f"{i}: {'changed' if known else 'new ' + kind}{got}")

    def links(key):
        for l in v.get(key) or []:
            if isinstance(l, list) and len(l) == 3 and l[1] in LINKS:
                a, b = _id(l[0]), _id(l[2])
                if a in nodes and b in nodes and a != b and (allowed is None or a in allowed):
                    yield [a, l[1], b]
    for l in links("unlink"):
        if l in new["links"]:
            new["links"].remove(l)
            notes.append("no longer: " + " ".join(l))
    for l in links("link"):
        if l in new["links"]:
            continue
        if l[1] == "in":                                                 # one place at a time, and nobody holds what lies somewhere
            new["links"] = [q for q in new["links"] if not (q[0] == l[0] and q[1] == "in") and not (q[2] == l[0] and q[1] == "holds" and nodes[l[2]]["kind"] == "scene")]
        else:
            new["links"] = [q for q in new["links"] if not (q[2] == l[2] and q[1] == "holds") and not (q[0] == l[2] and q[1] == "in")]
        new["links"].append(l)
        notes.append(" ".join(l))
    for g in v.get("gone") or []:
        g = _id(g)
        if g in nodes and (allowed is None or g in allowed):
            del nodes[g]
            new["links"] = [q for q in new["links"] if g not in (q[0], q[2])]
            notes.append(f"{g}: gone")
    if not side or led["version"] == 0:
        new["version"] = led["version"] + 1
    new["log"] = new["log"] + [{"clip": new["version"], "side": bool(side), "event": event[:500], "notes": notes}]
    save(new)
    return new, "\n".join([f"'{new['name']}', version {new['version']}" + (" (side clip merged in)" if side else "")] + (notes or ["nothing changed"]))
