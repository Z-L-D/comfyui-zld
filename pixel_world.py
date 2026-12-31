# pixel_world.py
#
# PixelWorld: a language model writes a Python program whose output is the video itself (arXiv 2612.47147). No 3D engine and no
# diffusion model take part: the program measures the first frame, works out the motion with ordinary maths and moves, shades and
# repaints pixels. The full framework isn't released yet (the repository holds sample programs, Apache-2.0); this follows the
# contract and the example instructions printed in the paper (section A.3).
#
#   workspace   first_frame.png or source_video.npy, prompt.txt, task_spec.json, GENERATION_RULES.md and artifact_io.py in one folder.
#               A coding agent that can run Python works in there: it writes generate.py, runs it and calls artifact_io.save(...)
#   check       the paper's Valid(): frame count, size and type, and a first frame identical to the given one, pixel for pixel.
#               The first draft that passes is used. The paper found that more rounds of revision cost 10 to 112% more for under 1% gain
#   attempts    a draft that fails goes back to the agent together with the report; up to five attempts in the paper
#
# These nodes don't call a language model and never run the program. A program that arrives with a shared workflow would otherwise
# run on the user's machine with the user's rights. Only plain number arrays are read back, never pickled objects.

import hashlib
import json
import os
import re

import numpy as np
import torch

SUB = "zld_pixelworld"

ARTIFACT_IO = '''"""Saves the finished frames for ComfyUI. Call save(frames, case_dir) from generate.py; don't edit this file."""
import json
from pathlib import Path

import numpy as np
from PIL import Image


def save(frames, case_dir="."):
    """frames: a sequence or generator of [height, width, 3] uint8 RGB arrays (or PIL images)."""
    root = Path(case_dir).resolve()
    spec = json.loads((root / "task_spec.json").read_text(encoding="utf-8"))
    n, h, w = spec["frames"], spec["height"], spec["width"]
    part = root / "rgb.part.npy"
    out = np.lib.format.open_memmap(part, mode="w+", dtype=np.uint8, shape=(n, h, w, 3))
    count = 0
    for i, frame in enumerate(frames):
        a = np.asarray(frame)
        if i >= n:
            raise ValueError(f"more than {n} frames")
        if a.shape != (h, w, 3) or a.dtype != np.uint8:
            raise ValueError(f"frame {i} is {a.shape} {a.dtype}, expected ({h}, {w}, 3) uint8")
        out[i] = a
        count += 1
    if count != n:
        raise ValueError(f"{count} frames, expected {n}")
    first = root / "first_frame.png"
    if spec["first_frame_locked"] and not np.array_equal(out[0], np.asarray(Image.open(first).convert("RGB"))):
        raise ValueError("frame 0 is not pixel-identical to first_frame.png")
    pick = np.linspace(0, n - 1, min(n, 12)).round().astype(int)
    small = [Image.fromarray(np.asarray(out[i])).resize((320, max(1, round(320 * h / w)))) for i in pick]
    sheet = Image.new("RGB", (320 * 4, small[0].height * ((len(small) + 3) // 4)))
    for i, s in enumerate(small):
        sheet.paste(s, (320 * (i % 4), s.height * (i // 4)))
    sheet.save(root / "preview.png")
    out.flush()
    del out
    part.replace(root / "rgb.npy")
    (root / "result.json").write_text(json.dumps({"task": spec["task"], "frames": n}), encoding="utf-8")
    print(f"saved {n} frames; look at preview.png")
'''

RULES = """# Rules for this job

- Use only {inputs}. Stay inside this folder. No network, no other AI models or learned weights, no external simulation or 3D engine.
- Make {n} RGB frames at {w}x{h}, {fps:g} frames per second ({sec:.2f} seconds).{lock}
- Write `generate.py`, run it, and call `artifact_io.save(frames, case_dir)` at least once. Frames are uint8 arrays of shape ({h}, {w}, 3). Finish only when `rgb.npy` exists. `generate.py` must stay runnable and make the same video again.
- Allowed: Python, numpy and PIL; geometry, equations of motion, light and shadow; copying and warping pixels of the given picture.
- Measure the scene before you animate it: object outlines, contact points, scale, light direction. Work out the motion from physics (gravity, friction, bounce, mass) in real units and real time, then draw it.
- Fill what a moving object uncovers from its surroundings, and move shadows and reflections with the object.
- `preview.png` shows twelve frames of the saved video. If you revise, save every new version, and revise only for a clear improvement.
"""

TASK = """Work in the folder {folder}

Make the video described in `prompt.txt`, following `GENERATION_RULES.md`.{look} Choose your own approach. The files the rules ask for must exist before you finish. Aim for high quality, and keep an eye on effort.
"""


def folder_of(name):
    import folder_paths
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", str(name)).strip("._") or "job"
    return os.path.join(folder_paths.get_output_directory(), SUB, safe[:80])


def to_uint8(img):
    return (img[..., :3].float().clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy()


def _write(path, text):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def write_job(name, prompt, frames, fps, width, height, first_frame=None, source_video=None, lock=True):
    """Writes the folder. Returns (folder, text for the agent)."""
    from PIL import Image
    if not prompt.strip():
        raise ValueError("PixelWorld Workspace: the prompt is empty.")
    video = None if source_video is None else to_uint8(source_video)
    first = to_uint8(first_frame[:1])[0] if first_frame is not None else None if video is None else video[0]
    if video is not None:
        if first.shape != video[0].shape:
            raise ValueError("PixelWorld Workspace: first_frame and source_video have different sizes.")
        frames = len(video)
    if first is not None:
        height, width = first.shape[:2]
    lock = bool(lock and first is not None)
    folder = folder_of(name)
    os.makedirs(folder, exist_ok=True)
    seen = hashlib.sha256(json.dumps([prompt, frames, fps, width, height, lock]).encode())
    for a in (first, video):
        seen.update(b"-" if a is None else a.tobytes())
    spec = {"task": seen.hexdigest()[:16], "frames": int(frames), "fps": float(fps), "width": int(width), "height": int(height), "first_frame_locked": lock,
            "source_video": video is not None}
    for file, a in (("first_frame.png", first), ("source_video.npy", video)):
        path = os.path.join(folder, file)
        if a is None:
            if os.path.exists(path):
                os.remove(path)                                   # an input of an earlier job of this name
        elif file.endswith(".png"):
            Image.fromarray(a).save(path)
        else:
            np.save(path, a, allow_pickle=False)
    names = ["`prompt.txt`", "`task_spec.json`"] + ["`first_frame.png`"] * (first is not None) + ["`source_video.npy` (uint8, frames x height x width x 3, the video to change)"] * (video is not None)
    _write(os.path.join(folder, "prompt.txt"), prompt.strip() + "\n")
    _write(os.path.join(folder, "task_spec.json"), json.dumps(spec, indent=1))
    _write(os.path.join(folder, "artifact_io.py"), ARTIFACT_IO)
    _write(os.path.join(folder, "GENERATION_RULES.md"), RULES.format(
        inputs=", ".join(names), n=frames, w=width, h=height, fps=fps, sec=frames / fps,
        lock=" Frame 0 must be pixel-identical to `first_frame.png`." if lock else ""))
    look = "" if first is None else " Look at `first_frame.png` first." if video is None else " Look at `first_frame.png` and a few frames of `source_video.npy` first; keep everything the change doesn't touch."
    return folder, TASK.format(folder=folder, look=look)


def read_job(name):
    """(frames [N,H,W,3] uint8 or None, spec, list of problems)."""
    folder = folder_of(name)
    path = os.path.join(folder, "task_spec.json")
    if not os.path.exists(path):
        return None, None, [f"There is no job called {name!r}. Run PixelWorld Workspace first."]
    with open(path, encoding="utf-8") as f:
        spec = json.load(f)
    file = os.path.join(folder, "rgb.npy")
    if not os.path.exists(file):
        return None, spec, ["No video yet: rgb.npy is missing. generate.py has to run and call artifact_io.save(frames, case_dir)."]
    try:
        a = np.load(file, mmap_mode="r", allow_pickle=False)
    except Exception as e:
        return None, spec, [f"rgb.npy can't be read ({e}). Save it with artifact_io.save."]
    bad = []
    want = (spec["frames"], spec["height"], spec["width"], 3)
    if a.dtype != np.uint8:
        bad.append(f"The frames are {a.dtype}, expected uint8 values from 0 to 255.")
    if a.shape != want:
        bad.append(f"The video is {' x '.join(map(str, a.shape))}, expected {' x '.join(map(str, want))} (frames x height x width x 3).")
    try:
        with open(os.path.join(folder, "result.json"), encoding="utf-8") as f:
            made_for = json.load(f).get("task")
    except (OSError, ValueError):
        made_for = None
    if made_for != spec["task"]:
        bad.append("The video was made for an earlier version of this job (prompt, size or picture changed since). Run generate.py again after updating it.")
    if not bad and spec["first_frame_locked"]:
        from PIL import Image
        first = np.asarray(Image.open(os.path.join(folder, "first_frame.png")).convert("RGB"))
        off = int((np.asarray(a[0]) != first).any(-1).sum())
        if off:
            bad.append(f"Frame 0 differs from first_frame.png in {off} pixels. It must be identical: copy the picture, don't redraw it.")
    if not bad and a.shape[0] > 1 and all(np.array_equal(a[0], a[i]) for i in range(1, a.shape[0])):
        bad.append("Every frame is the same picture. Nothing moves.")
    return (None if bad else a), spec, bad


def load_video(name, on_problem):
    a, spec, bad = read_job(name)
    if a is not None:
        text = f"{name}: {spec['frames']} frames, {spec['width']}x{spec['height']}, {spec['fps']:g} fps. All checks passed."
        return torch.from_numpy(np.array(a)).float() / 255.0, spec["fps"], text, True
    text = "The video doesn't pass the checks yet:\n" + "\n".join("- " + b for b in bad) + "\nFix generate.py, run it again and save the new version."
    first = os.path.join(folder_of(name), "first_frame.png")
    if on_problem.startswith("stop") or spec is None:
        raise ValueError(f"PixelWorld Video: {text}")
    if os.path.exists(first):
        from PIL import Image
        img = torch.from_numpy(np.array(Image.open(first).convert("RGB"))).float()[None] / 255.0
    else:
        img = torch.zeros(1, spec["height"], spec["width"], 3)
    return img, spec["fps"], text, False


def stamp(name):
    """Changes whenever the job or its result changes, so ComfyUI reads the folder again."""
    out = []
    for f in ("task_spec.json", "rgb.npy", "result.json"):
        try:
            s = os.stat(os.path.join(folder_of(name), f))
            out.append((s.st_mtime_ns, s.st_size))
        except OSError:
            out.append(None)
    return str(out)
