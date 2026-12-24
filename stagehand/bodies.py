"""Finds the people in a half-finished image, so LoRAs can follow bodies instead of boxes.

The model's own guess of the finished image is turned into a small preview the way ComfyUI draws its live
previews. That needs no VAE and is sharp enough to find people in after a step or two.

Two models can do the segmenting. YOLO is small and runs on the CPU, so it takes no video memory from the model.
SAM 3.1 keeps people who touch apart better, and runs on the graphics card through ComfyUI's own support for it.
"""
import os

import numpy as np
import torch
import torch.nn.functional as F

import comfy.model_management
import comfy.sd
import folder_paths

YOLO, SAM = "YOLO", "SAM 3.1"

_detector = None


class Person:
    """Someone in the preview: rect (x0, y0, x1, y1) as fractions, mask [height, width] of 0 and 1."""

    def __init__(self, rect, mask):
        self.rect, self.mask = rect, mask


def find_detector():
    """A YOLO model that outlines people, from models/ultralytics; None when there is none."""
    for kind in ("segm", "bbox"):
        folder = os.path.join(folder_paths.models_dir, "ultralytics", kind)
        if os.path.isdir(folder):
            names = [n for n in sorted(os.listdir(folder)) if n.lower().startswith("person") and "seg" in n.lower() and n.lower().endswith(".pt")]
            if names:
                # x, l, m, s, n: the bigger the better
                return os.path.join(folder, min(names, key=lambda n: next((i for i, size in enumerate("xlmsn") if size + "-seg" in n.lower()), 9)))
    return None


def yolo(image):
    """The people in an image [height, width, rgb] of bytes."""
    global _detector
    # ComfyUI samples in inference mode. Weights loaded there cannot be used outside of it, and ultralytics switches
    # modes depending on where it was first imported, so loading and running both happen in normal mode.
    with torch.inference_mode(False), torch.no_grad():
        if _detector is None:
            from ultralytics import YOLO as Detector
            _detector = Detector(find_detector())
        found = _detector.predict(image.numpy()[:, :, ::-1].copy(), conf=0.25, classes=[0], retina_masks=True, verbose=False, device="cpu")[0]
    if found.masks is None:
        return []
    return [Person(tuple(float(v) for v in rect), mask.float().cpu())
            for rect, mask in zip(found.boxes.xyxyn, found.masks.data)]


def find_sam():
    """A SAM 3 checkpoint from models/checkpoints, 3.1 before 3; None when there is none."""
    names = [n for n in folder_paths.get_filename_list("checkpoints") if os.path.basename(n.replace("\\", "/")).lower().startswith("sam3")]
    return folder_paths.get_full_path("checkpoints", min(names, key=lambda n: ("3.1" not in n, n))) if names else None


class Sam:
    """SAM 3.1, asked for every person. Load it before the render: reading the file takes a while."""

    _loaded = None  # (path, model, the encoded word "person")

    def __init__(self, path):
        if Sam._loaded is None or Sam._loaded[0] != path:
            model, clip, *_ = comfy.sd.load_checkpoint_guess_config(path, output_vae=False, output_clip=True)
            if model is None or clip is None:
                raise ValueError("{} is not a complete SAM 3.1 checkpoint. It needs the text encoder inside.".format(os.path.basename(path)))
            Sam._loaded = path, model, clip.encode_from_tokens_scheduled(clip.tokenize("person:16"))  # at most 16 people
        _, self.model, self.words = Sam._loaded

    def __call__(self, image):
        from comfy_extras.nodes_sam3 import SAM3_Detect
        management = comfy.model_management
        rendering = [m.model for m in management.current_loaded_models if m.currently_used and m.model is not None]
        masks, rects = SAM3_Detect.execute(self.model, image[None].float() / 255, self.words, refine_iterations=1, individual_masks=True).args
        # making room for SAM can push the image model out, and the render goes on with it right after this
        fixed = [m for m in rendering if m is not self.model and not m.is_dynamic()]
        if fixed:
            management.load_models_gpu(fixed)
        height, width = image.shape[:2]
        return [Person((r["x"] / width, r["y"] / height, (r["x"] + r["width"]) / width, (r["y"] + r["height"]) / height), mask.float().cpu())
                for r, mask in zip(rects[0], masks)]


def trace(mask, size=256):
    """The outline of the largest piece of a mask, as points in fractions."""
    from scipy import ndimage
    scale = min(1, size / max(mask.shape))
    rows, cols = (max(1, round(n * scale)) for n in mask.shape)
    pieces, count = ndimage.label(F.adaptive_avg_pool2d(mask[None, None], (rows, cols))[0, 0].numpy() > 0.5)
    if count == 0:
        return []
    inside = {(int(y), int(x)) for y, x in zip(*(pieces == ndimage.sum_labels(pieces > 0, pieces, range(1, count + 1)).argmax() + 1).nonzero())}
    # every side of a cell with nothing beyond it, going clockwise; joined up they make closed loops
    steps = {}
    for y, x in inside:
        for beyond, start, end in (((y - 1, x), (x, y), (x + 1, y)), ((y, x + 1), (x + 1, y), (x + 1, y + 1)),
                                   ((y + 1, x), (x + 1, y + 1), (x, y + 1)), ((y, x - 1), (x, y + 1), (x, y))):
            if beyond not in inside:
                steps.setdefault(start, []).append(end)
    loops = []
    while steps:
        at, loop = next(iter(steps)), []
        while at in steps:
            loop.append(at)
            ends = steps[at]
            following = ends.pop()
            if not ends:
                del steps[at]
            at = following
        loops.append(loop)
    return [[round(x / cols, 4), round(y / rows, 4)] for x, y in max(loops, key=len)]


def preview(latent, latent_format):
    """Latent [batch, channels, rows, cols] to uint8 images [batch, height, width, rgb]."""
    latent = latent_format.process_out(latent).float().cpu()
    if latent.ndim == 5:  # video formats have a time axis, a picture is one frame
        latent = latent[:, :, 0]
    if latent_format.latent_rgb_factors_reshape is not None:
        latent = latent_format.latent_rgb_factors_reshape(latent)
    factors = torch.tensor(latent_format.latent_rgb_factors)
    image = torch.einsum("bchw,cr->brhw", latent, factors) + torch.tensor(latent_format.latent_rgb_factors_bias)[None, :, None, None]
    scale = max(1, round(1024 / max(image.shape[-2:])))
    image = F.interpolate(balance((image + 1) / 2), scale_factor=scale, mode="bicubic").clamp(0, 1)
    return (image * 255).byte().movedim(1, -1)


def balance(images):
    """Fit what is darker than black or lighter than white into the picture.

    Early guesses, above all those of Krea 2, go far beyond it. Cut off, dark clothes turn into one black patch
    in which nobody can tell where one person ends and the next begins.
    """
    flat = images.flatten(1)
    low = torch.quantile(flat, 0.01, dim=1).clamp(max=0)[:, None, None, None]
    high = torch.quantile(flat, 0.99, dim=1).clamp(min=1)[:, None, None, None]
    return (images - low) / (high - low)


def clean(mask):
    """Drop specks and fill pinholes. An arm cut off by someone in front is a piece of its own, so bigger ones stay."""
    from scipy import ndimage
    pieces, count = ndimage.label(mask.numpy() > 0.5)
    if count == 0:
        return mask
    sizes = np.bincount(pieces.ravel())
    sizes[0] = 0
    body = (sizes >= sizes.max() * 0.02)[pieces]
    gaps, _ = ndimage.label(~body)
    small = np.bincount(gaps.ravel()) < body.sum() * 0.005
    small[0] = False
    return torch.from_numpy(body | small[gaps]).float()


def match(found, boxes):
    """Pairs of (person, box) with the best total overlap; both are lists of (x0, y0, x1, y1) as fractions."""
    from scipy.optimize import linear_sum_assignment
    if not found or not boxes:
        return []
    a, b = torch.tensor(found)[:, None], torch.tensor(boxes)[None]
    size = (torch.minimum(a[..., 2:], b[..., 2:]) - torch.maximum(a[..., :2], b[..., :2])).clamp(min=0)
    both = size.prod(-1)
    iou = both / ((a[..., 2:] - a[..., :2]).prod(-1) + (b[..., 2:] - b[..., :2]).prod(-1) - both)
    people, places = linear_sum_assignment(-iou.numpy())
    return [(int(p), int(q)) for p, q in zip(people, places) if iou[p, q] > 0.2]


def grow(covers):
    """Widen outlines by one token for hair and loose cloth, but never onto another person."""
    out = {}
    for i, cover in covers.items():
        others = sum((c for j, c in covers.items() if j != i), torch.zeros_like(cover)).clamp(max=1)
        out[i] = torch.maximum(cover, F.max_pool2d(cover[None, None], 3, 1, 1)[0, 0] * (1 - others))
    return out


def scan(latent, latent_format, layout, grid, detect):
    """For every image of the batch: ({box: coverage [rows, cols]}, {box: outline points as fractions})."""
    wanted = [i for i, box in enumerate(layout.boxes) if box.kind == "character"]
    results = []
    for image in preview(latent, latent_format):
        found = detect(image)
        covers, lines = {}, {}
        for person, place in match([p.rect for p in found], [layout.boxes[i].rect for i in wanted]):
            mask, box = clean(found[person].mask), wanted[place]
            covers[box] = F.adaptive_avg_pool2d(mask[None, None], grid)[0, 0]
            points = trace(mask)
            lines[box] = points[::max(1, len(points) // 120)]
        results.append((grow(covers), lines))
    return results
