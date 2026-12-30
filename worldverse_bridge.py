# worldverse_bridge.py
#
# WorldVerse (arXiv 2612.39578) already runs in ComfyUI through Comfyui-WorldVerse-T8 (Apache-2.0),
# so nothing of the model is repeated here. This writes the scene folder its loader reads, from a box world:
#   reference/000.png    the first picture             cameras.npz    camera-to-world poses and intrinsics (OpenCV axes)
#   rendering.npy        colour, depth and opacity per frame         mask.npy    1 where the picture must be kept (paper default: none)
#   meta.json            size, prompt, units
# Pixels without a surface get depth 0 and opacity 0.

import json
import os
import re

import numpy as np
import torch

from .jit_world import camera_c2w_opencv, intrinsics, parse_plan, plan_camera

LOG = "[ZLD][WorldVerse]"


def cameras(plan, W, H):
    plan = parse_plan(plan)
    poses, Ks = [], []
    for f in range(int(plan["frames"])):
        c = plan_camera(plan, f)
        k = intrinsics(W, H, c["fov"])
        poses.append(camera_c2w_opencv(c))
        Ks.append([[k["fx"], 0, k["cx"]], [0, k["fy"], k["cy"]], [0, 0, 1]])
    return np.array(poses, dtype=np.float32), np.array(Ks, dtype=np.float32)


def write_scene(root, name, plan, first, prompt, colors=None, coverage=None, extra=None, extra_plan_frames=None, scale=5.0, guide=True, keep=False):
    """first [H,W,3]; colors [T,H,W,3] + coverage [T,H,W] replace the plain box colours; extra reference pictures with their plan frames."""
    from PIL import Image
    from .csvr import render_guides
    plan = parse_plan(plan)
    H, W = first.shape[:2]
    if W % 16 or H % 16:
        raise ValueError(f"{LOG} width and height must be multiples of 16, got {W} x {H}.")
    safe = re.sub(r"[^A-Za-z0-9_-]+", "_", name).strip("_") or "scene"
    d = os.path.join(root, safe)
    n = 1
    while os.path.exists(d):
        n += 1
        d = os.path.join(root, f"{safe}_{n:03d}")
    os.makedirs(os.path.join(d, "reference"))
    tp, tk = cameras(plan, W, H)
    pics, rp, rk = [first], [tp[0]], [tk[0]]
    for im, f in zip([] if extra is None else extra, extra_plan_frames or []):
        if im.shape[:2] != (H, W):
            raise ValueError(f"{LOG} every reference picture must be {W} x {H}.")
        if not 0 <= f < len(tp):
            raise ValueError(f"{LOG} reference frame {f} is outside the plan (0 to {len(tp) - 1}).")
        pics.append(im)
        rp.append(tp[f])
        rk.append(tk[f])
    for i, im in enumerate(pics):
        Image.fromarray((im[..., :3].clamp(0, 1).cpu().numpy() * 255).round().astype(np.uint8)).save(os.path.join(d, "reference", f"{i:03d}.png"))
    np.savez(os.path.join(d, "cameras.npz"), reference_poses=np.stack(rp), reference_intrinsics=np.stack(rk), target_poses=tp, target_intrinsics=tk)
    if guide:
        T = len(tp)
        out = np.lib.format.open_memmap(os.path.join(d, "rendering.npy"), mode="w+", dtype=np.float32, shape=(T, H, W, 5))
        rgb, depth, _ = render_guides(plan, W, H, "shaded coarse RGB")
        ok = torch.isfinite(depth)
        if colors is not None:
            if colors.shape[0] != T or colors.shape[1:3] != (H, W):
                raise ValueError(f"{LOG} colors is {tuple(colors.shape[:3])}, the plan needs {(T, H, W)}.")
            rgb = colors[..., :3].float().cpu()
        if colors is not None and coverage is not None:
            ok = ok & (coverage.cpu() > 0.5)
        out[..., :3] = rgb.clamp(0, 1).numpy() * ok[..., None].numpy()
        out[..., 3] = torch.where(ok, depth, torch.zeros_like(depth)).numpy()
        out[..., 4] = ok.float().numpy()
        out.flush()
        del out
        hold = ok if keep and colors is not None else torch.zeros_like(ok)
        np.save(os.path.join(d, "mask.npy"), hold[..., None].numpy().astype(np.uint8))
    meta = {"width": W, "height": H, "prompt": prompt, "units": "meters", "divisor": float(scale), "first_frame": "reference/000.png"}
    with open(os.path.join(d, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    print(f"{LOG} wrote {len(tp)} cameras and {len(pics)} reference picture(s) to {d}")
    return d
