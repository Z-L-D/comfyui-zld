"""GenMap geometry on ComfyUI's Wan 2.1 (arXiv 2612.22925 "GenMap", code github.com/szqwu/GenMap, Apache-2.0).

GenMap turns a video DiT into a feed-forward multi-view reconstructor: every view is VAE-encoded as one latent
frame, the Wan 2.1 T2V 14B DiT (with a rank-256 LoRA) runs ONCE at timestep 0 on all views plus learned camera
and scale tokens, and small heads read out per-view cameras, intrinsics, a metric scale and dense depth.

What this module does
  * Runs the DiT through the Wan model ComfyUI already loaded (any precision/offload ComfyUI supports), with the
    GenMap LoRA applied as ordinary weight patches, and builds the RoPE table for the extra tokens at their
    learned continuous positions with ComfyUI's own rope embedder.
  * Builds the heads from the GenMap checkpoint. The dense head class comes from the installed `genmap`
    package and is NOT copied into this pack: GenMap's genmap/heads.py is adapted from VGGT-Omega and is under
    the FAIR Noncommercial Research License (the rest of GenMap is Apache-2.0). Install it yourself with
    `pip install --no-deps -e GenMap` (needs peft/einops only for GenMap's own training code, not here).
  * Converts the result to DA3_GEOMETRY (z-depth, pixel intrinsics, w2c extrinsics, sky = not non-ambiguous),
    the format SurfShot Reproject and the Box World Planner read.

Matches the official forward (verified on a tiny Wan in tests/t_genmap_equiv.py): patch embed, empty-prompt
context (GenMap's bundled UMT5 embedding padded to 512 tokens), t=0 modulation, RoPE ids, taps, camera decode,
metric scaling (depth and translation times s).

Left open by the paper / chosen here (exposed as node inputs):
  * Processing size: trained at 512x288. We keep the source aspect, long side `process_long_side` rounded to
    multiples of 16, then scale K back to the source size (fx and fy separately).
  * More than 4 frames: GenMap was trained on 2-4 views. Longer clips are split into chunks that each contain
    frame 0 as the reference view, so every pose lands in frame 0's camera frame. Each chunk predicts its own
    metric scale; chunks are aligned to the first one by the median ratio of frame 0's depth.
  * One frame alone runs as a single view (outside the trained range; works as a monocular depth estimate).
"""

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_IDENTITY_ROT6D = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
_INIT_INTRINSICS = [-1.24, -0.69, 0.0, 0.0]
_INIT_LOG_SCALE = 0.70

_HEAD_PREFIXES = ("depth_head.", "cam_tokens", "scale_token", "extra_norm.", "pose_head.", "intrinsics_head.",
                  "scale_head.", "token_pos_hw", "scale_pos_f")

TAPS_BY_LAYERS = {40: [7, 19, 29, 39], 30: [5, 14, 21, 29]}


def _need_genmap():
    try:
        import genmap.heads as gh  # noqa: F401
        import genmap.weights as gw  # noqa: F401
        return gh, gw
    except Exception as e:  # pragma: no cover - message for users
        raise RuntimeError(
            "GenMap Geometry needs the official GenMap package for its dense head (FAIR Noncommercial licence, so "
            "it is not bundled): git clone https://github.com/szqwu/GenMap && pip install --no-deps -e GenMap"
            f" ({e})")


# ---------------------------------------------------------------------------------------------- camera helpers
# (same maths as genmap/utils.py, Apache-2.0)

def rotation_6d_to_matrix(d6):
    a1, a2 = d6[..., :3], d6[..., 3:]
    b1 = F.normalize(a1, dim=-1)
    b2 = F.normalize(a2 - (b1 * a2).sum(-1, keepdim=True) * b1, dim=-1)
    return torch.stack((b1, b2, torch.cross(b1, b2, dim=-1)), dim=-2)


def intrinsics_from_params(p, H, W):
    p = p.float()
    K = torch.zeros(p.shape[0], 3, 3, device=p.device)
    K[:, 0, 0] = float(W) * torch.exp(p[:, 0].clamp(-4.0, 4.0))
    K[:, 1, 1] = float(H) * torch.exp(p[:, 1].clamp(-4.0, 4.0))
    K[:, 0, 2] = float(W) * (p[:, 2] + 0.5)
    K[:, 1, 2] = float(H) * (p[:, 3] + 0.5)
    K[:, 2, 2] = 1.0
    return K


def pixel_ray_dirs(K, H, W):
    K = K.float()
    B = K.shape[0]
    v, u = torch.meshgrid(torch.arange(H, device=K.device, dtype=torch.float32),
                          torch.arange(W, device=K.device, dtype=torch.float32), indexing="ij")
    x = (u[None] - K[:, 0, 2].view(B, 1, 1)) / K[:, 0, 0].view(B, 1, 1)
    y = (v[None] - K[:, 1, 2].view(B, 1, 1)) / K[:, 1, 1].view(B, 1, 1)
    d = torch.stack([x, y, torch.ones_like(x)], -1)
    return d / d.norm(dim=-1, keepdim=True).clamp_min(1e-8)


# ---------------------------------------------------------------------------------------------- checkpoint

def load_genmap_checkpoint(path):
    """GenMap .safetensors (or a .pth training checkpoint, loaded with weights_only=True) -> (heads_sd, lora_sd)."""
    if path.endswith(".safetensors"):
        from safetensors.torch import load_file
        sd = load_file(path)
    else:
        obj = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        sd = obj.get("model", obj) if isinstance(obj, dict) else obj
    heads, lora = {}, {}
    for k, v in sd.items():
        if k.startswith("vae."):
            continue
        if k.startswith(_HEAD_PREFIXES):
            heads[k] = v
        elif "lora_" in k:
            lora[k] = v
    if "cam_tokens" not in heads or "depth_head.proj.weight" not in heads:
        raise ValueError(f"{path} does not look like a GenMap checkpoint (no cam_tokens / depth_head).")
    return heads, lora


class GenMapHeads(nn.Module):
    """Camera/scale tokens and read-out heads of GenMap, sized from the checkpoint."""

    def __init__(self, sd):
        super().__init__()
        gh, _ = _need_genmap()
        dim = sd["cam_tokens"].shape[-1]
        mult = sd["pose_head.fc1.weight"].shape[0] // dim
        self.dim = dim
        self.cam_tokens = nn.Parameter(torch.zeros(1, 2, dim))
        self.scale_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.extra_norm = nn.LayerNorm(dim)
        self.pose_head = gh.TokenMLP(dim, 9, mult, init_bias=_IDENTITY_ROT6D + [0.0, 0.0, 0.0])
        self.intrinsics_head = gh.TokenMLP(dim, 4, mult, init_bias=_INIT_INTRINSICS)
        self.scale_head = gh.TokenMLP(dim, 1, mult, init_bias=[_INIT_LOG_SCALE])
        self.token_pos_hw = nn.Parameter(torch.tensor([0.5, 0.5]))
        self.scale_pos_f = nn.Parameter(torch.tensor([0.5]))
        feats = sd["depth_head.proj.weight"].shape[1]
        fused = int(round(math.sqrt(sd["depth_head.proj.weight"].shape[0])))
        self.depth_head = gh.DensePixelShuffleHead(dim_in=dim, patch_size=16, features=feats, fused_denom=fused)
        missing, unexpected = self.load_state_dict({k: v.float() for k, v in sd.items()}, strict=False)
        if missing or unexpected:
            raise ValueError(f"GenMap heads do not match the checkpoint: missing {missing[:4]}, unexpected {unexpected[:4]}")
        self.eval().requires_grad_(False)


def lora_patches(lora_sd, model_patcher):
    from .jit_world import lora_patches as _lp
    return _lp(lora_sd, model_patcher)


# ---------------------------------------------------------------------------------------------- forward

def empty_context(text_len=512):
    _, gw = _need_genmap()
    return gw.load_empty_prompt_context(text_len)


def rope_ids(num_views, h, w, heads, device):
    """[1, S, 3] float positions: image tokens on the integer grid, then camera tokens and the scale token at
    GenMap's learned continuous positions."""
    f = torch.arange(num_views, dtype=torch.float32).view(-1, 1, 1).expand(num_views, h, w)
    y = torch.arange(h, dtype=torch.float32).view(1, -1, 1).expand(num_views, h, w)
    x = torch.arange(w, dtype=torch.float32).view(1, 1, -1).expand(num_views, h, w)
    img = torch.stack([f, y, x], -1).reshape(-1, 3)
    ph = float(heads.token_pos_hw[0]) * (h - 1)
    pw = float(heads.token_pos_hw[1]) * (w - 1)
    pf = [float(v) for v in range(num_views)] + [float(heads.scale_pos_f[0]) * (num_views - 1)]
    extra = torch.tensor([[v, ph, pw] for v in pf], dtype=torch.float32)
    return torch.cat([img, extra], 0)[None].to(device)


@torch.no_grad()
def run_genmap(dm, heads, latents, context_raw, dtype, taps=None):
    """latents [1, C, V, h, w] (already latent_format.process_in) -> dict of per-view tensors at (16h, 16w).

    dm: ComfyUI WanModel (weights already patched with the GenMap LoRA)."""
    from comfy.ldm.wan.model import sinusoidal_embedding_1d
    device = latents.device
    nl = len(dm.blocks)
    taps = taps or TAPS_BY_LAYERS.get(nl) or [round(nl * f) - 1 for f in (0.2, 0.5, 0.75, 1.0)]
    x = dm.patch_embedding(latents.float()).to(dtype)
    V, h, w = x.shape[2:]
    x = x.flatten(2).transpose(1, 2)
    n_img = x.shape[1]
    ct = heads.cam_tokens.to(device)
    extra = torch.cat([ct[:, :1], ct[:, 1:2].expand(1, V - 1, -1), heads.scale_token.to(device)], 1)
    x = torch.cat([x, extra.to(x.dtype)], 1)

    context = dm.text_embedding(context_raw.to(device=device, dtype=dtype))
    t = torch.zeros(1, device=device)
    e = dm.time_embedding(sinusoidal_embedding_1d(dm.freq_dim, t).to(dtype=dtype))
    e = e.reshape(1, -1, e.shape[-1])
    e0 = dm.time_projection(e).unflatten(2, (6, dm.dim))
    freqs = dm.rope_embedder(rope_ids(V, h, w, heads, device)).movedim(1, 2)

    feats = []
    for i, block in enumerate(dm.blocks):
        x = block(x, e=e0, freqs=freqs, context=context, context_img_len=0, transformer_options={})
        feats.extend([x[:, :n_img]] * taps.count(i))
    tokens = heads.extra_norm.to(device)(x[:, n_img:].float())

    H, W = h * 16, w * 16
    hd = heads.to(device)
    rots, trans, Ks, rays = [], [], [], []
    for v in range(V):
        pose = hd.pose_head(tokens[:, v])
        K = intrinsics_from_params(hd.intrinsics_head(tokens[:, v]), H, W)
        rots.append(rotation_6d_to_matrix(pose[:, :6]))
        trans.append(pose[:, 6:])
        Ks.append(K)
        rays.append(pixel_ray_dirs(K, H, W))
    s = torch.exp(hd.scale_head(tokens[:, -1]).clamp(-8.0, 8.0))
    depth, conf, mask_logits = hd.depth_head(feats, V, (h, w), (H, W))
    out = {"rot": [], "trans": [], "K": [], "depth_ray": [], "pts_cam": [], "conf": [], "mask": [], "scale": s}
    for v in range(V):
        d = depth[:, v].unsqueeze(-1) * s.view(-1, 1, 1, 1)
        out["rot"].append(rots[v][0])
        out["trans"].append((trans[v] * s)[0])
        out["K"].append(Ks[v][0])
        out["depth_ray"].append(d[0, ..., 0])
        out["pts_cam"].append((d * rays[v])[0])
        out["conf"].append(conf[0, v])
        out["mask"].append(torch.sigmoid(mask_logits[0, v]) > 0.5)
    return out


# ---------------------------------------------------------------------------------------------- ComfyUI glue

def process_size(H, W, long_side=512):
    if W >= H:
        pw = max(16, int(round(long_side / 16)) * 16)
        ph = max(16, int(round(long_side * H / W / 16)) * 16)
    else:
        ph = max(16, int(round(long_side / 16)) * 16)
        pw = max(16, int(round(long_side * W / H / 16)) * 16)
    return ph, pw


def chunk_frames(T, views_per_chunk):
    """Index lists, each starting with frame 0."""
    if T <= 1:
        return [[0]]
    per = max(1, views_per_chunk - 1)
    rest = list(range(1, T))
    return [[0] + rest[i:i + per] for i in range(0, len(rest), per)]


def encode_views(vae, images, ph, pw):
    """IMAGE [T,H,W,3] -> list of [1,16,1,h,w] raw VAE means, one per frame (each view encoded alone)."""
    lat = []
    for i in range(images.shape[0]):
        im = images[i:i + 1, ..., :3].movedim(-1, 1).float()
        im = F.interpolate(im, size=(ph, pw), mode="bicubic", align_corners=False, antialias=True).clamp(0, 1)
        lat.append(vae.encode(im.movedim(1, -1)))
    return lat


def to_geometry(chunks_out, T, H, W, ph, pw):
    """Merged per-frame predictions -> DA3_GEOMETRY at the source size (+ extras)."""
    sx, sy = W / pw, H / ph
    depth = torch.zeros(T, H, W)
    conf = torch.zeros(T, H, W)
    sky = torch.zeros(T, H, W)
    K = torch.zeros(1, T, 3, 3)
    w2c = torch.zeros(1, T, 4, 4)
    for f, p in chunks_out.items():
        z = p["pts_cam"][..., 2].float().cpu()
        depth[f] = F.interpolate(z[None, None], size=(H, W), mode="bilinear", align_corners=False)[0, 0]
        conf[f] = F.interpolate(p["conf"].float().cpu()[None, None], size=(H, W), mode="bilinear", align_corners=False)[0, 0]
        sky[f] = F.interpolate((~p["mask"]).float().cpu()[None, None], size=(H, W), mode="nearest")[0, 0]
        k = p["K"].float().cpu().clone()
        k[0, 0] *= sx
        k[0, 2] *= sx
        k[1, 1] *= sy
        k[1, 2] *= sy
        K[0, f] = k
        R, t = p["rot"].float().cpu(), p["trans"].float().cpu()
        E = torch.eye(4)
        E[:3, :3] = R.T
        E[:3, 3] = -R.T @ t
        w2c[0, f] = E
    return {"depth": depth, "intrinsics": K, "extrinsics": w2c, "sky": sky, "conf": conf,
            "intrinsics_at_frames": True, "source": "genmap", "units": "metres"}


def align_scale(ref_depth0, depth0):
    m = torch.isfinite(ref_depth0) & torch.isfinite(depth0) & (ref_depth0 > 0) & (depth0 > 0)
    if m.sum() < 16:
        return 1.0
    return float(torch.median(ref_depth0[m] / depth0[m]))


def genmap_geometry(model_patcher, vae, heads, images, long_side=512, views_per_chunk=4, progress=None):
    import comfy.model_management as mm
    T, H, W = images.shape[0], images.shape[1], images.shape[2]
    ph, pw = process_size(H, W, long_side)
    raw = encode_views(vae, images, ph, pw)
    mm.load_models_gpu([model_patcher])
    base = model_patcher.model
    dm = base.diffusion_model
    device = model_patcher.load_device
    dtype = base.get_dtype()
    if getattr(base, "manual_cast_dtype", None) is not None:
        dtype = base.manual_cast_dtype
    ctx = empty_context(512)
    chunks = chunk_frames(T, views_per_chunk)
    merged, ref0 = {}, None
    for ci, idx in enumerate(chunks):
        lat = torch.cat([raw[i] for i in idx], 2).to(device)
        lat = base.latent_format.process_in(lat)
        out = run_genmap(dm, heads, lat, ctx, dtype)
        r = 1.0
        if ref0 is None:
            ref0 = out["pts_cam"][0][..., 2].float()
        else:
            r = align_scale(ref0, out["pts_cam"][0][..., 2].float())
        for j, f in enumerate(idx):
            if f in merged:
                continue
            merged[f] = {"pts_cam": out["pts_cam"][j] * r, "conf": out["conf"][j], "mask": out["mask"][j],
                         "K": out["K"][j], "rot": out["rot"][j], "trans": out["trans"][j] * r}
        if progress is not None:
            progress(ci + 1, len(chunks))
    return to_geometry(merged, T, H, W, ph, pw), (ph, pw), len(chunks)


def depth_preview(geom):
    d = geom["depth"]
    out = []
    for i in range(d.shape[0]):
        x = d[i]
        valid = geom["sky"][i] < 0.5
        v = x[valid] if valid.any() else x.flatten()
        lo, hi = torch.quantile(v.float(), 0.02), torch.quantile(v.float(), 0.98)
        n = 1 - ((x - lo) / (hi - lo + 1e-6)).clamp(0, 1)
        n = torch.where(valid, n, torch.zeros_like(n))
        out.append(n[..., None].repeat(1, 1, 3))
    return torch.stack(out)
