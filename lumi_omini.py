# lumi_omini.py
#
# LumiOmini relighting: move, dim, recolour, switch on or off the lamps in one indoor picture. "LumiOmini: Spatially-Grounded
# Interactive Lighting Editing for Indoor Images" (arXiv 2612.43471), weights jiuhao/LumiOmini on Hugging Face (Apache-2.0),
# a rank-64 LoRA for FLUX.2 [klein] base 4B plus an encoder for light fields. Written from the paper and from the layout of
# the weights file; the GitHub repository has no licence, so no code is copied.
#
# Each lamp is a point in the camera's space. It lights four planes that stand at the 15, 35, 65 and 85% quantiles of the
# picture's depth, F = 2^stops * colour / max(distance^2, 0.02^2): a 12-channel picture (4 planes x RGB). Lamps add up. The
# model reads [noise | source picture | E(F_source) | E(F_target) - E(F_source)], with position ids (16 role + 0, y, x, role).
#
# Where paper, public code and weights disagree, the weights decide:
#   - the public code builds a small 4-layer encoder, but the file holds a FLUX.2 VAE encoder with 12 inputs, batch-norm
#     statistics included ("adapted from the RGB VAE encoder", section 3.1.2). That is what runs here.
#   - log(1 + F / a) uses a = 1.0 from the file (0.1 is the code's fallback).
#   - the paper shifts the starting noise by a fixed random sign projection of the light change (eq. 8-9). That matrix is
#     neither printed nor in the file, and the public sampler leaves the shift out. So does this one.
# Colours are divided by their Rec. 709 luminance, as in the authors' training-data script.

import math

import torch
import torch.nn.functional as F

import comfy.model_management

LOG = "[ZLD][LumiOmini]"
PROMPT = "Relight the input image from the provided source lighting condition to the provided target lighting condition while preserving scene content."
QUANTILES = (0.15, 0.35, 0.65, 0.85)


def hex_colour(text):
    """'#rrggbb' -> linear RGB with luminance 1"""
    t = str(text).strip().lstrip("#")
    if len(t) == 3:
        t = "".join(c * 2 for c in t)
    try:
        v = [int(t[i:i + 2], 16) / 255 for i in (0, 2, 4)]
        if len(t) != 6:
            raise ValueError
    except ValueError:
        raise ValueError(f"LumiOmini Lamp: colour {text!r} should look like #ffd090.")
    lin = [x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in v]
    lum = max(1e-4, 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2])
    return [x / lum for x in lin]


def scene(geometry, width, height, frame=0):
    """(K at picture pixels, 4 plane depths, depth map)"""
    from .surfshot import parse_geometry
    if "intrinsics" not in geometry:
        print(f"{LOG} the geometry has no camera (mono mode): a 60 degree wide lens is assumed. Depth Anything 3 in multi-view mode gives one.")
    h, w = geometry["depth"].shape[-2:]
    depth, ks, _, sky = parse_geometry(geometry, h, w)
    i = min(frame, len(depth) - 1)
    d, k = depth[i].cpu(), ks[i].cpu().clone()
    ok = torch.isfinite(d) & (d > 0)
    if sky is not None:
        ok &= sky[i].cpu() < 0.5
    if int(ok.sum()) < 16:
        raise ValueError("LumiOmini: the depth map is empty.")
    v = d[ok]
    v = v[:: max(1, v.numel() // 1_000_000)]
    planes = torch.quantile(v, torch.tensor(QUANTILES))
    k[0] *= width / w
    k[1] *= height / h
    return k, planes, d


def depth_at(depth, x, y, r=2):
    h, w = depth.shape
    i, j = min(h - 1, max(0, int(y * h))), min(w - 1, max(0, int(x * w)))
    p = depth[max(0, i - r):i + r + 1, max(0, j - r):j + r + 1]
    p = p[torch.isfinite(p) & (p > 0)]
    if not p.numel():
        raise ValueError(f"LumiOmini: there is no depth at x {x:.2f}, y {y:.2f}. Type a depth for this lamp.")
    return float(p.median())


def light_field(height, width, k, planes, position, gain, colour):
    """[1, 12, height, width]"""
    yy, xx = torch.meshgrid(torch.arange(height).float(), torch.arange(width).float(), indexing="ij")
    rays = torch.stack([xx, yy, torch.ones_like(xx)], -1) @ torch.linalg.inv(k.double()).float().T
    out = []
    for z in planes.tolist():
        d2 = (z * rays - torch.tensor(position, dtype=torch.float32)).square().sum(-1).clamp_min(0.02 ** 2)
        out += [gain * c / d2 for c in colour]
    return torch.stack(out)[None]


def fields(lamps, geometry, width, height):
    """Source and target fields plus a line of text for each lamp."""
    if not lamps:
        raise ValueError("LumiOmini: connect at least one LumiOmini Lamp. A lamp you leave alone needs an entry too, so that the model knows it is there.")
    k, planes, depth = scene(geometry, width, height)
    inv = torch.linalg.inv(k.double()).float()

    def point(x, y, z):
        return (z * (inv @ torch.tensor([x * width, y * height, 1.0]))).tolist()
    src, tgt, notes = torch.zeros(1, 12, height, width), torch.zeros(1, 12, height, width), []
    for i, l in enumerate(lamps):
        z = l["depth"] if l["depth"] > 0 else depth_at(depth, l["x"], l["y"])
        x1, y1 = (l["x"] if l["to_x"] < 0 else l["to_x"]), (l["y"] if l["to_y"] < 0 else l["to_y"])
        if l["on_before"]:
            src += light_field(height, width, k, planes, point(l["x"], l["y"], z), 1.0, (1.0, 1.0, 1.0))
        if l["on_after"]:
            tgt += light_field(height, width, k, planes, point(x1, y1, z * l["depth_scale"]), 2.0 ** l["stops"], hex_colour(l["colour"]))
        notes.append(f"lamp {i + 1}: depth {z:.2f}" + ("" if l["on_before"] else ", was off") + ("" if l["on_after"] else ", goes off"))
    return src, tgt, notes, planes


class FieldEncoder(torch.nn.Module):
    """12-channel light field [B,12,H,W] -> tokens laid out as a FLUX.2 latent [B,128,H/16,W/16]."""

    def __init__(self, sd):
        super().__init__()
        from comfy.diffusers_convert import convert_vae_state_dict
        from comfy.ldm.modules.diffusionmodules.model import Encoder
        p = "conditioner.encoder."
        if p + "normalizer.mean" not in sd or p + "bn.running_mean" not in sd:
            raise ValueError("This is not a LumiOmini checkpoint: it has no light-field encoder. Use lumiomini_g2_ft.safetensors from jiuhao/LumiOmini.")
        net = {k[len(p):]: v.float() for k, v in sd.items() if k.startswith((p + "encoder.", p + "quant_conv."))}
        ch = net["encoder.conv_in.weight"].shape[0]
        downs = 1 + max(int(k.split(".")[2]) for k in net if k.startswith("encoder.down_blocks."))
        mult = [net[f"encoder.down_blocks.{i}.resnets.0.conv1.weight"].shape[0] // ch for i in range(downs)]
        res = 1 + max(int(k.split(".")[4]) for k in net if k.startswith("encoder.down_blocks.0.resnets."))
        z = net["encoder.conv_out.weight"].shape[0] // 2
        self.encoder = Encoder(double_z=True, z_channels=z, resolution=256, in_channels=net["encoder.conv_in.weight"].shape[1], out_ch=3, ch=ch,
                               ch_mult=mult, num_res_blocks=res, attn_resolutions=[], dropout=0.0)
        self.quant_conv = torch.nn.Conv2d(2 * z, 2 * z, 1)
        net = convert_vae_state_dict(net)
        self.load_state_dict(net, strict=True)
        for n, k in (("mean", "normalizer.mean"), ("std", "normalizer.std"), ("bn_mean", "bn.running_mean"), ("bn_var", "bn.running_var")):
            self.register_buffer(n, sd[p + k].float().reshape(1, -1, 1, 1))
        self.scale = float(sd[p + "normalizer.log_scale"].float().flatten()[0])

    def forward(self, f):
        x = (torch.log1p(f.float().clamp_min(0) / self.scale) - self.mean) / self.std.clamp_min(1e-6)
        z = self.quant_conv(self.encoder(x)).chunk(2, 1)[0]
        z = F.pixel_unshuffle(z, 2)
        return (z - self.bn_mean) / (self.bn_var + 1e-4).sqrt()


def tokens(sd, src, tgt, device):
    enc = FieldEncoder(sd).eval().to(device)
    with torch.no_grad():
        a, b = enc(src.to(device)), enc(tgt.to(device))
    role = lambda n: sd[f"conditioner.{n}"].float().reshape(1, -1, 1, 1).to(a)
    return (a + role("source_role")).cpu(), (b - a + role("delta_role")).cpu()


def lora_keys(sd):
    """The LoRA half under the names ComfyUI's loader reads."""
    out = {}
    for k, v in sd.items():
        if ".lora_" in k:
            k = k.replace(".lora_A.default.", ".lora_A.").replace(".lora_B.default.", ".lora_B.")
            for p in ("pipe.dit.", "dit.base_model.model.", "dit."):
                if k.startswith(p):
                    k = k[len(p):]
                    break
            out["transformer." + k] = v
    return out


def sigmas(steps, seq):
    g = math.exp(0.5 + 0.65 * max(0.0, min(1.0, (seq - 256) / (4096 - 256))))
    t = torch.linspace(1, 0, steps + 1)
    return g * t / (1 + (g - 1) * t)


def apply_relight(model, positive, source_latent, geometry, lamps, sd, strength=1.0, steps=32):
    """(model, positive, sigmas, preview, report)"""
    import comfy.lora
    import comfy.lora_convert
    import node_helpers
    dm = model.model.diffusion_model
    params = getattr(dm, "params", None)
    if params is None or getattr(params, "in_channels", 0) != 128 or len(getattr(params, "axes_dim", ())) != 4:
        raise ValueError("LumiOmini works on FLUX.2 [klein] base 4B: connect that model.")
    z = source_latent[:1]
    if z.ndim != 4 or z.shape[1] != 128:
        raise ValueError("LumiOmini: encode the picture with the FLUX.2 VAE.")
    h, w = z.shape[-2] * 16, z.shape[-1] * 16
    src, tgt, notes, planes = fields(lamps, geometry, w, h)
    a, d = tokens(sd, src, tgt, comfy.model_management.get_torch_device())
    m = model.clone()
    lora = lora_keys(sd)
    keys = comfy.lora.model_lora_keys_unet(m.model, {})
    loaded = comfy.lora.load_lora(comfy.lora_convert.convert_lora(lora), keys)
    used = m.add_patches(loaded, strength)
    want = sum(1 for k in lora if ".lora_A." in k)
    if want == 0 or len(used) < 1:
        raise ValueError("LumiOmini: none of the LoRA's layers fit this model. It needs FLUX.2 [klein] base 4B.")
    if len(loaded) < want:
        print(f"{LOG} {want - len(loaded)} of {want} LoRA layers did not fit this model.")
    old, step = m.get_model_object("diffusion_model.process_img"), float(params.ref_index_scale)

    def process_img(x, index=0, **kw):
        role = round(index / step) if index else 0
        img, ids = old(x, index=16 * role, **kw)
        if role:
            ids[..., 3] = role
        return img, ids
    m.add_object_patch("diffusion_model.process_img", process_img)
    raw = m.model.process_latent_out
    pos = node_helpers.conditioning_set_values(positive, {"reference_latents": [z, raw(a), raw(d)], "reference_latents_method": "index"})
    show = torch.log1p(torch.cat([src, tgt], -1)).view(4, 3, h, 2 * w).mean(0)
    show = (show / show.quantile(0.995) if show.numel() < 1e7 else show / show.amax()).clamp(0, 1).movedim(0, -1)[None]
    notes.append("planes at depth " + ", ".join(f"{p:.2f}" for p in planes.tolist()) + f"; {len(loaded)} LoRA layers")
    print(f"{LOG} " + "; ".join(notes))
    return m, pos, sigmas(int(steps), z.shape[-1] * z.shape[-2]), show, "\n".join(notes)
