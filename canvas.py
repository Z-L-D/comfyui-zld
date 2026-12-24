# canvas.py
#
# High-resolution samplers that grow the canvas during one sampling run.
#
#   lift_state         the shared step: split the sampler state x_s into its clean estimate x0 and its noise
#                      eps = (x_s - (1 - s) x0) / s, resample x0 with an EWA / bicubic filter and eps with
#                      Splat Resample's integral noise (children stay unit white noise and sum to the parent),
#                      and put them back together at the new size: x'_s = (1 - s) up(x0) + s up(eps).
#                      The trajectory keeps its own noise, so the high-res run continues the low-res one
#                      instead of re-rolling its detail (fresh noise is an option).
#
#   X0LiftSampler      two stages, after ComfyUI-H3-SelfLift-DualStage: low-res steps, lift the predicted x0
#                      (latent EWA / bicubic, a latent upscale model such as MiniMax H3's, or a pixel upscale
#                      model through the VAE), re-noise to the split sigma, finish at full resolution.
#
#   ProgressiveCanvas  any number of stages (for example 1x -> 2x -> 4x) along one schedule. Every lifted stage
#                      can be anchored to its parent: where the low frequencies of the current x0 drift from the
#                      parent's (upsampled) x0 by more than a tolerance, they are pulled back to the parent's.
#                      CanvasDrift (arXiv 2612.06508) checks fine regions against the coarse parent with
#                      early-block features; this check is in latent space on the low band, which needs no
#                      model hooks. An optional second guider runs the top stage (for example one built from a
#                      Checkerboard-patched model, where most of a 4K canvas is calm).
#
#   CanvasDriftSampler after CanvasDrift (arXiv 2612.06508), for image models: at every step a coarse full-scene
#                      proposal at the base resolution and fine proposals on base-sized tiles of the current
#                      canvas. Each tile is checked against its coarse parent (low-band cosine); rejected tiles
#                      keep their fine detail on the coarse structure. A consistency drift then lets the coarse
#                      scale correct only the low-band disagreement left in the merged canvas. The canvas grows
#                      on the steps the plan says (1x, 2x, 4x...). The paper uses local attention with global
#                      positions inside one forward pass; ComfyUI has no generic hook for that, so the fine
#                      proposals are separate tile calls (each tile sees itself as a whole image) and the global
#                      layout comes from the coarse proposal and the drift.

import math

import torch
import torch.nn.functional as F

import comfy.model_management
import comfy.nested_tensor
import comfy.samplers
import comfy.utils

from .guidance_utils import split, join
from .sampler_wrappers import WrappedSampler, GuiderProxy
from .splat_resample import resample_clean, resample_noise

LOG = "[ZLD][Canvas]"


# ----------------------------------------------------------------------------
# state plumbing
# ----------------------------------------------------------------------------

class _Capture(WrappedSampler):
    """Runs the inner sampler, keeps its raw final state and the last x0 it reported."""

    def __init__(self, inner, holder, x0_fn=None):
        super().__init__(inner)
        self.holder = holder
        self.x0_fn = x0_fn

    def sample(self, model_wrap, sigmas, extra_args, callback, noise, latent_image=None, denoise_mask=None,
               disable_pbar=False):
        h = self.holder
        h["shapes"] = getattr(model_wrap.inner_model, "latent_shapes", None)
        h["ms"] = model_wrap.inner_model.model_sampling
        h["model"] = model_wrap.inner_model

        def cb(step, x0, x, tot):
            h["x0"] = x0
            if callback is not None:
                callback(step, x0, x, tot)
        mw = model_wrap
        if self.x0_fn is not None:
            fn = self.x0_fn

            def call(g, x, sigma, model_options, seed):
                return fn(x, sigma, g(x, sigma, model_options=model_options, seed=seed), h)
            mw = GuiderProxy(model_wrap, call)
        r = self.inner.sample(mw, sigmas, extra_args, cb, noise, latent_image, denoise_mask, disable_pbar)
        ms = h["ms"]
        g = ms.inverse_noise_scaling(sigmas[-1:].to(r.device), torch.ones_like(r))
        h["x"] = r / g
        h["sigma"] = float(sigmas[-1])
        return r


def run_segment(guider, sampler, noise, latent, sigmas, seed, callback=None, disable_pbar=False, x0_fn=None):
    """guider.sample on one slice of the schedule. Returns the holder: x (model-space state, packed for AV),
    x0 (last x0 seen), shapes, ms, model, out (the normal LATENT samples)."""
    h = {}
    out = guider.sample(noise, latent, _Capture(sampler, h, x0_fn), sigmas, callback=callback,
                        disable_pbar=disable_pbar, seed=seed)
    h["out"] = out
    return h


def to_raw(model, parts):
    """Model-space parts -> the LATENT samples form guider.sample expects (NestedTensor for AV)."""
    if len(parts) > 1:
        packed, shp = comfy.utils.pack_latents(list(parts))
        raw = model.process_latent_out(packed.float())
        return comfy.nested_tensor.NestedTensor(comfy.utils.unpack_latents(raw, shp))
    return model.process_latent_out(parts[0].float())


def nested_or_plain(parts):
    return comfy.nested_tensor.NestedTensor(list(parts)) if len(parts) > 1 else parts[0]


def noise_of(x, x0, sigma, ms):
    s_ns = float(getattr(ms, "noise_scale", 1.0))
    return (x.float() - (1.0 - sigma) * x0.float()) / max(sigma * s_ns, 1e-8)


def round_hw(h, w, mult=2):
    return max(mult, int(round(h / mult)) * mult), max(mult, int(round(w / mult)) * mult)


def lift_state(x, x0, sigma, ms, shapes, out_hw, clean_mode="ewa", noise_mode="splat", gen=None, x0_up=None):
    """Lift a flow state to a new spatial size. Returns (eps parts, x0 parts) in model space; only the first
    (image / video) part is resized, the others (audio) pass through. x0_up: an already lifted x0 for the
    first part (from an upscale model)."""
    px, p0 = split(x, shapes), split(x0, shapes)
    eps_parts, x0_parts = [], []
    for i, (a, b) in enumerate(zip(px, p0)):
        e = noise_of(a, b, sigma, ms)
        if i == 0:
            H, W = a.shape[-2], a.shape[-1]
            box = (0.0, 0.0, float(W), float(H))
            if x0_up is not None:
                b2 = x0_up.to(b.device, torch.float32)
            elif clean_mode == "ewa":
                b2 = resample_clean(b.float(), box, out_hw, "ewa", recon_sigma=0.5, prefilter_sigma=0.5)
            else:
                b2 = resample_clean(b.float(), box, out_hw, clean_mode)
            e2 = resample_noise(e, box, out_hw, noise_mode, gen)
            eps_parts.append(e2.to(a.dtype))
            x0_parts.append(b2.to(a.dtype))
        else:
            eps_parts.append(e.to(a.dtype))
            x0_parts.append(b.to(a.dtype))
    return eps_parts, x0_parts


def blend_noise(splat, fresh, share):
    share = float(min(1.0, max(0.0, share)))
    return math.sqrt(share) * splat + math.sqrt(1.0 - share) * fresh


# ----------------------------------------------------------------------------
# upscale models for the lifted x0
# ----------------------------------------------------------------------------

def upscale_x0_with_model(model, x0_part, out_hw, latent_upscale_model=None, upscale_model=None, vae=None):
    """x0_part: model-space image [B, C, H, W] or video [B, C, T, H, W]. Returns model-space x0 at out_hw."""
    raw = model.process_latent_out(x0_part.float())
    oh, ow = out_hw
    if latent_upscale_model is not None:
        um = latent_upscale_model
        comfy.model_management.load_models_gpu([um])
        dev, dt = um.load_device, um.model_dtype()
        vid = raw if raw.ndim == 5 else raw.unsqueeze(2)
        try:
            up = um.model(vid.to(dev, dt), (vid.shape[2], oh, ow))          # MiniMax H3 style: (latent, size)
        except TypeError:
            if vae is None or not hasattr(getattr(vae, "first_stage_model", None), "per_channel_statistics"):
                raise ValueError(f"{LOG} this latent upscale model needs the VAE (LTX-2 style) or takes a size (H3)")
            stats = vae.first_stage_model.per_channel_statistics      # LTX-2 style: fixed 2x, normalised latents
            up = stats.normalize(um.model(stats.un_normalize(vid.to(dev, dt))))
        up = up.to(comfy.model_management.intermediate_device(), torch.float32)
        if up.shape[-2:] != (oh, ow):
            up = resample_clean(up, (0, 0, up.shape[-1], up.shape[-2]), (oh, ow), "bicubic")
        if raw.ndim == 4:
            up = up[:, :, 0]
        return model.process_latent_in(up)
    if upscale_model is not None:
        if vae is None:
            raise ValueError(f"{LOG} the pixel upscale model needs the VAE")
        if raw.ndim != 4:
            raise ValueError(f"{LOG} the pixel upscale model path is for image latents; use a latent upscale model "
                             f"or the latent filters for video")
        from comfy_extras.nodes_upscale_model import ImageUpscaleWithModel
        img = vae.decode(raw)
        if img.ndim == 5:
            img = img.reshape(-1, *img.shape[-3:])
        res = ImageUpscaleWithModel.execute(upscale_model, img)
        img2 = res[0] if isinstance(res, tuple) else res.result[0]
        comp = vae.spacial_compression_encode() if hasattr(vae, "spacial_compression_encode") else 8
        H_target, W_target = oh * comp, ow * comp
        img2 = comfy.utils.common_upscale(img2.movedim(-1, 1), W_target, H_target, "lanczos", "disabled").movedim(1, -1)
        enc = vae.encode(img2[..., :3])
        if enc.shape[-2:] != (oh, ow):
            enc = resample_clean(enc.float(), (0, 0, enc.shape[-1], enc.shape[-2]), (oh, ow), "bicubic")
        return model.process_latent_in(enc.float())
    raise ValueError(f"{LOG} no upscale model given")


# ----------------------------------------------------------------------------
# X0 Lift
# ----------------------------------------------------------------------------

def x0_lift(guider, sampler, sigmas, noise, latent, seed, split_step, scale, clean_mode="ewa",
            noise_mode="splat", fresh_share=0.0, high_sampler=None, latent_upscale_model=None, upscale_model=None,
            vae=None, callback=None, disable_pbar=False):
    n = len(sigmas) - 1
    k = int(min(max(1, split_step), n - 1))
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 911)
    h = run_segment(guider, sampler, noise, latent, sigmas[:k + 1], seed, callback, disable_pbar)
    s = float(sigmas[k])
    first = split(h["x"], h["shapes"])[0]
    H, W = first.shape[-2], first.shape[-1]
    out_hw = round_hw(H * scale, W * scale)
    x0_up = None
    if latent_upscale_model is not None or upscale_model is not None:
        x0_up = upscale_x0_with_model(h["model"], split(h["x0"], h["shapes"])[0], out_hw,
                                      latent_upscale_model, upscale_model, vae)
        out_hw = tuple(x0_up.shape[-2:])
    eps, x0 = lift_state(h["x"], h["x0"], s, h["ms"], h["shapes"], out_hw, clean_mode,
                         "splat" if noise_mode != "fresh" else "fresh", gen, x0_up)
    if noise_mode == "splat + fresh" and fresh_share > 0:
        fr = torch.randn(eps[0].shape, generator=gen).to(eps[0].device, eps[0].dtype)
        eps[0] = blend_noise(eps[0], fr, 1.0 - fresh_share)
    print(f"{LOG}[X0Lift] {W}x{H} -> {out_hw[1]}x{out_hw[0]} latent at step {k}/{n} (sigma {s:.4f}); x0 "
          f"{'upscale model' if x0_up is not None else clean_mode}, noise {noise_mode}")
    h2 = run_segment(guider, high_sampler or sampler, nested_or_plain(eps), to_raw(h["model"], x0), sigmas[k:],
                     seed, _offset(callback, k), disable_pbar)
    return h2["out"], h["out"]


def _offset(callback, k):
    if callback is None:
        return None
    return lambda step, x0, x, tot: callback(step + k, x0, x, tot + k)


# ----------------------------------------------------------------------------
# Progressive Canvas
# ----------------------------------------------------------------------------

def parse_plan(text, n, base_scale=1.0):
    """'2@0.3, 4@0.6' -> [(step, scale)] sorted by step (steps in 1..n-1), scales growing. A bare number list
    '1,2,4,4' is one scale per step (CanvasDrift style); it is converted to change points."""
    t = (text or "").strip()
    if not t:
        return []
    items = [p.strip() for p in t.replace(";", ",").split(",") if p.strip()]
    pts = []
    if all("@" not in p for p in items):
        scales = [float(p) for p in items]
        scales = (scales + [scales[-1]] * n)[:n]
        for i in range(1, n):
            if abs(scales[i] - scales[i - 1]) > 1e-6:
                pts.append((i, scales[i]))
        return pts
    for p in items:
        a, b = p.split("@")
        f = float(b)
        step = int(round(f * n)) if f <= 1.0 else int(f)
        pts.append((min(max(1, step), n - 1), float(a)))
    pts.sort()
    out = []
    for st, sc in pts:
        if out and out[-1][0] == st:
            out[-1] = (st, sc)
        else:
            out.append((st, sc))
    return out


def lowpass_to(x, small_hw, out_hw):
    """down to small_hw (EWA prefilter) then back up (bicubic): the band the parent can see."""
    H, W = x.shape[-2], x.shape[-1]
    d = resample_clean(x.float(), (0, 0, W, H), small_hw, "ewa")
    return resample_clean(d, (0, 0, small_hw[1], small_hw[0]), out_hw, "bicubic")


def _smooth_map(m, k=3):
    lead = m.shape[:-2]
    y = F.avg_pool2d(m.reshape(-1, 1, *m.shape[-2:]), k, 1, k // 2, count_include_pad=False)
    return y.reshape(*lead, *m.shape[-2:])


def anchor_x0(x0, parent_up, parent_hw, tol, strength):
    """Pull the low band of x0 back to the parent's where it drifted. Returns (x0', fraction anchored)."""
    L = lowpass_to(x0, parent_hw, x0.shape[-2:])
    diff = parent_up.float() - L
    std = parent_up.float().flatten(2).std(-1).clamp_min(1e-6).view(*parent_up.shape[:2], *([1] * (x0.ndim - 2)))
    drift = (diff / std).abs().mean(1, keepdim=True)
    drift = _smooth_map(drift)
    m = ((drift - tol) / max(tol, 1e-6)).clamp(0.0, 1.0)
    return (x0.float() + strength * m * diff).to(x0.dtype), float((m > 0).float().mean())


def progressive_canvas(guider, sampler, sigmas, noise, latent, seed, plan, clean_mode="ewa", noise_mode="splat",
                       anchor=True, anchor_tol=0.35, anchor_strength=1.0, anchor_until=0.0, top_guider=None,
                       callback=None, disable_pbar=False):
    n = len(sigmas) - 1
    pts = parse_plan(plan, n)
    if not pts:
        raise ValueError(f"{LOG}[Progressive] the plan has no stage after the first; e.g. '2@0.35, 4@0.6'")
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 1213)
    bounds = [0] + [p[0] for p in pts] + [n]
    scales = [1.0] + [p[1] for p in pts]
    cur_noise, cur_latent = noise, latent
    h = None
    parent = None
    base_hw = None
    out = None
    for si in range(len(bounds) - 1):
        a, b = bounds[si], bounds[si + 1]
        if b <= a:
            continue
        g = top_guider if (top_guider is not None and si == len(bounds) - 2 and si > 0) else guider
        x0_fn = None
        if anchor and parent is not None:
            p_up, p_hw = parent
            stats = {"n": 0, "frac": 0.0}

            def x0_fn(x, sigma, x0, hold, _p=p_up, _hw=p_hw, _st=stats):
                s = float(sigma.flatten()[0]) if torch.is_tensor(sigma) else float(sigma)
                if s < anchor_until:
                    return x0
                parts = split(x0, hold.get("shapes"))
                v = parts[0]
                if v.shape[-2:] != _p.shape[-2:]:
                    return x0
                v2, fr = anchor_x0(v, _p.to(v.device), _hw, anchor_tol, anchor_strength)
                _st["n"] += 1
                _st["frac"] += fr
                return join([v2] + list(parts[1:]), x0, hold.get("shapes"))
        h = run_segment(g, sampler, cur_noise, cur_latent, sigmas[a:b + 1], seed, _offset(callback, a),
                        disable_pbar, x0_fn)
        if x0_fn is not None and stats["n"]:
            print(f"{LOG}[Progressive] stage {si}: parent anchor touched {100 * stats['frac'] / stats['n']:.1f}% of "
                  f"the canvas on average over {stats['n']} calls")
        out = h["out"]
        if si == len(bounds) - 2:
            break
        first = split(h["x"], h["shapes"])[0]
        H, W = first.shape[-2], first.shape[-1]
        if base_hw is None:
            base_hw = (H, W)
        new_hw = round_hw(base_hw[0] * scales[si + 1], base_hw[1] * scales[si + 1])
        s = float(sigmas[b])
        eps, x0 = lift_state(h["x"], h["x0"], s, h["ms"], h["shapes"], new_hw, clean_mode,
                             "splat" if noise_mode != "fresh" else "fresh", gen)
        parent = (x0[0].float(), (H, W))
        print(f"{LOG}[Progressive] stage {si} -> {si + 1}: {W}x{H} -> {new_hw[1]}x{new_hw[0]} latent at step {b}/{n} "
              f"(sigma {s:.4f})" + (", top stage on the second guider" if g is guider and top_guider is not None
                                     and si + 1 == len(bounds) - 2 else ""))
        cur_noise, cur_latent = nested_or_plain(eps), to_raw(h["model"], x0)
    return out


# ----------------------------------------------------------------------------
# CanvasDrift
# ----------------------------------------------------------------------------

_EULER = None


def _euler():
    global _EULER
    if _EULER is None:
        _EULER = comfy.samplers.sampler_object("euler")
    return _EULER


def denoise_once(guider, model, eps, x0, sigma, seed):
    """One guided model evaluation at sigma for the state (1 - s) x0 + s eps (model space, image [B,C,H,W]).
    Runs through guider.sample with a one-step Euler to 0, so it works with every guider. Returns x0 (model)."""
    sig = torch.tensor([float(sigma), 0.0])
    raw = model.process_latent_out(x0.float())
    out = guider.sample(eps.float(), raw, _euler(), sig, disable_pbar=True, seed=seed)
    return model.process_latent_in(out.float())


def _tiles(n, t, overlap):
    if n <= t:
        return [0]
    stride = max(1, int(round(t * (1.0 - overlap))))
    pos = list(range(0, n - t + 1, stride))
    if pos[-1] != n - t:
        pos.append(n - t)
    return pos


def _window(h, w, device):
    wy = torch.sin(math.pi * (torch.arange(h, device=device, dtype=torch.float32) + 0.5) / h).clamp_min(1e-3)
    wx = torch.sin(math.pi * (torch.arange(w, device=device, dtype=torch.float32) + 0.5) / w).clamp_min(1e-3)
    return wy[:, None] * wx[None, :]


def _cos(a, b):
    a = a.float().flatten() - a.float().mean()
    b = b.float().flatten() - b.float().mean()
    return float((a * b).sum() / (a.norm() * b.norm()).clamp_min(1e-8))


class _OneFrameModel:
    """Image models with video-style latents (Krea 2 uses Wan 2.1 latents [B, C, 1, H, W]): the canvas code works
    on [B, C, H, W]; this adds the frame axis back whenever the model is called."""

    def __init__(self, model):
        self._m = model

    def __getattr__(self, k):
        return getattr(self._m, k)

    def process_latent_in(self, z):
        return self._m.process_latent_in(z.unsqueeze(2))[:, :, 0]

    def process_latent_out(self, z):
        return self._m.process_latent_out(z.unsqueeze(2))[:, :, 0]


class _OneFrameGuider:
    def __init__(self, guider):
        self._g = guider

    def __getattr__(self, k):
        return getattr(self._g, k)

    def sample(self, noise, latent_image, sampler, sigmas, **kw):
        return self._g.sample(noise.unsqueeze(2), latent_image.unsqueeze(2), sampler, sigmas, **kw)[:, :, 0]


MAXCD_GAMMA = 0.2      # MaxCD's transition applies above this noise level (paper)


def canvas_drift(guider, sigmas, noise, latent, seed, plan, overlap=0.25, accept=0.6, detail_keep=1.0, drift=0.5,
                 noise_mode="splat", callback=None, renoise=0.0):
    if torch.is_tensor(latent) and not getattr(latent, "is_nested", False) and latent.ndim == 5 and latent.shape[2] == 1:
        g1 = _OneFrameGuider(guider)
        out = _canvas_drift(g1, _OneFrameModel(guider.model_patcher.model), sigmas, noise[:, :, 0], latent[:, :, 0],
                            seed, plan, overlap, accept, detail_keep, drift, noise_mode, callback, renoise)
        return out.unsqueeze(2)
    return _canvas_drift(guider, guider.model_patcher.model, sigmas, noise, latent, seed, plan, overlap, accept,
                         detail_keep, drift, noise_mode, callback, renoise)


def _canvas_drift(guider, model, sigmas, noise, latent, seed, plan, overlap=0.25, accept=0.6, detail_keep=1.0,
                  drift=0.5, noise_mode="splat", callback=None, renoise=0.0):
    ms = model.model_sampling
    lat = latent.float()
    if lat.ndim != 4 or getattr(latent, "is_nested", False):
        raise ValueError(f"{LOG}[CanvasDrift] image latents only (got {tuple(lat.shape)})")
    n = len(sigmas) - 1
    pts = dict(parse_plan(plan, n))
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 7)
    B, C, h0, w0 = lat.shape
    x0 = model.process_latent_in(lat) if bool(lat.abs().sum() > 0) else torch.zeros_like(lat)
    eps = noise.float().to(x0.device)
    scale = 1.0
    stats = {"calls": 0, "rejected": 0, "tiles": 0}
    for i in range(n):
        s, s1 = float(sigmas[i]), float(sigmas[i + 1])
        H, W = x0.shape[-2:]
        # coarse proposal: the whole canvas brought to the base size, noise kept white (splat)
        if (H, W) == (h0, w0):
            xc_eps, xc_x0 = eps, x0
        else:
            box = (0.0, 0.0, float(W), float(H))
            xc_x0 = resample_clean(x0, box, (h0, w0), "ewa")
            xc_eps = resample_noise(eps, box, (h0, w0), "splat", gen)
        coarse = denoise_once(guider, model, xc_eps, xc_x0, s, seed + i)
        stats["calls"] += 1
        if (H, W) == (h0, w0):
            new_x0 = coarse
        else:
            U = resample_clean(coarse, (0.0, 0.0, float(w0), float(h0)), (H, W), "bicubic")
            acc = torch.zeros_like(x0)
            wsum = torch.zeros(1, 1, H, W, device=x0.device)
            th, tw = min(h0, H), min(w0, W)
            win = _window(th, tw, x0.device)
            small = (max(2, int(round(th * h0 / H))), max(2, int(round(tw * w0 / W))))
            for ty in _tiles(H, th, overlap):
                for tx in _tiles(W, tw, overlap):
                    sl = (slice(None), slice(None), slice(ty, ty + th), slice(tx, tx + tw))
                    f = denoise_once(guider, model, eps[sl], x0[sl], s, seed + i)
                    stats["calls"] += 1
                    stats["tiles"] += 1
                    Lf = lowpass_to(f, small, (th, tw))
                    if _cos(Lf, U[sl]) < accept:
                        f = U[sl] + detail_keep * (f - Lf)       # coarse structure, fine detail
                        stats["rejected"] += 1
                    acc[sl] += f * win
                    wsum[..., ty:ty + th, tx:tx + tw] += win
            merged = acc / wsum.clamp_min(1e-8)
            # consistency drift: the coarse scale corrects only the low-band disagreement that is left
            new_x0 = merged + drift * (U - lowpass_to(merged, (h0, w0), (H, W)))
        if callback is not None:
            callback(i, new_x0, x0, n)
        e_hat = (((1.0 - s) * x0 + s * eps) - (1.0 - s) * new_x0) / max(s, 1e-8)   # the state's own noise
        if renoise > 0 and s > MAXCD_GAMMA and s1 > 0 and (H, W) != (h0, w0):
            # MaxCD (arXiv 2612.34797): fresh low-band noise where tiles overlap
            from .maxcd import coverage, renoise_overlap
            th, tw = min(h0, H), min(w0, W)
            e_hat = renoise_overlap(e_hat, coverage(_tiles(H, th, overlap), _tiles(W, tw, overlap), th, tw, H, W, x0.device), renoise, gen)
        x0, eps = new_x0, e_hat
        if s1 <= 0:
            break
        if (i + 1) in pts and abs(pts[i + 1] - scale) > 1e-6:
            scale = pts[i + 1]
            nh, nw = round_hw(h0 * scale, w0 * scale)
            box = (0.0, 0.0, float(x0.shape[-1]), float(x0.shape[-2]))
            x0 = resample_clean(x0, box, (nh, nw), "ewa")
            eps = resample_noise(eps, box, (nh, nw), "splat" if noise_mode == "splat" else "fresh", gen)
            print(f"{LOG}[CanvasDrift] step {i + 1}: canvas {box[2]:.0f}x{box[3]:.0f} -> {nw}x{nh} latent")
    print(f"{LOG}[CanvasDrift] {stats['calls']} guided calls, {stats['tiles']} tile proposals, "
          f"{stats['rejected']} rejected by the coarse check")
    return model.process_latent_out(x0)
