# evs.py
#
# EVS, the Encapsulated Video Synthesizer (arXiv 2507.13753): refine an existing
# video with an image model, with a short video-model pass "encapsulated" in the
# middle of the image model's run to restore temporal consistency.
#
#   1. image model, SDEdit on every frame: noise to the start of the image
#      schedule (image_denoise) and denoise until switch_steps steps are left;
#      keep the clean prediction x0_I.
#   2. video model: x0_I (as a video) noised to the video schedule's start
#      (video_denoise), video_steps steps; keep the clean prediction x0_IV.
#   3. image model: x0_IV re-noised to the switch point (fresh noise or an
#      inversion with the image model) and the last switch_steps steps run.
#
# The paper's two models share the SD1.5 VAE, so latents pass straight across.
# Here the frames are decoded and re-encoded at each hand-over, so any image
# model and any video model can be combined (e.g. Qwen-Image 2.1 or MOSS with
# LTX-2 or H3).

import torch

import comfy.model_management
import comfy.sample
import comfy.samplers
import comfy.utils

LOG = "[ZLD]"


def _sigmas(model, steps, scheduler="simple"):
    return comfy.samplers.calculate_sigmas(model.get_model_object("model_sampling"), scheduler, steps).cpu()


def _run(model, positive, negative, cfg, latent, sigmas, seed, noise=None, add_noise=True):
    """Sample `latent` over `sigmas`; returns (final latent, clean prediction of the last step), both decoded-space latents."""
    store = {}

    def cb(step, x0, x, total):
        store["x0"] = x0

    if add_noise:
        noise = noise if noise is not None else comfy.sample.prepare_noise(latent, seed)
    else:
        noise = torch.zeros_like(latent)
    sampler = comfy.samplers.sampler_object("euler")
    out = comfy.sample.sample_custom(model, noise, cfg, sampler, sigmas, positive, negative, latent,
                                     callback=cb, disable_pbar=True, seed=seed)
    x0 = store.get("x0", None)
    if x0 is None:
        x0 = out
    else:
        x0 = model.model.process_latent_out(x0.to(out.device, torch.float32))
    return out, x0.to(out.dtype)


def _encode_frames(vae, frames, batch):
    outs = []
    for a in range(0, frames.shape[0], batch):
        outs.append(vae.encode(frames[a:a + batch, :, :, :3]))
    return torch.cat(outs)


def _decode_frames(vae, lat, batch):
    outs = []
    for a in range(0, lat.shape[0], batch):
        img = vae.decode(lat[a:a + batch])
        if img.ndim == 5:
            img = img.reshape(-1, *img.shape[-3:])
        outs.append(img)
    return torch.cat(outs)


def _decode_video(vae, lat):
    img = vae.decode(lat)
    if img.ndim == 5:
        img = img.reshape(-1, *img.shape[-3:])
    return img


def _is_h3(model):
    return "minimax" in type(model.model.diffusion_model).__name__.lower()


def _video_latent(vae, frames, model):
    v = vae.encode(frames[:, :, :, :3])
    if v.ndim == 4:                                  # [T, C, H, W] from a per-frame VAE -> [1, C, T, H, W]
        v = v.permute(1, 0, 2, 3)[None]
    if _is_h3(model):
        import comfy.nested_tensor as _cnt
        from comfy_extras.nodes_minimax_h3 import temporal_shape
        from .h3 import h3_frame_count
        _, _, audio_t = temporal_shape(h3_frame_count(v.shape[2]))
        audio = torch.zeros([v.shape[0], 32, 2, audio_t], device=v.device, dtype=v.dtype)
        return _cnt.NestedTensor((v, audio))
    return v


def _video_part(lat):
    return lat.unbind()[0] if getattr(lat, "is_nested", False) else lat


def evs_refine(frames, image_model, image_positive, image_negative, image_vae, image_cfg,
               video_model, video_positive, video_negative, video_vae, video_cfg,
               image_steps, image_denoise, switch_steps, video_steps, video_denoise, video_run_steps,
               renoise, seed, frame_batch, same_noise):
    n = frames.shape[0]
    # stage 1: image model, SDEdit to the switch point
    sig_i = _sigmas(image_model, image_steps)
    start_i = max(0, min(image_steps - 1, int(round(image_steps * (1.0 - image_denoise)))))
    switch_i = max(start_i + 1, image_steps - int(switch_steps))
    lat_i = _encode_frames(image_vae, frames, frame_batch)
    if same_noise:
        noise_i = comfy.sample.prepare_noise(lat_i[:1], seed).repeat(n, *([1] * (lat_i.ndim - 1)))
    else:
        noise_i = comfy.sample.prepare_noise(lat_i, seed)
    x0s = []
    for a in range(0, n, frame_batch):
        _, x0 = _run(image_model, image_positive, image_negative, image_cfg, lat_i[a:a + frame_batch],
                     sig_i[start_i:switch_i + 1], seed, noise=noise_i[a:a + frame_batch])
        x0s.append(x0)
    x0_I = torch.cat(x0s)
    print(f"{LOG}[EVS] image model: steps {start_i}..{switch_i} of {image_steps} on {n} frames")

    # stage 2: video model, a few steps from video_denoise
    vid_frames = _decode_frames(image_vae, x0_I, frame_batch)
    lat_v = _video_latent(video_vae, vid_frames, video_model)
    sig_v = _sigmas(video_model, video_steps)
    start_v = max(0, min(video_steps - 1, int(round(video_steps * (1.0 - video_denoise)))))
    end_v = min(video_steps, start_v + max(1, int(video_run_steps)))
    if getattr(lat_v, "is_nested", False):
        import comfy.nested_tensor as _cnt
        noise_v = _cnt.NestedTensor([comfy.sample.prepare_noise(t, seed + 1) for t in lat_v.unbind()])
    else:
        noise_v = comfy.sample.prepare_noise(lat_v, seed + 1)
    out_v, x0_V = _run(video_model, video_positive, video_negative, video_cfg, lat_v, sig_v[start_v:end_v + 1],
                       seed + 1, noise=noise_v)
    if end_v >= video_steps:
        x0_V = out_v
    x0_V = _video_part(x0_V)
    print(f"{LOG}[EVS] video model: steps {start_v}..{end_v} of {video_steps}")
    vframes = _decode_video(video_vae, x0_V)[:n]
    if vframes.shape[1:3] != frames.shape[1:3]:
        vframes = comfy.utils.common_upscale(vframes.movedim(-1, 1), frames.shape[2], frames.shape[1], "bilinear",
                                             "disabled").movedim(1, -1)

    # stage 3: back to the image model for the last steps
    lat_iv = _encode_frames(image_vae, vframes, frame_batch)
    tail = sig_i[switch_i:]
    outs = []
    for a in range(0, n, frame_batch):
        z = lat_iv[a:a + frame_batch]
        if renoise == "inversion":
            z = _invert(image_model, image_negative if image_negative is not None else image_positive, z, tail)
            out, _ = _run(image_model, image_positive, image_negative, image_cfg, z, tail, seed, add_noise=False)
        else:
            out, _ = _run(image_model, image_positive, image_negative, image_cfg, z, tail, seed + 2,
                          noise=noise_i[a:a + frame_batch])
        outs.append(out)
    lat_out = torch.cat(outs)
    print(f"{LOG}[EVS] image model: last {len(tail) - 1} steps ({renoise})")
    return _decode_frames(image_vae, lat_out, frame_batch), lat_out


class _InvertSampler(comfy.samplers.Sampler):
    """Euler inversion from sigma 0 up to sigmas[0] (sigmas given high -> low)."""

    def __init__(self, cond_key="positive"):
        self.cond_key = cond_key

    def sample(self, model_wrap, sigmas, extra_args, callback, noise, latent_image=None, denoise_mask=None,
               disable_pbar=False):
        x = latent_image.clone()
        s_in = x.new_ones([x.shape[0]])
        n = len(sigmas) - 1
        for k in range(n, 0, -1):
            sa, sb = float(sigmas[k]), float(sigmas[k - 1])
            se = sigmas[k] if sa > 0 else sigmas[k - 1]
            x0 = model_wrap(x, se * s_in, **extra_args)
            x = x + (sb - sa) * (x - x0) / float(se)
        return x


def _invert(model, cond, latent, sigmas):
    g = comfy.samplers.CFGGuider(model)
    g.inner_set_conds({"positive": cond})
    g.set_cfg(1.0)
    z = g.sample(torch.zeros_like(latent), latent, _InvertSampler(), sigmas, disable_pbar=True, seed=0)
    # z is the noisy latent at sigmas[0] (process_latent_in/out are exact inverses around the loop).
    # The sampler will apply noise_scaling(sigma0, 0, z), which for flow models is (1 - sigma0) * z.
    import comfy.model_sampling as MS
    ms = model.get_model_object("model_sampling")
    if isinstance(ms, MS.CONST):
        z = z / max(1.0 - float(sigmas[0]), 1e-4)
    return z
