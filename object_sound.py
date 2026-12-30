# object_sound.py
#
# One sound track per object of an LTX-2.x video, and their placement around the listener (360 degree ambisonics or
# stereo). From "OmniEnv360" (arXiv 2612.44450, section 3.4 and appendix A). No code was published; this is written from
# the paper.
#
# From the paper:
#   * Every object has its own audio latent, with its own sentence. Its video-to-audio attention sees only the video
#     tokens inside the object's mask (mask >= 0.1, attention renormalised over them, biased towards higher values).
#   * The video never hears the object tracks, so the picture is exactly the one the native pass makes.
#   * The tracks share the native track's starting noise and schedule. In a second stage each continues from its own
#     first-stage result under the native track's noise (eq. 10; ordinary flow noising of the track's own latent is the
#     same expression).
#   * The background track sees only video tokens that no object claims.
#   * First-order ambisonics, ACN order, SN3D: (W, Y, Z, X) = s * (1, uy, uz, ux); direction = area-weighted first
#     moment of the mask within 22.5 degrees of its peak; frames without a mask go to W only.
#
# Different here:
#   * The paper runs the whole model once more per object and replays the audio-to-video outputs. The video half of those
#     runs repeats the native pass exactly, so here only the audio half of each block is run per object, on the video
#     state of the native pass. The result is the same; the extra cost is a fraction of the model instead of a full call.
#   * The paper finds the masks in the text attention while generating (its direction error is about 40 degrees). Here
#     the masks are given, e.g. by SAM 3 on a finished or first-pass video.
#   * The strength of the bias inside a mask is not given; the attention weight is multiplied by mask ** mask_bias.
#   * Placement can follow the object frame by frame. The paper uses one position per clip, because its own masks are too
#     noisy for more.
#   * The paper's guidance for the native track also has a modality term; object tracks use text guidance only.
#
# seamless_upscale(): the paper's latent upsampler for looping / 360 degree video. Convolutions wrap around, and every
# GroupNorm keeps the statistics of the ordinary run (eq. 3), which wrapping would otherwise shift.

import copy
import math

import torch
import torch.nn.functional as F

import comfy.model_management
import comfy.nested_tensor
import comfy.samplers
import comfy.utils

from .guidance_utils import apply_post_cfg, no_prefix_cache

LOG = "\033[96m[ZLD]\033[0m"
CLAIM = 0.1         # a video token belongs to an object from this mask value on
CAP = 22.5          # degrees


# ------------------------------------------------------------------ masks on the latent grid
def mask_to_latent(mask, t, h, w):
    """[F, H, W] -> [t, h, w], highest value 1. One frame is held; 8k + 1 frames follow the VAE's grouping."""
    m = mask.float()
    m = m[None] if m.ndim == 2 else m
    m = F.interpolate(m[:, None], size=(h, w), mode="area")[:, 0]
    n = m.shape[0]
    if n == 1:
        m = m.expand(t, -1, -1)
    elif t > 1 and (n - 1) % (t - 1) == 0:
        m = torch.cat([m[:1], m[1:].reshape(t - 1, -1, h, w).mean(1)])
    else:
        m = F.adaptive_avg_pool1d(m.flatten(1).T[None], t)[0].T.reshape(t, h, w)
    return m / m.max().clamp_min(1e-6)


def object_masks(objects, t, h, w):
    """Per object a [t * h * w] mask or None (sees everything). Background objects get what nobody claims."""
    own = [mask_to_latent(o["mask"], t, h, w).flatten() if o["mask"] is not None and not o["background"] else None for o in objects]
    taken = torch.zeros(t * h * w, dtype=torch.bool)
    for m in own:
        if m is not None:
            taken |= (m >= CLAIM).cpu()
    return [(~taken).float() if o["background"] else (None if m is None else m.cpu()) for o, m in zip(objects, own)]


def key_bias(mask, n_video, power, background):
    """Additive attention bias over the video tokens, or None (no limit), or False (nothing to look at)."""
    if mask is None:
        return None
    if n_video < mask.numel():
        raise ValueError("Object Sound: the model sees fewer video tokens than the latent has; keyframe-grid inputs are not supported.")
    # guide / keyframe tokens after the video belong to no object
    m = torch.cat([mask, torch.full((n_video - mask.numel(),), 1.0 if background else 0.0)])
    if not bool((m >= CLAIM).any()):
        return False
    return torch.where(m >= CLAIM, power * m.clamp_min(CLAIM).log(), torch.tensor(float("-inf")))


# ------------------------------------------------------------------ the audio half of the blocks
def _row(v, r, n):
    """Row r of a batch-n argument; batch-1 arguments and flags pass through."""
    if torch.is_tensor(v):
        return v[r:r + 1] if v.ndim and v.shape[0] == n else v
    if isinstance(v, (tuple, list)):
        return type(v)(_row(x, r, n) for x in v)
    if hasattr(v, "patches_per_frame"):
        c = copy.copy(v)
        c.data, c.batch_size = _row(v.data, r, n), 1
        return c
    return v


class _Tracks:
    """State shared by the hooks during one guided model evaluation."""

    def __init__(self):
        self.on = False

    def begin(self, x, contexts, biases):
        # x: [object][batch, C, T, F]; contexts: per object [1, L, D]; out[(object, cond index)] = velocity per batch row
        self.on, self.x, self.contexts, self.biases = True, x, contexts, biases
        self.ax, self.out, self.video, self.branch = {}, {}, None, None

    def end(self):
        self.on = False
        self.ax, self.video, self.branch = {}, None, None


def patch_model(model):
    m = model.clone()
    dm = m.model.diffusion_model
    if not hasattr(dm, "audio_patchify_proj") or not hasattr(dm, "transformer_blocks") or not hasattr(dm.transformer_blocks[0], "video_to_audio_attn"):
        raise ValueError("Object Sound needs an LTX-2.x audio-video model.")
    st = _Tracks()

    def v2a(call):
        def forward(x, context=None, mask=None, **kw):
            if st.on:
                if st.branch is None:
                    st.video = context
                else:
                    r, n, o = st.branch
                    context = _row(st.video, r, n)
                    b = st.biases[o]
                    if b is not None:
                        b = b.to(device=x.device, dtype=x.dtype)
                        mask = b[None, None].expand(1, x.shape[1], -1)
            return call(x, context=context, mask=mask, **kw)
        return forward

    def block(i, before):
        def replace(args, extra):
            if not st.on:
                return before(args, extra) if before is not None else extra["original_block"](args)
            to = args["transformer_options"]
            rows = list(to.get("cond_or_uncond", [0]))
            vx, ax = args["img"]
            n = ax.shape[0]
            if i == 0:
                per = n // len(rows)
                st.rows = [(c, r % per) for r, c in enumerate(v for v in rows for _ in range(per))]
                for o, x in enumerate(st.x):
                    for r, (c, j) in enumerate(st.rows):
                        tok = dm.audio_patchify_proj(dm.a_patchifier.patchify(x[j:j + 1].to(ax))[0])
                        st.ax[(o, r)] = torch.cat([ax[r:r + 1, :ax.shape[1] - tok.shape[1]], tok], 1)   # reference sound first
                st.len = tok.shape[1]
            st.video, st.branch = None, None
            out = before(args, extra) if before is not None else extra["original_block"](args)
            seen = st.video is not None
            nv = st.video.shape[1] if seen else 0
            keep = {k: v for k, v in to.items() if k != "optimized_attention_override"}
            for (o, r), a in list(st.ax.items()):
                c = st.rows[r][0]
                look = seen
                if seen and (o not in st.ready):
                    st.biases[o] = key_bias(*st.biases[o][:1], nv, *st.biases[o][1:])
                    st.ready.add(o)
                if st.biases[o] is False:
                    look = False
                call = {k: _row(v, r, n) for k, v in args.items() if k not in ("img", "transformer_options", "attention_mask", "a_context", "v_context", "self_attention_mask")}
                ctx = st.contexts[o] if c == 0 else _row(args["a_context"], r, n)
                mask = None if c == 0 else _row(args["attention_mask"], r, n)
                st.branch = (r, n, o)
                try:
                    res = extra["original_block"]({**call, "img": (vx[r:r + 1], a), "v_context": None, "a_context": ctx.to(a), "attention_mask": mask, "self_attention_mask": None,
                                                   "transformer_options": {**keep, "run_vx": False, "a2v_cross_attn": False, "v2a_cross_attn": look and to.get("v2a_cross_attn", True)}})
                finally:
                    st.branch = None
                st.ax[(o, r)] = res["img"][1]
            st.video = None
            return out
        return replace

    def finish(call):
        def process(x, embedded_timestep, *a, **kw):
            if st.on:
                e = embedded_timestep[1]
                n = x[1].shape[0]
                for (o, r), tok in st.ax.items():
                    c, j = st.rows[r]
                    emb = _row(e, r, n)
                    shift, scale = (dm.audio_scale_shift_table[None, None].to(emb) + emb[:, :, None]).unbind(2)
                    if shift.shape[1] > 1:
                        shift, scale = shift[:, -st.len:], scale[:, -st.len:]
                    y = dm.audio_proj_out(dm.audio_norm_out(tok[:, -st.len:]) * (1 + scale) + shift)
                    y = dm.a_patchifier.unpatchify(y, channels=dm.num_audio_channels, freq=dm.audio_frequency_bins)
                    st.out.setdefault((o, c, j), []).append(y.float())
                st.ax = {}
            return call(x, embedded_timestep, *a, **kw)
        return process

    def patch(name, make):
        m.add_object_patch(name, make(m.get_model_object(name)))
    dit = m.model_options.get("transformer_options", {}).get("patches_replace", {}).get("dit", {})
    for i in range(len(dm.transformer_blocks)):
        patch(f"diffusion_model.transformer_blocks.{i}.video_to_audio_attn.forward", v2a)
        m.set_model_patch_replace(block(i, dit.get(("double_block", i))), "dit", "double_block", i)
    patch("diffusion_model._process_output", finish)
    return m, st


# ------------------------------------------------------------------ guider
class _Longer:
    """Runs the chosen sampler on the native latent with the object tracks appended."""

    def __init__(self, sampler, guider):
        self.sampler, self.g = sampler, guider

    def __getattr__(self, k):
        return getattr(self.sampler, k)

    def sample(self, wrap, sigmas, extra_args, callback, noise, latent_image=None, denoise_mask=None, disable_pbar=False):
        g = self.g
        n = noise.shape[-1]
        na = math.prod(g.audio_shape[1:])
        k = len(g.objects)
        noise = torch.cat([noise] + [noise[..., n - na:]] * k, -1)
        lat = g.start.to(latent_image)
        if torch.count_nonzero(lat) > 0:
            lat = g.inner_model.process_latent_in(lat)
        latent_image = torch.cat([latent_image, lat], -1)
        if denoise_mask is not None:
            denoise_mask = torch.cat([denoise_mask, torch.ones_like(lat)], -1)
        cb = None if callback is None else (lambda i, d, x, t: callback(i, d[..., :n], x[..., :n], t))
        out = self.sampler.sample(wrap, sigmas, extra_args, cb, noise, latent_image, denoise_mask, disable_pbar)
        g.found = out[..., n:]
        return out[..., :n]


class ObjectSoundGuider(comfy.samplers.CFGGuider):
    def setup(self, st, objects, video_cfg, audio_cfg, object_cfg, mask_bias, previous):
        self.st, self.objects = st, objects
        self.video_cfg, self.audio_cfg, self.object_cfg = float(video_cfg), float(audio_cfg), float(object_cfg)
        self.cfg = max(self.video_cfg, self.audio_cfg)
        self.power, self.previous = float(mask_bias), previous

    def sample(self, noise, latent_image, sampler, sigmas, denoise_mask=None, *args, **kw):
        if not getattr(latent_image, "is_nested", False) or len(latent_image.unbind()) < 2:
            raise ValueError("Object Sound Guider needs a joint video and audio latent (Concat AV Latent).")
        parts = latent_image.unbind()
        v, a = parts[:2]
        if denoise_mask is not None and getattr(denoise_mask, "is_nested", False):
            am = denoise_mask.unbind()
            if len(am) > 1 and float(am[1].min()) < 1:
                raise ValueError("Object Sound Guider: the audio latent has a noise mask. The object tracks share its schedule, so leave the audio unmasked "
                                 "(masking the video, to add sound to a finished clip, is fine).")
        old = parts[2:]
        if self.previous is not None:
            p = self.previous["samples"]
            old = p.unbind()[2:] if getattr(p, "is_nested", False) else []
            if not old:
                raise ValueError("Object Sound Guider: `previous` holds no object tracks. Connect the latent that an earlier Object Sound Guider run returned.")
        k = len(self.objects)
        if old and (len(old) != k or any(o.shape != a.shape for o in old)):
            raise ValueError(f"Object Sound Guider: the earlier tracks ({len(old)} of shape {tuple(old[0].shape)}) don't match {k} objects of shape {tuple(a.shape)}.")
        self.audio_shape = a.shape
        self.start = torch.cat([(o if old else torch.zeros_like(a)).reshape(a.shape[0], 1, -1) for o in (old or [a] * k)], -1)
        self.masks = object_masks(self.objects, *v.shape[2:5])
        self.found = None
        two = lambda t: comfy.nested_tensor.NestedTensor(tuple(t.unbind()[:2])) if getattr(t, "is_nested", False) else t
        out = super().sample(two(noise), two(latent_image), sampler, sigmas, two(denoise_mask) if denoise_mask is not None else None, *args, **kw)
        if self.found is None:
            return out
        tracks = [t.reshape(a.shape).to(out.unbind()[1]) for t in self.found.chunk(k, -1)]
        self.found = self.start = None
        return comfy.nested_tensor.NestedTensor(tuple(out.unbind()[:2]) + tuple(tracks))

    def inner_sample(self, noise, latent_image, device, sampler, *args, **kw):
        out = super().inner_sample(noise, latent_image, device, _Longer(sampler, self), *args, **kw)
        self.found = self.inner_model.process_latent_out(self.found.to(torch.float32))
        self._ctx = None
        return out

    def _contexts(self, device):
        if getattr(self, "_ctx", None) is None:
            dm = self.inner_model.diffusion_model
            out = []
            for i in range(len(self.objects)):
                c = self.conds[f"object_{i}"][0]["model_conds"]["c_crossattn"].cond.to(device)
                a = c[..., dm.caption_channels if not dm.caption_proj_before_connector else dm.inner_dim:]
                if not dm.caption_proj_before_connector:
                    a = dm.audio_caption_projection(a.to(self.inner_model.get_dtype_inference()))
                out.append(a.reshape(1, -1, dm.audio_inner_dim))
            self._ctx = out
        return self._ctx

    def predict_noise(self, x, timestep, model_options={}, seed=None):
        k = len(self.objects)
        na = math.prod(self.audio_shape[1:])
        n = x.shape[-1] - k * na
        native = x[..., :n]
        tracks = [t.reshape(x.shape[0], *self.audio_shape[1:]) for t in x[..., n:].chunk(k, -1)]
        pos, neg = self.conds["positive"], self.conds.get("negative") or None
        two = neg is not None and any(abs(c - 1) > 1e-6 for c in (self.video_cfg, self.audio_cfg, self.object_cfg))
        mo = no_prefix_cache(model_options)
        st = self.st
        st.begin(tracks, self._contexts(x.device), [(m, self.power, o["background"]) for m, o in zip(self.masks, self.objects)])
        st.ready = set()
        try:
            preds = comfy.samplers.calc_cond_batch(self.inner_model, [pos, neg] if two else [pos], native, timestep, mo)
            found = st.out
        finally:
            st.end()
        c = preds[0]
        u = preds[1] if two else c
        d = c - u
        g = torch.full((n,), self.video_cfg, device=x.device, dtype=x.dtype)
        g[n - na:] = self.audio_cfg
        out = u + g * d if two else c
        out = apply_post_cfg(self.inner_model, out, c, u, pos, neg, self.cfg, native, timestep, model_options)
        if not found:
            raise RuntimeError("Object Sound Guider: the model skipped its blocks (a whole-step cache is active?), so the object tracks got no prediction.")
        extra = []
        s = timestep.reshape(-1, 1, 1, 1).to(x).float()
        for o in range(k):
            vel = lambda cond: torch.cat([torch.stack(found[(o, cond, j)]).mean(0) for j in range(x.shape[0])])
            v = vel(0)
            if two:
                w = vel(1)
                v = w + self.object_cfg * (v - w)
            extra.append((tracks[o].float() - s * v.to(x.device)).reshape(x.shape[0], 1, -1).to(x.dtype))
        return torch.cat([out] + extra, -1)


def build(model, positive, negative, objects, video_cfg=3.0, audio_cfg=7.0, object_cfg=7.0, mask_bias=1.0, previous=None):
    if not objects:
        raise ValueError("Object Sound Guider: add at least one Object Sound.")
    m, st = patch_model(model)
    g = ObjectSoundGuider(m)
    conds = {"positive": positive, "negative": negative if negative is not None else []}
    conds.update({f"object_{i}": o["positive"] for i, o in enumerate(objects)})
    g.inner_set_conds(conds)
    g.setup(st, objects, video_cfg, audio_cfg, object_cfg, mask_bias, previous)
    return g


# ------------------------------------------------------------------ placing the tracks
def cell_directions(h, w, view="360 panorama", fov=90.0):
    """Unit vectors (front, left, up) and solid angles of picture cells."""
    if view == "360 panorama":
        lon = ((torch.arange(w) + 0.5) / w - 0.5) * 2 * math.pi         # to the right
        lat = (0.5 - (torch.arange(h) + 0.5) / h) * math.pi
        lat, lon = torch.meshgrid(lat, lon, indexing="ij")
        u = torch.stack([lat.cos() * lon.cos(), -lat.cos() * lon.sin(), lat.sin()], -1)
        return u.reshape(-1, 3), lat.cos().reshape(-1)
    f = math.tan(math.radians(fov) / 2)
    right = ((torch.arange(w) + 0.5) / w - 0.5) * 2 * f
    up = (0.5 - (torch.arange(h) + 0.5) / h) * 2 * f * h / w
    up, right = torch.meshgrid(up, right, indexing="ij")
    v = torch.stack([torch.ones_like(up), -right, up], -1).reshape(-1, 3)
    r = v.norm(dim=-1, keepdim=True)
    return v / r, r[:, 0] ** -3


def moments(mask, view="360 panorama", fov=90.0, follow=True, smooth=3):
    """[F, 3] mean direction of a mask per frame (length <= 1, zero without a mask)."""
    m = mask.float()
    m = m[None] if m.ndim == 2 else m
    aspect = m.shape[2] / m.shape[1]
    h, w = (32, 64) if view == "360 panorama" else (32, max(8, round(32 * aspect)))
    m = F.interpolate(m[:, None], size=(h, w), mode="area")[:, 0].flatten(1)
    u, area = cell_directions(h, w, view, fov)
    a = m * area
    here = a.sum(1) > 1e-6 * area.sum()
    if not follow:
        a = a.sum(0, keepdim=True).expand_as(a)
    elif smooth > 1 and len(a) > 1:
        r = smooth // 2
        a = F.avg_pool1d(F.pad(a.T[None], (r, r), mode="replicate"), 2 * r + 1, 1)[0].T
    cap = (u @ u.T > math.cos(math.radians(CAP))).float()
    a = a / a.sum(1, keepdim=True).clamp_min(1e-12)
    peak = (a @ cap).argmax(1)
    c = a * cap[peak]
    d = (c @ u) / c.sum(1, keepdim=True).clamp_min(1e-12)
    return d * here[:, None]


def angles_to_direction(yaw, pitch):
    y, p = math.radians(yaw), math.radians(pitch)
    return torch.tensor([[math.cos(p) * math.cos(y), -math.cos(p) * math.sin(y), math.sin(p)]])


def encode(mono, directions):
    """[N] samples and [F, 3] directions (front, left, up) -> [4, N] in W, Y, Z, X order."""
    n = mono.shape[-1]
    d = directions.float().T[None]
    d = F.interpolate(d, size=n, mode="linear", align_corners=False)[0] if d.shape[-1] > 1 else d[0].expand(-1, n)
    return torch.stack([mono, mono * d[1], mono * d[2], mono * d[0]])


def to_stereo(foa):
    """Two sideways cardioids."""
    return torch.stack([(foa[0] + foa[1]) / 2, (foa[0] - foa[1]) / 2])


def mix(tracks, rate, objects, view="360 panorama", fov=90.0, follow=True):
    """tracks: list of [channels, N]. Returns ([4, N], [2, N], report)."""
    total, lines = 0, []
    for t, o in zip(tracks, objects):
        mono = t.float().mean(0) * 10 ** (o["level"] / 20)
        if o["background"]:
            d, where = torch.zeros(1, 3), "all around"
        elif o["mask"] is not None:
            d = moments(o["mask"].cpu(), view, fov, follow)
            on = d.norm(dim=-1) > 0
            if on.any():
                p = [(math.degrees(math.atan2(-float(q[1]), float(q[0]))), math.degrees(math.asin(max(-1, min(1, float(q[2] / q.norm())))))) for q in (d[on][0], d[on][-1])]
                where = f"{p[0][0]:.0f}° across, {p[0][1]:.0f}° up" + (f", ends at {p[1][0]:.0f}°, {p[1][1]:.0f}°" if follow and on.sum() > 1 else "")
            else:
                where = "empty mask, so all around"
        else:
            d = angles_to_direction(o["yaw"], o["pitch"])
            where = f"{o['yaw']:.0f}° across, {o['pitch']:.0f}° up"
        total = total + encode(mono, d)
        lines.append(f"{o['name']}: {where}; level {20 * math.log10(float(mono.pow(2).mean().sqrt()) + 1e-9):.1f} dB")
    peak = float(total.abs().max())
    st = to_stereo(total)
    if peak > 0.98:
        total, st = total * (0.98 / peak), st * (0.98 / peak)
        lines.append(f"mix turned down by {20 * math.log10(peak / 0.98):.1f} dB to avoid clipping")
    return total, st, "\n".join(lines)


def decode_tracks(latent, audio_vae):
    p = latent["samples"]
    parts = p.unbind() if getattr(p, "is_nested", False) else []
    if len(parts) < 3:
        raise ValueError("This latent has no object tracks. Connect the output of a sampler that used Object Sound Guider.")
    out = [audio_vae.decode(t[:1]).movedim(-1, 1)[0].float().cpu() for t in parts[2:]]
    return out, int(audio_vae.first_stage_model.output_sample_rate)


def write_wav(path, wave_4, rate):
    """24-bit PCM, any channel count."""
    import wave

    import numpy as np
    x = (wave_4.clamp(-1, 1).T.reshape(-1).double().numpy() * 8388607).round().astype("<i4")
    raw = np.frombuffer(x.tobytes(), np.uint8).reshape(-1, 4)[:, :3].tobytes()
    with wave.open(path, "wb") as f:
        f.setnchannels(wave_4.shape[0])
        f.setsampwidth(3)
        f.setframerate(int(rate))
        f.writeframes(raw)


# ------------------------------------------------------------------ wrapped latent upscaling
def seamless_upscale(samples, upscale_model, vae, wrap_time=True, wrap_width=True):
    net = upscale_model.model
    comfy.model_management.load_models_gpu([upscale_model], memory_required=math.prod(samples.shape) * 6000.0)
    x = samples.to(dtype=upscale_model.model_dtype(), device=upscale_model.load_device)
    stats = vae.first_stage_model.per_channel_statistics
    x = stats.un_normalize(x)
    norms = [mod for mod in net.modules() if isinstance(mod, torch.nn.GroupNorm)]
    convs = [mod for mod in net.modules() if isinstance(mod, (torch.nn.Conv2d, torch.nn.Conv3d))]
    ref, handles, saved = {}, [], []

    def record(mod, inp, out):
        ref.setdefault(mod, []).append((inp[0].cpu(), out.cpu()))

    try:
        handles = [mod.register_forward_hook(record) for mod in norms]
        with torch.no_grad():
            net(x)
        for h in handles:
            h.remove()
        handles = []

        def normed(mod):
            seen = iter(ref[mod])

            def forward(y):
                x0, y0 = (t.to(y) for t in next(seen))
                b, c = x0.shape[:2]
                var = x0.reshape(b, mod.num_groups, -1).float().var(-1, unbiased=False)
                g = (var + mod.eps).rsqrt().repeat_interleave(c // mod.num_groups, 1).to(y)
                if mod.weight is not None:
                    g = g * mod.weight.to(y)
                return y0 + (y - x0) * g.reshape(b, c, *[1] * (y.ndim - 2))
            return forward

        def wrapped(mod, call):
            pad = mod.padding

            def forward(y):
                three = y.ndim == 5
                if wrap_width and pad[-1]:
                    y = F.pad(y, (pad[-1], pad[-1]) + (0,) * (2 * (y.ndim - 3)), mode="circular")
                if three and wrap_time and pad[0]:
                    y = torch.cat([y[:, :, -pad[0]:], y, y[:, :, :pad[0]]], 2)
                own = mod.padding
                mod.padding = tuple(0 if ((i == len(pad) - 1 and wrap_width) or (three and i == 0 and wrap_time)) else p for i, p in enumerate(pad))
                try:
                    return call(y)
                finally:
                    mod.padding = own
            return forward
        for mod in norms:
            saved.append((mod, mod.__dict__.get("forward")))
            mod.forward = normed(mod)
        for mod in convs:
            saved.append((mod, mod.__dict__.get("forward")))
            mod.forward = wrapped(mod, mod.forward)
        with torch.no_grad():
            y = net(x)
    finally:
        for h in handles:
            h.remove()
        for mod, f in saved:
            if f is None:
                mod.__dict__.pop("forward", None)
            else:
                mod.forward = f
    y = stats.normalize(y)
    return y.to(dtype=samples.dtype, device=comfy.model_management.intermediate_device())
