# code_as_pixels.py
#
# Code as Pixels (CaP, arXiv 2612.17346; official code Hongyang-Du/code_as_pixels, MIT, diffusers only).
# The paper pauses a flow-matching run, decodes the one-step clean estimate x0_hat, lets a coding agent edit
# it in pixels (PIL / OpenCV), and re-denoises only what changed. The agent is not part of this module: any
# edited IMAGE works (a ComfyUI image graph, a paint-over, an external script, an LLM node). What is
# implemented is the mechanism, following the official renderer / engine code:
#
#   Mask       pixel diff: channel-mean |edit - source| > 2/255, dilated with a square kernel (2d+1), then
#              pooled onto the latent grid. Re-entry (generation) uses max-pool, d = round(16 * W / 1024).
#              Editing uses CaP's adaptive rule: edits over half the image get a 3 px seam and a majority
#              avg-pool, smaller ones 16 px and max-pool (sandbox/region.py adaptive_edit_region).
#
#   Re-entry   generation (t2i/engine.py apply_masked_reentry): at pause step k the state x_k and its
#              x0_hat, eps_hat = (x_k - (1 - s_k) x0_hat) / s_k are kept. The edited image is VAE-encoded to
#              x0_edit. Re-entering at step r <= k (sigma s_r):
#                  inside the mask   x = (1 - s_r) x0_edit + s_r eps_in      (eps_in fresh or eps_hat)
#                  outside           x = (1 - s_r) x0_hat  + s_r eps_hat     (= x_k when r = k)
#              then the run continues to the end. Optional SDE continuation for the first steps
#              (euler_sample): eps' = sqrt(1 - eta^2) eps_hat + eta z, in the mask only or everywhere.
#
#   Edit       image editing (ti2i/renderer.py render_unified_4knob, mode unified_lambda):
#              z_init = m ((1 - beta) z_src + beta z_draft) + (1 - m) z_src, x = (1 - s0) z_init + s0 eps,
#              v_eff = v_tar - lambda (v_src(x_src) - (eps - z_src)), x_src = (1 - s) z_src + s eps,
#              and after every step the outside of the mask is reset to (1 - s) z_src + s eps.
#              lambda = 0 is SDEdit from the draft, lambda = 1 is shared-noise FlowEdit.
#              In x0 terms (v = (x - x0) / s) the correction is x0_eff = x0_tar + lambda (z_src - x0_src),
#              which is how it is applied here, so it works with any ComfyUI sampler. The outside reset is
#              ComfyUI's own noise_mask (KSamplerX0Inpaint does exactly x = m x + (1 - m) noised(z_src)).
#
#   Composite  the decoded result is pasted over the source with an inner-rim smoothstep feather of 3 px
#              (edits over half the image) or 6 px (renderer.py composite_output), so untouched pixels are
#              bit-identical to the source.
#
# Not ported: the agent loop and its sandbox, the head / person / background region modes (GrabCut), the
# face-preservation lambda map, and the renderer's mid-run "draft pull" heuristic (an engineering add-on in
# the official code, not in the paper).

import math

import torch
import torch.nn.functional as F

import comfy.model_management
import comfy.samplers

from .sampler_wrappers import WrappedSampler, GuiderProxy, sigma_column

LOG = "[ZLD][CaP]"


# ----------------------------------------------------------------------------
# masks and compositing (pixel space, IMAGE = [B, H, W, C] in 0..1)
# ----------------------------------------------------------------------------

def _rgb(img):
    return img[..., :3].float()


def _match(img, like):
    """Resize img [B,H,W,C] to like's H, W (bicubic, clamped) and batch."""
    if img.shape[1:3] != like.shape[1:3]:
        t = img.movedim(-1, 1).float()
        t = F.interpolate(t, size=like.shape[1:3], mode="bicubic", align_corners=False).clamp(0, 1)
        img = t.movedim(1, -1)
    if img.shape[0] != like.shape[0]:
        img = img[:1].expand(like.shape[0], *img.shape[1:])
    return img


def dilate(mask, px):
    """Binary dilation of [B, H, W] with a (2px+1)^2 square (cv2.dilate with np.ones)."""
    if px <= 0:
        return mask
    k = 2 * int(px) + 1
    return F.max_pool2d(mask[:, None].float(), k, stride=1, padding=int(px))[:, 0]


def change_mask(edit, source, threshold=2.0 / 255.0, dilate_px=0):
    """{0,1} [B, H, W]: channel-mean |edit - source| > threshold, then dilated."""
    edit = _match(edit, source)
    d = (_rgb(edit) - _rgb(source)).abs().mean(-1)
    m = (d > threshold).float()
    return dilate(m, dilate_px)


def adaptive_change_mask(edit, source, threshold=2.0 / 255.0):
    """CaP editing rule: 16 px buffer for local edits, 3 px seam when over half the image changed."""
    raw = change_mask(edit, source, threshold, 0)
    out = []
    for i in range(raw.shape[0]):
        r = raw[i:i + 1]
        out.append(dilate(r, 3 if float(r.mean()) > 0.5 else 16))
    return torch.cat(out, 0)


def latent_mask(mask_px, lat_hw, mode="max"):
    """Pixel mask [B, H, W] -> latent mask [B, 1, h, w]. max: any edited pixel marks its cell. auto: CaP's
    adaptive pooling (majority avg-pool >= 0.5 when over half the image is masked)."""
    m = mask_px[:, None].float()
    out = []
    for i in range(m.shape[0]):
        mi = m[i:i + 1]
        if mode == "auto" and float(mi.mean()) > 0.5:
            out.append((F.adaptive_avg_pool2d(mi, lat_hw) >= 0.5).float())
        else:
            out.append((F.adaptive_max_pool2d(mi, lat_hw) > 0).float())
    return torch.cat(out, 0)


def _distance_inside(mask, radius):
    """Euclidean distance (capped at radius+1) from each mask pixel to the nearest 0 pixel, [B, H, W]. Pixels
    beyond the image border count as inside (cv2.distanceTransform treats the border the same way)."""
    r = int(math.ceil(radius))
    big = float(radius + 1)
    pad = F.pad(mask[:, None], (r, r, r, r), value=1.0)[:, 0]
    H, W = mask.shape[-2:]
    best = torch.full_like(mask, big)
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            d = math.hypot(dx, dy)
            if d == 0 or d > radius + 1:
                continue
            nb = pad[:, r + dy:r + dy + H, r + dx:r + dx + W]
            best = torch.where(nb < 0.5, torch.minimum(best, torch.full_like(best, d)), best)
    return torch.where(mask > 0.5, best, torch.zeros_like(best))


def composite(source, decoded, mask_px, feather_px=-1.0):
    """CaP composite_output (draft_mask mode): alpha = smoothstep(dist_inside / feather) inside the mask, 0
    outside. feather -1 = CaP's rule (3 px if the mask covers over half the image, else 6 px)."""
    decoded = _match(decoded, source)
    mask_px = (mask_px > 0.5).float()
    if mask_px.shape[-2:] != source.shape[1:3]:
        mask_px = (F.interpolate(mask_px[:, None], size=source.shape[1:3], mode="nearest")[:, 0] > 0.5).float()
    if mask_px.shape[0] != source.shape[0]:
        mask_px = mask_px[:1].expand(source.shape[0], *mask_px.shape[1:])
    out = []
    for i in range(source.shape[0]):
        m = mask_px[i:i + 1]
        if float(m.min()) > 0 or float(m.max()) == 0:
            out.append(decoded[i:i + 1])
            continue
        f = feather_px if feather_px > 0 else (3.0 if float(m.mean()) > 0.5 else 6.0)
        t = (_distance_inside(m, f) / f).clamp(0, 1)
        a = (t * t * (3.0 - 2.0 * t))[..., None]
        s, d = source[i:i + 1].float(), decoded[i:i + 1].float()
        c = a * d[..., :3] + (1 - a) * s[..., :3]
        if s.shape[-1] > 3:
            c = torch.cat([c, s[..., 3:]], -1)
        out.append(c)
    return torch.cat(out, 0)


# ----------------------------------------------------------------------------
# latent helpers
# ----------------------------------------------------------------------------

def _plain(x, what):
    if getattr(x, "is_nested", False):
        raise ValueError(f"{LOG} {what}: audio-video (nested) latents are not supported; use an image model "
                         f"(FLUX.2 Klein, Qwen-Image, MOSS, FIBO 2, MiniMax H3 image).")
    return x


def _mask_like(m_lat, x):
    """[B,1,h,w] -> broadcastable to x ([B,C,h,w] or [B,C,T,h,w])."""
    m = m_lat.to(x.device, x.dtype)
    if x.ndim == 5:
        m = m[:, :, None]
    if m.shape[0] != x.shape[0]:
        m = m[:1].expand(x.shape[0], *m.shape[1:])
    return m


def encode(vae, image):
    return vae.encode(image[..., :3])


def decode(vae, samples):
    img = vae.decode(samples)
    if img.ndim == 5:       # video VAE: [B, T, H, W, C] -> first frame
        img = img[:, 0]
    return img


# ----------------------------------------------------------------------------
# Pause: run to step k, keep x_k and x0_hat(x_k)
# ----------------------------------------------------------------------------

def pause(guider, sampler, sigmas, noise, latent, seed, k, callback=None, disable_pbar=False):
    """Runs sigmas[:k+2] and records the sampler state and x0 at step k (the model call at x_k).
    Returns (x_k, x0_k) in model space and the ms / model."""
    n = len(sigmas) - 1
    k = int(min(max(0, k), n - 1))
    rec = {}

    def cb(step, x0, x, tot):
        if step == k:
            rec["x"], rec["x0"] = x.detach().clone(), x0.detach().clone()
        if callback is not None and step <= k:
            callback(step, x0, x, n)

    from .canvas import run_segment
    h = run_segment(guider, sampler, noise, latent, sigmas[:k + 2], seed, cb, disable_pbar)
    if "x" not in rec:
        raise RuntimeError(f"{LOG} the sampler did not report step {k}; use a sampler that calls back each step.")
    _plain(rec["x"], "pause")
    return rec["x"], rec["x0"], h["model"], h["ms"]


def eps_of(x, x0, sigma, ms):
    s_ns = float(getattr(ms, "noise_scale", 1.0))
    return (x.float() - (1.0 - sigma) * x0.float()) / max(sigma * s_ns, 1e-8)


# ----------------------------------------------------------------------------
# Re-entry (generation)
# ----------------------------------------------------------------------------

def _fresh(like, seed):
    g = torch.Generator(device="cpu").manual_seed(int(seed) & 0xFFFFFFFFFFFF)
    return torch.randn(like.shape, generator=g, dtype=torch.float32).to(like.device)


def reentry_state(x_k, x0_k, s_e, s_r, ms, x0_edit, m_lat, eps_mode, seed):
    """apply_masked_reentry in (clean, noise) form: returns (L, E) with x_r = (1 - s_r) L + s_r E.
    Inside the mask L = x0_edit, E = eps_in; outside L = x0_hat, E = eps_hat (so x_r = x_k when r = k)."""
    eps_hat = eps_of(x_k, x0_k, s_e, ms)
    eps_in = _fresh(x_k, seed) if eps_mode == "fresh" else eps_hat
    m = _mask_like(m_lat, x_k).float()
    L = m * x0_edit.float() + (1 - m) * x0_k.float()
    E = m * eps_in + (1 - m) * eps_hat
    return L, E


def make_sde_sampler(sde_steps, eta, m_lat, seed):
    """CaP euler_sample as a ComfyUI sampler: the first sde_steps steps are ancestral flow steps
    x = (1 - s') x0 + s' (sqrt(1 - eta^2) eps_hat + eta z), with z only inside m_lat (or everywhere when
    m_lat is None); then plain Euler."""
    @torch.no_grad()
    def fn(model, x, sigmas, extra_args=None, callback=None, disable=None):
        extra_args = {} if extra_args is None else extra_args
        s_in = x.new_ones([x.shape[0]])
        gen = torch.Generator(device="cpu").manual_seed(int(seed) & 0xFFFFFFFF)
        for i in range(len(sigmas) - 1):
            s, sn = sigmas[i], sigmas[i + 1]
            x0 = model(x, s * s_in, **extra_args)
            if callback is not None:
                callback({"x": x, "i": i, "sigma": s, "sigma_hat": s, "denoised": x0})
            if float(sn) == 0:
                x = x0
                continue
            if i < sde_steps and eta > 0:
                sf = float(s)
                e = (x - (1 - sf) * x0) / sf
                z = torch.randn(x.shape, generator=gen, dtype=torch.float32).to(x.device, x.dtype)
                e2 = (1.0 - eta ** 2) ** 0.5 * e + eta * z
                if m_lat is not None:
                    mm = _mask_like(m_lat, x)
                    e2 = mm * e2 + (1 - mm) * e
                x = (1 - float(sn)) * x0 + float(sn) * e2
            else:
                x = x + (float(sn) - float(s)) * (x - x0) / float(s)
        return x
    return comfy.samplers.KSAMPLER(fn)


# ----------------------------------------------------------------------------
# Edit (TI2I, unified lambda)
# ----------------------------------------------------------------------------

class LambdaSampler(WrappedSampler):
    """x0_eff = x0_tar + lambda (z_src - x0_src(x_src)), x_src = noise_scaling(s, eps, z_src).
    The source prediction is the same guider with the source prompt (and cfg) swapped in."""

    def __init__(self, inner, lam, z_src_raw, source_positive=None, source_cfg=None, stats=None):
        super().__init__(inner)
        self.lam = float(lam)
        self.z_src_raw = z_src_raw
        self.source_positive = source_positive
        self.source_cfg = source_cfg
        self.stats = stats if stats is not None else {}

    def sample(self, model_wrap, sigmas, extra_args, callback, noise, latent_image=None, denoise_mask=None,
               disable_pbar=False):
        if self.lam <= 0:
            return self.inner.sample(model_wrap, sigmas, extra_args, callback, noise, latent_image, denoise_mask,
                                     disable_pbar)
        from .search import process_cond, positive_as, guider_of
        inner_model = model_wrap.inner_model
        ms = inner_model.model_sampling
        z_src = inner_model.process_latent_in(self.z_src_raw.to(noise.device, noise.dtype))
        eps = noise
        src_cond = None
        if self.source_positive is not None:
            src_cond = process_cond(guider_of(model_wrap), self.source_positive, noise,
                                    latent_image, denoise_mask, extra_args.get("seed", 0))
        lam, st = self.lam, self.stats
        st.setdefault("src_calls", 0)

        def call(g, x, sigma, model_options, seed):
            x0_tar = g(x, sigma, model_options=model_options, seed=seed)
            s = sigma_column(sigma, x)
            x_src = ms.noise_scaling(s.reshape(-1)[:1], eps, z_src)
            gg = guider_of(g)
            old_cfg = getattr(gg, "cfg", None)
            try:
                if self.source_cfg is not None and old_cfg is not None:
                    gg.cfg = float(self.source_cfg)
                with positive_as(g, src_cond):
                    x0_src = g(x_src, sigma, model_options=model_options, seed=seed)
            finally:
                if self.source_cfg is not None and old_cfg is not None:
                    gg.cfg = old_cfg
            st["src_calls"] += 1
            return x0_tar + lam * (z_src - x0_src)

        mw = GuiderProxy(model_wrap, call)
        return self.inner.sample(mw, sigmas, extra_args, callback, noise, latent_image, denoise_mask, disable_pbar)
