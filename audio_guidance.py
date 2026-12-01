# audio_guidance.py
#
# Guidance and editing for audio (ACE-Step XL, YuE 2, the audio part of LTX-2
# and MiniMax H3). Most of it works on video latents too (time = frames).
#
#   SelectiveCFGGuider  Selective CFG (arXiv 2509.19668): standard CFG on the
#       first steps, then a negative that drops only the reference (speaker /
#       timbre / image): out = sel + cfg (c - sel). "add" mode is the
#       decoupled three-term form (DIPSY / MegaTTS3):
#           out = u + cfg (c - u) + ref_scale (c - sel)
#       With a noise reference in `selective_negative` (Noise Reference node)
#       this is MM-Sonate's noise-negative trick (arXiv 2601.01568).
#   MelodiaGuider       Melodia (arXiv 2511.08252): invert the source, then
#       sample with the target prompt while the self-attention queries and keys
#       of the middle-to-late layers come from the source inversion (values are
#       the target's own): melody and rhythm stay, content changes.
#   RegionEditGuider    AST (arXiv 2604.16056) generalised: invert the source,
#       keep the inverted noise outside the edit window and draw fresh noise
#       inside it, then sample with the target prompt; frames outside the
#       window that drift from the source trajectory are pulled back by
#           g = lambda (1 - exp(-d)),  x0 <- (1 - g) x0 + g x0_src.
#   TimedPromptGuider   FreeAudio (arXiv 2507.08557) style timing control:
#       a prompt per time window; each window's prediction is used inside its
#       window (soft edges) and mixed with the global prompt's prediction.
#   noise_reference     MM-Sonate / IP-Adapter-noise style negative
#       references: noise images and noise audio shaped like the reference.

import math
import re

import torch
import torch.nn.functional as F

import comfy.samplers

from .guidance_utils import no_prefix_cache, split, join, schedule_position
from .edit_guiders import _OwnLoop, _one, _guided

LOG = "[ZLD]"


def _sval(t):
    return float(t.flatten()[0]) if isinstance(t, torch.Tensor) else float(t)


# ----------------------------------------------------------------------------
# Selective CFG
# ----------------------------------------------------------------------------

class SelectiveCFGGuider(comfy.samplers.CFGGuider):
    def __init__(self, model_patcher, mode, switch_sigma, ref_scale):
        super().__init__(model_patcher)
        self.mode, self.switch_sigma, self.ref_scale = mode, switch_sigma, ref_scale

    def predict_noise(self, x, timestep, model_options={}, seed=None):
        mo = no_prefix_cache(model_options)
        pos, neg, sel = self.conds.get("positive"), self.conds.get("negative"), self.conds.get("selective_negative")
        c = _one(self.inner_model, pos, x, timestep, mo)
        s = _sval(timestep)
        if self.mode == "switch":
            use = neg if (sel is None or s > self.switch_sigma) else sel
            if use is None:
                return c
            u = _one(self.inner_model, use, x, timestep, mo)
            return u + self.cfg * (c - u)
        u = _one(self.inner_model, neg, x, timestep, mo) if neg is not None else c
        out = u + self.cfg * (c - u)
        if sel is not None and self.ref_scale != 0 and s <= self.switch_sigma + 1e-9:
            r = _one(self.inner_model, sel, x, timestep, mo)
            out = out + self.ref_scale * (c - r)
        return out


# ----------------------------------------------------------------------------
# time axis helpers
# ----------------------------------------------------------------------------

def time_axis(model, part_index, part):
    """Index of the time axis of a latent part."""
    mod = type(model.diffusion_model).__module__
    if part.ndim == 3:                                  # [B, C, T] (ACE-Step, YuE 2)
        return 2
    if "minimax" in mod and part_index == 1:            # H3 audio [B, 32, 2, T]
        return part.ndim - 1
    return 2                                            # video [B, C, T, H, W], LTX-2 audio [B, C, T, F]


def window_mask(n, a, b, soft):
    """[n] mask: 1 inside [a, b) (in frames, floats), soft ramps of `soft` frames."""
    t = torch.arange(n, dtype=torch.float32) + 0.5
    if soft <= 0:
        return ((t >= a) & (t < b)).float()
    up = ((t - a) / soft + 0.5).clamp(0, 1)
    down = ((b - t) / soft + 0.5).clamp(0, 1)
    return torch.minimum(up, down)


def _expand(mask, part, axis):
    shape = [1] * part.ndim
    shape[axis] = -1
    return mask.to(part.device, part.dtype).reshape(shape)


def _target_part(x, shapes):
    parts = split(x, shapes)
    return parts, (1 if len(parts) > 1 else 0)


def _invert(guider, cond, z0, sigmas, mo, store=None):
    """Euler inversion 0 -> sigmas[0] with one cond (no CFG); store[k] = x at sigmas[k]."""
    x = z0.clone()
    s_in = x.new_ones([x.shape[0]])
    n = len(sigmas) - 1
    if store is not None:
        store[n] = x.clone()
    for k in range(n, 0, -1):
        sa, sb = float(sigmas[k]), float(sigmas[k - 1])
        ev = k if sa > 0 else k - 1
        se = float(sigmas[ev])
        guider._inv_step = ev
        x0 = _one(guider.inner_model, cond, x, sigmas[ev] * s_in, mo)
        x = x + (sb - sa) * (x - x0) / se
        if store is not None:
            store[k - 1] = x.clone()
    return x


# ----------------------------------------------------------------------------
# Melodia
# ----------------------------------------------------------------------------

MELODIA_KEY = "zld_melodia"


class MelodiaState:
    def __init__(self, lo, hi):
        self.lo, self.hi = lo, hi
        self.mode = "off"
        self.step = None
        self.order = 0
        self.counts = {}
        self.n_sites = None
        self.n_blocks = None
        self.feats = {}
        self.injected = 0
        self.allow_prefix = False

    def selected(self, bi, order):
        if bi is not None and self.n_blocks:
            f = bi / max(1, self.n_blocks - 1)
        elif self.n_sites:
            f = order / max(1, self.n_sites - 1)
        else:
            return True
        return self.lo - 1e-9 <= f <= self.hi + 1e-9


def make_melodia_override(st, prev=None):
    def call(func, *a, **kw):
        return prev(func, *a, **kw) if prev is not None else func(*a, **kw)

    def override(func, *args, **kwargs):
        to = kwargs.get("transformer_options") or {}
        if MELODIA_KEY not in to or st.mode == "off" or len(args) < 4:
            return call(func, *args, **kwargs)
        q, k, v, heads = args[:4]
        sr = bool(kwargs.get("skip_reshape", False))
        nq = q.shape[2] if sr else q.shape[1]
        nk = k.shape[2] if sr else k.shape[1]
        bi = to.get("block_index", None)
        bi = int(bi) if bi is not None else None
        if nk < nq or (bi is None and nk != nq and not st.allow_prefix):
            return call(func, *args, **kwargs)
        ck = (bi, nq)
        j = st.counts.get(ck, 0)
        st.counts[ck] = j + 1
        order = st.order
        st.order += 1
        if not st.selected(bi, order):
            return call(func, *args, **kwargs)
        key = (st.step, bi, nq, j, order if bi is None else 0)
        if st.mode == "record":
            st.feats[key] = (q.detach().to(st.offload), k.detach().to(st.offload))
            return call(func, *args, **kwargs)
        f = st.feats.get(key)
        if f is None or f[0].shape[1:] != q.shape[1:] or f[1].shape[1:] != k.shape[1:]:
            return call(func, *args, **kwargs)
        qs, ks = f[0].to(q.device, q.dtype), f[1].to(k.device, k.dtype)
        if qs.shape[0] != q.shape[0]:
            qs, ks = qs[:1].expand(q.shape[0], *qs.shape[1:]), ks[:1].expand(k.shape[0], *ks.shape[1:])
        st.injected += 1
        return call(func, qs, ks, v, heads, *args[4:], **kwargs)

    return override


def _melodia_counter(st, prev=None):
    def wrapper(apply_model, args):
        st.order = 0
        st.counts = {}
        out = prev(apply_model, args) if prev is not None else apply_model(args["input"], args["timestep"], **args["c"])
        if st.n_sites is None and st.order > 0:
            st.n_sites = st.order
        return out
    return wrapper


class MelodiaGuider(comfy.samplers.CFGGuider):
    def __init__(self, model_patcher, strength, layer_start, layer_end):
        import comfy.model_management
        st = MelodiaState(layer_start, layer_end)
        st.offload = comfy.model_management.intermediate_device()
        m = model_patcher.clone()
        from .loop_blocks import find_blocks
        st.n_blocks = len(find_blocks(m.model.diffusion_model)) or None
        to = dict(m.model_options.get("transformer_options", {}))
        m.model_options["transformer_options"] = to
        to[MELODIA_KEY] = True
        to["optimized_attention_override"] = make_melodia_override(st, to.get("optimized_attention_override"))
        m.set_model_unet_function_wrapper(_melodia_counter(st, m.model_options.get("model_function_wrapper")))
        from .attn_bridge import install_attention_bridge
        install_attention_bridge(m)
        st.allow_prefix = "yue2" in type(m.model.diffusion_model).__module__
        m.model_options = no_prefix_cache(m.model_options)
        super().__init__(m)
        self.st, self.strength = st, strength

    def inner_sample(self, noise, latent_image, device, sampler, sigmas, denoise_mask, callback, disable_pbar, seed,
                     latent_shapes=None):
        if latent_image is None or torch.count_nonzero(latent_image) == 0:
            raise ValueError("Melodia: connect the source latent as latent_image.")
        return super().inner_sample(noise, latent_image, device, _OwnLoop(self._loop), sigmas, denoise_mask, callback,
                                    disable_pbar, seed, latent_shapes=latent_shapes)

    def _loop(self, model_wrap, sigmas, extra_args, callback, noise, src):
        mo = no_prefix_cache(extra_args.get("model_options", {}))
        st = self.st
        n = len(sigmas) - 1
        a = max(0, min(n - 1, int(round(n * (1.0 - self.strength)))))
        sig = sigmas[a:]
        inv_cond = self.conds.get("source_positive", self.conds.get("negative", self.conds.get("positive")))
        st.feats, st.injected, st.n_sites = {}, 0, None

        # record during inversion (step index = index into sig)
        class _G:
            pass
        st.mode = "record"
        x = src.clone()
        s_in = x.new_ones([x.shape[0]])
        m = len(sig) - 1
        for k in range(m, 0, -1):
            sa, sb = float(sig[k]), float(sig[k - 1])
            ev = k if sa > 0 else k - 1
            st.step = ev
            x0 = _one(self.inner_model, inv_cond, x, sig[ev] * s_in, mo)
            x = x + (sb - sa) * (x - x0) / float(sig[ev])
        st.mode = "inject"
        pos, neg = self.conds.get("positive"), self.conds.get("negative")
        try:
            for i in range(m):
                s, s_next = float(sig[i]), float(sig[i + 1])
                st.step = i
                x0 = _guided(self.inner_model, pos, neg, self.cfg, x, sig[i] * s_in, mo)
                if callback is not None:
                    callback(a + i, x0, x, n)
                x = x0 if s_next == 0 else x + (s_next - s) * (x - x0) / s
        finally:
            st.mode = "off"
            st.feats = {}
        print(f"{LOG}[Melodia] inverted to step {a}/{n} (sigma {float(sig[0]):.3f}); {st.n_sites} self-attention "
              f"sites per call, Q/K injected {st.injected} times")
        return x


# ----------------------------------------------------------------------------
# Region edit (AST)
# ----------------------------------------------------------------------------

class RegionEditGuider(comfy.samplers.CFGGuider):
    def __init__(self, model_patcher, start_s, end_s, clip_s, soft_s, lam, strength, seed, target):
        super().__init__(model_patcher)
        self.a, self.b, self.clip_s, self.soft = start_s, end_s, clip_s, soft_s
        self.lam, self.strength, self.seed, self.target = lam, strength, seed, target
        self.edit_mask = None

    def inner_sample(self, noise, latent_image, device, sampler, sigmas, denoise_mask, callback, disable_pbar, seed,
                     latent_shapes=None):
        if latent_image is None or torch.count_nonzero(latent_image) == 0:
            raise ValueError("Region Edit: connect the source latent as latent_image.")
        return super().inner_sample(noise, latent_image, device, _OwnLoop(self._loop), sigmas, denoise_mask, callback,
                                    disable_pbar, seed, latent_shapes=latent_shapes)

    def _masks(self, src, shapes):
        parts = split(src, shapes)
        ti = 1 if (len(parts) > 1 and self.target == "audio") else 0
        out = []
        for j, p in enumerate(parts):
            if j != ti:
                out.append(torch.zeros_like(p))          # other streams are regenerated freely
                continue
            ax = time_axis(self.inner_model, j, p)
            n = p.shape[ax]
            if self.clip_s > 0:
                fa, fb, fs = self.a / self.clip_s * n, self.b / self.clip_s * n, self.soft / self.clip_s * n
            else:
                fa, fb, fs = self.a * n, self.b * n, self.soft * n
            m = window_mask(n, fa, fb, fs)
            out.append(_expand(m, p, ax).expand_as(p).contiguous())
        return out, ti

    def _loop(self, model_wrap, sigmas, extra_args, callback, noise, src):
        mo = no_prefix_cache(extra_args.get("model_options", {}))
        shapes = getattr(self.inner_model, "latent_shapes", None)
        n = len(sigmas) - 1
        a = max(0, min(n - 1, int(round(n * (1.0 - self.strength)))))
        sig = sigmas[a:]
        inv_cond = self.conds.get("source_positive", self.conds.get("positive"))
        traj = {}
        zT = _invert(self, inv_cond, src, sig, mo, traj)
        edit_parts, ti = self._masks(src, shapes)
        edit = join(edit_parts, src, shapes)
        other = join([torch.ones_like(p) if j != ti else torch.zeros_like(p)
                      for j, p in enumerate(split(src, shapes))], src, shapes)
        gen = torch.Generator(device="cpu").manual_seed(int(self.seed))
        eps = torch.randn(zT.shape, generator=gen, dtype=torch.float32).to(zT.device, zT.dtype)
        x_fresh = self.inner_model.model_sampling.noise_scaling(sig[0:1], eps, src)
        regen = (edit + other).clamp(0, 1)
        x = zT * (1 - regen) + x_fresh * regen
        keep = 1.0 - regen
        pos, neg = self.conds.get("positive"), self.conds.get("negative")
        s_in = x.new_ones([x.shape[0]])
        m = len(sig) - 1
        pulled = 0.0
        for i in range(m):
            s, s_next = float(sig[i]), float(sig[i + 1])
            x0 = _guided(self.inner_model, pos, neg, self.cfg, x, sig[i] * s_in, mo)
            if self.lam > 0:
                ref = traj.get(i)
                if ref is not None:
                    d = (ref - x).float().pow(2)
                    parts = split(d, shapes)
                    gp = []
                    for j, p in enumerate(parts):
                        if p.ndim >= 3:
                            ax = time_axis(self.inner_model, j, p)
                            dims = [dd for dd in range(1, p.ndim) if dd != ax]
                            dm = p.mean(dim=dims, keepdim=True).expand_as(p)
                        else:
                            dm = p
                        gp.append(self.lam * (1 - torch.exp(-dm)))
                    g = join(gp, d, shapes).to(x0.dtype) * keep
                    x0 = (1 - g) * x0 + g * src
                    pulled = max(pulled, float(g.max()))
            if callback is not None:
                callback(a + i, x0, x, n)
            x = x0 if s_next == 0 else x + (s_next - s) * (x - x0) / s
        print(f"{LOG}[RegionEdit] inverted to step {a}/{n}; edit window {self.a}-{self.b} "
              f"({'s' if self.clip_s > 0 else 'fraction'}), max fact-guidance gate {pulled:.2f}")
        return x


# ----------------------------------------------------------------------------
# Timed prompts (FreeAudio)
# ----------------------------------------------------------------------------

def parse_plan(text):
    """'0-3: dog barking\\n3-10: rain' or FreeAudio's '@caption&<0,3>@...' -> [(a, b, caption)]."""
    out = []
    for m in re.finditer(r"@?\s*([^@&]+?)\s*&\s*<\s*([\d.]+)\s*,\s*([\d.]+)\s*>", text):
        out.append((float(m.group(2)), float(m.group(3)), m.group(1).strip()))
    if out:
        return out
    for line in re.split(r"[\n;]", text):
        m = re.match(r"\s*([\d.]+)\s*(?:-|to|–)\s*([\d.]+)\s*s?\s*[:=]\s*(.+)", line)
        if m:
            out.append((float(m.group(1)), float(m.group(2)), m.group(3).strip()))
    return out


class TimedPromptGuider(comfy.samplers.CFGGuider):
    def __init__(self, model_patcher, windows, clip_s, soft_s, global_weight, target):
        super().__init__(model_patcher)
        self.windows = windows          # [(a, b)] matching conds "window_0".. order
        self.clip_s, self.soft, self.gw, self.target = clip_s, soft_s, global_weight, target
        self._masks = None

    def _build(self, x, shapes):
        parts = split(x, shapes)
        ti = 1 if (len(parts) > 1 and self.target == "audio") else 0
        p = parts[ti]
        ax = time_axis(self.inner_model, ti, p)
        n = p.shape[ax]
        ms = []
        for a, b in self.windows:
            fa, fb = (a / self.clip_s * n, b / self.clip_s * n) if self.clip_s > 0 else (a * n, b * n)
            fs = self.soft / self.clip_s * n if self.clip_s > 0 else self.soft * n
            ms.append(window_mask(n, fa, fb, fs))
        M = torch.stack(ms)
        cover = M.sum(0)
        M = M / cover.clamp_min(1.0)
        self._masks = (ti, ax, M, cover.clamp(0, 1))

    def predict_noise(self, x, timestep, model_options={}, seed=None):
        mo = no_prefix_cache(model_options)
        shapes = getattr(self.inner_model, "latent_shapes", None)
        if self._masks is None or self._masks_shape != tuple(x.shape):
            self._build(x, shapes)
            self._masks_shape = tuple(x.shape)
        ti, ax, M, cover = self._masks
        neg = self.conds.get("negative")
        u = _one(self.inner_model, neg, x, timestep, mo) if neg is not None and self.cfg != 1.0 else None

        def g(cond):
            c = _one(self.inner_model, cond, x, timestep, mo)
            return c if u is None else u + self.cfg * (c - u)

        glob = g(self.conds.get("positive"))
        gp = split(glob, shapes)
        tgt = gp[ti]
        acc = torch.zeros_like(tgt)
        for j in range(len(self.windows)):
            cj = self.conds.get(f"window_{j}")
            if cj is None:
                continue
            wj = split(g(cj), shapes)[ti]
            acc = acc + _expand(M[j], tgt, ax) * wj
        cov = _expand(cover, tgt, ax)
        local = acc + (1 - cov) * tgt
        gp[ti] = self.gw * tgt + (1 - self.gw) * local
        return join(gp, glob, shapes)


# ----------------------------------------------------------------------------
# Noise references
# ----------------------------------------------------------------------------

NOISE_IMAGE_TYPES = ["gaussian (reference stats)", "uniform", "shuffled patches", "blurred"]
NOISE_AUDIO_TYPES = ["white", "pink", "brown"]


def noise_image(ref, kind, strength=1.0, seed=0):
    gen = torch.Generator().manual_seed(int(seed))
    r = ref[..., :3].float()
    if kind.startswith("gaussian"):
        m = r.mean(dim=(1, 2), keepdim=True)
        s = r.std(dim=(1, 2), keepdim=True)
        n = m + s * torch.randn(r.shape, generator=gen)
    elif kind == "uniform":
        n = torch.rand(r.shape, generator=gen)
    elif kind == "shuffled patches":
        B, H, W, C = r.shape
        p = max(4, min(H, W) // 16)
        h, w = H // p, W // p
        t = r[:, :h * p, :w * p].reshape(B, h, p, w, p, C).permute(0, 1, 3, 2, 4, 5).reshape(B, h * w, p, p, C)
        t = t[:, torch.randperm(h * w, generator=gen)]
        n = r.clone()
        n[:, :h * p, :w * p] = t.reshape(B, h, w, p, p, C).permute(0, 1, 3, 2, 4, 5).reshape(B, h * p, w * p, C)
    else:
        k = max(3, (min(r.shape[1:3]) // 8) | 1)
        x = r.movedim(-1, 1)
        x = F.avg_pool2d(F.pad(x, (k // 2,) * 4, mode="reflect"), k, stride=1)
        n = x.movedim(1, -1)
    out = (1 - strength) * r + strength * n
    return out.clamp(0, 1)


def noise_audio(ref, kind, seconds=0.0, seed=0):
    wav, sr = ref["waveform"], int(ref["sample_rate"])
    L = wav.shape[-1] if seconds <= 0 else int(seconds * sr)
    gen = torch.Generator().manual_seed(int(seed))
    w = torch.randn(wav.shape[0], wav.shape[1], L, generator=gen)
    if kind != "white":
        X = torch.fft.rfft(w, dim=-1)
        f = torch.fft.rfftfreq(L, 1.0 / sr).clamp_min(1.0)
        X = X / (f.sqrt() if kind == "pink" else f)
        w = torch.fft.irfft(X, n=L, dim=-1)
    rms_ref = wav.float().pow(2).mean().sqrt().clamp_min(1e-4)
    w = w / w.pow(2).mean().sqrt().clamp_min(1e-8) * rms_ref
    return {"waveform": w.clamp(-1, 1), "sample_rate": sr}
