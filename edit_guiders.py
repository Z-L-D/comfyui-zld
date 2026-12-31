# edit_guiders.py
#
# Guiders that run their own sampling loop on a source latent (the SAMPLER
# input of SamplerCustomAdvanced is not used by them):
#
#   VicoEditGuider  VicoEdit (arXiv 2604.04487): inversion-free (FlowEdit-style)
#                   editing that gives the target pass an extra visual-context
#                   image, plus a mask term that keeps the background.
#                   method "shared state": GRAPE (arXiv 2612.46980, github.com/useok-choi/GRAPE, MIT) instead of FlowEdit.
#   StylusGuider    Stylus (arXiv 2411.15913): training-free style transfer by
#                   swapping self-attention keys/values with those recorded
#                   while inverting a style latent (made for mel-spectrogram
#                   images; works on any latent).

import math

import torch

import comfy.model_management
import comfy.sampler_helpers
import comfy.samplers

from .guidance_utils import no_prefix_cache, ranged, RANGED_KEY

LOG = "[ZLD]"


def _one(inner_model, cond, x, sigma, mo):
    return comfy.samplers.calc_cond_batch(inner_model, [cond], x, sigma, mo)[0]


def _guided(inner_model, pos, neg, cfg, x, sigma, mo):
    c = _one(inner_model, pos, x, sigma, mo)
    if neg is None or cfg == 1.0:
        return c
    u = _one(inner_model, neg, x, sigma, mo)
    return u + cfg * (c - u)


class _OwnLoop(comfy.samplers.Sampler):
    def __init__(self, fn):
        self.fn = fn

    def sample(self, model_wrap, sigmas, extra_args, callback, noise, latent_image=None, denoise_mask=None,
               disable_pbar=False):
        return self.fn(model_wrap, sigmas, extra_args, callback, noise, latent_image)


# ----------------------------------------------------------------------------
# VicoEdit
# ----------------------------------------------------------------------------

class VicoEditGuider(comfy.samplers.CFGGuider):
    """
    z_FE starts at the source latent z_src. Per step (sigma s -> s'), K times:
        eps ~ N(0, I);  z_src_s = (1 - s) z_src + s eps;  z_tar_s = z_FE + z_src_s - z_src
        V_k = v_tar(z_tar_s | target prompt + context image) - v_src(z_src_s | source prompt)
    V = mean_k V_k;  z_FE += (s' - s) (V + alpha * grad)
    grad = -2 * keep * (z_src - z0_hat),  z0_hat = z_FE - s V    (mask term; latent space here)

    shared = True is GRAPE. Both prompts are read at one state z_s = (1 - s) z + s eps, so one unconditional call serves
    both (3 calls per draw), and the step is lengthened when the edit is behind schedule:
        u = v_src - v_tar,  d = (z_s - s v_tar) - z_src,  l = s - s'
        gap = <z_src + (1 - s') d - (z + l u), d>;  gap > 0 and <u, d> > 0:  l += gap / <u, d>, at most max_step * l
    max_step = 1 leaves the ordinary step (the paper's "gradient-aligned field"). The mask term keeps the ordinary length.
    """

    def __init__(self, model_patcher, cfg_source, samples, skip_steps, keep_strength, seed, shared=False, max_step=3.0):
        super().__init__(model_patcher)
        self.cfg_source = cfg_source
        self.K = max(1, int(samples))
        self.skip = max(0, int(skip_steps))
        self.alpha = keep_strength
        self.seed = int(seed)
        self.edit_mask = None
        self.shared, self.max_step = bool(shared), max(1.0, float(max_step))

    def _pair(self, x, sig, pos, neg, spos, sneg, mo):
        """Clean estimates (source prompt, target prompt) at one state, sharing the unconditional when both use the same."""
        need_t, need_s = neg is not None and self.cfg != 1.0, sneg is not None and self.cfg_source != 1.0
        conds = [spos, pos] + ([neg] if need_t or (need_s and sneg is neg) else []) + ([sneg] if need_s and sneg is not neg else [])
        out = comfy.samplers.calc_cond_batch(self.inner_model, conds, x, sig, mo)
        cs, ct = out[:2]
        us = out[-1] if need_s else None
        return (us + self.cfg_source * (cs - us) if need_s else cs), (out[2] + self.cfg * (ct - out[2]) if need_t else ct)

    def inner_sample(self, noise, latent_image, device, sampler, sigmas, denoise_mask, callback, disable_pbar, seed,
                     latent_shapes=None):
        if latent_image is None or torch.count_nonzero(latent_image) == 0:
            raise ValueError("VicoEdit: connect the source image's latent as latent_image.")
        return super().inner_sample(noise, latent_image, device, _OwnLoop(self._loop), sigmas, denoise_mask, callback,
                                    disable_pbar, seed, latent_shapes=latent_shapes)

    def _loop(self, model_wrap, sigmas, extra_args, callback, noise, z_src):
        mo = no_prefix_cache(extra_args.get("model_options", {}))
        pos, neg = self.conds.get("positive"), self.conds.get("negative")
        spos, sneg = self.conds.get("source_positive"), self.conds.get("source_negative", neg)
        ms = self.inner_model.model_sampling
        keep = None
        if self.edit_mask is not None and self.alpha > 0:
            from .guidance_utils import split, join
            shapes = getattr(self.inner_model, "latent_shapes", None)
            parts = split(z_src, shapes)
            m = comfy.sampler_helpers.prepare_mask(self.edit_mask, parts[0].shape, z_src.device)
            if m.shape[0] != parts[0].shape[0]:
                m = m[:1].expand(parts[0].shape[0], *m.shape[1:]) if m.ndim == parts[0].ndim else m
                if m.ndim == parts[0].ndim and m.shape[0] != parts[0].shape[0]:
                    m = m[:parts[0].shape[0]]
            keep_parts = [(1.0 - m.to(z_src.dtype)).clamp(0, 1)] + [torch.zeros_like(p) for p in parts[1:]]
            keep = join(keep_parts, z_src, shapes)
        gen = torch.Generator(device="cpu").manual_seed(self.seed)
        z = z_src.clone()
        s_in = z.new_ones([z.shape[0]])
        n = len(sigmas) - 1
        scales = []
        for i in range(min(self.skip, n), n):
            s, s_next = float(sigmas[i]), float(sigmas[i + 1])
            if s <= 0:
                break
            sig = sigmas[i] * s_in
            V = torch.zeros_like(z)
            aim = torch.zeros_like(z)
            for _ in range(self.K):
                eps = torch.randn(z.shape, generator=gen).to(z.device, z.dtype)
                if self.shared:
                    x0s, x0t = self._pair(ms.noise_scaling(sigmas[i], eps, z), sig, pos, neg, spos, sneg, mo)
                    V += (x0s - x0t) / s
                    aim += x0t / self.K
                    continue
                zs = ms.noise_scaling(sigmas[i], eps, z_src)
                zt = z + zs - z_src
                x0s = _guided(self.inner_model, spos, sneg, self.cfg_source, zs, sig, mo)
                x0t = _guided(self.inner_model, pos, neg, self.cfg, zt, sig, mo)
                V += (zt - x0t) / s - (zs - x0s) / s
            V /= self.K
            step = V
            z0_hat = z - s * V
            if keep is not None:
                step = step + self.alpha * (-2.0 * keep * (z_src - z0_hat))
            z_new = z + (s_next - s) * step
            if self.shared and self.max_step > 1.0:
                extra = extra_step(z, z_src, -V, aim, s, s_next, self.max_step)
                z_new = z_new - extra * V
                scales.append(1.0 + float(extra.mean()) / max(s - s_next, 1e-12))
            z = z_new
            if callback is not None:
                callback(i, z0_hat, z, n)
        if scales:
            print(f"{LOG} VicoEdit (GRAPE): step lengths x{min(scales):.2f} to x{max(scales):.2f}, mean x{sum(scales) / len(scales):.2f}")
        return z


def extra_step(z, z_src, u, aim, s, s_next, cap, eps=1e-6):
    """GRAPE's addition to the step length l = s - s_next, per picture, shaped to broadcast over z."""
    l = s - s_next
    flat = lambda t: t.float().flatten(1)
    d = flat(aim - z_src)
    gap = ((1.0 - s_next) * d - flat(z - z_src) - l * flat(u)).mul(d).sum(1)
    ud = (flat(u) * d).sum(1)
    add = torch.where((gap > 0) & (ud > eps), gap / (ud + eps), torch.zeros_like(gap)).clamp(max=(cap - 1.0) * l)
    return add.view(-1, *[1] * (z.ndim - 1)).to(z.dtype)


# ----------------------------------------------------------------------------
# Stylus
# ----------------------------------------------------------------------------

STYLUS_KEY = "zld_stylus"


class StylusState:
    def __init__(self, gamma, alpha, temperature, fraction):
        self.gamma, self.alpha, self.T, self.fraction = gamma, alpha, temperature, fraction
        self.mode = "off"         # "record_c", "record_s", "inject"
        self.step = None
        self.site = 0             # qualifying attention calls so far in this model call
        self.counts = {}          # (block, n_queries) -> calls so far in this model call
        self.n_sites = None       # qualifying calls per model call (first call)
        self.n_blocks = None      # main transformer blocks (when the model reports block_index)
        self.feats = {"record_c": {}, "record_s": {}}   # mode -> {(step, site): (q, k, v)}
        self.offload = comfy.model_management.intermediate_device()
        self.injected = 0
        self.allow_prefix = False   # keys = [prefix, queries] without block_index (YuE 2 lyric KV prefix)
        self.start, self.end, self.ramp = 0.0, 1.0, 0.0   # injection window, fractions of the steps (0 = first)
        self.weights = {}         # step -> injection strength in [0, 1]

    def window_weight(self, i, n):
        """Strength of the injection at step i of n: 1 inside [start, end], fading to 0 over `ramp` outside."""
        f = i / n if n > 0 else 0.0
        if self.start - 1e-9 <= f <= self.end + 1e-9:
            return 1.0
        if self.ramp <= 0:
            return 0.0
        d = (self.start - f) if f < self.start else (f - self.end)
        return max(0.0, 1.0 - d / self.ramp)

    def selected(self, key):
        bi, order = key[1], key[3]
        if bi is not None and self.n_blocks:
            return bi >= self.n_blocks - max(1, int(math.ceil(self.n_blocks * self.fraction)))
        if self.n_sites is None:
            return True
        return order >= self.n_sites - max(1, int(math.ceil(self.n_sites * self.fraction)))

    def prune(self):
        for d in self.feats.values():
            for key in [k for k in d if not self.selected((None, k[1], k[2], k[4]))]:
                del d[key]


def make_stylus_override(st, prev=None):
    def call(func, *a, **kw):
        if prev is not None:
            return prev(func, *a, **kw)
        return func(*a, **kw)

    def override(func, *args, **kwargs):
        to = kwargs.get("transformer_options") or {}
        if STYLUS_KEY not in to or st.mode == "off" or len(args) < 4:
            return call(func, *args, **kwargs)
        q, k, v, heads = args[:4]
        sr = bool(kwargs.get("skip_reshape", False))
        nq = q.shape[2] if sr else q.shape[1]
        nk = k.shape[2] if sr else k.shape[1]
        bi = to.get("block_index", None)
        bi = int(bi) if bi is not None else None
        # self-attention only: same length (UNets, LTX-2), or joint attention whose keys cover the queries
        if nk < nq or (bi is None and nk != nq and not st.allow_prefix):
            return call(func, *args, **kwargs)
        ck = (bi, nq)
        j = st.counts.get(ck, 0)
        st.counts[ck] = j + 1
        order = st.site
        st.site += 1
        site = (bi, nq, j, order if bi is None else 0)
        if not st.selected((None, bi, nq, order)):
            return call(func, *args, **kwargs)
        key = (st.step,) + site
        if st.mode in ("record_c", "record_s"):
            if st.weights.get(st.step, 1.0) > 0.0:
                st.feats[st.mode][key] = tuple(t.detach().to(st.offload) for t in (q, k, v))
            return call(func, *args, **kwargs)
        w = st.weights.get(st.step, 1.0)
        if w <= 0.0:
            return call(func, *args, **kwargs)
        fc = st.feats["record_c"].get(key)
        fs = st.feats["record_s"].get(key)
        if fc is None or fs is None or fc[0].shape[1:] != q.shape[1:]:
            return call(func, *args, **kwargs)
        dev, dt = q.device, q.dtype
        Qc, Kc, Vc = (t.to(dev, dt) for t in fc)
        _, Ks, Vs = (t.to(dev, dt) for t in fs)
        if Qc.shape[0] != q.shape[0]:
            Qc, Kc, Vc, Ks, Vs = (t[:1].expand(q.shape[0], *t.shape[1:]) for t in (Qc, Kc, Vc, Ks, Vs))
        qb = (st.gamma * Qc + (1.0 - st.gamma) * q) * st.T
        rest = args[4:]
        out_c = call(func, qb, Kc, Vc, heads, *rest, **kwargs)
        out_s = call(func, qb, Ks, Vs, heads, *rest, **kwargs)
        st.injected += 1
        inj = out_c + st.alpha * (out_s - out_c)
        if w >= 1.0:
            return inj
        # ramp: blend the injected attention with the model's own
        own = call(func, *args, **kwargs)
        return own + w * (inj - own)

    return override


def _site_counter(st, prev=None):
    def wrapper(apply_model, args):
        st.site = 0
        st.counts = {}
        out = prev(apply_model, args) if prev is not None else apply_model(args["input"], args["timestep"], **args["c"])
        if st.n_sites is None and st.site > 0:
            st.n_sites = st.site
            st.prune()
        return out
    return wrapper


def adain(c, s):
    dims = [0] + list(range(2, c.ndim))
    mc, sc = c.mean(dims, keepdim=True), c.std(dims, keepdim=True).clamp_min(1e-6)
    ms, ss = s.mean(dims, keepdim=True), s.std(dims, keepdim=True)
    return (c - mc) / sc * ss + ms


class StylusGuider(comfy.samplers.CFGGuider):
    """
    Invert the content (latent_image) and the style latent with the model (Euler, the
    given sigmas, no CFG), recording self-attention Q/K/V at the last `fraction` of
    the self-attention sites. Then sample from AdaIN(z_T content, z_T style):
        Q' = T * (gamma Q_c + (1 - gamma) Q)
        out = A(Q', K_c, V_c) + alpha (A(Q', K_s, V_s) - A(Q', K_c, V_c))
    """

    def __init__(self, model_patcher, gamma, alpha, temperature, fraction, use_adain, start=0.0, end=1.0, ramp=0.0):
        st = StylusState(gamma, alpha, temperature, fraction)
        st.start, st.end, st.ramp = float(min(start, end)), float(max(start, end)), float(ramp)
        m = model_patcher.clone()
        from .loop_blocks import find_blocks
        st.n_blocks = len(find_blocks(m.model.diffusion_model)) or None
        to = dict(m.model_options.get("transformer_options", {}))
        m.model_options["transformer_options"] = to
        to[STYLUS_KEY] = True
        to["optimized_attention_override"] = make_stylus_override(st, to.get("optimized_attention_override"))
        m.set_model_unet_function_wrapper(_site_counter(st, m.model_options.get("model_function_wrapper")))
        from .attn_bridge import install_attention_bridge
        install_attention_bridge(m)
        st.allow_prefix = "yue2" in type(m.model.diffusion_model).__module__
        m.model_options = no_prefix_cache(m.model_options)
        super().__init__(m)
        self.st = st
        self.use_adain = use_adain
        self.style = None

    def inner_sample(self, noise, latent_image, device, sampler, sigmas, denoise_mask, callback, disable_pbar, seed,
                     latent_shapes=None):
        if latent_image is None or torch.count_nonzero(latent_image) == 0:
            raise ValueError("Stylus: connect the content latent as latent_image.")
        return super().inner_sample(noise, latent_image, device, _OwnLoop(self._loop), sigmas, denoise_mask, callback,
                                    disable_pbar, seed, latent_shapes=latent_shapes)

    def _x0(self, x, sigma, mo):
        return _one(self.inner_model, self.conds.get("positive"), x, sigma, mo)

    def _invert(self, z0, sigmas, mo, mode):
        st = self.st
        st.mode = mode
        x = z0.clone()
        s_in = x.new_ones([x.shape[0]])
        n = len(sigmas) - 1
        for k in range(n, 0, -1):
            sa, sb = float(sigmas[k]), float(sigmas[k - 1])
            ev = k if sa > 0 else k - 1
            se = float(sigmas[ev])
            st.step = ev
            x0 = self._x0(x, sigmas[ev] * s_in, mo)
            x = x + (sb - sa) * (x - x0) / se
        st.mode = "off"
        return x

    def _loop(self, model_wrap, sigmas, extra_args, callback, noise, content):
        mo = extra_args.get("model_options", {})
        st = self.st
        seg_n = len(sigmas) - 1
        if ranged(mo):
            # Inside a Ranged Guider: the Ranged Guider picks the steps, so inject on all of them. Stylus inverts
            # the content from clean, so it has to own the first steps of the run; invert over the whole run.
            full = mo.get("transformer_options", {}).get("zld_run_sigmas")
            if full is not None:
                full = full.to(sigmas.device, sigmas.dtype)
                if len(full) < len(sigmas) or not torch.allclose(full[:len(sigmas)], sigmas, rtol=1e-4, atol=1e-6):
                    raise ValueError("Stylus inside a Ranged Guider must own the first steps of the run: it inverts "
                                     "the clean content latent, which only exists at the start.")
                sigmas = full
            st.weights = {}
        else:
            n_all = len(sigmas) - 1
            st.weights = {i: st.window_weight(i, n_all) for i in range(n_all)}
        st.feats = {"record_c": {}, "record_s": {}}
        st.n_sites = None
        st.injected = 0
        style = self.style
        if getattr(style, "is_nested", False):
            import comfy.utils
            style = comfy.utils.pack_latents(style.unbind())[0]
        style = self.inner_model.process_latent_in(style.to(content.device, content.dtype))
        if style.shape != content.shape:
            import torch.nn.functional as F
            style = F.interpolate(style.reshape(style.shape[0], -1, *style.shape[-2:]), size=content.shape[-2:],
                                  mode="bilinear", align_corners=False).reshape(*style.shape[:-2], *content.shape[-2:]) \
                if style.ndim == content.ndim and style.shape[:-2] == content.shape[:-2] else None
            if style is None:
                raise ValueError("Stylus: the style latent must have the same shape as the content latent.")
        zc = self._invert(content, sigmas, mo, "record_c")
        zs = self._invert(style, sigmas, mo, "record_s")
        x = adain(zc, zs) if self.use_adain else zc
        s_in = x.new_ones([x.shape[0]])
        st.mode = "inject"
        n = seg_n
        try:
            for i in range(n):
                s, s_next = float(sigmas[i]), float(sigmas[i + 1])
                st.step = i
                x0 = self._x0(x, sigmas[i] * s_in, mo)
                if callback is not None:
                    callback(i, x0, x, n)
                x = x0 if s_next == 0 else x + (s_next - s) * (x - x0) / s
        finally:
            st.mode = "off"
        if not st.n_sites:
            print(f"{LOG}[Stylus] no attention calls of this model could be hooked; the result is a plain "
                  f"inversion + resampling without style injection.")
        print(f"{LOG}[Stylus] {st.n_sites} self-attention sites per call, injected {st.injected} times "
              f"(gamma {st.gamma}, alpha {st.alpha}, T {st.T})")
        st.feats = {"record_c": {}, "record_s": {}}
        return x
