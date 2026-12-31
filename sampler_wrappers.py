# sampler_wrappers.py
#
# SAMPLER -> SAMPLER wrappers. Each one wraps any ComfyUI sampler (euler,
# res_multistep, the ZLD RF solvers, ...) and changes what the sampler sees
# when it calls the guider, or the noise it starts from. Because they sit
# between the sampler and the guider they work with every guider (CFG, EMAG,
# TrajCFG, JRR, Delta, ...) and every target model (MOSS, LTX-2, H3,
# Qwen-Image 2.1, ACE-Step, YuE2), all of which are flow-matching models:
#     x_s = (1 - s) x0 + s eps,   v = eps - x0,   x0 = x - s v
#
#   TemperatureSampler   Temporal Score Rescaling (TSR, arXiv 2510.01184) and
#                        variance-corrective temperature sampling (VCTS,
#                        arXiv 2607.10853). Zero extra model calls.
#   DiFASampler          DiFA history-consensus refinement of the x0
#                        prediction (arXiv 2607.17972, paper App. A.3 core).
#   NoiseShapingSampler  prompt-residual seed shaping (arXiv 2511.07756) and
#                        Noise-Level Guidance (arXiv 2509.13936): refine the
#                        starting noise before sampling.

import math

import torch
import torch.nn.functional as F

import comfy.samplers

from .guidance_utils import schedule_position, split, join, no_prefix_cache

LOG = "[ZLD]"


# ----------------------------------------------------------------------------
# plumbing
# ----------------------------------------------------------------------------

class GuiderProxy:
    """Looks like the guider to the sampler, but routes each call through fn."""

    def __init__(self, guider, fn):
        self.__dict__["_g"] = guider
        self.__dict__["_fn"] = fn

    def __call__(self, x, sigma, model_options={}, seed=None, **kw):
        return self._fn(self._g, x, sigma, model_options, seed)

    def __getattr__(self, name):
        return getattr(self.__dict__["_g"], name)

    def __setattr__(self, name, value):
        setattr(self.__dict__["_g"], name, value)


def masked(model_wrap, sigmas, noise, latent_image, denoise_mask):
    """The guider with ComfyUI's own noise-mask handling, for samplers that run their own loop. Where the mask is 0 (an
    inpainting surround, locked audio) the model sees the source at the current noise level and predicts the source."""
    if denoise_mask is None or latent_image is None:
        return model_wrap
    k = comfy.samplers.KSamplerX0Inpaint(model_wrap, sigmas)
    k.latent_image, k.noise = latent_image, noise
    return GuiderProxy(model_wrap, lambda g, x, sigma, mo, seed: k(x, sigma, denoise_mask, model_options=mo, seed=seed))


class WrappedSampler(comfy.samplers.Sampler):
    def __init__(self, inner):
        self.inner = inner

    def max_denoise(self, model_wrap, sigmas):
        return self.inner.max_denoise(model_wrap, sigmas)

    def sample(self, model_wrap, sigmas, extra_args, callback, noise, latent_image=None, denoise_mask=None,
               disable_pbar=False):
        raise NotImplementedError


def sigma_column(sigma, x):
    """Per-batch sigma as a tensor broadcastable to x (float32)."""
    s = sigma.detach().float().reshape(-1) if isinstance(sigma, torch.Tensor) else torch.tensor([float(sigma)])
    s = s.to(x.device)
    if s.numel() == 1:
        return s.reshape([1] * x.ndim)
    return s.reshape([s.shape[0]] + [1] * (x.ndim - 1))


def first_sigma(sigma):
    return float(sigma.detach().float().flatten()[0]) if isinstance(sigma, torch.Tensor) else float(sigma)


def guider_conds(guider):
    conds = getattr(guider, "conds", {}) or {}
    return conds.get("positive", None), conds.get("negative", None)


def cond_uncond(guider, x, sigma, model_options):
    """(x0_cond, x0_uncond) from the guider's own processed conds; one call per cond (H3 safe)."""
    pos, neg = guider_conds(guider)
    inner = guider.inner_model
    model_options = no_prefix_cache(model_options)
    c = comfy.samplers.calc_cond_batch(inner, [pos], x, sigma, model_options)[0]
    u = comfy.samplers.calc_cond_batch(inner, [neg], x, sigma, model_options)[0] if neg is not None else None
    return c, u


def _pool(t, k):
    """Stride-1 average pool over all site dims of [B, C, *sites] (1-3 site dims, kernel clipped to the size)."""
    nd = t.ndim - 2
    if nd <= 0:
        return t
    if nd > 3:
        shp = t.shape
        return _pool(t.reshape(shp[0], -1, *shp[-2:]), k).reshape(shp)
    ks = tuple(max(1, min(k, n) if min(k, n) % 2 else min(k, n) - 1) for n in t.shape[2:])
    pads = tuple(kk // 2 for kk in ks)
    fn = (F.avg_pool1d, F.avg_pool2d, F.avg_pool3d)[nd - 1]
    return fn(t, ks, 1, pads, count_include_pad=False)


# ----------------------------------------------------------------------------
# TSR + VCTS
# ----------------------------------------------------------------------------

def tsr_x0(x, x0, s, k, sigma_p):
    """
    Temporal Score Rescaling for a flow model. The eps prediction is scaled by
        r = (eta sigma_p^2 + 1) / (eta sigma_p^2 / k + 1),  eta = ((1-s)/s)^2
    and x0 is recomputed from it. Written in x0 form so it is finite at s = 1:
        x0' = x0 - c (x - (1-s) x0),  c = (r - 1) / (1 - s)
    k < 1 lowers the sampling temperature (sharper, less noisy detail);
    sigma_p sets how far into the low-noise end the change reaches.
    """
    s = s.clamp(1e-4, 1.0)
    sp2 = sigma_p * sigma_p
    eta = ((1.0 - s) / s) ** 2
    c = ((1.0 - s) / (s * s)) * sp2 * (1.0 - 1.0 / k) / (eta * sp2 / k + 1.0)
    return x0 - c * (x - (1.0 - s) * x0)


class TemperatureSampler(WrappedSampler):
    """
    VCTS (temperature gamma < 1 on the early steps). For flow models the
    paper's temperature step reduces to evaluating the model at
        x~ = x / D,  s~ = sqrt(gamma) s / D,  D = 1 - (1 - sqrt(gamma)) s
    and using its x0 prediction as is (derivation in the README), so it costs
    nothing extra. TSR then rescales the eps implied by that x0.
    """

    def __init__(self, inner, mode, tsr_k, tsr_sigma_p, vcts_gamma, vcts_until, start_percent, end_percent):
        super().__init__(inner)
        self.mode = mode
        self.k = tsr_k
        self.sigma_p = tsr_sigma_p
        self.gamma = vcts_gamma
        self.vcts_until = vcts_until
        self.start = start_percent
        self.end = end_percent

    def _fn(self, g, x, sigma, model_options, seed):
        step, total, _ = schedule_position(sigma, model_options)
        frac = (step / total) if step is not None else 0.0
        s = sigma_column(sigma, x)
        use_v = self.mode in ("VCTS", "TSR + VCTS") and frac < self.vcts_until and self.gamma != 1.0
        use_t = self.mode in ("TSR", "TSR + VCTS") and self.start <= frac < self.end + 1e-9 and self.k != 1.0
        if use_v:
            sg = math.sqrt(self.gamma)
            d = 1.0 - (1.0 - sg) * s
            sf = sigma.float() if isinstance(sigma, torch.Tensor) else torch.tensor(float(sigma))
            sig_in = (sg * sf / (1.0 - (1.0 - sg) * sf))
            sig_in = sig_in.to(sigma.dtype) if isinstance(sigma, torch.Tensor) else float(sig_in)
            x0 = g(x / d.to(x.dtype), sig_in, model_options=model_options, seed=seed)
        else:
            x0 = g(x, sigma, model_options=model_options, seed=seed)
        if use_t:
            x0 = tsr_x0(x.float(), x0.float(), s, self.k, self.sigma_p).to(x0.dtype)
        return x0

    def sample(self, model_wrap, sigmas, extra_args, callback, noise, latent_image=None, denoise_mask=None,
               disable_pbar=False):
        print(f"{LOG}[Temperature] mode={self.mode} k={self.k} sigma_p={self.sigma_p} gamma={self.gamma} "
              f"vcts_until={self.vcts_until}")
        return self.inner.sample(GuiderProxy(model_wrap, self._fn), sigmas, extra_args, callback, noise,
                                 latent_image, denoise_mask, disable_pbar)


# ----------------------------------------------------------------------------
# DiFA
# ----------------------------------------------------------------------------

def _align_channels(h, ref):
    """Match each channel's mean/std of h to ref (per batch item)."""
    dims = tuple(range(2, h.ndim))
    if not dims:
        return h
    hm, hs = h.mean(dims, keepdim=True), h.std(dims, keepdim=True).clamp_min(1e-6)
    rm, rs = ref.mean(dims, keepdim=True), ref.std(dims, keepdim=True)
    return (h - hm) / hs * rs + rm


def difa_refine(x0, hist, l_now, omega, tau, mu, snr_lo, low_kernel=5):
    """
    One DiFA refinement of x0 [B, C, *sites] given history [(x0_j, l_j)].
      x~_j  = channel-aligned history; m_j = mean cosine(avgpool3 x0, avgpool3 x~_j)
      q_j   = tau * standardise_j(m_j) - mu |l - l_j|;  a = softmax_j(q)
      x0_cons = sum a_j x~_j;   r = x0 - x0_cons;  r_perp = r minus its x0 component
      out   = x0 + omega (lowpass5(r_perp) + sigmoid(l) highpass(r_perp))
    Skipped when l < snr_lo (very noisy steps) or there is no history.
    """
    if not hist or l_now < snr_lo or x0.ndim < 3:
        return x0
    xf = x0.float()
    al = [_align_channels(h.to(xf.device, torch.float32), xf) for h, _ in hist]
    pc = _pool(xf, 3)
    ms = []
    for a in al:
        cos = F.cosine_similarity(pc, _pool(a, 3), dim=1)            # [B, *sites]
        ms.append(cos.reshape(cos.shape[0], -1).mean(1))              # [B]
    m = torch.stack(ms, 1)                                            # [B, K]
    if m.shape[1] > 1:
        m = (m - m.mean(1, keepdim=True)) / m.std(1, keepdim=True).clamp_min(1e-6)
    else:
        m = m * 0
    dl = torch.tensor([abs(l_now - lj) for _, lj in hist], device=xf.device, dtype=torch.float32)
    q = tau * m - mu * dl[None]
    w = torch.softmax(q, 1)                                           # [B, K]
    cons = sum(w[:, j].reshape([-1] + [1] * (xf.ndim - 1)) * al[j] for j in range(len(al)))
    r = xf - cons
    b = xf.shape[0]
    rf, xf_f = r.reshape(b, -1), xf.reshape(b, -1)
    coef = (rf * xf_f).sum(1) / (xf_f * xf_f).sum(1).clamp_min(1e-8)
    r_perp = r - coef.reshape([-1] + [1] * (xf.ndim - 1)) * xf
    low = _pool(r_perp, low_kernel)
    high = r_perp - low
    lam = 1.0 / (1.0 + math.exp(-l_now))
    return (xf + omega * (low + lam * high)).to(x0.dtype)


class DiFASampler(WrappedSampler):
    def __init__(self, inner, omega, history, tau, mu, snr_lo, start_percent, end_percent):
        super().__init__(inner)
        self.omega, self.K, self.tau, self.mu, self.snr_lo = omega, history, tau, mu, snr_lo
        self.start, self.end = start_percent, end_percent
        self.hist = []  # per modality: list of (x0_raw, l)
        self.last_sigma = None

    def _fn(self, g, x, sigma, model_options, seed):
        x0 = g(x, sigma, model_options=model_options, seed=seed)
        s = first_sigma(sigma)
        if self.last_sigma is not None and s > self.last_sigma + 1e-6:
            self.hist = []
        self.last_sigma = s
        sc = min(max(s, 1e-6), 1 - 1e-6)
        l_now = math.log(((1 - sc) / sc) ** 2)
        step, total, _ = schedule_position(sigma, model_options)
        frac = (step / total) if step is not None else 0.0
        shapes = getattr(getattr(g, "inner_model", None), "latent_shapes", None)
        parts = split(x0, shapes)
        while len(self.hist) < len(parts):
            self.hist.append([])
        active = self.start <= frac < self.end + 1e-9
        out = []
        for i, p in enumerate(parts):
            h = [e for e in self.hist[i] if e[0].shape == p.shape]
            out.append(difa_refine(p, h, l_now, self.omega, self.tau, self.mu, self.snr_lo) if active else p)
            self.hist[i] = (h + [(p.detach().clone(), l_now)])[-self.K:]
        return join(out, x0, shapes)

    def sample(self, model_wrap, sigmas, extra_args, callback, noise, latent_image=None, denoise_mask=None,
               disable_pbar=False):
        self.hist, self.last_sigma = [], None
        print(f"{LOG}[DiFA] omega={self.omega} K={self.K} tau={self.tau} mu={self.mu} snr_lo={self.snr_lo}")
        return self.inner.sample(GuiderProxy(model_wrap, self._fn), sigmas, extra_args, callback, noise,
                                 latent_image, denoise_mask, disable_pbar)


# ----------------------------------------------------------------------------
# Seed shaping + Noise-Level Guidance
# ----------------------------------------------------------------------------

def _eps_from_x0(x, x0, s):
    return (x - (1.0 - s) * x0) / max(s, 1e-4)


class NoiseShapingSampler(WrappedSampler):
    """
    Refines the starting noise with the guider's own positive/negative conds,
    then runs the wrapped sampler on it.

    Seed shaping (arXiv 2511.07756): probe the model once at sigma_probe,
      r = v(y) - v(empty), take its direction, remove the part along z,
      z~ = z + delta * dir, rescale to |z|.  (2 model calls)
    Noise-Level Guidance (arXiv 2509.13936): repeat `iterations` times
      d = eps(n|y) - eps(n|empty) at sigma_probe, clip |d| to tau,
      n = n - d + N(0, jitter), rescale to |n|.  (2 calls per iteration)
    delta and tau are given for a 16k-dim latent (SD 64x64x4, |z| = 128) and
    scaled by |z| / 128 so they mean the same at any resolution.
    """

    def __init__(self, inner, mode, sigma_probe, shaping_delta, nlg_iterations, nlg_tau, nlg_jitter):
        super().__init__(inner)
        self.mode = mode
        self.sigma_probe = sigma_probe
        self.delta = shaping_delta
        self.iters = nlg_iterations
        self.tau = nlg_tau
        self.jitter = nlg_jitter

    def _probe(self, g, n, latent_image, mo, s_val):
        ms = g.inner_model.model_sampling
        sig = torch.full((n.shape[0],), s_val, device=n.device, dtype=torch.float32)
        lat = latent_image if latent_image is not None else torch.zeros_like(n)
        x = ms.noise_scaling(sig.to(n.dtype), n, lat)
        c, u = cond_uncond(g, x, sig, mo)
        return x, c, u

    def sample(self, model_wrap, sigmas, extra_args, callback, noise, latent_image=None, denoise_mask=None,
               disable_pbar=False):
        pos, neg = guider_conds(model_wrap)
        if pos is None or neg is None:
            print(f"{LOG}[NoiseShaping] needs a guider with positive and negative conds; noise left as is.")
            return self.inner.sample(model_wrap, sigmas, extra_args, callback, noise, latent_image, denoise_mask,
                                     disable_pbar)
        mo = extra_args.get("model_options", {})
        shapes = getattr(model_wrap.inner_model, "latent_shapes", None)
        s_val = min(float(self.sigma_probe), float(sigmas[0]))
        n = noise.clone()
        gen = torch.Generator(device="cpu").manual_seed(int(extra_args.get("seed", 0) or 0) + 7919)
        with torch.no_grad():
            if self.mode in ("seed shaping", "seed shaping + NLG"):
                x, c, u = self._probe(model_wrap, n, latent_image, mo, s_val)
                r = split(((x - c) - (x - u)) / s_val, shapes)   # v(y) - v(empty)
                zs = split(n, shapes)
                out = []
                for zi, ri in zip(zs, r):
                    b = zi.shape[0]
                    zf, rf = zi.float().reshape(b, -1), ri.float().reshape(b, -1)
                    zn = zf.norm(dim=1, keepdim=True)
                    d = rf / rf.norm(dim=1, keepdim=True).clamp_min(1e-8)
                    zu = zf / zn.clamp_min(1e-8)
                    d = d - (d * zu).sum(1, keepdim=True) * zu
                    d = d / d.norm(dim=1, keepdim=True).clamp_min(1e-8)
                    zt = zf + self.delta * (zn / 128.0) * d
                    zt = zt / zt.norm(dim=1, keepdim=True).clamp_min(1e-8) * zn
                    out.append(zt.reshape(zi.shape).to(zi.dtype))
                n = join(out, n, shapes)
                print(f"{LOG}[NoiseShaping] seed shaping at sigma {s_val:.3f}, delta {self.delta}")
            if self.mode in ("NLG", "seed shaping + NLG"):
                for it in range(int(self.iters)):
                    x, c, u = self._probe(model_wrap, n, latent_image, mo, s_val)
                    d = split(_eps_from_x0(x, c, s_val) - _eps_from_x0(x, u, s_val), shapes)
                    ns = split(n, shapes)
                    out = []
                    for ni, di in zip(ns, d):
                        b = ni.shape[0]
                        nf, df = ni.float().reshape(b, -1), di.float().reshape(b, -1)
                        nn_ = nf.norm(dim=1, keepdim=True)
                        tau = self.tau * nn_ / 128.0
                        dn = df.norm(dim=1, keepdim=True)
                        df = df * torch.clamp(tau / dn.clamp_min(1e-8), max=1.0)
                        jit = torch.randn(nf.shape, generator=gen).to(nf.device) * self.jitter
                        nf = nf - df + jit
                        nf = nf / nf.norm(dim=1, keepdim=True).clamp_min(1e-8) * nn_
                        out.append(nf.reshape(ni.shape).to(ni.dtype))
                    n = join(out, n, shapes)
                print(f"{LOG}[NoiseShaping] NLG {int(self.iters)} iterations at sigma {s_val:.3f}, tau {self.tau}")
        return self.inner.sample(model_wrap, sigmas, extra_args, callback, n, latent_image, denoise_mask,
                                 disable_pbar)
