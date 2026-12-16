# spectral_tracing.py
#
# Spectral Tracing (arXiv 2612.12113) and SPEED's spectral noise expansion (arXiv 2605.18736), written from the
# papers. The official Spectral Tracing code and ComfyUI node were still "coming soon" on 15 Dec 2026; replace
# or cross-check this module when they appear.
#
# Idea: early steps run on a smaller latent while its missing high frequencies are still under the noise. At every
# step the sampler estimates this sample's full-resolution power at the current Nyquist ring and grows the latent
# to the "spectral frontier" once that power rises above the noise floor of the next step.
#
#   noise floor     F(t) = 1/2 (sqrt((1-d)^2 + 4 d / q(t)) - (1-d)),  q(t) = (1-t)^2 / t^2,  d = delta   (S3)
#   reading         C_w(t) = Re<x_t, x0_hat>_w / (1 - t)  on the reliable rings W_n                          (4)
#   estimate        Algorithm 1: GLS of the deviations y_w = log C_w - m_w - a_w with a log-frequency Markov
#                   covariance K_ww' = s_w s_w' exp(-|log w - log w'| / l), VAE map (a_w, lambda_w, R),
#                   reading noise nu_w(t); point estimate = lognormal mode exp(mu - eta^2)                (S5-S11)
#   rule            grow after the step t -> t' if P_hat(n/2) >= F(t'); new side n' = first tested side m >= n
#                   with P_hat(m/2) < F(t'), else full size                                                (7)
#   expansion       orthonormal DCT of x_t, copy the low block, fill new coefficients with t * (the matching DCT
#                   coefficients of ONE full-size noise draw, whose low block also started the run), inverse DCT
#                   at the new size, rescale by k = r / (1 + (r-1) t) and resume at t~ = r t / (1 + (r-1) t),
#                   r = side ratio                                                                          (S1)
#
# Rings: <f, g>_w is the mean of Re(F conj G) over orthonormal 2D FFT coefficients whose radius in cycles per
# image rounds to w, over channels (and frames for video), so white noise has unit power.
#
# Calibration (once per model and output size; the paper used 600 FLUX.2 generations): m_w, s_w (mean / sd of log
# full-size ring power of VAE round trips), eps_w (round-trip error), per tested side n: W_n (S4), a_w, lambda_w,
# R (regression of the log power of the area-downsampled re-encode on the full-size deviation), and l per target
# ring (least-squares fit of the deviation correlations). See `calibrate`.
#
# Without a calibration the sampler uses a per-sample fallback that is NOT the paper's estimator: a weighted
# log-log line through the readings (a = 0, lambda = 1, i.e. the paper's "w/o VAE map" ablation, which tends to
# grow late = conservative), extrapolated to the target ring with its regression variance.
#
# Not specified in the papers (exposed or documented): shrinkage of R toward its diagonal with few calibration
# samples (0.5), the minimum number of readable rings (3), the handling of the schedule after a growth (the next
# base sigma after t' follows t~), non-square latents (side = min(h, w); both sides scale by the same ratio and are
# rounded to the patch step), video (spatial growth only, rings pooled over frames), and a safety guard that grows
# to full size once the next sigma is at or below `force_full_sigma` (default 0.1) if the estimator never fired.

import json
import math
import os

import torch

LOG = "[ZLD][SpectralTracing]"


# ---------------------------------------------------------------------------------------------- math helpers

def q_of(t):
    t = min(max(float(t), 1e-6), 1.0 - 1e-9)
    return (1.0 - t) ** 2 / t ** 2


def noise_floor(t, delta):
    if t <= 0:
        return 0.0
    if t >= 1:
        return float("inf")
    q = q_of(t)
    d = float(delta)
    return 0.5 * (math.sqrt((1 - d) ** 2 + 4 * d / q) - (1 - d))


def t_delta(P, delta):
    d = float(delta)
    P = max(float(P), 1e-12)
    den = P * (1 + P - d)
    if den <= 0:
        return 1.0
    return 1.0 / (1.0 + math.sqrt(d / den))


def _ring_index(h, w, device):
    ky = torch.fft.fftfreq(h, d=1.0 / h, device=device).abs()
    kx = torch.fft.fftfreq(w, d=1.0 / w, device=device).abs()
    return torch.sqrt(ky[:, None] ** 2 + kx[None, :] ** 2).round().long()


def ring_products(f, g, max_ring):
    """<f, g>_w for w = 0..max_ring and the coefficient count N_w (channels x frames x ring size)."""
    f = f.float()
    g = g.float()
    if f.ndim == 5:  # [B, C, T, H, W] -> pool frames as channels
        f = f.flatten(1, 2)
        g = g.flatten(1, 2)
    F_ = torch.fft.fft2(f, norm="ortho")
    G_ = torch.fft.fft2(g, norm="ortho")
    prod = (F_ * G_.conj()).real.mean(dim=(0, 1))          # [H, W], mean over batch and channels
    r = _ring_index(f.shape[-2], f.shape[-1], f.device).flatten()
    nr = max_ring + 1
    keep = r < nr
    s = torch.zeros(nr, device=f.device).index_add_(0, r[keep], prod.flatten()[keep])
    c = torch.zeros(nr, device=f.device).index_add_(0, r[keep], torch.ones_like(prod.flatten()[keep]))
    out = (s / c.clamp_min(1)).cpu().double()
    counts = (c * f.shape[1]).cpu().double()
    return out, counts


def dct_matrix(n, device=None, dtype=torch.float64):
    k = torch.arange(n, dtype=dtype, device=device)[:, None]
    i = torch.arange(n, dtype=dtype, device=device)[None, :]
    D = torch.cos(math.pi * (2 * i + 1) * k / (2 * n)) * math.sqrt(2.0 / n)
    D[0] /= math.sqrt(2.0)
    return D


def dct2(x):
    h, w = x.shape[-2:]
    Dh, Dw = dct_matrix(h, x.device), dct_matrix(w, x.device)
    return Dh @ x.double() @ Dw.T


def idct2(X):
    h, w = X.shape[-2:]
    Dh, Dw = dct_matrix(h, X.device), dct_matrix(w, X.device)
    return Dh.T @ X @ Dw


def expand_state(x, t, E_full, new_hw):
    """SPEED spectral noise expansion (S1). x: [B, C, (T,) h, w] state at time t; E_full: DCT of the full-size noise
    draw [B, C, (T,) H, W]. Returns (state at the new size, t~)."""
    h, w = x.shape[-2:]
    h2, w2 = new_hw
    X = dct2(x)
    Xn = E_full[..., :h2, :w2].to(X) * float(t)
    Xn[..., :h, :w] = X
    xn = idct2(Xn)
    r = math.sqrt((h2 * w2) / float(h * w))
    kappa = r / (1.0 + (r - 1.0) * t)
    t2 = r * t / (1.0 + (r - 1.0) * t)
    return (xn * kappa).to(x.dtype), t2


def coarse_noise(E_full, hw):
    return idct2(E_full[..., :hw[0], :hw[1]].clone())


def _side_hw(full_hw, side, step):
    H, W = full_hw
    N = min(H, W)
    if side >= N:
        return H, W
    s = side / N
    h = max(step, int(round(H * s / step)) * step)
    w = max(step, int(round(W * s / step)) * step)
    return min(h, H), min(w, W)


# ---------------------------------------------------------------------------------------------- estimator

class Calibration:
    """m, s, eps per full-size ring; per side n: rings W_n, a, lam, R; per target ring: ell."""

    def __init__(self, d):
        self.d = d
        self.N = int(d["N"])
        self.m = torch.tensor(d["m"], dtype=torch.float64)
        self.s = torch.tensor(d["s"], dtype=torch.float64)
        self.Pbar = torch.tensor(d["Pbar"], dtype=torch.float64)
        self.sides = {int(k): v for k, v in d["sides"].items()}
        self.ell = {int(k): float(v) for k, v in d["ell"].items()}

    def tested_sides(self):
        return sorted(self.sides)

    def ell_for(self, wt):
        if wt in self.ell:
            return self.ell[wt]
        ks = sorted(self.ell)
        if not ks:
            return 1.0
        return self.ell[min(ks, key=lambda k: abs(k - wt))]


def estimate_calibrated(cal, n, C, xx, counts, t, wt):
    """Algorithm 1. Returns (mu, eta) of log P at ring wt, or None."""
    sd = cal.sides.get(int(n))
    if sd is None:
        return None
    rings = [w for w in sd["rings"] if w < len(C) and C[w] > 0]
    if len(rings) < 3 or wt >= len(cal.m):
        return None
    idx = {w: i for i, w in enumerate(sd["rings"])}
    a = torch.tensor([sd["a"][idx[w]] for w in rings], dtype=torch.float64)
    lam = torch.tensor([sd["lam"][idx[w]] for w in rings], dtype=torch.float64)
    Rf = torch.tensor(sd["R"], dtype=torch.float64)
    ii = torch.tensor([idx[w] for w in rings])
    R = Rf[ii][:, ii]
    m = cal.m[rings]
    s = cal.s[rings]
    Cw = torch.tensor([float(C[w]) for w in rings], dtype=torch.float64)
    y = torch.log(Cw) - m - a
    Cbar = torch.exp(m + a)
    q = q_of(t)
    xxw = torch.tensor([max(float(xx[w]), 0.0) for w in rings], dtype=torch.float64)
    Nw = torch.tensor([float(counts[w]) for w in rings], dtype=torch.float64)
    nu = torch.sqrt(xxw / (Nw * q * Cbar ** 2).clamp_min(1e-30))
    ell = cal.ell_for(wt)
    lw = torch.log(torch.tensor(rings, dtype=torch.float64))
    lt = math.log(wt)
    st_ = float(cal.s[wt])
    K = s[:, None] * s[None, :] * torch.exp(-(lw[:, None] - lw[None, :]).abs() / ell)
    kt = s * st_ * torch.exp(-(lw - lt).abs() / ell)
    ktt = st_ * st_
    b = lam * kt / ktt
    S = lam[:, None] * (K - kt[:, None] * kt[None, :] / ktt) * lam[None, :] + R + torch.diag(nu ** 2)
    S = S + 1e-9 * torch.eye(len(rings), dtype=torch.float64)
    Sib = torch.linalg.solve(S, b)
    I = float(b @ Sib)
    if not I > 0:
        return None
    mu = float(cal.m[wt]) + float(Sib @ y) / I
    return mu, I ** -0.5


def estimate_fallback(C, xx, counts, t, wt, rings):
    """Per-sample weighted log-log line through the readings (no calibration). Returns (mu, eta)."""
    pts = [w for w in rings if w < len(C) and C[w] > 0]
    if len(pts) < 3:
        return None
    q = q_of(t)
    lw = torch.log(torch.tensor(pts, dtype=torch.float64))
    yy = torch.log(torch.tensor([float(C[w]) for w in pts], dtype=torch.float64))
    Cw = torch.exp(yy)
    xxw = torch.tensor([max(float(xx[w]), 1e-30) for w in pts], dtype=torch.float64)
    Nw = torch.tensor([float(counts[w]) for w in pts], dtype=torch.float64)
    nu2 = (xxw / (Nw * q * Cw ** 2)).clamp_min(1e-6)
    Wt = 1.0 / nu2
    X = torch.stack([torch.ones_like(lw), lw], 1)
    A = X.T @ (Wt[:, None] * X)
    beta = torch.linalg.solve(A, X.T @ (Wt * yy))
    res = yy - X @ beta
    dof = max(len(pts) - 2, 1)
    s2 = float((Wt * res ** 2).sum()) / dof
    cov = torch.linalg.inv(A) * max(s2, 1.0)
    xt = torch.tensor([1.0, math.log(wt)], dtype=torch.float64)
    mu = float(xt @ beta)
    var = float(xt @ cov @ xt)
    return mu, math.sqrt(max(var, 1e-12))


def fallback_rings(n):
    hi = max(3, int(n * 0.25))      # the lower half of the latent's band below Nyquist n/2
    return list(range(2, hi + 1))


# ---------------------------------------------------------------------------------------------- sampler driver

class _Grow(Exception):
    def __init__(self, x, sigma):
        super().__init__("grow")
        self.x = x
        self.sigma = sigma


class TraceState:
    def __init__(self, full_hw, start_side, step, delta, cal, sides, force_full_sigma=0.1):
        self.force = float(force_full_sigma)
        self.full_hw = full_hw
        self.N = min(full_hw)
        self.step = int(step)
        self.delta = float(delta)
        self.cal = cal
        self.sides = sides
        self.pending = None       # (next sigma, new side)
        self.side = int(start_side)
        self.events = []
        self.tokens = 0.0

    def decide(self, x, x0, t, t_next):
        """At a model call at time t (state x, estimate x0): should the latent grow after the step to t_next?"""
        if self.side >= self.N or t_next <= 0 or t >= 1.0:
            return None
        if t_next <= self.force:
            return self.N               # safety guard (not in the paper): the last steps always run at full size
        n = self.side
        F = noise_floor(t_next, self.delta)
        max_ring = self.N // 2 + 1
        C, counts = ring_products(x, x0, max_ring)
        C = C / max(1.0 - t, 1e-6)
        xx, _ = ring_products(x0, x0, max_ring)

        def est(side):
            wt = side // 2
            if self.cal is not None:
                r = estimate_calibrated(self.cal, n, C, xx, counts, t, wt)
            else:
                r = estimate_fallback(C, xx, counts, t, wt, fallback_rings(n))
            if r is None:
                return None
            mu, eta = r
            return math.exp(mu - eta * eta)

        p = est(n)
        if p is None or p < F:
            return None
        new = self.N
        for m in self.sides:
            if m <= n:
                continue
            pm = est(m)
            if pm is not None and pm < F:
                new = m
                break
        return new


def spectral_trace(guider, sampler, sigmas, noise_full, latent_full, seed, start_scale=0.25, delta=0.01, step=2,
                   calibration=None, callback=None, disable_pbar=False, force_full_sigma=0.1):
    from .guidance_utils import split
    if getattr(latent_full, "is_nested", False) or noise_full.ndim not in (4, 5):
        raise ValueError(f"{LOG} needs a plain image (4D) or video (5D) latent; AV latents are not supported.")
    H, W = noise_full.shape[-2:]
    N = min(H, W)
    cal = calibration
    if cal is not None and int(cal.N) != N:
        print(f"{LOG} calibration is for side {cal.N}, this latent has side {N}; using the fallback estimator.")
        cal = None
    if cal is not None:
        sides = [s for s in cal.tested_sides() if s <= N]
        start = max(min(sides), int(round(N * start_scale / step)) * step) if sides else int(N * start_scale)
        if start not in sides and sides:
            start = min(sides, key=lambda s: abs(s - start))
    else:
        start = max(step * 2, int(round(N * start_scale / step)) * step)
        sides = list(range(start, N + 1, step))
        if sides[-1] != N:
            sides.append(N)
    st = TraceState((H, W), start, step, delta, cal, sides, force_full_sigma)
    E = dct2(noise_full.double())
    hw = _side_hw((H, W), start, step)
    sig = sigmas.detach().flatten().float().cpu()
    n_steps = len(sig) - 1
    cur_noise = coarse_noise(E, hw).to(noise_full.dtype)
    cur_latent = torch.zeros_like(cur_noise)
    cur_sig = sig.clone()
    offset = 0
    out = None
    from .sampler_wrappers import WrappedSampler, GuiderProxy

    class _Tracer(WrappedSampler):
        def sample(self, model_wrap, sigmas_, extra_args, callback_, noise, latent_image=None, denoise_mask=None,
                   disable_pbar=False):
            shapes = getattr(model_wrap.inner_model, "latent_shapes", None)
            grid = sigmas_.detach().flatten().float().cpu()

            def call(g, x, sigma, model_options, seed_):
                s = float(sigma.flatten()[0]) if torch.is_tensor(sigma) else float(sigma)
                if st.pending is not None:
                    ns, _ = st.pending
                    if abs(s - ns) <= max(1e-5, 1e-4 * s):
                        raise _Grow(x.detach().clone(), s)      # before the model call: no wasted evaluation
                x0 = g(x, sigma, model_options=model_options, seed=seed_)
                if st.pending is not None:
                    return x0
                k = int(torch.argmin((grid[:-1] - s).abs()))
                if abs(float(grid[k]) - s) > max(1e-5, 1e-4 * s):
                    return x0
                st.tokens += x.shape[-1] * x.shape[-2]
                new = st.decide(split(x, shapes)[0], split(x0, shapes)[0], s, float(grid[k + 1]))
                if new is not None and new > st.side:
                    st.pending = (float(grid[k + 1]), new)
                return x0
            return self.inner.sample(GuiderProxy(model_wrap, call), sigmas_, extra_args, callback_, noise,
                                     latent_image, denoise_mask, disable_pbar)

    while True:
        try:
            out = guider.sample(cur_noise, cur_latent, _Tracer(sampler), cur_sig, callback=callback,
                                disable_pbar=disable_pbar, seed=seed)
            break
        except _Grow as g:
            ns, new = st.pending
            st.pending = None
            x = g.x
            old_hw = tuple(x.shape[-2:])
            new_hw = _side_hw((H, W), new, step)
            xg, t2 = expand_state(x, ns, E, new_hw)
            k = int(torch.argmin((cur_sig - ns).abs()))
            st.events.append({"sigma": round(ns, 4), "t_tilde": round(t2, 4), "from": list(old_hw), "to": list(new_hw)})
            print(f"{LOG} grow {old_hw[1]}x{old_hw[0]} -> {new_hw[1]}x{new_hw[0]} at sigma {ns:.4f} (resume at {t2:.4f})")
            st.side = N if new_hw == (H, W) else min(new_hw)
            cur_sig = torch.cat([torch.tensor([t2]), cur_sig[k + 1:]])
            cur_noise = (xg.float() / max(t2, 1e-6)).to(noise_full.dtype)
            cur_latent = torch.zeros_like(cur_noise)
    full_tokens = float(H * W) * n_steps
    frac = st.tokens / full_tokens if full_tokens else 1.0
    msg = (f"{LOG} {len(st.events)} growth(s) {[(e['to'][1], e['to'][0]) for e in st.events]}; "
           f"token-steps {100 * frac:.1f}% of full size ({'calibrated' if cal is not None else 'fallback estimator'})")
    if st.side < N:
        msg += f"; WARNING: ended at side {st.side} < {N}, the output was expanded once more at the end"
    print(msg)
    return out, msg, st


def finish_full(out_latent, H, W):
    """If the run never reached full size, resize the final clean latent (rare: very smooth prompts)."""
    x = out_latent
    if x.shape[-2:] == (H, W):
        return x
    X = dct2(x.double())
    Z = torch.zeros(X.shape[:-2] + (H, W), dtype=X.dtype)
    Z[..., :x.shape[-2], :x.shape[-1]] = X
    r = math.sqrt(H * W / float(x.shape[-2] * x.shape[-1]))
    return (idct2(Z) * r).to(x.dtype)


# ---------------------------------------------------------------------------------------------- calibration

def _area_down(img, hw_px):
    import torch.nn.functional as F
    x = img.movedim(-1, 1) if img.ndim == 4 else img
    return F.interpolate(x, size=hw_px, mode="area").movedim(1, -1)


def calibrate(vae, latents, delta=0.01, start_scale=0.25, side_step=8, name="", shrink=0.5, batch=4):
    """latents: [J, C, H, W] full-size generations of the model (in the VAE's latent space, i.e. LATENT samples)."""
    J = latents.shape[0]
    H, W = latents.shape[-2:]
    N = min(H, W)
    max_ring = N // 2
    if hasattr(vae, "spacial_compression_encode"):
        comp = int(vae.spacial_compression_encode())
    else:
        dr = getattr(vae, "downscale_ratio", 8)
        comp = int(dr) if isinstance(dr, (int, float)) else 8
    logs_full, logs_err = [], []
    imgs = []
    for j in range(0, J, batch):
        z = latents[j:j + batch]
        img = vae.decode(z)
        if img.ndim == 5:
            img = img.reshape(-1, *img.shape[-3:])
        imgs.append(img.cpu())
        u = vae.encode(img[..., :3])
        img2 = vae.decode(u)
        if img2.ndim == 5:
            img2 = img2.reshape(-1, *img2.shape[-3:])
        u2 = vae.encode(img2[..., :3])
        for b in range(u.shape[0]):
            P, cnt = ring_products(u[b:b + 1], u[b:b + 1], max_ring)
            E_, _ = ring_products(u2[b:b + 1] - u[b:b + 1], u2[b:b + 1] - u[b:b + 1], max_ring)
            logs_full.append(P)
            logs_err.append(E_)
    P = torch.stack(logs_full)                       # [J, R]
    Perr = torch.stack(logs_err)
    logP = torch.log(P.clamp_min(1e-30))
    m = logP.mean(0)
    s = logP.std(0).clamp_min(1e-3)
    Pbar = P.mean(0)
    eps = Perr.sum(0) / P.sum(0).clamp_min(1e-30)
    d = logP - m                                     # deviations [J, R]
    start = max(4, int(round(N * start_scale / 2)) * 2)
    sides = sorted(set(list(range(start, N, max(2, int(side_step)))) + [N]))
    out_sides = {}
    px_h, px_w = imgs[0].shape[1], imgs[0].shape[2]
    for n in sides:
        if n >= N:
            continue
        hw = _side_hw((H, W), n, 2)
        wc = n // 2
        tc = t_delta(float(Pbar[min(wc, max_ring)]), delta)
        qc = q_of(tc)
        wW = 2
        for w in range(2, min(wc, max_ring) + 1):
            if qc * float(Pbar[w]) >= float(eps[w]):
                wW = w
        rings = list(range(2, max(wW, 4) + 1))
        lc = []
        for img in imgs:
            small = _area_down(img, (hw[0] * comp, hw[1] * comp))
            us = vae.encode(small[..., :3])
            for b in range(us.shape[0]):
                Pc, _ = ring_products(us[b:b + 1], us[b:b + 1], max_ring)
                lc.append(torch.log(Pc.clamp_min(1e-30)))
        lc = torch.stack(lc)[:, rings] - m[rings]    # [J, |W|]
        dd = d[:, rings]
        a, lam, res = [], [], []
        for i in range(len(rings)):
            X = torch.stack([torch.ones(J, dtype=torch.float64), dd[:, i]], 1)
            coef = torch.linalg.lstsq(X, lc[:, i:i + 1]).solution.flatten()
            a.append(float(coef[0]))
            lam.append(float(coef[1]))
            res.append(lc[:, i] - X @ coef)
        res = torch.stack(res, 1)
        R = (res.T @ res) / max(J - 2, 1)
        R = (1 - shrink) * R + shrink * torch.diag(torch.diag(R))
        out_sides[str(n)] = {"rings": rings, "a": a, "lam": lam, "R": R.tolist(), "hw": list(hw)}
    ell = {}
    corr = torch.corrcoef(d[:, 2:max_ring + 1].T) if J > 2 else None
    for n in sides:
        wt = n // 2
        if corr is None or wt < 3:
            ell[str(wt)] = 1.0
            continue
        ci = wt - 2
        lw = torch.log(torch.arange(2, max_ring + 1, dtype=torch.float64))
        dist = (lw - lw[ci]).abs()
        c = corr[ci].clamp(1e-3, 1.0)
        mask = (dist > 0) & (corr[ci] > 0.05)
        if mask.sum() < 2:
            ell[str(wt)] = 1.0
            continue
        # least squares fit of c = exp(-dist / l) in log space: -log c = dist / l
        x_, y_ = dist[mask], -torch.log(c[mask])
        inv_l = float((x_ * y_).sum() / (x_ * x_).sum().clamp_min(1e-12))
        ell[str(wt)] = float(min(max(1.0 / max(inv_l, 1e-6), 0.05), 20.0))
    data = {"version": 1, "N": N, "full_hw": [H, W], "samples": J, "delta": delta, "m": m.tolist(),
            "s": s.tolist(), "Pbar": Pbar.tolist(), "eps": eps.tolist(), "sides": out_sides, "ell": ell}
    path = None
    if name:
        path = save_calibration(data, name)
    return Calibration(data), data, path


def _cal_dir():
    try:
        import folder_paths
        base = folder_paths.get_output_directory()
    except Exception:
        base = os.path.join(os.getcwd(), "output")
    return os.path.join(base, "zld_spectral")


def _safe(name):
    from .runlog import safe_tag
    return safe_tag(name)


def save_calibration(data, name):
    d = _cal_dir()
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, _safe(name) + ".json")
    with open(p, "w") as f:
        json.dump(data, f)
    return p


def load_calibration(name):
    p = os.path.join(_cal_dir(), _safe(name) + ".json")
    if not os.path.isfile(p):
        raise FileNotFoundError(f"{LOG} no calibration named {name!r} in {_cal_dir()}")
    with open(p) as f:
        return Calibration(json.load(f))
