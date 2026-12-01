# flow_solvers.py
#
# Look-Ahead / Look-Back flows (arXiv 2602.09449): smooth the latent trajectory
# of a rectified-flow sampler without extra model calls.
#
#   Look-Back (Alg. 2): evaluate the velocity at a point pulled toward an EMA
#   of past latents, and apply it to the current latent:
#       zbar_k = g(s_k) zbar_{k-1} + (1 - g(s_k)) z_k
#       z_peek = (1 - lambda) z_k + lambda zbar_{k-1}
#       z_{k+1} = z_k + (s_{k+1} - s_k) v(z_peek, s_k)
#       g(s) = g_max * sigmoid(beta (xi(s) - xi*)),  xi(s) = 2 log((1 - s) / s)
#   (g_max and beta are not given in the paper; 0.9 and 1.0 here.)
#
#   Look-Ahead (Alg. 1): shorten a step to gamma * step where the trajectory
#   bends. With a plain Euler step the paper's curvature measure is always zero,
#   so the curvature here is the change of velocity between steps:
#       kappa_k = |v_k - v_{k-1}| / |z_k - z_{k-1}|
#       z_{k+1} = z_k + gamma (z~ - z_k)   if kappa_k > tau, else z~

import math

import torch
from tqdm.auto import trange


def _sig(s):
    return 1.0 / (1.0 + math.exp(-s))


@torch.no_grad()
def sample_lookahead_lookback(model, x, sigmas, extra_args=None, callback=None, disable=None,
                              look_ahead=True, gamma=0.9, tau=10.0,
                              look_back=True, lam=0.1, g_max=0.9, beta=1.0, xi_star=0.0):
    extra_args = {} if extra_args is None else extra_args
    s_in = x.new_ones([x.shape[0]])
    zbar = x.clone()
    z_prev = v_prev = None
    shrunk = 0
    for i in trange(len(sigmas) - 1, disable=disable):
        s, s_next = float(sigmas[i]), float(sigmas[i + 1])
        if look_back and i > 0 and 0.0 < s < 1.0:
            z_peek = (1.0 - lam) * x + lam * zbar
        else:
            z_peek = x
        denoised = model(z_peek, sigmas[i] * s_in, **extra_args)
        if callback is not None:
            callback({"x": x, "i": i, "sigma": sigmas[i], "sigma_hat": sigmas[i], "denoised": denoised})
        if s_next == 0:
            x = denoised
            break
        v = (z_peek - denoised) / s
        x_new = x + (s_next - s) * v
        if look_ahead and z_prev is not None:
            kappa = float((v - v_prev).float().norm() / (x - z_prev).float().norm().clamp_min(1e-8))
            if kappa > tau:
                x_new = x + gamma * (x_new - x)
                shrunk += 1
        if look_back:
            xi = 2.0 * math.log(max(1e-6, 1.0 - s) / max(1e-6, s))
            g = g_max * _sig(beta * (xi - xi_star))
            zbar = g * zbar + (1.0 - g) * x
        z_prev, v_prev = x, v
        x = x_new
    if look_ahead:
        print(f"[ZLD][LookAheadBack] look-ahead shortened {shrunk} of {len(sigmas) - 1} steps")
    return x


# ----------------------------------------------------------------------------
# Secant Teleport
# ----------------------------------------------------------------------------
#
# Probability-flow ODE in comfy's convention (flow and EPS models alike):
#     dx/dsigma = (x - D(x, sigma)) / sigma,   D = the model's denoised output.
# With tau = ln sigma this is dx/dtau = x - D(x).
#
# We fit a low-rank affine model of the denoiser around the current point x_k from the last few real
# evaluations (multi-secant / Broyden style, as in Free Hunch 2410.11149 and the Gaussian-score view of
# Wang & Vastola 2311.10892 / 2412.09726, where D is exactly affine in x):
#     D(x) ~ D_k + G U^T (x - x_k),     U = orthonormal basis of the recent dx's (rank r),
#     G = dD A^T (A A^T + ridge I)^-1,  A = U^T dX.
# Writing e = x - x_k = U a + e_perp, the ODE becomes linear with constant coefficients in tau:
#     da/dtau = g + (I - M) a,             g = U^T (x_k - D_k), M = U^T G
#     e_perp(tau) = h (e^tau - 1) + K q,   h = P_perp (x_k - D_k), K = -P_perp G,  dq/dtau = q + a
# so the augmented state z = [a, q, 1] is integrated exactly with one (2r+1)x(2r+1) matrix exponential,
# for a jump over several schedule steps. Off the fitted subspace the jump is the exact DDIM/Euler move
# for a fixed x0 (Wang & Vastola's "off-manifold components decay as sigma_t / sigma_T").
#
# The landing point is evaluated for real (that call is needed for the next step anyway). If the real
# denoiser there disagrees with the model by more than `tolerance` (relative to |x - D|), the jump is
# rolled back, a plain Euler step is taken instead and the span is halved; otherwise the span grows.


def _secant_fit(xs, ds, ts, x_k, d_k, t_k, max_rank, ridge, time_term=False):
    """xs, ds: lists of flat float32 tensors (history, excluding the current point); ts: their tau = ln sigma.
    Returns (U, G, c) or None. c (the denoiser's drift per unit tau) is None without the time term."""
    if not xs:
        return None
    dX = torch.stack([x - x_k for x in xs], 1)  # [N, p]
    dD = torch.stack([d - d_k for d in ds], 1)
    dT = torch.tensor([t - t_k for t in ts], dtype=torch.float64, device=dX.device)
    norms = dX.norm(dim=0)
    keep = norms > 1e-6 * max(1.0, float(x_k.norm()))
    if int(keep.sum()) == 0:
        return None
    dX, dD, dT = dX[:, keep], dD[:, keep], dT[keep]
    # orthonormal basis of the dx's (thin SVD keeps the best-conditioned directions)
    U, S, _ = torch.linalg.svd(dX.double(), full_matrices=False)
    r = int(min(max_rank, int((S > S[0] * 1e-4).sum())))
    if r == 0:
        return None
    U = U[:, :r]
    A = U.t() @ dX.double()                       # [r, p]
    if time_term and dT.abs().max() > 1e-9:
        # D(x, tau) ~ D_k + G a + c (tau - tau_k): regress on [a; dtau] with rows scaled to unit RMS so the ridge
        # treats the time column like the state columns (along one trajectory they are nearly collinear)
        Aa = torch.cat([A, dT.view(1, -1)], 0)
        rs = Aa.pow(2).mean(1).sqrt().clamp_min(1e-12)
        An = Aa / rs.view(-1, 1)
        AAt = An @ An.t()
        lam = ridge * float(torch.trace(AAt)) / (r + 1) + 1e-12
        Gn = dD.double() @ An.t() @ torch.linalg.inv(AAt + lam * torch.eye(r + 1, dtype=AAt.dtype, device=AAt.device))
        Ga = Gn / rs.view(1, -1)
        return U, Ga[:, :r], Ga[:, r]
    AAt = A @ A.t()
    lam = ridge * float(torch.trace(AAt)) / r + 1e-12
    G = dD.double() @ A.t() @ torch.linalg.inv(AAt + lam * torch.eye(r, dtype=AAt.dtype, device=AAt.device))
    return U, G, None                             # [N, r], [N, r] (float64)


def _secant_jump(x_k, d_k, U, G, s_k, s_t, c=None):
    """Exact solution of the affine model from sigma s_k to s_t (both > 0). Returns x(s_t) (flat).
    With c, the denoiser also drifts linearly in tau: D = D_k + G a + c (tau - tau_k)."""
    dtau = math.log(s_t / s_k)
    r = U.shape[1]
    xd = (x_k - d_k).double()
    g = U.t() @ xd                                # [r]
    M = U.t() @ G                                 # [r, r]
    I = torch.eye(r, dtype=torch.float64, device=U.device)
    n = 2 * r + 2                                 # state [a, q, s, 1]
    Z = torch.zeros(n, n, dtype=torch.float64, device=U.device)
    Z[:r, :r] = I - M
    Z[:r, n - 1] = g
    Z[r:2 * r, :r] = I
    Z[r:2 * r, r:2 * r] = I
    Z[2 * r, n - 1] = 1.0                         # ds/dtau = 1
    if c is not None:
        Z[:r, 2 * r] = -(U.t() @ c)
    E = torch.linalg.matrix_exp(Z * dtau)
    z0 = torch.zeros(n, dtype=torch.float64, device=U.device)
    z0[n - 1] = 1.0
    z = E @ z0
    a, q = z[:r], z[r:2 * r]
    h = xd - U @ g                                # P_perp (x_k - D_k)
    Kq = -(G @ q - U @ (U.t() @ (G @ q)))         # -P_perp G q
    e = U @ a + h * (math.exp(dtau) - 1.0) + Kq
    if c is not None:
        p_ = math.exp(dtau) - 1.0 - dtau          # dp/ds = p + s
        e = e - (c - U @ (U.t() @ c)) * p_
    if not bool(torch.isfinite(e).all()):
        return None
    return (x_k.double() + e).to(x_k.dtype)


def _secant_predict(d_k, U, G, x_k, x, c=None, dtau=0.0):
    pred = d_k.double() + G @ (U.t() @ (x - x_k).double())
    if c is not None:
        pred = pred + c * dtau
    return pred.to(d_k.dtype)


def _accept_report(log):
    """log: list of (sigma at jump start, accepted). Accept counts per sigma band."""
    bands = (("sigma > 0.6", lambda s: s > 0.6), ("0.3-0.6", lambda s: 0.3 < s <= 0.6), ("< 0.3", lambda s: s <= 0.3))
    parts = []
    for name, f in bands:
        hits = [ok for s, ok in log if f(s)]
        if hits:
            parts.append(f"{name}: {sum(hits)}/{len(hits)}")
    return "; jumps accepted by sigma: " + ", ".join(parts) if parts else ""


@torch.no_grad()
def sample_secant_teleport(model, x, sigmas, extra_args=None, callback=None, disable=None,
                           max_span=4, tolerance=0.05, warmup=3, final_real=2, end_percent=0.85,
                           history=5, max_rank=4, ridge=1e-3, time_term=False):
    extra_args = {} if extra_args is None else extra_args
    s_in = x.new_ones([x.shape[0]])
    n = len(sigmas) - 1
    B = x.shape[0]
    shape = x.shape
    hist = []        # (x [B, N] float32, D [B, N] float32, tau = ln sigma)
    jlog = []        # (sigma at jump start, accepted)
    span = 2
    calls = accepted = rejected = skipped = 0
    last_tp = min(int(round(end_percent * n)), n - final_real)

    def eval_at(xx, i):
        nonlocal calls
        calls += 1
        return model(xx, sigmas[i] * s_in, **extra_args)

    i = 0
    d = eval_at(x, 0)
    pbar = trange(n, disable=disable)
    while i < n:
        s, s_next = float(sigmas[i]), float(sigmas[i + 1])
        if callback is not None:
            callback({"x": x, "i": i, "sigma": sigmas[i], "sigma_hat": sigmas[i], "denoised": d})
        xf, df = x.reshape(B, -1).float(), d.reshape(B, -1).float()
        if s_next == 0:
            x = d
            pbar.update(1)
            break

        m = min(span, max_span, last_tp - i)
        jumped = False
        if i >= warmup and m >= 2 and len(hist) >= 2 and s > 0 and float(sigmas[i + m]) > 0:
            tgt = i + m
            s_t = float(sigmas[tgt])
            lands, fits = [], []
            for b in range(B):
                fit = _secant_fit([h[0][b] for h in hist], [h[1][b] for h in hist], [h[2] for h in hist],
                                  xf[b], df[b], math.log(s), max_rank, ridge, time_term)
                if fit is None:
                    lands = None
                    break
                xl = _secant_jump(xf[b], df[b], fit[0], fit[1], s, s_t, fit[2])
                if xl is None:
                    lands = None
                    break
                lands.append(xl)
                fits.append(fit)
            if lands is not None:
                x_land = torch.stack(lands, 0).reshape(shape).to(x.dtype)
                d_land = eval_at(x_land, tgt)
                dlf = d_land.reshape(B, -1).float()
                errs = []
                for b in range(B):
                    pred = _secant_predict(df[b], fits[b][0], fits[b][1], xf[b], x_land.reshape(B, -1)[b].float(),
                                           fits[b][2], math.log(s_t / s))
                    den = (x_land.reshape(B, -1)[b].float() - dlf[b]).norm().clamp_min(1e-8)
                    errs.append(float((dlf[b] - pred).norm() / den))
                err = max(errs)
                jlog.append((s, err <= tolerance))
                if err <= tolerance:
                    # report the skipped steps for progress / previews
                    if callback is not None:
                        for j in range(i + 1, tgt):
                            callback({"x": x_land, "i": j, "sigma": sigmas[j], "sigma_hat": sigmas[j], "denoised": d_land})
                    hist.append((xf, df, math.log(s)))
                    hist = hist[-history:]
                    x, d = x_land, d_land
                    pbar.update(m)
                    i = tgt
                    accepted += 1
                    skipped += m - 1
                    span = min(max_span, span + 1)
                    jumped = True
                else:
                    rejected += 1
                    span = max(2, span // 2)
                    # the rejected landing is still a true sample of the denoiser: keep it for the fit
                    hist.append((x_land.reshape(B, -1).float(), dlf, math.log(s_t)))
                    hist = hist[-history:]
        if jumped:
            continue
        # plain Euler step
        hist.append((xf, df, math.log(s)))
        hist = hist[-history:]
        x = x + (s_next - s) * (x - d) / s
        i += 1
        pbar.update(1)
        if i < n:
            d = eval_at(x, i)
    pbar.close()
    print(f"[ZLD][SecantTeleport] {calls} model calls for {n} steps: {accepted} jumps accepted "
          f"({skipped} steps skipped), {rejected} rejected" + (" [time term on]" if time_term else "")
          + _accept_report(jlog))
    return x


# ----------------------------------------------------------------------------
# CAT-Flow: curvature-adaptive steps (arXiv 2609.01746), as a baseline for Secant Teleport
# ----------------------------------------------------------------------------
#
# Flow time t = 1 - sigma runs noise (0) -> data (1); velocity u = dx/dt = -(x - D) / sigma.
#   CAT-OT (Alg. 1):  a = (u_k - u_{k-1}) / dt_{k-1};  dt = lambda / |a|
#   CAT-OV (Alg. 2):  m2 <- b m2 + (1-b) ((1-t) u)^2;  m1 <- b m1 + (1-b) (1-t) u;  dt = lambda / sqrt(|m2 - m1^2|)
#   dt <- clip(dt, dt_min, 1 - t);  x <- x + dt u     (explicit Euler, one model call per step)
# The paper uses the full-latent L2 norm (no division by the dimension); norm="rms" divides by sqrt(dim) so one
# lambda works across resolutions. The first `warmup` steps use dt_min (the paper's warm-up; we use it instead
# of Alg. 2's t = 0 rescaling). Only sigmas[0] of the incoming schedule is used: the sampler picks its own steps.

@torch.no_grad()
def sample_cat_flow(model, x, sigmas, extra_args=None, callback=None, disable=None,
                    variant="OV", lam=1.75, beta=0.3, dt_min=0.01, warmup=2, max_steps=60, norm="paper"):
    extra_args = {} if extra_args is None else extra_args
    s_in = x.new_ones([x.shape[0]])
    s0 = float(sigmas[0])
    if s0 > 1.0 + 1e-4:
        print(f"[ZLD][CATFlow] sigma_max {s0:.3f} > 1: not a flow model schedule; running plain Euler on the given sigmas")
        for i in trange(len(sigmas) - 1, disable=disable):
            d = model(x, sigmas[i] * s_in, **extra_args)
            if callback is not None:
                callback({"x": x, "i": i, "sigma": sigmas[i], "sigma_hat": sigmas[i], "denoised": d})
            x = d if float(sigmas[i + 1]) == 0 else x + (sigmas[i + 1] - sigmas[i]) * (x - d) / sigmas[i]
        return x
    nd = float(x[0].numel())
    nrm = (lambda v: float(v.float().norm()) / math.sqrt(nd)) if norm == "rms" else (lambda v: float(v.float().norm()))
    t = 1.0 - s0
    u_prev = None
    dt_prev = None
    m1 = m2 = None
    steps = []
    pbar = trange(max_steps, disable=disable)
    for k in range(max_steps):
        sigma = 1.0 - t
        d = model(x, torch.full_like(s_in, sigma) if s_in.ndim else sigma * s_in, **extra_args)
        if callback is not None:
            callback({"x": x, "i": k, "sigma": torch.tensor(sigma), "sigma_hat": torch.tensor(sigma), "denoised": d})
        u = -(x - d) / sigma
        if variant == "OV":
            w = (1.0 - t) * u.float()
            m1 = (1 - beta) * w if m1 is None else beta * m1 + (1 - beta) * w
            m2 = (1 - beta) * w * w if m2 is None else beta * m2 + (1 - beta) * w * w
        if k < warmup or (variant == "OT" and u_prev is None):
            dt = dt_min
        elif variant == "OT":
            a = nrm((u - u_prev) / dt_prev)
            dt = lam / max(a, 1e-12)
        else:
            dt = lam / math.sqrt(max(nrm((m2 - m1 * m1).clamp_min(0)), 1e-24))
        if k == max_steps - 1:
            dt = 1.0 - t
        dt = min(max(dt, dt_min), 1.0 - t)
        steps.append(dt)
        pbar.update(1)
        if 1.0 - (t + dt) <= 1e-6:
            x = d                                   # last step lands on sigma = 0: x = x0 estimate
            break
        x = x + dt * u
        u_prev, dt_prev = u, dt
        t += dt
    pbar.close()
    print(f"[ZLD][CATFlow] CAT-{variant}: {len(steps)} model calls; sigma 1->0 in steps of "
          f"{min(steps):.3f}..{max(steps):.3f}")
    return x
