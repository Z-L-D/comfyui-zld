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


def _secant_fit(xs, ds, ts, x_k, d_k, t_k, max_rank, ridge, time_term=False, fit_mode=None, precision="fp64_svd"):
    """xs, ds: lists of flat float32 tensors (history, excluding the current point); ts: their tau = ln sigma.
    fit_mode: "state" (D = D_k + G a), "state_time" (+ c dtau), "time_only" (D = D_k + c dtau); None = from
    time_term. precision: "fp64_svd" (original: thin SVD of the full dX in float64) or "fp32_gram" (float32 for
    every latent-sized product, float64 only for the p x p Gram matrix and the r x r solves).
    Returns (U, G, c, info) or None; U / G are None in time_only, c is None without a time column."""
    if not xs:
        return None
    if fit_mode is None:
        fit_mode = "state_time" if time_term else "state"
    big = torch.float64 if precision == "fp64_svd" else torch.float32
    dX = torch.stack([x - x_k for x in xs], 1)  # [N, p]
    dD = torch.stack([d - d_k for d in ds], 1)
    dT = torch.tensor([t - t_k for t in ts], dtype=torch.float64, device=dX.device)
    norms = dX.norm(dim=0)
    keep = norms > 1e-6 * max(1.0, float(x_k.norm()))
    if fit_mode == "time_only":
        keep = dT.abs() > 1e-9
    if int(keep.sum()) == 0:
        return None
    dX, dD, dT = dX[:, keep], dD[:, keep], dT[keep]
    info = {"p": int(dX.shape[1]), "max_dtau": float(dT.abs().max()) if dT.numel() else 0.0}
    if fit_mode == "time_only":
        # D(tau) ~ D_k + c (tau - tau_k): per-element least squares along the time column only
        den = float((dT * dT).sum())
        lam = ridge * den / max(1, dT.numel()) + 1e-12
        c = (dD.to(big) @ dT.to(big)) / (den + lam)
        info["cond"] = 1.0
        return None, None, c, info
    if precision == "fp64_svd":
        # orthonormal basis of the dx's (thin SVD keeps the best-conditioned directions)
        U, S, _ = torch.linalg.svd(dX.double(), full_matrices=False)
        r = int(min(max_rank, int((S > S[0] * 1e-4).sum())))
        if r == 0:
            return None
        U = U[:, :r]
        A = U.t() @ dX.double()                       # [r, p]
    else:
        Gm = (dX.t() @ dX).double()                   # p x p Gram matrix (float32 product)
        ev, V = torch.linalg.eigh(Gm)
        ev, V = ev.flip(0), V.flip(1)
        # float32 Gram entries are good to ~1e-7 of the largest: keep eigenvalues above 1e-6 of it
        r = int(min(max_rank, int((ev > ev[0].clamp_min(1e-30) * 1e-6).sum())))
        if r == 0 or float(ev[0]) <= 0:
            return None
        sq = ev[:r].clamp_min(1e-30).sqrt()
        U = dX @ (V[:, :r] / sq.view(1, -1)).to(dX.dtype)   # [N, r] float32, orthonormal up to float32 rounding
        A = sq.view(-1, 1) * V[:, :r].t()             # = U^T dX exactly, [r, p] float64
    if fit_mode == "state_time" and dT.abs().max() > 1e-9:
        # D(x, tau) ~ D_k + G a + c (tau - tau_k): regress on [a; dtau] with rows scaled to unit RMS so the ridge
        # treats the time column like the state columns (along one trajectory they are nearly collinear)
        Aa = torch.cat([A, dT.view(1, -1)], 0)
        rs = Aa.pow(2).mean(1).sqrt().clamp_min(1e-12)
        An = Aa / rs.view(-1, 1)
        AAt = An @ An.t()
        lam = ridge * float(torch.trace(AAt)) / (r + 1) + 1e-12
        Mreg = AAt + lam * torch.eye(r + 1, dtype=AAt.dtype, device=AAt.device)
        info["cond"] = float(torch.linalg.cond(Mreg))
        if precision == "fp64_svd":
            Gn = dD.double() @ An.t() @ torch.linalg.inv(Mreg)
        else:
            Wt = torch.linalg.solve(Mreg, An).t()     # [p, r+1] = An^T Mreg^-1 (Mreg symmetric)
            Gn = dD @ Wt.to(dD.dtype)
        Ga = Gn / rs.view(1, -1).to(Gn.dtype)
        return U, Ga[:, :r], Ga[:, r], info
    AAt = A @ A.t()
    lam = ridge * float(torch.trace(AAt)) / r + 1e-12
    Mreg = AAt + lam * torch.eye(r, dtype=AAt.dtype, device=AAt.device)
    info["cond"] = float(torch.linalg.cond(Mreg))
    if precision == "fp64_svd":
        G = dD.double() @ A.t() @ torch.linalg.inv(Mreg)
    else:
        G = dD @ torch.linalg.solve(Mreg, A).t().to(dD.dtype)
    return U, G, None, info                           # [N, r], [N, r]


def _secant_jump(x_k, d_k, U, G, s_k, s_t, c=None):
    """Exact solution of the affine model from sigma s_k to s_t (both > 0). Returns x(s_t) (flat).
    With c, the denoiser also drifts linearly in tau: D = D_k + G a + c (tau - tau_k). U = None: time only.
    Latent-sized products run in U's dtype (float64 for the original fit, float32 for fp32_gram); the small
    (2r+2) x (2r+2) system is always float64."""
    dtau = math.log(s_t / s_k)
    p_ = math.exp(dtau) - 1.0 - dtau                  # dp/ds = p + s
    if U is None:
        big = c.dtype if c is not None else torch.float32
        xd = (x_k - d_k).to(big)
        e = xd * (math.exp(dtau) - 1.0)
        if c is not None:
            e = e - c.to(big) * p_
        if not bool(torch.isfinite(e).all()):
            return None
        return (x_k.to(big) + e).to(x_k.dtype)
    big = U.dtype
    r = U.shape[1]
    xd = (x_k - d_k).to(big)
    g = (U.t() @ xd).double()                         # [r]
    M = (U.t() @ G.to(big)).double()                  # [r, r]
    I = torch.eye(r, dtype=torch.float64, device=U.device)
    n = 2 * r + 2                                     # state [a, q, s, 1]
    Z = torch.zeros(n, n, dtype=torch.float64, device=U.device)
    Z[:r, :r] = I - M
    Z[:r, n - 1] = g
    Z[r:2 * r, :r] = I
    Z[r:2 * r, r:2 * r] = I
    Z[2 * r, n - 1] = 1.0                             # ds/dtau = 1
    if c is not None:
        Z[:r, 2 * r] = -(U.t() @ c.to(big)).double()
    E = torch.linalg.matrix_exp(Z * dtau)
    z0 = torch.zeros(n, dtype=torch.float64, device=U.device)
    z0[n - 1] = 1.0
    z = E @ z0
    a, q = z[:r].to(big), z[r:2 * r].to(big)
    h = xd - U @ g.to(big)                            # P_perp (x_k - D_k)
    Gq = G.to(big) @ q
    Kq = -(Gq - U @ (U.t() @ Gq))                     # -P_perp G q
    e = U @ a + h * (math.exp(dtau) - 1.0) + Kq
    if c is not None:
        cb = c.to(big)
        e = e - (cb - U @ (U.t() @ cb)) * p_
    if not bool(torch.isfinite(e).all()):
        return None
    return (x_k.to(big) + e).to(x_k.dtype)


def _secant_predict(d_k, U, G, x_k, x, c=None, dtau=0.0):
    big = U.dtype if U is not None else (c.dtype if c is not None else torch.float32)
    pred = d_k.to(big)
    if U is not None:
        pred = pred + G.to(big) @ (U.t() @ (x - x_k).to(big))
    if c is not None:
        pred = pred + c.to(big) * dtau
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
                           history=5, max_rank=4, ridge=1e-3, time_term=False, fit_mode="auto",
                           precision="fp64_svd", rejected_in_fit=True):
    """Callbacks fire only for real model evaluations (the steps a jump skips get none; the progress bar still
    advances). The final log counts observations by kind: exact (real calls on the trajectory), rejected (real
    calls at a landing that was rolled back) and skipped (schedule steps covered by an accepted jump)."""
    fm = None if fit_mode in (None, "auto") else fit_mode
    extra_args = {} if extra_args is None else extra_args
    s_in = x.new_ones([x.shape[0]])
    n = len(sigmas) - 1
    B = x.shape[0]
    shape = x.shape
    hist = []        # (x [B, N] float32, D [B, N] float32, tau = ln sigma)
    jlog = []        # (sigma at jump start, accepted)
    span = 2
    calls = accepted = rejected = skipped = 0
    cond_max, extrap_max = 1.0, 0.0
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
                                  xf[b], df[b], math.log(s), max_rank, ridge, time_term, fm, precision)
                if fit is None:
                    lands = None
                    break
                xl = _secant_jump(xf[b], df[b], fit[0], fit[1], s, s_t, fit[2])
                if xl is None:
                    lands = None
                    break
                cond_max = max(cond_max, fit[3].get("cond", 1.0))
                if fit[3].get("max_dtau", 0) > 0:
                    extrap_max = max(extrap_max, abs(math.log(s_t / s)) / fit[3]["max_dtau"])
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
                    # no callbacks for the skipped steps: nothing was evaluated there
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
                    if rejected_in_fit:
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
    mode_s = fm or ("state_time" if time_term else "state")
    print(f"[ZLD][SecantTeleport] {calls} model calls for {n} steps: {accepted} jumps accepted "
          f"({skipped} steps skipped), {rejected} rejected [fit {mode_s}, {precision}]" + _accept_report(jlog))
    print(f"[ZLD][SecantTeleport] observations: {calls - rejected} exact, {rejected} rejected landings"
          f"{' (used in the fit)' if rejected_in_fit else ''}, {skipped} skipped steps (no callback); "
          f"max regression condition number {cond_max:.3g}, max extrapolation {extrap_max:.2f}x the fitted "
          f"sigma range (log scale)")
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
# of Alg. 2's t = 0 rescaling).
#
# Schedule: the sampler integrates from sigmas[0] to sigmas[-1] of the incoming SIGMAS and picks its own steps in
# between (the intermediate values are ignored). A partial schedule (e.g. SplitSigmas high_sigmas) therefore stops
# exactly at its last sigma, so the output chains with the next sampler; only a schedule that ends at 0 takes the
# final x = x0 step. mode "paper_reference" fixes the paper's choices (full L2 norm, explicit Euler, clip to the
# remaining interval) and ignores `norm`; mode "zld" honours `norm`. If max_steps runs out before the end, the last
# allowed step jumps to the end and the log says so (budget_exhausted).


def _model_sampling_of(model):
    """The comfy model_sampling object behind a KSAMPLER's model argument, or None."""
    m = model
    for _ in range(4):
        ms = getattr(m, "model_sampling", None)
        if ms is not None:
            return ms
        m = getattr(m, "inner_model", None)
        if m is None:
            return None
    return None


@torch.no_grad()
def sample_cat_flow(model, x, sigmas, extra_args=None, callback=None, disable=None,
                    variant="OV", lam=1.75, beta=0.3, dt_min=0.01, warmup=2, max_steps=60, norm="paper",
                    mode="zld"):
    extra_args = {} if extra_args is None else extra_args
    s_in = x.new_ones([x.shape[0]])
    s0, s_end = float(sigmas[0]), float(sigmas[-1])
    ms = _model_sampling_of(model)
    flow_ok = True
    why = ""
    if ms is not None:
        import comfy.model_sampling as cms
        if not isinstance(ms, cms.CONST):
            flow_ok, why = False, f"model sampling is {type(ms).__name__}, not rectified flow (CONST)"
    if s0 > 1.0 + 1e-4:
        flow_ok, why = False, f"sigma_max {s0:.3f} > 1, not a flow schedule"
    if s_end >= s0:
        flow_ok, why = False, "the schedule does not decrease"
    if not flow_ok:
        print(f"[ZLD][CATFlow] {why}; running plain Euler on the given sigmas instead")
        for i in trange(len(sigmas) - 1, disable=disable):
            d = model(x, sigmas[i] * s_in, **extra_args)
            if callback is not None:
                callback({"x": x, "i": i, "sigma": sigmas[i], "sigma_hat": sigmas[i], "denoised": d})
            x = d if float(sigmas[i + 1]) == 0 else x + (sigmas[i + 1] - sigmas[i]) * (x - d) / sigmas[i]
        return x
    if mode == "paper_reference":
        norm = "paper"
    nd = float(x[0].numel())
    nrm = (lambda v: float(v.float().norm()) / math.sqrt(nd)) if norm == "rms" else (lambda v: float(v.float().norm()))
    t = 1.0 - s0
    t_end = 1.0 - s_end
    u_prev = None
    dt_prev = None
    m1 = m2 = None
    steps = []
    exhausted = False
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
        dt = min(max(dt, dt_min), t_end - t)
        if k == max_steps - 1 and t_end - (t + dt) > 1e-6:
            exhausted = True
            dt = t_end - t
        steps.append(dt)
        pbar.update(1)
        if t_end - (t + dt) <= 1e-6:
            if s_end <= 0.0:
                x = d                               # lands on sigma = 0: x = x0 estimate (same as Euler)
            else:
                x = x + (t_end - t) * u             # stop exactly at the schedule's last sigma
            t = t_end
            break
        x = x + dt * u
        u_prev, dt_prev = u, dt
        t += dt
    pbar.close()
    print(f"[ZLD][CATFlow] CAT-{variant} ({mode}, norm {norm}): {len(steps)} model calls; sigma {s0:.3f}->{s_end:.3f} "
          f"in steps of {min(steps):.3f}..{max(steps):.3f}"
          + (f"; budget_exhausted: max_steps {max_steps} ran out, the last step was forced to the end "
             f"({steps[-1]:.3f})" if exhausted else ""))
    return x
