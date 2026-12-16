# sliderfield.py
#
# SliderField (arXiv 2612.22682): sample all frames of a slider together and compute only some of them per step.
#
# A slider is N outputs from the same seed at strengths s_0..s_{N-1}. Velocities vary smoothly along the strength
# axis and along the steps, so at each step SliderField
#   (1) places a budget of B_k frames (the two endpoints always) greedily where they most reduce the weighted
#       posterior variance of a Gaussian random field over the (strength, step) cells,
#   (2) evaluates the model on those frames and refits the field's covariance by REML over a window of W earlier
#       steps (Matern / exponential / squared-exponential strength kernel, exponential step kernel, nugget), using
#       only the Gram matrix of the computed velocities,
#   (3) fills every other frame by universal kriging (a per-step affine trend in the warped strength coordinate)
#       and lets the sampler advance every frame with its own latent.
# Strength coordinates are warped by the arc length between neighbouring denoised estimates (eq. 15-16), and
# placement weights gamma follow leave-one-out errors (eq. 22-23).
#
# Implemented from the paper's App. A (Alg. 1, eq. 6-24, Tab. 5 hyperparameters: W = 2, R = 6, phi0 = Matern-3/2,
# l_s 0.3, l_t 3, nugget 0.01, b = 2 frames, gamma clip [0.1, 10], alpha 1/2; REML grid: l_s 10 log values
# 0.02..2, l_t {0.7,1.5,3,6,12,30}, nugget {0.001,0.01,0.03,0.1,0.3}). No official code was found. 1-D sliders only
# (the paper's 2-D grids are not implemented).
#
# ComfyUI-specific choices (not in the paper): the slider axis is a prompt blend (ConditioningAverage-style lerp of
# two prompts) or the CFG scale; every frame starts from the same noise; the guider computes each selected frame
# with its own conditioning in one call each; extra sub-step calls of multi-call samplers reuse the step's
# placement and weights. The paper uses Euler; other samplers work but are not what it measured.

import math

import numpy as np
import torch

import comfy.samplers

LOG = "[ZLD][SliderField]"

LS_GRID = [0.02 * 100 ** (i / 9) for i in range(10)]
LT_GRID = [0.7, 1.5, 3.0, 6.0, 12.0, 30.0]
NU_GRID = [0.001, 0.01, 0.03, 0.1, 0.3]
FAMILIES = ("exp", "matern32", "sqexp")
PHI0 = ("matern32", 0.3, 3.0, 0.01)


def rho_s(h, fam, ell):
    h = np.abs(h) / ell
    if fam == "exp":
        return np.exp(-h)
    if fam == "matern32":
        a = math.sqrt(3.0) * h
        return (1.0 + a) * np.exp(-a)
    return np.exp(-0.5 * h * h)


def corr(u1, t1, u2, t2, phi):
    fam, ls, lt, _ = phi
    return rho_s(u1[:, None] - u2[None, :], fam, ls) * np.exp(-np.abs(t1[:, None] - t2[None, :]) / lt)


def trend(t, u, steps):
    """F: one intercept and one slope column per window step that has cells."""
    F = np.zeros((len(t), 2 * len(steps)))
    for q, s in enumerate(steps):
        m = t == s
        F[m, 2 * q] = 1.0
        F[m, 2 * q + 1] = u[m]
    return F


def krige(u_obs, t_obs, u_tgt, t_tgt, phi, steps):
    """Universal kriging weights W [n, m] and unit-sill variances V [m] for targets (u_tgt, t_tgt)."""
    nu = phi[3]
    n = len(u_obs)
    S = corr(u_obs, t_obs, u_obs, t_obs, phi) + nu * np.eye(n)
    F = trend(t_obs, u_obs, steps)
    K = corr(u_obs, t_obs, u_tgt, t_tgt, phi)
    Ft = trend(t_tgt, u_tgt, steps)
    p = F.shape[1]
    A = np.zeros((n + p, n + p))
    A[:n, :n], A[:n, n:], A[n:, :n] = S, F, F.T
    rhs = np.concatenate([K, Ft.T], 0)
    try:
        sol = np.linalg.solve(A, rhs)
    except np.linalg.LinAlgError:
        sol = np.linalg.lstsq(A, rhs, rcond=None)[0]
    w, lam = sol[:n], sol[n:]
    V = (1.0 + nu) - (w * K).sum(0) - (lam * Ft.T).sum(0)
    return w, np.maximum(V, 1e-12)


def reml(u, t, G, M, phi, steps):
    """-2 log restricted likelihood per replicate (eq. 20) and the sill estimate; None when n - p < 2."""
    n = len(u)
    F = trend(t, u, steps)
    keep = np.abs(F).sum(0) > 0
    F = F[:, keep]
    p = np.linalg.matrix_rank(F)
    if n - p < 2:
        return None, None
    S = corr(u, t, u, t, phi) + phi[3] * np.eye(n)
    try:
        L = np.linalg.cholesky(S)
    except np.linalg.LinAlgError:
        return None, None
    Si = np.linalg.inv(S)
    H = F.T @ Si @ F
    sh, ldH = np.linalg.slogdet(H)
    if sh <= 0:
        return None, None
    Pi = Si - Si @ F @ np.linalg.pinv(H) @ F.T @ Si
    tr = float(np.trace(Pi @ G))
    if not tr > 0:
        return None, None
    eta2 = tr / (M * (n - p))
    crit = (n - p) * math.log(eta2) + 2.0 * float(np.log(np.diag(L)).sum()) + ldH
    return crit, eta2


class SliderFieldState:
    def __init__(self, N, budget_frac, window=2, full_search_every=6, fixed_kernel=False):
        self.N = int(N)
        self.frac = float(budget_frac)
        self.W = int(window)
        self.R = int(full_search_every)
        self.fixed = bool(fixed_kernel)
        self.reset()

    def reset(self):
        self.k = -1
        self.sched = None
        self.cells = []          # (frame, step, v flat float32)
        self.prev_den = None     # [N, M] denoised estimates of the previous step
        self.gaps = None
        self.u = np.linspace(0.0, 1.0, self.N)
        self.gamma = np.ones(self.N)
        self.phi = PHI0
        self.eta2 = None
        self.calls = 0
        self.plan = None
        self.log = []

    # -- coordinates ---------------------------------------------------------------------
    def _u_from_gaps(self, g):
        tot = float(g.sum())
        if not tot > 0:
            return np.linspace(0.0, 1.0, self.N)
        return np.concatenate([[0.0], np.cumsum(g) / tot])

    def coords_before(self):
        if self.prev_den is None:
            return np.linspace(0.0, 1.0, self.N)
        d = self.prev_den
        self.gaps = (d[1:] - d[:-1]).double().norm(dim=1).cpu().numpy()
        return self._u_from_gaps(self.gaps)

    def coords_after(self, C, den_now):
        C = sorted(C)
        if self.prev_den is None or self.gaps is None:
            g = np.zeros(self.N - 1)
            for a, b in zip(C[:-1], C[1:]):
                dist = float((den_now[b] - den_now[a]).double().norm())
                g[a:b] = dist / (b - a)
        else:
            g = self.gaps.copy()
            for a, b in zip(C[:-1], C[1:]):
                old = float((self.prev_den[b] - self.prev_den[a]).double().norm())
                new = float((den_now[b] - den_now[a]).double().norm())
                if old > 0:
                    g[a:b] *= new / old
        self.gaps = g
        return self._u_from_gaps(g)

    # -- budget & placement ------------------------------------------------------------------
    def budget(self, k, T):
        B = int(round(self.frac * self.N * T))
        Bk = B // T + (1 if k < B % T else 0)
        return int(min(self.N, max(2, Bk)))

    def _window_cells(self, k):
        lo = max(0, k - self.W)
        return [c for c in self.cells if lo <= c[1] <= k]

    def place(self, k, T):
        Bk = self.budget(k, T)
        C = [0, self.N - 1]
        if Bk >= self.N:
            return list(range(self.N))
        old = [c for c in self._window_cells(k) if c[1] < k]
        u = self.u
        uo = np.array([u[c[0]] for c in old])
        to = np.array([float(c[1]) for c in old])
        steps_old = sorted(set(int(c[1]) for c in old))
        while len(C) < Bk:
            best, bestU = None, None
            for j in range(self.N):
                if j in C:
                    continue
                cand = C + [j]
                tgt = [i for i in range(self.N) if i not in cand]
                ua = np.concatenate([uo, u[cand]])
                ta = np.concatenate([to, np.full(len(cand), float(k))])
                _, V = krige(ua, ta, u[tgt], np.full(len(tgt), float(k)), self.phi, steps_old + [k])
                Uv = float((self.gamma[tgt] * V).sum())
                if bestU is None or Uv < bestU:
                    best, bestU = j, Uv
            C.append(best)
        return sorted(C)

    # -- fit -----------------------------------------------------------------------------------
    def fit(self, k):
        cells = self._window_cells(k)
        if len(cells) < 3:
            return
        u = np.array([self.u[c[0]] for c in cells])
        t = np.array([float(c[1]) for c in cells])
        V = torch.stack([c[2] for c in cells]).double()
        G = (V @ V.T).cpu().numpy()
        M = V.shape[1]
        steps = sorted(set(int(s) for s in t))
        if self.fixed:
            _, e = reml(u, t, G, M, self.phi, steps)
            if e is not None:
                self.eta2 = e
            return
        if k % self.R == 0:
            cands = [(f, a, b, c) for f in FAMILIES for a in LS_GRID for b in LT_GRID for c in NU_GRID]
        else:
            def nb(grid, v):
                i = int(np.argmin(np.abs(np.log(np.array(grid)) - math.log(v))))
                return sorted(set(grid[max(0, i - 1):i + 2]))
            fam, ls, lt, nu = self.phi
            cands = [(f, a, b, c) for f in FAMILIES for a in nb(LS_GRID, ls) for b in nb(LT_GRID, lt) for c in nb(NU_GRID, nu)]
        best = None
        for phi in cands:
            crit, e = reml(u, t, G, M, phi, steps)
            if crit is None:
                continue
            # ties (l_t does not matter with one step in the window) break toward the smallest l_t
            key = (round(crit, 9), phi[2])
            if best is None or key < best[0]:
                best = (key, phi, e)
        if best is not None:
            self.phi, self.eta2 = best[1], best[2]

    # -- fill & weights -------------------------------------------------------------------------
    def fill_weights(self, k, C):
        cells = self._window_cells(k)
        u = np.array([self.u[c[0]] for c in cells])
        t = np.array([float(c[1]) for c in cells])
        steps = sorted(set(int(s) for s in t))
        tgt = [j for j in range(self.N) if j not in C]
        if not tgt:
            return cells, tgt, None
        w, _ = krige(u, t, self.u[tgt], np.full(len(tgt), float(k)), self.phi, steps)
        return cells, tgt, w

    def update_gamma(self, k, C):
        inner = [i for i in C if i not in (0, self.N - 1)]
        if not inner or self.eta2 is None:
            return
        cells = self._window_cells(k)
        V = torch.stack([c[2] for c in cells]).double()
        G = (V @ V.T).cpu().numpy()
        M = V.shape[1]
        q = {}
        for i in inner:
            idx = [n for n, c in enumerate(cells) if c[0] == i and c[1] == k]
            if not idx:
                continue
            me = idx[0]
            rest = [n for n in range(len(cells)) if n != me]
            u = np.array([self.u[cells[n][0]] for n in rest])
            t = np.array([float(cells[n][1]) for n in rest])
            steps = sorted(set(int(s) for s in t))
            if k not in steps:
                continue
            w, Vm = krige(u, t, np.array([self.u[i]]), np.array([float(k)]), self.phi, steps)
            wt = np.zeros(len(cells))
            wt[rest] = w[:, 0]
            wt[me] = -1.0
            q[i] = float(wt @ G @ wt) / (M * self.eta2 * float(Vm[0]))
        if not q:
            return
        b = 2.0
        js = np.arange(self.N)
        ii = np.array(list(q.keys()), dtype=float)
        qq = np.array(list(q.values()))
        K = np.exp(-((js[:, None] - ii[None, :]) ** 2) / (2 * b * b))
        qbar = (K * qq[None, :]).sum(1) / K.sum(1)
        med = float(np.median(qbar))
        if not med > 0:
            return
        self.gamma = 0.5 * self.gamma + 0.5 * np.clip(qbar / med, 0.1, 10.0)


def blend_cond(cfrom, cto, s):
    """ConditioningAverage-style lerp: (1 - s) * from + s * to (to's first entry is the far end)."""
    out = []
    t_to = cto[0][0]
    p_to = cto[0][1].get("pooled_output", None)
    for t1, d in cfrom:
        t0 = t_to[:, :t1.shape[1]]
        if t0.shape[1] < t1.shape[1]:
            t0 = torch.cat([t0, torch.zeros((t0.shape[0], t1.shape[1] - t0.shape[1], t1.shape[2]), dtype=t0.dtype)], 1)
        nd = d.copy()
        p1 = d.get("pooled_output", None)
        if p1 is not None and p_to is not None:
            nd["pooled_output"] = p1 * (1 - s) + p_to * s
        out.append([t1 * (1 - s) + t0.to(t1.dtype) * s, nd])
    return out


class SliderFieldGuider(comfy.samplers.CFGGuider):
    """N slider frames in the batch dimension; each step computes only the placed frames and krige-fills the rest."""

    def __init__(self, model_patcher, positives, negative, cfgs, state):
        super().__init__(model_patcher)
        self.N = len(positives)
        conds = {"negative": negative}
        for j, p in enumerate(positives):
            conds[f"p{j}"] = p
        self.inner_set_conds(conds)
        self.cfgs = list(cfgs)
        self.state = state

    def _frame(self, x, timestep, j, model_options, seed):
        self.state.calls += 1
        ts = timestep[j:j + 1] if (torch.is_tensor(timestep) and timestep.numel() > 1) else timestep
        return comfy.samplers.sampling_function(self.inner_model, x[j:j + 1], ts, self.conds.get("negative", None),
                                                self.conds.get(f"p{j}"), self.cfgs[j], model_options=model_options, seed=seed)

    def predict_noise(self, x, timestep, model_options={}, seed=None):
        from .guidance_utils import no_prefix_cache
        model_options = no_prefix_cache(model_options)
        st = self.state
        N = self.N
        if x.shape[0] != N:
            raise ValueError(f"{LOG} the latent batch must hold the {N} slider frames")
        ss = model_options.get("transformer_options", {}).get("sample_sigmas", None)
        sigma = float(timestep.flatten()[0])
        if ss is None:
            return torch.cat([self._frame(x, timestep, j, model_options, seed) for j in range(N)], 0)
        ss = ss.detach().flatten().float().cpu()
        T = ss.numel() - 1
        if st.sched is None or st.sched.shape != ss.shape or not torch.allclose(st.sched, ss):
            st.reset()
            st.sched = ss
        k = int(torch.argmin((ss[:-1] - sigma).abs()))
        on_grid = abs(float(ss[k]) - sigma) <= max(1e-5, 1e-4 * abs(sigma))
        if on_grid and k != st.k:
            if k < st.k:
                st.reset()
                st.sched = ss
            st.k = k
            st.u = st.coords_before()
            C = st.place(k, T)
            st.plan = {"k": k, "C": C}
            sub = False
        else:
            C = st.plan["C"] if st.plan else list(range(N))
            sub = True
        den = torch.empty_like(x)
        vs = {}
        for j in C:
            dj = self._frame(x, timestep, j, model_options, seed)
            den[j:j + 1] = dj
            vs[j] = ((x[j] - dj[0]).float() / max(sigma, 1e-8)).flatten()
        if sub:
            # sub-step call: refit nothing, reuse this step's weights on the fresh velocities
            cells, tgt, w = st.plan.get("cells"), st.plan.get("tgt"), st.plan.get("w")
            if w is not None:
                for a, j in enumerate(tgt):
                    v = sum(float(w[n, a]) * (vs[c[0]] if c[1] == k and c[0] in vs else c[2]) for n, c in enumerate(cells))
                    den[j] = (x[j].float() - sigma * v.reshape(x[j].shape)).to(x.dtype)
            return den
        den_now = {j: den[j].flatten().float() for j in C}
        st.u = st.coords_after(C, den_now)
        st.cells = [c for c in st.cells if c[1] >= k - st.W] + [(j, k, vs[j]) for j in C]
        st.fit(k)
        cells, tgt, w = st.fill_weights(k, C)
        st.plan.update({"cells": cells, "tgt": tgt, "w": w})
        if w is not None:
            V = torch.stack([c[2] for c in cells])
            vhat = torch.from_numpy(w.T).to(V) @ V
            for a, j in enumerate(tgt):
                den[j] = (x[j].float() - sigma * vhat[a].reshape(x[j].shape)).to(x.dtype)
        st.update_gamma(k, C)
        st.prev_den = den.reshape(N, -1).float()
        st.log.append((k, C, st.phi))
        return den


def sweep_strengths(n, s_from, s_to):
    return [s_from + (s_to - s_from) * (j / (n - 1) if n > 1 else 0.0) for j in range(n)]


def run_sweep(model, positive_from, positive_to, negative, latent, noise, sampler, sigmas, axis, frames,
              s_from, s_to, cfg, cfg_to, budget, fixed_kernel=False):
    N = int(frames)
    strengths = sweep_strengths(N, s_from, s_to)
    if axis == "prompt blend":
        positives = [blend_cond(positive_from, positive_to if positive_to is not None else positive_from, s) for s in strengths]
        cfgs = [cfg] * N
    else:
        positives = [positive_from] * N
        cfgs = sweep_strengths(N, cfg, cfg_to)
    st = SliderFieldState(N, budget, fixed_kernel=fixed_kernel)
    g = SliderFieldGuider(model, positives, negative, cfgs, st)
    import comfy.sample
    lat = latent["samples"]

    def rep(t):
        t = t[:1]
        return t.repeat((N,) + (1,) * (t.ndim - 1))
    if getattr(lat, "is_nested", False):
        import comfy.nested_tensor
        one = comfy.nested_tensor.NestedTensor([t[:1] for t in lat.tensors])
        lat_b = comfy.nested_tensor.NestedTensor([rep(t) for t in lat.tensors])
        n0 = noise.generate_noise({"samples": one})
        nb = comfy.nested_tensor.NestedTensor([rep(t) for t in n0.tensors])
    else:
        lat_b = comfy.sample.fix_empty_latent_channels(model, rep(lat), latent.get("downscale_ratio_spacial", None))
        n0 = noise.generate_noise({"samples": lat_b[:1]})
        nb = rep(n0)
    out = g.sample(nb, lat_b, sampler, sigmas, seed=getattr(noise, "seed", 0))
    T = len(sigmas) - 1
    full = N * T
    calls = st.calls
    msg = (f"{LOG} {N} frames x {T} steps: {calls} frame evaluations instead of {full} "
           f"({full / max(calls, 1):.2f}x fewer); kernel at the end {st.phi[0]} l_s {st.phi[1]:.3g} l_t {st.phi[2]} nugget {st.phi[3]}")
    print(msg)
    res = latent.copy()
    res.pop("noise_mask", None)
    res.pop("batch_index", None)
    res["samples"] = out
    return res, msg
