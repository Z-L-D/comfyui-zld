# moment_attn.py
#
# Moment Splat Attention (latent-splat concept C3, "Latent splatting concepts.md").
#
# A Gaussian splat stands in for many points with a mean, a covariance and a colour that depends on the view
# direction. Here a key cluster stands in for its keys the same way, and the query is the view:
#
#   logit_c(q) = log n_c + s q.mu_c + 1/2 s^2 q^T Sigma_c q          (log-sum-exp to second order)
#   value_c(q) = mu_v,c + s Sigma_vk,c q                              (value tilted toward the keys q favours)
#
# Both are exact for jointly Gaussian keys and values: E[exp(s q.k)] = exp(s q.mu + s^2 q^T Sigma q / 2) and
# E[v exp(s q.k)] / E[exp(s q.k)] = mu_v + s Sigma_vk q. ESTRA's VCM keeps an isotropic version of the first
# line and the plain mean value; the tilt is the "view-dependent colour" part.
#
# Sigma_c is kept as its top-r directions U_c (power iteration per cluster, no d x d matrices) plus an
# isotropic remainder; the tilt as W_c = Sigma_vk,c U_c, so a query only needs its r projections U_c^T q.
# The quadratic term is clipped at delta_max like VCM.

import math

import torch


def cluster_moments(kf, vf, ak, Ck, kbar, vbar, cnt, rank=2, iters=6, gen=None):
    """Per key cluster: U [Ck, r, d] top covariance directions, lam [Ck, r] their variances,
    res [Ck] isotropic remainder variance, W [Ck, r, dv] cross-covariance along U."""
    Nk, d = kf.shape
    dv = vf.shape[1]
    X = kf - kbar[ak]
    Y = vf - vbar[ak]
    n = cnt.clamp_min(1).view(-1, 1)
    tr = torch.zeros(Ck, device=kf.device).index_add_(0, ak, (X * X).sum(1)) / cnt.clamp_min(1)
    r = int(min(rank, d))
    U = torch.zeros(Ck, r, d, device=kf.device)
    lam = torch.zeros(Ck, r, device=kf.device)
    W = torch.zeros(Ck, r, dv, device=kf.device)
    g = gen if gen is not None else torch.Generator().manual_seed(0)
    for j in range(r):
        u = torch.randn(Ck, d, generator=g).to(kf.device)
        u = u / u.norm(dim=1, keepdim=True).clamp_min(1e-12)
        for _ in range(iters):
            xu = (X * u[ak]).sum(1)                                       # [Nk]
            su = torch.zeros(Ck, d, device=kf.device).index_add_(0, ak, X * xu.unsqueeze(1)) / n
            for i in range(j):                                            # deflate earlier directions
                su = su - lam[:, i:i + 1] * U[:, i] * (U[:, i] * u).sum(1, keepdim=True)
            u = su / su.norm(dim=1, keepdim=True).clamp_min(1e-12)
        xu = (X * u[ak]).sum(1)
        lam[:, j] = torch.zeros(Ck, device=kf.device).index_add_(0, ak, xu * xu) / cnt.clamp_min(1)
        U[:, j] = u
        W[:, j] = torch.zeros(Ck, dv, device=kf.device).index_add_(0, ak, Y * xu.unsqueeze(1)) / n
    res = ((tr - lam.sum(1)) / max(1, d - r)).clamp_min(0)
    return U, lam, res, W


def rep_terms(Q, kbar, U, lam, res, W, sc, delta_max):
    """For queries Q [g, m, d]: representative logit extra term [g, m, Ck] (without log-count) and the per-query
    projections P [g, m, Ck, r] used for the value tilt."""
    P = torch.einsum("gmd,crd->gmcr", Q, U)
    q2 = (Q * Q).sum(-1, keepdim=True)                                    # [g, m, 1]
    quad = (P * P * lam).sum(-1) + res * (q2 - (P * P).sum(-1)).clamp_min(0)
    extra = (0.5 * sc * sc * quad).clamp(max=delta_max)
    return torch.matmul(Q, kbar.t()) * sc + extra, P


def rep_values(w_rep, P, vbar, W, sc):
    """Softmax weights of the representatives [g, m, Ck] -> their summed contribution [g, m, dv]."""
    return torch.matmul(w_rep, vbar) + sc * torch.einsum("gmc,gmcr,crv->gmv", w_rep, P, W)
