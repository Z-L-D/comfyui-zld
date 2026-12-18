# mica.py
#
# MICA (arXiv 2612.27995, "Multi-resolution Inference via Curvature-adaptive Scheduling and Entropy-aware sparse
# attention"). No official code was released; this follows the paper's sec. 4.
#
# Multi-resolution trajectory (sec. 4.1). Generation starts at a reduced spatial size and doubles it at stage
# boundaries. The noisy state is carried across with variance-compensated upsampling (Jin et al. 2025): nearest 2x
# upsampling makes the noise of each 2x2 block identical, so zero-mean block noise is added to make it white again,
# which moves the noise level back:  sigma' = 2 sigma / (1 + sigma). Derived for flow models x = (1-s) x0 + s eps:
#     x' = a Up(x) + b n,   a = 1 / (1 + sigma),   b = sqrt(3) sigma / (1 + sigma),
#     n = sqrt(4/3) (z - mean_2x2(z))  (unit variance per element, zero mean per block)
# and the network is queried at t = sigma' (Temporal-Noise Synchronization; ComfyUI passes sigma as t, so this
# holds by construction). Audio streams of AV models (LTX-2, H3) keep their size and get the same a, b with plain
# white noise.
#
# Curvature-Adaptive Scheduling (sec. 4.2). From one low-resolution curvature profile kappa(sigma) = ||dv/dsigma||:
#     w(sigma) = sigma kappa(sigma) (clean-prediction drift),  sigma_com = sum w sigma / sum w             (eq. 3)
#     the low stage ends at sigma_end = sigma_com / (2 - sigma_com), so the next stage starts at sigma_com
#     global shift  s = sigma_end (1 - u_b) / (u_b (1 - sigma_end)),  u_b = (N - N_low) / N              (eq. 4)
#     (the low stage takes the first N_low points of the shifted N-step schedule, which lands on sigma_end)
#     later stages: equal-curvature steps, sigma_i = C^-1(i / N_k) with C the normalised integral of kappa (eq. 5)
# Paper step splits: Wan 2.1 39 / 5 / 6 (three stages), LingBot 44 / 6 (two stages), of 50.
#
# Not given by the paper (ours, exposed): the mid -> high boundary with three stages is the same CoM rule applied
# again to the profile below the mid stage's start ("recursive CoM"); the profile comes from a short low-resolution
# Euler run (uniform sigma grid) and can be saved per model and reused; the stage sizes are 2x steps (the
# variance compensation is for 2x).
#
# Entropy-Aware Sparse Linear Attention (sec. 4.3). The paper measures every layer's attention entropy on the first
# high-resolution step (N_q = 2048 sampled queries), keeps the top-k (4) layers dense and runs SLA (critical-block
# ratio 0.1) elsewhere. SLA needs its fine-tuned linear projection, so this pack uses the same routing with a
# training-free sparse operator: QUASAR (arXiv 2612.14231, quasar.py) at keep fraction 0.1. Under MICA Sampler the
# sparse attention is only switched on for the last (full-size) stage, as in the paper.

import json
import math
import os
import re

import torch
import torch.nn.functional as F

from .canvas import nested_or_plain
from .guidance_utils import split
from .stereo import _reenter, _run

LOG = "[ZLD][MICA]"
SUB = "zld_mica"
ROUTE_KEY = "zld_mica_route"


# --------------------------------------------------------------------------------------------- upsampling
def vc_upsample(x, sigma, gen=None):
    """Variance-compensated 2x spatial upsampling of a flow state at sigma -> (x', sigma')."""
    s = float(sigma)
    a = 1.0 / (1.0 + s)
    b = math.sqrt(3.0) * s / (1.0 + s)
    up = x.float().repeat_interleave(2, -1).repeat_interleave(2, -2)
    z = torch.randn(up.shape, generator=gen).to(up)
    m = F.avg_pool2d(z.reshape(-1, 1, *z.shape[-2:]), 2).repeat_interleave(2, -1).repeat_interleave(2, -2)
    n = math.sqrt(4.0 / 3.0) * (z - m.reshape(z.shape))
    return a * up + b * n, 2.0 * s / (1.0 + s)


def vc_renoise(x, sigma, gen=None):
    """Same noise-level move for a stream that keeps its size (audio): plain white noise."""
    s = float(sigma)
    z = torch.randn(x.shape, generator=gen).to(x)
    return x.float() / (1.0 + s) + math.sqrt(3.0) * s / (1.0 + s) * z


# --------------------------------------------------------------------------------------------- schedules
def com_sigma(sig, kappa, below=None):
    """sigma_com of w = sigma kappa, optionally only over sigma < below."""
    num = den = 0.0
    for s, k in zip(sig, kappa):
        if below is not None and s >= below:
            continue
        w = s * k
        num += w * s
        den += w
    return num / den if den > 0 else 0.5 * (below or 1.0)


def shifted_schedule(n, shift):
    u = torch.linspace(1.0, 0.0, n + 1)
    return shift * u / (1.0 + (shift - 1.0) * u)


def global_shift(sigma_end, n_total, n_low):
    ub = (n_total - n_low) / float(n_total)
    return sigma_end * (1.0 - ub) / (ub * (1.0 - sigma_end))


def equal_curvature(sig, kappa, s_start, s_end, n):
    """n steps from s_start down to s_end with equal curvature mass per step (eq. 5)."""
    grid = torch.linspace(float(s_end), float(s_start), 512)
    sg = torch.tensor(sig, dtype=torch.float32)
    kp = torch.tensor(kappa, dtype=torch.float32)
    order = torch.argsort(sg)
    sg, kp = sg[order], kp[order]
    k = torch.from_numpy(__import__("numpy").interp(grid.numpy(), sg.numpy(), kp.numpy())).float().clamp_min(1e-12)
    cum = torch.cat([torch.zeros(1), torch.cumsum((k[1:] + k[:-1]) / 2 * (grid[1:] - grid[:-1]), 0)])
    cum = cum / cum[-1]
    # C(sigma) measured from s_start downward: fraction of mass above sigma
    frac_above = 1.0 - cum
    out = []
    for i in range(int(n) + 1):
        t = i / float(n)
        j = int(torch.searchsorted(-frac_above, torch.tensor(-t)).clamp(0, len(grid) - 1))
        if j == 0:
            out.append(float(grid[0]))
            continue
        f0, f1 = float(frac_above[j - 1]), float(frac_above[j])
        w = 0.0 if abs(f0 - f1) < 1e-12 else (f0 - t) / (f0 - f1)
        out.append(float(grid[j - 1] + w * (grid[j] - grid[j - 1])))
    out = sorted(out, reverse=True)
    out[0], out[-1] = float(s_start), float(s_end)
    return torch.tensor(out)


# --------------------------------------------------------------------------------------------- profile
def _safe(name):
    s = re.sub(r"[^A-Za-z0-9._-]", "_", (name or "").strip())[:80].strip("._")
    return s or "default"


def profile_path(name):
    try:
        import folder_paths
        base = folder_paths.get_output_directory()
    except Exception:  # noqa: BLE001
        base = os.path.join(os.getcwd(), "output")
    d = os.path.join(base, SUB)
    os.makedirs(d, exist_ok=True)
    p = os.path.realpath(os.path.join(d, _safe(name) + ".json"))
    if not p.startswith(os.path.realpath(d) + os.sep):
        raise ValueError(f"{LOG} bad profile name")
    return p


def curvature_profile(guider, noise, latent, seed, steps=24):
    """kappa(sigma) = ||dv/dsigma|| (RMS over elements) from a uniform-sigma Euler run at the given size."""
    from .stereo import _euler
    sig = torch.linspace(1.0, 0.0, int(steps) + 1)
    rec = {}

    def flat(t):
        ts = t.tensors if getattr(t, "is_nested", False) else [t]
        return torch.cat([u.detach().float().flatten() for u in ts])

    def cb(i, x0, x, tot):
        rec[i] = (flat(x), flat(x0))
    _run(guider, _euler(), noise, latent, sig, seed, cb)
    v = {}
    for i, (x, d) in rec.items():
        s = float(sig[i])
        if s > 1e-6:
            v[i] = (x - d) / s
    s_out, k_out = [], []
    keys = sorted(v)
    for a, b in zip(keys[:-1], keys[1:]):
        ds = abs(float(sig[b]) - float(sig[a]))
        k_out.append(float((v[b] - v[a]).pow(2).mean().sqrt()) / max(ds, 1e-8))
        s_out.append(0.5 * (float(sig[a]) + float(sig[b])))
    return s_out, k_out


# --------------------------------------------------------------------------------------------- sampler
def _down(t, f):
    if f == 1:
        return t
    shp = t.shape
    y = F.avg_pool2d(t.float().reshape(-1, 1, shp[-2], shp[-1]), f)
    return y.reshape(*shp[:-2], *y.shape[-2:])


def _route(guider):
    return guider.model_patcher.model_options.get("transformer_options", {}).get(ROUTE_KEY)


def mica_sample(guider, sampler, noise_obj, latent, seed, total_steps=50, stage_steps="39,5,6", profile_name="",
                profile_steps=24, mid_rule="recursive CoM", callback=None):
    import comfy.model_sampling
    import comfy.sample
    ms = guider.model_patcher.get_model_object("model_sampling")
    if not isinstance(ms, comfy.model_sampling.CONST):
        raise ValueError(f"{LOG} MICA's upsampling is derived for flow-matching models (Wan, LTX-2, H3, Flux, "
                         f"Qwen-Image, Krea 2 ...)")
    steps = [int(v) for v in str(stage_steps).replace(" ", "").split(",") if v]
    S = len(steps)
    if S < 2:
        raise ValueError(f"{LOG} give two or three stage step counts, e.g. '39,5,6' or '44,6'")
    N = int(total_steps) if total_steps else sum(steps)
    model = guider.model_patcher.model
    parts = split(latent)
    vi = max(range(len(parts)), key=lambda k: parts[k].numel() if parts[k].ndim >= 4 else -1)
    f0 = 2 ** (S - 1)
    H, W = parts[vi].shape[-2:]
    if H % f0 or W % f0:
        raise ValueError(f"{LOG} the latent size {W}x{H} must be divisible by {f0} for {S} stages")
    low = [(_down(p, f0) if k == vi else p) for k, p in enumerate(parts)]
    low_lat = nested_or_plain(low)
    lat_dict = {"samples": low_lat}
    noise = noise_obj.generate_noise(lat_dict)
    report = []

    # curvature profile at the lowest size
    prof = None
    if profile_name:
        p = profile_path(profile_name)
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                prof = json.load(f)
            report.append(f"curvature profile '{profile_name}' loaded ({len(prof['sigma'])} points)")
    rt = _route(guider)
    if rt is not None:
        rt.enabled = False
    try:
        if prof is None:
            s_, k_ = curvature_profile(guider, noise, low_lat, seed, profile_steps)
            prof = {"sigma": s_, "kappa": k_}
            report.append(f"curvature profile measured ({profile_steps} low-res Euler calls)")
            if profile_name:
                with open(profile_path(profile_name), "w", encoding="utf-8") as f:
                    json.dump(prof, f)
        sig_p, kap = prof["sigma"], prof["kappa"]
        s_com = com_sigma(sig_p, kap)
        s_end = s_com / (2.0 - s_com)
        shift = global_shift(s_end, N, steps[0])
        low_sig = shifted_schedule(N, shift)[:steps[0] + 1]
        report.append(f"sigma_com {s_com:.3f} -> low stage ends at {s_end:.3f}; global shift {shift:.3f}")
        h = _run(guider, sampler, noise, low_lat, low_sig, seed, callback)
        ms_, mdl, shapes = h["ms"], h["model"], h["shapes"]
        x_parts = [p.float() for p in split(h["x"], shapes)]
        x0_parts = [p.float() for p in split(h["x0"], shapes)]
        gen = torch.Generator().manual_seed(int(seed) + 31337)
        s_cur = float(low_sig[-1])
        calls = steps[0]
        for k in range(1, S):
            # boundary: variance-compensated upsample of the video stream, same noise move for the others
            new_parts, hint = [], []
            for j, (xp, hp) in enumerate(zip(x_parts, x0_parts)):
                if j == vi:
                    xu, s_new = vc_upsample(xp, s_cur, gen)
                    hint.append(hp.repeat_interleave(2, -1).repeat_interleave(2, -2))
                else:
                    xu = vc_renoise(xp, s_cur, gen)
                    hint.append(hp)
                new_parts.append(xu)
            s_start = 2.0 * s_cur / (1.0 + s_cur)
            if k == S - 1:
                s_stop = 0.0
            else:
                c2 = com_sigma(sig_p, kap, below=s_start)
                s_stop = min(c2 / (2.0 - c2), 0.9 * s_start)
            sig_k = equal_curvature(sig_p, kap, s_start, s_stop, steps[k])
            if rt is not None:
                rt.enabled = k == S - 1
            hk = _reenter(guider, sampler, ms_, mdl, new_parts, hint, sig_k, seed + k, callback)
            report.append(f"stage {k + 1}: {new_parts[vi].shape[-1]}x{new_parts[vi].shape[-2]} latent, sigma "
                          f"{s_start:.3f} -> {s_stop:.3f} in {steps[k]} equal-curvature steps "
                          f"({', '.join(f'{float(v):.3f}' for v in sig_k)})")
            calls += steps[k]
            shapes = hk["shapes"]
            x_parts = [p.float() for p in split(hk["x"], shapes)]
            x0_parts = [p.float() for p in split(hk["x0"], shapes)]
            s_cur = s_stop
            out = hk["out"]
        if rt is not None and rt.dense_layers is not None:
            report.append(f"entropy routing: dense layers {sorted(rt.dense_layers)}")
        report.append(f"{calls} model calls ({', '.join(str(s) for s in steps)}), {N}-step global schedule")
        return out, "\n".join(report)
    finally:
        if rt is not None:
            rt.enabled = True


# --------------------------------------------------------------------------------------------- entropy routing
class RouteState:
    def __init__(self, qst, top_k=4, n_queries=2048):
        self.q = qst
        self.top_k = int(top_k)
        self.nq = int(n_queries)
        self.enabled = True
        self.reset()

    def reset(self):
        self.ent = {}
        self.measure_step = None
        self.dense_layers = None

    def finalize(self):
        if self.dense_layers is not None:
            return
        if not self.ent:
            return
        means = {l: sum(v) / len(v) for l, v in self.ent.items()}
        top = sorted(means, key=lambda l: -means[l])[:self.top_k]
        self.dense_layers = set(top)
        self.q.dense_layers = set(top)
        print(f"{LOG} attention entropy per layer: "
              + ", ".join(f"{l}: {means[l]:.3f}" for l in sorted(means)) + f"; dense layers {sorted(top)}")


def layer_entropy(qh, kh, scale, nq, gen):
    """Mean softmax entropy of nq sampled query rows. qh, kh [B, H, L, d]."""
    B, H, L, d = qh.shape
    idx = torch.randperm(L, generator=gen)[:min(nq, L)].to(qh.device)
    tot, cnt = 0.0, 0
    for h in range(H):
        for c in range(0, idx.numel(), 256):
            q = qh[:, h, idx[c:c + 256]].float()
            lg = torch.einsum("bqd,bkd->bqk", q, kh[:, h].float()) * scale
            p = torch.softmax(lg, -1)
            e = -(p * torch.log(p.clamp_min(1e-30))).sum(-1)
            tot += float(e.sum())
            cnt += e.numel()
    return tot / max(cnt, 1)


def make_route_override(rs, sparse_override, prev):
    import comfy.ldm.modules.attention  # noqa: F401
    from .quasar import _to_heads
    gen = torch.Generator().manual_seed(2048)

    def call_prev(func, *args, **kwargs):
        return prev(func, *args, **kwargs) if prev is not None else func(*args, **kwargs)

    def override(func, *args, **kwargs):
        if not rs.enabled:
            return call_prev(func, *args, **kwargs)
        heads = args[3] if len(args) > 3 else kwargs.get("heads")
        to = kwargs.get("transformer_options", {}) or {}
        if rs.dense_layers is None and len(args) >= 3 and heads is not None and torch.is_tensor(args[0]):
            q, k = args[0], args[1]
            skip = kwargs.get("skip_reshape", False)
            Lq = q.shape[2] if skip else q.shape[1]
            Lk = k.shape[2] if skip else k.shape[1]
            mask = kwargs.get("mask", args[4] if len(args) > 4 else None)
            if Lq == Lk and mask is None and Lq >= rs.q.min_tokens:
                step, _ = rs.q.step_frac(to)
                if rs.measure_step is None:
                    rs.measure_step = step
                if step == rs.measure_step:
                    layer = rs.q.layer_of(to)
                    rs.q.fwd_calls += 1
                    qh, kh = _to_heads(q, heads, skip), _to_heads(k, heads, skip)
                    if qh.shape[1] == kh.shape[1]:
                        sc = kwargs.get("scale") or 1.0 / math.sqrt(qh.shape[-1])
                        rs.ent.setdefault(layer, []).append(layer_entropy(qh, kh, sc, rs.nq, gen))
                    return call_prev(func, *args, **kwargs)
                rs.finalize()
        return sparse_override(func, *args, **kwargs)

    return override


def patch_entropy_routed(model, top_k=4, keep_fraction=0.1, n_queries=2048, block_size=128, min_tokens=4096,
                         backend="reference"):
    import comfy.patcher_extension
    from .quasar import QuasarState, make_override, make_forward_wrapper
    qst = QuasarState(block_q=block_size, block_kv=block_size, keep_fraction=keep_fraction, min_tokens=min_tokens,
                      backend=backend)
    rs = RouteState(qst, top_k, n_queries)
    m = model.clone()
    to = dict(m.model_options.get("transformer_options", {}))
    prev = to.get("optimized_attention_override")
    to["optimized_attention_override"] = make_route_override(rs, make_override(qst, prev), prev)
    to[ROUTE_KEY] = rs
    m.model_options["transformer_options"] = to
    key = "zld_mica_route"

    def outer(executor, *args, **kwargs):
        qst.new_run()
        rs.reset()
        qst.dense_layers = set()
        try:
            return executor(*args, **kwargs)
        finally:
            qst.report()
    m.remove_wrappers_with_key(comfy.patcher_extension.WrappersMP.OUTER_SAMPLE, key)
    m.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.OUTER_SAMPLE, key, outer)
    m.remove_wrappers_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, key)
    m.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, key, make_forward_wrapper(qst))
    try:
        from .attn_bridge import install_attention_bridge
        install_attention_bridge(m)
    except Exception:  # noqa: BLE001
        pass
    return m
