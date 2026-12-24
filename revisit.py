# revisit.py
#
# Revisit Memory that works on any model (digest 2026-12-08, synthesis S4).
#
# The complaint it targets: a long video built from extensions forgets places it
# has already shown. When the camera comes back, the surface is re-invented.
#
#   MemCWM (arXiv 2612.06486) fixes this on LTX-2.3 by warping colour from earlier
#   keyframes into the model's reference input when a place is revisited. That
#   needs a reference input and depth / pose. Retrieval Guidance (Reference-Mean
#   Guidance, already in the pack) pulls x0 toward reference latents with no extra
#   model calls. Put together, in latent space, with no depth:
#
#   memory bank   frames of earlier clips (their latents). CovRAG's residual
#                 coverage gain (arXiv 2606.02479) picks which ones: greedily the
#                 frame that covers most of what the chosen ones do not yet cover
#                 (coverage = best cosine match of pooled latent tokens).
#   match         every pooled token of the current x0 finds its best memory token.
#   revisit gate  a token is pulled only when it matches memory well AND does not
#                 match the clip's own first frames (the recent context the model
#                 already sees): the surface left the context and came back.
#   pull          the low band only (pooled = low-passed), so colour and layout of
#                 the remembered surface come back while motion and fine detail
#                 stay the model's:  x0 += strength * sigma^2 * gate * up(match - pool(x0))
#   motion floor  if the pull lowers the clip's motion energy below a share of what
#                 it was (memory freezing the scene, synthesis S2), it is scaled down.
#
# Video part only (split for MiniMax H3 / LTX-2 AV latents); image latents are
# treated as one frame. Zero model calls.

import math

import torch
import torch.nn.functional as F

LOG = "[ZLD][Revisit]"


def video_part(lat):
    if getattr(lat, "is_nested", False):
        lat = lat.unbind()[0]
    return lat


def frames_of(v):
    """[N, C, H, W] frames of a latent batch [B, C, T, H, W] or [B, C, H, W]."""
    if v.ndim == 5:
        return v.permute(0, 2, 1, 3, 4).reshape(-1, v.shape[1], v.shape[3], v.shape[4])
    return v


def _tokens(fr, grid):
    """[N, C, H, W] -> pooled [N, C, g, g'] and normalised tokens [N, g*g', C]."""
    p = F.adaptive_avg_pool2d(fr.float(), grid)
    t = p.flatten(2).transpose(1, 2)
    t = t - t.mean(dim=(0, 1), keepdim=True)
    return p, F.normalize(t, dim=-1)


def coverage_select(frames, k, grid=(8, 8)):
    """CovRAG-style greedy residual coverage gain over pooled tokens -> chosen frame indices."""
    N = frames.shape[0]
    if N <= k:
        return list(range(N))
    _, tok = _tokens(frames, grid)                           # [N, n, C]
    U = tok.reshape(-1, tok.shape[-1])                       # universe of tokens
    cov = torch.zeros(U.shape[0])
    chosen = []
    sims = [(U @ tok[i].t()).max(1).values.clamp_min(0) for i in range(N)]   # [|U|] per frame
    for _ in range(k):
        gains = [float((torch.maximum(cov, sims[i]) - cov).sum()) if i not in chosen else -1.0 for i in range(N)]
        best = max(range(N), key=lambda i: gains[i])
        chosen.append(best)
        cov = torch.maximum(cov, sims[best])
    return sorted(chosen)


def pot_query(recent, eps=0.1, sigma=1.5, rho=0.3, lam=1.0, iters=100):
    """POT-RAG (arXiv 2612.37429): one retrieval query from the last W frames' patches [W, N, C] (unit length).

    The oldest frame is the anchor. Each later frame is matched to it by entropic optimal transport (uniform weights,
    cost sharpened with distance in time); patches with a clear match update the anchor, the rest are kept as they are."""
    P = recent.float()
    W, N, _ = P.shape
    first, Q, extra = P[0], P[0].clone(), []
    for i in range(1, W):
        src = P[i]
        c = 1 - F.normalize(src, dim=-1) @ F.normalize(Q, dim=-1).t()
        c = (1 - math.exp(-i * i / (2 * sigma * sigma))) * (c - c.min())
        logk, logw = -c / eps, -math.log(N)
        u = v = torch.zeros(N, device=P.device)
        for _ in range(iters):
            u = logw - torch.logsumexp(logk + v[None], 1)
            v = logw - torch.logsumexp(logk + u[:, None], 0)
        p = torch.softmax(logk + v[None], 1)                      # row-normalised transport plan
        peak = p.max(1).values
        keep = peak < torch.quantile(peak, rho)
        extra.append(src[keep])
        m = p[~keep]
        Q = (Q + lam * m.t() @ src[~keep]) / (1 + lam * m.sum(0)[:, None])
    return F.normalize(torch.cat([first, *extra, Q]).mean(0), dim=0)


def next_shot_select(frames, k, window=4, exclude=5, keep_first=True, grid=(8, 8)):
    """The k past frames most like what the last frames show. The last `window` frames are the model's own context and,
    with the `exclude` frames before them, are not candidates."""
    N = frames.shape[0]
    if N <= k:
        return list(range(N))
    window = max(1, min(window, N))
    _, tok = _tokens(frames, grid)
    q = pot_query(tok[-window:])
    sim = F.normalize(tok.mean(1), dim=-1) @ q
    # a short history gives up the excluded frames first, then the window
    last = next((e for e in (N - window - exclude, N - window) if e >= k), N)
    head = [0] if keep_first else []
    rest = [i for i in sim[:last].argsort(descending=True).tolist() if i not in head]
    return sorted(head + rest[:k - len(head)])


class Memory:
    """ZLD_MEMORY: raw latent frames (model input space, before process_latent_in)."""

    def __init__(self, frames, source=""):
        self.frames = frames          # [N, C, H, W] raw
        self.source = source

    def extend(self, other):
        if other is None:
            return self
        if other.frames.shape[1:] != self.frames.shape[1:]:
            raise ValueError("Revisit Memory: memories of different latent shapes cannot be merged.")
        return Memory(torch.cat([other.frames, self.frames]), other.source + "+" + self.source)


def build_memory(latent, max_frames=8, selection="coverage gain (CovRAG)", previous=None, keep_first=False,
                 query_frames=4, exclude_recent=5):
    v = video_part(latent["samples"])
    fr = frames_of(v)
    if previous is not None:
        if previous.frames.shape[1:] == fr.shape[1:]:
            fr = torch.cat([previous.frames, fr])
        else:
            print(f"{LOG} previous memory has another latent size; starting a new one.")
    k = int(max_frames)
    if selection.startswith("coverage"):
        idx = coverage_select(fr, k)
    elif selection.startswith("for the next shot"):
        idx = next_shot_select(fr, k, query_frames, exclude_recent, keep_first)
    elif selection.startswith("evenly"):
        idx = sorted(set(int(round(i)) for i in torch.linspace(0, fr.shape[0] - 1, min(k, fr.shape[0])).tolist()))
    else:   # most recent
        idx = list(range(max(0, fr.shape[0] - k), fr.shape[0]))
    if keep_first and 0 not in idx:
        idx = [0] + (idx[1:] if len(idx) >= k else idx)
    print(f"{LOG} memory: {len(idx)} of {fr.shape[0]} frames ({selection}): {idx}")
    return Memory(fr[idx].clone(), selection)


def _motion(v):
    if v.ndim != 5 or v.shape[2] < 2:
        return None
    return float((v[:, :, 1:] - v[:, :, :-1]).abs().mean())


def make_revisit_post_cfg(memory, strength=0.6, threshold=0.6, context_frames=2, pool=2, sigma_min=0.2,
                          sigma_max=1.0, motion_floor=0.8, chunk=4096):
    state = {"mem": None, "calls": 0, "gate_mean": [], "scaled": 0, "printed": False}

    def fn(args):
        from .guidance_utils import split, join
        den, t, model = args["denoised"], args["sigma"], args["model"]
        s = float(t.flatten()[0]) if isinstance(t, torch.Tensor) else float(t)
        if not (sigma_min < s <= sigma_max) or strength == 0:
            if s <= sigma_min and state["calls"] and not state["printed"]:
                state["printed"] = True
                g = state["gate_mean"]
                print(f"{LOG} {state['calls']} steps pulled; mean revisit gate {sum(g) / len(g):.3f}"
                      + (f"; motion floor scaled {state['scaled']} pulls down" if state["scaled"] else ""))
            return den
        shapes = getattr(model, "latent_shapes", None)
        dp = split(den, shapes)
        d0 = dp[0]
        vid = d0 if d0.ndim == 5 else d0.unsqueeze(2)
        B, C, T, H, W = vid.shape
        h, w = max(1, H // pool), max(1, W // pool)
        if state["mem"] is None or state["mem"][0].shape[1] != C or state["mem"][2] != (h, w):
            m = memory.frames.to(d0.device, torch.float32)
            m = model.process_latent_in(m.unsqueeze(2)).squeeze(2) if d0.ndim == 5 else model.process_latent_in(m)
            if m.shape[1] != C:
                raise ValueError(f"Revisit Memory: memory latents have {m.shape[1]} channels, the model {C}.")
            mp = F.adaptive_avg_pool2d(m, (h, w))                              # [N, C, h, w]
            vals = mp.flatten(2).transpose(1, 2).reshape(-1, C)               # [N*h*w, C]
            mu = vals.mean(0, keepdim=True)
            state["mem"] = (vals, mu, (h, w), F.normalize(vals - mu, dim=-1))
        vals, mu, _, keys = state["mem"]
        cur = F.adaptive_avg_pool3d(vid.float(), (T, h, w))                   # [B, C, T, h, w]
        q = cur.permute(0, 2, 3, 4, 1).reshape(B, T * h * w, C)
        qn = F.normalize(q - mu, dim=-1)
        best = torch.empty(B, q.shape[1], device=q.device)
        idx = torch.empty(B, q.shape[1], dtype=torch.long, device=q.device)
        for a in range(0, q.shape[1], chunk):
            sim = qn[:, a:a + chunk] @ keys.t()
            b_, i_ = sim.max(-1)
            best[:, a:a + chunk], idx[:, a:a + chunk] = b_, i_
        g_mem = ((best - threshold) / max(1e-6, 1 - threshold)).clamp(0, 1)
        nc = min(int(context_frames), T - 1) if T > 1 else 0
        if nc > 0:
            rec = qn.reshape(B, T, h * w, C)[:, :nc].reshape(B, nc * h * w, C)
            sr = torch.empty_like(best)
            for a in range(0, q.shape[1], chunk):
                sr[:, a:a + chunk] = (qn[:, a:a + chunk] @ rec.transpose(1, 2)).max(-1).values
            # in the recent context already: the model sees it, no pull
            g_rec = 1 - ((sr - threshold) / max(1e-6, 1 - threshold)).clamp(0, 1)
            gate = g_mem * g_rec
            gate = gate.reshape(B, T, h * w)
            gate[:, :nc] = 0
            gate = gate.reshape(B, -1)
        else:
            gate = g_mem
        match = vals[idx]                                                     # [B, L, C]
        corr = (gate.unsqueeze(-1) * (match - q)).reshape(B, T, h, w, C).permute(0, 4, 1, 2, 3)
        corr = F.interpolate(corr, size=(T, H, W), mode="trilinear", align_corners=False)
        g = strength * s * s
        new = vid + g * corr.to(vid.dtype)
        m0 = _motion(vid)
        if motion_floor > 0 and m0 is not None and m0 > 0:
            k = 1.0
            for _ in range(4):
                mm = _motion(vid + k * g * corr.to(vid.dtype))
                if mm is None or mm >= motion_floor * m0:
                    break
                k *= 0.5
            if k < 1.0:
                state["scaled"] += 1
                new = vid + k * g * corr.to(vid.dtype)
        dp[0] = new if d0.ndim == 5 else new.squeeze(2)
        state["calls"] += 1
        state["gate_mean"].append(float(gate.mean()))
        return join(dp, den, shapes)

    fn.state = state
    return fn
