# pose_rank.py
#
# Pose Rank Positions: RankRoPE from WorldVerse (arXiv 2612.39578) tried on models that were not trained for it.
#
# RankRoPE replaces the time index in the rotary position by where the camera stands: position (x, y, z) and viewing
# direction (dx, dy, dz) of each frame are turned into whole-number ranks per component, counted from the first frame, and
# the temporal rotary pairs are dealt out to the six components in turn (22 pairs: 4, 2, 4, 4, 4, 4, the short share going to y).
# Two visits to one spot then get the same position, whatever lies between them.
#
# WorldVerse trains its model into this, blending from time to rank over the course of training. Without training the
# full swap takes the model's sense of time away, so this node blends:  phase = w ((1 - blend) time + blend rank)
# with a small blend and only on the early steps by default. It is an experiment, not a reproduction. The WorldVerse model itself
# runs through Comfyui-WorldVerse-T8.

import math

import torch

LOG = "[ZLD][PoseRank]"


def ranks(values, eps=1e-5, first=0):
    """[T] -> whole-number ranks centred on entry `first`; values closer than eps to the start of a group share its rank."""
    v = values.double()
    order = torch.argsort(v, stable=True)
    out = torch.zeros(len(v), dtype=torch.float64)
    r, start = 0, float(v[order[0]])
    for i in order.tolist():
        if float(v[i]) - start > eps:
            r, start = r + 1, float(v[i])
        out[i] = r
    return out - out[first]


def pose_ranks(c2w, eps=1e-5):
    """OpenCV camera-to-world [T,4,4] -> ranks [T, 6] of position and viewing direction in the first camera's frame, scale-free."""
    c = torch.linalg.inv(c2w[:1].double()) @ c2w.double()
    t = c[:, :3, 3]
    s = t.norm(dim=1).max()
    v = torch.cat([t / s if float(s) > 1e-9 else t, c[:, :3, 2]], 1)
    return torch.stack([ranks(v[:, k], eps) for k in range(6)], 1)


def deal(P):
    """Component (0..5) of each of P temporal rotary pairs; when P is not a multiple of 6, y (1) gets the short share."""
    base, extra = divmod(P, 6)
    q = [base] * 6
    order = [0, 2, 3, 4, 5, 1]
    if extra and P > 6:                              # 22 -> 4 2 4 4 4 4: everyone rounds up, y pays for it
        q = [base + 1] * 6
        q[1] -= 6 - extra
        if q[1] < 0:
            q[1] = 0
            for k in order[:5][::-1]:
                if sum(q) > P:
                    q[k] -= 1
    else:
        for k in order[:extra]:
            q[k] += 1
    out, left = [], list(q)
    while len(out) < P:
        for k in range(6):
            if left[k] > 0 and len(out) < P:
                out.append(k)
                left[k] -= 1
    return out


def phases(times, R, omega, blend, spacing=1.0):
    """[T] times, [T,6] ranks, [P] frequencies -> [T, P] phases."""
    comp = torch.tensor(deal(len(omega)))
    r = R[:, comp] * spacing + times[0]
    return ((1 - blend) * times[:, None] + blend * r) * omega[None]


def to_frames(c2w, T):
    """One camera per latent frame: the first latent frame is picture 0, the others end evenly spaced at the last picture."""
    n = len(c2w)
    return c2w if n == T else c2w[torch.linspace(0, n - 1, T).round().long()]


class _WanRope(torch.nn.Module):
    def __init__(self, inner, state):
        super().__init__()
        self.inner, self.state = inner, state
        self.dim, self.theta, self.axes_dim = inner.dim, inner.theta, inner.axes_dim

    def forward(self, ids):
        out = self.inner(ids)
        st = self.state
        if not st.get("on"):
            return out
        T, P = st["T"], self.axes_dim[0] // 2
        R = pose_ranks(to_frames(st["c2w"], T), st["eps"])
        omega = 1.0 / (self.theta ** (torch.arange(P, dtype=torch.float64) / P))
        t = ids[0, :, 0].double().cpu()
        i = t.round().long()
        ok = ((t - i).abs() < 1e-3) & (i >= 0) & (i < T)                   # frames of the clip; references further along keep their place
        ph = phases(torch.arange(T, dtype=torch.float64), R, omega, st["blend"])[i.clamp(0, T - 1)]
        tab = torch.stack([ph.cos(), -ph.sin(), ph.sin(), ph.cos()], -1).view(1, 1, len(t), P, 2, 2).to(out)
        out = out.clone()
        ok = ok.to(out.device)
        out[:, :, ok, :P] = tab[:, :, ok].expand(out.shape[0], out.shape[1], -1, -1, -1, -1)
        st["used"] = st.get("used", 0) + 1
        return out


def patch(model, c2w, blend=0.2, start=0.0, end=0.4, eps=1e-5):
    import comfy.patcher_extension as pe
    m = model.clone()
    dm = m.get_model_object("diffusion_model")
    st = {"on": False, "T": 1, "c2w": c2w.double().cpu(), "eps": eps, "blend": float(blend), "used": 0}
    ms = m.get_model_object("model_sampling")
    hi, lo = float(ms.percent_to_sigma(start)), float(ms.percent_to_sigma(end))
    if hasattr(dm, "rope_embedder") and ".wan." in type(dm).__module__:
        kind = "Wan"
        m.add_object_patch("diffusion_model.rope_embedder", _WanRope(m.get_model_object("diffusion_model.rope_embedder"), st))
    elif hasattr(dm, "rope_freqs") and hasattr(dm, "rope"):
        kind = "MiniMax H3"
        plain = dm.rope_freqs

        def rope_freqs(position_ids, device):
            out = plain(position_ids, device)
            T, n = st["T"], st.get("rows", 0)
            if not st["on"] or n <= 0 or T < 2:
                return out
            ids = position_ids[-n:, 0].double().cpu().view(T, -1)[:, 0]
            P = out.shape[-1] // 6
            omega = dm.rope.inv_freq.double().cpu()
            R = pose_ranks(to_frames(st["c2w"], T), st["eps"])
            ph = phases(ids, R, omega, st["blend"], float((ids[-1] - ids[0]) / (T - 1)))
            ph = ph.repeat_interleave(n // T, 0).to(out)
            out = out.clone()
            half = out.shape[-1] // 2
            out[-n:, :P], out[-n:, half:half + P] = ph, ph
            st["used"] = st.get("used", 0) + 1
            return out
        m.add_object_patch("diffusion_model.rope_freqs", rope_freqs)
    else:
        raise ValueError(f"{LOG} written for the Wan family and MiniMax H3.")

    def wrapper(executor, x, timestep, *args, **kwargs):
        v = x[0] if isinstance(x, (list, tuple)) else x
        to = kwargs.get("transformer_options") or next((a for a in args if isinstance(a, dict) and "sigmas" in a), {})
        s = to.get("sigmas")
        s = float(s.flatten()[0]) if s is not None else None
        st["on"] = s is None or lo - 1e-6 <= s <= hi + 1e-6
        ps = dm.patch_size if isinstance(dm.patch_size, (tuple, list)) else (1, 2, 2)
        st["T"] = max(1, math.ceil(v.shape[2] / ps[0]))
        st["rows"] = st["T"] * (v.shape[3] // ps[1]) * (v.shape[4] // ps[2])
        try:
            return executor(x, timestep, *args, **kwargs)
        finally:
            st["on"] = False
    m.add_wrapper_with_key(pe.WrappersMP.DIFFUSION_MODEL, "zld_pose_rank", wrapper)
    R = pose_ranks(st["c2w"], eps)
    same = int((R == 0).all(1).sum())
    print(f"{LOG} {kind}: {len(R)} cameras, {len(torch.unique(R, dim=0))} different poses, {same} at the starting pose, blend {blend:g}")
    if len(torch.unique(R, dim=0)) == 1:
        print(f"{LOG} the camera does not move: ranks carry no order at all, keep blend low or leave this node out.")
    return m, st
