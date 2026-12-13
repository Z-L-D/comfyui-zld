# Flow Splat Consistency (latent-splatting concept C5)
#
# Each step, on the denoised x0 of the video stream:
#   1. latent motion between neighbouring frames by block matching (normalised 3x3 patch correlation,
#      search radius R, parabolic sub-cell refinement), forward and backward;
#   2. every cell of frame t is forward-splatted into frame t+1 (and backward into t-1) as an EWA
#      footprint transported by the local Jacobian of the motion field, so stretching / rotating
#      surfaces keep their shape; overlapping splats are depth-ordered by a soft z-buffer where the
#      faster-moving splat is in front (softmax splatting);
#   3. a forward-backward check (t -> t+1 -> t must return home) and splat coverage gate the result:
#      disoccluded or mismatched cells are left alone;
#   4. each frame's low band is pulled toward the gated average of its two splatted neighbours.
# No model calls. Motion floor: if the pull lowers the clip's motion energy below a share of what
# it was, the pull is halved until it does not.

import math

import torch
import torch.nn.functional as F

LOG = "[ZLD][FlowSplat]"


def _box3(x):
    return F.avg_pool2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), 3, stride=1)


def _shift(x, dy, dx):
    """x[..., i, j] -> x[..., i+dy, j+dx] with edge replicate."""
    H, W = x.shape[-2:]
    p = max(abs(dy), abs(dx))
    if p == 0:
        return x
    xp = F.pad(x, (p, p, p, p), mode="replicate")
    return xp[..., p + dy:p + dy + H, p + dx:p + dx + W]


def gauss_blur(x, s):
    """Separable Gaussian blur of [N, C, H, W] with std s cells (s <= 0: identity)."""
    if s <= 0:
        return x
    r = max(1, int(math.ceil(2.5 * s)))
    t = torch.arange(-r, r + 1, dtype=torch.float32, device=x.device)
    k = torch.exp(-0.5 * (t / s) ** 2)
    k = (k / k.sum()).to(x.dtype)
    C = x.shape[1]
    y = F.conv2d(F.pad(x, (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1).expand(C, 1, 1, -1), groups=C)
    return F.conv2d(F.pad(y, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1).expand(C, 1, -1, 1), groups=C)


def _feat(fr):
    f = fr.float() - fr.float().mean(dim=(2, 3), keepdim=True)
    return F.normalize(f, dim=1)


def match_flow(a, b, radius=3):
    """Motion a -> b for frames [N, C, H, W]: flow [N, 2, H, W] (dy, dx) with b(p + flow) ~ a(p)."""
    fa, fb = _feat(a), _feat(b)
    shifts = [(dy, dx) for dy in range(-radius, radius + 1) for dx in range(-radius, radius + 1)]
    costs = []
    for dy, dx in shifts:
        c = _box3((fa * _shift(fb, dy, dx)).sum(1, keepdim=True))
        costs.append(c - 1e-3 * math.hypot(dy, dx))                      # tie-break toward small motion
    C = torch.cat(costs, 1)                                              # [N, S, H, W]
    best = C.argmax(1)                                                   # [N, H, W]
    n = 2 * radius + 1
    by, bx = best // n - radius, best % n - radius
    flow = torch.stack([by, bx], 1).float()
    # parabolic sub-cell refinement along each axis
    Cg = C.view(C.shape[0], n, n, *C.shape[2:])
    iy, ix = (by + radius).clamp(1, n - 2), (bx + radius).clamp(1, n - 2)

    def at(oy, ox):
        yy = (by + radius + oy).clamp(0, n - 1)
        xx = (bx + radius + ox).clamp(0, n - 1)
        idx = (yy * n + xx).unsqueeze(1)
        return C.gather(1, idx).squeeze(1)

    c0 = at(0, 0)
    for ax, (o1, o2) in enumerate((((-1, 0), (1, 0)), ((0, -1), (0, 1)))):
        cm, cp = at(*o1), at(*o2)
        den = cm - 2 * c0 + cp
        off = torch.where(den < -1e-6, 0.5 * (cm - cp) / den, torch.zeros_like(den)).clamp(-0.5, 0.5)
        edge = (by if ax == 0 else bx).abs() >= radius
        flow[:, ax] = flow[:, ax] + torch.where(edge, torch.zeros_like(off), off)
    return flow


def _sample(field, flow):
    """Bilinear sample field [N, C, H, W] at p + flow (flow in cells, (dy, dx))."""
    N, _, H, W = field.shape
    ys, xs = torch.meshgrid(torch.arange(H, device=field.device, dtype=torch.float32),
                            torch.arange(W, device=field.device, dtype=torch.float32), indexing="ij")
    gy = (ys + flow[:, 0]) / max(H - 1, 1) * 2 - 1
    gx = (xs + flow[:, 1]) / max(W - 1, 1) * 2 - 1
    grid = torch.stack([gx, gy], -1)
    return F.grid_sample(field.float(), grid, mode="bilinear", padding_mode="border", align_corners=True)


def fb_confidence(fwd, bwd, tau=0.5):
    """exp(-|fwd(p) + bwd(p + fwd(p))|^2 / tau^2): 1 = consistent, 0 = occluded / mismatched."""
    back = _sample(bwd, fwd)
    err = (fwd + back).pow(2).sum(1, keepdim=True)
    return torch.exp(-err / (tau * tau))


def splat(values, flow, conf, footprint=0.5, speed_z=1.0, radius=2):
    """Forward EWA splat of values [N, C, H, W] along flow [N, 2, H, W].
    Each source's footprint Sigma = J (footprint^2 I) J^T + 0.25 I (J = I + grad flow) is normalised to
    unit mass. Returns (splatted values, gate) where gate = coverage x splatted confidence."""
    N, C, H, W = values.shape
    dev = values.device
    fy, fx = flow[:, 0], flow[:, 1]
    # Jacobian of p -> p + flow (central differences, edge replicate)
    def grad(f):
        fp = F.pad(f.unsqueeze(1), (1, 1, 1, 1), mode="replicate").squeeze(1)
        return (fp[:, 2:, 1:-1] - fp[:, :-2, 1:-1]) / 2, (fp[:, 1:-1, 2:] - fp[:, 1:-1, :-2]) / 2
    dyy, dyx = grad(fy)
    dxy, dxx = grad(fx)
    j11, j12, j21, j22 = 1 + dyy, dyx, dxy, 1 + dxx
    s0 = footprint * footprint
    a = s0 * (j11 * j11 + j12 * j12) + 0.25
    b = s0 * (j11 * j21 + j12 * j22)
    c = s0 * (j21 * j21 + j22 * j22) + 0.25
    det = (a * c - b * b).clamp_min(1e-6)
    ia, ib, ic = c / det, -b / det, a / det
    ys, xs = torch.meshgrid(torch.arange(H, device=dev, dtype=torch.float32),
                            torch.arange(W, device=dev, dtype=torch.float32), indexing="ij")
    qy, qx = ys + fy, xs + fx
    cy, cx = qy.round(), qx.round()
    speed = flow.pow(2).sum(1).sqrt()
    zw = torch.exp(speed_z * speed / speed.mean(dim=(1, 2), keepdim=True).clamp_min(0.25)) if speed_z > 0 \
        else torch.ones_like(speed)
    offs = [(oy, ox) for oy in range(-radius, radius + 1) for ox in range(-radius, radius + 1)]
    ws, tys, txs = [], [], []
    for oy, ox in offs:
        ty, tx = cy + oy, cx + ox
        dy, dx = ty - qy, tx - qx
        w = torch.exp(-0.5 * (ia * dy * dy + 2 * ib * dy * dx + ic * dx * dx))
        w = w * ((ty >= 0) & (ty < H) & (tx >= 0) & (tx < W)).float()
        ws.append(w); tys.append(ty); txs.append(tx)
    tot = torch.stack(ws).sum(0).clamp_min(1e-8)
    acc_v = torch.zeros(N, C, H * W, device=dev)
    acc_w = torch.zeros(N, 1, H * W, device=dev)
    acc_g = torch.zeros(N, 1, H * W, device=dev)
    acc_c = torch.zeros(N, 1, H * W, device=dev)
    v = values.float().reshape(N, C, -1)
    cf = conf.reshape(N, 1, -1)
    for w, ty, tx in zip(ws, tys, txs):
        wn = (w / tot)                                                   # unit mass per source
        idx = (ty.clamp(0, H - 1) * W + tx.clamp(0, W - 1)).long().reshape(N, 1, -1)
        wg = wn.reshape(N, 1, -1)
        wz = (wn * zw * conf.squeeze(1)).reshape(N, 1, -1)
        acc_v.scatter_add_(2, idx.expand(-1, C, -1), wz * v)
        acc_w.scatter_add_(2, idx, wz)
        acc_g.scatter_add_(2, idx, wg)
        acc_c.scatter_add_(2, idx, wg * cf)
    out = (acc_v / acc_w.clamp_min(1e-8)).reshape(N, C, H, W)
    cover = acc_g.clamp(0, 1)
    conf_s = acc_c / acc_g.clamp_min(1e-8)
    gate = (cover * conf_s).reshape(N, 1, H, W)
    gate = torch.where(acc_w.reshape(N, 1, H, W) > 1e-6, gate, torch.zeros_like(gate))
    return out, gate


def _motion(v):
    if v.ndim != 5 or v.shape[2] < 2:
        return None
    return float((v[:, :, 1:] - v[:, :, :-1]).abs().mean())


def consistency(vid, radius=3, footprint=0.5, band=1.0, strength=0.5, fb_tau=0.5, speed_z=1.0,
                motion_floor=0.8, stats=None):
    """vid [B, C, T, H, W] x0 -> pulled x0. Each frame's low band moves toward the gated average of the
    forward splat of frame t-1 and the backward splat of frame t+1."""
    B, C, T, H, W = vid.shape
    if T < 2 or strength <= 0:
        return vid
    fr = vid.float().permute(0, 2, 1, 3, 4)                              # [B, T, C, H, W]
    a = fr[:, :-1].reshape(-1, C, H, W)
    b = fr[:, 1:].reshape(-1, C, H, W)
    fwd = match_flow(a, b, radius)                                       # t -> t+1, on frame t's grid
    bwd = match_flow(b, a, radius)                                       # t+1 -> t, on frame t+1's grid
    cf = fb_confidence(fwd, bwd, fb_tau)
    cb = fb_confidence(bwd, fwd, fb_tau)
    lo_a, lo_b = gauss_blur(a, band), gauss_blur(b, band)
    sf, gf = splat(lo_a, fwd, cf, footprint, speed_z)                    # lands on frames 1..T-1
    sb, gb = splat(lo_b, bwd, cb, footprint, speed_z)                    # lands on frames 0..T-2
    sf, gf = sf.reshape(B, T - 1, C, H, W), gf.reshape(B, T - 1, 1, H, W)
    sb, gb = sb.reshape(B, T - 1, C, H, W), gb.reshape(B, T - 1, 1, H, W)
    num = torch.zeros_like(fr)
    den = torch.zeros(B, T, 1, H, W, device=fr.device)
    num[:, 1:] += gf * sf
    den[:, 1:] += gf
    num[:, :-1] += gb * sb
    den[:, :-1] += gb
    cnt = torch.zeros(B, T, 1, 1, 1, device=fr.device)
    cnt[:, 1:] += 1
    cnt[:, :-1] += 1
    tgt = num / den.clamp_min(1e-8)
    gate = den / cnt
    lo = gauss_blur(fr.reshape(-1, C, H, W), band).reshape(B, T, C, H, W)
    corr = (gate * (tgt - lo)).permute(0, 2, 1, 3, 4)
    k = strength
    m0 = _motion(vid)
    halved = 0
    new = vid + k * corr.to(vid.dtype)
    if motion_floor > 0 and m0 is not None and m0 > 0:
        for _ in range(4):
            mm = _motion(new)
            if mm is None or mm >= motion_floor * m0:
                break
            k *= 0.5
            halved += 1
            new = vid + k * corr.to(vid.dtype)
        else:
            mm = _motion(new)
            if mm is not None and mm < motion_floor * m0:
                k, new = 0.0, vid                                         # the floor is binding
    if stats is not None:
        stats["gate"] = float(gate.mean())
        stats["flow"] = float(fwd.pow(2).sum(1).sqrt().mean())
        stats["halved"] = halved
        stats["fwd"], stats["conf"] = fwd, cf
    return new


def make_flow_splat_post_cfg(strength=0.5, radius=3, footprint=0.5, band=1.0, fb_tau=0.5, speed_z=1.0,
                             sigma_min=0.1, sigma_max=0.9, motion_floor=0.8):
    state = {"calls": 0, "gate": [], "flow": [], "halved": 0, "printed": False, "warned": False}

    def fn(args):
        from .guidance_utils import split, join
        den, t, model = args["denoised"], args["sigma"], args["model"]
        s = float(t.flatten()[0]) if isinstance(t, torch.Tensor) else float(t)
        if not (sigma_min < s <= sigma_max) or strength == 0:
            if s <= sigma_min and state["calls"] and not state["printed"]:
                state["printed"] = True
                g, f = state["gate"], state["flow"]
                print(f"{LOG} {state['calls']} steps; mean gate {sum(g) / len(g):.3f}, mean motion {sum(f) / len(f):.2f} "
                      f"cells/frame" + (f"; motion floor halved the pull {state['halved']}x" if state["halved"] else ""))
            return den
        shapes = getattr(model, "latent_shapes", None)
        dp = split(den, shapes)
        d0 = dp[0]
        if d0.ndim != 5 or d0.shape[2] < 2:
            if not state["warned"]:
                state["warned"] = True
                print(f"{LOG} not a video latent (shape {tuple(d0.shape)}); doing nothing.")
            return den
        st = {}
        dp[0] = consistency(d0, radius, footprint, band, strength, fb_tau, speed_z, motion_floor, st)
        state["calls"] += 1
        state["gate"].append(st["gate"]); state["flow"].append(st["flow"]); state["halved"] += st["halved"]
        return join(dp, den, shapes)

    fn.state = state
    return fn
