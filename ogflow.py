# ogflow.py
#
# OGFlow: moves a contour or surface in a photo by a few pixels to a few dozen, exactly as drawn, and lets an image model invent only the
# detail that the move can't bring along (arXiv 2612.46507; no code released, written from the paper and its supplement).
#
#   warp        a thin-plate spline through the drawn moves (and points that must stay) gives a dense displacement field F. The
#               foreground follows p -> p + F(p); the background behind it stays. Everything is composited in linear light
#   measure     each source pixel is a statement about the result: averaged over the area the pixel lands on, the edited picture must
#               give the pixel's colour (matrix A, 4 x 4 samples, bilinear). Pixels at layer edges or hidden ones make no statement
#   freedom     where the area grew, fine detail is not pinned down by A. Its response to waves of 64 frequencies per band gives a
#               map per band (what to take from the model) and one map of when each latent cell is let go of the warped picture
#   sampling    per step: predict the clean picture, fit it to the measurements (box-bounded least squares, FISTA), encode it again and
#               continue from there; cells that aren't due yet are reset to the warped picture at the current noise level
#   finish      the bands of warped and generated picture are mixed by the maps, fitted once more and pasted back
#
# The model only has to be a flow-matching image model with a VAE: the paper tests FLUX.1 Kontext, Qwen-Image Edit and SD3 with
# nearly the same results. It sees an enlarged crop around the edit.
# Ours, because the paper builds its moves from a face model (FLAME, RealDenseFace) and SAM 3 masks: the moves are drawn, the edit region is
# a mask or a zone around the drawing, and points along its border hold still. Not given in the paper and chosen here: the range of the
# 8 x 8 frequency grid of each band (up to 0.75 / 2^band cycles per pixel, 0.5 at most) and the resampling between crop and picture
# (bicubic up, area average down). The fit stops early once it no longer changes. Telea inpainting is used when OpenCV is installed, else
# a smooth fill. As in the paper: no change of light or shadow, and a drawn move that folds the surface is refused.

import math

import torch
import torch.nn.functional as F

import comfy.model_management
import comfy.samplers
import comfy.utils

LOG = "[ZLD][OGFlow]"
SIGMA, RHO, BANDS, GRID, QUAD, LAYER, TAPER, MARGIN = 0.02, 0.05, 5, 8, 4, 0.01, 4.0, 48


def linear(x):
    return torch.where(x <= 0.04045, x / 12.92, ((x.clamp_min(0) + 0.055) / 1.055) ** 2.4)


def srgb(x):
    x = x.clamp(0, 1)
    return torch.where(x <= 0.0031308, x * 12.92, 1.055 * x.clamp_min(1e-9) ** (1 / 2.4) - 0.055)


# ------------------------------------------------------------------------------------------------ geometry
class Spline:
    """Smoothed thin-plate spline from points [n,2] to shifts [n,2]; also gives the Jacobian."""

    def __init__(self, pts, shift, smooth=0.0):
        self.c, self.s = pts.double().mean(0), pts.double().sub(pts.double().mean(0)).abs().max().clamp_min(1.0)
        self.p = (pts.double() - self.c) / self.s
        n = len(pts)
        P = torch.cat([torch.ones(n, 1, dtype=torch.float64), self.p], 1)
        A = torch.zeros(n + 3, n + 3, dtype=torch.float64)
        A[:n, :n] = self._u(torch.cdist(self.p, self.p).square()) + (smooth / float(self.s) ** 2 + 1e-9) * torch.eye(n, dtype=torch.float64)
        A[:n, n:], A[n:, :n] = P, P.T
        b = torch.cat([shift.double(), torch.zeros(3, 2, dtype=torch.float64)])
        w = torch.linalg.lstsq(A, b, driver="gelsd").solution
        self.w, self.a = w[:n], w[n:]

    @staticmethod
    def _u(r2):
        return 0.5 * r2 * r2.clamp_min(1e-300).log()

    def __call__(self, x, jac=False, chunk=1 << 24):
        """x [N,2] pixels -> shift [N,2], and d shift / d x [N,2,2] when asked."""
        F_, J_ = [], []
        step = max(1, chunk // max(1, len(self.p)))
        for a in range(0, len(x), step):
            y = (x[a:a + step].double() - self.c) / self.s
            d = y[:, None] - self.p[None]
            r2 = d.square().sum(-1)
            F_.append(self._u(r2) @ self.w + self.a[0] + y @ self.a[1:])
            if jac:
                g = d * (r2.clamp_min(1e-300).log() + 1)[..., None]                              # d/dy of r^2 log r
                J_.append((torch.einsum("nkj,ki->nij", g, self.w) + self.a[1:].T[None]) / self.s)
        return (torch.cat(F_), torch.cat(J_)) if jac else torch.cat(F_)


def invert(spline, q, steps=10):
    """psi(q) with psi + F(psi) = q by Newton's method. Returns (points [N,2], converged [N])."""
    x = q.double() - spline(q)
    for _ in range(steps):
        f, J = spline(x, jac=True)
        r = x + f - q
        if float(r.abs().max()) < 1e-4:
            break
        x = x - torch.linalg.solve(J + torch.eye(2, dtype=torch.float64), r.unsqueeze(-1)).squeeze(-1).clamp(-32, 32)
    return x, (x + spline(x) - q).norm(dim=1) < 0.05


def bilinear(img, p):
    """img [H,W,C], p [N,2] as x, y at pixel centres -> [N,C]; zero outside."""
    H, W, _ = img.shape
    g = torch.stack([2 * p[:, 0] / max(1, W - 1) - 1, 2 * p[:, 1] / max(1, H - 1) - 1], -1).to(img.dtype)
    return F.grid_sample(img.permute(2, 0, 1)[None], g[None, None], mode="bilinear", padding_mode="zeros", align_corners=True)[0, :, 0].T


def distance_inside(mask):
    """Distance of every pixel in the mask to the nearest one outside."""
    from scipy import ndimage
    return torch.from_numpy(ndimage.distance_transform_edt(mask.numpy())).float()


def fill(img, hole):
    """Background behind the foreground: img [H,W,3], hole bool [H,W]."""
    if not hole.any() or hole.all():
        return img.clone()
    try:
        import cv2
        import numpy as np
        out = cv2.inpaint((img.numpy() * 255).round().astype(np.uint8), hole.numpy().astype(np.uint8), 5, cv2.INPAINT_TELEA)
        return torch.where(hole[..., None], torch.from_numpy(out).float() / 255, img)
    except ImportError:
        pass
    known = (~hole).float()[None, None]
    levels = [(img.permute(2, 0, 1)[None] * known, known)]
    while min(levels[-1][0].shape[-2:]) > 1 and float(levels[-1][1].min()) == 0:
        c, w = (F.avg_pool2d(t, 2, ceil_mode=True, count_include_pad=False) for t in levels[-1])
        levels.append((c, w))
    c, w = levels[-1]
    est = c / w.clamp_min(1e-6)
    for c, w in reversed(levels[:-1]):
        up = F.interpolate(est, c.shape[-2:], mode="bilinear", align_corners=False)
        k = (w > 0).float()
        est = k * c / w.clamp_min(1e-6) + (1 - k) * up
    return torch.where(hole[..., None], est[0].permute(1, 2, 0), img)


# ------------------------------------------------------------------------------------------------ measurements
def footprints(pos, jac, H, W):
    """Rows of A: target pixels (index, weight) [M, 4 QUAD^2] under the deformed footprint, and which rows lie inside the picture."""
    t = (torch.arange(QUAD, dtype=torch.float64) + 0.5) / QUAD - 0.5
    xi = torch.stack(torch.meshgrid(t, t, indexing="ij"), -1).reshape(-1, 2)
    at = pos[:, None] + torch.einsum("nij,kj->nki", jac, xi)                                 # [M,K,2]
    lo = at.floor()
    fr = at - lo
    lo = lo.long()
    idx, wt = [], []
    ok = torch.ones(len(pos), dtype=torch.bool)
    for dx in (0, 1):
        for dy in (0, 1):
            w = (fr[..., 0] if dx else 1 - fr[..., 0]) * (fr[..., 1] if dy else 1 - fr[..., 1]) / QUAD ** 2
            x, y = lo[..., 0] + dx, lo[..., 1] + dy
            inside = (x >= 0) & (y >= 0) & (x < W) & (y < H)
            ok &= (inside | (w <= 1e-12)).all(-1)
            idx.append(torch.where(inside, y * W + x, 0))
            wt.append(torch.where(inside, w, 0.0))
    return torch.cat(idx, 1), torch.cat(wt, 1), ok


def csr(rows, cols, vals, shape):
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                                          # PyTorch calls its CSR support beta
        return torch.sparse_coo_tensor(torch.stack([rows, cols]), vals.float(), shape).coalesce().to_sparse_csr()


class Fit:
    """P(x): the picture closest to x whose footprint averages agree with the source, inside the layer bounds."""

    def __init__(self, A, At, y, lo, hi, steps=1024, tol=2e-5):
        self.A, self.At, self.y, self.lo, self.hi, self.steps, self.tol = A, At, y, lo, hi, steps, tol
        self.w = (RHO / SIGMA) ** 2
        n = At.shape[0]
        one = torch.ones(n, 1, device=y.device)
        col = torch.matmul(At, torch.matmul(A, one)).max() if A.shape[0] else torch.zeros(())
        self.L = 1.0 + self.w * float(col)                                       # A'A has no negative entries: its largest row sum bounds it
        self.used = 0

    def to(self, dev):
        if dev.type != "cuda":
            dev = torch.device("cpu")                                            # sparse products are only dependable on these two
        if self.y.device != dev:
            for k in ("A", "At", "y", "lo", "hi"):
                setattr(self, k, getattr(self, k).to(dev))
        return self

    def __call__(self, x):
        """x [N,3] on the free pixels, linear light."""
        if not self.A.shape[0]:
            return torch.minimum(torch.maximum(x, self.lo), self.hi)
        dev, x = x.device, x.to(self.y.device).float()
        z = torch.minimum(torch.maximum(x, self.lo), self.hi)
        prev, yk, r = z, z, math.sqrt(self.L)
        beta = (r - 1) / (r + 1)                                                 # the problem is 1-strongly convex
        for i in range(self.steps):
            g = (yk - x) + self.w * torch.matmul(self.At, torch.matmul(self.A, yk) - self.y)
            z = torch.minimum(torch.maximum(yk - g / self.L, self.lo), self.hi)
            yk = z + beta * (z - prev)
            move = float((z - prev).abs().max()) if i % 8 == 7 else 1.0
            prev = z
            if move < self.tol:
                break
        self.used = i + 1
        return z.to(dev)


def _taps(k, level):
    """Response of the dilated kernel [1,4,6,4,1]/16 at frequency k."""
    w = 2 * math.pi * k * 2 ** level
    return (6 + 8 * torch.cos(w) + 2 * torch.cos(2 * w)) / 16


def band_grid(l):
    """64 frequencies of band l (l = BANDS: the rest) and their weights."""
    top = min(0.5, 0.75 / 2 ** l)
    t = ((torch.arange(GRID) + 0.5) / GRID * 2 - 1) * top
    k = torch.stack(torch.meshgrid(t, t, indexing="ij"), -1).reshape(-1, 2)
    low = lambda j: _taps(k[:, 0], j) * _taps(k[:, 1], j)
    r = torch.ones(len(k))
    for j in range(l):
        r = r * low(j)
    if l < BANDS:
        r = r * (1 - low(l))
    return k, r.square() / r.square().sum()


def admission(A, At, xy):
    """Band maps [BANDS + 1, N]: how little the measurements say about that band at each target pixel."""
    out = []
    for l in range(BANDS + 1):
        k, w = band_grid(l)
        e = []
        for part in k.to(xy).split(16):
            ph = 2 * math.pi * xy @ part.T
            h2 = torch.matmul(A, ph.cos()).square() + torch.matmul(A, ph.sin()).square()
            e.append(torch.matmul(At, h2) / SIGMA ** 2)
        out.append((w.to(xy) / (1 + RHO ** 2 * torch.cat(e, 1))).sum(1))
    return torch.stack(out)


def bands(img):
    """Undecimated pyramid of [H,W,3]: BANDS detail layers and the rest, all full size; they sum to img."""
    x = img.permute(2, 0, 1)[None]
    h = torch.tensor([1.0, 4.0, 6.0, 4.0, 1.0], device=img.device) / 16
    out = []
    for l in range(BANDS):
        d = 2 ** l
        p = F.pad(x, (2 * d,) * 4, mode="replicate")
        c = x.shape[1]
        y = F.conv2d(p, h.view(1, 1, 1, 5).expand(c, 1, 1, 5), dilation=(1, d), groups=c)
        y = F.conv2d(y, h.view(1, 1, 5, 1).expand(c, 1, 5, 1), dilation=(d, 1), groups=c)
        out.append((x - y)[0].permute(1, 2, 0))
        x = y
    return out + [x[0].permute(1, 2, 0)]


# ------------------------------------------------------------------------------------------------ plan
def zone(h, d, H, W, reach):
    """Pixels within `reach` of any drawn move."""
    yy, xx = torch.meshgrid(torch.arange(H), torch.arange(W), indexing="ij")
    p = torch.stack([xx, yy], -1).double()
    best = torch.full((H, W), 1e9, dtype=torch.float64)
    for a, v in zip(h, d):
        t = (((p - a) @ v) / v.square().sum().clamp_min(1e-9)).clamp(0, 1)
        best = torch.minimum(best, (p - a - t[..., None] * v).norm(dim=-1))
    return best <= reach


def window(region, H, W, multiple=16):
    """Crop around the region with a margin, sides divisible by `multiple`: (x, y, w, h)."""
    ys, xs = region.any(1).nonzero()[:, 0], region.any(0).nonzero()[:, 0]
    out = []
    for lo, hi, size in ((int(xs[0]), int(xs[-1]) + 1, W), (int(ys[0]), int(ys[-1]) + 1, H)):
        a, b = max(0, lo - MARGIN), min(size, hi + MARGIN)
        n = min(-(-(b - a) // multiple) * multiple, size // multiple * multiple)
        a = max(0, min((a + b - n) // 2, size - n))
        out.append((a, n))
    return out[0][0], out[1][0], out[0][1], out[1][1]


def make_plan(image, h, d, foreground=None, region=None, background=None, smooth=0.0, enlarge=0, megapixels=1.6):
    """image [H,W,3]; h, d [n,2] pixels: where each move starts and how far it goes (0 = stays)."""
    image = image[..., :3].float().cpu()
    H, W, _ = image.shape
    h, d = torch.as_tensor(h).double(), torch.as_tensor(d).double()
    if min(H, W) < 32:
        raise ValueError("OGFlow Warp: the picture is too small.")
    if float(d.norm(dim=1).max()) < 0.25:
        raise ValueError("OGFlow Warp: draw at least one move.")
    far = float(d.norm(dim=1).max())
    moving = d.norm(dim=1) > 0
    R = zone(h[moving], d[moving], H, W, max(48.0, 4 * far)) if region is None else region.cpu() > 0.5
    if not R.any():
        raise ValueError("OGFlow Warp: the edit region is empty.")
    x0, y0, w, hh = window(R, H, W)
    cut = lambda t: t[y0:y0 + hh, x0:x0 + w]
    if float(R.sum() - cut(R).sum()) > 0:
        keep = torch.zeros_like(R)
        cut(keep)[:] = cut(R)
        R = keep
    # points that stay: the border of the region and a ring around it
    ring = R & (distance_inside(F.pad(R.float(), (1,) * 4).bool())[1:-1, 1:-1] <= 1)
    pts = ring.nonzero().flip(-1).double()
    pts = pts[::max(1, len(pts) // 160)]
    rim = torch.tensor([[x0 + a * (w - 1), y0 + b * (hh - 1)] for a in (0, .25, .5, .75, 1) for b in (0, .25, .5, .75, 1) if a in (0, 1) or b in (0, 1)], dtype=torch.float64)
    rim = rim[~R[rim[:, 1].round().long(), rim[:, 0].round().long()]]
    still = torch.cat([pts, rim])
    if len(still):
        still = still[torch.cdist(still, h[moving]).min(1).values > max(4.0, 1.5 * far)]            # a move may start at the region's edge
    ctrl, shift = torch.cat([h, still]), torch.cat([d, torch.zeros_like(still)])
    cell, inv = torch.unique((ctrl * 2).round().long(), dim=0, return_inverse=True)                 # merge what falls into one half-pixel cell
    n = torch.zeros(len(cell), dtype=torch.float64).index_add_(0, inv, torch.ones(len(ctrl), dtype=torch.float64))[:, None]
    ctrl, shift = (torch.zeros(len(cell), 2, dtype=torch.float64).index_add_(0, inv, t) / n for t in (ctrl, shift))
    tps = Spline(ctrl, shift, smooth)
    # the window from here on
    yy, xx = torch.meshgrid(torch.arange(hh), torch.arange(w), indexing="ij")
    grid = torch.stack([xx, yy], -1).reshape(-1, 2).double()
    off = torch.tensor([x0, y0], dtype=torch.float64)
    Rw, src = cut(R).clone(), cut(image).clone()
    a_s = torch.ones(hh, w) if foreground is None else cut(foreground.float().cpu()).clone().clamp(0, 1)
    shift_, J = tps(grid + off, jac=True)
    J = J + torch.eye(2, dtype=torch.float64)
    phi = grid + shift_
    det = torch.linalg.det(J)
    solid = (a_s.flatten() > LAYER) & Rw.flatten()
    if solid.any() and float(det[solid].min()) <= 0:
        raise ValueError(f"OGFlow Warp: the drawn moves fold the surface over itself (smallest area factor {float(det[solid].min()):.2f}). Make them shorter, spread them "
                         "over more points, enlarge the edit region or raise smoothing.")
    if foreground is None:
        bg = src.clone()
    elif background is not None:
        bg = cut(background[..., :3].float().cpu()).clone()
    else:
        hole = F.max_pool2d((a_s > LAYER).float()[None, None], 5, 1, 2)[0, 0] > 0
        bg = fill(src, hole)
        bg = torch.where((a_s <= LAYER)[..., None], src, bg)
    Xs, Xc = linear(src), linear(bg)
    inside = Rw.flatten().nonzero()[:, 0]
    a_t = a_s.flatten().clone()
    q = grid[inside]
    psi, done = invert(tps, q + off)
    psi = psi - off
    done &= (psi[:, 0] >= 0) & (psi[:, 1] >= 0) & (psi[:, 0] <= w - 1) & (psi[:, 1] <= hh - 1)
    al = bilinear(a_s[..., None], psi)[:, 0] * done
    if foreground is None:
        al = done.float()
    fw = (bilinear(a_s[..., None] * Xs, psi) / bilinear(a_s[..., None], psi).clamp_min(1e-6)).clamp(0, 1)
    a_t[inside] = al.clamp(0, 1)
    Xw = Xs.reshape(-1, 3).clone()
    Xw[inside] = al[:, None] * fw + (1 - al[:, None]) * Xc.reshape(-1, 3)[inside]
    lo, hi = Xs.reshape(-1, 3).clone(), Xs.reshape(-1, 3).clone()
    lo[inside] = (1 - al[:, None]) * Xc.reshape(-1, 3)[inside]
    hi[inside] = lo[inside] + al[:, None]
    # measurements
    layer = lambda a: torch.where(a <= LAYER, 0, torch.where(a >= 1 - LAYER, 1, 2))
    ls, lt = layer(a_s.flatten()), layer(a_t)
    fg = ls == 1
    pos = torch.where(fg[:, None], phi, grid)
    jac = torch.where(fg[:, None, None], J, torch.eye(2, dtype=torch.float64))
    free = Rw.flatten() & (a_t > 0)
    near = F.max_pool2d(free.view(1, 1, hh, w).float(), 5, 1, 2).flatten() > 0                      # rows that can touch a free pixel
    at = pos.round().long()
    hit = (at[:, 0] >= 0) & (at[:, 1] >= 0) & (at[:, 0] < w) & (at[:, 1] < hh)
    cand = ((ls != 2) & (det > 0) & hit).nonzero()[:, 0]
    wide = jac[cand].abs().sum(-1).amax(-1) > 3
    cand = cand[near[at[cand, 1] * w + at[cand, 0]] | wide]
    idx, wt, ok = footprints(pos[cand], jac[cand], hh, w)
    ok &= ((lt[idx] == ls[cand][:, None]) | (wt <= 1e-12)).all(1) & ((free[idx] & (wt > 1e-12)).any(1))
    cand, idx, wt = cand[ok], idx[ok], wt[ok]
    num = torch.full((hh * w,), -1, dtype=torch.long)
    fi = free.nonzero()[:, 0]
    num[fi] = torch.arange(len(fi))
    rows = torch.arange(len(cand))[:, None].expand_as(idx)
    use = (wt > 1e-12) & free[idx]
    A = csr(rows[use], num[idx[use]], wt[use], (len(cand), len(fi)))
    At = csr(num[idx[use]], rows[use], wt[use], (len(fi), len(cand)))
    fixed = ((wt * ~free[idx])[..., None].float() * Xw[idx]).sum(1)                                 # what the untouched pixels contribute
    y = Xs.reshape(-1, 3)[cand] - fixed
    kappa = torch.matmul(At, torch.ones(len(cand), 1))[:, 0] if len(cand) else torch.zeros(len(fi))
    a = admission(A, At, grid[fi].float()) if len(cand) else torch.ones(BANDS + 1, len(fi))
    gate = a_t[fi] * (distance_inside(F.pad(Rw.float(), (1,) * 4).bool())[1:-1, 1:-1].flatten()[fi] / TAPER).clamp(0, 1)
    if (x0, y0) == (0, 0) and (w, hh) == (W, H) and Rw.all():
        gate = a_t[fi]                                                                              # everything is editable: no border to fade at
    maps = torch.zeros(BANDS + 1, hh * w)
    maps[:, fi] = a * gate
    freedom = torch.zeros(hh * w)
    freedom[fi] = torch.maximum(1 - kappa.clamp(max=1), a.max(0).values) * gate
    s = int(enlarge)
    if s <= 0:
        s = next((k for k in (3, 2) if w * hh * k * k <= megapixels * 1e6), 1)
    reach = float(shift_[solid].norm(dim=1).max()) if solid.any() else 0.0
    plan = {"image": image, "box": (x0, y0, w, hh), "scale": s, "region": Rw, "free": fi, "anchor": srgb(Xw).view(hh, w, 3), "fixed": Xw, "maps": maps.view(-1, hh, w),
            "freedom": freedom.view(hh, w), "fit": Fit(A, At, y, lo[fi], hi[fi]), "alpha": a_t.view(hh, w)}
    plan["report"] = (f"Longest move drawn {far:.1f} px, reached {reach:.1f} px. Smallest area factor {float(det[solid].min()) if solid.any() else 1:.2f}. "
                      f"{len(cand)} source pixels fix {len(fi)} free ones. Crop {w}x{hh} at {x0},{y0}, enlarged {s} times to {w * s}x{hh * s}.")
    return plan


def up(plan, img):
    """Window picture [H,W,3] -> enlarged crop [1,sH,sW,3]."""
    s = plan["scale"]
    if s == 1:
        return img[None]
    return F.interpolate(img.permute(2, 0, 1)[None], scale_factor=s, mode="bicubic", align_corners=False).clamp(0, 1).permute(0, 2, 3, 1)


def down(plan, img):
    """Decoded crop [...,sH,sW,3] -> window picture [H,W,3]."""
    _, _, w, h = plan["box"]
    x = img.reshape(-1, *img.shape[-3:])[:1, ..., :3].permute(0, 3, 1, 2).float()
    return F.adaptive_avg_pool2d(x, (h, w))[0].permute(1, 2, 0)


def fit(plan, img):
    """P on a window picture in sRGB; pixels that aren't free take their fixed colour."""
    dev = img.device
    f = plan["fit"].to(comfy.model_management.get_torch_device())
    out = plan["fixed"].to(dev).clone()
    fi = plan["free"].to(dev)
    out[fi] = f(linear(img.clamp(0, 1)).reshape(-1, 3)[fi]).to(dev)
    return srgb(out).view(img.shape)


def finish(plan, picture):
    """Final mix, fit and paste: decoded crop -> whole picture [H,W,3]."""
    gen = down(plan, picture.cpu())
    mix = torch.zeros_like(gen)
    for a, bw, bg in zip(plan["maps"], bands(plan["anchor"]), bands(gen)):
        mix += (1 - a[..., None]) * bw + a[..., None] * bg
    done = fit(plan, mix.clamp(0, 1))
    x, y, w, h = plan["box"]
    out = plan["image"].clone()
    part = out[y:y + h, x:x + w]
    part[plan["region"]] = done[plan["region"]]
    return out


# ------------------------------------------------------------------------------------------------ sampler
class OGFlowSampler(comfy.samplers.Sampler):
    def __init__(self, plan, vae, fit_every=1):
        self.plan, self.vae, self.fit_every = plan, vae, max(0, int(fit_every))

    def refit(self, guider, z0):
        """Decode, fit to the source, encode: one latent [1,...]."""
        inner = guider.inner_model
        img = down(self.plan, self.vae.decode(inner.process_latent_out(z0.float())))
        lat = self.vae.encode(up(self.plan, fit(self.plan, img)))
        return inner.process_latent_in(lat.reshape(z0.shape).to(z0.device, torch.float32))

    def sample(self, model_wrap, sigmas, extra_args, callback, noise, latent_image=None, denoise_mask=None, disable_pbar=False):
        import comfy.model_sampling
        if latent_image is None or latent_image.ndim not in (4, 5) or latent_image.ndim == 5 and latent_image.shape[2] != 1:     # audio-video latents arrive packed flat
            raise ValueError("OGFlow Sampler works on one still picture. Use the latent from OGFlow Warp with an image model.")
        if not isinstance(model_wrap.inner_model.model_sampling, comfy.model_sampling.CONST):
            raise ValueError("OGFlow Sampler needs a flow-matching model (FLUX, Qwen-Image, SD3, Krea and similar).")
        _, _, w, h = self.plan["box"]
        s = self.plan["scale"]
        size = latent_image.shape[-2:]
        if abs(size[0] * w - size[1] * h) > max(w, h) or not torch.any(latent_image != 0):
            raise ValueError("OGFlow Sampler: connect the latent from OGFlow Warp (same plan) to the sampler node.")
        big = F.interpolate(self.plan["freedom"][None, None], scale_factor=s, mode="nearest")
        due = F.adaptive_avg_pool2d(big, size)[0, 0].to(latent_image.device)
        anchor, eps = latent_image.float(), noise.float()
        ms = model_wrap.inner_model.model_sampling
        renoise = lambda sig: ms.noise_scaling(sig, eps, anchor, False)                              # the warped picture at noise level sig
        z = renoise(sigmas[0])
        n = len(sigmas) - 1
        ones = z.new_ones([z.shape[0]])
        for i in range(n):
            t, u = float(sigmas[i]), float(sigmas[i + 1])
            z0 = model_wrap(z, sigmas[i] * ones, **extra_args).float()
            v = (z - z0) / t
            nxt = z + (u - t) * v
            free = due > u
            if self.fit_every and free.any() and (i == n - 1 or (i + 1) % self.fit_every == 0):
                with torch.no_grad():
                    clean = torch.cat([self.refit(model_wrap, z0[b:b + 1]) for b in range(len(z0))]).to(z)
                comfy.model_management.throw_exception_if_processing_interrupted()
                patcher = getattr(model_wrap, "model_patcher", None)
                if patcher is not None and i < n - 1:
                    comfy.model_management.load_models_gpu([patcher])                      # the VAE may have pushed it off the card
                nxt = nxt + (1 - u) * (clean - z0)
            z = torch.where(free, nxt, renoise(sigmas[i + 1]))
            if callback is not None:
                callback(i, z0, z, n)
        return ms.inverse_noise_scaling(sigmas[-1], z)
