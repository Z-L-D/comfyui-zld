# splat_fit.py
#
# Training-free tools for Gaussian splats from pictures with depth. No optimiser loop, no networks:
#
#   from_geometry   one flat splat per picture cell, laid along the surface the depth describes
#   fence           SelfFence (arXiv 2612.38340, MIT): drop depth that is seen too sideways or whose two normals disagree;
#                   both limits are median + 2 standard deviations of that very picture, 80 degrees where that exceeds 90
#   solve_colors    VCSplat's colour solver (arXiv 2612.38456): with the geometry fixed, a picture is a linear function of the colours, so they
#                   come from  (W'W + L I) c = W'y + L c0,  L scaled by the mean diagonal of W'W, by conjugate gradients.
#                   One colour set per phase over one shared geometry is 4D-CTBakeGS's idea (arXiv 2612.38326) without the CT part
#   detail_layer    Painter's GS (arXiv 2612.37777): a second set of splats for what the first leaves over, placed on the splats with the largest
#                   error E_i = sum w_i e, colours between -0.5 and 0.5, rendered on its own and added in the picture.
#                   Boundary weighting p = E (1 + 7 b) and finer splats there (x 0.6) from SPAR-GS (arXiv 2612.38330)
#   photo_detail    GoForward's query-time step (arXiv 2612.38685): I = A + M w (J - A), J = the nearest photos moved into the view,
#                   M = where two photos agree
#   anchor_views    ZPressor++'s view choice (arXiv 2612.38455): how many views a capture is worth (exp of the spectral entropy of a similarity
#                   matrix) and which ones cover it (greedy, start at the most central)
#
# The papers train their geometry (VCSplat, GoForward, ZPressor++) or optimise every splat for minutes (Painter's GS, SPAR-GS). Here the
# geometry stays as given and only linear problems are solved, so gains are smaller than theirs.
#
# Rendering here is the original 3DGS rule: screen-space Gaussians (+0.3 pixels), sorted per pixel, blended front to back in
# the pictures' own colour space. ComfyUI's Render Splat blends in linear light and looks a little different at soft edges; `linear` solves for that.

import math

import torch
import torch.nn.functional as F

LOG = "[ZLD][Splats]"
C0 = 0.28209479177387814


# ------------------------------------------------------------------------------------------------------------ types

def unpack(splat, i=0):
    n = int(splat.counts[i]) if getattr(splat, "counts", None) is not None else splat.positions.shape[1]
    g = {"pos": splat.positions[i, :n], "scale": splat.scales[i, :n], "rot": splat.rotations[i, :n],
         "opacity": splat.opacities[i, :n].reshape(-1), "sh": splat.sh[i, :n]}
    return {k: v.float().cpu() for k, v in g.items()}


def pack(items):
    from comfy_api.latest import Types
    n = max(len(g["pos"]) for g in items)
    K = max(g["sh"].shape[1] for g in items)

    def st(f, fill=0.0):
        out = []
        for g in items:
            v = f(g).float().cpu()
            out.append(torch.cat([v, v.new_full((n - len(v), *v.shape[1:]), fill)]) if len(v) < n else v)
        return torch.stack(out)
    sh = lambda g: F.pad(g["sh"], (0, 0, 0, K - g["sh"].shape[1]))
    counts = None if all(len(g["pos"]) == n for g in items) else torch.tensor([len(g["pos"]) for g in items])
    return Types.SPLAT(st(lambda g: g["pos"]), st(lambda g: g["scale"]), st(lambda g: g["rot"]), st(lambda g: g["opacity"][:, None]), st(sh), counts)


def quat_mat(q):
    w, x, y, z = F.normalize(q, dim=-1).unbind(-1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y), 2 * (x * y + w * z), 1 - 2 * (x * x + z * z),
                        2 * (y * z - w * x), 2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).view(-1, 3, 3)


def mat_quat(m):
    """Rotation matrices -> wxyz, whichever of the four forms is best conditioned."""
    a = m.view(-1, 9)
    d0, d1, d2 = a[:, 0], a[:, 4], a[:, 8]
    q = torch.stack([torch.stack([1 + d0 + d1 + d2, a[:, 7] - a[:, 5], a[:, 2] - a[:, 6], a[:, 3] - a[:, 1]], -1),
                     torch.stack([a[:, 7] - a[:, 5], 1 + d0 - d1 - d2, a[:, 1] + a[:, 3], a[:, 2] + a[:, 6]], -1),
                     torch.stack([a[:, 2] - a[:, 6], a[:, 1] + a[:, 3], 1 - d0 + d1 - d2, a[:, 5] + a[:, 7]], -1),
                     torch.stack([a[:, 3] - a[:, 1], a[:, 2] + a[:, 6], a[:, 5] + a[:, 7], 1 - d0 - d1 + d2], -1)], 1)
    k = torch.stack([1 + d0 + d1 + d2, 1 + d0 - d1 - d2, 1 - d0 + d1 - d2, 1 - d0 - d1 + d2], 1).argmax(1)
    return F.normalize(q[torch.arange(len(a), device=a.device), k], dim=-1)


def sh_basis(d, degree):
    """Real spherical harmonics as 3DGS stores them: [N, (degree + 1)^2]."""
    x, y, z = d.unbind(-1)
    out = [torch.full_like(x, C0)]
    if degree >= 1:
        c = 0.4886025119029199
        out += [-c * y, c * z, -c * x]
    if degree >= 2:
        out += [1.0925484305920792 * x * y, -1.0925484305920792 * y * z, 0.31539156525252005 * (3 * z * z - 1), -1.0925484305920792 * x * z,
                0.5462742152960396 * (x * x - y * y)]
    if degree >= 3:
        out += [-0.5900435899266435 * y * (3 * x * x - y * y), 2.890611442640554 * x * y * z, -0.4570457994644658 * y * (5 * z * z - 1),
                0.3731763325901154 * z * (5 * z * z - 3), -0.4570457994644658 * x * (5 * z * z - 1), 1.445305721320277 * z * (x * x - y * y),
                -0.5900435899266435 * x * (x * x - 3 * y * y)]
    return torch.stack(out, -1)


def degree_of(K):
    return max(0, min(3, int(round(K ** 0.5)) - 1))


# ------------------------------------------------------------------------------------------------------------ rendering

class Trace:
    """Which splats every pixel of a view sees and how much of each: pixel, splat, weight triples, nearest first."""

    def __init__(self, g, K, w2c, W, H, device="cpu", limit=1e-4, max_radius=None):
        self.W, self.H = W, H
        pos, sc, q, op = (g[k].to(device) for k in ("pos", "scale", "rot", "opacity"))
        w2c, K = w2c.to(device).float(), K.to(device).float()
        R, t = w2c[:3, :3], w2c[:3, 3]
        c = pos @ R.T + t
        keep = torch.nonzero((c[:, 2] > 1e-3) & (op > 1 / 255))[:, 0]
        c, z = c[keep], c[keep, 2]
        fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
        M = R[None] @ quat_mat(q[keep]) * sc[keep][:, None, :]
        J = torch.zeros(len(keep), 2, 3, device=device)
        J[:, 0, 0], J[:, 0, 2] = fx / z, -fx * c[:, 0] / z ** 2
        J[:, 1, 1], J[:, 1, 2] = fy / z, -fy * c[:, 1] / z ** 2
        JM = J @ M
        S = JM @ JM.transpose(1, 2)
        a, b, d = S[:, 0, 0] + 0.3, S[:, 0, 1], S[:, 1, 1] + 0.3
        det = (a * d - b * b).clamp_min(1e-9)
        u, v = fx * c[:, 0] / z + cx, fy * c[:, 1] / z + cy                       # pixel i is centred at coordinate i, as in parse_geometry
        cap = max_radius or max(W, H)
        rx, ry = (3 * a.sqrt()).clamp(max=cap), (3 * d.sqrt()).clamp(max=cap)
        x0, x1 = (u - rx).ceil().clamp(0, W).long(), (u + rx).floor().clamp(-1, W - 1).long() + 1
        y0, y1 = (v - ry).ceil().clamp(0, H).long(), (v + ry).floor().clamp(-1, H - 1).long() + 1
        nx, ny = (x1 - x0).clamp_min(0), (y1 - y0).clamp_min(0)
        n = nx * ny
        P, S_, A = [], [], []
        order = torch.argsort(z, stable=True)
        rank = torch.empty_like(order)
        rank[order] = torch.arange(len(order), device=device)
        # fragments in chunks of about 8 million
        idx = torch.nonzero(n > 0)[:, 0]
        cs = n[idx].cumsum(0)
        chunk = 8_000_000
        cuts = torch.searchsorted(cs, torch.arange(chunk, int(cs[-1]) + chunk, chunk, device=device), right=False).tolist() if len(idx) else []
        lo = 0
        for hi in cuts:
            hi = min(hi + 1, len(idx))
            if hi <= lo:
                continue
            i = idx[lo:hi]
            lo = hi
            m = n[i]
            s = torch.repeat_interleave(i, m)
            k = torch.arange(len(s), device=device) - torch.repeat_interleave(m.cumsum(0) - m, m)
            x, y = x0[s] + k % nx[s], y0[s] + torch.div(k, nx[s], rounding_mode="floor")
            dx, dy = x - u[s], y - v[s]
            al = op[keep][s] * torch.exp(-0.5 * (d[s] * dx * dx - 2 * b[s] * dx * dy + a[s] * dy * dy) / det[s])
            ok = al > 1 / 255
            P.append((y * W + x)[ok])
            S_.append(s[ok])
            A.append(al[ok].clamp(max=0.999))
        empty = torch.zeros(0, dtype=torch.long, device=device)
        p, s, al = (torch.cat(P), torch.cat(S_), torch.cat(A)) if P else (empty, empty, empty.float())
        o = torch.argsort(p * max(1, len(keep)) + rank[s])
        p, s, al = p[o], s[o], al[o]
        lt = torch.log1p(-al.double())
        cum = lt.cumsum(0) - lt                                                 # light left before each fragment, all pixels in one run
        if len(p):
            first = torch.ones(len(p), dtype=torch.bool, device=device)
            first[1:] = p[1:] != p[:-1]
            start = torch.nonzero(first)[:, 0]
            base = torch.repeat_interleave(cum[start], torch.diff(torch.cat([start, start.new_tensor([len(p)])])))
            w = (torch.exp(cum - base) * al).float()
        else:
            w = al
        ok = w > limit
        self.p, self.s, self.w = p[ok], keep[s[ok]], w[ok]
        self.z = c[:, 2]
        zall = torch.zeros(len(pos), device=device)
        zall[keep] = z
        self.zall = zall
        eye = -(R.T @ t)
        self.dirs = F.normalize(pos - eye, dim=-1)
        self.device = device

    def gather(self, val):
        """Per-splat values [N, C] -> picture [H * W, C]"""
        return torch.zeros(self.H * self.W, val.shape[1], device=self.device).index_add_(0, self.p, val[self.s] * self.w[:, None])

    def scatter(self, img, N):
        """Transpose of gather."""
        return torch.zeros(N, img.shape[1], device=self.device).index_add_(0, self.s, img[self.p] * self.w[:, None])

    def alpha(self):
        return torch.zeros(self.H * self.W, device=self.device).index_add_(0, self.p, self.w)

    def depth(self):
        a = self.alpha()
        return self.gather(self.zall[:, None])[:, 0] / a.clamp_min(1e-6), a


def colors_at(g, tr, offset=0.5):
    B = sh_basis(tr.dirs, degree_of(g["sh"].shape[1]))
    return (g["sh"].to(tr.device)[:, :B.shape[1]] * B[..., None]).sum(1) + offset


def to_linear(x):
    return torch.where(x <= 0.04045, x / 12.92, ((x.clamp_min(0) + 0.055) / 1.055) ** 2.4)


def to_srgb(x):
    x = x.clamp_min(0)
    return torch.where(x <= 0.0031308, x * 12.92, 1.055 * x.clamp_min(1e-9) ** (1 / 2.4) - 0.055)


def render(g, K, w2c, W, H, bg=0.0, layer=None, device="cpu", linear=False):
    """-> image [H,W,3], depth [H,W] (0 = nothing), alpha [H,W]"""
    tr = Trace(g, K, w2c, W, H, device)
    c = colors_at(g, tr).clamp_min(0)
    d, a = tr.depth()
    im = tr.gather(to_linear(c) if linear else c) + (1 - a)[:, None] * (to_linear(torch.tensor(float(bg))) if linear else bg)
    im = to_srgb(im) if linear else im
    if layer is not None:
        t2 = Trace(layer, K, w2c, W, H, device)
        im = im + t2.gather(colors_at(layer, t2, 0.0).clamp(-0.5, 0.5))
    return im.view(H, W, 3), torch.where(a > 0.5, d, torch.zeros_like(d)).view(H, W), a.view(H, W)


# ------------------------------------------------------------------------------------------------------------ geometry

def depth_normals(depth, K):
    """Camera-space points and normals from central differences; border pixels have none."""
    H, W = depth.shape
    y, x = torch.meshgrid(torch.arange(H, dtype=torch.float32), torch.arange(W, dtype=torch.float32), indexing="ij")
    ray = torch.stack([(x - K[0, 2]) / K[0, 0], (y - K[1, 2]) / K[1, 1], torch.ones_like(x)], -1)
    P = ray * depth[..., None]
    n = torch.zeros(H, W, 3)
    dx, dy = P[1:-1, 2:] - P[1:-1, :-2], P[2:, 1:-1] - P[:-2, 1:-1]
    n[1:-1, 1:-1] = F.normalize(torch.linalg.cross(dx, dy), dim=-1)
    ok = depth > 0
    good = torch.zeros(H, W, dtype=torch.bool)
    good[1:-1, 1:-1] = ok[1:-1, 1:-1] & ok[1:-1, 2:] & ok[1:-1, :-2] & ok[2:, 1:-1] & ok[:-2, 1:-1]
    n = torch.where((n * ray).sum(-1, keepdim=True) > 0, -n, n)                     # toward the camera
    return P, ray, n, good & (n.norm(dim=-1) > 0.5)


def fence(depth, K, normals=None, k=2.0, cap=80.0, min_valid=100):
    """Keep mask [H, W] and the two limits in degrees. normals: a second opinion [H,W,3], camera space, any sign."""
    _, ray, nd, ok = depth_normals(depth, K)
    ang = lambda a, b: torch.acos((F.normalize(a, dim=-1) * F.normalize(b, dim=-1)).sum(-1).abs().clamp(0, 1))
    deg = math.degrees

    def limit(a, m):
        v = a[m]
        return float("inf") if v.numel() < min_valid else float(v.median() + k * (v.std() + 1e-8))
    a = ang(ray, nd)
    t = limit(a, ok)
    if t > math.pi / 2:
        t = math.radians(cap)
    keep = ok & (a <= t)
    tn = float("inf")
    if normals is not None:
        b = ang(normals, nd)
        tn = limit(b, keep)
        keep = keep & (b <= tn)
    return keep, deg(t), deg(tn) if math.isfinite(tn) else 180.0


def smooth_normals(depth, K, size=5):
    """Normals of a locally averaged surface: stands in for a renderer's own normals when no other source exists."""
    inv = torch.where(depth > 0, 1 / depth.clamp_min(1e-6), torch.zeros_like(depth))[None, None]
    m = (depth > 0).float()[None, None]
    a = F.avg_pool2d(inv, size, 1, size // 2) / F.avg_pool2d(m, size, 1, size // 2).clamp_min(1e-6)
    return depth_normals(torch.where(depth > 0, 1 / a[0, 0].clamp_min(1e-9), torch.zeros_like(depth)), K)[2]


def from_geometry(images, depth, K, w2c, keep=None, stride=2, size=1.0, flat=0.1, opacity=0.95, merge=0.0):
    """Splats on the surfaces a set of depth maps describes."""
    out = []
    for i in range(depth.shape[0]):
        d = depth[i]
        P, ray, n, ok = depth_normals(d, K[i])
        if keep is not None:
            ok = ok & (keep[i] > 0.5)
        o = stride // 2
        sel = torch.zeros_like(ok)
        sel[o::stride, o::stride] = True
        sel &= ok & torch.isfinite(d)
        if not bool(sel.any()):
            continue
        p, nn, r, z = P[sel], n[sel], F.normalize(ray[sel], dim=-1), d[sel]
        up = torch.tensor([0.0, 1.0, 0.0]).expand_as(nn)
        alt = torch.tensor([1.0, 0.0, 0.0]).expand_as(nn)
        # first axis along the slope, second across it: the slanted direction is stretched by 1 / cos
        t2 = torch.linalg.cross(nn, r)
        t2 = torch.where(t2.norm(dim=-1, keepdim=True) > 1e-3, t2, torch.linalg.cross(nn, torch.where((nn * up).sum(-1, keepdim=True).abs() < 0.9, up, alt)))
        t2 = F.normalize(t2, dim=-1)
        t1 = torch.linalg.cross(t2, nn)
        cosv = (nn * r).sum(-1).abs().clamp_min(0.15)
        s = size * 0.6 * stride * z / float(K[i][0, 0])
        R = torch.stack([t1, t2, nn], -1)
        c2w = torch.linalg.inv(w2c[i].float())
        out.append({"pos": p @ c2w[:3, :3].T + c2w[:3, 3], "scale": torch.stack([s / cosv, s, s * flat], -1), "rot": mat_quat(c2w[:3, :3][None] @ R),
                    "opacity": torch.full((len(p),), float(opacity)), "sh": ((images[i, ..., :3][sel] - 0.5) / C0)[:, None]})
    if not out:
        raise ValueError(f"{LOG} no valid depth left to place splats on.")
    g = {k: torch.cat([o[k] for o in out]) for k in out[0]}
    if merge > 0 and len(out) > 1:                                               # one splat per small cube, the finest one wins
        med = g["scale"][:, 1].median()
        key = torch.floor(g["pos"] / (float(med) * merge * 2)).long()
        _, inv = torch.unique(key, dim=0, return_inverse=True)
        o = torch.argsort(g["scale"][:, 1], stable=True)
        o = o[torch.argsort(inv[o], stable=True)]
        ks = inv[o]
        first = torch.ones(len(o), dtype=torch.bool)
        first[1:] = ks[1:] != ks[:-1]
        g = {k: v[o[first]] for k, v in g.items()}
    return g


# ------------------------------------------------------------------------------------------------------------ colours

def _cg(A, b, x, diag, iters):
    r = b - A(x)
    zz = r / diag
    p = zz.clone()
    rz = (r * zz).sum()
    if float(rz) < 1e-20:
        return x
    for _ in range(iters):
        q = A(p)
        a = rz / (p * q).sum().clamp_min(1e-20)
        x = x + a * p
        r = r - a * q
        zz = r / diag
        new = (r * zz).sum()
        if float(new) < 1e-10 * float(b.pow(2).sum().clamp_min(1e-20)):
            break
        p = zz + new / rz * p
        rz = new
    return x


def _views(images, Ks, w2cs, max_side):
    H, W = images.shape[1:3]
    s = min(1.0, max_side / max(H, W)) if max_side else 1.0
    if s < 1:
        h, w = max(8, round(H * s)), max(8, round(W * s))
        im = F.interpolate(images[..., :3].permute(0, 3, 1, 2).float(), size=(h, w), mode="area").permute(0, 2, 3, 1)
        Ks = Ks.clone()
        Ks[:, 0, 2], Ks[:, 1, 2] = (Ks[:, 0, 2] + 0.5) * w / W - 0.5, (Ks[:, 1, 2] + 0.5) * h / H - 0.5
        Ks[:, 0, 0], Ks[:, 1, 1] = Ks[:, 0, 0] * w / W, Ks[:, 1, 1] * h / H
        return im, Ks, w, h
    return images[..., :3].float(), Ks, W, H


def psnr(e2):
    return -10 * math.log10(max(float(e2), 1e-12))


def fit_linear(g, traces, targets, masks, prior, degree, lam, iters, device):
    """min sum |W c - y|^2 + L |c - prior|^2 over SH coefficients [N, K, 3]."""
    N, K = len(g["pos"]), (degree + 1) ** 2
    Bs = [sh_basis(t.dirs, degree) for t in traces]

    def fwd(t, B, x):
        return t.gather((x * B[..., None]).sum(1))

    def bwd(t, B, y):
        return t.scatter(y, N)[:, None] * B[..., None]
    diag = torch.zeros(N, K, device=device)
    b = torch.zeros(N, K, 3, device=device)
    for t, B, y, m in zip(traces, Bs, targets, masks):
        diag += torch.zeros(N, device=device).index_add_(0, t.s, t.w ** 2 * m[t.p])[:, None] * B ** 2
        b += bwd(t, B, y * m[:, None])
    seen = diag[:, 0] > 0
    L = lam * float(diag[seen].mean()) if bool(seen.any()) else 1.0
    L = max(L, 1e-8)

    def A(x):
        out = L * x
        for t, B, m in zip(traces, Bs, masks):
            out = out + bwd(t, B, fwd(t, B, x) * m[:, None])
        return out
    return _cg(A, b + L * prior, prior.clone(), (diag + L)[..., None], iters)


def solve_colors(g, images, Ks, w2cs, mask=None, lam=0.1, degree=0, iters=16, max_side=640, linear=False, phases=1, device="cpu"):
    """-> list of splat sets (one per phase), report lines"""
    im, Ks, W, H = _views(images, Ks, w2cs, max_side)
    n = im.shape[0]
    if mask is not None:
        mask = F.interpolate(mask[:, None].float(), size=(H, W), mode="area")[:, 0]
        mask = mask.expand(n, -1, -1) if mask.shape[0] == 1 else mask
    f = to_linear if linear else (lambda x: x)
    off = 0.0 if linear else 0.5
    base = g["sh"].to(device)
    K = (degree + 1) ** 2
    prior = torch.zeros(len(base), K, 3, device=device)
    dc = base[:, 0] * C0 + 0.5
    prior[:, 0] = (f(dc.clamp(0, 1)) - off) / C0
    traces = [Trace(g, Ks[i], w2cs[i], W, H, device) for i in range(n)]
    ms = [(torch.ones(H * W, device=device) if mask is None else mask[i].reshape(-1).to(device)) * (t.alpha() > 0.05) for i, t in enumerate(traces)]
    ys = [f(im[i].reshape(-1, 3).to(device)) - off * t.alpha()[:, None] for i, t in enumerate(traces)]
    err = lambda x, ix: sum(float(((traces[i].gather((x * sh_basis(traces[i].dirs, degree)[..., None]).sum(1)) - ys[i]) ** 2 * ms[i][:, None]).sum()) for i in ix) \
        / max(1.0, 3 * sum(float(ms[i].sum()) for i in ix))
    allv = list(range(n))
    shared = fit_linear(g, traces, ys, ms, prior, degree, lam, iters, device)
    rep = [f"{len(base)} splats, {n} views at {W}x{H}: {psnr(err(prior, allv)):.2f} dB before, {psnr(err(shared, allv)):.2f} dB after"]
    sets = [shared]
    if phases > 1:
        sets = []
        for p in range(phases):
            ix = [i for i in allv if i * phases // n == p]
            c = fit_linear(g, [traces[i] for i in ix], [ys[i] for i in ix], [ms[i] for i in ix], shared, degree, lam, iters, device) if ix else shared
            sets.append(c)
            if ix:
                rep.append(f"phase {p + 1}: {psnr(err(shared, ix)):.2f} dB with shared colours, {psnr(err(c, ix)):.2f} dB with its own")
    out = []
    for c in sets:
        sh = c.clone()
        if linear:                                                                 # core reads the base colour as sRGB
            sh = ((to_srgb(c[:, :1] * C0).clamp(0, 1)) - 0.5) / C0
        elif degree == 0:
            sh = ((c * C0 + 0.5).clamp(0, 1) - 0.5) / C0
        out.append(dict({k: g[k] for k in ("pos", "scale", "rot", "opacity")}, sh=sh.cpu()))
    return out, rep


def _edges(im):
    """Soft map of picture edges [H, W] in 0..1."""
    y = im.mean(-1)[None, None]
    gx, gy = F.pad(y[..., 1:] - y[..., :-1], (0, 1)), F.pad(y[..., 1:, :] - y[..., :-1, :], (0, 0, 0, 1))
    m = (gx ** 2 + gy ** 2).sqrt()
    m = m / m.flatten().quantile(0.95).clamp_min(1e-4)
    return F.max_pool2d(m, 3, 1, 1)[0, 0].clamp(0, 1)


def detail_layer(g, images, Ks, w2cs, count=20000, children=4, edge=7.0, edge_scale=0.6, lam=0.1, degree=1, iters=24, max_side=960, mask=None, device="cpu"):
    im, Ks, W, H = _views(images, Ks, w2cs, max_side)
    n, N = im.shape[0], len(g["pos"])
    E, B, V = (torch.zeros(N, device=device) for _ in range(3))
    res, before, area = [], 0.0, 0.0
    for i in range(n):
        t = Trace(g, Ks[i], w2cs[i], W, H, device)
        y = im[i].reshape(-1, 3).to(device)
        a = t.alpha()
        r = (y - t.gather(colors_at(g, t).clamp_min(0))) * (a > 0.5)[:, None]
        if mask is not None:
            r = r * F.interpolate(mask[min(i, len(mask) - 1)][None, None].float(), size=(H, W), mode="area").reshape(-1, 1).to(device)
        res.append(r)
        before += float((r ** 2).sum())
        area += 3 * float((a > 0.5).sum())
        E += t.scatter(r.abs().mean(-1, keepdim=True), N)[:, 0]
        if edge > 0:
            B += t.scatter(_edges(im[i].to(device)).reshape(-1, 1), N)[:, 0]
            V += t.scatter(torch.ones(H * W, 1, device=device), N)[:, 0]
        del t
    b = B / (V + 1e-6)
    p = E * (1 + edge * b)
    top = torch.argsort(p, descending=True)[:min(count // max(1, children), int((E > 0).sum()))].cpu()
    if not len(top):
        raise ValueError(f"{LOG} the splats already match the pictures where they cover them.")
    c = max(1, children)
    pos, sc, q = (g[k][top] for k in ("pos", "scale", "rot"))
    phi = 1 - b.cpu()[top] * (1 - edge_scale)
    if c > 1:                                                                      # children spread inside their parent, along its two long axes
        a = torch.arange(c) * (2 * math.pi / c) + math.pi / 4
        off = torch.stack([a.cos(), a.sin()], -1)[None] * 0.7
        ax = torch.argsort(sc, dim=1, descending=True)[:, :2]
        loc = torch.zeros(len(top), c, 3)
        loc.scatter_(2, ax[:, None, :].expand(-1, c, -1), off * torch.gather(sc, 1, ax)[:, None, :])
        pos = (pos[:, None] + torch.einsum("nij,ncj->nci", quat_mat(q), loc)).reshape(-1, 3)
        sc = (sc * (1.6 / c) ** 0.5 * phi[:, None]).repeat_interleave(c, 0)
        q = q.repeat_interleave(c, 0)
    else:
        sc = sc * phi[:, None]
    lay = {"pos": pos, "scale": sc, "rot": q, "opacity": torch.full((len(pos),), 0.7), "sh": torch.zeros(len(pos), (degree + 1) ** 2, 3)}
    tr = [Trace(lay, Ks[i], w2cs[i], W, H, device) for i in range(n)]
    ones = [torch.ones(H * W, device=device)] * n
    x = fit_linear(lay, tr, res, ones, torch.zeros(len(pos), (degree + 1) ** 2, 3, device=device), degree, lam, iters, device)
    lay["sh"] = x.cpu()
    after = sum(float(((res[i] - tr[i].gather(colors_at(lay, tr[i], 0.0).clamp(-0.5, 0.5))) ** 2).sum()) for i in range(n))
    return lay, f"{len(pos)} detail splats: {psnr(before / max(area, 1)):.2f} dB before, {psnr(after / max(area, 1)):.2f} dB with the layer, on the pictures it was fitted to"


# ------------------------------------------------------------------------------------------------------------ photos

def _pull(photo, depth, K, w2c, pts):
    """Photo colours and visibility at world points. -> [M,3], valid [M]"""
    H, W = photo.shape[:2]
    c = pts @ w2c[:3, :3].T + w2c[:3, 3]
    z = c[:, 2].clamp_min(1e-6)
    u, v = K[0, 0] * c[:, 0] / z + K[0, 2], K[1, 1] * c[:, 1] / z + K[1, 2]
    g = torch.stack([(u + 0.5) / W * 2 - 1, (v + 0.5) / H * 2 - 1], -1)[None, None]
    j = F.grid_sample(photo.permute(2, 0, 1)[None], g, align_corners=False, padding_mode="border")[0, :, 0].T
    d = F.grid_sample(depth[None, None], g, mode="nearest", align_corners=False)[0, 0, 0]
    inside = (c[:, 2] > 1e-3) & (u >= 0) & (v >= 0) & (u <= W - 1) & (v <= H - 1)
    return j, inside & (d > 0), (d - c[:, 2])


def photo_detail(A, dep, alpha, K, w2c, photos, Dp, Kp, Wp, near=2, depth_tol=0.05, color_tol=0.1, strength=1.0, single=False, position=None, device="cpu"):
    """One rendered view A [H,W,3] refined from the nearest photos. Dp = depth of the photos as the splats render them. position: index in the photos'
    time line for a moving shot."""
    H, W = A.shape[:2]
    c2w = torch.linalg.inv(w2c.float())
    y, x = torch.meshgrid(torch.arange(H, dtype=torch.float32), torch.arange(W, dtype=torch.float32), indexing="ij")
    pts = torch.stack([(x - K[0, 2]) / K[0, 0], (y - K[1, 2]) / K[1, 1], torch.ones_like(x)], -1).to(device) * dep.to(device)[..., None]
    pts = pts.reshape(-1, 3) @ c2w[:3, :3].T.to(device) + c2w[:3, 3].to(device)
    cs = torch.linalg.inv(Wp.float())
    med = dep[dep > 0].median() if bool((dep > 0).any()) else torch.tensor(1.0)
    score = (cs[:, :3, 3] - c2w[:3, 3]).norm(dim=1) / med + torch.acos((cs[:, :3, 2] @ c2w[:3, 2]).clamp(-1, 1))
    if position is not None:
        score = score + 0.05 * (torch.arange(len(score)) - position).abs()
    ids = torch.argsort(score, stable=True)[:max(1, near)].tolist()
    J, ok, wt = [], [], []
    base = (dep.reshape(-1) > 0).to(device) & (alpha.reshape(-1) > 0.75).to(device)
    for i in ids:
        j, v, dz = _pull(photos[i, ..., :3].to(device).float(), Dp[i].to(device), Kp[i].to(device).float(), Wp[i].to(device).float(), pts)
        J.append(j)
        ok.append(v & base & (dz.abs() <= depth_tol * dep.reshape(-1).to(device)))
        wt.append(1 / (1e-3 + float(score[i])))
    J, ok, wt = torch.stack(J), torch.stack(ok), torch.tensor(wt, device=device)[:, None] * torch.stack(ok)
    mix = (J * wt[..., None]).sum(0) / wt.sum(0).clamp_min(1e-9)[:, None]
    n = ok.sum(0)
    hi = torch.where(ok[..., None], J, torch.full_like(J, -9)).amax(0)
    lo = torch.where(ok[..., None], J, torch.full_like(J, 9)).amin(0)
    M = ((n >= 2) & ((hi - lo).mean(-1) <= color_tol)) | ((n == 1) & bool(single or len(ids) == 1))
    M = M.view(1, 1, H, W).float()
    M = -F.max_pool2d(-M, 3, 1, 1)                                                # pixels at a depth edge are the unsafe ones
    M = F.avg_pool2d(M, 3, 1, 1, count_include_pad=False) * M
    w = (M[0, 0] * alpha.to(device) * strength).clamp(0, 1)
    return (A.to(device) + w[..., None] * (mix.view(H, W, 3) - A.to(device))).cpu(), w.cpu()


# ------------------------------------------------------------------------------------------------------------ views

def similarity(images, eta=0.0, clip_vision=None):
    """ZPressor++'s spherical kernel over a three-level pyramid, eta 2.5 for transformer features and 3 for plain ones as in the paper. Features: CLIP vision patches, else local contrast and colour."""
    n = images.shape[0]
    if clip_vision is not None:
        h = clip_vision.encode_image(images[..., :3])["penultimate_hidden_states"].float().cpu()
        s = int((h.shape[1] - 1) ** 0.5)
        f = h[:, -s * s:].permute(0, 2, 1).reshape(n, -1, s, s)
        f = f - f.mean((0, 2, 3), keepdim=True)
    else:
        x = F.interpolate(images[..., :3].permute(0, 3, 1, 2).float(), size=(64, 64), mode="area")
        y = x.mean(1, keepdim=True)
        gx, gy = F.pad(y[..., 1:] - y[..., :-1], (0, 1)), F.pad(y[..., 1:, :] - y[..., :-1, :], (0, 0, 0, 1))
        # brightness, colour and edge energy by direction
        e = [F.relu(q) for q in (gx, -gx, gy, -gy, gx + gy, gx - gy)]
        f = torch.cat([x - x.mean((0, 2, 3), keepdim=True)] + [4 * (q - q.mean()) for q in e], 1)
    eta = eta or (2.5 if clip_vision is not None else 3.0)
    S = torch.zeros(n, n)
    for g in (1, 2, 4):
        u = F.normalize(F.adaptive_avg_pool2d(f, g).flatten(1), dim=1)
        S += torch.exp(-eta * (1 - (u @ u.T).clamp(-1, 1))) / 3
    S.fill_diagonal_(1.0)
    return S


def anchor_views(S, count=0, gamma=2.5, lo=2, hi=10):
    """-> anchor indices in the order they were picked, effective rank"""
    n = len(S)
    ev = torch.linalg.eigvalsh(S.double()).clamp_min(0) / n
    r = float(torch.exp(-(ev * ev.clamp_min(1e-15).log()).sum()))
    k = min(n, count if count > 0 else min(max(round(gamma * r), lo), hi))
    a = [int(S.sum(1).argmax())]
    while len(a) < k:
        m = S[:, a].amax(1)
        m[a] = float("inf")
        a.append(int(m.argmin()))
    return a, r


def neighbours(S, anchors, cap=12):
    rest = [i for i in range(len(S)) if i not in anchors]
    m = min(len(rest), math.ceil(2 * len(S) / len(anchors)), cap)
    return {a: sorted(rest, key=lambda j: -float(S[a, j]))[:m] for a in anchors}
