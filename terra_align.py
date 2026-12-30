# terra_align.py
#
# Align Depth Views, from "TerraWeld" (arXiv 2612.42213; code and weights not released).
#
# TerraAlign (section 3.1, B.1): depth maps of several views disagree about where a wall is, so surfaces come out double.
# Every view gets a 64 x 64 grid of scales and shifts in inverse depth,  1/d' = max(s/d + b, eps),  s = exp(A), b = q B,
# spread bilinearly over the pixels, with |A| <= 0.15 and |B| <= 0.2. 300 Adam steps (betas 0.9, 0.9; rate 3e-3 to 3e-5,
# cosine; B's rate is 0.3 of A's) pull matched points together while penalties keep the shape: scale 3, shift 30, movement
# 0.03 (Huber), equal stretch along and across the ray 3 (Huber), normals 1 (beyond 4 degrees). Cameras stay fixed.
# The paper's splats sized to the patch that each pixel sees (section 3.2) are what Geometry to Splat (splat_fit.py) makes.
#
# Not the paper's:
#   - matches come from RoMa v2 there. Here the other view is first warped over with the current depth and cameras, and only
#     the leftover shift is measured, with ComfyUI's RAFT optical flow when it is connected and by block matching when not.
#   - the paper's distances are in its depth model's units; here the scene is scaled to a median depth of 1 while fitting,
#     so 0.05 means 5% of the typical distance.
#   - the penalty for shared rays of cube faces is left out: these are ordinary views, not faces of a panorama.
#   - TerraInit (learned splat attributes) and TerraFix (a trained restorer), the other two parts, need weights that are not
#     public.

import math

import torch
import torch.nn.functional as F

LOG = "[ZLD][TerraAlign]"


def huber(r, delta):
    r = r.abs()
    return torch.where(r <= delta, r * r / (2 * delta), r - delta / 2)


def rays(K, h, w):
    v, u = torch.meshgrid(torch.arange(h, dtype=torch.float32, device=K.device), torch.arange(w, dtype=torch.float32, device=K.device), indexing="ij")
    return torch.einsum("vij,hwj->vhwi", torch.linalg.inv(K), torch.stack([u, v, torch.ones_like(u)], -1))


def sample(img, xy):
    """img [C,H,W] at pixel positions xy [...,2]; out of the picture = 0"""
    h, w = img.shape[-2:]
    g = torch.stack([(2 * xy[..., 0] + 1) / w - 1, (2 * xy[..., 1] + 1) / h - 1], -1)
    s = g.shape[:-1]
    return F.grid_sample(img[None], g.reshape(1, 1, -1, 2), mode="bilinear", padding_mode="zeros", align_corners=False)[0, :, 0].reshape(-1, *s)


def _project(X, K, w2c):
    c = X @ w2c[:3, :3].T + w2c[:3, 3]
    z = c[..., 2]
    p = c @ K.T
    return p[..., :2] / z.clamp_min(1e-6)[..., None], z


def _block_match(a, b, valid, reach=10, half=5):
    """Shift r with a(u) = b(u + r), by zero-mean normalised correlation. (flow [H,W,2], score [H,W])"""
    k = 2 * half + 1
    box = lambda x: F.avg_pool2d(F.pad(x, (half,) * 4, mode="replicate"), k, 1)
    a, b, v = a[None, None], b[None, None], valid[None, None].float()
    ma, va = box(a), box(a * a)
    va = (va - ma * ma).clamp_min(1e-6)
    pad = F.pad(torch.cat([b, v], 1), (reach,) * 4)
    h, w = a.shape[-2:]
    shifts = [(dy, dx) for dy in range(-reach, reach + 1) for dx in range(-reach, reach + 1)]
    score = []
    for dy, dx in shifts:
        s = pad[..., reach + dy:reach + dy + h, reach + dx:reach + dx + w]
        c, cv = s[:, :1], s[:, 1:]
        mc = box(c)
        sc = (box(a * c) - ma * mc) / (va * (box(c * c) - mc * mc).clamp_min(1e-6)).sqrt()
        score.append(torch.where((box(cv) > 0.99) & (va > 2e-5), sc, torch.full_like(sc, -1))[0, 0])
    S = torch.stack(score)
    best, i = S.max(0)
    n = 2 * reach + 1
    iy, ix = i // n, i % n
    G = S.view(n, n, h, w)
    yy, xx = torch.meshgrid(torch.arange(h, device=a.device), torch.arange(w, device=a.device), indexing="ij")

    def part(m, p):                                            # parabola through the peak and its neighbours
        den = m + p - 2 * best
        return torch.where((den < -1e-6) & (m > -0.99) & (p > -0.99), 0.5 * (m - p) / den, torch.zeros_like(den)).clamp(-0.5, 0.5)
    at = lambda dy, dx: G[(iy + dy).clamp(0, n - 1), (ix + dx).clamp(0, n - 1), yy, xx]
    edge = (iy == 0) | (iy == n - 1) | (ix == 0) | (ix == n - 1)
    f = torch.stack([ix - reach + part(at(0, -1), at(0, 1)), iy - reach + part(at(-1, 0), at(1, 0))], -1)
    return f, torch.where(edge, torch.full_like(best, -1), best)


def match(gray, rgb, d, K, w2c, ray, i, j, flow=None, lattice=128):
    """Matches from view i to view j: (u [M,2], v [M,2], weight [M])"""
    h, w = d.shape[-2:]
    c2w = torch.linalg.inv(w2c[i])
    X = (d[i][..., None] * ray[i]) @ c2w[:3, :3].T + c2w[:3, 3]
    v0, z = _project(X, K[j], w2c[j])
    inside = (z > 1e-4) & (v0[..., 0] >= 0) & (v0[..., 0] <= w - 1) & (v0[..., 1] >= 0) & (v0[..., 1] <= h - 1) & (d[i] > 0)
    seen = sample(d[j][None], v0)[0]
    inside &= (z - seen).abs() < 0.25 * z                         # hidden behind something else in view j
    if float(inside.float().mean()) < 0.08:
        return None
    if flow is not None:
        W = sample(rgb[j].movedim(-1, 0), v0)
        a, b = rgb[i].movedim(-1, 0) * inside, W * inside
        r = flow(a, b).to(d)
        back = flow(b, a).to(d)
        yy, xx = torch.meshgrid(torch.arange(h, device=d.device).float(), torch.arange(w, device=d.device).float(), indexing="ij")
        q = torch.stack([xx, yy], -1) + r
        trip = (r + sample(back.movedim(-1, 0), q).movedim(0, -1)).norm(dim=-1)
        score = torch.where(trip < 1.5, torch.ones_like(trip), torch.zeros_like(trip))
        weight = 1 / (1 + trip)
    else:
        r, best = _block_match(gray[i], sample(gray[j][None], v0)[0] * inside, inside)
        score, weight = best, best.clamp(0, 1)
    ys = torch.linspace(2, h - 3, min(lattice, h // 3), device=d.device).round().long()
    xs = torch.linspace(2, w - 3, min(lattice, w // 3), device=d.device).round().long()
    y, x = (t.flatten() for t in torch.meshgrid(ys, xs, indexing="ij"))
    ok = inside[y, x] & (score[y, x] > 0.8)
    y, x = y[ok], x[ok]
    if len(y) < 30:
        return None
    u = torch.stack([x, y], -1).float()
    q = u + r[y, x]
    v = sample(v0.movedim(-1, 0), q).T
    ok = (sample(inside[None].float(), q)[0] > 0.99) & (v[:, 0] >= 0) & (v[:, 1] >= 0) & (v[:, 0] <= w - 1) & (v[:, 1] <= h - 1)
    u, v, we = u[ok], v[ok], weight[y, x][ok]
    # the two rays must nearly meet: closer than a tenth of the distance to where they do
    cj = torch.linalg.inv(w2c[j])
    da = F.normalize(sample(ray[i].movedim(-1, 0), u).T @ c2w[:3, :3].T, dim=-1)
    db = F.normalize(sample(ray[j].movedim(-1, 0), v).T @ cj[:3, :3].T, dim=-1)
    o = cj[:3, 3] - c2w[:3, 3]
    n = torch.cross(da, db, dim=-1)
    s = n.norm(dim=-1)
    gap = torch.where(s > 1e-3, (n @ o).abs() / s.clamp_min(1e-6), (o[None] - (da @ o)[:, None] * da).norm(dim=-1) * 0)
    ta = torch.where(s > 1e-3, (torch.cross(o.expand_as(db), db, dim=-1) * n).sum(-1) / s.square().clamp_min(1e-9), sample(d[i][None], u)[0])
    ok = (ta > 0) & (gap < 0.1 * ta)
    return (u[ok], v[ok], we[ok]) if int(ok.sum()) >= 30 else None


def _normals(P, k):
    """P [V,h,w,3] -> unit normals with a stencil of half-width k, border trimmed"""
    a = P[:, k:-k, 2 * k:] - P[:, k:-k, :-2 * k]
    b = P[:, 2 * k:, k:-k] - P[:, :-2 * k, k:-k]
    return F.normalize(torch.cross(a, b, dim=-1), dim=-1, eps=1e-12)


def align(images, depth, K, w2c, sky=None, flow=None, grid=64, steps=300, work=512, neighbours=4, strength=1.0, seed=0):
    """depth [V,H,W] -> (corrected depth, text). K in pixels of the depth map."""
    V, H, W = depth.shape
    if V < 2:
        raise ValueError("Align Depth Views needs at least two views.")
    dev = depth.device
    k = min(1.0, work / max(H, W))
    h, w = max(48, round(H * k)), max(48, round(W * k))
    ok = torch.isfinite(depth) & (depth > 0)
    if sky is not None:
        ok &= sky < 0.5
    unit = float(depth[ok][:: max(1, int(ok.sum()) // 500_000)].median())
    d = torch.where(ok, depth, torch.zeros_like(depth)) / unit
    small = F.interpolate(d[:, None], size=(h, w), mode="nearest-exact")[:, 0]
    Ks = K.clone()
    Ks[:, 0] *= w / W
    Ks[:, 1] *= h / H
    Ks[:, 0, 2] += 0.5 * (w / W - 1)
    Ks[:, 1, 2] += 0.5 * (h / H - 1)
    E = w2c.clone()
    E[:, :3, 3] /= unit
    if float((E - E[:1]).abs().max()) < 1e-6:
        raise ValueError("Align Depth Views: all cameras are the same. Use Depth Anything 3 in multi-view mode, or another source with cameras.")
    rgb = F.interpolate(images[..., :3].float().movedim(-1, 1).to(dev), size=(h, w), mode="area").movedim(1, -1)
    gray, ray = rgb.mean(-1), rays(Ks, h, w)
    c2w = torch.linalg.inv(E)
    with torch.no_grad():
        # neighbours by how much of a view lands in the other
        see = torch.zeros(V, V)
        lat = slice(None, None, max(1, h // 24)), slice(None, None, max(1, w // 24))
        for i in range(V):
            X = (small[i][lat][..., None] * ray[i][lat]) @ c2w[i, :3, :3].T + c2w[i, :3, 3]
            good = small[i][lat] > 0
            for j in range(V):
                if i != j:
                    p, z = _project(X, Ks[j], E[j])
                    see[i, j] = float((good & (z > 0) & (p[..., 0] >= 0) & (p[..., 1] >= 0) & (p[..., 0] < w) & (p[..., 1] < h)).float().mean())
        pairs = set()
        for i in range(V):
            for j in torch.maximum(see, see.T)[i].topk(min(neighbours, V - 1)).indices.tolist():
                if max(see[i, j], see[j, i]) > 0.15:
                    pairs |= {(i, j), (j, i)}
        found = []
        for i, j in sorted(pairs):
            r = match(gray, rgb, small, Ks, E, ray, i, j, flow)
            if r is not None:
                found.append((torch.full((len(r[0]),), i, device=dev), torch.full((len(r[0]),), j, device=dev), *r))
    if not found:
        raise ValueError("Align Depth Views: no matching points between the views. They must overlap, and their cameras must fit together (one multi-view run).")
    I, J, U, Q, We = (torch.cat(t) for t in zip(*found))
    held = torch.rand(len(I), generator=torch.Generator().manual_seed(int(seed))).to(dev) < 0.1

    def at(maps, idx, xy):                                       # maps [V,C,h,w] sampled in each point's own view
        g = torch.stack([(2 * xy[:, 0] + 1) / w - 1, (2 * xy[:, 1] + 1) / h - 1], -1)
        out = maps.new_zeros(len(xy), maps.shape[1])
        for v in idx.unique().tolist():
            s = idx == v
            out = out.index_put((s.nonzero()[:, 0],), F.grid_sample(maps[v:v + 1], g[s][None, None], mode="bilinear", padding_mode="border", align_corners=False)[0, :, 0].T)
        return out
    with torch.no_grad():
        filled = torch.where(small > 0, small, torch.ones_like(small))
        inv0 = 1 / filled
        di, dj = 1 / at(inv0[:, None], I, U)[:, 0], 1 / at(inv0[:, None], J, Q)[:, 0]
        R = ray.movedim(-1, 1)
        ri, rj = at(R, I, U), at(R, J, Q)
        Ri, Rj, ci, cj = c2w[I, :3, :3], c2w[J, :3, :3], c2w[I, :3, 3], c2w[J, :3, 3]
        qbar = F.adaptive_avg_pool2d(inv0[:, None], grid) * 1.0      # the patch's own inverse depth: B is a share of it
        ls = slice(4, None, 8)
        D0, L = filled[:, ls, ls], ray[:, ls, ls]
        mask = small[:, ls, ls] > 0
        P0 = D0[..., None] * L
        n0, edge = {}, {}
        for q in (1, 4):
            if min(D0.shape[1:]) > 2 * q + 1:
                n0[q] = _normals(P0, q)
                lg = D0.log()
                jump = torch.maximum((lg[:, q:-q, 2 * q:] - lg[:, q:-q, :-2 * q]).abs(), (lg[:, 2 * q:, q:-q] - lg[:, :-2 * q, q:-q]).abs())
                edge[q] = torch.exp(-jump / 0.05) * mask[:, q:-q, q:-q]
        yy, xx = torch.meshgrid(torch.linspace(0, h - 1, min(128, h), device=dev), torch.linspace(0, w - 1, min(128, w), device=dev), indexing="ij")
        gl = torch.stack([(2 * xx + 1) / w - 1, (2 * yy + 1) / h - 1], -1)[None].expand(V, -1, -1, -1)
        dl = 1 / F.grid_sample(inv0[:, None], gl, mode="nearest", align_corners=False)[:, 0]
        ml = (F.grid_sample((small > 0).float()[:, None], gl, mode="nearest", align_corners=False)[:, 0] > 0.5).float()

    def bi(p, xy_grid):
        return F.grid_sample(p, xy_grid, mode="bilinear", padding_mode="border", align_corners=False)
    A = torch.zeros(V, 1, grid, grid, device=dev, requires_grad=True)
    B = torch.zeros(V, 1, grid, grid, device=dev, requires_grad=True)
    opt = torch.optim.Adam([A, B], lr=3e-3, betas=(0.9, 0.9), eps=1e-8)

    def gap():
        s, b = torch.exp(A), qbar * 0.3 * B
        up = torch.cat([s, b], 1)
        fi, fj = at(up, I, U), at(up, J, Q)
        zi, zj = 1 / (fi[:, 0] / di + fi[:, 1]).clamp_min(1e-4), 1 / (fj[:, 0] / dj + fj[:, 1]).clamp_min(1e-4)
        xi = ci + torch.einsum("nij,nj->ni", Ri, zi[:, None] * ri)
        xj = cj + torch.einsum("nij,nj->ni", Rj, zj[:, None] * rj)
        return (xi - xj).square().sum(-1).add(1e-12).sqrt()
    import comfy.model_management as mm
    with torch.enable_grad():
        for t in range(steps):
            if t % 10 == 0:
                mm.throw_exception_if_processing_interrupted()
            opt.param_groups[0]["lr"] = 3e-5 + 0.5 * (3e-3 - 3e-5) * (1 + math.cos(math.pi * t / steps))
            g = gap()
            if t == 0:
                before = float(g[held].detach().median()) if bool(held.any()) else float(g.detach().median())
            loss = (torch.where(held, torch.zeros_like(We), We) * huber(g, 0.05)).sum() / len(g)
            s, b = torch.exp(A), qbar * 0.3 * B
            sl, bl = bi(s, gl)[:, 0], bi(b, gl)[:, 0]
            d1 = 1 / (sl / dl + bl).clamp_min(1e-4)
            norm = ml.sum().clamp_min(1)
            loss = loss + 3 * A.square().mean() + 30 * (0.3 * B).square().mean()
            loss = loss + 0.03 * (ml * huber(d1 - dl, 0.05)).sum() / norm
            loss = loss + 3 * (ml * huber((sl * d1 / dl).clamp_min(1e-6).log().abs(), 0.05)).sum() / norm
            if n0:
                up = F.interpolate(torch.cat([s, b], 1), size=(h, w), mode="bilinear", align_corners=False)[:, :, ls, ls]
                P1 = (1 / (up[:, 0] / D0 + up[:, 1]).clamp_min(1e-4))[..., None] * L
                for q, wt in ((1, 0.4), (4, 0.6)):
                    if q in n0:
                        n1 = _normals(P1, q)
                        ang = torch.atan2(torch.cross(n1, n0[q], dim=-1).square().sum(-1).add(1e-12).sqrt(), (n1 * n0[q]).sum(-1))
                        loss = loss + wt * (edge[q] * (ang - math.radians(4)).clamp_min(0).square()).sum() / edge[q].sum().clamp_min(1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            with torch.no_grad():
                A.clamp_(-0.15, 0.15)
                B.clamp_(-0.2 / 0.3, 0.2 / 0.3)
    with torch.no_grad():
        g = gap()
        after = float(g[held].median()) if bool(held.any()) else float(g.median())
        s = torch.exp(strength * F.interpolate(A, size=(H, W), mode="bilinear", align_corners=False)[:, 0])
        b = strength * F.interpolate(qbar * 0.3 * B, size=(H, W), mode="bilinear", align_corners=False)[:, 0]
        out = torch.where(ok, unit / (s / d.clamp_min(1e-9) + b).clamp_min(1e-4), depth)
        move = float(((out - depth).abs() / depth.clamp_min(1e-9))[ok].mean())
    text = (f"{len(I)} matches in {len(found)} view pairs of {V} views ({'optical flow' if flow is not None else 'block matching'}).\n"
            f"Gap between matched points that were kept out of the fit: {100 * before:.2f}% of the typical distance before, {100 * after:.2f}% after.\n"
            f"Depth moved by {100 * move:.2f}% on average.")
    if after > 0.9 * before:
        text += "\nLittle gained: the views already agree, or the remaining error is in the cameras, which stay fixed."
    print(f"{LOG} " + text.replace("\n", " "))
    return out.detach(), text
