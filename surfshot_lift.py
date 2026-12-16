"""SurfShot Lift: put what the video model invented back into 3D (training-free).

The third step after SurfShot Reproject -> video model. Idea from ArchaeoRestore's EA-Lift (arXiv 2612.18421,
no code released): estimate depth on the generated frames, anchor it to the geometry we already have wherever both
see the same surface, and keep only the newly invented parts (pixels the reshoot could not borrow).

Per generated frame k (on the target camera SurfShot rendered for it, so the pose is known, not re-estimated):
  1. Known depth D_k: the existing points (source frames + earlier lifts) z-buffered into camera k.
  2. Fit the generated depth d_k to D_k on pixels that were borrowed (coverage) and are confident:
     robust (trimmed) least squares for a scale, or scale and shift. Scales are median-filtered over time.
  3. Non-rigid correction (ArchaeoRestore aligns non-rigidly; the paper's exact method is not public): the
     residual D_k - (a d_k + b) is spread into the holes by normalised Gaussian convolution, so the new surface
     meets the old one without a step. `correction_blur` sets its reach; 0 turns it off.
  4. Lift: pixels with coverage below 0.5 (eroded by `edge_erode`), not sky, and not already explained by an
     earlier lift (within the depth tolerance) become new points with the generated colour.
Every `lift_every`-th frame is lifted (neighbouring frames mostly repeat each other).

The result (SURFSHOT_LIFT) is a set of extra source frames in the source world frame and units, at the source
size, with depth 0 where nothing was added. SurfShot Reproject takes it as an optional input, so a second, larger
move can borrow the invented sides ("progressive orbit": reshoot 20 deg, lift, reshoot 40 deg, ...). It can also
be written as a PLY point cloud.
"""

import math
import os

import numpy as np
import torch
import torch.nn.functional as F

from .surfshot import _resample, project, unproject


def known_depth(rs, k, H, W):
    """Nearest existing surface depth in target camera k at H x W (inf where nothing lands)."""
    Kt = rs._target_K(k, H, W)
    zbuf = torch.full((H * W,), float("inf"))
    for f in rs._sources(k):
        pts, ok, _, _, _ = rs._points(f, H, W)
        u, v, z = project(pts, Kt, rs.w2c_t[k])
        ui, vi = torch.floor(u + 0.5).long(), torch.floor(v + 0.5).long()
        inb = ok & (z > 1e-6) & (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
        zbuf.scatter_reduce_(0, (vi * W + ui)[inb], z[inb], reduce="amin")
    return zbuf.reshape(H, W)


def fit_depth(d, D, w, mode="scale", iters=3, trim=2.5):
    """Robust fit of a*d (+b) to D over weight mask w. Returns (a, b, inlier count)."""
    m = w & torch.isfinite(D) & torch.isfinite(d) & (d > 0) & (D > 0)
    if int(m.sum()) < 32:
        return None
    x, y = d[m].double(), D[m].double()
    keep = torch.ones_like(x, dtype=torch.bool)
    a, b = float(torch.median(y / x)), 0.0
    for _ in range(iters):
        xs, ys = x[keep], y[keep]
        if mode == "scale and shift" and xs.numel() > 64:
            A = torch.stack([xs, torch.ones_like(xs)], 1)
            sol = torch.linalg.lstsq(A, ys[:, None]).solution[:, 0]
            a, b = float(sol[0]), float(sol[1])
            if a <= 0:
                a, b = float(torch.median(ys / xs)), 0.0
        else:
            a, b = float((xs * ys).sum() / (xs * xs).sum().clamp_min(1e-12)), 0.0
        r = (a * x + b - y).abs() / y
        mad = float(torch.median(r[keep])) + 1e-6
        keep = r <= trim * mad * 1.4826 + 1e-4
    return a, b, int(keep.sum())


def _gauss(x, sigma):
    if sigma <= 0.5:
        return x
    r = int(math.ceil(3 * sigma))
    t = torch.arange(-r, r + 1, dtype=torch.float32)
    k = torch.exp(-0.5 * (t / sigma) ** 2)
    k = k / k.sum()
    # quarter-size for wide blurs
    if sigma > 8:
        h, w = x.shape[-2:]
        xs = F.interpolate(x, size=(max(h // 4, 4), max(w // 4, 4)), mode="area")
        xs = _gauss(xs, sigma / 4)
        return F.interpolate(xs, size=(h, w), mode="bilinear", align_corners=False)
    c = x.shape[1]
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1).repeat(c, 1, 1, 1), groups=c)
    x = F.conv2d(F.pad(x, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1).repeat(c, 1, 1, 1), groups=c)
    return x


def correction_field(res, support, sigma):
    """Normalised convolution: spread residuals from the support into the holes; fades to 0 far away."""
    w = support.float()[None, None]
    num = _gauss((torch.nan_to_num(res) * support)[None, None].float(), sigma)
    den = _gauss(w, sigma)
    c = num / den.clamp_min(1e-6)
    fade = (den / (den + 0.05)).clamp(0, 1)
    return (c * fade)[0, 0]


def _erode(mask, px):
    if px <= 0:
        return mask
    m = (~mask).float()[None, None]
    m = F.max_pool2d(m, 2 * px + 1, stride=1, padding=px)
    return m[0, 0] < 0.5


def lift(rs, generated, coverage, gen_depth, gen_sky=None, gen_conf=None, mode="scale", correction_blur=0.08,
         edge_erode=2, lift_every=4, depth_tol=0.03, previous=None, progress=None):
    """Returns (lift dict, per-frame stats list, preview [T,H,W,3])."""
    T, H, W = rs.T, rs.H, rs.W
    Tg = generated.shape[0]
    idx = list(range(0, T, max(1, lift_every)))
    if T - 1 not in idx:
        idx.append(T - 1)
    scales, stats = {}, []
    gd = {}
    for k in idx:
        g = min(round(k * (Tg - 1) / max(T - 1, 1)), Tg - 1)
        d = _resample(gen_depth[g], H, W, "bilinear") if gen_depth[g].shape != (H, W) else gen_depth[g]
        cov = _resample(coverage[min(g, coverage.shape[0] - 1)].float(), H, W) > 0.5
        D = known_depth(rs, k, H, W)
        w = cov & torch.isfinite(D)
        if gen_conf is not None:
            c = _resample(gen_conf[g].float(), H, W, "bilinear")
            w &= c >= torch.quantile(c.flatten(), 0.2)
        fit = fit_depth(d, D, w, mode)
        gd[k] = (g, d, cov, D, w)
        if fit is not None:
            scales[k] = fit
    if not scales:
        raise ValueError("[SurfShot Lift] the generated depth never overlaps the known geometry (no covered pixels "
                         "with depth). Check that coverage and the generated frames belong to this reshoot.")
    # temporal median filter of the fits (missing frames take the nearest fit)
    ks = sorted(scales)
    filt = {}
    for k in idx:
        near = sorted(ks, key=lambda q: abs(q - k))[:5]
        a = float(np.median([scales[q][0] for q in near]))
        b = float(np.median([scales[q][1] for q in near]))
        filt[k] = (a, b)

    new_frames, new_depth, new_K, new_w2c = [], [], [], []
    prev_lift = previous
    preview = []
    sigma = correction_blur * max(H, W)
    for n, k in enumerate(idx):
        g, d, cov, D, w = gd[k]
        a, b = filt[k]
        z = a * d + b
        if sigma > 0:
            res = torch.where(w, D - z, torch.zeros_like(z))
            z = z + correction_field(res, w, sigma)
        add = _erode(~cov, edge_erode)
        add &= torch.isfinite(z) & (z > 0)
        if gen_sky is not None:
            add &= _resample(gen_sky[g].float(), H, W) < 0.5
        # skip pixels an existing surface (incl. earlier lifts) already explains
        D2 = known_depth(rs, k, H, W) if new_frames else D
        if new_frames:
            # points added in this call so far
            Kt = rs._target_K(k, H, W)
            for j in range(len(new_frames)):
                pts = unproject(torch.where(new_depth[j] > 0, new_depth[j], torch.ones_like(new_depth[j])), new_K[j], new_w2c[j])
                ok = (new_depth[j] > 0).reshape(-1)
                u, v, zz = project(pts, Kt, rs.w2c_t[k])
                ui, vi = torch.floor(u + 0.5).long(), torch.floor(v + 0.5).long()
                inb = ok & (zz > 1e-6) & (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
                zb = D2.reshape(-1).clone()
                zb.scatter_reduce_(0, (vi * W + ui)[inb], zz[inb], reduce="amin")
                D2 = zb.reshape(H, W)
        explained = torch.isfinite(D2) & ((D2 - z).abs() <= depth_tol * z.abs().clamp_min(1e-6) * 4)
        explained |= torch.isfinite(D2) & (D2 < z * (1 - depth_tol))   # something nearer already covers it
        add &= ~explained
        dep = torch.where(add, z, torch.zeros_like(z))
        new_frames.append(_resample(generated[g].permute(2, 0, 1).float(), H, W, "bilinear").permute(1, 2, 0))
        new_depth.append(dep)
        new_K.append(rs._target_K(k, H, W))
        new_w2c.append(rs.w2c_t[k].clone())
        stats.append({"frame": k, "scale": round(a, 5), "shift": round(b, 5), "fit_pixels": int(scales.get(k, (0, 0, 0))[2]),
                      "added": int(add.sum())})
        pv = new_frames[-1].clone() * 0.35
        pv[add] = new_frames[-1][add]
        preview.append(pv)
        if progress:
            progress(n + 1, len(idx))
    out = {"frames": torch.stack(new_frames), "depth": torch.stack(new_depth), "K": torch.stack(new_K),
           "w2c": torch.stack(new_w2c), "H": H, "W": W}
    if previous is not None:
        out = merge_lifts(previous, out)
    return out, stats, torch.stack(preview)


def merge_lifts(a, b):
    if (a["H"], a["W"]) != (b["H"], b["W"]):
        fr = torch.stack([_resample(x.permute(2, 0, 1), b["H"], b["W"], "bilinear").permute(1, 2, 0) for x in a["frames"]])
        dp = torch.stack([_resample(x, b["H"], b["W"]) for x in a["depth"]])
        K = a["K"].clone()
        K[:, 0] *= b["W"] / a["W"]
        K[:, 1] *= b["H"] / a["H"]
        a = {"frames": fr, "depth": dp, "K": K, "w2c": a["w2c"], "H": b["H"], "W": b["W"]}
    return {k: (torch.cat([a[k], b[k]]) if torch.is_tensor(a[k]) else a[k]) for k in a}


def attach(rs, lifted):
    """Give a Reshoot the lifted frames as extra static sources (lowest priority: they only fill empty cells)."""
    if lifted is None:
        return rs
    H, W = rs.H, rs.W
    lf = lifted
    if (lf["H"], lf["W"]) != (H, W):
        lf = _rescale(lf, H, W)
    E = lf["frames"].shape[0]
    start = rs.frames.shape[0]          # after the shot and any multi-source photos
    rs.frames = torch.cat([rs.frames, lf["frames"].float()])
    rs.depth = torch.cat([rs.depth, lf["depth"].float()])
    rs.K = torch.cat([rs.K, lf["K"].float()])
    rs.w2c = torch.cat([rs.w2c, lf["w2c"].float()])
    rs.sky = torch.cat([rs.sky, torch.zeros(E, H, W, dtype=torch.bool)])
    rs.dyn = torch.cat([rs.dyn, torch.zeros(E, H, W, dtype=torch.bool)])
    rs.extra = list(range(start, start + E))
    return rs


def _rescale(lf, H, W):
    fr = torch.stack([_resample(x.permute(2, 0, 1), H, W, "bilinear").permute(1, 2, 0) for x in lf["frames"]])
    dp = torch.stack([_resample(x, H, W) for x in lf["depth"]])
    K = lf["K"].clone()
    K[:, 0] *= W / lf["W"]
    K[:, 1] *= H / lf["H"]
    return {"frames": fr, "depth": dp, "K": K, "w2c": lf["w2c"], "H": H, "W": W}


def write_ply(path, rs, lifted, include_source=True, max_points=2_000_000):
    pts, cols = [], []
    frames = []
    if include_source:
        for f in range(rs.T):
            frames.append((rs.depth[f], rs.K[f], rs.w2c[f], rs.frames[f], ~rs.sky[f]))
    for j in range(lifted["frames"].shape[0]):
        d = lifted["depth"][j]
        frames.append((d, lifted["K"][j], lifted["w2c"][j], lifted["frames"][j], d > 0))
    for d, K, w2c, img, ok in frames:
        ok = ok & torch.isfinite(d) & (d > 0)
        if not bool(ok.any()):
            continue
        p = unproject(torch.where(ok, d, torch.ones_like(d)), K, w2c)[ok.reshape(-1)]
        c = img.reshape(-1, 3)[ok.reshape(-1)]
        pts.append(p)
        cols.append(c)
    P = torch.cat(pts) if pts else torch.zeros(0, 3)
    C = torch.cat(cols) if cols else torch.zeros(0, 3)
    if P.shape[0] > max_points:
        sel = torch.randperm(P.shape[0], generator=torch.Generator().manual_seed(0))[:max_points]
        P, C = P[sel], C[sel]
    v = np.empty(P.shape[0], dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    Pn = P.numpy()
    Cn = (C.clamp(0, 1) * 255).round().byte().numpy()
    v["x"], v["y"], v["z"] = Pn[:, 0], Pn[:, 1], Pn[:, 2]
    v["red"], v["green"], v["blue"] = Cn[:, 0], Cn[:, 1], Cn[:, 2]
    hdr = ("ply\nformat binary_little_endian 1.0\n" f"element vertex {len(v)}\n"
           "property float x\nproperty float y\nproperty float z\n"
           "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
    with open(path, "wb") as fh:
        fh.write(hdr.encode("ascii"))
        fh.write(v.tobytes())
    return len(v)
