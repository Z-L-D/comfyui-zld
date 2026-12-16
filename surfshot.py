"""
SurfShot (arXiv 2612.18434), the parts that need no training: surface-anchored noise and rendered-appearance
initialisation for video reshooting (same moment, new camera).

The paper fine-tunes Wan2.1 with a camera-geometry attention adapter (+3.8 % parameters). Its starting state is
geometry only, and that is what this module builds:

  1. Geometry: per-frame depth, intrinsics and world-to-camera poses (ComfyUI's Depth Anything 3 multi-view output;
     in mono mode the camera is taken as static with a ~60 degree FOV, which suits a locked-off single viewport).
  2. Target cameras: the source cameras moved by an orbit / dolly / truck / pedestal / zoom path, measured in units of
     the median source depth (the paper normalises by median source depth).
  3. Rendering (paper Sec. 3.3, Eq. 8): the source frames splatted into the target cameras, nearest surface wins
     (a relative depth test of 2 %), static points from nearby source frames fill disocclusions, sky is reprojected by
     direction only and used only where no surface lands. Gives the appearance r and the coverage c.
  4. Surface-anchored noise (Eq. 6-7): source noise is drawn on a grid twice the target grid per axis, anchored to the
     3D point of each sample and projected into the target view. A target cell takes the samples of its nearest
     visible surface from a single source frame and sums them with |S_u|^(-1/2), so it stays unit-variance; cells with
     no surface get fresh noise. Each source sample feeds one target cell. Then eps = ((1-g) eps_warp + g eps_iid) /
     sqrt((1-g)^2 + g^2) with g = 0.75 at inference (App. C).
  5. Start state (Eq. 8): x0 = a*r + (1-a)*eps with a = beta*c, beta = 0.9, used as the sigma = 1 state. That is the
     paper's setting for its adapter-trained model. A base model has never seen near-clean content at sigma = 1, so
     the node also offers a training-free entry: start at sigma_start, covered cells at the usual flow mix
     sigma*eps + (1-sigma)*r, holes as pure noise.

Not reproduced (needs the adapter or other models): the unified camera-geometry positional encoding, the five-channel
auxiliary mask input, optical-flow warping of noise on moving objects (moving pixels get fresh noise per frame here;
pass a dynamic mask), and Pi3X / SAM 3 (use Depth Anything 3 and any mask node).

Multi-source (after WorldTour, arXiv 2612.25140, Sec. 3.4, eq. 2, training-free part): extra photos of the same
place, posed in the same Depth Anything 3 run as the shot, join as static sources in WorldTour's priority order
last < ref < sup: a cell is filled by the shot (its time-aligned frame, then its neighbours) first, then by the
reference photos, then by the supporting photos; a lower-priority source only fills cells the higher ones left
empty. A source map records which source filled each pixel and where sources disagree in depth (their nearest
surfaces differ by more than the depth tolerance). WorldTour feeds the separate projections and the source map to a
trained Lyra 2.0 adapter and lets the model sort out appearance; training-free, supporting photos can instead be
colour-matched to the reference (per-channel mean / std) before splatting.

Details the paper leaves open, chosen here: source noise for frame f is the frame f-1 noise carried along the static
reprojection (each sample used once), which equals Go-with-the-Flow on static scenes; latent frame t of a video VAE
with 4x temporal compression is taken at pixel frame 4t (the first latent frame at frame 0); intrinsics are rescaled
when Depth Anything 3 reports them at its processing resolution.
"""

import math

import torch
import torch.nn.functional as F

LOG = "[SurfShot]"


# ----------------------------------------------------------------------------- geometry

def _default_K(H, W, fov_deg=60.0):
    f = 0.5 * W / math.tan(math.radians(fov_deg) / 2)
    return torch.tensor([[f, 0.0, (W - 1) / 2.0], [0.0, f, (H - 1) / 2.0], [0.0, 0.0, 1.0]])


def parse_geometry(geom, H, W, fov_deg=60.0):
    """DA3_GEOMETRY -> depth [T,H,W], K [T,3,3] (pixel units at H,W), w2c [T,4,4], sky [T,H,W] or None."""
    depth = geom["depth"].float()
    T = depth.shape[0]
    if depth.shape[-2:] != (H, W):
        depth = F.interpolate(depth[:, None], size=(H, W), mode="nearest")[:, 0]
    if "intrinsics" in geom and float(geom["intrinsics"][0][:, 0, 0].min()) > 2.0:
        K = geom["intrinsics"][0].float().clone()
        # Depth Anything 3 reports K at its processing size; rescale to the frames. Sources that already give
        # K at the frame size (GenMap Geometry) set "intrinsics_at_frames" and are only rescaled on a size change.
        if geom.get("intrinsics_at_frames"):
            Hd, Wd = geom["depth"].shape[-2:]
            if (Hd, Wd) != (H, W):
                K[:, 0] *= W / Wd
                K[:, 1] *= H / Hd
        for i in range(0 if geom.get("intrinsics_at_frames") else K.shape[0]):
            cx, cy = float(K[i, 0, 2]), float(K[i, 1, 2])
            sx = (W - 1) / (2 * cx) if cx > 1 else 1.0
            sy = (H - 1) / (2 * cy) if cy > 1 else 1.0
            if abs(sx - 1) > 0.02 or abs(sy - 1) > 0.02:
                K[i, 0] *= sx
                K[i, 1] *= sy
    else:
        K = _default_K(H, W, fov_deg)[None].repeat(T, 1, 1)
    if "extrinsics" in geom:
        E = geom["extrinsics"][0].float()
        w2c = torch.eye(4)[None].repeat(T, 1, 1)
        w2c[:, :3, :4] = E[:, :3, :4]
        if not torch.isfinite(w2c).all():
            w2c = torch.eye(4)[None].repeat(T, 1, 1)
    else:
        w2c = torch.eye(4)[None].repeat(T, 1, 1)
    sky = None
    if "sky" in geom:
        sky = geom["sky"].float()
        if sky.shape[-2:] != (H, W):
            sky = F.interpolate(sky[:, None], size=(H, W), mode="nearest")[:, 0]
    return depth, K, w2c, sky


def _rot(axis, deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    if axis == "x":
        return torch.tensor([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=torch.float32)
    if axis == "y":
        return torch.tensor([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=torch.float32)
    return torch.tensor([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=torch.float32)


def _ease(u, mode):
    if mode == "constant":
        return 1.0
    if mode == "linear":
        return u
    return 0.5 - 0.5 * math.cos(math.pi * u)


def camera_path(T, yaw=0.0, pitch=0.0, roll=0.0, dolly=0.0, truck=0.0, pedestal=0.0, zoom=1.0, pivot=1.0,
                ramp="ease", anchor="follow source"):
    """Per-frame camera-local motions [T,4,4] (applied as c2w_target = c2w_source @ M) and zoom factors [T].
    Rotations orbit a pivot `pivot` median depths in front of the camera; translations are in median depths."""
    out, zooms = [], []
    for k in range(T):
        u = _ease(k / max(T - 1, 1), ramp)
        R = _rot("y", yaw * u) @ _rot("x", pitch * u) @ _rot("z", roll * u)
        p = torch.tensor([0.0, 0.0, pivot])
        M = torch.eye(4)
        M[:3, :3] = R
        M[:3, 3] = p - R @ p + torch.tensor([truck * u, pedestal * u, dolly * u])
        out.append(M)
        zooms.append(1.0 + (zoom - 1.0) * u)
    return {"motion": torch.stack(out), "zoom": torch.tensor(zooms), "anchor": anchor}


def resolve_path(T, path):
    """A SURFSHOT_PATH is either move settings (Camera Path node) or precomputed per-frame motions (Box World
    Planner: "motion" [N,4,4], "zoom" [N]); precomputed ones are resampled to T frames by nearest index."""
    if "motion" not in path:
        return camera_path(T, **path)
    M, Z = path["motion"], path["zoom"]
    if M.shape[0] != T:
        idx = torch.round(torch.linspace(0, M.shape[0] - 1, T)).long()
        M, Z = M[idx], Z[idx]
    return dict(path, motion=M, zoom=Z)


def target_cameras(w2c_src, K_src, path, med):
    T = w2c_src.shape[0]
    M = path["motion"].clone()
    if path.get("units", "median depths") != "metres":
        M[:, :3, 3] *= med
    c2w_src = torch.linalg.inv(w2c_src)
    if path.get("anchor") == "first frame":
        c2w_src = c2w_src[:1].repeat(T, 1, 1)
    c2w_t = c2w_src @ M
    K_t = K_src.clone()
    K_t[:, 0, 0] *= path["zoom"]
    K_t[:, 1, 1] *= path["zoom"]
    return torch.linalg.inv(c2w_t), K_t


def unproject(depth, K, w2c):
    """depth [H,W] -> world points [H*W,3]."""
    H, W = depth.shape
    v, u = torch.meshgrid(torch.arange(H, dtype=torch.float32), torch.arange(W, dtype=torch.float32), indexing="ij")
    pix = torch.stack([u, v, torch.ones_like(u)], -1).reshape(-1, 3)
    cam = (pix @ torch.linalg.inv(K).T) * depth.reshape(-1, 1)
    c2w = torch.linalg.inv(w2c)
    return cam @ c2w[:3, :3].T + c2w[:3, 3]


def project(pts, K, w2c):
    cam = pts @ w2c[:3, :3].T + w2c[:3, 3]
    z = cam[:, 2]
    uv = cam @ K.T
    return uv[:, 0] / z.clamp_min(1e-6), uv[:, 1] / z.clamp_min(1e-6), z


def _resample(x, H, W, mode="nearest"):
    if x.shape[-2:] == (H, W):
        return x
    return F.interpolate(x[None, None].float() if x.ndim == 2 else x[None].float(), size=(H, W), mode=mode)[0, 0 if x.ndim == 2 else slice(None)]


def splat_groups(u, v, z, H, W, depth_tol):
    """Nearest-surface selection: returns (cell index, keep mask) for points that land in [0,H)x[0,W) within
    depth_tol (relative) of the nearest depth at their cell."""
    ui, vi = torch.floor(u + 0.5).long(), torch.floor(v + 0.5).long()     # pixel i is centred at coordinate i
    inb = (z > 1e-6) & (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
    cell = vi.clamp(0, H - 1) * W + ui.clamp(0, W - 1)
    zmin = torch.full((H * W,), float("inf"))
    zmin.scatter_reduce_(0, cell[inb], z[inb], reduce="amin")
    keep = inb & (z <= zmin[cell] * (1.0 + depth_tol))
    return cell, keep


def _fill_cracks(img, cov, passes=3):
    """Forward splatting leaves one-pixel cracks where a surface is magnified. Fill an empty pixel from its covered
    3x3 neighbours when at least 4 of the 8 are covered (a straight hole edge has 3, so real disocclusions stay empty)."""
    k = torch.ones(1, 1, 3, 3)
    for _ in range(passes):
        c = cov[None, None]
        n = F.conv2d(c, k, padding=1)[0, 0] - cov
        crack = (cov == 0) & (n >= 4)
        if not bool(crack.any()):
            break
        s = F.conv2d((img * cov[..., None]).permute(2, 0, 1)[:, None], k, padding=1)[:, 0].permute(1, 2, 0)
        img = torch.where(crack[..., None], s / n.clamp_min(1)[..., None], img)
        cov = torch.where(crack, torch.ones_like(cov), cov)
    return img, cov


def match_photo_colors(photos, target):
    """Per-channel mean / std transfer of photos [P, H, W, 3] to the pooled statistics of target [N, H, W, 3]."""
    t = target.reshape(-1, 3).float()
    tm, ts = t.mean(0), t.std(0).clamp_min(1e-4)
    out = []
    for p in photos:
        q = p.reshape(-1, 3).float()
        m, sd = q.mean(0), q.std(0).clamp_min(1e-4)
        out.append(((p - m) / sd * ts + tm).clamp(0, 1))
    return torch.stack(out) if out else photos


# ----------------------------------------------------------------------------- reprojection

class Reshoot:
    """Everything the init node needs: rendered frames, coverage, and the sample->cell map for the noise."""

    def __init__(self, frames, depth, K, w2c, sky, dyn, path, depth_tol=0.02, accumulate=8, sky_fill=True,
                 max_supersample=3):
        T, H, W, _ = frames.shape
        self.T, self.H, self.W = T, H, W
        valid = torch.isfinite(depth) & (depth > 0)
        med = float(depth[valid].median()) if bool(valid.any()) else 1.0
        self.med = med
        self.depth, self.K, self.w2c = depth, K, w2c
        self.sky = sky > 0.5 if sky is not None else torch.zeros(T, H, W, dtype=torch.bool)
        self.dyn = dyn > 0.5 if dyn is not None else torch.zeros(T, H, W, dtype=torch.bool)
        self.w2c_t, self.K_t = target_cameras(w2c, K, path, med)
        self.depth_tol, self.accumulate, self.sky_fill = depth_tol, accumulate, sky_fill
        self.frames = frames
        self.max_supersample = int(max_supersample)
        self.extra = []      # lifted frames (SurfShot Lift) appended after the T source frames
        self.refs = []       # reference photos (multi-source), then supporting photos
        self.sups = []
        self.track = False   # record the source of each cell (source map)
        self._last = None

    def add_photos(self, frames, depth, K, w2c, sky, kind):
        """Append posed photos as static sources (kind 'ref' or 'sup'); they must share the shot's world frame."""
        P = frames.shape[0]
        if P == 0:
            return
        H, W = self.H, self.W
        if frames.shape[1:3] != (H, W):
            frames = torch.stack([_resample(x.permute(2, 0, 1), H, W, "bilinear").permute(1, 2, 0) for x in frames])
        if depth.shape[-2:] != (H, W):
            depth = torch.stack([_resample(x, H, W) for x in depth])
        start = self.frames.shape[0]
        self.frames = torch.cat([self.frames, frames.float()])
        self.depth = torch.cat([self.depth, depth.float()])
        self.K = torch.cat([self.K, K.float()])
        self.w2c = torch.cat([self.w2c, w2c.float()])
        sk = (sky > 0.5) if sky is not None else torch.zeros(P, H, W, dtype=torch.bool)
        if sk.shape[-2:] != (H, W):
            sk = torch.stack([_resample(x.float(), H, W) > 0.5 for x in sk])
        self.sky = torch.cat([self.sky, sk])
        self.dyn = torch.cat([self.dyn, torch.zeros(P, H, W, dtype=torch.bool)])
        ids = list(range(start, start + P))
        (self.refs if kind == "ref" else self.sups).extend(ids)

    def source_class(self, f, k):
        """1 = the shot (time-aligned frame or a neighbour), 2 = reference photo, 3 = supporting photo, 4 = lifted."""
        if f < self.T:
            return 1
        if f in self.refs:
            return 2
        if f in self.sups:
            return 3
        return 4

    def _sources(self, k):
        """Source frames for target frame k: k itself, then static points of neighbours (nearest first)."""
        out = [k]
        for d in range(1, self.accumulate + 1):
            for f in (k - d, k + d):
                if 0 <= f < self.T:
                    out.append(f)
        return out + list(self.refs) + list(self.sups) + list(self.extra)

    def _scaled_K(self, K0, Hs, Ws):
        K = K0.clone()
        K[0] *= Ws / self.W
        K[1] *= Hs / self.H
        K[0, 2] = (K0[0, 2] + 0.5) * Ws / self.W - 0.5
        K[1, 2] = (K0[1, 2] + 0.5) * Hs / self.H - 0.5
        return K

    def _points(self, f, Hs, Ws):
        d = _resample(self.depth[f], Hs, Ws)
        K = self.K[f].clone()
        K[0] *= Ws / self.W
        K[1] *= Hs / self.H
        K[0, 2] = (self.K[f][0, 2] + 0.5) * Ws / self.W - 0.5
        K[1, 2] = (self.K[f][1, 2] + 0.5) * Hs / self.H - 0.5
        sky = _resample(self.sky[f].float(), Hs, Ws) > 0.5
        dyn = _resample(self.dyn[f].float(), Hs, Ws) > 0.5
        ok = torch.isfinite(d) & (d > 0) & ~sky
        return unproject(torch.where(ok, d, torch.ones_like(d)), K, self.w2c[f]), ok.reshape(-1), sky.reshape(-1), dyn.reshape(-1), K

    def _target_K(self, k, Ht, Wt):
        K = self.K_t[k].clone()
        K[0] *= Wt / self.W
        K[1] *= Ht / self.H
        K[0, 2] = (self.K_t[k][0, 2] + 0.5) * Wt / self.W - 0.5
        K[1, 2] = (self.K_t[k][1, 2] + 0.5) * Ht / self.H - 0.5
        return K

    def map_frame(self, k, Hs, Ws, Ht, Wt, footprint=False):
        """Source samples (grid Hs x Ws) -> target cells (grid Ht x Wt) for target frame k.
        Returns dict: frame f -> (sample index LongTensor, cell index LongTensor) after the single-frame rule,
        plus a covered-cell mask and a sky-cell mask."""
        Kt = self._target_K(k, Ht, Wt)
        best_z = torch.full((Ht * Wt,), float("inf"))
        best_f = torch.full((Ht * Wt,), -1, dtype=torch.long)
        cand = {}
        for f in self._sources(k):
            pts, ok, sky, dyn, Ks = self._points(f, Hs, Ws)
            use = ok if f == k else ok & ~dyn
            u, v, z = project(pts, Kt, self.w2c_t[k])
            sid = torch.arange(u.shape[0])
            if footprint:
                # magnified samples cover a square of target pixels, so near surfaces leave no gaps for the
                # surface behind to leak through (the nearest-surface test then sorts them out)
                zs = _resample(self.depth[f], Hs, Ws).reshape(-1)
                mag = (Kt[0, 0] / z.clamp_min(1e-6)) / (Ks[0, 0] / zs.clamp_min(1e-6))
                rad = torch.ceil((mag - 1) / 2).clamp(0, 4).long()
                rad = torch.where(use & (z > 1e-6), rad, torch.zeros_like(rad))
                extra_u, extra_v, extra_z, extra_i = [u], [v], [z], [sid]
                for r in range(1, int(rad.max()) + 1 if rad.numel() else 1):
                    sel = torch.nonzero(rad >= r)[:, 0]
                    if sel.numel() == 0:
                        break
                    for dy in range(-r, r + 1):
                        for dx in range(-r, r + 1):
                            if max(abs(dx), abs(dy)) != r:
                                continue
                            extra_u.append(u[sel] + dx); extra_v.append(v[sel] + dy)
                            extra_z.append(z[sel]); extra_i.append(sel)
                u, v, z, sid = torch.cat(extra_u), torch.cat(extra_v), torch.cat(extra_z), torch.cat(extra_i)
            cell, keep = splat_groups(u, v, z, Ht, Wt, self.depth_tol)
            keep &= use[sid]
            idx = torch.nonzero(keep)[:, 0]
            if idx.numel() == 0:
                continue
            c = cell[idx]
            zf = torch.full((Ht * Wt,), float("inf"))
            zf.scatter_reduce_(0, c, z[idx], reduce="amin")
            # a cell keeps the frame with the nearest surface; the target's own frame wins ties
            better = zf < best_z * (1.0 - 1e-6) if f != k else zf < float("inf")
            if f != k:
                better &= best_f < 0  # neighbours only fill cells the time-aligned frame left empty
            best_z = torch.where(better, zf, best_z)
            best_f = torch.where(better, torch.full_like(best_f, f), best_f)
            cand[f] = (sid[idx], c, z[idx], zf)
        if self.track:
            # nearest surface per source class, for the depth-disagreement flag of the source map
            cls_z = {}
            for f, (_, _, _, zf) in cand.items():
                cl = self.source_class(f, k)
                cls_z[cl] = torch.minimum(cls_z[cl], zf) if cl in cls_z else zf
            self._last = (best_f.clone(), best_z.clone(), cls_z)
        out = {}
        for f, (idx, c, zz, zf) in cand.items():
            sel = (best_f[c] == f) & (zz <= zf[c] * (1.0 + self.depth_tol))
            if bool(sel.any()):
                out[f] = (idx[sel], c[sel])
        covered = best_f >= 0
        sky_cells = torch.zeros(Ht * Wt, dtype=torch.bool)
        if self.sky_fill and bool(self.sky[k].any()):
            sky_cells = self._sky_cells(k, Ht, Wt) & ~covered
        return out, covered, sky_cells

    def _sky_cells(self, k, Ht, Wt):
        Kt = self._target_K(k, Ht, Wt)
        Hs, Ws = Ht, Wt
        _, _, sky, _, Ks = self._points(k, Hs, Ws)
        R = self.w2c_t[k][:3, :3] @ self.w2c[k][:3, :3].T
        v, u = torch.meshgrid(torch.arange(Hs, dtype=torch.float32), torch.arange(Ws, dtype=torch.float32), indexing="ij")
        pix = torch.stack([u, v, torch.ones_like(u)], -1).reshape(-1, 3)[sky]
        d = (pix @ torch.linalg.inv(Ks).T) @ R.T
        uv = d @ Kt.T
        z = uv[:, 2]
        ui = torch.floor(uv[:, 0] / z.clamp_min(1e-6) + 0.5).long()
        vi = torch.floor(uv[:, 1] / z.clamp_min(1e-6) + 0.5).long()
        inb = (z > 0) & (ui >= 0) & (ui < Wt) & (vi >= 0) & (vi < Ht)
        cells = torch.zeros(Ht * Wt, dtype=torch.bool)
        cells[(vi * Wt + ui)[inb]] = True
        return cells

    def _supersample(self, k, H, W):
        """Source samples per target pixel per axis, so magnified surfaces (dolly in, zoom, a near object) splat
        without gaps: the 95th percentile of the magnification of frame k, capped at max_supersample."""
        if self.max_supersample <= 1:
            return 1
        h, w = max(H // 4, 8), max(W // 4, 8)
        pts, ok, _, _, Ks = self._points(k, h, w)
        Kt = self._target_K(k, h, w)
        _, _, zt = project(pts, Kt, self.w2c_t[k])
        zs = _resample(self.depth[k], h, w).reshape(-1)
        good = ok & (zt > 1e-6)
        if not bool(good.any()):
            return 1
        mag = (Kt[0, 0] / zt[good]) / (Ks[0, 0] / zs[good])
        return int(min(self.max_supersample, max(1, math.ceil(float(torch.quantile(mag, 0.95)) - 0.05))))

    def render(self, out_H=None, out_W=None, progress=None):
        """Appearance r [T,H,W,3], coverage [T,H,W]. Nearest surface wins; samples of the winning frame are averaged."""
        H, W = out_H or self.H, out_W or self.W
        imgs, covs = [], []
        self.source_maps = []
        for k in range(self.T):
            ss = self._supersample(k, H, W)
            Hs, Ws = H * ss, W * ss
            m, covered, sky_cells = self.map_frame(k, Hs, Ws, H, W, footprint=True)
            acc = torch.zeros(H * W, 3)
            cnt = torch.zeros(H * W)
            for f, (idx, c) in m.items():
                col = _resample(self.frames[f].permute(2, 0, 1), Hs, Ws, "bilinear").reshape(3, -1).t()
                acc.index_add_(0, c, col[idx])
                cnt.index_add_(0, c, torch.ones_like(c, dtype=torch.float32))
            img = acc / cnt.clamp_min(1)[:, None]
            cov = (cnt > 0).float()
            img, cov = _fill_cracks(img.reshape(H, W, 3), cov.reshape(H, W))
            img, cov = img.reshape(-1, 3), cov.reshape(-1)
            if bool(sky_cells.any()):
                img[sky_cells] = self._sky_colors(k, H, W)[sky_cells]
                cov = torch.where(sky_cells, torch.ones_like(cov), cov)
            imgs.append(img.reshape(H, W, 3))
            covs.append(cov.reshape(H, W))
            if self.track and self._last is not None:
                self.source_maps.append(self._source_map(k, H, W, cov, sky_cells))
            if progress:
                progress(k + 1, self.T)
        return torch.stack(imgs), torch.stack(covs)

    SOURCE_COLORS = torch.tensor([[0.0, 0.0, 0.0],      # hole
                                  [0.25, 0.55, 1.0],    # the shot
                                  [1.0, 0.8, 0.2],      # reference photo
                                  [0.2, 0.85, 0.45],    # supporting photo
                                  [0.75, 0.45, 1.0],    # lifted
                                  [0.55, 0.75, 0.95]])  # sky by direction

    def _source_map(self, k, H, W, cov, sky_cells):
        """[H, W, 4]: class index (0 hole, 1 shot, 2 reference, 3 support, 4 lifted, 5 sky) and a depth-disagree flag."""
        best_f, best_z, cls_z = self._last
        cls = torch.zeros(H * W, dtype=torch.long)
        lut = torch.tensor([0] + [self.source_class(f, k) for f in range(self.frames.shape[0])])
        cls = lut[(best_f + 1).clamp(0)]
        cls = torch.where(best_f >= 0, cls, torch.zeros_like(cls))
        if bool(sky_cells.any()):
            cls = torch.where(sky_cells & (cls == 0), torch.full_like(cls, 5), cls)
        dis = torch.zeros(H * W, dtype=torch.bool)
        for cl, zf in cls_z.items():
            fin = torch.isfinite(zf) & torch.isfinite(best_z)
            dis |= fin & ((zf - best_z).abs() > best_z.abs() * self.depth_tol * 2)
        return torch.stack([cls.float(), dis.float()], -1).reshape(H, W, 2)

    def source_map_image(self):
        """Colour-coded source maps [T, H, W, 3]; depth disagreement is drawn as a red tint."""
        if not getattr(self, "source_maps", None):
            return None
        out = []
        for m in self.source_maps:
            col = self.SOURCE_COLORS[m[..., 0].long().clamp(0, 5)]
            col = torch.where(m[..., 1:2] > 0, col * 0.4 + torch.tensor([0.6, 0.0, 0.0]), col)
            out.append(col)
        return torch.stack(out)

    def _sky_colors(self, k, H, W):
        # backward lookup by direction: target pixel ray -> source pixel (rotation only)
        Kt = self._target_K(k, H, W)
        Ks = self._scaled_K(self.K[k], H, W)
        R = self.w2c[k][:3, :3] @ self.w2c_t[k][:3, :3].T
        v, u = torch.meshgrid(torch.arange(H, dtype=torch.float32), torch.arange(W, dtype=torch.float32), indexing="ij")
        pix = torch.stack([u, v, torch.ones_like(u)], -1).reshape(-1, 3)
        d = (pix @ torch.linalg.inv(Kt).T) @ R.T
        uv = d @ Ks.T
        gx = (uv[:, 0] / uv[:, 2].clamp_min(1e-6) + 0.5) / W * 2 - 1
        gy = (uv[:, 1] / uv[:, 2].clamp_min(1e-6) + 0.5) / H * 2 - 1
        src = _resample(self.frames[k].permute(2, 0, 1), H, W, "bilinear")
        grid = torch.stack([gx, gy], -1).reshape(1, H, W, 2)
        return F.grid_sample(src[None], grid, mode="bilinear", padding_mode="border", align_corners=False)[0].reshape(3, -1).t()

    # ---- noise -----------------------------------------------------------------------------------------------

    def chain_link(self, f, Hs, Ws):
        """For frame f >= 1: which frame f-1 sample each frame-f sample inherits (-1 = fresh). Static, visible
        points only; each earlier sample is used once. Equals flow-warped noise on static scenes."""
        pts, ok, sky, dyn, _ = self._points(f, Hs, Ws)
        Kp = self.K[f - 1].clone()
        Kp[0] *= Ws / self.W
        Kp[1] *= Hs / self.H
        Kp[0, 2] = (self.K[f - 1][0, 2] + 0.5) * Ws / self.W - 0.5
        Kp[1, 2] = (self.K[f - 1][1, 2] + 0.5) * Hs / self.H - 0.5
        u, v, z = project(pts, Kp, self.w2c[f - 1])
        ui, vi = torch.floor(u + 0.5).long(), torch.floor(v + 0.5).long()
        inb = ok & ~dyn & (z > 0) & (ui >= 0) & (ui < Ws) & (vi >= 0) & (vi < Hs)
        prev = torch.full((Hs * Ws,), -1, dtype=torch.long)
        j = (vi * Ws + ui).clamp(0, Hs * Ws - 1)[inb]
        dprev = _resample(self.depth[f - 1], Hs, Ws).reshape(-1)
        vis = z[inb] <= dprev[j] * (1 + self.depth_tol) + 1e-6      # occluded in the earlier frame -> fresh
        src = torch.nonzero(inb)[:, 0][vis]
        j = j[vis]
        order = torch.argsort(j, stable=True)                          # each earlier sample once
        js, ss = j[order], src[order]
        first = torch.ones_like(js, dtype=torch.bool)
        first[1:] = js[1:] != js[:-1]
        prev[ss[first]] = js[first]
        return prev


class SurfNoise:
    """NOISE object for SamplerCustomAdvanced: the SurfShot start state for a video (or image) latent."""

    def __init__(self, reshoot, seed, gamma, beta, sigma_start, appearance, cell_factor, latent_frame_stride):
        self.r, self.seed = reshoot, int(seed)
        self.gamma, self.beta, self.sigma_start = float(gamma), float(beta), float(sigma_start)
        self.appearance = appearance        # latent of the rendered frames [1,C,T',h,w] / [1,C,h,w] or None
        self.coverage = None
        self.cell_factor, self.stride = int(cell_factor), int(latent_frame_stride)

    def _frames_for(self, Tl):
        if Tl == 1:
            return [0]
        stride = self.stride if self.stride > 0 else max(1, round((self.r.T - 1) / (Tl - 1)))
        return [min(t * stride, self.r.T - 1) for t in range(Tl)]

    def warped(self, C, Tl, h, w, gen):
        """Unit-variance surface-anchored noise [C,Tl,h,w] and latent coverage [Tl,h,w].
        Source noise is generated frame by frame and only the frames a target frame can draw from are kept."""
        g = self.cell_factor
        Ht, Wt = h * g, w * g             # target grid (paper: 4x the latent grid per axis)
        Hs, Ws = 2 * Ht, 2 * Wt            # source grid, twice the target grid per axis
        frames = self._frames_for(Tl)
        acc_n = self.r.accumulate
        out = torch.empty(C, Tl, h, w)
        cov = torch.empty(Tl, h, w)
        cell_of = torch.arange(Ht * Wt).reshape(Ht, Wt)
        lat_of = ((cell_of // Wt // g) * w + (cell_of % Wt) // g).reshape(-1)   # target cell -> latent cell
        src = {}
        chain_prev = None

        def make(f):
            n = torch.randn(C, Hs * Ws, generator=gen)
            if f > 0:
                link = self.r.chain_link(f, Hs, Ws)       # carry frame f-1 noise along the static reprojection
                keep = link >= 0
                n[:, keep] = src[f - 1][:, link[keep]]
            src[f] = n

        made = -1
        for t, k in enumerate(frames):
            need_hi = min(self.r.T - 1, k + acc_n)
            while made < need_hi:
                made += 1
                make(made)
                for old in [q for q in src if q < made - 1 and q < k - acc_n]:
                    del src[old]
            m, covered, sky_cells = self.r.map_frame(k, Hs, Ws, Ht, Wt)
            acc = torch.zeros(C, Ht * Wt)
            cnt = torch.zeros(Ht * Wt)
            for f, (idx, c) in m.items():
                if f not in src:          # lifted frame (SurfShot Lift): its own fixed noise, kept for the run
                    src[f] = torch.randn(C, Hs * Ws, generator=gen)
                acc.index_add_(1, c, src[f][:, idx])
                cnt.index_add_(0, c, torch.ones_like(c, dtype=torch.float32))
            cell = acc / cnt.clamp_min(1).sqrt()
            empty = cnt == 0
            if bool(empty.any()):
                cell[:, empty] = torch.randn(C, int(empty.sum()), generator=gen)
            # pool the target cells into latent cells: sum / g keeps unit variance
            pooled = torch.zeros(C, h * w).index_add_(1, lat_of, cell) / g
            out[:, t] = pooled.reshape(C, h, w)
            cv = torch.zeros(h * w).index_add_(0, lat_of, (covered | sky_cells).float()) / (g * g)
            cov[t] = cv.reshape(h, w)
        return out, cov

    def build(self, C, Tl, h, w):
        """Precompute the start state [C,Tl,h,w] (as the NOISE the sampler should receive with an all-zero latent)."""
        gen = torch.Generator().manual_seed(self.seed)
        eps_w, cov = self.warped(C, Tl, h, w, gen)
        eps_i = torch.randn(eps_w.shape, generator=gen)
        g = self.gamma
        eps = ((1 - g) * eps_w + g * eps_i) / math.sqrt((1 - g) ** 2 + g ** 2)
        self.coverage = cov
        x = eps
        if self.appearance is not None:
            r = self.appearance.float()
            r = r[0] if r.ndim == 5 else r[0][:, None]
            if r.shape[1:] != (Tl, h, w):
                r = F.interpolate(r[None], size=(Tl, h, w), mode="trilinear", align_corners=False)[0]
            if self.sigma_start >= 0.999:
                a = (self.beta * cov)[None]
                x = a * r + (1 - a) * eps                          # paper, Eq. 8: the sigma = 1 state
            else:
                # training-free entry at sigma_start s with an all-zero latent: the sampler forms s * noise, so
                # covered cells get noise = eps + (1-s)/s * r (state s*eps + (1-s)*r) and holes eps/s (pure noise)
                s = max(self.sigma_start, 1e-3)
                a = (cov > 0.5).float()[None]
                x = a * (eps + (1 - s) / s * r) + (1 - a) * eps / s
        self.state = x
        self.eps_only = eps
        return x

    def generate_noise(self, input_latent):
        lat = input_latent["samples"]
        nested = getattr(lat, "is_nested", False)
        video = lat.tensors[0] if nested else lat
        x = self.state
        B = video.shape[0]
        tgt = video.shape[2:] if video.ndim == 5 else (1,) + tuple(video.shape[2:])
        if tuple(x.shape[1:]) != tuple(tgt) or x.shape[0] != video.shape[1]:
            raise ValueError(f"{LOG} the latent is {tuple(video.shape)}, the SurfShot state was built for "
                             f"{(1,) + tuple(x.shape)}. Use an empty latent of the rendered frames' size and length.")
        x = x.to(video.dtype)
        x = x.unsqueeze(0).repeat(B, 1, 1, 1, 1) if video.ndim == 5 else x[:, 0].unsqueeze(0).repeat(B, 1, 1, 1)
        if nested:
            import comfy.nested_tensor
            gen = torch.Generator().manual_seed(self.seed + 1)
            rest = [torch.randn(t.shape, generator=gen, dtype=torch.float32).to(t.dtype) for t in lat.tensors[1:]]
            return comfy.nested_tensor.NestedTensor([x] + rest)
        return x
