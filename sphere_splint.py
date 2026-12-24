# sphere_splint.py
#
# Panorama from any text-to-image or text-to-video flow model, after SphereSplint: Fuse the Signal, Not the Noise
# (arXiv 2612.30847; no code released, written from the paper).
#
# A rig of flat views covers the sphere. All views are denoised together, one step at a time, and meet in a state on the
# sphere made of three fields:
#   X  the clean picture, on a lattice (HEALPix points, two per latent pixel)
#   E  white noise on much finer equal-area cells; a view's noise is the sum over its pixel's cells / sqrt(count), so it
#      is exactly white in every view and overlapping views see the same noise
#   C  memory on the same cells: the part of a sampler step that white noise cannot carry
# One step at noise level s, with r = s / (1 - s) and q = r_next / r (0 at the first and last step):
#   1  view = S X + A C;  latent = (1 - s) view + s K E
#   2  the model's clean estimate x0 of every view
#   3  X = least-squares fit of S X to all x0, weighted by each pixel's area and by the view's share of the direction
#      (exp(-|u| / 0.25), most to the most central view), plus 1e-4 on differences between neighbours; 30 iterations
#      from the previous X
#   4  C = share-weighted mean of q^2 (view - x0);  E = q E + sqrt(1 - q^2) fresh noise
#   5  above the freeze level the whole rig turns by about 10 degrees and a small tilt, so no border stays in place
# In the end each view S X is decoded and the pictures are blended with exp(-|u| / 0.1).
#
# Differences. The paper trains a small resampling network per autoencoder and has not released it: S here is the plain
# linear interpolation that the network starts from, which loses more detail each time the rig turns (the paper's
# "triangle resampling" ablation). Interpolation runs between HEALPix rings instead of over triangles. The fit uses conjugate
# gradients on the normal equations (same solution as the paper's LSMR). The tilt is not given: up to 3 degrees here.
# The 22-view rig is the paper's; the 14-view layout is this pack's own.

import math

import torch
import torch.nn.functional as F

import comfy.model_management
import comfy.model_sampling
import comfy.samplers

from .edit_guiders import _guided, _OwnLoop
from .guidance_utils import no_prefix_cache

LOG = "[ZLD][Panorama]"
RIGS = {
    "22 views of 60 degrees (paper)": (60.0, [(45.0 * i, 0.0) for i in range(8)] + [(60.0 * i, 45.0) for i in range(6)]
                                       + [(60.0 * i + 30.0, -45.0) for i in range(6)] + [(0.0, 90.0), (0.0, -90.0)]),
    "14 views of 90 degrees (faster)": (90.0, [(60.0 * i, 0.0) for i in range(6)] + [(120.0 * i, 45.0) for i in range(3)]
                                        + [(120.0 * i + 60.0, -45.0) for i in range(3)] + [(0.0, 90.0), (0.0, -90.0)]),
}


# ------------------------------------------------------------------------------------------------ geometry
# World: x east, y north, z up; yaw 0 looks along +y and turns toward +x. View: x right, y down, z forward.

def rot_z(deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return torch.tensor([[c, s, 0], [-s, c, 0], [0, 0, 1]], dtype=torch.float64)      # turns +y toward +x


def rot_axis(axis, deg):
    a = math.radians(deg)
    x, y, z = axis
    K = torch.tensor([[0, -z, y], [z, 0, -x], [-y, x, 0]], dtype=torch.float64)
    return torch.eye(3, dtype=torch.float64) + math.sin(a) * K + (1 - math.cos(a)) * (K @ K)


def camera(yaw, pitch):
    """Columns = the view's x, y, z axes in the world."""
    p = math.radians(pitch)
    fwd = torch.tensor([0, math.cos(p), math.sin(p)], dtype=torch.float64)
    right = torch.tensor([1.0, 0, 0], dtype=torch.float64)
    down = torch.linalg.cross(fwd, right)
    return rot_z(yaw) @ torch.stack([right, down, fwd], 1)


class Rig:
    def __init__(self, name, fov=0.0, turn=10.0, tilt=3.0, seed=0):
        base, self.dirs = RIGS[name]
        self.fov = float(fov) if fov > 0 else base
        self.turn, self.tilt, self.seed = turn, tilt, seed
        self.cams = torch.stack([camera(*d) for d in self.dirs])

    def tans(self, h, w):
        """tan of the half field of view (x, y); the field of view belongs to the shorter side."""
        t = math.tan(math.radians(self.fov) / 2)
        return t * w / min(h, w), t * h / min(h, w)

    def poses(self, moves):
        """Rig orientation for each of moves + 1 poses; the last one is the upright rig, so decoding needs no record."""
        g = torch.Generator().manual_seed(int(self.seed))
        R = [torch.eye(3, dtype=torch.float64)]
        for _ in range(moves):
            a = float(torch.rand((), generator=g)) * 2 * math.pi
            t = float(torch.rand((), generator=g)) * self.tilt
            yaw = self.turn * (0.8 + 0.4 * float(torch.rand((), generator=g)))
            R.append(rot_axis((math.cos(a), math.sin(a), 0.0), t) @ rot_z(yaw) @ R[-1])
        last = R[-1].T
        return [r @ last for r in R]

    def band(self, i):
        p = self.dirs[i][1]
        return "zenith" if p > 89 else "nadir" if p < -89 else "upper" if p > 20 else "lower" if p < -20 else "positive"


# ------------------------------------------------------------------------------------------------ HEALPix (ring order)

class Healpix:
    def __init__(self, nside, device):
        N = self.nside = int(nside)
        i = torch.arange(1, 4 * N, dtype=torch.float64)
        n = torch.where(i < N, 4 * i, torch.where(i > 3 * N, 4 * (4 * N - i), torch.full_like(i, 4.0 * N)))
        z = torch.where(i < N, 1 - i ** 2 / (3 * N * N), torch.where(i > 3 * N, (4 * N - i) ** 2 / (3 * N * N) - 1, 4 / 3 - 2 * i / (3 * N)))
        first = torch.where((i >= N) & (i <= 3 * N) & ((i + N) % 2 == 1), torch.zeros_like(i), math.pi / n)      # angle of the ring's first point
        self.n = n.long().to(device)
        self.z = z.to(device)
        self.theta = torch.acos(z.clamp(-1, 1)).to(device)
        self.first = first.to(device)
        self.start = torch.cat([torch.zeros(1, dtype=torch.long), n.long().cumsum(0)]).to(device)
        self.count = int(self.start[-1])
        self.device = device

    def points(self, a, b):
        """Directions of cells a..b-1."""
        k = torch.arange(a, b, device=self.device)
        r = torch.searchsorted(self.start, k, right=True) - 1
        phi = self.first[r] + (k - self.start[r]) * (2 * math.pi / self.n[r])
        z = self.z[r]
        s = (1 - z * z).clamp_min(0).sqrt()
        return torch.stack([s * torch.cos(phi), s * torch.sin(phi), z], -1)

    def _in_ring(self, r, phi):
        n = self.n[r]
        u = ((phi - self.first[r]) / (2 * math.pi)) % 1.0 * n
        j = u.floor()
        f = u - j
        j = j.long() % n
        return self.start[r] + j, self.start[r] + (j + 1) % n, f

    def taps(self, d):
        """d [P, 3] unit -> indices [P, 6] and weights [P, 6]: linear along the two rings and between them; past the
        last ring, toward the mean of its four points."""
        theta = torch.acos(d[:, 2].clamp(-1, 1))
        phi = torch.atan2(d[:, 1], d[:, 0])
        up = torch.searchsorted(self.theta, theta.contiguous()) - 1        # ring above, -1 = past the first one
        top, bottom = up < 0, up >= len(self.theta) - 1
        r0 = up.clamp(0, len(self.theta) - 1)
        r1 = (up + 1).clamp(0, len(self.theta) - 1)
        t0 = torch.where(top, torch.zeros_like(theta), self.theta[r0])
        t1 = torch.where(bottom, torch.full_like(theta, math.pi), self.theta[r1])
        f = ((theta - t0) / (t1 - t0).clamp_min(1e-12)).clamp(0, 1)
        a0, a1, g0 = self._in_ring(r0, phi)
        b0, b1, g1 = self._in_ring(r1, phi)
        idx = torch.stack([a0, a1, b0, b1, a0, a0], 1)
        w = torch.stack([(1 - f) * (1 - g0), (1 - f) * g0, f * (1 - g1), f * g1, torch.zeros_like(f), torch.zeros_like(f)], 1)
        for cap, base, pole, ra, rb, g in ((top, 0, 1 - f, b0, b1, g1), (bottom, self.count - 4, f, a0, a1, g0)):
            if bool(cap.any()):
                p = pole[cap]
                ring = torch.stack([ra[cap], rb[cap]], 1)
                quad = base + torch.arange(4, device=self.device).expand(int(cap.sum()), 4)
                idx[cap] = torch.cat([ring, quad], 1)
                w[cap] = torch.cat([((1 - p) * (1 - g[cap]))[:, None], ((1 - p) * g[cap])[:, None], (p / 4)[:, None].expand(-1, 4)], 1)
        return idx, w.float()

    def edges(self):
        """Neighbour pairs: along each ring, and to the nearest point of the next ring."""
        k = torch.arange(self.count, device=self.device)
        r = torch.searchsorted(self.start, k, right=True) - 1
        j = k - self.start[r]
        along = self.start[r] + (j + 1) % self.n[r]
        phi = self.first[r] + j * (2 * math.pi / self.n[r])
        m = r < len(self.n) - 1
        a, b, g = self._in_ring(r[m] + 1, phi[m])
        return torch.cat([k, k[m]]), torch.cat([along, torch.where(g > 0.5, b, a)])


# ------------------------------------------------------------------------------------------------ operators

def solid_angle(tx, ty):
    return 4 * math.asin(tx * ty / math.sqrt((1 + tx * tx) * (1 + ty * ty)))


class Sphere:
    """Grids and the per-pose operators for views of h x w latent pixels."""

    def __init__(self, rig, h, w, per_pixel=16.0, density=2.0, tau=0.25, device="cpu"):
        self.rig, self.h, self.w, self.tau, self.device = rig, h, w, tau, device
        self.tx, self.ty = rig.tans(h, w)
        px = solid_angle(self.tx, self.ty) / (h * w)
        side = lambda k: max(1, int(math.ceil(math.sqrt(k * 4 * math.pi / px / 12))))
        self.lat, self.fine = Healpix(side(density), device), Healpix(side(per_pixel), device)
        self.scale = min(self.tx, self.ty)
        ys, xs = torch.meshgrid((torch.arange(h, device=device, dtype=torch.float64) + 0.5) / h * 2 - 1,
                                (torch.arange(w, device=device, dtype=torch.float64) + 0.5) / w * 2 - 1, indexing="ij")
        ray = torch.stack([xs * self.tx, ys * self.ty, torch.ones_like(xs)], -1).reshape(-1, 3)
        self.area = (ray.norm(dim=1) ** -3)
        self.area = (self.area / self.area.mean()).float()
        self.ray = F.normalize(ray, dim=1)
        self.ea, self.eb = self.lat.edges()

    def _where(self, cam, d):
        """Directions -> (visible, x, y in half-field units of the shorter side, |u|)."""
        p = d @ cam.to(d)
        z = p[:, 2].clamp_min(1e-9)
        x, y = p[:, 0] / z, p[:, 1] / z
        see = (p[:, 2] > 1e-6) & (x.abs() < self.tx) & (y.abs() < self.ty)
        return see, x, y, (x * x + y * y).sqrt() / self.scale

    def pose(self, R):
        cams = [R @ c for c in self.rig.cams]
        V, P = len(cams), self.h * self.w
        out = {"taps": [], "weight": [], "cells": [], "pix": [], "count": [], "share": []}
        for c in cams:
            d = self.ray @ c.to(self.ray).T
            out["taps"].append(self.lat.taps(d))
            own = None
            tot = torch.zeros(P, device=self.device, dtype=torch.float64)
            for e in cams:
                see, _, _, u = self._where(e, d)
                s = torch.exp(-u / self.tau) * see
                tot += s
                if e is c:
                    own = torch.exp(-u / self.tau)
            out["weight"].append(((own / tot.clamp_min(1e-300)).clamp(max=1).float() * self.area))
        den = torch.zeros(self.fine.count, device=self.device)
        cells, pix, share = [[] for _ in cams], [[] for _ in cams], [[] for _ in cams]
        for a in range(0, self.fine.count, 2_000_000):
            b = min(self.fine.count, a + 2_000_000)
            d = self.fine.points(a, b)
            for v, c in enumerate(cams):
                see, x, y, u = self._where(c, d)
                i = torch.nonzero(see)[:, 0]
                col = ((x[i] / self.tx + 1) / 2 * self.w).long().clamp(0, self.w - 1)
                row = ((y[i] / self.ty + 1) / 2 * self.h).long().clamp(0, self.h - 1)
                s = torch.exp(-u[i] / self.tau).float()
                cells[v].append(i + a)
                pix[v].append(row * self.w + col)
                share[v].append(s)
                den.index_add_(0, i + a, s)
        for v in range(V):
            out["cells"].append(torch.cat(cells[v]))
            out["pix"].append(torch.cat(pix[v]))
            out["share"].append(torch.cat(share[v]))
            out["count"].append(torch.bincount(out["pix"][v], minlength=P).float())
        out["den"] = den
        return out

    # fields are [cells or points, K]; views [pixels, K]
    def sample(self, op, v, X):
        i, w = op["taps"][v]
        return (X[i] * w[..., None]).sum(1)

    def splat(self, op, v, Y, out):
        i, w = op["taps"][v]
        for t in range(i.shape[1]):
            out.index_add_(0, i[:, t], Y * w[:, t, None])
        return out

    def gather(self, op, v, field, power, chunk=4_000_000):
        """Sum of the cells in each pixel / count ** power."""
        c, p = op["cells"][v], op["pix"][v]
        out = field.new_zeros(self.h * self.w, field.shape[1])
        for a in range(0, len(c), chunk):
            out.index_add_(0, p[a:a + chunk], field[c[a:a + chunk]])
        return out / op["count"][v].clamp_min(1)[:, None] ** power

    def fuse(self, op, targets, X, lam=1e-4, iters=30):
        """min_X sum_v |W^1/2 (S_v X - x0_v)|^2 + lam |D X|^2 by conjugate gradients from X."""
        def A(x):
            out = torch.zeros_like(x)
            for v in range(len(targets)):
                self.splat(op, v, self.sample(op, v, x) * op["weight"][v][:, None], out)
            e = lam * (x[self.ea] - x[self.eb])
            return out.index_add_(0, self.ea, e).index_add_(0, self.eb, -e)
        b = torch.zeros_like(X)
        for v, y in enumerate(targets):
            self.splat(op, v, y * op["weight"][v][:, None], b)
        r = b - A(X)
        p, rs = r.clone(), r.square().sum(0)
        stop = 1e-12 * b.square().sum(0).clamp_min(1e-20)
        for _ in range(iters):
            live = rs > stop
            if not bool(live.any()):
                break
            q = A(p)
            alpha = torch.where(live, rs / (p * q).sum(0).clamp_min(1e-30), torch.zeros_like(rs))
            X = X + alpha * p
            r = r - alpha * q
            new = r.square().sum(0)
            p = r + torch.where(live, new / rs.clamp_min(1e-30), torch.zeros_like(rs)) * p
            rs = new
        return X


class PanoramaGuider(comfy.samplers.CFGGuider):
    def __init__(self, model_patcher, rig, freeze=0.6, per_pixel=16.0, at_once=1):
        super().__init__(model_patcher)
        self.rig, self.freeze, self.per_pixel, self.at_once = rig, freeze, per_pixel, max(1, int(at_once))

    def inner_sample(self, noise, latent_image, device, sampler, sigmas, denoise_mask, callback, disable_pbar, seed, latent_shapes=None):
        if latent_shapes is not None and len(latent_shapes) > 1:
            raise ValueError(f"{LOG} audio-video latents are not supported; use an image or a video-only model")
        if noise.shape[0] != 1:
            raise ValueError(f"{LOG} connect an empty latent of batch size 1: it is the size of one view")
        if not isinstance(self.inner_model.model_sampling, comfy.model_sampling.CONST):
            raise ValueError(f"{LOG} needs a flow model (FLUX, Qwen-Image, Krea 2, Wan and similar)")
        self.rig.seed = int(seed or 0)
        return super().inner_sample(noise, latent_image, device, _OwnLoop(self._loop), sigmas, denoise_mask, callback, disable_pbar, seed,
                                    latent_shapes=latent_shapes)

    def _loop(self, model_wrap, sigmas, extra_args, callback, noise, latent):
        mo = no_prefix_cache(extra_args.get("model_options", {}))
        ms = self.inner_model.model_sampling
        shape, dev = noise.shape, noise.device
        h, w = shape[-2:]
        K = noise[0].numel() // (h * w)
        sp = Sphere(self.rig, h, w, self.per_pixel, device=dev)
        V = len(self.rig.dirs)
        flat = lambda t: t.reshape(-1, h * w).T.float()
        lift = lambda t: t.T.reshape(1, *shape[1:])
        bands = [self.rig.band(v) for v in range(V)]
        near = {"zenith": ("zenith", "upper"), "nadir": ("nadir", "lower"), "upper": ("upper",), "lower": ("lower",), "positive": ()}
        conds = [next((self.conds[b] for b in near[k] if b in self.conds), self.conds["positive"]) for k in bands]
        neg = self.conds.get("negative")
        sig = [min(float(s), 0.9999) for s in sigmas]
        n = len(sig) - 1
        if sig[0] < 0.9:
            print(f"{LOG} the schedule starts at noise level {sig[0]:.2f}; panoramas start from pure noise, so use the full schedule")
        moves = sum(1 for i in range(n - 1) if sig[i] > self.freeze) if self.rig.turn or self.rig.tilt else 0
        poses = self.rig.poses(moves)
        g = torch.Generator(device="cpu").manual_seed(self.rig.seed)

        def white():
            out = torch.empty(sp.fine.count, K, device=dev)
            for a in range(0, sp.fine.count, 500_000):
                m = min(500_000, sp.fine.count - a)
                out[a:a + m] = torch.randn(m, K, generator=g).to(dev)
            return out
        X, C, E = torch.zeros(sp.lat.count, K, device=dev), None, white()
        print(f"{LOG} {V} views of {w}x{h} latent pixels, {sp.lat.count} lattice points, {sp.fine.count} noise cells "
              f"({E.numel() * 4 / 2**30:.2f} GB each for noise and memory), {moves} rig moves")
        op, at = None, -1
        for i in range(n):
            comfy.model_management.throw_exception_if_processing_interrupted()
            pose = min(i, moves)
            if pose != at:
                op, at = sp.pose(poses[pose]), pose
                if i == 0 and float(op["den"].min()) <= 0:
                    raise ValueError(f"{LOG} the views leave {100 * float((op['den'] <= 0).float().mean()):.1f}% of the sphere uncovered; use a larger field of view")
            s, s1 = sig[i], sig[i + 1]
            q = 0.0 if i == 0 or i == n - 1 or s1 <= 0 else (s1 / (1 - s1)) / (s / (1 - s))
            seen = [sp.sample(op, v, X) + (sp.gather(op, v, C, 1.0) if C is not None else 0) for v in range(V)]
            x0 = [None] * V
            groups = {}
            for v in range(V):
                groups.setdefault(id(conds[v]), []).append(v)
            for vs in groups.values():
                for a in range(0, len(vs), self.at_once):
                    part = vs[a:a + self.at_once]
                    x = torch.cat([ms.noise_scaling(sigmas[i].clamp(max=0.9999), lift(sp.gather(op, v, E, 0.5)), lift(seen[v])) for v in part])
                    d = _guided(self.inner_model, conds[part[0]], neg, self.cfg, x.to(noise.dtype), sigmas[i] * x.new_ones([len(part)]), mo)
                    for v, y in zip(part, d):
                        x0[v] = flat(y)
            X = sp.fuse(op, x0, X)
            if q > 0:
                C = torch.zeros(sp.fine.count, K, device=dev)
                for v in range(V):
                    c = op["cells"][v]
                    C.index_add_(0, c, (q * q * (seen[v] - x0[v]))[op["pix"][v]] * op["share"][v][:, None])
                C /= op["den"].clamp_min(1e-30)[:, None]
                E = q * E + math.sqrt(1 - q * q) * white()
            else:
                C = None
                if i < n - 1:
                    E = white()
            if callback is not None:
                callback(i, lift(sp.sample(op, 0, X)), lift(seen[0]), n)
        return torch.cat([lift(sp.sample(op, v, X)) for v in range(V)])


def blend(images, rig, width, tau=0.1, device=None):
    """images: iterable of [F, H, W, 3] per view -> equirectangular [F, width / 2, width, 3], north up, yaw 0 in the middle."""
    W, H = int(width), int(width) // 2
    device = device or "cpu"
    ph = ((torch.arange(W, device=device, dtype=torch.float64) + 0.5) / W - 0.5) * 2 * math.pi
    th = (0.5 - (torch.arange(H, device=device, dtype=torch.float64) + 0.5) / H) * math.pi
    d = torch.stack([torch.cos(th)[:, None] * torch.sin(ph)[None], torch.cos(th)[:, None] * torch.cos(ph)[None],
                     torch.sin(th)[:, None].expand(H, W)], -1)
    total = torch.zeros(H, W, device=device)
    out = None
    for v, img in enumerate(images):
        h, w = img.shape[1:3]
        tx, ty = rig.tans(h, w)
        p = d @ rig.cams[v].to(d)
        z = p[..., 2].clamp_min(1e-9)
        x, y = p[..., 0] / z, p[..., 1] / z
        see = (p[..., 2] > 1e-6) & (x.abs() < tx) & (y.abs() < ty)
        k = (torch.exp(-(x * x + y * y).sqrt() / min(tx, ty) / tau) * see).float()
        grid = torch.stack([x / tx, y / ty], -1).float()[None]
        if out is None:
            out = torch.zeros(img.shape[0], H, W, 3)
        for f in range(img.shape[0]):
            s = F.grid_sample(img[f:f + 1, ..., :3].permute(0, 3, 1, 2).float().to(device), grid.clamp(-2, 2), mode="bilinear",
                              padding_mode="border", align_corners=False)[0].permute(1, 2, 0)
            out[f] += (s * k[..., None]).cpu()
        total += k
    return (out / total.clamp_min(1e-30).cpu()[None, ..., None]).clamp(0, 1)


def decode(vae, samples, rig, width):
    s = samples["samples"]
    if s.shape[0] != len(rig.dirs):
        raise ValueError(f"{LOG} expected {len(rig.dirs)} views from Panorama Guider, got a batch of {s.shape[0]}")

    def views():
        for v in range(s.shape[0]):
            img = vae.decode(s[v:v + 1])
            yield img.reshape(-1, *img.shape[-3:])
    return blend(views(), rig, width, device=comfy.model_management.get_torch_device())
