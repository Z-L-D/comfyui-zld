# pano_memory.py
#
# World memory panorama, after WorldShop (arXiv 2612.41455, training-free editing of a world model's memory). The frames a camera saw while turning are merged into one
# panorama; an image model edits that once; the edit is then written back into every frame and into the stored latent:
#   panorama   P(w) = sum w_i F_i / sum w_i,   w_i = (phi_i + 1e-3)^64,  phi 1 at the centre of a frame and 0 at its border, so the
#              most central view wins and nothing ghosts
#   write-back F'_i = (1 - a_i) F_i + a_i P'(i)    a_i = edit mask seen from frame i
#   latent     z_j += Enc(F') - Enc(F) for the latent frames whose pictures the mask touches (a > 0.01); the others stay bit-identical
# Panorama 2880 x 1440 in the paper.
#
# Differences: camera turns come from a planned path, or are measured by sliding the frames over each other on a cylinder (the paper matches SIFT
# points and keeps the yaw); both share its assumption that the camera only turns. Where the edit happened is read from pixel differences, or
# from a mask you connect (the paper finds boxes with Grounding DINO first). The paper writes into WorldPlay's running
# memory; here the changed frames and latent feed whatever continues the clip.

import math

import torch
import torch.nn.functional as F

from .surface_memory import fill_holes

LOG = "[ZLD][PanoMemory]"


def rot(yaw, pitch=0.0):
    """Camera-to-world, x right, y down, z forward; positive yaw turns right, positive pitch looks up."""
    a, b = math.radians(yaw), math.radians(pitch)
    Y = torch.tensor([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
    X = torch.tensor([[1, 0, 0], [0, math.cos(b), -math.sin(b)], [0, math.sin(b), math.cos(b)]])
    return (Y @ X).float()


def yaw_of(R):
    return math.degrees(math.atan2(float(R[0, 2]), float(R[2, 2])))


def _cylinder(im, fov, w):
    """[N,1,h,W] -> cylinder where a turn is a sideways shift: [N,1,h,w], covering the frame's own field of view."""
    N, _, H, W = im.shape
    f = 0.5 * W / math.tan(math.radians(fov) / 2)
    a = (torch.arange(w, dtype=torch.float32) + 0.5) / w * math.radians(fov) - math.radians(fov) / 2
    x = torch.tan(a) * f / (W / 2)
    y = (torch.arange(H, dtype=torch.float32) + 0.5) / H * 2 - 1
    g = torch.stack([x[None].expand(H, -1), y[:, None] / torch.cos(a)[None]], -1)
    return F.grid_sample(im, g[None].expand(N, -1, -1, -1).to(im), align_corners=False)


def measure_yaw(images, fov, max_turn=None, w=512):
    """Yaw per frame, degrees, relative to the first. Neighbouring frames are slid over each other; the best overlap correlation wins."""
    g = images[..., :3].mean(-1)[:, None].float()
    s = min(1.0, 160 / g.shape[-2])
    g = F.interpolate(g, scale_factor=s, mode="area") if s < 1 else g
    c = _cylinder(g, fov, w)
    k = int(math.ceil(c.shape[-2] * (1 - math.cos(math.radians(min(fov, 140)) / 2)) / 2)) + 1     # rows that are inside the picture at every angle
    c = c[:, :, k:c.shape[-2] - k]
    c = c - F.avg_pool2d(c, 31, 1, 15, count_include_pad=False)
    c = c[:, 0, :, 15:-15]                                                            # the average has nothing to lean on at the sides
    w0, w = w, c.shape[-1]
    lim = int(w * 0.6) if max_turn is None else max(2, int(max_turn / fov * w0))
    out = [0.0]
    for a, b in zip(c[:-1], c[1:]):
        best, sc = 0, []
        for d in range(-lim, lim + 1):
            p, q = (a[:, d:], b[:, :w - d]) if d >= 0 else (a[:, :w + d], b[:, -d:])
            sc.append(float((p * q).sum() / (p.norm() * q.norm()).clamp_min(1e-9)))
        i = max(range(len(sc)), key=sc.__getitem__)
        best = i - lim
        if 0 < i < len(sc) - 1:
            l, m, r = sc[i - 1], sc[i], sc[i + 1]
            den = l - 2 * m + r
            best += 0.5 * (l - r) / den if abs(den) > 1e-9 else 0.0
        out.append(out[-1] + best / w0 * fov)
    return out


def _focal(W, fov):
    return 0.5 * W / math.tan(math.radians(fov) / 2)


def to_view(pano, R, fov, W, H, mode="bilinear"):
    """Full equirectangular [C, h, w] (yaw 0 in the middle) seen by a camera: [C, H, W]."""
    f = _focal(W, fov)
    y, x = torch.meshgrid(torch.arange(H, device=pano.device) + 0.5, torch.arange(W, device=pano.device) + 0.5, indexing="ij")
    d = torch.stack([(x - W / 2) / f, (y - H / 2) / f, torch.ones_like(x)], -1) @ R.to(pano).T
    lon = torch.atan2(d[..., 0], d[..., 2])
    lat = torch.atan2(-d[..., 1], d[..., [0, 2]].norm(dim=-1))
    pad = 2
    p = torch.cat([pano[..., -pad:], pano, pano[..., :pad]], -1)                      # the seam at the back
    w = pano.shape[-1]
    u = ((lon / (2 * math.pi) + 0.5) * w + pad) / (w + 2 * pad) * 2 - 1
    v = 1 - (lat / math.pi + 0.5) * 2
    return F.grid_sample(p[None], torch.stack([u, v], -1)[None].to(p), mode=mode, padding_mode="border", align_corners=False)[0]


def build(images, Rs, fov, width=2880, device="cpu", power=64, floor=1e-3):
    """-> panorama [H, W, 3], observed [H, W]"""
    N, H, W = images.shape[:3]
    h, w = width // 2, width
    lat = (0.5 - (torch.arange(h, device=device) + 0.5) / h) * math.pi
    lon = ((torch.arange(w, device=device) + 0.5) / w - 0.5) * 2 * math.pi
    d = torch.stack([torch.cos(lat)[:, None] * torch.sin(lon)[None], -torch.sin(lat)[:, None].expand(-1, w), torch.cos(lat)[:, None] * torch.cos(lon)[None]], -1)
    f = _focal(W, fov)
    num, den = torch.zeros(h, w, 3, device=device), torch.zeros(h, w, device=device)
    for i in range(N):
        c = d @ Rs[i].to(d)
        z = c[..., 2]
        u, v = c[..., 0] / z.clamp_min(1e-6) * f / (W / 2), c[..., 1] / z.clamp_min(1e-6) * f / (H / 2)
        m = (z > 1e-6) & (u.abs() < 1) & (v.abs() < 1)
        ys, xs = torch.nonzero(m, as_tuple=True)
        if not len(ys):
            continue
        phi = (1 - u[ys, xs].abs()) * (1 - v[ys, xs].abs())
        k = ((phi + floor).double() ** power).clamp_min(1e-300)
        s = F.grid_sample(images[i, ..., :3].to(device).permute(2, 0, 1)[None].float(), torch.stack([u[ys, xs], v[ys, xs]], -1)[None, None], align_corners=False,
                          padding_mode="border")[0, :, 0].T
        # running weighted mean that survives weights of very different size
        t = den[ys, xs].double() + k
        a = (k / t).float()
        num[ys, xs] = num[ys, xs] + a[:, None] * (s - num[ys, xs])
        den = den.double()
        den[ys, xs] = t
    return num, den > 0


def _to16(a, b, n):
    """Widen a..b to a multiple of 16 inside 0..n."""
    size = min(n, (b - a + 15) // 16 * 16)
    a = max(0, min(a, n - size))
    return a, a + size


def crop_box(seen):
    """(shift, y0, y1, x0, x1): roll the panorama by -shift so that the seen part is in one piece, then cut."""
    h, w = seen.shape
    cols = seen.any(0)
    if bool(cols.all()):
        shift = 0
        x0, x1 = 0, w
    else:
        idx = torch.nonzero(~cols)[:, 0].tolist()
        best, start, prev, run = 0, 0, None, 0
        for i in idx + [j + w for j in idx]:                                          # longest empty stretch, around the back
            run = run + 1 if prev is not None and i == prev + 1 else 1
            if run > best and run <= w:
                best, start = run, i - run + 1
            prev = i
        shift = (start + best) % w
        x0, x1 = 0, w - best
    rows = torch.nonzero(seen.any(1))[:, 0]
    y0, y1 = int(rows[0]), int(rows[-1]) + 1
    y0, y1 = _to16(y0, y1, h)
    x0, x1 = _to16(x0, x1, w)
    return shift, y0, y1, x0, x1


def make(images, Rs, fov, width=2880, device="cpu", crop=True):
    pano, seen = build(images, Rs, fov, width, device)
    box = crop_box(seen) if crop else (0, 0, width // 2, 0, width)
    s, y0, y1, x0, x1 = box
    p, m = torch.roll(pano, -s, 1)[y0:y1, x0:x1], torch.roll(seen, -s, 1)[y0:y1, x0:x1].float()
    p = fill_holes(p, m).clamp(0, 1).cpu()
    return p, m.cpu(), {"frames": images[..., :3], "R": Rs, "fov": float(fov), "width": int(width), "box": box, "pano": p, "seen": m.cpu()}


def full(mem, part):
    """A cut [C, h, w] back into the whole sphere."""
    s, y0, y1, x0, x1 = mem["box"]
    out = part.new_zeros(part.shape[0], mem["width"] // 2, mem["width"])
    out[:, y0:y1, x0:x1] = part
    return torch.roll(out, s, 2)


def _odd(r):
    return 2 * max(0, int(r)) + 1


def edit_mask(before, after, seen, threshold=0.06, grow=12, soften=8, region=None):
    """Soft mask [h, w] of what changed."""
    if region is not None:
        m = region.float()
    else:
        d = (after - before).abs().amax(-1)
        k = _odd(1)
        d = F.avg_pool2d(d[None, None], k, 1, k // 2, count_include_pad=False)[0, 0]
        m = (d > threshold).float()
        m = -F.max_pool2d(-m[None, None], 3, 1, 1)[0, 0]                              # drop specks
    if grow > 0:
        m = F.max_pool2d(m[None, None], _odd(grow), 1, grow)[0, 0]
    if soften > 0:
        for _ in range(2):
            m = F.avg_pool2d(m[None, None], _odd(soften), 1, soften, count_include_pad=False)[0, 0]
    return m.clamp(0, 1) * seen


def write_back(mem, edited, region=None, whole=False, threshold=0.06, grow=12, soften=8, device="cpu"):
    """-> frames [N,H,W,3], alpha [N,H,W], panorama mask [h,w]"""
    before, seen = mem["pano"], mem["seen"]
    e = edited[..., :3].float()
    if e.shape[:2] != before.shape[:2]:
        e = F.interpolate(e.permute(2, 0, 1)[None], size=before.shape[:2], mode="bicubic", antialias=True)[0].permute(1, 2, 0).clamp(0, 1)
    if region is not None and region.shape != before.shape[:2]:
        region = F.interpolate(region[None, None].float(), size=before.shape[:2], mode="bilinear")[0, 0]
    m = seen.clone() if whole else edit_mask(before, e, seen, threshold, grow, soften, region)
    P, M = full(mem, e.permute(2, 0, 1)).to(device), full(mem, m[None]).to(device)
    S = full(mem, seen[None]).to(device)
    out, al = [], []
    H, W = mem["frames"].shape[1:3]
    for im, R in zip(mem["frames"], mem["R"]):
        a = to_view(M, R, mem["fov"], W, H)[0]
        if whole:                                                                     # hairline gaps at the rim of the seen area
            a = (a > 0.5).float()
        a = a * (to_view(S, R, mem["fov"], W, H)[0] > 0.99)
        v = to_view(P, R, mem["fov"], W, H).permute(1, 2, 0)
        out.append(((1 - a[..., None]) * im.to(v) + a[..., None] * v).clamp(0, 1).cpu())
        al.append(a.cpu())
    return torch.stack(out), torch.stack(al), m


def frames_per_latent(n_frames, n_latent):
    """Picture indices behind each latent frame."""
    if n_latent == n_frames:
        return [[i] for i in range(n_frames)]
    if n_latent == 1:
        return [list(range(n_frames))]
    if (n_latent - 1) and (n_frames - 1) % (n_latent - 1) == 0:                       # Wan 4, LTX 8
        s = (n_frames - 1) // (n_latent - 1)
        return [[0]] + [list(range(s * j - s + 1, s * j + 1)) for j in range(1, n_latent)]
    e = [round(i * n_frames / n_latent) for i in range(n_latent + 1)]                 # MiniMax H3's uneven groups: neighbours included
    return [list(range(max(0, a - 2), min(n_frames, max(b, a + 1) + 2))) for a, b in zip(e[:-1], e[1:])]


def update_latent(latent, vae, before, after, alpha, eps=0.01):
    z = latent["samples"]
    parts = list(z.tensors) if getattr(z, "is_nested", False) else [z]
    v = parts[0]
    five = v.ndim == 5
    T = v.shape[2] if five else v.shape[0]
    n = before.shape[0]
    d = vae.encode(after) - vae.encode(before)
    if d.shape[-2:] != v.shape[-2:] or (five and d.shape[2] != T) or (not five and d.shape[0] != T):
        raise ValueError(f"{LOG} the latent is {tuple(v.shape)}, the frames encode to {tuple(d.shape)}. Connect the latent these frames were decoded from.")
    hit = [j for j, g in enumerate(frames_per_latent(n, T)) if float(alpha[g].max()) > eps]
    out = v.clone()
    for j in hit:
        if five:
            out[:, :, j] += d[:, :, j].to(out)
        else:
            out[j] += d[j].to(out)
    parts[0] = out
    if getattr(z, "is_nested", False):
        import comfy.nested_tensor
        z = comfy.nested_tensor.NestedTensor(parts)
    else:
        z = out
    return dict(latent, samples=z), hit


def views(mem, Rs, W, H, fov=None, edited=None, device="cpu"):
    """The remembered panorama seen along another camera path: canvas [T,H,W,3], coverage [T,H,W]."""
    p = mem["pano"] if edited is None else edited
    P, S = full(mem, p.permute(2, 0, 1)).to(device), full(mem, mem["seen"][None]).to(device)
    c, m = [], []
    for R in Rs:
        c.append(to_view(P, R, fov or mem["fov"], W, H).permute(1, 2, 0).clamp(0, 1).cpu())
        m.append((to_view(S, R, fov or mem["fov"], W, H)[0] > 0.99).float().cpu())
    return torch.stack(c), torch.stack(m)
