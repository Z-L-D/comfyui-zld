# stereo.py
#
# Stereo Branch Sampler: a training-free right eye for any image or video diffusion model.
#
# Method: StereoGraft (arXiv 2612.29130, "Training-free text-to-stereo and video-to-stereo with frozen video
# diffusion models", code github.com/IsraelBenDavid/StereoGraft, MIT licence). The depth -> disparity mapping,
# the whole-cell latent shift with near-wins collisions, the background hole guess, the donor-chain refresh,
# the boundary padding and the noise seeding below are ported from that repository's core/geometry.py and
# core/donor.py (MIT, copyright the StereoGraft authors).
#
#   * The left view is the model's normal run, untouched.
#   * After step r0 the right view branches off: R = S[L] (every latent cell moves round(disp) columns left,
#     the nearest surface wins collisions). Disoccluded cells (holes) get the background guess b = the shifted
#     clean estimate of the nearest covered cell to their right, re-noised to the current level.
#   * After steps r1..rm the right view is refreshed: depth is re-estimated from the left's current clean
#     estimate, R = S[L] outside the holes grown by P cells to the right, and inside them the right view's own
#     clean estimate is re-noised with fresh noise (the right view is the donor of its own disocclusions).
#   * After rm the right view finishes on its own.
#   Disparity: delta = d_max (z - z_min) / (z_max - z_min) with z the inverse depth (range over the whole clip),
#   read at each latent cell centre and divided by the cell width in pixels.
#   Video-to-stereo: the clip is the left view; its trajectory comes from fixed-point Euler inversion of the
#   unguided ODE (J iterations per step, first step from (1 - t1) x0 + t1 xi), depth is estimated once on the
#   clip and the clip's own latent replaces the left clean estimate in the hole guess.
#
# What this port generalises (ours, not in the paper):
#   * any sampler (the user's SAMPLER runs both views; the right view is re-entered at every warp, so a
#     multistep solver restarts its history there, as the paper's refresh step does);
#   * any model family: flow models (Wan, LTX-2, H3, Krea 2, Qwen-Image, Flux ...) and eps / v models (SDXL):
#     re-noising uses the model's own noise_scaling, so (1 - t) b + t eps becomes b + sigma eps on eps models;
#   * images as well as video (one frame), and a batch of images (one depth map each);
#   * audio-video models (LTX-2 AV, MiniMax H3): only the video stream is warped; the right view carries the
#     left view's audio;
#   * depth from the native ComfyUI Depth Anything 3 nodes' model (mono, or multiview windows aligned like the
#     paper's joint video mode), or from any depth image (brighter = nearer).
#
# GeoSVS options (arXiv 2612.28176, "GeoSVS", github.com/MindVision-AI/GeoSVS; the README says MIT but the
# repository has no licence file, so nothing is copied from it; these follow the paper's equations):
#   * cross_frame_fill: Cross-Frame Geometric Synthesis. A hole pixel of right frame f is filled from other
#     left frames that saw the revealed background: its background inverse depth is taken from the nearest
#     covered pixel to its right, it is unprojected with Depth Anything 3's intrinsics and pose for frame f
#     and projected into neighbour frames g; a neighbour counts when its own depth agrees (visibility test).
#     The valid samples are averaged and VAE-encoded into z_ref. The paper also masks moving objects with a
#     dynamic mask; here the depth-agreement test is the only filter (documented difference). Needs the
#     multiview DA3 model (Small or Base) for poses.
#   * anchor_strength: Spatial-Temporal Anchor Fusion in the holes, x0 <- k z_ref + (1 - k) x0 with
#     k = anchor_strength * sigma (paper: k_t = t / 2, i.e. anchor_strength 0.5; their code uses k = t). It
#     also seeds the branch-time hole guess where z_ref is valid.
#   * dla_rho: Dual-Path Latent Alignment. One extra model call per right-view step while anchors apply:
#     z' = re-noised fused estimate, v_guid = v(z'), v_prior = v(z), v_perp = v_guid - <v_guid,v_prior>/|v_prior|^2
#     v_prior, v = v_guid + rho sqrt(1 - cos^2) v_perp, x0 = z' - s v. Paper: rho in 0.2 - 0.6. 0 = off (no extra
#     calls). Checked against the released code on 24 Dec 2026: it runs with rho = 2, steps the scheduler from z'
#     itself (fresh noise every step; here the trajectory keeps its own noise and only x0 comes from z'), and its
#     projection carries the inverse norm ratio |v_prior| / |v_guid|, which is not a projection; the paper's is used.
#     Its cross-frame fill samples the already warped right frames with VGGT geometry and no visibility test; here the
#     left frames are sampled and a depth-agreement test rejects hidden points.

import math

import torch
import torch.nn.functional as F

import comfy.model_management
import comfy.samplers
import comfy.utils

from .canvas import _offset, nested_or_plain, to_raw
from .guidance_utils import join, split
from .sampler_wrappers import GuiderProxy, WrappedSampler

LOG = "[ZLD][Stereo]"
HOLE_SEED_OFFSET = 555001
PAD_SEED_OFFSET = 838001
REFRESH_SEED_STRIDE = 7919
MODES = ("text to stereo", "video to stereo")
DEPTH_MODES = ("multiview windows (paper)", "mono per frame")


# --------------------------------------------------------------------------------------------- schedule
def parse_schedule(spec):
    """'5,10,15,20' or '10:35:5' (start:stop:step, stop inclusive) -> list of step indices."""
    spec = str(spec).strip()
    if ":" in spec:
        a, b, s = (int(x) for x in spec.split(":"))
        return list(range(a, b + 1, max(1, s)))
    return [int(x) for x in spec.replace(" ", "").split(",") if x]


def validate_schedule(rungs, steps):
    rungs = [int(r) for r in rungs]
    if not rungs:
        raise ValueError(f"{LOG} the warp schedule is empty")
    if rungs != sorted(set(rungs)):
        raise ValueError(f"{LOG} the warp schedule must be strictly ascending, got {rungs}")
    if rungs[0] < 0 or rungs[-1] > steps - 2:
        raise ValueError(f"{LOG} warp steps must lie in [0, {steps - 2}] for {steps} sampling steps, got {rungs}")
    return rungs


# --------------------------------------------------------------------------------------------- geometry
def _frame_for_latent(fl, f_lat, n_pix):
    p = 0 if f_lat <= 1 else int(round(fl / (f_lat - 1) * (n_pix - 1)))
    return max(0, min(n_pix - 1, p))


def disparity_cells(inv_depth, f_lat, h_lat, w_lat, image_width, d_max):
    """inv_depth [Fp, H, W] (larger = nearer) -> disparity [f_lat, h_lat, w_lat] in latent cells."""
    d = inv_depth.float()
    fin = torch.isfinite(d)
    lo = float(d[fin].min()) if fin.any() else 0.0
    hi = float(d[fin].max()) if fin.any() else 1.0
    scale = float(image_width) / float(w_lat)
    out = torch.zeros(f_lat, h_lat, w_lat)
    for fl in range(f_lat):
        n = ((torch.nan_to_num(d[_frame_for_latent(fl, f_lat, d.shape[0])], nan=lo) - lo) / (hi - lo + 1e-8)).clamp(0, 1)
        g = F.interpolate((n * float(d_max))[None, None], size=(h_lat, w_lat), mode="bilinear", align_corners=False)[0, 0]
        out[fl] = g / scale
    return out


def shift_cells(disp):
    return torch.round(disp).to(torch.long)


def _destinations(w_hw):
    H, W = int(w_hw.shape[0]), int(w_hw.shape[1])
    n = H * W
    dx = -w_hw.reshape(n)
    idx = torch.arange(n, device=w_hw.device)
    py, px = idx // W, idx % W
    fdx = px + dx
    valid = (fdx >= 0) & (fdx < W)
    fdest = py * W + fdx.clamp(0, W - 1)
    return idx, dx, valid, fdest


def hole_mask(disp):
    """Right-view cells no left cell lands on: [F, H, W] bool."""
    w = shift_cells(disp)
    out = []
    for f in range(int(w.shape[0])):
        H, W = int(w.shape[1]), int(w.shape[2])
        _, _, valid, fdest = _destinations(w[f])
        covered = torch.zeros(H * W, dtype=torch.bool, device=w.device)
        covered[fdest[valid]] = True
        out.append((~covered).reshape(H, W))
    return torch.stack(out)


def _nearest_covered_to_the_right(hole_hw):
    H, W = hole_hw.shape
    col = torch.arange(W, device=hole_hw.device).expand(H, W)
    cand = torch.where(hole_hw, torch.full_like(col, W), col)
    return torch.flip(torch.cummin(torch.flip(cand, dims=[1]), dim=1).values, dims=[1])


def _shift_frame(latent, w_hw, background=None, fill=None, gen=None, ref=None, ref_ok=None):
    """One frame [C, H, W]. fill(guess [C,n], z [C,n]) -> re-noised values (the model's noise scaling).
    ref / ref_ok: optional GeoSVS cross-frame reference [C,H,W] and its valid mask [H,W] for the hole guess."""
    C, H, W = latent.shape
    n = H * W
    dev = latent.device
    flat = latent.float().reshape(C, n)
    idx, dx, valid, fdest = _destinations(w_hw.to(dev))
    e_src, e_dst = idx[valid], fdest[valid]
    covered = torch.zeros(n, dtype=torch.bool, device=dev)
    covered[e_dst] = True
    key = dx[valid].abs() * n + e_src
    best = torch.full((n,), -1, dtype=key.dtype, device=dev)
    best.scatter_reduce_(0, e_dst, key, reduce="amax", include_self=True)
    win = key == best[e_dst]
    src_of_dest = torch.zeros(n, dtype=torch.long, device=dev)
    src_of_dest[e_dst[win]] = e_src[win]
    out = flat[:, src_of_dest]
    hole = ~covered
    if background is None or not bool(hole.any()):
        return out.reshape(C, H, W)
    nb_col = _nearest_covered_to_the_right(hole.reshape(H, W))
    rows = idx // W
    nb_flat = rows * W + nb_col.reshape(n).clamp(max=W - 1)
    has_nb = (nb_col.reshape(n) < W) & hole
    edge = hole & ~has_nb
    bg = background.float().to(dev).reshape(C, n)
    bg_shifted = bg[:, src_of_dest]
    guess = torch.zeros_like(flat)
    guess[:, has_nb] = bg_shifted[:, nb_flat[has_nb]]
    guess[:, edge] = bg[:, edge]
    if ref is not None and ref_ok is not None:
        ok = ref_ok.reshape(n).to(dev) & hole
        guess[:, ok] = ref.float().to(dev).reshape(C, n)[:, ok]
    for sel in (has_nb, edge):
        k = int(sel.sum())
        if not k:
            continue
        z = torch.randn(C, k, generator=gen).to(dev)
        out[:, sel] = fill(guess[:, sel], z)
    return out.reshape(C, H, W)


def shift_video(latent, disp, background=None, fill=None, seed=0, ref=None, ref_ok=None):
    """latent [C, F, H, W], disp [F, H, W] -> shifted [C, F, H, W] (float32). With background: branch fill,
    frame f draws its noise from seed + f."""
    C, Fn, H, W = latent.shape
    w = shift_cells(disp)
    out = torch.empty((C, Fn, H, W), device=latent.device, dtype=torch.float32)
    for f in range(Fn):
        gen = torch.Generator(device="cpu").manual_seed(int(seed) + f)
        out[:, f] = _shift_frame(latent[:, f], w[f], None if background is None else background[:, f], fill, gen,
                                 None if ref is None else ref[:, f], None if ref_ok is None else ref_ok[f])
    return out


def pad_right(hole, cells):
    h = hole.bool()
    ext = h.clone()
    for d in range(1, int(cells) + 1):
        ext[..., d:] |= h[..., :-d]
    return ext & ~h


# --------------------------------------------------------------------------------------------- re-noising
def _coeffs(ms, sigma, max_denoise=False):
    """x = a * noise + b * clean for this model's noise scaling at sigma."""
    s = torch.tensor([float(sigma)])
    a = float(ms.noise_scaling(s, torch.ones(1), torch.zeros(1), max_denoise).flatten()[0])
    b = float(ms.noise_scaling(s, torch.zeros(1), torch.ones(1), max_denoise).flatten()[0])
    return a, b


def _max_denoise(ms, sigma):
    smax = float(getattr(ms, "sigma_max", 1.0))
    return math.isclose(smax, float(sigma), rel_tol=1e-5) or float(sigma) > smax


def renoise(ms, sigma, clean, z):
    a, b = _coeffs(ms, sigma)
    return b * clean + a * z


# --------------------------------------------------------------------------------------------- latent layout
def _video_index(parts):
    best, size = 0, -1
    for i, p in enumerate(parts):
        if p.ndim >= 4 and p.numel() > size:
            best, size = i, p.numel()
    return best


def _to5(t):
    return t.unsqueeze(2) if t.ndim == 4 else t


def _from5(t, like):
    return t[:, :, 0] if like.ndim == 4 else t


# --------------------------------------------------------------------------------------------- segment runner
class _Seg(WrappedSampler):
    """Runs the inner sampler; keeps the raw final state and the last denoised. call_fn(g, x, sigma, mo, seed, h)
    may replace the guided call (anchors / DLA)."""

    def __init__(self, inner, holder, call_fn=None):
        super().__init__(inner)
        self.h = holder
        self.call_fn = call_fn

    def sample(self, model_wrap, sigmas, extra_args, callback, noise, latent_image=None, denoise_mask=None,
               disable_pbar=False):
        h = self.h
        h["shapes"] = getattr(model_wrap.inner_model, "latent_shapes", None)
        h["ms"] = model_wrap.inner_model.model_sampling
        h["model"] = model_wrap.inner_model

        def cb(step, x0, x, tot):
            h["x0"] = x0
            if callback is not None:
                callback(step, x0, x, tot)
        mw = model_wrap
        if self.call_fn is not None:
            fn = self.call_fn
            mw = GuiderProxy(model_wrap, lambda g, x, s, mo, seed: fn(g, x, s, mo, seed, h))
        r = self.inner.sample(mw, sigmas, extra_args, cb, noise, latent_image, denoise_mask, disable_pbar)
        g = h["ms"].inverse_noise_scaling(sigmas[-1:].to(r.device), torch.ones_like(r))
        h["x"] = r / g
        return r


def _run(guider, sampler, noise, latent, sigmas, seed, callback=None, call_fn=None):
    # ComfyUI's uni_pc writes 0.001 into the last sigma of the tensor it is given (in place), so every run gets a copy
    h = {}
    h["out"] = guider.sample(noise, latent, _Seg(sampler, h, call_fn), sigmas.detach().clone(), callback=callback,
                             disable_pbar=False, seed=seed)
    return h


def _reenter(guider, sampler, ms, model, x_parts, hint_parts, sigmas, seed, callback=None, call_fn=None):
    """Continue sampling from the model-space state x (list of parts) at sigmas[0]."""
    a, b = _coeffs(ms, float(sigmas[0]), _max_denoise(ms, float(sigmas[0])))
    noise = [(x.float() - b * c.float().to(x.device)) / max(a, 1e-12) for x, c in zip(x_parts, hint_parts)]
    return _run(guider, sampler, nested_or_plain(noise), to_raw(model, [c.float() for c in hint_parts]), sigmas,
                seed, callback, call_fn)


_EULER = None


def _euler():
    global _EULER
    if _EULER is None:
        _EULER = comfy.samplers.sampler_object("euler")
    return _EULER


# --------------------------------------------------------------------------------------------- depth
class DepthSource:
    """Inverse depth (larger = nearer) for decoded frames; optional DA3 geometry for the GeoSVS fill."""

    def __init__(self, da3_model=None, depth_image=None, mode=DEPTH_MODES[0], resolution=504, window=32,
                 overlap=4):
        self.da3 = da3_model
        self.depth_image = depth_image
        self.mode = mode
        self.res = int(resolution)
        self.window = int(window)
        self.overlap = int(overlap)
        if da3_model is None and depth_image is None:
            raise ValueError(f"{LOG} connect a Depth Anything 3 model (Load DA3 Model) or a depth image")

    def fixed(self):
        return self.da3 is None

    def from_image(self, n, H, W):
        d = self.depth_image.float()
        lum = d[..., :3].mean(-1) if d.shape[-1] >= 3 else d[..., 0]
        lum = F.interpolate(lum[:, None], size=(H, W), mode="bilinear", align_corners=False)[:, 0]
        if lum.shape[0] < n:
            lum = torch.cat([lum, lum[-1:].expand(n - lum.shape[0], H, W)], 0)
        return lum[:n]

    def __call__(self, frames, want_geometry=False):
        """frames [N, H, W, 3] in 0..1 -> (inv_depth [N, H, W], geometry or None)."""
        N, H, W, _ = frames.shape
        if self.da3 is None:
            return self.from_image(N, H, W), None
        if self.mode == DEPTH_MODES[1] or N == 1:
            from comfy_extras.nodes_depth_anything_3 import _run_da3
            depth, _, _ = _run_da3(self.da3, frames[..., :3].float(), self.res)
            return _inverse(depth), None
        return self._multiview(frames, want_geometry)

    def _multiview(self, frames, want_geometry):
        from comfy.ldm.depth_anything_3 import preprocess as pp
        N, H, W, _ = frames.shape
        comfy.model_management.load_model_gpu(self.da3)
        diff = self.da3.model.diffusion_model
        dev = comfy.model_management.get_torch_device()
        dtype = diff.dtype if getattr(diff, "dtype", None) is not None else torch.float32
        th, tw = pp.compute_target_size(H, W, self.res, "upper_bound_resize")
        win = self.window if self.window > 0 else N
        ov = min(self.overlap, max(0, win - 1))
        raw = [None] * N
        wins = []
        start = 0
        while True:
            idx = list(range(start, min(N, start + win)))
            x = pp.preprocess_image(frames[idx][..., :3].to(dev).float(), process_res=self.res).to(dtype).unsqueeze(0)
            with torch.no_grad():
                out = diff(x)
            d = F.interpolate(out["depth"].float().reshape(len(idx), 1, *out["depth"].shape[-2:]), size=(H, W),
                              mode="bilinear", align_corners=False)[:, 0].cpu()
            a, b = 1.0, 0.0
            done = [k for k in range(len(idx)) if raw[idx[k]] is not None]
            if done:
                xs = torch.cat([d[k].flatten() for k in done])
                ys = torch.cat([raw[idx[k]].flatten() for k in done])
                m = torch.isfinite(xs) & torch.isfinite(ys)
                if int(m.sum()) > 10:
                    A = torch.stack([xs[m], torch.ones_like(xs[m])], 1).double()
                    sol = torch.linalg.lstsq(A, ys[m].double()[:, None]).solution.flatten()
                    if float(sol[0]) > 0 and math.isfinite(float(sol[0])):
                        a, b = float(sol[0]), float(sol[1])
            d = a * d + b
            for k, fi in enumerate(idx):
                if raw[fi] is None:
                    raw[fi] = d[k]
            if want_geometry and "extrinsics" in out and "intrinsics" in out:
                K = out["intrinsics"].float().cpu()[0].clone()
                K[:, 0, :] *= W / float(tw)
                K[:, 1, :] *= H / float(th)
                wins.append({"frames": idx, "E": out["extrinsics"].float().cpu()[0], "K": K, "depth": d, "scale": a})
            if idx[-1] >= N - 1:
                break
            start = idx[-1] + 1 - ov
        depth = torch.stack(raw)
        geo = None
        if want_geometry:
            if not wins:
                raise ValueError(f"{LOG} cross_frame_fill needs camera poses: load DA3 Small or Base (multiview)")
            geo = {"windows": wins}
        return _inverse(depth), geo


def _inverse(depth):
    d = depth.float()
    inv = torch.zeros_like(d)
    ok = torch.isfinite(d) & (d > 1e-6)
    inv[ok] = 1.0 / d[ok]
    return inv


def _decode(vae, model, parts, vi):
    raw = to_raw(model, parts)
    rv = raw.tensors[vi] if getattr(raw, "is_nested", False) else raw
    img = vae.decode(rv)
    if img.ndim == 4:          # image latent [B, C, H, W] -> [B, H, W, 3]
        img = img[:, None]
    return img.float().clamp(0, 1)            # [B, Fp, H, W, 3]


# --------------------------------------------------------------------------------------------- GeoSVS fill
def cross_frame_reference(frames, inv, geo, d_max, neighbors=8, tol=0.1):
    """GeoSVS-style cross-frame fill of the right view's pixel holes.

    frames [Fp, H, W, 3] (left view), inv [Fp, H, W] inverse depth, geo from DepthSource (DA3 multiview windows).
    Returns (right image [Fp, H, W, 3] = forward-splatted left with filled holes, valid [Fp, H, W] bool where a
    hole pixel was filled from another frame)."""
    Fp, H, W, _ = frames.shape
    fin = torch.isfinite(inv)
    lo, hi = float(inv[fin].min()), float(inv[fin].max())
    disp = ((inv - lo) / (hi - lo + 1e-8)).clamp(0, 1) * float(d_max)          # pixels
    out = torch.zeros_like(frames)
    valid = torch.zeros(Fp, H, W, dtype=torch.bool)
    owner = {}
    for wi, w in enumerate(geo["windows"]):
        for k, f in enumerate(w["frames"]):
            owner.setdefault(f, (wi, k))
    cols = torch.arange(W)
    for f in range(Fp):
        w_px = torch.round(disp[f]).long()
        # forward splat of the left frame and of its inverse depth (near wins)
        img, zz = torch.zeros(H, W, 3), torch.full((H, W), -1.0)
        key = torch.full((H, W), -1, dtype=torch.long)
        dst = cols[None, :] - w_px
        ok = (dst >= 0) & (dst < W)
        rows = torch.arange(H)[:, None].expand(H, W)
        kk = (w_px * W + cols[None, :]).masked_fill(~ok, -1)
        flat_dst = (rows * W + dst.clamp(0, W - 1)).flatten()
        best = torch.full((H * W,), -1, dtype=torch.long)
        best.scatter_reduce_(0, flat_dst[ok.flatten()], kk.flatten()[ok.flatten()], reduce="amax", include_self=True)
        wins = ok.flatten() & (kk.flatten() == best[flat_dst])
        src = torch.arange(H * W)[wins]
        img.view(-1, 3)[flat_dst[wins]] = frames[f].reshape(-1, 3)[src]
        zz.view(-1)[flat_dst[wins]] = inv[f].reshape(-1)[src]
        key.view(-1)[flat_dst[wins]] = 1
        hole = key < 0
        out[f] = img
        if not bool(hole.any()) or f not in owner:
            continue
        nb = _nearest_covered_to_the_right(hole)
        has = nb < W
        zb = torch.where(has, zz.gather(1, nb.clamp(max=W - 1)), inv[f])
        hy, hx = torch.nonzero(hole, as_tuple=True)
        zbh = zb[hy, hx].clamp_min(1e-6)
        db = ((zbh - lo) / (hi - lo + 1e-8)).clamp(0, 1) * float(d_max)
        u_l = hx.float() + db
        wi, k = owner[f]
        win = geo["windows"][wi]
        Kf, Ef = win["K"][k], win["E"][k]
        depth = 1.0 / zbh
        pix = torch.stack([u_l, hy.float(), torch.ones_like(u_l)], 1)
        pc = (torch.linalg.inv(Kf) @ pix.T).T * depth[:, None]
        R, t = Ef[:3, :3], Ef[:3, 3]
        pw = (pc - t) @ R              # camera -> world: R^T (p - t)
        acc = torch.zeros(hy.shape[0], 3)
        cnt = torch.zeros(hy.shape[0])
        for kg, g in enumerate(win["frames"]):
            if g == f or abs(g - f) > neighbors:
                continue
            Rg, tg, Kg = win["E"][kg][:3, :3], win["E"][kg][:3, 3], win["K"][kg]
            pg = pw @ Rg.T + tg
            zg = pg[:, 2]
            uv = (pg @ Kg.T)
            u = uv[:, 0] / zg.clamp_min(1e-6)
            v = uv[:, 1] / zg.clamp_min(1e-6)
            ui, vi = torch.round(u).long(), torch.round(v).long()
            inb = (zg > 1e-6) & (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
            dg = win["depth"][kg] if win["depth"].shape[0] > kg else None
            if dg is None:
                continue
            dg_s = torch.zeros_like(zg)
            dg_s[inb] = dg[vi[inb], ui[inb]] * 1.0
            # depth from DA3 for frame g is in the window's (aligned) units; compare against 1/inv of that frame
            dgi = torch.zeros_like(zg)
            dgi[inb] = 1.0 / inv[g][vi[inb], ui[inb]].clamp_min(1e-6)
            vis = inb & ((dgi - zg).abs() <= tol * zg.abs())
            if not bool(vis.any()):
                continue
            acc[vis] += frames[g][vi[vis], ui[vis]].float()
            cnt[vis] += 1
        got = cnt > 0
        if bool(got.any()):
            out[f][hy[got], hx[got]] = acc[got] / cnt[got, None]
            valid[f][hy[got], hx[got]] = True
    return out, valid


def _latent_valid(valid_px, f_lat, h_lat, w_lat, frac=0.5):
    """Pixel validity [Fp, H, W] -> latent cells [f_lat, h_lat, w_lat] valid when >= frac of the cell is."""
    out = torch.zeros(f_lat, h_lat, w_lat, dtype=torch.bool)
    for fl in range(f_lat):
        v = valid_px[_frame_for_latent(fl, f_lat, valid_px.shape[0])].float()[None, None]
        out[fl] = F.adaptive_avg_pool2d(v, (h_lat, w_lat))[0, 0] >= frac
    return out


# --------------------------------------------------------------------------------------------- the sampler
class _Ctx:
    pass


def dla_estimate(x, d, xg, dg, sigma, rho):
    """Dual-Path Latent Alignment. x, d: the state and its (prior) clean estimate; xg, dg: the re-noised fused state
    and its clean estimate. v = v_guid + rho sin(theta) v_perp. The aligned velocity was measured at xg, so the clean
    estimate is xg - s v (from x it would keep s (eps_x - z), the difference of the two noise draws)."""
    s = max(float(sigma), 1e-8)
    vp = (x.float() - d.float()) / s
    vg = (xg.float() - dg.float()) / s
    dot = (vg * vp).sum()
    vperp = vg - dot / (vp.pow(2).sum() + 1e-8) * vp
    cos = dot / (vg.norm() * vp.norm() + 1e-8)
    beta = float(torch.sqrt((1 - cos ** 2).clamp_min(0)))
    return xg.float() - s * (vg + rho * beta * vperp)


def stereo_sample(guider, sampler, sigmas, noise, latent, seed, vae, depth, mode="text to stereo",
                  schedule="5,10,15,20", d_max=32.0, padding=1, invert_iters=2, cross_frame_fill=False,
                  anchor_strength=0.0, dla_rho=0.0, neighbors=8, callback=None):
    """Returns (left LATENT samples, right LATENT samples, hole mask [B*F, h, w] float, report str)."""
    sigmas = sigmas.detach().clone().float()
    n = len(sigmas) - 1
    rungs = validate_schedule(parse_schedule(schedule), n)
    rec_x, rec_d = {}, {}
    need_x = {r + 1 for r in rungs}
    need_d = set(rungs)
    v2s = mode == MODES[1]
    report = []

    if not v2s:
        def cb(i, x0, x, tot):
            if i in need_x:
                rec_x[i] = _keep(x)
            if i in need_d:
                rec_d[i] = _keep(x0)
            if callback is not None:
                callback(i, x0, x, tot)
        h = _run(guider, sampler, noise, latent, sigmas, seed, cb)
        left_out = h["out"]
        ms, model, shapes = h["ms"], h["model"], h["shapes"]
        missing = [r for r in rungs if r + 1 not in rec_x or r not in rec_d]
        if missing:
            raise RuntimeError(f"{LOG} the sampler did not report steps {missing}; use a sampler with one callback "
                               f"per step (euler, uni_pc, dpmpp_2m, res_multistep ...)")
    else:
        left_out = latent
        model = guider.model_patcher.model
        ms, shapes = model.model_sampling, None
        clean = _clean_parts(model, latent)
        noise_parts = split(noise)
        states = invert(guider, ms, model, clean, noise_parts, sigmas, rungs[0] + 1, invert_iters, seed)
        for r in rungs:
            rec_x[r + 1] = states[r + 1]
            rec_d[r] = clean
        report.append(f"inverted {n - rungs[0] - 1} steps x {invert_iters} iterations (unguided)")

    def parts_of(t, shp=None):
        if isinstance(t, (list, tuple)):
            return [p.float() for p in t]
        return [p.float() for p in split(t, shp if shp is not None else shapes)]

    lx = parts_of(rec_x[rungs[0] + 1])
    vi = _video_index(lx)
    lv0 = _to5(lx[vi])
    B, C, Fl, Hl, Wl = lv0.shape

    depth_cache = {}

    def disparity_at(r):
        """(disp [B, F, h, w], geometry info per batch) from the left clean estimate at step r."""
        if v2s and "v2s" in depth_cache:
            return depth_cache["v2s"]
        if depth.fixed() and "fixed" in depth_cache:
            return depth_cache["fixed"]
        dparts = parts_of(rec_d[r])
        frames = _decode(vae, model, dparts, vi)              # [B, Fp, H, W, 3]
        disp, refs = [], []
        for b in range(B):
            inv, geo = depth(frames[b], want_geometry=cross_frame_fill)
            disp.append(disparity_cells(inv, Fl, Hl, Wl, frames.shape[3], d_max))
            refs.append((frames[b], inv, geo))
        res = (torch.stack(disp), refs, frames.shape[3])
        if v2s:
            depth_cache["v2s"] = res
        elif depth.fixed():
            depth_cache["fixed"] = res
        return res

    def geo_reference(refs, disp):
        """z_ref [B, C, F, h, w] and valid [B, F, h, w] (latent), or (None, None)."""
        if not cross_frame_fill:
            return None, None
        zs, oks = [], []
        for b, (fr, inv, geo) in enumerate(refs):
            if geo is None:
                return None, None
            img, val = cross_frame_reference(fr, inv, geo, d_max, neighbors)
            enc = vae.encode(img if fr.shape[0] > 1 else img)
            zr = model.process_latent_in(enc.float())
            zr = _to5(zr)
            if zr.shape[-3:] != (Fl, Hl, Wl):
                zr = F.interpolate(zr, size=(Fl, Hl, Wl), mode="trilinear", align_corners=False)
            zs.append(zr[0])
            oks.append(_latent_valid(val, Fl, Hl, Wl) & hole_mask(disp[b]).cpu())
        return torch.stack(zs), torch.stack(oks)

    # ---- branch
    r0 = rungs[0]
    s_b = float(sigmas[r0 + 1])
    disp, refs, img_w = disparity_at(r0)
    zref, zok = geo_reference(refs, disp)
    lhat = _to5(parts_of(rec_d[r0])[vi])
    fill = lambda g, z: renoise(ms, s_b, g, z)  # noqa: E731
    rv = torch.stack([shift_video(lv0[b], disp[b].to(lv0.device), lhat[b], fill, seed + 1000003 * b,
                                  None if zref is None else zref[b].to(lv0.device),
                                  None if zok is None else zok[b])
                      for b in range(B)])
    holes = torch.stack([hole_mask(disp[b]) for b in range(B)])
    report.append(f"branch after step {r0} (sigma {s_b:.4f}): d_max {d_max:g}px, max shift "
                  f"{int(shift_cells(disp).max())} cells, holes {100.0 * float(holes.float().mean()):.1f}% of cells"
                  + (f", cross-frame reference valid on {100.0 * float(zok.float().sum() / holes.sum().clamp_min(1)):.1f}%"
                     " of holes" if zok is not None else ""))
    r_parts = list(lx)
    r_parts[vi] = _from5(rv.to(lx[vi].dtype), lx[vi])
    hint = list(parts_of(rec_d[r0]))
    hint[vi] = _from5(torch.stack([shift_video(lhat[b], disp[b].to(lhat.device)) for b in range(B)]), lx[vi])

    ctx = _Ctx()
    ctx.zref, ctx.zok = zref, zok

    def call_fn(g, x, sigma, mo, sd, h):
        d = g(x, sigma, model_options=mo, seed=sd)
        if ctx.zref is None or anchor_strength <= 0:
            return d
        s = float(sigma.flatten()[0]) if torch.is_tensor(sigma) else float(sigma)
        k = min(1.0, anchor_strength * s)
        shp = h.get("shapes")
        dp = split(d, shp)
        dv = _to5(dp[vi]).float()
        m = ctx.zok.to(dv.device)[:, None].float()
        zr = ctx.zref.to(dv.device, dv.dtype)
        fused = dv + m * k * (zr - dv)
        dp2 = list(dp)
        dp2[vi] = _from5(fused.to(dp[vi].dtype), dp[vi])
        dfus = join(dp2, d, shp)
        if dla_rho <= 0:
            return dfus
        # Dual-Path Latent Alignment: one more call on the re-noised fused estimate
        sig = sigma.flatten()[0] if torch.is_tensor(sigma) else torch.tensor(float(sigma))
        z = torch.randn(x.shape, generator=torch.Generator().manual_seed(int(sd or 0) + int(s * 1e6))).to(x)
        a_, b_ = _coeffs(ms, s)
        xg = b_ * dfus + a_ * z
        dg = g(xg, sigma, model_options=mo, seed=sd)
        return dla_estimate(x, d, xg, dg, float(sig), dla_rho).to(d.dtype)

    use_call = call_fn if (cross_frame_fill and anchor_strength > 0) else None

    # ---- segments and refreshes
    for j in range(len(rungs)):
        a_idx = rungs[j] + 1
        last = j == len(rungs) - 1
        seg = sigmas[a_idx:] if last else sigmas[a_idx:rungs[j + 1] + 2]
        hr = _reenter(guider, sampler, ms, model, r_parts, hint, seg, seed, _offset(callback, a_idx), use_call)
        if last:
            right_out = hr["out"]
            break
        r = rungs[j + 1]
        s_r = float(sigmas[r + 1])
        if not v2s and not depth.fixed():
            disp, refs, img_w = disparity_at(r)
            zref, zok = geo_reference(refs, disp)
            ctx.zref, ctx.zok = zref, zok
        lx_r = parts_of(rec_x[r + 1])
        lv = _to5(lx_r[vi])
        rhat_parts = parts_of(hr["x0"], hr["shapes"])
        rhat = _to5(rhat_parts[vi])
        rv = torch.stack([shift_video(lv[b], disp[b].to(lv.device)) for b in range(B)])
        nh = npad = 0
        for b in range(B):
            hole = hole_mask(disp[b]).to(rv.device)
            k_ord = j
            cnt = int(hole.sum())
            nh += cnt
            if cnt:
                gen = torch.Generator().manual_seed(int(seed) + HOLE_SEED_OFFSET + REFRESH_SEED_STRIDE * k_ord + 1000003 * b)
                z = torch.randn(C, cnt, generator=gen).to(rv.device)
                rv[b][:, hole] = renoise(ms, s_r, rhat[b].float()[:, hole], z)
                if padding > 0:
                    extra = pad_right(hole, padding)
                    pc = int(extra.sum())
                    npad += pc
                    if pc:
                        gen = torch.Generator().manual_seed(int(seed) + PAD_SEED_OFFSET + REFRESH_SEED_STRIDE * k_ord + 1000003 * b)
                        z = torch.randn(C, pc, generator=gen).to(rv.device)
                        rv[b][:, extra] = renoise(ms, s_r, rhat[b].float()[:, extra], z)
        holes = torch.stack([hole_mask(disp[b]) for b in range(B)])
        report.append(f"refresh after step {r} (sigma {s_r:.4f}): {nh} hole + {npad} padding cells from the right view")
        r_parts = list(rhat_parts)
        for i in range(len(r_parts)):
            if i != vi:
                r_parts[i] = split(hr["x"], hr["shapes"])[i].float()
        r_parts[vi] = _from5(rv.to(lx_r[vi].dtype), lx_r[vi])
        hint = list(rhat_parts)

    # the right view carries the left view's audio
    if getattr(right_out, "is_nested", False) and getattr(left_out, "is_nested", False):
        rt = list(right_out.tensors)
        lt = list(left_out.tensors)
        for i in range(len(rt)):
            if i != vi:
                rt[i] = lt[i].to(rt[i])
        right_out = nested_or_plain(rt)
    mask = holes.float().reshape(-1, Hl, Wl)
    return left_out, right_out, mask, "\n".join(report)


def _keep(t):
    """Copy of a callback tensor (packed, NestedTensor or plain)."""
    if getattr(t, "is_nested", False) and hasattr(t, "tensors"):
        return [p.detach().clone() for p in t.tensors]
    return t.detach().clone()


def _clean_parts(model, latent):
    """Raw LATENT samples (plain or nested) -> model-space parts."""
    if getattr(latent, "is_nested", False):
        packed, shp = comfy.utils.pack_latents(list(latent.tensors))
        return [p.float() for p in comfy.utils.unpack_latents(model.process_latent_in(packed), shp)]
    return [model.process_latent_in(latent).float()]


def invert(guider, ms, model, clean, noise_parts, sigmas, stop, iters, seed):
    """Fixed-point Euler inversion of the unguided ODE from the clean latent up to sigmas[stop].
    Returns {k: parts} for k = stop .. n. The guider runs at CFG 1 when it is a CFG guider."""
    n = len(sigmas) - 1
    s = [float(v) for v in sigmas]
    if abs(s[n]) > 1e-6:
        raise ValueError(f"{LOG} video to stereo needs a schedule that ends at sigma 0")
    old_cfg = getattr(guider, "cfg", None)
    if old_cfg is not None:
        guider.cfg = 1.0
    try:
        a1, b1 = _coeffs(ms, s[n - 1])
        guess = [b1 * c + a1 * z.to(c) for c, z in zip(clean, noise_parts)]
        states = {n: clean}
        z = clean
        for i in range(n - 1, stop - 1, -1):
            dt = s[i] - s[i + 1]
            cur = guess if i == n - 1 else z
            for _ in range(max(1, int(iters))):
                hh = _reenter(guider, _euler(), ms, model, cur, clean, torch.tensor([s[i], 0.0]), seed)
                den = split(hh["x0"], hh["shapes"])
                cur = [zz + dt * (c - d.float()) / s[i] for zz, c, d in zip(z, cur, den)]
            z = cur
            states[i] = [t.detach() for t in z]
        return states
    finally:
        if old_cfg is not None:
            guider.cfg = old_cfg


# --------------------------------------------------------------------------------------------- compose
LAYOUTS = ("side by side", "side by side (half width)", "cross-eyed", "top bottom", "anaglyph red-cyan",
           "anaglyph Dubois red-cyan")


def compose_pair(left, right, layout):
    """left/right IMAGE [N, H, W, 3] -> composed IMAGE."""
    l, r = left[..., :3].float(), right[..., :3].float()
    if r.shape[1:3] != l.shape[1:3]:
        r = comfy.utils.common_upscale(r.movedim(-1, 1), l.shape[2], l.shape[1], "bilinear", "disabled").movedim(1, -1)
    n = min(l.shape[0], r.shape[0])
    l, r = l[:n], r[:n]
    if layout == "side by side":
        return torch.cat([l, r], 2)
    if layout == "cross-eyed":
        return torch.cat([r, l], 2)
    if layout == "side by side (half width)":
        W = l.shape[2]
        hw = max(1, W // 2)
        sq = lambda t: comfy.utils.common_upscale(t.movedim(-1, 1), hw, t.shape[1], "area", "disabled").movedim(1, -1)  # noqa: E731
        return torch.cat([sq(l), sq(r)], 2)
    if layout == "top bottom":
        return torch.cat([l, r], 1)
    if layout == "anaglyph red-cyan":
        return torch.stack([l.mean(-1), r[..., 1], r[..., 2]], -1)
    # Dubois least-squares red-cyan matrices (E. Dubois, 2001)
    ml = torch.tensor([[0.456, 0.500, 0.176], [-0.040, -0.038, -0.016], [-0.015, -0.021, -0.005]])
    mr = torch.tensor([[-0.043, -0.088, -0.002], [0.378, 0.734, -0.018], [-0.072, -0.113, 1.226]])
    return (l @ ml.T + r @ mr.T).clamp(0, 1)
