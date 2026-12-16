"""
RH-H3 Infinite pieces for ComfyUI (arXiv 2612.24571, RH-RunningHub/RH-H3-Infinite, code Apache-2.0).

RH-H3 Infinite runs a four-step self-forcing student of MiniMax-H3 (33B) for long and real-time audio+video. Its own
engine needs RTX 5090 (sm_120) kernels and its own sampler. This module ports the parts that work inside ComfyUI's
native MiniMax-H3 model:

  * Checkpoint conversion. The released student is ONE safetensors file in their NVFP4-RHT16 format: every big block
    linear is stored as E2M1 codes with FP8 block scales in cuBLASLt's SWIZZLE_32_4_4 layout, after a fixed 16-point
    randomized Hadamard rotation (RHT16) along the input dimension. Every other tensor already uses ComfyUI's key names
    (the file was exported from a ComfyUI-format curve-AdaLN checkpoint). decode_nvfp4_rht16() undoes the packing and
    the rotation exactly (W = dequant(q) @ R^T per 16-column block), and convert_checkpoint() writes a file that
    ComfyUI's own loader reads: bf16, or fp8 e4m3 with a per-tensor scale (ComfyUI "comfy_quant" float8 format).
    The 4-bit quantization error of the release stays in the weights; nothing is re-trained.
  * The student's sampling schedules (omni_ref.py / live_engine_helpers.py): knots (1000, 500, 150, 50, 0) for 4 NFE,
    6- and 8-knot schedules for the two-pass 3+3 / 4+4 tiers, video shift 12. ComfyUI's H3 maps the audio stream to
    its own shift (3) itself. The student samples with a fresh-noise step (x0 estimate, then re-noise at the next
    sigma), which is ComfyUI's "lcm" sampler.
  * The window drift correction ("S_s", common/physics.py apply_spectral_cov_stabilizer + compute_ref_stats, paper
    sec. 5.2): anchor channel means, minor principal-component energy, radial / per-channel / narrowband FFT power and
    channel std of a video latent to a reference window. Pure latent-space maths, ported line by line.
  * The 9+3 reference budget (serve/omni_ref_prefix.py plan_ref_resolutions, paper sec. 10.1): shrink each reference
    image / video as the number of references grows (DiT time 79.6 s -> 38.2 s at 9 images + 3 videos).
"""

import json
import math
import os
import struct

import torch

LOG = "[RH-H3]"

# --------------------------------------------------------------------------------------------- schedules

KNOTS_4STEP = (1000, 500, 150, 50, 0)
KNOTS_6STEP = (1000, 750, 500, 250, 100, 40, 0)
KNOTS_8STEP = (1000, 850, 700, 500, 350, 200, 100, 40, 0)
VIDEO_SHIFT = 12.0
AUDIO_SHIFT = 3.0

# tier -> (knots, split index between pass 1 and pass 2)
TIERS = {
    "4 steps (one pass)": (KNOTS_4STEP, None),
    "2+2 (fast draft)": (KNOTS_4STEP, 2),
    "3+3 (balanced)": (KNOTS_6STEP, 3),
    "4+4 (cinema)": (KNOTS_8STEP, 4),
}

PASS1_EXACT = {(768, 1344): (512, 896), (1344, 768): (896, 512), (960, 1728): (640, 1152), (1728, 960): (1152, 640),
               (1056, 1920): (704, 1280), (1920, 1056): (1280, 704), (768, 1024): (512, 672), (1024, 768): (672, 512)}


def _f32(x):
    return struct.unpack("f", struct.pack("f", float(x)))[0]


def shifted_sigmas(shift, knots):
    """live_engine_helpers.shifted_sigmas: shift*k/(1+(shift-1)*k) on the knots, float32-rounded, ending at 0."""
    ks = [k / 1000.0 for k in knots[:-1]]
    return [_f32(shift * k / (1.0 + (shift - 1.0) * k)) for k in ks] + [0.0]


def tier_sigmas(tier, shift=VIDEO_SHIFT):
    """(full, pass1, pass2) sigma lists for a tier. For one-pass tiers pass1 = full and pass2 = []."""
    knots, split = TIERS[tier]
    full = shifted_sigmas(shift, knots)
    if split is None:
        return full, full, []
    return full, full[: split + 1], full[split:]


def pass1_resolution(width, height):
    """two_pass.pass1_resolution: canonical 32-aligned pass-1 size, about 1.5x below the target."""
    w, h = int(width), int(height)
    if (w, h) in PASS1_EXACT:
        return PASS1_EXACT[(w, h)]
    p1w = max(256, min(w, int(round((w / 1.5) / 32.0)) * 32))
    p1h = max(256, min(h, int(round((h / 1.5) / 32.0)) * 32))
    return p1w, p1h


# --------------------------------------------------------------------------------------------- NVFP4-RHT16 decoding

RHT16_SIGNS = (1.0, -1.0, 1.0, 1.0, -1.0, 1.0, -1.0, -1.0, 1.0, -1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0)
E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
TILE_N, TILE_K, TILE_SF = 128, 64, 512
FORMAT_ID = "rh_h3_infinite_nvfp4_rht16_v1"
# their fused names -> ComfyUI H3 names, and the row order they store
FUSED = {"wqkv": "attn.qkv_proj", "wo": "attn.out_proj", "wup": "mlp.fc1", "wdown": "mlp.fc2"}


def rht16_matrix(dtype=torch.float32):
    """R = diag(signs) @ H16 / 4 (fused_rht16_triton.make_fused_rht16_matrix). Rotated block y = x @ R; R R^T = I."""
    H = torch.tensor([[1.0]], dtype=torch.float64)
    for _ in range(4):
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    s = torch.tensor(RHT16_SIGNS, dtype=torch.float64)
    return (s[:, None] * H / 4.0).to(dtype)


def unswizzle_scales(sf, n_rows, k_cols):
    """uint8 SWIZZLE_32_4_4 tiles [N/128, K/64, 512] -> fp8 e4m3 block scales as float32 [N, K/16].

    Inside a 128x64 tile, byte offset = ((row32 * 4 + sub) * 4 + k4) for row = sub*32 + row32 and 16-column block k4
    (nvfp4_engine.cu nvfp4_quantize_rht16_kernel / fused_rht16_triton store).
    """
    nt, kt = n_rows // TILE_N, k_cols // TILE_K
    t = sf.reshape(nt, kt, 32, 4, 4)                    # [m_tile, k_tile, row32, sub, k4]
    t = t.permute(0, 3, 2, 1, 4).reshape(n_rows, kt * 4)  # rows m_tile*128 + sub*32 + row32, cols k_tile*4 + k4
    return t.contiguous().view(torch.float8_e4m3fn).float()


def decode_e2m1(q):
    """uint8 [N, K/2] (two codes per byte, even column in the low nibble) -> float32 [N, K]."""
    lut = torch.tensor(E2M1 + tuple(-v for v in E2M1), dtype=torch.float32)
    lo = lut[(q & 0x0F).long()]
    hi = lut[(q >> 4).long()]
    return torch.stack([lo, hi], dim=-1).reshape(q.shape[0], q.shape[1] * 2)


def decode_nvfp4_rht16(q, sf, sg, do_rht=True, rows_chunk=4096):
    """One NVFP4-RHT16 weight (q [N,K/2] uint8, sf swizzled uint8, sg [1] float32) -> float32 [N, K] in the original
    (un-rotated) basis. Done in row chunks so a 28672x5376 weight never needs more than a few hundred MB extra."""
    n_rows, k_cols = q.shape[0], q.shape[1] * 2
    scales = unswizzle_scales(sf, n_rows, k_cols)        # [N, K/16]
    g = float(sg.reshape(-1)[0])
    Rt = rht16_matrix().t().contiguous() if do_rht else None
    out = torch.empty(n_rows, k_cols, dtype=torch.float32)
    for r0 in range(0, n_rows, rows_chunk):
        r1 = min(n_rows, r0 + rows_chunk)
        w = decode_e2m1(q[r0:r1]).view(r1 - r0, k_cols // 16, 16)
        w = w * (scales[r0:r1] * g).unsqueeze(-1)
        if Rt is not None:
            w = w @ Rt
        out[r0:r1] = w.reshape(r1 - r0, k_cols)
    return out


def encode_nvfp4_rht16(w, do_rht=True):
    """Reference quantizer in plain torch, following nvfp4_quantize_rht16_kernel step by step (amax -> global scale
    -> rotate -> per-16 block fp8 scale -> round-to-nearest E2M1 -> swizzled store). Used by the tests to check the
    decoder; the release itself was made with their CUDA kernel."""
    n_rows, k_cols = w.shape
    w = w.float()
    amax = max(float(w.abs().max()), 1e-12)
    s_glob = amax * ((3.0 if do_rht else 1.0) / (6.0 * 448.0))
    x = w.view(n_rows, k_cols // 16, 16)
    if do_rht:
        x = x @ rht16_matrix()
    bm = x.abs().amax(-1)
    sb = (bm / (6.0 * s_glob + 1e-30)).clamp(max=448.0).to(torch.float8_e4m3fn)
    inv_eff = 1.0 / (sb.float() * s_glob).clamp_min(1e-30)
    y = x * inv_eff.unsqueeze(-1)
    # cudaRoundNearest to E2M1, written as the thresholds of fused_rht16_triton._fp4_code_pair (ties to even code)
    a = y.abs()
    code = ((a > 0.25).long() + (a >= 0.75).long() + (a > 1.25).long() + (a >= 1.75).long()
            + (a > 2.50).long() + (a >= 3.50).long() + (a > 5.00).long())
    code = code | ((y < 0).long() << 3)
    code = code.reshape(n_rows, k_cols).to(torch.uint8)
    q = (code[:, 0::2] | (code[:, 1::2] << 4)).contiguous()
    sbu = sb.view(torch.uint8).reshape(n_rows // TILE_N, 4, 32, k_cols // TILE_K, 4)   # [m_tile, sub, row32, k_tile, k4]
    sf = sbu.permute(0, 3, 2, 1, 4).reshape(n_rows // TILE_N, k_cols // TILE_K, TILE_SF).contiguous()
    return q, sf, torch.tensor([s_glob], dtype=torch.float32)


# --------------------------------------------------------------------------------------------- conversion

def _st_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
    return hdr, 8 + n


def is_rh_checkpoint(path):
    try:
        hdr, _ = _st_header(path)
    except Exception:  # noqa: BLE001
        return False
    meta = hdr.get("__metadata__", {}) or {}
    return meta.get("format") == FORMAT_ID or any(k.endswith(".wqkv.q") for k in hdr)


_DT = {"F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16, "U8": torch.uint8, "I8": torch.int8,
       "F8_E4M3": torch.float8_e4m3fn, "I64": torch.int64, "I32": torch.int32, "BOOL": torch.bool}
_DT_NAME = {v: k for k, v in _DT.items()}


class _Reader:
    """Reads single tensors from a safetensors file without loading the rest (plain file seeks)."""

    def __init__(self, path):
        self.path = path
        self.hdr, self.base = _st_header(path)
        self.meta = self.hdr.pop("__metadata__", {}) or {}
        self.f = open(path, "rb")

    def keys(self):
        return list(self.hdr.keys())

    def get(self, key):
        e = self.hdr[key]
        a, b = e["data_offsets"]
        self.f.seek(self.base + a)
        buf = bytearray(self.f.read(b - a))
        t = torch.frombuffer(buf, dtype=_DT[e["dtype"]]) if b > a else torch.empty(0, dtype=_DT[e["dtype"]])
        return t.reshape(e["shape"])

    def close(self):
        self.f.close()


class _Writer:
    """Streams tensors into a safetensors file: the header is laid out first from the planned shapes, then each tensor
    is written as it is produced, so the whole model never has to sit in memory."""

    def __init__(self, path, plan, metadata):
        self.path = path
        hdr, off = {}, 0
        self.order = []
        for key, (dtype, shape) in plan:
            nbytes = int(torch.empty(0, dtype=dtype).element_size() * math.prod(shape))
            hdr[key] = {"dtype": _DT_NAME[dtype], "shape": list(shape), "data_offsets": [off, off + nbytes]}
            self.order.append((key, nbytes))
            off += nbytes
        if metadata:
            hdr["__metadata__"] = {k: str(v) for k, v in metadata.items()}
        raw = json.dumps(hdr, separators=(",", ":")).encode()
        raw += b" " * ((8 - len(raw) % 8) % 8)
        self.f = open(path + ".tmp", "wb")
        self.f.write(struct.pack("<Q", len(raw)))
        self.f.write(raw)
        self.i = 0

    def write(self, key, t):
        k, nbytes = self.order[self.i]
        if k != key:
            raise RuntimeError(f"{LOG} writer order mismatch: expected {k}, got {key}")
        data = t.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes() if t.numel() else b""
        if len(data) != nbytes:
            raise RuntimeError(f"{LOG} {key}: {len(data)} bytes, planned {nbytes}")
        self.f.write(data)
        self.i += 1

    def close(self):
        self.f.close()
        if self.i != len(self.order):
            raise RuntimeError(f"{LOG} only {self.i}/{len(self.order)} tensors written")
        os.replace(self.path + ".tmp", self.path)


def _out_weight(w, fmt):
    """float32 weight -> list of (suffix, tensor) for the chosen output format."""
    if fmt == "bf16":
        return [("weight", w.to(torch.bfloat16))]
    amax = float(w.abs().max())
    scale = max(amax / 448.0, 1e-12)
    q = (w / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    meta = torch.tensor(list(json.dumps({"format": "float8_e4m3fn"}).encode()), dtype=torch.uint8)
    return [("weight", q), ("weight_scale", torch.tensor(scale, dtype=torch.float32)), ("comfy_quant", meta)]


def _plan_weight(shape, fmt):
    if fmt == "bf16":
        return [("weight", torch.bfloat16, shape)]
    n = len(json.dumps({"format": "float8_e4m3fn"}).encode())
    return [("weight", torch.float8_e4m3fn, shape), ("weight_scale", torch.float32, ()), ("comfy_quant", torch.uint8, (n,))]


def convert_checkpoint(src, dst, fmt="fp8", progress=None):
    """RH-H3 Infinite NVFP4-RHT16 single file -> ComfyUI-loadable MiniMax-H3 diffusion model file (bf16 or fp8)."""
    if fmt not in ("fp8", "bf16"):
        raise ValueError("fmt must be 'fp8' or 'bf16'")
    rd = _Reader(src)
    do_rht = str(rd.meta.get("do_rht", "true")).lower() != "false"
    wup_order = rd.meta.get("wup_order", "val,gate")
    keys = rd.keys()
    fused = sorted({k.rsplit(".", 2)[0] + "." + k.rsplit(".", 2)[1] for k in keys if k.endswith((".q", ".sf", ".sg"))
                    and k.rsplit(".", 2)[1] in FUSED})
    fused_parts = {f + s for f in fused for s in (".q", ".sf", ".sg")}
    plain = [k for k in keys if k not in fused_parts]

    plan, jobs = [], []
    for k in plain:
        e = rd.hdr[k]
        plan.append((k, (_DT[e["dtype"]], tuple(e["shape"]))))
        jobs.append(("copy", k, k))
    for f in fused:
        prefix, short = f.rsplit(".", 1)
        n_rows, half_k = rd.hdr[f + ".q"]["shape"]
        name = prefix + "." + FUSED[short]
        for suffix, dt, shp in _plan_weight((n_rows, half_k * 2), fmt):
            plan.append((name + "." + suffix, (dt, shp)))
        jobs.append(("fused", f, name))

    cfg = rd.meta.get("transformer_config_json")
    meta = {"converted_from": FORMAT_ID, "release_id": rd.meta.get("release_id", ""),
            "lora_sha256": rd.meta.get("lora_sha256", ""), "converter": "comfyui-zld rh_h3.py", "weights": fmt}
    if cfg:
        meta["rh_transformer_config_json"] = cfg
    wr = _Writer(dst, plan, meta)
    try:
        total = len(jobs)
        for i, (kind, k, name) in enumerate(jobs):
            if kind == "copy":
                wr.write(k, rd.get(k))
            else:
                w = decode_nvfp4_rht16(rd.get(k + ".q"), rd.get(k + ".sf"), rd.get(k + ".sg"), do_rht=do_rht)
                if k.endswith(".wup") and wup_order.replace(" ", "") == "val,gate":
                    val, gate = w.chunk(2, dim=0)       # ComfyUI's mlp.fc1 stores [gate, val]
                    w = torch.cat((gate, val), dim=0)
                for suffix, t in _out_weight(w, fmt):
                    wr.write(name + "." + suffix, t)
                del w
            if progress is not None:
                progress(i + 1, total)
        wr.close()
    finally:
        rd.close()
        if os.path.exists(dst + ".tmp"):
            try:
                os.remove(dst + ".tmp")
            except OSError:
                pass
    return {"tensors": len(plan), "fused_weights": len(fused), "rotated": do_rht, "format": fmt}


# --------------------------------------------------------------------------------------------- window drift correction

def _pc_basis(x):
    """24 channels x M samples (centered inside) -> eigvecs (columns, descending) and eigvals."""
    x = x - x.mean(1, keepdim=True)
    cov = (x @ x.T / max(1, x.shape[1])).double()
    ev, E = torch.linalg.eigh(cov)
    return E.flip(1).float(), ev.flip(0).float()


def reference_stats(z):
    """physics.compute_ref_stats on a video latent [1, C, T, H, W] (C = 24 for H3)."""
    z = z.detach().float()
    C = z.shape[1]
    E, ev = _pc_basis(z[0].reshape(C, -1))
    H, W = z.shape[-2], z.shape[-1]
    F2 = torch.fft.rfft2(z, norm="ortho")
    pwr = F2.abs().pow(2).mean(dim=(0, 1, 2))
    fy = torch.fft.fftfreq(H)[:, None]
    fx = torch.fft.rfftfreq(W)[None, :]
    r = (fx ** 2 + fy ** 2).sqrt()
    bins = torch.linspace(0.0, 0.72, 17)
    ref_rad = []
    for bi in range(16):
        m = (r >= bins[bi]) & (r < bins[bi + 1])
        ref_rad.append(float(pwr[m].mean()) if m.any() else 1.0)
    p2_ch = F2.abs().pow(2).mean(dim=(0, 2))
    m_hi = r >= 0.25
    ch_hi_ref = p2_ch[:, m_hi].mean(dim=-1) if m_hi.any() else torch.ones(C)
    ring = torch.zeros_like(p2_ch)
    for bi in range(16):
        m = (r >= bins[bi]) & (r < bins[bi + 1])
        if m.any():
            ring[:, m] = p2_ch[:, m].mean(dim=-1, keepdim=True)
    return {"E": E, "ev": ev, "r": r, "bins": bins, "ref_rad": ref_rad, "ch_hi_ref": ch_hi_ref,
            "p2_notch_base": torch.maximum(p2_ch, 2.0 * ring).clamp_min(1e-6),
            "ch_mean": z.mean(dim=(2, 3, 4), keepdim=True),
            "ch_std": z.std(dim=(2, 3, 4), keepdim=True, unbiased=False).clamp_min(1e-5)}


def _pc_minor_gain(z, ref, cap, from_idx, per_pc_cap):
    C = z.shape[1]
    x = z[0].reshape(C, -1).float()
    x = x - x.mean(1, keepdim=True)
    E, ev = ref["E"], ref["ev"].clamp_min(1e-9)
    ratios = (E.T @ x).pow(2).mean(1) / ev
    g = torch.ones(C)
    if per_pc_cap > 0.0:
        mr = ratios[from_idx:]
        g[from_idx:] = torch.where(mr > per_pc_cap, (per_pc_cap / mr).sqrt(), torch.ones_like(mr))
    post = float((ratios[from_idx:] * g[from_idx:] ** 2).sum())
    if post > cap:
        g[from_idx:] = g[from_idx:] * float((cap / post) ** 0.5)
    return g, float(g[from_idx:].min()) if C > from_idx else 1.0


def _pc_apply(z, ref, g):
    C, T, H, W = z.shape[1:]
    x = z[0].reshape(C, -1).float()
    m = x.mean(1, keepdim=True)
    y = (ref["E"].T @ (x - m)) * g[:, None]
    return (ref["E"] @ y + m).reshape(1, C, T, H, W)


def stabilize(z_in, ref, strength=1.0, dc_strength=None, pc_minor_cap=16.3, pc_minor_from=8, per_pc_cap=1.10,
              fft_min_radius=0.09, ch_hi_cap=1.12, spike_cap=3.2, ch_std_cap=1.02, ch_std_floor=0.99,
              mean_deadzone=0.002, mean_pull=0.92):
    """physics.apply_spectral_cov_stabilizer (the paper's S_s), quantile guard omitted (off by default upstream).
    z_in: [1, C, T, H, W]. Returns float32 of the same shape."""
    z = z_in.float().clone()
    if strength <= 0.0:
        return z
    C = z.shape[1]
    dc_s = float(dc_strength) if dc_strength is not None else max(float(strength), 0.90)
    # 1. channel means, deadzoned
    dm = z.mean(dim=(2, 3, 4), keepdim=True) - ref["ch_mean"]
    z = z - (mean_pull * dc_s) * (torch.sign(dm) * (dm.abs() - mean_deadzone).clamp_min(0.0))
    # 2. minor principal components: per-mode and total ceilings
    g_pc, g_min = _pc_minor_gain(z, ref, pc_minor_cap, pc_minor_from, per_pc_cap)
    if g_min < 1.0:
        z = _pc_apply(z, ref, 1.0 - strength * (1.0 - g_pc))
    # 3. spectra
    F2 = torch.fft.rfft2(z, norm="ortho")
    pwr = F2.abs().pow(2).mean(dim=(0, 1, 2))
    r, bins, ref_rad = ref["r"], ref["bins"], ref["ref_rad"]
    for bi in range(16):
        if float(bins[bi]) < fft_min_radius:
            continue
        m = (r >= bins[bi]) & (r < bins[bi + 1])
        if m.any():
            cur, tgt = float(pwr[m].mean()), float(ref_rad[bi]) * 1.03
            if cur > tgt:
                F2[..., m] = F2[..., m] * (1.0 - strength * (1.0 - (tgt / cur) ** 0.5))
    if ch_hi_cap > 0.0:
        m_hi = r >= 0.25
        if m_hi.any():
            cur = F2.abs().pow(2).mean(dim=(0, 2))[..., m_hi].mean(dim=-1)
            tgt = ref["ch_hi_ref"].clamp_min(1e-6) * ch_hi_cap
            g = torch.where(cur > tgt, (tgt / cur).sqrt(), torch.ones_like(cur))
            g = 1.0 - strength * (1.0 - g)
            if float(g.min()) < 0.999:
                F2[:, :, :, m_hi] = F2[:, :, :, m_hi] * g.view(1, C, 1, 1)
    if spike_cap > 0.0:
        m_sp = r >= 0.16
        if m_sp.any():
            p2 = F2.abs().pow(2).mean(dim=(0, 2))
            lim = ref["p2_notch_base"] * spike_cap
            over = (p2 > lim) & m_sp.unsqueeze(0)
            if over.any():
                g = torch.where(over, (lim / p2.clamp_min(1e-9)).sqrt(), torch.ones_like(p2))
                s = min(1.0, strength * 1.40)
                F2 = F2 * (1.0 - s * (1.0 - g)).unsqueeze(0).unsqueeze(2)
    z = torch.fft.irfft2(F2, s=(z.shape[-2], z.shape[-1]), norm="ortho")
    # 4. channel std band
    m2 = z.mean(dim=(2, 3, 4), keepdim=True)
    s_ratio = z.std(dim=(2, 3, 4), keepdim=True, unbiased=False).clamp_min(1e-5) / ref["ch_std"]
    cap_g = torch.where(s_ratio > ch_std_cap, ch_std_cap / s_ratio, torch.ones_like(s_ratio))
    if ch_std_floor > 0.0:
        floor_g = torch.where(s_ratio < ch_std_floor, ch_std_floor / s_ratio, torch.ones_like(s_ratio)).clamp(1.0, 1.08)
        cap_g = torch.where(s_ratio < ch_std_floor, floor_g, cap_g)
    cap_g = 1.0 - dc_s * (1.0 - cap_g)
    return ((z - m2) * cap_g + m2).contiguous()


HIST_STAB_RAMP = (1.00, 1.00, 0.88, 0.72, 0.55, 0.35, 0.20)


def ramped(z, ref, strength, ramp=HIST_STAB_RAMP):
    """History correction C (paper eq. 6): H + rho * (S_s(H) - H) with rho per latent frame, oldest first. Ramps
    shorter than T are padded with their last value."""
    full = stabilize(z, ref, strength=strength)
    T = z.shape[2]
    rho = list(ramp[:T]) + [ramp[-1]] * max(0, T - len(ramp))
    rho = torch.tensor(rho, dtype=torch.float32).view(1, 1, T, 1, 1)
    zf = z.float()
    return zf + rho * (full - zf)


# --------------------------------------------------------------------------------------------- 9+3 reference budget

def plan_ref_sizes(n_img, n_vid, canvas_w, canvas_h, hero=0):
    """plan_ref_resolutions: (short_edge, max_long) per image ref (hero index gets the larger size), and the
    (short_edge, max_long) used for every video ref."""
    canvas_short, canvas_long = min(canvas_w, canvas_h), max(canvas_w, canvas_h)
    imgs = []
    for i in range(n_img):
        is_hero = (i == hero)
        if n_img <= 2 and n_vid == 0:
            imgs.append((min(768, canvas_short) if is_hero else 512, min(1024, canvas_long)))
        else:
            imgs.append((512, 768) if is_hero else (384, 512))
    vid = (224, 384) if (n_vid >= 2 or n_img >= 4) else (288, 512)
    return imgs, vid


def resize_32_aspect_size(w, h, target_short, max_long):
    """omni_ref_prefix.resize_32_aspect, sizes only."""
    t_short = max(64, (int(target_short) // 32) * 32)
    m_long = max(t_short, (int(max_long) // 32) * 32)
    if w <= h:
        nw = t_short
        nh = max(64, (int(round(h * nw / max(1, w))) // 32) * 32)
        if nh > m_long:
            nh = m_long
            nw = max(64, (int(round(w * nh / max(1, h))) // 32) * 32)
    else:
        nh = t_short
        nw = max(64, (int(round(w * nh / max(1, h))) // 32) * 32)
        if nw > m_long:
            nw = m_long
            nh = max(64, (int(round(h * nw / max(1, w))) // 32) * 32)
    return nw, nh


def resize_images(img, w, h):
    """ComfyUI IMAGE [B,H,W,C] -> [B,h,w,C], lanczos-like (bicubic antialias)."""
    if img.shape[1] == h and img.shape[2] == w:
        return img
    x = img.movedim(-1, 1).float()
    x = torch.nn.functional.interpolate(x, size=(h, w), mode="bicubic", antialias=True, align_corners=False)
    return x.clamp(0, 1).movedim(1, -1).to(img.dtype)
