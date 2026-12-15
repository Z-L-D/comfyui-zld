# speed_probe.py
#
# Phase 0 of the speed-up roadmap (research/Training-free speed-ups - cross-science survey and roadmap.md):
# one common currency for every speed node, so each setting lands as a point on a
# "how much faster" vs "how far from the full-compute result" plot.
#
#   Speed Timer        MODEL -> MODEL. Times every sampling run on that model (GPU-synchronised wall time,
#                      diffusion-model calls, peak VRAM). Hands the numbers to a Speed Error Probe in the same
#                      prompt and, with a log_tag, writes a SpeedTimer row to output/zld_runs/<tag>.jsonl.
#   Speed Error Probe  Compares a result with a stored full-compute reference of the same prompt and seed:
#                      latent error (relative L2, cosine, PSNR, low/high-frequency split, worst frame),
#                      decoded image/video error (PSNR, SSIM, mean abs diff, worst frame) and audio error
#                      (SNR, spectral distance in dB). Stores the reference itself when asked. Writes one
#                      SpeedErrorProbe row per run with speed-up, the combined compute_fraction of the speed
#                      nodes that ran with the same tag in this prompt, and all error numbers.
#   Speed Pareto View  Reads SpeedErrorProbe rows of several tags back from output/zld_runs/ and draws the
#                      speed vs error scatter with the Pareto front; also returns a table.
#
# Files: references live in output/zld_speedref/<name>.safetensors (tensors only, loaded with safetensors, never
# unpickled). Names go through runlog.safe_tag, so they cannot leave that folder.

import json
import math
import os
import time

import torch
import torch.nn.functional as F

from . import runlog

REF_SUBFOLDER = "zld_speedref"
MAX_REF_FRAMES = 16           # decoded frames kept in a reference (evenly spaced)
MAX_REF_SIDE = 1024           # decoded frames are stored at most this long on their long side
MAX_AUDIO_SECONDS = 600


# ----------------------------------------------------------------------------------------------- timer

_TIMES = {}       # safe tag -> list of {"pid", "sample_s", "model_calls", "peak_mib", "t"}


def _sync():
    try:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception:
        pass


def _peak_reset():
    try:
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass


def _peak_mib():
    try:
        if torch.cuda.is_available():
            return torch.cuda.max_memory_allocated() / 2 ** 20
    except Exception:
        pass
    return None


class TimerState:
    def __init__(self, tag, label):
        self.tag = runlog.safe_tag(tag)
        self.label = label
        self.calls = 0
        self.t0 = None

    def on_start(self):
        self.calls = 0
        _sync()
        _peak_reset()
        self.t0 = time.perf_counter()

    def on_end(self):
        _sync()
        dt = time.perf_counter() - (self.t0 or time.perf_counter())
        peak = _peak_mib()
        e = {"pid": runlog.current_prompt_id(), "sample_s": dt, "model_calls": self.calls, "peak_mib": peak,
             "t": time.time(), "label": self.label}
        lst = _TIMES.setdefault(self.tag, [])
        lst.append(e)
        del lst[:-64]
        head = (f"[ZLD][SpeedTimer] {self.label + ': ' if self.label else ''}sampling {dt:.2f} s, "
                f"{self.calls} model calls" + (f", peak {peak:.0f} MiB" if peak is not None else ""))
        print(head)
        if self.tag:
            runlog.emit(self.tag, "SpeedTimer", head,
                        metrics={"sample_s": float(dt), "model_calls": int(self.calls),
                                 "peak_vram_mib": None if peak is None else float(peak)},
                        settings={"label": self.label})


def attach_timer(model, tag, label=""):
    import comfy.patcher_extension as pe
    m = model.clone()
    st = TimerState(tag, label)

    def count(executor, *args, **kwargs):
        st.calls += 1
        return executor(*args, **kwargs)

    key = "zld_speed_timer"
    m.remove_wrappers_with_key(pe.WrappersMP.DIFFUSION_MODEL, key)
    m.add_wrapper_with_key(pe.WrappersMP.DIFFUSION_MODEL, key, count)
    runlog.attach_flush(m, key, st.on_start, st.on_end)
    return m


def take_times(tag):
    """Timer entries for this tag from the current prompt (all unconsumed ones outside a server); consumed."""
    t = runlog.safe_tag(tag)
    lst = _TIMES.get(t, [])
    pid = runlog.current_prompt_id()
    mine = [e for e in lst if pid is None or e["pid"] == pid]
    _TIMES[t] = [e for e in lst if e not in mine]
    return mine


def combined_compute_fraction(tag):
    """Product over nodes of each node's mean compute_fraction, from rows written for this tag in this prompt."""
    if not runlog.safe_tag(tag):
        return None, []
    per = {}
    for r in runlog.recent_rows(tag, runlog.current_prompt_id()):
        n = r.get("node")
        if n in ("SpeedTimer", "SpeedErrorProbe"):
            continue
        cf = r.get("compute_fraction")
        if isinstance(cf, (int, float)):
            per.setdefault(n, []).append(float(cf))
    if not per:
        return None, []
    prod = 1.0
    for v in per.values():
        prod *= sum(v) / len(v)
    return prod, sorted(per)


# ----------------------------------------------------------------------------------------------- references

def ref_path(name):
    import folder_paths
    root = os.path.realpath(os.path.join(folder_paths.get_output_directory(), REF_SUBFOLDER))
    n = runlog.safe_tag(name)
    if not n:
        return root, None
    p = os.path.realpath(os.path.join(root, n + ".safetensors"))
    if os.path.dirname(p) != root:
        raise ValueError("bad reference name")
    return root, p


def latent_parts(latent):
    s = latent["samples"] if isinstance(latent, dict) else latent
    if getattr(s, "is_nested", False):
        return [t.detach().float().cpu() for t in s.tensors]
    return [s.detach().float().cpu()]


def _frame_index(n):
    if n <= MAX_REF_FRAMES:
        return list(range(n))
    return sorted({int(round(i * (n - 1) / (MAX_REF_FRAMES - 1))) for i in range(MAX_REF_FRAMES)})


def prep_frames(images):
    """IMAGE [N,H,W,C] float 0..1 -> (uint8 [n,h,w,3] of evenly spaced frames at <= MAX_REF_SIDE, index, N)."""
    x = images.detach().float().cpu()[..., :3].clamp(0, 1)
    n = x.shape[0]
    idx = _frame_index(n)
    x = x[idx]
    h, w = x.shape[1:3]
    s = MAX_REF_SIDE / max(h, w)
    if s < 1:
        x = F.interpolate(x.permute(0, 3, 1, 2), size=(max(1, round(h * s)), max(1, round(w * s))), mode="area").permute(0, 2, 3, 1)
    return (x * 255).round().to(torch.uint8), idx, n


def save_reference(name, lat_parts, frames=None, audio=None, meta=None):
    from safetensors.torch import save_file
    root, p = ref_path(name)
    if p is None:
        return None
    os.makedirs(root, exist_ok=True)
    tensors = {f"latent_{i}": t.contiguous() for i, t in enumerate(lat_parts)}
    md = dict(meta or {})
    if frames is not None:
        tensors["frames"] = frames[0].contiguous()
        md["frame_index"] = frames[1]
        md["frame_count"] = frames[2]
    if audio is not None:
        wav, sr = audio
        tensors["audio"] = wav.to(torch.float16).contiguous()
        md["sample_rate"] = int(sr)
    md["created"] = time.strftime("%Y-%m-%d %H:%M:%S")
    save_file(tensors, p, metadata={"zld_speedref": json.dumps(runlog._clean(md))})
    return p


def load_reference(name):
    from safetensors import safe_open
    root, p = ref_path(name)
    if p is None or not os.path.exists(p):
        return None
    out = {"latents": [], "frames": None, "audio": None}
    with safe_open(p, framework="pt", device="cpu") as f:
        md = json.loads((f.metadata() or {}).get("zld_speedref", "{}"))
        keys = set(f.keys())
        i = 0
        while f"latent_{i}" in keys:
            out["latents"].append(f.get_tensor(f"latent_{i}"))
            i += 1
        if "frames" in keys:
            out["frames"] = f.get_tensor("frames")
        if "audio" in keys:
            out["audio"] = f.get_tensor("audio").float()
    out["meta"] = md
    return out


# ----------------------------------------------------------------------------------------------- metrics

def _rel(a, b):
    return float((a - b).norm() / b.norm().clamp_min(1e-12))


def _pool_lowpass(x, k=4):
    """Low-pass by average pooling over the last spatial dims (2 for images/video frames, 1 for audio latents)."""
    if x.ndim == 5:          # [B,C,T,H,W] -> frames as batch
        B, C, T, H, W = x.shape
        y = x.permute(0, 2, 1, 3, 4).reshape(B * T, C, H, W)
        lo = F.interpolate(F.avg_pool2d(y, k, ceil_mode=True), size=(H, W), mode="nearest")
        return lo.reshape(B, T, C, H, W).permute(0, 2, 1, 3, 4)
    if x.ndim == 4:
        H, W = x.shape[-2:]
        return F.interpolate(F.avg_pool2d(x, k, ceil_mode=True), size=(H, W), mode="nearest")
    if x.ndim == 3:
        L = x.shape[-1]
        return F.interpolate(F.avg_pool1d(x, k, ceil_mode=True), size=L, mode="nearest")
    return x


def latent_metrics(a, b, prefix="latent"):
    a, b = a.float(), b.float()
    d = {}
    if a.shape != b.shape:
        return {prefix + "_note": f"shape differs: {tuple(a.shape)} vs reference {tuple(b.shape)}"}
    d[prefix + "_rel_l2"] = _rel(a, b)
    d[prefix + "_cos"] = float(F.cosine_similarity(a.flatten(), b.flatten(), dim=0))
    rng = float(b.max() - b.min())
    mse = float(((a - b) ** 2).mean())
    d[prefix + "_psnr"] = 99.0 if mse <= 0 else float(10 * math.log10(max(rng, 1e-12) ** 2 / mse))
    if a.ndim >= 3 and min(a.shape[-1], a.shape[-2] if a.ndim >= 4 else a.shape[-1]) >= 4:
        la, lb = _pool_lowpass(a), _pool_lowpass(b)
        d[prefix + "_low_rel"] = _rel(la, lb)
        d[prefix + "_high_rel"] = _rel(a - la, b - lb)
    if a.ndim == 5 and a.shape[2] > 1:
        per = [(a[:, :, t] - b[:, :, t]).norm() / b[:, :, t].norm().clamp_min(1e-12) for t in range(a.shape[2])]
        d[prefix + "_worst_frame_rel"] = float(max(per))
    return d


def _luma(x):          # [n,h,w,3] 0..1 -> [n,1,h,w]
    return (0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2]).unsqueeze(1)


def _gauss(size=11, sigma=1.5):
    g = torch.arange(size, dtype=torch.float32) - (size - 1) / 2
    g = torch.exp(-g ** 2 / (2 * sigma ** 2))
    g = g / g.sum()
    return g


def ssim_per_frame(a, b):
    """Gaussian-window SSIM on luma (Wang et al. 2004 constants), one value per frame. a, b: [n,h,w,3] 0..1."""
    x, y = _luma(a), _luma(b)
    g = _gauss()
    k = min(11, x.shape[-1], x.shape[-2])
    if k < 11:
        g = _gauss(k, 1.5 * k / 11)
    gh, gw = g.view(1, 1, 1, -1), g.view(1, 1, -1, 1)

    def blur(t):
        return F.conv2d(F.conv2d(t, gh), gw)

    c1, c2 = 0.01 ** 2, 0.03 ** 2
    mx, my = blur(x), blur(y)
    sxx = blur(x * x) - mx * mx
    syy = blur(y * y) - my * my
    sxy = blur(x * y) - mx * my
    s = ((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx * mx + my * my + c1) * (sxx + syy + c2))
    return s.mean(dim=(1, 2, 3))


def image_metrics(test_u8, ref_u8):
    if test_u8.shape != ref_u8.shape:
        return {"img_note": f"frames differ: {tuple(test_u8.shape)} vs reference {tuple(ref_u8.shape)}"}
    a, b = test_u8.float() / 255, ref_u8.float() / 255
    mse = ((a - b) ** 2).mean(dim=(1, 2, 3)).clamp_min(1e-12)
    psnr = (10 * torch.log10(1.0 / mse)).clamp(max=99.0)   # identical frames count as 99 dB
    ss = ssim_per_frame(a, b)
    d = {"img_psnr": float(psnr.mean()), "img_ssim": float(ss.mean()),
         "img_mad_pct": float((a - b).abs().mean() * 100), "img_frames": int(a.shape[0])}
    if a.shape[0] > 1:
        d["img_worst_ssim"] = float(ss.min())
    return d


def _mono(w):            # [C,L] -> [L]
    return w.float().mean(0) if w.ndim == 2 else w.float()


def audio_metrics(test, ref, sr_test, sr_ref):
    if int(sr_test) != int(sr_ref):
        return {"aud_note": f"sample rates differ ({sr_test} vs {sr_ref})"}
    a, b = test.float(), ref.float()
    if a.shape[0] != b.shape[0]:
        a, b = _mono(a)[None], _mono(b)[None]
    L = min(a.shape[-1], b.shape[-1])
    a, b = a[..., :L], b[..., :L]
    err = float(((a - b) ** 2).sum())
    sig = float((b ** 2).sum())
    d = {"aud_snr_db": 99.0 if err <= 0 else float(10 * math.log10(max(sig, 1e-20) / err))}
    if L >= 4096:
        win = torch.hann_window(2048)
        sa = torch.stft(_mono(a), 2048, 512, window=win, return_complex=True).abs()
        sb = torch.stft(_mono(b), 2048, 512, window=win, return_complex=True).abs()
        da, db = 20 * torch.log10(sa + 1e-7), 20 * torch.log10(sb + 1e-7)
        m = db > (db.max() - 80)
        d["aud_spec_db"] = float((da - db).abs()[m].mean()) if bool(m.any()) else 0.0
    d["aud_seconds"] = L / float(sr_ref)
    return d


_LUT = torch.tensor([[0.0, 0.0, 0.02], [0.23, 0.04, 0.41], [0.58, 0.15, 0.40], [0.88, 0.39, 0.16], [0.99, 0.91, 0.55]])


def colormap(v):
    """v in 0..1 [...] -> RGB [..., 3] (dark purple -> orange -> pale yellow)."""
    x = v.clamp(0, 1) * (len(_LUT) - 1)
    i = x.floor().long().clamp(max=len(_LUT) - 2)
    f = (x - i.float()).unsqueeze(-1)
    return _LUT[i] * (1 - f) + _LUT[i + 1] * f


def error_map_images(test_u8, ref_u8):
    d = (test_u8.float() - ref_u8.float()).abs().mean(-1) / 255
    s = float(torch.quantile(d.flatten()[:: max(1, d.numel() // 1_000_000)], 0.99).clamp_min(1e-6))
    return colormap(d / s)


def error_map_latent(a, b):
    d = (a.float() - b.float()).norm(dim=1)            # over channels
    if d.ndim == 4:                                     # [B,T,H,W] video -> frames
        d = d[0][_frame_index(d.shape[1])]
    elif d.ndim == 2:                                   # [B,L] audio latent -> a strip
        d = d[:1, None, :].expand(1, 32, d.shape[-1])
    s = float(torch.quantile(d.flatten(), 0.99).clamp_min(1e-6))
    img = colormap(d / s)
    if img.shape[1] * 8 <= 2048 and img.shape[2] * 8 <= 4096:
        img = img.repeat_interleave(8, 1).repeat_interleave(8, 2)
    return img


def blank():
    return torch.zeros(1, 64, 64, 3)


# ----------------------------------------------------------------------------------------------- probe

def run_probe(samples, reference_name, mode, reference=None, images=None, audio=None, log_tag=""):
    """Returns (error_map IMAGE, report str, row dict)."""
    parts = latent_parts(samples)
    times = take_times(log_tag)
    sample_s = sum(e["sample_s"] for e in times) if times else None
    calls = sum(e["model_calls"] for e in times) if times else None
    peaks = [e["peak_mib"] for e in times if e.get("peak_mib") is not None]
    cf, cf_nodes = combined_compute_fraction(log_tag)

    frames = prep_frames(images) if images is not None else None
    aud = None
    if audio is not None:
        w = audio["waveform"][0].detach().float().cpu()
        sr = int(audio["sample_rate"])
        aud = (w[..., : sr * MAX_AUDIO_SECONDS], sr)

    metrics = {}
    if sample_s is not None:
        metrics["sample_s"] = float(sample_s)
        metrics["model_calls"] = int(calls)
    if peaks:
        metrics["peak_vram_mib"] = float(max(peaks))
    notes = []
    err_img = None
    have_name = bool(runlog.safe_tag(reference_name))
    ref = None
    if reference is not None:
        ref = {"latents": latent_parts(reference), "frames": None, "audio": None, "meta": {}}
        role = "measure"
    else:
        existing = load_reference(reference_name) if have_name and mode != "store_reference" else None
        if mode == "store_reference" or (mode == "auto" and existing is None):
            role = "reference"
        else:
            role = "measure"
            ref = existing
            if ref is None:
                notes.append("no reference stored under this name yet" if have_name else "no reference name or reference latent")

    if role == "reference":
        if not have_name:
            notes.append("set reference_name to store a reference")
        else:
            save_reference(reference_name, parts, frames, aud,
                           meta={"sample_s": sample_s, "model_calls": calls, "compute_fraction": cf,
                                 "shapes": [list(t.shape) for t in parts]})
            notes.append(f"stored reference '{runlog.safe_tag(reference_name)}'")
        metrics["speedup"] = 1.0
    elif ref is not None:
        rl = ref["latents"]
        for i, (a, b) in enumerate(zip(parts, rl)):
            metrics.update(latent_metrics(a, b, "latent" if i == 0 else f"latent{i}"))
        if len(parts) != len(rl):
            notes.append(f"latent parts differ ({len(parts)} vs {len(rl)})")
        if frames is not None and ref.get("frames") is not None:
            metrics.update(image_metrics(frames[0], ref["frames"]))
            if frames[0].shape == ref["frames"].shape:
                err_img = error_map_images(frames[0], ref["frames"])
        if aud is not None and ref.get("audio") is not None:
            metrics.update(audio_metrics(aud[0], ref["audio"], aud[1], ref["meta"].get("sample_rate", aud[1])))
        if err_img is None and parts and rl and parts[0].shape == rl[0].shape:
            err_img = error_map_latent(parts[0], rl[0])
        base_s = ref["meta"].get("sample_s")
        if base_s and sample_s:
            metrics["baseline_s"] = float(base_s)
            metrics["speedup"] = float(base_s) / max(sample_s, 1e-9)
    for k in [k for k in metrics if k.endswith("_note")]:
        notes.append(metrics.pop(k))

    bits = []
    if "speedup" in metrics and role == "measure":
        bits.append(f"{metrics['speedup']:.2f}x faster ({metrics['sample_s']:.1f} s vs {metrics['baseline_s']:.1f} s)")
    elif sample_s is not None:
        bits.append(f"sampling {sample_s:.1f} s")
    if cf is not None:
        bits.append(f"compute {cf:.2f}")
    for k, fmt in (("latent_rel_l2", "latent rel err {:.4f}"), ("img_psnr", "PSNR {:.1f} dB"), ("img_ssim", "SSIM {:.3f}"),
                   ("aud_snr_db", "audio SNR {:.1f} dB"), ("aud_spec_db", "spectral diff {:.2f} dB")):
        if k in metrics:
            bits.append(fmt.format(metrics[k]))
    head = f"[ZLD][SpeedProbe] {role}: " + (", ".join(bits) or "no numbers") + ("" if not notes else " | " + "; ".join(notes))
    print(head)
    row = None
    if runlog.safe_tag(log_tag):
        row = runlog.emit(log_tag, "SpeedErrorProbe", head, metrics=dict(metrics, role=role),
                          compute_fraction=cf,
                          settings={"reference_name": runlog.safe_tag(reference_name), "mode": mode,
                                    "speed_nodes": cf_nodes, "timed_runs": len(times)},
                          role=role, notes=notes)
    lines = [head] + [f"{k}: {v:.5g}" if isinstance(v, float) else f"{k}: {v}" for k, v in sorted(metrics.items())]
    if cf_nodes:
        lines.append("speed nodes: " + ", ".join(cf_nodes))
    return (err_img if err_img is not None else blank()), "\n".join(lines), row


# ----------------------------------------------------------------------------------------------- Pareto view

AXES = {
    # name: (metric key, higher is better, label)
    "speedup": ("speedup", True, "speed-up vs reference (x)"),
    "compute_fraction": ("compute_fraction", False, "compute fraction (share of full work)"),
    "sample_s": ("sample_s", False, "sampling time (s)"),
    "latent_rel_l2": ("latent_rel_l2", False, "latent relative L2 error"),
    "latent_high_rel": ("latent_high_rel", False, "latent high-frequency rel. error"),
    "latent_low_rel": ("latent_low_rel", False, "latent low-frequency rel. error"),
    "img_psnr": ("img_psnr", True, "image PSNR (dB)"),
    "img_ssim": ("img_ssim", True, "image SSIM"),
    "img_mad_pct": ("img_mad_pct", False, "image mean abs diff (%)"),
    "aud_snr_db": ("aud_snr_db", True, "audio SNR (dB)"),
    "aud_spec_db": ("aud_spec_db", False, "audio spectral diff (dB)"),
}


def _pattern_ok(p):
    return p and all(c.isascii() and (c.isalnum() or c in "-_.*?") for c in p) and ".." not in p and not p.startswith(".")


def read_probe_rows(patterns):
    """{tag: [rows]} of SpeedErrorProbe rows for every log file in output/zld_runs matching one of the patterns."""
    import fnmatch
    import folder_paths
    root = os.path.realpath(os.path.join(folder_paths.get_output_directory(), runlog.SUBFOLDER))
    if not os.path.isdir(root):
        return {}
    files = sorted(f for f in os.listdir(root) if f.endswith(".jsonl"))
    out = {}
    for pat in patterns:
        pat = pat.strip()
        if not _pattern_ok(pat):
            continue
        for f in files:
            tag = f[:-6]
            if tag in out or not fnmatch.fnmatchcase(tag, pat):
                continue
            p = os.path.realpath(os.path.join(root, f))
            if os.path.dirname(p) != root or os.path.getsize(p) > runlog.MAX_FILE_BYTES + 1024:
                continue
            rows = []
            with open(p, encoding="utf-8") as fh:
                for line in fh:
                    try:
                        r = json.loads(line)
                    except Exception:
                        continue
                    if isinstance(r, dict) and r.get("node") == "SpeedErrorProbe":
                        rows.append(r)
            if rows:
                out[tag] = rows
    return out


def aggregate(rows_by_tag, last_n=0):
    """Per tag: mean of every numeric metric over its measured rows (reference rows give speedup 1, error 0)."""
    agg = {}
    for tag, rows in rows_by_tag.items():
        if last_n > 0:
            rows = rows[-last_n:]
        vals = {}
        roles = set()
        for r in rows:
            m = dict(r.get("metrics") or {})
            role = m.get("role") or r.get("role")
            roles.add(role)
            if isinstance(r.get("compute_fraction"), (int, float)):
                m["compute_fraction"] = r["compute_fraction"]
            elif role == "reference":
                m["compute_fraction"] = 1.0
            for k, v in m.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    vals.setdefault(k, []).append(float(v))
        a = {k: sum(v) / len(v) for k, v in vals.items()}
        a["_runs"] = len(rows)
        a["_reference"] = roles == {"reference"}
        agg[tag] = a
    return agg


def pareto(points, x_hi, y_hi):
    """points: [(tag, x, y)] -> set of tags on the front (better = higher when *_hi, else lower)."""
    sx = 1 if x_hi else -1
    sy = 1 if y_hi else -1
    front = set()
    for t, x, y in points:
        dominated = any((sx * x2 >= sx * x and sy * y2 >= sy * y) and (sx * x2 > sx * x or sy * y2 > sy * y)
                        for t2, x2, y2 in points if t2 != t)
        if not dominated:
            front.add(t)
    return front


def _short_labels(tags):
    if len(tags) < 2:
        return {t: t for t in tags}
    pre = os.path.commonprefix(list(tags))
    cut = pre.rfind(".") + 1 if "." in pre else len(pre)
    return {t: (t[cut:] or t) for t in tags}


def draw_plot(points, front, xl, yl, title, width=1024, height=640):
    from PIL import Image, ImageDraw, ImageFont
    img = Image.new("RGB", (width, height), (24, 24, 28))
    d = ImageDraw.Draw(img)
    try:
        font = ImageFont.load_default(size=14)
    except TypeError:
        font = ImageFont.load_default()
    L, R, T, B = 80, 24, 60, 64
    d.text((L, 8), title, fill=(230, 230, 230), font=font)
    if not points:
        d.text((L, height // 2), "No SpeedErrorProbe rows with both numbers for these tags.", fill=(220, 120, 120), font=font)
        return img
    xs = [p[1] for p in points]
    ys = [p[2] for p in points]

    def span(v):
        lo, hi = min(v), max(v)
        if hi - lo < 1e-12:
            lo, hi = lo - 0.5 * (abs(lo) + 1e-3), hi + 0.5 * (abs(hi) + 1e-3)
        pad = 0.08 * (hi - lo)
        return (max(0.0, lo - pad) if lo >= 0 else lo - pad), hi + pad

    x0, x1 = span(xs)
    y0, y1 = span(ys)

    def px(x):
        return L + (x - x0) / (x1 - x0) * (width - L - R)

    def py(y):
        return height - B - (y - y0) / (y1 - y0) * (height - T - B)

    d.rectangle([L, T, width - R, height - B], outline=(90, 90, 100))
    for i in range(6):
        gx = x0 + (x1 - x0) * i / 5
        gy = y0 + (y1 - y0) * i / 5
        d.line([px(gx), T, px(gx), height - B], fill=(45, 45, 52))
        d.line([L, py(gy), width - R, py(gy)], fill=(45, 45, 52))
        d.text((px(gx) - 18, height - B + 6), f"{gx:.3g}", fill=(170, 170, 180), font=font)
        d.text((8, py(gy) - 7), f"{gy:.3g}", fill=(170, 170, 180), font=font)
    d.text(((L + width - R) // 2 - 80, height - 26), xl, fill=(210, 210, 220), font=font)
    d.text((8, T - 24), yl, fill=(210, 210, 220), font=font)
    fr = sorted([p for p in points if p[0] in front], key=lambda p: p[1])
    if len(fr) > 1:
        d.line([(px(p[1]), py(p[2])) for p in fr], fill=(80, 200, 120), width=2)
    labels = _short_labels([p[0] for p in points])
    for t, x, y in points:
        on = t in front
        c = (90, 220, 130) if on else (150, 150, 170)
        r = 6 if on else 4
        d.ellipse([px(x) - r, py(y) - r, px(x) + r, py(y) + r], fill=c)
        d.text((px(x) + 8, py(y) - 8), labels[t][:40], fill=c, font=font)
    return img


def pareto_view(patterns, x_axis, y_axis, last_n=0):
    rows = read_probe_rows([p for p in patterns.replace(",", "\n").splitlines() if p.strip()])
    agg = aggregate(rows, last_n)
    xk, x_hi, xl = AXES[x_axis]
    yk, y_hi, yl = AXES[y_axis]
    pts = []
    for tag, a in agg.items():
        x, y = a.get(xk), a.get(yk)
        if x is None or y is None:
            if a["_reference"] and x is not None and yk in ("latent_rel_l2", "latent_high_rel", "latent_low_rel",
                                                          "img_mad_pct", "aud_spec_db"):
                y = 0.0
            else:
                continue
        pts.append((tag, x, y))
    front = pareto(pts, x_hi, y_hi)
    img = draw_plot(pts, front, xl + (" (higher better)" if x_hi else " (lower better)"),
                    yl + (" (higher better)" if y_hi else " (lower better)"),
                    f"Speed vs error: {len(pts)} setting(s), {len(front)} on the Pareto front (green)")
    cols = ["tag", "runs", "pareto", "speedup", "compute_fraction", "sample_s", "latent_rel_l2", "img_psnr", "img_ssim",
            "aud_snr_db"]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    order = sorted(agg, key=lambda t: -(agg[t].get("speedup") or 0))
    for t in order:
        a = agg[t]
        cells = [t, str(a["_runs"]), "yes" if t in front else ""]
        for c in cols[3:]:
            v = a.get(c)
            cells.append("" if v is None else f"{v:.4g}")
        lines.append("| " + " | ".join(cells) + " |")
    if not agg:
        lines.append("(no SpeedErrorProbe rows found: set the probe's log_tag and match it here)")
    t = torch.from_numpy(__import__("numpy").asarray(img, dtype="float32") / 255.0)[None]
    return t, "\n".join(lines)
