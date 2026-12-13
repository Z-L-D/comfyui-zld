# spectro_bridge.py
#
# Spectrogram Image Bridge: audio <-> linear-frequency spectrogram images, so an
# image EDITING model (Qwen-Image-Edit, FLUX.2 Klein, Kontext, ...) can separate,
# clean or edit music by editing pictures. Pattern from Banana Audio
# (github.com/Anionex/banana-audio, MIT, Dec 2026), which ran it with a closed
# image model (Nano Banana 3):
#
#   1. Render the mix as a grayscale spectrogram: linear frequency 0-5502 Hz
#      (512 bins of a 2048-point STFT at 22.05 kHz), Hann window, hop 204,
#      dB range -88..-21 mapped to black..white, low frequencies at the bottom,
#      resized to 3456 x 1152 (3:1).
#   2. Stage 1: the editor paints each source in a translucent colour (legend).
#      Stage 2: per stem, the editor extracts that source as grayscale on black,
#      given [original, colour map] as two reference images.
#   3. Rebuild each stem from the ORIGINAL mix STFT (its phase) times a
#      generalized Wiener mask  M_i = g_i^p / (sum_j g_j^p + eps), where
#      g_i = clip(image magnitude_i / mix magnitude, 0, 1.5), p = 2 by default.
#
# Differences from the reference scripts (all exposed or documented):
#   * The STFT runs at the clip's own sample rate with the window and hop scaled
#     from the 22.05 kHz values (2048 / 204), so bin k keeps the same frequency
#     and the output keeps the input's rate. At 22.05 kHz the analysis is the
#     reference one.
#   * Stereo: masks come from the mono analysis and are applied to every
#     channel's STFT, so the stems keep the mix's stereo image. Banana Audio is
#     mono only.
#   * Magnitude scale: the reference reconstruct script compares the image
#     magnitude (normalized by sum(window)/2) with the raw mix |STFT|, which
#     shrinks every gain by ~sum(window)/2. The Wiener modes cancel that, but
#     "direct" and "cap1" do not. Here both sides use the same normalization.
#   * Above f_max the reference drops the signal. high_band offers drop
#     (reference), residual (it goes to the residual output) or extend (each
#     stem keeps its mask value from the top image row).
#   * Framing: frames are centred (n_fft/2 reflect padding), so every sample is
#     covered by overlapping windows. The reference's uncentred frames leave the
#     first and last ~n_fft samples thinly covered, and a masked stem can blow up
#     there (out / tiny window sum). The picture is shifted by n_fft/2 (46 ms)
#     against the reference's; center=False in analyse() gives the reference grid.
#   * Saturation: a white pixel means "at least db_max", so it is read as
#     max(ceiling, mix). Otherwise every cell louder than -21 dB is cut to the
#     ceiling even when the editor left it untouched.
#   * Prompt templates are the repository's (prompts/*.md), filled in by
#     SpectrogramEditPrompt.
#
# Unspecified in the reference: behaviour above f_max beyond "discarded", and
# what to do when an editor changes the image size (here: bicubic resize back
# to the STFT grid, as the reference script does).

import math

import torch
import torch.nn.functional as F

REF_SR = 22050
REF_NFFT = 2048
REF_HOP = 204
DEF_FMAX = 5502.0
DEF_DB_MIN = -88.0
DEF_DB_MAX = -21.0
BLACK_FLOOR = 2.0 / 255.0
EPS = 1e-10

WIENER_MODES = ["wiener2", "norm", "wiener4", "direct", "cap1"]
HIGH_BAND_MODES = ["drop", "residual", "extend"]


# ---------------------------------------------------------------------------
# STFT helpers (non-centred frames, as the reference: frame f starts at f*hop)
# ---------------------------------------------------------------------------

def _scaled(sr, n_fft_ref=REF_NFFT, hop_ref=REF_HOP):
    n_fft = max(16, int(round(n_fft_ref * sr / REF_SR)))
    hop = max(1, int(round(hop_ref * sr / REF_SR)))
    return n_fft, hop


def _window(n_fft, device):
    # np.hanning (symmetric), as the reference scripts use
    return torch.hann_window(n_fft, periodic=False, dtype=torch.float64, device=device)


def stft(y, n_fft, hop, center=True):
    """y [C, T] float64 -> complex [C, n_fft//2+1, frames].

    center=True pads n_fft//2 on both sides (reflect), so frame f is centred on sample f*hop and every
    real sample is covered by overlapping windows (masked stems do not blow up at the clip edges).
    center=False is the reference framing (frame f starts at f*hop)."""
    C, T = y.shape
    if center:
        pad = n_fft // 2
        y = F.pad(y[None], (pad, pad), mode="reflect" if T > pad else "constant")[0]
        T = y.shape[1]
    if T < n_fft:
        y = F.pad(y, (0, n_fft - T))
        T = n_fft
    frames = 1 + (T - n_fft) // hop
    win = _window(n_fft, y.device)
    idx = torch.arange(n_fft, device=y.device)[None, :] + hop * torch.arange(frames, device=y.device)[:, None]
    seg = y[:, idx] * win                                  # [C, frames, n_fft]
    return torch.fft.rfft(seg, dim=-1).transpose(1, 2)     # [C, bins, frames]


def istft(Z, n_fft, hop, n_samples, center=True):
    """Weighted overlap-add inverse of stft() (reference istft_ola)."""
    C, _, frames = Z.shape
    win = _window(n_fft, Z.device)
    seg = torch.fft.irfft(Z.transpose(1, 2), n=n_fft, dim=-1) * win      # [C, frames, n_fft]
    pad = n_fft // 2 if center else 0
    length = max(n_samples + 2 * pad, (frames - 1) * hop + n_fft)
    out = torch.zeros(C, length, dtype=torch.float64, device=Z.device)
    wsum = torch.zeros(length, dtype=torch.float64, device=Z.device)
    idx = (torch.arange(n_fft, device=Z.device)[None, :] + hop * torch.arange(frames, device=Z.device)[:, None]).reshape(-1)
    out.index_add_(1, idx, seg.reshape(C, -1))
    wsum.index_add_(0, idx, (win ** 2).repeat(frames))
    out = out / wsum.clamp_min(1e-8)
    return out[:, pad:pad + n_samples]


# ---------------------------------------------------------------------------
# Audio -> spectrogram image
# ---------------------------------------------------------------------------

def _clip_audio(audio, start_seconds, seconds):
    wav = audio["waveform"][0].to(torch.float64)          # first batch item, [C, T]
    sr = int(audio["sample_rate"])
    a = max(0, int(round(start_seconds * sr)))
    b = wav.shape[-1] if seconds <= 0 else min(wav.shape[-1], a + int(round(seconds * sr)))
    if b <= a:
        raise ValueError("[SpectroBridge] the clip is empty: check start_seconds / seconds")
    return wav[:, a:b].contiguous(), sr


def analyse(audio, start_seconds=0.0, seconds=0.0, f_max=DEF_FMAX, n_fft_ref=REF_NFFT, hop_ref=REF_HOP,
            db_min=DEF_DB_MIN, db_max=DEF_DB_MAX, width=3456, height=1152, center=True):
    """Returns the ZLD_SPECTROGRAM dict (settings + the clip) and the mono dB-normalized grid [bins, frames] in 0..1."""
    if db_max <= db_min:
        raise ValueError("[SpectroBridge] db_max must be above db_min")
    wav, sr = _clip_audio(audio, start_seconds, seconds)
    n_fft, hop = _scaled(sr, n_fft_ref, hop_ref)
    mono = wav.mean(0, keepdim=True)
    Z = stft(mono, n_fft, hop, center)[0]
    win_sum = float(_window(n_fft, Z.device).sum())
    freqs = torch.arange(Z.shape[0], dtype=torch.float64) * sr / n_fft
    n_bins = int((freqs <= f_max + 1e-6).sum())
    n_bins = max(2, min(n_bins, Z.shape[0]))
    mag = Z[:n_bins].abs() / (win_sum * 0.5)               # full-scale sine ~ 1.0 (reference normalization)
    db = 20.0 * torch.log10(mag.clamp_min(1e-12))
    norm = ((db - db_min) / (db_max - db_min)).clamp(0, 1)
    spec = {
        "waveform": wav, "sample_rate": sr, "n_fft": n_fft, "hop": hop, "n_bins": n_bins,
        "frames": int(Z.shape[1]), "f_max": float(freqs[n_bins - 1]), "db_min": float(db_min),
        "db_max": float(db_max), "win_sum": win_sum, "width": int(width), "height": int(height),
        "start_seconds": float(start_seconds), "duration": wav.shape[-1] / sr, "center": bool(center),
    }
    return spec, norm


def grid_to_image(norm, width, height):
    """[bins, frames] 0..1 (low freq first) -> IMAGE [1, H, W, 3], high frequencies at the top."""
    g = torch.flip(norm, dims=[0]).float()
    H = height if height > 0 else g.shape[0]
    W = width if width > 0 else g.shape[1]
    if (H, W) != tuple(g.shape):
        g = F.interpolate(g[None, None], size=(H, W), mode="bicubic", align_corners=False)[0, 0]
    g = (torch.round(g.clamp(0, 1) * 255.0) / 255.0)      # 8-bit, like the reference PNG
    return g[None, :, :, None].repeat(1, 1, 1, 3)


def audio_to_spectrogram_image(audio, **kw):
    spec, norm = analyse(audio, **kw)
    return grid_to_image(norm, spec["width"], spec["height"]), spec


# ---------------------------------------------------------------------------
# Spectrogram image(s) -> audio
# ---------------------------------------------------------------------------

def _luma(img):
    """IMAGE [H, W, 3] -> [H, W] luminance (PIL 'L' weights)."""
    if img.shape[-1] == 1:
        return img[..., 0]
    return img[..., 0] * 0.299 + img[..., 1] * 0.587 + img[..., 2] * 0.114


def image_to_norm(img, spec):
    """One IMAGE [H, W, C] -> [bins, frames] normalized 0..1, low freq first."""
    g = _luma(img.to(torch.float64))
    g = F.interpolate(g[None, None], size=(spec["n_bins"], spec["frames"]), mode="bicubic", align_corners=False)[0, 0]
    return torch.flip(g.clamp(0, 1), dims=[0])


def norm_to_mag(norm, spec, black_floor=BLACK_FLOOR):
    """normalized grid -> magnitude on the RAW |STFT| scale of the mix."""
    db = spec["db_min"] + norm * (spec["db_max"] - spec["db_min"])
    mag = (10.0 ** (db / 20.0)) * (spec["win_sum"] * 0.5)
    return torch.where(norm < black_floor, torch.zeros_like(mag), mag)


SATURATED = 254.5 / 255.0


def _image_mag(img, spec, mix_mag, frames, black_floor):
    """Picture magnitude on the mix's raw |STFT| scale. A white (saturated) pixel means 'at least db_max', so it
    takes max(ceiling, mix): unedited loud cells then pass at gain 1 instead of being cut to the ceiling."""
    norm = image_to_norm(img, spec)[:, :frames]
    mag = norm_to_mag(norm, spec, black_floor)
    return torch.where(norm >= SATURATED, torch.maximum(mag, mix_mag), mag)


def _gain(img, spec, mix_mag, frames, gain_max, black_floor):
    return (_image_mag(img, spec, mix_mag, frames, black_floor) / (mix_mag + EPS)).clamp(0, gain_max)


def _masks(gains, mode):
    if mode == "direct":
        return [g.clamp(0, 1) for g in gains]
    if mode in ("norm", "wiener2", "wiener4"):
        p = {"norm": 1.0, "wiener2": 2.0, "wiener4": 4.0}[mode]
        gp = [g.clamp_min(0) ** p for g in gains]
        denom = torch.stack(gp).sum(0) + EPS
        active = torch.stack(gains).sum(0) > 1e-4
        return [torch.where(active, x / denom, torch.zeros_like(x)) for x in gp]
    if mode == "cap1":
        s = torch.stack(gains).sum(0)
        scale = torch.where(s > 1.0, 1.0 / (s + EPS), torch.ones_like(s))
        return [g * scale for g in gains]
    raise ValueError(f"[SpectroBridge] unknown mode {mode}")


def _full_mask(mask_low, n_freq, high_band):
    """Extend a [n_bins, frames] mask to all STFT bins."""
    nb = mask_low.shape[0]
    if nb >= n_freq:
        return mask_low[:n_freq]
    if high_band == "extend":
        top = mask_low[-1:].expand(n_freq - nb, -1)
    else:
        top = torch.zeros(n_freq - nb, mask_low.shape[1], dtype=mask_low.dtype, device=mask_low.device)
    return torch.cat([mask_low, top], 0)


def stems_to_audio(images, spec, mode="wiener2", high_band="drop", gain_max=1.5, black_floor=BLACK_FLOOR):
    """images: IMAGE batch [N, H, W, C], one stem per item. Returns (stems [N, C, T], residual [C, T], masks)."""
    wav, n_fft, hop = spec["waveform"], spec["n_fft"], spec["hop"]
    c = spec.get("center", True)
    Z = stft(wav, n_fft, hop, c)                            # [C, freq, frames]
    Zm = stft(wav.mean(0, keepdim=True), n_fft, hop, c)[0]
    nb, frames = spec["n_bins"], Z.shape[2]
    mix_mag = Zm[:nb, :frames].abs()
    gains = []
    for i in range(images.shape[0]):
        gains.append(_gain(images[i], spec, mix_mag, frames, gain_max, black_floor))
    masks = _masks(gains, mode)
    T = wav.shape[-1]
    stems = []
    for m in masks:
        full = _full_mask(m, Z.shape[1], high_band)
        stems.append(istft(Z * full[None], n_fft, hop, T, c))
    stems = torch.stack(stems)                              # [N, C, T]
    full_mix = istft(Z, n_fft, hop, T, c)
    if high_band == "drop":
        # residual = in-band part not given to any stem
        keep = torch.zeros(Z.shape[1], 1, dtype=torch.float64)
        keep[:nb] = 1.0
        residual = istft(Z * keep[None], n_fft, hop, T, c) - stems.sum(0)
    else:
        residual = full_mix - stems.sum(0)
    return stems, residual, masks


def image_to_audio(image, spec, magnitude="mask", phase="mix", high_band="extend", gain_max=1.0,
                   gl_iters=32, black_floor=BLACK_FLOOR):
    """One edited spectrogram image -> audio.

    magnitude: "mask" scales the mix STFT by clip(image/mix) (removal edits stay clean);
               "image" uses the picture's magnitude as is (needed for ADDED sounds).
    phase:     "mix" reuses the clip's phase; "griffin-lim" estimates one (for added sounds).
    """
    wav, n_fft, hop = spec["waveform"], spec["n_fft"], spec["hop"]
    c = spec.get("center", True)
    Z = stft(wav, n_fft, hop, c)
    Zm = stft(wav.mean(0, keepdim=True), n_fft, hop, c)[0]
    nb, frames, T = spec["n_bins"], Z.shape[2], wav.shape[-1]
    mix_mag = Zm[:nb, :frames].abs()
    if magnitude == "mask":
        g = _gain(image, spec, mix_mag, frames, gain_max, black_floor)
        full = _full_mask(g, Z.shape[1], high_band)
        if phase == "mix":
            return istft(Z * full[None], n_fft, hop, T, c)
        target = (Z.abs() * full[None])
    else:
        mag = _image_mag(image, spec, mix_mag, frames, black_floor)
        # picture magnitude; above f_max: mix (extend/residual) or nothing (drop)
        hi = Z.abs()[:, nb:] if high_band != "drop" else torch.zeros_like(Z.abs()[:, nb:])
        target = torch.cat([mag[None].expand(Z.shape[0], -1, -1), hi], 1)
        if phase == "mix":
            return istft(target * torch.exp(1j * torch.angle(Z)), n_fft, hop, T, c)
    return griffin_lim(target, n_fft, hop, T, gl_iters, center=c)


def griffin_lim(mag, n_fft, hop, T, iters=32, momentum=0.99, seed=0, center=True):
    gen = torch.Generator().manual_seed(seed)
    ang = torch.exp(2j * math.pi * torch.rand(mag.shape, generator=gen, dtype=torch.float64))
    prev = torch.zeros_like(ang)
    for _ in range(iters):
        y = istft(mag * ang, n_fft, hop, T, center)
        reb = stft(y, n_fft, hop, center)[:, :, :mag.shape[2]]
        new = reb - momentum / (1 + momentum) * prev
        prev = reb
        ang = new / new.abs().clamp_min(1e-16)
    return istft(mag * ang, n_fft, hop, T, center)


def to_audio_dict(y, sr):
    """[C, T] or [N, C, T] float64 -> ComfyUI AUDIO."""
    if y.dim() == 2:
        y = y[None]
    return {"waveform": y.clamp(-1, 1).float().cpu(), "sample_rate": int(sr)}


# ---------------------------------------------------------------------------
# Prompt templates (Banana Audio prompts/*.md, MIT)
# ---------------------------------------------------------------------------

PROMPT_TASKS = ["stage1_color", "stage2_isolate", "bleed_removal", "pitch_readout", "chord_readout",
                "blind_discovery", "custom_edit"]


def _axes(spec):
    return (f"time left to right (0 to {spec['duration']:.2f} s), linear frequency from 0 Hz at the bottom "
            f"to {spec['f_max']:.0f} Hz at the top; black is silence, white is energy")


def parse_stems(text):
    """'Vocals: gold' lines -> [(name, colour)]."""
    out = []
    for line in str(text).replace(",", "\n").splitlines():
        line = line.strip()
        if not line:
            continue
        if ":" in line:
            n, c = line.split(":", 1)
            out.append((n.strip(), c.strip() or "white"))
        else:
            out.append((line, "white"))
    return out


def build_prompt(spec, task, stems_text, target_stem="", bleed_stem="", instruction=""):
    d = f"{spec['duration']:.2f}"
    fm = f"{spec['f_max']:.0f}"
    stems = parse_stems(stems_text)
    if task == "stage1_color":
        lines = "\n".join(f"- {n}: {c}" for n, c in stems)
        return (f"This is a {d}-second grayscale music spectrogram ({_axes(spec)}).\n"
                f"Annotate every visible sound source using translucent colors:\n{lines}\n\n"
                "Trace every visible sound-bearing pattern including fundamentals, weak harmonics, attacks, and decay "
                "tails. Blend translucent colors naturally where sources overlap. Preserve exact pixel positions and "
                "relative brightness, keep silent background pure black, and add a small clean color legend in the "
                "upper-right corner.")
    if task == "blind_discovery":
        return (f"This is a {d}-second grayscale music spectrogram ({_axes(spec)}).\n"
                "Identify all distinct instruments/vocals present in this spectrogram, assign each a distinct "
                "translucent color, and add an upper-right legend naming each source. Trace every visible "
                "sound-bearing pattern including fundamentals, weak harmonics, attacks, and decay tails. Preserve "
                "exact pixel positions and relative brightness, and keep silent background pure black.")
    if task == "stage2_isolate":
        tgt = target_stem or (stems[0][0] if stems else "target")
        colour = dict(stems).get(tgt, "highlighted")
        others = ", ".join(f"{n} ({c})" for n, c in stems if n != tgt) or "other sources"
        return (f"Image 1 is the original clean {d}-second grayscale music spectrogram (0 Hz at bottom to {fm} Hz "
                f"at top, linear).\nImage 2 is a color-annotated reference of the exact same spectrogram with an "
                f"upper-right legend.\nUsing Image 2's {colour} \"{tgt}\" annotation as a location guide—not a rigid "
                f"mask—extract the complete {tgt} spectrogram directly from Image 1's original pixels on a black "
                f"background.\nAutonomously recover all derived {tgt} spectral features even where Image 2 left them "
                "uncolored or faint: weak upper harmonics, transients/attacks, resonance, breath/texture, and natural "
                f"decay tails.\nThis recording also contains {others}; strictly exclude and erase all patterns "
                f"belonging to those other sources, preserving only {tgt} where patterns cross.\nOutput only the "
                f"extracted grayscale {tgt} spectrogram with exact original coordinates and brightness. No legend, no text.")
    if task == "bleed_removal":
        tgt = target_stem or "target"
        bl = bleed_stem or "other"
        return (f"Image 1 is an isolated {tgt} spectrogram with residual {bl} bleed. Image 2 is the extracted {bl} "
                f"spectrogram from the exact same clip.\nErase every harmonic contour and energy band in Image 1 that "
                f"corresponds to {bl} in Image 2, while preserving all {tgt} notes, attacks, and decay tails intact. "
                "Output pure grayscale on a black background with exact coordinate alignment.")
    if task == "pitch_readout":
        tgt = target_stem or "Vocals"
        return (f"This is a {d}-second isolated grayscale {tgt} spectrogram ({spec['width']} x {spec['height']} "
                f"pixels).\nTime runs linearly left to right (0 to {d} s); frequency runs linearly from 0 Hz at the "
                f"bottom (y={spec['height'] - 1}) to {fm} Hz at the top (y=0).\nIdentify the sung melody pitches "
                "(scientific pitch notation with octave, e.g. A3, C4, D4, E4) and fundamental frequencies (Hz) from "
                "the lowest fundamental contour (f0) and harmonic spacing.\nAnnotate each distinct sung note directly "
                "on the spectrogram right next to its fundamental feature using crisp, legible bright gold labels with "
                "small pointer ticks, without obscuring the spectrogram.")
    if task == "chord_readout":
        tgt = target_stem or "Piano"
        return (f"This is a {d}-second isolated grayscale {tgt} spectrogram ({spec['width']} x {spec['height']} "
                f"pixels).\nTime runs linearly left to right (0 to {d} s); frequency runs linearly from 0 Hz at the "
                f"bottom (y={spec['height'] - 1}) to {fm} Hz at the top (y=0).\nIdentify the chord changes and "
                "bass/root notes directly from the horizontal harmonic stacks.\nAnnotate each chord change directly on "
                "the spectrogram right above or next to the chord onset using crisp, legible bright cyan/amber labels "
                "(e.g., Am7, Fmaj7, C, G) with vertical onset lines, without obscuring the underlying spectrogram.")
    # custom_edit
    return (f"This is a {d}-second grayscale spectrogram ({_axes(spec)}). {instruction}".strip() +
            " Keep every other pattern at its exact pixel position and brightness, keep silence pure black, and add "
            "no text or legend.")
