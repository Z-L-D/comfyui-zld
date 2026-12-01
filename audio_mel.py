# audio_mel.py
#
# Mel-spectrogram images for running an image diffusion model on music, with
# the Stylus / riffusion settings (arXiv 2411.15913):
#   44.1 kHz mono, n_fft 17640 (0.4 s), window 4410 (0.1 s), hop 441 (10 ms),
#   512 HTK mel bins over 0-10 kHz on |STFT| (power 1),
#   image = 255 - 255 * (mel / max)^0.25, low frequencies at the bottom,
#   centre-cropped to a square and resized to the output size.
# Back to audio: invert the image mapping, mel -> linear by a non-negative
# pseudo-inverse of the filterbank, and an inverse STFT with the phase of a
# reference recording (the content clip), which is the paper's default.

import math

import torch
import torch.nn.functional as F

SR = 44100
N_FFT = 17640
WIN = 4410
HOP = 441
N_MELS = 512
F_MAX = 10000.0
POWER = 0.25
MEL_MAX = 30e6


def _hz_to_mel(f):
    return 2595.0 * math.log10(1.0 + f / 700.0)


def mel_filterbank(n_freqs, n_mels=N_MELS, sr=SR, f_min=0.0, f_max=F_MAX, device="cpu"):
    """HTK mel filterbank, no norm -> [n_freqs, n_mels] (torchaudio.functional.melscale_fbanks layout)."""
    all_freqs = torch.linspace(0, sr // 2, n_freqs, device=device, dtype=torch.float64)
    m_min, m_max = _hz_to_mel(f_min), _hz_to_mel(f_max)
    m_pts = torch.linspace(m_min, m_max, n_mels + 2, device=device, dtype=torch.float64)
    f_pts = 700.0 * (10 ** (m_pts / 2595.0) - 1.0)
    f_diff = f_pts[1:] - f_pts[:-1]
    slopes = f_pts[None, :] - all_freqs[:, None]
    down = -slopes[:, :-2] / f_diff[:-1]
    up = slopes[:, 2:] / f_diff[1:]
    return torch.clamp(torch.min(down, up), min=0).float()


def _mono_resampled(audio):
    wav = audio["waveform"]
    sr = int(audio["sample_rate"])
    wav = wav[0].float().mean(0)                   # first item, mono
    if sr != SR:
        try:
            import torchaudio.functional as AF
            wav = AF.resample(wav, sr, SR)
        except Exception:
            n = int(round(wav.shape[-1] * SR / sr))
            wav = F.interpolate(wav[None, None], size=n, mode="linear", align_corners=False)[0, 0]
    return wav


def _stft(wav):
    win = torch.hann_window(WIN, device=wav.device)
    return torch.stft(wav, N_FFT, hop_length=HOP, win_length=WIN, window=win, center=True, pad_mode="reflect",
                      onesided=True, return_complex=True)


def audio_to_mel_image(audio, size=512, start_seconds=0.0, seconds=5.0):
    wav = _mono_resampled(audio)
    a = int(start_seconds * SR)
    wav = wav[a:a + int(seconds * SR)] if seconds > 0 else wav[a:]
    if wav.numel() < N_FFT:
        wav = F.pad(wav, (0, N_FFT - wav.numel()))
    spec = _stft(wav).abs()                              # [n_freqs, frames]
    fb = mel_filterbank(spec.shape[0], device=spec.device)
    mel = fb.t() @ spec                                  # [n_mels, frames]
    data = (mel / mel.max().clamp_min(1e-12)).clamp(0, 1) ** POWER
    img = 1.0 - data                                     # loud = dark
    img = torch.flip(img, dims=[0])                      # low frequencies at the bottom
    H, W = img.shape
    sq = min(H, W)
    top, left = (H - sq) // 2, (W - sq) // 2
    crop = img[top:top + sq, left:left + sq]
    out = F.interpolate(crop[None, None], size=(size, size), mode="bicubic", align_corners=False)[0, 0].clamp(0, 1)
    info = {"frames": W, "mels": H, "crop": (top, left, sq)}
    return out[None, :, :, None].repeat(1, 1, 1, 3), info, wav


def mel_image_to_audio(image, phase_audio, start_seconds=0.0, seconds=5.0, phase="reference"):
    """image [1, S, S, 3] from audio_to_mel_image of phase_audio's clip -> AUDIO dict."""
    _, info, ref = audio_to_mel_image(phase_audio, image.shape[1], start_seconds, seconds)
    H, W = info["mels"], info["frames"]
    top, left, sq = info["crop"]
    g = image[0, :, :, 0].float()
    g = F.interpolate(g[None, None], size=(sq, sq), mode="bicubic", align_corners=False)[0, 0].clamp(0, 1)
    full = torch.ones(H, W)                              # silence outside the crop
    full[top:top + sq, left:left + sq] = g
    full = torch.flip(full, dims=[0])
    mel = ((1.0 - full).clamp(0, 1) ** (1.0 / POWER)) * MEL_MAX
    spec_ref = _stft(ref)
    fb = mel_filterbank(spec_ref.shape[0])
    pinv = torch.linalg.pinv(fb.t())                     # [n_freqs, n_mels]
    lin = (pinv @ mel).clamp_min(0)
    frames = min(lin.shape[1], spec_ref.shape[1])
    lin = lin[:, :frames]
    if phase == "reference":
        ph = torch.angle(spec_ref[:, :frames])
        S = lin * torch.exp(1j * ph)
        win = torch.hann_window(WIN)
        wav = torch.istft(S, N_FFT, hop_length=HOP, win_length=WIN, window=win, center=True)
    else:
        wav = griffin_lim(lin)
    wav = wav / wav.abs().max().clamp_min(1e-8)
    return {"waveform": wav[None, None].float(), "sample_rate": SR}


def griffin_lim(mag, iters=32, momentum=0.99):
    win = torch.hann_window(WIN)
    ang = torch.exp(2j * math.pi * torch.rand(mag.shape))
    prev = torch.zeros_like(ang)
    wav = None
    for _ in range(iters):
        wav = torch.istft(mag * ang, N_FFT, hop_length=HOP, win_length=WIN, window=win, center=True)
        reb = torch.stft(wav, N_FFT, hop_length=HOP, win_length=WIN, window=win, center=True, return_complex=True)
        reb = reb[:, :mag.shape[1]]
        if reb.shape[1] < mag.shape[1]:
            reb = F.pad(reb, (0, mag.shape[1] - reb.shape[1]))
        ang_new = reb - momentum / (1 + momentum) * prev
        prev = reb
        ang = ang_new / ang_new.abs().clamp_min(1e-16)
    return torch.istft(mag * ang, N_FFT, hop_length=HOP, win_length=WIN, window=win, center=True)
