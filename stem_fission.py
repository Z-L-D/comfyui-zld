# stem_fission.py
#
# Stem Fission: music into vocals, drums, bass and other, or a voice without its room. Meta, github.com/facebookresearch/
# stem-fission, weights facebook/stem-fission on Hugging Face. The networks below are the authors' code, unchanged apart from
# being in one file; loading, memory handling and the AUDIO wrapper are this pack's.
#
# MIT License. Copyright (c) Meta Platforms, Inc. and affiliates.
# The audio encoder's weights are derived from PupuM2D (github.com/sizigi/PupuM2D), MIT License, Copyright (c) 2026 PupuM2D
# contributors.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation
# files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy,
# modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the
# Software is furnished to do so, subject to the following conditions: The above copyright notice and this permission notice
# shall be included in all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
# WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
# COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE,
# ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

import math
import os
from dataclasses import dataclass

import torch
import torch.nn.functional as F
import torchaudio
from torch import Tensor, nn
from torchaudio.functional import melscale_fbanks, resample

LOG = "[ZLD][StemFission]"

def rotary_embedding(angles: Tensor) -> Tensor:
    """Returns the complex numbers that rotate by ``angles`` [length, head_dim / 2]."""
    return torch.polar(torch.ones_like(angles), angles)


def apply_rotary(x: Tensor, rotary: Tensor) -> Tensor:
    """Rotates each pair of adjacent channels of ``x`` [..., length, head_dim]."""
    pairs = torch.view_as_complex(x.float().unflatten(-1, (-1, 2)))
    return torch.view_as_real(pairs * rotary).flatten(-2).type_as(x)


SAMPLE_RATE = 44100
CHANNELS = 2
N_FFT = 2048
HOP_LENGTH = 441
N_FREQS = N_FFT // 2 + 1
HEAD_DIM = 64


@dataclass(frozen=True)
class SeparatorConfig:
    """Configuration of a :class:`Separator`.

    Attributes:
        stems: Number of stems the separator returns.
        dim: Width of the band tokens.
        heads: Attention heads of the transformer blocks.
        bands: Band tokens per spectrogram frame.
        spectral_dim: Width of the attention between frequency bins and bands.
        spectral_heads: Heads of the attention between frequency bins and bands.
        feature_layers: Encoder layers that condition the separator.
        feature_dim: Width of the encoder features.
        refinement_passes: Number of refinement passes with their own embedding, or 0
            for a separator that estimates the stems in a single pass.
        strides: Time stride of each axial layer.
        conv_kernel: Kernel size of the convolution in the time blocks, or 0 for none.
        value_gain: Whether attention heads add a multiple of their own values.
        band_bias: Whether attention across bands has a learned bias per pair of bands.
    """

    stems: int
    dim: int
    heads: int
    bands: int
    spectral_dim: int
    spectral_heads: int
    feature_layers: int
    feature_dim: int = 1024
    refinement_passes: int = 0
    strides: tuple[int, ...] = (1,) * 8
    conv_kernel: int = 0
    value_gain: bool = False
    band_bias: bool = False


def rms_norm(dim: int, eps: float = 1e-24) -> nn.RMSNorm:
    return nn.RMSNorm(dim, eps=eps)


class Attention(nn.Module):
    """Rotary self-attention with a sigmoid gate on the output of each head."""

    def __init__(self, dim: int, heads: int, value_gain: bool, bias_length: int = 0) -> None:
        super().__init__()
        self.heads = heads
        self.norm = rms_norm(dim)
        self.qkv = nn.Linear(dim, 3 * heads * HEAD_DIM, bias=False)
        self.gate = nn.Linear(dim, heads)
        self.out = nn.Linear(heads * HEAD_DIM, dim, bias=False)
        self.value_gain = nn.Parameter(torch.zeros(heads, 1, 1)) if value_gain else None
        self.bias = nn.Parameter(torch.zeros(heads, bias_length, bias_length)) if bias_length else None

    def forward(self, x: Tensor, rotary: Tensor) -> Tensor:
        x = self.norm(x)
        q, k, v = self.qkv(x).unflatten(-1, (3, self.heads, HEAD_DIM)).permute(2, 0, 3, 1, 4)
        attended = F.scaled_dot_product_attention(
            apply_rotary(q, rotary), apply_rotary(k, rotary), v, attn_mask=self.bias
        )
        if self.value_gain is not None:
            attended = attended + self.value_gain * v
        gated = attended.transpose(1, 2) * self.gate(x).sigmoid().unsqueeze(-1)
        return self.out(gated.flatten(-2))


class GatedConv(nn.Module):
    """Depthwise convolution along the sequence between two pointwise projections."""

    def __init__(self, dim: int, kernel_size: int) -> None:
        super().__init__()
        self.norm_in = rms_norm(dim)
        self.proj_in = nn.Linear(dim, 2 * dim)
        self.conv = nn.Conv1d(dim, dim, kernel_size, padding=kernel_size // 2, groups=dim)
        self.norm_out = rms_norm(dim)
        self.proj_out = nn.Linear(dim, dim)

    def forward(self, x: Tensor) -> Tensor:
        x = F.glu(self.proj_in(self.norm_in(x)), dim=-1)
        x = self.conv(x.transpose(1, 2)).transpose(1, 2)
        return self.proj_out(F.silu(self.norm_out(x)))


class TransformerBlock(nn.Module):
    """Residual attention, optional convolution and feed-forward layers over a sequence."""

    def __init__(self, config: SeparatorConfig, conv_kernel: int = 0, bias_length: int = 0) -> None:
        super().__init__()
        dim = config.dim
        self.attention = Attention(dim, config.heads, config.value_gain, bias_length)
        self.conv = GatedConv(dim, conv_kernel) if conv_kernel else None
        self.feed_forward = nn.Sequential(rms_norm(dim), nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))
        self.norm = rms_norm(dim)

    def forward(self, x: Tensor, rotary: Tensor) -> Tensor:
        x = x + self.attention(x, rotary)
        if self.conv is not None:
            x = x + self.conv(x)
        x = x + self.feed_forward(x)
        return self.norm(x)


class AxialLayer(nn.Module):
    """A transformer block along time followed by one along the bands."""

    def __init__(self, config: SeparatorConfig) -> None:
        super().__init__()
        self.time = TransformerBlock(config, conv_kernel=config.conv_kernel)
        self.band = TransformerBlock(config, bias_length=config.bands if config.band_bias else 0)

    def forward(self, x: Tensor, time_rotary: Tensor, band_rotary: Tensor) -> Tensor:
        """Updates the tokens ``x`` [batch, frames, bands, dim]."""
        batch, frames, bands, _ = x.shape
        x = self.time(x.transpose(1, 2).flatten(0, 1), time_rotary)
        x = x.unflatten(0, (batch, bands)).transpose(1, 2)
        x = self.band(x.flatten(0, 1), band_rotary)
        return x.unflatten(0, (batch, frames))


class Downsample(nn.Module):
    """Halves the frame rate of band tokens."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.conv = nn.Conv1d(dim, dim, kernel_size=5, stride=2, padding=2, groups=dim)
        self.proj = nn.Linear(dim, dim)
        self.norm = rms_norm(dim)

    def forward(self, x: Tensor) -> Tensor:
        batch, _, bands, _ = x.shape
        x = self.conv(x.permute(0, 2, 3, 1).flatten(0, 1)).transpose(1, 2)
        x = F.silu(self.norm(self.proj(x)))
        return x.unflatten(0, (batch, bands)).transpose(1, 2)


class Upsample(nn.Module):
    """Doubles the frame rate of band tokens and adds a projection of ``skip``."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: Tensor, skip: Tensor) -> Tensor:
        following = torch.cat((x[:, 1:], x[:, -1:]), dim=1)
        x = torch.stack((x, (x + following) / 2), dim=2).flatten(1, 2)
        return x[:, : skip.shape[1]] + self.proj(skip)


class SpectralAttention(nn.Module):
    """Learned queries attending over the frequency axis, followed by a gated feed-forward layer."""

    def __init__(self, dim: int, heads: int, queries: int, keys: int) -> None:
        super().__init__()
        self.heads = heads
        self.queries = nn.Parameter(torch.zeros(heads, queries, dim // heads))
        self.bias = nn.Parameter(torch.zeros(heads, queries, keys))
        self.norm = rms_norm(dim, eps=1e-6)
        self.key_value = nn.Linear(dim, 2 * dim, bias=False)
        self.out = nn.Linear(dim, dim, bias=False)
        self.feed_forward_norm = rms_norm(dim, eps=1e-6)
        self.feed_forward_in = nn.Linear(dim, 4 * dim)
        self.feed_forward_out = nn.Linear(2 * dim, dim)

    def forward(self, x: Tensor) -> Tensor:
        """Maps ``x`` [batch, frames, keys, dim] to [batch, frames, queries, dim]."""
        batch, frames, _, _ = x.shape
        key_value = self.key_value(self.norm(x)).flatten(0, 1).unflatten(-1, (self.heads, 2, -1))
        k, v = key_value.permute(3, 0, 2, 1, 4)
        q = self.queries.expand(batch * frames, -1, -1, -1)
        x = F.scaled_dot_product_attention(q, k, v, attn_mask=self.bias)
        x = self.out(x.transpose(1, 2).flatten(-2)).unflatten(0, (batch, frames))

        value, gate = self.feed_forward_in(self.feed_forward_norm(x)).chunk(2, dim=-1)
        return x + self.feed_forward_out(value * F.silu(gate))


class SpectralEncoder(nn.Module):
    """Compresses the frequency bins of each spectrogram frame into band tokens."""

    def __init__(self, config: SeparatorConfig, channels: int) -> None:
        super().__init__()
        dim = config.spectral_dim
        self.conv_in = nn.Conv2d(channels, dim, kernel_size=3, padding=1)
        self.norm_in = rms_norm(dim, eps=1e-6)
        self.attention = SpectralAttention(dim, config.spectral_heads, queries=config.bands, keys=N_FREQS)
        self.conv_out = nn.Conv2d(dim, config.dim, kernel_size=3, padding=1)
        self.norm_out = rms_norm(config.dim, eps=1e-6)

    def forward(self, spectrum: Tensor) -> Tensor:
        """Maps ``spectrum`` [batch, channels, frames, freqs] to [batch, frames, bands, dim]."""
        x = self.norm_in(self.conv_in(spectrum).permute(0, 2, 3, 1))
        x = self.attention(x).permute(0, 3, 1, 2)
        return self.norm_out(self.conv_out(x).permute(0, 2, 3, 1))


class SpectralDecoder(nn.Module):
    """Expands band tokens into the frequency bins of each spectrogram frame."""

    def __init__(self, config: SeparatorConfig, channels: int) -> None:
        super().__init__()
        dim = config.spectral_dim
        self.conv_in = nn.Conv2d(config.dim, dim, kernel_size=3, padding=1)
        self.attention = SpectralAttention(dim, config.spectral_heads, queries=N_FREQS, keys=config.bands)
        self.conv_out = nn.Conv2d(dim, channels, kernel_size=3, padding=1)

    def forward(self, x: Tensor) -> Tensor:
        """Maps ``x`` [batch, frames, bands, dim] to [batch, channels, frames, freqs]."""
        x = self.conv_in(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        return self.conv_out(self.attention(x).permute(0, 3, 1, 2))


class Adapter(nn.Module):
    """Projects encoder features to a residual that is added to every band of a frame."""

    def __init__(self, config: SeparatorConfig) -> None:
        super().__init__()
        self.layer_weight = nn.Parameter(torch.zeros(config.feature_layers, config.feature_dim))
        self.layer_bias = nn.Parameter(torch.zeros(config.feature_dim))
        self.proj_in = nn.Linear(config.feature_dim, config.dim)
        self.proj_out = nn.Linear(config.dim, config.dim)
        self.conv = nn.Conv1d(config.dim, config.dim, kernel_size=3, padding=1, groups=config.dim)

    def forward(self, features: Tensor) -> Tensor:
        """Maps ``features`` [batch, frames, layers, feature_dim] to [batch, frames, 1, dim]."""
        x = (features * self.layer_weight).sum(2) + self.layer_bias
        x = self.proj_out(F.gelu(self.proj_in(x)))
        return self.conv(x.transpose(1, 2)).transpose(1, 2).unsqueeze(2)


class Separator(nn.Module):
    """Separates chunks of a stereo mixture, given the encoder's features.

    A separator with refinement passes works on estimates of the stems and of the rest
    of the mixture. It starts from equal shares of the mixture, and every pass maps the
    current estimates to better ones that again add up to the mixture.
    """

    def __init__(self, config: SeparatorConfig) -> None:
        super().__init__()
        self.config = config
        iterative = config.refinement_passes > 0
        self.outputs = config.stems + 1 if iterative else config.stems
        self.inputs = self.outputs if iterative else 1
        channels = 2 * CHANNELS * self.inputs  # real and imaginary parts
        self.encoder = SpectralEncoder(config, channels)
        self.decoder = SpectralDecoder(config, channels * self.outputs)
        self.pass_embedding = nn.Parameter(torch.zeros(config.refinement_passes, config.dim)) if iterative else None
        self.adapters = nn.ModuleList(Adapter(config) for _ in range(len(config.strides) + 1))
        self.layers = nn.ModuleList(AxialLayer(config) for _ in config.strides)
        levels = int(math.log2(max(config.strides)))
        self.downsample = nn.ModuleList(Downsample(config.dim) for _ in range(levels))
        self.upsample = nn.ModuleList(Upsample(config.dim) for _ in range(levels))

    def forward(self, mixture: Tensor, features: Tensor, passes: int = 1) -> Tensor:
        """Separates ``mixture`` [batch, channels, samples] into [batch, stems, channels, samples].

        ``features`` [batch, frames, layers, feature_dim] may end before the mixture does.
        ``passes`` sets the refinement passes of an iterative separator.
        """
        strides = (1, *self.config.strides)
        residuals = [adapter(features[:, ::stride]) for adapter, stride in zip(self.adapters, strides)]
        mixture = mixture.unsqueeze(1)
        if self.pass_embedding is None:
            return self._estimate(mixture, residuals)

        estimates = (mixture / self.outputs).expand(-1, self.outputs, -1, -1)
        for step in range(passes):
            embedding = self.pass_embedding[min(step, len(self.pass_embedding) - 1)]
            estimates = self._estimate(estimates, residuals, embedding)
            estimates = estimates + (mixture - estimates.sum(1, keepdim=True)) / self.outputs
        return estimates[:, : self.config.stems]

    def _estimate(self, sources: Tensor, residuals: list[Tensor], embedding: Tensor | None = None) -> Tensor:
        """Masks ``sources`` [batch, inputs, channels, samples] into [batch, outputs, channels, samples]."""
        batch, inputs, channels, samples = sources.shape
        window = torch.hann_window(N_FFT, device=sources.device)
        spectrum = torch.stft(sources.flatten(0, 2), N_FFT, HOP_LENGTH, window=window, return_complex=True)
        spectrum = spectrum.transpose(1, 2).unflatten(0, (batch, inputs, channels))

        x = torch.view_as_real(spectrum).movedim(-1, 3).flatten(1, 3)
        masks = self._transform(x.to(residuals[0].dtype), residuals, embedding).float()
        real, imaginary = masks.unflatten(1, (2, self.outputs, inputs, channels)).unbind(1)
        spectrum = (torch.complex(real, imaginary) * spectrum.unsqueeze(1)).sum(2)

        spectrum = spectrum.flatten(0, 2).transpose(1, 2)
        estimates = torch.istft(spectrum, N_FFT, HOP_LENGTH, window=window, length=samples)
        return estimates.unflatten(0, (batch, self.outputs, channels))

    def _transform(self, spectrum: Tensor, residuals: list[Tensor], embedding: Tensor | None) -> Tensor:
        """Predicts masks from ``spectrum`` [batch, channels, frames, freqs]."""
        x = self.encoder(spectrum)
        if embedding is not None:
            x = x + embedding
        x = _add_residual(x, residuals[0])
        band_rotary = _rotary(self.config.bands, x.device)
        skips: list[Tensor] = []
        stride = 1
        for layer, next_stride, residual in zip(self.layers, self.config.strides, residuals[1:]):
            if next_stride > stride:
                skips.append(x)
                x = self.downsample[len(skips) - 1](x)
            elif next_stride < stride:
                skip = skips.pop()
                x = self.upsample[len(skips)](x, skip)
            stride = next_stride
            x = layer(x, _rotary(x.shape[1], x.device), band_rotary)
            x = _add_residual(x, residual)
        return self.decoder(x)


def _add_residual(x: Tensor, residual: Tensor) -> Tensor:
    """Adds ``residual`` to the first frames of ``x``; the remaining ones have no encoder features."""
    return x + F.pad(residual, (0, 0, 0, 0, 0, x.shape[1] - residual.shape[1]))


def _rotary(length: int, device: torch.device) -> Tensor:
    frequencies = 10000 ** (-torch.arange(0, HEAD_DIM, 2, device=device) / HEAD_DIM)
    return rotary_embedding(torch.outer(torch.arange(length, device=device), frequencies))


ENC_SAMPLE_RATE = 24000
ENC_N_FFT = 1024
ENC_HOP_LENGTH = 240
N_MELS = 128
MEL_MEAN = -4.089994845986366
MEL_STD = 2.0242277159094813

# Each token covers a patch of 4 spectrogram frames by 16 mel bins.
PATCH_SIZE = (4, 16)
PATCHES_PER_STEP = N_MELS // PATCH_SIZE[1]
STEP_LENGTH = PATCH_SIZE[0] * ENC_HOP_LENGTH

POOLED_DIM = 128
FEATURE_DIM = PATCHES_PER_STEP * POOLED_DIM


@dataclass(frozen=True)
class EncoderConfig:
    dim: int
    depth: int
    heads: int = 16
    loudest_channel: bool = False  # encode the louder channel instead of the mean of both


def log_mel_spectrogram(audio: Tensor) -> Tensor:
    """Maps mono ``audio`` [batch, samples] at ``ENC_SAMPLE_RATE`` to [batch, samples // ENC_HOP_LENGTH, N_MELS]."""
    padding = (ENC_N_FFT - ENC_HOP_LENGTH) // 2
    audio = F.pad(audio, (padding, padding), mode="reflect")
    window = torch.hann_window(ENC_N_FFT, device=audio.device)
    spectrum = torch.stft(audio, ENC_N_FFT, ENC_HOP_LENGTH, window=window, center=False, return_complex=True)
    magnitude = torch.view_as_real(spectrum).square().sum(-1).add(1e-9).sqrt()
    with audio.device:
        filters = melscale_fbanks(ENC_N_FFT // 2 + 1, 0.0, ENC_SAMPLE_RATE / 2, N_MELS, ENC_SAMPLE_RATE, "slaney", "slaney")
    mel = magnitude.transpose(1, 2) @ filters
    return (mel.clamp(min=1e-5).log() - MEL_MEAN) / MEL_STD


class EncoderBlock(nn.Module):
    """Pre-norm self-attention followed by a gated feed-forward layer."""

    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.attention_norm = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.attention_out = nn.Linear(dim, dim)
        self.feed_forward_norm = nn.LayerNorm(dim)
        self.feed_forward_in = nn.Linear(dim, 8 * dim)
        self.feed_forward_out = nn.Linear(4 * dim, dim)

    def forward(self, x: Tensor, rotary: Tensor) -> Tensor:
        qkv = self.qkv(self.attention_norm(x)).unflatten(-1, (3, self.heads, -1))
        q, k, v = qkv.permute(2, 0, 3, 1, 4)
        attended = F.scaled_dot_product_attention(apply_rotary(q, rotary), apply_rotary(k, rotary), v)
        x = x + self.attention_out(attended.transpose(1, 2).flatten(-2))

        gate, value = self.feed_forward_in(self.feed_forward_norm(x)).chunk(2, dim=-1)
        return x + self.feed_forward_out(F.silu(gate) * value)


class AudioEncoder(nn.Module):
    """Encodes stereo audio into the features of every layer at the separator's frame rate."""

    def __init__(self, config: EncoderConfig) -> None:
        super().__init__()
        self.config = config
        self.patch_embedding = nn.Conv2d(1, config.dim, kernel_size=PATCH_SIZE, stride=PATCH_SIZE)
        self.patch_norm = nn.LayerNorm(config.dim)
        self.blocks = nn.ModuleList(EncoderBlock(config.dim, config.heads) for _ in range(config.depth))
        self.norm = nn.LayerNorm(config.dim)

    def forward(self, audio: Tensor) -> Tensor:
        """Encodes ``audio`` [batch, channels, samples] at the separator's sample rate.

        Returns layer-normalized features [batch, frames, layers, FEATURE_DIM] for the
        separator frames that start within the audio.
        """
        frames = math.ceil(audio.shape[-1] / HOP_LENGTH)
        mono = resample(self._downmix(audio), SAMPLE_RATE, ENC_SAMPLE_RATE)
        mono = F.pad(mono, (0, max(0, STEP_LENGTH - mono.shape[-1])))  # at least one step
        features = self._encode(log_mel_spectrogram(mono).to(self.norm.weight.dtype))
        return F.layer_norm(self._interpolate(features, frames), (FEATURE_DIM,))

    def _downmix(self, audio: Tensor) -> Tensor:
        if self.config.loudest_channel:
            loudest = audio.square().sum(-1).argmax(1)
            return audio[torch.arange(len(audio), device=audio.device), loudest]
        return audio.mean(1)

    def _encode(self, mel: Tensor) -> Tensor:
        """Maps ``mel`` [batch, frames, N_MELS] to [batch, steps, layers, FEATURE_DIM]."""
        x = self.patch_embedding(mel.unsqueeze(1)).permute(0, 2, 3, 1)  # [batch, steps, patches, dim]
        rotary = self._rotary(x.shape[1], x.device)
        x = self.patch_norm(x.flatten(1, 2))
        features = [self._pool(x)]
        for block in self.blocks[:-1]:
            x = block(x, rotary)
            features.append(self._pool(x))
        x = self.norm(self.blocks[-1](x, rotary))
        features.append(self._pool(x))
        return torch.stack(features, dim=2)

    def _rotary(self, steps: int, device: torch.device) -> Tensor:
        """Rotary embedding of the (step, patch) grid.

        Half of each head encodes either axis, at frequencies of 1 to 112 turns over the grid.
        """
        head_dim = self.config.dim // self.config.heads
        exponents = torch.linspace(0, math.log2(112), head_dim // 4, device=device)
        frequencies = torch.pi * 2**exponents
        step = torch.linspace(-1, 1, steps, device=device)[:, None, None] * frequencies
        patch = torch.linspace(-1, 1, PATCHES_PER_STEP, device=device)[None, :, None] * frequencies
        return rotary_embedding(torch.cat(torch.broadcast_tensors(step, patch), dim=-1).flatten(0, 1))

    def _pool(self, x: Tensor) -> Tensor:
        """Averages the channels of each patch down to ``POOLED_DIM`` and joins the patches of a step."""
        pooled = x.unflatten(-1, (POOLED_DIM, -1)).mean(-1)
        return pooled.unflatten(1, (-1, PATCHES_PER_STEP)).flatten(-2)

    def _interpolate(self, features: Tensor, frames: int) -> Tensor:
        """Linearly interpolates ``features`` from encoder steps to separator frames."""
        last_step = features.shape[1] - 1
        seconds = torch.arange(frames, device=features.device) * (HOP_LENGTH / SAMPLE_RATE)
        position = (seconds * ENC_SAMPLE_RATE - (STEP_LENGTH - 1) / 2) / STEP_LENGTH
        position = position.clamp(0, last_step)
        left = position.long()
        right = (left + 1).clamp(max=last_step)
        weight = (position - left).to(features.dtype)
        return torch.lerp(features[:, left], features[:, right], weight[:, None, None])


@dataclass(frozen=True)
class Model:
    """A released model.

    Attributes:
        stems: Names of the stems, in the order they are returned.
        encoder: Configuration of the audio encoder.
        encoder_weights: Checkpoint of the audio encoder.
        separator: Configuration shared by the model's separators.
        separator_weights: Checkpoint of each separator, keyed by its output stems in order.
        residual: Stem computed as the input minus every separated stem, if any.
        extend_edges: Whether songs are extended by reflection beyond both ends.
        default_quality: Quality setting used unless another one is chosen.
    """

    stems: tuple[str, ...]
    encoder: EncoderConfig
    encoder_weights: str
    separator: SeparatorConfig
    separator_weights: dict[tuple[str, ...], str]
    residual: str | None = None
    extend_edges: bool = True
    default_quality: str = "highest"


MODELS = {
    "v1-Large": Model(
        stems=("vocals", "drums", "bass", "other"),
        encoder=EncoderConfig(dim=1280, depth=32),
        encoder_weights="stem-fission-v1-Large-encoder-8045edcd.pt",
        separator=SeparatorConfig(
            stems=1,
            dim=512,
            heads=8,
            bands=256,
            spectral_dim=192,
            spectral_heads=8,
            feature_layers=33,
            refinement_passes=3,
        ),
        separator_weights={
            ("vocals",): "stem-fission-v1-Large-vocals-9b7b98a7.pt",
            ("drums",): "stem-fission-v1-Large-drums-d6cba0a7.pt",
            ("bass",): "stem-fission-v1-Large-bass-ebeedc44.pt",
        },
        residual="other",
    ),
    "v1-Small": Model(
        stems=("vocals", "drums", "bass", "other"),
        encoder=EncoderConfig(dim=1024, depth=24),
        encoder_weights="stem-fission-v1-Small-encoder-da2aaa09.pt",
        separator=SeparatorConfig(
            stems=4,
            dim=384,
            heads=6,
            bands=128,
            spectral_dim=128,
            spectral_heads=4,
            feature_layers=25,
            strides=(1, 2, 4, 8, 8, 4, 2, 1),
            conv_kernel=9,
            value_gain=True,
        ),
        separator_weights={
            ("drums", "bass", "other", "vocals"): "stem-fission-v1-Small-separator-967e9642.pt",
        },
        default_quality="medium",
    ),
    "dereverb-v1-Large": Model(
        stems=("vocals", "reverb"),
        encoder=EncoderConfig(dim=1280, depth=32, loudest_channel=True),
        encoder_weights="stem-fission-dereverb-v1-Large-encoder-1b0c2502.pt",
        separator=SeparatorConfig(
            stems=1,
            dim=512,
            heads=8,
            bands=256,
            spectral_dim=192,
            spectral_heads=8,
            feature_layers=33,
            value_gain=True,
            band_bias=True,
        ),
        separator_weights={("vocals",): "stem-fission-dereverb-v1-Large-separator-c089cc9b.pt"},
        residual="reverb",
        extend_edges=False,
    ),
}


CHUNK_LENGTH = 8 * SAMPLE_RATE

# Refinement passes per chunk and number of chunks that cover each sample.
QUALITY = {"medium": (1, 2), "high": (3, 2), "highest": (3, 4)}


class StemSeparator:
    """Separates songs of any length into stems.

    A song is cut into overlapping 8-second chunks that are separated one at a time
    and cross-faded back together.

    Attributes:
        stems: Names of the stems returned by :meth:`separate`.
        passes: Refinement passes per chunk. Only v1-Large refines its estimates.
        overlap: Number of chunks that cover each sample.
    """

    def __init__(
        self,
        encoder: AudioEncoder,
        separators: dict,
        stems: tuple,
        *,
        residual: str | None = None,
        extend_edges: bool = True,
        passes: int = 1,
        overlap: int = 2,
    ) -> None:
        self.encoder = encoder
        self.separators = separators
        self.stems = tuple(stems)
        self.residual = residual
        self.extend_edges = extend_edges
        self.passes = passes
        self.overlap = overlap

    @property
    def device(self) -> torch.device:
        return next(self.encoder.parameters()).device

    @torch.inference_mode()
    def separate(self, waveform: Tensor, sample_rate: int) -> dict[str, Tensor]:
        """Separates ``waveform`` [channels, samples] into stereo stems of the same length and sample rate.

        Mono input is treated as stereo with two equal channels.
        """
        if waveform.ndim != 2 or waveform.shape[0] not in (1, CHANNELS) or waveform.shape[1] == 0:
            raise ValueError(f"expected a mono or stereo waveform [channels, samples], got {list(waveform.shape)}")
        waveform = waveform.to("cpu", torch.float32).expand(CHANNELS, -1)
        estimates = self._separate_song(self._resample(waveform, sample_rate, SAMPLE_RATE))
        stems = {}
        for stem, estimate in estimates.items():
            estimate = self._resample(estimate, SAMPLE_RATE, sample_rate)
            stems[stem] = F.pad(estimate, (0, waveform.shape[1] - estimate.shape[1]))  # pads or trims
        if self.residual in self.stems:
            stems[self.residual] = waveform - sum(stems.values())
        return {stem: stems[stem] for stem in self.stems}

    def _resample(self, waveform: Tensor, source_rate: int, target_rate: int) -> Tensor:
        if source_rate == target_rate:
            return waveform
        return torchaudio.functional.resample(
            waveform.to(self.device),
            source_rate,
            target_rate,
            lowpass_filter_width=64,
            rolloff=0.95,
            resampling_method="sinc_interp_kaiser",
            beta=14.77,
        ).cpu()

    def _separate_song(self, mixture: Tensor) -> dict[str, Tensor]:
        """Separates ``mixture`` [channels, samples] at ``SAMPLE_RATE`` into stems of the same shape."""
        samples = mixture.shape[-1]
        hop = CHUNK_LENGTH // self.overlap
        margin = CHUNK_LENGTH - hop
        padding = margin if self.extend_edges and samples > 2 * margin else 0
        if self.extend_edges:
            starts = [*range(0, padding + samples, hop)]  # chunks that start after the song hold only padding
        else:
            last = max(0, samples - CHUNK_LENGTH)
            starts = [*range(0, last, hop), last]
        mixture = F.pad(mixture, (padding, padding), mode="reflect")

        names = [stem for stems in self.separators for stem in stems]
        total = torch.zeros(len(names), *mixture.shape)
        weight = torch.zeros(mixture.shape[-1])
        for start in starts:
            end = min(start + CHUNK_LENGTH, mixture.shape[-1])
            window = self._window(end - start, first=start == 0, last=end == mixture.shape[-1])
            estimates = window * self._separate_chunk(mixture[:, start:end].to(self.device))
            total[..., start:end] += estimates.cpu()
            weight[start:end] += window.cpu()
        return dict(zip(names, (total / weight)[..., padding : padding + samples]))

    def _window(self, length: int, first: bool, last: bool) -> Tensor:
        """Weights of a chunk, which fades in and out except at the ends of the song."""
        fade = CHUNK_LENGTH // 10 if self.overlap > 1 else 0
        window = torch.ones(length, device=self.device)
        if not first:
            window[:fade] = torch.linspace(0, 1, fade, device=self.device)[:length]
        if not last:
            window[length - fade :] = torch.linspace(1, 0, fade, device=self.device)
        return window

    def _separate_chunk(self, chunk: Tensor) -> Tensor:
        """Separates ``chunk`` [channels, samples] into [stems, channels, samples]."""
        samples = chunk.shape[-1]
        chunk = chunk.unsqueeze(0)
        features = self.encoder(chunk)
        mode = "reflect" if self.extend_edges and samples > CHUNK_LENGTH // 2 else "constant"
        chunk = F.pad(chunk, (0, CHUNK_LENGTH - samples), mode=mode)
        estimates = [separator(chunk, features, self.passes) for separator in self.separators.values()]
        return torch.cat(estimates, dim=1)[0, ..., :samples]


# ----------------------------------------------------------------------------------------------------------- ComfyUI side

def _load(module, config, name):
    import comfy.utils
    import folder_paths
    path = folder_paths.get_full_path("stem_fission", name)
    if path is None:
        where = folder_paths.get_folder_paths("stem_fission")[0]
        raise FileNotFoundError(f"Stem Fission: {name} is missing. Download it from https://huggingface.co/facebook/stem-fission and put it in {where}.")
    state = comfy.utils.load_torch_file(path, safe_load=True)
    with torch.device("meta"):
        model = module(config)
    model.load_state_dict({k: v.float() for k, v in state.items()}, assign=True)
    return model.eval().requires_grad_(False)


class _Net(nn.Module):
    def __init__(self, encoder, separators):
        super().__init__()
        self.encoder, self.separators = encoder, nn.ModuleList(separators)


_KEPT = {}


def separate(audio, model="v1-Small", stems=None, quality="default"):
    """{stem: AUDIO}, in the model's order. Only the parts that the asked stems need are loaded."""
    import comfy.model_management as mm
    import comfy.model_patcher
    spec = MODELS[model]
    want = tuple(s for s in spec.stems if stems is None or s in stems)
    if not want:
        raise ValueError("Stem Fission: choose at least one stem.")
    names = [n for n in spec.separator_weights if spec.residual in want or not set(n).isdisjoint(want)]
    key = (model, tuple(names))
    if key not in _KEPT:
        _KEPT.clear()
        net = _Net(_load(AudioEncoder, spec.encoder, spec.encoder_weights), [_load(Separator, spec.separator, spec.separator_weights[n]) for n in names])
        dev = mm.get_torch_device()
        dtype = torch.bfloat16 if dev.type == "cuda" and mm.should_use_bf16(dev) else torch.float32
        _KEPT[key] = comfy.model_patcher.ModelPatcher(net.to(dtype), load_device=dev, offload_device=mm.unet_offload_device())
    patcher = _KEPT[key]
    wave, rate = audio["waveform"], int(audio["sample_rate"])
    if wave.ndim == 2:
        wave = wave[None]
    mm.load_models_gpu([patcher], memory_required=3 * 1024 ** 3, force_full_load=True)
    net = patcher.model
    passes, overlap = QUALITY[spec.default_quality if quality == "default" else quality]
    run = StemSeparator(net.encoder, dict(zip(names, net.separators)), want, residual=spec.residual, extend_edges=spec.extend_edges, passes=passes, overlap=overlap)
    chunks = math.ceil(wave.shape[-1] / rate / (CHUNK_LENGTH / SAMPLE_RATE / overlap)) * len(wave)
    import comfy.utils
    bar, inner = comfy.utils.ProgressBar(chunks), run._separate_chunk

    def chunk(c):
        mm.throw_exception_if_processing_interrupted()
        bar.update(1)
        return inner(c)
    run._separate_chunk = chunk
    songs = []
    for w in wave:
        if w.shape[0] > CHANNELS:
            w = w.mean(0, keepdim=True)
        songs.append(run.separate(w, rate))
    return {s: {"waveform": torch.stack([x[s] for x in songs]), "sample_rate": rate} for s in want}
