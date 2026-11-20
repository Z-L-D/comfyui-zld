# h3.py
#
# MiniMax H3 architecture utilities for ZLD node pack.
#
# H3 Architecture (from official model card + ComfyUI integration):
#   - 50-block single-stream DiT (dense, not MoE)
#   - 33B parameters, hidden_dim=5376, 56 attention heads
#   - Joint video+audio denoising in one packed token sequence
#   - 3D MM-RoPE (time, height, width)
#   - Modality-specific AdaLN branches (~13B params)
#   - Attention/FFN layers are modality-AGNOSTIC (no separate v/a paths)
#   - Video VAE: f16t4d24 (16× spatial, 4× temporal, 24 latent channels)
#   - Audio VAE: 32 latent channels
#   - Flow matching with dual-shift: video_shift=12, audio_shift=3
#   - Data-ward velocity: x0 = x + σ·v
#   - ComfyUI ≥0.30.0 handles dual-clock via ModelSamplingAV (PR #15243)
#
# Block path in ComfyUI: model.diffusion_model.blocks (ModuleList, len=50)
# Each block: single self-attention (fused QKV), FFN, modality-specific AdaLN
# No cross-attention — text conditioning enters via packed token sequence.

import torch

# ═══════════════════════════════════════════════════════════════════════════
# Constants
# ═══════════════════════════════════════════════════════════════════════════

H3_NUM_BLOCKS = 50
H3_HIDDEN_DIM = 5376
H3_NUM_HEADS = 56
H3_HEAD_DIM = H3_HIDDEN_DIM // H3_NUM_HEADS  # 96
H3_VIDEO_LATENT_CHANNELS = 24
H3_AUDIO_LATENT_CHANNELS = 32
H3_VIDEO_SHIFT = 12.0
H3_AUDIO_SHIFT = 3.0
H3_DEFAULT_STEPS = 50  # 50 grid points = 49 NFEs


# ═══════════════════════════════════════════════════════════════════════════
# Architecture detection
# ═══════════════════════════════════════════════════════════════════════════

def is_h3_model(model_patcher):
    """
    Detect whether a ComfyUI model_patcher wraps an H3 DiT.
    
    Checks:
      1. diffusion_model.blocks exists and has 50 entries
      2. The model class name contains 'MiniMax' or 'H3'
    """
    try:
        dm = _get_diffusion_model(model_patcher)
        if dm is None:
            return False
        
        # Check class name
        cls_name = type(dm).__name__
        if 'MiniMax' in cls_name or 'H3' in cls_name:
            return True
        
        # Check block count + hidden dim as fingerprint
        blocks = getattr(dm, 'blocks', None)
        if blocks is not None and len(blocks) == H3_NUM_BLOCKS:
            # Additional check: probe hidden dim from first block if possible
            first_block = blocks[0]
            for attr in ('hidden_size', 'dim', 'embed_dim'):
                if hasattr(first_block, attr):
                    if getattr(first_block, attr) == H3_HIDDEN_DIM:
                        return True
            # 50 blocks alone is a strong signal
            return True
        
        return False
    except Exception:
        return False


def _get_diffusion_model(model_patcher):
    """Extract the diffusion model from a ComfyUI model_patcher."""
    model = getattr(model_patcher, 'model', None)
    if model is None:
        return None
    dm = getattr(model, 'diffusion_model', model)
    return dm


def get_transformer_blocks(model_patcher):
    """
    Get the transformer blocks from any supported architecture.
    Returns (blocks, arch_name) where arch_name is 'h3', 'dit', or 'unet'.
    """
    dm = _get_diffusion_model(model_patcher)
    if dm is None:
        return None, 'unknown'
    
    # H3: model.diffusion_model.blocks (50 blocks)
    blocks = getattr(dm, 'blocks', None)
    if blocks is not None:
        if len(blocks) == H3_NUM_BLOCKS:
            return blocks, 'h3'
        return blocks, 'dit'
    
    # SD3/Flux: joint_blocks
    blocks = getattr(dm, 'joint_blocks', None)
    if blocks is not None:
        return blocks, 'dit'
    
    # LTX2/SDXL: transformer_blocks
    blocks = getattr(dm, 'transformer_blocks', None)
    if blocks is not None:
        return blocks, 'dit'
    
    return None, 'unknown'


# ═══════════════════════════════════════════════════════════════════════════
# Attention module discovery
# ═══════════════════════════════════════════════════════════════════════════

def find_attention_modules(block, arch='h3'):
    """
    Find hookable attention modules on a transformer block.
    
    Returns dict of {'self': module, 'cross': module} where either may be None.
    
    H3 blocks have a single self-attention (fused QKV, no cross-attention).
    The module is typically named 'attn' or 'self_attn'.
    
    Other architectures:
      - SD1.5/SDXL: attn1 (self), attn2 (cross)
      - Flux/SD3: attn (combined)
      - LTX2: attn1 (self), attn2 (cross)
    """
    result = {'self': None, 'cross': None}
    
    # Self-attention — try multiple naming conventions
    for attr_name in ('attn', 'attn1', 'self_attn', 'self_attention'):
        if hasattr(block, attr_name):
            result['self'] = getattr(block, attr_name)
            break
    
    if arch != 'h3':
        # H3 has no cross-attention; other architectures might
        for attr_name in ('attn2', 'cross_attn', 'cross_attention'):
            if hasattr(block, attr_name):
                result['cross'] = getattr(block, attr_name)
                break
    
    return result


# ═══════════════════════════════════════════════════════════════════════════
# Adaptive layer selection
# ═══════════════════════════════════════════════════════════════════════════

def select_layers_adaptive(n_layers, arch='unknown'):
    """
    Select which transformer layers to perturb for EMAG.
    
    EMAG paper guidance (Section 4.3):
      - Small models (≤12 layers): middle layers (6-8)
      - Large models (>12 layers): layers 12-15
    
    H3 extension (50 blocks):
      The paper's guidance was calibrated on 12-28 block models. For 50 blocks,
      we target the middle-deep region where representational structure is most
      developed but not yet committed to output projection. Empirically, blocks
      in the 20-35 range are analogous to the 12-15 range in 28-block models.
      
      We select 4 blocks spaced across this region for diversity:
      blocks 20, 25, 30, 35 — roughly the 40-70% depth range.
    """
    if arch == 'h3' or n_layers == H3_NUM_BLOCKS:
        # H3: 50 blocks — target middle-deep region
        # Blocks 20, 25, 30, 35 (40-70% depth)
        return [20, 25, 30, 35]
    elif n_layers <= 12:
        # Small models: middle layers
        start = max(0, n_layers // 2 - 1)
        end = min(n_layers, n_layers // 2 + 2)
        return list(range(start, end))
    elif n_layers <= 28:
        # Medium models (SD3, Flux, LTX2): layers 12-15
        return list(range(12, min(n_layers, 16)))
    else:
        # Large models: scale proportionally
        # Target 40-60% depth with 4 evenly spaced blocks
        start = int(n_layers * 0.4)
        end = int(n_layers * 0.6)
        step = max(1, (end - start) // 3)
        return list(range(start, end + 1, step))[:4]


# ═══════════════════════════════════════════════════════════════════════════
# H3 dual-clock sigma schedule
# ═══════════════════════════════════════════════════════════════════════════

def h3_flow_shift(sigma, shift):
    """
    Apply H3's flow-matching sigma shift.
    
    Formula: shifted = shift * sigma / (1 + (shift - 1) * sigma)
    
    This maps the base linspace schedule to the shifted schedule.
    video_shift=12 gives a heavy front-loading; audio_shift=3 is gentler.
    """
    return shift * sigma / (1.0 + (shift - 1.0) * sigma)


def make_h3_sigmas(steps, video_shift=H3_VIDEO_SHIFT, audio_shift=H3_AUDIO_SHIFT):
    """
    Build H3's dual-clock sigma schedules.
    
    Returns (video_sigmas, audio_sigmas) each of length steps+1 (including terminal 0).
    
    The base schedule is linspace(1, 0, steps+1). Each modality applies its
    own shift independently.
    """
    base = torch.linspace(1.0, 0.0, steps + 1)
    video_sigmas = h3_flow_shift(base, video_shift)
    audio_sigmas = h3_flow_shift(base, audio_shift)
    return video_sigmas, audio_sigmas


# ═══════════════════════════════════════════════════════════════════════════
# H3 temporal grid
# ═══════════════════════════════════════════════════════════════════════════
#
# The video VAE packs pixel frames into latents on a (1,4,4,4,4) cycle, so
# valid clip lengths are 17k+5 and a latent index maps to a pixel-frame span.
# Prefer ComfyUI's own constant when the build ships native H3.

H3_VAE_SPATIAL_FACTOR = 16

try:
    from comfy.ldm.minimax.model import FRAME_PER_TOKEN as H3_FRAME_PER_TOKEN
except Exception:  # keep importable on builds without H3
    H3_FRAME_PER_TOKEN = (1, 4, 4, 4, 4)


def h3_pixel_starts(latent_t):
    """Pixel frame index each video latent starts at, plus the total frame count."""
    starts = [0]
    for k in range(latent_t):
        starts.append(starts[-1] + H3_FRAME_PER_TOKEN[k % len(H3_FRAME_PER_TOKEN)])
    return starts


def h3_frame_count(latent_t):
    """Number of pixel frames covered by latent_t video latents."""
    return h3_pixel_starts(latent_t)[-1]


def h3_align_frames(n):
    """Round a frame count up to the next valid H3 length (17k+5)."""
    n = max(5, int(n))
    while n % 17 != 5:
        n += 1
    return n


def h3_latent_t(frame_count):
    """Video latent length for a valid (17k+5) pixel frame count."""
    return 2 if frame_count <= 5 else ((frame_count - 5) // 17) * 5 + 2
