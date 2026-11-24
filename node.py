# node.py

import torch
import torch.nn.functional as F
import comfy.samplers
import comfy.utils

from .emag import EMAGGuiderImpl
from .emasync import EMASyncGuiderImpl
from .sa_rf_solver import sa_rf_sample
from .h3 import (
    is_h3_model, H3_VIDEO_SHIFT, H3_AUDIO_SHIFT,
    H3_NUM_BLOCKS, H3_DEFAULT_STEPS,
    h3_flow_shift, make_h3_sigmas,
)



# :: ==========================================================================
# :: ==========================================================================
# ::
# :: EMAG GUIDER
# :: 
# :: ==========================================================================
# :: ==========================================================================
class EMAGGuider:
    """
    EMAG (Exponential Moving Average Guidance) Guider Node
    A drop-in replacement for CFGGuider that applies EMA-based attention perturbation
    to create hard negatives for improved guidance.
    
    Based on: "EMAG: Exponential Moving Average Guidance for Diffusion Models"
    Paper equations implemented: Eq. 12 (EMA), Eq. 15 (EMAG update), Eq. 16 (CFG with EMAG)
    """
    
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "positive": ("CONDITIONING",),
                "negative": ("CONDITIONING",),
                "cfg": ("FLOAT", {
                    "default": 7.0, 
                    "min": 0.0, 
                    "max": 100.0, 
                    "step": 0.1, 
                    "round": 0.01,
                    "tooltip": "Classifier-Free Guidance scale (standard CFG)"
                }),
                "emag_scale": ("FLOAT", {
                    "default": 1.75, 
                    "min": 0.0, 
                    "max": 10.0, 
                    "step": 0.01,
                    "tooltip": "EMAG guidance scale (w_e in paper). Recommended: 1.75 for conditional, 5.125 for unconditional"
                }),
                "ema_decay": ("FLOAT", {
                    "default": 0.9, 
                    "min": 0.0, 
                    "max": 0.999, 
                    "step": 0.001,
                    "tooltip": "EMA decay factor (lambda in Eq. 12). Higher = more smoothing"
                }),
                "start_percent": ("FLOAT", {
                    "default": 1.0, 
                    "min": 0.0, 
                    "max": 1.0, 
                    "step": 0.01,
                    "tooltip": "Start applying EMAG at this percent of total steps (1.0 = beginning)"
                }),
                "end_percent": ("FLOAT", {
                    "default": 0.2, 
                    "min": 0.0, 
                    "max": 1.0, 
                    "step": 0.01,
                    "tooltip": "Stop applying EMAG at this percent of total steps (0.2 = last 20%)"
                }),
            },
            "optional": {
                "adaptive_layers": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Use adaptive layer selection (recommended, see paper Section 4.3)"
                }),
                "perturb_img_to_text": ("BOOLEAN", {
                    "default": True, 
                    "label_on": "EMAG (Full)", 
                    "label_off": "EMAG-I (Img Only)",
                    "tooltip": "EMAG perturbs both Image->Image and Image->Text. EMAG-I only perturbs Image->Image"
                }),
                "paper_formula": ("BOOLEAN", {
                    "default": False,
                    "label_on": "Paper Eq. 15",
                    "label_off": "Legacy",
                    "tooltip": "Use Eq. 15 as in the paper and official code: pert + w_e*(cond - pert). Legacy is one unit stronger (legacy 1.75 = paper 2.75). Paper default w_e is 1.5."
                }),
                "fix_schedule": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Honour start_percent/end_percent using the sampler's sigma schedule. Legacy ignores them and runs EMAG on every step."
                }),
                "clean_uncond": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Take the uncond from a clean pass (paper Eq. 16), keep a separate EMA per branch, and skip the uncond pass when cfg = 1 (2 model calls per step)."
                }),
                "guidance_mode": (["combined", "segmented (SGG)"], {
                    "default": "combined",
                    "tooltip": "combined: CFG and EMAG together on every EMAG step (3 model calls). segmented (SGG, arXiv 2603.20584): plain CFG for the first sgg_switch_percent of the steps, then EMAG alone against the clean conditional (2 model calls per step throughout). start/end_percent, fix_schedule and clean_uncond are ignored in segmented mode."
                }),
                "sgg_switch_percent": ("FLOAT", {
                    "default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "Segmented mode only: fraction of the steps (from the start) that use CFG before switching to EMAG. Paper: 0.43 (SD3.5), 0.57 (SD3), 0.5 (Wan2.1)."
                }),
            }
        }
    
    RETURN_TYPES = ("GUIDER",)
    FUNCTION = "get_guider"
    CATEGORY = "ZLD/sampling/guiders"
    DESCRIPTION = "EMAG: Exponential Moving Average Guidance - perturbs attention with EMA to create hard negatives for improved image quality and prompt adherence"
    
    def get_guider(self, model, positive, negative, cfg, emag_scale, ema_decay, 
                   start_percent, end_percent, adaptive_layers=True, perturb_img_to_text=True,
                   paper_formula=False, fix_schedule=False, clean_uncond=False,
                   guidance_mode="combined", sgg_switch_percent=0.5):
        """Create and return the EMAG guider instance"""
        guider = EMAGGuiderImpl(
            model_patcher=model,
            cfg=cfg,
            emag_scale=emag_scale,
            ema_decay=ema_decay,
            start_percent=start_percent,
            end_percent=end_percent,
            adaptive_layers=adaptive_layers,
            perturb_img_to_text=perturb_img_to_text,
            paper_formula=paper_formula,
            fix_schedule=fix_schedule,
            clean_uncond=clean_uncond,
            guidance_mode=guidance_mode,
            sgg_switch_percent=sgg_switch_percent,
        )
        guider.set_conds(positive, negative)
        guider.set_cfg(cfg)
        return (guider,)



# :: ==========================================================================
# :: ==========================================================================
# ::
# :: EMASync GUIDER
# :: 
# :: ==========================================================================
# :: ==========================================================================

class EMASyncGuider:
    """
    EMAG + SyncCFG Hybrid Guider Node
    Combines Exponential Moving Average Guidance with Synchronization-Enhanced CFG
    for improved audio-video generation alignment.
    
    Modes:
    - EMAG_ONLY: Standard EMAG guidance (original behavior)
    - SYNCCFG_ONLY: Pure SyncCFG without EMA perturbation
    - HYBRID: EMAG perturbation + SyncCFG guidance structure
    
    Based on: 
    - "EMAG: Exponential Moving Average Guidance for Diffusion Models"
    - "Harmony: Harmonizing Audio and Video Generation through Cross-Task Synergy"
    """
    
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "positive": ("CONDITIONING",),
                "negative": ("CONDITIONING",),
                "mode": (["EMAG_ONLY", "SYNCCFG_ONLY", "HYBRID"], {
                    "default": "HYBRID",
                    "tooltip": "Guidance mode: EMAG_ONLY (original), SYNCCFG_ONLY (alignment-focused), HYBRID (both)"
                }),
                "cfg": ("FLOAT", {
                    "default": 7.0, 
                    "min": 0.0, 
                    "max": 100.0, 
                    "step": 0.1, 
                    "round": 0.01,
                    "tooltip": "Base CFG scale (w in standard CFG)"
                }),
                # EMAG parameters (used in EMAG_ONLY and HYBRID modes)
                "emag_scale": ("FLOAT", {
                    "default": 1.75, 
                    "min": 0.0, 
                    "max": 10.0, 
                    "step": 0.01,
                    "tooltip": "EMAG guidance scale (w_e in paper). Recommended: 1.75 for conditional, 5.125 for unconditional"
                }),
                "ema_decay": ("FLOAT", {
                    "default": 0.9, 
                    "min": 0.0, 
                    "max": 0.999, 
                    "step": 0.001,
                    "tooltip": "EMA decay factor (lambda in Eq. 12). Higher = more smoothing"
                }),
                # SyncCFG parameters (used in SYNCCFG_ONLY and HYBRID modes)
                "sync_scale": ("FLOAT", {
                    "default": 3.0,
                    "min": 0.0,
                    "max": 20.0,
                    "step": 0.1,
                    "tooltip": "Synchronization guidance scale (s_sync in Harmony paper). Amplifies audio-video alignment"
                }),
                "video_scale": ("FLOAT", {
                    "default": 3.0,
                    "min": 0.0,
                    "max": 20.0,
                    "step": 0.1,
                    "tooltip": "Video quality guidance scale (s_v). Lower than cfg to prevent over-amplification"
                }),
                "audio_scale": ("FLOAT", {
                    "default": 2.0,
                    "min": 0.0,
                    "max": 20.0,
                    "step": 0.1,
                    "tooltip": "Audio quality guidance scale (s_a). Lower than cfg to prevent over-amplification"
                }),
                # Scheduling
                "start_percent": ("FLOAT", {
                    "default": 1.0, 
                    "min": 0.0, 
                    "max": 1.0, 
                    "step": 0.01,
                    "tooltip": "Start applying guidance at this percent of total steps (1.0 = beginning)"
                }),
                "end_percent": ("FLOAT", {
                    "default": 0.2, 
                    "min": 0.0, 
                    "max": 1.0, 
                    "step": 0.01,
                    "tooltip": "Stop applying guidance at this percent of total steps (0.2 = last 20%)"
                }),
            },
            "optional": {
                "adaptive_layers": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Use adaptive layer selection for EMAG (recommended, see paper Section 4.3)"
                }),
                "perturb_img_to_text": ("BOOLEAN", {
                    "default": True, 
                    "label_on": "EMAG (Full)", 
                    "label_off": "EMAG-I (Img Only)",
                    "tooltip": "EMAG perturbs both Image->Image and Image->Text. EMAG-I only perturbs Image->Image"
                }),
                "separate_audio_video_cond": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Enable if you have separate audio and video conditionings for SyncCFG"
                }),
                "audio_positive": ("CONDITIONING", {
                    "default": None,
                    "tooltip": "Optional separate audio conditioning for SyncCFG mode"
                }),
                "video_positive": ("CONDITIONING", {
                    "default": None,
                    "tooltip": "Optional separate video conditioning for SyncCFG mode"
                }),
                "paper_formula": ("BOOLEAN", {
                    "default": False,
                    "label_on": "Paper Eq. 15",
                    "label_off": "Legacy",
                    "tooltip": "Use Eq. 15 as in the paper and official code: pert + w_e*(cond - pert). Legacy is one unit stronger (legacy 1.75 = paper 2.75). Paper default w_e is 1.5."
                }),
                "fix_schedule": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Honour start_percent/end_percent using the sampler's sigma schedule. Legacy ignores them and runs EMAG on every step."
                }),
                "clean_uncond": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Take the uncond from a clean pass (paper Eq. 16), keep a separate EMA per branch, and skip the uncond pass when cfg = 1 (2 model calls per step)."
                }),
            }
        }
    
    RETURN_TYPES = ("GUIDER",)
    FUNCTION = "get_guider"
    CATEGORY = "ZLD/sampling/guiders"
    DESCRIPTION = "EMAG + SyncCFG Hybrid: Combines EMA attention perturbation with decoupled audio-video synchronization guidance"
    
    def get_guider(self, model, positive, negative, mode, cfg, emag_scale, ema_decay,
                   sync_scale, video_scale, audio_scale,
                   start_percent, end_percent, adaptive_layers=True, 
                   perturb_img_to_text=True, separate_audio_video_cond=False,
                   audio_positive=None, video_positive=None,
                   paper_formula=False, fix_schedule=False, clean_uncond=False):
        """Create and return the EMAG+SyncCFG hybrid guider instance"""
        
        # Validate conditioning inputs for SyncCFG modes
        if mode in ["SYNCCFG_ONLY", "HYBRID"] and separate_audio_video_cond:
            if audio_positive is None or video_positive is None:
                print("[EMASync] Warning: separate_audio_video_cond enabled but missing audio_positive or video_positive. Falling back to shared conditioning.")
                separate_audio_video_cond = False
        
        guider = EMASyncGuiderImpl(
            model_patcher=model,
            mode=mode,
            cfg=cfg,
            emag_scale=emag_scale,
            ema_decay=ema_decay,
            sync_scale=sync_scale,
            video_scale=video_scale,
            audio_scale=audio_scale,
            start_percent=start_percent,
            end_percent=end_percent,
            adaptive_layers=adaptive_layers,
            perturb_img_to_text=perturb_img_to_text,
            separate_audio_video_cond=separate_audio_video_cond,
            paper_formula=paper_formula,
            fix_schedule=fix_schedule,
            clean_uncond=clean_uncond,
        )
        
        # Set conditionings
        guider.set_conds(positive, negative)
        
        # Store separate conditionings if provided
        if separate_audio_video_cond and audio_positive is not None and video_positive is not None:
            guider.audio_positive = audio_positive
            guider.video_positive = video_positive
        
        guider.set_cfg(cfg)
        return (guider,)



# :: ==========================================================================
# :: ==========================================================================
# ::
# :: LTX2 Scheduled Enhance-A-Video
# :: 
# :: ==========================================================================
# :: ==========================================================================

class LTX2ScheduledEnhanceVideo:
    """
    Scheduled Enhance-A-Video for LTX-2 / LTX-2 AV.

    Scales the video self-attention output by the Enhance-A-Video (FETA)
    cross-frame score, with the enhance weight tau taken from a per-step
    schedule. Hooks attention through transformer_options
    ["optimized_attention_override"], which current LTX-2 attention honours.
    (The pre-2026-11-20 version used set_model_attn1_patch, which LTX-2 never
    calls, so it had no effect.)
    """

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "model": ("MODEL",),
                "schedule": ("STRING", {
                    "default": "3.0, 2.5, 2.0, 1.5, 1.0, 0.8, 0.6, 0.5",
                    "multiline": False,
                    "tooltip": "Comma-separated enhance weight (tau) per step. Stretched over the real step count if the sampler runs a different number of steps.",
                }),
                "expected_steps": ("INT", {"default": 8, "min": 1, "max": 1000,
                                           "tooltip": "Must equal the number of schedule values (a typo guard)."}),
            },
            "optional": {
                "temporal_only": ("BOOLEAN", {"default": True,
                    "tooltip": "On: Enhance-A-Video cross-frame score (recommended). Off: experimental temperature mode, video query logits multiplied by tau (keep values near 1.0)."}),
                "print_schedule": ("BOOLEAN", {"default": True,
                    "tooltip": "Log tau and the measured score for each step to the console."}),
            }
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "apply_schedule"
    CATEGORY = "ZLD/sampling/guiders"

    def apply_schedule(self, model, schedule, expected_steps, temporal_only=True, print_schedule=True):
        from .enhance_video import parse_schedule, apply_enhance
        values = parse_schedule(schedule, expected_steps)
        m, _ = apply_enhance(model, values, "feta" if temporal_only else "temperature",
                             print_schedule, "ltx")
        return (m,)


# :: ==========================================================================
# :: ==========================================================================
# ::
# :: H3 Scheduled Enhance-A-Video
# :: 
# :: ==========================================================================
# :: ==========================================================================

class H3ScheduledEnhanceVideo:
    """
    Scheduled Enhance-A-Video for MiniMax H3.

    H3 runs one joint attention over packed text, audio and video rows. This
    node uses the model's packed layout to touch only the target video rows:
    the cross-frame score is measured on them and only their attention output
    is scaled. Text, audio, reference and keyframe rows are unchanged.
    """

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "model": ("MODEL",),
                "schedule": ("STRING", {
                    "default": "3.0, 2.5, 2.0, 1.5, 1.0, 0.8, 0.6, 0.5",
                    "multiline": False,
                    "tooltip": "Comma-separated enhance weight (tau) per step. Stretched over the real step count if the sampler runs a different number of steps.",
                }),
                "expected_steps": ("INT", {"default": 8, "min": 1, "max": 1000,
                                           "tooltip": "Must equal the number of schedule values (a typo guard)."}),
            },
            "optional": {
                "mode": (["enhance", "temperature"], {"default": "enhance",
                    "tooltip": "enhance: Enhance-A-Video cross-frame score (recommended). temperature: experimental, video query logits multiplied by tau (keep values near 1.0)."}),
                "print_schedule": ("BOOLEAN", {"default": True,
                    "tooltip": "Log tau and the measured score for each step to the console."}),
            }
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "apply_schedule"
    CATEGORY = "ZLD/sampling/guiders"

    def apply_schedule(self, model, schedule, expected_steps, mode="enhance", print_schedule=True):
        from .enhance_video import parse_schedule, apply_enhance
        values = parse_schedule(schedule, expected_steps)
        m, _ = apply_enhance(model, values, "feta" if mode == "enhance" else "temperature",
                             print_schedule, "h3")
        return (m,)



# :: ==========================================================================
# :: ==========================================================================
# ::
# :: Frequency Decomposed Temporal Guidance
# :: 
# :: ==========================================================================
# :: ==========================================================================

class FreqDecompTemporalGuidance:
    """
    Frequency-Decomposed Temporal Guidance for video diffusion models.
    Applies wavelet decomposition to the model's velocity prediction,
    then applies differentiated guidance to low-vs-high frequency bands
    with optional temporal consistency enforcement on high-frequency content.
    """
    
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "model": ("MODEL",),
                "hf_guidance_scale": ("FLOAT", {
                    "default": 1.5, "min": 0.0, "max": 5.0, "step": 0.05,
                    "tooltip": "Multiplier for guidance on high-frequency sub-bands"
                }),
                "temporal_consistency_strength": ("FLOAT", {
                    "default": 0.3, "min": 0.0, "max": 1.0, "step": 0.05,
                    "tooltip": "Strength of temporal smoothing on HF sub-bands (0=off)"
                }),
                "start_sigma": ("FLOAT", {
                    "default": 0.9, "min": 0.0, "max": 1.0, "step": 0.01
                }),
                "end_sigma": ("FLOAT", {
                    "default": 0.1, "min": 0.0, "max": 1.0, "step": 0.01
                }),
            }
        }
    
    RETURN_TYPES = ("MODEL",)
    FUNCTION = "apply_guider"
    CATEGORY = "ZLD/sampling/guiders"
    
    def haar_wavelet_2d(self, x):
        """Simple Haar wavelet decomposition on spatial dims of latent."""
        # x shape: [B, C, T, H, W] for video latents
        # Apply along H and W
        ll = (x[..., 0::2, 0::2] + x[..., 0::2, 1::2] + 
              x[..., 1::2, 0::2] + x[..., 1::2, 1::2]) / 4
        lh = (x[..., 0::2, 0::2] + x[..., 0::2, 1::2] - 
              x[..., 1::2, 0::2] - x[..., 1::2, 1::2]) / 4
        hl = (x[..., 0::2, 0::2] - x[..., 0::2, 1::2] + 
              x[..., 1::2, 0::2] - x[..., 1::2, 1::2]) / 4
        hh = (x[..., 0::2, 0::2] - x[..., 0::2, 1::2] - 
              x[..., 1::2, 0::2] + x[..., 1::2, 1::2]) / 4
        return ll, lh, hl, hh
    
    def haar_inverse_2d(self, ll, lh, hl, hh):
        """Inverse Haar wavelet - reconstruct from sub-bands."""
        B = ll.shape[0]
        C = ll.shape[1]
        T = ll.shape[2] if ll.dim() == 5 else 1
        H, W = ll.shape[-2] * 2, ll.shape[-1] * 2
        
        if ll.dim() == 5:
            out = torch.zeros(B, C, T, H, W, device=ll.device, dtype=ll.dtype)
        else:
            out = torch.zeros(B, C, H, W, device=ll.device, dtype=ll.dtype)
        
        out[..., 0::2, 0::2] = ll + lh + hl + hh
        out[..., 0::2, 1::2] = ll + lh - hl - hh
        out[..., 1::2, 0::2] = ll - lh + hl - hh
        out[..., 1::2, 1::2] = ll - lh - hl + hh
        return out
    
    def apply_guider(self, model, hf_guidance_scale, temporal_consistency_strength,
              start_sigma, end_sigma):
        
        prev_hf = [None]  # Store previous frame HF for temporal consistency
        
        def fdtg_post_cfg_function(args):
            denoised = args["denoised"]
            sigma = args["sigma"]
            
            # Check if we're in the active sigma range
            s = sigma[0].item() if sigma.dim() > 0 else sigma.item()
            if s > start_sigma or s < end_sigma:
                return denoised
            
            # Compute schedule position (1 at start_sigma, 0 at end_sigma)
            t = (s - end_sigma) / (start_sigma - end_sigma + 1e-8)
            
            # Decompose into frequency bands
            ll, lh, hl, hh = self.haar_wavelet_2d(denoised)
            
            # Apply boosted guidance to HF bands
            # Scale decreases as we approach end_sigma (geometry should be set)
            current_hf_scale = 1.0 + (hf_guidance_scale - 1.0) * t
            lh = lh * current_hf_scale
            hl = hl * current_hf_scale
            hh = hh * current_hf_scale
            
            # Temporal consistency on HF bands
            if temporal_consistency_strength > 0 and prev_hf[0] is not None:
                tc = temporal_consistency_strength * t
                hf_combined = torch.cat([lh, hl, hh], dim=1)
                prev_combined = prev_hf[0]
                
                if hf_combined.shape == prev_combined.shape:
                    # Blend current HF with previous for temporal smoothness
                    hf_blended = (1 - tc) * hf_combined + tc * prev_combined
                    c = lh.shape[1]
                    lh = hf_blended[:, :c]
                    hl = hf_blended[:, c:2*c]
                    hh = hf_blended[:, 2*c:]
            
            # Store current HF for next step
            prev_hf[0] = torch.cat([lh, hl, hh], dim=1).detach()
            
            # Reconstruct
            result = self.haar_inverse_2d(ll, lh, hl, hh)
            return result
        
        m = model.clone()
        m.set_model_sampler_post_cfg_function(fdtg_post_cfg_function)
        return (m,)
    


# :: ==========================================================================
# :: ==========================================================================
# ::
# :: SA RF Solver Sampler
# :: 
# :: ==========================================================================
# :: ==========================================================================

class SARFSolverSamplerNode:
    """
    SA-RF-Solver v2: Proper SDE sampler for Rectified Flow models.
    
    The key parameter is ETA:
      0.0 = Deterministic ODE (like Euler/RF-Solver)
      1.0 = Full ancestral SDE (fresh noise each step — best for LTX-2)
    
    The predictor controls how x̂₀ is estimated:
      euler = 1 NFE (matches SA-Solver predictor_order=1)
      rf_solver_2 = 2 NFE (better x̂₀ via second-order correction)
      ab2 = 1 NFE after warmup (reuses velocity history)
    
    Empirically, eta=1.0 + euler matches SA-Solver's best LTX-2 settings.
    """
    
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "eta": ("FLOAT", {
                    "default": 1.0,
                    "min": 0.0,
                    "max": 2.0,
                    "step": 0.05,
                    "tooltip": (
                        "Stochasticity. 0.0 = deterministic ODE, "
                        "1.0 = full ancestral SDE (recommended for LTX-2). "
                        ">1.0 = extra noise (experimental)."
                    ),
                }),
                "s_noise": ("FLOAT", {
                    "default": 1.0,
                    "min": 0.0,
                    "max": 2.0,
                    "step": 0.05,
                    "tooltip": (
                        "Noise multiplier on the stochastic component. "
                        "1.0 = standard. Only matters when eta > 0."
                    ),
                }),
                "predictor": (["euler", "rf_solver_2", "ab2"], {
                    "default": "euler",
                    "tooltip": (
                        "Data prediction method. "
                        "euler: 1 NFE/step (matches SA-Solver optimal). "
                        "rf_solver_2: 2 NFE/step (better x̂₀). "
                        "ab2: 1 NFE/step after warmup (multistep)."
                    ),
                }),
                "sde_start": ("FLOAT", {
                    "default": 0.0,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.05,
                    "tooltip": (
                        "Normalized sigma below which SDE is active. "
                        "0.0 = SDE from the start."
                    ),
                }),
                "sde_end": ("FLOAT", {
                    "default": 1.0,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.05,
                    "tooltip": (
                        "Normalized sigma above which SDE is active. "
                        "1.0 = SDE until the end."
                    ),
                }),
            },
        }
    
    RETURN_TYPES = ("SAMPLER",)
    RETURN_NAMES = ("sampler",)
    FUNCTION = "get_sampler"
    CATEGORY = "ZLD/sampling/solvers"
    
    DESCRIPTION = (
        "SA-RF-Solver v2: SDE sampler for Rectified Flow models (LTX-2, Flux, "
        "SD3, Wan, HunyuanVideo). DDIM-eta for RF's linear schedule. "
    )
    
    def get_sampler(self, eta, s_noise, predictor, sde_start, sde_end):
        sampler = comfy.samplers.KSAMPLER(
            sa_rf_sample,
            extra_options={
                "eta": eta,
                "s_noise": s_noise,
                "predictor": predictor,
                "sde_start": sde_start,
                "sde_end": sde_end,
            },
        )
        return (sampler,)



# :: ==========================================================================
# :: ==========================================================================
# ::
# :: RF Solver Sampler
# :: 
# :: ==========================================================================
# :: ==========================================================================
class RFSolverSamplerNode:
    """
    RF-Solver: Pure deterministic ODE sampler for rectified flow models.
    
    Use this when you need deterministic output (reproducibility, inversion).
    For best generation quality on LTX-2, use SA-RF-Solver with eta=1.0.
    """
    
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "order": ("INT", {
                    "default": 2,
                    "min": 1,
                    "max": 2,
                    "step": 1,
                    "tooltip": (
                        "1 = Euler (1 NFE/step). "
                        "2 = RF-Solver-2 data prediction averaging (2 NFE/step)."
                    ),
                }),
            },
        }
    
    RETURN_TYPES = ("SAMPLER",)
    RETURN_NAMES = ("sampler",)
    FUNCTION = "get_sampler"
    CATEGORY = "ZLD/sampling/solvers"
    
    DESCRIPTION = (
        "RF-Solver: Deterministic ODE sampler for rectified flow models. "
    )
    
    def get_sampler(self, order):
        predictor = "euler" if order == 1 else "rf_solver_2"
        sampler = comfy.samplers.KSAMPLER(
            sa_rf_sample,
            extra_options={
                "eta": 0.0,
                "s_noise": 1.0,
                "predictor": predictor,
                "sde_start": 0.0,
                "sde_end": 1.0,
            },
        )
        return (sampler,)



# :: ==========================================================================
# :: ==========================================================================
# ::
# :: LTXVImgToVideoInplaceNoCrop
# :: 
# :: ==========================================================================
# :: ==========================================================================
"""
LTXVImgToVideoInplace — No-Crop variant (classic API)
 
Drop-in replacement that resizes the input image to the target latent
dimensions WITHOUT center-cropping.  The only change from the stock node
is  "center" → "disabled"  in the common_upscale call, which forces a
direct resize (stretch-to-fit) instead of cover-then-crop.
"""
 
import torch
import comfy.utils
 
 
class LTXVImgToVideoInplaceNoCrop:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "vae": ("VAE",),
                "image": ("IMAGE",),
                "latent": ("LATENT",),
                "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01}),
            },
            "optional": {
                "bypass": ("BOOLEAN", {"default": False, "tooltip": "Bypass the conditioning."}),
            },
        }
 
    RETURN_TYPES = ("LATENT",)
    FUNCTION = "execute"
    CATEGORY = "conditioning/video_models"
 
    def execute(self, vae, image, latent, strength, bypass=False):
        if bypass:
            return (latent,)
 
        samples = latent["samples"]
        _, height_scale_factor, width_scale_factor = (
            vae.downscale_index_formula
        )
 
        batch, _, latent_frames, latent_height, latent_width = samples.shape
        width = latent_width * width_scale_factor
        height = latent_height * height_scale_factor
 
        if image.shape[1] != height or image.shape[2] != width:
            # ===== THE FIX =====
            # "disabled" = direct resize to exact target dims, no crop.
            # Stock node uses "center" which scales-to-cover then center-crops.
            pixels = comfy.utils.common_upscale(
                image.movedim(-1, 1),
                width,
                height,
                "bilinear",
                "disabled",      # was "center"
            ).movedim(1, -1)
        else:
            pixels = image
 
        encode_pixels = pixels[:, :, :, :3]
        t = vae.encode(encode_pixels)
 
        samples[:, :, :t.shape[2]] = t
 
        conditioning_latent_frames_mask = torch.ones(
            (batch, 1, latent_frames, 1, 1),
            dtype=torch.float32,
            device=samples.device,
        )
        conditioning_latent_frames_mask[:, :, :t.shape[2]] = 1.0 - strength
 
        return ({"samples": samples, "noise_mask": conditioning_latent_frames_mask},)





# :: ==========================================================================
# :: ==========================================================================
# ::
# :: H3 Dual-Clock SA-RF-Solver
# :: 
# :: ==========================================================================
# :: ==========================================================================

class H3DualClockSolverNode:
    """
    SA-RF-Solver with explicit H3 dual-clock support.
    
    MiniMax H3 denoises video and audio in a single packed latent but on
    two different flow schedules (video shift=12, audio shift=3).
    
    On ComfyUI ≥0.30.0 with ModelSamplingAV, the standard SA-RF-Solver
    already works because the audio latent is carried at a rescaled sigma.
    This node provides explicit dual-clock control for older ComfyUI builds
    or when you want direct control over the per-modality schedules.
    
    When connected to an H3 model on modern ComfyUI, it operates as a
    standard SA-RF-Solver (the model handles rescaling internally).
    """
    
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "eta": ("FLOAT", {
                    "default": 1.0,
                    "min": 0.0,
                    "max": 2.0,
                    "step": 0.05,
                    "tooltip": (
                        "Stochasticity. 0.0 = deterministic ODE, "
                        "1.0 = full ancestral SDE."
                    ),
                }),
                "s_noise": ("FLOAT", {
                    "default": 1.0,
                    "min": 0.0,
                    "max": 2.0,
                    "step": 0.05,
                }),
                "predictor": (["euler", "rf_solver_2", "ab2"], {
                    "default": "euler",
                    "tooltip": (
                        "Data prediction method. H3 default: euler."
                    ),
                }),
            },
        }
    
    RETURN_TYPES = ("SAMPLER",)
    RETURN_NAMES = ("sampler",)
    FUNCTION = "get_sampler"
    CATEGORY = "ZLD/sampling/solvers"
    
    DESCRIPTION = (
        "SA-RF-Solver for MiniMax H3. On modern ComfyUI (≥0.30.0), "
        "the dual-clock schedule is handled by ModelSamplingAV and this "
        "operates as a standard SA-RF-Solver. Provides H3-tuned defaults."
    )
    
    def get_sampler(self, eta, s_noise, predictor):
        sampler = comfy.samplers.KSAMPLER(
            sa_rf_sample,
            extra_options={
                "eta": eta,
                "s_noise": s_noise,
                "predictor": predictor,
                "sde_start": 0.0,
                "sde_end": 1.0,
            },
        )
        return (sampler,)



# :: ==========================================================================
# :: ==========================================================================
# ::
# :: H3 Frequency-Decomposed Temporal Guidance
# :: 
# :: ==========================================================================
# :: ==========================================================================

class H3FreqDecompTemporalGuidance:
    """
    Frequency-Decomposed Temporal Guidance adapted for MiniMax H3.
    
    H3 packs video and audio latents into a single tensor. This node
    applies wavelet-based frequency decomposition ONLY to the video
    portion of the latent (first 24 channels of the video slice),
    leaving the audio latent untouched.
    
    The video latent shape is [B, C_video, T, H, W] where C_video=24.
    The audio latent is packed alongside but on a different dimensional
    axis and is handled by ComfyUI's ModelSamplingAV internally.
    """
    
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "model": ("MODEL",),
                "hf_guidance_scale": ("FLOAT", {
                    "default": 1.3, "min": 0.0, "max": 5.0, "step": 0.05,
                    "tooltip": "HF sub-band multiplier. Lower than LTX2 default (1.5) — H3 is more sensitive."
                }),
                "temporal_consistency_strength": ("FLOAT", {
                    "default": 0.2, "min": 0.0, "max": 1.0, "step": 0.05,
                    "tooltip": "Temporal smoothing on HF bands. H3 already has strong temporal coherence; keep low."
                }),
                "start_sigma": ("FLOAT", {
                    "default": 0.9, "min": 0.0, "max": 1.0, "step": 0.01
                }),
                "end_sigma": ("FLOAT", {
                    "default": 0.1, "min": 0.0, "max": 1.0, "step": 0.01
                }),
            }
        }
    
    RETURN_TYPES = ("MODEL",)
    FUNCTION = "apply_guider"
    CATEGORY = "ZLD/sampling/guiders"
    
    DESCRIPTION = (
        "Frequency-Decomposed Temporal Guidance for H3. Applies wavelet "
        "decomposition to the video portion of H3's packed latent only, "
        "preserving audio integrity."
    )
    
    def haar_wavelet_2d(self, x):
        """Haar wavelet on spatial dims. Works on any channel count."""
        ll = (x[..., 0::2, 0::2] + x[..., 0::2, 1::2] + 
              x[..., 1::2, 0::2] + x[..., 1::2, 1::2]) / 4
        lh = (x[..., 0::2, 0::2] + x[..., 0::2, 1::2] - 
              x[..., 1::2, 0::2] - x[..., 1::2, 1::2]) / 4
        hl = (x[..., 0::2, 0::2] - x[..., 0::2, 1::2] + 
              x[..., 1::2, 0::2] - x[..., 1::2, 1::2]) / 4
        hh = (x[..., 0::2, 0::2] - x[..., 0::2, 1::2] - 
              x[..., 1::2, 0::2] + x[..., 1::2, 1::2]) / 4
        return ll, lh, hl, hh
    
    def haar_inverse_2d(self, ll, lh, hl, hh):
        """Inverse Haar wavelet."""
        B = ll.shape[0]
        C = ll.shape[1]
        T = ll.shape[2] if ll.dim() == 5 else 1
        H, W = ll.shape[-2] * 2, ll.shape[-1] * 2
        
        if ll.dim() == 5:
            out = torch.zeros(B, C, T, H, W, device=ll.device, dtype=ll.dtype)
        else:
            out = torch.zeros(B, C, H, W, device=ll.device, dtype=ll.dtype)
        
        out[..., 0::2, 0::2] = ll + lh + hl + hh
        out[..., 0::2, 1::2] = ll + lh - hl - hh
        out[..., 1::2, 0::2] = ll - lh + hl - hh
        out[..., 1::2, 1::2] = ll - lh - hl + hh
        return out
    
    def apply_guider(self, model, hf_guidance_scale, temporal_consistency_strength,
              start_sigma, end_sigma):
        
        prev_hf = [None]
        
        def fdtg_post_cfg_function(args):
            # Inside the sampler H3's AV latent arrives packed as [B, 1, N]
            # (video then audio, flattened). Unpack it, filter only the video
            # part, and pack it back. Without this the node never ran on H3.
            from .guidance_utils import split, join
            packed = args["denoised"]
            shapes = getattr(args.get("model", None), "latent_shapes", None)
            parts = split(packed, shapes)
            if len(parts) > 1 or parts[0] is not packed:
                args = dict(args)
                args["denoised"] = parts[0]
                parts = list(parts)
                parts[0] = _fdtg_video(args)
                return join(parts, packed, shapes)
            return _fdtg_video(args)
        
        def _fdtg_video(args):
            denoised = args["denoised"]
            sigma = args["sigma"]
            
            s = sigma[0].item() if sigma.dim() > 0 else sigma.item()
            if s > start_sigma or s < end_sigma:
                return denoised
            
            t = (s - end_sigma) / (start_sigma - end_sigma + 1e-8)
            
            # H3 safety: only process spatial dims if they exist and are even
            if denoised.dim() < 4:
                return denoised
            if denoised.shape[-1] < 2 or denoised.shape[-2] < 2:
                return denoised
            
            # Ensure even spatial dims for Haar
            H, W = denoised.shape[-2], denoised.shape[-1]
            h_even = H - (H % 2)
            w_even = W - (W % 2)
            
            if h_even < 2 or w_even < 2:
                return denoised
            
            work = denoised[..., :h_even, :w_even]
            
            ll, lh, hl, hh = self.haar_wavelet_2d(work)
            
            current_hf_scale = 1.0 + (hf_guidance_scale - 1.0) * t
            lh = lh * current_hf_scale
            hl = hl * current_hf_scale
            hh = hh * current_hf_scale
            
            if temporal_consistency_strength > 0 and prev_hf[0] is not None:
                tc = temporal_consistency_strength * t
                hf_combined = torch.cat([lh, hl, hh], dim=1)
                prev_combined = prev_hf[0]
                
                if hf_combined.shape == prev_combined.shape:
                    hf_blended = (1 - tc) * hf_combined + tc * prev_combined
                    c = lh.shape[1]
                    lh = hf_blended[:, :c]
                    hl = hf_blended[:, c:2*c]
                    hh = hf_blended[:, 2*c:]
            
            prev_hf[0] = torch.cat([lh, hl, hh], dim=1).detach()
            
            result = denoised.clone()
            result[..., :h_even, :w_even] = self.haar_inverse_2d(ll, lh, hl, hh)
            return result
        
        m = model.clone()
        m.set_model_sampler_post_cfg_function(fdtg_post_cfg_function)
        return (m,)



# :: ==========================================================================
# :: ==========================================================================
# ::
# :: H3 Architecture Info
# :: 
# :: ==========================================================================
# :: ==========================================================================

class H3ArchitectureInfo:
    """
    Diagnostic node: detects whether the connected model is MiniMax H3
    and reports architecture details (block count, hidden dim, arch type).
    
    Useful for verifying that EMAG/EMASync hooks will target the right layers.
    """
    
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
            },
        }
    
    RETURN_TYPES = ("MODEL", "STRING",)
    RETURN_NAMES = ("model", "arch_info",)
    FUNCTION = "detect"
    CATEGORY = "ZLD/utils"
    
    DESCRIPTION = (
        "Detects model architecture (H3, DiT, UNet) and reports block count, "
        "hidden dim, and which EMAG layers would be selected."
    )
    
    def detect(self, model):
        from .h3 import get_transformer_blocks, select_layers_adaptive
        
        blocks, arch = get_transformer_blocks(model)
        n_blocks = len(blocks) if blocks is not None else 0
        layers = select_layers_adaptive(n_blocks, arch) if n_blocks > 0 else []
        
        is_h3 = is_h3_model(model)
        
        info_lines = [
            f"Architecture: {arch.upper()}",
            f"Is H3: {is_h3}",
            f"Blocks: {n_blocks}",
            f"EMAG target layers: {layers}",
        ]
        
        if is_h3:
            info_lines.extend([
                f"Hidden dim: {H3_NUM_BLOCKS} blocks × 5376 hidden",
                f"Attention heads: 56",
                f"Video shift: {H3_VIDEO_SHIFT}, Audio shift: {H3_AUDIO_SHIFT}",
                f"Video VAE channels: 24, Audio VAE channels: 32",
            ])
        
        info = "\n".join(info_lines)
        print(f"[ZLD ArchInfo] {info}")
        
        return (model, info,)



# :: ==========================================================================
# :: ==========================================================================
# ::
# :: H3 Split Detail Sampler
# :: 
# :: ==========================================================================
# :: ==========================================================================

class H3SplitDetailSampler:
    """
    Shared-trajectory face detailer for MiniMax H3. The face is refined
    inside the generation instead of after it.

    Stage 1 runs the full frame down to split_sigma. The x0 prediction there
    is decoded and tracked with SAM3, a smoothed fixed-size crop is zoomed to
    the full canvas, re-encoded and re-noised, and the face branch and full
    frame then finish in lockstep (face x0 synced back into the full frame
    every sync_every steps). Both are decoded and composited at the end.

    Needs a ComfyUI build with native H3 (comfy_extras/nodes_minimax_h3.py)
    and native SAM3 (comfy_extras/nodes_sam3.py).
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "noise": ("NOISE",),
                "guider": ("GUIDER",),
                "sampler": ("SAMPLER",),
                "sigmas": ("SIGMAS",),
                "latent_image": ("LATENT", {"tooltip": "H3 AV latent (Empty MiniMax H3 AV Latent / H3 Image to Video)."}),
                "vae": ("VAE", {"tooltip": "MiniMax H3 video VAE."}),
                "sam3_model": ("MODEL", {"tooltip": "SAM3 model (load with the SAM3 checkpoint loader)."}),
                "sam3_conditioning": ("CONDITIONING", {"tooltip": "SAM3 text prompt, e.g. CLIPTextEncode('face') with the SAM3 clip."}),
                "split_sigma": ("FLOAT", {"default": 0.25, "min": 0.01, "max": 0.99, "step": 0.005,
                                          "tooltip": "Sigma where the face branch splits off. Stage 1 runs down to the first sigma <= this. On short schedules with no sigma between this and 0, it splits at the last nonzero sigma."}),
                "crop_padding": ("FLOAT", {"default": 1.6, "min": 1.0, "max": 4.0, "step": 0.05,
                                           "tooltip": "Crop size relative to the face bbox (95th percentile over the clip)."}),
                "min_crop_frac": ("FLOAT", {"default": 0.18, "min": 0.05, "max": 1.0, "step": 0.01,
                                            "tooltip": "Smallest crop width as a fraction of frame width (caps the zoom)."}),
                "track_smoothing": ("FLOAT", {"default": 6.0, "min": 0.0, "max": 48.0, "step": 0.5,
                                              "tooltip": "Gaussian sigma (frames) on the crop centre path."}),
                "sync_every": ("INT", {"default": 4, "min": 0, "max": 100,
                                       "tooltip": "Push the face branch's x0 into the full branch every N steps (0 = independent branches)."}),
                "sync_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05}),
                "share_audio": ("BOOLEAN", {"default": True, "tooltip": "Copy the full branch's audio state into the face branch at every sync."}),
                "mask_grow": ("INT", {"default": 12, "min": 0, "max": 256, "tooltip": "Composite mask dilation in pixels."}),
                "mask_feather": ("INT", {"default": 24, "min": 0, "max": 256, "tooltip": "Composite mask feather in pixels."}),
                "retrack_final": ("BOOLEAN", {"default": True, "tooltip": "Re-run SAM3 on the finished full frame for the composite mask."}),
                "color_match": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05}),
                "sam3_threshold": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01}),
                "object_index": ("INT", {"default": -1, "min": -1, "max": 63, "tooltip": "-1 = largest tracked object."}),
            },
            "optional": {
                "face_positive": ("CONDITIONING", {"tooltip": "Optional prompt/refs for the face branch. Default: main positive minus keyframe guides."}),
                "face_mask": ("MASK", {"tooltip": "Optional mask override; skips SAM3 at the split."}),
            },
        }

    RETURN_TYPES = ("LATENT", "LATENT", "IMAGE", "IMAGE", "MASK", "STRING")
    RETURN_NAMES = ("latent", "face_latent", "images", "face_images", "composite_mask", "crop_info")
    FUNCTION = "sample"
    CATEGORY = "ZLD/sampling/samplers"
    DESCRIPTION = (
        "Shared-trajectory face detailer for MiniMax H3: stage 1 to split_sigma, "
        "SAM3 on the x0 prediction, then a zoomed face branch and the full frame "
        "finish in lockstep and are stitched."
    )

    def sample(self, **kwargs):
        from .h3_split_detail import h3_split_detail_sample
        return h3_split_detail_sample(**kwargs)



# :: ==========================================================================
# :: ==========================================================================
# ::
# :: H3 Encode To Template
# :: 
# :: ==========================================================================
# :: ==========================================================================

class H3EncodeToTemplate:
    """
    V2V init for MiniMax H3. Snaps the input video to H3's 17k+5 frame grid
    (1,4,4,4,4 pixel frames per latent), resizes it to the template's
    resolution, and returns a proper NestedTensor AV latent, optionally with
    real audio encoded into the audio slot. Feed it to SplitSigmas-style
    partial denoising.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "pixels": ("IMAGE",),
                "vae": ("VAE", {"tooltip": "MiniMax H3 video VAE."}),
                "template_latent": ("LATENT", {"tooltip": "Output of Empty MiniMax H3 AV Latent / H3 Image to Video; sets size and length."}),
                "pad_mode": (["reflect", "repeat"],),
            },
            "optional": {
                "audio": ("AUDIO",),
                "audio_vae": ("VAE", {"tooltip": "MiniMax H3 audio VAE, to put the real soundtrack in the audio slot."}),
            },
        }

    RETURN_TYPES = ("LATENT", "INT")
    RETURN_NAMES = ("latent", "source_frames")
    FUNCTION = "encode"
    CATEGORY = "ZLD/latent"
    DESCRIPTION = (
        "Encode a video into an H3 AV latent on the 17k+5 frame grid "
        "(V2V init for SplitSigmas)."
    )

    def encode(self, **kwargs):
        from .h3_split_detail import h3_encode_to_template
        return h3_encode_to_template(**kwargs)



# :: ==========================================================================
# :: ==========================================================================
# ::
# :: TrajCFG GUIDER
# :: 
# :: ==========================================================================
# :: ==========================================================================

class TrajCFGGuider:
    """
    TrajCFG (arXiv 2610.14153): token-wise CFG scale from how much each latent
    site's guided velocity changed direction over the last steps. No extra
    model calls. Drop-in replacement for CFGGuider.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "positive": ("CONDITIONING",),
                "negative": ("CONDITIONING",),
                "cfg": ("FLOAT", {"default": 5.0, "min": 0.0, "max": 100.0, "step": 0.1, "round": 0.01,
                                  "tooltip": "Base CFG scale (s_base). Used on the first two steps, which seed the velocity history."}),
                "min_scale": ("FLOAT", {"default": 4.0, "min": 0.0, "max": 100.0, "step": 0.1, "round": 0.01,
                                        "tooltip": "Scale for sites whose velocity direction is stable (s_min). Paper, LTX-2.3: 4.0."}),
                "max_scale": ("FLOAT", {"default": 9.0, "min": 0.0, "max": 100.0, "step": 0.1, "round": 0.01,
                                        "tooltip": "Scale for sites whose direction keeps turning (s_max). Paper, LTX-2.3: 9.0."}),
                "rho_lo": ("FLOAT", {"default": 0.90, "min": -1.0, "max": 0.999, "step": 0.005,
                                     "tooltip": "Cosine similarity at which a site reaches max_scale. Paper: 0.90 (LTX-2.3, Wan2.2-14B), 0.95 (most others)."}),
            },
            "optional": {
                "stride2_weight": ("FLOAT", {"default": 0.2, "min": 0.0, "max": 1.0, "step": 0.05,
                                             "tooltip": "Weight of the longer-span (stride-2) feedback, interval-normalised. Paper: 0.2. 0 = adjacent-step feedback only."}),
                "start_step": ("INT", {"default": 2, "min": 2, "max": 1000,
                                       "tooltip": "First step that uses adaptive scales (paper: 2). Earlier steps use cfg."}),
                "log_every": ("INT", {"default": 1, "min": 0, "max": 1000,
                                      "tooltip": "Print scale stats every N steps (0 = quiet)."}),
            },
        }

    RETURN_TYPES = ("GUIDER",)
    FUNCTION = "get_guider"
    CATEGORY = "ZLD/sampling/guiders"
    DESCRIPTION = "TrajCFG: token-wise CFG driven by the denoising trajectory (more guidance where the sampler keeps changing its mind). Same cost as CFG."

    def get_guider(self, model, positive, negative, cfg, min_scale, max_scale, rho_lo,
                   stride2_weight=0.2, start_step=2, log_every=1):
        from .trajcfg import TrajCFGGuiderImpl
        guider = TrajCFGGuiderImpl(model, cfg, min_scale, max_scale, rho_lo,
                                   long_weight=stride2_weight, start_step=start_step, log_every=log_every)
        guider.set_conds(positive, negative)
        guider.set_cfg(cfg)
        return (guider,)



# :: ==========================================================================
# :: ==========================================================================
# ::
# :: MotionCFG TEXT ENCODE + GUIDER
# :: 
# :: ==========================================================================
# :: ==========================================================================

class MotionCFGTextEncode:
    """
    CLIPTextEncode that also finds the token rows of the motion words, for the
    MotionCFG Guider. Use it for the positive prompt.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "clip": ("CLIP",),
                "text": ("STRING", {"multiline": True, "dynamicPrompts": True}),
                "motion_words": ("STRING", {"default": "", "multiline": False,
                                            "tooltip": "Comma-separated action words to sharpen, e.g. 'jumps, spins, crashes'. A stem also matches its forms (jump -> jumps, jumping). Empty = rough built-in verb list."}),
            },
            "optional": {
                "auto_detect": ("BOOLEAN", {"default": True,
                                            "tooltip": "When motion_words is empty, guess motion words from a built-in list of common action verbs and -ing words."}),
            },
        }

    RETURN_TYPES = ("CONDITIONING", "STRING")
    RETURN_NAMES = ("conditioning", "motion_tokens")
    FUNCTION = "encode"
    CATEGORY = "ZLD/conditioning"
    DESCRIPTION = "Encode the positive prompt and tag the motion-word token rows for MotionCFG."

    def encode(self, clip, text, motion_words, auto_detect=True):
        from .motioncfg import find_motion_rows, tag_conditioning
        if clip is None:
            raise RuntimeError("MotionCFG Text Encode: clip input is invalid: None")
        rows, anchor, words, tokens = find_motion_rows(clip, text, motion_words, auto_detect)
        cond = clip.encode_from_tokens_scheduled(tokens)
        cond = tag_conditioning(cond, rows, anchor, words)
        info = f"{len(rows)} rows ({anchor}-anchored) for: {', '.join(words) if words else 'nothing matched'}"
        print(f"[MotionCFG] {info}")
        return (cond, info)


class MotionCFGGuider:
    """
    MotionCFG (arXiv 2603.14073): for the first part of the schedule, steer away
    from a copy of the positive prompt whose motion-word embeddings are noised;
    then plain CFG. Same cost as CFG.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "positive": ("CONDITIONING", {"tooltip": "From MotionCFG Text Encode (carries the motion token rows)."}),
                "negative": ("CONDITIONING",),
                "cfg": ("FLOAT", {"default": 5.0, "min": 0.0, "max": 100.0, "step": 0.1, "round": 0.01,
                                  "tooltip": "Ordinary CFG scale used after the motion window (w_std)."}),
                "motion_scale": ("FLOAT", {"default": 6.0, "min": 0.0, "max": 30.0, "step": 0.1,
                                           "tooltip": "Motion guidance strength w (Eq. 4, anchored on the positive). Paper: 6.0."}),
                "motion_ratio": ("FLOAT", {"default": 0.15, "min": 0.0, "max": 1.0, "step": 0.01,
                                           "tooltip": "Fraction of the steps, from the start, that use motion guidance (tau). Paper: 0.1-0.2."}),
                "noise_sigma": ("FLOAT", {"default": 0.3, "min": 0.0, "max": 5.0, "step": 0.01,
                                          "tooltip": "Size of the noise added to the motion-token embeddings (sigma_c). Paper: 0.1-0.5."}),
            },
            "optional": {
                "noise_mode": (["relative", "absolute"], {"default": "relative",
                                                          "tooltip": "relative: sigma_c times the RMS of the selected embeddings (transfers across text encoders). absolute: sigma_c as is, the paper's units for T5."}),
                "token_rows": ("STRING", {"default": "",
                                          "tooltip": "Optional extra embedding row indices to perturb, e.g. '12, 13'. Added to the rows found by MotionCFG Text Encode."}),
                "seed_offset": ("INT", {"default": 0, "min": 0, "max": 0xffffffff,
                                        "tooltip": "Changes the perturbation noise without changing the sampler seed."}),
            },
        }

    RETURN_TYPES = ("GUIDER",)
    FUNCTION = "get_guider"
    CATEGORY = "ZLD/sampling/guiders"
    DESCRIPTION = "MotionCFG: sharper, bigger motion by guiding away from a motion-noised copy of the prompt in the early steps."

    def get_guider(self, model, positive, negative, cfg, motion_scale, motion_ratio, noise_sigma,
                   noise_mode="relative", token_rows="", seed_offset=0):
        from .motioncfg import MotionCFGGuiderImpl
        guider = MotionCFGGuiderImpl(model, cfg, motion_scale, motion_ratio, noise_sigma,
                                     noise_mode=noise_mode, seed_offset=seed_offset, extra_rows=token_rows)
        guider.set_conds(positive, negative)
        guider.set_cfg(cfg)
        return (guider,)



# :: ==========================================================================
# :: ==========================================================================
# ::
# :: TRAJECTORY PROBE (diagnostic)
# :: 
# :: ==========================================================================
# :: ==========================================================================

class TrajectoryProbe:
    """
    Wraps any guider and records, per step, where the sampler is still revising
    its clean-image estimate (x0 drift), how much the guided velocity turned,
    and the cond/uncond gap. No extra model calls.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"guider": ("GUIDER",)}}

    RETURN_TYPES = ("GUIDER", "ZLD_PROBE")
    RETURN_NAMES = ("guider", "probe")
    FUNCTION = "wrap"
    CATEGORY = "ZLD/utils"
    DESCRIPTION = "Diagnostic: record x0 drift, velocity turning and cond/uncond gap maps during sampling."

    def wrap(self, guider):
        from .trajectory_probe import TrajectoryProbeData, wrap_guider
        probe = TrajectoryProbeData()
        return (wrap_guider(guider, probe), probe)


class TrajectoryProbeView:
    """Turn a probe's recordings into heatmap frames (optionally over the decoded video) and a text report."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "probe": ("ZLD_PROBE",),
                "samples": ("LATENT", {"tooltip": "The sampler output. Only used to make this node run after sampling."}),
                "metric": (["x0_drift", "velocity_angle", "cfg_gap"], {"default": "x0_drift"}),
                "aggregate": (["mean_normalized", "mean", "max", "single_step"], {"default": "mean_normalized",
                              "tooltip": "mean_normalized: each step's map divided by its own mean, then averaged (every step counts equally). mean / max: raw. single_step: the step chosen below."}),
                "step": ("INT", {"default": 5, "min": 0, "max": 1000, "tooltip": "Step to show when aggregate is single_step."}),
                "skip_first": ("INT", {"default": 1, "min": 0, "max": 1000,
                                       "tooltip": "Recorded steps to leave out of the aggregate. The first steps revise everything and swamp the map."}),
                "clip_percentile": ("FLOAT", {"default": 0.99, "min": 0.5, "max": 1.0, "step": 0.005,
                                              "tooltip": "Value mapped to full colour. Lower = more of the frame saturates."}),
            },
            "optional": {
                "images": ("IMAGE", {"tooltip": "Decoded frames to overlay the heatmap on (latent frames are matched to pixel frames)."}),
                "overlay_alpha": ("FLOAT", {"default": 0.55, "min": 0.0, "max": 1.0, "step": 0.05}),
                "upscale": ("INT", {"default": 8, "min": 1, "max": 32, "tooltip": "Nearest-neighbour upscale of the latent-resolution heatmap when no images are given."}),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("heatmap", "report")
    FUNCTION = "view"
    CATEGORY = "ZLD/utils"
    DESCRIPTION = "Render Trajectory Probe maps as heatmap frames or an overlay, plus per-step stats and signal correlations."

    def view(self, probe, samples, metric, aggregate, step, skip_first, clip_percentile,
             images=None, overlay_alpha=0.55, upscale=8):
        from .trajectory_probe import render_probe
        img, report = render_probe(probe, metric, aggregate, step, skip_first, clip_percentile, upscale,
                                   images=images, overlay_alpha=overlay_alpha)
        print(report)
        return (img, report)



# :: ==========================================================================
# :: ==========================================================================
# ::
# :: Reference Loader (SAM3)
# :: 
# :: ==========================================================================
# :: ==========================================================================

_REFERENCE_CONCEPTS = ["auto", "face", "head", "hair", "top / shirt", "jacket / coat", "dress",
                       "trousers / pants", "skirt", "shoes", "hat", "glasses", "bag", "full outfit",
                       "person", "custom"]


class ReferenceLoaderSAM3:
    """
    Load a reference image (a face, a garment, ...) with a hard-coded SAM3 concept
    attached. Downstream nodes (MOSS Split Detail Sampler) read the concept from the
    reference, so they need no text prompt for SAM3. Optionally cuts the subject out
    of its background so Klein's reference shows only the face or garment.
    """

    @classmethod
    def INPUT_TYPES(s):
        try:
            import os
            import folder_paths
            input_dir = folder_paths.get_input_directory()
            files = [f for f in os.listdir(input_dir) if os.path.isfile(os.path.join(input_dir, f))]
            files = folder_paths.filter_files_content_types(files, ["image"])
        except Exception:
            files = []
        return {
            "required": {
                "image": (sorted(files), {"image_upload": True}),
                "concept": (_REFERENCE_CONCEPTS, {"default": "face",
                    "tooltip": "What this reference is. Each entry is a fixed SAM3 phrase. auto asks SAM3 which phrase fits the reference best (needs sam3_model and sam3_clip)."}),
                "custom_concept": ("STRING", {"default": "",
                    "tooltip": "SAM3 phrase to use when concept is custom, e.g. 'red scarf'."}),
                "cutout": ("BOOLEAN", {"default": True,
                    "tooltip": "Cut the subject out of its background (SAM3, or the image's alpha) and crop tight, so Klein's reference shows only the face or garment."}),
                "background": (["white", "grey", "black"], {"default": "white",
                    "tooltip": "Fill behind the cut-out subject."}),
            },
            "optional": {
                "sam3_model": ("MODEL", {"tooltip": "SAM3 model, needed for auto and for SAM3 cutout."}),
                "sam3_clip": ("CLIP", {"tooltip": "SAM3 text encoder."}),
                "image_override": ("IMAGE", {"tooltip": "Use this image instead of the uploaded file."}),
                "threshold": ("FLOAT", {"default": 0.4, "min": 0.05, "max": 0.95, "step": 0.01,
                    "tooltip": "SAM3 detection threshold on the reference."}),
            },
        }

    RETURN_TYPES = ("ZLD_REFERENCE", "IMAGE", "MASK", "STRING")
    RETURN_NAMES = ("reference", "image", "mask", "concept")
    FUNCTION = "load"
    CATEGORY = "ZLD/utils"

    def load(self, image, concept, custom_concept, cutout, background, sam3_model=None, sam3_clip=None,
             image_override=None, threshold=0.4):
        from .moss_split_detail import build_reference
        alpha = None
        if image_override is not None:
            img = image_override
        else:
            import nodes
            img, inv_alpha = nodes.LoadImage().load_image(image)
            if inv_alpha is not None and inv_alpha.shape[-2:] == img.shape[1:3]:
                alpha = 1.0 - inv_alpha[0].float()
        ref, prepared, mask, phrase = build_reference(img, alpha, concept, custom_concept, cutout, background,
                                                      sam3_model, sam3_clip, threshold)
        return (ref, prepared, mask, phrase)

    @classmethod
    def IS_CHANGED(s, image, **kwargs):
        import hashlib
        import folder_paths
        try:
            path = folder_paths.get_annotated_filepath(image)
            m = hashlib.sha256()
            with open(path, "rb") as f:
                m.update(f.read())
            return m.digest().hex()
        except Exception:
            return image

    @classmethod
    def VALIDATE_INPUTS(s, image):
        import folder_paths
        if not folder_paths.exists_annotated_filepath(image):
            return "Invalid image file: {}".format(image)
        return True



# :: ==========================================================================
# :: ==========================================================================
# ::
# :: MOSS Split Detail Sampler
# :: 
# :: ==========================================================================
# :: ==========================================================================

class MOSSSplitDetailSampler:
    """
    MOSS-Image for the first part of the schedule, then MOSS and FLUX.2 Klein
    together. Both share the FLUX.2 latent space, so no decode is needed between
    them. Klein works where SAM3 finds each reference's concept and gets the
    references as reference latents; MOSS keeps the rest of the image.
    """

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "noise": ("NOISE",),
                "moss_guider": ("GUIDER", {"tooltip": "Guider with the MOSS-Image model (e.g. CFGGuider at cfg 1 with the 8-step LoRA)."}),
                "klein_guider": ("GUIDER", {"tooltip": "Guider with the FLUX.2 Klein model and its prompt. The references are added to its conditioning."}),
                "sampler": ("SAMPLER",),
                "sigmas": ("SIGMAS", {"tooltip": "MOSS's full schedule. Stage 2 uses the part below split_sigma."}),
                "latent_image": ("LATENT",),
                "vae": ("VAE", {"tooltip": "The FLUX.2 VAE (shared by MOSS and Klein)."}),
                "sam3_model": ("MODEL",),
                "sam3_clip": ("CLIP",),
                "reference": ("ZLD_REFERENCE",),
                "mode": (["masked_joint", "crop_zoom"], {"default": "masked_joint",
                    "tooltip": "masked_joint: both models on the full frame, Klein inside the mask (best for clothing). crop_zoom: Klein refines a zoomed crop of the first reference's region (best for faces)."}),
                "split_sigma": ("FLOAT", {"default": 0.83, "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "Hand-over point. 0.83 is 4 of 8 steps on MOSS's simple / shift 5 schedule."}),
                "klein_weight": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05,
                    "tooltip": "How much of Klein's result is used inside the mask."}),
                "sync_every": ("INT", {"default": 1, "min": 0, "max": 50,
                    "tooltip": "Blend the two models every N stage-2 steps. 1 = every step. 0 = only at the end."}),
                "mask_grow": ("INT", {"default": 16, "min": 0, "max": 256, "tooltip": "Grow the SAM3 mask by this many pixels."}),
                "mask_feather": ("INT", {"default": 24, "min": 0, "max": 256, "tooltip": "Feather width of the mask edge in pixels."}),
                "redetect_sigma": ("FLOAT", {"default": 0.6, "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "masked_joint: run SAM3 once more when stage 2 reaches this sigma, on a cleaner image. 0 = off."}),
                "sam3_threshold": ("FLOAT", {"default": 0.4, "min": 0.05, "max": 0.95, "step": 0.01}),
                "on_miss": (["moss_only", "whole_frame"], {"default": "moss_only",
                    "tooltip": "If SAM3 finds nothing: finish with MOSS alone, or let Klein take the whole frame."}),
            },
            "optional": {
                "reference_2": ("ZLD_REFERENCE",),
                "reference_3": ("ZLD_REFERENCE",),
                "klein_sigmas": ("SIGMAS", {"tooltip": "Optional own schedule for Klein (e.g. Flux2Scheduler). The part below the split is used, and the models are then merged once at the end instead of in lockstep."}),
                "detail_mask": ("MASK", {"tooltip": "Use this mask instead of SAM3."}),
                "crop_padding": ("FLOAT", {"default": 1.6, "min": 1.0, "max": 4.0, "step": 0.05,
                    "tooltip": "crop_zoom: crop size as a multiple of the region's size."}),
                "min_crop_frac": ("FLOAT", {"default": 0.2, "min": 0.05, "max": 1.0, "step": 0.01,
                    "tooltip": "crop_zoom: smallest crop as a fraction of the frame width (caps the zoom)."}),
                "color_match": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05,
                    "tooltip": "crop_zoom: match the crop's colours to the full frame before pasting."}),
                "ref_megapixels": ("FLOAT", {"default": 1.0, "min": 0.1, "max": 4.0, "step": 0.05,
                    "tooltip": "Size the references are scaled to before encoding for Klein."}),
                "add_references": ("BOOLEAN", {"default": True,
                    "tooltip": "Add the references to Klein's conditioning as reference latents. Turn off if you already wired ReferenceLatent nodes yourself."}),
            },
        }

    RETURN_TYPES = ("LATENT", "LATENT", "IMAGE", "IMAGE", "MASK", "STRING")
    RETURN_NAMES = ("latent", "klein_latent", "image", "klein_image", "mask", "info")
    FUNCTION = "sample"
    CATEGORY = "ZLD/sampling/samplers"

    def sample(self, noise, moss_guider, klein_guider, sampler, sigmas, latent_image, vae, sam3_model, sam3_clip,
               reference, mode, split_sigma, klein_weight, sync_every, mask_grow, mask_feather, redetect_sigma,
               sam3_threshold, on_miss, reference_2=None, reference_3=None, klein_sigmas=None, detail_mask=None,
               crop_padding=1.6, min_crop_frac=0.2, color_match=0.5, ref_megapixels=1.0, add_references=True):
        from .moss_split_detail import moss_split_detail_sample
        return moss_split_detail_sample(
            noise, moss_guider, klein_guider, sampler, sigmas, latent_image, vae, sam3_model, sam3_clip,
            [reference, reference_2, reference_3], mode, split_sigma, klein_weight, sync_every, mask_grow,
            mask_feather, redetect_sigma, crop_padding, min_crop_frac, color_match, sam3_threshold, on_miss,
            ref_megapixels, add_references, klein_sigmas=klein_sigmas, detail_mask=detail_mask)



# :: ==========================================================================
# :: ==========================================================================
# ::
# :: Node Registration
# :: 
# :: ==========================================================================
# :: ==========================================================================

NODE_CLASS_MAPPINGS = {
    # Guiders (architecture-agnostic, now H3-aware)
    "EMAGGuider": EMAGGuider,
    "EMASyncGuider": EMASyncGuider,
    "TrajCFGGuider": TrajCFGGuider,
    "MotionCFGGuider": MotionCFGGuider,
    "MotionCFGTextEncode": MotionCFGTextEncode,
    "TrajectoryProbe": TrajectoryProbe,
    "TrajectoryProbeView": TrajectoryProbeView,
    # LTX2-specific
    "LTX2ScheduledEnhanceVideo": LTX2ScheduledEnhanceVideo,
    "FreqDecompTemporalGuidance": FreqDecompTemporalGuidance,
    # Solvers (architecture-agnostic)
    "SARFSolverSampler": SARFSolverSamplerNode,
    "RFSolverSampler": RFSolverSamplerNode,
    # LTX2 utility
    "LTXVImgToVideoInplaceNoCrop": LTXVImgToVideoInplaceNoCrop,
    # H3-specific
    "H3DualClockSolver": H3DualClockSolverNode,
    "H3FreqDecompTemporalGuidance": H3FreqDecompTemporalGuidance,
    "H3ArchitectureInfo": H3ArchitectureInfo,
    "H3SplitDetailSampler": H3SplitDetailSampler,
    "H3EncodeToTemplate": H3EncodeToTemplate,
    "H3ScheduledEnhanceVideo": H3ScheduledEnhanceVideo,
    # MOSS-Image / FLUX.2 Klein
    "ReferenceLoaderSAM3": ReferenceLoaderSAM3,
    "MOSSSplitDetailSampler": MOSSSplitDetailSampler,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "EMAGGuider": "EMAG Guider",
    "EMASyncGuider": "EMAG + SyncCFG Hybrid Guider",
    "TrajCFGGuider": "TrajCFG Guider",
    "MotionCFGGuider": "MotionCFG Guider",
    "MotionCFGTextEncode": "MotionCFG Text Encode",
    "TrajectoryProbe": "Trajectory Probe",
    "TrajectoryProbeView": "Trajectory Probe View",
    "LTX2ScheduledEnhanceVideo": "LTX-2 Scheduled Enhance-A-Video",
    "FreqDecompTemporalGuidance": "Frequency-Decomposed Temporal Guidance",
    "SARFSolverSampler": "SA-RF-Solver Sampler",
    "RFSolverSampler": "RF-Solver Sampler",
    "LTXVImgToVideoInplaceNoCrop": "LTXV Img2Vid Inplace (No Crop)",
    "H3DualClockSolver": "H3 Dual-Clock SA-RF-Solver",
    "H3FreqDecompTemporalGuidance": "H3 Freq-Decomp Temporal Guidance",
    "H3ArchitectureInfo": "H3 Architecture Info",
    "H3SplitDetailSampler": "H3 Split Detail Sampler (SAM3 Face)",
    "H3EncodeToTemplate": "H3 Encode To Template (V2V Init)",
    "H3ScheduledEnhanceVideo": "H3 Scheduled Enhance-A-Video",
    "ReferenceLoaderSAM3": "Reference Loader (SAM3)",
    "MOSSSplitDetailSampler": "MOSS Split Detail Sampler (MOSS + Klein)",
}
