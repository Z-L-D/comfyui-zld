# node.py

import json
import math
import os

import torch
import torch.nn.functional as F
import comfy.samplers
import comfy.utils

from .emag import EMAGGuiderImpl
from .runlog import tag_input as _log_tag_input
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
                "mode": (["EMAG_ONLY", "SYNCCFG_ONLY", "HYBRID", "JRR"], {
                    "default": "HYBRID",
                    "tooltip": "Guidance mode: EMAG_ONLY (original), SYNCCFG_ONLY (alignment-focused), HYBRID (both), JRR (Joint Residual Reweighting, arXiv 2606.25672: needs audio_positive = condition A and video_positive = condition B; 4 model calls per guided step)"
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
                "jrr_g_a": ("FLOAT", {"default": 2.0, "min": -5.0, "max": 20.0, "step": 0.05,
                    "tooltip": "JRR mode: weight of condition A's main effect (A = audio_positive, e.g. a sound-only or lyrics-only prompt). Ordinary CFG is g = cfg - 1 for all three weights."}),
                "jrr_g_b": ("FLOAT", {"default": 2.0, "min": -5.0, "max": 20.0, "step": 0.05,
                    "tooltip": "JRR mode: weight of condition B's main effect (B = video_positive, e.g. a visual-only or style-only prompt)."}),
                "jrr_g_i": ("FLOAT", {"default": 3.0, "min": -5.0, "max": 20.0, "step": 0.05,
                    "tooltip": "JRR mode: weight of the joint residual, what the model does only when A and B are both present. Raising it strengthens their agreement (sync); paper F5-TTS setting 4.5 with g_a 2, g_b 3."}),
                "jrr_steps_fraction": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "JRR mode: use the 4-branch guidance on this first fraction of the steps, plain CFG after. Paper: 0.25 keeps nearly all the gain at a fifth of the extra cost."}),
                "jrr_emag": ("BOOLEAN", {"default": False,
                    "tooltip": "JRR mode: also apply EMAG to the full branch (one extra perturbed model call per guided step)."}),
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
                   paper_formula=False, fix_schedule=False, clean_uncond=False,
                   jrr_g_a=2.0, jrr_g_b=2.0, jrr_g_i=3.0, jrr_steps_fraction=1.0, jrr_emag=False):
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
            jrr_g_a=jrr_g_a, jrr_g_b=jrr_g_b, jrr_g_i=jrr_g_i,
            jrr_steps_fraction=jrr_steps_fraction, jrr_emag=jrr_emag,
        )
        if mode == "JRR" and audio_positive is not None and video_positive is not None:
            separate_audio_video_cond = True
        
        # Set conditionings
        guider.set_conds(positive, negative)
        
        # Store separate conditionings if provided
        if separate_audio_video_cond and audio_positive is not None and video_positive is not None:
            guider.audio_positive = audio_positive
            guider.video_positive = video_positive
            # register them as guider conds so ComfyUI converts/processes them
            # (calc_cond_batch needs processed conds with model_conds)
            guider.inner_set_conds({"audio_positive": audio_positive, "video_positive": video_positive})
        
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
                "crop_noise": (["fresh", "splat"], {"default": "fresh",
                    "tooltip": "The face branch's starting noise. fresh: new random noise (original behaviour). splat: the full frame's own noise inside the crop, upsampled with integral noise (Splat Resample) so it stays white at the right strength and both branches share the same noise structure."}),
                "noise_share": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05,
                    "tooltip": "crop_noise splat: fraction of the noise variance taken from the full frame; the rest is fresh. 1 = fully shared, 0 = same as fresh."}),
                "crop_source": (["vae", "latent_ewa"], {"default": "vae",
                    "tooltip": "How the face branch's clean image is made. vae: decode, crop, bicubic zoom, re-encode (original). latent_ewa: crop and zoom the latent directly with an EWA Gaussian filter; skips the VAE round trip but is softer."}),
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
                "crop_noise": (["fresh", "splat"], {"default": "fresh",
                    "tooltip": "crop_zoom: the crop branch's starting noise. fresh: new random noise (original behaviour). splat: the full frame's own noise inside the crop, upsampled with integral noise (Splat Resample) so it stays white at the right strength and both branches share the same noise structure."}),
                "noise_share": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05,
                    "tooltip": "crop_noise splat: fraction of the noise variance taken from the full frame; the rest is fresh. 1 = fully shared, 0 = same as fresh."}),
                "crop_source": (["vae", "latent_ewa"], {"default": "vae",
                    "tooltip": "How the crop's clean image is made. vae: decode, crop, bicubic zoom, re-encode (original). latent_ewa: crop and zoom the latent directly with an EWA Gaussian filter; skips the VAE round trip but is softer."}),
            },
        }

    RETURN_TYPES = ("LATENT", "LATENT", "IMAGE", "IMAGE", "MASK", "STRING")
    RETURN_NAMES = ("latent", "klein_latent", "image", "klein_image", "mask", "info")
    FUNCTION = "sample"
    CATEGORY = "ZLD/sampling/samplers"

    def sample(self, noise, moss_guider, klein_guider, sampler, sigmas, latent_image, vae, sam3_model, sam3_clip,
               reference, mode, split_sigma, klein_weight, sync_every, mask_grow, mask_feather, redetect_sigma,
               sam3_threshold, on_miss, reference_2=None, reference_3=None, klein_sigmas=None, detail_mask=None,
               crop_padding=1.6, min_crop_frac=0.2, color_match=0.5, ref_megapixels=1.0, add_references=True,
               crop_noise="fresh", noise_share=1.0, crop_source="vae"):
        from .moss_split_detail import moss_split_detail_sample
        return moss_split_detail_sample(
            noise, moss_guider, klein_guider, sampler, sigmas, latent_image, vae, sam3_model, sam3_clip,
            [reference, reference_2, reference_3], mode, split_sigma, klein_weight, sync_every, mask_grow,
            mask_feather, redetect_sigma, crop_padding, min_crop_frac, color_match, sam3_threshold, on_miss,
            ref_megapixels, add_references, klein_sigmas=klein_sigmas, detail_mask=detail_mask,
            crop_noise=crop_noise, noise_share=noise_share, crop_source=crop_source)





# :: ==========================================================================
# :: ==========================================================================
# ::
# :: Temperature Sampler (TSR + VCTS)
# ::
# :: ==========================================================================
# :: ==========================================================================

def _pct(default, tip):
    return ("FLOAT", {"default": default, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": tip})


class TemperatureSampler:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "sampler": ("SAMPLER", {"tooltip": "Any sampler (KSamplerSelect, SA-RF-Solver, ...). It is wrapped, not replaced."}),
            "mode": (["TSR", "VCTS", "TSR + VCTS"], {"default": "TSR",
                "tooltip": "TSR rescales the noise prediction by a sigma-dependent factor (arXiv 2510.01184). VCTS samples the early steps at a lower temperature by moving the model's input point (arXiv 2607.10853). Both cost no extra model calls."}),
            "tsr_k": ("FLOAT", {"default": 0.93, "min": 0.5, "max": 1.5, "step": 0.005,
                "tooltip": "TSR temperature k. Below 1 lowers the temperature: crisper, cleaner detail, less noise texture. Above 1 adds variety and grain. 1.0 = off. Paper: 0.93 for SD3 / FLUX."}),
            "tsr_sigma_p": ("FLOAT", {"default": 3.0, "min": 0.05, "max": 20.0, "step": 0.05,
                "tooltip": "TSR sigma (s in the paper): how far into the low-noise end the rescale reaches. Higher keeps the effect alive into the late detail steps; lower confines it to the early, high-noise steps."}),
            "vcts_gamma": ("FLOAT", {"default": 0.78, "min": 0.3, "max": 1.5, "step": 0.01,
                "tooltip": "VCTS temperature gamma. Below 1 makes early structure more decisive (fewer muddled or duplicated layouts); too low flattens variety. 1.0 = off. Paper: 0.78 SD3.5, 0.94 SDXL."}),
            "vcts_until": _pct(0.33, "VCTS is applied on this first fraction of the steps (paper: the early third)."),
            "start_percent": _pct(0.0, "TSR starts at this fraction of the steps."),
            "end_percent": _pct(1.0, "TSR stops after this fraction of the steps."),
        }}

    RETURN_TYPES = ("SAMPLER",)
    FUNCTION = "get"
    CATEGORY = "ZLD/sampling/samplers"
    DESCRIPTION = "Temporal Score Rescaling + variance-corrective temperature sampling as a wrapper around any sampler (no extra model calls)."

    def get(self, sampler, mode, tsr_k, tsr_sigma_p, vcts_gamma, vcts_until, start_percent, end_percent):
        from .sampler_wrappers import TemperatureSampler as Impl
        return (Impl(sampler, mode, tsr_k, tsr_sigma_p, vcts_gamma, vcts_until, start_percent, end_percent),)


# :: ==========================================================================
# :: ==========================================================================
# ::
# :: DiFA Sampler
# ::
# :: ==========================================================================
# :: ==========================================================================

class DiFASampler:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "sampler": ("SAMPLER",),
            "omega": ("FLOAT", {"default": 0.7, "min": 0.0, "max": 3.0, "step": 0.05,
                "tooltip": "Strength of the refinement (paper 0.7). Higher sharpens and adds detail the history agrees is missing; too high gives crunchy, over-defined texture. 0 = off."}),
            "history": ("INT", {"default": 3, "min": 1, "max": 8,
                "tooltip": "How many earlier x0 predictions form the consensus (paper K = 3). More is smoother and steadier, fewer reacts faster."}),
            "tau": ("FLOAT", {"default": 4.0, "min": 0.0, "max": 20.0, "step": 0.1,
                "tooltip": "How strongly the consensus favours history entries that agree with the current prediction (softmax temperature on their similarity)."}),
            "mu": ("FLOAT", {"default": 0.3, "min": 0.0, "max": 2.0, "step": 0.05,
                "tooltip": "Penalty on history entries from far-away noise levels (per unit of log-SNR). Higher trusts only the most recent steps."}),
            "snr_lo": ("FLOAT", {"default": -2.5, "min": -20.0, "max": 10.0, "step": 0.1,
                "tooltip": "Off below this log-SNR, i.e. on the noisiest steps where x0 is mostly guesswork. log-SNR = 2 log((1-sigma)/sigma); -2.5 is about sigma 0.78."}),
            "start_percent": _pct(0.0, "First fraction of the steps where DiFA may run."),
            "end_percent": _pct(1.0, "Last fraction of the steps where DiFA may run."),
        }}

    RETURN_TYPES = ("SAMPLER",)
    FUNCTION = "get"
    CATEGORY = "ZLD/sampling/samplers"
    DESCRIPTION = "DiFA: refines each x0 prediction with the part that the recent predictions agree on but the current one is missing (training-free, no extra model calls)."

    def get(self, sampler, omega, history, tau, mu, snr_lo, start_percent, end_percent):
        from .sampler_wrappers import DiFASampler as Impl
        return (Impl(sampler, omega, history, tau, mu, snr_lo, start_percent, end_percent),)


# :: ==========================================================================
# :: ==========================================================================
# ::
# :: Noise Shaping Sampler (Seed Shaping + NLG)
# ::
# :: ==========================================================================
# :: ==========================================================================

class NoiseShapingSampler:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "sampler": ("SAMPLER",),
            "mode": (["seed shaping", "NLG", "seed shaping + NLG"], {"default": "seed shaping",
                "tooltip": "seed shaping: one probe, then the starting noise is rotated toward the prompt (arXiv 2511.07756, 2 model calls). NLG: iteratively pull the noise toward where the conditional and unconditional predictions agree (arXiv 2509.13936, 2 calls per iteration)."}),
            "sigma_probe": ("FLOAT", {"default": 0.9, "min": 0.3, "max": 1.0, "step": 0.01,
                "tooltip": "Noise level the model is probed at (paper: t = 900/1000). Higher reads the prompt's coarse layout, lower its detail."}),
            "shaping_delta": ("FLOAT", {"default": 6.0, "min": 0.0, "max": 40.0, "step": 0.5,
                "tooltip": "Seed-shaping step size, in units of a 16k-dim latent (scaled to yours). Higher commits harder to the prompt's layout (better adherence, less variety); too high shows the prompt direction as a pattern."}),
            "nlg_iterations": ("INT", {"default": 10, "min": 1, "max": 100,
                "tooltip": "NLG iterations. Paper: 20 at cfg 1, 2 at cfg 7.5, 10 for FLUX. More moves the noise further toward prompt-consistent layouts."}),
            "nlg_tau": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 5.0, "step": 0.05,
                "tooltip": "NLG per-iteration step clip (paper 0.5, in units of a 16k-dim latent)."}),
            "nlg_jitter": ("FLOAT", {"default": 0.001, "min": 0.0, "max": 0.1, "step": 0.0005,
                "tooltip": "Small fresh noise added each NLG iteration (paper 0.001) to keep the noise Gaussian-looking."}),
        }}

    RETURN_TYPES = ("SAMPLER",)
    FUNCTION = "get"
    CATEGORY = "ZLD/sampling/samplers"
    DESCRIPTION = "Refines the starting noise with the guider's positive/negative prompts before sampling (prompt-residual seed shaping and Noise-Level Guidance)."

    def get(self, sampler, mode, sigma_probe, shaping_delta, nlg_iterations, nlg_tau, nlg_jitter):
        from .sampler_wrappers import NoiseShapingSampler as Impl
        return (Impl(sampler, mode, sigma_probe, shaping_delta, nlg_iterations, nlg_tau, nlg_jitter),)


# :: ==========================================================================
# :: ==========================================================================
# ::
# :: Seed Pruning Sampler (PSP / TTSnap)
# ::
# :: ==========================================================================
# :: ==========================================================================

class SeedPruningSampler:
    @classmethod
    def INPUT_TYPES(cls):
        from .seed_search import SCHEDULES, SCORERS
        return {"required": {
            "sampler": ("SAMPLER",),
            "candidates": ("INT", {"default": 8, "min": 1, "max": 64,
                "tooltip": "Seeds tried at the start (PSP: 2N). Candidate 0 is the workflow's own noise; the others are seed + offset."}),
            "schedule": (SCHEDULES, {"default": SCHEDULES[0],
                "tooltip": "PSP: prune at 25% and 50% of the steps. TTSnap / DOG-Trim: prune every 20%. LiveSeed: prune at 10% and 20% (use with the attention entropy scorer)."}),
            "keep_ratio": ("FLOAT", {"default": 0.5, "min": 0.1, "max": 0.9, "step": 0.05,
                "tooltip": "Fraction of candidates kept at each prune point."}),
            "scorer": (SCORERS, {"default": SCORERS[0],
                "tooltip": "How candidates are ranked from their x0 prediction. latent detail: no decode, fastest. decoded detail: VAE decode + image sharpness. clip vision reference: decode + CLIP-vision similarity to reference_image. attention entropy (LiveSeed): ranks by the model's own attention entropy in the early steps, with weights fitted by LiveSeed Calibrate Sampler (needs a profile for this model)."}),
        }, "optional": {
            "vae": ("VAE",),
            "clip_vision": ("CLIP_VISION",),
            "reference_image": ("IMAGE",),
            "cache_threshold": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.005,
                "tooltip": "CachedSearch: candidates explore with an EasyCache-style skip (reuse the last model update while the accumulated input change stays under this). 0 = off. Paper: 0.02 on LTX-2."}),
            "commit": ("BOOLEAN", {"default": True,
                "tooltip": "With cache_threshold > 0: re-run the winning candidate from its start at full compute, so caching only affects the search, not the output."}),
            "recycler": ("ZLD_RECYCLER", {"tooltip": "GEARS recycling: pruned candidates are re-noised (and optionally given a repaired prompt) and put back in the pool instead of being dropped."}),
            "liveseed_profile": ("STRING", {"default": "default", "tooltip": "attention entropy (LiveSeed) scorer only: the profile written by LiveSeed Calibrate Sampler on this model."}),
            "query_rows": ("INT", {"default": 256, "min": 16, "max": 65536, "tooltip": "LiveSeed scorer only: query rows per attention call used for the entropy. Keep it equal to the calibration's."}),
            "motion_gate": ("ZLD_MOTION_GATE", {"tooltip": "Motion Floor: video candidates whose x0 barely moves are ranked below every moving one before pruning, whatever the scorer says (The Inactivity Shortcut)."}),
            "custom_scorer": ("ZLD_SCORER", {"tooltip": "A scorer from another node (for example Event Order Verifier). Replaces the scorer chosen above."}),
        }}

    RETURN_TYPES = ("SAMPLER",)
    FUNCTION = "get"
    CATEGORY = "ZLD/sampling/samplers"
    DESCRIPTION = "Test-time seed search with early pruning (Progressive Seed Pruning / TTSnap), with optional cached drafts (CachedSearch) and candidate recycling (GEARS). Cost is about candidates x the first segment, shrinking at each prune."

    def get(self, sampler, candidates, schedule, keep_ratio, scorer, vae=None, clip_vision=None, reference_image=None,
            cache_threshold=0.0, commit=True, recycler=None, liveseed_profile="default", query_rows=256,
            motion_gate=None, custom_scorer=None):
        from .seed_search import SeedPruningSampler as Impl, Scorer
        if custom_scorer is not None:
            sc = custom_scorer
        elif "LiveSeed" in scorer:
            from .liveseed import LiveSeedScorer
            sc = LiveSeedScorer(liveseed_profile.strip() or "default", query_rows)
        else:
            sc = Scorer(scorer, None, vae, clip_vision, reference_image)
        return (Impl(sampler, candidates, schedule, keep_ratio, sc,
                     cache_threshold=cache_threshold, commit=commit, recycler=recycler, motion_gate=motion_gate),)


# :: ==========================================================================
# :: ==========================================================================
# ::
# :: RA-CFGCache Guider
# ::
# :: ==========================================================================
# :: ==========================================================================

class RACFGCacheGuider:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",), "positive": ("CONDITIONING",), "negative": ("CONDITIONING",),
            "cfg": ("FLOAT", {"default": 4.0, "min": 0.0, "max": 100.0, "step": 0.1, "round": 0.01}),
            "threshold": ("FLOAT", {"default": 0.3, "min": 0.0, "max": 5.0, "step": 0.01,
                "tooltip": "Accumulated estimated error of the guided output before both branches are recomputed (paper: FLUX 0.18 / 0.3, Wan 0.4 / 0.6). Higher = faster, more drift. 0 = never reuse."}),
            "warmup_steps": ("INT", {"default": 2, "min": 0, "max": 50, "tooltip": "Model calls that always run in full at the start (layout is decided there)."}),
            "final_full_steps": ("INT", {"default": 1, "min": 0, "max": 50, "tooltip": "Steps at the end that always run in full."}),
            "max_skips": ("INT", {"default": 4, "min": 1, "max": 50, "tooltip": "Never reuse the cache more than this many calls in a row."}),
        }, "optional": {
            "log_tag": _log_tag_input(),
        }}

    RETURN_TYPES = ("GUIDER",)
    FUNCTION = "get_guider"
    CATEGORY = "ZLD/sampling/guiders"
    DESCRIPTION = "CFG that reuses both branches across steps when the estimated error of the guided output (with cond/uncond error correlation) stays small."

    def get_guider(self, model, positive, negative, cfg, threshold, warmup_steps, final_full_steps, max_skips,
                   log_tag=""):
        from .cfg_cache import RACFGCacheGuider as Impl
        g = Impl(model, threshold, warmup_steps, final_full_steps, max_skips, log_tag=log_tag)
        g.set_conds(positive, negative)
        g.set_cfg(cfg)
        return (g,)


# :: ==========================================================================
# :: ==========================================================================
# ::
# :: Delta Sampling Guider
# ::
# :: ==========================================================================
# :: ==========================================================================

class DeltaSamplingGuider:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL", {"tooltip": "Target model T: the new base you want to sample with."}),
            "positive": ("CONDITIONING",), "negative": ("CONDITIONING",),
            "cfg": ("FLOAT", {"default": 4.0, "min": 0.0, "max": 100.0, "step": 0.1, "round": 0.01}),
            "model_adapted": ("MODEL", {"tooltip": "Old base + the adapter (LoRA / finetune) whose effect you want to carry over."}),
            "model_base": ("MODEL", {"tooltip": "The old base without the adapter. Must share the latent space with the target."}),
            "lambda_max": ("FLOAT", {"default": 1.0, "min": -3.0, "max": 3.0, "step": 0.05,
                "tooltip": "Delta strength at the first step (paper: 1.0-1.5 best, above 1.6 distorts)."}),
            "lambda_min": ("FLOAT", {"default": 0.5, "min": -3.0, "max": 3.0, "step": 0.05,
                "tooltip": "Delta strength at the last step (schedules decay from max to min)."}),
            "schedule": (["cosine", "linear", "constant"], {"default": "cosine", "tooltip": "Paper: cosine decay was the most stable."}),
            "delta_cfg": ("BOOLEAN", {"default": False,
                "tooltip": "Off: delta between the two conditional predictions (2 extra calls per step). On: between their CFG-guided predictions (4 extra calls) - stronger, follows each model's own cfg."}),
            "start_percent": _pct(0.0, "First fraction of the steps that get the delta."),
            "end_percent": _pct(1.0, "Last fraction of the steps that get the delta."),
        }, "optional": {
            "positive_adapted": ("CONDITIONING", {"tooltip": "Prompt c' for the adapted model (e.g. with its trigger word). Default: positive."}),
            "negative_adapted": ("CONDITIONING", {"tooltip": "Negative for the adapted/base models in delta_cfg mode. Default: negative."}),
        }}

    RETURN_TYPES = ("GUIDER",)
    FUNCTION = "get_guider"
    CATEGORY = "ZLD/sampling/guiders"
    DESCRIPTION = "Delta Sampling: target prediction + lambda x (adapted - base) predictions, carrying a LoRA/finetune trained on an old base over to a new model without retraining."

    def get_guider(self, model, positive, negative, cfg, model_adapted, model_base, lambda_max, lambda_min, schedule,
                   delta_cfg, start_percent, end_percent, positive_adapted=None, negative_adapted=None):
        from .multi_model import DeltaSamplingGuider as Impl
        g = Impl(model, lambda_max, lambda_min, schedule, delta_cfg, start_percent, end_percent)
        g.set_conds(positive, negative)
        g.set_cfg(cfg)
        g.add_extra("adapted", model_adapted, positive_adapted, negative_adapted, cfg)
        g.add_extra("base", model_base, None, negative_adapted, cfg)
        return (g,)


# :: ==========================================================================
# :: ==========================================================================
# ::
# :: TRACK Calibrate / Router Guiders
# ::
# :: ==========================================================================
# :: ==========================================================================

def _two_model_inputs(extra=None):
    req = {
        "model_large": ("MODEL",), "model_small": ("MODEL", {"tooltip": "Smaller / distilled model sharing the large model's latent space."}),
        "positive": ("CONDITIONING",), "negative": ("CONDITIONING",),
        "cfg": ("FLOAT", {"default": 4.0, "min": 0.0, "max": 100.0, "step": 0.1, "round": 0.01}),
        "cfg_small": ("FLOAT", {"default": -1.0, "min": -1.0, "max": 100.0, "step": 0.1, "round": 0.01,
            "tooltip": "CFG for the small model. -1 = same as cfg. Distilled models usually want 1.0."}),
    }
    req.update(extra or {})
    return {"required": req, "optional": {
        "positive_small": ("CONDITIONING", {"tooltip": "Prompt for the small model if it uses a different text encoder. Default: positive."}),
        "negative_small": ("CONDITIONING", {"tooltip": "Default: negative."}),
    }}


def _add_small(g, model_small, cfg, cfg_small, positive_small, negative_small):
    g.add_extra("small", model_small, positive_small, negative_small, cfg if cfg_small < 0 else cfg_small)


class TRACKCalibrateGuider:
    @classmethod
    def INPUT_TYPES(cls):
        return _two_model_inputs({
            "profile_name": ("STRING", {"default": "default", "tooltip": "Saved to output/zld_track/<name>.json. Run several prompts into the same name to average them."}),
            "reset_profile": ("BOOLEAN", {"default": False, "tooltip": "Start the profile over instead of averaging into it."}),
        })

    RETURN_TYPES = ("GUIDER",)
    FUNCTION = "get_guider"
    CATEGORY = "ZLD/sampling/guiders"
    DESCRIPTION = "TRACK calibration: samples with the large model and records, per step, how far the small model's prediction is from it."

    def get_guider(self, model_large, model_small, positive, negative, cfg, cfg_small, profile_name, reset_profile,
                   positive_small=None, negative_small=None):
        from .multi_model import TRACKCalibrateGuider as Impl
        g = Impl(model_large, profile_name, reset_profile)
        g.set_conds(positive, negative)
        g.set_cfg(cfg)
        _add_small(g, model_small, cfg, cfg_small, positive_small, negative_small)
        return (g,)


class TRACKRouterGuider:
    @classmethod
    def INPUT_TYPES(cls):
        return _two_model_inputs({
            "profile_name": ("STRING", {"default": "default", "tooltip": "Profile written by TRACK Calibrate. Missing or empty = route the middle steps (the paper's typical pattern)."}),
            "small_steps": ("INT", {"default": 0, "min": 0, "max": 1000, "tooltip": "Exact number of steps given to the small model. 0 = use small_fraction."}),
            "small_fraction": ("FLOAT", {"default": 0.6, "min": 0.0, "max": 1.0, "step": 0.01,
                "tooltip": "Fraction of steps on the small model (paper: 30 of 50 on Wan 14B/1.3B for 1.95x)."}),
        })

    RETURN_TYPES = ("GUIDER",)
    FUNCTION = "get_guider"
    CATEGORY = "ZLD/sampling/guiders"
    DESCRIPTION = "TRACK routing: the steps where the small model agrees best with the large one are run by the small model."

    def get_guider(self, model_large, model_small, positive, negative, cfg, cfg_small, profile_name, small_steps,
                   small_fraction, positive_small=None, negative_small=None):
        from .multi_model import TRACKRouterGuider as Impl
        g = Impl(model_large, profile_name.strip(), small_steps, small_fraction)
        g.set_conds(positive, negative)
        g.set_cfg(cfg)
        _add_small(g, model_small, cfg, cfg_small, positive_small, negative_small)
        return (g,)


# :: ==========================================================================
# :: ==========================================================================
# ::
# :: HybridStitch Guider
# ::
# :: ==========================================================================
# :: ==========================================================================

class HybridStitchGuider:
    @classmethod
    def INPUT_TYPES(cls):
        return _two_model_inputs({
            "rho": ("FLOAT", {"default": 0.3, "min": 0.0, "max": 1.0, "step": 0.01,
                "tooltip": "Hybrid stage: fraction of latent sites where the large model's prediction is kept (the sites where the two models disagree most)."}),
            "eta_hybrid": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 5.0, "step": 0.01,
                "tooltip": "Large -> hybrid when the relative change of x0 between steps drops below this."}),
            "eta_small": ("FLOAT", {"default": 0.3, "min": 0.0, "max": 5.0, "step": 0.01,
                "tooltip": "Hybrid -> small when it drops below this."}),
            "min_large_fraction": _pct(0.1, "Always run at least this fraction of the steps on the large model."),
            "max_hybrid_fraction": _pct(0.8, "Switch to the small model by this fraction of the steps at the latest."),
        })

    RETURN_TYPES = ("GUIDER",)
    FUNCTION = "get_guider"
    CATEGORY = "ZLD/sampling/guiders"
    DESCRIPTION = "HybridStitch: large model -> hybrid (large kept where the models disagree most) -> small model, with switches driven by how fast x0 is still changing."

    def get_guider(self, model_large, model_small, positive, negative, cfg, cfg_small, rho, eta_hybrid, eta_small,
                   min_large_fraction, max_hybrid_fraction, positive_small=None, negative_small=None):
        from .multi_model import HybridStitchGuider as Impl
        g = Impl(model_large, rho, eta_hybrid, eta_small, min_large_fraction, max_hybrid_fraction)
        g.set_conds(positive, negative)
        g.set_cfg(cfg)
        _add_small(g, model_small, cfg, cfg_small, positive_small, negative_small)
        return (g,)


# :: ==========================================================================
# :: ==========================================================================
# ::
# :: Syncphony Sync Guider
# ::
# :: ==========================================================================
# :: ==========================================================================

class SyncphonyGuider:
    @classmethod
    def INPUT_TYPES(cls):
        from .av_guidance import DIRECTIONS
        return {"required": {
            "model": ("MODEL", {"tooltip": "LTX-2 / LTX-2.x or MiniMax H3 (joint audio-video). Other models fall back to plain CFG."}),
            "positive": ("CONDITIONING",), "negative": ("CONDITIONING",),
            "cfg": ("FLOAT", {"default": 5.0, "min": 0.0, "max": 100.0, "step": 0.1, "round": 0.01,
                "tooltip": "Text guidance (w_t = cfg - 1; paper w_t = 4)."}),
            "sync_scale": ("FLOAT", {"default": 2.0, "min": -5.0, "max": 20.0, "step": 0.05,
                "tooltip": "w_a: push away from the prediction made with the cross-modal attention switched off. Paper: 2; 4 exaggerates motion. 0 = plain CFG."}),
            "direction": (DIRECTIONS, {"default": "both",
                "tooltip": "Which cross-modal attention the off-sync pass drops: both, only video's view of audio (sharpen picture-to-sound sync), or only audio's view of video."}),
            "start_percent": _pct(0.0, "First fraction of steps with sync guidance."),
            "end_percent": _pct(1.0, "Last fraction of steps with sync guidance (paper: all steps)."),
        }}

    RETURN_TYPES = ("GUIDER",)
    FUNCTION = "get_guider"
    CATEGORY = "ZLD/sampling/guiders"
    DESCRIPTION = "Syncphony audio-sync guidance: cond + w_sync (cond - cond without cross-modal attention) + w_text (cond - uncond). 3 model calls per step."

    def get_guider(self, model, positive, negative, cfg, sync_scale, direction, start_percent, end_percent):
        from .av_guidance import SyncphonyGuider as Impl
        g = Impl(model, sync_scale, direction, start_percent, end_percent)
        g.set_conds(positive, negative)
        g.set_cfg(cfg)
        return (g,)


# :: ==========================================================================
# :: ==========================================================================
# ::
# :: CounterFlow Guider
# ::
# :: ==========================================================================
# :: ==========================================================================

class CounterFlowGuider:
    @classmethod
    def INPUT_TYPES(cls):
        from .av_guidance import DIRECTIONS
        return {"required": {
            "model": ("MODEL",),
            "target_positive": ("CONDITIONING", {"tooltip": "What it should sound / look like (the edit target)."}),
            "source_positive": ("CONDITIONING", {"tooltip": "What it currently is / the counterfactual to steer away from."}),
            "negative": ("CONDITIONING", {"tooltip": "Null / empty prompt."}),
            "w_mod": ("FLOAT", {"default": 3.0, "min": -5.0, "max": 20.0, "step": 0.05,
                "tooltip": "Phase 1 weight of the other modality's pull (paper w_vid = 3)."}),
            "w_txt": ("FLOAT", {"default": 5.0, "min": -5.0, "max": 20.0, "step": 0.05,
                "tooltip": "Phase 1 weight of target - source (paper 5)."}),
            "w_cfg": ("FLOAT", {"default": 4.5, "min": -5.0, "max": 20.0, "step": 0.05,
                "tooltip": "Phase 2 weight of target - source (paper 4.5)."}),
            "switch_percent": _pct(0.68, "Phase 1 -> phase 2 at this fraction of the steps (paper 17 of 25)."),
            "direction": (DIRECTIONS, {"default": "video->audio only",
                "tooltip": "LTX-2 / H3: which cross-modal link is 'the modality'. video->audio only = audio edited while it watches the video (the paper's V2A setting)."}),
        }, "optional": {
            "modality": ("CONDITIONING", {"tooltip": "Other models: a conditioning that carries the other modality / reference (e.g. a lyrics or style prompt). Replaces the cross-attention switch."}),
        }}

    RETURN_TYPES = ("GUIDER",)
    FUNCTION = "get_guider"
    CATEGORY = "ZLD/sampling/guiders"
    DESCRIPTION = "CounterFlow: counterfactual target-minus-source guidance in two phases (with the cross-modal pull in phase 1). 4 calls per step in phase 1, 3 in phase 2."

    def get_guider(self, model, target_positive, source_positive, negative, w_mod, w_txt, w_cfg, switch_percent,
                   direction, modality=None):
        from .av_guidance import CounterFlowGuider as Impl
        g = Impl(model, w_mod, w_txt, w_cfg, switch_percent, direction)
        g.set_conds(target_positive, negative)
        extra = {"source": source_positive}
        if modality is not None:
            extra["modality"] = modality
        g.inner_set_conds(extra)
        g.set_cfg(1.0)
        return (g,)


# :: ==========================================================================
# :: ==========================================================================
# ::
# :: LTX-2 Audio-Visual Cache (CAVC)
# ::
# :: ==========================================================================
# :: ==========================================================================

class LTX2AudioVisualCache:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL", {"tooltip": "LTX-2 / LTX-2.x audio-video model."}),
            "threshold": ("FLOAT", {"default": 0.30, "min": 0.0, "max": 5.0, "step": 0.01,
                "tooltip": "theta: mean |change| of the audio x0 between steps below which audio counts as settled (paper 0.30). Higher freezes earlier = faster, riskier."}),
            "window": ("INT", {"default": 3, "min": 1, "max": 20, "tooltip": "W: consecutive settled steps needed before audio is frozen (paper 3)."}),
            "final_full_steps": ("INT", {"default": 3, "min": 0, "max": 50, "tooltip": "t_ref: last steps always run jointly so audio and video re-lock (paper 3)."}),
            "start_percent": _pct(0.0, "Never freeze before this fraction of the steps."),
        }, "optional": {
            "log_tag": _log_tag_input(),
        }}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "ZLD/model_patches"
    DESCRIPTION = "CAVC: once LTX-2's audio prediction stops changing, freeze it and run only the video stream (audio stream and both cross-modal attentions skipped) until the last steps."

    def patch(self, model, threshold, window, final_full_steps, start_percent, log_tag=""):
        from .av_guidance import CAVCState, make_cavc_wrapper, model_kind
        if model_kind(model) != "ltxav":
            print("[ZLD][CAVC] not an LTX-2 audio-video model; returned unchanged.")
            return (model,)
        m = model.clone()
        st = CAVCState(threshold, window, final_full_steps, start_percent)
        st.log_tag = log_tag
        prev = m.model_options.get("model_function_wrapper", None)
        m.set_model_unet_function_wrapper(make_cavc_wrapper(st, prev))
        if log_tag:
            from .runlog import attach_flush
            attach_flush(m, "zld_cavc", st.reset, st.log_run)
        return (m,)


# :: ==========================================================================
# :: ==========================================================================
# ::
# :: AV Attention Triangle
# ::
# :: ==========================================================================
# :: ==========================================================================

class AVAttentionTriangle:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL", {"tooltip": "LTX-2 / LTX-2.x or MiniMax H3."}),
            "clip": ("CLIP", {"tooltip": "The text encoder used for the positive prompt (to find the word positions)."}),
            "prompt": ("STRING", {"multiline": True, "default": "", "tooltip": "The positive prompt, exactly as encoded."}),
            "source_object": ("STRING", {"default": "", "tooltip": "Word(s) for the thing that makes the sound, e.g. 'dog'."}),
            "sound": ("STRING", {"default": "", "tooltip": "Word(s) for the sound, e.g. 'barking'."}),
            "competitor_object": ("STRING", {"default": "", "tooltip": "Optional: the other object that should NOT make it, e.g. 'cat'."}),
            "competitor_sound": ("STRING", {"default": "", "tooltip": "Optional: the other sound, e.g. 'meowing'."}),
            "lambda_av": ("FLOAT", {"default": 10.0, "min": 0.0, "max": 50.0, "step": 0.5,
                "tooltip": "Audio<->video penalty for mismatched pairs (paper 10). Higher binds the sound to the object harder."}),
            "beta": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 10.0, "step": 0.05, "tooltip": "Text->region boost for matching words (paper 0.5)."}),
            "gamma": ("FLOAT", {"default": 2.0, "min": 0.0, "max": 20.0, "step": 0.1, "tooltip": "Text->region penalty for the competitor (paper 2)."}),
            "record_steps": ("INT", {"default": 2, "min": 1, "max": 50,
                "tooltip": "Steps used to locate the sound in the audio (and the objects in the video, if no masks) from attention, before the A<->V biases switch on."}),
            "audio_threshold": _pct(0.3, "Normalised attention above which an audio token belongs to the sound (paper 0.3)."),
            "video_threshold": _pct(0.5, "Normalised attention above which a video token belongs to the object (used without a mask)."),
            "start_percent": _pct(0.0, "First fraction of steps with biases."),
            "end_percent": _pct(1.0, "Last fraction of steps with biases (paper: all)."),
            "h3_block_stride": ("INT", {"default": 1, "min": 1, "max": 50, "tooltip": "H3 only: bias every n-th block (biased H3 attention is slower)."}),
        }, "optional": {
            "source_mask": ("MASK", {"tooltip": "Where the source object is (frames x H x W), e.g. SAM3 on a baseline decode. Without it the region comes from attention."}),
            "competitor_mask": ("MASK", {"tooltip": "Where the competitor object is."}),
        }}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "ZLD/model_patches"
    DESCRIPTION = "The Attention Triangle: pre-softmax biases on text<->video, text<->audio and audio<->video attention that bind a sound to the object making it."

    def patch(self, model, clip, prompt, source_object, sound, competitor_object, competitor_sound, lambda_av, beta, gamma,
              record_steps, audio_threshold, video_threshold, start_percent, end_percent, h3_block_stride,
              source_mask=None, competitor_mask=None):
        from .motioncfg import find_motion_rows
        from .av_guidance import model_kind
        from .av_triangle import TriangleState, apply_triangle
        rows = {}
        for name, words in (("src", source_object), ("snd", sound), ("cmp", competitor_object), ("csnd", competitor_sound)):
            if words.strip():
                r, anchor, matched, _ = find_motion_rows(clip, prompt, words, auto_detect=False)
                rows[name] = (r, anchor)
                print(f"[ZLD][AttnTriangle] {name}: words {matched or 'NOT FOUND'} -> {len(r)} token rows")
        if not rows.get("snd", ([], ""))[0] and not rows.get("src", ([], ""))[0]:
            print("[ZLD][AttnTriangle] neither the source object nor the sound was found in the prompt; returned unchanged.")
            return (model,)
        st = TriangleState(rows, lambda_av, beta, gamma, record_steps, audio_threshold, video_threshold,
                           source_mask, competitor_mask, start_percent, end_percent, h3_block_stride)
        return (apply_triangle(model, model_kind(model), st),)


# :: ==========================================================================
# :: ==========================================================================
# ::
# :: Latent Color Steer (LCS)
# ::
# :: ==========================================================================
# :: ==========================================================================

class LatentColorSteer:
    @classmethod
    def INPUT_TYPES(cls):
        from .latent_color import MODES
        return {"required": {
            "model": ("MODEL",),
            "vae": ("VAE", {"tooltip": "The workflow's VAE. Used once to calibrate the colour subspace (encodes 64 flat swatches; cached)."}),
            "color": ("STRING", {"default": "#C03030", "tooltip": "Target colour as hex."}),
            "mode": (MODES, {"default": MODES[0],
                "tooltip": "Type I: move the region's mean colour onto the target (keeps shading). Type II: shift hue / saturation / lightness per site (keeps variation in hue). I + II: average."}),
            "strength": ("FLOAT", {"default": 0.6, "min": 0.0, "max": 2.0, "step": 0.05,
                "tooltip": "Fraction of the colour change applied to x0 on each steered step. Applied over several steps, so 0.3-0.7 already lands close."}),
            "start_percent": _pct(0.0, "First fraction of steps steered."),
            "end_percent": _pct(0.25, "Last fraction steered (paper intervenes around 18% of the run). Later = stronger but flatter colour."),
            "lightness": ("BOOLEAN", {"default": True, "tooltip": "Also move lightness toward the target. Off keeps the region's brightness."}),
            "saturation": ("BOOLEAN", {"default": True, "tooltip": "Type II: also move saturation toward the target."}),
        }, "optional": {
            "mask": ("MASK", {"tooltip": "Region to recolour (image or frames). Default: whole picture."}),
        }}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "ZLD/model_patches"
    DESCRIPTION = "Latent Color Subspace steering: sets the colour of the picture (or a masked region) during sampling through the 3-D colour subspace of the VAE latent. No training, no extra model calls."

    def patch(self, model, vae, color, mode, strength, start_percent, end_percent, lightness, saturation, mask=None):
        from .latent_color import calibrate, ColorSteerState
        lcs = calibrate(vae, model.model)
        st = ColorSteerState(lcs, color, mode, strength, start_percent, end_percent, mask, lightness, saturation)
        m = model.clone()
        m.set_model_sampler_post_cfg_function(st.post_cfg)
        return (m,)


# :: ==========================================================================
# :: ==========================================================================
# ::
# :: V2V-Zero Visual Prompt Encode
# ::
# :: ==========================================================================
# :: ==========================================================================

class V2VZeroEncode:
    @classmethod
    def INPUT_TYPES(cls):
        from .cond_tunnel import V2V_MODES, V2V_DEFAULT_MODE, DEFAULT_INSTRUCTION
        return {"required": {
            "clip": ("CLIP", {"tooltip": "A VLM text encoder that accepts images: Qwen-Image 2.1 (Qwen3-VL-8B), H3 (Qwen3-VL), LTX-2 (Gemma 3 12B with its SigLIP tower) or MOSS-Image (Qwen3.5-9B)."}),
            "mode": (V2V_MODES, {"default": V2V_DEFAULT_MODE,
                "tooltip": "image states only: just the VLM's states at the image tokens (paper 'image-HS' mode). + reasoning: the VLM describes the image (greedy), and its tokens' states are appended (paper's full mode). full sequence: everything, including the instruction."}),
            "instruction": ("STRING", {"multiline": True, "default": DEFAULT_INSTRUCTION, "tooltip": "Text that goes with the image (the VLM reads it; dropped from the output in the two image modes)."}),
            "reasoning_tokens": ("INT", {"default": 150, "min": 0, "max": 1024, "tooltip": "Reasoning length (paper: 150-200 best). Needs an encoder checkpoint that can generate."}),
            "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff}),
        }, "optional": {
            "image": ("IMAGE", {"tooltip": "The visual prompt."}),
            "page_text": ("STRING", {"multiline": True, "default": "", "tooltip": "If no image: render this text as a page and prompt with that (the paper's setting)."}),
            "page_size": ("INT", {"default": 768, "min": 256, "max": 2048, "step": 64}),
            "font_size": ("INT", {"default": 32, "min": 8, "max": 128}),
            "keep_template": ("BOOLEAN", {"default": False, "tooltip": "Also keep the chat-template rows around the image (not the instruction). They act as attention sinks; dropping them gave the worst artifacts in the Z-Image splice experiments, while V2V-Zero drops them on Qwen-Image. Test both."}),
            "visual_dropout": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 0.99, "step": 0.01, "tooltip": "Randomly drop this share of the image rows (template rows are never dropped). A diversity knob: 0.75 keeps the subject, 0.85-0.95 reinterprets, 0.99 barely follows the picture."}),
            "norm_match": (["off", "auto", "manual"], {"default": "off", "tooltip": "Rescale the image embeddings before the language model. auto: match the median norm of the text tokens. manual: multiply by 'rescale' (Conduit Gate Probe suggests a value)."}),
            "rescale": ("FLOAT", {"default": 1.0, "min": 0.01, "max": 100.0, "step": 0.01, "tooltip": "Factor for norm_match = manual."}),
        }}

    RETURN_TYPES = ("CONDITIONING", "IMAGE", "STRING")
    RETURN_NAMES = ("conditioning", "page", "report")
    FUNCTION = "encode"
    CATEGORY = "ZLD/conditioning"
    DESCRIPTION = "V2V-Zero: prompt a VLM-encoder diffusion model with a picture (or a rendered text page) by using the VLM's own hidden states at the image tokens as the prompt embedding. Works on Qwen-Image 2.1, H3, LTX-2 (Gemma 3) and MOSS-Image (Qwen3.5); LTX-2 and MOSS are our extension of the paper (AGPR-style encoder tunnelling)."

    def encode(self, clip, mode, instruction, reasoning_tokens, seed, image=None, page_text="", page_size=768, font_size=32,
               keep_template=False, visual_dropout=0.0, norm_match="off", rescale=1.0):
        from .cond_tunnel import v2v_zero_encode, render_page
        if image is None:
            if not page_text.strip():
                raise ValueError("V2V-Zero needs an image or page_text")
            image = render_page(page_text, page_size, page_size, font_size)
        rep = []
        cond = v2v_zero_encode(clip, image, instruction, mode, reasoning_tokens, seed, keep_template, visual_dropout,
                               _norm_match(norm_match, rescale), rep)
        return (cond, image, "\n".join(rep) or f"V2V-Zero: {mode}")


def _norm_match(mode, rescale):
    return None if mode == "off" else ("auto" if mode == "auto" else float(rescale))


def _text_encoder_files():
    try:
        import folder_paths
        return ["none"] + folder_paths.get_filename_list("text_encoders")
    except Exception:
        return ["none"]


def _donor_path(name):
    import folder_paths
    p = folder_paths.get_full_path("text_encoders", name)
    if p is None:
        raise ValueError(f"donor file not found: {name}")
    return p


# :: ==========================================================================
# :: ==========================================================================
# ::
# :: AGPR: Conduit Gate Probe, VL Splice Encode, LTX Media Prompt Encode,
# ::       LTX Split Route, AGPR Likeness Score
# ::
# :: ==========================================================================
# :: ==========================================================================

class ConduitGateProbe:
    @classmethod
    def INPUT_TYPES(cls):
        from .agpr import ROPE_MODES
        return {"required": {
            "clip": ("CLIP", {"tooltip": "The text encoder to test: a VLM encoder (Qwen-Image 2.1, H3, MOSS, LTX-2) or, with a donor, a text-only Qwen3 encoder (Z-Image, Klein)."}),
            "text": ("STRING", {"multiline": True, "default": "Generate an image that matches this picture.", "tooltip": "Text that goes in with the media, as in the real encode."}),
            "stall_ratio": ("FLOAT", {"default": 0.25, "min": 0.01, "max": 1.0, "step": 0.01, "tooltip": "A block counts as stalled while the media rows' residual norm is below this share of the text rows'. Our threshold; the paper gives none."}),
        }, "optional": {
            "image": ("IMAGE", {"tooltip": "Picture to tunnel."}),
            "audio": ("AUDIO", {"tooltip": "Sound to tunnel (LTX-2.5's Gemma 4 encoder only)."}),
            "donor": (_text_encoder_files(), {"default": "none", "tooltip": "Probe the VL splice instead: a Qwen3-VL text encoder file whose vision tower is put in front of this encoder."}),
            "rope_mode": (ROPE_MODES, {"default": ROPE_MODES[0], "tooltip": "Splice only. Positions for the spliced encoder."}),
            "deepstack": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05, "tooltip": "Splice only. Scale of Qwen3-VL's early-layer DeepStack features (0 = off)."}),
        }}

    RETURN_TYPES = ("STRING", "FLOAT", "IMAGE")
    RETURN_NAMES = ("report", "rescale", "chart")
    FUNCTION = "run"
    OUTPUT_NODE = True
    CATEGORY = "ZLD/utils"
    DESCRIPTION = ("Diagnoses a picture or sound prompt tunnelled through a text encoder: runs one encode and compares, block by "
                   "block, the residual norm and update size of the media rows against the real text rows. Flags a stall "
                   "(media residual stuck far below text, as in arXiv 2612.15170) and suggests the rescale factor for norm_match.")

    def run(self, clip, text, stall_ratio, image=None, audio=None, donor="none", rope_mode=None, deepstack=1.0):
        from . import agpr
        from .cond_tunnel import _tokenize_with_image
        if image is None and audio is None:
            raise ValueError("connect an image or an audio clip")
        if donor and donor != "none":
            if image is None:
                raise ValueError("the splice probe needs an image")
            from .cond_tunnel import _inner_te
            visual, _ = agpr.load_donor(_donor_path(donor), _inner_te(clip).transformer.model.config.hidden_size)
            tokens = agpr.splice_tokens(clip, text, image)
            with agpr.VLSplice(clip, visual, rope_mode or agpr.ROPE_MODES[0], deepstack):
                report, rescale, rows, _ = agpr.conduit_probe(clip, tokens, stall_ratio)
        else:
            if audio is not None:
                tokens = agpr.ltx_media_tokens(clip, text, image=image, audio=audio)
            else:
                tokens = _tokenize_with_image(clip, text, image)
            report, rescale, rows, _ = agpr.conduit_probe(clip, tokens, stall_ratio)
        print("[ZLD][ConduitProbe] " + report.split("\n")[2])
        return {"ui": {"text": [report]}, "result": (report, rescale, agpr.probe_chart(rows))}


class VLSpliceEncode:
    @classmethod
    def INPUT_TYPES(cls):
        from .agpr import ROPE_MODES, SPLICE_MODES
        return {"required": {
            "clip": ("CLIP", {"tooltip": "A text-only Qwen3 encoder: Z-Image (Qwen3-4B) or FLUX.2 Klein (Qwen3-4B / Qwen3-8B)."}),
            "donor": (_text_encoder_files(), {"tooltip": "A Qwen3-VL text encoder file with its vision tower, same width as the clip: Qwen3-VL-4B for Z-Image and Klein 4B (the FIBO 2 or Krea 2 encoder), Qwen3-VL-8B for Klein 9B (the Qwen-Image 2.1 encoder). bf16 / fp16 / fp8 files work; int8 does not."}),
            "image": ("IMAGE", {"tooltip": "The picture prompt. Several images in a batch become several pictures in one prompt."}),
            "mode": (SPLICE_MODES, {"default": SPLICE_MODES[0], "tooltip": "picture only: the picture is the whole prompt. picture + prompt: the picture and your text in one sequence (the text can see the picture)."}),
            "prompt": ("STRING", {"multiline": True, "default": "", "tooltip": "Text for 'picture + prompt'."}),
            "tap_offset": ("INT", {"default": 0, "min": -30, "max": 0, "tooltip": "Z-Image only: read this many layers before the native tap. 0 = native (reliable); about -10 (the blog's layer 24) keeps less pixel detail and gives more variation; earlier than about -26 gives artifacts."}),
            "rope_mode": (ROPE_MODES, {"default": ROPE_MODES[0], "tooltip": "Positions of the spliced encoder. vl mrope (theta 5e6): Qwen3-VL's own 3-D positions and frequency base. vl mrope (base theta): 3-D positions at the base model's base. flat 1-D: plain text positions. Untested which is best; that is the experiment."}),
            "deepstack": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05, "tooltip": "Qwen3-VL adds vision features into the first language layers at the image positions. 1 = as Qwen3-VL does, 0 = off (the base layers never saw them)."}),
            "keep_template": ("BOOLEAN", {"default": True, "tooltip": "Keep the chat-template rows (attention sinks). On by default: removing them gave the worst artifacts on Z-Image."}),
            "visual_dropout": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 0.99, "step": 0.01, "tooltip": "Drop this share of the image rows at random. 0.75 keeps the subject with more variety, 0.85-0.95 reinterprets loosely."}),
            "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff, "tooltip": "Seed of the dropout."}),
            "norm_match": (["off", "auto", "manual"], {"default": "off", "tooltip": "Rescale the image embeddings before the language model: auto matches the median text-token norm, manual uses 'rescale'."}),
            "rescale": ("FLOAT", {"default": 1.0, "min": 0.01, "max": 100.0, "step": 0.01}),
        }, "optional": {
            "make_negative": ("BOOLEAN", {"default": False, "tooltip": "Also encode a blank grey picture through the same splice as the negative (same length and template). Off: the negative is the empty text prompt."}),
        }}

    RETURN_TYPES = ("CONDITIONING", "CONDITIONING", "STRING")
    RETURN_NAMES = ("positive", "negative", "report")
    FUNCTION = "encode"
    CATEGORY = "ZLD/conditioning"
    DESCRIPTION = ("AGPR for text-only Qwen3 encoders (Z-Image, FLUX.2 Klein): puts a donor Qwen3-VL vision tower in front of the "
                   "generator's own language model, so a picture becomes a prompt with no adapter and no training. The generator "
                   "keeps reading exactly the layers it was trained on.")

    def encode(self, clip, donor, image, mode, prompt, tap_offset, rope_mode, deepstack, keep_template, visual_dropout, seed,
               norm_match, rescale, make_negative=False):
        from . import agpr
        if donor == "none":
            raise ValueError("pick a Qwen3-VL donor file")
        path = _donor_path(donor)
        nm = _norm_match(norm_match, rescale)
        pos, rep = agpr.vl_splice_encode(clip, path, image, prompt, mode, tap_offset, rope_mode, deepstack, keep_template,
                                         visual_dropout, seed, nm)
        if make_negative:
            grey = torch.full_like(image[:1], 0.5)
            neg, _ = agpr.vl_splice_encode(clip, path, grey, "", "picture only", tap_offset, rope_mode, deepstack, keep_template,
                                           0.0, seed, nm)
        else:
            neg = clip.encode_from_tokens_scheduled(clip.tokenize(""))
        return (pos, neg, rep)


class LTXMediaPromptEncode:
    @classmethod
    def INPUT_TYPES(cls):
        from .agpr import LTX_KEEP
        return {"required": {
            "clip": ("CLIP", {"tooltip": "LTX-2.x text encoder. Gemma 4 (LTX-2.5) takes images, video and audio; Gemma 3 (LTX-2.0 / 2.3) takes images."}),
            "prompt": ("STRING", {"multiline": True, "default": "", "tooltip": "Text that goes in with the media."}),
            "keep": (LTX_KEEP, {"default": LTX_KEEP[0], "tooltip": "full sequence: text, template and media rows. media + template: drop your text rows. media only: just the media rows."}),
            "visual_dropout": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 0.99, "step": 0.01, "tooltip": "Drop this share of the image / video rows at random (audio rows are kept)."}),
            "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff}),
            "norm_match": (["off", "auto", "manual"], {"default": "off"}),
            "rescale": ("FLOAT", {"default": 1.0, "min": 0.01, "max": 100.0, "step": 0.01}),
            "fps": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 120.0, "step": 0.5, "tooltip": "Frame rate of the video input (the encoder samples it at 1 frame per second)."}),
        }, "optional": {
            "image": ("IMAGE", {"tooltip": "Picture prompt."}),
            "video": ("IMAGE", {"tooltip": "Video prompt as a frame batch (Gemma 4 only)."}),
            "audio": ("AUDIO", {"tooltip": "Sound prompt (Gemma 4 only): a reference clip whose character should carry into the soundtrack."}),
        }}

    RETURN_TYPES = ("CONDITIONING", "STRING")
    RETURN_NAMES = ("conditioning", "report")
    FUNCTION = "encode"
    CATEGORY = "ZLD/conditioning"
    DESCRIPTION = ("AGPR for LTX-2.x: encodes a picture, a video clip or a sound clip through LTX's own Gemma text encoder, "
                   "with or without text. Feed it to LTX Split Route to send a sound prompt to the audio stream only.")

    def encode(self, clip, prompt, keep, visual_dropout, seed, norm_match, rescale, fps, image=None, video=None, audio=None):
        from . import agpr
        cond, rep = agpr.ltx_media_encode(clip, prompt, keep, image, video, audio, fps, visual_dropout, seed,
                                          _norm_match(norm_match, rescale))
        return (cond, rep)


class LTXSplitRoute:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL", {"tooltip": "The LTX-2.x model (its caption connectors are run here)."}),
            "video_positive": ("CONDITIONING", {"tooltip": "Conditioning for the picture, e.g. your text prompt (or text + image)."}),
            "audio_positive": ("CONDITIONING", {"tooltip": "Conditioning for the soundtrack, e.g. LTX Media Prompt Encode with a sound clip."}),
        }}

    RETURN_TYPES = ("CONDITIONING", "STRING")
    RETURN_NAMES = ("positive", "report")
    FUNCTION = "route"
    CATEGORY = "ZLD/conditioning"
    DESCRIPTION = ("LTX-2.x projects its text encoder into separate video and audio streams. This builds a positive whose video "
                   "stream comes from one conditioning and whose audio stream comes from another, so a sound prompt steers only "
                   "the soundtrack and a picture prompt only the picture. Put LTXV Conditioning after it as usual.")

    def route(self, model, video_positive, audio_positive):
        from . import agpr
        cond, rep = agpr.split_route(model, video_positive, audio_positive)
        return (cond, rep)


class AGPRLikenessScore:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE", {"tooltip": "Generated image or video frames."}),
            "reference": ("IMAGE", {"tooltip": "The picture used as the prompt."}),
        }, "optional": {
            "clip_vision": ("CLIP_VISION", {"tooltip": "Optional: adds an embedding similarity (any CLIP / SigLIP vision model). Without it only the model-free scores are given."}),
            "log_tag": _log_tag_input(),
        }}

    RETURN_TYPES = ("IMAGE", "FLOAT", "STRING")
    RETURN_NAMES = ("image", "score", "report")
    FUNCTION = "run"
    OUTPUT_NODE = True
    CATEGORY = "ZLD/utils"
    DESCRIPTION = ("Scores how much a result looks like its picture prompt: structure (cosine of small luma thumbnails), colour "
                   "(histogram overlap) and, with a vision model, embedding similarity. Logs a row for the comfy-compare AGPR suite.")

    def run(self, image, reference, clip_vision=None, log_tag=""):
        from . import agpr
        from . import runlog
        struct, colour = agpr.pixel_likeness(image, reference)
        metrics = {"likeness_structure": struct, "likeness_colour": colour}
        score = 0.5 * (struct + colour)
        if clip_vision is not None:
            emb = agpr.clip_likeness(clip_vision, image, reference)
            metrics["likeness_embed"] = emb
            score = emb
        head = "likeness " + ", ".join(f"{k.split('_')[1]} {v:.3f}" for k, v in metrics.items())
        runlog.emit(log_tag, "AGPRLikenessScore", headline=head, metrics=metrics)
        return {"ui": {"text": [head]}, "result": (image, float(score), head)}


# :: ==========================================================================
# :: ==========================================================================
# ::
# :: Intermediate-Layer Text Guidance
# ::
# :: ==========================================================================
# :: ==========================================================================

class IntermediateLayerTextEncode:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "clip": ("CLIP",),
            "text": ("STRING", {"multiline": True, "dynamicPrompts": True}),
            "layer": ("INT", {"default": 1, "min": 1, "max": 128, "tooltip": "Encoder block whose output is mixed in (1 = first block, the paper's choice)."}),
            "strength": ("FLOAT", {"default": 0.2, "min": 0.0, "max": 2.0, "step": 0.01, "tooltip": "lambda (paper 0.2, useful 0.1-0.5)."}),
        }}

    RETURN_TYPES = ("CONDITIONING", "CONDITIONING")
    RETURN_NAMES = ("positive", "positive_ir")
    FUNCTION = "encode"
    CATEGORY = "ZLD/conditioning"
    DESCRIPTION = "Encodes the prompt twice: normal (positive) and with an early encoder block's normalised output added (positive_ir), for the Intermediate-Layer Guidance Guider."

    def encode(self, clip, text, layer, strength):
        from .cond_tunnel import ir_encode
        final, mixed = ir_encode(clip, text, layer, strength)
        return (final, mixed)


class IRGuidanceGuider:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "positive": ("CONDITIONING",), "positive_ir": ("CONDITIONING",), "negative": ("CONDITIONING",),
            "cfg": ("FLOAT", {"default": 4.0, "min": 0.0, "max": 100.0, "step": 0.1, "round": 0.01}),
            "switch_mode": (["adaptive", "fixed"], {"default": "adaptive",
                "tooltip": "adaptive: switch to the plain prompt at t*, the first step where the x0 change stops growing (paper). fixed: switch at max_fraction."}),
            "max_fraction": _pct(0.5, "Switch by this fraction of the steps at the latest."),
            "min_steps": ("INT", {"default": 2, "min": 0, "max": 100, "tooltip": "Earliest step at which the adaptive switch may happen."}),
        }}

    RETURN_TYPES = ("GUIDER",)
    FUNCTION = "get_guider"
    CATEGORY = "ZLD/sampling/guiders"
    DESCRIPTION = "Intermediate-layer guidance: CFG with positive_ir early in sampling, then the plain positive after t*."

    def get_guider(self, model, positive, positive_ir, negative, cfg, switch_mode, max_fraction, min_steps):
        from .cond_tunnel import IRGuidanceGuider as Impl
        g = Impl(model, switch_mode, max_fraction, min_steps)
        g.set_conds(positive, negative)
        g.inner_set_conds({"positive_ir": positive_ir})
        g.set_cfg(cfg)
        return (g,)



# :: ==========================================================================
# :: ==========================================================================
# ::
# :: VicoEdit Guider
# ::
# :: ==========================================================================
# :: ==========================================================================

class VicoEditGuider:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL", {"tooltip": "An image editor that takes a reference image through its conditioning (Qwen-Image 2.1 edit, FLUX Kontext, MOSS with a reference latent), or any flow model."}),
            "positive": ("CONDITIONING", {"tooltip": "Target: the edit instruction WITH the visual-context image attached (ReferenceLatent / the model's edit-image encode)."}),
            "negative": ("CONDITIONING", {"tooltip": "Negative for the target pass."}),
            "source_positive": ("CONDITIONING", {"tooltip": "Source: a caption of the original image, WITHOUT the context image."}),
            "cfg": ("FLOAT", {"default": 5.5, "min": 0.0, "max": 100.0, "step": 0.1, "round": 0.01,
                "tooltip": "Target CFG (paper: 5.5-6.0 on FLUX Kontext, 7.5-8.0 on Qwen-Image-Edit). Distilled models: 1.0."}),
            "cfg_source": ("FLOAT", {"default": 1.5, "min": 0.0, "max": 100.0, "step": 0.1, "round": 0.01,
                "tooltip": "Source CFG (paper 1.5)."}),
            "samples": ("INT", {"default": 3, "min": 1, "max": 8,
                "tooltip": "K noise draws averaged per step (paper 3; 2 is ~30% faster with a small loss in background fidelity)."}),
            "skip_steps": ("INT", {"default": 3, "min": 0, "max": 100,
                "tooltip": "Steps skipped at the noisy end (paper: 47 of 50 run, so 3). Skipping many more barely transfers the subject."}),
            "keep_strength": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 5.0, "step": 0.05,
                "tooltip": "Pull of the region outside edit_mask back to the source (paper alpha 0.5 FLUX / 1.0 Qwen). Needs edit_mask."}),
            "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff}),
        }, "optional": {
            "source_negative": ("CONDITIONING", {"tooltip": "Negative for the source pass. Default: negative."}),
            "edit_mask": ("MASK", {"tooltip": "1 where the edit may happen (e.g. from RefAM Segment). Outside it the source is preserved."}),
            "method": (["two states (FlowEdit)", "shared state (GRAPE)"], {"default": "two states (FlowEdit)",
                "tooltip": "two states: the source and target prompts are read at two different noisy pictures (VicoEdit's own way). shared state: both are read at the same one, which saves a model call per draw, and steps are lengthened when the edit falls behind. Use samples 1 with it."}),
            "max_step_scale": ("FLOAT", {"default": 3.0, "min": 1.0, "max": 12.0, "step": 0.1,
                "tooltip": "shared state only. How much longer than normal a step may get (paper: 3, and 6 on FLUX.1-dev). Higher = the edit is completed more fully. 1 = normal steps."}),
        }}

    RETURN_TYPES = ("GUIDER",)
    FUNCTION = "get_guider"
    CATEGORY = "ZLD/sampling/guiders"
    DESCRIPTION = "VicoEdit: inversion-free editing with an extra visual-context image (FlowEdit-style velocity difference averaged over K noise draws) plus background preservation. The shared-state method is GRAPE (arXiv 2612.46980). Runs its own loop: connect the source latent as latent_image; the sampler input is not used."

    def get_guider(self, model, positive, negative, source_positive, cfg, cfg_source, samples, skip_steps,
                   keep_strength, seed, source_negative=None, edit_mask=None, method="two states (FlowEdit)", max_step_scale=3.0):
        from .edit_guiders import VicoEditGuider as Impl
        g = Impl(model, cfg_source, samples, skip_steps, keep_strength, seed, method.startswith("shared"), max_step_scale)
        conds = {"positive": positive, "negative": negative, "source_positive": source_positive}
        if source_negative is not None:
            conds["source_negative"] = source_negative
        g.inner_set_conds(conds)
        g.set_cfg(cfg)
        g.edit_mask = edit_mask
        return (g,)


# :: ==========================================================================
# :: ==========================================================================
# ::
# :: Divide-and-Denoise Guider
# ::
# :: ==========================================================================
# :: ==========================================================================

class DivideDenoiseGuider:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL", {"tooltip": "Model for every prompt that has no model of its own."}),
            "positive_1": ("CONDITIONING",), "positive_2": ("CONDITIONING",),
            "negative": ("CONDITIONING",),
            "cfg": ("FLOAT", {"default": 4.0, "min": 0.0, "max": 100.0, "step": 0.1, "round": 0.01}),
            "beta": ("FLOAT", {"default": 0.01, "min": 0.0001, "max": 1.0, "step": 0.0005, "round": 0.0001,
                "tooltip": "Temperature of the division (paper 0.01). Lower commits each region to one prompt faster; higher keeps the blend soft and close to the previous step."}),
            "fairness": ("BOOLEAN", {"default": True,
                "tooltip": "Proportional fairness: every prompt gets at least its 1/n share of what it wants. Off lets one prompt take over."}),
            "background_player": ("BOOLEAN", {"default": True,
                "tooltip": "The paper's fictitious player: takes the regions no prompt wants and fills them with the average of all predictions."}),
            "blur": ("INT", {"default": 5, "min": 1, "max": 31, "step": 2, "tooltip": "Smoothing of the utilities (paper: 5)."}),
            "division_end": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01,
                "tooltip": "Re-divide the canvas until this fraction of the steps, then keep the last division (paper: stopping at 30% costs little)."}),
        }, "optional": {
            "positive_3": ("CONDITIONING",), "positive_4": ("CONDITIONING",),
            "model_2": ("MODEL", {"tooltip": "Own model for positive_2 (same latent space). Default: model."}),
            "model_3": ("MODEL",), "model_4": ("MODEL",),
        }}

    RETURN_TYPES = ("GUIDER",)
    FUNCTION = "get_guider"
    CATEGORY = "ZLD/sampling/guiders"
    DESCRIPTION = "Divide-and-Denoise: 2-4 prompts (optionally on different models sharing a latent space) split the canvas every step by a fair-division game over where each one's guidance is strongest."

    def get_guider(self, model, positive_1, positive_2, negative, cfg, beta, fairness, background_player, blur,
                   division_end, positive_3=None, positive_4=None, model_2=None, model_3=None, model_4=None):
        from .multi_model import DivideDenoiseGuider as Impl
        prompts = [(positive_1, None), (positive_2, model_2), (positive_3, model_3), (positive_4, model_4)]
        players, main_conds, extras = [], {}, []
        for i, (p, m) in enumerate(prompts):
            if p is None:
                continue
            if m is None:
                key = "positive" if i == 0 else f"positive_{i + 1}"
                main_conds[key] = p
                players.append(("main", key))
            else:
                players.append(("extra", f"p{i + 1}"))
                extras.append((f"p{i + 1}", m, p))
        g = Impl(model, players, beta, fairness, background_player, blur, division_end)
        g.set_conds(main_conds.get("positive", positive_1), negative)
        extra_main = {k: v for k, v in main_conds.items() if k != "positive"}
        if extra_main:
            g.inner_set_conds(extra_main)
        g.set_cfg(cfg)
        for name, m, p in extras:
            g.add_extra(name, m, p, negative, cfg)
        return (g,)


# :: ==========================================================================
# :: ==========================================================================
# ::
# :: Heterogeneous Expert Guider (HDD)
# ::
# :: ==========================================================================
# :: ==========================================================================

class HeterogeneousExpertGuider:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL", {"tooltip": "Flow-matching model for the high-noise steps."}),
            "positive": ("CONDITIONING",), "negative": ("CONDITIONING",),
            "cfg": ("FLOAT", {"default": 4.0, "min": 0.0, "max": 100.0, "step": 0.1, "round": 0.01}),
            "expert": ("MODEL", {"tooltip": "Model for the low-noise steps: eps-prediction, v-prediction or flow, sharing the VAE latent space."}),
            "expert_cfg": ("FLOAT", {"default": 4.0, "min": 0.0, "max": 100.0, "step": 0.1, "round": 0.01}),
            "switch_sigma": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01,
                "tooltip": "Flow noise level at or below which the expert takes over (paper tau 0.5; 0.2-0.3 favoured image quality, 0.4-0.5 variety)."}),
            "mode": (["switch", "blend"], {"default": "switch",
                "tooltip": "switch: the expert alone below switch_sigma (the paper's setting). blend: mix expert_weight of the expert into the main prediction there."}),
            "expert_weight": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05}),
            "x0_clamp": ("FLOAT", {"default": 20.0, "min": 1.0, "max": 100.0, "step": 0.5,
                "tooltip": "Clamp on the expert's clean-latent estimate (paper: 20 for VAE latents)."}),
            "velocity_scale": ("BOOLEAN", {"default": False,
                "tooltip": "Paper Eq. 30: shrink converted eps-expert velocities by 0.88/0.93/0.96 by noise level (for cosine-schedule experts)."}),
        }, "optional": {
            "expert_positive": ("CONDITIONING", {"tooltip": "Prompt encoded with the expert's own text encoder. Default: positive."}),
            "expert_negative": ("CONDITIONING",),
        }}

    RETURN_TYPES = ("GUIDER",)
    FUNCTION = "get_guider"
    CATEGORY = "ZLD/sampling/guiders"
    DESCRIPTION = "Heterogeneous Decentralized Diffusion: hand the low-noise steps of a flow-matching run to an expert of any parameterisation (eps, v or flow), with the paper's eps-to-velocity conversion."

    def get_guider(self, model, positive, negative, cfg, expert, expert_cfg, switch_sigma, mode, expert_weight,
                   x0_clamp, velocity_scale, expert_positive=None, expert_negative=None):
        from .multi_model import HeterogeneousExpertGuider as Impl
        g = Impl(model, switch_sigma, mode, expert_weight, x0_clamp, velocity_scale)
        g.set_conds(positive, negative)
        g.set_cfg(cfg)
        g.add_extra("expert", expert, expert_positive, expert_negative, expert_cfg)
        return (g,)


# :: ==========================================================================
# :: ==========================================================================
# ::
# :: Stylus: Audio <-> Mel Image + Stylus Style Guider
# ::
# :: ==========================================================================
# :: ==========================================================================

class AudioToMelImage:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "audio": ("AUDIO",),
            "size": ("INT", {"default": 512, "min": 64, "max": 2048, "step": 64}),
            "start_seconds": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 3600.0, "step": 0.1}),
            "seconds": ("FLOAT", {"default": 5.0, "min": 0.5, "max": 60.0, "step": 0.1,
                "tooltip": "Clip length (paper: 5 s, which gives a near-square 512 x 501 mel image)."}),
        }}

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("mel_image",)
    FUNCTION = "convert"
    CATEGORY = "ZLD/audio"
    DESCRIPTION = "Mel spectrogram as an image (Stylus / riffusion settings: 44.1 kHz, 512 HTK mel bins to 10 kHz, n_fft 17640, hop 441, power 0.25), for running image models on music."

    def convert(self, audio, size, start_seconds, seconds):
        from .audio_mel import audio_to_mel_image
        img, _, _ = audio_to_mel_image(audio, size, start_seconds, seconds)
        return (img,)


class MelImageToAudio:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "mel_image": ("IMAGE",),
            "phase_audio": ("AUDIO", {"tooltip": "The clip the content mel was made from: its phase and length are reused (the paper's default)."}),
            "start_seconds": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 3600.0, "step": 0.1}),
            "seconds": ("FLOAT", {"default": 5.0, "min": 0.5, "max": 60.0, "step": 0.1}),
            "phase": (["reference", "griffin-lim"], {"default": "reference",
                "tooltip": "reference: the content clip's phase (keeps its timing and transients). griffin-lim: estimate a phase (32 iterations)."}),
        }}

    RETURN_TYPES = ("AUDIO",)
    FUNCTION = "convert"
    CATEGORY = "ZLD/audio"
    DESCRIPTION = "Turn a (generated) mel image back into audio, using the phase of the original clip."

    def convert(self, mel_image, phase_audio, start_seconds, seconds, phase):
        from .audio_mel import mel_image_to_audio
        return (mel_image_to_audio(mel_image[:1], phase_audio, start_seconds, seconds, phase),)


class AudioToSpectrogramImage:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "audio": ("AUDIO",),
            "start_seconds": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 36000.0, "step": 0.1}),
            "seconds": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 3600.0, "step": 0.1,
                "tooltip": "Clip length. 0 = to the end. Banana Audio's cases are 9-20 s."}),
            "f_max": ("FLOAT", {"default": 5502.0, "min": 500.0, "max": 24000.0, "step": 1.0,
                "tooltip": "Top of the linear frequency axis (reference 5502 Hz = 512 bins of a 2048 STFT at 22.05 kHz). The reference found 11 or 22 kHz squeezes the musical core and loses drums."}),
            "width": ("INT", {"default": 3456, "min": 0, "max": 8192, "step": 8,
                "tooltip": "Picture width (reference 3456). 0 = one pixel per STFT frame. Local editors usually want about 1-2 MP, e.g. 2048 x 683 or 1536 x 512."}),
            "height": ("INT", {"default": 1152, "min": 0, "max": 4096, "step": 8,
                "tooltip": "Picture height (reference 1152, a 3:1 canvas). 0 = one pixel per frequency bin."}),
        }, "optional": {
            "db_min": ("FLOAT", {"default": -88.0, "min": -160.0, "max": 0.0, "step": 1.0, "tooltip": "Level drawn as black."}),
            "db_max": ("FLOAT", {"default": -21.0, "min": -100.0, "max": 20.0, "step": 1.0, "tooltip": "Level drawn as white (louder cells clip)."}),
            "n_fft_22k": ("INT", {"default": 2048, "min": 256, "max": 16384, "step": 2,
                "tooltip": "STFT window at 22.05 kHz; scaled to the clip's own rate so each bin keeps its frequency."}),
            "hop_22k": ("INT", {"default": 204, "min": 16, "max": 4096,
                "tooltip": "STFT hop at 22.05 kHz (reference 204 = 9.25 ms), scaled to the clip's rate."}),
        }}

    RETURN_TYPES = ("IMAGE", "ZLD_SPECTROGRAM", "STRING")
    RETURN_NAMES = ("image", "spectrogram", "axes_text")
    FUNCTION = "convert"
    CATEGORY = "ZLD/audio"
    DESCRIPTION = ("Spectrogram Image Bridge, step 1: a linear-frequency grayscale spectrogram picture (Banana Audio settings: "
                   "0-5502 Hz, -88..-21 dB, low frequencies at the bottom, 3456 x 1152) for an image editing model. "
                   "The spectrogram output carries the clip and settings to the reconstruct nodes.")

    def convert(self, audio, start_seconds, seconds, f_max, width, height, db_min=-88.0, db_max=-21.0,
                n_fft_22k=2048, hop_22k=204):
        from .spectro_bridge import audio_to_spectrogram_image, _axes
        img, spec = audio_to_spectrogram_image(audio, start_seconds=start_seconds, seconds=seconds, f_max=f_max,
                                               n_fft_ref=n_fft_22k, hop_ref=hop_22k, db_min=db_min, db_max=db_max,
                                               width=width, height=height)
        spec["width"], spec["height"] = img.shape[2], img.shape[1]
        print(f"[SpectroBridge] {spec['duration']:.2f}s @ {spec['sample_rate']} Hz, {spec['n_bins']} bins to "
              f"{spec['f_max']:.0f} Hz x {spec['frames']} frames -> {img.shape[2]}x{img.shape[1]}")
        return (img, spec, f"{spec['duration']:.2f}-second spectrogram: {_axes(spec)}")


class SpectrogramEditPrompt:
    @classmethod
    def INPUT_TYPES(cls):
        from .spectro_bridge import PROMPT_TASKS
        return {"required": {
            "spectrogram": ("ZLD_SPECTROGRAM",),
            "task": (PROMPT_TASKS, {"default": "stage1_color",
                "tooltip": "stage1_color: paint each source a colour. stage2_isolate: extract one stem (images: original + colour map). bleed_removal: erase another stem's bleed. pitch/chord_readout: annotate notes. blind_discovery: let the model find the sources. custom_edit: your instruction."}),
            "stems": ("STRING", {"multiline": True, "default": "Vocals: gold\nPiano: blue\nDrums & Percussion: cyan",
                "tooltip": "One 'Name: colour' per line (reference colours: gold vocals, blue piano, cyan drums)."}),
        }, "optional": {
            "target_stem": ("STRING", {"default": "", "tooltip": "stage2 / bleed / readout: the stem to keep (default: first line)."}),
            "bleed_stem": ("STRING", {"default": "", "tooltip": "bleed_removal: the stem whose bleed to erase."}),
            "instruction": ("STRING", {"multiline": True, "default": "", "tooltip": "custom_edit: what to change, e.g. 'Erase the broadband noise floor between the notes.'"}),
        }}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("prompt",)
    FUNCTION = "build"
    CATEGORY = "ZLD/audio"
    DESCRIPTION = "Fills in Banana Audio's editing prompts (MIT) with the clip's length and frequency axis, for the image editor's text input."

    def build(self, spectrogram, task, stems, target_stem="", bleed_stem="", instruction=""):
        from .spectro_bridge import build_prompt
        return (build_prompt(spectrogram, task, stems, target_stem, bleed_stem, instruction),)


class SpectrogramStemsToAudio:
    @classmethod
    def INPUT_TYPES(cls):
        from .spectro_bridge import WIENER_MODES, HIGH_BAND_MODES
        return {"required": {
            "spectrogram": ("ZLD_SPECTROGRAM", {"tooltip": "From Audio to Spectrogram Image (the mix)."}),
            "stem_images": ("IMAGE", {"tooltip": "One grayscale stem picture per batch item (join them with Image Batch), in stem order. Any size: resized back to the STFT grid."}),
            "mode": (WIENER_MODES, {"default": "wiener2",
                "tooltip": "wiener2: generalized Wiener mask p=2 (reference default; stems sum to the mix, no duplicated transients). norm: p=1. wiener4: stronger stem dominance. direct: each picture's own gain, no sharing. cap1: rescale only where gains sum above 1."}),
            "high_band": (HIGH_BAND_MODES, {"default": "drop",
                "tooltip": "Above f_max. drop: stems lose it (reference). residual: it goes to the residual output. extend: each stem keeps its top-row share."}),
        }, "optional": {
            "gain_max": ("FLOAT", {"default": 1.5, "min": 0.1, "max": 10.0, "step": 0.05, "tooltip": "Clip on picture/mix gain (reference 1.5)."}),
            "black_floor": ("FLOAT", {"default": 0.008, "min": 0.0, "max": 0.2, "step": 0.001, "tooltip": "Pixels darker than this are silent (reference 2/255)."}),
        }}

    RETURN_TYPES = ("AUDIO", "AUDIO", "AUDIO", "AUDIO", "AUDIO", "AUDIO")
    RETURN_NAMES = ("stems", "residual", "stem_1", "stem_2", "stem_3", "stem_4")
    FUNCTION = "convert"
    CATEGORY = "ZLD/audio"
    DESCRIPTION = ("Spectrogram Image Bridge, last step: rebuild stems from edited stem pictures with the mix's own STFT "
                   "(phase, stereo) and a generalized Wiener mask. 'stems' is a batch (Save Audio writes one file per stem); "
                   "residual = whatever no stem took.")

    def convert(self, spectrogram, stem_images, mode, high_band, gain_max=1.5, black_floor=2.0 / 255.0):
        from .spectro_bridge import stems_to_audio, to_audio_dict
        stems, residual, masks = stems_to_audio(stem_images, spectrogram, mode, high_band, gain_max, black_floor)
        sr = spectrogram["sample_rate"]
        mix_e = float((spectrogram["waveform"] ** 2).sum()) + 1e-12
        share = ", ".join(f"{100 * float((s ** 2).sum()) / mix_e:.1f}%" for s in stems)
        print(f"[SpectroBridge] {stems.shape[0]} stems ({mode}, high band {high_band}); energy share {share}; "
              f"residual {100 * float((residual ** 2).sum()) / mix_e:.1f}%")
        silent = stems[0] * 0
        singles = [to_audio_dict(stems[i] if i < stems.shape[0] else silent, sr) for i in range(4)]
        return (to_audio_dict(stems, sr), to_audio_dict(residual, sr), *singles)


class SpectrogramImageToAudio:
    @classmethod
    def INPUT_TYPES(cls):
        from .spectro_bridge import HIGH_BAND_MODES
        return {"required": {
            "spectrogram": ("ZLD_SPECTROGRAM", {"tooltip": "From Audio to Spectrogram Image (the original clip)."}),
            "image": ("IMAGE", {"tooltip": "The edited spectrogram picture (first batch item is used)."}),
            "magnitude": (["mask", "image"], {"default": "mask",
                "tooltip": "mask: scale the original STFT by picture/original (clean for removals: denoise, erase a part). image: use the picture's magnitude as is (needed when the edit ADDS sound)."}),
            "phase": (["mix", "griffin-lim"], {"default": "mix",
                "tooltip": "mix: the clip's own phase (keeps timing and transients). griffin-lim: estimate a phase from the magnitude (the reference uses it for inserted sounds)."}),
            "high_band": (HIGH_BAND_MODES, {"default": "extend",
                "tooltip": "Above f_max. extend: keep the original scaled by the top-row gain (mask) or unchanged (image). drop: remove it. residual: same as extend here."}),
        }, "optional": {
            "gain_max": ("FLOAT", {"default": 1.0, "min": 0.1, "max": 10.0, "step": 0.05, "tooltip": "mask: clip on picture/original gain. Above 1 lets an edit make cells louder."}),
            "griffin_lim_iters": ("INT", {"default": 32, "min": 1, "max": 500}),
        }}

    RETURN_TYPES = ("AUDIO",)
    FUNCTION = "convert"
    CATEGORY = "ZLD/audio"
    DESCRIPTION = "Spectrogram Image Bridge: one edited spectrogram picture back to audio (denoise, remove a part, insert a sound)."

    def convert(self, spectrogram, image, magnitude, phase, high_band, gain_max=1.0, griffin_lim_iters=32):
        from .spectro_bridge import image_to_audio, to_audio_dict
        y = image_to_audio(image[0], spectrogram, magnitude, phase, high_band, gain_max, griffin_lim_iters)
        return (to_audio_dict(y, spectrogram["sample_rate"]),)


class StylusGuider:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL", {"tooltip": "Paper: SD 1.5 on mel images (SDXL failed). Works on any model with self-attention."}),
            "positive": ("CONDITIONING", {"tooltip": "Paper: an empty prompt."}),
            "style_latent": ("LATENT", {"tooltip": "The style example, same size as the content latent (latent_image)."}),
            "gamma": ("FLOAT", {"default": 0.75, "min": 0.0, "max": 1.0, "step": 0.05,
                "tooltip": "Query preservation: share of the content's own queries (paper 0.75). Higher keeps more of the content."}),
            "alpha": ("FLOAT", {"default": 0.9, "min": 0.0, "max": 1.5, "step": 0.05,
                "tooltip": "Style guidance: 0 = content attention only, 1 = style keys/values only (paper 0.9)."}),
            "temperature": ("FLOAT", {"default": 1.0, "min": 0.5, "max": 3.0, "step": 0.05,
                "tooltip": "Attention temperature on the mixed queries (paper's results: 1.0; StyleID default 1.5)."}),
            "layer_fraction": ("FLOAT", {"default": 0.375, "min": 0.05, "max": 1.0, "step": 0.025,
                "tooltip": "Last fraction of the self-attention sites that get the swap. 0.375 is SD 1.5's decoder blocks 6-11, the paper's choice."}),
            "adain": ("BOOLEAN", {"default": True, "tooltip": "Match the starting noise's statistics to the inverted style (paper default on)."}),
        }, "optional": {
            "start_percent": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01,
                "tooltip": "First step that gets the style injection, as a fraction of the steps (0 = first step). Raising it lets the early, high-noise steps keep the content's layout / melody."}),
            "end_percent": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01,
                "tooltip": "Last step that gets the injection (1 = last step). Lowering it lets the final steps clean up detail without the style."}),
            "ramp": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 0.5, "step": 0.01,
                "tooltip": "Fade width outside the window: the injection strength falls from full at the edge to 0 over this fraction of the steps. 0 = hard edges. Ignored inside a Ranged Guider."}),
        }}

    RETURN_TYPES = ("GUIDER",)
    FUNCTION = "get_guider"
    CATEGORY = "ZLD/sampling/guiders"
    DESCRIPTION = "Stylus: training-free style transfer by self-attention key/value injection, recorded while inverting the content and style latents. Made for mel-spectrogram images (music style transfer). Runs its own loop: connect the content latent as latent_image; the sampler input is not used."

    def get_guider(self, model, positive, style_latent, gamma, alpha, temperature, layer_fraction, adain,
                   start_percent=0.0, end_percent=1.0, ramp=0.0):
        from .edit_guiders import StylusGuider as Impl
        g = Impl(model, gamma, alpha, temperature, layer_fraction, adain, start_percent, end_percent, ramp)
        g.inner_set_conds({"positive": positive})
        g.set_cfg(1.0)
        g.style = style_latent["samples"]
        return (g,)


# :: ==========================================================================
# :: ==========================================================================
# ::
# :: Loop Blocks (hidden-state refinement)
# ::
# :: ==========================================================================
# :: ==========================================================================

class LoopBlocks:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "blocks": ("STRING", {"default": "auto",
                "tooltip": "Blocks to loop: 'auto' (about 37-87% of the depth, the paper's 12-27 of 32), 'all', or indices like '12-27' or '20,22-25'. Counted over all main blocks in order (Flux: double then single)."}),
            "loops": ("INT", {"default": 4, "min": 1, "max": 16, "tooltip": "K re-runs per block (paper 4; most of the gain is already there at 2)."}),
            "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 3.0, "step": 0.05,
                "tooltip": "lambda: total loop strength; each round moves 1/K of the way (paper 1.0)."}),
            "start_percent": _pct(0.0, "First fraction of the run that is looped."),
            "end_percent": _pct(0.5, "Last fraction of the run that is looped (paper 0.5; early windows beat late ones)."),
            "loop_guidance": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 12.0, "step": 0.1,
                "tooltip": "1.0 = off. Above 1: v_base + g (v_loop - v_base), two forwards per call inside the window (paper 2-3)."}),
        }, "optional": {
            "token_budget": ("FLOAT", {"default": 1.0, "min": 0.02, "max": 1.0, "step": 0.01,
                "tooltip": "C-Looped-DiTs: 1.0 = loop every token. Below 1: the first round is dense, the other rounds run on this fraction of tokens (low-complexity regions merged; paper's sweet spot 1/8 = 0.125). Saves compute on loops 2..K."}),
            "complexity": (["x0 entropy", "loop change"], {"default": "x0 entropy",
                "tooltip": "How regions are ranked for the token budget: patch entropy of the previous step's x0 (the paper's measure, on latents) or how much the first round changed each token."}),
            "carry": (["off", "full", "adaptive"], {"default": "off",
                "tooltip": "Don't Restart the Loop: start each step's loop from where the previous step's loop ended. full = whole carry; adaptive = per token, less carry where the input changed most."}),
            "carry_loops": ("INT", {"default": 0, "min": 0, "max": 16,
                "tooltip": "Rounds to run when a carry is available (0 = same as loops). The carry starts nearer the loop's end point, so fewer rounds are needed (paper: 2 instead of 8)."}),
        }}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "ZLD/model_patches"
    DESCRIPTION = "Training-free hidden-state refinement (looped flow matching): re-run chosen transformer blocks on their own output K times with a damped update, early in sampling. Optional token budget (compressed loops) and cross-step loop carry."

    def patch(self, model, blocks, loops, strength, start_percent, end_percent, loop_guidance,
              token_budget=1.0, complexity="x0 entropy", carry="off", carry_loops=0):
        from .loop_blocks import apply_loop
        return (apply_loop(model, blocks, loops, strength, start_percent, end_percent, loop_guidance,
                           token_budget, complexity, carry, carry_loops),)


# :: ==========================================================================
# :: ==========================================================================
# ::
# :: RefAM Segment
# ::
# :: ==========================================================================
# :: ==========================================================================

class RefAMSegment:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL", {"tooltip": "MOSS, Qwen-Image 2.1, LTX-2, MiniMax H3, or another DiT / UNet with text attention."}),
            "clip": ("CLIP",),
            "latent": ("LATENT", {"tooltip": "The encoded image or video to segment (VAE Encode)."}),
            "expression": ("STRING", {"default": "the dog on the left", "multiline": False,
                "tooltip": "Referring expression: what to find."}),
            "caption": ("STRING", {"default": "", "multiline": True, "tooltip": "Optional caption of the whole image (the paper uses one)."}),
            "magnets": ("STRING", {"default": ". _ with to and pink a the but blue green white sky field wall grass",
                "tooltip": "Stop words and colours appended to soak up background attention; never part of the map."}),
            "noise_levels": ("STRING", {"default": "0.59, 0.47",
                "tooltip": "Sigmas the image is noised to, one model pass each (paper, FLUX: about 0.59 and 0.47)."}),
            "blocks": ("STRING", {"default": "auto", "tooltip": "Blocks whose attention is read: 'auto' (middle of the depth), 'all', or indices like '4-18'."}),
            "threshold": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "Heatmap level for the binary mask."}),
            "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff}),
        }, "optional": {
            "image": ("IMAGE", {"tooltip": "Only used for the output size."}),
        }}

    RETURN_TYPES = ("MASK", "MASK", "STRING")
    RETURN_NAMES = ("heatmap", "mask", "point")
    FUNCTION = "segment"
    CATEGORY = "ZLD/conditioning"
    DESCRIPTION = "RefAM: zero-shot referring segmentation from the diffusion model's own text attention, with stop-word 'attention magnets'. Outputs a heatmap, a thresholded mask and the peak point (x, y) for SAM."

    def segment(self, model, clip, latent, expression, caption, magnets, noise_levels, blocks, threshold, seed, image=None):
        from .refam import refam_segment
        hw = (image.shape[1], image.shape[2]) if image is not None else None
        heat, mask, pt = refam_segment(model, clip, latent, caption, expression, magnets, noise_levels, blocks, seed,
                                       threshold, hw)
        return (heat, mask, pt)


# :: ==========================================================================
# :: ==========================================================================
# ::
# :: EVS (Encapsulated Video Synthesizer)
# ::
# :: ==========================================================================
# :: ==========================================================================

class EncapsulatedVideoRefine:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "frames": ("IMAGE", {"tooltip": "The video to refine."}),
            "image_model": ("MODEL",), "image_positive": ("CONDITIONING",), "image_negative": ("CONDITIONING",),
            "image_vae": ("VAE",),
            "image_cfg": ("FLOAT", {"default": 4.0, "min": 0.0, "max": 100.0, "step": 0.1}),
            "video_model": ("MODEL",), "video_positive": ("CONDITIONING",), "video_negative": ("CONDITIONING",),
            "video_vae": ("VAE",),
            "video_cfg": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 100.0, "step": 0.1}),
            "image_steps": ("INT", {"default": 30, "min": 2, "max": 200}),
            "image_denoise": ("FLOAT", {"default": 0.6, "min": 0.05, "max": 1.0, "step": 0.01,
                "tooltip": "Share of the image schedule that runs (the official config skips 40%, so 0.6)."}),
            "switch_steps": ("INT", {"default": 8, "min": 1, "max": 100,
                "tooltip": "Image steps left when the video model takes over (paper/code: 8). More = earlier hand-over: better consistency, less image-model detail."}),
            "video_steps": ("INT", {"default": 10, "min": 1, "max": 200, "tooltip": "Length of the video model's schedule."}),
            "video_denoise": ("FLOAT", {"default": 0.6, "min": 0.05, "max": 1.0, "step": 0.01,
                "tooltip": "Where in the video schedule the pass starts (code: skips 40%). Higher removes more flicker but pulls toward the video model's look."}),
            "video_run_steps": ("INT", {"default": 2, "min": 1, "max": 100, "tooltip": "Video model steps actually run (paper n_V = 2)."}),
            "renoise": (["random", "inversion"], {"default": "random",
                "tooltip": "How the video result goes back to the switch point: fresh noise (SDEdit) or an inversion with the image model (the official code)."}),
            "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff}),
            "frame_batch": ("INT", {"default": 4, "min": 1, "max": 256, "tooltip": "Frames per image-model batch."}),
            "same_noise": ("BOOLEAN", {"default": True, "tooltip": "Use the same noise on every frame for the image model (less flicker)."}),
        }}

    RETURN_TYPES = ("IMAGE", "LATENT")
    FUNCTION = "refine"
    CATEGORY = "ZLD/sampling"
    DESCRIPTION = "EVS: refine a video with an image model, with a short video-model pass encapsulated in the middle for temporal consistency (image -> [video] -> image). Any image and video model: frames are decoded and re-encoded at each hand-over."

    def refine(self, frames, image_model, image_positive, image_negative, image_vae, image_cfg, video_model,
               video_positive, video_negative, video_vae, video_cfg, image_steps, image_denoise, switch_steps,
               video_steps, video_denoise, video_run_steps, renoise, seed, frame_batch, same_noise):
        from .evs import evs_refine
        img, lat = evs_refine(frames, image_model, image_positive, image_negative, image_vae, image_cfg,
                              video_model, video_positive, video_negative, video_vae, video_cfg,
                              image_steps, image_denoise, switch_steps, video_steps, video_denoise, video_run_steps,
                              renoise, seed, frame_batch, same_noise)
        return (img, {"samples": lat})




# :: ==========================================================================
# :: ==========================================================================
# ::
# :: Search: NR-SMC, recycling (GEARS)
# ::
# :: ==========================================================================
# :: ==========================================================================

def _scorer_inputs():
    from .seed_search import SCORERS
    return ([s for s in SCORERS if "LiveSeed" not in s], {"default": SCORERS[0],
        "tooltip": "How candidates are ranked from their x0 prediction (local proxies for the papers' reward models). latent detail: no decode. decoded detail: VAE decode + sharpness. clip vision reference: decode + CLIP-vision similarity to reference_image."})


class NRSMCSampler:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "particles": ("INT", {"default": 4, "min": 1, "max": 32, "tooltip": "N trajectories (paper 4). Cost is about N normal runs; they run one after another."}),
            "lam": ("FLOAT", {"default": 10.0, "min": 0.0, "max": 100.0, "step": 0.5,
                "tooltip": "lambda, how hard the reward tilts the particle weights (paper 10). 0 = no selection, only rejuvenation."}),
            "check_every": ("INT", {"default": 5, "min": 1, "max": 100, "tooltip": "Score and maybe resample every n steps (paper: every 5 of 50)."}),
            "start_percent": _pct(0.1, "First check, as a fraction of the steps (paper 5/50)."),
            "end_percent": _pct(0.7, "Last check (paper 35/50)."),
            "ess_threshold": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05,
                "tooltip": "Resample when the effective sample size drops below this fraction of N (paper code 0.5). 1.0 = resample at every check."}),
            "rejuvenate": ("BOOLEAN", {"default": True,
                "tooltip": "Redraw the noise of every particle at each check: x = (1-s) x0 + s eps. Keeps resampled copies from collapsing onto the same image."}),
            "scorer": _scorer_inputs(),
            "output": (["best particle", "all particles (batch)"], {"default": "best particle"}),
        }, "optional": {
            "vae": ("VAE",), "clip_vision": ("CLIP_VISION",), "reference_image": ("IMAGE",),
            "recycler": ("ZLD_RECYCLER", {"tooltip": "GEARS recycling: particles resampling would drop come back with a repaired prompt instead."}),
            "motion_gate": ("ZLD_MOTION_GATE", {"tooltip": "Motion Floor: video particles whose x0 barely moves get no resampling weight (The Inactivity Shortcut)."}),
            "custom_scorer": ("ZLD_SCORER", {"tooltip": "A scorer from another node (for example Event Order Verifier). Replaces the scorer chosen above."}),
            "rejuvenate_steer_k": ("INT", {"default": 1, "min": 1, "max": 256,
                "tooltip": "Zero-call steered noise for rejuvenation: copies of one ancestor pick, per latent site, the noise draw (best of K) least aligned with the noise its siblings got, so duplicates spread out. 1 = plain draws."}),
            "log_tag": _log_tag_input(),
        }}

    RETURN_TYPES = ("SAMPLER",)
    FUNCTION = "get"
    CATEGORY = "ZLD/sampling/samplers"
    DESCRIPTION = "Noise-Rejuvenated SMC: N particles with reward-tilted resampling and fresh noise at every check. Euler steps; works with any guider."

    def get(self, particles, lam, check_every, start_percent, end_percent, ess_threshold, rejuvenate, scorer, output,
            vae=None, clip_vision=None, reference_image=None, recycler=None, motion_gate=None, custom_scorer=None,
            rejuvenate_steer_k=1, log_tag=""):
        from .search import NRSMCSampler as Impl
        from .seed_search import Scorer
        sc = custom_scorer if custom_scorer is not None else Scorer(scorer, None, vae, clip_vision, reference_image)
        return (Impl(particles, lam, check_every, start_percent, end_percent, ess_threshold, rejuvenate,
                     sc, output, recycler, motion_gate=motion_gate, steer_k=rejuvenate_steer_k, log_tag=log_tag),)


class SearchRecycler:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "count": ("INT", {"default": 1, "min": 0, "max": 16,
                "tooltip": "Losers recycled per ranking (GEARS: half of the ranked pool). They come back re-noised to the current noise level."}),
            "mode": (["re-noise only", "repair conditioning", "VLM repair"], {"default": "VLM repair",
                "tooltip": "re-noise only: same prompt, fresh noise. repair conditioning: switch to repair_positive. VLM repair: the model's own text encoder looks at the loser and rewrites the prompt."}),
            "prompt": ("STRING", {"multiline": True, "default": "", "tooltip": "VLM repair: the original prompt text."}),
            "max_tokens": ("INT", {"default": 160, "min": 16, "max": 1024}),
            "sigma_split": _pct(0.5, "Above this noise level the repair focuses on layout and motion, below it on detail (GEARS: motion at high noise, visual quality at low)."),
        }, "optional": {
            "repair_positive": ("CONDITIONING", {"tooltip": "repair conditioning mode: the prompt recycled candidates continue with."}),
            "clip": ("CLIP", {"tooltip": "VLM repair: a text encoder that can look at images and generate (Qwen3.5 for MOSS, Gemma 3 for LTX-2, Qwen3-VL for Qwen-Image 2.1 / H3)."}),
            "vae": ("VAE", {"tooltip": "VLM repair: decodes the loser for the VLM."}),
            "steer_k": ("INT", {"default": 1, "min": 1, "max": 256,
                "tooltip": "Seed Pruning only. Zero-call steered noise: a recycled loser's fresh noise is picked, per latent site, as the best of K draws toward the winners' mean x0. 1 = plain draw."}),
            "event_repair": ("BOOLEAN", {"default": False,
                "tooltip": "With an Event Order Verifier as the search scorer and a Timed Prompt Guider: a recycled candidate gets its event windows moved to fix the order the verifier saw, instead of (or before) a prompt repair."}),
            "log_tag": _log_tag_input(),
        }}

    RETURN_TYPES = ("ZLD_RECYCLER",)
    FUNCTION = "get"
    CATEGORY = "ZLD/sampling/samplers"
    DESCRIPTION = "GEARS candidate recycling for the search samplers (Seed Pruning, NR-SMC): losing candidates are re-noised and continued with a repaired prompt instead of being thrown away."

    def get(self, count, mode, prompt, max_tokens, sigma_split, repair_positive=None, clip=None, vae=None, steer_k=1,
            event_repair=False, log_tag=""):
        from .search import Recycler
        if mode == "repair conditioning" and repair_positive is None:
            raise ValueError("Search Recycler: 'repair conditioning' needs repair_positive.")
        r = Recycler(count, mode, repair_positive, clip, vae, prompt, max_tokens, sigma_split, steer_k=steer_k,
                     log_tag=log_tag)
        r.event_repair = bool(event_repair)
        return (r,)


# :: ==========================================================================
# :: ==========================================================================
# ::
# :: Speculative Draft Guider
# ::
# :: ==========================================================================
# :: ==========================================================================

class SpeculativeDraftGuider:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL", {"tooltip": "The large model (the one whose result you want)."}),
            "positive": ("CONDITIONING",), "negative": ("CONDITIONING",),
            "cfg": ("FLOAT", {"default": 4.0, "min": 0.0, "max": 100.0, "step": 0.1, "round": 0.01}),
            "draft_model": ("MODEL", {"tooltip": "A small model with the same latent space (MOSS + FLUX.2 Klein, LTX-2 + LTX-2 distilled, a base + its distilled LoRA)."}),
            "draft_cfg": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 100.0, "step": 0.1, "round": 0.01}),
            "block": ("INT", {"default": 3, "min": 1, "max": 32, "tooltip": "Steps drafted before the large model checks."}),
            "max_block": ("INT", {"default": 6, "min": 1, "max": 64, "tooltip": "The block grows by one after each accepted draft, up to this."}),
            "tolerance": ("FLOAT", {"default": 0.15, "min": 0.0, "max": 2.0, "step": 0.01,
                "tooltip": "Accept a draft when |v_large - v_small| / |v_large| at its end point is at most this. Lower = closer to the large model, fewer savings."}),
            "large_fraction": _pct(0.25, "Fraction of the first steps always run by the large model (layout is decided there)."),
        }, "optional": {
            "draft_positive": ("CONDITIONING", {"tooltip": "Prompt for the draft model's own text encoder. Default: positive."}),
            "draft_negative": ("CONDITIONING",),
        }}

    RETURN_TYPES = ("GUIDER",)
    FUNCTION = "get_guider"
    CATEGORY = "ZLD/sampling/guiders"
    DESCRIPTION = "Speculative drafting: a small model drafts blocks of steps, the large model checks each block once at its end and continues from it if the two agree. Runs its own Euler loop; the sampler input is not used."

    def get_guider(self, model, positive, negative, cfg, draft_model, draft_cfg, block, max_block, tolerance,
                   large_fraction, draft_positive=None, draft_negative=None):
        from .multi_model import SpeculativeDraftGuider as Impl
        g = Impl(model, block, max_block, tolerance, large_fraction)
        g.set_conds(positive, negative)
        g.set_cfg(cfg)
        g.add_extra("draft", draft_model, draft_positive, draft_negative, draft_cfg)
        return (g,)


# :: ==========================================================================
# :: ==========================================================================
# ::
# :: SoftPAG / HeadHunter, ERG, Mixture of Guidance, ZeResFDG
# ::
# :: ==========================================================================
# :: ==========================================================================

class SoftPAGGuider:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",), "positive": ("CONDITIONING",), "negative": ("CONDITIONING",),
            "cfg": ("FLOAT", {"default": 3.0, "min": 0.0, "max": 100.0, "step": 0.1, "round": 0.01}),
            "heads": ("STRING", {"default": "8-12",
                "tooltip": "Which attention heads are perturbed: 'layer:head' pairs ('11:15, 1:10'), whole layers ('7', '8-12'), or 'all'. HeadHunter Search finds a list for your model."}),
            "softness": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05,
                "tooltip": "u in A' = (1-u) A + u I. 1.0 is full PAG (identity attention). Paper: 0.25 for search, 0.5 to remove artifacts."}),
            "pag_scale": ("FLOAT", {"default": 3.0, "min": 0.0, "max": 20.0, "step": 0.1, "tooltip": "Weight of (c - c_perturbed) (paper: CFG 3 + HeadHunter 3)."}),
            "start_percent": _pct(0.0, "First fraction of steps with the perturbed pass."),
            "end_percent": _pct(1.0, "Last fraction of steps with it."),
        }}

    RETURN_TYPES = ("GUIDER",)
    FUNCTION = "get_guider"
    CATEGORY = "ZLD/sampling/guiders"
    DESCRIPTION = "HeadHunter / SoftPAG: perturbed-attention guidance per head, with the perturbation strength set continuously. pred = u + cfg (c - u) + pag (c - c_perturbed); 3 calls per step."

    def get_guider(self, model, positive, negative, cfg, heads, softness, pag_scale, start_percent, end_percent):
        from .perturb_guidance import SoftPAGGuider as Impl
        g = Impl(model, heads, softness, pag_scale, start_percent, end_percent)
        g.set_conds(positive, negative)
        g.set_cfg(cfg)
        return (g,)


class HeadHunterSearch:
    @classmethod
    def INPUT_TYPES(cls):
        from .seed_search import SCORERS
        return {"required": {
            "model": ("MODEL",), "positive": ("CONDITIONING",), "negative": ("CONDITIONING",),
            "latent": ("LATENT", {"tooltip": "Empty latent at a small size; the search makes many short runs."}),
            "scorer": _scorer_inputs(),
            "layers": ("STRING", {"default": "auto", "tooltip": "Layers searched: auto (middle-late), 'all', or '4-12'."}),
            "heads_per_layer": ("INT", {"default": 4, "min": 0, "max": 64, "tooltip": "Random subset of heads per layer to try (0 = all; paper: all heads, 3 GPU-hours on SD3)."}),
            "seeds": ("INT", {"default": 2, "min": 1, "max": 32, "tooltip": "M (prompt, seed) pairs averaged per candidate head (paper 20)."}),
            "steps": ("INT", {"default": 8, "min": 2, "max": 50}),
            "cfg": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 100.0, "step": 0.1, "tooltip": "CFG during the search (paper code: 0, i.e. PAG only)."}),
            "pag_scale": ("FLOAT", {"default": 3.0, "min": 0.0, "max": 20.0, "step": 0.1}),
            "softness": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "u during the search (paper code 1.0)."}),
            "top_k": ("INT", {"default": 4, "min": 1, "max": 64, "tooltip": "Heads added per round (paper: 24 for general quality, 3 for style)."}),
            "rounds": ("INT", {"default": 1, "min": 1, "max": 10, "tooltip": "Greedy rounds (paper 1 general, 5 style)."}),
        }, "optional": {"vae": ("VAE",), "clip_vision": ("CLIP_VISION",), "reference_image": ("IMAGE",)}}

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("heads", "log")
    FUNCTION = "search"
    CATEGORY = "ZLD/utils"
    DESCRIPTION = "HeadHunter: greedy search for the attention heads whose perturbation most improves the score. Output goes into SoftPAG Guider's heads. Slow: candidates x seeds short runs per round."

    def search(self, model, positive, negative, latent, scorer, layers, heads_per_layer, seeds, steps, cfg, pag_scale,
               softness, top_k, rounds, vae=None, clip_vision=None, reference_image=None):
        from .perturb_guidance import head_hunter_search
        from .seed_search import Scorer
        sc = Scorer(scorer, None, vae, clip_vision, reference_image)
        spec, log = head_hunter_search(model, positive, negative, latent, sc, list(range(seeds)), steps, cfg,
                                       pag_scale, softness, top_k, rounds, layers, heads_per_layer)
        return (spec, log)


class ERGTextEncode:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "clip": ("CLIP",),
            "text": ("STRING", {"multiline": True, "dynamicPrompts": True}),
            "temperature": ("FLOAT", {"default": 0.1, "min": 0.001, "max": 1.0, "step": 0.001,
                "tooltip": "tau_c: text-encoder attention logits are multiplied by this (paper: 0.1 on SD3's encoders, 0.01 on their Llama/T5)."}),
            "skip_layers": ("INT", {"default": 1, "min": 0, "max": 128, "tooltip": "Leave the first n attention layers unchanged (paper: from layer 1)."}),
        }}

    RETURN_TYPES = ("CONDITIONING",)
    RETURN_NAMES = ("weak_positive",)
    FUNCTION = "encode"
    CATEGORY = "ZLD/conditioning"
    DESCRIPTION = "C-ERG: encode the positive prompt with flattened (high-entropy) text-encoder attention, for ERG Guider's weak branch."

    def encode(self, clip, text, temperature, skip_layers):
        from .perturb_guidance import encode_with_te_temperature
        cond, _ = encode_with_te_temperature(clip, text, temperature, skip_layers)
        return (cond,)


class ERGGuider:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",), "positive": ("CONDITIONING",),
            "scale": ("FLOAT", {"default": 3.0, "min": 0.0, "max": 30.0, "step": 0.1, "tooltip": "w in weak + w (c - weak) (paper 3 or 5). Replaces CFG."}),
            "attention_temperature": ("FLOAT", {"default": 0.01, "min": 0.0, "max": 1.0, "step": 0.001,
                "tooltip": "tau: attention logits of the weak branch x tau (paper 0.01 = near-uniform attention)."}),
            "blocks": ("STRING", {"default": "auto", "tooltip": "Blocks with the temperature (paper: SD3 blocks 6-8 of 24, MMDiT 10-17 of 38). auto = the middle-late blocks."}),
            "kappa": _pct(0.2, "The attention temperature applies only once sigma < 1 - kappa (paper 0.2 on SD3; 0.2-0.4)."),
        }, "optional": {
            "weak_positive": ("CONDITIONING", {"tooltip": "From ERG Text Encode (C-ERG). Default: the positive itself."}),
        }}

    RETURN_TYPES = ("GUIDER",)
    FUNCTION = "get_guider"
    CATEGORY = "ZLD/sampling/guiders"
    DESCRIPTION = "Entropy Rectifying Guidance: the weak prediction is the positive prompt with flattened attention (and optionally a prompt encoded with flattened text-encoder attention). No negative prompt; 2 calls per step."

    def get_guider(self, model, positive, scale, attention_temperature, blocks, kappa, weak_positive=None):
        from .perturb_guidance import ERGGuider as Impl
        g = Impl(model, attention_temperature, blocks, kappa, scale)
        conds = {"positive": positive}
        if weak_positive is not None:
            conds["weak_positive"] = weak_positive
        g.inner_set_conds(conds)
        g.set_cfg(scale)
        return (g,)


class MixtureOfGuidanceGuider:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",), "positive": ("CONDITIONING",), "negative": ("CONDITIONING",),
            "mode": (["HG (4 passes)", "PG (3 passes)"], {"default": "HG (4 passes)",
                "tooltip": "HG: CFG over the two autoguidance results (best in the paper). PG: CFG + one autoguidance term."}),
            "w1": ("FLOAT", {"default": 4.0, "min": 0.0, "max": 30.0, "step": 0.1, "tooltip": "HG: conditional autoguidance (paper T2A 4.0, music 1.6). PG: CFG weight (4.6)."}),
            "w2": ("FLOAT", {"default": 3.3, "min": 0.0, "max": 30.0, "step": 0.1, "tooltip": "HG: unconditional autoguidance (paper T2A 3.3, music 1.6). PG: autoguidance weight (0.2)."}),
            "w3": ("FLOAT", {"default": 1.2, "min": 0.0, "max": 30.0, "step": 0.1, "tooltip": "HG only: CFG between the two (paper 1.2)."}),
            "self_weak_heads": ("STRING", {"default": "auto-middle",
                "tooltip": "Without weak_model: the weak model is this model with SoftPAG on these layers ('8-12', 'all', 'auto-middle'). Experimental; not in the paper."}),
            "self_weak_softness": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05}),
        }, "optional": {
            "weak_model": ("MODEL", {"tooltip": "The 'bad' model: an earlier checkpoint (paper), a lower-precision copy, or the base without a LoRA."}),
            "start_percent": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01,
                "tooltip": "First step that uses the mixture, as a fraction of the steps (0 = first step). Steps outside the window run plain CFG and skip the weak model's 1-2 calls."}),
            "end_percent": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01,
                "tooltip": "Last step that uses the mixture (1 = last step)."}),
            "outside_cfg": ("FLOAT", {"default": -1.0, "min": -1.0, "max": 100.0, "step": 0.1,
                "tooltip": "CFG used outside the window. -1 = what the mixture reduces to without a weak model: w3 in HG mode, w1 in PG mode."}),
        }}

    RETURN_TYPES = ("GUIDER",)
    FUNCTION = "get_guider"
    CATEGORY = "ZLD/sampling/guiders"
    DESCRIPTION = "AudioMoG: mixes CFG with autoguidance (a weaker model's prediction as the second reference). The paper halves the steps to keep the cost equal to CFG."

    def get_guider(self, model, positive, negative, mode, w1, w2, w3, self_weak_heads, self_weak_softness,
                   weak_model=None, start_percent=0.0, end_percent=1.0, outside_cfg=-1.0):
        from .perturb_guidance import MixtureOfGuidanceGuider as Impl
        heads = self_weak_heads
        if heads.strip().lower().startswith("auto"):
            from .loop_blocks import find_blocks
            n = len(find_blocks(model.model.diffusion_model)) or 8
            heads = f"{int(n * 0.375)}-{max(int(n * 0.375), int(n * 0.625))}"
        g = Impl(model, mode, w1, w2, w3, heads, self_weak_softness)
        g.set_conds(positive, negative)
        g.set_cfg(w3)
        g.set_window(start_percent, end_percent, outside_cfg)
        if weak_model is not None:
            g.set_weak(weak_model)
        return (g,)


class ZeResFDGGuider:
    @classmethod
    def INPUT_TYPES(cls):
        from .perturb_guidance import ZeResFDGGuider as Impl
        return {"required": {
            "model": ("MODEL",), "positive": ("CONDITIONING",), "negative": ("CONDITIONING",),
            "cfg": ("FLOAT", {"default": 4.0, "min": 0.0, "max": 100.0, "step": 0.1, "round": 0.01}),
            "mode": (Impl.MODES, {"default": Impl.MODES[0],
                "tooltip": "auto switches between CFG-Zero-FD (low high-frequency share) and Rescale-FDG (high share) with an EMA, as CADE 2.5 does."}),
            "lam_low": ("FLOAT", {"default": 0.6, "min": 0.0, "max": 3.0, "step": 0.05, "tooltip": "Weight of the low-frequency part of the guidance (paper 0.6)."}),
            "lam_high": ("FLOAT", {"default": 1.3, "min": 0.0, "max": 3.0, "step": 0.05, "tooltip": "Weight of the high-frequency part (paper 1.3)."}),
            "rescale": _pct(0.7, "Rescale-FDG: blend toward the conditional prediction's std (paper 0.7)."),
            "blur_sigma": ("FLOAT", {"default": 1.0, "min": 0.1, "max": 5.0, "step": 0.1, "tooltip": "Gaussian of the low/high split, in latent pixels (3x3 kernel, paper 1.0)."}),
            "ema_beta": _pct(0.8, "EMA of the high-frequency share (paper 0.8)."),
            "switch_up": _pct(0.6, "Switch to Rescale-FDG at or above this share (paper 0.60)."),
            "switch_down": _pct(0.45, "Back to CFG-Zero-FD at or below this (paper 0.45)."),
            "quantile_clamp": ("FLOAT", {"default": 0.001, "min": 0.0, "max": 0.1, "step": 0.0005,
                "tooltip": "QSilk: clamp the prediction per sample to its [q, 1-q] quantiles (paper 0.1%). 0 = off."}),
        }}

    RETURN_TYPES = ("GUIDER",)
    FUNCTION = "get_guider"
    CATEGORY = "ZLD/sampling/guiders"
    DESCRIPTION = "CADE 2.5 / ZeResFDG for flow models: frequency-decoupled guidance in velocity space with an EMA switch between CFG-Zero and Rescale modes, plus a quantile clamp."

    def get_guider(self, model, positive, negative, cfg, mode, lam_low, lam_high, rescale, blur_sigma, ema_beta,
                   switch_up, switch_down, quantile_clamp):
        from .perturb_guidance import ZeResFDGGuider as Impl
        g = Impl(model, mode, lam_low, lam_high, rescale, blur_sigma, ema_beta, switch_up, switch_down, quantile_clamp)
        g.set_conds(positive, negative)
        g.set_cfg(cfg)
        return (g,)


# :: ==========================================================================
# :: ==========================================================================
# ::
# :: Look-Ahead / Look-Back sampler, Spectral Block Reweight
# ::
# :: ==========================================================================
# :: ==========================================================================

class SamplerLookAheadBack:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "look_ahead": ("BOOLEAN", {"default": True, "tooltip": "Shorten steps where the trajectory bends."}),
            "gamma": ("FLOAT", {"default": 0.9, "min": 0.1, "max": 1.0, "step": 0.01, "tooltip": "Step fraction taken on a bend (paper 0.9-0.95)."}),
            "curvature_threshold": ("FLOAT", {"default": 10.0, "min": 0.0, "max": 1000.0, "step": 0.5,
                "tooltip": "tau: a step is shortened when |v_k - v_k-1| / |z_k - z_k-1| exceeds this (paper 1-10)."}),
            "look_back": ("BOOLEAN", {"default": True, "tooltip": "Evaluate the velocity at a point pulled toward the EMA of past latents."}),
            "lam": ("FLOAT", {"default": 0.1, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "lambda, pull toward the EMA (paper 0.1)."}),
            "ema_max": ("FLOAT", {"default": 0.9, "min": 0.0, "max": 0.999, "step": 0.01, "tooltip": "gamma_max of the EMA decay (not given in the paper)."}),
            "ema_beta": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 10.0, "step": 0.1, "tooltip": "beta, slope of the decay over log-SNR (not given in the paper)."}),
            "xi_star": ("FLOAT", {"default": 0.0, "min": -10.0, "max": 10.0, "step": 0.05, "tooltip": "log-SNR midpoint of the decay (paper 0 or 0.25)."}),
        }}

    RETURN_TYPES = ("SAMPLER",)
    FUNCTION = "get"
    CATEGORY = "ZLD/sampling/solvers"
    DESCRIPTION = "Look-Ahead / Look-Back flows: an Euler flow sampler that smooths the latent trajectory, with no extra model calls."

    def get(self, look_ahead, gamma, curvature_threshold, look_back, lam, ema_max, ema_beta, xi_star):
        from .flow_solvers import sample_lookahead_lookback
        return (comfy.samplers.KSAMPLER(sample_lookahead_lookback, extra_options={
            "look_ahead": look_ahead, "gamma": gamma, "tau": curvature_threshold, "look_back": look_back,
            "lam": lam, "g_max": ema_max, "beta": ema_beta, "xi_star": xi_star}),)


class SpectralBlockReweight:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "blocks": ("STRING", {"default": "auto", "tooltip": "Blocks patched: auto (middle-late, 37.5%-87.5% of the depth), 'all', or '10-20'."}),
            "backbone": ("FLOAT", {"default": 1.1, "min": 0.5, "max": 2.0, "step": 0.01,
                "tooltip": "FreeU's b on the block update: half the channels scaled up where the update is strongest. 1.0 = off."}),
            "low_gain": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.01,
                "tooltip": "Gain of the update's low spatial frequencies (FreeU damps them on skips with s < 1)."}),
            "high_gain": ("FLOAT", {"default": 1.1, "min": 0.0, "max": 2.0, "step": 0.01, "tooltip": "Gain of the update's high spatial frequencies (detail)."}),
            "cutoff": ("FLOAT", {"default": 0.25, "min": 0.01, "max": 1.0, "step": 0.01, "tooltip": "Low/high split, as a fraction of the token grid's Nyquist frequency."}),
            "start_percent": _pct(0.0, "First fraction of steps patched."),
            "end_percent": _pct(1.0, "Last fraction of steps patched."),
            "audio": ("BOOLEAN", {"default": False, "tooltip": "Also reweight audio token streams (1-D FFT over time): ACE-Step, YuE 2, LTX-2 / H3 audio."}),
        }}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "ZLD/model_patches"
    DESCRIPTION = "FreeU for DiTs (ZLD): reweights each selected block's update in the spatial frequency domain on the image/video tokens, plus FreeU's backbone factor. Defaults are a mild starting point, not tuned values."

    def patch(self, model, blocks, backbone, low_gain, high_gain, cutoff, start_percent, end_percent, audio):
        from .spectral_blocks import apply_spectral
        return (apply_spectral(model, blocks, backbone, low_gain, high_gain, cutoff, start_percent, end_percent, audio),)


# :: ==========================================================================
# :: ==========================================================================
# ::
# :: Retrieval: ImageRAG, experience memory, trajectory cache, retrieval guidance
# ::
# :: ==========================================================================
# :: ==========================================================================

class ImageRAGRetrieve:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "clip": ("CLIP", {"tooltip": "A text encoder that can look at images and generate: Qwen3.5 (MOSS), Gemma 3 (LTX-2), Qwen3-VL (Qwen-Image 2.1, H3)."}),
            "prompt": ("STRING", {"multiline": True, "default": ""}),
            "database_folder": ("STRING", {"default": "", "tooltip": "Folder of reference images. Captions come from a .txt next to each image, else the VLM writes one once (cached in _zld_index.json)."}),
            "max_concepts": ("INT", {"default": 2, "min": 1, "max": 3, "tooltip": "Missing concepts retrieved, one image each (paper: up to 3 for multi-image models, 1 for single-reference models)."}),
            "judge_first": ("BOOLEAN", {"default": True, "tooltip": "Ask the VLM whether the first image already matches; if it does, nothing is retrieved."}),
            "caption_database": ("BOOLEAN", {"default": True, "tooltip": "Let the VLM caption images that have no .txt (slow the first time)."}),
            "reference_size": ("INT", {"default": 1024, "min": 256, "max": 4096, "step": 16}),
            "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff}),
        }, "optional": {
            "image": ("IMAGE", {"tooltip": "The first generation. Without it, the concepts come from the prompt alone (the paper's weaker 'generation' mode)."}),
        }}

    RETURN_TYPES = ("IMAGE", "STRING", "STRING", "STRING")
    RETURN_NAMES = ("references", "rag_prompt", "concepts", "log")
    FUNCTION = "run"
    CATEGORY = "ZLD/retrieval"
    DESCRIPTION = "ImageRAG: the model's own VLM finds what a first generation is missing, retrieves matching images from a folder, and rewrites the prompt to use them as references."

    def run(self, clip, prompt, database_folder, max_concepts, judge_first, caption_database, reference_size, seed,
            image=None):
        from .retrieval import image_rag
        refs, rag_prompt, concepts, log = image_rag(clip, prompt, database_folder, image, max_concepts, judge_first,
                                                    caption_database, seed, reference_size)
        if refs is None:
            refs = image if image is not None else torch.zeros(1, 64, 64, 3)
        print(f"[ZLD][ImageRAG]\n{log}")
        return (refs, rag_prompt, concepts, log)


class ExperienceMemoryPlan:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "clip": ("CLIP", {"tooltip": "A text encoder that can generate (the model's own LLM encoder)."}),
            "prompt": ("STRING", {"multiline": True, "default": ""}),
            "memory": ("STRING", {"default": "default", "tooltip": "Memory name (a JSONL file in output/zld_memory) or a full path."}),
            "top_k": ("INT", {"default": 4, "min": 0, "max": 32, "tooltip": "Lessons from the most similar past prompts."}),
            "rewrite": ("BOOLEAN", {"default": True, "tooltip": "Let the VLM rewrite the prompt with the lessons. Off: prompt unchanged, lessons output only."}),
            "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff}),
        }}

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("working_prompt", "lessons")
    FUNCTION = "plan"
    CATEGORY = "ZLD/retrieval"
    DESCRIPTION = "MemoGen planning: retrieves lessons of similar past generations (what worked, what to avoid) and rewrites the prompt with them."

    def plan(self, clip, prompt, memory, top_k, rewrite, seed):
        from .retrieval import memory_plan
        return memory_plan(clip, prompt, memory, top_k, rewrite, seed)


class ExperienceMemoryRecord:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "clip": ("CLIP",), "image": ("IMAGE",),
            "prompt": ("STRING", {"multiline": True, "default": "", "forceInput": True}),
            "working_prompt": ("STRING", {"multiline": True, "default": "", "forceInput": True}),
            "memory": ("STRING", {"default": "default"}),
            "verdict": (["VLM judge", "good", "bad"], {"default": "VLM judge", "tooltip": "Who decides whether this was a success."}),
            "note": ("STRING", {"multiline": True, "default": "", "tooltip": "Your own diagnosis (used with good/bad)."}),
            "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff}),
        }}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("record",)
    FUNCTION = "record"
    OUTPUT_NODE = True
    CATEGORY = "ZLD/retrieval"
    DESCRIPTION = "MemoGen memory write: judges the result and appends a positive or negative lesson to the experience memory."

    def record(self, clip, image, prompt, working_prompt, memory, verdict, note, seed):
        from .retrieval import memory_record
        import json
        return (json.dumps(memory_record(clip, image, prompt, working_prompt, memory, verdict, note, seed)),)


class TrajectoryCacheSampler:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "sampler": ("SAMPLER",),
            "cache_name": ("STRING", {"default": "default", "tooltip": "Folder under output/zld_trajectory_cache. Entries match only the same latent size and sigma schedule."}),
            "save_at": ("STRING", {"default": "0.1, 0.2, 0.3, 0.4, 0.5", "tooltip": "Fractions of the steps whose latents are stored (paper: steps 5-25 of 50)."}),
            "similarity_map": ("STRING", {"default": "0.95:0.5, 0.9:0.4, 0.85:0.3, 0.8:0.2, 0.75:0.1",
                "tooltip": "similarity:fraction pairs. A cached prompt at least this similar lets the run skip this fraction of the steps (calibrate for your model)."}),
            "renoise": ("BOOLEAN", {"default": True, "tooltip": "Re-noise the cached x0 with this run's noise instead of reusing the cached latent as is: keeps seed diversity."}),
            "max_entries": ("INT", {"default": 200, "min": 1, "max": 100000, "tooltip": "Least used, shallowest entries are evicted first (NIRVANA's LCBFU)."}),
            "lookup": ("BOOLEAN", {"default": True, "tooltip": "Off: only store."}),
        }}

    RETURN_TYPES = ("SAMPLER",)
    FUNCTION = "get"
    CATEGORY = "ZLD/retrieval"
    DESCRIPTION = "NIRVANA-style latent trajectory retrieval for flow DiTs: a similar earlier prompt's intermediate latent is reused and the first steps are skipped."

    def get(self, sampler, cache_name, save_at, similarity_map, renoise, max_entries, lookup):
        from .retrieval import TrajectoryCacheSampler as Impl
        return (Impl(sampler, cache_name, save_at, similarity_map, renoise, max_entries, lookup),)


class RetrievalGuidance:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "references": ("LATENT", {"tooltip": "VAE-encoded reference images (a batch), same VAE and aspect as the output. E.g. ImageRAG's references through VAE Encode."}),
            "strength": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 2.0, "step": 0.05,
                "tooltip": "gamma0 (paper: 1.0 strong, 0.2-0.8 subtle; pose 0.8). Applied as gamma0 * sigma^2."}),
            "sigma_min": _pct(0.15, "Off below this noise level (paper: off for t >= 0.85, i.e. sigma < 0.15)."),
            "sigma_max": _pct(1.0, "Off above this noise level."),
            "top_k": ("INT", {"default": 0, "min": 0, "max": 256, "tooltip": "Only the k nearest references take part (0 = all)."}),
            "temperature": ("FLOAT", {"default": 1.0, "min": 0.01, "max": 100.0, "step": 0.01, "tooltip": "Softmax temperature x sqrt(d). Higher = closer to a plain mean of the references."}),
            "jitter": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "sigma-CFDM smoothing of the weights (less 'snap to one reference'; 0.025-0.4)."}),
            "jitter_samples": ("INT", {"default": 2, "min": 1, "max": 16}),
        }}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "ZLD/retrieval"
    DESCRIPTION = "Retrieval guidance (Reference-Mean Guidance): pulls the prediction toward a softmax-weighted mean of reference latents on the noisy steps. No extra model calls."

    def patch(self, model, references, strength, sigma_min, sigma_max, top_k, temperature, jitter, jitter_samples):
        from .retrieval import make_retrieval_post_cfg
        refs = references["samples"]
        if getattr(refs, "is_nested", False):
            refs = refs.unbind()[0]
        m = model.clone()
        m.set_model_sampler_post_cfg_function(make_retrieval_post_cfg(refs, strength, sigma_min, sigma_max, top_k,
                                                                      jitter, jitter_samples, temperature))
        return (m,)


# :: ==========================================================================
# :: ==========================================================================
# ::
# :: Audio: Selective CFG, Melodia, Region Edit, Timed Prompts, noise references
# ::
# :: ==========================================================================
# :: ==========================================================================

class SelectiveCFGGuider:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",), "positive": ("CONDITIONING", {"tooltip": "Prompt with the reference (speaker / timbre / image)."}),
            "negative": ("CONDITIONING", {"tooltip": "Ordinary negative (both text and reference dropped)."}),
            "selective_negative": ("CONDITIONING", {"tooltip": "The positive with only the reference dropped (or replaced by a Noise Reference)."}),
            "cfg": ("FLOAT", {"default": 3.0, "min": 0.0, "max": 100.0, "step": 0.1, "round": 0.01}),
            "mode": (["switch", "add"], {"default": "switch",
                "tooltip": "switch (paper): standard CFG while sigma > switch_sigma, then the selective negative. add: CFG plus ref_scale (c - selective), from switch_sigma down."}),
            "switch_sigma": _pct(0.92, "Noise level of the switch (paper: t = 0.08 from noise, i.e. sigma 0.92)."),
            "ref_scale": ("FLOAT", {"default": 1.0, "min": -10.0, "max": 20.0, "step": 0.1, "tooltip": "add mode: weight of the reference term."}),
        }}

    RETURN_TYPES = ("GUIDER",)
    FUNCTION = "get_guider"
    CATEGORY = "ZLD/sampling/guiders"
    DESCRIPTION = "Selective CFG: after the first steps, guide against a negative that drops only the reference (speaker, timbre, image). With a noise reference it is MM-Sonate's noise-negative trick."

    def get_guider(self, model, positive, negative, selective_negative, cfg, mode, switch_sigma, ref_scale):
        from .audio_guidance import SelectiveCFGGuider as Impl
        g = Impl(model, mode, switch_sigma, ref_scale)
        g.inner_set_conds({"positive": positive, "negative": negative, "selective_negative": selective_negative})
        g.set_cfg(cfg)
        return (g,)


class MelodiaGuider:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL", {"tooltip": "ACE-Step XL, YuE 2, LTX-2, H3 (or any flow model)."}),
            "positive": ("CONDITIONING", {"tooltip": "The target description (new genre, instrument, timbre)."}),
            "negative": ("CONDITIONING",),
            "cfg": ("FLOAT", {"default": 5.5, "min": 0.0, "max": 100.0, "step": 0.1, "round": 0.01, "tooltip": "Target CFG (paper 5.5)."}),
            "strength": ("FLOAT", {"default": 0.7, "min": 0.05, "max": 1.0, "step": 0.01,
                "tooltip": "How far the source is inverted (paper T_start 300-1000 of 1000). Higher = stronger edit, less of the source."}),
            "layer_start": _pct(0.5, "First self-attention layer with source Q/K, as a fraction of the depth (paper: layers 8-14 of 16)."),
            "layer_end": _pct(0.875, "Last layer with source Q/K."),
        }, "optional": {
            "source_positive": ("CONDITIONING", {"tooltip": "Prompt for the inversion. Default: negative (the paper inverts with an empty prompt)."}),
        }}

    RETURN_TYPES = ("GUIDER",)
    FUNCTION = "get_guider"
    CATEGORY = "ZLD/sampling/guiders"
    DESCRIPTION = "Melodia: training-free music editing. The source is inverted, then sampled with the target prompt while the self-attention queries and keys come from the source: melody and rhythm stay. Connect the source latent as latent_image; the sampler input is not used."

    def get_guider(self, model, positive, negative, cfg, strength, layer_start, layer_end, source_positive=None):
        from .audio_guidance import MelodiaGuider as Impl
        g = Impl(model, strength, layer_start, layer_end)
        conds = {"positive": positive, "negative": negative}
        if source_positive is not None:
            conds["source_positive"] = source_positive
        g.inner_set_conds(conds)
        g.set_cfg(cfg)
        return (g,)


class RegionEditGuider:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "positive": ("CONDITIONING", {"tooltip": "The target (new lyrics / words / content)."}),
            "negative": ("CONDITIONING",),
            "cfg": ("FLOAT", {"default": 3.0, "min": 0.0, "max": 100.0, "step": 0.1, "round": 0.01}),
            "start": ("FLOAT", {"default": 2.0, "min": 0.0, "max": 3600.0, "step": 0.05, "tooltip": "Start of the edit window (seconds, or a fraction if clip_seconds is 0)."}),
            "end": ("FLOAT", {"default": 4.0, "min": 0.0, "max": 3600.0, "step": 0.05}),
            "clip_seconds": ("FLOAT", {"default": 10.0, "min": 0.0, "max": 3600.0, "step": 0.1, "tooltip": "Length of the source clip. 0 = start/end are fractions 0-1."}),
            "soft": ("FLOAT", {"default": 0.1, "min": 0.0, "max": 10.0, "step": 0.01, "tooltip": "Width of the window edges (same unit)."}),
            "fact_guidance": ("FLOAT", {"default": 0.8, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "lambda: pull of drifting frames outside the window back to the source (paper 0.8)."}),
            "strength": ("FLOAT", {"default": 1.0, "min": 0.05, "max": 1.0, "step": 0.01, "tooltip": "How far the source is inverted (1.0 = to pure noise, the paper)."}),
            "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff}),
            "target": (["audio", "video"], {"default": "audio", "tooltip": "For audio-video latents: which stream the window refers to. The other stream is regenerated freely."}),
        }, "optional": {
            "source_positive": ("CONDITIONING", {"tooltip": "Prompt describing the source, for the inversion. Default: positive."}),
        }}

    RETURN_TYPES = ("GUIDER",)
    FUNCTION = "get_guider"
    CATEGORY = "ZLD/sampling/guiders"
    DESCRIPTION = "AST-style region edit: invert the source, keep its inverted noise outside the edit window and draw new noise inside, then sample with the new prompt; frames outside the window that drift are pulled back to the source. Connect the source latent as latent_image."

    def get_guider(self, model, positive, negative, cfg, start, end, clip_seconds, soft, fact_guidance, strength,
                   seed, target, source_positive=None):
        from .audio_guidance import RegionEditGuider as Impl
        g = Impl(model, start, end, clip_seconds, soft, fact_guidance, strength, seed, target)
        conds = {"positive": positive, "negative": negative}
        if source_positive is not None:
            conds["source_positive"] = source_positive
        g.inner_set_conds(conds)
        g.set_cfg(cfg)
        return (g,)


class TimedPromptGuider:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",), "clip": ("CLIP",),
            "positive": ("CONDITIONING", {"tooltip": "The global prompt for the whole clip."}),
            "negative": ("CONDITIONING",),
            "plan": ("STRING", {"multiline": True, "default": "0-3: a dog barking\n3-10: heavy rain on a tin roof",
                "tooltip": "One window per line, 'start-end: caption' (seconds), or FreeAudio's '@caption&<start,end>@...' format. Captions should describe only their window."}),
            "cfg": ("FLOAT", {"default": 4.0, "min": 0.0, "max": 100.0, "step": 0.1, "round": 0.01}),
            "clip_seconds": ("FLOAT", {"default": 10.0, "min": 0.0, "max": 3600.0, "step": 0.1, "tooltip": "Length of the generated clip. 0 = times are fractions."}),
            "soft": ("FLOAT", {"default": 0.25, "min": 0.0, "max": 10.0, "step": 0.01, "tooltip": "Crossfade width at window edges."}),
            "global_weight": _pct(0.3, "Share of the global prompt's prediction mixed into every window (paper alpha ~0.2-0.8)."),
            "target": (["audio", "video"], {"default": "audio", "tooltip": "For audio-video latents: which stream the windows apply to."}),
        }}

    RETURN_TYPES = ("GUIDER",)
    FUNCTION = "get_guider"
    CATEGORY = "ZLD/sampling/guiders"
    DESCRIPTION = "FreeAudio-style timing control: a prompt per time window, each used inside its window with soft edges and mixed with the global prompt. 1 + windows model calls per step (+ negative)."

    def get_guider(self, model, clip, positive, negative, plan, cfg, clip_seconds, soft, global_weight, target):
        from .audio_guidance import TimedPromptGuider as Impl, parse_plan
        wins = parse_plan(plan)
        if not wins:
            raise ValueError("Timed Prompt Guider: no windows found in the plan.")
        conds = {"positive": positive, "negative": negative}
        for j, (a, b, cap) in enumerate(wins):
            conds[f"window_{j}"] = clip.encode_from_tokens_scheduled(clip.tokenize(cap))
        g = Impl(model, [(a, b) for a, b, _ in wins], clip_seconds, soft, global_weight, target)
        g.inner_set_conds(conds)
        g.set_cfg(cfg)
        return (g,)


class NoiseReferenceImage:
    @classmethod
    def INPUT_TYPES(cls):
        from .audio_guidance import NOISE_IMAGE_TYPES
        return {"required": {
            "image": ("IMAGE", {"tooltip": "The reference image (sets size and statistics)."}),
            "kind": (NOISE_IMAGE_TYPES, {"default": NOISE_IMAGE_TYPES[0]}),
            "strength": _pct(1.0, "1.0 = pure noise; lower keeps some of the reference."),
            "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff}),
        }}

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "make"
    CATEGORY = "ZLD/conditioning"
    DESCRIPTION = "A noise image shaped like the reference, to encode as the negative's reference (MM-Sonate's noise-negative idea, applied to image references)."

    def make(self, image, kind, strength, seed):
        from .audio_guidance import noise_image
        return (noise_image(image, kind, strength, seed),)


class NoiseReferenceAudio:
    @classmethod
    def INPUT_TYPES(cls):
        from .audio_guidance import NOISE_AUDIO_TYPES
        return {"required": {
            "audio": ("AUDIO", {"tooltip": "The reference recording (sets length, channels, RMS)."}),
            "kind": (NOISE_AUDIO_TYPES, {"default": "white", "tooltip": "MM-Sonate uses recorded white noise; pink / brown sound more natural."}),
            "seconds": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 600.0, "step": 0.1, "tooltip": "0 = same length as the reference."}),
            "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff}),
        }}

    RETURN_TYPES = ("AUDIO",)
    FUNCTION = "make"
    CATEGORY = "ZLD/audio"
    DESCRIPTION = "Noise audio at the reference's loudness, to encode as the negative's speaker / timbre reference (MM-Sonate)."

    def make(self, audio, kind, seconds, seed):
        from .audio_guidance import noise_audio
        return (noise_audio(audio, kind, seconds, seed),)


# :: ==========================================================================
# :: ==========================================================================
# ::
# :: Interaction Sync Guider
# ::
# :: ==========================================================================
# :: ==========================================================================

class InteractionSyncGuider:
    @classmethod
    def INPUT_TYPES(cls):
        from .sync_interaction import InteractionSyncGuider as Impl
        return {"required": {
            "model": ("MODEL", {"tooltip": "LTX-2 / LTX-2.x or MiniMax H3. Patch it with AV Attention Triangle first to use the triangle's source/sound masks as the binding map."}),
            "positive": ("CONDITIONING", {"tooltip": "Full prompt (audio + video description)."}),
            "negative": ("CONDITIONING",),
            "audio_positive": ("CONDITIONING", {"tooltip": "Condition A: the audio part of the prompt only."}),
            "video_positive": ("CONDITIONING", {"tooltip": "Condition B: the video part of the prompt only."}),
            "cfg": ("FLOAT", {"default": 3.0, "min": 0.0, "max": 100.0, "step": 0.1, "round": 0.01, "tooltip": "CFG used after steps_fraction."}),
            "g_audio": ("FLOAT", {"default": 2.0, "min": -10.0, "max": 20.0, "step": 0.1, "tooltip": "JRR g_a (audio-prompt effect)."}),
            "g_video": ("FLOAT", {"default": 2.0, "min": -10.0, "max": 20.0, "step": 0.1, "tooltip": "JRR g_b (video-prompt effect)."}),
            "g_interaction": ("FLOAT", {"default": 3.0, "min": -10.0, "max": 20.0, "step": 0.1, "tooltip": "JRR g_i on the interaction residual, weighted by the binding map."}),
            "g_crossmodal": ("FLOAT", {"default": 1.0, "min": -10.0, "max": 20.0, "step": 0.1,
                "tooltip": "Weight of X = v_full - v_(A<->V cut), weighted by the binding map. 0 = no fifth pass (plain JRR with a map)."}),
            "steps_fraction": _pct(0.25, "Fraction of the first steps with the full scheme (JRR paper: 25% keeps most of the gain)."),
            "binding_map": (Impl.MASKS, {"default": Impl.MASKS[0]}),
            "map_power": ("FLOAT", {"default": 1.0, "min": 0.1, "max": 4.0, "step": 0.1, "tooltip": "Sharpens the energy map (higher = more localised)."}),
            "map_floor": _pct(0.25, "Minimum weight outside the bound region (0 = interaction terms only inside it)."),
        }, "optional": {
            "video_mask": ("MASK", {"tooltip": "Region of the sound source (e.g. SAM3 on a first frame), for binding_map = video mask input."}),
        }}

    RETURN_TYPES = ("GUIDER",)
    FUNCTION = "get_guider"
    CATEGORY = "ZLD/sampling/guiders"
    DESCRIPTION = "SyncCFG successor: Joint Residual Reweighting plus a cross-modal interaction term (full minus A<->V-cut prediction), both weighted by a binding map from the Attention Triangle masks, a video mask, or the interaction energy. 5 calls per step in the guided window."

    def get_guider(self, model, positive, negative, audio_positive, video_positive, cfg, g_audio, g_video,
                   g_interaction, g_crossmodal, steps_fraction, binding_map, map_power, map_floor, video_mask=None):
        from .sync_interaction import InteractionSyncGuider as Impl
        g = Impl(model, g_audio, g_video, g_interaction, g_crossmodal, steps_fraction, binding_map, map_power, map_floor)
        g.inner_set_conds({"positive": positive, "negative": negative, "audio_positive": audio_positive,
                           "video_positive": video_positive})
        g.set_cfg(cfg)
        g.video_mask = video_mask
        return (g,)


# :: ==========================================================================
# :: ==========================================================================
# ::
# :: Rendering-inspired nodes: Splat Resample, Secant Teleport, Checkerboard Splat
# ::
# :: ==========================================================================
# :: ==========================================================================

class SplatResampleLatent:
    @classmethod
    def INPUT_TYPES(cls):
        frac = lambda d, tip: ("FLOAT", {"default": d, "min": 0.0, "max": 1.0, "step": 0.005, "tooltip": tip})
        return {"required": {
            "noisy": ("LATENT", {"tooltip": "The partly denoised latent (SamplerCustomAdvanced 'output' after a split schedule)."}),
            "denoised": ("LATENT", {"tooltip": "Its clean estimate (SamplerCustomAdvanced 'denoised_output' from the same run)."}),
            "crop_x": frac(0.0, "Left edge of the crop, as a fraction of the width."),
            "crop_y": frac(0.0, "Top edge of the crop, as a fraction of the height."),
            "crop_w": frac(1.0, "Crop width, as a fraction of the width."),
            "crop_h": frac(1.0, "Crop height, as a fraction of the height."),
            "scale": ("FLOAT", {"default": 2.0, "min": 0.1, "max": 8.0, "step": 0.05,
                "tooltip": "Output size = crop size x scale. Above 1 zooms in, below 1 shrinks."}),
            "noise_mode": (["splat", "fresh", "naive"], {"default": "splat",
                "tooltip": "splat: integral-noise resampling of the latent's own noise; stays white at the same strength and matches the source when integrated back. fresh: new random noise at the same strength. naive: plain bilinear resize of the noisy latent (for comparison; weakens and smooths the noise)."}),
            "clean_filter": (["ewa", "bicubic", "bilinear", "aniso"], {"default": "ewa",
                "tooltip": "Filter for the clean estimate. ewa: Gaussian footprint that widens when shrinking (no aliasing), soft when zooming. bicubic: sharper zoom. aniso: structure-tensor splats (long along edges, thin across), for zooming in: thinner, continuous edges."}),
            "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff, "tooltip": "Seed for the new sub-cell noise detail."}),
        }, "optional": {
            "leak_lowfreq": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05,
                "tooltip": "The noise part (noisy - denoised) is only white if the clean estimate is good; late handoffs carry image structure in it. This moves that fraction of the excess low-frequency energy into the clean part before resampling, so structure is resampled as image, not as noise. 0 = off. The log prints the measured whiteness either way."}),
            "sigmas": ("SIGMAS", {"tooltip": "The schedule that produced 'noisy' (e.g. SplitSigmas high_sigmas); its last value is the handoff sigma. Needed for theoretical normalisation and the match check."}),
            "model": ("MODEL", {"tooltip": "The model that produced 'noisy' (for its noise parameterisation and latent format). Needed for theoretical normalisation and the match check."}),
            "normalization": (["empirical", "theoretical"], {"default": "empirical",
                "tooltip": "empirical: standardise the noise part per sample and channel from its own statistics (the original behaviour, needs nothing else). theoretical: exact noise scale from the model's parameterisation and the handoff sigma (needs sigmas and model); the log then reports how well noisy and denoised match."}),
        }}

    RETURN_TYPES = ("LATENT", "LATENT")
    RETURN_NAMES = ("noisy", "denoised")
    FUNCTION = "resample"
    CATEGORY = "ZLD/latent"
    DESCRIPTION = ("Crop / zoom / shrink a partly denoised latent without breaking its noise statistics: the clean part is "
                   "resampled with an EWA filter and the noise part with integral noise. Continue sampling from the output "
                   "with add_noise off and the rest of the schedule.")

    def resample(self, noisy, denoised, crop_x, crop_y, crop_w, crop_h, scale, noise_mode, clean_filter, seed,
                 leak_lowfreq=0.0, sigmas=None, model=None, normalization="empirical"):
        from .splat_resample import splat_resample
        y, x0 = noisy["samples"], denoised["samples"]
        if getattr(y, "is_nested", False):
            raise ValueError("[SplatResample] AV latents are not supported; split the video part out first.")
        sig = None
        if sigmas is not None and sigmas.numel() > 0:
            sig = float(sigmas.flatten()[-1])
        if normalization == "theoretical" and (sig is None or model is None):
            raise ValueError("[SplatResample] theoretical normalisation needs the sigmas and model inputs connected")
        yo, xo = splat_resample(y, x0, crop_x, crop_y, crop_w, crop_h, scale, noise_mode, clean_filter, seed,
                                leak=leak_lowfreq, sigma=sig, model=model.model if model is not None else None,
                                normalization=normalization)
        a = noisy.copy(); a.pop("noise_mask", None); a["samples"] = yo
        b = denoised.copy(); b.pop("noise_mask", None); b["samples"] = xo
        return (a, b)


class SamplerSecantTeleport:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "max_span": ("INT", {"default": 4, "min": 1, "max": 16,
                "tooltip": "Most schedule steps one jump may cover. 1 = plain Euler (no jumps)."}),
            "tolerance": ("FLOAT", {"default": 0.05, "min": 0.0, "max": 1.0, "step": 0.005,
                "tooltip": "A jump is kept when the real model output at the landing point differs from the fitted model by less than this (relative to |x - x0|). Lower = safer, fewer jumps."}),
            "warmup_steps": ("INT", {"default": 3, "min": 1, "max": 50, "tooltip": "Plain steps before the first jump (the fit needs a few samples)."}),
            "final_real_steps": ("INT", {"default": 2, "min": 1, "max": 50, "tooltip": "Last steps that are always taken normally."}),
            "end_percent": ("FLOAT", {"default": 0.85, "min": 0.0, "max": 1.0, "step": 0.01,
                "tooltip": "No jump lands later than this fraction of the schedule."}),
            "history": ("INT", {"default": 5, "min": 2, "max": 16, "tooltip": "Past model calls used for the fit. Each holds a latent-sized copy."}),
            "rank": ("INT", {"default": 4, "min": 1, "max": 15, "tooltip": "Rank of the fitted Jacobian (directions the jump treats exactly)."}),
            "ridge": ("FLOAT", {"default": 0.001, "min": 0.0, "max": 1.0, "step": 0.0005, "tooltip": "Regularisation of the fit."}),
        }, "optional": {
            "time_term": ("BOOLEAN", {"default": False,
                "tooltip": "Also fit how the denoiser drifts with the noise level itself (D depends on x and sigma), so the jump no longer credits all change to the state. Off = the original fit."}),
            "fit_mode": (["auto", "state", "state_time", "time_only"], {"default": "auto",
                "tooltip": "auto: follow time_term (state, or state_time when on). state: D changes with x only (original). state_time: x and sigma. time_only: D drifts with sigma only (a cheap ablation)."}),
            "precision": (["fp64_svd", "fp32_gram"], {"default": "fp64_svd",
                "tooltip": "fp64_svd: the original fit (float64 SVD of latent-sized history). fp32_gram: float32 for every latent-sized product, float64 only for small matrices; much less memory and time on large latents."}),
            "rejected_in_fit": ("BOOLEAN", {"default": True,
                "tooltip": "Use the model call at a rolled-back landing as an extra (off-trajectory) fit sample. On = original behaviour."}),
        }}

    RETURN_TYPES = ("SAMPLER",)
    FUNCTION = "get"
    CATEGORY = "ZLD/sampling/solvers"
    DESCRIPTION = ("Secant Teleport: fits a low-rank affine model of the denoiser from recent steps and jumps several "
                   "steps at once by solving it exactly; the landing point is checked against a real call and the "
                   "jump is rolled back if it misses. Previews / callbacks fire only for real model calls. Any model.")

    def get(self, max_span, tolerance, warmup_steps, final_real_steps, end_percent, history, rank, ridge,
            time_term=False, fit_mode="auto", precision="fp64_svd", rejected_in_fit=True):
        from .flow_solvers import sample_secant_teleport
        return (comfy.samplers.KSAMPLER(sample_secant_teleport, extra_options={
            "max_span": max_span, "tolerance": tolerance, "warmup": warmup_steps, "final_real": final_real_steps,
            "end_percent": end_percent, "history": history, "max_rank": rank, "ridge": ridge,
            "time_term": bool(time_term), "fit_mode": fit_mode, "precision": precision,
            "rejected_in_fit": bool(rejected_in_fit)}),)


class SamplerCATFlow:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "variant": (["OV", "OT"], {"default": "OV",
                "tooltip": "OV: step from a running variance of the velocity (the paper's recommended variant; lambda 1.5-2 gave about 15 steps on FLUX). OT: step from the finite-difference change of the velocity (lambda must be tuned)."}),
            "lam": ("FLOAT", {"default": 1.75, "min": 0.001, "max": 100.0, "step": 0.01,
                "tooltip": "Step-size scale. Higher = bigger steps, fewer model calls. The log prints the call count; tune this to hit a step budget."}),
            "beta": ("FLOAT", {"default": 0.3, "min": 0.0, "max": 0.99, "step": 0.01, "tooltip": "OV only: EMA factor of the running moments (paper: 0.3; 0.1-0.5 similar)."}),
            "min_step": ("FLOAT", {"default": 0.01, "min": 0.001, "max": 0.5, "step": 0.001, "tooltip": "Smallest step in flow time (sigma units)."}),
            "warmup_steps": ("INT", {"default": 2, "min": 0, "max": 20, "tooltip": "First steps at min_step before the adaptive rule (paper: 2 on FLUX-dev, 3 on SD3.5 / Krea, 0 on Schnell)."}),
            "max_steps": ("INT", {"default": 60, "min": 2, "max": 500, "tooltip": "Safety cap on model calls; the last allowed step jumps to sigma 0."}),
            "norm": (["paper", "rms"], {"default": "paper",
                "tooltip": "paper: full-latent L2 norm as in the paper (lambda depends on resolution). rms: divided by sqrt(latent size), so one lambda carries across resolutions (re-tune lambda)."}),
        }, "optional": {
            "mode": (["zld", "paper_reference"], {"default": "zld",
                "tooltip": "paper_reference: the paper's algorithm only (full L2 norm; the norm input is ignored). zld: honours the norm option. Both start at the first and stop at the last sigma of the SIGMAS input."}),
        }}

    RETURN_TYPES = ("SAMPLER",)
    FUNCTION = "get"
    CATEGORY = "ZLD/sampling/solvers"
    DESCRIPTION = ("CAT-Flow (arXiv 2609.01746): Euler with training-free, curvature-adaptive step sizes for flow models. "
                   "Runs from the first to the last sigma of the SIGMAS input (so split schedules chain) and picks its own "
                   "steps in between. Non-flow models fall back to plain Euler on the given sigmas. A baseline to "
                   "compare Secant Teleport against at equal model calls.")

    def get(self, variant, lam, beta, min_step, warmup_steps, max_steps, norm, mode="zld"):
        from .flow_solvers import sample_cat_flow
        return (comfy.samplers.KSAMPLER(sample_cat_flow, extra_options={
            "variant": variant, "lam": lam, "beta": beta, "dt_min": min_step, "warmup": warmup_steps,
            "max_steps": max_steps, "norm": norm, "mode": mode}),)


class CheckerboardSplatSampler:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL", {"tooltip": "Qwen-Image 2.1, LTX-2 / LTX-2.3 or MiniMax H3. Other models pass through unchanged."}),
            "pattern": (["checkerboard", "quarter"], {"default": "checkerboard",
                "tooltip": "checkerboard: half the image tokens per sparse step (rotating, offset per frame). quarter: one 2x2 Bayer phase, a quarter of the tokens."}),
            "full_first": ("INT", {"default": 2, "min": 1, "max": 100, "tooltip": "First steps run in full (layout forms here, and the history starts)."}),
            "full_last": ("INT", {"default": 2, "min": 0, "max": 100, "tooltip": "Last steps run in full (fine detail)."}),
            "refresh_every": ("INT", {"default": 4, "min": 0, "max": 100, "tooltip": "Also run every Nth step in full. 0 = never."}),
            "forecast": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05,
                "tooltip": "How much of the last x0 change to extrapolate for skipped tokens. 0 = reuse the last x0 as is."}),
            "clamp_gamma": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 5.0, "step": 0.05,
                "tooltip": "TAA clamp: history is limited to the fresh neighbours' mean +- gamma x std. Lower = trusts history less (less ghosting, softer)."}),
            "spatial_mix": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05,
                "tooltip": "Blend of the edge-aware neighbour fill vs the clamped history. 1 = neighbours only, 0 = history only."}),
            "edge_sigma": ("FLOAT", {"default": 0.5, "min": 0.05, "max": 5.0, "step": 0.05,
                "tooltip": "Range sigma of the bilateral fill (in channel std units). Lower = stronger edge stopping."}),
            "rescue_threshold": ("FLOAT", {"default": 1.5, "min": 0.0, "max": 10.0, "step": 0.1,
                "tooltip": "Tokens whose history had to be clamped more than this (std units) are computed on the next step. 0 = off."}),
            "max_error": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 2.0, "step": 0.01,
                "tooltip": "Hold-out check: if the history forecast misses the freshly computed tokens by more than this (relative), the next step runs in full. 0 = off; the log prints the measured error."}),
            "freeze_tolerance": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.005,
                "tooltip": "Early termination: tokens whose x0 changed less than this (relative) on two fresh computes in a row stop being computed until the next full step. 0 = off."}),
            "freeze_below_sigma": ("FLOAT", {"default": 0.3, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "Freezing only applies below this sigma."}),
        }, "optional": {
            "context": (["drop", "pooled_kv", "cached_kv", "pooled_cells"], {"default": "drop",
                "tooltip": "What the computed tokens attend to on sparse steps. drop: only the other computed tokens (cheapest; the old behaviour). cached_kv: every skipped token too, through keys/values cached from its last compute (RAS-style; one K+V copy per attention layer, large for long video). pooled_kv: the same dense cache, but skipped tokens are averaged per 2x2 cell at attention time with a log(count) logit bias (fewer keys per call, same memory as cached_kv; uses PyTorch SDPA for those calls). pooled_cells: stores only the 2x2 cell means (about 1/4 of cached_kv's memory), refreshed on full steps only. The report prints the cache's peak size."}),
            "pattern_lock": ("BOOLEAN", {"default": False,
                "tooltip": "Keep the same tokens computed on every sparse step (fixed anchors, like JiT) instead of rotating the pattern. Use it to test whether rotation causes flicker or oscillation."}),
            "wake_factor": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 20.0, "step": 0.1,
                "tooltip": "Freezing only: wake every frozen token when the average x0 change of the computed tokens jumps above this many times its running average (a late global change). 0 = off."}),
            "rescue_order": (["error", "raster"], {"default": "error",
                "tooltip": "When more tokens are flagged for rescue than the budget allows: error keeps the ones the TAA clamp moved most; raster keeps the first in raster order (the original behaviour, biased toward the top of the frame)."}),
            "clamp": ("BOOLEAN", {"default": True,
                "tooltip": "TAA neighbourhood clamp of the history. Off = reuse the history forecast unclamped (a baseline for measuring what the clamp does; rescue then never triggers)."}),
            "kv_rank": ("INT", {"default": 0, "min": 0, "max": 256,
                "tooltip": "Checkerboard 2, compressed context: with context cached_kv or pooled_kv, keep the full-step keys / values as a rank-r factorisation (per head) instead of a full copy, and rebuild the skipped rows on demand. Memory falls to about r / head_dim of cached_kv. The cache is then refreshed on full steps only, and the report prints its relative error. 0 = full copy."}),
            "reference_refresh": ("INT", {"default": 0, "min": 0, "max": 100,
                "tooltip": "Checkerboard 2, role-aware (MiniMax H3 only): run the reference image / keyframe rows only on the first and last full steps and every Nth step between; on the other steps they are left out of the sequence and every attention call gets their cached keys / values instead. Saves their share of the compute on long reference sets. 0 = off (references always run)."}),
            "key_density": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01,
                "tooltip": "Checkerboard 2, key-sparse: on sparse steps, also make attention sparse over the keys (ESTRA: each query group attends exactly to this fraction of the keys, the rest through variance-corrected cluster means). Full steps stay exact. Only sequences of 4096+ keys. 0 = off."}),
            "log_tag": _log_tag_input(),
        }}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "ZLD/model_patches"
    DESCRIPTION = ("Checkerboard Splat: on sparse steps the model only computes a rotating subset of the image / video "
                   "tokens (at their true RoPE positions) and the rest are rebuilt in x0 space from history and an "
                   "edge-aware neighbour fill. Meant for samplers with one model call per step (euler, dpmpp_2m, ...); "
                   "multi-evaluation samplers work but their extra calls share the step's plan, and the KV context "
                   "modes may skip mismatched calls (counted in the report).")

    def patch(self, model, pattern, full_first, full_last, refresh_every, forecast, clamp_gamma, spatial_mix,
              edge_sigma, rescue_threshold, max_error, freeze_tolerance, freeze_below_sigma,
              context="drop", pattern_lock=False, wake_factor=0.0, rescue_order="error", clamp=True,
              kv_rank=0, reference_refresh=0, key_density=0.0, log_tag=""):
        from .checkerboard import patch_model
        return (patch_model(model, pattern=pattern, full_first=full_first, full_last=full_last,
                            refresh_every=refresh_every, forecast=forecast, clamp_gamma=clamp_gamma,
                            spatial_mix=spatial_mix, sigma_r=edge_sigma, rescue_threshold=rescue_threshold,
                            max_error=max_error, freeze_tol=freeze_tolerance, freeze_sigma=freeze_below_sigma,
                            context=context, pattern_lock=pattern_lock, wake_factor=wake_factor,
                            rescue_order=rescue_order, clamp=clamp, kv_rank=kv_rank,
                            ref_refresh=reference_refresh, key_density=key_density, log_tag=log_tag),)



# :: ==========================================================================
# :: ==========================================================================
# ::
# :: Node Registration
# :: 
# :: ==========================================================================
# :: ==========================================================================

# :: ==========================================================================
# :: ==========================================================================
# ::
# :: Variance-Matched Guidance (VMG): calibrate, load, guider, apply
# ::
# :: ==========================================================================
# :: ==========================================================================

def _vmg_shape_inputs():
    return {
        "mode": (["schedule", "constant"], {"default": "schedule",
            "tooltip": "schedule: w(sigma) fitted at every noise level (paper Eq. 19). constant: one scale for the whole run (Eq. 21), which the paper shows lands near each model's published cfg."}),
        "multiplier": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 5.0, "step": 0.01,
            "tooltip": "Scales the fitted cfg. 1.0 = the variance-matched value. Below 1 trades prompt strength for variety (FID-optimal scales are lower, about 0.4x on SD3.5-M)."}),
        "cfg_min": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 100.0, "step": 0.1,
            "tooltip": "Clamp for the fitted cfg (some high-noise levels can have no real root or a very large one)."}),
        "cfg_max": ("FLOAT", {"default": 15.0, "min": 0.0, "max": 100.0, "step": 0.1,
            "tooltip": "Upper clamp for the fitted cfg."}),
    }


class VMGCalibrate:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "positive": ("CONDITIONING", {"tooltip": "Prompt used for every calibration latent when no captions are given. Captions matching each image are better (the paper conditions each x0 on its own caption)."}),
            "negative": ("CONDITIONING", {"tooltip": "The unconditional / negative branch you will sample with."}),
            "latent": ("LATENT", {"tooltip": "Calibration set: a batch of VAE-encoded REAL images (or videos) at the resolution you generate at. Paper: 256 photos give a constant within +-0.06 on SD3.5-M; 16-32 is a rough first fit."}),
            "sigmas": ("SIGMAS", {"tooltip": "The schedule you will sample with (same scheduler, steps, shift). w is fitted at each of its noise levels."}),
            "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff, "tooltip": "Seed for the calibration noise."}),
            "noise_draws": ("INT", {"default": 1, "min": 1, "max": 16, "tooltip": "Noise draws per example per level. More draws steady a fit from few examples."}),
            "batch_size": ("INT", {"default": 4, "min": 1, "max": 64, "tooltip": "Examples per model call (forced to 1 for MiniMax H3 and when captions are used)."}),
            "max_examples": ("INT", {"default": 0, "min": 0, "max": 100000, "tooltip": "Use only the first N latents. 0 = all."}),
            "save_name": ("STRING", {"default": "", "tooltip": "If set, the fit is saved to output/zld_vmg/<name>.json for Load CFG Schedule, so calibration runs once per model + resolution + schedule."}),
        }, "optional": {
            "clip": ("CLIP", {"tooltip": "Text encoder for per-image captions."}),
            "captions": ("STRING", {"multiline": True, "default": "", "tooltip": "One caption per line, in the same order as the latent batch. Needs clip. Empty = use positive for every image."}),
            "log_tag": _log_tag_input(),
        }}

    RETURN_TYPES = ("ZLD_CFG_SCHEDULE", "FLOAT", "STRING")
    RETURN_NAMES = ("schedule", "constant_cfg", "report")
    FUNCTION = "calibrate"
    CATEGORY = "ZLD/sampling/guiders"
    DESCRIPTION = "Variance-Matched Guidance calibration (arXiv 2611.34801): noises real latents at each sampler level and solves for the cfg that makes the guided prediction as varied as the data. No sampling; 2 model calls per example per level."

    def calibrate(self, model, positive, negative, latent, sigmas, seed, noise_draws, batch_size, max_examples, save_name,
                  clip=None, captions="", log_tag=""):
        import comfy.samplers, comfy.sample
        from .vmg import VMGCalibrationSampler
        per = None
        lines = [l.strip() for l in (captions or "").splitlines() if l.strip()]
        if lines:
            if clip is None:
                raise ValueError("[ZLD][VMG] captions need a clip input to encode them.")
            per = [clip.encode_from_tokens_scheduled(clip.tokenize(l)) for l in lines]
        g = comfy.samplers.CFGGuider(model)
        g.set_conds(positive, negative)
        g.set_cfg(2.0)
        smp = VMGCalibrationSampler(noise_draws, batch_size, per, seed, max_examples)
        lat = comfy.sample.fix_empty_latent_channels(model, latent["samples"], latent.get("downscale_ratio_spacial", None),
                                                     latent.get("downscale_ratio_temporal", None))
        if getattr(lat, "is_nested", False):
            import comfy.nested_tensor
            noise = comfy.nested_tensor.NestedTensor([torch.zeros_like(t) for t in lat.unbind()])
        else:
            noise = torch.zeros_like(lat)
        g.sample(noise, lat, smp, sigmas, seed=seed, disable_pbar=True)
        sched = smp.result
        rep = sched.report()
        if save_name.strip():
            p = sched.save(save_name.strip())
            rep += f"\nsaved to {p}"
        print(rep)
        if log_tag:
            from .runlog import emit
            ws = sched.ws
            emit(log_tag, "VMGCalibrate", rep.splitlines()[0] if rep else "",
                 metrics={"w_const": sched.w_const, "levels": len(ws), "w_min": min(ws) if ws else None,
                          "w_max": max(ws) if ws else None,
                          "unreliable": "WARNING" in rep},
                 settings={"noise_draws": noise_draws, "batch_size": batch_size, "max_examples": max_examples,
                           "seed": seed, "captions": len(lines), "save_name": save_name.strip()},
                 events=[{"sigma": a, "w": b} for a, b in zip(sched.sigmas, ws)], meta=sched.meta)
        return (sched, sched.w_const, rep)


class LoadCFGSchedule:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"name": ("STRING", {"default": "", "tooltip": "Name given to VMG Calibrate's save_name (output/zld_vmg/<name>.json)."})}}

    RETURN_TYPES = ("ZLD_CFG_SCHEDULE", "FLOAT", "STRING")
    RETURN_NAMES = ("schedule", "constant_cfg", "report")
    FUNCTION = "load"
    CATEGORY = "ZLD/sampling/guiders"
    DESCRIPTION = "Loads a cfg schedule saved by VMG Calibrate."

    def load(self, name):
        from .vmg import CFGSchedule
        s = CFGSchedule.load(name.strip())
        return (s, s.w_const, s.report())


class VMGGuider:
    @classmethod
    def INPUT_TYPES(cls):
        d = {"model": ("MODEL",), "positive": ("CONDITIONING",), "negative": ("CONDITIONING",),
             "schedule": ("ZLD_CFG_SCHEDULE",)}
        d.update(_vmg_shape_inputs())
        return {"required": d}

    RETURN_TYPES = ("GUIDER",)
    FUNCTION = "get_guider"
    CATEGORY = "ZLD/sampling/guiders"
    DESCRIPTION = "CFG with the variance-matched scale from VMG Calibrate, per noise level or constant. No tuning knob besides an optional multiplier."

    def get_guider(self, model, positive, negative, schedule, mode, multiplier, cfg_min, cfg_max):
        from .vmg import ScheduledCFGGuider, shaped
        g = ScheduledCFGGuider(model, shaped(schedule, mode, multiplier, cfg_min, cfg_max))
        g.set_conds(positive, negative)
        g.set_cfg(schedule.w_const)
        return (g,)


class ApplyCFGSchedule:
    @classmethod
    def INPUT_TYPES(cls):
        d = {"guider": ("GUIDER", {"tooltip": "Any CFG-based guider (EMAG, EMASync, TrajCFG, MotionCFG, plain CFG...). Its cfg value is replaced at every model call."}),
             "schedule": ("ZLD_CFG_SCHEDULE",)}
        d.update(_vmg_shape_inputs())
        return {"required": d}

    RETURN_TYPES = ("GUIDER",)
    FUNCTION = "apply"
    CATEGORY = "ZLD/sampling/guiders"
    DESCRIPTION = "Drives another guider's cfg with a VMG schedule (e.g. EMAG with variance-matched cfg). Only the cfg term changes; the guider's own extra scales (EMAG scale etc.) stay as set."

    def apply(self, guider, schedule, mode, multiplier, cfg_min, cfg_max):
        from .vmg import apply_schedule, shaped
        if not hasattr(guider, "cfg"):
            raise ValueError("[ZLD][VMG] this guider has no cfg attribute to schedule.")
        return (apply_schedule(guider, shaped(schedule, mode, multiplier, cfg_min, cfg_max)),)


# :: ==========================================================================
# :: ==========================================================================
# ::
# :: Late Activation Guider
# ::
# :: ==========================================================================
# :: ==========================================================================

class LateActivationGuider:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model_tuned": ("MODEL", {"tooltip": "The tuned model: an RL-tuned checkpoint, or the base model with a LoRA applied (LoraLoader output)."}),
            "model_base": ("MODEL", {"tooltip": "The same model without the tuning / LoRA. Must share the latent space."}),
            "positive": ("CONDITIONING",), "negative": ("CONDITIONING",),
            "cfg": ("FLOAT", {"default": 4.0, "min": 0.0, "max": 100.0, "step": 0.1, "round": 0.01, "tooltip": "CFG for the tuned model."}),
            "cfg_base": ("FLOAT", {"default": -1.0, "min": -1.0, "max": 100.0, "step": 0.1, "round": 0.01,
                "tooltip": "CFG for the base model's steps. -1 = same as cfg."}),
            "tau": ("FLOAT", {"default": 0.96, "min": 0.0, "max": 1.0, "step": 0.005,
                "tooltip": "Noise level (flow time t; sigma on flow models) at which the tuned model takes over. Paper on SD3.5-M, 40 steps: 0.96 (first 5 steps base) keeps 96% of the reward gain with 25% more diversity; 0.85 (first 14) keeps the base layout but about 21% of the gain. 1.0 = tuned model throughout."}),
            "ramp": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 0.5, "step": 0.005,
                "tooltip": "Blend width above tau: the tuned weight goes from 0 at tau+ramp to 1 at tau. 0 = hard switch (paper default). Steps inside the ramp run both models."}),
        }, "optional": {
            "positive_base": ("CONDITIONING", {"tooltip": "Prompt for the base model if it needs a different one (e.g. no LoRA trigger word). Default: positive."}),
            "negative_base": ("CONDITIONING", {"tooltip": "Default: negative."}),
        }}

    RETURN_TYPES = ("GUIDER",)
    FUNCTION = "get_guider"
    CATEGORY = "ZLD/sampling/guiders"
    DESCRIPTION = "Late Activation (arXiv 2612.02142): the base model composes the image at high noise and the tuned model / LoRA takes over below tau. Restores the variety a reward-tuned or style LoRA collapses, at no extra cost."

    def get_guider(self, model_tuned, model_base, positive, negative, cfg, cfg_base, tau, ramp,
                   positive_base=None, negative_base=None):
        from .multi_model import LateActivationGuider as Impl
        g = Impl(model_tuned, tau, ramp)
        g.set_conds(positive, negative)
        g.set_cfg(cfg)
        g.add_extra("base", model_base, positive_base, negative_base, cfg if cfg_base < 0 else cfg_base)
        return (g,)


# :: ==========================================================================
# :: ==========================================================================
# ::
# :: LiveSeed Calibrate Sampler
# ::
# :: ==========================================================================
# :: ==========================================================================

class LiveSeedCalibrateSampler:
    @classmethod
    def INPUT_TYPES(cls):
        from .seed_search import SCORERS
        return {"required": {
            "sampler": ("SAMPLER",),
            "candidates": ("INT", {"default": 10, "min": 2, "max": 64, "tooltip": "Seeds per prompt, all run to the end (paper: 10)."}),
            "max_step_fraction": ("FLOAT", {"default": 0.25, "min": 0.02, "max": 1.0, "step": 0.01,
                "tooltip": "Record entropy up to this fraction of the steps. The Seed Pruning exits must fall inside it (paper reads steps 1-12 of 30-50)."}),
            "judge": ([s for s in SCORERS if "LiveSeed" not in s], {"default": "decoded detail",
                "tooltip": "What 'better' means for the calibration: the score of each finished candidate. The paper used HPSv2.1; these are the pack's local proxies."}),
            "profile_name": ("STRING", {"default": "default", "tooltip": "Saved to output/zld_liveseed/<name>.json. Run many prompts into the same name (paper: 200 prompts)."}),
            "reset_profile": ("BOOLEAN", {"default": False, "tooltip": "Start the profile over instead of adding this prompt's pool."}),
            "query_rows": ("INT", {"default": 256, "min": 16, "max": 65536,
                "tooltip": "Query rows per attention call used for the entropy (evenly spaced). More = closer to the full mean, slower."}),
        }, "optional": {
            "vae": ("VAE",), "clip_vision": ("CLIP_VISION",), "reference_image": ("IMAGE",),
            "log_tag": _log_tag_input(),
        }}

    RETURN_TYPES = ("SAMPLER",)
    FUNCTION = "get"
    CATEGORY = "ZLD/sampling/samplers"
    DESCRIPTION = "LiveSeed calibration (arXiv 2612.00114): runs N seeds to the end, records early attention entropy, rates the results with a judge and adds the pool to a profile. Returns the judge's best seed. The Seed Pruning Sampler's LiveSeed scorer fits its weights from this profile."

    def get(self, sampler, candidates, max_step_fraction, judge, profile_name, reset_profile, query_rows,
            vae=None, clip_vision=None, reference_image=None, log_tag=""):
        from .liveseed import LiveSeedCalibrationSampler as Impl
        from .seed_search import Scorer
        return (Impl(sampler, candidates, max_step_fraction, Scorer(judge, None, vae, clip_vision, reference_image),
                     profile_name.strip() or "default", reset_profile, query_rows, log_tag=log_tag),)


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
    # Paper nodes, 2026-11 batch (architecture-agnostic unless noted)
    "TemperatureSampler": TemperatureSampler,
    "DiFASampler": DiFASampler,
    "NoiseShapingSampler": NoiseShapingSampler,
    "SeedPruningSampler": SeedPruningSampler,
    "RACFGCacheGuider": RACFGCacheGuider,
    "DeltaSamplingGuider": DeltaSamplingGuider,
    "TRACKCalibrateGuider": TRACKCalibrateGuider,
    "TRACKRouterGuider": TRACKRouterGuider,
    "HybridStitchGuider": HybridStitchGuider,
    "SyncphonyGuider": SyncphonyGuider,              # LTX-2 / H3
    "CounterFlowGuider": CounterFlowGuider,
    "LTX2AudioVisualCache": LTX2AudioVisualCache,    # LTX-2
    "AVAttentionTriangle": AVAttentionTriangle,      # LTX-2 / H3
    "LatentColorSteer": LatentColorSteer,
    "V2VZeroEncode": V2VZeroEncode,
    "ConduitGateProbe": ConduitGateProbe,
    "VLSpliceEncode": VLSpliceEncode,
    "LTXMediaPromptEncode": LTXMediaPromptEncode,
    "LTXSplitRoute": LTXSplitRoute,
    "AGPRLikenessScore": AGPRLikenessScore,
    "IntermediateLayerTextEncode": IntermediateLayerTextEncode,
    "VicoEditGuider": VicoEditGuider,
    "DivideDenoiseGuider": DivideDenoiseGuider,
    "HeterogeneousExpertGuider": HeterogeneousExpertGuider,
    "AudioToMelImage": AudioToMelImage,
    "MelImageToAudio": MelImageToAudio,
    "AudioToSpectrogramImage": AudioToSpectrogramImage,
    "SpectrogramEditPrompt": SpectrogramEditPrompt,
    "SpectrogramStemsToAudio": SpectrogramStemsToAudio,
    "SpectrogramImageToAudio": SpectrogramImageToAudio,
    "StylusGuider": StylusGuider,
    "LoopBlocks": LoopBlocks,
    "RefAMSegment": RefAMSegment,
    "EncapsulatedVideoRefine": EncapsulatedVideoRefine,
    "IRGuidanceGuider": IRGuidanceGuider,
    # 2026-11 batch 3
    "NRSMCSampler": NRSMCSampler,
    "SearchRecycler": SearchRecycler,
    "SpeculativeDraftGuider": SpeculativeDraftGuider,
    "SoftPAGGuider": SoftPAGGuider,
    "HeadHunterSearch": HeadHunterSearch,
    "ERGTextEncode": ERGTextEncode,
    "ERGGuider": ERGGuider,
    "MixtureOfGuidanceGuider": MixtureOfGuidanceGuider,
    "ZeResFDGGuider": ZeResFDGGuider,
    "SamplerLookAheadBack": SamplerLookAheadBack,
    "SpectralBlockReweight": SpectralBlockReweight,
    "ImageRAGRetrieve": ImageRAGRetrieve,
    "ExperienceMemoryPlan": ExperienceMemoryPlan,
    "ExperienceMemoryRecord": ExperienceMemoryRecord,
    "TrajectoryCacheSampler": TrajectoryCacheSampler,
    "RetrievalGuidance": RetrievalGuidance,
    "SelectiveCFGGuider": SelectiveCFGGuider,
    "MelodiaGuider": MelodiaGuider,
    "RegionEditGuider": RegionEditGuider,
    "TimedPromptGuider": TimedPromptGuider,
    "NoiseReferenceImage": NoiseReferenceImage,
    "NoiseReferenceAudio": NoiseReferenceAudio,
    "InteractionSyncGuider": InteractionSyncGuider,
    "SplatResampleLatent": SplatResampleLatent,
    "SamplerSecantTeleport": SamplerSecantTeleport,
    "SamplerCATFlow": SamplerCATFlow,
    "CheckerboardSplatSampler": CheckerboardSplatSampler,
    "VMGCalibrate": VMGCalibrate,
    "LoadCFGSchedule": LoadCFGSchedule,
    "VMGGuider": VMGGuider,
    "ApplyCFGSchedule": ApplyCFGSchedule,
    "LateActivationGuider": LateActivationGuider,
    "LiveSeedCalibrateSampler": LiveSeedCalibrateSampler,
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
    "TemperatureSampler": "Temperature Sampler (TSR + VCTS)",
    "DiFASampler": "DiFA Sampler",
    "NoiseShapingSampler": "Noise Shaping Sampler (Seed Shaping + NLG)",
    "SeedPruningSampler": "Seed Pruning Sampler (PSP / TTSnap)",
    "RACFGCacheGuider": "RA-CFGCache Guider",
    "DeltaSamplingGuider": "Delta Sampling Guider",
    "TRACKCalibrateGuider": "TRACK Calibrate Guider",
    "TRACKRouterGuider": "TRACK Router Guider",
    "HybridStitchGuider": "HybridStitch Guider",
    "SyncphonyGuider": "Syncphony Sync Guider",
    "CounterFlowGuider": "CounterFlow Guider",
    "LTX2AudioVisualCache": "LTX-2 Audio-Visual Cache (CAVC)",
    "AVAttentionTriangle": "AV Attention Triangle",
    "LatentColorSteer": "Latent Color Steer (LCS)",
    "V2VZeroEncode": "V2V-Zero Visual Prompt Encode",
    "ConduitGateProbe": "Conduit Gate Probe",
    "VLSpliceEncode": "VL Splice Encode (Z-Image, Klein)",
    "LTXMediaPromptEncode": "LTX Media Prompt Encode",
    "LTXSplitRoute": "LTX Split Route",
    "AGPRLikenessScore": "AGPR Likeness Score",
    "IntermediateLayerTextEncode": "Intermediate-Layer Text Encode",
    "VicoEditGuider": "VicoEdit Guider",
    "DivideDenoiseGuider": "Divide-and-Denoise Guider",
    "HeterogeneousExpertGuider": "Heterogeneous Expert Guider (HDD)",
    "AudioToMelImage": "Audio to Mel Image",
    "MelImageToAudio": "Mel Image to Audio",
    "AudioToSpectrogramImage": "Audio to Spectrogram Image",
    "SpectrogramEditPrompt": "Spectrogram Edit Prompt",
    "SpectrogramStemsToAudio": "Spectrogram Stems to Audio",
    "SpectrogramImageToAudio": "Spectrogram Image to Audio",
    "StylusGuider": "Stylus Style Guider",
    "LoopBlocks": "Loop Blocks (Hidden-State Refinement)",
    "RefAMSegment": "RefAM Segment (Attention Magnets)",
    "EncapsulatedVideoRefine": "Encapsulated Video Refine (EVS)",
    "IRGuidanceGuider": "Intermediate-Layer Guidance Guider",
    "NRSMCSampler": "NR-SMC Sampler",
    "SearchRecycler": "Search Recycler (GEARS)",
    "SpeculativeDraftGuider": "Speculative Draft Guider",
    "SoftPAGGuider": "SoftPAG Guider (HeadHunter)",
    "HeadHunterSearch": "HeadHunter Search",
    "ERGTextEncode": "ERG Text Encode",
    "ERGGuider": "Entropy Rectifying Guider (ERG)",
    "MixtureOfGuidanceGuider": "Mixture of Guidance (AudioMoG)",
    "ZeResFDGGuider": "ZeResFDG Guider (CADE 2.5)",
    "SamplerLookAheadBack": "Sampler Look-Ahead / Look-Back",
    "SpectralBlockReweight": "Spectral Block Reweight (FreeU for DiT)",
    "ImageRAGRetrieve": "ImageRAG Retrieve",
    "ExperienceMemoryPlan": "Experience Memory Plan (MemoGen)",
    "ExperienceMemoryRecord": "Experience Memory Record (MemoGen)",
    "TrajectoryCacheSampler": "Trajectory Cache Sampler",
    "RetrievalGuidance": "Retrieval Guidance",
    "SelectiveCFGGuider": "Selective CFG Guider",
    "MelodiaGuider": "Melodia Guider",
    "RegionEditGuider": "Region Edit Guider (AST)",
    "TimedPromptGuider": "Timed Prompt Guider (FreeAudio)",
    "NoiseReferenceImage": "Noise Reference Image",
    "NoiseReferenceAudio": "Noise Reference Audio",
    "InteractionSyncGuider": "Interaction Sync Guider",
    "SplatResampleLatent": "Splat Resample Latent",
    "SamplerSecantTeleport": "Sampler Secant Teleport",
    "SamplerCATFlow": "Sampler CAT-Flow (curvature-adaptive steps)",
    "CheckerboardSplatSampler": "Checkerboard Splat Sampler",
    "VMGCalibrate": "VMG Calibrate (variance-matched cfg)",
    "LoadCFGSchedule": "Load CFG Schedule",
    "VMGGuider": "CFG Guider (Variance-Matched)",
    "ApplyCFGSchedule": "Apply CFG Schedule to Guider",
    "LateActivationGuider": "Late Activation Guider",
    "LiveSeedCalibrateSampler": "LiveSeed Calibrate Sampler",
}


# :: ==========================================================================
# :: ==========================================================================
# ::
# :: Ranged Guider (V3 node: needs ComfyUI's Autogrow inputs)
# ::
# :: ==========================================================================
# :: ==========================================================================

def _ranged_nodes():
    try:
        from comfy_api.latest import io
        io.Autogrow.TemplateNames  # noqa: B018  (older ComfyUI builds have no Autogrow)
    except Exception as e:  # noqa: BLE001
        print(f"[ZLD] Ranged Guider needs a newer ComfyUI (Autogrow inputs): {e}")
        return {}, {}
    from .ranged_guider import MAX_GUIDERS

    class RangedGuider(io.ComfyNode):
        @classmethod
        def define_schema(cls):
            return io.Schema(
                node_id="RangedGuider",
                display_name="Ranged Guider",
                category="ZLD/sampling/guiders",
                description="Hands each part of the run to a different guider. Connect guiders (a new input appears "
                            "under the last one, up to 100), connect the SIGMAS you sample with, press 'Pull sigmas' "
                            "and drag each guider's coloured range on the graph. Guiders inside ignore their own "
                            "start / end controls.",
                inputs=[
                    io.Sigmas.Input("sigmas", optional=True,
                        tooltip="The schedule you sample with. Only used by the node's 'Pull sigmas' button to draw "
                                "the graph; at run time the sampler's own sigmas are used."),
                    io.Autogrow.Input("guiders", template=io.Autogrow.TemplateNames(
                        input=io.Guider.Input("guider"),
                        names=[f"guider_{i}" for i in range(1, MAX_GUIDERS + 1)], min=1)),
                    io.Custom("ZLD_RANGES").Input("ranges", optional=True,
                        tooltip="Set by the sigma graph: each guider's range as fractions of the run."),
                ],
                outputs=[io.Guider.Output()],
            )

        @classmethod
        def execute(cls, guiders, sigmas=None, ranges=None) -> io.NodeOutput:
            from .ranged_guider import RangedGuiderImpl, parse_ranges
            items = sorted(((k, g) for k, g in (guiders or {}).items() if g is not None),
                           key=lambda kv: int(kv[0].rsplit("_", 1)[-1]) if kv[0].rsplit("_", 1)[-1].isdigit() else 0)
            if not items:
                raise ValueError("Ranged Guider: connect at least one guider.")
            names = [k for k, _ in items]
            g = RangedGuiderImpl([g for _, g in items], names, parse_ranges(ranges or "", names))
            if sigmas is not None:
                print(g.describe(int(sigmas.shape[-1]) - 1))
            return io.NodeOutput(g)

    class SigmasPreview(io.ComfyNode):
        @classmethod
        def define_schema(cls):
            return io.Schema(
                node_id="ZLDSigmasPreview",
                display_name="Sigmas Preview",
                category="ZLD/utils",
                description="Shows the values of a SIGMAS schedule. The Ranged Guider's 'Pull sigmas' button runs "
                            "this node on just the scheduler, without running the rest of the graph.",
                inputs=[io.Sigmas.Input("sigmas")],
                outputs=[],
                is_output_node=True,
            )

        @classmethod
        def execute(cls, sigmas) -> io.NodeOutput:
            from .ranged_guider import sigmas_list
            vals = sigmas_list(sigmas)
            return io.NodeOutput(ui={"zld_sigmas": vals, "text": [", ".join(f"{v:.4f}" for v in vals)]})

    return ({"RangedGuider": RangedGuider, "ZLDSigmasPreview": SigmasPreview},
            {"RangedGuider": "Ranged Guider", "ZLDSigmasPreview": "Sigmas Preview"})


_rn, _rd = _ranged_nodes()
NODE_CLASS_MAPPINGS.update(_rn)
NODE_DISPLAY_NAME_MAPPINGS.update(_rd)


# :: ==========================================================================
# :: ==========================================================================
# ::
# :: Batch 5 (2026-12-08): daily-scan syntheses
# ::
# :: ==========================================================================
# :: ==========================================================================

def _latent_in(model_patcher, latent):
    import comfy.sample
    lat = comfy.sample.fix_empty_latent_channels(model_patcher, latent["samples"], latent.get("downscale_ratio_spacial", None),
                                                 latent.get("downscale_ratio_temporal", None))
    return lat


def _latent_out(latent, samples):
    import comfy.model_management
    out = latent.copy()
    out.pop("downscale_ratio_spacial", None)
    out.pop("downscale_ratio_temporal", None)
    out.pop("noise_mask", None)
    out["samples"] = samples.to(comfy.model_management.intermediate_device())
    return out


def _preview_cb(guider, sigmas):
    import latent_preview
    return latent_preview.prepare_callback(guider.model_patcher, sigmas.shape[-1] - 1, {})


# :: Motion Floor -----------------------------------------------------------

class MotionFloor:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "floor_ratio": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05,
                "tooltip": "A candidate is gated when its motion energy is below this fraction of the pool's median. 0 = only min_energy counts."}),
            "texture_weight": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 2.0, "step": 0.05,
                "tooltip": "How much the texture of the motion counts: energy = motion x texture^w. Texture is the share of the frame-to-frame change that is spatial detail, not a global fade, brightness drift or smear. 0 = motion only."}),
            "min_energy": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 10.0, "step": 0.001,
                "tooltip": "Absolute floor on the motion energy (the console prints each candidate's value). 0 = off."}),
            "skip_first_frame": ("BOOLEAN", {"default": True,
                "tooltip": "Leave out the first latent frame (LTX-2 and H3 encode it as a single image frame, which adds a jump)."}),
        }}

    RETURN_TYPES = ("ZLD_MOTION_GATE",)
    FUNCTION = "get"
    CATEGORY = "ZLD/sampling/samplers"
    DESCRIPTION = "Motion floor for the video search samplers (The Inactivity Shortcut): candidates whose x0 barely moves are ranked below every moving one, whatever the scorer says. No decode, no model calls. Images pass untouched."

    def get(self, floor_ratio, texture_weight, min_energy, skip_first_frame):
        from .motion_gate import MotionGate
        return (MotionGate(floor_ratio, texture_weight, min_energy, skip_first_frame),)


# :: Steered Noise Sampler --------------------------------------------------

class SteeredNoiseSampler:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "eta": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05,
                "tooltip": "Share of fresh noise injected per step (eps' = sqrt(1-eta^2) eps_hat + eta z). 0 = deterministic flow step (Euler)."}),
            "k": ("INT", {"default": 16, "min": 1, "max": 1024,
                "tooltip": "Noise draws per latent site; the one that points most toward the target is kept. 1 = plain ancestral sampling. Cost is memory and a dot product, no model calls."}),
            "target": (["input latent", "reference latent", "none"], {"default": "input latent",
                "tooltip": "What the injected noise leans toward. input latent: the sampler's input (img2img / V2V fidelity). reference latent: the reference input (same size as the latent)."}),
            "start_percent": _pct(0.0, "First step (fraction of the run) that steers."),
            "end_percent": _pct(0.8, "Last step that steers; later steps use plain draws."),
        }, "optional": {
            "reference": ("LATENT", {"tooltip": "reference latent target: a latent of the same size as the one being sampled (video part for AV)."}),
            "audio": (["steer", "plain"], {"default": "steer", "tooltip": "Audio-video latents: steer the audio noise too, or keep plain draws there."}),
        }}

    RETURN_TYPES = ("SAMPLER",)
    FUNCTION = "get"
    CATEGORY = "ZLD/sampling/samplers"
    DESCRIPTION = "Flow sampler with steered noise injection (DDCM / Foresight-DDCM idea): each step's fresh noise is the per-site best of K draws toward the target, so img2img and reference runs keep closer to their source with no extra model calls."

    def get(self, eta, k, target, start_percent, end_percent, reference=None, audio="steer"):
        from .steered_noise import SteeredNoiseSampler as Impl
        ref = reference["samples"] if reference is not None else None
        if ref is not None and getattr(ref, "is_nested", False):
            ref = ref.tensors[0]
        return (Impl(eta, k, target, ref, start_percent, end_percent, audio),)


# :: X0 Lift Sampler ----------------------------------------------------------

class X0LiftSampler:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "noise": ("NOISE",), "guider": ("GUIDER",), "sampler": ("SAMPLER",), "sigmas": ("SIGMAS",),
            "latent_image": ("LATENT", {"tooltip": "The LOW-resolution latent (image, video, or H3 / LTX-2 audio-video)."}),
            "split_step": ("INT", {"default": 8, "min": 1, "max": 1000,
                "tooltip": "Steps run at low resolution; the rest run at full resolution from the lifted state."}),
            "scale": ("FLOAT", {"default": 2.0, "min": 1.0, "max": 8.0, "step": 0.05,
                "tooltip": "Size of the full-resolution latent relative to the input (rounded to even latent cells). Ignored when an upscale model sets the size."}),
            "x0_filter": (["ewa", "bicubic", "bilinear", "aniso"], {"default": "ewa", "tooltip": "How the clean estimate is enlarged when no upscale model is given. aniso: structure-tensor splats aligned with edges (latent-splat concept C4)."}),
            "noise_mode": (["splat", "fresh", "splat + fresh"], {"default": "splat",
                "tooltip": "splat: the run's own noise, enlarged with integral noise (stays white, keeps the trajectory). fresh: new noise at full size (SelfLift's behaviour). splat + fresh: a mix (fresh_share)."}),
        }, "optional": {
            "fresh_share": ("FLOAT", {"default": 0.3, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "splat + fresh: share of the noise variance that is fresh."}),
            "high_sampler": ("SAMPLER", {"tooltip": "Sampler for the full-resolution steps (default: the same sampler)."}),
            "latent_upscale_model": ("LATENT_UPSCALE_MODEL", {"tooltip": "Lift x0 with a latent upscale model (MiniMax H3's takes any size; LTX-2's is a fixed 2x and needs the vae)."}),
            "upscale_model": ("UPSCALE_MODEL", {"tooltip": "Lift x0 in pixel space with an image upscale model (image latents; needs the vae)."}),
            "vae": ("VAE",),
        }}

    RETURN_TYPES = ("LATENT", "LATENT")
    RETURN_NAMES = ("output", "low_res")
    FUNCTION = "sample"
    CATEGORY = "ZLD/sampling/samplers"
    DESCRIPTION = "Two-stage x0 lift (after H3 SelfLift): low-resolution steps, then the predicted x0 is enlarged (latent filter or an upscale model), re-noised to the split sigma with the run's own noise, and finished at full resolution. Replaces SamplerCustomAdvanced."

    def sample(self, noise, guider, sampler, sigmas, latent_image, split_step, scale, x0_filter, noise_mode="splat",
               fresh_share=0.3, high_sampler=None, latent_upscale_model=None, upscale_model=None, vae=None):
        from .canvas import x0_lift
        lat = _latent_in(guider.model_patcher, latent_image)
        lat_d = dict(latent_image, samples=lat)
        nz = noise.generate_noise(lat_d)
        cb = _preview_cb(guider, sigmas)
        out, low = x0_lift(guider, sampler, sigmas, nz, lat, noise.seed, split_step, scale, x0_filter, noise_mode,
                           fresh_share, high_sampler, latent_upscale_model, upscale_model, vae, cb,
                           not comfy.utils.PROGRESS_BAR_ENABLED)
        return (_latent_out(latent_image, out), _latent_out(latent_image, low))


# :: Progressive Canvas -------------------------------------------------------

class ProgressiveCanvasSampler:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "noise": ("NOISE",), "guider": ("GUIDER",), "sampler": ("SAMPLER",), "sigmas": ("SIGMAS",),
            "latent_image": ("LATENT", {"tooltip": "The BASE-resolution latent (the size the model is happiest at)."}),
            "plan": ("STRING", {"default": "2@0.35, 4@0.6",
                "tooltip": "scale@where: the canvas becomes `scale` x the base size at that point of the run (a fraction of the steps, or a step number). '2@0.35, 4@0.6' = 1x, then 2x from 35%, then 4x from 60%."}),
            "x0_filter": (["ewa", "bicubic", "bilinear", "aniso"], {"default": "ewa", "tooltip": "How the clean estimate is enlarged at each lift. ewa: anti-aliased round footprints. aniso: structure-tensor splats aligned with edges (latent-splat concept C4)."}),
            "noise_mode": (["splat", "fresh"], {"default": "splat", "tooltip": "splat: keep the run's own noise through each lift (integral noise). fresh: new noise at each size."}),
            "anchor": ("BOOLEAN", {"default": True,
                "tooltip": "Parent anchor: in each lifted stage, where the low frequencies of x0 drift from the parent stage's x0, pull them back to the parent's."}),
            "anchor_tolerance": ("FLOAT", {"default": 0.35, "min": 0.0, "max": 5.0, "step": 0.01,
                "tooltip": "Low-band drift (in channel std units) that is allowed before the anchor starts pulling; full pull at twice this."}),
            "anchor_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05}),
            "anchor_until_sigma": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01,
                "tooltip": "Stop anchoring below this sigma (0 = anchor to the end of each stage)."}),
        }, "optional": {
            "top_guider": ("GUIDER", {"tooltip": "Guider for the last (largest) stage, for example one built on a Checkerboard-patched model or with a different cfg."}),
        }}

    RETURN_TYPES = ("LATENT",)
    FUNCTION = "sample"
    CATEGORY = "ZLD/sampling/samplers"
    DESCRIPTION = "Grows the canvas during one run (1x -> 2x -> 4x ...). Each lift keeps the trajectory's own noise (Splat Resample), and lifted stages are anchored to their parent's low frequencies where they drift (CanvasDrift-style check in latent space). Replaces SamplerCustomAdvanced."

    def sample(self, noise, guider, sampler, sigmas, latent_image, plan, x0_filter, anchor, anchor_tolerance,
               anchor_strength, anchor_until_sigma, noise_mode="splat", top_guider=None):
        from .canvas import progressive_canvas
        lat = _latent_in(guider.model_patcher, latent_image)
        nz = noise.generate_noise(dict(latent_image, samples=lat))
        out = progressive_canvas(guider, sampler, sigmas, nz, lat, noise.seed, plan, x0_filter, noise_mode,
                                 anchor, anchor_tolerance, anchor_strength, anchor_until_sigma, top_guider,
                                 _preview_cb(guider, sigmas), not comfy.utils.PROGRESS_BAR_ENABLED)
        return (_latent_out(latent_image, out),)


# :: CanvasDrift Sampler ------------------------------------------------------

_OVERLAP_RENOISE = ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05,
    "tooltip": "Fresh noise where tiles overlap (MaxCD, arXiv 2612.34797), against flat or doubled structure at the seams. The value is the share of the frequency band that is renewed: 0 = off, 0.25 = the paper's setting, higher also renews finer detail and looks softer. No extra model calls."})


class CanvasDriftSampler:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "noise": ("NOISE",), "guider": ("GUIDER",), "sigmas": ("SIGMAS",),
            "latent_image": ("LATENT", {"tooltip": "The BASE-resolution image latent; tiles are this size."}),
            "plan": ("STRING", {"default": "1, 2, 4, 4",
                "tooltip": "Canvas scale per step ('1, 2, 4, 4' = the paper's 1K -> 2K -> 4K -> 4K over 4 steps; the last value repeats), or scale@where change points like Progressive Canvas ('2@0.3, 4@0.6')."}),
            "tile_overlap": ("FLOAT", {"default": 0.25, "min": 0.0, "max": 0.75, "step": 0.05}),
            "accept": ("FLOAT", {"default": 0.6, "min": -1.0, "max": 1.0, "step": 0.05,
                "tooltip": "A fine tile is kept when the cosine between its low band and the coarse proposal's is at least this; below it the tile keeps only its detail on the coarse structure."}),
            "detail_keep": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "Rejected tiles: how much of the fine tile's detail stays on the coarse structure."}),
            "drift": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05,
                "tooltip": "Consistency drift: how much of the low-band disagreement left between the merged canvas and the coarse proposal is corrected each step."}),
            "noise_mode": (["splat", "fresh"], {"default": "splat", "tooltip": "Noise when the canvas grows: the run's own (integral noise) or fresh."}),
        }, "optional": {
            "overlap_renoise": _OVERLAP_RENOISE,
        }}

    RETURN_TYPES = ("LATENT",)
    FUNCTION = "sample"
    CATEGORY = "ZLD/sampling/samplers"
    DESCRIPTION = "CanvasDrift-style high resolution for image models (Qwen-Image 2.1, MOSS, FIBO 2, FLUX.2 Klein, Z-Image): coarse full-scene proposal + base-sized fine tiles every step, a coarse check per tile, and a consistency drift on one growing canvas. Euler steps; cost per step is 1 + tiles guided calls."

    def sample(self, noise, guider, sigmas, latent_image, plan, tile_overlap, accept, detail_keep, drift,
               noise_mode="splat", overlap_renoise=0.0):
        from .canvas import canvas_drift
        lat = _latent_in(guider.model_patcher, latent_image)
        nz = noise.generate_noise(dict(latent_image, samples=lat))
        out = canvas_drift(guider, sigmas, nz, lat, noise.seed, plan, tile_overlap, accept, detail_keep, drift,
                           noise_mode, _preview_cb(guider, sigmas), overlap_renoise)
        return (_latent_out(latent_image, out),)


_B5_NODES = {
    "MotionFloor": MotionFloor,
    "SteeredNoiseSampler": SteeredNoiseSampler,
    "X0LiftSampler": X0LiftSampler,
    "ProgressiveCanvasSampler": ProgressiveCanvasSampler,
    "CanvasDriftSampler": CanvasDriftSampler,
}
_B5_NAMES = {
    "MotionFloor": "Motion Floor",
    "SteeredNoiseSampler": "Steered Noise Sampler",
    "X0LiftSampler": "X0 Lift Sampler",
    "ProgressiveCanvasSampler": "Progressive Canvas Sampler",
    "CanvasDriftSampler": "CanvasDrift Sampler",
}
NODE_CLASS_MAPPINGS.update(_B5_NODES)
NODE_DISPLAY_NAME_MAPPINGS.update(_B5_NAMES)


# :: ESTRA Sparse Attention ---------------------------------------------------

class ESTRASparseAttention:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "density": ("FLOAT", {"default": 0.05, "min": 0.005, "max": 0.5, "step": 0.005,
                "tooltip": "Fraction of keys each query group attends to exactly (paper: 5%, down to 1%). The rest enter through their cluster means."}),
            "query_clusters": ("INT", {"default": 64, "min": 4, "max": 1024, "tooltip": "C_q, query groups per head (paper 300). More = finer key selection, more overhead."}),
            "key_clusters": ("INT", {"default": 256, "min": 8, "max": 4096, "tooltip": "C_k, key clusters per head (paper 1000). More = better representatives for the unselected keys."}),
            "kmeans_iters_first": ("INT", {"default": 8, "min": 1, "max": 100, "tooltip": "k-means iterations on the first call of a run (paper 50)."}),
            "kmeans_iters": ("INT", {"default": 2, "min": 1, "max": 20, "tooltip": "k-means iterations on later calls, warm-started from the previous centroids (paper 2)."}),
            "delta_max": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 4.0, "step": 0.1,
                "tooltip": "Cap on the variance correction (VCM) of a representative's logit (paper: 1, or 2 at density <= 3%). 0 = plain log-count means."}),
            "min_tokens": ("INT", {"default": 4096, "min": 64, "max": 1 << 20, "tooltip": "Attention calls with fewer keys run dense."}),
            "dense_first_percent": _pct(0.0, "Steps at the start that run dense (paper appendix: 10 of 50 = 0.2)."),
            "dense_last_percent": _pct(0.0, "Steps at the end that run dense."),
            "check_error_every": ("INT", {"default": 0, "min": 0, "max": 100000,
                "tooltip": "Every n-th sparse call, also compute dense attention and log the relative error (slow; for tuning). 0 = off."}),
        }, "optional": {
            "log_tag": _log_tag_input(),
            "moment_rank": ("INT", {"default": 0, "min": 0, "max": 16,
                "tooltip": "Moment Splat representatives (latent-splat concept C3): each key cluster enters as a Gaussian, its logit gets the per-query quadratic term 1/2 s^2 q^T Sigma q along its top-r covariance directions (clipped at delta_max) and its value is tilted toward the keys the query favours (mu_v + s Sigma_vk q). 0 = ESTRA's VCM. 2 is a good start; it costs a few extra passes over the keys per call."}),
        }}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "ZLD/model_patches"
    DESCRIPTION = "ESTRA sparse attention (arXiv 2611.10448) in PyTorch: query groups attend exactly to their top keys and to variance-corrected cluster means for the rest. Text, reference and audio rows stay exact on MiniMax H3. A reference implementation: quality as in the paper, speed depends on your GPU (no fused kernels)."

    def patch(self, model, density, query_clusters, key_clusters, kmeans_iters_first, kmeans_iters, delta_max,
              min_tokens, dense_first_percent, dense_last_percent, check_error_every, moment_rank=0, log_tag=""):
        from .estra import patch_model
        m, _ = patch_model(model, density=density, q_clusters=query_clusters, k_clusters=key_clusters,
                           iters_first=kmeans_iters_first, iters=kmeans_iters, delta_max=delta_max,
                           min_tokens=min_tokens, dense_first=dense_first_percent, dense_last=dense_last_percent,
                           check_every=check_error_every, moments=moment_rank, log_tag=log_tag)
        return (m,)


NODE_CLASS_MAPPINGS["ESTRASparseAttention"] = ESTRASparseAttention
NODE_DISPLAY_NAME_MAPPINGS["ESTRASparseAttention"] = "ESTRA Sparse Attention"


# :: QUASAR Sparse Attention --------------------------------------------------

class QUASARSparseAttention:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "keep_blocks": ("INT", {"default": 52, "min": 1, "max": 4096,
                "tooltip": "K: key blocks each query block attends to exactly (paper, Wan 480p has 256 blocks: 39 / 52 / 64 = 85% / 80% / 75% sparse; Wan 720p has 591 blocks: 39 = 93% sparse). Ignored when keep_fraction > 0."}),
            "keep_fraction": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.005,
                "tooltip": "If > 0: keep this fraction of the key blocks instead of a fixed K, so one setting works across resolutions (0.2 = 80% sparse)."}),
            "block_q": ("INT", {"default": 128, "min": 16, "max": 1024, "step": 16, "tooltip": "Query block size in tokens (paper 128; 256 on B200)."}),
            "block_kv": ("INT", {"default": 128, "min": 16, "max": 1024, "step": 16, "tooltip": "Key/value block size in tokens (paper 128). Smaller blocks give finer selection and finer recovery summaries, more overhead. The flex backend needs block_q == block_kv."}),
            "recovery": ("BOOLEAN", {"default": True, "tooltip": "QUASAR's recovery: every key block that was not kept still enters the softmax through its mean key, log token count and mean value. Off = plain block-sparse attention (paper: AVG5 0.7926 off vs 0.8270 on at 90% sparsity)."}),
            "force_local": ("BOOLEAN", {"default": False, "tooltip": "Always keep the key block that holds each query block's own tokens (not in the paper's Full-Domain rule; a safety net for fine detail)."}),
            "dense_first_percent": _pct(0.0, "Steps at the start that run dense (paper tests 0, 2 and 5 of 50 steps = 0, 0.04, 0.1; more dense steps = better quality, less speed-up)."),
            "dense_last_percent": _pct(0.0, "Steps at the end that run dense."),
            "dense_layers": ("STRING", {"default": "", "tooltip": "Transformer block indices that always run dense, e.g. 0 or 0,1,38-39. Empty = none."}),
            "min_tokens": ("INT", {"default": 4096, "min": 16, "max": 1 << 22, "tooltip": "Self-attention over fewer video tokens than this runs dense (audio streams, small images)."}),
            "backend": (["auto", "reference", "flex"], {"default": "auto", "tooltip": "reference = gathers + SDPA (correct everywhere, usually slower than dense). flex = torch FlexAttention block-sparse kernel (the path that can be faster; needs torch.compile). auto = flex on CUDA, reference elsewhere; a failing flex falls back to reference."}),
            "probe_every": ("INT", {"default": 0, "min": 0, "max": 100000, "tooltip": "Every n-th sparse call, also compute 256 video rows densely and record the relative error (with and without recovery), the softmax mass in the kept blocks and the recovery estimate's accuracy. Printed and logged per run. 0 = off."}),
            "log_tag": ("STRING", {"default": "", "tooltip": "If set, each sampling run appends a JSON summary (settings, call counts, probe results by phase and worst layers, timing) to output/zld_runs/<tag>.jsonl. The compare runner reads these."}),
            "timing": ("BOOLEAN", {"default": False, "tooltip": "Measure wall time spent in attention (sparse and dense calls). Adds a GPU sync per call."}),
        }, "optional": {
            "chunk_mb": ("INT", {"default": 512, "min": 16, "max": 65536, "tooltip": "reference backend: memory budget per chunk of query blocks."}),
            "fp32": ("BOOLEAN", {"default": False, "tooltip": "Compute the sparse attention in float32 (the paper merges in FP32). Slower; for checking."}),
            "blockfit": ("BOOLEAN", {"default": False, "tooltip": "BlockFit: on every sparse call, compute a few spread-out queries in full and adjust each head's block summaries to them, keeping the change only where the error on those queries drops. Works with any backend. Needs recovery."}),
            "fit_queries": ("INT", {"default": 0, "min": 0, "max": 4096, "tooltip": "BlockFit: how many queries per head are computed in full. 0 = as many as each query block has exact key blocks, the paper's choice."}),
            "fit_ridge": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 100.0, "step": 0.0001, "round": 0.0001, "tooltip": "BlockFit: how strongly changes are held back. 0 = chosen per head by predicting each test query from the others; heads that gain nothing stay unchanged. A fixed value uses the paper's own rule, but the paper doesn't say which value it used."}),
        }}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "ZLD/model_patches"
    DESCRIPTION = "QUASAR sparse attention (arXiv 2612.14231): each video query block attends exactly to its top-K key blocks (pooled-score selection) and to the remaining blocks through their summaries (recovery). Training-free; paper: Wan2.1 720p 2.41x, MiniMax H3 1.55x end to end. Text, reference and audio rows stay exact on H3. Use probe_every and log_tag to tune it."

    def patch(self, model, keep_blocks, keep_fraction, block_q, block_kv, recovery, force_local, dense_first_percent,
              dense_last_percent, dense_layers, min_tokens, backend, probe_every, log_tag, timing, chunk_mb=512, fp32=False,
              blockfit=False, fit_queries=0, fit_ridge=0.0):
        from .quasar import patch_model
        m, _ = patch_model(model, block_q=block_q, block_kv=block_kv, keep_blocks=keep_blocks,
                           keep_fraction=keep_fraction, recovery=recovery, force_local=force_local,
                           min_tokens=min_tokens, dense_first=dense_first_percent, dense_last=dense_last_percent,
                           dense_layers=dense_layers, backend=backend, chunk_mb=chunk_mb, probe_every=probe_every,
                           log_tag=log_tag, fp32=fp32, timing=timing, blockfit=blockfit, fit_probes=fit_queries, fit_ridge=fit_ridge)
        return (m,)


NODE_CLASS_MAPPINGS["QUASARSparseAttention"] = QUASARSparseAttention
NODE_DISPLAY_NAME_MAPPINGS["QUASARSparseAttention"] = "QUASAR Sparse Attention"


# :: ==========================================================================
# ::
# :: Grouped Residual Cache (LiteCa-style block cache, any model)
# ::
# :: ==========================================================================

class GroupedResidualCache:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL", {"tooltip": "Any model with a transformer block list: MOSS, Qwen-Image 2.1, FIBO 2, LTX-2, MiniMax H3, Flux family, ACE-Step 1.5, YuE 2."}),
            "groups": ("INT", {"default": 4, "min": 1, "max": 64,
                "tooltip": "The block list is split into this many contiguous groups; each keeps one residual (group output - group input) per anchor and gets its own fitted lambda. 1 = one residual for the whole stack (cheapest memory, coarsest). More groups = finer forecast, more memory (2 hidden states per group per stream)."}),
            "interval": ("INT", {"default": 3, "min": 1, "max": 20,
                "tooltip": "An anchor (every block runs) every this many steps after the warm-up; the steps between skip the blocks and use the forecast. 1 = no skipping. 3 = roughly 2.5x fewer block evaluations in the middle of the schedule."}),
            "warmup_steps": ("INT", {"default": 3, "min": 1, "max": 100, "tooltip": "First steps always run in full (layout forms here)."}),
            "final_full_steps": ("INT", {"default": 1, "min": 0, "max": 100, "tooltip": "Last steps always run in full (fine detail)."}),
            "order": ("INT", {"default": 1, "min": 0, "max": 1,
                "tooltip": "0: reuse the last anchor's residual as is (residual caching). 1: extrapolate it in sigma from the last two anchors (TaylorSeer first order), scaled by lambda."}),
            "calibrate": ("BOOLEAN", {"default": True,
                "tooltip": "Order 1: refit each group's lambda at every anchor so the previous forecast would have hit the real residual (LiteCa's test-time correction, fitted in hidden space). Off = lambda 1 (plain Taylor)."}),
            "lambda_max": ("FLOAT", {"default": 1.5, "min": 0.0, "max": 4.0, "step": 0.05,
                "tooltip": "Upper clip of the fitted lambda (the lower clip is 0, plain residual caching)."}),
        }, "optional": {
            "log_tag": _log_tag_input(),
            "pace_anchors": ("PACE_ANCHORS", {"tooltip": "Optional anchor table from PACE Anchors: the blocks run in full exactly on these steps (interval and warm-up are then unused)."}),
        }}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "ZLD/model_patches"
    DESCRIPTION = ("Grouped Residual Cache: a model-agnostic version of LiteCa (arXiv 2612.06318). On anchor steps every "
                   "block runs and each block group's residual is stored; on the steps between, each group's first block "
                   "adds a forecast residual and the rest of the group is skipped. Memory is two hidden states per group "
                   "per stream instead of one cache per module. The embedder and final layer always run.")

    def patch(self, model, groups, interval, warmup_steps, final_full_steps, order, calibrate, lambda_max, log_tag="",
              pace_anchors=None):
        from .feature_cache import apply_cache
        return (apply_cache(model, groups=groups, interval=interval, warmup=warmup_steps, final=final_full_steps,
                            order=order, calibrate=calibrate, lambda_max=lambda_max, log_tag=log_tag,
                            pace_anchors=pace_anchors),)


NODE_CLASS_MAPPINGS["GroupedResidualCache"] = GroupedResidualCache
NODE_DISPLAY_NAME_MAPPINGS["GroupedResidualCache"] = "Grouped Residual Cache (LiteCa)"


# :: ==========================================================================
# ::
# :: Ordered events: construct (guider), verify (scorer); repair lives in Search Recycler
# ::
# :: ==========================================================================

class OrderedEventsGuider:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",), "clip": ("CLIP",),
            "positive": ("CONDITIONING", {"tooltip": "The global prompt for the whole clip."}),
            "negative": ("CONDITIONING",),
            "events": ("STRING", {"multiline": True, "default": "a man opens the door\nhe walks into the room\nhe sits down at the table",
                "tooltip": "The events in order, one per line (or 'A then B then C'). An optional leading 'weight:' sets an event's relative length, e.g. '2: he walks in'. Each caption should describe only its own event."}),
            "cfg": ("FLOAT", {"default": 4.0, "min": 0.0, "max": 100.0, "step": 0.1, "round": 0.01}),
            "overlap": _pct(0.1, "How far neighbouring event windows overlap (fraction of the clip)."),
            "soft": _pct(0.06, "Cross-fade width at window edges (fraction of the clip)."),
            "global_weight": _pct(0.3, "Share of the global prompt's prediction mixed into every window."),
        }}

    RETURN_TYPES = ("GUIDER",)
    FUNCTION = "get_guider"
    CATEGORY = "ZLD/sampling/guiders"
    DESCRIPTION = ("Ordered events, construct step: an ordered event list becomes Timed Prompt Guider windows on the video "
                   "stream (each event its share of the clip, in order, soft edges). Pair it with Event Order Verifier as "
                   "a search scorer and Search Recycler event_repair to verify and repair the order. "
                   "1 + events model calls per step (+ negative).")

    def get_guider(self, model, clip, positive, negative, events, cfg, overlap, soft, global_weight):
        from .audio_guidance import TimedPromptGuider as Impl
        from .events import parse_events, event_windows
        ev = parse_events(events)
        if not ev:
            raise ValueError("Ordered Events Guider: no events found.")
        wins = event_windows([w for w, _ in ev], overlap)
        conds = {"positive": positive, "negative": negative}
        for j, (_, cap) in enumerate(ev):
            conds[f"window_{j}"] = clip.encode_from_tokens_scheduled(clip.tokenize(cap))
        g = Impl(model, wins, 0.0, soft, global_weight, "video")
        g.inner_set_conds(conds)
        g.set_cfg(cfg)
        print("[ZLD][Events] " + "; ".join(f"{a:.2f}-{b:.2f}: {cap}" for (a, b), (_, cap) in zip(wins, ev)))
        return (g,)


class EventOrderVerifierNode:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "probe_sigma": ("FLOAT", {"default": 0.6, "min": 0.05, "max": 1.0, "step": 0.01,
                "tooltip": "Noise level the candidate is re-noised to before the event prompts are compared. Mid values judge layout and motion; lower values judge detail."}),
            "probes": ("INT", {"default": 1, "min": 1, "max": 4,
                "tooltip": "Number of probe noise levels, spread from probe_sigma down to probe_sigma/2 and averaged. Each costs events + 1 model calls per candidate."}),
            "order_weight": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 10.0, "step": 0.05, "tooltip": "Weight of the 'events in the right order' term (0..1)."}),
            "coverage_weight": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 10.0, "step": 0.05, "tooltip": "Weight of the 'each event fills its own window' term (0..1)."}),
            "sharpness": ("FLOAT", {"default": 4.0, "min": 0.1, "max": 50.0, "step": 0.1, "tooltip": "How decisively each frame is assigned to the event that explains it best."}),
            "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff, "tooltip": "Seed of the shared probe noise."}),
        }, "optional": {
            "clip": ("CLIP", {"tooltip": "Only when the search's guider is not an Ordered Events / Timed Prompt Guider: encodes the events below."}),
            "events": ("STRING", {"multiline": True, "default": "", "tooltip": "Only with clip: the events in order (same format as Ordered Events Guider)."}),
        }}

    RETURN_TYPES = ("ZLD_SCORER",)
    FUNCTION = "get"
    CATEGORY = "ZLD/sampling/samplers"
    DESCRIPTION = ("Ordered events, verify step: a search scorer for Seed Pruning / NR-SMC. Per frame, it measures which "
                   "event prompt explains the candidate best (a per-frame diffusion classifier at a probe noise level) and "
                   "scores whether the events land in order and in their windows. Works on any video model, no attention hooks.")

    def get(self, probe_sigma, probes, order_weight, coverage_weight, sharpness, seed, clip=None, events=""):
        from .events import EventOrderVerifier, parse_events, event_windows
        sig = [probe_sigma * (1.0 - 0.5 * k / max(1, probes - 1)) for k in range(probes)] if probes > 1 else [probe_sigma]
        raw, wins = None, None
        if clip is not None and events.strip():
            ev = parse_events(events)
            raw = [clip.encode_from_tokens_scheduled(clip.tokenize(cap)) for _, cap in ev]
            wins = event_windows([w for w, _ in ev], 0.0)
        return (EventOrderVerifier(sig, order_weight, coverage_weight, sharpness, seed, raw, wins),)


NODE_CLASS_MAPPINGS["OrderedEventsGuider"] = OrderedEventsGuider
NODE_DISPLAY_NAME_MAPPINGS["OrderedEventsGuider"] = "Ordered Events Guider"
NODE_CLASS_MAPPINGS["EventOrderVerifier"] = EventOrderVerifierNode
NODE_DISPLAY_NAME_MAPPINGS["EventOrderVerifier"] = "Event Order Verifier"


# :: ==========================================================================
# ::
# :: Revisit Memory (any model): memory bank + x0 pull on revisited surfaces
# ::
# :: ==========================================================================

class RevisitMemoryBank:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "latent": ("LATENT", {"tooltip": "Earlier clip(s): the latent of the previous segment(s) of a long video (video part is used)."}),
            "max_frames": ("INT", {"default": 8, "min": 1, "max": 256, "tooltip": "Latent frames kept in the memory."}),
            "selection": (["coverage gain (CovRAG)", "evenly spaced", "most recent", "for the next shot (POT-RAG)"], {"default": "coverage gain (CovRAG)",
                "tooltip": "for the next shot: the past frames most like what the last frames show, for a shot that carries on from here (POT-RAG). coverage gain: greedily the frame that covers most of what the chosen frames do not yet show (CovRAG's residual coverage gain), so a place seen once is kept even in a long history."}),
        }, "optional": {
            "previous_memory": ("ZLD_MEMORY", {"tooltip": "Chain banks across segments: the new frames are selected together with this memory's."}),
            "keep_first_frame": ("BOOLEAN", {"default": False, "tooltip": "Always keep the very first frame, so the opening look is never forgotten. When you chain banks, turn it on in each of them."}),
            "query_frames": ("INT", {"default": 4, "min": 1, "max": 32, "tooltip": "for the next shot only: how many of the last frames describe where the video is now."}),
            "exclude_recent": ("INT", {"default": 5, "min": 0, "max": 64, "tooltip": "for the next shot only: frames just before those that are too recent to be worth remembering."}),
        }}

    RETURN_TYPES = ("ZLD_MEMORY",)
    FUNCTION = "build"
    CATEGORY = "ZLD/retrieval"
    DESCRIPTION = "Revisit Memory, bank: picks the latent frames of earlier clips worth remembering (CovRAG coverage gain)."

    def build(self, latent, max_frames, selection, previous_memory=None, keep_first_frame=False, query_frames=4, exclude_recent=5):
        from .revisit import build_memory
        return (build_memory(latent, max_frames, selection, previous_memory, keep_first_frame, query_frames, exclude_recent),)


class RevisitMemoryGuidance:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "memory": ("ZLD_MEMORY",),
            "strength": ("FLOAT", {"default": 0.6, "min": 0.0, "max": 3.0, "step": 0.05,
                "tooltip": "Pull toward the remembered surface, applied as strength x sigma^2 (strong early, fading out)."}),
            "match_threshold": _pct(0.6, "Cosine match (pooled latent tokens) above which a token counts as a revisit; the gate ramps from here to 1."),
            "context_frames": ("INT", {"default": 2, "min": 0, "max": 64,
                "tooltip": "First latent frames of this clip that are the recent context (an extension's overlap or first frame). They are never pulled, and tokens that already match them are not pulled either."}),
            "pool": ("INT", {"default": 2, "min": 1, "max": 16, "tooltip": "Matching and pulling happen on a grid pooled by this factor (the pull is low-band only: colour and layout, not fine detail)."}),
            "sigma_min": _pct(0.2, "Off below this noise level."),
            "sigma_max": _pct(1.0, "Off above this noise level."),
            "motion_floor": _pct(0.8, "If the pull lowers the clip's motion energy below this share, it is scaled down (memory must not freeze the scene). 0 = off."),
        }}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "ZLD/retrieval"
    DESCRIPTION = ("Revisit Memory: when the video returns to a place an earlier clip showed, the matching tokens' low band is "
                   "pulled toward the remembered latent (MemCWM's idea, done as Retrieval Guidance's x0 pull with a revisit "
                   "gate, so it works on any video model). No extra model calls.")

    def patch(self, model, memory, strength, match_threshold, context_frames, pool, sigma_min, sigma_max, motion_floor):
        from .revisit import make_revisit_post_cfg
        m = model.clone()
        m.set_model_sampler_post_cfg_function(make_revisit_post_cfg(memory, strength, match_threshold, context_frames,
                                                                    pool, sigma_min, sigma_max, motion_floor))
        return (m,)


NODE_CLASS_MAPPINGS["RevisitMemoryBank"] = RevisitMemoryBank
NODE_DISPLAY_NAME_MAPPINGS["RevisitMemoryBank"] = "Revisit Memory Bank"
NODE_CLASS_MAPPINGS["RevisitMemoryGuidance"] = RevisitMemoryGuidance
NODE_DISPLAY_NAME_MAPPINGS["RevisitMemoryGuidance"] = "Revisit Memory Guidance"


# :: ==========================================================================
# ::
# :: Splat VAE Decode
# ::
# :: ==========================================================================

class SplatVAEDecode:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "samples": ("LATENT",),
            "vae": ("VAE",),
            "scale": ("FLOAT", {"default": 2.0, "min": 0.5, "max": 4.0, "step": 0.05,
                "tooltip": "Output size relative to a normal decode. The latent is EWA-resampled and every decoder conv kernel is splatted to match, so the same picture is rendered with its nonlinearities at the new size."}),
            "footprint": ("FLOAT", {"default": 0.5, "min": 0.1, "max": 2.0, "step": 0.05,
                "tooltip": "EWA reconstruction width of the latent resample (cells). Lower = crisper, higher = smoother."}),
        }, "optional": {
            "frame_scale": ("INT", {"default": 1, "min": 1, "max": 8,
                "tooltip": "Video: frames per decoded frame interval (1 = off). 2 doubles the frame rate: each in-between frame is drawn as Gaussian splats moved along the motion between its two neighbours (after GaMEnhancer)."}),
            "motion_radius": ("INT", {"default": 4, "min": 1, "max": 12,
                "tooltip": "Search radius of the motion estimate, in pixels at the ~320 px working size (per pyramid level). Raise for fast motion."}),
            "motion_footprint": ("FLOAT", {"default": 0.5, "min": 0.1, "max": 2.0, "step": 0.05,
                "tooltip": "Size of each moved pixel's Gaussian. Higher fills gaps more smoothly, lower stays sharper."}),
        }}

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "decode"
    CATEGORY = "ZLD/latent"
    DESCRIPTION = ("Splat VAE Decode: decodes at scale x the normal size by resampling the latent (EWA) and splatting the "
                   "decoder's kernels onto the finer grid (each tap spread as a tent, mass kept). No new detail, but edges "
                   "are rendered at the target resolution instead of interpolated. Optional frame_scale adds in-between "
                   "frames as motion-moved Gaussian splats.")

    def decode(self, samples, vae, scale, footprint, frame_scale=1, motion_radius=4, motion_footprint=0.5):
        from .splat_vae import splat_decode, temporal_splat
        img = splat_decode(vae, samples["samples"], scale, footprint)
        if img.ndim == 5:
            if int(frame_scale) > 1:
                img = torch.cat([temporal_splat(v, frame_scale, motion_radius, motion_footprint) for v in img], 0)
            else:
                img = img.reshape(-1, *img.shape[-3:])
        elif int(frame_scale) > 1 and img.shape[0] > 1:
            img = temporal_splat(img, frame_scale, motion_radius, motion_footprint)
        return (img,)


NODE_CLASS_MAPPINGS["SplatVAEDecode"] = SplatVAEDecode
NODE_DISPLAY_NAME_MAPPINGS["SplatVAEDecode"] = "Splat VAE Decode"


# :: ==========================================================================
# ::
# :: Prompt Splats (latent-splatting concept C2)
# ::
# :: ==========================================================================

class PromptSplat:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "conditioning": ("CONDITIONING", {"tooltip": "The subject's prompt (its 'colour')."}),
            "cx": _pct(0.5, "Footprint centre, x (fraction of the width; for audio latents, of the length)."),
            "cy": _pct(0.5, "Footprint centre, y (fraction of the height). Ignored on audio latents."),
            "width": ("FLOAT", {"default": 0.4, "min": 0.01, "max": 2.0, "step": 0.01,
                "tooltip": "Footprint width where it falls to half strength (fraction of the canvas width)."}),
            "height": ("FLOAT", {"default": 0.6, "min": 0.01, "max": 2.0, "step": 0.01,
                "tooltip": "Footprint height where it falls to half strength (fraction of the canvas height)."}),
            "angle": ("FLOAT", {"default": 0.0, "min": -180.0, "max": 180.0, "step": 1.0,
                "tooltip": "Rotation of the ellipse in degrees (clockwise on screen)."}),
            "opacity": _pct(1.0, "Peak opacity. 1 = fully covers what is behind it at its centre; lower lets the subjects behind and the global prompt show through."),
            "depth": ("INT", {"default": 0, "min": 0, "max": 99,
                "tooltip": "Depth rank: lower is in front. Where two subjects overlap, the front one occludes the back one instead of averaging."}),
        }, "optional": {
            "splats": ("ZLD_PROMPT_SPLATS", {"tooltip": "Chain earlier Prompt Splat nodes here."}),
            "path": ("STRING", {"multiline": True, "default": "",
                "tooltip": "Video only, optional motion path: one key per line, 't: cx, cy[, width, height, angle]' with t the fraction of the clip (0..1). Missing values keep the widget values; keys are linearly interpolated."}),
        }}

    RETURN_TYPES = ("ZLD_PROMPT_SPLATS",)
    FUNCTION = "add"
    CATEGORY = "ZLD/conditioning"
    DESCRIPTION = ("Prompt Splat: one subject as a Gaussian footprint on the latent canvas (centre, size, rotation, opacity, "
                   "depth rank, prompt, optional motion path). Chain several and feed Prompt Splat Guider.")

    def add(self, conditioning, cx, cy, width, height, angle, opacity, depth, splats=None, path=""):
        from .prompt_splats import parse_path
        prev = list(splats or [])
        sp = {"cond": conditioning, "cx": cx, "cy": cy, "width": width, "height": height, "angle": angle,
              "opacity": opacity, "depth": depth, "path": parse_path(path), "index": len(prev)}
        return (prev + [sp],)


class PromptSplatGuiderNode:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "positive": ("CONDITIONING", {"tooltip": "Global / background prompt: whatever the splats leave uncovered (the transmittance that reaches the back)."}),
            "negative": ("CONDITIONING",),
            "splats": ("ZLD_PROMPT_SPLATS",),
            "cfg": ("FLOAT", {"default": 4.0, "min": 0.0, "max": 100.0, "step": 0.1, "round": 0.01}),
            "hardness": ("FLOAT", {"default": 1.0, "min": 0.5, "max": 8.0, "step": 0.1,
                "tooltip": "Footprint profile. 1 = Gaussian; higher = flatter top and sharper rim (same half-strength size)."}),
            "adaptive": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 4.0, "step": 0.05,
                "tooltip": "Adaptive opacity: 0 = plain ellipses. Higher lets per-token evidence (where the subject's prediction differs most from the global one, DiffEdit-style) reshape each footprint toward the subject's real silhouette: the ellipse is the prior."}),
        }}

    RETURN_TYPES = ("GUIDER",)
    FUNCTION = "get_guider"
    CATEGORY = "ZLD/sampling/guiders"
    DESCRIPTION = ("Prompt Splat Guider: composites each subject's guided prediction front to back with transmittance "
                   "(x0 = sum T_k a_k G_k x0_k + T_end x0_global), so overlapping subjects occlude instead of blending into "
                   "hybrids. Footprints are soft, rotatable and can follow a motion path in video. Applies to the video/image "
                   "stream; audio streams take the global prompt. 1 + subjects model calls per step (+ negative).")

    def get_guider(self, model, positive, negative, splats, cfg, hardness, adaptive):
        from .prompt_splats import PromptSplatGuider
        if not splats:
            raise ValueError("Prompt Splat Guider: no splats connected.")
        conds = {"positive": positive, "negative": negative}
        for s in splats:
            conds[f"splat_{s['index']}"] = s["cond"]
        meta = [{k: v for k, v in s.items() if k != "cond"} for s in splats]
        g = PromptSplatGuider(model, meta, hardness, adaptive)
        g.inner_set_conds(conds)
        g.set_cfg(cfg)
        return (g,)


class PromptSplatsPreview:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "splats": ("ZLD_PROMPT_SPLATS",),
            "width": ("INT", {"default": 512, "min": 16, "max": 4096, "step": 8}),
            "height": ("INT", {"default": 512, "min": 16, "max": 4096, "step": 8}),
            "frames": ("INT", {"default": 1, "min": 1, "max": 1024, "tooltip": "Frames to draw (>1 shows the motion paths)."}),
            "hardness": ("FLOAT", {"default": 1.0, "min": 0.5, "max": 8.0, "step": 0.1}),
        }}

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "render"
    CATEGORY = "ZLD/conditioning"
    DESCRIPTION = "Draws the prompt splats as coloured ellipses, front to back with transmittance, to check layout and paths."

    def render(self, splats, width, height, frames, hardness):
        from .prompt_splats import render_preview
        return (render_preview(splats, width, height, frames, hardness),)


NODE_CLASS_MAPPINGS["PromptSplat"] = PromptSplat
NODE_DISPLAY_NAME_MAPPINGS["PromptSplat"] = "Prompt Splat"
NODE_CLASS_MAPPINGS["PromptSplatGuider"] = PromptSplatGuiderNode
NODE_DISPLAY_NAME_MAPPINGS["PromptSplatGuider"] = "Prompt Splat Guider"
NODE_CLASS_MAPPINGS["PromptSplatsPreview"] = PromptSplatsPreview
NODE_DISPLAY_NAME_MAPPINGS["PromptSplatsPreview"] = "Prompt Splats Preview"


# :: ==========================================================================
# ::
# :: Flow Splat Consistency (latent-splatting concept C5)
# ::
# :: ==========================================================================

class FlowSplatConsistency:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "strength": _pct(0.5, "How far each frame's low band moves toward its motion-compensated neighbours (per step, gated by confidence)."),
            "search_radius": ("INT", {"default": 3, "min": 1, "max": 8,
                "tooltip": "Largest motion between neighbouring latent frames that block matching looks for, in latent cells. Raise for fast motion (costs (2R+1)^2 correlations)."}),
            "footprint": ("FLOAT", {"default": 0.5, "min": 0.1, "max": 2.0, "step": 0.05,
                "tooltip": "Splat footprint (cells) before it is stretched by the motion field's Jacobian. Larger = smoother, fills small holes."}),
            "band": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 4.0, "step": 0.1,
                "tooltip": "Gaussian blur (cells) defining the low band that is pulled. 0 = the full latent (strong, can smear detail); 1-2 = colour and shading only."}),
            "fb_tolerance": ("FLOAT", {"default": 0.5, "min": 0.05, "max": 4.0, "step": 0.05,
                "tooltip": "Forward-backward check: how far (cells) t -> t+1 -> t may miss home before a cell counts as occluded and is left alone."}),
            "speed_depth": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 8.0, "step": 0.1,
                "tooltip": "Soft z-buffer: where splats collide, faster-moving ones are in front (foreground). 0 = plain average."}),
            "sigma_min": _pct(0.1, "Off below this noise level."),
            "sigma_max": _pct(0.9, "Off above this noise level."),
            "motion_floor": _pct(0.8, "If the pull lowers the clip's motion energy below this share, it is halved until it does not. 0 = off."),
        }}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "ZLD/model_patches"
    DESCRIPTION = ("Flow Splat Consistency: each step, latent motion between frames is estimated by block matching, every "
                   "cell is forward-splatted into the next frame (and backward into the previous) as an EWA footprint "
                   "stretched by the motion's Jacobian, with faster splats in front, and each frame's low band is pulled "
                   "toward its splatted neighbours where a forward-backward check passes. Less flicker and texture swimming. "
                   "No model calls; video latents only.")

    def patch(self, model, strength, search_radius, footprint, band, fb_tolerance, speed_depth, sigma_min, sigma_max,
              motion_floor):
        from .flow_splat import make_flow_splat_post_cfg
        m = model.clone()
        m.set_model_sampler_post_cfg_function(make_flow_splat_post_cfg(strength, search_radius, footprint, band,
                                                                       fb_tolerance, speed_depth, sigma_min, sigma_max,
                                                                       motion_floor))
        return (m,)


NODE_CLASS_MAPPINGS["FlowSplatConsistency"] = FlowSplatConsistency
NODE_DISPLAY_NAME_MAPPINGS["FlowSplatConsistency"] = "Flow Splat Consistency"


# :: ==========================================================================
# ::
# :: Uncertainty Splats (latent-splatting concept C6)
# ::
# :: ==========================================================================

class UncertaintySplatNoise:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "sampler": ("SAMPLER", {"tooltip": "A stochastic sampler (euler_ancestral, dpmpp_2m_sde, er_sde, ...). Deterministic samplers inject no noise and pass through unchanged."}),
            "estimate": (["history", "probe"], {"default": "history",
                "tooltip": "history: variance of each token's x0 prediction over the last steps (free). probe: change of x0 under a small random nudge, a finite-difference Jacobian (Tweedie covariance), 1 extra model call per step."}),
            "history": ("INT", {"default": 3, "min": 2, "max": 8, "tooltip": "Steps in the history estimate."}),
            "probe_size": ("FLOAT", {"default": 0.1, "min": 0.01, "max": 0.5, "step": 0.01,
                "tooltip": "Probe nudge as a fraction of sigma."}),
            "contrast": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 3.0, "step": 0.05,
                "tooltip": "How strongly uncertainty shapes the noise: gain = (u / mean u)^(contrast/2). 0 = plain noise."}),
            "footprint": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 8.0, "step": 0.1,
                "tooltip": "Gaussian splat (latent cells) applied to the uncertainty map before it becomes a gain, so the gain is smooth."}),
            "min_gain": ("FLOAT", {"default": 0.25, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "Lowest per-token noise gain (confident tokens)."}),
            "max_gain": ("FLOAT", {"default": 2.5, "min": 1.0, "max": 8.0, "step": 0.1, "tooltip": "Highest per-token noise gain (uncertain tokens)."}),
        }}

    RETURN_TYPES = ("SAMPLER",)
    FUNCTION = "get"
    CATEGORY = "ZLD/sampling/samplers"
    DESCRIPTION = ("Uncertainty Splats: each token's x0 uncertainty (history variance, or a 1-call Jacobian probe) is splatted "
                   "into a per-token gain on the sampler's injected noise, renormalised so the total noise energy is unchanged. "
                   "Confident tokens get less fresh noise and keep their detail; uncertain ones get more and can still change.")

    def get(self, sampler, estimate, history, probe_size, contrast, footprint, min_gain, max_gain):
        from .uncertainty_noise import UncertaintySplatSampler
        return (UncertaintySplatSampler(sampler, estimate, history, probe_size, contrast, footprint, min_gain, max_gain),)


NODE_CLASS_MAPPINGS["UncertaintySplatNoise"] = UncertaintySplatNoise
NODE_DISPLAY_NAME_MAPPINGS["UncertaintySplatNoise"] = "Uncertainty Splat Noise"


# :: ==========================================================================
# ::
# :: Splat Tokens (latent-splatting concept C1)
# ::
# :: ==========================================================================

class SplatTokens:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "merge_ratio": _pct(0.5, "Share of 2x2 token cells merged into one token on merge steps (the calmest ones). 0.5 = about 37% fewer video tokens."),
            "sigma_max": _pct(0.6, "Merging starts below this noise level (layout must be settled first)."),
            "sigma_min": _pct(0.05, "Merging stops below this noise level (the last steps run at full resolution)."),
            "full_first": ("INT", {"default": 2, "min": 1, "max": 50, "tooltip": "First steps always run at full token count (they also build the history)."}),
            "full_last": ("INT", {"default": 1, "min": 0, "max": 50, "tooltip": "Last steps always run at full token count."}),
            "detail_weight": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 5.0, "step": 0.05,
                "tooltip": "Weight of in-cell detail against x0 change when ranking cells. Higher keeps textured cells split."}),
        }, "optional": {
            "log_tag": _log_tag_input(),
        }}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "ZLD/model_patches"
    DESCRIPTION = ("Splat Tokens: on middle steps, settled 2x2 token cells become one token: variance-preserving mean input, "
                   "fractional RoPE position at the cell centre, output splatted back with a tent footprint plus each "
                   "cell's own detail from history. Cells split again as soon as they move. Every region is computed every "
                   "step, at a coarser footprint where that is enough. Qwen-Image 2.1, LTX-2, MiniMax H3.")

    def patch(self, model, merge_ratio, sigma_max, sigma_min, full_first, full_last, detail_weight, log_tag=""):
        from .splat_tokens import patch_model
        return (patch_model(model, merge_ratio, sigma_max, sigma_min, full_first, full_last, detail_weight,
                            log_tag=log_tag)[0],)


NODE_CLASS_MAPPINGS["SplatTokens"] = SplatTokens
NODE_DISPLAY_NAME_MAPPINGS["SplatTokens"] = "Splat Tokens"


# :: Code as Pixels (arXiv 2612.17346) -------------------------------------------

def _cap_x0_latent(model, latent, x_model):
    return _latent_out(latent, model.process_latent_out(x_model.float()))


class CaPPauseSampler:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "noise": ("NOISE",), "guider": ("GUIDER",), "sampler": ("SAMPLER",), "sigmas": ("SIGMAS",),
            "latent_image": ("LATENT",),
            "pause_step": ("INT", {"default": 15, "min": 0, "max": 1000,
                "tooltip": "Step whose clean estimate is handed out for editing. Paper: 15, 25, 34 or 42 of 50 (scale for other step counts); steps 2-5 of 6 on MiniMax H3 image."}),
        }}

    RETURN_TYPES = ("LATENT", "LATENT")
    RETURN_NAMES = ("state", "x0")
    FUNCTION = "sample"
    CATEGORY = "ZLD/sampling/samplers"
    DESCRIPTION = ("Code as Pixels, part 1 (arXiv 2612.17346): runs the schedule up to pause_step and stops. x0 is the "
                   "one-step clean estimate at that step (VAE Decode it, edit the image any way you like). state carries "
                   "the paused sampler state for CaP Re-entry Sampler. Image models; replaces SamplerCustomAdvanced.")

    def sample(self, noise, guider, sampler, sigmas, latent_image, pause_step):
        from .code_as_pixels import pause
        lat = _latent_in(guider.model_patcher, latent_image)
        nz = noise.generate_noise(dict(latent_image, samples=lat))
        k = int(min(max(0, pause_step), len(sigmas) - 2))
        x, x0, model, ms = pause(guider, sampler, sigmas, nz, lat, noise.seed, k, _preview_cb(guider, sigmas),
                                 not comfy.utils.PROGRESS_BAR_ENABLED)
        state = _cap_x0_latent(model, latent_image, x)
        state["zld_cap"] = {"x": x.cpu(), "x0": x0.cpu(), "step": k, "sigma": float(sigmas[k]),
                            "sigmas": sigmas.detach().cpu().clone()}
        return (state, _cap_x0_latent(model, latent_image, x0))


class CaPReentrySampler:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "noise": ("NOISE", {"tooltip": "Seed for the fresh noise put into the edited region (eps_mode fresh). Use a RandomNoise node."}),
            "guider": ("GUIDER",), "sampler": ("SAMPLER",),
            "state": ("LATENT", {"tooltip": "state output of CaP Pause Sampler."}),
            "vae": ("VAE",),
            "edited_image": ("IMAGE", {"tooltip": "The decoded x0 after your edit (same size as the decode, or resized to it)."}),
            "reentry_step": ("INT", {"default": -1, "min": -1, "max": 1000,
                "tooltip": "Step to resume from. -1 = the pause step (untouched latents stay exactly as they were). Earlier steps give the model more room to blend the edit; the paper's anchors are 10, 15, 20, 26, 31, 38 of 50."}),
            "eps_mode": (["fresh", "reuse"], {"default": "fresh",
                "tooltip": "Noise inside the edited region: fresh = new noise (lets the model re-render the edit), reuse = the run's own noise estimate (sticks closer to the pasted pixels)."}),
            "threshold": ("FLOAT", {"default": 2.0, "min": 0.0, "max": 255.0, "step": 0.5,
                "tooltip": "Pixel change (0-255 scale, channel mean) that counts as edited. Paper: 2."}),
            "dilate_px": ("INT", {"default": -1, "min": -1, "max": 256,
                "tooltip": "Grow the edit mask by this many pixels. -1 = paper rule, round(16 * width / 1024)."}),
            "sde_steps": ("INT", {"default": 0, "min": 0, "max": 5,
                "tooltip": "Ancestral (SDE) steps right after re-entry, which help the edit blend in (official code: 2 for human edits). Above 0 the run uses CaP's own Euler instead of the sampler input."}),
            "eta": ("FLOAT", {"default": 0.4, "min": 0.0, "max": 0.8, "step": 0.05, "tooltip": "SDE noise share (official code: 0.4)."}),
            "sde_region": (["mask", "global"], {"default": "mask", "tooltip": "Where the SDE steps add noise."}),
        }, "optional": {
            "mask": ("MASK", {"tooltip": "Use this pixel mask instead of the pixel difference."}),
        }}

    RETURN_TYPES = ("LATENT", "MASK")
    RETURN_NAMES = ("output", "edit_mask")
    FUNCTION = "sample"
    CATEGORY = "ZLD/sampling/samplers"
    DESCRIPTION = ("Code as Pixels, part 2: encodes the edited x0, finds what changed (pixel diff, dilated, max-pooled to "
                   "the latent grid), re-noises only that region to the re-entry step and finishes the run. Outside the "
                   "mask the paused trajectory continues unchanged.")

    def sample(self, noise, guider, sampler, state, vae, edited_image, reentry_step, eps_mode, threshold, dilate_px,
               sde_steps, eta, sde_region, mask=None):
        from . import code_as_pixels as C
        st = state.get("zld_cap")
        if st is None:
            raise ValueError("[ZLD][CaP] state must come from CaP Pause Sampler")
        model = guider.model_patcher.model
        sig = st["sigmas"]
        k = int(st["step"])
        r = k if reentry_step < 0 else int(min(reentry_step, k))
        x_k, x0_k = st["x"], st["x0"]
        ms = model.model_sampling
        preview = C.decode(vae, model.process_latent_out(x0_k.float()))
        ed = C._match(edited_image, preview)
        W = preview.shape[2]
        d = round(16 * W / 1024) if dilate_px < 0 else dilate_px
        if mask is not None:
            mpx = (mask.float() > 0.5).float()
            if mpx.ndim == 2:
                mpx = mpx[None]
            mpx = C.dilate(mpx, d) if dilate_px >= 0 else mpx
        else:
            mpx = C.change_mask(ed, preview, threshold / 255.0, d)
        x0_edit = model.process_latent_in(C.encode(vae, ed).float())
        if x0_edit.shape != x0_k.shape:
            x0_edit = x0_edit.reshape(x0_k.shape) if x0_edit.numel() == x0_k.numel() else \
                F.interpolate(x0_edit.reshape(x0_k.shape[0], -1, *x0_edit.shape[-2:]), size=x0_k.shape[-2:], mode="bilinear").reshape(x0_k.shape)
        m_lat = C.latent_mask(mpx, tuple(x0_k.shape[-2:]), "max")
        L, E = C.reentry_state(x_k, x0_k, float(sig[k]), float(sig[r]), ms, x0_edit.to(x0_k.device), m_lat,
                               eps_mode, noise.seed)
        frac = float(m_lat.mean())
        print(f"[ZLD][CaP] re-entry at step {r} (paused at {k}), edit covers {100 * float(mpx.mean()):.1f}% of pixels / "
              f"{100 * frac:.1f}% of latent cells, eps {eps_mode}")
        smp = sampler if sde_steps <= 0 else C.make_sde_sampler(sde_steps, eta, m_lat if sde_region == "mask" else None,
                                                                noise.seed + 17)
        sub = sig[r:]
        raw_L = model.process_latent_out(L)
        out = guider.sample(E, raw_L, smp, sub, callback=None, disable_pbar=not comfy.utils.PROGRESS_BAR_ENABLED,
                            seed=noise.seed)
        res = {"samples": out.to(comfy.model_management.intermediate_device())}
        return (res, mpx)


class CaPEditLatent:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "vae": ("VAE",),
            "source_image": ("IMAGE", {"tooltip": "The image being edited."}),
            "draft_image": ("IMAGE", {"tooltip": "The pixel draft: the source after your edit (code, paint-over, compositing...)."}),
            "beta": ("FLOAT", {"default": 0.8, "min": 0.0, "max": 1.0, "step": 0.05,
                "tooltip": "How much of the draft the start latent takes inside the mask: (1-beta) source + beta draft. Official code default 0.8."}),
            "region": (["draft diff", "global", "mask input"], {"default": "draft diff",
                "tooltip": "draft diff: only what the draft changed is re-rendered (the rest is reset to the source every step). global: the whole image. mask input: the mask input."}),
            "threshold": ("FLOAT", {"default": 2.0, "min": 0.0, "max": 255.0, "step": 0.5,
                "tooltip": "Pixel change (0-255, channel mean) that counts as edited. Paper: 2."}),
            "dilate_px": ("INT", {"default": -1, "min": -1, "max": 256,
                "tooltip": "-1 = CaP's adaptive rule (16 px for local edits, 3 px when over half the image changed)."}),
        }, "optional": {
            "mask": ("MASK",),
        }}

    RETURN_TYPES = ("LATENT", "LATENT", "MASK")
    RETURN_NAMES = ("edit_latent", "source_latent", "edit_mask")
    FUNCTION = "build"
    CATEGORY = "ZLD/latent"
    DESCRIPTION = ("Code as Pixels editing input: VAE-encodes source and draft, builds the edit mask from their pixel "
                   "difference and the start latent m((1-beta) source + beta draft) + (1-m) source. edit_latent carries the "
                   "mask as its noise_mask, so any sampler resets the untouched area to the noised source every step.")

    def build(self, vae, source_image, draft_image, beta, region, threshold, dilate_px, mask=None):
        from . import code_as_pixels as C
        src = source_image
        dr = C._match(draft_image, src)
        if region == "mask input":
            if mask is None:
                raise ValueError("[ZLD][CaP] region 'mask input' needs the mask input")
            mpx = (mask.float() > 0.5).float()
            mpx = mpx[None] if mpx.ndim == 2 else mpx
            if mpx.shape[-2:] != src.shape[1:3]:
                mpx = (F.interpolate(mpx[:, None], size=src.shape[1:3], mode="nearest")[:, 0] > 0.5).float()
            if dilate_px > 0:
                mpx = C.dilate(mpx, dilate_px)
        elif region == "global":
            mpx = torch.ones(src.shape[0], *src.shape[1:3])
        else:
            mpx = C.adaptive_change_mask(dr, src, threshold / 255.0) if dilate_px < 0 else \
                C.change_mask(dr, src, threshold / 255.0, dilate_px)
            if float(mpx.max()) == 0:
                print("[ZLD][CaP] the draft does not differ from the source; editing the whole image")
                mpx = torch.ones_like(mpx)
        zs = C.encode(vae, src).float()
        zd = C.encode(vae, dr).float()
        out = {"samples": zs}
        if region == "global":
            z0 = (1 - beta) * zs + beta * zd
            edit = {"samples": z0}
        else:
            m_lat = C.latent_mask(mpx, tuple(zs.shape[-2:]), "auto" if region == "draft diff" else "max")
            m = C._mask_like(m_lat, zs)
            z0 = m * ((1 - beta) * zs + beta * zd) + (1 - m) * zs
            nm = m_lat[:, 0]
            edit = {"samples": z0, "noise_mask": nm[:, None] if zs.ndim == 4 else nm[:, None, None]}
        return (edit, out, mpx)


class CaPEditSampler:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "noise": ("NOISE",), "guider": ("GUIDER", {"tooltip": "Target guider (the edit prompt, target cfg). Paper: FLUX.1 2.0-10.0, Qwen-Image 2.5-6.0, H3 1.0."}),
            "sampler": ("SAMPLER",), "sigmas": ("SIGMAS", {"tooltip": "The full schedule; start_step picks where the edit begins."}),
            "edit_latent": ("LATENT", {"tooltip": "edit_latent from CaP Edit Latent (start latent + mask)."}),
            "source_latent": ("LATENT", {"tooltip": "source_latent from CaP Edit Latent."}),
            "start_step": ("INT", {"default": 8, "min": 0, "max": 1000,
                "tooltip": "Steps skipped at the start (higher = closer to the draft, lower = more freedom)."}),
            "lam": ("FLOAT", {"default": 0.3, "min": 0.0, "max": 1.0, "step": 0.05,
                "tooltip": "lambda: 0 = SDEdit from the draft (one model call per step), 1 = shared-noise FlowEdit anchored to the source trajectory (two calls). Official default 0.3; the paper fixes 0 on MiniMax H3."}),
            "source_cfg": ("FLOAT", {"default": 1.5, "min": 0.0, "max": 30.0, "step": 0.1,
                "tooltip": "cfg of the source pass (CFG-style guiders). Paper: 1.5 FLUX, 1.0 Qwen-Image."}),
        }, "optional": {
            "source_positive": ("CONDITIONING", {"tooltip": "Prompt that describes the source image, for the lambda pass. Empty = the guider's own positive."}),
        }}

    RETURN_TYPES = ("LATENT",)
    FUNCTION = "sample"
    CATEGORY = "ZLD/sampling/samplers"
    DESCRIPTION = ("Code as Pixels edit render (unified lambda): denoises the draft-initialised latent from start_step with "
                   "x0 = x0_target + lambda (z_source - x0_source(x_source)), the x0 form of CaP's v_tar - lambda(v_src - "
                   "(eps - z_src)). Outside the mask the latent is reset to the noised source each step. Finish with CaP "
                   "Composite. Replaces SamplerCustomAdvanced.")

    def sample(self, noise, guider, sampler, sigmas, edit_latent, source_latent, start_step, lam, source_cfg,
               source_positive=None):
        from .code_as_pixels import LambdaSampler
        k = int(min(max(0, start_step), len(sigmas) - 2))
        sub = sigmas[k:]
        lat = _latent_in(guider.model_patcher, edit_latent)
        nz = noise.generate_noise(dict(edit_latent, samples=lat))
        stats = {}
        smp = LambdaSampler(sampler, lam, source_latent["samples"].float(), source_positive, source_cfg, stats)
        out = guider.sample(nz, lat, smp, sub, denoise_mask=edit_latent.get("noise_mask"),
                            callback=_preview_cb(guider, sub), disable_pbar=not comfy.utils.PROGRESS_BAR_ENABLED,
                            seed=noise.seed)
        print(f"[ZLD][CaP] edit from step {k}/{len(sigmas) - 1}, lambda {lam}" +
              (f", {stats.get('src_calls', 0)} source calls" if lam > 0 else " (SDEdit)"))
        return (_latent_out(edit_latent, out),)


class CaPComposite:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "source_image": ("IMAGE",), "decoded_image": ("IMAGE",), "edit_mask": ("MASK",),
            "feather_px": ("FLOAT", {"default": -1.0, "min": -1.0, "max": 64.0, "step": 0.5,
                "tooltip": "Inner-rim smoothstep width. -1 = CaP's rule (3 px when the mask covers over half the image, else 6 px)."}),
        }}

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "run"
    CATEGORY = "ZLD/utils"
    DESCRIPTION = "Code as Pixels final composite: the decoded edit inside the mask, feathered inward, the untouched source pixels everywhere else (bit-identical)."

    def run(self, source_image, decoded_image, edit_mask, feather_px):
        from .code_as_pixels import composite
        m = edit_mask[None] if edit_mask.ndim == 2 else edit_mask
        return (composite(source_image, decoded_image, m.float(), feather_px),)


# :: Noise Bank / MIDS (arXiv 2612.14244) ----------------------------------------

def _bank_inputs():
    return {
        "bank_name": ("STRING", {"default": "default", "tooltip": "Bank folder: output/zld_noisebank/<name>/ (letters, digits, . _ -). One bank per model family (noise shapes and prompt embeddings must match)."}),
        "retrieve": ("INT", {"default": 4, "min": 1, "max": 64, "tooltip": "Stored prompts retrieved (their noises all join the mixture). Not given in the paper."}),
        "min_similarity": ("FLOAT", {"default": 0.5, "min": -1.0, "max": 1.0, "step": 0.01, "tooltip": "Prompts less similar than this (cosine of the text embedding) are ignored; with no match the draw is fresh noise."}),
        "sigma_min": ("FLOAT", {"default": 0.2, "min": 0.0, "max": 2.0, "step": 0.01, "tooltip": "Spread around the most trusted stored noise (highest relevance x reward)."}),
        "sigma_max": ("FLOAT", {"default": 0.6, "min": 0.0, "max": 2.0, "step": 0.01, "tooltip": "Spread around the least trusted one."}),
        "scale_mode": (["paper", "variance preserving"], {"default": "paper", "tooltip": "paper: z = z_k + sigma n (as in the paper; norm grows by sqrt(1+sigma^2)). variance preserving: divides by sqrt(1+sigma^2) so it stays unit noise."}),
    }


class NoiseBankNoise:
    @classmethod
    def INPUT_TYPES(cls):
        req = {"positive": ("CONDITIONING", {"tooltip": "The prompt the noise is for (its text embedding is the bank key)."}),
               "noise_seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff, "control_after_generate": True})}
        req.update(_bank_inputs())
        req["explore"] = ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05,
                                    "tooltip": "Share of batch draws that ignore the bank (fresh noise), so new winners can be found. Not in the paper."})
        return {"required": req}

    RETURN_TYPES = ("NOISE",)
    FUNCTION = "get"
    CATEGORY = "ZLD/sampling"
    DESCRIPTION = ("Noise Bank (MIDS RANP, arXiv 2612.14244): starting noise drawn from a Gaussian mixture around the "
                   "best noises stored for the most similar earlier prompts (weights = similarity x normalised reward, "
                   "spread grows as trust falls). Fresh noise when nothing matches. Fill the bank with Noise Bank Store "
                   "or the MIDS Sampler.")

    def get(self, positive, noise_seed, bank_name, retrieve, min_similarity, sigma_min, sigma_max, scale_mode, explore):
        from .mids import BankNoise
        return (BankNoise(noise_seed, bank_name, positive, retrieve, min_similarity, sigma_min, sigma_max,
                          scale_mode, explore),)


class NoiseBankStore:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "images": ("IMAGE", {"tooltip": "The finished images of this run (one per batch item)."}),
            "noise": ("NOISE", {"tooltip": "The same NOISE node the run used (its noise is regenerated, so it must be deterministic)."}),
            "latent": ("LATENT", {"tooltip": "The run's input latent (gives the noise its shape)."}),
            "positive": ("CONDITIONING",),
            "bank_name": ("STRING", {"default": "default"}),
            "judge": (["decoded detail", "clip vision reference", "rating"], {"default": "decoded detail",
                "tooltip": "How the batch is scored. rating: use the rating value (your own judgement) for every image."}),
            "rating": ("FLOAT", {"default": 1.0, "min": -100.0, "max": 100.0, "step": 0.01}),
            "store": (["best of batch", "all"], {"default": "best of batch"}),
            "top_l": ("INT", {"default": 4, "min": 1, "max": 64, "tooltip": "Noises kept per stored prompt (the L best by reward)."}),
            "match_threshold": ("FLOAT", {"default": 0.9, "min": 0.0, "max": 1.0, "step": 0.01,
                "tooltip": "tau_m: a prompt this similar to a stored one joins its entry; otherwise it starts a new entry."}),
        }, "optional": {"clip_vision": ("CLIP_VISION",), "reference_image": ("IMAGE",)}}

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("images", "report")
    FUNCTION = "store_"
    CATEGORY = "ZLD/sampling"
    OUTPUT_NODE = True
    DESCRIPTION = "Stores the starting noise of the best (or every) image of a run in a Noise Bank, keyed by the prompt embedding, with its reward (MIDS memory update)."

    def store_(self, images, noise, latent, positive, bank_name, judge, rating, store, top_l, match_threshold,
               clip_vision=None, reference_image=None):
        from .mids import NoiseBank, prompt_key, image_scores
        key, kind = prompt_key(positive)
        if key is None:
            return (images, "no prompt embedding found; nothing stored")
        nz = noise.generate_noise(latent)
        if getattr(nz, "is_nested", False):
            nz = nz.tensors[0]
        scores = [float(rating)] * images.shape[0] if judge == "rating" else image_scores(images, judge, clip_vision, reference_image)
        B = min(len(scores), nz.shape[0])
        idx = list(range(B)) if store == "all" else [max(range(B), key=lambda i: scores[i])]
        bank = NoiseBank(bank_name)
        acts = [f"#{i}: reward {scores[i]:.4f} -> {bank.update(key, kind, nz[i], scores[i], top_l, match_threshold)}" for i in idx]
        rep = f"bank '{bank.name}' ({len(bank)} prompts): " + "; ".join(acts)
        print("[ZLD][NoiseBank] " + rep)
        return (images, rep)


class MIDSSamplerNode:
    @classmethod
    def INPUT_TYPES(cls):
        from .seed_search import SCORERS
        req = {
            "candidates": ("INT", {"default": 4, "min": 1, "max": 64, "tooltip": "Starting noises tried (N). The first is the run's own noise; the others come from the bank (or fresh)."}),
            "branches": ("INT", {"default": 4, "min": 0, "max": 32, "tooltip": "DSRE branches per selection step (K; paper default 4, gains flatten after 4). 0 = no DSRE."}),
            "dsre_start": _pct(0.15, "DSRE window start (fraction of the run). Paper: 0.15."),
            "dsre_end": _pct(0.5, "DSRE window end. Paper: 0.5."),
            "every": ("INT", {"default": 1, "min": 1, "max": 50, "tooltip": "Run DSRE every n steps inside the window (each costs 2K model calls)."}),
            "lambda_e": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 10.0, "step": 0.05, "tooltip": "Weight of the spatial-edge term against the step-to-step x0 change in the detail map."}),
            "lambda_s": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "Weight of the region-mixed prediction's reward against the fully refreshed one."}),
            "region_keep": ("FLOAT", {"default": 0.3, "min": 0.01, "max": 1.0, "step": 0.01, "tooltip": "Share of latent sites with the highest detail response that get refreshed."}),
            "smooth_kernel": ("INT", {"default": 3, "min": 1, "max": 15, "step": 2, "tooltip": "Local-average kernel that softens the region mask."}),
            "refresh": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "eta: share of new noise in the refreshed residual (1 = all new)."}),
            "judge": ([s for s in SCORERS if "LiveSeed" not in s], {"default": "decoded detail", "tooltip": "Reward (the paper uses ImageReward; these are the pack's local proxies)."}),
        }
        bank = _bank_inputs()
        bank["bank_name"] = ("STRING", {"default": "", "tooltip": "Noise Bank to draw candidates from and store the winner in. Empty = no memory (DSRE + best-of-N only)."})
        req.update(bank)
        req["store_winner"] = ("BOOLEAN", {"default": True})
        req["top_l"] = ("INT", {"default": 4, "min": 1, "max": 64})
        req["match_threshold"] = ("FLOAT", {"default": 0.9, "min": 0.0, "max": 1.0, "step": 0.01})
        return {"required": req, "optional": {"vae": ("VAE",), "clip_vision": ("CLIP_VISION",),
                                              "reference_image": ("IMAGE",), "log_tag": _log_tag_input()}}

    RETURN_TYPES = ("SAMPLER",)
    FUNCTION = "get"
    CATEGORY = "ZLD/sampling/samplers"
    DESCRIPTION = ("MIDS (arXiv 2612.14244): best-of-N over starting noises proposed by a Noise Bank (RANP), each run with "
                   "Detail-Sensitive Reward branch selection (DSRE) in the early-middle steps: K refreshed branches of the "
                   "high-detail region are scored and the best replaces the state if it beats it. Euler steps. The winner's "
                   "noise is stored back in the bank.")

    def get(self, candidates, branches, dsre_start, dsre_end, every, lambda_e, lambda_s, region_keep, smooth_kernel,
            refresh, judge, bank_name, retrieve, min_similarity, sigma_min, sigma_max, scale_mode, store_winner,
            top_l, match_threshold, vae=None, clip_vision=None, reference_image=None, log_tag=""):
        from .mids import MIDSSampler
        from .seed_search import Scorer
        return (MIDSSampler(candidates, branches, dsre_start, dsre_end, every, lambda_e, lambda_s, region_keep,
                            smooth_kernel, refresh, Scorer(judge, None, vae, clip_vision, reference_image),
                            bank_name, (retrieve, min_similarity, sigma_min, sigma_max, scale_mode), store_winner,
                            top_l, match_threshold, log_tag),)


_CAP_MIDS = {
    "CaPPauseSampler": (CaPPauseSampler, "CaP Pause Sampler"),
    "CaPReentrySampler": (CaPReentrySampler, "CaP Re-entry Sampler"),
    "CaPEditLatent": (CaPEditLatent, "CaP Edit Latent"),
    "CaPEditSampler": (CaPEditSampler, "CaP Edit Sampler"),
    "CaPComposite": (CaPComposite, "CaP Composite"),
    "NoiseBankNoise": (NoiseBankNoise, "Noise Bank Noise"),
    "NoiseBankStore": (NoiseBankStore, "Noise Bank Store"),
    "MIDSSampler": (MIDSSamplerNode, "MIDS Sampler"),
}
for _k, (_c, _n) in _CAP_MIDS.items():
    NODE_CLASS_MAPPINGS[_k] = _c
    NODE_DISPLAY_NAME_MAPPINGS[_k] = _n


# :: ==========================================================================
# ::
# :: RoSIE instance editing (arXiv 2612.18495): rotation steering of residual updates
# ::
# :: ==========================================================================

class RoSIEEncode:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "clip": ("CLIP", {"tooltip": "The edit model's text encoder (FLUX.2 Klein: Qwen3; Qwen-Image 2.1, Ideogram 4.6 and Krea 2: Qwen3-VL). Used to find the rows of each instance's target words; in per-instance mode it also encodes the prompts."}),
            "masks": ("MASK", {"tooltip": "One mask per instance (a mask batch), in the order of the prompt / target-word lines. Any resolution; downsampled to the token grid."}),
            "mode": (["single instruction", "per-instance prompts"], {"default": "single instruction",
                "tooltip": "single instruction = one edit prompt for the whole image; each instance's target words are found inside it (the paper's LongCat recipe; works on every supported model). per-instance prompts = one prompt per mask line, bound to its region by an attention mask (the paper's FLUX.2 Klein recipe; Flux-family only)."}),
            "instruction": ("STRING", {"multiline": True, "default": "",
                "tooltip": "single instruction: the edit prompt, exactly as given to the model's own encode node. per-instance prompts: one prompt per line, line k for mask k, e.g. 'Replace the cat with a red fox'."}),
            "target_phrases": ("STRING", {"multiline": True, "default": "",
                "tooltip": "One line per instance: the words that name the new content (e.g. 'a red fox'). Must appear in the instruction (or in that instance's prompt). An empty line turns the instruction pull off for that instance."}),
        }, "optional": {
            "global_prompt": ("STRING", {"multiline": True, "default": "", "tooltip": "per-instance prompts only: the prompt every token sees (the paper leaves it empty)."}),
            "conditioning": ("CONDITIONING", {"tooltip": "single instruction only: the conditioning from the model's own encode node (TextEncodeQwenImage21, CLIPTextEncode + ReferenceLatent...). Passed through unchanged; the node only locates the target words in it. Without it the node encodes the instruction itself (text only)."}),
            "images": ("IMAGE", {"tooltip": "Qwen-Image 2.1: the same reference images given to TextEncodeQwenImage21, so the word rows line up with its conditioning. Not needed for Klein, Ideogram or FIBO 2."}),
        }}

    RETURN_TYPES = ("CONDITIONING", "ROSIE_PLAN", "STRING")
    RETURN_NAMES = ("conditioning", "plan", "info")
    FUNCTION = "encode"
    CATEGORY = "ZLD/conditioning"
    DESCRIPTION = ("RoSIE (arXiv 2612.18495) instance plan: masks, and the text rows of each instance's target words, found by "
                   "diffing causal encodings. Feed the plan to RoSIE Steer. In per-instance mode the output conditioning is the "
                   "global prompt and the instance prompts concatenated; attach the source image with ReferenceLatent as usual.")

    def encode(self, clip, masks, mode, instruction, target_phrases, global_prompt="", conditioning=None, images=None):
        from .rosie import build_plan
        imgs = None
        if images is not None:
            imgs = [images[i:i + 1, :, :, :3] for i in range(images.shape[0])]
        cond, plan, info = build_plan(clip, masks, mode, instruction, target_phrases, global_prompt,
                                      conditioning if mode == "single instruction" else None, imgs)
        return (cond, plan, info)


class RoSIESteer:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL", {"tooltip": "FLUX.2 Klein 4B/9B (paper), Qwen-Image 2.1, Ideogram 4.6, FIBO 2 or Krea 2 (ports)."}),
            "plan": ("ROSIE_PLAN",),
            "reference_strength": ("FLOAT", {"default": 0.25, "min": 0.0, "max": 2.0, "step": 0.01,
                "tooltip": "kappa_r: rotates edited tokens away from the source image's update at the same place (scaled by sigma). Higher = the edit departs further from the source; too high gives hazy, grey edits."}),
            "instruction_strength": ("FLOAT", {"default": 0.2, "min": 0.0, "max": 2.0, "step": 0.01,
                "tooltip": "kappa_u: rotates edited tokens towards the residual of their target words (not sigma-scaled). Higher = stronger, more literal edits; too high fogs the region. FIBO 2 has no word rows, so this is ignored there."}),
            "separation_strength": ("FLOAT", {"default": 0.9, "min": 0.0, "max": 4.0, "step": 0.05,
                "tooltip": "kappa_g: pushes tokens near a neighbouring instance away from that instance's mean update, decaying with distance (first steps only, scaled by sigma). Stops two edited instances from blending."}),
            "background_strength": ("FLOAT", {"default": 0.35, "min": 0.0, "max": 2.0, "step": 0.01,
                "tooltip": "kappa_b: pulls background tokens towards the source's update (scaled by sigma, fading in beyond the buffer). Higher = background changes less."}),
            "max_angle": ("FLOAT", {"default": 90.0, "min": 1.0, "max": 180.0, "step": 1.0, "tooltip": "theta_max in degrees: cap on the total rotation of one token's update."}),
            "separation_steps": ("INT", {"default": 2, "min": 0, "max": 100, "tooltip": "Separation runs on the first this many steps (paper: steps 0 and 1 of 4)."}),
            "tau": ("FLOAT", {"default": 2.0, "min": 0.1, "max": 32.0, "step": 0.1, "tooltip": "Separation decay length in tokens."}),
            "buffer": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 32.0, "step": 0.5, "tooltip": "mu: background tokens within this many tokens of an instance get no background pull."}),
            "tau_b": ("FLOAT", {"default": 2.0, "min": 0.1, "max": 32.0, "step": 0.1, "tooltip": "Background pull fade-in length in tokens beyond the buffer."}),
            "sigma_scaling": ("BOOLEAN", {"default": True, "tooltip": "Scale the reference, separation and background strengths by the current sigma (paper)."}),
            "regional_binding": ("BOOLEAN", {"default": True, "tooltip": "per-instance plans on FLUX.2 Klein: restrict each prompt to its region with an attention mask (paper). Off = all tokens see all prompts."}),
        }}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "ZLD/model_patches"
    DESCRIPTION = ("RoSIE (arXiv 2612.18495): training-free multi-instance editing. After every block each edited token's update "
                   "is rotated (norm kept) away from the source, towards its target words and away from neighbouring instances, "
                   "while background updates are pulled to the source. No extra model calls. Paper settings are for FLUX.2 Klein, 4 steps.")

    def patch(self, model, plan, reference_strength, instruction_strength, separation_strength, background_strength,
              max_angle, separation_steps, tau, buffer, tau_b, sigma_scaling, regional_binding):
        from .rosie import patch_model
        return (patch_model(model, plan, reference_strength, instruction_strength, separation_strength, background_strength,
                            max_angle, separation_steps, tau, buffer, tau_b, sigma_scaling, regional_binding),)


NODE_CLASS_MAPPINGS["RoSIEEncode"] = RoSIEEncode
NODE_DISPLAY_NAME_MAPPINGS["RoSIEEncode"] = "RoSIE Encode"
NODE_CLASS_MAPPINGS["RoSIESteer"] = RoSIESteer
NODE_DISPLAY_NAME_MAPPINGS["RoSIESteer"] = "RoSIE Steer"


# ----------------------------------------------------------------------------------------------------------------------
# :: SurfShot video reshooting (arXiv 2612.18434): camera path, surface reprojection, surface-anchored start noise
# ----------------------------------------------------------------------------------------------------------------------

class SurfShotCameraPath:
    @classmethod
    def INPUT_TYPES(cls):
        mv = {"min": -180.0, "max": 180.0, "step": 0.5}
        tr = {"min": -4.0, "max": 4.0, "step": 0.01}
        return {"required": {
            "yaw": ("FLOAT", {"default": 15.0, **mv, "tooltip": "Orbit left/right around the pivot, degrees at the last frame. Positive turns the camera to its right."}),
            "pitch": ("FLOAT", {"default": 0.0, **mv, "tooltip": "Orbit up/down around the pivot, degrees at the last frame."}),
            "roll": ("FLOAT", {"default": 0.0, **mv, "tooltip": "Roll about the view axis, degrees at the last frame."}),
            "dolly": ("FLOAT", {"default": 0.0, **tr, "tooltip": "Move forward (+) or back (-), in median scene depths at the last frame."}),
            "truck": ("FLOAT", {"default": 0.0, **tr, "tooltip": "Move right (+) or left (-), in median scene depths."}),
            "pedestal": ("FLOAT", {"default": 0.0, **tr, "tooltip": "Move down (+) or up (-) (camera y points down), in median scene depths."}),
            "zoom": ("FLOAT", {"default": 1.0, "min": 0.25, "max": 4.0, "step": 0.01, "tooltip": "Focal length factor at the last frame. Above 1 zooms in."}),
            "pivot": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 10.0, "step": 0.05, "tooltip": "Orbit pivot distance in front of the camera, in median scene depths. 0 = pan/tilt in place."}),
            "ramp": (["ease", "linear", "constant"], {"default": "ease", "tooltip": "How the move builds over the clip. constant = the full offset from the first frame (a fixed second camera)."}),
            "anchor": (["follow source", "first frame"], {"default": "follow source", "tooltip": "follow source: the new camera rides on the original camera's own motion. first frame: the new camera starts from the first frame's camera and ignores the source camera motion (locks off a handheld shot)."}),
        }}

    RETURN_TYPES = ("SURFSHOT_PATH",)
    RETURN_NAMES = ("path",)
    FUNCTION = "make"
    CATEGORY = "ZLD/latent"
    DESCRIPTION = "SurfShot camera move for a reshoot: an offset from the source camera that builds over the clip (orbit, dolly, truck, pedestal, zoom). Distances are in median scene depths, as in the paper."

    def make(self, **kw):
        return (dict(kw),)


class SurfShotReproject:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "images": ("IMAGE", {"tooltip": "The source video frames."}),
            "da3_geometry": ("DA3_GEOMETRY", {"tooltip": "Depth Anything 3 output for the same frames. Multi-view mode gives per-frame cameras (best for moving shots); mono mode treats the camera as fixed."}),
            "path": ("SURFSHOT_PATH",),
            "depth_tolerance": ("FLOAT", {"default": 0.02, "min": 0.0, "max": 0.5, "step": 0.005, "tooltip": "Relative depth window for the nearest visible surface (paper: 2%). Larger merges near surfaces; smaller is stricter about occlusion."}),
            "accumulate": ("INT", {"default": 8, "min": 0, "max": 64, "tooltip": "Static points of up to this many frames either side fill holes the time-aligned frame leaves (disocclusions revealed by the move). 0 = time-aligned frame only."}),
            "sky_fill": ("BOOLEAN", {"default": True, "tooltip": "Reproject sky by direction only (infinitely far) where no surface lands. Needs a sky mask from DA3 Mono/Metric."}),
            "mono_fov": ("FLOAT", {"default": 60.0, "min": 10.0, "max": 150.0, "step": 1.0, "tooltip": "Horizontal field of view used when the geometry has no intrinsics (mono mode)."}),
        }, "optional": {
            "dynamic_mask": ("MASK", {"tooltip": "Moving things (white). They come only from their own frame and get fresh noise each frame, since they do not stay on a static surface."}),
            "lifted": ("SURFSHOT_LIFT", {"tooltip": "From SurfShot Lift: surfaces a previous reshoot invented. They fill cells the source frames leave empty, so a bigger move can borrow them."}),
            "shot_frames": ("INT", {"default": 0, "min": 0, "max": 100000, "tooltip": "Multi-source: how many of `images` are the shot. The rest are extra photos of the same place, posed in the same Depth Anything 3 run (batch the shot and the photos together). 0 = every image is the shot."}),
            "reference_photos": ("INT", {"default": 1, "min": 0, "max": 64, "tooltip": "Multi-source: the first this-many extra photos are references (fill holes right after the shot); the rest are supporting photos (fill what is still empty)."}),
            "match_colors": ("BOOLEAN", {"default": True, "tooltip": "Multi-source: colour-match the supporting photos to the reference photos (or to the shot if there are none) before splatting, so mixed lighting doesn't patch the render."}),
        }}

    RETURN_TYPES = ("IMAGE", "MASK", "SURFSHOT_RESHOOT", "IMAGE")
    RETURN_NAMES = ("rendered", "coverage", "reshoot", "source_map")
    FUNCTION = "run"
    CATEGORY = "ZLD/latent"
    DESCRIPTION = ("SurfShot (arXiv 2612.18434) geometry pass: splats the source frames into the new camera path, nearest surface "
                   "wins, with static points of neighbouring frames filling disocclusions. rendered and coverage show what the "
                   "new view can borrow; black coverage is what the model must invent.")

    def run(self, images, da3_geometry, path, depth_tolerance, accumulate, sky_fill, mono_fov, dynamic_mask=None, lifted=None,
            shot_frames=0, reference_photos=1, match_colors=True):
        import comfy.utils
        from .surfshot import parse_geometry, resolve_path, Reshoot, match_photo_colors
        frames = images[..., :3].float().cpu()
        T, H, W, _ = frames.shape
        depth, K, w2c, sky = parse_geometry(da3_geometry, H, W, mono_fov)
        if depth.shape[0] != T:
            raise ValueError(f"[SurfShot] {T} frames but the geometry has {depth.shape[0]}. Run Depth Anything 3 on the same frames.")
        photos = None
        if 0 < int(shot_frames) < T:
            S = int(shot_frames)
            photos = (frames[S:], depth[S:], K[S:], w2c[S:], sky[S:] if sky is not None else None)
            frames, depth, K, w2c = frames[:S], depth[:S], K[:S], w2c[:S]
            sky = sky[:S] if sky is not None else None
            if dynamic_mask is not None and dynamic_mask.shape[0] == T:
                dynamic_mask = dynamic_mask[:S]
            T = S
        dyn = None
        if dynamic_mask is not None:
            dyn = dynamic_mask.float().cpu()
            if dyn.shape[0] == 1 and T > 1:
                dyn = dyn.repeat(T, 1, 1)
            if dyn.shape[-2:] != (H, W):
                dyn = torch.nn.functional.interpolate(dyn[:, None], size=(H, W), mode="nearest")[:, 0]
        p = resolve_path(T, path)
        rs = Reshoot(frames, depth, K, w2c, sky, dyn, p, depth_tolerance, accumulate, sky_fill)
        info = ""
        if photos is not None:
            pf, pd, pK, pw, ps = photos
            R = min(int(reference_photos), pf.shape[0])
            if match_colors and pf.shape[0] > R:
                pf = torch.cat([pf[:R], match_photo_colors(pf[R:], pf[:R] if R > 0 else frames)])
            rs.add_photos(pf[:R], pd[:R], pK[:R], pw[:R], ps[:R] if ps is not None else None, "ref")
            rs.add_photos(pf[R:], pd[R:], pK[R:], pw[R:], ps[R:] if ps is not None else None, "sup")
            info = f", {R} reference + {pf.shape[0] - R} supporting photos"
        if lifted is not None:
            from .surfshot_lift import attach
            attach(rs, lifted)
        rs.track = True
        pbar = comfy.utils.ProgressBar(T)
        img, cov = rs.render(progress=lambda i, n: pbar.update_absolute(i, n))
        smap = rs.source_map_image()
        rs.track = False
        print(f"[SurfShot] reprojected {T} frames{info}, mean coverage {float(cov.mean()):.3f}, median depth {rs.med:.3g}")
        return (img.clamp(0, 1), cov, rs, smap if smap is not None else torch.zeros_like(img))


class SurfShotInitNoise:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL", {"tooltip": "The video model that will sample (used for its latent normalisation)."}),
            "vae": ("VAE",),
            "reshoot": ("SURFSHOT_RESHOOT",),
            "rendered": ("IMAGE", {"tooltip": "The rendered frames from SurfShot Reproject (or an edited version of them)."}),
            "latent": ("LATENT", {"tooltip": "The empty latent you will sample. Must match the rendered frames' size and length."}),
            "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff, "control_after_generate": True}),
            "gamma": ("FLOAT", {"default": 0.75, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "Decorrelation mix of fresh noise into the surface-anchored noise (paper: 0.75 at inference, 0.5 for training). 0 = fully anchored (strong texture lock, can show warp artefacts); 1 = plain random noise."}),
            "beta": ("FLOAT", {"default": 0.9, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "Paper mode only (start_sigma = 1): how much rendered appearance goes into the start state, times coverage (paper 0.9)."}),
            "start_sigma": ("FLOAT", {"default": 0.85, "min": 0.05, "max": 1.0, "step": 0.01, "tooltip": "1.0 = paper's start state (x = a*r + (1-a)*eps at sigma 1), made for its adapter-trained model. Below 1 = training-free entry: covered areas start at this sigma from the render, holes start as pure noise. Cut your sigmas to start here (SplitSigmasDenoise with denoise = start_sigma)."}),
            "cell_factor": ("INT", {"default": 4, "min": 1, "max": 8, "tooltip": "Noise target grid per latent cell, per axis (paper: 4). Source samples are drawn on twice that grid. Higher is finer and slower."}),
            "latent_frame_stride": ("INT", {"default": 0, "min": 0, "max": 16, "tooltip": "Pixel frames per latent frame (Wan/H3 4, LTX 8). 0 = work it out from the frame counts."}),
        }}

    RETURN_TYPES = ("NOISE", "MASK", "STRING")
    RETURN_NAMES = ("noise", "latent_coverage", "info")
    FUNCTION = "run"
    CATEGORY = "ZLD/latent"
    DESCRIPTION = ("SurfShot (arXiv 2612.18434) start state as a NOISE for SamplerCustomAdvanced: surface-anchored noise (each "
                   "3D surface carries the same noise into every frame and view) mixed with fresh noise, plus the encoded render. "
                   "Use with the empty latent you passed in.")

    def run(self, model, vae, reshoot, rendered, latent, seed, gamma, beta, start_sigma, cell_factor, latent_frame_stride):
        from .surfshot import SurfNoise
        lat = latent["samples"]
        video = lat.tensors[0] if getattr(lat, "is_nested", False) else lat
        if video.ndim == 5:
            C, Tl, h, w = video.shape[1:]
        else:
            C, h, w = video.shape[1:]
            Tl = 1
        app = vae.encode(rendered[..., :3])
        if getattr(app, "is_nested", False):
            app = app.tensors[0]
        lf = model.get_model_object("latent_format")
        app = lf.process_in(app.float().cpu())
        if app.shape[1] != C:
            raise ValueError(f"[SurfShot] the VAE gives {app.shape[1]} channels, the latent has {C}. Use the model's own VAE.")
        sn = SurfNoise(reshoot, seed, gamma, beta, start_sigma, app, cell_factor, latent_frame_stride)
        sn.build(C, Tl, h, w)
        cov = sn.coverage
        info = (f"latent {C}x{Tl}x{h}x{w}, frames {sn._frames_for(Tl)[:6]}{'...' if Tl > 6 else ''}, "
                f"latent coverage {float(cov.mean()):.3f}, mode {'paper (sigma 1)' if start_sigma >= 0.999 else f'training-free from sigma {start_sigma:g}'}")
        print(f"[SurfShot] {info}")
        return (sn, cov, info)


NODE_CLASS_MAPPINGS["SurfShotCameraPath"] = SurfShotCameraPath
NODE_DISPLAY_NAME_MAPPINGS["SurfShotCameraPath"] = "SurfShot Camera Path"
NODE_CLASS_MAPPINGS["SurfShotReproject"] = SurfShotReproject
NODE_DISPLAY_NAME_MAPPINGS["SurfShotReproject"] = "SurfShot Reproject"
NODE_CLASS_MAPPINGS["SurfShotInitNoise"] = SurfShotInitNoise
NODE_DISPLAY_NAME_MAPPINGS["SurfShotInitNoise"] = "SurfShot Init Noise"


# :: Speed measurement (Phase 0): Speed Timer, Speed Error Probe, Speed Pareto View ------------------------------

class SpeedTimer:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL", {"tooltip": "Put this last in the model chain, right before the sampler or guider, after every speed node."}),
        }, "optional": {
            "log_tag": _log_tag_input(" Use the same tag on the Speed Error Probe and on the speed nodes you are measuring."),
            "label": ("STRING", {"default": "", "tooltip": "Optional name printed with the timing, e.g. 'stage 1'."}),
        }}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "ZLD/utils"
    DESCRIPTION = ("Times every sampling run on this model: wall time with a GPU sync at both ends, number of diffusion-model "
                   "calls and peak VRAM. A Speed Error Probe with the same log_tag in the same prompt picks the numbers up "
                   "(two-stage workflows: put a timer on both stages, the probe adds them). Changes nothing in the output.")

    def patch(self, model, log_tag="", label=""):
        from .speed_probe import attach_timer
        return (attach_timer(model, log_tag, label),)


class SpeedErrorProbe:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "samples": ("LATENT", {"tooltip": "The sampler's final latent."}),
            "reference_name": ("STRING", {"default": "", "tooltip": "Name of the full-compute reference for this prompt + seed + size, "
                                          "e.g. h3.fox.s42. Stored in output/zld_speedref/<name>.safetensors (letters, digits, . _ - only)."}),
            "mode": (["auto", "store_reference", "measure"], {"default": "auto", "tooltip":
                     "auto: store this result as the reference if none exists under the name, otherwise measure against it. "
                     "store_reference: (over)write the reference with this result (run with every speed node bypassed). "
                     "measure: only compare."}),
        }, "optional": {
            "reference": ("LATENT", {"tooltip": "Compare against this latent directly instead of a stored reference (latent numbers only)."}),
            "images": ("IMAGE", {"tooltip": "Decoded image or video frames. Adds PSNR / SSIM / mean abs diff and an error map in pixels. Up to 16 evenly spaced frames are compared."}),
            "audio": ("AUDIO", {"tooltip": "Decoded audio. Adds SNR and spectral difference (dB)."}),
            "log_tag": _log_tag_input(" One tag per setting you test: the Pareto View plots one point per tag."),
        }}

    RETURN_TYPES = ("LATENT", "IMAGE", "STRING")
    RETURN_NAMES = ("samples", "error_map", "report")
    FUNCTION = "run"
    OUTPUT_NODE = True
    CATEGORY = "ZLD/utils"
    DESCRIPTION = ("Measures how far a sped-up result is from the full-compute result of the same prompt and seed: latent relative "
                   "error (overall, low and high frequency, worst frame), image PSNR/SSIM and audio SNR, plus the speed-up from "
                   "Speed Timer and the combined compute fraction of the speed nodes logging under the same tag. One row per run "
                   "goes to output/zld_runs/<tag>.jsonl for Speed Pareto View and the comfy-compare runner.")

    def run(self, samples, reference_name, mode, reference=None, images=None, audio=None, log_tag=""):
        from .speed_probe import run_probe
        emap, report, _ = run_probe(samples, reference_name, mode, reference, images, audio, log_tag)
        return {"ui": {"text": [report]}, "result": (samples, emap, report)}


class SpeedParetoView:
    @classmethod
    def INPUT_TYPES(cls):
        from .speed_probe import AXES
        return {"required": {
            "tags": ("STRING", {"default": "", "multiline": True, "tooltip": "Log tags to plot, one per line or comma separated. "
                                "* and ? wildcards work, e.g. h3.* . Each tag is one point (its runs are averaged)."}),
            "x_axis": (list(AXES), {"default": "speedup"}),
            "y_axis": (list(AXES), {"default": "latent_rel_l2"}),
            "last_runs": ("INT", {"default": 0, "min": 0, "max": 10000, "tooltip": "Average only each tag's last n runs. 0 = all."}),
        }}

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("plot", "table")
    FUNCTION = "run"
    OUTPUT_NODE = True
    CATEGORY = "ZLD/utils"
    DESCRIPTION = ("Plots speed against error for every tagged setting the Speed Error Probe has logged, and marks the Pareto "
                   "front: settings that no other setting beats on both axes. Reads output/zld_runs/ only.")

    @classmethod
    def IS_CHANGED(cls, **kw):
        return float("nan")

    def run(self, tags, x_axis, y_axis, last_runs):
        from .speed_probe import pareto_view
        img, table = pareto_view(tags, x_axis, y_axis, last_runs)
        print(table)
        return {"ui": {"text": [table]}, "result": (img, table)}


NODE_CLASS_MAPPINGS["SpeedTimer"] = SpeedTimer
NODE_DISPLAY_NAME_MAPPINGS["SpeedTimer"] = "Speed Timer"
NODE_CLASS_MAPPINGS["SpeedErrorProbe"] = SpeedErrorProbe
NODE_DISPLAY_NAME_MAPPINGS["SpeedErrorProbe"] = "Speed Error Probe"
NODE_CLASS_MAPPINGS["SpeedParetoView"] = SpeedParetoView
NODE_DISPLAY_NAME_MAPPINGS["SpeedParetoView"] = "Speed Pareto View"


# :: ==========================================================================
# ::
# :: RACE Cache (Refresh-Anchored Cache, arXiv 2612.21869): whole-step caching for any model
# ::
# :: ==========================================================================

class RACECache:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL", {"tooltip": "Any model. AV latents (MiniMax H3, LTX-2) keep separate video and audio fits; each CFG branch keeps its own history."}),
            "refresh_rule": (["spectral", "interval", "pace anchors", "darc"], {"default": "spectral",
                "tooltip": "spectral: SeaCache's spectral filter applied to the noisy latent; the model runs when the accumulated relative change reaches the threshold. interval: the model runs every `interval` steps. pace anchors: a fixed table from PACE Anchors (connect pace_anchors). darc: Defect-Adaptive Reanchoring (arXiv 2612.29444), which measures its own forecast error at every call and runs the model when the accumulated exposure reaches darc_budget; uses DARC's own predictor (sgve / raic / threshold unused)."}),
            "threshold": ("FLOAT", {"default": 0.25, "min": 0.0, "max": 5.0, "step": 0.01,
                "tooltip": "Spectral rule: accumulated change that forces a full model call. 0 = every step runs (no speed-up). Higher = more skipped steps. The paper's values do not transfer (different metric); the console prints the per-step distances so you can set it from a real run."}),
            "interval": ("INT", {"default": 2, "min": 1, "max": 20, "tooltip": "Interval rule: a full model call every this many steps. 1 = no skipping."}),
            "max_reuse": ("INT", {"default": 3, "min": 1, "max": 20, "tooltip": "Most steps in a row that may skip the model. Lower = safer, slower."}),
            "sgve": ("BOOLEAN", {"default": True, "tooltip": "State-guided extrapolation: predict the skipped output along the secant of the last two full calls, scaled by how far the current latent has moved along it. Off = reuse the last output (plain caching)."}),
            "raic": ("BOOLEAN", {"default": True, "tooltip": "Refresh-anchored correction: at each full call, estimate the drift the skipped steps caused and add it to this step's update. Exact for Euler-type samplers, approximate for multistep ones."}),
        }, "optional": {
            "log_tag": _log_tag_input(),
            "pace_anchors": ("PACE_ANCHORS", {"tooltip": "Anchor table from PACE Anchors (for refresh_rule 'pace anchors')."}),
            "darc_budget": ("FLOAT", {"default": 0.1, "min": 0.0001, "max": 10.0, "step": 0.001, "tooltip": "DARC exposure budget epsilon: larger = fewer model calls. Repository default 0.1; the paper uses 0.003-0.012 on its world models. The console prints the call schedule (E/T) to tune it."}),
            "darc_span": ("INT", {"default": 10, "min": 2, "max": 100, "tooltip": "DARC span cap m: at most m - 1 predicted steps after a model call. Paper: 10 (5 on one setting)."}),
        }}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "ZLD/model_patches"
    DESCRIPTION = ("RACE Cache (arXiv 2612.21869): skips whole model calls. Skipped steps get their output by extrapolating "
                   "along the secant of the last two full calls in (latent, output) space (SGVE); at the next full call the "
                   "error of that extrapolation is integrated over the skipped interval and corrected (RAIC). The first and "
                   "last steps always run. Works on any model; best with single-call samplers (euler, res_multistep, "
                   "dpmpp_2m). Extra sub-step calls of multi-call samplers always run in full.")

    def patch(self, model, refresh_rule, threshold, interval, max_reuse, sgve, raic, log_tag="", pace_anchors=None,
              darc_budget=0.1, darc_span=10):
        from .race_cache import apply_race
        return (apply_race(model, gate=refresh_rule, threshold=threshold, interval=interval, max_reuse=max_reuse,
                           sgve=sgve, correct=raic, log_tag=log_tag, pace_anchors=pace_anchors,
                           darc_budget=darc_budget, darc_span=darc_span),)


NODE_CLASS_MAPPINGS["RACECache"] = RACECache
NODE_DISPLAY_NAME_MAPPINGS["RACECache"] = "RACE Cache (SGVE + RAIC)"


# :: ==========================================================================
# ::
# :: SliderField Sweep Sampler (arXiv 2612.22682): a whole slider in one run, kriging the skipped frames
# ::
# :: ==========================================================================

class SliderFieldSweepSampler:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "positive_from": ("CONDITIONING", {"tooltip": "The prompt at the start of the slider (strength_from)."}),
            "negative": ("CONDITIONING",),
            "latent_image": ("LATENT", {"tooltip": "One latent; every frame starts from the same noise."}),
            "noise": ("NOISE",),
            "sampler": ("SAMPLER", {"tooltip": "The paper uses Euler. Other samplers work; their extra sub-step calls reuse the step's frame choice."}),
            "sigmas": ("SIGMAS",),
            "axis": (["prompt blend", "cfg"], {"default": "prompt blend",
                "tooltip": "prompt blend: frame j uses (1 - s) * positive_from + s * positive_to. cfg: every frame uses positive_from and the CFG scale goes from cfg to cfg_to."}),
            "frames": ("INT", {"default": 9, "min": 2, "max": 64, "tooltip": "Number of slider frames (the output batch)."}),
            "budget": ("FLOAT", {"default": 0.3, "min": 0.0, "max": 1.0, "step": 0.01,
                "tooltip": "Share of frame evaluations to run per step. 1.0 = every frame every step (identical to separate runs). 0.25 = about 4x fewer model calls. The two end frames always run, so the floor is 2 per step."}),
            "strength_from": ("FLOAT", {"default": 0.0, "min": -2.0, "max": 3.0, "step": 0.01, "tooltip": "Blend amount of the first frame (prompt blend axis)."}),
            "strength_to": ("FLOAT", {"default": 1.0, "min": -2.0, "max": 3.0, "step": 0.01, "tooltip": "Blend amount of the last frame (prompt blend axis)."}),
            "cfg": ("FLOAT", {"default": 4.0, "min": 0.0, "max": 100.0, "step": 0.1, "round": 0.01, "tooltip": "CFG of every frame (prompt blend), or of the first frame (cfg axis)."}),
            "cfg_to": ("FLOAT", {"default": 8.0, "min": 0.0, "max": 100.0, "step": 0.1, "round": 0.01, "tooltip": "CFG of the last frame (cfg axis only)."}),
        }, "optional": {
            "positive_to": ("CONDITIONING", {"tooltip": "The prompt at the end of the slider (prompt blend axis). Same encoder as positive_from; shorter token lists are zero-padded as in Conditioning Average."}),
        }}

    RETURN_TYPES = ("LATENT", "STRING")
    RETURN_NAMES = ("frames", "report")
    FUNCTION = "run"
    CATEGORY = "ZLD/sampling/samplers"
    DESCRIPTION = ("SliderField (arXiv 2612.22682): renders a slider (N frames from one seed at evenly spaced strengths) in one "
                   "run. Each step runs the model only on the frames a Gaussian random field says reduce the uncertainty most "
                   "(the two ends always), refits the field online (REML), and fills the other frames by kriging along the "
                   "strength and step axes. Output: the N frames as one latent batch.")

    def run(self, model, positive_from, negative, latent_image, noise, sampler, sigmas, axis, frames, budget,
            strength_from, strength_to, cfg, cfg_to, positive_to=None):
        from .sliderfield import run_sweep
        if axis == "prompt blend" and positive_to is None:
            raise ValueError("SliderField: the prompt blend axis needs positive_to.")
        out, msg = run_sweep(model, positive_from, positive_to, negative, latent_image, noise, sampler, sigmas, axis,
                             frames, strength_from, strength_to, cfg, cfg_to, budget)
        return (out, msg)


NODE_CLASS_MAPPINGS["SliderFieldSweepSampler"] = SliderFieldSweepSampler
NODE_DISPLAY_NAME_MAPPINGS["SliderFieldSweepSampler"] = "SliderField Sweep Sampler"


# :: ==========================================================================
# ::
# :: RefKV Look-Ahead Edit (arXiv 2612.19179): inversion + budget-preserving reference K/V + look-ahead
# ::
# :: ==========================================================================

class RefKVLookAheadEdit:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL", {"tooltip": "A flow model. K/V guidance: FLUX.1 / Kontext / FLUX.2 Klein, Krea 2, Qwen-Image 2.1, FIBO 2, Ideogram 4.6. Other flow models (MOSS, Wan, LTX-2, H3) run inversion + look-ahead only."}),
            "source_positive": ("CONDITIONING", {"tooltip": "Prompt describing the source image (used for the inversion)."}),
            "edit_positive": ("CONDITIONING", {"tooltip": "Prompt describing the edited image."}),
            "source_latent": ("LATENT", {"tooltip": "The VAE-encoded source image."}),
            "sigmas": ("SIGMAS", {"tooltip": "One Euler grid shared by the inversion and the edit (paper: 15 steps). A lower start (denoise < 1) inverts only part of the way."}),
            "alpha": ("FLOAT", {"default": 0.25, "min": 0.0, "max": 1.0, "step": 0.01,
                "tooltip": "Reference K/V strength: share of each image query's image-attention output taken from the source image's keys/values (its text share is never touched). 0 = off; 1 = the image part comes entirely from the source."}),
            "beta": ("FLOAT", {"default": 0.10, "min": 0.0, "max": 1.0, "step": 0.01,
                "tooltip": "Look-ahead strength: pull toward the inverted source state at the end of a short virtual rollout. 0 = off. Higher keeps more background, can mute the edit."}),
            "horizon": ("INT", {"default": 2, "min": 0, "max": 10, "tooltip": "Virtual rollout length H in steps. Each step costs H extra model calls (42 edit calls for 15 steps at H = 2). 0 = off."}),
            "rms_cap": ("FLOAT", {"default": 0.10, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "The look-ahead update is scaled down to at most this fraction of the latent's RMS."}),
            "cfg_inversion": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 30.0, "step": 0.1, "tooltip": "CFG during the inversion (1 = none; the paper uses guidance-distilled FLUX.1-dev)."}),
            "cfg_edit": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 30.0, "step": 0.1, "tooltip": "CFG during the edit (needs `negative` when not 1)."}),
        }, "optional": {
            "negative": ("CONDITIONING",),
            "kv_calls": ("STRING", {"default": "all", "tooltip": "Which self-attention calls get K/V guidance, counted in order through one forward pass from 0, e.g. '0-18' or '5,7,9-12'. The paper does not name its active blocks. Fewer calls = less cache memory."}),
            "kv_until": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "Share of the edit steps (from the start) that use K/V guidance. 1 = every step."}),
            "offload_cache": ("BOOLEAN", {"default": True, "tooltip": "Keep the source K/V cache in system RAM (it grows with steps x attention calls x image tokens)."}),
        }}

    RETURN_TYPES = ("LATENT", "STRING")
    RETURN_NAMES = ("latent", "report")
    FUNCTION = "run"
    CATEGORY = "ZLD/sampling/samplers"
    DESCRIPTION = ("Training-free text editing for rectified-flow models (arXiv 2612.19179). Inverts the source latent with the "
                   "source prompt, recording its states and image keys/values; then samples with the edit prompt while (1) "
                   "each image query also reads the source image's keys/values with its text attention share kept fixed, and "
                   "(2) after every step a short virtual rollout is compared with the inverted source state and a small, "
                   "RMS-capped correction is applied. No masks.")

    def run(self, model, source_positive, edit_positive, source_latent, sigmas, alpha, beta, horizon, rms_cap,
            cfg_inversion, cfg_edit, negative=None, kv_calls="all", kv_until=1.0, offload_cache=True):
        from .refkv_edit import run_edit
        if (cfg_edit != 1.0 or cfg_inversion != 1.0) and negative is None:
            raise ValueError("RefKV Look-Ahead Edit: connect `negative` to use CFG.")
        out, msg = run_edit(model, source_positive, edit_positive, negative, source_latent, sigmas, cfg_inversion,
                            cfg_edit, alpha, beta, horizon, rms_cap, kv_calls, kv_until, offload_cache)
        return (out, msg)


NODE_CLASS_MAPPINGS["RefKVLookAheadEdit"] = RefKVLookAheadEdit
NODE_DISPLAY_NAME_MAPPINGS["RefKVLookAheadEdit"] = "RefKV Look-Ahead Edit"


# :: ==========================================================================
# ::
# :: Spectral Tracing (arXiv 2612.12113): grow the latent to the estimated spectral frontier during one run
# ::
# :: ==========================================================================

class SpectralTracingSampler:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "noise": ("NOISE",), "guider": ("GUIDER",), "sampler": ("SAMPLER", {"tooltip": "Single-call samplers (euler, res_multistep) match the paper; growth is decided on the grid steps."}),
            "sigmas": ("SIGMAS",),
            "latent_image": ("LATENT", {"tooltip": "The FULL-size latent (the output size). Plain image or video latents; AV latents are not supported."}),
            "start_scale": ("FLOAT", {"default": 0.25, "min": 0.05, "max": 1.0, "step": 0.05, "tooltip": "Side of the first latent as a share of the full side (paper: 1/4 at 2048 px, 1/4 at 1024 px)."}),
            "delta": ("FLOAT", {"default": 0.01, "min": 0.001, "max": 0.1, "step": 0.001, "tooltip": "Velocity-error tolerance that sets the noise floor (paper and SPEED: 0.01). Higher = grows later = faster, with a risk of edge halos above ~0.02."}),
            "side_step": ("INT", {"default": 2, "min": 2, "max": 64, "step": 2, "tooltip": "Smallest side change in latent pixels (2 = one 2x2 token row). With a calibration, only its calibrated sides are tested."}),
            "force_full_sigma": ("FLOAT", {"default": 0.1, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "Safety guard (not in the paper): grow to full size by this sigma if the estimate never fired. 0 = off."}),
        }, "optional": {
            "calibration": ("SPECTRAL_CALIB", {"tooltip": "From Spectral Tracing Calibrate / Load. Without it a per-sample fallback estimator is used (grows later, less speed-up)."}),
        }}

    RETURN_TYPES = ("LATENT", "STRING")
    RETURN_NAMES = ("latent", "report")
    FUNCTION = "sample"
    CATEGORY = "ZLD/sampling/samplers"
    DESCRIPTION = ("Spectral Tracing (arXiv 2612.12113): starts on a small latent and, at every step, estimates this sample's "
                   "full-size power at the latent's Nyquist frequency from the frequencies it can already read. When that "
                   "power rises above the next step's noise floor, the latent grows (SPEED's DCT noise expansion with "
                   "retiming) to the first size whose Nyquist power is still under the floor. Smooth prompts stay small "
                   "longer. Replaces SamplerCustomAdvanced.")

    def sample(self, noise, guider, sampler, sigmas, latent_image, start_scale, delta, side_step, force_full_sigma,
               calibration=None):
        from .spectral_tracing import spectral_trace, finish_full
        lat = _latent_in(guider.model_patcher, latent_image)
        nz = noise.generate_noise(dict(latent_image, samples=lat))
        out, msg, st = spectral_trace(guider, sampler, sigmas, nz, lat, noise.seed, start_scale, delta, side_step,
                                      calibration, None, not comfy.utils.PROGRESS_BAR_ENABLED, force_full_sigma)
        out = finish_full(out, lat.shape[-2], lat.shape[-1])
        return (_latent_out(latent_image, out), msg)


class SpectralTracingCalibrate:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "vae": ("VAE",),
            "latents": ("LATENT", {"tooltip": "A batch of finished full-size generations from the model you will trace, at the output size you will use (the paper used 600; 50+ gives usable maps)."}),
            "name": ("STRING", {"default": "klein-2048", "tooltip": "Saved as output/zld_spectral/<name>.json for Spectral Tracing Load Calibration."}),
            "start_scale": ("FLOAT", {"default": 0.25, "min": 0.05, "max": 1.0, "step": 0.05}),
            "side_step": ("INT", {"default": 8, "min": 2, "max": 64, "step": 2, "tooltip": "Calibrated sides from start to full in this step (each costs one VAE encode per sample). The paper used 2."}),
            "delta": ("FLOAT", {"default": 0.01, "min": 0.001, "max": 0.1, "step": 0.001}),
        }}

    RETURN_TYPES = ("SPECTRAL_CALIB", "STRING")
    RETURN_NAMES = ("calibration", "report")
    FUNCTION = "run"
    CATEGORY = "ZLD/utils"
    DESCRIPTION = ("Measures the statistics Spectral Tracing needs, once per model and output size: mean and spread of each "
                   "frequency ring's log power (VAE round trips), the VAE's round-trip error, and per tested side the map "
                   "between a downsampled re-encode and the full-size latent, plus the frequency correlation lengths.")

    def run(self, vae, latents, name, start_scale, side_step, delta):
        from .spectral_tracing import calibrate
        z = latents["samples"]
        cal, data, path = calibrate(vae, z, delta, start_scale, side_step, name)
        msg = (f"Spectral Tracing calibration: {data['samples']} samples, side {data['N']}, {len(data['sides'])} sides"
               + (f", saved to {path}" if path else ""))
        if data["samples"] < 50:
            msg += ". Few samples: the maps are noisy, consider 50+."
        print(msg)
        return (cal, msg)


class SpectralTracingLoadCalibration:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"name": ("STRING", {"default": "klein-2048"})}}

    RETURN_TYPES = ("SPECTRAL_CALIB",)
    RETURN_NAMES = ("calibration",)
    FUNCTION = "load"
    CATEGORY = "ZLD/utils"
    DESCRIPTION = "Loads a Spectral Tracing calibration saved by Spectral Tracing Calibrate (output/zld_spectral/<name>.json)."

    def load(self, name):
        from .spectral_tracing import load_calibration
        return (load_calibration(name),)


NODE_CLASS_MAPPINGS["SpectralTracingSampler"] = SpectralTracingSampler
NODE_DISPLAY_NAME_MAPPINGS["SpectralTracingSampler"] = "Spectral Tracing Sampler"
NODE_CLASS_MAPPINGS["SpectralTracingCalibrate"] = SpectralTracingCalibrate
NODE_DISPLAY_NAME_MAPPINGS["SpectralTracingCalibrate"] = "Spectral Tracing Calibrate"
NODE_CLASS_MAPPINGS["SpectralTracingLoadCalibration"] = SpectralTracingLoadCalibration
NODE_DISPLAY_NAME_MAPPINGS["SpectralTracingLoadCalibration"] = "Spectral Tracing Load Calibration"


# ::
# :: ==========================================================================
# :: JiT-World box worlds (arXiv 2612.22951): 3D box planner, conditioning, LoRA, block-by-block H3 rendering
# :: ==========================================================================

import json as _json
import numpy as np

_BOXWORLD_DEFAULT = _json.dumps({
    "schema": "zld-boxworld-v1", "fps": 24, "frames": 85,
    "boxes": [
        {"id": "bench", "label": "white stone bench", "center": [0.8, 4.0, 0.25], "size": [1.6, 0.5, 0.5], "yaw": 0, "color": "#e0d7c6"},
        {"id": "person", "label": "a man in a navy shirt and light trousers", "center": [-0.6, 4.6, 0.9], "size": [0.5, 0.35, 1.8], "yaw": 0,
         "color": "#3a5a9a", "keys": [{"f": 0, "center": [-0.6, 4.6, 0.9]}, {"f": 84, "center": [0.4, 3.4, 0.9]}]},
        {"id": "pavilion", "label": "stone pavilion with a pitched slate roof", "center": [0.0, 10.0, 2.0], "size": [5.0, 4.0, 4.0], "yaw": 0, "color": "#a19c92"},
    ],
    "camera": {"keys": [{"f": 0, "position": [0.0, 0.0, 1.6], "yaw": -8.0, "pitch": -4.0, "fov": 75.0},
                        {"f": 84, "position": [0.6, 0.8, 1.6], "yaw": 6.0, "pitch": -4.0, "fov": 75.0}]},
})


class BoxWorldPlanner:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "scene": ("ZLD_BOXWORLD", {"default": _BOXWORLD_DEFAULT, "tooltip": "The box world as JSON. Edit it in the 3D planner (Open planner button): boxes with labels, keyframes, and the camera path."}),
            "width": ("INT", {"default": 832, "min": 64, "max": 4096, "step": 32, "tooltip": "Output width. JiT-World was trained at 832x480."}),
            "height": ("INT", {"default": 480, "min": 64, "max": 4096, "step": 32}),
            "occlusion": ("BOOLEAN", {"default": True, "tooltip": "On: a box's 2D box covers only its visible part (nearest face wins), like the official exporter. Off: the whole projected box, even when hidden behind another."}),
            "surfshot_units": (["metres", "median depths"], {"default": "metres", "tooltip": "How SurfShot reads the planner's camera moves. metres: matches metric depth (GenMap, DA3 Metric). median depths: 1 planner unit = the scene's median depth."}),
        }, "optional": {
            "da3_geometry": ("DA3_GEOMETRY", {"tooltip": "Optional depth/cameras (Depth Anything 3 or GenMap). Shown in the planner as a point cloud placed at the frame-0 camera, so you can frame a SurfShot move or line boxes up with a real shot."}),
            "images": ("IMAGE", {"tooltip": "Colours for the point cloud (the frames the geometry came from)."}),
        }}

    RETURN_TYPES = ("BOX_PLAN", "IMAGE", "SURFSHOT_PATH", "STRING")
    RETURN_NAMES = ("plan", "box_video", "surfshot_path", "annotation")
    FUNCTION = "run"
    OUTPUT_NODE = True
    CATEGORY = "ZLD/conditioning"
    DESCRIPTION = ("3D box planner for JiT-World and SurfShot. Draw and push/pull boxes, label them, keyframe boxes and the "
                   "camera, then get the box-outline video the H3 renderer sees, the per-frame 2D boxes, and the camera path "
                   "as a SurfShot move.")

    def run(self, scene, width, height, occlusion, surfshot_units, da3_geometry=None, images=None):
        from .jit_world import parse_plan, project_plan, render_box_video, plan_surfshot_path, geometry_cloud, write_cloud
        plan = parse_plan(scene)
        plan.update(width=width, height=height, occlusion=occlusion)
        ann, c2w, ids = project_plan(plan, width, height, occlusion)
        video = render_box_video(ann, ids)
        path = plan_surfshot_path(plan, surfshot_units)
        ui = {}
        if da3_geometry is not None:
            pts, col = geometry_cloud(da3_geometry, images)
            ui["zld_cloud"] = [write_cloud(pts, col)]
        print(f"[BoxWorld] {len(ids)} boxes, {plan['frames']} frames, {sum(len(f['objects']) for f in ann['frames'])} visible box instances")
        return {"ui": ui, "result": (plan, video, path, _json.dumps(ann))}


class JiTWorldLoRALoader:
    @classmethod
    def INPUT_TYPES(cls):
        import folder_paths
        files = [f for f in folder_paths.get_filename_list("loras") if f.endswith((".safetensors", ".pt"))] or ["jit_world_lora.safetensors"]
        return {"required": {
            "model": ("MODEL", {"tooltip": "MiniMax H3 (the Ref2VA model)."}),
            "lora_name": (files, {"tooltip": "The JiT-World student: the released lora.pt (read with weights_only, never unpickled) or the .safetensors made by the converter."}),
            "strength": ("FLOAT", {"default": 1.0, "min": -2.0, "max": 2.0, "step": 0.01, "tooltip": "1.0 = as trained. The DMD student only works near 1."}),
        }}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "load"
    CATEGORY = "ZLD/model_patches"
    DESCRIPTION = "Loads the JiT-World rank-128 LoRA onto MiniMax H3. Its separate q/k/v adapters are mapped onto H3's packed qkv weight."

    def load(self, model, lora_name, strength):
        import folder_paths
        from .jit_world import load_student_state, lora_patches
        path = folder_paths.get_full_path_or_raise("loras", lora_name)
        sd, meta = load_student_state(path)
        patches, used, missing = lora_patches(sd, model, strength)
        if not used:
            raise ValueError(f"[JiT-World] no LoRA weights in {lora_name} matched this model. Is it MiniMax H3?")
        m = model.clone()
        m.add_patches(patches, strength)
        print(f"[JiT-World] {used} adapters loaded ({meta.get('schema', 'safetensors')}, step {meta.get('step', '?')})"
              + (f", {len(missing)} keys had no target" if missing else ""))
        return (m,)


class JiTWorldConditioning:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "clip": ("CLIP", {"tooltip": "MiniMax H3 text encoder."}),
            "vae": ("VAE", {"tooltip": "MiniMax H3 video VAE (encodes the box-outline video and the first frame)."}),
            "plan": ("BOX_PLAN",),
            "prompt": ("STRING", {"multiline": True, "default": "A realistic open grassy garden with a stone pavilion and a white stone bench. One continuous shot, no cuts.", "tooltip": "Scene prompt. Each box's own description comes from its label in the planner."}),
            "label_tokens": ("INT", {"default": 512, "min": 16, "max": 4096, "tooltip": "Cap on box-description tokens per block (official 512). Labels past the cap are cut."}),
        }, "optional": {
            "first_frame": ("IMAGE", {"tooltip": "The opening frame (the release makes it with an image model from the frame-0 boxes). Strongly recommended."}),
            "audio_vae": ("VAE", {"tooltip": "MiniMax H3 audio VAE, to encode the silent audio track the model expects. Without it a zero latent is used."}),
        }}

    RETURN_TYPES = ("JITWORLD_COND", "IMAGE")
    RETURN_NAMES = ("jit_cond", "box_video")
    FUNCTION = "encode"
    CATEGORY = "ZLD/conditioning"
    DESCRIPTION = ("JiT-World per-block conditioning for H3: the box-outline video through the VAE, the prompt with that video "
                   "shown to the text encoder, one text segment per box description, and the regional masks that bind each "
                   "description to its box.")

    def encode(self, clip, vae, plan, prompt, label_tokens, first_frame=None, audio_vae=None):
        import comfy.utils
        from .jit_world import project_plan, encode_conditions, encode_first_frame, render_box_video, BLOCK_FRAMES
        W, H = int(plan.get("width", 832)), int(plan.get("height", 480))
        ann, c2w, ids = project_plan(plan, W, H, plan.get("occlusion", True))
        boxes = {b["id"]: b for b in plan["boxes"]}
        desc = [(boxes[i].get("label") or i) for i in ids]
        nb = -(-len(ann["frames"]) // BLOCK_FRAMES)
        pbar = comfy.utils.ProgressBar(nb)
        conds = encode_conditions(clip, vae, audio_vae, ann, ids, desc, prompt, label_tokens,
                                  progress=lambda i, n: pbar.update_absolute(i, n))
        pad = nb * BLOCK_FRAMES - len(c2w)
        if pad > 0:
            c2w = np.concatenate([c2w, np.repeat(c2w[-1:], pad, 0)])
        first = encode_first_frame(vae, first_frame, W, H) if first_frame is not None else None
        out = dict(conditions=conds, c2w=c2w, track_ids=ids, first_latent=first, width=W, height=H, prompt=prompt)
        print(f"[JiT-World] {nb} blocks, {len(ids)} boxes, prompt {len(conds[0]['prompt']) - sum(conds[0]['text_lengths'][1:])} tokens")
        return (out, render_box_video(ann, ids))


class JiTWorldSampler:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL", {"tooltip": "MiniMax H3 with the JiT-World LoRA."}),
            "jit_cond": ("JITWORLD_COND",),
            "seed": ("INT", {"default": 42, "min": 0, "max": 0xffffffffffffffff, "control_after_generate": True, "tooltip": "The release always uses 42."}),
            "steps": ("INT", {"default": 4, "min": 1, "max": 16, "tooltip": "DMD steps per block. The student is distilled for 4."}),
            "shift": ("FLOAT", {"default": 3.0, "min": 0.5, "max": 20.0, "step": 0.1, "tooltip": "Schedule shift (release: 3)."}),
            "history": (["camera retrieval", "previous block", "none"], {"default": "camera retrieval", "tooltip": "camera retrieval: previous block + the two older blocks closest in camera pose (release). previous block: no retrieval. none: every block alone (fast, drifts)."}),
            "blocks": ("INT", {"default": 0, "min": 0, "max": 1000, "tooltip": "Render only the first N blocks of 17 frames (0 = all)."}),
            "delta_mix": ("FLOAT", {"default": 0.25, "min": 0.0, "max": 1.0, "step": 0.01, "advanced": True, "tooltip": "Weight of the second time embedding (official 0.25). Leave it."}),
            "attention_chunk": ("INT", {"default": 1024, "min": 64, "max": 16384, "step": 64, "advanced": True, "tooltip": "Query rows per masked-attention call. Lower uses less memory."}),
        }, "optional": {
            "world_state": ("JITWORLD_STATE", {"tooltip": "Continue a world: its blocks become history and numbering carries on. Feed a plan that continues from where the last one ended."}),
        }}

    RETURN_TYPES = ("LATENT", "JITWORLD_STATE")
    RETURN_NAMES = ("latent", "world_state")
    FUNCTION = "sample"
    CATEGORY = "ZLD/sampling/samplers"
    DESCRIPTION = ("JiT-World block renderer: 17 frames at a time with the 4-step DMD student, each block conditioned on its "
                   "boxes, the first frame, the previous block and pose-matched older blocks. Chain world_state to keep "
                   "growing the same world.")

    def sample(self, model, jit_cond, seed, steps, shift, history, blocks, delta_mix, attention_chunk, world_state=None):
        import comfy.utils
        from .jit_world import generate, shifted_timesteps
        n = len(jit_cond["conditions"]) if not blocks else min(blocks, len(jit_cond["conditions"]))
        pbar = comfy.utils.ProgressBar(n * len(shifted_timesteps(steps, shift)))
        video, state = generate(model, jit_cond, seed, steps, shift, history, blocks, delta_mix, attention_chunk,
                                world_state, progress=lambda i, t: pbar.update_absolute(i, t))
        return ({"samples": video}, state)


class JiTWorldExportRecording:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "plan": ("BOX_PLAN",),
            "prompt": ("STRING", {"multiline": True, "default": ""}),
            "name": ("STRING", {"default": "my-world", "tooltip": "Folder name under output/jit_world_recordings/."}),
        }, "optional": {
            "first_frame": ("IMAGE",),
        }}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("folder",)
    FUNCTION = "export"
    OUTPUT_NODE = True
    CATEGORY = "ZLD/utils"
    DESCRIPTION = "Writes the plan as a recording folder for the official JiT-World renderer (request.json, annotation.json, reference.png)."

    def export(self, plan, prompt, name, first_frame=None):
        import os
        import re
        import folder_paths
        from .jit_world import project_plan, export_recording
        safe = re.sub(r"[^A-Za-z0-9_.-]+", "-", name).strip(".-") or "world"
        folder = os.path.join(folder_paths.get_output_directory(), "jit_world_recordings", safe)
        W, H = int(plan.get("width", 832)), int(plan.get("height", 480))
        ann, _, _ = project_plan(plan, W, H, plan.get("occlusion", True))
        export_recording(folder, plan, ann, prompt, first_frame, W, H)
        if (W, H) != (832, 480):
            print("[JiT-World] note: the official renderer only accepts 832x480")
        return {"ui": {"text": [folder]}, "result": (folder,)}


for _k, _c, _n in (("BoxWorldPlanner", BoxWorldPlanner, "Box World Planner"),
                   ("JiTWorldLoRALoader", JiTWorldLoRALoader, "JiT-World LoRA Loader"),
                   ("JiTWorldConditioning", JiTWorldConditioning, "JiT-World Conditioning (H3)"),
                   ("JiTWorldSampler", JiTWorldSampler, "JiT-World Block Sampler (H3)"),
                   ("JiTWorldExportRecording", JiTWorldExportRecording, "JiT-World Export Recording")):
    NODE_CLASS_MAPPINGS[_k] = _c
    NODE_DISPLAY_NAME_MAPPINGS[_k] = _n


# :: GenMap geometry (arXiv 2612.22925) and SurfShot Lift (EA-Lift idea from ArchaeoRestore, arXiv 2612.18421) ::::::

_GENMAP_CACHE = {}


def _genmap_files():
    import folder_paths
    files = []
    for kind in ("genmap", "loras"):
        try:
            files += [f for f in folder_paths.get_filename_list(kind) if "genmap" in f.lower() or kind == "genmap"]
        except Exception:
            pass
    return sorted(set(files)) or ["genmap_14b.safetensors"]


def _genmap_path(name):
    import folder_paths
    for kind in ("genmap", "loras"):
        try:
            p = folder_paths.get_full_path(kind, name)
            if p:
                return p
        except Exception:
            pass
    raise FileNotFoundError(f"[GenMap] {name} not found in models/genmap or models/loras.")


class GenMapGeometry:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL", {"tooltip": "Wan 2.1 T2V 14B (the backbone GenMap was trained on). Any precision ComfyUI loads."}),
            "vae": ("VAE", {"tooltip": "Wan 2.1 VAE."}),
            "genmap_checkpoint": (_genmap_files(), {"tooltip": "genmap_14b.safetensors from huggingface.co/szqwu/GenMap, in models/genmap (or models/loras)."}),
            "images": ("IMAGE", {"tooltip": "2-4 photos of one scene, or video frames. Frame 0 is the reference: every camera and point comes out in its camera frame."}),
            "process_long_side": ("INT", {"default": 512, "min": 128, "max": 1024, "step": 16, "tooltip": "Long side of the size GenMap sees (trained at 512x288). The aspect is kept, sides rounded to 16. Outputs are scaled back to the input size."}),
            "views_per_chunk": ("INT", {"default": 4, "min": 1, "max": 8, "tooltip": "Views per DiT pass, frame 0 included (trained range 2-4). Longer inputs run in chunks that all contain frame 0; chunk scales are aligned on frame 0's depth."}),
            "frame_stride": ("INT", {"default": 1, "min": 1, "max": 64, "tooltip": "Use every n-th frame (video input). The output geometry covers only the used frames, so feed SurfShot the same stride (Image From Batch / select every n-th)."}),
        }}

    RETURN_TYPES = ("DA3_GEOMETRY", "IMAGE", "IMAGE")
    RETURN_NAMES = ("geometry", "depth_preview", "images_used")
    FUNCTION = "run"
    CATEGORY = "ZLD/latent"
    DESCRIPTION = ("GenMap (arXiv 2612.22925): Wan 2.1 14B as a feed-forward 3D reconstructor. One DiT pass at t=0 gives metric "
                   "depth, camera poses and intrinsics for all views. Output plugs into SurfShot Reproject and the Box World "
                   "Planner in place of Depth Anything 3. Needs the official genmap package installed (its dense head is "
                   "FAIR non-commercial, so it is not bundled).")

    def run(self, model, vae, genmap_checkpoint, images, process_long_side, views_per_chunk, frame_stride):
        import comfy.utils
        from .genmap_port import load_genmap_checkpoint, GenMapHeads, lora_patches, genmap_geometry, depth_preview
        path = _genmap_path(genmap_checkpoint)
        if path not in _GENMAP_CACHE:
            heads_sd, lora_sd = load_genmap_checkpoint(path)
            _GENMAP_CACHE.clear()
            _GENMAP_CACHE[path] = (GenMapHeads(heads_sd), lora_sd)
        heads, lora_sd = _GENMAP_CACHE[path]
        m = model.clone()
        if lora_sd:
            patches, used, missing = lora_patches(lora_sd, m)
            if not used:
                raise ValueError("[GenMap] the LoRA matched no weights. Is the model Wan 2.1 T2V 14B?")
            m.add_patches(patches, 1.0)
            if missing:
                print(f"[GenMap] {len(missing)} LoRA keys had no target")
        dm = m.model.diffusion_model
        if getattr(dm, "dim", None) != heads.dim:
            raise ValueError(f"[GenMap] checkpoint is for a {heads.dim}-wide DiT, the model is {getattr(dm, 'dim', '?')} wide (use Wan 2.1 T2V 14B).")
        imgs = images[::frame_stride]
        if imgs.shape[0] > 4 and views_per_chunk <= 4:
            print(f"[GenMap] {imgs.shape[0]} frames -> chunks of {views_per_chunk} sharing frame 0")
        pbar = comfy.utils.ProgressBar(1)
        geom, (ph, pw), nchunks = genmap_geometry(m, vae, heads, imgs, process_long_side, views_per_chunk,
                                                  progress=lambda i, n: pbar.update_absolute(i, n))
        z = geom["depth"]
        print(f"[GenMap] {imgs.shape[0]} views at {pw}x{ph}, {nchunks} pass(es), median depth {float(z[z > 0].median()):.3g} m")
        return (geom, depth_preview(geom), imgs)


class SurfShotLift:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "reshoot": ("SURFSHOT_RESHOOT", {"tooltip": "From SurfShot Reproject: the source geometry and the target cameras."}),
            "generated": ("IMAGE", {"tooltip": "The frames the video model made along the new path (decoded)."}),
            "coverage": ("MASK", {"tooltip": "SurfShot Reproject's coverage: white was borrowed, black was invented."}),
            "generated_geometry": ("DA3_GEOMETRY", {"tooltip": "Depth for the generated frames (Depth Anything 3 or GenMap Geometry). Only depth is used; cameras come from the reshoot path."}),
            "fit": (["scale", "scale and shift"], {"tooltip": "How generated depth is anchored to the known surface on borrowed pixels. scale suits metric/multi-view depth; scale and shift suits relative mono depth."}),
            "correction_blur": ("FLOAT", {"default": 0.08, "min": 0.0, "max": 0.5, "step": 0.01, "tooltip": "Reach of the non-rigid correction, as a fraction of the frame. The leftover misfit on borrowed pixels is spread into the holes so new surfaces meet old ones. 0 = rigid fit only."}),
            "edge_erode": ("INT", {"default": 2, "min": 0, "max": 16, "tooltip": "Pixels trimmed from the hole edges before lifting (seams are where generated depth is least reliable)."}),
            "lift_every": ("INT", {"default": 4, "min": 1, "max": 32, "tooltip": "Lift every n-th frame (neighbours repeat each other). Lower = denser, slower reshoots."}),
            "depth_tolerance": ("FLOAT", {"default": 0.03, "min": 0.0, "max": 0.5, "step": 0.005, "tooltip": "Relative depth within which a new point counts as already explained by existing geometry and is skipped."}),
            "save_ply": ("BOOLEAN", {"default": False, "tooltip": "Also write source + lifted points as a coloured PLY in output/zld_lift/."}),
            "filename_prefix": ("STRING", {"default": "surfshot_lift"}),
        }, "optional": {
            "previous_lift": ("SURFSHOT_LIFT", {"tooltip": "An earlier lift to extend (progressive orbit: each pass adds to it)."}),
        }}

    RETURN_TYPES = ("SURFSHOT_LIFT", "IMAGE", "STRING")
    RETURN_NAMES = ("lifted", "added_preview", "report")
    FUNCTION = "run"
    OUTPUT_NODE = True
    CATEGORY = "ZLD/latent"
    DESCRIPTION = ("Puts what the video model invented back into 3D (training-free; idea from ArchaeoRestore's EA-Lift). Generated "
                   "depth is anchored to the known geometry where the reshoot borrowed pixels, and only the invented parts are "
                   "kept. Feed the result to SurfShot Reproject's lifted input for a bigger second move.")

    def run(self, reshoot, generated, coverage, generated_geometry, fit, correction_blur, edge_erode, lift_every,
            depth_tolerance, save_ply, filename_prefix, previous_lift=None):
        import os
        import comfy.utils
        import folder_paths
        from .surfshot import parse_geometry
        from .surfshot_lift import lift, write_ply
        Hg, Wg = generated.shape[1], generated.shape[2]
        gd, _, _, gsky = parse_geometry(generated_geometry, Hg, Wg)
        if gd.shape[0] != generated.shape[0]:
            raise ValueError(f"[SurfShot Lift] {generated.shape[0]} generated frames but {gd.shape[0]} depth maps.")
        conf = generated_geometry.get("conf")
        cov = coverage if coverage.ndim == 3 else coverage[None]
        pbar = comfy.utils.ProgressBar(1)
        out, stats, preview = lift(reshoot, generated[..., :3].float().cpu(), cov.float().cpu(), gd, gsky, conf, fit,
                                   correction_blur, edge_erode, lift_every, depth_tolerance, previous_lift,
                                   progress=lambda i, n: pbar.update_absolute(i, n))
        added = sum(s["added"] for s in stats)
        lines = [f"lifted {len(stats)} frames, {added} new points (total lifted frames {out['frames'].shape[0]})"]
        lines += [f"frame {s['frame']}: scale {s['scale']}, shift {s['shift']}, fit on {s['fit_pixels']} px, added {s['added']}" for s in stats]
        if save_ply:
            d = os.path.join(folder_paths.get_output_directory(), "zld_lift")
            os.makedirs(d, exist_ok=True)
            safe = "".join(c for c in filename_prefix if c.isalnum() or c in "-_") or "surfshot_lift"
            n = 1
            while os.path.exists(os.path.join(d, f"{safe}_{n:05d}.ply")):
                n += 1
            p = os.path.join(d, f"{safe}_{n:05d}.ply")
            cnt = write_ply(p, reshoot, out)
            lines.append(f"wrote {cnt} points to {p}")
        report = "\n".join(lines)
        print("[SurfShot Lift] " + lines[0])
        return {"ui": {"text": [report]}, "result": (out, preview, report)}


for _k, _c, _n in (("GenMapGeometry", GenMapGeometry, "GenMap Geometry (SurfShot)"),
                   ("SurfShotLift", SurfShotLift, "SurfShot Lift")):
    NODE_CLASS_MAPPINGS[_k] = _c
    NODE_DISPLAY_NAME_MAPPINGS[_k] = _n


# :: RH-H3 Infinite (arXiv 2612.24571): student checkpoint converter, tier sigmas, window anchor, reference budget

def _rh_split_video(samples):
    """LATENT samples -> (video tensor [B,C,T,H,W], rebuild fn). AV NestedTensor keeps its audio part untouched."""
    if getattr(samples, "is_nested", False):
        import comfy.nested_tensor
        parts = list(samples.unbind())
        return parts[0], lambda v: comfy.nested_tensor.NestedTensor([v] + parts[1:])
    return samples, lambda v: v


class RHH3ConvertCheckpoint:
    @classmethod
    def INPUT_TYPES(cls):
        import folder_paths
        files = [f for f in folder_paths.get_filename_list("diffusion_models") if f.endswith(".safetensors")] or ["rh_h3_infinite_exp4c_g080_nvfp4.safetensors"]
        return {"required": {
            "source": (files, {"tooltip": "The RH-H3 Infinite release file (rh_h3_infinite_exp4c_g080_nvfp4.safetensors, NVFP4-RHT16), placed in models/diffusion_models."}),
            "weights": (["fp8", "bf16"], {"default": "fp8", "tooltip": "fp8: about 33 GB, loads like any ComfyUI fp8 model. bf16: about 66 GB, no extra rounding."}),
            "output_name": ("STRING", {"default": "rh_h3_infinite_student", "tooltip": "File name (no extension) written to models/diffusion_models."}),
            "overwrite": ("BOOLEAN", {"default": False, "tooltip": "Replace an existing output file of the same name."}),
        }}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("report",)
    OUTPUT_NODE = True
    FUNCTION = "run"
    CATEGORY = "ZLD/utils"
    DESCRIPTION = ("Converts the RH-H3 Infinite four-step student (one NVFP4-RHT16 file) into a MiniMax H3 checkpoint that "
                   "ComfyUI's own loader reads. Run it once, then load the result with Load Diffusion Model.")

    def run(self, source, weights, output_name, overwrite):
        import os
        import comfy.utils
        import folder_paths
        from .rh_h3 import convert_checkpoint, is_rh_checkpoint
        src = folder_paths.get_full_path_or_raise("diffusion_models", source)
        if not is_rh_checkpoint(src):
            raise ValueError(f"[RH-H3] {source} is not an RH-H3 Infinite NVFP4-RHT16 file.")
        safe = "".join(c for c in output_name if c.isalnum() or c in "-_.").strip(".") or "rh_h3_infinite_student"
        out_dir = os.path.dirname(src)
        dst = os.path.join(out_dir, f"{safe}_{weights}.safetensors")
        if os.path.exists(dst) and not overwrite:
            msg = f"{os.path.basename(dst)} already exists (turn on overwrite to rebuild). Load it with Load Diffusion Model."
            return {"ui": {"text": [msg]}, "result": (msg,)}
        pbar = comfy.utils.ProgressBar(1)
        info = convert_checkpoint(src, dst, fmt=weights, progress=lambda i, n: pbar.update_absolute(i, n))
        msg = (f"wrote {os.path.basename(dst)}: {info['tensors']} tensors, {info['fused_weights']} block weights decoded "
               f"({'rotation undone' if info['rotated'] else 'no rotation'}), {weights}. Load it with Load Diffusion Model, "
               f"sample with RH-H3 Sigmas and the lcm sampler at CFG 1.")
        print("[RH-H3] " + msg)
        return {"ui": {"text": [msg]}, "result": (msg,)}


class RHH3Sigmas:
    @classmethod
    def INPUT_TYPES(cls):
        from .rh_h3 import TIERS
        return {"required": {
            "tier": (list(TIERS.keys()), {"default": "4 steps (one pass)", "tooltip": "Step plan from the release. Two-pass tiers render pass 1 at about 2/3 size, upscale the latent, then finish."}),
            "shift": ("FLOAT", {"default": 12.0, "min": 1.0, "max": 30.0, "step": 0.1, "tooltip": "Video flow shift (12 = the student's). The audio stream's shift is mapped by ComfyUI's H3 itself."}),
            "width": ("INT", {"default": 1344, "min": 64, "max": 8192, "step": 32, "tooltip": "Final width, used for the pass-1 size outputs."}),
            "height": ("INT", {"default": 768, "min": 64, "max": 8192, "step": 32, "tooltip": "Final height, used for the pass-1 size outputs."}),
        }}

    RETURN_TYPES = ("SIGMAS", "SIGMAS", "SIGMAS", "INT", "INT")
    RETURN_NAMES = ("sigmas", "pass1_sigmas", "pass2_sigmas", "pass1_width", "pass1_height")
    FUNCTION = "get"
    CATEGORY = "ZLD/sampling"
    DESCRIPTION = ("The RH-H3 Infinite student's own sampling schedules. One pass: use 'sigmas'. Two pass: sample pass 1 "
                   "at pass1_width x pass1_height with pass1_sigmas, upscale the latent (MiniMax H3 Latent Upscale), then "
                   "sample with pass2_sigmas from fresh noise (add_noise on). Use the lcm sampler and CFG 1.")

    def get(self, tier, shift, width, height):
        from .rh_h3 import tier_sigmas, pass1_resolution
        full, p1, p2 = tier_sigmas(tier, shift)
        t = lambda s: torch.tensor(s, dtype=torch.float32)
        pw, ph = pass1_resolution(width, height)
        if not p2:
            p2 = [0.0]
            pw, ph = width, height
        return (t(full), t(p1), t(p2), pw, ph)


class H3WindowAnchor:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "samples": ("LATENT", {"tooltip": "The H3 window to correct (video or audio+video latent; audio is left as it is)."}),
            "reference": ("LATENT", {"tooltip": "The anchor window, usually the first window of the long video."}),
            "mode": (["new window (G)", "history ramp (C)", "full"], {"default": "new window (G)", "tooltip": "G: correct a freshly generated window (paper strength 0.60). C: correct the frames handed to the next window as history, strongest on the oldest frames (paper strength 1.0, ramp 1, 1, .88, .72, .55, .35, .20). full: the same correction on every frame."}),
            "strength": ("FLOAT", {"default": 0.6, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "How far each statistic is pulled to the reference. 0 = off."}),
            "reference_frames": (["all", "first 7", "last 7"], {"default": "all", "tooltip": "Which latent frames of the reference give the target statistics. The paper found the last seven frames a better anchor for a long tail."}),
        }}

    RETURN_TYPES = ("LATENT", "STRING")
    RETURN_NAMES = ("samples", "report")
    FUNCTION = "run"
    CATEGORY = "ZLD/latent"
    DESCRIPTION = ("RH-H3 Infinite's window drift correction: pulls channel means, minor principal-component energy, "
                   "high-frequency power and channel spread of an H3 window back to an anchor window, so long "
                   "window-by-window videos don't drift in colour and texture.")

    def run(self, samples, reference, mode, strength, reference_frames):
        from .rh_h3 import reference_stats, stabilize, ramped
        v, rebuild = _rh_split_video(samples["samples"])
        r, _ = _rh_split_video(reference["samples"])
        if v.ndim != 5 or r.ndim != 5:
            raise ValueError("[H3 Window Anchor] expects H3 video latents [B, C, T, H, W].")
        if r.shape[1] != v.shape[1]:
            raise ValueError(f"[H3 Window Anchor] channel mismatch {r.shape[1]} vs {v.shape[1]}.")
        r = r[:1].float()
        if reference_frames == "first 7":
            r = r[:, :, :7]
        elif reference_frames == "last 7":
            r = r[:, :, -7:]
        stats = reference_stats(r)
        outs = []
        for b in range(v.shape[0]):
            z = v[b:b + 1]
            if mode == "history ramp (C)":
                o = ramped(z, stats, strength)
            else:
                o = stabilize(z, stats, strength=strength)
            outs.append(o.to(v.dtype))
        out = torch.cat(outs, 0)
        d_mean = float((out.float().mean((2, 3, 4)) - stats["ch_mean"].view(1, -1)).abs().mean())
        b_mean = float((v.float().mean((2, 3, 4)) - stats["ch_mean"].view(1, -1)).abs().mean())
        rep = f"channel-mean gap to reference {b_mean:.4f} -> {d_mean:.4f}, change {float((out.float() - v.float()).norm() / (v.float().norm() + 1e-8)):.3f} (rel)"
        print("[H3 Window Anchor] " + rep)
        s = samples.copy()
        s["samples"] = rebuild(out)
        return (s, rep)


class H3ReferenceBudget:
    @classmethod
    def INPUT_TYPES(cls):
        opt = {f"ref_image_{i}": ("IMAGE",) for i in range(1, 10)}
        opt.update({f"ref_video_{i}": ("IMAGE", {"tooltip": "Reference video frames at 24 fps."}) for i in range(1, 4)})
        opt.update({f"ref_video_audio_{i}": ("AUDIO",) for i in range(1, 4)})
        opt.update({f"ref_audio_{i}": ("AUDIO",) for i in range(1, 4)})
        opt["vae"] = ("VAE",)
        opt["audio_vae"] = ("VAE",)
        return {"required": {
            "clip": ("CLIP",),
            "prompt": ("STRING", {"multiline": True, "dynamic_prompts": True}),
            "width": ("INT", {"default": 1344, "min": 32, "max": 8192, "step": 32}),
            "height": ("INT", {"default": 768, "min": 32, "max": 8192, "step": 32}),
            "length": ("INT", {"default": 124, "min": 5, "max": 3600, "step": 17, "tooltip": "Frame count at 24 fps."}),
            "budget": ("BOOLEAN", {"default": True, "tooltip": "On: shrink references as their number grows (RH-H3 Infinite's 9+3 plan). Off: the stock node's behaviour."}),
            "hero_image": ("INT", {"default": 1, "min": 1, "max": 9, "tooltip": "Which ref_image keeps the larger size (usually the main character)."}),
        }, "optional": opt}

    RETURN_TYPES = ("CONDITIONING", "LATENT", "STRING")
    RETURN_NAMES = ("positive", "latent", "report")
    FUNCTION = "run"
    CATEGORY = "ZLD/conditioning"
    DESCRIPTION = ("MiniMax H3 Reference to Video with RH-H3 Infinite's reference budget: with many references each "
                   "image and video is shrunk first and videos are capped at 56 frames, which roughly halves DiT time "
                   "at 9 images + 3 videos. Same outputs as the stock node.")

    def run(self, clip, prompt, width, height, length, budget, hero_image, vae=None, audio_vae=None, **refs):
        from comfy_extras.nodes_minimax_h3 import MiniMaxH3ReferenceToVideo
        from .rh_h3 import plan_ref_sizes, resize_32_aspect_size, resize_images
        imgs = {k: v for k, v in sorted(refs.items()) if k.startswith("ref_image_") and v is not None}
        vids = {k: v for k, v in sorted(refs.items()) if k.startswith("ref_video_") and not k.startswith("ref_video_audio_") and v is not None}
        lines = []
        if budget and (imgs or vids):
            hero_key = f"ref_image_{hero_image}"
            order = list(imgs.keys())
            hero_idx = order.index(hero_key) if hero_key in order else 0
            img_sizes, vid_size = plan_ref_sizes(len(imgs), len(vids), width, height, hero_idx)
            for (k, im), (short, long_) in zip(list(imgs.items()), img_sizes):
                w, h = resize_32_aspect_size(im.shape[2], im.shape[1], short, long_)
                if w * h < im.shape[2] * im.shape[1]:
                    imgs[k] = resize_images(im[:1], w, h)
                lines.append(f"{k}: {im.shape[2]}x{im.shape[1]} -> {imgs[k].shape[2]}x{imgs[k].shape[1]}")
            for k, fr in list(vids.items()):
                w, h = resize_32_aspect_size(fr.shape[2], fr.shape[1], *vid_size)
                n = fr.shape[0]
                if n > 56:
                    n = 56
                if n >= 22:
                    n = max(1, (n - 5) // 17) * 17 + 5
                fr = fr[:n]
                if w * h < fr.shape[2] * fr.shape[1]:
                    fr = resize_images(fr, w, h)
                vids[k] = fr
                lines.append(f"{k}: -> {fr.shape[2]}x{fr.shape[1]}, {fr.shape[0]} frames")
        ref_images = imgs or None
        ref_videos = vids or None
        rva = {k: v for k, v in refs.items() if k.startswith("ref_video_audio_") and v is not None} or None
        ra = {k: v for k, v in refs.items() if k.startswith("ref_audio_") and v is not None} or None
        out = MiniMaxH3ReferenceToVideo.execute(clip, prompt, width, height, length, ref_image_size="match", vae=vae,
                                                audio_vae=audio_vae, ref_images=ref_images, ref_videos=ref_videos,
                                                ref_video_audios=rva, ref_audios=ra)
        res = out.result if hasattr(out, "result") else out
        rep = "\n".join(lines) if lines else "no resizing (budget off or no references)"
        return (res[0], res[1], rep)


for _k, _c, _n in (("RHH3ConvertCheckpoint", RHH3ConvertCheckpoint, "RH-H3 Infinite Convert Checkpoint"),
                   ("RHH3Sigmas", RHH3Sigmas, "RH-H3 Sigmas"),
                   ("H3WindowAnchor", H3WindowAnchor, "H3 Window Anchor"),
                   ("H3ReferenceBudget", H3ReferenceBudget, "H3 Reference to Video (Budget)")):
    NODE_CLASS_MAPPINGS[_k] = _c
    NODE_DISPLAY_NAME_MAPPINGS[_k] = _n


# :: CSVR (arXiv 2612.25010): shaded coarse-RGB guides from the box world + state-prioritized guide attention for LTX

class BoxWorldGuideRender:
    @classmethod
    def INPUT_TYPES(cls):
        from .csvr import STYLES
        return {"required": {
            "plan": ("BOX_PLAN", {"tooltip": "From Box World Planner. The same boxes, keyframes and camera path drive this guide."}),
            "style": (list(STYLES), {"default": "shaded coarse RGB", "tooltip": "CSVR's ablation: shaded coarse RGB follows motion best (EPE 0.89 px), then white mesh (1.30), then a structural proxy (1.53). Outline is the JiT-World box video; depth is inverse depth. DUVF is the Design2Real proxy (log depth + semantic chroma, front faces coded) its H3 adapter reads; set a box's \"front\" field (-y, +y, +x, -x, none) in the scene JSON, labels like wall/floor/door count as structure."}),
            "ground": (["checker", "plain", "none"], {"default": "checker", "tooltip": "Ground plane at height 0. A faint checker gives the renderer camera-motion cues."}),
            "light_azimuth": ("FLOAT", {"default": -150.0, "min": -180.0, "max": 180.0, "step": 1.0, "tooltip": "Direction the sun shines from, in degrees (0 = from +y, the default camera's far side; -150 = behind-left of it). Not given in the paper."}),
            "light_elevation": ("FLOAT", {"default": 50.0, "min": 0.0, "max": 90.0, "step": 1.0}),
            "ambient": ("FLOAT", {"default": 0.35, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "Light on faces turned away from the sun. Lower = stronger shape cues."}),
            "ground_color": ("STRING", {"default": "#8c8a84"}),
            "sky_color": ("STRING", {"default": "#b9c7d6"}),
        }, "optional": {
            "planner_sun": ("BOOLEAN", {"default": True, "tooltip": "Light the scene with the sun set in Box World Planner, with shadows that follow its keyframes. It then replaces light_azimuth, light_elevation and ambient. Nothing changes if the plan has no sun. Works in the shaded coarse RGB and white mesh styles."}),
            "shadow_samples": ("INT", {"default": 8, "min": 1, "max": 64, "tooltip": "Rays per pixel toward the sun. More = smoother shadow edges and slower. 1 = hard edges."}),
            "video_number": ("INT", {"default": 1, "min": 1, "max": 9, "tooltip": "Which reference video this guide is in your workflow. Used in light_prompt as <Video N>."}),
            "picture_number": ("INT", {"default": 0, "min": 0, "max": 9, "tooltip": "Which reference picture shows the room or place. Adds a light_prompt line that takes its layout and materials but not its lighting. 0 = leave the line out."}),
        }}

    RETURN_TYPES = ("IMAGE", "IMAGE", "MASK", "STRING")
    RETURN_NAMES = ("guide_video", "depth", "boxes_mask", "light_prompt")
    FUNCTION = "run"
    CATEGORY = "ZLD/conditioning"
    DESCRIPTION = ("Renders the box world as a CSVR-style guide video: each box in its planner colour with Lambert shading "
                   "on a ground plane, seen from the planned camera. Feed it to an LTX guide (LTXV Add Guide / IC-LoRA "
                   "workflows) or any video-to-video model; use CSVR Guide Priority to weight it per step. With a "
                   "sun in the planner it also renders moving sunlight and shadows, and writes the prompt lines that ask "
                   "MiniMax H3 reference-to-video to follow that light.")

    def run(self, plan, style, ground, light_azimuth, light_elevation, ambient, ground_color, sky_color,
            planner_sun=True, shadow_samples=8, video_number=1, picture_number=0):
        import comfy.utils
        from .csvr import render_guides
        from .planner_light import has_sun, prompt
        W, H = int(plan.get("width", 832)), int(plan.get("height", 480))
        pbar = comfy.utils.ProgressBar(int(plan.get("frames", 85)))
        frames, depth, mask = render_guides(plan, W, H, style, ground, light_azimuth, light_elevation, ambient,
                                            ground_color, sky_color, progress=lambda i, n: pbar.update_absolute(i, n),
                                            use_sun=planner_sun, shadow_samples=shadow_samples)
        fin = torch.isfinite(depth)
        inv = torch.where(fin, 1.0 / depth.clamp(min=1e-3), torch.zeros_like(depth))
        inv = inv / inv.amax(dim=(1, 2), keepdim=True).clamp(min=1e-6)
        print(f"[CSVR] guide {style}: {frames.shape[0]} frames {W}x{H}")
        return (frames, inv.unsqueeze(-1).expand(-1, -1, -1, 3).contiguous(), mask,
                prompt(plan, video_number, picture_number) if planner_sun and has_sun(plan) else "")


class CSVRGuidePriority:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL", {"tooltip": "LTX-2.x video model with guides added (LTXV Add Guide, IC-LoRA guide workflows)."}),
            "priority": ("STRING", {"default": "4, 4, 1", "tooltip": "Guide-attention weight per sampling step; the last value repeats. Paper: 2 steps 4,1; 3 steps 4,4,1; 4 steps 4,4,1,1. Each value multiplies the guide's own strength."}),
            "guides": ("STRING", {"default": "all", "tooltip": "Which guides to prioritise, by order added (0, 1, ...), comma-separated, or 'all'."}),
        }}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "ZLD/model_patches"
    DESCRIPTION = ("CSVR's State-Prioritized Causal Rendering on ComfyUI's LTX guides: early steps attend harder to the "
                   "guide video (log(priority) added to the attention logits on guide keys), the last steps relax so "
                   "the model's own appearance takes over.")

    def patch(self, model, priority, guides):
        from .csvr import parse_schedule, step_index, gamma_for_step, spcr_entries
        sched = parse_schedule(priority)
        sel = None if guides.strip().lower() in ("", "all") else {int(x) for x in guides.replace(";", ",").split(",") if x.strip()}
        m = model.clone()
        prev = m.model_options.get("model_function_wrapper")
        warned = []

        def wrapper(apply_model, args):
            c = args["c"]
            entries = c.get("guide_attention_entries")
            if entries:
                to = c.get("transformer_options", {})
                i = step_index(args["timestep"].flatten()[0], to.get("sample_sigmas"))
                g = gamma_for_step(sched, i)
                if g != 1.0:
                    c = dict(c)
                    c["guide_attention_entries"] = spcr_entries(entries, g, sel)
                    args = dict(args, c=c)
            elif not warned:
                warned.append(1)
                print("[CSVR] Guide Priority: no LTX guide in the conditioning, nothing to prioritise.")
            if prev is not None:
                return prev(apply_model, args)
            return apply_model(args["input"], args["timestep"], **args["c"])

        m.set_model_unet_function_wrapper(wrapper)
        return (m,)


for _k, _c, _n in (("BoxWorldGuideRender", BoxWorldGuideRender, "Box World Guide Render (CSVR)"),
                   ("CSVRGuidePriority", CSVRGuidePriority, "CSVR Guide Priority")):
    NODE_CLASS_MAPPINGS[_k] = _c
    NODE_DISPLAY_NAME_MAPPINGS[_k] = _n


# :: Velocity-Profile Scheduler (arXiv 2612.24199): few-step sigma grids from motion-planning profiles

_VP_PROFILES = {
    "ease-in-out": lambda t: 3 * t ** 2 - 2 * t ** 3,
    "minimum jerk": lambda t: 10 * t ** 3 - 15 * t ** 4 + 6 * t ** 5,
    "linear": lambda t: t,
    "uniform deceleration": lambda t: 2 * t - t ** 2,
    "coasting": lambda t: (3 * t - t ** 3) / 2,
    "smooth landing": lambda t: 1 - (1 - t) ** 3,
}


class VelocityProfileScheduler:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL", {"tooltip": "Flow-matching model (Krea 2, Qwen-Image 2.1, FIBO 2, Klein, MOSS, Z-Image, Wan, LTX-2, H3...). Its own time shift is kept."}),
            "steps": ("INT", {"default": 6, "min": 1, "max": 200}),
            "profile": (list(_VP_PROFILES.keys()), {"default": "ease-in-out", "tooltip": "Paper (SD 3.5, 2-24 steps): ease-in-out best at 4-8 steps, minimum jerk second; braking profiles (uniform deceleration, coasting, smooth landing) worst. Linear = evenly spaced before the shift."}),
            "denoise": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01}),
        }}

    RETURN_TYPES = ("SIGMAS",)
    FUNCTION = "get"
    CATEGORY = "ZLD/sampling"
    DESCRIPTION = ("Velocity-profile rescheduling: places N steps at sigma = shift(1 - alpha(i/N)) with alpha a motion-planning "
                   "profile. Ease-in-out takes short steps at both ends and long ones in the middle; at 4-6 steps it beat "
                   "the native schedule by a wide margin in the paper.")

    def get(self, model, steps, profile, denoise):
        ms = model.get_model_object("model_sampling")
        total = steps if denoise >= 0.9999 else max(1, int(round(steps / max(denoise, 1e-4))))
        f = _VP_PROFILES[profile]
        sig = [float(ms.percent_to_sigma(min(1.0, max(0.0, f(i / total))))) for i in range(total)] + [0.0]
        sig = sig[-(steps + 1):]
        return (torch.tensor(sig, dtype=torch.float32),)


NODE_CLASS_MAPPINGS["VelocityProfileScheduler"] = VelocityProfileScheduler
NODE_DISPLAY_NAME_MAPPINGS["VelocityProfileScheduler"] = "Velocity Profile Scheduler"


# :: ==========================================================================
# :: ==========================================================================
# ::
# :: ReSeed Noise Init (multi-subject / reference / audio-video noise repair)
# ::
# :: ==========================================================================
# :: ==========================================================================

class ReSeedNoiseInit:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "clip": ("CLIP",),
            "prompt": ("STRING", {"multiline": True, "default": "a green glasses and a black crown",
                "tooltip": "The full prompt of the run (the same text as your positive conditioning)."}),
            "subjects": ("STRING", {"multiline": True, "default": "green glasses\nblack crown",
                "tooltip": "One subject per line, as its words appear in the prompt (paper: each noun with the word before it)."}),
            "latent": ("LATENT", {"tooltip": "The empty latent of the run (sets the size, length and streams)."}),
            "sigmas": ("SIGMAS", {"tooltip": "The run's own sigmas. The partial denoise uses its first steps."}),
            "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff, "control_after_generate": True}),
            "partial_steps": ("INT", {"default": 10, "min": 1, "max": 100,
                "tooltip": "t: steps of the schedule each subject is denoised alone (paper 10)."}),
            "top_k": ("INT", {"default": 10, "min": 1, "max": 4096,
                "tooltip": "k: patches (model tokens) injected per subject (paper 8 on SD 1.4, 10 on SD 2.1 / SD 3)."}),
            "cfg": ("FLOAT", {"default": 4.5, "min": 1.0, "max": 30.0, "step": 0.1,
                "tooltip": "CFG of the partial denoise (paper 4.5 on SD 3). Needs `negative`; without it the partial denoise runs at cfg 1."}),
            "com_iters": ("INT", {"default": 0, "min": 0, "max": 50,
                "tooltip": "Centre-of-mass steps that pull the subjects' attention apart before injection (paper 15 / 5 on SD 1.4 / 2.1; its SD 3 runs skip it). Needs a backward pass through the model: heavy on 20B+ models. Too many push subjects out of frame."}),
            "com_step": ("FLOAT", {"default": 0.05, "min": 0.0, "max": 2.0, "step": 0.005,
                "tooltip": "Step size of each centre-of-mass step, relative to the noise (not given by the paper)."}),
            "blocks": ("STRING", {"default": "auto",
                "tooltip": "Blocks whose attention is read: 'auto' (about 37-87% of the depth), 'all', or indices like '4-18'."}),
            "audio": ("BOOLEAN", {"default": False,
                "tooltip": "LTX-2 / MiniMax H3: also inject in the audio stream, using each subject's attention over audio time (e.g. subjects 'dog barking' / 'church bells')."}),
        }, "optional": {
            "negative": ("CONDITIONING", {"tooltip": "Negative for the partial denoise when cfg > 1."}),
            "subject_cond_1": ("CONDITIONING", {"tooltip": "Reference mode: conditioning used for subject 1's partial denoise instead of its phrase, e.g. an edit/reference conditioning that carries that subject's picture."}),
            "subject_cond_2": ("CONDITIONING",),
            "subject_cond_3": ("CONDITIONING",),
            "subject_cond_4": ("CONDITIONING",),
        }}

    RETURN_TYPES = ("NOISE", "IMAGE")
    RETURN_NAMES = ("noise", "maps")
    FUNCTION = "build"
    CATEGORY = "ZLD/latent"
    DESCRIPTION = "ReSeed: repairs the start noise for prompts with several subjects. Each subject is denoised alone for a few steps; its strongest patches are copied into the noise where the full prompt places that subject. Optional centre-of-mass step pulls the subjects apart. Reference and audio-video modes."

    def build(self, model, clip, prompt, subjects, latent, sigmas, seed, partial_steps, top_k, cfg, com_iters,
              com_step, blocks, audio, negative=None, subject_cond_1=None, subject_cond_2=None,
              subject_cond_3=None, subject_cond_4=None):
        from .reseed import reseed_noise, ReSeedNoise, preview_image
        parts, previews = reseed_noise(model, clip, prompt, subjects, latent, sigmas, seed, partial_steps, top_k,
                                       cfg, com_iters, com_step, blocks, audio,
                                       (subject_cond_1, subject_cond_2, subject_cond_3, subject_cond_4), negative)
        return (ReSeedNoise(parts, seed), preview_image(previews))


NODE_CLASS_MAPPINGS["ReSeedNoiseInit"] = ReSeedNoiseInit
NODE_DISPLAY_NAME_MAPPINGS["ReSeedNoiseInit"] = "ReSeed Noise Init"


# :: Draft the Gap (arXiv 2612.26392): skip calls on re-noising samplers with a fitted linear draft head
class DraftGapSamplerNode:
    @classmethod
    def INPUT_TYPES(cls):
        from .draft_gap import MODES, CALIBRATIONS
        return {"required": {
            "mode": (list(MODES), {"default": "record", "tooltip": "record: run every call (same output as the 'lcm' sampler) and add this run to the head's statistics. draft: skip the gap and predict it with the fitted head. matched reuse: the paper's control (reuse the last clean estimate). full (no record): every call, nothing saved."}),
            "head_name": ("STRING", {"default": "h3_draft", "tooltip": "Head file output/zld_draftgap/<name>.safetensors. Statistics accumulate over record runs; the paper fitted 32 runs."}),
            "gap_start": ("INT", {"default": 5, "min": 3, "max": 200, "tooltip": "First skipped call (1-based). Paper on H3 (8 calls): 5, so calls 5 and 6 are skipped and 1-4, 7, 8 run."}),
            "skip_calls": ("INT", {"default": 2, "min": 1, "max": 2, "tooltip": "Calls skipped in the gap. 2 = paper (the head also reads the draw that the skipped call would have seen). 1 = one call, no internal draw."}),
            "calibration": (list(CALIBRATIONS), {"default": "midpoint (paper)", "tooltip": "Moment calibration of the head (paper eq. 7). midpoint = half-way to the target channel moments (paper); none = plain ridge fit; full transport = match the moments exactly."}),
            "ridge": ("FLOAT", {"default": 0.001, "min": 0.0, "max": 1.0, "step": 0.0001, "tooltip": "Ridge weight on diag(X^T X). Paper: 1e-3."}),
        }, "optional": {"log_tag": _log_tag_input()}}

    RETURN_TYPES = ("SAMPLER",)
    FUNCTION = "get"
    CATEGORY = "ZLD/sampling/samplers"
    DESCRIPTION = ("Draft the Gap (arXiv 2612.26392). For samplers that rebuild each state from a clean estimate and fresh "
                   "noise (MiniMax H3 distilled 8-call, LCM-style), skip model calls and predict the skipped clean estimate "
                   "with a tiny linear head fitted on your own runs: c^ = c_k + [c_k, c_k - c_k-1, x_k+1, z_k+2] B*. "
                   "On H3 that is 2,304 numbers, 6 calls instead of 8. Record a few runs first, then switch to draft.")

    def get(self, mode, head_name, gap_start, skip_calls, calibration, ridge, log_tag=""):
        from .draft_gap import make_sampler
        return (make_sampler(mode, head_name, gap_start, skip_calls, ridge, calibration, log_tag),)


class DraftGapHeadInfo:
    @classmethod
    def INPUT_TYPES(cls):
        from .draft_gap import CALIBRATIONS
        return {"required": {
            "head_name": ("STRING", {"default": "h3_draft"}),
            "calibration": (list(CALIBRATIONS), {"default": "midpoint (paper)"}),
            "ridge": ("FLOAT", {"default": 0.001, "min": 0.0, "max": 1.0, "step": 0.0001}),
        }}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("report",)
    FUNCTION = "info"
    CATEGORY = "ZLD/utils"
    OUTPUT_NODE = True
    DESCRIPTION = ("Reports a Draft the Gap head: how many runs and latent sites were recorded, and the training error of "
                   "the predicted clean estimate for plain reuse, the ridge fit and the calibrated head.")

    @classmethod
    def IS_CHANGED(cls, **kw):
        return float("nan")

    def info(self, head_name, calibration, ridge):
        from .draft_gap import head_report
        rep = head_report(head_name, ridge=ridge, calibration=calibration)
        print(rep)
        return {"ui": {"text": [rep]}, "result": (rep,)}


NODE_CLASS_MAPPINGS["DraftGapSampler"] = DraftGapSamplerNode
NODE_DISPLAY_NAME_MAPPINGS["DraftGapSampler"] = "Draft the Gap Sampler"
NODE_CLASS_MAPPINGS["DraftGapHeadInfo"] = DraftGapHeadInfo
NODE_DISPLAY_NAME_MAPPINGS["DraftGapHeadInfo"] = "Draft the Gap Head Info"


# :: Donor Motion Window (clean-room re-implementation of the H3 Latent Steer idea) + Motion Match measure
class DonorMotionWindow:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "donor_latent": ("LATENT", {"tooltip": "The donor clip's saved MiniMax H3 latent (same width and height as the new clip; the first latent frames are used if it is longer)."}),
            "slots": ("STRING", {"default": "all", "tooltip": "Donor latent frames to use: 'all' (one keyframe covering the clip), or a list/ranges like '0,5,10,15' or '0-8'. Each sits at the same time position as the clip's own frame."}),
            "start_step": ("INT", {"default": 0, "min": 0, "max": 1000, "tooltip": "First sampling step (0-based) with the donor present. Write-up default: 0."}),
            "end_step": ("INT", {"default": 2, "min": 0, "max": 1000, "tooltip": "Last sampling step (inclusive) with the donor present. Write-up default: 2 of 8. Later = closer timing, more of the donor's set and look."}),
            "blocks": ("STRING", {"default": "0-19", "tooltip": "Blocks that can see the donor, e.g. '0-19' (write-up default, of H3's 50), or 'all'."}),
            "hide_outside_blocks": ("BOOLEAN", {"default": True, "tooltip": "Mask the donor rows from the clip's tokens in the other blocks (exact key mask). Off = every block sees the donor during the window."}),
            "donor_audio": ("BOOLEAN", {"default": False, "tooltip": "Also add the donor's audio latent (pack extension; the write-up uses video only)."}),
        }}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "ZLD/model_patches"
    DESCRIPTION = ("MiniMax H3: a new clip borrows an earlier clip's motion with no training, pose or flow. The donor's saved "
                   "latent rides along as keyframe tokens at the same time positions, only for the first sampling steps and "
                   "only visible to the early blocks, then is dropped; early steps and blocks set layout and motion, later "
                   "ones the look. Clean-room re-implementation of the idea published as H3 Latent Steer.")

    def patch(self, model, donor_latent, slots, start_step, end_step, blocks, hide_outside_blocks, donor_audio):
        from .donor_motion import patch_model
        if end_step < start_step:
            raise ValueError("Donor Motion Window: end_step is before start_step.")
        m, _ = patch_model(model, donor_latent, slots, start_step, end_step, blocks, hide_outside_blocks, donor_audio)
        return (m,)


class MotionMatchScore:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "donor_frames": ("IMAGE", {"tooltip": "Decoded frames of the donor clip."}),
            "new_frames": ("IMAGE", {"tooltip": "Decoded frames of the new clip (resized to the donor's size if they differ)."}),
            "grid": ("INT", {"default": 4, "min": 1, "max": 32, "tooltip": "Cells per side. Write-up measure: 4 x 4."}),
            "max_lag": ("INT", {"default": 24, "min": 0, "max": 240, "tooltip": "Largest time shift (frames) searched for the best-aligned score."}),
        }, "optional": {"log_tag": _log_tag_input()}}

    RETURN_TYPES = ("FLOAT", "FLOAT", "INT", "STRING")
    RETURN_NAMES = ("motion_match", "best_match", "lag_frames", "report")
    FUNCTION = "score"
    CATEGORY = "ZLD/utils"
    OUTPUT_NODE = True
    DESCRIPTION = ("Motion match between two clips: frame differences averaged over a grid of cells, correlated across all "
                   "frames (1 = identical movement, 0 = unrelated). Also searches a time shift and reports the lag "
                   "(positive = the new clip moves later). Measures where and when things move, not who is on screen.")

    def score(self, donor_frames, new_frames, grid, max_lag, log_tag=""):
        from .donor_motion import motion_match
        s0, sb, lag, n = motion_match(donor_frames, new_frames, grid, max_lag)
        rep = (f"Motion match {s0:.3f} at lag 0 over {n} frame steps ({grid}x{grid} grid); best {sb:.3f} at lag {lag:+d} "
               f"frame(s){' (no lag)' if lag == 0 else ''}.")
        print("[ZLD][MotionMatch] " + rep)
        if log_tag:
            from . import runlog
            runlog.emit(log_tag, "MotionMatchScore", headline=rep,
                        metrics=dict(motion_match=float(s0), best_match=float(sb), lag_frames=int(lag)))
        return {"ui": {"text": [rep]}, "result": (float(s0), float(sb), int(lag), rep)}


NODE_CLASS_MAPPINGS["DonorMotionWindow"] = DonorMotionWindow
NODE_DISPLAY_NAME_MAPPINGS["DonorMotionWindow"] = "Donor Motion Window"
NODE_CLASS_MAPPINGS["MotionMatchScore"] = MotionMatchScore
NODE_DISPLAY_NAME_MAPPINGS["MotionMatchScore"] = "Motion Match Score"


# :: Code-world -> video concepts on the box-world plan (WorldMax 2612.25832, articulated motion 2612.25288)
class BoxActorProgram:
    @classmethod
    def INPUT_TYPES(cls):
        from .codeworld import MOTIONS, BODIES, DETAIL
        return {"required": {
            "plan": ("BOX_PLAN", {"tooltip": "From Box World Planner. One of its boxes is the actor's stand-in: its keys give the path and facing, its size the actor's height and width."}),
            "actor_box": ("STRING", {"default": "person", "tooltip": "Id of the stand-in box."}),
            "body": (list(BODIES), {"default": BODIES[0]}),
            "motion": (list(MOTIONS), {"default": "walk", "tooltip": "Procedural motion program. Outside start/end frame the actor idles (sit holds after the end)."}),
            "detail": (list(DETAIL), {"default": DETAIL[0], "tooltip": "L2: articulated parts (torso, head, upper/lower limbs, feet). L0: a column plus a head, which WorldMax found as good as L2 for path, depth, onset and crossings; limb gestures then need the prompt."}),
            "start_frame": ("INT", {"default": 0, "min": 0, "max": 100000}),
            "end_frame": ("INT", {"default": -1, "min": -1, "max": 100000, "tooltip": "-1 = last frame."}),
            "cadence": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 6.0, "step": 0.05, "tooltip": "Steps per second (wave: waves per second). 0 = from the distance the stand-in travels, so feet don't slide."}),
            "stride_deg": ("FLOAT", {"default": 28.0, "min": 0.0, "max": 80.0, "step": 0.5, "tooltip": "Hip swing amplitude (slider)."}),
            "knee_deg": ("FLOAT", {"default": 45.0, "min": 0.0, "max": 120.0, "step": 0.5, "tooltip": "Knee bend in the swing phase."}),
            "arm_swing_deg": ("FLOAT", {"default": 25.0, "min": 0.0, "max": 90.0, "step": 0.5}),
            "bounce": ("FLOAT", {"default": 0.03, "min": 0.0, "max": 0.5, "step": 0.005, "tooltip": "Vertical bob of the pelvis per step (metres)."}),
            "lean_deg": ("FLOAT", {"default": 3.0, "min": -30.0, "max": 45.0, "step": 0.5, "tooltip": "Forward lean of the torso."}),
            "jump_height": ("FLOAT", {"default": 0.4, "min": 0.0, "max": 3.0, "step": 0.01, "tooltip": "Jump: peak height of the flight (metres)."}),
            "face_direction_of_travel": ("BOOLEAN", {"default": True, "tooltip": "Turn the actor toward where the stand-in moves (off: use the stand-in's yaw)."}),
            "hide_stand_in": ("BOOLEAN", {"default": True, "tooltip": "Hide the stand-in box once the parts replace it."}),
        }}

    RETURN_TYPES = ("BOX_PLAN", "IMAGE", "STRING")
    RETURN_NAMES = ("plan", "preview", "program")
    FUNCTION = "bake"
    CATEGORY = "ZLD/conditioning"
    DESCRIPTION = ("Articulated box actor from a motion program: a walking, running, waving, jumping or sitting stand-in "
                   "built from boxes with joint pivots, baked into ordinary keyed boxes of the plan, so JiT-World, the CSVR "
                   "guides and SurfShot all see it. Every motion parameter is a slider; change one and re-render, the rest "
                   "of the plan stays as it was (the persistent-program editing of arXiv 2612.25288).")

    def bake(self, plan, actor_box, body, motion, detail, start_frame, end_frame, cadence, stride_deg, knee_deg,
             arm_swing_deg, bounce, lean_deg, jump_height, face_direction_of_travel, hide_stand_in):
        from .codeworld import bake_actor
        from .csvr import render_guides
        out, added = bake_actor(plan, actor_box.strip(), body, motion, detail, start_frame, end_frame, cadence,
                                stride_deg, knee_deg, arm_swing_deg, bounce, lean_deg, jump_height,
                                face_direction_of_travel, hide_stand_in)
        for k in ("width", "height", "occlusion"):
            if k in plan:
                out[k] = plan[k]
        W = int(plan.get("width", 832)) if isinstance(plan, dict) else 832
        H = int(plan.get("height", 480)) if isinstance(plan, dict) else 480
        s = min(1.0, 416.0 / max(W, 1))
        vid, _, _ = render_guides(out, max(16, int(W * s)), max(16, int(H * s)))
        print(f"[CodeWorld] actor '{actor_box}': {motion}, {detail}, {len(added)} parts baked over {out['frames']} frames")
        return (out, vid, _json.dumps(out["programs"][-1], indent=1))


class BoxWorldShotGraph:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "plan": ("BOX_PLAN",),
            "cuts": ("STRING", {"default": "auto", "tooltip": "Frames where a new shot starts, e.g. '96, 180'. auto = camera keys one frame apart (a hard cut in the planner) or keys marked cut."}),
            "tau_parallel": ("FLOAT", {"default": 0.20, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "Overlap at or below this: the next shot does not depend on the previous one (paper: 0.20)."}),
            "tau_serial": ("FLOAT", {"default": 0.60, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "Overlap at or above this: the next shot's opening frame continues the previous last frame (paper: 0.60). In between: appearance-only anchor."}),
            "samples": ("INT", {"default": 5, "min": 1, "max": 48, "tooltip": "Frames sampled in the last second before and the first second after each cut (paper: 5)."}),
            "min_visible": ("FLOAT", {"default": 0.20, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "An entity counts at a boundary when visible in at least this share of the samples (paper: 20%)."}),
        }}

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("schedule_json", "report")
    FUNCTION = "build"
    CATEGORY = "ZLD/utils"
    OUTPUT_NODE = True
    DESCRIPTION = ("WorldMax shot graph: from the box plan's own visibility, decide for each cut whether the next shot can "
                   "be generated in parallel, needs the previous shot's last frame as an appearance anchor, or must "
                   "continue it (serial), and group shots into generation waves. Gives the reference wording per shot.")

    def build(self, plan, cuts, tau_parallel, tau_serial, samples, min_visible):
        from .codeworld import shot_graph
        W = int(plan.get("width", 832)) if isinstance(plan, dict) else 832
        H = int(plan.get("height", 480)) if isinstance(plan, dict) else 480
        sched, rep = shot_graph(plan, cuts, tau_parallel, tau_serial, samples, min_visible, W, H)
        print(rep)
        return {"ui": {"text": [rep]}, "result": (_json.dumps(sched, indent=1), rep)}


class ScaleLockReference:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE", {"tooltip": "The reference / first frame painted over the proxy's first frame."}),
            "subject_mask": ("MASK", {"tooltip": "The subject in that picture (e.g. from SAM)."}),
            "plan": ("BOX_PLAN",),
            "box_id": ("STRING", {"default": "person", "tooltip": "The subject's box (a baked actor's parts count with it)."}),
            "frame": ("INT", {"default": 0, "min": 0, "max": 100000}),
            "mode": (["lock", "check only"], {"default": "lock", "tooltip": "lock: rescale and shift the picture about the foot point when it fails. check only: report."}),
            "ratio_low": ("FLOAT", {"default": 0.98, "min": 0.5, "max": 1.5, "step": 0.01, "tooltip": "Paper band: 0.98-1.10 of the proxy height."}),
            "ratio_high": ("FLOAT", {"default": 1.10, "min": 0.5, "max": 2.0, "step": 0.01}),
            "foot_tolerance": ("FLOAT", {"default": 0.03, "min": 0.0, "max": 0.5, "step": 0.005, "tooltip": "Foot contact tolerance as a share of the frame height (paper: 3%)."}),
            "target_ratio": ("FLOAT", {"default": 1.0, "min": 0.5, "max": 1.5, "step": 0.01, "tooltip": "Height ratio aimed for when locking."}),
        }}

    RETURN_TYPES = ("IMAGE", "MASK", "BOOLEAN", "STRING")
    RETURN_NAMES = ("image", "mask", "passed", "report")
    FUNCTION = "lock"
    CATEGORY = "ZLD/conditioning"
    OUTPUT_NODE = True
    DESCRIPTION = ("WorldMax scale lock: a repainted reference frame tends to blow subjects up toward portrait size, which "
                   "pulls video off the proxy. Checks the subject's height against its box's projected height (band "
                   "0.98-1.10) and its foot line (3%), and if it fails rescales and shifts the picture about the foot point.")

    def lock(self, image, subject_mask, plan, box_id, frame, mode, ratio_low, ratio_high, foot_tolerance, target_ratio):
        from .codeworld import proxy_bbox, scale_lock
        H, W = image.shape[1], image.shape[2]
        pb = proxy_bbox(plan, box_id.strip(), W, H, frame)
        img, m, ratio, foot, ok, rep = scale_lock(image, subject_mask, pb, ratio_low, ratio_high, foot_tolerance,
                                                  target_ratio, apply=(mode == "lock"))
        print("[CodeWorld][ScaleLock] " + rep)
        return {"ui": {"text": [rep]}, "result": (img, m, bool(ok), rep)}


for _k, _c, _n in (("BoxActorProgram", BoxActorProgram, "Box Actor Program"),
                   ("BoxWorldShotGraph", BoxWorldShotGraph, "Box World Shot Graph"),
                   ("ScaleLockReference", ScaleLockReference, "Scale Lock Reference")):
    NODE_CLASS_MAPPINGS[_k] = _c
    NODE_DISPLAY_NAME_MAPPINGS[_k] = _n


# :: CoRAct (arXiv 2612.26978): concurrent actions on their subjects (event-anchored subject + action guidance)
class CoRActGuider:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "clip": ("CLIP", {"tooltip": "The text encoder that made `positive` (used for the token positions and the encoder's response to each action)."}),
            "positive": ("CONDITIONING", {"tooltip": "The full prompt's conditioning from your model's text node, made from the prompt below with no picture tokens; its extra settings (keyframes, references) are kept."}),
            "negative": ("CONDITIONING",),
            "prompt": ("STRING", {"multiline": True, "default": "A man in a suit stands beside a woman, talking and giving her a high five while lifting sheet music, as the woman removes her glasses.", "tooltip": "The same prompt `positive` was encoded from."}),
            "events": ("STRING", {"multiline": True, "default": "*man* in a suit | talking | 0-5\n*man* in a suit | giving her a high five | 2-4\n*man* in a suit | lifting sheet music | 0-5\nwoman | removes her glasses | 0-3",
                       "tooltip": "One action per line: subject | action | start-end. Subject and action are phrases from the prompt; mark the subject's mention word with *stars* (default: its last word) and optionally the verb (default: the action's first word). Add #2 for a 2nd occurrence. Times in seconds with clip_seconds, else 0-1."}),
            "clip_seconds": ("FLOAT", {"default": 5.0, "min": 0.0, "max": 600.0, "step": 0.01, "tooltip": "Clip length in seconds for the event times; 0 = times are fractions (0-1)."}),
            "cfg": ("FLOAT", {"default": 5.0, "min": 0.0, "max": 30.0, "step": 0.1}),
            "phi_max": ("FLOAT", {"default": 0.8, "min": 0.0, "max": 1.57, "step": 0.01, "tooltip": "Text side: largest rotation (radians) of a subject's token toward its current actions. Agreeing actions rotate it up to this; 0 = no text-side change."}),
            "rho": ("FLOAT", {"default": 0.5, "min": 0.01, "max": 5.0, "step": 0.01, "tooltip": "Text side: bound on a weak action direction (eq. 2); larger = weak responses count less."}),
            "mask_scope": (["verb", "whole action phrase"], {"default": "verb", "tooltip": "Interval masking: hide only the verb of actions not requested at that time (paper), or the whole action phrase."}),
            "guide_until": ("FLOAT", {"default": 0.2, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "Attention side: share of the steps (from the start) that get the latent update. 0 = text side and masking only."}),
            "eta": ("FLOAT", {"default": 0.03, "min": 0.0, "max": 0.5, "step": 0.005, "tooltip": "Attention side: update size as a share of the latent's norm (decays linearly over the guided steps)."}),
            "alpha": ("FLOAT", {"default": 0.5, "min": 0.05, "max": 1.0, "step": 0.05, "tooltip": "Share of a segment's frames (the weakest ones) each action's binding loss looks at."}),
            "lambda_e": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 5.0, "step": 0.05, "tooltip": "Weight of keeping each action off the other subjects."}),
            "tau": ("FLOAT", {"default": 0.1, "min": 0.01, "max": 2.0, "step": 0.01, "tooltip": "Soft-minimum temperature over a subject's actions (relative); smaller = the weakest action gets nearly all the weight."}),
            "blocks": ("STRING", {"default": "auto", "tooltip": "Blocks whose attention is read for the guidance: 'auto' (37-87% of the depth), 'all', or '4-18'. The backward pass stops after the last one."}),
            "solver": (["ODE (euler)", "re-noise (lcm, H3 distilled)"], {"default": "ODE (euler)", "tooltip": "How the step continues from the updated latent: ODE samplers get a corrected x0; samplers that rebuild each state from x0 and fresh noise need none."}),
        }}

    RETURN_TYPES = ("GUIDER", "STRING")
    RETURN_NAMES = ("guider", "report")
    FUNCTION = "get_guider"
    CATEGORY = "ZLD/sampling/guiders"
    DESCRIPTION = ("CoRAct (arXiv 2612.26978): makes every action a prompt asks of a subject at the same time actually appear, "
                   "on the right subject. Each stretch of frames reads a copy of the prompt in which the subject's token is "
                   "turned toward its current actions and the verbs of other times are hidden; in the first steps the "
                   "latent is nudged so the weakest concurrent action gets attention where its subject is. Wan, LTX-2, "
                   "MiniMax H3. One model call per event segment per step.")

    def get_guider(self, model, clip, positive, negative, prompt, events, clip_seconds, cfg, phi_max, rho, mask_scope,
                   guide_until, eta, alpha, lambda_e, tau, blocks, solver):
        from .coract import build_plan, CoRActGuider as Impl, model_kind, LOG
        plan = build_plan(clip, prompt, events, clip_seconds, phi_max, rho, mask_scope="verb" if mask_scope == "verb" else "phrase")
        H = plan["H"]
        base = positive[0][0]
        if base.shape[1] != H.shape[0]:
            raise ValueError(f"{LOG} `positive` has {base.shape[1]} prompt tokens but the prompt encodes to {H.shape[0]} "
                             f"with this clip: make `positive` from exactly this prompt (no picture tokens in the prompt).")
        extra = dict(positive[0][1])
        conds = {"positive": positive, "negative": negative}
        for j, seg in enumerate(plan["segments"]):
            conds[f"seg_{j}"] = [[seg["H"][None].to(base.dtype), dict(extra)]]
        g = Impl(model, plan, model_kind(model), guide_until, eta, alpha, lambda_e, tau, blocks,
                 "ODE (euler)" if solver.startswith("ODE") else "re-noise")
        g.inner_set_conds(conds)
        g.set_cfg(cfg)
        rep = f"{LOG} {len(plan['events'])} actions, {len(plan['subjects'])} subject(s), {len(plan['segments'])} segment(s)\n  " + "\n  ".join(plan["report"])
        print(rep)
        return (g, rep)


NODE_CLASS_MAPPINGS["CoRActGuider"] = CoRActGuider
NODE_DISPLAY_NAME_MAPPINGS["CoRActGuider"] = "CoRAct Guider"


class ObsSplatROIFromMask:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "mask": ("MASK", {"tooltip": "A mask per frame (or one mask) of what to zoom into, e.g. from SAM3 or a face detector. The box covers it on every frame, because ObsSplat's zoom box does not move."}),
            "padding": ("FLOAT", {"default": 0.15, "min": 0.0, "max": 2.0, "step": 0.01, "tooltip": "Extra room around the mask on each side, as a share of the box size."}),
            "aspect": (["frame", "square", "free"], {"default": "frame", "tooltip": "frame = same shape as the video (the zoom can replace the shot), square, or free = just the padded mask box."}),
            "multiple": ("INT", {"default": 8, "min": 1, "max": 64, "tooltip": "Round the box size up to this many pixels."}),
            "min_size": ("INT", {"default": 64, "min": 8, "max": 4096, "tooltip": "Smallest box side in pixels."}),
            "threshold": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01}),
        }, "optional": {
            "images": ("IMAGE", {"tooltip": "The low-res video ObsSplat will zoom; sets the frame size (otherwise the mask's size) and gives the crop preview."}),
        }}

    RETURN_TYPES = ("INT", "INT", "INT", "INT", "IMAGE", "STRING")
    RETURN_NAMES = ("y0", "x0", "y1", "x1", "crop_preview", "report")
    FUNCTION = "run"
    CATEGORY = "ZLD/utils"
    DESCRIPTION = ("Turns a mask into the y0, x0, y1, x1 box that ObsSplat Upscale ROI asks for: one box that holds the masked "
                   "subject on every frame, padded, kept to the video's shape and rounded to whole pixels. Shows the crop.")

    def run(self, mask, padding, aspect, multiple, min_size, threshold, images=None):
        from .obssplat_bridge import roi_from_mask
        fh = fw = None
        if images is not None:
            fh, fw = int(images.shape[1]), int(images.shape[2])
            if mask.shape[-2:] != (fh, fw):
                mask = torch.nn.functional.interpolate(mask.reshape(-1, 1, *mask.shape[-2:]).float(), size=(fh, fw), mode="nearest")[:, 0]
        (y0, x0, y1, x1), note = roi_from_mask(mask, threshold, padding, aspect, multiple, min_size, fh, fw)
        if images is not None:
            prev = images[:, y0:y1, x0:x1, :]
        else:
            m = mask if mask.ndim == 3 else mask[None]
            prev = m[:, y0:y1, x0:x1, None].expand(-1, -1, -1, 3)
        return (y0, x0, y1, x1, prev, "[ZLD ObsSplat ROI] " + note)


class ObsSplatTiming:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "fps": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 240.0, "step": 0.001, "tooltip": "Frame rate of the video going into ObsSplat."}),
            "time_scale": ("INT", {"default": 2, "min": 1, "max": 8, "tooltip": "The same time_scale you give ObsSplat."}),
            "target_frames": ("INT", {"default": 241, "min": 1, "max": 100000, "tooltip": "Frames you want out of ObsSplat; gives the 1 + 4k length to generate (when no images are connected)."}),
        }, "optional": {
            "images": ("IMAGE", {"tooltip": "The video going into ObsSplat; when connected, its frame count is used."}),
            "audio": ("AUDIO", {"tooltip": "The clip's sound; trimmed or padded to the length of ObsSplat's output."}),
        }}

    RETURN_TYPES = ("INT", "INT", "FLOAT", "AUDIO", "STRING")
    RETURN_NAMES = ("generate_frames", "output_frames", "output_fps", "audio", "report")
    FUNCTION = "run"
    CATEGORY = "ZLD/utils"
    DESCRIPTION = ("Keeps picture and sound in step around ObsSplat's frame interpolation: ObsSplat turns T frames into "
                   "(T-1) x time_scale + 1, so the frame rate is multiplied and the clip gets slightly shorter. Gives the "
                   "frame count to generate (1 + 4k for H3/LTX), the output frame count and frame rate, and the audio "
                   "cut to match.")

    def run(self, fps, time_scale, target_frames, images=None, audio=None):
        from .obssplat_bridge import timing, frames_for_target, fit_audio
        if images is not None:
            gen = int(images.shape[0])
            out, ofps = timing(gen, fps, time_scale)
        else:
            gen, out = frames_for_target(target_frames, time_scale)
            ofps = float(fps) * max(1, int(time_scale))
        secs = out / ofps
        rep = (f"[ZLD ObsSplat Timing] generate {gen} frames at {fps:g} fps -> ObsSplat x{time_scale} gives {out} frames "
               f"at {ofps:g} fps ({secs:.3f} s)")
        if audio is not None:
            n_in = audio["waveform"].shape[-1] / float(audio["sample_rate"])
            audio = fit_audio(audio, secs)
            rep += f"; audio {n_in:.3f} s -> {secs:.3f} s"
        return (gen, out, ofps, audio, rep)


for _k, _c, _n in [("ObsSplatROIFromMask", ObsSplatROIFromMask, "ObsSplat ROI From Mask"),
                   ("ObsSplatTiming", ObsSplatTiming, "ObsSplat Timing")]:
    NODE_CLASS_MAPPINGS[_k] = _c
    NODE_DISPLAY_NAME_MAPPINGS[_k] = _n


# ::
# :: ==========================================================================
# :: Stereo Branch Sampler (StereoGraft + GeoSVS options), Stereo Pair Compose
# :: ==========================================================================

class StereoBranchSampler:
    @classmethod
    def INPUT_TYPES(cls):
        from .stereo import MODES, DEPTH_MODES
        return {"required": {
            "noise": ("NOISE",), "guider": ("GUIDER",), "sampler": ("SAMPLER",), "sigmas": ("SIGMAS",),
            "latent_image": ("LATENT", {"tooltip": "text to stereo: an empty latent (image or video). video to stereo: the VAE-encoded clip, which becomes the left view."}),
            "vae": ("VAE", {"tooltip": "The model's VAE. Decodes the left clean estimate for depth (and encodes the cross-frame reference)."}),
            "mode": (list(MODES), {"default": MODES[0], "tooltip": "text to stereo: generate both views. video to stereo: the input clip is the left view; its trajectory is found by inversion and only the right view is generated."}),
            "schedule": ("STRING", {"default": "5,10,15,20", "tooltip": "Steps after which the right view is warped from the left: the first is the branch, the rest are refreshes. '5,10,15,20' or 'start:stop:step'. Paper: Wan 2.1 t2s 50 steps '5,10,15,20'; LTX-2.3 t2s 50 steps '10:35:5'; v2s 100 steps '30:80:10'. The last must be at most steps - 2."}),
            "max_disparity_px": ("FLOAT", {"default": 32.0, "min": 0.0, "max": 512.0, "step": 1.0, "tooltip": "d_max: disparity of the nearest surface in output pixels (the farthest gets 0). Paper: 32 px at 480-832 px wide. A latent cell is 8 px on Wan/SDXL/Flux, 32 px on LTX-2."}),
            "padding": ("INT", {"default": 1, "min": 0, "max": 8, "tooltip": "P: cells to the right of every hole also taken from the right view at refreshes (hides seams). Paper: 1."}),
            "invert_iters": ("INT", {"default": 2, "min": 1, "max": 8, "tooltip": "video to stereo: fixed-point iterations per inversion step (unguided). Paper: 2 on Wan, 3 on LTX-2.3."}),
            "depth_mode": (list(DEPTH_MODES), {"default": DEPTH_MODES[0], "tooltip": "multiview windows: Depth Anything 3 sees 32-frame windows jointly (overlap 4, later windows aligned by least squares), as in the paper. mono: one frame at a time."}),
            "depth_resolution": ("INT", {"default": 504, "min": 140, "max": 2520, "step": 14, "tooltip": "Depth Anything 3 processing resolution (paper: 504)."}),
        }, "optional": {
            "da3_model": ("DA3_MODEL", {"tooltip": "From the native Load DA3 Model node. Paper: DA3-Large. Cross-frame fill needs Small or Base (camera poses)."}),
            "depth_image": ("IMAGE", {"tooltip": "Instead of DA3: a fixed depth map or depth video (brighter = nearer), e.g. from any depth preprocessor. Used for every warp."}),
            "cross_frame_fill": ("BOOLEAN", {"default": False, "tooltip": "GeoSVS cross-frame fill: holes are filled from other frames that saw the revealed background (DA3 poses + depth agreement). Video only; needs DA3 Small/Base."}),
            "anchor_strength": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 2.0, "step": 0.05, "tooltip": "GeoSVS anchor fusion in the holes: x0 <- k z_ref + (1 - k) x0 with k = strength x sigma, at every right-view step. Paper: k = sigma / 2 (0.5). Only with cross_frame_fill."}),
            "dla_rho": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 3.0, "step": 0.05, "tooltip": "GeoSVS Dual-Path Latent Alignment strength rho (paper 0.2-0.6, their released code 2). Costs one more model call per right-view step. 0 = off."}),
            "neighbor_frames": ("INT", {"default": 8, "min": 1, "max": 64, "tooltip": "Cross-frame fill looks this many frames back and forward (inside one DA3 window)."}),
        }}

    RETURN_TYPES = ("LATENT", "LATENT", "MASK", "STRING")
    RETURN_NAMES = ("left", "right", "holes", "report")
    FUNCTION = "sample"
    CATEGORY = "ZLD/sampling"
    DESCRIPTION = ("Training-free stereo from any image or video model (StereoGraft, arXiv 2612.29130, with GeoSVS "
                   "options from arXiv 2612.28176). The left view is the normal run; after the first scheduled step the "
                   "right view branches off as a depth-based whole-cell shift of the left latent and is refreshed from "
                   "the left at the later scheduled steps, with its own disocclusions. Video to stereo converts an "
                   "existing clip. Depth comes from the native Depth Anything 3 nodes or a depth image.")

    def sample(self, noise, guider, sampler, sigmas, latent_image, vae, mode, schedule, max_disparity_px, padding,
               invert_iters, depth_mode, depth_resolution, da3_model=None, depth_image=None, cross_frame_fill=False,
               anchor_strength=0.5, dla_rho=0.0, neighbor_frames=8):
        from .stereo import DepthSource, stereo_sample
        lat = _latent_in(guider.model_patcher, latent_image)
        nz = noise.generate_noise(dict(latent_image, samples=lat))
        depth = DepthSource(da3_model, depth_image, depth_mode, depth_resolution)
        left, right, holes, rep = stereo_sample(
            guider, sampler, sigmas, nz, lat, noise.seed, vae, depth, mode, schedule, max_disparity_px, padding,
            invert_iters, cross_frame_fill, anchor_strength, dla_rho, neighbor_frames,
            callback=_preview_cb(guider, sigmas))
        print("[ZLD][Stereo] " + rep.replace("\n", "\n[ZLD][Stereo] "))
        return (_latent_out(latent_image, left), _latent_out(latent_image, right), holes, rep)


class StereoPairCompose:
    @classmethod
    def INPUT_TYPES(cls):
        from .stereo import LAYOUTS
        return {"required": {
            "left": ("IMAGE",), "right": ("IMAGE",),
            "layout": (list(LAYOUTS), {"default": LAYOUTS[0], "tooltip": "side by side: full-width SBS (VR players, parallel viewing). half width: each eye squeezed to half (3D TVs). cross-eyed: right eye on the left. top bottom: over-under. anaglyph: red-cyan glasses (simple, or Dubois' least-squares matrices with less ghosting)."}),
        }}

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "compose"
    CATEGORY = "ZLD/utils"
    DESCRIPTION = "Puts a left and right view together as side-by-side, half-width SBS, cross-eyed, top-bottom or red-cyan anaglyph frames."

    def compose(self, left, right, layout):
        from .stereo import compose_pair
        return (compose_pair(left, right, layout),)


for _k, _c, _n in [("StereoBranchSampler", StereoBranchSampler, "Stereo Branch Sampler"),
                   ("StereoPairCompose", StereoPairCompose, "Stereo Pair Compose")]:
    NODE_CLASS_MAPPINGS[_k] = _c
    NODE_DISPLAY_NAME_MAPPINGS[_k] = _n



# ::
# :: ==========================================================================
# :: PACE (arXiv 2612.29356): phase-dispersion anchored cache schedules
# :: ==========================================================================

class PACECalibrate:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "sampler": ("SAMPLER",),
            "profile_name": ("STRING", {"default": "my_model", "tooltip": "Profiles are saved to output/zld_pace/<name>.json (one per model; runs accumulate). The paper calibrates each model once from 6 full runs."}),
            "kappa": ("FLOAT", {"default": 0.06, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "Structure-band cutoff: frequencies with normalised radius below this are left out (phase barely moves there). Paper: 0.06 for every model."}),
        }}

    RETURN_TYPES = ("SAMPLER",)
    FUNCTION = "get"
    CATEGORY = "ZLD/sampling/samplers"
    DESCRIPTION = ("PACE calibration (arXiv 2612.29356): wraps a sampler, runs it normally (no caching) and records how "
                   "fast the Fourier phase of the predicted clean image bends at every step. Each run adds a normalised "
                   "profile to the named file; PACE Anchors turns the profile into a cache schedule.")

    def get(self, sampler, profile_name, kappa):
        from .pace import PaceRecorder
        return (PaceRecorder(sampler, profile_name, kappa),)


class PACEAnchors:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "profile_name": ("STRING", {"default": "my_model"}),
            "steps": ("INT", {"default": 50, "min": 3, "max": 1000, "tooltip": "Sampling steps of the run the table is for."}),
            "budget": ("INT", {"default": 8, "min": 2, "max": 1000, "tooltip": "NFE budget B: how many steps run the model in full. Paper: 8 of 50 (6.25x fewer full calls)."}),
            "warmup": ("INT", {"default": 3, "min": 0, "max": 100, "tooltip": "First steps that always run (the cache operator needs them to start its forecast). Paper: {0, 1, 2} for order-1 predictors."}),
        }}

    RETURN_TYPES = ("PACE_ANCHORS", "STRING")
    RETURN_NAMES = ("pace_anchors", "report")
    FUNCTION = "make"
    CATEGORY = "ZLD/model_patches"
    DESCRIPTION = ("PACE Anchors (arXiv 2612.29356): splits the calibrated phase-dispersion profile into equal-mass "
                   "intervals and returns the steps where the model must run in full. Connect to Grouped Residual Cache "
                   "or RACE Cache (refresh rule 'pace anchors').")

    @classmethod
    def IS_CHANGED(cls, **kw):
        return float("nan")

    def make(self, profile_name, steps, budget, warmup):
        from .pace import make_anchors
        a, rep = make_anchors(profile_name, steps, budget, warmup)
        print(rep)
        return (a, rep)


for _k, _c, _n in [("PACECalibrate", PACECalibrate, "PACE Calibrate"),
                   ("PACEAnchors", PACEAnchors, "PACE Anchors")]:
    NODE_CLASS_MAPPINGS[_k] = _c
    NODE_DISPLAY_NAME_MAPPINGS[_k] = _n


# ::
# :: ==========================================================================
# :: Jacobian Energy Seed Pick (arXiv 2612.27729)
# :: ==========================================================================

class JacobianEnergySeedPick:
    @classmethod
    def INPUT_TYPES(cls):
        from .jacobian_energy import PICKS
        return {"required": {
            "guider": ("GUIDER",), "sigmas": ("SIGMAS",), "latent_image": ("LATENT",),
            "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff, "control_after_generate": True, "tooltip": "Candidates are seed, seed + 1, ... (ComfyUI's normal noise for each)."}),
            "candidates": ("INT", {"default": 8, "min": 1, "max": 256, "tooltip": "Seeds scored."}),
            "probes": ("INT", {"default": 4, "min": 1, "max": 64, "tooltip": "Random probe directions per seed. Paper: 8 (Hutchinson)."}),
            "probe_steps": ("INT", {"default": 8, "min": 1, "max": 100, "tooltip": "Euler steps of the short noise-to-image map the energy is measured on (the schedule resampled). Paper: the full 20-step map. Fewer = cheaper, rougher."}),
            "epsilon": ("FLOAT", {"default": 0.01, "min": 0.0001, "max": 1.0, "step": 0.0001, "tooltip": "Finite-difference step on the noise (per element)."}),
            "pick": (list(PICKS), {"default": PICKS[0], "tooltip": "lowest JE: smoothest region of the noise-to-image map, more typical images (paper: higher precision, fewer broken images, less diversity). highest: the most unusual."}),
        }, "optional": {
            "positive": ("CONDITIONING", {"tooltip": "With bank_name: the prompt key for the Noise Bank."}),
            "bank_name": ("STRING", {"default": "", "tooltip": "Store the picked noise in this Noise Bank (reward = -log JE). Empty = don't store."}),
        }}

    RETURN_TYPES = ("NOISE", "INT", "STRING")
    RETURN_NAMES = ("noise", "seed", "report")
    FUNCTION = "pick"
    CATEGORY = "ZLD/sampling"
    DESCRIPTION = ("Scores candidate seeds by the Jacobian Energy of the noise-to-image map (arXiv 2612.27729): how much "
                   "the image changes when the noise is nudged. Low-energy noises give more typical, less broken "
                   "images. Measured with finite-difference probes on a short Euler run; returns the chosen noise and "
                   "seed, and can store it in a Noise Bank.")

    def pick(self, guider, sigmas, latent_image, seed, candidates, probes, probe_steps, epsilon, pick,
             positive=None, bank_name=""):
        from .jacobian_energy import pick_seed, store_in_bank, _Noise
        lat = _latent_in(guider.model_patcher, latent_image)
        best, z, rows, rep = pick_seed(guider, lat, sigmas, seed, candidates, probes, probe_steps, epsilon, pick)
        if bank_name and positive is not None:
            je = dict(rows)[best]
            rep += "\n" + store_in_bank(bank_name, positive, [(best, je, z)])
        print(rep)
        return (_Noise(z, best), best, rep)


NODE_CLASS_MAPPINGS["JacobianEnergySeedPick"] = JacobianEnergySeedPick
NODE_DISPLAY_NAME_MAPPINGS["JacobianEnergySeedPick"] = "Jacobian Energy Seed Pick"


# ::
# :: ==========================================================================
# :: OptLoop (arXiv 2612.28420): loop depth / step skipping schedule for Loop Blocks
# :: ==========================================================================

class OptLoopCalibrate:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "profile_name": ("STRING", {"default": "my_model_loops", "tooltip": "Error tables and latencies go to output/zld_optloop/<name>.json; runs with the same settings accumulate (paper: 12 prompts)."}),
            "k_train": ("STRING", {"default": "1,2,3,4", "tooltip": "Loop depths the schedule may use (the largest is the full depth the calibration rolls out with). Use the Loop Blocks node's own loops as the largest."}),
            "max_skip_run": ("INT", {"default": 10, "min": 1, "max": 100, "tooltip": "R_max: longest run of skipped steps (velocity reuse) the schedule may use. Paper: 35 of 100 steps."}),
        }}

    RETURN_TYPES = ("SAMPLER",)
    FUNCTION = "get"
    CATEGORY = "ZLD/sampling/samplers"
    DESCRIPTION = ("OptLoop calibration (arXiv 2612.28420): an Euler sampler for a model patched by Loop Blocks. At every "
                   "step it runs each loop depth once, measures how far each depth's velocity is from full depth and how "
                   "far reusing an earlier step's velocity would be, and times each depth. OptLoop Schedule turns the "
                   "tables into a schedule for any latency budget.")

    def get(self, profile_name, k_train, max_skip_run):
        from .optloop import make_calibration_sampler
        return (make_calibration_sampler(profile_name, k_train, max_skip_run),)


class OptLoopSchedule:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL", {"tooltip": "The Loop Blocks model the calibration was recorded with."}),
            "profile_name": ("STRING", {"default": "my_model_loops"}),
            "latency_budget": ("FLOAT", {"default": 0.5, "min": 0.01, "max": 1.0, "step": 0.01, "tooltip": "Fraction of the full-depth run's latency to spend. Paper: step skipping wins at moderate budgets; mixed depths help at tight ones."}),
            "allow_skip": ("BOOLEAN", {"default": True, "tooltip": "Off = depth-only schedule (no velocity reuse; the paper's loop-only knapsack)."}),
        }}

    RETURN_TYPES = ("MODEL", "STRING")
    RETURN_NAMES = ("model", "report")
    FUNCTION = "apply"
    CATEGORY = "ZLD/model_patches"
    DESCRIPTION = ("OptLoop schedule (arXiv 2612.28420): the globally best static plan of loop depth per step, or skip and "
                   "reuse the last velocity, for a latency budget (exact dynamic program over the calibrated error "
                   "tables). Applied through Loop Blocks; use the same step count as the calibration.")

    @classmethod
    def IS_CHANGED(cls, **kw):
        return float("nan")

    def apply(self, model, profile_name, latency_budget, allow_skip):
        from .optloop import make_schedule, apply_schedule
        sched, rep = make_schedule(profile_name, latency_budget, allow_skip)
        print(rep)
        return (apply_schedule(model, sched), rep)


class LoopHRSampler:
    @classmethod
    def INPUT_TYPES(cls):
        from .loophr import MODES
        return {"required": {
            "noise": ("NOISE",), "guider": ("GUIDER",), "sampler": ("SAMPLER",), "sigmas": ("SIGMAS",),
            "latent_image": ("LATENT", {"tooltip": "The NATIVE-size latent (the model's comfortable resolution); the output is larger."}),
            "scales": ("STRING", {"default": "2,4", "tooltip": "Canvas size of each stage relative to the native size. Paper: 1024 -> 2048 -> 4096 from a 512 model = '2,4,8'."}),
            "mode": (list(MODES), {"default": MODES[0], "tooltip": "native windows: the model only sees native-size windows (stride 1/2, Hann blend), the paper's method. whole canvas: one call on the full canvas per step, for models that handle large sizes; the guidance still applies."}),
        }, "optional": {
            "vae": ("VAE", {"tooltip": "For the flat-region rule (the luminance Laplacian of the first stage's result). Without it the rule is off."}),
            "stage_steps": ("STRING", {"default": "", "tooltip": "Steps per stage, comma separated. Empty = paper presets 30, 15, 15..."}),
            "stage_sigma_start": ("STRING", {"default": "", "tooltip": "Noise level each stage starts from. Empty = paper presets 0.6, 0.3, 0.3 (t_start 0.4, 0.7)."}),
            "alpha0": ("STRING", {"default": "", "tooltip": "Structure guidance at the stage start (fades to 0). Empty = 0.8, 0.4, 0.4."}),
            "beta0": ("STRING", {"default": "", "tooltip": "Velocity-change alignment at the stage start (fades to 0). Empty = 0.2, 0.15, 0.15."}),
            "cutoff": ("STRING", {"default": "", "tooltip": "Low-pass cutoff at the stage start, as a fraction of the reference's Nyquist on the canvas. Empty = 0.6, 0.4, 0.3 (the paper's pixel cutoffs converted)."}),
            "cutoff_end": ("STRING", {"default": "", "tooltip": "Cutoff at the end of the stage. Empty = 0.2, 0.12, 0.08."}),
            "window_stride": ("FLOAT", {"default": 0.5, "min": 0.1, "max": 1.0, "step": 0.05, "tooltip": "Window stride as a fraction of the window (paper 0.5; 0.75 overlap shows a grid)."}),
            "flat_threshold": ("FLOAT", {"default": 0.006, "min": 0.0, "max": 0.2, "step": 0.001, "tooltip": "Flat windows (|Laplacian| below this) keep the reference in stages after the first. Paper: 0.006. 0 = off."}),
            "min_loops": ("INT", {"default": 2, "min": 1, "max": 16, "tooltip": "With a Loop Blocks model: depth of every window."}),
            "max_loops": ("INT", {"default": 4, "min": 1, "max": 16, "tooltip": "With a Loop Blocks model: depth of the windows still changing most."}),
            "q_min": ("FLOAT", {"default": 0.25, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "Share of windows at max_loops at the stage start (grows to q_max)."}),
            "q_max": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05}),
            "overlap_renoise": _OVERLAP_RENOISE,
        }}

    RETURN_TYPES = ("LATENT", "STRING")
    RETURN_NAMES = ("latent", "report")
    FUNCTION = "sample"
    CATEGORY = "ZLD/sampling"
    DESCRIPTION = ("LoopHR (arXiv 2612.09152): high resolution from a model that only works at its native size. A native "
                   "run gives a reference trajectory; each larger stage starts from it, predicts the canvas from "
                   "overlapping native windows, pulls its low frequencies to the reference of the same noise level and "
                   "aligns its velocity changes, and flat regions keep the reference. With a Loop Blocks model the "
                   "windows still changing get more loops.")

    def sample(self, noise, guider, sampler, sigmas, latent_image, scales, mode, vae=None, stage_steps="",
               stage_sigma_start="", alpha0="", beta0="", cutoff="", cutoff_end="", window_stride=0.5,
               flat_threshold=0.006, min_loops=2, max_loops=4, q_min=0.25, q_max=1.0, overlap_renoise=0.0):
        from .loophr import loophr_sample
        lat = _latent_in(guider.model_patcher, latent_image)
        nz = noise.generate_noise(dict(latent_image, samples=lat))
        out, rep = loophr_sample(guider, sampler, sigmas, nz, lat, noise.seed, scales, stage_steps, stage_sigma_start,
                                 alpha0, beta0, cutoff, cutoff_end, mode, window_stride, vae, flat_threshold,
                                 min_loops, max_loops, q_min, q_max, callback=_preview_cb(guider, sigmas),
                                 renoise_band=overlap_renoise)
        print("[ZLD][LoopHR] " + rep.replace("\n", "\n[ZLD][LoopHR] "))
        return (_latent_out(latent_image, out), rep)


for _k, _c, _n in [("OptLoopCalibrate", OptLoopCalibrate, "OptLoop Calibrate"),
                   ("OptLoopSchedule", OptLoopSchedule, "OptLoop Schedule"),
                   ("LoopHRSampler", LoopHRSampler, "LoopHR Sampler")]:
    NODE_CLASS_MAPPINGS[_k] = _c
    NODE_DISPLAY_NAME_MAPPINGS[_k] = _n


# ::
# :: ==========================================================================
# :: MICA (arXiv 2612.27995): curvature-adaptive multi-resolution sampling + entropy-routed sparse attention
# :: ==========================================================================

class MICASampler:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "noise": ("NOISE",), "guider": ("GUIDER",), "sampler": ("SAMPLER",),
            "latent_image": ("LATENT", {"tooltip": "The FULL-size latent. Generation starts at 1/2 (two stages) or 1/4 (three stages) of it and doubles at each boundary."}),
            "total_steps": ("INT", {"default": 50, "min": 2, "max": 1000, "tooltip": "N of the global shifted schedule the low stage is cut from. Paper: 50."}),
            "stage_steps": ("STRING", {"default": "39,5,6", "tooltip": "Steps per stage, low to full size. Paper: Wan 2.1 '39,5,6' (three stages), LingBot '44,6' (two)."}),
        }, "optional": {
            "profile_name": ("STRING", {"default": "", "tooltip": "Save / reuse the curvature profile as output/zld_mica/<name>.json (one per model). Empty = measure it on every run."}),
            "profile_steps": ("INT", {"default": 24, "min": 4, "max": 200, "tooltip": "Low-res Euler calls of the profiling run (only when no saved profile)."}),
        }}

    RETURN_TYPES = ("LATENT", "STRING")
    RETURN_NAMES = ("latent", "report")
    FUNCTION = "sample"
    CATEGORY = "ZLD/sampling"
    DESCRIPTION = ("MICA (arXiv 2612.27995): most steps run at 1/4 or 1/2 size, chosen by the trajectory's curvature. "
                   "The low stage ends where the clean-image drift's centre of mass says the layout has formed, the "
                   "state is carried up with variance-compensated upsampling (the noise level steps back), and the "
                   "few full-size steps are spaced for equal curvature. Flow models (Wan, LTX-2, H3, Flux, Qwen-Image, "
                   "Krea 2). Pair with MICA Sparse Attention for the full-size stage.")

    def sample(self, noise, guider, sampler, latent_image, total_steps, stage_steps, profile_name="", profile_steps=24):
        from .mica import mica_sample
        lat = _latent_in(guider.model_patcher, latent_image)
        out, rep = mica_sample(guider, sampler, noise, lat, noise.seed, total_steps, stage_steps, profile_name,
                               profile_steps)
        print("[ZLD][MICA] " + rep.replace("\n", "\n[ZLD][MICA] "))
        return (_latent_out(latent_image, out), rep)


class MICASparseAttention:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "dense_layers": ("INT", {"default": 4, "min": 0, "max": 200, "tooltip": "k: layers with the highest attention entropy (measured on the first step) keep full attention. Paper: 4."}),
            "keep_fraction": ("FLOAT", {"default": 0.1, "min": 0.01, "max": 1.0, "step": 0.01, "tooltip": "Share of key blocks each query block attends to exactly in the other layers (the rest enter through block summaries). Paper's SLA critical-block ratio: 0.1."}),
            "sample_queries": ("INT", {"default": 2048, "min": 64, "max": 65536, "tooltip": "N_q: queries sampled per layer for the entropy estimate. Paper: 2048."}),
            "min_tokens": ("INT", {"default": 4096, "min": 0, "max": 10000000, "tooltip": "Self-attention with fewer tokens stays dense."}),
            "block_size": ("INT", {"default": 128, "min": 16, "max": 1024, "step": 16}),
            "backend": (["reference", "flex", "auto"], {"default": "auto", "tooltip": "flex = FlexAttention block mask (the fast path on a GPU); reference = exact gathers (checks quality, usually not faster)."}),
        }}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "ZLD/model_patches"
    DESCRIPTION = ("MICA's entropy-aware routing (arXiv 2612.27995) with a training-free sparse operator: on the first "
                   "step the attention entropy of every layer is measured from sampled queries; the k most dispersed "
                   "layers stay dense and the rest run QUASAR block-sparse attention with recovery (the paper's SLA "
                   "needs fine-tuning). Under MICA Sampler it only runs on the full-size stage.")

    def patch(self, model, dense_layers, keep_fraction, sample_queries, min_tokens, block_size, backend):
        from .mica import patch_entropy_routed
        return (patch_entropy_routed(model, dense_layers, keep_fraction, sample_queries, block_size, min_tokens,
                                     backend),)


for _k, _c, _n in [("MICASampler", MICASampler, "MICA Sampler"),
                   ("MICASparseAttention", MICASparseAttention, "MICA Sparse Attention")]:
    NODE_CLASS_MAPPINGS[_k] = _c
    NODE_DISPLAY_NAME_MAPPINGS[_k] = _n


# :: Lead sheets for YuE 2 / ACE-Step (audio-to-lead-sheet, arXiv 2612.28192) ---------------------------

class LeadSheetFromKern:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "kern": ("STRING", {"multiline": True, "default": "", "tooltip": "A Humdrum lead sheet: one **kern melody spine, optional **cdata (Harte chords such as D:maj, B:min7) and **text (syllables: jour- / -ney, my_ for a held word). The audio-to-lead-sheet paper's output format."}),
        }, "optional": {
            "file": ("STRING", {"default": "", "tooltip": "Instead of the text box: a .krn file inside ComfyUI's input folder (relative path)."}),
            "bpm": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 400.0, "step": 0.5, "tooltip": "Tempo in quarter notes per minute. 0 = the file's *MM / !!!OMD tempo, or 120."}),
        }}

    RETURN_TYPES = ("LEAD_SHEET", "STRING")
    RETURN_NAMES = ("lead_sheet", "report")
    FUNCTION = "load"
    CATEGORY = "ZLD/audio"
    DESCRIPTION = ("Reads a lead sheet (vocal melody, chords, lyrics on the notes) in the Humdrum format of the "
                   "audio-to-lead-sheet paper (arXiv 2612.28192). Tied notes are merged, a chord in the melody "
                   "spine keeps its top note, keys with church modes map to the major or minor key with the "
                   "same signature. Feed Lead Sheet To ABC (YuE 2, ACE Music Flash) or Lead Sheet To Music "
                   "Prompt (ACE-Step 1.5, YuE 2 lyrics).")

    def load(self, kern, file="", bpm=0.0):
        from .leadsheet import parse_kern, _read_text_input
        text = _read_text_input(kern, file)
        sheet, rep = parse_kern(text, bpm=bpm if bpm > 0 else None)
        print("[ZLD][LeadSheet] " + rep)
        return (sheet, rep)


class LeadSheetFromABC:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "abc": ("STRING", {"multiline": True, "default": "", "tooltip": "An ABC score, for example from SheetSage 2 Audio to ABC (enable chords there to keep them) or YuE 2 Generate ABC."}),
            "lyrics": ("STRING", {"multiline": True, "default": "", "tooltip": "Words to put on the melody, one syllable per sung note in order. Split words with hyphens (jour-ney); a lone _ holds the last syllable over one more note; a line such as [chorus] starts a section. Empty = the score's own w: lines, if any."}),
        }, "optional": {
            "voice": ("STRING", {"default": "Vocal", "tooltip": "Which V: voice is the melody. SheetSage writes 'Vocal' and 'Ins'. Falls back to the first voice."}),
            "bpm": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 400.0, "step": 0.5, "tooltip": "0 = the score's Q: tempo, or 120."}),
        }}

    RETURN_TYPES = ("LEAD_SHEET", "STRING")
    RETURN_NAMES = ("lead_sheet", "report")
    FUNCTION = "load"
    CATEGORY = "ZLD/audio"
    DESCRIPTION = ("Builds a lead sheet from an ABC score plus lyrics: the melody voice and its chord symbols are "
                   "read, '% label' lines become sections, and the lyrics are laid one syllable per sung note. "
                   "With SheetSage 2 Audio to ABC this turns a recording and its words into a lead sheet.")

    def load(self, abc, lyrics, voice="Vocal", bpm=0.0):
        from .leadsheet import parse_abc, align_lyrics
        sheet, rep = parse_abc(abc, voice=voice or "Vocal")
        if bpm > 0:
            sheet["bpm"] = bpm
        words = lyrics if lyrics.strip() else sheet.get("abc_lyrics", "").replace(" * ", " ").replace("*", "")
        if words.strip():
            rep += "; " + align_lyrics(sheet, words)
        print("[ZLD][LeadSheet] " + rep)
        return (sheet, rep)


class LeadSheetToABC:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "lead_sheet": ("LEAD_SHEET",),
            "ins_voice": (["rests", "melody"], {"default": "rests", "tooltip": "The score's second (instrument) voice. rests = silent (a sung lead sheet); melody = doubles the vocal line."}),
            "group_bars": ("INT", {"default": 4, "min": 1, "max": 16, "tooltip": "Bars per line before the voices alternate. SheetSage 2 writes 4."}),
            "lyric_lines": ("BOOLEAN", {"default": False, "tooltip": "Add ABC w: lines with the syllables under the melody. The models' training scores have none, so this is off by default (YuE 2 and ACE take the lyrics separately)."}),
        }, "optional": {
            "title": ("STRING", {"default": "", "tooltip": "T: field. Empty = the lead sheet's title (SheetSage leaves it empty)."}),
        }}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("abc",)
    FUNCTION = "write"
    CATEGORY = "ZLD/audio"
    DESCRIPTION = ("Writes the lead sheet as ABC in the layout of ComfyUI's SheetSage 2 writer, the score format YuE 2 "
                   "Generate Music and ACE Music Flash read: Vocal + Ins voices, chord symbols on the Vocal voice, "
                   "4-bar groups, full-rest bars as Z, notes spelled and split by the same native routines.")

    def write(self, lead_sheet, ins_voice, group_bars, lyric_lines, title=""):
        from .leadsheet import to_abc
        return (to_abc(lead_sheet, ins_voice, group_bars, lyric_lines, title if title else None),)


class LeadSheetToMusicPrompt:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "lead_sheet": ("LEAD_SHEET",),
            "bpm": ("INT", {"default": 0, "min": 0, "max": 300, "tooltip": "0 = the lead sheet's tempo (or 120)."}),
            "phrase_rest": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 8.0, "step": 0.25, "tooltip": "A rest at least this long (in quarter notes) ends a lyric line. 0.5 = an eighth rest."}),
            "default_section": ("STRING", {"default": "verse", "tooltip": "Section tag put before the first line when the lead sheet has no sections. Empty = none."}),
        }, "optional": {
            "max_words": ("INT", {"default": 12, "min": 1, "max": 64, "tooltip": "Longest lyric line, in words."}),
            "tail_seconds": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 120.0, "step": 0.5, "tooltip": "Seconds added to the duration (an outro after the last bar)."}),
        }}

    RETURN_TYPES = ("STRING", "INT", "FLOAT", ["2", "3", "4", "6"],
                    [f"{root} {quality}" for quality in ["major", "minor"] for root in ["C", "C#", "Db", "D", "D#", "Eb", "E", "F", "F#", "Gb", "G", "G#", "Ab", "A", "A#", "Bb", "B"]],
                    "STRING")
    RETURN_NAMES = ("lyrics", "bpm", "duration", "timesignature", "keyscale", "report")
    FUNCTION = "fields"
    CATEGORY = "ZLD/audio"
    DESCRIPTION = ("Turns a lead sheet into the text fields of the music models: lyrics as lines with [section] tags "
                   "(YuE 2 lyrics, ACE-Step 1.5 and ACE Music Flash lyrics), and BPM, duration, time signature and "
                   "key in the values TextEncodeAceStepAudio1.5 takes (link timesignature and keyscale to its "
                   "combo inputs).")

    def fields(self, lead_sheet, bpm, phrase_rest, default_section, max_words=12, tail_seconds=0.0):
        from .leadsheet import prompt_fields
        f, rep = prompt_fields(lead_sheet, bpm, phrase_rest, default_section, tail_seconds, max_words)
        return (f["lyrics"], f["bpm"], f["duration"], f["timesignature"], f["keyscale"], rep)


for _k, _c, _n in [("LeadSheetFromKern", LeadSheetFromKern, "Lead Sheet From Kern"),
                   ("LeadSheetFromABC", LeadSheetFromABC, "Lead Sheet From ABC + Lyrics"),
                   ("LeadSheetToABC", LeadSheetToABC, "Lead Sheet To ABC (YuE / ACE)"),
                   ("LeadSheetToMusicPrompt", LeadSheetToMusicPrompt, "Lead Sheet To Music Prompt")]:
    NODE_CLASS_MAPPINGS[_k] = _c
    NODE_DISPLAY_NAME_MAPPINGS[_k] = _n


# :: Masked Token Thinning (MiniMax H3 masked edits)
from . import runlog as _rl_tt


class MaskedTokenThinning:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "background_keep": ("FLOAT", {"default": 0.25, "min": 0.0625, "max": 1.0, "step": 0.0625, "tooltip": "Share of far-background tokens that still run the middle blocks, in 1/16 steps of a fixed 4x4 dither. 1 = off. Lower = faster, more drift in the background (which a masked edit pastes back anyway)."}),
            "margin_tokens": ("INT", {"default": 1, "min": 0, "max": 32, "tooltip": "Tokens around the mask that are always kept (a token is 2x2 latent pixels, 32x32 image pixels on H3). Raise it if seams or cuffs flicker."}),
            "fade_tokens": ("INT", {"default": 5, "min": 0, "max": 32, "tooltip": "Width of the soft fall-off from full density to background_keep beyond the margin. 0 = hard edge (fewest tokens)."}),
            "temporal_radius": ("INT", {"default": 1, "min": 0, "max": 8, "tooltip": "Latent frames on each side that also protect a frame's mask (strength falls linearly). Raise for fast motion."}),
            "start_percent": ("INT", {"default": 10, "min": 0, "max": 99, "tooltip": "First thinned block, as a share of network depth. Early blocks build the layout; keep them full."}),
            "end_percent": ("INT", {"default": 90, "min": 1, "max": 100, "tooltip": "End of the thinned block range (exclusive), as a share of depth. Late blocks shape detail; keep them full."}),
            "full_first_steps": ("INT", {"default": 1, "min": 0, "max": 100, "tooltip": "Steps at the start that run every token. reuse_delta records the background's change on these, so keep at least 1 for it."}),
            "full_last_steps": ("INT", {"default": 1, "min": 0, "max": 100, "tooltip": "Steps at the end that run every token. 0 for single-step sampling."}),
            "skipped_rows": (["reuse_delta", "freeze"], {"default": "reuse_delta", "tooltip": "What a dropped token gets across the thinned blocks. freeze = its input passes through unchanged. reuse_delta = it also gets the change it received across those blocks on the last full step (keeps the background evolving; costs memory for those rows)."}),
        }, "optional": {
            "mask": ("MASK", {"tooltip": "Optional area to protect (white = keep detail). Empty = read the sampler's video denoise mask (set by your inpaint / noise-mask node). Frames: one mask, one per latent frame, or one per pixel frame in H3's 1/4/4/4/4 grouping."}),
            "invert_mask": ("BOOLEAN", {"default": False, "tooltip": "Swap protected and background areas."}),
            "fade_curve": (["cosine", "linear"], {"default": "cosine"}),
            "per_frame_mask": ("BOOLEAN", {"default": True, "tooltip": "Use each latent frame's own mask. Off = the union over the clip (protects the whole motion path, fewer savings)."}),
            "log_tag": _rl_tt.tag_input(),
        }}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "ZLD/model_patches"
    DESCRIPTION = ("Masked Token Thinning (MiniMax H3 video and image): in a masked edit, the middle blocks run every "
                   "token inside the mask (plus margin, fade and neighbouring frames) but only a dithered share of the "
                   "far background. Text, reference, condition and audio rows always run. Each kept row keeps its "
                   "own RoPE position and timestep modulation. Feed the patched model to the guider / sampler. "
                   "Idea: knoic/ComfyUI-H3-MaskAcceleration (independent implementation) plus reuse_delta for the "
                   "dropped rows and chaining with other block patches.")

    def patch(self, model, background_keep, margin_tokens, fade_tokens, temporal_radius, start_percent, end_percent,
              full_first_steps, full_last_steps, skipped_rows, mask=None, invert_mask=False, fade_curve="cosine",
              per_frame_mask=True, log_tag=""):
        from .token_thin import patch_model
        if background_keep >= 1:
            return (model,)
        return (patch_model(model, background_keep, margin_tokens, fade_tokens, fade_curve, temporal_radius,
                            per_frame_mask, start_percent, end_percent, full_first_steps, full_last_steps,
                            skipped_rows, mask, invert_mask, log_tag),)


NODE_CLASS_MAPPINGS["MaskedTokenThinning"] = MaskedTokenThinning
NODE_DISPLAY_NAME_MAPPINGS["MaskedTokenThinning"] = "Masked Token Thinning (H3)"


# :: History Attention Profile / Mask (training-free half of SPAD, MiniMax H3 continuation)
class HistoryAttentionProfile:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "profile_name": ("STRING", {"default": "h3_history", "tooltip": "Saved as output/zld_history/<name>.json when sampling ends (letters, digits, . _ -)."}),
        }, "optional": {
            "include_refs": ("BOOLEAN", {"default": False, "tooltip": "Also count reference image / audio rows as history. Off = only condition frames (keyframes, window anchors) and clean prefix frames of the target video (denoise mask 0)."}),
            "log_tag": _rl_tt.tag_input(),
        }}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "ZLD/model_patches"
    DESCRIPTION = ("History Attention Profile (SPAD analysis, MiniMax H3): while you sample a continuation or in-between "
                   "clip, measures for every block how much attention 64 evenly spaced generated rows give to the "
                   "history rows (condition frames and clean prefix frames), averaged over heads and steps. Blocks "
                   "with near-zero mass are SPAD's 'weak-temporal' layers. Run once per model / setup, then use "
                   "History Attention Mask. Output is unchanged.")

    def patch(self, model, profile_name, include_refs=False, log_tag=""):
        from .history_mask import patch_profile
        return (patch_profile(model, profile_name, include_refs, log_tag),)


class HistoryAttentionMask:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "profile_name": ("STRING", {"default": "h3_history", "tooltip": "Profile written by History Attention Profile. Ignored when layers is set."}),
            "count": ("INT", {"default": 10, "min": 0, "max": 200, "tooltip": "Mask the N blocks with the least attention on history. 0 = every block under max_mass. SPAD used 10 of 30 layers on Wan 2.1 1.3B."}),
            "max_mass": ("FLOAT", {"default": 0.05, "min": 0.0, "max": 1.0, "step": 0.005, "tooltip": "Never mask a block whose measured history mass is above this."}),
        }, "optional": {
            "layers": ("STRING", {"default": "", "tooltip": "Explicit block list instead of a profile, e.g. '1,2,3,5,8' or '20-28'. Zero-based."}),
            "include_refs": ("BOOLEAN", {"default": False, "tooltip": "Treat reference rows as history too (they are then hidden from generated rows in the masked blocks)."}),
            "log_tag": _rl_tt.tag_input(),
            "keep_recent_frames": ("INT", {"default": 0, "min": 0, "max": 64, "tooltip": "Clean latent frames right before a generated frame stay visible in the masked blocks. 0 = SPAD's setting (hide all history). 1-2 keeps the join's motion and hides only older frames."}),
        }}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "ZLD/model_patches"
    DESCRIPTION = ("History Attention Mask (SPAD static pruning, training-free use on MiniMax H3): in the chosen blocks, "
                   "generated rows stop reading the history rows (condition frames, clean prefix frames); history, "
                   "text and audio rows are untouched. Exact (no attention bias): the generated rows attend to the "
                   "remaining keys through the normal backend. Saves the history share of attention in those blocks "
                   "and, in SPAD, reduced drift on long rollouts. SPAD trains its model under this mask; H3 was not, "
                   "so pick blocks with near-zero profiled mass and compare with the unmasked run.")

    def patch(self, model, profile_name, count, max_mass, layers="", include_refs=False, log_tag="", keep_recent_frames=0):
        from .history_mask import choose_layers, patch_mask
        n = len(model.get_model_object("diffusion_model").blocks)
        chosen = choose_layers(n, profile_name, count, max_mass, layers)
        if not chosen:
            print("[HistoryMask] no blocks chosen; model unchanged")
            return (model,)
        return (patch_mask(model, chosen, include_refs, log_tag, keep_recent_frames),)


NODE_CLASS_MAPPINGS["HistoryAttentionProfile"] = HistoryAttentionProfile
NODE_DISPLAY_NAME_MAPPINGS["HistoryAttentionProfile"] = "History Attention Profile (SPAD)"
NODE_CLASS_MAPPINGS["HistoryAttentionMask"] = HistoryAttentionMask
NODE_DISPLAY_NAME_MAPPINGS["HistoryAttentionMask"] = "History Attention Mask (SPAD)"


# :: Box World Regions (Stagehand engine on the box planner: per-box LoRAs and captions for MOSS-Image / Krea 2)
class BoxWorldRegions:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL", {"tooltip": "MOSS-Image or Krea 2. LoRAs meant for the whole picture can go on it before this node."}),
            "clip": ("CLIP", {"tooltip": "Qwen3.5 9B loaded as type moss_image (MOSS) or Qwen3-VL 4B loaded as type krea2 (Krea 2)."}),
            "plan": ("BOX_PLAN", {"tooltip": "From Box World Planner. Each visible box becomes a region: its label (or caption field) is the caption, its kind and LoRAs come from the planner or from box_loras."}),
            "frame": ("INT", {"default": 0, "min": 0, "max": 100000, "tooltip": "Which frame of the plan's camera path to project the boxes from."}),
            "width": ("INT", {"default": 1024, "min": 256, "max": 4096, "step": 16}),
            "height": ("INT", {"default": 1024, "min": 256, "max": 4096, "step": 16}),
            "scene": ("STRING", {"multiline": True, "default": "", "tooltip": "The whole picture: setting, light, style. Each box adds its own caption."}),
            "negative": ("STRING", {"multiline": True, "default": "worst quality, bad anatomy, watermark, jpeg artifact"}),
            "separation": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "How strictly a box ignores the other boxes' captions. 1 keeps characters apart; lower if they should look alike or interact."}),
            "softness": ("INT", {"default": 0, "min": 0, "max": 256, "step": 16, "tooltip": "Blend LoRAs over this many pixels at box edges."}),
            "follow_bodies": ("BOOLEAN", {"default": True, "tooltip": "After scan_step steps, segment the people in the unfinished picture and move each person box's LoRAs into the body mask (needs a person YOLO segmentation model or SAM 3.1)."}),
            "scan_step": ("INT", {"default": 2, "min": 1, "max": 50}),
            "draft": ("BOOLEAN", {"default": False, "tooltip": "Render up to the first scan as a draft, then restart with the body masks from step 1 (costs scan_step extra steps)."}),
            "segmenter": (["YOLO", "SAM 3.1"],),
            "occlusion": ("BOOLEAN", {"default": True, "tooltip": "On: a box's region is its visible part (nearest face wins). Off: the whole projected box."}),
        }, "optional": {
            "box_loras": ("STRING", {"multiline": True, "default": "", "tooltip": "Per-box LoRAs, one line per box: 'box id or label: lora.safetensors:0.8, other.safetensors'. 'scene: ...' puts LoRAs on the whole picture (or outside the boxes with scene_scope outside). Wins over the planner's own box LoRAs."}),
            "only_boxes": ("STRING", {"default": "", "tooltip": "Comma-separated box ids to use; empty = every visible box."}),
            "scene_scope": (["everywhere", "outside"], {"default": "everywhere", "tooltip": "Where scene LoRAs apply."}),
            "plan_steps": ("INT", {"default": 2, "min": 0, "max": 20, "tooltip": "Krea 2: for this many first steps every token reads every caption, so the model knows who is in the picture."}),
            "placement": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "Krea 2: share of steps during which a caption can only appear inside its box. MOSS reads boxes and ignores this."}),
            "prompt_style": (["words", "bbox tags"], {"default": "words", "tooltip": "Krea 2 prompt: positions in words, or bbox tags (only for the community Krea 2 BBOX model)."}),
            "batch_size": ("INT", {"default": 1, "min": 1, "max": 64}),
        }}

    RETURN_TYPES = ("MODEL", "CONDITIONING", "CONDITIONING", "LATENT", "MASK", "STRING")
    RETURN_NAMES = ("model", "positive", "negative", "latent", "masks", "prompt")
    FUNCTION = "run"
    CATEGORY = "ZLD/conditioning"
    DESCRIPTION = ("Box World Regions: projects the box planner's boxes through its camera at one frame and turns them "
                   "into regions for MOSS-Image or Krea 2: each box gets its caption and its own LoRAs, applied only to "
                   "its tokens (one model pass for any number of boxes), boxes don't read each other's captions, and "
                   "people boxes can switch to body masks mid-render. Engine: Stagehand (Asaghon, MIT).")

    def run(self, model, clip, plan, frame, width, height, scene, negative, separation, softness, follow_bodies,
            scan_step, draft, segmenter, occlusion, box_loras="", only_boxes="", scene_scope="everywhere",
            plan_steps=2, placement=0.5, prompt_style="words", batch_size=1):
        import comfy.model_management as mm
        from .box_regions import plan_layout, prepare, build_prompt, encode
        width, height = width // 16 * 16, height // 16 * 16
        layout, ids, rep = plan_layout(plan, frame, width, height, occlusion, box_loras, scene_scope, only_boxes)
        fam, patched, masks = prepare(model, layout, width, height, separation, softness, follow_bodies, scan_step,
                                      draft, segmenter, placement if fam_is_krea(model) else 0.0,
                                      plan_steps if fam_is_krea(model) else 0)
        prompt, spans, scene_span = build_prompt(fam, layout, scene, width, height, prompt_style)
        positive = encode(clip, prompt, spans, scene_span)
        if fam.name == "moss":
            lat = torch.zeros([batch_size, 128, height // 16, width // 16], device=mm.intermediate_device())
        else:
            lat = torch.zeros([batch_size, 16, 1, height // 8, width // 8], device=mm.intermediate_device())
        print(f"[BoxRegions] frame {frame}: {len(ids)} boxes\n  " + "\n  ".join(rep))
        return (patched, positive, encode(clip, negative), {"samples": lat}, masks, prompt)


def fam_is_krea(model):
    import comfy.model_base as mb
    return hasattr(mb, "Krea2") and isinstance(model.model, mb.Krea2)


NODE_CLASS_MAPPINGS["BoxWorldRegions"] = BoxWorldRegions
NODE_DISPLAY_NAME_MAPPINGS["BoxWorldRegions"] = "Box World Regions (per-box LoRAs)"


# :: ==========================================================================
# ::
# :: Budget Cache (PRICE, arXiv 2612.33015 + HoltSeer, arXiv 2612.34558)
# :: Hold Schedule Cache (DARTCache, arXiv 2612.31063 + Fresh-or-Hold, arXiv 2612.30296)
# ::
# :: ==========================================================================

_PLAN_PROFILE_TIP = ("Name of the calibration profile (saved in output/zld_budget/). Profiles are kept apart by model class and by the exact sigma "
                     "schedule already; give a name per checkpoint or LoRA setup if you switch between them.")


class BudgetCache:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL", {"tooltip": "Any model. The cond / uncond branches share the decision of each step and keep their own output history."}),
            "full_steps": ("INT", {"default": 12, "min": 1, "max": 400, "tooltip": "Exactly this many sampling steps run the model; the rest are skipped. Steps 1, 2, 3 and the last always run, so the smallest useful value is 4. Lower = faster and further from the uncached picture."}),
            "planner": (["price", "uniform"], {"default": "price", "tooltip": "price: skips the steps where the latent has moved least relative to how much an error there would grow. Needs one uncached run per sigma schedule, which it does by itself the first time. uniform: evenly spaced skips, no calibration run."}),
            "reuse": (["output forecast (Holt)", "output hold", "block residual (PRICE)"], {"default": "output forecast (Holt)", "tooltip": "What a skipped step uses. output forecast: smoothed trend of the last three outputs (HoltSeer); skips the whole model call. output hold: the last output unchanged. block residual: PRICE's own choice, the embedder and final layer still run and only the block stack is skipped; needs a model with a plain block list."}),
        }, "optional": {
            "profile": ("STRING", {"default": "auto", "tooltip": _PLAN_PROFILE_TIP}),
            "calibration_runs": ("INT", {"default": 1, "min": 1, "max": 16, "tooltip": "Uncached runs to record before caching starts. 1 is enough to begin; more prompts give a steadier plan."}),
            "calibrate_again": ("BOOLEAN", {"default": False, "tooltip": "Ignore the saved profile and record a new one in the next run. Turn it off again afterwards."}),
            "log_tag": _log_tag_input(),
            "max_consecutive": ("INT", {"default": 0, "min": 0, "max": 20, "tooltip": "Skip cap: the most steps in a row that may be skipped. When the planner wants more, one full step is run in between, which can add steps to the budget (the console says how many). Lower = steadier, slower. 0 = no cap."}),
        }}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "ZLD/model_patches"
    DESCRIPTION = ("Skips sampling steps on an exact budget. PRICE (arXiv 2612.33015) decides which steps to skip while sampling, and HoltSeer "
                   "(arXiv 2612.34558) forecasts their output. The first run on a new schedule is uncached and doubles as the calibration; "
                   "every later run uses exactly full_steps model steps, plus any that max_consecutive adds.")

    def patch(self, model, full_steps, planner, reuse, profile="auto", calibration_runs=1, calibrate_again=False, log_tag="", max_consecutive=0):
        from .plan_cache import apply_plan_cache
        return (apply_plan_cache(model, planner, full_steps, reuse, profile, calibration_runs, calibrate_again, log_tag, "BudgetCache",
                                 max_consecutive=max_consecutive),)


NODE_CLASS_MAPPINGS["BudgetCache"] = BudgetCache
NODE_DISPLAY_NAME_MAPPINGS["BudgetCache"] = "Budget Cache (PRICE + Holt)"


class HoldScheduleCache:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "schedule": (["dart", "risk", "distributed", "localized"], {"default": "dart", "tooltip": "dart (DARTCache): full_steps model calls, placed so each interval covers an equal share of the output change. risk / distributed / localized (Fresh-or-Hold): hold only in the calmest parts of the run. risk = lowest total risk, distributed = holds spread evenly, localized = holds packed in the shortest stretch."}),
            "full_steps": ("INT", {"default": 14, "min": 2, "max": 400, "tooltip": "dart only: how many steps run the model. The first and last always run."}),
            "calm_share": (["25%", "50%", "75%"], {"default": "50%", "tooltip": "Fresh-or-Hold only: the share of the run (in ten equal parts, calmest first) where holding is allowed. Larger = faster."}),
            "max_hold": ("INT", {"default": 3, "min": 1, "max": 10, "tooltip": "Fresh-or-Hold only: most steps in a row that reuse the last output. The paper tries 2 to 5."}),
        }, "optional": {
            "share_with_inversion": ("BOOLEAN", {"default": True, "tooltip": "dart only: when the same profile also holds the reverse schedule (an inversion pass before an edit), 2 x full_steps are divided between the two passes where they help most."}),
            "profile": ("STRING", {"default": "auto", "tooltip": _PLAN_PROFILE_TIP}),
            "calibration_runs": ("INT", {"default": 1, "min": 1, "max": 16, "tooltip": "Uncached runs to record before caching starts."}),
            "calibrate_again": ("BOOLEAN", {"default": False, "tooltip": "Ignore the saved profile and record a new one in the next run. Turn it off again afterwards."}),
            "log_tag": _log_tag_input(),
        }}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "ZLD/model_patches"
    DESCRIPTION = ("Skips sampling steps on a fixed schedule planned from one uncached run; a skipped step repeats the last output. DARTCache "
                   "(arXiv 2612.31063) also divides the budget between an inversion pass and the edit that follows it. Fresh-or-Hold (arXiv "
                   "2612.30296) limits holding to the calmest parts of the run. The first run on a new schedule records the calibration by itself.")

    def patch(self, model, schedule, full_steps, calm_share, max_hold, share_with_inversion=True, profile="auto",
              calibration_runs=1, calibrate_again=False, log_tag=""):
        from .plan_cache import apply_plan_cache
        return (apply_plan_cache(model, schedule, full_steps, "output hold", profile, calibration_runs, calibrate_again, log_tag,
                                 "HoldScheduleCache", int(calm_share.rstrip("%")) / 100, max_hold, share_with_inversion),)


NODE_CLASS_MAPPINGS["HoldScheduleCache"] = HoldScheduleCache
NODE_DISPLAY_NAME_MAPPINGS["HoldScheduleCache"] = "Hold Schedule Cache (DARTCache / Fresh-or-Hold)"


# :: ==========================================================================
# ::
# :: DragAV on native MiniMax H3 (arXiv 2612.34078; code Apache-2.0)
# ::
# :: ==========================================================================

def _track_preview(tracks, width, height, radius=3):
    from .dragav import identity_colors, read_tracks, render_dots
    xy, vis = read_tracks(tracks)
    return render_dots(torch.nan_to_num(xy), vis, identity_colors(torch.arange(xy.shape[1])), width, height, radius)


_DRAG_W = ("INT", {"default": 704, "min": 32, "max": 4096, "step": 32, "tooltip": "Picture width. Match the shape of the H3 latent; Apply DragAV scales to its size (DragAV was trained at 704 x 384)."})
_DRAG_H = ("INT", {"default": 384, "min": 32, "max": 4096, "step": 32, "tooltip": "Picture height."})
_DRAG_N = ("INT", {"default": 124, "min": 5, "max": 1024, "step": 1, "tooltip": "Number of frames. H3 clips have 17 n + 5 frames; other lengths are resampled to the latent's length by Apply DragAV."})


def _drag_canvas(width, height, frames, image=None, latent=None):
    """Drawing size and length: a side that is set wins, then the H3 latent's size, then the picture's own shape."""
    w = h = 0
    if latent is not None:
        lat = latent["samples"]
        lat = lat.tensors[0] if getattr(lat, "is_nested", False) else lat
        if lat.ndim != 5 or lat.shape[1] != 24:
            raise ValueError("Drag Paths: connect a MiniMax H3 latent (or leave latent empty)")
        w, h, frames = lat.shape[4] * 16, lat.shape[3] * 16, 5 + 17 * ((lat.shape[2] - 2) // 5)
    elif image is not None:
        h, w = image.shape[1:3]
        k = min(1.0, math.sqrt(1344 * 768 / (w * h)))      # Apply DragAV scales tracks, so a large photo gains nothing
        w, h = max(32, round(w * k)), max(32, round(h * k))
    else:
        w, h = 704, 384
    if width and height:
        return width, height, frames
    if width or height:                                     # one side set: the other keeps the shape
        return (width, max(32, round(width * h / w)), frames) if width else (max(32, round(height * w / h)), height, frames)
    return w, h, frames


class DragPaths:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "drags": ("ZLD_DRAGS", {"tooltip": "Path: drag to slide a patch along a line; turn the ring around the patch to rotate it. Limb: click the joints (hip, knee, foot), press Enter, then drag a joint to pose it; the parts pivot around their joints. Both set a keyframe at the playhead of the timeline, which has one track per path or limb. Shift + click pins a point that must stay still."}),
            "width": ("INT", {"default": 0, "min": 0, "max": 4096, "step": 1, "tooltip": "Width of the drawing board. 0 = automatic: the latent's size, else the shape of the picture."}),
            "height": ("INT", {"default": 0, "min": 0, "max": 4096, "step": 1, "tooltip": "Height of the drawing board. 0 = automatic: the latent's size, else the shape of the picture."}),
            "frames": ("INT", {"default": 124, "min": 5, "max": 1024, "step": 1, "tooltip": "Number of frames. Read from the latent when one is connected. H3 clips have 17 n + 5 frames; other lengths are resampled to the latent's length by Apply DragAV."}),
            "points_per_drag": ("INT", {"default": 200, "min": 1, "max": 2000, "tooltip": "Track points inside each moving patch or limb for a 704 x 384 board; larger boards get more in proportion to their area."}),
            "hold_background": ("BOOLEAN", {"default": True, "tooltip": "Pin a grid of still points over the rest of the picture, so the camera and the background stay put. Off = everything you did not draw on is free to move."}),
            "background_spacing": ("INT", {"default": 32, "min": 8, "max": 256, "tooltip": "Distance in pixels between the still points."}),
            "timing": (["even speed", "as drawn"], {"default": "even speed", "tooltip": "even speed: constant speed along the path. as drawn: repeats the speed of your hand, including pauses."}),
            "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff, "tooltip": "Which points inside the patch are used."}),
        }, "optional": {
            "image": ("IMAGE", {"tooltip": "The first frame. It is shown behind the paths, and with width and height at 0 the board takes its shape."}),
            "object_mask": ("MASK", {"tooltip": "Limits the moving points to this mask; with several paths each masked pixel follows the path that starts nearest to it. A limb takes the masked pixels within its size."}),
            "coordinates": ("STRING", {"forceInput": True, "tooltip": "Pixel coordinates from a spline editor ([{\"x\": .., \"y\": ..}, ...], or a list of such lists). Replaces the drawn paths."}),
            "free_zone": ("FLOAT", {"default": 2.0, "min": 1.0, "max": 10.0, "step": 0.1, "tooltip": "Keeps the still background points away from the moving patch or limb, as a multiple of its size. Still points that land on the object hold it in place, so raise this when the object is much larger than the patch. Not used with object_mask."}),
            "latent": ("LATENT", {"tooltip": "The MiniMax H3 latent you sample. With width and height at 0 the board takes its exact size, and always its number of frames."}),
        }}

    RETURN_TYPES = ("TRACKS", "IMAGE")
    RETURN_NAMES = ("tracks", "preview")
    FUNCTION = "make"
    CATEGORY = "ZLD/conditioning"
    DESCRIPTION = "Draw motion paths on the first frame, or pose limbs that pivot at their joints, with keyframes on a timeline, and get point tracks. Output fits Apply DragAV and ComfyUI's own track nodes (WanMove)."

    def make(self, drags, width, height, frames, points_per_drag, hold_background, background_spacing, timing, seed,
             image=None, object_mask=None, coordinates=None, free_zone=2.0, latent=None):
        from .dragav import paths_to_tracks
        width, height, frames = _drag_canvas(width, height, frames, image, latent)
        points_per_drag = min(max(1, round(points_per_drag * max(1.0, width * height / (704 * 384)))), 5000)
        if coordinates:
            c = json.loads(coordinates)
            drags = json.dumps(c if c and isinstance(c[0], list) else [c])
        t = paths_to_tracks(drags, width, height, frames, points_per_drag, hold_background, background_spacing, object_mask, timing, seed, free_zone)
        ui = {"zld_drag_size": [width, height], "zld_drag_frames": [frames]}             # the editor shows this size, and this picture if the source node has none
        if image is not None:
            import os, uuid, folder_paths
            from PIL import Image
            im = Image.fromarray((image[0, ..., :3].clamp(0, 1) * 255).round().byte().cpu().numpy())
            im.thumbnail((1024, 1024))
            name = f"zld_drag_{uuid.uuid4().hex[:12]}.jpg"
            os.makedirs(folder_paths.get_temp_directory(), exist_ok=True)
            im.save(os.path.join(folder_paths.get_temp_directory(), name), quality=88)
            ui["zld_drag_picture"] = [name]
        return {"ui": ui, "result": (t, _track_preview(t, width, height))}


class BoxPlanTracks:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "plan": ("BOX_PLAN", {"tooltip": "From Box World Planner. Points on each box follow the box; the rest follows the camera."}),
            "width": _DRAG_W, "height": _DRAG_H, "frames": _DRAG_N,
            "spacing": ("INT", {"default": 16, "min": 4, "max": 256, "tooltip": "Distance in pixels between the points on the first frame."}),
            "far_distance": ("FLOAT", {"default": 100.0, "min": 1.0, "max": 10000.0, "step": 1.0, "tooltip": "Distance in metres given to sky and anything further away. Larger = the background moves less when the camera travels."}),
        }}

    RETURN_TYPES = ("TRACKS", "IMAGE")
    RETURN_NAMES = ("tracks", "preview")
    FUNCTION = "make"
    CATEGORY = "ZLD/conditioning"
    DESCRIPTION = ("Turns a Box World plan into point tracks: a grid of points on the first frame is attached to boxes, ground or background "
                   "in 3D and followed along the plan's object and camera motion, hidden where something passes in front.")

    def make(self, plan, width, height, frames, spacing, far_distance):
        from .dragav import plan_to_tracks
        t = plan_to_tracks(plan, width, height, frames, spacing, far_distance)
        return (t, _track_preview(t, width, height))


class LoadTracksNPZ:
    @classmethod
    def INPUT_TYPES(cls):
        import folder_paths
        d = folder_paths.get_input_directory()
        files = sorted(f for f in os.listdir(d) if f.lower().endswith(".npz")) if os.path.isdir(d) else []
        return {"required": {
            "file": (files, {"tooltip": "A .npz in ComfyUI's input folder with tracks_xy [frames, points, 2] in pixels and valid [frames, points] (the DragAV format)."}),
            "width": _DRAG_W, "height": _DRAG_H,
            "source_width": ("INT", {"default": 704, "min": 1, "max": 8192, "tooltip": "Width of the picture the file's pixel coordinates refer to."}),
            "source_height": ("INT", {"default": 384, "min": 1, "max": 8192, "tooltip": "Height of the picture the file's pixel coordinates refer to."}),
        }}

    RETURN_TYPES = ("TRACKS", "IMAGE")
    RETURN_NAMES = ("tracks", "preview")
    FUNCTION = "load"
    CATEGORY = "ZLD/conditioning"
    DESCRIPTION = "Loads point tracks saved by DragAV's tools (or any tracker that writes the same two arrays) and scales them to your picture size."

    @classmethod
    def IS_CHANGED(cls, file, **kwargs):
        import folder_paths
        p = folder_paths.get_annotated_filepath(file)
        return os.path.getmtime(p) if os.path.isfile(p) else ""

    def load(self, file, width, height, source_width, source_height):
        import folder_paths
        from .dragav import load_npz
        root = os.path.realpath(folder_paths.get_input_directory())
        p = os.path.realpath(os.path.join(root, file))
        if os.path.commonpath([root, p]) != root or not p.lower().endswith(".npz"):
            raise ValueError("Load Tracks: pick a .npz inside ComfyUI's input folder")
        t = load_npz(p, width, height, 0, (source_width, source_height))
        return (t, _track_preview(t, width, height))


class ApplyDragAV:
    @classmethod
    def INPUT_TYPES(cls):
        import folder_paths
        return {"required": {
            "model": ("MODEL", {"tooltip": "MiniMax H3. Connect other H3 patches before or after this node."}),
            "adapter": (folder_paths.get_filename_list("loras"), {"tooltip": "DragAV.safetensors (guangzhaoli/DragAV on Hugging Face), placed in models/loras. The adapter weights have their own terms of use."}),
            "vae": ("VAE", {"tooltip": "The MiniMax H3 video VAE; it encodes the dot video of the tracks."}),
            "tracks": ("TRACKS", {"tooltip": "From Drag Paths, Box Plan Tracks or Load Tracks, scaled to the latent by themselves; or ComfyUI's own track nodes, in pixels of the output size."}),
            "latent": ("LATENT", {"tooltip": "The H3 latent you sample (size and length are read from it)."}),
            "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05, "tooltip": "Strength of the adapter's LoRA part. The motion modules always run at full strength. 1.0 = as trained."}),
            "audio_guidance": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 10.0, "step": 0.1, "tooltip": "Extra push of the sound toward the drawn motion. 0 = off; any other value runs the model twice per call."}),
            "max_points": ("INT", {"default": 1500, "min": 1, "max": 20000, "tooltip": "If there are more visible tracks, a random subset of this size is used."}),
            "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff, "tooltip": "Dot colours and the random subset."}),
        }}

    RETURN_TYPES = ("MODEL", "IMAGE")
    RETURN_NAMES = ("model", "track_video")
    FUNCTION = "apply"
    CATEGORY = "ZLD/model_patches"
    DESCRIPTION = ("DragAV (arXiv 2612.34078) on native MiniMax H3: objects follow your point tracks and the sound follows the motion. Needs a "
                   "first frame (MiniMax H3 Image to Video). Runs at any size H3 accepts; trained at 704 x 384, 124 frames, 24 fps, 30 steps.")

    def apply(self, model, adapter, vae, tracks, latent, strength, audio_guidance, max_points, seed):
        import folder_paths, comfy.utils
        from .dragav import apply_dragav, prepare
        sd = comfy.utils.load_torch_file(folder_paths.get_full_path_or_raise("loras", adapter), safe_load=True)
        prep = prepare(vae, tracks, latent, 3, max_points, seed)
        m, _ = apply_dragav(model, sd, prep, strength, audio_guidance)
        return (m, prep[4])


for _k, _c, _n in (("DragPaths", DragPaths, "Drag Paths"), ("BoxPlanTracks", BoxPlanTracks, "Box Plan Tracks"),
                   ("LoadTracksNPZ", LoadTracksNPZ, "Load Tracks (.npz)"), ("ApplyDragAV", ApplyDragAV, "Apply DragAV (MiniMax H3)")):
    NODE_CLASS_MAPPINGS[_k] = _c
    NODE_DISPLAY_NAME_MAPPINGS[_k] = _n


# :: ==========================================================================
# ::
# :: Overlap Max-Renoise (MaxCD, arXiv 2612.34797) and Workspace Loop (arXiv 2612.32314)
# ::
# :: ==========================================================================

class OverlapMaxRenoise:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "band": ("FLOAT", {"default": 0.25, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "How much of the frequency range gets new noise, from the coarsest structure up. 0 = plain Euler. 0.25 = the paper. 1 = everything, which looks too smooth."}),
            "until_noise": ("FLOAT", {"default": 0.2, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "Works while the noise level is above this; the last steps are plain Euler. Paper: 0.2."}),
            "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff, "tooltip": "Seed of the new noise."}),
        }, "optional": {
            "overlap_mask": ("MASK", {"tooltip": "Where windows or tiles overlap. Leave empty with ComfyUI's Context Windows: the overlapping frames are found by themselves."}),
        }}

    RETURN_TYPES = ("SAMPLER",)
    FUNCTION = "get"
    CATEGORY = "ZLD/sampling/solvers"
    DESCRIPTION = ("Euler sampler for long videos made of overlapping windows (MaxCD, arXiv 2612.34797). Where windows overlap, the coarse part "
                   "of the noise is drawn anew every step, so the windows can agree on one structure instead of averaging two. No extra model calls.")

    def get(self, band, until_noise, seed, overlap_mask=None):
        from .maxcd import make_sampler
        return (make_sampler(band, until_noise, seed, overlap_mask),)


class WorkspaceLoop:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "passes": ("INT", {"default": 2, "min": 1, "max": 16, "tooltip": "How often the band of blocks runs. 1 = off. The paper uses 8 on a loop it trained; an untrained model drifts with many passes."}),
            "first_steps": ("FLOAT", {"default": 0.22, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "Share of the sampling steps, from the start, that loop. The plan of a video is made in the first steps."}),
            "band_start": ("FLOAT", {"default": 0.3, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "Where the band begins, as a share of the model's depth."}),
            "band_end": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "Where the band ends."}),
            "reset_end_frames": ("BOOLEAN", {"default": True, "tooltip": "Set the first and last latent frame back to their state at the start of the band before each extra pass, as in the paper; only the frames between carry the thought on. No effect on images."}),
        }, "optional": {
            "blocks": ("STRING", {"default": "auto", "tooltip": "auto uses band_start / band_end. Or give a range such as 9-14."}),
        }}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "ZLD/model_patches"
    DESCRIPTION = ("Runs the model's planning blocks more than once in the first steps (A Place to Think, arXiv 2612.32314). With an untrained loop the "
                   "paper reports a small gain on puzzle videos; treat it as an experiment for prompts where the plot or the physics goes wrong.")

    def patch(self, model, passes, first_steps, band_start, band_end, reset_end_frames, blocks="auto"):
        if passes <= 1 or first_steps <= 0:
            return (model,)
        from .workspace_loop import apply_workspace_loop
        return (apply_workspace_loop(model, passes, first_steps, band_start, band_end, blocks, reset_end_frames)[0],)


NODE_CLASS_MAPPINGS.update({"OverlapMaxRenoise": OverlapMaxRenoise, "WorkspaceLoop": WorkspaceLoop})
NODE_DISPLAY_NAME_MAPPINGS.update({"OverlapMaxRenoise": "Overlap Max-Renoise (MaxCD)", "WorkspaceLoop": "Workspace Loop"})


# :: ==========================================================================
# ::
# :: Reference Gain (FaceRoute, arXiv 2612.30379)
# ::
# :: ==========================================================================

class ReferenceGain:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL", {"tooltip": "An edit / reference model: FLUX Kontext, FLUX.2, Klein, Qwen-Image-Edit, Qwen-Image 2.1, Krea 2, Ideogram 4.6 or MiniMax H3."}),
            "gain": ("FLOAT", {"default": 1.5, "min": 0.1, "max": 10.0, "step": 0.05, "tooltip": "How much more the picture attends to the reference. 1 = unchanged. 1.5 = the paper's setting. 2.5 = stronger likeness, more copying of pose and light. Below 1 = looser use of the reference."}),
            "reference": ("INT", {"default": 0, "min": 0, "max": 32, "tooltip": "Which reference image: 0 = all, 1 = the first, 2 = the second ... Chain several nodes to give each its own gain or mask."}),
            "start_percent": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "Where in the run it begins. The paper uses the whole run."}),
            "end_percent": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "Where in the run it stops."}),
        }, "optional": {
            "reference_mask": ("MASK", {"tooltip": "Limits the gain to a part of the reference, such as a face box or a subject mask (same framing as the reference image). Less background is carried over. For a reference video, one mask per frame or a single mask for all."}),
        }}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "ZLD/model_patches"
    DESCRIPTION = ("Strengthens how much an edit model reads its reference images, for closer likeness of people and objects (FaceRoute, arXiv "
                   "2612.30379). With a face or subject mask only that part is strengthened. No training and no extra model calls.")

    def patch(self, model, gain, reference, start_percent, end_percent, reference_mask=None):
        if gain == 1.0:
            return (model,)
        from .reference_gain import apply_reference_gain
        return (apply_reference_gain(model, gain, reference, reference_mask, start_percent, end_percent)[0],)


NODE_CLASS_MAPPINGS["ReferenceGain"] = ReferenceGain
NODE_DISPLAY_NAME_MAPPINGS["ReferenceGain"] = "Reference Gain (FaceRoute)"


# :: ==========================================================================
# ::
# :: Residue-Free Edit (Dual-PAG, arXiv 2612.36471 + DriftRect's exterior damping, arXiv 2612.37181)
# :: Image Key Steering (arXiv 2612.36056)
# ::
# :: ==========================================================================

class ResidueFreeEditGuider:
    @classmethod
    def INPUT_TYPES(cls):
        F3 = {"min": 0.0, "max": 1.0, "step": 0.01}
        return {"required": {
            "model": ("MODEL", {"tooltip": "Any flow model, image or video. No reference input is needed: the source is read from its latent and caption."}),
            "positive": ("CONDITIONING", {"tooltip": "Caption of the result you want."}),
            "negative": ("CONDITIONING",),
            "source_positive": ("CONDITIONING", {"tooltip": "Caption of the source as it is. Keep both captions the same apart from the change."}),
            "cfg": ("FLOAT", {"default": 6.0, "min": 0.0, "max": 100.0, "step": 0.1, "round": 0.01, "tooltip": "CFG of the target caption. Paper: 6. Higher = stronger edit."}),
            "cfg_source": ("FLOAT", {"default": 3.0, "min": 0.0, "max": 100.0, "step": 0.1, "round": 0.01, "tooltip": "CFG of the source caption. Paper: 3."}),
            "start_percent": ("FLOAT", {"default": 0.3, **F3, "tooltip": "Share of the steps skipped at the noisy end. 0.3 = the paper's last 35 of 50 steps. Lower = larger changes of shape, less of the source kept."}),
            "remove_source": ("FLOAT", {"default": 0.6, "min": 0.0, "max": 5.0, "step": 0.05, "tooltip": "Takes the old object's structure out of the edited region. 0 = off (saves one model call per step). Paper: 0.6 for plain FlowEdit, 0.1 to 0.3 on methods that already protect the source."}),
            "build_target": ("FLOAT", {"default": 0.8, "min": 0.0, "max": 5.0, "step": 0.05, "tooltip": "Strengthens the new object's structure in the edited region. 0 = off (saves one model call per step). Paper: 0.5 to 0.8."}),
            "calm_background": ("FLOAT", {"default": 0.0, **F3, "tooltip": "Slows down changes outside the edited region in the later steps, against drifting backgrounds. 0 = off; about 0.6 is a reasonable start. Costs nothing."}),
            "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff}),
        }, "optional": {
            "source_negative": ("CONDITIONING", {"tooltip": "Negative of the source pass. Empty = the same negative."}),
            "edit_mask": ("MASK", {"tooltip": "Where the edit may happen. Empty = found from the difference between the two captions."}),
            "blocks": ("STRING", {"default": "auto", "tooltip": "Blocks whose self-attention is switched off for the comparison pass. auto = 47 to 67% of the depth, the paper's blocks 14, 16, 18, 20 of 30."}),
            "mask_threshold": ("FLOAT", {"default": 0.0, **F3, "tooltip": "0 = the correction fades smoothly with the size of the edit. Above 0 = a hard region where the edit is at least this share of its maximum."}),
            "calm_from": ("FLOAT", {"default": 0.5, **F3, "tooltip": "Share of the edit after which calm_background sets in; it then grows to full strength at the end."}),
            "region_quantile": ("FLOAT", {"default": 0.8, **F3, "tooltip": "Automatic region for calm_background: the strongest 1 - this share of the picture counts as edited. Lower for large edits."}),
            "region_grow": ("INT", {"default": 2, "min": 0, "max": 64, "tooltip": "Latent cells added around the automatic region."}),
            "region_blur": ("FLOAT", {"default": 1.5, "min": 0.0, "max": 32.0, "step": 0.1, "tooltip": "Softness of the region's edge, in latent cells."}),
        }}

    RETURN_TYPES = ("GUIDER",)
    FUNCTION = "get_guider"
    CATEGORY = "ZLD/sampling/guiders"
    DESCRIPTION = ("Edits a picture or video by its captions, without inversion, and clears the leftovers of the old object (Dual-PAG, arXiv "
                   "2612.36471); optionally keeps the background from drifting (the exterior damping of DriftRect, arXiv 2612.37181). Runs its own "
                   "loop: connect the source latent as latent_image; the sampler input is not used.")

    def get_guider(self, model, positive, negative, source_positive, cfg, cfg_source, start_percent, remove_source, build_target,
                   calm_background, seed, source_negative=None, edit_mask=None, blocks="auto", mask_threshold=0.0, calm_from=0.5,
                   region_quantile=0.8, region_grow=2, region_blur=1.5):
        from .residue_edit import ResidueFreeEditGuider as Impl
        g = Impl(model, cfg_source, start_percent, remove_source, build_target, blocks, mask_threshold, calm_background, calm_from,
                 region_quantile, region_grow, region_blur, seed)
        conds = {"positive": positive, "negative": negative, "source_positive": source_positive}
        if source_negative is not None:
            conds["source_negative"] = source_negative
        g.inner_set_conds(conds)
        g.set_cfg(cfg)
        g.edit_mask = edit_mask
        return (g,)


class ImageKeySteering:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "clip": ("CLIP", {"tooltip": "A text encoder that reads pictures (the Qwen-VL encoders of Qwen-Image-Edit, Qwen-Image 2.1, MiniMax H3, Krea 2 and others)."}),
            "strength": ("FLOAT", {"default": 1.2, "min": 0.0, "max": 5.0, "step": 0.05, "tooltip": "How strongly attention follows what is particular about your picture. 1 = unchanged. The paper uses about 1.1 to 1.3."}),
            "layer_start": ("FLOAT", {"default": 0.75, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "First layer, as a share of the encoder's depth. Only deep layers should be changed: 0.75 = the paper's layer 21 of 28."}),
            "layer_end": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "Last layer, as a share of the depth."}),
        }, "optional": {
            "calibration_images": ("IMAGE", {"tooltip": "A batch of unrelated pictures (16 to 32 varied photos are plenty) that show the encoder what all pictures have in common. Strongly recommended. Without them each picture is compared with its own average, which is not the paper's method."}),
        }}

    RETURN_TYPES = ("CLIP",)
    FUNCTION = "patch"
    CATEGORY = "ZLD/conditioning"
    DESCRIPTION = ("Makes a vision-language text encoder pay closer attention to what is specific about your reference picture (Image Key Steering, "
                   "arXiv 2612.36056). Tested by its authors on picture questions, not on image editing; the effect is subtle.")

    def patch(self, clip, strength, layer_start, layer_end, calibration_images=None):
        if strength == 1.0:
            return (clip,)
        from .image_key_steering import apply_steering
        return (apply_steering(clip, strength, layer_start, layer_end, calibration_images)[0],)


NODE_CLASS_MAPPINGS.update({"ResidueFreeEditGuider": ResidueFreeEditGuider, "ImageKeySteering": ImageKeySteering})
NODE_DISPLAY_NAME_MAPPINGS.update({"ResidueFreeEditGuider": "Residue-Free Edit Guider (Dual-PAG)", "ImageKeySteering": "Image Key Steering"})


class BoxWorldWriteBackRequest:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "plan": ("BOX_PLAN", {"tooltip": "The box world the clip was made from."}),
            "images": ("IMAGE", {"tooltip": "The generated clip, all frames."}),
            "frames_to_show": ("INT", {"default": 4, "min": 1, "max": 16, "tooltip": "Frames handed to the vision model, evenly spaced. 1 = only the last frame."}),
            "max_new_boxes": ("INT", {"default": 6, "min": 1, "max": 32, "tooltip": "Most objects the model may add."}),
            "mark_known": ("BOOLEAN", {"default": True, "tooltip": "Outline the boxes that are already in the plan, so the model does not list them again."}),
            "focus": ("STRING", {"default": "", "multiline": True, "tooltip": "Optional: what to look for, e.g. 'the buildings on the left'."}),
        }}

    RETURN_TYPES = ("STRING", "IMAGE")
    RETURN_NAMES = ("prompt", "frames")
    FUNCTION = "run"
    CATEGORY = "ZLD/retrieval"
    DESCRIPTION = ("First half of the box world's write-back memory: asks a vision-language model which objects the generated clip shows that the "
                   "plan does not have yet. Connect prompt and frames to ComfyUI's Generate Text node, and its answer to Box World Write-Back Apply.")

    def run(self, plan, images, frames_to_show, max_new_boxes, mark_known, focus):
        from .world_memory import build_request
        return build_request(plan, images, frames_to_show, max_new_boxes, mark_known, focus)


class BoxWorldWriteBackApply:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "plan": ("BOX_PLAN", {"tooltip": "The same plan the request was made from."}),
            "reply": ("STRING", {"multiline": True, "default": "", "tooltip": "The vision model's answer. Text around the JSON is ignored."}),
            "max_new_boxes": ("INT", {"default": 6, "min": 1, "max": 32}),
            "max_overlap": ("FLOAT", {"default": 0.5, "min": 0.05, "max": 1.0, "step": 0.05, "tooltip": "A new box that shares more than this with an existing one counts as already known and is skipped."}),
        }, "optional": {
            "next_plan": ("BOX_PLAN", {"tooltip": "The plan for the next clip (its camera path). All remembered boxes are put into it; moving boxes carry on from where they stopped."}),
        }}

    RETURN_TYPES = ("BOX_PLAN", "STRING", "STRING")
    RETURN_NAMES = ("plan", "report", "scene_json")
    FUNCTION = "run"
    OUTPUT_NODE = True
    CATEGORY = "ZLD/retrieval"
    DESCRIPTION = ("Second half of the box world's write-back memory (after Code as Memory, arXiv 2612.36366): places the objects a vision model "
                   "found in 3D, checks each, and adds them to the plan. Boxes you already have are never changed.")

    def run(self, plan, reply, max_new_boxes, max_overlap, next_plan=None):
        from .world_memory import apply_reply
        out, report = apply_reply(plan, reply, max_new_boxes, max_overlap, next_plan)
        return {"ui": {"text": [report]}, "result": (out, report, json.dumps(out))}


NODE_CLASS_MAPPINGS.update({"BoxWorldWriteBackRequest": BoxWorldWriteBackRequest, "BoxWorldWriteBackApply": BoxWorldWriteBackApply})
NODE_DISPLAY_NAME_MAPPINGS.update({"BoxWorldWriteBackRequest": "Box World Write-Back Request", "BoxWorldWriteBackApply": "Box World Write-Back Apply"})


class SimilarityGuidedInpaintSampler:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "matches": ("INT", {"default": 15, "min": 1, "max": 64, "tooltip": "How many similar places guide the gap. 15 = the paper's best setting: only their coarse rhythm is followed, early on. 1 = follow the single best place closely; then use match_weight 0.3."}),
            "match_weight": ("FLOAT", {"default": 0.1, "min": 0.0, "max": 5.0, "step": 0.01, "tooltip": "Pull toward the matches. The paper uses 0.1 with 15 matches, 0.3 with one. 0 = plain posterior sampling."}),
            "known_weight": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 5.0, "step": 0.01, "tooltip": "How hard the known part steers the gap through the model. Not used in the fast mode or on models that hold the known part themselves (MiniMax H3, LTX-2)."}),
            "context": ("INT", {"default": 25, "min": 1, "max": 512, "tooltip": "How far around the gap places are compared, in latent steps. 25 = one second of ACE-Step 1.5 audio, the paper's value. For video or pictures try 4 to 16."}),
            "mode": (["through the model (paper)", "fast (no gradients)"], {"default": "through the model (paper)", "tooltip": "through the model: as in the paper; needs roughly the memory of training, fine for music models. fast: the matches pull the result directly and the known part is held as in normal inpainting; for video and large image models."}),
            "order": (["2 (paper)", "1"], {"default": "2 (paper)", "tooltip": "2 calls the model twice per step and is more accurate."}),
        }, "optional": {
            "source": ("LATENT", {"tooltip": "Optional second place to look for matches: another take, another part of the song, another picture. Same model's latent."}),
            "stop_at": ("FLOAT", {"default": 0.333, "min": 0.0, "max": 1.0, "step": 0.001, "tooltip": "With several matches: their pull ends below this noise level so that the model finishes the detail alone. 0.333 = the paper's sigma of 0.5."}),
            "detail_cutoff": ("FLOAT", {"default": 0.064, "min": 0.001, "max": 0.75, "step": 0.001, "tooltip": "With several matches: only changes slower than this are compared, in cycles per latent step. 0.064 = the paper's 1.6 Hz at 25 steps a second."}),
            "churn": ("FLOAT", {"default": 10.0, "min": 0.0, "max": 100.0, "step": 0.5, "tooltip": "Fresh noise added along the way (S_churn). 0 = none."}),
            "limit": ("BOOLEAN", {"default": True, "tooltip": "Never correct by more than the mismatch itself. Needed with fewer than about 100 steps. Off = the paper's exact rule."}),
        }}

    RETURN_TYPES = ("SAMPLER",)
    FUNCTION = "get"
    CATEGORY = "ZLD/sampling/samplers"
    DESCRIPTION = ("Fills long gaps by listening to (or looking at) similar places in the same recording, video or picture, after SimDPS (ISMIR "
                   "2026). Training-free. Give the latent a mask first (Similarity Gap for audio, Set Latent Noise Mask otherwise).")

    def get(self, matches, match_weight, known_weight, context, mode, order, source=None, stop_at=0.333, detail_cutoff=0.064, churn=10.0,
            limit=True):
        from .similarity_inpaint import make_sampler
        return (make_sampler(matches, match_weight, known_weight, stop_at, context, detail_cutoff, not mode.startswith("fast"),
                             order.startswith("2"), churn, limit, source),)


class SimilarityGap:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "latent": ("LATENT", {"tooltip": "The recording, encoded. It may already carry a mask."}),
            "gap_start": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 36000.0, "step": 0.01, "tooltip": "Start of the part to replace, in seconds."}),
            "gap_end": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 36000.0, "step": 0.01, "tooltip": "End of the part to replace, in seconds. 0 = use the mask the latent already has."}),
            "steps_per_second": ("FLOAT", {"default": 25.0, "min": 0.1, "max": 1000.0, "step": 0.01, "tooltip": "Latent steps per second: 25 for ACE-Step 1.5 audio."}),
            "track": (["audio", "video"], {"default": "audio", "tooltip": "Which part of an audio-video latent gets the gap. The other part is kept."}),
            "context": ("INT", {"default": 25, "min": 1, "max": 512, "tooltip": "How far around the gap places are compared, in latent steps."}),
        }, "optional": {
            "source": ("LATENT", {"tooltip": "Optional second place to look for the match."}),
        }}

    RETURN_TYPES = ("LATENT", "LATENT", "STRING")
    RETURN_NAMES = ("masked", "copied", "report")
    FUNCTION = "run"
    CATEGORY = "ZLD/latent"
    DESCRIPTION = ("Marks a gap in time on a latent (masked), and also fills it with a plain copy of the most similar place (copied). When the "
                   "copy already sounds right you need no sampling at all.")

    def run(self, latent, gap_start, gap_end, steps_per_second, track, context, source=None):
        from .similarity_inpaint import fill, set_gap
        masked = set_gap(latent, gap_start, gap_end, steps_per_second, track) if gap_end > 0 else latent
        copied, report = fill(masked, 1, context, source)
        print(f"[ZLD][SimilarityInpaint] {report}")
        return (masked, copied, report)


NODE_CLASS_MAPPINGS.update({"SimilarityGuidedInpaintSampler": SimilarityGuidedInpaintSampler, "SimilarityGap": SimilarityGap})
NODE_DISPLAY_NAME_MAPPINGS.update({"SimilarityGuidedInpaintSampler": "Similarity-Guided Inpaint Sampler", "SimilarityGap": "Similarity Gap"})


class DonorView:
    @classmethod
    def INPUT_TYPES(cls):
        F3 = {"min": 0.0, "max": 1.0, "step": 0.01}
        return {"required": {
            "model": ("MODEL", {"tooltip": "A model that takes reference pictures (or reference videos on MiniMax H3)."}),
            "source_reference": ("INT", {"default": 1, "min": 1, "max": 16, "tooltip": "Which reference is the original you re-shoot, in the order they were attached."}),
            "donor_reference": ("INT", {"default": 2, "min": 1, "max": 16, "tooltip": "Which reference is the view you already made. Only what the original does not show is taken from it."}),
            "layer": ("FLOAT", {"default": 0.62, **F3, "tooltip": "Where the model is asked what the original shows, as a share of its depth. The paper picked it per model: 0.60 to 0.64 on two models, 0.93 on a third."}),
            "min_separation": ("FLOAT", {"default": 2.0, "min": 0.0, "max": 20.0, "step": 0.1, "tooltip": "Single pictures only: how clearly 'shown' and 'not shown' must differ before anything is taken from the donor (Ashman's D). Lower = the donor is used more often. Videos compare each frame with the first one instead."}),
            "start_percent": ("FLOAT", {"default": 0.0, **F3}),
            "end_percent": ("FLOAT", {"default": 1.0, **F3}),
        }}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "ZLD/model_patches"
    DESCRIPTION = ("Keeps several views of one scene consistent (Camsistency, arXiv 2612.37715): attach the original and an earlier view as "
                   "references; parts of the new view that the original cannot explain follow the earlier view, everything else the original.")

    def patch(self, model, source_reference, donor_reference, layer, min_separation, start_percent, end_percent):
        from .donor_view import apply_donor_view
        return (apply_donor_view(model, source_reference, donor_reference, layer, start_percent, end_percent, min_separation)[0],)


NODE_CLASS_MAPPINGS["DonorView"] = DonorView
NODE_DISPLAY_NAME_MAPPINGS["DonorView"] = "Donor View (Camsistency)"


class PanoramaGuider:
    @classmethod
    def INPUT_TYPES(cls):
        from .sphere_splint import RIGS
        return {"required": {
            "model": ("MODEL", {"tooltip": "A text-to-image or text-to-video flow model: FLUX, Klein, Qwen-Image, Krea 2, Wan and similar."}),
            "positive": ("CONDITIONING", {"tooltip": "What you see looking straight ahead, all around the horizon."}),
            "cfg": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 30.0, "step": 0.1}),
            "rig": (list(RIGS), {"tooltip": "The flat views that cover the sphere. More, narrower views give more detail and less distortion."}),
            "freeze_level": ("FLOAT", {"default": 0.6, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "The cameras turn a little after every step above this noise level, which hides the borders between views, then stop so that fine detail survives. Paper: FLUX.1 0.60, Wan 2.2 0.80, FLUX.2 0.88."}),
            "views_at_once": ("INT", {"default": 1, "min": 1, "max": 22, "tooltip": "Views sent to the model together. Higher is faster when memory allows."}),
        }, "optional": {
            "negative": ("CONDITIONING", {"tooltip": "Needed when cfg is above 1."}),
            "upper": ("CONDITIONING", {"tooltip": "What the views tilted upwards show, e.g. 'treetops against a night sky'. Empty = the main prompt."}),
            "lower": ("CONDITIONING", {"tooltip": "What the views tilted downwards show, e.g. 'forest floor seen from above'."}),
            "zenith": ("CONDITIONING", {"tooltip": "Straight up. Empty = the upper prompt."}),
            "nadir": ("CONDITIONING", {"tooltip": "Straight down. Empty = the lower prompt."}),
            "field_of_view": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 120.0, "step": 1.0, "tooltip": "Field of view of each view's shorter side, in degrees. 0 = the rig's own."}),
            "turn": ("FLOAT", {"default": 10.0, "min": 0.0, "max": 45.0, "step": 0.5, "tooltip": "How far the cameras turn after a step, in degrees."}),
            "noise_cells": ("FLOAT", {"default": 16.0, "min": 6.0, "max": 128.0, "step": 1.0, "tooltip": "Noise cells per latent pixel. More makes the noise that overlapping views share agree better, for more memory. Lower it for video."}),
        }}

    RETURN_TYPES = ("GUIDER", "ZLD_PANORAMA")
    RETURN_NAMES = ("guider", "panorama")
    FUNCTION = "get_guider"
    CATEGORY = "ZLD/sampling/guiders"
    DESCRIPTION = ("Makes a full 360 x 180 degree panorama, picture or video, with an ordinary model (SphereSplint, arXiv 2612.30847). The empty latent "
                   "sets the size of one view. Runs its own loop: the sampler input is not used. Finish with Panorama Decode.")

    def get_guider(self, model, positive, cfg, rig, freeze_level, views_at_once, negative=None, upper=None, lower=None, zenith=None,
                   nadir=None, field_of_view=0.0, turn=10.0, noise_cells=16.0):
        from .sphere_splint import PanoramaGuider as Impl, Rig
        r = Rig(rig, field_of_view, turn, 3.0 if turn > 0 else 0.0)
        g = Impl(model, r, freeze_level, noise_cells, views_at_once)
        conds = {"positive": positive, "negative": negative, "upper": upper, "lower": lower, "zenith": zenith, "nadir": nadir}
        g.inner_set_conds({k: v for k, v in conds.items() if v is not None})
        g.set_cfg(cfg)
        return (g, r)


class PanoramaDecode:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "samples": ("LATENT", {"tooltip": "The views sampled with Panorama Guider."}),
            "vae": ("VAE",),
            "panorama": ("ZLD_PANORAMA", {"tooltip": "From Panorama Guider."}),
            "width": ("INT", {"default": 4096, "min": 256, "max": 16384, "step": 32, "tooltip": "Width of the panorama; it is half as high."}),
        }}

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "decode"
    CATEGORY = "ZLD/latent"
    DESCRIPTION = "Decodes the views of Panorama Guider and blends them into one equirectangular (360 x 180 degree) picture or video."

    def decode(self, samples, vae, panorama, width):
        from .sphere_splint import decode
        return (decode(vae, samples, panorama, width),)


NODE_CLASS_MAPPINGS.update({"PanoramaGuider": PanoramaGuider, "PanoramaDecode": PanoramaDecode})
NODE_DISPLAY_NAME_MAPPINGS.update({"PanoramaGuider": "Panorama Guider (SphereSplint)", "PanoramaDecode": "Panorama Decode"})


class SPADESparseAttention:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL", {"tooltip": "Video models with long token sequences: Wan, MiniMax H3, LTX-2, large images."}),
            "sparsity": ("FLOAT", {"default": 0.9, "min": 0.0, "max": 0.99, "step": 0.01, "tooltip": "Share of the video's token pairs that are not computed exactly. The paper goes to 0.95 to 0.97 on 10-second Wan 2.1 clips; stay lower for short clips, which have fewer blocks to choose from."}),
            "dense_first_percent": ("FLOAT", {"default": 0.2, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "Steps at the start that run in full. Paper: the first 4 of 20."}),
            "dense_layers": ("STRING", {"default": "0", "tooltip": "Layers that always run in full, e.g. 0 or 0,1,38-39. Paper: the first one."}),
            "tiles": ("BOOLEAN", {"default": False, "tooltip": "Group tokens into 4 x 4 x 4 space-time tiles before cutting blocks, instead of runs along a row. Not in the paper; compare with probe_every."}),
            "check": ("BOOLEAN", {"default": False, "tooltip": "Compare 64 random tokens of every call with the exact answer. A call that is too far off gets twice the blocks, up to three times, then runs in full. About 5% extra time in the paper's own kernel."}),
            "backend": (["auto", "reference", "flex"], {"default": "auto", "tooltip": "flex = torch FlexAttention, the path that can be faster. reference = correct everywhere but usually slower than full attention. auto = flex on CUDA, reference elsewhere."}),
            "min_tokens": ("INT", {"default": 4096, "min": 16, "max": 1 << 22, "tooltip": "Shorter sequences run in full."}),
        }, "optional": {
            "block": ("INT", {"default": 64, "min": 16, "max": 1024, "step": 16, "tooltip": "Tokens per block. Paper: 64."}),
            "anchor": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05, "tooltip": "Where the skipped blocks are summarised: 1 = at the head's average query (SPADE), 0 = plain averages (as in QUASAR and Sol-Attn)."}),
            "tolerance": ("FLOAT", {"default": 0.4, "min": 0.01, "max": 2.0, "step": 0.01, "tooltip": "check: relative error above which a token counts as failed."}),
            "max_failing": ("FLOAT", {"default": 0.2, "min": 0.08, "max": 1.0, "step": 0.01, "tooltip": "check: accepted share of failed tokens. With 64 probes nothing below 0.07 can ever pass."}),
            "probe_every": ("INT", {"default": 0, "min": 0, "max": 100000, "tooltip": "Every n-th sparse call, measure the error on 256 tokens and print it at the end of the run. 0 = off."}),
            "log_tag": _log_tag_input(),
            "timing": ("BOOLEAN", {"default": False, "tooltip": "Measure the time spent in attention."}),
            "chunk_mb": ("INT", {"default": 512, "min": 16, "max": 65536, "tooltip": "reference backend: memory per chunk."}),
            "blockfit": ("BOOLEAN", {"default": False, "tooltip": "BlockFit: on every sparse call, compute a few spread-out queries in full and adjust each head's block summaries to them, keeping the change only where the error on those queries drops. Works with any backend."}),
        }}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "ZLD/model_patches"
    DESCRIPTION = ("SPADE sparse attention (arXiv 2612.33740): every row computes the same number of key blocks exactly and reads the skipped ones "
                   "through summaries weighted toward what the head is looking for. No training; an optional check catches calls that go wrong.")

    def patch(self, model, sparsity, dense_first_percent, dense_layers, tiles, check, backend, min_tokens, block=64, anchor=1.0,
              tolerance=0.4, max_failing=0.2, probe_every=0, log_tag="", timing=False, chunk_mb=512,
              blockfit=False):
        from .spade import patch_spade
        return (patch_spade(model, sparsity=sparsity, block=block, anchor=anchor, tiles=tiles, check=check, tolerance=tolerance,
                            max_failing=max_failing, min_tokens=min_tokens, dense_first=dense_first_percent, dense_layers=dense_layers,
                            backend=backend, chunk_mb=chunk_mb, probe_every=probe_every, log_tag=log_tag, timing=timing,
                            blockfit=blockfit)[0],)


NODE_CLASS_MAPPINGS["SPADESparseAttention"] = SPADESparseAttention
NODE_DISPLAY_NAME_MAPPINGS["SPADESparseAttention"] = "SPADE Sparse Attention"


# :: Sparse attention, round three: spatial cells with paired stand-ins (TES), a measured budget per head (Astra) ::::::
def _sparse_common(log=True):
    return {
        "probe_every": ("INT", {"default": 0, "min": 0, "max": 100000, "tooltip": "Every n-th sparse call, measure the error on 256 tokens and print it at the end of the run. 0 = off."}),
        "log_tag": _log_tag_input(),
        "timing": ("BOOLEAN", {"default": False, "tooltip": "Measure the time spent in attention."}),
        "chunk_mb": ("INT", {"default": 1024, "min": 16, "max": 65536, "tooltip": "Memory per chunk of queries. Larger is faster until the card is full."}),
    }


class TESSparseAttention:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL", {"tooltip": "Video models with long token sequences: Wan, MiniMax H3, LTX-2, large images."}),
            "density": ("FLOAT", {"default": 0.2, "min": 0.01, "max": 1.0, "step": 0.01, "tooltip": "Share of the video tokens every group of queries reads exactly. The rest is read through two stand-ins per cell. Paper: 0.2 on Wan 2.1 and MiniMax H3. Lower is faster and less faithful."}),
            "dense_first_percent": ("FLOAT", {"default": 0.18, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "Steps at the start that run in full. Paper: the first 9 of 50."}),
            "dense_layers": ("STRING", {"default": "0", "tooltip": "Layers that always run in full, e.g. 0 or 0,1,38-39. Paper: the first one."}),
            "refresh_every": ("INT", {"default": 0, "min": 0, "max": 1000, "tooltip": "Steps the chosen tokens are kept before they are picked again. 0 = 40% of the sparse steps, close to the paper. 1 = pick on every step: slower, closer to full attention."}),
            "head_budget": ("BOOLEAN", {"default": False, "tooltip": "Measure on the last full step how much each head gains from exact tokens and spread the same total accordingly (the Astra-Attn idea). Needs dense_first_percent above 0. Not in the TES paper."}),
            "min_tokens": ("INT", {"default": 4096, "min": 16, "max": 1 << 22, "tooltip": "Shorter sequences run in full."}),
        }, "optional": {
            "stand_ins": (["pairs", "means"], {"default": "pairs", "tooltip": "pairs = two tokens per cell that follow what the query prefers (the paper). means = one average per cell, for comparison."}),
            "candidates": ("FLOAT", {"default": 3.0, "min": 1.0, "max": 16.0, "step": 0.5, "tooltip": "How many times more tokens are looked at one by one than are kept. Paper: 3. 1 = no second look, faster and clearly worse in the paper."}),
            "group": ("INT", {"default": 128, "min": 16, "max": 1024, "step": 16, "tooltip": "Queries that share one choice of tokens. Paper: 128."}),
            "cell": ("STRING", {"default": "auto", "tooltip": "Size of a cell as frames x height x width in tokens. auto = 2x4x8, and 1x8x8 on MiniMax H3 and images."}),
            "index_gb": ("FLOAT", {"default": 8.0, "min": 0.0, "max": 512.0, "step": 0.5, "tooltip": "System memory for remembered choices. Layers that don't fit pick again on every step."}),
            **_sparse_common(),
        }}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "ZLD/model_patches"
    DESCRIPTION = ("TES sparse attention (arXiv 2612.39026): groups of neighbouring queries read the most useful fifth of the video tokens exactly and everything else "
                   "through two stand-in tokens per small space-time cell. The choice is kept for several steps. No training.")

    def patch(self, model, density, dense_first_percent, dense_layers, refresh_every, head_budget, min_tokens, stand_ins="pairs",
              candidates=3.0, group=128, cell="auto", index_gb=8.0, probe_every=0, log_tag="", timing=False, chunk_mb=1024):
        from .tes_attn import patch_tes
        return (patch_tes(model, density=density, dense_first=dense_first_percent, dense_layers=dense_layers, refresh_every=refresh_every,
                          head_budget=head_budget, min_tokens=min_tokens, stand_ins=stand_ins, candidates=candidates, group=group, cell=cell,
                          index_gb=index_gb, probe_every=probe_every, log_tag=log_tag, timing=timing, chunk_mb=chunk_mb)[0],)


class AstraSparseAttention:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL", {"tooltip": "Video models with long token sequences: Wan, MiniMax H3, LTX-2, large images."}),
            "sparsity": ("FLOAT", {"default": 0.85, "min": 0.0, "max": 0.99, "step": 0.01, "tooltip": "Share of the video's token pairs that are not computed exactly, averaged over all heads. Paper: 0.85 to 0.9."}),
            "dense_first_percent": ("FLOAT", {"default": 0.2, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "Steps at the start that run in full. The last of them is also the step the heads are measured on; at 0 nothing is measured and every head gets the same share. Paper: 0.2."}),
            "dense_layers": ("STRING", {"default": "0", "tooltip": "Layers that always run in full, e.g. 0 or 0,1,38-39. Paper: the first one."}),
            "tiles": ("BOOLEAN", {"default": True, "tooltip": "Cut blocks from 4 x 4 x 4 space-time tiles instead of runs along a row, as the paper's analysis does."}),
            "backend": (["auto", "reference", "flex"], {"default": "auto", "tooltip": "flex = torch FlexAttention, the path that can be faster. reference = correct everywhere but usually slower than full attention. auto = flex on CUDA, reference elsewhere."}),
            "min_tokens": ("INT", {"default": 4096, "min": 16, "max": 1 << 22, "tooltip": "Shorter sequences run in full."}),
        }, "optional": {
            "routing": ("BOOLEAN", {"default": True, "tooltip": "Prefer blocks whose average would be wrong (their keys spread along the query), not only blocks with much attention. Off = attention only."}),
            "block": ("INT", {"default": 64, "min": 16, "max": 1024, "step": 16, "tooltip": "Tokens per block. Paper: 64."}),
            **_sparse_common(),
            "blockfit": ("BOOLEAN", {"default": False, "tooltip": "BlockFit: on every sparse call, compute a few spread-out queries in full and adjust each head's block summaries to them, keeping the change only where the error on those queries drops. Works with any backend."}),
        }}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "ZLD/model_patches"
    DESCRIPTION = ("Astra sparse attention (arXiv 2612.40216): measures on this very run how many exact blocks each attention head needs, then spends one budget "
                   "where it removes the most error. No training and no saved calibration.")

    def patch(self, model, sparsity, dense_first_percent, dense_layers, tiles, backend, min_tokens, routing=True, block=64,
              probe_every=0, log_tag="", timing=False, chunk_mb=1024, blockfit=False):
        from .astra_attn import patch_astra
        return (patch_astra(model, sparsity=sparsity, dense_first=dense_first_percent, dense_layers=dense_layers, tiles=tiles, backend=backend,
                            min_tokens=min_tokens, routing=routing, block=block, probe_every=probe_every, log_tag=log_tag, timing=timing,
                            chunk_mb=chunk_mb, blockfit=blockfit)[0],)


NODE_CLASS_MAPPINGS.update({"TESSparseAttention": TESSparseAttention, "AstraSparseAttention": AstraSparseAttention})
NODE_DISPLAY_NAME_MAPPINGS.update({"TESSparseAttention": "TES Sparse Attention", "AstraSparseAttention": "Astra Sparse Attention (Head Budget)"})


# :: Few-step sampling: structured kicks, driver swap, velocity-variation steps, ENCORE, memory anchor :::::::::::::::::::
class FastDriverSampler:
    @classmethod
    def INPUT_TYPES(cls):
        from .fast_driver import BACKBONES, DRIVERS, MODES
        return {"required": {
            "mode": (list(MODES), {"default": MODES[0], "tooltip": "kick (FDS): a deterministic sampler with small structured kicks in the middle of the run. SDE: noise on every step, for flow models. SDE + pair correction: the same, with one extra model call at the start that fixes the washed-out look of SDE steps on distilled or rectified flow models."}),
            "backbone": (list(BACKBONES), {"default": BACKBONES[0], "tooltip": "The deterministic step under the kicks. Not used by the SDE modes."}),
            "driver": (list(DRIVERS), {"default": DRIVERS[0], "tooltip": "Where the kicks come from. The paper shuffles draws from the Lorenz attractor, which never throws outliers. Gaussian is the usual noise, for comparison."}),
            "cap": ("FLOAT", {"default": 0.06, "min": 0.0, "max": 0.5, "step": 0.005, "tooltip": "Largest kick as a share of the latent's own size; falls to half of this over the window. Paper: 0.02 to 0.09. 0 = plain backbone."}),
            "window_start": ("FLOAT", {"default": 0.3, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "Share of the steps after which kicks begin. Paper: 0.3."}),
            "window_end": ("FLOAT", {"default": 0.7, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "Share of the steps after which kicks stop. Paper: 0.7."}),
        }, "optional": {
            "strength": ("FLOAT", {"default": 0.3, "min": 0.0, "max": 5.0, "step": 0.01, "tooltip": "Size of the kick before the cap (tau in the paper, 0.3). It also shrinks with the noise level."}),
            "eta": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05, "tooltip": "SDE modes: how much noise is put back per step. 0 = deterministic."}),
            "driver_seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff, "tooltip": "0 = follow the seed of the run."}),
            "log_tag": _log_tag_input(),
        }}

    RETURN_TYPES = ("SAMPLER",)
    FUNCTION = "get"
    CATEGORY = "ZLD/sampling/solvers"
    DESCRIPTION = ("Fast-Driver Sampling (arXiv 2612.41046): small bounded kicks in the middle of a short run bring back detail that few-step deterministic "
                   "sampling loses. No extra model calls. Also has SDE steps with the pair correction for distilled flow models (PAIRADD, arXiv 2612.40989).")

    def get(self, mode, backbone, driver, cap, window_start, window_end, strength=0.3, eta=1.0, driver_seed=0, log_tag=""):
        from .fast_driver import make_sampler
        return (make_sampler(mode, backbone, driver, cap, strength, window_start, window_end, eta, driver_seed, log_tag),)


class StructuredNoiseDriver:
    @classmethod
    def INPUT_TYPES(cls):
        from .fast_driver import DRIVERS
        return {"required": {
            "sampler": ("SAMPLER", {"tooltip": "A sampler that adds noise while it runs: euler_ancestral, dpmpp_2s_ancestral, dpmpp_sde, dpmpp_2m_sde, dpmpp_3m_sde, lcm, ..."}),
            "driver": (list(DRIVERS), {"default": DRIVERS[0], "tooltip": "What the sampler draws its noise from. Lorenz draws are bounded: no outliers. Gaussian leaves the statistics as they were."}),
        }, "optional": {
            "driver_seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff, "tooltip": "0 = follow the seed of the run."}),
        }}

    RETURN_TYPES = ("SAMPLER",)
    FUNCTION = "get"
    CATEGORY = "ZLD/sampling/samplers"
    DESCRIPTION = ("Swaps the noise that an ancestral or SDE sampler adds on each step for bounded, structured draws from the Lorenz attractor (the driver of "
                   "Fast-Driver Sampling, arXiv 2612.41046). Deterministic samplers add no noise and stay as they are.")

    def get(self, sampler, driver, driver_seed=0):
        from .fast_driver import drive
        return (drive(sampler, driver, driver_seed),)


class VelocityVariationProbe:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "profile": ("STRING", {"default": "my_model", "tooltip": "Name to save under (output/zld_velocity). Use one name per model and resolution."}),
            "start_over": ("BOOLEAN", {"default": False, "tooltip": "Off: this run is averaged with the ones already saved. On: earlier runs are dropped."}),
        }}

    RETURN_TYPES = ("SAMPLER",)
    FUNCTION = "get"
    CATEGORY = "ZLD/sampling/solvers"
    DESCRIPTION = ("An Euler sampler that records how fast the model's velocity changes along the run. Do one run with 30 to 100 steps, then let Velocity "
                   "Variation Scheduler place the steps of your short runs. The picture it makes is a normal Euler result.")

    def get(self, profile, start_over):
        from .velocity_variation import make_probe
        return (make_probe(profile, start_over),)


class VelocityVariationScheduler:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "profile": ("STRING", {"default": "my_model", "tooltip": "The name given to Velocity Variation Probe."}),
            "steps": ("INT", {"tooltip": "Number of steps in the short run.", "default": 8, "min": 1, "max": 1000}),
            "alpha": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 2.0, "step": 0.05, "tooltip": "How strongly steps gather where the velocity changes fast. 0.5 = the value that balances Euler's error. 0 = evenly spaced sigmas."}),
        }, "optional": {
            "start_sigma": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1000.0, "step": 0.01, "tooltip": "0 = where the recorded run started. Lower it for image to image."}),
            "end_sigma": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1000.0, "step": 0.01, "tooltip": "0 = finish the picture."}),
            "after": ("*", {"tooltip": "Optional: connect anything from the probe's run (its latent, say) so that it runs first."}),
        }}

    RETURN_TYPES = ("SIGMAS", "IMAGE")
    RETURN_NAMES = ("sigmas", "plot")
    FUNCTION = "get"
    CATEGORY = "ZLD/sampling"
    DESCRIPTION = ("Places the steps of a short run where the model's velocity changes fastest, from a profile saved by Velocity Variation Probe. "
                   "For flow-matching models with first-order samplers.")

    @classmethod
    def VALIDATE_INPUTS(cls, input_types):
        return True

    @classmethod
    def IS_CHANGED(cls, profile, **kw):
        import os
        from .velocity_variation import _safe, folder
        p = os.path.join(folder(), _safe(profile) + ".json")
        return os.path.getmtime(p) if os.path.exists(p) else 0.0

    def get(self, profile, steps, alpha, start_sigma=0.0, end_sigma=0.0, after=None):
        from .velocity_variation import load, plot, schedule
        p = load(profile)
        s = schedule(p, steps, alpha, start_sigma or None, end_sigma)
        return (s, plot(p, s))


class ENCORECalibrate:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "guider": ("GUIDER", {"tooltip": "The guider of your normal run."}),
            "sampler": ("SAMPLER", {"tooltip": "The sampler of your normal run. The correction only fits the sampler and step count it was measured with."}),
            "sigmas": ("SIGMAS", {"tooltip": "The short schedule you want to improve."}),
            "target_sigmas": ("SIGMAS", {"tooltip": "The same schedule type with many steps. The paper uses 64."}),
            "latent": ("LATENT", {"tooltip": "Empty latent of the size you use."}),
            "name": ("STRING", {"default": "my_model_8_steps", "tooltip": "Name to save under (output/zld_encore)."}),
            "pairs": ("INT", {"default": 2, "min": 1, "max": 256, "tooltip": "How many seeds to run, each once short and once long. More is steadier. Run it with several prompts and start_over off to cover more ground."}),
            "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff, "control_after_generate": True}),
            "start_over": ("BOOLEAN", {"default": True, "tooltip": "On: forget earlier pairs with this name. Off: add to them."}),
        }, "optional": {
            "vae": ("VAE", {"tooltip": "With clip_vision: compare decoded pictures instead of latent statistics, closer to the paper."}),
            "clip_vision": ("CLIP_VISION", {"tooltip": "With a VAE: compare the runs by CLIP vision features of the decoded frames, closer to the paper, instead of latent statistics."}),
        }}

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("name", "report")
    FUNCTION = "run"
    OUTPUT_NODE = True
    CATEGORY = "ZLD/sampling"
    DESCRIPTION = ("Measures what a short run is missing compared with a long one from the same noise, for ENCORE Sampler. Done once per model, sampler and step "
                   "count; costs a few full runs.")

    def run(self, guider, sampler, sigmas, target_sigmas, latent, name, pairs, seed, start_over, vae=None, clip_vision=None):
        from .encore import calibrate
        rep = calibrate(guider, sampler, sigmas, target_sigmas, latent, name, pairs, seed, start_over, vae, clip_vision)
        return {"ui": {"text": [rep]}, "result": (name, rep)}


class ENCORESampler:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "sampler": ("SAMPLER", {"tooltip": "The same sampler that was calibrated."}),
            "name": ("STRING", {"default": "my_model_8_steps", "tooltip": "The calibration to use. Connect ENCORE Calibrate's name output, or type a saved name."}),
            "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05, "tooltip": "1 = the full correction, 0 = off."}),
        }}

    RETURN_TYPES = ("SAMPLER",)
    FUNCTION = "get"
    CATEGORY = "ZLD/sampling/samplers"
    DESCRIPTION = ("ENCORE: corrects the last latent of a few-step run toward what a many-step run would give, from the run's own clean estimates. No extra model "
                   "calls. Needs one ENCORE Calibrate run per model, sampler and step count.")

    @classmethod
    def IS_CHANGED(cls, name="", **kw):
        import os
        from .encore import folder
        p = os.path.join(folder(name), "encore.json") if name else ""
        return os.path.getmtime(p) if p and os.path.exists(p) else 0.0

    def get(self, sampler, name, strength):
        from .encore import Encore, load
        r = load(name)
        return (Encore(sampler, r["gamma"], r["a"], strength, r["steps"], name),)


class MemoryAnchorCanvas:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "sampler": ("SAMPLER",),
            "canvas": ("LATENT", {"tooltip": "Earlier pictures of the place, moved into the new camera view and encoded with this model's VAE. From Box World Surface Memory, SurfShot Reproject or World Memory Panorama."}),
            "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "How much of the canvas replaces the latent on the first step. The paper does not state its value."}),
            "until_sigma": ("FLOAT", {"default": 0.952, "min": 0.0, "max": 0.999, "step": 0.001, "tooltip": "The canvas fades out down to this noise level and is gone below it. Paper: 0.952. Few-step schedules may have only one step above it; lower it for a firmer hold, at the risk of copying the canvas's mistakes."}),
        }, "optional": {
            "coverage": ("MASK", {"tooltip": "Which pixels of the canvas are real (white). Without it the whole canvas is used."}),
            "min_cover": ("FLOAT", {"default": 0.95, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "A latent cell takes part when at least this share of its pixels is covered."}),
            "fade": ("FLOAT", {"default": 1.0, "min": 0.1, "max": 8.0, "step": 0.1, "tooltip": "Shape of the fade: 1 = straight, higher = drops faster."}),
            "canvas_noise": (["fresh", "same as run"], {"default": "fresh", "tooltip": "Noise put on the canvas at each step. fresh = new noise (the paper). same as run = the run's own starting noise, steadier with deterministic samplers."}),
        }}

    RETURN_TYPES = ("SAMPLER",)
    FUNCTION = "get"
    CATEGORY = "ZLD/sampling/samplers"
    DESCRIPTION = ("Memory anchor (MemAnchor, arXiv 2612.40151): on the first, noisiest steps the latent is pulled toward earlier pictures of the same place, so a "
                   "revisited spot looks like it did before. No training, no extra model calls.")

    def get(self, sampler, canvas, strength, until_sigma, coverage=None, min_cover=0.95, fade=1.0, canvas_noise="fresh"):
        from .memory_anchor import MemoryAnchor
        return (MemoryAnchor(sampler, canvas, coverage, strength, until_sigma, fade, min_cover, canvas_noise),)


NODE_CLASS_MAPPINGS.update({"FastDriverSampler": FastDriverSampler, "StructuredNoiseDriver": StructuredNoiseDriver,
                            "VelocityVariationProbe": VelocityVariationProbe, "VelocityVariationScheduler": VelocityVariationScheduler,
                            "ENCORECalibrate": ENCORECalibrate, "ENCORESampler": ENCORESampler, "MemoryAnchorCanvas": MemoryAnchorCanvas})
NODE_DISPLAY_NAME_MAPPINGS.update({"FastDriverSampler": "Fast-Driver Sampler", "StructuredNoiseDriver": "Structured Noise Driver",
                                   "VelocityVariationProbe": "Velocity Variation Probe", "VelocityVariationScheduler": "Velocity Variation Scheduler",
                                   "ENCORECalibrate": "ENCORE Calibrate", "ENCORESampler": "ENCORE Sampler", "MemoryAnchorCanvas": "Memory Anchor Canvas"})


# :: Box world memory and camera positions: surface memory (WorldGPT), WorldVerse scene export, pose ranks ::::::::::::::::
class BoxWorldSurfaceMemory:
    @classmethod
    def INPUT_TYPES(cls):
        from .surface_memory import PICK
        return {"required": {
            "images": ("IMAGE", {"tooltip": "The clip you already have, all frames."}),
            "history_plan": ("BOX_PLAN", {"tooltip": "The box world and camera path that clip was made from."}),
            "next_plan": ("BOX_PLAN", {"tooltip": "The same box world with the next camera path. Boxes are matched by their name, so moved boxes keep their look."}),
            "pick": (list(PICK), {"default": PICK[0], "tooltip": "earliest = the first frame that showed a surface decides its look for good, so errors don't pile up. best view = the frame that showed it largest and most head-on."}),
            "fill": (["box render", "smooth", "grey"], {"default": "box render", "tooltip": "What goes where nothing is remembered. box render = plain white boxes (the paper). smooth = a soft continuation, kinder to the VAE at the edges. grey = flat."}),
        }, "optional": {
            "earlier_canvas": ("IMAGE", {"tooltip": "Canvas of another Surface Memory node, made from an even earlier clip for the same next plan. It wins where it covers."}),
            "earlier_coverage": ("MASK", {"tooltip": "The coverage that belongs to earlier_canvas."}),
            "depth_tolerance": ("FLOAT", {"default": 0.02, "min": 0.0, "max": 0.5, "step": 0.005, "tooltip": "How far apart the two views may place a point and still call it the same one, as a share of its distance."}),
            "max_angle": ("FLOAT", {"default": 80.0, "min": 10.0, "max": 90.0, "step": 1.0, "tooltip": "Surfaces seen more sideways than this are not remembered: there is too little picture on them."}),
            "max_views": ("INT", {"default": 24, "min": 1, "max": 1000, "tooltip": "Frames of the clip that are searched, evenly spaced. More is slower and covers more."}),
            "ground": ("BOOLEAN", {"default": True, "tooltip": "Remember the ground too."}),
        }}

    RETURN_TYPES = ("IMAGE", "MASK", "STRING")
    RETURN_NAMES = ("canvas", "coverage", "report")
    FUNCTION = "run"
    CATEGORY = "ZLD/retrieval"
    DESCRIPTION = ("Appearance memory for box worlds (WorldGPT, arXiv 2612.41293): moves what an earlier clip showed onto the next camera path, surface by "
                   "surface. Encode the canvas with your video VAE and give it to Memory Anchor Canvas together with the coverage.")

    def run(self, images, history_plan, next_plan, pick, fill, earlier_canvas=None, earlier_coverage=None, depth_tolerance=0.02,
            max_angle=80.0, max_views=24, ground=True):
        import comfy.model_management as mm
        import comfy.utils
        from .surface_memory import recall
        W, H = int(next_plan.get("width", 832)), int(next_plan.get("height", 480))
        bar = comfy.utils.ProgressBar(int(next_plan.get("frames", 85)))
        c, m, src = recall(images, history_plan, next_plan, W, H, pick, depth_tolerance, max_angle, max_views, ground, fill,
                           earlier_canvas, earlier_coverage, mm.get_torch_device(), lambda i, n: bar.update_absolute(i, n))
        per = m.mean((1, 2))
        used = torch.unique(src[src >= 0]).tolist()
        rep = (f"{c.shape[0]} frames {W}x{H}: {100 * float(per.mean()):.0f}% remembered on average (first frame {100 * float(per[0]):.0f}%, last "
               f"{100 * float(per[-1]):.0f}%), taken from {len(used)} frame(s) of the clip")
        print(f"[ZLD][SurfaceMemory] {rep}")
        return (c, m, rep)


class BoxWorldToWorldVerse:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "plan": ("BOX_PLAN", {"tooltip": "The box world and its camera path. The first camera must be the view of first_frame."}),
            "first_frame": ("IMAGE", {"tooltip": "A picture of the scene from the plan's first camera, at the plan's size."}),
            "prompt": ("STRING", {"tooltip": "The scene description, saved with the scene.", "multiline": True, "default": ""}),
            "name": ("STRING", {"default": "box_world", "tooltip": "Folder name under output/worldverse_scenes. A number is added if it exists."}),
            "guide": ("BOOLEAN", {"default": True, "tooltip": "Also write the boxes as the 3D guide (colour, depth, opacity). Off = cameras and pictures only."}),
        }, "optional": {
            "colors": ("IMAGE", {"tooltip": "Real colours for the guide, one picture per plan frame: the canvas of Box World Surface Memory. Without it the guide shows the plain box colours, which WorldVerse was not trained on."}),
            "coverage": ("MASK", {"tooltip": "Coverage that belongs to colors. Uncovered pixels are left out of the guide."}),
            "keep_colors": ("BOOLEAN", {"default": False, "tooltip": "Mark covered pixels as must-keep. WorldVerse's own default is off: imperfect colours are then repaired instead of copied."}),
            "references": ("IMAGE", {"tooltip": "More pictures of the scene at the plan's size, taken from the plan's camera at reference_frames."}),
            "reference_frames": ("STRING", {"default": "", "tooltip": "Plan frame of each reference picture, e.g. 40, 80."}),
            "scale": ("FLOAT", {"default": 5.0, "min": 0.001, "max": 10000.0, "step": 0.1, "tooltip": "Camera positions are divided by this. 5 = WorldVerse's value for scenes in metres."}),
        }}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("scene_folder",)
    FUNCTION = "run"
    OUTPUT_NODE = True
    CATEGORY = "ZLD/utils"
    DESCRIPTION = ("Writes a box world as a scene folder for Tencent's WorldVerse, which runs in ComfyUI through the Comfyui-WorldVerse-T8 pack. Give the folder "
                   "path to that pack's scene loader.")

    def run(self, plan, first_frame, prompt, name, guide, colors=None, coverage=None, keep_colors=False, references=None, reference_frames="", scale=5.0):
        import os

        import folder_paths
        from .worldverse_bridge import write_scene
        W, H = int(plan.get("width", 832)), int(plan.get("height", 480))
        if tuple(first_frame.shape[1:3]) != (H, W):
            raise ValueError(f"[ZLD][WorldVerse] first_frame is {first_frame.shape[2]}x{first_frame.shape[1]}, the plan is {W}x{H}. Resize the picture or the plan.")
        fr = [int(v) for v in reference_frames.replace(";", ",").split(",") if v.strip()]
        if references is not None and len(fr) != references.shape[0]:
            raise ValueError(f"[ZLD][WorldVerse] {references.shape[0]} references but {len(fr)} reference_frames.")
        d = write_scene(os.path.join(folder_paths.get_output_directory(), "worldverse_scenes"), name, plan, first_frame[0], prompt, colors, coverage,
                        references, fr, scale, guide, keep_colors)
        return {"ui": {"text": [d]}, "result": (d,)}


class PoseRankPositions:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL", {"tooltip": "Wan family or MiniMax H3."}),
            "blend": ("FLOAT", {"default": 0.2, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "How far each frame's position in time is replaced by where its camera stands. 0 = off. 1 = the paper's trained setting, which an untrained model is not ready for."}),
            "start_percent": ("FLOAT", {"tooltip": "Where in the run it begins. 0 = from the first step.", "default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01}),
            "end_percent": ("FLOAT", {"default": 0.4, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "Only the early steps, where the layout is decided."}),
        }, "optional": {
            "plan": ("BOX_PLAN", {"tooltip": "Camera path from Box World Planner."}),
            "path": ("SURFSHOT_PATH", {"tooltip": "Or a camera path from SurfShot Camera Path. Needs frames."}),
            "da3_geometry": ("DA3_GEOMETRY", {"tooltip": "Or measured cameras of a reference video (Depth Anything 3 multi-view, GenMap)."}),
            "frames": ("INT", {"default": 81, "min": 2, "max": 100000, "tooltip": "Length of the clip in pictures, for path."}),
            "tolerance": ("FLOAT", {"default": 0.00001, "min": 0.0, "max": 1.0, "step": 0.00001, "round": False, "tooltip": "Poses closer than this count as the same (positions are scaled so that the farthest is 1). Paper: 0.00001. Try 0.02 with measured cameras, which never return to the exact spot."}),
        }}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "ZLD/model_patches"
    DESCRIPTION = ("Experiment after WorldVerse's RankRoPE (arXiv 2612.39578): frames whose cameras stand in the same place get closer positions in time, so a "
                   "camera that comes back looks back at its first visit. WorldVerse is trained for this; here it is a gentle nudge on an untrained model.")

    def patch(self, model, blend, start_percent, end_percent, plan=None, path=None, da3_geometry=None, frames=81, tolerance=1e-5):
        from .pose_rank import patch
        if blend <= 0:
            return (model,)
        if plan is not None:
            from .worldverse_bridge import cameras
            c2w = torch.from_numpy(cameras(plan, 832, 480)[0])
        elif path is not None:
            from .surfshot import resolve_path
            c2w = resolve_path(int(frames), path)["motion"]
        elif da3_geometry is not None:
            from .surfshot import parse_geometry
            h, w = da3_geometry["depth"].shape[-2:]
            c2w = torch.linalg.inv(parse_geometry(da3_geometry, h, w)[2])
        else:
            raise ValueError("[ZLD][PoseRank] connect a plan, a path or da3_geometry.")
        return (patch(model, c2w, blend, start_percent, end_percent, tolerance)[0],)


NODE_CLASS_MAPPINGS.update({"BoxWorldSurfaceMemory": BoxWorldSurfaceMemory, "BoxWorldToWorldVerse": BoxWorldToWorldVerse, "PoseRankPositions": PoseRankPositions})
NODE_DISPLAY_NAME_MAPPINGS.update({"BoxWorldSurfaceMemory": "Box World Surface Memory", "BoxWorldToWorldVerse": "Box World to WorldVerse Scene",
                                   "PoseRankPositions": "Pose Rank Positions"})


# :: Anchor Frame Bridge: hold the middle of a clip with a frame from a backwards draft ::::::::::::::::::::::::::::::::::::
class AnchorFramePick:
    @classmethod
    def INPUT_TYPES(cls):
        from .anchor_frames import MODES
        return {"required": {
            "draft": ("IMAGE", {"tooltip": "A quick draft of the clip, in the order it was made. For 'first and last frame' and 'last frame only', make it backwards: last frame as the start, first frame (if any) as the end, prompt told in reverse. It may stop at about a third of the steps; decode the sampler's denoised_output."}),
            "mode": (list(MODES), {"default": MODES[0], "tooltip": "Which frames you were given. With both ends the anchor is borrowed from the backwards draft, where it is still close to its start (the paper). With one end it is the last steady frame before the draft breaks, with its colours pulled back to the given frame."}),
            "anchors": ("INT", {"default": 1, "min": 1, "max": 5, "tooltip": "Paper: 1 for clips of about 5 seconds, 2 or 3 for 10 seconds. More ties the motion down."}),
        }, "optional": {
            "clip_vision": ("CLIP_VISION", {"tooltip": "Judge frames by CLIP vision features instead of edges and contrast. Closer to the paper's LPIPS measure of what people notice."}),
            "margin": ("FLOAT", {"default": 0.1, "min": 0.01, "max": 0.45, "step": 0.01, "tooltip": "Share of the clip at each end where no break is looked for. Not in the paper."}),
            "match_colors": ("BOOLEAN", {"default": True, "tooltip": "One given frame only: pull the anchor's brightness and colours back to it."}),
            "final_length": ("INT", {"default": 0, "min": 0, "max": 100000, "tooltip": "Length of the final clip if it differs from the draft. 0 = the same."}),
        }}

    RETURN_TYPES = ("IMAGE", "STRING", "INT", "IMAGE")
    RETURN_NAMES = ("anchors", "frames", "first_frame_number", "plot")
    FUNCTION = "run"
    CATEGORY = "ZLD/conditioning"
    DESCRIPTION = ("Anchor Frame Bridge (arXiv 2612.38254), step one: finds where a draft falls apart and picks the frame that can hold that spot in the final run. "
                   "Connect anchors and frames to Anchor Frame Conditioning.")

    def run(self, draft, mode, anchors, clip_vision=None, margin=0.1, match_colors=True, final_length=0):
        from .anchor_frames import pick, plot
        a, at, q, marks = pick(draft, mode, anchors, margin, clip_vision, match_colors, final_length)
        print("[ZLD][AnchorFrames] " + "; ".join(f"break at draft frame {b}, draft frame {s} goes to frame {p}" for p, (s, b) in zip(at, marks)))
        return (a, ", ".join(map(str, at)), at[0], plot(q, marks))


class AnchorFrameConditioning:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "positive": ("CONDITIONING",),
            "negative": ("CONDITIONING",),
            "vae": ("VAE", {"tooltip": "The video VAE of the model."}),
            "latent": ("LATENT", {"tooltip": "The empty video latent. Wan image-to-video and first-last-frame models, MiniMax H3 and LTX-2 are told apart by it."}),
            "frames": ("STRING", {"default": "", "tooltip": "Frame number of each anchor picture, e.g. 41 or 28, 56. From Anchor Frame Pick. Negative numbers count from the end."}),
        }, "optional": {
            "anchors": ("IMAGE", {"tooltip": "The pictures to pin."}),
            "start_image": ("IMAGE", {"tooltip": "First frame, if the clip has one."}),
            "end_image": ("IMAGE", {"tooltip": "Last frame, if the clip has one."}),
            "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "LTX only: how firmly the pictures are held."}),
        }}

    RETURN_TYPES = ("CONDITIONING", "CONDITIONING", "LATENT", "STRING")
    RETURN_NAMES = ("positive", "negative", "latent", "report")
    FUNCTION = "run"
    CATEGORY = "ZLD/conditioning"
    DESCRIPTION = ("Pins pictures at any frame of a video: first, last and in between. Uses each model's own way of doing it (Wan's concat image, the guides of "
                   "MiniMax H3 and LTX-2). Wan has no such node of its own for frames in the middle.")

    def run(self, positive, negative, vae, latent, frames, anchors=None, start_image=None, end_image=None, strength=1.0):
        from .anchor_frames import condition
        p, n, l, at, kind = condition(positive, negative, vae, latent, start_image, end_image, anchors, frames, strength)
        rep = f"{kind}: anchors at frame " + (", ".join(map(str, at)) or "none")
        print(f"[ZLD][AnchorFrames] {rep}")
        return (p, n, l, rep)


NODE_CLASS_MAPPINGS.update({"AnchorFramePick": AnchorFramePick, "AnchorFrameConditioning": AnchorFrameConditioning})
NODE_DISPLAY_NAME_MAPPINGS.update({"AnchorFramePick": "Anchor Frame Pick", "AnchorFrameConditioning": "Anchor Frame Conditioning"})


# :: World memory: one panorama for a turning camera (WorldShop), a ledger of the story's world (EverMem) :::::::::::::::::
def _camera_rotations(n, plan, path, images, fov):
    """Rotations per picture, camera-to-world, y down, relative to the first; the field of view; where they came from."""
    from .pano_memory import measure_yaw, rot
    if plan is not None:
        from .jit_world import parse_plan, plan_camera
        p = parse_plan(plan)
        F_ = int(p["frames"])
        cams = [plan_camera(p, i * (F_ - 1) / max(1, n - 1)) for i in range(n)]
        return [rot(c["yaw"] - cams[0]["yaw"], c["pitch"]) for c in cams], float(cams[0]["fov"]), "box world plan"
    if path is not None:
        from .surfshot import resolve_path
        return list(resolve_path(n, path)["motion"][:, :3, :3].float()), fov, "camera path"
    if images is None:
        raise ValueError("[ZLD][PanoMemory] connect a plan or a path.")
    y = measure_yaw(images, fov)
    return [rot(v) for v in y], fov, f"measured, {y[-1]:+.1f} degrees from first to last frame, widest {max(y) - min(y):.1f}"


class WorldMemoryPanorama:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "images": ("IMAGE", {"tooltip": "Frames of a camera that turns without walking far. Things close by smear if it moves."}),
            "fov": ("FLOAT", {"default": 60.0, "min": 10.0, "max": 150.0, "step": 0.5, "tooltip": "Horizontal field of view of the frames in degrees. A connected plan brings its own."}),
            "width": ("INT", {"default": 2880, "min": 512, "max": 16384, "step": 32, "tooltip": "Width of the full circle in pixels; only the part that was seen is handed out. Paper: 2880."}),
        }, "optional": {
            "plan": ("BOX_PLAN", {"tooltip": "Camera turns from the box world the clip was made from."}),
            "path": ("SURFSHOT_PATH", {"tooltip": "Or camera turns from SurfShot Camera Path. With neither, the turns are measured in the pictures (left and right only)."}),
        }}

    RETURN_TYPES = ("IMAGE", "MASK", "PANO_MEMORY", "STRING")
    RETURN_NAMES = ("panorama", "seen", "memory", "report")
    FUNCTION = "run"
    CATEGORY = "ZLD/retrieval"
    DESCRIPTION = ("Merges everything a turning camera saw into one picture (WorldShop, arXiv 2612.41455). Edit it once with any image model, then World Memory "
                   "Write-Back puts the change into every frame, so it is still there when the camera comes back.")

    def run(self, images, fov, width, plan=None, path=None):
        import comfy.model_management as mm
        from .pano_memory import make
        Rs, f, how = _camera_rotations(images.shape[0], plan, path, images, fov)
        p, m, mem = make(images, Rs, f, int(width), mm.get_torch_device())
        rep = f"{len(Rs)} frames, turns: {how}; panorama part {p.shape[1]}x{p.shape[0]}, {100 * float(m.mean()):.0f}% of it seen"
        print(f"[ZLD][PanoMemory] {rep}")
        return (p[None], m[None], mem, rep)


class WorldMemoryWriteBack:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "memory": ("PANO_MEMORY", {"tooltip": "From World Memory Panorama."}),
            "edited": ("IMAGE", {"tooltip": "The panorama after your edit. Another size is fine as long as nothing was cropped."}),
            "area": (["what changed", "everything seen"], {"default": "what changed", "tooltip": "what changed = only pixels the edit really touched are written back. everything seen = for a new style, weather or time of day."}),
            "threshold": ("FLOAT", {"default": 0.06, "min": 0.0, "max": 1.0, "step": 0.005, "tooltip": "How different a pixel must be to count as changed. Raise it if the image model shifts the whole picture a little. Not given in the paper."}),
            "grow": ("INT", {"default": 12, "min": 0, "max": 256, "tooltip": "Widen the changed area by this many panorama pixels, to forgive small misalignment."}),
            "soften": ("INT", {"default": 8, "min": 0, "max": 256, "tooltip": "Soft edge in panorama pixels."}),
        }, "optional": {
            "region": ("MASK", {"tooltip": "Your own mask on the panorama, used instead of the measured change. Best for removals: paint over the whole old object and its shadow."}),
            "vae": ("VAE", {"tooltip": "With latent: also write the edit into the latent the frames were decoded from."}),
            "latent": ("LATENT", {"tooltip": "Only latent frames the edit touches are changed, by the difference between the encodings. The rest stays exactly as it was."}),
        }}

    RETURN_TYPES = ("IMAGE", "MASK", "LATENT", "MASK")
    RETURN_NAMES = ("images", "changed", "latent", "panorama_mask")
    FUNCTION = "run"
    CATEGORY = "ZLD/retrieval"
    DESCRIPTION = ("Second half of the panorama memory (WorldShop, arXiv 2612.41455): projects one edited panorama back into every frame, and into the latent, so "
                   "that whatever continues the clip remembers the edit from all sides.")

    def run(self, memory, edited, area, threshold, grow, soften, region=None, vae=None, latent=None):
        import comfy.model_management as mm
        from .pano_memory import update_latent, write_back
        out, a, m = write_back(memory, edited[0], region[0] if region is not None else None, area == "everything seen", threshold, grow, soften, mm.get_torch_device())
        line = f"[ZLD][PanoMemory] {int((a.amax((1, 2)) > 0.01).sum())} of {len(out)} frames changed"
        if latent is not None and vae is not None:
            latent, hit = update_latent(latent, vae, memory["frames"].cpu(), out, a)
            line += f", {len(hit)} latent frames"
        elif latent is not None:
            print("[ZLD][PanoMemory] connect the VAE as well to change the latent; it is passed on as it was.")
        print(line)
        return (out, a, latent if latent is not None else {"samples": torch.zeros(1, 4, 8, 8)}, m[None])


class WorldMemoryView:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "memory": ("PANO_MEMORY", {"tooltip": "From World Memory Panorama or World Memory Write-Back."}),
            "width": ("INT", {"default": 832, "min": 64, "max": 8192, "step": 16}),
            "height": ("INT", {"default": 480, "min": 64, "max": 8192, "step": 16}),
            "frames": ("INT", {"tooltip": "Number of frames to make.", "default": 81, "min": 1, "max": 100000}),
        }, "optional": {
            "plan": ("BOX_PLAN", {"tooltip": "Next camera path. Its first view is taken as the first view of the memory."}),
            "path": ("SURFSHOT_PATH", {"tooltip": "Or a camera path."}),
            "start_yaw": ("FLOAT", {"default": 0.0, "min": -360.0, "max": 360.0, "step": 0.5, "tooltip": "Where the new clip starts, in degrees to the right of the memory's first frame."}),
            "edited": ("IMAGE", {"tooltip": "Use this edited panorama instead of the remembered one."}),
        }}

    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("canvas", "coverage")
    FUNCTION = "run"
    CATEGORY = "ZLD/retrieval"
    DESCRIPTION = ("Shows the panorama memory along a new camera path, as a canvas with coverage for Memory Anchor Canvas or a guide video.")

    def run(self, memory, width, height, frames, plan=None, path=None, start_yaw=0.0, edited=None):
        import comfy.model_management as mm
        from .pano_memory import rot, views
        Rs, f, _ = _camera_rotations(int(frames), plan, path, None, memory["fov"])
        e = None
        if edited is not None:
            e = edited[0, ..., :3].float()
            if e.shape[:2] != memory["pano"].shape[:2]:
                e = torch.nn.functional.interpolate(e.permute(2, 0, 1)[None], size=memory["pano"].shape[:2], mode="bicubic", antialias=True)[0].permute(1, 2, 0)
        return views(memory, [rot(start_yaw) @ R for R in Rs], int(width), int(height), f, e, mm.get_torch_device())


class WorldLedgerAsk:
    @classmethod
    def INPUT_TYPES(cls):
        from .world_ledger import ASK
        return {"required": {
            "name": ("STRING", {"default": "my_story", "tooltip": "The story's ledger, a folder under output/zld_ledger. A new name starts an empty one."}),
            "task": (list(ASK), {"default": ASK[0], "tooltip": "plan the next clip: before generating. record a clip: after generating, with the clip connected. record a side clip: the same for the off-screen clip."}),
            "event": ("STRING", {"multiline": True, "default": "", "tooltip": "Planning: what happens next. Recording: what the clip was meant to show."}),
            "version": ("INT", {"default": -1, "min": -1, "max": 100000, "tooltip": "-1 = the newest state. Another number goes back to the world after that clip; recording then overwrites what followed."}),
        }, "optional": {
            "clip": ("IMAGE", {"tooltip": "The generated clip, for the two record tasks."}),
            "frames_to_show": ("INT", {"default": 6, "min": 1, "max": 32, "tooltip": "Frames handed to the vision model, evenly spaced."}),
        }}

    RETURN_TYPES = ("STRING", "IMAGE", "WORLD_LEDGER", "STRING")
    RETURN_NAMES = ("prompt", "frames", "ledger", "contents")
    FUNCTION = "run"
    CATEGORY = "ZLD/retrieval"
    DESCRIPTION = ("World Ledger (after EverMem, arXiv 2612.37775): keeps what is where in a story, who holds what, and what goes on while nobody looks. This node "
                   "writes the question for a language or vision model; connect it to ComfyUI's Generate Text node.")

    @classmethod
    def IS_CHANGED(cls, name="", version=-1, **kw):
        import os
        from .world_ledger import folder, versions
        v = versions(name)
        k = (v[-1] if v else 0) if version < 0 else version
        p = os.path.join(folder(name), f"ledger_{k:04d}.json")
        return f"{k}:{os.path.getmtime(p) if os.path.exists(p) else 0}"

    def run(self, name, task, event, version, clip=None, frames_to_show=6):
        from .world_ledger import ask, describe, load
        led = load(name, version)
        p, pics = ask(led, task, event, clip, frames_to_show)
        return (p, pics if pics is not None else torch.full((1, 64, 64, 3), 0.5), dict(led, event=event, side=task.endswith("side clip")), describe(led))


class WorldLedgerPlan:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "ledger": ("WORLD_LEDGER", {"tooltip": "From World Ledger Ask."}),
            "reply": ("STRING", {"multiline": True, "default": "", "tooltip": "The language model's answer to 'plan the next clip'."}),
            "max_pictures": ("INT", {"default": 4, "min": 1, "max": 16, "tooltip": "Most reference pictures to hand on, the most important first."}),
            "width": ("INT", {"default": 832, "min": 64, "max": 4096, "step": 16, "tooltip": "Size of the reference pictures. They are fitted in, not cropped."}),
            "height": ("INT", {"default": 480, "min": 64, "max": 4096, "step": 16}),
        }}

    RETURN_TYPES = ("STRING", "IMAGE", "BOOLEAN", "STRING", "IMAGE", "STRING")
    RETURN_NAMES = ("prompt", "references", "has_side_clip", "side_prompt", "side_start", "report")
    FUNCTION = "run"
    CATEGORY = "ZLD/retrieval"
    DESCRIPTION = ("Reads the plan for the next clip: the prompt, the reference pictures to go with it (MiniMax H3 Reference to Video, Wan reference models), and, if "
                   "something goes on out of sight, the prompt and start picture of a short side clip that moves it forward.")

    def run(self, ledger, reply, max_pictures, width, height):
        from .world_ledger import picture, read_plan, sheet
        p, pics, sp, side = read_plan(ledger, reply, max_pictures)
        g = lambda fs: sheet([picture(ledger["name"], f) for f in fs], int(width), int(height))
        redraw = [f"{i}: {n['redraw']}" for i, n in ledger["nodes"].items() if n.get("redraw")]
        rep = f"{len(pics)} reference picture(s)" + ("; side clip planned" if sp else "") + ("\npictures to redraw:\n" + "\n".join(redraw) if redraw else "")
        return (p, g(pics), bool(sp), sp, g(side), rep)


class WorldLedgerRecord:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "ledger": ("WORLD_LEDGER", {"tooltip": "From the World Ledger Ask node that asked."}),
            "reply": ("STRING", {"multiline": True, "default": "", "tooltip": "The vision model's answer to 'record a clip' or 'record a side clip'."}),
            "clip": ("IMAGE", {"tooltip": "The same clip, all frames. Reference pictures are cut from it."}),
        }}

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("report", "contents")
    FUNCTION = "run"
    OUTPUT_NODE = True
    CATEGORY = "ZLD/retrieval"
    DESCRIPTION = ("Checks what the vision model saw and stores it as the next version of the ledger. What was not mentioned stays as it was. A side clip can only "
                   "change what was marked as going on.")

    def run(self, ledger, reply, clip):
        from .world_ledger import describe, record
        led = {k: v for k, v in ledger.items() if k not in ("event", "side")}
        new, rep = record(led, reply, clip, ledger.get("event", ""), ledger.get("side", False))
        print(f"[ZLD][WorldLedger] {rep}")
        return {"ui": {"text": [rep]}, "result": (rep, describe(new))}


class WorldLedgerPicture:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "name": ("STRING", {"default": "my_story", "tooltip": "The ledger's name, as in World Ledger Ask."}),
            "entry": ("STRING", {"default": "", "tooltip": "The entry's short name as the ledger lists it, e.g. kitchen."}),
            "image": ("IMAGE", {"tooltip": "A new reference picture: redrawn by an image model, or your own."}),
        }, "optional": {
            "kind": (["thing", "character", "scene"], {"default": "thing", "tooltip": "Used when the entry is new."}),
            "state": ("STRING", {"multiline": True, "default": "", "tooltip": "Optional: how it is now, in a sentence. Needed for a new entry."}),
        }}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("contents",)
    FUNCTION = "run"
    OUTPUT_NODE = True
    CATEGORY = "ZLD/retrieval"
    DESCRIPTION = "Gives a ledger entry a new reference picture, or adds an entry by hand, for example the main character before the first clip."

    def run(self, name, entry, image, kind="thing", state=""):
        from .world_ledger import _id, describe, load, save, save_picture
        led, i = load(name), _id(entry)
        if not i:
            raise ValueError("[ZLD][WorldLedger] give the entry a name.")
        if i not in led["nodes"] and not state.strip():
            raise ValueError(f"[ZLD][WorldLedger] '{i}' is not in the ledger yet: describe it in state to add it.")
        n = led["nodes"].setdefault(i, {"kind": kind, "state": "", "ongoing": "", "pictures": []})
        if state.strip():
            n["state"] = " ".join(state.split())[:1000]
        n["pictures"] = n["pictures"] + [save_picture(name, image[0])]
        n.pop("redraw", None)
        led["version"] = max(1, led["version"])
        save(led)
        return {"ui": {"text": [describe(led)]}, "result": (describe(led),)}


NODE_CLASS_MAPPINGS.update({"WorldMemoryPanorama": WorldMemoryPanorama, "WorldMemoryWriteBack": WorldMemoryWriteBack, "WorldMemoryView": WorldMemoryView,
                            "WorldLedgerAsk": WorldLedgerAsk, "WorldLedgerPlan": WorldLedgerPlan, "WorldLedgerRecord": WorldLedgerRecord,
                            "WorldLedgerPicture": WorldLedgerPicture})
NODE_DISPLAY_NAME_MAPPINGS.update({"WorldMemoryPanorama": "World Memory Panorama", "WorldMemoryWriteBack": "World Memory Write-Back", "WorldMemoryView": "World Memory View",
                                   "WorldLedgerAsk": "World Ledger Ask", "WorldLedgerPlan": "World Ledger Plan", "WorldLedgerRecord": "World Ledger Record",
                                   "WorldLedgerPicture": "World Ledger Picture"})


# :: Gaussian splats from pictures with depth: fence, build, colours, detail layer, render, photo detail, anchor views :::::::
def _geometry_cameras(da3_geometry, images, fov=60.0):
    from .surfshot import parse_geometry
    im = images[..., :3].float().cpu()
    H, W = im.shape[1:3]
    d, K, w2c, sky = parse_geometry(da3_geometry, H, W, fov)
    if d.shape[0] != im.shape[0]:
        raise ValueError(f"[ZLD][Splats] {im.shape[0]} pictures but the geometry has {d.shape[0]}. Run Depth Anything 3 (multi-view) or GenMap on the same pictures.")
    if im.shape[0] > 1 and "extrinsics" not in da3_geometry:
        print("[ZLD][Splats] the geometry has no cameras (mono mode), so every picture is taken from the same spot. Use multi-view mode for a moving camera.")
    d = torch.where(torch.isfinite(d) & (d > 0), d, torch.zeros_like(d))
    if sky is not None:
        d = torch.where(sky > 0.5, torch.zeros_like(d), d)
    return im, d, K, w2c


class GeometryFence:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "da3_geometry": ("DA3_GEOMETRY", {"tooltip": "Depth from Depth Anything 3 or GenMap."}),
            "deviations": ("FLOAT", {"default": 2.0, "min": 0.0, "max": 10.0, "step": 0.1, "tooltip": "How far above a picture's typical angle a pixel may lie, in standard deviations. Paper: 2. Lower removes more."}),
            "fallback_angle": ("FLOAT", {"default": 80.0, "min": 10.0, "max": 90.0, "step": 1.0, "tooltip": "Used when the measured limit is above 90 degrees and means nothing. Paper: 80."}),
        }, "optional": {
            "normals": ("IMAGE", {"tooltip": "Normal maps of the same pictures from a normal model, camera space, as usual colours. Pixels where they disagree with the depth are dropped. Without them a smoothed surface is the second opinion."}),
            "normal_test": ("BOOLEAN", {"default": True, "tooltip": "Also run the second test, normals against depth."}),
            "images": ("IMAGE", {"tooltip": "The pictures, if their size differs from the depth."}),
        }}

    RETURN_TYPES = ("DA3_GEOMETRY", "MASK", "STRING")
    RETURN_NAMES = ("da3_geometry", "keep", "report")
    FUNCTION = "run"
    CATEGORY = "ZLD/utils"
    DESCRIPTION = ("SelfFence (arXiv 2612.38340) for depth maps: removes pixels seen too sideways and pixels whose surface direction is in doubt, with limits "
                   "measured on every picture. Fewer flying shreds in meshes, splats and reprojections made from the depth.")

    def run(self, da3_geometry, deviations, fallback_angle, normals=None, normal_test=True, images=None):
        from .splat_fit import fence, smooth_normals
        from .surfshot import parse_geometry
        d0 = da3_geometry["depth"].float()
        H, W = d0.shape[-2:]
        d, K, _, _ = parse_geometry(da3_geometry, H, W)
        d = torch.where(torch.isfinite(d) & (d > 0), d, torch.zeros_like(d)).cpu()
        nm = None
        if normals is not None:
            nm = torch.nn.functional.interpolate(normals[..., :3].permute(0, 3, 1, 2).float().cpu(), size=(H, W), mode="area").permute(0, 2, 3, 1) * 2 - 1
            nm = nm * torch.tensor([1.0, -1.0, -1.0])                      # colours are y up, z toward the viewer
            if nm.shape[0] != d.shape[0]:
                raise ValueError(f"[ZLD][GeometryFence] {nm.shape[0]} normal maps for {d.shape[0]} depth maps.")
        keep, lines = [], []
        for i in range(d.shape[0]):
            k = K[i].cpu()
            n2 = (nm[i] if nm is not None else smooth_normals(d[i], k)) if normal_test else None
            m, a, b = fence(d[i], k, n2, deviations, fallback_angle)
            keep.append(m)
            lines.append(f"picture {i}: {100 * float(m.float().mean()):.0f}% kept, limits {a:.0f} and {b:.0f} degrees")
        keep = torch.stack(keep)
        out = dict(da3_geometry)
        out["depth"] = torch.where(keep.to(d0.device), d0, torch.zeros_like(d0))
        mask = keep.float()
        if images is not None and tuple(images.shape[1:3]) != (H, W):
            mask = torch.nn.functional.interpolate(mask[:, None], size=tuple(images.shape[1:3]), mode="nearest")[:, 0]
        rep = f"{100 * float(keep.float().mean()):.0f}% of the depth kept\n" + "\n".join(lines[:50])
        print(f"[ZLD][GeometryFence] {rep.splitlines()[0]}")
        return (out, mask, rep)


class GeometryToSplat:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "images": ("IMAGE",),
            "da3_geometry": ("DA3_GEOMETRY", {"tooltip": "Depth and cameras of the same pictures: Depth Anything 3 in multi-view mode, or GenMap. Pass it through Geometry Fence first."}),
            "stride": ("INT", {"default": 2, "min": 1, "max": 32, "tooltip": "One splat for every stride x stride pixels. 1 = finest and heaviest."}),
            "merge": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 10.0, "step": 0.1, "tooltip": "Where pictures overlap, keep one splat per small cube, the finest. Size of the cube in splat widths. 0 = keep all."}),
        }, "optional": {
            "mask": ("MASK", {"tooltip": "Only build splats where this is white (one mask per picture, or one for all)."}),
            "size": ("FLOAT", {"default": 1.0, "min": 0.1, "max": 5.0, "step": 0.05, "tooltip": "Size of the splats. Larger closes gaps, smaller is sharper."}),
            "mono_fov": ("FLOAT", {"default": 60.0, "min": 10.0, "max": 150.0, "step": 1.0, "tooltip": "Horizontal field of view if the geometry has no cameras."}),
        }}

    RETURN_TYPES = ("SPLAT", "STRING")
    RETURN_NAMES = ("splat", "report")
    FUNCTION = "run"
    CATEGORY = "ZLD/utils"
    DESCRIPTION = ("Turns pictures with depth and cameras into Gaussian splats lying on the surfaces, ready for ComfyUI's splat nodes, Splat Color Solve and Splat "
                   "Render. No training.")

    def run(self, images, da3_geometry, stride, merge, mask=None, size=1.0, mono_fov=60.0):
        from .splat_fit import from_geometry, pack
        im, d, K, w2c = _geometry_cameras(da3_geometry, images, mono_fov)
        if mask is not None:
            mask = torch.nn.functional.interpolate(mask[:, None].float().cpu(), size=im.shape[1:3], mode="nearest")[:, 0].expand(im.shape[0], -1, -1)
        g = from_geometry(im, d, K, w2c, mask, stride, size, merge=merge)
        rep = f"{len(g['pos'])} splats from {im.shape[0]} picture(s)"
        print(f"[ZLD][Splats] {rep}")
        return (pack([g]), rep)


class SplatColorSolve:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "splat": ("SPLAT", {"tooltip": "Splats in the space of the geometry's cameras."}),
            "images": ("IMAGE",),
            "da3_geometry": ("DA3_GEOMETRY", {"tooltip": "Cameras of the pictures."}),
            "keep_old_colors": ("FLOAT", {"default": 0.1, "min": 0.0001, "max": 100.0, "step": 0.01, "round": False, "tooltip": "Pull toward the colours the splats have now. Paper: 0.1. Higher is safer with few pictures, lower follows the pictures more closely."}),
            "view_dependence": ("INT", {"default": 0, "min": 0, "max": 3, "tooltip": "0 = one colour per splat, what most viewers and ComfyUI's Render Splat show. 1 to 3 = colours that change with the viewing angle (paper: 3); shown by Splat Render and by viewers with spherical harmonics. Needs many pictures."}),
            "steps": ("INT", {"default": 16, "min": 1, "max": 500, "tooltip": "Solver steps. Paper: 16."}),
        }, "optional": {
            "mask": ("MASK", {"tooltip": "Only learn from white areas, e.g. without moving people."}),
            "phases": ("INT", {"default": 1, "min": 1, "max": 256, "tooltip": "More than 1: the pictures are split into this many equal parts in time and each gets its own colours on the same splats, for changing light. The output is then a batch of splats, one per part."}),
            "blend": (["as in 3DGS", "linear light (Render Splat)"], {"default": "as in 3DGS", "tooltip": "How the viewer mixes splats. as in 3DGS: Splat Render and most viewers. linear light: ComfyUI's own Render Splat; works with view_dependence 0."}),
            "solve_size": ("INT", {"default": 640, "min": 64, "max": 4096, "step": 16, "tooltip": "Longest side of the pictures while solving. Larger is sharper and needs more memory."}),
            "mono_fov": ("FLOAT", {"tooltip": "Horizontal field of view if the geometry has no cameras.", "default": 60.0, "min": 10.0, "max": 150.0, "step": 1.0}),
        }}

    RETURN_TYPES = ("SPLAT", "STRING")
    RETURN_NAMES = ("splat", "report")
    FUNCTION = "run"
    CATEGORY = "ZLD/utils"
    DESCRIPTION = ("Finds the splat colours that reproduce the pictures best, directly, without a training run (VCSplat's solver, arXiv 2612.38456). Shapes and "
                   "positions stay as they are.")

    def run(self, splat, images, da3_geometry, keep_old_colors, view_dependence, steps, mask=None, phases=1, blend="as in 3DGS", solve_size=640, mono_fov=60.0):
        import comfy.model_management as mm
        from .splat_fit import pack, solve_colors, unpack
        im, d, K, w2c = _geometry_cameras(da3_geometry, images, mono_fov)
        lin = blend.startswith("linear")
        if lin and view_dependence:
            print("[ZLD][Splats] Render Splat shows one colour per splat, so view_dependence is set to 0.")
        out, rep = solve_colors(unpack(splat), im, K, w2c, mask.cpu() if mask is not None else None, keep_old_colors, 0 if lin else view_dependence, steps, solve_size, lin,
                                min(int(phases), im.shape[0]), mm.get_torch_device())
        rep = "\n".join(rep)
        print(f"[ZLD][Splats] colours: {rep}")
        return (pack(out), rep)


class SplatDetailLayer:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "splat": ("SPLAT", {"tooltip": "The base splats, best after Splat Color Solve."}),
            "images": ("IMAGE",),
            "da3_geometry": ("DA3_GEOMETRY", {"tooltip": "Cameras of the pictures."}),
            "count": ("INT", {"default": 40000, "min": 100, "max": 2000000, "step": 100, "tooltip": "Splats in the detail layer."}),
            "edges": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 50.0, "step": 0.5, "tooltip": "Prefer edges in the pictures and use finer splats there (idea from SPAR-GS, which uses 7 with object outlines). 0 = place by error alone (Painter's GS)."}),
        }, "optional": {
            "children": ("INT", {"default": 4, "min": 1, "max": 16, "tooltip": "Detail splats that share the place of one base splat."}),
            "view_dependence": ("INT", {"default": 1, "min": 0, "max": 3, "tooltip": "Lets highlights and reflections move with the camera. Use 0 with few pictures."}),
            "restraint": ("FLOAT", {"default": 0.1, "min": 0.0001, "max": 100.0, "step": 0.01, "round": False, "tooltip": "Higher keeps the correction small and safer from new angles."}),
            "mask": ("MASK", {"tooltip": "Pixels to use, from Geometry Fence."}),
            "solve_size": ("INT", {"default": 960, "min": 64, "max": 4096, "step": 16, "tooltip": "Longest side of the pictures while solving. The layer can't be finer than this."}),
            "mono_fov": ("FLOAT", {"tooltip": "Horizontal field of view if the geometry has no cameras.", "default": 60.0, "min": 10.0, "max": 150.0, "step": 1.0}),
        }}

    RETURN_TYPES = ("SPLAT_LAYER", "STRING")
    RETURN_NAMES = ("detail_layer", "report")
    FUNCTION = "run"
    CATEGORY = "ZLD/utils"
    DESCRIPTION = ("A second layer of splats that adds what the first one misses and takes away what it got wrong (Painter's GS, arXiv 2612.37777). It is drawn "
                   "separately and added to the picture, so the first layer can't hide it. Solved directly instead of trained. Show it with Splat Render.")

    def run(self, splat, images, da3_geometry, count, edges, children=4, view_dependence=1, restraint=0.1, mask=None, solve_size=960, mono_fov=60.0):
        import comfy.model_management as mm
        from .splat_fit import detail_layer, unpack
        im, d, K, w2c = _geometry_cameras(da3_geometry, images, mono_fov)
        lay, rep = detail_layer(unpack(splat), im, K, w2c, count, children, edges, 0.6, restraint, view_dependence, 24, solve_size,
                                mask.cpu() if mask is not None else None, mm.get_torch_device())
        print(f"[ZLD][Splats] {rep}")
        return (lay, rep)


class SplatRender:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "splat": ("SPLAT", {"tooltip": "The splats to draw."}),
            "da3_geometry": ("DA3_GEOMETRY", {"tooltip": "Cameras the splats were made with."}),
            "width": ("INT", {"default": 832, "min": 16, "max": 8192, "step": 16}),
            "height": ("INT", {"default": 480, "min": 16, "max": 8192, "step": 16}),
            "background": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "Grey level where there are no splats."}),
        }, "optional": {
            "detail_layer": ("SPLAT_LAYER", {"tooltip": "From Splat Detail Layer."}),
            "path": ("SURFSHOT_PATH", {"tooltip": "A new camera move starting at the first camera: SurfShot Camera Path or Box World Planner. Without it the pictures' own cameras are used."}),
            "frames": ("INT", {"default": 81, "min": 1, "max": 100000, "tooltip": "Length of the new move. Not used without a path."}),
            "mono_fov": ("FLOAT", {"tooltip": "Horizontal field of view if the geometry has no cameras.", "default": 60.0, "min": 10.0, "max": 150.0, "step": 1.0}),
        }}

    RETURN_TYPES = ("IMAGE", "MASK", "IMAGE", "SPLAT_VIEWS")
    RETURN_NAMES = ("images", "coverage", "depth", "views")
    FUNCTION = "run"
    CATEGORY = "ZLD/utils"
    DESCRIPTION = ("Renders splats from the cameras of a geometry or along a new move, with an optional detail layer, view-dependent colours and true depth. "
                   "A batch of splats (phases) is played over the length of the move, blended from one to the next.")

    def run(self, splat, da3_geometry, width, height, background, detail_layer=None, path=None, frames=81, mono_fov=60.0):
        import comfy.model_management as mm
        import comfy.utils
        from .splat_fit import render, unpack
        from .surfshot import parse_geometry, resolve_path, target_cameras
        d, K, w2c, _ = parse_geometry(da3_geometry, int(height), int(width), mono_fov)
        dh, dw = da3_geometry["depth"].shape[-2:]
        if abs((dw / dh) / (width / height) - 1) > 0.02:                       # another picture shape: show more or less at the sides, don't stretch
            K = K.clone()
            K[:, 0, 0] = K[:, 1, 1]
        if path is not None:
            T = int(frames)
            p = resolve_path(T, path)
            ok = torch.isfinite(d) & (d > 0)
            w2c, K = target_cameras(w2c[:1].repeat(T, 1, 1), K[:1].repeat(T, 1, 1), dict(p, anchor="first frame"), float(d[ok].median()) if bool(ok.any()) else 1.0)
        T, B = len(w2c), splat.positions.shape[0]
        sets = [unpack(splat, i) for i in range(B)]
        ims, al, dep = [], [], []
        bar = comfy.utils.ProgressBar(T)
        for i in range(T):
            q = min(max((i + 0.5) / T * B - 0.5, 0.0), B - 1.0)
            a, r = int(q), q - int(q)
            g = sets[a]
            if r > 1e-6 and a + 1 < B and len(sets[a + 1]["pos"]) == len(g["pos"]):
                g = {k: (1 - r) * v + r * sets[a + 1][k] for k, v in g.items()}
            im, z, c = render(g, K[i], w2c[i], int(width), int(height), background, detail_layer, mm.get_torch_device())
            ims.append(im.clamp(0, 1).cpu())
            al.append(c.clamp(0, 1).cpu())
            dep.append(z.cpu())
            bar.update(1)
        ims, al, dep = torch.stack(ims), torch.stack(al), torch.stack(dep)
        inv = torch.where(dep > 0, 1 / dep.clamp_min(1e-6), torch.zeros_like(dep))
        inv = inv / inv.max().clamp_min(1e-9)
        return (ims, al, inv[..., None].expand(-1, -1, -1, 3).contiguous(), {"images": ims, "alpha": al, "depth": dep, "K": K, "w2c": w2c, "sets": sets})


class SplatPhotoDetail:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "views": ("SPLAT_VIEWS", {"tooltip": "From Splat Render."}),
            "photos": ("IMAGE", {"tooltip": "The pictures the splats were made from, at full size."}),
            "da3_geometry": ("DA3_GEOMETRY", {"tooltip": "Cameras of the photos."}),
            "nearest": ("INT", {"default": 2, "min": 1, "max": 8, "tooltip": "Photos used per view, closest first. Two are needed to notice that something moved."}),
            "color_tolerance": ("FLOAT", {"default": 0.1, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "How much the photos may differ on a spot and still count as showing the same still thing. Not given in the paper."}),
            "depth_tolerance": ("FLOAT", {"default": 0.05, "min": 0.0, "max": 1.0, "step": 0.005, "tooltip": "How far apart the surfaces may be, as a share of the distance. Paper: 5% plus one metre, for streets."}),
            "strength": ("FLOAT", {"tooltip": "How much of the photo detail is mixed in. 0 = none.", "default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05}),
        }, "optional": {
            "use_single_photo": ("BOOLEAN", {"default": False, "tooltip": "Also use spots only one photo saw. Sharper, but nothing checks for movement."}),
            "mono_fov": ("FLOAT", {"tooltip": "Horizontal field of view if the geometry has no cameras.", "default": 60.0, "min": 10.0, "max": 150.0, "step": 1.0}),
        }}

    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("images", "from_photos")
    FUNCTION = "run"
    CATEGORY = "ZLD/utils"
    DESCRIPTION = ("Puts real photo detail back into rendered splats: the nearest photos are moved into each view and mixed in where they agree with each other and with "
                   "the splats' depth (GoForward's query-time step, arXiv 2612.38685).")

    def run(self, views, photos, da3_geometry, nearest, color_tolerance, depth_tolerance, strength, use_single_photo=False, mono_fov=60.0):
        import comfy.model_management as mm
        import comfy.utils
        from .splat_fit import photo_detail, render
        im, _, K, w2c = _geometry_cameras(da3_geometry, photos, mono_fov)
        dev = mm.get_torch_device()
        H, W = im.shape[1:3]
        Dp = torch.stack([render(views["sets"][0], K[i], w2c[i], W, H, device=dev)[1].cpu() for i in range(len(im))])
        out, ms = [], []
        bar = comfy.utils.ProgressBar(len(views["images"]))
        for i in range(len(views["images"])):
            o, m = photo_detail(views["images"][i], views["depth"][i], views["alpha"][i], views["K"][i], views["w2c"][i], im, Dp, K, w2c, min(nearest, len(im)),
                                depth_tolerance, color_tolerance, strength, use_single_photo, device=dev)
            out.append(o.clamp(0, 1))
            ms.append(m)
            bar.update(1)
        ms = torch.stack(ms)
        print(f"[ZLD][Splats] photo detail on {100 * float(ms.mean()):.0f}% of the picture")
        return (torch.stack(out), ms)


class PickAnchorViews:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "images": ("IMAGE", {"tooltip": "Many views or video frames of one place."}),
            "count": ("INT", {"default": 0, "min": 0, "max": 1000, "tooltip": "How many to keep. 0 = decide by how different the views are."}),
            "max_count": ("INT", {"default": 10, "min": 1, "max": 1000, "tooltip": "Upper limit when count is 0. Paper: 10."}),
        }, "optional": {
            "clip_vision": ("CLIP_VISION", {"tooltip": "Compare what the views show by CLIP vision features, closer to the paper. Without it, by coarse colour and edges."}),
            "richness": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 20.0, "step": 0.1, "tooltip": "Views kept per effective view when count is 0. 0 = the paper's value: 2.5 with CLIP vision, 4 without."}),
        }}

    RETURN_TYPES = ("IMAGE", "STRING", "INT", "STRING")
    RETURN_NAMES = ("images", "indices", "count", "report")
    FUNCTION = "run"
    CATEGORY = "ZLD/utils"
    DESCRIPTION = ("Keeps the few views that together cover a place (ZPressor++, arXiv 2612.38455): starts with the most typical one, then always adds the one least "
                   "like those already chosen. For reference pictures, multi-view depth, or any node that slows down with many views.")

    def run(self, images, count, max_count, clip_vision=None, richness=0.0):
        from .splat_fit import anchor_views, neighbours, similarity
        S = similarity(images.cpu(), 0.0, clip_vision)
        a, r = anchor_views(S, count, richness or (2.5 if clip_vision is not None else 4.0), min(2, max_count), max_count)
        near = neighbours(S, a)
        o = sorted(a)
        rep = (f"{len(o)} of {len(S)} views kept; the set is worth about {r:.1f} different views\n" + "\n".join(f"{i}: stands for {', '.join(map(str, sorted(near[i]))) or 'itself'}" for i in o))
        print(f"[ZLD][AnchorViews] {rep.splitlines()[0]}: {o}")
        return (images[o], ", ".join(map(str, o)), len(o), rep)


NODE_CLASS_MAPPINGS.update({"GeometryFence": GeometryFence, "GeometryToSplat": GeometryToSplat, "SplatColorSolve": SplatColorSolve, "SplatDetailLayer": SplatDetailLayer,
                            "SplatRender": SplatRender, "SplatPhotoDetail": SplatPhotoDetail, "PickAnchorViews": PickAnchorViews})
NODE_DISPLAY_NAME_MAPPINGS.update({"GeometryFence": "Geometry Fence", "GeometryToSplat": "Geometry to Splat", "SplatColorSolve": "Splat Color Solve",
                                   "SplatDetailLayer": "Splat Detail Layer", "SplatRender": "Splat Render", "SplatPhotoDetail": "Splat Photo Detail",
                                   "PickAnchorViews": "Pick Anchor Views"})


# :: Box Joint: doors, lids and drawers for box worlds (joint description from RISE, arXiv 2612.38588)
class BoxWorldJoint:
    @classmethod
    def INPUT_TYPES(cls):
        from .box_joint import JOINTS
        return {"required": {
            "plan": ("BOX_PLAN", {"tooltip": "From Box World Planner. Chain several Box Joint nodes for several doors."}),
            "box": ("STRING", {"default": "door", "tooltip": "Id of the box that moves, in its closed position."}),
            "joint": (list(JOINTS), {"default": JOINTS[0], "tooltip": "Where it hinges or which way it slides. Left, right and front are seen from the box's front (-y side, the side facing the planner's default camera)."}),
            "angle": ("FLOAT", {"default": 90.0, "min": -180.0, "max": 180.0, "step": 1.0, "tooltip": "Hinges: how far it opens, in degrees. Positive opens toward the front or upward, negative the other way."}),
            "distance": ("FLOAT", {"default": 0.4, "min": -20.0, "max": 20.0, "step": 0.01, "tooltip": "Slides: how far it moves, in metres."}),
            "start_frame": ("INT", {"default": 0, "min": 0, "max": 100000, "tooltip": "It starts to open here."}),
            "end_frame": ("INT", {"default": -1, "min": -1, "max": 100000, "tooltip": "It is fully open here. -1 = last frame."}),
        }, "optional": {
            "close_start": ("INT", {"default": -1, "min": -1, "max": 100000, "tooltip": "It starts to close again here. -1 = it stays open."}),
            "close_end": ("INT", {"default": -1, "min": -1, "max": 100000, "tooltip": "It is closed again here. -1 = last frame."}),
            "attached": ("STRING", {"default": "", "tooltip": "Ids of boxes that move with it, separated by commas: a handle, a sign, things lying in a drawer."}),
        }}

    RETURN_TYPES = ("BOX_PLAN", "IMAGE", "STRING")
    RETURN_NAMES = ("plan", "preview", "joint_info")
    FUNCTION = "bake"
    CATEGORY = "ZLD/conditioning"
    DESCRIPTION = ("Opens and closes doors, lids, flaps and drawers in a box world. The box turns about its hinge edge or slides along its axis, and the motion is "
                   "written into the plan as ordinary keys, so JiT-World, the guide videos, the planner sun's shadows and SurfShot all follow it.")

    def bake(self, plan, box, joint, angle, distance, start_frame, end_frame, close_start=-1, close_end=-1, attached=""):
        from .box_joint import HINGES, bake
        from .csvr import render_guides
        out = bake(plan, box.strip(), joint, angle if joint in HINGES else distance, start_frame, end_frame, close_start, close_end,
                   tuple(x.strip() for x in attached.split(",") if x.strip()))
        W, H = int(out.get("width", 832)), int(out.get("height", 480))
        s = min(1.0, 416.0 / max(W, 1))
        vid = render_guides(out, max(16, int(W * s)), max(16, int(H * s)), use_sun=True, shadow_samples=1)[0]
        info = out["joints"][-1]
        print(f"[BoxJoint] {box}: {info['type']}, {info['range'][1]:g} {info['unit']}, frames {info['frames']}")
        return (out, vid, _json.dumps(info, indent=1))


NODE_CLASS_MAPPINGS.update({"BoxWorldJoint": BoxWorldJoint})
NODE_DISPLAY_NAME_MAPPINGS.update({"BoxWorldJoint": "Box Joint (Door, Lid, Drawer)"})


# :: MAGI-2: sampler bridge, schedule and reference video for the community MAGI-2 loaders
class MAGI2SamplerBridge:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "sampler": ("SAMPLER", {"tooltip": "Any sampler: ComfyUI's own (KSamplerSelect) or one from this pack. Put this node last, right before the MAGI-2 sampler node's sampler input."}),
        }, "optional": {
            "noise": ("NOISE", {"tooltip": "Optional noise node for the picture part, for example Structured Noise Driver or a noise bank. Sound keeps the MAGI-2 node's own noise. It replaces that node's seed for the picture."}),
        }}

    RETURN_TYPES = ("SAMPLER",)
    FUNCTION = "build"
    CATEGORY = "ZLD/sampling/samplers"
    DESCRIPTION = ("Makes this pack's samplers and noise nodes work with MAGI-2. Connect it to the sampler input of the MAGI2Sampler node from "
                   "alisson-anjos/MAGI-2-ComfyUI. It tells the sampler which part of the latent is picture and which is sound. Samplers that need a "
                   "negative prompt stop with a clear message, because MAGI-2 runs without one. The MAGI-2 licence does not allow commercial use of the model or its output without an agreement.")

    def build(self, sampler, noise=None):
        from .magi2 import Bridge
        return (Bridge(sampler, noise),)


class MAGI2Sigmas:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "steps": ("INT", {"default": 16, "min": 1, "max": 200, "tooltip": "MAGI-2 was released for 16."}),
            "shift": ("FLOAT", {"default": 7.0, "min": 0.1, "max": 50.0, "step": 0.1, "tooltip": "Picture shift. Official: 7. Higher spends more steps on layout and motion, lower on detail. Set the same video_shift on the MAGI-2 sampler node, which derives the sound schedule from it."}),
        }}

    RETURN_TYPES = ("SIGMAS",)
    FUNCTION = "make"
    CATEGORY = "ZLD/sampling"
    DESCRIPTION = "MAGI-2's own step schedule as SIGMAS, for the MAGI-2 sampler node's sigmas input or for nodes that reshape a schedule first."

    def make(self, steps, shift):
        from .magi2 import sigmas
        return (sigmas(steps, shift),)


class MAGI2ReferenceVideo:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "images": ("IMAGE", {"tooltip": "Frames to use as a reference: a box-world guide, a depth video, a draft from another model."}),
            "fps": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 240.0, "step": 0.01, "tooltip": "Frame rate of these frames. The planner uses 24."}),
            "reference_number": ("INT", {"default": 1, "min": 1, "max": 70, "tooltip": "This video's place in your list of MAGI-2 references. The prompt calls it ref_N."}),
        }, "optional": {
            "prompt": ("STRING", {"forceInput": True, "tooltip": "A prompt written for MiniMax H3, for example light_prompt from Box World Guide Render. <Video N> and <Picture N> become MAGI-2's ref_N names."}),
            "picture_number": ("INT", {"default": 0, "min": 0, "max": 70, "tooltip": "Place of the reference picture in the same list, for <Picture N> in the prompt. 0 = none."}),
        }}

    RETURN_TYPES = ("VIDEO", "IMAGE", "STRING", "INT", "INT", "FLOAT", "STRING")
    RETURN_NAMES = ("video", "frames", "prompt", "width", "height", "seconds", "report")
    FUNCTION = "make"
    CATEGORY = "ZLD/conditioning"
    DESCRIPTION = ("Turns frames into a reference video the way MAGI-2 reads one: 12.5 fps, about 896x512 pixels in area, 2 to 30 seconds. Also gives the "
                   "MAGI-2 output size closest to the frames' shape and rewrites H3 prompt names, so a box-world shot planned for H3 can go to MAGI-2 as it is.")

    def make(self, images, fps, reference_number, prompt="", picture_number=0):
        from fractions import Fraction
        from comfy_api.latest import InputImpl, Types
        from .magi2 import reference_video, ref_names, REF_FPS
        x, i = reference_video(images[..., :3], fps)
        vid = InputImpl.VideoFromComponents(Types.VideoComponents(images=x, audio=None, frame_rate=Fraction(REF_FPS)))
        rep = f"{i['frames']} frames at 12.5 fps, {i['width']}x{i['height']}; MAGI-2 output {i['output'][0]}x{i['output'][1]}, {i['seconds']} s" + "".join(f"; {n}" for n in i["notes"])
        print(f"[ZLD][MAGI2] reference {reference_number}: {rep}")
        return (vid, x, ref_names(prompt or "", reference_number, picture_number), i["output"][0], i["output"][1], i["seconds"], rep)


NODE_CLASS_MAPPINGS.update({"MAGI2SamplerBridge": MAGI2SamplerBridge, "MAGI2Sigmas": MAGI2Sigmas, "MAGI2ReferenceVideo": MAGI2ReferenceVideo})
NODE_DISPLAY_NAME_MAPPINGS.update({"MAGI2SamplerBridge": "MAGI-2 Sampler Bridge", "MAGI2Sigmas": "MAGI-2 Sigmas", "MAGI2ReferenceVideo": "MAGI-2 Reference Video"})


# :: ================================================================================================================
# :: Caches and shared weights
# :: ================================================================================================================

class DCA2Cache:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL", {"tooltip": "Any transformer model with a block list. Flux, Qwen-Image, Krea 2, Wan, LTX-2 and MiniMax H3 keep the output of every attention and feed-forward layer; others keep one residual per block."}),
            "threshold": ("FLOAT", {"default": 0.1, "min": 0.0, "max": 2.0, "step": 0.01, "tooltip": "How wrong the prediction for the first block may be before a step runs in full. Raise for speed (0.2 is the author's fast setting), lower for a closer match. 0 = every step runs in full."}),
            "strength": ("FLOAT", {"default": 0.75, "min": 0.0, "max": 2.0, "step": 0.05, "tooltip": "How far kept features are moved ahead along the direction they have been drifting. 0 = plain reuse. Higher follows change better, but overshoots when the direction turns."}),
            "full_first": ("INT", {"default": 4, "min": 1, "max": 100, "tooltip": "Steps at the start that always run in full (paper: 4). They set the layout, so lower this only on few-step schedules."}),
            "full_last": ("INT", {"default": 1, "min": 0, "max": 100, "tooltip": "Steps at the end that always run in full. More = cleaner fine detail, slower."}),
            "store": (["model device", "system RAM"], {"default": "model device", "tooltip": "Where the kept features live. They are large on video models (several GB on MiniMax H3): system RAM saves video memory and costs transfer time."}),
        }, "optional": {
            "max_reuse": ("INT", {"default": 0, "min": 0, "max": 20, "tooltip": "Skip cap: the most reused steps in a row. Lower = steadier and slower. 0 = no cap."}),
            "ridge": ("FLOAT", {"default": 0.3, "min": 0.0, "max": 10.0, "step": 0.05, "tooltip": "Caution of the drift fit. Higher = the correction shrinks towards none on noisy channels."}),
            "correct_from": ("INT", {"default": 4, "min": 0, "max": 100, "tooltip": "First step (counted from 0) whose features are corrected. Early steps change too fast to extrapolate."}),
            "full_extra": ("STRING", {"default": "", "tooltip": "Further steps that must run in full, counted from 0, e.g. 12, 20."}),
            "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffff, "tooltip": "Which 64 tokens the test looks at."}),
            "log_tag": _log_tag_input(),
            "tokens": (["new every step", "fixed (paper)"], {"default": "new every step", "tooltip": "Which 64 tokens the test compares. new every step: a fresh random set each step, so no area stays unwatched. fixed (paper): one set for the whole run, so scores of different steps compare like with like, but a change elsewhere can go unseen."}),
        }}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "ZLD/model_patches"
    DESCRIPTION = ("DCA2, direction-corrected adaptive cache (Corrected Cache Reuse, arXiv 2612.46222). The first block runs on every step and tests whether the kept features "
                   "still predict it; if so, the other blocks replay their features under this step's own modulation. Kept features are moved ahead "
                   "along their drift, which plain reuse leaves out.")

    def patch(self, model, threshold, strength, full_first, full_last, store, max_reuse=0, ridge=0.3, correct_from=4, full_extra="", seed=0, log_tag="", tokens="new every step"):
        from .dca_cache import apply_dca
        return (apply_dca(model, threshold=threshold, strength=strength, ridge=ridge, full_first=full_first, full_last=full_last, full_extra=full_extra,
                          correct_from=correct_from, max_reuse=max_reuse, store=store, seed=seed, log_tag=log_tag, tokens=tokens),)


class CacheAdapterNode:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL", {"tooltip": "Any transformer model with a block list."}),
            "mode": (["learn", "apply"], {"default": "learn", "tooltip": "learn: every picture you queue is a training example; the picture itself uses the cache as it is so far, and the run takes longer than an uncached one. apply: use what was learned, at cache speed."}),
            "name": ("STRING", {"default": "adapter", "tooltip": "File in output/zld_adapters. An adapter fits one model, one sigma schedule and one interval; learning again with the same name continues."}),
            "interval": ("INT", {"default": 3, "min": 2, "max": 20, "tooltip": "One full step in every n. Higher = faster, and more for the adapters to repair."}),
            "first": ("INT", {"default": 3, "min": 1, "max": 100, "tooltip": "Steps at the start that always run in full."}),
            "last": ("INT", {"default": 1, "min": 0, "max": 100, "tooltip": "Steps at the end that always run in full."}),
        }, "optional": {
            "top_k": ("INT", {"default": 4, "min": 1, "max": 100, "tooltip": "How many reused steps get an adapter, the most sensitive ones first. Paper: 4. More = better and longer to learn."}),
            "width": ("INT", {"default": 0, "min": 0, "max": 8192, "tooltip": "Inner width of an adapter. 0 = the model's own width, as in the paper. Lower (e.g. 512) = smaller file, less memory and a weaker correction."}),
            "learning_rate": ("FLOAT", {"default": 1e-4, "min": 1e-7, "max": 1e-2, "step": 1e-6, "round": 1e-7, "tooltip": "learn only. Lower it when the printed loss jumps around. The paper used 8e-6 with thousands of examples."}),
            "updates": ("INT", {"default": 8, "min": 1, "max": 100, "tooltip": "learn only. Training updates per example. More = learns from fewer pictures, with more risk of fitting only those."}),
            "tokens": ("INT", {"default": 4096, "min": 64, "max": 1 << 20, "tooltip": "learn only. Tokens used per update. Lower = less memory."}),
            "log_tag": _log_tag_input(),
        }}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "ZLD/model_patches"
    DESCRIPTION = ("CacheAdapter (arXiv 2612.43732): reuses the block stack's last change on skipped steps and corrects it with small learned layers. "
                   "Learn by generating a few dozen pictures, then switch to apply.")

    def patch(self, model, mode, name, interval, first, last, top_k=4, width=0, learning_rate=1e-4, updates=8, tokens=4096, log_tag=""):
        from .cache_adapter import apply_cache_adapter
        return (apply_cache_adapter(model, mode, name, interval, first, last, top_k, width, learning_rate, updates, tokens, log_tag),)


class SharedBlocksNode:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL", {"tooltip": "A model loaded in fp16, bf16 or fp32. Quantized weights are refused."}),
            "blocks": ("STRING", {"default": "auto", "tooltip": "Which blocks share weights, e.g. 1-13. They must be of one kind (on Flux, double or single). auto = the longest list without its first and last blocks. A shorter range = closer to the original, less saved."}),
            "rank": ("INT", {"default": 0, "min": 0, "max": 8192, "tooltip": "Size of each block's own correction. Higher = closer to the original and less saved. 0 = one ninth of the model's width, the ratio of the published model."}),
        }, "optional": {
            "save_as": ("STRING", {"default": "", "tooltip": "Name for the computed factors in output/zld_shared_blocks. The first run takes minutes on a large model; later runs load the file. Empty = compute every time."}),
            "rounds": ("INT", {"default": 4, "min": 1, "max": 50, "tooltip": "How often the shared part and the corrections are fitted in turn. More = a slightly smaller error, longer first run."}),
        }}

    RETURN_TYPES = ("MODEL", "STRING")
    RETURN_NAMES = ("model", "report")
    FUNCTION = "patch"
    CATEGORY = "ZLD/model_patches"
    DESCRIPTION = ("Looped Diffusion's weight layout for any model: a run of blocks is stored as one shared set of weights plus a small correction per "
                   "block. Saves video memory, not time. The report gives the error; blocks that differ a lot don't share well.")

    def patch(self, model, blocks, rank, save_as="", rounds=4):
        from .shared_blocks import apply_shared_blocks
        m, text = apply_shared_blocks(model, blocks, rank, save_as, rounds)
        return {"ui": {"text": [text]}, "result": (m, text)}


NODE_CLASS_MAPPINGS.update({"DCA2Cache": DCA2Cache, "CacheAdapter": CacheAdapterNode, "SharedBlocks": SharedBlocksNode})
NODE_DISPLAY_NAME_MAPPINGS.update({"DCA2Cache": "DCA2 Cache (Corrected Reuse)", "CacheAdapter": "Cache Adapter", "SharedBlocks": "Shared Blocks (Looped Diffusion)"})


# :: ================================================================================================================
# :: Native Anchor, Identity Link, InL, Sampler Check
# :: ================================================================================================================

class NativeAnchorGuiderNode:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL", {"tooltip": "A flow-matching picture or video model without a sound track (Flux, Qwen-Image, Krea 2, Wan, ...). The authors combine this with a position scaling patch such as DyPE; that goes in front."}),
            "positive": ("CONDITIONING",),
            "cfg": ("FLOAT", {"default": 3.5, "min": 0.0, "max": 30.0, "step": 0.1, "tooltip": "Guidance of the layout, taken from the pass at the trained size. Use the model's usual value."}),
            "native_size": ("INT", {"default": 1024, "min": 128, "max": 8192, "step": 16, "tooltip": "The picture size the model was trained at (its square side). The extra passes run near this size. Nothing changes until the picture is at least 1.5 times larger."}),
            "detail_gain": ("FLOAT", {"default": 3.0, "min": 0.0, "max": 10.0, "step": 0.1, "tooltip": "Extra guidance for the bands finer than the layout, times cfg. Higher = crisper and more contrast, then halos. 1 = the same guidance everywhere."}),
            "start_percent": _pct(0.0, "Where in the run the anchor begins."),
            "end_percent": _pct(1.0, "Where it ends; plain cfg is used after it. 0.5 saves time and keeps most of the layout help."),
        }, "optional": {"negative": ("CONDITIONING", {"tooltip": "Leave empty on guidance-distilled models and set cfg to 1."})}}

    RETURN_TYPES = ("GUIDER",)
    FUNCTION = "get_guider"
    CATEGORY = "ZLD/sampling/guiders"
    DESCRIPTION = ("Resolution-equivariant guidance (REG, arXiv 2612.42348): at sizes above the trained one, the layout comes from a pass on a shrunken latent the model "
                   "knows how to handle, and only the finer bands from the full-size pass. Fights repeated subjects and washed-out large pictures for "
                   "4 to 14% more time.")

    def get_guider(self, model, positive, cfg, native_size, detail_gain, start_percent, end_percent, negative=None):
        from .native_anchor import build
        return (build(model, positive, negative, cfg, native_size, detail_gain, start_percent, end_percent),)


class IdentityLinkBias:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL", {"tooltip": "A model that sees its reference picture in the attention: FLUX Kontext, FLUX.2, Klein, Qwen-Image-Edit, Qwen-Image 2.1, Krea 2, Ideogram 4.6, MiniMax H3."}),
            "strength": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.001, "round": 0.0001, "tooltip": "How far each face token is moved towards the reference in every layer. 0 = automatic, 1.5 / (blocks x steps), which is about 0.02 for Klein at 4 steps. Higher = more alike, then a pasted look."}),
            "key_share": ("FLOAT", {"default": 0.8, "min": 0.1, "max": 1.0, "step": 0.05, "tooltip": "Which part of a face token's attention to the reference picks the tokens it is tied to. Lower = only the strongest matches; higher = a wider area of the reference."}),
            "reference": ("INT", {"default": 1, "min": 1, "max": 16, "tooltip": "Which reference picture holds the face, in the order they were added."}),
        }, "optional": {
            "face_landmarks": ("FACE_LANDMARKS", {"tooltip": "From ComfyUI's MediaPipe Face Landmarker, run on the reference picture at the shape it is encoded in."}),
            "keypoint_masks": ("MASK", {"tooltip": "Instead of landmarks: a batch of masks on the reference picture, one per feature (left eye, right eye, nose, mouth). Also works for animals and objects."}),
            "face": ("INT", {"default": 0, "min": 0, "max": 31, "tooltip": "Which detected face, when there are several."}),
            "match_block": ("INT", {"default": -1, "min": -1, "max": 200, "tooltip": "The block whose attention finds the face. -1 = the middle one."}),
            "start_percent": _pct(0.0, "Where in the run the bias begins. The first step only looks for the face."),
            "end_percent": _pct(1.0, "Where it ends."),
        }}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "ZLD/model_patches"
    DESCRIPTION = ("FreeID (arXiv 2612.43222): keeps a face like its reference. Finds the generated tokens that draw the face and strengthens, only for "
                   "them, the attention they already pay to the matching reference tokens, by a fixed small amount in every layer. No training.")

    def patch(self, model, strength, key_share, reference, face_landmarks=None, keypoint_masks=None, face=0, match_block=-1, start_percent=0.0, end_percent=1.0):
        from .identity_link import apply_identity_link, masks_from_landmarks
        if keypoint_masks is not None:
            masks = keypoint_masks if keypoint_masks.ndim == 3 else keypoint_masks[None]
        elif face_landmarks is not None:
            masks = masks_from_landmarks(face_landmarks, face)
        else:
            raise ValueError("Identity Link Bias: connect face_landmarks (MediaPipe Face Landmarker on the reference picture) or keypoint_masks.")
        return (apply_identity_link(model, masks, strength, key_share, reference, match_block, start_percent, end_percent)[0],)


def _inl_files():
    import folder_paths
    try:
        return folder_paths.get_filename_list("inl")
    except Exception:
        return []


class InLApply:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL", {"tooltip": "The FLUX.2 Klein base model the layer was trained on. Sample at cfg 1."}),
            "layer": (_inl_files(), {"tooltip": "A file in models/inl, from InL Train or in the authors' format."}),
            "alpha": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 2.0, "step": 0.01, "tooltip": "Strength of the fed-back features. The paper uses 0.35 on photographs, 0.5 at 16 steps or fewer, 0.65 for following complex prompts. 0 = the plain model."}),
            "start_percent": _pct(0.0, "Where in the run the layer begins. The first step has nothing to feed back yet."),
            "end_percent": _pct(1.0, "Where it ends."),
        }}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "ZLD/model_patches"
    DESCRIPTION = ("InL (arXiv 2612.44509): feeds the model's deep features from one step into the next through one trained layer, for results close to "
                   "guided sampling at cfg 1, so at half the cost. FLUX.2 Klein base. Needs a layer file; see InL Train.")

    def patch(self, model, layer, alpha, start_percent, end_percent):
        import folder_paths
        from .input_layer import apply_inl
        return (apply_inl(model, folder_paths.get_full_path_or_raise("inl", layer), alpha, start_percent, end_percent),)


class InLTrain:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL", {"tooltip": "FLUX.2 Klein base, 4B or 9B. It is not changed."}),
            "latents": ("LATENT", {"tooltip": "The training pictures, encoded with the model's VAE. A batch, or a list from a folder loader when sizes differ."}),
            "positive": ("CONDITIONING", {"tooltip": "One caption per picture, or one for all."}),
            "name": ("STRING", {"default": "my_inl", "tooltip": "File name in models/inl."}),
            "steps": ("INT", {"default": 6000, "min": 1, "max": 1000000, "tooltip": "Training steps. The authors ran 6,000 with 64 pictures each; expect less from fewer pictures."}),
            "accumulate": ("INT", {"default": 4, "min": 1, "max": 256, "tooltip": "Pictures per step. Higher = steadier learning, proportionally slower."}),
            "learning_rate": ("FLOAT", {"default": 3e-4, "min": 1e-6, "max": 1e-1, "step": 1e-5, "round": 1e-6, "tooltip": "The authors' value. Lower it if the loss rises."}),
            "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff, "tooltip": "Order of the pictures, noise and times."}),
        }, "optional": {
            "save_memory": ("BOOLEAN", {"default": True, "tooltip": "Recompute blocks in the backward pass: much less memory, about a third slower."}),
        }}

    INPUT_IS_LIST = True
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("report",)
    FUNCTION = "train"
    OUTPUT_NODE = True
    CATEGORY = "ZLD/utils"
    DESCRIPTION = "Trains the one-matrix input layer of InL Apply on your own pictures. The model stays frozen; the file is about 100 MB."

    def train(self, model, latents, positive, name, steps, accumulate, learning_rate, seed, save_memory=(True,)):
        from .input_layer import train_inl
        lats = [l["samples"] for l in latents]
        conds = [c for p in positive for c in p]
        out = train_inl(model[0], lats, conds, name[0], steps[0], accumulate[0], learning_rate[0], seed=seed[0], checkpointing=save_memory[0])
        text = f"saved {out[0]}" + (f"\nloss {sum(out[1][:20]) / max(1, len(out[1][:20])):.4f} at the start, {sum(out[1][-20:]) / max(1, len(out[1][-20:])):.4f} at the end" if out[1] else "")
        return {"ui": {"text": [text]}, "result": (text,)}


class SamplerCheck:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}, "optional": {
            "sampler": ("SAMPLER", {"tooltip": "Run on problems whose exact answer is known: one fixed picture, a straight line and bell curves. Takes seconds and no model."}),
            "sigmas": ("SIGMAS", {"tooltip": "Checked for order, end point, repeated values and steps that are far larger than the rest."}),
            "model": ("MODEL", {"tooltip": "Only its time shift is read, to compare with the schedule's."}),
        }}

    RETURN_TYPES = ("STRING", "BOOLEAN")
    RETURN_NAMES = ("report", "ok")
    FUNCTION = "check"
    OUTPUT_NODE = True
    CATEGORY = "ZLD/utils"
    DESCRIPTION = ("Tests a sampler and a schedule against problems with an exact answer, before you blame the model: does the sampler land where it "
                   "should, does the error shrink with more steps, does a random sampler keep the right spread.")

    def check(self, sampler=None, sigmas=None, model=None):
        from .sampler_oracles import report
        if sampler is None and sigmas is None:
            raise ValueError("Sampler Check: connect a sampler, a schedule or both.")
        text, good = report(sampler, sigmas, model)
        return {"ui": {"text": [text]}, "result": (text, good)}


NODE_CLASS_MAPPINGS.update({"NativeAnchorGuider": NativeAnchorGuiderNode, "IdentityLinkBias": IdentityLinkBias, "InLApply": InLApply, "InLTrain": InLTrain,
                            "SamplerCheck": SamplerCheck})
NODE_DISPLAY_NAME_MAPPINGS.update({"NativeAnchorGuider": "Native Anchor Guider (REG)", "IdentityLinkBias": "Identity Link Bias (FreeID)", "InLApply": "InL Apply",
                                   "InLTrain": "InL Train", "SamplerCheck": "Sampler Check"})


# :: ================================================================================================================
# :: Variety Mix (MOSAIC)
# :: ================================================================================================================

class VarietyRecord:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "images": ("IMAGE", {"tooltip": "Pictures of one prompt made with one setting. The paper uses 16 per prompt and setting."}),
            "clip_vision": ("CLIP_VISION", {"tooltip": "The model that judges which pictures are alike. DINOv2 is what the paper uses. Keep one model per menu."}),
            "menu": ("STRING", {"default": "my_menu", "tooltip": "Name of the collection in output/zld_variety."}),
            "setting": ("STRING", {"default": "tuned", "tooltip": "Name of the setting that made these pictures, e.g. tuned, base, lora 0.75."}),
            "prompt": ("STRING", {"default": "", "multiline": True, "tooltip": "The prompt, only used to keep prompts apart. Every setting needs the same prompts."}),
            "correct": ("STRING", {"default": "all", "tooltip": "all, or one yes / no per picture: which ones show what was asked for. Can come from a vision model's answers. Wrong pictures don't count as variety."}),
            "replace": ("BOOLEAN", {"default": False, "tooltip": "Drop what was recorded before for this setting and prompt instead of adding to it."}),
        }}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("report",)
    FUNCTION = "record"
    OUTPUT_NODE = True
    CATEGORY = "ZLD/utils"
    DESCRIPTION = "Records how varied and how correct a setting's pictures are, for Variety Plan (MOSAIC, arXiv 2612.44956)."

    def record(self, images, clip_vision, menu, setting, prompt, correct, replace):
        from .variety_mix import parse_correct, record
        ok = parse_correct(correct, len(images))
        out = clip_vision.encode_image(images)
        emb = getattr(out, "image_embeds", None)
        if emb is None:
            emb = out.last_hidden_state[:, 0]
        n, good = record(emb, ok, menu, setting, prompt, replace)
        text = f"{menu} / {setting}: {n} pictures for this prompt, {good} correct"
        return {"ui": {"text": [text]}, "result": (text,)}


class VarietyPlan:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "menu": ("STRING", {"default": "my_menu", "tooltip": "The collection recorded with Variety Record."}),
            "tuned": ("STRING", {"default": "tuned", "tooltip": "The setting you use now. The plan may be at most allowed_drop less accurate."}),
            "base": ("STRING", {"default": "base", "tooltip": "The untuned model's setting, for the variety the tuning has cost. May be empty."}),
            "grid": ("INT", {"default": 8, "min": 1, "max": 64, "tooltip": "Pictures per prompt that the plan shares out. Needs at least this many recorded per setting and prompt."}),
            "allowed_drop": ("FLOAT", {"default": 0.02, "min": 0.0, "max": 1.0, "step": 0.005, "tooltip": "How much accuracy may be given up for variety. 0.02 = two points."}),
            "alike": ("FLOAT", {"default": 0.34, "min": 0.01, "max": 1.5, "step": 0.01, "tooltip": "Cosine distance below which two pictures count as the same idea. 0.34 is the paper's value for DINOv2; other models need another."}),
        }}

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("shares", "report")
    FUNCTION = "plan"
    OUTPUT_NODE = True
    CATEGORY = "ZLD/utils"
    DESCRIPTION = "Works out how many pictures of a grid each setting should make, for the most different correct pictures at the same cost."

    @classmethod
    def IS_CHANGED(cls, **k):
        return float("nan")

    def plan(self, menu, tuned, base, grid, allowed_drop, alike):
        from . import variety_mix as v
        names, rows = v.tabulate(v.load(menu), alike)
        if not rows:
            raise ValueError(f"Variety Plan: the menu '{menu}' has no prompt that every setting has pictures for. Recorded settings: {', '.join(names) or 'none'}.")
        shares, cov, acc, table, _ = v.plan(names, rows, grid, tuned, base, allowed_drop)
        lines = [f"{len(rows)} prompts, {grid} pictures each", "setting: different correct pictures, accuracy"]
        lines += [f"  {s}: {c:.2f}, {100 * a:.0f}%" for s, c, a in table]
        text = ", ".join(f"{s}: {n}" for s, n in shares.items())
        lines.append(f"best mix ({text}): {cov:.2f}, {100 * acc:.0f}%")
        if base in names and base != tuned:
            d = v.debt(rows, tuned, base, grid)
            lines.append(f"variety debt: {d[1]:.2f} of {d[0]:.2f} different correct pictures are left after tuning ({d[2]} prompts)" if d
                         else "variety debt: the base has too few correct pictures to measure it")
        out = "\n".join(lines)
        return {"ui": {"text": [out]}, "result": (text, out)}


class VarietyMix:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "settings": ("STRING", {"default": "tuned\nhalf | lora=0.5\nbase | lora=0\nreworded | rewrite", "multiline": True, "tooltip": "One setting per line: name | lora=strength | cfg=value | rewrite. Leave out what stays as it is."}),
            "shares": ("STRING", {"default": "tuned: 5, base: 3", "tooltip": "How many pictures each setting makes. Connect Variety Plan, or type it."}),
            "prompt": ("STRING", {"default": "", "multiline": True}),
            "cfg": ("FLOAT", {"default": 3.5, "min": 0.0, "max": 30.0, "step": 0.1, "tooltip": "For settings that don't give their own."}),
            "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff, "control_after_generate": True, "tooltip": "First seed; every picture gets the next one."}),
        }, "optional": {
            "rewrites": ("STRING", {"default": "", "multiline": True, "tooltip": "Reworded prompts, one per line, for settings marked rewrite."}),
        }}

    RETURN_TYPES = ("STRING", "FLOAT", "FLOAT", "INT", "STRING")
    RETURN_NAMES = ("prompt", "lora_strength", "cfg", "seed", "setting")
    OUTPUT_IS_LIST = (True,) * 5
    FUNCTION = "expand"
    CATEGORY = "ZLD/utils"
    DESCRIPTION = "Turns the plan into one row per picture. The nodes behind it run once for every row, each with its own prompt, LoRA strength, cfg and seed."

    def expand(self, settings, shares, prompt, cfg, seed, rewrites=""):
        from .variety_mix import expand, parse_settings, parse_shares
        rows = expand(parse_settings(settings), parse_shares(shares), prompt, rewrites, cfg, seed)
        return tuple(list(c) for c in zip(*rows)) if rows else ([], [], [], [], [])


NODE_CLASS_MAPPINGS.update({"VarietyRecord": VarietyRecord, "VarietyPlan": VarietyPlan, "VarietyMix": VarietyMix})
NODE_DISPLAY_NAME_MAPPINGS.update({"VarietyRecord": "Variety Record", "VarietyPlan": "Variety Plan (MOSAIC)", "VarietyMix": "Variety Mix"})


# :: ================================================================================================================
# :: Chunked video drift, Split-GN decode, seamless upscale
# :: ================================================================================================================

class DriftReport:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "images": ("IMAGE", {"tooltip": "The joined video, or one new clip with the clip before it in previous."}),
            "clip_frames": ("INT", {"default": 0, "min": 0, "max": 100000, "tooltip": "Frames per clip, to find the joins. 0 = one clip."}),
            "overlap": ("INT", {"default": 0, "min": 0, "max": 1000, "tooltip": "How many frames at the start of a clip repeat the end of the clip before. Repeated frames show the same thing, so any difference is drift; without them the two sides of the join are compared."}),
            "limit": ("FLOAT", {"default": 3.0, "min": 0.1, "max": 100.0, "step": 0.1, "tooltip": "Colour or brightness change (CIE Lab units) at a join that counts as drift. Around 2 is just visible side by side. Lower = stricter."}),
            "texture_limit": ("FLOAT", {"default": 25.0, "min": 1.0, "max": 1000.0, "step": 1.0, "tooltip": "Change of fine texture at a join, in percent, that counts as drift (sharpening or blurring)."}),
            "slope_limit": ("FLOAT", {"default": 1.0, "min": 0.05, "max": 100.0, "step": 0.05, "tooltip": "Slow slide per clip over the whole video that counts as drift, in Lab units. Catches small steps that add up."}),
            "stop": ("BOOLEAN", {"default": False, "tooltip": "When drift is found, stop everything that hangs on the images output, so the next clip isn't built on a bad one."}),
        }, "optional": {
            "previous": ("IMAGE", {"tooltip": "The clip before, when images holds only the new clip."}),
            "mask": ("MASK", {"tooltip": "Measure only here, e.g. on the background or a face."}),
            "ignore": ("STRING", {"default": "", "tooltip": "Frames to leave out, e.g. 120-140 for a planned light change."}),
        }}

    RETURN_TYPES = ("IMAGE", "IMAGE", "STRING", "STRING", "BOOLEAN")
    RETURN_NAMES = ("images", "graph", "report", "measurements", "drift")
    FUNCTION = "check"
    OUTPUT_NODE = True
    CATEGORY = "ZLD/utils"
    DESCRIPTION = ("Measures how colour, black and white point, contrast and fine texture slide from clip to clip in a video made in chunks, and can stop "
                   "the run when they do.")

    def check(self, images, clip_frames, overlap, limit, texture_limit, slope_limit, stop, previous=None, mask=None, ignore=""):
        from . import drift_guard as d
        r = d.analyse(images, clip_frames, overlap, previous, mask, ignore, limit, texture_limit, slope_limit)
        out = images
        if stop and r["drift"]:
            from comfy_execution.graph_utils import ExecutionBlocker
            out = ExecutionBlocker("Drift Report stopped the run:\n" + r["text"])
        return {"ui": {"text": [r["text"]]}, "result": (out, d.graph(r), r["text"], d.as_json(r), bool(r["drift"]))}


class DriftCorrect:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "images": ("IMAGE", {"tooltip": "The clip to correct."}),
            "overlap": ("INT", {"default": 1, "min": 0, "max": 1000, "tooltip": "How many frames it shares with the end of previous (and the start of following). 0 = they only touch."}),
            "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "1 = meet the other clip fully, 0 = off."}),
            "max_change": ("FLOAT", {"default": 10.0, "min": 0.0, "max": 100.0, "step": 0.5, "tooltip": "Most that any brightness or colour level may be moved, in Lab units. Keeps a wrong match from doing harm."}),
            "let_go": ("INT", {"default": 0, "min": 0, "max": 100000, "tooltip": "Fade the correction out over this many frames. 0 = keep it for the whole clip. Use it when the light is meant to change."}),
        }, "optional": {
            "previous": ("IMAGE", {"tooltip": "The clip before; this clip's start is matched to its end."}),
            "following": ("IMAGE", {"tooltip": "Footage that comes after; this clip's end is matched to its start."}),
            "mask": ("MASK", {"tooltip": "Measure only here. The correction still covers the whole picture."}),
        }}

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("images", "report")
    FUNCTION = "correct"
    CATEGORY = "ZLD/utils"
    DESCRIPTION = ("Takes the colour and brightness step out of a join with one fixed curve per clip. A finishing touch: it can't bring back crushed "
                   "detail, and clean anchor frames while generating do more.")

    def correct(self, images, overlap, strength, max_change, let_go, previous=None, following=None, mask=None):
        from .drift_guard import correct
        if previous is None and following is None:
            raise ValueError("Drift Correct: connect previous, following or both.")
        out, note = correct(images, previous, following, overlap, strength, max_change, let_go, mask)
        return {"ui": {"text": [note]}, "result": (out, note)}


class SplitGNVAEDecode:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "samples": ("LATENT", {"tooltip": "The edited picture."}),
            "source_latent": ("LATENT", {"tooltip": "The picture before the edit, encoded at the same size."}),
            "vae": ("VAE", {"tooltip": "A picture VAE with GroupNorm in its decoder: SDXL, SD3, Flux, FLUX.2. Others have no such leak and get their plain decode."}),
            "low": ("FLOAT", {"default": 0.12, "min": 0.0, "max": 2.0, "step": 0.01, "tooltip": "Latent change below which a place counts as untouched. Raise it when the background still shifts, lower it when a soft edit loses its edge."}),
            "ramp": ("FLOAT", {"default": 0.15, "min": 0.01, "max": 2.0, "step": 0.01, "tooltip": "How gradually a place goes from untouched to edited above that."}),
            "source_detail": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "With source_image: how much of the fine detail that the VAE loses is put back where nothing changed."}),
            "tile": ("INT", {"default": 0, "min": 0, "max": 512, "step": 8, "tooltip": "Tile size in latent cells for less memory. 0 = the whole picture at once."}),
        }, "optional": {
            "mask": ("MASK", {"tooltip": "Where the edit is. Added to what the latents show."}),
            "source_image": ("IMAGE", {"tooltip": "The original pixels, for source_detail."}),
        }}

    RETURN_TYPES = ("IMAGE", "MASK", "STRING")
    RETURN_NAMES = ("image", "edited", "report")
    FUNCTION = "decode"
    CATEGORY = "ZLD/latent"
    DESCRIPTION = ("Decodes an edited picture without letting the edit shift the colours of the rest (CausalFlow, arXiv 2612.43195): outside the edit, the "
                   "decoder's GroupNorm layers use the statistics of the source picture. Feed edited into the next turn's mask.")

    def decode(self, samples, source_latent, vae, low, ramp, source_detail, tile, mask=None, source_image=None):
        from .split_gn import decode
        px, env, note = decode(vae, samples["samples"], source_latent["samples"], mask, source_image, source_detail, low, ramp, tile)
        return {"ui": {"text": [note]}, "result": (px, env, note)}


class SeamlessLatentUpscale:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "samples": ("LATENT", {"tooltip": "An LTX-2.x video latent. A joint latent works too; only its video is enlarged."}),
            "upscale_model": ("LATENT_UPSCALE_MODEL", {"tooltip": "LTX-2's spatial latent upscaler."}),
            "vae": ("VAE", {"tooltip": "The LTX-2 video VAE."}),
            "wrap_time": ("BOOLEAN", {"default": True, "tooltip": "The last frame leads into the first (a looping video)."}),
            "wrap_width": ("BOOLEAN", {"default": True, "tooltip": "The right edge continues at the left (a 360 degree panorama or a tiling texture)."}),
        }}

    RETURN_TYPES = ("LATENT",)
    FUNCTION = "upscale"
    CATEGORY = "ZLD/latent"
    DESCRIPTION = ("LTX-2's latent upscaler for looping and 360 degree video (OmniEnv360, arXiv 2612.44450): the convolutions wrap around, and every "
                   "GroupNorm keeps the statistics of the ordinary run, so colours don't shift.")

    def upscale(self, samples, upscale_model, vae, wrap_time, wrap_width):
        from .object_sound import seamless_upscale
        x = samples["samples"]
        out = {k: v for k, v in samples.items() if k != "noise_mask"}
        if getattr(x, "is_nested", False):
            import comfy.nested_tensor
            parts = x.unbind()
            out["samples"] = comfy.nested_tensor.NestedTensor((seamless_upscale(parts[0], upscale_model, vae, wrap_time, wrap_width),) + tuple(parts[1:]))
        else:
            out["samples"] = seamless_upscale(x, upscale_model, vae, wrap_time, wrap_width)
        return (out,)


NODE_CLASS_MAPPINGS.update({"DriftReport": DriftReport, "DriftCorrect": DriftCorrect, "SplitGNVAEDecode": SplitGNVAEDecode, "SeamlessLatentUpscale": SeamlessLatentUpscale})
NODE_DISPLAY_NAME_MAPPINGS.update({"DriftReport": "Drift Report", "DriftCorrect": "Drift Correct", "SplitGNVAEDecode": "Split-GN VAE Decode",
                                   "SeamlessLatentUpscale": "Seamless Latent Upscale (LTX-2)"})


# :: ================================================================================================================
# :: LumiOmini, Drag Edges, depth alignment
# :: ================================================================================================================

class LumiOminiLamp:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "x": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.005, "tooltip": "Where the lamp is in the picture, from the left edge."}),
            "y": ("FLOAT", {"default": 0.4, "min": 0.0, "max": 1.0, "step": 0.005, "tooltip": "From the top edge."}),
            "stops": ("FLOAT", {"default": 0.0, "min": -10.0, "max": 10.0, "step": 0.25, "tooltip": "Brightness afterwards, in camera stops: +1 is twice as bright, -1 half."}),
            "colour": ("STRING", {"default": "#ffffff", "tooltip": "Light colour afterwards, e.g. #ffb46b for a warm bulb."}),
            "on_before": ("BOOLEAN", {"default": True, "tooltip": "The lamp is lit in the picture you start from."}),
            "on_after": ("BOOLEAN", {"default": True, "tooltip": "The lamp is lit in the result."}),
        }, "optional": {
            "lamps": ("LUMI_LAMPS", {"tooltip": "Other lamps, to use several at once."}),
            "move_x": ("FLOAT", {"default": -1.0, "min": -1.0, "max": 1.0, "step": 0.005, "tooltip": "New position from the left. -1 = it stays."}),
            "move_y": ("FLOAT", {"default": -1.0, "min": -1.0, "max": 1.0, "step": 0.005, "tooltip": "New position from the top. -1 = it stays."}),
            "depth": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 10000.0, "step": 0.01, "tooltip": "Distance from the camera in the units of the depth map. 0 = read it from the depth map at the lamp."}),
            "depth_scale": ("FLOAT", {"default": 1.0, "min": 0.05, "max": 20.0, "step": 0.05, "tooltip": "Moves the lamp nearer (below 1) or further away (above 1) in the result."}),
        }}

    RETURN_TYPES = ("LUMI_LAMPS",)
    RETURN_NAMES = ("lamps",)
    FUNCTION = "add"
    CATEGORY = "ZLD/conditioning"
    DESCRIPTION = "One lamp for LumiOmini Relight: where it is, and its brightness, colour and place afterwards. Chain several."

    def add(self, x, y, stops, colour, on_before, on_after, lamps=None, move_x=-1.0, move_y=-1.0, depth=0.0, depth_scale=1.0):
        return (list(lamps or []) + [{"x": x, "y": y, "depth": depth, "to_x": move_x, "to_y": move_y, "depth_scale": depth_scale, "stops": stops,
                                      "colour": colour, "on_before": on_before, "on_after": on_after}],)


class LumiOminiRelight:
    @classmethod
    def INPUT_TYPES(cls):
        import folder_paths
        return {"required": {
            "model": ("MODEL", {"tooltip": "FLUX.2 [klein] base 4B."}),
            "clip": ("CLIP", {"tooltip": "Its text encoder. The prompt is the one sentence the model was trained with."}),
            "vae": ("VAE", {"tooltip": "The FLUX.2 VAE."}),
            "image": ("IMAGE", {"tooltip": "The photo. Trained at 512 x 768; about that many pixels works best, larger is allowed."}),
            "da3_geometry": ("DA3_GEOMETRY", {"tooltip": "Depth Anything 3 on the same photo. Multi-view mode also gives the lens; otherwise 60 degrees is assumed."}),
            "lamps": ("LUMI_LAMPS", {"tooltip": "From LumiOmini Lamp."}),
            "checkpoint": (folder_paths.get_filename_list("loras"), {"tooltip": "lumiomini_g2_ft.safetensors in models/loras."}),
            "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05, "tooltip": "Strength of the relighting LoRA. Lower keeps more of the photo and less of the new light."}),
            "steps": ("INT", {"default": 32, "min": 1, "max": 200, "tooltip": "Steps of the schedule this node returns."}),
        }}

    RETURN_TYPES = ("MODEL", "CONDITIONING", "SIGMAS", "LATENT", "IMAGE", "STRING")
    RETURN_NAMES = ("model", "positive", "sigmas", "latent", "light_fields", "report")
    FUNCTION = "relight"
    CATEGORY = "ZLD/conditioning"
    DESCRIPTION = ("LumiOmini (arXiv 2612.43471): switch lamps in a photo on and off, dim, tint and move them. The light of every lamp is worked out on "
                   "four planes of the depth map, before and after, and given to the model as references. Sample with cfg 1 and euler.")

    def relight(self, model, clip, vae, image, da3_geometry, lamps, checkpoint, strength, steps):
        import comfy.utils
        import folder_paths
        from .lumi_omini import PROMPT, apply_relight
        px = image[:1, ..., :3]
        h, w = (max(16, s // 16 * 16) for s in px.shape[1:3])
        if (h, w) != tuple(px.shape[1:3]):
            px = comfy.utils.common_upscale(px.movedim(-1, 1), w, h, "area", "disabled").movedim(1, -1)
        z = vae.encode(px)
        sd = comfy.utils.load_torch_file(folder_paths.get_full_path_or_raise("loras", checkpoint), safe_load=True)
        pos = clip.encode_from_tokens_scheduled(clip.tokenize(PROMPT))
        m, pos, sig, show, text = apply_relight(model, pos, z, da3_geometry, lamps, sd, strength, steps)
        return (m, pos, sig, {"samples": torch.zeros_like(z)}, show, text)


class DragEdges:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE", {"tooltip": "An edge or line picture (Canny, lineart, scribble): white lines on black."}),
            "drags": ("ZLD_DRAGS", {"tooltip": "Draw where parts of the edges should go. Shift + click pins a point that must stay."}),
            "mode": (["points", "line", "region"], {"default": "points", "tooltip": "points: the edges around each handle follow it, less with distance. line: bends one line (the masked one) through the new points. region: moves everything in the mask as one stiff piece, with turning and scaling when you drag two or more handles."}),
            "width": ("INT", {"default": 0, "min": 0, "max": 4096, "tooltip": "Drawing board only. 0 = the shape of the picture."}),
            "height": ("INT", {"default": 0, "min": 0, "max": 4096, "tooltip": "Drawing board only. 0 = the shape of the picture."}),
            "frames": ("INT", {"default": 1, "min": 1, "max": 1024, "tooltip": "1 = the finished drag. More = the way there as a video, for ControlNets on video models."}),
            "timing": (["even speed", "as drawn"], {"default": "even speed", "tooltip": "For more than one frame: constant speed, or the speed of your hand."}),
        }, "optional": {
            "mask": ("MASK", {"tooltip": "Which edges may move. Needed for line; without it, region moves everything."}),
        }}

    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("edges", "changed")
    FUNCTION = "drag"
    CATEGORY = "ZLD/conditioning"
    DESCRIPTION = ("Drag the lines of an edge map instead of the photo (CannyDrag, arXiv 2612.43825), then redraw the photo from the new edges with any "
                   "edge ControlNet or edit model.")

    def drag(self, image, drags, mode, width, height, frames, timing, mask=None):
        from .edge_drag import drag_edges
        w, h, _ = _drag_canvas(width, height, frames, image, None)
        px = image[:1]
        out, changed = drag_edges(px, drags, mode, mask, frames, timing)
        import os, uuid, folder_paths
        from PIL import Image
        im = Image.fromarray((px[0, ..., :3].clamp(0, 1) * 255).round().byte().cpu().numpy())
        im.thumbnail((1024, 1024))
        name = f"zld_drag_{uuid.uuid4().hex[:12]}.jpg"
        os.makedirs(folder_paths.get_temp_directory(), exist_ok=True)
        im.save(os.path.join(folder_paths.get_temp_directory(), name), quality=88)
        return {"ui": {"zld_drag_size": [w, h], "zld_drag_frames": [frames], "zld_drag_picture": [name]}, "result": (out, changed)}


class AlignDepthViews:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "da3_geometry": ("DA3_GEOMETRY", {"tooltip": "Depth and cameras of two or more overlapping views: Depth Anything 3 in multi-view mode, or GenMap Geometry."}),
            "images": ("IMAGE", {"tooltip": "The same views."}),
            "grid": ("INT", {"default": 64, "min": 4, "max": 256, "tooltip": "How fine the correction is: cells along the longer side. Higher follows small errors, and noise too."}),
            "steps": ("INT", {"default": 300, "min": 10, "max": 5000, "tooltip": "Fitting steps. More = closer agreement; it levels off."}),
            "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "How much of the correction is applied."}),
            "neighbours": ("INT", {"default": 4, "min": 1, "max": 32, "tooltip": "How many other views each view is matched with. More = steadier, slower."}),
        }, "optional": {
            "optical_flow": ("OPTICAL_FLOW", {"tooltip": "ComfyUI's optical flow model (RAFT). Finds matches where plain patch matching fails. Without it, a built-in patch matcher is used."}),
            "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffff, "tooltip": "Which matches are held back to measure the result."}),
        }}

    RETURN_TYPES = ("DA3_GEOMETRY", "STRING")
    RETURN_NAMES = ("da3_geometry", "report")
    FUNCTION = "align"
    CATEGORY = "ZLD/utils"
    DESCRIPTION = ("TerraAlign (TerraWeld, arXiv 2612.42213): bends the depth maps of several views with a smooth correction until matching points meet in "
                   "space, so that walls no longer double. The cameras stay as they are.")

    def align(self, da3_geometry, images, grid, steps, strength, neighbours, optical_flow=None, seed=0):
        import comfy.model_management as mm
        from .surfshot import parse_geometry
        from .terra_align import align
        d0 = da3_geometry["depth"]
        H, W = d0.shape[-2:]
        if len(images) != len(d0):
            raise ValueError(f"Align Depth Views: {len(images)} pictures but {len(d0)} depth maps. Connect the pictures the geometry was made from.")
        dev = mm.get_torch_device()
        d, K, E, sky = parse_geometry(da3_geometry, H, W)
        flow = None
        if optical_flow is not None:
            from comfy_extras.void_noise_warp import RaftOpticalFlow
            mm.load_model_gpu(optical_flow)
            raft = RaftOpticalFlow(optical_flow.model)

            def flow(a, b):
                return raft(a, b).movedim(0, -1)
        with torch.inference_mode(False):
            c = lambda t: None if t is None else t.clone().to(dev)
            out, text = align(images[..., :3].clone().float().to(dev), c(d), c(K), c(E), c(sky), flow, grid, steps, neighbours=neighbours, strength=strength, seed=seed)
        g = dict(da3_geometry)
        g["depth"] = out.detach().to(d0)
        return {"ui": {"text": [text]}, "result": (g, text)}


NODE_CLASS_MAPPINGS.update({"LumiOminiLamp": LumiOminiLamp, "LumiOminiRelight": LumiOminiRelight, "DragEdges": DragEdges, "AlignDepthViews": AlignDepthViews})
NODE_DISPLAY_NAME_MAPPINGS.update({"LumiOminiLamp": "LumiOmini Lamp", "LumiOminiRelight": "LumiOmini Relight", "DragEdges": "Drag Edges (CannyDrag)",
                                   "AlignDepthViews": "Align Depth Views (TerraAlign)"})


# :: ================================================================================================================
# :: Stem Fission, lyric length, object sound
# :: ================================================================================================================

class StemFission:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "audio": ("AUDIO", {"tooltip": "A song, mono or stereo, any sample rate."}),
            "model": (["v1-Small", "v1-Large"], {"default": "v1-Small", "tooltip": "Small: 1.8 GB of files, about 4 GB of video memory. Large: 4.1 GB and about 7 GB, cleaner. From huggingface.co/facebook/stem-fission into models/stem_fission."}),
            "quality": (["default", "medium", "high", "highest"], {"default": "default", "tooltip": "More passes and more overlap between the pieces. Each level is slower and a little cleaner."}),
        }}

    RETURN_TYPES = ("AUDIO",) * 4
    RETURN_NAMES = ("vocals", "drums", "bass", "other")
    FUNCTION = "split"
    CATEGORY = "ZLD/utils"
    DESCRIPTION = "Splits a song into vocals, drums, bass and the rest with Meta's Stem Fission models (MIT)."

    def split(self, audio, model, quality):
        from .stem_fission import separate
        r = separate(audio, model, None, quality)
        return tuple(r[k] for k in self.RETURN_NAMES)


class StemFissionDereverb:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "audio": ("AUDIO", {"tooltip": "Singing or speech with room sound. Split vocals from the music first."}),
            "quality": (["default", "medium", "high", "highest"], {"default": "default", "tooltip": "More passes and more overlap between the pieces. Each level is slower and a little cleaner."}),
        }}

    RETURN_TYPES = ("AUDIO", "AUDIO")
    RETURN_NAMES = ("vocals", "reverb")
    FUNCTION = "split"
    CATEGORY = "ZLD/utils"
    DESCRIPTION = "Takes the reverb out of a voice (Stem Fission dereverb-v1-Large). A dry voice is a better reference for voice and lip-sync models."

    def split(self, audio, quality):
        from .stem_fission import separate
        r = separate(audio, "dereverb-v1-Large", None, quality)
        return tuple(r[k] for k in self.RETURN_NAMES)


class ACELyricLength:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "caption": ("STRING", {"default": "", "multiline": True, "tooltip": "The style text of the song."}),
            "lyrics": ("STRING", {"default": "", "multiline": True, "tooltip": "The lyrics, with [verse] and [chorus] tags."}),
            "seconds": ("FLOAT", {"default": 180.0, "min": 0.0, "max": 1200.0, "step": 1.0, "tooltip": "Length of the song, to judge the pace."}),
            "max_characters": ("INT", {"default": 8192, "min": 4096, "max": 12288, "step": 256, "tooltip": "How much of the caption and lyrics the planner may read. ComfyUI stops at 4096 and drops the rest without a word."}),
        }, "optional": {
            "clip": ("CLIP", {"tooltip": "ACE Music Flash's text encoder. The returned one reads max_characters; connecting it also gives exact counts."}),
        }}

    RETURN_TYPES = ("CLIP", "STRING", "BOOLEAN", "STRING", "STRING")
    RETURN_NAMES = ("clip", "report", "fits", "caption", "lyrics")
    FUNCTION = "check"
    OUTPUT_NODE = True
    CATEGORY = "ZLD/conditioning"
    DESCRIPTION = ("Long lyrics for ACE Music Flash (LyricStretch): raises the length at which the lyrics are silently cut, and says whether the song fits, where the "
                   "singer stops reading and how rushed it will be.")

    def check(self, caption, lyrics, seconds, max_characters, clip=None):
        from .lyric_length import report, stretch
        out = None if clip is None else stretch(clip, max_characters)
        text, fits, _ = report(caption, lyrics, seconds, max_characters, clip)
        return {"ui": {"text": [text]}, "result": (out, text, fits, caption, lyrics)}


class ObjectSound:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "positive": ("CONDITIONING", {"tooltip": "One sentence with only this object's sound, e.g. 'a dog barking twice, close, dry'. Encode it like the main prompt, including LTXV Conditioning."}),
            "name": ("STRING", {"default": "dog", "tooltip": "For the report."}),
            "kind": (["object", "background"], {"default": "object", "tooltip": "object: hears what its mask covers and is placed there. background: hears what no object covers and comes from all around."}),
            "level_db": ("FLOAT", {"default": 0.0, "min": -60.0, "max": 24.0, "step": 0.5, "tooltip": "Loudness in the mix."}),
            "yaw": ("FLOAT", {"default": 0.0, "min": -180.0, "max": 180.0, "step": 1.0, "tooltip": "Direction when there is no mask: degrees to the right."}),
            "pitch": ("FLOAT", {"default": 0.0, "min": -90.0, "max": 90.0, "step": 1.0, "tooltip": "Direction when there is no mask: degrees up."}),
        }, "optional": {
            "mask": ("MASK", {"tooltip": "Where the object is, one frame or a video, e.g. from SAM 3. Without it the track hears the whole picture."}),
            "objects": ("OBJECT_SOUNDS", {"tooltip": "Other objects, to use several."}),
        }}

    RETURN_TYPES = ("OBJECT_SOUNDS",)
    RETURN_NAMES = ("objects",)
    FUNCTION = "add"
    CATEGORY = "ZLD/conditioning"
    DESCRIPTION = "One sound source of a video for Object Sound Guider: its sentence, its mask and its place in the mix. Chain several."

    def add(self, positive, name, kind, level_db, yaw, pitch, mask=None, objects=None):
        return (list(objects or []) + [{"positive": positive, "name": name, "background": kind == "background", "level": level_db, "yaw": yaw, "pitch": pitch, "mask": mask}],)


class ObjectSoundGuiderNode:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL", {"tooltip": "An LTX-2.x audio-video model."}),
            "positive": ("CONDITIONING", {"tooltip": "The prompt for the whole scene."}),
            "objects": ("OBJECT_SOUNDS", {"tooltip": "From Object Sound. Each adds a sound track, not a full model call."}),
            "video_cfg": ("FLOAT", {"default": 3.0, "min": 0.0, "max": 30.0, "step": 0.1, "tooltip": "Guidance of the picture. 1 for distilled models."}),
            "audio_cfg": ("FLOAT", {"default": 7.0, "min": 0.0, "max": 30.0, "step": 0.1, "tooltip": "Guidance of the ordinary sound track. 1 for distilled models."}),
            "object_cfg": ("FLOAT", {"default": 7.0, "min": 0.0, "max": 30.0, "step": 0.1, "tooltip": "Guidance of the object tracks. Higher = closer to the sentence, less room and nuance. 1 for distilled models."}),
            "mask_bias": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 4.0, "step": 0.1, "tooltip": "How much more a track listens to the middle of a soft mask than to its edge. 0 = the same everywhere above 0.1."}),
        }, "optional": {
            "negative": ("CONDITIONING", {"tooltip": "Not needed when all three cfg values are 1."}),
            "previous": ("LATENT", {"tooltip": "Second stage: the latent that the first stage's sampler returned, so that every track continues from its own result."}),
        }}

    RETURN_TYPES = ("GUIDER",)
    FUNCTION = "get_guider"
    CATEGORY = "ZLD/sampling/guiders"
    DESCRIPTION = ("Gives every object of an LTX-2 video its own sound track, in the same run and in time with the picture (OmniEnv360, arXiv 2612.44450). "
                   "The video and its ordinary sound stay exactly as they would be. Decode with Object Sound Mix.")

    def get_guider(self, model, positive, objects, video_cfg, audio_cfg, object_cfg, mask_bias, negative=None, previous=None):
        from .object_sound import build
        return (build(model, positive, negative, objects, video_cfg, audio_cfg, object_cfg, mask_bias, previous),)


class ObjectSoundMix:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "samples": ("LATENT", {"tooltip": "The output of the sampler that used Object Sound Guider."}),
            "audio_vae": ("VAE", {"tooltip": "The LTX-2 audio VAE."}),
            "objects": ("OBJECT_SOUNDS", {"tooltip": "The same objects as in the guider."}),
            "view": (["360 panorama", "flat picture"], {"default": "flat picture", "tooltip": "How a place in the mask becomes a direction. 360 panorama: the picture wraps around the listener. flat picture: it is a window in front."}),
            "field_of_view": ("FLOAT", {"default": 90.0, "min": 10.0, "max": 170.0, "step": 1.0, "tooltip": "flat picture: how many degrees the width covers. Wider = sounds spread further left and right."}),
            "follow": ("BOOLEAN", {"default": True, "tooltip": "Sounds move with their masks. Off = one fixed place per object, calmer when masks flicker."}),
        }}

    RETURN_TYPES = ("AUDIO", "AUDIO", "AUDIO", "STRING")
    RETURN_NAMES = ("stereo", "ambisonic", "tracks", "report")
    OUTPUT_IS_LIST = (False, False, True, False)
    FUNCTION = "mix"
    OUTPUT_NODE = True
    CATEGORY = "ZLD/utils"
    DESCRIPTION = ("Decodes the object tracks and places them around the listener: a stereo mix, a 4-channel ambisonic mix (first order, AmbiX) for 360 "
                   "degree players, and each dry track on its own.")

    def mix(self, samples, audio_vae, objects, view, field_of_view, follow):
        from .object_sound import decode_tracks, mix
        tracks, rate = decode_tracks(samples, audio_vae)
        if len(tracks) != len(objects):
            raise ValueError(f"Object Sound Mix: the latent holds {len(tracks)} tracks but {len(objects)} objects are connected.")
        foa, st, text = mix(tracks, rate, objects, view, field_of_view, follow)
        a = lambda w: {"waveform": w[None], "sample_rate": rate}
        return {"ui": {"text": [text]}, "result": (a(st), a(foa), [a(t) for t in tracks], text)}


class SaveAmbisonicWAV:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "audio": ("AUDIO", {"tooltip": "The ambisonic output of Object Sound Mix. Any number of channels is written as it is."}),
            "filename_prefix": ("STRING", {"default": "audio/ambisonic", "tooltip": "Place and name in the output folder."}),
        }}

    RETURN_TYPES = ()
    FUNCTION = "save"
    OUTPUT_NODE = True
    CATEGORY = "ZLD/utils"
    DESCRIPTION = "Saves audio with more than two channels as a 24-bit WAV file, which ComfyUI's own audio nodes reduce to stereo."

    def save(self, audio, filename_prefix):
        import os
        import folder_paths
        from .object_sound import write_wav
        folder, name, count, _, _ = folder_paths.get_save_image_path(filename_prefix, folder_paths.get_output_directory())
        files = []
        for i, w in enumerate(audio["waveform"]):
            files.append(f"{name}_{count + i:05}_.wav")
            write_wav(os.path.join(folder, files[-1]), w.float().cpu(), audio["sample_rate"])
        return {"ui": {"text": ["saved " + ", ".join(files)]}}


NODE_CLASS_MAPPINGS.update({"StemFission": StemFission, "StemFissionDereverb": StemFissionDereverb, "ACELyricLength": ACELyricLength, "ObjectSound": ObjectSound,
                            "ObjectSoundGuider": ObjectSoundGuiderNode, "ObjectSoundMix": ObjectSoundMix, "SaveAmbisonicWAV": SaveAmbisonicWAV})
NODE_DISPLAY_NAME_MAPPINGS.update({"StemFission": "Stem Fission", "StemFissionDereverb": "Stem Fission Dereverb", "ACELyricLength": "ACE Lyric Length",
                                   "ObjectSound": "Object Sound", "ObjectSoundGuider": "Object Sound Guider", "ObjectSoundMix": "Object Sound Mix",
                                   "SaveAmbisonicWAV": "Save Ambisonic WAV"})


# :: ==========================================================================
# :: ==========================================================================
# ::
# :: Displacement Calibrate and Displacement Sampler
# ::
# :: ==========================================================================
# :: ==========================================================================

class DisplacementCalibrate:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "guider": ("GUIDER", {"tooltip": "The guider of your normal run, with one of your prompts. Queue again with other prompts to add them."}),
            "sigmas": ("SIGMAS", {"tooltip": "The full schedule, down to 0. The paper uses 30 or 50 steps."}),
            "latent": ("LATENT", {"tooltip": "Empty latent of the size you use."}),
            "name": ("STRING", {"default": "my_model_30_steps", "tooltip": "Name to save under (output/zld_displacement). Use one name per model, step count and size."}),
            "model_steps": ("INT", {"default": 11, "min": 4, "max": 500, "tooltip": "How many of the steps call the model. Paper: 11 of 30, 12 of 50. Lower = faster and less faithful."}),
            "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff, "control_after_generate": True}),
            "start_over": ("BOOLEAN", {"default": False, "tooltip": "On: forget the prompts measured under this name. Off: add this prompt to them. The paper uses 24 prompts."}),
        }, "optional": {
            "jump_noise": ("FLOAT", {"default": 0.20, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "Noise added after each jump, as a share of the jump's size. The paper needs it: without it lettering breaks. Higher = more new detail, less like the full run. 0 = none."}),
            "text_noise": ("FLOAT", {"default": 0.10, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "Extra noise inside text_mask, where lettering goes. Unused without a mask."}),
            "text_mask": ("MASK", {"tooltip": "White where the picture will have lettering. The paper finds this place from the model's attention; here you mark it."}),
            "keep_anchors": ("BOOLEAN", {"default": False, "tooltip": "On: keep the steps chosen so far and only improve the jump shares with this prompt. Use it for the last few prompts."}),
        }}

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("name", "report")
    FUNCTION = "run"
    OUTPUT_NODE = True
    CATEGORY = "ZLD/sampling"
    DESCRIPTION = ("Direct Displacement Calibration (arXiv 2612.46935): follows one full run and one short run from the same noise, picks the steps worth computing and "
                   "measures how far to move on each jump between them. For Displacement Sampler.")

    def run(self, guider, sigmas, latent, name, model_steps, seed, start_over, jump_noise=0.20, text_noise=0.10, text_mask=None, keep_anchors=False):
        from .displacement import calibrate
        rep = calibrate(guider, sigmas, latent, name, model_steps, seed, start_over, jump_noise, text_noise, text_mask, keep_anchors and not start_over)
        return {"ui": {"text": [rep]}, "result": (name, rep)}


class DisplacementSamplerNode:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "name": ("STRING", {"default": "my_model_30_steps", "tooltip": "The calibration to use. Connect Displacement Calibrate's name output, or type a saved name."}),
            "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05, "tooltip": "Scales the measured shares. 1 = as calibrated. 0 = straight jumps with the last velocity."}),
        }, "optional": {
            "jump_noise": ("FLOAT", {"default": -1.0, "min": -1.0, "max": 1.0, "step": 0.01, "tooltip": "-1 = the value used in calibration, which the shares were measured with. Lower = smoother, higher = more new detail."}),
            "text_mask": ("MASK", {"tooltip": "White where the picture will have lettering: a little more noise goes there."}),
        }}

    RETURN_TYPES = ("SAMPLER", "STRING")
    RETURN_NAMES = ("sampler", "report")
    FUNCTION = "get"
    CATEGORY = "ZLD/sampling/samplers"
    DESCRIPTION = ("Runs a long schedule with about a third of its model calls (DDC, arXiv 2612.46935). Connect the same full schedule as in Displacement Calibrate: the "
                   "sampler skips steps by itself.")

    @classmethod
    def IS_CHANGED(cls, name="", **kw):
        import os
        from .displacement import folder
        p = os.path.join(folder(name), "displacement.json") if name else ""
        return os.path.getmtime(p) if p and os.path.exists(p) else 0.0

    def get(self, name, strength, jump_noise=-1.0, text_mask=None):
        from .displacement import DisplacementSampler, load
        r = load(name)
        a = r["anchors"]
        noise = r["noise"] if jump_noise < 0 else jump_noise
        rep = f"{len(a) - 1} model steps for a {a[-1]}-step schedule, at steps {', '.join(map(str, a[:-1]))}; measured on {r['prompts_fitted']} prompt(s)"
        return (DisplacementSampler(a, r["shares"], noise, r["text_noise"], text_mask, name, strength=strength, grid=r["sigmas"]), rep)


NODE_CLASS_MAPPINGS.update({"DisplacementCalibrate": DisplacementCalibrate, "DisplacementSampler": DisplacementSamplerNode})
NODE_DISPLAY_NAME_MAPPINGS.update({"DisplacementCalibrate": "Displacement Calibrate", "DisplacementSampler": "Displacement Sampler"})


# :: Sol-Attn2 ::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::
class SolAttn2:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL", {"tooltip": "Video models with long token sequences: MiniMax H3, Wan, LTX-2, large images. NVIDIA's 4-bit kernel also needs heads of 128 channels, which MiniMax H3 and Wan 14B have."}),
            "sparsity": ("FLOAT", {"default": 0.8, "min": 0.0, "max": 0.98, "step": 0.01, "tooltip": "Share of the video's token pairs that are not computed exactly. Paper: 0.8. 0 = full attention, in 4-bit when the kernel runs."}),
            "dense_first_percent": ("FLOAT", {"default": 0.2, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "Steps at the start that run in full. Paper: the first 10 of 50, or 2 of 8 with a distilled model (0.25)."}),
            "dense_layers": ("STRING", {"default": "0,1", "tooltip": "Layers that always run in full. Paper: two layers."}),
            "reorder": (["every step", "released code", "tiles only", "off"], {"default": "every step", "tooltip": "Regroup tokens so that a block holds tokens that look alike. every step = the paper. released code = the first three sparse steps, then every fourth: cheaper. tiles only = fixed 4 x 4 x 4 space-time tiles. off = runs along a row."}),
            "schedule": (["even", "front-loaded"], {"default": "front-loaded", "tooltip": "How the exact pairs are spread over the steps. front-loaded = 1.5 times as many on the first eight sparse steps and fewer later, same total (NVIDIA's code)."}),
            "backend": (["auto", "4-bit kernel", "flex", "reference"], {"default": "auto", "tooltip": "auto = NVIDIA's 4-bit kernel when its package is installed and the card is an RTX 5090, RTX PRO 6000 (Blackwell) or B300, else flex. flex = torch FlexAttention at the model's own precision. reference = correct everywhere but usually slower than full attention."}),
            "min_tokens": ("INT", {"default": 4096, "min": 16, "max": 1 << 22, "tooltip": "Shorter sequences run in full."}),
        }, "optional": {
            "start_beta": ("FLOAT", {"default": 1.35, "min": -4.0, "max": 8.0, "step": 0.05, "tooltip": "Cutoff on the first sparse step, in deviations above the mean score. Each layer then adjusts its own to reach the wanted sparsity."}),
            **_sparse_common(),
            "blockfit": ("BOOLEAN", {"default": False, "tooltip": "BlockFit: on every sparse call, compute a few spread-out queries in full and adjust each head's block summaries to them, keeping the change only where the error on those queries drops.  Not used by the 4-bit kernel."}),
        }}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "ZLD/model_patches"
    DESCRIPTION = ("Sol-Attn2 sparse attention (arXiv 2612.45446): picks key blocks by a cutoff, regroups similar tokens as the video takes shape, and runs NVIDIA's "
                   "4-bit kernel on RTX 5090 class cards when it is installed. No training.")

    def patch(self, model, sparsity, dense_first_percent, dense_layers, reorder, schedule, backend, min_tokens, start_beta=1.35,
              probe_every=0, log_tag="", timing=False, chunk_mb=1024, blockfit=False):
        from .sol2_attn import patch_sol2
        return (patch_sol2(model, sparsity=sparsity, dense_first=dense_first_percent, dense_layers=dense_layers, reorder=reorder, schedule=schedule,
                           backend=backend, min_tokens=min_tokens, beta=start_beta, probe_every=probe_every, log_tag=log_tag, timing=timing,
                           chunk_mb=chunk_mb, blockfit=blockfit)[0],)


NODE_CLASS_MAPPINGS.update({"SolAttn2": SolAttn2})
NODE_DISPLAY_NAME_MAPPINGS.update({"SolAttn2": "Sol-Attn2 Sparse Attention"})


# :: PixelWorld :::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::
class PixelWorldWorkspace:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "name": ("STRING", {"default": "job", "tooltip": "Folder name: output/zld_pixelworld/<name>. Use the same name in PixelWorld Video."}),
            "prompt": ("STRING", {"multiline": True, "default": "Fixed camera, one continuous shot in real time. The ball rolls off the edge of the table, falls to the floor and bounces three times.", "tooltip": "What happens in the video. Name the camera, the objects and the event."}),
            "frames": ("INT", {"default": 121, "min": 2, "max": 10000, "tooltip": "Frames to make. With a source video its own count is used. Pick a count your video model accepts if you want to refine the result with it."}),
            "fps": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 240.0, "step": 0.001, "tooltip": "Frames per second. It sets the speed of falls and bounces."}),
            "width": ("INT", {"default": 1280, "min": 16, "max": 8192, "step": 2, "tooltip": "Only used without a picture; otherwise the picture's size counts."}),
            "height": ("INT", {"default": 720, "min": 16, "max": 8192, "step": 2, "tooltip": "Only used without a picture."}),
            "lock_first_frame": ("BOOLEAN", {"default": True, "tooltip": "Frame 0 must be identical to the given picture, pixel for pixel (the paper's rule). Switch off when an edit changes the very first frame too."}),
        }, "optional": {
            "first_frame": ("IMAGE", {"tooltip": "The picture the video starts from."}),
            "source_video": ("IMAGE", {"tooltip": "A video to change, for example to make an object heavier or a surface slippery."}),
        }}

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("name", "instructions")
    FUNCTION = "write"
    OUTPUT_NODE = True
    CATEGORY = "ZLD/utils"
    DESCRIPTION = ("Prepares a folder in which a coding agent writes a program that draws the video itself, pixel by pixel (PixelWorld, arXiv 2612.47147). "
                   "Give the instructions to an agent that can run Python; read the video back with PixelWorld Video. This node runs no code and calls no model.")

    def write(self, name, prompt, frames, fps, width, height, lock_first_frame, first_frame=None, source_video=None):
        from .pixel_world import write_job
        _, text = write_job(name, prompt, frames, fps, width, height, first_frame, source_video, lock_first_frame)
        return {"ui": {"text": [text]}, "result": (name, text)}


class PixelWorldVideo:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "name": ("STRING", {"default": "job", "tooltip": "The name used in PixelWorld Workspace."}),
            "on_problem": (["stop with the report", "pass the first frame on"], {"default": "stop with the report", "tooltip": "What to do while there is no valid video. The report says what the agent has to fix."}),
        }}

    RETURN_TYPES = ("IMAGE", "FLOAT", "STRING", "BOOLEAN")
    RETURN_NAMES = ("frames", "fps", "report", "valid")
    FUNCTION = "load"
    CATEGORY = "ZLD/utils"
    DESCRIPTION = ("Reads the video a coding agent made in a PixelWorld Workspace folder and checks it: number and size of frames, and a first frame identical "
                   "to the given picture. A failed check gives a report to paste back to the agent.")

    @classmethod
    def IS_CHANGED(cls, name, on_problem):
        from .pixel_world import stamp
        return stamp(name)

    def load(self, name, on_problem):
        from .pixel_world import load_video
        return load_video(name, on_problem)


NODE_CLASS_MAPPINGS.update({"PixelWorldWorkspace": PixelWorldWorkspace, "PixelWorldVideo": PixelWorldVideo})
NODE_DISPLAY_NAME_MAPPINGS.update({"PixelWorldWorkspace": "PixelWorld Workspace", "PixelWorldVideo": "PixelWorld Video"})


# :: OGFlow :::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::::
class OGFlowWarpNode:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE", {"tooltip": "The photo to change. Around 1024 pixels on the longer side, as in the paper; larger works and takes longer."}),
            "vae": ("VAE", {"tooltip": "The VAE of the image model that fills in the detail."}),
            "drags": ("ZLD_DRAGS", {"tooltip": "Draw each move from where a contour is to where it should go. Several short moves along a contour shape it better than one. Shift + click pins a point that must stay."}),
            "width": ("INT", {"default": 0, "min": 0, "max": 4096, "tooltip": "Drawing board only. 0 = the shape of the picture."}),
            "height": ("INT", {"default": 0, "min": 0, "max": 4096, "tooltip": "Drawing board only. 0 = the shape of the picture."}),
            "strength": ("FLOAT", {"default": 1.0, "min": -3.0, "max": 3.0, "step": 0.05, "tooltip": "Scales all moves. 0.5 = half as far, -1 = the other way."}),
            "smoothing": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 10000.0, "step": 1.0, "tooltip": "0 = the surface goes exactly through your moves. Higher evens out uneven drawing and reaches a little less far. Paper: 512 with several hundred points."}),
            "enlarge": ("INT", {"default": 0, "min": 0, "max": 4, "tooltip": "How much larger the crop is when the model sees it. 0 = automatic: 3, or 2 or 1 when the crop is large (paper: 3 or 2)."}),
        }, "optional": {
            "foreground": ("MASK", {"tooltip": "What moves: the object or person, for example from SAM 3. What is behind it stays and is filled in where it comes into view. Without it, the surface in the edit region stretches as one piece."}),
            "edit_region": ("MASK", {"tooltip": "Only this area may change; everything else stays as it is, to the pixel. Without it, a zone around the drawn moves is used."}),
            "background": ("IMAGE", {"tooltip": "The same photo without the foreground, if you have one. Otherwise the area behind it is filled from its surroundings."}),
        }}

    RETURN_TYPES = ("OGFLOW_PLAN", "LATENT", "IMAGE", "IMAGE", "MASK", "STRING")
    RETURN_NAMES = ("plan", "latent", "crop", "warped", "freedom", "report")
    FUNCTION = "warp"
    CATEGORY = "ZLD/latent"
    DESCRIPTION = ("OGFlow (arXiv 2612.46507), step 1: moves a contour or surface by the drawn amounts and works out where the photo still fixes the detail and where a model "
                   "has to invent some. For small, exact shape changes: a jaw, a sleeve, a leaf canopy, a car's outline.")

    def warp(self, image, vae, drags, width, height, strength, smoothing, enlarge, foreground=None, edit_region=None, background=None):
        from .edge_drag import handles
        from .ogflow import make_plan, up
        H, W = image.shape[1:3]
        size = lambda m: None if m is None else torch.nn.functional.interpolate(m.reshape(-1, 1, *m.shape[-2:])[:1].float(), (H, W), mode="bilinear")[0, 0]
        if background is not None and background.shape[1:3] != (H, W):
            raise ValueError("OGFlow Warp: background and image must have the same size.")
        h, d = handles(drags, W, H, 1.0)
        plan = make_plan(image[0], h, d * strength, size(foreground), size(edit_region), None if background is None else background[0], smoothing, enlarge)
        crop = up(plan, plan["anchor"])
        x, y, w, hh = plan["box"]
        warped, free = plan["image"].clone(), torch.zeros(H, W)
        warped[y:y + hh, x:x + w][plan["region"]] = plan["anchor"][plan["region"]]
        free[y:y + hh, x:x + w] = plan["freedom"]
        import os, uuid, folder_paths
        from PIL import Image
        im = Image.fromarray((plan["image"].clamp(0, 1) * 255).round().byte().numpy())
        im.thumbnail((1024, 1024))
        name = f"zld_drag_{uuid.uuid4().hex[:12]}.jpg"
        os.makedirs(folder_paths.get_temp_directory(), exist_ok=True)
        im.save(os.path.join(folder_paths.get_temp_directory(), name), quality=88)
        cw, ch, _ = _drag_canvas(width, height, 1, image, None)
        print("[ZLD][OGFlow] " + plan["report"])
        return {"ui": {"zld_drag_size": [cw, ch], "zld_drag_frames": [1], "zld_drag_picture": [name]},
                "result": (plan, {"samples": vae.encode(crop)}, crop, warped[None], free[None], plan["report"])}


class OGFlowSamplerNode:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "plan": ("OGFLOW_PLAN",),
            "vae": ("VAE", {"tooltip": "The same VAE as in OGFlow Warp."}),
            "fit_every": ("INT", {"default": 1, "min": 0, "max": 100, "tooltip": "Steps between two fits to the photo. 1 = every step (paper). Each one costs a VAE decode and encode; 2 or 3 is faster and lets the model drift a little. 0 = only at the end, in OGFlow Finish."}),
        }}

    RETURN_TYPES = ("SAMPLER",)
    FUNCTION = "get"
    CATEGORY = "ZLD/sampling/samplers"
    DESCRIPTION = ("OGFlow, step 2: Euler steps that keep the result true to the photo. Use it in SamplerCustomAdvanced with the latent from OGFlow Warp, a full schedule from 1 to 0 "
                   "(paper: 20 steps) and any flow-matching image model.")

    def get(self, plan, vae, fit_every):
        from .ogflow import OGFlowSampler
        return (OGFlowSampler(plan, vae, fit_every),)


class OGFlowFinish:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "plan": ("OGFLOW_PLAN",),
            "vae": ("VAE", {"tooltip": "The same VAE as in OGFlow Warp."}),
            "latent": ("LATENT", {"tooltip": "The sampled latent."}),
        }}

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "finish"
    CATEGORY = "ZLD/latent"
    DESCRIPTION = "OGFlow, step 3: mixes warped and generated detail band by band, fits the mix to the photo once more and puts it back. Outside the edit region the photo stays untouched."

    def finish(self, plan, vae, latent):
        from .ogflow import finish
        z = latent["samples"]
        return (torch.stack([finish(plan, vae.decode(z[b:b + 1])) for b in range(len(z))]),)


NODE_CLASS_MAPPINGS.update({"OGFlowWarp": OGFlowWarpNode, "OGFlowSampler": OGFlowSamplerNode, "OGFlowFinish": OGFlowFinish})
NODE_DISPLAY_NAME_MAPPINGS.update({"OGFlowWarp": "OGFlow Warp", "OGFlowSampler": "OGFlow Sampler", "OGFlowFinish": "OGFlow Finish"})
