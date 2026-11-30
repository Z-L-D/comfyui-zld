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
                "tooltip": "PSP: prune at 25% and 50% of the steps. TTSnap / DOG-Trim: prune every 20%."}),
            "keep_ratio": ("FLOAT", {"default": 0.5, "min": 0.1, "max": 0.9, "step": 0.05,
                "tooltip": "Fraction of candidates kept at each prune point."}),
            "scorer": (SCORERS, {"default": SCORERS[0],
                "tooltip": "How candidates are ranked from their x0 prediction. latent detail: no decode, fastest. decoded detail: VAE decode + image sharpness. clip vision reference: decode + CLIP-vision similarity to reference_image."}),
        }, "optional": {
            "vae": ("VAE",),
            "clip_vision": ("CLIP_VISION",),
            "reference_image": ("IMAGE",),
        }}

    RETURN_TYPES = ("SAMPLER",)
    FUNCTION = "get"
    CATEGORY = "ZLD/sampling/samplers"
    DESCRIPTION = "Test-time seed search with early pruning (Progressive Seed Pruning / TTSnap). Cost is about candidates x the first segment, shrinking at each prune."

    def get(self, sampler, candidates, schedule, keep_ratio, scorer, vae=None, clip_vision=None, reference_image=None):
        from .seed_search import SeedPruningSampler as Impl, Scorer
        return (Impl(sampler, candidates, schedule, keep_ratio, Scorer(scorer, None, vae, clip_vision, reference_image)),)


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
        }}

    RETURN_TYPES = ("GUIDER",)
    FUNCTION = "get_guider"
    CATEGORY = "ZLD/sampling/guiders"
    DESCRIPTION = "CFG that reuses both branches across steps when the estimated error of the guided output (with cond/uncond error correlation) stays small."

    def get_guider(self, model, positive, negative, cfg, threshold, warmup_steps, final_full_steps, max_skips):
        from .cfg_cache import RACFGCacheGuider as Impl
        g = Impl(model, threshold, warmup_steps, final_full_steps, max_skips)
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
        }}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "ZLD/model_patches"
    DESCRIPTION = "CAVC: once LTX-2's audio prediction stops changing, freeze it and run only the video stream (audio stream and both cross-modal attentions skipped) until the last steps."

    def patch(self, model, threshold, window, final_full_steps, start_percent):
        from .av_guidance import CAVCState, make_cavc_wrapper, model_kind
        if model_kind(model) != "ltxav":
            print("[ZLD][CAVC] not an LTX-2 audio-video model; returned unchanged.")
            return (model,)
        m = model.clone()
        st = CAVCState(threshold, window, final_full_steps, start_percent)
        prev = m.model_options.get("model_function_wrapper", None)
        m.set_model_unet_function_wrapper(make_cavc_wrapper(st, prev))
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
        from .cond_tunnel import V2V_MODES, DEFAULT_INSTRUCTION
        return {"required": {
            "clip": ("CLIP", {"tooltip": "A VLM text encoder that accepts images: Qwen-Image 2.1 (Qwen3-VL-8B) or H3 (Qwen3-VL)."}),
            "mode": (V2V_MODES, {"default": V2V_MODES[0],
                "tooltip": "image states only: just the VLM's states at the image tokens (paper 'image-HS' mode). + reasoning: the VLM describes the image (greedy), and its tokens' states are appended (paper's full mode). full sequence: everything, including the instruction."}),
            "instruction": ("STRING", {"multiline": True, "default": DEFAULT_INSTRUCTION, "tooltip": "Text that goes with the image (the VLM reads it; dropped from the output in the two image modes)."}),
            "reasoning_tokens": ("INT", {"default": 150, "min": 0, "max": 1024, "tooltip": "Reasoning length (paper: 150-200 best). Needs an encoder checkpoint that can generate."}),
            "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff}),
        }, "optional": {
            "image": ("IMAGE", {"tooltip": "The visual prompt."}),
            "page_text": ("STRING", {"multiline": True, "default": "", "tooltip": "If no image: render this text as a page and prompt with that (the paper's setting)."}),
            "page_size": ("INT", {"default": 768, "min": 256, "max": 2048, "step": 64}),
            "font_size": ("INT", {"default": 32, "min": 8, "max": 128}),
        }}

    RETURN_TYPES = ("CONDITIONING", "IMAGE")
    RETURN_NAMES = ("conditioning", "page")
    FUNCTION = "encode"
    CATEGORY = "ZLD/conditioning"
    DESCRIPTION = "V2V-Zero: prompt a VLM-encoder diffusion model with a picture (or a rendered text page) by using the VLM's own hidden states at the image tokens as the prompt embedding."

    def encode(self, clip, mode, instruction, reasoning_tokens, seed, image=None, page_text="", page_size=768, font_size=32):
        from .cond_tunnel import v2v_zero_encode, render_page
        if image is None:
            if not page_text.strip():
                raise ValueError("V2V-Zero needs an image or page_text")
            image = render_page(page_text, page_size, page_size, font_size)
        return (v2v_zero_encode(clip, image, instruction, mode, reasoning_tokens, seed), image)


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
    "IntermediateLayerTextEncode": IntermediateLayerTextEncode,
    "IRGuidanceGuider": IRGuidanceGuider,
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
    "IntermediateLayerTextEncode": "Intermediate-Layer Text Encode",
    "IRGuidanceGuider": "Intermediate-Layer Guidance Guider",
}
