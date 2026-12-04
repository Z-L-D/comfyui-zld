import torch
import torch.nn.functional as F
import comfy.samplers

from .h3 import (
    get_transformer_blocks, find_attention_modules,
    select_layers_adaptive
)
from .emag import emag_combine, emag_window_active
from .guidance_utils import ranged

class EMASyncGuiderImpl(comfy.samplers.CFGGuider):
    """
    Implementation of EMAG + SyncCFG hybrid guidance.
    
    SyncCFG Theory (from Harmony paper):
    Standard CFG: ε = ε_uncond + s*(ε_cond - ε_uncond)
    Problem: Amplifying (ε_cond - ε_uncond) improves quality but hurts sync
    
    SyncCFG decouples:
    - ε_v: video generation path
    - ε_a: audio generation path  
    - ε_sync: synchronization alignment path
    
    Final: ε = ε_uncond + s_v*(ε_v - ε_uncond) + s_a*(ε_a - ε_uncond) + s_sync*(ε_sync - ε_uncond)
    
    Where ε_sync is computed to preserve audio-video correspondence.

    This was written to work with LTX2 and very possibly will fail with other
    joint audio/video models depending on how they handle the dual latents.
    """
    
    # Class-level keys for persistent state
    _EMA_STATE_KEY = '_emasync_ema_state'
    _EMA_STEP_KEY = '_emasync_step_counter'
    _EMA_FIRST_TIMESTEP_KEY = '_emasync_first_timestep'
    
    def __init__(self, model_patcher, mode, cfg, emag_scale, ema_decay,
                 sync_scale, video_scale, audio_scale,
                 start_percent, end_percent, adaptive_layers, perturb_img_to_text,
                 separate_audio_video_cond,
                 paper_formula=False, fix_schedule=False, clean_uncond=False,
                 jrr_g_a=2.0, jrr_g_b=2.0, jrr_g_i=3.0, jrr_steps_fraction=1.0, jrr_emag=False):
        super().__init__(model_patcher)

        # Joint Residual Reweighting (arXiv 2606.25672), mode "JRR"
        self.jrr_g_a = jrr_g_a
        self.jrr_g_b = jrr_g_b
        self.jrr_g_i = jrr_g_i
        self.jrr_steps_fraction = jrr_steps_fraction
        self.jrr_emag = jrr_emag
        
        # Mode configuration
        self.mode = mode
        self.separate_audio_video_cond = separate_audio_video_cond
        
        # EMAG parameters
        self.emag_scale = emag_scale
        self.ema_decay = ema_decay
        self.adaptive_layers = adaptive_layers
        self.perturb_img_to_text = perturb_img_to_text
        
        # SyncCFG parameters
        self.sync_scale = sync_scale
        self.video_scale = video_scale
        self.audio_scale = audio_scale
        
        # Scheduling
        self.start_percent = start_percent
        self.end_percent = end_percent
        
        # Optional corrections (off = legacy behaviour; see emag.py)
        self.paper_formula = paper_formula
        self.fix_schedule = fix_schedule
        self.clean_uncond = clean_uncond
        self._ema_branch = None
        
        # State
        self._hook_handles = []
        self.total_steps = None
        
        # Separate conditionings for SyncCFG
        self.audio_positive = None
        self.video_positive = None
        
    def _get_persistent_ema(self):
        """Get or create persistent EMA state on model_patcher"""
        if not hasattr(self.model_patcher, self._EMA_STATE_KEY):
            setattr(self.model_patcher, self._EMA_STATE_KEY, {})
        return getattr(self.model_patcher, self._EMA_STATE_KEY)
    
    def _get_persistent_step(self):
        """Get persistent step counter"""
        if not hasattr(self.model_patcher, self._EMA_STEP_KEY):
            setattr(self.model_patcher, self._EMA_STEP_KEY, 0)
        return getattr(self.model_patcher, self._EMA_STEP_KEY)
    
    def _set_persistent_step(self, step):
        """Set persistent step counter"""
        setattr(self.model_patcher, self._EMA_STEP_KEY, step)
        
    def _detect_new_generation(self, timestep):
        """Detect if this is a new generation and reset EMA if needed"""
        timestep_val = timestep.item() if isinstance(timestep, torch.Tensor) else float(timestep)
        
        if not hasattr(self.model_patcher, self._EMA_FIRST_TIMESTEP_KEY):
            setattr(self.model_patcher, self._EMA_FIRST_TIMESTEP_KEY, timestep_val)
            setattr(self.model_patcher, '_emasync_last_timestep', timestep_val)
            return True
        
        last_timestep = getattr(self.model_patcher, '_emasync_last_timestep', 0.0)
        
        # Diffusion timesteps decrease over generation
        if timestep_val > last_timestep + 0.01:
            print(f"[EMASync] New generation detected ({timestep_val:.4f} > {last_timestep:.4f}). Resetting state.")
            setattr(self.model_patcher, self._EMA_FIRST_TIMESTEP_KEY, timestep_val)
            setattr(self.model_patcher, '_emasync_last_timestep', timestep_val)
            return True
        
        setattr(self.model_patcher, '_emasync_last_timestep', timestep_val)
        return False
        
    def predict_noise(self, x, timestep, model_options={}, seed=None):
        """
        Main prediction method implementing EMAG + SyncCFG hybrid logic.
        """
        if self.mode == "JRR":
            from .guidance_utils import no_prefix_cache
            return self._predict_jrr(x, timestep, no_prefix_cache(model_options))

        # Detect new generation
        is_new_gen = self._detect_new_generation(timestep)
        if is_new_gen:
            self._get_persistent_ema().clear()
            self._set_persistent_step(0)
        
        ema_attention = self._get_persistent_ema()
        current_step = self._get_persistent_step()
        
        if self.total_steps is None and 'sigmas' in model_options:
            self.total_steps = len(model_options['sigmas']) - 1
        
        if ranged(model_options):
            apply_guidance = True
        elif self.fix_schedule:
            apply_guidance = emag_window_active(timestep, model_options, self.start_percent, self.end_percent)
        else:
            apply_guidance = self._should_apply(current_step)
        
        print(f"[EMASync] Mode={self.mode}, Step={current_step}, Apply={apply_guidance}")
        
        if not apply_guidance:
            # Standard CFG fallback
            result = super().predict_noise(x, timestep, model_options, seed)
            self._set_persistent_step(current_step + 1)
            return result
        
        # Route to appropriate implementation
        if self.mode == "EMAG_ONLY":
            result = self._predict_emag_only(x, timestep, model_options, ema_attention)
        elif self.mode == "SYNCCFG_ONLY":
            result = self._predict_synccfg_only(x, timestep, model_options)
        else:  # HYBRID
            result = self._predict_hybrid(x, timestep, model_options, ema_attention)
        
        self._set_persistent_step(current_step + 1)
        return result
    
    def _calc(self, conds, x, timestep, model_options):
        """calc_cond_batch, one condition per call on H3 (batch-1 model)."""
        from .h3 import is_h3_model
        if is_h3_model(self.model_patcher):
            return [comfy.samplers.calc_cond_batch(self.inner_model, [c], x, timestep, model_options)[0] for c in conds]
        return comfy.samplers.calc_cond_batch(self.inner_model, conds, x, timestep, model_options)

    def _predict_jrr(self, x, timestep, model_options):
        """
        Joint Residual Reweighting (arXiv 2606.25672, Eq. 1-11).

        Four branches with two conditions A and B:
          v_null = f(-, -)   v_a = f(A, -)   v_b = f(-, B)   v_full = f(A, B)
          T = v_a - v_null,  S = v_b - v_null,  I = v_full - v_a - v_b + v_null
          out = v_full + g_a*T + g_b*S + g_i*I
        g_a = g_b = g_i = cfg - 1 is exactly ordinary CFG. Predictions are x0
        estimates, which are affine in the velocity at fixed x and sigma, so the
        combination is the same in either space.

        A = audio_positive, B = video_positive, full = positive, null = negative.
        Outside the first jrr_steps_fraction of the steps it falls back to plain
        CFG (paper Table 4: guiding only the first 25% keeps most of the gain).
        """
        from .guidance_utils import step_fraction
        frac = step_fraction(timestep, model_options)
        neg = self.conds.get("negative", None)
        pos = self.conds.get("positive", None)
        a_cond = self.conds.get("audio_positive", None)
        b_cond = self.conds.get("video_positive", None)
        if a_cond is None or b_cond is None:
            print("[EMASync/JRR] JRR needs audio_positive (condition A) and video_positive (condition B). Using plain CFG.")
            return super().predict_noise(x, timestep, model_options)
        if frac is not None and frac >= self.jrr_steps_fraction - 1e-6:
            return super().predict_noise(x, timestep, model_options)

        v_null, v_a, v_b, v_full = self._calc([neg, a_cond, b_cond, pos], x, timestep, model_options)
        if self.jrr_emag:
            # EMAG on the full branch: one extra perturbed pass, its own EMA
            is_new_gen = self._detect_new_generation(timestep)
            ema_attention = self._get_persistent_ema()
            if is_new_gen:
                ema_attention.clear()
            pert = self._perturbed_pass(x, timestep, model_options, ema_attention, [("full", pos)])["full"]
            v_full = emag_combine(v_full, pert, self.emag_scale, self.paper_formula)
        t_eff = v_a - v_null
        s_eff = v_b - v_null
        i_res = v_full - v_a - v_b + v_null
        out = v_full + self.jrr_g_a * t_eff + self.jrr_g_b * s_eff + self.jrr_g_i * i_res
        try:
            r_i = float(i_res.float().norm() / (v_full - v_null).float().norm().clamp_min(1e-8))
            print(f"[EMASync/JRR] step_frac={frac if frac is not None else -1:.2f} r_I={r_i:.3f}")
        except Exception:
            pass
        return out

    def _predict_emag_only(self, x, timestep, model_options, ema_attention):
        """Original EMAG implementation"""
        negative_cond = self.conds.get("negative", None)
        positive_cond = self.conds.get("positive", None)
        
        if self.clean_uncond:
            cond_pert = self._perturbed_pass(x, timestep, model_options, ema_attention, [("cond", positive_cond)])["cond"]
            if abs(float(self.cfg) - 1.0) < 1e-6:
                cond_std = self._calc([positive_cond], x, timestep, model_options)[0]
                return emag_combine(cond_std, cond_pert, self.emag_scale, self.paper_formula)
            out = self._calc([negative_cond, positive_cond], x, timestep, model_options)
            uncond_pred, cond_std = out[0], out[1]
            guided = emag_combine(cond_std, cond_pert, self.emag_scale, self.paper_formula)
            return uncond_pred + self.cfg * (guided - uncond_pred)
        
        self._register_emag_hooks(ema_attention)
        
        try:
            out_perturbed = self._calc([negative_cond, positive_cond], 
                x, 
                timestep, 
                model_options
            )
            cond_pred_perturbed = out_perturbed[1]
            uncond_pred = out_perturbed[0]
        finally:
            self._remove_emag_hooks()
        
        out_standard = self._calc([positive_cond],
            x,
            timestep,
            model_options
        )
        cond_pred_standard = out_standard[0]
        
        # Eq. 15 & 16 from EMAG paper
        emag_guidance = emag_combine(cond_pred_standard, cond_pred_perturbed, self.emag_scale, self.paper_formula)
        noise_pred = uncond_pred + self.cfg * (emag_guidance - uncond_pred)
        
        return noise_pred
    
    def _predict_synccfg_only(self, x, timestep, model_options):
        """
        Pure SyncCFG implementation without EMA perturbation.
        
        Implements decoupled guidance:
        ε = ε_uncond + s_v*(ε_v - ε_uncond) + s_a*(ε_a - ε_uncond) + s_sync*(ε_sync - ε_uncond)
        
        For LTX-2, we assume the model has audio and video components that can be
        guided separately while maintaining synchronization.
        """
        negative_cond = self.conds.get("negative", None)
        
        if self.separate_audio_video_cond and self.audio_positive is not None and self.video_positive is not None:
            # Separate conditionings provided
            audio_cond = self.conds.get("audio_positive", self.audio_positive)
            video_cond = self.conds.get("video_positive", self.video_positive)
            # For sync, we use the joint conditioning (positive) or compute a sync-specific one
            sync_cond = self.conds.get("positive", None)
        else:
            # Use same conditioning for all (degraded but functional)
            joint_cond = self.conds.get("positive", None)
            audio_cond = joint_cond
            video_cond = joint_cond
            sync_cond = joint_cond
        
        # Get unconditional prediction
        out_uncond = self._calc([negative_cond],
            x,
            timestep,
            model_options
        )
        uncond_pred = out_uncond[0]
        
        # Get conditional predictions
        # Audio path
        out_audio = self._calc([audio_cond],
            x,
            timestep,
            model_options
        )
        audio_pred = out_audio[0]
        
        # Video path
        out_video = self._calc([video_cond],
            x,
            timestep,
            model_options
        )
        video_pred = out_video[0]
        
        # Sync path - for synchronization, we want the model to focus on alignment
        # This can be implemented as a special conditioning or as the joint prediction
        out_sync = self._calc([sync_cond],
            x,
            timestep,
            model_options
        )
        sync_pred = out_sync[0]
        
        # Compute SyncCFG
        # ε = ε_uncond + s_v*(ε_v - ε_uncond) + s_a*(ε_a - ε_uncond) + s_sync*(ε_sync - ε_uncond)
        noise_pred = uncond_pred.clone()
        
        if self.video_scale > 0:
            noise_pred += self.video_scale * (video_pred - uncond_pred)
        
        if self.audio_scale > 0:
            noise_pred += self.audio_scale * (audio_pred - uncond_pred)
        
        if self.sync_scale > 0:
            # The sync term helps maintain alignment between audio and video
            # We compute it as the component that preserves correspondence
            sync_guidance = sync_pred - uncond_pred
            
            # Optional: Project sync guidance to be orthogonal to video/audio guidance
            # to ensure it only affects alignment, not quality
            if self.video_scale > 0 or self.audio_scale > 0:
                combined_quality = (self.video_scale * (video_pred - uncond_pred) + 
                                  self.audio_scale * (audio_pred - uncond_pred))
                combined_quality_norm = combined_quality.norm() + 1e-8
                # Remove component of sync that's parallel to quality guidance
                projection = (sync_guidance * combined_quality).sum() / (combined_quality_norm ** 2) * combined_quality
                sync_guidance = sync_guidance - projection
            
            noise_pred += self.sync_scale * sync_guidance
        
        return noise_pred
    
    def _predict_hybrid(self, x, timestep, model_options, ema_attention):
        """
        HYBRID mode: EMAG perturbation + SyncCFG guidance structure.
        
        First applies EMA perturbation to create hard negatives,
        then applies SyncCFG decoupled guidance on the perturbed predictions.
        """
        negative_cond = self.conds.get("negative", None)
        
        if self.separate_audio_video_cond and self.audio_positive is not None and self.video_positive is not None:
            audio_cond = self.conds.get("audio_positive", self.audio_positive)
            video_cond = self.conds.get("video_positive", self.video_positive)
            sync_cond = self.conds.get("positive", None)
        else:
            joint_cond = self.conds.get("positive", None)
            audio_cond = joint_cond
            video_cond = joint_cond
            sync_cond = joint_cond
        
        if self.clean_uncond:
            return self._predict_hybrid_clean(x, timestep, model_options, ema_attention,
                                              negative_cond, audio_cond, video_cond, sync_cond)
        
        # Register EMA hooks for perturbation
        self._register_emag_hooks(ema_attention)
        
        try:
            # Get perturbed predictions (with EMA hooks active)
            # We need perturbed versions of uncond, audio, video, and sync
            
            # Batch all conditionings for efficiency
            all_conds = [negative_cond, audio_cond, video_cond, sync_cond]
            out_perturbed = self._calc(all_conds,
                x,
                timestep,
                model_options
            )
            
            uncond_perturbed = out_perturbed[0]
            audio_perturbed = out_perturbed[1]
            video_perturbed = out_perturbed[2]
            sync_perturbed = out_perturbed[3]
            
        finally:
            self._remove_emag_hooks()
        
        # Get standard (non-perturbed) predictions
        out_standard = self._calc(all_conds,
            x,
            timestep,
            model_options
        )
        
        uncond_standard = out_standard[0]
        audio_standard = out_standard[1]
        video_standard = out_standard[2]
        sync_standard = out_standard[3]
        
        # Apply EMAG to each prediction (Eq. 15 from EMAG paper)
        # ε̃' = ε' + w_e * (ε - ε')
        def apply_emag(standard, perturbed):
            return emag_combine(standard, perturbed, self.emag_scale, self.paper_formula)
        
        uncond_emag = apply_emag(uncond_standard, uncond_perturbed)
        audio_emag = apply_emag(audio_standard, audio_perturbed)
        video_emag = apply_emag(video_standard, video_perturbed)
        sync_emag = apply_emag(sync_standard, sync_perturbed)
        
        # Now apply SyncCFG structure with EMAG-enhanced predictions
        # ε = ε_uncond + s_v*(ε_v - ε_uncond) + s_a*(ε_a - ε_uncond) + s_sync*(ε_sync - ε_uncond)
        noise_pred = uncond_emag.clone()
        
        if self.video_scale > 0:
            noise_pred += self.video_scale * (video_emag - uncond_emag)
        
        if self.audio_scale > 0:
            noise_pred += self.audio_scale * (audio_emag - uncond_emag)
        
        if self.sync_scale > 0:
            sync_guidance = sync_emag - uncond_emag
            
            # Orthogonal projection to isolate alignment component
            if self.video_scale > 0 or self.audio_scale > 0:
                combined_quality = (self.video_scale * (video_emag - uncond_emag) + 
                                  self.audio_scale * (audio_emag - uncond_emag))
                combined_quality_norm = combined_quality.norm() + 1e-8
                projection = (sync_guidance * combined_quality).sum() / (combined_quality_norm ** 2) * combined_quality
                sync_guidance = sync_guidance - projection
            
            noise_pred += self.sync_scale * sync_guidance
        
        return noise_pred
    
    def _perturbed_pass(self, x, timestep, model_options, ema_attention, branches):
        """
        Run the hooked (EMA-perturbed) model once per branch, each with its own
        EMA state. Branches that share the same conditioning object are run once.
        branches: list of (name, cond). Returns {name: prediction}.
        """
        results, seen = {}, {}
        self._register_emag_hooks(ema_attention)
        try:
            for name, cond in branches:
                if id(cond) in seen:
                    results[name] = results[seen[id(cond)]]
                    continue
                self._ema_branch = name
                results[name] = self._calc([cond], x, timestep, model_options)[0]
                seen[id(cond)] = name
        finally:
            self._ema_branch = None
            self._remove_emag_hooks()
        return results
    
    def _predict_hybrid_clean(self, x, timestep, model_options, ema_attention,
                              negative_cond, audio_cond, video_cond, sync_cond):
        """
        HYBRID with clean_uncond: the uncond is never perturbed, each guided
        branch keeps its own EMA, and identical conditionings are evaluated once.
        """
        pert = self._perturbed_pass(x, timestep, model_options, ema_attention,
                                    [("audio", audio_cond), ("video", video_cond), ("sync", sync_cond)])
        
        # Clean pass: dedupe identical conditionings
        uniq, order = [], {}
        for c in (negative_cond, audio_cond, video_cond, sync_cond):
            if id(c) not in order:
                order[id(c)] = len(uniq)
                uniq.append(c)
        out = self._calc(uniq, x, timestep, model_options)
        std = lambda c: out[order[id(c)]]
        
        uncond = std(negative_cond)
        audio_emag = emag_combine(std(audio_cond), pert["audio"], self.emag_scale, self.paper_formula)
        video_emag = emag_combine(std(video_cond), pert["video"], self.emag_scale, self.paper_formula)
        sync_emag = emag_combine(std(sync_cond), pert["sync"], self.emag_scale, self.paper_formula)
        
        noise_pred = uncond.clone()
        if self.video_scale > 0:
            noise_pred += self.video_scale * (video_emag - uncond)
        if self.audio_scale > 0:
            noise_pred += self.audio_scale * (audio_emag - uncond)
        if self.sync_scale > 0:
            sync_guidance = sync_emag - uncond
            if self.video_scale > 0 or self.audio_scale > 0:
                combined_quality = (self.video_scale * (video_emag - uncond) +
                                    self.audio_scale * (audio_emag - uncond))
                combined_quality_norm = combined_quality.norm() + 1e-8
                projection = (sync_guidance * combined_quality).sum() / (combined_quality_norm ** 2) * combined_quality
                sync_guidance = sync_guidance - projection
            noise_pred += self.sync_scale * sync_guidance
        return noise_pred
    
    def _should_apply(self, current_step):
        """Check if guidance should be applied based on step schedule"""
        if self.total_steps is None or self.total_steps == 0:
            return True
        
        start_step = int(self.start_percent * self.total_steps)
        end_step = int(self.end_percent * self.total_steps)
        
        # Apply between end_step and start_step (diffusion goes high->low noise)
        return end_step <= current_step <= start_step
    
    def _register_emag_hooks(self, ema_attention):
        """Register EMA perturbation hooks (same as original EMAG)"""
        self._remove_emag_hooks()
        
        try:
            model = self.model_patcher.model
            blocks = self._find_transformer_blocks(model)
            
            if blocks is None:
                print("[EMASync] Warning: Could not find transformer blocks")
                return
            
            if self.adaptive_layers:
                layers_to_perturb = self._select_layers_adaptive(blocks)
            else:
                layers_to_perturb = list(range(len(blocks)))
            
            for idx in layers_to_perturb:
                if idx >= len(blocks):
                    continue
                block = blocks[idx]
                self._hook_attention_modules(block, idx, ema_attention)
            
            print(f"[EMASync] Registered {len(self._hook_handles)} hooks on layers {layers_to_perturb}")
                        
        except Exception as e:
            print(f"[EMASync] Warning: Could not register hooks: {e}")
            import traceback
            traceback.print_exc()
    
    def _find_transformer_blocks(self, model):
        """Find transformer blocks — supports H3, SD3/Flux, LTX2, UNet."""
        blocks, arch = get_transformer_blocks(self.model_patcher)
        self._arch = arch
        return blocks
    
    def _hook_attention_modules(self, block, layer_idx, ema_attention):
        """Hook attention modules — H3-aware (single self-attn, no cross-attn)."""
        arch = getattr(self, '_arch', 'unknown')
        modules = find_attention_modules(block, arch)
        
        if modules['self'] is not None:
            handle = modules['self'].register_forward_hook(
                self._make_emag_hook(layer_idx, 'self', ema_attention)
            )
            self._hook_handles.append(handle)
        
        if self.perturb_img_to_text and modules['cross'] is not None:
            handle = modules['cross'].register_forward_hook(
                self._make_emag_hook(layer_idx, 'cross', ema_attention)
            )
            self._hook_handles.append(handle)
    
    def _remove_emag_hooks(self):
        """Remove all EMA hooks"""
        for handle in self._hook_handles:
            try:
                handle.remove()
            except:
                pass
        self._hook_handles.clear()
    
    def _make_emag_hook(self, layer_idx, attn_type, ema_attention):
        """Create EMA perturbation hook"""
        decay = self.ema_decay
        guider = self
        
        def hook(module, input, output):
            if isinstance(output, tuple):
                attn_output = output[0]
                rest = output[1:]
            else:
                attn_output = output
                rest = None
            
            key = f"layer_{layer_idx}_{attn_type}"
            if guider._ema_branch is not None:
                key = f"{key}_{guider._ema_branch}"
            
            if key in ema_attention:
                ema_attn = ema_attention[key]
                
                if ema_attn.shape == attn_output.shape:
                    old_ema = ema_attn
                    new_ema = (decay * ema_attn + (1.0 - decay) * attn_output.detach())
                    ema_attention[key] = new_ema
                    
                    if rest is not None:
                        return (old_ema,) + rest
                    else:
                        return old_ema
                else:
                    print(f"[EMASync] Shape mismatch for {key}: {ema_attn.shape} vs {attn_output.shape}. Reinitializing.")
                    ema_attention[key] = attn_output.detach().clone()
                    return output
            
            ema_attention[key] = attn_output.detach().clone()
            return output
        
        return hook
    
    def _select_layers_adaptive(self, blocks):
        """Adaptive layer selection — extended for H3's 50-block architecture."""
        arch = getattr(self, '_arch', 'unknown')
        return select_layers_adaptive(len(blocks), arch)