# ZLD NODES FOR COMFYUI

## EMAG 
EMAG (Exponential Moving Average Guidance) Guider Node is a drop-in replacement for CFGGuider that applies EMA-based attention perturbation
to create hard negatives for improved guidance. 

Based on: "EMAG: Exponential Moving Average Guidance for Diffusion Models" 
Paper equations implemented: Eq. 12 (EMA), Eq. 15 (EMAG update), Eq. 16 (CFG with EMAG)


## EMASync
EMAG + SyncCFG Hybrid Guider Node combines Exponential Moving Average Guidance with Synchronization-Enhanced CFG for  
improved audio-video generation alignment.
  
Modes:
- EMAG_ONLY: Standard EMAG guidance (original behavior)
- SYNCCFG_ONLY: Pure SyncCFG without EMA perturbation
- HYBRID: EMAG perturbation + SyncCFG guidance structure

Based on: 
- "EMAG: Exponential Moving Average Guidance for Diffusion Models"
- "Harmony: Harmonizing Audio and Video Generation through Cross-Task Synergy"


## Scheduled EAV LTX2
Based on the node by Kijai, this expands this node by providing the ability to schedule the Enhance-A-Video tau value. EAV can disrupt and suppress high frequency (fine) details that are desired in later steps. This allows you to mitigate that occurrence while gaining substantial coherence improvements with lower frequencies earlier in the process.


## FDTG
Frequency-Decomposed Temporal Guidance for video diffusion models applies wavelet decomposition to the model's velocity prediction, then applies differentiated guidance to low-vs-high frequency bands with optional temporal consistency enforcement on high-frequency content.


## RF-Solver 
RF-Solver: Pure deterministic ODE sampler for rectified flow models.

Use this when you need deterministic output (reproducibility, inversion). For best generation quality on LTX-2, use SA-RF-Solver with eta=1.0.


## SA-RF-Solver
SA-RF-Solver v2: Proper SDE sampler for Rectified Flow models.

The key parameter is ETA:
  0.0 = Deterministic ODE (like Euler/RF-Solver)
  1.0 = Full ancestral SDE (fresh noise each step — best for LTX-2)

The predictor controls how x̂₀ is estimated:
  euler = 1 NFE (matches SA-Solver predictor_order=1)
  rf_solver_2 = 2 NFE (better x̂₀ via second-order correction)
  ab2 = 1 NFE after warmup (reuses velocity history)

Empirically, eta=1.0 + euler matches SA-Solver's best LTX-2 settings.

## LTXVImgToVideoInplaceNoCrop
Drop-in replacement that resizes the input image to the target latent dimensions WITHOUT center-cropping.  The only change from the stock node is  "center" -> "disabled"  in the common_upscale call, which forces a direct resize (stretch-to-fit) instead of cover-then-crop. This allows for multi-staged multi-segmented generation of i2v workflows without your images becoming misaligned from the original node.

---------------------

## MiniMax H3 Support

All architecture-aware nodes (EMAG, EMASync, SA-RF-Solver, RF-Solver) now detect and handle MiniMax H3's 50-block single-stream DiT. The following changes were made:

**EMAG/EMASync on H3:**
- Block detection finds H3's `model.diffusion_model.blocks` (50 blocks)
- Adaptive layer selection targets blocks 20, 25, 30, 35 (40–70% depth) — the H3 equivalent of the paper's 12–15 range for 28-block models
- Only hooks self-attention (H3 has no cross-attention; text conditioning enters via packed token sequence and AdaLN)
- The `perturb_img_to_text` toggle is ignored on H3 (harmless — nothing to hook)

**H3-Specific Nodes:**

### H3 Dual-Clock SA-RF-Solver
SA-RF-Solver with H3-tuned defaults. On ComfyUI ≥0.30.0, the dual-clock schedule is handled natively by `ModelSamplingAV`. On older builds, use this for correct audio denoising.

### H3 Freq-Decomp Temporal Guidance
Applies wavelet-based frequency decomposition to the video portion of H3's packed latent, leaving audio untouched. Lower default scale (1.3) than LTX-2 (1.5) because H3 is more sensitive to HF perturbation.

### H3 Architecture Info
Diagnostic node that reports whether a model is H3, block count, and which EMAG layers would be targeted. Wire it inline to verify hook placement.

### H3 Split Detail Sampler (SAM3 Face)
Shared-trajectory face detailer. The face is refined *inside* the generation instead of after it. Found under **ZLD/sampling/samplers**.

```
sigma_max ── stage 1: full frame ──► split_sigma
                                       │ x0 prediction → H3 VAE decode → SAM3 track
                                       │ smoothed fixed-size crop (frame aspect)
                                       │ crop → upscale to canvas → encode → re-noise
                                       ▼
split_sigma ── stage 2: [full | face] lockstep ──► 0
                 every sync_every steps: face x0 → full x0 inside mask (noise kept)
                                       ▼
                 decode both → SAM3 re-track → colour match → feathered composite
```

Needs a ComfyUI build with native H3 (`comfy_extras/nodes_minimax_h3.py`) and native SAM3 (`comfy_extras/nodes_sam3.py`). Its dependencies are imported only when the node runs, so the rest of the pack still loads on older builds.

| Input | Connect |
|---|---|
| noise | RandomNoise |
| guider | CFGGuider (or any ZLD guider) built from the H3 model + positive/negative |
| sampler | KSamplerSelect (euler is the safest for chunked stage 2) |
| sigmas | your full schedule (BasicScheduler etc., after ModelSamplingMiniMaxH3) |
| latent_image | Empty MiniMax H3 AV Latent, or the latent from MiniMax H3 Image to Video |
| vae | minimax_h3_video_vae |
| sam3_model | SAM3 checkpoint loader → MODEL |
| sam3_conditioning | CLIPTextEncode("face") with the SAM3 CLIP |
| face_positive (opt) | a separate prompt / H3 Reference-to-Video cond for the face (likeness refs go here) |
| face_mask (opt) | skip SAM3 at the split and use this mask |

Outputs: `latent` (full branch, with audio — decode the audio from this), `face_latent`, `images` (stitched), `face_images` (the zoomed refined crop), `composite_mask`, `crop_info` (JSON boxes).

Key settings:
- **split_sigma 0.25**: lower = composition locked tighter, less face freedom; higher (0.35–0.45) = more facial detail and risk of drift. On short (distilled) schedules with no sigma between split_sigma and 0, the node splits at the last nonzero sigma, so stage 2 gets a single step. Use a longer schedule if you want the face branch to have more steps.
- **crop_padding / min_crop_frac**: set the zoom. The log prints it; under ~1.4× the branch adds little.
- **sync_every 4**: 0 runs the branches independently (cheapest). Lower values keep the neck/hair seam tighter at the cost of extra sampler restarts. Multistep samplers lose their history at each sync, so prefer euler / res-type single-step samplers here.
- **share_audio**: keeps the face branch on the full branch's soundtrack so lip motion stays tied to it.
- **retrack_final**: re-runs SAM3 on the finished frame for a tighter composite mask.

Notes: H3's DiT raises on batch size > 1, so the two branches are interleaved runs rather than one batched call; cost is roughly stage 1 + 2 × stage 2. The face branch drops the main positive's keyframe guides (a full-frame first frame would fight the crop) but keeps references and text.

### H3 Encode To Template (V2V Init)
Corrected V2V init for H3, under **ZLD/latent**. Snaps the input video to H3's 17k+5 frame grid (1,4,4,4,4 frames per latent), resizes to the template latent's resolution, and returns a proper NestedTensor AV latent, optionally with real audio (via the H3 audio VAE) in the audio slot.

---------------------

## LTX Cinema Workflows

| Component | High | Medium | Low | Fast |
|-----------|------|--------|-----|------|
| **S2 Guider** | EMASyncGuider HYBRID | EMAGGuider | EMAGGuider | CFGGuider (cfg=1) |
| **S2 Sampler** | SA-RF-Solver (`rf_solver_2`, η=1.05) | SA-RF-Solver (`rf_solver_2`, η=1.05) | SA-Solver (τ=1.0) | SA-Solver (τ=1.0) |
| **S3/S4 Guider** | EMASyncGuider HYBRID | EMAGGuider | EMAGGuider | CFGGuider (cfg=1) |
| **S3/S4 Sampler** | SA-RF-Solver (`euler`, η=1.0) | SA-RF-Solver (`euler`, η=1.0) | SA-Solver (τ=0.2) | SA-Solver (τ=0.2) |
| **EMAG active** | Yes (via SyncCFG) | Yes (end=0.2) | Yes (end=0.2) | No (end=1.0 = disabled) |
| **Sync scheduling** | Yes (0.9→0.7) | No | No | No |
| **Duration (RTX3090)** | ~25m / 5s | ~16m / 5s | ~12m / 5s | ~6m / 5s |

---------------------

## Papers Referenced

| Technique | Paper | arXiv |
|-----------|-------|-------|
| RF-Solver | Wang et al., 2024 | [2411.04746](https://arxiv.org/abs/2411.04746) |
| SA-Solver | Xue et al., NeurIPS 2023 | — |
| EMAG | Yadav et al., 2025 | [2512.17303](https://arxiv.org/abs/2512.17303) |
| Harmony | Teng Hu et al. 2025 | [2511.21579](https://arxiv.org/abs/2511.21579) |
| Enhance-A-Video | NUS HPC AI Lab, 2025 | [2502.07508](https://arxiv.org/abs/2502.07508) |
| CFG-Zero* | Fan et al., 2025 | [2503.18886](https://arxiv.org/abs/2503.18886) |
| FDG | 2025 | [2506.19713](https://arxiv.org/abs/2506.19713) |
| LTX-Video 2 | Lightricks, 2026 | [2601.03233](https://arxiv.org/abs/2601.03233) |