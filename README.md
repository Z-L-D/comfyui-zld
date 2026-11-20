# ZLD NODES FOR COMFYUI

Guiders, samplers and helpers for LTX-2 and MiniMax H3 video generation. Every node below comes with a wiring diagram and a parameter reference. Each reference says what the setting controls and what to expect when you raise it, lower it, or switch it on or off.

**Diagram key:** coloured wires follow ComfyUI's type colours (MODEL purple, CONDITIONING orange, LATENT pink, VAE red, IMAGE blue, MASK green, GUIDER teal, SAMPLER violet, SIGMAS slate, AUDIO cyan). The ZLD node is the one with the green header. Dashed boxes, dashed wires and grey italic sockets are optional. Values shown in the node are the defaults. The diagrams follow your GitHub light or dark theme.

## Contents

- Guiders: [EMAG Guider](#emag-guider) · [EMAG + SyncCFG Hybrid Guider](#emag--synccfg-hybrid-guider) · [LTX-2 Scheduled Enhance-A-Video](#ltx-2-scheduled-enhance-a-video) · [Frequency-Decomposed Temporal Guidance](#frequency-decomposed-temporal-guidance)
- Samplers: [SA-RF-Solver Sampler](#sa-rf-solver-sampler) · [RF-Solver Sampler](#rf-solver-sampler)
- LTX-2 utility: [LTXV Img2Vid Inplace (No Crop)](#ltxv-img2vid-inplace-no-crop)
- MiniMax H3: [H3 Dual-Clock SA-RF-Solver](#h3-dual-clock-sa-rf-solver) · [H3 Freq-Decomp Temporal Guidance](#h3-freq-decomp-temporal-guidance) · [H3 Architecture Info](#h3-architecture-info) · [H3 Split Detail Sampler](#h3-split-detail-sampler-sam3-face) · [H3 Encode To Template](#h3-encode-to-template-v2v-init)
- [LTX Cinema workflows](#ltx-cinema-workflows) · [Papers referenced](#papers-referenced)

---------------------

## EMAG Guider

`ZLD/sampling/guiders`. A drop-in replacement for CFGGuider. On each step it runs the model a second time with some attention layers swapped for an exponential moving average (EMA) of their earlier outputs. That gives a "hard negative" that is almost right, and the guider pushes the result away from it, which sharpens detail and suppresses small artifacts. On MiniMax H3 it hooks blocks 20, 25, 30 and 35 of the 50-block DiT, self-attention only.

Based on [EMAG](https://arxiv.org/abs/2512.17303) (Yadav et al.). The official code is at [drkkgy/EMAG](https://github.com/drkkgy/EMAG). This implementation averages each attention block's output rather than the attention map, and perturbs four fixed layers rather than one adaptive layer.

<img src="docs/diagrams/emag-guider.svg" alt="EMAG Guider wiring diagram" width="100%">

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| model, positive, negative | inputs | The model and prompts, exactly as for CFGGuider. | — |
| cfg | 0–100 (7.0) | Ordinary classifier-free guidance strength (w in Eq. 16). | Higher follows the prompt harder, with more contrast and saturation, and burns in at extremes. Lower is looser and softer. At 1.0 the negative prompt has no effect. Distilled LTX-2 and H3 checkpoints usually want 1.0. |
| emag_scale | 0–10 (1.75) | Strength of the push away from the EMA-perturbed prediction (w_e). | Higher gives crisper edges and textures and fewer small artifacts, then oversharpening, halos and flicker. Lower is subtler. With `paper_formula` off, 0 still adds nothing, and 1.75 here equals 2.75 in the paper. With it on, 1.0 means no EMAG effect and the paper's default is 1.5. |
| ema_decay | 0–0.999 (0.9) | How slowly the moving average follows the live attention (higher means longer memory). | Higher makes the negative lag further behind the current step (older, blurrier structure), so the guidance is stronger and coarser. Lower keeps it close to the current step, so the guidance is weaker and finer. The paper uses 0.988. |
| start_percent | 0–1 (1.0) | Where in the schedule EMAG switches on, as the fraction of the run still remaining (1.0 = first step). | Lower starts EMAG later and leaves the early composition steps as plain CFG. **Only takes effect with `fix_schedule` on.** |
| end_percent | 0–1 (0.2) | Where EMAG switches off, as the fraction remaining (0.2 = skip the last 20%). | Higher stops earlier and leaves more of the fine-detail steps as plain CFG (less risk of grain). 0 runs EMAG to the end. **Only takes effect with `fix_schedule` on.** |
| adaptive_layers | on/off (on) | Which blocks get the EMA swap. | On hooks the four mid-depth blocks picked per architecture (H3: 20, 25, 30, 35). Off hooks **every** block, which gives a much stronger and often destructive perturbation. Leave it on. |
| perturb_img_to_text | on/off (on) | Also hook cross-attention on models that have it (SD, LTX-2). | Off gives EMAG-I (self-attention only): gentler, with less effect on prompt adherence. It has no effect on H3, which has no cross-attention. |
| paper_formula | on/off (off) | Eq. 15 as written in the paper: `pert + w_e·(cond − pert)`. | Off keeps the legacy form, which is one unit stronger. On matches the paper and official code, so lower-looking numbers give the same strength. To reproduce an old render with it on, add 1 to its old emag_scale. |
| fix_schedule | on/off (off) | Makes start_percent and end_percent actually work, measured on the sampler's sigma schedule. | Off keeps the legacy behaviour, where EMAG runs on every step and the two percentages are ignored. On applies the window and runs the steps outside it as plain CFG. Multi-step samplers and split-sigma chains are handled. |
| clean_uncond | on/off (off) | Takes the unconditional prediction from a clean pass, gives each branch its own EMA, and skips the uncond pass when cfg is 1. | Off keeps legacy behaviour: the uncond is also perturbed, and on H3 the cond and uncond share one EMA. On follows the paper's Eq. 16. It costs the same 3 model calls per step with CFG and 2 at cfg 1, instead of 3. |

Setting `paper_formula`, `fix_schedule` and `clean_uncond` all on, with `emag_scale` 1.5 and `ema_decay` 0.988, is the closest match to the official release that the hook-based approach allows.

---------------------

## EMAG + SyncCFG Hybrid Guider

`ZLD/sampling/guiders`. EMAG combined with Harmony's synchronisation guidance for joint audio-video models (written for LTX-2). Video, audio and a sync term are guided separately. The sync term is projected so it only adds the part that isn't already in the quality guidance, which keeps lip and sound alignment from being traded away for sharpness.

Based on [EMAG](https://arxiv.org/abs/2512.17303) and [Harmony](https://arxiv.org/abs/2511.21579).

<img src="docs/diagrams/emasync-guider.svg" alt="EMAG + SyncCFG Hybrid Guider wiring diagram" width="100%">

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| model, positive, negative | inputs | Model and prompts. | — |
| audio_positive, video_positive | optional inputs | Separate prompts for the audio and video branches. They are only used when `separate_audio_video_cond` is on. | Without them, all three branches use `positive`, so the audio, video and sync terms point the same way and mostly act like one big CFG term. |
| mode | EMAG_ONLY / SYNCCFG_ONLY / HYBRID (HYBRID) | Which guidance runs. | EMAG_ONLY is identical to the EMAG Guider and uses `cfg`. SYNCCFG_ONLY gives alignment-focused guidance with no EMA perturbation (4 model calls per step). HYBRID does both. It is the most expensive mode: 8 model calls per step, or 3 with `clean_uncond`. |
| cfg | 0–100 (7.0) | CFG strength. **Used only in EMAG_ONLY**; the other modes use the three scales below. | As for the EMAG Guider. |
| emag_scale, ema_decay | as EMAG (1.75, 0.9) | EMAG strength and memory, in EMAG_ONLY and HYBRID. | As for the EMAG Guider. In HYBRID it is applied to every branch. |
| sync_scale | 0–20 (3.0) | Strength of the synchronisation term (s_sync). | Higher gives tighter audio-video alignment (lip sync, hits landing on beats), but at high values motion can stiffen. 0 turns sync guidance off. |
| video_scale | 0–20 (3.0) | Guidance strength for the video branch (s_v). | Works like cfg for the picture: higher is sharper and follows the prompt harder, then over-baked. Lower is softer. Keep it below a normal cfg, because the three terms add up. |
| audio_scale | 0–20 (2.0) | Guidance strength for the audio branch (s_a). | Higher gives cleaner, more prompt-faithful audio, then a harsh or metallic sound. Lower is more natural but can turn muddy. |
| start_percent, end_percent | 0–1 (1.0, 0.2) | Window in which the guider runs, as for EMAG. Outside it the guider falls back to plain CFG at `cfg`. | Only takes effect with `fix_schedule` on. |
| adaptive_layers, perturb_img_to_text | on/off (on, on) | As for the EMAG Guider. | As for the EMAG Guider. |
| separate_audio_video_cond | on/off (off) | Use `audio_positive` and `video_positive` for those branches. | On without both inputs connected logs a warning and falls back to shared conditioning. |
| paper_formula, fix_schedule, clean_uncond | on/off (off) | The same three corrections as the EMAG Guider. | With `clean_uncond` on in HYBRID, the uncond is never perturbed, and identical conditionings are evaluated once. With shared prompts that is 3 model calls per step instead of 8. |

---------------------

## LTX-2 Scheduled Enhance-A-Video

`ZLD/sampling/guiders`. A per-step schedule for Enhance-A-Video's temperature τ, based on Kijai's node. A high τ early on strengthens cross-frame attention for coherent motion. Tapering it later lets fine detail come back.

<img src="docs/diagrams/ltx2-scheduled-eav.svg" alt="LTX-2 Scheduled Enhance-A-Video wiring diagram" width="100%">

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| schedule | comma list (`3.0, 2.5, 2.0, 1.5, 1.0, 0.8, 0.6, 0.5`) | τ for each step, first to last. | Higher early values give steadier motion and identity across frames, with less flicker. Values above about 1 late in the run smear fine texture. 1.0 means no change for that step. Below 1 softens attention, so frames are more independent and detail is crisper. |
| expected_steps | 1–1000 (8) | How many values `schedule` must contain. It must match your scheduler's step count. | A mismatch stops the run with an error, on purpose. |
| temporal_only | on/off (on) | On scales attention by the Enhance-A-Video cross-frame factor. Off multiplies every attention score by τ directly. | Off is much stronger and cruder: τ above 1 sharpens all attention (contrast, posterised detail), and below 1 blurs it. |
| print_schedule | on/off (on) | Prints τ and the enhancement factor to the console. | Logging only. |

> **Check it is running.** The step counter advances once per attention call, not once per sampling step, so the schedule runs through faster than the step count. In current ComfyUI the LTX-2 attention path also doesn't call `attn1_patch` hooks. If you don't see `[LTX2Enhance] Step …` lines in the console during sampling, the node isn't affecting the render.

---------------------

## Frequency-Decomposed Temporal Guidance

`ZLD/sampling/guiders`. A model patch that splits each denoised prediction into low- and high-frequency Haar sub-bands and boosts the high-frequency (detail) bands. It can also blend each step's detail with the previous step's detail to calm flicker. The boost is strongest at `start_sigma` and fades to nothing at `end_sigma`. Based on [FDG](https://arxiv.org/abs/2506.19713).

<img src="docs/diagrams/freq-decomp-temporal-guidance.svg" alt="Frequency-Decomposed Temporal Guidance wiring diagram" width="100%">

| Parameter | Range (default) | What it controls | Raising / lowering |
|---|---|---|---|
| hf_guidance_scale | 0–5 (1.5) | Multiplier on the high-frequency sub-bands at the start of the window. | Higher gives more texture, edge definition and micro-contrast, then crunchy edges, ringing and sparkle noise. 1.0 means no boost. Below 1 smooths detail away (softer, plasticky). |
| temporal_consistency_strength | 0–1 (0.3) | How much of the previous sampling step's high-frequency detail is mixed into the current step. It works across steps, not across frames. | Higher stabilises detail between steps (less boiling texture), but holds on to early, coarse detail. 0 turns it off. |
| start_sigma | 0–1 (0.9) | Noise level where the effect begins (full strength). | Lower starts later, leaving composition untouched and affecting only detail-forming steps. |
| end_sigma | 0–1 (0.1) | Noise level where the effect has faded to zero. | Higher stops earlier, which protects the final clean-up steps from added grain. Lower carries the boost almost to the end. |

Needs an even latent height and width. The H3 version below handles odd sizes.

---------------------

## SA-RF-Solver Sampler

`ZLD/sampling/solvers`. A stochastic sampler for rectified-flow models (LTX-2, H3, Flux, SD3, Wan). Each step predicts the clean image, then re-noises it with a mix of the predicted noise and fresh noise (DDIM-η for flow models). Use it as the `sampler` input of SamplerCustomAdvanced.

<img src="docs/diagrams/sa-rf-solver.svg" alt="SA-RF-Solver Sampler wiring diagram" width="100%">

| Parameter | Range (default) | What it controls | Raising / lowering |
|---|---|---|---|
| eta | 0–2 (1.0) | Share of fresh noise injected each step. 0 is a deterministic ODE (like Euler), and 1 replaces all predicted noise with fresh noise (ancestral). | Higher gives more variety and self-correction (better on LTX-2), with less carry-over of early mistakes, but slightly softer results and less seed reproducibility between step counts. Lower is more deterministic and follows the trajectory tightly. Above 1 adds extra noise (experimental): grainier output that needs more steps. |
| s_noise | 0–2 (1.0) | Scale of the fresh noise. Only matters when eta is above 0. | Above 1 over-noises: more grain and texture, and can stay noisy at low step counts. Below 1 under-noises: smoother, flatter and sometimes darker or waxy. |
| predictor | euler / rf_solver_2 / ab2 (euler) | How the clean image is estimated. euler costs 1 model call per step. rf_solver_2 costs 2 and gives a better estimate. ab2 costs 1 and reuses the previous step's velocity. | rf_solver_2 is more accurate per step (useful at low step counts) for about twice the time. ab2 gets some of that accuracy at 1 call per step after the first, by reusing the previous step's velocity. |
| sde_start | 0–1 (0.0) | Lower edge of the noise range where `eta` applies, as a fraction of the first sigma. Below it, steps are deterministic. | Raise it (for example to 0.2) to make the last steps deterministic, for cleaner, less grainy final detail. |
| sde_end | 0–1 (1.0) | Upper edge of that range. Above it, steps are deterministic. | Lower it (for example to 0.8) so the first steps are deterministic, which locks composition earlier. |

---------------------

## RF-Solver Sampler

`ZLD/sampling/solvers`. A pure deterministic ODE sampler for rectified flow. Use it when you need exact reproducibility or inversion. For best quality on LTX-2, use SA-RF-Solver with eta 1.0. Based on [RF-Solver](https://arxiv.org/abs/2411.04746).

<img src="docs/diagrams/rf-solver.svg" alt="RF-Solver Sampler wiring diagram" width="100%">

| Parameter | Range (default) | What it controls | Raising / lowering |
|---|---|---|---|
| order | 1–2 (2) | 1 is Euler (1 model call per step). 2 is RF-Solver-2 (2 calls per step, second-order accurate). | 2 gives cleaner results at the same step count, or the same quality in fewer steps, at about twice the cost per step. 1 is fastest. |

---------------------

## LTXV Img2Vid Inplace (No Crop)

`conditioning/video_models`. The stock LTX-2 image-to-video node with one change: the image is resized straight to the latent's size instead of cover-and-centre-cropped. Multi-segment and multi-stage image-to-video workflows stay aligned with the source framing.

<img src="docs/diagrams/ltxv-img2vid-nocrop.svg" alt="LTXV Img2Vid Inplace (No Crop) wiring diagram" width="100%">

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| vae, image, latent | inputs | LTX-2 video VAE, the start image, and the empty video latent that sets size and length. | — |
| strength | 0–1 (1.0) | How firmly the first frame is held to the image (the noise mask on those frames is 1 − strength). | 1.0 locks the opening frame to the image. Lower lets the model repaint it: more natural motion out of the first frame, with more drift from the source. 0 keeps the image only as a starting point. |
| bypass | on/off (off) | Skip the node. | On returns the latent untouched (text-to-video). |

The image is stretched to the target aspect, so give it the latent's aspect ratio to avoid distortion.

---------------------

## MiniMax H3 support

All architecture-aware nodes (EMAG, EMASync, SA-RF-Solver, RF-Solver) detect MiniMax H3's 50-block single-stream DiT. On H3 the EMAG guiders hook self-attention on blocks 20, 25, 30 and 35 (40–70% depth). H3 has no cross-attention, because text enters through the packed token sequence, so `perturb_img_to_text` does nothing there.

### H3 Dual-Clock SA-RF-Solver

`ZLD/sampling/solvers`. SA-RF-Solver with H3-tuned defaults and the SDE active over the whole run. On ComfyUI 0.30.0 and later, `ModelSamplingAV` handles H3's separate video and audio noise schedules, so this works like SA-RF-Solver. On older builds, use it for correct audio denoising.

<img src="docs/diagrams/h3-dual-clock-solver.svg" alt="H3 Dual-Clock SA-RF-Solver wiring diagram" width="100%">

| Parameter | Range (default) | What it controls | Raising / lowering |
|---|---|---|---|
| eta | 0–2 (1.0) | Fresh-noise share per step, as in SA-RF-Solver. | Higher gives more variety and self-correction. Lower is more deterministic. |
| s_noise | 0–2 (1.0) | Scale of the fresh noise. | Above 1 is grainier, below 1 smoother and waxier. |
| predictor | euler / rf_solver_2 / ab2 (euler) | Clean-image estimator, as in SA-RF-Solver. | rf_solver_2 is more accurate at twice the cost. euler is the H3 default. |

### H3 Freq-Decomp Temporal Guidance

`ZLD/sampling/guiders`. Frequency-Decomposed Temporal Guidance with lower defaults for H3, which is more sensitive to high-frequency boosts. It also handles odd latent sizes.

<img src="docs/diagrams/h3-freq-decomp-temporal-guidance.svg" alt="H3 Freq-Decomp Temporal Guidance wiring diagram" width="100%">

| Parameter | Range (default) | What it controls | Raising / lowering |
|---|---|---|---|
| hf_guidance_scale | 0–5 (1.3) | High-frequency boost at the start of the window. | As for FDTG. Go up in small steps on H3, because ringing appears sooner. |
| temporal_consistency_strength | 0–1 (0.2) | Blend with the previous step's detail. | H3 is already temporally stable. Keep this low; higher values hold on to coarse early detail. |
| start_sigma, end_sigma | 0–1 (0.9, 0.1) | Window over which the boost fades from full to none. | As for FDTG. |

### H3 Architecture Info

`ZLD/utils`. A diagnostic pass-through. It reports whether the model is H3, its block count, and which blocks EMAG would hook. Wire it inline before a guider.

<img src="docs/diagrams/h3-architecture-info.svg" alt="H3 Architecture Info wiring diagram" width="100%">

| Parameter | Range (default) | What it controls | Notes |
|---|---|---|---|
| model | input | The model to inspect. It is passed through unchanged on the `model` output. | `arch_info` is a text report; it is also printed to the console. |

### H3 Split Detail Sampler (SAM3 Face)

`ZLD/sampling/samplers`. A shared-trajectory face detailer that replaces SamplerCustomAdvanced. Stage 1 samples the full frame down to `split_sigma`. SAM3 then finds the face in the predicted image, and a smoothed, fixed-size crop follows it. The crop is zoomed to full canvas and re-noised. The face branch and the full frame then finish in lockstep, and the face is pushed back into the full frame every `sync_every` steps. Finally both are decoded, colour-matched and composited.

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

Needs a ComfyUI build with native H3 (`comfy_extras/nodes_minimax_h3.py`) and native SAM3 (`comfy_extras/nodes_sam3.py`). Its dependencies load only when it runs, so the rest of the pack still loads on older builds.

<img src="docs/diagrams/h3-split-detail-sampler.svg" alt="H3 Split Detail Sampler wiring diagram" width="100%">

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| noise, guider, sampler, sigmas, latent_image | inputs | The usual SamplerCustomAdvanced inputs. Any guider works, including EMAG. Use a single-step sampler such as euler: stage 2 runs in chunks, and multistep samplers lose their history at every sync. | — |
| vae | input | H3 video VAE, used to decode the predicted image for SAM3 and to encode the crop. | — |
| sam3_model, sam3_conditioning | inputs | SAM3 model and its text prompt, for example `face`. | — |
| face_positive | optional input | A separate prompt or H3 reference conditioning for the face branch (likeness references go here). | Unconnected, the face branch uses your main positive with its keyframe guides removed. |
| face_mask | optional input | Supplies the face mask yourself and skips SAM3 at the split. | Useful when SAM3 picks the wrong object. With it connected, `retrack_final` is ignored. |
| split_sigma | 0.01–0.99 (0.25) | Noise level where the face branch splits off. | Higher (0.35–0.45) gives the face more freedom to gain detail, with more risk of identity or pose drift and a visible seam. Lower locks the face tighter to the composition but adds less detail. On short schedules with no step between this value and 0, it splits at the last nonzero sigma, which gives stage 2 a single step. |
| crop_padding | 1–4 (1.6) | Crop size relative to the face's box (95th percentile over the clip). | Higher includes more hair, neck and background, for a smoother blend but less zoom and detail. Lower zooms tighter for more facial detail, with a risk of clipping the face when it moves. |
| min_crop_frac | 0.05–1 (0.18) | Smallest crop width as a fraction of the frame, which caps the zoom. | Lower allows more zoom on small, distant faces. Higher limits zoom. The console prints the zoom; under about 1.4× the face branch adds little. |
| track_smoothing | 0–48 (6.0) | Gaussian smoothing, in frames, on the crop's path. | Higher gives a steadier crop (no jitter) that lags fast head moves. Lower follows tightly, but jitter can show as a wobbling face. |
| sync_every | 0–100 (4) | Steps between pushes of the face branch's prediction into the full frame. | Lower gives a tighter neck and hair seam, because the full frame adapts to the refined face, at the cost of extra sampler restarts. 0 runs the branches independently: cheapest, with more seam risk. |
| sync_strength | 0–1 (1.0) | How fully each sync replaces the full frame's face with the face branch's. | Lower is a partial blend: a softer seam with less of the refined detail carried over. 0 is the same as no sync. |
| share_audio | on/off (on) | Copies the full branch's soundtrack state into the face branch at each sync. | Keep it on, so lip motion in the zoomed branch stays tied to the final audio. Off lets the face branch drift to its own audio, which risks lip-sync mismatch. |
| mask_grow | 0–256 px (12) | Dilation of the composite mask. | Higher pastes more of the refined crop around the face (forehead, jaw). Lower keeps the paste tight to the face. |
| mask_feather | 0–256 px (24) | Blur on the composite mask edge. | Higher gives a softer, less visible seam, but detail fades out near the edge. Lower is crisper, with a more visible boundary. |
| retrack_final | on/off (on) | Re-runs SAM3 on the finished full frame to build the composite mask. | On gives a tighter, more accurate mask (the face may have moved since the split), at the cost of one more SAM3 pass. Off reuses the split-time mask. |
| color_match | 0–1 (1.0) | Matches the face crop's colour statistics to the full frame inside the mask. | Lower keeps the face branch's own colours, which can show a tint or brightness step at the seam. |
| sam3_threshold | 0–1 (0.5) | SAM3 detection confidence. | Higher means fewer false detections, but faces can be missed in some frames (the crop path interpolates over gaps). Lower catches more faces, but may grab hands or background. |
| object_index | −1 to 63 (−1) | Which tracked object to refine. −1 picks the largest. | Set it to refine a specific person when several are tracked. Indices follow SAM3's track order. |

Outputs: `latent` (full branch, with audio; decode the soundtrack from this), `face_latent`, `images` (stitched), `face_images` (the zoomed refined crop), `composite_mask`, `crop_info` (JSON boxes). H3 runs batch size 1, so the two branches run one after the other. Expect roughly stage 1 plus twice stage 2 in time.

### H3 Encode To Template (V2V Init)

`ZLD/latent`. Encodes a video into an H3 AV latent for video-to-video. It snaps the clip to H3's 17k+5 frame grid, resizes it to the template latent's resolution, and returns a proper video+audio latent, optionally with the real soundtrack in the audio slot. Feed it to a sampler with the lower part of the schedule (SplitSigmas) to control how much is changed.

<img src="docs/diagrams/h3-encode-to-template.svg" alt="H3 Encode To Template wiring diagram" width="100%">

| Parameter | Range (default) | What it controls | Raising / lowering, options |
|---|---|---|---|
| pixels | input | Source frames. Longer clips are trimmed to the template's length (a warning is printed). | — |
| vae | input | H3 video VAE. | — |
| template_latent | input | An Empty MiniMax H3 AV Latent (or H3 Image to Video output) that sets resolution and length. | — |
| audio, audio_vae | optional inputs | Real soundtrack plus the H3 audio VAE, encoded into the audio slot. | Without them the template's audio slot is kept. |
| pad_mode | reflect / repeat (reflect) | How short clips are padded to the template's length. | `reflect` plays the clip backwards to fill, so motion continues smoothly. `repeat` freezes on the last frame, which gives a static tail. |

The second output, `source_frames`, is the original frame count, so you can trim the decoded result back to the source length. The SplitSigmas step sets edit strength: a later split keeps more of the source, and an earlier one changes more.

---------------------

## LTX Cinema Workflows

| Component | High | Medium | Low | Fast |
|-----------|------|--------|-----|------|
| **S2 Guider** | EMASyncGuider HYBRID | EMAGGuider | EMAGGuider | CFGGuider (cfg=1) |
| **S2 Sampler** | SA-RF-Solver (`rf_solver_2`, η=1.05) | SA-RF-Solver (`rf_solver_2`, η=1.05) | SA-Solver (τ=1.0) | SA-Solver (τ=1.0) |
| **S3/S4 Guider** | EMASyncGuider HYBRID | EMAGGuider | EMAGGuider | CFGGuider (cfg=1) |
| **S3/S4 Sampler** | SA-RF-Solver (`euler`, η=1.0) | SA-RF-Solver (`euler`, η=1.0) | SA-Solver (τ=0.2) | SA-Solver (τ=0.2) |
| **EMAG active** | Yes (via SyncCFG) | Yes (end=0.2)¹ | Yes (end=0.2)¹ | No (end=1.0 = disabled) |
| **Sync scheduling** | Yes (0.9→0.7) | No | No | No |
| **Duration (RTX3090)** | ~25m / 5s | ~16m / 5s | ~12m / 5s | ~6m / 5s |

¹ These workflows were saved before `fix_schedule` existed, so EMAG actually runs on every step in them. Switch `fix_schedule` on to get the end=0.2 window.

---------------------

## Papers Referenced

| Technique | Paper | arXiv |
|-----------|-------|-------|
| RF-Solver | Wang et al., 2024 | [2411.04746](https://arxiv.org/abs/2411.04746) |
| SA-Solver | Xue et al., NeurIPS 2023 | — |
| EMAG | Yadav et al., ECCV 2026 | [2512.17303](https://arxiv.org/abs/2512.17303) · [code](https://github.com/drkkgy/EMAG) |
| Harmony | Teng Hu et al. 2025 | [2511.21579](https://arxiv.org/abs/2511.21579) |
| Enhance-A-Video | NUS HPC AI Lab, 2025 | [2502.07508](https://arxiv.org/abs/2502.07508) |
| CFG-Zero* | Fan et al., 2025 | [2503.18886](https://arxiv.org/abs/2503.18886) |
| FDG | 2025 | [2506.19713](https://arxiv.org/abs/2506.19713) |
| LTX-Video 2 | Lightricks, 2026 | [2601.03233](https://arxiv.org/abs/2601.03233) |
