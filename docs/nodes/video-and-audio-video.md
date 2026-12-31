# Video and audio-video

[All nodes](../../README.md#contents)

Helpers for LTX-2.x and MiniMax H3. The sync guiders need a joint audio-video model (LTX-2.x or MiniMax H3) unless noted.

---------------------

### LTX-2 Scheduled Enhance-A-Video

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/guiders`. Enhance-A-Video with a per-step enhance weight τ, for LTX-2 and LTX-2 AV. A high τ early on strengthens cross-frame attention for steadier motion and identity. Tapering it later lets fine detail come back. <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

<img src="../diagrams/ltx2-scheduled-eav.svg" alt="LTX-2 Scheduled Enhance-A-Video wiring diagram" width="100%">

**Example workflow:** [ltx2-scheduled-eav.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/ltx2-scheduled-eav.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| schedule | comma list (`3.0, 2.5, 2.0, 1.5, 1.0, 0.8, 0.6, 0.5`) | τ for each sampling step, first to last. If the sampler runs a different number of steps, the list is stretched over the real steps. | Higher values raise the cross-frame boost: steadier motion and less flicker, but too much late in the run smears fine texture and can look over-sharpened. 0 (or any value small enough that the factor clamps at 1) turns that step off. |
| expected_steps | 1–1000 (8) | How many values `schedule` must contain. | A mismatch stops the run with an error, as a typo guard. It no longer has to equal the scheduler's step count. |
| temporal_only | on/off (on) | On: the Enhance-A-Video cross-frame factor described below. Off: an experimental temperature mode that multiplies the video self-attention logits by τ. | Keep it on. In temperature mode τ above 1 sharpens all video attention and below 1 blurs it, and the default schedule (3.0 at the start) is far too strong. Use values between about 0.8 and 1.2 there. |
| print_schedule | on/off (on) | Prints τ for each step and the mean, min and max factor over the layers. | Logging only. |

**How it works.** Enhance-A-Video measures, at each spatial position, how much attention the video tokens pay to the *other* latent frames, and multiplies the video self-attention output by `max(1, mean cross-frame attention × (frames + τ))`. When the model already spreads attention evenly over the frames, the factor is roughly `1 + τ / frames`, so τ = 3 on a 16-frame latent gives about 1.19. When attention stays mostly inside each frame, the factor is clamped to 1 and nothing changes. The console log shows the factor that was actually applied at each step.

Only the video self-attention (`attn1`) of each block is touched. Text cross-attention, audio attention, the audio-video cross-attention and any keyframe or guide tokens pass through unchanged. CFG's conditional and unconditional passes both get the same step's τ.

> **Changed on 2026-11-20.** The earlier version of this node registered an `attn1_patch`, which current ComfyUI's LTX-2 attention never calls, so it had no effect on renders. It now hooks attention through `optimized_attention_override` and works out the step from the sigma, not from a call counter. Saved workflows load unchanged, but the node now actually changes the output. If an old workflow looks over-processed, lower the early schedule values.

---------------------

### Frequency-Decomposed Temporal Guidance

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/guiders`. A model patch that splits each denoised prediction into low- and high-frequency Haar sub-bands and boosts the high-frequency (detail) bands. It can also blend each step's detail with the previous step's detail to calm flicker. The boost is strongest at `start_sigma` and fades to nothing at `end_sigma`. Based on [FDG](https://arxiv.org/abs/2506.19713). <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

<img src="../diagrams/freq-decomp-temporal-guidance.svg" alt="Frequency-Decomposed Temporal Guidance wiring diagram" width="100%">

**Example workflow:** [freq-decomp-temporal-guidance.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/freq-decomp-temporal-guidance.json)

| Parameter | Range (default) | What it controls | Raising / lowering |
|---|---|---|---|
| hf_guidance_scale | 0–5 (1.5) | Multiplier on the high-frequency sub-bands at the start of the window. | Higher gives more texture, edge definition and micro-contrast, then crunchy edges, ringing and sparkle noise. 1.0 means no boost. Below 1 smooths detail away (softer, plasticky). |
| temporal_consistency_strength | 0–1 (0.3) | How much of the previous sampling step's high-frequency detail is mixed into the current step. It works across steps, not across frames. | Higher stabilises detail between steps (less boiling texture), but holds on to early, coarse detail. 0 turns it off. |
| start_sigma | 0–1 (0.9) | Noise level where the effect begins (full strength). | Lower starts later, leaving composition untouched and affecting only detail-forming steps. |
| end_sigma | 0–1 (0.1) | Noise level where the effect has faded to zero. | Higher stops earlier, which protects the final clean-up steps from added grain. Lower carries the boost almost to the end. |

Needs an even latent height and width. The H3 version below handles odd sizes.

---------------------

### LTXV Img2Vid Inplace (No Crop)

<!--zld-tags--><img alt="ZLD original" src="https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`conditioning/video_models`. The stock LTX-2 image-to-video node with one change: the image is resized straight to the latent's size instead of cover-and-centre-cropped. Multi-segment and multi-stage image-to-video workflows stay aligned with the source framing. <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

<img src="../diagrams/ltxv-img2vid-nocrop.svg" alt="LTXV Img2Vid Inplace (No Crop) wiring diagram" width="100%">

**Example workflow:** [ltxv-img2vid-nocrop.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/ltxv-img2vid-nocrop.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| vae, image, latent | inputs | LTX-2 video VAE, the start image, and the empty video latent that sets size and length. | — |
| strength | 0–1 (1.0) | How firmly the first frame is held to the image (the noise mask on those frames is 1 − strength). | 1.0 locks the opening frame to the image. Lower lets the model repaint it: more natural motion out of the first frame, with more drift from the source. 0 keeps the image only as a starting point. |
| bypass | on/off (off) | Skip the node. | On returns the latent untouched (text-to-video). |

The image is stretched to the target aspect, so give it the latent's aspect ratio to avoid distortion.

---------------------

### MiniMax H3 support

All architecture-aware nodes (EMAG, EMASync, SA-RF-Solver, RF-Solver) detect MiniMax H3's 50-block single-stream DiT. On H3 the EMAG guiders hook self-attention on blocks 20, 25, 30 and 35 (40–70% depth). H3 has no cross-attention, because text enters through the packed token sequence, so `perturb_img_to_text` does nothing there.

---------------------

#### H3 Dual-Clock SA-RF-Solver

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/solvers`. SA-RF-Solver with H3-tuned defaults and the SDE active over the whole run. On ComfyUI 0.30.0 and later, `ModelSamplingAV` handles H3's separate video and audio noise schedules, so this works like SA-RF-Solver. On older builds, use it for correct audio denoising. <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

<img src="../diagrams/h3-dual-clock-solver.svg" alt="H3 Dual-Clock SA-RF-Solver wiring diagram" width="100%">

**Example workflow:** [h3-dual-clock-solver.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/h3-dual-clock-solver.json)

| Parameter | Range (default) | What it controls | Raising / lowering |
|---|---|---|---|
| eta | 0–2 (1.0) | Fresh-noise share per step, as in SA-RF-Solver. | Higher gives more variety and self-correction. Lower is more deterministic. |
| s_noise | 0–2 (1.0) | Scale of the fresh noise. | Above 1 is grainier, below 1 smoother and waxier. |
| predictor | euler / rf_solver_2 / ab2 (euler) | Clean-image estimator, as in SA-RF-Solver. | rf_solver_2 is more accurate at twice the cost. euler is the H3 default. |

---------------------

#### H3 Freq-Decomp Temporal Guidance

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/guiders`. Frequency-Decomposed Temporal Guidance with lower defaults for H3, which is more sensitive to high-frequency boosts. It also handles odd latent sizes. <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

<img src="../diagrams/h3-freq-decomp-temporal-guidance.svg" alt="H3 Freq-Decomp Temporal Guidance wiring diagram" width="100%">

**Example workflow:** [h3-freq-decomp-temporal-guidance.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/h3-freq-decomp-temporal-guidance.json)

| Parameter | Range (default) | What it controls | Raising / lowering |
|---|---|---|---|
| hf_guidance_scale | 0–5 (1.3) | High-frequency boost at the start of the window. | As for FDTG. Go up in small steps on H3, because ringing appears sooner. |
| temporal_consistency_strength | 0–1 (0.2) | Blend with the previous step's detail. | H3 is already temporally stable. Keep this low; higher values hold on to coarse early detail. |
| start_sigma, end_sigma | 0–1 (0.9, 0.1) | Window over which the boost fades from full to none. | As for FDTG. |

---------------------

#### H3 Scheduled Enhance-A-Video

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/guiders`. The same scheduled Enhance-A-Video for MiniMax H3. H3 runs one joint attention over packed text, audio and video rows, so this node reads the model's packed layout and works on the target video rows only. It measures the cross-frame factor on those rows and scales only their attention output. Text, audio, reference-image and keyframe rows are not touched, and the token refiner is skipped. <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

<img src="../diagrams/h3-scheduled-eav.svg" alt="H3 Scheduled Enhance-A-Video wiring diagram" width="100%">

**Example workflow:** [h3-scheduled-eav.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/h3-scheduled-eav.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| schedule | comma list (`3.0, 2.5, 2.0, 1.5, 1.0, 0.8, 0.6, 0.5`) | τ for each sampling step, stretched over the real step count if it differs. | As for the LTX-2 node. H3 is already temporally steady, so start lower (for example `2.0, 1.5, 1.0, 0.5`) and raise it if you still see flicker. |
| expected_steps | 1–1000 (8) | How many values `schedule` must contain. | A mismatch stops the run with an error. |
| mode | enhance / temperature (enhance) | enhance: the Enhance-A-Video cross-frame factor. temperature: experimental, multiplies the video query logits by τ. | Keep enhance. In temperature mode use values between about 0.8 and 1.2. |
| print_schedule | on/off (on) | Prints τ and the factor for each step. | Logging only. |

It applies to all 50 blocks. Put it after `ModelSamplingMiniMaxH3`, and before the EMAG guiders if you use them. Any attention override already on the model, such as one from another node pack, is kept and called inside this one. While the node is active, H3's attention runs on ComfyUI's default attention function, because ComfyUI does not pass a per-model attention preference through to overrides.

---------------------

#### H3 Architecture Info

<!--zld-tags--><img alt="ZLD original" src="https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/utils`. A diagnostic pass-through. It reports whether the model is H3, its block count, and which blocks EMAG would hook. Wire it inline before a guider. <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

<img src="../diagrams/h3-architecture-info.svg" alt="H3 Architecture Info wiring diagram" width="100%">

**Example workflow:** [h3-architecture-info.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/h3-architecture-info.json)

| Parameter | Range (default) | What it controls | Notes |
|---|---|---|---|
| model | input | The model to inspect. It is passed through unchanged on the `model` output. | `arch_info` is a text report; it is also printed to the console. |

---------------------

#### H3 Split Detail Sampler (SAM3 Face)

<!--zld-tags--><img alt="ZLD original" src="https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/samplers`. A shared-trajectory face detailer that replaces SamplerCustomAdvanced. Stage 1 samples the full frame down to `split_sigma`. SAM3 then finds the face in the predicted image, and a smoothed, fixed-size crop follows it. The crop is zoomed to full canvas and re-noised. The face branch and the full frame then finish in lockstep, and the face is pushed back into the full frame every `sync_every` steps. Finally both are decoded, colour-matched and composited. <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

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

<img src="../diagrams/h3-split-detail-sampler.svg" alt="H3 Split Detail Sampler wiring diagram" width="100%">

**Example workflow:** [h3-split-detail-sampler.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/h3-split-detail-sampler.json)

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
| crop_noise | fresh / splat (fresh) | Noise the face branch starts from. | fresh: new random noise, as before. splat: the full frame's own noise inside the crop, upsampled with integral noise ([Splat Resample](model-patches-and-diagnostics.md#splat-resample-latent)) so it stays white at the right strength, and the two branches share the same noise structure. May reduce texture and grain mismatch at the seam; not yet compared on real renders. |
| noise_share | 0–1 (1.0) | With splat: the fraction of the noise variance taken from the full frame. The rest is fresh. | 1 = fully shared. 0 = same as fresh. Values in between keep the variance correct. |
| crop_source | vae / latent_ewa (vae) | How the face branch's clean starting image is made. | vae: decode, crop, bicubic zoom, re-encode (as before). latent_ewa: crops and zooms the latent directly with an EWA Gaussian filter. It skips the VAE round trip, but the start is softer. |

Outputs: `latent` (full branch, with audio; decode the soundtrack from this), `face_latent`, `images` (stitched), `face_images` (the zoomed refined crop), `composite_mask`, `crop_info` (JSON boxes). H3 runs batch size 1, so the two branches run one after the other. Expect roughly stage 1 plus twice stage 2 in time.

---------------------

#### H3 Encode To Template (V2V Init)

<!--zld-tags--><img alt="ZLD original" src="https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/latent`. Encodes a video into an H3 AV latent for video-to-video. It snaps the clip to H3's 17k+5 frame grid, resizes it to the template latent's resolution, and returns a proper video+audio latent, optionally with the real soundtrack in the audio slot. Feed it to a sampler with the lower part of the schedule (SplitSigmas) to control how much is changed. <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

<img src="../diagrams/h3-encode-to-template.svg" alt="H3 Encode To Template wiring diagram" width="100%">

**Example workflow:** [h3-encode-to-template.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/h3-encode-to-template.json)

| Parameter | Range (default) | What it controls | Raising / lowering, options |
|---|---|---|---|
| pixels | input | Source frames. Longer clips are trimmed to the template's length (a warning is printed). | — |
| vae | input | H3 video VAE. | — |
| template_latent | input | An Empty MiniMax H3 AV Latent (or H3 Image to Video output) that sets resolution and length. | — |
| audio, audio_vae | optional inputs | Real soundtrack plus the H3 audio VAE, encoded into the audio slot. | Without them the template's audio slot is kept. |
| pad_mode | reflect / repeat (reflect) | How short clips are padded to the template's length. | `reflect` plays the clip backwards to fill, so motion continues smoothly. `repeat` freezes on the last frame, which gives a static tail. |

The second output, `source_frames`, is the original frame count, so you can trim the decoded result back to the source length. The SplitSigmas step sets edit strength: a later split keeps more of the source, and an earlier one changes more.

---------------------

### Syncphony Sync Guider

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/guiders`. [Syncphony](https://arxiv.org/abs/2509.21893)-style sync guidance. Besides the usual cond and uncond, it runs one extra pass with the cross-attention between audio and video switched off, and pushes the result away from it. That amplifies whatever the two streams take from each other: lip movement following speech, hits landing on beats. On LTX-2 it turns off the audio-to-video and video-to-audio cross-attention. On H3, which mixes audio and video inside joint self-attention, it masks the audio↔video blocks. <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

<img src="../diagrams/syncphony-guider.svg" alt="Syncphony Sync Guider wiring diagram" width="100%">

**Example workflow:** [syncphony-guider.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/syncphony-guider.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| cfg | 0–100 (5.0) | Text guidance, as CFGGuider. | — |
| sync_scale | −5–20 (2.0) | Strength of the push away from the off-sync prediction. | Higher gives tighter sync and more motion driven by the audio; the paper found 4 exaggerates motion. 0 is plain CFG. |
| direction | both / audio->video only / video->audio only (both) | Which cross-modal link the off-sync pass drops. | audio->video only sharpens how the picture follows the sound. video->audio only sharpens how the sound follows the picture. |
| start_percent, end_percent | 0–1 (0.0, 1.0) | Window, as fractions of the steps, with sync guidance. | — |

Costs 3 model calls per step. Other models fall back to plain CFG with a console note.

---------------------

### CounterFlow Guider

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/guiders`. Edits one modality while keeping the other: for example, change a cat's meow into a dog's bark while keeping its timing to the video. [CounterFlow](https://arxiv.org/abs/2605.18916) runs two phases. Phase 1 (early steps) is guided by the other modality, for timing, plus the difference between the target and source prompts. Phase 2 (late steps) uses only target-versus-source guidance, for timbre and identity. <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

<img src="../diagrams/counterflow-guider.svg" alt="CounterFlow Guider wiring diagram" width="100%">

**Example workflow:** [counterflow-guider.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/counterflow-guider.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| target_positive | input | What it should become ("a dog barking"). | — |
| source_positive | input | What it is now, the thing to steer away from ("a cat meowing"). | — |
| negative | input | Null / empty prompt. | — |
| modality | optional input | For models without separate audio and video streams (ACE-Step XL, YuE 2): a conditioning that carries "the other modality", for example a lyrics or style prompt. | Replaces the cross-attention switch used on LTX-2 and H3. |
| w_mod | −5–20 (3.0) | Phase 1 weight of the other modality's pull. | Higher locks timing to the other stream more tightly. |
| w_txt | −5–20 (5.0) | Phase 1 weight of target − source. | Higher starts the edit earlier and more strongly. |
| w_cfg | −5–20 (4.5) | Phase 2 weight of target − source. | Higher gives a more complete change of timbre or identity. |
| switch_percent | 0–1 (0.68) | Phase 1 → phase 2 at this fraction of the steps. | Later keeps more timing structure; earlier gives more room to change. The paper used 17 of 25 steps. |
| direction | both / audio->video only / video->audio only (video->audio only) | Which cross-modal link counts as "the modality" on LTX-2 and H3. | video->audio only edits the audio while it watches the video (the paper's setting). |

For an edit, pair it with a latent that fixes the modality you want to keep (for example a noise mask on the video part).

---------------------

### AV Attention Triangle

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/model_patches`. Fixes "semantic leakage" in audio-video models, for example a barking sound coming out of the cat instead of the dog. Following [The Attention Triangle](https://arxiv.org/abs/2609.03586), it adds biases to the attention logits on three edges: text → video (boost the object's region for its words, penalise the competitor), text → audio, and audio ↔ video (penalise the sound attending to the wrong object's region and the other way round). For the first `record_steps` steps it watches the attention to find where the sound is in the audio and, without masks, where each object is in the video. After that the biases switch on. <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

<img src="../diagrams/av-attention-triangle.svg" alt="AV Attention Triangle wiring diagram" width="100%">

**Example workflow:** [av-attention-triangle.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/av-attention-triangle.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| clip, prompt | inputs | The text encoder and the positive prompt, exactly as encoded. Used to find the word positions. | — |
| source_object, sound | text | Words for the thing that should make the sound and the sound ("dog", "barking"). | — |
| competitor_object, competitor_sound | text (optional) | Words for the thing that should **not** make it ("cat"). | Leave empty for a single-subject fix. |
| source_mask, competitor_mask | optional MASK | Where each object is (frames × H × W), for example from SAM3 on a baseline render. | Without masks the regions come from attention, which is less precise. |
| lambda_av | 0–50 (10.0) | Audio ↔ video penalty for mismatched pairs. | Higher binds the sound to the right object harder; too high can mute or blur the sound. |
| beta | 0–10 (0.5) | Text → region boost for matching words. | — |
| gamma | 0–20 (2.0) | Text → region penalty for the competitor. | — |
| record_steps | 1–50 (2) | Steps used to locate the sound and objects before biases switch on. | More gives steadier locations, and leaves fewer steps biased. |
| audio_threshold, video_threshold | 0–1 (0.3, 0.5) | Normalised attention above which a token counts as part of the sound or object. | Lower takes in more tokens. |
| start_percent, end_percent | 0–1 (0.0, 1.0) | Window with biases. | — |
| h3_block_stride | 1–50 (1) | H3 only: bias every n-th block. | Higher is faster. Biased attention on H3 runs as masked attention in chunks, which is noticeably slower than normal. |

---------------------

### Interaction Sync Guider

<!--zld-tags--><img alt="ZLD original" src="https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/guiders`. A ZLD method that combines two papers. [Joint Residual Reweighting](https://arxiv.org/abs/2606.25672) splits CFG for an audio-video model into the audio prompt's effect T, the video prompt's effect S and an interaction residual I, the part that only appears when both are present. [The Attention Triangle](https://arxiv.org/abs/2609.03586) says where audio and video should bind: the sound source's region in the video and the sound's frames in the audio. This guider adds a fifth prediction, the full prompt with the audio ↔ video cross-attention cut, and its difference to the full prediction, X = v_full − v_cut, which is what the audio-video link contributes. Both interaction terms are weighted by a binding map W: <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

out = v_full + g_a T + g_b S + g_i (W · I) + g_x (W · X)

W comes from the AV Attention Triangle's source and sound masks when the model was patched by it, from a video mask, or from where X itself is strong.

<img src="../diagrams/interaction-sync-guider.svg" alt="Interaction Sync Guider wiring diagram" width="100%">

**Example workflow:** [interaction-sync-guider.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/interaction-sync-guider.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| model | input | LTX-2 / LTX-2.x or MiniMax H3. | Patch it with AV Attention Triangle first to use its masks. |
| positive, negative | inputs | Full prompt and null prompt. | — |
| audio_positive, video_positive | inputs | The audio part only and the video part only. | — |
| cfg | 0–100 (3.0) | CFG after steps_fraction. | — |
| g_audio, g_video | −10–20 (2.0, 2.0) | g_a and g_b. | — |
| g_interaction | −10–20 (3.0) | g_i on the interaction residual. | Higher strengthens what only the pair produces (the sound coming from the right thing). |
| g_crossmodal | −10–20 (1.0) | g_x on X. | 0 skips the fifth pass (JRR with a binding map). |
| steps_fraction | 0–1 (0.25) | First fraction of steps with the full scheme. | The JRR paper keeps most of the gain at 25%. |
| binding_map | auto (triangle masks, else interaction energy) / interaction energy / video mask input / none | Where W comes from. | none makes W = 1 everywhere. |
| map_power | 0.1–4 (1.0) | Sharpens the energy map. | Higher is more local. |
| map_floor | 0–1 (0.25) | W outside the bound region. | 0 limits the interaction terms to the region. |
| video_mask | optional MASK | Region of the sound source, for binding_map = video mask input. | — |

With g_a = g_b = g_i = cfg − 1, g_x = 0 and no map it equals CFG exactly. 5 model calls per step in the window (4 with g_x = 0). On models without separate audio and video attention the X term is switched off with a console note.

---------------------

### SurfShot Video Reshooting

`ZLD/latent`. Re-film a clip from a new camera path (orbit, dolly, truck, pedestal, zoom) at the same moment in time, after [SurfShot](https://arxiv.org/abs/2612.18434). The scene geometry comes from ComfyUI's **Depth Anything 3** node or from [GenMap Geometry](#genmap-geometry-surfshot), and the camera path from SurfShot Camera Path or the [Box World Planner](#box-world-planner). The source frames are splatted into the new cameras, nearest surface first, and static points from neighbouring frames fill what the move reveals. The start noise is **surface-anchored**: noise is drawn on a fine grid, pinned to the 3D surface it lands on, and carried into the new view. A wall or a face then keeps the same noise in every frame and every camera, which holds textures in place, while moving things and empty areas get fresh noise. The render and the anchored noise together form the sampler's starting state, so the model only has to fill the holes and clean up.

The paper also trains a camera-geometry adapter for Wan2.1. That adapter is not public and is not part of these nodes: they build the training-free start state, which works with any video model (Wan, MiniMax H3, LTX-2.x). Without the adapter, start below sigma 1 (the default 0.85) so the model keeps the borrowed content. `start_sigma` = 1 gives the paper's exact state, meant for an adapter-trained model.

<img src="../diagrams/surfshot.svg" alt="SurfShot wiring diagram" width="100%">

**Example workflow:** [surfshot.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/surfshot.json)

Run Depth Anything 3 in **multiview** mode for moving shots (it estimates a camera per frame); mono mode treats the camera as locked off. Sample with SamplerCustomAdvanced: pass the Init Noise output as the noise, the same empty latent, and sigmas cut to start at `start_sigma` (for example SplitSigmasDenoise with denoise = start_sigma). The paper leaves a few details open; here the source noise for each frame is the previous frame's noise carried along the static reprojection, a latent frame stands for every 4th (Wan, H3) or 8th (LTX) pixel frame, and magnified surfaces are splatted with a footprint so the surface behind cannot leak through. Moving objects are not flow-warped: mark them with a dynamic mask (any segmentation node) so they get fresh noise each frame.

---------------------

#### SurfShot Camera Path

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

**Example workflow:** [surfshot.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/surfshot.json)

<!--zld-tags-->Added in pack 1.0.0.<!--/zld-tags-->

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| yaw, pitch, roll | −180–180° (15, 0, 0) | Orbit around the pivot (yaw, pitch) and roll, reached at the last frame. Positive yaw turns the camera to its right. | Larger moves reveal more unseen area for the model to invent. |
| dolly, truck, pedestal | −4–4 (0) | Forward, sideways and vertical moves, in median scene depths. | Positive dolly moves in. Positive pedestal moves down (camera y points down). |
| zoom | 0.25–4 (1.0) | Focal length factor at the last frame. | Above 1 zooms in, below 1 widens and leaves the border to invent. |
| pivot | 0–10 (1.0) | Orbit pivot distance in front of the camera, in median depths. | 0 pans and tilts in place; 1 circles the middle of the scene. |
| ramp | ease / linear / constant (ease) | How the move builds over the clip. | constant applies the full offset from the first frame: a second camera beside the original. |
| anchor | follow source / first frame (follow source) | Whether the new camera rides on the source camera's motion. | first frame locks off a handheld shot from its first camera. |

---------------------

#### SurfShot Reproject

<!--zld-tags--><img alt="node v1.2.0" src="https://img.shields.io/badge/node%20version-1.2.0-57606a?style=flat-square"><details><summary>Update history</summary><ul><li><b>1.2.0</b> (2026-12-16): Multi-source: optional <code>shot_frames</code>, <code>reference_photos</code>, <code>match_colors</code> fill holes from extra photos in the order shot, reference, support (after WorldTour). New fourth output <code>source_map</code>.</li><li><b>1.1.0</b> (2026-12-15): Optional <code>lifted</code> input: renders the unseen sides that SurfShot Lift adds.</li></ul></details><!--/zld-tags-->

**Example workflow:** [surfshot.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/surfshot.json)

<!--zld-tags-->Added in pack 1.0.0.<!--/zld-tags-->

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| images, da3_geometry, path | IMAGE, DA3_GEOMETRY, SURFSHOT_PATH | The source frames, Depth Anything 3 on the same frames, and the camera move. | — |
| depth_tolerance | 0–0.5 (0.02) | Relative depth window that counts as the nearest visible surface (paper: 2%). | Larger merges close surfaces; smaller is stricter about occlusion. |
| accumulate | 0–64 (8) | Static points from up to this many frames either side fill holes the time-aligned frame leaves. | 0 uses only the time-aligned frame. More fills more disocclusions and costs time. |
| sky_fill | on / off (on) | Reprojects sky by direction only (as if infinitely far) where no surface lands. | Needs the sky mask from the DA3 Mono or Metric model. |
| mono_fov | 10–150° (60) | Horizontal field of view when the geometry has no intrinsics. | — |
| dynamic_mask | optional MASK | Moving things (white). They come only from their own frame and get fresh noise per frame. | — |
| lifted | optional SURFSHOT_LIFT | Surfaces a previous reshoot invented (SurfShot Lift). They fill cells the source frames leave empty. | — |
| shot_frames | 0–100000 (0) | Multi-source: how many of `images` are the shot. The rest are extra photos of the same place, posed in the same Depth Anything 3 run. | 0 treats every image as the shot. |
| reference_photos | 0–64 (1) | Multi-source: the first this-many extra photos are references, the rest supporting photos. | — |
| match_colors | on / off (on) | Multi-source: colour-matches the supporting photos to the references (or to the shot) before splatting. | Off keeps each photo's own colours. |
| **outputs** | rendered, coverage, reshoot, source_map | The splatted frames, where the new view could borrow content (white) or must invent it (black), the data for Init Noise, and a colour-coded map of where each pixel came from. | — |

**Several photos of the same place** (after [WorldTour](https://arxiv.org/abs/2612.25140)). Batch the shot frames and the extra photos into one Depth Anything 3 multi-view run, so they share one set of cameras. Set `shot_frames` to the shot's length. Holes are then filled in WorldTour's priority order:
1. the shot (its own frame, then its neighbours);
2. the reference photos;
3. the supporting photos, each only where the earlier sources left nothing.

The source map colours:
- blue: the shot;
- yellow: a reference;
- green: a support;
- violet: lifted surfaces;
- light blue: sky;
- black: holes;
- red tint: sources disagree in depth.

WorldTour feeds these to a trained model that sorts out mismatched lighting. Here, the colour match is a simple per-channel stand-in.

---------------------

#### SurfShot Init Noise

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

**Example workflow:** [surfshot.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/surfshot.json)

<!--zld-tags-->Added in pack 1.0.0.<!--/zld-tags-->

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| model, vae | MODEL, VAE | The video model that will sample, and its VAE (encodes the render). | — |
| reshoot, rendered | SURFSHOT_RESHOOT, IMAGE | From SurfShot Reproject. The rendered frames can be edited first. | — |
| latent | LATENT | The empty latent you will sample, same size and length as the rendered frames. | — |
| seed | int | Seed for all noise. | — |
| gamma | 0–1 (0.75) | Fresh-noise mix into the anchored noise, renormalised to unit variance (paper: 0.75 at inference). | Lower locks texture harder and can show warp artefacts; 1 is plain random noise. |
| beta | 0–1 (0.9) | Paper mode only: how much rendered appearance goes into the sigma-1 state, times coverage. | — |
| start_sigma | 0.05–1 (0.85) | Where sampling starts. 1 = the paper's state; below 1 = covered areas start from the render at this noise level, holes as pure noise. | Lower keeps more of the render and invents less; higher gives the model more freedom and drifts from the source. |
| cell_factor | 1–8 (4) | Noise grid per latent cell, per axis (paper: 4). Source samples use twice that. | Higher is finer and slower. |
| latent_frame_stride | 0–16 (0) | Pixel frames per latent frame. | 0 works it out from the frame counts. |
| **outputs** | noise, latent_coverage, info | NOISE for SamplerCustomAdvanced, the per-latent coverage, and a summary. | — |

---------------------

### Box worlds (JiT-World)

`ZLD/conditioning`, `ZLD/sampling/samplers`. Direct a video by laying out labelled 3D boxes, after [JiT-World](https://arxiv.org/abs/2612.22951) (TencentARC). You place boxes in a 3D planner ("white stone bench", "a man holding a ring of keys"), keyframe them and the camera, and a MiniMax H3 Ref2VA model with the JiT-World LoRA renders the scene, 17 frames at a time. Each box's label is tied to its own screen region, so the right thing appears in the right place and stays there as the camera moves.

These nodes are a native port of the official renderer: block packing, the box-outline video, the regional label mask, the 4-step DMD rollout, and camera-pose retrieval of older blocks. On a tiny random H3 the port matches the official code to 1e-5. The official pipeline needs its own loader stack; here it runs on ComfyUI's loaded H3, so offloading and quantised weights work. Differences from the release: label padding tokens are dropped (they do not change the output), attention is chunked dense instead of FlexAttention, and any size that is a multiple of 32 is accepted (the LoRA was trained at 832×480).

**Continuous worlds.** The sampler returns a `world_state`. Feed it into the next sampler with a plan that carries on, and the world continues: older blocks stay available as history, and camera retrieval brings back the blocks that saw the same place, so a returning camera finds the same pavilion.

**Weights.** The LoRA is on Hugging Face as a PyTorch `.pt`. The loader reads it safely (`weights_only`, never unpickled). `tools/jitworld_convert.py` turns it into `.safetensors` (split q/k/v for this loader, or `--format fused` for ComfyUI's stock LoRA loader). The released weights carry no licence on their model card, so ask TencentARC before redistributing them.

<img src="../diagrams/box-worlds.svg" alt="Box worlds wiring diagram" width="100%">

**Example workflow:** [box-worlds.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/box-worlds.json)

---------------------

#### Box World Planner

<!--zld-tags--><img alt="ZLD original" src="https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square"> <img alt="node v1.3.0" src="https://img.shields.io/badge/node%20version-1.3.0-57606a?style=flat-square"><details><summary>Update history</summary><ul><li><b>1.3.0</b> (2026-12-30): A keyframed sun with live shadows (L), a <code>Casts a shadow</code> switch per box, and + Room. Ctrl+Z in the editor no longer also undoes the ComfyUI graph behind it, which could lose the edits. The editor's 3D library was missing from the GitHub download, so the editor didn't open there; fixed.</li><li><b>1.2.0</b> (2026-12-20): Unreal-style Move / Turn / Scale gizmo, a 2D mode that draws camera-facing cards on the shot, image backdrop cards placed in front of the camera, and per-box Kind and LoRAs (read by Box World Regions). Rectangle is now B and Eraser X. Saved scenes load unchanged.</li><li><b>1.1.0</b> (2026-12-17): Boxes may carry optional <code>pitch</code> and <code>roll</code> besides <code>yaw</code> (used by Box Actor Program's limbs). Plans without them draw exactly as before.</li></ul></details><!--/zld-tags-->

**Example workflow:** [box-worlds.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/box-worlds.json)

`ZLD/conditioning`. **Open planner** shows a full-window 3D editor (three.js) modelled on SketchUp: <!--zld-tags-->Added in pack 1.1.0.<!--/zld-tags-->

* **Tools:** Select (Space), Rectangle (B) then pull up, Push/Pull (P), Move (M; arrow keys lock an axis, Ctrl copies), Rotate (Q; 15° snaps), Eraser (X), Orbit (O), Pan (H). Type a number while a tool is active to set the exact distance or angle (the Measurements box, bottom right). Snaps to corners, edges and a 0.1 m grid.
* **Gizmo** (Unreal-style, on the selected box): **Move** (W) with axis arrows, plane squares and a free centre ball; **Turn** (E) with yaw, pitch and roll rings, 15° snaps; **Scale** (R) per axis or uniform from the centre cube. Space cycles the three, the World/Local button switches the axes, Alt-drag copies, End drops the box to the floor.
* **2D mode** (V): looks through the shot camera and draws rectangles on the frame. Each becomes a flat card `Draw m` metres in front of the camera, facing it. Back in 3D it is an ordinary box: drag it into depth, turn it, push it into a block.
* **Backdrop image:** pick an image and it becomes a textured card `at m` metres (10 by default) in front of the shot camera, filling the frame at the image's aspect. It stays where it was placed when the camera moves, so it is part of the set, not a fixed background. Box World Guide Render paints it in the shaded coarse RGB style; give it a label to also use it as a region. "Replace image" in the properties panel swaps the picture and keeps the card.
* **Outliner** (left): the shot camera and every box, with show/hide. Right-click a box for Center view on box, Aim shot camera at box, Rename, Edit description, Duplicate, Keyframe, Clear animation and Delete. Double-click a box in the viewport to centre on it.
* **Viewport:** middle mouse orbits, Shift+middle pans, the wheel zooms to the cursor. Buttons for Zoom extents, Top, Front, Right, Iso, Undo/Redo, and **Shot camera** (look through the camera; the wheel sets its field of view).
* **Timeline** (bottom): play, scrub, 17-frame block ticks, camera and box keys, Key box (K), Key camera (Shift+K), auto-key.
* **Point cloud:** wire in depth (Depth Anything 3 or GenMap Geometry) and its images to see the real scene in the planner, placed at its first camera, to line boxes up with a shot or to frame a SurfShot move.

<img src="../diagrams/box-world-planner-editor.svg" alt="Box World Planner editor: toolbar, outliner, 3D viewport with the shot camera and the Move gizmo, box properties and timeline" width="100%">

**Sun:** click **+ Sun** in the outliner, or press L to keyframe it at the current frame. The view then shows its light, its shadows and its path. *Sun crosses the sky* makes a full day in one click. See [CSVR guide videos](#csvr-guide-videos-box-world) for what to do with it.

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| scene | planner (3 boxes, 85 frames) | The box world as JSON: boxes with labels and keyframes, the camera keys, the frame count. | Edit it in the planner. |
| width, height | 64–4096, step 32 (832 × 480) | Output size of the box video and the plan. | JiT-World was trained at 832×480. |
| occlusion | on / off (on) | Each box's 2D region covers only its visible part, nearest face first, as the official exporter does. | Off uses the whole projected box, even behind another one. |
| surfshot_units | metres / median depths (metres) | How SurfShot reads the camera moves. | metres matches metric depth (GenMap, DA3 Metric). |
| da3_geometry, images | optional | Depth and frames for the planner's point cloud. | — |
| **outputs** | plan, box_video, surfshot_path, annotation | The plan for JiT-World, a preview of the box outlines, the camera path for SurfShot Reproject, and the per-frame boxes as JSON. | — |

---------------------

#### JiT-World LoRA Loader

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

**Example workflow:** [box-worlds.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/box-worlds.json)

<!--zld-tags-->Added in pack 1.1.0.<!--/zld-tags-->

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| model | MODEL | MiniMax H3 (Ref2VA). | — |
| lora_name | file in models/loras | The released `lora.pt` or the converted `.safetensors`. | — |
| strength | −2–2 (1.0) | LoRA strength. | The 4-step DMD student only works near 1. |

---------------------

#### JiT-World Conditioning (H3)

<!--zld-tags--><img alt="node v1.1.1" src="https://img.shields.io/badge/node%20version-1.1.1-57606a?style=flat-square"><details><summary>Update history</summary><ul><li><b>1.1.1</b> (2026-12-20): Backdrop image cards without a label are left out of the label regions.</li><li><b>1.1.0</b> (2026-12-17): Boxes may carry optional <code>pitch</code> and <code>roll</code> besides <code>yaw</code> (used by Box Actor Program's limbs). Plans without them draw exactly as before.</li></ul></details><!--/zld-tags-->

**Example workflow:** [box-worlds.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/box-worlds.json)

<!--zld-tags-->Added in pack 1.1.0.<!--/zld-tags-->

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| clip, vae | CLIP, VAE | MiniMax H3 text encoder and video VAE. | — |
| plan | BOX_PLAN | From Box World Planner. | — |
| prompt | text | The scene prompt. Each box's own description comes from its planner label. | — |
| label_tokens | 16–4096 (512) | Cap on box-description tokens per block (official 512). | Labels past the cap are cut. |
| first_frame | optional IMAGE | The opening frame. The release makes it with an image model from the frame-0 boxes. | Strongly recommended; without it the first block starts from nothing. |
| audio_vae | optional VAE | H3 audio VAE, for the silent audio track the model expects. | Without it a zero latent is used. |
| **outputs** | jit_cond, box_video | Everything the sampler needs per block, and the box-outline video. | — |

---------------------

#### JiT-World Block Sampler (H3)

<!--zld-tags--><img alt="node v1.0.1" src="https://img.shields.io/badge/node%20version-1.0.1-57606a?style=flat-square"><details><summary>Update history</summary><ul><li><b>1.0.1</b> (2026-12-30): Fixed a CPU/CUDA device mix that stopped the sampler on GPUs (contributed by mr7thing).</li></ul></details><!--/zld-tags-->

**Example workflow:** [box-worlds.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/box-worlds.json)

<!--zld-tags-->Added in pack 1.1.0.<!--/zld-tags-->

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| model | MODEL | H3 with the JiT-World LoRA. | — |
| jit_cond | JITWORLD_COND | From JiT-World Conditioning. | — |
| seed | int (42) | Noise seed. The release always uses 42. | — |
| steps | 1–16 (4) | DMD steps per block. | The student is distilled for 4. |
| shift | 0.5–20 (3.0) | Schedule shift (release: 3). | — |
| history | camera retrieval / previous block / none (camera retrieval) | What each block sees of the past: the previous block plus the two older blocks closest in camera pose (release), only the previous block, or nothing. | none is fastest and drifts. |
| blocks | 0–1000 (0) | Render only the first N blocks of 17 frames. | 0 = all. |
| delta_mix | 0–1 (0.25, advanced) | Weight of the second time embedding (official 0.25). | Leave it. |
| attention_chunk | 64–16384 (1024, advanced) | Query rows per masked attention call. | Lower uses less memory, runs slower. |
| world_state | optional JITWORLD_STATE | Continue an earlier world. | — |
| **outputs** | latent, world_state | The H3 video latent (decode with the H3 VAE), and the state for the next sampler. | — |

---------------------

#### JiT-World Export Recording

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

**Example workflow:** [box-worlds.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/box-worlds.json)

Writes the plan as a folder the official JiT-World renderer accepts (`request.json`, `annotation.json`, `reference.png`) under `output/jit_world_recordings/<name>`. Inputs: plan, prompt, name, optional first_frame. The official renderer only takes 832×480. <!--zld-tags-->Added in pack 1.1.0.<!--/zld-tags-->

---------------------

### GenMap Geometry (SurfShot)

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/latent`. Depth, cameras and metric scale for SurfShot from Wan 2.1, after [GenMap](https://arxiv.org/abs/2612.22925). GenMap turns the Wan 2.1 T2V 14B video model into a feed-forward 3D reconstructor: every view becomes one latent frame, the DiT (with GenMap's LoRA) runs once at timestep 0 with learned camera and scale tokens, and small heads read out per-view cameras, intrinsics, a metric scale and dense depth. The output is the same `DA3_GEOMETRY` that Depth Anything 3 gives, so it plugs straight into SurfShot Reproject and the Box World Planner. GenMap's poses and metric scale are strongest with 2 to 4 photos of one scene. <!--zld-tags-->Added in pack 1.1.0.<!--/zld-tags-->

The node runs the DiT through the Wan model ComfyUI already loaded, with the LoRA applied as ordinary weight patches. On a tiny random Wan it matches the official GenMap to 1e-7. **GenMap's dense head is adapted from VGGT-Omega and is under the FAIR Noncommercial Research License**, so it is not bundled here: install the official package yourself (`git clone https://github.com/szqwu/GenMap` then `pip install --no-deps -e GenMap`). The rest of GenMap is Apache-2.0. Put `genmap_14b.safetensors` (huggingface.co/szqwu/GenMap) in `models/genmap`. It needs about 32 GB at bf16, or less with ComfyUI's offloading.

Left open by the paper and exposed here: the processing size (trained at 512×288; the aspect is kept and outputs are scaled back), and clips longer than 4 frames, which run in chunks that all include frame 0, so every camera lands in frame 0's frame; each chunk's scale is aligned on frame 0's depth. A single image runs as one view (outside the trained range, a monocular estimate).

<img src="../diagrams/genmap-geometry.svg" alt="GenMap Geometry wiring diagram" width="100%">

**Example workflow:** [genmap-geometry.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/genmap-geometry.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| model, vae | MODEL, VAE | Wan 2.1 T2V 14B and the Wan 2.1 VAE. | — |
| genmap_checkpoint | file in models/genmap | `genmap_14b.safetensors`. | — |
| images | IMAGE | 2–4 photos of one scene, or video frames. Frame 0 is the reference camera. | — |
| process_long_side | 128–1024 (512) | Long side of the size GenMap sees, rounded to 16. | Larger is slower; it was trained at 512. |
| views_per_chunk | 1–8 (4) | Views per DiT pass, frame 0 included (trained range 2–4). | More views share one pass; outside 2–4 is untested. |
| frame_stride | 1–64 (1) | Use every n-th frame. | Feed SurfShot the same frames (`images_used`). |
| **outputs** | geometry, depth_preview, images_used | Metric depth, cameras and a sky/invalid mask as DA3_GEOMETRY; a depth preview; the frames that were used. | — |

---------------------

### SurfShot Lift

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/latent`. Puts what the video model invented back into 3D, so a second, bigger camera move can reuse it. This is the "lift" step from [ArchaeoRestore](https://arxiv.org/abs/2612.18421)'s EA-Lift, applied to SurfShot (that paper has no code; this is our training-free version). After a reshoot, run Depth Anything 3 or GenMap on the generated frames. For each lifted frame, SurfShot Lift: <!--zld-tags-->Added in pack 1.1.0.<!--/zld-tags-->

1. renders the depth of the geometry it already has into that frame's camera (the SurfShot target camera, so the pose is known);
2. fits the generated depth to it where the reshoot borrowed pixels: a robust scale, or scale and shift for relative mono depth, smoothed over time;
3. spreads the leftover misfit into the holes (a smooth non-rigid correction), so new surfaces meet the old ones without a step;
4. keeps only the invented pixels (coverage black), and skips any that an earlier lift already explains.

The result goes into SurfShot Reproject's `lifted` input. Lifted surfaces only fill cells the source frames leave empty. That gives a **progressive orbit**: reshoot 20°, lift, reshoot 40° from the source plus the lift, lift again, and so on. Each pass invents less, and what it invented before stays consistent. It can also write a coloured PLY point cloud.

<img src="../diagrams/surfshot-lift.svg" alt="SurfShot Lift wiring diagram" width="100%">

**Example workflow:** [surfshot-lift.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/surfshot-lift.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| reshoot | SURFSHOT_RESHOOT | From SurfShot Reproject: the source geometry and target cameras. | — |
| generated | IMAGE | The decoded frames the video model made along the new path. | — |
| coverage | MASK | Reproject's coverage: white was borrowed, black was invented. | — |
| generated_geometry | DA3_GEOMETRY | Depth for the generated frames. Only depth is used. | — |
| fit | scale / scale and shift (scale) | How generated depth is anchored to the known surface. | scale suits metric depth (GenMap, DA3 Metric); scale and shift suits relative mono depth. |
| correction_blur | 0–0.5 (0.08) | Reach of the non-rigid correction, as a share of the frame. | 0 = rigid fit only. Larger bends new surfaces further to meet old ones. |
| edge_erode | 0–16 (2) | Pixels trimmed from the hole edges before lifting. | Seams are where generated depth is least reliable. |
| lift_every | 1–32 (4) | Lift every n-th frame. | Lower is denser and makes later reshoots slower. |
| depth_tolerance | 0–0.5 (0.03) | A new point within this relative depth of existing geometry counts as already there. | — |
| save_ply, filename_prefix | off, text | Also write source plus lifted points as a PLY in `output/zld_lift/`. | — |
| previous_lift | optional SURFSHOT_LIFT | An earlier lift to extend. | — |
| **outputs** | lifted, added_preview, report | The lifted surfaces for Reproject, the generated frames with the added parts highlighted, and per-frame fit numbers. | — |

---------------------

### RH-H3 Infinite (long MiniMax H3 video)

`ZLD/utils`, `ZLD/sampling`, `ZLD/latent`, `ZLD/conditioning`. Minutes-long MiniMax H3 audio+video, window by window, after [RH-H3 Infinite](https://arxiv.org/abs/2612.24571) (RunningHub, code Apache-2.0). Their release is a four-step "self-forcing" student of H3 that continues a video 4.25 s at a time, carrying the last frames forward as history. Their own engine needs RTX 5090 kernels; these nodes bring the parts that matter into ComfyUI's native H3, so offloading, LoRAs and the rest of the pack keep working:

1. **Convert Checkpoint** unpacks the released 4-bit file (NVFP4 with a 16-point Hadamard rotation) into a normal fp8 or bf16 H3 checkpoint. The rotation and block scales are undone exactly; the 4-bit rounding of the release stays.
2. **RH-H3 Sigmas** gives the student's step plans (4 steps, or the two-pass 2+2 / 3+3 / 4+4 tiers that render pass 1 at about two-thirds size). Sample with `lcm` and CFG 1, as the student was trained.
3. **H3 Window Anchor** is the release's drift correction: it pulls each new window's latent statistics (channel means, low-energy components, frequency power, channel spread) back toward an anchor window, so colour and texture don't creep over minutes.
4. **H3 Reference to Video (Budget)** is the stock H3 Ref2VA conditioning with the release's reference budget: as more references are added (up to 9 images + 3 videos), each is shrunk, which roughly halves DiT time at the full set. One "hero" image keeps the larger size.

The weights carry the MiniMax H3 Community Licence plus the release's own terms; check them before sharing converted files.

<img src="../diagrams/rh-h3-infinite.svg" alt="RH-H3 Infinite wiring diagram" width="100%">

**Example workflow:** [rh-h3-infinite.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/rh-h3-infinite.json)

---------------------

#### RH-H3 Infinite Convert Checkpoint

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

**Example workflow:** [rh-h3-infinite.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/rh-h3-infinite.json)

Run it once; it writes `<output_name>_<weights>.safetensors` into `models/diffusion_models` and skips the work if that file exists. Load the result with **Load Diffusion Model**. Also available offline as `python tools/rh_h3_convert.py <in> <out> --weights fp8`. <!--zld-tags-->Added in pack 1.1.0.<!--/zld-tags-->

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| source | file in models/diffusion_models | The release file `rh_h3_infinite_exp4c_g080_nvfp4.safetensors`. | — |
| weights | fp8 / bf16 (fp8) | Output precision. | fp8 is about 33 GB and loads like any ComfyUI fp8 model; bf16 is about 66 GB with no extra rounding. |
| output_name | text (rh_h3_infinite_student) | Output file name without extension. | — |
| overwrite | on / off (off) | Replace an existing file of the same name. | — |
| **outputs** | report | What was written, tensor counts and size. | — |

---------------------

#### RH-H3 Sigmas

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

**Example workflow:** [rh-h3-infinite.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/rh-h3-infinite.json)

<!--zld-tags-->Added in pack 1.1.0.<!--/zld-tags-->

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| tier | 4 steps (one pass) / 2+2 / 3+3 / 4+4 (4 steps) | The release's step plans. Two-pass tiers render pass 1 small, upscale the latent, then finish. | More steps are slower and cleaner; 4 steps is the real-time setting. |
| shift | 1–30 (12) | Video flow shift. ComfyUI's H3 maps the audio stream's shift itself. | Leave it at the student's 12. |
| width, height | 64–8192, step 32 (1344 × 768) | Final size, used to compute the pass-1 size. | — |
| **outputs** | sigmas, pass1_sigmas, pass2_sigmas, pass1_width, pass1_height | The whole schedule, its two halves for two-pass tiers, and the pass-1 size. For the one-pass tier, pass 1 is the whole schedule and the size is unchanged. | — |

---------------------

#### H3 Window Anchor

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

**Example workflow:** [rh-h3-infinite.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/rh-h3-infinite.json)

Put it after each window's sampler (mode G), and/or on the frames you hand to the next window as history (mode C). Audio in an audio+video latent is passed through untouched. <!--zld-tags-->Added in pack 1.1.0.<!--/zld-tags-->

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| samples | LATENT | The window to correct. | — |
| reference | LATENT | The anchor, usually the first window. | — |
| mode | new window (G) / history ramp (C) / full (G) | G corrects a new window (release strength 0.6). C corrects the history frames, strongest on the oldest (release strength 1.0). full applies one strength to every frame. | — |
| strength | 0–1 (0.6) | How far each statistic is pulled toward the anchor. | Higher holds the look more firmly and can flatten deliberate changes (a lighting cue). 0 = off. |
| reference_frames | all / first 7 / last 7 (all) | Which anchor frames give the target statistics. | The release found the last seven a steadier anchor for long tails. |
| **outputs** | samples, report | The corrected latent and the per-statistic change. | — |

---------------------

#### H3 Reference to Video (Budget)

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

**Example workflow:** [rh-h3-infinite.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/rh-h3-infinite.json)

The same inputs and outputs as ComfyUI's MiniMax H3 Reference to Video, plus the budget switch. With `budget` off it behaves exactly like the stock node. <!--zld-tags-->Added in pack 1.1.0.<!--/zld-tags-->

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| clip, prompt | CLIP, text | H3 text encoder and prompt. Refer to references as `<Image 1>`, `<Video 1>` and so on. | — |
| width, height, length | 32–8192 (1344 × 768), 5–3600 step 17 (124) | Output size and frame count at 24 fps. | — |
| budget | on / off (on) | Shrink references as their number grows (the release's 9+3 plan). | Off keeps every reference at full size: slower, sometimes sharper identity. |
| hero_image | 1–9 (1) | Which image keeps the larger size. | Point it at the main character. |
| ref_image_1…9, ref_video_1…3 (+ ref_video_audio), ref_audio_1…3 | optional | Reference images, videos (24 fps) and audio. | — |
| vae, audio_vae | optional VAE | H3 video and audio VAEs, needed when references are given. | — |
| **outputs** | positive, latent, report | Conditioning, the empty latent with references in place, and the sizes chosen. | — |

---------------------

### CSVR guide videos (Box World)

`ZLD/conditioning`, `ZLD/model_patches`. Turn a Box World plan into a guide video that a video model "renders" into a real-looking scene, after [CSVR](https://arxiv.org/abs/2612.25010) ("Code as a World Simulator, Video Models as Real-Time Renderers"). The same plan from the Box World Planner can now drive JiT-World, an LTX-2.x guide workflow (IC-LoRA or LTXV Add Guide), a Design2Real proxy, or a SurfShot camera move.

* **Box World Guide Render** draws the plan from its camera. CSVR's tests rank guide styles: shaded coloured boxes follow motion best, then a white mesh, then an outline-only proxy. It also draws depth, the JiT-World outline video, and **DUVF**, the proxy format of [Design2Real](https://arxiv.org/abs/2612.24569)'s H3 Ref2VA adapter (log depth in red, a per-class colour code in green/blue, front faces marked; set a box's `"front"` field in the scene JSON).
* **CSVR Guide Priority** is CSVR's "state-prioritised" rendering: in early steps the model gives the guide extra attention weight, then hands control back so detail can settle. It multiplies each LTX guide's own strength per step.

What differs from the paper: CSVR encodes the guide in a separate pass, so guide tokens never look at the video being made; ComfyUI's LTX guides sit in the same sequence, and the weight applies both ways. The paper does not give its light direction, ambient level or ground colour, so they are inputs. The live streaming renderer is not ported. CSVR's code is under a non-commercial licence and none of it is copied here.

**Moving sunlight.** Boxes can also direct the light. Add a **Sun** in the planner's outliner, keyframe its direction and height, and Box World Guide Render draws the sunlight and the shadows it throws, through every gap between the boxes. Give the render to MiniMax H3 reference-to-video as a reference video and add `light_prompt` to your prompt; it asks the model to put every bright patch and shadow where the guide has it. The idea comes from a [community post](https://www.reddit.com/r/StableDiffusion/comments/1ys6h4a/blocking_can_also_control_lighting/).

* Use plain grey boxes and the white mesh style. Box colours leak into the result.
* Rough boxes are enough, because the model draws its own furniture into the shadows.
* **+ Room** adds a grey room with a window opening to start from. Switch off *Casts a shadow* for window glass.
* Light doesn't bounce; the sun's *Light in the shade* sets how dark the shadows are.

<img src="../images/box-world-sun.png" alt="Three frames of a white mesh guide: sunlight from a window crosses a room while a door opens" width="100%">

<img src="../diagrams/box-world-sun.svg" alt="Moving sunlight from a box world wiring diagram" width="100%">

**Example workflow:** [box-world-sun.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/box-world-sun.json)

<img src="../diagrams/csvr-guides.svg" alt="CSVR guide videos wiring diagram" width="100%">

**Example workflow:** [csvr-guides.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/csvr-guides.json)

---------------------

#### Box World Guide Render

<!--zld-tags--><img alt="node v1.3.0" src="https://img.shields.io/badge/node%20version-1.3.0-57606a?style=flat-square"><details><summary>Update history</summary><ul><li><b>1.3.0</b> (2026-12-30): Optional <code>planner_sun</code> and <code>shadow_samples</code>: the planner's sun with soft shadows. New output <code>light_prompt</code> with <code>video_number</code> and <code>picture_number</code>. Plans without a sun draw exactly as before.</li><li><b>1.2.0</b> (2026-12-20): Backdrop image cards from the planner are painted with their picture in the shaded coarse RGB style.</li><li><b>1.1.0</b> (2026-12-17): Boxes may carry optional <code>pitch</code> and <code>roll</code> besides <code>yaw</code> (used by Box Actor Program's limbs). Plans without them draw exactly as before.</li></ul></details><!--/zld-tags-->

**Example workflow:** [csvr-guides.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/csvr-guides.json)

<!--zld-tags-->Added in pack 1.1.0.<!--/zld-tags-->

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| plan | BOX_PLAN | From Box World Planner: boxes, keyframes, camera path, size and length. | — |
| style | shaded coarse RGB / white mesh / outline (JiT-World) / depth / DUVF (Design2Real) (shaded) | How the boxes are drawn. | Shaded follows motion best in the paper. DUVF is for the Design2Real adapter; boxes labelled wall, floor, door and similar count as structure. |
| ground | checker / plain / none (checker) | Ground plane at height 0. | A faint checker gives the model camera-motion cues. |
| light_azimuth | −180–180 (−150) | Direction the light comes from. | Not given in the paper. The default lights the faces the default camera sees. |
| light_elevation | 0–90 (50) | Height of the light. | Lower gives longer shading gradients. |
| ambient | 0–1 (0.35) | Light on faces turned away. | Lower gives stronger shape cues, darker backs. |
| ground_color, sky_color | hex (#8c8a84, #b9c7d6) | Ground and sky colours. | — |
| planner_sun | on / off (on) | Use the planner's keyframed sun with shadows, in the shaded and white mesh styles. It replaces light_azimuth, light_elevation and ambient. | No effect if the plan has no sun. |
| shadow_samples | 1–64 (8) | Rays per pixel toward the sun. | More gives smoother shadow edges and is slower. 1 = hard edges. |
| video_number | 1–9 (1) | Which reference video this guide is in your workflow, for light_prompt. | — |
| picture_number | 0–9 (0) | Which reference picture shows the place. Adds a line that takes its layout and materials, but not its light. | 0 = leave the line out. |
| **outputs** | guide_video, depth, boxes_mask, light_prompt | The guide frames, inverse depth (normalised), where boxes are, and the prompt lines for the light (empty without a sun). | — |

---------------------

#### CSVR Guide Priority

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

**Example workflow:** [csvr-guides.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/csvr-guides.json)

<!--zld-tags-->Added in pack 1.1.0.<!--/zld-tags-->

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| model | MODEL | LTX-2.x with guides added (LTXV Add Guide or an IC-LoRA guide workflow). | — |
| priority | list (4, 4, 1) | Guide weight per sampling step; the last value repeats. | Paper: 2 steps 4, 1; 3 steps 4, 4, 1; 4 steps 4, 4, 1, 1. Higher early values follow the boxes more tightly. |
| guides | list or all (all) | Which guides to prioritise, by the order they were added (0, 1, …). | — |
| **outputs** | model | The patched model. Chains with other model wrappers. | — |

---------------------

### Donor Motion Window

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"><!--/zld-tags-->

`ZLD/model_patches` and `ZLD/utils`. MiniMax H3: a new clip borrows an earlier clip's motion without training, poses or optical flow. Early sampling steps and early transformer blocks set layout and motion; later ones settle the look. So the donor clip's saved latent is added as extra keyframe tokens at the same time positions as the new clip's frames, but only during the first steps (default steps 0 to 2 of 8) and only visible to the early blocks (default 0 to 19 of 50). Then it is dropped, and the prompt and references decide who and what is on screen. This is a clean-room re-implementation of the idea published as [H3 Latent Steer](https://github.com/randallvollen-boop/h3-latent-steer), written from its write-up; none of its code is used.

`slots` picks which donor latent frames ride along: `all` covers the whole clip with one keyframe; a list such as `0,5,10,15` places single frames at their own times, which keeps the beat of the motion with less of the donor's set leaking in. Outside the listed blocks the new clip's tokens cannot see the donor at all (an exact key mask), while the donor tokens still see everything. `end_step` is the main dial: later means closer timing and more of the donor's framing and look.

**Motion Match Score** measures the result: frame differences over a grid of cells, correlated over the whole clip (1 = the same movement, 0 = unrelated), with a search for a time shift. It scores where and when things move, not who is on screen. Checks, tiny random H3 only: the donor tokens sit on the new clip's time grid; they are present only in the window and only in the listed blocks, and hiding them changes the output; Motion Match finds a known lag.

<img src="../diagrams/donor-motion-window.svg" alt="Donor Motion Window wiring diagram" width="100%">

**Example workflow:** [donor-motion-window.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/donor-motion-window.json)

---------------------

#### Donor Motion Window (model patch)

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

**Example workflow:** [donor-motion-window.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/donor-motion-window.json)

<!--zld-tags-->Added in pack 1.2.0.<!--/zld-tags-->

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| model | MODEL | MiniMax H3 (with its usual reference / keyframe conditioning). | — |
| donor_latent | LATENT | The donor clip's saved H3 latent, same width and height. A longer donor is cut to the new clip's length. | — |
| slots | all or list (all) | Donor latent frames to use, e.g. `0,5,10,15` or `0-8`. | Fewer slots copy the rhythm, less of the set. |
| start_step / end_step | 0–1000 (0 / 2) | Sampling steps (from 0, inclusive) with the donor present. | Later end = closer timing, more donor look. |
| blocks | range or all (0-19) | Blocks that can see the donor. | More blocks pass on more appearance. |
| hide_outside_blocks | on/off (on) | Mask the donor from the other blocks. | Off = every block sees it during the window. |
| donor_audio | on/off (off) | Also add the donor's audio latent. | Not in the original write-up. |
| **outputs** | MODEL | Patched model; chains with other patches. | — |

---------------------

#### Motion Match Score

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

**Example workflow:** [donor-motion-window.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/donor-motion-window.json)

<!--zld-tags-->Added in pack 1.2.0.<!--/zld-tags-->

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| donor_frames, new_frames | IMAGE | Decoded donor and new clips. The new clip is resized to the donor's size. | — |
| grid | 1–32 (4) | Cells per side. | More cells = more local. |
| max_lag | 0–240 (24) | Largest time shift searched, in frames. | — |
| log_tag | text (empty) | Appends the scores to `output/zld_runs/<tag>.jsonl`. | — |
| **outputs** | motion_match, best_match, lag_frames, report | Score at zero shift, best score over shifts, the shift (positive = the new clip moves later). | — |

---------------------

### Box-world actors and shot planning

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"><!--/zld-tags-->

`ZLD/conditioning` and `ZLD/utils`. Three nodes that work on a Box World Planner plan, after two papers on generating video from a "code world": [WorldMax](https://arxiv.org/abs/2612.25832) and [Agentic Programming of Articulated Motion](https://arxiv.org/abs/2612.25288), with the review checklist from [AuraWorld](https://arxiv.org/abs/2612.26709).

* **Box Actor Program** turns one box of the plan into an animated stand-in made of boxes with joints: walking, running, idling, waving, jumping or sitting, for a person or a four-legged animal. The program is baked into ordinary keyed boxes, so the JiT-World renderer, the CSVR guide videos and SurfShot see it with no changes. Every motion setting is a slider: change one and re-render, and the rest of the plan stays as it was. The stand-in box's keys give the path and facing; its size gives the actor's height and width. WorldMax found that a plain column with a head (`L0`) guides path, depth, timing and crossings as well as a fully jointed body (`L2`); arm gestures then come from the prompt. Boxes can now carry `pitch` and `roll` as well as `yaw`, which the limbs use.
* **Box World Shot Graph** plans a multi-shot sequence from the plan's own visibility. For each cut it measures how much of what is on screen just before is still on screen just after. Little overlap: the next shot can be generated at the same time as the previous one. A lot: it must continue from the previous shot's last frame. In between: it takes the previous last frame only as an appearance reference. Shots are grouped into generation waves. The report also lists AuraWorld's four review points for each shot: camera and event order; layout, count and state; appearance and identity; motion and scale.
* **Scale Lock Reference** checks a repainted first frame against the plan. Image models tend to enlarge a subject toward portrait size, which then pulls the video away from the plan. It compares the subject's height with its box's projected height (WorldMax's band, 0.98 to 1.10) and its foot line (within 3% of the frame), and if needed rescales and shifts the picture about the foot point.

What is left out: the papers drive these steps with an LLM agent that writes the code world and repairs failed shots; here the plan is made in the planner and the steps are separate nodes. AuraWorld's per-world adapter training is not included. Checks: the knee joint stays attached through a walk, feet stay on the ground and the actor faces its path; all six motions and both bodies bake cleanly and render as guides; a hard camera cut is found and split into two shots; the scale lock brings an enlarged subject back into the band.

<img src="../diagrams/box-actor-programs.svg" alt="Box-world actors wiring diagram" width="100%">

**Example workflow:** [box-actor-programs.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/box-actor-programs.json)

---------------------

#### Box Actor Program

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

**Example workflow:** [box-actor-programs.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/box-actor-programs.json)

<!--zld-tags-->Added in pack 1.2.0.<!--/zld-tags-->

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| plan | BOX_PLAN | From Box World Planner (or another actor node). | Chain one node per actor. |
| actor_box | text (person) | Id of the stand-in box. | — |
| body | biped (person) / quadruped (dog, horse) | Body plan. | — |
| motion | walk / run / idle / wave / jump / sit (walk) | The motion program. Outside the frame range the actor idles; sit holds after the end. | — |
| detail | L2 articulated / L0 column + head (L2) | Jointed limbs, or a column and head. | L0 leaves gestures to the prompt. |
| start_frame / end_frame | frames (0 / −1) | When the motion runs; −1 = last frame. | — |
| cadence | 0–6 (0) | Steps (or waves) per second. | 0 = from the distance travelled, so feet don't slide. |
| stride_deg, knee_deg, arm_swing_deg | degrees (28, 45, 25) | Hip swing, knee bend, arm swing. | — |
| bounce | 0–0.5 m (0.03) | Up-and-down bob per step. | — |
| lean_deg | −30–45 (3) | Forward lean of the torso. | — |
| jump_height | 0–3 m (0.4) | Peak height of a jump. | — |
| face_direction_of_travel | on/off (on) | Turn the actor toward where it moves. | Off = use the stand-in's yaw. |
| hide_stand_in | on/off (on) | Hide the stand-in box once the parts replace it. | — |
| **outputs** | plan, preview, program | The plan with the actor's parts, a small shaded preview, and the program's settings as JSON. | — |

---------------------

#### Box World Shot Graph

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

**Example workflow:** [box-actor-programs.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/box-actor-programs.json)

<!--zld-tags-->Added in pack 1.2.0.<!--/zld-tags-->

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| plan | BOX_PLAN | The plan with its camera path. | — |
| cuts | frames or auto (auto) | Where new shots start, e.g. `96, 180`. | auto = camera keys one frame apart, or keys marked `cut`. |
| tau_parallel | 0–1 (0.2) | At or below this overlap the next shot is independent. | Paper: 0.20. |
| tau_serial | 0–1 (0.6) | At or above this overlap the next shot continues the last frame. | Paper: 0.60. |
| samples | 1–48 (5) | Frames sampled in the second before and after each cut. | Paper: 5. |
| min_visible | 0–1 (0.2) | Share of those samples an entity must be visible in to count. | Paper: 20%. |
| **outputs** | schedule_json, report | Each shot's frames, link to the previous shot and wave, as JSON and as text. | — |

---------------------

#### Scale Lock Reference

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

**Example workflow:** [box-actor-programs.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/box-actor-programs.json)

<!--zld-tags-->Added in pack 1.2.0.<!--/zld-tags-->

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| image, subject_mask | IMAGE, MASK | The repainted first frame and the subject's mask in it. | — |
| plan, box_id | BOX_PLAN, text (person) | The plan and the subject's box (a baked actor's parts count with it). | — |
| frame | frames (0) | Plan frame the picture shows. | — |
| mode | lock / check only (lock) | Fix the picture, or only report. | — |
| ratio_low / ratio_high | 0.5–2 (0.98 / 1.10) | Allowed height relative to the box's projected height. | — |
| foot_tolerance | 0–0.5 (0.03) | Allowed foot-line offset, as a share of frame height. | — |
| target_ratio | 0.5–1.5 (1.0) | Height aimed for when fixing. | — |
| **outputs** | image, mask, passed, report | Fixed picture and mask, whether the original passed, and the measured numbers. | — |

---------------------

### CoRAct Guider

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/guiders`. Makes every action that a prompt asks of a subject at the same time actually appear, on the right subject, after [Timing Is Not Enough (CoRAct)](https://arxiv.org/abs/2612.26978). With prompts like "a man talking (0-5 s) while giving a high five (2-4 s) and lifting sheet music (0-5 s)", video models tend to drop one of the overlapping actions or give it to the wrong person. You list the actions with their subjects and times; the guider then does two things. <!--zld-tags-->Added in pack 1.2.0.<!--/zld-tags-->

* **Text side:** each stretch of the clip with its own set of active actions gets its own copy of the prompt. In it, the subject's word is turned toward its current actions (agreeing actions turn it more, up to `phi_max`), and the verbs of actions that are not happening then are hidden. Subjects are kept apart from each other.
* **Attention side:** during the first steps (`guide_until`), the latent is nudged so the weakest current action gets attention where its subject is, and stays off the other subjects.

Works on Wan, LTX-2 and MiniMax H3. `positive` must be encoded from exactly `prompt`, with no picture tokens in the prompt.

What differs from the paper: the paper masks per frame in one model pass; here each stretch is its own model call per step, so a clip with three stretches costs three calls instead of one. The paper's appendix values are not public, so `phi_max`, `rho`, `alpha`, `lambda_e`, `tau`, `eta`, `guide_until` and the default blocks are starting points to tune. Checks, tiny random models only: token positions with the real Qwen tokenizer, hidden verbs are exactly invisible, the update lowers the binding loss, and guided runs complete on H3 and Wan.

<img src="../diagrams/coract-guider.svg" alt="CoRAct Guider wiring diagram" width="100%">

**Example workflow:** [coract-guider.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/coract-guider.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| model, clip | MODEL, CLIP | The video model and the text encoder that made `positive`. | — |
| positive, negative | CONDITIONING | Encoded from `prompt`; extra settings (keyframes, references) are kept. | — |
| prompt | text | The same prompt `positive` was encoded from. | — |
| events | one per line: `subject \| action \| start-end` | Each action, its subject and its time. Mark the subject's word with `*stars*`; `#2` for a second mention. | — |
| clip_seconds | 0–600 (5) | Clip length for the event times. | 0 = times are fractions of the clip. |
| cfg | 0–30 (5) | Guidance scale. | — |
| phi_max | 0–1.57 (0.8) | Largest turn of a subject's word toward its actions (radians). | 0 = no text-side change. |
| rho | 0.01–5 (0.5) | How much weak action directions are damped. | Higher = weak actions count less. |
| mask_scope | verb / whole action phrase (verb) | What is hidden for actions not happening then. | — |
| guide_until | 0–1 (0.2) | Share of steps with the attention nudge. | 0 = text side and masking only. |
| eta | 0–0.5 (0.03) | Nudge size relative to the latent. | Higher = stronger, risk of artefacts. |
| alpha | 0.05–1 (0.5) | Share of the weakest frames each action's loss looks at. | — |
| lambda_e | 0–5 (0.5) | Weight on keeping actions off other subjects. | — |
| tau | 0.01–2 (0.1) | Softness of "the weakest action". | Lower = only the weakest. |
| blocks | auto / all / range (auto) | Blocks whose attention is read. | auto = 37–87% of the depth. |
| solver | ODE (euler) / re-noise (lcm, H3 distilled) | How the step continues from the nudged latent. | Match your sampler. |
| **outputs** | guider, report | The guider and the plan (stretches, subjects, hidden words). | — |

---------------------

### ObsSplat helpers

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"><!--/zld-tags-->

`ZLD/utils`. Two small nodes for [ObsSplat](https://github.com/latrixlabs/obs-splat) ([ComfyUI nodes](https://github.com/latrixlabs/ComfyUI-ObsSplat)), a space-time video upscaler (Gaussian splats on tracked trajectories) that also adds in-between frames. They are not needed for ObsSplat itself; they make it easier to use on generated clips.

* **ObsSplat ROI From Mask** gives `ObsSplat Upscale ROI` its zoom box. That node takes one fixed box in low-res pixels; this one makes it from a mask (for example SAM3 on a face or a prop): one box that holds the subject on every frame, padded, kept to the video's shape so the zoom can replace the shot, and rounded to whole pixels. It also shows the crop.
* **ObsSplat Timing** keeps picture and sound together. With `time_scale` above 1, ObsSplat turns T frames into (T − 1) × time_scale + 1, so the frame rate is multiplied and the clip ends slightly earlier. The node gives the output frame count and frame rate, cuts the audio to match, and in reverse gives the 1 + 4k frame count to generate (MiniMax H3, LTX) for a wanted output length.

A useful pattern: generate at half size and half the frame rate, then let ObsSplat add the resolution and the in-between frames. ObsSplat was trained on real camera footage; its LoRA fine-tune (in the obs-splat package) can adapt it to your model's output. Checked by running ObsSplat's own ROI node on the box from this node: output size and frame count matched.

<img src="../diagrams/obssplat-helpers.svg" alt="ObsSplat helpers wiring diagram" width="100%">

**Example workflow:** [obssplat-helpers.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/obssplat-helpers.json)

---------------------

#### ObsSplat ROI From Mask

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="ZLD original" src="https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

**Example workflow:** [obssplat-helpers.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/obssplat-helpers.json)

<!--zld-tags-->Added in pack 1.2.0.<!--/zld-tags-->

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| mask | MASK | What to zoom into, one mask per frame or one for all. | — |
| images | IMAGE (optional) | The low-res video; sets the frame size and gives the crop preview. | — |
| padding | 0–2 (0.15) | Room around the mask on each side, as a share of the box. | — |
| aspect | frame / square / free (frame) | Box shape. | frame = same shape as the video. |
| multiple | 1–64 (8) | Round the box size up to this many pixels. | — |
| min_size | 8–4096 (64) | Smallest box side. | — |
| threshold | 0–1 (0.5) | Mask level that counts as inside. | — |
| **outputs** | y0, x0, y1, x1, crop_preview, report | The box for ObsSplat Upscale ROI, the cropped frames and the box as text. | — |

---------------------

#### ObsSplat Timing

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="ZLD original" src="https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

**Example workflow:** [obssplat-helpers.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/obssplat-helpers.json)

<!--zld-tags-->Added in pack 1.2.0.<!--/zld-tags-->

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| fps | 1–240 (24) | Frame rate of the video going into ObsSplat. | — |
| time_scale | 1–8 (2) | The same time_scale given to ObsSplat. | — |
| target_frames | frames (241) | Wanted output length, used when no images are connected. | — |
| images | IMAGE (optional) | The video going into ObsSplat; its frame count is used. | — |
| audio | AUDIO (optional) | The clip's sound, cut or padded to the output length. | — |
| **outputs** | generate_frames, output_frames, output_fps, audio, report | Frames to generate (1 + 4k), ObsSplat's output frames and rate, the matched audio. | — |

---------------------

### Stereo Branch Sampler

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.1" src="https://img.shields.io/badge/node%20version-1.0.1-57606a?style=flat-square"><details><summary>Update history</summary><ul><li><b>1.0.1</b> (2026-12-24): Dual-Path Latent Alignment (<code>dla_rho</code>) mixed two different noise draws in its clean estimate; fixed. The range now goes to 3. Runs with <code>dla_rho</code> at 0 are unchanged.</li></ul></details><!--/zld-tags-->

`ZLD/sampling` and `ZLD/utils`. A right eye for any image or video model, without training, after [StereoGraft](https://arxiv.org/abs/2612.29130), with the geometry options of [GeoSVS](https://arxiv.org/abs/2612.28176). The left eye is the model's normal run and comes out unchanged. After the first step listed in `schedule`, the right eye branches off. Every latent cell of the left view moves left by its disparity, so near surfaces move most and win where two cells land on the same place. Depth comes from Depth Anything 3 on the left view's current clean estimate. Cells that nothing lands on are disocclusions: background the left eye could not see. They start from a guess (the background just to their right) with fresh noise. Both views then keep denoising. At each later listed step, the right eye is shifted again from the left everywhere except its own disocclusions plus a `padding` margin. The two eyes agree on everything both can see, and the right eye invents only what the left eye could not see. `video to stereo` converts a clip you already have: the clip's path back to noise is found by inversion, the clip stays the left eye, and only the right eye is generated. <!--zld-tags-->Added in pack 1.3.0.<!--/zld-tags-->

It works with any sampler and any model family: flow models (Wan, LTX-2, MiniMax H3, Krea 2, Qwen-Image, Flux) and eps models (SDXL). It handles single images, batches of images and video. On LTX-2 and H3, only the video is shifted and the right eye carries the left eye's sound. Depth comes from the native **Load DA3 Model** node, either one frame at a time or 32-frame windows seen jointly as in the paper, or from any depth image you connect (brighter = nearer).

The GeoSVS options are for video. `cross_frame_fill` fills each disocclusion from other frames that did see that background: it uses Depth Anything 3's camera poses and keeps only samples whose depth agrees. `anchor_strength` then pulls the right eye's clean estimate toward that fill inside the holes, by a weight that fades with the noise level. `dla_rho` (Dual-Path Latent Alignment) steers the right eye's velocity toward the filled version, at the cost of one more model call per right-eye step. GeoSVS also masks moving objects; here the depth check is the only filter. Checks, tiny random models only: the left eye equals a plain run on every model tested; with zero disparity the right eye equals the left (the re-entry is exact); cross-frame fill recovers a hidden wall from other frames of a synthetic scene to 6e-8.

<img src="../diagrams/stereo-branch-sampler.svg" alt="Stereo Branch Sampler wiring diagram" width="100%">

**Example workflow:** [stereo-branch-sampler.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/stereo-branch-sampler.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| noise, guider, sampler, sigmas | as SamplerCustomAdvanced | The normal run; both eyes use them. | — |
| latent_image | LATENT | Text to stereo: an empty image or video latent. Video to stereo: the VAE-encoded clip, which becomes the left eye. | — |
| vae | VAE | Decodes the left eye's clean estimate for depth. | — |
| mode | text to stereo / video to stereo (text to stereo) | Generate both eyes, or keep a clip as the left eye and generate only the right. | — |
| schedule | text (5,10,15,20) | Steps after which the right eye is shifted from the left: the first is the branch, the rest are refreshes. `5,10,15,20` or `start:stop:step`. | Paper: Wan 2.1 at 50 steps `5,10,15,20`; LTX-2.3 at 50 steps `10:35:5`; video to stereo at 100 steps `30:80:10`. The last must be at most steps − 2. An earlier branch shares less of the left eye's layout. |
| max_disparity_px | 0–512 (32) | Disparity of the nearest surface, in output pixels; the farthest gets 0. | Paper: 32 px at 480–832 px wide. Higher = stronger depth effect and more disocclusion. A latent cell is 8 px on Wan, SDXL and Flux and 32 px on LTX-2, so small values may not move a cell. |
| padding | 0–8 (1) | Cells to the right of every hole also taken from the right eye at refreshes. | Hides seams at hole edges. Paper: 1. |
| invert_iters | 1–8 (2) | Video to stereo: fixed-point iterations per inversion step. | Paper: 2 on Wan, 3 on LTX-2.3. More = a closer inversion, one more model call each. |
| depth_mode | multiview windows (paper) / mono per frame | How Depth Anything 3 sees the video. | Multiview keeps the depth consistent over time. Mono is cheaper. |
| depth_resolution | 140–2520 (504) | Depth Anything 3 processing size. | Paper: 504. |
| da3_model | DA3_MODEL (optional) | From the native Load DA3 Model node. | Paper: DA3-Large. Cross-frame fill needs Small or Base, which give camera poses. |
| depth_image | IMAGE (optional) | Instead of Depth Anything 3: a fixed depth map or depth video, brighter = nearer. | — |
| cross_frame_fill | on / off (off) | GeoSVS: fill disocclusions from other frames that saw the background. Video only. | On = less invented background in moving shots. |
| anchor_strength | 0–2 (0.5) | GeoSVS anchor fusion: weight of the fill inside the holes, times the noise level. | Paper: 0.5. Higher follows the fill more closely. Only with cross_frame_fill. |
| dla_rho | 0–3 (0) | GeoSVS Dual-Path Latent Alignment strength. | Paper: 0.2–0.6; the released code uses 2. 0 = off; above 0 costs one more model call per right-eye step. |
| neighbor_frames | 1–64 (8) | Frames before and after searched by the cross-frame fill. | More finds more background and takes longer. |
| **outputs** | left, right, holes, report | The two latents, the disocclusion mask of the last shift (latent size), and a text report. | Decode both, then use Stereo Pair Compose. |

---------------------

#### Stereo Pair Compose

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="ZLD original" src="https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

**Example workflow:** [stereo-branch-sampler.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/stereo-branch-sampler.json)

<!--zld-tags-->Added in pack 1.3.0.<!--/zld-tags-->

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| left, right | IMAGE | The decoded eyes (same size and frame count). | — |
| layout | side by side / side by side (half width) / cross-eyed / top bottom / anaglyph red-cyan / anaglyph Dubois red-cyan (side by side) | Full-width SBS for VR players, half-width SBS for 3D TVs, cross-eyed (right eye on the left), over-under, or red-cyan anaglyph (plain, or Dubois' matrices with less ghosting). | — |
| **outputs** | IMAGE | The combined frames. | — |

---------------------

### History Attention Profile / Mask (SPAD)

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/model_patches`. When MiniMax H3 continues a clip or fills a gap, the earlier frames sit in the same sequence as the new ones: as keyframe or window-anchor condition rows, or as clean prefix frames of the target video (denoise mask 0). [SPAD](https://openreview.net/pdf?id=2b0M6Vi88P) ([code](https://github.com/refkxh/SPAD)) found that in video DiTs a stable set of blocks gives almost no attention to those earlier frames. **History Attention Profile** measures it: during one normal run it samples 64 queries of the generated rows in every block and records the share of their attention that lands on history rows. The profile is saved as `output/zld_history/<name>.json`. **History Attention Mask** then hides the history rows from the generated rows in the blocks with the least history mass: the `count` weakest, never one above `max_mass`. Those blocks attend only to the remaining keys, through the normal attention backend (no bias mask, exact). History rows themselves still read everything, and text, audio and reference rows are untouched unless `include_refs` is on. <!--zld-tags-->Added in pack 1.4.0.<!--/zld-tags-->

What it is for: less copy-and-paste from the earlier frames in blocks that were not using them anyway, a check on which blocks carry continuity (useful when you choose blocks for other patches), and less attention work in long continuations. SPAD trains its model under the mask; H3 was not trained that way. Profile first, mask only blocks whose mass is close to zero, and compare with an unmasked run. SPAD's other half, a trained confidence head that picks the number of denoising passes, is not included.

<img src="../diagrams/history-attention-profile.svg" alt="History Attention Profile wiring diagram" width="100%">

**Example workflow:** [history-attention-profile.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/history-attention-profile.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| model | MODEL | MiniMax H3 with condition frames or a clean prefix in the run. | — |
| profile_name | text (h3_history) | Saved as `output/zld_history/<name>.json` when sampling ends. | — |
| include_refs | on / off (off) | Also count reference image and audio rows as history. | Off = only condition frames and clean prefix frames. |
| log_tag | text (optional) | Run log name. | — |
| **outputs** | MODEL | Unchanged output; the profile is written as a side effect. | — |

---------------------

#### History Attention Mask (SPAD)

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.1.0" src="https://img.shields.io/badge/node%20version-1.1.0-57606a?style=flat-square"><details><summary>Update history</summary><ul><li><b>1.1.0</b> (2026-12-24): Optional <code>keep_recent_frames</code>: the last clean frames before the new ones stay visible in the masked blocks. Default unchanged.</li></ul></details><!--/zld-tags-->

<img src="../diagrams/history-attention-mask.svg" alt="History Attention Mask wiring diagram" width="100%">

**Example workflow:** [history-attention-mask.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/history-attention-mask.json)

<!--zld-tags-->Added in pack 1.4.0.<!--/zld-tags-->

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| model | MODEL | MiniMax H3. | — |
| profile_name | text (h3_history) | Profile written by History Attention Profile. | Ignored when layers is set. |
| count | 0–200 (10) | Mask the N blocks with the least attention on history. | SPAD used 10 of 30 layers on Wan 2.1 1.3B. 0 = every block under max_mass. |
| max_mass | 0–1 (0.05) | Never mask a block whose measured history mass is above this. | Lower = safer, fewer blocks masked. |
| layers | text (optional) | Explicit zero-based block list instead of a profile, e.g. `1,2,3,5,8` or `20-28`. | — |
| include_refs | on / off (off) | Treat reference rows as history too (hidden from generated rows in the masked blocks). | — |
| keep_recent_frames | 0–64 (0) | Clean latent frames right before a generated frame that stay visible in the masked blocks. | 0 = SPAD's setting, hide all history. 1–2 keeps the motion across the join and hides only older frames. |
| log_tag | text (optional) | Run log name. | — |
| **outputs** | MODEL | The patched model. | — |

---------------------

### Drag control for video and sound (DragAV)

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"><!--/zld-tags-->

Draw where things should go on the first frame, and MiniMax H3 moves them there, with sound that follows the motion. [DragAV](https://arxiv.org/abs/2612.34078) ([code](https://github.com/guangzhaoli/DragAV), Apache-2.0) is a small trained adapter for H3. This is a port to ComfyUI's native H3, so quantised checkpoints, offloading, samplers and the other H3 nodes keep working.

1. Put [DragAV.safetensors](https://huggingface.co/guangzhaoli/DragAV) in `models/loras`. The weights have their own terms of use.
2. Make the H3 latent and conditioning with a first frame, at any size H3 accepts. The adapter was trained at 704 × 384 and 124 frames, so start there if the motion is weak at another size.
3. Get tracks from **Drag Paths** (draw them), **Box Plan Tracks** (from a 3D box world), **Load Tracks (.npz)**, or ComfyUI's own track nodes.
4. **Apply DragAV** patches the model.

Tested on tiny random models, not yet on real checkpoints.

<img src="../diagrams/dragav.svg" alt="DragAV wiring diagram" width="100%">

**Example workflow:** [dragav.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/dragav.json)

---------------------

#### Drag Paths

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.2.0" src="https://img.shields.io/badge/node%20version-1.2.0-57606a?style=flat-square"><details><summary>Update history</summary><ul><li><b>1.2.0</b> (2026-12-24): A timeline with one track per path and limb, a playhead and keyframes you can drag; a ring that rotates a patch; undo and redo. The turn slider became keyframes; saved ones are converted.</li><li><b>1.1.0</b> (2026-12-24): Limbs with joints that pivot and bend, with poses over time; a turn slider for paths; still points now stay off the moving object (<code>free_zone</code>, and the whole <code>object_mask</code>). The board takes the size of the connected latent or the shape of the connected picture (<code>width</code> and <code>height</code> 0).</li></ul></details><!--/zld-tags-->

`ZLD/conditioning`. A drawing board inside the node. Connect the first frame to see it behind the paths: the board takes the picture's shape, whatever its size, and Apply DragAV scales the tracks to the video. (If the node before it shows no picture, run once and it appears.) Shift + click pins a point that must stay still. <!--zld-tags-->Added in pack 1.5.0.<!--/zld-tags-->

- **Path** slides a patch along the line you draw. Each path has its own size, timing and growth. The **ring** around the selected patch rotates it: turn the ring and the patch turns around its centre. Full turns add up, and Shift snaps to 15 degrees. Drag the centre of the patch to push it off the line. A single click places a patch without a line, to turn or move with keyframes only.
- **Limb** bends. Click the joints in order (hip, knee, foot) and press Enter. Then drag a joint: everything after it swings around the joint before it, and the parts keep their length. Hold Alt while dragging to change a part's length, for a leg that comes toward the camera. In the first frame you correct where the joints sit on the picture.
- **Timeline.** Every path and limb has its own track. Click a track to select it, the same as clicking it on the picture. Drag the ruler to move the playhead (arrow keys step one frame), then turn a ring, drag a centre or pose a limb: that sets a keyframe at the playhead. A kick is one pose in the middle and one back at the end. Drag a diamond to retime a keyframe, right-click it to remove it. The first frame is always the picture itself, so nothing is turned there.

**Play** (space bar) previews the motion at the speed of the clip, **Undo** (Ctrl + Z) takes back one edit, and the `preview` output shows the exact dots the model gets. Make a limb wide enough to cover the whole leg or arm (the size slider), or connect an `object_mask`: still points that land on a moving part hold it in place. For a limb that turns more than 180 degrees, add a pose in between.

- **Path** slides a patch along the line you draw. Each path has its own size, timing, growth and turn (degrees around its centre).
- **Limb** bends. Click the joints in order (hip, knee, foot) and press Enter. Then drag a joint: everything after it swings around the joint before it, and the parts keep their length. **pose time** chooses the moment you are posing, so a kick is one pose at 50% and one back at 100%. Hold Alt while dragging to change a part's length, for a leg that comes toward the camera. At pose time 0 you correct where the joints sit on the picture.

**Play** previews the motion, and the `preview` output shows the exact dots the model gets. Make a limb wide enough to cover the whole leg or arm (the size slider), or connect an `object_mask`: still points that land on a moving part hold it in place. For a turn of more than 180 degrees, add a pose in between.

**Example workflow:** [dragav.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/dragav.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| drags | editor | Path: drag to slide a patch along a line; turn the ring around the patch to rotate it. Limb: click the joints (hip, knee, foot), press Enter, then drag a joint to pose it; the parts pivot around their joints. Both set a keyframe at the playhead of the timeline, which has one track per path or limb. Shift + click pins a point that must stay still. | — |
| width | 0–4096 (0) | Width of the drawing board. | 0 = automatic: the latent's size, else the shape of the picture. |
| height | 0–4096 (0) | Height of the drawing board. | 0 = automatic: the latent's size, else the shape of the picture. |
| frames | 5–1024 (124) | Number of frames. Read from the latent when one is connected. H3 clips have 17 n + 5 frames; other lengths are resampled to the latent's length by Apply DragAV. | — |
| points_per_drag | 1–2000 (200) | Track points inside each moving patch or limb for a 704 x 384 board; larger boards get more in proportion to their area. | — |
| hold_background | on / off (on) | Pin a grid of still points over the rest of the picture, so the camera and the background stay put. | Off = everything you did not draw on is free to move. |
| background_spacing | 8–256 (32) | Distance in pixels between the still points. | — |
| timing | even speed / as drawn (even speed) | even speed: constant speed along the path. as drawn: repeats the speed of your hand, including pauses. | — |
| seed | 0–2^64 (0) | Which points inside the patch are used. | — |
| image | IMAGE, optional | The first frame. It is shown behind the paths, and with width and height at 0 the board takes its shape. | — |
| object_mask | MASK, optional | Limits the moving points to this mask; with several paths each masked pixel follows the path that starts nearest to it. A limb takes the masked pixels within its size. | — |
| coordinates | STRING, optional | Pixel coordinates from a spline editor ([{"x": .., "y": ..}, ...], or a list of such lists). Replaces the drawn paths. | — |
| free_zone | 1–10 (2) | Keeps the still background points away from the moving patch or limb, as a multiple of its size. Still points that land on the object hold it in place. Not used with object_mask. | Raise it when the object is much larger than the patch; 1 = still points go right up to it. |
| latent | LATENT, optional | The MiniMax H3 latent you sample. With width and height at 0 the board takes its exact size, and always its number of frames. | — |
| **outputs** | tracks, preview | Point tracks, and a picture of the paths. | — |

---------------------

#### Box Plan Tracks

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="ZLD original" src="https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square"> <img alt="node v1.0.1" src="https://img.shields.io/badge/node%20version-1.0.1-57606a?style=flat-square"><details><summary>Update history</summary><ul><li><b>1.0.1</b> (2026-12-24): The tracks carry their picture size, so Apply DragAV can scale them.</li></ul></details><!--/zld-tags-->

`ZLD/conditioning`. Turns a [Box World Planner](#box-world-planner) plan into tracks that are right in 3D: points on a box follow the box, all others follow the camera, and points are hidden while something passes in front of them. Make the first frame from the same plan, so that picture and boxes line up. <!--zld-tags-->Added in pack 1.5.0.<!--/zld-tags-->

<img src="../diagrams/box-plan-tracks.svg" alt="Box Plan Tracks wiring diagram" width="100%">

**Example workflow:** [box-plan-tracks.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/box-plan-tracks.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| plan | BOX_PLAN | From Box World Planner. Points on each box follow the box; the rest follows the camera. | — |
| width | 32–4096 (704) | Picture width. Match the shape of the H3 latent; Apply DragAV scales to its size (DragAV was trained at 704 x 384). | — |
| height | 32–4096 (384) | Picture height. | — |
| frames | 5–1024 (124) | Number of frames. H3 clips have 17 n + 5 frames; other lengths are resampled to the latent's length by Apply DragAV. | — |
| spacing | 4–256 (16) | Distance in pixels between the points on the first frame. | — |
| far_distance | 1–10000 (100) | Distance in metres given to sky and anything further away. | Larger = the background moves less when the camera travels. |
| **outputs** | tracks, preview | Point tracks, and a picture of the paths. | — |

---------------------

#### Load Tracks (.npz)

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.1" src="https://img.shields.io/badge/node%20version-1.0.1-57606a?style=flat-square"><details><summary>Update history</summary><ul><li><b>1.0.1</b> (2026-12-24): The tracks carry their picture size, so Apply DragAV can scale them.</li></ul></details><!--/zld-tags-->

`ZLD/conditioning`. Reads the track files of the DragAV project from ComfyUI's input folder. Files with pickled content are refused. <!--zld-tags-->Added in pack 1.5.0.<!--/zld-tags-->

<img src="../diagrams/load-tracks-npz.svg" alt="Load Tracks wiring diagram" width="100%">

**Example workflow:** [load-tracks-npz.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/load-tracks-npz.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| file | file list | A .npz in ComfyUI's input folder with tracks_xy [frames, points, 2] in pixels and valid [frames, points] (the DragAV format). | — |
| width | 32–4096 (704) | Picture width. Match the shape of the H3 latent; Apply DragAV scales to its size (DragAV was trained at 704 x 384). | — |
| height | 32–4096 (384) | Picture height. | — |
| source_width | 1–8192 (704) | Width of the picture the file's pixel coordinates refer to. | — |
| source_height | 1–8192 (384) | Height of the picture the file's pixel coordinates refer to. | — |
| **outputs** | tracks, preview | Point tracks, and a picture of the paths. | — |

---------------------

#### Apply DragAV (MiniMax H3)

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.1" src="https://img.shields.io/badge/node%20version-1.0.1-57606a?style=flat-square"><details><summary>Update history</summary><ul><li><b>1.0.1</b> (2026-12-24): Tracks from Drag Paths, Box Plan Tracks and Load Tracks are scaled to the latent; the console says how many tracks move and how far.</li></ul></details><!--/zld-tags-->

`ZLD/model_patches`. Loads the adapter, encodes the tracks as a video of coloured dots, and adds them to the model as extra clean rows. In five blocks, picture tokens under a track are pulled toward the first-frame token the track came from. Only the sound reads the motion's speed and direction changes. <!--zld-tags-->Added in pack 1.5.0.<!--/zld-tags-->

**Example workflow:** [load-tracks-npz.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/load-tracks-npz.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| model | MODEL | MiniMax H3. Connect other H3 patches before or after this node. | — |
| adapter | file list | DragAV.safetensors (guangzhaoli/DragAV on Hugging Face), placed in models/loras. The adapter weights have their own terms of use. | — |
| vae | VAE | The MiniMax H3 video VAE; it encodes the dot video of the tracks. | — |
| tracks | TRACKS | From Drag Paths, Box Plan Tracks or Load Tracks, scaled to the latent by themselves; or ComfyUI's own track nodes, in pixels of the output size. | — |
| latent | LATENT | The H3 latent you sample (size and length are read from it). | — |
| strength | 0–2 (1) | Strength of the adapter's LoRA part. The motion modules always run at full strength. | 1.0 = as trained. |
| audio_guidance | 0–10 (0) | Extra push of the sound toward the drawn motion. | 0 = off; any other value runs the model twice per call. |
| max_points | 1–20000 (1500) | If there are more visible tracks, a random subset of this size is used. | — |
| seed | 0–2^64 (0) | Dot colours and the random subset. | — |
| **outputs** | model, track_video | The patched model, and the dot video the model was shown. | — |

---------------------

### Workspace Loop

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/model_patches`. [A Place to Think](https://arxiv.org/abs/2612.32314) finds that a video model works out *what will happen* in a band of middle blocks during the first steps. This node runs that band several times in a row, while the first and last frames are reset before each extra pass. It differs from [Loop Blocks](model-patches-and-diagnostics.md#loop-blocks-hidden-state-refinement), which repeats every block on its own. <!--zld-tags-->Added in pack 1.5.0.<!--/zld-tags-->

**Expect little on ordinary models.** The paper's large gains come from training the loop. With an untrained model, as here, it reports a small gain on maze videos (46.0 to 49.3% solved with eight passes), within the error bars. Tested on tiny random models, not yet on real checkpoints.

<img src="../diagrams/workspace-loop.svg" alt="Workspace Loop wiring diagram" width="100%">

**Example workflow:** [workspace-loop.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/workspace-loop.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| model | MODEL | The model to patch. | — |
| passes | 1–16 (2) | How often the band of blocks runs. | 1 = off. The paper uses 8 on a loop it trained; an untrained model drifts with many passes. |
| first_steps | 0–1 (0.22) | Share of the sampling steps, from the start, that loop. The plan of a video is made in the first steps. | — |
| band_start | 0–1 (0.3) | Where the band begins, as a share of the model's depth. | — |
| band_end | 0–1 (0.5) | Where the band ends. | — |
| reset_end_frames | on / off (on) | Set the first and last latent frame back to their state at the start of the band before each extra pass, as in the paper; only the frames between carry the thought on. No effect on images. | — |
| blocks | text (auto), optional | auto uses band_start / band_end. Or give a range such as 9-14. | — |
| **outputs** | MODEL | The patched model. | — |

---------------------

### Anchor Frame Bridge

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"><!--/zld-tags-->

`ZLD/conditioning`. Clips made from a first and a last frame often lose the subject somewhere in between. [Anchor Frame Bridge](https://arxiv.org/abs/2612.38254) (ICLR 2026) fixes this without training: run the clip backwards, find where the forward clip is least steady, and pin a good frame from the backwards run at that spot.

1. Make a draft with the frames swapped (last frame first) and a prompt that tells the action in reverse. Stopping at step 15 of 50 is enough.
2. **Anchor Frame Pick** finds the weak spot and picks the picture that can hold it.
3. **Anchor Frame Conditioning** pins it in the final run, together with your first and last frame.

**With only one given frame** there is no second end to run backwards from, so the paper's trick has nothing to borrow. The modes `first frame only` and `last frame only` do something simpler, which is not in the paper: take the last steady frame of a draft before it breaks, pull its colours back to the given picture, and pin that. Drift is then limited to the stretch after the anchor.

The paper measures steadiness with LPIPS, which ComfyUI doesn't ship. Here it is edges and local contrast at four scales, or CLIP vision features if connected. Tested on tiny random models, not yet on real checkpoints.

<img src="../diagrams/anchor-frame-bridge.svg" alt="Anchor Frame Bridge wiring diagram" width="100%">

**Example workflow:** [anchor-frame-bridge.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/anchor-frame-bridge.json)

---------------------

#### Anchor Frame Pick

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

Finds the least steady place of a draft and gives the picture and frame number to pin. <!--zld-tags-->Added in pack 1.7.0.<!--/zld-tags-->

**Example workflow:** [anchor-frame-bridge.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/anchor-frame-bridge.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| draft | IMAGE | A quick draft of the clip, in the order it was made. For 'first and last frame' and 'last frame only', make it backwards: last frame as the start, first frame (if any) as the end, prompt told in reverse. It may stop at about a third of the steps; decode the sampler's denoised_output. | — |
| mode | first and last frame (paper) / first frame only / last frame only (first and last frame (paper)) | Which frames you were given. With both ends the anchor is borrowed from the backwards draft, where it is still close to its start (the paper). With one end it is the last steady frame before the draft breaks, with its colours pulled back to the given frame. | — |
| anchors | 1–5 (1) | Paper: 1 for clips of about 5 seconds, 2 or 3 for 10 seconds. | More ties the motion down. |
| clip_vision | CLIP_VISION, optional | Judge frames by CLIP vision features instead of edges and contrast. Closer to the paper's LPIPS measure of what people notice. | — |
| margin | 0.01–0.45 (0.1) | Share of the clip at each end where no break is looked for. Not in the paper. | — |
| match_colors | on / off (on) | One given frame only: pull the anchor's brightness and colours back to it. | — |
| final_length | 0–100000 (0) | Length of the final clip if it differs from the draft. | 0 = the same. |
| **outputs** | anchors, frames, first_frame_number, plot | The chosen pictures, their frame numbers for Anchor Frame Conditioning, the first number on its own, and a plot of where the draft is unsteady. | — |

---------------------

#### Anchor Frame Conditioning

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

Pins any pictures at any frames, not just anchors. It uses each model's own method: the concat image and mask on Wan image-to-video, native guides on MiniMax H3 and LTX-2. On Wan, frames in the middle snap to the start of a latent frame (every 4th picture). <!--zld-tags-->Added in pack 1.7.0.<!--/zld-tags-->

**Example workflow:** [anchor-frame-bridge.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/anchor-frame-bridge.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| positive | CONDITIONING | Positive prompt. | — |
| negative | CONDITIONING | Negative prompt. | — |
| vae | VAE | The video VAE of the model. | — |
| latent | LATENT | The empty video latent. Wan image-to-video and first-last-frame models, MiniMax H3 and LTX-2 are told apart by it. | — |
| frames | text (empty) | Frame number of each anchor picture, e.g. 41 or 28, 56. From Anchor Frame Pick. Negative numbers count from the end. | — |
| anchors | IMAGE, optional | The pictures to pin. | — |
| start_image | IMAGE, optional | First frame, if the clip has one. | — |
| end_image | IMAGE, optional | Last frame, if the clip has one. | — |
| strength | 0–1 (1) | LTX only: how firmly the pictures are held. | — |
| **outputs** | positive, negative, latent, report | Conditioning and latent for the sampler, and which frames were pinned. | — |

---------------------

### Box Joint (Door, Lid, Drawer)

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="ZLD original" src="https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/conditioning`. Opens and closes doors, lids, flaps and drawers in a [box world](#box-worlds-jit-world). Name the box, choose where it hinges or which way it slides, and say when. Handles and anything else listed in `attached` move with it. A door in a wall that moves keeps swinging on its hinge. <!--zld-tags-->Added in pack 1.7.0.<!--/zld-tags-->

The motion is written into the plan as ordinary keys, so every node that reads a plan sees it. The joint description (hinge or slide, axis, pivot, range) follows [RISE](https://arxiv.org/abs/2612.38588), which recovers such joints from generated rooms with trained models; those are not part of this node.

<img src="../diagrams/box-world-sun.svg" alt="Box Joint (Door, Lid, Drawer) wiring diagram" width="100%">

**Example workflow:** [box-world-sun.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/box-world-sun.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| plan | BOX_PLAN | From Box World Planner. Chain several Box Joint nodes for several doors. | — |
| box | text (door) | Id of the box that moves, in its closed position. | — |
| joint | door, hinge on its left / door, hinge on its right / lid, hinge at the back / oven door, hinge at the bottom / flap, hinge at the top / drawer, slides to the front / slides to the back / sliding door, to the left / sliding door, to the right / slides up / slides down (door, hinge on its left) | Where it hinges or which way it slides. Left, right and front are seen from the box's front (-y side, the side facing the planner's default camera). | — |
| angle | -180–180 (90) | Hinges: how far it opens, in degrees. | Positive opens toward the front or upward, negative the other way. |
| distance | -20–20 (0.4) | Slides: how far it moves, in metres. | — |
| start_frame | 0–100000 (0) | It starts to open here. | — |
| end_frame | -1–100000 (-1) | It is fully open here. | -1 = last frame. |
| close_start | -1–100000 (-1) | It starts to close again here. | -1 = it stays open. |
| close_end | -1–100000 (-1) | It is closed again here. | -1 = last frame. |
| attached | text (empty), optional | Ids of boxes that move with it, separated by commas: a handle, a sign, things lying in a drawer. | — |
| **outputs** | plan, preview, joint_info | The plan with the motion in it, a small preview, and the joint as JSON (type, range, frames). | — |

---------------------

### Box World to WorldVerse Scene

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/utils`. Tencent's [WorldVerse](https://arxiv.org/abs/2612.39578) renders long camera moves through a persistent scene. It already runs in ComfyUI with [Comfyui-WorldVerse-T8](https://github.com/T8mars/Comfyui-WorldVerse-T8), so this pack doesn't repeat it. This node writes a planned box world, its camera path and your first frame as the scene folder that pack loads. Pictures from [Box World Surface Memory](retrieval-and-memory.md#box-world-surface-memory) can replace the plain box colours. <!--zld-tags-->Added in pack 1.7.0.<!--/zld-tags-->

<img src="../diagrams/box-world-worldverse.svg" alt="Box World to WorldVerse Scene wiring diagram" width="100%">

**Example workflow:** [box-world-worldverse.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/box-world-worldverse.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| plan | BOX_PLAN | The box world and its camera path. The first camera must be the view of first_frame. | — |
| first_frame | IMAGE | A picture of the scene from the plan's first camera, at the plan's size. | — |
| prompt | text (empty) | The scene description, saved with the scene. | — |
| name | text (box_world) | Folder name under output/worldverse_scenes. A number is added if it exists. | — |
| guide | on / off (on) | Also write the boxes as the 3D guide (colour, depth, opacity). | Off = cameras and pictures only. |
| colors | IMAGE, optional | Real colours for the guide, one picture per plan frame: the canvas of Box World Surface Memory. | Without it the guide shows the plain box colours, which WorldVerse was not trained on. |
| coverage | MASK, optional | Coverage that belongs to colors. Uncovered pixels are left out of the guide. | — |
| keep_colors | on / off (off) | Mark covered pixels as must-keep. WorldVerse's own default is off: imperfect colours are then repaired instead of copied. | — |
| references | IMAGE, optional | More pictures of the scene at the plan's size, taken from the plan's camera at reference_frames. | — |
| reference_frames | text (empty), optional | Plan frame of each reference picture, e.g. 40, 80. | — |
| scale | 0.001–10000 (5) | Camera positions are divided by this. | 5 = WorldVerse's value for scenes in metres. |
| **outputs** | scene_folder | Path of the scene folder. | — |

---------------------

### Pose Rank Positions

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/model_patches`. An experiment. Video models place frames in time only, so a camera that returns to a spot after ten seconds is far away from its first visit. [WorldVerse](https://arxiv.org/abs/2612.39578) trains a model whose frame positions follow the camera's place instead. This node tries a small share of that on ordinary Wan and MiniMax H3 models: frames that stand in the same place get closer positions in the early steps. <!--zld-tags-->Added in pack 1.7.0.<!--/zld-tags-->

A full swap would take the model's sense of time away, so keep `blend` low. Tested on tiny random models, not yet on real checkpoints.

<img src="../diagrams/pose-rank-positions.svg" alt="Pose Rank Positions wiring diagram" width="100%">

**Example workflow:** [pose-rank-positions.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/pose-rank-positions.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| model | MODEL | Wan family or MiniMax H3. | — |
| blend | 0–1 (0.2) | How far each frame's position in time is replaced by where its camera stands. | 0 = off. 1 = the paper's trained setting, which an untrained model is not ready for. |
| start_percent | 0–1 (0) | Where in the run it begins. | 0 = from the first step. |
| end_percent | 0–1 (0.4) | Only the early steps, where the layout is decided. | — |
| plan | BOX_PLAN, optional | Camera path from Box World Planner. | — |
| path | SURFSHOT_PATH, optional | Or a camera path from SurfShot Camera Path. Needs frames. | — |
| da3_geometry | DA3_GEOMETRY, optional | Or measured cameras of a reference video (Depth Anything 3 multi-view, GenMap). | — |
| frames | 2–100000 (81) | Length of the clip in pictures, for path. | — |
| tolerance | 0–1 (1e-05) | Poses closer than this count as the same (positions are scaled so that the farthest is 1). | Paper: 0.00001. Try 0.02 with measured cameras, which never return to the exact spot. |
| **outputs** | MODEL | The patched model. | — |

---------------------

### MAGI-2

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/samplers`, `ZLD/sampling`, `ZLD/conditioning`. [MAGI-2](https://github.com/SandAI-org/MAGI-2) (SandAI) makes video with sound. ComfyUI has no loader of its own for it yet; [alisson-anjos/MAGI-2-ComfyUI](https://github.com/alisson-anjos/MAGI-2-ComfyUI) runs it with its own model type. These nodes connect this pack to that one.

* **Samplers and noise:** most of this pack's samplers work through MAGI-2 Sampler Bridge, among them Fast-Driver, Structured Noise Driver, SA-RF and RF-Solver, LookAhead, Secant Teleport, CAT-Flow, NR-SMC, Memory Anchor Canvas and the velocity variation pair.
* **Box worlds:** a planned shot goes in as a reference video.
* **Not possible:** guiders and samplers that need a negative prompt, because MAGI-2 runs without classifier-free guidance; and model patches such as caches and sparse attention, because its model isn't a ComfyUI MODEL. That pack has its own speed options.

**Licence:** the MAGI Model Community License doesn't allow commercial use of the model or of what it makes without a written agreement with SandAI.

The bridge is tested against a stand-in with the same interface, not on the real model.

<img src="../diagrams/magi-2.svg" alt="MAGI-2 wiring diagram" width="100%">

**Example workflow:** [magi-2.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/magi-2.json)

---------------------

#### MAGI-2 Sampler Bridge

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="ZLD original" src="https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

Tells a sampler which part of MAGI-2's latent is picture and which is sound, and hands the result back in MAGI-2's own layout. Always the last node before the MAGI-2 sampler's `sampler` input. <!--zld-tags-->Added in pack 1.7.0.<!--/zld-tags-->

**Example workflow:** [magi-2.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/magi-2.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| sampler | SAMPLER | Any sampler: ComfyUI's own (KSamplerSelect) or one from this pack. Put this node last, right before the MAGI-2 sampler node's sampler input. | — |
| noise | NOISE, optional | Optional noise node for the picture part, for example Structured Noise Driver or a noise bank. Sound keeps the MAGI-2 node's own noise. It replaces that node's seed for the picture. | — |
| **outputs** | SAMPLER | For the MAGI-2 sampler node. | — |

---------------------

#### MAGI-2 Sigmas

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="ZLD original" src="https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

The official schedule: 16 steps with a shift of 7. <!--zld-tags-->Added in pack 1.7.0.<!--/zld-tags-->

**Example workflow:** [magi-2.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/magi-2.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| steps | 1–200 (16) | MAGI-2 was released for 16. | — |
| shift | 0.1–50 (7) | Picture shift. | Official: 7. Higher spends more steps on layout and motion, lower on detail. Set the same video_shift on the MAGI-2 sampler node, which derives the sound schedule from it. |
| **outputs** | SIGMAS | The schedule. | — |

---------------------

#### MAGI-2 Reference Video

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="ZLD original" src="https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

Brings frames to the rate, size and length at which MAGI-2 reads references, and turns the `<Video 1>` names of a MiniMax H3 prompt into MAGI-2's `ref_1`. <!--zld-tags-->Added in pack 1.7.0.<!--/zld-tags-->

**Example workflow:** [magi-2.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/magi-2.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| images | IMAGE | Frames to use as a reference: a box-world guide, a depth video, a draft from another model. | — |
| fps | 1–240 (24) | Frame rate of these frames. The planner uses 24. | — |
| reference_number | 1–70 (1) | This video's place in your list of MAGI-2 references. The prompt calls it ref_N. | — |
| prompt | STRING, optional | A prompt written for MiniMax H3, for example light_prompt from Box World Guide Render. <Video N> and <Picture N> become MAGI-2's ref_N names. | — |
| picture_number | 0–70 (0) | Place of the reference picture in the same list, for <Picture N> in the prompt. | 0 = none. |
| **outputs** | video, frames, prompt, width, height, seconds, report | The reference as a video and as frames, the rewritten prompt, the closest MAGI-2 output size and length, and a summary. | — |

---------------------

### Gaussian splat tools

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"><!--/zld-tags-->

`ZLD/utils`. Turn a few pictures with depth into splats, improve them without a training run, and render them along any camera move. They work with ComfyUI's own splat nodes (load, transform, merge, save), so a scene can come from anywhere. Everything is solved directly on the processor or GPU in seconds to minutes.

1. **Geometry Fence** removes unreliable depth pixels.
2. **Geometry to Splat** lays flat splats on the surfaces.
3. **Splat Color Solve** finds the colours that reproduce the pictures best.
4. **Splat Detail Layer** adds a second layer for what is still missing.
5. **Splat Render** shows the result; **Splat Photo Detail** puts real photo detail back in.

On a synthetic test room the colour solve raised the match with the input pictures from 13.0 to 19.7 dB and the detail layer from 19.3 to 21.9 dB. A picture that wasn't used went from 16.0 to 20.5 dB with both.

These are the training-free parts of several papers, named with each node. The papers' trained networks for depth and shape are not included; use Depth Anything 3 or [GenMap Geometry](#genmap-geometry-surfshot).

<img src="../diagrams/splat-tools.svg" alt="Gaussian splat tools wiring diagram" width="100%">

**Example workflow:** [splat-tools.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/splat-tools.json)

---------------------

#### Geometry Fence

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

After [SelfFence](https://arxiv.org/abs/2612.38340). Depth maps are least reliable where a surface is seen from the side and at the edges of objects. The limits are measured on each picture (median plus two standard deviations), not fixed. <!--zld-tags-->Added in pack 1.7.0.<!--/zld-tags-->

**Example workflow:** [splat-tools.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/splat-tools.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| da3_geometry | DA3_GEOMETRY | Depth from Depth Anything 3 or GenMap. | — |
| deviations | 0–10 (2) | How far above a picture's typical angle a pixel may lie, in standard deviations. | Paper: 2. Lower removes more. |
| fallback_angle | 10–90 (80) | Used when the measured limit is above 90 degrees and means nothing. | Paper: 80. |
| normals | IMAGE, optional | Normal maps of the same pictures from a normal model, camera space, as usual colours. Pixels where they disagree with the depth are dropped. | Without them a smoothed surface is the second opinion. |
| normal_test | on / off (on) | Also run the second test, normals against depth. | — |
| images | IMAGE, optional | The pictures, if their size differs from the depth. | — |
| **outputs** | da3_geometry, keep, report | The cleaned geometry, the pixels that were kept, and how many went. | — |

---------------------

#### Geometry to Splat

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="ZLD original" src="https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

One flat splat per few pixels, facing the way the surface does. Splats from different views that land on the same spot are merged. <!--zld-tags-->Added in pack 1.7.0.<!--/zld-tags-->

**Example workflow:** [splat-tools.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/splat-tools.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| images | IMAGE | The pictures or frames. | — |
| da3_geometry | DA3_GEOMETRY | Depth and cameras of the same pictures: Depth Anything 3 in multi-view mode, or GenMap. Pass it through Geometry Fence first. | — |
| stride | 1–32 (2) | One splat for every stride x stride pixels. | 1 = finest and heaviest. |
| merge | 0–10 (1) | Where pictures overlap, keep one splat per small cube, the finest. Size of the cube in splat widths. | 0 = keep all. |
| mask | MASK, optional | Only build splats where this is white (one mask per picture, or one for all). | — |
| size | 0.1–5 (1) | Size of the splats. | Larger closes gaps, smaller is sharper. |
| mono_fov | 10–150 (60) | Horizontal field of view if the geometry has no cameras. | — |
| **outputs** | splat, report | The splats, and a summary. | — |

---------------------

#### Splat Color Solve

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

The solver from [VCSplat](https://arxiv.org/abs/2612.38456): with shapes fixed, the best colours are a plain least-squares problem. It can also solve view-dependent colour, and several phases of a moving scene in one go. <!--zld-tags-->Added in pack 1.7.0.<!--/zld-tags-->

**Example workflow:** [splat-tools.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/splat-tools.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| splat | SPLAT | Splats in the space of the geometry's cameras. | — |
| images | IMAGE | The pictures or frames. | — |
| da3_geometry | DA3_GEOMETRY | Cameras of the pictures. | — |
| keep_old_colors | 0.0001–100 (0.1) | Pull toward the colours the splats have now. | Paper: 0.1. Higher is safer with few pictures, lower follows the pictures more closely. |
| view_dependence | 0–3 (0) | 0 = one colour per splat, what most viewers and ComfyUI's Render Splat show. | 1 to 3 = colours that change with the viewing angle (paper: 3); shown by Splat Render and by viewers with spherical harmonics. Needs many pictures. |
| steps | 1–500 (16) | Solver steps. | Paper: 16. |
| mask | MASK, optional | Only learn from white areas, e.g. without moving people. | — |
| phases | 1–256 (1) | More than 1: the pictures are split into this many equal parts in time and each gets its own colours on the same splats, for changing light. The output is then a batch of splats, one per part. | — |
| blend | as in 3DGS / linear light (Render Splat) (as in 3DGS) | How the viewer mixes splats. as in 3DGS: Splat Render and most viewers. linear light: ComfyUI's own Render Splat; works with view_dependence 0. | — |
| solve_size | 64–4096 (640) | Longest side of the pictures while solving. | Larger is sharper and needs more memory. |
| mono_fov | 10–150 (60) | Horizontal field of view if the geometry has no cameras. | — |
| **outputs** | splat, report | The splats with new colours, and the error before and after. | — |

---------------------

#### Splat Detail Layer

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

After [Painter's GS](https://arxiv.org/abs/2612.37777). Splats in front hide splats behind them, so small fixes get lost. This layer is drawn on its own and added to the picture, and may also darken it. The paper trains the layer; here it is solved. <!--zld-tags-->Added in pack 1.7.0.<!--/zld-tags-->

**Example workflow:** [splat-tools.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/splat-tools.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| splat | SPLAT | The base splats, best after Splat Color Solve. | — |
| images | IMAGE | The pictures or frames. | — |
| da3_geometry | DA3_GEOMETRY | Cameras of the pictures. | — |
| count | 100–2000000 (40000) | Splats in the detail layer. | — |
| edges | 0–50 (0) | Prefer edges in the pictures and use finer splats there (idea from SPAR-GS, which uses 7 with object outlines). | 0 = place by error alone (Painter's GS). |
| children | 1–16 (4) | Detail splats that share the place of one base splat. | — |
| view_dependence | 0–3 (1) | Lets highlights and reflections move with the camera. Use 0 with few pictures. | — |
| restraint | 0.0001–100 (0.1) | Higher keeps the correction small and safer from new angles. | — |
| mask | MASK, optional | Pixels to use, from Geometry Fence. | — |
| solve_size | 64–4096 (960) | Longest side of the pictures while solving. The layer can't be finer than this. | — |
| mono_fov | 10–150 (60) | Horizontal field of view if the geometry has no cameras. | — |
| **outputs** | detail_layer, report | The extra layer for Splat Render, and the error before and after. | — |

---------------------

#### Splat Render

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="ZLD original" src="https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

Renders from the cameras of a geometry, or along a SurfShot path. Reads view-dependent colour, the detail layer and a batch of phases. <!--zld-tags-->Added in pack 1.7.0.<!--/zld-tags-->

**Example workflow:** [splat-tools.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/splat-tools.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| splat | SPLAT | The splats to draw. | — |
| da3_geometry | DA3_GEOMETRY | Cameras the splats were made with. | — |
| width | 16–8192 (832) | Width in pixels. | — |
| height | 16–8192 (480) | Height in pixels. | — |
| background | 0–1 (0) | Grey level where there are no splats. | — |
| detail_layer | SPLAT_LAYER, optional | From Splat Detail Layer. | — |
| path | SURFSHOT_PATH, optional | A new camera move starting at the first camera: SurfShot Camera Path or Box World Planner. | Without it the pictures' own cameras are used. |
| frames | 1–100000 (81) | Length of the new move. Not used without a path. | — |
| mono_fov | 10–150 (60) | Horizontal field of view if the geometry has no cameras. | — |
| **outputs** | images, coverage, depth, views | The pictures, where splats cover them, the depth, and the views for Splat Photo Detail. | — |

---------------------

#### Splat Photo Detail

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

After the last step of [GoForward](https://arxiv.org/abs/2612.38685). The nearest photos are moved into the new view and mixed in where their depth and colour agree with the splats. <!--zld-tags-->Added in pack 1.7.0.<!--/zld-tags-->

**Example workflow:** [splat-tools.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/splat-tools.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| views | SPLAT_VIEWS | From Splat Render. | — |
| photos | IMAGE | The pictures the splats were made from, at full size. | — |
| da3_geometry | DA3_GEOMETRY | Cameras of the photos. | — |
| nearest | 1–8 (2) | Photos used per view, closest first. Two are needed to notice that something moved. | — |
| color_tolerance | 0–1 (0.1) | How much the photos may differ on a spot and still count as showing the same still thing. Not given in the paper. | — |
| depth_tolerance | 0–1 (0.05) | How far apart the surfaces may be, as a share of the distance. | Paper: 5% plus one metre, for streets. |
| strength | 0–1 (1) | How much of the photo detail is mixed in. | 0 = none. |
| use_single_photo | on / off (off) | Also use spots only one photo saw. Sharper, but nothing checks for movement. | — |
| mono_fov | 10–150 (60) | Horizontal field of view if the geometry has no cameras. | — |
| **outputs** | images, from_photos | The pictures with photo detail, and how much came from the photos. | — |

---------------------

### Pick Anchor Views

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/utils`. Picks the few pictures that together show a place best, after [ZPressor++](https://arxiv.org/abs/2612.38455). It starts with the most typical view and then keeps adding the one least like those it already has. With `count` 0 it also decides how many are worth keeping. Use it to cut a long clip down to reference pictures, or to feed fewer views to a slow multi-view model. <!--zld-tags-->Added in pack 1.7.0.<!--/zld-tags-->

<img src="../diagrams/pick-anchor-views.svg" alt="Pick Anchor Views wiring diagram" width="100%">

**Example workflow:** [pick-anchor-views.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/pick-anchor-views.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| images | IMAGE | Many views or video frames of one place. | — |
| count | 0–1000 (0) | How many to keep. | 0 = decide by how different the views are. |
| max_count | 1–1000 (10) | Upper limit when count is 0. | Paper: 10. |
| clip_vision | CLIP_VISION, optional | Compare what the views show by CLIP vision features, closer to the paper. | Without it, by coarse colour and edges. |
| richness | 0–20 (0) | Views kept per effective view when count is 0. | 0 = the paper's value: 2.5 with CLIP vision, 4 without. |
| **outputs** | images, indices, count, report | The kept views, their numbers, how many there are, and which views each one stands for. | — |

---------------------

### Drift Report and Drift Correct

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"><!--/zld-tags-->

`ZLD/utils`. Videos made clip by clip slowly change: colours slide, blacks get crushed, texture sharpens or blurs. These nodes measure that, stop the run before a bad clip becomes the start of the next one, and take the step out of a join. The idea comes from [ComfyUI-VideoFlow-Guard](https://github.com/kageya982955/ComfyUI-VideoFlow-Guard).

They compare the frames that two clips share, so a pan into a dark corner isn't mistaken for drift. They also fit a line over all clips, because a small slide in every clip passes each single check. The limits are starting points, not published values.

<img src="../diagrams/drift-guard.svg" alt="Drift Report and Drift Correct wiring diagram" width="100%">

**Example workflow:** [drift-guard.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/drift-guard.json)

---------------------

#### Drift Report

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

Give it the joined video with `clip_frames`, or one new clip with the clip before it in `previous`. <!--zld-tags-->Added in pack 1.7.0.<!--/zld-tags-->

**Example workflow:** [drift-guard.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/drift-guard.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| images | IMAGE | The joined video, or one new clip with the clip before it in previous. | — |
| clip_frames | 0–100000 (0) | Frames per clip, to find the joins. | 0 = one clip. |
| overlap | 0–1000 (0) | How many frames at the start of a clip repeat the end of the clip before. Repeated frames show the same thing, so any difference is drift; without them the two sides of the join are compared. | — |
| limit | 0.1–100 (3) | Colour or brightness change (CIE Lab units) at a join that counts as drift. Around 2 is just visible side by side. | Lower = stricter. |
| texture_limit | 1–1000 (25) | Change of fine texture at a join, in percent, that counts as drift (sharpening or blurring). | — |
| slope_limit | 0.05–100 (1) | Slow slide per clip over the whole video that counts as drift, in Lab units. Catches small steps that add up. | — |
| stop | on / off (off) | When drift is found, stop everything that hangs on the images output, so the next clip isn't built on a bad one. | — |
| previous | IMAGE, optional | The clip before, when images holds only the new clip. | — |
| mask | MASK, optional | Measure only here, e.g. on the background or a face. | — |
| ignore | text (empty), optional | Frames to leave out, e.g. 120-140 for a planned light change. | — |
| **outputs** | images, graph, report, measurements, drift | The images unchanged, a graph over time, the findings in words, the measurements as JSON, and whether drift was found. | — |

---------------------

#### Drift Correct

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

Uses one fixed curve for a clip, never a new match per frame, so it can't flicker. If the clip also has to meet footage at its end, it slides from one curve to the other. <!--zld-tags-->Added in pack 1.7.0.<!--/zld-tags-->

**Example workflow:** [drift-guard.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/drift-guard.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| images | IMAGE | The clip to correct. | — |
| overlap | 0–1000 (1) | How many frames it shares with the end of previous (and the start of following). | 0 = they only touch. |
| strength | 0–1 (1) | 1 = meet the other clip fully, 0 = off. | — |
| max_change | 0–100 (10) | Most that any brightness or colour level may be moved, in Lab units. Keeps a wrong match from doing harm. | — |
| let_go | 0–100000 (0) | Fade the correction out over this many frames. | 0 = keep it for the whole clip. Use it when the light is meant to change. |
| previous | IMAGE, optional | The clip before; this clip's start is matched to its end. | — |
| following | IMAGE, optional | Footage that comes after; this clip's end is matched to its start. | — |
| mask | MASK, optional | Measure only here. The correction still covers the whole picture. | — |
| **outputs** | images, report | The corrected clip, and what was changed. | — |

---------------------

### Seamless Latent Upscale (LTX-2)

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/latent`. Runs LTX-2's own latent upscaler so that a looping video still loops and a 360 degree video still closes, after [OmniEnv360](https://arxiv.org/abs/2612.44450). Wrapping alone would change the statistics inside the upscaler and shift the colours; here every normalisation layer keeps the values of the ordinary run. The result can't close better than the latent you put in. Tested on tiny random models, not yet on real checkpoints. <!--zld-tags-->Added in pack 1.7.0.<!--/zld-tags-->

<img src="../diagrams/seamless-latent-upscale.svg" alt="Seamless Latent Upscale (LTX-2) wiring diagram" width="100%">

**Example workflow:** [seamless-latent-upscale.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/seamless-latent-upscale.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| samples | LATENT | An LTX-2.x video latent. A joint latent works too; only its video is enlarged. | — |
| upscale_model | LATENT_UPSCALE_MODEL | LTX-2's spatial latent upscaler. | — |
| vae | VAE | The LTX-2 video VAE. | — |
| wrap_time | on / off (on) | The last frame leads into the first (a looping video). | — |
| wrap_width | on / off (on) | The right edge continues at the left (a 360 degree panorama or a tiling texture). | — |
| **outputs** | LATENT | The latent at twice the width and height. | — |

---------------------

### Align Depth Views (TerraAlign)

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/utils`. Depth maps of several views never agree exactly on where a wall is, so a scene built from them has double surfaces. This node bends each depth map gently until matching points meet in space, after [TerraWeld](https://arxiv.org/abs/2612.42213). The cameras stay as they are. Put it between Depth Anything 3 (multi-view mode) or [GenMap Geometry](#genmap-geometry-surfshot) and [Geometry to Splat](#geometry-to-splat). <!--zld-tags-->Added in pack 1.7.0.<!--/zld-tags-->

The report gives the error before and after, measured on matches the fit has not seen. TerraWeld's other two parts, a network that predicts splats and one that repairs renders, are trained and not public, so they are not included. The matches come from optical flow or a built-in patch matcher instead of the paper's RoMa v2.

<img src="../diagrams/align-depth-views.svg" alt="Align Depth Views (TerraAlign) wiring diagram" width="100%">

**Example workflow:** [align-depth-views.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/align-depth-views.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| da3_geometry | DA3_GEOMETRY | Depth and cameras of two or more overlapping views: Depth Anything 3 in multi-view mode, or GenMap Geometry. | — |
| images | IMAGE | The same views. | — |
| grid | 4–256 (64) | How fine the correction is: cells along the longer side. | Higher follows small errors, and noise too. |
| steps | 10–5000 (300) | Fitting steps. | More = closer agreement; it levels off. |
| strength | 0–1 (1) | How much of the correction is applied. | — |
| neighbours | 1–32 (4) | How many other views each view is matched with. | More = steadier, slower. |
| optical_flow | OPTICAL_FLOW, optional | ComfyUI's optical flow model (RAFT). Finds matches where plain patch matching fails. | Without it, a built-in patch matcher is used. |
| seed | 0–4294967295 (0) | Which matches are held back to measure the result. | — |
| **outputs** | da3_geometry, report | The aligned geometry, and the error before and after on matches that were held back. | — |

---------------------

### Object sound: one track per object

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"><!--/zld-tags-->

`ZLD/conditioning`, `ZLD/sampling/guiders`, `ZLD/utils`. LTX-2 makes one sound track for the whole picture. After [OmniEnv360](https://arxiv.org/abs/2612.44450), these nodes give every object its own track in the same run, in time with what it does, and place it around the listener. The picture and the ordinary sound stay exactly as they were.

1. Add one **Object Sound** for each source: a sentence, and a mask of where it is, for example from SAM 3 on a first version of the video with the same seed. Add one of kind *background* for everything else.
2. **Object Sound Guider** replaces your guider.
3. **Object Sound Mix** decodes the tracks into a stereo mix, a 4-channel ambisonic mix for 360 degree players, and dry tracks for your own mix.

Only the sound half of the model runs again for each object, so a track costs much less than a full run. The paper finds the objects by itself from the prompt; here you give the masks, which also lets sounds follow moving objects. Tested on tiny random models, not yet on real checkpoints.

<img src="../diagrams/object-sound.svg" alt="Object sound: one track per object wiring diagram" width="100%">

**Example workflow:** [object-sound.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/object-sound.json)

---------------------

#### Object Sound

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

Describe only this object's sound in the sentence. <!--zld-tags-->Added in pack 1.7.0.<!--/zld-tags-->

**Example workflow:** [object-sound.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/object-sound.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| positive | CONDITIONING | One sentence with only this object's sound, e.g. 'a dog barking twice, close, dry'. Encode it like the main prompt, including LTXV Conditioning. | — |
| name | text (dog) | For the report. | — |
| kind | object / background (object) | object: hears what its mask covers and is placed there. background: hears what no object covers and comes from all around. | — |
| level_db | -60–24 (0) | Loudness in the mix. | — |
| yaw | -180–180 (0) | Direction when there is no mask: degrees to the right. | — |
| pitch | -90–90 (0) | Direction when there is no mask: degrees up. | — |
| mask | MASK, optional | Where the object is, one frame or a video, e.g. from SAM 3. | Without it the track hears the whole picture. |
| objects | OBJECT_SOUNDS, optional | Other objects, to use several. | — |
| **outputs** | objects | The objects so far. | — |

---------------------

#### Object Sound Guider

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

Works in two-stage workflows too: connect the first stage's result to `previous` in the second. <!--zld-tags-->Added in pack 1.7.0.<!--/zld-tags-->

**Example workflow:** [object-sound.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/object-sound.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| model | MODEL | An LTX-2.x audio-video model. | — |
| positive | CONDITIONING | The prompt for the whole scene. | — |
| objects | OBJECT_SOUNDS | From Object Sound. Each adds a sound track, not a full model call. | — |
| video_cfg | 0–30 (3) | Guidance of the picture. | 1 for distilled models. |
| audio_cfg | 0–30 (7) | Guidance of the ordinary sound track. | 1 for distilled models. |
| object_cfg | 0–30 (7) | Guidance of the object tracks. | Higher = closer to the sentence, less room and nuance. 1 for distilled models. |
| mask_bias | 0–4 (1) | How much more a track listens to the middle of a soft mask than to its edge. | 0 = the same everywhere above 0.1. |
| negative | CONDITIONING, optional | Not needed when all three cfg values are 1. | — |
| previous | LATENT, optional | Second stage: the latent that the first stage's sampler returned, so that every track continues from its own result. | — |
| **outputs** | GUIDER | For SamplerCustomAdvanced. | — |

---------------------

#### Object Sound Mix

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

Reads the sampler's output directly. The first two parts of that latent are the ordinary video and sound; LTXV Separate AV Latent still works on it. <!--zld-tags-->Added in pack 1.7.0.<!--/zld-tags-->

**Example workflow:** [object-sound.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/object-sound.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| samples | LATENT | The output of the sampler that used Object Sound Guider. | — |
| audio_vae | VAE | The LTX-2 audio VAE. | — |
| objects | OBJECT_SOUNDS | The same objects as in the guider. | — |
| view | 360 panorama / flat picture (flat picture) | How a place in the mask becomes a direction. | 360 panorama: the picture wraps around the listener. flat picture: it is a window in front. |
| field_of_view | 10–170 (90) | flat picture: how many degrees the width covers. Wider = sounds spread further left and right. | — |
| follow | on / off (on) | Sounds move with their masks. | Off = one fixed place per object, calmer when masks flicker. |
| **outputs** | stereo, ambisonic, tracks, report | The stereo mix, the 4-channel mix, the dry tracks as a batch, and where every object was placed. | — |

---------------------

#### Save Ambisonic WAV

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

The file has the channels W, Y, Z, X (AmbiX), which players for 360 degree video and most audio workstations read. <!--zld-tags-->Added in pack 1.7.0.<!--/zld-tags-->

**Example workflow:** [object-sound.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/object-sound.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| audio | AUDIO | The ambisonic output of Object Sound Mix. Any number of channels is written as it is. | — |
| filename_prefix | text (audio/ambisonic) | Place and name in the output folder. | — |
| **outputs** |  | None. The file is written to the output folder. | — |

---------------------

### PixelWorld: a video written as a program

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"><!--/zld-tags-->

`ZLD/utils`. A language model writes a Python program that draws the video itself, pixel by pixel, from the first frame. No diffusion model and no 3D engine take part. [PixelWorld](https://arxiv.org/abs/2612.47147) ([samples](https://github.com/Sphere-AI-Lab/PixelWorld)) reports that the best language models score higher this way on tests of falls, bounces, slides and collisions than video models do.

1. **PixelWorld Workspace** writes a folder with the picture, the prompt, the rules and a small helper file, and gives you the text for the agent.
2. Give that text to a coding agent that can run Python, such as Claude Code. It works in the folder.
3. **PixelWorld Video** checks the result and loads it. If something is wrong, paste the report back to the agent. The paper takes the first version that passes: more rounds cost more and gained less than 1%.

The result looks drawn more than filmed. To make it look real, use it as the motion draft of a video model, for example with [CaP Edit Latent](editing-composition-and-conditioning.md#cap-edit-latent--cap-edit-sampler--cap-composite) or as a control video.

**These nodes never run the program.** A program inside a shared workflow could do anything on your computer. Let the agent run it in its own sandbox. The authors' full framework isn't public yet; the rules here follow the example printed in the paper.

<img src="../diagrams/pixelworld.svg" alt="PixelWorld: a video written as a program wiring diagram" width="100%">

**Example workflow:** [pixelworld.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/pixelworld.json)

---------------------

#### PixelWorld Workspace

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

The folder is `output/zld_pixelworld/<name>`. Running it again with the same inputs keeps a finished video; with other inputs the old video no longer counts. <!--zld-tags-->Added in pack 1.7.1.<!--/zld-tags-->

**Example workflow:** [pixelworld.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/pixelworld.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| name | text (job) | Folder name: output/zld_pixelworld/<name>. Use the same name in PixelWorld Video. | — |
| prompt | text (Fixed camera, one continuous shot in real time. The ball rolls off the edge of the table, falls to the floor and bounces three times.) | What happens in the video. Name the camera, the objects and the event. | — |
| frames | 2–10000 (121) | Frames to make. With a source video its own count is used. Pick a count your video model accepts if you want to refine the result with it. | — |
| fps | 1–240 (24) | Frames per second. It sets the speed of falls and bounces. | — |
| width | 16–8192 (1280) | Only used without a picture; otherwise the picture's size counts. | — |
| height | 16–8192 (720) | Only used without a picture. | — |
| lock_first_frame | on / off (on) | Frame 0 must be identical to the given picture, pixel for pixel (the paper's rule). Switch off when an edit changes the very first frame too. | — |
| first_frame | IMAGE, optional | The picture the video starts from. | — |
| source_video | IMAGE, optional | A video to change, for example to make an object heavier or a surface slippery. | — |
| **outputs** | name, instructions | The name for PixelWorld Video, and the text for the agent. | — |

---------------------

#### PixelWorld Video

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

Checks the number and size of the frames, that something moves, and that frame 0 is the given picture, pixel for pixel. <!--zld-tags-->Added in pack 1.7.1.<!--/zld-tags-->

**Example workflow:** [pixelworld.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/pixelworld.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| name | text (job) | The name used in PixelWorld Workspace. | — |
| on_problem | stop with the report / pass the first frame on (stop with the report) | What to do while there is no valid video. The report says what the agent has to fix. | — |
| **outputs** | frames, fps, report, valid | The video, its frame rate, what is wrong with it if anything, and whether it passed. | — |
