# ZLD NODES FOR COMFYUI

Guiders, samplers and helpers for LTX-2 and MiniMax H3 video generation, plus a MOSS-Image + FLUX.2 Klein detailer for images. Every node below comes with a wiring diagram and a parameter reference. Each reference says what the setting controls and what to expect when you raise it, lower it, or switch it on or off.

**Diagram key:** coloured wires follow ComfyUI's type colours (MODEL purple, CONDITIONING orange, LATENT pink, VAE red, IMAGE blue, MASK green, GUIDER teal, SAMPLER violet, SIGMAS slate, AUDIO cyan, ZLD_REFERENCE indigo). The ZLD node is the one with the green header. Dashed boxes, dashed wires and grey italic sockets are optional. Values shown in the node are the defaults. The diagrams follow your GitHub light or dark theme.

## Contents

- Guiders: [EMAG Guider](#emag-guider) · [EMAG + SyncCFG Hybrid Guider](#emag--synccfg-hybrid-guider) · [TrajCFG Guider](#trajcfg-guider) · [MotionCFG Guider](#motioncfg-guider) · [LTX-2 Scheduled Enhance-A-Video](#ltx-2-scheduled-enhance-a-video) · [Frequency-Decomposed Temporal Guidance](#frequency-decomposed-temporal-guidance)
- Samplers: [SA-RF-Solver Sampler](#sa-rf-solver-sampler) · [RF-Solver Sampler](#rf-solver-sampler)
- LTX-2 utility: [LTXV Img2Vid Inplace (No Crop)](#ltxv-img2vid-inplace-no-crop)
- MiniMax H3: [H3 Dual-Clock SA-RF-Solver](#h3-dual-clock-sa-rf-solver) · [H3 Freq-Decomp Temporal Guidance](#h3-freq-decomp-temporal-guidance) · [H3 Scheduled Enhance-A-Video](#h3-scheduled-enhance-a-video) · [H3 Architecture Info](#h3-architecture-info) · [H3 Split Detail Sampler](#h3-split-detail-sampler-sam3-face) · [H3 Encode To Template](#h3-encode-to-template-v2v-init)
- MOSS-Image + FLUX.2 Klein: [Reference Loader (SAM3)](#reference-loader-sam3) · [MOSS Split Detail Sampler](#moss-split-detail-sampler-moss--klein)
- Diagnostics: [Trajectory Probe](#trajectory-probe)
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
| guidance_mode | combined / segmented (SGG) (combined) | How CFG and EMAG are combined. | **combined** is the behaviour above: CFG and EMAG together on every EMAG step. **segmented (SGG)** follows Weak-to-Strong Segmented Guidance: plain CFG for the first `sgg_switch_percent` of the steps, then EMAG alone against the clean conditional prediction (`v(c) + (w_e − 1)·(v(c) − v_EMA(c))` with `paper_formula` on). CFG is good at pulling the sample onto the prompt at high noise, and the EMA "weak model" refines detail at low noise. It costs 2 model calls per step throughout, against 3 for combined. In segmented mode `start_percent`, `end_percent`, `fix_schedule` and `clean_uncond` are ignored. |
| sgg_switch_percent | 0–1 (0.5) | Segmented mode only: the fraction of steps, from the start, that run as plain CFG before switching to EMAG. | Higher keeps CFG longer: stronger prompt adherence and composition, less EMAG detail. Lower hands over to EMAG sooner: more refined texture and aesthetics, weaker prompt pull. 1.0 is plain CFG, 0.0 is EMAG only. The paper used 0.43 on SD3.5, 0.57 on SD3 and 0.5 on Wan2.1. |

Setting `paper_formula`, `fix_schedule` and `clean_uncond` all on, with `emag_scale` 1.5 and `ema_decay` 0.988, is the closest match to the official release that the hook-based approach allows.

**Segmented mode details.** During the CFG segment the conditional pass still runs with the EMA hooks attached in observe-only mode. They update the moving average without changing the output, so the EMA is already warm when the EMAG segment starts. With `paper_formula` on, `emag_scale` is the paper's w for the weak-model term (SGG used 3.0 for its skip-layer weak model). With it off, the legacy scale is one unit stronger, as above. At `cfg` 1 the CFG segment is a single conditional pass. Based on [SGG](https://arxiv.org/abs/2603.20584) (Wang et al., 2026, [code](https://github.com/851695e35/SGG)), which used skip-layer guidance as the weak model. Using EMAG's EMA attention as the weak model is this pack's substitution.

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

## TrajCFG Guider

`ZLD/sampling/guiders`. A drop-in replacement for CFGGuider that gives every latent site its own CFG scale. Each site is one channel vector of the latent: one position in one frame for video, one time step for audio. At each step it compares the guided velocity from the last two steps at every site. Where the direction kept turning, the sampler is still revising that region, so the site gets more guidance. Where the direction is steady, it gets less. No extra model calls: it reuses the cond and uncond predictions CFG already makes.

Based on [TrajCFG](https://arxiv.org/abs/2610.14153) (Liu et al., Kling team, 2026). The official code is at [jyliu-98/TrajCFG](https://github.com/jyliu-98/TrajCFG). Following the official LTX-2.3 script, video and audio keep separate histories in AV latents (LTX-2, H3).

<img src="docs/diagrams/trajcfg-guider.svg" alt="TrajCFG Guider wiring diagram" width="100%">

| Parameter | Range (default) | What it controls | Raising / lowering |
|---|---|---|---|
| model, positive, negative | inputs | As for CFGGuider. | — |
| cfg | 0–100 (5.0) | Base scale (s_base). Used on the first two steps, which seed the velocity history, and on any step before `start_step`. | As for ordinary CFG. Set it near the middle of `min_scale`–`max_scale` so the opening steps match what follows. |
| min_scale | 0–100 (4.0) | Scale for sites whose velocity direction is steady (s_min). | Lower lets settled regions (often background) run with less guidance: more natural texture and less saturation there, but looser prompt following. Raising it toward `max_scale` makes the node behave more like plain CFG. |
| max_scale | 0–100 (9.0) | Scale for sites whose direction is still turning (s_max). | Higher pushes harder where the sample is unsettled (usually moving subjects, hands, faces): better adherence and structure there, then burn-in and oversaturated patches. Lower is gentler. With `min_scale` = `max_scale` = `cfg` the node is exactly CFG. |
| rho_lo | −1–0.999 (0.90) | Cosine similarity at which a site reaches `max_scale`. Between 1 and this value the scale rises linearly. | Higher (0.95) makes small direction changes reach full scale, so more of the frame gets strong guidance. Lower (0.8) reserves `max_scale` for sites that really swing. The paper used 0.90 on LTX-2.3 and Wan2.2-14B, and 0.95 on most other models. |
| stride2_weight | 0–1 (0.2) | Weight of the longer-span feedback, which compares the velocity two steps back after normalising for the interval. | Higher smooths the scale map over time and reacts more slowly. 0 uses adjacent-step feedback only. The paper's 0.2 beat both extremes in its ablation. |
| start_step | 2–1000 (2) | First step that uses the adaptive scales. | Raise it to keep more of the opening composition steps on plain `cfg`. |
| log_every | 0–1000 (1) | Prints the mean, min and max scale per modality every N steps. | Logging only. 0 is quiet. |

Settings from the paper (cfg / min / max / rho_lo): LTX-2.3 5.0 / 4.0 / 9.0 / 0.90 at 30 steps · Ovi 3.5 / 3.5 / 10.0 / 0.95 · Wan2.2-14B T2V 3.5 / 1.0 / 10.0 / 0.90 · Qwen-Image 5.0 / 4.0 / 9.0 / 0.95. The official LTX-2.3 script guides only the first stage and runs the upscaled second stage without guidance. History is recorded once per sampler step, so Heun-type and RF-Solver-2 samplers get the same feedback as Euler. Post-CFG model patches such as CFGZeroStar and PAG still run after the token-wise mix. Patches that replace the CFG formula itself (`sampler_cfg_function`, for example RescaleCFG) are bypassed, because the token-wise mix takes their place.

---------------------

## MotionCFG Guider

`ZLD/sampling/guiders`. Makes motion bigger and more decisive. For the first part of the schedule it guides away from a copy of the positive prompt whose motion words ("jumps", "spins", "pours") have had noise added to their embeddings. That negative is identical to the prompt except that the action is blurred, so the push sharpens exactly the motion. The rest of the run is ordinary CFG. Same cost as CFG: 2 model calls per step.

Based on [MotionCFG](https://arxiv.org/abs/2603.14073) (Kim, Um and Ye, NeurIPS 2026). The paper's code is not released yet. The noise is added to the final text embeddings the DiT attends to, which is the paper's choice. On LTX-2 that is after the embeddings connector, on H3 after the token refiner, and on Wan, SD3 and Flux the T5 states.

<img src="docs/diagrams/motioncfg-guider.svg" alt="MotionCFG Guider wiring diagram" width="100%">

**MotionCFG Text Encode** (`ZLD/conditioning`) replaces CLIPTextEncode for the positive prompt. It tokenises the prompt with the real tokenizer, finds the token rows of the motion words, and stores them on the conditioning. The `motion_tokens` output says which words and how many rows were found.

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| clip, text | inputs | Text encoder and the positive prompt, as for CLIPTextEncode. | — |
| motion_words | text ("") | Comma-separated action words to sharpen. A stem also matches its forms: `jump` finds "jumps" and "jumping". | Name the actions you want to see more of. Words that are not actions (nouns, colours) also work, and the paper notes this can sharpen other attributes such as object count. |
| auto_detect | on/off (on) | When `motion_words` is empty, picks words from a built-in list of common action verbs and from -ing words. | A rough stand-in for the paper's LLM step: it can miss unusual verbs and catch nouns ending in -ing. Off with no words gives plain CFG. |

**MotionCFG Guider** parameters:

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| model, positive, negative | inputs | `positive` must come from MotionCFG Text Encode. `negative` is a normal negative prompt, used after the motion window. | Without motion rows the guider warns once and runs plain CFG. |
| cfg | 0–100 (5.0) | Ordinary CFG scale for the steps after the motion window (w_std). | As for ordinary CFG. |
| motion_scale | 0–30 (6.0) | Strength of the push away from the motion-noised prompt (w in Eq. 4, anchored on the positive). | Higher gives larger, faster and more committed motion. Too high gives jerky or exaggerated movement and can bend shapes. 0 turns the node into plain CFG. The paper used 6.0. |
| motion_ratio | 0–1 (0.15) | Fraction of the steps, from the start, that use motion guidance (τ). | Motion layout is set in the earliest steps, which is why the window is short. Higher (0.3+) adds more energy but the paper saw artifacts when it ran too long. Lower is subtler. The paper used 0.1–0.2. |
| noise_sigma | 0–5 (0.3) | Size of the noise added to the motion-word embeddings (σ_c). | Higher blurs the action more, so the negative is weaker and the push is stronger and coarser. Lower is a finer, gentler push. The paper used 0.1–0.5. |
| noise_mode | relative / absolute (relative) | relative: `noise_sigma` times the RMS of the selected embeddings. absolute: `noise_sigma` as is. | Keep relative on LTX-2 (Gemma) and H3 (Qwen), whose embedding scales differ from T5. absolute matches the paper's units on T5 models (Wan, CogVideoX). |
| token_rows | text ("") | Extra embedding row indices to perturb, for example `12, 13`. | For manual control when word matching misses something. |
| seed_offset | 0+ (0) | Changes the perturbation noise without changing the sampler seed. | A different offset gives a slightly different motion take on the same seed. |

The noise is drawn fresh each step from the sampler seed, so renders are reproducible. H3 runs at batch 1, so there the guider makes its two passes one after the other. On LTX-2 they are batched.

---------------------

## Trajectory Probe

`ZLD/utils`. A diagnostic that records, at every step, where the sampler is still changing its mind. It wraps any guider, adds no model calls and does not change the render. It records three maps per step at latent resolution:

- **x0_drift** is how far the predicted clean image moved since the previous step.
- **velocity_angle** is how much the guided velocity turned since the previous step. It is the signal TrajCFG feeds back into its scale.
- **cfg_gap** is how far the cond and uncond predictions are apart, which is how hard the prompt is still pulling. It is only recorded for guiders that run ComfyUI's post-CFG hooks: CFGGuider, TrajCFG and MotionCFG. EMAG and EMASync don't run them.

The question it answers: do these maps line up with where artifacts appear in the decoded video? If they do, they are a free error signal that future guiders can use to decide where to spend guidance, noise and steps.

<img src="docs/diagrams/trajectory-probe.svg" alt="Trajectory Probe wiring diagram" width="100%">

**Trajectory Probe** takes a GUIDER and returns the wrapped GUIDER plus a `probe` handle. Feed the wrapped guider to the sampler. **Trajectory Probe View** turns the recordings into images. It waits for `samples`, so it runs after sampling.

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| probe, samples | inputs | The probe handle and the sampler output. `samples` is only used so that the view runs after the sampler. | — |
| images | optional input | Decoded frames. With them the heatmap is drawn over the video. Each pixel frame takes the map of the latent frame it falls in, spread evenly over the clip, so the first frame is exact and the rest are matched to about one latent frame. | Without them the output is the bare heatmap at latent resolution, enlarged by `upscale`. |
| metric | x0_drift / velocity_angle / cfg_gap (x0_drift) | Which map to show. | — |
| aggregate | mean_normalized / mean / max / single_step (mean_normalized) | How steps are combined. mean_normalized divides each step's map by its own mean before averaging, so late steps count as much as early ones. | mean and max are raw, so the large early revisions dominate. Use single_step to see one step. |
| step | 0–1000 (5) | Which step to show with `single_step`. | — |
| skip_first | 0–1000 (1) | Recorded steps left out of the aggregate. | The first steps revise the whole frame and swamp the map. Raise it to look only at the refinement phase. |
| clip_percentile | 0.5–1 (0.99) | The value that maps to full colour. | Lower saturates more of the frame and shows broad structure. Higher keeps only the hottest spots bright. |
| overlay_alpha | 0–1 (0.55) | Heatmap opacity over the frames. | — |
| upscale | 1–32 (8) | Nearest-neighbour enlargement when no images are given. | — |

The `report` output (also printed to the console) lists, per step and per stream (video, audio), the mean and 95th-percentile drift and the mean turning angle. It also gives the spatial correlation between each pair of signals, averaged over steps. A high correlation between x0_drift and velocity_angle means they carry the same information. A low correlation between either of them and cfg_gap means the prompt is pulling in different places from where the sampler is unsettled.

---------------------

## LTX-2 Scheduled Enhance-A-Video

`ZLD/sampling/guiders`. Enhance-A-Video with a per-step enhance weight τ, for LTX-2 and LTX-2 AV. A high τ early on strengthens cross-frame attention for steadier motion and identity. Tapering it later lets fine detail come back.

<img src="docs/diagrams/ltx2-scheduled-eav.svg" alt="LTX-2 Scheduled Enhance-A-Video wiring diagram" width="100%">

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

### H3 Scheduled Enhance-A-Video

`ZLD/sampling/guiders`. The same scheduled Enhance-A-Video for MiniMax H3. H3 runs one joint attention over packed text, audio and video rows, so this node reads the model's packed layout and works on the target video rows only. It measures the cross-frame factor on those rows and scales only their attention output. Text, audio, reference-image and keyframe rows are not touched, and the token refiner is skipped.

<img src="docs/diagrams/h3-scheduled-eav.svg" alt="H3 Scheduled Enhance-A-Video wiring diagram" width="100%">

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| schedule | comma list (`3.0, 2.5, 2.0, 1.5, 1.0, 0.8, 0.6, 0.5`) | τ for each sampling step, stretched over the real step count if it differs. | As for the LTX-2 node. H3 is already temporally steady, so start lower (for example `2.0, 1.5, 1.0, 0.5`) and raise it if you still see flicker. |
| expected_steps | 1–1000 (8) | How many values `schedule` must contain. | A mismatch stops the run with an error. |
| mode | enhance / temperature (enhance) | enhance: the Enhance-A-Video cross-frame factor. temperature: experimental, multiplies the video query logits by τ. | Keep enhance. In temperature mode use values between about 0.8 and 1.2. |
| print_schedule | on/off (on) | Prints τ and the factor for each step. | Logging only. |

It applies to all 50 blocks. Put it after `ModelSamplingMiniMaxH3`, and before the EMAG guiders if you use them. Any attention override already on the model, such as one from another node pack, is kept and called inside this one. While the node is active, H3's attention runs on ComfyUI's default attention function, because ComfyUI does not pass a per-model attention preference through to overrides.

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

## MOSS-Image + FLUX.2 Klein

MOSS-Image and FLUX.2 Klein share the FLUX.2 VAE and, in ComfyUI, the same latent format (`latent_formats.Flux2`: 128 channels at 1/16 scale). Both are rectified-flow models, so a latent at a given sigma means the same thing to both. These two nodes use that to let MOSS compose the image and hand the parts you supply references for to Klein, which is built for reference-guided editing. MOSS's own edit LoRA is not needed.

### Reference Loader (SAM3)

`ZLD/utils`. A Load Image node that attaches a fixed SAM3 concept to the image. The MOSS Split Detail Sampler reads the concept from the reference, so SAM3 needs no separate text prompt. Supply a face and it looks for `face`; supply a shirt and it looks for `shirt`. Each dropdown entry maps to one fixed SAM3 phrase, and `auto` lets SAM3 pick the phrase that fits the reference best.

SAM3 finds a category, not an identity. It will find a face in the generated image, not your particular face. The likeness comes from Klein, which receives the reference image as a reference latent. SAM3 only decides where Klein works.

<img src="docs/diagrams/reference-loader-sam3.svg" alt="Reference Loader (SAM3) wiring diagram" width="100%">

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| image | upload | The reference image. PNG transparency is used for the cut-out when SAM3 is not connected. | — |
| concept | auto / face / head / hair / top / shirt / jacket / coat / dress / trousers / pants / skirt / shoes / hat / glasses / bag / full outfit / person / custom (face) | The SAM3 phrase used to find this item, both in the reference (for the cut-out) and in the generated image. | `auto` scores every phrase on the reference with SAM3 and keeps the best one, preferring the more specific phrase when two are close. It prints all the scores to the console. It needs `sam3_model` and `sam3_clip`. |
| custom_concept | text (empty) | The phrase to use when `concept` is `custom`, such as `red scarf` or `leather boots`. | Short noun phrases work best with SAM3. |
| cutout | on/off (on) | Cuts the item out of its background and crops tightly around it, so Klein's reference shows only the face or garment. | On matters most for garment photos with busy backgrounds or a model wearing them. Off passes the whole image, which lets Klein also copy background or pose cues. |
| background | white / grey / black (white) | Fill behind the cut-out item. | Pick one that contrasts with the item's edges. |
| sam3_model, sam3_clip | optional inputs | SAM3 model and text encoder. | Without them the cut-out falls back to the image's alpha channel, and `auto` is unavailable. |
| image_override | optional input | Uses an image from another node instead of the uploaded file. | — |
| threshold | 0.05–0.95 (0.4) | SAM3 detection threshold on the reference. | Lower if SAM3 misses the item in a stylised or tightly cropped reference. |

Outputs: `reference` (a ZLD_REFERENCE bundle holding the prepared image, its mask and the concept), `image` (the prepared reference, worth previewing), `mask` and `concept` (the phrase that was used).

### MOSS Split Detail Sampler (MOSS + Klein)

`ZLD/sampling/samplers`. This replaces SamplerCustomAdvanced. MOSS samples alone down to `split_sigma`. SAM3 then finds each reference's concept in MOSS's predicted image, and from there MOSS and Klein run together. Klein works inside the mask with the references as reference latents, and MOSS keeps everything else.

```
sigma 1.0 ── stage 1: MOSS (e.g. 4 of 8 DMD steps) ──► split_sigma 0.83
                                   │ x0 → VAE decode → SAM3 (each reference's concept)
                                   ▼
masked_joint: every step both models start from the same latent;
              result = mask·Klein + (1 − mask)·MOSS        (= a per-step velocity blend)
crop_zoom:    Klein refines a zoomed crop of the region; its x0 is pushed into MOSS's
              frame every sync_every steps; colour-matched paste at the end
```

The two modes:

- **masked_joint** (the default; best for clothing and anything large) runs both models on the full frame and blends their results in latent space with a feathered mask. With `sync_every` = 1 and Euler, that is exactly the velocity blend `m·v_klein + (1 − m)·v_moss`. There is no VAE round trip and no crop.
- **crop_zoom** (best for small faces) crops the first reference's region from the split image, upscales it to the full canvas, re-noises it to the split sigma, and lets Klein denoise it. It works like the H3 Split Detail Sampler, and it adds detail when the face is small in the frame.

Klein's 4-step schedule does everything below sigma 0.77 in one step, so running it on MOSS's remaining steps (0.75, 0.62, 0.42) uses noise levels its distillation never stops at. It usually still works, but if Klein's part looks soft or over-cooked, connect a Flux2Scheduler (4 steps) to `klein_sigmas`. Klein then runs its own schedule below the split, and the two results are blended once at the end.

Both models are used on every stage-2 step. If they don't fit in VRAM together, ComfyUI swaps them at every sync. On 24 GB, use MOSS INT8 plus Klein 9B in fp8, or raise `sync_every` to swap less often. Batch size 1 only.

<img src="docs/diagrams/moss-split-detail-sampler.svg" alt="MOSS Split Detail Sampler wiring diagram" width="100%">

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| noise, sampler, sigmas, latent_image | inputs | The usual SamplerCustomAdvanced inputs. `sigmas` is MOSS's full schedule (8-step DMD LoRA: simple, 8 steps). Use a single-step sampler such as euler, because stage 2 restarts the sampler at every sync. | — |
| moss_guider | input | A guider with the MOSS model, for example CFGGuider at cfg 1 with the 8-step LoRA. | — |
| klein_guider | input | A guider with the Klein model and Klein's own prompt. The references are added to its conditioning. | A short prompt such as "the same person as in the reference, natural light" often works better inside the mask than repeating the full scene prompt. |
| vae | input | The FLUX.2 VAE, shared by both models. | — |
| sam3_model, sam3_clip | inputs | SAM3 model and text encoder. The phrases come from the references. | — |
| reference, reference_2, reference_3 | inputs (2 and 3 optional) | Outputs of Reference Loader (SAM3). Every reference goes to Klein, and every concept is added to the mask. | In crop_zoom, the crop follows the first reference only. |
| mode | masked_joint / crop_zoom (masked_joint) | How Klein's part is run (see above). | Use crop_zoom for a face under about a third of the frame width. The console warns when the zoom is under 1.4×. |
| split_sigma | 0–1 (0.83) | Where Klein joins. 0.83 is 4 of 8 steps on MOSS's simple / shift 5 schedule. 0.75 is 5 of 8. | Higher gives Klein more say over face shape and garment cut, but SAM3 detects on a rougher image. Lower keeps more of MOSS's version and detects more reliably, but Klein can only refine. |
| klein_weight | 0–1 (1.0) | How much of Klein's result is used inside the mask. | Lower mixes MOSS back in for a softer transition and less of the reference. 0 is exactly a plain MOSS run. |
| sync_every | 0–50 (1) | Stage-2 steps between blends. | 1 is a true joint step. Higher means fewer blends and fewer model swaps, but the two models drift apart between blends, which can show at the mask edge. 0 blends only at the end. |
| mask_grow | 0–256 px (16) | Dilates the SAM3 mask. | Higher gives Klein a margin (collar, hairline, sleeves). Lower keeps it tight to the item. |
| mask_feather | 0–256 px (24) | Blurs the mask edge. | Higher makes the hand-over invisible but blends Klein in gradually at the edge. Lower is crisper, with a risk of a visible line. |
| redetect_sigma | 0–1 (0.6) | masked_joint: runs SAM3 once more when stage 2 reaches this sigma, on a cleaner image. | 0 turns it off and keeps the split-time mask. Raise it towards the split if garments change shape a lot during stage 2. |
| sam3_threshold | 0.05–0.95 (0.4) | SAM3 detection threshold in the generated image. | Higher gives fewer false matches. Lower finds items in a rough early image. |
| on_miss | moss_only / whole_frame (moss_only) | What happens when SAM3 finds nothing at the split. | `moss_only` finishes with MOSS alone. `whole_frame` lets Klein take the whole frame with the references. |
| klein_sigmas | optional input | Klein's own schedule. Only the part below the split is used, and the models are blended once at the end. | See the note on schedules above. |
| detail_mask | optional input | Uses your mask instead of SAM3. | — |
| crop_padding | 1–4 (1.6) | crop_zoom: crop size relative to the region. | Higher includes more context for a smoother paste with less zoom. Lower zooms tighter. |
| min_crop_frac | 0.05–1 (0.2) | crop_zoom: smallest crop as a fraction of the frame width, which caps the zoom. | Lower allows more zoom on small faces. |
| color_match | 0–1 (0.5) | crop_zoom: matches the crop's colours to the full frame before pasting. | Higher removes tint steps at the seam. Lower keeps Klein's own colours. |
| ref_megapixels | 0.1–4 (1.0) | Size the references are scaled to before they are encoded for Klein. | Higher keeps more detail from the reference, at more memory and time. |
| add_references | on/off (on) | Adds the references to Klein's conditioning as reference latents. | Turn it off if you wired ReferenceLatent nodes into Klein's prompt yourself. |

Outputs: `latent` (final), `klein_latent` (Klein's branch on its own), `image` (final), `klein_image` (Klein's branch decoded), `mask` (where Klein worked, already scaled by `klein_weight`), and `info` (JSON with detections, split sigma and crop).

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
| TrajCFG | Liu et al., 2026 | [2610.14153](https://arxiv.org/abs/2610.14153) · [code](https://github.com/jyliu-98/TrajCFG) |
| MotionCFG | Kim, Um, Ye, NeurIPS 2026 | [2603.14073](https://arxiv.org/abs/2603.14073) |
| SGG (Segmented Guidance) | Wang et al., 2026 | [2603.20584](https://arxiv.org/abs/2603.20584) · [code](https://github.com/851695e35/SGG) |
