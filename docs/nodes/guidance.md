# Guidance

[All nodes](../../README.md#contents)

Guiders that change how the conditional and unconditional predictions are combined, or what the model is guided against.

---------------------

### EMAG Guider

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/guiders`. A drop-in replacement for CFGGuider. On each step it runs the model a second time with some attention layers swapped for an exponential moving average (EMA) of their earlier outputs. That gives a "hard negative" that is almost right, and the guider pushes the result away from it, which sharpens detail and suppresses small artifacts. On MiniMax H3 it hooks blocks 20, 25, 30 and 35 of the 50-block DiT, self-attention only. <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

Based on [EMAG](https://arxiv.org/abs/2512.17303) (Yadav et al.). The official code is at [drkkgy/EMAG](https://github.com/drkkgy/EMAG). This implementation averages each attention block's output rather than the attention map, and perturbs four fixed layers rather than one adaptive layer.

<img src="../diagrams/emag-guider.svg" alt="EMAG Guider wiring diagram" width="100%">

**Example workflow:** [emag-guider.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/emag-guider.json)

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

### EMAG + SyncCFG Hybrid Guider

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/guiders`. EMAG combined with Harmony's synchronisation guidance for joint audio-video models (written for LTX-2). Video, audio and a sync term are guided separately. The sync term is projected so it only adds the part that isn't already in the quality guidance, which keeps lip and sound alignment from being traded away for sharpness. <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

Based on [EMAG](https://arxiv.org/abs/2512.17303) and [Harmony](https://arxiv.org/abs/2511.21579).

<img src="../diagrams/emasync-guider.svg" alt="EMAG + SyncCFG Hybrid Guider wiring diagram" width="100%">

**Example workflow:** [emasync-guider.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/emasync-guider.json)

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

#### JRR mode (Joint Residual Reweighting)

Set `mode` to **JRR** to replace the three-term SyncCFG split with the four-branch guidance from [Joint Residual Reweighting](https://arxiv.org/abs/2606.25672). Each guided step runs the model four times: null (`negative`), condition A only (`audio_positive`), condition B only (`video_positive`) and both (`positive`). The output is

`v = v_full + g_a·(v_A − v_null) + g_b·(v_B − v_null) + g_i·(v_full − v_A − v_B + v_null)`

The last term is the **joint residual**: what the model does only when A and B are present together. SyncCFG has no such term. Plain CFG is the special case g_a = g_b = g_i = cfg − 1. On LTX-2 and H3, A and B are usually a sound-only and a picture-only version of the prompt, so g_i is a direct "make them agree" knob. On ACE-Step XL and YuE 2 they can be a lyrics-only and a style-only prompt. `separate_audio_video_cond` is not needed in JRR mode, but both optional prompts must be connected.

<img src="../diagrams/emasync-jrr.svg" alt="EMAG + SyncCFG Hybrid Guider in JRR mode wiring diagram" width="100%">

**Example workflow:** [emasync-jrr.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/emasync-jrr.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| audio_positive, video_positive | inputs (required in JRR) | Condition A only and condition B only. | Without both, JRR logs a warning and falls back to plain CFG at `cfg`. |
| jrr_g_a | −5–20 (2.0) | Weight of A's main effect. | Higher pushes the result further toward what A alone describes (for LTX-2: the sound). 0 drops A's own pull and keeps only the joint term. |
| jrr_g_b | −5–20 (2.0) | Weight of B's main effect. | As g_a, for B (for LTX-2: the picture). |
| jrr_g_i | −5–20 (3.0) | Weight of the joint residual. | Higher strengthens what only appears when A and B are combined, which on audio-video models means tighter sync between sound and picture. Too high exaggerates and can wobble. Set it equal to g_a and g_b to get plain CFG back. The paper's TTS setting was g_a 2, g_b 3, g_i 4.5. |
| jrr_steps_fraction | 0–1 (1.0) | Fraction of the steps, from the start, that use the four-branch guidance. After that the step is plain CFG at `cfg`. | Lower is cheaper. The paper found 0.25 keeps nearly all the gain at about a fifth of the extra cost, because the joint residual matters mostly while layout and timing are forming. |
| jrr_emag | on/off (off) | Also apply EMAG to the full branch, with `emag_scale`. | On adds one perturbed model call per guided step for EMAG's detail sharpening on top. |

JRR costs 4 model calls per guided step (5 with `jrr_emag`). On H3 the branches run one after another because H3 only accepts batch 1.

**Fixes in this release (EMAG and EMASync).** Two older bugs turned up while testing JRR. Both are fixed and neither changes results that used to work:
- With `separate_audio_video_cond` on, the separate audio and video prompts were passed to the model without ComfyUI's preprocessing, which raised a TypeError on some models. They now go through the normal conditioning path.
- On MiniMax H3, HYBRID mode with shared prompts crashed with "batch size 1", because cond and uncond were batched together. Both guiders now evaluate each conditioning separately on H3.

---------------------

### TrajCFG Guider

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/guiders`. A drop-in replacement for CFGGuider that gives every latent site its own CFG scale. Each site is one channel vector of the latent: one position in one frame for video, one time step for audio. At each step it compares the guided velocity from the last two steps at every site. Where the direction kept turning, the sampler is still revising that region, so the site gets more guidance. Where the direction is steady, it gets less. No extra model calls: it reuses the cond and uncond predictions CFG already makes. <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

Based on [TrajCFG](https://arxiv.org/abs/2610.14153) (Liu et al., Kling team, 2026). The official code is at [jyliu-98/TrajCFG](https://github.com/jyliu-98/TrajCFG). Following the official LTX-2.3 script, video and audio keep separate histories in AV latents (LTX-2, H3).

<img src="../diagrams/trajcfg-guider.svg" alt="TrajCFG Guider wiring diagram" width="100%">

**Example workflow:** [trajcfg-guider.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/trajcfg-guider.json)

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

### MotionCFG Guider

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/guiders`. Makes motion bigger and more decisive. For the first part of the schedule it guides away from a copy of the positive prompt whose motion words ("jumps", "spins", "pours") have had noise added to their embeddings. That negative is identical to the prompt except that the action is blurred, so the push sharpens exactly the motion. The rest of the run is ordinary CFG. Same cost as CFG: 2 model calls per step. <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

Based on [MotionCFG](https://arxiv.org/abs/2603.14073) (Kim, Um and Ye, NeurIPS 2026). The paper's code is not released yet. The noise is added to the final text embeddings the DiT attends to, which is the paper's choice. On LTX-2 that is after the embeddings connector, on H3 after the token refiner, and on Wan, SD3 and Flux the T5 states.

<img src="../diagrams/motioncfg-guider.svg" alt="MotionCFG Guider wiring diagram" width="100%">

**Example workflow:** [motioncfg-guider.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/motioncfg-guider.json)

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

### Intermediate-Layer Text Encode + Guidance Guider

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/conditioning` and `ZLD/sampling/guiders`. The final layer of an LLM text encoder sometimes drops concepts that an early layer still carries (a second object, a count, a colour). [Intermediate-layer guidance](https://arxiv.org/abs/2606.30262) adds the output of an early encoder block, passed through the encoder's final norm, to the normal prompt embedding for the early steps, then switches back to the plain prompt once the layout has formed. **Intermediate-Layer Text Encode** produces both conditionings. **Intermediate-Layer Guidance Guider** decides when to switch. <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

<img src="../diagrams/intermediate-layer-guidance.svg" alt="Intermediate-Layer Guidance wiring diagram" width="100%">

**Example workflow:** [intermediate-layer-guidance.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/intermediate-layer-guidance.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| text | text | The prompt. | — |
| layer | 1–128 (1) | Encoder block whose output is mixed in. | The paper's choice is block 1. Later blocks are closer to the final layer and change less. |
| strength | 0–2 (0.2) | λ, how much of that block's output is added. | Higher recovers more dropped concepts and drifts further from the prompt's style. Useful range 0.1–0.5. |
| switch_mode | adaptive / fixed (adaptive) | adaptive switches to the plain prompt at t*, the first step where the change in x0 stops growing (the paper's rule). fixed switches at `max_fraction`. | — |
| max_fraction | 0–1 (0.5) | Switch by this fraction of the steps at the latest. | — |
| min_steps | 0–100 (2) | Earliest step the adaptive switch may happen. | — |

Works with encoders whose conditioning is a single layer's output (Qwen-Image 2.1, MOSS, H3, ACE-Step XL, YuE 2). It is **not** defined for LTX-2, whose conditioning is built from many Gemma layers at once; the node stops with a clear error there.

---------------------

### SoftPAG Guider (HeadHunter)

<!--zld-tags--><img alt="node v1.0.1" src="https://img.shields.io/badge/node%20version-1.0.1-57606a?style=flat-square"><details><summary>Update history</summary><ul><li><b>1.0.1</b> (2026-12-24): The perturbation was silently skipped on Wan models; fixed.</li></ul></details><!--/zld-tags-->

`ZLD/sampling/guiders`. Perturbed-attention guidance per attention head, after [HeadHunter / SoftPAG](https://arxiv.org/abs/2506.10978). A third prediction is made with the chosen heads' self-attention pushed toward the identity map, and the guidance moves away from it: pred = u + cfg (c − u) + pag (c − c_perturbed). SoftPAG sets how far each head is pushed: A' = (1 − u) A + u I. Different heads control different things (structure, lighting, texture, style), which is why choosing heads beats perturbing whole layers. <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

<img src="../diagrams/softpag-guider.svg" alt="SoftPAG Guider wiring diagram" width="100%">

**Example workflow:** [softpag-guider.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/softpag-guider.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| cfg | 0–100 (3.0) | Ordinary CFG. | — |
| heads | text ("8-12") | Which heads are perturbed: `layer:head` pairs (`11:15, 1:10`), whole layers (`7`, `8-12`) or `all`. | Use HeadHunter Search to find a list for your model; the paper publishes none for current models. |
| softness | 0–1 (0.5) | u, how far attention moves toward the identity. | 1.0 is full PAG. The paper uses 0.25 for search and 0.5 to remove artefacts. |
| pag_scale | 0–20 (3.0) | Weight of (c − c_perturbed). | 0 is plain CFG (2 calls). Paper: CFG 3 + HeadHunter 3. |
| start_percent, end_percent | 0–1 (0.0, 1.0) | Steps with the perturbed pass. | Outside the window it costs nothing extra. |

3 model calls per step in the window. Works on every model in the pack, including ACE-Step XL and YuE 2 (through the attention bridge described in the notes).

---------------------

### HeadHunter Search

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/utils`. Finds heads for SoftPAG. Following the paper's greedy search, it tries perturbing each candidate head (with the heads already chosen), runs a few short generations, scores them, and adds the best `top_k` heads per round. The result is a heads string to paste into SoftPAG Guider, plus a log of the scores. <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

<img src="../diagrams/headhunter-search.svg" alt="HeadHunter Search wiring diagram" width="100%">

**Example workflow:** [headhunter-search.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/headhunter-search.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| latent | input | Empty latent at a small size. | Smaller is faster; the search runs many generations. |
| scorer | (latent detail) | How each try is scored. | **clip vision reference** with a reference image finds style heads, as the paper's style search does. |
| layers | text (auto) | Layers searched. | auto = the middle-late layers. |
| heads_per_layer | 0–64 (4) | Random subset of heads tried per layer (0 = all). | The paper searched all heads of SD3 in about 3 GPU-hours. |
| seeds | 1–32 (2) | Generations averaged per candidate head. | Paper: 20. More is steadier and slower. |
| steps | 2–50 (8) | Steps per generation. | — |
| cfg, pag_scale, softness | (1.0, 3.0, 1.0) | Guidance during the search. | The paper searches with PAG alone. |
| top_k | 1–64 (4) | Heads added per round. | Paper: 24 for general quality, 3 for a style. |
| rounds | 1–10 (1) | Greedy rounds. | Paper: 1 for quality, 5 for style. |

Cost is roughly layers × heads_per_layer × seeds × rounds short generations, so start small.

---------------------

### ERG Text Encode / Entropy Rectifying Guider (ERG)

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/guiders` and `ZLD/conditioning`. [Entropy Rectifying Guidance](https://arxiv.org/abs/2504.13987) replaces the negative prompt with a "weak" version of the positive prediction: the same prompt with flattened (high-entropy) attention in some of the model's blocks, made by multiplying the attention logits by a small temperature τ. The output is weak + w (c − weak). ERG Text Encode makes the optional C-ERG input: the positive prompt encoded with flattened attention inside the text encoder. <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

<img src="../diagrams/erg-guider.svg" alt="ERG Guider wiring diagram" width="100%">

**Example workflow:** [erg-guider.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/erg-guider.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| scale | 0–30 (3.0) | w in weak + w (c − weak). Replaces CFG. | Paper: 3 or 5. |
| attention_temperature | 0–1 (0.01) | τ, the factor on the weak branch's attention logits. | Smaller flattens attention more and makes the weak branch weaker. 1.0 makes weak = c (no guidance). |
| blocks | text (auto) | Blocks with the temperature. | Paper: SD3 blocks 6–8 of 24. auto = the middle-late blocks. |
| kappa | 0–1 (0.2) | The temperature only applies once σ < 1 − κ. | Paper: 0.2. Higher leaves more early steps unguided. |
| weak_positive | optional CONDITIONING | From ERG Text Encode. Default: the positive itself. | — |
| ERG Text Encode: temperature | 0.001–1 (0.1) | τ_c for the text encoder's attention. | Paper: 0.1 on CLIP encoders, 0.01 on T5/Llama. |
| ERG Text Encode: skip_layers | 0–128 (1) | First text-encoder layers left unchanged. | — |

2 model calls per step and no negative prompt. ERG Text Encode patches the attention of the LLM and T5/CLIP text encoders in ComfyUI (Qwen3, Qwen3.5, Qwen3-VL, Gemma, Llama, T5, CLIP).

---------------------

### Mixture of Guidance (AudioMoG)

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/guiders`. Mixes CFG with autoguidance, after [AudioMoG](https://arxiv.org/abs/2509.23727). Autoguidance uses a weaker model's prediction as the thing to guide away from. **HG** (hierarchical) builds a conditional and an unconditional autoguidance result and runs CFG between them: cag = bc + w1 (gc − bc), ucag = bu + w2 (gu − bu), pred = ucag + w3 (cag − ucag). **PG** (parallel) adds one autoguidance term to CFG: pred = gu + w1 (gc − gu) + w2 (gc − bc). <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

<img src="../diagrams/mixture-of-guidance.svg" alt="Mixture of Guidance wiring diagram" width="100%">

**Example workflow:** [mixture-of-guidance.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/mixture-of-guidance.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| mode | HG (4 passes) / PG (3 passes) (HG) | Which mixture. | HG was best in the paper; PG is one call cheaper. |
| w1 | 0–30 (4.0) | HG: conditional autoguidance. PG: CFG weight. | Paper: HG 4.0 (text-to-audio), 1.6 (music); PG 4.6. |
| w2 | 0–30 (3.3) | HG: unconditional autoguidance. PG: autoguidance weight. | Paper: HG 3.3, PG 0.2. |
| w3 | 0–30 (1.2) | HG only: CFG between the two. | Paper: 1.2. |
| weak_model | optional MODEL | The weak model: an earlier checkpoint (the paper), the base without your LoRA, or a lower-precision copy. | With the main model connected here, HG equals CFG at w3. |
| self_weak_heads, self_weak_softness | (auto-middle, 0.5) | Without weak_model: the weak model is this model with SoftPAG on these layers. | A ZLD stand-in, not in the paper. |
| start_percent, end_percent | 0–1 (0.0, 1.0, optional) | Steps that use the mixture, as fractions of the steps (0 = first step, both ends included). | Outside the window the guider runs plain CFG and skips the weak model's 1–2 extra calls per step. The defaults keep every step, as before. Ignored inside a [Ranged Guider](#ranged-guider). |
| outside_cfg | −1–100 (−1, optional) | CFG used outside the window. | −1 uses what the mixture reduces to when the weak prediction equals the strong one: w3 in HG mode, w1 in PG mode, so the switch is smooth. |

The paper halves the number of steps to keep the cost equal to CFG.

---------------------

### ZeResFDG Guider (CADE 2.5)

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/guiders`. Frequency-decoupled guidance for flow models, after [CADE 2.5 / ZeResFDG](https://arxiv.org/abs/2510.12954). The guidance (c − u) is split into low and high spatial frequencies with a small Gaussian blur and the two parts get different weights. An EMA of the high-frequency share switches between a CFG-Zero style mode (low share) and a rescaled mode (high share), and a quantile clamp (QSilk) trims extreme values. Everything is done on the velocity, per stream for audio-video latents, with a 1-D blur on audio. <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

<img src="../diagrams/zeresfdg-guider.svg" alt="ZeResFDG Guider wiring diagram" width="100%">

**Example workflow:** [zeresfdg-guider.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/zeresfdg-guider.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| cfg | 0–100 (4.0) | Guidance scale. | — |
| mode | auto (spectral EMA) / CFGZeroFD / RescaleFDG (auto) | Fixed mode or the EMA switch. | — |
| lam_low, lam_high | 0–3 (0.6, 1.3) | Weights of the low and high-frequency guidance. | Lower lam_low reduces over-saturation and colour shift; higher lam_high adds detail. Both 1.0 is plain frequency-blind guidance. |
| rescale | 0–1 (0.7) | Rescaled mode: blend toward the conditional prediction's standard deviation. | 0 turns the rescale off. |
| blur_sigma | 0.1–5 (1.0) | Width of the low/high split, in latent pixels. | — |
| ema_beta | 0–1 (0.8) | EMA of the high-frequency share. | — |
| switch_up, switch_down | 0–1 (0.6, 0.45) | Thresholds of the switch. | — |
| quantile_clamp | 0–0.1 (0.001) | Clamp the prediction to its [q, 1 − q] quantiles. | 0 turns it off. |

RescaleFDG with both weights 1.0, rescale 0 and no clamp equals CFG.

---------------------

### VMG Calibrate / Load CFG Schedule / CFG Guider (Variance-Matched)

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/guiders`. Picks the CFG scale from data instead of by hand, after [Guidance as Variance Matching](https://arxiv.org/abs/2611.34801). The paper shows that, at the scales used in practice, guidance makes the posterior-mean prediction worse but restores its variance: the model's x0 predictions have less variance than real data, and the right scale is the one that gives the guided prediction the data's variance. That is a quadratic in w with a closed-form root. Without tuning it recovered the hand-picked scales of eleven models, and per noise level it gave a schedule users preferred to hand-made ones on SD3.5-Medium. <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

**VMG Calibrate** takes a batch of VAE-encoded **real** images (or videos) at your generation resolution, and the sigma schedule you sample with. At each noise level it noises the images, gets the conditional and unconditional x0 predictions D1 and D0, and solves a·w² − 2b·w + c = 0 with a = Var[D1 − D0], b = Var[D0] − Cov(D0, D1), c = Var[D0] − Var[x0] (Algorithm 1). It returns the per-level schedule, the single constant scale (Eq. 21, from the level-averaged coefficients) and a text report. In ComfyUI terms the w it finds is the `cfg` value. With `save_name` set, the fit goes to `output/zld_vmg/<name>.json`, and **Load CFG Schedule** reads it back later, so calibration runs once per model, resolution and schedule.

**CFG Guider (Variance-Matched)** is a CFG guider whose scale follows the schedule at every step. To use the fitted scale with another guider (EMAG, EMASync, TrajCFG, MotionCFG and so on), use **Apply CFG Schedule to Guider** instead (next).

<img src="../diagrams/vmg-calibrate.svg" alt="VMG Calibrate wiring diagram" width="100%">

**Example workflow:** [vmg-calibrate.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/vmg-calibrate.json)

<img src="../diagrams/vmg-guider.svg" alt="CFG Guider (Variance-Matched) wiring diagram" width="100%">

**Example workflow:** [vmg-guider.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/vmg-guider.json)

VMG Calibrate:

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| model, positive, negative | | The model and the two branches you will sample with. | — |
| latent | LATENT | Calibration set: encoded real images or clips. | Paper: 256 photos give the constant within ±0.06 on SD3.5-M. 16–32 is a rough first fit. |
| sigmas | SIGMAS | The sampling schedule (same scheduler, steps and shift). | w is fitted at each of its levels. |
| seed | int (0) | Calibration noise seed. | — |
| noise_draws | 1–16 (1) | Noise draws per image per level. | More steadies a fit from few images. |
| batch_size | 1–64 (4) | Images per model call. | Forced to 1 on MiniMax H3 and when captions are used. |
| max_examples | 0–100000 (0) | Use only the first N images. 0 = all. | — |
| save_name | text (empty) | Save the fit for Load CFG Schedule. | Empty = not saved. |
| clip, captions | optional | One caption per line, in batch order, encoded with `clip`. | The paper conditions each image on its own caption, which is better than one shared prompt. |
| log_tag | text (empty, optional) | If set, each run appends a JSON summary of this node's own numbers (VMG Calibrate only: the fitted cfg per level) to `output/zld_runs/<tag>.jsonl` for the comfy-compare runner ([run-log interface](../../RUNLOG.md)). | Empty = console only. |

CFG Guider (Variance-Matched) and Apply CFG Schedule to Guider share these options:

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| schedule | ZLD_CFG_SCHEDULE | From VMG Calibrate or Load CFG Schedule. | — |
| mode | schedule / constant (schedule) | Per-level w(σ), interpolated in log σ, or the single constant. | constant lands near each model's published cfg in the paper; schedule is the paper's tuning-free schedule. |
| multiplier | 0–5 (1.0) | Scales the fitted value. | Below 1 trades prompt strength for variety (FID-optimal scales were about 0.4× on SD3.5-M). |
| cfg_min, cfg_max | 0–100 (1.0, 15.0) | Clamp on the fitted value. | Guards against levels with no real root or a very large one. |

The report lists w per noise level and marks levels with no real root (`[*]`, where b/a is used). It warns when the constant is outside 0–30 or any level is outside 0–50; that means the fit is unreliable (too few images, images that don't match the prompt, or a different resolution). The paper also predicts negative scales can work; the report shows the negative root for reference, but the guider only uses the positive one.

---------------------

### Apply CFG Schedule to Guider

<!--zld-tags--><img alt="ZLD original" src="https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/guiders`. Puts a VMG schedule on any CFG-based guider. It returns a copy of the guider whose `cfg` is replaced at every model call by the schedule's value at that σ, so the guider's own method (EMAG's perturbation, TrajCFG's direction and so on) runs unchanged on top of the fitted scale. With a flat schedule the output equals the guider at that cfg exactly. Options as in the table above. <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

<img src="../diagrams/apply-cfg-schedule.svg" alt="Apply CFG Schedule to Guider wiring diagram" width="100%">

**Example workflow:** [apply-cfg-schedule.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/apply-cfg-schedule.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| guider | GUIDER | Any CFG-based guider (EMAG, EMASync, TrajCFG, MotionCFG, plain CFG and so on). | Its own cfg value is replaced at every model call; everything else it does runs unchanged. |
| schedule | ZLD_CFG_SCHEDULE | From VMG Calibrate or Load CFG Schedule. | — |
| mode | schedule / constant (schedule) | Per-level w(σ), interpolated in log σ, or the single constant. | constant is one value for the whole run. |
| multiplier | 0–5 (1.0) | Scales the fitted value. | Below 1 trades prompt strength for variety. |
| cfg_min, cfg_max | 0–100 (1.0, 15.0) | Clamp on the fitted value. | Guards against levels with no real root or a very large one. |

---------------------

### Late Activation Guider

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/guiders`. Runs the **base** model for the first, high-noise steps and the **tuned** model (an RL-tuned checkpoint, or the base with a LoRA) after, after [Late Activation](https://arxiv.org/abs/2612.02142). RL tuning makes images score higher but collapses their variety, and the paper traces most of that collapse to the first few steps, where layout is decided. Letting the base model decide the layout keeps its variety while the tuned model still sets most of the look: on SD3.5-M with 40 steps, switching at t = 0.96 (the first 5 steps on base) kept 96% of the reward gain with 25% more diversity. The same works for style LoRAs that flatten composition. <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

<img src="../diagrams/late-activation-guider.svg" alt="Late Activation Guider wiring diagram" width="100%">

**Example workflow:** [late-activation-guider.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/late-activation-guider.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| model_tuned | MODEL | The tuned model, or LoraLoader's output. | — |
| model_base | MODEL | The same model without tuning / LoRA. | Must share the latent space. |
| positive, negative | CONDITIONING | Prompt for both models. | — |
| cfg | 0–100 (4.0) | CFG for the tuned model's steps. | — |
| cfg_base | −1–100 (−1) | CFG for the base model's steps. | −1 = same as cfg. |
| tau | 0–1 (0.96) | Noise level where the tuned model takes over (σ on flow models; timestep fraction otherwise). | Lower hands more steps to the base: more variety and the base's layout, less of the tuning. Paper: 0.85 keeps the base layout but only about 21% of the reward gain. 1.0 = tuned model throughout. |
| ramp | 0–0.5 (0.0) | Blend width above tau: the tuned weight rises from 0 at tau + ramp to 1 at tau. | 0 is the paper's hard switch. Steps inside the ramp run both models. |
| positive_base, negative_base | optional | Different prompts for the base model (for example without the LoRA trigger word). | Default: positive / negative. |

The console says how many steps run on each model. When base and tuned share weights (a LoRA on the same checkpoint), switching patches the weights in and out; blended ramp steps do that twice per step, and the guider warns about it.

---------------------

### Ranged Guider

<!--zld-tags--><img alt="ZLD original" src="https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

The Ranged Guider needs a ComfyUI build with growing inputs (Autogrow, late 2025 or newer); on older builds the rest of the pack still loads and the console says the Ranged Guider was skipped. <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

`ZLD/sampling/guiders`. Hands each part of the run to a different guider: for example EMAG for the structure steps, SoftPAG in the middle and a low-CFG guider for the last steps. Connect a guider to `guider_1` and a `guider_2` input appears under it; every connected guider adds the next input, up to 100. Disconnecting one closes the gap and the guiders below move up (this is ComfyUI's own growing-input mechanism, the one the MiniMax H3 Reference to Video node uses for its images). The node outputs one GUIDER for SamplerCustomAdvanced.

The node draws the run as a graph: the sigma curve, the step numbers along the bottom, and one semi-transparent, automatically coloured region per connected guider. Connect the SIGMAS you sample with to `sigmas` and press **Pull sigmas**: the node runs only the scheduler branch (through a small Sigmas Preview step) and draws its real values; the rest of the graph does not run, and nothing is sampled. Without a pull the graph shows 20 even steps. Drag a guider's bar in its lane under the graph: the ends resize it, the middle moves it, and dragging in an empty part of a lane draws a new range. **Snap** makes the ends land on steps; **Even split** gives every guider an equal, consecutive share. A thin strip under the axis shows which guider each step will actually use. Ranges follow the wire, so moving guiders around keeps each guider's range.

<img src="../images/ranged-guider-ui.png" alt="Ranged Guider node with three guiders and the sigma graph" width="480">

<img src="../diagrams/ranged-guider.svg" alt="Ranged Guider wiring diagram" width="100%">

**Example workflow:** [ranged-guider.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/ranged-guider.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| guider_1 … guider_100 | GUIDER | The guiders. A new input appears below the last connected one. | All of them must use models with the same latent space (the first guider's model handles previews). |
| sigmas | optional SIGMAS | Used only by **Pull sigmas** to draw the graph. | The sampler's own sigmas are used at run time, so a different step count later still works: ranges are stored as fractions of the run. |
| graph (ranges) | one range per guider (even split) | Which steps each guider owns. | See the rules below. |
| Snap | on/off (on) | Range ends land on step boundaries. | Off allows ends between steps; the rules below then decide. |

**Which guider gets a step.** Step k covers the stretch between sigma point k and k + 1 on the graph. A step that one or more ranges cover completely goes to the narrowest of them, so a short range drawn inside a long one overrides it there. Otherwise the step goes to the range that covers most of it; on a tie the larger range wins, then the range whose middle is closer, then the lower guider number. A step no range touches goes to the nearest range (the larger one on a tie). With more guiders than steps, some guiders get no step; the console lists them.

**How it runs.** Consecutive steps with the same owner form a segment, and each segment runs through its own guider's normal sampling, chained the way ComfyUI chains split-sigma samplers (the next segment continues from the previous output with no new noise). Every guider therefore sets up its own model, prompts and hooks. Two consequences: samplers that keep history between steps (dpmpp_2m, ab2 and similar) restart it at each segment boundary, and with a denoise mask each segment keeps the masked-out area as it was at that segment's start. Inside a segment the guider sees the whole run's schedule, so anything that depends on "step k of n" behaves as in a single run.

**Guiders inside ignore their own time controls.** The Ranged Guider decides when each guider runs, so these on/off windows are switched off (treated as always on) for guiders connected to it: EMAG and EMASync start_percent / end_percent, TrajCFG start_step, MotionCFG motion_ratio, Delta Sampling start / end, Syncphony start / end, SoftPAG start / end, ERG kappa, Interaction Sync steps_fraction, Stylus start / end / ramp and Mixture of Guidance start / end. Settings that switch between two behaviours rather than on and off are kept: EMAG's sgg_switch_percent, EMASync's jrr_steps_fraction, CounterFlow's switch_percent, Selective CFG's and HDD's switch_sigma, Late Activation's tau and VMG schedules. Stylus must own the first steps (see [Stylus](audio-and-music.md#stylus-style-guider)).

---------------------

### Native Anchor Guider (REG)

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/guiders`. For pictures larger than the model was trained for, where subjects repeat and layouts warp. After [REG](https://arxiv.org/abs/2612.42348): at such sizes the fine detail of the model's prediction stays good, but the coarse part goes wrong. So the coarse part comes from the same noisy latent shrunk to the trained size, and only the finer bands come from the full size. The shrunken latent is a valid step of its own, because averaging also lowers the noise by a known amount. <!--zld-tags-->Added in pack 1.7.0.<!--/zld-tags-->

The extra passes are small; the paper measured 4 to 14% more time. The authors use it together with a position scaling patch such as DyPE. Put that in front of this node. The paper tests it with classifier-free guidance; at `cfg` 1 only the anchoring is left, which it doesn't test. Below 1.5 times the trained size nothing changes. Tested on tiny random models, not yet on real checkpoints.

<img src="../diagrams/native-anchor-guider.svg" alt="Native Anchor Guider (REG) wiring diagram" width="100%">

**Example workflow:** [native-anchor-guider.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/native-anchor-guider.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| model | MODEL | A flow-matching picture or video model without a sound track (Flux, Qwen-Image, Krea 2, Wan, ...). The authors combine this with a position scaling patch such as DyPE; that goes in front. | — |
| positive | CONDITIONING | Positive prompt. | — |
| cfg | 0–30 (3.5) | Guidance of the layout, taken from the pass at the trained size. Use the model's usual value. | — |
| native_size | 128–8192 (1024) | The picture size the model was trained at (its square side). The extra passes run near this size. | Nothing changes until the picture is at least 1.5 times larger. |
| detail_gain | 0–10 (3) | Extra guidance for the bands finer than the layout, times cfg. | Higher = crisper and more contrast, then halos. 1 = the same guidance everywhere. |
| start_percent | 0–1 (0) | Where in the run the anchor begins. | — |
| end_percent | 0–1 (1) | Where it ends; plain cfg is used after it. | 0.5 saves time and keeps most of the layout help. |
| negative | CONDITIONING, optional | Leave empty on guidance-distilled models and set cfg to 1. | — |
| **outputs** | GUIDER | For SamplerCustomAdvanced. | — |

---------------------

### InL: guidance from one trained layer

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"><!--/zld-tags-->

`ZLD/model_patches`, `ZLD/utils`. For FLUX.2 [klein] base. [InL](https://arxiv.org/abs/2612.44509) ([code](https://github.com/bc-li/InL)) gives the model its own deep features from the step before as an extra input, through one small trained layer. The paper gets close to guided quality at `cfg` 1, which is half the cost.

**You need a trained layer first.** The authors published their code but no weights, so InL Train is included. They trained for 6,000 steps with 64 pictures each on four H100 GPUs. On one card, expect to train smaller and to get less. Tested on tiny random models, not yet on real checkpoints.

<img src="../diagrams/inl.svg" alt="InL: guidance from one trained layer wiring diagram" width="100%">

**Example workflow:** [inl.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/inl.json)

---------------------

#### InL Apply

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

Reads layers from InL Train and checkpoints in the authors' own format. Sample at `cfg` 1. The first step runs as usual, because there are no earlier features yet. <!--zld-tags-->Added in pack 1.7.0.<!--/zld-tags-->

**Example workflow:** [inl.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/inl.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| model | MODEL | The FLUX.2 Klein base model the layer was trained on. Sample at cfg 1. | — |
| layer | file in models/inl | A file in models/inl, from InL Train or in the authors' format. | — |
| alpha | 0–2 (0.5) | Strength of the fed-back features. | The paper uses 0.35 on photographs, 0.5 at 16 steps or fewer, 0.65 for following complex prompts. 0 = the plain model. |
| start_percent | 0–1 (0) | Where in the run the layer begins. The first step has nothing to feed back yet. | — |
| end_percent | 0–1 (1) | Where it ends. | — |
| **outputs** | MODEL | The patched model. | — |

---------------------

#### InL Train

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

Follows the authors' training script: two helper connections deeper in the model make learning easier and are thrown away at the end. Use pictures of the kind you want to make, at about 512 pixels. <!--zld-tags-->Added in pack 1.7.0.<!--/zld-tags-->

**Example workflow:** [inl.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/inl.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| model | MODEL | FLUX.2 Klein base, 4B or 9B. It is not changed. | — |
| latents | LATENT | The training pictures, encoded with the model's VAE. A batch, or a list from a folder loader when sizes differ. | — |
| positive | CONDITIONING | One caption per picture, or one for all. | — |
| name | text (my_inl) | File name in models/inl. | — |
| steps | 1–1000000 (6000) | Training steps. The authors ran 6,000 with 64 pictures each; expect less from fewer pictures. | — |
| accumulate | 1–256 (4) | Pictures per step. | Higher = steadier learning, proportionally slower. |
| learning_rate | 1e-06–0.1 (0.0003) | The authors' value. | Lower it if the loss rises. |
| seed | 0–2^64 (0) | Order of the pictures, noise and times. | — |
| save_memory | on / off (on) | Recompute blocks in the backward pass: much less memory, about a third slower. | — |
| **outputs** | report | File name, loss and time. | — |
