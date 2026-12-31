# Speed and model mixing

[All nodes](../../README.md#contents)

Caching, sparse attention, drafting, and handing steps between models.

---------------------

### RA-CFGCache Guider

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/guiders`. A CFGGuider that skips model calls when it estimates the guided result barely changed. Following [RA-CFGCache](https://arxiv.org/abs/2609.36433), the decision is made on the combined CFG output, not on each branch separately, so the conditional and unconditional predictions are always reused or refreshed together. It learns, at every full step, how much each branch tends to change for a given change in the input, adds up the estimated error while it reuses, and refreshes both branches when the total passes `threshold`. <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

<img src="../diagrams/ra-cfgcache-guider.svg" alt="RA-CFGCache Guider wiring diagram" width="100%">

**Example workflow:** [ra-cfgcache-guider.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/ra-cfgcache-guider.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| model, positive, negative, cfg | inputs | As for CFGGuider. | — |
| threshold | 0–5 (0.3) | Accumulated estimated error before both branches are recomputed. | Higher is faster with more drift from the uncached result. 0 never reuses (identical to CFGGuider). Paper: 0.18–0.3 on FLUX, 0.4–0.6 on Wan. |
| warmup_steps | 0–50 (2) | Model calls at the start that always run in full. | Higher protects the layout steps. |
| final_full_steps | 0–50 (1) | Steps at the end that always run in full. | Higher protects fine detail. |
| max_skips | 1–50 (4) | The most calls in a row that may reuse the cache. | Lower is safer. |
| log_tag | text (empty, optional) | If set, each run appends a JSON summary of this node's own numbers to `output/zld_runs/<tag>.jsonl` for the comfy-compare runner ([run-log interface](../../RUNLOG.md)). | Empty = console only. |

The console reports how many calls ran the model at the end of each run.

---------------------

### Delta Sampling Guider

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/guiders`. Carries a LoRA or finetune trained on an **old** base model over to a **new** base without retraining. [Delta Sampling](https://arxiv.org/abs/2512.03056) adds the difference between the old base with the adapter and the old base without it to the new model's prediction on every step. The old and new bases must share a latent space (for example two versions of the same family, or two models that use the same VAE). <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

<img src="../diagrams/delta-sampling-guider.svg" alt="Delta Sampling Guider wiring diagram" width="100%">

**Example workflow:** [delta-sampling-guider.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/delta-sampling-guider.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| model | input | The target: the new base you want to sample with. | — |
| model_adapted | input | Old base plus the adapter. | — |
| model_base | input | Old base without the adapter. | — |
| positive_adapted, negative_adapted | optional inputs | Prompts for the old models, for example with the LoRA's trigger word. | Default: `positive` and `negative`. |
| cfg | 0–100 (4.0) | CFG on the target model. | As for CFGGuider. |
| lambda_max | −3–3 (1.0) | Delta strength at the first step. | Higher carries more of the adapter's effect; the paper found 1.0–1.5 best and distortion above 1.6. 0 is plain CFG on the target. Negative values push away from the adapter. |
| lambda_min | −3–3 (0.5) | Delta strength at the last step. | Lower leaves the fine detail more to the target model. |
| schedule | cosine / linear / constant (cosine) | How strength decays from max to min. | The paper found cosine most stable. |
| delta_cfg | on/off (off) | Off: delta between the two conditional predictions (2 extra calls per step). On: between their CFG-guided predictions (4 extra calls). | On is stronger and follows each model's own guidance. |
| start_percent, end_percent | 0–1 (0.0, 1.0) | Window, as fractions of the steps, where the delta is added. | — |

All three models stay registered with ComfyUI's memory manager. When `model_adapted` is a LoRA on `model_base`, the two share weights, so only one copy is held and the LoRA is patched in and out as needed.

---------------------

### TRACK Calibrate / TRACK Router Guider

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/guiders`. Speeds up a large model by handing some of its steps to a smaller model from the same family (same latent space). [TRACK](https://arxiv.org/abs/2609.30096) measures, offline, on which steps the small model's prediction is closest to the large model's, and then routes those steps to the small model. **TRACK Calibrate** runs the large model normally while also running the small model on each step, and saves the per-step disagreement to `output/zld_track/<profile_name>.json`. Run a few typical prompts into the same profile to average them. **TRACK Router** reads that profile and sends the lowest-disagreement steps to the small model. <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

<img src="../diagrams/track-calibrate-guider.svg" alt="TRACK Calibrate Guider wiring diagram" width="100%">

**Example workflow:** [track-calibrate-guider.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/track-calibrate-guider.json)

<img src="../diagrams/track-router-guider.svg" alt="TRACK Router Guider wiring diagram" width="100%">

**Example workflow:** [track-router-guider.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/track-router-guider.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| model_large, model_small | inputs | The two models. They must share a latent space. | — |
| positive_small, negative_small | optional inputs | Prompts for the small model, if it uses a different text encoder. | Default: `positive` and `negative`. |
| cfg, cfg_small | 0–100 (4.0, −1) | CFG for each model. −1 uses `cfg` for the small one too. | Distilled small models usually want 1.0. |
| profile_name | text (default) | Calibrate: profile written. Router: profile read. | A missing or empty profile routes the middle steps, which is the paper's typical pattern. |
| reset_profile | on/off (off) | Calibrate only: start the profile over instead of averaging into it. | — |
| small_steps | 0–1000 (0) | Router only: exact number of steps for the small model. 0 uses `small_fraction`. | — |
| small_fraction | 0–1 (0.6) | Router only: fraction of steps on the small model. | Higher is faster and drifts further from the large model's result. The paper gave 30 of 50 steps to Wan 1.3B for a 1.95× speed-up over Wan 14B. |

---------------------

### HybridStitch Guider

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/guiders`. A spatial version of the same idea from [HybridStitch](https://arxiv.org/abs/2603.07815). Sampling runs in three stages: large model only, then a **hybrid** stage where both models run and the large model's prediction is kept only at the places where the two disagree most, then small model only. Stages switch when the x0 prediction settles. <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

<img src="../diagrams/hybridstitch-guider.svg" alt="HybridStitch Guider wiring diagram" width="100%">

**Example workflow:** [hybridstitch-guider.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/hybridstitch-guider.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| model_large, model_small, positive_small, negative_small, cfg, cfg_small | as TRACK | As for TRACK. | — |
| rho | 0–1 (0.3) | Hybrid stage: fraction of latent positions where the large model's prediction is kept. | Higher keeps more of the large model's quality in the hybrid stage. 1.0 is the large model everywhere. |
| eta_hybrid | 0–5 (0.5) | Large → hybrid when the relative change of x0 between steps drops below this. | Higher leaves the large-only stage sooner (faster). |
| eta_small | 0–5 (0.3) | Hybrid → small when it drops below this. | Higher hands over to the small model sooner. |
| min_large_fraction | 0–1 (0.1) | Always run at least this fraction of the steps on the large model. | — |
| max_hybrid_fraction | 0–1 (0.8) | Switch to the small model by this fraction of the steps at the latest. | — |

The paper saves time in the hybrid stage by running the large model only on the selected tokens with a sparse KV cache. ComfyUI can't do that without changes to each model, so here the large model still runs on the whole latent in the hybrid stage. The speed-up comes from the small-only stage.

---------------------

### LTX-2 Audio-Visual Cache (CAVC)

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/model_patches`. A model patch that speeds up LTX-2 by noticing when the audio has settled. Following [CAVC](https://arxiv.org/abs/2610.30854), once the audio prediction has changed less than `threshold` for `window` steps in a row, the audio stream and the audio↔video cross-attention are switched off and the frozen audio prediction is reused, while video keeps refining. The last few steps run jointly again so the two re-lock. Each CFG branch is tracked separately. <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

<img src="../diagrams/ltx2-cavc.svg" alt="LTX-2 Audio-Visual Cache wiring diagram" width="100%">

**Example workflow:** [ltx2-cavc.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/ltx2-cavc.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| threshold | 0–5 (0.3) | Mean change of the audio prediction between steps below which audio counts as settled. | Higher freezes earlier: faster, with more risk of audio drifting out of sync or losing detail. |
| window | 1–20 (3) | Settled steps in a row needed before audio is frozen. | Higher is safer and slower. |
| final_full_steps | 0–50 (3) | Last steps that always run jointly. | Higher re-locks sync more firmly at the end. |
| start_percent | 0–1 (0.0) | Never freeze before this fraction of the steps. | — |
| log_tag | text (empty, optional) | If set, each run appends a JSON summary of this node's own numbers (calls with the audio stream skipped, freeze points) to `output/zld_runs/<tag>.jsonl` for the comfy-compare runner ([run-log interface](../../RUNLOG.md)). | Empty = console only. |

Works with any guider and sampler. The paper reports 1.1–1.35× on LTX-2.3. The console reports how many calls skipped the audio stream.

---------------------

### Heterogeneous Expert Guider (HDD)

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/guiders`. Runs a flow-matching model for the high-noise steps and hands the low-noise steps to a second model, an "expert", which can be an eps-prediction, v-prediction or flow model, as long as it uses the same VAE latent. This is the inference side of [Heterogeneous Decentralized Diffusion](https://arxiv.org/abs/2603.06741). The flow state is converted to the expert's own parameterisation each step (σ_e = σ/(1−σ), x_e = x/(1−σ) for eps and v experts), and the expert's clean prediction is converted back. The paper's point is that experts trained separately, with different objectives, can be combined at inference time without retraining. <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

<img src="../diagrams/heterogeneous-expert-guider.svg" alt="Heterogeneous Expert Guider wiring diagram" width="100%">

**Example workflow:** [heterogeneous-expert-guider.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/heterogeneous-expert-guider.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| model | input | The flow model for the high-noise steps. | — |
| expert | input | The expert model. | — |
| expert_positive, expert_negative | optional input | Prompts for the expert's own text encoder. | Default: the main prompts (works when both models share a text encoder). |
| cfg, expert_cfg | 0–100 (4.0, 4.0) | CFG of each model. | — |
| switch_sigma | 0–1 (0.5) | Noise level below which the expert takes part. | Higher hands more of the run to the expert. |
| mode | switch / blend (switch) | **switch** uses only the expert below `switch_sigma`. **blend** mixes the two clean predictions. | blend is smoother where the two models disagree. |
| expert_weight | 0–1 (0.5) | blend: the expert's share. | — |
| x0_clamp | 1–100 (20) | Clamp on the expert's clean prediction. | eps experts are unstable near σ = 1. Lower is safer. |
| velocity_scale | on/off (off) | The paper's Eq. 30 scaling for experts converted from a cosine-schedule eps model. | Only switch it on for that kind of expert. |

The node checks at the start that the expert's latent has the same channels and format and stops with an error if it doesn't. The paper also trains a router that weights the experts per step. That needs training, so here the hand-over is the threshold switch or blend.

---------------------

### Encapsulated Video Refine (EVS)

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling`. Refines an existing video with an image model, which usually gives sharper frames than a video model but flickers, and puts a short video-model pass in the middle to restore temporal consistency. This is [EVS](https://arxiv.org/abs/2507.13753), the Encapsulated Video Synthesizer: <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

1. The image model runs SDEdit on every frame: noise to `image_denoise`, then denoise until `switch_steps` steps are left. The clean prediction is kept.
2. Those frames go to the video model as a video, noised to `video_denoise`, for `video_run_steps` steps. Its clean prediction is kept.
3. The image model takes the result back to the switch point (fresh noise or an inversion) and runs its last steps.

<img src="../diagrams/encapsulated-video-refine.svg" alt="Encapsulated Video Refine wiring diagram" width="100%">

**Example workflow:** [encapsulated-video-refine.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/encapsulated-video-refine.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| frames | input | The video to refine, as IMAGE frames. | — |
| image_model, image_positive, image_negative, image_vae | input | The image model, e.g. Qwen-Image 2.1 or MOSS. | — |
| video_model, video_positive, video_negative, video_vae | input | The video model, e.g. LTX-2 or H3. | — |
| image_cfg | 0–100 (4.0) | CFG of the image model. | — |
| video_cfg | 0–100 (1.0) | CFG of the video model. | Distilled video models want 1.0. |
| image_steps | 2–200 (30) | Length of the image model's schedule. | — |
| image_denoise | 0.05–1 (0.6) | How far the frames are noised for the image model. | Higher changes the frames more and needs more of the video pass to hold them together. |
| switch_steps | 1–100 (8) | Image steps left after the video pass. | More gives the image model more say over final detail and risks flicker coming back. |
| video_steps | 1–200 (10) | Length of the video model's schedule. | — |
| video_denoise | 0.05–1 (0.6) | Where in that schedule the video pass starts. | Higher smooths motion more and lets the video model change more. |
| video_run_steps | 1–100 (2) | Video steps run. | The paper finds 1–3 enough. |
| renoise | random / inversion (random) | How stage 3 gets back to the switch point. **random** adds fresh noise. **inversion** runs the image model backwards. | inversion keeps more of the video pass and costs `switch_steps` extra model calls per frame. |
| seed | int (0) | Seed of all three stages. | — |
| frame_batch | 1–256 (4) | Frames per image-model batch. | Higher is faster and uses more memory. |
| same_noise | on/off (on) | Same image-model noise on every frame. | On reduces flicker. Off gives each frame its own noise. |

Returns the frames and the image model's latent. In the paper both models share the SD 1.5 VAE, so latents pass straight between them. Here the frames are decoded and re-encoded at each hand-over, so any image model works with any video model, at the cost of two VAE round trips. On H3 the node builds a silent audio latent for the video pass. Give it a frame count the video VAE accepts (LTX-2: 8n+1 frames).

---------------------

### Speculative Draft Guider

<!--zld-tags--><img alt="ZLD original" src="https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/guiders`. A ZLD method, not from a paper. A small model drafts several steps, and the large model checks the draft once, at its end point, instead of running every step. If the two models agree there (the relative difference of their velocities is at most `tolerance`), the large model's prediction at that point is used to take the step and the next draft gets one step longer. If they disagree, the large model takes a normal step from where the draft started and the next draft is half as long. This is the same accept-or-fall-back idea as speculative decoding for language models and [speculative sampling for diffusion](https://arxiv.org/abs/2501.05370), but with a cheap endpoint check instead of an exact acceptance test. Both models must share a latent space: MOSS with FLUX.2 Klein, LTX-2 with the distilled LTX-2, a base model with its own distilled or turbo LoRA, Wan 14B with Wan 1.3B. <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

<img src="../diagrams/speculative-draft-guider.svg" alt="Speculative Draft Guider wiring diagram" width="100%">

**Example workflow:** [speculative-draft-guider.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/speculative-draft-guider.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| model | input | The large model, whose result you want. | — |
| positive, negative, cfg | inputs | The large model's conditioning and CFG. | — |
| draft_model | input | The small model. | — |
| draft_cfg | 0–100 (1.0) | CFG of the draft model. | Distilled models want 1.0. |
| block | 1–32 (3) | Steps in the first draft. | Longer drafts save more when they are accepted. |
| max_block | 1–64 (6) | Longest draft. | — |
| tolerance | 0–2 (0.15) | Accept when ‖v_large − v_small‖ / ‖v_large‖ at the draft's end is at most this. | Lower stays closer to the large model and saves less. 0 rejects every draft, which equals a plain large-model Euler run. |
| large_fraction | 0–1 (0.25) | First fraction of steps always run by the large model. | Layout is decided there; raise it if drafts change the composition. |
| draft_positive, draft_negative | optional CONDITIONING | The prompt through the draft model's own text encoder. | Needed when the two models use different text encoders. |

The guider runs its own Euler loop, so the sampler input is not used. The console reports how many large and small calls ran and how many drafts were accepted. The default tolerance is a starting guess; it has not been tuned on real checkpoints, and the right value depends on how close the two models are.

---------------------

### Checkerboard Splat Sampler

<!--zld-tags--><img alt="ZLD original" src="https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square"> <img alt="node v1.1.0" src="https://img.shields.io/badge/node%20version-1.1.0-57606a?style=flat-square"><details><summary>Update history</summary><ul><li><b>1.1.0</b> (2026-12-15): Krea 2 support (sparse calls keep the true RoPE positions of the computed tokens).</li></ul></details><!--/zld-tags-->

`ZLD/model_patches`. Speeds up Qwen-Image 2.1, Krea 2, LTX-2 / LTX-2.3 and MiniMax H3 by computing only part of the image or video tokens on most steps. This is checkerboard rendering with temporal anti-aliasing, and close in spirit to [Just-in-Time](https://arxiv.org/abs/2603.10744) (JiT), which grows a sparse anchor set over the schedule. On a sparse step: <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

1. A rotating checkerboard (half the tokens) or 2×2 Bayer phase (a quarter) is chosen. The pattern is offset on every video frame and step. It is joined by **rescue** tokens flagged on the previous step.
2. Those tokens are gathered into a smaller latent and run through the model. Their RoPE positions are set to their **true positions in the full grid**: the id table on Qwen-Image 2.1 and Krea 2, the patchifier coordinates on LTX-2, the packed layout on H3. Text, audio, reference and keyframe tokens are always computed.
3. Every output is turned into the clean estimate x0 = x − σ·v. Skipped tokens get x0 from **history**: their last fresh x0 plus a damped first-order forecast in σ, clamped to the fresh neighbours' mean ± γ·std (the TAA neighbourhood clamp). That is blended with a **joint-bilateral fill** from fresh neighbours, with spatial Gaussian weights times a range weight against the history. The result goes back to a velocity using the token's own x, so each token keeps exactly its own noise.
4. Tokens whose history had to be clamped hard are computed on the next step. The forecast error on the freshly computed tokens is a free hold-out check, printed in the log and optionally used to force a full step.

It is a model patch, so any sampler and guider work with it. The first and last steps and every `refresh_every` step run in full.

<img src="../diagrams/checkerboard-splat-sampler.svg" alt="Checkerboard Splat Sampler wiring diagram" width="100%">

**Example workflow:** [checkerboard-splat-sampler.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/checkerboard-splat-sampler.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| model | input | Qwen-Image 2.1, LTX-2.x or MiniMax H3. | Other models pass through unchanged, with a console note. |
| pattern | checkerboard / quarter (checkerboard) | Fraction of tokens per sparse step: ½ or ¼. | quarter is faster and blurrier. JiT reports early steps at 32–35% and middle steps at 60% of the tokens. |
| full_first | 1–100 (2) | First steps run in full. | The layout forms here. Raise it if the composition changes compared with the plain model. |
| full_last | 0–100 (2) | Last steps run in full. | Fine detail. Raise it for sharper edges. |
| refresh_every | 0–100 (4) | Also run every Nth step in full. | Lower refreshes the history more often (safer, slower). 0 = never. |
| forecast | 0–1 (0.5) | How much of the last x0 change to extrapolate for skipped tokens. | 0 reuses the last x0 as is. Higher tracks fast changes but can overshoot (the clamp catches most). |
| clamp_gamma | 0–5 (1.0) | TAA clamp width, in neighbour std. | Lower trusts history less: less ghosting in motion, softer detail. |
| spatial_mix | 0–1 (0.5) | Blend of the edge-aware neighbour fill vs the clamped history. | 1 = neighbours only (no ghosting, softer). 0 = history only. |
| edge_sigma | 0.05–5 (0.5) | Range sigma of the bilateral fill, in channel std. | Lower stops more strongly at edges. |
| rescue_threshold | 0–10 (1.5) | Clamp size (std units) that flags a token for computing next step. | Lower rescues more tokens (up to 5% of a frame per step). 0 = off. |
| max_error | 0–2 (0.0) | Hold-out forecast error above which the next step runs in full. | 0 = off. The log prints the measured mean and max, so set it from those. |
| freeze_tolerance | 0–1 (0.0) | Early termination: tokens whose x0 changed less than this on two fresh computes in a row are skipped ("hibernate"). | Higher skips more settled areas (sky, background). 0 = off. A frozen token is still computed on every full step, and it stays frozen only if it is still calm there. It wakes when the TAA clamp rescues it (its counter restarts) and on a global wake (below). |
| freeze_below_sigma | 0–1 (0.3) | Freezing only applies below this sigma. | — |
| context | drop / pooled_kv / cached_kv / pooled_cells (drop, optional) | What the computed tokens attend to on sparse steps. | drop: only each other (the original behaviour, cheapest). cached_kv: every skipped token too, through its keys and values cached from its last compute; only the queries are sparse. pooled_kv: the same dense cache, but skipped tokens are averaged per 2×2 cell at attention time with a log(count) bias. That means fewer keys per call but **the same memory** as cached_kv. pooled_cells: stores only the 2×2 cell means, a quarter of cached_kv's memory, refreshed on full steps only. |
| pattern_lock | on / off (off, optional) | Keep the same tokens computed on every sparse step (fixed anchors, as in JiT). | Use it to test whether the rotating pattern causes flicker or oscillation. |
| rescue_order | error / raster (error, optional) | Which flagged tokens are kept when more are flagged than the 5% rescue budget allows. | error keeps those the TAA clamp moved most. raster keeps the first in raster order (the original behaviour, biased toward the top of the frame). |
| clamp | on / off (on, optional) | TAA neighbourhood clamp of the history. | Off reuses the history forecast unclamped, as a baseline for what the clamp does. Rescue then never triggers. |
| wake_factor | 0–20 (0.0, optional) | Freezing only: wake every frozen token when the computed tokens' mean x0 change jumps above this many times its running average. | Catches a late global change (a semantic correction) that frozen tokens would otherwise miss. 0 = off; 3–5 is a reasonable start. |
| kv_rank | 0–256 (0, optional) | Checkerboard 2, compressed context: with `cached_kv` or `pooled_kv`, the full-step keys / values are kept as a rank-r factorisation per head (PCA along the head dimension) and the skipped rows are rebuilt on demand. | Memory falls to about r / head_dim of cached_kv. The cache is then refreshed on full steps only. The report prints its relative error. 0 = full copy. |
| reference_refresh | 0–100 (0, optional) | Checkerboard 2, role-aware (MiniMax H3 only): reference image and keyframe rows run only on the first and last full steps and every Nth step; on the other steps they leave the sequence and every attention call gets their cached keys / values instead. | Saves their share of the compute on long reference sets. 0 = off. Qwen-Image 2.1 already caches its references natively. |
| key_density | 0–1 (0.0, optional) | Checkerboard 2, key-sparse: on sparse steps, attention is also sparse over the keys ([ESTRA](#estra-sparse-attention) at this density). | Full steps stay exact. Only calls with 4096+ keys. 0 = off. |
| log_tag | text (empty, optional) | If set, each run appends a JSON summary of this node's own numbers to `output/zld_runs/<tag>.jsonl` for the comfy-compare runner ([run-log interface](../../RUNLOG.md)). | Empty = console only. |

**Attention context (`context`).** Leaving tokens out of the sequence changes what the computed tokens see: they attend to a thinned-out image, so even the "fresh" tokens are not what the full model would give. [RAS](https://arxiv.org/abs/2502.10389) keeps the skipped tokens' keys and values from the last step and reports that dropping them clearly hurts. `cached_kv` does the same. On every full step it records the image/video tokens' keys and values in each attention call. On a sparse step it appends the skipped tokens' cached K/V to the keys, and refreshes the cache with the computed tokens' new K/V. It works through `optimized_attention_override` (chained onto any existing override) and matches calls by order and length, so text, audio and cross-attention calls are left alone; LTX-2's video→audio cross-attention also gets the full video context. Check: with the cache taken at the same latent, the computed tokens match the full model to 1e-7 relative on Qwen-Image 2.1, LTX-2 and H3, while `drop` is off by 1–2e-3 (tiny random models, scaled up so attention matters). **Memory:** one K and V copy per attention layer for the whole image or video. That is small for images but roughly 10 GB at bf16 for a 5-second 720p LTX-2 clip (an estimate). `pooled_kv` keeps that same dense per-token cache. At attention time it averages the skipped tokens' keys and values per 2×2 cell and gives each pooled key a +log(count) logit bias, so its share of attention matches the cell it stands for. That makes fewer keys per call, not less memory (an earlier version of this README said otherwise; that was wrong). Those calls go through PyTorch SDPA because they need an additive mask. In the same check it was off by 1e-5 to 1e-7. `pooled_cells` is the low-memory mode. It stores only the cell means, measured at exactly 1/4 of cached_kv's cache on all three test models. Because a cell mixes computed and skipped tokens, it is refreshed on full steps only, and a skipped token is represented by its whole cell's mean. In the same check it was off by 2e-5 to 1e-3, between `pooled_kv` and `drop`. The end-of-run report prints the cache's peak size.

**Checkerboard 2 (`kv_rank`, `reference_refresh`, `key_density`).** Three additions from the 2026-12-08 digest. **Compressed context**: [LiteCa](https://arxiv.org/abs/2612.06318) finds cached DiT features are low rank, so `kv_rank` stores the `cached_kv` cache as a rank-r factorisation. At full rank it matches `cached_kv` to 1e-6 on the three test models. **Role-aware references**: [DnA](https://arxiv.org/abs/2612.06310) finds reference and source tokens are the most redundant, so on H3 `reference_refresh` drops the reference and keyframe rows from the sequence between refresh steps. Their keys and values from the last refresh step are prepended to every attention call (the target video stays last, so the other context modes still line up). Check: with the cache taken at the same latent and sigma, the result matches the plain model to 1e-7, while removing the references changes it by 0.19. **Key-sparse**: `key_density` stacks ESTRA's key sparsity on top of the token sparsity of the sparse steps. All three are tested on tiny random models only.

**Limits of the KV modes.** Calls are matched to the cache by their order inside one model call, plus key length and batch size, not by layer name. They therefore assume every model call runs the same attention calls in the same order: one evaluation per sampler step, and the same cond / uncond batching on every step. Multi-evaluation samplers (Heun, dpmpp_sde) or guiders that change batching between steps can mismatch. Mismatched calls run without the extra context and are counted in the report. Masks are extended over the appended keys (a [B, Q, K] mask becomes [B, 1, Q, K + n]). Cached keys keep the positional embedding they had when captured. Only queries get cheaper with either mode: the attention saving is linear in the computed fraction, not quadratic as with `drop`.

With every step full (for example `full_first` above the step count) it is the plain model exactly. Every sparse step also passes a direct check. The positional tables the model sees equal the full-grid tables gathered at the computed tokens, exactly, on all three models. Computing all tokens in a scrambled order through the sparse path reproduces the plain result to float precision. Not supported, so these run in full: LTX-2 keyframe guides (`keyframe_idxs`), H3 spatial denoise masks, and any attention patch that assumes a dense grid (sliding or tiled attention). The speed gain depends on how much of the cost is in image tokens. With the defaults on 20 steps, about 60% of the steps are sparse at half the tokens.

---------------------

### ESTRA Sparse Attention

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/model_patches`. Training-free sparse attention after [ESTRA](https://arxiv.org/abs/2611.10448). Queries are grouped with k-means and keys clustered. Each query group attends exactly to its top `density` share of the keys, and every other key cluster enters the same softmax through one representative: its mean key with a log(count) logit and the paper's variance correction (VCM), min(α·m², `delta_max`). On MiniMax H3 the text, reference and audio rows always stay exact for every query (merged through the two log-sum-exps), and their own queries run dense. Calls with a mask, fewer than `min_tokens` keys, or GQA run dense. <!--zld-tags-->Added in pack 1.0.0.<!--/zld-tags-->

This is a reference PyTorch implementation with no fused kernels. Quality should follow the paper, but the speed depends on your GPU and may be slower than dense SDPA at moderate lengths. Use `check_error_every` to log the error against dense attention. Checks: density 1 equals dense attention, one key per cluster equals dense, the error falls as density rises, and VCM beats plain means.

<img src="../diagrams/estra-sparse-attention.svg" alt="ESTRA Sparse Attention wiring diagram" width="100%">

**Example workflow:** [estra-sparse-attention.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/estra-sparse-attention.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| model | MODEL | The model to patch. | — |
| density | 0.005–0.5 (0.05) | Fraction of keys each query group attends to exactly (paper: 5%, down to 1%). The rest enter through their cluster means. | — |
| query_clusters | 4–1024 (64) | C_q, query groups per head (paper 300). More = finer key selection, more overhead. | — |
| key_clusters | 8–4096 (256) | C_k, key clusters per head (paper 1000). More = better representatives for the unselected keys. | — |
| kmeans_iters_first | 1–100 (8) | k-means iterations on the first call of a run (paper 50). | — |
| kmeans_iters | 1–20 (2) | k-means iterations on later calls, warm-started from the previous centroids (paper 2). | — |
| delta_max | 0.0–4.0 (1.0) | Cap on the variance correction (VCM) of a representative's logit (paper: 1, or 2 at density <= 3%). 0 = plain log-count means. | — |
| min_tokens | 64–1048576 (4096) | Attention calls with fewer keys run dense. | — |
| dense_first_percent | 0.0–1.0 (0.0) | Steps at the start that run dense (paper appendix: 10 of 50 = 0.2). | — |
| dense_last_percent | 0.0–1.0 (0.0) | Steps at the end that run dense. | — |
| check_error_every | 0–100000 (0) | Every n-th sparse call, also compute dense attention and log the relative error (slow; for tuning). 0 = off. | — |
| moment_rank | 0–16 (0, optional) | Moment Splat representatives ([latent splatting](editing-composition-and-conditioning.md#latent-splatting)): each unselected key cluster enters as a Gaussian, with the per-query term ½s²·qᵀΣq along its top-r covariance directions (clipped at delta_max) and a value tilted toward the keys the query favours. | 0 = ESTRA's VCM. 2 is a good start; each rank costs a few passes over the keys per call. |
| log_tag | text (empty, optional) | If set, each run appends a JSON summary of this node's own numbers to `output/zld_runs/<tag>.jsonl` for the comfy-compare runner ([run-log interface](../../RUNLOG.md)). | Empty = console only. |

---------------------

### Grouped Residual Cache (LiteCa)

<!--zld-tags--><img alt="node v1.2.0" src="https://img.shields.io/badge/node%20version-1.2.0-57606a?style=flat-square"><details><summary>Update history</summary><ul><li><b>1.2.0</b> (2026-12-18): Optional <code>pace_anchors</code> input: the blocks run in full exactly on the steps of a PACE Anchors table. Defaults unchanged.</li><li><b>1.1.0</b> (2026-12-15): Block groups no longer straddle two block lists (Flux double/single blocks), so groups follow the model's structure. Krea 2 support.</li></ul></details><!--/zld-tags-->

`ZLD/model_patches`. A block cache that works on any model with a transformer block list, after [LiteCa](https://arxiv.org/abs/2612.06318). On *anchor* steps every block runs, and each group of blocks stores its residual (group output − group input). On the steps between, each group's first block adds a forecast residual and the rest of the group passes its input through. The forecast is the last residual (order 0) or a first-order extrapolation in sigma from the last two anchors, scaled by λ. With `calibrate` on, λ is refitted per group at every anchor: it is the value that would have made the previous forecast hit the real residual (LiteCa's test-time correction, fitted in hidden space rather than through the readout Jacobian), clipped to [0, `lambda_max`]. The embedder and the final layer always run, so the step's timestep and text still reach the output. <!--zld-tags-->Added in pack 1.0.0.<!--/zld-tags-->

LiteCa itself factorises the AdaLN gate trajectories with an SVD, which needs each model's gates. Here the low-rank components are replaced by contiguous block groups, so the node needs no model-specific code. Memory is two hidden states per group per stream, against one cache per module for TaylorSeer-style caches. Groups never straddle the boundary between a model's double-stream and single-stream block lists (Flux family, Krea 2), each latent shape keeps its own history, its bookkeeping is kept out of torch.compile graphs, and Nunchaku (SVDQuant) models are returned unchanged; these ideas come from [sd-forge-liteca](https://github.com/MisterChief95/sd-forge-liteca) (Apache-2.0).

It works through ComfyUI's block-replace patches (MOSS, Qwen-Image 2.1, FIBO 2, Krea 2, LTX-2, MiniMax H3, the Flux family), and through a forward patch on ACE-Step 1.5 and YuE 2. YuE 2 gets one history per chunk pass. Checks: every step an anchor equals the plain model. A skipped step at the same latent and sigma as the anchor matches it to 1e-7, while dropping the blocks there changes the result by 2e-3 to 6e-2. The fitted λ recovers a known extrapolation strength. On a tiny H3, the calibrated first-order forecast had a third of the order-0 error. Tiny random models only.

<img src="../diagrams/grouped-residual-cache.svg" alt="Grouped Residual Cache wiring diagram" width="100%">

**Example workflow:** [grouped-residual-cache.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/grouped-residual-cache.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| model | MODEL | Any model with a transformer block list: MOSS, Qwen-Image 2.1, FIBO 2, LTX-2, MiniMax H3, Flux family, ACE-Step 1.5, YuE 2. | — |
| groups | 1–64 (4) | The block list is split into this many contiguous groups; each keeps one residual (group output - group input) per anchor and gets its own fitted lambda. 1 = one residual for the whole stack (cheapest memory, coarsest). More groups = finer forecast, more memory (2 hidden states per group per stream). | — |
| interval | 1–20 (3) | An anchor (every block runs) every this many steps after the warm-up; the steps between skip the blocks and use the forecast. 1 = no skipping. 3 = roughly 2.5x fewer block evaluations in the middle of the schedule. | — |
| warmup_steps | 1–100 (3) | First steps always run in full (layout forms here). | — |
| final_full_steps | 0–100 (1) | Last steps always run in full (fine detail). | — |
| order | 0–1 (1) | 0: reuse the last anchor's residual as is (residual caching). 1: extrapolate it in sigma from the last two anchors (TaylorSeer first order), scaled by lambda. | — |
| calibrate | on / off (on) | Order 1: refit each group's lambda at every anchor so the previous forecast would have hit the real residual (LiteCa's test-time correction, fitted in hidden space). Off = lambda 1 (plain Taylor). | — |
| lambda_max | 0.0–4.0 (1.5) | Upper clip of the fitted lambda (the lower clip is 0, plain residual caching). | — |
| log_tag | text (empty, optional) | If set, each run appends a JSON summary of this node's own numbers to `output/zld_runs/<tag>.jsonl` for the comfy-compare runner ([run-log interface](../../RUNLOG.md)). | Empty = console only. |
| pace_anchors | PACE_ANCHORS (optional) | An anchor table from [PACE Anchors](#pace-anchors): the blocks run in full exactly on those steps. | Connected = `interval` and `warmup_steps` are not used. |

---------------------

### QUASAR Sparse Attention

<!--zld-tags--><img alt="node v1.1.0" src="https://img.shields.io/badge/node%20version-1.1.0-57606a?style=flat-square"><details><summary>Update history</summary><ul><li><b>1.1.0</b> (2026-12-30): Optional <code>blockfit</code>: adjusts the block summaries to a few fully computed queries (BlockFit). Off by default; nothing changes then.</li></ul></details><!--/zld-tags-->

`ZLD/model_patches`. Training-free block-sparse attention after [QUASAR](https://arxiv.org/abs/2612.14231). Queries and keys are cut into blocks (128 tokens), each block is mean-pooled, and every query block attends exactly to its top `keep_blocks` key blocks by q̄·k̄/√d. Every key block that was not kept still enters the same softmax through one summary token (its mean key with a log(token count) bias and its mean value), so the mass the sparse pattern would drop is approximated instead of lost. On MiniMax H3 the text, reference and audio rows stay exact keys for every video query and their own queries run dense; only the video segment is blocked. Calls with a mask, cross-attention, GQA or fewer than `min_tokens` tokens run dense. <!--zld-tags-->Added in pack 1.0.0.<!--/zld-tags-->

The reference backend (gathers + SDPA) is the correctness path and is usually slower than dense; the `flex` backend builds a FlexAttention block mask with the summaries appended to the key list and is the path that can be faster on CUDA (the first run of each setting pays the compile). Checks, tiny random models only: keeping every block matches dense attention to 1e-6 on Wan, LTX-2, H3 and MOSS; the reference matches a brute-force softmax with recovery on and off; flex matches the reference to 3e-7; recovery cut the error on structured synthetic data from 1.23 to 0.27; H3 text/audio rows stay exact. Real-checkpoint quality and GPU speed are still to be measured with the compare runner's `quasar` suite. LTX-2 does not tag block indices, so `dense_layers` counts attention calls per model forward there.

**BlockFit** ([paper](https://arxiv.org/abs/2612.46412)), the switch `blockfit`: on each sparse call, a few spread-out queries are also computed in full, and the block averages are adjusted until those come out right. In the paper this brings Wan 2.2 closer to the full result by about 1 dB at the same sparsity, with no clear slowdown. It can't repair a badly chosen block.

<img src="../diagrams/quasar-sparse-attention.svg" alt="QUASAR Sparse Attention wiring diagram" width="100%">

**Example workflow:** [quasar-sparse-attention.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/quasar-sparse-attention.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| model | MODEL | The model to patch: Wan 2.x, LTX-2, MiniMax H3 (any DiT whose video self-attention goes through ComfyUI's attention). | — |
| keep_blocks | 1–4096 (52) | K: key blocks each query block attends to exactly (paper, Wan 480p has 256 blocks: 39 / 52 / 64 = 85% / 80% / 75% sparse; Wan 720p has 591 blocks: 39 = 93% sparse). Ignored when keep_fraction > 0. | Higher = more exact attention, less speed-up. Lower = faster, more error (recovery covers part of it). |
| keep_fraction | 0.0–1.0 (0.0) | If > 0: keep this fraction of the key blocks instead of a fixed K, so one setting works across resolutions (0.2 = 80% sparse). | 0.07 ≈ the paper's 93% sparse 720p point; 0.15–0.25 ≈ its 480p points. |
| block_q | 16–1024 (128) | Query block size in tokens (paper 128; 256 on B200). | — |
| block_kv | 16–1024 (128) | Key/value block size in tokens (paper 128). Smaller blocks give finer selection and finer recovery summaries, more overhead. The flex backend needs block_q == block_kv. | — |
| recovery | on/off (on) | QUASAR's recovery: every key block that was not kept still enters the softmax through its mean key, log token count and mean value. Off = plain block-sparse attention (paper: AVG5 0.7926 off vs 0.8270 on at 90% sparsity). | Off only to measure what recovery buys (probe reports both errors either way). |
| force_local | on/off (off) | Always keep the key block that holds each query block's own tokens (not in the paper's Full-Domain rule; a safety net for fine detail). | — |
| dense_first_percent | 0.0–1.0 (0.0) | Steps at the start that run dense (paper tests 0, 2 and 5 of 50 steps = 0, 0.04, 0.1; more dense steps = better quality, less speed-up). | Layout forms early; dense early steps are the cheapest quality fix. |
| dense_last_percent | 0.0–1.0 (0.0) | Steps at the end that run dense. | — |
| dense_layers | text (empty) | Transformer block indices that always run dense, e.g. 0 or 0,1,38-39. Empty = none. | — |
| min_tokens | 16–4194304 (4096) | Self-attention over fewer video tokens than this runs dense (audio streams, small images). | — |
| backend | auto / reference / flex (auto) | reference = gathers + SDPA (correct everywhere, usually slower than dense). flex = torch FlexAttention block-sparse kernel (the path that can be faster; needs torch.compile). auto = flex on CUDA, reference elsewhere; a failing flex falls back to reference. | reference is for checking quality; use flex (or auto on CUDA) for speed. |
| probe_every | 0–100000 (0) | Every n-th sparse call, also compute 256 video rows densely and record the relative error (with and without recovery), the softmax mass in the kept blocks and the recovery estimate's accuracy. Printed and logged per run. 0 = off. | 25–100 is enough for a tuning run. Slows the run a little. |
| log_tag | text (empty) | If set, each sampling run appends a JSON summary (settings, call counts, probe results by phase and worst layers, timing) to output/zld_runs/<tag>.jsonl. The compare runner reads these. | — |
| timing | on/off (off) | Measure wall time spent in attention (sparse and dense calls). Adds a GPU sync per call. | On for speed comparisons inside one run; the batch runner times whole generations anyway. |
| chunk_mb | 16–65536 (512, optional) | reference backend: memory budget per chunk of query blocks. | — |
| fp32 | on/off (off, optional) | Compute the sparse attention in float32 (the paper merges in FP32). Slower; for checking. | — |
| blockfit | on / off (off) | BlockFit: on every sparse call, compute a few spread-out queries in full and adjust each head's block summaries to them, keeping the change only where the error on those queries drops. Works with any backend. Needs recovery. | — |
| fit_queries | 0–4096 (0) | BlockFit: how many queries per head are computed in full. | 0 = as many as each query block has exact key blocks, the paper's choice. |
| fit_ridge | 0–100 (0) | BlockFit: how strongly changes are held back. | 0 = chosen per head by predicting each test query from the others; heads that gain nothing stay unchanged. A fixed value uses the paper's own rule, but the paper doesn't say which value it used. |

---------------------

### Speed measurement

<!--zld-tags--><img alt="ZLD original" src="https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/utils`. Three nodes that put every speed setting on one plot: how much faster it is against how far its result is from the full-compute result of the same prompt and seed. Use them to tune any speed node in the pack (or any other pack's), and to see which settings are worth keeping. <!--zld-tags-->Added in pack 1.0.0.<!--/zld-tags-->

How to use it:

1. Put **Speed Timer** last in the model chain, right before the sampler or guider. In a two-stage workflow put one on each stage; the probe adds them up.
2. Wire the sampler's final latent (and, if you like, the decoded frames or audio) into **Speed Error Probe**. Give it a `reference_name` for this prompt + seed + size, e.g. `h3.fox.s42`.
3. Run once with every speed node bypassed. In `auto` mode the first result under a name is stored as the reference (`output/zld_speedref/<name>.safetensors`).
4. Turn the speed nodes back on and run each setting with its own `log_tag` (the same tag on the speed nodes, the timer and the probe). Each run logs speed-up, the combined compute fraction of the speed nodes, and the error.
5. **Speed Pareto View** reads those rows back and plots them, one point per tag, with the Pareto front in green: the settings no other setting beats on both axes.

What the probe measures:

- **Latent**: relative L2 error, cosine similarity, PSNR over the reference's range, the error split into low frequency (4×4 average) and high frequency (the rest), and the worst frame for video. Every part of an audio-video latent (LTX-2, MiniMax H3) gets its own numbers.
- **Pixels** (with `images`): PSNR, SSIM on luma and mean absolute difference, on up to 16 evenly spaced frames stored at most 1024 px on the long side, plus the worst frame's SSIM.
- **Audio** (with `audio`): SNR and the mean log-spectral difference in dB over the bins within 80 dB of the loudest.
- **Speed**: sampling seconds with a GPU sync at both ends, diffusion-model calls, peak VRAM, and the speed-up against the reference run's own timing. The timing covers sampling only, not text encoding or VAE decoding.

The error map output shows where the result differs: in pixels when frames are given, otherwise in the latent (8× upscaled). Its colours are scaled to the 99th percentile of the difference.

Checks, tiny random models only: the timer leaves outputs bit-identical; repeating a run measures zero error on MOSS, MiniMax H3, LTX-2 (both latent parts) and ACE-Step 1.5; a Grouped Residual Cache run under the same tag is picked up with compute fraction 0.5; known image noise gives the expected PSNR; a corrupted last frame shows up as the worst frame; audio SNR matches the added noise; references can't be written outside their folder. Real-model numbers are still to be collected.

<img src="../diagrams/speed-measurement.svg" alt="Speed measurement wiring diagram" width="100%">

**Example workflow:** [speed-measurement.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/speed-measurement.json)

**Speed Timer**

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| model | MODEL | The model the sampler uses, after every speed node. | — |
| log_tag | text (empty, optional) | Tag shared with the probe and the speed nodes. With a tag, each sampling run also writes a `SpeedTimer` row (seconds, model calls, peak VRAM) to `output/zld_runs/<tag>.jsonl`. | Empty = the probe still picks up the timing if its tag is empty too. |
| label | text (empty, optional) | Name printed with the timing, e.g. "stage 1". | — |

**Speed Error Probe**

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| samples | LATENT | The sampler's final latent. Passed through unchanged. | — |
| reference_name | text (empty) | The reference's name: one per prompt + seed + size. Letters, digits, `. _ -` only. | — |
| mode | auto / store_reference / measure (auto) | auto: store the result as the reference if none exists under the name, else measure. store_reference: (over)write the reference. measure: compare only. | Use store_reference to refresh a reference after changing the prompt or model. |
| reference | LATENT (optional) | Compare against this latent instead of a stored reference (latent numbers only). | — |
| images | IMAGE (optional) | Decoded frames, for pixel PSNR / SSIM and a pixel error map. | — |
| audio | AUDIO (optional) | Decoded audio, for SNR and spectral difference. | — |
| log_tag | text (empty, optional) | One tag per setting you test. Writes one `SpeedErrorProbe` row per run. | — |

**Speed Pareto View**

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| tags | text | Tags to plot, one per line or comma separated; `*` and `?` work, e.g. `h3.*`. Each tag is one point (its runs are averaged). | — |
| x_axis | speedup, compute_fraction, sample_s, … (speedup) | Speed axis. | compute_fraction shows the work saved even where the wall clock doesn't (e.g. reference backends). |
| y_axis | latent_rel_l2, latent_high_rel, latent_low_rel, img_psnr, img_ssim, img_mad_pct, aud_snr_db, aud_spec_db (latent_rel_l2) | Error axis. Which direction is better is handled per metric. | high/low split: which part of the image a setting damages. |
| last_runs | 0–10000 (0) | Average only each tag's last n runs. 0 = all. | — |

---------------------

### RACE Cache (SGVE + RAIC)

<!--zld-tags--><img alt="node v1.1.0" src="https://img.shields.io/badge/node%20version-1.1.0-57606a?style=flat-square"><details><summary>Update history</summary><ul><li><b>1.1.0</b> (2026-12-18): Refresh rules <code>pace anchors</code> (a PACE Anchors table) and <code>darc</code> (Defect-Adaptive Reanchoring), with optional <code>pace_anchors</code>, <code>darc_budget</code> and <code>darc_span</code> inputs. Defaults unchanged.</li></ul></details><!--/zld-tags-->

`ZLD/model_patches`. Skips whole model calls, after [RACE](https://arxiv.org/abs/2612.21869). On a skipped step the output is not simply reused. State-guided extrapolation (SGVE) moves along the secant of the last two real calls in (latent, output) space, by how far the latent has moved along that secant. At the next real call, refresh-anchored correction (RAIC) estimates the error the skipped steps made and folds it into this step's update. The refresh rule is either fixed (`interval`) or spectral: SeaCache's spectral filter over the noisy latent, with a real call whenever the accumulated relative change passes `threshold`. The first and last steps always run. <!--zld-tags-->Added in pack 1.1.0.<!--/zld-tags-->

The official code has no licence, so this follows the paper. Our distance is not the paper's, so its thresholds do not transfer: the default 0.25 was set on a synthetic flow trajectory, and the console prints the per-step distances so you can set it from a real run. AV latents (LTX-2, MiniMax H3) keep separate video and audio fits, and each CFG branch keeps its own history. Checks, tiny random models only: SGVE is exact on an affine field (5e-7); on a curved ODE the final error was 0.705 with plain reuse, 0.202 with SGVE and 0.129 with SGVE + RAIC; with `interval` 1 the output equals the plain model on all 8 test models; with skipping, RACE beats plain reuse on every model (Krea 2 0.0166 → 0.0082, Qwen-Image 2.1 0.0083 → 0.0010).

Two more refresh rules. `pace anchors` runs the model on a fixed table of steps from [PACE Anchors](#pace-anchors), placed where the image is still taking shape. `darc` is [DARC](https://arxiv.org/abs/2612.29444) (Defect-Adaptive Reanchoring; its controller is ported from the authors' Apache-2.0 code). DARC brings its own forecast: hold the last output and move part of the way along the secant through the last two real outputs, with the share refitted at every real call. It also decides when to call the model from its own measured error. Each real call checks how far the forecast made for that step was off. That error, scaled by the step size and by how far the state has drifted off the forecast line, adds up until it passes `darc_budget`, and then the model runs. `darc_span` caps how many steps in a row are forecast. With `darc`, sgve, raic and threshold are not used, and the console prints the call pattern (E = model call, T = forecast) so you can tune the budget. Checks, tiny random models only: with a tiny budget every step runs and the output equals the plain model; with a large budget the span cap holds, and the first three steps and the last run in full.

<img src="../diagrams/race-cache.svg" alt="RACE Cache wiring diagram" width="100%">

**Example workflow:** [race-cache.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/race-cache.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| model | MODEL | Any model. AV latents (MiniMax H3, LTX-2) keep separate video and audio fits; each CFG branch keeps its own history. | — |
| refresh_rule | spectral / interval / pace anchors / darc (spectral) | spectral: SeaCache's spectral filter on the noisy latent; the model runs when the accumulated relative change reaches the threshold. interval: the model runs every `interval` steps. pace anchors: the steps of a PACE Anchors table (connect `pace_anchors`). darc: DARC's own forecast and error-driven calls. | — |
| threshold | 0.0–5.0 (0.25) | Spectral rule: accumulated change that forces a real model call. | 0 = every step runs. Higher = more skipped steps, more error. |
| interval | 1–20 (2) | Interval rule: a real call every this many steps. | 1 = no skipping. |
| max_reuse | 1–20 (3) | Most steps in a row that may skip the model. | Lower = safer, slower. |
| sgve | on / off (on) | State-guided extrapolation of skipped outputs. | Off = reuse the last output (plain caching). |
| raic | on / off (on) | Refresh-anchored correction at each real call. Exact for Euler-type samplers, approximate for multistep ones. | Off = no correction. |
| log_tag | text (empty, optional) | If set, each run appends a JSON summary to `output/zld_runs/<tag>.jsonl` for the comfy-compare runner ([run-log interface](../../RUNLOG.md)). | Empty = console only. |
| pace_anchors | PACE_ANCHORS (optional) | The anchor table for refresh rule `pace anchors`. | — |
| darc_budget | 0.0001–10 (0.1, optional) | DARC: error budget that triggers a model call. | Higher = fewer calls, more error. The authors' code defaults to 0.1; the paper uses 0.003–0.012 on its world models. |
| darc_span | 2–100 (10, optional) | DARC: at most this many steps from one model call to the next. | Paper: 10 (5 in one setting). Lower = safer. |

Best with single-call samplers (euler, res_multistep, dpmpp_2m); extra sub-step calls of multi-call samplers always run in full.

---------------------

### Spectral Tracing

`ZLD/sampling/samplers` and `ZLD/utils`. Starts sampling on a small latent and grows it during the run, after [Spectral Tracing](https://arxiv.org/abs/2612.12113). Coarse structure forms first and fine detail last, so early steps do not need the full grid. At every step the sampler estimates this sample's full-size power at the current latent's Nyquist frequency from the frequencies it can already see. When that power rises above the next step's noise floor, the latent grows to the first size whose Nyquist power is still below the floor. The growth uses SPEED's DCT noise expansion with retiming, so the state stays on the noise schedule. Smooth prompts stay small longer than detailed ones.

The official code and ComfyUI node are announced but not released; this follows the paper's Algorithm 1. The estimator needs per-model statistics: **Spectral Tracing Calibrate** measures them once per model and output size from finished generations (VAE round trips), and **Spectral Tracing Load Calibration** loads them by name. Without a calibration a per-sample fallback fit is used, which grows later and saves less. `force_full_sigma` is not in the paper: it grows to full size by that sigma if the estimate never fired. Checks, tiny random models only: the noise floor and the DCT expansion invert exactly (1e-14); on synthetic spectra the calibrated estimate's log-power error was 0.32 against 1.16 for the fallback; the sampler runs and grows on Krea 2 and Qwen-Image 2.1. Plain image and video latents only; AV latents are not supported.

<img src="../diagrams/spectral-tracing.svg" alt="Spectral Tracing wiring diagram" width="100%">

**Example workflow:** [spectral-tracing.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/spectral-tracing.json)

---------------------

#### Spectral Tracing Sampler

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

**Example workflow:** [spectral-tracing.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/spectral-tracing.json)

<!--zld-tags-->Added in pack 1.1.0.<!--/zld-tags-->

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| noise / guider / sampler / sigmas | NOISE / GUIDER / SAMPLER / SIGMAS | As for SamplerCustomAdvanced. Single-call samplers (euler, res_multistep) match the paper. | — |
| latent_image | LATENT | The full-size latent (the output size). | — |
| start_scale | 0.05–1.0 (0.25) | Side of the first latent as a share of the full side (paper: 1/4). | Lower = cheaper early steps; too low loses layout. |
| delta | 0.001–0.1 (0.01) | Velocity-error tolerance that sets the noise floor (paper and SPEED: 0.01). | Higher = grows later, faster, with a risk of edge halos above about 0.02. |
| side_step | 2–64 (2) | Smallest side change in latent pixels. With a calibration, only its calibrated sides are tested. | — |
| force_full_sigma | 0.0–1.0 (0.1) | Safety guard: grow to full size by this sigma if the estimate never fired. | 0 = off. |
| calibration | SPECTRAL_CALIB (optional) | From Calibrate or Load Calibration. | Without it the fallback estimator is used. |

Outputs: `latent` (full size) and `report` (sizes and the steps where it grew).

---------------------

#### Spectral Tracing Calibrate

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

**Example workflow:** [spectral-tracing.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/spectral-tracing.json)

<!--zld-tags-->Added in pack 1.1.0.<!--/zld-tags-->

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| vae | VAE | The model's VAE. | — |
| latents | LATENT | Finished full-size generations from the model you will trace, at the output size you will use (paper: 600; 50+ gives usable maps). | More = smoother maps. |
| name | text (klein-2048) | Saved as `output/zld_spectral/<name>.json`. | — |
| start_scale | 0.05–1.0 (0.25) | Smallest side to calibrate, as a share of the full side. | — |
| side_step | 2–64 (8) | Calibrated sides from start to full in this step (each costs one VAE encode per sample; the paper used 2). | Lower = finer growth choices, slower calibration. |
| delta | 0.001–0.1 (0.01) | Tolerance stored with the calibration. | — |

---------------------

#### Spectral Tracing Load Calibration

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

**Example workflow:** [spectral-tracing.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/spectral-tracing.json)

<!--zld-tags-->Added in pack 1.1.0.<!--/zld-tags-->

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| name | text (klein-2048) | Name of a calibration saved by Spectral Tracing Calibrate. | — |

---------------------

### Draft the Gap Sampler

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/samplers` and `ZLD/utils`. Skips model calls in samplers that rebuild every state from a clean estimate plus fresh noise (MiniMax H3's distilled 8-call schedule, LCM-style samplers), after [Draft the Gap](https://arxiv.org/abs/2612.26392). In the middle of such a run the clean estimate barely changes from one call to the next, but plain reuse drifts because it ignores the fresh noise each call adds. A tiny linear head, fitted on your own runs, predicts the skipped clean estimate from the last estimate, its change, the current state and the next noise draw. On H3 that is 2,304 numbers per head, and a run takes 6 model calls instead of 8 (calls 5 and 6 are skipped). <!--zld-tags-->Added in pack 1.2.0.<!--/zld-tags-->

Use it in two phases. In `record` mode the sampler gives the same result as the stock `lcm` sampler and adds each run to the head's statistics (the paper fitted 32 runs; a handful of prompts you actually use is a good start). Switch to `draft` once **Draft the Gap Head Info** shows the fitted head beating plain reuse. `matched reuse` is the paper's control: same skipped calls, last estimate reused. The head is a small safetensors file in `output/zld_draftgap/`, one per name, so keep separate heads for different models, sizes or step counts.

What differs from the paper: the paper also gives H3's audio stream its own time value during the gap; ComfyUI runs audio on the video schedule, so the audio estimate is reused at the stock time. Checks, tiny random models only: `record` matches the stock `lcm` sampler exactly; on a synthetic test the fitted head's error to the full run was 5.7e-5 against 0.19 for plain reuse; `draft` makes 6 calls of 8.

<img src="../diagrams/draft-the-gap.svg" alt="Draft the Gap wiring diagram" width="100%">

**Example workflow:** [draft-the-gap.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/draft-the-gap.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| mode | record / draft / matched reuse / full (no record) (record) | Record full runs into the head, skip calls with the head, the reuse control, or plain full runs. | Record first, then draft. |
| head_name | text (h3_draft) | The head file, `output/zld_draftgap/<name>.safetensors`. | One per model, size and step count. |
| gap_start | 3–200 (5) | First skipped call, counting from 1. | Paper on H3's 8 calls: 5. Earlier gaps save the same calls where the estimate still moves more. |
| skip_calls | 1–2 (2) | Calls skipped. | 2 is the paper; 1 skips one call and is safer. |
| calibration | midpoint (paper) / none / full transport (midpoint) | Pulls the head's output toward the per-channel statistics of real estimates. | None = plain fit; full transport matches them exactly. |
| ridge | 0–1 (0.001) | Regularisation of the fit. | Raise with few recorded runs. |
| log_tag | text (empty) | Appends each run's call count and mode to `output/zld_runs/<tag>.jsonl`. | — |
| **outputs** | SAMPLER | Use with SamplerCustom / SamplerCustomAdvanced. | — |

---------------------

#### Draft the Gap Head Info

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

**Example workflow:** [draft-the-gap.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/draft-the-gap.json)

<!--zld-tags-->Added in pack 1.2.0.<!--/zld-tags-->

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| head_name, calibration, ridge | as on the sampler | The head to report on and how it would be fitted. | — |
| **outputs** | report | Recorded runs and sites, and the training error of plain reuse, the ridge fit and the calibrated head. | Draft once the head is clearly below reuse. |

---------------------

### PACE Calibrate / PACE Anchors

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/samplers` and `ZLD/model_patches`. Decides which steps a cache must run in full, after [PACE](https://arxiv.org/abs/2612.29356). A cache node runs the model on some steps (anchors) and forecasts the rest. PACE puts the anchors where the image is still taking shape. It measures, at every step, how fast the Fourier phase of the predicted clean image bends (phase carries structure; the lowest frequencies are left out). The steps are then split into intervals with equal amounts of that bending, and the anchors go at the interval boundaries. Where the image changes most, anchors are dense; where it only sharpens, they are sparse. <!--zld-tags-->Added in pack 1.3.0.<!--/zld-tags-->

Use it in two steps. Wrap your sampler with **PACE Calibrate** and do a few normal runs; the paper uses 6, once per model. Each run adds its profile to `output/zld_pace/<name>.json`. Then **PACE Anchors** turns the profile into an anchor table for a step count and a budget of full calls. Connect it to **Grouped Residual Cache** (`pace_anchors` input) or to **RACE Cache** (refresh rule `pace anchors`). A profile recorded at one step count also works at another (it is resampled, and the report says so). Checks: on a synthetic trajectory with a phase jump, the anchors gather around the jump; with an anchor table, RACE Cache makes exactly the listed calls.

<img src="../diagrams/pace-calibrate.svg" alt="PACE Calibrate wiring diagram" width="100%">

**Example workflow:** [pace-calibrate.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/pace-calibrate.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| sampler | SAMPLER | The sampler to record (it runs normally, with no caching). | — |
| profile_name | text (my_model) | The profile file, `output/zld_pace/<name>.json`. Runs accumulate. | One per model. |
| kappa | 0–1 (0.06) | Frequencies below this normalised radius are left out (their phase barely moves). | Paper: 0.06 for every model. |
| **outputs** | SAMPLER | Use with SamplerCustom / SamplerCustomAdvanced. | — |

---------------------

#### PACE Anchors

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

<img src="../diagrams/pace-anchors.svg" alt="PACE Anchors wiring diagram" width="100%">

**Example workflow:** [pace-anchors.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/pace-anchors.json)

<!--zld-tags-->Added in pack 1.3.0.<!--/zld-tags-->

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| profile_name | text (my_model) | The profile written by PACE Calibrate. | — |
| steps | 3–1000 (50) | Steps of the run the table is for. | — |
| budget | 2–1000 (8) | How many steps run the model in full. | Paper: 8 of 50 (6.25× fewer full calls). Lower = faster, more forecast error. |
| warmup | 0–100 (3) | First steps that always run, so the cache can start its forecast. | Paper: 3 for first-order forecasts. |
| **outputs** | pace_anchors, report | The anchor table, and the steps it chose. | — |

---------------------

### MICA Sampler

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling` and `ZLD/model_patches`. Runs most steps at a quarter or half of the size, after [MICA](https://arxiv.org/abs/2612.27995). Early steps only lay out the scene, so they run on a small latent. The size doubles at each stage boundary. The noisy state is carried up with variance-compensated upsampling: plain 2× upsampling makes the noise of each 2×2 block identical, so block noise is added to make it white again. That moves the noise level back a little, and the next stage starts there. Where the boundaries fall comes from the curvature of the run, measured once on a short low-resolution run. The low stage ends where the drift of the clean estimate's centre of mass says the layout has formed. The few full-size steps are spaced so that each covers the same amount of curvature. The paper reports Wan 2.1 at 39 + 5 + 6 steps across three sizes. <!--zld-tags-->Added in pack 1.3.0.<!--/zld-tags-->

**MICA Sparse Attention** is the paper's second half. On the first step it measures how spread out each layer's attention is, from sampled queries. The most spread-out layers stay dense; the others run block-sparse attention. The paper's sparse operator needs fine-tuning, so here the training-free QUASAR block-sparse attention with recovery is used instead. Under MICA Sampler it only switches on for the full-size stage. Flow models only: Wan, LTX-2, MiniMax H3, Flux, Qwen-Image, Krea 2. On LTX-2 and H3 the audio keeps its length and gets the same noise step. The curvature profile can be saved per model (`profile_name`), so it is measured only once. Checks, tiny random models only: the upsampled noise is white (unit variance, uncorrelated inside a block); the global schedule lands exactly on the computed boundary; with a saved profile no profiling calls are made.

<img src="../diagrams/mica-sampler.svg" alt="MICA Sampler wiring diagram" width="100%">

**Example workflow:** [mica-sampler.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/mica-sampler.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| noise, guider, sampler | as SamplerCustomAdvanced | The run. | Single-step samplers (euler) suit the short stages best. |
| latent_image | LATENT | The FULL-size latent. Generation starts at 1/2 (two stages) or 1/4 (three stages) of it. | — |
| total_steps | 2–1000 (50) | Steps of the global schedule the low stage is cut from. | Paper: 50. |
| stage_steps | text (39,5,6) | Steps per stage, low to full size; two or three numbers. | Paper: Wan 2.1 `39,5,6`, LingBot `44,6`. Fewer full-size steps = faster; keep at least 4. |
| profile_name | text (empty, optional) | Save and reuse the curvature profile as `output/zld_mica/<name>.json`. | Empty = measured on every run. |
| profile_steps | 4–200 (24, optional) | Low-resolution calls of the profiling run (only without a saved profile). | — |
| **outputs** | latent, report | The full-size latent; stage sizes, boundaries and calls. | — |

---------------------

#### MICA Sparse Attention

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

**Example workflow:** [mica-sampler.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/mica-sampler.json)

<!--zld-tags-->Added in pack 1.3.0.<!--/zld-tags-->

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| model | MODEL | The video or image model. | — |
| dense_layers | 0–200 (4) | Layers with the most spread-out attention keep full attention. | Paper: 4. More = closer to the plain model, slower. |
| keep_fraction | 0.01–1 (0.1) | Share of key blocks each query block attends to exactly in the other layers; the rest enter through block summaries. | Paper: 0.1. Higher = more exact, slower. |
| sample_queries | 64–65536 (2048) | Queries sampled per layer for the measurement. | Paper: 2048. |
| min_tokens | 0–10M (4096) | Attention with fewer tokens stays dense. | — |
| block_size | 16–1024 (128) | Block size of the sparse attention. | — |
| backend | reference / flex / auto (auto) | flex = FlexAttention block mask (the fast path on a GPU); reference = exact gathers, for checking quality. | — |
| **outputs** | MODEL | Use under MICA Sampler, or on its own (then it is sparse on every step after the first). | — |

---------------------

### Masked Token Thinning (H3)

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/model_patches`. Faster masked edits on MiniMax H3 (inpainting, clothing swaps, object replacement). In a masked edit only the masked area is regenerated and the rest is pasted back from the source, yet every block still runs every background token. This patch keeps every token in and around the mask and only a share of the far background, on a fixed 4×4 dither, inside a middle range of blocks. Text, reference, condition and audio rows are never dropped. The shortened sequence keeps each row's own position and modulation, so no retraining is needed. Early blocks (layout) and late blocks (detail), and the first and last steps, run the full grid. <!--zld-tags-->Added in pack 1.4.0.<!--/zld-tags-->

A dropped background token either passes through unchanged (`freeze`) or, by default, gets the change that the same token received across those blocks on the last full step (`reuse_delta`). Its background keeps evolving, just one step behind. Protection spreads to neighbouring latent frames, so fast motion near the mask keeps its context. The mask comes from your inpaint or noise-mask node through the sampler's video denoise mask, or from the optional `mask` input. The idea comes from [knoic/ComfyUI-H3-MaskAcceleration](https://github.com/knoic/ComfyUI-H3-MaskAcceleration); this is an independent implementation with the delta reuse, soft fall-off, temporal protection and run log added. With `log_tag` set, the run log's `compute_fraction` is the share of rows that actually ran in the thinned range.

<img src="../diagrams/masked-token-thinning.svg" alt="Masked Token Thinning wiring diagram" width="100%">

**Example workflow:** [masked-token-thinning.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/masked-token-thinning.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| model | MODEL | MiniMax H3 (video or image). | — |
| background_keep | 0.0625–1, step 1/16 (0.25) | Share of far-background tokens that still run the middle blocks. | Lower = faster, more drift in the background (which the edit pastes back anyway). 1 = off. |
| margin_tokens | 0–32 (1) | Tokens around the mask that always run. One token is 32×32 image pixels on H3. | Raise if seams or cuffs flicker. |
| fade_tokens | 0–32 (5) | Width of the soft fall-off from full density down to background_keep. | 0 = hard edge, fewest tokens. |
| temporal_radius | 0–8 (1) | Latent frames on each side that also protect a frame's mask. | Raise for fast motion. |
| start_percent, end_percent | 0–99 (10), 1–100 (90) | The thinned block range, as a share of network depth. | A narrower range = closer to the full model, slower. |
| full_first_steps, full_last_steps | 0–100 (1, 1) | Steps at the start and end that run every token. | Keep at least 1 first step for reuse_delta; 0 last steps for single-step sampling. |
| skipped_rows | reuse_delta / freeze (reuse_delta) | What a dropped token gets across the thinned blocks. | freeze uses less memory; reuse_delta keeps the background moving. |
| mask | MASK (optional) | Area to protect (white = keep detail): one mask, one per latent frame, or one per pixel frame. | Empty = the sampler's video denoise mask. |
| invert_mask | on / off (off) | Swap protected and background areas. | — |
| fade_curve | cosine / linear (cosine) | Shape of the fall-off. | — |
| per_frame_mask | on / off (on) | Each latent frame uses its own mask. | Off = the union over the clip: protects the whole motion path, saves less. |
| log_tag | text (optional) | Run log name, see [Run logs](../../README.md#run-logs-external-interface). | — |
| **outputs** | MODEL | The patched model. | — |

---------------------

### Budget Cache (PRICE + Holt)

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.1.0" src="https://img.shields.io/badge/node%20version-1.1.0-57606a?style=flat-square"><details><summary>Update history</summary><ul><li><b>1.1.0</b> (2026-12-30): Optional <code>max_consecutive</code>: a cap on skipped steps in a row. At 0 nothing changes.</li></ul></details><!--/zld-tags-->

`ZLD/model_patches`. Skips sampling steps on an exact budget: `full_steps` 12 means twelve steps run the model, whatever the prompt. It joins two papers. [PRICE](https://arxiv.org/abs/2612.33015) ([code](https://github.com/Westlake-AGI-Lab/PRICE)) decides which steps to skip while sampling: it compares how far the latent has moved since the last full step with how much an error made now would grow by the end. [HoltSeer](https://arxiv.org/abs/2612.34558) ([code](https://github.com/Alibaba-VELLDEPTH/HoltSeer)) supplies the skipped output: a smoothed trend of the last three outputs. <!--zld-tags-->Added in pack 1.5.0.<!--/zld-tags-->

**Calibration is automatic.** The first run on a new sigma schedule is a normal, uncached run, and what it records is saved. Every later run on that schedule is cached, and changing `full_steps` needs no new calibration.

It works on any model. The conditional and unconditional passes share each decision. It does not combine with another step cache on the same model. Tested on tiny random models, not yet on real checkpoints.

<img src="../diagrams/budget-cache.svg" alt="Budget Cache wiring diagram" width="100%">

**Example workflow:** [budget-cache.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/budget-cache.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| model | MODEL | Any model. The cond / uncond branches share the decision of each step and keep their own output history. | — |
| full_steps | 1–400 (12) | Exactly this many sampling steps run the model; the rest are skipped. Steps 1, 2, 3 and the last always run, so the smallest useful value is 4. `max_consecutive` can add steps. | Lower = faster and further from the uncached picture. |
| planner | price / uniform (price) | price: skips the steps where the latent has moved least relative to how much an error there would grow. Needs one uncached run per sigma schedule, which it does by itself the first time. uniform: evenly spaced skips, no calibration run. | — |
| reuse | output forecast (Holt) / output hold / block residual (PRICE) (output forecast (Holt)) | What a skipped step uses. output forecast: smoothed trend of the last three outputs (HoltSeer); skips the whole model call. output hold: the last output unchanged. block residual: PRICE's own choice, the embedder and final layer still run and only the block stack is skipped; needs a model with a plain block list. | — |
| profile | text (auto), optional | Name of the calibration profile (saved in `output/zld_budget/`). Profiles are kept apart by model class and by the exact sigma schedule already; give a name per checkpoint or LoRA setup if you switch between them. | — |
| calibration_runs | 1–16 (1) | Uncached runs to record before caching starts. | 1 is enough to begin; more prompts give a steadier plan. |
| calibrate_again | on / off (off) | Ignore the saved profile and record a new one in the next run. Turn it off again afterwards. | — |
| max_consecutive | 0–20 (0) | Skip cap: the most steps in a row that may be skipped. When the planner wants more, one full step is run in between, which can add steps to the budget (the console says how many). | Lower = steadier, slower. 0 = no cap. |
| log_tag | text (empty), optional | If set, each sampling run appends a JSON summary of this node's own numbers to `output/zld_runs/<tag>.jsonl` for the comfy-compare runner ([run-log interface](../../RUNLOG.md)). | Empty = console only. |
| **outputs** | MODEL | The patched model. | — |

---------------------

### Hold Schedule Cache (DARTCache / Fresh-or-Hold)

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/model_patches`. Skips steps on a fixed schedule planned from one uncached run, which it records by itself the first time. A skipped step repeats the last output. <!--zld-tags-->Added in pack 1.5.0.<!--/zld-tags-->

- **dart** ([DARTCache](https://arxiv.org/abs/2612.31063), [code](https://github.com/yiming-l21/DARTCache)): places the full steps so that each interval covers an equal share of the output's change. When the same profile also holds the reverse schedule (inversion, then edit), the budget is divided between the two passes.
- **risk / distributed / localized** ([Fresh-or-Hold](https://arxiv.org/abs/2612.30296)): splits the run into ten equal parts, ranks them by how much holding would hurt, and holds only in the calmest ones. The paper studies molecule samplers; on pictures, video and sound this is an experiment.

For a set number of model calls, start with [Budget Cache](#budget-cache-price--holt), which adapts to each prompt. This node gives the same schedule every time, which makes comparisons fair and suits inversion edits. Tested on tiny random models, not yet on real checkpoints.

<img src="../diagrams/hold-schedule-cache.svg" alt="Hold Schedule Cache wiring diagram" width="100%">

**Example workflow:** [hold-schedule-cache.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/hold-schedule-cache.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| model | MODEL | The model to patch. | — |
| schedule | dart / risk / distributed / localized (dart) | dart (DARTCache): full_steps model calls, placed so each interval covers an equal share of the output change. risk / distributed / localized (Fresh-or-Hold): hold only in the calmest parts of the run. risk = lowest total risk, distributed = holds spread evenly, localized = holds packed in the shortest stretch. | — |
| full_steps | 2–400 (14) | dart only: how many steps run the model. The first and last always run. | — |
| calm_share | 25% / 50% / 75% (50%) | Fresh-or-Hold only: the share of the run (in ten equal parts, calmest first) where holding is allowed. | Larger = faster. |
| max_hold | 1–10 (3) | Fresh-or-Hold only: most steps in a row that reuse the last output. | The paper tries 2 to 5. |
| share_with_inversion | on / off (on) | dart only: when the same profile also holds the reverse schedule (an inversion pass before an edit), 2 x full_steps are divided between the two passes where they help most. | — |
| profile | text (auto), optional | Name of the calibration profile (saved in `output/zld_budget/`). Profiles are kept apart by model class and by the exact sigma schedule already; give a name per checkpoint or LoRA setup if you switch between them. | — |
| calibration_runs | 1–16 (1) | Uncached runs to record before caching starts. | — |
| calibrate_again | on / off (off) | Ignore the saved profile and record a new one in the next run. Turn it off again afterwards. | — |
| log_tag | text (empty), optional | If set, each sampling run appends a JSON summary of this node's own numbers to `output/zld_runs/<tag>.jsonl` for the comfy-compare runner ([run-log interface](../../RUNLOG.md)). | Empty = console only. |
| **outputs** | MODEL | The patched model. | — |

---------------------

### SPADE Sparse Attention

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.1.0" src="https://img.shields.io/badge/node%20version-1.1.0-57606a?style=flat-square"><details><summary>Update history</summary><ul><li><b>1.1.0</b> (2026-12-30): Optional <code>blockfit</code>: adjusts the block summaries to a few fully computed queries (BlockFit). Off by default; nothing changes then.</li></ul></details><!--/zld-tags-->

`ZLD/model_patches`. Training-free sparse attention for long videos, after [SPADE](https://arxiv.org/abs/2612.33740). Every row computes the same number of key blocks exactly: its own, the two neighbours, and the best matching others. Each skipped block still counts through one summary. Unlike plain block averages, the summary is weighted toward what the attention head is looking for on average, so a block with a few important tokens is not washed out. With `check` on, 64 random tokens of every call are also computed exactly, and a call that is too far off gets more blocks or runs in full. <!--zld-tags-->Added in pack 1.5.0.<!--/zld-tags-->

It shares its engine with [QUASAR Sparse Attention](#quasar-sparse-attention); prompt, reference and sound rows of MiniMax H3 stay exact. The paper's CUDA kernel is not public, so the fast path here is PyTorch FlexAttention. **For pure speed, compare with ComfyUI's own Model Sparse Attention node first:** it has dedicated kernels, while this node adds the weighted summaries and the safety check. Tested on tiny random models, not yet on real checkpoints.

**BlockFit** ([paper](https://arxiv.org/abs/2612.46412)), the switch `blockfit`: on each sparse call, a few spread-out queries are also computed in full, and the block averages are adjusted until those come out right. In the paper this brings Wan 2.2 closer to the full result by about 1 dB at the same sparsity, with no clear slowdown. It can't repair a badly chosen block.

<img src="../diagrams/spade-sparse-attention.svg" alt="SPADE Sparse Attention wiring diagram" width="100%">

**Example workflow:** [spade-sparse-attention.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/spade-sparse-attention.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| model | MODEL | Video models with long token sequences: Wan, MiniMax H3, LTX-2, large images. | — |
| sparsity | 0–0.99 (0.9) | Share of the video's token pairs that are not computed exactly. | The paper goes to 0.95 to 0.97 on 10-second Wan 2.1 clips; stay lower for short clips, which have fewer blocks to choose from. |
| dense_first_percent | 0–1 (0.2) | Steps at the start that run in full. | Paper: the first 4 of 20. |
| dense_layers | text (0) | Layers that always run in full, e.g. | 0 or 0,1,38-39. Paper: the first one. |
| tiles | on / off (off) | Group tokens into 4 x 4 x 4 space-time tiles before cutting blocks, instead of runs along a row. Not in the paper; compare with probe_every. | — |
| check | on / off (off) | Compare 64 random tokens of every call with the exact answer. A call that is too far off gets twice the blocks, up to three times, then runs in full. | About 5% extra time in the paper's own kernel. |
| backend | auto / reference / flex (auto) | flex = torch FlexAttention, the path that can be faster. reference = correct everywhere but usually slower than full attention. auto = flex on CUDA, reference elsewhere. | — |
| min_tokens | 16–4194304 (4096) | Shorter sequences run in full. | — |
| block | 16–1024 (64) | Tokens per block. | Paper: 64. |
| anchor | 0–2 (1) | Where the skipped blocks are summarised: 1 = at the head's average query (SPADE), 0 = plain averages (as in QUASAR and Sol-Attn). | — |
| tolerance | 0.01–2 (0.4) | check: relative error above which a token counts as failed. | — |
| max_failing | 0.08–1 (0.2) | check: accepted share of failed tokens. With 64 probes nothing below 0.07 can ever pass. | — |
| probe_every | 0–100000 (0) | Every n-th sparse call, measure the error on 256 tokens and print it at the end of the run. | 0 = off. |
| log_tag | text (empty), optional | If set, each sampling run appends a JSON summary of this node's own numbers to `output/zld_runs/<tag>.jsonl` for the comfy-compare runner ([run-log interface](../../RUNLOG.md)). | Empty = console only. |
| timing | on / off (off) | Measure the time spent in attention. | — |
| chunk_mb | 16–65536 (512) | reference backend: memory per chunk. | — |
| blockfit | on / off (off) | BlockFit: on every sparse call, compute a few spread-out queries in full and adjust each head's block summaries to them, keeping the change only where the error on those queries drops. Works with any backend. | — |
| **outputs** | MODEL | The patched model. | — |

---------------------

### TES Sparse Attention

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/model_patches`. Training-free sparse attention, after [TES-Attn](https://arxiv.org/abs/2612.39026). Neighbouring queries are grouped along a curve through space and time. Each group reads the most useful fifth of the video tokens exactly, and every other token through two stand-ins per small cell, one for each end of the cell's main direction. A query that cares about one side of a cell still gets that side's values. The selection is kept for several steps. <!--zld-tags-->Added in pack 1.7.0.<!--/zld-tags-->

`head_budget` is an addition of this pack: it spreads the exact tokens over the attention heads the way [Astra Sparse Attention](#astra-sparse-attention) does. Text and sound tokens of MiniMax H3 stay exact. There is no public code; this is written from the paper. **For pure speed, compare with ComfyUI's own Model Sparse Attention node first**, which has dedicated kernels. Tested on tiny random models, not yet on real checkpoints.

<img src="../diagrams/tes-sparse-attention.svg" alt="TES Sparse Attention wiring diagram" width="100%">

**Example workflow:** [tes-sparse-attention.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/tes-sparse-attention.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| model | MODEL | Video models with long token sequences: Wan, MiniMax H3, LTX-2, large images. | — |
| density | 0.01–1 (0.2) | Share of the video tokens every group of queries reads exactly. The rest is read through two stand-ins per cell. | Paper: 0.2 on Wan 2.1 and MiniMax H3. Lower is faster and less faithful. |
| dense_first_percent | 0–1 (0.18) | Steps at the start that run in full. | Paper: the first 9 of 50. |
| dense_layers | text (0) | Layers that always run in full, e.g. 0 or 0,1,38-39. | Paper: the first one. |
| refresh_every | 0–1000 (0) | Steps the chosen tokens are kept before they are picked again. | 0 = 40% of the sparse steps, close to the paper. 1 = pick on every step: slower, closer to full attention. |
| head_budget | on / off (off) | Measure on the last full step how much each head gains from exact tokens and spread the same total accordingly (the Astra-Attn idea). Needs dense_first_percent above 0. Not in the TES paper. | — |
| min_tokens | 16–4194304 (4096) | Shorter sequences run in full. | — |
| stand_ins | pairs / means (pairs) | pairs = two tokens per cell that follow what the query prefers (the paper). means = one average per cell, for comparison. | — |
| candidates | 1–16 (3) | How many times more tokens are looked at one by one than are kept. | Paper: 3. 1 = no second look, faster and clearly worse in the paper. |
| group | 16–1024 (128) | Queries that share one choice of tokens. | Paper: 128. |
| cell | text (auto), optional | Size of a cell as frames x height x width in tokens. auto = 2x4x8, and 1x8x8 on MiniMax H3 and images. | — |
| index_gb | 0–512 (8) | System memory for remembered choices. Layers that don't fit pick again on every step. | — |
| probe_every | 0–100000 (0) | Every n-th sparse call, measure the error on 256 tokens and print it at the end of the run. | 0 = off. |
| log_tag | text (empty), optional | If set, each sampling run appends a JSON summary of this node's own numbers to `output/zld_runs/<tag>.jsonl` for the comfy-compare runner ([run-log interface](../../RUNLOG.md)). | Empty = console only. |
| timing | on / off (off) | Measure the time spent in attention. | — |
| chunk_mb | 16–65536 (1024) | Memory per chunk of queries. | Larger is faster until the card is full. |
| **outputs** | MODEL | The patched model. | — |

---------------------

### Astra Sparse Attention

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.1.0" src="https://img.shields.io/badge/node%20version-1.1.0-57606a?style=flat-square"><details><summary>Update history</summary><ul><li><b>1.1.0</b> (2026-12-30): Optional <code>blockfit</code>: adjusts the block summaries to a few fully computed queries (BlockFit). Off by default; nothing changes then.</li></ul></details><!--/zld-tags-->

`ZLD/model_patches`. Attention heads differ a lot in how much they need. [Astra-Attn](https://arxiv.org/abs/2612.40216) measures this on the run itself: on the last full step, every head tries several cutoffs, and one shared budget is then spent where it removes the most error. No training and no saved calibration. <!--zld-tags-->Added in pack 1.7.0.<!--/zld-tags-->

The measuring only happens once, so changing the prompt, size or LoRA needs nothing from you. The budget is `sparsity`, the share of block pairs that is not computed exactly. The official kernel needs Triton and one GPU family; the fast path here is PyTorch FlexAttention. Tested on tiny random models, not yet on real checkpoints.

**BlockFit** ([paper](https://arxiv.org/abs/2612.46412)), the switch `blockfit`: on each sparse call, a few spread-out queries are also computed in full, and the block averages are adjusted until those come out right. In the paper this brings Wan 2.2 closer to the full result by about 1 dB at the same sparsity, with no clear slowdown. It can't repair a badly chosen block.

<img src="../diagrams/astra-sparse-attention.svg" alt="Astra Sparse Attention wiring diagram" width="100%">

**Example workflow:** [astra-sparse-attention.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/astra-sparse-attention.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| model | MODEL | Video models with long token sequences: Wan, MiniMax H3, LTX-2, large images. | — |
| sparsity | 0–0.99 (0.85) | Share of the video's token pairs that are not computed exactly, averaged over all heads. | Paper: 0.85 to 0.9. |
| dense_first_percent | 0–1 (0.2) | Steps at the start that run in full. The last of them is also the step the heads are measured on; at 0 nothing is measured and every head gets the same share. | Paper: 0.2. |
| dense_layers | text (0) | Layers that always run in full, e.g. 0 or 0,1,38-39. | Paper: the first one. |
| tiles | on / off (on) | Cut blocks from 4 x 4 x 4 space-time tiles instead of runs along a row, as the paper's analysis does. | — |
| backend | auto / reference / flex (auto) | flex = torch FlexAttention, the path that can be faster. reference = correct everywhere but usually slower than full attention. auto = flex on CUDA, reference elsewhere. | — |
| min_tokens | 16–4194304 (4096) | Shorter sequences run in full. | — |
| routing | on / off (on) | Prefer blocks whose average would be wrong (their keys spread along the query), not only blocks with much attention. | Off = attention only. |
| block | 16–1024 (64) | Tokens per block. | Paper: 64. |
| probe_every | 0–100000 (0) | Every n-th sparse call, measure the error on 256 tokens and print it at the end of the run. | 0 = off. |
| log_tag | text (empty), optional | If set, each sampling run appends a JSON summary of this node's own numbers to `output/zld_runs/<tag>.jsonl` for the comfy-compare runner ([run-log interface](../../RUNLOG.md)). | Empty = console only. |
| timing | on / off (off) | Measure the time spent in attention. | — |
| chunk_mb | 16–65536 (1024) | Memory per chunk of queries. | Larger is faster until the card is full. |
| blockfit | on / off (off) | BlockFit: on every sparse call, compute a few spread-out queries in full and adjust each head's block summaries to them, keeping the change only where the error on those queries drops. Works with any backend. | — |
| **outputs** | MODEL | The patched model. | — |

---------------------

### DCA2 Cache (Corrected Reuse)

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.1.0" src="https://img.shields.io/badge/node%20version-1.1.0-57606a?style=flat-square"><details><summary>Update history</summary><ul><li><b>1.1.0</b> (2026-12-30): Closer to the paper: the first block's reference is now always the last full step, so slow drift is noticed (before, every reused step moved it). <code>full_first</code> is 4 instead of 5 for new nodes. Optional <code>tokens</code>: keep testing the same 64 tokens, as in the paper, or draw new ones each step.</li></ul></details><!--/zld-tags-->

`ZLD/model_patches`. Reuses features between steps and corrects them, after [DCA²](https://arxiv.org/abs/2612.46222) ([code](https://github.com/Yangmrl-nlp/Direction-Corrected-Adaptive-Cache)). Three things set it apart from the other caches here: <!--zld-tags-->Added in pack 1.7.0.<!--/zld-tags-->

* **It tests before it skips.** The first block runs on every step and checks whether the kept features still predict it. A step that fails the test runs in full. The test always compares with the last full step, so many small changes add up and can't slip through.
* **Kept features stay in step.** Each layer's raw output is replayed under the current step's own modulation.
* **It corrects the drift.** Features are kept slightly ahead, along the direction they have been moving.

On models whose blocks have no separate attention and feed-forward parts (MOSS, ACE-Step, YuE 2), one change per block is kept instead. Don't combine it with another step cache. Memory use is high on video models; see `store`. Tested on tiny random models, not yet on real checkpoints.

<img src="../diagrams/dca2-cache.svg" alt="DCA2 Cache (Corrected Reuse) wiring diagram" width="100%">

**Example workflow:** [dca2-cache.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/dca2-cache.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| model | MODEL | Any transformer model with a block list. Flux, Qwen-Image, Krea 2, Wan, LTX-2 and MiniMax H3 keep the output of every attention and feed-forward layer; others keep one residual per block. | — |
| threshold | 0–2 (0.1) | How wrong the prediction for the first block may be before a step runs in full. Raise for speed (0.2 is the author's fast setting), lower for a closer match. | 0 = every step runs in full. |
| strength | 0–2 (0.75) | How far kept features are moved ahead along the direction they have been drifting. | 0 = plain reuse. Higher follows change better, but overshoots when the direction turns. |
| full_first | 1–100 (4) | Steps at the start that always run in full (paper: 4). They set the layout, so lower this only on few-step schedules. | — |
| full_last | 0–100 (1) | Steps at the end that always run in full. | More = cleaner fine detail, slower. |
| store | model device / system RAM (model device) | Where the kept features live. They are large on video models (several GB on MiniMax H3): system RAM saves video memory and costs transfer time. | — |
| max_reuse | 0–20 (0) | Skip cap: the most reused steps in a row. | Lower = steadier and slower. 0 = no cap. |
| ridge | 0–10 (0.3) | Caution of the drift fit. | Higher = the correction shrinks towards none on noisy channels. |
| correct_from | 0–100 (4) | First step (counted from 0) whose features are corrected. Early steps change too fast to extrapolate. | — |
| full_extra | text (empty), optional | Further steps that must run in full, counted from 0, e.g. 12, 20. | — |
| seed | 0–4294967295 (0) | Which 64 tokens the test looks at. | — |
| tokens | new every step / fixed (paper) (new every step) | Which 64 tokens the test compares. new every step: a fresh random set each step, so no area stays unwatched. fixed (paper): one set for the whole run, so scores of different steps compare like with like, but a change elsewhere can go unseen. | — |
| log_tag | text (empty), optional | If set, each sampling run appends a JSON summary of this node's own numbers to `output/zld_runs/<tag>.jsonl` for the comfy-compare runner ([run-log interface](../../RUNLOG.md)). | Empty = console only. |
| **outputs** | MODEL | The patched model. | — |

---------------------

### Cache Adapter

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/model_patches`. Learns to repair what a cache breaks, after [CacheAdapter](https://arxiv.org/abs/2612.43732). Skipped steps reuse the block stack's last change, and on the most sensitive ones a small learned layer turns it into what the model would have done. <!--zld-tags-->Added in pack 1.7.0.<!--/zld-tags-->

1. Set `mode` to learn and generate a few dozen pictures with varied prompts. The first run also finds the sensitive steps, so it takes much longer.
2. Set `mode` to apply. An adapter fits one model, one schedule and one `interval`.

The paper trains on 500 prompts for several epochs. Here every picture you make is an example, used several times, so the learning rate is higher than the paper's. An adapter that has learned nothing equals plain reuse. Tested on tiny random models, not yet on real checkpoints.

<img src="../diagrams/cache-adapter.svg" alt="Cache Adapter wiring diagram" width="100%">

**Example workflow:** [cache-adapter.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/cache-adapter.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| model | MODEL | Any transformer model with a block list. | — |
| mode | learn / apply (learn) | learn: every picture you queue is a training example; the picture itself uses the cache as it is so far, and the run takes longer than an uncached one. apply: use what was learned, at cache speed. | — |
| name | text (adapter) | File in output/zld_adapters. An adapter fits one model, one sigma schedule and one interval; learning again with the same name continues. | — |
| interval | 2–20 (3) | One full step in every n. | Higher = faster, and more for the adapters to repair. |
| first | 1–100 (3) | Steps at the start that always run in full. | — |
| last | 0–100 (1) | Steps at the end that always run in full. | — |
| top_k | 1–100 (4) | How many reused steps get an adapter, the most sensitive ones first. | Paper: 4. More = better and longer to learn. |
| width | 0–8192 (0) | Inner width of an adapter. | 0 = the model's own width, as in the paper. Lower (e.g. 512) = smaller file, less memory and a weaker correction. |
| learning_rate | 1e-07–0.01 (0.0001) | learn only. | Lower it when the printed loss jumps around. The paper used 8e-6 with thousands of examples. |
| updates | 1–100 (8) | learn only. Training updates per example. | More = learns from fewer pictures, with more risk of fitting only those. |
| tokens | 64–1048576 (4096) | learn only. Tokens used per update. | Lower = less memory. |
| log_tag | text (empty), optional | If set, each sampling run appends a JSON summary of this node's own numbers to `output/zld_runs/<tag>.jsonl` for the comfy-compare runner ([run-log interface](../../RUNLOG.md)). | Empty = console only. |
| **outputs** | MODEL | The patched model. | — |

---------------------

### Shared Blocks (Looped Diffusion)

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/model_patches`. Makes a model smaller in memory. A run of similar blocks is stored as one shared set of weights plus a small correction for each block. The layout is from [Looped Diffusion](https://github.com/Tanmaypatil123/looped-diffusion), whose Ideogram 4.6 is 27% smaller this way. Here the split is computed from the weights of the model you connect, without training. <!--zld-tags-->Added in pack 1.7.0.<!--/zld-tags-->

It saves video memory, not time. How well it works depends on how alike the blocks are, so read the report and compare a few pictures. LoRAs still work. Quantized weights are refused. Tested on tiny random models, not yet on real checkpoints.

<img src="../diagrams/shared-blocks.svg" alt="Shared Blocks (Looped Diffusion) wiring diagram" width="100%">

**Example workflow:** [shared-blocks.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/shared-blocks.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| model | MODEL | A model loaded in fp16, bf16 or fp32. Quantized weights are refused. | — |
| blocks | text (auto) | Which blocks share weights, e.g. 1-13. They must be of one kind (on Flux, double or single). auto = the longest list without its first and last blocks. A shorter range = closer to the original, less saved. | — |
| rank | 0–8192 (0) | Size of each block's own correction. | Higher = closer to the original and less saved. 0 = one ninth of the model's width, the ratio of the published model. |
| save_as | text (empty), optional | Name for the computed factors in output/zld_shared_blocks. The first run takes minutes on a large model; later runs load the file. | Empty = compute every time. |
| rounds | 1–50 (4) | How often the shared part and the corrections are fitted in turn. | More = a slightly smaller error, longer first run. |
| **outputs** | model, report | The smaller model, and how far each block is from the original. | — |

---------------------

### Displacement Calibrate and Sampler (DDC)

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"><!--/zld-tags-->

`ZLD/sampling`, `ZLD/sampling/samplers`. Runs a long schedule with about a third of its model calls, after [DDC](https://arxiv.org/abs/2612.46935). Other caches guess what the model would have said on a skipped step. This one measures it once: it follows a full run and a short run from the same noise, picks the steps that are worth computing, and works out how far to move on each jump between them. The short run is measured from where it really is, so its own small errors are corrected as well.

On Qwen-Image the paper reaches 2.65 to 4.06 times the speed with 11 or 12 model calls, and keeps lettering readable more often than three other caches.

1. **Displacement Calibrate:** queue it with a few different prompts. The paper uses 24. Each one costs a full run and a short run.
2. **Displacement Sampler:** use it with the same model, size and schedule.

It wraps no other sampler and needs no cache node. Two things differ from the paper: you mark the place for lettering with a mask, where the paper reads it from Qwen-Image's attention, and other schedules than its 30 and 50 steps are allowed. In a video with sound, both share one noise level. Tested on tiny random models, not yet on real checkpoints.

<img src="../diagrams/displacement.svg" alt="Displacement Calibrate and Sampler (DDC) wiring diagram" width="100%">

**Example workflow:** [displacement.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/displacement.json)

---------------------

#### Displacement Calibrate

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

Results are saved in `output/zld_displacement/<name>`, so this is done once per model, step count and size. <!--zld-tags-->Added in pack 1.7.1.<!--/zld-tags-->

**Example workflow:** [displacement.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/displacement.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| guider | GUIDER | The guider of your normal run, with one of your prompts. Queue again with other prompts to add them. | — |
| sigmas | SIGMAS | The full schedule, down to 0. | The paper uses 30 or 50 steps. |
| latent | LATENT | Empty latent of the size you use. | — |
| name | text (my_model_30_steps) | Name to save under (output/zld_displacement). Use one name per model, step count and size. | — |
| model_steps | 4–500 (11) | How many of the steps call the model. | Paper: 11 of 30, 12 of 50. Lower = faster and less faithful. |
| seed | 0–2^64 (0) | Random seed. | — |
| start_over | on / off (off) | On: forget the prompts measured under this name. | Off: add this prompt to them. The paper uses 24 prompts. |
| jump_noise | 0–1 (0.2) | Noise added after each jump, as a share of the jump's size. | The paper needs it: without it lettering breaks. Higher = more new detail, less like the full run. 0 = none. |
| text_noise | 0–1 (0.1) | Extra noise inside text_mask, where lettering goes. Unused without a mask. | — |
| text_mask | MASK, optional | White where the picture will have lettering. | The paper finds this place from the model's attention; here you mark it. |
| keep_anchors | on / off (off) | On: keep the steps chosen so far and only improve the jump shares with this prompt. Use it for the last few prompts. | — |
| **outputs** | name, report | The name for Displacement Sampler, and what was measured. | — |

---------------------

#### Displacement Sampler

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

Connect the same full schedule as in calibration. The sampler skips steps by itself. <!--zld-tags-->Added in pack 1.7.1.<!--/zld-tags-->

**Example workflow:** [displacement.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/displacement.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| name | text (my_model_30_steps) | The calibration to use. Connect Displacement Calibrate's name output, or type a saved name. | — |
| strength | 0–2 (1) | Scales the measured shares. | 1 = as calibrated. 0 = straight jumps with the last velocity. |
| jump_noise | -1–1 (-1) | -1 = the value used in calibration, which the shares were measured with. | Lower = smoother, higher = more new detail. |
| text_mask | MASK, optional | White where the picture will have lettering: a little more noise goes there. | — |
| **outputs** | sampler, report | For SamplerCustomAdvanced, and which steps call the model. | — |

---------------------

### Sol-Attn2 Sparse Attention

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/model_patches`. Sparse attention in 4-bit for RTX 50 cards, after [Sol-Attn2](https://arxiv.org/abs/2612.45446) ([code](https://github.com/NVlabs/Sana/tree/sol-engine/techniques/sparse_backends)). Groups of tokens read the best matching fifth of the video exactly and the rest through block averages. As the video takes shape, similar tokens are moved into the same block, so the averages get closer to the truth. <!--zld-tags-->Added in pack 1.7.1.<!--/zld-tags-->

**The speed comes from NVIDIA's own kernel.** It runs on the RTX 5090, the RTX PRO 6000 (Blackwell) and the B300, and is not part of this pack. Install it into ComfyUI's Python with

`pip install "git+https://github.com/NVlabs/Sana@sol-engine#subdirectory=techniques/sparse_backends"`

It needs PyTorch 2.10 or newer, Ninja and the CUDA toolkit 12.8 or newer, and compiles itself on first use. The paper reports 1.62 to 2.05 times faster MiniMax H3 videos on a B300. With `sparsity` 0 it computes full attention in 4-bit.

Without the kernel, the same method runs through PyTorch FlexAttention at normal precision. In that case **compare with ComfyUI's own Model Sparse Attention node first**, which has dedicated kernels for the first Sol-Attn and for Spark-Attn. The console says which path is in use. Tested on tiny random models, not yet on real checkpoints. The call to NVIDIA's kernel is tested against a stand-in, not on a real card.

<img src="../diagrams/sol-attn2.svg" alt="Sol-Attn2 Sparse Attention wiring diagram" width="100%">

**Example workflow:** [sol-attn2.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/sol-attn2.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| model | MODEL | Video models with long token sequences: MiniMax H3, Wan, LTX-2, large images. NVIDIA's 4-bit kernel also needs heads of 128 channels, which MiniMax H3 and Wan 14B have. | — |
| sparsity | 0–0.98 (0.8) | Share of the video's token pairs that are not computed exactly. | Paper: 0.8. 0 = full attention, in 4-bit when the kernel runs. |
| dense_first_percent | 0–1 (0.2) | Steps at the start that run in full. | Paper: the first 10 of 50, or 2 of 8 with a distilled model (0.25). |
| dense_layers | text (0,1) | Layers that always run in full. | Paper: two layers. |
| reorder | every step / released code / tiles only / off (every step) | Regroup tokens so that a block holds tokens that look alike. every step = the paper. released code = the first three sparse steps, then every fourth: cheaper. tiles only = fixed 4 x 4 x 4 space-time tiles. off = runs along a row. | — |
| schedule | even / front-loaded (front-loaded) | How the exact pairs are spread over the steps. front-loaded = 1.5 times as many on the first eight sparse steps and fewer later, same total (NVIDIA's code). | — |
| backend | auto / 4-bit kernel / flex / reference (auto) | auto = NVIDIA's 4-bit kernel when its package is installed and the card is an RTX 5090, RTX PRO 6000 (Blackwell) or B300, else flex. flex = torch FlexAttention at the model's own precision. reference = correct everywhere but usually slower than full attention. | — |
| min_tokens | 16–4194304 (4096) | Shorter sequences run in full. | — |
| start_beta | -4–8 (1.35) | Cutoff on the first sparse step, in deviations above the mean score. Each layer then adjusts its own to reach the wanted sparsity. | — |
| probe_every | 0–100000 (0) | Every n-th sparse call, measure the error on 256 tokens and print it at the end of the run. | 0 = off. |
| log_tag | text (empty), optional | If set, each sampling run appends a JSON summary of this node's own numbers to `output/zld_runs/<tag>.jsonl` for the comfy-compare runner ([run-log interface](../../RUNLOG.md)). | Empty = console only. |
| timing | on / off (off) | Measure the time spent in attention. | — |
| chunk_mb | 16–65536 (1024) | Memory per chunk of queries. | Larger is faster until the card is full. |
| blockfit | on / off (off) | BlockFit: on every sparse call, compute a few spread-out queries in full and adjust each head's block summaries to them, keeping the change only where the error on those queries drops. Not used by the 4-bit kernel. | — |
| **outputs** | MODEL | The patched model. | — |
