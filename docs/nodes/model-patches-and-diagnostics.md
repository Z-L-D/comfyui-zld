# Model patches and diagnostics

[All nodes](../../README.md#contents)

Patches that change what happens inside the model's blocks, and tools for looking inside a run.

---------------------

### Trajectory Probe

<!--zld-tags--><img alt="ZLD original" src="https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/utils`. A diagnostic that records, at every step, where the sampler is still changing its mind. It wraps any guider, adds no model calls and does not change the render. It records three maps per step at latent resolution: <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

- **x0_drift** is how far the predicted clean image moved since the previous step.
- **velocity_angle** is how much the guided velocity turned since the previous step. It is the signal TrajCFG feeds back into its scale.
- **cfg_gap** is how far the cond and uncond predictions are apart, which is how hard the prompt is still pulling. It is only recorded for guiders that run ComfyUI's post-CFG hooks: CFGGuider, TrajCFG and MotionCFG. EMAG and EMASync don't run them.

The question it answers: do these maps line up with where artifacts appear in the decoded video? If they do, they are a free error signal that future guiders can use to decide where to spend guidance, noise and steps.

<img src="../diagrams/trajectory-probe.svg" alt="Trajectory Probe wiring diagram" width="100%">

**Example workflow:** [trajectory-probe.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/trajectory-probe.json)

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

### Loop Blocks (Hidden-State Refinement)

<!--zld-tags--><img alt="node v1.2.0" src="https://img.shields.io/badge/node%20version-1.2.0-57606a?style=flat-square"><details><summary>Update history</summary><ul><li><b>1.2.0</b> (2026-12-18): Accepts a per-step loop depth and step-skip schedule from OptLoop Schedule, and per-call depth from LoopHR Sampler. Defaults unchanged.</li><li><b>1.1.0</b> (2026-12-16): Optional <code>token_budget</code> and <code>complexity</code> (compressed loops after the first dense loop, from C-Looped-DiTs) and <code>carry</code> / <code>carry_loops</code> (start each step's loop where the last one ended, from Don't Restart the Loop). Defaults match 1.0.0.</li></ul></details><!--/zld-tags-->

`ZLD/model_patches`. Runs some of the model's transformer blocks several times per step, with small updates, so the hidden state is refined without any training. This follows [Training-Free Hidden-State Refinement](https://arxiv.org/abs/2608.29160): with K loops and strength λ, a block's output becomes z ← z + (λ/K)(block(z) − z), applied K times. With K = 1 and λ = 1 that is the normal block. The paper finds the gain comes from the middle-to-late blocks on the early steps, where layout and structure form. <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

<img src="../diagrams/loop-blocks.svg" alt="Loop Blocks wiring diagram" width="100%">

**Example workflow:** [loop-blocks.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/loop-blocks.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| blocks | auto / all / `12-27,3` (auto) | Blocks that are looped. | auto takes the blocks from 37.5% to 87.5% of the depth. |
| loops | 1–16 (4) | K, passes through each looped block. | More refines further and costs one block call per loop. 1 with strength 1.0 changes nothing. |
| strength | 0–3 (1.0) | λ, the total step over the K loops. | Above 1 overshoots and sharpens. Below 1 is gentler. |
| start_percent, end_percent | 0–1 (0.0, 0.5) | Window, as fractions of the steps, that is looped. | — |
| loop_guidance | 0–12 (1.0) | Extrapolates from the normal prediction toward the looped one: base + g·(looped − base). | Above 1 strengthens the effect and costs one more model call per step in the window. 1.0 uses the looped prediction as is. |
| token_budget | 0.02–1 (1.0) | Fraction of tokens that loops 2..K run on ([C-Looped-DiTs](https://arxiv.org/abs/2612.23492)). | 1.0 loops every token. Lower is cheaper: the first loop stays dense, then low-detail regions are merged into one token each and only the detailed ones keep their own. The paper keeps most of the gain at 1/8 (0.125). |
| complexity | x0 entropy / loop change (x0 entropy) | How regions are ranked for the token budget. | x0 entropy is the paper's patch entropy, taken on the previous step's predicted latent. loop change ranks by how much the first loop moved each token. |
| carry | off / full / adaptive (off) | Starts each step's loop where the previous step's loop ended ([Don't Restart the Loop](https://arxiv.org/abs/2612.24815)). | full carries the whole previous loop. adaptive carries less on tokens whose input changed the most. off restarts every step. |
| carry_loops | 0–16 (0) | Loops to run when a carry is available. | 0 keeps `loops`. Lower saves compute, since the carry starts close to where the loop settles (the paper drops from 8 to 2). |

Works on MOSS, Qwen-Image 2.1, LTX-2, H3, ACE-Step XL and YuE 2. The paper saw no gain on FLUX.2 or PixArt, so test it on your model before keeping it in a workflow.

**Token budget.** The paper merges regions with small trained modules. Here they are plain averages, and the paper's skip connection is kept: each token ends as its first-loop value plus its region's change over the later loops. A region takes the position encoding of its centre token. The budget works on blocks with one token stream (FLUX, Krea 2, MOSS, Wan, Qwen-Image 2.1, ACE-Step). On the joint audio-video blocks of LTX-2 and H3 it switches itself off and every token loops. When the image grid can't be found in the sequence, it keeps the most-changed tokens and leaves the rest at their first-loop value.

**Per-step depth.** [OptLoop Schedule](#optloop-calibrate--optloop-schedule) can attach a schedule that sets the number of loops step by step, or skips a step and reuses the last velocity, and [LoopHR Sampler](samplers-and-solvers.md#loophr-sampler) gives more loops to the image windows still changing most. Both act through this node; without them it behaves as before.

**Carry.** The paper tests the carry on models trained with cold starts, as here. Its adaptive rule is for masked text models; ours is a stand-in that weighs each token by how much its input moved since the last step. The carry keeps one block input and one loop change per looped block in memory, which adds up on long videos.

---------------------

### Spectral Block Reweight (FreeU for DiT)

<!--zld-tags--><img alt="ZLD original" src="https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/model_patches`. A ZLD method. [FreeU](https://arxiv.org/abs/2309.11497) improves U-Net models by boosting the backbone features and damping the low frequencies of the skip connections, but DiTs have no skips, and no published method does the same for them (the closest, [Token Flattening](https://arxiv.org/abs/2611.02551) and SpectralDiT, are different or need training). This node takes each selected transformer block's **update** (output minus input) on the image or video tokens, lays it back out on the token grid, and reweights it in the 2-D frequency domain: one gain below `cutoff`, another above it. FreeU's backbone factor is applied too, on half the channels where the update is strongest. Text tokens are left alone. Audio streams are optional, with a 1-D FFT over time. <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

<img src="../diagrams/spectral-block-reweight.svg" alt="Spectral Block Reweight wiring diagram" width="100%">

**Example workflow:** [spectral-block-reweight.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/spectral-block-reweight.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| blocks | text (auto) | Blocks patched. | auto = 37.5%–87.5% of the depth. |
| backbone | 0.5–2 (1.1) | FreeU's b on the update. | Higher strengthens what the blocks add. 1.0 is off. |
| low_gain | 0–2 (1.0) | Gain of the update's low frequencies (layout, colour fields). | Lower calms over-saturated or blotchy results. |
| high_gain | 0–2 (1.1) | Gain of the high frequencies (detail, texture). | Higher sharpens; too high adds noise. |
| cutoff | 0.01–1 (0.25) | Split between low and high, as a fraction of the grid's Nyquist frequency. | — |
| start_percent, end_percent | 0–1 (0.0, 1.0) | Steps patched. | — |
| audio | on/off (off) | Also reweight audio streams (ACE-Step, YuE 2, LTX-2 and H3 audio). | — |

All gains at 1.0 equal the plain model exactly. The defaults are a mild starting point and are not tuned: nobody has published values for this, so try a few settings on your model.

---------------------

### Conduit Gate Probe

<!--zld-tags--><img alt="ZLD original" src="https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/utils`. Shows whether a picture or sound survives the trip through a text encoder. It runs one encode and records, block by block, the size of the media rows' hidden states against the text rows'. When media rows start far fainter than the text, the encoder can ignore them for many layers before they matter ([2612.15170](https://arxiv.org/abs/2612.15170) found SiLU-gated language models stall for 2–7 blocks on faint visual inputs). The probe marks those blocks and suggests the factor that lifts the media to the text's size, for `norm_match = manual` in the encode nodes. With a donor connected, it probes a VL splice instead (same options as [VL Splice Encode](editing-composition-and-conditioning.md#vl-splice-encode-z-image-klein)). <!--zld-tags-->Added in pack 1.0.0.<!--/zld-tags-->

<img src="../diagrams/conduit-gate-probe.svg" alt="Conduit Gate Probe wiring diagram" width="100%">

**Example workflow:** [conduit-gate-probe.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/conduit-gate-probe.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| clip | input | The encoder to test. | — |
| text | text | Text that goes in with the media, as in the real encode. | — |
| stall_ratio | 0.01–1 (0.25) | A block counts as stalled while the media rows' size is below this share of the text rows'. | Our threshold; the paper gives none. |
| image / audio | optional inputs | The media to tunnel. Audio needs LTX-2.5's Gemma 4. | — |
| donor, rope_mode, deepstack | optional | Probe a VL splice. | — |

Outputs: `report` (per-block table), `rescale` (the suggested factor, 1.0 when nothing stalls) and `chart` (media and text norms per block, stalled blocks shaded).

---------------------

### AGPR Likeness Score

<!--zld-tags--><img alt="ZLD original" src="https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/utils`. Scores how closely a generated image or video follows the picture used as the prompt. Two model-free scores are always given: **structure** (cosine of the 32×32 luminance layouts, mean removed) and **colour** (overlap of 512-bin colour histograms). With a CLIP or SigLIP vision model connected, an **embed** score (cosine of the two image embeddings) is added. For video, every frame is scored and the mean is reported. The comfy-compare runner's AGPR suite uses this node to rank picture-prompt methods against a caption round trip (picture to caption to text prompt). <!--zld-tags-->Added in pack 1.0.0.<!--/zld-tags-->

<img src="../diagrams/agpr-likeness-score.svg" alt="AGPR Likeness Score wiring diagram" width="100%">

**Example workflow:** [agpr-likeness-score.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/agpr-likeness-score.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| image | IMAGE | Generated image or video frames (passed through). | — |
| reference | IMAGE | The picture prompt. | — |
| clip_vision | optional CLIP_VISION | Adds the embedding score. | — |
| log_tag | optional text | Writes one run-log row with the three scores ([Run logs](../../README.md#run-logs-external-interface)). | — |

Outputs: `image` (unchanged), `score` (the embed score if available, otherwise the mean of structure and colour) and `report`.

---------------------

### Splat Resample Latent

<!--zld-tags--><img alt="ZLD original" src="https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/latent`. Crops, zooms or shrinks a **partly denoised** latent without breaking its noise statistics. A plain resize of a noisy latent averages neighbouring noise samples. The result has less noise than its sigma says, and the noise is spatially correlated. The sampler then treats leftover noise as image detail. This node splits the latent into its clean estimate x0 and its noise part (noisy − denoised). x0 is resampled with an [EWA](https://www.cs.umd.edu/~zwicker/publications/EWASplatting-TVCG02.pdf) Gaussian footprint that widens when shrinking, so it does not alias. The noise part is resampled with **integral noise** from [How I Warped Your Noise](https://arxiv.org/abs/2504.03072) and [Infinite-Resolution Integral Noise Warping](https://arxiv.org/abs/2411.01212). When zooming in, each source cell's n children are d/√n + (Z − mean Z). They are exactly white, unit-variance noise and sum back to the source sample. When shrinking, covered cells are summed and divided by √count. The node needs no model by default. It works on image and video latents, for flow and EPS models alike, because the noise part is standardised per sample and per channel before resampling and scaled back after. <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

**Why noisy − denoised is the noise.** A ComfyUI run that stops at σ does not return the raw state x_σ. It returns `inverse_noise_scaling(σ, x_σ)`, which for flow models is x_σ / (1 − σ) = x0 + σ/(1 − σ)·ε, and for EPS / V models is x_σ = x0 + σ·ε. Both are additive in the noise, so noisy − denoised is an exact multiple of ε. The formula (x_σ − (1 − σ)·x0)/σ is for the raw state, not for this output. Checked through a real ComfyUI flow run with a known denoiser: the recovered noise correlates 1.000000 with the true ε (exact scale) and 0.997 with per-channel statistics, while that formula applied to the output gives 0.971. `denoised` should be the x0 of the last model call of the same run. With Euler / DDIM-type samplers on the last high step, the state lies exactly on the line through that x0. Multistep samplers (dpmpp_2m and similar) mix in earlier x0's, and ancestral / SDE samplers add fresh noise, so with those the split is approximate.

<img src="../diagrams/splat-resample-latent.svg" alt="Splat Resample Latent wiring diagram" width="100%">

**Example workflow:** [splat-resample-latent.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/splat-resample-latent.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| noisy | LATENT | The partly denoised latent: SamplerCustomAdvanced `output` after the high part of a split schedule. | — |
| denoised | LATENT | Its clean estimate: `denoised_output` of the same run. | — |
| crop_x, crop_y, crop_w, crop_h | 0–1 (0, 0, 1, 1) | Crop box as fractions of the latent. | The full box with scale 1 returns the input unchanged. |
| scale | 0.1–8 (2.0) | Output size = crop size × scale. | Above 1 zooms in (new sub-cell noise is added, the source noise is kept on average). Below 1 shrinks. |
| noise_mode | splat / fresh / naive (splat) | How the noise part is resampled. | fresh: new noise at the same strength (loses the link to the source). naive: plain bilinear resize of the noisy latent, for comparison. The noise is about 0.7× too weak and strongly correlated. |
| clean_filter | ewa / bicubic / bilinear / aniso (ewa) | Filter for x0. | ewa never aliases but is soft when zooming. bicubic is sharper. aniso splats edge-aligned ellipses (structure tensor): sharp edges without ringing, best on content with clear edges. |
| seed | int (0) | Seed for the new sub-cell detail. | — |
| leak_lowfreq | 0–1 (0.0, optional) | Fraction of the noise part's excess low-frequency energy moved into the clean part before resampling. | 0 = off (the original behaviour). Raise it for late handoffs, where the log reports non-white noise. y itself is unchanged; only the split between image and noise moves. |
| sigmas | SIGMAS (optional) | The schedule that produced `noisy` (e.g. SplitSigmas `high_sigmas`); its last value is the handoff σ. | Needed for `theoretical` and for the match check. |
| model | MODEL (optional) | The model that produced `noisy`, for its noise parameterisation and latent format. | Needed for `theoretical` and for the match check. |
| normalization | empirical / theoretical (empirical, optional) | How the noise part is scaled to unit noise. | empirical: from its own per-sample, per-channel statistics (the original behaviour). theoretical: the exact scale from the model and σ: ε = k·(in(noisy) − in(denoised)), k = (1 − σ)/σ for flow and 1/σ for EPS / V. With sigmas and model connected, either mode prints the exact-scale noise std; about 1.0 means noisy and denoised match. |

**Is the noise really noise?** The noise part is only white if the clean estimate is good. Errors in x0 enter it scaled by roughly (1 − σ)/σ: about 0.2 at σ 0.83 (MOSS's crop step), about 2.3 at σ 0.3. The node therefore measures the noise part's spectral flatness relative to white noise (1.0 = white) and its neighbour correlation, and prints both. Below 0.8 of white it says so. The low-pass of white noise has a known variance; `leak_lowfreq` treats whatever the low-pass carries beyond that, per channel, as missed image structure and moves it into x0, then re-standardises the white remainder. In the test, a smooth blob hidden in the noise brought flatness down to 0.77; with the leak at 1.0 it went back to 0.96, while a white input moved by only 0.01. The MOSS and H3 split-detail samplers print the same whiteness warning when their latent crop sees non-white noise. They also print the exact-scale noise std at the split; on the test models it was 1.003–1.004. The log also prints vertical, temporal and cross-channel correlations and the correlation with x0. A rising x0 correlation means a mismatched or poor x0. Statistics are never pooled across the batch. A crop smaller than half a latent cell is rejected.

Continue from `noisy` with **DisableNoise** and the low part of the schedule. The MOSS and H3 split-detail samplers have the same option built in (`crop_noise`, `noise_share`, `crop_source`, all off by default). A note on the premise: those samplers already decode, crop, re-encode and draw *fresh* noise, so their noise strength was not wrong. What the option adds is a crop whose noise matches the full frame's noise in that region, plus a latent-only crop that skips the VAE round trip.

---------------------

### Sigmas Preview

<!--zld-tags--><img alt="ZLD original" src="https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/utils`. Shows the values of a SIGMAS schedule on the node. The Ranged Guider's **Pull sigmas** button runs this node on just the scheduler branch, without running the rest of the graph, and draws the result; it can also be used on its own to check a schedule. <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

<img src="../diagrams/sigmas-preview.svg" alt="Sigmas Preview wiring diagram" width="100%">

**Example workflow:** [sigmas-preview.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/sigmas-preview.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| sigmas | SIGMAS | The schedule to show. | — |

---------------------

### Splat VAE Decode

<!--zld-tags--><img alt="ZLD original" src="https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square"> <img alt="node v1.1.0" src="https://img.shields.io/badge/node%20version-1.1.0-57606a?style=flat-square"><details><summary>Update history</summary><ul><li><b>1.1.0</b> (2026-12-16): Optional <code>frame_scale</code>, <code>motion_radius</code>, <code>motion_footprint</code>: in-between video frames drawn as motion-moved Gaussian splats (after GaMEnhancer). Defaults match 1.0.0.</li></ul></details><!--/zld-tags-->

`ZLD/latent`. Decodes at `scale` × the normal size by treating the decoder's conv kernels the way Splat Resample treats the latent. The latent is EWA-resampled. Every decoder conv kernel is then **splatted** onto the finer grid: each tap K_i at offset i becomes a tent of width s centred on s·i, keeping its mass. That is the adjoint of the resample, so a kernel gives the same response on the finer grid (a 3×3 kernel at 2× becomes 7×7). The result is the same picture with every nonlinearity (GroupNorm, SiLU, attention, the upsamplers' convs) run at the target size: edges are drawn there instead of interpolated afterwards. It adds no new detail; that is what a refine pass is for. <!--zld-tags-->Added in pack 1.0.0.<!--/zld-tags-->

Convs with stride 1 and "same" padding are splatted (every k > 1 conv of the SD, Flux, Qwen and Wan-style decoders); others are left as they are and counted in the log.

**More frames (`frame_scale`).** For video, after [GaMEnhancer](https://arxiv.org/abs/2612.24557), frames between two decoded frames are drawn as Gaussian splats moved along the motion between them:
1. The motion is estimated coarse to fine with block matching, then cleaned up at object edges.
2. Each pixel of both neighbours is splatted as a small Gaussian toward the in-between time.
3. The two sides are blended, weighted by how well the motion checks out both ways and how well the colours agree.
4. Where neither side lands, the frames are cross-faded.

GaMEnhancer trains its motion module and Gaussian heads; this version uses no training, so fast motion, thin objects and newly revealed background can ghost. The video VAE's own temporal convs are not stretched; their chunk caches need per-VAE handling. Check on a small random-weight decoder: a 2× splat decode matches an upscaled normal decode with cosine 0.86, against 0.65 for decoding the resampled latent with the original kernels. The weights are restored after the decode.

<img src="../diagrams/splat-vae-decode.svg" alt="Splat VAE Decode wiring diagram" width="100%">

**Example workflow:** [splat-vae-decode.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/splat-vae-decode.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| samples | LATENT | The finished latent. | — |
| vae | VAE | VAE (needed by the upscale-model paths). | — |
| scale | 0.5–4.0 (2.0) | Output size relative to a normal decode. The latent is EWA-resampled and every decoder conv kernel is splatted to match, so the same picture is rendered with its nonlinearities at the new size. | — |
| footprint | 0.1–2.0 (0.5) | EWA reconstruction width of the latent resample (cells). Lower = crisper, higher = smoother. | — |
| frame_scale | 1–8 (1) | Video: frames per decoded frame interval. T frames become (T − 1) × frame_scale + 1. | 1 is off. 2 doubles the frame rate. |
| motion_radius | 1–12 (4) | Motion search radius per pyramid level, in pixels at the ~320 px working size. | Raise for fast motion; it costs time. |
| motion_footprint | 0.1–2.0 (0.5) | Size of each moved pixel's Gaussian. | Higher fills gaps more smoothly; lower stays sharper. |

---------------------

### OptLoop Calibrate / OptLoop Schedule

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/samplers` and `ZLD/model_patches`. Chooses, for every step, how many loops **Loop Blocks** runs, or whether the step skips the model and reuses the last velocity, for a time budget, after [OptLoop](https://arxiv.org/abs/2612.28420). **OptLoop Calibrate** is an Euler sampler for a Loop Blocks model. At every step it runs each loop depth once, times it, and records how far each depth's velocity is from the full depth's, and how far reusing an earlier step's velocity would be. A few prompts are enough (the paper uses 12), and runs with the same settings accumulate in `output/zld_optloop/<name>.json`. **OptLoop Schedule** then finds the plan with the lowest total error that fits the budget, with an exact dynamic program over those tables, and applies it to the Loop Blocks model. Use the same step count as the calibration. <!--zld-tags-->Added in pack 1.3.0.<!--/zld-tags-->

A model trained with loops reads every depth from one pass. Loop Blocks loops a normal model, so here each depth is a separate forward and calibration costs one model call per depth per step. That only affects calibration time. Checks: the dynamic program matches a brute-force search; the calibration run equals a plain full-depth Euler run; an all-full-depth schedule equals the plain run.

<img src="../diagrams/optloop-calibrate.svg" alt="OptLoop Calibrate wiring diagram" width="100%">

**Example workflow:** [optloop-calibrate.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/optloop-calibrate.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| profile_name | text (my_model_loops) | Error tables and timings, `output/zld_optloop/<name>.json`. | One per model, Loop Blocks setting and step count. |
| k_train | text (1,2,3,4) | Loop depths the schedule may use. The largest is the full depth. | Use the Loop Blocks node's own `loops` as the largest. |
| max_skip_run | 1–100 (10) | Longest run of skipped steps the schedule may use. | Paper: up to 35 of 100 steps. |
| **outputs** | SAMPLER | Use with SamplerCustomAdvanced for the calibration runs. | — |

---------------------

#### OptLoop Schedule

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

<img src="../diagrams/optloop-schedule.svg" alt="OptLoop Schedule wiring diagram" width="100%">

**Example workflow:** [optloop-schedule.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/optloop-schedule.json)

<!--zld-tags-->Added in pack 1.3.0.<!--/zld-tags-->

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| model | MODEL | The Loop Blocks model the calibration was recorded with. | — |
| profile_name | text (my_model_loops) | The calibration file. | — |
| latency_budget | 0.01–1 (0.5) | Share of the full-depth run's time to spend. | Paper: skipping steps wins at moderate budgets; mixing depths helps at tight ones. |
| allow_skip | on / off (on) | Allow skipped steps (velocity reuse). | Off = depths only. |
| **outputs** | model, report | The model with the schedule attached, and the chosen depth per step. | — |

---------------------

### Sampler Check

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/utils`. When a picture looks wrong, is it the model or the sampler? This node runs a sampler on small problems with a known exact answer, and checks the schedule. It takes seconds and loads no model. The problems are adapted from [flowveer](https://github.com/krishna-bairagi/flowveer) (Apache-2.0). <!--zld-tags-->Added in pack 1.7.0.<!--/zld-tags-->

* **Does it arrive?** With a single fixed picture as the answer, a correct sampler lands on it at any number of steps.
* **Does it get better with more steps?** The error should shrink at the rate the sampler promises.
* **Does added noise keep the right spread?** For ancestral and SDE samplers, the spread of many results is compared with the known one.
* **Is the schedule sound?** Order, end point, repeats, jumps, and whether the model's time shift was applied twice.

Samplers that change the result on purpose, such as detail boosters, will show a difference. That is no fault by itself.

<img src="../diagrams/sampler-check.svg" alt="Sampler Check wiring diagram" width="100%">

**Example workflow:** [sampler-check.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/sampler-check.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| sampler | SAMPLER, optional | Run on problems whose exact answer is known: one fixed picture, a straight line and bell curves. Takes seconds and no model. | — |
| sigmas | SIGMAS, optional | Checked for order, end point, repeated values and steps that are far larger than the rest. | — |
| model | MODEL, optional | Only its time shift is read, to compare with the schedule's. | — |
| **outputs** | report, ok | The findings in words, and whether everything passed. | — |
