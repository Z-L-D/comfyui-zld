# Search, seeds and noise

[All nodes](../../README.md#contents)

These samplers spend extra model calls on trying more than one trajectory and keeping the best. They work with any guider. Also here: steered and banked starting noise.

---------------------

### NR-SMC Sampler

<!--zld-tags--><img alt="node v1.0.1" src="https://img.shields.io/badge/node%20version-1.0.1-57606a?style=flat-square"><details><summary>Update history</summary><ul><li><b>1.0.1</b> (2026-12-30): Fixed: a noise mask on the latent (inpainting, locked sound) is now respected. Before, the masked part was sampled as well.</li></ul></details><!--/zld-tags-->

`ZLD/sampling/samplers`. Noise-Rejuvenated Sequential Monte Carlo, after [NR-SMC](https://arxiv.org/abs/2610.25479). N particles (trajectories) are sampled side by side with Euler steps. At regular checks each particle's x0 preview is scored, the weights are tilted toward the reward (λ × score, with the best score an ancestor ever had kept, the paper's "max potential"), and when the weights become too uneven the particles are resampled: good ones are copied and bad ones dropped. At every check each particle also gets fresh noise for the rest of the run, x = (1 − σ) x0 + σ ε, so copies of the same particle don't stay identical. Particles run one after another, so memory use is that of one normal run. <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

<img src="../diagrams/nrsmc-sampler.svg" alt="NR-SMC Sampler wiring diagram" width="100%">

**Example workflow:** [nrsmc-sampler.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/nrsmc-sampler.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| particles | 1–32 (4) | N, the number of trajectories. | Cost is about N normal runs. The paper uses 4. 1 is a normal Euler run. |
| lam | 0–100 (10.0) | λ, how strongly the score tilts the weights. | Higher picks winners more aggressively and loses diversity sooner. 0 never resamples on score (rejuvenation only). |
| check_every | 1–100 (5) | Steps between checks. | Lower checks more often. Paper: every 5 of 50 steps. |
| start_percent, end_percent | 0–1 (0.1, 0.7) | First and last check, as fractions of the steps. | Paper: steps 5 to 35 of 50. Late checks have little left to change. |
| ess_threshold | 0–1 (0.5) | Resample when the effective sample size falls below this fraction of N. | 1.0 resamples at every check. 0 never resamples. |
| rejuvenate | on/off (on) | Fresh noise for every particle at each check. | Off keeps each particle's own noise; resampled copies then follow the same path. |
| scorer | latent detail / decoded detail / clip vision reference (latent detail) | How particles are scored, as in Seed Pruning. | The decoded scorers need `vae` (and `clip_vision` + `reference_image`). |
| output | best particle / all particles (batch) (best particle) | What is returned. | The batch option returns every particle, best first. |
| recycler | optional ZLD_RECYCLER | GEARS recycling (next node): particles that resampling drops come back with a repaired prompt instead of being copied over. | — |
| motion_gate | optional ZLD_MOTION_GATE | [Motion Floor](#motion-floor): gated particles get no weight at a check (their running score is kept). | — |
| custom_scorer | optional ZLD_SCORER | A scorer from another node, e.g. [Event Order Verifier](#event-order-verifier). | — |
| rejuvenate_steer_k | 1–256 (1, optional) | Zero-call steered noise for rejuvenation: copies of the same ancestor take noise draws that point away from each other (per site, best of K). | Higher spreads resampled duplicates further apart. 1 = plain draws. |
| log_tag | text (empty, optional) | If set, each run appends a JSON summary of this node's own numbers (ESS and scores at every check) to `output/zld_runs/<tag>.jsonl` for the comfy-compare runner ([run-log interface](../../RUNLOG.md)). | Empty = console only. |

The scorers are local stand-ins for the paper's reward models (ImageReward, aesthetic scores), which are not part of ComfyUI. The sampler always uses Euler steps; the sampler connected to the guider is ignored.

---------------------

### Search Recycler (GEARS)

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/samplers`. Candidate recycling, after [GEARS](https://arxiv.org/abs/2608.29322). In a search, losing candidates are normally thrown away. GEARS instead re-noises a loser to the current noise level and continues it with a repaired prompt, so the search keeps its width without starting new seeds from scratch. This node holds the recycling settings and plugs into **both** search samplers (Seed Pruning and NR-SMC) through a `recycler` socket, so any future search sampler can use the same settings. In **VLM repair** mode the model's own vision-language text encoder (Qwen3.5 for MOSS, Gemma 3 for LTX-2, Qwen3-VL for Qwen-Image 2.1 and H3) looks at the decoded loser and rewrites the prompt, so no separate MLLM is needed. <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

<img src="../diagrams/search-recycler.svg" alt="Search Recycler wiring diagram (with NR-SMC; Seed Pruning takes it the same way)" width="100%">

**Example workflow:** [search-recycler.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/search-recycler.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| count | 0–16 (1) | Losers recycled at each ranking. | More keeps the search wider and costs more. GEARS recycles the bottom half. 0 turns recycling off. |
| mode | re-noise only / repair conditioning / VLM repair (VLM repair) | What the recycled candidate continues with. | **re-noise only**: same prompt, fresh noise. **repair conditioning**: switches to `repair_positive`. **VLM repair**: the text encoder writes a new prompt from the picture. |
| prompt | text | VLM repair: the original prompt, so the VLM knows what was asked for. | — |
| max_tokens | 16–1024 (160) | Length limit of the repaired prompt. | — |
| sigma_split | 0–1 (0.5) | Above this noise level the repair focuses on layout and motion, below it on detail and artefacts. | GEARS uses a motion stage then a visual stage. |
| repair_positive | optional CONDITIONING | The prompt for repair conditioning mode. | — |
| clip, vae | optional | VLM repair: the model's own text encoder and the VAE to decode the loser. | Video losers are shown to the VLM as 4 keyframes side by side. |
| steer_k | 1–256 (1, optional) | Seed Pruning only. A recycled loser's fresh noise is picked per latent site as the best of K draws toward the winners' mean x0 (zero-call steered noise). | Higher re-enters closer to what is working (less diversity). 1 = plain draw. |
| event_repair | on / off (off, optional) | With an [Event Order Verifier](#event-order-verifier) as scorer and an Ordered Events / Timed Prompt Guider: a recycled candidate gets its own event windows, moved against the timing error the verifier measured on it (at most half a window per repair) and widened when its event barely showed. | Runs before any prompt repair; both can be on. |
| log_tag | text (empty, optional) | If set, each run appends a JSON summary of this node's own numbers (every prompt repair; written when the host sampler finishes) to `output/zld_runs/<tag>.jsonl` for the comfy-compare runner ([run-log interface](../../RUNLOG.md)). | Empty = console only. |

If the text encoder checkpoint can't generate text, VLM repair falls back to re-noising with the current prompt and says so in the console.

---------------------

### LiveSeed Calibrate Sampler

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/samplers`. Teaches the Seed Pruning Sampler to rank seeds by the model's **own attention entropy**, after [LiveSeed](https://arxiv.org/abs/2612.00114). The paper finds that how spread out the self-attention (U-Nets) or joint attention (MMDiTs) is during the first denoising steps predicts how people rate the finished image (Spearman 0.40 on SDXL, 0.38 on SD3.5-Medium, above seven post-hoc evaluators), with no decoding and no reward model. Which blocks and steps matter, and in which direction, differs per model, so it has to be calibrated once per backbone. <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

This node wraps a sampler. Each time the workflow runs, it runs `candidates` seeds of the current prompt to the end, records the normalised row entropy of every self-attention call up to `max_step_fraction` of the steps (averaged over heads, a spread of query rows and both CFG branches), and scores each finished candidate with `judge`. The pool is added to `profile_name`. Queue many different prompts into the same profile (paper: 200). It returns the judge's best candidate, so the calibration runs are usable output.

Then set Seed Pruning Sampler's `scorer` to **attention entropy (LiveSeed)** and its `liveseed_profile` to the same name. At each prune point it z-scores the readings within the seed pool and ranks with ridge weights fitted on the profile (LiveSeed-Max; the ridge strength is chosen by leave-one-prompt-out, using the within-prompt gain of the picked seed). The **LiveSeed early exits (10% / 20%)** schedule prunes where the paper does; PSP and TTSnap also work as long as the prune points fall inside the calibrated `max_step_fraction`.

<img src="../diagrams/liveseed-calibrate-sampler.svg" alt="LiveSeed Calibrate Sampler wiring diagram" width="100%">

**Example workflow:** [liveseed-calibrate-sampler.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/liveseed-calibrate-sampler.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| candidates | 2–64 (10) | Seeds per prompt, all run to the end. | More gives the fit more contrast per prompt and costs more. Paper: 10. |
| max_step_fraction | 0.02–1 (0.25) | Readings are taken up to this fraction of the steps. | Must cover Seed Pruning's prune points. Higher costs a little more recording time. |
| judge | latent detail / decoded detail / clip vision reference (decoded detail) | What "better" means for the fit. | The paper used HPSv2.1. These are the pack's local proxies; the entropy scorer can only learn what the judge rewards. |
| profile_name | text (default) | Profile file, `output/zld_liveseed/<name>.json`. | Keep one profile per model (and ideally per resolution). |
| reset_profile | on/off (off) | Start the profile over. | — |
| query_rows | 16–65536 (256) | Query rows per attention call used for the entropy. | More is closer to the full mean and slower. Use the same value in Seed Pruning. |
| vae, clip_vision, reference_image | optional | For the decoded judges. | — |
| log_tag | text (empty, optional) | If set, each run appends a JSON summary of this node's own numbers (judge score per candidate) to `output/zld_runs/<tag>.jsonl` for the comfy-compare runner ([run-log interface](../../RUNLOG.md)). | Empty = console only. |

Seed Pruning's two new optional inputs are `liveseed_profile` (default `default`) and `query_rows` (256). With fewer than three prompts in the profile the ridge strength is fixed at 10 instead of cross-validated. Recording does not change the model's output (checked bit for bit). The draft cache skips model calls, and skipped calls record nothing, so the sampler warns when both are on.

---------------------

### Motion Floor

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/samplers`. A gate for the video search samplers, after [The Inactivity Shortcut](https://arxiv.org/abs/2612.04640). That paper shows that best-of-N with physics or consistency rewards quietly picks near-static video. A frozen clip is "consistent". The gate measures each candidate's x0 preview: motion is the mean temporal change over the clip's spread, and texture is the high-frequency share of that change (sliding a texture is not motion). A candidate whose energy (motion × texture^w) falls below `floor_ratio` × the median of the pool ranks below every moving candidate, whatever the scorer says. If every candidate is gated, the gate steps aside. Images pass untouched. No decode and no model calls. <!--zld-tags-->Added in pack 1.0.0.<!--/zld-tags-->

Connect it to Seed Pruning Sampler's or NR-SMC's `motion_gate` input.

<img src="../diagrams/motion-floor.svg" alt="Motion Floor wiring diagram" width="100%">

**Example workflow:** [motion-floor.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/motion-floor.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| floor_ratio | 0.0–1.0 (0.5) | A candidate is gated when its motion energy is below this fraction of the pool's median. 0 = only min_energy counts. | — |
| texture_weight | 0.0–2.0 (0.5) | How much the texture of the motion counts: energy = motion x texture^w. Texture is the share of the frame-to-frame change that is spatial detail, not a global fade, brightness drift or smear. 0 = motion only. | — |
| min_energy | 0.0–10.0 (0.0) | Absolute floor on the motion energy (the console prints each candidate's value). 0 = off. | — |
| skip_first_frame | on / off (on) | Leave out the first latent frame (LTX-2 and H3 encode it as a single image frame, which adds a jump). | — |

---------------------

### Seed Pruning: draft cache and commit (CachedSearch)

Seed Pruning Sampler has three new optional inputs. `cache_threshold` (0–1, default 0 = off) lets the candidates explore with an EasyCache-style skip, after [CachedSearch](https://arxiv.org/abs/2607.23159): while the accumulated change of the input stays below the threshold, the last model update is reused instead of calling the model. The paper uses 0.02 on LTX-2. With `commit` on (the default), the winning candidate is then re-run from its own start noise at full compute, applying the same recycling events it went through, so the cache only affects which seed wins, not the final picture. The paper found cached drafts beat drafts with fewer steps or at lower resolution. `recycler` takes a Search Recycler. A new schedule, **Best-of-N (score at the end)**, runs every candidate to the end and keeps the best; it is mostly useful with the draft cache.

---------------------

### Steered Noise Sampler

<!--zld-tags--><img alt="node v1.0.1" src="https://img.shields.io/badge/node%20version-1.0.1-57606a?style=flat-square"><details><summary>Update history</summary><ul><li><b>1.0.1</b> (2026-12-30): Fixed: a noise mask on the latent (inpainting, locked sound) is now respected. Before, the masked part was sampled as well.</li></ul></details><!--/zld-tags-->

`ZLD/sampling/samplers`. A flow sampler whose fresh noise is steered, after DDCM / [Foresight-DDCM](https://arxiv.org/abs/2612.01787). Each step splits the state into x0 and the noise it carries, keeps √(1−η²) of that noise, and adds η of fresh noise. The fresh noise is chosen **per latent site** as the best of K draws toward the target (the input latent or a reference latent), then rescaled to unit spread. A whole-tensor best-of-K barely moves in high dimensions; per site it does. η = 0 is plain Euler. img2img and reference runs stay closer to their source with no extra model calls. The same picker is used by Search Recycler's `steer_k` and NR-SMC's `rejuvenate_steer_k`. <!--zld-tags-->Added in pack 1.0.0.<!--/zld-tags-->

<img src="../diagrams/steered-noise-sampler.svg" alt="Steered Noise Sampler wiring diagram" width="100%">

**Example workflow:** [steered-noise-sampler.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/steered-noise-sampler.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| eta | 0.0–1.0 (0.5) | Share of fresh noise injected per step (eps' = sqrt(1-eta^2) eps_hat + eta z). 0 = deterministic flow step (Euler). | — |
| k | 1–1024 (16) | Noise draws per latent site; the one that points most toward the target is kept. 1 = plain ancestral sampling. Cost is memory and a dot product, no model calls. | — |
| target | input latent / reference latent / none (input latent) | What the injected noise leans toward. input latent: the sampler's input (img2img / V2V fidelity). reference latent: the reference input (same size as the latent). | — |
| start_percent | 0.0–1.0 (0.0) | First step (fraction of the run) that steers. | — |
| end_percent | 0.0–1.0 (0.8) | Last step that steers; later steps use plain draws. | — |
| reference | optional LATENT | reference latent target: a latent of the same size as the one being sampled (video part for AV). | — |
| audio | steer / plain (steer, optional) | Audio-video latents: steer the audio noise too, or keep plain draws there. | — |

---------------------

### Ordered Events Guider

<!--zld-tags--><img alt="ZLD original" src="https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/guiders`. The *construct* step of ordered events (digest synthesis S1, around [LogicDirector](https://arxiv.org/abs/2612.02684)). An ordered event list becomes [Timed Prompt Guider](audio-and-music.md#timed-prompt-guider-freeaudio) windows on the video stream: each event gets its share of the clip, in order, with soft edges, mixed with the global prompt. The order is built in instead of hoped for. One event per line, or "A then B then C"; a leading `2:` makes an event twice as long. 1 + events model calls per step (+ negative). <!--zld-tags-->Added in pack 1.0.0.<!--/zld-tags-->

<img src="../diagrams/ordered-events-guider.svg" alt="Ordered Events Guider wiring diagram" width="100%">

**Example workflow:** [ordered-events-guider.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/ordered-events-guider.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| model | MODEL | The model to patch. | — |
| clip | CLIP | Text encoder for the event captions. | — |
| positive | CONDITIONING | The global prompt for the whole clip. | — |
| negative | CONDITIONING | Negative prompt. | — |
| events | text | The events in order, one per line (or 'A then B then C'). An optional leading 'weight:' sets an event's relative length, e.g. '2: he walks in'. Each caption should describe only its own event. | — |
| cfg | 0.0–100.0 (4.0) | Guidance scale for the global and the event prompts. | As for CFGGuider. |
| overlap | 0.0–1.0 (0.1) | How far neighbouring event windows overlap (fraction of the clip). | — |
| soft | 0.0–1.0 (0.06) | Cross-fade width at window edges (fraction of the clip). | — |
| global_weight | 0.0–1.0 (0.3) | Share of the global prompt's prediction mixed into every window. | — |

---------------------

### Event Order Verifier

<!--zld-tags--><img alt="ZLD original" src="https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/samplers`. The *verify* step: a search scorer (`custom_scorer` on Seed Pruning or NR-SMC). LogicDirector reads cross-attention maps, which needs per-model hooks. This verifier asks the model instead, as a per-frame diffusion classifier. The candidate's x0 is re-noised to `probe_sigma` with one fixed noise, shared by every event and candidate so the comparison is paired. The model then predicts x0 once with the global prompt and once per event prompt. An event's evidence on a frame is how much closer its prediction lands to the candidate than the global prompt's does. A softmax shares each frame between the events, which gives each event a centre in time. The score is the soft fraction of event pairs in the right order, plus how much of each event's own window it fills. <!--zld-tags-->Added in pack 1.0.0.<!--/zld-tags-->

It uses the guider's own event windows when the search runs an Ordered Events or Timed Prompt Guider. Otherwise give it `clip` and `events`. Cost: (events + 1) × probes model calls per candidate at each prune point or check.

The *repair* step is Search Recycler's `event_repair`: a recycled candidate keeps its x0 and continues with its own windows, moved against the error measured on it.

<img src="../diagrams/event-order-verifier.svg" alt="Event Order Verifier with Seed Pruning wiring diagram" width="100%">

**Example workflow:** [event-order-verifier.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/event-order-verifier.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| probe_sigma | 0.05–1.0 (0.6) | Noise level the candidate is re-noised to before the event prompts are compared. Mid values judge layout and motion; lower values judge detail. | — |
| probes | 1–4 (1) | Number of probe noise levels, spread from probe_sigma down to probe_sigma/2 and averaged. Each costs events + 1 model calls per candidate. | — |
| order_weight | 0.0–10.0 (1.0) | Weight of the 'events in the right order' term (0..1). | — |
| coverage_weight | 0.0–10.0 (0.5) | Weight of the 'each event fills its own window' term (0..1). | — |
| sharpness | 0.1–50.0 (4.0) | How decisively each frame is assigned to the event that explains it best. | — |
| seed | 0–∞ (0) | Seed of the shared probe noise. | — |
| clip | optional CLIP | Only when the search's guider is not an Ordered Events / Timed Prompt Guider: encodes the events below. | — |
| events | text (optional) | Only with clip: the events in order (same format as Ordered Events Guider). | — |

Tested on tiny random models (mechanics, scoring on synthetic evidence, repair direction), not on real renders.

---------------------

### Noise Bank Noise / Noise Bank Store

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling`. A memory of good starting noises, after the RANP half of MIDS ([arXiv 2612.14244](https://arxiv.org/abs/2612.14244)). The bank keeps, per stored prompt, its L best (noise, reward) pairs, keyed by the prompt's text embedding (the pooled embedding when the model has one, else the mean token embedding; cosine similarity). For a new prompt the most similar stored prompts are retrieved and every stored noise becomes a mixture component: a_k = similarity × min-max-normalised reward, weight w_k = a_k / Σa, spread σ_k = σ_min + (σ_max − σ_min)(1 − ā_k), z ~ Σ w_k N(z_k, σ_k² I). With no match the draw is plain fresh noise, so an empty bank behaves like RandomNoise. Noise Bank Store regenerates the run's noise, scores the images (decoded detail, CLIP-vision similarity to a reference, or your own rating) and stores the best (or all) under the prompt: it joins the closest entry when similarity > τ_m, else starts a new one. A stored noise of another resolution is resampled with the pack's integral (splat) noise, so it stays unit white noise. Files: `output/zld_noisebank/<name>/` (index.json + safetensors; nothing is unpickled). Keep one bank per model family. The paper does not give the embedding, retrieval size, L, τ_m or σ range (they are in an unpublished supplement); the defaults here are this pack's choices. <!--zld-tags-->Added in pack 1.0.0.<!--/zld-tags-->

<img src="../diagrams/noise-bank.svg" alt="Noise Bank wiring diagram" width="100%">

**Example workflow:** [noise-bank.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/noise-bank.json)

**Noise Bank Noise**

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| positive | CONDITIONING | The prompt the noise is for (its text embedding is the bank key). | — |
| noise_seed | 0–18446744073709551615 (0) | — | — |
| bank_name | text (default) | Bank folder: output/zld_noisebank/<name>/ (letters, digits, . _ -). One bank per model family (noise shapes and prompt embeddings must match). | — |
| retrieve | 1–64 (4) | Stored prompts retrieved (their noises all join the mixture). Not given in the paper. | More prompts = a broader mixture (more variety, less targeted). |
| min_similarity | -1.0–1.0 (0.5) | Prompts less similar than this (cosine of the text embedding) are ignored; with no match the draw is fresh noise. | Higher only reuses noises from closely matching prompts. |
| sigma_min | 0.0–2.0 (0.2) | Spread around the most trusted stored noise (highest relevance x reward). | Lower = draws stick closer to trusted stored noises. |
| sigma_max | 0.0–2.0 (0.6) | Spread around the least trusted one. | Higher = more exploration around weak matches. |
| scale_mode | paper / variance preserving (paper) | paper: z = z_k + sigma n (as in the paper; norm grows by sqrt(1+sigma^2)). variance preserving: divides by sqrt(1+sigma^2) so it stays unit noise. | variance preserving keeps the noise norm right for large sigma. |
| explore | 0.0–1.0 (0.0) | Share of batch draws that ignore the bank (fresh noise), so new winners can be found. Not in the paper. | Higher finds new winners; 0 always exploits the bank when it matches. |

**Noise Bank Store**

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| images | IMAGE | The finished images of this run (one per batch item). | — |
| noise | NOISE | The same NOISE node the run used (its noise is regenerated, so it must be deterministic). | — |
| latent | LATENT | The run's input latent (gives the noise its shape). | — |
| bank_name | text (default) | — | — |
| judge | decoded detail / clip vision reference / rating (decoded detail) | How the batch is scored. rating: use the rating value (your own judgement) for every image. | — |
| rating | -100.0–100.0 (1.0) | — | — |
| store | best of batch / all (best of batch) | — | all also stores losers (with their lower reward); best of batch keeps the bank lean. |
| top_l | 1–64 (4) | Noises kept per stored prompt (the L best by reward). | More noises per prompt = more mixture components. |
| match_threshold | 0.0–1.0 (0.9) | tau_m: a prompt this similar to a stored one joins its entry; otherwise it starts a new entry. | Higher splits near-identical prompts into separate entries; lower merges loosely related prompts. |
| clip_vision | CLIP_VISION (optional) | — | — |
| reference_image | IMAGE (optional) | — | — |

---------------------

### MIDS Sampler

<!--zld-tags--><img alt="node v1.0.1" src="https://img.shields.io/badge/node%20version-1.0.1-57606a?style=flat-square"><details><summary>Update history</summary><ul><li><b>1.0.1</b> (2026-12-30): Fixed: a noise mask on the latent (inpainting, locked sound) is now respected. Before, the masked part was sampled as well.</li></ul></details><!--/zld-tags-->

`ZLD/sampling/samplers`. The whole MIDS method as one sampler: N starting noises (the run's own plus N−1 drawn from the Noise Bank, or fresh), each denoised with Euler steps and Detail-Sensitive Reward Evaluation (DSRE) in the early-middle window t ∈ [0.15, 0.5]. At a DSRE step the detail map D = mean_c |x̂₀_t − x̂₀_prev| + λ_e mean_c(|∂_h x̂₀| + |∂_w x̂₀|) picks the high-response region, softened into a mask M. Each of K branches refreshes the noise residual (ε̃ = √(1−η²) ε + η z), builds z̃ = (1−s) x̂₀ + s ε̃ and z_mix = (1−M) z_t + M z̃, and is scored S = (1−λ_s) R(x̂₀(z̃)) + λ_s R(x̂₀(z_mix)). The best branch replaces the state when it beats the base score R(x̂₀_t). The best final candidate is returned and its noise stored in the bank (online memory update). Cost per candidate: the normal steps + 2K calls per DSRE step. The reward is one of the pack's local proxies (the paper uses ImageReward). Paper: FLUX.1-dev GenEval 0.652 → 0.764 at 800 NFE (FK steering 0.721 at the same budget). Works on image, video and audio-video latents (DSRE acts on the first part). `log_tag` writes a run-log row. <!--zld-tags-->Added in pack 1.0.0.<!--/zld-tags-->

<img src="../diagrams/mids-sampler.svg" alt="MIDS Sampler wiring diagram" width="100%">

**Example workflow:** [mids-sampler.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/mids-sampler.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| candidates | 1–64 (4) | Starting noises tried (N). The first is the run's own noise; the others come from the bank (or fresh). | More = better best-of-N, linear cost. |
| branches | 0–32 (4) | DSRE branches per selection step (K; paper default 4, gains flatten after 4). 0 = no DSRE. | More branches per DSRE step = more chances to fix detail; 2K extra calls per step. |
| dsre_start | 0.0–1.0 (0.15) | DSRE window start (fraction of the run). Paper: 0.15. | Earlier works on layout-level detail. |
| dsre_end | 0.0–1.0 (0.5) | DSRE window end. Paper: 0.5. | Later reaches finer texture but swaps matter less. |
| every | 1–50 (1) | Run DSRE every n steps inside the window (each costs 2K model calls). | Higher = cheaper, fewer swaps. |
| lambda_e | 0.0–10.0 (1.0) | Weight of the spatial-edge term against the step-to-step x0 change in the detail map. | Higher weighs edges over step-to-step change in where branches refresh. |
| lambda_s | 0.0–1.0 (0.5) | Weight of the region-mixed prediction's reward against the fully refreshed one. | Higher trusts the region-mixed prediction more. |
| region_keep | 0.01–1.0 (0.3) | Share of latent sites with the highest detail response that get refreshed. | Larger refreshes more of the image per branch. |
| smooth_kernel | 1–15 (3) | Local-average kernel that softens the region mask. | — |
| refresh | 0.0–1.0 (0.5) | eta: share of new noise in the refreshed residual (1 = all new). | Higher = branches differ more from the base. |
| judge | latent detail / decoded detail / clip vision reference (decoded detail) | Reward (the paper uses ImageReward; these are the pack's local proxies). | — |
| bank_name | text (empty) | Noise Bank to draw candidates from and store the winner in. Empty = no memory (DSRE + best-of-N only). | — |
| retrieve | 1–64 (4) | Stored prompts retrieved (their noises all join the mixture). Not given in the paper. | More prompts = a broader mixture (more variety, less targeted). |
| min_similarity | -1.0–1.0 (0.5) | Prompts less similar than this (cosine of the text embedding) are ignored; with no match the draw is fresh noise. | Higher only reuses noises from closely matching prompts. |
| sigma_min | 0.0–2.0 (0.2) | Spread around the most trusted stored noise (highest relevance x reward). | Lower = draws stick closer to trusted stored noises. |
| sigma_max | 0.0–2.0 (0.6) | Spread around the least trusted one. | Higher = more exploration around weak matches. |
| scale_mode | paper / variance preserving (paper) | paper: z = z_k + sigma n (as in the paper; norm grows by sqrt(1+sigma^2)). variance preserving: divides by sqrt(1+sigma^2) so it stays unit noise. | variance preserving keeps the noise norm right for large sigma. |
| store_winner | on/off (on) | — | — |
| top_l | 1–64 (4) | — | More noises per prompt = more mixture components. |
| match_threshold | 0.0–1.0 (0.9) | — | Higher splits near-identical prompts into separate entries; lower merges loosely related prompts. |
| vae | VAE (optional) | — | — |
| clip_vision | CLIP_VISION (optional) | — | — |
| reference_image | IMAGE (optional) | — | — |
| log_tag | text (empty) | If set, each sampling run appends a JSON summary of this node's own numbers to output/zld_runs/<tag>.jsonl (letters, digits, . _ - only). The comfy-compare runner fills this in and reads it back. Empty = console only. | — |

---------------------

### ReSeed Noise Init

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/latent`. Repairs the start noise for prompts with several subjects, so they stop blending into each other or going missing. After [ReSeed](https://arxiv.org/abs/2612.24045) (Algorithm 1), training-free: <!--zld-tags-->Added in pack 1.1.0.<!--/zld-tags-->

1. **Partial denoise per subject.** The same start noise is denoised for `partial_steps` steps of the run's own schedule with each subject alone (its phrase, or a reference conditioning).
2. **Injection.** The `top_k` patches where each subject's attention is strongest in its own partial latent replace, rank by rank, the patches where the full prompt places that subject. Sampling then runs normally from the edited noise.
3. **Centre-of-mass step (optional, `com_iters`).** Before injection, gradient steps on the noise push the subjects' attention centres apart (three or more subjects: the area of their polygon). This needs a backward pass through the model: fine on Krea 2, Klein or FIBO 2, heavy on 20B+ models. The paper's SD 3 runs skip it, so it is off by default.

The attention maps are the image-to-text slice of the model's joint or cross-attention (the hook RefAM Segment uses), smoothed with the paper's 3×3 Gaussian. One patch is one model token.

**Two extensions beyond the paper:**
- **Reference mode:** wire `subject_cond_N` with a conditioning that carries that subject's picture (a Qwen-Image 2.1, Klein or FIBO 2 edit conditioning, or an H3 picture reference). Its partial denoise then follows the reference instead of the phrase.
- **Audio-video mode (`audio`, LTX-2 and MiniMax H3):** injection also runs on the audio stream, with 1-D maps over time. Example: subjects "dog barking" / "church bells".

The paper's gains are largest on older models (win rate against the base seed: 77 % SD 1.4, 73 % SD 2.1, 58 % SD 3), so expect a smaller lift on today's models.

<img src="../diagrams/reseed-noise-init.svg" alt="ReSeed Noise Init wiring diagram" width="100%">

**Example workflow:** [reseed-noise-init.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/reseed-noise-init.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| model, clip | MODEL, CLIP | The model and text encoder of the run. | — |
| prompt | text | The full prompt (the same text as your positive). | — |
| subjects | text, one per line | Each subject as its words appear in the prompt (the paper takes each noun with the word before it). | — |
| latent, sigmas | LATENT, SIGMAS | The run's empty latent and its own sigmas. | — |
| seed | 0–2⁶⁴−1 (0) | Seed of the start noise. Use the same seed nowhere else; the NOISE output already carries it. | — |
| partial_steps | 1–100 (10) | t: steps each subject is denoised alone (paper 10). | More gives each subject clearer early features to inject; it costs t model calls per subject. |
| top_k | 1–4096 (10) | k: patches injected per subject (paper 8 on SD 1.4, 10 on SD 2.1 / SD 3). | More strengthens each subject's foothold; too many paints the partial latent in. |
| cfg | 1–30 (4.5) | CFG of the partial denoise (paper 4.5 on SD 3). Needs `negative`. | — |
| com_iters | 0–50 (0) | Centre-of-mass steps (paper 15 / 5 on SD 1.4 / 2.1, none on SD 3). | More separates the subjects; too many push them out of frame. Each step is one forward and one backward pass. |
| com_step | 0–2 (0.05) | Size of each centre-of-mass step, relative to the noise. The paper does not give it. | — |
| blocks | auto / all / indices (auto) | Blocks whose attention is read. | — |
| audio | on / off (off) | LTX-2 / H3: also inject in the audio stream. | — |
| negative | CONDITIONING (optional) | Negative for the partial denoise. | — |
| subject_cond_1–4 | CONDITIONING (optional) | Reference mode: the conditioning used for that subject's partial denoise. | — |
| **outputs** | noise, maps | NOISE for SamplerCustomAdvanced (built for this latent), and each subject's map in the full prompt with its injected patches in yellow. | — |

---------------------

### Jacobian Energy Seed Pick

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling`. Tries several seeds and keeps the one whose noise sits in the smoothest region of the noise-to-image map, after [The Jacobian Energy Deficit](https://arxiv.org/abs/2612.27729). The Jacobian energy of a noise says how much the image changes when that noise is nudged. The paper finds that low-energy noises give more typical images with fewer broken ones, at some cost in variety, and that high-energy noises sit where the model has to stretch between different images. Each candidate seed's noise (ComfyUI's normal noise for that seed) is nudged in a few random directions, and a short Euler run of the whole schedule shows how far the result moves. The chosen noise goes straight into SamplerCustomAdvanced, and with `bank_name` it is also stored in a **Noise Bank** (reward −log energy), so MIDS and Noise Bank Noise can reuse it. <!--zld-tags-->Added in pack 1.3.0.<!--/zld-tags-->

The paper measures the energy with gradients through the full 20-step sampler. ComfyUI's models run without gradients, so here the probes are finite differences on a shorter run. Cost per candidate: (probes + 1) runs of `probe_steps` model calls. Checks, tiny random models only: on a known linear map the estimate is within 5% of the true value; on Wan, Krea 2 and LTX-2 the returned noise is exactly ComfyUI's noise for the picked seed.

<img src="../diagrams/jacobian-energy-seed-pick.svg" alt="Jacobian Energy Seed Pick wiring diagram" width="100%">

**Example workflow:** [jacobian-energy-seed-pick.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/jacobian-energy-seed-pick.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| guider, sigmas, latent_image | GUIDER, SIGMAS, LATENT | The run the seed is for. | — |
| seed | integer (0) | Candidates are seed, seed + 1, … | — |
| candidates | 1–256 (8) | Seeds scored. | More finds a lower energy and costs proportionally more. |
| probes | 1–64 (4) | Random nudges per seed. | Paper: 8. More = a steadier estimate. |
| probe_steps | 1–100 (8) | Steps of the short run the energy is measured on (the schedule resampled). | Paper: the full 20-step run. Fewer = cheaper, rougher. |
| epsilon | 0.0001–1 (0.01) | Size of each nudge. | — |
| pick | lowest JE (typical) / median JE / highest JE (unusual) | Which candidate to return. | Lowest = typical, cleaner images; highest = the most unusual. |
| positive | CONDITIONING (optional) | With `bank_name`: the prompt key in the Noise Bank. | — |
| bank_name | text (empty, optional) | Also store the picked noise in this Noise Bank. | Empty = don't store. |
| **outputs** | noise, seed, report | The picked noise (NOISE), its seed, and every candidate's energy. | — |

---------------------

### Variety Mix: record, plan, draw

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"><!--/zld-tags-->

`ZLD/utils`. A model tuned to please draws eight good boats that are all the same boat. Its other settings (a weaker LoRA, the base model, reworded prompts, another `cfg`) still draw the lost ones. [MOSAIC](https://arxiv.org/abs/2612.44956) shares a grid of pictures out among such settings, so that you see the most different correct pictures for the same number of samples.

1. **Variety Record:** make about 16 pictures per setting for a few dozen prompts, and record them.
2. **Variety Plan** works out how many pictures of a grid each setting should make.
3. **Variety Mix** hands out prompt, LoRA strength, `cfg` and seed, one row per picture.

You can skip the first two steps and type the shares yourself. For layout prompts, the paper also groups pictures by where a detector finds the objects; that part is not included.

<img src="../diagrams/variety-mix.svg" alt="Variety Mix: record, plan, draw wiring diagram" width="100%">

**Example workflow:** [variety-mix.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/variety-mix.json)

---------------------

#### Variety Record

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

Stores what the pictures look like to a vision model, and which of them are correct. Files are in `output/zld_variety`. <!--zld-tags-->Added in pack 1.7.0.<!--/zld-tags-->

**Example workflow:** [variety-mix.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/variety-mix.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| images | IMAGE | Pictures of one prompt made with one setting. | The paper uses 16 per prompt and setting. |
| clip_vision | CLIP_VISION | The model that judges which pictures are alike. DINOv2 is what the paper uses. Keep one model per menu. | — |
| menu | text (my_menu) | Name of the collection in output/zld_variety. | — |
| setting | text (tuned) | Name of the setting that made these pictures, e.g. tuned, base, lora 0.75. | — |
| prompt | text (empty) | The prompt, only used to keep prompts apart. Every setting needs the same prompts. | — |
| correct | text (all) | all, or one yes / no per picture: which ones show what was asked for. Can come from a vision model's answers. Wrong pictures don't count as variety. | — |
| replace | on / off (off) | Drop what was recorded before for this setting and prompt instead of adding to it. | — |
| **outputs** | report | What the menu holds so far. | — |

---------------------

#### Variety Plan (MOSAIC)

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

Groups the correct pictures of every prompt into ideas and finds the shares that cover the most ideas, without giving up more accuracy than you allow. The paper's search tries 12 trade-offs; the best one is then refined further here. <!--zld-tags-->Added in pack 1.7.0.<!--/zld-tags-->

**Example workflow:** [variety-mix.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/variety-mix.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| menu | text (my_menu) | The collection recorded with Variety Record. | — |
| tuned | text (tuned) | The setting you use now. The plan may be at most allowed_drop less accurate. | — |
| base | text (base) | The untuned model's setting, for the variety the tuning has cost. May be empty. | — |
| grid | 1–64 (8) | Pictures per prompt that the plan shares out. Needs at least this many recorded per setting and prompt. | — |
| allowed_drop | 0–1 (0.02) | How much accuracy may be given up for variety. | 0.02 = two points. |
| alike | 0.01–1.5 (0.34) | Cosine distance below which two pictures count as the same idea. | 0.34 is the paper's value for DINOv2; other models need another. |
| **outputs** | shares, report | Pictures per setting for Variety Mix, and the expected gain. | — |

---------------------

#### Variety Mix

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

Everything after this node runs once per row. A setting line looks like `lora 0.6 | lora=0.6`, or `base | lora=0 | cfg=4 | rewrite`. <!--zld-tags-->Added in pack 1.7.0.<!--/zld-tags-->

**Example workflow:** [variety-mix.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/variety-mix.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| settings | text (tuned) | One setting per line: name \| lora=strength \| cfg=value \| rewrite. Leave out what stays as it is. | — |
| shares | text (tuned: 5, base: 3) | How many pictures each setting makes. Connect Variety Plan, or type it. | — |
| prompt | text (empty) | The prompt. Settings marked `rewrite` use the rewrites instead. | — |
| cfg | 0–30 (3.5) | For settings that don't give their own. | — |
| seed | 0–2^64 (0) | First seed; every picture gets the next one. | — |
| rewrites | text (empty), optional | Reworded prompts, one per line, for settings marked rewrite. | — |
| **outputs** | prompt, lora_strength, cfg, seed, setting | One row per picture, for the text encoder, Load LoRA and the sampler, plus the setting's name for file names. | — |
