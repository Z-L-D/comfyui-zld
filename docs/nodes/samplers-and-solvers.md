# Samplers and solvers

[All nodes](../../README.md#contents)

Samplers, solvers and SAMPLER wrappers. They work with any guider unless noted.

---------------------

### SA-RF-Solver Sampler

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/solvers`. A stochastic sampler for rectified-flow models (LTX-2, H3, Flux, SD3, Wan). Each step predicts the clean image, then re-noises it with a mix of the predicted noise and fresh noise (DDIM-η for flow models). Use it as the `sampler` input of SamplerCustomAdvanced. <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

<img src="../diagrams/sa-rf-solver.svg" alt="SA-RF-Solver Sampler wiring diagram" width="100%">

**Example workflow:** [sa-rf-solver.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/sa-rf-solver.json)

| Parameter | Range (default) | What it controls | Raising / lowering |
|---|---|---|---|
| eta | 0–2 (1.0) | Share of fresh noise injected each step. 0 is a deterministic ODE (like Euler), and 1 replaces all predicted noise with fresh noise (ancestral). | Higher gives more variety and self-correction (better on LTX-2), with less carry-over of early mistakes, but slightly softer results and less seed reproducibility between step counts. Lower is more deterministic and follows the trajectory tightly. Above 1 adds extra noise (experimental): grainier output that needs more steps. |
| s_noise | 0–2 (1.0) | Scale of the fresh noise. Only matters when eta is above 0. | Above 1 over-noises: more grain and texture, and can stay noisy at low step counts. Below 1 under-noises: smoother, flatter and sometimes darker or waxy. |
| predictor | euler / rf_solver_2 / ab2 (euler) | How the clean image is estimated. euler costs 1 model call per step. rf_solver_2 costs 2 and gives a better estimate. ab2 costs 1 and reuses the previous step's velocity. | rf_solver_2 is more accurate per step (useful at low step counts) for about twice the time. ab2 gets some of that accuracy at 1 call per step after the first, by reusing the previous step's velocity. |
| sde_start | 0–1 (0.0) | Lower edge of the noise range where `eta` applies, as a fraction of the first sigma. Below it, steps are deterministic. | Raise it (for example to 0.2) to make the last steps deterministic, for cleaner, less grainy final detail. |
| sde_end | 0–1 (1.0) | Upper edge of that range. Above it, steps are deterministic. | Lower it (for example to 0.8) so the first steps are deterministic, which locks composition earlier. |

---------------------

### RF-Solver Sampler

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/solvers`. A pure deterministic ODE sampler for rectified flow. Use it when you need exact reproducibility or inversion. For best quality on LTX-2, use SA-RF-Solver with eta 1.0. Based on [RF-Solver](https://arxiv.org/abs/2411.04746). <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

<img src="../diagrams/rf-solver.svg" alt="RF-Solver Sampler wiring diagram" width="100%">

**Example workflow:** [rf-solver.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/rf-solver.json)

| Parameter | Range (default) | What it controls | Raising / lowering |
|---|---|---|---|
| order | 1–2 (2) | 1 is Euler (1 model call per step). 2 is RF-Solver-2 (2 calls per step, second-order accurate). | 2 gives cleaner results at the same step count, or the same quality in fewer steps, at about twice the cost per step. 1 is fastest. |

---------------------

### Sampler wrappers

These four nodes take any SAMPLER (KSamplerSelect, SA-RF-Solver, ...) and return a SAMPLER, so they slot in between KSamplerSelect and SamplerCustomAdvanced and work with any guider, including the ZLD ones. They can be chained. They are written for flow-matching models (LTX-2, H3, MOSS, Qwen-Image 2.1, ACE-Step XL, YuE 2, Flux, SD3, Wan).

---------------------

#### Temperature Sampler (TSR + VCTS)

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/samplers`. Two "temperature" knobs for flow models, at no extra cost. **TSR** ([Temporal Score Rescaling](https://arxiv.org/abs/2510.01184)) rescales each step's prediction by a noise-dependent factor, which trades between sharper, cleaner output and more varied output. **VCTS** ([variance-corrective temperature](https://arxiv.org/abs/2607.10853)) samples the early steps at a lower temperature by querying the model at a shifted noise level, which makes the layout more decisive without the over-saturation a plain score scale gives. Both are written in x0 form here, so they work with any sampler and any guider. <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

<img src="../diagrams/temperature-sampler.svg" alt="Temperature Sampler wiring diagram" width="100%">

**Example workflow:** [temperature-sampler.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/temperature-sampler.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| sampler | input | The sampler that does the stepping. It is wrapped, not replaced. | — |
| mode | TSR / VCTS / TSR + VCTS (TSR) | Which of the two corrections runs. | TSR acts over the whole run (inside the window below). VCTS acts only on the first `vcts_until` of the steps. Both can be combined. |
| tsr_k | 0.5–1.5 (0.93) | TSR temperature. 1.0 is off. | Below 1 gives crisper, cleaner detail with less noise texture; much below 0.85 starts to look plasticky. Above 1 adds variety and grain. The paper used 0.93 on SD3 and FLUX. |
| tsr_sigma_p | 0.05–20 (3.0) | How far into the low-noise steps the rescale reaches. | Higher keeps the effect alive into the late detail steps. Lower confines it to the early, high-noise steps (affects composition more than texture). |
| vcts_gamma | 0.3–1.5 (0.78) | VCTS temperature. 1.0 is off. | Below 1 makes early structure more decisive: fewer muddled or duplicated layouts, cleaner subjects. Too low flattens variety between seeds. Paper: 0.78 on SD3.5, 0.94 on SDXL. |
| vcts_until | 0–1 (0.33) | Fraction of the steps, from the start, where VCTS applies. | Higher lets it shape more of the run, including mid-level detail. The paper used the early third. |
| start_percent, end_percent | 0–1 (0.0, 1.0) | The window, as fractions of the steps, where TSR runs. | Narrow it to keep TSR off the first or last steps. |

---------------------

#### DiFA Sampler

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/samplers`. [DiFA](https://arxiv.org/abs/2607.17972) refines each step's x0 prediction using a consensus of the last few x0 predictions. Where the current prediction agrees with that history it is left alone. Where history consistently shows detail the current step lost, the detail is pushed back in. It costs no extra model calls. This is the paper's core method, not the extra tricks in the authors' v0.3 code. <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

<img src="../diagrams/difa-sampler.svg" alt="DiFA Sampler wiring diagram" width="100%">

**Example workflow:** [difa-sampler.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/difa-sampler.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| omega | 0–3 (0.7) | Refinement strength. 0 is off. | Higher sharpens and restores more detail that the history agrees on; too high gives crunchy, over-defined texture. The paper used 0.7. |
| history | 1–8 (3) | How many earlier x0 predictions form the consensus (K). | More is smoother and steadier; fewer reacts faster to the current step. |
| tau | 0–20 (4.0) | How much the consensus favours history entries that agree with the current prediction. | Higher trusts only the entries most similar to now; 0 weights them equally. |
| mu | 0–2 (0.3) | Penalty on history from far-away noise levels. | Higher trusts only the most recent steps; lower lets older, noisier predictions count. |
| snr_lo | −20–10 (−2.5) | DiFA is off below this log-SNR, on the noisiest steps where x0 is mostly guesswork. | Raise it to start DiFA later (detail steps only). −2.5 is about sigma 0.78. |
| start_percent, end_percent | 0–1 (0.0, 1.0) | The window, as fractions of the steps, where DiFA may run. | — |

---------------------

#### Noise Shaping Sampler (Seed Shaping + NLG)

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/samplers`. Improves the starting noise before sampling begins, so the seed already "leans toward" the prompt. **Seed shaping** ([Prompt-residual seed shaping](https://arxiv.org/abs/2511.07756)) probes the model once at high noise with and without the prompt, adds the part of the difference that is orthogonal to the noise, and renormalises it so it still looks like Gaussian noise. **NLG** ([Noise-Level Guidance](https://arxiv.org/abs/2509.13936)) repeats a similar step several times. It needs a guider with a positive and a negative (CFGGuider or any ZLD guider). <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

<img src="../diagrams/noise-shaping-sampler.svg" alt="Noise Shaping Sampler wiring diagram" width="100%">

**Example workflow:** [noise-shaping-sampler.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/noise-shaping-sampler.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| mode | seed shaping / NLG / seed shaping + NLG (seed shaping) | Which method runs. | Seed shaping costs 2 model calls in total. NLG costs 2 per iteration. |
| sigma_probe | 0.3–1.0 (0.9) | Noise level the model is probed at. | Higher reads the prompt's coarse layout; lower reads detail and can imprint texture into the noise. The paper probed at t = 900/1000. |
| shaping_delta | 0–40 (6.0) | Seed-shaping step size (scaled to your latent's size). | Higher commits harder to the prompt's layout: better adherence, less variety between seeds. Too high shows the prompt direction as a visible pattern. 0 is off. |
| nlg_iterations | 1–100 (10) | Number of NLG refinement steps. | More moves the noise further toward prompt-consistent layouts. The paper used 20 at cfg 1, 2 at cfg 7.5 and 10 for FLUX. |
| nlg_tau | 0–5 (0.5) | Maximum NLG change per iteration. | Higher converges faster and can overshoot. |
| nlg_jitter | 0–0.1 (0.001) | Fresh noise mixed in each NLG iteration to keep the noise Gaussian. | Leave at the paper's value. |

---------------------

#### Seed Pruning Sampler (PSP / TTSnap)

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/samplers`. Tries several seeds and keeps only the promising ones as sampling goes on. Every candidate runs to the first prune point, is scored on its x0 preview, and the bottom half is dropped. The survivors continue to the next prune point, and so on, until one remains. [Progressive Seed Pruning](https://arxiv.org/abs/2607.21591) prunes at 25% and 50% of the steps. [TTSnap](https://arxiv.org/abs/2511.22242) prunes every 20%. Candidates run one after another, so memory use is the same as a single run. Candidate 0 always uses the workflow's own noise, so with `candidates` 1 the output equals a normal run. <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

<img src="../diagrams/seed-pruning-sampler.svg" alt="Seed Pruning Sampler wiring diagram" width="100%">

**Example workflow:** [seed-pruning-sampler.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/seed-pruning-sampler.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| candidates | 1–64 (8) | Seeds tried at the start. The others use seed + offset. | More finds better seeds more often but costs more. With 8 candidates, the PSP schedule and keep_ratio 0.5, the total cost is about 4 full runs. |
| schedule | PSP (25% / 50%) / TTSnap (every 20%) / Best-of-N (score at the end) / LiveSeed early exits (10% / 20%) (PSP) | When pruning happens. | PSP decides early and is cheaper. TTSnap looks at more of each run before cutting, which helps when the early preview is unreliable. Best-of-N runs everything to the end; use it with the draft cache. LiveSeed prunes earliest and is meant for the attention entropy scorer. |
| keep_ratio | 0.1–0.9 (0.5) | Fraction of candidates kept at each prune point. | Lower is cheaper and trusts the scorer more. |
| scorer | latent detail / decoded detail / clip vision reference (latent detail) | How candidates are ranked. | **latent detail** needs nothing extra and works on every model, including audio latents. **decoded detail** decodes the preview and measures image sharpness (needs `vae`). **clip vision reference** decodes and compares against a reference image (needs all three optional inputs). The decoded scorers are for image and video models. **attention entropy (LiveSeed)** reads the model's own attention during the early steps and needs a profile from [LiveSeed Calibrate Sampler](search-seeds-and-noise.md#liveseed-calibrate-sampler). |
| vae, clip_vision, reference_image | optional inputs | Used by the decoded scorers. | — |
| cache_threshold | 0–1 (0) | CachedSearch draft cache (see [below](search-seeds-and-noise.md#seed-pruning-draft-cache-and-commit-cachedsearch)). | 0 is off. Paper: 0.02 on LTX-2. Higher skips more calls. |
| commit | on/off (on) | With the cache on, re-run the winner at full compute. | Off returns the cached draft (faster, slightly different). |
| recycler | optional ZLD_RECYCLER | GEARS recycling of pruned candidates (see [Search Recycler](search-seeds-and-noise.md#search-recycler-gears)). | — |
| liveseed_profile, query_rows | optional (default, 256) | LiveSeed scorer only: the calibrated profile name and the query rows per attention call. | Use the same query_rows as the calibration. |
| motion_gate | optional ZLD_MOTION_GATE | A [Motion Floor](search-seeds-and-noise.md#motion-floor): near-static candidates rank below every moving one. | — |
| custom_scorer | optional ZLD_SCORER | A scorer from another node (for example [Event Order Verifier](search-seeds-and-noise.md#event-order-verifier)). Replaces `scorer`. | — |

The scorers here are simple local stand-ins for the reward models used in the papers (ImageReward, HPS, PickScore), which are not part of ComfyUI. The sampler restarts at each prune point, so samplers that carry history between steps (ab2, DPM++ 2M) lose it there. The paper's TTSnap "Repel" component is not included.

---------------------

### Sampler Look-Ahead / Look-Back

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/solvers`. An Euler flow sampler that smooths the latent path at no extra cost, after [Look-Ahead and Look-Back Flows](https://arxiv.org/abs/2602.09449). **Look-back** evaluates the velocity at a point pulled slightly toward an exponential moving average of earlier latents and applies it to the current latent. **Look-ahead** shortens a step to γ times its length where the path bends. The paper measures the bend with a second-order term that is always zero for plain Euler steps, so here the bend is the change of velocity between steps divided by the change of latent. <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

<img src="../diagrams/lookahead-lookback.svg" alt="Sampler Look-Ahead / Look-Back wiring diagram" width="100%">

**Example workflow:** [lookahead-lookback.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/lookahead-lookback.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| look_ahead | on/off (on) | Shorten steps on bends. | — |
| gamma | 0.1–1 (0.9) | Fraction of a step taken on a bend. | Paper: 0.9–0.95. 1.0 does nothing. |
| curvature_threshold | 0–1000 (10.0) | A step counts as a bend above this. | Lower shortens more steps. The console reports how many. |
| look_back | on/off (on) | Pull the evaluation point toward the EMA. | — |
| lam | 0–1 (0.1) | How far toward the EMA. | Paper: 0.1. |
| ema_max, ema_beta, xi_star | (0.9, 1.0, 0.0) | The EMA's decay, as a function of log-SNR. | The paper does not give ema_max and ema_beta; these are guesses. |

With both switches off it is plain Euler.

---------------------

### Sampler Secant Teleport

<!--zld-tags--><img alt="ZLD original" src="https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/solvers`. A ZLD method that works with any model. The probability-flow ODE in ComfyUI's convention is dx/dσ = (x − D(x))/σ, where D is the denoiser. If D were affine in x, as it is exactly for Gaussian data ([Wang & Vastola](https://arxiv.org/abs/2311.10892), [extended](https://arxiv.org/abs/2412.09726)), the ODE could be solved in closed form and jumped over in one go. This sampler fits a low-rank affine model of D from the last few real model calls: D(x) ≈ D_k + G Uᵀ(x − x_k), where U spans the recent changes in x. It is a multi-secant, Broyden-style fit, like [Free Hunch](https://arxiv.org/abs/2410.11149)'s secant covariance updates. In log-σ the model gives a linear ODE with constant coefficients, which is integrated exactly with one small matrix exponential. That gives a jump over several schedule steps. Off the fitted directions the jump is the exact DDIM move for a fixed x0. The landing point is then evaluated for real, a call the next step needs anyway. If the real output differs from the fitted model by more than `tolerance`, the jump is rolled back, a plain Euler step is taken instead and the span is halved. Otherwise the span grows. A rejected landing still goes into the fit. <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

<img src="../diagrams/secant-teleport.svg" alt="Sampler Secant Teleport wiring diagram" width="100%">

**Example workflow:** [secant-teleport.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/secant-teleport.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| max_span | 1–16 (4) | Most schedule steps one jump may cover. | Higher saves more calls when the path is smooth. 1 = plain Euler. |
| tolerance | 0–1 (0.05) | Accept threshold: ‖D_real − D_model‖ / ‖x − D_real‖ at the landing point. | Lower is safer, with fewer jumps. Each rejected jump costs one wasted call. |
| warmup_steps | 1–50 (3) | Plain steps before the first jump. | The fit needs at least two earlier calls. |
| final_real_steps | 1–50 (2) | Last steps that are always taken normally. | — |
| end_percent | 0–1 (0.85) | No jump lands later than this fraction of the schedule. | The affine picture holds best at high noise. |
| history | 2–16 (5) | Past calls used in the fit. | Each keeps a latent-sized copy in memory. |
| rank | 1–15 (4) | Directions the jump treats exactly. | — |
| ridge | 0–1 (0.001) | Regularisation of the fit. | Higher is more conservative (closer to a plain DDIM jump). |
| time_term | on / off (off, optional) | Also fit how the denoiser drifts with the noise level itself: D(x, σ) ≈ D_k + G Uᵀ(x − x_k) + c·(ln σ − ln σ_k). | Off is the original fit, which credits all change in D to the state. On separates the two (rows are scaled so the ridge treats the time column like the state columns); the jump stays exact with one more state in the matrix exponential. |
| fit_mode | auto / state / state_time / time_only (auto, optional) | Which model of D the jump uses. | auto follows time_term. time_only (D drifts with σ only) is an ablation: on a denoiser that depends on σ only it took 12 calls vs 15 for the state fit. |
| precision | fp64_svd / fp32_gram (fp64_svd, optional) | Numerics of the fit. | fp64_svd is the original (float64 SVD of the latent-sized history). fp32_gram does every latent-sized product in float32 and only the small p×p and r×r matrices in float64. On the test it matched fp64_svd to 1.5e-9 relative, with much less memory on big latents. |
| rejected_in_fit | on / off (on, optional) | Use the model call at a rolled-back landing as an extra fit sample. | On is the original behaviour. Off ignores off-trajectory points. |

**Time term.** D depends on σ as well as x: for Gaussian data it is μ + Σ(Σ + σ²I)⁻¹(x − μ). Along one trajectory, the change in x and the change in σ move together, so a state-only fit mixes the two. With `time_term` the fit adds a ln σ column, and the exact solution gains a term (e^Δτ − 1 − Δτ)·c off the fitted directions. On a synthetic denoiser that depends on σ only, a 30-step schedule at tolerance 0.001 took 12 calls with the time term and 15 without (the state-only fit had a jump rejected and took shorter jumps). The jump itself matches a 20,000-step Euler integration of the same affine model to 1.6e-5.

With max_span 1 it is exactly Euler. Previews and callbacks fire only for real model calls. Steps covered by a jump get none, and the progress bar still advances. The console reports model calls, accepted and rejected jumps, and observations by kind: exact calls, rejected landings and skipped steps. It also prints the largest regression condition number and how far the jumps extrapolated beyond the fitted σ range. On a synthetic test with an exactly known near-Gaussian denoiser, a 30-step schedule took 19 calls and landed closer to the reference than 30 Euler steps. Real models are less linear. Expect fewer accepted jumps, mostly at high noise. The console now also prints accepted / attempted jumps per noise band (σ > 0.6, 0.3–0.6, < 0.3), which shows where the affine picture holds for a given model.

---------------------

### Sampler CAT-Flow

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/solvers`. [CAT-Flow](https://arxiv.org/abs/2609.01746) (curvature-adaptive steps for flow matching) is a training-free way to pick step sizes on the fly with no extra model calls. It is here as the fair baseline for Secant Teleport: both cut model calls, so compare them at an equal call count. In flow time t = 1 − σ with velocity u = −(x − D)/σ, it takes plain Euler steps of size: <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

- **CAT-OT** (Alg. 1): dt = λ / ‖(u_k − u_{k−1}) / dt_{k−1}‖
- **CAT-OV** (Alg. 2): dt = λ / √‖m₂ − m₁²‖, with running moments m₁ ← βm₁ + (1−β)(1−t)u and m₂ ← βm₂ + (1−β)((1−t)u)²

clipped to the remaining interval, so the last step lands exactly on the schedule's last σ. The paper reports up to 40% fewer steps at comparable quality on FLUX-dev, FLUX-Krea, FLUX-Schnell and SD3.5-Large. It runs from the first to the last sigma of the SIGMAS input and picks its own steps in between, so a split schedule (SplitSigmas) chains with the next sampler. Only a schedule ending at 0 takes the final x = x0 step (check: D = 0, x = 1, σ 0.8 → 0.4 gives exactly 0.5). Flow models only: it checks the model's sampling type and falls back to Euler on the given schedule for EPS / V models, σ_max above 1 or a non-decreasing schedule. If `max_steps` runs out, the last step is forced to the end and the log says `budget_exhausted`. There is no official code; this follows the paper's Algorithms 1 and 2, using its warm-up steps instead of Alg. 2's t = 0 rescaling.

<img src="../diagrams/cat-flow.svg" alt="Sampler CAT-Flow wiring diagram" width="100%">

**Example workflow:** [cat-flow.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/cat-flow.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| variant | OV / OT (OV) | Step rule. | OV is the paper's recommended variant. OT reacts to the change of velocity directly and needs its own λ. |
| lam | 0.001–100 (1.75) | Step-size scale λ. | Higher = bigger steps, fewer calls. The paper's OV range 1.5–2 gave about 15 steps on FLUX. The log prints the call count; tune λ to a call budget. |
| beta | 0–0.99 (0.3) | OV: EMA factor of the moments. | The paper found 0.1–0.5 similar. |
| min_step | 0.001–0.5 (0.01) | Smallest step, in σ. | — |
| warmup_steps | 0–20 (2) | First steps at min_step before the adaptive rule. | Paper: 2 on FLUX-dev, 3 on SD3.5 and Krea, 0 on Schnell. |
| max_steps | 2–500 (60) | Cap on model calls; the last allowed step jumps to σ 0. | — |
| norm | paper / rms (paper) | Norm in the step rule. | paper: full-latent L2, as published, so λ depends on resolution. rms: divided by √(latent size), so one λ carries across resolutions (λ must be re-tuned). |
| mode | zld / paper_reference (zld, optional) | paper_reference runs the paper's algorithm only (full L2 norm; `norm` is ignored). | zld honours `norm`. Both respect the schedule's endpoints. |

On a perfectly straight flow it lands on the clean target exactly in 3–4 calls (warm-up plus one jump).

---------------------

### X0 Lift Sampler

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/samplers`. Two-stage high resolution, after [H3 SelfLift](https://github.com/Rinclewoo/ComfyUI-H3-SelfLift-DualStage). The run starts on the low-resolution latent. At `split_step`, the predicted x0 is enlarged and re-noised to the split sigma, and the run finishes at full resolution. SelfLift re-noises with fresh noise. Here the default `splat` mode enlarges the run's **own** noise with [Splat Resample](model-patches-and-diagnostics.md#splat-resample-latent)'s integral noise, so it stays white and the trajectory continues instead of restarting. x0 is enlarged with the EWA filter, a latent upscale model (H3, LTX-2) or an image upscale model through the VAE. Replaces SamplerCustomAdvanced; outputs the final and the low-resolution latent. Check: at scale 1 the lift reproduces the state exactly. <!--zld-tags-->Added in pack 1.0.0.<!--/zld-tags-->

<img src="../diagrams/x0-lift-sampler.svg" alt="X0 Lift Sampler wiring diagram" width="100%">

**Example workflow:** [x0-lift-sampler.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/x0-lift-sampler.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| noise | NOISE | The run's noise. | — |
| guider | GUIDER | Any guider (CFGGuider, EMAG, Ordered Events, ...). | — |
| sampler | SAMPLER | The sampler for the steps (euler, SA-RF-Solver, ...). | — |
| sigmas | SIGMAS | The full schedule. | — |
| latent_image | LATENT | The LOW-resolution latent (image, video, or H3 / LTX-2 audio-video). | — |
| split_step | 1–1000 (8) | Steps run at low resolution; the rest run at full resolution from the lifted state. | — |
| scale | 1.0–8.0 (2.0) | Size of the full-resolution latent relative to the input (rounded to even latent cells). Ignored when an upscale model sets the size. | — |
| x0_filter | ewa / bicubic / bilinear / aniso (ewa) | How the clean estimate is enlarged when no upscale model is given. | aniso: edge-aligned splats ([latent splatting](editing-composition-and-conditioning.md#latent-splatting)). |
| noise_mode | splat / fresh / splat + fresh (splat) | splat: the run's own noise, enlarged with integral noise (stays white, keeps the trajectory). fresh: new noise at full size (SelfLift's behaviour). splat + fresh: a mix (fresh_share). | — |
| fresh_share | 0.0–1.0 (0.3, optional) | splat + fresh: share of the noise variance that is fresh. | — |
| high_sampler | optional SAMPLER | Sampler for the full-resolution steps (default: the same sampler). | — |
| latent_upscale_model | optional LATENT_UPSCALE_MODEL | Lift x0 with a latent upscale model (MiniMax H3's takes any size; LTX-2's is a fixed 2x and needs the vae). | — |
| upscale_model | optional UPSCALE_MODEL | Lift x0 in pixel space with an image upscale model (image latents; needs the vae). | — |
| vae | optional VAE | VAE (needed by the upscale-model paths). | — |

---------------------

### Progressive Canvas Sampler

<!--zld-tags--><img alt="ZLD original" src="https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/samplers`. Grows the canvas during one run (1× → 2× → 4×) at the steps given by `plan`. Each lift is an x0 lift as above. Each larger stage is **anchored** to its parent: where its low band drifts from the parent's enlarged x0 by more than `anchor_tolerance` (in channel spread), the excess is pulled back. That is CanvasDrift's parent check done in latent space, so composition set at low resolution survives the high-resolution steps. An optional `top_guider` runs the largest stage, for example with lower cfg. Image and video latents. <!--zld-tags-->Added in pack 1.0.0.<!--/zld-tags-->

<img src="../diagrams/progressive-canvas-sampler.svg" alt="Progressive Canvas Sampler wiring diagram" width="100%">

**Example workflow:** [progressive-canvas-sampler.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/progressive-canvas-sampler.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| noise | NOISE | The run's noise. | — |
| guider | GUIDER | Any guider (CFGGuider, EMAG, Ordered Events, ...). | — |
| sampler | SAMPLER | The sampler for the steps (euler, SA-RF-Solver, ...). | — |
| sigmas | SIGMAS | The full schedule. | — |
| latent_image | LATENT | The BASE-resolution latent (the size the model is happiest at). | — |
| plan | text | scale@where: the canvas becomes `scale` x the base size at that point of the run (a fraction of the steps, or a step number). '2@0.35, 4@0.6' = 1x, then 2x from 35%, then 4x from 60%. | — |
| x0_filter | ewa / bicubic / bilinear / aniso (ewa) | How the clean estimate is enlarged at each lift. | ewa is the anti-aliased splat filter of Splat Resample. aniso splats edge-aligned ellipses. |
| noise_mode | splat / fresh (splat) | splat: keep the run's own noise through each lift (integral noise). fresh: new noise at each size. | — |
| anchor | on / off (on) | Parent anchor: in each lifted stage, where the low frequencies of x0 drift from the parent stage's x0, pull them back to the parent's. | — |
| anchor_tolerance | 0.0–5.0 (0.35) | Low-band drift (in channel std units) that is allowed before the anchor starts pulling; full pull at twice this. | — |
| anchor_strength | 0.0–1.0 (1.0) | How much of the drift beyond the tolerance is pulled back to the parent stage. | 1 = fully back to the tolerance band; lower lets the larger stage re-compose more. |
| anchor_until_sigma | 0.0–1.0 (0.0) | Stop anchoring below this sigma (0 = anchor to the end of each stage). | — |
| top_guider | optional GUIDER | Guider for the last (largest) stage, for example one built on a Checkerboard-patched model or with a different cfg. | — |

---------------------

### CanvasDrift Sampler

<!--zld-tags--><img alt="node v1.2.0" src="https://img.shields.io/badge/node%20version-1.2.0-57606a?style=flat-square"><details><summary>Update history</summary><ul><li><b>1.2.0</b> (2026-12-24): Optional <code>overlap_renoise</code> (MaxCD): fresh coarse noise where tiles overlap. Default off.</li><li><b>1.1.0</b> (2026-12-15): Krea 2 support (one-frame video latents are handled).</li></ul></details><!--/zld-tags-->

`ZLD/sampling/samplers`. High resolution for image models, after [CanvasDrift](https://arxiv.org/abs/2612.06508): meant for Qwen-Image 2.1, MOSS and FIBO 2 (also FLUX.2 Klein, Z-Image and Krea 2, whose one-frame video-style latents are handled). Each step makes: <!--zld-tags-->Added in pack 1.0.0.<!--/zld-tags-->

1. a **coarse proposal**: the whole canvas, down-sampled to the base size, in one guided call;
2. **fine proposals**: base-size tiles over the canvas, sine-window blended;
3. a **coarse check** per tile: the cosine between the tile's low band and the coarse proposal's. A tile below `accept` keeps only its detail, laid on the coarse structure;
4. a **drift merge**: part of the remaining low-band disagreement with the coarse proposal is corrected each step.

The canvas grows by the plan. The paper checks with early-block features; this version checks the latent's low band, so it needs no model hooks. Euler steps; cost per step is 1 + tiles guided calls.

<img src="../diagrams/canvas-drift-sampler.svg" alt="CanvasDrift Sampler wiring diagram" width="100%">

**Example workflow:** [canvas-drift-sampler.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/canvas-drift-sampler.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| noise | NOISE | The run's noise. | — |
| guider | GUIDER | Any guider (CFGGuider, EMAG, Ordered Events, ...). | — |
| sigmas | SIGMAS | The full schedule. | — |
| latent_image | LATENT | The BASE-resolution image latent; tiles are this size. | — |
| plan | text | Canvas scale per step ('1, 2, 4, 4' = the paper's 1K -> 2K -> 4K -> 4K over 4 steps; the last value repeats), or scale@where change points like Progressive Canvas ('2@0.3, 4@0.6'). | — |
| tile_overlap | 0.0–0.75 (0.25) | Overlap between neighbouring fine tiles (fraction of a tile), blended with a sine window. | More overlap hides seams better and costs more tiles. |
| accept | -1.0–1.0 (0.6) | A fine tile is kept when the cosine between its low band and the coarse proposal's is at least this; below it the tile keeps only its detail on the coarse structure. | — |
| detail_keep | 0.0–1.0 (1.0) | Rejected tiles: how much of the fine tile's detail stays on the coarse structure. | — |
| drift | 0.0–1.0 (0.5) | Consistency drift: how much of the low-band disagreement left between the merged canvas and the coarse proposal is corrected each step. | — |
| noise_mode | splat / fresh (splat) | Noise when the canvas grows: the run's own (integral noise) or fresh. | — |
| overlap_renoise | 0–1 (0) | Fresh noise for the coarse structure where tiles overlap ([MaxCD](#overlap-max-renoise-maxcd)), against flat or doubled structure at the seams. No extra model calls. | 0 = off. 0.25 = the paper's setting. Higher also renews finer detail and looks softer. |

---------------------

### SliderField Sweep Sampler

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/samplers`. Renders a whole slider in one run, after [SliderField](https://arxiv.org/abs/2612.22682). A slider is N frames from one seed at evenly spaced strengths: a blend from one prompt to another, or a CFG ramp. Sampling every frame separately costs N runs. Here all frames are sampled together, step by step. At each step the model runs only on the frames a Gaussian random field over (strength, step) says will reduce the uncertainty most; the two end frames always run. The field is refitted online by restricted maximum likelihood, and the frames that were skipped get their model output by kriging from the ones that ran. Strength is warped by arc length, so frames bunch where the output changes fastest. <!--zld-tags-->Added in pack 1.1.0.<!--/zld-tags-->

There is no official code; this follows the paper. Its exact grids for the kernel search are not all given, so the lengthscale, smoothness and family grids are our choices and are listed at the top of `sliderfield.py`. Every frame starts from the same noise. Qwen-Image 2.1 runs with its prefix cache off (each frame has its own prompt). MiniMax H3 and other AV latents work. Checks, tiny random models only: at budget 1.0 the output equals separate runs exactly; kriging reproduces an affine field to 1e-15; at a 40% budget the frames are closer to separate runs than a straight blend of the two end frames on Krea 2, FIBO 2, Qwen-Image 2.1 and H3, with 22 of 56 frame evaluations.

<img src="../diagrams/sliderfield-sweep-sampler.svg" alt="SliderField Sweep Sampler wiring diagram" width="100%">

**Example workflow:** [sliderfield-sweep-sampler.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/sliderfield-sweep-sampler.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| model | MODEL | Any model ComfyUI's CFGGuider can run. | — |
| positive_from / positive_to | CONDITIONING | The prompts at the two ends of the slider (prompt blend axis); in between, frame j uses (1 - s) · from + s · to, as in Conditioning Average. positive_to is optional for the cfg axis. | — |
| negative | CONDITIONING | Negative prompt for every frame. | — |
| latent_image / noise | LATENT / NOISE | One latent and one noise; every frame starts from the same noise. | — |
| sampler / sigmas | SAMPLER / SIGMAS | Any sampler (the paper uses Euler). Extra sub-step calls of multi-call samplers reuse the step's frame choice. | — |
| axis | prompt blend / cfg (prompt blend) | prompt blend: the strength moves between the two prompts. cfg: every frame uses positive_from and the CFG scale goes from cfg to cfg_to. | — |
| frames | 2–64 (9) | Number of slider frames (the output batch). | More frames = finer slider; the cost grows with the budget, not with frames. |
| budget | 0.0–1.0 (0.3) | Share of frame evaluations run per step. The two ends always run, so the floor is 2 per step. | 1.0 = identical to separate runs. Lower = faster; below about 0.2 the middle frames get softer. |
| strength_from / strength_to | -2.0–3.0 (0.0 / 1.0) | Blend amount of the first and last frame (prompt blend axis). | Past 0–1 extrapolates the blend. |
| cfg / cfg_to | 0–100 (4.0 / 8.0) | CFG of every frame (prompt blend), or of the first and last frame (cfg axis). | — |

Outputs: `frames` (all N frames as one latent batch) and `report` (evaluations run against the full cost).

---------------------

### Velocity Profile Scheduler

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling`. A step schedule shaped like a camera move, after [velocity-profile rescheduling of flow-matching generators](https://arxiv.org/abs/2612.24199). The steps are spaced by an easing curve, then mapped through the model's own time shift, so the model keeps its tuned shift. At few steps the shape matters: in the paper (SD 3.5, 2–24 steps) **ease-in-out** was best at 4–8 steps, minimum jerk second, and the "braking" shapes (uniform deceleration, coasting, smooth landing) worst. Works with any flow model ComfyUI knows (Krea 2, Qwen-Image 2.1, FIBO 2, Klein, MOSS, Z-Image, Wan, LTX-2, H3). Use it in place of BasicScheduler. <!--zld-tags-->Added in pack 1.1.0.<!--/zld-tags-->

<img src="../diagrams/velocity-profile-scheduler.svg" alt="Velocity Profile Scheduler wiring diagram" width="100%">

**Example workflow:** [velocity-profile-scheduler.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/velocity-profile-scheduler.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| model | MODEL | The model whose time shift is used. | — |
| steps | 1–200 (6) | Number of steps. | The profile matters most at 4–8 steps; above about 16 they converge. |
| profile | ease-in-out / minimum jerk / linear / uniform deceleration / coasting / smooth landing (ease-in-out) | The easing curve. | Linear is evenly spaced before the shift (like the simple scheduler). |
| denoise | 0–1 (1.0) | Partial denoise for img2img. | — |
| **outputs** | sigmas | The schedule. | — |

---------------------

### LoopHR Sampler

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.1.0" src="https://img.shields.io/badge/node%20version-1.1.0-57606a?style=flat-square"><details><summary>Update history</summary><ul><li><b>1.1.0</b> (2026-12-24): Optional <code>overlap_renoise</code> (MaxCD): fresh coarse noise where windows overlap. Default off.</li></ul></details><!--/zld-tags-->

`ZLD/sampling`. High resolution from a model that only works well at its native size, after [LoopHR](https://arxiv.org/abs/2612.09152). The model only ever sees its native size. First a normal run at that size gives a reference. Each larger stage (2×, then 4×) starts from the previous stage's result with some noise added back, and at every step predicts the big canvas from overlapping native-size windows. Two guides keep it faithful. The low frequencies of the prediction are pulled toward the reference at the same noise level; the pull fades out over the stage and its cutoff narrows. The change of the velocity is aligned with the reference's. With a VAE connected, flat regions (sky, plain walls) keep the reference in the later stages, so they don't fill with small copies of the subject. With a model patched by **Loop Blocks**, the windows whose prediction is still changing most get more loops, as in the paper's adaptive depth. <!--zld-tags-->Added in pack 1.3.0.<!--/zld-tags-->

The paper works in pixel space; here everything is in the latent, so its cutoffs are given as fractions of the reference's Nyquist frequency (the defaults are the paper's values converted). `whole canvas` mode skips the windows and runs one call on the full canvas per step, for models that handle large sizes; the guides still apply. Image models; AV latents are refused. Checks, tiny random models only: the low band of the result stays nearer the reference with the guidance than without (0.055 against 0.167); Wan video works at 2× with adaptive loop depth.

<img src="../diagrams/loophr-sampler.svg" alt="LoopHR Sampler wiring diagram" width="100%">

**Example workflow:** [loophr-sampler.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/loophr-sampler.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| noise, guider, sampler, sigmas | as SamplerCustomAdvanced | The reference run at the native size (and the guider for the stages). | — |
| latent_image | LATENT | The NATIVE-size latent; the output is larger. | — |
| scales | text (2,4) | Canvas size of each stage relative to the native size. | Paper: `2,4,8` (512 → 4096). |
| mode | native windows (paper) / whole canvas | Windows at the native size, or one call on the whole canvas. | Whole canvas is faster on models that cope with large sizes. |
| vae | VAE (optional) | Used for the flat-region rule. | Without it the rule is off. |
| stage_steps | text (empty = 30, 15, 15) | Steps per stage. | — |
| stage_sigma_start | text (empty = 0.6, 0.3, 0.3) | Noise level each stage starts from. | Higher = more new detail, less faithful. |
| alpha0 | text (empty = 0.8, 0.4, 0.4) | Low-frequency pull at the stage start (fades to 0). | Higher = closer to the reference layout. |
| beta0 | text (empty = 0.2, 0.15, 0.15) | Velocity-change alignment at the stage start (fades to 0). | — |
| cutoff, cutoff_end | text (empty = 0.6/0.4/0.3 and 0.2/0.12/0.08) | Low-pass cutoff at the start and end of each stage, as a fraction of the reference's Nyquist. | Higher = more of the reference kept. |
| window_stride | 0.1–1 (0.5) | Window stride as a fraction of the window. | Paper: 0.5; larger strides can show a grid. |
| flat_threshold | 0–0.2 (0.006) | Windows with a smaller luminance Laplacian count as flat. | 0 = off. |
| min_loops, max_loops | 1–16 (2, 4) | With a Loop Blocks model: depth of every window, and of the windows still changing most. | — |
| q_min, q_max | 0–1 (0.25, 1.0) | Share of windows at max_loops at the stage start and end. | — |
| overlap_renoise | 0–1 (0) | Fresh noise for the coarse structure where tiles overlap ([MaxCD](#overlap-max-renoise-maxcd)), against flat or doubled structure at the seams. No extra model calls. | 0 = off. 0.25 = the paper's setting. Higher also renews finer detail and looks softer. |
| **outputs** | latent, report | The large latent; stages and calls. | — |

---------------------

### Overlap Max-Renoise (MaxCD)

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/solvers`. When a long video or large picture is made from overlapping windows, the predictions are averaged where windows meet, and that average is too smooth. An ordinary sampler carries the mistake on. [MaxCD](https://arxiv.org/abs/2612.34797) ([code](https://github.com/leekwoon/maxcd)) throws the predicted noise away in the overlaps and draws new noise at the same level, but only for the coarse structure, so fine detail keeps its path. It costs no extra model calls. <!--zld-tags-->Added in pack 1.5.0.<!--/zld-tags-->

With ComfyUI's Context Windows the overlapping frames are found by themselves; for anything else, connect `overlap_mask`. The paper covers diffusion (DDIM) models and names flow matching as future work; here the same rule is written for flow models too. [CanvasDrift Sampler](#canvasdrift-sampler), [LoopHR Sampler](#loophr-sampler) and the seam between two clips ([H3 Window Anchor](video-and-audio-video.md#h3-window-anchor)) are related: the first two have the same option as `overlap_renoise`. Tested on tiny random models, not yet on real checkpoints.

<img src="../diagrams/overlap-max-renoise.svg" alt="Overlap Max-Renoise wiring diagram" width="100%">

**Example workflow:** [overlap-max-renoise.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/overlap-max-renoise.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| band | 0–1 (0.25) | How much of the frequency range gets new noise, from the coarsest structure up. | 0 = plain Euler. 0.25 = the paper. 1 = everything, which looks too smooth. |
| until_noise | 0–1 (0.2) | Works while the noise level is above this; the last steps are plain Euler. | Paper: 0.2. |
| seed | 0–2^64 (0) | Seed of the new noise. | — |
| overlap_mask | MASK, optional | Where windows or tiles overlap. Leave empty with ComfyUI's Context Windows: the overlapping frames are found by themselves. | — |
| **outputs** | SAMPLER | A sampler for SamplerCustom / SamplerCustomAdvanced. | — |

---------------------

### Few-step sampling with structured noise

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/solvers`, `ZLD/sampling/samplers`. Short deterministic runs lose fine detail, and plain random noise added late doesn't have time to be cleaned up. [Fast-Driver Sampling](https://arxiv.org/abs/2612.41046) adds small, bounded kicks in the middle of the run, drawn from the Lorenz attractor instead of a random generator. No training and no extra model calls.

<img src="../diagrams/fast-driver-sampler.svg" alt="Fast-Driver Sampler wiring diagram" width="100%">

**Example workflow:** [fast-driver-sampler.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/fast-driver-sampler.json)

---------------------

#### Fast-Driver Sampler

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

A complete sampler for runs of about 4 to 10 steps. The kicks are capped at a few percent of the latent's own size, so they can't blow up. It also has SDE steps with the pair correction from [PAIRADD](https://arxiv.org/abs/2612.40989): distilled flow models are trained on matched noise and data, and ordinary SDE sampling washes them out. The correction costs two extra model calls once per run. <!--zld-tags-->Added in pack 1.7.0.<!--/zld-tags-->

The paper tunes the cap for image models only and doesn't say how the attractor's three coordinates are laid out over a latent. Here, separate states fill the latent in order. For video, start with a low cap. Tested on tiny random models, not yet on real checkpoints.

**Example workflow:** [fast-driver-sampler.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/fast-driver-sampler.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| mode | kick (FDS) / SDE / SDE + pair correction (kick (FDS)) | kick (FDS): a deterministic sampler with small structured kicks in the middle of the run. SDE: noise on every step, for flow models. SDE + pair correction: the same, with one extra model call at the start that fixes the washed-out look of SDE steps on distilled or rectified flow models. | — |
| backbone | dpmpp_2m / euler (dpmpp_2m) | The deterministic step under the kicks. Not used by the SDE modes. | — |
| driver | shuffled Lorenz (paper) / Lorenz in order / tiled Gaussian / Gaussian (shuffled Lorenz (paper)) | Where the kicks come from. | The paper shuffles draws from the Lorenz attractor, which never throws outliers. Gaussian is the usual noise, for comparison. |
| cap | 0–0.5 (0.06) | Largest kick as a share of the latent's own size; falls to half of this over the window. | Paper: 0.02 to 0.09. 0 = plain backbone. |
| window_start | 0–1 (0.3) | Share of the steps after which kicks begin. | Paper: 0.3. |
| window_end | 0–1 (0.7) | Share of the steps after which kicks stop. | Paper: 0.7. |
| strength | 0–5 (0.3) | Size of the kick before the cap (tau in the paper, 0.3). It also shrinks with the noise level. | — |
| eta | 0–2 (1) | SDE modes: how much noise is put back per step. | 0 = deterministic. |
| driver_seed | 0–2^64 (0) | 0 = follow the seed of the run. | — |
| log_tag | text (empty), optional | If set, each sampling run appends a JSON summary of this node's own numbers to `output/zld_runs/<tag>.jsonl` for the comfy-compare runner ([run-log interface](../../RUNLOG.md)). | Empty = console only. |
| **outputs** | SAMPLER | For SamplerCustomAdvanced. | — |

---------------------

#### Structured Noise Driver

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

Puts the same bounded noise into a sampler you already use. It wraps any ancestral or SDE sampler and swaps the random draw on each step. Deterministic samplers add no noise, so nothing changes for them. <!--zld-tags-->Added in pack 1.7.0.<!--/zld-tags-->

<img src="../diagrams/structured-noise-driver.svg" alt="Structured Noise Driver wiring diagram" width="100%">

**Example workflow:** [structured-noise-driver.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/structured-noise-driver.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| sampler | SAMPLER | A sampler that adds noise while it runs: euler_ancestral, dpmpp_2s_ancestral, dpmpp_sde, dpmpp_2m_sde, dpmpp_3m_sde, lcm, ... | — |
| driver | shuffled Lorenz (paper) / Lorenz in order / tiled Gaussian / Gaussian (shuffled Lorenz (paper)) | What the sampler draws its noise from. Lorenz draws are bounded: no outliers. Gaussian leaves the statistics as they were. | — |
| driver_seed | 0–2^64 (0) | 0 = follow the seed of the run. | — |
| **outputs** | SAMPLER | The wrapped sampler. | — |

---------------------

### Velocity variation: probe and scheduler

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/solvers`, `ZLD/sampling`. Places the steps of a short run where the model's velocity changes fastest. One slow run measures it, and every short run after that uses the saved profile. After [Velocity-Variation-Guided Non-Uniform Sampling](https://github.com/cangyingpa/Flow-Matching-Sampling); written from its description.

The study behind it used very small models and found gains of a few percent at 8 steps, sometimes none at 4. It fits first-order samplers such as Euler; a second-order solver may gain more. Compare on your own model.

<img src="../diagrams/velocity-variation.svg" alt="Velocity variation wiring diagram" width="100%">

**Example workflow:** [velocity-variation.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/velocity-variation.json)

---------------------

#### Velocity Variation Probe

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

An Euler sampler that also records the profile, in `output/zld_velocity`. Several runs under one name are averaged. Picture and sound are measured separately. <!--zld-tags-->Added in pack 1.7.0.<!--/zld-tags-->

**Example workflow:** [velocity-variation.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/velocity-variation.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| profile | text (my_model) | Name to save under (output/zld_velocity). Use one name per model and resolution. | — |
| start_over | on / off (off) | Off: this run is averaged with the ones already saved. | On: earlier runs are dropped. |
| **outputs** | SAMPLER | For the measuring run. | — |

---------------------

#### Velocity Variation Scheduler

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

Turns a profile into SIGMAS. Connect the measuring run to `after` so that both can sit in one workflow. <!--zld-tags-->Added in pack 1.7.0.<!--/zld-tags-->

**Example workflow:** [velocity-variation.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/velocity-variation.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| profile | text (my_model) | The name given to Velocity Variation Probe. | — |
| steps | 1–1000 (8) | Number of steps in the short run. | — |
| alpha | 0–2 (0.5) | How strongly steps gather where the velocity changes fast. | 0.5 = the value that balances Euler's error. 0 = evenly spaced sigmas. |
| start_sigma | 0–1000 (0) | 0 = where the recorded run started. | Lower it for image to image. |
| end_sigma | 0–1000 (0) | 0 = finish the picture. | — |
| after | any, optional | Optional: connect anything from the probe's run (its latent, say) so that it runs first. | — |
| **outputs** | sigmas, plot | The schedule, and a plot of the measured curve with the chosen steps. | — |

---------------------

### ENCORE: end-of-run correction

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"><!--/zld-tags-->

`ZLD/sampling`, `ZLD/sampling/samplers`. Compares a short run with a long one from the same noise, a few times, and learns the simple correction that closes most of the gap: how strong each frequency band should be, and which mix of the last clean estimates to add. Every later short run gets that correction on its last latent, without extra model calls. After [ENCORE](https://github.com/jinwoo0302/ENCORE) (ICLR 2027).

The paper measures image features over thousands of samples; here a handful of pairs is enough to run, using latent statistics, or CLIP vision features if you connect a VAE and a CLIP vision model. Sound is left alone. Tested on tiny random models, not yet on real checkpoints.

<img src="../diagrams/encore.svg" alt="ENCORE wiring diagram" width="100%">

**Example workflow:** [encore.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/encore.json)

---------------------

#### ENCORE Calibrate

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

Run it once per model, sampler and step count. It makes each pair itself, so it costs `pairs` long runs and `pairs` short ones. <!--zld-tags-->Added in pack 1.7.0.<!--/zld-tags-->

**Example workflow:** [encore.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/encore.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| guider | GUIDER | The guider of your normal run. | — |
| sampler | SAMPLER | The sampler of your normal run. The correction only fits the sampler and step count it was measured with. | — |
| sigmas | SIGMAS | The short schedule you want to improve. | — |
| target_sigmas | SIGMAS | The same schedule type with many steps. | The paper uses 64. |
| latent | LATENT | Empty latent of the size you use. | — |
| name | text (my_model_8_steps) | Name to save under (output/zld_encore). | — |
| pairs | 1–256 (2) | How many seeds to run, each once short and once long. | More is steadier. Run it with several prompts and start_over off to cover more ground. |
| seed | 0–2^64 (0) | Random seed. | — |
| start_over | on / off (on) | On: forget earlier pairs with this name. | Off: add to them. |
| vae | VAE, optional | With clip_vision: compare decoded pictures instead of latent statistics, closer to the paper. | — |
| clip_vision | CLIP_VISION, optional | With a VAE: compare the runs by CLIP vision features of the decoded frames, closer to the paper, instead of latent statistics. | — |
| **outputs** | name, report | The calibration's name for ENCORE Sampler, and what was measured. | — |

---------------------

#### ENCORE Sampler

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

Wraps the sampler you calibrated with. Use the same step count. <!--zld-tags-->Added in pack 1.7.0.<!--/zld-tags-->

**Example workflow:** [encore.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/encore.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| sampler | SAMPLER | The same sampler that was calibrated. | — |
| name | text (my_model_8_steps) | The calibration to use. Connect ENCORE Calibrate's name output, or type a saved name. | — |
| strength | 0–2 (1) | 1 = the full correction, 0 = off. | — |
| **outputs** | SAMPLER | The wrapped sampler. | — |
