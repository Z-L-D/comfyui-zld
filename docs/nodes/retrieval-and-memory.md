# Retrieval and memory

[All nodes](../../README.md#contents)

Retrieval-augmented generation and memories that carry over between runs.

---------------------

### ImageRAG Retrieve

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/retrieval`. Retrieval-augmented generation for images, after [ImageRAG](https://arxiv.org/abs/2502.09411). The model's own vision-language text encoder looks at a first generation, says whether it matches the prompt, lists what is missing, writes a caption for each missing concept, and the best-matching images are taken from a folder (BM25 text match against the images' captions; the paper found text retrieval works as well as CLIP retrieval). The output is the reference images and a rewritten prompt ("According to these images of …, generate …") to use with a model that takes reference images: FLUX Kontext, Qwen-Image Edit, MOSS references, or Retrieval Guidance below. <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

<img src="../diagrams/imagerag-retrieve.svg" alt="ImageRAG Retrieve wiring diagram" width="100%">

**Example workflow:** [imagerag-retrieve.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/imagerag-retrieve.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| clip | input | A text encoder that can see images and generate: Qwen3.5 (MOSS), Gemma 3 (LTX-2), Qwen3-VL (Qwen-Image 2.1, H3). | — |
| prompt | text | The prompt. | — |
| database_folder | text | Folder of reference images. A `.txt` file with the same name gives an image's caption. | — |
| max_concepts | 1–3 (2) | Missing concepts retrieved, one image each. | Paper: up to 3 for multi-image models, 1 for single-reference models. |
| judge_first | on/off (on) | Ask first whether the image already matches. | If it does, nothing is retrieved and the prompt is unchanged. |
| caption_database | on/off (on) | Let the VLM caption images that have no `.txt`. | Captions are cached in `_zld_index.json` in the folder. Slow the first time. |
| reference_size | 256–4096 (1024) | Longest side of the returned references. | — |
| image | optional IMAGE | The first generation. | Without it, the concepts come from the prompt alone (the paper's weaker mode). |

Outputs: `references`, `rag_prompt`, `concepts` and `log`.

---------------------

### Experience Memory Plan / Record (MemoGen)

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/retrieval`. A memory of what worked, after [MemoGen](https://arxiv.org/abs/2606.03243). **Record** judges a finished image against its prompt (with the text encoder, or your own good/bad verdict), writes a short reusable lesson, and appends it to a memory file. **Plan** finds the lessons of the most similar earlier prompts and has the text encoder rewrite the new prompt with them ("do" lessons from successes, "avoid" lessons from failures). Over many generations the prompts improve for your model and your kind of subjects. <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

<img src="../diagrams/experience-memory.svg" alt="Experience Memory wiring diagram" width="100%">

**Example workflow:** [experience-memory.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/experience-memory.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| clip | input | A text encoder that can generate (the model's own LLM encoder). | Record's VLM judge needs one that can also see images. |
| memory | text (default) | Memory name (a JSONL file in `output/zld_memory`) or a full path. | Use one memory per model. |
| Plan: top_k | 0–32 (4) | Lessons used. | — |
| Plan: rewrite | on/off (on) | Rewrite the prompt with the lessons. | Off returns the prompt unchanged and the lessons as text. |
| Record: verdict | VLM judge / good / bad (VLM judge) | Who decides whether the result succeeded. | — |
| Record: note | text | Your own diagnosis, used with good/bad. | — |

The paper's version has no public code; this follows the paper's description.

---------------------

### Trajectory Cache Sampler

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/retrieval`. Latent trajectory retrieval, after [NIRVANA](https://arxiv.org/abs/2312.04429), here for flow models. Every run stores its latents at a few points (keyed by prompt embedding, latent size and sigma schedule). When a new prompt is similar enough to a stored one, the run starts from the stored point and skips the first steps. With `renoise` on, the stored x0 is re-noised with this run's own noise, so different seeds still give different results. <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

<img src="../diagrams/trajectory-cache-sampler.svg" alt="Trajectory Cache Sampler wiring diagram" width="100%">

**Example workflow:** [trajectory-cache-sampler.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/trajectory-cache-sampler.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| cache_name | text (default) | Folder under `output/zld_trajectory_cache`. | Use one per model. |
| save_at | text ("0.1, …, 0.5") | Fractions of the steps whose latents are stored. | Paper: steps 5 to 25 of 50. |
| similarity_map | text | `similarity:fraction` pairs: at least this similar lets the run skip this fraction of the steps. | The paper calibrated these for its model; calibrate them for yours. |
| renoise | on/off (on) | Re-noise the stored x0 with this run's noise. | Off reuses the stored latent as is, so seeds stop mattering for the skipped part. |
| max_entries | 1–100000 (200) | Cache size. Least-used, shallowest entries are evicted first (NIRVANA's LCBFU). | — |
| lookup | on/off (on) | Off: only store. | — |

---------------------

### Retrieval Guidance

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/retrieval`. A kNN / retrieval guidance term, after [Reference-Mean Guidance](https://arxiv.org/abs/2605.10302). On the noisy steps the prediction is pulled toward a softmax-weighted mean of reference latents: x0' = x0 + γ0 σ² (μ − x0), where each reference's weight depends on how close it is to the current latent at this noise level. No extra model calls. <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

<img src="../diagrams/retrieval-guidance.svg" alt="Retrieval Guidance wiring diagram" width="100%">

**Example workflow:** [retrieval-guidance.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/retrieval-guidance.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| references | LATENT | VAE-encoded reference images (a batch), same VAE and aspect as the output. | For example ImageRAG's references through VAE Encode. |
| strength | 0–2 (0.5) | γ0. | Paper: 1.0 strong, 0.2–0.8 subtle. 0 is off. |
| sigma_min, sigma_max | 0–1 (0.15, 1.0) | Noise levels where it applies. | The paper switches it off below 0.15 so detail stays the model's own. |
| top_k | 0–256 (0) | Only the k nearest references take part (0 = all). | — |
| temperature | 0.01–100 (1.0) | Softmax temperature. | Higher moves toward a plain mean of all references. |
| jitter, jitter_samples | (0.0, 2) | Smooths the weights over small perturbations, so the result snaps less to one reference. | — |

For audio-video latents only the video part is pulled.

---------------------

### Revisit Memory Bank / Revisit Memory Guidance

<!--zld-tags--><img alt="ZLD original" src="https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square"> <img alt="node v1.1.0" src="https://img.shields.io/badge/node%20version-1.1.0-57606a?style=flat-square"><details><summary>Update history</summary><ul><li><b>Revisit Memory Bank 1.1.0</b> (2026-12-24): Selection <code>for the next shot (POT-RAG)</code>, optional <code>keep_first_frame</code>, <code>query_frames</code> and <code>exclude_recent</code>. Defaults unchanged.</li></ul></details><!--/zld-tags-->

`ZLD/retrieval`. For long videos built from extensions, which tend to forget places they have already shown. [MemCWM](https://arxiv.org/abs/2612.06486) fixes this on LTX-2.3 by warping colour from earlier keyframes into the reference input when the camera comes back, which needs a reference input plus depth and pose. This version works on any video model, with no extra model calls (digest synthesis S4): <!--zld-tags-->Added in pack 1.0.0.<!--/zld-tags-->

- **Bank.** Picks the latent frames of earlier clips worth remembering with [CovRAG](https://arxiv.org/abs/2606.02479)'s residual coverage gain: greedily, the frame that covers most of what the chosen frames do not yet cover. A place seen once survives a long history. Banks chain across segments through `previous_memory`. The selection *for the next shot* works the other way round, after [POT-RAG](https://arxiv.org/abs/2612.37429): it matches the patches of the last frames to each other by optimal transport, merges them into one query, and keeps the past frames closest to it. The paper's gain over simple averaging is small (97.61 to 97.70 on its retrieval score); what matters more is choosing by content at all.
- **Match.** Each pooled token of the current x0 finds its best memory token (cosine).
- **Revisit gate.** A token is pulled only when it matches memory well *and* does not already match the clip's own first `context_frames` (the overlap the model already sees). The surface left the context and came back.
- **Pull.** Only the low band (the pooled grid) is pulled: x0 += strength · σ² · gate · up(match − pool(x0)), as in [Retrieval Guidance](#retrieval-guidance). Colour and layout of the remembered surface return; motion and fine detail stay the model's.
- **Motion floor.** If the pull lowers the clip's motion energy below `motion_floor` of what it was, it is halved until it doesn't, so memory can't freeze the scene.

<img src="../diagrams/revisit-memory.svg" alt="Revisit Memory wiring diagram" width="100%">

**Example workflow:** [revisit-memory.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/revisit-memory.json)

**Revisit Memory Bank**

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| latent | LATENT | Earlier clip(s): the latent of the previous segment(s) of a long video (video part is used). | — |
| max_frames | 1–256 (8) | Latent frames kept in the memory. | — |
| selection | coverage gain (CovRAG) / evenly spaced / most recent / for the next shot (POT-RAG) (coverage gain (CovRAG)) | coverage gain: greedily the frame that covers most of what the chosen frames do not yet show (CovRAG's residual coverage gain), so a place seen once is kept even in a long history. | for the next shot: the past frames most like what the last frames show, for a shot that carries on from there. |
| previous_memory | optional ZLD_MEMORY | Chain banks across segments: the new frames are selected together with this memory's. | — |
| keep_first_frame | on / off (off) | Always keep the very first frame, so the opening look is never forgotten. | When you chain banks, turn it on in each of them. |
| query_frames | 1–32 (4) | For the next shot only: how many of the last frames describe where the video is now. | — |
| exclude_recent | 0–64 (5) | For the next shot only: frames just before those that are too recent to be worth remembering. | — |

**Revisit Memory Guidance**

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| model | MODEL | The model to patch. | — |
| memory | ZLD_MEMORY | From Revisit Memory Bank. | — |
| strength | 0.0–3.0 (0.6) | Pull toward the remembered surface, applied as strength x sigma^2 (strong early, fading out). | — |
| match_threshold | 0.0–1.0 (0.6) | Cosine match (pooled latent tokens) above which a token counts as a revisit; the gate ramps from here to 1. | — |
| context_frames | 0–64 (2) | First latent frames of this clip that are the recent context (an extension's overlap or first frame). They are never pulled, and tokens that already match them are not pulled either. | — |
| pool | 1–16 (2) | Matching and pulling happen on a grid pooled by this factor (the pull is low-band only: colour and layout, not fine detail). | — |
| sigma_min | 0.0–1.0 (0.2) | Off below this noise level. | — |
| sigma_max | 0.0–1.0 (1.0) | Off above this noise level. | — |
| motion_floor | 0.0–1.0 (0.8) | If the pull lowers the clip's motion energy below this share, it is scaled down (memory must not freeze the scene). 0 = off. | — |

Checks: coverage selection skips duplicate frames; on a synthetic clip, only the revisited frames are pulled (the context frames and unrelated frames stay unchanged); the motion floor keeps motion at the set share. Tested on tiny models, not on a real long video.

---------------------

### Box World Write-Back Request / Apply

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/retrieval`. A memory for box worlds. A generated clip shows things the plan never had: a kiosk behind the corner, a second car. If they are not written down, they are gone when the camera returns. After [Code as Memory](https://arxiv.org/abs/2612.36366), which keeps the scene as a script that an agent extends after every clip, these two nodes add what the clip revealed to the [Box World Planner](video-and-audio-video.md#box-world-planner) plan. <!--zld-tags-->Added in pack 1.5.0.<!--/zld-tags-->

1. **Request** picks frames, outlines the boxes already known, and writes the question.
2. ComfyUI's own **Generate Text** node answers it, with any vision-language model it supports.
3. **Apply** turns each answer into a 3D box. The model only points at a rectangle in the picture; size and place follow from the plan's camera and from where the object meets the ground. Every box is checked, and boxes you already have are never moved or changed. Connect `next_plan` to carry the remembered boxes into the next clip's camera path.

The paper's scene is a Blender script, which also stores shape and material. Boxes keep only place, size and name. Tested on tiny random models, not yet on real checkpoints.

<img src="../diagrams/box-world-write-back.svg" alt="Box World Write-Back wiring diagram" width="100%">

**Example workflow:** [box-world-write-back.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/box-world-write-back.json)

**Box World Write-Back Request**

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| plan | BOX_PLAN | The box world the clip was made from. | — |
| images | IMAGE | The generated clip, all frames. | — |
| frames_to_show | 1–16 (4) | Frames handed to the vision model, evenly spaced. | 1 = only the last frame. |
| max_new_boxes | 1–32 (6) | Most objects the model may add. | — |
| mark_known | on / off (on) | Outline the boxes that are already in the plan, so the model does not list them again. | — |
| focus | text (empty) | Optional: what to look for, e.g. 'the buildings on the left'. | — |
| **outputs** | prompt, frames | The question and the frames for Generate Text. | — |

**Box World Write-Back Apply**

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| plan | BOX_PLAN | The same plan the request was made from. | — |
| reply | text (empty) | The vision model's answer. Text around the JSON is ignored. | — |
| max_new_boxes | 1–32 (6) | Most boxes added from one reply. | — |
| max_overlap | 0.05–1 (0.5) | A new box that shares more than this with an existing one counts as already known and is skipped. | — |
| next_plan | BOX_PLAN, optional | The plan for the next clip (its camera path). All remembered boxes are put into it; moving boxes carry on from where they stopped. | — |
| **outputs** | plan, report, scene_json | The new plan, what was added or skipped and why, and the plan as JSON. | — |

---------------------

### Memory Anchor Canvas

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/samplers`. Makes a place look the way it did before when the camera returns, after the sampling half of [MemAnchor](https://arxiv.org/abs/2612.40151). In the first, noisiest steps the latent is pulled toward a canvas: earlier pictures of the place, moved into the new view. After about a tenth of the run the model is on its own, so it can fix errors in the canvas. <!--zld-tags-->Added in pack 1.7.0.<!--/zld-tags-->

The canvas can come from [Box World Surface Memory](#box-world-surface-memory), [World Memory View](#world-memory-view), SurfShot Reproject, or any warped video. The paper trains a model with this step; it also reports about +0.9 dB on returning views without that training, and this is what the node does. Tested on tiny random models, not yet on real checkpoints.

<img src="../diagrams/memory-anchor.svg" alt="Memory Anchor Canvas wiring diagram" width="100%">

**Example workflow:** [memory-anchor.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/memory-anchor.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| sampler | SAMPLER | The sampler to wrap. | — |
| canvas | LATENT | Earlier pictures of the place, moved into the new camera view and encoded with this model's VAE. From Box World Surface Memory, SurfShot Reproject or World Memory Panorama. | — |
| strength | 0–1 (1) | How much of the canvas replaces the latent on the first step. | The paper does not state its value. |
| until_sigma | 0–0.999 (0.952) | The canvas fades out down to this noise level and is gone below it. | Paper: 0.952. Few-step schedules may have only one step above it; lower it for a firmer hold, at the risk of copying the canvas's mistakes. |
| coverage | MASK, optional | Which pixels of the canvas are real (white). | Without it the whole canvas is used. |
| min_cover | 0–1 (0.95) | A latent cell takes part when at least this share of its pixels is covered. | — |
| fade | 0.1–8 (1) | Shape of the fade: 1 = straight, higher = drops faster. | — |
| canvas_noise | fresh / same as run (fresh) | Noise put on the canvas at each step. fresh = new noise (the paper). same as run = the run's own starting noise, steadier with deterministic samplers. | — |
| **outputs** | SAMPLER | The wrapped sampler. | — |

---------------------

### Box World Surface Memory

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/retrieval`. Remembers what a generated clip looked like, surface by surface, after [WorldGPT](https://arxiv.org/abs/2612.41293). Give it the finished clip, the box plan it was made from and the plan of the next shot. Each pixel of the new shot looks up the box surface under it and takes the colour from an earlier frame that saw the same point. A box that has moved or turned takes its look along. <!--zld-tags-->Added in pack 1.7.0.<!--/zld-tags-->

Chain it over many shots with `earlier_canvas` and `earlier_coverage`. Things that stick out of their box are not remembered.

**Example workflow:** [memory-anchor.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/memory-anchor.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| images | IMAGE | The clip you already have, all frames. | — |
| history_plan | BOX_PLAN | The box world and camera path that clip was made from. | — |
| next_plan | BOX_PLAN | The same box world with the next camera path. Boxes are matched by their name, so moved boxes keep their look. | — |
| pick | earliest (paper) / best view (earliest (paper)) | earliest = the first frame that showed a surface decides its look for good, so errors don't pile up. best view = the frame that showed it largest and most head-on. | — |
| fill | box render / smooth / grey (box render) | What goes where nothing is remembered. box render = plain white boxes (the paper). smooth = a soft continuation, kinder to the VAE at the edges. grey = flat. | — |
| earlier_canvas | IMAGE, optional | Canvas of another Surface Memory node, made from an even earlier clip for the same next plan. It wins where it covers. | — |
| earlier_coverage | MASK, optional | The coverage that belongs to earlier_canvas. | — |
| depth_tolerance | 0–0.5 (0.02) | How far apart the two views may place a point and still call it the same one, as a share of its distance. | — |
| max_angle | 10–90 (80) | Surfaces seen more sideways than this are not remembered: there is too little picture on them. | — |
| max_views | 1–1000 (24) | Frames of the clip that are searched, evenly spaced. | More is slower and covers more. |
| ground | on / off (on) | Remember the ground too. | — |
| **outputs** | canvas, coverage, report | The remembered picture for every frame of the next shot, which pixels it really knows, and a summary. | — |

---------------------

### World memory editing (WorldShop)

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"><!--/zld-tags-->

`ZLD/retrieval`. Edit a place once and keep the edit from every side, after [WorldShop](https://arxiv.org/abs/2612.41455). The frames of a turning camera are merged into one panorama. You change that picture with any image model, and the change is written back into every frame and into the latent. Whatever continues the clip then remembers the edit, also when the camera turns away and comes back.

The camera may turn but not walk. Connect a planned path, or let the node measure the turn. Tested on tiny random models, not yet on real checkpoints.

<img src="../diagrams/world-memory-panorama.svg" alt="World memory panorama wiring diagram" width="100%">

**Example workflow:** [world-memory-panorama.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/world-memory-panorama.json)

---------------------

#### World Memory Panorama

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

Merges the frames. At every spot the most central view wins, so nothing ghosts. <!--zld-tags-->Added in pack 1.7.0.<!--/zld-tags-->

**Example workflow:** [world-memory-panorama.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/world-memory-panorama.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| images | IMAGE | Frames of a camera that turns without walking far. Things close by smear if it moves. | — |
| fov | 10–150 (60) | Horizontal field of view of the frames in degrees. A connected plan brings its own. | — |
| width | 512–16384 (2880) | Width of the full circle in pixels; only the part that was seen is handed out. | Paper: 2880. |
| plan | BOX_PLAN, optional | Camera turns from the box world the clip was made from. | — |
| path | SURFSHOT_PATH, optional | Or camera turns from SurfShot Camera Path. With neither, the turns are measured in the pictures (left and right only). | — |
| **outputs** | panorama, seen, memory, report | The merged picture, which parts were seen, the memory for the next nodes, and a summary with the measured turn. | — |

---------------------

#### World Memory Write-Back

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

Projects the edited panorama into the frames. Latent frames the edit doesn't touch stay exactly as they were. <!--zld-tags-->Added in pack 1.7.0.<!--/zld-tags-->

**Example workflow:** [world-memory-panorama.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/world-memory-panorama.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| memory | PANO_MEMORY | From World Memory Panorama. | — |
| edited | IMAGE | The panorama after your edit. Another size is fine as long as nothing was cropped. | — |
| area | what changed / everything seen (what changed) | what changed = only pixels the edit really touched are written back. everything seen = for a new style, weather or time of day. | — |
| threshold | 0–1 (0.06) | How different a pixel must be to count as changed. Raise it if the image model shifts the whole picture a little. Not given in the paper. | — |
| grow | 0–256 (12) | Widen the changed area by this many panorama pixels, to forgive small misalignment. | — |
| soften | 0–256 (8) | Soft edge in panorama pixels. | — |
| region | MASK, optional | Your own mask on the panorama, used instead of the measured change. Best for removals: paint over the whole old object and its shadow. | — |
| vae | VAE, optional | With latent: also write the edit into the latent the frames were decoded from. | — |
| latent | LATENT, optional | Only latent frames the edit touches are changed, by the difference between the encodings. The rest stays exactly as it was. | — |
| **outputs** | images, changed, latent, panorama_mask | Every frame with the edit, where it changed, the updated latent, and the edit mask on the panorama. | — |

---------------------

#### World Memory View

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

Shows the (edited) memory along a new camera path, for [Memory Anchor Canvas](#memory-anchor-canvas) or as a guide video. <!--zld-tags-->Added in pack 1.7.0.<!--/zld-tags-->

**Example workflow:** [world-memory-panorama.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/world-memory-panorama.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| memory | PANO_MEMORY | From World Memory Panorama or World Memory Write-Back. | — |
| width | 64–8192 (832) | Width in pixels. | — |
| height | 64–8192 (480) | Height in pixels. | — |
| frames | 1–100000 (81) | Number of frames to make. | — |
| plan | BOX_PLAN, optional | Next camera path. Its first view is taken as the first view of the memory. | — |
| path | SURFSHOT_PATH, optional | Or a camera path. | — |
| start_yaw | -360–360 (0) | Where the new clip starts, in degrees to the right of the memory's first frame. | — |
| edited | IMAGE, optional | Use this edited panorama instead of the remembered one. | — |
| **outputs** | canvas, coverage | The memory along the new path, and which pixels it knows. | — |

---------------------

### World Ledger

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"><!--/zld-tags-->

`ZLD/retrieval`. Keeps track of a story over many clips: where things are, what state they are in, who holds what, and what goes on while nobody looks. After [EverMem](https://arxiv.org/abs/2612.37775). A bath left running is fuller when the story comes back to it.

Every step that needs a language model is a prompt for ComfyUI's own Generate Text node, so you choose the model and can correct an answer by hand. Answers are checked before anything is stored. The ledger is a folder of small JSON versions and pictures in `output/zld_ledger`; to go back, ask for an older version.

1. **Ask** (plan the next clip) and **Plan** give the prompt and the reference pictures for the next clip.
2. Make the clip with any model that takes reference pictures.
3. **Ask** (record a clip) and **Record** store what really happened.

<img src="../diagrams/world-ledger.svg" alt="World Ledger wiring diagram" width="100%">

**Example workflow:** [world-ledger.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/world-ledger.json)

---------------------

#### World Ledger Ask

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

Writes the question for the language model from the current state. For recording, it also picks the frames to show. <!--zld-tags-->Added in pack 1.7.0.<!--/zld-tags-->

**Example workflow:** [world-ledger.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/world-ledger.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| name | text (my_story) | The story's ledger, a folder under output/zld_ledger. A new name starts an empty one. | — |
| task | plan the next clip / record a clip / record a side clip (plan the next clip) | plan the next clip: before generating. record a clip: after generating, with the clip connected. record a side clip: the same for the off-screen clip. | — |
| event | text (empty) | Planning: what happens next. Recording: what the clip was meant to show. | — |
| version | -1–100000 (-1) | -1 = the newest state. Another number goes back to the world after that clip; recording then overwrites what followed. | — |
| clip | IMAGE, optional | The generated clip, for the two record tasks. | — |
| frames_to_show | 1–32 (6) | Frames handed to the vision model, evenly spaced. | — |
| **outputs** | prompt, frames, ledger, contents | The question for Generate Text, the frames that go with it, the ledger for the next node, and its contents in words. | — |

---------------------

#### World Ledger Plan

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

Reads the plan. If something goes on out of sight, it also gives the prompt and start picture of a short side clip, which you make, record and never show. <!--zld-tags-->Added in pack 1.7.0.<!--/zld-tags-->

**Example workflow:** [world-ledger.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/world-ledger.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| ledger | WORLD_LEDGER | From World Ledger Ask. | — |
| reply | text (empty) | The language model's answer to 'plan the next clip'. | — |
| max_pictures | 1–16 (4) | Most reference pictures to hand on, the most important first. | — |
| width | 64–4096 (832) | Size of the reference pictures. They are fitted in, not cropped. | — |
| height | 64–4096 (480) | Height in pixels. | — |
| **outputs** | prompt, references, has_side_clip, side_prompt, side_start, report | The clip's prompt and references, the off-screen side clip if there is one, and a summary. | — |

---------------------

#### World Ledger Record

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

Stores the next version. What the model didn't mention stays as it was. <!--zld-tags-->Added in pack 1.7.0.<!--/zld-tags-->

**Example workflow:** [world-ledger.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/world-ledger.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| ledger | WORLD_LEDGER | From the World Ledger Ask node that asked. | — |
| reply | text (empty) | The vision model's answer to 'record a clip' or 'record a side clip'. | — |
| clip | IMAGE | The same clip, all frames. Reference pictures are cut from it. | — |
| **outputs** | report, contents | What changed, and the ledger's new contents. | — |

---------------------

#### World Ledger Picture

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

Sets a reference picture by hand, for example of the main character before the first clip. <!--zld-tags-->Added in pack 1.7.0.<!--/zld-tags-->

**Example workflow:** [world-ledger.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/world-ledger.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| name | text (my_story) | The ledger's name, as in World Ledger Ask. | — |
| entry | text (empty) | The entry's short name as the ledger lists it, e.g. kitchen. | — |
| image | IMAGE | A new reference picture: redrawn by an image model, or your own. | — |
| kind | thing / character / scene (thing) | Used when the entry is new. | — |
| state | text (empty), optional | Optional: how it is now, in a sentence. Needed for a new entry. | — |
| **outputs** | contents | The ledger's new contents. | — |
