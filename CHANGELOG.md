# Changelog

The pack's version is `version` in `pyproject.toml`. Each node also has its own version (shown under its README heading, with an **Update history** where it has changed); `docs/node_tags.json` holds both. Pack versions follow semver: a minor release adds nodes or new options that keep saved workflows working, a patch release only fixes things, and a major release would break saved workflows.

## 1.3.0 (2026-12-18)

14 new nodes (170 in total) and 3 updated nodes. Saved 1.2.0 workflows load unchanged: every new input is optional, and its default reproduces the 1.2.0 behaviour.

### New nodes

- **Stereo:** Stereo Branch Sampler (a right eye for any image or video model, text to stereo or video to stereo, with GeoSVS cross-frame fill), Stereo Pair Compose (SBS, half SBS, cross-eyed, top-bottom, anaglyph).
- **Speed:** PACE Calibrate and PACE Anchors (cache anchors where the image is still forming), MICA Sampler and MICA Sparse Attention (most steps at low resolution, sparse attention on the full-size steps).
- **Search, seeds and noise:** Jacobian Energy Seed Pick (keeps the seed in the smoothest part of the noise-to-image map; can store it in a Noise Bank).
- **High resolution:** LoopHR Sampler (2× and 4× from a model that only works at its native size).
- **Looped blocks:** OptLoop Calibrate and OptLoop Schedule (loop depth per step, or skip the step, for a time budget).
- **Music:** Lead Sheet From Kern, Lead Sheet From ABC + Lyrics, Lead Sheet To ABC (YuE / ACE), Lead Sheet To Music Prompt (melody, chords and lyrics as a YuE 2 / ACE score and ACE-Step 1.5 prompt fields).

### Updated nodes

- **RACE Cache 1.1.0:** refresh rules `pace anchors` and `darc` (Defect-Adaptive Reanchoring), with optional `pace_anchors`, `darc_budget` and `darc_span`.
- **Grouped Residual Cache (LiteCa) 1.2.0:** optional `pace_anchors`.
- **Loop Blocks 1.2.0:** takes a per-step depth schedule from OptLoop Schedule and per-call depth from LoopHR Sampler.

## 1.2.0 (2026-12-17)

10 new nodes (156 in total) and 3 updated nodes. Saved 1.1.0 workflows load unchanged.

### New nodes

- **Speed:** Draft the Gap Sampler, Draft the Gap Head Info (skip two of MiniMax H3's eight model calls with a small head fitted on your own runs).
- **Video:** Donor Motion Window and Motion Match Score (borrow an earlier H3 clip's motion), CoRAct Guider (several actions at once, each on the right subject; Wan, LTX-2, H3).
- **Box worlds:** Box Actor Program (animated box actors from a motion program), Box World Shot Graph (which shots can be generated together), Scale Lock Reference (keeps a repainted first frame at the plan's scale).
- **ObsSplat helpers:** ObsSplat ROI From Mask, ObsSplat Timing.

### Updated nodes

- **Box World Planner, JiT-World Conditioning (H3), Box World Guide Render 1.1.0:** boxes may carry optional `pitch` and `roll` besides `yaw`. Plans without them draw exactly as before.

## 1.1.0 (2026-12-16)

21 new nodes (146 in total) and 9 updated nodes. Saved 1.0.0 workflows load unchanged: every new input is optional, and its default reproduces the 1.0.0 behaviour.

### New nodes

- **Speed and caching:** RACE Cache (SGVE + RAIC), Spectral Tracing Sampler, Spectral Tracing Calibrate, Spectral Tracing Load Calibration, Velocity Profile Scheduler.
- **Editing:** RefKV Look-Ahead Edit (FLUX.2 Klein, Krea 2, Qwen-Image 2.1, FIBO 2, Ideogram 4.6), SliderField Sweep Sampler.
- **Search, seeds and noise:** ReSeed Noise Init.
- **Box worlds (MiniMax H3):** Box World Planner (3D planner in the node), JiT-World LoRA Loader, JiT-World Conditioning (H3), JiT-World Block Sampler (H3), JiT-World Export Recording, Box World Guide Render (CSVR), CSVR Guide Priority.
- **New views of a shot:** GenMap Geometry (SurfShot), SurfShot Lift.
- **Long H3 video:** RH-H3 Infinite Convert Checkpoint, RH-H3 Sigmas, H3 Window Anchor, H3 Reference to Video (Budget).

### Updated nodes

- **Loop Blocks 1.1.0:** optional `token_budget` / `complexity` (compressed loops after a dense first loop) and `carry` / `carry_loops` (each step's loop starts where the previous one ended).
- **Splat VAE Decode 1.1.0:** optional `frame_scale`, `motion_radius`, `motion_footprint` add in-between video frames drawn as motion-moved Gaussian splats.
- **SurfShot Reproject 1.2.0:** optional `lifted` input (1.1.0); multi-source filling from extra photos (`shot_frames`, `reference_photos`, `match_colors`) and a new fourth output, `source_map` (1.2.0).
- **Krea 2 support (1.1.0):** Checkerboard Splat Sampler, Splat Tokens, CanvasDrift Sampler, RoSIE Encode, RoSIE Steer, Grouped Residual Cache (LiteCa). Grouped Residual Cache also keeps its block groups inside one block list (Flux double / single blocks).

### Pack

- Every node now carries its own version and update history (README badge, collapsible history, the pack release named in each node's description, and the same pack release plus `[node vX]` at the end of the node's description in ComfyUI).
- New `CHANGELOG.md` (this file); each node's history entries name the pack release that ships them.

## 1.0.0 (2026-12-15)

First Comfy Registry release: 125 nodes.

## 0.x

Nodes shipped before the registry release. They are tagged `0.x` in `docs/node_tags.json`.
