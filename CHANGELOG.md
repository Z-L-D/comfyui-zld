# Changelog

The pack's version is `version` in `pyproject.toml`. Each node also has its own version (shown under its README heading, with an **Update history** where it has changed); `docs/node_tags.json` holds both. Pack versions follow semver: a minor release adds nodes or new options that keep saved workflows working, a patch release only fixes things, and a major release would break saved workflows.

## 1.5.0 (2026-12-24)

19 new nodes (193 in total) and 6 updated nodes. Saved 1.4.0 workflows load unchanged: every new input is optional and its default keeps the 1.4.0 behaviour.

### New nodes

- **Speed:** Budget Cache (PRICE + Holt) (an exact number of full steps, planned while sampling), Hold Schedule Cache (DARTCache / Fresh-or-Hold) (a fixed skip schedule, with a shared budget for inversion edits), SPADE Sparse Attention (skipped blocks count through weighted summaries, with an optional check). The two caches calibrate themselves on their first run.
- **MiniMax H3 drag control (DragAV):** Drag Paths, Box Plan Tracks, Load Tracks (.npz), Apply DragAV (MiniMax H3) (draw where things go, turn them with a ring, or pose limbs that pivot at their joints, with keyframes on a timeline; picture and sound follow).
- **Editing:** Residue-Free Edit Guider (Dual-PAG), Reference Gain (FaceRoute), Image Key Steering, Donor View (Camsistency).
- **Panoramas:** Panorama Guider (SphereSplint) and Panorama Decode (360 × 180 degree pictures and video from ordinary models).
- **Long video:** Overlap Max-Renoise (MaxCD) (fresh coarse noise where context windows overlap), Workspace Loop (runs the planning blocks again in the first steps).
- **Music:** Similarity-Guided Inpaint Sampler and Similarity Gap (fill a gap from similar places in the same recording).
- **Box worlds:** Box World Write-Back Request and Box World Write-Back Apply (what a clip revealed is added to the plan).

### Updated nodes

- **CanvasDrift Sampler 1.2.0, LoopHR Sampler 1.1.0:** optional `overlap_renoise` (MaxCD) against flat or doubled structure at tile seams.
- **Revisit Memory Bank 1.1.0:** selection `for the next shot (POT-RAG)`, optional `keep_first_frame`, `query_frames` and `exclude_recent`.
- **History Attention Mask (SPAD) 1.1.0:** optional `keep_recent_frames`.
- **Stereo Branch Sampler 1.0.1:** Dual-Path Latent Alignment (`dla_rho` above 0) mixed two different noise draws in its clean estimate; fixed.
- **SoftPAG Guider (HeadHunter) 1.0.1:** the perturbation was silently skipped on Wan models; fixed.

## 1.4.0 (2026-12-20)

4 new nodes (174 in total) and 3 updated nodes. Saved 1.3.0 workflows load unchanged: every new field is optional, and plans without it behave as before.

### New nodes

- **Speed:** Masked Token Thinning (H3) (masked edits run the full token grid only around the mask; the far background is thinned in the middle blocks and keeps moving through delta reuse).
- **Editing:** Box World Regions (per-box LoRAs) (the planner's boxes become regions with their own captions and LoRAs on MOSS-Image and Krea 2, on the vendored Stagehand engine; people boxes can follow body outlines).
- **Video:** History Attention Profile (SPAD) and History Attention Mask (SPAD) (measure how much each MiniMax H3 block reads the earlier frames of a continuation, and hide them from the blocks that barely use them).

### Updated nodes

- **Box World Planner 1.2.0:** Unreal-style Move / Turn / Scale gizmo (W / E / R, world or local axes, Alt-drag copies, End drops to the floor), a 2D mode (V) that draws camera-facing cards on the shot, image backdrop cards placed in front of the shot camera, and per-box Kind and LoRAs. Rectangle is now B and Eraser X. The toolbar wraps onto a second row on narrow screens.
- **Box World Guide Render 1.2.0:** paints backdrop cards with their picture in the shaded coarse RGB style.
- **JiT-World Conditioning (H3) 1.1.1:** unlabelled backdrop cards are left out of the label regions.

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
