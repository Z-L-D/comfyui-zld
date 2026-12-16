# Changelog

The pack's version is `version` in `pyproject.toml`. Each node also has its own version (shown under its README heading, with an **Update history** where it has changed); `docs/node_tags.json` holds both. Pack versions follow semver: a minor release adds nodes or new options that keep saved workflows working, a patch release only fixes things, and a major release would break saved workflows.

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
