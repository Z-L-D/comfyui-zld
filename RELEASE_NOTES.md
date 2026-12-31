# ZLD Nodes 1.7.1: directed light, shots that remember, drag control, and splats

ZLD Nodes 1.7.1 is the first GitHub release since 1.1. It adds 113 nodes, for 259 in total, and updates 15.

The box world planner now directs light as well as layout: keyframe a sun, and a grey guide video shows MiniMax H3 where every bright patch and shadow should fall. **DragAV** brings drag control to H3, with limbs, a timeline and matching sound. Several nodes keep a world consistent from shot to shot, and a set of Gaussian splat tools turns a few pictures into a scene you can fly through, without a training run. LTX-2 can give every object in a clip its own sound track, and lamps in a photo can be switched, dimmed or moved. There are also new sampling and caching nodes for short, fast runs, 360° panoramas, stereo video, stem separation, lead sheets for music models, and first support for MAGI-2.

**If you installed an earlier version from GitHub, please update.** The 3D editor of the Box World Planner was missing a file there and didn't open.

## Short version (for the registry or a social post)

ZLD Nodes 1.7.1: 113 new nodes (259 total), nearly all training-free. Keyframed sunlight and shadows for MiniMax H3 from a 3D box planner, DragAV drag control with sound, scene memory across shots, Gaussian splat tools, 360° panoramas, stereo video, self-calibrating caches, few-step samplers and a MAGI-2 bridge.

## What's new since 1.1

New nodes carry a NEW badge in the README's Contents list, which links to a page for each category. Every node there has a wiring diagram, an example workflow and a parameter table. The full list is in `CHANGELOG.md`.

### Box worlds

- **Moving sunlight:** add a sun to the plan, keyframe it, and give the shaded render to H3 as a reference video. Box World Guide Render also writes the prompt lines for it.
- **Box World Planner:** Move / Turn / Scale handles, a 2D mode that draws flat cards on the shot, image backdrops, a ready-made room with a window, and undo that no longer touches the graph behind it.
- **Box Joint:** doors, lids and drawers that open and close, with their handles.
- **Box Actor Program:** animated people and animals built from boxes (walk, run, wave, jump, sit).
- **Box World Regions:** every box becomes a region with its own caption and LoRAs on MOSS-Image and Krea 2.
- **Box World Shot Graph, Scale Lock Reference, Box World to WorldVerse Scene:** plan several shots, keep a repainted first frame at the plan's scale, and hand a plan to WorldVerse.

### Directing video

- **DragAV for MiniMax H3:** draw where things go, turn them, or pose limbs that pivot at their joints, with keyframes on a timeline. Picture and sound follow.
- **CoRAct Guider:** several actions at once, each on the right subject.
- **Donor Motion Window:** a new H3 clip borrows the motion of an earlier one.
- **Anchor Frame Bridge:** finds where a clip between a first and a last frame loses its subject, and pins a good frame there. It also has modes for a first frame only or a last frame only.
- **Stereo Branch Sampler:** a matching right eye for any image or video model.
- **Panorama Guider:** 360 × 180 degree pictures and video from ordinary models.
- **Drift Report and Drift Correct:** measure how colour and sharpness slide in videos made clip by clip, stop before a bad clip becomes the next start, and take the step out of a join.
- **Seamless Latent Upscale:** LTX-2's own upscaler, for loops and 360 degree video that still close afterwards.
- **PixelWorld:** a coding agent writes a program that draws the video.

### Worlds that remember

- **Box World Surface Memory and Memory Anchor Canvas:** what a place looked like in one shot comes back when the camera returns.
- **World memory panorama:** edit a place once, and the edit is written back into every frame.
- **World Ledger:** keeps track of where things are and what state they are in over a whole story, including what goes on off screen.
- **Box World Write-Back:** adds what a clip revealed to the plan.

### Gaussian splats

- **Geometry Fence, Geometry to Splat, Splat Color Solve, Splat Detail Layer, Splat Render, Splat Photo Detail:** from a few pictures with depth to a clean splat scene, solved directly instead of trained. They work with ComfyUI's own splat nodes.
- **Align Depth Views:** bends the depth maps of several views until they agree, so walls don't double.
- **Pick Anchor Views:** the few pictures that show a place best.

### Faster and lighter runs

- **Budget Cache and Hold Schedule Cache:** run exactly as many model steps as you ask for; they calibrate themselves on the first run.
- **SPADE, TES and Astra Sparse Attention, Masked Token Thinning, PACE, MICA, Draft the Gap:** less work per step, or fewer steps at full size.
- **Fast-Driver Sampler, ENCORE, Velocity Variation:** more from runs of 4 to 10 steps.
- **DCA2 Cache and Cache Adapter:** reuse steps and correct the error, with a rule or with a small layer learned on your own runs.
- **Displacement Sampler (DDC):** a long schedule with a third of its model calls.
- **Sol-Attn2 Sparse Attention:** runs NVIDIA's 4-bit kernel on RTX 5090 class cards when it is installed.
- **Shared Blocks:** a smaller model in memory, computed from the weights without training.
- **InL:** one small trained layer brings FLUX.2 [klein] base close to guided quality at cfg 1. No weights are published yet, so a trainer is included.
- **LoopHR Sampler and Native Anchor Guider:** larger pictures than the model was trained for, without repeated subjects.

### Editing and variety

- **OGFlow:** move a contour in a photo exactly; the image model only fills in detail.
- **VicoEdit Guider:** a new method, shared state (GRAPE), changes less of the picture by accident.
- **LumiOmini Relight:** switch the lamps in an indoor photo on or off, dim, tint or move them.
- **Drag Edges:** drag the lines of a picture and let an edge model redraw it.
- **Identity Link Bias and Split-GN VAE Decode:** keep a face like its reference, and keep the background's colours over repeated edits.
- **Variety Mix:** shares a grid of pictures out among settings, so that you see more different good ones.
- **Residue-Free Edit Guider, Reference Gain, Image Key Steering, Donor View:** cleaner caption edits, stronger likeness, and matching views of one scene.

### Sound and music

- **Object Sound (LTX-2):** a separate sound track for each object, placed around the listener in stereo or 360 degrees.
- **Stem Fission:** split a song into vocals, drums, bass and the rest, or take the room out of a voice.
- **ACE Lyric Length:** lyrics longer than ComfyUI's limit of 4,096 characters for ACE Music Flash.
- **Lead sheet nodes:** melody, chords and lyrics as a YuE 2 / ACE score and ACE-Step 1.5 prompt fields.
- **Similarity-Guided Inpaint:** fills a gap in a recording from similar places in it.

### MAGI-2

- **MAGI-2 Sampler Bridge, Sigmas and Reference Video:** use this pack's samplers and box worlds with MAGI-2 through [alisson-anjos/MAGI-2-ComfyUI](https://github.com/alisson-anjos/MAGI-2-ComfyUI). The model's licence doesn't allow commercial use of the model or its output without an agreement with SandAI.

### Checking your setup

- **Sampler Check:** runs a sampler on small problems with a known answer, in seconds, without a model.

### Fixes

- **Steered Noise, NR-SMC and MIDS samplers:** a noise mask on the latent was ignored, so inpainting changed the whole picture and locked sound was sampled again. The mask is now respected.
- **Box World Planner:** the missing 3D library is now in the repository.
- **JiT-World Block Sampler:** no longer stops with a device error on GPUs (thanks to mr7thing).
- **SoftPAG Guider:** the perturbation was silently skipped on Wan models.

## Notes

- Most nodes were tested on small random-weight versions of the target models. That checks wiring, shapes and exact reductions, not image or audio quality on real checkpoints.
- Saved workflows from 1.1 load unchanged.

---

# ZLD Nodes 1.1: box worlds, longer H3 video, faster sampling and Krea 2

ZLD Nodes 1.1 adds 21 nodes, for 146 in total, and updates 9. The biggest addition is a box-world toolkit for MiniMax H3: a 3D planner inside the node where you block out a scene with boxes and keyframe a camera, then render it with JiT-World or use it as a guide video. Long H3 videos get RH-H3 Infinite support. Speed work adds RACE Cache and Spectral Tracing, and editing adds RefKV Look-Ahead Edit, SliderField sweeps and ReSeed Noise Init for prompts with several subjects. SurfShot can now put what the video model invented back into 3D and fill holes from extra photos. Krea 2 is supported across the splat, RoSIE and caching nodes.

Every node now names the pack release that added it and carries its own version and update history, and `CHANGELOG.md` lists each release. Saved 1.0 workflows load unchanged: every new input is optional, and its default reproduces the 1.0 behaviour.

## Short version (for the registry or a social post)

ZLD Nodes 1.1: 21 new training-free nodes (146 total). A 3D box-world planner for MiniMax H3, longer H3 video, RACE Cache and Spectral Tracing speed-ups, RefKV editing, ReSeed multi-subject noise and Krea 2 support. Every node is now versioned with its own update history.

## What's new in 1.1

New nodes carry a NEW badge in the README. The full list is in `CHANGELOG.md`.

### Box worlds for MiniMax H3

- **Box World Planner:** a SketchUp-style 3D editor inside the node. Draw boxes, push and pull them, label them, keyframe boxes and the camera, and orbit, pan or centre the view from an outliner. It outputs the box-outline video, per-frame 2D boxes and the camera path as a SurfShot move.
- **JiT-World LoRA Loader, JiT-World Conditioning (H3), JiT-World Block Sampler (H3):** render the planned world 17 frames at a time, with each block tied to its boxes, the first frame, the previous block and earlier blocks seen from a similar pose. Chain `world_state` to keep growing the same world.
- **JiT-World Export Recording:** writes the plan in the official JiT-World renderer's recording format.
- **Box World Guide Render (CSVR)** and **CSVR Guide Priority:** turn the same plan into a shaded, white-mesh, outline or depth guide video for LTX-2 guides or H3 reference-to-video, and weight that guide more strongly in early steps than in late ones.

### Longer H3 video

- **RH-H3 Infinite Convert Checkpoint:** converts the RH-H3 Infinite four-step student into a checkpoint ComfyUI's own loader reads.
- **RH-H3 Sigmas:** the student's one-pass and two-pass schedules.
- **H3 Window Anchor:** pulls each window's colour and texture statistics back to an anchor window, so long window-by-window videos don't drift.
- **H3 Reference to Video (Budget):** the stock reference node with a budget that shrinks many references first, roughly halving DiT time with 9 images and 3 videos.

### Speed

- **RACE Cache (SGVE + RAIC):** skips whole model calls by extrapolating from the last two real ones, then corrects the accumulated error at the next real call. Works on any model.
- **Spectral Tracing Sampler, Calibrate and Load Calibration:** start on a small latent and grow it only when this sample's fine detail is about to emerge, so smooth prompts stay small longer.
- **Velocity Profile Scheduler:** places a handful of steps along an ease-in-out profile, which helps most at 4 to 6 steps.

### Editing, seeds and new views

- **RefKV Look-Ahead Edit:** text edits without masks for FLUX.2 Klein, Krea 2, Qwen-Image 2.1, FIBO 2 and Ideogram 4.6. The edit reads the source image's keys and values and is nudged back toward the source after a short look-ahead.
- **SliderField Sweep Sampler:** renders a whole strength slider in one run and only computes the frames that reduce the uncertainty most.
- **ReSeed Noise Init:** repairs the start noise for prompts with several subjects by copying each subject's strongest early patches to where the full prompt places it. It also has reference and audio-video modes.
- **SurfShot Lift** and **GenMap Geometry (SurfShot):** SurfShot Lift puts what the video model invented back into 3D, so a second camera move can go further. GenMap Geometry is a one-pass depth and camera source for SurfShot and the planner. It needs the official `genmap` package, which is non-commercial and not bundled.

### Updated nodes

- **Loop Blocks 1.1.0:** `token_budget` loops only the busiest regions after a dense first round, and `carry` starts each step's loop where the previous step's loop ended.
- **Splat VAE Decode 1.1.0:** `frame_scale` adds in-between video frames drawn as motion-moved Gaussian splats.
- **SurfShot Reproject 1.2.0:** accepts SurfShot Lift output, fills holes from extra reference and supporting photos with colour matching, and adds a `source_map` output that shows which source filled each pixel.
- **Krea 2 support:** Checkerboard Splat Sampler, Splat Tokens, CanvasDrift Sampler, RoSIE Encode and RoSIE Steer. Grouped Residual Cache also now keeps its block groups inside one block list.

## Notes

- All nodes were tested end to end on small random-weight versions of the target models built from ComfyUI's own model code. That checks wiring, shapes and exact reductions, not image or audio quality on real checkpoints.
- The JiT-World LoRA is published without a licence on its model card. GenMap's dense head is non-commercial. Neither is bundled with the pack.
- Every node has a wiring diagram, a parameter table and an example workflow in `example_workflows/`.
