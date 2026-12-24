# ZLD Nodes 1.5: drag-controlled H3 video, 360° panoramas, and caches that calibrate themselves

ZLD Nodes 1.5 adds 19 nodes, for 193 in total. **DragAV** comes to native MiniMax H3: draw where things should go on the first frame, and the picture and the sound follow; a 3D box world can drive it too. **Panorama Guider** makes full 360 × 180 degree pictures and video from ordinary models such as FLUX, Qwen-Image, Krea 2 and Wan. **Budget Cache** runs exactly as many model steps as you ask for and picks them while sampling; it calibrates itself on its first run. For editing, **Reference Gain** makes edit models stick closer to a reference person or product, **Residue-Free Edit Guider** clears traces of the old object, and **Donor View** keeps several views of one scene consistent. **Similarity-Guided Inpaint** fills gaps in music from similar places in the same recording, and **Box World Write-Back** adds what a clip revealed to your 3D plan. Two fixes: SoftPAG now works on Wan, and Stereo Branch Sampler's `dla_rho` option gives the correct estimate.

## Short version (for the registry or a social post)

ZLD Nodes 1.5: 19 new nodes (193 total). DragAV drag control for MiniMax H3 with sound, 360° panoramas from ordinary models, self-calibrating step caches on an exact budget, stronger reference likeness, cleaner caption edits, consistent multi-view shots, music gap filling, and box worlds that remember.

---

# ZLD Nodes 1.4: per-box LoRAs, an Unreal-style box planner, and faster masked edits

ZLD Nodes 1.4 adds 4 nodes, for 174 in total. **Box World Regions** turns the box planner into a layout tool for still images: every box becomes a region with its own caption and LoRAs on MOSS-Image and Krea 2, so a character LoRA lands on the person and a prop LoRA on the bench, in one pass, and person boxes can follow the body outline once it appears. The **Box World Planner** gets Unreal-style Move / Turn / Scale handles, a 2D mode that draws flat cards straight onto the shot, and image backdrops that become textured cards in the set, ten metres in front of the camera, and stay put when the camera moves. **Masked Token Thinning** speeds up MiniMax H3 masked edits by running the full token grid only around the mask. **History Attention Profile / Mask** measures which H3 blocks actually read the earlier frames of a continuation, and can hide those frames from the blocks that don't.

## Short version (for the registry or a social post)

ZLD Nodes 1.4: 4 new training-free nodes (174 total). Per-box captions and LoRAs from the 3D box planner (MOSS-Image, Krea 2), Unreal-style gizmo, 2D drawing and image backdrops in the planner, Masked Token Thinning for faster H3 edits, and SPAD-style history attention profiling and masking.

---

# ZLD Nodes 1.3: stereo from any model, lead sheets for YuE and ACE, and faster sampling

ZLD Nodes 1.3 adds 14 nodes, for 170 in total. **Stereo Branch Sampler** gives any image or video model a matching right eye without training: the right eye branches off the normal run and only invents what the left eye couldn't see. It also converts existing clips to stereo, and **Stereo Pair Compose** packs the two eyes for a headset, a 3D TV or red-cyan glasses. Four lead sheet nodes turn a song's melody, chords and words into the score YuE 2 and ACE Music Flash read, and into ACE-Step 1.5's lyrics, tempo, key and time signature, from a lead sheet file or from SheetSage's transcription plus your lyrics. Speed work adds **MICA** (most steps at low resolution), **PACE** (cache anchors placed where the image is still forming) and **DARC** as a new refresh rule in RACE Cache. **LoopHR** makes 2× and 4× images from a model that only works at its native size, **OptLoop** chooses Loop Blocks' depth step by step for a time budget, and **Jacobian Energy Seed Pick** picks the seed least likely to give a broken image.

## Short version (for the registry or a social post)

ZLD Nodes 1.3: 14 new training-free nodes (170 total). Stereo images and video from any model, lead sheets as YuE 2 / ACE scores and prompts, MICA multi-resolution sampling, PACE and DARC caching, LoopHR high resolution, OptLoop loop schedules and Jacobian-energy seed picking.

---

# ZLD Nodes 1.2: action-accurate video, borrowed motion, box actors and fewer H3 calls

ZLD Nodes 1.2 adds 10 nodes, for 156 in total. **CoRAct Guider** makes every action a prompt asks for at the same time show up on the right subject (Wan, LTX-2, MiniMax H3). **Donor Motion Window** lets a new H3 clip borrow an earlier clip's motion without training, and **Motion Match Score** measures how closely it follows. **Draft the Gap Sampler** cuts H3's distilled eight model calls to six with a tiny head fitted on your own runs. The box-world planner gets animated actors (**Box Actor Program**: walk, run, wave, jump, sit, for people and animals), multi-shot planning (**Box World Shot Graph**) and a scale check for repainted first frames (**Scale Lock Reference**). Two helpers make the ObsSplat upscaler easier to use on generated clips: a zoom box from a mask, and matching frame rate and sound after its frame interpolation.

## Short version (for the registry or a social post)

ZLD Nodes 1.2: 10 new training-free nodes (156 total). CoRAct for concurrent actions in video, Donor Motion Window for borrowed H3 motion, Draft the Gap (6 instead of 8 H3 calls), animated box actors and shot planning for box worlds, and ObsSplat helpers.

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
