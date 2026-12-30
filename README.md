# ZLD NODES FOR COMFYUI

<a href="https://modeliminal.com"><img alt="modeliminal.com" src="https://img.shields.io/badge/modeliminal.com-1f6feb?style=flat-square"></a>

More at **[modeliminal.com](https://modeliminal.com)**.

Guiders, samplers and helpers for LTX-2 and MiniMax H3 video generation, a MOSS-Image + FLUX.2 Klein detailer for images, and a set of inference-time methods from recent papers (guidance, caching, multi-model routing, seed search, audio-video sync, visual prompting, colour control, editing, multi-subject composition, segmentation, model mixing, hidden-state refinement, music style transfer, search, perturbation guidance, retrieval, audio editing, stereo video, 360° panoramas, drag-controlled video, box worlds with moving sunlight, scene memory across shots, Gaussian splats, relighting, sound per object, stem separation and lead sheets for music models) aimed at LTX-2.x, MiniMax H3, Wan, MAGI-2, MOSS, Qwen-Image 2.1, ACE-Step XL and YuE 2. Every node below comes with a wiring diagram, an example workflow and a parameter reference. The example workflows live in [example_workflows/](example_workflows), and once the pack is installed they also appear in ComfyUI's Templates browser under the pack's name. Each reference says what the setting controls and what to expect when you raise it, lower it, or switch it on or off.

**Diagram key:** coloured wires follow ComfyUI's type colours (MODEL purple, CONDITIONING orange, LATENT pink, VAE red, IMAGE blue, MASK green, GUIDER teal, SAMPLER violet, SIGMAS slate, AUDIO cyan, ZLD_REFERENCE and ZLD_RECYCLER indigo, STRING brown). The ZLD node is the one with the green header. Dashed boxes, dashed wires and grey italic sockets are optional. Values shown in the node are the defaults. The diagrams follow your GitHub light or dark theme.

**Versions:** the grey badge under each node is that node's own version; where it has changed, **Update history** lists what changed and when. The pack release that first shipped a node is named at the end of its description. [CHANGELOG.md](CHANGELOG.md) lists each pack release.

## Contents

- **[Guidance](#guidance)**
  - [EMAG Guider](#emag-guider)
  - [EMAG + SyncCFG Hybrid Guider](#emag--synccfg-hybrid-guider)
  - [TrajCFG Guider](#trajcfg-guider)
  - [MotionCFG Guider](#motioncfg-guider)
  - [Intermediate-Layer Text Encode + Guidance Guider](#intermediate-layer-text-encode--guidance-guider)
  - [SoftPAG Guider (HeadHunter)](#softpag-guider-headhunter)
  - [HeadHunter Search](#headhunter-search)
  - [ERG Text Encode / Entropy Rectifying Guider (ERG)](#erg-text-encode--entropy-rectifying-guider-erg)
  - [Mixture of Guidance (AudioMoG)](#mixture-of-guidance-audiomog)
  - [ZeResFDG Guider (CADE 2.5)](#zeresfdg-guider-cade-25)
  - [VMG Calibrate / Load CFG Schedule / CFG Guider (Variance-Matched)](#vmg-calibrate--load-cfg-schedule--cfg-guider-variance-matched)
  - [Apply CFG Schedule to Guider](#apply-cfg-schedule-to-guider) <!--zld-tags-->![ZLD original](https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square)<!--/zld-tags-->
  - [Late Activation Guider](#late-activation-guider)
  - [Ranged Guider](#ranged-guider) <!--zld-tags-->![ZLD original](https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square)<!--/zld-tags-->
  - [Native Anchor Guider (REG)](#native-anchor-guider-reg) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
  - [InL: guidance from one trained layer](#inl-guidance-from-one-trained-layer)
    - [InL Apply](#inl-apply) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
    - [InL Train](#inl-train) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
- **[Samplers and solvers](#samplers-and-solvers)**
  - [SA-RF-Solver Sampler](#sa-rf-solver-sampler)
  - [RF-Solver Sampler](#rf-solver-sampler)
  - [Sampler wrappers](#sampler-wrappers)
    - [Temperature Sampler (TSR + VCTS)](#temperature-sampler-tsr--vcts)
    - [DiFA Sampler](#difa-sampler)
    - [Noise Shaping Sampler (Seed Shaping + NLG)](#noise-shaping-sampler-seed-shaping--nlg)
    - [Seed Pruning Sampler (PSP / TTSnap)](#seed-pruning-sampler-psp--ttsnap)
  - [Sampler Look-Ahead / Look-Back](#sampler-look-ahead--look-back)
  - [Sampler Secant Teleport](#sampler-secant-teleport) <!--zld-tags-->![ZLD original](https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square)<!--/zld-tags-->
  - [Sampler CAT-Flow](#sampler-cat-flow)
  - [X0 Lift Sampler](#x0-lift-sampler)
  - [Progressive Canvas Sampler](#progressive-canvas-sampler) <!--zld-tags-->![ZLD original](https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square)<!--/zld-tags-->
  - [CanvasDrift Sampler](#canvasdrift-sampler)
  - [SliderField Sweep Sampler](#sliderfield-sweep-sampler)
  - [Velocity Profile Scheduler](#velocity-profile-scheduler)
  - [LoopHR Sampler](#loophr-sampler)
  - [Overlap Max-Renoise (MaxCD)](#overlap-max-renoise-maxcd)
  - [Few-step sampling with structured noise](#few-step-sampling-with-structured-noise)
    - [Fast-Driver Sampler](#fast-driver-sampler)
    - [Structured Noise Driver](#structured-noise-driver)
  - [Velocity variation: probe and scheduler](#velocity-variation-probe-and-scheduler)
    - [Velocity Variation Probe](#velocity-variation-probe)
    - [Velocity Variation Scheduler](#velocity-variation-scheduler)
  - [ENCORE: end-of-run correction](#encore-end-of-run-correction)
    - [ENCORE Calibrate](#encore-calibrate)
    - [ENCORE Sampler](#encore-sampler)
- **[Search, seeds and noise](#search-seeds-and-noise)**
  - [NR-SMC Sampler](#nr-smc-sampler)
  - [Search Recycler (GEARS)](#search-recycler-gears)
  - [LiveSeed Calibrate Sampler](#liveseed-calibrate-sampler)
  - [Motion Floor](#motion-floor)
  - [Seed Pruning: draft cache and commit (CachedSearch)](#seed-pruning-draft-cache-and-commit-cachedsearch)
  - [Steered Noise Sampler](#steered-noise-sampler)
  - [Ordered Events Guider](#ordered-events-guider) <!--zld-tags-->![ZLD original](https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square)<!--/zld-tags-->
  - [Event Order Verifier](#event-order-verifier) <!--zld-tags-->![ZLD original](https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square)<!--/zld-tags-->
  - [Noise Bank Noise / Noise Bank Store](#noise-bank-noise--noise-bank-store)
  - [MIDS Sampler](#mids-sampler)
  - [ReSeed Noise Init](#reseed-noise-init)
  - [Jacobian Energy Seed Pick](#jacobian-energy-seed-pick)
  - [Variety Mix: record, plan, draw](#variety-mix-record-plan-draw)
    - [Variety Record](#variety-record) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
    - [Variety Plan (MOSAIC)](#variety-plan-mosaic) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
    - [Variety Mix](#variety-mix) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
- **[Speed and model mixing](#speed-and-model-mixing)**
  - [RA-CFGCache Guider](#ra-cfgcache-guider)
  - [Delta Sampling Guider](#delta-sampling-guider)
  - [TRACK Calibrate / TRACK Router Guider](#track-calibrate--track-router-guider)
  - [HybridStitch Guider](#hybridstitch-guider)
  - [LTX-2 Audio-Visual Cache (CAVC)](#ltx-2-audio-visual-cache-cavc)
  - [Heterogeneous Expert Guider (HDD)](#heterogeneous-expert-guider-hdd)
  - [Encapsulated Video Refine (EVS)](#encapsulated-video-refine-evs)
  - [Speculative Draft Guider](#speculative-draft-guider) <!--zld-tags-->![ZLD original](https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square)<!--/zld-tags-->
  - [Checkerboard Splat Sampler](#checkerboard-splat-sampler) <!--zld-tags-->![ZLD original](https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square)<!--/zld-tags-->
  - [ESTRA Sparse Attention](#estra-sparse-attention)
  - [Grouped Residual Cache (LiteCa)](#grouped-residual-cache-liteca)
  - [QUASAR Sparse Attention](#quasar-sparse-attention)
  - [Speed measurement](#speed-measurement) <!--zld-tags-->![ZLD original](https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square)<!--/zld-tags-->
  - [RACE Cache (SGVE + RAIC)](#race-cache-sgve--raic)
  - [Spectral Tracing](#spectral-tracing)
    - [Spectral Tracing Sampler](#spectral-tracing-sampler)
    - [Spectral Tracing Calibrate](#spectral-tracing-calibrate)
    - [Spectral Tracing Load Calibration](#spectral-tracing-load-calibration)
  - [Draft the Gap Sampler](#draft-the-gap-sampler)
    - [Draft the Gap Head Info](#draft-the-gap-head-info)
  - [PACE Calibrate / PACE Anchors](#pace-calibrate--pace-anchors)
    - [PACE Anchors](#pace-anchors)
  - [MICA Sampler](#mica-sampler)
    - [MICA Sparse Attention](#mica-sparse-attention)
  - [Masked Token Thinning (H3)](#masked-token-thinning-h3)
  - [Budget Cache (PRICE + Holt)](#budget-cache-price--holt)
  - [Hold Schedule Cache (DARTCache / Fresh-or-Hold)](#hold-schedule-cache-dartcache--fresh-or-hold)
  - [SPADE Sparse Attention](#spade-sparse-attention)
  - [TES Sparse Attention](#tes-sparse-attention)
  - [Astra Sparse Attention](#astra-sparse-attention)
  - [DCA2 Cache (Corrected Reuse)](#dca2-cache-corrected-reuse) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
  - [Cache Adapter](#cache-adapter) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
  - [Shared Blocks (Looped Diffusion)](#shared-blocks-looped-diffusion) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
- **[Editing, composition and conditioning](#editing-composition-and-conditioning)**
  - [MOSS-Image + FLUX.2 Klein](#moss-image--flux2-klein)
    - [Reference Loader (SAM3)](#reference-loader-sam3) <!--zld-tags-->![ZLD original](https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square)<!--/zld-tags-->
    - [MOSS Split Detail Sampler (MOSS + Klein)](#moss-split-detail-sampler-moss--klein) <!--zld-tags-->![ZLD original](https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square)<!--/zld-tags-->
  - [Latent Color Steer (LCS)](#latent-color-steer-lcs)
  - [V2V-Zero Visual Prompt Encode](#v2v-zero-visual-prompt-encode)
  - [VicoEdit Guider](#vicoedit-guider)
  - [Divide-and-Denoise Guider](#divide-and-denoise-guider)
  - [RefAM Segment (Attention Magnets)](#refam-segment-attention-magnets)
  - [Latent splatting](#latent-splatting)
    - [Prompt Splat / Prompt Splat Guider / Prompt Splats Preview](#prompt-splat--prompt-splat-guider--prompt-splats-preview) <!--zld-tags-->![ZLD original](https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square)<!--/zld-tags-->
    - [Flow Splat Consistency](#flow-splat-consistency) <!--zld-tags-->![ZLD original](https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square)<!--/zld-tags-->
    - [Uncertainty Splat Noise](#uncertainty-splat-noise) <!--zld-tags-->![ZLD original](https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square)<!--/zld-tags-->
    - [Splat Tokens](#splat-tokens) <!--zld-tags-->![ZLD original](https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square)<!--/zld-tags-->
  - [CaP Pause Sampler / CaP Re-entry Sampler](#cap-pause-sampler--cap-re-entry-sampler)
  - [CaP Edit Latent / CaP Edit Sampler / CaP Composite](#cap-edit-latent--cap-edit-sampler--cap-composite)
  - [RoSIE Instance Editing](#rosie-instance-editing)
    - [RoSIE Encode](#rosie-encode)
    - [RoSIE Steer](#rosie-steer)
  - [Picture and sound prompts (AGPR)](#picture-and-sound-prompts-agpr)
    - [VL Splice Encode (Z-Image, Klein)](#vl-splice-encode-z-image-klein)
    - [LTX Media Prompt Encode](#ltx-media-prompt-encode) <!--zld-tags-->![ZLD original](https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square)<!--/zld-tags-->
    - [LTX Split Route](#ltx-split-route) <!--zld-tags-->![ZLD original](https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square)<!--/zld-tags-->
  - [RefKV Look-Ahead Edit](#refkv-look-ahead-edit)
  - [Box World Regions (per-box LoRAs)](#box-world-regions-per-box-loras)
  - [Residue-Free Edit Guider (Dual-PAG)](#residue-free-edit-guider-dual-pag)
  - [Reference Gain (FaceRoute)](#reference-gain-faceroute)
  - [Image Key Steering](#image-key-steering)
  - [Donor View (Camsistency)](#donor-view-camsistency)
  - [Panorama Guider / Panorama Decode (SphereSplint)](#panorama-guider--panorama-decode-spheresplint)
  - [Identity Link Bias (FreeID)](#identity-link-bias-freeid) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
  - [Split-GN VAE Decode](#split-gn-vae-decode) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
  - [LumiOmini: change the lamps in a photo](#lumiomini-change-the-lamps-in-a-photo)
    - [LumiOmini Lamp](#lumiomini-lamp) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
    - [LumiOmini Relight](#lumiomini-relight) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
  - [Drag Edges (CannyDrag)](#drag-edges-cannydrag) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
- **[Video and audio-video](#video-and-audio-video)**
  - [LTX-2 Scheduled Enhance-A-Video](#ltx-2-scheduled-enhance-a-video)
  - [Frequency-Decomposed Temporal Guidance](#frequency-decomposed-temporal-guidance)
  - [LTXV Img2Vid Inplace (No Crop)](#ltxv-img2vid-inplace-no-crop) <!--zld-tags-->![ZLD original](https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square)<!--/zld-tags-->
  - [MiniMax H3 support](#minimax-h3-support)
    - [H3 Dual-Clock SA-RF-Solver](#h3-dual-clock-sa-rf-solver)
    - [H3 Freq-Decomp Temporal Guidance](#h3-freq-decomp-temporal-guidance)
    - [H3 Scheduled Enhance-A-Video](#h3-scheduled-enhance-a-video)
    - [H3 Architecture Info](#h3-architecture-info) <!--zld-tags-->![ZLD original](https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square)<!--/zld-tags-->
    - [H3 Split Detail Sampler (SAM3 Face)](#h3-split-detail-sampler-sam3-face) <!--zld-tags-->![ZLD original](https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square)<!--/zld-tags-->
    - [H3 Encode To Template (V2V Init)](#h3-encode-to-template-v2v-init) <!--zld-tags-->![ZLD original](https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square)<!--/zld-tags-->
  - [Syncphony Sync Guider](#syncphony-sync-guider)
  - [CounterFlow Guider](#counterflow-guider)
  - [AV Attention Triangle](#av-attention-triangle)
  - [Interaction Sync Guider](#interaction-sync-guider) <!--zld-tags-->![ZLD original](https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square)<!--/zld-tags-->
  - [SurfShot Video Reshooting](#surfshot-video-reshooting)
    - [SurfShot Camera Path](#surfshot-camera-path)
    - [SurfShot Reproject](#surfshot-reproject)
    - [SurfShot Init Noise](#surfshot-init-noise)
  - [Box worlds (JiT-World)](#box-worlds-jit-world)
    - [Box World Planner](#box-world-planner) <!--zld-tags-->![ZLD original](https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square)<!--/zld-tags-->
    - [JiT-World LoRA Loader](#jit-world-lora-loader)
    - [JiT-World Conditioning (H3)](#jit-world-conditioning-h3)
    - [JiT-World Block Sampler (H3)](#jit-world-block-sampler-h3)
    - [JiT-World Export Recording](#jit-world-export-recording)
  - [GenMap Geometry (SurfShot)](#genmap-geometry-surfshot)
  - [SurfShot Lift](#surfshot-lift)
  - [RH-H3 Infinite (long MiniMax H3 video)](#rh-h3-infinite-long-minimax-h3-video)
    - [RH-H3 Infinite Convert Checkpoint](#rh-h3-infinite-convert-checkpoint)
    - [RH-H3 Sigmas](#rh-h3-sigmas)
    - [H3 Window Anchor](#h3-window-anchor)
    - [H3 Reference to Video (Budget)](#h3-reference-to-video-budget)
  - [CSVR guide videos (Box World)](#csvr-guide-videos-box-world)
    - [Box World Guide Render](#box-world-guide-render)
    - [CSVR Guide Priority](#csvr-guide-priority)
  - [Donor Motion Window](#donor-motion-window)
    - [Donor Motion Window (model patch)](#donor-motion-window-model-patch)
    - [Motion Match Score](#motion-match-score)
  - [Box-world actors and shot planning](#box-world-actors-and-shot-planning)
    - [Box Actor Program](#box-actor-program)
    - [Box World Shot Graph](#box-world-shot-graph)
    - [Scale Lock Reference](#scale-lock-reference)
  - [CoRAct Guider](#coract-guider)
  - [ObsSplat helpers](#obssplat-helpers)
    - [ObsSplat ROI From Mask](#obssplat-roi-from-mask) <!--zld-tags-->![ZLD original](https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square)<!--/zld-tags-->
    - [ObsSplat Timing](#obssplat-timing) <!--zld-tags-->![ZLD original](https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square)<!--/zld-tags-->
  - [Stereo Branch Sampler](#stereo-branch-sampler)
    - [Stereo Pair Compose](#stereo-pair-compose) <!--zld-tags-->![ZLD original](https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square)<!--/zld-tags-->
  - [History Attention Profile / Mask (SPAD)](#history-attention-profile--mask-spad)
    - [History Attention Mask (SPAD)](#history-attention-mask-spad)
  - [Drag control for video and sound (DragAV)](#drag-control-for-video-and-sound-dragav)
    - [Drag Paths](#drag-paths)
    - [Box Plan Tracks](#box-plan-tracks) <!--zld-tags-->![ZLD original](https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square)<!--/zld-tags-->
    - [Load Tracks (.npz)](#load-tracks-npz)
    - [Apply DragAV (MiniMax H3)](#apply-dragav-minimax-h3)
  - [Workspace Loop](#workspace-loop)
  - [Anchor Frame Bridge](#anchor-frame-bridge)
    - [Anchor Frame Pick](#anchor-frame-pick)
    - [Anchor Frame Conditioning](#anchor-frame-conditioning)
  - [Box Joint (Door, Lid, Drawer)](#box-joint-door-lid-drawer) <!--zld-tags-->![ZLD original](https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square)<!--/zld-tags-->
  - [Box World to WorldVerse Scene](#box-world-to-worldverse-scene)
  - [Pose Rank Positions](#pose-rank-positions)
  - [MAGI-2](#magi-2)
    - [MAGI-2 Sampler Bridge](#magi-2-sampler-bridge) <!--zld-tags-->![ZLD original](https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square)<!--/zld-tags-->
    - [MAGI-2 Sigmas](#magi-2-sigmas) <!--zld-tags-->![ZLD original](https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square)<!--/zld-tags-->
    - [MAGI-2 Reference Video](#magi-2-reference-video) <!--zld-tags-->![ZLD original](https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square)<!--/zld-tags-->
  - [Gaussian splat tools](#gaussian-splat-tools)
    - [Geometry Fence](#geometry-fence)
    - [Geometry to Splat](#geometry-to-splat) <!--zld-tags-->![ZLD original](https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square)<!--/zld-tags-->
    - [Splat Color Solve](#splat-color-solve)
    - [Splat Detail Layer](#splat-detail-layer)
    - [Splat Render](#splat-render) <!--zld-tags-->![ZLD original](https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square)<!--/zld-tags-->
    - [Splat Photo Detail](#splat-photo-detail)
  - [Pick Anchor Views](#pick-anchor-views)
  - [Drift Report and Drift Correct](#drift-report-and-drift-correct)
    - [Drift Report](#drift-report) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
    - [Drift Correct](#drift-correct) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
  - [Seamless Latent Upscale (LTX-2)](#seamless-latent-upscale-ltx-2) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
  - [Align Depth Views (TerraAlign)](#align-depth-views-terraalign) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
  - [Object sound: one track per object](#object-sound-one-track-per-object)
    - [Object Sound](#object-sound) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
    - [Object Sound Guider](#object-sound-guider) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
    - [Object Sound Mix](#object-sound-mix) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
    - [Save Ambisonic WAV](#save-ambisonic-wav) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
- **[Audio and music](#audio-and-music)**
  - [Music style transfer (Stylus)](#music-style-transfer-stylus)
    - [Audio to Mel Image / Mel Image to Audio](#audio-to-mel-image--mel-image-to-audio)
    - [Stylus Style Guider](#stylus-style-guider)
  - [Selective CFG Guider](#selective-cfg-guider)
  - [Melodia Guider](#melodia-guider)
  - [Region Edit Guider (AST)](#region-edit-guider-ast)
  - [Timed Prompt Guider (FreeAudio)](#timed-prompt-guider-freeaudio)
  - [Noise Reference Audio / Noise Reference Image](#noise-reference-audio--noise-reference-image)
  - [Spectrogram Image Bridge (stem separation and audio editing with image editors)](#spectrogram-image-bridge-stem-separation-and-audio-editing-with-image-editors)
    - [Audio to Spectrogram Image](#audio-to-spectrogram-image)
    - [Spectrogram Edit Prompt](#spectrogram-edit-prompt)
    - [Spectrogram Stems to Audio](#spectrogram-stems-to-audio)
    - [Spectrogram Image to Audio](#spectrogram-image-to-audio)
  - [Lead sheets for YuE 2 and ACE-Step](#lead-sheets-for-yue-2-and-ace-step)
    - [Lead Sheet From Kern](#lead-sheet-from-kern) <!--zld-tags-->![ZLD original](https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square)<!--/zld-tags-->
    - [Lead Sheet From ABC + Lyrics](#lead-sheet-from-abc--lyrics) <!--zld-tags-->![ZLD original](https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square)<!--/zld-tags-->
    - [Lead Sheet To ABC (YuE / ACE)](#lead-sheet-to-abc-yue--ace) <!--zld-tags-->![ZLD original](https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square)<!--/zld-tags-->
    - [Lead Sheet To Music Prompt](#lead-sheet-to-music-prompt) <!--zld-tags-->![ZLD original](https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square)<!--/zld-tags-->
  - [Similarity-Guided Inpaint Sampler / Similarity Gap](#similarity-guided-inpaint-sampler--similarity-gap)
  - [Stem Fission: a song in parts](#stem-fission-a-song-in-parts)
    - [Stem Fission](#stem-fission) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
    - [Stem Fission Dereverb](#stem-fission-dereverb) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
  - [ACE Lyric Length](#ace-lyric-length) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
- **[Retrieval and memory](#retrieval-and-memory)**
  - [ImageRAG Retrieve](#imagerag-retrieve)
  - [Experience Memory Plan / Record (MemoGen)](#experience-memory-plan--record-memogen)
  - [Trajectory Cache Sampler](#trajectory-cache-sampler)
  - [Retrieval Guidance](#retrieval-guidance)
  - [Revisit Memory Bank / Revisit Memory Guidance](#revisit-memory-bank--revisit-memory-guidance) <!--zld-tags-->![ZLD original](https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square)<!--/zld-tags-->
  - [Box World Write-Back Request / Apply](#box-world-write-back-request--apply)
  - [Memory Anchor Canvas](#memory-anchor-canvas)
  - [Box World Surface Memory](#box-world-surface-memory)
  - [World memory panorama](#world-memory-panorama)
    - [World Memory Panorama](#world-memory-panorama)
    - [World Memory Write-Back](#world-memory-write-back)
    - [World Memory View](#world-memory-view)
  - [World Ledger](#world-ledger)
    - [World Ledger Ask](#world-ledger-ask)
    - [World Ledger Plan](#world-ledger-plan)
    - [World Ledger Record](#world-ledger-record)
    - [World Ledger Picture](#world-ledger-picture)
- **[Model patches and diagnostics](#model-patches-and-diagnostics)**
  - [Trajectory Probe](#trajectory-probe) <!--zld-tags-->![ZLD original](https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square)<!--/zld-tags-->
  - [Loop Blocks (Hidden-State Refinement)](#loop-blocks-hidden-state-refinement)
  - [Spectral Block Reweight (FreeU for DiT)](#spectral-block-reweight-freeu-for-dit) <!--zld-tags-->![ZLD original](https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square)<!--/zld-tags-->
  - [Splat Resample Latent](#splat-resample-latent) <!--zld-tags-->![ZLD original](https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square)<!--/zld-tags-->
  - [Sigmas Preview](#sigmas-preview) <!--zld-tags-->![ZLD original](https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square)<!--/zld-tags-->
  - [Splat VAE Decode](#splat-vae-decode) <!--zld-tags-->![ZLD original](https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square)<!--/zld-tags-->
  - [OptLoop Calibrate / OptLoop Schedule](#optloop-calibrate--optloop-schedule)
    - [OptLoop Schedule](#optloop-schedule)
  - [Conduit Gate Probe](#conduit-gate-probe) <!--zld-tags-->![ZLD original](https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square)<!--/zld-tags-->
  - [AGPR Likeness Score](#agpr-likeness-score) <!--zld-tags-->![ZLD original](https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square)<!--/zld-tags-->
  - [Sampler Check](#sampler-check) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
- [LTX Cinema workflows](#ltx-cinema-workflows)
- [Run logs](#run-logs-external-interface)
- [Papers referenced](#papers-referenced)

---------------------

## Guidance

Guiders that change how the conditional and unconditional predictions are combined, or what the model is guided against.

---------------------

### EMAG Guider

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/guiders`. A drop-in replacement for CFGGuider. On each step it runs the model a second time with some attention layers swapped for an exponential moving average (EMA) of their earlier outputs. That gives a "hard negative" that is almost right, and the guider pushes the result away from it, which sharpens detail and suppresses small artifacts. On MiniMax H3 it hooks blocks 20, 25, 30 and 35 of the 50-block DiT, self-attention only. <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

Based on [EMAG](https://arxiv.org/abs/2512.17303) (Yadav et al.). The official code is at [drkkgy/EMAG](https://github.com/drkkgy/EMAG). This implementation averages each attention block's output rather than the attention map, and perturbs four fixed layers rather than one adaptive layer.

<img src="docs/diagrams/emag-guider.svg" alt="EMAG Guider wiring diagram" width="100%">

**Example workflow:** [emag-guider.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/emag-guider.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| model, positive, negative | inputs | The model and prompts, exactly as for CFGGuider. | — |
| cfg | 0–100 (7.0) | Ordinary classifier-free guidance strength (w in Eq. 16). | Higher follows the prompt harder, with more contrast and saturation, and burns in at extremes. Lower is looser and softer. At 1.0 the negative prompt has no effect. Distilled LTX-2 and H3 checkpoints usually want 1.0. |
| emag_scale | 0–10 (1.75) | Strength of the push away from the EMA-perturbed prediction (w_e). | Higher gives crisper edges and textures and fewer small artifacts, then oversharpening, halos and flicker. Lower is subtler. With `paper_formula` off, 0 still adds nothing, and 1.75 here equals 2.75 in the paper. With it on, 1.0 means no EMAG effect and the paper's default is 1.5. |
| ema_decay | 0–0.999 (0.9) | How slowly the moving average follows the live attention (higher means longer memory). | Higher makes the negative lag further behind the current step (older, blurrier structure), so the guidance is stronger and coarser. Lower keeps it close to the current step, so the guidance is weaker and finer. The paper uses 0.988. |
| start_percent | 0–1 (1.0) | Where in the schedule EMAG switches on, as the fraction of the run still remaining (1.0 = first step). | Lower starts EMAG later and leaves the early composition steps as plain CFG. **Only takes effect with `fix_schedule` on.** |
| end_percent | 0–1 (0.2) | Where EMAG switches off, as the fraction remaining (0.2 = skip the last 20%). | Higher stops earlier and leaves more of the fine-detail steps as plain CFG (less risk of grain). 0 runs EMAG to the end. **Only takes effect with `fix_schedule` on.** |
| adaptive_layers | on/off (on) | Which blocks get the EMA swap. | On hooks the four mid-depth blocks picked per architecture (H3: 20, 25, 30, 35). Off hooks **every** block, which gives a much stronger and often destructive perturbation. Leave it on. |
| perturb_img_to_text | on/off (on) | Also hook cross-attention on models that have it (SD, LTX-2). | Off gives EMAG-I (self-attention only): gentler, with less effect on prompt adherence. It has no effect on H3, which has no cross-attention. |
| paper_formula | on/off (off) | Eq. 15 as written in the paper: `pert + w_e·(cond − pert)`. | Off keeps the legacy form, which is one unit stronger. On matches the paper and official code, so lower-looking numbers give the same strength. To reproduce an old render with it on, add 1 to its old emag_scale. |
| fix_schedule | on/off (off) | Makes start_percent and end_percent actually work, measured on the sampler's sigma schedule. | Off keeps the legacy behaviour, where EMAG runs on every step and the two percentages are ignored. On applies the window and runs the steps outside it as plain CFG. Multi-step samplers and split-sigma chains are handled. |
| clean_uncond | on/off (off) | Takes the unconditional prediction from a clean pass, gives each branch its own EMA, and skips the uncond pass when cfg is 1. | Off keeps legacy behaviour: the uncond is also perturbed, and on H3 the cond and uncond share one EMA. On follows the paper's Eq. 16. It costs the same 3 model calls per step with CFG and 2 at cfg 1, instead of 3. |
| guidance_mode | combined / segmented (SGG) (combined) | How CFG and EMAG are combined. | **combined** is the behaviour above: CFG and EMAG together on every EMAG step. **segmented (SGG)** follows Weak-to-Strong Segmented Guidance: plain CFG for the first `sgg_switch_percent` of the steps, then EMAG alone against the clean conditional prediction (`v(c) + (w_e − 1)·(v(c) − v_EMA(c))` with `paper_formula` on). CFG is good at pulling the sample onto the prompt at high noise, and the EMA "weak model" refines detail at low noise. It costs 2 model calls per step throughout, against 3 for combined. In segmented mode `start_percent`, `end_percent`, `fix_schedule` and `clean_uncond` are ignored. |
| sgg_switch_percent | 0–1 (0.5) | Segmented mode only: the fraction of steps, from the start, that run as plain CFG before switching to EMAG. | Higher keeps CFG longer: stronger prompt adherence and composition, less EMAG detail. Lower hands over to EMAG sooner: more refined texture and aesthetics, weaker prompt pull. 1.0 is plain CFG, 0.0 is EMAG only. The paper used 0.43 on SD3.5, 0.57 on SD3 and 0.5 on Wan2.1. |

Setting `paper_formula`, `fix_schedule` and `clean_uncond` all on, with `emag_scale` 1.5 and `ema_decay` 0.988, is the closest match to the official release that the hook-based approach allows.

**Segmented mode details.** During the CFG segment the conditional pass still runs with the EMA hooks attached in observe-only mode. They update the moving average without changing the output, so the EMA is already warm when the EMAG segment starts. With `paper_formula` on, `emag_scale` is the paper's w for the weak-model term (SGG used 3.0 for its skip-layer weak model). With it off, the legacy scale is one unit stronger, as above. At `cfg` 1 the CFG segment is a single conditional pass. Based on [SGG](https://arxiv.org/abs/2603.20584) (Wang et al., 2026, [code](https://github.com/851695e35/SGG)), which used skip-layer guidance as the weak model. Using EMAG's EMA attention as the weak model is this pack's substitution.

---------------------

### EMAG + SyncCFG Hybrid Guider

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/guiders`. EMAG combined with Harmony's synchronisation guidance for joint audio-video models (written for LTX-2). Video, audio and a sync term are guided separately. The sync term is projected so it only adds the part that isn't already in the quality guidance, which keeps lip and sound alignment from being traded away for sharpness. <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

Based on [EMAG](https://arxiv.org/abs/2512.17303) and [Harmony](https://arxiv.org/abs/2511.21579).

<img src="docs/diagrams/emasync-guider.svg" alt="EMAG + SyncCFG Hybrid Guider wiring diagram" width="100%">

**Example workflow:** [emasync-guider.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/emasync-guider.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| model, positive, negative | inputs | Model and prompts. | — |
| audio_positive, video_positive | optional inputs | Separate prompts for the audio and video branches. They are only used when `separate_audio_video_cond` is on. | Without them, all three branches use `positive`, so the audio, video and sync terms point the same way and mostly act like one big CFG term. |
| mode | EMAG_ONLY / SYNCCFG_ONLY / HYBRID (HYBRID) | Which guidance runs. | EMAG_ONLY is identical to the EMAG Guider and uses `cfg`. SYNCCFG_ONLY gives alignment-focused guidance with no EMA perturbation (4 model calls per step). HYBRID does both. It is the most expensive mode: 8 model calls per step, or 3 with `clean_uncond`. |
| cfg | 0–100 (7.0) | CFG strength. **Used only in EMAG_ONLY**; the other modes use the three scales below. | As for the EMAG Guider. |
| emag_scale, ema_decay | as EMAG (1.75, 0.9) | EMAG strength and memory, in EMAG_ONLY and HYBRID. | As for the EMAG Guider. In HYBRID it is applied to every branch. |
| sync_scale | 0–20 (3.0) | Strength of the synchronisation term (s_sync). | Higher gives tighter audio-video alignment (lip sync, hits landing on beats), but at high values motion can stiffen. 0 turns sync guidance off. |
| video_scale | 0–20 (3.0) | Guidance strength for the video branch (s_v). | Works like cfg for the picture: higher is sharper and follows the prompt harder, then over-baked. Lower is softer. Keep it below a normal cfg, because the three terms add up. |
| audio_scale | 0–20 (2.0) | Guidance strength for the audio branch (s_a). | Higher gives cleaner, more prompt-faithful audio, then a harsh or metallic sound. Lower is more natural but can turn muddy. |
| start_percent, end_percent | 0–1 (1.0, 0.2) | Window in which the guider runs, as for EMAG. Outside it the guider falls back to plain CFG at `cfg`. | Only takes effect with `fix_schedule` on. |
| adaptive_layers, perturb_img_to_text | on/off (on, on) | As for the EMAG Guider. | As for the EMAG Guider. |
| separate_audio_video_cond | on/off (off) | Use `audio_positive` and `video_positive` for those branches. | On without both inputs connected logs a warning and falls back to shared conditioning. |
| paper_formula, fix_schedule, clean_uncond | on/off (off) | The same three corrections as the EMAG Guider. | With `clean_uncond` on in HYBRID, the uncond is never perturbed, and identical conditionings are evaluated once. With shared prompts that is 3 model calls per step instead of 8. |

---------------------

#### JRR mode (Joint Residual Reweighting)

Set `mode` to **JRR** to replace the three-term SyncCFG split with the four-branch guidance from [Joint Residual Reweighting](https://arxiv.org/abs/2606.25672). Each guided step runs the model four times: null (`negative`), condition A only (`audio_positive`), condition B only (`video_positive`) and both (`positive`). The output is

`v = v_full + g_a·(v_A − v_null) + g_b·(v_B − v_null) + g_i·(v_full − v_A − v_B + v_null)`

The last term is the **joint residual**: what the model does only when A and B are present together. SyncCFG has no such term. Plain CFG is the special case g_a = g_b = g_i = cfg − 1. On LTX-2 and H3, A and B are usually a sound-only and a picture-only version of the prompt, so g_i is a direct "make them agree" knob. On ACE-Step XL and YuE 2 they can be a lyrics-only and a style-only prompt. `separate_audio_video_cond` is not needed in JRR mode, but both optional prompts must be connected.

<img src="docs/diagrams/emasync-jrr.svg" alt="EMAG + SyncCFG Hybrid Guider in JRR mode wiring diagram" width="100%">

**Example workflow:** [emasync-jrr.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/emasync-jrr.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| audio_positive, video_positive | inputs (required in JRR) | Condition A only and condition B only. | Without both, JRR logs a warning and falls back to plain CFG at `cfg`. |
| jrr_g_a | −5–20 (2.0) | Weight of A's main effect. | Higher pushes the result further toward what A alone describes (for LTX-2: the sound). 0 drops A's own pull and keeps only the joint term. |
| jrr_g_b | −5–20 (2.0) | Weight of B's main effect. | As g_a, for B (for LTX-2: the picture). |
| jrr_g_i | −5–20 (3.0) | Weight of the joint residual. | Higher strengthens what only appears when A and B are combined, which on audio-video models means tighter sync between sound and picture. Too high exaggerates and can wobble. Set it equal to g_a and g_b to get plain CFG back. The paper's TTS setting was g_a 2, g_b 3, g_i 4.5. |
| jrr_steps_fraction | 0–1 (1.0) | Fraction of the steps, from the start, that use the four-branch guidance. After that the step is plain CFG at `cfg`. | Lower is cheaper. The paper found 0.25 keeps nearly all the gain at about a fifth of the extra cost, because the joint residual matters mostly while layout and timing are forming. |
| jrr_emag | on/off (off) | Also apply EMAG to the full branch, with `emag_scale`. | On adds one perturbed model call per guided step for EMAG's detail sharpening on top. |

JRR costs 4 model calls per guided step (5 with `jrr_emag`). On H3 the branches run one after another because H3 only accepts batch 1.

**Fixes in this release (EMAG and EMASync).** Two older bugs turned up while testing JRR. Both are fixed and neither changes results that used to work:
- With `separate_audio_video_cond` on, the separate audio and video prompts were passed to the model without ComfyUI's preprocessing, which raised a TypeError on some models. They now go through the normal conditioning path.
- On MiniMax H3, HYBRID mode with shared prompts crashed with "batch size 1", because cond and uncond were batched together. Both guiders now evaluate each conditioning separately on H3.

---------------------

### TrajCFG Guider

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/guiders`. A drop-in replacement for CFGGuider that gives every latent site its own CFG scale. Each site is one channel vector of the latent: one position in one frame for video, one time step for audio. At each step it compares the guided velocity from the last two steps at every site. Where the direction kept turning, the sampler is still revising that region, so the site gets more guidance. Where the direction is steady, it gets less. No extra model calls: it reuses the cond and uncond predictions CFG already makes. <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

Based on [TrajCFG](https://arxiv.org/abs/2610.14153) (Liu et al., Kling team, 2026). The official code is at [jyliu-98/TrajCFG](https://github.com/jyliu-98/TrajCFG). Following the official LTX-2.3 script, video and audio keep separate histories in AV latents (LTX-2, H3).

<img src="docs/diagrams/trajcfg-guider.svg" alt="TrajCFG Guider wiring diagram" width="100%">

**Example workflow:** [trajcfg-guider.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/trajcfg-guider.json)

| Parameter | Range (default) | What it controls | Raising / lowering |
|---|---|---|---|
| model, positive, negative | inputs | As for CFGGuider. | — |
| cfg | 0–100 (5.0) | Base scale (s_base). Used on the first two steps, which seed the velocity history, and on any step before `start_step`. | As for ordinary CFG. Set it near the middle of `min_scale`–`max_scale` so the opening steps match what follows. |
| min_scale | 0–100 (4.0) | Scale for sites whose velocity direction is steady (s_min). | Lower lets settled regions (often background) run with less guidance: more natural texture and less saturation there, but looser prompt following. Raising it toward `max_scale` makes the node behave more like plain CFG. |
| max_scale | 0–100 (9.0) | Scale for sites whose direction is still turning (s_max). | Higher pushes harder where the sample is unsettled (usually moving subjects, hands, faces): better adherence and structure there, then burn-in and oversaturated patches. Lower is gentler. With `min_scale` = `max_scale` = `cfg` the node is exactly CFG. |
| rho_lo | −1–0.999 (0.90) | Cosine similarity at which a site reaches `max_scale`. Between 1 and this value the scale rises linearly. | Higher (0.95) makes small direction changes reach full scale, so more of the frame gets strong guidance. Lower (0.8) reserves `max_scale` for sites that really swing. The paper used 0.90 on LTX-2.3 and Wan2.2-14B, and 0.95 on most other models. |
| stride2_weight | 0–1 (0.2) | Weight of the longer-span feedback, which compares the velocity two steps back after normalising for the interval. | Higher smooths the scale map over time and reacts more slowly. 0 uses adjacent-step feedback only. The paper's 0.2 beat both extremes in its ablation. |
| start_step | 2–1000 (2) | First step that uses the adaptive scales. | Raise it to keep more of the opening composition steps on plain `cfg`. |
| log_every | 0–1000 (1) | Prints the mean, min and max scale per modality every N steps. | Logging only. 0 is quiet. |

Settings from the paper (cfg / min / max / rho_lo): LTX-2.3 5.0 / 4.0 / 9.0 / 0.90 at 30 steps · Ovi 3.5 / 3.5 / 10.0 / 0.95 · Wan2.2-14B T2V 3.5 / 1.0 / 10.0 / 0.90 · Qwen-Image 5.0 / 4.0 / 9.0 / 0.95. The official LTX-2.3 script guides only the first stage and runs the upscaled second stage without guidance. History is recorded once per sampler step, so Heun-type and RF-Solver-2 samplers get the same feedback as Euler. Post-CFG model patches such as CFGZeroStar and PAG still run after the token-wise mix. Patches that replace the CFG formula itself (`sampler_cfg_function`, for example RescaleCFG) are bypassed, because the token-wise mix takes their place.

---------------------

### MotionCFG Guider

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/guiders`. Makes motion bigger and more decisive. For the first part of the schedule it guides away from a copy of the positive prompt whose motion words ("jumps", "spins", "pours") have had noise added to their embeddings. That negative is identical to the prompt except that the action is blurred, so the push sharpens exactly the motion. The rest of the run is ordinary CFG. Same cost as CFG: 2 model calls per step. <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

Based on [MotionCFG](https://arxiv.org/abs/2603.14073) (Kim, Um and Ye, NeurIPS 2026). The paper's code is not released yet. The noise is added to the final text embeddings the DiT attends to, which is the paper's choice. On LTX-2 that is after the embeddings connector, on H3 after the token refiner, and on Wan, SD3 and Flux the T5 states.

<img src="docs/diagrams/motioncfg-guider.svg" alt="MotionCFG Guider wiring diagram" width="100%">

**Example workflow:** [motioncfg-guider.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/motioncfg-guider.json)

**MotionCFG Text Encode** (`ZLD/conditioning`) replaces CLIPTextEncode for the positive prompt. It tokenises the prompt with the real tokenizer, finds the token rows of the motion words, and stores them on the conditioning. The `motion_tokens` output says which words and how many rows were found.

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| clip, text | inputs | Text encoder and the positive prompt, as for CLIPTextEncode. | — |
| motion_words | text ("") | Comma-separated action words to sharpen. A stem also matches its forms: `jump` finds "jumps" and "jumping". | Name the actions you want to see more of. Words that are not actions (nouns, colours) also work, and the paper notes this can sharpen other attributes such as object count. |
| auto_detect | on/off (on) | When `motion_words` is empty, picks words from a built-in list of common action verbs and from -ing words. | A rough stand-in for the paper's LLM step: it can miss unusual verbs and catch nouns ending in -ing. Off with no words gives plain CFG. |

**MotionCFG Guider** parameters:

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| model, positive, negative | inputs | `positive` must come from MotionCFG Text Encode. `negative` is a normal negative prompt, used after the motion window. | Without motion rows the guider warns once and runs plain CFG. |
| cfg | 0–100 (5.0) | Ordinary CFG scale for the steps after the motion window (w_std). | As for ordinary CFG. |
| motion_scale | 0–30 (6.0) | Strength of the push away from the motion-noised prompt (w in Eq. 4, anchored on the positive). | Higher gives larger, faster and more committed motion. Too high gives jerky or exaggerated movement and can bend shapes. 0 turns the node into plain CFG. The paper used 6.0. |
| motion_ratio | 0–1 (0.15) | Fraction of the steps, from the start, that use motion guidance (τ). | Motion layout is set in the earliest steps, which is why the window is short. Higher (0.3+) adds more energy but the paper saw artifacts when it ran too long. Lower is subtler. The paper used 0.1–0.2. |
| noise_sigma | 0–5 (0.3) | Size of the noise added to the motion-word embeddings (σ_c). | Higher blurs the action more, so the negative is weaker and the push is stronger and coarser. Lower is a finer, gentler push. The paper used 0.1–0.5. |
| noise_mode | relative / absolute (relative) | relative: `noise_sigma` times the RMS of the selected embeddings. absolute: `noise_sigma` as is. | Keep relative on LTX-2 (Gemma) and H3 (Qwen), whose embedding scales differ from T5. absolute matches the paper's units on T5 models (Wan, CogVideoX). |
| token_rows | text ("") | Extra embedding row indices to perturb, for example `12, 13`. | For manual control when word matching misses something. |
| seed_offset | 0+ (0) | Changes the perturbation noise without changing the sampler seed. | A different offset gives a slightly different motion take on the same seed. |

The noise is drawn fresh each step from the sampler seed, so renders are reproducible. H3 runs at batch 1, so there the guider makes its two passes one after the other. On LTX-2 they are batched.

---------------------

### Intermediate-Layer Text Encode + Guidance Guider

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/conditioning` and `ZLD/sampling/guiders`. The final layer of an LLM text encoder sometimes drops concepts that an early layer still carries (a second object, a count, a colour). [Intermediate-layer guidance](https://arxiv.org/abs/2606.30262) adds the output of an early encoder block, passed through the encoder's final norm, to the normal prompt embedding for the early steps, then switches back to the plain prompt once the layout has formed. **Intermediate-Layer Text Encode** produces both conditionings. **Intermediate-Layer Guidance Guider** decides when to switch. <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

<img src="docs/diagrams/intermediate-layer-guidance.svg" alt="Intermediate-Layer Guidance wiring diagram" width="100%">

**Example workflow:** [intermediate-layer-guidance.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/intermediate-layer-guidance.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| text | text | The prompt. | — |
| layer | 1–128 (1) | Encoder block whose output is mixed in. | The paper's choice is block 1. Later blocks are closer to the final layer and change less. |
| strength | 0–2 (0.2) | λ, how much of that block's output is added. | Higher recovers more dropped concepts and drifts further from the prompt's style. Useful range 0.1–0.5. |
| switch_mode | adaptive / fixed (adaptive) | adaptive switches to the plain prompt at t*, the first step where the change in x0 stops growing (the paper's rule). fixed switches at `max_fraction`. | — |
| max_fraction | 0–1 (0.5) | Switch by this fraction of the steps at the latest. | — |
| min_steps | 0–100 (2) | Earliest step the adaptive switch may happen. | — |

Works with encoders whose conditioning is a single layer's output (Qwen-Image 2.1, MOSS, H3, ACE-Step XL, YuE 2). It is **not** defined for LTX-2, whose conditioning is built from many Gemma layers at once; the node stops with a clear error there.

---------------------

### SoftPAG Guider (HeadHunter)

<!--zld-tags--><img alt="node v1.0.1" src="https://img.shields.io/badge/node%20version-1.0.1-57606a?style=flat-square"><details><summary>Update history</summary><ul><li><b>1.0.1</b> (2026-12-24): The perturbation was silently skipped on Wan models; fixed.</li></ul></details><!--/zld-tags-->

`ZLD/sampling/guiders`. Perturbed-attention guidance per attention head, after [HeadHunter / SoftPAG](https://arxiv.org/abs/2506.10978). A third prediction is made with the chosen heads' self-attention pushed toward the identity map, and the guidance moves away from it: pred = u + cfg (c − u) + pag (c − c_perturbed). SoftPAG sets how far each head is pushed: A' = (1 − u) A + u I. Different heads control different things (structure, lighting, texture, style), which is why choosing heads beats perturbing whole layers. <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

<img src="docs/diagrams/softpag-guider.svg" alt="SoftPAG Guider wiring diagram" width="100%">

**Example workflow:** [softpag-guider.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/softpag-guider.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| cfg | 0–100 (3.0) | Ordinary CFG. | — |
| heads | text ("8-12") | Which heads are perturbed: `layer:head` pairs (`11:15, 1:10`), whole layers (`7`, `8-12`) or `all`. | Use HeadHunter Search to find a list for your model; the paper publishes none for current models. |
| softness | 0–1 (0.5) | u, how far attention moves toward the identity. | 1.0 is full PAG. The paper uses 0.25 for search and 0.5 to remove artefacts. |
| pag_scale | 0–20 (3.0) | Weight of (c − c_perturbed). | 0 is plain CFG (2 calls). Paper: CFG 3 + HeadHunter 3. |
| start_percent, end_percent | 0–1 (0.0, 1.0) | Steps with the perturbed pass. | Outside the window it costs nothing extra. |

3 model calls per step in the window. Works on every model in the pack, including ACE-Step XL and YuE 2 (through the attention bridge described in the notes).

---------------------

### HeadHunter Search

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/utils`. Finds heads for SoftPAG. Following the paper's greedy search, it tries perturbing each candidate head (with the heads already chosen), runs a few short generations, scores them, and adds the best `top_k` heads per round. The result is a heads string to paste into SoftPAG Guider, plus a log of the scores. <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

<img src="docs/diagrams/headhunter-search.svg" alt="HeadHunter Search wiring diagram" width="100%">

**Example workflow:** [headhunter-search.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/headhunter-search.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| latent | input | Empty latent at a small size. | Smaller is faster; the search runs many generations. |
| scorer | (latent detail) | How each try is scored. | **clip vision reference** with a reference image finds style heads, as the paper's style search does. |
| layers | text (auto) | Layers searched. | auto = the middle-late layers. |
| heads_per_layer | 0–64 (4) | Random subset of heads tried per layer (0 = all). | The paper searched all heads of SD3 in about 3 GPU-hours. |
| seeds | 1–32 (2) | Generations averaged per candidate head. | Paper: 20. More is steadier and slower. |
| steps | 2–50 (8) | Steps per generation. | — |
| cfg, pag_scale, softness | (1.0, 3.0, 1.0) | Guidance during the search. | The paper searches with PAG alone. |
| top_k | 1–64 (4) | Heads added per round. | Paper: 24 for general quality, 3 for a style. |
| rounds | 1–10 (1) | Greedy rounds. | Paper: 1 for quality, 5 for style. |

Cost is roughly layers × heads_per_layer × seeds × rounds short generations, so start small.

---------------------

### ERG Text Encode / Entropy Rectifying Guider (ERG)

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/guiders` and `ZLD/conditioning`. [Entropy Rectifying Guidance](https://arxiv.org/abs/2504.13987) replaces the negative prompt with a "weak" version of the positive prediction: the same prompt with flattened (high-entropy) attention in some of the model's blocks, made by multiplying the attention logits by a small temperature τ. The output is weak + w (c − weak). ERG Text Encode makes the optional C-ERG input: the positive prompt encoded with flattened attention inside the text encoder. <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

<img src="docs/diagrams/erg-guider.svg" alt="ERG Guider wiring diagram" width="100%">

**Example workflow:** [erg-guider.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/erg-guider.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| scale | 0–30 (3.0) | w in weak + w (c − weak). Replaces CFG. | Paper: 3 or 5. |
| attention_temperature | 0–1 (0.01) | τ, the factor on the weak branch's attention logits. | Smaller flattens attention more and makes the weak branch weaker. 1.0 makes weak = c (no guidance). |
| blocks | text (auto) | Blocks with the temperature. | Paper: SD3 blocks 6–8 of 24. auto = the middle-late blocks. |
| kappa | 0–1 (0.2) | The temperature only applies once σ < 1 − κ. | Paper: 0.2. Higher leaves more early steps unguided. |
| weak_positive | optional CONDITIONING | From ERG Text Encode. Default: the positive itself. | — |
| ERG Text Encode: temperature | 0.001–1 (0.1) | τ_c for the text encoder's attention. | Paper: 0.1 on CLIP encoders, 0.01 on T5/Llama. |
| ERG Text Encode: skip_layers | 0–128 (1) | First text-encoder layers left unchanged. | — |

2 model calls per step and no negative prompt. ERG Text Encode patches the attention of the LLM and T5/CLIP text encoders in ComfyUI (Qwen3, Qwen3.5, Qwen3-VL, Gemma, Llama, T5, CLIP).

---------------------

### Mixture of Guidance (AudioMoG)

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/guiders`. Mixes CFG with autoguidance, after [AudioMoG](https://arxiv.org/abs/2509.23727). Autoguidance uses a weaker model's prediction as the thing to guide away from. **HG** (hierarchical) builds a conditional and an unconditional autoguidance result and runs CFG between them: cag = bc + w1 (gc − bc), ucag = bu + w2 (gu − bu), pred = ucag + w3 (cag − ucag). **PG** (parallel) adds one autoguidance term to CFG: pred = gu + w1 (gc − gu) + w2 (gc − bc). <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

<img src="docs/diagrams/mixture-of-guidance.svg" alt="Mixture of Guidance wiring diagram" width="100%">

**Example workflow:** [mixture-of-guidance.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/mixture-of-guidance.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| mode | HG (4 passes) / PG (3 passes) (HG) | Which mixture. | HG was best in the paper; PG is one call cheaper. |
| w1 | 0–30 (4.0) | HG: conditional autoguidance. PG: CFG weight. | Paper: HG 4.0 (text-to-audio), 1.6 (music); PG 4.6. |
| w2 | 0–30 (3.3) | HG: unconditional autoguidance. PG: autoguidance weight. | Paper: HG 3.3, PG 0.2. |
| w3 | 0–30 (1.2) | HG only: CFG between the two. | Paper: 1.2. |
| weak_model | optional MODEL | The weak model: an earlier checkpoint (the paper), the base without your LoRA, or a lower-precision copy. | With the main model connected here, HG equals CFG at w3. |
| self_weak_heads, self_weak_softness | (auto-middle, 0.5) | Without weak_model: the weak model is this model with SoftPAG on these layers. | A ZLD stand-in, not in the paper. |
| start_percent, end_percent | 0–1 (0.0, 1.0, optional) | Steps that use the mixture, as fractions of the steps (0 = first step, both ends included). | Outside the window the guider runs plain CFG and skips the weak model's 1–2 extra calls per step. The defaults keep every step, as before. Ignored inside a [Ranged Guider](#ranged-guider). |
| outside_cfg | −1–100 (−1, optional) | CFG used outside the window. | −1 uses what the mixture reduces to when the weak prediction equals the strong one: w3 in HG mode, w1 in PG mode, so the switch is smooth. |

The paper halves the number of steps to keep the cost equal to CFG.

---------------------

### ZeResFDG Guider (CADE 2.5)

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/guiders`. Frequency-decoupled guidance for flow models, after [CADE 2.5 / ZeResFDG](https://arxiv.org/abs/2510.12954). The guidance (c − u) is split into low and high spatial frequencies with a small Gaussian blur and the two parts get different weights. An EMA of the high-frequency share switches between a CFG-Zero style mode (low share) and a rescaled mode (high share), and a quantile clamp (QSilk) trims extreme values. Everything is done on the velocity, per stream for audio-video latents, with a 1-D blur on audio. <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

<img src="docs/diagrams/zeresfdg-guider.svg" alt="ZeResFDG Guider wiring diagram" width="100%">

**Example workflow:** [zeresfdg-guider.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/zeresfdg-guider.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| cfg | 0–100 (4.0) | Guidance scale. | — |
| mode | auto (spectral EMA) / CFGZeroFD / RescaleFDG (auto) | Fixed mode or the EMA switch. | — |
| lam_low, lam_high | 0–3 (0.6, 1.3) | Weights of the low and high-frequency guidance. | Lower lam_low reduces over-saturation and colour shift; higher lam_high adds detail. Both 1.0 is plain frequency-blind guidance. |
| rescale | 0–1 (0.7) | Rescaled mode: blend toward the conditional prediction's standard deviation. | 0 turns the rescale off. |
| blur_sigma | 0.1–5 (1.0) | Width of the low/high split, in latent pixels. | — |
| ema_beta | 0–1 (0.8) | EMA of the high-frequency share. | — |
| switch_up, switch_down | 0–1 (0.6, 0.45) | Thresholds of the switch. | — |
| quantile_clamp | 0–0.1 (0.001) | Clamp the prediction to its [q, 1 − q] quantiles. | 0 turns it off. |

RescaleFDG with both weights 1.0, rescale 0 and no clamp equals CFG.

---------------------

### VMG Calibrate / Load CFG Schedule / CFG Guider (Variance-Matched)

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/guiders`. Picks the CFG scale from data instead of by hand, after [Guidance as Variance Matching](https://arxiv.org/abs/2611.34801). The paper shows that, at the scales used in practice, guidance makes the posterior-mean prediction worse but restores its variance: the model's x0 predictions have less variance than real data, and the right scale is the one that gives the guided prediction the data's variance. That is a quadratic in w with a closed-form root. Without tuning it recovered the hand-picked scales of eleven models, and per noise level it gave a schedule users preferred to hand-made ones on SD3.5-Medium. <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

**VMG Calibrate** takes a batch of VAE-encoded **real** images (or videos) at your generation resolution, and the sigma schedule you sample with. At each noise level it noises the images, gets the conditional and unconditional x0 predictions D1 and D0, and solves a·w² − 2b·w + c = 0 with a = Var[D1 − D0], b = Var[D0] − Cov(D0, D1), c = Var[D0] − Var[x0] (Algorithm 1). It returns the per-level schedule, the single constant scale (Eq. 21, from the level-averaged coefficients) and a text report. In ComfyUI terms the w it finds is the `cfg` value. With `save_name` set, the fit goes to `output/zld_vmg/<name>.json`, and **Load CFG Schedule** reads it back later, so calibration runs once per model, resolution and schedule.

**CFG Guider (Variance-Matched)** is a CFG guider whose scale follows the schedule at every step. To use the fitted scale with another guider (EMAG, EMASync, TrajCFG, MotionCFG and so on), use **Apply CFG Schedule to Guider** instead (next).

<img src="docs/diagrams/vmg-calibrate.svg" alt="VMG Calibrate wiring diagram" width="100%">

**Example workflow:** [vmg-calibrate.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/vmg-calibrate.json)

<img src="docs/diagrams/vmg-guider.svg" alt="CFG Guider (Variance-Matched) wiring diagram" width="100%">

**Example workflow:** [vmg-guider.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/vmg-guider.json)

VMG Calibrate:

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| model, positive, negative | | The model and the two branches you will sample with. | — |
| latent | LATENT | Calibration set: encoded real images or clips. | Paper: 256 photos give the constant within ±0.06 on SD3.5-M. 16–32 is a rough first fit. |
| sigmas | SIGMAS | The sampling schedule (same scheduler, steps and shift). | w is fitted at each of its levels. |
| seed | int (0) | Calibration noise seed. | — |
| noise_draws | 1–16 (1) | Noise draws per image per level. | More steadies a fit from few images. |
| batch_size | 1–64 (4) | Images per model call. | Forced to 1 on MiniMax H3 and when captions are used. |
| max_examples | 0–100000 (0) | Use only the first N images. 0 = all. | — |
| save_name | text (empty) | Save the fit for Load CFG Schedule. | Empty = not saved. |
| clip, captions | optional | One caption per line, in batch order, encoded with `clip`. | The paper conditions each image on its own caption, which is better than one shared prompt. |
| log_tag | text (empty, optional) | If set, each run appends a JSON summary of this node's own numbers (VMG Calibrate only: the fitted cfg per level) to `output/zld_runs/<tag>.jsonl` for the comfy-compare runner ([run-log interface](RUNLOG.md)). | Empty = console only. |

CFG Guider (Variance-Matched) and Apply CFG Schedule to Guider share these options:

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| schedule | ZLD_CFG_SCHEDULE | From VMG Calibrate or Load CFG Schedule. | — |
| mode | schedule / constant (schedule) | Per-level w(σ), interpolated in log σ, or the single constant. | constant lands near each model's published cfg in the paper; schedule is the paper's tuning-free schedule. |
| multiplier | 0–5 (1.0) | Scales the fitted value. | Below 1 trades prompt strength for variety (FID-optimal scales were about 0.4× on SD3.5-M). |
| cfg_min, cfg_max | 0–100 (1.0, 15.0) | Clamp on the fitted value. | Guards against levels with no real root or a very large one. |

The report lists w per noise level and marks levels with no real root (`[*]`, where b/a is used). It warns when the constant is outside 0–30 or any level is outside 0–50; that means the fit is unreliable (too few images, images that don't match the prompt, or a different resolution). The paper also predicts negative scales can work; the report shows the negative root for reference, but the guider only uses the positive one.

---------------------

### Apply CFG Schedule to Guider

<!--zld-tags--><img alt="ZLD original" src="https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/guiders`. Puts a VMG schedule on any CFG-based guider. It returns a copy of the guider whose `cfg` is replaced at every model call by the schedule's value at that σ, so the guider's own method (EMAG's perturbation, TrajCFG's direction and so on) runs unchanged on top of the fitted scale. With a flat schedule the output equals the guider at that cfg exactly. Options as in the table above. <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

<img src="docs/diagrams/apply-cfg-schedule.svg" alt="Apply CFG Schedule to Guider wiring diagram" width="100%">

**Example workflow:** [apply-cfg-schedule.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/apply-cfg-schedule.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| guider | GUIDER | Any CFG-based guider (EMAG, EMASync, TrajCFG, MotionCFG, plain CFG and so on). | Its own cfg value is replaced at every model call; everything else it does runs unchanged. |
| schedule | ZLD_CFG_SCHEDULE | From VMG Calibrate or Load CFG Schedule. | — |
| mode | schedule / constant (schedule) | Per-level w(σ), interpolated in log σ, or the single constant. | constant is one value for the whole run. |
| multiplier | 0–5 (1.0) | Scales the fitted value. | Below 1 trades prompt strength for variety. |
| cfg_min, cfg_max | 0–100 (1.0, 15.0) | Clamp on the fitted value. | Guards against levels with no real root or a very large one. |

---------------------

### Late Activation Guider

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/guiders`. Runs the **base** model for the first, high-noise steps and the **tuned** model (an RL-tuned checkpoint, or the base with a LoRA) after, after [Late Activation](https://arxiv.org/abs/2612.02142). RL tuning makes images score higher but collapses their variety, and the paper traces most of that collapse to the first few steps, where layout is decided. Letting the base model decide the layout keeps its variety while the tuned model still sets most of the look: on SD3.5-M with 40 steps, switching at t = 0.96 (the first 5 steps on base) kept 96% of the reward gain with 25% more diversity. The same works for style LoRAs that flatten composition. <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

<img src="docs/diagrams/late-activation-guider.svg" alt="Late Activation Guider wiring diagram" width="100%">

**Example workflow:** [late-activation-guider.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/late-activation-guider.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| model_tuned | MODEL | The tuned model, or LoraLoader's output. | — |
| model_base | MODEL | The same model without tuning / LoRA. | Must share the latent space. |
| positive, negative | CONDITIONING | Prompt for both models. | — |
| cfg | 0–100 (4.0) | CFG for the tuned model's steps. | — |
| cfg_base | −1–100 (−1) | CFG for the base model's steps. | −1 = same as cfg. |
| tau | 0–1 (0.96) | Noise level where the tuned model takes over (σ on flow models; timestep fraction otherwise). | Lower hands more steps to the base: more variety and the base's layout, less of the tuning. Paper: 0.85 keeps the base layout but only about 21% of the reward gain. 1.0 = tuned model throughout. |
| ramp | 0–0.5 (0.0) | Blend width above tau: the tuned weight rises from 0 at tau + ramp to 1 at tau. | 0 is the paper's hard switch. Steps inside the ramp run both models. |
| positive_base, negative_base | optional | Different prompts for the base model (for example without the LoRA trigger word). | Default: positive / negative. |

The console says how many steps run on each model. When base and tuned share weights (a LoRA on the same checkpoint), switching patches the weights in and out; blended ramp steps do that twice per step, and the guider warns about it.

---------------------

### Ranged Guider

<!--zld-tags--><img alt="ZLD original" src="https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

The Ranged Guider needs a ComfyUI build with growing inputs (Autogrow, late 2025 or newer); on older builds the rest of the pack still loads and the console says the Ranged Guider was skipped. <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

`ZLD/sampling/guiders`. Hands each part of the run to a different guider: for example EMAG for the structure steps, SoftPAG in the middle and a low-CFG guider for the last steps. Connect a guider to `guider_1` and a `guider_2` input appears under it; every connected guider adds the next input, up to 100. Disconnecting one closes the gap and the guiders below move up (this is ComfyUI's own growing-input mechanism, the one the MiniMax H3 Reference to Video node uses for its images). The node outputs one GUIDER for SamplerCustomAdvanced.

The node draws the run as a graph: the sigma curve, the step numbers along the bottom, and one semi-transparent, automatically coloured region per connected guider. Connect the SIGMAS you sample with to `sigmas` and press **Pull sigmas**: the node runs only the scheduler branch (through a small Sigmas Preview step) and draws its real values; the rest of the graph does not run, and nothing is sampled. Without a pull the graph shows 20 even steps. Drag a guider's bar in its lane under the graph: the ends resize it, the middle moves it, and dragging in an empty part of a lane draws a new range. **Snap** makes the ends land on steps; **Even split** gives every guider an equal, consecutive share. A thin strip under the axis shows which guider each step will actually use. Ranges follow the wire, so moving guiders around keeps each guider's range.

<img src="docs/images/ranged-guider-ui.png" alt="Ranged Guider node with three guiders and the sigma graph" width="480">

<img src="docs/diagrams/ranged-guider.svg" alt="Ranged Guider wiring diagram" width="100%">

**Example workflow:** [ranged-guider.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/ranged-guider.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| guider_1 … guider_100 | GUIDER | The guiders. A new input appears below the last connected one. | All of them must use models with the same latent space (the first guider's model handles previews). |
| sigmas | optional SIGMAS | Used only by **Pull sigmas** to draw the graph. | The sampler's own sigmas are used at run time, so a different step count later still works: ranges are stored as fractions of the run. |
| graph (ranges) | one range per guider (even split) | Which steps each guider owns. | See the rules below. |
| Snap | on/off (on) | Range ends land on step boundaries. | Off allows ends between steps; the rules below then decide. |

**Which guider gets a step.** Step k covers the stretch between sigma point k and k + 1 on the graph. A step that one or more ranges cover completely goes to the narrowest of them, so a short range drawn inside a long one overrides it there. Otherwise the step goes to the range that covers most of it; on a tie the larger range wins, then the range whose middle is closer, then the lower guider number. A step no range touches goes to the nearest range (the larger one on a tie). With more guiders than steps, some guiders get no step; the console lists them.

**How it runs.** Consecutive steps with the same owner form a segment, and each segment runs through its own guider's normal sampling, chained the way ComfyUI chains split-sigma samplers (the next segment continues from the previous output with no new noise). Every guider therefore sets up its own model, prompts and hooks. Two consequences: samplers that keep history between steps (dpmpp_2m, ab2 and similar) restart it at each segment boundary, and with a denoise mask each segment keeps the masked-out area as it was at that segment's start. Inside a segment the guider sees the whole run's schedule, so anything that depends on "step k of n" behaves as in a single run.

**Guiders inside ignore their own time controls.** The Ranged Guider decides when each guider runs, so these on/off windows are switched off (treated as always on) for guiders connected to it: EMAG and EMASync start_percent / end_percent, TrajCFG start_step, MotionCFG motion_ratio, Delta Sampling start / end, Syncphony start / end, SoftPAG start / end, ERG kappa, Interaction Sync steps_fraction, Stylus start / end / ramp and Mixture of Guidance start / end. Settings that switch between two behaviours rather than on and off are kept: EMAG's sgg_switch_percent, EMASync's jrr_steps_fraction, CounterFlow's switch_percent, Selective CFG's and HDD's switch_sigma, Late Activation's tau and VMG schedules. Stylus must own the first steps (see [Stylus](#stylus-style-guider)).

---------------------

### Native Anchor Guider (REG)

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/guiders`. For pictures larger than the model was trained for, where subjects repeat and layouts warp. After [REG](https://arxiv.org/abs/2612.42348): at such sizes the fine detail of the model's prediction stays good, but the coarse part goes wrong. So the coarse part comes from the same noisy latent shrunk to the trained size, and only the finer bands come from the full size. The shrunken latent is a valid step of its own, because averaging also lowers the noise by a known amount. <!--zld-tags-->Added in pack 1.7.0.<!--/zld-tags-->

The extra passes are small; the paper measured 4 to 14% more time. The authors use it together with a position scaling patch such as DyPE. Put that in front of this node. The paper tests it with classifier-free guidance; at `cfg` 1 only the anchoring is left, which it doesn't test. Below 1.5 times the trained size nothing changes. Tested on tiny random models, not yet on real checkpoints.

<img src="docs/diagrams/native-anchor-guider.svg" alt="Native Anchor Guider (REG) wiring diagram" width="100%">

**Example workflow:** [native-anchor-guider.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/native-anchor-guider.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| model | MODEL | A flow-matching picture or video model without a sound track (Flux, Qwen-Image, Krea 2, Wan, ...). The authors combine this with a position scaling patch such as DyPE; that goes in front. | — |
| positive | CONDITIONING | Positive prompt. | — |
| cfg | 0–30 (3.5) | Guidance of the layout, taken from the pass at the trained size. Use the model's usual value. | — |
| native_size | 128–8192 (1024) | The picture size the model was trained at (its square side). The extra passes run near this size. | Nothing changes until the picture is at least 1.5 times larger. |
| detail_gain | 0–10 (3) | Extra guidance for the bands finer than the layout, times cfg. | Higher = crisper and more contrast, then halos. 1 = the same guidance everywhere. |
| start_percent | 0–1 (0) | Where in the run the anchor begins. | — |
| end_percent | 0–1 (1) | Where it ends; plain cfg is used after it. | 0.5 saves time and keeps most of the layout help. |
| negative | CONDITIONING, optional | Leave empty on guidance-distilled models and set cfg to 1. | — |
| **outputs** | GUIDER | For SamplerCustomAdvanced. | — |

---------------------

### InL: guidance from one trained layer

`ZLD/model_patches`, `ZLD/utils`. For FLUX.2 [klein] base. [InL](https://arxiv.org/abs/2612.44509) ([code](https://github.com/bc-li/InL)) gives the model its own deep features from the step before as an extra input, through one small trained layer. The paper gets close to guided quality at `cfg` 1, which is half the cost.

**You need a trained layer first.** The authors published their code but no weights, so InL Train is included. They trained for 6,000 steps with 64 pictures each on four H100 GPUs. On one card, expect to train smaller and to get less. Tested on tiny random models, not yet on real checkpoints.

<img src="docs/diagrams/inl.svg" alt="InL: guidance from one trained layer wiring diagram" width="100%">

**Example workflow:** [inl.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/inl.json)

---------------------

#### InL Apply

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

Reads layers from InL Train and checkpoints in the authors' own format. Sample at `cfg` 1. The first step runs as usual, because there are no earlier features yet. <!--zld-tags-->Added in pack 1.7.0.<!--/zld-tags-->

**Example workflow:** [inl.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/inl.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| model | MODEL | The FLUX.2 Klein base model the layer was trained on. Sample at cfg 1. | — |
| layer | file in models/inl | A file in models/inl, from InL Train or in the authors' format. | — |
| alpha | 0–2 (0.5) | Strength of the fed-back features. | The paper uses 0.35 on photographs, 0.5 at 16 steps or fewer, 0.65 for following complex prompts. 0 = the plain model. |
| start_percent | 0–1 (0) | Where in the run the layer begins. The first step has nothing to feed back yet. | — |
| end_percent | 0–1 (1) | Where it ends. | — |
| **outputs** | MODEL | The patched model. | — |

---------------------

#### InL Train

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

Follows the authors' training script: two helper connections deeper in the model make learning easier and are thrown away at the end. Use pictures of the kind you want to make, at about 512 pixels. <!--zld-tags-->Added in pack 1.7.0.<!--/zld-tags-->

**Example workflow:** [inl.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/inl.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| model | MODEL | FLUX.2 Klein base, 4B or 9B. It is not changed. | — |
| latents | LATENT | The training pictures, encoded with the model's VAE. A batch, or a list from a folder loader when sizes differ. | — |
| positive | CONDITIONING | One caption per picture, or one for all. | — |
| name | text (my_inl) | File name in models/inl. | — |
| steps | 1–1000000 (6000) | Training steps. The authors ran 6,000 with 64 pictures each; expect less from fewer pictures. | — |
| accumulate | 1–256 (4) | Pictures per step. | Higher = steadier learning, proportionally slower. |
| learning_rate | 1e-06–0.1 (0.0003) | The authors' value. | Lower it if the loss rises. |
| seed | 0–2^64 (0) | Order of the pictures, noise and times. | — |
| save_memory | on / off (on) | Recompute blocks in the backward pass: much less memory, about a third slower. | — |
| **outputs** | report | File name, loss and time. | — |

---------------------

## Samplers and solvers

Samplers, solvers and SAMPLER wrappers. They work with any guider unless noted.

---------------------

### SA-RF-Solver Sampler

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/solvers`. A stochastic sampler for rectified-flow models (LTX-2, H3, Flux, SD3, Wan). Each step predicts the clean image, then re-noises it with a mix of the predicted noise and fresh noise (DDIM-η for flow models). Use it as the `sampler` input of SamplerCustomAdvanced. <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

<img src="docs/diagrams/sa-rf-solver.svg" alt="SA-RF-Solver Sampler wiring diagram" width="100%">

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

<img src="docs/diagrams/rf-solver.svg" alt="RF-Solver Sampler wiring diagram" width="100%">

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

<img src="docs/diagrams/temperature-sampler.svg" alt="Temperature Sampler wiring diagram" width="100%">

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

<img src="docs/diagrams/difa-sampler.svg" alt="DiFA Sampler wiring diagram" width="100%">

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

<img src="docs/diagrams/noise-shaping-sampler.svg" alt="Noise Shaping Sampler wiring diagram" width="100%">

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

<img src="docs/diagrams/seed-pruning-sampler.svg" alt="Seed Pruning Sampler wiring diagram" width="100%">

**Example workflow:** [seed-pruning-sampler.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/seed-pruning-sampler.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| candidates | 1–64 (8) | Seeds tried at the start. The others use seed + offset. | More finds better seeds more often but costs more. With 8 candidates, the PSP schedule and keep_ratio 0.5, the total cost is about 4 full runs. |
| schedule | PSP (25% / 50%) / TTSnap (every 20%) / Best-of-N (score at the end) / LiveSeed early exits (10% / 20%) (PSP) | When pruning happens. | PSP decides early and is cheaper. TTSnap looks at more of each run before cutting, which helps when the early preview is unreliable. Best-of-N runs everything to the end; use it with the draft cache. LiveSeed prunes earliest and is meant for the attention entropy scorer. |
| keep_ratio | 0.1–0.9 (0.5) | Fraction of candidates kept at each prune point. | Lower is cheaper and trusts the scorer more. |
| scorer | latent detail / decoded detail / clip vision reference (latent detail) | How candidates are ranked. | **latent detail** needs nothing extra and works on every model, including audio latents. **decoded detail** decodes the preview and measures image sharpness (needs `vae`). **clip vision reference** decodes and compares against a reference image (needs all three optional inputs). The decoded scorers are for image and video models. **attention entropy (LiveSeed)** reads the model's own attention during the early steps and needs a profile from [LiveSeed Calibrate Sampler](#liveseed-calibrate-sampler). |
| vae, clip_vision, reference_image | optional inputs | Used by the decoded scorers. | — |
| cache_threshold | 0–1 (0) | CachedSearch draft cache (see [below](#seed-pruning-draft-cache-and-commit-cachedsearch)). | 0 is off. Paper: 0.02 on LTX-2. Higher skips more calls. |
| commit | on/off (on) | With the cache on, re-run the winner at full compute. | Off returns the cached draft (faster, slightly different). |
| recycler | optional ZLD_RECYCLER | GEARS recycling of pruned candidates (see [Search Recycler](#search-recycler-gears)). | — |
| liveseed_profile, query_rows | optional (default, 256) | LiveSeed scorer only: the calibrated profile name and the query rows per attention call. | Use the same query_rows as the calibration. |
| motion_gate | optional ZLD_MOTION_GATE | A [Motion Floor](#motion-floor): near-static candidates rank below every moving one. | — |
| custom_scorer | optional ZLD_SCORER | A scorer from another node (for example [Event Order Verifier](#event-order-verifier)). Replaces `scorer`. | — |

The scorers here are simple local stand-ins for the reward models used in the papers (ImageReward, HPS, PickScore), which are not part of ComfyUI. The sampler restarts at each prune point, so samplers that carry history between steps (ab2, DPM++ 2M) lose it there. The paper's TTSnap "Repel" component is not included.

---------------------

### Sampler Look-Ahead / Look-Back

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/solvers`. An Euler flow sampler that smooths the latent path at no extra cost, after [Look-Ahead and Look-Back Flows](https://arxiv.org/abs/2602.09449). **Look-back** evaluates the velocity at a point pulled slightly toward an exponential moving average of earlier latents and applies it to the current latent. **Look-ahead** shortens a step to γ times its length where the path bends. The paper measures the bend with a second-order term that is always zero for plain Euler steps, so here the bend is the change of velocity between steps divided by the change of latent. <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

<img src="docs/diagrams/lookahead-lookback.svg" alt="Sampler Look-Ahead / Look-Back wiring diagram" width="100%">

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

<img src="docs/diagrams/secant-teleport.svg" alt="Sampler Secant Teleport wiring diagram" width="100%">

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

<img src="docs/diagrams/cat-flow.svg" alt="Sampler CAT-Flow wiring diagram" width="100%">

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

`ZLD/sampling/samplers`. Two-stage high resolution, after [H3 SelfLift](https://github.com/Rinclewoo/ComfyUI-H3-SelfLift-DualStage). The run starts on the low-resolution latent. At `split_step`, the predicted x0 is enlarged and re-noised to the split sigma, and the run finishes at full resolution. SelfLift re-noises with fresh noise. Here the default `splat` mode enlarges the run's **own** noise with [Splat Resample](#splat-resample-latent)'s integral noise, so it stays white and the trajectory continues instead of restarting. x0 is enlarged with the EWA filter, a latent upscale model (H3, LTX-2) or an image upscale model through the VAE. Replaces SamplerCustomAdvanced; outputs the final and the low-resolution latent. Check: at scale 1 the lift reproduces the state exactly. <!--zld-tags-->Added in pack 1.0.0.<!--/zld-tags-->

<img src="docs/diagrams/x0-lift-sampler.svg" alt="X0 Lift Sampler wiring diagram" width="100%">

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
| x0_filter | ewa / bicubic / bilinear / aniso (ewa) | How the clean estimate is enlarged when no upscale model is given. | aniso: edge-aligned splats ([latent splatting](#latent-splatting)). |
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

<img src="docs/diagrams/progressive-canvas-sampler.svg" alt="Progressive Canvas Sampler wiring diagram" width="100%">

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

<img src="docs/diagrams/canvas-drift-sampler.svg" alt="CanvasDrift Sampler wiring diagram" width="100%">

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

<img src="docs/diagrams/sliderfield-sweep-sampler.svg" alt="SliderField Sweep Sampler wiring diagram" width="100%">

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

<img src="docs/diagrams/velocity-profile-scheduler.svg" alt="Velocity Profile Scheduler wiring diagram" width="100%">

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

<!--zld-tags--><img alt="node v1.1.0" src="https://img.shields.io/badge/node%20version-1.1.0-57606a?style=flat-square"><details><summary>Update history</summary><ul><li><b>1.1.0</b> (2026-12-24): Optional <code>overlap_renoise</code> (MaxCD): fresh coarse noise where windows overlap. Default off.</li></ul></details><!--/zld-tags-->

`ZLD/sampling`. High resolution from a model that only works well at its native size, after [LoopHR](https://arxiv.org/abs/2612.09152). The model only ever sees its native size. First a normal run at that size gives a reference. Each larger stage (2×, then 4×) starts from the previous stage's result with some noise added back, and at every step predicts the big canvas from overlapping native-size windows. Two guides keep it faithful. The low frequencies of the prediction are pulled toward the reference at the same noise level; the pull fades out over the stage and its cutoff narrows. The change of the velocity is aligned with the reference's. With a VAE connected, flat regions (sky, plain walls) keep the reference in the later stages, so they don't fill with small copies of the subject. With a model patched by **Loop Blocks**, the windows whose prediction is still changing most get more loops, as in the paper's adaptive depth. <!--zld-tags-->Added in pack 1.3.0.<!--/zld-tags-->

The paper works in pixel space; here everything is in the latent, so its cutoffs are given as fractions of the reference's Nyquist frequency (the defaults are the paper's values converted). `whole canvas` mode skips the windows and runs one call on the full canvas per step, for models that handle large sizes; the guides still apply. Image models; AV latents are refused. Checks, tiny random models only: the low band of the result stays nearer the reference with the guidance than without (0.055 against 0.167); Wan video works at 2× with adaptive loop depth.

<img src="docs/diagrams/loophr-sampler.svg" alt="LoopHR Sampler wiring diagram" width="100%">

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

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/solvers`. When a long video or large picture is made from overlapping windows, the predictions are averaged where windows meet, and that average is too smooth. An ordinary sampler carries the mistake on. [MaxCD](https://arxiv.org/abs/2612.34797) ([code](https://github.com/leekwoon/maxcd)) throws the predicted noise away in the overlaps and draws new noise at the same level, but only for the coarse structure, so fine detail keeps its path. It costs no extra model calls. <!--zld-tags-->Added in pack 1.5.0.<!--/zld-tags-->

With ComfyUI's Context Windows the overlapping frames are found by themselves; for anything else, connect `overlap_mask`. The paper covers diffusion (DDIM) models and names flow matching as future work; here the same rule is written for flow models too. [CanvasDrift Sampler](#canvasdrift-sampler), [LoopHR Sampler](#loophr-sampler) and the seam between two clips ([H3 Window Anchor](#h3-window-anchor)) are related: the first two have the same option as `overlap_renoise`. Tested on tiny random models, not yet on real checkpoints.

<img src="docs/diagrams/overlap-max-renoise.svg" alt="Overlap Max-Renoise wiring diagram" width="100%">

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

`ZLD/sampling/solvers`, `ZLD/sampling/samplers`. Short deterministic runs lose fine detail, and plain random noise added late doesn't have time to be cleaned up. [Fast-Driver Sampling](https://arxiv.org/abs/2612.41046) adds small, bounded kicks in the middle of the run, drawn from the Lorenz attractor instead of a random generator. No training and no extra model calls.

<img src="docs/diagrams/fast-driver-sampler.svg" alt="Fast-Driver Sampler wiring diagram" width="100%">

**Example workflow:** [fast-driver-sampler.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/fast-driver-sampler.json)

---------------------

#### Fast-Driver Sampler

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

A complete sampler for runs of about 4 to 10 steps. The kicks are capped at a few percent of the latent's own size, so they can't blow up. It also has SDE steps with the pair correction from [PAIRADD](https://arxiv.org/abs/2612.40989): distilled flow models are trained on matched noise and data, and ordinary SDE sampling washes them out. The correction costs two extra model calls once per run. <!--zld-tags-->Added in pack 1.6.0.<!--/zld-tags-->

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
| log_tag | text (empty), optional | If set, each sampling run appends a JSON summary of this node's own numbers to `output/zld_runs/<tag>.jsonl` for the comfy-compare runner ([run-log interface](RUNLOG.md)). | Empty = console only. |
| **outputs** | SAMPLER | For SamplerCustomAdvanced. | — |

---------------------

#### Structured Noise Driver

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

Puts the same bounded noise into a sampler you already use. It wraps any ancestral or SDE sampler and swaps the random draw on each step. Deterministic samplers add no noise, so nothing changes for them. <!--zld-tags-->Added in pack 1.6.0.<!--/zld-tags-->

<img src="docs/diagrams/structured-noise-driver.svg" alt="Structured Noise Driver wiring diagram" width="100%">

**Example workflow:** [structured-noise-driver.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/structured-noise-driver.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| sampler | SAMPLER | A sampler that adds noise while it runs: euler_ancestral, dpmpp_2s_ancestral, dpmpp_sde, dpmpp_2m_sde, dpmpp_3m_sde, lcm, ... | — |
| driver | shuffled Lorenz (paper) / Lorenz in order / tiled Gaussian / Gaussian (shuffled Lorenz (paper)) | What the sampler draws its noise from. Lorenz draws are bounded: no outliers. Gaussian leaves the statistics as they were. | — |
| driver_seed | 0–2^64 (0) | 0 = follow the seed of the run. | — |
| **outputs** | SAMPLER | The wrapped sampler. | — |

---------------------

### Velocity variation: probe and scheduler

`ZLD/sampling/solvers`, `ZLD/sampling`. Places the steps of a short run where the model's velocity changes fastest. One slow run measures it, and every short run after that uses the saved profile. After [Velocity-Variation-Guided Non-Uniform Sampling](https://github.com/cangyingpa/Flow-Matching-Sampling); written from its description.

The study behind it used very small models and found gains of a few percent at 8 steps, sometimes none at 4. It fits first-order samplers such as Euler; a second-order solver may gain more. Compare on your own model.

<img src="docs/diagrams/velocity-variation.svg" alt="Velocity variation wiring diagram" width="100%">

**Example workflow:** [velocity-variation.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/velocity-variation.json)

---------------------

#### Velocity Variation Probe

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

An Euler sampler that also records the profile, in `output/zld_velocity`. Several runs under one name are averaged. Picture and sound are measured separately. <!--zld-tags-->Added in pack 1.6.0.<!--/zld-tags-->

**Example workflow:** [velocity-variation.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/velocity-variation.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| profile | text (my_model) | Name to save under (output/zld_velocity). Use one name per model and resolution. | — |
| start_over | on / off (off) | Off: this run is averaged with the ones already saved. | On: earlier runs are dropped. |
| **outputs** | SAMPLER | For the measuring run. | — |

---------------------

#### Velocity Variation Scheduler

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

Turns a profile into SIGMAS. Connect the measuring run to `after` so that both can sit in one workflow. <!--zld-tags-->Added in pack 1.6.0.<!--/zld-tags-->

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

`ZLD/sampling`, `ZLD/sampling/samplers`. Compares a short run with a long one from the same noise, a few times, and learns the simple correction that closes most of the gap: how strong each frequency band should be, and which mix of the last clean estimates to add. Every later short run gets that correction on its last latent, without extra model calls. After [ENCORE](https://github.com/jinwoo0302/ENCORE) (ICLR 2027).

The paper measures image features over thousands of samples; here a handful of pairs is enough to run, using latent statistics, or CLIP vision features if you connect a VAE and a CLIP vision model. Sound is left alone. Tested on tiny random models, not yet on real checkpoints.

<img src="docs/diagrams/encore.svg" alt="ENCORE wiring diagram" width="100%">

**Example workflow:** [encore.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/encore.json)

---------------------

#### ENCORE Calibrate

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

Run it once per model, sampler and step count. It makes each pair itself, so it costs `pairs` long runs and `pairs` short ones. <!--zld-tags-->Added in pack 1.6.0.<!--/zld-tags-->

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

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

Wraps the sampler you calibrated with. Use the same step count. <!--zld-tags-->Added in pack 1.6.0.<!--/zld-tags-->

**Example workflow:** [encore.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/encore.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| sampler | SAMPLER | The same sampler that was calibrated. | — |
| name | text (my_model_8_steps) | The calibration to use. Connect ENCORE Calibrate's name output, or type a saved name. | — |
| strength | 0–2 (1) | 1 = the full correction, 0 = off. | — |
| **outputs** | SAMPLER | The wrapped sampler. | — |

---------------------

## Search, seeds and noise

These samplers spend extra model calls on trying more than one trajectory and keeping the best. They work with any guider. Also here: steered and banked starting noise.

---------------------

### NR-SMC Sampler

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/samplers`. Noise-Rejuvenated Sequential Monte Carlo, after [NR-SMC](https://arxiv.org/abs/2610.25479). N particles (trajectories) are sampled side by side with Euler steps. At regular checks each particle's x0 preview is scored, the weights are tilted toward the reward (λ × score, with the best score an ancestor ever had kept, the paper's "max potential"), and when the weights become too uneven the particles are resampled: good ones are copied and bad ones dropped. At every check each particle also gets fresh noise for the rest of the run, x = (1 − σ) x0 + σ ε, so copies of the same particle don't stay identical. Particles run one after another, so memory use is that of one normal run. <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

<img src="docs/diagrams/nrsmc-sampler.svg" alt="NR-SMC Sampler wiring diagram" width="100%">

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
| log_tag | text (empty, optional) | If set, each run appends a JSON summary of this node's own numbers (ESS and scores at every check) to `output/zld_runs/<tag>.jsonl` for the comfy-compare runner ([run-log interface](RUNLOG.md)). | Empty = console only. |

The scorers are local stand-ins for the paper's reward models (ImageReward, aesthetic scores), which are not part of ComfyUI. The sampler always uses Euler steps; the sampler connected to the guider is ignored.

---------------------

### Search Recycler (GEARS)

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/samplers`. Candidate recycling, after [GEARS](https://arxiv.org/abs/2608.29322). In a search, losing candidates are normally thrown away. GEARS instead re-noises a loser to the current noise level and continues it with a repaired prompt, so the search keeps its width without starting new seeds from scratch. This node holds the recycling settings and plugs into **both** search samplers (Seed Pruning and NR-SMC) through a `recycler` socket, so any future search sampler can use the same settings. In **VLM repair** mode the model's own vision-language text encoder (Qwen3.5 for MOSS, Gemma 3 for LTX-2, Qwen3-VL for Qwen-Image 2.1 and H3) looks at the decoded loser and rewrites the prompt, so no separate MLLM is needed. <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

<img src="docs/diagrams/search-recycler.svg" alt="Search Recycler wiring diagram (with NR-SMC; Seed Pruning takes it the same way)" width="100%">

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
| log_tag | text (empty, optional) | If set, each run appends a JSON summary of this node's own numbers (every prompt repair; written when the host sampler finishes) to `output/zld_runs/<tag>.jsonl` for the comfy-compare runner ([run-log interface](RUNLOG.md)). | Empty = console only. |

If the text encoder checkpoint can't generate text, VLM repair falls back to re-noising with the current prompt and says so in the console.

---------------------

### LiveSeed Calibrate Sampler

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/samplers`. Teaches the Seed Pruning Sampler to rank seeds by the model's **own attention entropy**, after [LiveSeed](https://arxiv.org/abs/2612.00114). The paper finds that how spread out the self-attention (U-Nets) or joint attention (MMDiTs) is during the first denoising steps predicts how people rate the finished image (Spearman 0.40 on SDXL, 0.38 on SD3.5-Medium, above seven post-hoc evaluators), with no decoding and no reward model. Which blocks and steps matter, and in which direction, differs per model, so it has to be calibrated once per backbone. <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

This node wraps a sampler. Each time the workflow runs, it runs `candidates` seeds of the current prompt to the end, records the normalised row entropy of every self-attention call up to `max_step_fraction` of the steps (averaged over heads, a spread of query rows and both CFG branches), and scores each finished candidate with `judge`. The pool is added to `profile_name`. Queue many different prompts into the same profile (paper: 200). It returns the judge's best candidate, so the calibration runs are usable output.

Then set Seed Pruning Sampler's `scorer` to **attention entropy (LiveSeed)** and its `liveseed_profile` to the same name. At each prune point it z-scores the readings within the seed pool and ranks with ridge weights fitted on the profile (LiveSeed-Max; the ridge strength is chosen by leave-one-prompt-out, using the within-prompt gain of the picked seed). The **LiveSeed early exits (10% / 20%)** schedule prunes where the paper does; PSP and TTSnap also work as long as the prune points fall inside the calibrated `max_step_fraction`.

<img src="docs/diagrams/liveseed-calibrate-sampler.svg" alt="LiveSeed Calibrate Sampler wiring diagram" width="100%">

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
| log_tag | text (empty, optional) | If set, each run appends a JSON summary of this node's own numbers (judge score per candidate) to `output/zld_runs/<tag>.jsonl` for the comfy-compare runner ([run-log interface](RUNLOG.md)). | Empty = console only. |

Seed Pruning's two new optional inputs are `liveseed_profile` (default `default`) and `query_rows` (256). With fewer than three prompts in the profile the ridge strength is fixed at 10 instead of cross-validated. Recording does not change the model's output (checked bit for bit). The draft cache skips model calls, and skipped calls record nothing, so the sampler warns when both are on.

---------------------

### Motion Floor

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/samplers`. A gate for the video search samplers, after [The Inactivity Shortcut](https://arxiv.org/abs/2612.04640). That paper shows that best-of-N with physics or consistency rewards quietly picks near-static video. A frozen clip is "consistent". The gate measures each candidate's x0 preview: motion is the mean temporal change over the clip's spread, and texture is the high-frequency share of that change (sliding a texture is not motion). A candidate whose energy (motion × texture^w) falls below `floor_ratio` × the median of the pool ranks below every moving candidate, whatever the scorer says. If every candidate is gated, the gate steps aside. Images pass untouched. No decode and no model calls. <!--zld-tags-->Added in pack 1.0.0.<!--/zld-tags-->

Connect it to Seed Pruning Sampler's or NR-SMC's `motion_gate` input.

<img src="docs/diagrams/motion-floor.svg" alt="Motion Floor wiring diagram" width="100%">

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

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/samplers`. A flow sampler whose fresh noise is steered, after DDCM / [Foresight-DDCM](https://arxiv.org/abs/2612.01787). Each step splits the state into x0 and the noise it carries, keeps √(1−η²) of that noise, and adds η of fresh noise. The fresh noise is chosen **per latent site** as the best of K draws toward the target (the input latent or a reference latent), then rescaled to unit spread. A whole-tensor best-of-K barely moves in high dimensions; per site it does. η = 0 is plain Euler. img2img and reference runs stay closer to their source with no extra model calls. The same picker is used by Search Recycler's `steer_k` and NR-SMC's `rejuvenate_steer_k`. <!--zld-tags-->Added in pack 1.0.0.<!--/zld-tags-->

<img src="docs/diagrams/steered-noise-sampler.svg" alt="Steered Noise Sampler wiring diagram" width="100%">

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

`ZLD/sampling/guiders`. The *construct* step of ordered events (digest synthesis S1, around [LogicDirector](https://arxiv.org/abs/2612.02684)). An ordered event list becomes [Timed Prompt Guider](#timed-prompt-guider-freeaudio) windows on the video stream: each event gets its share of the clip, in order, with soft edges, mixed with the global prompt. The order is built in instead of hoped for. One event per line, or "A then B then C"; a leading `2:` makes an event twice as long. 1 + events model calls per step (+ negative). <!--zld-tags-->Added in pack 1.0.0.<!--/zld-tags-->

<img src="docs/diagrams/ordered-events-guider.svg" alt="Ordered Events Guider wiring diagram" width="100%">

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

<img src="docs/diagrams/event-order-verifier.svg" alt="Event Order Verifier with Seed Pruning wiring diagram" width="100%">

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

<img src="docs/diagrams/noise-bank.svg" alt="Noise Bank wiring diagram" width="100%">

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

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/samplers`. The whole MIDS method as one sampler: N starting noises (the run's own plus N−1 drawn from the Noise Bank, or fresh), each denoised with Euler steps and Detail-Sensitive Reward Evaluation (DSRE) in the early-middle window t ∈ [0.15, 0.5]. At a DSRE step the detail map D = mean_c |x̂₀_t − x̂₀_prev| + λ_e mean_c(|∂_h x̂₀| + |∂_w x̂₀|) picks the high-response region, softened into a mask M. Each of K branches refreshes the noise residual (ε̃ = √(1−η²) ε + η z), builds z̃ = (1−s) x̂₀ + s ε̃ and z_mix = (1−M) z_t + M z̃, and is scored S = (1−λ_s) R(x̂₀(z̃)) + λ_s R(x̂₀(z_mix)). The best branch replaces the state when it beats the base score R(x̂₀_t). The best final candidate is returned and its noise stored in the bank (online memory update). Cost per candidate: the normal steps + 2K calls per DSRE step. The reward is one of the pack's local proxies (the paper uses ImageReward). Paper: FLUX.1-dev GenEval 0.652 → 0.764 at 800 NFE (FK steering 0.721 at the same budget). Works on image, video and audio-video latents (DSRE acts on the first part). `log_tag` writes a run-log row. <!--zld-tags-->Added in pack 1.0.0.<!--/zld-tags-->

<img src="docs/diagrams/mids-sampler.svg" alt="MIDS Sampler wiring diagram" width="100%">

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

<img src="docs/diagrams/reseed-noise-init.svg" alt="ReSeed Noise Init wiring diagram" width="100%">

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

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling`. Tries several seeds and keeps the one whose noise sits in the smoothest region of the noise-to-image map, after [The Jacobian Energy Deficit](https://arxiv.org/abs/2612.27729). The Jacobian energy of a noise says how much the image changes when that noise is nudged. The paper finds that low-energy noises give more typical images with fewer broken ones, at some cost in variety, and that high-energy noises sit where the model has to stretch between different images. Each candidate seed's noise (ComfyUI's normal noise for that seed) is nudged in a few random directions, and a short Euler run of the whole schedule shows how far the result moves. The chosen noise goes straight into SamplerCustomAdvanced, and with `bank_name` it is also stored in a **Noise Bank** (reward −log energy), so MIDS and Noise Bank Noise can reuse it. <!--zld-tags-->Added in pack 1.3.0.<!--/zld-tags-->

The paper measures the energy with gradients through the full 20-step sampler. ComfyUI's models run without gradients, so here the probes are finite differences on a shorter run. Cost per candidate: (probes + 1) runs of `probe_steps` model calls. Checks, tiny random models only: on a known linear map the estimate is within 5% of the true value; on Wan, Krea 2 and LTX-2 the returned noise is exactly ComfyUI's noise for the picked seed.

<img src="docs/diagrams/jacobian-energy-seed-pick.svg" alt="Jacobian Energy Seed Pick wiring diagram" width="100%">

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

`ZLD/utils`. A model tuned to please draws eight good boats that are all the same boat. Its other settings (a weaker LoRA, the base model, reworded prompts, another `cfg`) still draw the lost ones. [MOSAIC](https://arxiv.org/abs/2612.44956) shares a grid of pictures out among such settings, so that you see the most different correct pictures for the same number of samples.

1. **Variety Record:** make about 16 pictures per setting for a few dozen prompts, and record them.
2. **Variety Plan** works out how many pictures of a grid each setting should make.
3. **Variety Mix** hands out prompt, LoRA strength, `cfg` and seed, one row per picture.

You can skip the first two steps and type the shares yourself. For layout prompts, the paper also groups pictures by where a detector finds the objects; that part is not included.

<img src="docs/diagrams/variety-mix.svg" alt="Variety Mix: record, plan, draw wiring diagram" width="100%">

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

---------------------

## Speed and model mixing

Caching, sparse attention, drafting, and handing steps between models.

---------------------

### RA-CFGCache Guider

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/guiders`. A CFGGuider that skips model calls when it estimates the guided result barely changed. Following [RA-CFGCache](https://arxiv.org/abs/2609.36433), the decision is made on the combined CFG output, not on each branch separately, so the conditional and unconditional predictions are always reused or refreshed together. It learns, at every full step, how much each branch tends to change for a given change in the input, adds up the estimated error while it reuses, and refreshes both branches when the total passes `threshold`. <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

<img src="docs/diagrams/ra-cfgcache-guider.svg" alt="RA-CFGCache Guider wiring diagram" width="100%">

**Example workflow:** [ra-cfgcache-guider.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/ra-cfgcache-guider.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| model, positive, negative, cfg | inputs | As for CFGGuider. | — |
| threshold | 0–5 (0.3) | Accumulated estimated error before both branches are recomputed. | Higher is faster with more drift from the uncached result. 0 never reuses (identical to CFGGuider). Paper: 0.18–0.3 on FLUX, 0.4–0.6 on Wan. |
| warmup_steps | 0–50 (2) | Model calls at the start that always run in full. | Higher protects the layout steps. |
| final_full_steps | 0–50 (1) | Steps at the end that always run in full. | Higher protects fine detail. |
| max_skips | 1–50 (4) | The most calls in a row that may reuse the cache. | Lower is safer. |
| log_tag | text (empty, optional) | If set, each run appends a JSON summary of this node's own numbers to `output/zld_runs/<tag>.jsonl` for the comfy-compare runner ([run-log interface](RUNLOG.md)). | Empty = console only. |

The console reports how many calls ran the model at the end of each run.

---------------------

### Delta Sampling Guider

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/guiders`. Carries a LoRA or finetune trained on an **old** base model over to a **new** base without retraining. [Delta Sampling](https://arxiv.org/abs/2512.03056) adds the difference between the old base with the adapter and the old base without it to the new model's prediction on every step. The old and new bases must share a latent space (for example two versions of the same family, or two models that use the same VAE). <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

<img src="docs/diagrams/delta-sampling-guider.svg" alt="Delta Sampling Guider wiring diagram" width="100%">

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

<img src="docs/diagrams/track-calibrate-guider.svg" alt="TRACK Calibrate Guider wiring diagram" width="100%">

**Example workflow:** [track-calibrate-guider.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/track-calibrate-guider.json)

<img src="docs/diagrams/track-router-guider.svg" alt="TRACK Router Guider wiring diagram" width="100%">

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

<img src="docs/diagrams/hybridstitch-guider.svg" alt="HybridStitch Guider wiring diagram" width="100%">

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

<img src="docs/diagrams/ltx2-cavc.svg" alt="LTX-2 Audio-Visual Cache wiring diagram" width="100%">

**Example workflow:** [ltx2-cavc.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/ltx2-cavc.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| threshold | 0–5 (0.3) | Mean change of the audio prediction between steps below which audio counts as settled. | Higher freezes earlier: faster, with more risk of audio drifting out of sync or losing detail. |
| window | 1–20 (3) | Settled steps in a row needed before audio is frozen. | Higher is safer and slower. |
| final_full_steps | 0–50 (3) | Last steps that always run jointly. | Higher re-locks sync more firmly at the end. |
| start_percent | 0–1 (0.0) | Never freeze before this fraction of the steps. | — |
| log_tag | text (empty, optional) | If set, each run appends a JSON summary of this node's own numbers (calls with the audio stream skipped, freeze points) to `output/zld_runs/<tag>.jsonl` for the comfy-compare runner ([run-log interface](RUNLOG.md)). | Empty = console only. |

Works with any guider and sampler. The paper reports 1.1–1.35× on LTX-2.3. The console reports how many calls skipped the audio stream.

---------------------

### Heterogeneous Expert Guider (HDD)

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/guiders`. Runs a flow-matching model for the high-noise steps and hands the low-noise steps to a second model, an "expert", which can be an eps-prediction, v-prediction or flow model, as long as it uses the same VAE latent. This is the inference side of [Heterogeneous Decentralized Diffusion](https://arxiv.org/abs/2603.06741). The flow state is converted to the expert's own parameterisation each step (σ_e = σ/(1−σ), x_e = x/(1−σ) for eps and v experts), and the expert's clean prediction is converted back. The paper's point is that experts trained separately, with different objectives, can be combined at inference time without retraining. <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

<img src="docs/diagrams/heterogeneous-expert-guider.svg" alt="Heterogeneous Expert Guider wiring diagram" width="100%">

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

<img src="docs/diagrams/encapsulated-video-refine.svg" alt="Encapsulated Video Refine wiring diagram" width="100%">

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

<img src="docs/diagrams/speculative-draft-guider.svg" alt="Speculative Draft Guider wiring diagram" width="100%">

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

<img src="docs/diagrams/checkerboard-splat-sampler.svg" alt="Checkerboard Splat Sampler wiring diagram" width="100%">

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
| log_tag | text (empty, optional) | If set, each run appends a JSON summary of this node's own numbers to `output/zld_runs/<tag>.jsonl` for the comfy-compare runner ([run-log interface](RUNLOG.md)). | Empty = console only. |

**Attention context (`context`).** Leaving tokens out of the sequence changes what the computed tokens see: they attend to a thinned-out image, so even the "fresh" tokens are not what the full model would give. [RAS](https://arxiv.org/abs/2502.10389) keeps the skipped tokens' keys and values from the last step and reports that dropping them clearly hurts. `cached_kv` does the same. On every full step it records the image/video tokens' keys and values in each attention call. On a sparse step it appends the skipped tokens' cached K/V to the keys, and refreshes the cache with the computed tokens' new K/V. It works through `optimized_attention_override` (chained onto any existing override) and matches calls by order and length, so text, audio and cross-attention calls are left alone; LTX-2's video→audio cross-attention also gets the full video context. Check: with the cache taken at the same latent, the computed tokens match the full model to 1e-7 relative on Qwen-Image 2.1, LTX-2 and H3, while `drop` is off by 1–2e-3 (tiny random models, scaled up so attention matters). **Memory:** one K and V copy per attention layer for the whole image or video. That is small for images but roughly 10 GB at bf16 for a 5-second 720p LTX-2 clip (an estimate). `pooled_kv` keeps that same dense per-token cache. At attention time it averages the skipped tokens' keys and values per 2×2 cell and gives each pooled key a +log(count) logit bias, so its share of attention matches the cell it stands for. That makes fewer keys per call, not less memory (an earlier version of this README said otherwise; that was wrong). Those calls go through PyTorch SDPA because they need an additive mask. In the same check it was off by 1e-5 to 1e-7. `pooled_cells` is the low-memory mode. It stores only the cell means, measured at exactly 1/4 of cached_kv's cache on all three test models. Because a cell mixes computed and skipped tokens, it is refreshed on full steps only, and a skipped token is represented by its whole cell's mean. In the same check it was off by 2e-5 to 1e-3, between `pooled_kv` and `drop`. The end-of-run report prints the cache's peak size.

**Checkerboard 2 (`kv_rank`, `reference_refresh`, `key_density`).** Three additions from the 2026-12-08 digest. **Compressed context**: [LiteCa](https://arxiv.org/abs/2612.06318) finds cached DiT features are low rank, so `kv_rank` stores the `cached_kv` cache as a rank-r factorisation. At full rank it matches `cached_kv` to 1e-6 on the three test models. **Role-aware references**: [DnA](https://arxiv.org/abs/2612.06310) finds reference and source tokens are the most redundant, so on H3 `reference_refresh` drops the reference and keyframe rows from the sequence between refresh steps. Their keys and values from the last refresh step are prepended to every attention call (the target video stays last, so the other context modes still line up). Check: with the cache taken at the same latent and sigma, the result matches the plain model to 1e-7, while removing the references changes it by 0.19. **Key-sparse**: `key_density` stacks ESTRA's key sparsity on top of the token sparsity of the sparse steps. All three are tested on tiny random models only.

**Limits of the KV modes.** Calls are matched to the cache by their order inside one model call, plus key length and batch size, not by layer name. They therefore assume every model call runs the same attention calls in the same order: one evaluation per sampler step, and the same cond / uncond batching on every step. Multi-evaluation samplers (Heun, dpmpp_sde) or guiders that change batching between steps can mismatch. Mismatched calls run without the extra context and are counted in the report. Masks are extended over the appended keys (a [B, Q, K] mask becomes [B, 1, Q, K + n]). Cached keys keep the positional embedding they had when captured. Only queries get cheaper with either mode: the attention saving is linear in the computed fraction, not quadratic as with `drop`.

With every step full (for example `full_first` above the step count) it is the plain model exactly. Every sparse step also passes a direct check. The positional tables the model sees equal the full-grid tables gathered at the computed tokens, exactly, on all three models. Computing all tokens in a scrambled order through the sparse path reproduces the plain result to float precision. Not supported, so these run in full: LTX-2 keyframe guides (`keyframe_idxs`), H3 spatial denoise masks, and any attention patch that assumes a dense grid (sliding or tiled attention). The speed gain depends on how much of the cost is in image tokens. With the defaults on 20 steps, about 60% of the steps are sparse at half the tokens.

---------------------

### ESTRA Sparse Attention

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/model_patches`. Training-free sparse attention after [ESTRA](https://arxiv.org/abs/2611.10448). Queries are grouped with k-means and keys clustered. Each query group attends exactly to its top `density` share of the keys, and every other key cluster enters the same softmax through one representative: its mean key with a log(count) logit and the paper's variance correction (VCM), min(α·m², `delta_max`). On MiniMax H3 the text, reference and audio rows always stay exact for every query (merged through the two log-sum-exps), and their own queries run dense. Calls with a mask, fewer than `min_tokens` keys, or GQA run dense. <!--zld-tags-->Added in pack 1.0.0.<!--/zld-tags-->

This is a reference PyTorch implementation with no fused kernels. Quality should follow the paper, but the speed depends on your GPU and may be slower than dense SDPA at moderate lengths. Use `check_error_every` to log the error against dense attention. Checks: density 1 equals dense attention, one key per cluster equals dense, the error falls as density rises, and VCM beats plain means.

<img src="docs/diagrams/estra-sparse-attention.svg" alt="ESTRA Sparse Attention wiring diagram" width="100%">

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
| moment_rank | 0–16 (0, optional) | Moment Splat representatives ([latent splatting](#latent-splatting)): each unselected key cluster enters as a Gaussian, with the per-query term ½s²·qᵀΣq along its top-r covariance directions (clipped at delta_max) and a value tilted toward the keys the query favours. | 0 = ESTRA's VCM. 2 is a good start; each rank costs a few passes over the keys per call. |
| log_tag | text (empty, optional) | If set, each run appends a JSON summary of this node's own numbers to `output/zld_runs/<tag>.jsonl` for the comfy-compare runner ([run-log interface](RUNLOG.md)). | Empty = console only. |

---------------------

### Grouped Residual Cache (LiteCa)

<!--zld-tags--><img alt="node v1.2.0" src="https://img.shields.io/badge/node%20version-1.2.0-57606a?style=flat-square"><details><summary>Update history</summary><ul><li><b>1.2.0</b> (2026-12-18): Optional <code>pace_anchors</code> input: the blocks run in full exactly on the steps of a PACE Anchors table. Defaults unchanged.</li><li><b>1.1.0</b> (2026-12-15): Block groups no longer straddle two block lists (Flux double/single blocks), so groups follow the model's structure. Krea 2 support.</li></ul></details><!--/zld-tags-->

`ZLD/model_patches`. A block cache that works on any model with a transformer block list, after [LiteCa](https://arxiv.org/abs/2612.06318). On *anchor* steps every block runs, and each group of blocks stores its residual (group output − group input). On the steps between, each group's first block adds a forecast residual and the rest of the group passes its input through. The forecast is the last residual (order 0) or a first-order extrapolation in sigma from the last two anchors, scaled by λ. With `calibrate` on, λ is refitted per group at every anchor: it is the value that would have made the previous forecast hit the real residual (LiteCa's test-time correction, fitted in hidden space rather than through the readout Jacobian), clipped to [0, `lambda_max`]. The embedder and the final layer always run, so the step's timestep and text still reach the output. <!--zld-tags-->Added in pack 1.0.0.<!--/zld-tags-->

LiteCa itself factorises the AdaLN gate trajectories with an SVD, which needs each model's gates. Here the low-rank components are replaced by contiguous block groups, so the node needs no model-specific code. Memory is two hidden states per group per stream, against one cache per module for TaylorSeer-style caches. Groups never straddle the boundary between a model's double-stream and single-stream block lists (Flux family, Krea 2), each latent shape keeps its own history, its bookkeeping is kept out of torch.compile graphs, and Nunchaku (SVDQuant) models are returned unchanged; these ideas come from [sd-forge-liteca](https://github.com/MisterChief95/sd-forge-liteca) (Apache-2.0).

It works through ComfyUI's block-replace patches (MOSS, Qwen-Image 2.1, FIBO 2, Krea 2, LTX-2, MiniMax H3, the Flux family), and through a forward patch on ACE-Step 1.5 and YuE 2. YuE 2 gets one history per chunk pass. Checks: every step an anchor equals the plain model. A skipped step at the same latent and sigma as the anchor matches it to 1e-7, while dropping the blocks there changes the result by 2e-3 to 6e-2. The fitted λ recovers a known extrapolation strength. On a tiny H3, the calibrated first-order forecast had a third of the order-0 error. Tiny random models only.

<img src="docs/diagrams/grouped-residual-cache.svg" alt="Grouped Residual Cache wiring diagram" width="100%">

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
| log_tag | text (empty, optional) | If set, each run appends a JSON summary of this node's own numbers to `output/zld_runs/<tag>.jsonl` for the comfy-compare runner ([run-log interface](RUNLOG.md)). | Empty = console only. |
| pace_anchors | PACE_ANCHORS (optional) | An anchor table from [PACE Anchors](#pace-anchors): the blocks run in full exactly on those steps. | Connected = `interval` and `warmup_steps` are not used. |

---------------------

### QUASAR Sparse Attention

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/model_patches`. Training-free block-sparse attention after [QUASAR](https://arxiv.org/abs/2612.14231). Queries and keys are cut into blocks (128 tokens), each block is mean-pooled, and every query block attends exactly to its top `keep_blocks` key blocks by q̄·k̄/√d. Every key block that was not kept still enters the same softmax through one summary token (its mean key with a log(token count) bias and its mean value), so the mass the sparse pattern would drop is approximated instead of lost. On MiniMax H3 the text, reference and audio rows stay exact keys for every video query and their own queries run dense; only the video segment is blocked. Calls with a mask, cross-attention, GQA or fewer than `min_tokens` tokens run dense. <!--zld-tags-->Added in pack 1.0.0.<!--/zld-tags-->

The reference backend (gathers + SDPA) is the correctness path and is usually slower than dense; the `flex` backend builds a FlexAttention block mask with the summaries appended to the key list and is the path that can be faster on CUDA (the first run of each setting pays the compile). Checks, tiny random models only: keeping every block matches dense attention to 1e-6 on Wan, LTX-2, H3 and MOSS; the reference matches a brute-force softmax with recovery on and off; flex matches the reference to 3e-7; recovery cut the error on structured synthetic data from 1.23 to 0.27; H3 text/audio rows stay exact. Real-checkpoint quality and GPU speed are still to be measured with the compare runner's `quasar` suite. LTX-2 does not tag block indices, so `dense_layers` counts attention calls per model forward there.

<img src="docs/diagrams/quasar-sparse-attention.svg" alt="QUASAR Sparse Attention wiring diagram" width="100%">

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

<img src="docs/diagrams/speed-measurement.svg" alt="Speed measurement wiring diagram" width="100%">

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

<img src="docs/diagrams/race-cache.svg" alt="RACE Cache wiring diagram" width="100%">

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
| log_tag | text (empty, optional) | If set, each run appends a JSON summary to `output/zld_runs/<tag>.jsonl` for the comfy-compare runner ([run-log interface](RUNLOG.md)). | Empty = console only. |
| pace_anchors | PACE_ANCHORS (optional) | The anchor table for refresh rule `pace anchors`. | — |
| darc_budget | 0.0001–10 (0.1, optional) | DARC: error budget that triggers a model call. | Higher = fewer calls, more error. The authors' code defaults to 0.1; the paper uses 0.003–0.012 on its world models. |
| darc_span | 2–100 (10, optional) | DARC: at most this many steps from one model call to the next. | Paper: 10 (5 in one setting). Lower = safer. |

Best with single-call samplers (euler, res_multistep, dpmpp_2m); extra sub-step calls of multi-call samplers always run in full.

---------------------

### Spectral Tracing

`ZLD/sampling/samplers` and `ZLD/utils`. Starts sampling on a small latent and grows it during the run, after [Spectral Tracing](https://arxiv.org/abs/2612.12113). Coarse structure forms first and fine detail last, so early steps do not need the full grid. At every step the sampler estimates this sample's full-size power at the current latent's Nyquist frequency from the frequencies it can already see. When that power rises above the next step's noise floor, the latent grows to the first size whose Nyquist power is still below the floor. The growth uses SPEED's DCT noise expansion with retiming, so the state stays on the noise schedule. Smooth prompts stay small longer than detailed ones.

The official code and ComfyUI node are announced but not released; this follows the paper's Algorithm 1. The estimator needs per-model statistics: **Spectral Tracing Calibrate** measures them once per model and output size from finished generations (VAE round trips), and **Spectral Tracing Load Calibration** loads them by name. Without a calibration a per-sample fallback fit is used, which grows later and saves less. `force_full_sigma` is not in the paper: it grows to full size by that sigma if the estimate never fired. Checks, tiny random models only: the noise floor and the DCT expansion invert exactly (1e-14); on synthetic spectra the calibrated estimate's log-power error was 0.32 against 1.16 for the fallback; the sampler runs and grows on Krea 2 and Qwen-Image 2.1. Plain image and video latents only; AV latents are not supported.

<img src="docs/diagrams/spectral-tracing.svg" alt="Spectral Tracing wiring diagram" width="100%">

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

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/samplers` and `ZLD/utils`. Skips model calls in samplers that rebuild every state from a clean estimate plus fresh noise (MiniMax H3's distilled 8-call schedule, LCM-style samplers), after [Draft the Gap](https://arxiv.org/abs/2612.26392). In the middle of such a run the clean estimate barely changes from one call to the next, but plain reuse drifts because it ignores the fresh noise each call adds. A tiny linear head, fitted on your own runs, predicts the skipped clean estimate from the last estimate, its change, the current state and the next noise draw. On H3 that is 2,304 numbers per head, and a run takes 6 model calls instead of 8 (calls 5 and 6 are skipped). <!--zld-tags-->Added in pack 1.2.0.<!--/zld-tags-->

Use it in two phases. In `record` mode the sampler gives the same result as the stock `lcm` sampler and adds each run to the head's statistics (the paper fitted 32 runs; a handful of prompts you actually use is a good start). Switch to `draft` once **Draft the Gap Head Info** shows the fitted head beating plain reuse. `matched reuse` is the paper's control: same skipped calls, last estimate reused. The head is a small safetensors file in `output/zld_draftgap/`, one per name, so keep separate heads for different models, sizes or step counts.

What differs from the paper: the paper also gives H3's audio stream its own time value during the gap; ComfyUI runs audio on the video schedule, so the audio estimate is reused at the stock time. Checks, tiny random models only: `record` matches the stock `lcm` sampler exactly; on a synthetic test the fitted head's error to the full run was 5.7e-5 against 0.19 for plain reuse; `draft` makes 6 calls of 8.

<img src="docs/diagrams/draft-the-gap.svg" alt="Draft the Gap wiring diagram" width="100%">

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

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

**Example workflow:** [draft-the-gap.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/draft-the-gap.json)

<!--zld-tags-->Added in pack 1.2.0.<!--/zld-tags-->

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| head_name, calibration, ridge | as on the sampler | The head to report on and how it would be fitted. | — |
| **outputs** | report | Recorded runs and sites, and the training error of plain reuse, the ridge fit and the calibrated head. | Draft once the head is clearly below reuse. |

---------------------

### PACE Calibrate / PACE Anchors

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/samplers` and `ZLD/model_patches`. Decides which steps a cache must run in full, after [PACE](https://arxiv.org/abs/2612.29356). A cache node runs the model on some steps (anchors) and forecasts the rest. PACE puts the anchors where the image is still taking shape. It measures, at every step, how fast the Fourier phase of the predicted clean image bends (phase carries structure; the lowest frequencies are left out). The steps are then split into intervals with equal amounts of that bending, and the anchors go at the interval boundaries. Where the image changes most, anchors are dense; where it only sharpens, they are sparse. <!--zld-tags-->Added in pack 1.3.0.<!--/zld-tags-->

Use it in two steps. Wrap your sampler with **PACE Calibrate** and do a few normal runs; the paper uses 6, once per model. Each run adds its profile to `output/zld_pace/<name>.json`. Then **PACE Anchors** turns the profile into an anchor table for a step count and a budget of full calls. Connect it to **Grouped Residual Cache** (`pace_anchors` input) or to **RACE Cache** (refresh rule `pace anchors`). A profile recorded at one step count also works at another (it is resampled, and the report says so). Checks: on a synthetic trajectory with a phase jump, the anchors gather around the jump; with an anchor table, RACE Cache makes exactly the listed calls.

<img src="docs/diagrams/pace-calibrate.svg" alt="PACE Calibrate wiring diagram" width="100%">

**Example workflow:** [pace-calibrate.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/pace-calibrate.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| sampler | SAMPLER | The sampler to record (it runs normally, with no caching). | — |
| profile_name | text (my_model) | The profile file, `output/zld_pace/<name>.json`. Runs accumulate. | One per model. |
| kappa | 0–1 (0.06) | Frequencies below this normalised radius are left out (their phase barely moves). | Paper: 0.06 for every model. |
| **outputs** | SAMPLER | Use with SamplerCustom / SamplerCustomAdvanced. | — |

---------------------

#### PACE Anchors

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

<img src="docs/diagrams/pace-anchors.svg" alt="PACE Anchors wiring diagram" width="100%">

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

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling` and `ZLD/model_patches`. Runs most steps at a quarter or half of the size, after [MICA](https://arxiv.org/abs/2612.27995). Early steps only lay out the scene, so they run on a small latent. The size doubles at each stage boundary. The noisy state is carried up with variance-compensated upsampling: plain 2× upsampling makes the noise of each 2×2 block identical, so block noise is added to make it white again. That moves the noise level back a little, and the next stage starts there. Where the boundaries fall comes from the curvature of the run, measured once on a short low-resolution run. The low stage ends where the drift of the clean estimate's centre of mass says the layout has formed. The few full-size steps are spaced so that each covers the same amount of curvature. The paper reports Wan 2.1 at 39 + 5 + 6 steps across three sizes. <!--zld-tags-->Added in pack 1.3.0.<!--/zld-tags-->

**MICA Sparse Attention** is the paper's second half. On the first step it measures how spread out each layer's attention is, from sampled queries. The most spread-out layers stay dense; the others run block-sparse attention. The paper's sparse operator needs fine-tuning, so here the training-free QUASAR block-sparse attention with recovery is used instead. Under MICA Sampler it only switches on for the full-size stage. Flow models only: Wan, LTX-2, MiniMax H3, Flux, Qwen-Image, Krea 2. On LTX-2 and H3 the audio keeps its length and gets the same noise step. The curvature profile can be saved per model (`profile_name`), so it is measured only once. Checks, tiny random models only: the upsampled noise is white (unit variance, uncorrelated inside a block); the global schedule lands exactly on the computed boundary; with a saved profile no profiling calls are made.

<img src="docs/diagrams/mica-sampler.svg" alt="MICA Sampler wiring diagram" width="100%">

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

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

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

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/model_patches`. Faster masked edits on MiniMax H3 (inpainting, clothing swaps, object replacement). In a masked edit only the masked area is regenerated and the rest is pasted back from the source, yet every block still runs every background token. This patch keeps every token in and around the mask and only a share of the far background, on a fixed 4×4 dither, inside a middle range of blocks. Text, reference, condition and audio rows are never dropped. The shortened sequence keeps each row's own position and modulation, so no retraining is needed. Early blocks (layout) and late blocks (detail), and the first and last steps, run the full grid. <!--zld-tags-->Added in pack 1.4.0.<!--/zld-tags-->

A dropped background token either passes through unchanged (`freeze`) or, by default, gets the change that the same token received across those blocks on the last full step (`reuse_delta`). Its background keeps evolving, just one step behind. Protection spreads to neighbouring latent frames, so fast motion near the mask keeps its context. The mask comes from your inpaint or noise-mask node through the sampler's video denoise mask, or from the optional `mask` input. The idea comes from [knoic/ComfyUI-H3-MaskAcceleration](https://github.com/knoic/ComfyUI-H3-MaskAcceleration); this is an independent implementation with the delta reuse, soft fall-off, temporal protection and run log added. With `log_tag` set, the run log's `compute_fraction` is the share of rows that actually ran in the thinned range.

<img src="docs/diagrams/masked-token-thinning.svg" alt="Masked Token Thinning wiring diagram" width="100%">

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
| log_tag | text (optional) | Run log name, see [Run logs](#run-logs-external-interface). | — |
| **outputs** | MODEL | The patched model. | — |

---------------------

### Budget Cache (PRICE + Holt)

<!--zld-tags--><img alt="node v1.1.0" src="https://img.shields.io/badge/node%20version-1.1.0-57606a?style=flat-square"><details><summary>Update history</summary><ul><li><b>1.1.0</b> (2026-12-30): Optional <code>max_consecutive</code>: a cap on skipped steps in a row. At 0 nothing changes.</li></ul></details><!--/zld-tags-->

`ZLD/model_patches`. Skips sampling steps on an exact budget: `full_steps` 12 means twelve steps run the model, whatever the prompt. It joins two papers. [PRICE](https://arxiv.org/abs/2612.33015) ([code](https://github.com/Westlake-AGI-Lab/PRICE)) decides which steps to skip while sampling: it compares how far the latent has moved since the last full step with how much an error made now would grow by the end. [HoltSeer](https://arxiv.org/abs/2612.34558) ([code](https://github.com/Alibaba-VELLDEPTH/HoltSeer)) supplies the skipped output: a smoothed trend of the last three outputs. <!--zld-tags-->Added in pack 1.5.0.<!--/zld-tags-->

**Calibration is automatic.** The first run on a new sigma schedule is a normal, uncached run, and what it records is saved. Every later run on that schedule is cached, and changing `full_steps` needs no new calibration.

It works on any model. The conditional and unconditional passes share each decision. It does not combine with another step cache on the same model. Tested on tiny random models, not yet on real checkpoints.

<img src="docs/diagrams/budget-cache.svg" alt="Budget Cache wiring diagram" width="100%">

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
| log_tag | text (empty), optional | If set, each sampling run appends a JSON summary of this node's own numbers to `output/zld_runs/<tag>.jsonl` for the comfy-compare runner ([run-log interface](RUNLOG.md)). | Empty = console only. |
| **outputs** | MODEL | The patched model. | — |

---------------------

### Hold Schedule Cache (DARTCache / Fresh-or-Hold)

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/model_patches`. Skips steps on a fixed schedule planned from one uncached run, which it records by itself the first time. A skipped step repeats the last output. <!--zld-tags-->Added in pack 1.5.0.<!--/zld-tags-->

- **dart** ([DARTCache](https://arxiv.org/abs/2612.31063), [code](https://github.com/yiming-l21/DARTCache)): places the full steps so that each interval covers an equal share of the output's change. When the same profile also holds the reverse schedule (inversion, then edit), the budget is divided between the two passes.
- **risk / distributed / localized** ([Fresh-or-Hold](https://arxiv.org/abs/2612.30296)): splits the run into ten equal parts, ranks them by how much holding would hurt, and holds only in the calmest ones. The paper studies molecule samplers; on pictures, video and sound this is an experiment.

For a set number of model calls, start with [Budget Cache](#budget-cache-price--holt), which adapts to each prompt. This node gives the same schedule every time, which makes comparisons fair and suits inversion edits. Tested on tiny random models, not yet on real checkpoints.

<img src="docs/diagrams/hold-schedule-cache.svg" alt="Hold Schedule Cache wiring diagram" width="100%">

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
| log_tag | text (empty), optional | If set, each sampling run appends a JSON summary of this node's own numbers to `output/zld_runs/<tag>.jsonl` for the comfy-compare runner ([run-log interface](RUNLOG.md)). | Empty = console only. |
| **outputs** | MODEL | The patched model. | — |

---------------------

### SPADE Sparse Attention

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/model_patches`. Training-free sparse attention for long videos, after [SPADE](https://arxiv.org/abs/2612.33740). Every row computes the same number of key blocks exactly: its own, the two neighbours, and the best matching others. Each skipped block still counts through one summary. Unlike plain block averages, the summary is weighted toward what the attention head is looking for on average, so a block with a few important tokens is not washed out. With `check` on, 64 random tokens of every call are also computed exactly, and a call that is too far off gets more blocks or runs in full. <!--zld-tags-->Added in pack 1.5.0.<!--/zld-tags-->

It shares its engine with [QUASAR Sparse Attention](#quasar-sparse-attention); prompt, reference and sound rows of MiniMax H3 stay exact. The paper's CUDA kernel is not public, so the fast path here is PyTorch FlexAttention. **For pure speed, compare with ComfyUI's own Model Sparse Attention node first:** it has dedicated kernels, while this node adds the weighted summaries and the safety check. Tested on tiny random models, not yet on real checkpoints.

<img src="docs/diagrams/spade-sparse-attention.svg" alt="SPADE Sparse Attention wiring diagram" width="100%">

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
| log_tag | text (empty), optional | If set, each sampling run appends a JSON summary of this node's own numbers to `output/zld_runs/<tag>.jsonl` for the comfy-compare runner ([run-log interface](RUNLOG.md)). | Empty = console only. |
| timing | on / off (off) | Measure the time spent in attention. | — |
| chunk_mb | 16–65536 (512) | reference backend: memory per chunk. | — |
| **outputs** | MODEL | The patched model. | — |

---------------------

### TES Sparse Attention

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/model_patches`. Training-free sparse attention, after [TES-Attn](https://arxiv.org/abs/2612.39026). Neighbouring queries are grouped along a curve through space and time. Each group reads the most useful fifth of the video tokens exactly, and every other token through two stand-ins per small cell, one for each end of the cell's main direction. A query that cares about one side of a cell still gets that side's values. The selection is kept for several steps. <!--zld-tags-->Added in pack 1.6.0.<!--/zld-tags-->

`head_budget` is an addition of this pack: it spreads the exact tokens over the attention heads the way [Astra Sparse Attention](#astra-sparse-attention) does. Text and sound tokens of MiniMax H3 stay exact. There is no public code; this is written from the paper. **For pure speed, compare with ComfyUI's own Model Sparse Attention node first**, which has dedicated kernels. Tested on tiny random models, not yet on real checkpoints.

<img src="docs/diagrams/tes-sparse-attention.svg" alt="TES Sparse Attention wiring diagram" width="100%">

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
| log_tag | text (empty), optional | If set, each sampling run appends a JSON summary of this node's own numbers to `output/zld_runs/<tag>.jsonl` for the comfy-compare runner ([run-log interface](RUNLOG.md)). | Empty = console only. |
| timing | on / off (off) | Measure the time spent in attention. | — |
| chunk_mb | 16–65536 (1024) | Memory per chunk of queries. | Larger is faster until the card is full. |
| **outputs** | MODEL | The patched model. | — |

---------------------

### Astra Sparse Attention

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/model_patches`. Attention heads differ a lot in how much they need. [Astra-Attn](https://arxiv.org/abs/2612.40216) measures this on the run itself: on the last full step, every head tries several cutoffs, and one shared budget is then spent where it removes the most error. No training and no saved calibration. <!--zld-tags-->Added in pack 1.6.0.<!--/zld-tags-->

The measuring only happens once, so changing the prompt, size or LoRA needs nothing from you. The budget is `sparsity`, the share of block pairs that is not computed exactly. The official kernel needs Triton and one GPU family; the fast path here is PyTorch FlexAttention. Tested on tiny random models, not yet on real checkpoints.

<img src="docs/diagrams/astra-sparse-attention.svg" alt="Astra Sparse Attention wiring diagram" width="100%">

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
| log_tag | text (empty), optional | If set, each sampling run appends a JSON summary of this node's own numbers to `output/zld_runs/<tag>.jsonl` for the comfy-compare runner ([run-log interface](RUNLOG.md)). | Empty = console only. |
| timing | on / off (off) | Measure the time spent in attention. | — |
| chunk_mb | 16–65536 (1024) | Memory per chunk of queries. | Larger is faster until the card is full. |
| **outputs** | MODEL | The patched model. | — |

---------------------

### DCA2 Cache (Corrected Reuse)

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/model_patches`. Reuses features between steps and corrects them, after [Direction-Corrected Adaptive Cache](https://github.com/Yangmrl-nlp/Direction-Corrected-Adaptive-Cache). Three things set it apart from the other caches here: <!--zld-tags-->Added in pack 1.7.0.<!--/zld-tags-->

* **It tests before it skips.** The first block runs on every step and checks whether the kept features still predict it. A step that fails the test runs in full.
* **Kept features stay in step.** Each layer's raw output is replayed under the current step's own modulation.
* **It corrects the drift.** Features are kept slightly ahead, along the direction they have been moving.

On models whose blocks have no separate attention and feed-forward parts (MOSS, ACE-Step, YuE 2), one change per block is kept instead. Don't combine it with another step cache. Memory use is high on video models; see `store`. Tested on tiny random models, not yet on real checkpoints.

<img src="docs/diagrams/dca2-cache.svg" alt="DCA2 Cache (Corrected Reuse) wiring diagram" width="100%">

**Example workflow:** [dca2-cache.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/dca2-cache.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| model | MODEL | Any transformer model with a block list. Flux, Qwen-Image, Krea 2, Wan, LTX-2 and MiniMax H3 keep the output of every attention and feed-forward layer; others keep one residual per block. | — |
| threshold | 0–2 (0.1) | How wrong the prediction for the first block may be before a step runs in full. Raise for speed (0.2 is the author's fast setting), lower for a closer match. | 0 = every step runs in full. |
| strength | 0–2 (0.75) | How far kept features are moved ahead along the direction they have been drifting. | 0 = plain reuse. Higher follows change better, but overshoots when the direction turns. |
| full_first | 1–100 (5) | Steps at the start that always run in full. They set the layout, so lower this only on few-step schedules. | — |
| full_last | 0–100 (1) | Steps at the end that always run in full. | More = cleaner fine detail, slower. |
| store | model device / system RAM (model device) | Where the kept features live. They are large on video models (several GB on MiniMax H3): system RAM saves video memory and costs transfer time. | — |
| max_reuse | 0–20 (0) | Skip cap: the most reused steps in a row. | Lower = steadier and slower. 0 = no cap. |
| ridge | 0–10 (0.3) | Caution of the drift fit. | Higher = the correction shrinks towards none on noisy channels. |
| correct_from | 0–100 (4) | First step (counted from 0) whose features are corrected. Early steps change too fast to extrapolate. | — |
| full_extra | text (empty), optional | Further steps that must run in full, counted from 0, e.g. 12, 20. | — |
| seed | 0–4294967295 (0) | Which 64 tokens the test looks at. | — |
| log_tag | text (empty), optional | If set, each sampling run appends a JSON summary of this node's own numbers to `output/zld_runs/<tag>.jsonl` for the comfy-compare runner ([run-log interface](RUNLOG.md)). | Empty = console only. |
| **outputs** | MODEL | The patched model. | — |

---------------------

### Cache Adapter

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/model_patches`. Learns to repair what a cache breaks, after [CacheAdapter](https://arxiv.org/abs/2612.43732). Skipped steps reuse the block stack's last change, and on the most sensitive ones a small learned layer turns it into what the model would have done. <!--zld-tags-->Added in pack 1.7.0.<!--/zld-tags-->

1. Set `mode` to learn and generate a few dozen pictures with varied prompts. The first run also finds the sensitive steps, so it takes much longer.
2. Set `mode` to apply. An adapter fits one model, one schedule and one `interval`.

The paper trains on 500 prompts for several epochs. Here every picture you make is an example, used several times, so the learning rate is higher than the paper's. An adapter that has learned nothing equals plain reuse. Tested on tiny random models, not yet on real checkpoints.

<img src="docs/diagrams/cache-adapter.svg" alt="Cache Adapter wiring diagram" width="100%">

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
| log_tag | text (empty), optional | If set, each sampling run appends a JSON summary of this node's own numbers to `output/zld_runs/<tag>.jsonl` for the comfy-compare runner ([run-log interface](RUNLOG.md)). | Empty = console only. |
| **outputs** | MODEL | The patched model. | — |

---------------------

### Shared Blocks (Looped Diffusion)

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/model_patches`. Makes a model smaller in memory. A run of similar blocks is stored as one shared set of weights plus a small correction for each block. The layout is from [Looped Diffusion](https://github.com/Tanmaypatil123/looped-diffusion), whose Ideogram 4.6 is 27% smaller this way. Here the split is computed from the weights of the model you connect, without training. <!--zld-tags-->Added in pack 1.7.0.<!--/zld-tags-->

It saves video memory, not time. How well it works depends on how alike the blocks are, so read the report and compare a few pictures. LoRAs still work. Quantized weights are refused. Tested on tiny random models, not yet on real checkpoints.

<img src="docs/diagrams/shared-blocks.svg" alt="Shared Blocks (Looped Diffusion) wiring diagram" width="100%">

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

## Editing, composition and conditioning

Image editing, multi-subject composition, region control and picture prompts.

---------------------

### MOSS-Image + FLUX.2 Klein

MOSS-Image and FLUX.2 Klein share the FLUX.2 VAE and, in ComfyUI, the same latent format (`latent_formats.Flux2`: 128 channels at 1/16 scale). Both are rectified-flow models, so a latent at a given sigma means the same thing to both. These two nodes use that to let MOSS compose the image and hand the parts you supply references for to Klein, which is built for reference-guided editing. MOSS's own edit LoRA is not needed.

---------------------

#### Reference Loader (SAM3)

<!--zld-tags--><img alt="ZLD original" src="https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/utils`. A Load Image node that attaches a fixed SAM3 concept to the image. The MOSS Split Detail Sampler reads the concept from the reference, so SAM3 needs no separate text prompt. Supply a face and it looks for `face`; supply a shirt and it looks for `shirt`. Each dropdown entry maps to one fixed SAM3 phrase, and `auto` lets SAM3 pick the phrase that fits the reference best. <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

SAM3 finds a category, not an identity. It will find a face in the generated image, not your particular face. The likeness comes from Klein, which receives the reference image as a reference latent. SAM3 only decides where Klein works.

<img src="docs/diagrams/reference-loader-sam3.svg" alt="Reference Loader (SAM3) wiring diagram" width="100%">

**Example workflow:** [reference-loader-sam3.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/reference-loader-sam3.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| image | upload | The reference image. PNG transparency is used for the cut-out when SAM3 is not connected. | — |
| concept | auto / face / head / hair / top / shirt / jacket / coat / dress / trousers / pants / skirt / shoes / hat / glasses / bag / full outfit / person / custom (face) | The SAM3 phrase used to find this item, both in the reference (for the cut-out) and in the generated image. | `auto` scores every phrase on the reference with SAM3 and keeps the best one, preferring the more specific phrase when two are close. It prints all the scores to the console. It needs `sam3_model` and `sam3_clip`. |
| custom_concept | text (empty) | The phrase to use when `concept` is `custom`, such as `red scarf` or `leather boots`. | Short noun phrases work best with SAM3. |
| cutout | on/off (on) | Cuts the item out of its background and crops tightly around it, so Klein's reference shows only the face or garment. | On matters most for garment photos with busy backgrounds or a model wearing them. Off passes the whole image, which lets Klein also copy background or pose cues. |
| background | white / grey / black (white) | Fill behind the cut-out item. | Pick one that contrasts with the item's edges. |
| sam3_model, sam3_clip | optional inputs | SAM3 model and text encoder. | Without them the cut-out falls back to the image's alpha channel, and `auto` is unavailable. |
| image_override | optional input | Uses an image from another node instead of the uploaded file. | — |
| threshold | 0.05–0.95 (0.4) | SAM3 detection threshold on the reference. | Lower if SAM3 misses the item in a stylised or tightly cropped reference. |

Outputs: `reference` (a ZLD_REFERENCE bundle holding the prepared image, its mask and the concept), `image` (the prepared reference, worth previewing), `mask` and `concept` (the phrase that was used).

---------------------

#### MOSS Split Detail Sampler (MOSS + Klein)

<!--zld-tags--><img alt="ZLD original" src="https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/samplers`. This replaces SamplerCustomAdvanced. MOSS samples alone down to `split_sigma`. SAM3 then finds each reference's concept in MOSS's predicted image, and from there MOSS and Klein run together. Klein works inside the mask with the references as reference latents, and MOSS keeps everything else. <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

```
sigma 1.0 ── stage 1: MOSS (e.g. 4 of 8 DMD steps) ──► split_sigma 0.83
                                   │ x0 → VAE decode → SAM3 (each reference's concept)
                                   ▼
masked_joint: every step both models start from the same latent;
              result = mask·Klein + (1 − mask)·MOSS        (= a per-step velocity blend)
crop_zoom:    Klein refines a zoomed crop of the region; its x0 is pushed into MOSS's
              frame every sync_every steps; colour-matched paste at the end
```

The two modes:

- **masked_joint** (the default; best for clothing and anything large) runs both models on the full frame and blends their results in latent space with a feathered mask. With `sync_every` = 1 and Euler, that is exactly the velocity blend `m·v_klein + (1 − m)·v_moss`. There is no VAE round trip and no crop.
- **crop_zoom** (best for small faces) crops the first reference's region from the split image, upscales it to the full canvas, re-noises it to the split sigma, and lets Klein denoise it. It works like the H3 Split Detail Sampler, and it adds detail when the face is small in the frame.

Klein's 4-step schedule does everything below sigma 0.77 in one step, so running it on MOSS's remaining steps (0.75, 0.62, 0.42) uses noise levels its distillation never stops at. It usually still works, but if Klein's part looks soft or over-cooked, connect a Flux2Scheduler (4 steps) to `klein_sigmas`. Klein then runs its own schedule below the split, and the two results are blended once at the end.

Both models are used on every stage-2 step. If they don't fit in VRAM together, ComfyUI swaps them at every sync. On 24 GB, use MOSS INT8 plus Klein 9B in fp8, or raise `sync_every` to swap less often. Batch size 1 only.

<img src="docs/diagrams/moss-split-detail-sampler.svg" alt="MOSS Split Detail Sampler wiring diagram" width="100%">

**Example workflow:** [moss-split-detail-sampler.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/moss-split-detail-sampler.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| noise, sampler, sigmas, latent_image | inputs | The usual SamplerCustomAdvanced inputs. `sigmas` is MOSS's full schedule (8-step DMD LoRA: simple, 8 steps). Use a single-step sampler such as euler, because stage 2 restarts the sampler at every sync. | — |
| moss_guider | input | A guider with the MOSS model, for example CFGGuider at cfg 1 with the 8-step LoRA. | — |
| klein_guider | input | A guider with the Klein model and Klein's own prompt. The references are added to its conditioning. | A short prompt such as "the same person as in the reference, natural light" often works better inside the mask than repeating the full scene prompt. |
| vae | input | The FLUX.2 VAE, shared by both models. | — |
| sam3_model, sam3_clip | inputs | SAM3 model and text encoder. The phrases come from the references. | — |
| reference, reference_2, reference_3 | inputs (2 and 3 optional) | Outputs of Reference Loader (SAM3). Every reference goes to Klein, and every concept is added to the mask. | In crop_zoom, the crop follows the first reference only. |
| mode | masked_joint / crop_zoom (masked_joint) | How Klein's part is run (see above). | Use crop_zoom for a face under about a third of the frame width. The console warns when the zoom is under 1.4×. |
| split_sigma | 0–1 (0.83) | Where Klein joins. 0.83 is 4 of 8 steps on MOSS's simple / shift 5 schedule. 0.75 is 5 of 8. | Higher gives Klein more say over face shape and garment cut, but SAM3 detects on a rougher image. Lower keeps more of MOSS's version and detects more reliably, but Klein can only refine. |
| klein_weight | 0–1 (1.0) | How much of Klein's result is used inside the mask. | Lower mixes MOSS back in for a softer transition and less of the reference. 0 is exactly a plain MOSS run. |
| sync_every | 0–50 (1) | Stage-2 steps between blends. | 1 is a true joint step. Higher means fewer blends and fewer model swaps, but the two models drift apart between blends, which can show at the mask edge. 0 blends only at the end. |
| mask_grow | 0–256 px (16) | Dilates the SAM3 mask. | Higher gives Klein a margin (collar, hairline, sleeves). Lower keeps it tight to the item. |
| mask_feather | 0–256 px (24) | Blurs the mask edge. | Higher makes the hand-over invisible but blends Klein in gradually at the edge. Lower is crisper, with a risk of a visible line. |
| redetect_sigma | 0–1 (0.6) | masked_joint: runs SAM3 once more when stage 2 reaches this sigma, on a cleaner image. | 0 turns it off and keeps the split-time mask. Raise it towards the split if garments change shape a lot during stage 2. |
| sam3_threshold | 0.05–0.95 (0.4) | SAM3 detection threshold in the generated image. | Higher gives fewer false matches. Lower finds items in a rough early image. |
| on_miss | moss_only / whole_frame (moss_only) | What happens when SAM3 finds nothing at the split. | `moss_only` finishes with MOSS alone. `whole_frame` lets Klein take the whole frame with the references. |
| klein_sigmas | optional input | Klein's own schedule. Only the part below the split is used, and the models are blended once at the end. | See the note on schedules above. |
| detail_mask | optional input | Uses your mask instead of SAM3. | — |
| crop_padding | 1–4 (1.6) | crop_zoom: crop size relative to the region. | Higher includes more context for a smoother paste with less zoom. Lower zooms tighter. |
| min_crop_frac | 0.05–1 (0.2) | crop_zoom: smallest crop as a fraction of the frame width, which caps the zoom. | Lower allows more zoom on small faces. |
| color_match | 0–1 (0.5) | crop_zoom: matches the crop's colours to the full frame before pasting. | Higher removes tint steps at the seam. Lower keeps Klein's own colours. |
| ref_megapixels | 0.1–4 (1.0) | Size the references are scaled to before they are encoded for Klein. | Higher keeps more detail from the reference, at more memory and time. |
| add_references | on/off (on) | Adds the references to Klein's conditioning as reference latents. | Turn it off if you wired ReferenceLatent nodes into Klein's prompt yourself. |
| crop_noise (crop_zoom) | fresh / splat (fresh) | Noise the crop_zoom crop branch starts from. | fresh: new random noise, as before. splat: the full frame's own noise inside the crop, upsampled with integral noise ([Splat Resample](#splat-resample-latent)) so it stays white at the right strength, and the two branches share the same noise structure. May reduce texture and grain mismatch at the seam; not yet compared on real renders. |
| noise_share | 0–1 (1.0) | With splat: the fraction of the noise variance taken from the full frame. The rest is fresh. | 1 = fully shared. 0 = same as fresh. Values in between keep the variance correct. |
| crop_source (crop_zoom) | vae / latent_ewa (vae) | How the crop_zoom crop branch's clean starting image is made. | vae: decode, crop, bicubic zoom, re-encode (as before). latent_ewa: crops and zooms the latent directly with an EWA Gaussian filter. It skips the VAE round trip, but the start is softer. |

Outputs: `latent` (final), `klein_latent` (Klein's branch on its own), `image` (final), `klein_image` (Klein's branch decoded), `mask` (where Klein worked, already scaled by `klein_weight`), and `info` (JSON with detections, split sigma and crop).

---------------------

### Latent Color Steer (LCS)

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/model_patches`. Sets the colour of an image or video, or of a masked region, during sampling without decoding. [Latent Color Subspace](https://arxiv.org/abs/2603.12261) found that a VAE latent contains a 3-D, HSL-like subspace for colour. This node finds that subspace for your VAE the first time it runs (it encodes 64 flat colour swatches and keeps the result), then on the early steps moves the predicted image's colour toward the target. <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

<img src="docs/diagrams/latent-color-steer.svg" alt="Latent Color Steer wiring diagram" width="100%">

**Example workflow:** [latent-color-steer.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/latent-color-steer.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| vae | input | The workflow's VAE, used once for calibration. | — |
| mask | optional input | Region to recolour (image or frames). | Default: the whole picture. |
| color | hex (#C03030) | Target colour. | — |
| mode | Type I (mean shift) / Type II (HSL shift) / Type I + II (Type I) | **Type I** moves the region's mean colour onto the target and keeps shading. **Type II** shifts hue, saturation and lightness at every position and keeps variation in hue. | Type I is the safer default. Type II gives a more even colour. |
| strength | 0–2 (0.6) | Fraction of the colour change applied on each steered step. | Applied over several steps, so 0.3–0.7 already lands close. Higher lands faster and can flatten the region. |
| start_percent, end_percent | 0–1 (0.0, 0.25) | Window, as fractions of the steps, that is steered. | A later end is stronger but flatter. The paper intervenes around 18% of the run. |
| lightness | on/off (on) | Also move lightness toward the target. | Off keeps the region's own brightness. |
| saturation | on/off (on) | Type II: also move saturation. | — |

On an audio-video latent only the video part is steered. Calibrating at run time means it works with any VAE (FLUX, Qwen-Image, LTX-2, H3, MOSS), not just the ones in the paper.

---------------------

### V2V-Zero Visual Prompt Encode

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/conditioning`. Prompts a model with a **picture** instead of words, through its own text encoder. This works on models whose text encoder is a vision-language model: Qwen-Image 2.1 (Qwen3-VL-8B), MiniMax H3 (Qwen3-VL), LTX-2 / LTX-2.x (Gemma 3 12B with its SigLIP vision tower) and MOSS-Image (Qwen3.5-9B). The paper only covers Qwen-Image; the LTX-2 and MOSS paths are our extension (AGPR-style encoder tunnelling), since their encoders can see images too. Following [V2V-Zero](https://arxiv.org/abs/2605.12271), the image goes through the VLM, and the VLM's final-layer states at the image tokens become the conditioning, with no adapter or training. Optionally the VLM first describes the image (its "reasoning") and those tokens' states are appended. Without an image, `page_text` is rendered as a page of text and used as the picture, which is the paper's setting. <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

<img src="docs/diagrams/v2v-zero-encode.svg" alt="V2V-Zero Visual Prompt Encode wiring diagram" width="100%">

**Example workflow:** [v2v-zero-encode.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/v2v-zero-encode.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| clip | input | A VLM text encoder that accepts images (Qwen-Image 2.1, H3, LTX-2's Gemma 3 or MOSS's Qwen3.5). | On LTX-2 and MOSS, '+ reasoning' keeps everything after the image (instruction and description), since their templates put the text after the picture. |
| image | optional input | The visual prompt. | — |
| mode | image states only / image states + reasoning / full sequence (image states + reasoning) | **image states only**: just the states at the image tokens (the paper's image-HS mode). **+ reasoning**: also the states of the VLM's own description (the paper's full mode). **full sequence**: the whole encoded sequence, template and instruction included. | + reasoning adds the VLM's reading of the picture and usually helps with text and layout. full sequence is closest to an ordinary text prompt with an image attached. |
| instruction | text | Text that goes with the image. The VLM reads it, but it is dropped from the output in the two image modes. | — |
| reasoning_tokens | 0–1024 (150) | Maximum length of the VLM's description. | The paper found 150–200 best. Needs an encoder checkpoint that can generate text; if it can't, the node falls back to image states only and says so. |
| seed | int (0) | Seed for generation (greedy, so it rarely matters). | — |
| page_text, page_size, font_size | optional (—, 768, 32) | Text to render as a page when no image is connected. | — |
| keep_template | optional, on/off (off) | Also keeps the chat-template rows around the image (not the instruction). | Template rows act as attention sinks. V2V-Zero drops them on Qwen-Image; dropping them gave the worst artifacts in VL-splice experiments on Z-Image. Try both. |
| visual_dropout | optional, 0–0.99 (0) | Drops this share of the image rows at random (template rows are never dropped). | A variety knob: about 0.75 keeps the subject, 0.85–0.95 reinterprets it loosely, 0.99 barely follows the picture. |
| norm_match, rescale | optional, off / auto / manual (off), 0.01–100 (1) | Rescales the image embeddings before the language model. **auto** matches the median norm of the text tokens; **manual** multiplies by `rescale`. | For faint or low-contrast pictures whose rows fade inside the encoder. [Conduit Gate Probe](#conduit-gate-probe) shows whether that happens and suggests a factor. |

Outputs: `conditioning` (use it as the positive), `page` (the image that was encoded, for checking) and `report` (how many image, template and text rows were kept, and any rescale applied). The default mode is now **image states + reasoning**, the paper's best setting (86.8% against 71.6% for image states alone). This node has been tested with small random-weight Qwen-Image 2.1 (Qwen3-VL), MOSS (Qwen3.5) and LTX-2 (Gemma 3 + SigLIP) encoders built for the test suite from ComfyUI's own code. The tensor plumbing is verified (the image rows are found and kept on all three, 256 rows per image on Gemma 3), but output quality on the real checkpoints is not, and the H3 path is untested. Whether LTX-2 and MOSS respond as well to image-token states as Qwen-Image does is an open question: that is the experiment.

---------------------

### VicoEdit Guider

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/guiders`. Edits an image without inverting it, after [VicoEdit](https://arxiv.org/abs/2604.04487). The run starts from the source latent instead of noise. At each step the guider noises the source several times, asks the model for the source prompt's velocity and for the target prompt's velocity on the same noisy pair, and moves the latent by the average difference. This is the FlowEdit path. Parts of the picture the edit doesn't touch cancel out, so they stay as they were. VicoEdit's additions are a context image in the target prompt (the edit model sees the subject) and a term that pulls everything outside the edit region back to the source. Your sampler is not used. The guider runs its own loop over the sigmas you give it. <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

<img src="docs/diagrams/vicoedit-guider.svg" alt="VicoEdit Guider wiring diagram" width="100%">

**Example workflow:** [vicoedit-guider.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/vicoedit-guider.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| positive | input | The edit: target prompt, ideally with the source as a context image (TextEncodeQwenImageEdit or the model's own edit encoder). | — |
| negative | input | Negative prompt for the target. | — |
| source_positive | input | A plain caption of the source image. | The closer it describes the source, the less the untouched areas drift. |
| source_negative | optional input | Negative prompt for the source. | Default: `negative`. |
| edit_mask | optional input | Where the edit may happen (white = edit). RefAM Segment's mask works here. | Without it the keep term is off and the whole image may change. |
| cfg | 0–100 (5.5) | CFG of the target prediction. | Higher makes the edit stronger and less faithful to the source. |
| cfg_source | 0–100 (1.5) | CFG of the source prediction. | The paper keeps it low. Raising it toward `cfg` weakens the edit. |
| samples | 1–8 (3) | Noise draws averaged per step. | More gives a steadier, less noisy edit and costs 2 model calls per draw per step. |
| skip_steps | 0–100 (3) | Steps skipped at the start of the schedule. | More keeps the layout and shapes of the source. Fewer allows larger changes. |
| keep_strength | 0–5 (0.5) | Pull of the area outside `edit_mask` back to the source. | Higher keeps the background closer to the source. 0 turns it off. |
| seed | int (0) | Seed of the noise draws. | — |

Feed the VAE-encoded source image as the sampler's latent. The paper's background term goes through the VAE decoder and its gradient. Here it is applied in latent space, which needs no backward pass and has the same effect on the masked area. The paper finds the edit region with ConceptAttention. This node takes a mask instead, so any segmenter works. Works on image and video latents. On an audio-video latent only the video part is held by the mask.

---------------------

### Divide-and-Denoise Guider

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/guiders`. Multi-subject prompts often merge subjects or drop one. [Divide-and-Denoise](https://arxiv.org/abs/2606.14756) gives each prompt (a "player") its own CFG prediction and, at every step, divides the latent between the players. Each player gets the places where its prompt makes the largest difference to the prediction. The division is a fair allocation: no player can take the whole picture, and the shares change smoothly from step to step. An optional background player takes the average of all prompts and fills the space no subject claims. <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

<img src="docs/diagrams/divide-denoise-guider.svg" alt="Divide-and-Denoise Guider wiring diagram" width="100%">

**Example workflow:** [divide-denoise-guider.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/divide-denoise-guider.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| positive_1, positive_2 | input | One prompt per subject, e.g. "a red sports car" and "a golden retriever". | — |
| positive_3, positive_4 | optional input | Up to two more subjects. | — |
| negative | input | Shared negative prompt. | — |
| model_2, model_3, model_4 | optional input | A different model for player 2, 3 or 4 (same latent space). | Default: `model` for every player. |
| cfg | 0–100 (4.0) | CFG of each player. | — |
| beta | 0.0001–1 (0.01) | Temperature of the allocation. | Lower gives hard borders between subjects. Higher gives soft blending. |
| fairness | on/off (on) | Keep each player's total share balanced. | Off lets the strongest prompt take most of the picture. |
| background_player | on/off (on) | Add the averaged player that takes unclaimed space. | Off divides the whole picture between the subjects. |
| blur | 1–31 (5) | Blur, in latent pixels, of the per-player utility maps. | Higher gives larger, smoother regions. 1 is no blur. |
| division_end | 0–1 (1.0) | Fraction of the steps during which the division is updated. After that it is frozen. | Lower fixes the layout early and lets the last steps refine it. |

The paper adds a gradient term that pushes the regions apart. It needs a backward pass through the model, so it isn't included. The division here uses the CFG difference of each player as its utility. Each player costs one more model call per step. On an audio-video latent the video part is divided and the audio part is the average of the players.

---------------------

### RefAM Segment (Attention Magnets)

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/conditioning`. Finds the region a phrase refers to ("the dog on the left") with no segmentation model, after [RefAM](https://arxiv.org/abs/2509.22650). The image is noised to one or two noise levels and the model runs once at each. The node reads the attention from image tokens to the phrase's text tokens. Diffusion models dump much of their text attention on stop words and padding. RefAM adds a few extra stop words and filler words ("attention magnets") to the prompt so that this attention goes there, then drops them and renormalises. What remains on the phrase is a clean heatmap. <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

<img src="docs/diagrams/refam-segment.svg" alt="RefAM Segment wiring diagram" width="100%">

**Example workflow:** [refam-segment.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/refam-segment.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| model, clip | input | The image or video model and its text encoder. | — |
| latent | input | The VAE-encoded image or video. | — |
| image | optional input | Only sets the output size. | Default: 16 pixels per latent token. |
| expression | text (the dog on the left) | The phrase to find. Stop words in it are ignored. | — |
| caption | text (empty) | A caption of the whole picture, placed before the expression. | The paper uses one. It helps when the phrase alone is ambiguous. |
| magnets | text (`. _ with to and pink a the …`) | The extra words that soak up attention. | Remove them to see the noisier heatmap without magnets. |
| noise_levels | list (0.59, 0.47) | Sigmas the image is noised to, one model pass each. | Higher levels read the layout, lower levels read detail. |
| blocks | auto / all / `12-27,3` | Transformer blocks read. | auto reads the middle-to-late blocks, where text attention is most localised. |
| threshold | 0–1 (0.5) | Heatmap level for the `mask` output. | Lower gives a larger mask. |
| seed | int (0) | Seed of the noise. | — |

Outputs: `heatmap` (normalised 0–1), `mask` (heatmap ≥ threshold) and `point`, the (x, y) of the heatmap's peak as JSON, for a SAM point prompt. The paper refines the result with SAM. This node outputs the point and leaves SAM to you. Supported: MOSS, Qwen-Image 2.1, LTX-2 (video-to-text cross-attention) and MiniMax H3. ACE-Step XL and YuE 2 don't expose their attention to ComfyUI's override, so the node stops with an error there.

---------------------

### Latent splatting

Six ideas that carry what a Gaussian splat does in a renderer (a primitive with a footprint, a covariance, an opacity and a depth order, composited front to back and resampled with the right filter) into the latent space of a diffusion model. The design notes and the reasoning behind each are in `research/Latent splatting concepts.md` of the project files. Two of them are options on existing nodes: **Moment Splat Attention** is `moment_rank` on [ESTRA Sparse Attention](#estra-sparse-attention), and the **Structure-Tensor Splat Lift** is the `aniso` filter of [Splat Resample Latent](#splat-resample-latent), [X0 Lift](#x0-lift-sampler) and [Progressive Canvas](#progressive-canvas-sampler). The other four are new nodes, below. All of them are tested on tiny random models only: the checks are exactness against the plain path, shapes, finite outputs and synthetic cases. Quality needs real renders.

**Moment Splat Attention (ESTRA `moment_rank`).** ESTRA represents every unselected key cluster by its mean key plus a scalar variance correction. With `moment_rank` > 0 each cluster is a Gaussian: its top-r covariance directions are found by power iteration, its logit for query q gets the second cumulant ½s²·qᵀΣq along those directions (clipped at `delta_max`), and its value is tilted toward the keys that query favours, μ_v + s·Σ_vk·q. So the representative is query-dependent, the way a splat's footprint depends on the view. On synthetic anisotropic clusters at density 0.02 the attention error fell from 0.309 (VCM) to 0.193, and from 0.366 to 0.209 with stronger anisotropy. Keep `delta_max` at 1: unclipped (4) the moments were worse than VCM.

**Structure-Tensor Splat Lift (`aniso` filter).** x0 is enlarged by splatting every source cell as an ellipse aligned with the local edge (from the structure tensor): long along the edge, narrow across it, and normalised by the summed weights. Edges stay sharp without bicubic's ringing. On edge scenes at 2× its error was 0.0275 against 0.0326 for bicubic and 0.0395 for EWA. On smooth random fields bicubic is still best (0.277 vs 0.321), so use `aniso` for content with clear edges.

---------------------

#### Prompt Splat / Prompt Splat Guider / Prompt Splats Preview

<!--zld-tags--><img alt="ZLD original" src="https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/conditioning` and `ZLD/sampling/guiders`. Regional prompting as splat compositing. Each **Prompt Splat** is a subject: a prompt with a soft elliptical footprint (centre, width and height at half strength, rotation), a peak opacity and a depth rank, chained into a list. In video an optional `path` keyframes the centre, size and angle over the clip (`t: cx, cy[, width, height, angle]`, t from 0 to 1), so the ellipse moves. Every step the **Prompt Splat Guider** runs each subject's prompt with CFG and composites the predictions front to back with transmittance, x0 = Σ T_k·α_k·G_k·x0_k + T_end·x0_global, with T_k = Π_(j<k)(1 − α_j·G_j). Where two subjects overlap, the front one occludes the back one; plain regional prompting averages them, which is where two-headed hybrids and swapped attributes come from. The global prompt fills whatever transmittance is left. <!--zld-tags-->Added in pack 1.0.0.<!--/zld-tags-->

`adaptive` makes the ellipse a prior rather than a mask. Per token, the evidence is where the subject's prediction differs from the global one (the DiffEdit localisation cue), standardised over the footprint and smoothed over steps. It moves the footprint's logit, so the opacity grows over the subject's real silhouette and fades over the rest of the ellipse. The footprint applies to the image or video stream. On audio-only latents (ACE-Step, YuE 2) it is 1D along time, and the audio stream of an AV model takes the global prompt. **Prompt Splats Preview** draws the splats as coloured ellipses with the same compositing, frame by frame, to check a layout or a path before sampling. Cost: 1 + subjects model calls per step, plus the negative.

Checks: the footprint is 0.5 at the stated size for any hardness, and a 90° rotation swaps width and height. The compositing occludes in depth order. Opacity 0, or a full-cover splat with the global prompt, equals CFGGuider to 1e-6. On a synthetic subject the adaptive opacity rose by 0.13 over the subject and fell by 0.32 on the rest of its ellipse. Runs on MOSS, Qwen-Image 2.1, H3, LTX-2 and ACE-Step.

<img src="docs/diagrams/prompt-splat-guider.svg" alt="Prompt Splat Guider wiring diagram" width="100%">

**Example workflow:** [prompt-splat-guider.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/prompt-splat-guider.json)

**Prompt Splat**

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| conditioning | CONDITIONING | The subject's prompt (its 'colour'). | — |
| cx | 0–1 (0.5) | Footprint centre, x (fraction of the width; for audio latents, of the length). | — |
| cy | 0–1 (0.5) | Footprint centre, y (fraction of the height). Ignored on audio latents. | — |
| width | 0.01–2 (0.4) | Footprint width where it falls to half strength (fraction of the canvas width). | — |
| height | 0.01–2 (0.6) | Footprint height where it falls to half strength (fraction of the canvas height). | — |
| angle | -180–180 (0.0) | Rotation of the ellipse in degrees (clockwise on screen). | — |
| opacity | 0–1 (1.0) | Peak opacity. 1 = fully covers what is behind it at its centre; lower lets the subjects behind and the global prompt show through. | Below 1 lets what is behind show through even at the centre. |
| depth | 0–99 (0) | Depth rank: lower is in front. Where two subjects overlap, the front one occludes the back one instead of averaging. | Lower = in front. |
| splats | ZLD_PROMPT_SPLATS (optional) | Chain earlier Prompt Splat nodes here. | — |
| path | text (optional) | Video only, optional motion path: one key per line, 't: cx, cy[, width, height, angle]' with t the fraction of the clip (0..1). Missing values keep the widget values; keys are linearly interpolated. | Empty = static footprint. |

**Prompt Splat Guider**

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| model | MODEL | The model to patch. | — |
| positive | CONDITIONING | Global / background prompt: whatever the splats leave uncovered (the transmittance that reaches the back). | — |
| negative | CONDITIONING | Negative prompt. | — |
| splats | ZLD_PROMPT_SPLATS | The chained Prompt Splat list. | — |
| cfg | 0–100 (4.0) | Guidance scale for every prompt (global and subjects). | — |
| hardness | 0.5–8 (1.0) | Footprint profile. 1 = Gaussian; higher = flatter top and sharper rim (same half-strength size). | Higher = flatter top, sharper rim. |
| adaptive | 0–4 (0.0) | Adaptive opacity: 0 = plain ellipses. Higher lets per-token evidence (where the subject's prediction differs most from the global one, DiffEdit-style) reshape each footprint toward the subject's real silhouette: the ellipse is the prior. | 0 = plain ellipses. 1 is a moderate reshaping; higher follows the evidence more and the ellipse less. |

**Prompt Splats Preview**

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| splats | ZLD_PROMPT_SPLATS | The chained Prompt Splat list. | — |
| width | 16–4096 (512) | Preview width in pixels. | — |
| height | 16–4096 (512) | Preview height in pixels. | — |
| frames | 1–1024 (1) | Frames to draw (>1 shows the motion paths). | — |
| hardness | 0.5–8 (1.0) | Footprint profile, as in the guider. | — |

---------------------

#### Flow Splat Consistency

<!--zld-tags--><img alt="ZLD original" src="https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/model_patches`. Temporal consistency for video by forward splatting x0 between frames. Each step, on the denoised video latent: latent motion between neighbouring frames is estimated by block matching (normalised 3×3 patch correlation within `search_radius`, with parabolic sub-cell refinement), forward and backward. Every cell of frame t is then splatted into frame t+1, and every cell of t+1 back into t. Each splat is an EWA footprint transported by the local Jacobian of the motion field, so a stretching or rotating surface keeps its shape. Where splats collide, a soft z-buffer puts the faster one in front (foreground usually moves more). A forward-backward check (t → t+1 → t must land home) and the splat coverage gate the result, so disoccluded or mismatched cells are left alone. Each frame's low band is then pulled toward the gated average of its two splatted neighbours. No model calls. A motion floor halves the pull until the clip's motion energy stays above `motion_floor` × what it was, and turns it off if that is not enough. <!--zld-tags-->Added in pack 1.0.0.<!--/zld-tags-->

Checks: block matching recovers integer and sub-cell shifts to within 0.02 cells. The splat of a moved frame reproduces the next frame with error 0.092 against 0.564 with no warp. The forward-backward confidence is 0.17 on background uncovered by a moving square, against 0.59 on static background. On a panning clip with per-frame colour flicker, four steps cut the flicker error from 0.555 to 0.337. Strength 0 is exact. Runs on H3 and LTX-2; image latents pass through unchanged.

<img src="docs/diagrams/flow-splat-consistency.svg" alt="Flow Splat Consistency wiring diagram" width="100%">

**Example workflow:** [flow-splat-consistency.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/flow-splat-consistency.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| model | MODEL | The model to patch. | — |
| strength | 0–1 (0.5) | How far each frame's low band moves toward its motion-compensated neighbours (per step, gated by confidence). | Higher = steadier, but can damp motion (the floor guards it). |
| search_radius | 1–8 (3) | Largest motion between neighbouring latent frames that block matching looks for, in latent cells. Raise for fast motion (costs (2R+1)^2 correlations). | Too small for the motion = the check fails and nothing is pulled. |
| footprint | 0.1–2 (0.5) | Splat footprint (cells) before it is stretched by the motion field's Jacobian. Larger = smoother, fills small holes. | — |
| band | 0–4 (1.0) | Gaussian blur (cells) defining the low band that is pulled. 0 = the full latent (strong, can smear detail); 1-2 = colour and shading only. | Higher = only colour and shading are stabilised; 0 also pulls texture. |
| fb_tolerance | 0.05–4 (0.5) | Forward-backward check: how far (cells) t -> t+1 -> t may miss home before a cell counts as occluded and is left alone. | — |
| speed_depth | 0–8 (1.0) | Soft z-buffer: where splats collide, faster-moving ones are in front (foreground). 0 = plain average. | — |
| sigma_min | 0–1 (0.1) | Off below this noise level. | — |
| sigma_max | 0–1 (0.9) | Off above this noise level. | — |
| motion_floor | 0–1 (0.8) | If the pull lowers the clip's motion energy below this share, it is halved until it does not. 0 = off. | — |

---------------------

#### Uncertainty Splat Noise

<!--zld-tags--><img alt="ZLD original" src="https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/samplers`. SAMPLER → SAMPLER. Every token gets an uncertainty, used as the footprint of the noise the sampler injects. Tweedie's second-order identity puts the posterior covariance of x0 at σ² times the denoiser's Jacobian. Two estimates: `history` takes the variance of each token's x0 prediction over the last few steps (free), and `probe` measures the change of x0 under a small random nudge, a finite-difference Jacobian-vector product (1 extra model call per step). The estimate is blurred by `footprint` and turned into a per-token gain (u / mean u)^(contrast/2), clipped to [`min_gain`, `max_gain`] and renormalised so the mean squared gain is 1 for each stream. The injected noise energy, and so the noise level, is unchanged on average. Confident tokens get less fresh noise and keep their detail; uncertain ones get more and can still change. <!--zld-tags-->Added in pack 1.0.0.<!--/zld-tags-->

It works with any k-diffusion sampler that takes a noise sampler: euler_ancestral, dpmpp_2m_sde, dpmpp_sde, er_sde and the other ancestral / SDE samplers. Deterministic samplers inject no noise, so they pass through unchanged and the log says so. The pack's own re-noise points (X0 Lift, Split Detail, the Recycler) are not wired to it yet. Checks: contrast 0 reproduces euler_ancestral exactly. On a synthetic model with a stable half and a jittery half, the gains were 0.31 and 1.36. Runs on MOSS, H3, LTX-2, ACE-Step and YuE 2 with both estimates.

<img src="docs/diagrams/uncertainty-splat-noise.svg" alt="Uncertainty Splat Noise wiring diagram" width="100%">

**Example workflow:** [uncertainty-splat-noise.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/uncertainty-splat-noise.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| sampler | SAMPLER | A stochastic sampler (euler_ancestral, dpmpp_2m_sde, er_sde, ...). Deterministic samplers inject no noise and pass through unchanged. | — |
| estimate | history / probe (history) | history: variance of each token's x0 prediction over the last steps (free). probe: change of x0 under a small random nudge, a finite-difference Jacobian (Tweedie covariance), 1 extra model call per step. | — |
| history | 2–8 (3) | Steps in the history estimate. | — |
| probe_size | 0.01–0.5 (0.1) | Probe nudge as a fraction of sigma. | — |
| contrast | 0–3 (1.0) | How strongly uncertainty shapes the noise: gain = (u / mean u)^(contrast/2). 0 = plain noise. | Higher = more noise moved from settled to unsettled tokens. |
| footprint | 0–8 (1.0) | Gaussian splat (latent cells) applied to the uncertainty map before it becomes a gain, so the gain is smooth. | Higher = smoother, region-level gains; 0 = per token. |
| min_gain | 0–1 (0.25) | Lowest per-token noise gain (confident tokens). | — |
| max_gain | 1–8 (2.5) | Highest per-token noise gain (uncertain tokens). | — |

---------------------

#### Splat Tokens

<!--zld-tags--><img alt="ZLD original" src="https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square"> <img alt="node v1.1.0" src="https://img.shields.io/badge/node%20version-1.1.0-57606a?style=flat-square"><details><summary>Update history</summary><ul><li><b>1.1.0</b> (2026-12-15): Krea 2 support.</li></ul></details><!--/zld-tags-->

`ZLD/model_patches`. Adaptive-footprint tokens. On merge steps, the calmest 2×2 token cells (lowest x0 change over the last step plus in-cell detail, ranked per frame) are each replaced by **one** token, so the model runs on fewer tokens: <!--zld-tags-->Added in pack 1.0.0.<!--/zld-tags-->

- **Input:** the cell's mean, made variance-preserving: x_m = mean(x) + σ·mean(ε̂) with ε̂ = (x − (1 − σ)·x0_hist)/σ. A plain mean would carry half the noise and look less noisy than its σ.
- **Position:** the mean of its members' RoPE positions, a fractional position at the cell centre (the Qwen-Image 2.1 and Krea 2 id tables, LTX-2's patchifier coordinates and H3's layout positions are all float).
- **Output:** the merged token's x0 is splatted back over the cell field with a tent footprint. Each member adds its own deviation from the cell mean, carried from history, and its velocity is rebuilt from its own x, so its noise stays exactly its own.

Unlike the [Checkerboard Splat Sampler](#checkerboard-splat-sampler), every region is computed every step, only at a coarser footprint where that is enough, so nothing goes stale. A cell splits again as soon as it moves or gains detail, because the ranking is redone each step. Merging runs only between `sigma_max` and `sigma_min` and outside the first and last full steps (layout must be settled first; merged tokens are out of distribution for the patch embedding). A DIFFUSION_MODEL wrapper, so any sampler and guider keep working. Families: Qwen-Image 2.1, LTX-2 (patch size 1, no keyframes) and MiniMax H3 (batch 1); others are returned unchanged.

Checks: the planner merges only calm cells. The merged noise variance is 0.81 with the correction against 0.20 for a plain mean (1 is the target). Consistent inputs splat back to the history exactly. Merged tokens reach the model at x.5 positions. With `merge_ratio` 0 the output is bit-identical to the plain model. At 0.5 the tiny models computed 78% of the video tokens over the run, with an 11–13% relative difference from the full run; on tiny random models that number says nothing about quality.

<img src="docs/diagrams/splat-tokens.svg" alt="Splat Tokens wiring diagram" width="100%">

**Example workflow:** [splat-tokens.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/splat-tokens.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| model | MODEL | The model to patch. | — |
| merge_ratio | 0–1 (0.5) | Share of 2x2 token cells merged into one token on merge steps (the calmest ones). 0.5 = about 37% fewer video tokens. | Higher = fewer tokens, more approximation. 0 = off (exact). |
| sigma_max | 0–1 (0.6) | Merging starts below this noise level (layout must be settled first). | Lower = merge later, safer. |
| sigma_min | 0–1 (0.05) | Merging stops below this noise level (the last steps run at full resolution). | — |
| full_first | 1–50 (2) | First steps always run at full token count (they also build the history). | — |
| full_last | 0–50 (1) | Last steps always run at full token count. | — |
| detail_weight | 0–5 (1.0) | Weight of in-cell detail against x0 change when ranking cells. Higher keeps textured cells split. | — |
| log_tag | text (empty, optional) | If set, each run appends a JSON summary of this node's own numbers to `output/zld_runs/<tag>.jsonl` for the comfy-compare runner ([run-log interface](RUNLOG.md)). | Empty = console only. |

---------------------

### CaP Pause Sampler / CaP Re-entry Sampler

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

The generic FlowEdit ports that exist (`raindrop313/ComfyUI_SD3_Flowedit`, `davidledo/ComfyUI_Generalized-FlowEdit`) do plain FlowEdit, not CaP's draft-initialised, masked, λ-blended render. <!--zld-tags-->Added in pack 1.0.0.<!--/zld-tags-->

`ZLD/sampling/samplers`. Code as Pixels generation mode ([arXiv 2612.17346](https://arxiv.org/abs/2612.17346)), following the official `t2i/engine.py`. The Pause Sampler runs the schedule to `pause_step` and hands out the one-step clean estimate x̂₀ there (decode it and edit it any way you like: ComfyUI image nodes, a paint-over, a script, an LLM code node; the paper uses a coding agent writing PIL / OpenCV). The Re-entry Sampler encodes the edited x̂₀, finds what changed (channel-mean pixel difference over 2/255, dilated by round(16·W/1024) px, max-pooled to the latent grid) and resumes: inside the mask x = (1−s) x₀_edit + s ε (fresh or reused noise), outside x = (1−s) x̂₀ + s ε̂, which is exactly the paused state when re-entering at the pause step. Optional ancestral steps right after re-entry (official human-edit default 2 steps, η 0.4) help a hard paste blend in. Paper steps: 15 / 25 / 34 / 42 of 50, steps 2–5 of 6 on MiniMax-H3-Image. Image models (FLUX.2 Klein, Qwen-Image, MOSS, FIBO 2, H3 image); audio-video latents are refused.

<img src="docs/diagrams/cap-pause-reentry.svg" alt="CaP Pause / Re-entry wiring diagram" width="100%">

**Example workflow:** [cap-pause-reentry.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/cap-pause-reentry.json)

**CaP Pause Sampler**

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| pause_step | 0–1000 (15) | Step whose clean estimate is handed out for editing. Paper: 15, 25, 34 or 42 of 50 (scale for other step counts); steps 2-5 of 6 on MiniMax H3 image. | Later = the layout is settled and edits are small corrections; earlier = the model re-renders more around the edit. |

**CaP Re-entry Sampler**

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| noise | NOISE | Seed for the fresh noise put into the edited region (eps_mode fresh). Use a RandomNoise node. | — |
| state | LATENT | state output of CaP Pause Sampler. | — |
| edited_image | IMAGE | The decoded x0 after your edit (same size as the decode, or resized to it). | — |
| reentry_step | -1–1000 (-1) | Step to resume from. -1 = the pause step (untouched latents stay exactly as they were). Earlier steps give the model more room to blend the edit; the paper's anchors are 10, 15, 20, 26, 31, 38 of 50. | Earlier than the pause step lets the edit blend in more (and changes the rest slightly, since it is re-noised from x0); -1 keeps everything outside the mask exact. |
| eps_mode | fresh / reuse (fresh) | Noise inside the edited region: fresh = new noise (lets the model re-render the edit), reuse = the run's own noise estimate (sticks closer to the pasted pixels). | fresh re-renders the edited area; reuse keeps closer to the pasted pixels. |
| threshold | 0.0–255.0 (2.0) | Pixel change (0-255 scale, channel mean) that counts as edited. Paper: 2. | Higher ignores small changes (resampling noise, JPEG); lower catches faint edits. |
| dilate_px | -1–256 (-1) | Grow the edit mask by this many pixels. -1 = paper rule, round(16 * width / 1024). | Larger gives the model a wider seam to blend; smaller keeps the edit tight. |
| sde_steps | 0–5 (0) | Ancestral (SDE) steps right after re-entry, which help the edit blend in (official code: 2 for human edits). Above 0 the run uses CaP's own Euler instead of the sampler input. | More = smoother blending of a hard paste, at the cost of a little drift in the edit. |
| eta | 0.0–0.8 (0.4) | SDE noise share (official code: 0.4). | Higher = more fresh noise in the SDE steps. |
| sde_region | mask / global (mask) | Where the SDE steps add noise. | — |
| mask | MASK (optional) | Use this pixel mask instead of the pixel difference. | — |

---------------------

### CaP Edit Latent / CaP Edit Sampler / CaP Composite

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

Code as Pixels editing mode, following the official `ti2i/renderer.py` (`unified_lambda`). CaP Edit Latent builds the start latent m((1−β) z_src + β z_draft) + (1−m) z_src from a source image and its pixel draft, with CaP's adaptive mask (16 px buffer for local edits, a 3 px seam and majority pooling when over half the image changed). The mask rides along as the latent's `noise_mask`, so ComfyUI resets everything outside it to the noised source on every step, which is the paper's per-step reset. CaP Edit Sampler denoises from `start_step` with x̂₀ = x̂₀_target + λ (z_src − x̂₀_source(x_src)), x_src = (1−s) z_src + s ε. That is CaP's v_eff = v_tar − λ (v_src − (ε − z_src)) written for x̂₀, so it works with any sampler: λ 0 is SDEdit from the draft, λ 1 is shared-noise FlowEdit. CaP Composite pastes the decoded edit over the source with an inward smoothstep feather (3 or 6 px), so untouched pixels stay bit-identical. Paper settings: FLUX.1 28 steps, source cfg 1.5, target 2–10; Qwen-Image 40 steps, source cfg 1.0, target 2.5–6; MiniMax-H3-Image 6 steps, cfg 1, λ 0 with the source and draft also given as native image conditioning. Not ported: the agent loop, GrabCut person / head regions, the face-preserving λ map and the official renderer's mid-run draft pull (an add-on in the code, not in the paper). <!--zld-tags-->Added in pack 1.0.0.<!--/zld-tags-->

<img src="docs/diagrams/cap-edit.svg" alt="CaP edit wiring diagram" width="100%">

**Example workflow:** [cap-edit.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/cap-edit.json)

**CaP Edit Latent**

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| source_image | IMAGE | The image being edited. | — |
| draft_image | IMAGE | The pixel draft: the source after your edit (code, paint-over, compositing...). | — |
| beta | 0.0–1.0 (0.8) | How much of the draft the start latent takes inside the mask: (1-beta) source + beta draft. Official code default 0.8. | Higher starts closer to the draft (keeps more of the edit); lower lets the source show through. |
| region | draft diff / global / mask input (draft diff) | draft diff: only what the draft changed is re-rendered (the rest is reset to the source every step). global: the whole image. mask input: the mask input. | global re-renders the whole image (no reset outside). |
| threshold | 0.0–255.0 (2.0) | Pixel change (0-255, channel mean) that counts as edited. Paper: 2. | Higher ignores small changes (resampling noise, JPEG); lower catches faint edits. |
| dilate_px | -1–256 (-1) | -1 = CaP's adaptive rule (16 px for local edits, 3 px when over half the image changed). | Larger gives the model a wider seam to blend; smaller keeps the edit tight. |
| mask | MASK (optional) | — | — |

**CaP Edit Sampler**

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| guider | GUIDER | Target guider (the edit prompt, target cfg). Paper: FLUX.1 2.0-10.0, Qwen-Image 2.5-6.0, H3 1.0. | — |
| sigmas | SIGMAS | The full schedule; start_step picks where the edit begins. | — |
| edit_latent | LATENT | edit_latent from CaP Edit Latent (start latent + mask). | — |
| source_latent | LATENT | source_latent from CaP Edit Latent. | — |
| start_step | 0–1000 (8) | Steps skipped at the start (higher = closer to the draft, lower = more freedom). | Higher keeps more of the draft and source; lower gives the model more freedom. |
| lam | 0.0–1.0 (0.3) | lambda: 0 = SDEdit from the draft (one model call per step), 1 = shared-noise FlowEdit anchored to the source trajectory (two calls). Official default 0.3; the paper fixes 0 on MiniMax H3. | Higher stays closer to the source structure (FlowEdit, 2 calls/step); 0 is plain SDEdit from the draft (1 call/step). |
| source_cfg | 0.0–30.0 (1.5) | cfg of the source pass (CFG-style guiders). Paper: 1.5 FLUX, 1.0 Qwen-Image. | Should match how the source would be generated; too high pushes the correction off. |
| source_positive | CONDITIONING (optional) | Prompt that describes the source image, for the lambda pass. Empty = the guider's own positive. | — |

**CaP Composite**

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| feather_px | -1.0–64.0 (-1.0) | Inner-rim smoothstep width. -1 = CaP's rule (3 px when the mask covers over half the image, else 6 px). | Wider hides the seam; narrower keeps more of the original pixels next to the edit. |

---------------------

### RoSIE Instance Editing

`ZLD/conditioning` + `ZLD/model_patches`. Edit several objects in one image at once, each with its own instruction, without training and without extra model calls, after [RoSIE (Don't Disconnect, Just Redirect)](https://arxiv.org/abs/2612.18495). After every transformer block, each image token's update is split into the mean over all image tokens and the token's own deviation. Only the deviation is **rotated**, keeping its length: tokens inside an instance turn away from what the source image's token did at the same place and towards the update of their target words, tokens near a neighbouring instance turn away from that instance, and background tokens turn towards the source. Rotating instead of adding is what keeps the edits from washing out.

Supported models: **FLUX.2 Klein 4B / 9B** (the paper's model), and ports to **Qwen-Image 2.1**, **Ideogram 4.6**, **FIBO 2** and **Krea 2**. On Klein both of the paper's prompt layouts work. On the others use one instruction for the whole image (the paper's LongCat-Image-Edit recipe). FIBO 2 reads its text only through Perceiver gist tokens and cross-attention, so it has no word rows and runs without the instruction term. On Qwen-Image 2.1 the native prefix cache switches off while the patch is on, because the hooks need the full sequence; the text and reference rows are causal and are never changed.

<img src="docs/diagrams/rosie.svg" alt="RoSIE wiring diagram" width="100%">

**Example workflow:** [rosie.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/rosie.json)

Connect the source image the way the model expects it (ReferenceLatent for Klein, Ideogram 4.6 and FIBO 2; TextEncodeQwenImage21 with the VAE for Qwen-Image 2.1). The paper's Klein settings are 4 steps without CFG. With CFG, only the conditional pass is steered. The paper leaves a few details open; this port takes the reference deviation over the source's own tokens, matches source and target tokens by position, area-downsamples the masks to the token grid, and scales strengths by the sampler's sigma.

---------------------

#### RoSIE Encode

<!--zld-tags--><img alt="node v1.1.0" src="https://img.shields.io/badge/node%20version-1.1.0-57606a?style=flat-square"><details><summary>Update history</summary><ul><li><b>1.1.0</b> (2026-12-15): Krea 2 support (Qwen3-VL text rows, reference tokens).</li></ul></details><!--/zld-tags-->

**Example workflow:** [rosie.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/rosie.json)

<!--zld-tags-->Added in pack 1.0.0.<!--/zld-tags-->

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| clip | CLIP | The model's text encoder. It finds each instance's target words by encoding the prompt three times (with a marker word before and after the words) and seeing which rows change, so it works through chat templates and padding. | — |
| masks | MASK batch | One mask per instance, in line order. | Tight masks keep the background term free to protect everything else. |
| mode | single instruction / per-instance prompts (single instruction) | single instruction: one edit prompt; the target words of each instance are found inside it. per-instance prompts: one prompt per line, each bound to its mask by an attention mask (Klein only). | Per-instance prompts give the cleanest separation on Klein (paper setting: empty global prompt, "Replace the [source] with [target]" per instance). |
| instruction | text | The edit prompt (single instruction, identical to what the model's own encode node gets) or one prompt per line. | — |
| target_phrases | text | One line per instance: the words that name the new content, e.g. `a red fox`. | An empty line turns the instruction pull off for that instance. |
| global_prompt | text (optional) | per-instance prompts: the prompt every token sees. | The paper leaves it empty. |
| conditioning | CONDITIONING (optional) | single instruction: the conditioning from the model's own encode node, passed through. | Without it the node encodes the instruction itself (text only). |
| images | IMAGE (optional) | Qwen-Image 2.1: the reference images given to TextEncodeQwenImage21, so the rows line up. | Not needed for the other models. |
| **outputs** | conditioning, plan, info | The conditioning, the RoSIE plan for RoSIE Steer, and the rows that were found. | — |

---------------------

#### RoSIE Steer

<!--zld-tags--><img alt="node v1.1.0" src="https://img.shields.io/badge/node%20version-1.1.0-57606a?style=flat-square"><details><summary>Update history</summary><ul><li><b>1.1.0</b> (2026-12-15): Krea 2 support; skips the reference term safely when the reference tokens are missing from a call.</li></ul></details><!--/zld-tags-->

**Example workflow:** [rosie.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/rosie.json)

<!--zld-tags-->Added in pack 1.0.0.<!--/zld-tags-->

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| model, plan | MODEL, ROSIE_PLAN | The edit model and the plan from RoSIE Encode. | — |
| reference_strength | 0–2 (0.25) | Turns edited tokens away from the source's update at the same place (× sigma). | Higher: the edit departs further from the source. Too high gives hazy, desaturated edits. |
| instruction_strength | 0–2 (0.2) | Turns edited tokens towards the update of their target words (not sigma-scaled). | Higher: stronger, more literal edits; too high fogs the region. The paper found quality does not rise steadily with strength. |
| separation_strength | 0–4 (0.9) | Pushes tokens near another instance away from that instance's mean update, fading over `tau` tokens (× sigma, first steps only). | Raise it when two neighbouring edits blend into each other. |
| background_strength | 0–2 (0.35) | Pulls background tokens towards the source's update (× sigma), fading in beyond `buffer`. | Higher: the background changes less. Lower it if edges look pasted in. |
| max_angle | 1–180° (90) | Cap on the total rotation of one token's update. | — |
| separation_steps | 0–100 (2) | Steps on which separation runs. | The paper uses steps 0 and 1 of 4; with more steps, scale it up. |
| tau, buffer, tau_b | (2, 1, 2) | Separation fade length, the no-pull band around instances, and the background fade-in, in tokens. | — |
| sigma_scaling | on | Scales the reference, separation and background strengths by sigma. | Off keeps them constant to the end. |
| regional_binding | on | Per-instance plans on Klein: each prompt only reaches its own region; the global prompt reaches everything. | Off lets every token see every prompt. |

---------------------

### Picture and sound prompts (AGPR)

Training-free ways to prompt a generator with a picture or a sound by sending it through the generator's own text encoder. [V2V-Zero Visual Prompt Encode](#v2v-zero-visual-prompt-encode) covers encoders that can already see images. The nodes below reach the models whose encoder cannot (Z-Image, FLUX.2 Klein), route a sound prompt to LTX-2.x's audio stream only, and measure the results ([Conduit Gate Probe](#conduit-gate-probe), [AGPR Likeness Score](#agpr-likeness-score)). None of them has been tested on the real checkpoints yet. The plumbing is checked on small random-weight encoders built from ComfyUI's own code.

---------------------

#### VL Splice Encode (Z-Image, Klein)

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/conditioning`. Z-Image and FLUX.2 Klein read prompts with a text-only Qwen3 language model. Qwen3-VL is the same language model family with a vision tower in front. This node loads only the vision tower and merger from a Qwen3-VL encoder file (the donor) and puts it in front of the generator's own Qwen3 weights, so the picture's tokens enter the encoder the generator was trained with. The idea and the Z-Image results come from the [Latent Scaffolding](https://somepago.github.io/posts/latent-scaffolding-series/) "VL splice" experiments; Klein is our extension. The donor must match the language model's width: Qwen3-VL-4B for Z-Image and Klein 4B (the FIBO 2 or Krea 2 encoder file), Qwen3-VL-8B for Klein 9B (the Qwen-Image 2.1 encoder file). <!--zld-tags-->Added in pack 1.0.0.<!--/zld-tags-->

<img src="docs/diagrams/vl-splice-encode.svg" alt="VL Splice Encode wiring diagram" width="100%">

**Example workflow:** [vl-splice-encode.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/vl-splice-encode.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| clip | input | Z-Image (Qwen3-4B) or Klein (Qwen3-4B / 8B) text encoder. | — |
| donor | file in text_encoders | Qwen3-VL encoder whose vision tower is borrowed. bf16, fp16 and fp8 files work; int8 does not. | A width mismatch stops with a message naming the donor size needed. |
| image | IMAGE | The picture prompt. A batch becomes several pictures in one prompt. | — |
| mode | picture only / picture + prompt (picture only) | **picture only**: the picture is the whole prompt. **picture + prompt**: picture and text in one sequence, so the text can see the picture. | — |
| prompt | text | Text for picture + prompt. | — |
| tap_offset | −30–0 (0) | Z-Image only: reads this many layers before the native tap. | About −10 (the blog's layer 24) keeps less pixel detail and gives more variation; earlier than about −26 gives artifacts. |
| rope_mode | vl mrope (theta 5e6) / vl mrope (base theta) / flat 1-D (base) | Positions for the spliced encoder: Qwen3-VL's own 3-D positions and frequency base, 3-D positions at the base model's base, or plain text positions. | Which works best is open. |
| deepstack | 0–2 (1) | Scale of Qwen3-VL's vision features added into the first language layers. | 0 turns them off (the base layers never saw them in training). |
| keep_template | on/off (on) | Keeps the chat-template rows. | On by default: removing these attention sinks gave the worst artifacts on Z-Image. |
| visual_dropout, seed | 0–0.99 (0), int | Drops this share of the image rows at random. | 0.75 keeps the subject with more variety; 0.85–0.95 reinterprets. |
| norm_match, rescale | off / auto / manual (off), 0.01–100 (1) | Rescales the picture's embeddings before the language model. | See [Conduit Gate Probe](#conduit-gate-probe). |
| make_negative | optional, on/off (off) | Encodes a blank grey picture through the same splice as the negative. | Off: the negative is the empty text prompt. |

Outputs: `positive`, `negative` and `report` (donor, rows kept by kind, positions and DeepStack used). Checks: the donor loads from a file containing only its vision weights, the spliced rows land at the image positions, the model's own settings are restored afterwards, and Klein's three-layer stack keeps its shape.

---------------------

#### LTX Media Prompt Encode

<!--zld-tags--><img alt="ZLD original" src="https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/conditioning`. Encodes a picture, a video clip or a sound clip through LTX-2.x's text encoder, with or without text. LTX-2.5's Gemma 4 encoder accepts images, video and audio directly; LTX-2.0 / 2.3's Gemma 3 accepts images only, and the node says so if a sound or video is connected. LTX-2.x reads every encoder layer, not only the last, so the whole encoder's reading of the media reaches the model. <!--zld-tags-->Added in pack 1.0.0.<!--/zld-tags-->

<img src="docs/diagrams/ltx-sound-prompt.svg" alt="LTX Media Prompt Encode and LTX Split Route wiring diagram" width="100%">

**Example workflow:** [ltx-sound-prompt.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/ltx-sound-prompt.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| clip | input | LTX-2.x text encoder. | — |
| image / video / audio | optional inputs | The media prompt. Video arrives as a frame batch and is sampled at one frame per second. | Audio and video need Gemma 4. |
| prompt | text | Text that goes in with the media. | — |
| keep | full sequence / media + template / media only (full sequence) | Which rows are kept: everything, everything but your text, or only the media rows. | — |
| visual_dropout, seed | 0–0.99 (0), int | Drops this share of the image or video rows (audio rows are kept). | — |
| norm_match, rescale | off / auto / manual (off), 0.01–100 (1) | Rescales the media embeddings before the language model. | — |
| fps | 1–120 (24) | Frame rate of the video input. | — |

Output: `conditioning` and `report`. Not yet checked: whether the released LTX-2.5 encoder file includes the audio projector. If it does not, the audio input fails with a clear message.

---------------------

#### LTX Split Route

<!--zld-tags--><img alt="ZLD original" src="https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/conditioning`. LTX-2.x projects the encoder output into two separate streams, one read by the video blocks and one by the audio blocks. This node builds a positive whose video stream comes from one conditioning and whose audio stream comes from another. A sound prompt can then shape only the soundtrack while your text prompt keeps the picture. <!--zld-tags-->Added in pack 1.0.0.<!--/zld-tags-->

**Example workflow:** [ltx-sound-prompt.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/ltx-sound-prompt.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| model | MODEL | The LTX-2.x model; its caption connectors are run here. | — |
| video_positive | CONDITIONING | Conditioning for the picture (your text prompt, or text + image). | — |
| audio_positive | CONDITIONING | Conditioning for the soundtrack, e.g. LTX Media Prompt Encode with a sound clip. | — |

Output: `positive` (use it as the positive in place of the text conditioning) and `report`. The two streams are length-matched with the connector's own register rows. Check: on a small random-weight model, the video half equals the video conditioning's projection exactly and the audio half equals the audio conditioning's.

---------------------

### RefKV Look-Ahead Edit

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/samplers`. Training-free text editing for rectified-flow models, after [Reference key and value guidance with latent look-ahead](https://arxiv.org/abs/2612.19179). The source latent is first inverted with the source prompt; the inversion records its states and the image keys and values of every attention call. Then the edit prompt is sampled from the inverted noise with two additions: <!--zld-tags-->Added in pack 1.1.0.<!--/zld-tags-->

1. **Reference K/V guidance.** Each image query also reads the source image's keys and values. Its text share of the attention is kept as it was, and only the image part is moved toward the source by `alpha`, so the text still steers the edit.
2. **Look-ahead.** After every step a short virtual rollout of `horizon` steps is compared with the inverted source state at the same time, and a small correction capped at `rms_cap` of the latent's RMS pulls the edit back toward the source. No masks are needed.

There is no official code; this follows the paper. The paper does not say which attention blocks it guides, so `kv_calls` and `kv_until` expose that. K/V guidance works on FLUX.1 / Kontext, FLUX.2 Klein, Krea 2, Qwen-Image 2.1 (its causal text prefix is handled), FIBO 2 and Ideogram 4.6. Other flow models (MOSS, Wan, LTX-2, MiniMax H3) run the inversion and look-ahead only. Checks, tiny random models only: the guided attention matches the paper's equation to 1e-7; the edit runs on Klein, Krea 2, Qwen-Image 2.1, FIBO 2, MOSS and H3; with the edit prompt equal to the source prompt, look-ahead cut the reconstruction error from 0.548 to 0.352.

<img src="docs/diagrams/refkv-look-ahead-edit.svg" alt="RefKV Look-Ahead Edit wiring diagram" width="100%">

**Example workflow:** [refkv-look-ahead-edit.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/refkv-look-ahead-edit.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| model | MODEL | A flow model (see above for which get K/V guidance). | — |
| source_positive | CONDITIONING | Prompt describing the source image, used for the inversion. | — |
| edit_positive | CONDITIONING | Prompt describing the edited image. | — |
| source_latent | LATENT | The VAE-encoded source image. | — |
| sigmas | SIGMAS | One Euler grid shared by the inversion and the edit (paper: 15 steps). | A lower start (denoise < 1) inverts only part of the way and keeps more of the source. |
| alpha | 0.0–1.0 (0.25) | Reference K/V strength: share of each image query's image-attention output taken from the source. | 0 = off. Higher keeps identity and layout, can block the edit. |
| beta | 0.0–1.0 (0.10) | Look-ahead strength. | 0 = off. Higher keeps more background, can mute the edit. |
| horizon | 0–10 (2) | Virtual rollout length in steps. Each step costs this many extra model calls. | 0 = off. |
| rms_cap | 0.0–1.0 (0.10) | The look-ahead correction is scaled down to at most this share of the latent's RMS. | — |
| cfg_inversion / cfg_edit | 0–30 (1.0 / 1.0) | CFG during the inversion and the edit (1 = none, as for guidance-distilled models). | Above 1 needs `negative`. |
| negative | CONDITIONING (optional) | Needed only for CFG above 1. | — |
| kv_calls | text (all, optional) | Which attention calls get K/V guidance, counted from 0 through one forward pass, e.g. `0-18` or `5,7,9-12`. | Fewer calls = less cache memory, weaker guidance. |
| kv_until | 0.0–1.0 (1.0, optional) | Share of the edit steps, from the start, that use K/V guidance. | Lower = later steps edit freely. |
| offload_cache | on / off (on, optional) | Keep the source K/V cache in system RAM. | Off = faster, uses GPU memory. |

Outputs: `latent` (the edited latent) and `report`.

---------------------

### Box World Regions (per-box LoRAs)

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/conditioning`. Per-box captions and LoRAs for still images on MOSS-Image and Krea 2, laid out in the [Box World Planner](#box-world-planner). Each box seen by the plan's camera at `frame` becomes a region: its label is the caption, and the LoRAs set in the planner (or in `box_loras`) apply only inside it. A character LoRA lands on the person box, a prop LoRA on the bench, and the model still runs once per step. The engine is [Stagehand](https://github.com/Asaghon/ComfyUI-Stagehand) (MIT), included in the pack. A LoRA is applied per token, only to the image tokens under its box and the prompt tokens of that box's caption. `separation` stops one box from reading another box's caption, so two characters stay two characters. With `follow_bodies`, a few steps in the unfinished picture is segmented and each person box's LoRAs move from the box into the body outline. <!--zld-tags-->Added in pack 1.4.0.<!--/zld-tags-->

Boxes are projected through the plan's camera, so moving the camera in the planner re-frames the regions. With occlusion on, a box's region is only its visible part. They are ordered back to front. MOSS-Image reads the boxes as its layout JSON. Krea 2 cannot, so the captions are written in words, every token reads every caption for the first `plan_steps`, and each caption is then held inside its box for the `placement` share of steps. In the planner, a box's **Kind** (character / object) and **LoRAs** (`name:strength`, one per line) are set in the properties panel; boxes whose label names a person count as characters. Backdrop image cards are left out unless they have a label.

<img src="docs/diagrams/box-world-regions.svg" alt="Box World Regions wiring diagram" width="100%">

**Example workflow:** [box-world-regions.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/box-world-regions.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| model | MODEL | MOSS-Image or Krea 2. LoRAs for the whole picture can go on it before this node. | — |
| clip | CLIP | Qwen3.5 9B as type moss_image (MOSS) or Qwen3-VL 4B as type krea2 (Krea 2). | — |
| plan | BOX_PLAN | From Box World Planner. | — |
| frame | 0–100000 (0) | Which frame of the plan's camera path the boxes are projected from. | — |
| width, height | 256–4096, step 16 (1024) | Picture size. | — |
| scene | text | The whole picture: setting, light, style. Each box adds its own caption. | — |
| negative | text | Negative prompt. | — |
| separation | 0–1 (1.0) | How strictly a box ignores the other boxes' captions. | 1 keeps characters apart; lower if they should look alike or interact. |
| softness | 0–256 px, step 16 (0) | Blend LoRAs over this many pixels at box edges. | Higher = softer seams, more LoRA bleed. |
| follow_bodies | on / off (on) | After scan_step steps, segment people and move each person box's LoRAs into the body mask. | YOLO needs the `ultralytics` package and a person segmentation model (e.g. `person_yolov8m-seg.pt`) in `models/ultralytics/segm`; SAM 3.1 needs its checkpoint in `models/checkpoints`. Without them the boxes are used. |
| scan_step | 1–50 (2) | Step at which people are segmented. | — |
| draft | on / off (off) | Render up to the scan as a draft, then restart with the body masks from step 1. | Costs scan_step extra steps; cleaner LoRA edges. |
| segmenter | YOLO / SAM 3.1 | YOLO runs on the CPU; SAM 3.1 keeps people who touch apart better. | — |
| occlusion | on / off (on) | A box's region is its visible part (nearest face wins). | Off = the whole projected box. |
| box_loras | text (optional) | One line per box: `box id or label: lora.safetensors:0.8, other.safetensors`; `scene: ...` for the whole picture. | Wins over the planner's LoRAs. |
| only_boxes | text (optional) | Comma-separated box ids to use. | Empty = every visible box. |
| scene_scope | everywhere / outside (everywhere) | Where scene LoRAs apply. | — |
| plan_steps | 0–20 (2) | Krea 2: first steps in which every token reads every caption. | — |
| placement | 0–1 (0.5) | Krea 2: share of steps during which a caption can only appear inside its box. | Higher = tighter placement, stiffer composition. |
| prompt_style | words / bbox tags (words) | Krea 2 prompt: positions in words, or bbox tags (only for the community Krea 2 BBOX model). | — |
| batch_size | 1–64 (1) | Latent batch. | — |
| **outputs** | model, positive, negative, latent, masks, prompt | Feed a KSampler; masks = one region per box; prompt = the full prompt text. | — |

---------------------

### Residue-Free Edit Guider (Dual-PAG)

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/guiders`. Edits a picture or video by its captions, without inversion or a reference input, and clears the two usual leftovers: traces of the old object, and a background that drifts. <!--zld-tags-->Added in pack 1.5.0.<!--/zld-tags-->

- **Leftovers.** [Dual-PAG](https://arxiv.org/abs/2612.36471) adds two perturbed-attention passes to FlowEdit. One takes the old object's structure out of the edited region (`remove_source`), the other builds the new one (`build_target`).
- **Background.** `calm_background` slows changes outside the edited region in the later steps, the exterior damping of [DriftRect](https://arxiv.org/abs/2612.37181). It costs nothing. DriftRect does not publish its settings, so the defaults are this pack's.

Connect the source latent as `latent_image`. The guider runs its own loop, so the sampler input is not used. Each step takes up to six model calls: two captions with CFG, plus one for each of the two corrections. Tested on tiny random models, not yet on real checkpoints.

<img src="docs/diagrams/residue-free-edit-guider.svg" alt="Residue-Free Edit Guider wiring diagram" width="100%">

**Example workflow:** [residue-free-edit-guider.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/residue-free-edit-guider.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| model | MODEL | Any flow model, image or video. No reference input is needed: the source is read from its latent and caption. | — |
| positive | CONDITIONING | Caption of the result you want. | — |
| negative | CONDITIONING | Negative prompt. | — |
| source_positive | CONDITIONING | Caption of the source as it is. Keep both captions the same apart from the change. | — |
| cfg | 0–100 (6) | CFG of the target caption. | Paper: 6. Higher = stronger edit. |
| cfg_source | 0–100 (3) | CFG of the source caption. | Paper: 3. |
| start_percent | 0–1 (0.3) | Share of the steps skipped at the noisy end. | 0.3 = the paper's last 35 of 50 steps. Lower = larger changes of shape, less of the source kept. |
| remove_source | 0–5 (0.6) | Takes the old object's structure out of the edited region. | 0 = off (saves one model call per step). Paper: 0.6 for plain FlowEdit, 0.1 to 0.3 on methods that already protect the source. |
| build_target | 0–5 (0.8) | Strengthens the new object's structure in the edited region. | 0 = off (saves one model call per step). Paper: 0.5 to 0.8. |
| calm_background | 0–1 (0) | Slows down changes outside the edited region in the later steps, against drifting backgrounds. | 0 = off; about 0.6 is a reasonable start. Costs nothing. |
| seed | 0–2^64 (0) | Random seed. | — |
| source_negative | CONDITIONING, optional | Negative of the source pass. | Empty = the same negative. |
| edit_mask | MASK, optional | Where the edit may happen. | Empty = found from the difference between the two captions. |
| blocks | text (auto), optional | Blocks whose self-attention is switched off for the comparison pass. auto = 47 to 67% of the depth, the paper's blocks 14, 16, 18, 20 of 30. | — |
| mask_threshold | 0–1 (0) | 0 = the correction fades smoothly with the size of the edit. | Above 0 = a hard region where the edit is at least this share of its maximum. |
| calm_from | 0–1 (0.5) | Share of the edit after which calm_background sets in; it then grows to full strength at the end. | — |
| region_quantile | 0–1 (0.8) | Automatic region for calm_background: the strongest 1 - this share of the picture counts as edited. | Lower for large edits. |
| region_grow | 0–64 (2) | Latent cells added around the automatic region. | — |
| region_blur | 0–32 (1.5) | Softness of the region's edge, in latent cells. | — |
| **outputs** | GUIDER | Connect to SamplerCustomAdvanced. | — |

---------------------

### Reference Gain (FaceRoute)

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/model_patches`. Makes an edit model look harder at its reference images, for closer likeness of people, products and characters. [FaceRoute](https://arxiv.org/abs/2612.30379) multiplies the attention from the new picture to the reference by a constant, in every layer and step; which parts of the reference matter relative to each other stays the same. With `reference_mask` only a face or subject is strengthened, and less of the reference's background comes along. <!--zld-tags-->Added in pack 1.5.0.<!--/zld-tags-->

It works on FLUX Kontext, FLUX.2, Klein, Qwen-Image-Edit, Qwen-Image 2.1, Krea 2, Ideogram 4.6 and MiniMax H3. Chain several nodes to give each reference its own gain and mask. It needs no attention mask on the model side, so fast attention backends stay usable, and there are no extra model calls. In the paper a higher gain also raises plain copying (same pose, same light), so go up in small steps. Tested on tiny random models, not yet on real checkpoints.

<img src="docs/diagrams/reference-gain.svg" alt="Reference Gain wiring diagram" width="100%">

**Example workflow:** [reference-gain.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/reference-gain.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| model | MODEL | An edit / reference model: FLUX Kontext, FLUX.2, Klein, Qwen-Image-Edit, Qwen-Image 2.1, Krea 2, Ideogram 4.6 or MiniMax H3. | — |
| gain | 0.1–10 (1.5) | How much more the picture attends to the reference. | 1 = unchanged. 1.5 = the paper's setting. 2.5 = stronger likeness, more copying of pose and light. Below 1 = looser use of the reference. |
| reference | 0–32 (0) | Which reference image: 0 = all, 1 = the first, 2 = the second ... Chain several nodes to give each its own gain or mask. | — |
| start_percent | 0–1 (0) | Where in the run it begins. | The paper uses the whole run. |
| end_percent | 0–1 (1) | Where in the run it stops. | — |
| reference_mask | MASK, optional | Limits the gain to a part of the reference, such as a face box or a subject mask (same framing as the reference image). Less background is carried over. For a reference video, one mask per frame or a single mask for all. | — |
| **outputs** | MODEL | The patched model. | — |

---------------------

### Image Key Steering

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/conditioning`. Many edit models read the reference picture through a vision-language text encoder. In the deep layers of such encoders the attention keys of image tokens look almost the same for every picture. [Image Key Steering](https://arxiv.org/abs/2612.36056) scales up the part that is particular to yours: k' = μ + strength · (k − μ), with μ the average key over some unrelated pictures (`calibration_images`). <!--zld-tags-->Added in pack 1.5.0.<!--/zld-tags-->

The paper tests picture questions, where the gains are small, and does not test image editing. Treat this as an experiment and judge it by eye on the same seed. Tested on tiny random models, not yet on real checkpoints.

<img src="docs/diagrams/image-key-steering.svg" alt="Image Key Steering wiring diagram" width="100%">

**Example workflow:** [image-key-steering.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/image-key-steering.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| clip | CLIP | A text encoder that reads pictures (the Qwen-VL encoders of Qwen-Image-Edit, Qwen-Image 2.1, MiniMax H3, Krea 2 and others). | — |
| strength | 0–5 (1.2) | How strongly attention follows what is particular about your picture. | 1 = unchanged. The paper uses about 1.1 to 1.3. |
| layer_start | 0–1 (0.75) | First layer, as a share of the encoder's depth. Only deep layers should be changed: 0.75 = the paper's layer 21 of 28. | — |
| layer_end | 0–1 (1) | Last layer, as a share of the depth. | — |
| calibration_images | IMAGE, optional | A batch of unrelated pictures (16 to 32 varied photos are plenty) that show the encoder what all pictures have in common. Strongly recommended. | Without them each picture is compared with its own average, which is not the paper's method. |
| **outputs** | CLIP | The patched text encoder. | — |

---------------------

### Donor View (Camsistency)

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/model_patches`. When you show one scene from several cameras, whatever the original does not show is invented afresh each time. [Camsistency](https://arxiv.org/abs/2612.37715) fixes that without training: a new view also gets an earlier one, the *donor*. Parts the original cannot explain, but the donor can, follow the donor; everything else follows the original. <!--zld-tags-->Added in pack 1.5.0.<!--/zld-tags-->

**Use:** make the first new view as usual. For the second, attach the original as reference 1 and the first view as reference 2, and add this node. At every step it measures how much each part of the picture attends to the original, splits the parts into shown and not shown, and routes attention accordingly in the next step. It is one model call per step, where the paper runs two copies of the model.

It works on FLUX Kontext, FLUX.2, Klein, Qwen-Image-Edit, Qwen-Image 2.1, Krea 2, Ideogram 4.6 and MiniMax H3 (pictures and reference videos). The paper uses camera-controlled video models that ComfyUI does not have, so `layer` may need tuning per model. Tested on tiny random models, not yet on real checkpoints.

<img src="docs/diagrams/donor-view.svg" alt="Donor View wiring diagram" width="100%">

**Example workflow:** [donor-view.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/donor-view.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| model | MODEL | A model that takes reference pictures (or reference videos on MiniMax H3). | — |
| source_reference | 1–16 (1) | Which reference is the original you re-shoot, in the order they were attached. | — |
| donor_reference | 1–16 (2) | Which reference is the view you already made. Only what the original does not show is taken from it. | — |
| layer | 0–1 (0.62) | Where the model is asked what the original shows, as a share of its depth. | The paper picked it per model: 0.60 to 0.64 on two models, 0.93 on a third. |
| min_separation | 0–20 (2) | Single pictures only: how clearly 'shown' and 'not shown' must differ before anything is taken from the donor (Ashman's D). | Lower = the donor is used more often. Videos compare each frame with the first one instead. |
| start_percent | 0–1 (0) | Where in the run it begins. | — |
| end_percent | 0–1 (1) | Where in the run it stops. | — |
| **outputs** | MODEL | The patched model. | — |

---------------------

### Panorama Guider / Panorama Decode (SphereSplint)

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/guiders` and `ZLD/latent`. Full 360 × 180 degree panoramas, pictures or video, from an ordinary flow model, after [SphereSplint](https://arxiv.org/abs/2612.30847). Flat views cover the whole sphere and are denoised together. After every step their clean estimates are fitted to one picture on the sphere, while the noise is kept separately on a much finer grid, so it stays proper noise in every view. That avoids the blur of methods that average noisy views. The cameras turn a little between the early steps, so no border stays in one place. <!--zld-tags-->Added in pack 1.5.0.<!--/zld-tags-->

The empty latent sets the size of one view, not of the panorama. A step runs the model once per view (22 or 14 times), twice that when `cfg` is above 1. `upper`, `lower`, `zenith` and `nadir` take their own prompts, which keeps the horizon from repeating overhead. **Panorama Decode** decodes the views and blends them into one equirectangular picture.

The paper trains a small resampling network per VAE and has not released it. This version uses plain interpolation instead, which loses some fine detail while the cameras turn; a higher `freeze_level` keeps more. Models with sound (LTX-2, MiniMax H3 with audio) are not supported. Tested on tiny random models, not yet on real checkpoints.

<img src="docs/diagrams/panorama.svg" alt="Panorama Guider and Decode wiring diagram" width="100%">

**Example workflow:** [panorama.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/panorama.json)

**Panorama Guider**

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| model | MODEL | A text-to-image or text-to-video flow model: FLUX, Klein, Qwen-Image, Krea 2, Wan and similar. | — |
| positive | CONDITIONING | What you see looking straight ahead, all around the horizon. | — |
| cfg | 0–30 (1) | Ordinary CFG scale. | — |
| rig | 22 views of 60 degrees (paper) / 14 views of 90 degrees (faster) (22 views of 60 degrees (paper)) | The flat views that cover the sphere. | More, narrower views give more detail and less distortion. |
| freeze_level | 0–1 (0.6) | The cameras turn a little after every step above this noise level, which hides the borders between views, then stop so that fine detail survives. | Paper: FLUX.1 0.60, Wan 2.2 0.80, FLUX.2 0.88. |
| views_at_once | 1–22 (1) | Views sent to the model together. | Higher is faster when memory allows. |
| negative | CONDITIONING, optional | Needed when cfg is above 1. | — |
| upper | CONDITIONING, optional | What the views tilted upwards show, e.g. 'treetops against a night sky'. | Empty = the main prompt. |
| lower | CONDITIONING, optional | What the views tilted downwards show, e.g. 'forest floor seen from above'. | — |
| zenith | CONDITIONING, optional | Straight up. | Empty = the upper prompt. |
| nadir | CONDITIONING, optional | Straight down. | Empty = the lower prompt. |
| field_of_view | 0–120 (0) | Field of view of each view's shorter side, in degrees. | 0 = the rig's own. |
| turn | 0–45 (10) | How far the cameras turn after a step, in degrees. | — |
| noise_cells | 6–128 (16) | Noise cells per latent pixel. | More makes the noise that overlapping views share agree better, for more memory. Lower it for video. |
| **outputs** | guider, panorama | The guider for SamplerCustomAdvanced, and the camera data Panorama Decode needs. | — |

**Panorama Decode**

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| samples | LATENT | The views sampled with Panorama Guider. | — |
| vae | VAE | The model's VAE. | — |
| panorama | ZLD_PANORAMA | From Panorama Guider. | — |
| width | 256–16384 (4096) | Width of the panorama; it is half as high. | — |
| **outputs** | IMAGE | The equirectangular picture, or one per video frame. | — |

---------------------

### Identity Link Bias (FreeID)

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/model_patches`. Keeps a face like its reference picture, after [FreeID](https://arxiv.org/abs/2612.43222). In a middle block it finds which generated tokens draw the eyes, nose and mouth, and which reference tokens they look at. In every layer it then strengthens only those links, by exactly as much as is needed to move the result a small fixed distance. No training, and no change anywhere else in the picture. <!--zld-tags-->Added in pack 1.7.0.<!--/zld-tags-->

Connect ComfyUI's MediaPipe Face Landmarker, or one painted mask per feature, which also works for animals and objects. The paper tests FLUX.2 and LongCat; on the other models listed under `model` it is an experiment. Tested on tiny random models, not yet on real checkpoints.

<img src="docs/diagrams/identity-link-bias.svg" alt="Identity Link Bias (FreeID) wiring diagram" width="100%">

**Example workflow:** [identity-link-bias.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/identity-link-bias.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| model | MODEL | A model that sees its reference picture in the attention: FLUX Kontext, FLUX.2, Klein, Qwen-Image-Edit, Qwen-Image 2.1, Krea 2, Ideogram 4.6, MiniMax H3. | — |
| strength | 0–1 (0) | How far each face token is moved towards the reference in every layer. | 0 = automatic, 1.5 / (blocks x steps), which is about 0.02 for Klein at 4 steps. Higher = more alike, then a pasted look. |
| key_share | 0.1–1 (0.8) | Which part of a face token's attention to the reference picks the tokens it is tied to. | Lower = only the strongest matches; higher = a wider area of the reference. |
| reference | 1–16 (1) | Which reference picture holds the face, in the order they were added. | — |
| face_landmarks | FACE_LANDMARKS, optional | From ComfyUI's MediaPipe Face Landmarker, run on the reference picture at the shape it is encoded in. | — |
| keypoint_masks | MASK, optional | Instead of landmarks: a batch of masks on the reference picture, one per feature (left eye, right eye, nose, mouth). Also works for animals and objects. | — |
| face | 0–31 (0) | Which detected face, when there are several. | — |
| match_block | -1–200 (-1) | The block whose attention finds the face. | -1 = the middle one. |
| start_percent | 0–1 (0) | Where in the run the bias begins. The first step only looks for the face. | — |
| end_percent | 0–1 (1) | Where it ends. | — |
| **outputs** | MODEL | The patched model. | — |

---------------------

### Split-GN VAE Decode

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/latent`. Stops the background from changing colour when you edit a picture several times. Part of that drift comes from the VAE: its decoder normalises over the whole picture, so an edit in one corner shifts every other pixel. After [CausalFlow](https://arxiv.org/abs/2612.43195), everything outside the edit is decoded with the statistics of the source picture. <!--zld-tags-->Added in pack 1.7.0.<!--/zld-tags-->

What counts as edited is read from the difference between the two latents, plus your `mask`. For a chain of edits, feed `edited` into the next turn's `mask`. It works on VAEs with GroupNorm (SDXL, SD3, Flux, FLUX.2). Wan, Qwen-Image, LTX-2 and MiniMax H3 have no such leak and get their ordinary decode. The paper's other half, which changes the editing itself, is not part of this node.

<img src="docs/diagrams/split-gn-vae-decode.svg" alt="Split-GN VAE Decode wiring diagram" width="100%">

**Example workflow:** [split-gn-vae-decode.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/split-gn-vae-decode.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| samples | LATENT | The edited picture. | — |
| source_latent | LATENT | The picture before the edit, encoded at the same size. | — |
| vae | VAE | A picture VAE with GroupNorm in its decoder: SDXL, SD3, Flux, FLUX.2. Others have no such leak and get their plain decode. | — |
| low | 0–2 (0.12) | Latent change below which a place counts as untouched. Raise it when the background still shifts, lower it when a soft edit loses its edge. | — |
| ramp | 0.01–2 (0.15) | How gradually a place goes from untouched to edited above that. | — |
| source_detail | 0–1 (1) | With source_image: how much of the fine detail that the VAE loses is put back where nothing changed. | — |
| tile | 0–512 (0) | Tile size in latent cells for less memory. | 0 = the whole picture at once. |
| mask | MASK, optional | Where the edit is. Added to what the latents show. | — |
| source_image | IMAGE, optional | The original pixels, for source_detail. | — |
| **outputs** | image, edited, report | The picture, the mask of what counts as edited, and a summary. | — |

---------------------

### LumiOmini: change the lamps in a photo

`ZLD/conditioning`. Switch lamps in an indoor photo on or off, dim them, tint them or move them, with [LumiOmini](https://arxiv.org/abs/2612.43471). The light of each lamp is worked out on four planes of the depth map, before and after the change, and FLUX.2 [klein] base 4B with the authors' LoRA redraws the photo.

Put `lumiomini_g2_ft.safetensors` from [jiuhao/LumiOmini](https://huggingface.co/jiuhao/LumiOmini) (Apache-2.0) in `models/loras`. Connect ComfyUI's Depth Anything 3 node. Sample with `cfg` 1 and euler, using the sigmas from the node.

The nodes follow the released weights where these differ from the paper and the public code. One small step of the paper, a shift of the starting noise, needs a matrix that wasn't published and is left out. The released weights load completely; a full run with the 4B model has not been tested yet.

<img src="docs/diagrams/lumiomini-relight.svg" alt="LumiOmini: change the lamps in a photo wiring diagram" width="100%">

**Example workflow:** [lumiomini-relight.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/lumiomini-relight.json)

---------------------

#### LumiOmini Lamp

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

One lamp each. To switch a lamp off, turn off `on_after`; to add a new one, turn off `on_before`. <!--zld-tags-->Added in pack 1.7.0.<!--/zld-tags-->

**Example workflow:** [lumiomini-relight.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/lumiomini-relight.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| x | 0–1 (0.5) | Where the lamp is in the picture, from the left edge. | — |
| y | 0–1 (0.4) | From the top edge. | — |
| stops | -10–10 (0) | Brightness afterwards, in camera stops: +1 is twice as bright, -1 half. | — |
| colour | text (#ffffff) | Light colour afterwards, e.g. #ffb46b for a warm bulb. | — |
| on_before | on / off (on) | The lamp is lit in the picture you start from. | — |
| on_after | on / off (on) | The lamp is lit in the result. | — |
| lamps | LUMI_LAMPS, optional | Other lamps, to use several at once. | — |
| move_x | -1–1 (-1) | New position from the left. | -1 = it stays. |
| move_y | -1–1 (-1) | New position from the top. | -1 = it stays. |
| depth | 0–10000 (0) | Distance from the camera in the units of the depth map. | 0 = read it from the depth map at the lamp. |
| depth_scale | 0.05–20 (1) | Moves the lamp nearer (below 1) or further away (above 1) in the result. | — |
| **outputs** | lamps | The lamps so far. | — |

---------------------

#### LumiOmini Relight

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

Builds the light fields and prepares the model, the prompt, the schedule and the starting latent. <!--zld-tags-->Added in pack 1.7.0.<!--/zld-tags-->

**Example workflow:** [lumiomini-relight.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/lumiomini-relight.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| model | MODEL | FLUX.2 [klein] base 4B. | — |
| clip | CLIP | Its text encoder. The prompt is the one sentence the model was trained with. | — |
| vae | VAE | The FLUX.2 VAE. | — |
| image | IMAGE | The photo. | Trained at 512 x 768; about that many pixels works best, larger is allowed. |
| da3_geometry | DA3_GEOMETRY | Depth Anything 3 on the same photo. Multi-view mode also gives the lens; otherwise 60 degrees is assumed. | — |
| lamps | LUMI_LAMPS | From LumiOmini Lamp. | — |
| checkpoint | file in models/loras | lumiomini_g2_ft.safetensors in models/loras. | — |
| strength | 0–2 (1) | Strength of the relighting LoRA. | Lower keeps more of the photo and less of the new light. |
| steps | 1–200 (32) | Steps of the schedule this node returns. | — |
| **outputs** | model, positive, sigmas, latent, light_fields, report | Everything the sampler needs, a picture of the light on the four planes, and a summary. | — |

---------------------

### Drag Edges (CannyDrag)

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/conditioning`. Drag the lines instead of the photo, after [CannyDrag](https://arxiv.org/abs/2612.43825). Take an edge map of a picture, pull parts of it to where they should be, and let any edge ControlNet or edge-aware edit model redraw the picture. The drawing board is the one from [Drag Paths](#drag-paths). <!--zld-tags-->Added in pack 1.7.0.<!--/zld-tags-->

Three ways to bend the edges: around points, along one line (a sleeve, a horizon, a tail), or a whole region as one stiff piece. With `frames` above 1 you get the movement as an edge video for a video ControlNet. The paper continues with an optimisation built for Stable Diffusion 1.5; only its edge geometry is used here, because that works with current models.

<img src="docs/diagrams/drag-edges.svg" alt="Drag Edges (CannyDrag) wiring diagram" width="100%">

**Example workflow:** [drag-edges.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/drag-edges.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| image | IMAGE | An edge or line picture (Canny, lineart, scribble): white lines on black. | — |
| drags | ZLD_DRAGS | Draw where parts of the edges should go. Shift + click pins a point that must stay. | — |
| mode | points / line / region (points) | points: the edges around each handle follow it, less with distance. line: bends one line (the masked one) through the new points. region: moves everything in the mask as one stiff piece, with turning and scaling when you drag two or more handles. | — |
| width | 0–4096 (0) | Drawing board only. | 0 = the shape of the picture. |
| height | 0–4096 (0) | Drawing board only. | 0 = the shape of the picture. |
| frames | 1–1024 (1) | 1 = the finished drag. | More = the way there as a video, for ControlNets on video models. |
| timing | even speed / as drawn (even speed) | For more than one frame: constant speed, or the speed of your hand. | — |
| mask | MASK, optional | Which edges may move. Needed for line; without it, region moves everything. | — |
| **outputs** | edges, changed | The bent edge map (or a video of it), and which pixels changed. | — |

---------------------

## Video and audio-video

Helpers for LTX-2.x and MiniMax H3. The sync guiders need a joint audio-video model (LTX-2.x or MiniMax H3) unless noted.

---------------------

### LTX-2 Scheduled Enhance-A-Video

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/guiders`. Enhance-A-Video with a per-step enhance weight τ, for LTX-2 and LTX-2 AV. A high τ early on strengthens cross-frame attention for steadier motion and identity. Tapering it later lets fine detail come back. <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

<img src="docs/diagrams/ltx2-scheduled-eav.svg" alt="LTX-2 Scheduled Enhance-A-Video wiring diagram" width="100%">

**Example workflow:** [ltx2-scheduled-eav.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/ltx2-scheduled-eav.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| schedule | comma list (`3.0, 2.5, 2.0, 1.5, 1.0, 0.8, 0.6, 0.5`) | τ for each sampling step, first to last. If the sampler runs a different number of steps, the list is stretched over the real steps. | Higher values raise the cross-frame boost: steadier motion and less flicker, but too much late in the run smears fine texture and can look over-sharpened. 0 (or any value small enough that the factor clamps at 1) turns that step off. |
| expected_steps | 1–1000 (8) | How many values `schedule` must contain. | A mismatch stops the run with an error, as a typo guard. It no longer has to equal the scheduler's step count. |
| temporal_only | on/off (on) | On: the Enhance-A-Video cross-frame factor described below. Off: an experimental temperature mode that multiplies the video self-attention logits by τ. | Keep it on. In temperature mode τ above 1 sharpens all video attention and below 1 blurs it, and the default schedule (3.0 at the start) is far too strong. Use values between about 0.8 and 1.2 there. |
| print_schedule | on/off (on) | Prints τ for each step and the mean, min and max factor over the layers. | Logging only. |

**How it works.** Enhance-A-Video measures, at each spatial position, how much attention the video tokens pay to the *other* latent frames, and multiplies the video self-attention output by `max(1, mean cross-frame attention × (frames + τ))`. When the model already spreads attention evenly over the frames, the factor is roughly `1 + τ / frames`, so τ = 3 on a 16-frame latent gives about 1.19. When attention stays mostly inside each frame, the factor is clamped to 1 and nothing changes. The console log shows the factor that was actually applied at each step.

Only the video self-attention (`attn1`) of each block is touched. Text cross-attention, audio attention, the audio-video cross-attention and any keyframe or guide tokens pass through unchanged. CFG's conditional and unconditional passes both get the same step's τ.

> **Changed on 2026-11-20.** The earlier version of this node registered an `attn1_patch`, which current ComfyUI's LTX-2 attention never calls, so it had no effect on renders. It now hooks attention through `optimized_attention_override` and works out the step from the sigma, not from a call counter. Saved workflows load unchanged, but the node now actually changes the output. If an old workflow looks over-processed, lower the early schedule values.

---------------------

### Frequency-Decomposed Temporal Guidance

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/guiders`. A model patch that splits each denoised prediction into low- and high-frequency Haar sub-bands and boosts the high-frequency (detail) bands. It can also blend each step's detail with the previous step's detail to calm flicker. The boost is strongest at `start_sigma` and fades to nothing at `end_sigma`. Based on [FDG](https://arxiv.org/abs/2506.19713). <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

<img src="docs/diagrams/freq-decomp-temporal-guidance.svg" alt="Frequency-Decomposed Temporal Guidance wiring diagram" width="100%">

**Example workflow:** [freq-decomp-temporal-guidance.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/freq-decomp-temporal-guidance.json)

| Parameter | Range (default) | What it controls | Raising / lowering |
|---|---|---|---|
| hf_guidance_scale | 0–5 (1.5) | Multiplier on the high-frequency sub-bands at the start of the window. | Higher gives more texture, edge definition and micro-contrast, then crunchy edges, ringing and sparkle noise. 1.0 means no boost. Below 1 smooths detail away (softer, plasticky). |
| temporal_consistency_strength | 0–1 (0.3) | How much of the previous sampling step's high-frequency detail is mixed into the current step. It works across steps, not across frames. | Higher stabilises detail between steps (less boiling texture), but holds on to early, coarse detail. 0 turns it off. |
| start_sigma | 0–1 (0.9) | Noise level where the effect begins (full strength). | Lower starts later, leaving composition untouched and affecting only detail-forming steps. |
| end_sigma | 0–1 (0.1) | Noise level where the effect has faded to zero. | Higher stops earlier, which protects the final clean-up steps from added grain. Lower carries the boost almost to the end. |

Needs an even latent height and width. The H3 version below handles odd sizes.

---------------------

### LTXV Img2Vid Inplace (No Crop)

<!--zld-tags--><img alt="ZLD original" src="https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`conditioning/video_models`. The stock LTX-2 image-to-video node with one change: the image is resized straight to the latent's size instead of cover-and-centre-cropped. Multi-segment and multi-stage image-to-video workflows stay aligned with the source framing. <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

<img src="docs/diagrams/ltxv-img2vid-nocrop.svg" alt="LTXV Img2Vid Inplace (No Crop) wiring diagram" width="100%">

**Example workflow:** [ltxv-img2vid-nocrop.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/ltxv-img2vid-nocrop.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| vae, image, latent | inputs | LTX-2 video VAE, the start image, and the empty video latent that sets size and length. | — |
| strength | 0–1 (1.0) | How firmly the first frame is held to the image (the noise mask on those frames is 1 − strength). | 1.0 locks the opening frame to the image. Lower lets the model repaint it: more natural motion out of the first frame, with more drift from the source. 0 keeps the image only as a starting point. |
| bypass | on/off (off) | Skip the node. | On returns the latent untouched (text-to-video). |

The image is stretched to the target aspect, so give it the latent's aspect ratio to avoid distortion.

---------------------

### MiniMax H3 support

All architecture-aware nodes (EMAG, EMASync, SA-RF-Solver, RF-Solver) detect MiniMax H3's 50-block single-stream DiT. On H3 the EMAG guiders hook self-attention on blocks 20, 25, 30 and 35 (40–70% depth). H3 has no cross-attention, because text enters through the packed token sequence, so `perturb_img_to_text` does nothing there.

---------------------

#### H3 Dual-Clock SA-RF-Solver

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/solvers`. SA-RF-Solver with H3-tuned defaults and the SDE active over the whole run. On ComfyUI 0.30.0 and later, `ModelSamplingAV` handles H3's separate video and audio noise schedules, so this works like SA-RF-Solver. On older builds, use it for correct audio denoising. <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

<img src="docs/diagrams/h3-dual-clock-solver.svg" alt="H3 Dual-Clock SA-RF-Solver wiring diagram" width="100%">

**Example workflow:** [h3-dual-clock-solver.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/h3-dual-clock-solver.json)

| Parameter | Range (default) | What it controls | Raising / lowering |
|---|---|---|---|
| eta | 0–2 (1.0) | Fresh-noise share per step, as in SA-RF-Solver. | Higher gives more variety and self-correction. Lower is more deterministic. |
| s_noise | 0–2 (1.0) | Scale of the fresh noise. | Above 1 is grainier, below 1 smoother and waxier. |
| predictor | euler / rf_solver_2 / ab2 (euler) | Clean-image estimator, as in SA-RF-Solver. | rf_solver_2 is more accurate at twice the cost. euler is the H3 default. |

---------------------

#### H3 Freq-Decomp Temporal Guidance

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/guiders`. Frequency-Decomposed Temporal Guidance with lower defaults for H3, which is more sensitive to high-frequency boosts. It also handles odd latent sizes. <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

<img src="docs/diagrams/h3-freq-decomp-temporal-guidance.svg" alt="H3 Freq-Decomp Temporal Guidance wiring diagram" width="100%">

**Example workflow:** [h3-freq-decomp-temporal-guidance.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/h3-freq-decomp-temporal-guidance.json)

| Parameter | Range (default) | What it controls | Raising / lowering |
|---|---|---|---|
| hf_guidance_scale | 0–5 (1.3) | High-frequency boost at the start of the window. | As for FDTG. Go up in small steps on H3, because ringing appears sooner. |
| temporal_consistency_strength | 0–1 (0.2) | Blend with the previous step's detail. | H3 is already temporally stable. Keep this low; higher values hold on to coarse early detail. |
| start_sigma, end_sigma | 0–1 (0.9, 0.1) | Window over which the boost fades from full to none. | As for FDTG. |

---------------------

#### H3 Scheduled Enhance-A-Video

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/guiders`. The same scheduled Enhance-A-Video for MiniMax H3. H3 runs one joint attention over packed text, audio and video rows, so this node reads the model's packed layout and works on the target video rows only. It measures the cross-frame factor on those rows and scales only their attention output. Text, audio, reference-image and keyframe rows are not touched, and the token refiner is skipped. <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

<img src="docs/diagrams/h3-scheduled-eav.svg" alt="H3 Scheduled Enhance-A-Video wiring diagram" width="100%">

**Example workflow:** [h3-scheduled-eav.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/h3-scheduled-eav.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| schedule | comma list (`3.0, 2.5, 2.0, 1.5, 1.0, 0.8, 0.6, 0.5`) | τ for each sampling step, stretched over the real step count if it differs. | As for the LTX-2 node. H3 is already temporally steady, so start lower (for example `2.0, 1.5, 1.0, 0.5`) and raise it if you still see flicker. |
| expected_steps | 1–1000 (8) | How many values `schedule` must contain. | A mismatch stops the run with an error. |
| mode | enhance / temperature (enhance) | enhance: the Enhance-A-Video cross-frame factor. temperature: experimental, multiplies the video query logits by τ. | Keep enhance. In temperature mode use values between about 0.8 and 1.2. |
| print_schedule | on/off (on) | Prints τ and the factor for each step. | Logging only. |

It applies to all 50 blocks. Put it after `ModelSamplingMiniMaxH3`, and before the EMAG guiders if you use them. Any attention override already on the model, such as one from another node pack, is kept and called inside this one. While the node is active, H3's attention runs on ComfyUI's default attention function, because ComfyUI does not pass a per-model attention preference through to overrides.

---------------------

#### H3 Architecture Info

<!--zld-tags--><img alt="ZLD original" src="https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/utils`. A diagnostic pass-through. It reports whether the model is H3, its block count, and which blocks EMAG would hook. Wire it inline before a guider. <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

<img src="docs/diagrams/h3-architecture-info.svg" alt="H3 Architecture Info wiring diagram" width="100%">

**Example workflow:** [h3-architecture-info.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/h3-architecture-info.json)

| Parameter | Range (default) | What it controls | Notes |
|---|---|---|---|
| model | input | The model to inspect. It is passed through unchanged on the `model` output. | `arch_info` is a text report; it is also printed to the console. |

---------------------

#### H3 Split Detail Sampler (SAM3 Face)

<!--zld-tags--><img alt="ZLD original" src="https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/samplers`. A shared-trajectory face detailer that replaces SamplerCustomAdvanced. Stage 1 samples the full frame down to `split_sigma`. SAM3 then finds the face in the predicted image, and a smoothed, fixed-size crop follows it. The crop is zoomed to full canvas and re-noised. The face branch and the full frame then finish in lockstep, and the face is pushed back into the full frame every `sync_every` steps. Finally both are decoded, colour-matched and composited. <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

```
sigma_max ── stage 1: full frame ──► split_sigma
                                       │ x0 prediction → H3 VAE decode → SAM3 track
                                       │ smoothed fixed-size crop (frame aspect)
                                       │ crop → upscale to canvas → encode → re-noise
                                       ▼
split_sigma ── stage 2: [full | face] lockstep ──► 0
                 every sync_every steps: face x0 → full x0 inside mask (noise kept)
                                       ▼
                 decode both → SAM3 re-track → colour match → feathered composite
```

Needs a ComfyUI build with native H3 (`comfy_extras/nodes_minimax_h3.py`) and native SAM3 (`comfy_extras/nodes_sam3.py`). Its dependencies load only when it runs, so the rest of the pack still loads on older builds.

<img src="docs/diagrams/h3-split-detail-sampler.svg" alt="H3 Split Detail Sampler wiring diagram" width="100%">

**Example workflow:** [h3-split-detail-sampler.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/h3-split-detail-sampler.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| noise, guider, sampler, sigmas, latent_image | inputs | The usual SamplerCustomAdvanced inputs. Any guider works, including EMAG. Use a single-step sampler such as euler: stage 2 runs in chunks, and multistep samplers lose their history at every sync. | — |
| vae | input | H3 video VAE, used to decode the predicted image for SAM3 and to encode the crop. | — |
| sam3_model, sam3_conditioning | inputs | SAM3 model and its text prompt, for example `face`. | — |
| face_positive | optional input | A separate prompt or H3 reference conditioning for the face branch (likeness references go here). | Unconnected, the face branch uses your main positive with its keyframe guides removed. |
| face_mask | optional input | Supplies the face mask yourself and skips SAM3 at the split. | Useful when SAM3 picks the wrong object. With it connected, `retrack_final` is ignored. |
| split_sigma | 0.01–0.99 (0.25) | Noise level where the face branch splits off. | Higher (0.35–0.45) gives the face more freedom to gain detail, with more risk of identity or pose drift and a visible seam. Lower locks the face tighter to the composition but adds less detail. On short schedules with no step between this value and 0, it splits at the last nonzero sigma, which gives stage 2 a single step. |
| crop_padding | 1–4 (1.6) | Crop size relative to the face's box (95th percentile over the clip). | Higher includes more hair, neck and background, for a smoother blend but less zoom and detail. Lower zooms tighter for more facial detail, with a risk of clipping the face when it moves. |
| min_crop_frac | 0.05–1 (0.18) | Smallest crop width as a fraction of the frame, which caps the zoom. | Lower allows more zoom on small, distant faces. Higher limits zoom. The console prints the zoom; under about 1.4× the face branch adds little. |
| track_smoothing | 0–48 (6.0) | Gaussian smoothing, in frames, on the crop's path. | Higher gives a steadier crop (no jitter) that lags fast head moves. Lower follows tightly, but jitter can show as a wobbling face. |
| sync_every | 0–100 (4) | Steps between pushes of the face branch's prediction into the full frame. | Lower gives a tighter neck and hair seam, because the full frame adapts to the refined face, at the cost of extra sampler restarts. 0 runs the branches independently: cheapest, with more seam risk. |
| sync_strength | 0–1 (1.0) | How fully each sync replaces the full frame's face with the face branch's. | Lower is a partial blend: a softer seam with less of the refined detail carried over. 0 is the same as no sync. |
| share_audio | on/off (on) | Copies the full branch's soundtrack state into the face branch at each sync. | Keep it on, so lip motion in the zoomed branch stays tied to the final audio. Off lets the face branch drift to its own audio, which risks lip-sync mismatch. |
| mask_grow | 0–256 px (12) | Dilation of the composite mask. | Higher pastes more of the refined crop around the face (forehead, jaw). Lower keeps the paste tight to the face. |
| mask_feather | 0–256 px (24) | Blur on the composite mask edge. | Higher gives a softer, less visible seam, but detail fades out near the edge. Lower is crisper, with a more visible boundary. |
| retrack_final | on/off (on) | Re-runs SAM3 on the finished full frame to build the composite mask. | On gives a tighter, more accurate mask (the face may have moved since the split), at the cost of one more SAM3 pass. Off reuses the split-time mask. |
| color_match | 0–1 (1.0) | Matches the face crop's colour statistics to the full frame inside the mask. | Lower keeps the face branch's own colours, which can show a tint or brightness step at the seam. |
| sam3_threshold | 0–1 (0.5) | SAM3 detection confidence. | Higher means fewer false detections, but faces can be missed in some frames (the crop path interpolates over gaps). Lower catches more faces, but may grab hands or background. |
| object_index | −1 to 63 (−1) | Which tracked object to refine. −1 picks the largest. | Set it to refine a specific person when several are tracked. Indices follow SAM3's track order. |
| crop_noise | fresh / splat (fresh) | Noise the face branch starts from. | fresh: new random noise, as before. splat: the full frame's own noise inside the crop, upsampled with integral noise ([Splat Resample](#splat-resample-latent)) so it stays white at the right strength, and the two branches share the same noise structure. May reduce texture and grain mismatch at the seam; not yet compared on real renders. |
| noise_share | 0–1 (1.0) | With splat: the fraction of the noise variance taken from the full frame. The rest is fresh. | 1 = fully shared. 0 = same as fresh. Values in between keep the variance correct. |
| crop_source | vae / latent_ewa (vae) | How the face branch's clean starting image is made. | vae: decode, crop, bicubic zoom, re-encode (as before). latent_ewa: crops and zooms the latent directly with an EWA Gaussian filter. It skips the VAE round trip, but the start is softer. |

Outputs: `latent` (full branch, with audio; decode the soundtrack from this), `face_latent`, `images` (stitched), `face_images` (the zoomed refined crop), `composite_mask`, `crop_info` (JSON boxes). H3 runs batch size 1, so the two branches run one after the other. Expect roughly stage 1 plus twice stage 2 in time.

---------------------

#### H3 Encode To Template (V2V Init)

<!--zld-tags--><img alt="ZLD original" src="https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/latent`. Encodes a video into an H3 AV latent for video-to-video. It snaps the clip to H3's 17k+5 frame grid, resizes it to the template latent's resolution, and returns a proper video+audio latent, optionally with the real soundtrack in the audio slot. Feed it to a sampler with the lower part of the schedule (SplitSigmas) to control how much is changed. <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

<img src="docs/diagrams/h3-encode-to-template.svg" alt="H3 Encode To Template wiring diagram" width="100%">

**Example workflow:** [h3-encode-to-template.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/h3-encode-to-template.json)

| Parameter | Range (default) | What it controls | Raising / lowering, options |
|---|---|---|---|
| pixels | input | Source frames. Longer clips are trimmed to the template's length (a warning is printed). | — |
| vae | input | H3 video VAE. | — |
| template_latent | input | An Empty MiniMax H3 AV Latent (or H3 Image to Video output) that sets resolution and length. | — |
| audio, audio_vae | optional inputs | Real soundtrack plus the H3 audio VAE, encoded into the audio slot. | Without them the template's audio slot is kept. |
| pad_mode | reflect / repeat (reflect) | How short clips are padded to the template's length. | `reflect` plays the clip backwards to fill, so motion continues smoothly. `repeat` freezes on the last frame, which gives a static tail. |

The second output, `source_frames`, is the original frame count, so you can trim the decoded result back to the source length. The SplitSigmas step sets edit strength: a later split keeps more of the source, and an earlier one changes more.

---------------------

### Syncphony Sync Guider

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/guiders`. [Syncphony](https://arxiv.org/abs/2509.21893)-style sync guidance. Besides the usual cond and uncond, it runs one extra pass with the cross-attention between audio and video switched off, and pushes the result away from it. That amplifies whatever the two streams take from each other: lip movement following speech, hits landing on beats. On LTX-2 it turns off the audio-to-video and video-to-audio cross-attention. On H3, which mixes audio and video inside joint self-attention, it masks the audio↔video blocks. <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

<img src="docs/diagrams/syncphony-guider.svg" alt="Syncphony Sync Guider wiring diagram" width="100%">

**Example workflow:** [syncphony-guider.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/syncphony-guider.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| cfg | 0–100 (5.0) | Text guidance, as CFGGuider. | — |
| sync_scale | −5–20 (2.0) | Strength of the push away from the off-sync prediction. | Higher gives tighter sync and more motion driven by the audio; the paper found 4 exaggerates motion. 0 is plain CFG. |
| direction | both / audio->video only / video->audio only (both) | Which cross-modal link the off-sync pass drops. | audio->video only sharpens how the picture follows the sound. video->audio only sharpens how the sound follows the picture. |
| start_percent, end_percent | 0–1 (0.0, 1.0) | Window, as fractions of the steps, with sync guidance. | — |

Costs 3 model calls per step. Other models fall back to plain CFG with a console note.

---------------------

### CounterFlow Guider

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/guiders`. Edits one modality while keeping the other: for example, change a cat's meow into a dog's bark while keeping its timing to the video. [CounterFlow](https://arxiv.org/abs/2605.18916) runs two phases. Phase 1 (early steps) is guided by the other modality, for timing, plus the difference between the target and source prompts. Phase 2 (late steps) uses only target-versus-source guidance, for timbre and identity. <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

<img src="docs/diagrams/counterflow-guider.svg" alt="CounterFlow Guider wiring diagram" width="100%">

**Example workflow:** [counterflow-guider.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/counterflow-guider.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| target_positive | input | What it should become ("a dog barking"). | — |
| source_positive | input | What it is now, the thing to steer away from ("a cat meowing"). | — |
| negative | input | Null / empty prompt. | — |
| modality | optional input | For models without separate audio and video streams (ACE-Step XL, YuE 2): a conditioning that carries "the other modality", for example a lyrics or style prompt. | Replaces the cross-attention switch used on LTX-2 and H3. |
| w_mod | −5–20 (3.0) | Phase 1 weight of the other modality's pull. | Higher locks timing to the other stream more tightly. |
| w_txt | −5–20 (5.0) | Phase 1 weight of target − source. | Higher starts the edit earlier and more strongly. |
| w_cfg | −5–20 (4.5) | Phase 2 weight of target − source. | Higher gives a more complete change of timbre or identity. |
| switch_percent | 0–1 (0.68) | Phase 1 → phase 2 at this fraction of the steps. | Later keeps more timing structure; earlier gives more room to change. The paper used 17 of 25 steps. |
| direction | both / audio->video only / video->audio only (video->audio only) | Which cross-modal link counts as "the modality" on LTX-2 and H3. | video->audio only edits the audio while it watches the video (the paper's setting). |

For an edit, pair it with a latent that fixes the modality you want to keep (for example a noise mask on the video part).

---------------------

### AV Attention Triangle

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/model_patches`. Fixes "semantic leakage" in audio-video models, for example a barking sound coming out of the cat instead of the dog. Following [The Attention Triangle](https://arxiv.org/abs/2609.03586), it adds biases to the attention logits on three edges: text → video (boost the object's region for its words, penalise the competitor), text → audio, and audio ↔ video (penalise the sound attending to the wrong object's region and the other way round). For the first `record_steps` steps it watches the attention to find where the sound is in the audio and, without masks, where each object is in the video. After that the biases switch on. <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

<img src="docs/diagrams/av-attention-triangle.svg" alt="AV Attention Triangle wiring diagram" width="100%">

**Example workflow:** [av-attention-triangle.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/av-attention-triangle.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| clip, prompt | inputs | The text encoder and the positive prompt, exactly as encoded. Used to find the word positions. | — |
| source_object, sound | text | Words for the thing that should make the sound and the sound ("dog", "barking"). | — |
| competitor_object, competitor_sound | text (optional) | Words for the thing that should **not** make it ("cat"). | Leave empty for a single-subject fix. |
| source_mask, competitor_mask | optional MASK | Where each object is (frames × H × W), for example from SAM3 on a baseline render. | Without masks the regions come from attention, which is less precise. |
| lambda_av | 0–50 (10.0) | Audio ↔ video penalty for mismatched pairs. | Higher binds the sound to the right object harder; too high can mute or blur the sound. |
| beta | 0–10 (0.5) | Text → region boost for matching words. | — |
| gamma | 0–20 (2.0) | Text → region penalty for the competitor. | — |
| record_steps | 1–50 (2) | Steps used to locate the sound and objects before biases switch on. | More gives steadier locations, and leaves fewer steps biased. |
| audio_threshold, video_threshold | 0–1 (0.3, 0.5) | Normalised attention above which a token counts as part of the sound or object. | Lower takes in more tokens. |
| start_percent, end_percent | 0–1 (0.0, 1.0) | Window with biases. | — |
| h3_block_stride | 1–50 (1) | H3 only: bias every n-th block. | Higher is faster. Biased attention on H3 runs as masked attention in chunks, which is noticeably slower than normal. |

---------------------

### Interaction Sync Guider

<!--zld-tags--><img alt="ZLD original" src="https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/guiders`. A ZLD method that combines two papers. [Joint Residual Reweighting](https://arxiv.org/abs/2606.25672) splits CFG for an audio-video model into the audio prompt's effect T, the video prompt's effect S and an interaction residual I, the part that only appears when both are present. [The Attention Triangle](https://arxiv.org/abs/2609.03586) says where audio and video should bind: the sound source's region in the video and the sound's frames in the audio. This guider adds a fifth prediction, the full prompt with the audio ↔ video cross-attention cut, and its difference to the full prediction, X = v_full − v_cut, which is what the audio-video link contributes. Both interaction terms are weighted by a binding map W: <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

out = v_full + g_a T + g_b S + g_i (W · I) + g_x (W · X)

W comes from the AV Attention Triangle's source and sound masks when the model was patched by it, from a video mask, or from where X itself is strong.

<img src="docs/diagrams/interaction-sync-guider.svg" alt="Interaction Sync Guider wiring diagram" width="100%">

**Example workflow:** [interaction-sync-guider.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/interaction-sync-guider.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| model | input | LTX-2 / LTX-2.x or MiniMax H3. | Patch it with AV Attention Triangle first to use its masks. |
| positive, negative | inputs | Full prompt and null prompt. | — |
| audio_positive, video_positive | inputs | The audio part only and the video part only. | — |
| cfg | 0–100 (3.0) | CFG after steps_fraction. | — |
| g_audio, g_video | −10–20 (2.0, 2.0) | g_a and g_b. | — |
| g_interaction | −10–20 (3.0) | g_i on the interaction residual. | Higher strengthens what only the pair produces (the sound coming from the right thing). |
| g_crossmodal | −10–20 (1.0) | g_x on X. | 0 skips the fifth pass (JRR with a binding map). |
| steps_fraction | 0–1 (0.25) | First fraction of steps with the full scheme. | The JRR paper keeps most of the gain at 25%. |
| binding_map | auto (triangle masks, else interaction energy) / interaction energy / video mask input / none | Where W comes from. | none makes W = 1 everywhere. |
| map_power | 0.1–4 (1.0) | Sharpens the energy map. | Higher is more local. |
| map_floor | 0–1 (0.25) | W outside the bound region. | 0 limits the interaction terms to the region. |
| video_mask | optional MASK | Region of the sound source, for binding_map = video mask input. | — |

With g_a = g_b = g_i = cfg − 1, g_x = 0 and no map it equals CFG exactly. 5 model calls per step in the window (4 with g_x = 0). On models without separate audio and video attention the X term is switched off with a console note.

---------------------

### SurfShot Video Reshooting

`ZLD/latent`. Re-film a clip from a new camera path (orbit, dolly, truck, pedestal, zoom) at the same moment in time, after [SurfShot](https://arxiv.org/abs/2612.18434). The scene geometry comes from ComfyUI's **Depth Anything 3** node or from [GenMap Geometry](#genmap-geometry-surfshot), and the camera path from SurfShot Camera Path or the [Box World Planner](#box-world-planner). The source frames are splatted into the new cameras, nearest surface first, and static points from neighbouring frames fill what the move reveals. The start noise is **surface-anchored**: noise is drawn on a fine grid, pinned to the 3D surface it lands on, and carried into the new view. A wall or a face then keeps the same noise in every frame and every camera, which holds textures in place, while moving things and empty areas get fresh noise. The render and the anchored noise together form the sampler's starting state, so the model only has to fill the holes and clean up.

The paper also trains a camera-geometry adapter for Wan2.1. That adapter is not public and is not part of these nodes: they build the training-free start state, which works with any video model (Wan, MiniMax H3, LTX-2.x). Without the adapter, start below sigma 1 (the default 0.85) so the model keeps the borrowed content. `start_sigma` = 1 gives the paper's exact state, meant for an adapter-trained model.

<img src="docs/diagrams/surfshot.svg" alt="SurfShot wiring diagram" width="100%">

**Example workflow:** [surfshot.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/surfshot.json)

Run Depth Anything 3 in **multiview** mode for moving shots (it estimates a camera per frame); mono mode treats the camera as locked off. Sample with SamplerCustomAdvanced: pass the Init Noise output as the noise, the same empty latent, and sigmas cut to start at `start_sigma` (for example SplitSigmasDenoise with denoise = start_sigma). The paper leaves a few details open; here the source noise for each frame is the previous frame's noise carried along the static reprojection, a latent frame stands for every 4th (Wan, H3) or 8th (LTX) pixel frame, and magnified surfaces are splatted with a footprint so the surface behind cannot leak through. Moving objects are not flow-warped: mark them with a dynamic mask (any segmentation node) so they get fresh noise each frame.

---------------------

#### SurfShot Camera Path

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

**Example workflow:** [surfshot.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/surfshot.json)

<!--zld-tags-->Added in pack 1.0.0.<!--/zld-tags-->

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| yaw, pitch, roll | −180–180° (15, 0, 0) | Orbit around the pivot (yaw, pitch) and roll, reached at the last frame. Positive yaw turns the camera to its right. | Larger moves reveal more unseen area for the model to invent. |
| dolly, truck, pedestal | −4–4 (0) | Forward, sideways and vertical moves, in median scene depths. | Positive dolly moves in. Positive pedestal moves down (camera y points down). |
| zoom | 0.25–4 (1.0) | Focal length factor at the last frame. | Above 1 zooms in, below 1 widens and leaves the border to invent. |
| pivot | 0–10 (1.0) | Orbit pivot distance in front of the camera, in median depths. | 0 pans and tilts in place; 1 circles the middle of the scene. |
| ramp | ease / linear / constant (ease) | How the move builds over the clip. | constant applies the full offset from the first frame: a second camera beside the original. |
| anchor | follow source / first frame (follow source) | Whether the new camera rides on the source camera's motion. | first frame locks off a handheld shot from its first camera. |

---------------------

#### SurfShot Reproject

<!--zld-tags--><img alt="node v1.2.0" src="https://img.shields.io/badge/node%20version-1.2.0-57606a?style=flat-square"><details><summary>Update history</summary><ul><li><b>1.2.0</b> (2026-12-16): Multi-source: optional <code>shot_frames</code>, <code>reference_photos</code>, <code>match_colors</code> fill holes from extra photos in the order shot, reference, support (after WorldTour). New fourth output <code>source_map</code>.</li><li><b>1.1.0</b> (2026-12-15): Optional <code>lifted</code> input: renders the unseen sides that SurfShot Lift adds.</li></ul></details><!--/zld-tags-->

**Example workflow:** [surfshot.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/surfshot.json)

<!--zld-tags-->Added in pack 1.0.0.<!--/zld-tags-->

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| images, da3_geometry, path | IMAGE, DA3_GEOMETRY, SURFSHOT_PATH | The source frames, Depth Anything 3 on the same frames, and the camera move. | — |
| depth_tolerance | 0–0.5 (0.02) | Relative depth window that counts as the nearest visible surface (paper: 2%). | Larger merges close surfaces; smaller is stricter about occlusion. |
| accumulate | 0–64 (8) | Static points from up to this many frames either side fill holes the time-aligned frame leaves. | 0 uses only the time-aligned frame. More fills more disocclusions and costs time. |
| sky_fill | on / off (on) | Reprojects sky by direction only (as if infinitely far) where no surface lands. | Needs the sky mask from the DA3 Mono or Metric model. |
| mono_fov | 10–150° (60) | Horizontal field of view when the geometry has no intrinsics. | — |
| dynamic_mask | optional MASK | Moving things (white). They come only from their own frame and get fresh noise per frame. | — |
| lifted | optional SURFSHOT_LIFT | Surfaces a previous reshoot invented (SurfShot Lift). They fill cells the source frames leave empty. | — |
| shot_frames | 0–100000 (0) | Multi-source: how many of `images` are the shot. The rest are extra photos of the same place, posed in the same Depth Anything 3 run. | 0 treats every image as the shot. |
| reference_photos | 0–64 (1) | Multi-source: the first this-many extra photos are references, the rest supporting photos. | — |
| match_colors | on / off (on) | Multi-source: colour-matches the supporting photos to the references (or to the shot) before splatting. | Off keeps each photo's own colours. |
| **outputs** | rendered, coverage, reshoot, source_map | The splatted frames, where the new view could borrow content (white) or must invent it (black), the data for Init Noise, and a colour-coded map of where each pixel came from. | — |

**Several photos of the same place** (after [WorldTour](https://arxiv.org/abs/2612.25140)). Batch the shot frames and the extra photos into one Depth Anything 3 multi-view run, so they share one set of cameras. Set `shot_frames` to the shot's length. Holes are then filled in WorldTour's priority order:
1. the shot (its own frame, then its neighbours);
2. the reference photos;
3. the supporting photos, each only where the earlier sources left nothing.

The source map colours:
- blue: the shot;
- yellow: a reference;
- green: a support;
- violet: lifted surfaces;
- light blue: sky;
- black: holes;
- red tint: sources disagree in depth.

WorldTour feeds these to a trained model that sorts out mismatched lighting. Here, the colour match is a simple per-channel stand-in.

---------------------

#### SurfShot Init Noise

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

**Example workflow:** [surfshot.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/surfshot.json)

<!--zld-tags-->Added in pack 1.0.0.<!--/zld-tags-->

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| model, vae | MODEL, VAE | The video model that will sample, and its VAE (encodes the render). | — |
| reshoot, rendered | SURFSHOT_RESHOOT, IMAGE | From SurfShot Reproject. The rendered frames can be edited first. | — |
| latent | LATENT | The empty latent you will sample, same size and length as the rendered frames. | — |
| seed | int | Seed for all noise. | — |
| gamma | 0–1 (0.75) | Fresh-noise mix into the anchored noise, renormalised to unit variance (paper: 0.75 at inference). | Lower locks texture harder and can show warp artefacts; 1 is plain random noise. |
| beta | 0–1 (0.9) | Paper mode only: how much rendered appearance goes into the sigma-1 state, times coverage. | — |
| start_sigma | 0.05–1 (0.85) | Where sampling starts. 1 = the paper's state; below 1 = covered areas start from the render at this noise level, holes as pure noise. | Lower keeps more of the render and invents less; higher gives the model more freedom and drifts from the source. |
| cell_factor | 1–8 (4) | Noise grid per latent cell, per axis (paper: 4). Source samples use twice that. | Higher is finer and slower. |
| latent_frame_stride | 0–16 (0) | Pixel frames per latent frame. | 0 works it out from the frame counts. |
| **outputs** | noise, latent_coverage, info | NOISE for SamplerCustomAdvanced, the per-latent coverage, and a summary. | — |

---------------------

### Box worlds (JiT-World)

`ZLD/conditioning`, `ZLD/sampling/samplers`. Direct a video by laying out labelled 3D boxes, after [JiT-World](https://arxiv.org/abs/2612.22951) (TencentARC). You place boxes in a 3D planner ("white stone bench", "a man holding a ring of keys"), keyframe them and the camera, and a MiniMax H3 Ref2VA model with the JiT-World LoRA renders the scene, 17 frames at a time. Each box's label is tied to its own screen region, so the right thing appears in the right place and stays there as the camera moves.

These nodes are a native port of the official renderer: block packing, the box-outline video, the regional label mask, the 4-step DMD rollout, and camera-pose retrieval of older blocks. On a tiny random H3 the port matches the official code to 1e-5. The official pipeline needs its own loader stack; here it runs on ComfyUI's loaded H3, so offloading and quantised weights work. Differences from the release: label padding tokens are dropped (they do not change the output), attention is chunked dense instead of FlexAttention, and any size that is a multiple of 32 is accepted (the LoRA was trained at 832×480).

**Continuous worlds.** The sampler returns a `world_state`. Feed it into the next sampler with a plan that carries on, and the world continues: older blocks stay available as history, and camera retrieval brings back the blocks that saw the same place, so a returning camera finds the same pavilion.

**Weights.** The LoRA is on Hugging Face as a PyTorch `.pt`. The loader reads it safely (`weights_only`, never unpickled). `tools/jitworld_convert.py` turns it into `.safetensors` (split q/k/v for this loader, or `--format fused` for ComfyUI's stock LoRA loader). The released weights carry no licence on their model card, so ask TencentARC before redistributing them.

<img src="docs/diagrams/box-worlds.svg" alt="Box worlds wiring diagram" width="100%">

**Example workflow:** [box-worlds.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/box-worlds.json)

---------------------

#### Box World Planner

<!--zld-tags--><img alt="ZLD original" src="https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square"> <img alt="node v1.3.0" src="https://img.shields.io/badge/node%20version-1.3.0-57606a?style=flat-square"><details><summary>Update history</summary><ul><li><b>1.3.0</b> (2026-12-30): A keyframed sun with live shadows (L), a <code>Casts a shadow</code> switch per box, and + Room. Ctrl+Z in the editor no longer also undoes the ComfyUI graph behind it, which could lose the edits. The editor's 3D library was missing from the GitHub download, so the editor didn't open there; fixed.</li><li><b>1.2.0</b> (2026-12-20): Unreal-style Move / Turn / Scale gizmo, a 2D mode that draws camera-facing cards on the shot, image backdrop cards placed in front of the camera, and per-box Kind and LoRAs (read by Box World Regions). Rectangle is now B and Eraser X. Saved scenes load unchanged.</li><li><b>1.1.0</b> (2026-12-17): Boxes may carry optional <code>pitch</code> and <code>roll</code> besides <code>yaw</code> (used by Box Actor Program's limbs). Plans without them draw exactly as before.</li></ul></details><!--/zld-tags-->

**Example workflow:** [box-worlds.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/box-worlds.json)

`ZLD/conditioning`. **Open planner** shows a full-window 3D editor (three.js) modelled on SketchUp: <!--zld-tags-->Added in pack 1.1.0.<!--/zld-tags-->

* **Tools:** Select (Space), Rectangle (B) then pull up, Push/Pull (P), Move (M; arrow keys lock an axis, Ctrl copies), Rotate (Q; 15° snaps), Eraser (X), Orbit (O), Pan (H). Type a number while a tool is active to set the exact distance or angle (the Measurements box, bottom right). Snaps to corners, edges and a 0.1 m grid.
* **Gizmo** (Unreal-style, on the selected box): **Move** (W) with axis arrows, plane squares and a free centre ball; **Turn** (E) with yaw, pitch and roll rings, 15° snaps; **Scale** (R) per axis or uniform from the centre cube. Space cycles the three, the World/Local button switches the axes, Alt-drag copies, End drops the box to the floor.
* **2D mode** (V): looks through the shot camera and draws rectangles on the frame. Each becomes a flat card `Draw m` metres in front of the camera, facing it. Back in 3D it is an ordinary box: drag it into depth, turn it, push it into a block.
* **Backdrop image:** pick an image and it becomes a textured card `at m` metres (10 by default) in front of the shot camera, filling the frame at the image's aspect. It stays where it was placed when the camera moves, so it is part of the set, not a fixed background. Box World Guide Render paints it in the shaded coarse RGB style; give it a label to also use it as a region. "Replace image" in the properties panel swaps the picture and keeps the card.
* **Outliner** (left): the shot camera and every box, with show/hide. Right-click a box for Center view on box, Aim shot camera at box, Rename, Edit description, Duplicate, Keyframe, Clear animation and Delete. Double-click a box in the viewport to centre on it.
* **Viewport:** middle mouse orbits, Shift+middle pans, the wheel zooms to the cursor. Buttons for Zoom extents, Top, Front, Right, Iso, Undo/Redo, and **Shot camera** (look through the camera; the wheel sets its field of view).
* **Timeline** (bottom): play, scrub, 17-frame block ticks, camera and box keys, Key box (K), Key camera (Shift+K), auto-key.
* **Point cloud:** wire in depth (Depth Anything 3 or GenMap Geometry) and its images to see the real scene in the planner, placed at its first camera, to line boxes up with a shot or to frame a SurfShot move.

<img src="docs/diagrams/box-world-planner-editor.svg" alt="Box World Planner editor: toolbar, outliner, 3D viewport with the shot camera and the Move gizmo, box properties and timeline" width="100%">

**Sun:** click **+ Sun** in the outliner, or press L to keyframe it at the current frame. The view then shows its light, its shadows and its path. *Sun crosses the sky* makes a full day in one click. See [CSVR guide videos](#csvr-guide-videos-box-world) for what to do with it.

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| scene | planner (3 boxes, 85 frames) | The box world as JSON: boxes with labels and keyframes, the camera keys, the frame count. | Edit it in the planner. |
| width, height | 64–4096, step 32 (832 × 480) | Output size of the box video and the plan. | JiT-World was trained at 832×480. |
| occlusion | on / off (on) | Each box's 2D region covers only its visible part, nearest face first, as the official exporter does. | Off uses the whole projected box, even behind another one. |
| surfshot_units | metres / median depths (metres) | How SurfShot reads the camera moves. | metres matches metric depth (GenMap, DA3 Metric). |
| da3_geometry, images | optional | Depth and frames for the planner's point cloud. | — |
| **outputs** | plan, box_video, surfshot_path, annotation | The plan for JiT-World, a preview of the box outlines, the camera path for SurfShot Reproject, and the per-frame boxes as JSON. | — |

---------------------

#### JiT-World LoRA Loader

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

**Example workflow:** [box-worlds.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/box-worlds.json)

<!--zld-tags-->Added in pack 1.1.0.<!--/zld-tags-->

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| model | MODEL | MiniMax H3 (Ref2VA). | — |
| lora_name | file in models/loras | The released `lora.pt` or the converted `.safetensors`. | — |
| strength | −2–2 (1.0) | LoRA strength. | The 4-step DMD student only works near 1. |

---------------------

#### JiT-World Conditioning (H3)

<!--zld-tags--><img alt="node v1.1.1" src="https://img.shields.io/badge/node%20version-1.1.1-57606a?style=flat-square"><details><summary>Update history</summary><ul><li><b>1.1.1</b> (2026-12-20): Backdrop image cards without a label are left out of the label regions.</li><li><b>1.1.0</b> (2026-12-17): Boxes may carry optional <code>pitch</code> and <code>roll</code> besides <code>yaw</code> (used by Box Actor Program's limbs). Plans without them draw exactly as before.</li></ul></details><!--/zld-tags-->

**Example workflow:** [box-worlds.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/box-worlds.json)

<!--zld-tags-->Added in pack 1.1.0.<!--/zld-tags-->

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| clip, vae | CLIP, VAE | MiniMax H3 text encoder and video VAE. | — |
| plan | BOX_PLAN | From Box World Planner. | — |
| prompt | text | The scene prompt. Each box's own description comes from its planner label. | — |
| label_tokens | 16–4096 (512) | Cap on box-description tokens per block (official 512). | Labels past the cap are cut. |
| first_frame | optional IMAGE | The opening frame. The release makes it with an image model from the frame-0 boxes. | Strongly recommended; without it the first block starts from nothing. |
| audio_vae | optional VAE | H3 audio VAE, for the silent audio track the model expects. | Without it a zero latent is used. |
| **outputs** | jit_cond, box_video | Everything the sampler needs per block, and the box-outline video. | — |

---------------------

#### JiT-World Block Sampler (H3)

<!--zld-tags--><img alt="node v1.0.1" src="https://img.shields.io/badge/node%20version-1.0.1-57606a?style=flat-square"><details><summary>Update history</summary><ul><li><b>1.0.1</b> (2026-12-30): Fixed a CPU/CUDA device mix that stopped the sampler on GPUs (contributed by mr7thing).</li></ul></details><!--/zld-tags-->

**Example workflow:** [box-worlds.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/box-worlds.json)

<!--zld-tags-->Added in pack 1.1.0.<!--/zld-tags-->

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| model | MODEL | H3 with the JiT-World LoRA. | — |
| jit_cond | JITWORLD_COND | From JiT-World Conditioning. | — |
| seed | int (42) | Noise seed. The release always uses 42. | — |
| steps | 1–16 (4) | DMD steps per block. | The student is distilled for 4. |
| shift | 0.5–20 (3.0) | Schedule shift (release: 3). | — |
| history | camera retrieval / previous block / none (camera retrieval) | What each block sees of the past: the previous block plus the two older blocks closest in camera pose (release), only the previous block, or nothing. | none is fastest and drifts. |
| blocks | 0–1000 (0) | Render only the first N blocks of 17 frames. | 0 = all. |
| delta_mix | 0–1 (0.25, advanced) | Weight of the second time embedding (official 0.25). | Leave it. |
| attention_chunk | 64–16384 (1024, advanced) | Query rows per masked attention call. | Lower uses less memory, runs slower. |
| world_state | optional JITWORLD_STATE | Continue an earlier world. | — |
| **outputs** | latent, world_state | The H3 video latent (decode with the H3 VAE), and the state for the next sampler. | — |

---------------------

#### JiT-World Export Recording

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

**Example workflow:** [box-worlds.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/box-worlds.json)

Writes the plan as a folder the official JiT-World renderer accepts (`request.json`, `annotation.json`, `reference.png`) under `output/jit_world_recordings/<name>`. Inputs: plan, prompt, name, optional first_frame. The official renderer only takes 832×480. <!--zld-tags-->Added in pack 1.1.0.<!--/zld-tags-->

---------------------

### GenMap Geometry (SurfShot)

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/latent`. Depth, cameras and metric scale for SurfShot from Wan 2.1, after [GenMap](https://arxiv.org/abs/2612.22925). GenMap turns the Wan 2.1 T2V 14B video model into a feed-forward 3D reconstructor: every view becomes one latent frame, the DiT (with GenMap's LoRA) runs once at timestep 0 with learned camera and scale tokens, and small heads read out per-view cameras, intrinsics, a metric scale and dense depth. The output is the same `DA3_GEOMETRY` that Depth Anything 3 gives, so it plugs straight into SurfShot Reproject and the Box World Planner. GenMap's poses and metric scale are strongest with 2 to 4 photos of one scene. <!--zld-tags-->Added in pack 1.1.0.<!--/zld-tags-->

The node runs the DiT through the Wan model ComfyUI already loaded, with the LoRA applied as ordinary weight patches. On a tiny random Wan it matches the official GenMap to 1e-7. **GenMap's dense head is adapted from VGGT-Omega and is under the FAIR Noncommercial Research License**, so it is not bundled here: install the official package yourself (`git clone https://github.com/szqwu/GenMap` then `pip install --no-deps -e GenMap`). The rest of GenMap is Apache-2.0. Put `genmap_14b.safetensors` (huggingface.co/szqwu/GenMap) in `models/genmap`. It needs about 32 GB at bf16, or less with ComfyUI's offloading.

Left open by the paper and exposed here: the processing size (trained at 512×288; the aspect is kept and outputs are scaled back), and clips longer than 4 frames, which run in chunks that all include frame 0, so every camera lands in frame 0's frame; each chunk's scale is aligned on frame 0's depth. A single image runs as one view (outside the trained range, a monocular estimate).

<img src="docs/diagrams/genmap-geometry.svg" alt="GenMap Geometry wiring diagram" width="100%">

**Example workflow:** [genmap-geometry.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/genmap-geometry.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| model, vae | MODEL, VAE | Wan 2.1 T2V 14B and the Wan 2.1 VAE. | — |
| genmap_checkpoint | file in models/genmap | `genmap_14b.safetensors`. | — |
| images | IMAGE | 2–4 photos of one scene, or video frames. Frame 0 is the reference camera. | — |
| process_long_side | 128–1024 (512) | Long side of the size GenMap sees, rounded to 16. | Larger is slower; it was trained at 512. |
| views_per_chunk | 1–8 (4) | Views per DiT pass, frame 0 included (trained range 2–4). | More views share one pass; outside 2–4 is untested. |
| frame_stride | 1–64 (1) | Use every n-th frame. | Feed SurfShot the same frames (`images_used`). |
| **outputs** | geometry, depth_preview, images_used | Metric depth, cameras and a sky/invalid mask as DA3_GEOMETRY; a depth preview; the frames that were used. | — |

---------------------

### SurfShot Lift

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/latent`. Puts what the video model invented back into 3D, so a second, bigger camera move can reuse it. This is the "lift" step from [ArchaeoRestore](https://arxiv.org/abs/2612.18421)'s EA-Lift, applied to SurfShot (that paper has no code; this is our training-free version). After a reshoot, run Depth Anything 3 or GenMap on the generated frames. For each lifted frame, SurfShot Lift: <!--zld-tags-->Added in pack 1.1.0.<!--/zld-tags-->

1. renders the depth of the geometry it already has into that frame's camera (the SurfShot target camera, so the pose is known);
2. fits the generated depth to it where the reshoot borrowed pixels: a robust scale, or scale and shift for relative mono depth, smoothed over time;
3. spreads the leftover misfit into the holes (a smooth non-rigid correction), so new surfaces meet the old ones without a step;
4. keeps only the invented pixels (coverage black), and skips any that an earlier lift already explains.

The result goes into SurfShot Reproject's `lifted` input. Lifted surfaces only fill cells the source frames leave empty. That gives a **progressive orbit**: reshoot 20°, lift, reshoot 40° from the source plus the lift, lift again, and so on. Each pass invents less, and what it invented before stays consistent. It can also write a coloured PLY point cloud.

<img src="docs/diagrams/surfshot-lift.svg" alt="SurfShot Lift wiring diagram" width="100%">

**Example workflow:** [surfshot-lift.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/surfshot-lift.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| reshoot | SURFSHOT_RESHOOT | From SurfShot Reproject: the source geometry and target cameras. | — |
| generated | IMAGE | The decoded frames the video model made along the new path. | — |
| coverage | MASK | Reproject's coverage: white was borrowed, black was invented. | — |
| generated_geometry | DA3_GEOMETRY | Depth for the generated frames. Only depth is used. | — |
| fit | scale / scale and shift (scale) | How generated depth is anchored to the known surface. | scale suits metric depth (GenMap, DA3 Metric); scale and shift suits relative mono depth. |
| correction_blur | 0–0.5 (0.08) | Reach of the non-rigid correction, as a share of the frame. | 0 = rigid fit only. Larger bends new surfaces further to meet old ones. |
| edge_erode | 0–16 (2) | Pixels trimmed from the hole edges before lifting. | Seams are where generated depth is least reliable. |
| lift_every | 1–32 (4) | Lift every n-th frame. | Lower is denser and makes later reshoots slower. |
| depth_tolerance | 0–0.5 (0.03) | A new point within this relative depth of existing geometry counts as already there. | — |
| save_ply, filename_prefix | off, text | Also write source plus lifted points as a PLY in `output/zld_lift/`. | — |
| previous_lift | optional SURFSHOT_LIFT | An earlier lift to extend. | — |
| **outputs** | lifted, added_preview, report | The lifted surfaces for Reproject, the generated frames with the added parts highlighted, and per-frame fit numbers. | — |

---------------------

### RH-H3 Infinite (long MiniMax H3 video)

`ZLD/utils`, `ZLD/sampling`, `ZLD/latent`, `ZLD/conditioning`. Minutes-long MiniMax H3 audio+video, window by window, after [RH-H3 Infinite](https://arxiv.org/abs/2612.24571) (RunningHub, code Apache-2.0). Their release is a four-step "self-forcing" student of H3 that continues a video 4.25 s at a time, carrying the last frames forward as history. Their own engine needs RTX 5090 kernels; these nodes bring the parts that matter into ComfyUI's native H3, so offloading, LoRAs and the rest of the pack keep working:

1. **Convert Checkpoint** unpacks the released 4-bit file (NVFP4 with a 16-point Hadamard rotation) into a normal fp8 or bf16 H3 checkpoint. The rotation and block scales are undone exactly; the 4-bit rounding of the release stays.
2. **RH-H3 Sigmas** gives the student's step plans (4 steps, or the two-pass 2+2 / 3+3 / 4+4 tiers that render pass 1 at about two-thirds size). Sample with `lcm` and CFG 1, as the student was trained.
3. **H3 Window Anchor** is the release's drift correction: it pulls each new window's latent statistics (channel means, low-energy components, frequency power, channel spread) back toward an anchor window, so colour and texture don't creep over minutes.
4. **H3 Reference to Video (Budget)** is the stock H3 Ref2VA conditioning with the release's reference budget: as more references are added (up to 9 images + 3 videos), each is shrunk, which roughly halves DiT time at the full set. One "hero" image keeps the larger size.

The weights carry the MiniMax H3 Community Licence plus the release's own terms; check them before sharing converted files.

<img src="docs/diagrams/rh-h3-infinite.svg" alt="RH-H3 Infinite wiring diagram" width="100%">

**Example workflow:** [rh-h3-infinite.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/rh-h3-infinite.json)

---------------------

#### RH-H3 Infinite Convert Checkpoint

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

**Example workflow:** [rh-h3-infinite.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/rh-h3-infinite.json)

Run it once; it writes `<output_name>_<weights>.safetensors` into `models/diffusion_models` and skips the work if that file exists. Load the result with **Load Diffusion Model**. Also available offline as `python tools/rh_h3_convert.py <in> <out> --weights fp8`. <!--zld-tags-->Added in pack 1.1.0.<!--/zld-tags-->

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| source | file in models/diffusion_models | The release file `rh_h3_infinite_exp4c_g080_nvfp4.safetensors`. | — |
| weights | fp8 / bf16 (fp8) | Output precision. | fp8 is about 33 GB and loads like any ComfyUI fp8 model; bf16 is about 66 GB with no extra rounding. |
| output_name | text (rh_h3_infinite_student) | Output file name without extension. | — |
| overwrite | on / off (off) | Replace an existing file of the same name. | — |
| **outputs** | report | What was written, tensor counts and size. | — |

---------------------

#### RH-H3 Sigmas

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

**Example workflow:** [rh-h3-infinite.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/rh-h3-infinite.json)

<!--zld-tags-->Added in pack 1.1.0.<!--/zld-tags-->

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| tier | 4 steps (one pass) / 2+2 / 3+3 / 4+4 (4 steps) | The release's step plans. Two-pass tiers render pass 1 small, upscale the latent, then finish. | More steps are slower and cleaner; 4 steps is the real-time setting. |
| shift | 1–30 (12) | Video flow shift. ComfyUI's H3 maps the audio stream's shift itself. | Leave it at the student's 12. |
| width, height | 64–8192, step 32 (1344 × 768) | Final size, used to compute the pass-1 size. | — |
| **outputs** | sigmas, pass1_sigmas, pass2_sigmas, pass1_width, pass1_height | The whole schedule, its two halves for two-pass tiers, and the pass-1 size. For the one-pass tier, pass 1 is the whole schedule and the size is unchanged. | — |

---------------------

#### H3 Window Anchor

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

**Example workflow:** [rh-h3-infinite.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/rh-h3-infinite.json)

Put it after each window's sampler (mode G), and/or on the frames you hand to the next window as history (mode C). Audio in an audio+video latent is passed through untouched. <!--zld-tags-->Added in pack 1.1.0.<!--/zld-tags-->

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| samples | LATENT | The window to correct. | — |
| reference | LATENT | The anchor, usually the first window. | — |
| mode | new window (G) / history ramp (C) / full (G) | G corrects a new window (release strength 0.6). C corrects the history frames, strongest on the oldest (release strength 1.0). full applies one strength to every frame. | — |
| strength | 0–1 (0.6) | How far each statistic is pulled toward the anchor. | Higher holds the look more firmly and can flatten deliberate changes (a lighting cue). 0 = off. |
| reference_frames | all / first 7 / last 7 (all) | Which anchor frames give the target statistics. | The release found the last seven a steadier anchor for long tails. |
| **outputs** | samples, report | The corrected latent and the per-statistic change. | — |

---------------------

#### H3 Reference to Video (Budget)

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

**Example workflow:** [rh-h3-infinite.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/rh-h3-infinite.json)

The same inputs and outputs as ComfyUI's MiniMax H3 Reference to Video, plus the budget switch. With `budget` off it behaves exactly like the stock node. <!--zld-tags-->Added in pack 1.1.0.<!--/zld-tags-->

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| clip, prompt | CLIP, text | H3 text encoder and prompt. Refer to references as `<Image 1>`, `<Video 1>` and so on. | — |
| width, height, length | 32–8192 (1344 × 768), 5–3600 step 17 (124) | Output size and frame count at 24 fps. | — |
| budget | on / off (on) | Shrink references as their number grows (the release's 9+3 plan). | Off keeps every reference at full size: slower, sometimes sharper identity. |
| hero_image | 1–9 (1) | Which image keeps the larger size. | Point it at the main character. |
| ref_image_1…9, ref_video_1…3 (+ ref_video_audio), ref_audio_1…3 | optional | Reference images, videos (24 fps) and audio. | — |
| vae, audio_vae | optional VAE | H3 video and audio VAEs, needed when references are given. | — |
| **outputs** | positive, latent, report | Conditioning, the empty latent with references in place, and the sizes chosen. | — |

---------------------

### CSVR guide videos (Box World)

`ZLD/conditioning`, `ZLD/model_patches`. Turn a Box World plan into a guide video that a video model "renders" into a real-looking scene, after [CSVR](https://arxiv.org/abs/2612.25010) ("Code as a World Simulator, Video Models as Real-Time Renderers"). The same plan from the Box World Planner can now drive JiT-World, an LTX-2.x guide workflow (IC-LoRA or LTXV Add Guide), a Design2Real proxy, or a SurfShot camera move.

* **Box World Guide Render** draws the plan from its camera. CSVR's tests rank guide styles: shaded coloured boxes follow motion best, then a white mesh, then an outline-only proxy. It also draws depth, the JiT-World outline video, and **DUVF**, the proxy format of [Design2Real](https://arxiv.org/abs/2612.24569)'s H3 Ref2VA adapter (log depth in red, a per-class colour code in green/blue, front faces marked; set a box's `"front"` field in the scene JSON).
* **CSVR Guide Priority** is CSVR's "state-prioritised" rendering: in early steps the model gives the guide extra attention weight, then hands control back so detail can settle. It multiplies each LTX guide's own strength per step.

What differs from the paper: CSVR encodes the guide in a separate pass, so guide tokens never look at the video being made; ComfyUI's LTX guides sit in the same sequence, and the weight applies both ways. The paper does not give its light direction, ambient level or ground colour, so they are inputs. The live streaming renderer is not ported. CSVR's code is under a non-commercial licence and none of it is copied here.

**Moving sunlight.** Boxes can also direct the light. Add a **Sun** in the planner's outliner, keyframe its direction and height, and Box World Guide Render draws the sunlight and the shadows it throws, through every gap between the boxes. Give the render to MiniMax H3 reference-to-video as a reference video and add `light_prompt` to your prompt; it asks the model to put every bright patch and shadow where the guide has it. The idea comes from a [community post](https://www.reddit.com/r/StableDiffusion/comments/1ys6h4a/blocking_can_also_control_lighting/).

* Use plain grey boxes and the white mesh style. Box colours leak into the result.
* Rough boxes are enough, because the model draws its own furniture into the shadows.
* **+ Room** adds a grey room with a window opening to start from. Switch off *Casts a shadow* for window glass.
* Light doesn't bounce; the sun's *Light in the shade* sets how dark the shadows are.

<img src="docs/images/box-world-sun.png" alt="Three frames of a white mesh guide: sunlight from a window crosses a room while a door opens" width="100%">

<img src="docs/diagrams/box-world-sun.svg" alt="Moving sunlight from a box world wiring diagram" width="100%">

**Example workflow:** [box-world-sun.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/box-world-sun.json)

<img src="docs/diagrams/csvr-guides.svg" alt="CSVR guide videos wiring diagram" width="100%">

**Example workflow:** [csvr-guides.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/csvr-guides.json)

---------------------

#### Box World Guide Render

<!--zld-tags--><img alt="node v1.3.0" src="https://img.shields.io/badge/node%20version-1.3.0-57606a?style=flat-square"><details><summary>Update history</summary><ul><li><b>1.3.0</b> (2026-12-30): Optional <code>planner_sun</code> and <code>shadow_samples</code>: the planner's sun with soft shadows. New output <code>light_prompt</code> with <code>video_number</code> and <code>picture_number</code>. Plans without a sun draw exactly as before.</li><li><b>1.2.0</b> (2026-12-20): Backdrop image cards from the planner are painted with their picture in the shaded coarse RGB style.</li><li><b>1.1.0</b> (2026-12-17): Boxes may carry optional <code>pitch</code> and <code>roll</code> besides <code>yaw</code> (used by Box Actor Program's limbs). Plans without them draw exactly as before.</li></ul></details><!--/zld-tags-->

**Example workflow:** [csvr-guides.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/csvr-guides.json)

<!--zld-tags-->Added in pack 1.1.0.<!--/zld-tags-->

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| plan | BOX_PLAN | From Box World Planner: boxes, keyframes, camera path, size and length. | — |
| style | shaded coarse RGB / white mesh / outline (JiT-World) / depth / DUVF (Design2Real) (shaded) | How the boxes are drawn. | Shaded follows motion best in the paper. DUVF is for the Design2Real adapter; boxes labelled wall, floor, door and similar count as structure. |
| ground | checker / plain / none (checker) | Ground plane at height 0. | A faint checker gives the model camera-motion cues. |
| light_azimuth | −180–180 (−150) | Direction the light comes from. | Not given in the paper. The default lights the faces the default camera sees. |
| light_elevation | 0–90 (50) | Height of the light. | Lower gives longer shading gradients. |
| ambient | 0–1 (0.35) | Light on faces turned away. | Lower gives stronger shape cues, darker backs. |
| ground_color, sky_color | hex (#8c8a84, #b9c7d6) | Ground and sky colours. | — |
| planner_sun | on / off (on) | Use the planner's keyframed sun with shadows, in the shaded and white mesh styles. It replaces light_azimuth, light_elevation and ambient. | No effect if the plan has no sun. |
| shadow_samples | 1–64 (8) | Rays per pixel toward the sun. | More gives smoother shadow edges and is slower. 1 = hard edges. |
| video_number | 1–9 (1) | Which reference video this guide is in your workflow, for light_prompt. | — |
| picture_number | 0–9 (0) | Which reference picture shows the place. Adds a line that takes its layout and materials, but not its light. | 0 = leave the line out. |
| **outputs** | guide_video, depth, boxes_mask, light_prompt | The guide frames, inverse depth (normalised), where boxes are, and the prompt lines for the light (empty without a sun). | — |

---------------------

#### CSVR Guide Priority

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

**Example workflow:** [csvr-guides.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/csvr-guides.json)

<!--zld-tags-->Added in pack 1.1.0.<!--/zld-tags-->

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| model | MODEL | LTX-2.x with guides added (LTXV Add Guide or an IC-LoRA guide workflow). | — |
| priority | list (4, 4, 1) | Guide weight per sampling step; the last value repeats. | Paper: 2 steps 4, 1; 3 steps 4, 4, 1; 4 steps 4, 4, 1, 1. Higher early values follow the boxes more tightly. |
| guides | list or all (all) | Which guides to prioritise, by the order they were added (0, 1, …). | — |
| **outputs** | model | The patched model. Chains with other model wrappers. | — |

---------------------

### Donor Motion Window

`ZLD/model_patches` and `ZLD/utils`. MiniMax H3: a new clip borrows an earlier clip's motion without training, poses or optical flow. Early sampling steps and early transformer blocks set layout and motion; later ones settle the look. So the donor clip's saved latent is added as extra keyframe tokens at the same time positions as the new clip's frames, but only during the first steps (default steps 0 to 2 of 8) and only visible to the early blocks (default 0 to 19 of 50). Then it is dropped, and the prompt and references decide who and what is on screen. This is a clean-room re-implementation of the idea published as [H3 Latent Steer](https://github.com/randallvollen-boop/h3-latent-steer), written from its write-up; none of its code is used.

`slots` picks which donor latent frames ride along: `all` covers the whole clip with one keyframe; a list such as `0,5,10,15` places single frames at their own times, which keeps the beat of the motion with less of the donor's set leaking in. Outside the listed blocks the new clip's tokens cannot see the donor at all (an exact key mask), while the donor tokens still see everything. `end_step` is the main dial: later means closer timing and more of the donor's framing and look.

**Motion Match Score** measures the result: frame differences over a grid of cells, correlated over the whole clip (1 = the same movement, 0 = unrelated), with a search for a time shift. It scores where and when things move, not who is on screen. Checks, tiny random H3 only: the donor tokens sit on the new clip's time grid; they are present only in the window and only in the listed blocks, and hiding them changes the output; Motion Match finds a known lag.

<img src="docs/diagrams/donor-motion-window.svg" alt="Donor Motion Window wiring diagram" width="100%">

**Example workflow:** [donor-motion-window.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/donor-motion-window.json)

---------------------

#### Donor Motion Window (model patch)

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

**Example workflow:** [donor-motion-window.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/donor-motion-window.json)

<!--zld-tags-->Added in pack 1.2.0.<!--/zld-tags-->

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| model | MODEL | MiniMax H3 (with its usual reference / keyframe conditioning). | — |
| donor_latent | LATENT | The donor clip's saved H3 latent, same width and height. A longer donor is cut to the new clip's length. | — |
| slots | all or list (all) | Donor latent frames to use, e.g. `0,5,10,15` or `0-8`. | Fewer slots copy the rhythm, less of the set. |
| start_step / end_step | 0–1000 (0 / 2) | Sampling steps (from 0, inclusive) with the donor present. | Later end = closer timing, more donor look. |
| blocks | range or all (0-19) | Blocks that can see the donor. | More blocks pass on more appearance. |
| hide_outside_blocks | on/off (on) | Mask the donor from the other blocks. | Off = every block sees it during the window. |
| donor_audio | on/off (off) | Also add the donor's audio latent. | Not in the original write-up. |
| **outputs** | MODEL | Patched model; chains with other patches. | — |

---------------------

#### Motion Match Score

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

**Example workflow:** [donor-motion-window.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/donor-motion-window.json)

<!--zld-tags-->Added in pack 1.2.0.<!--/zld-tags-->

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| donor_frames, new_frames | IMAGE | Decoded donor and new clips. The new clip is resized to the donor's size. | — |
| grid | 1–32 (4) | Cells per side. | More cells = more local. |
| max_lag | 0–240 (24) | Largest time shift searched, in frames. | — |
| log_tag | text (empty) | Appends the scores to `output/zld_runs/<tag>.jsonl`. | — |
| **outputs** | motion_match, best_match, lag_frames, report | Score at zero shift, best score over shifts, the shift (positive = the new clip moves later). | — |

---------------------

### Box-world actors and shot planning

`ZLD/conditioning` and `ZLD/utils`. Three nodes that work on a Box World Planner plan, after two papers on generating video from a "code world": [WorldMax](https://arxiv.org/abs/2612.25832) and [Agentic Programming of Articulated Motion](https://arxiv.org/abs/2612.25288), with the review checklist from [AuraWorld](https://arxiv.org/abs/2612.26709).

* **Box Actor Program** turns one box of the plan into an animated stand-in made of boxes with joints: walking, running, idling, waving, jumping or sitting, for a person or a four-legged animal. The program is baked into ordinary keyed boxes, so the JiT-World renderer, the CSVR guide videos and SurfShot see it with no changes. Every motion setting is a slider: change one and re-render, and the rest of the plan stays as it was. The stand-in box's keys give the path and facing; its size gives the actor's height and width. WorldMax found that a plain column with a head (`L0`) guides path, depth, timing and crossings as well as a fully jointed body (`L2`); arm gestures then come from the prompt. Boxes can now carry `pitch` and `roll` as well as `yaw`, which the limbs use.
* **Box World Shot Graph** plans a multi-shot sequence from the plan's own visibility. For each cut it measures how much of what is on screen just before is still on screen just after. Little overlap: the next shot can be generated at the same time as the previous one. A lot: it must continue from the previous shot's last frame. In between: it takes the previous last frame only as an appearance reference. Shots are grouped into generation waves. The report also lists AuraWorld's four review points for each shot: camera and event order; layout, count and state; appearance and identity; motion and scale.
* **Scale Lock Reference** checks a repainted first frame against the plan. Image models tend to enlarge a subject toward portrait size, which then pulls the video away from the plan. It compares the subject's height with its box's projected height (WorldMax's band, 0.98 to 1.10) and its foot line (within 3% of the frame), and if needed rescales and shifts the picture about the foot point.

What is left out: the papers drive these steps with an LLM agent that writes the code world and repairs failed shots; here the plan is made in the planner and the steps are separate nodes. AuraWorld's per-world adapter training is not included. Checks: the knee joint stays attached through a walk, feet stay on the ground and the actor faces its path; all six motions and both bodies bake cleanly and render as guides; a hard camera cut is found and split into two shots; the scale lock brings an enlarged subject back into the band.

<img src="docs/diagrams/box-actor-programs.svg" alt="Box-world actors wiring diagram" width="100%">

**Example workflow:** [box-actor-programs.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/box-actor-programs.json)

---------------------

#### Box Actor Program

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

**Example workflow:** [box-actor-programs.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/box-actor-programs.json)

<!--zld-tags-->Added in pack 1.2.0.<!--/zld-tags-->

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| plan | BOX_PLAN | From Box World Planner (or another actor node). | Chain one node per actor. |
| actor_box | text (person) | Id of the stand-in box. | — |
| body | biped (person) / quadruped (dog, horse) | Body plan. | — |
| motion | walk / run / idle / wave / jump / sit (walk) | The motion program. Outside the frame range the actor idles; sit holds after the end. | — |
| detail | L2 articulated / L0 column + head (L2) | Jointed limbs, or a column and head. | L0 leaves gestures to the prompt. |
| start_frame / end_frame | frames (0 / −1) | When the motion runs; −1 = last frame. | — |
| cadence | 0–6 (0) | Steps (or waves) per second. | 0 = from the distance travelled, so feet don't slide. |
| stride_deg, knee_deg, arm_swing_deg | degrees (28, 45, 25) | Hip swing, knee bend, arm swing. | — |
| bounce | 0–0.5 m (0.03) | Up-and-down bob per step. | — |
| lean_deg | −30–45 (3) | Forward lean of the torso. | — |
| jump_height | 0–3 m (0.4) | Peak height of a jump. | — |
| face_direction_of_travel | on/off (on) | Turn the actor toward where it moves. | Off = use the stand-in's yaw. |
| hide_stand_in | on/off (on) | Hide the stand-in box once the parts replace it. | — |
| **outputs** | plan, preview, program | The plan with the actor's parts, a small shaded preview, and the program's settings as JSON. | — |

---------------------

#### Box World Shot Graph

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

**Example workflow:** [box-actor-programs.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/box-actor-programs.json)

<!--zld-tags-->Added in pack 1.2.0.<!--/zld-tags-->

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| plan | BOX_PLAN | The plan with its camera path. | — |
| cuts | frames or auto (auto) | Where new shots start, e.g. `96, 180`. | auto = camera keys one frame apart, or keys marked `cut`. |
| tau_parallel | 0–1 (0.2) | At or below this overlap the next shot is independent. | Paper: 0.20. |
| tau_serial | 0–1 (0.6) | At or above this overlap the next shot continues the last frame. | Paper: 0.60. |
| samples | 1–48 (5) | Frames sampled in the second before and after each cut. | Paper: 5. |
| min_visible | 0–1 (0.2) | Share of those samples an entity must be visible in to count. | Paper: 20%. |
| **outputs** | schedule_json, report | Each shot's frames, link to the previous shot and wave, as JSON and as text. | — |

---------------------

#### Scale Lock Reference

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

**Example workflow:** [box-actor-programs.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/box-actor-programs.json)

<!--zld-tags-->Added in pack 1.2.0.<!--/zld-tags-->

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| image, subject_mask | IMAGE, MASK | The repainted first frame and the subject's mask in it. | — |
| plan, box_id | BOX_PLAN, text (person) | The plan and the subject's box (a baked actor's parts count with it). | — |
| frame | frames (0) | Plan frame the picture shows. | — |
| mode | lock / check only (lock) | Fix the picture, or only report. | — |
| ratio_low / ratio_high | 0.5–2 (0.98 / 1.10) | Allowed height relative to the box's projected height. | — |
| foot_tolerance | 0–0.5 (0.03) | Allowed foot-line offset, as a share of frame height. | — |
| target_ratio | 0.5–1.5 (1.0) | Height aimed for when fixing. | — |
| **outputs** | image, mask, passed, report | Fixed picture and mask, whether the original passed, and the measured numbers. | — |

---------------------

### CoRAct Guider

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/guiders`. Makes every action that a prompt asks of a subject at the same time actually appear, on the right subject, after [Timing Is Not Enough (CoRAct)](https://arxiv.org/abs/2612.26978). With prompts like "a man talking (0-5 s) while giving a high five (2-4 s) and lifting sheet music (0-5 s)", video models tend to drop one of the overlapping actions or give it to the wrong person. You list the actions with their subjects and times; the guider then does two things. <!--zld-tags-->Added in pack 1.2.0.<!--/zld-tags-->

* **Text side:** each stretch of the clip with its own set of active actions gets its own copy of the prompt. In it, the subject's word is turned toward its current actions (agreeing actions turn it more, up to `phi_max`), and the verbs of actions that are not happening then are hidden. Subjects are kept apart from each other.
* **Attention side:** during the first steps (`guide_until`), the latent is nudged so the weakest current action gets attention where its subject is, and stays off the other subjects.

Works on Wan, LTX-2 and MiniMax H3. `positive` must be encoded from exactly `prompt`, with no picture tokens in the prompt.

What differs from the paper: the paper masks per frame in one model pass; here each stretch is its own model call per step, so a clip with three stretches costs three calls instead of one. The paper's appendix values are not public, so `phi_max`, `rho`, `alpha`, `lambda_e`, `tau`, `eta`, `guide_until` and the default blocks are starting points to tune. Checks, tiny random models only: token positions with the real Qwen tokenizer, hidden verbs are exactly invisible, the update lowers the binding loss, and guided runs complete on H3 and Wan.

<img src="docs/diagrams/coract-guider.svg" alt="CoRAct Guider wiring diagram" width="100%">

**Example workflow:** [coract-guider.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/coract-guider.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| model, clip | MODEL, CLIP | The video model and the text encoder that made `positive`. | — |
| positive, negative | CONDITIONING | Encoded from `prompt`; extra settings (keyframes, references) are kept. | — |
| prompt | text | The same prompt `positive` was encoded from. | — |
| events | one per line: `subject \| action \| start-end` | Each action, its subject and its time. Mark the subject's word with `*stars*`; `#2` for a second mention. | — |
| clip_seconds | 0–600 (5) | Clip length for the event times. | 0 = times are fractions of the clip. |
| cfg | 0–30 (5) | Guidance scale. | — |
| phi_max | 0–1.57 (0.8) | Largest turn of a subject's word toward its actions (radians). | 0 = no text-side change. |
| rho | 0.01–5 (0.5) | How much weak action directions are damped. | Higher = weak actions count less. |
| mask_scope | verb / whole action phrase (verb) | What is hidden for actions not happening then. | — |
| guide_until | 0–1 (0.2) | Share of steps with the attention nudge. | 0 = text side and masking only. |
| eta | 0–0.5 (0.03) | Nudge size relative to the latent. | Higher = stronger, risk of artefacts. |
| alpha | 0.05–1 (0.5) | Share of the weakest frames each action's loss looks at. | — |
| lambda_e | 0–5 (0.5) | Weight on keeping actions off other subjects. | — |
| tau | 0.01–2 (0.1) | Softness of "the weakest action". | Lower = only the weakest. |
| blocks | auto / all / range (auto) | Blocks whose attention is read. | auto = 37–87% of the depth. |
| solver | ODE (euler) / re-noise (lcm, H3 distilled) | How the step continues from the nudged latent. | Match your sampler. |
| **outputs** | guider, report | The guider and the plan (stretches, subjects, hidden words). | — |

---------------------

### ObsSplat helpers

`ZLD/utils`. Two small nodes for [ObsSplat](https://github.com/latrixlabs/obs-splat) ([ComfyUI nodes](https://github.com/latrixlabs/ComfyUI-ObsSplat)), a space-time video upscaler (Gaussian splats on tracked trajectories) that also adds in-between frames. They are not needed for ObsSplat itself; they make it easier to use on generated clips.

* **ObsSplat ROI From Mask** gives `ObsSplat Upscale ROI` its zoom box. That node takes one fixed box in low-res pixels; this one makes it from a mask (for example SAM3 on a face or a prop): one box that holds the subject on every frame, padded, kept to the video's shape so the zoom can replace the shot, and rounded to whole pixels. It also shows the crop.
* **ObsSplat Timing** keeps picture and sound together. With `time_scale` above 1, ObsSplat turns T frames into (T − 1) × time_scale + 1, so the frame rate is multiplied and the clip ends slightly earlier. The node gives the output frame count and frame rate, cuts the audio to match, and in reverse gives the 1 + 4k frame count to generate (MiniMax H3, LTX) for a wanted output length.

A useful pattern: generate at half size and half the frame rate, then let ObsSplat add the resolution and the in-between frames. ObsSplat was trained on real camera footage; its LoRA fine-tune (in the obs-splat package) can adapt it to your model's output. Checked by running ObsSplat's own ROI node on the box from this node: output size and frame count matched.

<img src="docs/diagrams/obssplat-helpers.svg" alt="ObsSplat helpers wiring diagram" width="100%">

**Example workflow:** [obssplat-helpers.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/obssplat-helpers.json)

---------------------

#### ObsSplat ROI From Mask

<!--zld-tags--><img alt="ZLD original" src="https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

**Example workflow:** [obssplat-helpers.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/obssplat-helpers.json)

<!--zld-tags-->Added in pack 1.2.0.<!--/zld-tags-->

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| mask | MASK | What to zoom into, one mask per frame or one for all. | — |
| images | IMAGE (optional) | The low-res video; sets the frame size and gives the crop preview. | — |
| padding | 0–2 (0.15) | Room around the mask on each side, as a share of the box. | — |
| aspect | frame / square / free (frame) | Box shape. | frame = same shape as the video. |
| multiple | 1–64 (8) | Round the box size up to this many pixels. | — |
| min_size | 8–4096 (64) | Smallest box side. | — |
| threshold | 0–1 (0.5) | Mask level that counts as inside. | — |
| **outputs** | y0, x0, y1, x1, crop_preview, report | The box for ObsSplat Upscale ROI, the cropped frames and the box as text. | — |

---------------------

#### ObsSplat Timing

<!--zld-tags--><img alt="ZLD original" src="https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

**Example workflow:** [obssplat-helpers.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/obssplat-helpers.json)

<!--zld-tags-->Added in pack 1.2.0.<!--/zld-tags-->

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| fps | 1–240 (24) | Frame rate of the video going into ObsSplat. | — |
| time_scale | 1–8 (2) | The same time_scale given to ObsSplat. | — |
| target_frames | frames (241) | Wanted output length, used when no images are connected. | — |
| images | IMAGE (optional) | The video going into ObsSplat; its frame count is used. | — |
| audio | AUDIO (optional) | The clip's sound, cut or padded to the output length. | — |
| **outputs** | generate_frames, output_frames, output_fps, audio, report | Frames to generate (1 + 4k), ObsSplat's output frames and rate, the matched audio. | — |

---------------------

### Stereo Branch Sampler

<!--zld-tags--><img alt="node v1.0.1" src="https://img.shields.io/badge/node%20version-1.0.1-57606a?style=flat-square"><details><summary>Update history</summary><ul><li><b>1.0.1</b> (2026-12-24): Dual-Path Latent Alignment (<code>dla_rho</code>) mixed two different noise draws in its clean estimate; fixed. The range now goes to 3. Runs with <code>dla_rho</code> at 0 are unchanged.</li></ul></details><!--/zld-tags-->

`ZLD/sampling` and `ZLD/utils`. A right eye for any image or video model, without training, after [StereoGraft](https://arxiv.org/abs/2612.29130), with the geometry options of [GeoSVS](https://arxiv.org/abs/2612.28176). The left eye is the model's normal run and comes out unchanged. After the first step listed in `schedule`, the right eye branches off. Every latent cell of the left view moves left by its disparity, so near surfaces move most and win where two cells land on the same place. Depth comes from Depth Anything 3 on the left view's current clean estimate. Cells that nothing lands on are disocclusions: background the left eye could not see. They start from a guess (the background just to their right) with fresh noise. Both views then keep denoising. At each later listed step, the right eye is shifted again from the left everywhere except its own disocclusions plus a `padding` margin. The two eyes agree on everything both can see, and the right eye invents only what the left eye could not see. `video to stereo` converts a clip you already have: the clip's path back to noise is found by inversion, the clip stays the left eye, and only the right eye is generated. <!--zld-tags-->Added in pack 1.3.0.<!--/zld-tags-->

It works with any sampler and any model family: flow models (Wan, LTX-2, MiniMax H3, Krea 2, Qwen-Image, Flux) and eps models (SDXL). It handles single images, batches of images and video. On LTX-2 and H3, only the video is shifted and the right eye carries the left eye's sound. Depth comes from the native **Load DA3 Model** node, either one frame at a time or 32-frame windows seen jointly as in the paper, or from any depth image you connect (brighter = nearer).

The GeoSVS options are for video. `cross_frame_fill` fills each disocclusion from other frames that did see that background: it uses Depth Anything 3's camera poses and keeps only samples whose depth agrees. `anchor_strength` then pulls the right eye's clean estimate toward that fill inside the holes, by a weight that fades with the noise level. `dla_rho` (Dual-Path Latent Alignment) steers the right eye's velocity toward the filled version, at the cost of one more model call per right-eye step. GeoSVS also masks moving objects; here the depth check is the only filter. Checks, tiny random models only: the left eye equals a plain run on every model tested; with zero disparity the right eye equals the left (the re-entry is exact); cross-frame fill recovers a hidden wall from other frames of a synthetic scene to 6e-8.

<img src="docs/diagrams/stereo-branch-sampler.svg" alt="Stereo Branch Sampler wiring diagram" width="100%">

**Example workflow:** [stereo-branch-sampler.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/stereo-branch-sampler.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| noise, guider, sampler, sigmas | as SamplerCustomAdvanced | The normal run; both eyes use them. | — |
| latent_image | LATENT | Text to stereo: an empty image or video latent. Video to stereo: the VAE-encoded clip, which becomes the left eye. | — |
| vae | VAE | Decodes the left eye's clean estimate for depth. | — |
| mode | text to stereo / video to stereo (text to stereo) | Generate both eyes, or keep a clip as the left eye and generate only the right. | — |
| schedule | text (5,10,15,20) | Steps after which the right eye is shifted from the left: the first is the branch, the rest are refreshes. `5,10,15,20` or `start:stop:step`. | Paper: Wan 2.1 at 50 steps `5,10,15,20`; LTX-2.3 at 50 steps `10:35:5`; video to stereo at 100 steps `30:80:10`. The last must be at most steps − 2. An earlier branch shares less of the left eye's layout. |
| max_disparity_px | 0–512 (32) | Disparity of the nearest surface, in output pixels; the farthest gets 0. | Paper: 32 px at 480–832 px wide. Higher = stronger depth effect and more disocclusion. A latent cell is 8 px on Wan, SDXL and Flux and 32 px on LTX-2, so small values may not move a cell. |
| padding | 0–8 (1) | Cells to the right of every hole also taken from the right eye at refreshes. | Hides seams at hole edges. Paper: 1. |
| invert_iters | 1–8 (2) | Video to stereo: fixed-point iterations per inversion step. | Paper: 2 on Wan, 3 on LTX-2.3. More = a closer inversion, one more model call each. |
| depth_mode | multiview windows (paper) / mono per frame | How Depth Anything 3 sees the video. | Multiview keeps the depth consistent over time. Mono is cheaper. |
| depth_resolution | 140–2520 (504) | Depth Anything 3 processing size. | Paper: 504. |
| da3_model | DA3_MODEL (optional) | From the native Load DA3 Model node. | Paper: DA3-Large. Cross-frame fill needs Small or Base, which give camera poses. |
| depth_image | IMAGE (optional) | Instead of Depth Anything 3: a fixed depth map or depth video, brighter = nearer. | — |
| cross_frame_fill | on / off (off) | GeoSVS: fill disocclusions from other frames that saw the background. Video only. | On = less invented background in moving shots. |
| anchor_strength | 0–2 (0.5) | GeoSVS anchor fusion: weight of the fill inside the holes, times the noise level. | Paper: 0.5. Higher follows the fill more closely. Only with cross_frame_fill. |
| dla_rho | 0–3 (0) | GeoSVS Dual-Path Latent Alignment strength. | Paper: 0.2–0.6; the released code uses 2. 0 = off; above 0 costs one more model call per right-eye step. |
| neighbor_frames | 1–64 (8) | Frames before and after searched by the cross-frame fill. | More finds more background and takes longer. |
| **outputs** | left, right, holes, report | The two latents, the disocclusion mask of the last shift (latent size), and a text report. | Decode both, then use Stereo Pair Compose. |

---------------------

#### Stereo Pair Compose

<!--zld-tags--><img alt="ZLD original" src="https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

**Example workflow:** [stereo-branch-sampler.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/stereo-branch-sampler.json)

<!--zld-tags-->Added in pack 1.3.0.<!--/zld-tags-->

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| left, right | IMAGE | The decoded eyes (same size and frame count). | — |
| layout | side by side / side by side (half width) / cross-eyed / top bottom / anaglyph red-cyan / anaglyph Dubois red-cyan (side by side) | Full-width SBS for VR players, half-width SBS for 3D TVs, cross-eyed (right eye on the left), over-under, or red-cyan anaglyph (plain, or Dubois' matrices with less ghosting). | — |
| **outputs** | IMAGE | The combined frames. | — |

---------------------

### History Attention Profile / Mask (SPAD)

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/model_patches`. When MiniMax H3 continues a clip or fills a gap, the earlier frames sit in the same sequence as the new ones: as keyframe or window-anchor condition rows, or as clean prefix frames of the target video (denoise mask 0). [SPAD](https://openreview.net/pdf?id=2b0M6Vi88P) ([code](https://github.com/refkxh/SPAD)) found that in video DiTs a stable set of blocks gives almost no attention to those earlier frames. **History Attention Profile** measures it: during one normal run it samples 64 queries of the generated rows in every block and records the share of their attention that lands on history rows. The profile is saved as `output/zld_history/<name>.json`. **History Attention Mask** then hides the history rows from the generated rows in the blocks with the least history mass: the `count` weakest, never one above `max_mass`. Those blocks attend only to the remaining keys, through the normal attention backend (no bias mask, exact). History rows themselves still read everything, and text, audio and reference rows are untouched unless `include_refs` is on. <!--zld-tags-->Added in pack 1.4.0.<!--/zld-tags-->

What it is for: less copy-and-paste from the earlier frames in blocks that were not using them anyway, a check on which blocks carry continuity (useful when you choose blocks for other patches), and less attention work in long continuations. SPAD trains its model under the mask; H3 was not trained that way. Profile first, mask only blocks whose mass is close to zero, and compare with an unmasked run. SPAD's other half, a trained confidence head that picks the number of denoising passes, is not included.

<img src="docs/diagrams/history-attention-profile.svg" alt="History Attention Profile wiring diagram" width="100%">

**Example workflow:** [history-attention-profile.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/history-attention-profile.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| model | MODEL | MiniMax H3 with condition frames or a clean prefix in the run. | — |
| profile_name | text (h3_history) | Saved as `output/zld_history/<name>.json` when sampling ends. | — |
| include_refs | on / off (off) | Also count reference image and audio rows as history. | Off = only condition frames and clean prefix frames. |
| log_tag | text (optional) | Run log name. | — |
| **outputs** | MODEL | Unchanged output; the profile is written as a side effect. | — |

---------------------

#### History Attention Mask (SPAD)

<!--zld-tags--><img alt="node v1.1.0" src="https://img.shields.io/badge/node%20version-1.1.0-57606a?style=flat-square"><details><summary>Update history</summary><ul><li><b>1.1.0</b> (2026-12-24): Optional <code>keep_recent_frames</code>: the last clean frames before the new ones stay visible in the masked blocks. Default unchanged.</li></ul></details><!--/zld-tags-->

<img src="docs/diagrams/history-attention-mask.svg" alt="History Attention Mask wiring diagram" width="100%">

**Example workflow:** [history-attention-mask.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/history-attention-mask.json)

<!--zld-tags-->Added in pack 1.4.0.<!--/zld-tags-->

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| model | MODEL | MiniMax H3. | — |
| profile_name | text (h3_history) | Profile written by History Attention Profile. | Ignored when layers is set. |
| count | 0–200 (10) | Mask the N blocks with the least attention on history. | SPAD used 10 of 30 layers on Wan 2.1 1.3B. 0 = every block under max_mass. |
| max_mass | 0–1 (0.05) | Never mask a block whose measured history mass is above this. | Lower = safer, fewer blocks masked. |
| layers | text (optional) | Explicit zero-based block list instead of a profile, e.g. `1,2,3,5,8` or `20-28`. | — |
| include_refs | on / off (off) | Treat reference rows as history too (hidden from generated rows in the masked blocks). | — |
| keep_recent_frames | 0–64 (0) | Clean latent frames right before a generated frame that stay visible in the masked blocks. | 0 = SPAD's setting, hide all history. 1–2 keeps the motion across the join and hides only older frames. |
| log_tag | text (optional) | Run log name. | — |
| **outputs** | MODEL | The patched model. | — |

---------------------

### Drag control for video and sound (DragAV)

Draw where things should go on the first frame, and MiniMax H3 moves them there, with sound that follows the motion. [DragAV](https://arxiv.org/abs/2612.34078) ([code](https://github.com/guangzhaoli/DragAV), Apache-2.0) is a small trained adapter for H3. This is a port to ComfyUI's native H3, so quantised checkpoints, offloading, samplers and the other H3 nodes keep working.

1. Put [DragAV.safetensors](https://huggingface.co/guangzhaoli/DragAV) in `models/loras`. The weights have their own terms of use.
2. Make the H3 latent and conditioning with a first frame, at any size H3 accepts. The adapter was trained at 704 × 384 and 124 frames, so start there if the motion is weak at another size.
3. Get tracks from **Drag Paths** (draw them), **Box Plan Tracks** (from a 3D box world), **Load Tracks (.npz)**, or ComfyUI's own track nodes.
4. **Apply DragAV** patches the model.

Tested on tiny random models, not yet on real checkpoints.

<img src="docs/diagrams/dragav.svg" alt="DragAV wiring diagram" width="100%">

**Example workflow:** [dragav.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/dragav.json)

---------------------

#### Drag Paths

<!--zld-tags--><img alt="node v1.2.0" src="https://img.shields.io/badge/node%20version-1.2.0-57606a?style=flat-square"><details><summary>Update history</summary><ul><li><b>1.2.0</b> (2026-12-24): A timeline with one track per path and limb, a playhead and keyframes you can drag; a ring that rotates a patch; undo and redo. The turn slider became keyframes; saved ones are converted.</li><li><b>1.1.0</b> (2026-12-24): Limbs with joints that pivot and bend, with poses over time; a turn slider for paths; still points now stay off the moving object (<code>free_zone</code>, and the whole <code>object_mask</code>). The board takes the size of the connected latent or the shape of the connected picture (<code>width</code> and <code>height</code> 0).</li></ul></details><!--/zld-tags-->

`ZLD/conditioning`. A drawing board inside the node. Connect the first frame to see it behind the paths: the board takes the picture's shape, whatever its size, and Apply DragAV scales the tracks to the video. (If the node before it shows no picture, run once and it appears.) Shift + click pins a point that must stay still. <!--zld-tags-->Added in pack 1.5.0.<!--/zld-tags-->

- **Path** slides a patch along the line you draw. Each path has its own size, timing and growth. The **ring** around the selected patch rotates it: turn the ring and the patch turns around its centre. Full turns add up, and Shift snaps to 15 degrees. Drag the centre of the patch to push it off the line. A single click places a patch without a line, to turn or move with keyframes only.
- **Limb** bends. Click the joints in order (hip, knee, foot) and press Enter. Then drag a joint: everything after it swings around the joint before it, and the parts keep their length. Hold Alt while dragging to change a part's length, for a leg that comes toward the camera. In the first frame you correct where the joints sit on the picture.
- **Timeline.** Every path and limb has its own track. Click a track to select it, the same as clicking it on the picture. Drag the ruler to move the playhead (arrow keys step one frame), then turn a ring, drag a centre or pose a limb: that sets a keyframe at the playhead. A kick is one pose in the middle and one back at the end. Drag a diamond to retime a keyframe, right-click it to remove it. The first frame is always the picture itself, so nothing is turned there.

**Play** (space bar) previews the motion at the speed of the clip, **Undo** (Ctrl + Z) takes back one edit, and the `preview` output shows the exact dots the model gets. Make a limb wide enough to cover the whole leg or arm (the size slider), or connect an `object_mask`: still points that land on a moving part hold it in place. For a limb that turns more than 180 degrees, add a pose in between.

- **Path** slides a patch along the line you draw. Each path has its own size, timing, growth and turn (degrees around its centre).
- **Limb** bends. Click the joints in order (hip, knee, foot) and press Enter. Then drag a joint: everything after it swings around the joint before it, and the parts keep their length. **pose time** chooses the moment you are posing, so a kick is one pose at 50% and one back at 100%. Hold Alt while dragging to change a part's length, for a leg that comes toward the camera. At pose time 0 you correct where the joints sit on the picture.

**Play** previews the motion, and the `preview` output shows the exact dots the model gets. Make a limb wide enough to cover the whole leg or arm (the size slider), or connect an `object_mask`: still points that land on a moving part hold it in place. For a turn of more than 180 degrees, add a pose in between.

**Example workflow:** [dragav.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/dragav.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| drags | editor | Path: drag to slide a patch along a line; turn the ring around the patch to rotate it. Limb: click the joints (hip, knee, foot), press Enter, then drag a joint to pose it; the parts pivot around their joints. Both set a keyframe at the playhead of the timeline, which has one track per path or limb. Shift + click pins a point that must stay still. | — |
| width | 0–4096 (0) | Width of the drawing board. | 0 = automatic: the latent's size, else the shape of the picture. |
| height | 0–4096 (0) | Height of the drawing board. | 0 = automatic: the latent's size, else the shape of the picture. |
| frames | 5–1024 (124) | Number of frames. Read from the latent when one is connected. H3 clips have 17 n + 5 frames; other lengths are resampled to the latent's length by Apply DragAV. | — |
| points_per_drag | 1–2000 (200) | Track points inside each moving patch or limb for a 704 x 384 board; larger boards get more in proportion to their area. | — |
| hold_background | on / off (on) | Pin a grid of still points over the rest of the picture, so the camera and the background stay put. | Off = everything you did not draw on is free to move. |
| background_spacing | 8–256 (32) | Distance in pixels between the still points. | — |
| timing | even speed / as drawn (even speed) | even speed: constant speed along the path. as drawn: repeats the speed of your hand, including pauses. | — |
| seed | 0–2^64 (0) | Which points inside the patch are used. | — |
| image | IMAGE, optional | The first frame. It is shown behind the paths, and with width and height at 0 the board takes its shape. | — |
| object_mask | MASK, optional | Limits the moving points to this mask; with several paths each masked pixel follows the path that starts nearest to it. A limb takes the masked pixels within its size. | — |
| coordinates | STRING, optional | Pixel coordinates from a spline editor ([{"x": .., "y": ..}, ...], or a list of such lists). Replaces the drawn paths. | — |
| free_zone | 1–10 (2) | Keeps the still background points away from the moving patch or limb, as a multiple of its size. Still points that land on the object hold it in place. Not used with object_mask. | Raise it when the object is much larger than the patch; 1 = still points go right up to it. |
| latent | LATENT, optional | The MiniMax H3 latent you sample. With width and height at 0 the board takes its exact size, and always its number of frames. | — |
| **outputs** | tracks, preview | Point tracks, and a picture of the paths. | — |

---------------------

#### Box Plan Tracks

<!--zld-tags--><img alt="ZLD original" src="https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square"> <img alt="node v1.0.1" src="https://img.shields.io/badge/node%20version-1.0.1-57606a?style=flat-square"><details><summary>Update history</summary><ul><li><b>1.0.1</b> (2026-12-24): The tracks carry their picture size, so Apply DragAV can scale them.</li></ul></details><!--/zld-tags-->

`ZLD/conditioning`. Turns a [Box World Planner](#box-world-planner) plan into tracks that are right in 3D: points on a box follow the box, all others follow the camera, and points are hidden while something passes in front of them. Make the first frame from the same plan, so that picture and boxes line up. <!--zld-tags-->Added in pack 1.5.0.<!--/zld-tags-->

<img src="docs/diagrams/box-plan-tracks.svg" alt="Box Plan Tracks wiring diagram" width="100%">

**Example workflow:** [box-plan-tracks.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/box-plan-tracks.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| plan | BOX_PLAN | From Box World Planner. Points on each box follow the box; the rest follows the camera. | — |
| width | 32–4096 (704) | Picture width. Match the shape of the H3 latent; Apply DragAV scales to its size (DragAV was trained at 704 x 384). | — |
| height | 32–4096 (384) | Picture height. | — |
| frames | 5–1024 (124) | Number of frames. H3 clips have 17 n + 5 frames; other lengths are resampled to the latent's length by Apply DragAV. | — |
| spacing | 4–256 (16) | Distance in pixels between the points on the first frame. | — |
| far_distance | 1–10000 (100) | Distance in metres given to sky and anything further away. | Larger = the background moves less when the camera travels. |
| **outputs** | tracks, preview | Point tracks, and a picture of the paths. | — |

---------------------

#### Load Tracks (.npz)

<!--zld-tags--><img alt="node v1.0.1" src="https://img.shields.io/badge/node%20version-1.0.1-57606a?style=flat-square"><details><summary>Update history</summary><ul><li><b>1.0.1</b> (2026-12-24): The tracks carry their picture size, so Apply DragAV can scale them.</li></ul></details><!--/zld-tags-->

`ZLD/conditioning`. Reads the track files of the DragAV project from ComfyUI's input folder. Files with pickled content are refused. <!--zld-tags-->Added in pack 1.5.0.<!--/zld-tags-->

<img src="docs/diagrams/load-tracks-npz.svg" alt="Load Tracks wiring diagram" width="100%">

**Example workflow:** [load-tracks-npz.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/load-tracks-npz.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| file | file list | A .npz in ComfyUI's input folder with tracks_xy [frames, points, 2] in pixels and valid [frames, points] (the DragAV format). | — |
| width | 32–4096 (704) | Picture width. Match the shape of the H3 latent; Apply DragAV scales to its size (DragAV was trained at 704 x 384). | — |
| height | 32–4096 (384) | Picture height. | — |
| source_width | 1–8192 (704) | Width of the picture the file's pixel coordinates refer to. | — |
| source_height | 1–8192 (384) | Height of the picture the file's pixel coordinates refer to. | — |
| **outputs** | tracks, preview | Point tracks, and a picture of the paths. | — |

---------------------

#### Apply DragAV (MiniMax H3)

<!--zld-tags--><img alt="node v1.0.1" src="https://img.shields.io/badge/node%20version-1.0.1-57606a?style=flat-square"><details><summary>Update history</summary><ul><li><b>1.0.1</b> (2026-12-24): Tracks from Drag Paths, Box Plan Tracks and Load Tracks are scaled to the latent; the console says how many tracks move and how far.</li></ul></details><!--/zld-tags-->

`ZLD/model_patches`. Loads the adapter, encodes the tracks as a video of coloured dots, and adds them to the model as extra clean rows. In five blocks, picture tokens under a track are pulled toward the first-frame token the track came from. Only the sound reads the motion's speed and direction changes. <!--zld-tags-->Added in pack 1.5.0.<!--/zld-tags-->

**Example workflow:** [load-tracks-npz.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/load-tracks-npz.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| model | MODEL | MiniMax H3. Connect other H3 patches before or after this node. | — |
| adapter | file list | DragAV.safetensors (guangzhaoli/DragAV on Hugging Face), placed in models/loras. The adapter weights have their own terms of use. | — |
| vae | VAE | The MiniMax H3 video VAE; it encodes the dot video of the tracks. | — |
| tracks | TRACKS | From Drag Paths, Box Plan Tracks or Load Tracks, scaled to the latent by themselves; or ComfyUI's own track nodes, in pixels of the output size. | — |
| latent | LATENT | The H3 latent you sample (size and length are read from it). | — |
| strength | 0–2 (1) | Strength of the adapter's LoRA part. The motion modules always run at full strength. | 1.0 = as trained. |
| audio_guidance | 0–10 (0) | Extra push of the sound toward the drawn motion. | 0 = off; any other value runs the model twice per call. |
| max_points | 1–20000 (1500) | If there are more visible tracks, a random subset of this size is used. | — |
| seed | 0–2^64 (0) | Dot colours and the random subset. | — |
| **outputs** | model, track_video | The patched model, and the dot video the model was shown. | — |

---------------------

### Workspace Loop

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/model_patches`. [A Place to Think](https://arxiv.org/abs/2612.32314) finds that a video model works out *what will happen* in a band of middle blocks during the first steps. This node runs that band several times in a row, while the first and last frames are reset before each extra pass. It differs from [Loop Blocks](#loop-blocks-hidden-state-refinement), which repeats every block on its own. <!--zld-tags-->Added in pack 1.5.0.<!--/zld-tags-->

**Expect little on ordinary models.** The paper's large gains come from training the loop. With an untrained model, as here, it reports a small gain on maze videos (46.0 to 49.3% solved with eight passes), within the error bars. Tested on tiny random models, not yet on real checkpoints.

<img src="docs/diagrams/workspace-loop.svg" alt="Workspace Loop wiring diagram" width="100%">

**Example workflow:** [workspace-loop.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/workspace-loop.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| model | MODEL | The model to patch. | — |
| passes | 1–16 (2) | How often the band of blocks runs. | 1 = off. The paper uses 8 on a loop it trained; an untrained model drifts with many passes. |
| first_steps | 0–1 (0.22) | Share of the sampling steps, from the start, that loop. The plan of a video is made in the first steps. | — |
| band_start | 0–1 (0.3) | Where the band begins, as a share of the model's depth. | — |
| band_end | 0–1 (0.5) | Where the band ends. | — |
| reset_end_frames | on / off (on) | Set the first and last latent frame back to their state at the start of the band before each extra pass, as in the paper; only the frames between carry the thought on. No effect on images. | — |
| blocks | text (auto), optional | auto uses band_start / band_end. Or give a range such as 9-14. | — |
| **outputs** | MODEL | The patched model. | — |

---------------------

### Anchor Frame Bridge

`ZLD/conditioning`. Clips made from a first and a last frame often lose the subject somewhere in between. [Anchor Frame Bridge](https://arxiv.org/abs/2612.38254) (ICLR 2026) fixes this without training: run the clip backwards, find where the forward clip is least steady, and pin a good frame from the backwards run at that spot.

1. Make a draft with the frames swapped (last frame first) and a prompt that tells the action in reverse. Stopping at step 15 of 50 is enough.
2. **Anchor Frame Pick** finds the weak spot and picks the picture that can hold it.
3. **Anchor Frame Conditioning** pins it in the final run, together with your first and last frame.

**With only one given frame** there is no second end to run backwards from, so the paper's trick has nothing to borrow. The modes `first frame only` and `last frame only` do something simpler, which is not in the paper: take the last steady frame of a draft before it breaks, pull its colours back to the given picture, and pin that. Drift is then limited to the stretch after the anchor.

The paper measures steadiness with LPIPS, which ComfyUI doesn't ship. Here it is edges and local contrast at four scales, or CLIP vision features if connected. Tested on tiny random models, not yet on real checkpoints.

<img src="docs/diagrams/anchor-frame-bridge.svg" alt="Anchor Frame Bridge wiring diagram" width="100%">

**Example workflow:** [anchor-frame-bridge.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/anchor-frame-bridge.json)

---------------------

#### Anchor Frame Pick

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

Finds the least steady place of a draft and gives the picture and frame number to pin. <!--zld-tags-->Added in pack 1.6.0.<!--/zld-tags-->

**Example workflow:** [anchor-frame-bridge.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/anchor-frame-bridge.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| draft | IMAGE | A quick draft of the clip, in the order it was made. For 'first and last frame' and 'last frame only', make it backwards: last frame as the start, first frame (if any) as the end, prompt told in reverse. It may stop at about a third of the steps; decode the sampler's denoised_output. | — |
| mode | first and last frame (paper) / first frame only / last frame only (first and last frame (paper)) | Which frames you were given. With both ends the anchor is borrowed from the backwards draft, where it is still close to its start (the paper). With one end it is the last steady frame before the draft breaks, with its colours pulled back to the given frame. | — |
| anchors | 1–5 (1) | Paper: 1 for clips of about 5 seconds, 2 or 3 for 10 seconds. | More ties the motion down. |
| clip_vision | CLIP_VISION, optional | Judge frames by CLIP vision features instead of edges and contrast. Closer to the paper's LPIPS measure of what people notice. | — |
| margin | 0.01–0.45 (0.1) | Share of the clip at each end where no break is looked for. Not in the paper. | — |
| match_colors | on / off (on) | One given frame only: pull the anchor's brightness and colours back to it. | — |
| final_length | 0–100000 (0) | Length of the final clip if it differs from the draft. | 0 = the same. |
| **outputs** | anchors, frames, first_frame_number, plot | The chosen pictures, their frame numbers for Anchor Frame Conditioning, the first number on its own, and a plot of where the draft is unsteady. | — |

---------------------

#### Anchor Frame Conditioning

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

Pins any pictures at any frames, not just anchors. It uses each model's own method: the concat image and mask on Wan image-to-video, native guides on MiniMax H3 and LTX-2. On Wan, frames in the middle snap to the start of a latent frame (every 4th picture). <!--zld-tags-->Added in pack 1.6.0.<!--/zld-tags-->

**Example workflow:** [anchor-frame-bridge.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/anchor-frame-bridge.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| positive | CONDITIONING | Positive prompt. | — |
| negative | CONDITIONING | Negative prompt. | — |
| vae | VAE | The video VAE of the model. | — |
| latent | LATENT | The empty video latent. Wan image-to-video and first-last-frame models, MiniMax H3 and LTX-2 are told apart by it. | — |
| frames | text (empty) | Frame number of each anchor picture, e.g. 41 or 28, 56. From Anchor Frame Pick. Negative numbers count from the end. | — |
| anchors | IMAGE, optional | The pictures to pin. | — |
| start_image | IMAGE, optional | First frame, if the clip has one. | — |
| end_image | IMAGE, optional | Last frame, if the clip has one. | — |
| strength | 0–1 (1) | LTX only: how firmly the pictures are held. | — |
| **outputs** | positive, negative, latent, report | Conditioning and latent for the sampler, and which frames were pinned. | — |

---------------------

### Box Joint (Door, Lid, Drawer)

<!--zld-tags--><img alt="ZLD original" src="https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/conditioning`. Opens and closes doors, lids, flaps and drawers in a [box world](#box-worlds-jit-world). Name the box, choose where it hinges or which way it slides, and say when. Handles and anything else listed in `attached` move with it. A door in a wall that moves keeps swinging on its hinge. <!--zld-tags-->Added in pack 1.6.0.<!--/zld-tags-->

The motion is written into the plan as ordinary keys, so every node that reads a plan sees it. The joint description (hinge or slide, axis, pivot, range) follows [RISE](https://arxiv.org/abs/2612.38588), which recovers such joints from generated rooms with trained models; those are not part of this node.

<img src="docs/diagrams/box-world-sun.svg" alt="Box Joint (Door, Lid, Drawer) wiring diagram" width="100%">

**Example workflow:** [box-world-sun.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/box-world-sun.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| plan | BOX_PLAN | From Box World Planner. Chain several Box Joint nodes for several doors. | — |
| box | text (door) | Id of the box that moves, in its closed position. | — |
| joint | door, hinge on its left / door, hinge on its right / lid, hinge at the back / oven door, hinge at the bottom / flap, hinge at the top / drawer, slides to the front / slides to the back / sliding door, to the left / sliding door, to the right / slides up / slides down (door, hinge on its left) | Where it hinges or which way it slides. Left, right and front are seen from the box's front (-y side, the side facing the planner's default camera). | — |
| angle | -180–180 (90) | Hinges: how far it opens, in degrees. | Positive opens toward the front or upward, negative the other way. |
| distance | -20–20 (0.4) | Slides: how far it moves, in metres. | — |
| start_frame | 0–100000 (0) | It starts to open here. | — |
| end_frame | -1–100000 (-1) | It is fully open here. | -1 = last frame. |
| close_start | -1–100000 (-1) | It starts to close again here. | -1 = it stays open. |
| close_end | -1–100000 (-1) | It is closed again here. | -1 = last frame. |
| attached | text (empty), optional | Ids of boxes that move with it, separated by commas: a handle, a sign, things lying in a drawer. | — |
| **outputs** | plan, preview, joint_info | The plan with the motion in it, a small preview, and the joint as JSON (type, range, frames). | — |

---------------------

### Box World to WorldVerse Scene

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/utils`. Tencent's [WorldVerse](https://arxiv.org/abs/2612.39578) renders long camera moves through a persistent scene. It already runs in ComfyUI with [Comfyui-WorldVerse-T8](https://github.com/T8mars/Comfyui-WorldVerse-T8), so this pack doesn't repeat it. This node writes a planned box world, its camera path and your first frame as the scene folder that pack loads. Pictures from [Box World Surface Memory](#box-world-surface-memory) can replace the plain box colours. <!--zld-tags-->Added in pack 1.6.0.<!--/zld-tags-->

<img src="docs/diagrams/box-world-worldverse.svg" alt="Box World to WorldVerse Scene wiring diagram" width="100%">

**Example workflow:** [box-world-worldverse.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/box-world-worldverse.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| plan | BOX_PLAN | The box world and its camera path. The first camera must be the view of first_frame. | — |
| first_frame | IMAGE | A picture of the scene from the plan's first camera, at the plan's size. | — |
| prompt | text (empty) | The scene description, saved with the scene. | — |
| name | text (box_world) | Folder name under output/worldverse_scenes. A number is added if it exists. | — |
| guide | on / off (on) | Also write the boxes as the 3D guide (colour, depth, opacity). | Off = cameras and pictures only. |
| colors | IMAGE, optional | Real colours for the guide, one picture per plan frame: the canvas of Box World Surface Memory. | Without it the guide shows the plain box colours, which WorldVerse was not trained on. |
| coverage | MASK, optional | Coverage that belongs to colors. Uncovered pixels are left out of the guide. | — |
| keep_colors | on / off (off) | Mark covered pixels as must-keep. WorldVerse's own default is off: imperfect colours are then repaired instead of copied. | — |
| references | IMAGE, optional | More pictures of the scene at the plan's size, taken from the plan's camera at reference_frames. | — |
| reference_frames | text (empty), optional | Plan frame of each reference picture, e.g. 40, 80. | — |
| scale | 0.001–10000 (5) | Camera positions are divided by this. | 5 = WorldVerse's value for scenes in metres. |
| **outputs** | scene_folder | Path of the scene folder. | — |

---------------------

### Pose Rank Positions

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/model_patches`. An experiment. Video models place frames in time only, so a camera that returns to a spot after ten seconds is far away from its first visit. [WorldVerse](https://arxiv.org/abs/2612.39578) trains a model whose frame positions follow the camera's place instead. This node tries a small share of that on ordinary Wan and MiniMax H3 models: frames that stand in the same place get closer positions in the early steps. <!--zld-tags-->Added in pack 1.6.0.<!--/zld-tags-->

A full swap would take the model's sense of time away, so keep `blend` low. Tested on tiny random models, not yet on real checkpoints.

<img src="docs/diagrams/pose-rank-positions.svg" alt="Pose Rank Positions wiring diagram" width="100%">

**Example workflow:** [pose-rank-positions.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/pose-rank-positions.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| model | MODEL | Wan family or MiniMax H3. | — |
| blend | 0–1 (0.2) | How far each frame's position in time is replaced by where its camera stands. | 0 = off. 1 = the paper's trained setting, which an untrained model is not ready for. |
| start_percent | 0–1 (0) | Where in the run it begins. | 0 = from the first step. |
| end_percent | 0–1 (0.4) | Only the early steps, where the layout is decided. | — |
| plan | BOX_PLAN, optional | Camera path from Box World Planner. | — |
| path | SURFSHOT_PATH, optional | Or a camera path from SurfShot Camera Path. Needs frames. | — |
| da3_geometry | DA3_GEOMETRY, optional | Or measured cameras of a reference video (Depth Anything 3 multi-view, GenMap). | — |
| frames | 2–100000 (81) | Length of the clip in pictures, for path. | — |
| tolerance | 0–1 (1e-05) | Poses closer than this count as the same (positions are scaled so that the farthest is 1). | Paper: 0.00001. Try 0.02 with measured cameras, which never return to the exact spot. |
| **outputs** | MODEL | The patched model. | — |

---------------------

### MAGI-2

`ZLD/sampling/samplers`, `ZLD/sampling`, `ZLD/conditioning`. [MAGI-2](https://github.com/SandAI-org/MAGI-2) (SandAI) makes video with sound. ComfyUI has no loader of its own for it yet; [alisson-anjos/MAGI-2-ComfyUI](https://github.com/alisson-anjos/MAGI-2-ComfyUI) runs it with its own model type. These nodes connect this pack to that one.

* **Samplers and noise:** most of this pack's samplers work through MAGI-2 Sampler Bridge, among them Fast-Driver, Structured Noise Driver, SA-RF and RF-Solver, LookAhead, Secant Teleport, CAT-Flow, NR-SMC, Memory Anchor Canvas and the velocity variation pair.
* **Box worlds:** a planned shot goes in as a reference video.
* **Not possible:** guiders and samplers that need a negative prompt, because MAGI-2 runs without classifier-free guidance; and model patches such as caches and sparse attention, because its model isn't a ComfyUI MODEL. That pack has its own speed options.

**Licence:** the MAGI Model Community License doesn't allow commercial use of the model or of what it makes without a written agreement with SandAI.

The bridge is tested against a stand-in with the same interface, not on the real model.

<img src="docs/diagrams/magi-2.svg" alt="MAGI-2 wiring diagram" width="100%">

**Example workflow:** [magi-2.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/magi-2.json)

---------------------

#### MAGI-2 Sampler Bridge

<!--zld-tags--><img alt="ZLD original" src="https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

Tells a sampler which part of MAGI-2's latent is picture and which is sound, and hands the result back in MAGI-2's own layout. Always the last node before the MAGI-2 sampler's `sampler` input. <!--zld-tags-->Added in pack 1.6.0.<!--/zld-tags-->

**Example workflow:** [magi-2.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/magi-2.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| sampler | SAMPLER | Any sampler: ComfyUI's own (KSamplerSelect) or one from this pack. Put this node last, right before the MAGI-2 sampler node's sampler input. | — |
| noise | NOISE, optional | Optional noise node for the picture part, for example Structured Noise Driver or a noise bank. Sound keeps the MAGI-2 node's own noise. It replaces that node's seed for the picture. | — |
| **outputs** | SAMPLER | For the MAGI-2 sampler node. | — |

---------------------

#### MAGI-2 Sigmas

<!--zld-tags--><img alt="ZLD original" src="https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

The official schedule: 16 steps with a shift of 7. <!--zld-tags-->Added in pack 1.6.0.<!--/zld-tags-->

**Example workflow:** [magi-2.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/magi-2.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| steps | 1–200 (16) | MAGI-2 was released for 16. | — |
| shift | 0.1–50 (7) | Picture shift. | Official: 7. Higher spends more steps on layout and motion, lower on detail. Set the same video_shift on the MAGI-2 sampler node, which derives the sound schedule from it. |
| **outputs** | SIGMAS | The schedule. | — |

---------------------

#### MAGI-2 Reference Video

<!--zld-tags--><img alt="ZLD original" src="https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

Brings frames to the rate, size and length at which MAGI-2 reads references, and turns the `<Video 1>` names of a MiniMax H3 prompt into MAGI-2's `ref_1`. <!--zld-tags-->Added in pack 1.6.0.<!--/zld-tags-->

**Example workflow:** [magi-2.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/magi-2.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| images | IMAGE | Frames to use as a reference: a box-world guide, a depth video, a draft from another model. | — |
| fps | 1–240 (24) | Frame rate of these frames. The planner uses 24. | — |
| reference_number | 1–70 (1) | This video's place in your list of MAGI-2 references. The prompt calls it ref_N. | — |
| prompt | STRING, optional | A prompt written for MiniMax H3, for example light_prompt from Box World Guide Render. <Video N> and <Picture N> become MAGI-2's ref_N names. | — |
| picture_number | 0–70 (0) | Place of the reference picture in the same list, for <Picture N> in the prompt. | 0 = none. |
| **outputs** | video, frames, prompt, width, height, seconds, report | The reference as a video and as frames, the rewritten prompt, the closest MAGI-2 output size and length, and a summary. | — |

---------------------

### Gaussian splat tools

`ZLD/utils`. Turn a few pictures with depth into splats, improve them without a training run, and render them along any camera move. They work with ComfyUI's own splat nodes (load, transform, merge, save), so a scene can come from anywhere. Everything is solved directly on the processor or GPU in seconds to minutes.

1. **Geometry Fence** removes unreliable depth pixels.
2. **Geometry to Splat** lays flat splats on the surfaces.
3. **Splat Color Solve** finds the colours that reproduce the pictures best.
4. **Splat Detail Layer** adds a second layer for what is still missing.
5. **Splat Render** shows the result; **Splat Photo Detail** puts real photo detail back in.

On a synthetic test room the colour solve raised the match with the input pictures from 13.0 to 19.7 dB and the detail layer from 19.3 to 21.9 dB. A picture that wasn't used went from 16.0 to 20.5 dB with both.

These are the training-free parts of several papers, named with each node. The papers' trained networks for depth and shape are not included; use Depth Anything 3 or [GenMap Geometry](#genmap-geometry-surfshot).

<img src="docs/diagrams/splat-tools.svg" alt="Gaussian splat tools wiring diagram" width="100%">

**Example workflow:** [splat-tools.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/splat-tools.json)

---------------------

#### Geometry Fence

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

After [SelfFence](https://arxiv.org/abs/2612.38340). Depth maps are least reliable where a surface is seen from the side and at the edges of objects. The limits are measured on each picture (median plus two standard deviations), not fixed. <!--zld-tags-->Added in pack 1.6.0.<!--/zld-tags-->

**Example workflow:** [splat-tools.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/splat-tools.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| da3_geometry | DA3_GEOMETRY | Depth from Depth Anything 3 or GenMap. | — |
| deviations | 0–10 (2) | How far above a picture's typical angle a pixel may lie, in standard deviations. | Paper: 2. Lower removes more. |
| fallback_angle | 10–90 (80) | Used when the measured limit is above 90 degrees and means nothing. | Paper: 80. |
| normals | IMAGE, optional | Normal maps of the same pictures from a normal model, camera space, as usual colours. Pixels where they disagree with the depth are dropped. | Without them a smoothed surface is the second opinion. |
| normal_test | on / off (on) | Also run the second test, normals against depth. | — |
| images | IMAGE, optional | The pictures, if their size differs from the depth. | — |
| **outputs** | da3_geometry, keep, report | The cleaned geometry, the pixels that were kept, and how many went. | — |

---------------------

#### Geometry to Splat

<!--zld-tags--><img alt="ZLD original" src="https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

One flat splat per few pixels, facing the way the surface does. Splats from different views that land on the same spot are merged. <!--zld-tags-->Added in pack 1.6.0.<!--/zld-tags-->

**Example workflow:** [splat-tools.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/splat-tools.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| images | IMAGE | The pictures or frames. | — |
| da3_geometry | DA3_GEOMETRY | Depth and cameras of the same pictures: Depth Anything 3 in multi-view mode, or GenMap. Pass it through Geometry Fence first. | — |
| stride | 1–32 (2) | One splat for every stride x stride pixels. | 1 = finest and heaviest. |
| merge | 0–10 (1) | Where pictures overlap, keep one splat per small cube, the finest. Size of the cube in splat widths. | 0 = keep all. |
| mask | MASK, optional | Only build splats where this is white (one mask per picture, or one for all). | — |
| size | 0.1–5 (1) | Size of the splats. | Larger closes gaps, smaller is sharper. |
| mono_fov | 10–150 (60) | Horizontal field of view if the geometry has no cameras. | — |
| **outputs** | splat, report | The splats, and a summary. | — |

---------------------

#### Splat Color Solve

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

The solver from [VCSplat](https://arxiv.org/abs/2612.38456): with shapes fixed, the best colours are a plain least-squares problem. It can also solve view-dependent colour, and several phases of a moving scene in one go. <!--zld-tags-->Added in pack 1.6.0.<!--/zld-tags-->

**Example workflow:** [splat-tools.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/splat-tools.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| splat | SPLAT | Splats in the space of the geometry's cameras. | — |
| images | IMAGE | The pictures or frames. | — |
| da3_geometry | DA3_GEOMETRY | Cameras of the pictures. | — |
| keep_old_colors | 0.0001–100 (0.1) | Pull toward the colours the splats have now. | Paper: 0.1. Higher is safer with few pictures, lower follows the pictures more closely. |
| view_dependence | 0–3 (0) | 0 = one colour per splat, what most viewers and ComfyUI's Render Splat show. | 1 to 3 = colours that change with the viewing angle (paper: 3); shown by Splat Render and by viewers with spherical harmonics. Needs many pictures. |
| steps | 1–500 (16) | Solver steps. | Paper: 16. |
| mask | MASK, optional | Only learn from white areas, e.g. without moving people. | — |
| phases | 1–256 (1) | More than 1: the pictures are split into this many equal parts in time and each gets its own colours on the same splats, for changing light. The output is then a batch of splats, one per part. | — |
| blend | as in 3DGS / linear light (Render Splat) (as in 3DGS) | How the viewer mixes splats. as in 3DGS: Splat Render and most viewers. linear light: ComfyUI's own Render Splat; works with view_dependence 0. | — |
| solve_size | 64–4096 (640) | Longest side of the pictures while solving. | Larger is sharper and needs more memory. |
| mono_fov | 10–150 (60) | Horizontal field of view if the geometry has no cameras. | — |
| **outputs** | splat, report | The splats with new colours, and the error before and after. | — |

---------------------

#### Splat Detail Layer

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

After [Painter's GS](https://arxiv.org/abs/2612.37777). Splats in front hide splats behind them, so small fixes get lost. This layer is drawn on its own and added to the picture, and may also darken it. The paper trains the layer; here it is solved. <!--zld-tags-->Added in pack 1.6.0.<!--/zld-tags-->

**Example workflow:** [splat-tools.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/splat-tools.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| splat | SPLAT | The base splats, best after Splat Color Solve. | — |
| images | IMAGE | The pictures or frames. | — |
| da3_geometry | DA3_GEOMETRY | Cameras of the pictures. | — |
| count | 100–2000000 (40000) | Splats in the detail layer. | — |
| edges | 0–50 (0) | Prefer edges in the pictures and use finer splats there (idea from SPAR-GS, which uses 7 with object outlines). | 0 = place by error alone (Painter's GS). |
| children | 1–16 (4) | Detail splats that share the place of one base splat. | — |
| view_dependence | 0–3 (1) | Lets highlights and reflections move with the camera. Use 0 with few pictures. | — |
| restraint | 0.0001–100 (0.1) | Higher keeps the correction small and safer from new angles. | — |
| mask | MASK, optional | Pixels to use, from Geometry Fence. | — |
| solve_size | 64–4096 (960) | Longest side of the pictures while solving. The layer can't be finer than this. | — |
| mono_fov | 10–150 (60) | Horizontal field of view if the geometry has no cameras. | — |
| **outputs** | detail_layer, report | The extra layer for Splat Render, and the error before and after. | — |

---------------------

#### Splat Render

<!--zld-tags--><img alt="ZLD original" src="https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

Renders from the cameras of a geometry, or along a SurfShot path. Reads view-dependent colour, the detail layer and a batch of phases. <!--zld-tags-->Added in pack 1.6.0.<!--/zld-tags-->

**Example workflow:** [splat-tools.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/splat-tools.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| splat | SPLAT | The splats to draw. | — |
| da3_geometry | DA3_GEOMETRY | Cameras the splats were made with. | — |
| width | 16–8192 (832) | Width in pixels. | — |
| height | 16–8192 (480) | Height in pixels. | — |
| background | 0–1 (0) | Grey level where there are no splats. | — |
| detail_layer | SPLAT_LAYER, optional | From Splat Detail Layer. | — |
| path | SURFSHOT_PATH, optional | A new camera move starting at the first camera: SurfShot Camera Path or Box World Planner. | Without it the pictures' own cameras are used. |
| frames | 1–100000 (81) | Length of the new move. Not used without a path. | — |
| mono_fov | 10–150 (60) | Horizontal field of view if the geometry has no cameras. | — |
| **outputs** | images, coverage, depth, views | The pictures, where splats cover them, the depth, and the views for Splat Photo Detail. | — |

---------------------

#### Splat Photo Detail

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

After the last step of [GoForward](https://arxiv.org/abs/2612.38685). The nearest photos are moved into the new view and mixed in where their depth and colour agree with the splats. <!--zld-tags-->Added in pack 1.6.0.<!--/zld-tags-->

**Example workflow:** [splat-tools.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/splat-tools.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| views | SPLAT_VIEWS | From Splat Render. | — |
| photos | IMAGE | The pictures the splats were made from, at full size. | — |
| da3_geometry | DA3_GEOMETRY | Cameras of the photos. | — |
| nearest | 1–8 (2) | Photos used per view, closest first. Two are needed to notice that something moved. | — |
| color_tolerance | 0–1 (0.1) | How much the photos may differ on a spot and still count as showing the same still thing. Not given in the paper. | — |
| depth_tolerance | 0–1 (0.05) | How far apart the surfaces may be, as a share of the distance. | Paper: 5% plus one metre, for streets. |
| strength | 0–1 (1) | How much of the photo detail is mixed in. | 0 = none. |
| use_single_photo | on / off (off) | Also use spots only one photo saw. Sharper, but nothing checks for movement. | — |
| mono_fov | 10–150 (60) | Horizontal field of view if the geometry has no cameras. | — |
| **outputs** | images, from_photos | The pictures with photo detail, and how much came from the photos. | — |

---------------------

### Pick Anchor Views

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/utils`. Picks the few pictures that together show a place best, after [ZPressor++](https://arxiv.org/abs/2612.38455). It starts with the most typical view and then keeps adding the one least like those it already has. With `count` 0 it also decides how many are worth keeping. Use it to cut a long clip down to reference pictures, or to feed fewer views to a slow multi-view model. <!--zld-tags-->Added in pack 1.6.0.<!--/zld-tags-->

<img src="docs/diagrams/pick-anchor-views.svg" alt="Pick Anchor Views wiring diagram" width="100%">

**Example workflow:** [pick-anchor-views.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/pick-anchor-views.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| images | IMAGE | Many views or video frames of one place. | — |
| count | 0–1000 (0) | How many to keep. | 0 = decide by how different the views are. |
| max_count | 1–1000 (10) | Upper limit when count is 0. | Paper: 10. |
| clip_vision | CLIP_VISION, optional | Compare what the views show by CLIP vision features, closer to the paper. | Without it, by coarse colour and edges. |
| richness | 0–20 (0) | Views kept per effective view when count is 0. | 0 = the paper's value: 2.5 with CLIP vision, 4 without. |
| **outputs** | images, indices, count, report | The kept views, their numbers, how many there are, and which views each one stands for. | — |

---------------------

### Drift Report and Drift Correct

`ZLD/utils`. Videos made clip by clip slowly change: colours slide, blacks get crushed, texture sharpens or blurs. These nodes measure that, stop the run before a bad clip becomes the start of the next one, and take the step out of a join. The idea comes from [ComfyUI-VideoFlow-Guard](https://github.com/kageya982955/ComfyUI-VideoFlow-Guard).

They compare the frames that two clips share, so a pan into a dark corner isn't mistaken for drift. They also fit a line over all clips, because a small slide in every clip passes each single check. The limits are starting points, not published values.

<img src="docs/diagrams/drift-guard.svg" alt="Drift Report and Drift Correct wiring diagram" width="100%">

**Example workflow:** [drift-guard.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/drift-guard.json)

---------------------

#### Drift Report

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

Give it the joined video with `clip_frames`, or one new clip with the clip before it in `previous`. <!--zld-tags-->Added in pack 1.7.0.<!--/zld-tags-->

**Example workflow:** [drift-guard.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/drift-guard.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| images | IMAGE | The joined video, or one new clip with the clip before it in previous. | — |
| clip_frames | 0–100000 (0) | Frames per clip, to find the joins. | 0 = one clip. |
| overlap | 0–1000 (0) | How many frames at the start of a clip repeat the end of the clip before. Repeated frames show the same thing, so any difference is drift; without them the two sides of the join are compared. | — |
| limit | 0.1–100 (3) | Colour or brightness change (CIE Lab units) at a join that counts as drift. Around 2 is just visible side by side. | Lower = stricter. |
| texture_limit | 1–1000 (25) | Change of fine texture at a join, in percent, that counts as drift (sharpening or blurring). | — |
| slope_limit | 0.05–100 (1) | Slow slide per clip over the whole video that counts as drift, in Lab units. Catches small steps that add up. | — |
| stop | on / off (off) | When drift is found, stop everything that hangs on the images output, so the next clip isn't built on a bad one. | — |
| previous | IMAGE, optional | The clip before, when images holds only the new clip. | — |
| mask | MASK, optional | Measure only here, e.g. on the background or a face. | — |
| ignore | text (empty), optional | Frames to leave out, e.g. 120-140 for a planned light change. | — |
| **outputs** | images, graph, report, measurements, drift | The images unchanged, a graph over time, the findings in words, the measurements as JSON, and whether drift was found. | — |

---------------------

#### Drift Correct

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

Uses one fixed curve for a clip, never a new match per frame, so it can't flicker. If the clip also has to meet footage at its end, it slides from one curve to the other. <!--zld-tags-->Added in pack 1.7.0.<!--/zld-tags-->

**Example workflow:** [drift-guard.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/drift-guard.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| images | IMAGE | The clip to correct. | — |
| overlap | 0–1000 (1) | How many frames it shares with the end of previous (and the start of following). | 0 = they only touch. |
| strength | 0–1 (1) | 1 = meet the other clip fully, 0 = off. | — |
| max_change | 0–100 (10) | Most that any brightness or colour level may be moved, in Lab units. Keeps a wrong match from doing harm. | — |
| let_go | 0–100000 (0) | Fade the correction out over this many frames. | 0 = keep it for the whole clip. Use it when the light is meant to change. |
| previous | IMAGE, optional | The clip before; this clip's start is matched to its end. | — |
| following | IMAGE, optional | Footage that comes after; this clip's end is matched to its start. | — |
| mask | MASK, optional | Measure only here. The correction still covers the whole picture. | — |
| **outputs** | images, report | The corrected clip, and what was changed. | — |

---------------------

### Seamless Latent Upscale (LTX-2)

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/latent`. Runs LTX-2's own latent upscaler so that a looping video still loops and a 360 degree video still closes, after [OmniEnv360](https://arxiv.org/abs/2612.44450). Wrapping alone would change the statistics inside the upscaler and shift the colours; here every normalisation layer keeps the values of the ordinary run. The result can't close better than the latent you put in. Tested on tiny random models, not yet on real checkpoints. <!--zld-tags-->Added in pack 1.7.0.<!--/zld-tags-->

<img src="docs/diagrams/seamless-latent-upscale.svg" alt="Seamless Latent Upscale (LTX-2) wiring diagram" width="100%">

**Example workflow:** [seamless-latent-upscale.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/seamless-latent-upscale.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| samples | LATENT | An LTX-2.x video latent. A joint latent works too; only its video is enlarged. | — |
| upscale_model | LATENT_UPSCALE_MODEL | LTX-2's spatial latent upscaler. | — |
| vae | VAE | The LTX-2 video VAE. | — |
| wrap_time | on / off (on) | The last frame leads into the first (a looping video). | — |
| wrap_width | on / off (on) | The right edge continues at the left (a 360 degree panorama or a tiling texture). | — |
| **outputs** | LATENT | The latent at twice the width and height. | — |

---------------------

### Align Depth Views (TerraAlign)

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/utils`. Depth maps of several views never agree exactly on where a wall is, so a scene built from them has double surfaces. This node bends each depth map gently until matching points meet in space, after [TerraWeld](https://arxiv.org/abs/2612.42213). The cameras stay as they are. Put it between Depth Anything 3 (multi-view mode) or [GenMap Geometry](#genmap-geometry-surfshot) and [Geometry to Splat](#geometry-to-splat). <!--zld-tags-->Added in pack 1.7.0.<!--/zld-tags-->

The report gives the error before and after, measured on matches the fit has not seen. TerraWeld's other two parts, a network that predicts splats and one that repairs renders, are trained and not public, so they are not included. The matches come from optical flow or a built-in patch matcher instead of the paper's RoMa v2.

<img src="docs/diagrams/align-depth-views.svg" alt="Align Depth Views (TerraAlign) wiring diagram" width="100%">

**Example workflow:** [align-depth-views.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/align-depth-views.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| da3_geometry | DA3_GEOMETRY | Depth and cameras of two or more overlapping views: Depth Anything 3 in multi-view mode, or GenMap Geometry. | — |
| images | IMAGE | The same views. | — |
| grid | 4–256 (64) | How fine the correction is: cells along the longer side. | Higher follows small errors, and noise too. |
| steps | 10–5000 (300) | Fitting steps. | More = closer agreement; it levels off. |
| strength | 0–1 (1) | How much of the correction is applied. | — |
| neighbours | 1–32 (4) | How many other views each view is matched with. | More = steadier, slower. |
| optical_flow | OPTICAL_FLOW, optional | ComfyUI's optical flow model (RAFT). Finds matches where plain patch matching fails. | Without it, a built-in patch matcher is used. |
| seed | 0–4294967295 (0) | Which matches are held back to measure the result. | — |
| **outputs** | da3_geometry, report | The aligned geometry, and the error before and after on matches that were held back. | — |

---------------------

### Object sound: one track per object

`ZLD/conditioning`, `ZLD/sampling/guiders`, `ZLD/utils`. LTX-2 makes one sound track for the whole picture. After [OmniEnv360](https://arxiv.org/abs/2612.44450), these nodes give every object its own track in the same run, in time with what it does, and place it around the listener. The picture and the ordinary sound stay exactly as they were.

1. Add one **Object Sound** for each source: a sentence, and a mask of where it is, for example from SAM 3 on a first version of the video with the same seed. Add one of kind *background* for everything else.
2. **Object Sound Guider** replaces your guider.
3. **Object Sound Mix** decodes the tracks into a stereo mix, a 4-channel ambisonic mix for 360 degree players, and dry tracks for your own mix.

Only the sound half of the model runs again for each object, so a track costs much less than a full run. The paper finds the objects by itself from the prompt; here you give the masks, which also lets sounds follow moving objects. Tested on tiny random models, not yet on real checkpoints.

<img src="docs/diagrams/object-sound.svg" alt="Object sound: one track per object wiring diagram" width="100%">

**Example workflow:** [object-sound.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/object-sound.json)

---------------------

#### Object Sound

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

Describe only this object's sound in the sentence. <!--zld-tags-->Added in pack 1.7.0.<!--/zld-tags-->

**Example workflow:** [object-sound.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/object-sound.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| positive | CONDITIONING | One sentence with only this object's sound, e.g. 'a dog barking twice, close, dry'. Encode it like the main prompt, including LTXV Conditioning. | — |
| name | text (dog) | For the report. | — |
| kind | object / background (object) | object: hears what its mask covers and is placed there. background: hears what no object covers and comes from all around. | — |
| level_db | -60–24 (0) | Loudness in the mix. | — |
| yaw | -180–180 (0) | Direction when there is no mask: degrees to the right. | — |
| pitch | -90–90 (0) | Direction when there is no mask: degrees up. | — |
| mask | MASK, optional | Where the object is, one frame or a video, e.g. from SAM 3. | Without it the track hears the whole picture. |
| objects | OBJECT_SOUNDS, optional | Other objects, to use several. | — |
| **outputs** | objects | The objects so far. | — |

---------------------

#### Object Sound Guider

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

Works in two-stage workflows too: connect the first stage's result to `previous` in the second. <!--zld-tags-->Added in pack 1.7.0.<!--/zld-tags-->

**Example workflow:** [object-sound.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/object-sound.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| model | MODEL | An LTX-2.x audio-video model. | — |
| positive | CONDITIONING | The prompt for the whole scene. | — |
| objects | OBJECT_SOUNDS | From Object Sound. Each adds a sound track, not a full model call. | — |
| video_cfg | 0–30 (3) | Guidance of the picture. | 1 for distilled models. |
| audio_cfg | 0–30 (7) | Guidance of the ordinary sound track. | 1 for distilled models. |
| object_cfg | 0–30 (7) | Guidance of the object tracks. | Higher = closer to the sentence, less room and nuance. 1 for distilled models. |
| mask_bias | 0–4 (1) | How much more a track listens to the middle of a soft mask than to its edge. | 0 = the same everywhere above 0.1. |
| negative | CONDITIONING, optional | Not needed when all three cfg values are 1. | — |
| previous | LATENT, optional | Second stage: the latent that the first stage's sampler returned, so that every track continues from its own result. | — |
| **outputs** | GUIDER | For SamplerCustomAdvanced. | — |

---------------------

#### Object Sound Mix

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

Reads the sampler's output directly. The first two parts of that latent are the ordinary video and sound; LTXV Separate AV Latent still works on it. <!--zld-tags-->Added in pack 1.7.0.<!--/zld-tags-->

**Example workflow:** [object-sound.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/object-sound.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| samples | LATENT | The output of the sampler that used Object Sound Guider. | — |
| audio_vae | VAE | The LTX-2 audio VAE. | — |
| objects | OBJECT_SOUNDS | The same objects as in the guider. | — |
| view | 360 panorama / flat picture (flat picture) | How a place in the mask becomes a direction. | 360 panorama: the picture wraps around the listener. flat picture: it is a window in front. |
| field_of_view | 10–170 (90) | flat picture: how many degrees the width covers. Wider = sounds spread further left and right. | — |
| follow | on / off (on) | Sounds move with their masks. | Off = one fixed place per object, calmer when masks flicker. |
| **outputs** | stereo, ambisonic, tracks, report | The stereo mix, the 4-channel mix, the dry tracks as a batch, and where every object was placed. | — |

---------------------

#### Save Ambisonic WAV

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

The file has the channels W, Y, Z, X (AmbiX), which players for 360 degree video and most audio workstations read. <!--zld-tags-->Added in pack 1.7.0.<!--/zld-tags-->

**Example workflow:** [object-sound.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/object-sound.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| audio | AUDIO | The ambisonic output of Object Sound Mix. Any number of channels is written as it is. | — |
| filename_prefix | text (audio/ambisonic) | Place and name in the output folder. | — |
| **outputs** |  | None. The file is written to the output folder. | — |

---------------------

## Audio and music

Audio guiders, music style transfer and spectrogram editing with image models.

---------------------

### Music style transfer (Stylus)

#### Audio to Mel Image / Mel Image to Audio

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/audio`. Turn audio into a mel-spectrogram picture that an image model can work on, and turn the picture back into audio. Settings follow Stylus and riffusion: 44.1 kHz mono, 512 mel bins from 0 to 10 kHz, 10 ms hop, loud parts dark, low frequencies at the bottom. The clip is centre-cropped to a square. Mel Image to Audio uses the phase of a reference recording, normally the content clip, which is what the paper does. <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

<img src="docs/diagrams/audio-mel.svg" alt="Audio to Mel Image / Mel Image to Audio wiring diagram" width="100%">

**Example workflow:** [audio-mel.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/audio-mel.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| audio | AUDIO | Audio to Mel Image: the clip to convert. | — |
| mel_image | IMAGE | Mel Image to Audio: the (edited) mel picture. | — |
| size | 64–2048 (512) | Output picture size (square). | Match your image model's native size. |
| start_seconds, seconds | (0.0, 5.0) | The clip to use. Use the same values in both nodes. | Longer clips compress more time into the picture. |
| phase_audio | input | Mel Image to Audio: recording whose phase is reused. | Use the content clip. |
| phase | reference / griffin-lim (reference) | Phase source. | griffin-lim estimates phase from the picture alone and sounds rougher. |

---------------------

#### Stylus Style Guider

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/guiders`. Training-free music style transfer, after [Stylus](https://arxiv.org/abs/2411.15913). Both the content clip and the style clip, as mel pictures, are inverted with the image model and their attention queries, keys and values are recorded. While the content clip is sampled again, self-attention in the late blocks keeps the content's queries and takes its keys and values from the style clip, so the timbre and texture change and the melody and rhythm stay. <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

<img src="docs/diagrams/stylus-guider.svg" alt="Stylus Style Guider wiring diagram" width="100%">

**Example workflow:** [stylus-guider.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/stylus-guider.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| positive | input | Prompt. The paper uses an empty prompt. | — |
| style_latent | input | The style clip's mel picture, VAE-encoded. | — |
| gamma | 0–1 (0.75) | Share of the content's recorded queries in the queries used. | Higher keeps more of the content's structure. |
| alpha | 0–1.5 (0.9) | Mix of style attention over content attention. | Higher gives more style. Above 1 extrapolates. |
| temperature | 0.5–3 (1.0) | Scales the attention logits of the injected attention. | Higher gives sharper attention and stronger style detail. |
| layer_fraction | 0.05–1 (0.375) | Fraction of the attention layers, counted from the end, that are injected. | Higher spreads the style to earlier layers and moves the melody more. |
| adain | on/off (on) | Matches the starting noise's statistics to the style clip's (AdaIN). | Off keeps the content's overall loudness and brightness. |
| start_percent, end_percent | 0–1 (0.0, 1.0, optional) | Steps that get the style injection, as fractions of the steps (0 = first step). | Raise start_percent to let the early, high-noise steps keep the content's layout or melody; lower end_percent to let the last steps clean up detail without the style. Steps outside the window are not recorded during the inversion either, which saves memory. The defaults inject on every step, as before. |
| ramp | 0–0.5 (0.0, optional) | Fade outside the window: the injection's strength falls from full at the window's edge to 0 over this fraction of the steps. | 0 is a hard edge. Inside the ramp the injected attention is blended with the model's own. |

Inside a [Ranged Guider](#ranged-guider), Stylus ignores its window and injects on every step it is given. It has to own the first steps of the run, because it inverts the clean content latent, which only exists at the start; it then inverts over the whole run and samples only its own steps. Anywhere else it stops with an error that says so.

Feed the content clip's encoded mel picture as the sampler's latent. The sampler you pick is not used: the guider runs the inversion and the injected sampling itself. The paper uses Stable Diffusion 1.5, which goes through the same ComfyUI attention hook but was not part of the tests here. The node was tested on MOSS, Qwen-Image 2.1, LTX-2 and H3, where it can also be used as plain image or video style transfer. ACE-Step XL and YuE 2 don't pass their attention through ComfyUI's override hook on their own; the pack now bridges them (see the notes), so the injection works there too.

---------------------

### Selective CFG Guider

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/guiders`. [Selective CFG](https://arxiv.org/abs/2509.19668) for zero-shot voice cloning: after the first steps, guide against a negative that drops **only** the reference (the speaker or timbre) and keeps the text, so the guidance strengthens the voice without pushing the words around. With a noise recording encoded as the negative's reference (Noise Reference Audio), this is [MM-Sonate](https://arxiv.org/abs/2601.01568)'s noise-negative trick. Nothing here is audio-specific: the same works for an image reference (see Noise Reference Image). <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

<img src="docs/diagrams/selective-cfg-guider.svg" alt="Selective CFG Guider wiring diagram" width="100%">

**Example workflow:** [selective-cfg-guider.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/selective-cfg-guider.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| positive | input | Text and reference. | — |
| negative | input | Neither text nor reference. | — |
| selective_negative | input | The same text, with the reference dropped or replaced by a noise reference. | — |
| cfg | 0–100 (3.0) | Guidance scale. | — |
| mode | switch / add (switch) | **switch** (the paper): normal CFG while σ > switch_sigma, then CFG against the selective negative. **add**: normal CFG plus ref_scale (c − selective) from switch_sigma down. | add keeps the text guidance and adds a separate reference term. |
| switch_sigma | 0–1 (0.92) | Noise level of the switch. | Paper: t = 0.08 from noise. |
| ref_scale | −10–20 (1.0) | add mode: weight of the reference term. | — |

---------------------

### Melodia Guider

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/guiders`. Training-free music editing, after [Melodia](https://arxiv.org/abs/2511.08252). The source is inverted to a chosen noise level while the self-attention queries and keys of the late layers are recorded. Sampling with the new prompt then reuses the source's queries and keys in those layers (the values stay live), so melody and rhythm stay and genre, instrument or timbre change. <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

<img src="docs/diagrams/melodia-guider.svg" alt="Melodia Guider wiring diagram" width="100%">

**Example workflow:** [melodia-guider.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/melodia-guider.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| positive | input | The target description. | — |
| cfg | 0–100 (5.5) | Target CFG. | Paper: 5.5. |
| strength | 0.05–1 (0.7) | How far the source is inverted. | Higher is a stronger edit with less of the source. |
| layer_start, layer_end | 0–1 (0.5, 0.875) | Layers with source queries and keys, as fractions of the depth. | Paper: layers 8–14 of 16. Wider keeps more of the source structure. |
| source_positive | optional | Prompt for the inversion. | Default: the negative (the paper inverts with an empty prompt). |

Connect the source latent (VAE Encode Audio) as the latent. The guider runs its own inversion and sampling, so the sampler input is not used. Works on ACE-Step XL and YuE 2 through the attention bridge, and on LTX-2, H3 and image models as a structure-keeping edit.

---------------------

### Region Edit Guider (AST)

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/guiders`. Edit a time window of a recording and keep the rest, after [AST](https://arxiv.org/abs/2604.16056) (speech editing). The source is inverted step by step. Outside the window the inverted noise is kept; inside it fresh noise is drawn. Sampling with the new prompt then regenerates the window, and frames outside it that drift from the source are pulled back with a gate g = λ (1 − e^(−d)), where d is the drift. <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

<img src="docs/diagrams/region-edit-guider.svg" alt="Region Edit Guider wiring diagram" width="100%">

**Example workflow:** [region-edit-guider.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/region-edit-guider.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| positive | input | The target: new words, lyrics or content. | — |
| start, end | seconds (2.0, 4.0) | The edit window. | — |
| clip_seconds | 0–3600 (10.0) | Length of the source. 0 = start and end are fractions. | — |
| soft | 0–10 (0.1) | Width of the window edges. | Wider blends the edit in more gently. |
| fact_guidance | 0–1 (0.8) | λ, pull of drifting frames outside the window back to the source. | Paper: 0.8. 0 lets the outside drift. |
| strength | 0.05–1 (1.0) | How far the source is inverted. | Paper: 1.0. |
| seed | int (0) | Noise inside the window. | — |
| target | audio / video (audio) | For audio-video latents, which stream the window refers to. The other stream is regenerated freely. | — |
| source_positive | optional | Prompt describing the source, for the inversion. | Default: the positive. |

Connect the source latent as the latent; the sampler input is not used.

---------------------

### Timed Prompt Guider (FreeAudio)

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/guiders`. A prompt per time window, after [FreeAudio](https://arxiv.org/abs/2507.08557). Each window's prompt is used inside its window, with soft edges, and mixed with the global prompt, so events happen when you say. The plan is one line per window (`0-3: a dog barking`) or FreeAudio's `@caption&<start,end>` format. <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

<img src="docs/diagrams/timed-prompt-guider.svg" alt="Timed Prompt Guider wiring diagram" width="100%">

**Example workflow:** [timed-prompt-guider.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/timed-prompt-guider.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| clip | input | Encodes each window's caption. | — |
| positive | input | The global prompt. | — |
| plan | text | Windows and captions. Captions should describe only their window. | — |
| cfg | 0–100 (4.0) | Guidance scale. | — |
| clip_seconds | 0–3600 (10.0) | Length of the generated clip. 0 = times are fractions. | — |
| soft | 0–10 (0.25) | Crossfade at window edges. | — |
| global_weight | 0–1 (0.3) | Share of the global prompt mixed into every window. | Higher is more coherent, lower follows the windows more strictly. |
| target | audio / video (audio) | For audio-video latents, which stream the windows apply to. | — |

1 + windows model calls per step, plus the negative.

---------------------

### Noise Reference Audio / Noise Reference Image

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/audio`, `ZLD/conditioning`. Make a noise stand-in for a reference, with the reference's length and loudness (audio) or size and statistics (image), to encode as the negative's reference. MM-Sonate uses recorded white noise; pink and brown noise sound more natural. For images the options are Gaussian noise with the reference's statistics, uniform noise, shuffled patches of the reference and a heavy blur. <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

<img src="docs/diagrams/noise-reference-image.svg" alt="Noise Reference Image wiring diagram" width="100%">

**Example workflow:** [noise-reference-image.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/noise-reference-image.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| kind | audio: white / pink / brown; image: gaussian / uniform / shuffled patches / blurred | Type of noise. | — |
| seconds | audio, 0–600 (0) | Length. 0 = same as the reference. | — |
| strength | image, 0–1 (1.0) | 1.0 is pure noise; lower keeps some of the reference. | — |
| seed | int (0) | — | — |

For image models that take reference latents directly (FLUX Kontext, Qwen-Image Edit), give the reference term its own scale with Selective CFG's add mode rather than raising cfg.

---------------------

### Spectrogram Image Bridge (stem separation and audio editing with image editors)

`ZLD/audio`. Run music through an **image editing model** (Qwen-Image-Edit, FLUX.2 Klein, Kontext) to separate stems, remove a part, denoise or add a sound, by editing a spectrogram picture. The pattern and its settings come from [Banana Audio](https://github.com/Anionex/banana-audio) (MIT), which ran it with a closed image model:

1. **Audio to Spectrogram Image** draws the mix as a grayscale picture: linear frequency 0–5502 Hz (low at the bottom), −88 to −21 dB as black to white, 3456 × 1152.
2. **Stage 1:** the editor paints each source a translucent colour (Spectrogram Edit Prompt, task `stage1_color`).
3. **Stage 2:** once per stem, the editor gets **two images**, the original picture and the colour map, and extracts that stem in grayscale on black (task `stage2_isolate`). Hard overlaps can get one extra pass (`bleed_removal`).
4. **Spectrogram Stems to Audio** rebuilds every stem from the original mix (its phase and stereo) with a generalized Wiener mask, so the stems add up to the mix and a transient shared by two stem pictures is split between them, not duplicated.

**Spectrogram Image to Audio** handles single edits: denoise, erase an instrument, or (with `magnitude = image`) paint in a new sound.

<img src="docs/diagrams/spectrogram-bridge.svg" alt="Spectrogram Image Bridge wiring diagram" width="100%">

**Example workflow:** [spectrogram-bridge.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/spectrogram-bridge.json)

Differences from the reference scripts: the STFT runs at the clip's own sample rate (the window and hop are scaled from 2048 / 204 at 22.05 kHz, so the bins keep their frequencies), stems keep the mix's stereo image, frames are centred (the reference's uncentred frames make masked stems blow up at the clip edges; centring raised the oracle-stem SNR in the tests from about 15 dB to about 30 dB), a white pixel is read as "at least −21 dB" (otherwise every loud cell is cut to the ceiling), and the `direct` and `cap1` modes compare the picture and the mix on the same scale (the reference script shrinks their gains about 500×). The reference does not say what to do above f_max beyond dropping it: `high_band` lets you drop it, send it to the residual, or extend each stem's top-row share. Local editors may change the picture size. The picture is resized back to the STFT grid, as the reference does.

---------------------

#### Audio to Spectrogram Image

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

**Example workflow:** [spectrogram-bridge.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/spectrogram-bridge.json)

<!--zld-tags-->Added in pack 1.0.0.<!--/zld-tags-->

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| audio | AUDIO | The mix (or any clip). | — |
| start_seconds, seconds | (0.0, 0.0) | The part of the clip to use. seconds 0 = to the end. | The reference cases are 9–20 s. Longer clips squeeze more time into each pixel column. |
| f_max | 500–24000 (5502) | Top of the linear frequency axis. | The reference found that raising it to 11 or 22 kHz squeezes the musical core into a quarter to half of the picture and loses kick drums (4–23 dB). Lower it to give the editor more pixels per note. |
| width, height | (3456, 1152) | Picture size. 0 = one pixel per frame / bin. | Local editors work best at about 1–2 MP: try 2048 × 683 or 1536 × 512. The aspect ratio does not have to stay 3:1. |
| db_min, db_max | (−88, −21, optional) | Levels drawn as black and white. | Raise db_max for loud masters that clip to white. Lower db_min to show quieter detail, at the cost of more noise floor. |
| n_fft_22k, hop_22k | (2048, 204, optional) | STFT window and hop at 22.05 kHz, scaled to the clip's rate. | A longer window sharpens pitch and blurs drums. |
| **outputs** | image, spectrogram, axes_text | The picture, the clip plus its settings (for the other three nodes), and a one-line axis description. | — |

---------------------

#### Spectrogram Edit Prompt

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

**Example workflow:** [spectrogram-bridge.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/spectrogram-bridge.json)

<!--zld-tags-->Added in pack 1.0.0.<!--/zld-tags-->

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| spectrogram | input | Supplies the duration and frequency axis for the text. | — |
| task | stage1_color / stage2_isolate / bleed_removal / pitch_readout / chord_readout / blind_discovery / custom_edit (stage1_color) | Which of Banana Audio's prompts to fill in. | stage2 and bleed_removal expect two input images in the editor: the original picture first. |
| stems | text ("Vocals: gold / Piano: blue / Drums & Percussion: cyan") | One `Name: colour` per line. | Telling the model the ensemble matters: in the reference's blind runs, 4 of 5 split the piano attacks into a drum stem. |
| target_stem, bleed_stem, instruction | text (optional) | The stem to keep, the stem to erase, and a free edit instruction. | — |

---------------------

#### Spectrogram Stems to Audio

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

**Example workflow:** [spectrogram-bridge.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/spectrogram-bridge.json)

<!--zld-tags-->Added in pack 1.0.0.<!--/zld-tags-->

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| spectrogram | input | The mix, from Audio to Spectrogram Image. | — |
| stem_images | IMAGE batch | One stem picture per batch item (join them with Image Batch). Colour pictures are converted to luminance. | — |
| mode | wiener2 / norm / wiener4 / direct / cap1 (wiener2) | How stem pictures share each time-frequency cell. wiener2 (the reference default): share ∝ gain². | wiener4 gives each cell to its loudest stem more decisively (less bleed, more artefacts). norm (p = 1) is softer. direct uses each picture alone, so stems can overlap or leave gaps. cap1 only rescales cells where the gains add up to more than 1. |
| high_band | drop / residual / extend (drop) | What happens above f_max. | drop is the reference (stems lose the top end). residual puts it in the residual output. extend lets each stem keep its top-row share, which restores some air but can put cymbal hiss in the vocal. |
| gain_max | 0.1–10 (1.5, optional) | Cap on each picture/mix gain. | — |
| black_floor | 0–0.2 (0.008, optional) | Pixels darker than this count as silent (reference 2/255). | Raise it if the editor leaves a grey haze in the background. |
| **outputs** | stems, residual, stem_1–stem_4 | All stems as one batch (Save Audio writes one file each), what no stem took, and the first four stems one by one. | — |

---------------------

#### Spectrogram Image to Audio

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

**Example workflow:** [spectrogram-bridge.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/spectrogram-bridge.json)

<!--zld-tags-->Added in pack 1.0.0.<!--/zld-tags-->

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| spectrogram | input | The original clip. | — |
| image | IMAGE | The edited picture. | — |
| magnitude | mask / image (mask) | **mask** scales the original by picture/original, so a removal or denoise stays clean and unedited cells pass unchanged. **image** uses the picture's levels as drawn, which an added sound needs. | — |
| phase | mix / griffin-lim (mix) | Phase source. | griffin-lim estimates a phase from the picture (the reference uses it for inserted sounds). It sounds softer and smears transients. |
| high_band | drop / residual / extend (extend) | Above f_max: extend keeps the original (scaled by the top-row gain in mask mode). drop removes it. residual behaves like extend here. | — |
| gain_max | 0.1–10 (1.0, optional) | mask: cap on the gain. | Above 1, the edit can make cells louder. |
| griffin_lim_iters | 1–500 (32, optional) | Griffin-Lim iterations. | More iterations give a cleaner phase and take longer. |

---------------------

### Lead sheets for YuE 2 and ACE-Step

`ZLD/audio`. A lead sheet is a song's vocal melody with its chord symbols and the words on the notes. [Audio-to-lead-sheet](https://arxiv.org/abs/2612.28192) transcribes a recording into one, in a Humdrum **kern format; its transcription model is not public. These nodes read lead sheets and turn them into what YuE 2 and ACE-Step take. **Lead Sheet From Kern** reads the paper's format. **Lead Sheet From ABC + Lyrics** reads an ABC score, for example from the native **SheetSage 2 Audio to ABC** node, and lays your lyrics on its melody one syllable per note. Together with SheetSage that turns a recording and its words into a lead sheet.

**Lead Sheet To ABC** writes the score in the same layout as ComfyUI's SheetSage 2 writer, the layout YuE 2 Generate Music and ACE Music Flash read as their score: a Vocal and an Ins voice, chord symbols on the Vocal voice, four-bar groups, and empty bars as `Z`. Notes are spelled and split by the same native routines. **Lead Sheet To Music Prompt** gives the lyrics as lines with `[section]` tags, plus BPM, duration, time signature and key, in the values **TextEncodeAceStepAudio1.5** takes. Link timesignature and keyscale to its dropdowns.

Church modes map to the major or minor key with the same signature, since the score vocabulary has only those two. Chords outside it are reduced to the nearest one it has (add9 → major, maj9 → maj7), and the report counts them. Checks: all 100 lead sheets of the paper's evaluation set go to ABC and back with every note's pitch, onset and length and every chord unchanged; a score from the native SheetSage 2 writer reads back with its melody, chords and section labels.

<img src="docs/diagrams/lead-sheets.svg" alt="Lead sheets wiring diagram" width="100%">

**Example workflow:** [lead-sheets.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/lead-sheets.json)

---------------------

#### Lead Sheet From Kern

<!--zld-tags--><img alt="ZLD original" src="https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

**Example workflow:** [lead-sheets.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/lead-sheets.json)

<!--zld-tags-->Added in pack 1.3.0.<!--/zld-tags-->

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| kern | text | A Humdrum lead sheet: one `**kern` melody spine, optional `**cdata` chords (`D:maj`, `B:min7`) and `**text` syllables (`jour-` / `-ney`, `my_` for a held word). | — |
| file | text (empty, optional) | Instead of the text box: a `.krn` file inside ComfyUI's input folder. | — |
| bpm | 0–400 (0, optional) | Tempo in quarter notes per minute. | 0 = the file's tempo, or 120. |
| **outputs** | lead_sheet, report | The lead sheet, and bars, key, notes, chords and syllables read. | — |

---------------------

#### Lead Sheet From ABC + Lyrics

<!--zld-tags--><img alt="ZLD original" src="https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

**Example workflow:** [lead-sheets.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/lead-sheets.json)

<!--zld-tags-->Added in pack 1.3.0.<!--/zld-tags-->

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| abc | text | An ABC score, e.g. from SheetSage 2 Audio to ABC (mode `full` keeps the chords) or YuE 2 Generate ABC. | — |
| lyrics | text | Words for the melody, one syllable per sung note in order. Split words with hyphens (`jour-ney`); a lone `_` holds the last syllable over one more note; a line like `[chorus]` starts a section. | Empty = the score's own `w:` lines, if any. The report says when syllables and notes don't match. |
| voice | text (Vocal, optional) | Which voice is the melody. | SheetSage writes `Vocal` and `Ins`. Falls back to the first voice. |
| bpm | 0–400 (0, optional) | Tempo. | 0 = the score's `Q:`, or 120. |
| **outputs** | lead_sheet, report | — | — |

---------------------

#### Lead Sheet To ABC (YuE / ACE)

<!--zld-tags--><img alt="ZLD original" src="https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

**Example workflow:** [lead-sheets.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/lead-sheets.json)

<!--zld-tags-->Added in pack 1.3.0.<!--/zld-tags-->

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| lead_sheet | LEAD_SHEET | — | — |
| ins_voice | rests / melody (rests) | The score's second (instrument) voice. | Rests = a sung lead sheet; melody = the instrument doubles the vocal line. |
| group_bars | 1–16 (4) | Bars per line before the voices alternate. | SheetSage writes 4. |
| lyric_lines | on / off (off) | Add `w:` lines with the syllables under the melody. | The models' training scores have none, so leave it off for YuE 2 and ACE (they take the lyrics separately). |
| title | text (empty, optional) | The `T:` field. | — |
| **outputs** | abc | Connect to YuE 2 Generate Music or ACE Music Flash `abc`. | — |

---------------------

#### Lead Sheet To Music Prompt

<!--zld-tags--><img alt="ZLD original" src="https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

**Example workflow:** [lead-sheets.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/lead-sheets.json)

<!--zld-tags-->Added in pack 1.3.0.<!--/zld-tags-->

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| lead_sheet | LEAD_SHEET | — | — |
| bpm | 0–300 (0) | Tempo written to the prompt. | 0 = the lead sheet's tempo, or 120. |
| phrase_rest | 0–8 (0.5) | A rest at least this long, in quarter notes, ends a lyric line. | 0.5 = an eighth rest. Higher = longer lines. |
| default_section | text (verse) | Tag put before the first line when the lead sheet has no sections. | Empty = none. |
| max_words | 1–64 (12, optional) | Longest lyric line, in words. | — |
| tail_seconds | 0–120 (0, optional) | Seconds added to the duration (an outro). | — |
| **outputs** | lyrics, bpm, duration, timesignature, keyscale, report | The lyrics with section tags (YuE 2, ACE-Step 1.5, ACE Music Flash), and the ACE-Step 1.5 fields. | Meters other than 2, 3, 4 and 6 beats are mapped to the nearest and the report says so. |

---------------------

### Similarity-Guided Inpaint Sampler / Similarity Gap

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/samplers` and `ZLD/latent`. Fills long gaps in music by listening to similar places in the same recording, after SimDPS ([paper](https://zenodo.org/records/25466492), ISMIR 2026). Ordinary inpainting invents a passage that fits the edges; this also asks how the piece continued the last time it sounded like this. It works on pictures and video as well: there the search runs along the axes in which the mask changes. <!--zld-tags-->Added in pack 1.5.0.<!--/zld-tags-->

1. **Similarity Gap** marks the gap in seconds and lists the best matching places. Its `copied` output fills the gap with the best match directly. Listen to that first: when the music repeats closely, a plain copy can be all you need.
2. **Similarity-Guided Inpaint Sampler** samples the gap. With 15 matches it follows only their shared coarse rhythm, early in the run, and leaves the rest to the model. With one match it follows that passage closely.

The paper's mode sends gradients through the model, which needs roughly the memory of training; that suits music models such as ACE-Step 1.5. The fast mode needs none, for video and large image models, and is chosen by itself where ComfyUI's model code cannot be differentiated (YuE 2, LTX-2). The paper uses 100 steps; `limit` makes shorter schedules safe. Tested on tiny random models, not yet on real checkpoints.

<img src="docs/diagrams/similarity-inpaint.svg" alt="Similarity-Guided Inpaint Sampler wiring diagram" width="100%">

**Example workflow:** [similarity-inpaint.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/similarity-inpaint.json)

**Similarity-Guided Inpaint Sampler**

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| matches | 1–64 (15) | How many similar places guide the gap. | 15 = the paper's best setting: only their coarse rhythm is followed, early on. 1 = follow the single best place closely; then use match_weight 0.3. |
| match_weight | 0–5 (0.1) | Pull toward the matches. | The paper uses 0.1 with 15 matches, 0.3 with one. 0 = plain posterior sampling. |
| known_weight | 0–5 (0.5) | How hard the known part steers the gap through the model. Not used in the fast mode or on models that hold the known part themselves (MiniMax H3, LTX-2). | — |
| context | 1–512 (25) | How far around the gap places are compared, in latent steps. | 25 = one second of ACE-Step 1.5 audio, the paper's value. For video or pictures try 4 to 16. |
| mode | through the model (paper) / fast (no gradients) (through the model (paper)) | through the model: as in the paper; needs roughly the memory of training, fine for music models. fast: the matches pull the result directly and the known part is held as in normal inpainting; for video and large image models. | — |
| order | 2 (paper) / 1 (2 (paper)) | 2 calls the model twice per step and is more accurate. | — |
| source | LATENT, optional | Optional second place to look for matches: another take, another part of the song, another picture. Same model's latent. | — |
| stop_at | 0–1 (0.333) | With several matches: their pull ends below this noise level so that the model finishes the detail alone. | 0.333 = the paper's sigma of 0.5. |
| detail_cutoff | 0.001–0.75 (0.064) | With several matches: only changes slower than this are compared, in cycles per latent step. | 0.064 = the paper's 1.6 Hz at 25 steps a second. |
| churn | 0–100 (10) | Fresh noise added along the way (S_churn). | 0 = none. |
| limit | on / off (on) | Never correct by more than the mismatch itself. Needed with fewer than about 100 steps. | Off = the paper's exact rule. |
| **outputs** | SAMPLER | A sampler for SamplerCustom / SamplerCustomAdvanced. | — |

**Similarity Gap**

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| latent | LATENT | The recording, encoded. It may already carry a mask. | — |
| gap_start | 0–36000 (0) | Start of the part to replace, in seconds. | — |
| gap_end | 0–36000 (0) | End of the part to replace, in seconds. | 0 = use the mask the latent already has. |
| steps_per_second | 0.1–1000 (25) | Latent steps per second: 25 for ACE-Step 1.5 audio. | — |
| track | audio / video (audio) | Which part of an audio-video latent gets the gap. The other part is kept. | — |
| context | 1–512 (25) | How far around the gap places are compared, in latent steps. | — |
| source | LATENT, optional | Optional second place to look for the match. | — |
| **outputs** | masked, copied, report | The latent with its gap masked, the latent with the gap filled by a copy, and where the best matches are. | — |

---------------------

### Stem Fission: a song in parts

`ZLD/utils`. Meta's [Stem Fission](https://github.com/facebookresearch/stem-fission) models (MIT) inside ComfyUI: split a song into vocals, drums, bass and the rest, or take the room out of a voice. Dry vocals make a better reference for voice, lip-sync and audio-driven video.

Download the folder of the model you want from [facebook/stem-fission](https://huggingface.co/facebook/stem-fission) into `models/stem_fission`. No extra Python packages are needed. The small model gives the same result as Meta's own code; the large one uses the same code and has not been run here.

<img src="docs/diagrams/stem-fission.svg" alt="Stem Fission: a song in parts wiring diagram" width="100%">

**Example workflow:** [stem-fission.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/stem-fission.json)

---------------------

#### Stem Fission

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

The four parts have the length and sample rate of the song you put in. <!--zld-tags-->Added in pack 1.7.0.<!--/zld-tags-->

**Example workflow:** [stem-fission.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/stem-fission.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| audio | AUDIO | A song, mono or stereo, any sample rate. | — |
| model | v1-Small / v1-Large (v1-Small) | Small: 1.8 GB of files, about 4 GB of video memory. Large: 4.1 GB and about 7 GB, cleaner. From huggingface.co/facebook/stem-fission into models/stem_fission. | — |
| quality | default / medium / high / highest (default) | More passes and more overlap between the pieces. Each level is slower and a little cleaner. | — |
| **outputs** | vocals, drums, bass, other | One track each. | — |

---------------------

#### Stem Fission Dereverb

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

A separate model, `dereverb-v1-Large`. It works best on a voice alone. <!--zld-tags-->Added in pack 1.7.0.<!--/zld-tags-->

**Example workflow:** [stem-fission.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/stem-fission.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| audio | AUDIO | Singing or speech with room sound. Split vocals from the music first. | — |
| quality | default / medium / high / highest (default) | More passes and more overlap between the pieces. Each level is slower and a little cleaner. | — |
| **outputs** | vocals, reverb | The dry voice, and what was taken out. | — |

---------------------

### ACE Lyric Length

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/conditioning`. For ACE Music Flash. ComfyUI hands the planner at most 4,096 characters of style and lyrics and drops the rest without a word. This node raises that limit, as [LyricStretch](https://github.com/pand0r/LyricStretch) does for the desktop app, and tells you whether the song fits. <!--zld-tags-->Added in pack 1.7.0.<!--/zld-tags-->

A second limit can't be raised: the part of the model that sings reads the first 2,048 tokens of the lyrics. The report shows the line where that falls, and how fast the words have to go by for the length you chose.

<img src="docs/diagrams/ace-lyric-length.svg" alt="ACE Lyric Length wiring diagram" width="100%">

**Example workflow:** [ace-lyric-length.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/ace-lyric-length.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| caption | text (empty) | The style text of the song. | — |
| lyrics | text (empty) | The lyrics, with [verse] and [chorus] tags. | — |
| seconds | 0–1200 (180) | Length of the song, to judge the pace. | — |
| max_characters | 4096–12288 (8192) | How much of the caption and lyrics the planner may read. ComfyUI stops at 4096 and drops the rest without a word. | — |
| clip | CLIP, optional | ACE Music Flash's text encoder. The returned one reads max_characters; connecting it also gives exact counts. | — |
| **outputs** | clip, report, fits, caption, lyrics | The text encoder with the higher limit, the report, whether the song fits, and both texts passed through. | — |

---------------------

## Retrieval and memory

Retrieval-augmented generation and memories that carry over between runs.

---------------------

### ImageRAG Retrieve

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/retrieval`. Retrieval-augmented generation for images, after [ImageRAG](https://arxiv.org/abs/2502.09411). The model's own vision-language text encoder looks at a first generation, says whether it matches the prompt, lists what is missing, writes a caption for each missing concept, and the best-matching images are taken from a folder (BM25 text match against the images' captions; the paper found text retrieval works as well as CLIP retrieval). The output is the reference images and a rewritten prompt ("According to these images of …, generate …") to use with a model that takes reference images: FLUX Kontext, Qwen-Image Edit, MOSS references, or Retrieval Guidance below. <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

<img src="docs/diagrams/imagerag-retrieve.svg" alt="ImageRAG Retrieve wiring diagram" width="100%">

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

<img src="docs/diagrams/experience-memory.svg" alt="Experience Memory wiring diagram" width="100%">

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

<img src="docs/diagrams/trajectory-cache-sampler.svg" alt="Trajectory Cache Sampler wiring diagram" width="100%">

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

<img src="docs/diagrams/retrieval-guidance.svg" alt="Retrieval Guidance wiring diagram" width="100%">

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

<!--zld-tags--><img alt="ZLD original" src="https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square"> <img alt="node v1.1.0" src="https://img.shields.io/badge/node%20version-1.1.0-57606a?style=flat-square"><details><summary>Update history</summary><ul><li><b>RevisitMemoryBank 1.1.0</b> (2026-12-24): Selection <code>for the next shot (POT-RAG)</code>, optional <code>keep_first_frame</code>, <code>query_frames</code> and <code>exclude_recent</code>. Defaults unchanged.</li></ul></details><!--/zld-tags-->

`ZLD/retrieval`. For long videos built from extensions, which tend to forget places they have already shown. [MemCWM](https://arxiv.org/abs/2612.06486) fixes this on LTX-2.3 by warping colour from earlier keyframes into the reference input when the camera comes back, which needs a reference input plus depth and pose. This version works on any video model, with no extra model calls (digest synthesis S4): <!--zld-tags-->Added in pack 1.0.0.<!--/zld-tags-->

- **Bank.** Picks the latent frames of earlier clips worth remembering with [CovRAG](https://arxiv.org/abs/2606.02479)'s residual coverage gain: greedily, the frame that covers most of what the chosen frames do not yet cover. A place seen once survives a long history. Banks chain across segments through `previous_memory`. The selection *for the next shot* works the other way round, after [POT-RAG](https://arxiv.org/abs/2612.37429): it matches the patches of the last frames to each other by optimal transport, merges them into one query, and keeps the past frames closest to it. The paper's gain over simple averaging is small (97.61 to 97.70 on its retrieval score); what matters more is choosing by content at all.
- **Match.** Each pooled token of the current x0 finds its best memory token (cosine).
- **Revisit gate.** A token is pulled only when it matches memory well *and* does not already match the clip's own first `context_frames` (the overlap the model already sees). The surface left the context and came back.
- **Pull.** Only the low band (the pooled grid) is pulled: x0 += strength · σ² · gate · up(match − pool(x0)), as in [Retrieval Guidance](#retrieval-guidance). Colour and layout of the remembered surface return; motion and fine detail stay the model's.
- **Motion floor.** If the pull lowers the clip's motion energy below `motion_floor` of what it was, it is halved until it doesn't, so memory can't freeze the scene.

<img src="docs/diagrams/revisit-memory.svg" alt="Revisit Memory wiring diagram" width="100%">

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

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/retrieval`. A memory for box worlds. A generated clip shows things the plan never had: a kiosk behind the corner, a second car. If they are not written down, they are gone when the camera returns. After [Code as Memory](https://arxiv.org/abs/2612.36366), which keeps the scene as a script that an agent extends after every clip, these two nodes add what the clip revealed to the [Box World Planner](#box-world-planner) plan. <!--zld-tags-->Added in pack 1.5.0.<!--/zld-tags-->

1. **Request** picks frames, outlines the boxes already known, and writes the question.
2. ComfyUI's own **Generate Text** node answers it, with any vision-language model it supports.
3. **Apply** turns each answer into a 3D box. The model only points at a rectangle in the picture; size and place follow from the plan's camera and from where the object meets the ground. Every box is checked, and boxes you already have are never moved or changed. Connect `next_plan` to carry the remembered boxes into the next clip's camera path.

The paper's scene is a Blender script, which also stores shape and material. Boxes keep only place, size and name. Tested on tiny random models, not yet on real checkpoints.

<img src="docs/diagrams/box-world-write-back.svg" alt="Box World Write-Back wiring diagram" width="100%">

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

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/samplers`. Makes a place look the way it did before when the camera returns, after the sampling half of [MemAnchor](https://arxiv.org/abs/2612.40151). In the first, noisiest steps the latent is pulled toward a canvas: earlier pictures of the place, moved into the new view. After about a tenth of the run the model is on its own, so it can fix errors in the canvas. <!--zld-tags-->Added in pack 1.6.0.<!--/zld-tags-->

The canvas can come from [Box World Surface Memory](#box-world-surface-memory), [World Memory View](#world-memory-view), SurfShot Reproject, or any warped video. The paper trains a model with this step; it also reports about +0.9 dB on returning views without that training, and this is what the node does. Tested on tiny random models, not yet on real checkpoints.

<img src="docs/diagrams/memory-anchor.svg" alt="Memory Anchor Canvas wiring diagram" width="100%">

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

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/retrieval`. Remembers what a generated clip looked like, surface by surface, after [WorldGPT](https://arxiv.org/abs/2612.41293). Give it the finished clip, the box plan it was made from and the plan of the next shot. Each pixel of the new shot looks up the box surface under it and takes the colour from an earlier frame that saw the same point. A box that has moved or turned takes its look along. <!--zld-tags-->Added in pack 1.6.0.<!--/zld-tags-->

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

### World memory panorama

`ZLD/retrieval`. Edit a place once and keep the edit from every side, after [WorldShop](https://arxiv.org/abs/2612.41455). The frames of a turning camera are merged into one panorama. You change that picture with any image model, and the change is written back into every frame and into the latent. Whatever continues the clip then remembers the edit, also when the camera turns away and comes back.

The camera may turn but not walk. Connect a planned path, or let the node measure the turn. Tested on tiny random models, not yet on real checkpoints.

<img src="docs/diagrams/world-memory-panorama.svg" alt="World memory panorama wiring diagram" width="100%">

**Example workflow:** [world-memory-panorama.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/world-memory-panorama.json)

---------------------

#### World Memory Panorama

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

Merges the frames. At every spot the most central view wins, so nothing ghosts. <!--zld-tags-->Added in pack 1.6.0.<!--/zld-tags-->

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

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

Projects the edited panorama into the frames. Latent frames the edit doesn't touch stay exactly as they were. <!--zld-tags-->Added in pack 1.6.0.<!--/zld-tags-->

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

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

Shows the (edited) memory along a new camera path, for [Memory Anchor Canvas](#memory-anchor-canvas) or as a guide video. <!--zld-tags-->Added in pack 1.6.0.<!--/zld-tags-->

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

`ZLD/retrieval`. Keeps track of a story over many clips: where things are, what state they are in, who holds what, and what goes on while nobody looks. After [EverMem](https://arxiv.org/abs/2612.37775). A bath left running is fuller when the story comes back to it.

Every step that needs a language model is a prompt for ComfyUI's own Generate Text node, so you choose the model and can correct an answer by hand. Answers are checked before anything is stored. The ledger is a folder of small JSON versions and pictures in `output/zld_ledger`; to go back, ask for an older version.

1. **Ask** (plan the next clip) and **Plan** give the prompt and the reference pictures for the next clip.
2. Make the clip with any model that takes reference pictures.
3. **Ask** (record a clip) and **Record** store what really happened.

<img src="docs/diagrams/world-ledger.svg" alt="World Ledger wiring diagram" width="100%">

**Example workflow:** [world-ledger.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/world-ledger.json)

---------------------

#### World Ledger Ask

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

Writes the question for the language model from the current state. For recording, it also picks the frames to show. <!--zld-tags-->Added in pack 1.6.0.<!--/zld-tags-->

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

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

Reads the plan. If something goes on out of sight, it also gives the prompt and start picture of a short side clip, which you make, record and never show. <!--zld-tags-->Added in pack 1.6.0.<!--/zld-tags-->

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

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

Stores the next version. What the model didn't mention stays as it was. <!--zld-tags-->Added in pack 1.6.0.<!--/zld-tags-->

**Example workflow:** [world-ledger.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/world-ledger.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| ledger | WORLD_LEDGER | From the World Ledger Ask node that asked. | — |
| reply | text (empty) | The vision model's answer to 'record a clip' or 'record a side clip'. | — |
| clip | IMAGE | The same clip, all frames. Reference pictures are cut from it. | — |
| **outputs** | report, contents | What changed, and the ledger's new contents. | — |

---------------------

#### World Ledger Picture

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

Sets a reference picture by hand, for example of the main character before the first clip. <!--zld-tags-->Added in pack 1.6.0.<!--/zld-tags-->

**Example workflow:** [world-ledger.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/world-ledger.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| name | text (my_story) | The ledger's name, as in World Ledger Ask. | — |
| entry | text (empty) | The entry's short name as the ledger lists it, e.g. kitchen. | — |
| image | IMAGE | A new reference picture: redrawn by an image model, or your own. | — |
| kind | thing / character / scene (thing) | Used when the entry is new. | — |
| state | text (empty), optional | Optional: how it is now, in a sentence. Needed for a new entry. | — |
| **outputs** | contents | The ledger's new contents. | — |

---------------------

## Model patches and diagnostics

Patches that change what happens inside the model's blocks, and tools for looking inside a run.

---------------------

### Trajectory Probe

<!--zld-tags--><img alt="ZLD original" src="https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/utils`. A diagnostic that records, at every step, where the sampler is still changing its mind. It wraps any guider, adds no model calls and does not change the render. It records three maps per step at latent resolution: <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

- **x0_drift** is how far the predicted clean image moved since the previous step.
- **velocity_angle** is how much the guided velocity turned since the previous step. It is the signal TrajCFG feeds back into its scale.
- **cfg_gap** is how far the cond and uncond predictions are apart, which is how hard the prompt is still pulling. It is only recorded for guiders that run ComfyUI's post-CFG hooks: CFGGuider, TrajCFG and MotionCFG. EMAG and EMASync don't run them.

The question it answers: do these maps line up with where artifacts appear in the decoded video? If they do, they are a free error signal that future guiders can use to decide where to spend guidance, noise and steps.

<img src="docs/diagrams/trajectory-probe.svg" alt="Trajectory Probe wiring diagram" width="100%">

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

<img src="docs/diagrams/loop-blocks.svg" alt="Loop Blocks wiring diagram" width="100%">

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

**Per-step depth.** [OptLoop Schedule](#optloop-calibrate--optloop-schedule) can attach a schedule that sets the number of loops step by step, or skips a step and reuses the last velocity, and [LoopHR Sampler](#loophr-sampler) gives more loops to the image windows still changing most. Both act through this node; without them it behaves as before.

**Carry.** The paper tests the carry on models trained with cold starts, as here. Its adaptive rule is for masked text models; ours is a stand-in that weighs each token by how much its input moved since the last step. The carry keeps one block input and one loop change per looped block in memory, which adds up on long videos.

---------------------

### Spectral Block Reweight (FreeU for DiT)

<!--zld-tags--><img alt="ZLD original" src="https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/model_patches`. A ZLD method. [FreeU](https://arxiv.org/abs/2309.11497) improves U-Net models by boosting the backbone features and damping the low frequencies of the skip connections, but DiTs have no skips, and no published method does the same for them (the closest, [Token Flattening](https://arxiv.org/abs/2611.02551) and SpectralDiT, are different or need training). This node takes each selected transformer block's **update** (output minus input) on the image or video tokens, lays it back out on the token grid, and reweights it in the 2-D frequency domain: one gain below `cutoff`, another above it. FreeU's backbone factor is applied too, on half the channels where the update is strongest. Text tokens are left alone. Audio streams are optional, with a 1-D FFT over time. <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

<img src="docs/diagrams/spectral-block-reweight.svg" alt="Spectral Block Reweight wiring diagram" width="100%">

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

`ZLD/utils`. Shows whether a picture or sound survives the trip through a text encoder. It runs one encode and records, block by block, the size of the media rows' hidden states against the text rows'. When media rows start far fainter than the text, the encoder can ignore them for many layers before they matter ([2612.15170](https://arxiv.org/abs/2612.15170) found SiLU-gated language models stall for 2–7 blocks on faint visual inputs). The probe marks those blocks and suggests the factor that lifts the media to the text's size, for `norm_match = manual` in the encode nodes. With a donor connected, it probes a VL splice instead (same options as [VL Splice Encode](#vl-splice-encode-z-image-klein)). <!--zld-tags-->Added in pack 1.0.0.<!--/zld-tags-->

<img src="docs/diagrams/conduit-gate-probe.svg" alt="Conduit Gate Probe wiring diagram" width="100%">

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

<img src="docs/diagrams/agpr-likeness-score.svg" alt="AGPR Likeness Score wiring diagram" width="100%">

**Example workflow:** [agpr-likeness-score.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/agpr-likeness-score.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| image | IMAGE | Generated image or video frames (passed through). | — |
| reference | IMAGE | The picture prompt. | — |
| clip_vision | optional CLIP_VISION | Adds the embedding score. | — |
| log_tag | optional text | Writes one run-log row with the three scores ([Run logs](#run-logs-external-interface)). | — |

Outputs: `image` (unchanged), `score` (the embed score if available, otherwise the mean of structure and colour) and `report`.

---------------------

### Splat Resample Latent

<!--zld-tags--><img alt="ZLD original" src="https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/latent`. Crops, zooms or shrinks a **partly denoised** latent without breaking its noise statistics. A plain resize of a noisy latent averages neighbouring noise samples. The result has less noise than its sigma says, and the noise is spatially correlated. The sampler then treats leftover noise as image detail. This node splits the latent into its clean estimate x0 and its noise part (noisy − denoised). x0 is resampled with an [EWA](https://www.cs.umd.edu/~zwicker/publications/EWASplatting-TVCG02.pdf) Gaussian footprint that widens when shrinking, so it does not alias. The noise part is resampled with **integral noise** from [How I Warped Your Noise](https://arxiv.org/abs/2504.03072) and [Infinite-Resolution Integral Noise Warping](https://arxiv.org/abs/2411.01212). When zooming in, each source cell's n children are d/√n + (Z − mean Z). They are exactly white, unit-variance noise and sum back to the source sample. When shrinking, covered cells are summed and divided by √count. The node needs no model by default. It works on image and video latents, for flow and EPS models alike, because the noise part is standardised per sample and per channel before resampling and scaled back after. <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

**Why noisy − denoised is the noise.** A ComfyUI run that stops at σ does not return the raw state x_σ. It returns `inverse_noise_scaling(σ, x_σ)`, which for flow models is x_σ / (1 − σ) = x0 + σ/(1 − σ)·ε, and for EPS / V models is x_σ = x0 + σ·ε. Both are additive in the noise, so noisy − denoised is an exact multiple of ε. The formula (x_σ − (1 − σ)·x0)/σ is for the raw state, not for this output. Checked through a real ComfyUI flow run with a known denoiser: the recovered noise correlates 1.000000 with the true ε (exact scale) and 0.997 with per-channel statistics, while that formula applied to the output gives 0.971. `denoised` should be the x0 of the last model call of the same run. With Euler / DDIM-type samplers on the last high step, the state lies exactly on the line through that x0. Multistep samplers (dpmpp_2m and similar) mix in earlier x0's, and ancestral / SDE samplers add fresh noise, so with those the split is approximate.

<img src="docs/diagrams/splat-resample-latent.svg" alt="Splat Resample Latent wiring diagram" width="100%">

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

<img src="docs/diagrams/sigmas-preview.svg" alt="Sigmas Preview wiring diagram" width="100%">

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

<img src="docs/diagrams/splat-vae-decode.svg" alt="Splat VAE Decode wiring diagram" width="100%">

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

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/samplers` and `ZLD/model_patches`. Chooses, for every step, how many loops **Loop Blocks** runs, or whether the step skips the model and reuses the last velocity, for a time budget, after [OptLoop](https://arxiv.org/abs/2612.28420). **OptLoop Calibrate** is an Euler sampler for a Loop Blocks model. At every step it runs each loop depth once, times it, and records how far each depth's velocity is from the full depth's, and how far reusing an earlier step's velocity would be. A few prompts are enough (the paper uses 12), and runs with the same settings accumulate in `output/zld_optloop/<name>.json`. **OptLoop Schedule** then finds the plan with the lowest total error that fits the budget, with an exact dynamic program over those tables, and applies it to the Loop Blocks model. Use the same step count as the calibration. <!--zld-tags-->Added in pack 1.3.0.<!--/zld-tags-->

A model trained with loops reads every depth from one pass. Loop Blocks loops a normal model, so here each depth is a separate forward and calibration costs one model call per depth per step. That only affects calibration time. Checks: the dynamic program matches a brute-force search; the calibration run equals a plain full-depth Euler run; an all-full-depth schedule equals the plain run.

<img src="docs/diagrams/optloop-calibrate.svg" alt="OptLoop Calibrate wiring diagram" width="100%">

**Example workflow:** [optloop-calibrate.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/optloop-calibrate.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| profile_name | text (my_model_loops) | Error tables and timings, `output/zld_optloop/<name>.json`. | One per model, Loop Blocks setting and step count. |
| k_train | text (1,2,3,4) | Loop depths the schedule may use. The largest is the full depth. | Use the Loop Blocks node's own `loops` as the largest. |
| max_skip_run | 1–100 (10) | Longest run of skipped steps the schedule may use. | Paper: up to 35 of 100 steps. |
| **outputs** | SAMPLER | Use with SamplerCustomAdvanced for the calibration runs. | — |

---------------------

#### OptLoop Schedule

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

<img src="docs/diagrams/optloop-schedule.svg" alt="OptLoop Schedule wiring diagram" width="100%">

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

<img src="docs/diagrams/sampler-check.svg" alt="Sampler Check wiring diagram" width="100%">

**Example workflow:** [sampler-check.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/sampler-check.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| sampler | SAMPLER, optional | Run on problems whose exact answer is known: one fixed picture, a straight line and bell curves. Takes seconds and no model. | — |
| sigmas | SIGMAS, optional | Checked for order, end point, repeated values and steps that are far larger than the rest. | — |
| model | MODEL, optional | Only its time shift is read, to compare with the schedule's. | — |
| **outputs** | report, ok | The findings in words, and whether everything passed. | — |

---------------------

## LTX Cinema Workflows

Four complete LTX-2 text-to-video workflows, in [example_workflows/](example_workflows): [high](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/ltx-cinema-t2v-v1-hq.json), [medium](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/ltx-cinema-t2v-v1-mq.json), [low](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/ltx-cinema-t2v-v1-lq.json) and [fast](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/ltx-cinema-t2v-v1-fast.json). Besides this pack they use ComfyUI-LTXVideo, KJNodes (Set/Get) and Impact Pack.

| Component | High | Medium | Low | Fast |
|-----------|------|--------|-----|------|
| **S2 Guider** | EMASyncGuider HYBRID | EMAGGuider | EMAGGuider | CFGGuider (cfg=1) |
| **S2 Sampler** | SA-RF-Solver (`rf_solver_2`, η=1.05) | SA-RF-Solver (`rf_solver_2`, η=1.05) | SA-Solver (τ=1.0) | SA-Solver (τ=1.0) |
| **S3/S4 Guider** | EMASyncGuider HYBRID | EMAGGuider | EMAGGuider | CFGGuider (cfg=1) |
| **S3/S4 Sampler** | SA-RF-Solver (`euler`, η=1.0) | SA-RF-Solver (`euler`, η=1.0) | SA-Solver (τ=0.2) | SA-Solver (τ=0.2) |
| **EMAG active** | Yes (via SyncCFG) | Yes (end=0.2)¹ | Yes (end=0.2)¹ | No (end=1.0 = disabled) |
| **Sync scheduling** | Yes (0.9→0.7) | No | No | No |
| **Duration (RTX3090)** | ~25m / 5s | ~16m / 5s | ~12m / 5s | ~6m / 5s |

¹ These workflows were saved before `fix_schedule` existed, so EMAG actually runs on every step in them. Switch `fix_schedule` on to get the end=0.2 window.

---------------------

## Run logs (external interface)

Fifteen nodes take an optional `log_tag`: Speed Timer, Speed Error Probe, AGPR Likeness Score, MIDS Sampler, QUASAR, ESTRA, Grouped Residual Cache, Checkerboard Splat, Splat Tokens, LTX-2 Audio-Visual Cache, RA-CFG Cache Guider, NR-SMC, Search Recycler, VMG Calibrate and LiveSeed Calibrate. With a tag set, each sampling run appends one JSON line with the node's own numbers to `output/zld_runs/<tag>.jsonl`: share of the work computed, call counts, errors and per-step decisions. The comfy-compare runner fills in the tags and reads the logs back through ComfyUI's `/view`, so those numbers appear next to speed and PSNR/SSIM in its sweep reports. Speed Pareto View reads the Speed Error Probe rows back inside ComfyUI and plots them ([Speed measurement](#speed-measurement)). The format, the tag rules and how to add it to another node are in [RUNLOG.md](RUNLOG.md). Empty tag = nothing is written.

---------------------

## Papers Referenced

| Technique | Paper | arXiv |
|-----------|-------|-------|
| RF-Solver | Wang et al., 2024 | [2411.04746](https://arxiv.org/abs/2411.04746) |
| SA-Solver | Xue et al., NeurIPS 2023 | — |
| EMAG | Yadav et al., ECCV 2026 | [2512.17303](https://arxiv.org/abs/2512.17303) · [code](https://github.com/drkkgy/EMAG) |
| Harmony | Teng Hu et al. 2025 | [2511.21579](https://arxiv.org/abs/2511.21579) |
| Enhance-A-Video | NUS HPC AI Lab, 2025 | [2502.07508](https://arxiv.org/abs/2502.07508) |
| CFG-Zero* | Fan et al., 2025 | [2503.18886](https://arxiv.org/abs/2503.18886) |
| FDG | 2025 | [2506.19713](https://arxiv.org/abs/2506.19713) |
| LTX-Video 2 | Lightricks, 2026 | [2601.03233](https://arxiv.org/abs/2601.03233) |
| TrajCFG | Liu et al., 2026 | [2610.14153](https://arxiv.org/abs/2610.14153) · [code](https://github.com/jyliu-98/TrajCFG) |
| MotionCFG | Kim, Um, Ye, NeurIPS 2026 | [2603.14073](https://arxiv.org/abs/2603.14073) |
| SGG (Segmented Guidance) | Wang et al., 2026 | [2603.20584](https://arxiv.org/abs/2603.20584) · [code](https://github.com/851695e35/SGG) |
| Joint Residual Reweighting | 2026 | [2606.25672](https://arxiv.org/abs/2606.25672) |
| Temporal Score Rescaling | ICML 2026 | [2510.01184](https://arxiv.org/abs/2510.01184) |
| Variance-corrective temperature | 2026 | [2607.10853](https://arxiv.org/abs/2607.10853) |
| DiFA | ICML 2026 | [2607.17972](https://arxiv.org/abs/2607.17972) · [code](https://github.com/ShiguiLi/DiFA) |
| Prompt-residual seed shaping | 2025 | [2511.07756](https://arxiv.org/abs/2511.07756) |
| Noise-Level Guidance | 2025 | [2509.13936](https://arxiv.org/abs/2509.13936) · [code](https://github.com/harveymannering/NoiseLevelGuidance) |
| Progressive Seed Pruning | 2026 | [2607.21591](https://arxiv.org/abs/2607.21591) · [code](https://github.com/rogerioagjr/psp) |
| TTSnap | 2025 | [2511.22242](https://arxiv.org/abs/2511.22242) · [code](https://github.com/TerrysLearning/TTSnap) |
| RA-CFGCache | NeurIPS 2026 | [2609.36433](https://arxiv.org/abs/2609.36433) · [code](https://github.com/yiming-121/RA-CFGCache) |
| Delta Sampling | 2025 | [2512.03056](https://arxiv.org/abs/2512.03056) · [code](https://github.com/Zhidong-Gao/DeltaSampling) |
| TRACK | 2026 | [2609.30096](https://arxiv.org/abs/2609.30096) |
| HybridStitch | 2026 | [2603.07815](https://arxiv.org/abs/2603.07815) |
| Intermediate-layer guidance | 2026 | [2606.30262](https://arxiv.org/abs/2606.30262) |
| Syncphony | 2025 | [2509.21893](https://arxiv.org/abs/2509.21893) |
| CounterFlow | 2026 | [2605.18916](https://arxiv.org/abs/2605.18916) |
| CAVC | 2026 | [2610.30854](https://arxiv.org/abs/2610.30854) |
| The Attention Triangle in Audio-Video Models | 2026 | [2609.03586](https://arxiv.org/abs/2609.03586) |
| V2V-Zero | 2026 | [2605.12271](https://arxiv.org/abs/2605.12271) |
| Latent Color Subspace | ICML 2026 | [2603.12261](https://arxiv.org/abs/2603.12261) · [code](https://github.com/ExplainableML/LCS) |
| VicoEdit | 2026 | [2604.04487](https://arxiv.org/abs/2604.04487) |
| Divide-and-Denoise | 2026 | [2606.14756](https://arxiv.org/abs/2606.14756) |
| Heterogeneous Decentralized Diffusion | 2026 | [2603.06741](https://arxiv.org/abs/2603.06741) |
| Stylus (music style transfer on mel-spectrograms) | 2024 | [2411.15913](https://arxiv.org/abs/2411.15913) · [code](https://github.com/Sooyyoungg/Stylus) |
| Training-Free Hidden-State Refinement | 2026 | [2608.29160](https://arxiv.org/abs/2608.29160) · [code](https://github.com/a1443356159/looped-flow-matching) |
| RefAM (attention magnets) | 2025 | [2509.22650](https://arxiv.org/abs/2509.22650) · [code](https://github.com/Annusha/refam) |
| EVS (Encapsulated Video Synthesizer) | 2025 | [2507.13753](https://arxiv.org/abs/2507.13753) · [code](https://github.com/tonniia/evs) |
| NR-SMC (noise-rejuvenated SMC) | 2026 | [2610.25479](https://arxiv.org/abs/2610.25479) · [code](https://github.com/shermanlian/NR-SMC) |
| GEARS (candidate recycling) | 2026 | [2608.29322](https://arxiv.org/abs/2608.29322) |
| CachedSearch | 2026 | [2607.23159](https://arxiv.org/abs/2607.23159) · [code](https://github.com/shreshthsaini/CachedSearch) |
| Speculative sampling for diffusion (background for the speculative drafter) | De Bortoli et al., 2025 | [2501.05370](https://arxiv.org/abs/2501.05370) |
| HeadHunter / SoftPAG | Ahn et al., NeurIPS 2025 | [2506.10978](https://arxiv.org/abs/2506.10978) · [code](https://github.com/cvlab-kaist/HeadHunter) |
| Entropy Rectifying Guidance | 2025 | [2504.13987](https://arxiv.org/abs/2504.13987) |
| AudioMoG (mixture of guidance) | 2025 | [2509.23727](https://arxiv.org/abs/2509.23727) |
| CADE 2.5 / ZeResFDG | 2025 | [2510.12954](https://arxiv.org/abs/2510.12954) |
| Look-Ahead and Look-Back Flows | 2026 | [2602.09449](https://arxiv.org/abs/2602.09449) |
| FreeU (the U-Net method Spectral Block Reweight adapts) | Si et al., CVPR 2024 | [2309.11497](https://arxiv.org/abs/2309.11497) · [code](https://github.com/ChenyangSi/FreeU) |
| ImageRAG | 2025 | [2502.09411](https://arxiv.org/abs/2502.09411) |
| MemoGen (experience memory) | 2026 | [2606.03243](https://arxiv.org/abs/2606.03243) |
| NIRVANA (approximate caching) | 2023 | [2312.04429](https://arxiv.org/abs/2312.04429) |
| Reference-Mean Guidance | 2026 | [2605.10302](https://arxiv.org/abs/2605.10302) |
| Selective CFG for zero-shot TTS | 2025 | [2509.19668](https://arxiv.org/abs/2509.19668) |
| MM-Sonate (noise-reference negative) | 2026 | [2601.01568](https://arxiv.org/abs/2601.01568) |
| Melodia | 2025 | [2511.08252](https://arxiv.org/abs/2511.08252) |
| AST (speech editing) | 2026 | [2604.16056](https://arxiv.org/abs/2604.16056) |
| FreeAudio | 2025 | [2507.08557](https://arxiv.org/abs/2507.08557) |
| Just-in-Time: training-free spatial acceleration for DiTs (JiT) | Sun, Li, Liu, CVPR 2026 | [2603.10744](https://arxiv.org/abs/2603.10744) · [project](https://wenhao-sun77.github.io/JiT/) |
| Region-Adaptive Sampling (RAS), cached K/V for skipped tokens | Liu et al., CVPR 2026 | [2502.10389](https://arxiv.org/abs/2502.10389) |
| CAT-Flow: curvature-adaptive steps for flow matching | 2026 | [2609.01746](https://arxiv.org/abs/2609.01746) |
| How I Warped Your Noise (integral noise) | Chang, Tang, Gross, Azevedo, ICLR 2024 | [2504.03072](https://arxiv.org/abs/2504.03072) |
| Infinite-Resolution Integral Noise Warping | Deng et al., 2024 | [2411.01212](https://arxiv.org/abs/2411.01212) |
| The Hidden Linear Structure in Score-Based Models (Gaussian teleport) | Wang & Vastola, 2023 | [2311.10892](https://arxiv.org/abs/2311.10892) |
| The Unreasonable Effectiveness of Gaussian Score Approximation | Wang & Vastola, 2024 | [2412.09726](https://arxiv.org/abs/2412.09726) |
| Free Hunch (secant covariance updates) | Rissanen, Heinonen, Solin, 2024 | [2410.11149](https://arxiv.org/abs/2410.11149) |
| EWA Splatting (resampling footprints) | Zwicker, Pfister, van Baar, Gross, TVCG 2002 | [paper](https://www.cs.umd.edu/~zwicker/publications/EWASplatting-TVCG02.pdf) |
| Guidance as Variance Matching (VMG) | Backour, Lukoianov, Permenter, Jaakkola, Solomon, Sitzmann, 2026 | [2611.34801](https://arxiv.org/abs/2611.34801) |
| Late Activation: reward–diversity trade-off for RL-tuned flow models | Li et al., 2026 | [2612.02142](https://arxiv.org/abs/2612.02142) |
| LiveSeed: Attention Entropy Knows Which Seeds to Keep | McDermott, Sreelatha, Dutta, Song, 2026 | [2612.00114](https://arxiv.org/abs/2612.00114) |
| QUASAR | 2026 | [2612.14231](https://arxiv.org/abs/2612.14231) |
| Code as Pixels (CaP) | Du et al., 2026 | [2612.17346](https://arxiv.org/abs/2612.17346) · [code](https://github.com/Hongyang-Du/code_as_pixels) |
| MIDS: Memory-Induced Sampling and Detail-Sensitive Reward | Huang, Liang, Yin, Huang, AAAI 2027 | [2612.14244](https://arxiv.org/abs/2612.14244) |
| RoSIE | Don't Disconnect, Just Redirect, 2026 | [2612.18495](https://arxiv.org/abs/2612.18495) |
| SurfShot | Surface-Anchored Correspondence Injection for Video Reshooting, 2026 | [2612.18434](https://arxiv.org/abs/2612.18434) |
| JiT-World | JiT-World: Just-in-Time Worlds, 2026 | [2612.22951](https://arxiv.org/abs/2612.22951) |
| GenMap | Scaling Feed-Forward 3D Reconstruction with Video Generative Priors, 2026 | [2612.22925](https://arxiv.org/abs/2612.22925) |
| SurfShot Lift (idea) | ArchaeoRestore (evidence-anchored lifting), 2026 | [2612.18421](https://arxiv.org/abs/2612.18421) |
| When Gates Block Context (faint visual inputs) | 2026 | [2612.15170](https://arxiv.org/abs/2612.15170) |
| Text Template Tokens Are Implicit Semantic Registers | 2026 | [2607.19139](https://arxiv.org/abs/2607.19139) |
| Text-to-Image Models Need Less from Text Encoders Than You Think | 2026 | [2606.03715](https://arxiv.org/abs/2606.03715) |
| Latent Scaffolding (VL splice on Z-Image) | somepago, blog, 2026 | [blog](https://somepago.github.io/posts/latent-scaffolding-series/) |
| RACE: Refresh-Anchored Cache | He, Tong et al., 2026 | [2612.21869](https://arxiv.org/abs/2612.21869) |
| SliderField: Fast Dense Sliders via Gaussian Random Fields | Duan, Yong et al., 2026 | [2612.22682](https://arxiv.org/abs/2612.22682) |
| Reference K/V guidance with latent look-ahead | Lei et al., 2026 | [2612.19179](https://arxiv.org/abs/2612.19179) |
| Spectral Tracing for Fast Diffusion | Chi, Chao et al., 2026 | [2612.12113](https://arxiv.org/abs/2612.12113) |
| SPEED (DCT noise expansion used by Spectral Tracing) | 2026 | [2605.18736](https://arxiv.org/abs/2605.18736) · [code](https://github.com/howardhx/speed) |
| Draft the Gap: Faster Diffusion Sampling by Predicting the Response to Noise | Xiong, Wu, Liu et al., 2026 | [2612.26392](https://arxiv.org/abs/2612.26392) |
| Timing Is Not Enough: Mitigating Concurrent Action Omission in Video Generation (CoRAct) | Park, Lee et al., 2026 | [2612.26978](https://arxiv.org/abs/2612.26978) |
| WorldMax: Agentic Long Video Generation from a Code World | Ding, Zhang et al., 2026 | [2612.25832](https://arxiv.org/abs/2612.25832) |
| AuraWorld: An Agent Harness for Self-Evolving Code to World | Zhao, Tian et al., 2026 | [2612.26709](https://arxiv.org/abs/2612.26709) |
| Agentic Programming of Articulated Motion for Video Authoring and Editing | Jones, Hu et al., 2026 | [2612.25288](https://arxiv.org/abs/2612.25288) |
| H3 Latent Steer (write-up; idea re-implemented, no code used) | randallvollen-boop, 2026 | [repo](https://github.com/randallvollen-boop/h3-latent-steer) |
| ObsSplat (space-time video upscaling) | LatrixLabs, 2026 | [code](https://github.com/latrixlabs/obs-splat) |
| StereoGraft: Training-Free Text-To-Stereo Video Generation Via Stereo Branching | Ben David, Issachar, Levy, Lischinski, 2026 | [2612.29130](https://arxiv.org/abs/2612.29130) · [code](https://github.com/IsraelBenDavid/StereoGraft) |
| Seeing Around Occlusions: Steering Video Diffusion with Geometric Anchors for Training-Free Stereo Video Synthesis (GeoSVS) | Jiang, Li, Chen, 2026 | [2612.28176](https://arxiv.org/abs/2612.28176) |
| PACE: Phase-Dispersion-Aware Cache Scheduling for Accelerating Diffusion Models | Du, Hou et al., ICLR 2027 | [2612.29356](https://arxiv.org/abs/2612.29356) |
| DARC: Accelerating Video World Models at the Edge via Defect-Adaptive Reanchoring | Nawaz, Khan et al., 2026 | [2612.29444](https://arxiv.org/abs/2612.29444) · [code](https://github.com/umair1221/DARC) |
| MICA: Multi-resolution Inference via Curvature-adaptive Scheduling and Entropy-aware Attention | Liu, Zhao et al., 2026 | [2612.27995](https://arxiv.org/abs/2612.27995) |
| The Jacobian Energy Deficit in Generative Modeling | Preechakul, Diaz Chao et al., 2026 | [2612.27729](https://arxiv.org/abs/2612.27729) |
| LoopHR: Efficient High-Resolution Image Generation via Detail-Aware Loop Allocation | Liu, Zhang et al., 2026 | [2612.09152](https://arxiv.org/abs/2612.09152) · [code](https://github.com/YeyingLab/LoopHR) |
| OptLoop: Joint Step-and-Loop Allocation for Looped Diffusion Transformers | Li, Yang et al., 2026 | [2612.28420](https://arxiv.org/abs/2612.28420) |
| Complete Audio-to-Lead-Sheet Transcription (SheetSage-A2LS dataset) | D'Hooge, Cummins et al., 2026 | [2612.28192](https://arxiv.org/abs/2612.28192) · [data](https://github.com/Multimodal-Music-Research-Lab/Audio-to-Lead-Sheet-Transcription) |
| SPAD: Eliminating Context and Timestep Redundancy from Autoregressive Video Diffusion | Kong, Qian, Zhao et al., ICLR 2027 | [paper](https://openreview.net/pdf?id=2b0M6Vi88P) · [code](https://github.com/refkxh/SPAD) |
| Stagehand (regional LoRA and caption engine; vendored, MIT) | Asaghon, 2026 | [code](https://github.com/Asaghon/ComfyUI-Stagehand) |
| H3 Mask Acceleration (idea re-implemented, no code used) | knoic, 2026 | [repo](https://github.com/knoic/ComfyUI-H3-MaskAcceleration) |
| Budget Cache: PRICE (Propagation-Risk-Informed Dynamic Diffusion Caching) | Yu et al., 2026 | [2612.33015](https://arxiv.org/abs/2612.33015) · [code](https://github.com/Westlake-AGI-Lab/PRICE) |
| Budget Cache: HoltSeer | Huang et al., 2026 | [2612.34558](https://arxiv.org/abs/2612.34558) · [code](https://github.com/Alibaba-VELLDEPTH/HoltSeer) |
| Hold Schedule Cache: DARTCache | Liu et al., ICLR 2027 | [2612.31063](https://arxiv.org/abs/2612.31063) · [code](https://github.com/yiming-l21/DARTCache) |
| Hold Schedule Cache: Fresh-or-Hold (Do 3D Molecular Samplers Need a Neural Network Output at Every Step?) | Xu et al., 2026 | [2612.30296](https://arxiv.org/abs/2612.30296) |
| SPADE: Sparse Attention for Video Diffusion Transformers Without the Knee | Sanyal et al., 2026 | [2612.33740](https://arxiv.org/abs/2612.33740) |
| MaxCD: Compositional Diffusion with Maximal-Noise Transitions | Lee, Jeong, ICLR 2027 | [2612.34797](https://arxiv.org/abs/2612.34797) · [code](https://github.com/leekwoon/maxcd) |
| Dual-PAG: Bidirectional Perturbed-Attention Guidance | Oh et al., 2026 | [2612.36471](https://arxiv.org/abs/2612.36471) |
| DriftRect: Selective Trajectory Rectification | Zheng et al., 2026 | [2612.37181](https://arxiv.org/abs/2612.37181) |
| FaceRoute: Reweighting Reference Access | Deng, Luo, Chen, 2026 | [2612.30379](https://arxiv.org/abs/2612.30379) |
| Image Keys and Values Are Asymmetric in MLLM Text-to-Image Attention | Liu et al., 2026 | [2612.36056](https://arxiv.org/abs/2612.36056) |
| Camsistency: Consistent Multi-Trajectory Video Re-Rendering | Fiebelman et al., 2026 | [2612.37715](https://arxiv.org/abs/2612.37715) |
| SphereSplint: Fuse the Signal, Not the Noise | Koroglu, Caselles-Dupré, Cord, 2026 | [2612.30847](https://arxiv.org/abs/2612.30847) |
| DragAV: Motion-Controllable Joint Audio-Video Generation | Li et al., 2026 | [2612.34078](https://arxiv.org/abs/2612.34078) · [code](https://github.com/guangzhaoli/DragAV) |
| A Place to Think: The Reasoning Workspace of Video Generators | Stapf et al., 2026 | [2612.32314](https://arxiv.org/abs/2612.32314) |
| Code as Memory | Chen, Zhu, Chen, 2026 | [2612.36366](https://arxiv.org/abs/2612.36366) |
| POT-RAG: Patch-Level Optimal Transport for Retrieval-Augmented Long Video Generation | Zeng et al., 2026 | [2612.37429](https://arxiv.org/abs/2612.37429) |
| SimDPS: Music Inpainting with Similarity-Guided Latent Diffusion | Turland, Moliner, Välimäki, ISMIR 2026 | [Zenodo 25466492](https://zenodo.org/records/25466492) |
| TES-Attn: sparse attention with two-ended summaries | 2026 | [2612.39026](https://arxiv.org/abs/2612.39026) |
| Astra-Attn: online per-head sparse attention | 2026 | [2612.40216](https://arxiv.org/abs/2612.40216) · [code](https://github.com/yuang-chen/Astra-Attn) |
| Fast-Driver Sampling (A Favorable Regime Between ODE and SDE for Few-Step Diffusion Sampling) | NeurIPS 2026 | [2612.41046](https://arxiv.org/abs/2612.41046) |
| PAIRADD: pair correction for SDE sampling of straightened flows | 2026 | [2612.40989](https://arxiv.org/abs/2612.40989) |
| MemAnchor | 2026 | [2612.40151](https://arxiv.org/abs/2612.40151) |
| WorldGPT | 2026 | [2612.41293](https://arxiv.org/abs/2612.41293) |
| WorldVerse | Tencent, 2026 | [2612.39578](https://arxiv.org/abs/2612.39578) |
| Anchor Frame Bridge | ICLR 2026 | [2612.38254](https://arxiv.org/abs/2612.38254) |
| WorldShop | 2026 | [2612.41455](https://arxiv.org/abs/2612.41455) |
| EverMem | 2026 | [2612.37775](https://arxiv.org/abs/2612.37775) |
| SelfFence | 2026 | [2612.38340](https://arxiv.org/abs/2612.38340) |
| Painter's GS | 2026 | [2612.37777](https://arxiv.org/abs/2612.37777) |
| VCSplat | 2026 | [2612.38456](https://arxiv.org/abs/2612.38456) |
| ZPressor++ | 2026 | [2612.38455](https://arxiv.org/abs/2612.38455) |
| GoForward | 2026 | [2612.38685](https://arxiv.org/abs/2612.38685) |
| RISE | SIGGRAPH Asia 2026 | [2612.38588](https://arxiv.org/abs/2612.38588) |
| ENCORE | ICLR 2027 | [code](https://github.com/jinwoo0302/ENCORE) |
| Velocity-variation-guided non-uniform sampling for flow matching | 2026 | [code](https://github.com/cangyingpa/Flow-Matching-Sampling) |
| REG: resolution-equivariant guidance | 2026 | [2612.42348](https://arxiv.org/abs/2612.42348) |
| InL | 2026 | [2612.44509](https://arxiv.org/abs/2612.44509) · [code](https://github.com/bc-li/InL) |
| MOSAIC: variety from a mix of settings | 2026 | [2612.44956](https://arxiv.org/abs/2612.44956) · [code](https://github.com/IemProg/MOSAIC) |
| CacheAdapter | 2026 | [2612.43732](https://arxiv.org/abs/2612.43732) |
| FreeID | 2026 | [2612.43222](https://arxiv.org/abs/2612.43222) |
| CausalFlow (Split-GN) | 2026 | [2612.43195](https://arxiv.org/abs/2612.43195) |
| LumiOmini | 2026 | [2612.43471](https://arxiv.org/abs/2612.43471) · [weights](https://huggingface.co/jiuhao/LumiOmini) |
| CannyDrag | 2026 | [2612.43825](https://arxiv.org/abs/2612.43825) |
| TerraWeld (TerraAlign) | 2026 | [2612.42213](https://arxiv.org/abs/2612.42213) |
| OmniEnv360 | 2026 | [2612.44450](https://arxiv.org/abs/2612.44450) |
| Direction-Corrected Adaptive Cache (DCA²) | 2026 | [code](https://github.com/Yangmrl-nlp/Direction-Corrected-Adaptive-Cache) |
| Looped Diffusion | 2026 | [code](https://github.com/Tanmaypatil123/looped-diffusion) |
| Stem Fission | 2026 | [code](https://github.com/facebookresearch/stem-fission) |
| flowveer | 2026 | [code](https://github.com/krishna-bairagi/flowveer) |

---

<a href="https://modeliminal.com"><img alt="modeliminal.com" src="https://img.shields.io/badge/modeliminal.com-1f6feb?style=flat-square"></a>

**From the author:** **[modeliminal.com](https://modeliminal.com)**
