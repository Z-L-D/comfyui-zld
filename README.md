# ZLD NODES FOR COMFYUI

<a href="https://modeliminal.com"><img alt="modeliminal.com" src="https://img.shields.io/badge/modeliminal.com-1f6feb?style=flat-square"></a>

More at **[modeliminal.com](https://modeliminal.com)**.

Guiders, samplers and helpers for LTX-2 and MiniMax H3 video generation, a MOSS-Image + FLUX.2 Klein detailer for images, and a set of inference-time methods from recent papers (guidance, caching, multi-model routing, seed search, audio-video sync, visual prompting, colour control, editing, multi-subject composition, segmentation, model mixing, hidden-state refinement, music style transfer, search, perturbation guidance, retrieval, audio editing, stereo video, 360° panoramas, drag-controlled video, box worlds with moving sunlight, scene memory across shots, Gaussian splats, relighting, sound per object, stem separation and lead sheets for music models) aimed at LTX-2.x, MiniMax H3, Wan, MAGI-2, MOSS, Qwen-Image 2.1, ACE-Step XL and YuE 2. Every node comes with a wiring diagram, an example workflow and a parameter reference, on one page per category; the links under **Contents** lead there. The example workflows live in [example_workflows/](example_workflows), and once the pack is installed they also appear in ComfyUI's Templates browser under the pack's name. Each reference says what the setting controls and what to expect when you raise it, lower it, or switch it on or off.

**Diagram key:** coloured wires follow ComfyUI's type colours (MODEL purple, CONDITIONING orange, LATENT pink, VAE red, IMAGE blue, MASK green, GUIDER teal, SAMPLER violet, SIGMAS slate, AUDIO cyan, ZLD_REFERENCE and ZLD_RECYCLER indigo, STRING brown). The ZLD node is the one with the green header. Dashed boxes, dashed wires and grey italic sockets are optional. Values shown in the node are the defaults. The diagrams follow your GitHub light or dark theme.

**Versions:** the grey badge under each node's heading is that node's own version; where it has changed, **Update history** lists what changed and when. The pack release that first shipped a node is named at the end of its description. [CHANGELOG.md](CHANGELOG.md) lists each pack release.

## Contents

- **[Guidance](docs/nodes/guidance.md#guidance)**
  - [EMAG Guider](docs/nodes/guidance.md#emag-guider)
  - [EMAG + SyncCFG Hybrid Guider](docs/nodes/guidance.md#emag--synccfg-hybrid-guider)
  - [TrajCFG Guider](docs/nodes/guidance.md#trajcfg-guider)
  - [MotionCFG Guider](docs/nodes/guidance.md#motioncfg-guider)
  - [Intermediate-Layer Text Encode + Guidance Guider](docs/nodes/guidance.md#intermediate-layer-text-encode--guidance-guider)
  - [SoftPAG Guider (HeadHunter)](docs/nodes/guidance.md#softpag-guider-headhunter)
  - [HeadHunter Search](docs/nodes/guidance.md#headhunter-search)
  - [ERG Text Encode / Entropy Rectifying Guider (ERG)](docs/nodes/guidance.md#erg-text-encode--entropy-rectifying-guider-erg)
  - [Mixture of Guidance (AudioMoG)](docs/nodes/guidance.md#mixture-of-guidance-audiomog)
  - [ZeResFDG Guider (CADE 2.5)](docs/nodes/guidance.md#zeresfdg-guider-cade-25)
  - [VMG Calibrate / Load CFG Schedule / CFG Guider (Variance-Matched)](docs/nodes/guidance.md#vmg-calibrate--load-cfg-schedule--cfg-guider-variance-matched)
  - [Apply CFG Schedule to Guider](docs/nodes/guidance.md#apply-cfg-schedule-to-guider) <!--zld-tags-->![ZLD original](https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square)<!--/zld-tags-->
  - [Late Activation Guider](docs/nodes/guidance.md#late-activation-guider)
  - [Ranged Guider](docs/nodes/guidance.md#ranged-guider) <!--zld-tags-->![ZLD original](https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square)<!--/zld-tags-->
  - [Native Anchor Guider (REG)](docs/nodes/guidance.md#native-anchor-guider-reg) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
  - [InL: guidance from one trained layer](docs/nodes/guidance.md#inl-guidance-from-one-trained-layer) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
    - [InL Apply](docs/nodes/guidance.md#inl-apply) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
    - [InL Train](docs/nodes/guidance.md#inl-train) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
- **[Samplers and solvers](docs/nodes/samplers-and-solvers.md#samplers-and-solvers)**
  - [SA-RF-Solver Sampler](docs/nodes/samplers-and-solvers.md#sa-rf-solver-sampler)
  - [RF-Solver Sampler](docs/nodes/samplers-and-solvers.md#rf-solver-sampler)
  - [Sampler wrappers](docs/nodes/samplers-and-solvers.md#sampler-wrappers)
    - [Temperature Sampler (TSR + VCTS)](docs/nodes/samplers-and-solvers.md#temperature-sampler-tsr--vcts)
    - [DiFA Sampler](docs/nodes/samplers-and-solvers.md#difa-sampler)
    - [Noise Shaping Sampler (Seed Shaping + NLG)](docs/nodes/samplers-and-solvers.md#noise-shaping-sampler-seed-shaping--nlg)
    - [Seed Pruning Sampler (PSP / TTSnap)](docs/nodes/samplers-and-solvers.md#seed-pruning-sampler-psp--ttsnap)
  - [Sampler Look-Ahead / Look-Back](docs/nodes/samplers-and-solvers.md#sampler-look-ahead--look-back)
  - [Sampler Secant Teleport](docs/nodes/samplers-and-solvers.md#sampler-secant-teleport) <!--zld-tags-->![ZLD original](https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square)<!--/zld-tags-->
  - [Sampler CAT-Flow](docs/nodes/samplers-and-solvers.md#sampler-cat-flow)
  - [X0 Lift Sampler](docs/nodes/samplers-and-solvers.md#x0-lift-sampler)
  - [Progressive Canvas Sampler](docs/nodes/samplers-and-solvers.md#progressive-canvas-sampler) <!--zld-tags-->![ZLD original](https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square)<!--/zld-tags-->
  - [CanvasDrift Sampler](docs/nodes/samplers-and-solvers.md#canvasdrift-sampler)
  - [SliderField Sweep Sampler](docs/nodes/samplers-and-solvers.md#sliderfield-sweep-sampler)
  - [Velocity Profile Scheduler](docs/nodes/samplers-and-solvers.md#velocity-profile-scheduler)
  - [LoopHR Sampler](docs/nodes/samplers-and-solvers.md#loophr-sampler) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
  - [Overlap Max-Renoise (MaxCD)](docs/nodes/samplers-and-solvers.md#overlap-max-renoise-maxcd) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
  - [Few-step sampling with structured noise](docs/nodes/samplers-and-solvers.md#few-step-sampling-with-structured-noise) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
    - [Fast-Driver Sampler](docs/nodes/samplers-and-solvers.md#fast-driver-sampler) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
    - [Structured Noise Driver](docs/nodes/samplers-and-solvers.md#structured-noise-driver) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
  - [Velocity variation: probe and scheduler](docs/nodes/samplers-and-solvers.md#velocity-variation-probe-and-scheduler) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
    - [Velocity Variation Probe](docs/nodes/samplers-and-solvers.md#velocity-variation-probe) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
    - [Velocity Variation Scheduler](docs/nodes/samplers-and-solvers.md#velocity-variation-scheduler) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
  - [ENCORE: end-of-run correction](docs/nodes/samplers-and-solvers.md#encore-end-of-run-correction) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
    - [ENCORE Calibrate](docs/nodes/samplers-and-solvers.md#encore-calibrate) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
    - [ENCORE Sampler](docs/nodes/samplers-and-solvers.md#encore-sampler) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
- **[Search, seeds and noise](docs/nodes/search-seeds-and-noise.md#search-seeds-and-noise)**
  - [NR-SMC Sampler](docs/nodes/search-seeds-and-noise.md#nr-smc-sampler)
  - [Search Recycler (GEARS)](docs/nodes/search-seeds-and-noise.md#search-recycler-gears)
  - [LiveSeed Calibrate Sampler](docs/nodes/search-seeds-and-noise.md#liveseed-calibrate-sampler)
  - [Motion Floor](docs/nodes/search-seeds-and-noise.md#motion-floor)
  - [Seed Pruning: draft cache and commit (CachedSearch)](docs/nodes/search-seeds-and-noise.md#seed-pruning-draft-cache-and-commit-cachedsearch)
  - [Steered Noise Sampler](docs/nodes/search-seeds-and-noise.md#steered-noise-sampler)
  - [Ordered Events Guider](docs/nodes/search-seeds-and-noise.md#ordered-events-guider) <!--zld-tags-->![ZLD original](https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square)<!--/zld-tags-->
  - [Event Order Verifier](docs/nodes/search-seeds-and-noise.md#event-order-verifier) <!--zld-tags-->![ZLD original](https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square)<!--/zld-tags-->
  - [Noise Bank Noise / Noise Bank Store](docs/nodes/search-seeds-and-noise.md#noise-bank-noise--noise-bank-store)
  - [MIDS Sampler](docs/nodes/search-seeds-and-noise.md#mids-sampler)
  - [ReSeed Noise Init](docs/nodes/search-seeds-and-noise.md#reseed-noise-init)
  - [Jacobian Energy Seed Pick](docs/nodes/search-seeds-and-noise.md#jacobian-energy-seed-pick) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
  - [Variety Mix: record, plan, draw](docs/nodes/search-seeds-and-noise.md#variety-mix-record-plan-draw) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
    - [Variety Record](docs/nodes/search-seeds-and-noise.md#variety-record) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
    - [Variety Plan (MOSAIC)](docs/nodes/search-seeds-and-noise.md#variety-plan-mosaic) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
    - [Variety Mix](docs/nodes/search-seeds-and-noise.md#variety-mix) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
- **[Speed and model mixing](docs/nodes/speed-and-model-mixing.md#speed-and-model-mixing)**
  - [RA-CFGCache Guider](docs/nodes/speed-and-model-mixing.md#ra-cfgcache-guider)
  - [Delta Sampling Guider](docs/nodes/speed-and-model-mixing.md#delta-sampling-guider)
  - [TRACK Calibrate / TRACK Router Guider](docs/nodes/speed-and-model-mixing.md#track-calibrate--track-router-guider)
  - [HybridStitch Guider](docs/nodes/speed-and-model-mixing.md#hybridstitch-guider)
  - [LTX-2 Audio-Visual Cache (CAVC)](docs/nodes/speed-and-model-mixing.md#ltx-2-audio-visual-cache-cavc)
  - [Heterogeneous Expert Guider (HDD)](docs/nodes/speed-and-model-mixing.md#heterogeneous-expert-guider-hdd)
  - [Encapsulated Video Refine (EVS)](docs/nodes/speed-and-model-mixing.md#encapsulated-video-refine-evs)
  - [Speculative Draft Guider](docs/nodes/speed-and-model-mixing.md#speculative-draft-guider) <!--zld-tags-->![ZLD original](https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square)<!--/zld-tags-->
  - [Checkerboard Splat Sampler](docs/nodes/speed-and-model-mixing.md#checkerboard-splat-sampler) <!--zld-tags-->![ZLD original](https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square)<!--/zld-tags-->
  - [ESTRA Sparse Attention](docs/nodes/speed-and-model-mixing.md#estra-sparse-attention)
  - [Grouped Residual Cache (LiteCa)](docs/nodes/speed-and-model-mixing.md#grouped-residual-cache-liteca)
  - [QUASAR Sparse Attention](docs/nodes/speed-and-model-mixing.md#quasar-sparse-attention)
  - [Speed measurement](docs/nodes/speed-and-model-mixing.md#speed-measurement) <!--zld-tags-->![ZLD original](https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square)<!--/zld-tags-->
  - [RACE Cache (SGVE + RAIC)](docs/nodes/speed-and-model-mixing.md#race-cache-sgve--raic)
  - [Spectral Tracing](docs/nodes/speed-and-model-mixing.md#spectral-tracing)
    - [Spectral Tracing Sampler](docs/nodes/speed-and-model-mixing.md#spectral-tracing-sampler)
    - [Spectral Tracing Calibrate](docs/nodes/speed-and-model-mixing.md#spectral-tracing-calibrate)
    - [Spectral Tracing Load Calibration](docs/nodes/speed-and-model-mixing.md#spectral-tracing-load-calibration)
  - [Draft the Gap Sampler](docs/nodes/speed-and-model-mixing.md#draft-the-gap-sampler) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
    - [Draft the Gap Head Info](docs/nodes/speed-and-model-mixing.md#draft-the-gap-head-info) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
  - [PACE Calibrate / PACE Anchors](docs/nodes/speed-and-model-mixing.md#pace-calibrate--pace-anchors) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
    - [PACE Anchors](docs/nodes/speed-and-model-mixing.md#pace-anchors) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
  - [MICA Sampler](docs/nodes/speed-and-model-mixing.md#mica-sampler) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
    - [MICA Sparse Attention](docs/nodes/speed-and-model-mixing.md#mica-sparse-attention) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
  - [Masked Token Thinning (H3)](docs/nodes/speed-and-model-mixing.md#masked-token-thinning-h3) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
  - [Budget Cache (PRICE + Holt)](docs/nodes/speed-and-model-mixing.md#budget-cache-price--holt) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
  - [Hold Schedule Cache (DARTCache / Fresh-or-Hold)](docs/nodes/speed-and-model-mixing.md#hold-schedule-cache-dartcache--fresh-or-hold) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
  - [SPADE Sparse Attention](docs/nodes/speed-and-model-mixing.md#spade-sparse-attention) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
  - [TES Sparse Attention](docs/nodes/speed-and-model-mixing.md#tes-sparse-attention) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
  - [Astra Sparse Attention](docs/nodes/speed-and-model-mixing.md#astra-sparse-attention) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
  - [DCA2 Cache (Corrected Reuse)](docs/nodes/speed-and-model-mixing.md#dca2-cache-corrected-reuse) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
  - [Cache Adapter](docs/nodes/speed-and-model-mixing.md#cache-adapter) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
  - [Shared Blocks (Looped Diffusion)](docs/nodes/speed-and-model-mixing.md#shared-blocks-looped-diffusion) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
  - [Displacement Calibrate and Sampler (DDC)](docs/nodes/speed-and-model-mixing.md#displacement-calibrate-and-sampler-ddc) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
    - [Displacement Calibrate](docs/nodes/speed-and-model-mixing.md#displacement-calibrate) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
    - [Displacement Sampler](docs/nodes/speed-and-model-mixing.md#displacement-sampler) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
  - [Sol-Attn2 Sparse Attention](docs/nodes/speed-and-model-mixing.md#sol-attn2-sparse-attention) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
- **[Editing, composition and conditioning](docs/nodes/editing-composition-and-conditioning.md#editing-composition-and-conditioning)**
  - [MOSS-Image + FLUX.2 Klein](docs/nodes/editing-composition-and-conditioning.md#moss-image--flux2-klein)
    - [Reference Loader (SAM3)](docs/nodes/editing-composition-and-conditioning.md#reference-loader-sam3) <!--zld-tags-->![ZLD original](https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square)<!--/zld-tags-->
    - [MOSS Split Detail Sampler (MOSS + Klein)](docs/nodes/editing-composition-and-conditioning.md#moss-split-detail-sampler-moss--klein) <!--zld-tags-->![ZLD original](https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square)<!--/zld-tags-->
  - [Latent Color Steer (LCS)](docs/nodes/editing-composition-and-conditioning.md#latent-color-steer-lcs)
  - [V2V-Zero Visual Prompt Encode](docs/nodes/editing-composition-and-conditioning.md#v2v-zero-visual-prompt-encode)
  - [VicoEdit Guider](docs/nodes/editing-composition-and-conditioning.md#vicoedit-guider)
  - [Divide-and-Denoise Guider](docs/nodes/editing-composition-and-conditioning.md#divide-and-denoise-guider)
  - [RefAM Segment (Attention Magnets)](docs/nodes/editing-composition-and-conditioning.md#refam-segment-attention-magnets)
  - [Latent splatting](docs/nodes/editing-composition-and-conditioning.md#latent-splatting)
    - [Prompt Splat / Prompt Splat Guider / Prompt Splats Preview](docs/nodes/editing-composition-and-conditioning.md#prompt-splat--prompt-splat-guider--prompt-splats-preview) <!--zld-tags-->![ZLD original](https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square)<!--/zld-tags-->
    - [Flow Splat Consistency](docs/nodes/editing-composition-and-conditioning.md#flow-splat-consistency) <!--zld-tags-->![ZLD original](https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square)<!--/zld-tags-->
    - [Uncertainty Splat Noise](docs/nodes/editing-composition-and-conditioning.md#uncertainty-splat-noise) <!--zld-tags-->![ZLD original](https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square)<!--/zld-tags-->
    - [Splat Tokens](docs/nodes/editing-composition-and-conditioning.md#splat-tokens) <!--zld-tags-->![ZLD original](https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square)<!--/zld-tags-->
  - [CaP Pause Sampler / CaP Re-entry Sampler](docs/nodes/editing-composition-and-conditioning.md#cap-pause-sampler--cap-re-entry-sampler)
  - [CaP Edit Latent / CaP Edit Sampler / CaP Composite](docs/nodes/editing-composition-and-conditioning.md#cap-edit-latent--cap-edit-sampler--cap-composite)
  - [RoSIE Instance Editing](docs/nodes/editing-composition-and-conditioning.md#rosie-instance-editing)
    - [RoSIE Encode](docs/nodes/editing-composition-and-conditioning.md#rosie-encode)
    - [RoSIE Steer](docs/nodes/editing-composition-and-conditioning.md#rosie-steer)
  - [Picture and sound prompts (AGPR)](docs/nodes/editing-composition-and-conditioning.md#picture-and-sound-prompts-agpr)
    - [VL Splice Encode (Z-Image, Klein)](docs/nodes/editing-composition-and-conditioning.md#vl-splice-encode-z-image-klein)
    - [LTX Media Prompt Encode](docs/nodes/editing-composition-and-conditioning.md#ltx-media-prompt-encode) <!--zld-tags-->![ZLD original](https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square)<!--/zld-tags-->
    - [LTX Split Route](docs/nodes/editing-composition-and-conditioning.md#ltx-split-route) <!--zld-tags-->![ZLD original](https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square)<!--/zld-tags-->
  - [RefKV Look-Ahead Edit](docs/nodes/editing-composition-and-conditioning.md#refkv-look-ahead-edit)
  - [Box World Regions (per-box LoRAs)](docs/nodes/editing-composition-and-conditioning.md#box-world-regions-per-box-loras) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
  - [Residue-Free Edit Guider (Dual-PAG)](docs/nodes/editing-composition-and-conditioning.md#residue-free-edit-guider-dual-pag) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
  - [Reference Gain (FaceRoute)](docs/nodes/editing-composition-and-conditioning.md#reference-gain-faceroute) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
  - [Image Key Steering](docs/nodes/editing-composition-and-conditioning.md#image-key-steering) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
  - [Donor View (Camsistency)](docs/nodes/editing-composition-and-conditioning.md#donor-view-camsistency) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
  - [Panorama Guider / Panorama Decode (SphereSplint)](docs/nodes/editing-composition-and-conditioning.md#panorama-guider--panorama-decode-spheresplint) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
  - [Identity Link Bias (FreeID)](docs/nodes/editing-composition-and-conditioning.md#identity-link-bias-freeid) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
  - [Split-GN VAE Decode](docs/nodes/editing-composition-and-conditioning.md#split-gn-vae-decode) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
  - [LumiOmini: change the lamps in a photo](docs/nodes/editing-composition-and-conditioning.md#lumiomini-change-the-lamps-in-a-photo) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
    - [LumiOmini Lamp](docs/nodes/editing-composition-and-conditioning.md#lumiomini-lamp) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
    - [LumiOmini Relight](docs/nodes/editing-composition-and-conditioning.md#lumiomini-relight) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
  - [Drag Edges (CannyDrag)](docs/nodes/editing-composition-and-conditioning.md#drag-edges-cannydrag) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
  - [OGFlow: move a contour exactly](docs/nodes/editing-composition-and-conditioning.md#ogflow-move-a-contour-exactly) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
    - [OGFlow Warp](docs/nodes/editing-composition-and-conditioning.md#ogflow-warp) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
    - [OGFlow Sampler](docs/nodes/editing-composition-and-conditioning.md#ogflow-sampler) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
    - [OGFlow Finish](docs/nodes/editing-composition-and-conditioning.md#ogflow-finish) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
- **[Video and audio-video](docs/nodes/video-and-audio-video.md#video-and-audio-video)**
  - [LTX-2 Scheduled Enhance-A-Video](docs/nodes/video-and-audio-video.md#ltx-2-scheduled-enhance-a-video)
  - [Frequency-Decomposed Temporal Guidance](docs/nodes/video-and-audio-video.md#frequency-decomposed-temporal-guidance)
  - [LTXV Img2Vid Inplace (No Crop)](docs/nodes/video-and-audio-video.md#ltxv-img2vid-inplace-no-crop) <!--zld-tags-->![ZLD original](https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square)<!--/zld-tags-->
  - [MiniMax H3 support](docs/nodes/video-and-audio-video.md#minimax-h3-support)
    - [H3 Dual-Clock SA-RF-Solver](docs/nodes/video-and-audio-video.md#h3-dual-clock-sa-rf-solver)
    - [H3 Freq-Decomp Temporal Guidance](docs/nodes/video-and-audio-video.md#h3-freq-decomp-temporal-guidance)
    - [H3 Scheduled Enhance-A-Video](docs/nodes/video-and-audio-video.md#h3-scheduled-enhance-a-video)
    - [H3 Architecture Info](docs/nodes/video-and-audio-video.md#h3-architecture-info) <!--zld-tags-->![ZLD original](https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square)<!--/zld-tags-->
    - [H3 Split Detail Sampler (SAM3 Face)](docs/nodes/video-and-audio-video.md#h3-split-detail-sampler-sam3-face) <!--zld-tags-->![ZLD original](https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square)<!--/zld-tags-->
    - [H3 Encode To Template (V2V Init)](docs/nodes/video-and-audio-video.md#h3-encode-to-template-v2v-init) <!--zld-tags-->![ZLD original](https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square)<!--/zld-tags-->
  - [Syncphony Sync Guider](docs/nodes/video-and-audio-video.md#syncphony-sync-guider)
  - [CounterFlow Guider](docs/nodes/video-and-audio-video.md#counterflow-guider)
  - [AV Attention Triangle](docs/nodes/video-and-audio-video.md#av-attention-triangle)
  - [Interaction Sync Guider](docs/nodes/video-and-audio-video.md#interaction-sync-guider) <!--zld-tags-->![ZLD original](https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square)<!--/zld-tags-->
  - [SurfShot Video Reshooting](docs/nodes/video-and-audio-video.md#surfshot-video-reshooting)
    - [SurfShot Camera Path](docs/nodes/video-and-audio-video.md#surfshot-camera-path)
    - [SurfShot Reproject](docs/nodes/video-and-audio-video.md#surfshot-reproject)
    - [SurfShot Init Noise](docs/nodes/video-and-audio-video.md#surfshot-init-noise)
  - [Box worlds (JiT-World)](docs/nodes/video-and-audio-video.md#box-worlds-jit-world)
    - [Box World Planner](docs/nodes/video-and-audio-video.md#box-world-planner) <!--zld-tags-->![ZLD original](https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square)<!--/zld-tags-->
    - [JiT-World LoRA Loader](docs/nodes/video-and-audio-video.md#jit-world-lora-loader)
    - [JiT-World Conditioning (H3)](docs/nodes/video-and-audio-video.md#jit-world-conditioning-h3)
    - [JiT-World Block Sampler (H3)](docs/nodes/video-and-audio-video.md#jit-world-block-sampler-h3)
    - [JiT-World Export Recording](docs/nodes/video-and-audio-video.md#jit-world-export-recording)
  - [GenMap Geometry (SurfShot)](docs/nodes/video-and-audio-video.md#genmap-geometry-surfshot)
  - [SurfShot Lift](docs/nodes/video-and-audio-video.md#surfshot-lift)
  - [RH-H3 Infinite (long MiniMax H3 video)](docs/nodes/video-and-audio-video.md#rh-h3-infinite-long-minimax-h3-video)
    - [RH-H3 Infinite Convert Checkpoint](docs/nodes/video-and-audio-video.md#rh-h3-infinite-convert-checkpoint)
    - [RH-H3 Sigmas](docs/nodes/video-and-audio-video.md#rh-h3-sigmas)
    - [H3 Window Anchor](docs/nodes/video-and-audio-video.md#h3-window-anchor)
    - [H3 Reference to Video (Budget)](docs/nodes/video-and-audio-video.md#h3-reference-to-video-budget)
  - [CSVR guide videos (Box World)](docs/nodes/video-and-audio-video.md#csvr-guide-videos-box-world)
    - [Box World Guide Render](docs/nodes/video-and-audio-video.md#box-world-guide-render)
    - [CSVR Guide Priority](docs/nodes/video-and-audio-video.md#csvr-guide-priority)
  - [Donor Motion Window](docs/nodes/video-and-audio-video.md#donor-motion-window) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
    - [Donor Motion Window (model patch)](docs/nodes/video-and-audio-video.md#donor-motion-window-model-patch) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
    - [Motion Match Score](docs/nodes/video-and-audio-video.md#motion-match-score) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
  - [Box-world actors and shot planning](docs/nodes/video-and-audio-video.md#box-world-actors-and-shot-planning) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
    - [Box Actor Program](docs/nodes/video-and-audio-video.md#box-actor-program) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
    - [Box World Shot Graph](docs/nodes/video-and-audio-video.md#box-world-shot-graph) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
    - [Scale Lock Reference](docs/nodes/video-and-audio-video.md#scale-lock-reference) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
  - [CoRAct Guider](docs/nodes/video-and-audio-video.md#coract-guider) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
  - [ObsSplat helpers](docs/nodes/video-and-audio-video.md#obssplat-helpers) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
    - [ObsSplat ROI From Mask](docs/nodes/video-and-audio-video.md#obssplat-roi-from-mask) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square) ![ZLD original](https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square)<!--/zld-tags-->
    - [ObsSplat Timing](docs/nodes/video-and-audio-video.md#obssplat-timing) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square) ![ZLD original](https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square)<!--/zld-tags-->
  - [Stereo Branch Sampler](docs/nodes/video-and-audio-video.md#stereo-branch-sampler) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
    - [Stereo Pair Compose](docs/nodes/video-and-audio-video.md#stereo-pair-compose) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square) ![ZLD original](https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square)<!--/zld-tags-->
  - [History Attention Profile / Mask (SPAD)](docs/nodes/video-and-audio-video.md#history-attention-profile--mask-spad) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
    - [History Attention Mask (SPAD)](docs/nodes/video-and-audio-video.md#history-attention-mask-spad) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
  - [Drag control for video and sound (DragAV)](docs/nodes/video-and-audio-video.md#drag-control-for-video-and-sound-dragav) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
    - [Drag Paths](docs/nodes/video-and-audio-video.md#drag-paths) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
    - [Box Plan Tracks](docs/nodes/video-and-audio-video.md#box-plan-tracks) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square) ![ZLD original](https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square)<!--/zld-tags-->
    - [Load Tracks (.npz)](docs/nodes/video-and-audio-video.md#load-tracks-npz) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
    - [Apply DragAV (MiniMax H3)](docs/nodes/video-and-audio-video.md#apply-dragav-minimax-h3) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
  - [Workspace Loop](docs/nodes/video-and-audio-video.md#workspace-loop) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
  - [Anchor Frame Bridge](docs/nodes/video-and-audio-video.md#anchor-frame-bridge) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
    - [Anchor Frame Pick](docs/nodes/video-and-audio-video.md#anchor-frame-pick) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
    - [Anchor Frame Conditioning](docs/nodes/video-and-audio-video.md#anchor-frame-conditioning) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
  - [Box Joint (Door, Lid, Drawer)](docs/nodes/video-and-audio-video.md#box-joint-door-lid-drawer) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square) ![ZLD original](https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square)<!--/zld-tags-->
  - [Box World to WorldVerse Scene](docs/nodes/video-and-audio-video.md#box-world-to-worldverse-scene) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
  - [Pose Rank Positions](docs/nodes/video-and-audio-video.md#pose-rank-positions) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
  - [MAGI-2](docs/nodes/video-and-audio-video.md#magi-2) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
    - [MAGI-2 Sampler Bridge](docs/nodes/video-and-audio-video.md#magi-2-sampler-bridge) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square) ![ZLD original](https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square)<!--/zld-tags-->
    - [MAGI-2 Sigmas](docs/nodes/video-and-audio-video.md#magi-2-sigmas) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square) ![ZLD original](https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square)<!--/zld-tags-->
    - [MAGI-2 Reference Video](docs/nodes/video-and-audio-video.md#magi-2-reference-video) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square) ![ZLD original](https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square)<!--/zld-tags-->
  - [Gaussian splat tools](docs/nodes/video-and-audio-video.md#gaussian-splat-tools) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
    - [Geometry Fence](docs/nodes/video-and-audio-video.md#geometry-fence) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
    - [Geometry to Splat](docs/nodes/video-and-audio-video.md#geometry-to-splat) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square) ![ZLD original](https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square)<!--/zld-tags-->
    - [Splat Color Solve](docs/nodes/video-and-audio-video.md#splat-color-solve) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
    - [Splat Detail Layer](docs/nodes/video-and-audio-video.md#splat-detail-layer) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
    - [Splat Render](docs/nodes/video-and-audio-video.md#splat-render) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square) ![ZLD original](https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square)<!--/zld-tags-->
    - [Splat Photo Detail](docs/nodes/video-and-audio-video.md#splat-photo-detail) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
  - [Pick Anchor Views](docs/nodes/video-and-audio-video.md#pick-anchor-views) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
  - [Drift Report and Drift Correct](docs/nodes/video-and-audio-video.md#drift-report-and-drift-correct) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
    - [Drift Report](docs/nodes/video-and-audio-video.md#drift-report) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
    - [Drift Correct](docs/nodes/video-and-audio-video.md#drift-correct) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
  - [Seamless Latent Upscale (LTX-2)](docs/nodes/video-and-audio-video.md#seamless-latent-upscale-ltx-2) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
  - [Align Depth Views (TerraAlign)](docs/nodes/video-and-audio-video.md#align-depth-views-terraalign) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
  - [Object sound: one track per object](docs/nodes/video-and-audio-video.md#object-sound-one-track-per-object) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
    - [Object Sound](docs/nodes/video-and-audio-video.md#object-sound) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
    - [Object Sound Guider](docs/nodes/video-and-audio-video.md#object-sound-guider) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
    - [Object Sound Mix](docs/nodes/video-and-audio-video.md#object-sound-mix) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
    - [Save Ambisonic WAV](docs/nodes/video-and-audio-video.md#save-ambisonic-wav) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
  - [PixelWorld: a video written as a program](docs/nodes/video-and-audio-video.md#pixelworld-a-video-written-as-a-program) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
    - [PixelWorld Workspace](docs/nodes/video-and-audio-video.md#pixelworld-workspace) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
    - [PixelWorld Video](docs/nodes/video-and-audio-video.md#pixelworld-video) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
- **[Audio and music](docs/nodes/audio-and-music.md#audio-and-music)**
  - [Music style transfer (Stylus)](docs/nodes/audio-and-music.md#music-style-transfer-stylus)
    - [Audio to Mel Image / Mel Image to Audio](docs/nodes/audio-and-music.md#audio-to-mel-image--mel-image-to-audio)
    - [Stylus Style Guider](docs/nodes/audio-and-music.md#stylus-style-guider)
  - [Selective CFG Guider](docs/nodes/audio-and-music.md#selective-cfg-guider)
  - [Melodia Guider](docs/nodes/audio-and-music.md#melodia-guider)
  - [Region Edit Guider (AST)](docs/nodes/audio-and-music.md#region-edit-guider-ast)
  - [Timed Prompt Guider (FreeAudio)](docs/nodes/audio-and-music.md#timed-prompt-guider-freeaudio)
  - [Noise Reference Audio / Noise Reference Image](docs/nodes/audio-and-music.md#noise-reference-audio--noise-reference-image)
  - [Spectrogram Image Bridge (stem separation and audio editing with image editors)](docs/nodes/audio-and-music.md#spectrogram-image-bridge-stem-separation-and-audio-editing-with-image-editors)
    - [Audio to Spectrogram Image](docs/nodes/audio-and-music.md#audio-to-spectrogram-image)
    - [Spectrogram Edit Prompt](docs/nodes/audio-and-music.md#spectrogram-edit-prompt)
    - [Spectrogram Stems to Audio](docs/nodes/audio-and-music.md#spectrogram-stems-to-audio)
    - [Spectrogram Image to Audio](docs/nodes/audio-and-music.md#spectrogram-image-to-audio)
  - [Lead sheets for YuE 2 and ACE-Step](docs/nodes/audio-and-music.md#lead-sheets-for-yue-2-and-ace-step) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
    - [Lead Sheet From Kern](docs/nodes/audio-and-music.md#lead-sheet-from-kern) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square) ![ZLD original](https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square)<!--/zld-tags-->
    - [Lead Sheet From ABC + Lyrics](docs/nodes/audio-and-music.md#lead-sheet-from-abc--lyrics) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square) ![ZLD original](https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square)<!--/zld-tags-->
    - [Lead Sheet To ABC (YuE / ACE)](docs/nodes/audio-and-music.md#lead-sheet-to-abc-yue--ace) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square) ![ZLD original](https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square)<!--/zld-tags-->
    - [Lead Sheet To Music Prompt](docs/nodes/audio-and-music.md#lead-sheet-to-music-prompt) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square) ![ZLD original](https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square)<!--/zld-tags-->
  - [Similarity-Guided Inpaint Sampler / Similarity Gap](docs/nodes/audio-and-music.md#similarity-guided-inpaint-sampler--similarity-gap) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
  - [Stem Fission: a song in parts](docs/nodes/audio-and-music.md#stem-fission-a-song-in-parts) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
    - [Stem Fission](docs/nodes/audio-and-music.md#stem-fission) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
    - [Stem Fission Dereverb](docs/nodes/audio-and-music.md#stem-fission-dereverb) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
  - [ACE Lyric Length](docs/nodes/audio-and-music.md#ace-lyric-length) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
- **[Retrieval and memory](docs/nodes/retrieval-and-memory.md#retrieval-and-memory)**
  - [ImageRAG Retrieve](docs/nodes/retrieval-and-memory.md#imagerag-retrieve)
  - [Experience Memory Plan / Record (MemoGen)](docs/nodes/retrieval-and-memory.md#experience-memory-plan--record-memogen)
  - [Trajectory Cache Sampler](docs/nodes/retrieval-and-memory.md#trajectory-cache-sampler)
  - [Retrieval Guidance](docs/nodes/retrieval-and-memory.md#retrieval-guidance)
  - [Revisit Memory Bank / Revisit Memory Guidance](docs/nodes/retrieval-and-memory.md#revisit-memory-bank--revisit-memory-guidance) <!--zld-tags-->![ZLD original](https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square)<!--/zld-tags-->
  - [Box World Write-Back Request / Apply](docs/nodes/retrieval-and-memory.md#box-world-write-back-request--apply) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
  - [Memory Anchor Canvas](docs/nodes/retrieval-and-memory.md#memory-anchor-canvas) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
  - [Box World Surface Memory](docs/nodes/retrieval-and-memory.md#box-world-surface-memory) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
  - [World memory editing (WorldShop)](docs/nodes/retrieval-and-memory.md#world-memory-editing-worldshop) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
    - [World Memory Panorama](docs/nodes/retrieval-and-memory.md#world-memory-panorama) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
    - [World Memory Write-Back](docs/nodes/retrieval-and-memory.md#world-memory-write-back) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
    - [World Memory View](docs/nodes/retrieval-and-memory.md#world-memory-view) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
  - [World Ledger](docs/nodes/retrieval-and-memory.md#world-ledger) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
    - [World Ledger Ask](docs/nodes/retrieval-and-memory.md#world-ledger-ask) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
    - [World Ledger Plan](docs/nodes/retrieval-and-memory.md#world-ledger-plan) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
    - [World Ledger Record](docs/nodes/retrieval-and-memory.md#world-ledger-record) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
    - [World Ledger Picture](docs/nodes/retrieval-and-memory.md#world-ledger-picture) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
- **[Model patches and diagnostics](docs/nodes/model-patches-and-diagnostics.md#model-patches-and-diagnostics)**
  - [Trajectory Probe](docs/nodes/model-patches-and-diagnostics.md#trajectory-probe) <!--zld-tags-->![ZLD original](https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square)<!--/zld-tags-->
  - [Loop Blocks (Hidden-State Refinement)](docs/nodes/model-patches-and-diagnostics.md#loop-blocks-hidden-state-refinement)
  - [Spectral Block Reweight (FreeU for DiT)](docs/nodes/model-patches-and-diagnostics.md#spectral-block-reweight-freeu-for-dit) <!--zld-tags-->![ZLD original](https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square)<!--/zld-tags-->
  - [Splat Resample Latent](docs/nodes/model-patches-and-diagnostics.md#splat-resample-latent) <!--zld-tags-->![ZLD original](https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square)<!--/zld-tags-->
  - [Sigmas Preview](docs/nodes/model-patches-and-diagnostics.md#sigmas-preview) <!--zld-tags-->![ZLD original](https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square)<!--/zld-tags-->
  - [Splat VAE Decode](docs/nodes/model-patches-and-diagnostics.md#splat-vae-decode) <!--zld-tags-->![ZLD original](https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square)<!--/zld-tags-->
  - [OptLoop Calibrate / OptLoop Schedule](docs/nodes/model-patches-and-diagnostics.md#optloop-calibrate--optloop-schedule) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
    - [OptLoop Schedule](docs/nodes/model-patches-and-diagnostics.md#optloop-schedule) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
  - [Conduit Gate Probe](docs/nodes/model-patches-and-diagnostics.md#conduit-gate-probe) <!--zld-tags-->![ZLD original](https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square)<!--/zld-tags-->
  - [AGPR Likeness Score](docs/nodes/model-patches-and-diagnostics.md#agpr-likeness-score) <!--zld-tags-->![ZLD original](https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square)<!--/zld-tags-->
  - [Sampler Check](docs/nodes/model-patches-and-diagnostics.md#sampler-check) <!--zld-tags-->![NEW](https://img.shields.io/badge/NEW-2ea043?style=flat-square)<!--/zld-tags-->
- [LTX Cinema workflows](#ltx-cinema-workflows)
- [Run logs](#run-logs-external-interface)
- [Papers referenced](#papers-referenced)

---------------------

<!--page:guidance.md-->
<!--page:samplers-and-solvers.md-->
<!--page:search-seeds-and-noise.md-->
<!--page:speed-and-model-mixing.md-->
<!--page:editing-composition-and-conditioning.md-->
<!--page:video-and-audio-video.md-->
<!--page:audio-and-music.md-->
<!--page:retrieval-and-memory.md-->
<!--page:model-patches-and-diagnostics.md-->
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

Fifteen nodes take an optional `log_tag`: Speed Timer, Speed Error Probe, AGPR Likeness Score, MIDS Sampler, QUASAR, ESTRA, Grouped Residual Cache, Checkerboard Splat, Splat Tokens, LTX-2 Audio-Visual Cache, RA-CFG Cache Guider, NR-SMC, Search Recycler, VMG Calibrate and LiveSeed Calibrate. With a tag set, each sampling run appends one JSON line with the node's own numbers to `output/zld_runs/<tag>.jsonl`: share of the work computed, call counts, errors and per-step decisions. The comfy-compare runner fills in the tags and reads the logs back through ComfyUI's `/view`, so those numbers appear next to speed and PSNR/SSIM in its sweep reports. Speed Pareto View reads the Speed Error Probe rows back inside ComfyUI and plots them ([Speed measurement](docs/nodes/speed-and-model-mixing.md#speed-measurement)). The format, the tag rules and how to add it to another node are in [RUNLOG.md](RUNLOG.md). Empty tag = nothing is written.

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
| Direction-Corrected Adaptive Cache (DCA²) | 2026 | [2612.46222](https://arxiv.org/abs/2612.46222) · [code](https://github.com/Yangmrl-nlp/Direction-Corrected-Adaptive-Cache) |
| Looped Diffusion | 2026 | [code](https://github.com/Tanmaypatil123/looped-diffusion) |
| Stem Fission | 2026 | [code](https://github.com/facebookresearch/stem-fission) |
| flowveer | 2026 | [code](https://github.com/krishna-bairagi/flowveer) |
| DDC: direct displacement calibration | 2026 | [2612.46935](https://arxiv.org/abs/2612.46935) |
| Sol-Attn2 | 2026 | [2612.45446](https://arxiv.org/abs/2612.45446) · [code](https://github.com/NVlabs/Sana/tree/sol-engine) |
| BlockFit | 2026 | [2612.46412](https://arxiv.org/abs/2612.46412) |
| OGFlow | 2026 | [2612.46507](https://arxiv.org/abs/2612.46507) |
| PixelWorld | 2026 | [2612.47147](https://arxiv.org/abs/2612.47147) · [code](https://github.com/Sphere-AI-Lab/PixelWorld) |
| GRAPE | ICLR 2027 | [2612.46980](https://arxiv.org/abs/2612.46980) · [project page](https://useok-choi.github.io/GRAPE/) |

---

<a href="https://modeliminal.com"><img alt="modeliminal.com" src="https://img.shields.io/badge/modeliminal.com-1f6feb?style=flat-square"></a>

**From the author:** **[modeliminal.com](https://modeliminal.com)**
