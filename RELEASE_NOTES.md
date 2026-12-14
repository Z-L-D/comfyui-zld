# ZLD Nodes 1.0: inference-time research, wired for ComfyUI

ZLD Nodes 1.0 is the first registry release of the pack: 112 nodes that bring recent inference-time methods to LTX-2.x, MiniMax H3, MOSS-Image, Qwen-Image 2.1, FLUX.2 Klein, ACE-Step and YuE 2, with no retraining. It covers guidance, solvers, sparse attention and caching, seed and trajectory search, retrieval, audio-video sync, high-resolution canvases, a family of latent splatting tools, and music editing through image editors. 29 nodes are ZLD originals, designed for this pack; the rest follow the paper or code they cite. 31 nodes are new since the last public update, including the Spectrogram Image Bridge, QUASAR and ESTRA sparse attention, Code as Pixels, MIDS with its Noise Bank, and the latent splatting set. Every node ships with a wiring diagram and a parameter guide, and the search and speed nodes write a standard JSON run log for benchmarking.

## Short version (for the registry or a social post)

ZLD Nodes 1.0: 112 training-free nodes for LTX-2, MiniMax H3, MOSS, Qwen-Image, FLUX.2 Klein, ACE-Step and YuE 2. Guidance, solvers, sparse attention, search, retrieval, latent splatting and stem separation through image editors, each with a wiring diagram and parameter guide.

## What's new in 1.0

New nodes carry a NEW badge in the README, and ZLD originals carry a ZLD original badge. The tags come from `docs/node_tags.json` and are applied by `tools/tag_readme.py`.

- Music through image editors: Audio to Spectrogram Image, Spectrogram Edit Prompt, Spectrogram Stems to Audio, Spectrogram Image to Audio.
- Speed: QUASAR Sparse Attention, ESTRA Sparse Attention, Grouped Residual Cache (LiteCa).
- Search and ordering: Motion Floor, Ordered Events Guider, Event Order Verifier, MIDS Sampler, Noise Bank Noise / Store.
- High resolution: X0 Lift, Progressive Canvas, CanvasDrift, Splat VAE Decode, Steered Noise.
- Latent splatting: Prompt Splat (+ Guider, Preview), Flow Splat Consistency, Uncertainty Splat Noise, Splat Tokens.
- Long video memory: Revisit Memory Bank / Guidance.
- Code as Pixels: CaP Pause / Re-entry, CaP Edit Latent / Sampler / Composite.
- Picture and sound prompts (AGPR): VL Splice Encode (Z-Image, Klein), LTX Media Prompt Encode, LTX Split Route, Conduit Gate Probe, AGPR Likeness Score; V2V-Zero Visual Prompt Encode gains template, dropout and norm-match options.

## Notes

- All nodes were tested end to end on small random-weight versions of the target models built from ComfyUI's own model code. That checks wiring, shapes and exact reductions, not image or audio quality on real checkpoints.
- Nodes that need newer ComfyUI internals load lazily, so the pack still loads on older builds.
