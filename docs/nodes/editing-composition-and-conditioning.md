# Editing, composition and conditioning

[All nodes](../../README.md#contents)

Image editing, multi-subject composition, region control and picture prompts.

---------------------

### MOSS-Image + FLUX.2 Klein

MOSS-Image and FLUX.2 Klein share the FLUX.2 VAE and, in ComfyUI, the same latent format (`latent_formats.Flux2`: 128 channels at 1/16 scale). Both are rectified-flow models, so a latent at a given sigma means the same thing to both. These two nodes use that to let MOSS compose the image and hand the parts you supply references for to Klein, which is built for reference-guided editing. MOSS's own edit LoRA is not needed.

---------------------

#### Reference Loader (SAM3)

<!--zld-tags--><img alt="ZLD original" src="https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/utils`. A Load Image node that attaches a fixed SAM3 concept to the image. The MOSS Split Detail Sampler reads the concept from the reference, so SAM3 needs no separate text prompt. Supply a face and it looks for `face`; supply a shirt and it looks for `shirt`. Each dropdown entry maps to one fixed SAM3 phrase, and `auto` lets SAM3 pick the phrase that fits the reference best. <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

SAM3 finds a category, not an identity. It will find a face in the generated image, not your particular face. The likeness comes from Klein, which receives the reference image as a reference latent. SAM3 only decides where Klein works.

<img src="../diagrams/reference-loader-sam3.svg" alt="Reference Loader (SAM3) wiring diagram" width="100%">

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

<img src="../diagrams/moss-split-detail-sampler.svg" alt="MOSS Split Detail Sampler wiring diagram" width="100%">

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
| crop_noise (crop_zoom) | fresh / splat (fresh) | Noise the crop_zoom crop branch starts from. | fresh: new random noise, as before. splat: the full frame's own noise inside the crop, upsampled with integral noise ([Splat Resample](model-patches-and-diagnostics.md#splat-resample-latent)) so it stays white at the right strength, and the two branches share the same noise structure. May reduce texture and grain mismatch at the seam; not yet compared on real renders. |
| noise_share | 0–1 (1.0) | With splat: the fraction of the noise variance taken from the full frame. The rest is fresh. | 1 = fully shared. 0 = same as fresh. Values in between keep the variance correct. |
| crop_source (crop_zoom) | vae / latent_ewa (vae) | How the crop_zoom crop branch's clean starting image is made. | vae: decode, crop, bicubic zoom, re-encode (as before). latent_ewa: crops and zooms the latent directly with an EWA Gaussian filter. It skips the VAE round trip, but the start is softer. |

Outputs: `latent` (final), `klein_latent` (Klein's branch on its own), `image` (final), `klein_image` (Klein's branch decoded), `mask` (where Klein worked, already scaled by `klein_weight`), and `info` (JSON with detections, split sigma and crop).

---------------------

### Latent Color Steer (LCS)

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/model_patches`. Sets the colour of an image or video, or of a masked region, during sampling without decoding. [Latent Color Subspace](https://arxiv.org/abs/2603.12261) found that a VAE latent contains a 3-D, HSL-like subspace for colour. This node finds that subspace for your VAE the first time it runs (it encodes 64 flat colour swatches and keeps the result), then on the early steps moves the predicted image's colour toward the target. <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

<img src="../diagrams/latent-color-steer.svg" alt="Latent Color Steer wiring diagram" width="100%">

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

<img src="../diagrams/v2v-zero-encode.svg" alt="V2V-Zero Visual Prompt Encode wiring diagram" width="100%">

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
| norm_match, rescale | optional, off / auto / manual (off), 0.01–100 (1) | Rescales the image embeddings before the language model. **auto** matches the median norm of the text tokens; **manual** multiplies by `rescale`. | For faint or low-contrast pictures whose rows fade inside the encoder. [Conduit Gate Probe](model-patches-and-diagnostics.md#conduit-gate-probe) shows whether that happens and suggests a factor. |

Outputs: `conditioning` (use it as the positive), `page` (the image that was encoded, for checking) and `report` (how many image, template and text rows were kept, and any rescale applied). The default mode is now **image states + reasoning**, the paper's best setting (86.8% against 71.6% for image states alone). This node has been tested with small random-weight Qwen-Image 2.1 (Qwen3-VL), MOSS (Qwen3.5) and LTX-2 (Gemma 3 + SigLIP) encoders built for the test suite from ComfyUI's own code. The tensor plumbing is verified (the image rows are found and kept on all three, 256 rows per image on Gemma 3), but output quality on the real checkpoints is not, and the H3 path is untested. Whether LTX-2 and MOSS respond as well to image-token states as Qwen-Image does is an open question: that is the experiment.

---------------------

### VicoEdit Guider

<!--zld-tags--><img alt="node v1.1.0" src="https://img.shields.io/badge/node%20version-1.1.0-57606a?style=flat-square"><details><summary>Update history</summary><ul><li><b>1.1.0</b> (2026-12-30): Optional <code>method</code>: shared state (GRAPE), with <code>max_step_scale</code>. The default method is unchanged.</li></ul></details><!--/zld-tags-->

`ZLD/sampling/guiders`. Edits an image without inverting it, after [VicoEdit](https://arxiv.org/abs/2604.04487). The run starts from the source latent instead of noise. At each step the guider noises the source several times, asks the model for the source prompt's velocity and for the target prompt's velocity on the same noisy pair, and moves the latent by the average difference. This is the FlowEdit path. Parts of the picture the edit doesn't touch cancel out, so they stay as they were. VicoEdit's additions are a context image in the target prompt (the edit model sees the subject) and a term that pulls everything outside the edit region back to the source. Your sampler is not used. The guider runs its own loop over the sigmas you give it. <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

**A second method, `shared state (GRAPE)`,** follows [GRAPE](https://arxiv.org/abs/2612.46980). Both prompts look at the same noisy version of the current edit, so their difference holds only what the prompts disagree on, and less of the picture changes by accident. It also evens out the pace: the ordinary schedule makes most of the edit in the last few steps. It costs 3 model calls per step with `samples` at 1, against 4 for the default method. The paper reaches FlowEdit's quality with 30 calls instead of 132.

<img src="../diagrams/vicoedit-guider.svg" alt="VicoEdit Guider wiring diagram" width="100%">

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
| method | two states (FlowEdit) / shared state (GRAPE) (two states (FlowEdit)) | two states: the source and target prompts are read at two different noisy pictures (VicoEdit's own way). shared state: both are read at the same one, which saves a model call per draw, and steps are lengthened when the edit falls behind. Use samples 1 with it. | — |
| max_step_scale | 1–12 (3) | shared state only. How much longer than normal a step may get (paper: 3, and 6 on FLUX.1-dev). | Higher = the edit is completed more fully. 1 = normal steps. |

Feed the VAE-encoded source image as the sampler's latent. The paper's background term goes through the VAE decoder and its gradient. Here it is applied in latent space, which needs no backward pass and has the same effect on the masked area. The paper finds the edit region with ConceptAttention. This node takes a mask instead, so any segmenter works. Works on image and video latents. On an audio-video latent only the video part is held by the mask.

---------------------

### Divide-and-Denoise Guider

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/guiders`. Multi-subject prompts often merge subjects or drop one. [Divide-and-Denoise](https://arxiv.org/abs/2606.14756) gives each prompt (a "player") its own CFG prediction and, at every step, divides the latent between the players. Each player gets the places where its prompt makes the largest difference to the prediction. The division is a fair allocation: no player can take the whole picture, and the shares change smoothly from step to step. An optional background player takes the average of all prompts and fills the space no subject claims. <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

<img src="../diagrams/divide-denoise-guider.svg" alt="Divide-and-Denoise Guider wiring diagram" width="100%">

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

<img src="../diagrams/refam-segment.svg" alt="RefAM Segment wiring diagram" width="100%">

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

Six ideas that carry what a Gaussian splat does in a renderer (a primitive with a footprint, a covariance, an opacity and a depth order, composited front to back and resampled with the right filter) into the latent space of a diffusion model. The design notes and the reasoning behind each are in `research/Latent splatting concepts.md` of the project files. Two of them are options on existing nodes: **Moment Splat Attention** is `moment_rank` on [ESTRA Sparse Attention](speed-and-model-mixing.md#estra-sparse-attention), and the **Structure-Tensor Splat Lift** is the `aniso` filter of [Splat Resample Latent](model-patches-and-diagnostics.md#splat-resample-latent), [X0 Lift](samplers-and-solvers.md#x0-lift-sampler) and [Progressive Canvas](samplers-and-solvers.md#progressive-canvas-sampler). The other four are new nodes, below. All of them are tested on tiny random models only: the checks are exactness against the plain path, shapes, finite outputs and synthetic cases. Quality needs real renders.

**Moment Splat Attention (ESTRA `moment_rank`).** ESTRA represents every unselected key cluster by its mean key plus a scalar variance correction. With `moment_rank` > 0 each cluster is a Gaussian: its top-r covariance directions are found by power iteration, its logit for query q gets the second cumulant ½s²·qᵀΣq along those directions (clipped at `delta_max`), and its value is tilted toward the keys that query favours, μ_v + s·Σ_vk·q. So the representative is query-dependent, the way a splat's footprint depends on the view. On synthetic anisotropic clusters at density 0.02 the attention error fell from 0.309 (VCM) to 0.193, and from 0.366 to 0.209 with stronger anisotropy. Keep `delta_max` at 1: unclipped (4) the moments were worse than VCM.

**Structure-Tensor Splat Lift (`aniso` filter).** x0 is enlarged by splatting every source cell as an ellipse aligned with the local edge (from the structure tensor): long along the edge, narrow across it, and normalised by the summed weights. Edges stay sharp without bicubic's ringing. On edge scenes at 2× its error was 0.0275 against 0.0326 for bicubic and 0.0395 for EWA. On smooth random fields bicubic is still best (0.277 vs 0.321), so use `aniso` for content with clear edges.

---------------------

#### Prompt Splat / Prompt Splat Guider / Prompt Splats Preview

<!--zld-tags--><img alt="ZLD original" src="https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/conditioning` and `ZLD/sampling/guiders`. Regional prompting as splat compositing. Each **Prompt Splat** is a subject: a prompt with a soft elliptical footprint (centre, width and height at half strength, rotation), a peak opacity and a depth rank, chained into a list. In video an optional `path` keyframes the centre, size and angle over the clip (`t: cx, cy[, width, height, angle]`, t from 0 to 1), so the ellipse moves. Every step the **Prompt Splat Guider** runs each subject's prompt with CFG and composites the predictions front to back with transmittance, x0 = Σ T_k·α_k·G_k·x0_k + T_end·x0_global, with T_k = Π_(j<k)(1 − α_j·G_j). Where two subjects overlap, the front one occludes the back one; plain regional prompting averages them, which is where two-headed hybrids and swapped attributes come from. The global prompt fills whatever transmittance is left. <!--zld-tags-->Added in pack 1.0.0.<!--/zld-tags-->

`adaptive` makes the ellipse a prior rather than a mask. Per token, the evidence is where the subject's prediction differs from the global one (the DiffEdit localisation cue), standardised over the footprint and smoothed over steps. It moves the footprint's logit, so the opacity grows over the subject's real silhouette and fades over the rest of the ellipse. The footprint applies to the image or video stream. On audio-only latents (ACE-Step, YuE 2) it is 1D along time, and the audio stream of an AV model takes the global prompt. **Prompt Splats Preview** draws the splats as coloured ellipses with the same compositing, frame by frame, to check a layout or a path before sampling. Cost: 1 + subjects model calls per step, plus the negative.

Checks: the footprint is 0.5 at the stated size for any hardness, and a 90° rotation swaps width and height. The compositing occludes in depth order. Opacity 0, or a full-cover splat with the global prompt, equals CFGGuider to 1e-6. On a synthetic subject the adaptive opacity rose by 0.13 over the subject and fell by 0.32 on the rest of its ellipse. Runs on MOSS, Qwen-Image 2.1, H3, LTX-2 and ACE-Step.

<img src="../diagrams/prompt-splat-guider.svg" alt="Prompt Splat Guider wiring diagram" width="100%">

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

<img src="../diagrams/flow-splat-consistency.svg" alt="Flow Splat Consistency wiring diagram" width="100%">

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

<img src="../diagrams/uncertainty-splat-noise.svg" alt="Uncertainty Splat Noise wiring diagram" width="100%">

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

Unlike the [Checkerboard Splat Sampler](speed-and-model-mixing.md#checkerboard-splat-sampler), every region is computed every step, only at a coarser footprint where that is enough, so nothing goes stale. A cell splits again as soon as it moves or gains detail, because the ranking is redone each step. Merging runs only between `sigma_max` and `sigma_min` and outside the first and last full steps (layout must be settled first; merged tokens are out of distribution for the patch embedding). A DIFFUSION_MODEL wrapper, so any sampler and guider keep working. Families: Qwen-Image 2.1, LTX-2 (patch size 1, no keyframes) and MiniMax H3 (batch 1); others are returned unchanged.

Checks: the planner merges only calm cells. The merged noise variance is 0.81 with the correction against 0.20 for a plain mean (1 is the target). Consistent inputs splat back to the history exactly. Merged tokens reach the model at x.5 positions. With `merge_ratio` 0 the output is bit-identical to the plain model. At 0.5 the tiny models computed 78% of the video tokens over the run, with an 11–13% relative difference from the full run; on tiny random models that number says nothing about quality.

<img src="../diagrams/splat-tokens.svg" alt="Splat Tokens wiring diagram" width="100%">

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
| log_tag | text (empty, optional) | If set, each run appends a JSON summary of this node's own numbers to `output/zld_runs/<tag>.jsonl` for the comfy-compare runner ([run-log interface](../../RUNLOG.md)). | Empty = console only. |

---------------------

### CaP Pause Sampler / CaP Re-entry Sampler

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

The generic FlowEdit ports that exist (`raindrop313/ComfyUI_SD3_Flowedit`, `davidledo/ComfyUI_Generalized-FlowEdit`) do plain FlowEdit, not CaP's draft-initialised, masked, λ-blended render. <!--zld-tags-->Added in pack 1.0.0.<!--/zld-tags-->

`ZLD/sampling/samplers`. Code as Pixels generation mode ([arXiv 2612.17346](https://arxiv.org/abs/2612.17346)), following the official `t2i/engine.py`. The Pause Sampler runs the schedule to `pause_step` and hands out the one-step clean estimate x̂₀ there (decode it and edit it any way you like: ComfyUI image nodes, a paint-over, a script, an LLM code node; the paper uses a coding agent writing PIL / OpenCV). The Re-entry Sampler encodes the edited x̂₀, finds what changed (channel-mean pixel difference over 2/255, dilated by round(16·W/1024) px, max-pooled to the latent grid) and resumes: inside the mask x = (1−s) x₀_edit + s ε (fresh or reused noise), outside x = (1−s) x̂₀ + s ε̂, which is exactly the paused state when re-entering at the pause step. Optional ancestral steps right after re-entry (official human-edit default 2 steps, η 0.4) help a hard paste blend in. Paper steps: 15 / 25 / 34 / 42 of 50, steps 2–5 of 6 on MiniMax-H3-Image. Image models (FLUX.2 Klein, Qwen-Image, MOSS, FIBO 2, H3 image); audio-video latents are refused.

<img src="../diagrams/cap-pause-reentry.svg" alt="CaP Pause / Re-entry wiring diagram" width="100%">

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

<img src="../diagrams/cap-edit.svg" alt="CaP edit wiring diagram" width="100%">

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

<img src="../diagrams/rosie.svg" alt="RoSIE wiring diagram" width="100%">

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

Training-free ways to prompt a generator with a picture or a sound by sending it through the generator's own text encoder. [V2V-Zero Visual Prompt Encode](#v2v-zero-visual-prompt-encode) covers encoders that can already see images. The nodes below reach the models whose encoder cannot (Z-Image, FLUX.2 Klein), route a sound prompt to LTX-2.x's audio stream only, and measure the results ([Conduit Gate Probe](model-patches-and-diagnostics.md#conduit-gate-probe), [AGPR Likeness Score](model-patches-and-diagnostics.md#agpr-likeness-score)). None of them has been tested on the real checkpoints yet. The plumbing is checked on small random-weight encoders built from ComfyUI's own code.

---------------------

#### VL Splice Encode (Z-Image, Klein)

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/conditioning`. Z-Image and FLUX.2 Klein read prompts with a text-only Qwen3 language model. Qwen3-VL is the same language model family with a vision tower in front. This node loads only the vision tower and merger from a Qwen3-VL encoder file (the donor) and puts it in front of the generator's own Qwen3 weights, so the picture's tokens enter the encoder the generator was trained with. The idea and the Z-Image results come from the [Latent Scaffolding](https://somepago.github.io/posts/latent-scaffolding-series/) "VL splice" experiments; Klein is our extension. The donor must match the language model's width: Qwen3-VL-4B for Z-Image and Klein 4B (the FIBO 2 or Krea 2 encoder file), Qwen3-VL-8B for Klein 9B (the Qwen-Image 2.1 encoder file). <!--zld-tags-->Added in pack 1.0.0.<!--/zld-tags-->

<img src="../diagrams/vl-splice-encode.svg" alt="VL Splice Encode wiring diagram" width="100%">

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
| norm_match, rescale | off / auto / manual (off), 0.01–100 (1) | Rescales the picture's embeddings before the language model. | See [Conduit Gate Probe](model-patches-and-diagnostics.md#conduit-gate-probe). |
| make_negative | optional, on/off (off) | Encodes a blank grey picture through the same splice as the negative. | Off: the negative is the empty text prompt. |

Outputs: `positive`, `negative` and `report` (donor, rows kept by kind, positions and DeepStack used). Checks: the donor loads from a file containing only its vision weights, the spliced rows land at the image positions, the model's own settings are restored afterwards, and Klein's three-layer stack keeps its shape.

---------------------

#### LTX Media Prompt Encode

<!--zld-tags--><img alt="ZLD original" src="https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/conditioning`. Encodes a picture, a video clip or a sound clip through LTX-2.x's text encoder, with or without text. LTX-2.5's Gemma 4 encoder accepts images, video and audio directly; LTX-2.0 / 2.3's Gemma 3 accepts images only, and the node says so if a sound or video is connected. LTX-2.x reads every encoder layer, not only the last, so the whole encoder's reading of the media reaches the model. <!--zld-tags-->Added in pack 1.0.0.<!--/zld-tags-->

<img src="../diagrams/ltx-sound-prompt.svg" alt="LTX Media Prompt Encode and LTX Split Route wiring diagram" width="100%">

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

<img src="../diagrams/refkv-look-ahead-edit.svg" alt="RefKV Look-Ahead Edit wiring diagram" width="100%">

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

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/conditioning`. Per-box captions and LoRAs for still images on MOSS-Image and Krea 2, laid out in the [Box World Planner](video-and-audio-video.md#box-world-planner). Each box seen by the plan's camera at `frame` becomes a region: its label is the caption, and the LoRAs set in the planner (or in `box_loras`) apply only inside it. A character LoRA lands on the person box, a prop LoRA on the bench, and the model still runs once per step. The engine is [Stagehand](https://github.com/Asaghon/ComfyUI-Stagehand) (MIT), included in the pack. A LoRA is applied per token, only to the image tokens under its box and the prompt tokens of that box's caption. `separation` stops one box from reading another box's caption, so two characters stay two characters. With `follow_bodies`, a few steps in the unfinished picture is segmented and each person box's LoRAs move from the box into the body outline. <!--zld-tags-->Added in pack 1.4.0.<!--/zld-tags-->

Boxes are projected through the plan's camera, so moving the camera in the planner re-frames the regions. With occlusion on, a box's region is only its visible part. They are ordered back to front. MOSS-Image reads the boxes as its layout JSON. Krea 2 cannot, so the captions are written in words, every token reads every caption for the first `plan_steps`, and each caption is then held inside its box for the `placement` share of steps. In the planner, a box's **Kind** (character / object) and **LoRAs** (`name:strength`, one per line) are set in the properties panel; boxes whose label names a person count as characters. Backdrop image cards are left out unless they have a label.

<img src="../diagrams/box-world-regions.svg" alt="Box World Regions wiring diagram" width="100%">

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

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/guiders`. Edits a picture or video by its captions, without inversion or a reference input, and clears the two usual leftovers: traces of the old object, and a background that drifts. <!--zld-tags-->Added in pack 1.5.0.<!--/zld-tags-->

- **Leftovers.** [Dual-PAG](https://arxiv.org/abs/2612.36471) adds two perturbed-attention passes to FlowEdit. One takes the old object's structure out of the edited region (`remove_source`), the other builds the new one (`build_target`).
- **Background.** `calm_background` slows changes outside the edited region in the later steps, the exterior damping of [DriftRect](https://arxiv.org/abs/2612.37181). It costs nothing. DriftRect does not publish its settings, so the defaults are this pack's.

Connect the source latent as `latent_image`. The guider runs its own loop, so the sampler input is not used. Each step takes up to six model calls: two captions with CFG, plus one for each of the two corrections. Tested on tiny random models, not yet on real checkpoints.

<img src="../diagrams/residue-free-edit-guider.svg" alt="Residue-Free Edit Guider wiring diagram" width="100%">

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

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/model_patches`. Makes an edit model look harder at its reference images, for closer likeness of people, products and characters. [FaceRoute](https://arxiv.org/abs/2612.30379) multiplies the attention from the new picture to the reference by a constant, in every layer and step; which parts of the reference matter relative to each other stays the same. With `reference_mask` only a face or subject is strengthened, and less of the reference's background comes along. <!--zld-tags-->Added in pack 1.5.0.<!--/zld-tags-->

It works on FLUX Kontext, FLUX.2, Klein, Qwen-Image-Edit, Qwen-Image 2.1, Krea 2, Ideogram 4.6 and MiniMax H3. Chain several nodes to give each reference its own gain and mask. It needs no attention mask on the model side, so fast attention backends stay usable, and there are no extra model calls. In the paper a higher gain also raises plain copying (same pose, same light), so go up in small steps. Tested on tiny random models, not yet on real checkpoints.

<img src="../diagrams/reference-gain.svg" alt="Reference Gain wiring diagram" width="100%">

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

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/conditioning`. Many edit models read the reference picture through a vision-language text encoder. In the deep layers of such encoders the attention keys of image tokens look almost the same for every picture. [Image Key Steering](https://arxiv.org/abs/2612.36056) scales up the part that is particular to yours: k' = μ + strength · (k − μ), with μ the average key over some unrelated pictures (`calibration_images`). <!--zld-tags-->Added in pack 1.5.0.<!--/zld-tags-->

The paper tests picture questions, where the gains are small, and does not test image editing. Treat this as an experiment and judge it by eye on the same seed. Tested on tiny random models, not yet on real checkpoints.

<img src="../diagrams/image-key-steering.svg" alt="Image Key Steering wiring diagram" width="100%">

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

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/model_patches`. When you show one scene from several cameras, whatever the original does not show is invented afresh each time. [Camsistency](https://arxiv.org/abs/2612.37715) fixes that without training: a new view also gets an earlier one, the *donor*. Parts the original cannot explain, but the donor can, follow the donor; everything else follows the original. <!--zld-tags-->Added in pack 1.5.0.<!--/zld-tags-->

**Use:** make the first new view as usual. For the second, attach the original as reference 1 and the first view as reference 2, and add this node. At every step it measures how much each part of the picture attends to the original, splits the parts into shown and not shown, and routes attention accordingly in the next step. It is one model call per step, where the paper runs two copies of the model.

It works on FLUX Kontext, FLUX.2, Klein, Qwen-Image-Edit, Qwen-Image 2.1, Krea 2, Ideogram 4.6 and MiniMax H3 (pictures and reference videos). The paper uses camera-controlled video models that ComfyUI does not have, so `layer` may need tuning per model. Tested on tiny random models, not yet on real checkpoints.

<img src="../diagrams/donor-view.svg" alt="Donor View wiring diagram" width="100%">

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

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/guiders` and `ZLD/latent`. Full 360 × 180 degree panoramas, pictures or video, from an ordinary flow model, after [SphereSplint](https://arxiv.org/abs/2612.30847). Flat views cover the whole sphere and are denoised together. After every step their clean estimates are fitted to one picture on the sphere, while the noise is kept separately on a much finer grid, so it stays proper noise in every view. That avoids the blur of methods that average noisy views. The cameras turn a little between the early steps, so no border stays in one place. <!--zld-tags-->Added in pack 1.5.0.<!--/zld-tags-->

The empty latent sets the size of one view, not of the panorama. A step runs the model once per view (22 or 14 times), twice that when `cfg` is above 1. `upper`, `lower`, `zenith` and `nadir` take their own prompts, which keeps the horizon from repeating overhead. **Panorama Decode** decodes the views and blends them into one equirectangular picture.

The paper trains a small resampling network per VAE and has not released it. This version uses plain interpolation instead, which loses some fine detail while the cameras turn; a higher `freeze_level` keeps more. Models with sound (LTX-2, MiniMax H3 with audio) are not supported. Tested on tiny random models, not yet on real checkpoints.

<img src="../diagrams/panorama.svg" alt="Panorama Guider and Decode wiring diagram" width="100%">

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

<img src="../diagrams/identity-link-bias.svg" alt="Identity Link Bias (FreeID) wiring diagram" width="100%">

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

<img src="../diagrams/split-gn-vae-decode.svg" alt="Split-GN VAE Decode wiring diagram" width="100%">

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

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"><!--/zld-tags-->

`ZLD/conditioning`. Switch lamps in an indoor photo on or off, dim them, tint them or move them, with [LumiOmini](https://arxiv.org/abs/2612.43471). The light of each lamp is worked out on four planes of the depth map, before and after the change, and FLUX.2 [klein] base 4B with the authors' LoRA redraws the photo.

Put `lumiomini_g2_ft.safetensors` from [jiuhao/LumiOmini](https://huggingface.co/jiuhao/LumiOmini) (Apache-2.0) in `models/loras`. Connect ComfyUI's Depth Anything 3 node. Sample with `cfg` 1 and euler, using the sigmas from the node.

The nodes follow the released weights where these differ from the paper and the public code. One small step of the paper, a shift of the starting noise, needs a matrix that wasn't published and is left out. The released weights load completely; a full run with the 4B model has not been tested yet.

<img src="../diagrams/lumiomini-relight.svg" alt="LumiOmini: change the lamps in a photo wiring diagram" width="100%">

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

`ZLD/conditioning`. Drag the lines instead of the photo, after [CannyDrag](https://arxiv.org/abs/2612.43825). Take an edge map of a picture, pull parts of it to where they should be, and let any edge ControlNet or edge-aware edit model redraw the picture. The drawing board is the one from [Drag Paths](video-and-audio-video.md#drag-paths). <!--zld-tags-->Added in pack 1.7.0.<!--/zld-tags-->

Three ways to bend the edges: around points, along one line (a sleeve, a horizon, a tail), or a whole region as one stiff piece. With `frames` above 1 you get the movement as an edge video for a video ControlNet. The paper continues with an optimisation built for Stable Diffusion 1.5; only its edge geometry is used here, because that works with current models.

<img src="../diagrams/drag-edges.svg" alt="Drag Edges (CannyDrag) wiring diagram" width="100%">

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

### OGFlow: move a contour exactly

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"><!--/zld-tags-->

`ZLD/latent`, `ZLD/sampling/samplers`. For small, exact shape changes in a photo: a jaw, a sleeve, a car's outline, the edge of a tree. After [OGFlow](https://arxiv.org/abs/2612.46507). Ordinary warping keeps the shape exact and smears the texture where it stretches; an edit model draws good texture and gets the shape wrong. Here the warp decides the shape. Every pixel of the photo then states what the result must average to where that pixel lands, and the image model only fills in the detail those statements leave open.

1. **OGFlow Warp:** draw the moves on the photo. A mask of the person or object keeps the background still.
2. **OGFlow Sampler:** samples an enlarged crop and fits every step to the photo.
3. **OGFlow Finish:** mixes the two and puts the crop back. Outside the edit region the photo stays the same to the pixel.

**It works with flow-matching image models that have a VAE**, such as Qwen-Image, FLUX, FLUX.2, Krea 2, MOSS and FIBO 2. The paper gets nearly the same quality from FLUX.1 Kontext, Qwen-Image Edit and SD3. Video models are refused.

The paper builds its moves from a 3D face model; here you draw them, which also covers everything that isn't a face. It is made for moves of a few pixels up to a few dozen. Light and shadow don't change. Tested on tiny random models, not yet on real checkpoints.

<img src="../diagrams/ogflow.svg" alt="OGFlow: move a contour exactly wiring diagram" width="100%">

**Example workflow:** [ogflow.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/ogflow.json)

---------------------

#### OGFlow Warp

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

The drawing board is the one from [Drag Paths](video-and-audio-video.md#drag-paths). Two neighbouring moves that cross would fold the surface; the node then stops and says so. <!--zld-tags-->Added in pack 1.7.1.<!--/zld-tags-->

**Example workflow:** [ogflow.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/ogflow.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| image | IMAGE | The photo to change. Around 1024 pixels on the longer side, as in the paper; larger works and takes longer. | — |
| vae | VAE | The VAE of the image model that fills in the detail. | — |
| drags | ZLD_DRAGS | Draw each move from where a contour is to where it should go. Several short moves along a contour shape it better than one. Shift + click pins a point that must stay. | — |
| width | 0–4096 (0) | Drawing board only. | 0 = the shape of the picture. |
| height | 0–4096 (0) | Drawing board only. | 0 = the shape of the picture. |
| strength | -3–3 (1) | Scales all moves. | 0.5 = half as far, -1 = the other way. |
| smoothing | 0–10000 (0) | 0 = the surface goes exactly through your moves. | Higher evens out uneven drawing and reaches a little less far. Paper: 512 with several hundred points. |
| enlarge | 0–4 (0) | How much larger the crop is when the model sees it. | 0 = automatic: 3, or 2 or 1 when the crop is large (paper: 3 or 2). |
| foreground | MASK, optional | What moves: the object or person, for example from SAM 3. What is behind it stays and is filled in where it comes into view. | Without it, the surface in the edit region stretches as one piece. |
| edit_region | MASK, optional | Only this area may change; everything else stays as it is, to the pixel. | Without it, a zone around the drawn moves is used. |
| background | IMAGE, optional | The same photo without the foreground, if you have one. Otherwise the area behind it is filled from its surroundings. | — |
| **outputs** | plan, latent, crop, warped, freedom, report | The plan for the other two nodes; the latent to start from; the enlarged crop, for edit models that take a reference picture; the photo with the plain warp; where the model may invent detail; and a summary. | — |

---------------------

#### OGFlow Sampler

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

Use a full schedule from 1 to 0. The paper uses 20 steps, guidance 2.5 and a plain prompt such as "a photograph of a person". <!--zld-tags-->Added in pack 1.7.1.<!--/zld-tags-->

**Example workflow:** [ogflow.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/ogflow.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| plan | OGFLOW_PLAN | From OGFlow Warp. | — |
| vae | VAE | The same VAE as in OGFlow Warp. | — |
| fit_every | 0–100 (1) | Steps between two fits to the photo. | 1 = every step (paper). Each one costs a VAE decode and encode; 2 or 3 is faster and lets the model drift a little. 0 = only at the end, in OGFlow Finish. |
| **outputs** | SAMPLER | For SamplerCustomAdvanced. | — |

---------------------

#### OGFlow Finish

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

Takes the sampler's latent directly; no VAE Decode in between. <!--zld-tags-->Added in pack 1.7.1.<!--/zld-tags-->

**Example workflow:** [ogflow.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/ogflow.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| plan | OGFLOW_PLAN | From OGFlow Warp. | — |
| vae | VAE | The same VAE as in OGFlow Warp. | — |
| latent | LATENT | The sampled latent. | — |
| **outputs** | IMAGE | The finished photo at its original size. | — |
