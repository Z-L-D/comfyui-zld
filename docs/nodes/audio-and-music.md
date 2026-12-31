# Audio and music

[All nodes](../../README.md#contents)

Audio guiders, music style transfer and spectrogram editing with image models.

---------------------

### Music style transfer (Stylus)

#### Audio to Mel Image / Mel Image to Audio

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/audio`. Turn audio into a mel-spectrogram picture that an image model can work on, and turn the picture back into audio. Settings follow Stylus and riffusion: 44.1 kHz mono, 512 mel bins from 0 to 10 kHz, 10 ms hop, loud parts dark, low frequencies at the bottom. The clip is centre-cropped to a square. Mel Image to Audio uses the phase of a reference recording, normally the content clip, which is what the paper does. <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

<img src="../diagrams/audio-mel.svg" alt="Audio to Mel Image / Mel Image to Audio wiring diagram" width="100%">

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

<img src="../diagrams/stylus-guider.svg" alt="Stylus Style Guider wiring diagram" width="100%">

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

Inside a [Ranged Guider](guidance.md#ranged-guider), Stylus ignores its window and injects on every step it is given. It has to own the first steps of the run, because it inverts the clean content latent, which only exists at the start; it then inverts over the whole run and samples only its own steps. Anywhere else it stops with an error that says so.

Feed the content clip's encoded mel picture as the sampler's latent. The sampler you pick is not used: the guider runs the inversion and the injected sampling itself. The paper uses Stable Diffusion 1.5, which goes through the same ComfyUI attention hook but was not part of the tests here. The node was tested on MOSS, Qwen-Image 2.1, LTX-2 and H3, where it can also be used as plain image or video style transfer. ACE-Step XL and YuE 2 don't pass their attention through ComfyUI's override hook on their own; the pack now bridges them (see the notes), so the injection works there too.

---------------------

### Selective CFG Guider

<!--zld-tags--><img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/guiders`. [Selective CFG](https://arxiv.org/abs/2509.19668) for zero-shot voice cloning: after the first steps, guide against a negative that drops **only** the reference (the speaker or timbre) and keeps the text, so the guidance strengthens the voice without pushing the words around. With a noise recording encoded as the negative's reference (Noise Reference Audio), this is [MM-Sonate](https://arxiv.org/abs/2601.01568)'s noise-negative trick. Nothing here is audio-specific: the same works for an image reference (see Noise Reference Image). <!--zld-tags-->Added before pack 1.0.0.<!--/zld-tags-->

<img src="../diagrams/selective-cfg-guider.svg" alt="Selective CFG Guider wiring diagram" width="100%">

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

<img src="../diagrams/melodia-guider.svg" alt="Melodia Guider wiring diagram" width="100%">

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

<img src="../diagrams/region-edit-guider.svg" alt="Region Edit Guider wiring diagram" width="100%">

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

<img src="../diagrams/timed-prompt-guider.svg" alt="Timed Prompt Guider wiring diagram" width="100%">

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

<img src="../diagrams/noise-reference-image.svg" alt="Noise Reference Image wiring diagram" width="100%">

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

<img src="../diagrams/spectrogram-bridge.svg" alt="Spectrogram Image Bridge wiring diagram" width="100%">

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

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"><!--/zld-tags-->

`ZLD/audio`. A lead sheet is a song's vocal melody with its chord symbols and the words on the notes. [Audio-to-lead-sheet](https://arxiv.org/abs/2612.28192) transcribes a recording into one, in a Humdrum **kern format; its transcription model is not public. These nodes read lead sheets and turn them into what YuE 2 and ACE-Step take. **Lead Sheet From Kern** reads the paper's format. **Lead Sheet From ABC + Lyrics** reads an ABC score, for example from the native **SheetSage 2 Audio to ABC** node, and lays your lyrics on its melody one syllable per note. Together with SheetSage that turns a recording and its words into a lead sheet.

**Lead Sheet To ABC** writes the score in the same layout as ComfyUI's SheetSage 2 writer, the layout YuE 2 Generate Music and ACE Music Flash read as their score: a Vocal and an Ins voice, chord symbols on the Vocal voice, four-bar groups, and empty bars as `Z`. Notes are spelled and split by the same native routines. **Lead Sheet To Music Prompt** gives the lyrics as lines with `[section]` tags, plus BPM, duration, time signature and key, in the values **TextEncodeAceStepAudio1.5** takes. Link timesignature and keyscale to its dropdowns.

Church modes map to the major or minor key with the same signature, since the score vocabulary has only those two. Chords outside it are reduced to the nearest one it has (add9 → major, maj9 → maj7), and the report counts them. Checks: all 100 lead sheets of the paper's evaluation set go to ABC and back with every note's pitch, onset and length and every chord unchanged; a score from the native SheetSage 2 writer reads back with its melody, chords and section labels.

<img src="../diagrams/lead-sheets.svg" alt="Lead sheets wiring diagram" width="100%">

**Example workflow:** [lead-sheets.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/lead-sheets.json)

---------------------

#### Lead Sheet From Kern

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="ZLD original" src="https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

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

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="ZLD original" src="https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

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

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="ZLD original" src="https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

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

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="ZLD original" src="https://img.shields.io/badge/ZLD-original-7b3fe4?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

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

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"> <img alt="node v1.0.0" src="https://img.shields.io/badge/node%20version-1.0.0-57606a?style=flat-square"><!--/zld-tags-->

`ZLD/sampling/samplers` and `ZLD/latent`. Fills long gaps in music by listening to similar places in the same recording, after SimDPS ([paper](https://zenodo.org/records/25466492), ISMIR 2026). Ordinary inpainting invents a passage that fits the edges; this also asks how the piece continued the last time it sounded like this. It works on pictures and video as well: there the search runs along the axes in which the mask changes. <!--zld-tags-->Added in pack 1.5.0.<!--/zld-tags-->

1. **Similarity Gap** marks the gap in seconds and lists the best matching places. Its `copied` output fills the gap with the best match directly. Listen to that first: when the music repeats closely, a plain copy can be all you need.
2. **Similarity-Guided Inpaint Sampler** samples the gap. With 15 matches it follows only their shared coarse rhythm, early in the run, and leaves the rest to the model. With one match it follows that passage closely.

The paper's mode sends gradients through the model, which needs roughly the memory of training; that suits music models such as ACE-Step 1.5. The fast mode needs none, for video and large image models, and is chosen by itself where ComfyUI's model code cannot be differentiated (YuE 2, LTX-2). The paper uses 100 steps; `limit` makes shorter schedules safe. Tested on tiny random models, not yet on real checkpoints.

<img src="../diagrams/similarity-inpaint.svg" alt="Similarity-Guided Inpaint Sampler wiring diagram" width="100%">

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

<!--zld-tags--><img alt="NEW" src="https://img.shields.io/badge/NEW-2ea043?style=flat-square"><!--/zld-tags-->

`ZLD/utils`. Meta's [Stem Fission](https://github.com/facebookresearch/stem-fission) models (MIT) inside ComfyUI: split a song into vocals, drums, bass and the rest, or take the room out of a voice. Dry vocals make a better reference for voice, lip-sync and audio-driven video.

Download the folder of the model you want from [facebook/stem-fission](https://huggingface.co/facebook/stem-fission) into `models/stem_fission`. No extra Python packages are needed. The small model gives the same result as Meta's own code; the large one uses the same code and has not been run here.

<img src="../diagrams/stem-fission.svg" alt="Stem Fission: a song in parts wiring diagram" width="100%">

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

<img src="../diagrams/ace-lyric-length.svg" alt="ACE Lyric Length wiring diagram" width="100%">

**Example workflow:** [ace-lyric-length.json](https://github.com/Z-L-D/comfyui-zld/blob/main/example_workflows/ace-lyric-length.json)

| Parameter | Range (default) | What it controls | Raising / lowering, on / off |
|---|---|---|---|
| caption | text (empty) | The style text of the song. | — |
| lyrics | text (empty) | The lyrics, with [verse] and [chorus] tags. | — |
| seconds | 0–1200 (180) | Length of the song, to judge the pace. | — |
| max_characters | 4096–12288 (8192) | How much of the caption and lyrics the planner may read. ComfyUI stops at 4096 and drops the rest without a word. | — |
| clip | CLIP, optional | ACE Music Flash's text encoder. The returned one reads max_characters; connecting it also gives exact counts. | — |
| **outputs** | clip, report, fits, caption, lyrics | The text encoder with the higher limit, the report, whether the song fits, and both texts passed through. | — |
