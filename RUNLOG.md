# ZLD run-log interface (schema 1)

A small, file-based contract that lets a ComfyUI node report what it actually did during a sampling run, and lets an external tool (the comfy-compare batch runner, or anything else) collect those numbers without plugins, sockets or extra ports. It works with any ComfyUI install that serves its output folder through the standard `/view` endpoint.

- **Producer:** a node with a `log_tag` input. comfyui-zld implements it in `runlog.py`.
- **Consumer:** reads the log back through `/view`. comfy-compare implements it in `compare.py`.
- **Transport:** one JSON Lines file per tag in ComfyUI's output folder.

This document is self-contained: a node pack or a runner can implement either side from it alone.

## 1. Files

| Item | Rule |
|---|---|
| Folder | `<ComfyUI output directory>/zld_runs/` |
| File | `<tag>.jsonl`, UTF-8, one JSON object per line, append-only |
| Tag | The node's `log_tag` input after sanitising (section 2). Empty tag = the node writes nothing. |
| Rows per run | Each logging node writes **one row per sampling run** (a two-stage workflow writes two rows per node). Several nodes may share one tag and one file; the `node` field tells them apart. |
| Size cap | A producer stops appending to a file once it is larger than 32 MiB. |
| Read path | `GET /view?filename=<tag>.jsonl&subfolder=zld_runs&type=output` |

## 2. Tag sanitising

Producer and consumer must apply exactly the same function, so that both compute the same file name:

1. Strip leading and trailing whitespace.
2. Replace every character that is not ASCII `A–Z a–z 0–9 . _ -` with `_`.
3. Replace `..` with `_` repeatedly until none is left.
4. Strip leading `.` and `_`.
5. Cut to 120 characters.
6. If the result is empty, nothing is logged.

Examples: `nodes.h3.estra-d0.1` → unchanged; `../../etc/passwd` → `etc_passwd`; `/abs/path` → `abs_path`.

Reference implementation (Python):

```python
def safe_tag(tag):
    t = "".join(c if (c.isascii() and (c.isalnum() or c in "-_.")) else "_" for c in str(tag or "").strip())
    while ".." in t:
        t = t.replace("..", "_")
    return t.lstrip("._")[:120]
```

The producer additionally resolves the final path and refuses to write unless its parent directory is exactly `output/zld_runs`.

## 3. Row schema

| Field | Type | Required | Meaning |
|---|---|---|---|
| `schema` | int | yes | Interface version, currently `1`. Consumers ignore rows with a higher major schema they don't know. |
| `node` | string | yes | Node class key, e.g. `ESTRASparseAttention`. Rows without it are treated as `QUASARSparseAttention` (pre-schema logs). |
| `tag` | string | yes | Sanitised tag. |
| `time` | string | yes | Local time `YYYY-MM-DD HH:MM:SS` when the row was written. |
| `headline` | string ≤ 2000 chars | yes | The one-line summary the node also prints to the console. |
| `compute_fraction` | float 0–1 | no | Share of the node's full computation that actually ran. 1.0 = nothing skipped. This is the common "work saved" column across nodes; omit it when the idea doesn't apply (search, calibration). |
| `metrics` | object of number / string / bool / null | no | Flat numbers for this run. **Integers are counts** (summed across rows by consumers). **Floats are rates or averages** (averaged). Strings and bools: last value wins. |
| `settings` | object | no | The node's effective settings for this run. |
| `events` | array of objects | no | Per-step decisions, at most 400; `events_dropped` = how many were cut. |
| *other keys* | any JSON | no | Node-specific extras (QUASAR keeps its older top-level fields here). |

Values are plain JSON: tensors become numbers or lists, NaN and ±inf become `null`, strings are cut at 2000 characters, nesting is limited to 6 levels.

Example row:

```json
{"schema": 1, "node": "GroupedResidualCache", "tag": "nodes.h3.liteca-i3-o1", "time": "2026-12-12 12:05:41",
 "headline": "[ZLD][ResidualCache] 12 of 30 model calls skipped the blocks (4 groups, order 1); cache peak 210.0 MiB",
 "compute_fraction": 0.6, "metrics": {"calls_full": 18, "calls_skipped": 12, "cache_peak_mib": 210.0, "lambda_mean": 0.94},
 "settings": {"groups": 4, "interval": 3, "warmup": 3, "final": 1, "order": 1, "calibrate": true, "lambda_max": 1.5}}
```

## 4. Producer contract

1. Add an **optional** `log_tag` STRING input (default empty), so existing workflows load unchanged.
2. Count during the run; write once at the **end of each sampling run**. Use the most reliable end signal available:
   - Model patches: an `OUTER_SAMPLE` wrapper on the patched ModelPatcher. It runs around the whole sampling call and fires even if sampling raises.
   - Guiders: the end of `inner_sample`.
   - Samplers: the end of `sample`.
   - Helpers used by a host sampler (Search Recycler): the host calls the helper's flush at its own run end.
3. Reset the counters at the start of each run, so two runs never merge into one row.
4. Never raise from logging. Catch every error, print one line and continue sampling.
5. Never write outside `output/zld_runs/`. Never read the log back inside the node.
6. Exceptions, both in comfyui-zld: Speed Error Probe takes the `compute_fraction` of other nodes that logged under its tag **in the same queued prompt** from `runlog.RECENT` (in memory, not from the file). Speed Pareto View is a viewer: it reads `SpeedErrorProbe` rows back from `output/zld_runs/` (only `*.jsonl` files directly in that folder, matched by tag pattern) to draw its plot.

Minimal producer, using comfyui-zld's helper:

```python
from .runlog import emit, attach_flush, tag_input

# INPUT_TYPES:   "optional": {"log_tag": tag_input()}
def patch(self, model, strength, log_tag=""):
    m = model.clone()
    st = MyState(strength)
    ...  # install the patch; st counts work done vs skipped
    if log_tag:
        attach_flush(m, "zld_mynode", st.reset,
                     lambda: emit(log_tag, "MyNode", st.headline(),
                                  compute_fraction=st.done / max(1, st.total),
                                  metrics={"calls": st.total, "calls_skipped": st.total - st.done},
                                  settings={"strength": strength}))
    return (m,)
```

## 5. Consumer contract

1. **Assign tags.** For each test variant, set every `log_tag` input of the nodes it adds to `safe_tag("<suite>.<model>.<variant>")`. A hand-written value other than `""`, `"auto"` or `"x"` is kept as is.
2. **Find new rows.** Before queueing a job, fetch the log and count its lines. After the job, fetch it again and parse only the lines past that count: those rows belong to this job. A missing file (HTTP 404) means zero lines.
3. **Merge a job's rows** per node:
   - `headline`s joined with ` / `.
   - `compute_fraction` averaged.
   - `metrics` merged: integers summed, floats averaged.
   - `events` counted.
   - The job's overall `compute_fraction` is the product over its nodes. Stacked savings compound, roughly.
4. **Report.** comfy-compare reports the merged rows like this:
   - banner line per node: `node <Name>: computed X% | <headline>`
   - `runs.csv` columns: `compute_fraction`, `node_headlines`, `node_metrics` (JSON)
   - `sweep.csv` / `sweep.html`: one `<Node>.<metric>` column per numeric metric, averaged over the variant's jobs, next to speed-up and PSNR/SSIM against the baseline.
5. Consumers must tolerate:
   - unknown fields
   - missing optional fields
   - rows from nodes they don't know (report the headline and the metrics generically)

## 6. Nodes that implement schema 1 (comfyui-zld)

| Node | Run end signal | compute_fraction | Key metrics | Events |
|---|---|---|---|---|
| QUASAR Sparse Attention | OUTER_SAMPLE | kept key blocks, weighted by sparse vs dense calls | calls_sparse, calls_dense, kept_fraction, probe_rel_err, probe_rel_err_no_recovery, probe_kept_mass | — (probe by phase/layer as extras) |
| ESTRA Sparse Attention | OUTER_SAMPLE | (sparse·density + dense) / calls | calls_sparse, calls_dense, density, check_rel_err(_max), checks | — |
| Grouped Residual Cache (LiteCa) | OUTER_SAMPLE | full calls / all calls | calls_full, calls_skipped, cache_peak_mib, lambda_mean/min/max, groups_uncacheable | — |
| Checkerboard Splat Sampler | OUTER_SAMPLE | image tokens computed / total | steps, steps_sparse, tokens_computed_fraction, forecast_err_mean/max, wakes, kv_*, ref_steps*, key_sparse_calls | — |
| Splat Tokens | OUTER_SAMPLE | video tokens computed / full | steps, steps_merged, tokens_computed_fraction | — |
| LTX-2 Audio-Visual Cache | OUTER_SAMPLE | — (only the audio stream is skipped) | calls, calls_audio_skipped, audio_skipped_fraction, freezes, first_freeze_sigma | one per freeze: sigma, delta, branch |
| RA-CFG Cache Guider | end of inner_sample | full calls / calls | calls, calls_full, rho, err_scale_cond/uncond | — |
| NR-SMC Sampler | end of sample | — | particles, steps, checks, resamplings, recycled, best_particle, best/mean_final_score, min_ess | one per check: step, sigma, ess, scores, resampled, ancestors |
| Search Recycler | flushed by its host (NR-SMC, Seed Pruning) | — | repairs, repairs_ok | one per repair: sigma, ok, prompt or error |
| VMG Calibrate | end of calibration | — | w_const, levels, w_min, w_max, unreliable | one per level: sigma, w |
| LiveSeed Calibrate | end of sample | — | candidates, best_candidate, best/mean_score, pools_in_profile, attention_calls_per_forward, readings_per_candidate | one per candidate: score |
| Speed Timer | OUTER_SAMPLE | — | sample_s, model_calls, peak_vram_mib | — |
| Speed Error Probe | when it executes (after sampling) | product of the per-node mean compute_fraction of the other nodes that logged under its tag in this prompt | role, sample_s, model_calls, peak_vram_mib, baseline_s, speedup, latent_* / latent1_* errors, img_*, aud_* (section 9) | — (`notes` extra: why a number is missing) |

## 7. Security notes

- **Writes:** only `output/zld_runs/<sanitised>.jsonl`, append only, capped at 32 MiB per file. The tag cannot contain a path separator or `..`, and the resolved path is checked. Nothing is written without a tag.
- **References:** Speed Error Probe writes `output/zld_speedref/<sanitised name>.safetensors` (same name rule and path check as tags) and loads them with safetensors only. A video reference holds the final latent plus up to 16 uint8 frames; audio is stored as float16 (≤ 10 min).
- **Nothing executes:** rows are plain JSON. No pickle, eval or imports run on either side.
- **Visibility:** logs live in the output folder, which ComfyUI already serves through `/view` to anyone who can reach the server, just like the generated images and their embedded prompts. Search Recycler rows contain the repaired prompt text. If your server is reachable from other machines (`--listen`), treat the logs as being as public as your outputs.
- **Disk:** a workflow can create many tags, as it can already save many images. Clear `output/zld_runs/` like any output folder.
- **Consumer side:** the consumer reads only through `/view`, which refuses paths outside the output folder (checked: `../` subfolders return 404). It writes only into its own results folder, and the HTML reports escape every value.

## 8. Versioning

`schema` changes only when an existing field changes meaning. Adding fields, metrics or nodes does not change it.

## 9. Speed / error rows (Speed Error Probe)

The common currency for speed nodes: one `SpeedErrorProbe` row per run, comparing the run with a stored full-compute reference of the same prompt, seed and size (`output/zld_speedref/<name>.safetensors`, tensors only).

| Metric | Meaning | Better |
|---|---|---|
| role | `reference` (this run was stored as the reference) or `measure` | — |
| sample_s, model_calls, peak_vram_mib | from Speed Timer(s) on the same tag in the same prompt, summed over stages (peak = max) | lower |
| baseline_s, speedup | the reference run's sample_s, and baseline_s / sample_s | higher speedup |
| latent_rel_l2 | ‖x − x_ref‖ / ‖x_ref‖ on the final latent (first part; `latent1_*` = second part of an AV latent) | lower |
| latent_cos, latent_psnr | cosine similarity; PSNR over the reference's value range (99 = identical) | higher |
| latent_low_rel, latent_high_rel | the relative error of the 4×4-average-pooled latent, and of the remainder | lower |
| latent_worst_frame_rel | worst per-frame relative error (video latents) | lower |
| img_psnr, img_ssim, img_worst_ssim, img_mad_pct, img_frames | decoded frames (≤ 16 evenly spaced, ≤ 1024 px long side): PSNR (capped at 99), luma SSIM (11-tap Gaussian), worst frame, mean abs diff in % | higher / higher / higher / lower |
| aud_snr_db, aud_spec_db, aud_seconds | waveform SNR; mean |dB| difference of STFT magnitudes (2048/512) within 80 dB of the loudest bin | higher / lower |

A reference row counts as speedup 1, compute_fraction 1, error 0 on plots. Consumers average a tag's rows (floats averaged, as in section 5).

