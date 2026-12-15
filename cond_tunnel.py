# cond_tunnel.py
#
# Conditioning built from inside the text encoder.
#
#   V2V-Zero (arXiv 2605.12271): a diffusion model whose text encoder is a VLM
#   (Qwen-Image 2.1: Qwen3-VL-8B; MiniMax H3: Qwen3-VL) can be prompted with a
#   picture instead of words. The final-layer hidden states at the image
#   tokens, optionally followed by the VLM's own greedy "reasoning" about the
#   image (teacher-forced back through the encoder), replace the prompt
#   embedding. The paper's "page" is the instruction rendered as an image.
#
#   Intermediate-layer guidance (arXiv 2606.30262): early in sampling,
#       c~ = c_final + lambda * LN_final(c_layer_k)      (k = 1, lambda = 0.2)
#   i.e. add the (final-normed) output of an early encoder block to the
#   prompt embedding, then switch back to c_final at t*, the first step where
#   the change of the x0 prediction stops growing:
#       D_t = |x0_t - x0_{t-1}|^2,   t* = first t with D_t - D_{t-1} <= 0.

import numbers

import torch

import comfy.samplers

from .guidance_utils import schedule_position, no_prefix_cache

LOG = "[ZLD]"

V2V_MODES = ["image states only", "image states + reasoning", "full sequence"]
V2V_DEFAULT_MODE = "image states + reasoning"   # paper ablation: 86.8% vs 71.6% for image states only
DEFAULT_INSTRUCTION = "Generate an image that matches this picture."


# ----------------------------------------------------------------------------
# page rendering
# ----------------------------------------------------------------------------

def render_page(text, width=768, height=768, font_size=32, margin=32):
    """Render text as black-on-white page -> IMAGE [1, H, W, 3] (paper: 32 px font)."""
    from PIL import Image, ImageDraw, ImageFont
    img = Image.new("RGB", (width, height), "white")
    d = ImageDraw.Draw(img)
    font = None
    for name in ("DejaVuSans.ttf", "Arial.ttf", "LiberationSans-Regular.ttf"):
        try:
            font = ImageFont.truetype(name, font_size)
            break
        except Exception:
            continue
    if font is None:
        try:
            font = ImageFont.load_default(size=font_size)
        except Exception:
            font = ImageFont.load_default()
    words, lines, cur = text.split(), [], ""
    for w in words:
        t = (cur + " " + w).strip()
        if d.textlength(t, font=font) <= width - 2 * margin:
            cur = t
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    y = margin
    for line in lines:
        d.text((margin, y), line, fill="black", font=font)
        y += int(font_size * 1.3)
        if y > height - margin:
            break
    import numpy as np
    return torch.from_numpy(np.array(img).astype("float32") / 255.0)[None]


# ----------------------------------------------------------------------------
# V2V-Zero
# ----------------------------------------------------------------------------

def _inner_te(clip):
    te = clip.cond_stage_model
    name = getattr(te, "clip", None)
    return getattr(te, name, None) if name else None


def _tokens_of(tokens):
    for k, v in tokens.items():
        if isinstance(v, list) and v and isinstance(v[0], list):
            return k, [t for batch in v for t in batch]
    return None, []


class capture_spans:
    """
    Record where image embeddings land in the encoder input of any ComfyUI LLM text
    encoder (Gemma 3 for LTX-2, Qwen3.5 for MOSS, Qwen3-VL ...): every module with a
    process_tokens method is wrapped for the duration of the encode.
    """

    def __init__(self, clip):
        self.clip = clip
        self.spans = []
        self.total = None
        self._saved = []

    def __enter__(self):
        mods = [m for m in self.clip.cond_stage_model.modules() if hasattr(m, "process_tokens")]
        for m in mods:
            orig = m.process_tokens

            def wrapped(tokens, device, _orig=orig):
                res = _orig(tokens, device)
                try:
                    embeds, info = res[0], res[3]
                    sp = [(e["index"], e["size"]) for e in info if e.get("type") == "image"]
                    if sp:
                        self.spans = sp
                        self.total = int(embeds.shape[1])
                except Exception:
                    pass
                return res

            self._saved.append((m, "process_tokens" in m.__dict__, m.__dict__.get("process_tokens")))
            m.process_tokens = wrapped
        return self

    def __exit__(self, *a):
        for m, had, old in self._saved:
            if had:
                m.process_tokens = old
            else:
                try:
                    del m.process_tokens
                except AttributeError:
                    pass
        return False


def _image_rows(clip, tokens, cond_len, captured=None):
    """Rows of the image tokens in the final conditioning, or None."""
    inner = _inner_te(clip)
    spans = list(getattr(inner, "image_spans", []) or [])
    if not spans and captured is not None and captured.spans:
        dropped = max(0, (captured.total or cond_len) - cond_len)     # encoders that trim (LTX-2) trim from the left
        rows = []
        for start, size in captured.spans:
            rows.extend(r for r in range(start - dropped, start - dropped + size) if 0 <= r < cond_len)
        return rows or None
    if not spans:
        return None
    _, flat = _tokens_of(tokens)
    n_img = sum(1 for t in flat if isinstance(t[0], dict) and t[0].get("type") == "image")
    total = len(flat) - n_img + sum(s for _, s in spans)
    dropped = max(0, total - cond_len)
    rows = []
    for start, size in spans:
        a = start - dropped
        rows.extend(r for r in range(a, a + size) if 0 <= r < cond_len)
    return rows or None


def _count_tokens(clip, text):
    try:
        t = clip.tokenize(text, skip_template=True)
    except TypeError:
        t = clip.tokenize(text)
    _, flat = _tokens_of(t)
    return sum(1 for x in flat if isinstance(x[0], numbers.Integral))


def _tokenize_with_image(clip, text, image, keep_vision=True, extra_template_tail=""):
    kw = {"images": [image[i:i + 1] for i in range(image.shape[0])]}
    if keep_vision:
        kw["keep_vision"] = True
    if extra_template_tail:
        try:
            import comfy.text_encoders.qwen_image21 as Q21
            vb = getattr(Q21, "VISION_BLOCK", None)
            if vb is not None:
                refs = " ".join("<image{}>{}".format(i + 1, vb) for i in range(image.shape[0]))
                tail = extra_template_tail.replace("{", "{{").replace("}", "}}")
                kw["llama_template"] = Q21.T2I_TEMPLATE.replace("{}", refs + "{}", 1) + tail
        except Exception:
            pass
    tok = getattr(clip, "tokenizer", None)
    if "Gemma" in type(tok).__name__:
        # LTX-2's Gemma tokenizer skips its chat template (and so the image slot) unless told otherwise
        kw["skip_template"] = False
    if "llama_template" not in kw and type(tok).__name__.startswith("MOSSImage"):
        # MOSS's conditioning template has no vision block, so images would be dropped: add one per image
        vb = "<|vision_start|><|image_pad|><|vision_end|>"
        kw["llama_template"] = ("<|im_start|>user\n" + vb * image.shape[0] + "{}<|im_end|>\n<|im_start|>assistant\n<think>\n"
                                + extra_template_tail.replace("{", "{{").replace("}", "}}"))
    try:
        return clip.tokenize(text, **kw)
    except TypeError:
        kw.pop("keep_vision", None)
        kw.pop("llama_template", None)
        return clip.tokenize(text, **kw)


def v2v_zero_encode(clip, image, instruction, mode, reasoning_tokens, seed=0, keep_template=False, visual_dropout=0.0,
                    norm_match=None, report=None):
    tokens = _tokenize_with_image(clip, instruction, image)
    reasoning = ""
    if mode == "image states + reasoning" and reasoning_tokens > 0:
        try:
            ids = clip.generate(tokens, do_sample=False, max_length=int(reasoning_tokens), seed=seed)
            reasoning = clip.decode(ids)
            if isinstance(reasoning, (list, tuple)):
                reasoning = reasoning[0]
            reasoning = reasoning.split("</think>")[-1].strip()
            print(f"{LOG}[V2V-Zero] reasoning ({len(reasoning)} chars): {reasoning[:160]!r}")
        except Exception as e:
            print(f"{LOG}[V2V-Zero] this text encoder cannot generate ({type(e).__name__}: {e}); "
                  f"using image states only.")
            reasoning = ""
        if reasoning:
            q21 = getattr(_inner_te(clip), "image_spans", None) is not None
            if q21:
                tokens = _tokenize_with_image(clip, instruction, image, extra_template_tail=reasoning)
            else:
                # Gemma 3 (LTX-2) / Qwen3.5 (MOSS): the reasoning follows the instruction in the user turn;
                # every row after the image is kept
                tokens = _tokenize_with_image(clip, instruction + "\n" + reasoning, image)
    if keep_template or visual_dropout > 0 or norm_match is not None:
        return _v2v_select(clip, tokens, image, instruction, reasoning, mode, keep_template, visual_dropout, seed, norm_match, report)
    with capture_spans(clip) as cap:
        cond = clip.encode_from_tokens_scheduled(tokens)
    if mode == "full sequence":
        return cond
    out = []
    for emb, d in cond:
        rows = _image_rows(clip, tokens, emb.shape[1], cap)
        if rows is None:
            print(f"{LOG}[V2V-Zero] could not locate image tokens for this encoder; keeping the full sequence.")
            out.append([emb, d])
            continue
        if reasoning:
            n_r = _count_tokens(clip, reasoning)
            last_img = max(rows)
            if cap.spans and getattr(_inner_te(clip), "image_spans", None) is None:
                tail_start = last_img + 1
            else:
                tail_start = max(last_img + 1, emb.shape[1] - n_r)   # template ends at "assistant\n": the tail is the reasoning
            rows = rows + list(range(tail_start, emb.shape[1]))
        idx = torch.tensor(sorted(set(rows)), device=emb.device, dtype=torch.long)
        d = dict(d)
        d.pop("attention_mask", None)
        d.pop("image_slots", None)
        out.append([emb[:, idx], d])
        print(f"{LOG}[V2V-Zero] conditioning = {idx.numel()} rows "
              f"({len(rows) - (emb.shape[1] - tail_start if reasoning else 0)} image"
              + (f" + {emb.shape[1] - tail_start} reasoning" if reasoning else "") + ")")
    return out


def _v2v_select(clip, tokens, image, instruction, reasoning, mode, keep_template, visual_dropout, seed, norm_match, report):
    """Row selection by row kind (AGPR additions): template rows kept on request, visual-token dropout, norm match."""
    from . import agpr
    with agpr.TunnelCapture(clip, norm_match) as cap:
        cond = clip.encode_from_tokens_scheduled(tokens)
    if not cap.spans:
        print(f"{LOG}[V2V-Zero] could not locate image tokens for this encoder; keeping the full sequence.")
        return cond
    kinds = agpr.row_kinds(tokens, cap)
    rows = [r for r, (k, _) in enumerate(kinds) if k != "pad"]
    if mode != "full sequence":
        if reasoning:
            instr = set(agpr.locate_text(kinds, agpr.text_ids(clip, instruction)))
        else:
            instr = set(agpr.find_text_rows(clip, kinds, instruction, _tokenize_with_image(clip, "", image)))
        reas = set(agpr.locate_text(kinds, agpr.text_ids(clip, reasoning))) if reasoning else set()
        if reasoning and not reas:      # fall back to the original rule: everything after the image
            last = max(r for r, (k, _) in enumerate(kinds) if k in agpr.MEDIA_TYPES)
            reas = {r for r in rows if r > last and kinds[r][0] == "text"} - instr
        keep = []
        for r in rows:
            k = kinds[r][0]
            if k in agpr.MEDIA_TYPES or r in reas:
                keep.append(r)
            elif keep_template and k == "text" and r not in instr:
                keep.append(r)
        rows = keep
    rows = agpr.media_dropout(rows, kinds, visual_dropout, seed)
    out = agpr.select_conditioning(cond, cap, rows)
    msg = f"conditioning = {agpr.fmt_counts(agpr.count_kinds(kinds, rows))} rows" + (" (template kept)" if keep_template else "")
    if cap.applied:
        msg += f"; image rows rescaled x{cap.applied:.3g}"
    print(f"{LOG}[V2V-Zero] {msg}")
    if report is not None:
        report.append(msg)
    return out


# ----------------------------------------------------------------------------
# Intermediate-layer text guidance
# ----------------------------------------------------------------------------

def _encode_layer(clip, text, layer_1based):
    c = clip.clone()
    c.clip_layer(int(layer_1based) - 1)      # ComfyUI counts block outputs from 0
    mods = [m for m in c.cond_stage_model.modules() if hasattr(m, "layer_norm_hidden_state")]
    saved = [(m, m.layer_norm_hidden_state) for m in mods]
    try:
        for m in mods:
            m.layer_norm_hidden_state = True    # LN_final applied to the intermediate output
        return c.encode_from_tokens_scheduled(c.tokenize(text))
    finally:
        for m, v in saved:
            m.layer_norm_hidden_state = v


def ir_encode(clip, text, layer, lam):
    final = clip.encode_from_tokens_scheduled(clip.tokenize(text))
    early = _encode_layer(clip, text, layer)
    mixed = []
    for (ef, df), (eh, dh) in zip(final, early):
        if ef.shape != eh.shape:
            raise ValueError(f"intermediate-layer output {tuple(eh.shape)} does not match the conditioning "
                             f"{tuple(ef.shape)}; this text encoder post-processes its hidden states "
                             f"(e.g. LTX-2's multi-layer Gemma features), so layer mixing is not defined for it.")
        if torch.equal(ef, eh):
            print(f"{LOG}[IRGuidance] layer {layer} output equals the final conditioning; this encoder ignores "
                  f"layer selection (c~ = (1 + lambda) c).")
        mixed.append([ef + lam * eh.to(ef.dtype), dict(df)])
    return final, mixed


class IRGuidanceGuider(comfy.samplers.CFGGuider):
    """CFG with the positive swapped: c~ (positive_ir) until t*, then c_final (positive)."""

    def __init__(self, model_patcher, switch_mode, max_fraction, min_steps):
        super().__init__(model_patcher)
        self.switch_mode = switch_mode
        self.max_fraction = max_fraction
        self.min_steps = min_steps
        self._reset()

    def _reset(self):
        self.prev_x0 = None
        self.prev_D = None
        self.switched = False
        self.switch_step = None
        self.last_step = None
        self.last_sigma = None

    def predict_noise(self, x, timestep, model_options={}, seed=None):
        s = float(timestep.flatten()[0]) if isinstance(timestep, torch.Tensor) else float(timestep)
        if self.last_sigma is not None and s > self.last_sigma + 1e-6:
            self._reset()
        self.last_sigma = s
        step, total, first = schedule_position(timestep, model_options)
        frac = step / total if step is not None else 0.0
        if not self.switched and (frac >= self.max_fraction):
            self.switched, self.switch_step = True, step
            print(f"{LOG}[IRGuidance] switched to the final-layer prompt at step {step}/{total} (max fraction)")
        pos = self.conds.get("positive") if self.switched else self.conds.get("positive_ir", self.conds.get("positive"))
        out = comfy.samplers.sampling_function(self.inner_model, x, timestep, self.conds.get("negative"), pos,
                                               self.cfg, model_options=no_prefix_cache(model_options), seed=seed)
        if first and step is not None and step != self.last_step and not self.switched and self.switch_mode == "adaptive":
            if self.prev_x0 is not None and self.prev_x0.shape == out.shape:
                D = float((out.float() - self.prev_x0.float()).pow(2).sum())
                if self.prev_D is not None and step >= self.min_steps and D - self.prev_D <= 0:
                    self.switched, self.switch_step = True, step + 1
                    print(f"{LOG}[IRGuidance] t* reached (D stopped growing): final-layer prompt from step {step + 1}/{total}")
                self.prev_D = D
            self.prev_x0 = out.detach()
            self.last_step = step
        return out
