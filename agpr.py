# agpr.py
#
# AGPR: prompting diffusion models with pictures (and sound) through their own text encoder.
#
# The generator only ever reads the hidden states of its language-model text encoder at a fixed tap. If an image
# (or audio clip) is turned into input embeddings that the same language model can read, the states that come out
# are, to the generator, just another prompt. No adapter, no training.
#
# This module holds the shared machinery and four tools:
#
#   TunnelCapture       wraps the encoder's process_tokens: records where media rows land, the attention mask, the
#                       median norms of media vs text input rows, and can rescale media rows before the LM
#                       ("norm match", the connector-rescale fix suggested by arXiv 2612.15170).
#   row_kinds / select  maps every encoder input row to image / audio / text (with its token id) / pad, so a
#                       conditioning can keep exactly the rows asked for: media, chat-template rows (attention
#                       sinks, see 2607.19139 and the Latent Scaffolding posts), instruction, reasoning.
#   conduit_probe       one encode with per-block forward hooks: residual norm and relative update of the media rows
#                       vs the text rows, block by block. Flags a stall (media residual stuck far below text) and
#                       suggests the norm-match factor. Values for "stalled" are ours; the paper gives none.
#   VLSplice            puts a donor Qwen3-VL vision tower (+ DeepStack mergers) in front of a text-only Qwen3
#                       encoder (Z-Image: Qwen3-4B, FLUX.2 Klein: Qwen3-4B / 8B). The generator keeps reading its
#                       own LM; only the input embeddings at the image positions are foreign. This is the
#                       "VL splice" of the Latent Scaffolding blog (somepago, Mar 2026), which reports qualitative
#                       Z-Image results and no code; RoPE, DeepStack and tap handling are not stated there, so all
#                       three are switches here.
#   LTX media prompt    LTX-2.x on Gemma 4 12B (LTX-2.5) takes raw audio and video in its encoder; Gemma 3 (LTX-2.0,
#   + split route       2.3) takes images. LTX projects the encoder output into separate video and audio streams, so
#                       split_route() builds the processed context with the video stream from one conditioning and
#                       the audio stream from another (e.g. a sound prompt steering only the soundtrack).

import math
import numbers

import torch

from .cond_tunnel import _inner_te, _tokens_of

LOG = "[ZLD]"
MEDIA_TYPES = ("image", "audio")
VISION_BLOCK = "<|vision_start|><|image_pad|><|vision_end|>"
IMAGE_PAD_ID = 151655


# ----------------------------------------------------------------------------
# capture
# ----------------------------------------------------------------------------

def _median_norm(x):
    if x.numel() == 0:
        return None
    return float(x.float().norm(dim=-1).median())


class TunnelCapture:
    """
    Context manager around every process_tokens of a CLIP object.

    rescale: None (record only), "auto" (scale media rows to the median norm of the text rows) or a float.
    After the encode: spans [(index, size, type)], total rows, mask (list of 0/1), text/media median input norms,
    and the factor that was applied.
    """

    def __init__(self, clip, rescale=None, types=MEDIA_TYPES):
        self.clip = clip
        self.rescale = rescale
        self.types = set(types)
        self.spans = []
        self.total = None
        self.mask = None
        self.text_norm = None
        self.media_norm = None
        self.applied = None
        self._saved = []

    def __enter__(self):
        mods = [m for m in self.clip.cond_stage_model.modules() if hasattr(m, "process_tokens")]
        for m in mods:
            orig = m.process_tokens

            def wrapped(tokens, device, *a, _orig=orig, **k):
                res = _orig(tokens, device, *a, **k)
                try:
                    res = self._after(res)
                except Exception as e:      # never break the encode
                    print(f"{LOG}[AGPR] capture skipped ({type(e).__name__}: {e})")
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

    def _after(self, res):
        embeds, mask, info = res[0], res[1], res[3]
        spans = [(int(e["index"]), int(e["size"]), e.get("type")) for e in info if e.get("type") in self.types]
        if not spans:
            return res
        self.spans = spans
        self.total = int(embeds.shape[1])
        m = mask[0] if torch.is_tensor(mask) and mask.ndim == 2 else mask
        self.mask = [int(v) for v in (m.tolist() if torch.is_tensor(m) else m)]
        media = torch.zeros(self.total, dtype=torch.bool)
        for s, n, _ in spans:
            media[s:s + n] = True
        valid = torch.tensor(self.mask[:self.total], dtype=torch.bool) if len(self.mask) >= self.total else torch.ones(self.total, dtype=torch.bool)
        text = valid & ~media
        e0 = embeds[0].detach()
        self.text_norm = _median_norm(e0[text.to(e0.device)])
        self.media_norm = _median_norm(e0[media.to(e0.device)])
        factor = None
        if isinstance(self.rescale, str) and self.rescale == "auto":
            if self.text_norm and self.media_norm:
                factor = self.text_norm / max(self.media_norm, 1e-8)
        elif isinstance(self.rescale, numbers.Real) and float(self.rescale) > 0 and float(self.rescale) != 1.0:
            factor = float(self.rescale)
        if factor is not None:
            embeds = embeds.clone()
            embeds[:, media.to(embeds.device)] *= factor
            self.applied = factor
            return (embeds,) + tuple(res[1:])
        return res


# ----------------------------------------------------------------------------
# row map and selection
# ----------------------------------------------------------------------------

def row_kinds(tokens, cap):
    """Per encoder-input row: (kind, token_id). kind in image / audio / text / pad."""
    total = cap.total
    kinds = [None] * total
    for s, n, t in cap.spans:
        for r in range(s, min(total, s + n)):
            kinds[r] = (t, None)
    _, flat = _tokens_of(tokens)
    ids = [int(t[0]) for t in flat if isinstance(t[0], numbers.Integral)]
    it = iter(ids)
    mask = cap.mask or [1] * total
    for r in range(total):
        if kinds[r] is None:
            tid = next(it, None)
            kinds[r] = ("pad" if (r < len(mask) and mask[r] == 0) else "text", tid)
    return kinds


def _find_sub(seq, sub, start=0):
    if not sub:
        return -1
    n = len(sub)
    for i in range(start, len(seq) - n + 1):
        if seq[i:i + n] == sub:
            return i
    return -1


def text_ids(clip, text):
    if not text:
        return []
    try:
        t = clip.tokenize(text, skip_template=True)
    except TypeError:
        t = clip.tokenize(text)
    _, flat = _tokens_of(t)
    ids = [int(x[0]) for x in flat if isinstance(x[0], numbers.Integral)]
    pad = _pad_id(clip)
    if pad is not None:
        while ids and ids[0] == pad:
            ids = ids[1:]
        while ids and ids[-1] == pad:
            ids = ids[:-1]
    return ids


def locate_text(kinds, ids):
    """Rows (encoder input index) that hold the token sequence `ids`. Tries the full sequence, then without its
    first token (tokenizers merge a leading space or newline differently in context)."""
    if not ids:
        return []
    rows = [r for r, (k, _) in enumerate(kinds) if k == "text"]
    seq = [kinds[r][1] for r in rows]
    first_media = next((r for r, (k, _) in enumerate(kinds) if k in MEDIA_TYPES), 0)
    for sub in (ids, ids[1:] if len(ids) > 2 else None):
        if not sub:
            continue
        start = next((i for i, r in enumerate(rows) if r > first_media), 0)
        i = _find_sub(seq, sub, start)
        if i < 0:
            i = _find_sub(seq, sub, 0)
        if i >= 0:
            got = rows[i:i + len(sub)]
            if sub is not ids and i > 0:
                got = [rows[i - 1]] + got
            return got
    return []


def _pad_id(clip):
    tok = getattr(clip, "tokenizer", None)
    inner = getattr(tok, getattr(tok, "clip", ""), None) if tok is not None else None
    return getattr(inner, "pad_token", None)


def diff_text_rows(clip, kinds, tokens_without_text):
    """Rows of the user's text, found by tokenizing the same call with the text left empty: the text rows that are not
    in the common prefix or suffix of the two token sequences. Robust to in-context tokenization."""
    pad = _pad_id(clip)
    rows = [r for r, (k, _) in enumerate(kinds) if k == "text"]
    a = [kinds[r][1] for r in rows]
    _, flat = _tokens_of(tokens_without_text)
    b = [int(t[0]) for t in flat if isinstance(t[0], numbers.Integral)]
    while b and pad is not None and b[0] == pad:
        b = b[1:]
    while b and pad is not None and b[-1] == pad:
        b = b[:-1]
    i0 = 0
    while i0 < len(a) and pad is not None and a[i0] == pad:
        i0 += 1
    p = 0
    while i0 + p < len(a) and p < len(b) and a[i0 + p] == b[p]:
        p += 1
    s = 0
    while s < len(a) - i0 - p and s < len(b) - p and a[len(a) - 1 - s] == b[len(b) - 1 - s]:
        s += 1
    return rows[i0 + p:len(a) - s]


def find_text_rows(clip, kinds, text, tokens_without_text=None):
    if not text:
        return []
    if tokens_without_text is not None:
        try:
            got = diff_text_rows(clip, kinds, tokens_without_text)
            if got:
                return got
        except Exception:
            pass
    return locate_text(kinds, text_ids(clip, text))


def media_dropout(rows, kinds, p, seed):
    """Drop a fraction p of the image rows (template and text rows are never dropped)."""
    if p <= 0:
        return rows
    img = [r for r in rows if kinds[r][0] == "image"]
    if not img:
        return rows
    keep_n = max(1, int(round(len(img) * (1.0 - p))))
    g = torch.Generator().manual_seed(int(seed) & 0xffffffffffffffff)
    keep = set(torch.tensor(img)[torch.randperm(len(img), generator=g)[:keep_n]].tolist())
    return [r for r in rows if kinds[r][0] != "image" or r in keep]


def select_conditioning(cond, cap, rows):
    """Keep encoder-input rows `rows` in every entry of a conditioning (maps through left trimming)."""
    out = []
    for emb, d in cond:
        dropped = max(0, (cap.total or emb.shape[1]) - emb.shape[1])
        idx = sorted({r - dropped for r in rows if 0 <= r - dropped < emb.shape[1]})
        if not idx:
            out.append([emb, d])
            continue
        d = dict(d)
        d.pop("attention_mask", None)
        d.pop("image_slots", None)
        out.append([emb[:, torch.tensor(idx, device=emb.device, dtype=torch.long)], d])
    return out


def count_kinds(kinds, rows):
    c = {}
    for r in rows:
        c[kinds[r][0]] = c.get(kinds[r][0], 0) + 1
    return c


def fmt_counts(c):
    return ", ".join(f"{v} {k}" for k, v in sorted(c.items(), key=lambda kv: -kv[1]))


# ----------------------------------------------------------------------------
# conduit probe
# ----------------------------------------------------------------------------

def find_lm_layers(clip):
    """The language model's block list: the longest ModuleList named '...layers' outside vision/audio towers."""
    best, best_name = None, ""
    for name, m in clip.cond_stage_model.named_modules():
        if not isinstance(m, torch.nn.ModuleList) or len(m) < 2:
            continue
        low = name.lower()
        if not low.endswith("layers") or any(x in low for x in ("visual", "vision", "audio", "siglip", "encoder.layers")):
            continue
        if best is None or len(m) > len(best):
            best, best_name = m, name
    return best, best_name


def conduit_probe(clip, tokens, stall_ratio=0.25):
    layers, lname = find_lm_layers(clip)
    if layers is None:
        raise ValueError("could not find the language model's blocks in this text encoder")
    stats = {"in": None, "out": []}
    state = {"prev": None}

    def pre(mod, args, kwargs):
        x = args[0] if args else kwargs.get("x", kwargs.get("hidden_states"))
        if torch.is_tensor(x) and x.ndim == 3 and stats["in"] is None:
            stats["in"] = x[0].detach().float().cpu().clone()
            state["prev"] = stats["in"]

    def post(mod, args, kwargs, output):
        y = output[0] if isinstance(output, (tuple, list)) else output
        if not (torch.is_tensor(y) and y.ndim == 3):
            return
        y = y[0].detach().float().cpu().clone()
        prev = state["prev"]
        nrm = y.norm(dim=-1)
        upd = (y - prev).norm(dim=-1) / prev.norm(dim=-1).clamp_min(1e-6) if prev is not None and prev.shape == y.shape else torch.zeros_like(nrm)
        stats["out"].append((nrm, upd))
        state["prev"] = y

    hs = [layers[0].register_forward_pre_hook(pre, with_kwargs=True)]
    hs += [blk.register_forward_hook(post, with_kwargs=True) for blk in layers]
    try:
        with TunnelCapture(clip) as cap:
            clip.encode_from_tokens_scheduled(tokens)
    finally:
        for h in hs:
            h.remove()
    if not cap.spans:
        raise ValueError("no image or audio rows reached the encoder (does this encoder accept the media you connected?)")
    n_layers = len(stats["out"])
    if n_layers == 0 or stats["in"] is None:
        raise ValueError("the encoder's blocks did not run through the probe hooks")
    T = stats["in"].shape[0]
    media = torch.zeros(T, dtype=torch.bool)
    for s, n, _ in cap.spans:
        media[s:s + n] = True
    valid = torch.tensor((cap.mask or [1] * T)[:T], dtype=torch.bool)
    text = valid & ~media
    rows = []
    for i, (nrm, upd) in enumerate(stats["out"]):
        nm, nt = float(nrm[media].mean()), float(nrm[text].mean()) if text.any() else float("nan")
        um, ut = float(upd[media].mean()), float(upd[text].mean()) if text.any() else float("nan")
        rows.append({"block": i, "norm_media": nm, "norm_text": nt, "ratio": nm / nt if nt and nt == nt else float("nan"),
                     "upd_media": um, "upd_text": ut})
    in_m = float(stats["in"][media].norm(dim=-1).median())
    in_t = float(stats["in"][text].norm(dim=-1).median()) if text.any() else float("nan")
    rescale = in_t / in_m if in_m > 0 and in_t == in_t else 1.0
    stall = 0
    for r in rows:
        if r["ratio"] == r["ratio"] and r["ratio"] < stall_ratio:
            stall += 1
        else:
            break
    worst = min(rows, key=lambda r: r["ratio"] if r["ratio"] == r["ratio"] else 1e9)
    lines = [f"Conduit probe: {lname} ({n_layers} blocks), {int(media.sum())} media rows "
             f"({fmt_counts({t: n for _, n, t in cap.spans})}), {int(text.sum())} text rows."]
    lines.append(f"Input norm (median): media {in_m:.3g}, text {in_t:.3g}  ->  suggested rescale {rescale:.3g}")
    if stall >= 2:
        lines.append(f"STALL: media residual stays below {stall_ratio:g}x the text residual for the first {stall} blocks. "
                     f"Use norm_match (auto) or rescale {rescale:.3g}.")
    elif stall == 1:
        lines.append(f"Media residual is weak in block 0 only (ratio {rows[0]['ratio']:.3g}); recovers by block 1.")
    else:
        lines.append("No stall: media rows carry a residual comparable to text from the first block.")
    lines.append(f"Weakest block: {worst['block']} (media/text norm {worst['ratio']:.3g}). Last block ratio {rows[-1]['ratio']:.3g}.")
    lines.append("block  norm_media  norm_text  ratio  upd_media  upd_text")
    for r in rows:
        lines.append(f"{r['block']:5d}  {r['norm_media']:10.4g}  {r['norm_text']:9.4g}  {r['ratio']:5.3f}  {r['upd_media']:9.4g}  {r['upd_text']:8.4g}")
    return "\n".join(lines), float(rescale), rows, stall


def probe_chart(rows, width=768, height=320):
    """Two lines per block: media/text residual norm ratio (violet) and media/text relative update (green)."""
    from PIL import Image, ImageDraw
    import numpy as np
    img = Image.new("RGB", (width, height), (16, 20, 28))
    d = ImageDraw.Draw(img)
    pad_l, pad_r, pad_t, pad_b = 48, 16, 24, 32
    W, H = width - pad_l - pad_r, height - pad_t - pad_b
    a = [r["ratio"] for r in rows]
    b = [r["upd_media"] / r["upd_text"] if r["upd_text"] and r["upd_text"] == r["upd_text"] else float("nan") for r in rows]
    vals = [v for v in a + b if v == v and math.isfinite(v)]
    top = max(1.5, min(4.0, max(vals) * 1.1 if vals else 1.5))
    def xy(i, v):
        x = pad_l + (W * i / max(1, len(rows) - 1))
        y = pad_t + H * (1 - min(v, top) / top)
        return x, y
    for g in (0.25, 0.5, 1.0, 2.0, 3.0):
        if g < top:
            _, y = xy(0, g)
            d.line([(pad_l, y), (pad_l + W, y)], fill=(40, 48, 60) if g != 1.0 else (90, 98, 110))
            d.text((6, y - 6), f"{g:g}", fill=(150, 160, 170))
    for series, col in ((a, (180, 140, 255)), (b, (63, 208, 120))):
        pts = [xy(i, v) for i, v in enumerate(series) if v == v and math.isfinite(v)]
        if len(pts) > 1:
            d.line(pts, fill=col, width=2)
    d.text((pad_l, 4), "media/text residual norm (violet), media/text update (green) per block; 1 = same as text", fill=(200, 205, 210))
    d.text((pad_l, height - 18), "block 0", fill=(150, 160, 170))
    d.text((pad_l + W - 60, height - 18), f"block {len(rows) - 1}", fill=(150, 160, 170))
    return torch.from_numpy(np.array(img).astype("float32") / 255.0)[None]


# ----------------------------------------------------------------------------
# VL splice (Z-Image, FLUX.2 Klein)
# ----------------------------------------------------------------------------

ROPE_MODES = ["vl mrope (theta 5e6)", "vl mrope (base theta)", "flat 1-D (base)"]
_DONOR_CACHE = {}


def _visual_keys(path):
    """Read only the vision-tower tensors of a donor file. Returns {suffix_after_'visual.': tensor}."""
    out = {}
    scales = {}
    if path.endswith(".safetensors"):
        from safetensors import safe_open
        with safe_open(path, framework="pt", device="cpu") as f:
            for k in f.keys():
                i = k.find("visual.")
                if i < 0:
                    continue
                out[k[i + len("visual."):]] = f.get_tensor(k)
    else:
        import comfy.utils
        sd = comfy.utils.load_torch_file(path, safe_load=True)
        for k, v in sd.items():
            i = k.find("visual.")
            if i >= 0:
                out[k[i + len("visual."):]] = v
    for k in list(out.keys()):
        for suf in (".scale_weight", ".weight_scale"):
            if k.endswith(suf):
                scales[k[:-len(suf)] + ".weight"] = out.pop(k)
    clean = {}
    for k, v in out.items():
        if v.dtype in (torch.int8, torch.uint8):
            raise ValueError("the donor's vision weights are int8-quantized; use a bf16, fp16 or fp8 Qwen3-VL file as the donor")
        v = v.float() if v.dtype not in (torch.float32, torch.float16, torch.bfloat16) else v
        if k in scales:
            v = v.float() * scales[k].float()
        clean[k] = v
    return clean


def load_donor(path, lm_hidden):
    import os
    import comfy.ops
    import comfy.text_encoders.qwen3vl as QV
    key = (path, os.path.getmtime(path), int(lm_hidden))
    if key in _DONOR_CACHE:
        return _DONOR_CACHE[key]
    sd = _visual_keys(path)
    if not sd:
        raise ValueError(f"no vision-tower tensors ('visual.*') found in {os.path.basename(path)}; the donor must be a Qwen3-VL file with its vision tower")
    depth = 1 + max(int(k.split(".")[1]) for k in sd if k.startswith("blocks."))
    hidden = sd["pos_embed.weight"].shape[1] if "pos_embed.weight" in sd else None
    vtype = None
    for name in ("qwen3vl_4b", "qwen3vl_8b"):
        c = QV.QWEN3VL_VISION[name]
        if c["depth"] == depth and (hidden is None or c["hidden_size"] == hidden):
            vtype = name
            break
    if vtype is None:
        raise ValueError(f"unknown Qwen3-VL vision tower (depth {depth}, width {hidden})")
    out_hidden = sd["merger.linear_fc2.weight"].shape[0]
    if out_hidden != lm_hidden:
        raise ValueError(f"donor vision tower writes {out_hidden}-dim embeddings but this text encoder is {lm_hidden}-dim. "
                         f"Z-Image and Klein 4B (Qwen3-4B, 2560) need a Qwen3-VL-4B donor (FIBO 2 / Krea 2 text encoder); "
                         f"Klein 9B (Qwen3-8B, 4096) needs Qwen3-VL-8B (the Qwen-Image 2.1 text encoder).")
    cfg = {**QV.QWEN3VL_VISION_COMMON, **QV.QWEN3VL_VISION[vtype], "out_hidden_size": out_hidden}
    dtype = next(iter(sd.values())).dtype
    if dtype == torch.float32:
        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model = QV.Qwen3VLVisionModel(cfg, device="cpu", dtype=dtype, ops=comfy.ops.manual_cast)
    missing, unexpected = model.load_state_dict({k: v.to(dtype) for k, v in sd.items()}, strict=False)
    missing = [m for m in missing if "rotary" not in m]
    if missing:
        raise ValueError(f"donor vision tower is missing {len(missing)} tensors (first: {missing[0]})")
    model.eval()
    _DONOR_CACHE.clear()
    _DONOR_CACHE[key] = (model, vtype)
    print(f"{LOG}[VLSplice] donor tower loaded: {vtype} vision, depth {depth}, {sum(p.numel() for p in model.parameters()) / 1e6:.0f}M params")
    return model, vtype


class VLSplice:
    """Temporarily give a text-only Qwen3 encoder a donor Qwen3-VL vision tower (see module header)."""

    def __init__(self, clip, visual, rope_mode=ROPE_MODES[0], deepstack=1.0):
        self.clip = clip
        self.visual = visual
        self.rope_mode = rope_mode
        self.deepstack = float(deepstack)
        inner = _inner_te(clip)
        if inner is None or not hasattr(getattr(inner, "transformer", None), "model"):
            raise ValueError("VL Splice needs a Qwen3 language-model text encoder (Z-Image or FLUX.2 Klein)")
        self.tr = inner.transformer
        self.cfg = self.tr.model.config

    def __enter__(self):
        import comfy.text_encoders.qwen_vl as QVL
        import comfy.text_encoders.qwen3vl as QV
        cfg = self.cfg
        self._saved_cfg = {k: getattr(cfg, k, None) for k in ("rope_theta", "rope_dims", "interleaved_mrope")}
        flat = self.rope_mode.startswith("flat")
        if not flat:
            half = cfg.head_dim // 2
            dims = [24, 20, 20] if half == 64 else [half - 2 * (half * 5 // 16), half * 5 // 16, half * 5 // 16]
            cfg.rope_dims = dims
            cfg.interleaved_mrope = True
            if "5e6" in self.rope_mode:
                cfg.rope_theta = 5000000.0
        visual = self.visual
        scale = self.deepstack

        def preprocess_embed(embed, device):
            if embed.get("type") != "image":
                return None, None
            image, grid = QVL.process_qwen2vl_images(embed["data"], patch_size=16, image_mean=[0.5, 0.5, 0.5], image_std=[0.5, 0.5, 0.5])
            visual.to(device)
            with torch.no_grad():
                merged, ds = visual(image.to(device, dtype=torch.float32), grid)
            return merged, {"grid": grid, "deepstack": ds}

        orig_forward = self.tr.forward

        def forward(input_ids, attention_mask=None, embeds=None, num_tokens=None, intermediate_output=None,
                    final_layer_norm_intermediate=True, dtype=None, embeds_info=[], **kw):
            if embeds is not None and "position_ids" not in kw and any(e.get("type") == "image" for e in embeds_info):
                pos, vmask, ds = QV.Qwen3VL.build_image_inputs(None, embeds, embeds_info)
                if flat:
                    pos = None
                if scale == 0 or ds is None:
                    ds, vmask = None, None
                elif scale != 1.0:
                    ds = [d * scale for d in ds]
                kw.update(position_ids=pos, visual_pos_masks=vmask, deepstack_embeds=ds)
            return orig_forward(input_ids, attention_mask, embeds=embeds, num_tokens=num_tokens, intermediate_output=intermediate_output,
                                final_layer_norm_intermediate=final_layer_norm_intermediate, dtype=dtype, embeds_info=embeds_info, **kw)

        self._had_pre = "preprocess_embed" in self.tr.__dict__
        self._old_pre = self.tr.__dict__.get("preprocess_embed")
        self.tr.preprocess_embed = preprocess_embed
        self.tr.forward = forward
        return self

    def __exit__(self, *a):
        for k, v in self._saved_cfg.items():
            if v is None:
                try:
                    delattr(self.cfg, k)
                except AttributeError:
                    pass
            else:
                setattr(self.cfg, k, v)
        if self._had_pre:
            self.tr.preprocess_embed = self._old_pre
        else:
            del self.tr.preprocess_embed
        del self.tr.forward
        self.visual.to("cpu")
        return False


def splice_tokens(clip, prompt, image):
    """Generator's own chat template with a Qwen vision block per image in the user turn."""
    tok = clip.tokenizer
    tmpl = getattr(tok, "llama_template", None) or "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"
    n = int(image.shape[0])
    marker = "<|im_start|>user\n"
    tmpl = tmpl.replace(marker, marker + VISION_BLOCK * n, 1) if marker in tmpl else VISION_BLOCK * n + tmpl
    tokens = clip.tokenize(prompt, llama_template=tmpl)
    imgs = [image[i:i + 1] for i in range(n)]
    k = 0
    for key, batches in tokens.items():
        for r in batches:
            for i in range(len(r)):
                if isinstance(r[i][0], numbers.Integral) and int(r[i][0]) == IMAGE_PAD_ID and k < n:
                    r[i] = ({"type": "image", "data": imgs[k]},) + tuple(r[i][1:])
                    k += 1
    if k < n:
        raise ValueError("the tokenizer did not produce <|image_pad|> tokens; this does not look like a Qwen-family encoder")
    return tokens


SPLICE_MODES = ["picture only", "picture + prompt"]


def vl_splice_encode(clip, donor_path, image, prompt, mode, tap_offset, rope_mode, deepstack, keep_template,
                     visual_dropout, seed, norm_match):
    inner = _inner_te(clip)
    hidden = inner.transformer.model.config.hidden_size
    visual, vtype = load_donor(donor_path, hidden)
    text = prompt if mode == "picture + prompt" else ""
    tokens = splice_tokens(clip, text, image)
    c = clip
    note = ""
    if tap_offset:
        if getattr(inner, "layer", None) == "hidden" and isinstance(getattr(inner, "layer_idx", None), int):
            c = clip.clone()
            c.clip_layer(int(inner.layer_idx) + int(tap_offset))
            note = f", tap {inner.layer_idx}{int(tap_offset):+d}"
        else:
            note = ", tap_offset ignored (this encoder reads a fixed stack of layers)"
    with VLSplice(c, visual, rope_mode, deepstack), TunnelCapture(c, norm_match) as cap:
        cond = c.encode_from_tokens_scheduled(tokens)
    if not cap.spans:
        raise ValueError("the image did not reach the encoder")
    kinds = row_kinds(tokens, cap)
    keep = [r for r, (k, _) in enumerate(kinds) if k != "pad"]
    if mode == "picture only" and not keep_template:
        keep = [r for r in keep if kinds[r][0] in MEDIA_TYPES]
    keep = media_dropout(keep, kinds, visual_dropout, seed)
    out = select_conditioning(cond, cap, keep)
    rep = (f"VL splice ({vtype} tower -> {type(inner.transformer).__name__}, {rope_mode}, deepstack x{deepstack:g}{note}): "
           f"kept {fmt_counts(count_kinds(kinds, keep))} rows")
    if cap.applied:
        rep += f"; media rows rescaled x{cap.applied:.3g}"
    elif cap.media_norm and cap.text_norm:
        rep += f"; media/text input norm {cap.media_norm / cap.text_norm:.3g}"
    print(f"{LOG}[VLSplice] {rep}")
    return out, rep


# ----------------------------------------------------------------------------
# LTX-2.x media prompts and split routing
# ----------------------------------------------------------------------------

LTX_KEEP = ["full sequence", "media + template", "media only"]


def _is_gemma4(clip):
    tok = getattr(clip, "tokenizer", None)
    inner = getattr(tok, getattr(tok, "clip", ""), None) if tok is not None else None
    return "Gemma4" in type(inner).__name__ or "gemma4" in str(getattr(tok, "clip", "")).lower()


def ltx_media_tokens(clip, prompt, image=None, video=None, audio=None, fps=24.0):
    kw = {"skip_template": False}
    if image is not None:
        kw["images"] = [image[i:i + 1] for i in range(image.shape[0])]
    if video is not None or audio is not None:
        if not _is_gemma4(clip):
            raise ValueError("audio and video prompts need LTX-2.5's Gemma 4 text encoder; LTX-2.0 / 2.3 (Gemma 3) only take images")
        if video is not None:
            kw["videos"] = [video]
            kw["fps"] = float(fps)
        if audio is not None:
            kw["audios"] = [audio]
    return clip.tokenize(prompt, **kw)


def ltx_media_encode(clip, prompt, keep, image=None, video=None, audio=None, fps=24.0, visual_dropout=0.0, seed=0, norm_match=None):
    if image is None and video is None and audio is None:
        raise ValueError("connect an image, a video or an audio clip")
    tokens = ltx_media_tokens(clip, prompt, image, video, audio, fps)
    with TunnelCapture(clip, norm_match) as cap:
        cond = clip.encode_from_tokens_scheduled(tokens)
    if not cap.spans:
        raise ValueError("no media reached the encoder (the encoder may lack the tower for it; check the text encoder file)")
    kinds = row_kinds(tokens, cap)
    keep_rows = [r for r, (k, _) in enumerate(kinds) if k != "pad"]
    if keep != "full sequence":
        prompt_rows = set(find_text_rows(clip, kinds, prompt, ltx_media_tokens(clip, "", image, video, audio, fps)))
        keep_rows = [r for r in keep_rows if r not in prompt_rows]
        if keep == "media only":
            keep_rows = [r for r in keep_rows if kinds[r][0] in MEDIA_TYPES]
    keep_rows = media_dropout(keep_rows, kinds, visual_dropout, seed)
    out = select_conditioning(cond, cap, keep_rows) if keep != "full sequence" or visual_dropout > 0 else cond
    rep = f"LTX media prompt ({'Gemma 4' if _is_gemma4(clip) else 'Gemma 3'}): kept {fmt_counts(count_kinds(kinds, keep_rows))} rows"
    if cap.applied:
        rep += f"; media rows rescaled x{cap.applied:.3g}"
    print(f"{LOG}[LTXMedia] {rep}")
    return out, rep


def _ltx_streams(dm, context, unprocessed):
    """dm.preprocess_text_embeds, but returning the video and audio streams separately."""
    if not unprocessed and context.shape[-1] in (getattr(dm, "cross_attention_dim", -1) + getattr(dm, "audio_cross_attention_dim", -1),
                                                 getattr(dm, "caption_channels", -1) * 2):
        half = dm.cross_attention_dim if getattr(dm, "caption_proj_before_connector", False) else dm.caption_channels
        return context[..., :half], context[..., half:]
    if context.shape[-1] == dm.cross_attention_dim + dm.audio_cross_attention_dim:
        cv, ca = context[..., :dm.cross_attention_dim], context[..., dm.cross_attention_dim:]
    else:
        cv = ca = context
    if getattr(dm, "caption_proj_before_connector", False):
        cv = dm.caption_projection(cv)
        ca = dm.audio_caption_projection(ca)
    return dm.video_embeddings_connector(cv)[0], dm.audio_embeddings_connector(ca)[0]


def _fit_len(x, n):
    if x.shape[1] == n:
        return x
    if x.shape[1] > n:
        return x[:, :n]
    reps = x[:, -1:].expand(x.shape[0], n - x.shape[1], x.shape[2])   # trailing register rows
    return torch.cat([x, reps], dim=1)


def split_route(model, video_cond, audio_cond):
    import comfy.model_management
    dm = model.model.diffusion_model
    if not hasattr(dm, "video_embeddings_connector") or not hasattr(dm, "audio_embeddings_connector"):
        raise ValueError("split routing needs an LTX-2.x audio-video model")
    comfy.model_management.load_models_gpu([model])
    dev = model.load_device
    dt = model.model.get_dtype_inference()
    out = []
    notes = []
    for (cv, mv), (ca, ma) in zip(video_cond, audio_cond):
        with torch.no_grad():
            v, _ = _ltx_streams(dm, cv.to(device=dev, dtype=dt), mv.get("unprocessed_ltxav_embeds", False))
            _, a = _ltx_streams(dm, ca.to(device=dev, dtype=dt), ma.get("unprocessed_ltxav_embeds", False))
        if v.shape[1] != a.shape[1]:
            notes.append(f"lengths {v.shape[1]} / {a.shape[1]} matched by repeating trailing register rows")
            n = max(v.shape[1], a.shape[1])
            v, a = _fit_len(v, n), _fit_len(a, n)
        d = dict(mv)
        d.pop("unprocessed_ltxav_embeds", None)
        d.pop("attention_mask", None)
        out.append([torch.cat([v, a], dim=-1).float().cpu(), d])
    rep = f"split route: video stream {tuple(out[0][0].shape)} built from video_positive's rows, audio stream from audio_positive's"
    if notes:
        rep += "; " + "; ".join(sorted(set(notes)))
    print(f"{LOG}[LTXSplitRoute] {rep}")
    return out, rep


# ----------------------------------------------------------------------------
# likeness score (for the comparison suite)
# ----------------------------------------------------------------------------

def _thumb(img, s=32):
    x = img[..., :3].movedim(-1, 1).float()
    return torch.nn.functional.interpolate(x, size=(s, s), mode="area")


def pixel_likeness(image, reference):
    """Cheap, model-free likeness: structure (cosine of mean-removed 32x32 luma) and colour (histogram overlap)."""
    a, b = _thumb(image), _thumb(reference[:1]).expand(image.shape[0], -1, -1, -1)
    la, lb = a.mean(1).flatten(1), b.mean(1).flatten(1)
    la, lb = la - la.mean(1, keepdim=True), lb - lb.mean(1, keepdim=True)
    struct = torch.nn.functional.cosine_similarity(la, lb, dim=1).clamp(-1, 1)
    def hist(x):
        q = (x.clamp(0, 1) * 7.999).long()
        idx = q[:, 0] * 64 + q[:, 1] * 8 + q[:, 2]
        h = torch.stack([torch.bincount(i.flatten(), minlength=512).float() for i in idx])
        return h / h.sum(1, keepdim=True)
    colour = torch.minimum(hist(a), hist(b)).sum(1)
    return float(struct.mean()), float(colour.mean())


def clip_likeness(clip_vision, image, reference):
    e1 = clip_vision.encode_image(image).image_embeds.float()
    e2 = clip_vision.encode_image(reference[:1]).image_embeds.float()
    return float(torch.nn.functional.cosine_similarity(e1, e2.expand_as(e1), dim=-1).mean())
