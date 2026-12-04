# motioncfg.py
#
# MotionCFG: boosting motion dynamics via semantic motion sharpening.
# Kim, Um, Ye, arXiv 2603.14073 (NeurIPS 2026).
#
# For the first tau fraction of steps the negative branch is the *positive*
# prompt with Gaussian noise added only at the motion-word token rows:
#   c_pert[i] = c[i] + sigma_c * n_t   for i in I_motion      (Eq. 2, fresh n_t per step)
#   x0        = x0(c) + w * (x0(c) - x0(c_pert))               (Eq. 4, c-anchored)
# then the sampler falls back to ordinary CFG:
#   x0        = x0(neg) + cfg * (x0(c) - x0(neg))               (Eq. 1)
# Same cost as CFG (two model calls per step).
#
# ComfyUI notes
#   * The motion rows are found by the "MotionCFG Text Encode" node, which
#     tokenises the prompt with the real tokenizer and stores the row indices on
#     the conditioning. The perturbation is applied to model_conds["c_crossattn"]
#     after ComfyUI's per-model preprocessing, i.e. to the final text embeddings
#     the DiT attends to (LTX-2: after the embeddings connector; H3: after the
#     token refiner; Wan/SD3/Flux: the T5 states), matching the paper's choice of
#     perturbing contextualised embeddings.
#   * The paper's sigma_c (0.1-0.5) is in absolute units for T5. noise_mode
#     "relative" scales sigma_c by the RMS of the selected rows instead, which
#     transfers across text encoders whose embedding scales differ (Gemma, Qwen).

import re
import uuid

import torch
import comfy.samplers

from .guidance_utils import schedule_position, apply_post_cfg
from .guidance_utils import ranged

LOG = "[MotionCFG]"

ROWS_KEY = "zld_motion_rows"         # list[int]
ANCHOR_KEY = "zld_motion_anchor"     # "start" or "end"
WORDS_KEY = "zld_motion_words"       # list[str], for logging

# Small fallback lexicon for when no motion words are given. The paper uses an
# LLM to pick action verbs; this is a rough stand-in, so listing words by hand
# is better.
_MOTION_STEMS = (
    "walk", "run", "jump", "leap", "hop", "skip", "dance", "spin", "twirl", "turn", "rotat", "roll",
    "swim", "fly", "flie", "flew", "fall", "fell", "drop", "climb", "crawl", "slid", "slide", "glide",
    "swing", "sway", "wave", "shake", "nod", "bounc", "kick", "punch", "throw", "threw", "catch", "caught",
    "push", "pull", "lift", "rais", "lower", "grab", "reach", "wav", "clap", "stretch", "bend", "kneel",
    "sit", "stand", "stood", "rise", "rose", "sink", "pour", "splash", "flow", "drip", "blow", "burst",
    "explod", "crash", "collid", "smash", "break", "broke", "shatter", "flicker", "flutter", "flap",
    "gallop", "trot", "sprint", "race", "chase", "march", "stroll", "stride", "strum", "play", "drum",
    "type", "write", "draw", "paint", "cut", "chop", "stir", "mix", "whisk", "knead", "eat", "drink",
    "chew", "bite", "lick", "sniff", "breath", "blink", "smil", "laugh", "cry", "shout", "sing", "talk",
    "speak", "whisper", "look", "glanc", "stare", "point", "tap", "knock", "press", "open", "close",
    "slam", "toss", "flip", "juggl", "dribbl", "shoot", "swirl", "drift", "float", "orbit", "zoom",
    "pan", "tilt", "dolly", "track", "follow", "approach", "move", "mov", "shift", "step", "hug", "kiss", "land",
)

_SPLIT_MARKERS = ("▁", "Ġ", " ")  # SentencePiece, GPT-2 byte BPE, plain space


def _norm_word(s):
    return re.sub(r"[^0-9a-zÀ-￿]+", "", s.lower())


def _find_subtokenizer(tokenizer, key):
    cands = {}
    for name, obj in vars(tokenizer).items():
        if hasattr(obj, "inv_vocab") and hasattr(obj, "tokenize_with_weights"):
            cands[name] = obj
    if hasattr(tokenizer, "inv_vocab"):
        cands["__self__"] = tokenizer
    for name, obj in cands.items():
        if name in (key, f"clip_{key}") or getattr(obj, "embedding_key", None) == key:
            return obj
    return next(iter(cands.values()), None)


def _pick_key(tokens):
    keys = [k for k, v in tokens.items() if isinstance(v, list) and len(v)]
    if not keys:
        return None
    rest = [k for k in keys if k not in ("l", "g")]
    return (rest or keys)[0]


def _words_from_pieces(pieces):
    """Group token positions into words. pieces: list of (pos, piece_str or None)."""
    words, cur, cur_pos = [], "", []

    def flush():
        nonlocal cur, cur_pos
        if cur_pos:
            words.append((_norm_word(cur), list(cur_pos)))
        cur, cur_pos = "", []

    for pos, piece in pieces:
        if piece is None:
            flush()
            continue
        starts = piece.startswith(_SPLIT_MARKERS) or piece.startswith("<")
        core = piece.replace("</w>", "")
        for m in _SPLIT_MARKERS:
            core = core.replace(m, " ")
        if starts or core.strip() == "" or not _norm_word(core):
            flush()
        if _norm_word(core):
            cur += core.strip()
            cur_pos.append(pos)
        if piece.endswith("</w>") or core.endswith(" "):
            flush()
    flush()
    return words


def find_motion_rows(clip, text, motion_words, auto_detect=True):
    """
    Return (rows, anchor, matched_words, tokens).
    rows are indices into the text-embedding rows of the conditioning; anchor
    "start" counts from the first non-pad token, "end" from the last row (used
    when image/vision tokens precede the prompt, as in MiniMax H3 fl2va).
    """
    tokens = clip.tokenize(text)
    key = _pick_key(tokens)
    if key is None:
        return [], "start", [], tokens
    sub = _find_subtokenizer(clip.tokenizer, key)
    flat = [t for batch in tokens[key] for t in batch]
    pad = getattr(sub, "pad_token", None) if sub is not None else None
    inv = getattr(sub, "inv_vocab", {}) if sub is not None else {}

    lead = 0
    if sub is not None and getattr(sub, "pad_left", False):
        while lead < len(flat) and isinstance(flat[lead][0], int) and flat[lead][0] == pad:
            lead += 1
    seq = flat[lead:]
    has_embeds = any(not isinstance(t[0], int) for t in seq)
    while seq and not getattr(sub, "pad_left", False) and isinstance(seq[-1][0], int) and seq[-1][0] == pad:
        seq = seq[:-1]  # trailing pad rows stay in the cond but are never motion rows

    pieces = []
    for pos, t in enumerate(seq):
        tid = t[0]
        pieces.append((pos, inv.get(tid, None) if isinstance(tid, int) else None))
    words = _words_from_pieces(pieces)

    targets = [_norm_word(w) for w in re.split(r"[,;\n]+|\s+", motion_words or "") if _norm_word(w)]
    matched, rows = [], []
    for w, positions in words:
        if not w:
            continue
        hit = False
        if targets:
            hit = any(w == t or (len(t) >= 3 and w.startswith(t) and len(w) - len(t) <= 4) for t in targets)
        elif auto_detect:
            hit = w.endswith("ing") and len(w) > 5 or any(w.startswith(s) and len(w) - len(s) <= 4 for s in _MOTION_STEMS)
        if hit:
            matched.append(w)
            rows.extend(positions)

    anchor = "start"
    if has_embeds:
        anchor = "end"
        rows = [len(seq) - p for p in rows]  # offset from the end
    return sorted(set(rows)), anchor, matched, tokens


def tag_conditioning(conditioning, rows, anchor, words):
    out = []
    for emb, d in conditioning:
        d = d.copy()
        d[ROWS_KEY] = list(rows)
        d[ANCHOR_KEY] = anchor
        d[WORDS_KEY] = list(words)
        out.append([emb, d])
    return out


# ----------------------------------------------------------------------------- guider

class MotionCFGGuiderImpl(comfy.samplers.CFGGuider):

    def __init__(self, model_patcher, cfg, motion_scale, motion_ratio, noise_sigma,
                 noise_mode="relative", seed_offset=0, extra_rows=""):
        super().__init__(model_patcher)
        self.cfg = cfg
        self.motion_scale = float(motion_scale)
        self.motion_ratio = float(motion_ratio)
        self.noise_sigma = float(noise_sigma)
        self.noise_mode = noise_mode
        self.seed_offset = int(seed_offset)
        self.extra_rows = [int(r) for r in re.findall(r"-?\d+", extra_rows or "")]
        self._warned = False
        self._fallback_step = -1
        self._last_step = None

    def _rows_for(self, c, n_rows):
        rows = list(c.get(ROWS_KEY, [])) + self.extra_rows
        anchor = c.get(ANCHOR_KEY, "start")
        if anchor == "end":
            rows = [n_rows - r for r in rows if r > 0]
        return sorted({r for r in rows if 0 <= r < n_rows})

    def _perturbed(self, positive, step, seed):
        gen = torch.Generator(device="cpu")
        gen.manual_seed((int(seed or 0) + 1000003 * (step + 1) + self.seed_offset) & 0xFFFFFFFFFFFF)
        out, total_rows = [], 0
        for c in positive:
            mc = c.get("model_conds", {})
            ca = mc.get("c_crossattn", None)
            if ca is None or not isinstance(getattr(ca, "cond", None), torch.Tensor) or ca.cond.ndim != 3:
                out.append(c)
                continue
            emb = ca.cond
            rows = self._rows_for(c, emb.shape[1])
            total_rows += len(rows)
            if not rows:
                out.append(c)
                continue
            idx = torch.tensor(rows, device=emb.device, dtype=torch.long)
            sel = emb[:, idx].float()
            noise = torch.randn(sel.shape, generator=gen, dtype=torch.float32).to(emb.device)
            sigma = self.noise_sigma
            if self.noise_mode == "relative":
                sigma = sigma * sel.pow(2).mean().sqrt().clamp_min(1e-6)
            new_emb = emb.clone()
            new_emb[:, idx] = (sel + sigma * noise).to(emb.dtype)
            nc = c.copy()
            nmc = mc.copy()
            nmc["c_crossattn"] = ca._copy_with(new_emb)
            nc["model_conds"] = nmc
            nc["uuid"] = uuid.uuid4()
            out.append(nc)
        return out, total_rows

    def predict_noise(self, x, timestep, model_options={}, seed=None):
        step, total, boundary = schedule_position(timestep, model_options)
        if step is None:
            if boundary:
                self._fallback_step += 1
            step, total = self._fallback_step, None

        positive = self.conds.get("positive", None)
        negative = self.conds.get("negative", None)

        frac = step / total if total else 0.0
        in_window = ranged(model_options) or (total is not None and frac < self.motion_ratio - 1e-9)
        if total is None and not self._warned:
            print(f"{LOG} no sigma schedule from the sampler; MotionCFG window disabled, running plain CFG.")
            self._warned = True

        if in_window and self.motion_scale > 0.0:
            pert, n_rows = self._perturbed(positive, step, seed)
            if n_rows == 0:
                if not self._warned:
                    print(f"{LOG} no motion rows on the positive conditioning (use MotionCFG Text Encode "
                          f"or token_rows); running plain CFG.")
                    self._warned = True
            else:
                if "MiniMax" in type(self.inner_model).__name__:
                    # batch-1 model: the perturbed copy would otherwise be batched with the positive
                    cond_pred = comfy.samplers.calc_cond_batch(self.inner_model, [positive], x, timestep, model_options)[0]
                    pert_pred = comfy.samplers.calc_cond_batch(self.inner_model, [pert], x, timestep, model_options)[0]
                else:
                    out = comfy.samplers.calc_cond_batch(self.inner_model, [positive, pert], x, timestep, model_options)
                    cond_pred, pert_pred = out[0], out[1]
                denoised = cond_pred + (cond_pred - pert_pred) * self.motion_scale
                if boundary:
                    words = positive[0].get(WORDS_KEY, []) if positive else []
                    print(f"{LOG} step {step}/{total}: motion sharpening on {n_rows} rows "
                          f"({', '.join(words[:6]) or 'manual rows'}), w={self.motion_scale}")
                return apply_post_cfg(self.inner_model, denoised, cond_pred, pert_pred, positive, pert,
                                      self.motion_scale, x, timestep, model_options)

        return comfy.samplers.sampling_function(self.inner_model, x, timestep, negative, positive, self.cfg,
                                                model_options=model_options, seed=seed)
