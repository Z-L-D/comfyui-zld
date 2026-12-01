# refam.py
#
# RefAM: attention magnets for zero-shot referring segmentation (arXiv 2509.22650).
#
# The generator itself says where a phrase is: noise the (encoded) image to a
# mid noise level, run the model once per level with the phrase as the prompt,
# and read how much attention each image token gives the phrase's words.
# A list of "magnet" stop words and colours is appended to the phrase; they
# soak up the background attention and are then left out of the average.
#   H = mean over phrase tokens (not stop words / magnets) of the per-token
#       attention, renormalised over all text tokens; averaged over the chosen
#       blocks, heads and noise levels.  point = argmax H.
#
# Works where the image tokens attend to the text tokens:
#   MOSS          joint attention, [image, text, refs]
#   Qwen-Image 2.1  image queries over [text prefix, image]
#   MiniMax H3    joint attention, layout from the model
#   LTX-2         video -> text cross-attention
#   other DiTs    joint [text, image] (Flux, SD3) or text cross-attention (UNets)

import json

import torch
import torch.nn.functional as F

import comfy.model_management
import comfy.samplers
import comfy.utils

LOG = "[ZLD]"
STATE_KEY = "zld_refam"

DEFAULT_MAGNETS = ". _ with to and pink a the but blue green white sky field wall grass"
STOP_WORDS = set("""a an the of to and or but with in on at by for from into onto over under near next is are was were be
this that these those it its as than then there here very some any all each both his her their our your my
""".split())


class RefAMState:
    def __init__(self, n_txt, layout_kind, blocks, n_blocks):
        self.n_txt = n_txt
        self.kind = layout_kind
        self.blocks = blocks          # set of block indices (or None = all)
        self.n_blocks = n_blocks
        self.acc = {}                 # n_img_rows -> [sum [n_img_rows, n_txt], count]
        self.call_idx = 0
        self.video_rows = None        # H3: (start, end) of video rows


def _bhnd(t, heads, sr):
    if sr:
        return t
    b, n, inner = t.shape
    return t.reshape(b, n, heads, inner // heads).transpose(1, 2)


def _probs_to_text(q, k, heads, sr, rows, cols, chunk=2048):
    """Mean over batch/heads of softmax(qk) restricted to text columns. -> [len(rows), len(cols)]"""
    qh, kh = _bhnd(q, heads, sr).float(), _bhnd(k, heads, sr).float()
    qh = qh[:, :, rows[0]:rows[1]]
    d = qh.shape[-1]
    out = []
    for a in range(0, qh.shape[2], chunk):
        p = torch.softmax(qh[:, :, a:a + chunk] @ kh.transpose(-1, -2) * d ** -0.5, dim=-1)
        out.append(p[..., cols[0]:cols[1]].mean((0, 1)))
    return torch.cat(out)


def make_override(st, prev=None):
    def call(func, *a, **kw):
        if prev is not None:
            return prev(func, *a, **kw)
        return func(*a, **kw)

    def override(func, *args, **kwargs):
        to = kwargs.get("transformer_options") or {}
        if STATE_KEY not in to or len(args) < 4:
            return call(func, *args, **kwargs)
        q, k, v, heads = args[:4]
        sr = bool(kwargs.get("skip_reshape", False))
        nq = q.shape[2] if sr else q.shape[1]
        nk = k.shape[2] if sr else k.shape[1]
        bi = to.get("block_index", None)
        if bi is None:
            bi = st.call_idx
            st.call_idx += 1
        if st.blocks is not None and int(bi) not in st.blocks:
            return call(func, *args, **kwargs)
        nt = st.n_txt
        rows = cols = None
        if st.kind == "h3":
            lay = to.get("minimax_h3_layout", None)
            if lay is not None and nq == nk:
                t = [(a, b) for a, b, kd in lay.segments if kd == "text"]
                vv = [(a, b) for a, b, kd in lay.segments if kd == "video"]
                if t and vv:
                    cols, rows = t[0], vv[0]
        elif st.kind == "moss":
            if nq == nk and nq > nt:
                rows, cols = (0, nq - nt), (nq - nt, nq)          # [image, text]; refs absent here
        elif st.kind == "qwen21":
            if nk == nq + nt:
                rows, cols = (0, nq), (0, nt)                     # image queries over [prefix text, image]
        elif nk == nt and nq != nt:
            rows, cols = (0, nq), (0, nt)                          # cross-attention to text
        elif nq == nk and nq > nt and st.kind == "joint":
            rows, cols = (nt, nq), (0, nt)                         # [text, image]
        if rows is None or cols[1] - cols[0] != nt:
            return call(func, *args, **kwargs)
        p = _probs_to_text(q, k, heads, sr, rows, cols)
        e = st.acc.setdefault(p.shape[0], [torch.zeros_like(p), 0])
        e[0] += p
        e[1] += 1
        return call(func, *args, **kwargs)

    return override


def model_kind(model):
    n = type(model.model.diffusion_model).__name__.lower()
    if "minimax" in n or "h3" in n:
        return "h3"
    if "moss" in n:
        return "moss"
    if "qwenimage21" in n:
        return "qwen21"
    if "ltxav" in n or "lightricks" in n or "ltx" in n:
        return "cross"
    return "joint"


class _ProbeSampler(comfy.samplers.Sampler):
    """Runs the model once per sigma on the clean latent noised to that sigma (no stepping)."""

    def __init__(self, levels, store):
        self.levels, self.store = levels, store

    def sample(self, model_wrap, sigmas, extra_args, callback, noise, latent_image=None, denoise_mask=None,
               disable_pbar=False):
        ms = model_wrap.inner_model.model_sampling
        s_in = noise.new_ones([noise.shape[0]])
        lat = latent_image if latent_image is not None else torch.zeros_like(noise)
        for s in self.levels:
            sig = torch.tensor(float(s), device=noise.device, dtype=noise.dtype)
            x = ms.noise_scaling(sig, noise, lat)
            model_wrap(x, sig * s_in, **extra_args)
        self.store["ok"] = True
        return lat


def _video_grid(latent, n_rows):
    """(T, H, W) token grid for n_rows tokens of a [B, C, (T,) H, W] latent."""
    sp = latent.shape[2:]
    if len(sp) == 2:
        T, H, W = 1, sp[0], sp[1]
    elif len(sp) == 3:
        T, H, W = sp
    else:
        return None
    for p in (1, 2, 4, 8, 16):
        if T * ((H + p - 1) // p) * ((W + p - 1) // p) == n_rows:
            return T, (H + p - 1) // p, (W + p - 1) // p
    return None


def refam_segment(model, clip, latent, caption, expression, magnets, levels, blocks_spec, seed, threshold, out_hw):
    from .motioncfg import find_motion_rows
    from .loop_blocks import find_blocks, parse_blocks

    phrase = expression.strip()
    prompt = (caption.strip() + ", " if caption.strip() else "") + phrase + (" " + magnets.strip() if magnets.strip() else "")
    words = [w for w in phrase.lower().replace(",", " ").split() if w not in STOP_WORDS]
    rows, anchor, matched, tokens = find_motion_rows(clip, prompt, " ".join(words), auto_detect=False)
    if not rows:
        raise ValueError(f"RefAM: none of the words {words} were found in the tokenized prompt.")
    cond = clip.encode_from_tokens_scheduled(tokens)
    n_txt = int(cond[0][0].shape[1])
    if anchor == "end":
        rows = [n_txt - r for r in rows]

    kind = model_kind(model)
    nb = len(find_blocks(model.model.diffusion_model))
    blocks = set(parse_blocks(blocks_spec, nb)) if nb and blocks_spec.strip().lower() != "all" else None
    st = RefAMState(n_txt, kind, blocks, nb)

    m = model.clone()
    to = dict(m.model_options.get("transformer_options", {}))
    m.model_options["transformer_options"] = to
    to[STATE_KEY] = st
    to["optimized_attention_override"] = make_override(st, to.get("optimized_attention_override"))
    from .guidance_utils import no_prefix_cache
    m.model_options = no_prefix_cache(m.model_options)

    samples = latent["samples"]
    g = comfy.samplers.CFGGuider(m)
    g.inner_set_conds({"positive": cond})
    g.set_cfg(1.0)
    import comfy.sample as _cs
    if getattr(samples, "is_nested", False):
        import comfy.nested_tensor as _cnt
        noise = _cnt.NestedTensor([_cs.prepare_noise(t, seed) for t in samples.unbind()])
    else:
        noise = _cs.prepare_noise(samples, seed)
    store = {}
    lv = [float(x) for x in str(levels).replace(" ", "").split(",") if x]
    sig = torch.tensor([max(lv), 0.0])
    g.sample(noise, samples, _ProbeSampler(lv, store), sig, seed=seed, disable_pbar=True)
    vid = samples.unbind()[0] if getattr(samples, "is_nested", False) else samples
    grid, P, count = None, None, 0
    for n_rows, (acc, cnt) in sorted(st.acc.items(), key=lambda kv: -kv[0]):
        grid = _video_grid(vid, n_rows)
        if grid is not None:
            P, count = acc / cnt, cnt
            break
    if P is None:
        raise ValueError(f"RefAM: no image-to-text attention that fits the latent grid {tuple(vid.shape[2:])} "
                         f"was found for this model ({kind}); token counts seen: {sorted(st.acc)}.")
    P = P / P.sum(-1, keepdim=True).clamp_min(1e-12)              # renormalise over text tokens
    keep = [r for r in rows if 0 <= r < n_txt]
    H = P[:, keep].mean(-1)                                       # [n_img]
    T, h, w = grid
    heat = H.reshape(T, h, w).float()
    heat = heat - heat.amin(dim=(1, 2), keepdim=True)
    heat = heat / heat.amax(dim=(1, 2), keepdim=True).clamp_min(1e-12)
    oh, ow = out_hw if out_hw else (h * 16, w * 16)
    heat_up = F.interpolate(heat[:, None], size=(oh, ow), mode="bilinear", align_corners=False)[:, 0].clamp(0, 1)
    mask = (heat_up >= threshold).float()
    pts = []
    for f in range(heat_up.shape[0]):
        i = int(torch.argmax(heat_up[f]))
        pts.append([i % ow, i // ow])
    print(f"{LOG}[RefAM] {count} attention reads, phrase words {matched}, point {pts[0]} on {ow}x{oh}")
    return heat_up.cpu(), mask.cpu(), json.dumps(pts[0] if len(pts) == 1 else pts)
