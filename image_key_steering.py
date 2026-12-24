# image_key_steering.py
#
# Image Key Steering for vision-language text encoders (arXiv 2612.36056; the repository holds only a licence so far, so
# this is written from the paper).
#
# In the deep layers of a vision-language model the attention keys of image tokens look nearly the same for every picture:
# the model has rich picture content (values) but routes attention with keys that hardly depend on it. The paper scales up
# the part that does depend on the picture, for image keys only, in the deep layers:
#
#     k' = mu + alpha (k - mu)            mu = mean image key of the layer over some unrelated pictures
#
# For models with a variable number of image tokens (Qwen-VL) mu is averaged over positions, per key head, after the rotary
# embedding, each picture counting equally. Paper: Qwen2-VL-7B, layers 21-27 of 28, alpha about 1.1-1.3.
#
# Edit models read their reference pictures through such an encoder (Qwen-Image-Edit, Qwen-Image 2.1, MiniMax H3, Krea 2
# and others), which is what this node is for. The paper measured question answering, not image generation, and its gains
# are small (e.g. 63.5 -> 64.4 on CV-Bench 2D): whether an edit follows its reference better has to be judged by eye.
#
# Without calibration pictures mu is taken from the picture itself (the mean of its own image keys). That is not the
# paper's prior; it sharpens differences between image regions instead of differences between pictures.

import types

import torch

LOG = "[ZLD][ImageKeySteering]"


class State:
    def __init__(self, alpha, lo, hi):
        self.alpha, self.lo, self.hi = float(alpha), lo, hi
        self.prior = {}           # layer -> [heads, d]
        self.spans = []
        self.seq = 0
        self.record = None        # layer -> list of per-image means, while calibrating
        self.steered = 0


def find_decoder(root):
    """(path, module) of the encoder's language model: a module with .layers whose blocks have self_attn."""
    import comfy.text_encoders.llama as L
    for name, m in root.named_modules():
        layers = getattr(m, "layers", None)
        if isinstance(layers, torch.nn.ModuleList) and len(layers) > 1 and hasattr(m, "embed_tokens") \
                and all(isinstance(getattr(b, "self_attn", None), L.Attention) for b in layers):
            return name, m
    return None, None


def make_forward(decoder, st):
    fwd = decoder.forward

    def forward(*args, **kwargs):
        info = kwargs.get("embeds_info") or []
        st.spans = [(int(e["index"]), int(e["index"]) + int(e["size"])) for e in info if e.get("type") == "image"]
        emb = kwargs.get("embeds")
        st.seq = emb.shape[1] if emb is not None else 0
        try:
            return fwd(*args, **kwargs)
        finally:
            st.spans = []
    return forward


def make_attention(attn, st, layer):
    """The layer's own forward with the step after the rotary embedding extended. Working at this point also puts the
    steered keys into the cache of a generating model."""
    src = type(attn).forward
    base = src.__globals__["apply_rope"]

    def apply_rope(xq, xk, *a, **k):
        xq, xk = base(xq, xk, *a, **k)
        if not st.spans or xk.shape[2] != st.seq:
            return xq, xk
        if st.record is not None:
            for a0, b0 in st.spans:
                st.record.setdefault(layer, []).append(xk[0, :, a0:b0].float().mean(1).cpu())
            return xq, xk
        xk = xk.clone()
        for a0, b0 in st.spans:
            k0 = xk[:, :, a0:b0].float()
            mu = st.prior.get(layer)
            mu = k0.mean(2, keepdim=True) if mu is None else mu.to(k0)[None, :, None]
            xk[:, :, a0:b0] = (mu + st.alpha * (k0 - mu)).to(xk.dtype)
        st.steered += 1
        return xq, xk
    fn = types.FunctionType(src.__code__, dict(src.__globals__, apply_rope=apply_rope), src.__name__, src.__defaults__, src.__closure__)
    fn.__kwdefaults__ = src.__kwdefaults__
    return types.MethodType(fn, attn)


def _encode(clip, img):
    for kw in ({"images": [img]}, {"image": img}):
        yield clip.encode_from_tokens(clip.tokenize("Describe the image.", **kw))


def apply_steering(clip, alpha=1.2, start=0.75, end=1.0, images=None):
    c = clip.clone()
    path, dec = find_decoder(c.cond_stage_model)
    if dec is None:
        raise ValueError(f"{LOG} this text encoder has no vision-language decoder of a supported kind (Qwen-VL and similar)")
    n = len(dec.layers)
    lo = min(n - 1, int(round(start * n)))
    hi = max(lo, min(n, int(round(end * n))) - 1)
    st = State(alpha, lo, hi)
    pre = path + "." if path else ""
    c.patcher.add_object_patch(pre + "forward", make_forward(dec, st))
    for i in range(lo, hi + 1):
        c.patcher.add_object_patch(f"{pre}layers.{i}.self_attn.forward", make_attention(dec.layers[i].self_attn, st, i))
    count = 0
    if images is not None:
        st.record = {}
        try:
            for k in range(images.shape[0]):
                for _ in _encode(c, images[k:k + 1, ..., :3]):
                    if st.record and len(st.record[lo]) > count:
                        break
                count = len(st.record.get(lo, []))
        finally:
            rec, st.record = st.record, None
        if not count:
            raise ValueError(f"{LOG} the encoder did not read the calibration pictures as image tokens")
        st.prior = {k: torch.stack(v).mean(0) for k, v in rec.items()}
    print(f"{LOG} layers {lo}-{hi} of {n}, alpha {alpha}; prior from "
          + (f"{count} pictures" if count else "each picture's own mean key (no calibration pictures connected)"))
    return c, st
