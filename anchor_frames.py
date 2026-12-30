# anchor_frames.py
#
# Anchor Frame Bridge (AFB, arXiv 2612.38254, ICLR 2026). Clips made from a first and a last frame tend to
# lose the subject somewhere in between. The paper's cure needs no training:
#   1. run the clip backwards: last frame first, with a prompt that tells the action in reverse. Stopping at step 15 of 50
#      and decoding the clean estimate is enough (+35 % time instead of +100 %).
#   2. score every frame, Q(n) = -(d(n-1, n) + d(n, n+1)) / 2 with d = LPIPS; the worst one sits at alpha = argmin Q / (N - 1).
#   3. take frame (N - 1)(1 - alpha) of the backwards clip, which is near one of the given frames in time and still good, and
#      pin it at alpha while generating forwards. One anchor is best for 5 s, more for longer clips.
#
# Changed: LPIPS needs weights that ComfyUI does not ship. d here compares edges and local contrast at four scales, or CLIP
# vision features when a CLIP vision model is connected. The two ends (`margin`) are never picked.
#
# With only one given frame there is no second end to run backwards from, so the paper's step 3 has nothing to borrow. What is done instead (not in
# the paper): make a draft, find where it breaks, take the last steady frame before the break, pull its colours back to the
# given frame, and pin that. The drift is then limited to the stretch after the anchor.

import torch
import torch.nn.functional as F

LOG = "[ZLD][AnchorFrames]"
MODES = ("first and last frame (paper)", "first frame only", "last frame only")


def _features(images, size=256):
    x = images[..., :3].permute(0, 3, 1, 2).float()
    s = size / min(x.shape[-2:])
    if s < 1:
        x = F.interpolate(x, scale_factor=s, mode="area")
    y = x.mean(1, keepdim=True)
    out = []
    for _ in range(4):
        if min(y.shape[-2:]) < 8:
            break
        k = 5
        mu = F.avg_pool2d(y, k, 1, k // 2, count_include_pad=False)
        sd = (F.avg_pool2d(y * y, k, 1, k // 2, count_include_pad=False) - mu * mu).clamp_min(0).sqrt()
        g = torch.cat([F.pad(y[..., 1:] - y[..., :-1], (0, 1)), F.pad(y[..., 1:, :] - y[..., :-1, :], (0, 0, 0, 1)), y - mu], 1) / (sd + 0.03)
        out.append(F.avg_pool2d(g, 2))                    # a little slack for small shifts, as LPIPS has
        y = F.avg_pool2d(y, 2)
    return out


def step_distance(images, clip_vision=None):
    """[N, H, W, 3] -> distance between neighbours [N - 1]."""
    if clip_vision is not None:
        h = clip_vision.encode_image(images[..., :3])["penultimate_hidden_states"].float()
        h = h / h.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        return (h[1:] - h[:-1]).pow(2).sum(-1).mean(1).cpu()
    d = 0
    for f in _features(images):
        d = d + (f[1:] - f[:-1]).pow(2).mean((1, 2, 3)).cpu()
    return d


def quality(d):
    """Q per frame; the end frames have one neighbour only."""
    n = len(d) + 1
    q = torch.empty(n)
    q[0], q[-1] = -d[0], -d[-1]
    if n > 2:
        q[1:-1] = -(d[1:] + d[:-1]) / 2
    return q


def worst(q, count, margin, gap):
    """Indices of the `count` worst frames, at least `gap` apart and `margin` from the ends."""
    n, out = len(q), []
    s = q.clone()
    s[:margin] = float("inf")
    s[n - margin:] = float("inf")
    for _ in range(count):
        i = int(s.argmin())
        if not torch.isfinite(s[i]):
            break
        out.append(i)
        s[max(0, i - gap):i + gap + 1] = float("inf")
    return out


def match(im, ref):
    m, s = im.mean((0, 1)), im.std((0, 1)).clamp_min(1e-4)
    M, S = ref.mean((0, 1)), ref.std((0, 1)).clamp_min(1e-4)
    return ((im - m) / s * S.clamp(0.8 * s, 1.25 * s) + M).clamp(0, 1)


def steady_before(d, brk, floor=1):
    """The last frame before the break where the clip still moves at its usual pace."""
    base = d[:max(brk - 1, 1)].median()
    i = brk - 1
    while i > floor and d[i - 1] > 1.5 * base:
        i -= 1
    return max(i, floor)


def pick(images, mode=MODES[0], count=1, margin=0.1, clip_vision=None, match_colors=True, length=0):
    """images = the draft in the order it was generated. Returns anchors [A,H,W,3], frame numbers in the final clip, quality."""
    n = images.shape[0]
    N = length or n
    if n < 5:
        raise ValueError(f"{LOG} the draft has {n} frames, at least 5 are needed.")
    d = step_distance(images, clip_vision)
    q = quality(d)
    mg = max(1, int(round(margin * n)))
    bad = worst(q, count, mg, max(2, n // (2 * count + 2)))
    if not bad:
        raise ValueError(f"{LOG} margin leaves no frame to pick from.")
    out = []
    for b in bad:
        if mode == MODES[0]:
            src = n - 1 - b                                 # (N - 1)(1 - alpha)
            pos = b                                         # alpha (N - 1), counted in the final, forward clip
            im = images[src]
        else:
            src = steady_before(d, b)
            pos = src if mode == MODES[1] else n - 1 - src
            im = match(images[src], images[0]) if match_colors else images[src]
        out.append((int(round(pos * (N - 1) / (n - 1))), src, b, im))
    seen, uniq = set(), []
    for o in sorted(out, key=lambda o: o[0]):
        if o[0] not in seen:
            seen.add(o[0])
            uniq.append(o)
    return torch.stack([o[3][..., :3] for o in uniq]), [o[0] for o in uniq], q, [(o[1], o[2]) for o in uniq]


def plot(q, marks, w=768, h=256):
    import numpy as np
    from PIL import Image, ImageDraw
    im = Image.new("RGB", (w, h), (24, 26, 30))
    dr = ImageDraw.Draw(im)
    v = -q
    top = float(v.max()) or 1.0
    X = lambda i: 24 + i / max(1, len(v) - 1) * (w - 40)
    dr.line([(X(i), h - 26 - float(a) / top * (h - 60)) for i, a in enumerate(v)], fill=(98, 170, 255), width=2)
    for src, b in marks:
        dr.line([(X(b), 24), (X(b), h - 26)], fill=(255, 98, 98), width=2)
        dr.line([(X(src), 24), (X(src), h - 26)], fill=(120, 220, 130), width=2)
    dr.text((24, 6), "change between neighbouring draft frames; red = worst spot, green = frame used", fill=(220, 222, 228))
    return torch.from_numpy(np.array(im)).float()[None] / 255


def positions(text, N):
    out = []
    for t in str(text).replace(";", ",").split(","):
        if t.strip():
            p = int(t)
            p = p + N if p < 0 else p
            if not 0 <= p < N:
                raise ValueError(f"{LOG} anchor frame {t.strip()} is outside the clip (0 to {N - 1}).")
            out.append(p)
    return out


def _fit(im, W, H):
    import comfy.utils
    return comfy.utils.common_upscale(im[..., :3].movedim(-1, 1), W, H, "bilinear", "center").movedim(1, -1)


def wan_condition(positive, negative, vae, latent, start=None, end=None, anchors=None, at=()):
    """Wan image-to-video conditioning with pinned frames anywhere. Anchors go to frame 4k, the last of the four pictures behind one latent frame:
    that is how Wan's own first-last-frame conditioning marks the end frame."""
    import node_helpers
    z = latent["samples"]
    T, h, w = z.shape[2:]
    s = vae.spacial_compression_encode()
    N, H, W = (T - 1) * 4 + 1, h * s, w * s
    image = torch.ones((N, H, W, 3)) * 0.5
    mask = torch.ones((1, 1, T * 4, h, w))
    put = []
    if start is not None:
        a = _fit(start[:N], W, H)
        image[:len(a)] = a
        mask[:, :, :len(a) + 3] = 0
    if end is not None:
        a = _fit(end[-N:], W, H)
        image[-len(a):] = a
        mask[:, :, -len(a):] = 0
    for im, p in zip([] if anchors is None else anchors, at):
        q = min(max(4 * round(p / 4), 4), N - 5)
        image[q] = _fit(im[None], W, H)[0]
        mask[:, :, q + 3] = 0
        put.append(q)
    c = {"concat_latent_image": vae.encode(image),
         "concat_mask": mask.view(1, T, 4, h, w).transpose(1, 2)}
    return node_helpers.conditioning_set_values(positive, c), node_helpers.conditioning_set_values(negative, c), latent, put


def condition(positive, negative, vae, latent, start=None, end=None, anchors=None, at="", strength=1.0):
    """Pins pictures with whatever the model uses: Wan's concat image, MiniMax H3's or LTX's guides."""
    z = latent["samples"]
    parts = z.tensors if getattr(z, "is_nested", False) else [z]
    v = parts[0]
    if v.ndim != 5:
        raise ValueError(f"{LOG} needs a video latent.")
    C = v.shape[1]
    h3 = len(parts) == 2 and C == 24
    if h3:
        from comfy_extras.nodes_minimax_h3 import FRAME_PER_TOKEN, MiniMaxH3AddGuide
        N = sum(FRAME_PER_TOKEN[k % 5] for k in range(v.shape[2]))
    else:
        N = (v.shape[2] - 1) * (8 if C == 128 else 4) + 1
    at = positions(at, N)
    if anchors is not None and len(at) != anchors.shape[0]:
        raise ValueError(f"{LOG} {anchors.shape[0]} anchor pictures but {len(at)} frame numbers.")
    if not h3 and C != 128:
        if C not in (16, 48):
            raise ValueError(f"{LOG} written for Wan, MiniMax H3 and LTX-2 video latents; this one has {C} channels.")
        return (*wan_condition(positive, negative, vae, latent, start, end, anchors, at), "Wan")
    items = ([(start[:1], 0)] if start is not None else []) + [(anchors[i:i + 1], p) for i, p in enumerate(at if anchors is not None else [])]
    items += [(end[-1:], N - 1)] if end is not None else []
    res = lambda o: getattr(o, "result", o)
    for im, p in items:
        if h3:
            positive = res(MiniMaxH3AddGuide.execute(positive, latent, p, vae=vae, image=im))[0]
        else:
            from comfy_extras.nodes_lt import LTXVAddGuide
            r = res(LTXVAddGuide.execute(positive, negative, vae, latent, im, p, strength))
            positive, negative, latent = r[0], r[1], r[2]
    return positive, negative, latent, at, "MiniMax H3" if h3 else "LTX"
