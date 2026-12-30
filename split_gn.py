# split_gn.py
#
# Split-GN VAE Decode, from "CausalFlow: Blocking Background Drift at Its Source in Multi-Turn Flow Editing"
# (arXiv 2612.43195, sections 3.3 and G; no code published). A VAE decoder's GroupNorm layers take their mean and spread
# over the whole picture, so an edit in one corner shifts the colour and contrast of every other pixel. Here the source
# latent is decoded first and each layer's statistics are kept; the edited latent is then normalised twice and blended:
#       h^ = M (h - mu) / sd + (1 - M) (h - mu_src) / sd_src
#       M  = max(edit mask, clip((|z - z_src| / sqrt(C) - 0.12) / 0.15, 0, 1))
# Optionally the detail that the VAE lost from the source picture, x - D(z_src), is added back wherever the latent's fine
# structure is unchanged (5x5 binomial high-pass, cosine over 3x3 windows times the ratio of the norms).
#
# Differences: the paper's masks come from the editor's own attention and grow over the turns; here the mask is an input
# and `envelope` is returned so that it can be fed into the next turn. The displacement is divided by the source latent's
# own standard deviation (about 1 on Flux.2, where 0.12 and 0.15 were set), so other latent scales work. VAEs without
# GroupNorm in the decoder (Wan, Qwen-Image, LTX-2 video, MiniMax H3) have no such coupling: the plain decode is used.

import torch
import torch.nn.functional as F

LOG = "[ZLD][SplitGN]"


def _flat(z):
    return z[:, :, 0] if z.ndim == 5 and z.shape[2] == 1 else z


def envelope(z, src, mask=None, lo=0.12, ramp=0.15):
    """[B,1,h,w]"""
    z, src = _flat(z).float(), _flat(src).float()
    d = (z - src).square().mean(1, keepdim=True).sqrt() / src.std().clamp_min(1e-6)
    m = ((d - lo) / max(ramp, 1e-6)).clamp(0, 1)
    if mask is not None:
        k = mask.float().reshape(-1, 1, *mask.shape[-2:]).to(m)
        k = F.adaptive_max_pool2d(k, m.shape[-2:]) if k.shape[-1] >= m.shape[-1] and k.shape[-2] >= m.shape[-2] else F.interpolate(k, size=m.shape[-2:], mode="bilinear")
        m = torch.maximum(m, k[:1].expand_as(m) if len(k) != len(m) else k)
    return m


def reshaped(z, src):
    """[B,1,h,w] 0 where the fine structure is as in the source, 1 where it is new."""
    z, src = _flat(z).float(), _flat(src).float()
    b = torch.tensor([1., 4., 6., 4., 1.], device=z.device)
    k = (b[:, None] * b / 256).expand(z.shape[1], 1, 5, 5)
    hi = lambda x: x - F.conv2d(F.pad(x, (2, 2, 2, 2), mode="replicate"), k, groups=x.shape[1])
    a, s = hi(z), hi(src).expand_as(z)
    pool = lambda x: F.avg_pool2d(F.pad(x.sum(1, keepdim=True), (1, 1, 1, 1), mode="replicate"), 3, 1)
    aa, ss, dot = pool(a * a).sqrt(), pool(s * s).sqrt(), pool(a * s)
    small = 1e-4 * src.std()
    keep = dot / (aa * ss).clamp_min(1e-12) * torch.minimum(aa, ss) / torch.maximum(aa, ss).clamp_min(1e-12)
    return torch.where((aa < small) & (ss < small), torch.zeros_like(keep), 1 - keep.clamp(0, 1))


def _locate(tile, full):
    """Row and column of a tile inside the full latent (tiled decoding gives no position)."""
    h, w = tile.shape[-2:]
    H, W = full.shape[-2:]
    if (h, w) == (H, W):
        return 0, 0
    hit = (full[0, :, :H - h + 1, :W - w + 1] == tile[0, :, :1, :1]).all(0).nonzero().tolist()
    for y, x in hit:
        if torch.equal(full[:1, :, y:y + h, x:x + w], tile[:1]):
            return y, x
    raise RuntimeError("Split-GN: a decoded tile could not be matched to the source latent.")


class _Split:
    def __init__(self, vae, src, env):
        self.vae, self.src, self.env = vae, src, env
        self.net = vae.first_stage_model
        self.layers = [m for m in self.net.modules() if isinstance(m, torch.nn.GroupNorm)]
        self.saved, self.mode, self.calls, self.cur = {}, None, 0, None

    def _norm(self, m, old):
        def forward(x):
            if self.mode is None:
                return old(x)
            key = (self.calls, id(m), self.count.setdefault(id(m), 0))
            self.count[id(m)] += 1
            g = x.float().reshape(x.shape[0], m.num_groups, -1)
            mu, var = g.mean(-1, keepdim=True), g.var(-1, unbiased=False, keepdim=True)
            if self.mode == "source":
                self.saved[key] = (mu.mean(0, keepdim=True), var.mean(0, keepdim=True))
                return old(x)
            if key not in self.saved:
                raise RuntimeError("Split-GN: the source and the edit were decoded in a different order (tile sizes changed in between). Free some memory and try again.")
            mu0, var0 = (t.to(g) for t in self.saved[key])
            # the affine step is linear in the normalised feature: old(x) = scale * (h - mu)/sd + shift, so the second
            # version is old(x) moved by scale * (difference), read off by running the layer's own weights
            new, ref = (g - mu) / (var + m.eps).sqrt(), (g - mu0) / (var0 + m.eps).sqrt()
            M = F.interpolate(self.cur.to(g), size=x.shape[-2:], mode="bilinear")
            if x.ndim == 5:
                M = M[:, :, None]
            if len(M) != len(x):
                M = M.repeat_interleave(len(x) // len(M), 0)
            h = M * new.view_as(x) + (1 - M) * ref.view_as(x)
            if m.weight is None:
                return h.to(x.dtype)
            import comfy.ops
            w, b, off = comfy.ops.cast_bias_weight(m, x, offloadable=True) if hasattr(m, "comfy_cast_weights") else (m.weight, m.bias, None)
            s = (1, -1) + (1,) * (x.ndim - 2)
            out = (h * w.float().view(s) + b.float().view(s)).to(x.dtype)
            if hasattr(m, "comfy_cast_weights"):
                comfy.ops.uncast_bias_weight(m, w, b, off)
            return out
        return forward

    def __enter__(self):
        self.old = [(m, m.__dict__.get("forward")) for m in self.layers]
        for m in self.layers:
            m.forward = self._norm(m, m.forward)
        dec, self.had = self.net.decode, self.net.__dict__.get("decode")

        def decode(z, *a, **k):
            self.count = {}
            if self.mode == "edit":
                y, x = self.where.get(self.calls, (0, 0))
                self.cur = self.env[..., y:y + z.shape[-2], x:x + z.shape[-1]]
                if len(self.cur) != len(z):
                    self.cur = self.cur[self.calls % len(self.cur)][None]
            elif self.mode == "source":
                self.where[self.calls] = _locate(z, self.src.to(z))
            out = dec(z, *a, **k)
            self.calls += 1
            return out
        self.where = {}
        self.net.decode = decode
        return self

    def __exit__(self, *e):
        for m, f in self.old:
            if f is None:
                m.__dict__.pop("forward", None)
            else:
                m.forward = f
        if self.had is None:
            self.net.__dict__.pop("decode", None)
        else:
            self.net.decode = self.had
        self.saved.clear()

    def run(self, z, mode, tile):
        self.mode, self.calls = mode, 0
        try:
            return self.vae.decode_tiled(z, tile_x=tile, tile_y=tile, overlap=max(2, tile // 4)) if tile else self.vae.decode(z)
        finally:
            self.mode = None


def decode(vae, edited, source, mask=None, source_image=None, residual=1.0, lo=0.12, ramp=0.15, tile=0):
    """(pixels, envelope at picture size, note)"""
    z, s = edited, source[:1]
    if getattr(z, "is_nested", False) or _flat(z).ndim != 4:
        raise ValueError("Split-GN VAE Decode works on still pictures: connect picture latents (video decoders are not coupled this way).")
    if z.shape[1:] != s.shape[1:]:
        raise ValueError(f"Split-GN VAE Decode: the edited latent {tuple(z.shape)} and the source latent {tuple(s.shape)} must have the same size.")
    env = envelope(z, s, mask, lo, ramp)
    split = _Split(vae, _flat(s), None)
    notes = []
    if split.layers:
        out = []
        with split:
            src_px = split.run(s, "source", tile)
            used = len({k[1] for k in split.saved})
            for i in range(len(z)):                       # one at a time, so that both decodes run the same way
                split.env = env[i:i + 1]
                out.append(split.run(z[i:i + 1], "edit", tile))
        px = torch.cat(out)
        notes.append("this VAE has no GroupNorm in its decoder, so an edit cannot leak through it: plain decode" if not used else f"{used} GroupNorm layers use the source's statistics outside the edit ({100 * float((env < 0.5).float().mean()):.0f}% of the picture)")
    else:
        px = vae.decode(z)
        src_px = vae.decode(s) if source_image is not None else None
        notes.append("this VAE has no GroupNorm in its decoder, so an edit cannot leak through it: plain decode")
    if px.ndim == 5:
        px, src_px = px.flatten(0, 1), src_px if src_px is None else src_px.flatten(0, 1)
    if source_image is not None and residual > 0:
        x = source_image[:1, ..., :3].to(px)
        if x.shape[1:3] != px.shape[1:3]:
            raise ValueError(f"Split-GN VAE Decode: source_image is {x.shape[2]}x{x.shape[1]} but the picture decodes to {px.shape[2]}x{px.shape[1]}. Connect the picture as it went into VAE Encode, or leave source_image empty.")
        R = reshaped(z, s) * (env > 0)
        R = F.interpolate(R, size=px.shape[1:3], mode="bilinear").movedim(1, -1).to(px)
        px = (px + residual * (1 - R) * (x - src_px.to(px))).clamp(0, 1)
        notes.append("the source's fine detail was added back where it is unchanged")
    big = F.interpolate(env, size=px.shape[1:3], mode="bilinear")[:, 0]
    print(f"{LOG} " + "; ".join(notes))
    return px, big, "; ".join(notes)
