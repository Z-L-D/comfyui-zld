# native_anchor.py
#
# Native Anchor Guider: resolution-equivariant guidance (REG, arXiv 2612.42348) for pictures larger than the model was
# trained for. Written from the paper; the authors' repository has no licence and none of its code is used.
#
# At a size r times the trained one, the coarse part of the model's prediction drifts (repeated subjects, warped layout)
# while its fine detail stays good. The coarse part is therefore taken from the same noisy latent, averaged down to the
# size the model knows. Averaging q x q latent cells leaves the picture alone and divides the noise by q:
#     x~ = avgpool_q(x),   c = (1 - s) + s/q,   x' = x~ / c,   s' = (s/q) / c
# is again a valid noisy latent of a flow model, at the lower noise level s'. One step runs the model on the full latent,
# on every halved size that is still at least twice the trained one, and on the trained size. Both the unconditional
# estimate b and the guidance difference d = cond - uncond are then put together band by band, each band from the
# smallest pass that can see it (a Laplacian pyramid: average pooling down, bilinear up). Anchoring d alone does not
# work, by the paper's own test. Finally
#     x0 = b + w * d(below the trained size's own detail limit) + 3 w * d(above it).
#
# The extra passes see 1/q^2 of the tokens each; the paper measured 4 to 14% more time. It was tested with classifier-free guidance on
# models with their dynamic NTK / YaRN position scaling switched on (DyPE); the trained-size pass uses plain positions.
#
# Ours: q is the size ratio rounded to a whole number (so the trained-size pass can be a little smaller or larger than
# asked), latents that do not divide evenly are mirrored at the border, the 3 is a setting, and video latents are pooled
# in height and width only. A model run at cfg 1 gets the anchored b without any d; the paper did not test that.

import math

import torch.nn.functional as F

import comfy.model_sampling
import comfy.samplers

from .guidance_utils import (apply_post_cfg, is_nested, latent_shapes_of, no_prefix_cache, ranged, step_fraction)

LOG = "[ZLD][NativeAnchor]"


def pool(x, q):
    return F.avg_pool2d(x.flatten(0, -4), q).unflatten(0, x.shape[:-3]) if x.ndim > 4 else F.avg_pool2d(x, q)


def grow(x, size):
    y = F.interpolate(x.flatten(0, -4) if x.ndim > 4 else x, size=size, mode="bilinear", align_corners=False)
    return y.unflatten(0, x.shape[:-3]) if x.ndim > 4 else y


def pad_to(x, m):
    h, w = x.shape[-2:]
    ph, pw = (-h) % m, (-w) % m
    if not (ph or pw):
        return x
    y = x.flatten(0, -4) if x.ndim > 4 else x
    y = F.pad(y, (0, pw, 0, ph), mode="reflect" if pw < w and ph < h else "replicate")
    return y.unflatten(0, x.shape[:-3]) if x.ndim > 4 else y


def anchor_factors(h, w, native):
    """Pooling factors of the smaller passes, largest first; [] when the latent is not clearly above the trained size."""
    r = (h * w) ** 0.5 / max(native, 1)
    q0 = int(r + 0.5)
    if q0 < 2:
        return []
    out, k = [q0], 2
    while (h * w) ** 0.5 / k >= 2 * native * 0.999:
        if k < q0:
            out.append(k)
        k *= 2
    return sorted(set(out), reverse=True)


def coarse_input(x, sigma, q):
    c = (1.0 - sigma) + sigma / q
    return pool(x, q) / c, (sigma / q) / c


def shrink(x, size):
    y = F.interpolate(x.flatten(0, -4) if x.ndim > 4 else x, size=size, mode="area")
    return y.unflatten(0, x.shape[:-3]) if x.ndim > 4 else y


def assemble(levels):
    """levels: coarsest first, each [.., h, w]. Returns the joined picture and
    the part of it that comes from the coarsest level."""
    low = levels[0]
    out = low
    for z in levels[1:]:
        size = z.shape[-2:]
        out = z - grow(shrink(z, out.shape[-2:]), size) + grow(out, size)
        low = grow(low, size)
    return out, low


class NativeAnchorGuider(comfy.samplers.CFGGuider):
    def set_anchor(self, native_px, detail_gain, start, end):
        self.native_px, self.gain, self.start, self.end = int(native_px), float(detail_gain), start, end
        self.told = False

    def _native_cells(self):
        lf = getattr(self.model_patcher.model, "latent_format", None)
        return self.native_px / float(getattr(lf, "spacial_downscale_ratio", 8) or 8)

    def _why_not(self, x, model_options):
        if is_nested(x) or x.ndim < 4 or len(latent_shapes_of(self) or [1]) > 1:
            return "sound-and-video latents are not supported; plain guidance is used"
        if not isinstance(self.inner_model.model_sampling, comfy.model_sampling.CONST):
            return "it needs a flow-matching model; plain guidance is used"
        if any(k in c for cs in self.conds.values() for c in (cs or []) for k in ("area", "mask", "control")):
            return "regional prompts and ControlNets are tied to the full size; plain guidance is used"
        return None

    def predict_noise(self, x, timestep, model_options={}, seed=None):
        pos, neg = self.conds.get("positive"), self.conds.get("negative")
        w = float(self.cfg)
        neg = neg or None
        plain = lambda: comfy.samplers.sampling_function(self.inner_model, x, timestep, neg, pos, w, model_options=model_options, seed=seed)
        f = step_fraction(timestep, model_options)
        if not ranged(model_options) and f is not None and not (self.start <= f < self.end or (self.end >= 1 and f >= 1)):
            return plain()
        why = self._why_not(x, model_options)
        qs = [] if why else anchor_factors(x.shape[-2], x.shape[-1], self._native_cells())
        if not qs:
            if not self.told:
                print(f"{LOG} {why or 'the picture is not at least 1.5 times the trained size; plain guidance is used'}")
                self.told = True
            return plain()
        mo = no_prefix_cache(model_options)
        s = timestep.reshape(-1)[:1].to(x)
        two = bool(neg) and abs(w - 1.0) > 1e-6
        h, wd = x.shape[-2:]
        m = 2 * math.lcm(*qs)
        xp = pad_to(x, m)

        def run(z, t):
            t = t.expand(z.shape[0])
            c = comfy.samplers.calc_cond_batch(self.inner_model, [pos], z, t, mo)[0]
            u = comfy.samplers.calc_cond_batch(self.inner_model, [neg], z, t, mo)[0] if two else c
            return u.float(), c.float()
        lv_u, lv_c = [], []
        for q in qs:
            u, c = run(*coarse_input(xp, s, q))
            lv_u.append(u)
            lv_c.append(c)
        u, c = run(x, s)                                # the full pass sees the real latent, never the padded one
        full = (pad_to(u, m), pad_to(c, m))
        b, _ = assemble(lv_u + [full[0]])
        if not self.told:
            print(f"{LOG} {wd} x {h} latent cells; extra passes at 1/{', 1/'.join(str(q) for q in qs)} size "
                  f"(+{100 * sum(1 / q ** 2 for q in qs):.0f}% tokens)")
            self.told = True
        if two:
            d, low = assemble([a - e for a, e in zip(lv_c + [full[1]], lv_u + [full[0]])])
            out = b + w * low + self.gain * w * (d - low)
        else:
            out = b
        out = out[..., :h, :wd].to(x.dtype)
        return apply_post_cfg(self.inner_model, out, c.to(x.dtype), u.to(x.dtype), pos, neg, w, x, timestep, model_options)


def build(model, positive, negative, cfg, native_px=1024, detail_gain=3.0, start=0.0, end=1.0):
    g = NativeAnchorGuider(model)
    g.set_conds(positive, negative if negative is not None else [])
    g.set_cfg(cfg)
    g.set_anchor(native_px, detail_gain, start, end)
    return g
