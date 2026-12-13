# motion_gate.py
#
# Motion floor for the video search samplers, after "The Inactivity Shortcut"
# (arXiv 2612.04640): Best-of-N selection with physics or consistency rewards
# quietly prefers near-static clips, because a clip that barely moves has
# nothing to get wrong. The paper's fix is to screen candidates for motion and
# texture before the main ranking. This gate does that on the x0 preview of
# each candidate, with no decode and no model call:
#
#   motion   m = mean |x0[t+1] - x0[t]| / std(x0)          (temporal change)
#   texture  q = mean |lap(x0[t+1] - x0[t])| / mean |x0[t+1] - x0[t]|
#                (how much of the change is spatial detail rather than a
#                 global fade, a brightness drift or a smear)
#   energy   e = m * q ** texture_weight
#
# A candidate is gated when e < floor_ratio x the median e of the pool (and,
# if min_energy > 0, when e < min_energy). Gated candidates are ranked after
# every passing candidate, whatever their score, so they are pruned first. If
# every candidate is gated the gate steps aside and says so. Image latents
# (no time axis) pass untouched.
#
# The paper's own Motion-Texture Reward formula was not available when this
# was written; this is a latent-space stand-in with the same role.

import torch

from .guidance_utils import split

LOG = "[ZLD][MotionFloor]"


def _lap(t):
    """Spatial Laplacian magnitude of [..., H, W]."""
    if t.shape[-1] < 3 or t.shape[-2] < 3:
        return t.abs()
    return (t[..., 1:-1, 2:] + t[..., 1:-1, :-2] + t[..., 2:, 1:-1] + t[..., :-2, 1:-1] - 4 * t[..., 1:-1, 1:-1]).abs()


def motion_texture(video):
    """video [B, C, T, H, W] (x0, model space) -> (motion [B], texture [B]); None if there is no time axis."""
    if video.ndim != 5 or video.shape[2] < 2:
        return None
    v = video.float()
    d = v[:, :, 1:] - v[:, :, :-1]
    b = v.shape[0]
    std = v.reshape(b, -1).std(1).clamp_min(1e-6)
    md = d.abs().reshape(b, -1).mean(1)
    motion = md / std
    texture = _lap(d).reshape(b, -1).mean(1) / md.clamp_min(1e-8)
    return motion, texture


class MotionGate:
    def __init__(self, floor_ratio=0.5, texture_weight=0.5, min_energy=0.0, skip_first_frame=True):
        self.floor_ratio = float(floor_ratio)
        self.texture_weight = float(texture_weight)
        self.min_energy = float(min_energy)
        self.skip_first = bool(skip_first_frame)
        self._warned_image = False

    def energy(self, x0, shapes):
        part = split(x0, shapes)[0]
        if part.ndim == 5 and self.skip_first and part.shape[2] > 2:
            # LTX-2 / H3: the first latent frame is a single image frame (causal VAE); it would add a jump
            part = part[:, :, 1:]
        mt = motion_texture(part)
        if mt is None:
            return None
        m, q = mt
        e = m * q.clamp_min(1e-6) ** self.texture_weight
        return float(e[0]), float(m[0]), float(q[0])

    def mask(self, x0s, shapes):
        """[bool gated] per candidate (None entries in x0s are never gated), plus a log string."""
        stats = [self.energy(x, shapes) if x is not None else None for x in x0s]
        es = [s[0] for s in stats if s is not None]
        if not es:
            if not self._warned_image:
                print(f"{LOG} the latent has no time axis (image): the motion floor is off")
                self._warned_image = True
            return [False] * len(x0s), ""
        med = float(torch.tensor(es).median())
        floor = max(self.floor_ratio * med, self.min_energy)
        gated = [s is not None and s[0] < floor for s in stats]
        if all(gated[i] for i, s in enumerate(stats) if s is not None):
            msg = f"every candidate is under the motion floor {floor:.4f}; gate stepped aside"
            return [False] * len(x0s), msg
        parts = ", ".join(("-" if s is None else f"{s[0]:.3f}{'*' if g else ''}") for s, g in zip(stats, gated))
        return gated, f"motion energy {parts} (floor {floor:.4f}, * = gated)"

    def apply(self, scores, x0s, shapes):
        """Scores with gated candidates moved below every passing one (their own order is kept)."""
        gated, msg = self.mask(x0s, shapes)
        if msg:
            print(f"{LOG} {msg}")
        if not any(gated):
            return list(scores), gated
        big = 1e6 + 2.0 * max(abs(s) for s in scores)
        return [s - big if g else s for s, g in zip(scores, gated)], gated
