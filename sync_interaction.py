# sync_interaction.py
#
# Interaction Sync Guider: a SyncCFG successor that adds an explicit
# audio-video interaction term (a ZLD combination of two papers).
#
# Joint Residual Reweighting (arXiv 2606.25672) splits CFG for a joint AV
# model into the audio-prompt effect T, the video-prompt effect S and an
# interaction residual I:
#     v_null = f(-,-)  v_a = f(A,-)  v_b = f(-,B)  v_full = f(A,B)
#     T = v_a - v_null, S = v_b - v_null, I = v_full - v_a - v_b + v_null
# I is the part that only appears when both prompts are present, but it says
# nothing about *where* audio and video should bind. The Attention Triangle
# (arXiv 2609.03586) says where: the source object's region in the video and
# the sound's frames in the audio, linked through the A<->V attention edges.
#
# This guider adds one more branch, the full prompt with both A<->V
# cross-modal attention edges cut, and its difference to the full branch,
#     X = v_full - v_cut              (what the A<->V link contributes)
# and weights the two interaction terms by a binding map W:
#     out = v_full + g_a T + g_b S + g_i (W * I) + g_x (W * X)
# W comes from the Attention Triangle node's source / sound masks when the
# model was patched by it, from an optional video MASK, or from the energy of
# X itself (where the A<->V link is doing something), normalised per stream.
# g_a = g_b = g_i = cfg - 1 and g_x = 0 is plain CFG. Five model calls per
# step during the first `steps_fraction` of the run, plain CFG after.

import torch
import torch.nn.functional as F

import comfy.samplers

from .guidance_utils import split, join, no_prefix_cache, step_fraction
from .av_guidance import offsync_options, model_kind
from .guidance_utils import ranged

LOG = "[ZLD][InteractionSync]"


def _one(inner, cond, x, t, mo):
    return comfy.samplers.calc_cond_batch(inner, [cond], x, t, mo)[0]


def _norm01(e):
    lo, hi = e.amin(), e.amax()
    return (e - lo) / (hi - lo).clamp_min(1e-8)


def _blur3(m):
    """Small spatial blur of [T, H, W] (or [T])."""
    if m.ndim == 1:
        return F.avg_pool1d(F.pad(m[None, None], (1, 1), mode="replicate"), 3, stride=1)[0, 0]
    return F.avg_pool2d(F.pad(m[:, None], (1, 1, 1, 1), mode="replicate"), 3, stride=1)[:, 0]


class InteractionSyncGuider(comfy.samplers.CFGGuider):
    MASKS = ["auto (triangle masks, else interaction energy)", "interaction energy", "video mask input", "none"]

    def __init__(self, model_patcher, g_a, g_b, g_i, g_x, steps_fraction, mask_mode, mask_power, floor):
        super().__init__(model_patcher)
        self.g_a, self.g_b, self.g_i, self.g_x = g_a, g_b, g_i, g_x
        self.frac, self.mask_mode, self.power, self.floor = steps_fraction, mask_mode, mask_power, floor
        self.video_mask = None
        self.kind = model_kind(model_patcher)
        self.log_once = False

    def _triangle(self):
        to = self.model_patcher.model_options.get("transformer_options", {})
        return to.get("zld_triangle", None)

    def _video_weight(self, part, X_part):
        """[1, 1, T, H, W] weight for a video latent part [B, C, T, H, W]."""
        T, H, W = part.shape[2:]
        st = self._triangle() if self.mask_mode.startswith("auto") else None
        m = None
        if st is not None:
            v = st.masks.get("v_src")
            if v is not None:
                for p in (1, 2):
                    t, h, w = T, (H + p - 1) // p, (W + p - 1) // p
                    if v.numel() == t * h * w:
                        m = v.reshape(t, h, w).float()
                        break
        if m is None and self.mask_mode == "video mask input" and self.video_mask is not None:
            vm = self.video_mask.float()
            if vm.ndim == 2:
                vm = vm[None]
            m = F.interpolate(vm[None, None], size=(T, H, W), mode="trilinear", align_corners=False)[0, 0]
        if m is None:
            e = X_part.float().pow(2).mean(dim=(0, 1))          # [T, H, W]
            m = _blur3(_norm01(e)) ** self.power
        else:
            m = F.interpolate(m[None, None].to(part.device), size=(T, H, W), mode="nearest")[0, 0]
        m = self.floor + (1 - self.floor) * m.to(part.device)
        return m[None, None].to(part.dtype)

    def _audio_weight(self, part, X_part, j_axis):
        n = part.shape[j_axis]
        st = self._triangle() if self.mask_mode.startswith("auto") else None
        m = None
        if st is not None:
            a = st.masks.get("a_snd")
            if a is not None:
                m = F.interpolate(a.float()[None, None].to(part.device), size=n, mode="linear",
                                  align_corners=False)[0, 0]
        if m is None:
            dims = [d for d in range(X_part.ndim) if d != j_axis]
            e = X_part.float().pow(2).mean(dim=dims)
            m = _blur3(_norm01(e)) ** self.power
        m = self.floor + (1 - self.floor) * m
        shape = [1] * part.ndim
        shape[j_axis] = n
        return m.reshape(shape).to(part.dtype)

    def _weights(self, x, X, shapes):
        parts, Xp = split(x, shapes), split(X, shapes)
        if self.mask_mode == "none":
            return None
        ws = []
        for j, (p, xp) in enumerate(zip(parts, Xp)):
            if j == 0 and p.ndim == 5:
                ws.append(self._video_weight(p, xp).expand_as(p))
            elif j == 1:
                ax = p.ndim - 1 if self.kind == "h3" else 2
                ws.append(self._audio_weight(p, xp, ax).expand_as(p))
            else:
                ws.append(torch.ones_like(p))
        return join(ws, x, shapes)

    def predict_noise(self, x, timestep, model_options={}, seed=None):
        mo = no_prefix_cache(model_options)
        neg, pos = self.conds.get("negative"), self.conds.get("positive")
        a_c, b_c = self.conds.get("audio_positive"), self.conds.get("video_positive")
        frac = step_fraction(timestep, model_options)
        if a_c is None or b_c is None or (frac is not None and frac >= self.frac - 1e-6 and not ranged(model_options)):
            return super().predict_noise(x, timestep, model_options, seed)
        v_null = _one(self.inner_model, neg, x, timestep, mo)
        v_a = _one(self.inner_model, a_c, x, timestep, mo)
        v_b = _one(self.inner_model, b_c, x, timestep, mo)
        v_full = _one(self.inner_model, pos, x, timestep, mo)
        T, S = v_a - v_null, v_b - v_null
        I = v_full - v_a - v_b + v_null
        out = v_full + self.g_a * T + self.g_b * S
        shapes = getattr(self.inner_model, "latent_shapes", None)
        X = None
        if self.g_x != 0:
            mo_cut = offsync_options(mo, self.kind) if self.kind else None
            if mo_cut is not None:
                X = v_full - _one(self.inner_model, pos, x, timestep, mo_cut)
            elif not self.log_once:
                print(f"{LOG} this model has no separable audio/video attention; the X term is off.")
        W = self._weights(x, X if X is not None else I, shapes)
        Wi = W if W is not None else 1.0
        out = out + self.g_i * Wi * I
        if X is not None:
            out = out + self.g_x * Wi * X
        if not self.log_once:
            ri = float(I.float().norm() / (v_full - v_null).float().norm().clamp_min(1e-8))
            rx = float(X.float().norm() / (v_full - v_null).float().norm().clamp_min(1e-8)) if X is not None else 0.0
            src = "triangle masks" if (self._triangle() is not None and self.mask_mode.startswith("auto")) else self.mask_mode
            print(f"{LOG} |I|/|full-null| {ri:.3f}, |X|/|full-null| {rx:.3f}, binding map: {src}")
            self.log_once = True
        return out
