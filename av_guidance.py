# av_guidance.py
#
# Audio-video guidance that works by switching the cross-modal attention of
# a joint audio-video model off for one branch.
#
#   LTX-2 / LTX-2.x (LTXAV): native transformer_options flags
#       a2v_cross_attn = False   video stops attending to audio
#       v2a_cross_attn = False   audio stops attending to video
#   MiniMax H3 (one joint self-attention over the packed sequence): an
#       attention override splits the queries by modality and runs each group
#       over the allowed keys only, which is exact (no -inf masks, flash
#       attention still used).
#
#   SyncphonyGuider    Syncphony audio-sync guidance (arXiv 2509.21893)
#       x0 = c + w_sync (c - c_offsync) + w_text (c - u)
#   CounterFlowGuider  CounterFlow (arXiv 2605.18916), two phases
#       phase 1: n + w_mod (m - n) + w_txt (tar - src)
#       phase 2: n + w_cfg (tar - src)
#       n = no modality link, null text; m = modality link, null text;
#       tar / src = no modality link, target / source text.
#   CAVC               cross-modal audio-visual cache for LTX-2
#       (arXiv 2610.30854): once the audio prediction stops changing, freeze
#       it and run only the video stream (audio stream and both cross-modal
#       attentions skipped) until the last few steps.

import torch

import comfy.samplers
import comfy.utils

from .guidance_utils import schedule_position, apply_post_cfg, no_prefix_cache
from .guidance_utils import ranged

LOG = "[ZLD]"

DIRECTIONS = ["both", "audio->video only", "video->audio only"]

H3_VIDEO_KINDS = ("video", "ref_img", "cond")
H3_AUDIO_KINDS = ("audio", "ref_audio", "cond_audio")


def diffusion_model(model_patcher_or_model):
    m = getattr(model_patcher_or_model, "model", model_patcher_or_model)
    return getattr(m, "diffusion_model", m)


def model_kind(model_patcher_or_model):
    n = type(diffusion_model(model_patcher_or_model)).__name__
    if n == "LTXAVModel":
        return "ltxav"
    if "MiniMax" in n or "H3" in n:
        return "h3"
    return None


def _chain(prev):
    def call(func, *a, **kw):
        if prev is not None:
            return prev(func, *a, **kw)
        return func(*a, **kw)
    return call


def _spans(layout, kinds):
    return [(a, b) for a, b, k in layout.segments if k in kinds]


def _index(spans, device):
    if not spans:
        return None
    return torch.cat([torch.arange(a, b, device=device) for a, b in spans])


def h3_block_override(prev, q_kinds_a, k_kinds_block_a, q_kinds_b, k_kinds_block_b):
    """
    Attention override for H3: rows of kinds q_kinds_a do not see keys of kinds
    k_kinds_block_a, rows of q_kinds_b do not see k_kinds_block_b. Other rows
    see everything.
    """
    call = _chain(prev)

    def override(func, *args, **kwargs):
        if len(args) < 4:
            return call(func, *args, **kwargs)
        q, k, v, heads = args[:4]
        to = kwargs.get("transformer_options") or {}
        layout = to.get("minimax_h3_layout", None)
        if layout is None or not kwargs.get("skip_reshape", False) or q.shape[2] != k.shape[2]:
            return call(func, *args, **kwargs)
        n = q.shape[2]
        dev = q.device
        out = call(func, *args, **kwargs)                      # [B, N, H*D] (or [B,H,N,D])
        rules = [(q_kinds_a, k_kinds_block_a), (q_kinds_b, k_kinds_block_b)]
        for qk, kb in rules:
            if not qk or not kb:
                continue
            qi = _index(_spans(layout, qk), dev)
            if qi is None:
                continue
            blocked = set()
            for a, b in _spans(layout, kb):
                blocked.update(range(a, b))
            if not blocked:
                continue
            allowed = [(a, b) for a, b, kind in layout.segments if kind not in kb]
            ki = _index(allowed, dev)
            if ki is None:
                continue
            sub = call(func, q[:, :, qi], k[:, :, ki], v[:, :, ki], heads, *args[4:], **kwargs)
            if out.dim() == 3:
                out = out.clone()
                out[:, qi] = sub.to(out.dtype)
            else:
                out = out.clone()
                out[:, :, qi] = sub.to(out.dtype)
        return out

    return override


def offsync_options(model_options, kind, direction="both"):
    """
    model_options copy with cross-modal attention switched off.
    direction: both / audio->video only (video loses its view of audio) /
               video->audio only (audio loses its view of video)
    Returns None when the model has no separable audio/video streams.
    """
    mo = dict(model_options or {})
    to = dict(mo.get("transformer_options", {}))
    a2v = direction in ("both", "audio->video only")
    v2a = direction in ("both", "video->audio only")
    if kind == "ltxav":
        if a2v:
            to["a2v_cross_attn"] = False
        if v2a:
            to["v2a_cross_attn"] = False
    elif kind == "h3":
        prev = to.get("optimized_attention_override", None)
        to["optimized_attention_override"] = h3_block_override(
            prev,
            H3_VIDEO_KINDS if a2v else (), H3_AUDIO_KINDS,
            H3_AUDIO_KINDS if v2a else (), H3_VIDEO_KINDS)
    else:
        return None
    mo["transformer_options"] = to
    return mo


def _one(inner, cond, x, t, mo):
    return comfy.samplers.calc_cond_batch(inner, [cond], x, t, mo)[0]


# ----------------------------------------------------------------------------
# Syncphony
# ----------------------------------------------------------------------------

class SyncphonyGuider(comfy.samplers.CFGGuider):
    def __init__(self, model_patcher, sync_scale, direction, start_percent, end_percent):
        super().__init__(model_patcher)
        self.sync_scale = sync_scale
        self.direction = direction
        self.start, self.end = start_percent, end_percent
        self._warned = False

    def predict_noise(self, x, timestep, model_options={}, seed=None):
        kind = model_kind(self.model_patcher)
        step, total, _ = schedule_position(timestep, model_options)
        frac = step / total if step is not None else 0.0
        active = self.sync_scale != 0.0 and (ranged(model_options) or self.start <= frac < self.end + 1e-9)
        off_mo = offsync_options(model_options, kind, self.direction) if active else None
        if active and off_mo is None and not self._warned:
            print(f"{LOG}[Syncphony] model has no separate audio/video streams (needs LTX-2 or H3); plain CFG.")
            self._warned = True
        if off_mo is None:
            return super().predict_noise(x, timestep, model_options, seed)
        pos, neg = self.conds.get("positive"), self.conds.get("negative")
        c = _one(self.inner_model, pos, x, timestep, model_options)
        u = _one(self.inner_model, neg, x, timestep, model_options) if neg is not None else c
        o = _one(self.inner_model, pos, x, timestep, off_mo)
        out = c + self.sync_scale * (c - o) + (self.cfg - 1.0) * (c - u)
        return apply_post_cfg(self.inner_model, out, c, u, pos, neg, self.cfg, x, timestep, model_options)


# ----------------------------------------------------------------------------
# CounterFlow
# ----------------------------------------------------------------------------

class CounterFlowGuider(comfy.samplers.CFGGuider):
    """
    conds: positive = target text, negative = null text, source = source text,
    optional modality = a conditioning that carries the other modality (for
    models without A/V streams); on LTX-2 / H3 the modality link is the
    cross-modal attention itself (direction picks which way).
    """

    def __init__(self, model_patcher, w_mod, w_txt, w_cfg, switch_percent, direction):
        super().__init__(model_patcher)
        self.w_mod, self.w_txt, self.w_cfg = w_mod, w_txt, w_cfg
        self.switch = switch_percent
        self.direction = direction

    def predict_noise(self, x, timestep, model_options={}, seed=None):
        kind = model_kind(self.model_patcher)
        step, total, _ = schedule_position(timestep, model_options)
        frac = step / total if step is not None else 0.0
        neg, tar = self.conds.get("negative"), self.conds.get("positive")
        src = self.conds.get("source", None) or neg
        mod_cond = self.conds.get("modality", None)
        model_options = no_prefix_cache(model_options)
        if mod_cond is not None:
            no_link = model_options           # modality is carried by its own cond
            n = _one(self.inner_model, neg, x, timestep, no_link)
        else:
            no_link = offsync_options(model_options, kind, self.direction) or model_options
            n = _one(self.inner_model, neg, x, timestep, no_link)
        t_tar = _one(self.inner_model, tar, x, timestep, no_link)
        t_src = _one(self.inner_model, src, x, timestep, no_link)
        if frac < self.switch:
            if mod_cond is not None:
                m = _one(self.inner_model, mod_cond, x, timestep, model_options)
            else:
                m = _one(self.inner_model, neg, x, timestep, model_options)
            out = n + self.w_mod * (m - n) + self.w_txt * (t_tar - t_src)
        else:
            out = n + self.w_cfg * (t_tar - t_src)
        return out


# ----------------------------------------------------------------------------
# CAVC (LTX-2)
# ----------------------------------------------------------------------------

class CAVCState:
    def __init__(self, theta, window, t_ref, start_percent):
        self.theta, self.window, self.t_ref, self.start = theta, window, t_ref, start_percent
        self.reset()

    def reset(self):
        self.prev = {}        # key -> previous audio x0
        self.below = {}       # key -> consecutive steps under theta
        self.cache = {}       # key -> frozen audio x0
        self.last_sigma = None
        self.full_calls = 0
        self.cached_calls = 0
        self.freezes = []     # (sigma, delta, branch) per freeze, for the run log

    def log_run(self):
        """End of a sampling run (OUTER_SAMPLE wrapper): the run log for comfy-compare (see runlog.py)."""
        tot = self.full_calls + self.cached_calls
        if getattr(self, "log_tag", "") and tot:
            from .runlog import emit
            msg = f"{LOG}[CAVC] audio stream skipped on {self.cached_calls}/{tot} model calls"
            emit(self.log_tag, "LTX2AudioVisualCache", msg,
                 metrics={"calls": tot, "calls_audio_skipped": self.cached_calls,
                          "audio_skipped_fraction": self.cached_calls / tot, "freezes": len(self.freezes),
                          "first_freeze_sigma": self.freezes[0][0] if self.freezes else None},
                 settings={"threshold": self.theta, "window": self.window, "final_full_steps": self.t_ref,
                           "start_percent": self.start},
                 events=[{"sigma": a, "delta": b, "branch": str(c)} for a, b, c in self.freezes])
        self.reset()


def make_cavc_wrapper(state, prev_wrapper=None):
    def wrapper(apply_model, args):
        x, t, c = args["input"], args["timestep"], args["c"]
        key = tuple(args.get("cond_or_uncond", []))
        s = float(t.flatten()[0])
        if state.last_sigma is not None and s > state.last_sigma + 1e-6:
            if state.full_calls or state.cached_calls:
                print(f"{LOG}[CAVC] audio stream skipped on {state.cached_calls}/"
                      f"{state.cached_calls + state.full_calls} model calls")
            state.reset()
        state.last_sigma = s
        to = c.get("transformer_options", {})
        sig = to.get("sample_sigmas", None)
        shapes = c.get("latent_shapes", None)

        def run(a_model, cc):
            if prev_wrapper is not None:
                return prev_wrapper(a_model, {**args, "c": cc})
            return a_model(x, t, **cc)

        steps_left = None
        frac = 0.0
        if sig is not None:
            steps_left = int((sig <= s + 1e-6).sum()) - 1
            total = len(sig) - 1
            frac = (total - steps_left) / max(total, 1)
        if shapes is None or len(shapes) < 2 or x.ndim != 3:
            return run(apply_model, c)
        refresh_zone = steps_left is not None and steps_left <= state.t_ref
        if key in state.cache and not refresh_zone:
            to2 = dict(to)
            to2["run_ax"] = False
            to2["a2v_cross_attn"] = False
            to2["v2a_cross_attn"] = False
            out = run(apply_model, {**c, "transformer_options": to2})
            parts = comfy.utils.unpack_latents(out, shapes)
            cached = state.cache[key]
            if cached.shape == parts[1].shape:
                parts[1] = cached.to(parts[1].dtype)
                state.cached_calls += 1
                return comfy.utils.pack_latents(parts)[0]
        out = run(apply_model, c)
        state.full_calls += 1
        if refresh_zone:
            state.cache.pop(key, None)
            return out
        a = comfy.utils.unpack_latents(out, shapes)[1].detach()
        if key in state.prev and state.prev[key].shape == a.shape and frac >= state.start:
            delta = float((a.float() - state.prev[key].float()).abs().mean())
            state.below[key] = state.below.get(key, 0) + 1 if delta < state.theta else 0
            if state.below[key] >= state.window:
                state.cache[key] = a
                print(f"{LOG}[CAVC] audio frozen at sigma {s:.3f} (delta {delta:.3f}) for branch {key}")
                state.freezes.append((s, delta, key))
        state.prev[key] = a
        return out

    return wrapper
