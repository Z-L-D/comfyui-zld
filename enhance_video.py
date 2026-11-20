"""
Scheduled Enhance-A-Video for LTX-2 and MiniMax H3.

Enhance-A-Video (Luo et al. 2025, "FETA") measures how strongly each video
token attends to the *other* latent frames, and scales the video
self-attention output by

    score = clamp(mean_off_diagonal(temporal_softmax(q k^T)) * (T + tau), min=1)

where T is the number of latent frames and tau is the enhance weight. A
higher tau gives a larger boost to cross-frame information, which smooths
flicker and sharpens detail. tau here comes from a per-step schedule.

Hooking: both LTX-2 and H3 route their attention through
comfy.ldm.modules.attention.optimized_attention, which honours
transformer_options["optimized_attention_override"]. We install an override
on a clone of the model. Any override that was already there is chained,
not replaced.

  * LTX-2: a DIFFUSION_MODEL wrapper records the latent grid (frames, tokens
    per frame) from the input latent, then the override picks out the video
    self-attention calls by shape. Guide/keyframe tokens appended after the
    video tokens are left alone.
  * H3: the model publishes transformer_options["minimax_h3_layout"]; the
    target "video" segment of that packed sequence is the only part touched.
    Text, audio, reference and keyframe rows pass through unchanged.

Step tracking uses the current sigma against transformer_options
["sample_sigmas"], so it is correct for CFG (cond and uncond calls), for
multi-call samplers, and when the sampler's step count differs from the
schedule length (the schedule is stretched over the real steps).
"""

import torch

import comfy.patcher_extension

LOG = "[EnhanceVideo]"
_GRID_KEY = "zld_eav_grid"
_WRAPPER_KEY = "zld_enhance_video"


# ----------------------------------------------------------------------------
# schedule helpers
# ----------------------------------------------------------------------------

def parse_schedule(schedule, expected_steps):
    try:
        values = [float(x.strip()) for x in str(schedule).replace(";", ",").split(",") if x.strip()]
    except ValueError as e:
        raise ValueError(f"{LOG} could not parse schedule {schedule!r}: {e}")
    if not values:
        raise ValueError(f"{LOG} schedule is empty")
    if len(values) != expected_steps:
        raise ValueError(
            f"SCHEDULE ERROR: Expected {expected_steps} values for {expected_steps} steps, "
            f"but got {len(values)} values.\n"
            f"Your input: {schedule}\n"
            f"Parsed: {values}"
        )
    return values


def step_position(transformer_options):
    """(step_index, n_steps) from the current sigma, or (None, None) if unknown."""
    sample_sigmas = transformer_options.get("sample_sigmas", None)
    sigmas = transformer_options.get("sigmas", None)
    if sample_sigmas is None or sigmas is None:
        return None, None
    ss = sample_sigmas.flatten().float().cpu()
    n_steps = max(1, ss.numel() - 1)
    cur = float(sigmas.flatten()[0])
    # last schedule sigma at or above the current one: sub-step evaluations
    # (midpoint / 2nd order) belong to the step they started from
    idx = 0
    for i in range(n_steps):
        if float(ss[i]) >= cur - 1e-5:
            idx = i
        else:
            break
    return idx, n_steps


def tau_for_step(values, step, n_steps):
    if step is None:
        return values[0]
    if n_steps == len(values) or n_steps <= 1 or len(values) == 1:
        return values[min(step, len(values) - 1)]
    pos = step * (len(values) - 1) / (n_steps - 1)
    return values[min(int(round(pos)), len(values) - 1)]


# ----------------------------------------------------------------------------
# FETA score
# ----------------------------------------------------------------------------

def feta_score(qv, kv, frames, tau, max_spatial=512):
    """qv, kv: [B, H, T*S, D] video queries/keys (frame-major). Returns a float."""
    b, h, n, d = qv.shape
    if frames <= 1 or n % frames != 0:
        return 1.0
    s = n // frames
    q = qv.reshape(b, h, frames, s, d)
    k = kv.reshape(b, h, frames, s, d)
    if s > max_spatial:
        idx = torch.linspace(0, s - 1, max_spatial, device=q.device).round().long()
        q = q.index_select(3, idx)
        k = k.index_select(3, idx)
    # (B, S', H, T, D): attention across frames at a fixed spatial location
    q = q.permute(0, 3, 1, 2, 4).float()
    k = k.permute(0, 3, 1, 2, 4).float()
    attn = torch.softmax((q @ k.transpose(-1, -2)) * (d ** -0.5), dim=-1)
    diag = torch.diagonal(attn, dim1=-2, dim2=-1).sum(-1)
    off = (attn.sum(dim=(-2, -1)) - diag) / float(frames * frames - frames)
    return max(1.0, float(off.mean()) * (frames + tau))


def _to_bhnd(t, heads, skip_reshape):
    if skip_reshape:          # already [B, H, N, D]
        return t
    b, n, inner = t.shape     # [B, N, H*D]
    return t.reshape(b, n, heads, inner // heads).transpose(1, 2)


def _from_bhnd(t, like, skip_reshape):
    if skip_reshape:
        return t
    b, h, n, d = t.shape
    return t.transpose(1, 2).reshape(b, n, h * d)


def _scale_rows(out, a, b, n_seq, factor):
    """Multiply rows a:b of the sequence axis of an attention output by factor."""
    if out.dim() == 3 and out.shape[1] == n_seq:          # [B, N, H*D]
        return torch.cat([out[:, :a], out[:, a:b] * factor, out[:, b:]], dim=1)
    if out.dim() == 4 and out.shape[2] == n_seq:          # [B, H, N, D]
        return torch.cat([out[:, :, :a], out[:, :, a:b] * factor, out[:, :, b:]], dim=2)
    if out.dim() == 4 and out.shape[1] == n_seq:          # [B, N, H, D]
        return torch.cat([out[:, :a], out[:, a:b] * factor, out[:, b:]], dim=1)
    if out.dim() == 2 and out.shape[0] == n_seq:          # [N, H*D]
        return torch.cat([out[:a], out[a:b] * factor, out[b:]], dim=0)
    return out


# ----------------------------------------------------------------------------
# the patch
# ----------------------------------------------------------------------------

class _State:
    def __init__(self, values, mode, verbose, tag):
        self.values = values
        self.mode = mode            # "feta" or "temperature"
        self.verbose = verbose
        self.tag = tag
        self.last_logged = None
        self.scores = []
        self.calls = 0

    def log_step(self, step, n_steps, tau):
        if not self.verbose:
            return
        key = (step, n_steps)
        if key == self.last_logged:
            return
        if self.last_logged is not None and self.scores:
            s = self.scores
            print(f"{self.tag} step {self.last_logged[0] + 1}/{self.last_logged[1]}: "
                  f"score mean {sum(s) / len(s):.3f} (min {min(s):.3f}, max {max(s):.3f}) over {len(s)} layers")
        self.scores = []
        self.last_logged = key
        shown = "?" if step is None else f"{step + 1}/{n_steps}"
        print(f"{self.tag} step {shown} | tau={tau:.3f} | mode={self.mode}")


def _region_ltx(q, k, heads, skip_reshape, transformer_options):
    """Video span (a, b, frames) for an LTX-2 video self-attention call, else None."""
    grid = transformer_options.get(_GRID_KEY)
    if grid is None or skip_reshape or q.dim() != 3 or k.dim() != 3:
        return None
    frames, per_frame = grid
    n = frames * per_frame
    nq, nk = q.shape[1], k.shape[1]
    if nq < n or nk < n:
        return None
    # self-attention: keys are the video tokens plus any whole frames of guide tokens;
    # with a guide mask the noisy tokens come in their own call (nq == n)
    if (nk - n) % per_frame != 0 or not (nq == nk or nq == n):
        return None
    return 0, n, frames


def _region_h3(q, k, heads, skip_reshape, transformer_options):
    layout = transformer_options.get("minimax_h3_layout")
    if layout is None or q.dim() != 4 or not skip_reshape:
        return None
    if q.shape[2] != layout.seq_len or k.shape[2] != layout.seq_len:
        return None   # token refiner or anything else that is not the packed sequence
    span = None
    for a, b, kind in layout.segments:
        if kind == "video":
            span = (a, b)
    if span is None:
        return None
    frames = int(layout.signature[1])
    if frames <= 0 or (span[1] - span[0]) % frames != 0:
        return None
    return span[0], span[1], frames


def make_override(state, region_fn, prev_override=None):
    def override(func, *args, **kwargs):
        def call(*a, **kw):
            if prev_override is not None:
                return prev_override(func, *a, **kw)
            return func(*a, **kw)

        if len(args) < 4:
            return call(*args, **kwargs)
        q, k, v, heads = args[:4]
        rest = args[4:]
        to = kwargs.get("transformer_options") or {}
        skip_reshape = bool(kwargs.get("skip_reshape", False))
        try:
            region = region_fn(q, k, heads, skip_reshape, to)
        except Exception:
            region = None
        if region is None:
            return call(*args, **kwargs)

        a, b, frames = region
        step, n_steps = step_position(to)
        tau = tau_for_step(state.values, step, n_steps)
        state.log_step(step, n_steps, tau)
        n_seq = q.shape[2] if skip_reshape else q.shape[1]

        if state.mode == "temperature":
            if tau == 1.0:
                return call(*args, **kwargs)
            qh = _to_bhnd(q, heads, skip_reshape)
            qh = torch.cat([qh[:, :, :a], qh[:, :, a:b] * tau, qh[:, :, b:]], dim=2)
            q2 = _from_bhnd(qh, q, skip_reshape)
            return call(q2, k, v, heads, *rest, **kwargs)

        out = call(*args, **kwargs)
        with torch.no_grad():
            qh = _to_bhnd(q, heads, skip_reshape)[:, :, a:b]
            kh = _to_bhnd(k, heads, skip_reshape)[:, :, a:b]
            score = feta_score(qh, kh, frames, tau)
        state.scores.append(score)
        state.calls += 1
        if score == 1.0:
            return out
        return _scale_rows(out, a, b, n_seq, score)

    return override


def _ltx_grid_wrapper(executor, *args, **kwargs):
    x = args[0] if args else kwargs.get("x")
    to = args[5] if len(args) > 5 else kwargs.get("transformer_options")
    vx = x[0] if isinstance(x, (list, tuple)) else x
    try:
        if to is not None and hasattr(vx, "shape") and len(vx.shape) == 5:
            ps = getattr(getattr(executor.class_obj, "patchifier", None), "patch_size", (1, 1, 1))
            frames = vx.shape[2] // ps[0]
            per_frame = (vx.shape[3] // ps[1]) * (vx.shape[4] // ps[2])
            to[_GRID_KEY] = (int(frames), int(per_frame))
    except Exception:
        pass
    return executor(*args, **kwargs)


def apply_enhance(model, values, mode, verbose, arch):
    m = model.clone()
    tag = f"[{'LTX2' if arch == 'ltx' else 'H3'}Enhance]"
    state = _State(values, mode, verbose, tag)
    to = m.model_options.setdefault("transformer_options", {})
    prev = to.get("optimized_attention_override")
    region_fn = _region_ltx if arch == "ltx" else _region_h3
    to["optimized_attention_override"] = make_override(state, region_fn, prev)
    if arch == "ltx":
        m.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, _WRAPPER_KEY, _ltx_grid_wrapper)
    if verbose:
        print(f"{tag} schedule {values} | mode={mode}"
              + (" | chained onto an existing attention override" if prev is not None else ""))
    return m, state
