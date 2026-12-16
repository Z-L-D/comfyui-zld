# reseed.py
#
# ReSeed: noise backstepping for compositional text-to-image alignment
# (arXiv 2612.24045, "Bad Seeds to Faithful Images"). Training-free: it edits
# the initial noise z_T before sampling, so multi-subject prompts stop mixing
# or dropping subjects. Algorithm 1 of the paper:
#
#   1. Initial latent disentanglement (optional, needs a backward pass):
#      at the first step, read each subject's image->text attention map and
#      take SGD steps on z_T against
#          L_CoM = -|CoM(A_i) - CoM(A_j)|^2        (two subjects)
#          L_CoM = -Area(polygon of the CoMs)        (three or more, eq. 8)
#      for a fixed number of iterations -> z~_T.
#   2. Subject-aware partial denoising: from the SAME z_T, denoise t steps
#      of the run's own schedule with each subject phrase alone -> z_t^i.
#   3. Semantic feature injection: the top-k patches of subject i's map in
#      z~_T and in z_t^i are paired by rank; each z~_T patch is replaced by
#      its z_t^i partner. Sampling then runs normally from the edited noise.
#
# Maps: the paper's SD-3 runs use the image-token -> text-token slice of the
# joint attention, as here (hook shared with RefAM Segment). Scores are
# renormalised over the text tokens, averaged over the subject's tokens,
# blocks and heads, and smoothed with a 3x3 Gaussian (sigma 0.5, the paper's
# SD-1.4 setting). A "patch" is one model token (p x p latent pixels, as in
# the paper's SD-3 runs).
#
# Values the paper leaves open (ours): the SGD step size (`com_step`, applied
# to the gradient divided by its RMS so one value fits every model), the blocks
# whose attention is read (`blocks`, default 'auto' = 37.5-87.5 % of depth),
# video maps (CoM taken over all frames), and the conversion between the
# partially denoised latent and noise space for non-flow models (divide by the
# noise scale at sigma_max).
#
# Pack extensions (not in the paper):
#   * reference mode: subject_cond_1..4 replace the phrase conditioning of
#     the partial denoise, e.g. a Qwen-Image 2.1 / Klein / FIBO 2 conditioning
#     that carries that subject's reference picture, or an H3 picture-tag cond;
#     its map then averages over all of that conditioning's text tokens.
#   * audio-video mode (LTX-2, MiniMax H3): with `audio` on, steps 2-3 also run
#     on the audio stream, with 1-D maps over audio tokens (time).
#   Step 1 is skipped on audio-video latents (they are packed inside the
#   sampler); steps 2-3 work on every model RefAM supports.
#
# Backward pass: ComfyUI runs nodes in inference mode, so model weights are
# inference tensors and can't take part in autograd. _Unfreeze clones each
# weight the first time an op uses it, only during the CoM iterations; the
# forward stops after the last block whose attention is read, which bounds
# that extra memory to the weights of those blocks.

import math

import torch
import torch.nn.functional as F
from torch.overrides import TorchFunctionMode
from torch.utils._pytree import tree_map

import comfy.model_management
import comfy.samplers
import comfy.utils

from .refam import _bhnd, model_kind, STOP_WORDS

LOG = "[ZLD][ReSeed]"
STATE_KEY = "zld_reseed"


class _Stop(Exception):
    pass


class _Unfreeze(TorchFunctionMode):
    """Use normal-tensor copies of inference tensors so autograd can save them."""

    def __init__(self):
        super().__init__()
        self.cache = {}

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}

        def f(t):
            if isinstance(t, torch.Tensor) and t.is_inference():
                k = id(t)
                c = self.cache.get(k)
                if c is None:
                    c = self.cache[k] = t.clone()
                return c
            return t
        return func(*tree_map(f, args), **tree_map(f, kwargs))


# --------------------------------------------------------------------------- attention recorder

class Recorder:
    def __init__(self, kind, blocks):
        self.kind = kind
        self.blocks = blocks          # set of block indices or None
        self.on = False
        self.grad = False
        self.n_txt = 0
        self.acc = {}                 # n_rows -> [sum [n_rows, n_txt], count]
        self.call_idx = 0
        self.stop_after = None        # block index after which to stop the forward (CoM)

    def reset(self, n_txt):
        self.acc = {}
        self.call_idx = 0
        self.n_txt = int(n_txt)


def _probs(q, k, heads, sr, rows, cols, grad, chunk=2048):
    qh, kh = _bhnd(q, heads, sr), _bhnd(k, heads, sr)
    if not grad:
        qh, kh = qh.detach(), kh.detach()
    qh, kh = qh.float(), kh.float()
    qh = qh[:, :, rows[0]:rows[1]]
    d = qh.shape[-1]
    out = []
    for a in range(0, qh.shape[2], chunk):
        p = torch.softmax(qh[:, :, a:a + chunk] @ kh.transpose(-1, -2) * d ** -0.5, dim=-1)
        out.append(p[..., cols[0]:cols[1]].mean((0, 1)))
    return torch.cat(out)


def make_override(rec, prev=None):
    def call(func, *a, **kw):
        if prev is not None:
            return prev(func, *a, **kw)
        return func(*a, **kw)

    def override(func, *args, **kwargs):
        to = kwargs.get("transformer_options") or {}
        if not rec.on or STATE_KEY not in to or len(args) < 4:
            return call(func, *args, **kwargs)
        q, k, v, heads = args[:4]
        sr = bool(kwargs.get("skip_reshape", False))
        nq = q.shape[2] if sr else q.shape[1]
        nk = k.shape[2] if sr else k.shape[1]
        bi = to.get("block_index", None)
        if bi is None:
            bi = rec.call_idx
            rec.call_idx += 1
        bi = int(bi)
        if rec.stop_after is not None and bi > rec.stop_after:
            raise _Stop()
        if rec.blocks is not None and bi not in rec.blocks:
            return call(func, *args, **kwargs)
        nt = rec.n_txt
        pairs = []
        if rec.kind == "h3":
            lay = to.get("minimax_h3_layout", None)
            if lay is not None and nq == nk:
                t = [(a, b) for a, b, kd in lay.segments if kd == "text"]
                if t and t[0][1] - t[0][0] == nt:
                    for a, b, kd in lay.segments:
                        if kd in ("video", "audio"):
                            pairs.append(((a, b), t[0]))
        elif rec.kind == "moss":
            if nq == nk and nq > nt:
                pairs.append(((0, nq - nt), (nq - nt, nq)))
        elif rec.kind == "qwen21":
            if nk == nq + nt:
                pairs.append(((0, nq), (0, nt)))
        elif nk == nt and nq != nt:
            pairs.append(((0, nq), (0, nt)))                     # cross-attention (LTX-2 video and audio)
        elif nq == nk and nq > nt:
            pairs.append(((nt, nq), (0, nt)))                    # joint [text, image] (Flux, Krea 2, SD3)
        for rows, cols in pairs:
            p = _probs(q, k, heads, sr, rows, cols, rec.grad)
            e = rec.acc.get(p.shape[0])
            if e is None:
                rec.acc[p.shape[0]] = [p, 1]
            else:
                e[0] = e[0] + p
                e[1] += 1
        return call(func, *args, **kwargs)

    return override


# --------------------------------------------------------------------------- latent <-> token layout

def stream_layout(shape, n):
    """How n tokens tile a stream of shape [B, C, *sp]: (kind, grid, patch) or None.
    kind 'grid': grid (T, h, w), patch (pt, ph, pw). kind 'time': grid (T,), the other dims folded."""
    sp = list(shape[2:])
    if len(sp) == 2 and sp[0] == n and not any(sp[0] % p == 0 and sp[1] % p == 0 and (sp[0] // p) * (sp[1] // p) == n
                                                for p in (2, 1, 4, 8, 16)):
        return "time", (n,), None                                # audio [B, C, T, F], F folded into channels
    if len(sp) == 2:
        sp = [1] + sp
    if len(sp) == 3:
        T, H, W = sp
        for pt in (1, 2, 4):
            for p in (2, 1, 4, 8, 16):
                if T % pt == 0 and H % p == 0 and W % p == 0 and (T // pt) * (H // p) * (W // p) == n:
                    return "grid", (T // pt, H // p, W // p), (pt, p, p)
        if T == n:
            return "time", (T,), None                            # audio [B, C, T, F]
    if len(sp) == 1 and sp[0] == n:
        return "time", (n,), None
    return None


def _smooth2d(m):
    """3x3 Gaussian, sigma 0.5 (paper, SD-1.4), per frame. m: [T, h, w]."""
    g = torch.tensor([math.exp(-1 / (2 * 0.25)), 1.0, math.exp(-1 / (2 * 0.25))], device=m.device)
    k = (g[:, None] * g[None, :])
    k = (k / k.sum())[None, None].to(m.dtype)
    return F.conv2d(F.pad(m[:, None], (1, 1, 1, 1), mode="replicate"), k)[:, 0]


def subject_map(rec, rows, layout_n):
    """[n_rows] map of one subject over the stream with layout_n tokens (rows = its text rows, None = all)."""
    e = rec.acc.get(layout_n)
    if e is None:
        return None
    P = e[0] / e[1]
    P = P / P.sum(-1, keepdim=True).clamp_min(1e-12)
    keep = [r for r in (rows if rows else range(P.shape[1])) if 0 <= r < P.shape[1]]
    if not keep:
        return None
    return P[:, keep].mean(-1)


def shaped(m, lay):
    kind, grid, _ = lay
    if kind == "grid":
        T, h, w = grid
        mm = m.reshape(T, h, w)
        return _smooth2d(mm)
    return m.reshape(grid)


def patch_slices(idx, lay):
    """Latent slices (over dims 2..) of token idx."""
    kind, grid, patch = lay
    if kind == "grid":
        T, h, w = grid
        pt, ph, pw = patch
        t, r = divmod(int(idx), h * w)
        y, x = divmod(r, w)
        return (slice(t * pt, (t + 1) * pt), slice(y * ph, (y + 1) * ph), slice(x * pw, (x + 1) * pw))
    return (slice(int(idx), int(idx) + 1),)


def _set_patch(stream, sl, value, is_3d_grid):
    if is_3d_grid and stream.ndim == 4:      # image latent [B, C, H, W]: drop the time slice
        stream[(slice(None), slice(None)) + sl[1:]] = value
    else:
        stream[(slice(None), slice(None)) + sl] = value


def _get_patch(stream, sl, is_3d_grid):
    if is_3d_grid and stream.ndim == 4:
        return stream[(slice(None), slice(None)) + sl[1:]]
    return stream[(slice(None), slice(None)) + sl]


def com(m, lay):
    """Centre of mass of a map: spatial (x, y) over all frames, or time for 1-D."""
    w = m.clamp_min(0)
    w = w / w.sum().clamp_min(1e-12)
    kind, grid, _ = lay
    if kind == "grid":
        T, h, ww = grid
        w3 = w.reshape(T, h, ww)
        ys = torch.arange(h, device=m.device, dtype=w.dtype) / max(h - 1, 1)
        xs = torch.arange(ww, device=m.device, dtype=w.dtype) / max(ww - 1, 1)
        return torch.stack([(w3.sum((0, 1)) * xs).sum(), (w3.sum((0, 2)) * ys).sum()])
    ts = torch.arange(w.numel(), device=m.device, dtype=w.dtype) / max(w.numel() - 1, 1)
    return torch.stack([(w * ts).sum(), torch.zeros((), device=m.device, dtype=w.dtype)])


def com_loss(points):
    if len(points) == 2:
        return -((points[0] - points[1]) ** 2).sum()
    P = torch.stack(points)                                  # polygon area (shoelace), vertices by angle
    c = P.mean(0)
    ang = torch.atan2((P[:, 1] - c[1]).detach(), (P[:, 0] - c[0]).detach())
    P = P[ang.argsort()]
    x, y = P[:, 0], P[:, 1]
    area = 0.5 * (x * y.roll(-1) - x.roll(-1) * y).sum().abs()
    return -area


# --------------------------------------------------------------------------- sampler plumbing

class _RunSampler(comfy.samplers.Sampler):
    """Euler on the run's own sigmas from a given raw start; optional probe call at the end."""

    def __init__(self, job):
        self.job = job

    def sample(self, model_wrap, sigmas, extra_args, callback, noise, latent_image=None, denoise_mask=None,
               disable_pbar=False):
        j = self.job
        ms = model_wrap.inner_model.model_sampling
        lat = latent_image if latent_image is not None else torch.zeros_like(noise)
        if j.get("raw") is not None:
            x = j["raw"].to(noise.device, noise.dtype)
        else:
            x = ms.noise_scaling(sigmas[0], noise, lat)
            j["raw_start"] = x.detach().clone()
            j["scale"] = float(ms.noise_scaling(sigmas[0], torch.ones(1, device=noise.device),
                                                torch.zeros(1, device=noise.device)).flatten()[0])
        s_in = x.new_ones([x.shape[0]])
        for i in range(len(sigmas) - 1):
            den = model_wrap(x, sigmas[i] * s_in, **extra_args)
            d = (x - den) / sigmas[i]
            x = x + d * (sigmas[i + 1] - sigmas[i])
        j["raw_end"] = x.detach().clone()
        return lat


def _guider(model, pos, neg, cfg):
    g = comfy.samplers.CFGGuider(model)
    if neg is not None and cfg != 1.0:
        g.inner_set_conds({"positive": pos, "negative": neg})
        g.set_cfg(cfg)
    else:
        g.inner_set_conds({"positive": pos})
        g.set_cfg(1.0)
    return g


def _streams(raw, shapes):
    return comfy.utils.unpack_latents(raw, shapes) if len(shapes) > 1 else [raw]


def _pack(streams, shapes):
    return comfy.utils.pack_latents(streams)[0] if len(shapes) > 1 else streams[0]


# --------------------------------------------------------------------------- main

def reseed_noise(model, clip, prompt, subjects, latent, sigmas, seed, partial_steps, top_k, cfg, com_iters,
                 com_step, blocks_spec, audio, subject_conds=(), negative=None):
    from .motioncfg import find_motion_rows
    from .loop_blocks import find_blocks, parse_blocks
    from .guidance_utils import no_prefix_cache
    import comfy.sample as cs
    import comfy.nested_tensor as cnt

    phrases = [s.strip() for s in subjects.replace(";", "\n").split("\n") if s.strip()]
    if len(phrases) < 1:
        raise ValueError("ReSeed: give at least one subject phrase (one per line).")
    sigmas = sigmas.flatten().float().cpu()
    t_steps = max(1, min(int(partial_steps), len(sigmas) - 2))

    kind = model_kind(model)
    nb = len(find_blocks(model.model.diffusion_model))
    blocks = set(parse_blocks(blocks_spec, nb)) if nb and blocks_spec.strip().lower() != "all" else None
    rec = Recorder(kind, blocks)
    m = model.clone()
    to = dict(m.model_options.get("transformer_options", {}))
    m.model_options["transformer_options"] = to
    to[STATE_KEY] = True
    to["optimized_attention_override"] = make_override(rec, to.get("optimized_attention_override"))
    m.model_options = no_prefix_cache(m.model_options)

    # the full prompt and where each subject's words sit in it
    sub_rows = []
    tokens = None
    for ph in phrases:
        words = [w for w in ph.lower().replace(",", " ").split() if w not in STOP_WORDS] or ph.lower().split()
        rows, anchor, matched, toks = find_motion_rows(clip, prompt, " ".join(words), auto_detect=False)
        tokens = toks
        sub_rows.append((rows, anchor))
    full = clip.encode_from_tokens_scheduled(tokens)
    n_full = int(full[0][0].shape[1])
    sub_rows = [[(n_full - r if a == "end" else r) for r in rows] for rows, a in sub_rows]
    for ph, r in zip(phrases, sub_rows):
        if not r:
            print(f"{LOG} '{ph}': its words were not found in the prompt; its map uses the whole prompt.")

    # per-subject conditioning for the partial denoise (phrase, or the given reference conditioning)
    sub_conds = []
    for i, ph in enumerate(phrases):
        c = subject_conds[i] if i < len(subject_conds) and subject_conds[i] is not None else None
        if c is not None:
            sub_conds.append((c, None))
        else:
            words = [w for w in ph.lower().replace(",", " ").split() if w not in STOP_WORDS] or ph.lower().split()
            rows, anchor, _, toks = find_motion_rows(clip, ph, " ".join(words), auto_detect=False)
            cc = clip.encode_from_tokens_scheduled(toks)
            n = int(cc[0][0].shape[1])
            sub_conds.append((cc, [(n - r if anchor == "end" else r) for r in rows] or None))

    samples = latent["samples"]
    nested = getattr(samples, "is_nested", False)
    parts = list(samples.unbind()) if nested else [samples]
    shapes = [p.shape for p in parts]
    noise_parts = [cs.prepare_noise(p, seed) for p in parts]
    noise = cnt.NestedTensor(noise_parts) if nested else noise_parts[0]
    zeros = cnt.NestedTensor([torch.zeros_like(p) for p in parts]) if nested else torch.zeros_like(parts[0])

    def run(cond, sig, raw=None, probe=False, n_txt=None, c_cfg=1.0, neg=None):
        job = {"raw": raw}
        g = _guider(m, cond, neg, c_cfg)
        rec.on = False
        if probe:
            # stepping (if any) without the recorder, then one probe call
            if len(sig) > 1:
                g.sample(noise, zeros, _RunSampler(job), sig, seed=seed, disable_pbar=True)
                job = {"raw": job["raw_end"], "scale": job.get("scale")}
                g = _guider(m, cond, None, 1.0)
            rec.reset(n_txt if n_txt is not None else int(cond[0][0].shape[1]))
            rec.on = True
            try:
                s_end = sig[-1:] if len(sig) > 1 else sig[:1]
                g.sample(noise, zeros, _RunSampler(job), torch.cat([s_end, s_end * 0.999]), seed=seed,
                         disable_pbar=True)
            finally:
                rec.on = False
            return job
        g.sample(noise, zeros, _RunSampler(job), sig, seed=seed, disable_pbar=True)
        return job

    s0 = sigmas[:1]

    # z_T as the model sees it (raw, packed) and the noise scale at sigma_max
    j0 = run(full, torch.cat([s0, s0 * 0.999]))
    raw_T = j0["raw_start"]
    scale = j0["scale"] or 1.0

    # ---- step 1: CoM disentanglement (single-stream latents) ----
    raw_D = raw_T.clone()
    done_com = 0
    if com_iters > 0 and len(phrases) >= 2 and not nested:
        rec.stop_after = max(blocks) if blocks else None
        was_training = getattr(comfy.model_management, "in_training", False)
        comfy.model_management.in_training = True          # differentiable RoPE / attention paths
        try:
            for it in range(int(com_iters)):
                try:
                    gx = _com_grad(m, rec, full, n_full, sub_rows, parts[0].shape, raw_D, noise, zeros, s0, seed)
                except torch.OutOfMemoryError:
                    print(f"{LOG} out of memory in the CoM step (it needs a backward pass); continuing without it.")
                    comfy.model_management.soft_empty_cache()
                    break
                if gx is None:
                    print(f"{LOG} no attention maps for the CoM step on this model; skipped.")
                    break
                rms = gx.float().pow(2).mean().sqrt().clamp_min(1e-12)
                raw_D = (raw_D.float() - com_step * gx.float() / rms).to(raw_D.dtype)
                done_com += 1
        finally:
            comfy.model_management.in_training = was_training
        rec.stop_after = None
    elif com_iters > 0 and nested:
        print(f"{LOG} the CoM step is skipped on audio-video latents; partial denoise + injection still run.")

    # maps of each subject in z~_T (full prompt, first step)
    jD = run(full, s0, raw=raw_D, probe=True, n_txt=n_full)
    acc_D = {k: (v[0].detach(), v[1]) for k, v in rec.acc.items()}

    def layouts_for(acc):
        out = []
        for si, shp in enumerate(shapes):
            for n_rows in sorted(acc, reverse=True):
                lay = stream_layout(shp, n_rows)
                if lay is not None:
                    out.append((si, n_rows, lay))
                    break
        return out

    lays = layouts_for(acc_D)
    if not lays:
        raise ValueError(f"ReSeed: no image-to-text attention that fits the latent {[tuple(s) for s in shapes]} "
                         f"was found for this model ({kind}); token counts seen: {sorted(acc_D)}.")
    if not audio:
        lays = lays[:1]

    D_streams = [s.clone() for s in _streams(raw_D, shapes)]
    report, previews = [], []
    for i, ph in enumerate(phrases):
        cond_i, rows_i = sub_conds[i]
        # step 2: partial denoise of the ORIGINAL z_T with the subject alone (Algorithm 1, line 9)
        sig_t = sigmas[:t_steps + 1]
        ji = run(cond_i, sig_t, raw=raw_T, probe=True, n_txt=int(cond_i[0][0].shape[1]),
                 c_cfg=cfg, neg=negative)
        acc_L = {k: (v[0].detach(), v[1]) for k, v in rec.acc.items()}
        L_streams = _streams(ji["raw"], shapes)
        # step 3: rank-paired top-k injection, per stream
        for si, n_rows, lay in lays:
            rec.acc = {n_rows: list(acc_D[n_rows])} if n_rows in acc_D else {}
            mD = subject_map(rec, sub_rows[i], n_rows)
            rec.acc = {n_rows: list(acc_L[n_rows])} if n_rows in acc_L else {}
            mL = subject_map(rec, rows_i, n_rows)
            if mD is None or mL is None:
                report.append(f"{ph}: no map on stream {si}")
                continue
            mD, mL = shaped(mD, lay).flatten(), shaped(mL, lay).flatten()
            k = max(1, min(int(top_k), mD.numel()))
            tD, tL = mD.topk(k).indices.tolist(), mL.topk(k).indices.tolist()
            is3 = lay[0] == "grid"
            for a, b in zip(tD, tL):
                v = _get_patch(L_streams[si], patch_slices(b, lay), is3).to(D_streams[si].dtype)
                _set_patch(D_streams[si], patch_slices(a, lay), v, is3)
            report.append(f"{ph}: {k} patches on stream {si}")
            if si == 0 and lay[0] == "grid":
                previews.append((shaped(mD.reshape(-1), lay)[0].cpu(), tD, lay))

    raw_hat = _pack(D_streams, shapes)
    out = [s.float() / scale for s in _streams(raw_hat, shapes)]
    print(f"{LOG} {len(phrases)} subjects, CoM {done_com}/{int(com_iters)} iterations, partial denoise "
          f"{t_steps} of {len(sigmas) - 1} steps, k {int(top_k)}; " + "; ".join(report))
    return [o.cpu() for o in out], previews


def _com_grad(m, rec, full, n_full, sub_rows, shape, raw_D, noise, zeros, s0, seed):
    """dL_CoM / dz at the first step, or None when no maps were read."""
    with torch.inference_mode(False), torch.enable_grad():
        x = raw_D.clone().requires_grad_(True)
        with _Unfreeze():
            rec.reset(n_full)
            rec.on, rec.grad = True, True
            g = _guider(m, full, None, 1.0)
            try:
                g.sample(noise, zeros, _GradProbe(x), torch.cat([s0, s0 * 0.999]), seed=seed, disable_pbar=True)
            except _Stop:
                pass
            finally:
                rec.on, rec.grad = False, False
            pts = []
            for rows in sub_rows:
                for n_rows in sorted(rec.acc, reverse=True):
                    lay = stream_layout(shape, n_rows)
                    if lay is not None:
                        pts.append(com(subject_map(rec, rows, n_rows), lay))
                        break
            if len(pts) < 2:
                return None
            (gx,) = torch.autograd.grad(com_loss(pts), x)
    rec.acc = {}
    return gx.detach()


class _GradProbe(comfy.samplers.Sampler):
    def __init__(self, x):
        self.x = x

    def sample(self, model_wrap, sigmas, extra_args, callback, noise, latent_image=None, denoise_mask=None,
               disable_pbar=False):
        s_in = self.x.new_ones([self.x.shape[0]])
        model_wrap(self.x, sigmas[0] * s_in, **extra_args)
        return latent_image


def preview_image(previews, size=256):
    if not previews:
        return torch.zeros(1, 64, 64, 3)
    tiles = []
    for heat, top, lay in previews:
        h, w = heat.shape
        hm = heat - heat.min()
        hm = hm / hm.max().clamp_min(1e-12)
        rgb = torch.stack([hm, hm * 0.6, 1 - hm], -1)
        for idx in top:
            r = idx % (h * w)
            y, x = divmod(r, w)
            rgb[y, x] = torch.tensor([1.0, 1.0, 0.0])
        sc = max(1, size // max(h, w))
        rgb = rgb.repeat_interleave(sc, 0).repeat_interleave(sc, 1)
        tiles.append(rgb)
    H = max(t.shape[0] for t in tiles)
    tiles = [F.pad(t.permute(2, 0, 1), (0, 4, 0, H - t.shape[0])).permute(1, 2, 0) for t in tiles]
    return torch.cat(tiles, 1)[None].clamp(0, 1)


class ReSeedNoise:
    """NOISE object for SamplerCustomAdvanced: the ReSeed-edited start noise."""

    def __init__(self, parts, seed):
        self.parts = parts
        self.seed = int(seed)

    def generate_noise(self, input_latent):
        lat = input_latent["samples"]
        nested = getattr(lat, "is_nested", False)
        tgt = list(lat.unbind()) if nested else [lat]
        if len(tgt) != len(self.parts) or any(tuple(a.shape[1:]) != tuple(b.shape[1:])
                                              for a, b in zip(tgt, self.parts)):
            raise ValueError(f"{LOG} the latent {[tuple(t.shape) for t in tgt]} differs from the one ReSeed was "
                             f"built for {[tuple(p.shape) for p in self.parts]}.")
        out = [p.to(t.dtype).repeat(t.shape[0] // p.shape[0] or 1, *([1] * (p.ndim - 1)))
               for p, t in zip(self.parts, tgt)]
        if nested:
            import comfy.nested_tensor as cnt
            return cnt.NestedTensor(out)
        return out[0]
