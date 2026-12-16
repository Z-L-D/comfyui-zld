# refkv_edit.py
#
# Reference K/V guidance + latent look-ahead for rectified-flow editing (arXiv 2612.19179), training-free.
#
#   1. Inversion. The source latent r_0 is integrated with Euler from sigma 0 to the top of the grid under the
#      source prompt, r_{i+1} = r_i + (s_{i+1} - s_i) v(r_i, s_i, c_s). The states r_i are kept, and at every
#      grid point the source image tokens' attention keys (after norm + RoPE) and values are recorded per
#      self-attention call (one extra pass at the top so every edit step has a time-matched entry).
#   2. Budget-preserving K/V guidance (eq. 2-3). In the edit pass, for the target-image query rows of each
#      active attention call:  A = softmax(q [K_T; K_I]^T / sqrt d),  O_T / O_I = the text / image parts of A V,
#      m_I = the attention mass on image keys,  R_s = softmax(q K_s^T / sqrt d) V_s  (source image keys only),
#      O = O_native + alpha (O_T + m_I R_s - O_native)  =  O_native + alpha (m_I R_s - O_I).
#      Text (and reference-image) query rows and the text share of every image query are unchanged.
#   3. Look-ahead (eq. 4-5). After each edit step gives b at s_{i-1}, H virtual Euler steps under the edit prompt
#      (with K/V guidance) reach u_j at s_j, j = max(0, i-1-H); delta = r_j - u_j; Delta = beta * delta, scaled
#      down so RMS(Delta) <= rms_cap * RMS(b); z_{i-1} = b + Delta. No correction on the final step.
#   Paper defaults (FLUX.1-dev, PIE-Bench): alpha 0.25, beta 0.10, H 2, 15 Euler steps, rms_cap 0.10, no masks.
#   Edit NFE = N + sum_i min(H, i - 1)  (42 for N = 15), plus N + 1 inversion calls.
#
# Not specified in the paper (exposed): which attention calls are active (the paper says "active blocks" without
# naming them; default: all), the step window of the K/V guidance (default: all steps), CFG during inversion
# (default 1, the paper's FLUX.1-dev is guidance-distilled), whether unconditional CFG rows also get the K/V
# guidance (here: every batch row uses the same source cache).
#
# Models: the inversion and look-ahead work on any flow (CONST) model. K/V guidance needs the joint-attention
# layout: FLUX.1 / Kontext / FLUX.2 Klein, Krea 2, Qwen-Image 2.1, FIBO 2, Ideogram 4.6. Reference-image tokens of
# edit models count as non-image keys (they are not the edited image). Elsewhere the K/V part is skipped with a
# message and the method runs as look-ahead only.

import math

import torch
import torch.nn.functional as F

import comfy.patcher_extension
import comfy.samplers

LOG = "[ZLD][RefKV]"
WRAPPER_KEY = "zld_refkv"


def detect_family(dm):
    mod = type(dm).__module__
    if "qwen_image21" in mod and hasattr(dm, "build_sequence"):
        return "qwen21"
    if "fibo2" in mod and hasattr(dm, "perceiver"):
        return "fibo2"
    if "ideogram4" in mod and hasattr(dm, "layers"):
        return "ideogram4"
    if "krea2" in mod and hasattr(dm, "blocks") and hasattr(dm, "process_img"):
        return "krea2"
    if mod.endswith("flux.model") and hasattr(dm, "double_blocks") and hasattr(dm, "single_blocks"):
        return "flux"
    return None


def _arg(args, kwargs, idx, name, default=None):
    if name in kwargs:
        return kwargs[name]
    if len(args) > idx:
        return args[idx]
    return default


def _grid(n, p):
    return (n + (p // 2)) // p


def target_span(dm, fam, args, kwargs):
    """(start, count) of the generated image's tokens in the joint attention sequence."""
    x = args[0]
    context = _arg(args, kwargs, 2, "context")
    L = context.shape[1] if context is not None else 0
    if fam in ("flux", "krea2"):
        p = dm.patch_size if fam == "flux" else dm.patch
        return L, _grid(x.shape[-2], p) * _grid(x.shape[-1], p)
    if fam == "qwen21":
        refs = list(_arg(args, kwargs, 3, "ref_latents") or [])
        image_slots = list(_arg(args, kwargs, 4, "image_slots") or [])
        slots = (image_slots + [L] * len(refs))[:len(refs)]
        bounds = [0] + slots + [L]
        length = 0
        for (s, e), img in zip(zip(bounds[:-1], bounds[1:]), refs):
            length += max(e - s, 0) + img.shape[-2] * img.shape[-1]
        length += max(bounds[-1] - bounds[-2], 0)
        return length, x.shape[-2] * x.shape[-1]
    if fam == "fibo2":
        from comfy.ldm.fibo2.model import gist_count
        return gist_count(L, dm.max_gist_tokens), x.shape[-2] * x.shape[-1]
    if fam == "ideogram4":
        refs = list(kwargs.get("ref_latents") or [])
        use_refs = bool(refs) and getattr(dm, "ref_latent_proj", None) is not None
        Lt = L
        if use_refs and context is not None:
            from comfy.ldm.ideogram4.model import ASSISTANT_PROMPT_TOKENS
            Lt = L - ASSISTANT_PROMPT_TOKENS
        n_refs = sum(((r.shape[-2] + 1) // 2) * ((r.shape[-1] + 1) // 2) for r in refs) if use_refs else 0
        return Lt + n_refs, x.shape[-2] * x.shape[-1]
    return None


def parse_calls(spec):
    spec = (spec or "").strip().lower()
    if spec in ("", "all", "*"):
        return None
    out = set()
    for part in spec.replace(";", ",").split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.update(range(int(a), int(b) + 1))
        else:
            out.add(int(part))
    return out


class RefKVState:
    def __init__(self, alpha=0.25, calls="", offload=True, chunk_mb=256):
        self.alpha = float(alpha)
        self.calls = parse_calls(calls)
        self.offload = bool(offload)
        self.chunk_bytes = int(chunk_mb) << 20
        self.mode = "off"         # "record" | "guide" | "off"
        self.key = None           # grid index of the current evaluation
        self.cache = {}           # (grid index, call ordinal) -> (K_I, V_I) [1, H, N, d]
        self.span = None
        self.ordinal = 0
        self.fam = None
        self.stats = {"recorded": 0, "guided": 0, "skipped": 0}
        self.warned = set()

    def warn(self, k, msg):
        if k not in self.warned:
            self.warned.add(k)
            print(f"{LOG} {msg}")

    def nbytes(self):
        return sum(a.numel() * a.element_size() + b.numel() * b.element_size() for a, b in self.cache.values())


def _to_heads(t, heads, skip_reshape):
    if skip_reshape:
        return t
    b, L, hd = t.shape
    return t.view(b, L, heads, hd // heads).transpose(1, 2)


def kv_delta(q, k, v, ks, vs, a, n, alpha, mask, scale, chunk_bytes, qa=None):
    """alpha * (m_I R_s - O_I) for the target query rows: [B, H, n, d] (float32).

    Target keys are k[:, :, a:a+n]; the target queries are q[:, :, qa:qa+n] (qa = a for joint self-attention)."""
    if qa is None:
        qa = a
    B, H, Lq, d = q.shape
    L = k.shape[2]
    Ks = ks.to(q.device, q.dtype).expand(B, -1, -1, -1)
    Vs = vs.to(q.device, q.dtype).expand(B, -1, -1, -1)
    if Ks.shape[1] != H:
        rep = H // Ks.shape[1]
        Ks, Vs = Ks.repeat_interleave(rep, 1), Vs.repeat_interleave(rep, 1)
    kv_h = k.shape[1]
    if kv_h != H:
        rep = H // kv_h
        k, v = k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1)
    out = torch.empty(B, H, n, d, device=q.device, dtype=torch.float32)
    per_row = B * H * L * 4 * 2
    qc = max(16, min(n, chunk_bytes // max(per_row, 1)))
    kI, vI = k[:, :, a:a + n].float(), v[:, :, a:a + n].float()
    kf = k.float()
    for s in range(0, n, qc):
        e = min(n, s + qc)
        qq = q[:, :, qa + s:qa + e].float()
        lg = torch.matmul(qq, kf.transpose(-1, -2)) * scale
        if mask is not None:
            mm = mask
            if mm.dtype == torch.bool:
                mm = torch.zeros_like(mm, dtype=lg.dtype).masked_fill(~mm, float("-inf"))
            while mm.ndim < 4:
                mm = mm.unsqueeze(0)
            if mm.shape[-2] == Lq and Lq > 1:
                mm = mm[..., qa + s:qa + e, :]
            lg = lg + mm.to(lg.dtype)
        lse = torch.logsumexp(lg, -1, keepdim=True)
        lgI = lg[..., a:a + n]
        wI = torch.exp(lgI - lse)                         # attention weights on the target image keys
        mI = wI.sum(-1, keepdim=True)
        OI = torch.matmul(wI, vI)
        Rs = F.scaled_dot_product_attention(qq, Ks.float(), Vs.float(), scale=scale)
        out[:, :, s:e] = alpha * (mI * Rs - OI)
    return out


def make_override(st, prev=None):
    def call_prev(func, *args, **kwargs):
        return prev(func, *args, **kwargs) if prev is not None else func(*args, **kwargs)

    def override(func, *args, **kwargs):
        if st.mode == "off" or st.span is None or len(args) < 3 or not torch.is_tensor(args[0]):
            return call_prev(func, *args, **kwargs)
        heads = args[3] if len(args) > 3 else kwargs.get("heads")
        q, k, v = args[0], args[1], args[2]
        skip_reshape = kwargs.get("skip_reshape", False)
        skip_out = kwargs.get("skip_output_reshape", False)
        Lq = q.shape[2] if skip_reshape else q.shape[1]
        Lk = k.shape[2] if skip_reshape else k.shape[1]
        a, n = st.span
        qa = a - (Lk - Lq)          # Qwen-Image 2.1 runs the image queries against [prefix | image] keys
        if heads is None or Lk < a + n or qa < 0 or Lq < qa + n:
            return call_prev(func, *args, **kwargs)       # cross-attention / prefix-only call: not ours
        ordinal = st.ordinal
        st.ordinal += 1
        out = call_prev(func, *args, **kwargs)
        if st.calls is not None and ordinal not in st.calls:
            return out
        qh, kh, vh = (_to_heads(t, heads, skip_reshape) for t in (q, k, v))
        key = (st.key, ordinal)
        if st.mode == "record":
            kk, vv = kh[:1, :, a:a + n].detach(), vh[:1, :, a:a + n].detach()
            if st.offload:
                kk, vv = kk.to("cpu", copy=True), vv.to("cpu", copy=True)
            else:
                kk, vv = kk.clone(), vv.clone()
            st.cache[key] = (kk, vv)
            st.stats["recorded"] += 1
            return out
        ent = st.cache.get(key)
        if ent is None or ent[0].shape[2] != n or st.alpha == 0:
            st.stats["skipped"] += 1
            return out
        mask = kwargs.get("mask", args[4] if len(args) > 4 else None)
        d = qh.shape[-1]
        scale = kwargs.get("scale") or 1.0 / math.sqrt(d)
        delta = kv_delta(qh, kh, vh, ent[0], ent[1], a, n, st.alpha, mask, scale, st.chunk_bytes, qa)
        B, H = qh.shape[0], qh.shape[1]
        if skip_out:
            out = out.clone()
            out[:, :, qa:qa + n] = (out[:, :, qa:qa + n].float() + delta).to(out.dtype)
        else:
            o = out.view(B, Lq, H, d).clone()
            o[:, qa:qa + n] = (o[:, qa:qa + n].float() + delta.transpose(1, 2)).to(o.dtype)
            out = o.view(B, Lq, H * d)
        st.stats["guided"] += 1
        return out

    return override


def make_wrapper(st):
    def wrapper(executor, *args, **kwargs):
        st.ordinal = 0
        st.span = None
        if st.mode != "off":
            dm = getattr(executor, "class_obj", None)
            fam = detect_family(dm) if dm is not None else None
            if fam is not None:
                try:
                    st.span = target_span(dm, fam, list(args), kwargs)
                except Exception as e:
                    st.warn("span", f"layout failed ({type(e).__name__}: {e}); K/V guidance off for this call.")
        return executor(*args, **kwargs)
    return wrapper


def patch_model(model, st):
    m = model.clone()
    to = dict(m.model_options.get("transformer_options", {}))
    to["optimized_attention_override"] = make_override(st, to.get("optimized_attention_override"))
    m.model_options["transformer_options"] = to
    m.remove_wrappers_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, WRAPPER_KEY)
    m.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, WRAPPER_KEY, make_wrapper(st))
    return m


# ----------------------------------------------------------------------------------------------------------
# sampler
# ----------------------------------------------------------------------------------------------------------

class _VelocityGuider(comfy.samplers.CFGGuider):
    """Holds the source / edit conds so ComfyUI processes them; the edit loop calls sampling_function itself."""

    def __init__(self, model_patcher, conds):
        super().__init__(model_patcher)
        self.inner_set_conds(conds)


def _rms(t):
    return float(t.float().pow(2).mean().sqrt())


def run_edit(model, source_positive, edit_positive, negative, latent, sigmas, cfg_inversion=1.0, cfg_edit=1.0,
             alpha=0.25, beta=0.10, horizon=2, rms_cap=0.10, calls="", kv_until=1.0, offload=True, seed=0):
    import comfy.model_sampling as ms
    import comfy.sample
    from .guidance_utils import no_prefix_cache
    if not isinstance(model.get_model_object("model_sampling"), ms.CONST):
        raise ValueError(f"{LOG} needs a flow-matching (rectified flow) model.")
    st = RefKVState(alpha, calls, offload)
    m = patch_model(model, st)
    dm = m.model.diffusion_model
    fam = detect_family(dm)
    if fam is None and alpha > 0:
        print(f"{LOG} {type(dm).__name__}: no joint-attention layout known, K/V guidance off (look-ahead only).")
    sig = sigmas.detach().flatten().float().cpu()
    if sig[0] < sig[-1]:
        sig = sig.flip(0)
    N = sig.numel() - 1
    conds = {"src": source_positive, "edit": edit_positive}
    if negative is not None:
        conds["negative"] = negative
    g = _VelocityGuider(m, conds)
    src = latent["samples"]
    if getattr(src, "is_nested", False):
        import comfy.nested_tensor
        zeros = comfy.nested_tensor.NestedTensor([torch.zeros_like(t) for t in src.tensors])
    else:
        src = comfy.sample.fix_empty_latent_channels(m, src, latent.get("downscale_ratio_spacial", None))
        zeros = torch.zeros_like(src)
    log = {"nfe_inv": 0, "nfe_edit": 0, "clipped": 0, "corr_rms": []}
    kv_last = int(round(kv_until * N))   # K/V guidance on edit steps whose grid index i > N - kv_last

    def loop(extra_args, callback, latent_image):
        model_options = no_prefix_cache(extra_args.get("model_options", {}))
        inner = g.inner_model
        mss = inner.model_sampling

        def vel(x, s, key, cfg):
            ts = torch.full((x.shape[0],), max(float(s), 0.0), device=x.device, dtype=x.dtype)
            pos = g.conds.get(key)
            neg = g.conds.get("negative") if cfg != 1.0 else None
            mss.calculate_denoised = lambda sigma, out, xx: xx - out      # raw velocity, also valid at sigma 0
            try:
                den = comfy.samplers.sampling_function(inner, x, ts, neg, pos, cfg, model_options=model_options, seed=seed)
            finally:
                del mss.calculate_denoised
            return (x - den).float()

        x = latent_image.float()
        # 1. inversion with K/V recording
        r = [x.clone()]
        for i in range(N + 1):
            st.key = i
            st.mode = "record" if alpha > 0 else "off"
            s_i = float(sig[N - i])
            v = vel(r[-1].to(latent_image.dtype), s_i, "src", cfg_inversion)
            log["nfe_inv"] += 1
            if i < N:
                r.append(r[-1] + (float(sig[N - i - 1]) - s_i) * v)
        st.mode = "off"
        # r[i] is the state at sigma index (N - i) of the descending grid; map to ascending grid index i
        # 2. edit with K/V guidance + look-ahead
        z = r[N].clone()

        def edit_vel(xx, i):
            st.key = i
            st.mode = "guide" if (alpha > 0 and i > N - kv_last) else "off"
            out = vel(xx.to(latent_image.dtype), float(sig[N - i]), "edit", cfg_edit)
            st.mode = "off"
            log["nfe_edit"] += 1
            return out

        for i in range(N, 0, -1):
            b = z + (float(sig[N - i + 1]) - float(sig[N - i])) * edit_vel(z, i)
            j = max(0, i - 1 - int(horizon))
            if beta > 0 and horizon > 0 and i > 1 and j < i - 1:
                u = b.clone()
                for mstep in range(i - 1, j, -1):
                    u = u + (float(sig[N - mstep + 1]) - float(sig[N - mstep])) * edit_vel(u, mstep)
                delta = r[j] - u
                raw = beta * delta
                cap = rms_cap * _rms(b) / max(_rms(raw), 1e-6)
                if cap < 1.0:
                    log["clipped"] += 1
                d_ = raw * min(1.0, cap)
                log["corr_rms"].append(_rms(d_))
                z = b + d_
            else:
                z = b
            if callback is not None:
                callback(N - i, z, z, N)
        return z.to(latent_image.dtype)

    class _EditSampler(comfy.samplers.Sampler):
        def sample(self, model_wrap, sigmas_, extra_args, callback, noise, latent_image=None, denoise_mask=None,
                   disable_pbar=False):
            return loop(extra_args, callback, latent_image)

    out = g.sample(zeros, src, _EditSampler(), sig, seed=seed)
    msg = (f"{LOG} {fam or type(dm).__name__}: {N} steps, inversion {log['nfe_inv']} calls, edit {log['nfe_edit']} calls; "
           f"K/V guidance on {st.stats['guided']} attention calls (cache {st.nbytes() / 2 ** 20:.0f} MiB, "
           f"{st.stats['recorded']} entries); look-ahead corrections {len(log['corr_rms'])}, RMS-capped {log['clipped']}")
    print(msg)
    st.cache.clear()
    res = latent.copy()
    res.pop("noise_mask", None)
    res["samples"] = out
    return res, msg
