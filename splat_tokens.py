"""
Splat Tokens (latent-splatting concept C1): adaptive-footprint tokens with fractional positions.

On merge steps, settled 2x2 token cells (low x0 change over the last step and low detail inside the
cell) are replaced by ONE token each:
  input     the cell's mean, made variance-preserving: x_m = mean(x) + sigma * mean(eps_hat), where
            eps_hat = (x - (1 - sigma) x0_hist) / sigma, so the merged token's noise part has unit
            variance like any other token (a plain average would carry half the noise and look
            "less noisy" than its sigma);
  position  the mean of its members' RoPE positions, a fractional position (Qwen-Image 2.1 id table,
            LTX-2 patchifier coords, MiniMax H3 layout position_ids are all float);
  output    x0_m is splatted back onto the cell field with a tent (bilinear) footprint and each member
            adds its own deviation from the cell mean, carried from history; its velocity is rebuilt
            from its own x, so its noise stays exactly its own.
Every region is computed every step (at a coarser footprint where that is enough): nothing goes stale.
A cell splits again as soon as its x0 moves or gains detail (the score is recomputed each step).
A DIFFUSION_MODEL wrapper, so any sampler and guider keep working. Families: Qwen-Image 2.1, LTX-2, H3.
"""
import copy

import torch
import torch.nn.functional as F

import comfy.patcher_extension

from .checkerboard import (to_tokens, from_tokens, detect_family, _IdsOverride, qwen21_ids, _arg, _set_arg,
                           _Krea2IdsOverride, krea2_target_ids)

LOG = "[ZLD][SplatTokens]"
WRAPPER_KEY = "zld_splat_tokens"


def cell_members(h, w):
    """[ch*cw, 4] token indices of the complete 2x2 cells of an h x w grid (row-major)."""
    ch, cw = h // 2, w // 2
    i = torch.arange(ch).view(ch, 1) * 2
    j = torch.arange(cw).view(1, cw) * 2
    base = (i * w + j).reshape(-1)
    return torch.stack([base, base + 1, base + w, base + w + 1], 1)


def plan_merges(x0, prev, h, w, ratio, detail_weight=1.0):
    """x0 / prev [B, Cp, T, N] history -> (keep [T, N - 4m], merged [T, m, 4]) with m = ratio x cells per frame."""
    B, Cp, T, N = x0.shape
    mem = cell_members(h, w)                                             # [nc, 4]
    nc = mem.shape[0]
    m = int(ratio * nc)
    if m <= 0:
        return None
    xc = x0.float()[..., mem.to(x0.device)]                              # [B, Cp, T, nc, 4]
    change = (x0.float() - prev.float()).abs()[..., mem.to(x0.device)].mean(dim=(0, 1, 4))   # [T, nc]
    detail = xc.std(dim=4).mean(dim=(0, 1))                                                  # [T, nc]
    score = change / change.mean(1, keepdim=True).clamp_min(1e-8) \
        + detail_weight * detail / detail.mean(1, keepdim=True).clamp_min(1e-8)
    keep, merged = [], []
    for t in range(T):
        order = torch.argsort(score[t].cpu(), stable=True)
        cells = torch.sort(order[:m]).values
        mt = mem[cells]                                                  # [m, 4]
        used = torch.zeros(N, dtype=torch.bool)
        used[mt.reshape(-1)] = True
        keep.append(torch.nonzero(~used).flatten())
        merged.append(mt)
    return torch.stack(keep), torch.stack(merged)


def group_index(keep, merged, N):
    """[T*K, 4] global token indices (t*N + i) per sub-token: kept tokens repeat their own index."""
    T = keep.shape[0]
    rows = []
    for t in range(T):
        k = keep[t].view(-1, 1).expand(-1, 4)
        rows.append(torch.cat([k, merged[t]], 0) + t * N)
    return torch.cat(rows, 0)


def sub_attr(full, dim, G):
    """Mean of a per-token attribute over each sub-token's members (G [K', 4] indices along `dim`)."""
    idx = G.reshape(-1).to(full.device)
    sel = full.index_select(dim, idx)
    shp = list(sel.shape)
    shp[dim:dim + 1] = [G.shape[0], 4]
    sel = sel.reshape(shp)
    if not sel.is_floating_point():
        sel = sel.float()
    return sel.mean(dim + 1)


def _cell_field(tok, h, w):
    """[B, Cp, T, h*w] -> 2x2 cell means [B*T, Cp, h//2, w//2]."""
    B, Cp, T, N = tok.shape
    g = tok.permute(0, 2, 1, 3).reshape(B * T, Cp, h, w)[..., :h // 2 * 2, :w // 2 * 2]
    return F.avg_pool2d(g, 2)


def _splat_up(field, h, w):
    """Tent (bilinear) splat of a cell field [BT, Cp, ch, cw] back to the token grid [BT, Cp, h, w]."""
    up = F.interpolate(field, scale_factor=2, mode="bilinear", align_corners=False)
    ph, pw = h - up.shape[-2], w - up.shape[-1]
    if ph or pw:
        up = F.pad(up, (0, pw, 0, ph), mode="replicate")
    return up


def splat_back(fresh_keep, x0_m, keep, merged, hist, h, w):
    """Full [B, Cp, T, N] x0 from fresh kept tokens, merged-token x0 and history deviations."""
    B, Cp, T, N = hist.shape
    full = hist.float().clone()
    for t in range(T):
        full[:, :, t, keep[t].to(full.device)] = fresh_keep[:, :, t].float()
    # cell field of the current estimate, merged cells set to their merged token
    cur = full.clone()
    for t in range(T):
        mt = merged[t].to(full.device)
        cur[:, :, t, mt.reshape(-1)] = x0_m[:, :, t].float().repeat_interleave(4, dim=-1)
    M = _cell_field(cur, h, w)
    Mh = _cell_field(hist.float(), h, w)
    up = _splat_up(M, h, w).reshape(B, T, Cp, N).permute(0, 2, 1, 3)
    uph = _splat_up(Mh, h, w).reshape(B, T, Cp, N).permute(0, 2, 1, 3)
    est = up + (hist.float() - uph)
    for t in range(T):
        idx = merged[t].reshape(-1).to(full.device)
        full[:, :, t, idx] = est[:, :, t, idx]
    return full


def _sub_layout_pos(lay, pos_video, T, Hs, Ws):
    """H3 PackedLayout whose video segment is the given (fractional) per-sub-token positions."""
    va, vb, _ = next(s for s in lay.segments if s[2] == "video")
    if vb != lay.seq_len:
        raise RuntimeError(f"{LOG} H3 layout: the video segment is not last")
    n_sub = pos_video.shape[0]
    new = copy.copy(lay)
    new.position_ids = torch.cat([lay.position_ids[:va], pos_video.to(lay.position_ids.dtype)], 0)
    keep = lay.img_pos < va
    new.img_pos = torch.cat([lay.img_pos[keep], torch.arange(va, va + n_sub)])
    new.img_update = torch.cat([lay.img_update[keep], torch.ones(n_sub, dtype=torch.bool)])
    new.seq_len = va + n_sub
    new.segments = [s for s in lay.segments if s[2] != "video"] + [(va, va + n_sub, "video")]
    sig = list(lay.signature)
    sig[1], sig[2], sig[3] = T, Hs, Ws
    new.signature = tuple(sig)
    return new


class SplatTokenState:
    def __init__(self, ratio=0.5, sigma_max=0.6, sigma_min=0.05, full_first=2, full_last=1, detail_weight=1.0):
        self.ratio, self.sigma_max, self.sigma_min = ratio, sigma_max, sigma_min
        self.full_first, self.full_last, self.detail_weight = full_first, full_last, detail_weight
        self.reset()

    def reset(self):
        self.sched = None
        self.last_step = -1
        self.hist = {}
        self.plans = {}
        self.stats = {"tokens": 0, "computed": 0, "merge_steps": 0, "steps": 0, "printed": False, "cur": None}

    def step_of(self, sigma, sample_sigmas):
        if sample_sigmas is None:
            return None, None
        ss = sample_sigmas.flatten().float().cpu()
        if self.sched is None or self.sched.shape != ss.shape or not torch.allclose(self.sched, ss):
            self.reset()
            self.sched = ss
        i = int(torch.argmin((ss[:-1] - sigma).abs()))
        if i < self.last_step:
            self.reset()
            self.sched = ss
        self.last_step = max(self.last_step, i)
        return i, len(ss) - 1

    def record(self, key, step, x0):
        h = self.hist.get(key)
        if h is None or h["geom"] != tuple(x0.shape):
            self.hist[key] = {"x0": x0, "prev": None, "step": step, "geom": tuple(x0.shape)}
        elif h["step"] != step:
            h["prev"], h["x0"], h["step"] = h["x0"], x0, step
        else:
            h["x0"] = x0

    def plan(self, key, step, n, sigma, h, w):
        if step in self.plans:
            return self.plans[step]
        hs = self.hist.get(key)
        ok = (self.ratio > 0 and self.full_first <= step < n - self.full_last
              and self.sigma_min <= sigma <= self.sigma_max and hs is not None and hs["prev"] is not None)
        pl = plan_merges(hs["x0"], hs["prev"], h, w, self.ratio, self.detail_weight) if ok else None
        self.plans[step] = pl
        return pl


def make_wrapper(state):
    def wrapper(executor, *args, **kwargs):
        dm = getattr(executor, "class_obj", None)
        fam = detect_family(dm) if dm is not None else None
        if fam is None:
            return executor(*args, **kwargs)
        args = list(args)
        to_idx = {"qwen21": 5, "ltx": 5, "h3": 3, "krea2": 5}[fam]
        topts = _arg(args, kwargs, to_idx, "transformer_options", {}) or {}
        sig_t = topts.get("sigmas")
        if sig_t is None:
            return executor(*args, **kwargs)
        sigma = float(sig_t.flatten().max())
        step, n = state.step_of(sigma, topts.get("sample_sigmas"))
        if step is None or sigma <= 0:
            return executor(*args, **kwargs)
        x = args[0]
        if fam == "qwen21":
            if not torch.is_tensor(x) or x.ndim != 4:
                return executor(*args, **kwargs)
            lat, p = x.unsqueeze(2), 1
        elif fam == "krea2":
            if not torch.is_tensor(x) or x.ndim not in (4, 5) or (x.ndim == 5 and x.shape[2] != 1):
                return executor(*args, **kwargs)
            lat, p = (x if x.ndim == 5 else x.unsqueeze(2)), dm.patch
            if lat.shape[-1] % p or lat.shape[-2] % p:
                return executor(*args, **kwargs)
        elif fam == "ltx":
            vx = x[0] if isinstance(x, (list, tuple)) else x
            if vx.ndim != 5 or tuple(dm.patchifier.patch_size) != (1, 1, 1):
                return executor(*args, **kwargs)
            kf = _arg(args, kwargs, 6, "keyframe_idxs")
            if kf is not None and torch.is_tensor(kf) and kf.numel() > 0 and kf.shape[2] > 0:
                return executor(*args, **kwargs)
            lat, p = vx, 1
        else:
            lat, p = x[0], 2
            if lat.shape[-1] % 2 or lat.shape[-2] % 2 or lat.shape[0] != 1:
                return executor(*args, **kwargs)
            dmask = kwargs.get("denoise_mask")
            if dmask is not None and not bool((dmask >= 1.0 - 1e-3).all()):
                return executor(*args, **kwargs)
        B, C, T, H, W = lat.shape
        h, w = H // p, W // p
        N = h * w
        key = tuple(topts.get("uuids", ())) or tuple(topts.get("cond_or_uncond", ()))
        st = state.stats
        new_step = st["cur"] != step
        if new_step:
            st["cur"] = step
            st["steps"] += 1
        x_tok = to_tokens(lat.float(), p)
        pl = state.plan(key, step, n, sigma, h, w) if h >= 2 and w >= 2 else None
        hs = state.hist.get(key)
        if pl is None or hs is None or hs["x0"].shape != x_tok.shape:
            out = executor(*args, **kwargs)
            vout = _vout(fam, out)
            state.record(key, step, x_tok - sigma * to_tokens(vout.float(), p))
            if new_step:
                st["tokens"] += T * N
                st["computed"] += T * N
            _report(state, step, n)
            return out

        keep, merged = pl
        G = group_index(keep, merged, N)                                  # [T*K, 4] global (t*N + i)
        K = G.shape[0] // T
        if new_step:
            st["tokens"] += T * N
            st["computed"] += T * K
            st["merge_steps"] += 1
        x0g = hs["x0"]
        eps_hat = (x_tok - (1.0 - sigma) * x0g) / max(sigma, 1e-6)
        flat = lambda t_: t_.reshape(B, t_.shape[1], T * N)                # [B, Cp, T*N]
        x_mean = sub_attr(flat(x_tok), 2, G)
        e_mean = sub_attr(flat(eps_hat), 2, G)
        is_m = torch.zeros(T, K, dtype=torch.bool)
        is_m[:, keep.shape[1]:] = True
        is_m = is_m.reshape(-1).to(x_mean.device)
        sub = torch.where(is_m.view(1, 1, -1), x_mean + sigma * e_mean, x_mean)   # variance-preserving merge
        sub_lat = from_tokens(sub.reshape(B, -1, T, K), p, C, 1, K).to(lat.dtype)

        restore = []
        try:
            if fam == "qwen21":
                ctx = _arg(args, kwargs, 2, "context")
                refs = _arg(args, kwargs, 3, "ref_latents")
                slots = _arg(args, kwargs, 4, "image_slots")
                full_ids = qwen21_ids(x.shape, ctx.shape[1], refs, slots, x.device)
                img = full_ids[-N:]
                ids = torch.cat([full_ids[:-N], sub_attr(img, 0, G)], 0).unsqueeze(0)
                inner = dm.pe_embedder
                dm.pe_embedder = _IdsOverride(inner, ids)
                restore.append(lambda: setattr(dm, "pe_embedder", inner))
                import comfy.ldm.qwen_image21.model as qm
                key_fn = qm.prefix_cache_key
                qm.prefix_cache_key = lambda _x, c, r, s_, _k=key_fn, _full=x: _k(_full, c, r, s_)
                restore.append(lambda: setattr(qm, "prefix_cache_key", key_fn))
                args[0] = sub_lat[:, :, 0]
            elif fam == "krea2":
                ctx = _arg(args, kwargs, 2, "context")
                tgt = sub_attr(krea2_target_ids(h, w, x.device), 0, G)
                inner = dm.pe_embedder
                dm.pe_embedder = _Krea2IdsOverride(inner, ctx.shape[1], tgt)
                restore.append(lambda: setattr(dm, "pe_embedder", inner))
                args[0] = sub_lat if x.ndim == 5 else sub_lat[:, :, 0]
            elif fam == "ltx":
                pf = dm.patchifier
                orig = pf.patchify

                def patchify(latents, _orig=orig, _pf=pf):
                    toks, coords = _orig(latents)
                    if latents.shape[-2:] == (1, K) and latents.shape[2] == T:
                        full = _pf.get_latent_coords(T, H, W, latents.shape[0], latents.device)
                        coords = sub_attr(full, 2, G)
                    return toks, coords
                pf.patchify = patchify
                restore.append(lambda: delattr(pf, "patchify") if "patchify" in pf.__dict__ else None)
                args[0] = [sub_lat] + list(x[1:]) if isinstance(x, (list, tuple)) else sub_lat
                ts = args[1]
                if torch.is_tensor(ts) and ts.ndim >= 2 and ts.shape[1] == T * H * W:
                    args[1] = sub_attr(ts, 1, G).to(ts.dtype)
                dm_ = _arg(args, kwargs, 7, "denoise_mask")
                if torch.is_tensor(dm_) and dm_.ndim == 5 and tuple(dm_.shape[-3:]) == (T, H, W):
                    sm = sub_attr(dm_.reshape(dm_.shape[0], dm_.shape[1], -1), 2, G)
                    _set_arg(args, kwargs, 7, "denoise_mask", sm.reshape(dm_.shape[0], dm_.shape[1], T, 1, K).to(dm_.dtype))
            else:
                import comfy.ldm.minimax.model as mm
                payload = dict(kwargs.get("minimax_payload") or {})
                ctx0 = _arg(args, kwargs, 2, "context")
                full_sig = (ctx0.shape[1], T, H, W, x[1].shape[-1])
                lay = payload.get("layout")
                if lay is None or lay.signature != full_sig:
                    lay = mm.PackedLayout(ctx0.shape[1], T, H, W, x[1].shape[-1],
                                          keyframes=payload.get("keyframes"), refs=payload.get("refs"))
                va, vb, _ = next(s for s in lay.segments if s[2] == "video")
                pos = sub_attr(lay.position_ids[va:vb], 0, G)
                payload["layout"] = _sub_layout_pos(lay, pos, T, p, K * p)
                kwargs["minimax_payload"] = payload
                kwargs.pop("denoise_mask", None)
                args[0] = [sub_lat] + list(x[1:])
            out = executor(*args, **kwargs)
        finally:
            for r in restore:
                r()

        vsub = _vout(fam, out)
        v_tok = to_tokens(vsub.float(), p).reshape(B, -1, T, K)
        x0_sub = sub.reshape(B, -1, T, K) - sigma * v_tok
        nk = keep.shape[1]
        est = splat_back(x0_sub[..., :nk], x0_sub[..., nk:], keep, merged, x0g, h, w)
        state.record(key, step, est)
        v_full = (x_tok - est) / sigma
        v_lat = from_tokens(v_full, p, C, h, w).to(vsub.dtype)
        _report(state, step, n)
        if fam == "qwen21" or (fam == "krea2" and x.ndim == 4):
            return v_lat[:, :, 0]
        if fam == "krea2":
            return v_lat
        res = list(out)
        res[0] = v_lat
        return res

    return wrapper


def _vout(fam, out):
    if fam == "qwen21":
        return out.unsqueeze(2)
    if fam == "krea2":
        return out if out.ndim == 5 else out.unsqueeze(2)
    return out[0]


def _report(state, step, n):
    st = state.stats
    if step >= n - 1 and not st["printed"] and st["steps"] > 0:
        st["printed"] = True
        frac = st["computed"] / max(1, st["tokens"])
        print(f"{LOG} {st['merge_steps']} of {st['steps']} steps merged; video tokens computed {100 * frac:.1f}% "
              f"of full")


def log_run(state):
    """End of a sampling run (OUTER_SAMPLE wrapper): the run log for comfy-compare (see runlog.py)."""
    st = state.stats
    if not state.log_tag or not st.get("steps"):
        return
    from .runlog import emit
    frac = st["computed"] / max(1, st["tokens"])
    msg = f"{LOG} {st['merge_steps']} of {st['steps']} steps merged; video tokens computed {100 * frac:.1f}% of full"
    emit(state.log_tag, "SplatTokens", msg, compute_fraction=frac,
         metrics={"steps": st["steps"], "steps_merged": st["merge_steps"], "tokens_computed_fraction": frac},
         settings=state.log_settings)


def patch_model(model, ratio=0.5, sigma_max=0.6, sigma_min=0.05, full_first=2, full_last=1, detail_weight=1.0,
                log_tag=""):
    fam = detect_family(model.model.diffusion_model)
    if fam is None:
        print(f"{LOG} {type(model.model.diffusion_model).__name__} is not supported (Qwen-Image 2.1, LTX-2, Krea 2, "
              f"MiniMax H3); the model is returned unchanged.")
        return model, None
    m = model.clone()
    state = SplatTokenState(ratio, sigma_max, sigma_min, full_first, full_last, detail_weight)
    state.log_tag = str(log_tag or "")
    state.log_settings = {"merge_ratio": ratio, "sigma_max": sigma_max, "sigma_min": sigma_min,
                          "full_first": full_first, "full_last": full_last, "detail_weight": detail_weight}
    if hasattr(m, "remove_wrappers_with_key"):
        m.remove_wrappers_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, WRAPPER_KEY)
    m.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, WRAPPER_KEY, make_wrapper(state))
    if state.log_tag:
        from .runlog import attach_flush
        attach_flush(m, "zld_splat_tokens", None, lambda: log_run(state))
    print(f"{LOG} {fam}: up to {100 * ratio:.0f}% of 2x2 cells merged per step for sigma {sigma_min}-{sigma_max}")
    return m, state
