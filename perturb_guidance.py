# perturb_guidance.py
#
# Guiders whose weak prediction comes from a perturbed forward pass or a
# weaker model, plus a frequency-split CFG.
#
#   SoftPAGGuider        HeadHunter / SoftPAG (arXiv 2506.10978): perturbed-
#                        attention guidance per attention head. The chosen
#                        heads' self-attention map is pulled toward identity,
#                            A' = (1 - u) A + u I   =>   out_h = (1 - u) out_h + u V_h
#                        (no attention map needed), and
#                            pred = u0 + cfg (c - u0) + pag (c - c_pert).
#   HeadHunterSearch     greedy head search (Alg. 1) with a local scorer.
#   ERGGuider            Entropy Rectifying Guidance (arXiv 2504.13987): the
#                        weak branch is the positive prompt with attention
#                        logits scaled by tau (0.01: near-uniform) in a block
#                        range, late in sampling, plus (C-ERG) a prompt encoded
#                        with text-encoder attention temperature tau_c:
#                            pred = weak + w (c - weak)
#   MixtureOfGuidance    AudioMoG (arXiv 2509.23727): CFG mixed with
#                        autoguidance. Weak model = a second model (earlier
#                        checkpoint, lower precision, LoRA-free base) or, when
#                        none is given, the model itself with SoftPAG heads.
#                            PG: g(0) + w1 (g(c) - g(0)) + w2 (g(c) - b(c))
#                            HG: ucAG + w3 (cAG - ucAG),
#                                cAG = b(c) + w1 (g(c) - b(c)), ucAG = b(0) + w2 (g(0) - b(0))
#   ZeResFDGGuider       CADE 2.5 / ZeResFDG (arXiv 2510.12954) in velocity space:
#                        frequency-decoupled guidance (3x3 Gaussian split,
#                        0.6 low / 1.3 high), RescaleFDG and CFG-Zero-FD modes
#                        switched by an EMA of the high-frequency share, and a
#                        per-sample quantile clamp (QSilk).

import math

import torch
import torch.nn.functional as F

import comfy.samplers

from .guidance_utils import no_prefix_cache, split, join, schedule_position
from .guidance_utils import ranged, step_fraction

LOG = "[ZLD]"
PERTURB_KEY = "zld_perturb"


# ----------------------------------------------------------------------------
# attention-site bookkeeping shared by SoftPAG / ERG
# ----------------------------------------------------------------------------

def _bhnd(t, heads, sr):
    if sr:
        return t
    b, n, hd = t.shape
    return t.view(b, n, heads, hd // heads).transpose(1, 2)


def _back(t, sr_out, like_shape):
    if sr_out:
        return t
    b, h, n, d = t.shape
    return t.transpose(1, 2).reshape(b, n, h * d)


def parse_heads(spec):
    """'all' -> None; '11:15, 1:10, 7' -> {11: {15}, 1: {10}, 7: 'all'}."""
    spec = (spec or "").strip().lower()
    if spec in ("", "all"):
        return None
    out = {}
    for part in spec.replace(";", ",").split(","):
        part = part.strip()
        if not part:
            continue
        if ":" in part:
            l, h = part.split(":", 1)
            l = int(l.strip().lstrip("l"))
            hs = out.setdefault(l, set())
            if hs != "all":
                hs.add(int(h.strip().lstrip("h")))
        elif "-" in part:
            a, b = part.split("-", 1)
            for l in range(int(a), int(b) + 1):
                out[l] = "all"
        else:
            out[int(part.lstrip("l"))] = "all"
    return out


class SiteState:
    def __init__(self):
        self.order = 0
        self.n_sites = None

    def reset(self):
        self.order = 0


def site_counter(states, prev=None):
    def wrapper(apply_model, args):
        for s in states:
            s.reset()
        out = prev(apply_model, args) if prev is not None else apply_model(args["input"], args["timestep"], **args["c"])
        for s in states:
            if s.n_sites is None and s.order > 0:
                s.n_sites = s.order
        return out
    return wrapper


def _self_attention(q, k, sr, bi, allow_prefix):
    nq = q.shape[2] if sr else q.shape[1]
    nk = k.shape[2] if sr else k.shape[1]
    if nk == nq:
        return True, nq, nk
    return (nk > nq and (bi is not None or allow_prefix)), nq, nk


def _layer_of(st, bi):
    return int(bi) if bi is not None else st.order


# ----------------------------------------------------------------------------
# SoftPAG
# ----------------------------------------------------------------------------

class SoftPAGState(SiteState):
    def __init__(self, heads, u, layers=None):
        super().__init__()
        self.heads = heads          # None = all heads of `layers`
        self.layers = layers        # optional (lo, hi) inclusive when heads is None
        self.u = u
        self.hits = 0
        self.allow_prefix = False

    def heads_for(self, layer, n_heads):
        if self.heads is None:
            if self.layers is None:
                return list(range(n_heads))
            lo, hi = self.layers
            return list(range(n_heads)) if lo <= layer <= hi else []
        hs = self.heads.get(layer)
        if hs is None:
            return []
        return list(range(n_heads)) if hs == "all" else [h for h in hs if h < n_heads]


def make_softpag_override(st, prev=None):
    def call(func, *a, **kw):
        return prev(func, *a, **kw) if prev is not None else func(*a, **kw)

    def override(func, *args, **kwargs):
        to = kwargs.get("transformer_options") or {}
        if len(args) < 3:
            return call(func, *args, **kwargs)
        q, k, v = args[:3]
        heads = args[3] if len(args) > 3 else kwargs.get("heads")      # Wan passes it by name
        if heads is None:
            return call(func, *args, **kwargs)
        sr = bool(kwargs.get("skip_reshape", False))
        bi = to.get("block_index", None)
        ok, nq, nk = _self_attention(q, k, sr, bi, st.allow_prefix)
        if not ok:
            return call(func, *args, **kwargs)
        layer = _layer_of(st, bi)
        st.order += 1
        if to.get(PERTURB_KEY) is not st:
            return call(func, *args, **kwargs)
        hs = st.heads_for(layer, heads)
        out = call(func, *args, **kwargs)
        if not hs or st.u <= 0:
            return out
        so = bool(kwargs.get("skip_output_reshape", False))
        o = _bhnd(out, heads, so).clone()
        vs = _bhnd(v, heads, sr)[:, :, nk - nq:]
        if vs.shape[0] != o.shape[0]:
            vs = vs[:1].expand(o.shape[0], *vs.shape[1:])
        if vs.shape[1] != o.shape[1]:          # grouped-query attention: fewer K/V heads
            vs = vs.repeat_interleave(o.shape[1] // vs.shape[1], dim=1)
        idx = torch.tensor(hs, device=o.device)
        o[:, idx] = (1.0 - st.u) * o[:, idx] + st.u * vs[:, idx].to(o.dtype)
        st.hits += 1
        return _back(o, so, out.shape)

    return override


def _install(m, st, override_maker):
    to = dict(m.model_options.get("transformer_options", {}))
    m.model_options["transformer_options"] = to
    to["optimized_attention_override"] = override_maker(st, to.get("optimized_attention_override"))
    return to


def _with_flag(model_options, st):
    import comfy.model_patcher
    mo = comfy.model_patcher.create_model_options_clone(model_options)
    to = mo.setdefault("transformer_options", {})
    to = dict(to)
    to[PERTURB_KEY] = st
    mo["transformer_options"] = to
    return mo


def prepare_perturbed(model_patcher, st, override_maker):
    m = model_patcher.clone()
    _install(m, st, override_maker)
    m.set_model_unet_function_wrapper(site_counter([st], m.model_options.get("model_function_wrapper")))
    from .attn_bridge import install_attention_bridge
    install_attention_bridge(m)
    st.allow_prefix = "yue2" in type(m.model.diffusion_model).__module__
    m.model_options = no_prefix_cache(m.model_options)
    return m


def _one(inner, cond, x, t, mo):
    return comfy.samplers.calc_cond_batch(inner, [cond], x, t, mo)[0]


class SoftPAGGuider(comfy.samplers.CFGGuider):
    def __init__(self, model_patcher, heads, u, pag_scale, start, end):
        st = SoftPAGState(parse_heads(heads), u)
        super().__init__(prepare_perturbed(model_patcher, st, make_softpag_override))
        self.st, self.pag, self.start, self.end = st, pag_scale, start, end

    def predict_noise(self, x, timestep, model_options={}, seed=None):
        mo = no_prefix_cache(model_options)
        pos, neg = self.conds.get("positive"), self.conds.get("negative")
        c = _one(self.inner_model, pos, x, timestep, mo)
        out = c
        if neg is not None and self.cfg != 1.0:
            u = _one(self.inner_model, neg, x, timestep, mo)
            out = u + self.cfg * (c - u)
        step, total, _ = schedule_position(timestep, model_options)
        frac = step / total if step is not None else 0.0
        if self.pag != 0 and (ranged(model_options) or self.start <= frac <= self.end):
            p = _one(self.inner_model, pos, x, timestep, _with_flag(mo, self.st))
            out = out + self.pag * (c - p)
        return out


# ----------------------------------------------------------------------------
# HeadHunter search
# ----------------------------------------------------------------------------

def head_hunter_search(model, positive, negative, latent, scorer, seeds, steps, cfg, pag, u, top_k, rounds,
                       layers_spec, heads_per_layer, sampler_name="euler"):
    """Greedy head search (HeadHunter Alg. 1): returns ('l:h, ...', log)."""
    import comfy.sample
    import comfy.nested_tensor
    from .loop_blocks import parse_blocks, find_blocks
    from .guidance_utils import latent_shapes_of
    dm = model.model.diffusion_model
    n_blocks = len(find_blocks(dm)) or 1
    layers = parse_blocks(layers_spec, n_blocks)
    probe = SoftPAGState(None, 1.0)
    # number of heads: read from the first self-attention call
    heads_seen = {}

    def probe_override(func, *args, **kwargs):
        if len(args) >= 4:
            heads_seen.setdefault("h", args[3])
        return func(*args, **kwargs)

    sigmas = comfy.samplers.calculate_sigmas(model.get_model_object("model_sampling"), "simple", steps).cpu()
    samples = latent["samples"]

    def generate(head_map, seed):
        g = SoftPAGGuider(model, "", u, pag, 0.0, 1.0)
        g.st.heads = head_map if head_map else {-1: set()}
        g.set_conds(positive, negative)
        g.set_cfg(cfg)
        store = {}

        def cb(step, x0, x, total):
            store["x0"] = x0
            store["shapes"] = latent_shapes_of(g)

        if getattr(samples, "is_nested", False):
            import comfy.nested_tensor as _nt
            noise = _nt.NestedTensor([comfy.sample.prepare_noise(t, seed) for t in samples.tensors])
        else:
            noise = comfy.sample.prepare_noise(samples, seed)
        g.sample(noise, samples, comfy.samplers.sampler_object(sampler_name), sigmas, callback=cb,
                 disable_pbar=True, seed=seed)
        return scorer(store["x0"], store.get("shapes"), model.model)

    m = model.clone()
    to = dict(m.model_options.get("transformer_options", {}))
    to["optimized_attention_override"] = probe_override
    m.model_options["transformer_options"] = to
    g0 = comfy.samplers.CFGGuider(m)
    g0.set_conds(positive, negative)
    g0.set_cfg(1.0)
    if getattr(samples, "is_nested", False):
        import comfy.nested_tensor as _nt
        noise0 = _nt.NestedTensor([comfy.sample.prepare_noise(t, 0) for t in samples.tensors])
    else:
        noise0 = comfy.sample.prepare_noise(samples, 0)
    g0.sample(noise0, samples, comfy.samplers.sampler_object("euler"), sigmas[-2:],
              disable_pbar=True, seed=0)
    H = int(heads_seen.get("h", 1))
    hs = list(range(H))
    if heads_per_layer > 0 and heads_per_layer < H:
        gen = torch.Generator().manual_seed(1234)
        hs = sorted(torch.randperm(H, generator=gen)[:heads_per_layer].tolist())
    cands = [(l, h) for l in layers for h in hs]
    chosen = {}
    log = []
    for r in range(rounds):
        scores = []
        for (l, h) in cands:
            hm = {kk: set(vv) for kk, vv in chosen.items()}
            hm.setdefault(l, set()).add(h)
            sc = sum(generate(hm, s) for s in seeds) / len(seeds)
            scores.append((sc, l, h))
        scores.sort(reverse=True)
        for sc, l, h in scores[:top_k]:
            chosen.setdefault(l, set()).add(h)
            log.append(f"round {r + 1}: L{l}H{h} score {sc:.4f}")
        cands = [c for c in cands if not (c[0] in chosen and c[1] in chosen[c[0]])]
        print(f"{LOG}[HeadHunter] round {r + 1}: best " + ", ".join(f"L{l}H{h}={sc:.3f}" for sc, l, h in scores[:top_k]))
    spec = ", ".join(f"{l}:{h}" for l in sorted(chosen) for h in sorted(chosen[l]))
    return spec, "\n".join(log)


# ----------------------------------------------------------------------------
# ERG
# ----------------------------------------------------------------------------

class ERGState(SiteState):
    def __init__(self, tau, layers_spec):
        super().__init__()
        self.tau = tau
        self.spec = layers_spec
        self.layers = None
        self.active = False
        self.hits = 0
        self.allow_prefix = False


def make_erg_override(st, prev=None):
    def call(func, *a, **kw):
        return prev(func, *a, **kw) if prev is not None else func(*a, **kw)

    def override(func, *args, **kwargs):
        to = kwargs.get("transformer_options") or {}
        if len(args) < 4:
            return call(func, *args, **kwargs)
        q, k = args[0], args[1]
        sr = bool(kwargs.get("skip_reshape", False))
        bi = to.get("block_index", None)
        ok, nq, nk = _self_attention(q, k, sr, bi, st.allow_prefix)
        if not ok:
            return call(func, *args, **kwargs)
        layer = _layer_of(st, bi)
        st.order += 1
        if to.get(PERTURB_KEY) is not st or not st.active or st.layers is None or layer not in st.layers:
            return call(func, *args, **kwargs)
        st.hits += 1
        return call(func, q * st.tau, *args[1:], **kwargs)

    return override


class ERGGuider(comfy.samplers.CFGGuider):
    def __init__(self, model_patcher, tau, blocks, kappa, scale):
        st = ERGState(tau, blocks)
        m = prepare_perturbed(model_patcher, st, make_erg_override)
        from .loop_blocks import find_blocks, parse_blocks
        nb = len(find_blocks(m.model.diffusion_model))
        st.layers = set(parse_blocks(blocks, nb)) if nb else None
        super().__init__(m)
        self.st, self.kappa, self.scale = st, kappa, scale

    def predict_noise(self, x, timestep, model_options={}, seed=None):
        mo = no_prefix_cache(model_options)
        pos = self.conds.get("positive")
        weak_cond = self.conds.get("weak_positive", pos)
        c = _one(self.inner_model, pos, x, timestep, mo)
        s = float(timestep.flatten()[0]) if isinstance(timestep, torch.Tensor) else float(timestep)
        if self.st.layers is None and self.st.n_sites:
            self.st.layers = set(range(int(round(self.st.n_sites * 0.25)), int(round(self.st.n_sites * 0.5)) + 1))
        self.st.active = ranged(model_options) or s < 1.0 - self.kappa
        weak = _one(self.inner_model, weak_cond, x, timestep, _with_flag(mo, self.st))
        self.st.active = False
        return weak + self.scale * (c - weak)


def _scale_attn_input(q, tau):
    """q * tau for a plain tensor or for ComfyUI's AttentionTensorContainer (newer builds pass q / k / v wrapped
    in single-owner containers; the result is re-wrapped so the backend still sees three containers)."""
    if isinstance(q, torch.Tensor):
        return q * tau
    if hasattr(q, "take") and hasattr(q, "peek"):
        return type(q)(q.take() * tau)
    return q * tau


def encode_with_te_temperature(clip, text, tau, skip_layers=1):
    """Encode `text` with the text encoder's self-attention logits scaled by tau (C-ERG)."""
    import importlib
    mods = []
    for name in ("comfy.text_encoders.llama", "comfy.text_encoders.qwen35", "comfy.text_encoders.qwen3vl",
                 "comfy.text_encoders.gemma4", "comfy.text_encoders.t5", "comfy.clip_model"):
        try:
            mods.append(importlib.import_module(name))
        except Exception:
            pass
    counter = {"n": 0}
    saved = []

    def shim_for(fn):
        def shim(q, k, v, *a, **kw):
            counter["n"] += 1
            if counter["n"] > skip_layers:
                q = _scale_attn_input(q, tau)
            return fn(q, k, v, *a, **kw)
        return shim

    for mod in mods:
        if hasattr(mod, "optimized_attention"):
            saved.append((mod, "optimized_attention", mod.optimized_attention))
            mod.optimized_attention = shim_for(mod.optimized_attention)
        if hasattr(mod, "optimized_attention_for_device"):
            orig = mod.optimized_attention_for_device
            saved.append((mod, "optimized_attention_for_device", orig))
            mod.optimized_attention_for_device = (lambda o: (lambda *a, **kw: shim_for(o(*a, **kw))))(orig)
    try:
        cond = clip.encode_from_tokens_scheduled(clip.tokenize(text))
    finally:
        for mod, name, orig in saved:
            setattr(mod, name, orig)
    print(f"{LOG}[ERG] text encoder: {counter['n']} attention calls, logits x{tau} after the first {skip_layers}")
    return cond, counter["n"]


# ----------------------------------------------------------------------------
# Mixture of Guidance (AudioMoG)
# ----------------------------------------------------------------------------

from .multi_model import MultiModelGuider  # noqa: E402


class MixtureOfGuidanceGuider(MultiModelGuider):
    def __init__(self, model_patcher, mode, w1, w2, w3, self_heads, self_u):
        st = SoftPAGState(parse_heads(self_heads), self_u)
        super().__init__(prepare_perturbed(model_patcher, st, make_softpag_override))
        self.st = st
        self.mode, self.w1, self.w2, self.w3 = mode, w1, w2, w3
        self.has_weak = False
        self.start, self.end, self.outside_cfg = 0.0, 1.0, -1.0
        self.calls = [0, 0]   # (mixture, plain CFG) model-call steps

    def set_window(self, start, end, outside_cfg):
        self.start, self.end = float(min(start, end)), float(max(start, end))
        self.outside_cfg = float(outside_cfg)

    def plain_cfg(self):
        """The CFG scale the mixture reduces to when the weak prediction equals the strong one."""
        if self.outside_cfg >= 0:
            return self.outside_cfg
        return self.w1 if self.mode == "PG (3 passes)" else self.w3

    def _in_window(self, timestep, model_options):
        if ranged(model_options) or (self.start <= 0.0 and self.end >= 1.0):
            return True
        frac = step_fraction(timestep, model_options)
        return frac is None or self.start - 1e-9 <= frac <= self.end + 1e-9

    def set_weak(self, weak_model):
        self.add_extra("weak", weak_model, None, None, 1.0)
        self.has_weak = True

    def _weak(self, cond_key, x, t, mo):
        if self.has_weak:
            e = self._x["weak"]
            self._activate(e)
            r = self._one(e.model, e.conds.get(cond_key), x, t, self._extra_options(e, mo))
            self._activate_main()
            return r
        return self._one(self.inner_model, self.conds.get(cond_key), x, t, _with_flag(mo, self.st))

    def predict_noise(self, x, timestep, model_options={}, seed=None):
        mo = no_prefix_cache(model_options)
        self._activate_main()
        gc = self._one(self.inner_model, self.conds.get("positive"), x, timestep, mo)
        gu = self._one(self.inner_model, self.conds.get("negative"), x, timestep, mo)
        if not self._in_window(timestep, model_options):
            # outside the window: plain CFG, no weak-model calls
            self.calls[1] += 1
            return gu + self.plain_cfg() * (gc - gu)
        self.calls[0] += 1
        bc = self._weak("positive", x, timestep, mo)
        if self.mode == "PG (3 passes)":
            return gu + self.w1 * (gc - gu) + self.w2 * (gc - bc)
        bu = self._weak("negative", x, timestep, mo)
        cag = bc + self.w1 * (gc - bc)
        ucag = bu + self.w2 * (gu - bu)
        return ucag + self.w3 * (cag - ucag)


# ----------------------------------------------------------------------------
# ZeResFDG (CADE 2.5)
# ----------------------------------------------------------------------------

def _gauss3(t, sigma=1.0):
    """3x3 Gaussian low-pass over the last two dims (any leading dims), reflect padding."""
    if t.shape[-1] < 2 or t.shape[-2] < 2:
        return t
    r = torch.arange(-1, 2, dtype=torch.float32, device=t.device)
    g = torch.exp(-r ** 2 / (2 * sigma ** 2))
    g = g / g.sum()
    k = (g[:, None] * g[None, :])[None, None]
    sh = t.shape
    flat = t.reshape(-1, 1, sh[-2], sh[-1]).float()
    out = F.conv2d(F.pad(flat, (1, 1, 1, 1), mode="reflect"), k)
    return out.reshape(sh).to(t.dtype)


def _gauss1(t, sigma=1.0):
    if t.shape[-1] < 2:
        return t
    r = torch.arange(-1, 2, dtype=torch.float32, device=t.device)
    g = torch.exp(-r ** 2 / (2 * sigma ** 2))
    g = (g / g.sum())[None, None]
    sh = t.shape
    flat = t.reshape(-1, 1, sh[-1]).float()
    return F.conv1d(F.pad(flat, (1, 1), mode="reflect"), g).reshape(sh).to(t.dtype)


def _low(t, sigma):
    return _gauss3(t, sigma) if t.ndim >= 4 else _gauss1(t, sigma)


class ZeResFDGGuider(comfy.samplers.CFGGuider):
    MODES = ["auto (spectral EMA)", "CFGZeroFD", "RescaleFDG"]

    def __init__(self, model_patcher, mode, lam_low, lam_high, rescale, blur_sigma, ema_beta, up, down, qclamp):
        super().__init__(model_patcher)
        self.mode, self.ll, self.lh, self.rescale = mode, lam_low, lam_high, rescale
        self.bs, self.beta, self.up, self.down, self.q = blur_sigma, ema_beta, up, down, qclamp
        self._reset()

    def _reset(self):
        self.rho = None
        self.cur = "CFGZeroFD"
        self.last_sigma = None
        self.switches = 0

    def predict_noise(self, x, timestep, model_options={}, seed=None):
        mo = no_prefix_cache(model_options)
        s = float(timestep.flatten()[0]) if isinstance(timestep, torch.Tensor) else float(timestep)
        if self.last_sigma is not None and s > self.last_sigma + 1e-6:
            self._reset()
        self.last_sigma = s
        pos, neg = self.conds.get("positive"), self.conds.get("negative")
        c = _one(self.inner_model, pos, x, timestep, mo)
        if neg is None or self.cfg == 1.0:
            return c
        u = _one(self.inner_model, neg, x, timestep, mo)
        sg = max(s, 1e-4)
        shapes = getattr(self.inner_model, "latent_shapes", None)
        xs, cs, us = split(x, shapes), split(c, shapes), split(u, shapes)
        outs = []
        hf_share = []
        for xp, cp, up in zip(xs, cs, us):
            vc, vu = (xp - cp) / sg, (xp - up) / sg
            d = vc - vu
            dl = _low(d, self.bs)
            dh = d - dl
            el, eh = float(dl.float().pow(2).sum()), float(dh.float().pow(2).sum())
            hf_share.append(eh / max(el + eh, 1e-12))
            outs.append((xp, cp, up, vc, vu))
        r = hf_share[0]
        self.rho = r if self.rho is None else self.beta * self.rho + (1 - self.beta) * r
        mode = self.mode
        if mode.startswith("auto"):
            if self.cur == "CFGZeroFD" and self.rho >= self.up:
                self.cur, self.switches = "RescaleFDG", self.switches + 1
            elif self.cur == "RescaleFDG" and self.rho <= self.down:
                self.cur, self.switches = "CFGZeroFD", self.switches + 1
            mode = self.cur
        res = []
        for xp, cp, up, vc, vu in outs:
            b = vc.shape[0]
            if mode == "CFGZeroFD":
                fc, fu = vc.reshape(b, -1).float(), vu.reshape(b, -1).float()
                a = ((fc * fu).sum(1) / fu.pow(2).sum(1).clamp_min(1e-12)).reshape(b, *([1] * (vc.ndim - 1))).to(vc.dtype)
                rr = vc - a * vu
                rl = _low(rr, self.bs)
                v = a * vu + self.cfg * (self.ll * rl + self.lh * (rr - rl))
            else:
                d = vc - vu
                dl = _low(d, self.bs)
                y = vu + self.cfg * (self.ll * dl + self.lh * (d - dl))
                dims = list(range(1, vc.ndim))
                ratio = vc.std(dim=dims, keepdim=True) / y.std(dim=dims, keepdim=True).clamp_min(1e-8)
                v = self.rescale * y * ratio + (1 - self.rescale) * y
            den = xp - sg * v
            if self.q > 0:
                flat = den.reshape(b, -1).float()
                n_el = flat.shape[1]
                if n_el > 16:
                    sub = flat if n_el <= 2 ** 20 else flat[:, torch.linspace(0, n_el - 1, 2 ** 20).long()]
                    lo = torch.quantile(sub, self.q, dim=1, keepdim=True)
                    hi = torch.quantile(sub, 1 - self.q, dim=1, keepdim=True)
                    den = torch.max(torch.min(flat, hi), lo).reshape(den.shape).to(den.dtype)
            res.append(den)
        return join(res, x, shapes)
