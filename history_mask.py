# History Attention Profile / Mask: the training-free half of SPAD (arXiv/ICLR 2027, refkxh/SPAD, Apache-2.0)
# brought to MiniMax H3 clip continuation.
#
# SPAD ("Static Pruning and Adaptive Denoising") found that in few-step autoregressive video DiTs a stable set of
# layers gives almost no attention to earlier frames ("weak-temporal layers"). It measures, per layer, the share of
# attention that sampled current-block queries put on keys outside their own block (utils/analysis.py:
# compute_cross_frame_attention_ratio_kvcache, 64 evenly spaced queries, heads averaged), picks the weakest layers
# and gives them a fixed "own block only" mask (restricted_window = 1; Wan 2.1 1.3B default layers
# [1, 2, 3, 5, 8, 12, 20, 21, 27, 28]). Their model is then TRAINED under that mask (all three stages). The other half
# (a confidence head that picks the number of denoising passes per block) is trained only and is not ported.
#
# Mapping to H3 in this pack: there is no KV cache; continuation and in-betweening put the earlier frames into the
# same packed sequence, either as condition segments ("cond" / "cond_audio": keyframes, Draft the Gap, LoopHR,
# window anchors) or as clean prefix rows of the target video (denoise mask 0, Drift-Control style). Those rows are
# the "history". The profile measures each block's attention mass from generated rows onto history rows; the mask
# stops generated rows from reading history rows in the chosen blocks (history rows themselves still read
# everything, text / audio / reference rows are untouched unless include_refs). Implemented without an attention
# mask: the generated rows attend to the non-history keys through the normal attention backend (exact, no bias).
#
# keep_recent_frames: SPAD's code also has a wider window (restricted_window = W: the current block plus the W - 1
# blocks before it; all its released configs use 1). Here: clean frames within K latent frames before a generated
# frame stay visible in the masked blocks, so the join keeps its motion while older frames are hidden. Not in the paper
# as an inference-time option; a softer choice for a model that was not trained under the mask.
#
# Caveat (stated in the README too): H3 was not trained with this mask, unlike SPAD's student. Use the profile to
# pick blocks whose mass is near zero, and compare against the unmasked run.

import json
import logging
import math
import os

import torch

from . import runlog

TAG = "[HistoryMask]"
SUB = "zld_history"
KEY = "_zld_hist_rows"
SAMPLE_Q = 64


def _out_dir():
    try:
        import folder_paths
        base = folder_paths.get_output_directory()
    except Exception:
        base = "output"
    d = os.path.join(base, SUB)
    os.makedirs(d, exist_ok=True)
    return d


def profile_path(name):
    return os.path.join(_out_dir(), runlog.safe_tag(name or "default") + ".json")


def list_profiles():
    try:
        return sorted(f[:-5] for f in os.listdir(_out_dir()) if f.endswith(".json"))
    except Exception:
        return []


def history_rows(layout, denoise_mask, include_refs=False, known_below=1e-3, keep_recent=0):
    """Returns (history_idx, reader_idx, kept_idx) as LongTensors over the packed sequence, or None if there is no
    history to hide. kept_idx: clean frames at most keep_recent latent frames before a generated frame; they stay
    visible (SPAD's restricted window of W = keep_recent + 1 blocks) but, being history, read everything."""
    hist, kept = [], []
    for a, b, kind in layout.segments:
        if kind in ("cond", "cond_audio") or (include_refs and kind in ("ref_img", "ref_audio")):
            hist.append(torch.arange(a, b))
    a, b, kind = layout.segments[-1]
    if kind == "video" and torch.is_tensor(denoise_mask) and denoise_mask.ndim == 5:
        _, lt, lh, lw, _ = layout.signature
        m = denoise_mask[0, 0].float().cpu()
        if m.shape[0] == lt:
            m = torch.nn.functional.pad(m, (0, lw - m.shape[-1], 0, lh - m.shape[-2]), mode="replicate")
            vals = m.reshape(lt, lh // 2, 2, lw // 2, 2).amax(dim=(2, 4)).reshape(-1)
            if vals.numel() == b - a:
                isk = vals <= known_below
                if keep_recent > 0:
                    per = isk.reshape(lt, -1)
                    gen = [f for f in range(lt) if not bool(per[f].all())]
                    for f in range(lt):
                        if any(0 < g - f <= keep_recent for g in gen):
                            kept.append(torch.nonzero(per[f]).flatten() + f * per.shape[1] + a)
                            per[f] = False
                known = torch.nonzero(isk).flatten()
                if known.numel():
                    hist.append(known + a)
    if not hist:
        return None
    h = torch.cat(hist).unique()
    isr = torch.ones(layout.seq_len, dtype=torch.bool)
    isr[h] = False
    kp = torch.cat(kept) if kept else torch.empty(0, dtype=torch.long)
    isr[kp] = False
    if not bool(isr.any()):
        return None
    return h, torch.nonzero(isr).flatten(), kp


def _qkv_seq_dim(q, skip_reshape):
    return 2 if skip_reshape else 1


def _capture(executor, x, timestep, context, transformer_options, *args, **kwargs):
    opts = dict(transformer_options)
    opts["_zld_hist_mask"] = kwargs.get("denoise_mask")
    return executor(x, timestep, context, opts, *args, **kwargs)


def _block_route(include_refs, keep_recent=0):
    def route(args, extra):
        opts = args["transformer_options"]
        if opts.get("block_index", 0) == 0 or KEY not in opts or opts[KEY][0] is not args["layout"]:
            r = history_rows(args["layout"], opts.get("_zld_hist_mask"), include_refs, keep_recent=keep_recent)
            dev = args["img"].device
            opts[KEY] = (args["layout"], None if r is None else tuple(t.to(dev) for t in r))
        return extra["original_block"](args)
    return route


class ProfileState:
    def __init__(self, n):
        self.n = n
        self.reset()

    def reset(self):
        self.mass = [0.0] * self.n
        self.count = [0] * self.n
        self.calls = 0


def patch_profile(model, name, include_refs=False, log_tag=""):
    import comfy.patcher_extension as pe
    net = model.get_model_object("diffusion_model")
    n = len(net.blocks)
    st = ProfileState(n)
    m = model.clone()
    prev_override = m.model_options.get("transformer_options", {}).get("optimized_attention_override")

    def override(func, q, k, v, *args, **kwargs):
        opts = kwargs.get("transformer_options") or {}
        rows = opts.get(KEY)
        i = opts.get("block_index")
        if rows is not None and rows[1] is not None and i is not None and q.shape[0] == 1:
            hist, read = rows[1][:2]
            dim = _qkv_seq_dim(q, kwargs.get("skip_reshape", False))
            S = q.shape[dim]
            if S == k.shape[dim] and int(hist.max()) < S:
                with torch.no_grad():
                    sel = read[torch.linspace(0, read.numel() - 1, min(SAMPLE_Q, read.numel())).long().to(read.device)]
                    if dim == 2:
                        qs, kk = q[0].index_select(1, sel).float(), k[0].float()           # [H, s, D], [H, S, D]
                    else:
                        heads = args[0] if args else kwargs.get("heads", 1)
                        qs = q[0].index_select(0, sel).float().view(len(sel), heads, -1).transpose(0, 1)
                        kk = k[0].float().view(S, heads, -1).transpose(0, 1)
                    p = torch.softmax(qs @ kk.transpose(-1, -2) / math.sqrt(qs.shape[-1]), dim=-1)
                    mass = float(p.index_select(-1, hist).sum(-1).mean())
                st.mass[i] += mass
                st.count[i] += 1
        if prev_override is not None:
            return prev_override(func, q, k, v, *args, **kwargs)
        return func(q, k, v, *args, **kwargs)

    m.model_options = dict(m.model_options)
    m.model_options["transformer_options"] = dict(m.model_options.get("transformer_options", {}))
    m.model_options["transformer_options"]["optimized_attention_override"] = override
    route = _block_route(include_refs)
    existing = m.model_options["transformer_options"].get("patches_replace", {}).get("dit", {})
    if ("double_block", 0) in existing:
        logging.warning(f"{TAG} block 0 already has a patch; the profile chains in front of it")
        prev0 = existing[("double_block", 0)]
        r0 = route
        route = lambda args, extra: (r0(args, {"original_block": lambda a: prev0(a, extra)}))
    m.set_model_patch_replace(route, "dit", "double_block", 0)
    m.add_wrapper_with_key(pe.WrappersMP.DIFFUSION_MODEL, "zld_hist_mask", _capture)

    def on_end():
        rows = [(i, st.mass[i] / st.count[i]) for i in range(n) if st.count[i]]
        if not rows:
            print(f"{TAG} profile: no history rows seen (no condition frames and no clean prefix). Nothing written.")
            return
        data = {"schema": 1, "model": type(net).__name__, "blocks": n, "include_refs": include_refs,
                "history_mass": {str(i): round(v, 6) for i, v in rows},
                "weakest_first": [i for i, _ in sorted(rows, key=lambda r: r[1])]}
        p = profile_path(name)
        with open(p, "w") as f:
            json.dump(data, f, indent=1)
        top = ", ".join(f"{i}:{v:.4f}" for i, v in sorted(rows, key=lambda r: r[1])[:10])
        head = f"{TAG} profile '{runlog.safe_tag(name)}' written ({len(rows)} blocks). Weakest blocks (mass on history): {top}"
        print(head)
        runlog.emit(log_tag, "HistoryAttentionProfile", head, metrics={"blocks": len(rows)},
                    settings={"name": name, "include_refs": include_refs}, history_mass=data["history_mass"])
        st.reset()

    runlog.attach_flush(m, "zld_hist_profile", on_start=st.reset, on_end=on_end)
    return m


def parse_layers(text, n):
    out = set()
    for part in (text or "").replace(";", ",").split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.update(range(int(a), int(b) + 1))
        else:
            out.add(int(part))
    return sorted(i for i in out if 0 <= i < n)


def choose_layers(n, profile=None, count=0, max_mass=1.0, layers_text=""):
    if layers_text.strip():
        return parse_layers(layers_text, n)
    if not profile:
        return []
    p = profile_path(profile)
    if not os.path.isfile(p):
        raise ValueError(f"{TAG} no profile named '{profile}' in output/{SUB}/ (run History Attention Profile first)")
    with open(p) as f:
        data = json.load(f)
    if int(data.get("blocks", n)) != n:
        raise ValueError(f"{TAG} profile '{profile}' was made for a {data.get('blocks')}-block model, this one has {n}")
    mass = {int(k): float(v) for k, v in data["history_mass"].items()}
    order = [i for i in data["weakest_first"] if mass.get(i, 1.0) <= max_mass]
    return sorted(order[:count] if count > 0 else order)


class MaskState:
    def __init__(self):
        self.reset()

    def reset(self):
        self.calls = 0
        self.saved = 0.0
        self.total = 0.0


def patch_mask(model, layers, include_refs=False, log_tag="", keep_recent_frames=0):
    import comfy.patcher_extension as pe
    net = model.get_model_object("diffusion_model")
    n = len(net.blocks)
    layers = set(layers)
    if not layers:
        return model
    st = MaskState()
    m = model.clone()
    prev_override = m.model_options.get("transformer_options", {}).get("optimized_attention_override")

    def call(func, q, k, v, *args, **kwargs):
        if prev_override is not None:
            return prev_override(func, q, k, v, *args, **kwargs)
        return func(q, k, v, *args, **kwargs)

    def override(func, q, k, v, *args, **kwargs):
        opts = kwargs.get("transformer_options") or {}
        rows = opts.get(KEY)
        i = opts.get("block_index")
        if i not in layers or rows is None or rows[1] is None or q.shape[0] != 1:
            return call(func, q, k, v, *args, **kwargs)
        hist, read, kept = rows[1]
        dim = _qkv_seq_dim(q, kwargs.get("skip_reshape", False))
        S = q.shape[dim]
        if S != k.shape[dim] or int(hist.max()) >= S:
            return call(func, q, k, v, *args, **kwargs)
        # readers see everything except hidden history; history rows (hidden or kept) see everything
        vis = torch.cat([read, kept]).sort().values if kept.numel() else read
        past = torch.cat([hist, kept]).sort().values if kept.numel() else hist
        part_r = call(func, q.index_select(dim, read), k.index_select(dim, vis), v.index_select(dim, vis), *args, **kwargs)
        part_h = call(func, q.index_select(dim, past), k, v, *args, **kwargs)
        # outputs come back as [B, s, H*D] (skip_output_reshape False) -> rows on dim 1
        odim = 1 if part_r.ndim == 3 else dim
        shape = list(part_r.shape)
        shape[odim] = S
        out = part_r.new_empty(shape)
        out.index_copy_(odim, read, part_r)
        out.index_copy_(odim, past, part_h)
        st.calls += 1
        st.saved += float(read.numel() * hist.numel())
        st.total += float(S * S)
        return out

    m.model_options = dict(m.model_options)
    m.model_options["transformer_options"] = dict(m.model_options.get("transformer_options", {}))
    m.model_options["transformer_options"]["optimized_attention_override"] = override
    existing = m.model_options["transformer_options"].get("patches_replace", {}).get("dit", {})
    route = _block_route(include_refs, int(keep_recent_frames))
    if ("double_block", 0) in existing:
        prev0 = existing[("double_block", 0)]
        r0 = route
        route = lambda args, extra: r0(args, {"original_block": lambda a: prev0(a, extra)})
    m.set_model_patch_replace(route, "dit", "double_block", 0)
    m.add_wrapper_with_key(pe.WrappersMP.DIFFUSION_MODEL, "zld_hist_mask", _capture)
    lay = sorted(layers)

    def on_end():
        frac = st.saved / st.total if st.total else 0.0
        head = (f"{TAG} {len(lay)} blocks masked {lay}; {st.calls} attention calls split; "
                f"{frac:.1%} of the attention pairs in those blocks skipped")
        print(head)
        runlog.emit(log_tag, "HistoryAttentionMask", head, metrics={"calls": st.calls, "pair_fraction_skipped": frac},
                    settings={"layers": lay, "include_refs": include_refs,
                                                             "keep_recent_frames": int(keep_recent_frames)})
        st.reset()

    runlog.attach_flush(m, "zld_hist_mask_run", on_start=st.reset, on_end=on_end)
    return m
