"""
RoSIE: Rotation-based Steering for Instance Editing (arXiv 2612.18495), training-free.

After every transformer block, each target image token's residual update dx_i is split into the
mean over all target tokens and a token deviation d_i = dx_i - mean. Only the deviation is rotated
(its norm is kept), towards or away from a few anchors, then the mean is added back:

    reference repulsion   tokens in instance k   anchor = the reference token's deviation at the same place   kappa = -k_r * sigma
    instruction pull      tokens in instance k   anchor = mean raw residual of instance k's target words       kappa = +k_u
    boundary separation   tokens in instance k   anchor = mean deviation of instance j (j != k)                kappa = -k_g * gamma_kj(i) * sigma   (first steps only)
    background keep       tokens outside masks   anchor = the reference token's deviation at the same place   kappa = +k_b * omega(i) * sigma

    angle for one anchor (Eq. 5):  kappa >= 0: theta = kappa * psi            (psi = angle between d_i and the anchor)
                                   kappa <  0: theta = kappa * max(pi/2 - psi, 0)
    directions are summed in the tangent plane (Eq. 14): v_i = sum theta * e_i(anchor)
    final (Eq. 15): dx_i' = mean + |d_i| (cos a u_i + sin a v_i/|v_i|),  a = min(|v_i|, theta_max)
    gamma_kj(i) = exp(-max(dist(i, region j) - 1, 0) / tau)              (Eq. 11)
    omega(i)    = 1 - exp(-max(dist(i, all regions) - mu, 0) / tau_b)     (Eq. 13)

Paper defaults (FLUX.2 Klein 4B, 4 steps): k_r 0.25, k_u 0.2, k_g 0.9 (steps 0 and 1), k_b 0.35, theta_max 90 deg,
tau 2, mu 1, tau_b 2, every double and single block.

Not specified in the paper, chosen here (exposed or documented):
  * reference deviation = reference token update minus the mean over that reference's tokens; spatial
    correspondence = nearest token after scaling the grids to each other (same size: same position).
  * masks are area-downsampled to the token grid and thresholded at 0.5 (an instance that vanishes keeps its
    strongest token); overlapping masks go to the instance with the larger area value.
  * dist = Euclidean distance in token units (0 inside the region).
  * sigma = the sampler's current sigma (flow models: 1 -> 0).
  * regional text binding (per-instance prompts, Flux-family only): target and reference tokens of region k see
    the global prompt and prompt k; background tokens see the global prompt only; prompt k sees itself and region k;
    the global prompt sees everything; image-to-image attention is unrestricted.
  * with CFG, only the conditional batch entries are steered.

Model support (the paper tests FLUX.2 Klein 4B/9B and LongCat-Image-Edit; the others are ports):
  * FLUX.2 Klein (flux2): all four terms; per-instance prompts with regional binding, or one instruction.
  * Qwen-Image 2.1: all four terms with one instruction (the LongCat recipe: no binding). The causal prefix
    (text + references) is not steered and is unaffected; the native prefix cache is off while hooks are on.
  * Ideogram 4.6: all four terms with one instruction (no binding).
  * FIBO 2: reference, separation and background terms. Its text reaches the image only as Perceiver gist
    tokens and cross-attention, so there are no word rows and no instruction term.
"""

import math
import re

import torch
import torch.nn.functional as F

LOG = "[RoSIE]"
WRAPPER_KEY = "zld_rosie"
CALL_KEY = "zld_rosie_call"
PLAN_TYPE = "ROSIE_PLAN"


# ----------------------------------------------------------------------------- plan

class RosiePlan:
    def __init__(self, masks, rows, mode, segments=None, ctx_len=0, anchor="start", phrases=None):
        self.masks = masks            # [K, H, W] float in image space
        self.rows = rows              # per instance: list of text rows of its target words (may be empty)
        self.mode = mode              # "single" | "regional"
        self.segments = segments      # regional: [(start, end)] rows of [global, instance 1..K]
        self.ctx_len = ctx_len        # rows in the conditioning these rows refer to
        self.anchor = anchor          # "start" or "end" (row = ctx_len_at_runtime - offset)
        self.phrases = phrases or []

    @property
    def count(self):
        return int(self.masks.shape[0])

    def runtime_rows(self, k, ctx_len_rt, left_pad_ok):
        rows = self.rows[k] if k < len(self.rows) else []
        if not rows:
            return []
        if self.anchor == "end":
            out = [ctx_len_rt - r for r in rows]
        else:
            shift = ctx_len_rt - self.ctx_len
            if shift != 0 and not (left_pad_ok and shift > 0):
                return None
            out = [r + max(shift, 0) for r in rows]
        if min(out) < 0 or max(out) >= ctx_len_rt:
            return None
        return out


def _first_diff(a, b, tol=0.05):
    """First row where two causal encodings of a prompt differ by more than tol (relative)."""
    n = min(a.shape[0], b.shape[0])
    if n == 0:
        return None
    a32, b32 = a[:n].float(), b[:n].float()
    rel = (a32 - b32).norm(dim=-1) / (a32.norm(dim=-1) + 1e-6)
    idx = torch.nonzero(rel > tol)
    if idx.numel() == 0:
        return n if a.shape[0] != b.shape[0] else None
    return int(idx[0])


def _encode(clip, text, images=None):
    kw = {}
    if images:
        kw = {"images": images, "keep_vision": False, "prevent_empty_text": True}
    tokens = clip.tokenize(text, **kw)
    out = clip.encode_from_tokens(tokens, return_pooled=True, return_dict=True)
    return out["cond"][0], out


def locate_phrase_rows(clip, text, phrase, images=None):
    """Rows of `phrase` inside the encoding of `text`, found by diffing causal encodings:
    inserting a marker word right before the phrase changes every row from the phrase on; inserting it right
    after the phrase changes every row after it. Works with chat templates and right padding.
    Returns (rows, total_rows, message)."""
    phrase = (phrase or "").strip()
    a, _ = _encode(clip, text, images)
    if not phrase:
        return [], a.shape[0], "no target words"
    m = re.search(re.escape(phrase), text, flags=re.IGNORECASE)
    if m is None:
        return [], a.shape[0], f"'{phrase}' not found in the prompt"
    s, e = m.span()
    b, _ = _encode(clip, text[:s] + "zq " + text[s:], images)
    c, _ = _encode(clip, text[:e] + " zq" + text[e:], images)
    r0, r1 = _first_diff(a, b), _first_diff(a, c)
    if r0 is None:
        return [], a.shape[0], f"could not locate '{phrase}' (the encoder does not look causal)"
    if r1 is None or r1 <= r0:
        r1 = r0 + 1
    return list(range(r0, r1)), a.shape[0], f"'{phrase}' -> rows {r0}..{r1 - 1}"


def build_plan(clip, masks, mode, instruction, target_phrases, global_prompt="", conditioning=None, images=None):
    if masks.ndim == 2:
        masks = masks.unsqueeze(0)
    K = masks.shape[0]
    phrases = [p.strip() for p in (target_phrases or "").splitlines()]
    phrases = (phrases + [""] * K)[:K]
    notes = []
    if mode == "per-instance prompts":
        prompts = [p.strip() for p in (instruction or "").splitlines() if p.strip()]
        if len(prompts) < K:
            raise ValueError(f"{LOG} per-instance prompts: {K} masks but {len(prompts)} prompt lines.")
        prompts = prompts[:K]
        g, gout = _encode(clip, global_prompt or "")
        parts, segments, rows, pos = [g], [(0, g.shape[0])], [], g.shape[0]
        for k, p in enumerate(prompts):
            r, n, msg = locate_phrase_rows(clip, p, phrases[k])
            seg, _ = _encode(clip, p)
            parts.append(seg)
            segments.append((pos, pos + seg.shape[0]))
            rows.append([pos + x for x in r if x < seg.shape[0]])
            notes.append(f"instance {k + 1}: {msg}")
            pos += seg.shape[0]
        ctx = torch.cat(parts, dim=0).unsqueeze(0)
        extra = {k: v for k, v in gout.items() if k not in ("cond", "pooled_output", "attention_mask")}
        extra["pooled_output"] = gout.get("pooled_output")
        cond = [[ctx, extra]]
        plan = RosiePlan(masks.float().cpu(), rows, "regional", segments, ctx.shape[1], "start", phrases)
    else:
        text = instruction or ""
        rows, total = [], None
        for k in range(K):
            r, total, msg = locate_phrase_rows(clip, text, phrases[k], images)
            rows.append(r)
            notes.append(f"instance {k + 1}: {msg}")
        anchor, ctx_len = "start", total
        if conditioning is None:
            c, out = _encode(clip, text, images)
            extra = {k: v for k, v in out.items() if k != "cond"}
            cond = [[c.unsqueeze(0), extra]]
        else:
            cond = conditioning
            n_rt = conditioning[0][0].shape[1]
            if n_rt != total:
                # the conditioning carries rows the probe does not (vision rows, a different template):
                # the prompt and the template tail are at the end, so count from there
                anchor, ctx_len = "end", n_rt
                rows = [[total - x for x in r] for r in rows]
                notes.append(f"conditioning has {n_rt} rows, the text-only probe {total}: rows are counted from the end")
        plan = RosiePlan(masks.float().cpu(), rows, "single", None, ctx_len, anchor, phrases)
    for n in notes:
        print(f"{LOG} {n}")
    return cond, plan, "\n".join(notes)


# ----------------------------------------------------------------------------- geometry

class Geometry:
    """Per token grid: instance id of every token, distances to every region and to their union."""

    def __init__(self, masks, h, w, device):
        K = masks.shape[0]
        m = F.interpolate(masks[:, None].float(), size=(h, w), mode="area")[:, 0]   # [K,h,w]
        on = m > 0.5
        for k in range(K):
            if not bool(on[k].any()):
                on[k].view(-1)[int(torch.argmax(m[k]))] = True
        score = torch.where(on, m, torch.full_like(m, -1.0))
        best = score.max(0)
        inst = torch.where(best.values > -1.0, best.indices, torch.full_like(best.indices, -1)).view(-1)
        self.inst = inst.to(device)                                                   # [N] -1 = background
        ys, xs = torch.meshgrid(torch.arange(h, dtype=torch.float32), torch.arange(w, dtype=torch.float32), indexing="ij")
        coords = torch.stack([ys.reshape(-1), xs.reshape(-1)], -1)                   # [N,2]
        dist = torch.zeros(K, h * w)
        for k in range(K):
            pts = coords[inst.cpu() == k]
            if pts.shape[0] == 0:
                pts = coords[on[k].view(-1).cpu()]
            dk = torch.empty(h * w)
            for c0 in range(0, h * w, 4096):
                dk[c0:c0 + 4096] = torch.cdist(coords[c0:c0 + 4096], pts).min(1).values
            dist[k] = dk
        self.dist = dist.to(device)                                                   # [K,N]
        self.dist_union = dist.min(0).values.to(device)                               # [N]
        self.K, self.h, self.w = K, h, w


def ref_index(h, w, rh, rw, device):
    """Nearest reference token for every target token (grids scaled onto each other)."""
    ys = ((torch.arange(h, device=device, dtype=torch.float32) + 0.5) * rh / h).floor().clamp(max=rh - 1).long()
    xs = ((torch.arange(w, device=device, dtype=torch.float32) + 0.5) * rw / w).floor().clamp(max=rw - 1).long()
    return (ys[:, None] * rw + xs[None, :]).reshape(-1)


# ----------------------------------------------------------------------------- steering math

def _tangent(u, a, kappa):
    """theta * e for one anchor. u [N,D] unit, a [N,D] or [1,D], kappa [N]. Eq. 3-5."""
    an = a / a.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    c = (u * an).sum(-1).clamp(-1.0, 1.0)
    psi = torch.arccos(c)
    e = an - c[:, None] * u
    en = e.norm(dim=-1, keepdim=True)
    e = torch.where(en > 1e-8, e / en.clamp_min(1e-12), torch.zeros_like(e))
    theta = torch.where(kappa >= 0, kappa * psi, kappa * torch.clamp(math.pi / 2 - psi, min=0.0))
    return theta[:, None] * e


def steer_update(dx, terms, theta_max):
    """dx [N,D] residual updates of the target tokens. terms: list of (anchor [N,D]|[1,D], kappa [N]).
    Returns the steered updates (Eq. 15) and the mean applied angle."""
    mean = dx.mean(0, keepdim=True)
    d = dx - mean
    dn = d.norm(dim=-1, keepdim=True)
    u = d / dn.clamp_min(1e-12)
    v = torch.zeros_like(d)
    for a, kappa in terms:
        if a is None:
            continue
        v = v + _tangent(u, a, kappa)
    vn = v.norm(dim=-1, keepdim=True)
    alpha = torch.clamp(vn, max=theta_max)
    vdir = v / vn.clamp_min(1e-12)
    rot = dn * (torch.cos(alpha) * u + torch.sin(alpha) * vdir)
    out = torch.where((vn > 1e-10) & (dn > 1e-12), rot, d)
    return mean + out, float(alpha.mean())


# ----------------------------------------------------------------------------- runtime state

class RosieState:
    def __init__(self, plan, k_r, k_u, k_g, k_b, theta_max_deg, sep_steps, tau, mu, tau_b, sigma_scale, binding, family):
        self.plan = plan
        self.k_r, self.k_u, self.k_g, self.k_b = k_r, k_u, k_g, k_b
        self.theta_max = math.radians(theta_max_deg)
        self.sep_steps, self.tau, self.mu, self.tau_b = sep_steps, tau, mu, tau_b
        self.sigma_scale, self.binding, self.family = sigma_scale, binding, family
        self._geo = {}
        self._warned = set()
        self.stats = {"blocks": 0, "angle": 0.0}

    def warn(self, key, msg):
        if key not in self._warned:
            self._warned.add(key)
            print(f"{LOG} {msg}")

    def geometry(self, h, w, device):
        key = (h, w, str(device))
        if key not in self._geo:
            self._geo[key] = Geometry(self.plan.masks, h, w, device)
        return self._geo[key]


class Call:
    """Layout of one model call. Positions are per stream: 'img' (double-stream image), 'txt' (double-stream
    text) and 'seq' (single stream)."""

    def __init__(self, st, sigma, step, steer_rows, geo, tgt, ref, text_pos, rows):
        self.st, self.sigma, self.step = st, sigma, step
        self.steer_rows = steer_rows     # batch indices to steer
        self.geo = geo
        self.tgt = tgt                   # {"img": start, "seq": start}; N = geo.h * geo.w
        self.ref = ref                   # None or {"img": start, "seq": start, "idx": LongTensor[N], "n": R}
        self.text_pos = text_pos         # {"txt": LongTensor[L] or None, "seq": LongTensor[L] or None}
        self.rows = rows                 # per instance: list of context rows (or [])


def _sigma_and_step(topts):
    sig = topts.get("sigmas")
    if sig is None:
        return None, None
    sigma = float(sig.flatten()[0])
    ss = topts.get("sample_sigmas")
    if ss is None:
        return sigma, None
    ss = ss.flatten().float().cpu()
    return sigma, int(torch.argmin((ss[:-1] - sigma).abs()))


def _steer_batch(cond_or_uncond, B):
    if not cond_or_uncond:
        return list(range(B))
    per = max(B // len(cond_or_uncond), 1)
    out = []
    for i, c in enumerate(cond_or_uncond):
        if c == 0:
            out.extend(range(i * per, (i + 1) * per))
    return [b for b in out if b < B]


def apply_steer(call, x_in, x_out, stream, t_in=None, t_out=None):
    """Steer the target rows of x_out (in place on a copy). stream: 'img' (double) or 'seq' (single).
    For double-stream blocks the text residual comes from t_in/t_out ('txt' stream)."""
    st, geo = call.st, call.geo
    N = geo.h * geo.w
    t0 = call.tgt[stream]
    out = x_out.clone()
    sig = call.sigma if st.sigma_scale else 1.0
    sep_on = call.step is not None and call.step < st.sep_steps
    inst = geo.inst
    for b in call.steer_rows:
        dx = (x_out[b, t0:t0 + N] - x_in[b, t0:t0 + N]).float()
        terms = []
        # reference anchor (repulsion inside, preservation outside)
        if call.ref is not None and call.ref[stream] + call.ref["n"] <= x_out.shape[1]:
            # (reference tokens can be absent from the sequence, e.g. Krea 2 / Flux with the Flux KV Cache node
            # after its first step: the reference term is then skipped)
            r0, R = call.ref[stream], call.ref["n"]
            dr = (x_out[b, r0:r0 + R] - x_in[b, r0:r0 + R]).float()
            dr = dr - dr.mean(0, keepdim=True)
            a_ref = dr[call.ref["idx"]]
            omega = 1.0 - torch.exp(-torch.clamp(geo.dist_union - st.mu, min=0.0) / st.tau_b)
            kap = torch.where(inst >= 0, torch.full_like(omega, -st.k_r * sig), st.k_b * omega * sig)
            terms.append((a_ref, kap))
        # instruction anchor
        if st.k_u != 0:
            if stream == "img":
                tpos, src_in, src_out = call.text_pos.get("txt"), t_in, t_out
            else:
                tpos, src_in, src_out = call.text_pos.get("seq"), x_in, x_out
            if tpos is not None and src_in is not None:
                a_t = torch.zeros_like(dx)
                kap = torch.zeros(N, device=dx.device)
                for k, rows in enumerate(call.rows):
                    if not rows:
                        continue
                    p = tpos[rows]
                    a_k = (src_out[b, p] - src_in[b, p]).float().mean(0)
                    sel = inst == k
                    a_t[sel] = a_k
                    kap[sel] = st.k_u
                if bool((kap != 0).any()):
                    terms.append((a_t, kap))
        # boundary separation
        if sep_on and st.k_g != 0 and geo.K > 1:
            mean = dx.mean(0, keepdim=True)
            dev = dx - mean
            for j in range(geo.K):
                selj = inst == j
                if not bool(selj.any()):
                    continue
                a_j = dev[selj].mean(0, keepdim=True)
                gam = torch.exp(-torch.clamp(geo.dist[j] - 1.0, min=0.0) / st.tau)
                kap = torch.where((inst >= 0) & (inst != j), -st.k_g * gam * sig, torch.zeros_like(gam))
                terms.append((a_j, kap))
        if not terms:
            continue
        new_dx, ang = steer_update(dx, terms, st.theta_max)
        out[b, t0:t0 + N] = (x_in[b, t0:t0 + N].float() + new_dx).to(out.dtype)
        st.stats["blocks"] += 1
        st.stats["angle"] += ang
    return out


# ----------------------------------------------------------------------------- model families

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


def build_call(st, dm, fam, args, kwargs):
    """Returns (Call or None, attention mask to inject or None)."""
    x = args[0]
    if not torch.is_tensor(x) or not (x.ndim == 4 or (fam == "krea2" and x.ndim == 5 and x.shape[2] == 1)):
        return None, None
    to_idx = {"flux": 7, "qwen21": 5, "fibo2": 3, "ideogram4": 4, "krea2": 5}[fam]
    topts = _arg(args, kwargs, to_idx, "transformer_options", {}) or {}
    sigma, step = _sigma_and_step(topts)
    if sigma is None:
        return None, None
    context = _arg(args, kwargs, 2, "context")
    B = x.shape[0]
    steer_rows = _steer_batch(topts.get("cond_or_uncond"), B)
    if not steer_rows:
        return None, None
    plan = st.plan
    ref_key = {"flux": 5, "qwen21": 3, "krea2": 4}.get(fam)
    refs = _arg(args, kwargs, ref_key, "ref_latents") if ref_key is not None else kwargs.get("ref_latents")
    refs = list(refs or [])
    dev = x.device
    L = context.shape[1] if context is not None else 0
    rows = [[] for _ in range(plan.count)]
    text_pos = {"txt": None, "seq": None}
    ref = None
    mask = None

    if fam == "flux":
        if kwargs.get("token_keep") is not None or kwargs.get("view_grid") is not None:
            st.warn("flux_views", "token dropping / view grids are not supported; steering is off for those calls.")
            return None, None
        p = dm.patch_size
        h, w = _grid(x.shape[-2], p), _grid(x.shape[-1], p)
        N = h * w
        geo = st.geometry(h, w, dev)
        tgt = {"img": 0, "seq": L}
        if refs:
            r = refs[0]
            rh, rw = _grid(r.shape[-2], p), _grid(r.shape[-1], p)
            ref = {"img": N, "seq": L + N, "n": rh * rw, "idx": ref_index(h, w, rh, rw, dev)}
        ar = torch.arange(L, device=dev)
        text_pos = {"txt": ar, "seq": ar}
        for k in range(plan.count):
            r_k = plan.runtime_rows(k, L, left_pad_ok=True)
            if r_k is None:
                st.warn("rows", f"the conditioning has {L} text rows, the plan expects {plan.ctx_len}; instruction term off.")
                r_k = []
            rows[k] = r_k
        if plan.mode == "regional" and st.binding and plan.segments:
            mask = _binding_mask(st, plan, geo, L, x, refs, p, kwargs.get("attention_mask"))
    elif fam == "qwen21":
        H, W = x.shape[-2:]
        geo = st.geometry(H, W, dev)
        image_slots = list(_arg(args, kwargs, 4, "image_slots") or [])
        slots = (image_slots + [L] * len(refs))[:len(refs)]
        bounds = [0] + slots + [L]
        length, tpos, starts = 0, torch.empty(L, dtype=torch.long), []
        for (s, e), img in zip(zip(bounds[:-1], bounds[1:]), refs + [x]):
            n = e - s
            if n > 0:
                tpos[s:e] = torch.arange(length, length + n)
                length += n
            starts.append((length, img.shape[-2], img.shape[-1]))
            length += img.shape[-2] * img.shape[-1]
        tgt = {"seq": starts[-1][0]}
        if refs:
            r0, rh, rw = starts[0]
            ref = {"seq": r0, "n": rh * rw, "idx": ref_index(H, W, rh, rw, dev)}
        text_pos = {"txt": None, "seq": tpos.to(dev)}
        for k in range(plan.count):
            r_k = plan.runtime_rows(k, L, left_pad_ok=False)
            if r_k is None:
                st.warn("rows", f"the conditioning has {L} text rows, the plan expects {plan.ctx_len}; instruction term off.")
                r_k = []
            rows[k] = r_k
    elif fam == "fibo2":
        from comfy.ldm.fibo2.model import gist_count
        H, W = x.shape[-2:]
        geo = st.geometry(H, W, dev)
        ng = gist_count(L, dm.max_gist_tokens)
        tgt = {"seq": ng}
        if refs:
            r = refs[0]
            ref = {"seq": ng + H * W, "n": r.shape[-2] * r.shape[-1], "idx": ref_index(H, W, r.shape[-2], r.shape[-1], dev)}
        if st.k_u != 0:
            st.warn("fibo_text", "FIBO 2 reads text through gist tokens and cross-attention: no word rows, so the instruction term is off.")
    elif fam == "krea2":
        # one sequence [text (L rows, 1:1 with the conditioning) | target (h*w patch tokens) | references]
        p = dm.patch
        h, w = _grid(x.shape[-2], p), _grid(x.shape[-1], p)
        N = h * w
        geo = st.geometry(h, w, dev)
        tgt = {"seq": L}
        if refs:
            r = refs[0]
            rh, rw = _grid(r.shape[-2], p), _grid(r.shape[-1], p)
            ref = {"seq": L + N, "n": rh * rw, "idx": ref_index(h, w, rh, rw, dev)}
        text_pos = {"txt": None, "seq": torch.arange(L, device=dev)}
        for k in range(plan.count):
            r_k = plan.runtime_rows(k, L, left_pad_ok=False)
            if r_k is None:
                st.warn("rows", f"the conditioning has {L} text rows, the plan expects {plan.ctx_len}; instruction term off.")
                r_k = []
            rows[k] = r_k
    elif fam == "ideogram4":
        gh, gw = x.shape[-2:]
        geo = st.geometry(gh, gw, dev)
        use_refs = bool(refs) and getattr(dm, "ref_latent_proj", None) is not None
        Lt = L
        if use_refs and context is not None:
            from comfy.ldm.ideogram4.model import ASSISTANT_PROMPT_TOKENS
            Lt = L - ASSISTANT_PROMPT_TOKENS
        n_refs = 0
        if use_refs:
            first = None
            for r in refs:
                rh, rw = (r.shape[-2] + 1) // 2, (r.shape[-1] + 1) // 2
                if first is None:
                    first = (Lt + n_refs, rh, rw)
                n_refs += rh * rw
            ref = {"seq": first[0], "n": first[1] * first[2], "idx": ref_index(gh, gw, first[1], first[2], dev)}
        tgt = {"seq": Lt + n_refs}
        text_pos = {"txt": None, "seq": torch.arange(max(Lt, 0), device=dev)}
        for k in range(plan.count):
            r_k = plan.runtime_rows(k, L, left_pad_ok=False)
            if r_k is not None and r_k and max(r_k) >= Lt:
                r_k = None
            if r_k is None:
                st.warn("rows", f"the conditioning has {L} text rows, the plan expects {plan.ctx_len}; instruction term off.")
                r_k = []
            rows[k] = r_k
    else:
        return None, None
    if ref is None:
        st.warn("noref", "no reference latent in the conditioning: the reference and background terms are off "
                "(connect the source image with ReferenceLatent / the model's edit encode node).")
    return Call(st, sigma, step, steer_rows, geo, tgt, ref, text_pos, rows), mask


def _binding_mask(st, plan, geo, L, x, refs, p, pad_mask):
    """Additive [1,1,S,S] mask for Flux-family joint attention: [text | target | references]."""
    dev = x.device
    if plan.segments[-1][1] != L:
        st.warn("bind_len", f"regional binding off: the conditioning has {L} rows, the plan built {plan.segments[-1][1]}.")
        return None
    seg = torch.zeros(L, dtype=torch.long, device=dev)
    for s, (a, b) in enumerate(plan.segments):
        seg[a:b] = s
    img_region = [geo.inst]
    for r in refs:
        rh, rw = _grid(r.shape[-2], p), _grid(r.shape[-1], p)
        # reference tokens follow the region at the same place (grids scaled onto each other)
        idx = ref_index(rh, rw, geo.h, geo.w, dev)
        img_region.append(geo.inst[idx])
    region = torch.cat(img_region)                         # [I]
    I = region.shape[0]
    reg_seg = region + 1                                    # instance k -> segment k+1, background -> 0
    allow_it = (seg[None, :] == 0) | (seg[None, :] == reg_seg[:, None])          # image q -> text k   [I,L]
    allow_tt = seg[:, None] == seg[None, :]                                       # text -> text        [L,L]
    allow_tt |= (seg[:, None] == 0) & (seg[None, :] == 0)
    allow_ti = allow_it.t().clone()                                               # text q -> image k   [L,I]
    allow_ti[seg == 0] = True
    allow = torch.ones(L + I, L + I, dtype=torch.bool, device=dev)
    allow[:L, :L] = allow_tt
    allow[:L, L:] = allow_ti
    allow[L:, :L] = allow_it
    if pad_mask is not None and torch.is_tensor(pad_mask) and pad_mask.ndim == 2 and pad_mask.shape[-1] == L:
        keep = pad_mask[0].bool().to(dev)
        allow[:, :L] &= keep[None, :]
        allow[torch.arange(L, device=dev), torch.arange(L, device=dev)] = True
    m = torch.zeros(L + I, L + I, dtype=x.dtype, device=dev)
    m.masked_fill_(~allow, torch.finfo(x.dtype).min / 2)
    return m[None, None]


# ----------------------------------------------------------------------------- hooks

def make_wrapper(st):
    def wrapper(executor, *args, **kwargs):
        dm = getattr(executor, "class_obj", None)
        fam = detect_family(dm) if dm is not None else None
        if fam is None:
            return executor(*args, **kwargs)
        args = list(args)
        to_idx = {"flux": 7, "qwen21": 5, "fibo2": 3, "ideogram4": 4, "krea2": 5}[fam]
        try:
            call, mask = build_call(st, dm, fam, args, kwargs)
        except Exception as e:  # never break sampling
            st.warn("layout", f"layout failed ({type(e).__name__}: {e}); steering off for this call.")
            call, mask = None, None
        if call is None:
            return executor(*args, **kwargs)
        topts = dict(_arg(args, kwargs, to_idx, "transformer_options", {}) or {})
        topts[CALL_KEY] = call
        if "transformer_options" in kwargs or len(args) <= to_idx:
            kwargs["transformer_options"] = topts
        else:
            args[to_idx] = topts
        if mask is not None:
            kwargs["attention_mask"] = mask
        return executor(*args, **kwargs)
    return wrapper


def make_replace(kind, prev=None):
    def replace(args, extra):
        call = (args.get("transformer_options") or {}).get(CALL_KEY)
        img_in = args["img"].clone() if call is not None else None
        txt_in = args["txt"].clone() if call is not None and "txt" in args else None
        out = prev(args, extra) if prev is not None else extra["original_block"](args)
        if call is None:
            return out
        out = dict(out)
        if kind == "double_block" and "txt" in args:
            out["img"] = apply_steer(call, img_in, out["img"], "img", txt_in, out["txt"])
        else:
            out["img"] = apply_steer(call, img_in, out["img"], "seq")
        return out
    return replace


def make_object_forward(mod):
    cls_forward = type(mod).forward

    def forward(x, *a, **k):
        topts = k.get("transformer_options")
        if topts is None and len(a) >= 4:
            topts = a[3]
        call = (topts or {}).get(CALL_KEY)
        if call is None:
            return cls_forward(mod, x, *a, **k)
        x_in = x.clone()
        out = cls_forward(mod, x, *a, **k)
        return apply_steer(call, x_in, out, "seq")
    return forward


def patch_model(model, plan, k_r=0.25, k_u=0.2, k_g=0.9, k_b=0.35, theta_max_deg=90.0, sep_steps=2,
                tau=2.0, mu=1.0, tau_b=2.0, sigma_scale=True, binding=True):
    import comfy.patcher_extension
    m = model.clone()
    dm = m.model.diffusion_model
    fam = detect_family(dm)
    if fam is None:
        print(f"{LOG} {type(dm).__name__} is not supported (FLUX.2 Klein, Qwen-Image 2.1, Ideogram 4.6, FIBO 2, Krea 2); model returned unchanged.")
        return model
    st = RosieState(plan, k_r, k_u, k_g, k_b, theta_max_deg, sep_steps, tau, mu, tau_b, sigma_scale, binding, fam)
    if plan.mode == "regional" and fam != "flux":
        print(f"{LOG} per-instance prompts with regional binding are Flux-family only; on {fam} use one instruction.")
    existing = m.model_options.get("transformer_options", {}).get("patches_replace", {}).get("dit", {})
    if fam == "flux":
        for i in range(len(dm.double_blocks)):
            m.set_model_patch_replace(make_replace("double_block", existing.get(("double_block", i))), "dit", "double_block", i)
        for i in range(len(dm.single_blocks)):
            m.set_model_patch_replace(make_replace("single_block", existing.get(("single_block", i))), "dit", "single_block", i)
    elif fam in ("qwen21", "fibo2"):
        blocks = dm.transformer_blocks if fam == "qwen21" else dm.layers
        for i in range(len(blocks)):
            m.set_model_patch_replace(make_replace("single_block", existing.get(("single_block", i))), "dit", "single_block", i)
    elif fam == "ideogram4":
        for i, layer in enumerate(dm.layers):
            m.add_object_patch(f"diffusion_model.layers.{i}.forward", make_object_forward(layer))
    elif fam == "krea2":
        # Krea 2's blocks have no patches_replace hook; wrap each block's forward (x is the joint sequence)
        for i, blk in enumerate(dm.blocks):
            m.add_object_patch(f"diffusion_model.blocks.{i}.forward", make_object_forward(blk))
    m.remove_wrappers_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, WRAPPER_KEY)
    m.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, WRAPPER_KEY, make_wrapper(st))
    m.zld_rosie_state = st
    print(f"{LOG} {fam}: {plan.count} instance(s), mode {plan.mode}.")
    return m
