"""Similarity-guided inpainting (SimDPS: "Similarity-Guided Diffusion Posterior Sampling", ISMIR 2026, Zenodo 25466492;
no code released, written from the paper).

1. Search. The surroundings of the gap are compared with every other place of the same recording (and of an optional
   extra source): weighted squared distance, the weights ramping from 1 at the gap's edge to 0 at the end of the
   context. Places that overlap the gap are out.
2. Guide. Diffusion posterior sampling in the variance-exploding form (X = x / (1 - s), tau = s / (1 - s) on flow
   models). The clean estimate moves by  -omega * tau * sqrt(N C) * g  for each of two losses, g being the loss's
   unit gradient taken THROUGH the model:
     L_Y  squared error on the known part                                   (omega 0.5)
     L_X  one match: squared error to the match inside the gap              (omega 0.3)
          several: softmax(1 / (1 + J)) weighted squared error of the low-passed magnitude spectra, only while
          tau >= 0.5                                                        (omega 0.1, 15 matches, cut-off 1.6 Hz at 25 Hz)
   Second-order stochastic sampler of EDM, S_churn 10, tau_max 20, 100 steps in the paper.

Added here: any latent (the search runs along the axes in which the mask changes: time for a gap in audio or video,
height and width for a hole in a picture); a mode without gradients (the match pulls the clean estimate directly, the
known part is held by ComfyUI's own masking); `limit`, which keeps a correction from being larger than the mismatch it
corrects, needed for schedules much shorter than 100 steps. Models that give known tokens their own clean timestep
(MiniMax H3, LTX-2) always hold the known part, so there only L_X acts.
"""

import math

import torch
import torch.nn.functional as F

LOG = "[ZLD][SimilarityInpaint]"
TAU_MAX = 20.0


def gap_of(mask):
    """Mask [B, C or 1, *S] or [*S] (1 = regenerate) -> bool [*S]."""
    while mask.ndim > 1 and mask.shape[0] == 1:
        mask = mask[0]
    return mask > 0.5


def search_axes(gap):
    """Axes along which the gap is not constant."""
    return [d for d in range(gap.ndim) if gap.shape[d] > 1 and bool((gap != gap.select(d, 0).unsqueeze(d)).any())]


def _ramp(gap, axes, context):
    """1 next to the gap, falling to 0 at `context` cells away; 0 inside it."""
    w = torch.zeros(gap.shape, dtype=torch.float64, device=gap.device)
    grown = gap.clone()
    for d in range(1, context + 1):
        new = grown.clone()
        for a in axes:
            n = grown.shape[a]
            for src, dst in (((0, n - 1), (1, n)), ((1, n), (0, n - 1))):
                new.narrow(a, dst[0], dst[1] - dst[0]).logical_or_(grown.narrow(a, src[0], src[1] - src[0]))
        w[new & ~grown] = 1 - (d - 1) / context
        grown = new
    return w


def _corr(A, B, dims):
    """sum_x A(x) B(x + t) for all t >= 0 where the window fits (dims are the trailing axes)."""
    size = [a + b for a, b in zip(A.shape[-len(dims):], B.shape[-len(dims):])]
    ax = tuple(range(-len(dims), 0))
    out = torch.fft.irfftn(torch.fft.rfftn(A, s=size, dim=ax).conj() * torch.fft.rfftn(B, s=size, dim=ax), s=size, dim=ax)
    for d, (a, b) in enumerate(zip(A.shape[-len(dims):], B.shape[-len(dims):])):
        out = out.narrow(d - len(dims), 0, b - a + 1)
    return out


def find_matches(y, gap, k=15, context=25, sources=()):
    """y [C, *S] -> [(cost, filled y)] best first. sources: more latents with y's channels."""
    axes = search_axes(gap)
    if not axes:
        raise ValueError("Similarity inpainting needs a mask with a gap and something known around it.")
    rest = [d for d in range(gap.ndim) if d not in axes]
    perm = rest + axes
    ny = len(axes)

    def lay(t, lead):            # -> [channels x rest, *axes]
        t = t.permute(*range(lead), *[d + lead for d in perm])
        return t.reshape(-1, *t.shape[-ny:]).double()

    context = max(1, int(context))
    w = _ramp(gap, axes, context)
    use = gap | (w > 0)
    lo, hi = [], []
    for a in axes:
        i = torch.nonzero(use.movedim(a, 0).reshape(gap.shape[a], -1).any(1))[:, 0]
        lo.append(int(i[0]))
        hi.append(int(i[-1]) + 1)
    win = (slice(None), *[slice(a, b) for a, b in zip(lo, hi)])
    C = y.shape[0]
    Y = lay(y, 1)[win]
    W1 = lay(w, 0)[win]
    U1 = lay(use, 0)[win]
    W = W1.repeat(C, *[1] * ny)
    found = []
    for si, src in enumerate([y, *sources]):
        if si and ([src.shape[0]] + [src.shape[d + 1] for d in rest] != [C] + [gap.shape[d] for d in rest] or src.ndim != y.ndim):
            print(f"{LOG} an extra source has another shape {tuple(src.shape)}; it is left out.")
            continue
        S = lay(src, 1)
        if any(b < a for a, b in zip(Y.shape[1:], S.shape[1:])):
            continue
        S = S.to(Y.device)
        J = ((W * Y * Y).sum() - 2 * _corr(W * Y, S, axes).sum(0) + _corr(W, S * S, axes).sum(0)).clamp_min(0)
        if si == 0:
            bad = _corr(U1, lay(gap, 0), axes).sum(0)
            J = torch.where(bad > 0.5, torch.full_like(J, float("inf")), J)
        v, i = J.flatten().topk(min(k, J.numel()), largest=False)
        found += [(float(a), si, int(b), S, J.shape) for a, b in zip(v, i) if math.isfinite(float(a))]
    found.sort(key=lambda t: t[0])
    out = []
    G = lay(gap, 0)[win].bool().repeat(C, *[1] * ny)
    inv = [0] + [perm.index(d) + 1 for d in range(gap.ndim)]
    full_shape = [C] + [gap.shape[d] for d in perm]
    for cost, si, flat, S, shape in found[:k]:
        off = [int(v) for v in torch.unravel_index(torch.tensor(flat), shape)]
        patch = S[(slice(None), *[slice(o, o + n) for o, n in zip(off, Y.shape[1:])])]
        full = lay(y, 1).clone()
        full[win] = torch.where(G, patch, full[win])
        out.append((cost, full.reshape(full_shape).permute(*inv).to(y), si, [o - a for o, a in zip(off, lo)]))
    return out


def _low_spectrum(x, axes, cutoff):
    """Magnitude spectrum along `axes`, everything above `cutoff` (cycles per cell) removed."""
    f = torch.fft.fftn(x.float(), dim=axes, norm="ortho")
    r2 = torch.zeros([1] * x.ndim, device=x.device)
    for a in axes:
        s = [1] * x.ndim
        s[a] = x.shape[a]
        r2 = r2 + torch.fft.fftfreq(x.shape[a], device=x.device).reshape(s) ** 2
    return torch.sqrt(f.real ** 2 + f.imag ** 2 + 1e-12) * (r2 <= cutoff * cutoff)


class _Part:
    """One latent (video, audio or picture) with its gap and matches."""

    def __init__(self, y, mask, k, context, cutoff, sources):
        B = y.shape[0]
        self.y, self.cutoff = y, cutoff
        gap = gap_of(mask[:1].amax(1, keepdim=True) if mask.ndim == y.ndim else mask).to(y.device)
        if gap.shape != y.shape[2:]:
            gap = gap.expand(y.shape[2:])
        self.m = gap.float()[None, None]
        self.axes = [a + 2 for a in search_axes(gap)]
        per = [find_matches(y[b], gap, k, context, [s[min(b, s.shape[0] - 1)] for s in sources]) for b in range(B)]
        n = min(len(p) for p in per)
        self.info = per[0]
        self.found = [torch.stack([per[b][i][1] for b in range(B)]) for i in range(n)]
        if n:
            s = torch.tensor([[1 / (1 + p[i][0]) for i in range(n)] for p in per])
            self.w = torch.softmax(s, 1).to(y)
        if n > 1:
            self.spec = [_low_spectrum(self.m * f, self.axes, cutoff) for f in self.found]

    def known(self, x0):
        return ((1 - self.m) * (x0 - self.y)).square().flatten(1).sum(1)

    def match(self, x0):
        if len(self.found) == 1:
            return (self.m * (x0 - self.found[0])).square().flatten(1).sum(1)
        s = _low_spectrum(self.m * x0, self.axes, self.cutoff)
        return sum(self.w[:, i] * (s - t).square().flatten(1).sum(1) for i, t in enumerate(self.spec))


def _shift(loss, grad, omega, tau, limit):
    """-omega * tau * sqrt(N C) * unit gradient, per batch entry."""
    g = grad.float().flatten(1)
    norm = g.norm(dim=1)
    size = omega * tau * math.sqrt(g.shape[1]) * torch.ones_like(norm)
    if limit:
        size = torch.minimum(size, loss.detach().float().clamp_min(0).sqrt())
    k = torch.where(norm > 1e-12, size / norm.clamp_min(1e-12), torch.zeros_like(norm))
    return -(g * k[:, None]).reshape(grad.shape)


def make_sampler(matches=15, match_weight=0.1, known_weight=0.5, until=1 / 3, context=25, cutoff=0.064, through_model=True,
                 second_order=True, churn=10.0, limit=True, sources=None):
    import comfy.model_management
    import comfy.model_sampling
    import comfy.samplers
    from .guidance_utils import join, split
    from .reseed import _Unfreeze

    def sample(model, x, sigmas, extra_args=None, callback=None, disable=None):
        extra = dict(extra_args or {})
        mask = extra.get("denoise_mask")
        if mask is None:
            raise ValueError("Similarity-Guided Inpaint needs a mask on the latent: use Set Latent Noise Mask (white = the gap).")
        base = model.inner_model.inner_model
        shapes = getattr(base, "latent_shapes", None)
        flow = isinstance(base.model_sampling, comfy.model_sampling.CONST)
        ys, ms = split(model.latent_image, shapes), split(mask, shapes)
        src = []
        if sources is not None:
            s = sources["samples"]
            src = [t.to(x.device, torch.float32) for t in (s.unbind() if getattr(s, "is_nested", False) else [s])]
            if len(src) == 1 and len(ys) == 1:
                src = [base.process_latent_in(src[0])]
            elif len(src) == len(ys):
                from comfy.utils import pack_latents
                src = split(base.process_latent_in(pack_latents(src)[0]), shapes)
        parts = {}
        for k, (y, m) in enumerate(zip(ys, ms)):
            g = gap_of(m[:1].amax(1, keepdim=True))
            if not bool(g.any()) or bool(g.all()):
                continue
            mine = [s for s in src if s.ndim == y.ndim and s.shape[1] == y.shape[1]]
            p = parts[k] = _Part(y.float(), m, matches, context, cutoff, mine)
            if p.found:
                c, _, si, off = p.info[0]
                print(f"{LOG} part {k}: {len(p.found)} matches; best at offset {off} of the {'extra source' if si else 'same latent'}, cost {c:.4g}")
            else:
                print(f"{LOG} part {k}: no other place is long enough to match; inpainting without a match.")
        if not parts:
            raise ValueError("Similarity-Guided Inpaint: the mask leaves nothing known, or has no gap.")
        own_time = any("denoise_mask" in (c.get("model_conds") or {}) for cs in getattr(model.inner_model, "conds", {}).values() for c in (cs or []))
        deep = [through_model]
        holds = [own_time or not through_model]
        ones = x.new_ones([x.shape[0]])
        several = {k: len(p.found) > 1 for k, p in parts.items()}
        calls = [0, 0]

        def clean(X, tau):
            s = tau / (1 + tau) if flow else tau
            inp = X / (1 + tau) if flow else X
            level = tau / (1 + tau)
            hold = holds[0]
            call = dict(extra, denoise_mask=mask if hold else None)

            def losses(x0):
                out = []
                for k, t in enumerate(split(x0, shapes)):
                    p = parts.get(k)
                    if p is None:
                        continue
                    if not hold and known_weight > 0:
                        out.append((p.known(t.float()), known_weight))
                    if p.found and match_weight > 0 and (not several[k] or level >= until - 1e-6):
                        out.append((p.match(t.float()), match_weight))
                return out
            calls[0] += 1
            if not deep[0]:
                with torch.no_grad():
                    x0 = model(inp, s * ones, **call)
                with torch.inference_mode(False), torch.enable_grad(), _Unfreeze():
                    leaf = x0.detach().clone().requires_grad_(True)
                    ls = losses(leaf)
                    gs = [(l.detach(), torch.autograd.grad(l.sum(), leaf, retain_graph=True)[0], w) for l, w in ls]
            else:
                before = comfy.model_management.in_training
                try:
                    comfy.model_management.in_training = True
                    with torch.inference_mode(False), torch.enable_grad(), _Unfreeze():
                        leaf = inp.detach().clone().requires_grad_(True)
                        x0 = model(leaf, s * ones, **call)
                        ls = losses(x0)
                        gs = [(l.detach(), torch.autograd.grad(l.sum(), leaf, retain_graph=i + 1 < len(ls))[0], w)
                              for i, (l, w) in enumerate(ls)]
                except RuntimeError as e:
                    if calls[0] > 1 or not any(t in str(e) for t in ("inplace operation", "support automatic differentiation")):
                        raise
                    print(f"{LOG} ComfyUI's code for this model cannot be differentiated; using the fast mode instead.")
                    deep[0], holds[0] = False, True
                finally:
                    comfy.model_management.in_training = before
                if not deep[0]:
                    return clean(X, tau)
            x0 = x0.detach()
            for l, g, w in gs:
                calls[1] += 1
                x0 = x0 + _shift(l, torch.nan_to_num(g), w, tau, limit).to(x0)
            return x0

        sig = [float(v) for v in sigmas]
        taus = [min(TAU_MAX, v / max(1 - v, 1e-6)) if flow else v for v in sig]
        n = len(taus) - 1
        gen = torch.Generator().manual_seed(int(extra.get("seed") or 0) + 1)
        with torch.no_grad():
            X = x * (taus[0] / (sig[0] if sig[0] > 0 else 1)) if flow else x.clone()
            for i in range(n):
                t, t1 = taus[i], taus[i + 1]
                th = t * (1 + min(churn / n, math.sqrt(2) - 1)) if t1 > 0 else t
                if th > t:
                    X = X + math.sqrt(th * th - t * t) * torch.randn(X.shape, generator=gen, dtype=torch.float32).to(X)
                x0 = clean(X, th)
                if callback is not None:
                    callback({"x": X, "i": i, "sigma": sigmas[i], "sigma_hat": sigmas[i], "denoised": x0})
                if t1 <= 0:
                    X = x0
                    break
                d = (X - x0) / th
                nxt = X + (t1 - th) * d
                if second_order:
                    d2 = (nxt - clean(nxt, t1)) / t1
                    nxt = X + (t1 - th) * (d + d2) / 2
                X = nxt
            x = X / (1 + taus[-1]) if flow and taus[-1] > 0 else X
            if sig[-1] <= 0:                                       # the known part comes back exactly as it was
                out = split(x, shapes)
                for k, p in parts.items():
                    out[k] = p.m * out[k] + (1 - p.m) * p.y
                x = join(out, x, shapes)
        print(f"{LOG} {calls[0]} model calls, {calls[1]} corrections" + ("" if deep[0] else " (no gradients through the model)"))
        return x
    return comfy.samplers.KSAMPLER(sample)


def set_gap(latent, start, end, rate, which):
    """Put a time gap (seconds) on a latent as its noise mask. rate = latent steps per second."""
    import comfy.nested_tensor
    s = latent["samples"]
    nested = getattr(s, "is_nested", False)
    parts = list(s.unbind()) if nested else [s]
    pick = (len(parts) - 1 if which == "audio" else 0) if nested else 0
    old = latent.get("noise_mask")
    old = list(old.unbind()) if getattr(old, "is_nested", False) else []
    masks = []
    for k, y in enumerate(parts):
        if k != pick:
            masks.append(old[k] if k < len(old) else torch.zeros(1, 1, *y.shape[2:]))
            continue
        axis = 2 if y.ndim == 5 or (y.ndim == 4 and nested) else y.ndim - 1
        n = y.shape[axis]
        a, b = max(0, int(round(start * rate))), min(n, int(round(end * rate)))
        if b <= a:
            raise ValueError(f"The gap {start:g} to {end:g} s is empty: this latent is {n / rate:.1f} s long at {rate:g} steps per second.")
        m = torch.zeros(1, 1, *y.shape[2:])
        m.narrow(axis, a, b - a).fill_(1.0)
        masks.append(m)
    return dict(latent, noise_mask=comfy.nested_tensor.NestedTensor(masks) if nested else masks[0])


def fill(latent, matches=1, context=25, source=None):
    """Plain copy of the best match into the gap. -> LATENT, report"""
    mask = latent.get("noise_mask")
    if mask is None:
        raise ValueError("Similarity Fill needs a mask on the latent: use Set Latent Noise Mask (white = the gap).")
    import comfy.nested_tensor
    import comfy.sampler_helpers
    s = latent["samples"]
    nested = getattr(s, "is_nested", False)
    ys = list(s.unbind()) if nested else [s]
    ms = list(mask.unbind()) if getattr(mask, "is_nested", False) else [mask] * len(ys)
    src = []
    if source is not None:
        t = source["samples"]
        src = list(t.unbind()) if getattr(t, "is_nested", False) else [t]
    out, report = [], []
    for k, (y, m) in enumerate(zip(ys, ms)):
        m = comfy.sampler_helpers.prepare_mask(m, y.shape, y.device) if hasattr(comfy.sampler_helpers, "prepare_mask") else m
        g = gap_of(m[:1].amax(1, keepdim=True))
        if g.shape != y.shape[2:] or not bool(g.any()) or bool(g.all()):
            out.append(y)
            continue
        p = _Part(y.float(), m, 1, context, 0.064, [t for t in src if t.ndim == y.ndim and t.shape[1] == y.shape[1]])
        if p.found:
            c, _, si, off = p.info[0]
            report.append(f"Part {k + 1}: copied from offset {off} of the {'extra source' if si else 'same latent'} (cost {c:.4g}).")
            out.append(p.found[0].to(y))
        else:
            report.append(f"Part {k + 1}: no match found; left as it was.")
            out.append(y)
    res = dict(latent, samples=comfy.nested_tensor.NestedTensor(out) if nested else out[0])
    return res, "\n".join(report) or "No gap with known surroundings found."
