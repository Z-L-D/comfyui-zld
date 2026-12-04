# ranged_guider.py
#
# Ranged Guider: hand each part of the sampling run to a different guider.
#
# Every connected guider gets a range of the steps (fractions 0..1 of the run, drawn on the
# node's sigma graph). Each step is given to exactly one guider (see assign_steps), and the run
# is split into segments of consecutive steps with the same owner. Each segment runs through
# its owner's own sample(), chained the way ComfyUI chains split-sigma samplers (the next
# segment starts from the previous output with zero noise), so every guider does its own
# setup: its model, its conds, its hooks.
#
# While a guider runs inside a segment:
#   * transformer_options["zld_ranged"] is True: guiders of this pack ignore their own
#     start / end windows (the Ranged Guider decides which steps they own).
#   * transformer_options["sample_sigmas"] is the WHOLE run's schedule, not the segment's, so
#     anything that locates "step k of n" (step-dependent schedules, sampler wrappers) sees the
#     real position in the run. transformer_options["zld_run_sigmas"] holds the same.

import json
import math

import torch

import comfy.model_patcher
import comfy.patcher_extension
import comfy.samplers

LOG = "[ZLD][RangedGuider]"
RUN_SIGMAS_KEY = "zld_run_sigmas"
MAX_GUIDERS = 100


# ----------------------------------------------------------------------------
# ranges
# ----------------------------------------------------------------------------

def parse_ranges(text, names):
    """
    The node's ranges widget (JSON written by the graph) -> [(start, end)] per guider name, as fractions of the
    run. Names without a stored range share the run evenly (in order), so a fresh node does something sensible.
    """
    data = {}
    if isinstance(text, dict):
        data = text
    elif isinstance(text, str) and text.strip():
        try:
            data = json.loads(text)
        except ValueError:
            print(f"{LOG} could not read the ranges ({text[:60]}...); using an even split")
            data = {}
    stored = data.get("ranges", {}) if isinstance(data, dict) else {}
    if isinstance(stored, list):   # list form: in input order
        stored = {n: r for n, r in zip(names, stored)}
    n = len(names)
    out = []
    for i, name in enumerate(names):
        r = stored.get(name)
        if isinstance(r, dict):
            r = (r.get("start"), r.get("end"))
        try:
            s, e = float(r[0]), float(r[1])
            if not (math.isfinite(s) and math.isfinite(e)):
                raise ValueError
        except (TypeError, ValueError, IndexError):
            s, e = i / n, (i + 1) / n
        s, e = min(max(s, 0.0), 1.0), min(max(e, 0.0), 1.0)
        out.append((min(s, e), max(s, e)))
    return out


def assign_steps(ranges, n_steps):
    """
    Owner (guider index) of each of n_steps steps. Step k covers [k/n, (k+1)/n] of the run.

    A step that one or more ranges cover completely goes to the narrowest of them (a range drawn inside
    another one overrides it there). Otherwise the step goes to the range that covers most of it; ties
    go to the larger range, then to the range whose middle is closest to the step, then to the lower
    guider number. A step no range touches goes to the nearest range (larger one on a tie).
    With more guiders than steps, some guiders get no step at all.
    """
    owners = []
    if not ranges:
        return owners
    for k in range(n_steps):
        lo, hi = k / n_steps, (k + 1) / n_steps
        c = 0.5 * (lo + hi)
        best, best_key = None, None
        for i, (s, e) in enumerate(ranges):
            ov = max(0.0, min(hi, e) - max(lo, s))
            width = e - s
            dist = 0.0 if s <= c <= e else min(abs(c - s), abs(c - e))
            mid = abs(0.5 * (s + e) - c)
            # rounded so float noise never decides a tie
            if ov >= (hi - lo) - 1e-9:
                # covers the whole step: when ranges are nested, the narrower (more specific) one wins
                key = (2, -round(width, 9), 0.0, -round(mid, 9), -i)
            elif ov > 1e-9:
                key = (1, round(ov, 9), round(width, 9), -round(mid, 9), -i)
            else:
                key = (0, -round(dist, 9), round(width, 9), -round(mid, 9), -i)
            if best_key is None or key > best_key:
                best, best_key = i, key
        owners.append(best)
    return owners


def segments(owners):
    """[(owner, first_step, last_step + 1)] runs of consecutive steps with the same owner."""
    out = []
    for k, o in enumerate(owners):
        if out and out[-1][0] == o:
            out[-1] = (o, out[-1][1], k + 1)
        else:
            out.append((o, k, k + 1))
    return out


# ----------------------------------------------------------------------------
# guider
# ----------------------------------------------------------------------------

def _zeros_like(x):
    if getattr(x, "is_nested", False):
        import comfy.nested_tensor
        return comfy.nested_tensor.NestedTensor([torch.zeros_like(t) for t in x.unbind()])
    return torch.zeros_like(x)


def _run_sigmas_wrapper(full):
    def wrapper(executor, *args, **kwargs):
        # args: (guider, sigmas, extra_args, callback, noise, latent_image, denoise_mask, disable_pbar)
        extra_args = args[2] if len(args) > 2 else kwargs.get("extra_args")
        mo = extra_args.get("model_options")
        if mo is not None:
            to = mo.setdefault("transformer_options", {})
            to["sample_sigmas"] = full.to(to["sample_sigmas"].device) if "sample_sigmas" in to else full
        return executor(*args, **kwargs)
    return wrapper


class RangedGuiderImpl(comfy.samplers.CFGGuider):
    def __init__(self, guiders, names, ranges):
        if not guiders:
            raise ValueError("Ranged Guider: connect at least one guider.")
        super().__init__(guiders[0].model_patcher)
        self.guiders, self.names, self.ranges = guiders, names, ranges

    # The pieces of ComfyUI that look at the guider itself (SamplerCustomAdvanced's latent fix-up,
    # previews, x0 output) see the first guider's model; all guiders must share the latent space.

    def plan(self, n_steps):
        owners = assign_steps(self.ranges, n_steps)
        return owners, segments(owners)

    def describe(self, n_steps):
        owners, segs = self.plan(n_steps)
        lines = [f"{LOG} {n_steps} steps, {len(self.guiders)} guiders"]
        for o, a, b in segs:
            lines.append(f"    steps {a + 1}-{b} -> {self.names[o]} ({type(self.guiders[o]).__name__})")
        unused = [self.names[i] for i in range(len(self.guiders)) if i not in owners]
        if unused:
            lines.append(f"    not used (no step left for them): {', '.join(unused)}")
        return "\n".join(lines)

    def sample(self, noise, latent_image, sampler, sigmas, denoise_mask=None, callback=None, disable_pbar=False,
               seed=None):
        n = sigmas.shape[-1] - 1
        if n <= 0:
            return latent_image
        owners, segs = self.plan(n)
        print(self.describe(n))
        if denoise_mask is not None and len(segs) > 1:
            print(f"{LOG} note: with a denoise mask, each segment keeps the masked-out area as it was at the "
                  f"segment's start (the area is still kept, but from the partly denoised state)")
        x = latent_image
        full = sigmas.detach().clone()
        for j, (o, a, b) in enumerate(segs):
            g = self.guiders[o]
            seg_sig = sigmas[a:b + 1]
            seg_noise = noise if j == 0 else _zeros_like(noise)
            cb = None
            if callback is not None:
                def cb(step, x0, xx, total, _a=a):
                    return callback(_a + step, x0, xx, n)
            orig = g.model_options
            mo = comfy.model_patcher.create_model_options_clone(orig)
            to = dict(mo.get("transformer_options", {}))
            to["zld_ranged"] = True
            to[RUN_SIGMAS_KEY] = full
            mo["transformer_options"] = to
            comfy.patcher_extension.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.SAMPLER_SAMPLE,
                                                         "zld_ranged_run_sigmas", _run_sigmas_wrapper(full), mo,
                                                         is_model_options=True)
            g.model_options = mo
            try:
                x = g.sample(seg_noise, x, sampler, seg_sig, denoise_mask=denoise_mask, callback=cb,
                             disable_pbar=disable_pbar, seed=seed)
            finally:
                g.model_options = orig
        return x


# ----------------------------------------------------------------------------
# sigmas probe (for the node's "pull sigmas" button)
# ----------------------------------------------------------------------------

def sigmas_list(sigmas):
    return [float(v) for v in sigmas.detach().float().flatten().cpu().tolist()]
