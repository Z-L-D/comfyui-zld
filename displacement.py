# displacement.py
#
# DDC: Direct Displacement Calibration (arXiv 2612.46935; no code released, written from the paper).
#
# A long flow-matching run is followed with a third of its model calls. Some steps are "anchors" where the model runs; from
# one anchor j to the next one k the picture jumps, using the velocity at j plus a measured share s_k of the change since
# the previous anchor i:
#     x_k = x_j + (sigma_k - sigma_j) v_j + s_k Z,   Z = sum_{t=j}^{k-1} (sigma_t+1 - sigma_t)(sigma_t - sigma_j) (v_j - v_i) / (sigma_j - sigma_i)
# Neighbouring anchors are one plain Euler step apart (Z = 0).
#
# Calibration, once per model, step count and size, over a few prompts:
#   anchors   on the full runs: e_jk = error of a straight jump j -> k, d_jk = how far the clean estimate moves inside it.
#             Both are divided by their totals along a reference schedule and averaged over the prompts. A dynamic program
#             finds the K anchors with the least d whose penalty for large jumps, sum max(e - tau, 0)^2 with tau = e of the
#             last two-step jump, stays within the reference schedule's.
#   shares    the short run is repeated with s = 0 from the same noise and compared with the full run at every anchor:
#             s_k = clip((U + 0.01 V) / (1.01 V)),  U = sum <Z, x_full - x_jump>,  V = sum |Z|^2 over prompts.
# After a jump (not after single steps and not at the end) a little noise goes in, 0.20 x the size of the jump, plus 0.10 x
# inside a text mask, and the model is told the matching higher noise level. Without it the paper's results drop clearly.
#
# Paper settings: 30 steps with 11 anchors, 50 steps with 12; Qwen-Image only; 24 prompts.
# Ours: the text mask is an optional input (the paper reads it from attention in block 29 of Qwen-Image); step counts other
# than 30 and 50 (reference schedule: the first 3 or 4 steps, then even spacing of the same number of anchors); with too
# many anchors for the paper's jump lengths of 2 or more, single steps are allowed; audio-video latents are treated as one
# tensor, so both parts share one noise level; prompts are added one queue run at a time, and the shares are refitted from the
# prompts whose short run used the final anchors.

import glob
import json
import math
import os

import torch

import comfy.samplers

from .guidance_utils import join, split
from .sampler_wrappers import masked

LOG = "[ZLD][Displacement]"


def folder(name=None):
    import folder_paths
    d = os.path.join(folder_paths.get_output_directory(), "zld_displacement")
    if name is not None:
        d = os.path.join(d, "".join(c if c.isalnum() or c in "-_." else "_" for c in str(name)).strip("._") or "displacement")
    os.makedirs(d, exist_ok=True)
    return d


def load(name):
    p = os.path.join(folder(name), "displacement.json")
    if not os.path.exists(p):
        raise ValueError(f"{LOG} no calibration named '{name}'. Run Displacement Calibrate first.")
    with open(p) as f:
        return json.load(f)


# ---------------------------------------------------------------------------------------------- anchors

def dense_start(T):
    return 4 if T <= 40 else 3


def reference(T, K):
    """The schedule the costs are measured against, ending at T. Paper: TaylorSeer's refresh steps."""
    known = {(30, 11): list(range(0, 1)) + list(range(1, 29, 3)), (50, 12): [0, 1, 2] + list(range(7, 48, 5))}
    if (T, K) in known:
        a = known[(T, K)]
    else:
        n = min(dense_start(T), K)
        rest = K - n
        a = list(range(n)) + [round(n - 1 + (T - n + 1) * (i + 1) / (rest + 1)) for i in range(rest)]
        a = sorted({q for q in a if q < T})
    return a + [T]


def jumps(a):
    return list(zip(a[:-1], a[1:]))


def costs(xs, vs, sig):
    """xs: T+1 states, vs: T velocities -> (e, d) as [T+1, T+1] tables."""
    T = len(vs)
    e, d = torch.zeros(T + 1, T + 1, dtype=torch.float64), torch.zeros(T + 1, T + 1, dtype=torch.float64)
    us = [x.float() - s * v.float() for x, v, s in zip(xs, vs, sig)]
    for j in range(T):
        run = 0.0
        for k in range(j + 1, T + 1):
            e[j, k] = float((xs[j].float() + (sig[k] - sig[j]) * vs[j].float() - xs[k].float()).square().mean())
            d[j, k] = run
            if k < T:
                run += float((us[k] - us[j]).square().mean())
    return e, d


def normalise(e, d, ref):
    """Divide by the totals along the reference schedule."""
    tot = lambda m: max(sum(float(m[j, k]) for j, k in jumps(ref)), 1e-20)
    return e / tot(e), d / tot(d)


def penalty(e, a, tau):
    return sum(max(float(e[j, k]) - tau, 0.0) ** 2 for j, k in jumps(a))


def choose(e, d, T, K, ref=None):
    """Exact search over schedules of K anchors: least d within the reference's penalty. Returns (anchors + [T], met)."""
    ref = ref or reference(T, K)
    n0 = min(dense_start(T), K - 1)
    tau = float(e[T - 2, T])
    limit = penalty(e, ref, tau)
    for shortest in (2, 1):                 # 1 only when the paper's space holds no schedule of K anchors
        longest = max(2, 2 * T // K)
        while (n0 - 1) + (K - n0) * longest + 2 < T:        # very few anchors: let jumps be longer
            longest += 1
        lead = list(range(n0))
        front = {n0 - 1: [(sum(float(d[j, k]) for j, k in jumps(lead)), penalty(e, lead, tau), tuple(lead))]}
        for _ in range(K - n0):
            new = {}
            for j, items in front.items():
                for k in range(j + shortest, min(j + longest, T - 2) + 1):
                    c, p = float(d[j, k]), max(float(e[j, k]) - tau, 0.0) ** 2
                    new.setdefault(k, []).extend((a + c, b + p, path + (k,)) for a, b, path in items)
            front = {}
            for k, items in new.items():
                keep, best = [], math.inf
                for it in sorted(items):
                    if it[1] < best - 1e-18:
                        keep.append(it)
                        best = it[1]
                front[k] = keep
        ends = front.get(T - 2)
        if ends:
            break
    else:
        return ref, False
    ends = [(c + float(d[T - 2, T]), p, path) for c, p, path in ends]
    good = [q for q in ends if q[1] <= limit * (1 + 1e-9)]
    pick = min(good) if good else min(ends, key=lambda q: (q[1], q[0]))
    return list(pick[2]) + [T], bool(good)


def slope_weight(sig, j, k):
    return sum((sig[t + 1] - sig[t]) * (sig[t] - sig[j]) for t in range(j, k))


def fit_share(U, V):
    return min(1.0, max(0.0, (U + 0.01 * V) / (1.01 * V))) if V > 0 else 0.0


# ---------------------------------------------------------------------------------------------- the runs

class FullRun(comfy.samplers.Sampler):
    """Plain Euler on the whole grid; keeps every state and velocity in system RAM."""

    def __init__(self):
        self.x, self.v = [], []

    def sample(self, model_wrap, sigmas, extra_args, callback, noise, latent_image=None, denoise_mask=None, disable_pbar=False):
        model = masked(model_wrap, sigmas, noise, latent_image, denoise_mask)
        x = model_wrap.inner_model.model_sampling.noise_scaling(sigmas[0], noise, latent_image if latent_image is not None else torch.zeros_like(noise), self.max_denoise(model_wrap, sigmas))
        one = x.new_ones([x.shape[0]])
        self.x, self.v = [x.cpu()], []
        n = len(sigmas) - 1
        for i in range(n):
            x0 = model(x, sigmas[i] * one, **extra_args)
            v = (x - x0) / sigmas[i]
            if callback is not None:
                callback(i, x0, x, n)
            x = x + (sigmas[i + 1] - sigmas[i]) * v
            self.x.append(x.cpu())
            self.v.append(v.cpu())
        return x


class DisplacementSampler(comfy.samplers.Sampler):
    """The short run. full = a list of the full run's states: shares are 0 and (U, V) of every jump are collected."""

    def __init__(self, anchors, shares, noise=0.20, text_noise=0.10, text_mask=None, name="", full=None, strength=1.0, grid=None):
        self.anchors, self.shares = [int(a) for a in anchors], {int(k): float(v) for k, v in dict(shares).items()}
        self.noise, self.text_noise, self.text_mask, self.name = float(noise), float(text_noise), text_mask, name
        self.full, self.strength, self.grid = full, float(strength), grid
        self.uv = {}

    def _mask(self, x, shapes):
        if self.text_mask is None or self.text_noise <= 0:
            return None
        import torch.nn.functional as F
        parts = split(x, shapes)
        p = parts[0]
        m = self.text_mask.float()
        m = m.reshape(-1, 1, *m.shape[-2:])
        m = F.interpolate(m, size=p.shape[-2:], mode="area").clamp(0, 1)
        if p.ndim == 5:
            if len(m) not in (1, p.shape[2]):
                m = m[torch.linspace(0, len(m) - 1, p.shape[2]).round().long()]
            m = m.permute(1, 0, 2, 3)[None].expand(1, 1, p.shape[2], *p.shape[-2:])
        elif p.ndim == 4:
            m = m[:1]
        else:
            return None
        m = m.to(p.device, p.dtype).expand_as(p)
        return join([m] + [torch.zeros_like(q) for q in parts[1:]], x, shapes) if len(parts) > 1 else m

    def sample(self, model_wrap, sigmas, extra_args, callback, noise, latent_image=None, denoise_mask=None, disable_pbar=False):
        T = len(sigmas) - 1
        if self.anchors[-1] != T:
            raise ValueError(f"{LOG} '{self.name}' was calibrated for {self.anchors[-1]} steps, but the sigmas have {T}. Connect the full schedule it was calibrated with; the node skips steps itself.")
        sig = [float(s) for s in sigmas]
        if self.grid is not None and max(abs(a - b) for a, b in zip(sig, self.grid)) > 0.02:
            print(f"{LOG} the noise levels differ from the ones '{self.name}' was calibrated with; the result may be less accurate.")
        shapes = getattr(model_wrap.inner_model, "latent_shapes", None)
        model = masked(model_wrap, sigmas, noise, latent_image, denoise_mask)
        lat = latent_image if latent_image is not None else torch.zeros_like(noise)
        x = model_wrap.inner_model.model_sampling.noise_scaling(sigmas[0], noise, lat, self.max_denoise(model_wrap, sigmas))
        M = self._mask(x, shapes)
        gen = torch.Generator(device="cpu").manual_seed(int(extra_args.get("seed", 0) or 0) + 46935)
        draw = lambda: torch.randn(x.shape, generator=gen, dtype=torch.float32).to(x.device, x.dtype)
        one = x.new_ones([x.shape[0]])
        now, prev, self.uv = sig[self.anchors[0]], None, {}
        for q, (j, k) in enumerate(jumps(self.anchors)):
            x0 = model(x, now * one, **extra_args)
            v = (x - x0) / now
            if callback is not None:
                callback(j, x0, x, T)
            land = x + (sig[k] - sig[j]) * v
            if k - j > 1:
                if prev is not None:
                    i, vi = prev
                    Z = slope_weight(sig, j, k) / (sig[j] - sig[i]) * (v - vi)
                    if self.full is not None:
                        Y = self.full[k].to(land.device).float() - land.float()
                        self.uv[k] = (float((Z.double() * Y.double()).sum()), float(Z.double().square().sum()))
                    else:
                        land = land + self.strength * self.shares.get(k, 0.0) * Z
            prev, x_j, x, now = (j, v), x, land, sig[k]
            if k - j > 1 and k < T and (self.noise > 0 or M is not None):
                move = (land - x_j).float()
                eta = self.noise * float(move.square().mean().sqrt()) * draw()
                if M is not None and float(M.sum()) > 0:
                    r = float(((move.square() * M).sum() / M.sum()).sqrt())
                    eta = eta + self.text_noise * r * M * draw()
                x = land + eta
                now = min(1.0, sig[k] + float((x - land).float().square().mean().sqrt()))
        if denoise_mask is not None and latent_image is not None and sig[-1] <= 1e-6:
            x = x * denoise_mask + latent_image * (1.0 - denoise_mask)
        return model_wrap.inner_model.model_sampling.inverse_noise_scaling(sigmas[-1], x)


# ---------------------------------------------------------------------------------------------- calibration

def _files(name):
    return sorted(glob.glob(os.path.join(folder(name), "prompt_*.json")))


def solve(name, T, K, keep_anchors=None):
    """Anchors from all saved prompts, shares from those whose short run used these anchors."""
    recs = []
    for p in _files(name):
        with open(p) as f:
            r = json.load(f)
        if r["steps"] == T:
            recs.append(r)
    ref = reference(T, K)
    pairs = [normalise(torch.tensor(r["e"], dtype=torch.float64), torch.tensor(r["d"], dtype=torch.float64), ref) for r in recs]
    e, d = torch.stack([p[0] for p in pairs]).mean(0), torch.stack([p[1] for p in pairs]).mean(0)
    anchors, met = (keep_anchors, True) if keep_anchors else choose(e, d, T, K, ref)
    total = lambda a: sum(float(d[j, k]) for j, k in jumps(a))
    return anchors, met, recs, (total(anchors), total(ref))


def fit(recs, anchors, setting):
    used = [r for r in recs if r["anchors"] == anchors and r["setting"] == setting]
    shares = {}
    for j, k in jumps(anchors):
        if k - j > 1:
            uv = [r["uv"][str(k)] for r in used if str(k) in r["uv"]]
            shares[k] = fit_share(sum(u for u, _ in uv), sum(v for _, v in uv))
    return shares, len(used)


def calibrate(guider, sigmas, latent, name, anchors=11, seed=0, fresh=False, noise=0.20, text_noise=0.10, text_mask=None, freeze=False):
    import comfy.nested_tensor
    import comfy.sample
    T = len(sigmas) - 1
    K = int(anchors)
    if T < 6 or not 4 <= K < T - 1:
        raise ValueError(f"{LOG} {K} anchors do not fit {T} steps: use at least 6 steps, and between 4 and {T - 2} anchors.")
    if float(sigmas[-1]) > 1e-6:
        raise ValueError(f"{LOG} connect the whole schedule, down to 0.")
    if fresh:
        for p in _files(name) + glob.glob(os.path.join(folder(name), "displacement.json")):
            os.remove(p)
    old = None
    if freeze:
        old = load(name)
        if old["anchors"][-1] != T:
            raise ValueError(f"{LOG} keep_anchors: '{name}' was made for {old['anchors'][-1]} steps, not {T}.")
    lat = latent["samples"]
    prep = lambda t: comfy.sample.prepare_noise(t, seed)
    z = comfy.nested_tensor.NestedTensor([prep(t) for t in lat.tensors]) if getattr(lat, "is_nested", False) else prep(lat)
    run = lambda smp: guider.sample(z.clone() if torch.is_tensor(z) else z, lat, smp, sigmas, denoise_mask=latent.get("noise_mask"), seed=seed)
    full = FullRun()
    run(full)
    sig = [float(s) for s in sigmas]
    e, d = costs(full.x, full.v, sig)
    full.v = []
    setting = [round(float(noise), 4), round(float(text_noise), 4) if text_mask is not None else 0.0]
    path = os.path.join(folder(name), f"prompt_{len(_files(name)):04d}.json")
    rec = {"steps": T, "e": e.tolist(), "d": d.tolist(), "anchors": [], "uv": {}, "setting": setting, "seed": int(seed)}

    def save():
        with open(path, "w") as f:
            json.dump(rec, f)
    save()
    sched, met, recs, (cost, ref_cost) = solve(name, T, K, old["anchors"] if old else None)
    short = DisplacementSampler(sched, {}, noise, text_noise, text_mask, name, full=full.x)
    run(short)
    rec["anchors"], rec["uv"] = sched, {str(k): v for k, v in short.uv.items()}
    save()
    recs[-1] = rec
    shares, used = fit(recs, sched, setting)
    with open(os.path.join(folder(name), "displacement.json"), "w") as f:
        json.dump({"anchors": sched, "shares": {str(k): s for k, s in shares.items()}, "sigmas": sig, "noise": noise, "text_noise": text_noise,
                   "prompts": len(recs), "prompts_fitted": used}, f, indent=1)
    rep = (f"'{name}': {len(sched) - 1} model steps instead of {T} ({T / (len(sched) - 1):.2f}x fewer), {len(recs)} prompt(s)\n"
           f"model runs at steps: {', '.join(map(str, sched[:-1]))}\n"
           f"movement skipped, against evenly spaced steps: {cost / max(ref_cost, 1e-20):.2f}" + ("" if met else " (no schedule met the limit on large jumps; the closest one is used)")
           + "\nshare of the change applied per jump: " + (", ".join(f"{k}: {s:.2f}" for k, s in shares.items()) or "none")
           + (f"\nonly {used} of {len(recs)} prompts were measured with these steps, because the steps changed as prompts were added. Turn on keep_anchors and run a few more prompts to firm up the shares." if used < len(recs) else ""))
    print(f"{LOG} {rep}")
    return rep
