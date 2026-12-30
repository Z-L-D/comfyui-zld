# sampler_oracles.py
#
# Checks a sampler and a sigma schedule against problems whose exact answer is known. No model weights, runs on the CPU
# in seconds. The test problems and laws are adapted from flowveer (Apache-2.0).
#
#   one picture    every cell of the "data" is one fixed value x*. The flow is a straight line, so a correct sampler must
#                  land on x* exactly, whatever the number of steps.
#   straight line  the same with the speed held constant, which a skipped step cannot correct afterwards.
#   bell curves    channel j of the data is N(mu_j, c_j^2). The best denoiser is known,
#                      x0^ = mu + a c^2 / (a^2 c^2 + s^2) (x - a mu),   a = 1 - s,
#                  and so is the endpoint of the exact flow, x0 = mu + c (x_1 - 0) for a start at s = 1. Halving the step
#                  size must divide the error of an order-p sampler by about 2^p. A sampler that adds noise has no fixed
#                  endpoint; for it the mean and spread of each channel are compared with mu and c.
#   twice the same the same run twice must give the same result: anything else is state left over from the first run.
#   schedule       finite, falling, no repeats, ends at 0, starts at or below 1; and whether it carries the model's time
#                  shift once, twice or not at all. shift(shift(s; g1); g2) = shift(s; g1 g2), so a schedule that was
#                  shifted twice looks exactly like one with the shift squared.

import math

import torch

import comfy.latent_formats
import comfy.model_base
import comfy.model_patcher
import comfy.samplers
import comfy.supported_models_base

LOG = "[ZLD][SamplerCheck]"
C = (0.4, 1.8, 0.6, 2.2, 1.5, 0.5, 2.0, 0.35)
MU = (0.4, -0.3, 0.2, -0.5, 0.35, -0.25, 0.15, -0.2)


def shift(s, g):
    return g * s / (1 + (g - 1) * s)


class _Known(torch.nn.Module):
    """Velocity field with a known data distribution."""

    def __init__(self, kind, star=None):
        super().__init__()
        self.kind, self.star, self.dtype, self.calls = kind, star, torch.float64, []
        self.hold = torch.nn.Parameter(torch.zeros(1, dtype=torch.float64), requires_grad=False)

    def forward(self, x, timesteps, context=None, **kwargs):
        s = (timesteps / 1000.0).double().view(-1, *[1] * (x.ndim - 1))
        self.calls.append(float(s.flatten()[0]))
        x = x.double()
        if self.kind == "line":
            return self.star.to(x).expand_as(x).clone()
        if self.kind == "point":
            return (x - self.star.to(x)) / s.clamp_min(1e-12)
        c2 = torch.tensor(C, dtype=torch.float64).square().view(1, -1, *[1] * (x.ndim - 2))
        mu = torch.tensor(MU, dtype=torch.float64).view(1, -1, *[1] * (x.ndim - 2))
        a = 1 - s
        r = (x - a * mu) / (a * a * c2 + s * s)
        return s * r - (mu + a * c2 * r)                     # noise estimate minus picture estimate


def known_model(kind, star=None):
    class Config(comfy.supported_models_base.BASE):
        unet_config = {}
        unet_extra_config = {}
        latent_format = comfy.latent_formats.LatentFormat
        sampling_settings = {"shift": 1.0}
    cfg = Config({"disable_unet_model_creation": True})
    cfg.set_inference_dtype(torch.float64, None)
    bm = comfy.model_base.BaseModel(cfg, model_type=comfy.model_base.ModelType.FLOW)
    bm.diffusion_model = _Known(kind, star)
    return comfy.model_patcher.ModelPatcher(bm, load_device=torch.device("cpu"), offload_device=torch.device("cpu"))


def run(sampler, sigmas, kind, star=None, seed=0, size=16, noise=None):
    """(result, start noise, sigmas the model was called at)"""
    mp = known_model(kind, star)
    lat = torch.zeros(1, len(C), size, size)
    if noise is None:
        noise = torch.randn(lat.shape, generator=torch.Generator().manual_seed(1234))
    g = comfy.samplers.CFGGuider(mp)
    g.set_conds([[torch.zeros(1, 1, 4), {}]], [])
    g.set_cfg(1.0)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)              # ComfyUI's noise node leaves the global generator seeded like this
        out = g.sample(noise.clone(), lat, sampler, sigmas.clone().float(), disable_pbar=True, seed=seed)
    return out.double(), noise.double(), mp.model.diffusion_model.calls


def star(size=16):
    return 2.5 * torch.sin(torch.arange(len(C) * size * size, dtype=torch.float64)).view(1, len(C), size, size)


def endpoint(noise):
    shape = (1, -1, 1, 1)
    return torch.tensor(MU, dtype=torch.float64).view(shape) + torch.tensor(C, dtype=torch.float64).view(shape) * noise


def check_sampler(sampler, counts=(8, 16, 32, 64)):
    """{"point": error, "order": measured order or None, "errors": {steps: error}, "calls": per step, "random": bool,
    "spread": worst relative error of a channel's sd at the finest schedule, "repeat": bool, "problems": [text]}"""
    lin = lambda n: torch.linspace(1.0, 0.0, n + 1)
    res = {"problems": []}
    x = star()
    p, _, calls = run(sampler, lin(6), "point", x)
    res["point"] = float((p - x).abs().max())
    res["calls"] = len(calls) / 6
    if not math.isfinite(res["point"]) or res["point"] > 2e-4:
        res["problems"].append(f"does not land on a fixed picture (largest error {res['point']:.3g}): wrong sign, wrong prediction type, a skipped step or clamping")
    a, n, _ = run(sampler, lin(12), "bell", seed=1)
    b = run(sampler, lin(12), "bell", seed=1)[0]
    c = run(sampler, lin(12), "bell", seed=2)[0]
    res["repeat"] = bool(torch.equal(a, b))
    res["random"] = not torch.allclose(a, c, atol=1e-6)
    if not res["repeat"]:
        res["problems"].append("two identical runs give different results: something is left over from the first run")
    res["order"], res["errors"] = None, {}
    if res["random"]:
        o = run(sampler, lin(counts[-1]), "bell", size=96, noise=None)[0]
        sd, mean = o.std((0, 2, 3)), o.mean((0, 2, 3))
        cc, mm = torch.tensor(C, dtype=torch.float64), torch.tensor(MU, dtype=torch.float64)
        rel = (sd - cc) / cc
        res["spread"] = float(rel[rel.abs().argmax()])
        res["mean"] = float(((mean - mm) / cc).abs().max())
        if abs(res["spread"]) > 0.15 or res["mean"] > 0.1:
            res["problems"].append(f"the results are not spread like the data (standard deviation off by up to {100 * res['spread']:+.0f}%, mean by {res['mean']:.2f} sd)")
    else:
        n = torch.randn(x.shape, generator=torch.Generator().manual_seed(1234)).double()
        line = run(sampler, lin(6), "line", n - x)[0]
        res["line"] = float((line - x).abs().max())
        if not math.isfinite(res["line"]) or res["line"] > 2e-4:
            res["problems"].append(f"the steps do not add up to the whole way from noise to picture (largest error {res['line']:.3g}): a step is skipped or has the wrong length")
        for k in counts:
            o, n, _ = run(sampler, lin(k), "bell")
            res["errors"][k] = float((o - endpoint(n)).square().mean().sqrt())
        e = [res["errors"][k] for k in counts]
        sl = [math.log2(u / v) for u, v in zip(e, e[1:]) if v > 2e-6 and u > 0 and math.isfinite(v)]
        res["order"] = sorted(sl)[len(sl) // 2] if sl else None
        if not all(math.isfinite(v) for v in e) or (len(sl) >= 2 and sl[-1] < 0.5):
            res["problems"].append("more steps do not bring the result closer to the exact answer")
    return res


def check_sigmas(sigmas, model_shift=None):
    """(list of problems, facts dict)"""
    s = sigmas.detach().double().flatten().cpu()
    bad, facts = [], {"steps": max(s.numel() - 1, 0)}
    if s.numel() < 2:
        return ["fewer than two values: nothing to sample"], facts
    if not bool(torch.isfinite(s).all()):
        return ["contains NaN or infinity"], facts
    d = s[1:] - s[:-1]
    if bool((d > 0).any()):
        i = int((d > 0).nonzero()[0])
        bad.append(f"rises between step {i + 1} and {i + 2} ({float(s[i]):.4f} to {float(s[i + 1]):.4f})")
    if bool((d == 0).any()):
        bad.append(f"repeats a value at step {int((d == 0).nonzero()[0]) + 1} (a wasted model call)")
    if float(s[-1]) > 1e-6:
        bad.append(f"ends at {float(s[-1]):.4f}, not 0: noise is left in the result (fine only for the first half of a split schedule)")
    if bool((s < 0).any()):
        bad.append("contains negative values")
    if model_shift is not None and float(s[0]) > 1.0 + 1e-6:
        bad.append(f"starts at {float(s[0]):.2f}; a flow model's noise level ends at 1")
    facts["biggest_step"] = float((-d).max())
    if model_shift is not None and s.numel() > 3 and 0 < float(s[0]) <= 1.0 + 1e-6:
        # the shift that makes the schedule evenly spaced once undone, from the inner values
        inner = s[1:-1]
        t0 = lambda g: inner / (g - (g - 1) * inner)
        best = None
        for e in torch.linspace(-3, 6, 1801).tolist():
            g = math.exp(e)
            u = float(s[0]) / (g - (g - 1) * float(s[0]))
            line = u * (1 - torch.arange(1, s.numel() - 1, dtype=torch.float64) / (s.numel() - 1))
            err = float((t0(g) - line).abs().max())
            if best is None or err < best[1]:
                best = (g, err)
        facts["shift"], facts["shift_fit"] = best
        if best[1] < 0.02:
            g, m = best[0], float(model_shift)
            if m > 1.05 and abs(math.log(g / (m * m))) < 0.06:
                bad.append(f"carries the model's time shift twice (looks like shift {g:.2f}; the model's is {m:.2f})")
            elif m > 1.05 and abs(math.log(g)) < 0.06:
                bad.append(f"has no time shift, but the model expects {m:.2f}")
    return bad, facts


def model_shift(model):
    """The time shift of a flow model as g in g s / (1 + (g - 1) s), or None."""
    import comfy.model_sampling
    ms = model.get_model_object("model_sampling")
    if not isinstance(ms, comfy.model_sampling.CONST):
        return None
    h = float(ms.percent_to_sigma(0.5))
    return h / (1 - h) if 0 < h < 1 else None


def report(sampler=None, sigmas=None, model=None):
    out, good = [], True
    if sigmas is not None:
        g = model_shift(model) if model is not None else None
        bad, f = check_sigmas(sigmas, g)
        out.append(f"SCHEDULE: {f['steps']} steps" + (f", largest step {f['biggest_step']:.3f}" if "biggest_step" in f else "")
                   + (f", time shift {f['shift']:.2f}" if f.get("shift_fit", 1) < 0.02 else ", not an evenly spaced shifted schedule" if "shift" in f else "")
                   + (f" (model: {g:.2f})" if g else ""))
        out += [f"  problem: {b}" for b in bad] or ["  no problem found"]
        good &= not bad
    if sampler is not None:
        r = check_sampler(sampler)
        out.append(f"SAMPLER: {r['calls']:.2g} model calls per step; " + ("adds noise" if r["random"] else "deterministic"))
        out.append(f"  one fixed picture, 6 steps: largest error {r['point']:.1e}")
        if r["random"]:
            out.append(f"  spread of the results at 64 steps: standard deviation off by at most {100 * r['spread']:+.0f}%, mean within {r['mean']:.2f} sd of the data")
        else:
            out.append("  distance to the exact flow: " + ", ".join(f"{k} steps {v:.1e}" for k, v in r["errors"].items())
                       + (f"; order {r['order']:.1f}" if r["order"] is not None else ""))
        out += [f"  problem: {b}" for b in r["problems"]] or ["  no problem found"]
        good &= not r["problems"]
    return "\n".join(out), good
