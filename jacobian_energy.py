# jacobian_energy.py
#
# Jacobian Energy seed pick, after "The Jacobian Energy Deficit in Generative Modeling" (arXiv 2612.27729).
#
# The paper's measure is the Jacobian Energy of the noise -> image map G at a noise z:
#     JE(z) = (1/d) ||J_G(z)||_F^2,     estimated with Hutchinson probes: ||J||_F^2 = E_v ||J^T v||^2 (Rademacher v)
# (8 output probes, backward-mode products, through the full sampler; 20 Euler steps for diffusion models).
# Noises with LOW JE sit in smooth regions of the map and give more typical, less broken images (precision rises,
# distance to the nearest training image falls); high-JE noises sit where the map must stretch between modes.
# Selecting low-JE noises trades diversity for quality (the paper's own caveat).
#
# Here (deviation, documented): ComfyUI's models are not run with autograd, so the probes are forward finite
# differences on a short Euler map that spans the whole schedule:
#     G(z)      = Euler with `probe_steps` steps (the schedule resampled) from z to the clean image latent
#     ||J u||^2 ~= ||G(z + eps u) - G(z)||^2 / eps^2,    u Rademacher (input probes; E ||J u||^2 = ||J||_F^2 too)
#     JE        ~= mean over probes / d
# Cost per candidate: (probes + 1) runs of probe_steps calls. The candidate with the lowest (or highest / median)
# JE is returned as a NOISE, and can be stored in a Noise Bank with reward -log JE (MIDS' bank, see mids.py).

import math

import torch

import comfy.samplers

LOG = "[ZLD][JacobianEnergy]"
PICKS = ("lowest JE (typical)", "median JE", "highest JE (unusual)")


class _Noise:
    """A NOISE object returning a fixed tensor (ComfyUI's NOISE interface: seed + generate_noise)."""

    def __init__(self, z, seed):
        self.z = z
        self.seed = int(seed)

    def generate_noise(self, input_latent):
        return self.z.clone()


def _gen(seed, latent):
    import comfy.sample
    if getattr(latent, "is_nested", False):
        import comfy.nested_tensor
        return comfy.nested_tensor.NestedTensor([comfy.sample.prepare_noise(t, seed) for t in latent.tensors])
    return comfy.sample.prepare_noise(latent, seed)


def _flat(t):
    if getattr(t, "is_nested", False):
        return torch.cat([x.float().flatten() for x in t.tensors])
    return t.float().flatten()


def _add(z, u, eps):
    if getattr(z, "is_nested", False):
        import comfy.nested_tensor
        return comfy.nested_tensor.NestedTensor([a + eps * b for a, b in zip(z.tensors, u.tensors)])
    return z + eps * u


def _rademacher(z, gen):
    def one(t):
        return (torch.randint(0, 2, t.shape, generator=gen).float() * 2 - 1).to(t)
    if getattr(z, "is_nested", False):
        import comfy.nested_tensor
        return comfy.nested_tensor.NestedTensor([one(t) for t in z.tensors])
    return one(z)


def coarse_sigmas(sigmas, steps):
    n = len(sigmas) - 1
    steps = max(1, min(int(steps), n))
    idx = torch.linspace(0, n, steps + 1).round().long()
    return sigmas[idx].clone()


def jacobian_energy(guider, latent, z, sigmas, probes=4, probe_steps=8, eps=0.01, seed=0):
    """Finite-difference Hutchinson estimate of (1/d) ||J_G(z)||_F^2 for the short Euler map."""
    eul = comfy.samplers.sampler_object("euler")
    sg = coarse_sigmas(sigmas, probe_steps)
    base = _flat(guider.sample(z, latent, eul, sg.clone(), disable_pbar=True, seed=seed))
    d = base.numel()
    gen = torch.Generator().manual_seed(int(seed) * 7919 + 17)
    vals = []
    for _ in range(max(1, int(probes))):
        u = _rademacher(z, gen)
        out = _flat(guider.sample(_add(z, u, eps), latent, eul, sg.clone(), disable_pbar=True, seed=seed))
        vals.append(float((out - base).pow(2).sum()) / (eps * eps) / d)
    return sum(vals) / len(vals), vals


def pick_seed(guider, latent, sigmas, seed, candidates=8, probes=4, probe_steps=8, eps=0.01, pick=PICKS[0]):
    """Returns (best seed, its noise, [(seed, JE)] sorted by seed, report)."""
    rows = []
    for k in range(max(1, int(candidates))):
        s = int(seed) + k
        z = _gen(s, latent)
        je, _ = jacobian_energy(guider, latent, z, sigmas, probes, probe_steps, eps, s)
        rows.append((s, je, z))
        print(f"{LOG} seed {s}: JE {je:.4g}")
    order = sorted(rows, key=lambda r: r[1])
    if pick == PICKS[0]:
        best = order[0]
    elif pick == PICKS[2]:
        best = order[-1]
    else:
        best = order[len(order) // 2]
    calls = len(rows) * (probes + 1) * min(int(probe_steps), len(sigmas) - 1)
    rep = (f"{LOG} {len(rows)} candidates, {probes} probes x {probe_steps} Euler steps each ({calls} model calls): "
           + ", ".join(f"{s}: {je:.4g}" for s, je, _ in rows) + f". Picked seed {best[0]} ({pick}, JE {best[1]:.4g}; "
           f"range {order[0][1]:.4g} - {order[-1][1]:.4g})")
    return best[0], best[2], [(s, je) for s, je, _ in rows], rep


def store_in_bank(bank_name, positive, rows_noise, top_l=4, tau=0.9):
    """rows_noise: [(seed, je, z)]. Reward = -log JE (low JE = high reward)."""
    from .mids import NoiseBank, prompt_key
    key, kind = prompt_key(positive)
    if key is None:
        return "no prompt embedding found; nothing stored"
    bank = NoiseBank(bank_name)
    acts = []
    for s, je, z in rows_noise:
        zz = z.tensors[0] if getattr(z, "is_nested", False) else z
        acts.append(f"seed {s}: reward {-math.log(max(je, 1e-30)):.3f} -> "
                    f"{bank.update(key, kind, zz[0], -math.log(max(je, 1e-30)), top_l, tau)}")
    return f"bank '{bank.name}': " + "; ".join(acts)
