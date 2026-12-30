# encore.py
#
# ENCORE: corrects the last latent of a few-step run (github.com/jinwoo0302/ENCORE, ICLR 2027, Apache-2.0; written from the
# released algorithm). No extra model calls when sampling. Two stages:
#     S  scale 16 radial frequency bands so their power matches a many-step run:  gamma_b = sqrt(P_target / P)
#     M  add a mix of the differences between the last clean estimates:  x += sum_k a_k B_gamma(D_N-k+1 - D_N-k)
#        with a from ridge regression (1e-3) so that the mean feature matches, and the depth K picked on held-out pairs.
# Calibration needs pairs: the same noise once with few steps and once with many (paper: 64 steps).
#
# Differences: the release measures Inception features over thousands of image samples per class-conditional model. Here the
# features are either statistics of the latent (mean, spread and edge strength per channel, average brightness on a coarse
# grid, log band power) or CLIP vision features of the decoded frames when a VAE and CLIP vision model are connected, and a
# handful of pairs is enough to run it. With so few pairs K is limited to 3 and picked by leave-one-out. Audio streams stay as they are.

import json
import os

import torch

from .sampler_wrappers import GuiderProxy, WrappedSampler
from .guidance_utils import join, split

LOG = "[ZLD][ENCORE]"
BANDS = 16


def folder(name=None):
    try:
        import folder_paths
        base = folder_paths.get_output_directory()
    except Exception:
        base = "output"
    d = os.path.join(base, "zld_encore")
    if name is not None:
        d = os.path.join(d, "".join(c if c.isalnum() or c in "-_." else "_" for c in str(name)).strip("._") or "encore")
    os.makedirs(d, exist_ok=True)
    return d


def band_index(H, W, n=BANDS, device=None):
    r = (torch.fft.fftfreq(H)[:, None] ** 2 + torch.fft.fftfreq(W)[None] ** 2).sqrt()
    return (r / r.max().clamp_min(1e-12) * n).long().clamp(0, n - 1).to(device)


def band_power(x, n=BANDS):
    P = torch.fft.fft2(x.double()).abs().pow(2)
    P = P.mean(dim=tuple(range(P.ndim - 2)))
    return torch.zeros(n, dtype=torch.float64, device=x.device).index_add_(0, band_index(*x.shape[-2:], n, x.device).flatten(), P.flatten())


def rescale(x, gamma):
    g = torch.as_tensor(gamma, dtype=torch.float64, device=x.device)
    return torch.fft.ifft2(torch.fft.fft2(x.double()) * g[band_index(*x.shape[-2:], len(g), x.device)]).real.to(x.dtype)


def latent_features(x):
    """[1, C, (T,) H, W] -> vector"""
    v = x.double()
    dims = tuple(range(2, v.ndim))
    f = [v.mean(dims).flatten(), v.std(dims).flatten(),
         (v[..., 1:, :] - v[..., :-1, :]).abs().mean(dims).flatten(), (v[..., 1:] - v[..., :-1]).abs().mean(dims).flatten()]
    y = v if v.ndim == 4 else v.mean(2)
    f.append(torch.nn.functional.adaptive_avg_pool2d(y, 4).flatten() / 4)
    f.append(band_power(x).clamp_min(1e-12).log() * v.std() / 4)
    return torch.cat([a.cpu() for a in f])


def differences(D):
    return [D[-k] - D[-k - 1] for k in range(1, len(D))]


def apply(x, D, gamma, a):
    out = rescale(x, gamma)
    for a_k, d_k in zip(a, differences(D)):
        out = out + float(a_k) * rescale(d_k, gamma).to(out)
    return out


def fit(pairs, features=latent_features, ridge=1e-3, max_k=0):
    """pairs: [(x, [D_1..D_N], x_target)]. Returns gamma, a, report."""
    P = torch.stack([band_power(p[0]) for p in pairs]).mean(0)
    Pt = torch.stack([band_power(p[2]) for p in pairs]).mean(0)
    gamma = (Pt / P.clamp_min(1e-12)).clamp_min(1e-6).sqrt().cpu()
    K = min(len(p[1]) for p in pairs) - 1
    limit = max_k if max_k > 0 else (3 if len(pairs) < 16 else K)
    K = min(K, limit)
    rows = []
    for x, D, xt in pairs:
        xs = rescale(x, gamma)
        mu, ft = features(xs), features(xt)
        phi = [features(xs + rescale(d, gamma)) - mu for d in differences(D)[:K]]
        rows.append((mu, ft, torch.stack(phi, 1) if phi else mu.new_zeros(len(mu), 0)))

    def solve(rs, k):
        if k == 0:
            return torch.zeros(0, dtype=torch.float64)
        G = torch.stack([r[2][:, :k] for r in rs]).mean(0)
        d = torch.stack([r[1] - r[0] for r in rs]).mean(0)
        A = G.T @ G
        return torch.linalg.solve(A + (ridge * A.trace() / k + 1e-12) * torch.eye(k, dtype=A.dtype), G.T @ d)
    if len(rows) == 1:
        folds = [(rows, rows)]
    elif len(rows) < 16:
        folds = [(rows[:i] + rows[i + 1:], [rows[i]]) for i in range(len(rows))]
    else:
        h = len(rows) // 2
        folds = [(rows[:h], rows[h:])]
    err = []
    for k in range(K + 1):
        e = 0.0
        for tr, te in folds:
            a = solve(tr, k)
            m = torch.stack([r[0] + r[2][:, :k] @ a - r[1] for r in te]).mean(0)      # features are close to linear in a
            e += float(m.norm()) / len(folds)
        err.append(e)
    best = min(range(K + 1), key=err.__getitem__)
    a = solve(rows, best)
    before = float(torch.stack([features(p[0]) - r[1] for p, r in zip(pairs, rows)]).mean(0).norm())
    rep = (f"{len(pairs)} pair(s), {len(pairs[0][1])} steps\nband gains (coarse to fine): " + " ".join(f"{g:.3f}" for g in gamma.tolist())
           + f"\nfeature distance to the long run: {before:.4f} as sampled, {err[0]:.4f} after the band gains, {err[best]:.4f} with {best} difference(s)"
           + ("" if len(rows) > 1 else "\nonly one pair: these distances are measured on the pair they were fitted on")
           + (f"\nmix: " + " ".join(f"{v:+.3f}" for v in a.tolist()) if best else ""))
    return gamma.tolist(), a.tolist(), rep


class Encore(WrappedSampler):
    """Collects the clean estimates of each step; applies the correction when gains are given."""

    def __init__(self, inner, gamma=None, a=(), strength=1.0, steps=None, name=""):
        super().__init__(inner)
        self.gamma, self.a, self.strength, self.steps, self.name = gamma, list(a), float(strength), steps, name
        self.D, self.x = [], None

    def sample(self, model_wrap, sigmas, extra_args, callback, noise, latent_image=None, denoise_mask=None, disable_pbar=False):
        shapes = getattr(getattr(model_wrap, "inner_model", None), "latent_shapes", None)
        D = []

        def fn(g, x, sigma, model_options, seed):
            x0 = g(x, sigma, model_options=model_options, seed=seed)
            s = float(sigma.flatten()[0])
            if float((sigmas - s).abs().min()) <= 1e-4 * max(abs(s), 1e-3):         # not the inner calls of multi-call solvers
                D.append(split(x0, shapes)[0].detach().clone())
            return x0
        out = self.inner.sample(GuiderProxy(model_wrap, fn), sigmas, extra_args, callback, noise, latent_image, denoise_mask, disable_pbar)
        parts = list(split(out, shapes))
        self.D, self.x = D, parts[0].detach().clone()
        if self.gamma is None or parts[0].ndim < 4:
            return out
        if float(sigmas[-1]) > 1e-6:
            print(f"{LOG} the run stops before the last step, so nothing is corrected.")
            return out
        if self.steps and self.steps != len(D):
            print(f"{LOG} '{self.name}' was calibrated for {self.steps} steps, this run has {len(D)}: the correction may not fit.")
        fixed = apply(parts[0], D, self.gamma, self.a)
        if self.strength != 1.0:
            fixed = parts[0] + self.strength * (fixed - parts[0])
        if denoise_mask is not None:
            m = split(denoise_mask, shapes)[0]
            fixed = parts[0] + m * (fixed - parts[0])
        print(f"{LOG} '{self.name}': corrected the last latent by {100 * float((fixed - parts[0]).norm() / parts[0].norm().clamp_min(1e-9)):.1f}%")
        parts[0] = fixed.to(parts[0].dtype)
        return join(parts, out, shapes)


def save_pair(name, x, D, xt, seed):
    import safetensors.torch
    t = {"x": x, "target": xt, **{f"D{i:03d}": d for i, d in enumerate(D)}}
    safetensors.torch.save_file({k: v.contiguous().cpu() for k, v in t.items()},
                                os.path.join(folder(name), f"pair_{int(seed)}.safetensors"))


def load_pairs(name):
    import glob

    import safetensors.torch
    out = []
    for p in sorted(glob.glob(os.path.join(folder(name), "pair_*.safetensors"))):
        t = safetensors.torch.load_file(p)
        out.append((t["x"], [t[k] for k in sorted(t) if k.startswith("D")], t["target"]))
    return out


def calibrate(guider, sampler, sigmas, target_sigmas, latent, name, pairs=2, seed=0, fresh=True, vae=None, clip_vision=None, max_k=0):
    import glob

    import comfy.sample
    import comfy.nested_tensor
    if fresh:
        for p in glob.glob(os.path.join(folder(name), "pair_*.safetensors")):
            os.remove(p)
    lat = latent["samples"]
    for j in range(pairs):
        s = seed + j
        noise = (comfy.nested_tensor.NestedTensor([comfy.sample.prepare_noise(t, s) for t in lat.tensors]) if getattr(lat, "is_nested", False)
                 else comfy.sample.prepare_noise(lat, s))
        few, many = Encore(sampler), Encore(sampler)
        guider.sample(noise, lat, few, sigmas, denoise_mask=latent.get("noise_mask"), seed=s)
        guider.sample(noise, lat, many, target_sigmas, denoise_mask=latent.get("noise_mask"), seed=s)
        save_pair(name, few.x, few.D, many.x, s)
    data = load_pairs(name)
    shape = data[-1][0].shape
    keep = [p for p in data if p[0].shape == shape and len(p[1]) == len(data[-1][1])]
    feats, kind = latent_features, "latent statistics"
    if vae is not None and clip_vision is not None:
        fmt = guider.model_patcher.model
        kind = "CLIP vision features of decoded frames"

        def feats(x):
            im = vae.decode(fmt.process_latent_out(x.float()))
            im = im.reshape(-1, *im.shape[-3:])
            im = im[torch.linspace(0, len(im) - 1, min(len(im), 4)).round().long()]
            return clip_vision.encode_image(im)["image_embeds"].double().mean(0).flatten().cpu()
    gamma, a, rep = fit(keep, feats, max_k=max_k)
    rec = {"gamma": gamma, "a": a, "steps": len(keep[0][1]), "pairs": len(keep), "features": kind, "shape": list(shape)}
    with open(os.path.join(folder(name), "encore.json"), "w") as f:
        json.dump(rec, f, indent=1)
    rep = f"ENCORE '{name}' ({kind})\n" + rep + (f"\n{len(data) - len(keep)} saved pair(s) of another size or step count were left out" if len(data) > len(keep) else "")
    print(f"{LOG} {rep}")
    return rep


def load(name):
    p = os.path.join(folder(name), "encore.json")
    if not os.path.exists(p):
        raise ValueError(f"{LOG} no calibration '{name}' yet. Run ENCORE Calibrate with that name first.")
    with open(p) as f:
        return json.load(f)
