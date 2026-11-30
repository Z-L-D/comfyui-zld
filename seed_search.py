# seed_search.py
#
# Seed Pruning Sampler: test-time search over starting seeds with early
# pruning. Two published schedules:
#
#   PSP (Progressive Seed Pruning, arXiv 2607.21591):
#       start 2N seeds, score the predicted x0 at 25% of the steps and keep N,
#       score again at 50% and keep N/2, finish those and keep the best.
#   TTSnap / DOG-Trim (arXiv 2511.22242):
#       score every 20% of the steps and keep the top keep_ratio (0.5).
#
# Candidates run one after another (MiniMax H3 is batch-1, and it keeps peak
# memory equal to one normal run). Each surviving candidate is continued from
# its own x_t; the wrapped sampler is restarted at each prune point, so a
# multistep sampler loses its history there (euler / res_2s style samplers are
# unaffected). Repel (DOG-Trim's batch token repulsion) is not included.
#
# Scorers are proxies for the paper's reward models (ImageReward / HPS, which
# ComfyUI does not ship): latent detail, decoded detail, or CLIP-vision
# similarity to a reference image.

import torch
import torch.nn.functional as F

from .sampler_wrappers import WrappedSampler
from .guidance_utils import split

LOG = "[ZLD][SeedPruning]"

SCHEDULES = ["PSP (25% / 50%)", "TTSnap (every 20%)"]
SCORERS = ["latent detail", "decoded detail", "clip vision reference"]


def _laplacian_energy(t):
    """Mean |Laplacian| over the site dims of [B, C, *sites], normalised by the std. -> [B]"""
    t = t.float()
    nd = t.ndim - 2
    if nd <= 0:
        return t.reshape(t.shape[0], -1).std(1)
    b = t.shape[0]
    if nd == 1:
        lap = t[..., 2:] + t[..., :-2] - 2 * t[..., 1:-1]
    else:
        h = t.reshape(b, -1, *t.shape[-2:])
        lap = (h[..., 1:-1, 2:] + h[..., 1:-1, :-2] + h[..., 2:, 1:-1] + h[..., :-2, 1:-1] - 4 * h[..., 1:-1, 1:-1])
    e = lap.abs().reshape(b, -1).mean(1)
    return e / t.reshape(b, -1).std(1).clamp_min(1e-6)


class Scorer:
    def __init__(self, kind, model=None, vae=None, clip_vision=None, reference=None):
        self.kind = kind
        self.model = model
        self.vae = vae
        self.clip_vision = clip_vision
        self.ref_emb = None
        if kind == "clip vision reference":
            if clip_vision is None or reference is None:
                raise ValueError("clip vision reference scorer needs clip_vision and reference_image")
            if vae is None:
                raise ValueError("clip vision reference scorer needs vae (to decode the candidates)")
            self.ref_emb = self._embed(reference)
        if kind == "decoded detail" and vae is None:
            raise ValueError("decoded detail scorer needs vae")

    def _embed(self, image):
        out = self.clip_vision.encode_image(image[:, :, :, :3])
        e = out.image_embeds if getattr(out, "image_embeds", None) is not None else out["image_embeds"]
        return F.normalize(e.float().mean(0, keepdim=True), dim=-1)

    def _decode(self, x0_part):
        lat = self.model.process_latent_out(x0_part.float())
        img = self.vae.decode(lat)
        if img.ndim == 5:   # video VAE -> [B, T, H, W, C]; score the middle frame
            img = img[:, img.shape[1] // 2]
        return img

    def __call__(self, x0, shapes, model=None):
        if model is not None:
            self.model = model
        part = split(x0, shapes)[0]   # video for AV latents
        if self.kind == "latent detail":
            return float(_laplacian_energy(part)[0])
        img = self._decode(part)
        if self.kind == "decoded detail":
            g = img[..., :3].float().mean(-1)[:, None]
            return float(_laplacian_energy(g)[0])
        e = self._embed(img)
        return float((e * self.ref_emb).sum())


def _segments(total, schedule, n0, keep_ratio):
    """[(end_step, keep_count)] prune points; the final segment keeps 1."""
    pts = []
    if schedule.startswith("PSP"):
        fr = [0.25, 0.5]
    else:
        fr = [0.2, 0.4, 0.6, 0.8]
    n = n0
    for f in fr:
        e = int(round(f * total))
        if e <= 0 or e >= total or n <= 1:
            continue
        n = max(1, int(round(n * keep_ratio)))
        if pts and pts[-1][0] == e:
            pts[-1] = (e, n)
        else:
            pts.append((e, n))
    pts.append((total, 1))
    return pts


class SeedPruningSampler(WrappedSampler):
    def __init__(self, inner, candidates, schedule, keep_ratio, scorer):
        super().__init__(inner)
        self.n0 = int(candidates)
        self.schedule = schedule
        self.keep_ratio = keep_ratio
        self.scorer = scorer

    def _run(self, model_wrap, sig, extra_args, x_start, latent_image, denoise_mask, first, store, callback, offset,
             disable_pbar):
        ms = model_wrap.inner_model.model_sampling
        lat = latent_image if latent_image is not None else torch.zeros_like(x_start)
        if first:
            noise_in = x_start
        else:
            s0 = sig[0:1].to(x_start.device)
            base = ms.noise_scaling(s0, torch.zeros_like(x_start), lat)
            f = ms.noise_scaling(s0, torch.ones_like(x_start), torch.zeros_like(x_start))
            noise_in = (x_start - base) / f
        total = len(sig) - 1

        def cb(step, x0, x, tot):
            store["x0"] = x0
            if callback is not None:
                callback(step + offset, x0, x, tot)

        y = self.inner.sample(model_wrap, sig, extra_args, cb, noise_in, lat, denoise_mask, disable_pbar)
        g = ms.inverse_noise_scaling(sig[-1:].to(y.device), torch.ones_like(y))
        return y / g

    def sample(self, model_wrap, sigmas, extra_args, callback, noise, latent_image=None, denoise_mask=None,
               disable_pbar=False):
        total = len(sigmas) - 1
        seed = int(extra_args.get("seed", 0) or 0)
        shapes = getattr(model_wrap.inner_model, "latent_shapes", None)
        cands = []
        for i in range(self.n0):
            if i == 0:
                z = noise
            else:
                gen = torch.Generator(device="cpu").manual_seed(seed + 1000003 * i)
                z = torch.randn(noise.shape, generator=gen, dtype=torch.float32).to(noise.device, noise.dtype)
            cands.append({"id": i, "x": z, "score": None})
        pts = _segments(total, self.schedule, self.n0, self.keep_ratio)
        print(f"{LOG} {self.n0} candidates, schedule {self.schedule}: prune points {pts}, scorer {getattr(self.scorer, "kind", "custom")}")
        start = 0
        for end, keep in pts:
            sig = sigmas[start:end + 1]
            for c in cands:
                ea = dict(extra_args)
                ea["seed"] = seed + c["id"]
                store = {}
                c["x"] = self._run(model_wrap, sig, ea, c["x"], latent_image, denoise_mask, start == 0, store,
                                   callback if c is cands[0] else None, start, disable_pbar)
                c["x0"] = store.get("x0", c["x"])
            if end < total or len(cands) > 1:
                for c in cands:
                    c["score"] = (self.scorer(c["x0"], shapes, model_wrap.inner_model) if isinstance(self.scorer, Scorer)
                                  else self.scorer(c["x0"], shapes))
                cands.sort(key=lambda c: -c["score"])
                print(f"{LOG} step {end}/{total}: " + ", ".join(f"#{c['id']}={c['score']:.4f}" for c in cands)
                      + f" -> keep {keep}")
                cands = cands[:keep]
            for c in cands:
                c.pop("x0", None)
            start = end
        best = cands[0]
        print(f"{LOG} winner: candidate #{best['id']} (seed offset {best['id']})")
        ms = model_wrap.inner_model.model_sampling
        return ms.inverse_noise_scaling(sigmas[-1:].to(best["x"].device), best["x"])
