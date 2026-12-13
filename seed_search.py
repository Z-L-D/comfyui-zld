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

SCHEDULES = ["PSP (25% / 50%)", "TTSnap (every 20%)", "Best-of-N (score at the end)", "LiveSeed early exits (10% / 20%)"]
SCORERS = ["latent detail", "decoded detail", "clip vision reference", "attention entropy (LiveSeed)"]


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
    elif schedule.startswith("LiveSeed"):
        fr = [0.1, 0.2]
    elif schedule.startswith("Best-of-N"):
        fr = []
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
    def __init__(self, inner, candidates, schedule, keep_ratio, scorer, cache_threshold=0.0, commit=True,
                 recycler=None, motion_gate=None):
        super().__init__(inner)
        self.motion_gate = motion_gate
        self.n0 = int(candidates)
        self.schedule = schedule
        self.keep_ratio = keep_ratio
        self.scorer = scorer
        self.tau = float(cache_threshold)
        self.commit = commit
        self.recycler = recycler
        from .liveseed import LiveSeedScorer
        self.liveseed = scorer if isinstance(scorer, LiveSeedScorer) else None
        self._rec = None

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

    def _score_pool(self, model_wrap, cands, end, sigmas, shapes):
        if self.liveseed is not None:
            sc = self.liveseed.score_pool(self._rec, [c["id"] for c in cands], end - 1 if end > 0 else 0, sigmas)
        else:
            sc = [self._score(model_wrap, c["x0"], shapes) for c in cands]
        if self.motion_gate is not None and len(cands) > 1:
            sc, _ = self.motion_gate.apply(sc, [c.get("x0") for c in cands], shapes)
        return sc

    def _score(self, model_wrap, x0, shapes):
        if isinstance(self.scorer, Scorer):
            return self.scorer(x0, shapes, model_wrap.inner_model)
        from .events import score_with
        return score_with(self.scorer, model_wrap, x0, shapes)

    def _segment(self, model_wrap, c, sigmas, start, end, extra_args, latent_image, denoise_mask, callback,
                 disable_pbar, seed, cached):
        from .search import positive_as
        from .events import windows_as
        ea = dict(extra_args)
        ea["seed"] = seed + c["id"]
        store = {}
        mw = c["cache"] if cached and c.get("cache") is not None else model_wrap
        if self._rec is not None:
            self._rec.set_candidate(c["id"])
        with positive_as(model_wrap, c.get("cond")), windows_as(model_wrap, c.get("windows")):
            x = self._run(mw, sigmas[start:end + 1], ea, c["x"], latent_image, denoise_mask, start == 0 and not c.get("restarted"),
                          store, callback, start, disable_pbar)
        c["restarted"] = False
        return x, store.get("x0", x)

    def sample(self, model_wrap, sigmas, extra_args, callback, noise, latent_image=None, denoise_mask=None,
               disable_pbar=False):
        from .search import DraftCache, fresh_noise, renoise, process_cond
        from .guidance_utils import no_prefix_cache
        if self.recycler is not None or self.tau > 0:
            # different prompts / skipped calls per candidate: Qwen-Image 2.1's prefix cache can't follow them
            extra_args = dict(extra_args, model_options=no_prefix_cache(extra_args.get("model_options", {})))
        total = len(sigmas) - 1
        if self.liveseed is not None:
            last_exit = max([e for e, _ in _segments(total, self.schedule, self.n0, self.keep_ratio)[:-1]] or [total])
            self._rec = self.liveseed.recorder(max(0, last_exit - 1))
            extra_args = dict(extra_args, model_options=self._rec.install(no_prefix_cache(extra_args.get("model_options", {}))))
            if self.tau > 0:
                print(f"{LOG} LiveSeed scorer with the draft cache: skipped calls record no readings")
        seed = int(extra_args.get("seed", 0) or 0)
        shapes = getattr(model_wrap.inner_model, "latent_shapes", None)
        ms = model_wrap.inner_model.model_sampling
        cached = self.tau > 0
        cands = []
        for i in range(self.n0):
            if i == 0:
                z = noise
            else:
                gen = torch.Generator(device="cpu").manual_seed(seed + 1000003 * i)
                z = torch.randn(noise.shape, generator=gen, dtype=torch.float32).to(noise.device, noise.dtype)
            cands.append({"id": i, "x": z, "z0": z, "score": None, "events": [], "cond": None,
                          "cache": DraftCache(model_wrap, sigmas, self.tau) if cached else None})
        pts = _segments(total, self.schedule, self.n0, self.keep_ratio)
        print(f"{LOG} {self.n0} candidates, schedule {self.schedule}: prune points {pts}, scorer {getattr(self.scorer, 'kind', 'custom')}"
              + (f", draft cache {self.tau}" if cached else "") + (f", recycle {self.recycler.count}/prune ({self.recycler.mode})" if self.recycler else ""))
        start = 0
        for end, keep in pts:
            for c in cands:
                c["x"], c["x0"] = self._segment(model_wrap, c, sigmas, start, end, extra_args, latent_image,
                                                denoise_mask, callback if c is cands[0] and not cached else None,
                                                disable_pbar, seed, cached)
            if end < total or len(cands) > 1:
                for c, sc in zip(cands, self._score_pool(model_wrap, cands, end, sigmas, shapes)):
                    c["score"] = sc
                cands.sort(key=lambda c: -c["score"])
                print(f"{LOG} step {end}/{total}: " + ", ".join(f"#{c['id']}={c['score']:.4f}" for c in cands)
                      + f" -> keep {keep}")
                kept, pruned = cands[:keep], cands[keep:]
                if self.recycler is not None and end < total and pruned:
                    s_end = float(sigmas[end])
                    for j, c in enumerate(pruned[:self.recycler.count]):
                        eps = fresh_noise(c["x"], seed + 7919 * (c["id"] + 1) + end)
                        if getattr(self.recycler, "steer_k", 1) > 1 and kept and all("x0" in k for k in kept):
                            # zero-call steered noise: the loser's fresh noise is picked (per site, best of K)
                            # toward the winners' mean x0, so it re-enters near what is working
                            from .steered_noise import pick_toward
                            gen = torch.Generator(device="cpu").manual_seed(seed + 7919 * (c["id"] + 1) + end)
                            win = torch.stack([k["x0"].float() for k in kept[:keep]]).mean(0)
                            eps = pick_toward(c["x"], self.recycler.steer_k, gen, win - c["x0"].float(), shapes=shapes)
                        if getattr(self.recycler, "event_repair", False) and hasattr(self.scorer, "repaired_windows"):
                            # event repair: this candidate's event windows move against the timing error the
                            # verifier measured on it
                            w = self.scorer.repaired_windows(model_wrap, c["x0"])
                            if w is not None:
                                c["windows"] = w
                                print(f"{LOG} event repair #{c['id']}: windows " + ", ".join(f"{a:.2f}-{b:.2f}" for a, b in w))
                        raw = self.recycler.repaired_cond(model_wrap.inner_model, c["x0"], shapes, s_end, seed + end)
                        if raw is not None:
                            c["cond"] = process_cond(model_wrap, raw, c["x"], latent_image, denoise_mask, seed)
                        c["x"] = renoise(ms, sigmas[end], c["x0"], eps)
                        c["events"].append((end, eps, c["cond"], c.get("windows")))
                        if c["cache"] is not None:
                            c["cache"].reset()
                        print(f"{LOG} recycled #{c['id']} at step {end} (sigma {s_end:.3f})")
                        kept.append(c)
                cands = kept
            for c in cands:
                c.pop("x0", None)
            start = end
        best = cands[0]
        x = best["x"]
        if cached:
            calls = sum(c["cache"].calls for c in cands if c["cache"])
            print(f"{LOG} draft cache skipped {sum(c['cache'].skipped for c in cands if c['cache'])} model calls")
            if self.commit:
                x = self._replay(model_wrap, best, sigmas, extra_args, latent_image, denoise_mask, callback,
                                 disable_pbar, seed)
                print(f"{LOG} committed: re-ran candidate #{best['id']} without the cache")
        print(f"{LOG} winner: candidate #{best['id']} (seed offset {best['id']})")
        if self.recycler is not None and hasattr(self.recycler, "flush_log"):
            self.recycler.flush_log("SeedPruningSampler")
        self._rec = None
        return ms.inverse_noise_scaling(sigmas[-1:].to(x.device), x)

    def _replay(self, model_wrap, best, sigmas, extra_args, latent_image, denoise_mask, callback, disable_pbar, seed):
        from .search import renoise
        ms = model_wrap.inner_model.model_sampling
        total = len(sigmas) - 1
        c = {"id": best["id"], "x": best["z0"], "cond": None, "cache": None, "windows": None}
        start = 0
        for end, eps, cond, wins in list(best["events"]) + [(total, None, None, None)]:
            c["x"], x0 = self._segment(model_wrap, c, sigmas, start, end, extra_args, latent_image, denoise_mask,
                                       callback, disable_pbar, seed, False)
            if eps is not None:
                c["x"] = renoise(ms, sigmas[end], x0, eps)
                c["cond"] = cond
                c["windows"] = wins
            start = end
        return c["x"]
