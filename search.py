# search.py
#
# Shared parts of the test-time search samplers.
#
#   DraftCache     "explore cheap, commit full" (CachedSearch, arXiv 2607.23159):
#                  an EasyCache-style step cache around the guider, used only
#                  while candidates are explored. While the input has moved
#                  less than `threshold` (accumulated relative change) since
#                  the last real call, the model output is predicted as
#                  x + (x0_ref - x_ref). First/last steps are always computed.
#                  The winner is then re-run without the cache from its own
#                  seed (and its recorded recycle noise), so the delivered
#                  sample is exactly the full-compute sample of that path.
#   Recycler       GEARS candidate recycling (arXiv 2608.29322): candidates
#                  that lose a ranking are not thrown away. Their x0 is
#                  re-noised to the current noise level with fresh noise and
#                  they continue with a repaired prompt: a fixed repair
#                  conditioning, or one written by the model's own VLM text
#                  encoder (Qwen3.5 for MOSS, Gemma 3 for LTX-2, Qwen3-VL for
#                  Qwen-Image 2.1 / H3) after it looks at the loser.
#   NRSMCSampler   Noise-Rejuvenated SMC (arXiv 2610.25479): N particles,
#                  reward-tilted (max) potentials, adaptive multinomial
#                  resampling, and rejuvenation x = (1-s) x0[ancestor] + s eps.
#                  Optional recycling of the particles resampling would drop.

import contextlib
import math

import torch

import comfy.sampler_helpers
import comfy.samplers

LOG = "[ZLD][Search]"


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------

def sigma_index(sigmas, s, tol=1e-5):
    for i in range(len(sigmas) - 1):
        if float(sigmas[i]) <= s + tol:
            return i
    return len(sigmas) - 2


def guider_of(model_wrap):
    return getattr(model_wrap, "guider", model_wrap)


def process_cond(guider, cond, x_like, latent_image, denoise_mask, seed):
    """Process a raw CONDITIONING for the guider's model at sample time (positive slot)."""
    shapes = getattr(guider.inner_model, "latent_shapes", None)
    conds = {"positive": comfy.sampler_helpers.convert_cond(cond)}
    lat = latent_image if latent_image is not None else torch.zeros_like(x_like)
    out = comfy.samplers.process_conds(guider.inner_model, x_like, conds, x_like.device, lat, denoise_mask, seed,
                                       latent_shapes=shapes)
    return out["positive"]


@contextlib.contextmanager
def positive_as(guider, processed):
    if processed is None:
        yield
        return
    g = guider_of(guider)
    old = g.conds.get("positive")
    g.conds["positive"] = processed
    try:
        yield
    finally:
        g.conds["positive"] = old


def renoise(ms, sigma, x0, eps):
    s = sigma.reshape(1) if isinstance(sigma, torch.Tensor) else torch.tensor([float(sigma)])
    return ms.noise_scaling(s.to(x0.device), eps, x0)


def fresh_noise(like, seed):
    gen = torch.Generator(device="cpu").manual_seed(int(seed) & 0xFFFFFFFFFFFF)
    return torch.randn(like.shape, generator=gen, dtype=torch.float32).to(like.device, like.dtype)


# ----------------------------------------------------------------------------
# DraftCache
# ----------------------------------------------------------------------------

class DraftCache:
    """Proxy for the guider (model_wrap) that skips model calls EasyCache-style."""

    def __init__(self, model_wrap, sigmas, threshold, warm=0.1, cool=0.1):
        self.guider = model_wrap
        self.sigmas = sigmas
        self.tau = float(threshold)
        n = len(sigmas) - 1
        self.warm = max(1, int(math.ceil(n * warm)))
        self.cool = max(1, int(math.ceil(n * cool)))
        self.n = n
        self.calls = 0
        self.skipped = 0
        self.reset()

    def reset(self):
        self.x_ref = None
        self.delta = None
        self.acc = 0.0

    def __getattr__(self, name):
        return getattr(self.guider, name)

    def __call__(self, x, sigma, *args, **kwargs):
        s = float(sigma.flatten()[0]) if isinstance(sigma, torch.Tensor) else float(sigma)
        i = sigma_index(self.sigmas, s)
        self.calls += 1
        must = i < self.warm or i >= self.n - self.cool or self.tau <= 0
        if not must and self.x_ref is not None and self.x_ref.shape == x.shape:
            self.acc += float((x - self.x_ref).float().norm() / self.x_ref.float().norm().clamp_min(1e-8))
            if self.acc <= self.tau:
                self.skipped += 1
                return x + self.delta
        out = self.guider(x, sigma, *args, **kwargs)
        self.x_ref = x.detach().clone()
        self.delta = (out - x).detach()
        self.acc = 0.0
        return out


# ----------------------------------------------------------------------------
# Recycler (GEARS)
# ----------------------------------------------------------------------------

REPAIR_TEMPLATE = (
    "You repair prompts for an image/video generator. The attached picture was generated from the prompt below "
    "and ranked low. Stage focus: {focus}.\n"
    "Prompt: \"{prompt}\"\n"
    "1) In one sentence, say what is wrong with respect to the focus or what in the prompt is missing.\n"
    "2) Rewrite the prompt. Keep every subject, attribute, action and the scene; do not add new objects; add "
    "concrete, visually checkable wording that fixes the problem. At most 80 words.\n"
    "Answer with the rewritten prompt only, on one line starting with PROMPT:")
FOCUS_HIGH = "composition, layout and motion (subjects, positions, counts, movement)"
FOCUS_LOW = "visual detail (sharpness, textures, anatomy, artifacts, lighting)"


class Recycler:
    """GEARS recycling settings, shared by the search samplers (ZLD_RECYCLER)."""

    def __init__(self, count, mode, repair_positive=None, clip=None, vae=None, prompt="", max_tokens=160,
                 sigma_split=0.5, steer_k=1, log_tag=""):
        self.log_tag = str(log_tag or "")
        self.events = []                      # repair attempts since the last flush (run log)
        self.count = int(count)
        self.steer_k = int(steer_k)
        self.mode = mode                      # "re-noise only" / "repair conditioning" / "VLM repair"
        self.repair_positive = repair_positive
        self.clip = clip
        self.vae = vae
        self.prompt = prompt
        self.max_tokens = int(max_tokens)
        self.sigma_split = sigma_split
        self.log = []

    def flush_log(self, host=""):
        """Called by the search sampler at the end of its run: one run-log row with the repair attempts."""
        ev, self.events = self.events, []
        if not self.log_tag:
            return
        from .runlog import emit
        ok = sum(1 for e in ev if e.get("ok"))
        emit(self.log_tag, "SearchRecycler", f"{LOG}[Recycle] {ok} of {len(ev)} prompt repairs succeeded"
             + (f" (host {host})" if host else ""),
             metrics={"repairs": len(ev), "repairs_ok": ok}, events=ev,
             settings={"count": self.count, "mode": self.mode, "max_tokens": self.max_tokens,
                       "sigma_split": self.sigma_split, "steer_k": self.steer_k, "host": host})

    def _image(self, model, x0, shapes):
        from .guidance_utils import split
        part = split(x0, shapes)[0]
        img = self.vae.decode(model.process_latent_out(part.float()))
        if img.ndim == 5:              # video: 4 keyframes side by side
            T = img.shape[1]
            idx = sorted(set(int(round(t)) for t in torch.linspace(0, T - 1, min(4, T)).tolist()))
            img = torch.cat([img[:, i] for i in idx], dim=2)
        return img[:1, :, :, :3]

    def repaired_cond(self, model, x0, shapes, sigma, seed):
        """Raw CONDITIONING for a recycled candidate, or None (keep the current prompt)."""
        if self.mode == "repair conditioning":
            return self.repair_positive
        if self.mode != "VLM repair":
            return None
        if self.clip is None or self.vae is None:
            raise ValueError("Recycler: VLM repair needs clip (the model's own text encoder) and vae.")
        focus = FOCUS_HIGH if sigma >= self.sigma_split else FOCUS_LOW
        text = REPAIR_TEMPLATE.format(focus=focus, prompt=self.prompt)
        img = self._image(model, x0, shapes)
        try:
            tokens = self.clip.tokenize(text, images=[img], skip_template=False)
        except TypeError:
            tokens = self.clip.tokenize(text, images=[img])
        new = ""
        try:
            ids = self.clip.generate(tokens, do_sample=False, max_length=self.max_tokens, seed=seed)
            ans = self.clip.decode(ids)
            if isinstance(ans, (list, tuple)):
                ans = ans[0]
            ans = ans.split("</think>")[-1]
            for line in ans.splitlines():
                if "PROMPT:" in line.upper():
                    new = line[line.upper().index("PROMPT:") + 7:].strip().strip('"')
                    break
            if not new:
                new = ans.strip().splitlines()[-1].strip().strip('"') if ans.strip() else ""
        except Exception as e:
            print(f"{LOG}[Recycle] the text encoder could not generate ({type(e).__name__}: {e}); "
                  f"recycling with the current prompt.")
            self.events.append({"sigma": float(sigma), "ok": False, "error": type(e).__name__})
            return None
        if not new:
            self.events.append({"sigma": float(sigma), "ok": False, "error": "empty answer"})
            return None
        self.log.append(new)
        self.events.append({"sigma": float(sigma), "ok": True, "prompt": new})
        print(f"{LOG}[Recycle] repaired prompt ({'high' if sigma >= self.sigma_split else 'low'} noise): {new[:160]!r}")
        return self.clip.encode_from_tokens_scheduled(self.clip.tokenize(new))


# ----------------------------------------------------------------------------
# NR-SMC
# ----------------------------------------------------------------------------

class NRSMCSampler(comfy.samplers.Sampler):
    """
    Euler flow sampler over N particles (run one after another, so peak memory is one
    normal run and batch-1 models work). At check steps:
        r_i  = max(score(x0_i), r_ancestor_i)          (max potential)
        logw = lam * r            (minus the accumulated log-weights at the last check)
        ESS  = 1 / sum(w^2); if ESS < ess_threshold * N: multinomial resampling
        x_i  = (1 - s') x0[a_i] + s' eps_i              (rejuvenation, every check)
    """

    def __init__(self, particles, lam, check_every, start, end, ess, rejuvenate, scorer, select, recycler=None,
                 motion_gate=None, steer_k=1, log_tag=""):
        self.log_tag = str(log_tag or "")
        self.N = int(particles)
        self.lam = float(lam)
        self.every = max(1, int(check_every))
        self.start, self.end = start, end
        self.ess = ess
        self.rejuvenate = rejuvenate
        self.scorer = scorer
        self.select = select
        self.recycler = recycler
        self.motion_gate = motion_gate
        self.steer_k = int(steer_k)

    def _score(self, model_wrap, x0, shapes):
        from .seed_search import Scorer
        if isinstance(self.scorer, Scorer):
            return self.scorer(x0, shapes, model_wrap.inner_model)
        from .events import score_with
        return score_with(self.scorer, model_wrap, x0, shapes)

    def sample(self, model_wrap, sigmas, extra_args, callback, noise, latent_image=None, denoise_mask=None,
               disable_pbar=False):
        from .guidance_utils import no_prefix_cache
        if self.recycler is not None:
            extra_args = dict(extra_args, model_options=no_prefix_cache(extra_args.get("model_options", {})))
        ms = model_wrap.inner_model.model_sampling
        shapes = getattr(model_wrap.inner_model, "latent_shapes", None)
        seed = int(extra_args.get("seed", 0) or 0)
        n = len(sigmas) - 1
        lat = latent_image if latent_image is not None else torch.zeros_like(noise)
        xs = []
        for i in range(self.N):
            z = noise if i == 0 else fresh_noise(noise, seed + 1000003 * i)
            xs.append(ms.noise_scaling(sigmas[0], z, lat, True))
        from .sampler_wrappers import masked
        model_wrap = masked(model_wrap, sigmas, noise, latent_image, denoise_mask)
        checks = sorted(set(k for k in range(n - 1) if (k + 1) % self.every == 0
                            and self.start <= k / max(1, n - 1) <= self.end))
        last_check = checks[-1] if checks else None
        r_run = [-math.inf] * self.N
        log_prod = [0.0] * self.N
        conds = [None] * self.N                       # processed repaired positive per particle
        wins = [None] * self.N                        # per-particle event windows (event repair)
        from .events import windows_as
        gen = torch.Generator(device="cpu").manual_seed(seed + 77)
        s_in = noise.new_ones([noise.shape[0]])
        stats = {"resample": 0, "checks": 0, "recycled": 0}
        events = []
        print(f"{LOG}[NR-SMC] {self.N} particles, {n} steps, checks at steps {checks}, lambda {self.lam}")
        for k in range(n):
            s, s_next = sigmas[k], sigmas[k + 1]
            x0s = []
            for i in range(self.N):
                with positive_as(model_wrap, conds[i]), windows_as(model_wrap, wins[i]):
                    x0 = model_wrap(xs[i], s * s_in, **extra_args)
                x0s.append(x0)
                if i == 0 and callback is not None:
                    callback(k, x0, xs[0], n)
                xs[i] = x0 if float(s_next) == 0 else xs[i] + (float(s_next) - float(s)) * (xs[i] - x0) / float(s)
            if k not in checks or float(s_next) == 0:
                continue
            stats["checks"] += 1
            raw = [self._score(model_wrap, x0s[i], shapes) for i in range(self.N)]
            r = [max(raw[i], r_run[i]) for i in range(self.N)]
            r_sel = r
            if self.motion_gate is not None and self.N > 1:
                # gated particles get no weight (the max-potential record keeps their real score)
                r_sel, _ = self.motion_gate.apply(r, x0s, shapes)
            logw = [self.lam * r_sel[i] - (log_prod[i] if k == last_check else 0.0) for i in range(self.N)]
            lw = torch.tensor(logw, dtype=torch.float64)
            w = torch.softmax(lw, 0)
            ess = float(1.0 / (w ** 2).sum())
            events.append({"step": k + 1, "sigma": float(s_next), "ess": ess, "scores": list(raw),
                           "resampled": ess < self.ess * self.N})
            if ess < self.ess * self.N:
                idx = torch.multinomial(w.float(), self.N, replacement=True, generator=gen).tolist()
                stats["resample"] += 1
                dropped = [i for i in range(self.N) if i not in idx]
                if self.recycler is not None and self.recycler.count > 0 and dropped:
                    # GEARS: the best dropped particles keep their own x0 and come back repaired
                    order = sorted(dropped, key=lambda i: -raw[i])[:self.recycler.count]
                    counts = {}
                    for a in idx:
                        counts[a] = counts.get(a, 0) + 1
                    for j, d in enumerate(order):
                        # replace one duplicate slot of the most copied ancestor
                        dup = max(counts, key=lambda a: counts[a])
                        if counts[dup] <= 1:
                            break
                        slot = [p for p, a in enumerate(idx) if a == dup][-1]
                        idx[slot] = d
                        counts[dup] -= 1
                        rc = self.recycler.repaired_cond(model_wrap.inner_model, x0s[d], shapes, float(s_next),
                                                         seed + k)
                        conds_new = process_cond(model_wrap, rc, xs[d], latent_image, denoise_mask, seed) \
                            if rc is not None else None
                        conds[d] = conds_new if conds_new is not None else conds[d]
                        if getattr(self.recycler, "event_repair", False) and hasattr(self.scorer, "repaired_windows"):
                            w_new = self.scorer.repaired_windows(model_wrap, x0s[d])
                            if w_new is not None:
                                wins[d] = w_new
                        stats["recycled"] += 1
                r_run = [r[a] for a in idx]
                log_prod = [log_prod[a] + logw[a] for a in idx]
                x0s = [x0s[a] for a in idx]
                conds = [conds[a] for a in idx]
                wins = [wins[a] for a in idx]
                print(f"{LOG}[NR-SMC] step {k + 1}/{n}: ESS {ess:.2f} < {self.ess * self.N:.2f}, resampled -> {idx}")
                events[-1]["ancestors"] = list(idx)
            else:
                r_run = r
            if self.rejuvenate:
                from .steered_noise import pick_diverse
                chosen = {}
                for i in range(self.N):
                    grp = chosen.setdefault(id(x0s[i]), [])
                    if self.steer_k > 1:
                        # zero-call steered noise: copies of the same ancestor take noise draws that point away
                        # from each other, so resampled duplicates spread out instead of retracing one path
                        eps = pick_diverse(xs[i], self.steer_k, gen, grp, shapes)
                    else:
                        eps = torch.randn(xs[i].shape, generator=gen, dtype=torch.float32).to(xs[i].device, xs[i].dtype)
                    grp.append(eps)
                    xs[i] = renoise(ms, s_next, x0s[i], eps)
        final = [self._score(model_wrap, xs[i], shapes) for i in range(self.N)] if self.N > 1 else [0.0]
        best = max(range(self.N), key=lambda i: final[i])
        msg = (f"{LOG}[NR-SMC] {stats['checks']} checks, {stats['resample']} resamplings, {stats['recycled']} "
               f"recycled; final scores " + ", ".join(f"{v:.4f}" for v in final) + f" -> particle {best}")
        print(msg)
        if self.log_tag:
            from .runlog import emit
            esss = [e["ess"] for e in events]
            emit(self.log_tag, "NRSMCSampler", msg, events=events,
                 metrics={"particles": self.N, "steps": n, "checks": stats["checks"], "resamplings": stats["resample"],
                          "recycled": stats["recycled"], "best_particle": best, "best_final_score": float(final[best]),
                          "mean_final_score": float(sum(final) / len(final)),
                          "min_ess": min(esss) if esss else None},
                 settings={"lambda": self.lam, "check_every": self.every, "start": self.start, "end": self.end,
                           "ess_threshold": self.ess, "rejuvenate": self.rejuvenate, "select": self.select,
                           "steer_k": self.steer_k, "scorer": getattr(self.scorer, "kind", "custom")},
                 final_scores=[float(v) for v in final])
        if self.recycler is not None and hasattr(self.recycler, "flush_log"):
            self.recycler.flush_log("NRSMCSampler")
        if self.select == "all particles (batch)" and self.N > 1 and not getattr(xs[0], "is_nested", False):
            out = torch.cat(xs)
        else:
            out = xs[best]
        return ms.inverse_noise_scaling(sigmas[-1:].to(out.device), out)
