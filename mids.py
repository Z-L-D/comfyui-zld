# mids.py
#
# MIDS: Diffusion Test-Time Scaling via Memory-Induced Sampling and Detail-Sensitive Reward
# (Huang, Liang, Yin, Huang; arXiv 2612.14244, AAAI 2027; repo HuangYNing/MIDS, code not released yet).
#
#   NoiseBank   RANP, Retrieval-Augmented Noise Proposal. A memory of prompts, each with its Top-L
#               (initial noise, reward) pairs. For a new prompt q the most similar stored prompts are
#               retrieved and every stored pair becomes a component of an isotropic Gaussian mixture:
#                   a_k = s_k * phi(r_k)                 s_k prompt relevance, phi = min-max of the reward
#                                                         inside the retrieved set
#                   w_k = a_k / sum_j a_j                (paper Eq. 4)
#                   sigma_k = sigma_min + (sigma_max - sigma_min)(1 - abar_k), abar = min-max of a
#                   z_T ~ sum_k w_k N(z_k, sigma_k^2 I)
#               Online update: the accepted noise z* with reward R* goes to the most similar entry when
#               sim > tau_m (keep the L best), else it starts a new entry.
#
#   DSRE        Detail-Sensitive Reward Evaluation, used for branch selection in t in [0.15, 0.5]:
#                   D_t = mean_c |x0_t - x0_{t+dt}| + lambda_e * mean_c (|d_h x0_t| + |d_w x0_t|)
#                   M_t = local average of the high-response locations of D_t (soft mask)
#                   eps_base = (z_t - (1 - s) x0_t) / s, eps~ = refreshed eps_base
#                   z~ = (1 - s) x0_t + s eps~,  z_mix = (1 - M) z_t + M z~
#                   S = (1 - lambda_s) R(x0(z~)) + lambda_s R(x0(z_mix))
#               K branches (paper default 4); the best branch replaces the base state when its score beats
#               the base score R(x0_t).
#
# The paper leaves these unspecified (deferred to a supplement that is not public); the values used here are
# this pack's choices and are all exposed: the prompt embedding and similarity (cosine of the pooled text
# embedding when the model provides one, else of the mean token embedding), retrieval size, L, tau_m,
# sigma_min / sigma_max, lambda_e, lambda_s, the mask quantile and smoothing kernel, dt (one step), and how
# eps~ is refreshed (eps~ = sqrt(1 - eta^2) eps_base + eta z). The reward is one of the pack's local scorers
# (the paper uses ImageReward, which ComfyUI does not ship). The paper does not renormalise mixture samples;
# "variance preserving" divides by sqrt(1 + sigma_k^2) so the noise stays unit variance (off by default).

import json
import math
import os
import re
import time

import torch
import torch.nn.functional as F

import comfy.samplers

from .guidance_utils import split
from .sampler_wrappers import WrappedSampler

LOG = "[ZLD][MIDS]"
BANK_VERSION = 1
MAX_ENTRIES = 4096


# ----------------------------------------------------------------------------
# prompt key
# ----------------------------------------------------------------------------

def prompt_key(cond):
    """Unit vector for a CONDITIONING (raw [[t, {..}]] or converted [{'cross_attn': t, ...}]).
    Returns (vector float32 cpu, kind) or (None, None). kind = 'pooled:<dim>' or 'tokens:<dim>'."""
    if not cond:
        return None, None
    vecs, kinds = [], []
    for c in cond:
        if isinstance(c, dict):
            t, d = c.get("cross_attn", None), c
        else:
            t, d = c[0], c[1]
        pooled = d.get("pooled_output", None) if isinstance(d, dict) else None
        if pooled is not None and torch.is_tensor(pooled) and pooled.numel() > 0:
            v = pooled.float().reshape(pooled.shape[0], -1).mean(0)
            kinds.append(f"pooled:{v.numel()}")
        elif torch.is_tensor(t) and t.numel() > 0:
            tt = t.float()
            v = tt.reshape(-1, tt.shape[-1]).mean(0)
            kinds.append(f"tokens:{v.numel()}")
        else:
            continue
        vecs.append(v.cpu())
    if not vecs or len(set(kinds)) != 1:
        if vecs:
            vecs, kinds = vecs[:1], kinds[:1]
        else:
            return None, None
    v = torch.stack(vecs).mean(0)
    return F.normalize(v, dim=0), kinds[0]


# ----------------------------------------------------------------------------
# bank storage: output/zld_noisebank/<name>/index.json + e<id>.safetensors (never pickle)
# ----------------------------------------------------------------------------

def _safe(name):
    s = re.sub(r"[^A-Za-z0-9._-]", "_", (name or "").strip())[:80].strip(".")
    return s or "default"


def bank_root():
    try:
        import folder_paths
        base = folder_paths.get_output_directory()
    except Exception:
        base = os.path.join(os.getcwd(), "output")
    return os.path.join(base, "zld_noisebank")


class NoiseBank:
    def __init__(self, name):
        self.name = _safe(name)
        self.dir = os.path.join(bank_root(), self.name)
        self.index = {"version": BANK_VERSION, "next_id": 0, "entries": []}
        self._cache = {}
        p = os.path.join(self.dir, "index.json")
        if os.path.exists(p):
            try:
                with open(p, "r", encoding="utf-8") as f:
                    self.index = json.load(f)
            except Exception as e:
                print(f"{LOG} could not read {p}: {e}; starting an empty bank")

    # -- io --
    def _file(self, eid):
        return os.path.join(self.dir, f"e{int(eid)}.safetensors")

    def _load(self, e):
        eid = int(e["id"])
        if eid not in self._cache:
            from safetensors.torch import load_file
            self._cache[eid] = load_file(self._file(eid))
        return self._cache[eid]

    def _save_entry(self, e, tensors):
        from safetensors.torch import save_file
        os.makedirs(self.dir, exist_ok=True)
        save_file({k: v.contiguous().cpu() for k, v in tensors.items()}, self._file(e["id"]))
        self._cache[int(e["id"])] = tensors

    def save(self):
        os.makedirs(self.dir, exist_ok=True)
        p = os.path.join(self.dir, "index.json")
        tmp = p + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.index, f)
        os.replace(tmp, p)

    def __len__(self):
        return len(self.index["entries"])

    def pairs_count(self):
        return sum(len(e["rewards"]) for e in self.index["entries"])

    # -- similarity --
    def similarities(self, key, kind):
        out = []
        for e in self.index["entries"]:
            if e.get("kind") != kind:
                continue
            k = self._load(e)["key"].float()
            out.append((float((k * key).sum()), e))
        out.sort(key=lambda t: -t[0])
        return out

    # -- RANP --
    def mixture(self, key, kind, channels, retrieve=4, min_similarity=0.0, sigma_min=0.2, sigma_max=0.6):
        """Components [(z, weight, sigma, sim, reward)] for a prompt key (paper Eq. 4)."""
        sims = [(s, e) for s, e in self.similarities(key, kind) if s >= min_similarity]
        comps = []
        for s, e in sims[:max(1, int(retrieve))]:
            t = self._load(e)
            for j, r in enumerate(e["rewards"]):
                z = t.get(f"z{j}")
                if z is None or z.shape[0] != channels:
                    continue
                comps.append([z, s, float(r)])
        if not comps:
            return []
        rs = torch.tensor([c[2] for c in comps], dtype=torch.float64)
        phi = (rs - rs.min()) / (rs.max() - rs.min()) if float(rs.max() - rs.min()) > 1e-12 else torch.ones_like(rs)
        a = torch.tensor([max(c[1], 0.0) for c in comps], dtype=torch.float64) * phi
        abar = (a - a.min()) / (a.max() - a.min()) if float(a.max() - a.min()) > 1e-12 else torch.ones_like(a)
        w = a / a.sum() if float(a.sum()) > 0 else torch.full_like(a, 1.0 / len(comps))
        sig = sigma_min + (sigma_max - sigma_min) * (1.0 - abar)
        return [(c[0], float(w[i]), float(sig[i]), c[1], c[2]) for i, c in enumerate(comps)]

    # -- online update --
    def update(self, key, kind, z, reward, top_l=4, tau=0.9, meta=None):
        """Adds (z, reward) to the closest entry when sim > tau (keeps the L best), else a new entry."""
        z = z.detach().float().cpu().to(torch.float16)
        best = self.similarities(key, kind)
        if best and best[0][0] > tau:
            sim, e = best[0]
            t = dict(self._load(e))
            items = [(float(r), t[f"z{j}"]) for j, r in enumerate(e["rewards"]) if f"z{j}" in t]
            items.append((float(reward), z))
            items.sort(key=lambda p: -p[0])
            items = items[:max(1, int(top_l))]
            new = {"key": t["key"]}
            for j, (r, zz) in enumerate(items):
                new[f"z{j}"] = zz
            e["rewards"] = [r for r, _ in items]
            e["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
            self._save_entry(e, new)
            action = f"merged into entry {e['id']} (sim {sim:.3f}), {len(items)} pairs"
        else:
            if len(self.index["entries"]) >= MAX_ENTRIES:
                return "bank full; not stored"
            eid = int(self.index["next_id"])
            self.index["next_id"] = eid + 1
            e = {"id": eid, "kind": kind, "rewards": [float(reward)], "shape": list(z.shape),
                 "created": time.strftime("%Y-%m-%d %H:%M:%S")}
            if meta:
                e["meta"] = {k: str(v)[:200] for k, v in meta.items()}
            self.index["entries"].append(e)
            self._save_entry(e, {"key": key.float().cpu(), "z0": z})
            action = f"new entry {eid}" + (f" (closest sim {best[0][0]:.3f})" if best else "")
        self.save()
        return action


def _fit(z, shape, gen):
    """Stored noise [C, *sites] -> target per-sample shape. Different spatial size: integral (splat) noise
    resampling, which keeps it unit white noise; different frame count: tiled / cut."""
    z = z.float()
    if tuple(z.shape) == tuple(shape):
        return z
    if z.ndim != len(shape):
        if z.ndim == 3 and len(shape) == 4:
            z = z[:, None].expand(z.shape[0], shape[1], *z.shape[1:]).clone()
        elif z.ndim == 4 and len(shape) == 3:
            z = z[:, 0]
        else:
            return None
    if z.ndim == 4 and z.shape[1] != shape[1]:
        reps = math.ceil(shape[1] / z.shape[1])
        z = z.repeat(1, reps, 1, 1)[:, :shape[1]]
    if tuple(z.shape[-2:]) != tuple(shape[-2:]):
        from .splat_resample import resample_noise
        h, w = z.shape[-2:]
        z = resample_noise(z, (0, 0, w, h), tuple(shape[-2:]), "splat", gen)
    return z


def sample_mixture(comps, shape, gen, scale_mode="paper"):
    """One draw from sum_k w_k N(z_k, sigma_k^2 I). Returns (z, component index)."""
    w = torch.tensor([c[1] for c in comps], dtype=torch.float64)
    k = int(torch.multinomial(w, 1, generator=gen))
    z0, _, sig = comps[k][0], comps[k][1], comps[k][2]
    zf = _fit(z0, shape, gen)
    if zf is None:
        return None, k
    n = torch.randn(tuple(shape), generator=gen, dtype=torch.float32)
    z = zf + sig * n
    if scale_mode == "variance preserving":
        z = z / math.sqrt(1.0 + sig * sig)
    return z, k


def propose(bank, key, kind, like, seed, retrieve, min_similarity, sigma_min, sigma_max, scale_mode="paper",
            explore=0.0, count=None):
    """Noise for a batch shaped like `like` ([B, C, *sites]). Each sample: a fresh draw with probability
    `explore` or when nothing is retrieved, else a mixture draw. Returns (noise, info dict)."""
    B = like.shape[0] if count is None else count
    shape = tuple(like.shape[1:])
    gen = torch.Generator(device="cpu").manual_seed(int(seed) & 0xFFFFFFFFFFFF)
    comps = bank.mixture(key, kind, shape[0], retrieve, min_similarity, sigma_min, sigma_max) if key is not None else []
    outs, used = [], []
    for b in range(B):
        z = None
        if comps and float(torch.rand(1, generator=gen)) >= explore:
            z, k = sample_mixture(comps, shape, gen, scale_mode)
            if z is not None:
                used.append(k)
        if z is None:
            z = torch.randn(shape, generator=gen, dtype=torch.float32)
            used.append(-1)
        outs.append(z)
    info = {"components": len(comps), "mixture_draws": sum(1 for u in used if u >= 0), "draws": B,
            "top_similarity": max((c[3] for c in comps), default=None)}
    return torch.stack(outs).to(like.dtype if like.dtype.is_floating_point else torch.float32), info


class BankNoise:
    """ComfyUI NOISE object (seed + generate_noise) whose draws come from the noise bank."""

    def __init__(self, seed, bank_name, positive, retrieve, min_similarity, sigma_min, sigma_max, scale_mode, explore):
        self.seed = int(seed)
        self.bank_name = bank_name
        self.key, self.kind = prompt_key(positive)
        self.args = (retrieve, min_similarity, sigma_min, sigma_max, scale_mode, explore)
        self.last_info = None

    def generate_noise(self, input_latent):
        samples = input_latent["samples"]
        bank = NoiseBank(self.bank_name)
        if getattr(samples, "is_nested", False):
            import comfy.nested_tensor
            parts = list(samples.tensors)
            first, info = propose(bank, self.key, self.kind, parts[0], self.seed, *self.args)
            rest = []
            for i, p in enumerate(parts[1:]):
                g = torch.Generator(device="cpu").manual_seed(self.seed + 7919 * (i + 1))
                rest.append(torch.randn(p.shape, generator=g, dtype=torch.float32))
            out = comfy.nested_tensor.NestedTensor([first] + rest)
        else:
            out, info = propose(bank, self.key, self.kind, samples, self.seed, *self.args)
        self.last_info = info
        ts = info["top_similarity"]
        print(f"{LOG}[NoiseBank] '{bank.name}': {len(bank)} prompts / {bank.pairs_count()} noises; "
              f"{info['mixture_draws']}/{info['draws']} draws from a {info['components']}-component mixture"
              + (f" (best prompt sim {ts:.3f})" if ts is not None else " (no match: fresh noise)"))
        return out


# ----------------------------------------------------------------------------
# rewards on images (Noise Bank Store) and on x0 (sampler)
# ----------------------------------------------------------------------------

def image_scores(images, judge, clip_vision=None, reference=None):
    from .seed_search import _laplacian_energy
    if judge == "decoded detail":
        g = images[..., :3].float().mean(-1)[:, None]
        return [float(v) for v in _laplacian_energy(g)]
    if judge == "clip vision reference":
        if clip_vision is None or reference is None:
            raise ValueError("clip vision reference judge needs clip_vision and reference_image")
        def emb(im):
            o = clip_vision.encode_image(im[..., :3])
            e = o.image_embeds if getattr(o, "image_embeds", None) is not None else o["image_embeds"]
            return F.normalize(e.float(), dim=-1)
        r = emb(reference).mean(0, keepdim=True)
        return [float(v) for v in (emb(images) * r).sum(-1)]
    raise ValueError(f"unknown judge {judge}")


# ----------------------------------------------------------------------------
# DSRE
# ----------------------------------------------------------------------------

def _site_mean(t):
    """[B, C, *sites] -> channel mean [B, *sites]."""
    return t.float().mean(1)


def detail_map(x0, x0_prev, lambda_e):
    """D_t = mean_c |x0_t - x0_{t+dt}| + lambda_e mean_c(|d_h x0| + |d_w x0|), on the last two dims."""
    d_temp = _site_mean((x0 - x0_prev).abs()) if x0_prev is not None else torch.zeros_like(_site_mean(x0))
    dh = torch.zeros_like(x0)
    dw = torch.zeros_like(x0)
    dh[..., 1:, :] = (x0[..., 1:, :] - x0[..., :-1, :]).abs()
    dw[..., :, 1:] = (x0[..., :, 1:] - x0[..., :, :-1]).abs()
    d_spat = _site_mean(dh + dw)
    return d_temp + lambda_e * d_spat


def region_mask(D, keep, kernel):
    """Top `keep` fraction of D (per sample) -> {0,1}, then smoothed by a kxk local average -> soft M in [0,1].
    Returns M shaped [B, 1, *sites]."""
    B = D.shape[0]
    flat = D.reshape(B, -1)
    q = torch.quantile(flat.float(), 1.0 - keep, dim=1, keepdim=True)
    hard = ((flat >= q) & ((flat > 0) | (q <= 0) & (flat.amax(1, keepdim=True) <= 0))).float().reshape(D.shape)
    m = hard[:, None]
    kernel = min(int(kernel), hard.shape[-2], hard.shape[-1])
    kernel = kernel if kernel % 2 == 1 else kernel - 1
    if kernel > 1:
        if m.ndim == 4:
            m = F.avg_pool2d(m, kernel, stride=1, padding=kernel // 2, count_include_pad=False)
        elif m.ndim == 5:
            m = F.avg_pool3d(m, (1, kernel, kernel), stride=1, padding=(0, kernel // 2, kernel // 2),
                             count_include_pad=False)
        m = m[..., :hard.shape[-2], :hard.shape[-1]]
    return m.clamp(0, 1)


class MIDSSampler(comfy.samplers.Sampler):
    """N candidates (first = the run's noise, others proposed by the bank or fresh), each denoised with
    Euler steps and DSRE branch selection; the best final x0 is returned and optionally stored in the bank."""

    def __init__(self, candidates, branches, start, end, every, lambda_e, lambda_s, keep, kernel, refresh,
                 scorer, bank_name="", bank_args=None, store=True, top_l=4, tau=0.9, log_tag=""):
        self.N, self.K = int(candidates), int(branches)
        self.start, self.end, self.every = float(start), float(end), max(1, int(every))
        self.lambda_e, self.lambda_s, self.keep, self.kernel = float(lambda_e), float(lambda_s), float(keep), int(kernel)
        self.refresh = float(refresh)
        self.scorer = scorer
        self.bank_name = bank_name.strip()
        self.bank_args = bank_args or (4, 0.0, 0.2, 0.6, "paper")
        self.store, self.top_l, self.tau = bool(store), int(top_l), float(tau)
        self.log_tag = log_tag

    def max_denoise(self, model_wrap, sigmas):
        return True

    def _score(self, model_wrap, x0, shapes):
        return self.scorer(x0, shapes, model_wrap.inner_model)

    def _x0(self, model_wrap, x, s, s_in, extra_args):
        return model_wrap(x, s * s_in, **extra_args)

    def _run(self, model_wrap, sigmas, extra_args, x, gen, shapes, stats, callback, cand):
        n = len(sigmas) - 1
        s_in = x.new_ones([x.shape[0]])
        x0_prev = None
        for k in range(n):
            s, sn = sigmas[k], sigmas[k + 1]
            sf = float(s)
            x0 = self._x0(model_wrap, x, s, s_in, extra_args)
            stats["nfe"] += 1
            t = k / max(1, n)
            if (self.K > 0 and float(sn) > 0 and self.start <= t <= self.end
                    and (k - math.ceil(self.start * n)) % self.every == 0):
                stats["dsre_steps"] += 1
                base_x0, base_shapes = split(x0, shapes)[0], shapes
                prev_first = split(x0_prev, shapes)[0] if x0_prev is not None else None
                D = detail_map(base_x0, prev_first, self.lambda_e)
                M = region_mask(D, self.keep, self.kernel).to(x.device, x.dtype)
                s_base = self._score(model_wrap, x0, shapes)
                parts_x, parts_0 = split(x, shapes), split(x0, shapes)
                eps_base = (parts_x[0].float() - (1 - sf) * parts_0[0].float()) / max(sf, 1e-8)
                best = (s_base, None, None)
                for b in range(self.K):
                    z = torch.randn(eps_base.shape, generator=gen, dtype=torch.float32).to(eps_base.device)
                    eps_t = math.sqrt(max(0.0, 1 - self.refresh ** 2)) * eps_base + self.refresh * z
                    z_full0 = ((1 - sf) * parts_0[0].float() + sf * eps_t).to(x.dtype)
                    z_mix0 = ((1 - M) * parts_x[0] + M * z_full0).to(x.dtype)
                    from .guidance_utils import join
                    z_full = join([z_full0] + parts_x[1:], x, shapes) if len(parts_x) > 1 else z_full0
                    z_mix = join([z_mix0] + parts_x[1:], x, shapes) if len(parts_x) > 1 else z_mix0
                    x0_full = self._x0(model_wrap, z_full, s, s_in, extra_args)
                    x0_mix = self._x0(model_wrap, z_mix, s, s_in, extra_args)
                    stats["nfe"] += 2
                    S = (1 - self.lambda_s) * self._score(model_wrap, x0_full, shapes) \
                        + self.lambda_s * self._score(model_wrap, x0_mix, shapes)
                    if S > best[0]:
                        best = (S, z_mix, x0_mix)
                if best[1] is not None:
                    stats["accepted"] += 1
                    x, x0 = best[1], best[2]
                stats["events"].append({"cand": cand, "step": k, "base": s_base, "best": best[0],
                                        "accepted": best[1] is not None})
            if callback is not None and cand == 0:
                callback(k, x0, x, n)
            x0_prev = x0
            x = x0 if float(sn) == 0 else x + (float(sn) - sf) * (x - x0) / sf
        return x

    def sample(self, model_wrap, sigmas, extra_args, callback, noise, latent_image=None, denoise_mask=None,
               disable_pbar=False):
        from .search import fresh_noise, guider_of
        ms = model_wrap.inner_model.model_sampling
        shapes = getattr(model_wrap.inner_model, "latent_shapes", None)
        seed = int(extra_args.get("seed", 0) or 0)
        lat = latent_image if latent_image is not None else torch.zeros_like(noise)
        g = guider_of(model_wrap)
        key, kind = prompt_key(getattr(g, "original_conds", {}).get("positive"))
        bank = NoiseBank(self.bank_name) if self.bank_name else None
        gen = torch.Generator(device="cpu").manual_seed(seed + 4243)
        stats = {"nfe": 0, "dsre_steps": 0, "accepted": 0, "events": []}
        first_noise = split(noise, shapes)[0]
        from .sampler_wrappers import masked
        model_wrap = masked(model_wrap, sigmas, noise, latent_image, denoise_mask)
        cands = [noise]
        info = None
        if self.N > 1:
            if bank is not None and key is not None:
                prop, info = propose(bank, key, kind, first_noise, seed + 101, *self.bank_args, explore=0.0,
                                     count=self.N - 1)
            else:
                prop = None
            for i in range(1, self.N):
                if prop is not None:
                    z0 = prop[i - 1:i].to(first_noise.device, first_noise.dtype)
                    from .guidance_utils import join
                    rest = [fresh_noise(p, seed + 1000003 * i + j) for j, p in enumerate(split(noise, shapes)[1:])]
                    cands.append(join([z0] + rest, noise, shapes) if rest else z0)
                else:
                    cands.append(fresh_noise(noise, seed + 1000003 * i))
        results = []
        for i, z in enumerate(cands):
            x = ms.noise_scaling(sigmas[0], z, lat, True)
            out = self._run(model_wrap, sigmas, extra_args, x, gen, shapes, stats, callback, i)
            r = self._score(model_wrap, out, shapes)
            results.append((r, i, out))
            print(f"{LOG} candidate {i + 1}/{len(cands)} {'(bank)' if (i > 0 and info) else ''} reward {r:.4f}")
        results.sort(key=lambda t: -t[0])
        best_r, best_i, best_out = results[0]
        msg = (f"{LOG} best candidate {best_i + 1}/{len(cands)} (reward {best_r:.4f}); DSRE {stats['accepted']}/"
               f"{stats['dsre_steps']} branch swaps; {stats['nfe']} model calls")
        if bank is not None and self.store and key is not None:
            z_best = split(cands[best_i], shapes)[0][0]
            act = bank.update(key, kind, z_best, best_r, self.top_l, self.tau)
            msg += f"; bank '{bank.name}': {act}"
        print(msg)
        n = len(sigmas) - 1
        from .runlog import emit
        emit(self.log_tag, "MIDSSampler", msg, metrics={"nfe": stats["nfe"], "dsre_steps": stats["dsre_steps"],
             "accepted": stats["accepted"], "best_reward": best_r},
             compute_fraction=stats["nfe"] / max(1, n), settings={"candidates": self.N, "branches": self.K,
             "start": self.start, "end": self.end, "lambda_e": self.lambda_e, "lambda_s": self.lambda_s,
             "keep": self.keep, "refresh": self.refresh, "bank": self.bank_name}, events=stats["events"])
        return best_out
