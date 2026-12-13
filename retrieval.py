# retrieval.py
#
# Retrieval-augmented generation for image / video flow models.
#
#   ImageRAG (arXiv 2502.09411): the model's own VLM text encoder looks at a
#     first generation, lists what is missing, writes one retrieval caption
#     per missing concept; the closest images of a local folder are returned
#     as references (for Qwen-Image edit, FLUX.2 Klein / MOSS reference
#     latents, LTX-2 first frame) with the paper's rewritten prompt
#     "According to these images of <c1>, <c2>, generate <prompt>".
#     The paper ranks with CLIP; its BM25 variant scored the same, and that is
#     what is used here over per-image captions (sidecar .txt, or written once
#     by the VLM and cached in the folder's index).
#   MemoGen (arXiv 2606.03243): an experience memory (JSONL). Plan: retrieve
#     the lessons of similar past prompts (positive = reuse, negative = avoid)
#     and let the VLM rewrite the prompt with them. Record: judge the result
#     (VLM yes/no or your own verdict) and append a lesson.
#   Trajectory Cache (NIRVANA, arXiv 2312.04429, redone for flow DiTs): keep
#     intermediate latents keyed by the prompt embedding; a similar later
#     prompt starts from the cached latent and skips the first K steps (more
#     similar -> larger K). Optional re-noising keeps seed diversity.
#   Retrieval Guidance (Reference-Mean Guidance, arXiv 2605.10302): pulls the
#     prediction toward a softmax-weighted mean of reference latents,
#         w_m = softmax(-|x - (1 - s) x_m|^2 / (2 sqrt(d) s^2)),
#         x0' = x0 + g0 s^2 (sum_m w_m x_m - x0)       (s > sigma_min)
#     no extra model calls.

import hashlib
import json
import math
import os
import re
import time

import torch
import torch.nn.functional as F

LOG = "[ZLD]"
IMG_EXT = (".png", ".jpg", ".jpeg", ".webp", ".bmp")
STOP = set("a an the of and or with in on at to for from by is are be this that these those it its as into over "
           "under image photo picture showing shows".split())


# ----------------------------------------------------------------------------
# VLM helpers (the model's own text encoder)
# ----------------------------------------------------------------------------

def vlm_ask(clip, text, images=None, max_tokens=200, seed=0):
    kw = {}
    if images:
        kw["images"] = images
    try:
        tokens = clip.tokenize(text, skip_template=False, **kw)
    except TypeError:
        tokens = clip.tokenize(text, **kw)
    ids = clip.generate(tokens, do_sample=False, max_length=int(max_tokens), seed=seed)
    ans = clip.decode(ids)
    if isinstance(ans, (list, tuple)):
        ans = ans[0]
    return ans.split("</think>")[-1].strip()


def _lines(ans):
    out = []
    for l in ans.splitlines():
        l = re.sub(r"^\s*(?:\d+[.)]|[-*•])\s*", "", l).strip().strip('"').strip()
        if l:
            out.append(l)
    return out


def _words(t):
    return [w for w in re.findall(r"[a-z0-9]+", t.lower()) if w not in STOP and len(w) > 1]


def bm25_scores(query, docs, k1=1.5, b=0.75):
    q = _words(query)
    toks = [_words(d) for d in docs]
    N = len(docs)
    avg = sum(len(t) for t in toks) / max(1, N)
    df = {}
    for t in toks:
        for w in set(t):
            df[w] = df.get(w, 0) + 1
    out = []
    for t in toks:
        tf = {}
        for w in t:
            tf[w] = tf.get(w, 0) + 1
        s = 0.0
        for w in q:
            if w in tf:
                idf = math.log(1 + (N - df[w] + 0.5) / (df[w] + 0.5))
                s += idf * tf[w] * (k1 + 1) / (tf[w] + k1 * (1 - b + b * len(t) / max(1e-6, avg)))
        out.append(s)
    return out


# ----------------------------------------------------------------------------
# ImageRAG
# ----------------------------------------------------------------------------

DECISION = 'Does this image match the prompt "{prompt}"? consider both content and style aspects. only answer yes or no.'
MISSING = ('What are the differences between this image and the required prompt "{prompt}"? in your answer only '
           'provide missing concepts in terms of content and style, each in a separate line. For example, if the '
           'prompt is "An oil painting of a sheep and a car" and the image is a painting of a car but not an oil '
           'painting, the missing concepts will be:\noil painting style\na sheep\nReturn up to {k} concepts.')
CAPTIONS = ('For each of these concepts:\n{concepts}\nsuggest 1 image caption describing an image that explains this '
            'concept only. The captions should be stand-alone descriptions of the images, assuming no knowledge of '
            'the given images and prompt, that I can use to look up images automatically. In your answer only '
            'provide the image captions, each in a new line with nothing else other than the caption.')
GEN_CONCEPTS = ('What visual concepts does a generative model need to know to generate an image described by the '
                'prompt "{prompt}"? The concepts should be things like objects that should appear in the image, the '
                'style of it, etc. In your answer only provide the concepts, each in a separate line.')
DESCRIBE = "Describe this image in one sentence for a search index. Only give the sentence."


def _load_image(path):
    from PIL import Image
    import numpy as np
    im = Image.open(path).convert("RGB")
    return torch.from_numpy(np.array(im).astype("float32") / 255.0)[None]


def folder_index(folder, clip=None, describe_missing=False, seed=0):
    """[(path, caption)]; captions from sidecar .txt, else cached VLM captions (written to _zld_index.json)."""
    if not os.path.isdir(folder):
        raise ValueError(f"ImageRAG: database folder not found: {folder}")
    idx_path = os.path.join(folder, "_zld_index.json")
    cache = {}
    if os.path.exists(idx_path):
        try:
            cache = json.load(open(idx_path))
        except Exception:
            cache = {}
    out, changed = [], False
    for name in sorted(os.listdir(folder)):
        if not name.lower().endswith(IMG_EXT):
            continue
        p = os.path.join(folder, name)
        txt = os.path.splitext(p)[0] + ".txt"
        if os.path.exists(txt):
            cap = open(txt, encoding="utf-8", errors="ignore").read().strip()
        elif name in cache:
            cap = cache[name]
        elif describe_missing and clip is not None:
            try:
                cap = vlm_ask(clip, DESCRIBE, [_load_image(p)], 60, seed)
            except Exception as e:
                print(f"{LOG}[ImageRAG] could not caption {name}: {e}")
                cap = ""
            cache[name] = cap
            changed = True
        else:
            cap = ""
        cap = (cap + " " + os.path.splitext(name)[0].replace("_", " ").replace("-", " ")).strip()
        out.append((p, cap))
    if changed:
        try:
            json.dump(cache, open(idx_path, "w"), indent=1)
        except Exception:
            pass
    return out


def _fit(img, h, w):
    x = img.movedim(-1, 1)
    sh, sw = x.shape[2], x.shape[3]
    s = max(h / sh, w / sw)
    x = F.interpolate(x, size=(max(h, int(round(sh * s))), max(w, int(round(sw * s)))), mode="bilinear",
                      align_corners=False)
    t, l = (x.shape[2] - h) // 2, (x.shape[3] - w) // 2
    return x[:, :, t:t + h, l:l + w].movedim(1, -1)


def image_rag(clip, prompt, folder, image=None, max_concepts=2, judge=True, caption_database=True, seed=0,
              ref_size=1024):
    log = []
    if image is not None and judge:
        ans = vlm_ask(clip, DECISION.format(prompt=prompt), [image[:1]], 8, seed)
        log.append(f"decision: {ans}")
        if "yes" in ans.lower()[:10]:
            return None, prompt, "", "\n".join(log + ["the image already matches; no retrieval"])
    if image is not None:
        ans = vlm_ask(clip, MISSING.format(prompt=prompt, k=max_concepts), [image[:1]], 120, seed)
    else:
        ans = vlm_ask(clip, GEN_CONCEPTS.format(prompt=prompt), None, 120, seed)
    concepts = _lines(ans)[:max_concepts] or [prompt]
    log.append("concepts: " + "; ".join(concepts))
    caps = _lines(vlm_ask(clip, CAPTIONS.format(concepts="\n".join(concepts)), None, 160, seed))[:len(concepts)]
    if len(caps) < len(concepts):
        caps += concepts[len(caps):]
    log.append("captions: " + " | ".join(caps))
    db = folder_index(folder, clip, caption_database, seed)
    if not db:
        raise ValueError(f"ImageRAG: no images in {folder}")
    picked = []
    for c in caps:
        sc = bm25_scores(c, [d[1] for d in db])
        order = sorted(range(len(db)), key=lambda i: -sc[i])
        best = next((i for i in order if db[i][0] not in [p for p, _ in picked]), order[0])
        picked.append((db[best][0], c))
        log.append(f"'{c}' -> {os.path.basename(db[best][0])} (score {sc[best]:.2f})")
    imgs = [_load_image(p) for p, _ in picked]
    h, w = imgs[0].shape[1:3]
    s = ref_size / max(h, w)
    h, w = max(16, int(round(h * s / 16)) * 16), max(16, int(round(w * s / 16)) * 16)
    refs = torch.cat([_fit(im, h, w) for im in imgs])
    rewrite = "According to these images of " + ", ".join(c for _, c in picked) + ", generate " + prompt
    return refs, rewrite, "\n".join(concepts), "\n".join(log)


# ----------------------------------------------------------------------------
# MemoGen experience memory
# ----------------------------------------------------------------------------

PLAN = ("You plan prompts for an image generator. Task: \"{prompt}\".\n"
        "Lessons from earlier attempts on similar tasks:\n{lessons}\n"
        "Write one improved prompt that keeps the task's meaning, applies the 'do' lessons and avoids the 'avoid' "
        "lessons. Make visible objects, attributes, counts, spatial relations and style explicit. Answer with the "
        "prompt only.")
JUDGE = ("Instruction: \"{prompt}\". Judge this image: is it faithful to the instruction (objects, attributes, "
         "counts, relations, text, style) with no critical failure? Answer YES or NO, then one sentence of diagnosis.")
LESSON = ("A generation for the task \"{prompt}\" used the prompt \"{working}\" and was judged {verdict}: "
          "{diagnosis}\nWrite one short reusable lesson (max 25 words) for similar future tasks. Answer with the "
          "lesson only.")


def memory_path(name):
    if os.path.isabs(name) or os.sep in name:
        return name
    try:
        import folder_paths
        base = folder_paths.get_output_directory()
    except Exception:
        base = os.getcwd()
    d = os.path.join(base, "zld_memory")
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, name if name.endswith(".jsonl") else name + ".jsonl")


def read_memory(path):
    if not os.path.exists(path):
        return []
    out = []
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except Exception:
                pass
    return out


def memory_plan(clip, prompt, memory, top_k=4, rewrite=True, seed=0):
    recs = read_memory(memory_path(memory))
    lessons = []
    if recs:
        sc = bm25_scores(prompt, [r.get("prompt", "") + " " + r.get("lesson", "") for r in recs])
        for i in sorted(range(len(recs)), key=lambda i: -sc[i])[:top_k]:
            if sc[i] <= 0:
                break
            r = recs[i]
            tag = "do" if r.get("polarity") == "positive" else "avoid"
            lessons.append(f"- {tag}: {r.get('lesson', '')}")
    text = "\n".join(lessons) if lessons else "(none yet)"
    working = prompt
    if rewrite and clip is not None:
        try:
            ans = vlm_ask(clip, PLAN.format(prompt=prompt, lessons=text), None, 160, seed)
            ans = _lines(ans)
            if ans:
                working = ans[-1] if len(ans[-1]) > 10 else " ".join(ans)
        except Exception as e:
            print(f"{LOG}[MemoGen] the text encoder could not generate ({type(e).__name__}: {e}); prompt unchanged")
    print(f"{LOG}[MemoGen] {len(recs)} records, {len(lessons)} lessons used")
    return working, text


def memory_record(clip, image, prompt, working, memory, verdict="VLM judge", note="", seed=0):
    diag = note
    if verdict == "VLM judge":
        ans = vlm_ask(clip, JUDGE.format(prompt=prompt), [image[:1]], 80, seed)
        ok = ans.strip().upper().startswith("YES")
        diag = ans.split("\n", 1)[-1].strip() if "\n" in ans else ans[3:].strip()
    else:
        ok = verdict == "good"
    lesson = note
    if clip is not None:
        try:
            lesson = _lines(vlm_ask(clip, LESSON.format(prompt=prompt, working=working,
                                                        verdict="good" if ok else "bad", diagnosis=diag or note),
                                    None, 60, seed))[0]
        except Exception:
            lesson = note or diag
    rec = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "prompt": prompt, "working_prompt": working,
           "polarity": "positive" if ok else "negative",
           "policy": "reuse_as_strategy" if ok else "use_as_warning",
           "judge_y": int(ok), "diagnosis": diag, "lesson": lesson}
    path = memory_path(memory)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"{LOG}[MemoGen] recorded a {rec['polarity']} lesson in {path}")
    return rec


# ----------------------------------------------------------------------------
# Trajectory cache (NIRVANA)
# ----------------------------------------------------------------------------

def cache_dir(name):
    try:
        import folder_paths
        base = folder_paths.get_output_directory()
    except Exception:
        base = os.getcwd()
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", str(name))
    while ".." in safe:
        safe = safe.replace("..", "_")
    d = os.path.join(base, "zld_trajectory_cache", safe.lstrip("._") or "default")
    os.makedirs(d, exist_ok=True)
    return d


def prompt_key(guider):
    """Mean-pooled prompt embedding of the guider's positive conditioning (any model)."""
    pos = (getattr(guider, "conds", {}) or {}).get("positive") or []
    vecs = []
    for c in pos:
        mc = c.get("model_conds", {})
        for k in ("c_crossattn", "cross_attn", "context"):
            if k in mc and hasattr(mc[k], "cond"):
                t = mc[k].cond
                vecs.append(t.float().reshape(-1, t.shape[-1]).mean(0).cpu())
                break
    if not vecs:
        return None
    return F.normalize(torch.stack(vecs).mean(0), dim=0)


def parse_mapping(spec):
    out = []
    for part in spec.split(","):
        if ":" in part:
            a, b = part.split(":", 1)
            out.append((float(a), float(b)))
    return sorted(out, reverse=True)


class TrajectoryCacheSampler:
    """SAMPLER wrapper: look up a similar cached trajectory, resume from it, store this run's latents."""

    def __init__(self, inner, name, save_fractions, mapping, renoise, max_entries, lookup=True):
        self.inner = inner
        self.dir = cache_dir(name)
        self.save = sorted(set(float(f) for f in str(save_fractions).split(",") if f.strip()))
        self.mapping = parse_mapping(mapping)
        self.renoise = renoise
        self.max_entries = int(max_entries)
        self.lookup = lookup

    def max_denoise(self, model_wrap, sigmas):
        return self.inner.max_denoise(model_wrap, sigmas)

    def _sig_hash(self, sigmas, shape):
        h = hashlib.sha1()
        h.update(str([round(float(s), 5) for s in sigmas]).encode())
        h.update(str(tuple(shape)).encode())
        return h.hexdigest()[:16]

    def _entries(self, sh):
        out = []
        for f in os.listdir(self.dir):
            if f.endswith(".pt") and f.startswith(sh):
                out.append(os.path.join(self.dir, f))
        return out

    def sample(self, model_wrap, sigmas, extra_args, callback, noise, latent_image=None, denoise_mask=None,
               disable_pbar=False):
        ms = model_wrap.inner_model.model_sampling
        n = len(sigmas) - 1
        key = prompt_key(model_wrap)
        sh = self._sig_hash(sigmas, noise.shape)
        start, x_start, used = 0, None, None
        if self.lookup and key is not None:
            best, best_sim = None, -2.0
            for p in self._entries(sh):
                try:
                    e = torch.load(p, map_location="cpu", weights_only=True)
                except Exception:
                    continue
                if e.get("key") is None or e["key"].shape != key.shape:
                    continue
                sim = float((e["key"] * key).sum())
                if sim > best_sim:
                    best, best_sim, used = e, sim, p
            if best is not None:
                frac = next((f for thr, f in self.mapping if best_sim >= thr), 0.0)
                steps = [k for k in best["steps"] if k / n <= frac + 1e-9]
                if steps:
                    k = max(steps)
                    x_c, x0_c = best["steps"][k]
                    x_c = x_c.to(noise.device, noise.dtype)
                    if self.renoise and x0_c is not None:
                        from .search import renoise
                        x_c = renoise(ms, sigmas[k], x0_c.to(noise.device, noise.dtype), noise)
                    start, x_start = k, x_c
                    best["hits"] = best.get("hits", 0) + 1
                    try:
                        torch.save(best, used)
                    except Exception:
                        pass
                print(f"{LOG}[TrajectoryCache] nearest cached prompt: similarity {best_sim:.3f} -> "
                      + (f"resume at step {start}/{n}" + (" (re-noised)" if self.renoise else "") if start else "full run"))
        store = {}
        save_steps = sorted(set(int(round(f * n)) for f in self.save if 0 < f < 1))

        def cb(step, x0, x, total):
            k = step + start
            if k in save_steps:
                store[k] = (x.detach().to("cpu", torch.float16), x0.detach().to("cpu", torch.float16))
            if callback is not None:
                callback(k, x0, x, n)

        lat = latent_image if latent_image is not None else torch.zeros_like(noise)
        if start == 0:
            y = self.inner.sample(model_wrap, sigmas, extra_args, cb, noise, latent_image, denoise_mask, disable_pbar)
        else:
            sig = sigmas[start:]
            s0 = sig[0:1].to(noise.device)
            base = ms.noise_scaling(s0, torch.zeros_like(x_start), lat)
            f = ms.noise_scaling(s0, torch.ones_like(x_start), torch.zeros_like(x_start))
            y = self.inner.sample(model_wrap, sig, extra_args, cb, (x_start - base) / f, lat, denoise_mask,
                                  disable_pbar)
        if start == 0 and key is not None and store:
            name = f"{sh}_{int(time.time() * 1000)}.pt"
            torch.save({"key": key, "steps": store, "hits": 0, "time": time.time()}, os.path.join(self.dir, name))
            self._evict(sh)
            print(f"{LOG}[TrajectoryCache] stored steps {sorted(store)} of this run")
        return y

    def _evict(self, sh):
        files = self._entries(sh)
        if len(files) <= self.max_entries:
            return
        scored = []
        for p in files:
            try:
                e = torch.load(p, map_location="cpu", weights_only=True)
                scored.append(((e.get("hits", 0) + 1) * max(e["steps"]) if e.get("steps") else 0, e.get("time", 0), p))
            except Exception:
                scored.append((-1, 0, p))
        scored.sort()
        for _, _, p in scored[:len(files) - self.max_entries]:
            try:
                os.remove(p)
            except Exception:
                pass


# ----------------------------------------------------------------------------
# Retrieval guidance (RMG)
# ----------------------------------------------------------------------------

def make_retrieval_post_cfg(refs_raw, gamma0, sigma_min, sigma_max, top_k, jitter, jitter_samples, temperature):
    state = {"refs": None, "hits": 0}

    def fn(args):
        from .guidance_utils import split, join
        den, x, t, model = args["denoised"], args["input"], args["sigma"], args["model"]
        s = float(t.flatten()[0]) if isinstance(t, torch.Tensor) else float(t)
        if not (sigma_min < s <= sigma_max) or gamma0 == 0:
            return den
        shapes = getattr(model, "latent_shapes", None)
        dp, xp = split(den, shapes), split(x, shapes)
        d0, x0 = dp[0], xp[0]
        if state["refs"] is None or state["refs"].shape[1:] != d0.shape[1:]:
            r = refs_raw.to(d0.device, torch.float32)
            r = model.process_latent_in(r)
            if r.shape[1:] != d0.shape[1:]:
                if r.ndim == d0.ndim and r.shape[1] == d0.shape[1]:
                    if r.ndim == 4:
                        r = F.interpolate(r, size=d0.shape[-2:], mode="bilinear", align_corners=False)
                    elif r.ndim == 5:
                        r = F.interpolate(r, size=d0.shape[-3:], mode="trilinear", align_corners=False)
                elif r.ndim == 4 and d0.ndim == 5 and r.shape[1] == d0.shape[1]:   # image refs for a video
                    r = F.interpolate(r, size=d0.shape[-2:], mode="bilinear", align_corners=False)
                    r = r[:, :, None].expand(-1, -1, d0.shape[2], -1, -1)
                else:
                    raise ValueError(f"Retrieval guidance: reference latents {tuple(refs_raw.shape)} do not fit the "
                                     f"latent {tuple(d0.shape)} (same VAE and channels needed).")
            state["refs"] = r
        R = state["refs"].to(d0.dtype)
        M = R.shape[0]
        d = R[0].numel()
        tau = math.sqrt(d) * temperature
        xf = x0.float().reshape(x0.shape[0], -1)
        Rf = R.float().reshape(M, -1)
        logits = torch.zeros(x0.shape[0], M, device=x0.device)
        n_j = max(1, int(jitter_samples)) if jitter > 0 else 1
        for j in range(n_j):
            xj = xf if jitter <= 0 else xf + jitter * torch.randn_like(xf)
            D = torch.cdist(xj, (1 - s) * Rf).pow(2)
            logits = logits + (-D / (2 * tau * s * s)) / n_j
        if 0 < top_k < M:
            th = logits.topk(top_k, dim=1).values[:, -1:]
            logits = logits.masked_fill(logits < th, float("-inf"))
        w = torch.softmax(logits, dim=1)
        mu = (w @ Rf).reshape(d0.shape).to(d0.dtype)
        g = gamma0 * s * s
        dp[0] = d0 + g * (mu - d0)
        state["hits"] += 1
        return join(dp, den, shapes)

    fn.state = state
    return fn
