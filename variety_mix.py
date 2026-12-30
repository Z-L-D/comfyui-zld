# variety_mix.py
#
# Variety Mix: get back the variety a reward-tuned model lost, at no extra compute. MOSAIC (arXiv 2612.44956, MIT).
#
# A tuned model draws eight correct boats that are all the same boat. Its other settings (a weaker LoRA, the base model,
# reworded prompts, another cfg) still draw the lost ones. So a grid of k pictures is shared out among settings:
#   Record   per setting and prompt: picture embeddings + which pictures are correct
#   modes    the correct pictures of one prompt, all settings together, clustered (average linkage, cosine distance)
#   Cov_k    expected number of different correct pictures in a grid. With c of a setting's n pictures in mode m, a draw of
#            s of them misses the mode with probability C(n - c, s) / C(n, s); the factors of all settings multiply, and
#            Cov = sum over modes of (1 - product)
#   A_k      expected share of correct pictures
#   Plan     Algorithm 1: for 12 values of lambda from 0 to 1e6 fill the k places one by one, each time with the setting
#            that adds most to Cov + lambda * k * A; add every single setting and every tuned / base split; keep the
#            candidate with the largest Cov whose accuracy is at least the tuned model's minus 2 points
#            (ours: that winner is then improved by moving single places between settings, as the 12 values are coarse)
#
# From the paper: 16 pictures per setting and prompt, 50 to 75 prompts, DINOv2 distance 0.34. Its own mode definition for
# layout prompts (object boxes from a detector) is not included; it reports DINOv2 clusters as the cross-check of that.

import hashlib
import json
import math
import os
import re

import torch

from .runlog import safe_tag

LOG = "[ZLD][VarietyMix]"
SUB = "zld_variety"
LAMBDAS = (0.0,) + tuple(2.0 ** e for e in range(-2, 8)) + (1e6,)


def folder(menu):
    import folder_paths
    root = os.path.realpath(os.path.join(folder_paths.get_output_directory(), SUB))
    p = os.path.realpath(os.path.join(root, safe_tag(menu) or "menu"))
    if os.path.dirname(p) != root:
        raise ValueError("bad menu name")
    return p


def parse_correct(text, n):
    """'all', or one yes / no / 1 / 0 / true / false per picture in order."""
    t = str(text or "").strip().lower()
    if t in ("", "all"):
        return [True] * n
    w = re.findall(r"\b(yes|no|true|false|1|0)\b", t)
    if len(w) != n:
        raise ValueError(f"{LOG} {n} pictures but {len(w)} yes / no answers in the 'correct' text.")
    return [v in ("yes", "true", "1") for v in w]


def record(emb, correct, menu, setting, prompt, replace=False):
    """Adds pictures to a setting's pool for this prompt; returns the pool's size."""
    from safetensors import safe_open
    from safetensors.torch import save_file
    d = folder(menu)
    os.makedirs(d, exist_ok=True)
    key = hashlib.sha256(json.dumps([setting.strip(), prompt.strip()]).encode()).hexdigest()[:20]
    p = os.path.join(d, key + ".safetensors")
    emb = torch.nn.functional.normalize(emb.detach().float().cpu().flatten(1), dim=-1)
    ok = torch.tensor([bool(c) for c in correct])
    if os.path.exists(p) and not replace:
        with safe_open(p, framework="pt") as f:
            old, was = f.get_tensor("emb"), f.get_tensor("correct")
        if old.shape[1] != emb.shape[1]:
            raise ValueError(f"{LOG} menu '{menu}' was recorded with another vision model; use one model per menu.")
        emb, ok = torch.cat((old, emb)), torch.cat((was, ok))
    save_file({"emb": emb.contiguous(), "correct": ok}, p + ".tmp", metadata={"setting": setting.strip(), "prompt": prompt.strip()})
    os.replace(p + ".tmp", p)
    return emb.shape[0], int(ok.sum())


def load(menu):
    """{prompt: {setting: (embeddings, correct)}}"""
    from safetensors import safe_open
    d, out = folder(menu), {}
    for f in sorted(os.listdir(d)) if os.path.isdir(d) else []:
        if f.endswith(".safetensors"):
            with safe_open(os.path.join(d, f), framework="pt") as s:
                m = s.metadata() or {}
                out.setdefault(m.get("prompt", ""), {})[m.get("setting", "")] = (s.get_tensor("emb"), s.get_tensor("correct"))
    return out


def clusters(emb, thr):
    """Average-linkage clusters cut at cosine distance thr."""
    n = emb.shape[0]
    if n < 2:
        return [0] * n
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import pdist
    d = pdist(emb.double().numpy(), "cosine").clip(0, 2)
    return (fcluster(linkage(d, method="average"), t=thr, criterion="distance") - 1).tolist()


def tabulate(data, thr):
    """(settings, [per prompt {setting: (n, correct, {mode: count})}]) for prompts every setting has seen."""
    names = sorted({s for p in data.values() for s in p})
    rows = []
    for prompt, by in data.items():
        if set(by) != set(names):
            continue
        embs, who = [], []
        for s in names:
            e, ok = by[s]
            embs.append(e[ok])
            who += [s] * int(ok.sum())
        lab = clusters(torch.cat(embs), thr)
        cnt = {s: {} for s in names}
        for s, m in zip(who, lab):
            cnt[s][m] = cnt[s].get(m, 0) + 1
        rows.append({s: (int(by[s][1].numel()), int(by[s][1].sum()), cnt[s]) for s in names})
    return names, rows


def coverage(rows, shares):
    """Expected number of different correct pictures, mean over prompts."""
    tot = 0.0
    for r in rows:
        modes = {m for s in shares for m in r[s][2]}
        for m in modes:
            miss = 1.0
            for s, k in shares.items():
                n, _, c = r[s]
                miss *= math.comb(n - c.get(m, 0), k) / math.comb(n, k)
            tot += 1 - miss
    return tot / max(len(rows), 1)


def accuracy(rows, shares):
    k = sum(shares.values())
    return sum(q * r[s][1] / r[s][0] for r in rows for s, q in shares.items()) / (max(k, 1) * max(len(rows), 1))


def plan(names, rows, k, tuned, base="", allowed_drop=0.02):
    """Algorithm 1. Returns (shares, coverage, accuracy, table of single settings, target)."""
    if tuned not in names:
        raise ValueError(f"{LOG} the tuned setting '{tuned}' has no recorded pictures. Recorded: {', '.join(names) or 'nothing'}")
    least = min(r[s][0] for r in rows for s in names)
    if k > least:
        raise ValueError(f"{LOG} a grid of {k} needs at least {k} recorded pictures per setting and prompt; the smallest pool has {least}.")
    cand = [{s: k} for s in names]
    if base in names and base != tuned:
        cand += [{tuned: k - j, base: j} for j in range(1, k)]
    for lam in LAMBDAS:
        s = {}
        for _ in range(k):
            best = max(names, key=lambda j: (lambda t: coverage(rows, t) + lam * sum(t.values()) * accuracy(rows, t))({**s, j: s.get(j, 0) + 1}))
            s[best] = s.get(best, 0) + 1
        cand.append(s)
    target = accuracy(rows, {tuned: k}) - allowed_drop
    ok = [c for c in cand if accuracy(rows, c) >= target - 1e-9]
    best = max(ok, key=lambda c: (coverage(rows, c), -len(c)))
    while True:                                     # ours: move one place at a time while that helps
        moves = []
        for a in list(best):
            for b in names:
                if b != a:
                    c = {**best, a: best[a] - 1, b: best.get(b, 0) + 1}
                    c = {s: q for s, q in c.items() if q}
                    if accuracy(rows, c) >= target - 1e-9:
                        moves.append(c)
        c = max(moves, key=lambda c: coverage(rows, c), default=None)
        if c is None or coverage(rows, c) <= coverage(rows, best) + 1e-9:
            break
        best = c
    table = [(s, coverage(rows, {s: k}), accuracy(rows, {s: k})) for s in names]
    return best, coverage(rows, best), accuracy(rows, best), table, target


def debt(rows, tuned, base, k):
    """(ideal, tuned) coverage on prompts where the base has at least k correct pictures: the ideal is right as often as
    the tuned model and draws its correct pictures in the base's proportions."""
    ideal = have = 0.0
    used = [r for r in rows if r[base][1] >= k]
    for r in used:
        p = r[tuned][1] / r[tuned][0]
        ideal += sum(1 - (1 - p * c / r[base][1]) ** k for c in r[base][2].values())
        have += coverage([r], {tuned: k})
    return (ideal / len(used), have / len(used), len(used)) if used else None


def parse_settings(text):
    """'name | lora=0.75 | cfg=4 | rewrite' lines -> {name: {lora, cfg, rewrite}}"""
    out = {}
    for line in str(text or "").splitlines():
        parts = [p.strip() for p in line.split("|")]
        if not parts[0] or parts[0].startswith("#"):
            continue
        d = {"lora": 1.0, "cfg": None, "rewrite": False}
        for p in parts[1:]:
            k, _, v = (t.strip().lower() for t in p.partition("="))
            if k == "rewrite":
                d["rewrite"] = v not in ("0", "no", "false")
            elif k in ("lora", "cfg"):
                d[k] = float(v)
            elif k:
                raise ValueError(f"{LOG} unknown option '{p}' in setting '{parts[0]}' (use lora=, cfg=, rewrite)")
        out[parts[0]] = d
    return out


def parse_shares(text):
    out = {}
    for p in re.split(r"[,\n]", str(text or "")):
        if p.strip():
            name, _, n = p.rpartition(":")
            if not name.strip() or not n.strip().isdigit():
                raise ValueError(f"{LOG} write shares as 'setting: count', separated by commas; got '{p.strip()}'")
            out[name.strip()] = int(n)
    return out


def expand(settings, shares, prompt, rewrites, cfg, seed):
    """One row per picture: (prompt, lora strength, cfg, seed, setting). Every picture gets its own seed."""
    lines = [r.strip() for r in str(rewrites or "").splitlines() if r.strip()]
    rows, at = [], 0
    for name, n in shares.items():
        if name not in settings:
            raise ValueError(f"{LOG} the shares name '{name}', which is not in the settings list ({', '.join(settings)})")
        d = settings[name]
        if d["rewrite"] and not lines:
            raise ValueError(f"{LOG} setting '{name}' uses reworded prompts, but the rewrites box is empty.")
        for _ in range(n):
            text = lines[(seed + at) % len(lines)] if d["rewrite"] else prompt
            rows.append((text, d["lora"], cfg if d["cfg"] is None else d["cfg"], (seed + len(rows)) % (1 << 63), name))
            at += d["rewrite"]
    return rows
