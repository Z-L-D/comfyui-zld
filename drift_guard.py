# drift_guard.py
#
# Drift Report and Drift Correct for video made in chunks. Idea from ComfyUI-VideoFlow-Guard (kageya982955, MIT): measure in
# CIE Lab against a good frame, then correct or stop the run. What is different here:
#   - It compares like with like: the frames at the start of a clip that repeat the end of the clip before. The content is
#     the same, so any difference is drift, and a pan into a dark corner is not mistaken for one. Without repeated frames
#     it compares the two sides of a join and takes off the change that frames normally make from one to the next.
#   - It measures the black point, white point, contrast and fine texture as well as the average colour, because crushed
#     blacks and bolder lines leave the average alone.
#   - It fits a slope over all clips, because 2% per clip passes every single check.
#   - The correction is one fixed curve per clip (or a slide from one curve to another when the clip also has to meet
#     footage at its end), never a new match for every frame.
# The limits are starting points chosen here, not published values. Correcting afterwards cannot bring back lost detail.

import json
import math

import torch
import torch.nn.functional as F

LOG = "[ZLD][Drift]"
_M = torch.tensor([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]], dtype=torch.float64)
_W = _M.sum(1)                                    # D65 white of the sRGB matrix, so that white is exactly (100, 0, 0)
_E, _K = 216 / 24389, 24389 / 27
QS = (0.02, 0.1, 0.25, 0.5, 0.75, 0.9, 0.98)


def rgb_to_lab(x):
    x = x[..., :3].float()
    lin = torch.where(x <= 0.04045, x / 12.92, ((x.clamp_min(0) + 0.055) / 1.055) ** 2.4)
    t = (lin @ _M.T.to(x)) / _W.to(x)
    f = torch.where(t > _E, t.clamp_min(1e-12) ** (1 / 3), (_K * t + 16) / 116)
    return torch.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def lab_to_rgb(lab):
    fy = (lab[..., 0] + 16) / 116
    f = torch.stack([fy + lab[..., 1] / 500, fy, fy - lab[..., 2] / 200], -1)
    t = torch.where(f ** 3 > _E, f ** 3, (116 * f - 16) / _K)
    lin = (t * _W.to(lab)) @ torch.linalg.inv(_M).T.to(lab)
    return torch.where(lin <= 0.0031308, 12.92 * lin, 1.055 * lin.clamp_min(1e-12) ** (1 / 2.4) - 0.055)


def _small(frames, side=320):
    h, w = frames.shape[1:3]
    k = min(1.0, side / max(h, w))
    x = frames[..., :3].float().movedim(-1, 1)
    return (F.interpolate(x, size=(max(8, round(h * k)), max(8, round(w * k))), mode="area") if k < 1 else x).movedim(1, -1)


def _keep(mask, frames, small):
    """[N,h,w] weights: 1 = measure here. The mask marks what to leave out."""
    n, h, w = small.shape[:3]
    if mask is None:
        return torch.ones(n, h, w, dtype=torch.bool)
    m = mask.float().reshape(-1, *mask.shape[-2:])
    m = m[torch.linspace(0, len(m) - 1, n).round().long()] if len(m) not in (1, n) else m.expand(n, -1, -1)
    return F.interpolate(m[:, None], size=(h, w), mode="area")[:, 0] < 0.5


@torch.no_grad()
def measure(frames, mask=None):
    """[N, 11]: L a b averages, 7 lightness quantiles (2% = black point, 98% = white point), fine texture."""
    out = []
    for i in range(len(frames)):
        s = _small(frames[i:i + 1].cpu())
        lab = rgb_to_lab(s)[0]
        k = _keep(None if mask is None else mask[min(i, len(mask) - 1)][None].cpu() if mask.ndim == 3 else mask.cpu(), None, s)[0]
        L = lab[..., 0]
        blur = F.avg_pool2d(F.pad(L[None, None], (1, 1, 1, 1), mode="replicate"), 3, 1)[0, 0]
        if not bool(k.any()):
            k = torch.ones_like(k)
        v = lab[k]
        out.append(torch.cat([v.mean(0), torch.quantile(v[:, 0], torch.tensor(QS)), (L - blur).abs()[k].mean()[None]]))
    return torch.stack(out)


def difference(a, b):
    """b against a, both [11] or averaged from [n, 11]."""
    a, b = (t.reshape(-1, t.shape[-1]).mean(0) for t in (a, b))
    d = b - a
    ca, cb = (float(t[9] - t[3]) for t in (a, b))
    r = {"lightness": float(d[0]), "colour": float(d[1:3].norm()), "warmer": float(d[2]), "black": float(d[3]), "white": float(d[9]),
         "contrast_pct": 100 * (cb / max(ca, 1e-3) - 1), "texture_pct": 100 * (float(b[10]) / max(float(a[10]), 1e-3) - 1)}
    r["score"] = max(float(d[:3].norm()), abs(r["black"]), abs(r["white"]))
    return r


def say(r):
    p = []
    if abs(r["lightness"]) >= 0.5:
        p.append(f"{abs(r['lightness']):.1f} {'darker' if r['lightness'] < 0 else 'lighter'}")
    if abs(r["contrast_pct"]) >= 2:
        p.append(f"{abs(r['contrast_pct']):.0f}% {'more' if r['contrast_pct'] > 0 else 'less'} contrast")
    if r["colour"] >= 0.5:
        p.append(f"colour off by {r['colour']:.1f}")
    if abs(r["texture_pct"]) >= 5:
        p.append(f"{abs(r['texture_pct']):.0f}% {'more' if r['texture_pct'] > 0 else 'less'} fine texture")
    return ", ".join(p) or "no visible change"


def _ranges(text, n):
    skip = set()
    for part in (text or "").replace(";", ",").split(","):
        if part.strip():
            a, _, b = part.strip().partition("-")
            try:
                skip |= set(range(max(1, int(a)), min(n, int(b or a)) + 1))
            except ValueError:
                raise ValueError(f"Drift Report: ignore_frames should look like '120-180, 300-320', not {part.strip()!r}.")
    return {i - 1 for i in skip}


def cuts(st):
    """Frame indices that start a new shot: the measurements jump far more than they do nearby."""
    if len(st) < 3:
        return set()
    d = (st[1:, :10] - st[:-1, :10]).abs().amax(1)
    base = d.median()
    return {i + 1 for i in range(len(d)) if float(d[i]) > max(20.0, 12 * float(base))}


def analyse(frames, clip_frames, overlap=0, previous=None, mask=None, ignore="", limit=3.0, texture_limit=25.0, slope_limit=1.0):
    n = len(frames)
    size = n if clip_frames <= 0 else int(clip_frames)
    st = measure(frames, mask)
    skip = _ranges(ignore, n)
    clips = [(a, min(a + size, n)) for a in range(0, n, size)]
    clips = [c for c in clips if c[1] - c[0] > 0]
    new = cuts(st)
    step = (st[1:, :10] - st[:-1, :10])
    usual = max(0.0, float(torch.stack([step[:, :3].norm(dim=1), step[:, 3].abs(), step[:, 9].abs()]).amax(0).median())) if n > 1 else 0.0
    joins = []

    def add(label, a, b, where, same):
        if any(w in skip for w in where):
            return
        r = difference(a, b)
        if not same:
            if where[0] in new:
                joins.append({"join": label, "note": "a cut: not compared"})
                return
            r["score"] = max(0.0, r["score"] - usual)
        r.update({"join": label, "same_content": same, "over": r["score"] > limit or (same and abs(r["texture_pct"]) > texture_limit)})
        joins.append(r)
    if previous is not None:
        k = max(1, overlap)
        ps = measure(previous[-k:], None)
        add("start", ps, st[:min(k, n)], [0], overlap > 0)
    for i in range(1, len(clips)):
        a, b = clips[i]
        if overlap > 0:
            k = min(overlap, b - a, a - clips[i - 1][0])
            add(f"clip {i} to {i + 1}", st[a - k:a], st[a:a + k], [a], True)
        else:
            add(f"clip {i} to {i + 1}", st[a - 1:a], st[a:a + 1], [a], False)
    res = {"frames": n, "clips": len(clips), "joins": joins, "slope": None}
    means = [st[[f for f in range(a, b) if f not in skip] or [a]].mean(0) for a, b in clips]
    if len(means) >= 3:
        y = torch.stack(means).double()
        x = torch.arange(len(means), dtype=torch.float64)
        x = x - x.mean()
        k = (x[:, None] * (y - y.mean(0))).sum(0) / x.square().sum()
        fit = y.mean(0) + x[:, None] * k
        left = (y - fit).square().sum(0) / (y - y.mean(0)).square().sum(0).clamp_min(1e-9)
        c0 = max(float(y[0, 9] - y[0, 3]), 1e-3)
        res["slope"] = {"lightness_per_clip": float(k[0]), "warmer_per_clip": float(k[2]), "black_per_clip": float(k[3]), "white_per_clip": float(k[9]),
                        "contrast_pct_per_clip": 100 * float(k[9] - k[3]) / c0, "steady": 1 - float(left[[0, 3, 9][int(k[[0, 3, 9]].abs().argmax())]])}
        s = res["slope"]
        big = max(abs(s["lightness_per_clip"]), abs(s["black_per_clip"]), abs(s["white_per_clip"]))
        s["over"] = big * (len(means) - 1) > 2 * limit and s["steady"] > 0.8
        s["seen"] = big > 0.2 and s["steady"] > 0.8
    res["drift"] = any(j.get("over") for j in joins)
    res["slide"] = bool(res["slope"] and res["slope"]["over"])
    lines = [f"{n} frames, {len(clips)} clip{'s' if len(clips) != 1 else ''}. A score of about 2 is just visible side by side; limit {limit:g}."]
    for j in joins:
        lines.append(f"{j['join']}: {j['note']}" if "note" in j else f"{j['join']}: score {j['score']:.1f}{' OVER' if j['over'] else ''}  ({say(j)})")
    if not joins:
        lines.append("Nothing to compare: set clip_frames, or connect the clip before.")
    if res["slope"] and res["slope"]["seen"]:
        s = res["slope"]
        lines.append(f"Slow slide over the chain: lightness {s['lightness_per_clip']:+.2f} and contrast {s['contrast_pct_per_clip']:+.1f}% per clip" + (", OVER in total" if s["over"] else "") + " (a pan or a planned lighting change does this too)")
    res["text"] = "\n".join(lines)
    res["stats"], res["bounds"] = st, clips
    return res


def graph(res, w=960, h=420):
    from PIL import Image, ImageDraw
    import numpy as np
    im = Image.new("RGB", (w, h), (24, 26, 30))
    d = ImageDraw.Draw(im)
    st, l, r, t, b = res["stats"], 46, w - 14, 30, h - 28
    n = max(1, len(st) - 1)
    X, Y = (lambda i: l + (r - l) * i / n), (lambda v: b - (b - t) * max(0, min(100, float(v))) / 100)
    for v in (0, 25, 50, 75, 100):
        d.line([(l, Y(v)), (r, Y(v))], fill=(52, 56, 64))
        d.text((12, Y(v) - 6), str(v), fill=(150, 155, 165))
    named = {j["join"]: j for j in res["joins"]}
    for i, (a, _) in enumerate(res["bounds"][1:], 1):
        j = named.get(f"clip {i} to {i + 1}", {})
        d.line([(X(a), t), (X(a), b)], fill=(235, 90, 70) if j.get("over") else (90, 96, 108))
        if "score" in j:
            d.text((X(a) + 3, t + 2 + 12 * (i % 2)), f"{j['score']:.1f}", fill=(235, 90, 70) if j.get("over") else (170, 175, 185))
    for k, col, name in ((9, (240, 205, 110), "white point"), (0, (120, 190, 250), "average lightness"), (3, (190, 140, 240), "black point")):
        pts = [(X(i), Y(v)) for i, v in enumerate(st[:, k].tolist())]
        d.line(pts if len(pts) > 1 else pts * 2, fill=col, width=2)
        d.text((l + {9: 0, 0: 110, 3: 250}[k], 10), name, fill=col)
    d.text((l, h - 20), f"frame 1 to {len(st)}; vertical lines are joins with their score", fill=(150, 155, 165))
    return torch.from_numpy(np.asarray(im).astype("float32") / 255)[None]


# ----------------------------------------------------------------------------------------------------------------- correction

def curve(target, current, max_change):
    """Lightness curve (knots) and colour offset that carry `current` onto `target`, held within max_change (of 100)."""
    a, b = (t.reshape(-1, t.shape[-1]).mean(0).double() for t in (current, target))
    x, d = a[3:10].tolist(), (b[3:10] - a[3:10]).clamp(-max_change, max_change).tolist()
    xs, ys = [0.0], [0.0]
    for u, v in zip(x, d):
        if u - xs[-1] < 0.75:                                   # flat parts of the picture give no slope
            continue
        lo, hi = 0.7 * (u - xs[-1]), 1.4 * (u - xs[-1])
        y = ys[-1] + min(max(u + v - ys[-1], lo), hi)
        xs.append(u)
        ys.append(min(max(y, u - max_change), u + max_change, ))
    if xs[-1] < 99.25:
        xs.append(100.0)
        ys.append(max(100.0, ys[-1]))
    off = (b[1:3] - a[1:3]).clamp(-max_change, max_change)
    return torch.tensor(xs), torch.tensor(ys), off.float()


def _apply(L, xs, ys):
    xs, ys = xs.to(L), ys.to(L)
    i = torch.searchsorted(xs, L.contiguous().clamp(0, 100)).clamp(1, len(xs) - 1)
    f = (L - xs[i - 1]) / (xs[i] - xs[i - 1])
    return ys[i - 1] + f * (ys[i] - ys[i - 1])


@torch.no_grad()
def correct(frames, previous=None, following=None, overlap=1, strength=1.0, max_change=10.0, let_go=0, mask=None):
    """One curve from the join with `previous`, one from the join with `following`; a straight slide between them."""
    if previous is None and following is None:
        raise ValueError("Drift Correct: connect the clip before, the footage after, or both.")
    n, k = len(frames), max(1, int(overlap))
    ends, notes = [], []
    for ref, mine, name in ((previous, frames[:k], "start"), (following, frames[-k:], "end")):
        if ref is None:
            ends.append(None)
            continue
        ref = ref[-len(mine):] if name == "start" else ref[:len(mine)]
        a, b = measure(ref), measure(mine, None if mask is None else (mask[:k] if name == "start" else mask[-k:]) if mask.ndim == 3 and len(mask) == n else mask)
        if mask is not None:
            m = (mask[:k] if name == "start" else mask[-k:]) if mask.ndim == 3 and len(mask) == n else mask
            a = measure(ref, m)
        ends.append(curve(a, b, max_change))
        notes.append(f"{name}: {say(difference(a, b))}")
    out = frames.clone().float()
    for i in range(n):
        t = i / max(1, n - 1)
        if ends[0] is not None and ends[1] is not None:
            w = (1 - t, t)
        elif ends[0] is not None:
            w = (max(0.0, 1 - i / let_go) if let_go > 0 else 1.0, 0.0)
        else:
            w = (0.0, max(0.0, 1 - (n - 1 - i) / let_go) if let_go > 0 else 1.0)
        if strength * max(w) <= 0:
            continue
        rgb = frames[i, ..., :3].float()
        lab = rgb_to_lab(rgb)
        new = lab.clone()
        for e, u in zip(ends, w):
            if e is not None and u > 0:
                new[..., 0] += strength * u * (_apply(lab[..., 0], e[0], e[1]) - lab[..., 0])
                # the colour offset fades out in black, which has no colour
                new[..., 1:] += strength * u * e[2].to(lab) * (lab[..., :1] / 20).clamp(0, 1)
        fix = rgb + (lab_to_rgb(new) - lab_to_rgb(lab))          # adding the change keeps an untouched pixel untouched
        if mask is not None:
            m = mask.float().reshape(-1, *mask.shape[-2:])
            m = m[min(i, len(m) - 1)][None, None]
            m = F.interpolate(m, size=rgb.shape[:2], mode="bilinear")[0, 0].to(rgb)[..., None] if m.shape[-2:] != rgb.shape[:2] else m[0, 0].to(rgb)[..., None]
            fix = fix * (1 - m) + rgb * m
        out[i, ..., :3] = fix.clamp(0, 1)
    return out, "; ".join(notes)


def as_json(res):
    r = {k: v for k, v in res.items() if k not in ("stats", "bounds", "text")}
    r["per_frame"] = [[round(float(v), 3) for v in row] for row in res["stats"]]
    r["per_frame_columns"] = ["L", "a", "b"] + [f"L_{int(100 * q)}pct" for q in QS] + ["texture"]
    return json.dumps(r, indent=1, default=lambda o: None if isinstance(o, float) and not math.isfinite(o) else str(o))
