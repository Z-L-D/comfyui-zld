# events.py
#
# Ordered events: construct, verify, repair (digest 2026-12-08, synthesis S1).
#
#   construct  An ordered event list ("a man opens the door / he walks in / he sits
#              down") becomes Timed Prompt Guider windows on the video stream: each
#              event gets a share of the clip in order, with soft edges, mixed with
#              the global prompt. The order is built in, not hoped for.
#   verify     Event Order Verifier, a search scorer (ZLD_SCORER) for Seed Pruning
#              and NR-SMC. For a candidate's x0 it re-noises to a probe sigma (one
#              fixed noise shared by every event and candidate) and asks the model,
#              per event prompt, for x0 again. Per frame, an event's evidence is how
#              much closer its prediction lands to the candidate than the global
#              prompt's does (a diffusion classifier, per frame). Each frame is then
#              shared between events by a softmax, giving each event a centre in
#              time. Score = soft fraction of event pairs in the right order
#              + coverage of each event's own window. Model-agnostic: no attention
#              hooks, (events + 1) model calls per candidate per probe.
#   repair     Search Recycler event_repair: a recycled candidate keeps its x0 and
#              gets its own windows, each moved against the error the verifier
#              measured (an event that landed late gets an earlier window) and
#              widened when the event barely showed. Cheaper and more targeted than
#              a VLM prompt rewrite.
#
# LogicDirector (digest #8) does the verify step with cross-attention evidence and
# a single proposal; here the evidence comes from model predictions so the same
# scorer works on MiniMax H3, LTX-2, Wan-style video and AV latents alike.

import contextlib
import math
import re

import torch

import comfy.samplers

from .guidance_utils import split, no_prefix_cache

LOG = "[ZLD][Events]"


# ----------------------------------------------------------------------------
# construct
# ----------------------------------------------------------------------------

def parse_events(text):
    """One event per line (or 'A then B then C'); an optional leading 'weight:' sets its relative length.
    -> [(weight, caption)]"""
    text = (text or "").strip()
    lines = [l.strip() for l in re.split(r"[\n;]", text) if l.strip()]
    if len(lines) == 1 and re.search(r"\bthen\b", lines[0], re.I):
        lines = [p.strip(" ,.") for p in re.split(r",?\s*\b(?:and then|then)\b\s*", lines[0], flags=re.I) if p.strip(" ,.")]
    out = []
    for l in lines:
        m = re.match(r"^\s*([\d.]+)\s*[:=]\s*(.+)$", l)
        if m:
            out.append((max(float(m.group(1)), 1e-3), m.group(2).strip()))
        else:
            out.append((1.0, l))
    return out


def event_windows(weights, overlap=0.1):
    """Consecutive windows over [0, 1] proportional to the weights, each widened by overlap/2 on both
    inner edges (the soft ramps then cross-fade neighbouring events)."""
    tot = float(sum(weights))
    cuts = [0.0]
    for w in weights:
        cuts.append(cuts[-1] + w / tot)
    cuts[-1] = 1.0
    wins = []
    for j in range(len(weights)):
        a, b = cuts[j], cuts[j + 1]
        if j > 0:
            a = max(0.0, a - overlap / 2)
        if j < len(weights) - 1:
            b = min(1.0, b + overlap / 2)
        wins.append((a, b))
    return wins


# ----------------------------------------------------------------------------
# verify
# ----------------------------------------------------------------------------

def _guider_of(model_wrap):
    return getattr(model_wrap, "guider", model_wrap)


def _frame_err(pred, x0, shapes):
    """Per-frame mean squared difference of the video parts -> [T] (batch averaged)."""
    pv = split(pred, shapes)[0].float()
    xv = split(x0, shapes)[0].float()
    d = (pv - xv) ** 2
    if d.ndim == 5:
        return d.mean(dim=(1, 3, 4)).mean(0)
    return d.reshape(d.shape[0], -1).mean(1).mean(0).reshape(1)


class EventOrderVerifier:
    needs_guider = True
    kind = "event order"

    def __init__(self, probe_sigmas=(0.6,), order_weight=1.0, coverage_weight=0.5, sharpness=4.0, seed=0,
                 events_raw=None, windows=None):
        self.probes = [float(s) for s in probe_sigmas]
        self.wo, self.wc = float(order_weight), float(coverage_weight)
        self.sharp = float(sharpness)
        self.seed = int(seed)
        self.events_raw = events_raw          # [raw CONDITIONING] when the guider has no event windows
        self.windows = windows                # [(a, b)] fractions for events_raw
        self._proc = None
        self.last = {}                        # x0 data_ptr -> diagnostics, for event repair
        self.warned = False
        self.calls = 0

    # the events: the Timed Prompt Guider's own windows when the search runs one, else our own list
    def events(self, model_wrap, x_like):
        g = _guider_of(model_wrap)
        wins = getattr(g, "windows", None)
        if wins and all(f"window_{j}" in g.conds for j in range(len(wins))):
            cs = float(getattr(g, "clip_s", 0.0) or 0.0)
            fr = [((a / cs, b / cs) if cs > 0 else (a, b)) for a, b in wins]
            return [g.conds[f"window_{j}"] for j in range(len(wins))], fr, g
        if self.events_raw:
            if self._proc is None:
                from .search import process_cond
                self._proc = [process_cond(model_wrap, r, x_like, None, None, self.seed) for r in self.events_raw]
            return self._proc, list(self.windows), g
        return None, None, g

    def evidence(self, model_wrap, x0, shapes):
        """[J, T] evidence per event and latent frame, [T] reference error; None if not a video."""
        inner = model_wrap.inner_model
        conds, wins, g = self.events(model_wrap, x0)
        if conds is None:
            if not self.warned:
                print(f"{LOG} Event Order Verifier: no events (use an Ordered Events / Timed Prompt Guider, or give "
                      f"the verifier its own events and clip); scoring 0.")
                self.warned = True
            return None, None, None
        v = split(x0, shapes)[0]
        if v.ndim != 5 or v.shape[2] < 2:
            if not self.warned:
                print(f"{LOG} Event Order Verifier needs a video latent; scoring 0.")
                self.warned = True
            return None, None, None
        mo = no_prefix_cache(getattr(g, "model_options", {}) or {})
        neutral = g.conds.get("positive")
        ms = inner.model_sampling
        gen = torch.Generator(device="cpu").manual_seed(self.seed + 4242)
        eps = torch.randn(x0.shape, generator=gen, dtype=torch.float32).to(x0.device, x0.dtype)
        E = None
        ref = None
        for s in self.probes:
            st = torch.full((x0.shape[0],), s, device=x0.device, dtype=torch.float32)
            x = ms.noise_scaling(st.reshape(-1), eps, x0)
            e_n = _frame_err(comfy.samplers.calc_cond_batch(inner, [neutral], x, st, mo)[0], x0, shapes)
            ev = []
            for c in conds:
                e_j = _frame_err(comfy.samplers.calc_cond_batch(inner, [c], x, st, mo)[0], x0, shapes)
                ev.append(e_n - e_j)
            self.calls += 1 + len(conds)
            ev = torch.stack(ev) / e_n.mean().clamp_min(1e-8)
            E = ev if E is None else E + ev
            ref = e_n if ref is None else ref + e_n
        return E / len(self.probes), wins, ref

    def assign(self, E):
        """Soft ownership of each frame by the events [J, T]."""
        sd = E.std().clamp_min(1e-8)
        return torch.softmax(self.sharp * E / sd, 0)

    def __call__(self, x0, shapes, model_wrap=None):
        if model_wrap is None:
            return 0.0
        E, wins, _ = self.evidence(model_wrap, x0, shapes)
        if E is None:
            return 0.0
        J, T = E.shape
        P = self.assign(E)                                            # [J, T]
        t = (torch.arange(T, dtype=torch.float32) + 0.5) / T
        mass = P.sum(1).clamp_min(1e-6)
        centers = (P * t).sum(1) / mass
        if J > 1:
            gaps = centers[1:] - centers[:-1]
            order = float(torch.sigmoid(gaps / 0.05).mean())
        else:
            order = 1.0
        cov = []
        for j, (a, b) in enumerate(wins):
            W = ((t >= a) & (t < b)).float()
            if W.sum() == 0:
                W = (t - (a + b) / 2).abs().eq((t - (a + b) / 2).abs().min()).float()
            cov.append(float((P[j] * W).sum() / W.sum()))
        coverage = sum(cov) / len(cov)
        score = self.wo * order + self.wc * coverage
        if len(self.last) > 128:
            self.last.clear()
        self.last[x0.data_ptr()] = {"centers": centers.tolist(), "windows": list(wins), "coverage": cov,
                                    "order": order}
        return float(score)

    # -- repair ------------------------------------------------------------------
    def repaired_windows(self, model_wrap, x0, strength=0.5, widen=0.15):
        """Windows (in the guider's units) moved against the measured timing error; None if unknown."""
        d = self.last.get(x0.data_ptr())
        g = _guider_of(model_wrap)
        if d is None or getattr(g, "windows", None) is None:
            return None
        cs = float(getattr(g, "clip_s", 0.0) or 0.0)
        out = []
        for (a, b), m, c in zip(d["windows"], d["centers"], d["coverage"]):
            mid = (a + b) / 2
            half = min(0.5, (b - a) / 2 * (1.0 + widen * (1.0 - c)))
            # move against the error, at most half a window per repair; a window at the clip edge shrinks
            # toward it instead of leaving the clip
            shift = max(-(b - a) / 2, min((b - a) / 2, -strength * (m - mid)))
            nm = mid + shift
            na, nb = max(0.0, nm - half), min(1.0, nm + half)
            if nb - na < 0.25 * (b - a):
                na, nb = a, b
            out.append((na * cs, nb * cs) if cs > 0 else (na, nb))
        return out


@contextlib.contextmanager
def windows_as(model_wrap, windows):
    """Run with a candidate's own event windows on the Timed Prompt Guider."""
    g = _guider_of(model_wrap)
    if windows is None or getattr(g, "windows", None) is None or len(windows) != len(g.windows):
        yield
        return
    old = g.windows
    g.windows = list(windows)
    g._masks = None
    try:
        yield
    finally:
        g.windows = old
        g._masks = None


def score_with(scorer, model_wrap, x0, shapes):
    """Call a search scorer; the ones that need the guider (Event Order Verifier) get it."""
    if getattr(scorer, "needs_guider", False):
        return scorer(x0, shapes, model_wrap)
    return scorer(x0, shapes)
