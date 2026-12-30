# lyric_length.py
#
# ACE Lyric Length. ComfyUI's ACE Music Flash loader (comfy/text_encoders/ace_music_flash.py) cuts "caption + lyrics" at
# 4,096 characters before the planner reads it, without a word, like the ACE Music desktop app. LyricStretch (pand0r, MIT)
# raised that number in the app to at most 12,288. This does it for the CLIP that is connected, and says where the second
# limit falls, which cannot be raised: the part that sings reads the first 2,048 tokens of the lyrics.
#
# Everything the planner handles shares 24,576 positions: the text, about 1,024 for the plan and 25 for each second of music.
# The rates below (600 to 800 sung characters a minute) are LyricStretch's own; the notes on speed are advice, not a limit.

import copy
import re

LOG = "[ZLD][LyricLength]"
STOCK, SINGER, POSITIONS, PLAN = 4096, 2048, 24576, 1024
CHARS_PER_TOKEN = 4.4                 # English; used only when no CLIP is connected


def user_text(caption, lyrics, limit):
    """The planner's text exactly as ComfyUI builds it."""
    body = "\n".join(line.strip() for line in lyrics.splitlines())
    if not re.sub(r"\[[^\]]*\]", "", body).strip():
        body = "[Instrumental]"
    return f"# Caption\n{caption.strip()}\n\n# Lyric\n{body}\n"[:limit]


def _is_flash(clip):
    t = getattr(clip, "tokenizer", None)
    return t is not None and hasattr(t, "dit") and hasattr(t, "lm") and t.__class__.__name__ == "AceMusicFlashTokenizer"


def stretch(clip, limit):
    if not _is_flash(clip):
        raise ValueError("ACE Lyric Length raises a limit that only ACE Music Flash has. Connect its CLIP, or leave clip empty to use the report alone.")
    c = clip.clone()
    t = copy.copy(clip.tokenizer)
    inner = clip.tokenizer.tokenize_with_weights

    def tokenize_with_weights(text, *a, **k):
        out = inner(text, *a, **k)
        cut, full = user_text(text, out["lyrics"], STOCK), user_text(text, out["lyrics"], limit)
        if cut not in out["chat"]:
            raise RuntimeError("ACE Lyric Length: this ComfyUI version builds the ACE prompt differently, so the limit could not be moved. Disconnect this node.")
        out["chat"] = out["chat"].replace(cut, full, 1)
        out["tokenizer"] = t
        return out
    t.tokenize_with_weights = tokenize_with_weights
    c.tokenizer = t
    return c


def sections(lyrics):
    """[(tag, text)]"""
    out, tag, buf = [], "", []
    for line in lyrics.splitlines():
        m = re.fullmatch(r"\s*\[([^\]]+)\]\s*", line)
        if m:
            if tag or any(x.strip() for x in buf):
                out.append((tag, "\n".join(buf)))
            tag, buf = m.group(1), []
        else:
            buf.append(line)
    if tag or any(x.strip() for x in buf):
        out.append((tag, "\n".join(buf)))
    return out


def report(caption, lyrics, seconds, limit=STOCK, clip=None):
    """(text, everything fits, first line the singer cannot read or 0)"""
    real = clip is not None and _is_flash(clip)
    count = (lambda s: len(clip.tokenizer.dit.encode(s, add_special_tokens=False).ids)) if real else (lambda s: round(len(s) / CHARS_PER_TOKEN))
    lines, ok = [], True
    full = len(user_text(caption, lyrics, 10 ** 9))
    lines.append(f"Planner: {full} of {limit} characters" + (f" (ComfyUI alone stops at {STOCK})" if full > STOCK >= limit or limit > STOCK else ""))
    if full > limit:
        ok = False
        lines.append(f"  The last {full - limit} characters are cut off. Raise max_characters or split the song.")
    head = "# Languages\nen\n\n# Lyric\n"
    total, lost = count(head + lyrics), 0
    if total > SINGER:
        rows = lyrics.splitlines()
        lo, hi = 0, len(rows)                                 # the first row whose end lies past the limit
        while lo < hi:
            mid = (lo + hi) // 2
            if count(head + "\n".join(rows[:mid + 1])) > SINGER:
                hi = mid
            else:
                lo = mid + 1
        lost, ok = lo + 1, False
        lines.append(f"Singer: {total} of {SINGER} tokens. It stops reading at line {lost}: \"{rows[min(lo, len(rows) - 1)].strip()[:60]}\". This limit is part of the model: split the song there.")
    else:
        lines.append(f"Singer: {total} of {SINGER} tokens" + ("" if real else " (estimated for English; connect the CLIP for the true count)"))
    parts = [(t, x, len(re.sub(r"\s+", " ", x).strip())) for t, x in sections(lyrics)]
    sung = sum(c for *_, c in parts)
    if seconds > 0 and sung:
        rate = 60 * sung / seconds
        note = "crowded: it will sound rushed" if rate > 800 else "leaves room for instrumentals" if rate < 300 else "a usual pace"
        lines.append(f"Pace: {rate:.0f} characters a minute over {seconds:.0f} s, {note}")
        text = count(user_text(caption, lyrics, limit))
        need = text + PLAN + round(25 * seconds)
        if need > POSITIONS:
            ok = False
            lines.append(f"  Text, plan and music need about {need} of the planner's {POSITIONS} positions. Make it shorter.")
    for t, x, c in parts:
        lines.append(f"  [{t or 'no tag'}] {c} characters" + (f", about {60 * c / 700:.0f} s sung" if c else ""))
    return "\n".join(lines), ok, lost
