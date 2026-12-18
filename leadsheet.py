"""Lead sheets for YuE 2 and ACE-Step (audio-to-lead-sheet, arXiv 2612.28192).

The paper ("A2LS") transcribes a song into a lead sheet: one vocal melody, chord symbols and lyrics aligned
to the notes, written as Humdrum **kern with **cdata (Harte chords) and **text (syllables) spines. Its model
code is not public (the repository ships the 100-song evaluation set in that format only), so this module is
the part that can be built now: it reads lead sheets in the paper's format, or as ABC plus a lyrics text (for
example the output of ComfyUI's SheetSage 2 Audio to ABC node), and writes what the two music models take:

* ``to_abc``: ABC in the exact layout ComfyUI's SheetSage 2 writer produces (the layout YuE 2 and ACE Music
  Flash read as their score): header X/T/M/L/Q, a Vocal and an Ins voice, groups of up to four bars, chord
  symbols in quotes on the Vocal voice, full-rest bars written as Z, and the native note speller and duration
  splitter (``comfy.audio_encoders.sheetsage2_abc``), so pitches are spelled the way the models were trained.
* ``prompt_fields``: the lyrics as text lines with section tags, BPM, duration, time signature and key in the
  forms TextEncodeAceStepAudio1.5, ACE Music Flash and YuE 2 take.

A lead sheet here is a plain dict::

    {"title", "key" (SheetSage key name: "D", "Bb", "F#m"), "meter": (n, d), "bpm" (float or None),
     "measures": [{"t", "len", "meter", "key"}],                 # times in quarter notes (Fraction)
     "notes": [{"t", "dur", "pitch" (MIDI or None = rest), "syl"}],   # tied notes are merged
     "chords": [(t, abc_text)], "sections": [(t, label)], "source"}

Syllables follow the kern convention: "jour-" / "-ney" (hyphens join), "my_" (melisma, held over the
following notes).
"""
from __future__ import annotations

import math
import os
import re
from fractions import Fraction

# --------------------------------------------------------------------------------------------- keys

_SHARP_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
_MAJOR_BY_COUNT = {0: "C", 1: "G", 2: "D", 3: "A", 4: "E", 5: "B", 6: "F#", 7: "C#",
                   -1: "F", -2: "Bb", -3: "Eb", -4: "Ab", -5: "Db", -6: "Gb", -7: "Cb"}
_MINOR_BY_COUNT = {0: "Am", 1: "Em", 2: "Bm", 3: "F#m", 4: "C#m", 5: "G#m", 6: "D#m", 7: "A#m",
                   -1: "Dm", -2: "Gm", -3: "Cm", -4: "Fm", -5: "Bbm", -6: "Ebm", -7: "Abm"}
_COUNT_OF = {v: k for k, v in _MAJOR_BY_COUNT.items()}
_COUNT_OF.update({v: k for k, v in _MINOR_BY_COUNT.items()})
_LETTER_PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
# Fifths offset of each mode against the major scale on the same tonic; the "minor" flag says which
# SheetSage key name (major or minor) is written for it, since that vocabulary has only the two.
_MODES = {"ion": (0, False), "maj": (0, False), "dor": (-2, True), "phr": (-4, True), "lyd": (1, False),
          "mix": (-1, False), "aeo": (-3, True), "min": (-3, True), "m": (-3, True), "loc": (-5, True)}

KEYSCALES = [f"{root} {quality}" for quality in ["major", "minor"]
             for root in ["C", "C#", "Db", "D", "D#", "Eb", "E", "F", "F#", "Gb", "G", "G#", "Ab", "A", "A#", "Bb", "B"]]
TIME_SIGNATURES = ["2", "3", "4", "6"]


def _tonic_pc(name):
    pc = _LETTER_PC[name[0].upper()]
    for ch in name[1:]:
        pc += {"#": 1, "b": -1}.get(ch, 0)
    return pc % 12


def _major_count(pc):
    # position of the major key on the circle of fifths, in -6..6 (F# preferred over Gb)
    c = (pc * 7) % 12
    return c - 12 if c > 6 else c


def key_from(tonic, mode):
    """SheetSage key name for a tonic ("E", "Eb", "c#") and a mode word (major, minor, dor, mixo ...)."""
    mode = (mode or "maj").lower()
    off, minor = _MODES.get(mode[:3], _MODES.get(mode, (0, False)))
    name = tonic[0].upper() + tonic[1:]
    raw = (_tonic_pc(name) * 7) % 12   # sharps of the major key on this tonic, 0..11
    if "b" in name[1:]:
        base = raw - 12 if raw > 0 else 0
    elif "#" in name[1:]:
        base = raw
    else:
        base = raw - 12 if raw > 6 else raw
    if name == "Cb":
        base = -7
    count = base + off
    while count > 7:
        count -= 12
    while count < -7:
        count += 12
    if minor:
        return _MINOR_BY_COUNT[count]
    return _MAJOR_BY_COUNT[count]


def key_from_count(count, minor=False):
    return (_MINOR_BY_COUNT if minor else _MAJOR_BY_COUNT)[max(-7, min(7, count))]


def keyscale_of(key):
    """SheetSage key name -> ACE-Step 1.5 'keyscale' value ("F# minor")."""
    minor = key.endswith("m")
    root = key[:-1] if minor else key
    if root == "Cb":
        root = "B"
    if root not in {"C", "C#", "Db", "D", "D#", "Eb", "E", "F", "F#", "Gb", "G", "G#", "Ab", "A", "A#", "Bb", "B"}:
        root = _SHARP_NAMES[_tonic_pc(root)]
    return f"{root} {'minor' if minor else 'major'}"


def time_signature_of(meter):
    n, d = meter
    if n in (2, 3, 4, 6):
        return str(n), ""
    if n == 12:
        return "4", "12/%d written as 4 beats" % d
    if n == 9:
        return "3", "9/%d written as 3 beats" % d
    return "4", "%d/%d has no ACE value; 4 used" % (n, d)

# ------------------------------------------------------------------------------------------- chords

_HARTE_FALLBACK = [("maj9", "maj7"), ("min9", "min7"), ("min11", "min7"), ("add9", "maj"), ("madd9", "min"),
                   ("9", "7"), ("11", "7"), ("13", "7"), ("maj13", "maj7"), ("min13", "min7"),
                   ("aug7", "aug"), ("7(b9)", "7"), ("7(#9)", "7"), ("sus4(b7,9)", "sus4(b7)"), ("6(9)", "maj6"),
                   ("min6(9)", "min6"), ("1", "maj"), ("5", "maj")]
_ABC_QUALITY = {"maj": "", "min": "m", "dim": "dim", "aug": "aug", "7": "7", "maj7": "maj7", "min7": "m7",
                "dim7": "dim7", "hdim7": "m7b5", "sus4": "sus4", "sus2": "sus2", "maj6": "6", "min6": "m6",
                "sus4(b7)": "7sus4", "minmaj7": "m(maj7)"}
_DEGREE_SEMI = (0, 2, 4, 5, 7, 9, 11)


def _native():
    try:
        import comfy.audio_encoders.sheetsage2_abc as ss
        return ss
    except Exception:
        return None


def harte_to_abc(chord):
    """Harte chord ("D:maj", "B:min7/b3", "N") -> ABC chord text ("D", "Bm7/D") or None.
    Uses ComfyUI's SheetSage 2 speller when present; qualities outside its vocabulary are reduced to the
    nearest one it has (add9 -> major, maj9 -> maj7 ...). Returns (text, reduced: bool)."""
    chord = (chord or "").strip()
    if not chord or chord in ("N", "X", ".") or ":" not in chord:
        return None, False
    root, desc = chord.split(":", 1)
    root = root.replace("-", "b")
    quality, _, bass = desc.partition("/")
    reduced = False
    if quality not in _ABC_QUALITY:
        for a, b in _HARTE_FALLBACK:
            if quality == a:
                quality, reduced = b, True
                break
        else:
            q = quality.split("(")[0]
            quality = ("min" if q.startswith("min") else "dim" if q.startswith("dim") else "aug" if q.startswith("aug")
                       else "sus4" if q.startswith("sus") else "maj")
            reduced = True
    harte = f"{root}:{quality}" + (f"/{bass}" if bass else "")
    ss = _native()
    if ss is not None:
        try:
            return ss.chord_symbol_to_abc(harte), reduced
        except Exception:
            try:
                return ss.chord_symbol_to_abc(f"{root}:{quality}"), True
            except Exception:
                return None, True
    text = root + _ABC_QUALITY[quality]
    if bass:
        m = re.fullmatch(r"([b#]*)(\d+)", bass)
        if m:
            deg = int(m.group(2))
            pc = (_tonic_pc(root) + _DEGREE_SEMI[(deg - 1) % 7] + m.group(1).count("#") - m.group(1).count("b")) % 12
            text += "/" + _SHARP_NAMES[pc]
        else:
            text += "/" + bass
    return text, reduced

# --------------------------------------------------------------------------------------------- kern

_KERN_NOTE = re.compile(r"^(?P<open>[\[(&{]*)(?P<dur>\d+)(?P<dots>\.*)(?P<pitch>[a-gA-G]+|r+)(?P<acc>#+|-+|n)?(?P<rest>.*)$")


def _kern_dur(digits, dots):
    n = int(digits)
    base = Fraction(8) if n == 0 else Fraction(4, n)
    total = base
    add = base
    for _ in range(len(dots)):
        add /= 2
        total += add
    return total


def _kern_pitch(letters, acc):
    ch = letters[0]
    if ch.islower():
        octave = 4 + (len(letters) - 1)
    else:
        octave = 3 - (len(letters) - 1)
    pc = _LETTER_PC[ch.upper()]
    if acc:
        pc += acc.count("#") - acc.count("-")
    return 12 * (octave + 1) + pc


def _read_text_input(text, path):
    text = text or ""
    if path and path.strip():
        import folder_paths
        root = os.path.realpath(folder_paths.get_input_directory())
        full = os.path.realpath(os.path.join(root, path.strip()))
        if not full.startswith(root + os.sep):
            raise ValueError("Lead sheet: the file must be inside ComfyUI's input folder.")
        with open(full, "r", encoding="utf-8") as fh:
            text = fh.read()
    return text


def parse_kern(text, bpm=None, title=""):
    """Humdrum lead sheet (**kern melody, optional **cdata / **harm chords and **text lyrics) -> lead sheet."""
    lines = [ln.rstrip("\n\r") for ln in text.splitlines()]
    header = None
    spines = {}
    t = Fraction(0)
    notes, chords, warn = [], [], []
    bar_times = []
    key, meter, key_count = None, (4, 4), None
    tie_open = False
    reduced = 0
    for ln in lines:
        if not ln.strip():
            continue
        if ln.startswith("!!!"):
            m = re.match(r"!!!(\w+):\s*(.*)", ln)
            if m and m.group(1) in ("OTL", "OTP") and not title:
                title = m.group(2).strip()
            if m and m.group(1) == "OMD" and bpm is None:
                mm = re.search(r"(\d+(?:\.\d+)?)", m.group(2))
                if mm:
                    bpm = float(mm.group(1))
            continue
        if ln.startswith("!"):
            continue
        f = ln.split("\t")
        if header is None:
            if not ln.startswith("**"):
                continue
            header = f
            for i, s in enumerate(f):
                kind = s[2:]
                if kind == "kern" and "kern" not in spines:
                    spines["kern"] = i
                elif kind in ("cdata", "harm", "mxhm", "chord", "jazz") and "chord" not in spines:
                    spines["chord"] = i
                elif kind in ("text", "silbe") and "text" not in spines:
                    spines["text"] = i
            if "kern" not in spines:
                raise ValueError("Lead sheet: no **kern spine in the file.")
            continue
        if len(f) != len(header):
            if any(tok in ("*^", "*v") for tok in f):
                raise ValueError("Lead sheet: split or merged spines are not supported (one melody line expected).")
            warn.append("a line has %d fields, header has %d" % (len(f), len(header)))
            continue
        k = f[spines["kern"]]
        if k.startswith("*"):
            if k == "*-":
                break
            for tok in (k,):
                m = re.fullmatch(r"\*([a-gA-G])([#-]*):(\w*)", tok)
                if m:
                    tonic = m.group(1) + m.group(2).replace("-", "b")
                    mode = m.group(3) or ("min" if m.group(1).islower() else "maj")
                    key = key_from(tonic, mode)
                m = re.fullmatch(r"\*k\[(.*)\]", tok)
                if m:
                    key_count = m.group(1).count("#") - m.group(1).count("-")
                m = re.fullmatch(r"\*M(\d+)/(\d+)", tok)
                if m:
                    meter = (int(m.group(1)), int(m.group(2)))
                    if bar_times and bar_times[-1][0] == t:
                        bar_times[-1] = (t, meter, key)
                m = re.fullmatch(r"\*MM(\d+(?:\.\d+)?)", tok)
                if m and bpm is None:
                    bpm = float(m.group(1))
            continue
        if k.startswith("="):
            if not bar_times or bar_times[-1][0] != t:
                bar_times.append((t, meter, key))
            continue
        ch = f[spines["chord"]] if "chord" in spines else "."
        if ch not in (".", "") and not ch.startswith("*"):
            abc, red = harte_to_abc(ch)
            reduced += int(red)
            chords.append((t, abc))
        if k == ".":
            continue
        tok = k.split(" ")[0]
        sub = [x for x in k.split(" ") if x]
        if len(sub) > 1:      # a chord in the melody spine: keep its top note
            parsed = [(_KERN_NOTE.match(s), s) for s in sub]
            parsed = [(m, s) for m, s in parsed if m and not m.group("pitch").startswith("r")]
            if parsed:
                tok = max(parsed, key=lambda ms: _kern_pitch(ms[0].group("pitch"), ms[0].group("acc")))[1]
        if "q" in tok:        # grace note: no duration
            continue
        m = _KERN_NOTE.match(tok)
        if not m:
            warn.append("unread kern token %r" % tok)
            continue
        dur = _kern_dur(m.group("dur"), m.group("dots"))
        is_rest = m.group("pitch").startswith("r")
        pitch = None if is_rest else _kern_pitch(m.group("pitch"), m.group("acc"))
        marks = m.group("open") + (m.group("rest") or "")
        syl = f[spines["text"]] if "text" in spines else "."
        syl = None if syl in (".", "") or syl.startswith("*") else syl
        continues = ("]" in marks or "_" in marks.replace("__", "_")) and not is_rest
        if continues and notes and notes[-1]["pitch"] == pitch and tie_open:
            notes[-1]["dur"] += dur
        else:
            notes.append({"t": t, "dur": dur, "pitch": pitch, "syl": syl if not is_rest else None})
        tie_open = ("[" in marks or "_" in marks) and not is_rest
        t += dur
    if key is None:
        key = key_from_count(key_count or 0)
    elif key_count is not None and _COUNT_OF.get(key) != key_count:
        warn.append("key %s does not match the key signature (%+d); the signature was kept" % (key, key_count))
        key = key_from_count(key_count, key.endswith("m"))
    sheet = _measures_from_bars(bar_times, t, meter, key)
    sheet.update({"title": title, "key": sheet["measures"][0]["key"] if sheet["measures"] else key,
                  "bpm": bpm, "notes": notes, "chords": _dedupe(chords), "sections": [], "source": "kern"})
    rep = _summary(sheet) + ("; %d chord(s) reduced to the score vocabulary" % reduced if reduced else "")
    if warn:
        rep += "; " + "; ".join(sorted(set(warn))[:5])
    return sheet, rep


def _dedupe(chords):
    out = []
    for t, c in sorted(chords, key=lambda tc: tc[0]):
        if out and out[-1][0] == t:
            out[-1] = (t, c)
        elif not out or out[-1][1] != c:
            out.append((t, c))
    return out


def _measures_from_bars(bar_times, end, meter, key):
    """Bars from barline times. Content before the first barline is a pickup bar."""
    meters = [(t, m, k) for t, m, k in bar_times]
    if not meters or meters[0][0] > 0:
        meters.insert(0, (Fraction(0), meters[0][1] if meters else meter, meters[0][2] if meters else key))
    if meters[-1][0] >= end and len(meters) > 1:
        meters = meters[:-1]        # the closing barline
    measures = []
    for i, (t, m, k) in enumerate(meters):
        nxt = meters[i + 1][0] if i + 1 < len(meters) else end
        if nxt <= t:
            continue
        measures.append({"t": t, "len": nxt - t, "meter": m or meter, "key": k or key})
    meter0 = measures[1]["meter"] if len(measures) > 1 and _full(measures[0]) is False else (measures[0]["meter"] if measures else meter)
    return {"meter": meter0, "measures": measures}


def _full(meas):
    n, d = meas["meter"]
    return meas["len"] == Fraction(4 * n, d)

# ---------------------------------------------------------------------------------------------- abc

_ABC_KEY = re.compile(r"^\s*([A-Ga-g])([#b]?)\s*(\w*)")
_ABC_TOKEN = re.compile(
    r'(?P<quoted>"[^"]*")'
    r"|\[(?P<field>[KMLQVP]):(?P<fval>[^\]]*)\]"
    r"|(?P<bar>:*\|[\]|:]*\d*|\[\||::)"
    r"|(?P<chordnotes>\[[^\]]*\])(?P<clen>\d*/*\d*)(?P<ctie>-?)"
    r"|(?P<mrest>Z)(?P<mcount>\d*)"
    r"|(?P<acc>\^\^|\^|__|_|=)?(?P<note>[A-Ga-gzx])(?P<oct>[',]*)(?P<len>\d*/*\d*)(?P<tie>-?)"
    r"|\((?P<tuplet>\d)(?::\d*)*"
    r"|(?P<broken>[<>]+)"
    r"|(?P<deco>![^!]*!|\+[^+]*\+|\{[^}]*\})"
    r"|(?P<skip>.)",
    re.S)


def _abc_len(s, unit):
    if not s:
        return unit
    if "/" not in s:
        return unit * int(s)
    num, _, rest = s.partition("/")
    num = int(num) if num else 1
    slashes = 1 + rest.count("/")
    den = rest.replace("/", "")
    den = int(den) if den else 2 ** slashes
    return unit * Fraction(num, den)


def _parse_abc_key(val):
    m = _ABC_KEY.match(val or "")
    if not m or val.strip().lower().startswith("none"):
        return "C"
    tonic = m.group(1).upper() + m.group(2)
    mode = m.group(3).lower()
    if mode in ("", "maj", "major", "ion", "ionian"):
        mode = "maj"
    return key_from(tonic, mode)


def _key_letter_acc(key):
    count = _COUNT_OF.get(key, 0)
    acc = {}
    order = "FCGDAEB" if count > 0 else "BEADGCF"
    for letter in order[:abs(count)]:
        acc[letter] = 1 if count > 0 else -1
    return acc


def _chord_text(q):
    q = q.strip('"')
    if not q or q[0] in "^_<>@":
        return None                      # annotation, not a chord symbol
    return q


def parse_abc(text, voice="Vocal", title=""):
    """ABC (one tune) -> lead sheet. Takes the named voice (default the SheetSage 'Vocal'), or the first one."""
    unit = Fraction(1, 2)               # L:1/8 in quarters
    meter, key, bpm = (4, 4), "C", None
    voices, current = {}, None
    head_done = False
    sections_pending, lyric_lines = [], []
    order = []
    for raw in text.splitlines():
        ln = raw.strip()
        if not ln:
            continue
        if ln.startswith("%"):
            lab = ln.lstrip("%").strip()
            if lab and not lab.startswith("%"):
                sections_pending.append(lab)
            continue
        m = re.match(r"^([A-Za-z]):\s*(.*)$", ln)
        if m and m.group(1) in "XTMLQKVwWCNRSZOBDFGHIPm":
            fld, val = m.group(1), m.group(2)
            if fld == "T" and not title:
                title = val.strip()
            elif fld == "M":
                mm = re.match(r"(\d+)/(\d+)", val)
                if val.strip() == "C":
                    mm = re.match(r"(\d+)/(\d+)", "4/4")
                elif val.strip() == "C|":
                    mm = re.match(r"(\d+)/(\d+)", "2/2")
                if mm:
                    meter = (int(mm.group(1)), int(mm.group(2)))
                    if current is not None:
                        voices[current]["events"].append(("meter", meter))
            elif fld == "L":
                mm = re.match(r"(\d+)/(\d+)", val)
                if mm:
                    unit = Fraction(4 * int(mm.group(1)), int(mm.group(2)))
                    if current is not None:
                        voices[current]["events"].append(("unit", unit))
            elif fld == "Q":
                mm = re.search(r"(\d+)/(\d+)\s*=\s*(\d+(?:\.\d+)?)", val)
                if mm:      # Q:3/8=60 is 60 dotted quarters a minute = 90 quarter notes
                    bpm = float(mm.group(3)) * 4 * int(mm.group(1)) / int(mm.group(2))
                else:
                    mm = re.search(r"(\d+(?:\.\d+)?)", val)
                    bpm = float(mm.group(1)) if mm else bpm
            elif fld == "K":
                key = _parse_abc_key(val)
                if current is None:
                    for vv in voices.values():
                        vv["key"], vv["meter"], vv["unit"] = key, meter, unit
                else:
                    voices[current]["events"].append(("key", key))
                head_done = True
            elif fld == "V":
                vid = val.split()[0] if val.split() else "1"
                if vid not in voices:
                    voices[vid] = {"events": [], "meter": meter, "key": key, "unit": unit}
                    order.append(vid)
                if head_done:
                    current = vid
                    # "% label" lines precede a group of all voices: every voice gets them
                    for lab in sections_pending:
                        for other in order:
                            voices[other]["events"].append(("section", lab))
                    sections_pending = []
            elif fld == "w":
                if current is not None:
                    voices[current].setdefault("w", []).append(val)
            continue
        if current is None:
            if not head_done:
                continue
            current = "1"
            voices.setdefault(current, {"events": [], "meter": meter, "key": key, "unit": unit})
            if current not in order:
                order.append(current)
        for lab in sections_pending:
            voices[current]["events"].append(("section", lab))
        sections_pending = []
        voices[current]["events"].append(("music", ln.split("%")[0]))
    if not voices:
        raise ValueError("Lead sheet: no ABC music found (a K: line must come before the notes).")
    vid = voice if voice in voices else next((v for v in order if v.lower().startswith(voice.lower()[:3])), order[0])
    v = voices[vid]
    sheet, rep = _abc_voice(v, meter_default=v["meter"], key_default=v["key"], unit=v["unit"], bpm=bpm, title=title)
    sheet["abc_lyrics"] = " ".join(v.get("w", []))
    return sheet, "voice %s: %s" % (vid, rep)


def _abc_voice(v, meter_default, key_default, unit, bpm, title):
    t = Fraction(0)
    meter, key = meter_default, key_default
    key_acc = _key_letter_acc(key)
    bar_acc = {}
    notes, chords, sections, bar_times = [], [], [], []
    tie_open = False
    pending_chord = None
    tuplet = None              # [notes left, factor]
    broken = None              # factor for the next note
    for kind, val in v["events"]:
        if kind == "meter":
            meter = val
            continue
        if kind == "unit":
            unit = val
            continue
        if kind == "key":
            key = val
            key_acc = _key_letter_acc(key)
            continue
        if kind == "section":
            sections.append((t, val))
            continue
        for m in _ABC_TOKEN.finditer(val):
            g = m.lastgroup
            if m.group("quoted") is not None:
                c = _chord_text(m.group("quoted"))
                if c:
                    pending_chord = c
                continue
            if m.group("field") is not None:
                f, fv = m.group("field"), m.group("fval")
                if f == "K":
                    key = _parse_abc_key(fv)
                    key_acc = _key_letter_acc(key)
                    bar_acc = {}
                elif f == "M":
                    mm = re.match(r"(\d+)/(\d+)", fv)
                    if mm:
                        meter = (int(mm.group(1)), int(mm.group(2)))
                elif f == "L":
                    mm = re.match(r"(\d+)/(\d+)", fv)
                    if mm:
                        unit = Fraction(4 * int(mm.group(1)), int(mm.group(2)))
                continue
            if m.group("bar") is not None:
                bar_times.append((t, meter, key))
                bar_acc = {}
                continue
            if m.group("mrest") is not None:
                n = int(m.group("mcount") or 1)
                for i in range(n):
                    if pending_chord:
                        chords.append((t, pending_chord))
                        pending_chord = None
                    length = Fraction(4 * meter[0], meter[1])
                    notes.append({"t": t, "dur": length, "pitch": None, "syl": None})
                    t += length
                    if i < n - 1:
                        bar_times.append((t, meter, key))
                tie_open = False
                continue
            if m.group("tuplet") is not None:
                p = int(m.group("tuplet"))
                q = {2: 3, 3: 2, 4: 3, 6: 2, 8: 3}.get(p, 2 if meter[0] % 3 else 3)
                tuplet = [p, Fraction(q, p)]
                continue
            if m.group("broken") is not None:
                s = m.group("broken")
                dots = len(s)
                long_f = 2 - Fraction(1, 2 ** dots)
                short_f = Fraction(1, 2 ** dots)
                if notes:
                    prev = notes[-1]
                    old = prev["dur"]
                    prev["dur"] = old * (long_f if s[0] == ">" else short_f)
                    t += prev["dur"] - old
                broken = short_f if s[0] == ">" else long_f
                continue
            if g in ("deco", "skip"):
                continue
            # a note, a rest or a bracketed chord of notes
            if m.group("chordnotes") is not None:
                inner = list(re.finditer(r"(\^\^|\^|__|_|=)?([A-Ga-g])([',]*)(\d*/*\d*)", m.group("chordnotes")))
                if not inner:
                    continue
                cand = []
                for im in inner:
                    cand.append((_abc_pitch(im.group(1), im.group(2), im.group(3), key_acc, bar_acc, False), im))
                pitch, im = max(cand, key=lambda c: c[0])
                _abc_pitch(im.group(1), im.group(2), im.group(3), key_acc, bar_acc, True)
                dur = _abc_len(m.group("clen") or im.group(4), unit)
                tie = bool(m.group("ctie"))
            else:
                letter = m.group("note")
                dur = _abc_len(m.group("len"), unit)
                tie = bool(m.group("tie"))
                pitch = None if letter in "zx" else _abc_pitch(m.group("acc"), letter, m.group("oct"), key_acc,
                                                              bar_acc, True)
            if broken is not None:
                dur *= broken
                broken = None
            if tuplet:
                dur *= tuplet[1]
                tuplet[0] -= 1
                if tuplet[0] <= 0:
                    tuplet = None
            if pending_chord:
                chords.append((t, pending_chord))
                pending_chord = None
            if tie_open and notes and notes[-1]["pitch"] == pitch and pitch is not None:
                notes[-1]["dur"] += dur
            else:
                notes.append({"t": t, "dur": dur, "pitch": pitch, "syl": None})
            tie_open = tie and pitch is not None
            t += dur
    sheet = _measures_from_bars(bar_times, t, meter_default, key_default)
    sheet.update({"title": title, "key": key_default, "bpm": bpm, "notes": _merge_rests(notes),
                  "chords": _dedupe(chords), "sections": sections, "source": "abc"})
    return sheet, _summary(sheet)


def _abc_pitch(acc, letter, octs, key_acc, bar_acc, commit):
    up = letter.upper()
    octave = 4 if letter.isupper() else 5
    octave += octs.count("'") - octs.count(",")
    if acc:
        a = {"^": 1, "^^": 2, "_": -1, "__": -2, "=": 0}[acc]
        if commit:
            bar_acc[up] = a
    else:
        a = bar_acc.get(up, key_acc.get(up, 0))
    return 12 * (octave + 1) + _LETTER_PC[up] + a


def _merge_rests(notes):
    out = []
    for n in notes:
        if n["pitch"] is None and out and out[-1]["pitch"] is None:
            out[-1]["dur"] += n["dur"]
        else:
            out.append(n)
    return out


def _summary(sheet):
    sung = [n for n in sheet["notes"] if n["pitch"] is not None]
    syl = sum(1 for n in sung if n.get("syl"))
    n, d = sheet["meter"]
    return ("%d bars of %d/%d in %s, %d notes, %d chord changes, %d syllables%s"
            % (len(sheet["measures"]), n, d, sheet["key"], len(sung), len(sheet["chords"]), syl,
               (", %g BPM" % sheet["bpm"]) if sheet.get("bpm") else ""))

# --------------------------------------------------------------------------------------------- lyrics

_SECTION_LINE = re.compile(r"^\s*\[([^\]]+)\]\s*$")


def split_syllables(lyrics):
    """Lyrics text -> [("syl", text) | ("section", label) | ("line", None)].
    Hyphens inside a word split it into syllables ("jour-ney" -> "jour-", "-ney"); a lone "_" holds the
    previous syllable over one more note; "[verse]" lines start a section."""
    out = []
    for ln in (lyrics or "").splitlines():
        m = _SECTION_LINE.match(ln)
        if m:
            out.append(("section", m.group(1).strip()))
            continue
        words = ln.split()
        if not words:
            continue
        for w in words:
            if w == "_":
                out.append(("hold", None))
                continue
            parts = [p for p in w.split("-")]
            if len(parts) == 1:
                out.append(("syl", w))
                continue
            pieces = []
            for i, p in enumerate(parts):
                if not p:
                    continue
                s = ("-" if i > 0 else "") + p + ("-" if i < len(parts) - 1 else "")
                pieces.append(s)
            for s in pieces:
                out.append(("syl", s))
        out.append(("line", None))
    return out


def align_lyrics(sheet, lyrics):
    """Puts one syllable on each sung note in order (rests and held notes take none)."""
    items = split_syllables(lyrics)
    sung = [n for n in sheet["notes"] if n["pitch"] is not None]
    for n in sung:
        n["syl"] = None
    i = 0
    # section lines in the lyrics replace the score's own labels
    sections = [] if any(k == "section" for k, _ in items) else list(sheet.get("sections", []))
    pending = []
    for kind, val in items:
        if kind == "section":
            pending.append(val)
            continue
        if kind == "line":
            if i > 0 and i <= len(sung):
                sung[i - 1]["line_end"] = True
            continue
        if i >= len(sung):
            i += 1
            continue
        for lab in pending:
            sections.append((sung[i]["t"], lab))
        pending = []
        if kind == "hold":
            if i > 0 and sung[i - 1].get("syl") and not sung[i - 1]["syl"].endswith("_"):
                sung[i - 1]["syl"] += "_"
            i += 1
            continue
        sung[i]["syl"] = val
        i += 1
    sheet["sections"] = sorted(sections, key=lambda s: s[0])
    n_syl = sum(1 for k, _ in items if k in ("syl", "hold"))
    if n_syl > len(sung):
        return "%d syllables for %d notes: the last %d were dropped" % (n_syl, len(sung), n_syl - len(sung))
    if n_syl < len(sung):
        return "%d syllables for %d notes: the last %d notes have no words" % (n_syl, len(sung), len(sung) - n_syl)
    return "%d syllables on %d notes" % (n_syl, len(sung))

# ---------------------------------------------------------------------------------------- abc writer

def _unit_denominator(sheet):
    ss = _native()
    sub = getattr(ss, "SUBBEAT_DIVISION", 4) if ss else 4
    dens = [m["meter"][1] * sub for m in sheet["measures"]] or [sheet["meter"][1] * sub]
    u = math.lcm(*dens)
    durs = [n["dur"] for n in sheet["notes"]] + [n["t"] for n in sheet["notes"]]
    for mult in (1, 3, 2, 6):
        if all((d * u * mult / 4).denominator == 1 for d in durs):
            return u * mult
    return u * 6


def _split_units(units):
    ss = _native()
    if ss is not None:
        return ss._split_duration_units(units)
    allowed = sorted({1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48}, reverse=True)
    out = []
    while units:
        c = units if units in allowed else max(a for a in allowed if a < units)
        out.append(c)
        units -= c
    return out


def _spell(pitch, key, bar_acc):
    ss = _native()
    if ss is None:
        raise RuntimeError("Lead Sheet To ABC needs a ComfyUI build with SheetSage 2 (comfy.audio_encoders.sheetsage2_abc).")
    return ss.note_to_abc(int(pitch), ss.get_key_accidentals(key), bar_acc)


def _render_measure(sheet, meas, u, with_chords, lyric_out):
    """One bar of one voice. Notes are split at the barline and at chord changes and tied across."""
    t0, t1 = meas["t"], meas["t"] + meas["len"]
    key = meas["key"]
    bar_acc = {}
    points = {t0, t1}
    for n in sheet["notes"]:
        for x in (n["t"], n["t"] + n["dur"]):
            if t0 < x < t1:
                points.add(x)
    active_chord = None
    if with_chords:
        for ct, c in sheet["chords"]:
            if ct <= t0:
                active_chord = c
            elif ct < t1:
                points.add(ct)
    pts = sorted(points)
    parts = []
    full_len = Fraction(4 * meas["meter"][0], meas["meter"][1])
    pad = full_len - meas["len"]
    for a, b in zip(pts[:-1], pts[1:]):
        note = next((n for n in sheet["notes"] if n["t"] <= a < n["t"] + n["dur"]), None)
        pitch = note["pitch"] if note else None
        prefix = ""
        if with_chords:
            chord_here = None
            if a == t0:
                chord_here = active_chord
            for ct, c in sheet["chords"]:
                if ct == a:
                    chord_here = c
            if chord_here and (a == t0 or any(ct == a for ct, _ in sheet["chords"])):
                prefix = '"%s"' % chord_here
        units = (b - a) * u / 4
        if a == t0 and pad > 0:
            # a pickup bar is padded with a rest in front, as the SheetSage writer does
            if pitch is None and not prefix:
                units += pad * u / 4
            else:
                parts.extend(["z" + _dur_text(c) for c in _split_units(int(pad * u / 4))])
        if units.denominator != 1:
            raise ValueError("Lead sheet: a duration does not fit L:1/%d" % u)
        text = "z" if pitch is None else _spell(pitch, key, bar_acc)
        tie_out = pitch is not None and note is not None and b < note["t"] + note["dur"]
        chunks = _split_units(int(units))
        for i, c in enumerate(chunks):
            cont = pitch is not None and (i + 1 < len(chunks) or tie_out)
            parts.append((prefix if i == 0 else "") + text + _dur_text(c) + ("-" if cont else ""))
            if lyric_out is not None and pitch is not None:
                if a == note["t"] and i == 0:
                    lyric_out.append(_w_syl(note.get("syl")) if note.get("syl")
                                     else ("_" if note.get("held") else "*"))
                else:
                    lyric_out.append("_")
    return "".join(parts)


def _dur_text(c):
    return "" if c == 1 else str(c)


def _w_syl(s):
    if not s:
        return "*"
    s = s.replace("_", "")
    if s.startswith("-"):
        s = s[1:]
    return s if not s.endswith("-") else s[:-1] + "-"


def _is_full_rest(rendered):
    return re.fullmatch(r"(z\d*)+", rendered) is not None


def mark_melismas(sheet):
    """Notes without a syllable after a "word_" syllable are held parts of it (a melisma)."""
    held = False
    for n in sheet["notes"]:
        if n["pitch"] is None:
            continue
        s = n.get("syl")
        if s:
            held = s.endswith("_")
            n["held"] = False
        else:
            n["held"] = held


def to_abc(sheet, ins_voice="rests", group_bars=4, lyric_lines=False, title=None):
    if not sheet["measures"]:
        raise ValueError("Lead sheet is empty.")
    mark_melismas(sheet)
    u = _unit_denominator(sheet)
    first = sheet["measures"][0]
    m0 = sheet["meter"]
    bpm = sheet.get("bpm") or 120
    lines = ["X:1", "T:%s" % (title if title is not None else sheet.get("title", "")).replace("\n", " "),
             "M:%d/%d" % m0, "L:1/%d" % u, "Q:1/4=%d" % int(round(bpm)),
             'V: Vocal clef=treble name="Vocal Melody" snm="Vocal"',
             'V: Ins clef=treble name="Ins Melody" snm="Inst."',
             "K:%s" % first["key"]]
    groups = []
    active_meter, active_key = m0, first["key"]
    sec_iter = sorted(sheet.get("sections", []), key=lambda s: s[0])
    used_sections = set()
    for meas in sheet["measures"]:
        labels = []
        for i, (st, lab) in enumerate(sec_iter):
            if i not in used_sections and meas["t"] <= st < meas["t"] + meas["len"]:
                labels.append(" ".join(lab.split()))
                used_sections.add(i)
            elif i not in used_sections and st < meas["t"]:
                labels.append(" ".join(lab.split()))
                used_sections.add(i)
        mc = meas["meter"] != active_meter
        kc = meas["key"] != active_key
        if not groups or len(groups[-1]["m"]) >= group_bars or mc or kc or labels:
            groups.append({"m": [meas], "labels": labels, "mc": mc, "kc": kc})
        else:
            groups[-1]["m"].append(meas)
        active_meter, active_key = meas["meter"], meas["key"]
    empty = {"notes": [{"t": m["t"], "dur": m["len"], "pitch": None, "syl": None} for m in sheet["measures"]],
             "chords": []}
    for g in groups:
        lines.extend("% " + lab for lab in g["labels"])
        for vid in ("Vocal", "Ins"):
            lines.append("V: " + vid)
            if g["mc"]:
                lines.append("M:%d/%d" % g["m"][0]["meter"])
            if g["kc"]:
                lines.append("K:%s" % g["m"][0]["key"])
            src = sheet if vid == "Vocal" or ins_voice == "melody" else empty
            words = [] if (vid == "Vocal" and lyric_lines) else None
            rendered = [_render_measure(src, meas, u, vid == "Vocal", words) for meas in g["m"]]
            parts, i = [], 0
            while i < len(rendered):
                if not _is_full_rest(rendered[i]) or not _full(g["m"][i]):
                    parts.append(rendered[i] + "|")
                    i += 1
                    continue
                j = i + 1
                while j < len(rendered) and _is_full_rest(rendered[j]) and _full(g["m"][j]):
                    j += 1
                parts.append("Z" + (str(j - i) if j - i > 1 else "") + "|")
                i = j
            lines.append("".join(parts))
            if words:
                lines.append("w: " + " ".join(words))
    return "\n".join(lines) + "\n"

# ----------------------------------------------------------------------------------- prompt fields

def lyrics_text(sheet, phrase_rest=0.5, default_section="verse", max_words=12):
    """Syllables -> text lines for YuE / ACE lyrics. A line ends at a rest of at least `phrase_rest`
    quarter notes, at a line end the lyrics carried, at a section change, or after `max_words` words."""
    secs = sorted(sheet.get("sections", []), key=lambda s: s[0])
    out_lines = []
    line, word = [], ""
    si = 0
    started = False

    def flush_word():
        nonlocal word
        if word:
            line.append(word)
        word = ""

    def flush_line():
        flush_word()
        if line:
            out_lines.append(" ".join(line))
            line.clear()

    for n in sheet["notes"]:
        while si < len(secs) and secs[si][0] <= n["t"]:
            flush_line()
            if out_lines and out_lines[-1] != "":
                out_lines.append("")
            out_lines.append("[%s]" % secs[si][1])
            started = True
            si += 1
        if n["pitch"] is None:
            if n["dur"] >= Fraction(phrase_rest).limit_denominator(64):
                flush_line()
            continue
        s = n.get("syl")
        if not s:
            continue
        if not started and default_section:
            out_lines.append("[%s]" % default_section)
            started = True
        s = s.replace("_", "")
        joins_prev = s.startswith("-")
        s = s.lstrip("-")
        if not joins_prev:
            flush_word()
            if len(line) >= max_words:
                flush_line()
        cont = s.endswith("-")
        word += s.rstrip("-")
        if not cont:
            flush_word()
        if n.get("line_end"):
            flush_line()
    flush_line()
    while out_lines and out_lines[-1] == "":
        out_lines.pop()
    return "\n".join(out_lines)


def prompt_fields(sheet, bpm_override=0, phrase_rest=0.5, default_section="verse", tail_seconds=0.0,
                  max_words=12):
    bpm = float(bpm_override) if bpm_override and bpm_override > 0 else float(sheet.get("bpm") or 120)
    total_q = sum(m["len"] for m in sheet["measures"]) if sheet["measures"] else sum(n["dur"] for n in sheet["notes"])
    duration = float(total_q) * 60.0 / bpm + float(tail_seconds)
    ts, note = time_signature_of(sheet["meter"])
    fields = {"lyrics": lyrics_text(sheet, phrase_rest, default_section, max_words), "bpm": int(round(bpm)),
              "duration": round(duration, 2), "timesignature": ts, "keyscale": keyscale_of(sheet["key"])}
    rep = "%s, %d BPM, %s/%s time, %.1f s" % (fields["keyscale"], fields["bpm"], ts, sheet["meter"][1], duration)
    if note:
        rep += " (" + note + ")"
    return fields, rep
