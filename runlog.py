# Shared run log for comfyui-zld nodes.
#
# A node with a non-empty `log_tag` appends one JSON line per sampling run to
#     <ComfyUI output>/zld_runs/<log_tag>.jsonl
# so an external batch runner (comfy-compare) can read the node's own numbers back through ComfyUI's /view
# endpoint and put them next to timing and image fidelity.
#
# Row schema (every field optional except node/tag/time):
#   node              node key, e.g. "ESTRASparseAttention"
#   tag, time         the log tag and a local timestamp
#   headline          the one-line summary the node also prints to the console
#   compute_fraction  share of the full computation that actually ran (1.0 = nothing skipped); the runner uses it
#                     as the common "how much work was saved" column across nodes
#   metrics           flat {name: number | string | bool}; ints are summed across runs, floats averaged
#   settings          the node's settings for this run
#   events            per-step decisions (capped at MAX_EVENTS)
#   + any extra top-level keys the node adds (QUASAR keeps its older fields there)
#
# Safety: the tag is reduced to [A-Za-z0-9._-] (no "..", no leading "." or "_"), capped in length, so a log can only
# be written inside output/zld_runs/. Each log file stops growing past MAX_FILE_BYTES. Writing never raises.

import collections
import json
import math
import os
import time

SCHEMA = 1                 # bump when a field changes meaning (RUNLOG.md)
SUBFOLDER = "zld_runs"
MAX_TAG = 120
MAX_EVENTS = 400
MAX_FILE_BYTES = 32 * 1024 * 1024
MAX_STR = 2000

# Rows written in this process, newest last: (prompt_id, tag, row). Lets an in-graph consumer (Speed Error Probe)
# combine the compute_fraction of the speed nodes that ran in the same queued prompt without reading files back.
RECENT = collections.deque(maxlen=256)


def current_prompt_id():
    """The id of the prompt ComfyUI is executing now (None outside a server, e.g. in tests)."""
    try:
        import server
        return getattr(server.PromptServer.instance, "last_prompt_id", None)
    except Exception:
        return None


def recent_rows(tag, prompt_id=None):
    """Rows emitted for this tag during the given prompt (all prompts when prompt_id is None)."""
    t = safe_tag(tag)
    return [r for (pid, tg, r) in list(RECENT) if tg == t and (prompt_id is None or pid == prompt_id)]


def safe_tag(tag):
    t = "".join(c if (c.isascii() and (c.isalnum() or c in "-_.")) else "_" for c in str(tag or "").strip())
    while ".." in t:
        t = t.replace("..", "_")
    return t.lstrip("._")[:MAX_TAG]


def _clean(v, depth=0):
    """JSON-safe copy: tensors/numpy scalars to numbers, NaN/inf to None, long strings cut."""
    if depth > 6:
        return None
    if v is None or isinstance(v, bool):
        return v
    if isinstance(v, int):
        return v
    if isinstance(v, float):
        return v if math.isfinite(v) else None
    if isinstance(v, str):
        return v[:MAX_STR]
    if isinstance(v, dict):
        return {str(k)[:200]: _clean(x, depth + 1) for k, x in list(v.items())[:500]}
    if isinstance(v, (list, tuple, set)):
        return [_clean(x, depth + 1) for x in list(v)[:MAX_EVENTS]]
    try:  # torch tensor / numpy scalar
        if hasattr(v, "numel") and v.numel() == 1:
            return _clean(v.item(), depth + 1)
        if hasattr(v, "item") and not hasattr(v, "__len__"):
            return _clean(v.item(), depth + 1)
        if hasattr(v, "tolist"):
            return _clean(v.tolist(), depth + 1)
    except Exception:
        pass
    return str(v)[:200]


def log_path(tag):
    import folder_paths
    root = os.path.realpath(os.path.join(folder_paths.get_output_directory(), SUBFOLDER))
    p = os.path.realpath(os.path.join(root, safe_tag(tag) + ".jsonl"))
    if os.path.dirname(p) != root:      # belt and braces: never outside output/zld_runs
        raise ValueError("bad log tag")
    return root, p


def emit(log_tag, node, headline="", metrics=None, compute_fraction=None, settings=None, events=None, **extra):
    """Append one run summary. Returns the row (or None when log_tag is empty or writing failed)."""
    tag = safe_tag(log_tag)
    if not tag:
        return None
    row = {"schema": SCHEMA, "node": node, "tag": tag, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "headline": str(headline)[:MAX_STR]}
    if compute_fraction is not None:
        row["compute_fraction"] = compute_fraction
    if metrics:
        row["metrics"] = metrics
    if settings:
        row["settings"] = settings
    if events:
        ev = list(events)
        row["events"] = ev[:MAX_EVENTS]
        if len(ev) > MAX_EVENTS:
            row["events_dropped"] = len(ev) - MAX_EVENTS
    for k, v in extra.items():
        row.setdefault(k, v)
    row = _clean(row)
    RECENT.append((current_prompt_id(), tag, row))
    try:
        root, p = log_path(tag)
        os.makedirs(root, exist_ok=True)
        if os.path.exists(p) and os.path.getsize(p) > MAX_FILE_BYTES:
            print(f"[ZLD][runlog] {os.path.basename(p)} is over {MAX_FILE_BYTES >> 20} MB; not appending.")
            return row
        with open(p, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
    except Exception as e:  # logging must never break sampling
        print(f"[ZLD][runlog] could not write log: {e}")
        return None
    return row


def tag_input(extra_tooltip=""):
    """The optional log_tag widget every logging node shares."""
    return ("STRING", {"default": "", "multiline": False,
                       "tooltip": "If set, each sampling run appends a JSON summary of this node's own numbers to "
                                  "output/zld_runs/<tag>.jsonl (letters, digits, . _ - only). The comfy-compare runner "
                                  "fills this in and reads it back. Empty = console only." + extra_tooltip})


def attach_flush(model, key, on_start=None, on_end=None):
    """OUTER_SAMPLE wrapper on a ModelPatcher: on_start() before sampling, on_end() after (even on error)."""
    import comfy.patcher_extension as pe
    def outer(executor, *args, **kwargs):
        if on_start is not None:
            on_start()
        try:
            return executor(*args, **kwargs)
        finally:
            if on_end is not None:
                try:
                    on_end()
                except Exception as e:
                    print(f"[ZLD][runlog] report failed: {e}")
    model.remove_wrappers_with_key(pe.WrappersMP.OUTER_SAMPLE, key)
    model.add_wrapper_with_key(pe.WrappersMP.OUTER_SAMPLE, key, outer)
    return model
