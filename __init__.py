# __init__.py

try:  # model folders: GenMap Geometry, InL, Stem Fission
    import os as _os
    import folder_paths as _fp
    for _n, _e in (("genmap", {".safetensors", ".pth"}), ("inl", {".safetensors", ".pt", ".pth"}), ("stem_fission", {".safetensors", ".pt"})):
        if _n not in _fp.folder_names_and_paths:
            _fp.folder_names_and_paths[_n] = ([_os.path.join(_fp.models_dir, _n)], _e)
except Exception:
    pass

from .node import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

try:  # each node's own version (docs/node_tags.json) in its ComfyUI description
    import json as _json
    import os as _os2
    _tags = _json.load(open(_os2.path.join(_os2.path.dirname(__file__), "docs", "node_tags.json"),
                            encoding="utf-8"))["nodes"]
    for _k, _cls in NODE_CLASS_MAPPINGS.items():
        _t = _tags.get(_k)
        if _t and "version" in _t:
            _cls.ZLD_VERSION = _t["version"]
            _d = getattr(_cls, "DESCRIPTION", "") or ""
            if "[node v" not in _d:
                _a = _t.get("added", "0.x")
                _a = "Added before pack 1.0.0." if _a == "0.x" else f"Added in pack {_a}."
                _d = _d.rstrip()
                if _d and _d[-1] not in ".!?)]":
                    _d += "."
                _cls.DESCRIPTION = (_d + " " if _d else "") + f"{_a} [node v{_t['version']}]"
except Exception:
    pass

WEB_DIRECTORY = "./web"

__all__ = ['NODE_CLASS_MAPPINGS', 'NODE_DISPLAY_NAME_MAPPINGS', 'WEB_DIRECTORY']
