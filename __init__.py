# __init__.py

try:  # models/genmap for GenMap Geometry checkpoints
    import os as _os
    import folder_paths as _fp
    if "genmap" not in _fp.folder_names_and_paths:
        _fp.folder_names_and_paths["genmap"] = ([_os.path.join(_fp.models_dir, "genmap")], {".safetensors", ".pth"})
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
            if "[v" not in _d:
                _cls.DESCRIPTION = (_d + " " if _d else "") + f"[v{_t['version']}]"
except Exception:
    pass

WEB_DIRECTORY = "./web"

__all__ = ['NODE_CLASS_MAPPINGS', 'NODE_DISPLAY_NAME_MAPPINGS', 'WEB_DIRECTORY']
