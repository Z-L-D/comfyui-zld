# attn_bridge.py
#
# ACE-Step 1.5 and YuE 2 call ComfyUI's attention function without passing
# transformer_options, so an `optimized_attention_override` set by a node never
# sees their attention. The bridge wraps the model call and, for its duration,
# swaps those modules' attention references for a shim that adds the current
# transformer_options. Every override-based ZLD node (Stylus, Melodia, SoftPAG,
# ERG, ...) then works on these models too. Other models are not touched.

import torch

BRIDGE_KEY = "zld_attn_bridge"


def _targets():
    out = []
    try:
        import comfy.ldm.ace.ace_step15 as A
        out.append((A, "optimized_attention", "fn"))
    except Exception:
        pass
    try:
        import comfy.ldm.yue2.model as Y
        out.append((Y, "optimized_attention_for_device", "factory"))
    except Exception:
        pass
    return out


def _shim(fn, to):
    def call(*a, **kw):
        if "transformer_options" not in kw:
            kw["transformer_options"] = to
        return fn(*a, **kw)
    return call


def _factory_shim(factory, to):
    def make(*a, **kw):
        return _shim(factory(*a, **kw), to)
    return make


def needs_bridge(model):
    name = type(model.model.diffusion_model).__module__
    return name.startswith("comfy.ldm.ace.ace_step15") or name.startswith("comfy.ldm.yue2")


def bridge_wrapper(prev=None):
    def wrapper(apply_model, args):
        to = args["c"].get("transformer_options", {})
        saved = []
        for mod, name, kind in _targets():
            orig = getattr(mod, name)
            saved.append((mod, name, orig))
            setattr(mod, name, _shim(orig, to) if kind == "fn" else _factory_shim(orig, to))
        try:
            if prev is not None:
                return prev(apply_model, args)
            return apply_model(args["input"], args["timestep"], **args["c"])
        finally:
            for mod, name, orig in saved:
                setattr(mod, name, orig)
    return wrapper


def install_attention_bridge(patcher):
    """Chain the bridge onto patcher's model_function_wrapper (only for ACE-Step 1.5 / YuE 2). Returns True if added."""
    if not needs_bridge(patcher) or patcher.model_options.get(BRIDGE_KEY):
        return False
    patcher.set_model_unet_function_wrapper(bridge_wrapper(patcher.model_options.get("model_function_wrapper")))
    patcher.model_options[BRIDGE_KEY] = True
    return True
