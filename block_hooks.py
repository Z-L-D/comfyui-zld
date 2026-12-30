# block_hooks.py
#
# Shared plumbing for nodes that intercept whole transformer blocks (DCA2 Cache, Cache Adapter, Loop Compression Probe).
#
# hook_blocks() replaces every block's forward with an object patch, so the hook sees the block's real arguments
# (ComfyUI's block-replace dict leaves some of them out, e.g. Flux's per-token modulation spans). The block's hidden
# state is read as a list of tensors, whatever the model calls it: Flux double blocks take img= and txt= and return
# (img, txt); LTX-2 A/V blocks take and return a tuple; the others take one tensor first and return one.
#
# StepClock works out which sampling step a model call belongs to and which conditioning stream it serves.

import torch

from .loop_blocks import find_blocks


def read_state(args, kwargs):
    """(tensors, where): the hidden state of one block call."""
    if torch.is_tensor(kwargs.get("img")) and torch.is_tensor(kwargs.get("txt")):
        return [kwargs["img"], kwargs["txt"]], "img_txt"
    if args:
        a = args[0]
        if torch.is_tensor(a):
            return [a], "arg"
        if isinstance(a, (tuple, list)) and a and all(torch.is_tensor(t) for t in a):
            return list(a), "args"
    for k in ("hidden_states", "x", "img"):
        if torch.is_tensor(kwargs.get(k)):
            return [kwargs[k]], k
    return None, None


def write_state(args, kwargs, where, tensors):
    """The same call with other state tensors."""
    if where == "img_txt":
        return args, {**kwargs, "img": tensors[0], "txt": tensors[1]}
    if where == "arg":
        return (tensors[0],) + tuple(args[1:]), kwargs
    if where == "args":
        return (type(args[0])(tensors),) + tuple(args[1:]), kwargs
    return args, {**kwargs, where: tensors[0]}


def read_out(out, n):
    """(tensors, shape of the return value) of a block that carries n state tensors, or (None, None)."""
    if torch.is_tensor(out):
        return ([out], ("tensor",)) if n == 1 else (None, None)
    if isinstance(out, (tuple, list)) and len(out) >= n and all(torch.is_tensor(t) for t in out[:n]):
        return list(out[:n]), ("seq", type(out), len(out))
    return None, None


def make_out(kind, tensors):
    """Rebuilds a return value; extra items (a KV-cache entry) are None."""
    if kind is None:
        return tensors[0] if len(tensors) == 1 else tuple(tensors)
    if kind[0] == "tensor":
        return tensors[0]
    return kind[1](list(tensors) + [None] * (kind[2] - len(tensors)))


class StepClock:
    """Step index and stream key of each model call; tells the owner when a new run starts."""

    def __init__(self, on_reset):
        self.on_reset = on_reset
        self.clear()

    def clear(self):
        self.sched, self.last = None, {}

    def tick(self, to, timestep, shape=()):
        ss = to.get("sample_sigmas")
        if ss is None:
            return None
        sigma = float(timestep.flatten()[0]) if torch.is_tensor(timestep) else float(timestep)
        ss = ss.flatten().float().cpu()
        if sigma <= 0 or ss.numel() < 2:
            return None
        key = (tuple(to.get("cond_or_uncond", ()) or ()) + tuple(str(u) for u in (to.get("uuids", ()) or ())) + (tuple(shape),))
        i = int(torch.argmin((ss[:-1] - sigma).abs()))
        if self.sched is None or self.sched.shape != ss.shape or not torch.allclose(self.sched, ss) or i < self.last.get(key, -1):
            self.on_reset()
            self.clear()
            self.sched = ss
        self.last[key] = i
        # a call between two steps of the schedule (second-order samplers) is not on the grid
        on = abs(float(ss[i]) - sigma) <= max(1e-5, 1e-4 * abs(sigma))
        return {"key": key, "step": i, "n": ss.numel() - 1, "sigma": sigma, "on_grid": on, "calls": {}}


def hook_blocks(m, make, tag):
    """Patches every block of the model's block list(s): make(j, block, path, i, n) -> forward(call, args, kwargs), where
    call(*args, **kwargs) runs the original block. Returns the list of (path, index, module) or []."""
    dm = m.model.diffusion_model
    found = find_blocks(dm)
    if not found:
        print(f"{tag} {type(dm).__name__}: no transformer block list found; the model is returned unchanged.")
        return []
    if any("nunchaku" in type(b).__module__.lower() or "svdq" in type(b).__name__.lower() for _, _, b in found[:2]):
        print(f"{tag} {type(dm).__name__}: Nunchaku / SVDQ blocks are not supported; the model is returned unchanged.")
        return []
    for j, (path, i, block) in enumerate(found):
        name = f"diffusion_model.{path}.{i}.forward"
        prev = m.object_patches.get(name)
        call = prev if prev is not None else (lambda *a, _b=block, **k: type(_b).forward(_b, *a, **k))
        inner = make(j, block, path, i, len(found))
        m.add_object_patch(name, (lambda *a, _f=inner, _c=call, **k: _f(_c, a, k)))
    return found


def wrap_calls(m, before, after):
    """before(x, timestep, transformer_options) / after() around every model call, keeping earlier wrappers."""
    prev = m.model_options.get("model_function_wrapper")

    def wrapper(apply_model, args):
        x, t, c = args["input"], args["timestep"], args["c"]
        before(x, t, c.get("transformer_options", {}))
        try:
            return prev(apply_model, args) if prev is not None else apply_model(x, t, **c)
        finally:
            after()
    m.set_model_unet_function_wrapper(wrapper)
