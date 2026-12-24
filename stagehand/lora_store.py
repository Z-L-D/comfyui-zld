"""Loads LoRA files for use at run time, without touching the model's weights."""
import copy
import logging
import os

import torch

import comfy.lora
import comfy.lora_convert
import comfy.model_management
import comfy.model_patcher
import comfy.utils
import comfy.weight_adapter
import folder_paths

PREFIX = "diffusion_model."
_cache = {}


class Part:
    """One adapter on one linear layer; offset/length select q, k or v inside a fused qkv output."""

    def __init__(self, adapter, offset, length):
        self.adapter, self.offset, self.length = adapter, offset, length


class LoraModule(torch.nn.Module):
    """Holds a LoRA's tensors, so ComfyUI's memory management can move them like any model."""

    def __init__(self, parts, dtype):
        super().__init__()
        self.parts = {}  # layer path -> [Part]
        self.slots = []  # (adapter, weight index, parameter name)
        self.device = torch.device("cpu")
        for path, entries in parts.items():
            for part in entries:
                adapter = copy.copy(part.adapter)
                adapter.multiplier, adapter.is_conv, adapter.conv_dim, adapter.kw_dict = 1.0, False, 0, {}
                adapter.weights = list(adapter.weights)
                for i, w in enumerate(adapter.weights):
                    if isinstance(w, torch.Tensor):
                        name = "w{}".format(len(self.slots))
                        # parameters, because ComfyUI does not count or move buffers
                        self.register_parameter(name, torch.nn.Parameter(w.to(dtype=dtype) if w.is_floating_point() else w, requires_grad=False))
                        self.slots.append((adapter, i, name))
                self.parts.setdefault(path, []).append(Part(adapter, part.offset, part.length))

    def bind(self, device):
        """Point the adapters at the tensors where they are now (normally already on the GPU)."""
        for adapter, i, name in self.slots:
            adapter.weights[i] = getattr(self, name).to(device)

    def release(self):
        """Drop the references, the parameters stay managed by ComfyUI."""
        for adapter, i, _ in self.slots:
            adapter.weights[i] = None


def _supported(adapter):
    """Only adapters that purely add to a layer's output can be limited to some of its tokens."""
    base = comfy.weight_adapter.WeightAdapterBase
    cls = type(adapter)
    return (isinstance(adapter, base) and cls.h is not base.h and cls.g is base.g
            and cls.bypass_forward is base.bypass_forward)


def _build(path, model, family):
    raw = comfy.utils.load_torch_file(path, safe_load=True)
    key_map = comfy.lora.model_lora_keys_unet(model.model, {})
    loaded = comfy.lora.load_lora(comfy.lora_convert.convert_lora(raw), key_map, log_missing=False)
    layers = dict(model.model.diffusion_model.named_modules())
    parts, skipped = {}, []
    for key, adapter in loaded.items():
        weight_key, offset, length = key, None, None
        if isinstance(key, tuple):  # q, k or v of a fused qkv layer
            weight_key = key[0]
            dim, offset, length = key[1]
            if dim != 0:
                skipped.append(weight_key)
                continue
        layer = None
        if weight_key.startswith(PREFIX) and weight_key.endswith(".weight"):
            layer = weight_key[len(PREFIX):-len(".weight")]
        if layer not in layers or family.token_scope(layer) is None or not _supported(adapter):
            skipped.append(weight_key)
            continue
        parts.setdefault(layer, []).append(Part(adapter, offset, length))

    name = os.path.basename(path)
    if not parts:
        raise ValueError("'{}' is not a {} LoRA that can be limited to a box.".format(name, family.title))
    if skipped:
        logging.warning("Canvas LoRA: %s: %d parts cannot be limited to a box and were left out (first: %s)",
                        name, len(skipped), skipped[0])
    dtype = model.model.get_dtype_inference()
    if dtype not in (torch.bfloat16, torch.float16, torch.float32):
        dtype = torch.bfloat16
    logging.info("Canvas LoRA: %s ready, %d layers", name, len(parts))
    return comfy.model_patcher.ModelPatcher(LoraModule(parts, dtype), load_device=model.load_device,
                                            offload_device=comfy.model_management.unet_offload_device())


def load(names, model, family):
    """Returns {name: patcher}. Only the LoRAs of the latest run are kept in memory."""
    shape = tuple(sorted(k for k, _ in model.model.diffusion_model.named_modules() if k.startswith(family.first_block)))
    out, keep = {}, {}
    for name in names:
        path = folder_paths.get_full_path("loras", name)
        if path is None:
            raise FileNotFoundError("LoRA '{}' was not found. Pick it again on the canvas.".format(name))
        key = (path, os.path.getmtime(path), shape, str(model.load_device), str(model.model.get_dtype_inference()))
        keep[key] = _cache.get(key) or _build(path, model, family)
        out[name] = keep[key]
    _cache.clear()
    _cache.update(keep)
    return out
