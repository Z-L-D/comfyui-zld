# shared_blocks.py
#
# Shared Blocks: store a run of similar transformer blocks as one shared set of weights plus a small correction per block,
#       W_i = W + U_i D_i        (rank r; every block keeps its own norms and modulation)
# The scheme is Looped Diffusion (Tanmay Patil, github.com/Tanmaypatil123/looped-diffusion, Apache-2.0): Ideogram 4.6 with
# blocks 1-13 of 34 stored as one block and rank-512 corrections is 27% smaller. The author released that one model and the
# code to run it, not the code that made it. Here the factorisation is computed from the weights of whatever model is
# connected, without training: W and the corrections are fitted in turns (W = mean of W_i - U_i D_i, U_i D_i = best rank-r
# fit of W_i - W). It saves video memory and costs a little speed: every block still runs, with one more small product.
#
# It only works where blocks are alike, and that depends on the model. The report gives the relative weight error, which is
# what was thrown away. The author's page lists 0.041 for the change in the model's prediction at rank 512 (0.134 at rank
# 128); that is a different measure, so compare pictures too (Speed Error Probe).

import copy
import hashlib
import json
import os

import torch

import comfy.model_management
import comfy.utils

from .loop_blocks import find_blocks, parse_blocks

LOG = "[ZLD][SharedBlocks]"


class SharedLinear(torch.nn.Module):
    """shared(x) + up(down(x)). The three parts are ordinary ComfyUI layers, so offloading and casting keep working."""

    def __init__(self, shared, down, up, bias=None):
        super().__init__()
        self.shared, self.down, self.up, self.own_bias = shared, down, up, bias
        self.in_features, self.out_features = shared.in_features, shared.out_features
        self.weight_function, self.bias_function = [], []

    @property
    def weight(self):                          # for blocks that read the matrix instead of calling the layer
        w = self.shared.weight
        return w + (self.up.weight.to(w).float() @ self.down.weight.to(w).float()).to(w)

    @property
    def bias(self):
        return None if self.own_bias is None else self.own_bias.weight[0]

    def forward(self, x, *a, **k):
        y = self.shared(x) + self.up(self.down(x))
        if self.own_bias is not None:
            y = y + self.own_bias.weight[0].to(y)
        return y


def low_rank(r, k):
    k = min(k, *r.shape)
    if k * 3 > min(r.shape):
        u, s, v = torch.linalg.svd(r, full_matrices=False)
    else:
        with torch.random.fork_rng(devices=[r.device] if r.is_cuda else []):
            torch.manual_seed(0)
            u, s, v = torch.svd_lowrank(r, q=min(k + 16, *r.shape), niter=3)
        v = v.T
    root = s[:k].clamp_min(0).sqrt()
    return u[:, :k] * root, root[:, None] * v[:k]


def factor(ws, rank, rounds=4):
    """[W_i] -> (W, [(U_i, D_i)], relative error of each)"""
    base = torch.stack([w for w in ws]).mean(0)
    for _ in range(max(1, rounds)):
        uv = [low_rank(w - base, rank) for w in ws]
        base = base + 1.5 * (sum(w - u @ v for w, (u, v) in zip(ws, uv)) / len(ws) - base)      # a longer step settles sooner
    uv = [low_rank(w - base, rank) for w in ws]
    err = [float((w - base - u @ v).norm() / w.norm().clamp_min(1e-12)) for w, (u, v) in zip(ws, uv)]
    return base, uv, err


def _own_copy(model):
    """A patcher whose modules can be changed without touching the loaded model. Tensors are shared until they move."""
    if model.is_dynamic():
        return model.clone(disable_dynamic=True)              # loads its own copy from the checkpoint
    comfy.model_management.unload_model_and_clones(model)
    net, memo = model.model.diffusion_model, {}
    for p in net.parameters():
        memo[id(p)] = torch.nn.Parameter(p.data, requires_grad=False)
    for b in net.buffers():
        memo[id(b)] = b
    m = model.clone()
    m.model = copy.copy(model.model)
    m.model.__dict__ = dict(model.model.__dict__)
    m.model._modules = dict(model.model._modules)
    own = m.model._modules["diffusion_model"] = copy.deepcopy(net, memo)
    for mod in own.modules():                  # methods another node patched during an earlier run point at the original model
        for k in [k for k, v in mod.__dict__.items() if callable(v) and callable(getattr(type(mod), k, None))]:
            del mod.__dict__[k]
    m.backup, m.object_patches_backup, m.pinned = {}, {}, set()      # clones share these; this one has its own weights
    m.size = 0
    m.model.current_weight_patches_uuid = None
    return m


def _weight(m, key):
    w = m.patch_weight_to_device(key, device_to=m.load_device, return_weight=True)
    if w.__class__.__name__ == "QuantizedTensor" or not w.is_floating_point():
        raise ValueError("Shared Blocks needs a model in fp16, bf16 or fp32. For a quantized model, more quantization saves more than sharing does.")
    return w.to(device=m.load_device, dtype=torch.float32)


def _targets(dm, spec):
    blocks = find_blocks(dm)
    if len(blocks) < 3:
        raise ValueError("Shared Blocks: no list of transformer blocks was found in this model.")
    if (spec or "auto").strip().lower() == "auto":            # the longest list, after its first block, 38% of the depth
        name = max({p for p, _, _ in blocks}, key=lambda q: sum(p == q for p, _, _ in blocks))
        mine = [i for i, b in enumerate(blocks) if b[0] == name]
        ids = mine[1:1 + max(2, round(0.38 * len(blocks)))]
    else:
        ids = parse_blocks(spec, len(blocks))
    if len(ids) < 2:
        raise ValueError("Shared Blocks: choose at least two blocks.")
    chosen = [blocks[i] for i in ids]
    names = [{n: tuple(l.weight.shape) for n, l in b.named_modules() if isinstance(l, torch.nn.Linear) and l.weight is not None} for _, _, b in chosen]
    same = [n for n in names[0] if all(x.get(n) == names[0][n] for x in names)]
    if len({p for p, _, _ in chosen}) > 1 or not same:
        raise ValueError("Shared Blocks: these blocks are not of one kind, so they cannot share weights. Choose a range inside one list (on Flux, only double blocks or only single blocks).")
    return ids, chosen, same


def _file(name):
    import folder_paths
    d = os.path.join(folder_paths.get_output_directory(), "zld_shared_blocks")
    os.makedirs(d, exist_ok=True)
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in name.strip())[:80]
    return os.path.join(d, safe + ".safetensors") if safe else None


@torch.no_grad()
def apply_shared_blocks(model, blocks="auto", rank=0, name="", rounds=4):
    """(model, report)"""
    m = _own_copy(model)
    dm = m.model.diffusion_model
    ids, chosen, layers = _targets(dm, blocks)
    # modulation is small and tells a pass where it is: every block keeps its own, as in the original
    layers = [n for n in layers if not any(t in n.lower() for t in ("adaln", "modulation", "_mod", "norm"))]
    n = len(chosen)
    errs, before, after = {}, 0, 0
    path, cache = _file(name) if name.strip() else None, {}
    first = chosen[0][2].get_submodule(layers[0]).weight
    mark = hashlib.sha256(json.dumps([ids, int(rank), rounds, layers, sorted((k, len(v)) for k, v in m.patches.items())]).encode()
                          + first.flatten()[:: max(1, first.numel() // 4096)].float().cpu().numpy().tobytes()).hexdigest()
    if path and os.path.isfile(path):
        cache, meta = comfy.utils.load_torch_file(path, safe_load=True, return_metadata=True)
        if (meta or {}).get("mark") != mark:
            cache = {}
    store = {}
    bar = comfy.utils.ProgressBar(len(layers))
    for layer in layers:
        mods = [b.get_submodule(layer) for _, _, b in chosen]
        rows, cols = mods[0].weight.shape
        r = int(rank) if rank > 0 else max(8, round(min(rows, cols) / 9))
        full, part = n * rows * cols, rows * cols + n * r * (rows + cols)
        before += full
        if part >= full:                                       # a small layer: sharing would not save anything
            after += full
            continue
        after += part
        old = mods[0].weight
        if f"{layer}|W" in cache:
            W, uv = cache[f"{layer}|W"], [(cache[f"{layer}|{i}|U"], cache[f"{layer}|{i}|D"]) for i in range(n)]
            err = cache[f"{layer}|err"].tolist()
        else:
            ws = [_weight(m, f"diffusion_model.{p}.{i}.{layer}.weight") for p, i, _ in chosen]
            W, uv, err = factor(ws, r, rounds)
            del ws
        errs[layer] = err
        cast = lambda t: torch.nn.Parameter(t.to(device=old.device, dtype=old.dtype).contiguous(), requires_grad=False)
        store[f"{layer}|W"], store[f"{layer}|err"] = W.to("cpu", old.dtype).contiguous(), torch.tensor(err)

        def like(t):
            l = copy.copy(mods[0])
            l.__dict__ = {k: v for k, v in mods[0].__dict__.items()}
            l._parameters, l._buffers, l._modules = {"weight": cast(t), "bias": None}, {}, {}
            l.weight_function, l.bias_function = [], []
            l.out_features, l.in_features = t.shape
            return l
        shared = like(W)
        for j, ((p, i, b), (u, v), mod) in enumerate(zip(chosen, uv, mods)):
            store[f"{layer}|{j}|U"], store[f"{layer}|{j}|D"] = u.to("cpu", old.dtype).contiguous(), v.to("cpu", old.dtype).contiguous()
            bias = None
            if mod.bias is not None:
                bias = like(m.patch_weight_to_device(f"diffusion_model.{p}.{i}.{layer}.bias", return_weight=True)[None])
                m.patches.pop(f"diffusion_model.{p}.{i}.{layer}.bias", None)
            parent, _, leaf = layer.rpartition(".")
            setattr(b.get_submodule(parent), leaf, SharedLinear(shared, like(v), like(u), bias))
            m.patches.pop(f"diffusion_model.{p}.{i}.{layer}.weight", None)      # a LoRA there is part of the fit now
        del W, uv, mods
        bar.update(1)
    if not errs:
        raise ValueError("Shared Blocks: this rank is so high that nothing would be saved. Lower it.")
    if path and not cache:
        comfy.utils.save_torch_file(store, path, metadata={"mark": mark})
    m.size = 0
    m.patches_uuid = __import__("uuid").uuid4()
    total = sum(t.numel() for t in m.model.diffusion_model.parameters())
    saved = before - after
    per = [sum(e[j] for e in errs.values()) / len(errs) for j in range(n)]
    lines = [f"Blocks {ids[0]}-{ids[-1]} ({n}) share {len(errs)} matrices. The model is {100 * saved / (total + saved):.0f}% smaller: {(total + saved) / 1e9:.2f} to {total / 1e9:.2f} billion numbers.",
             f"Average weight error {100 * sum(per) / n:.1f}% (0% = nothing lost)."]
    lines += [f"  block {i}: {100 * e:.1f}%" for i, e in zip(ids, per)]
    worst = max(errs, key=lambda k: sum(errs[k]))
    lines.append(f"Hardest matrix to share: {worst} ({100 * sum(errs[worst]) / n:.1f}%).")
    if sum(per) / n > 0.3:
        lines.append("These blocks are hardly alike: expect a visibly different or broken picture. Try other blocks or a higher rank.")
    text = "\n".join(lines)
    print(f"{LOG} " + "\n  ".join(lines[:2]))
    return m, text
