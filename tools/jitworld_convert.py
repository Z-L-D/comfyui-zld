#!/usr/bin/env python3
"""Convert the JiT-World release checkpoint (lora.pt) to .safetensors without unpickling arbitrary code.

    python jitworld_convert.py lora.pt jit_world_student.safetensors              # split q/k/v (ZLD loader)
    python jitworld_convert.py lora.pt jit_world_comfy.safetensors --format fused  # stock ComfyUI LoRA loader
    python jitworld_convert.py --verify jit_world_comfy.safetensors

Safety: the .pt is opened with torch.load(weights_only=True), which only rebuilds tensors and plain containers
(dict, list, str, numbers) and refuses any other pickled object, so no code in the file can run. The schema is
checked before anything is written, every tensor must be finite, and the output holds tensors only (safetensors
cannot carry code at all). The training configuration and a SHA-256 of the source go into the file's metadata.

Formats:
  split  keys diffusion_model.<module>.lora_A.weight / lora_B.weight / alpha, with the separate q/k/v adapters kept
         as ...attn.qkv_proj.q_proj etc. Same numbers as the release. Load it with the ZLD "JiT-World LoRA Loader".
  fused  q/k/v adapters merged into one rank-3r adapter on attn.qkv_proj (block-diagonal up matrix, H3's [q|k|v]
         order as ComfyUI lays it out), so ComfyUI's own "LoraLoaderModelOnly" can load it. About twice the size.
"""
import argparse
import hashlib
import json
import sys

import torch

SCHEMA = "h3-recording-single-block-dmd-v1"


def sha256(path, block=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(block)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def strip(key):
    changed = True
    while changed:
        changed = False
        for pre in ("generator.", "dit.", "base_model.model."):
            if key.startswith(pre):
                key, changed = key[len(pre):], True
    return key.replace(".lora_A.default.weight", ".lora_A.weight").replace(".lora_B.default.weight", ".lora_B.weight")


def load_release(path):
    saved = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if not isinstance(saved, dict) or saved.get("schema") != SCHEMA:
        raise SystemExit(f"{path}: not a JiT-World Generated History DMD checkpoint (schema {saved.get('schema') if isinstance(saved, dict) else type(saved)})")
    student = saved["roles"]["adapters"]["student"]
    cfg = saved.get("configuration", {})
    meta = {
        "format": "jit-world-student",
        "source_schema": SCHEMA,
        "step": str(saved.get("step")),
        "student_updates": str(saved.get("student_updates")),
        "history_mode": str(cfg.get("history_mode")),
        "dmd": json.dumps(cfg.get("dmd", {}), default=str),
        "base_model": "MiniMaxAI/MiniMax-H3 Ref2VA",
        "lora_rank": "128",
        "lora_alpha": "128",
        "source_repository": "TencentARC/JiT-World (code Apache-2.0; weights: see the model card)",
    }
    return student, meta


def to_split(student):
    out, ranks = {}, {}
    for k, v in student.items():
        if not torch.is_tensor(v):
            raise SystemExit(f"non-tensor entry {k}")
        if not torch.isfinite(v).all():
            raise SystemExit(f"non-finite values in {k}")
        k2 = "diffusion_model." + strip(k)
        out[k2] = v.contiguous()
        if k2.endswith(".lora_A.weight"):
            ranks[k2[:-len(".lora_A.weight")]] = v.shape[0]
    for base, r in ranks.items():
        out[base + ".alpha"] = torch.tensor(float(r))     # release: lora_alpha = rank, scale 1
    return out


def to_fused(split):
    out = {}
    groups = {}
    for k, v in split.items():
        for p in ("q_proj", "k_proj", "v_proj"):
            tag = f".qkv_proj.{p}."
            if tag in k:
                base = k.split(tag)[0] + ".qkv_proj"
                groups.setdefault(base, {})[(p, k.rsplit(".", 2)[-2] if k.endswith(".weight") else "alpha")] = v
                break
        else:
            out[k] = v
    for base, g in groups.items():
        A = [g[(p, "lora_A")] for p in ("q_proj", "k_proj", "v_proj")]
        B = [g[(p, "lora_B")] for p in ("q_proj", "k_proj", "v_proj")]
        r = A[0].shape[0]
        inner = B[0].shape[0]
        down = torch.cat(A, 0)
        up = torch.zeros(3 * inner, 3 * r, dtype=B[0].dtype)
        for j in range(3):
            up[j * inner:(j + 1) * inner, j * r:(j + 1) * r] = B[j]
        out[base + ".lora_A.weight"] = down.contiguous()
        out[base + ".lora_B.weight"] = up.contiguous()
        out[base + ".alpha"] = torch.tensor(float(3 * r))
    return out


def verify(path):
    from safetensors import safe_open
    with safe_open(path, framework="pt") as f:
        meta = f.metadata() or {}
        keys = list(f.keys())
        bad = [k for k in keys if not torch.isfinite(f.get_tensor(k)).all()]
    print(json.dumps(meta, indent=2))
    print(f"{len(keys)} tensors, {sum(k.endswith('lora_A.weight') for k in keys)} adapters, non-finite: {bad or 'none'}")
    return not bad


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", nargs="?")
    ap.add_argument("dst", nargs="?")
    ap.add_argument("--format", choices=["split", "fused"], default="split")
    ap.add_argument("--dtype", choices=["keep", "bf16", "fp16", "fp32"], default="keep")
    ap.add_argument("--verify", metavar="FILE")
    a = ap.parse_args(argv)
    if a.verify:
        return 0 if verify(a.verify) else 1
    if not a.src or not a.dst:
        ap.error("need SRC and DST")
    from safetensors.torch import save_file
    student, meta = load_release(a.src)
    sd = to_split(student)
    if a.format == "fused":
        sd = to_fused(sd)
    if a.dtype != "keep":
        dt = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[a.dtype]
        sd = {k: (v if k.endswith(".alpha") else v.to(dt)) for k, v in sd.items()}
    meta.update(layout=a.format, source_sha256=sha256(a.src))
    save_file(sd, a.dst, metadata=meta)
    print(f"wrote {a.dst}: {len(sd)} tensors, layout {a.format}")
    verify(a.dst)
    return 0


if __name__ == "__main__":
    sys.exit(main())
