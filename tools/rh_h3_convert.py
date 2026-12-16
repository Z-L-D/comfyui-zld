"""Convert the RH-H3 Infinite student (NVFP4-RHT16 single file) to a ComfyUI MiniMax H3 checkpoint.

    python tools/rh_h3_convert.py rh_h3_infinite_exp4c_g080_nvfp4.safetensors rh_h3_infinite_student_fp8.safetensors --weights fp8

Run from the pack folder (needs torch). Same code as the RH-H3 Infinite Convert Checkpoint node.
"""
import argparse
import importlib.util
import os
import sys


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--weights", choices=("fp8", "bf16"), default="fp8")
    a = ap.parse_args()
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    spec = importlib.util.spec_from_file_location("rh_h3", os.path.join(here, "rh_h3.py"))
    rh = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rh)
    if not rh.is_rh_checkpoint(a.src):
        sys.exit(f"{a.src} is not an RH-H3 Infinite NVFP4-RHT16 file")
    if os.path.abspath(a.src) == os.path.abspath(a.dst):
        sys.exit("destination must differ from source")

    def prog(i, n):
        print(f"\r{i}/{n}", end="", flush=True)

    info = rh.convert_checkpoint(a.src, a.dst, fmt=a.weights, progress=prog)
    print(f"\ndone: {info}")


if __name__ == "__main__":
    main()
