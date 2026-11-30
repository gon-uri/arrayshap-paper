"""Item Y, GPU node: the environment must have item F's recorded versions (exit 0) or not (exit 1).

The pins are item F's pip freeze (constraints_gpu_f.txt); pillow matters most (it does the Lanczos
resize that defines the image games). Prints one line, no user paths.
"""
from __future__ import annotations

import importlib.metadata as md
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CHECK = ("transformers", "tokenizers", "safetensors", "huggingface_hub", "scikit-image", "numpy", "scipy",
         "pillow", "pandas", "torch")


def pins() -> dict:
    out = {}
    with open(os.path.join(HERE, "constraints_gpu_f.txt")) as fh:
        for line in fh:
            if "==" in line:
                k, v = line.strip().split("==", 1)
                out[k.lower().replace("_", "-")] = v
    return out


def main() -> int:
    want = pins()
    bad, got = [], {}
    for name in CHECK:
        key = name.lower().replace("_", "-")
        try:
            v = md.version(name)
        except md.PackageNotFoundError:
            v = None
        got[name] = v
        w = want.get(key)
        if v is None or (w is not None and v.split("+")[0] != w.split("+")[0]):
            bad.append(f"{name} {v} (F: {w})")
    if not sys.version.startswith("3.11"):
        bad.append(f"python {sys.version.split()[0]} (F: 3.11)")
    try:
        import torch
        if not torch.cuda.is_available():
            bad.append("no CUDA device")
        else:
            x = torch.ones(4, device="cuda") * 2
            if float(x.sum()) != 8.0:
                bad.append("CUDA arithmetic check failed")
    except Exception as e:  # noqa: BLE001
        bad.append(f"torch: {type(e).__name__}")
    print(("env ok: " if not bad else "env NOT ok: " + "; ".join(bad) + " | ")
          + " ".join(f"{k}={v}" for k, v in got.items()), flush=True)
    return 0 if not bad else 1


if __name__ == "__main__":
    raise SystemExit(main())
