#!/usr/bin/env python
"""Item G: merge the unit files.

    .venv/bin/python experiments/rev/G_noise/collect.py [--units-dir DIR] [--out DIR]

Writes ``all_rows.csv`` (blocks A, B, R), ``calibration.csv`` (block C), ``draws.npz`` (per-draw
arrays of every unit, prefixed by the unit id), ``run_config.json`` (levels, draws, seeds, code and
library hashes, missing units) and ``DONE`` only when all 239 units are present.  Missing units
are listed; nothing is computed here.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def code_hash() -> str:
    h = hashlib.sha256()
    for f in sorted(glob.glob(os.path.join(HERE, "*.py"))):
        h.update(os.path.basename(f).encode() + b"\0" + open(f, "rb").read())
    return h.hexdigest()[:16]


def collect(units_dir: str, out: str, expected_ids=None) -> dict:
    import numpy as np
    import pandas as pd

    import noise as NZ

    os.makedirs(out, exist_ok=True)
    expected = expected_ids if expected_ids is not None else [u["id"] for u in NZ.units()]
    present, missing = [], []
    rows, calib, arrays = [], [], {}
    for uid in expected:
        path = os.path.join(units_dir, f"{uid}.csv")
        if not os.path.exists(path):
            missing.append(uid)
            continue
        present.append(uid)
        d = pd.read_csv(path)
        d.insert(0, "unit", uid)
        if uid.split("__")[0].endswith("C"):
            calib.append(d)
        else:
            rows.append(d)
            npz = os.path.join(units_dir, f"{uid}.npz")
            if os.path.exists(npz):
                with np.load(npz) as z:
                    for k in z.files:
                        arrays[f"{uid}/{k}"] = z[k]
    if rows:
        pd.concat(rows, ignore_index=True).to_csv(os.path.join(out, "all_rows.csv"), index=False)
    if calib:
        pd.concat(calib, ignore_index=True).to_csv(os.path.join(out, "calibration.csv"), index=False)
    if arrays:
        np.savez_compressed(os.path.join(out, "draws.npz"), **arrays)
    try:
        sys.path.insert(0, os.path.join(NZ.EXPERIMENTS))
        sys.path.insert(0, os.path.join(NZ.EXPERIMENTS, "vendor"))
        import e3_blackbox as E3

        lib = E3.vendor_sha256()
    except Exception as e:  # noqa: BLE001
        lib = f"unavailable ({type(e).__name__})"
    cfg = dict(tau=NZ.TAU, levels=NZ.LEVELS, draws=NZ.DRAWS, heavy_draws=NZ.HEAVY_DRAWS,
               heavy={str(k): sorted(v) for k, v in NZ.HEAVY.items()}, large_extra=NZ.LARGE_EXTRA,
               pool_label_large=NZ.POOL_LABEL_LARGE, block_seed=NZ.BLOCK_SEED, code_hash=code_hash(),
               library_hash=lib, n_expected=len(expected), n_present=len(present), missing=missing,
               collected=time.strftime("%Y-%m-%d %H:%M:%S"))
    with open(os.path.join(out, "run_config.json"), "w") as fh:
        json.dump(cfg, fh, indent=1)
    done = os.path.join(out, "DONE")
    if not missing:
        open(done, "w").write(time.strftime("%Y-%m-%d %H:%M:%S\n"))
    elif os.path.exists(done):
        os.remove(done)
    return cfg


def main(argv=None) -> int:
    import noise as NZ

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--units-dir", default=NZ.UNITS_DIR)
    p.add_argument("--out", default=NZ.RESULTS)
    p.add_argument("--ids", default=None, help="comma-separated unit ids (default: all 239)")
    a = p.parse_args(argv)
    ids = a.ids.split(",") if a.ids else None
    cfg = collect(a.units_dir, a.out, ids)
    print(f"{cfg['n_present']} of {cfg['n_expected']} units present; missing {len(cfg['missing'])}")
    by_block: dict = {}
    for m in cfg["missing"]:
        by_block[m.split("__")[0]] = by_block.get(m.split("__")[0], 0) + 1
    if by_block:
        print("missing by block:", by_block)
    return 0


if __name__ == "__main__":
    sys.exit(main())
