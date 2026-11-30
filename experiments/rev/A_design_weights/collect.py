"""Merge the unit files of item A into one table.

    .venv/bin/python experiments/rev/A_design_weights/collect.py [--results DIR]

Reads ``<results>/units/*.csv`` (one file per unit, written atomically by run_units.py) and writes
``<results>/all_rows.csv`` (the column schema of experiments/results/e3/all_rows.csv plus item A's
extra columns, alib.COLUMNS), ``<results>/run_config.json`` (units present / missing, row counts,
failed checks and calls, versions) and ``<results>/DONE`` when every unit of ``run_units.py
--list`` (validation units excluded) has its file.  Prints counts only, never errors.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import alib as L  # noqa: E402

import pandas as pd  # noqa: E402


def versions() -> dict:
    out = {"python": sys.version.split()[0]}
    for mod in ("numpy", "scipy", "pandas", "sklearn", "shapiq", "lightgbm", "xgboost"):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:  # noqa: BLE001
            out[mod] = "unavailable"
    return out


def collect(results: str) -> dict:
    import run_units as RU

    files = sorted(glob.glob(os.path.join(results, "units", "*.csv")))
    frames, bad = [], []
    for f in files:
        try:
            with open(f, "rb") as fh:
                raw = fh.read()
            if not raw.endswith(b"\n"):
                raise ValueError("truncated")
            d = pd.read_csv(f, low_memory=False)
            if list(d.columns) != L.COLUMNS or d.empty:
                raise ValueError("unexpected columns or empty")
            frames.append(d)
        except Exception as e:  # noqa: BLE001
            bad.append(f"{os.path.basename(f)} ({type(e).__name__}: {e})")
    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=L.COLUMNS)
    expected = [u["id"] for u in RU.all_units() if u["group"] != "validate"]
    present = {os.path.basename(f)[:-4] for f in files}
    missing = [u for u in expected if u not in present]
    extra = sorted(present - set(expected))
    st = df.status.astype(str) if len(df) else pd.Series(dtype=str)
    cfg = dict(units_expected=len(expected), units_present=len(present & set(expected)), units_missing=missing,
               unexpected_unit_files=extra, unreadable=bad, rows=int(len(df)),
               failed_checks=int(st.str.startswith("error:check").sum()),
               failed_calls=int((st.str.startswith(("error", "timeout")) & ~st.str.startswith("error:check")).sum()),
               rank_flags=int((df.rank_flag == 1).sum()) if len(df) else 0,
               versions=versions())
    os.makedirs(results, exist_ok=True)
    tmp = os.path.join(results, f"all_rows.csv.tmp{os.getpid()}")
    df.to_csv(tmp, index=False)
    os.replace(tmp, os.path.join(results, "all_rows.csv"))
    with open(os.path.join(results, "run_config.json"), "w") as fh:
        json.dump(cfg, fh, indent=1)
    done = os.path.join(results, "DONE")
    if not missing and not bad:
        with open(done, "w") as fh:
            fh.write("all units present\n")
    elif os.path.exists(done):
        os.remove(done)
    return cfg


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=L.RESULTS)
    a = ap.parse_args(argv)
    cfg = collect(a.results)
    print(f"{cfg['units_present']} of {cfg['units_expected']} units, {cfg['rows']} rows, "
          f"{cfg['failed_checks']} failed checks, {cfg['failed_calls']} failed calls, {cfg['rank_flags']} rank flags, "
          f"{len(cfg['unreadable'])} unreadable files")
    return 0


if __name__ == "__main__":
    sys.exit(main())
