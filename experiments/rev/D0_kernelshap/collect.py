"""Merge item D0's unit files.

    .venv/bin/python experiments/rev/D0_kernelshap/collect.py [--units-dir DIR] [--out DIR]

Writes
  results/all_rows.csv     every D0 row (E3 schema + extra columns), both methods
  results/collect.json     units found / missing, rows per method and status, unreadable or unknown
                           files, sample mismatches, solver flags, stored-row checks
Only files of units in the manifest are read; smoke output is never collected.  Read-only on
everything outside results/.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import d0_lib as L  # noqa: E402


def load_units(units_dir: str):
    import pandas as pd

    known = {u["unit"]: u for u in L.all_units()}
    frames, bad, unknown = [], [], []
    for f in L.list_unit_files(units_dir):
        uid = os.path.basename(f)[:-4]
        if uid not in known:
            unknown.append(uid)
            continue
        try:
            with open(f, "rb") as fh:
                if not fh.read().endswith(b"\n"):
                    raise ValueError("truncated")
            d = pd.read_csv(f, low_memory=False, keep_default_na=True)
            if list(d.columns) != L.row_columns():
                raise ValueError("columns differ from the E3 schema + extras")
            if len(d) != 2 * known[uid]["n_tasks"]:
                raise ValueError(f"{len(d)} rows, expected {2 * known[uid]['n_tasks']}")
            frames.append(d)
        except Exception as e:  # noqa: BLE001
            bad.append(f"{uid} ({type(e).__name__}: {e})")
    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=L.row_columns())
    missing = sorted(set(known) - {os.path.basename(f)[:-4] for f in L.list_unit_files(units_dir)})
    return df, bad, unknown, missing


def summary(df) -> dict:
    import numpy as np

    st = df[df.method == "KernelSHAP-stable"]
    alt = st.solver.astype(str).str.extract(r"alt=([0-9.e+-]+)")[0].astype(float)
    cond = st.solver.astype(str).str.extract(r"cond=([0-9.e+inf]+)")[0].astype(float)
    w = df.warnings.astype(str).where(df.warnings.notna(), "")
    return dict(
        rows=int(len(df)),
        by_method_status={f"{m}|{s}": int(c) for (m, s), c in df.groupby(["method", "status"]).size().items()},
        sample_mismatch=int((df.status.astype(str) == "error:sample_mismatch").sum()),
        solver_disagree=int((alt > 1e-10).sum()), max_gelsy_gelsd=float(alt.max()) if len(alt) else None,
        max_cond=float(cond.max()) if len(cond) else None,
        rank_deficient=int((lambda r: (r[0].astype(float) < r[1].astype(float)).sum())(
            st.solver.astype(str).str.extract(r"rank=(\d+)/(\d+)"))),
        not_separated=int(st.solver.astype(str).str.contains("sep=0").sum()),
        n_distinct_differs_from_stored=int(w.str.contains("!= stored").sum()),
        exact_norm_differs=int((df.exact_norm_check > L.NORM_TOL).sum()),
        kadd2_same=int(np.nansum(st.kadd2_same.values)),
    )


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--units-dir", default=L.UNITS_DIR)
    ap.add_argument("--out", default=L.RESULTS)
    a = ap.parse_args(argv)
    df, bad, unknown, missing = load_units(a.units_dir)
    os.makedirs(a.out, exist_ok=True)
    L.write_atomic(os.path.join(a.out, "all_rows.csv"), df.to_csv(index=False))
    info = dict(collected=time.strftime("%Y-%m-%d %H:%M:%S"), units_found=len(L.all_units()) - len(missing),
                units_missing=missing, unreadable=bad, unknown=unknown, tasks_sha256=L.tasks_sha256(),
                **(summary(df) if len(df) else {}))
    L.write_atomic(os.path.join(a.out, "collect.json"), json.dumps(info, indent=1, default=str) + "\n")
    print(json.dumps({k: v for k, v in info.items() if k != "by_method_status"}, default=str))
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
