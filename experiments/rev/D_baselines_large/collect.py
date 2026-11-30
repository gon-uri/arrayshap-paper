"""Merge item D's unit files.

    .venv/bin/python experiments/rev/D_baselines_large/collect.py [--units-dir DIR] [--out DIR]

Writes
  results/all_rows.csv            every D row (E3 schema + extra columns)
  results/merged_e2/all_rows.csv  stored E2 rows + D rows in the E2 schema (``gt_rel_diff`` renamed
                                  back to ``treeshap_rel_diff``; extra columns dropped), for the E2
                                  summarisers and calls_lib.winners
  results/collect.json            counts per class and status, unreadable or unknown files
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
import d_lib as L  # noqa: E402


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
            d = pd.read_csv(f, low_memory=False)
            if list(d.columns) != L.row_columns():
                raise ValueError("columns differ from the E3 schema + extras")
            frames.append(d)
        except Exception as e:  # noqa: BLE001
            bad.append(f"{uid} ({type(e).__name__}: {e})")
    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=L.row_columns())
    return df, bad, unknown


def to_e2_schema(d):
    import common as C

    e = d.rename(columns={"gt_rel_diff": "treeshap_rel_diff"})
    return e[C.ROW_COLUMNS]


def merged_e2(d):
    import pandas as pd

    e2 = pd.read_csv(L.E2_ROWS, low_memory=False)
    if not len(d):
        return e2
    return pd.concat([e2, to_e2_schema(d)], ignore_index=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--units-dir", default=L.UNITS_DIR)
    ap.add_argument("--out", default=L.RESULTS)
    a = ap.parse_args(argv)
    d, bad, unknown = load_units(a.units_dir)
    L.write_atomic(os.path.join(a.out, "all_rows.csv"), d.to_csv(index=False))
    m = merged_e2(d)
    L.write_atomic(os.path.join(a.out, "merged_e2", "all_rows.csv"), m.to_csv(index=False))
    units = L.all_units()
    done = {u["unit"] for u in units if os.path.exists(L.result_path(u["unit"], a.units_dir))}
    by_class = {}
    for u in units:
        c = by_class.setdefault(u["cls"], dict(units=0, done=0))
        c["units"] += 1
        c["done"] += u["unit"] in done
    rec = dict(rows=len(d), units_done=len(done), units_total=len(units), by_class=by_class,
               statuses=d.status.astype(str).str.split(":").str[:2].str.join(":").value_counts().to_dict() if len(d) else {},
               unreadable=bad, unknown_files=unknown, merged_rows=len(m), written=time.strftime("%Y-%m-%d %H:%M:%S"))
    L.write_atomic(os.path.join(a.out, "collect.json"), json.dumps(rec, indent=1))
    print(json.dumps({k: rec[k] for k in ("rows", "units_done", "units_total", "unreadable", "unknown_files")}))
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
