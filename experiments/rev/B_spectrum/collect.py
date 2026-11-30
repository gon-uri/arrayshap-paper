"""Merge the unit files of item B into the result tables; write results/DONE only when complete.

    .venv/bin/python experiments/rev/B_spectrum/collect.py

Reads ``results/units/<ID>.json`` (never the ``.FAILED.json`` diagnostics) and writes
``results/all_rows.csv`` (schema of experiments/results/e3/all_rows.csv plus block, sqrt_nmse,
unit), ``results/spectrum.csv``, ``results/decomp.csv``, ``results/validation.csv`` and
``results/collect.json`` (status).  ``results/DONE`` is written only if all 39 units are present,
every unit holds its 30 games per model and every check passed.
"""
from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_units as R  # noqa: E402

import pandas as pd  # noqa: E402


def row_columns() -> list[str]:
    import e3_blackbox as E3

    cols = list(E3.COLUMNS)
    if "n_features_used" not in cols:
        cols.append("n_features_used")
    return cols + R.EXTRA_COLUMNS


def collect(results: str = R.RESULTS) -> dict:
    units = R.all_units()
    frames = {k: [] for k in ("rows", "spectrum", "decomp", "validation")}
    missing, incomplete, failed_units = [], [], []
    for u in units:
        path = os.path.join(results, "units", f"{u['id']}.json")
        if not os.path.exists(path):
            missing.append(u["id"])
            if os.path.exists(path[:-5] + ".FAILED.json"):
                failed_units.append(u["id"])
            continue
        with open(path) as fh:
            d = json.load(fh)
        for k in frames:
            frames[k].append(pd.DataFrame(d[k]))
        got = pd.DataFrame(d["validation"]).groupby("model").instance.nunique()
        for m in u["models"]:
            if int(got.get(m, 0)) != len(R.INSTANCES):
                incomplete.append(f"{u['id']}:{m} ({int(got.get(m, 0))} games)")
        if not d["meta"].get("all_pass", False):
            failed_units.append(u["id"])
    out = {}
    os.makedirs(results, exist_ok=True)
    for k, fr in frames.items():
        df = pd.concat(fr, ignore_index=True) if fr else pd.DataFrame()
        if k == "rows" and len(df):
            df = df.reindex(columns=row_columns())
        name = "all_rows.csv" if k == "rows" else f"{k}.csv"
        tmp = os.path.join(results, name + ".tmp")
        df.to_csv(tmp, index=False)
        os.replace(tmp, os.path.join(results, name))
        out[k] = df
    val = out["validation"]
    pass_cols = [c for c in val.columns if c.endswith("_pass")] if len(val) else []
    n_fail = {c: int((val[c] == False).sum()) for c in pass_cols}  # noqa: E712  (None = not applicable)
    n_checked = {c: int(val[c].notna().sum()) for c in pass_cols}
    complete = not missing and not incomplete and not failed_units and all(v == 0 for v in n_fail.values())
    status = dict(units_expected=len(units), units_present=len(units) - len(missing), missing=missing,
                  incomplete=incomplete, failed_units=failed_units, checks_failed=n_fail, checks_applied=n_checked,
                  games=int(len(val)), complete=bool(complete))
    with open(os.path.join(results, "collect.json"), "w") as fh:
        json.dump(status, fh, indent=1)
    done = os.path.join(results, "DONE")
    if complete:
        with open(done, "w") as fh:
            fh.write(f"{len(val)} games, {len(units)} units, all checks passed\n")
    elif os.path.exists(done):
        os.remove(done)
    return status


def main() -> int:
    s = collect()
    print(json.dumps(s, indent=1))
    return 0 if s["complete"] else 1


if __name__ == "__main__":
    sys.exit(main())
