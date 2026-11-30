#!/usr/bin/env python
"""Collect the unit files of item I (re-runnable at any time; inputs are read only).

    python experiments/rev/I_gp/collect.py

Writes under ``results/``:
* ``all_rows.csv``       the ShaplEIG rows of tiers A, B, C (E3 column schema plus extra columns);
* ``pilot_rows.csv``     the timing-only rows of the calibration P;
* ``merged_e3_rows.csv`` the stored ``experiments/results/e3/all_rows.csv`` plus the tier A/B rows;
* ``merged_e2_rows.csv`` the stored E2 rows of the 20 small settings plus the tier C rows;
* ``validation.json``    the validation units (V-*) and V5-E2, with pass/fail;
* ``run_config.json``    configurations, hosts, numbers of rows by tier and status, unreadable files.
"""
from __future__ import annotations

import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gp_common as G  # noqa: E402

import pandas as pd  # noqa: E402


def read_units(prefixes: tuple[str, ...]) -> tuple[pd.DataFrame, list[str]]:
    frames, bad = [], []
    for f in sorted(glob.glob(os.path.join(G.UNITS_DIR, "*.csv"))):
        name = os.path.basename(f)
        if not name.startswith(prefixes):
            continue
        try:
            with open(f, "rb") as fh:
                if not fh.read().endswith(b"\n"):
                    raise ValueError("truncated")
            d = pd.read_csv(f)
            if list(d.columns) != G.ROW_COLUMNS or d.empty:
                raise ValueError("columns")
            frames.append(d)
        except Exception as e:  # noqa: BLE001
            bad.append(f"{name} ({type(e).__name__}: {e})")
    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=G.ROW_COLUMNS)
    return df, bad


def merged(stored_path: str, new: pd.DataFrame, keep: pd.Series | None = None) -> pd.DataFrame:
    stored = pd.read_csv(stored_path, low_memory=False)
    if keep is not None:
        stored = stored[keep(stored)]
    cols = list(stored.columns) + [c for c in new.columns if c not in stored.columns]
    return pd.concat([stored.reindex(columns=cols), new.reindex(columns=cols)], ignore_index=True)


def main() -> int:
    os.makedirs(G.RESULTS, exist_ok=True)
    rows, bad = read_units(("A__", "B__", "C__"))
    pilot, bad_p = read_units(("P__",))
    G.write_atomic(os.path.join(G.RESULTS, "all_rows.csv"), rows.to_csv(index=False).encode())
    G.write_atomic(os.path.join(G.RESULTS, "pilot_rows.csv"), pilot.to_csv(index=False).encode())
    e3_new = rows[rows.tier.isin(["A", "B"])].drop(columns=["source"], errors="ignore")
    e2_new = rows[rows.tier == "C"].drop(columns=["source"], errors="ignore")
    if len(e3_new):
        m = merged(os.path.join(G.E3_RESULTS, "all_rows.csv"), e3_new)
        G.write_atomic(os.path.join(G.RESULTS, "merged_e3_rows.csv"), m.to_csv(index=False).encode())
    if len(e2_new):
        m = merged(os.path.join(G.E2_RESULTS, "all_rows.csv"), e2_new,
                   keep=lambda d: d.dataset.isin(G.E2_DATASETS) & d.model.isin(G.E2_MODELS))
        G.write_atomic(os.path.join(G.RESULTS, "merged_e2_rows.csv"), m.to_csv(index=False).encode())
    val = {}
    for f in sorted(glob.glob(os.path.join(G.UNITS_DIR, "V-*.json"))):
        with open(f) as fh:
            r = json.load(fh)
        val[r["unit"]] = dict(passed=r["passed"], host=r.get("host"), **{k: r[k] for k in (
            "rel_diff_mapped_back", "max_abs_diff", "identical") if k in r})
        if "call" in r:
            val[r["unit"]].update(nmse=r["call"]["nmse"], n_distinct=r["call"]["n_distinct"],
                                  seconds=r["call"]["seconds"])
    v5e2 = os.path.join(G.INPUTS_DIR, "v5_e2.json")
    if os.path.exists(v5e2):
        with open(v5e2) as fh:
            val["V5-E2"] = dict(passed=json.load(fh)["passed"])
    G.write_json_atomic(os.path.join(G.RESULTS, "validation.json"), val)
    allr = pd.concat([rows, pilot], ignore_index=True)
    cfg = dict(configs=sorted(allr.config.dropna().unique().tolist()), hosts=sorted(allr.host.dropna().unique().tolist()),
               rows_by_tier_status={f"{t}|{s}": int(c) for (t, s), c in allr.groupby(["tier", "status"]).size().items()},
               unreadable=bad + bad_p, versions_of_collector=G.versions())
    G.write_json_atomic(os.path.join(G.RESULTS, "run_config.json"), cfg)
    print(f"{len(rows)} rows (A/B/C), {len(pilot)} calibration rows, {len(val)} validation records, "
          f"{len(bad) + len(bad_p)} unreadable files")
    return 0


if __name__ == "__main__":
    sys.exit(main())
