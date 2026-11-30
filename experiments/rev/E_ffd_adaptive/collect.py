"""Merge item E's unit files (``results/units/*.json``) into tables, and write the stage-2 inputs.

    .venv/bin/python experiments/rev/E_ffd_adaptive/collect.py

Writes (relative to this folder):
* ``results/all_rows.csv``: every result row, columns of experiments/results/e3/all_rows.csv followed
  by run_units.EXTRA_COLUMNS (``bench`` = e2 / e3, ``stage`` = s1 / s2);
* ``results/alg2_details.csv``: branch, tests, fit and both counts per (game, seed, method);
* ``results/validation.json``: V1, V2 and the per-game gates G1-G3 of every stage-1 unit;
* ``inputs/stage2_budgets.csv``: B_i = the largest main cost of FFD-RD+corr over the LS seeds of
  instance i, for every setting whose stage-1 unit is complete (synced to the cluster).
Only unit files are read, so the script can be re-run at any time.
"""
from __future__ import annotations

import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import run_units as RU  # noqa: E402


def load_units(units_dir: str = RU.UNITS_DIR) -> dict[str, dict]:
    out = {}
    for f in sorted(glob.glob(os.path.join(units_dir, "*.json"))):
        if ".tmp" in os.path.basename(f):
            continue
        with open(f) as fh:
            out[os.path.basename(f)[:-5]] = json.load(fh)
    return out


def tables(units: dict[str, dict]) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    rows, det, val = [], [], {"units": {}, "paper_games": {}}
    for uid, u in units.items():
        if u.get("stage") in ("s1", "s2"):
            rows += u.get("rows", [])
        if u.get("stage") == "s1":
            det += u.get("details", [])
            val["units"][uid] = dict(code_hash=u.get("code_hash"), games=u.get("games"))
        if u.get("stage") == "v":
            val["paper_games"][uid] = {k: u[k] for k in ("game", "n", "m", "reps", "checks", "reported", "passed",
                                                         "code_hash") if k in u}
    cols = RU.columns()
    df = pd.DataFrame(rows).reindex(columns=cols) if rows else pd.DataFrame(columns=cols)
    dd = pd.DataFrame(det)
    return df, dd, val


def stage2_budgets(df: pd.DataFrame, units: dict[str, dict]) -> pd.DataFrame:
    done = {(u["bench"], u["dataset"], u["model"]) for u in units.values() if u.get("stage") == "s1"}
    m = df[(df.stage == "s1") & (df.method == RU.alg2.MAIN)]
    if m.empty:
        return pd.DataFrame(columns=["bench", "dataset", "model", "n", "instance", "budget", "n_seeds"])
    g = m.groupby(["bench", "dataset", "model", "n", "instance"], as_index=False).agg(
        budget=("n_distinct", "max"), n_seeds=("seed", "nunique"))
    keep = np.array([(b, d, mo) in done for b, d, mo in zip(g.bench, g.dataset, g.model)], dtype=bool)
    g = g[keep & (g.n_seeds == RU.N_LS_SEEDS).to_numpy()].copy()
    g["budget"] = g.budget.astype(int)
    return g.sort_values(["bench", "dataset", "model", "instance"]).reset_index(drop=True)


def write_csv_atomic(path: str, d: pd.DataFrame) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}"
    d.to_csv(tmp, index=False)
    os.replace(tmp, path)


def main() -> int:
    units = load_units()
    if not units:
        print("no unit files yet")
        return 0
    df, dd, val = tables(units)
    write_csv_atomic(os.path.join(RU.RESULTS, "all_rows.csv"), df)
    write_csv_atomic(os.path.join(RU.RESULTS, "alg2_details.csv"), dd)
    RU.write_json_atomic(os.path.join(RU.RESULTS, "validation.json"), val)
    b = stage2_budgets(df, units)
    write_csv_atomic(os.path.join(RU.INPUTS, "stage2_budgets.csv"), b)
    n_s1 = sum(u.get("stage") == "s1" for u in units.values())
    n_s2 = sum(u.get("stage") == "s2" for u in units.values())
    print(f"{len(units)} unit files ({n_s1} stage 1, {n_s2} stage 2): {len(df)} rows, {len(dd)} detail rows; "
          f"stage-2 budgets for {b.groupby(['bench', 'dataset', 'model']).ngroups if len(b) else 0} settings")
    for uid, v in val["paper_games"].items():
        print(f"{uid}: passed = {v.get('passed')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
