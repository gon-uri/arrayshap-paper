"""Concatenate item K's unit files into tables and check completeness.

    .venv/bin/python experiments/rev/K_target_and_cost/collect.py

Reads results/units/*.json (never the smoke folder) and writes, atomically:
  results/k1a_instances.csv   one row per (setting, instance): s2, F, B*, R20, B_match, checks
  results/k1a_mc.csv          one row per (setting, instance, B): analytic and Monte Carlo
  results/calls.csv           K1b/K1c estimator rows (E3 columns, then the reporting columns, then K's)
  results/k2_rows.csv         K2 rows (time repetitions, memory and Python-heap rows)
  results/refused.csv         refused games with the reason
  results/collect.json        units present / missing by kind, per-setting refused counts
"""
from __future__ import annotations

import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import pandas as pd  # noqa: E402

import klib as K  # noqa: E402


def write_csv(df: pd.DataFrame, name: str) -> str:
    path = os.path.join(K.RESULTS, name)
    tmp = f"{path}.tmp{os.getpid()}"
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)
    return path


def ordered(df: pd.DataFrame) -> pd.DataFrame:
    cols = K.all_columns()
    for c in cols:
        if c not in df.columns:
            df[c] = pd.NA
    return df[cols + [c for c in df.columns if c not in cols]]


def collect(units_dir: str = K.UNITS_DIR) -> dict:
    import run_units as RU

    files = sorted(glob.glob(os.path.join(units_dir, "*.json")))
    parts = {k: [] for k in ("k1a", "mc", "calls", "k2", "refused")}
    present, bad = [], []
    for f in files:
        try:
            with open(f) as fh:
                r = json.load(fh)
        except (OSError, ValueError) as e:
            bad.append(f"{os.path.basename(f)} ({type(e).__name__})")
            continue
        uid = r.get("meta", {}).get("unit", os.path.basename(f)[:-5])
        if r.get("meta", {}).get("smoke"):
            continue
        present.append(uid)
        for k in parts:
            for row in r.get(k, []):
                parts[k].append(dict(row, unit=uid))
    out = {}
    if parts["k1a"]:
        out["k1a_instances"] = write_csv(pd.DataFrame(parts["k1a"]), "k1a_instances.csv")
    if parts["mc"]:
        out["k1a_mc"] = write_csv(pd.DataFrame(parts["mc"]), "k1a_mc.csv")
    if parts["calls"]:
        out["calls"] = write_csv(ordered(pd.DataFrame(parts["calls"])), "calls.csv")
    if parts["k2"]:
        out["k2_rows"] = write_csv(ordered(pd.DataFrame(parts["k2"])), "k2_rows.csv")
    write_csv(pd.DataFrame(parts["refused"], columns=["family", "dataset", "model", "n", "instance", "reason"]
                           if not parts["refused"] else None), "refused.csv")
    units = RU.all_units()
    expected = {u["id"]: u["kind"] for u in units}
    have = set(present)
    summary = dict(n_files=len(files), unreadable=bad, present=len(have & set(expected)),
                   expected=len(expected),
                   missing_by_kind={k: sorted(u for u, kk in expected.items() if kk == k and u not in have)
                                    for k in sorted(set(expected.values()))},
                   outputs={k: os.path.relpath(v, K.ROOT) for k, v in out.items()})
    if parts["k1a"]:
        d = pd.DataFrame(parts["k1a"])
        summary["refused_per_setting"] = {f"{a}/{b}": int(c) for (a, b), c in
                                          d.groupby(["dataset", "model"]).refused.sum().items() if c}
    metas = []
    for f in files:
        try:
            with open(f) as fh:
                m = json.load(fh).get("meta", {})
            if not m.get("smoke"):
                metas.append(m)
        except (OSError, ValueError):
            pass
    cfg = dict(code_hashes=sorted({m.get("code_hash", "") for m in metas}),
               vendor_sha=sorted({m.get("vendor_sha", "") for m in metas}),
               hosts=sorted({m.get("host", "") for m in metas}), threads=sorted({m.get("threads", -1) for m in metas}),
               versions=sorted({json.dumps(m.get("versions", {}), sort_keys=True) for m in metas}),
               batch=K.C.GAME_BATCH, model_cost=dict(K1_e3="lookup of per-row tables (times are diagnostics only)",
                                                     K1_svm="item C structure-aware value", K2="real models"))
    cpath = os.path.join(K.RESULTS, "run_config.json")
    with open(cpath + ".tmp", "w") as fh:
        json.dump(cfg, fh, indent=1)
    os.replace(cpath + ".tmp", cpath)
    summary["mixed_code_versions"] = len(cfg["code_hashes"]) > 1
    path = os.path.join(K.RESULTS, "collect.json")
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as fh:
        json.dump(summary, fh, indent=1)
    os.replace(tmp, path)
    return summary


def main() -> int:
    s = collect()
    miss = {k: len(v) for k, v in s["missing_by_kind"].items()}
    print(f"{s['present']} of {s['expected']} units present; missing by kind: {miss}; unreadable: {s['unreadable']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
