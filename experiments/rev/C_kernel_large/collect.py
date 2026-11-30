#!/usr/bin/env python
"""Merge the unit files of item C into results/all_rows.csv (E3 schema + extra columns) and
results/games.csv (exact values and game descriptors of the 180 test games); check completeness
against the manifest; write results/collect_report.json and results/run_config.json.

    collect.py            # from the project root
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import c_lib as L  # noqa: E402


def code_hash() -> str:
    C = L.common()
    h = hashlib.sha256()
    files = sorted(glob.glob(os.path.join(HERE, "*.py"))) + sorted(glob.glob(os.path.join(L.REV, "shared", "*.py")))
    files += [os.path.join(C.HERE, f) for f in ("common.py", "e2_regime_map.py", "e3_blackbox.py",
                                                "e2_summarize.py", "e3_summarize.py")]
    for f in files:
        h.update(os.path.relpath(f, C.ROOT).encode() + b"\0")
        h.update(open(f, "rb").read())
    return h.hexdigest()[:16]


def versions() -> dict:
    import importlib.metadata as md
    import platform

    out = dict(python=platform.python_version(), machine=platform.machine(), system=platform.system())
    for p in ("numpy", "scipy", "pandas", "scikit-learn", "shapiq", "lightgbm", "xgboost", "xgboost-cpu"):
        try:
            out[p] = md.version(p)
        except md.PackageNotFoundError:
            pass
    return out


def collect(units_dir: str = L.UNITS_DIR, results: str = L.RESULTS) -> dict:
    import pandas as pd

    cols = L.row_columns()
    expected = L.all_units()
    frames, missing, bad = [], [], []
    for uid in expected:
        p = os.path.join(units_dir, uid + ".csv")
        if not os.path.exists(p):
            missing.append(uid)
            continue
        try:
            d = pd.read_csv(p, keep_default_na=True)
            if list(d.columns) != cols:
                raise ValueError("columns differ from the schema")
            frames.append(d)
        except Exception as e:  # noqa: BLE001
            bad.append(f"{uid} ({type(e).__name__}: {e})"[:200])
    extra = sorted(set(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(units_dir, "*.csv"))) - set(expected))
    os.makedirs(results, exist_ok=True)
    rep = dict(expected=len(expected), present=len(frames), missing=len(missing), unreadable=bad,
               unexpected_files=extra, missing_units=missing[:2000], written=time.strftime("%Y-%m-%d %H:%M:%S"))
    if frames:
        df = pd.concat(frames, ignore_index=True)
        L.write_atomic(os.path.join(results, "all_rows.csv"), df.to_csv(index=False))
        st = df.status.astype(str)
        rep["rows"] = len(df)
        rep["failed_calls"] = int(st.map(L.common().is_failed).sum())
        rep["refused_rows"] = int(st.str.startswith("refused").sum())
        rep["refused_games"] = sorted({f"{r.model}:{r.dataset}:{int(r.instance)}" for r in df[st.str.startswith("refused")].itertuples()})
    games = []
    for model in L.MODELS:
        for ds in L.DATASETS:
            for i in L.INSTANCES:
                p = L.gameinfo_path(model, ds, i)
                if os.path.exists(p):
                    games.append(L.load_gameinfo(model, ds, i))
    if games:
        g = pd.DataFrame(games)
        g = g[[c for c in g.columns if not c.startswith("phib_")]]
        L.write_atomic(os.path.join(results, "games.csv"), g.to_csv(index=False))
    if os.path.exists(L.MODEL_INFO_PATH):
        with open(L.MODEL_INFO_PATH) as f:
            L.write_atomic(os.path.join(results, "model_info.csv"), f.read())
    L.write_json(os.path.join(results, "collect_report.json"), rep)
    L.write_json(os.path.join(results, "run_config.json"),
                 dict(code_hash=code_hash(), vendor_sha256=L.e3().vendor_sha256(), versions=versions(),
                      model_cost=dict(svm="product-form evaluation of the SVM (model)", block_mlp="lookup"),
                      timeouts=L.TIMEOUT, threads=L.THREADS, seeds=L.N_SEEDS, grid=list(L.GRID),
                      kadd_validated=L.pool.kadd_validated(), validation_passed=L.validation_passed()))
    print(f"[collect] {rep['present']}/{rep['expected']} units, {rep.get('rows', 0)} rows, {len(missing)} missing, "
          f"{len(bad)} unreadable -> {os.path.relpath(results, L.common().ROOT)}/all_rows.csv, games.csv")
    return rep


if __name__ == "__main__":
    collect()
