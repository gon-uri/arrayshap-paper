"""Item P: run one setting (dataset x model, 30 games) per unit; resumable.

    run.py --list                 settings and whether their result exists
    run.py --setting DS__MODEL    run one setting (skipped if its result file exists)
    run.py --all                  every missing setting in this process
    run.py --smoke                one random synthetic game (n = 10), written to results/smoke

Unit file: results/units/<dataset>__<model>.json. Writes are atomic; a killed run loses at most the
setting in progress.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import p_lib as P  # noqa: E402

import numpy as np  # noqa: E402


def settings() -> list[str]:
    return [f"{d}__{m}" for d in P.DATASETS for m in P.MODELS]


def unit_path(key: str, root: str = P.UNITS) -> str:
    return os.path.join(root, f"{key}.json")


def stored_hybrid(dataset: str, model: str) -> dict:
    """instance -> stored E3 hybrid row (nmse, budget, n_distinct)."""
    import pandas as pd
    path = os.path.join(P.EXP, "results", "e3", "all_rows.csv")
    cols = ["dataset", "model", "instance", "method", "budget_tag", "seed", "nmse", "n_distinct", "budget"]
    out = {}
    for ch in pd.read_csv(path, usecols=cols, chunksize=500_000, low_memory=False):
        s = ch[(ch.dataset == dataset) & (ch.model == model) & (ch.method == "hybrid") & (ch.budget_tag == "hybrid")]
        for r in s.itertuples():
            out[int(r.instance)] = dict(nmse=float(r.nmse), n_distinct=int(r.n_distinct), seed=int(r.seed))
    return out


def run_setting(key: str, log=print) -> None:
    path = unit_path(key)
    if os.path.exists(path):
        log(f"[P] {key}: exists, skipped")
        return
    dataset, model = key.split("__")
    n = P.DATASETS[dataset]
    E3 = P.e3()
    shapcub = P.use_live()
    import shapiq
    stored = stored_hybrid(dataset, model)
    games = []
    t_start = time.perf_counter()
    for inst in P.INSTANCES:
        t0 = time.perf_counter()
        tpath = E3.table_path(dataset, model, inst)
        t = np.load(tpath)
        if not (t.shape == (1 << n,) and t.dtype == np.float64 and np.isfinite(t).all()):
            raise ValueError(f"bad table {tpath}")
        phi = np.asarray(E3.shapley_direct(t, n), dtype=float)
        g = P.run_game(t, n, inst, phi_ref=phi)
        st = stored.get(inst)
        if st is None:
            g["gate_ok"], g["gate_rel_diff"] = False, float("nan")
        else:
            g["gate_ok"], g["gate_rel_diff"] = P.gate_ok(g["hybrid_values_nmse"], st["nmse"])
            g["stored_n_distinct"] = st["n_distinct"]
        g["budget_ok"] = bool(g["budget"] == g["n_evaluations"] and (st is None or st["n_distinct"] == g["budget"]))
        g["table"] = P.rel(tpath)
        g["seconds"] = time.perf_counter() - t0
        games.append(g)
        log(f"[P] {key} i{inst}: {g['seconds']:.1f}s gate={g['gate_ok']} budget={g['budget']}")
    out = dict(key=key, dataset=dataset, model=model, n=n, in_class=model in P.IN, games=games,
               live_tree_hash=P.tree_hash(os.path.join(P.ROOT, "shapcub")), shapcub_version=shapcub.__version__,
               shapiq_version=shapiq.__version__, numpy_version=np.__version__,
               seconds=time.perf_counter() - t_start, written=time.strftime("%Y-%m-%dT%H:%M:%S"))
    P.write_json_atomic(path, out)
    log(f"[P] {key}: written in {out['seconds']:.0f}s")


def smoke() -> None:
    n = 10
    rng = np.random.default_rng(20261114)
    t = rng.normal(size=1 << n)
    t0 = time.perf_counter()
    g = P.run_game(t, n, 30)
    P.write_json_atomic(os.path.join(P.SMOKE, "smoke_game.json"), g)
    print(f"[P] smoke: {time.perf_counter() - t0:.1f}s, rule {g['pair_index_rule']}, "
          f"{sum('error' in r for r in g['estimates'])} failed estimator calls")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--setting")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.list:
        for k in settings():
            print(k, "done" if os.path.exists(unit_path(k)) else "missing")
    elif a.smoke:
        smoke()
    elif a.setting:
        if a.setting not in settings():
            raise SystemExit(f"unknown setting {a.setting}")
        run_setting(a.setting)
    elif a.all:
        for k in settings():
            run_setting(k)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
