#!/usr/bin/env python
"""Tier C inputs: the 2^n tables of the small E2 tree games and check V5-E2.

Runs with the project's interpreter (it needs xgboost; nothing is installed or changed there), one
thread.  On macOS xgboost needs ``DYLD_LIBRARY_PATH=.venv/lib/python3.12/site-packages/sklearn/.dylibs``.

    .venv/bin/python experiments/rev/I_gp/prepare_e2_tables.py --v5            # V5-E2 only (5 games)
    .venv/bin/python experiments/rev/I_gp/prepare_e2_tables.py                 # all 600 games (~20-40 min)
    .venv/bin/python experiments/rev/I_gp/prepare_e2_tables.py --smoke         # one game at instance 30

For every game: the table of item B (``experiments/rev/B_spectrum/results/e2_tables``) is reused,
read-only, if it has the right shape, is finite and matches the model at 10 probe coalitions to
1e-12; otherwise the table is enumerated with ``common.make_game`` (batches of 4096).  The exact
values are ``common.path_exact``; ``e3_blackbox.shapley_direct(table)`` must agree to 1e-10 relative
(otherwise the game is refused).  Outputs: ``inputs/e2_tables/<stem>.npy``,
``inputs/e2_exact.csv`` and ``inputs/v5_e2.json``.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import io  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gp_common as G  # noqa: E402

import numpy as np  # noqa: E402

TOL_EXACT = 1e-10
TOL_PROBE = 1e-12
TOL_V5 = 1e-10
N_PROBES = 8


def table_of(game, n: int) -> np.ndarray:
    import e3_blackbox as E3

    N = 1 << n
    out = np.empty(N)
    for s in range(0, N, 4096):
        masks = np.arange(s, min(N, s + 4096))
        out[s: s + len(masks)] = game(E3.coalition_bits(masks, n))
    return out


def probe_ok(t: np.ndarray, game, n: int, stem: str) -> bool:
    import zlib

    import e3_blackbox as E3

    rng = np.random.default_rng([zlib.crc32(stem.encode()), 17])
    m = np.concatenate([[0, (1 << n) - 1], rng.choice(np.arange(1, (1 << n) - 1), N_PROBES, replace=False)])
    fresh = game(E3.coalition_bits(m.astype(np.int64), n))
    return bool(np.allclose(t[m], fresh, rtol=TOL_PROBE, atol=TOL_PROBE * max(1.0, np.abs(fresh).max())))


def prepare_game(ds: str, model: str, inst: int, out_dir: str) -> dict:
    import common as C
    import e3_blackbox as E3

    n = G.E2_DATASETS[ds]
    stem = E3.stem(ds, model, inst)
    game, x, bg, b = C.make_game(ds, model, inst)
    src, t = "built", None
    b_path = os.path.join(G.B_E2_TABLES, stem + ".npy")
    if os.path.exists(b_path):
        tb = np.load(b_path)
        if tb.shape == (1 << n,) and np.isfinite(tb).all() and probe_ok(tb, game, n, stem):
            src, t = "item B", tb
    t0 = time.perf_counter()
    if t is None:
        t = table_of(game, n)
    sec = time.perf_counter() - t0
    exact = C.path_exact(b["ensembles"][model], x, bg)
    direct = E3.shapley_direct(t, n)
    d = float(np.linalg.norm(direct - exact) / max(np.linalg.norm(exact), 1e-300))
    if not d <= TOL_EXACT:
        raise ValueError(f"{stem}: shapley_direct(table) vs path_exact {d:.2e} > {TOL_EXACT:g}")
    G.save_npy_atomic(os.path.join(out_dir, stem + ".npy"), t)
    return dict(dataset=ds, model=model, instance=inst, n=n, table_source=src, enum_seconds=sec, direct_vs_paths=d,
                **{f"phi_{i}": float(v) for i, v in enumerate(exact)})


def v5_e2(out_dir: str, exact_rows: dict) -> dict:
    """The hybrid recomputed on the built table equals the stored E2 row (bike_sharing, instance 0)."""
    import common as C
    import e3_blackbox as E3

    inputs = G.game_inputs("e2")
    games = []
    for model in G.E2_MODELS:
        ds, inst = "bike_sharing", 0
        n = G.E2_DATASETS[ds]
        t = np.load(os.path.join(out_dir, E3.stem(ds, model, inst) + ".npy"))
        er = exact_rows[(ds, model, inst)]
        exact = np.array([float(er[f"phi_{i}"]) for i in range(n)])
        r = inputs[(ds, model, inst)]
        counted = C.CountedGame(E3.LookupGame(t, n))
        est = np.asarray(C.build_rule("hybrid", n, int(r["hybrid_seed"]))(counted))
        nm = G.nmse_of(est, exact)
        stored = float(r["hybrid_nmse"])
        d = abs(nm - stored) / max(abs(stored), 1e-300)
        games.append(dict(model=model, nmse=nm, stored_nmse=stored, rel_diff=d, n_distinct=counted.n_distinct,
                          stored_n_distinct=int(r["hybrid_n_distinct"]),
                          ok=bool((d <= TOL_V5 or (nm < 1e-16 and stored < 1e-16))
                                  and counted.n_distinct == int(r["hybrid_n_distinct"]))))
    return dict(check="V5-E2", tolerance=TOL_V5, games=games, passed=all(g["ok"] for g in games),
                finished=time.strftime("%F %T"))


def write_exact(path: str, rows: dict) -> None:
    cols = ["dataset", "model", "instance", "n", "table_source", "enum_seconds", "direct_vs_paths"] + \
        [f"phi_{i}" for i in range(max(G.E2_DATASETS.values()))]
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=cols, extrasaction="ignore", lineterminator="\n")
    w.writeheader()
    for k in sorted(rows):
        w.writerow(rows[k])
    G.write_atomic(path, buf.getvalue().encode())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--v5", action="store_true", help="only the 5 games of V5-E2 and the check")
    ap.add_argument("--smoke", action="store_true", help="one game at instance 30, into smoke_out/")
    a = ap.parse_args(argv)
    G.check_vendor()
    if a.smoke:
        out_dir = os.path.join(G.SMOKE_DIR, "e2_tables")
        rec = prepare_game("bike_sharing", "rf", G.AUX_INSTANCE, out_dir)
        print(f"smoke: bike_sharing rf i030 ok ({rec['table_source']}, direct vs paths {rec['direct_vs_paths']:.1e})")
        return 0
    exact_path = os.path.join(G.INPUTS_DIR, "e2_exact.csv")
    rows = {}
    if os.path.exists(exact_path):
        rows = {(r["dataset"], r["model"], int(r["instance"])): r for r in G.read_csv_dicts(exact_path)}
    if a.v5:
        todo = [("bike_sharing", m, 0) for m in G.E2_MODELS]
    else:
        todo = [(ds, m, i) for ds in G.E2_DATASETS for m in G.E2_MODELS for i in G.INSTANCES]
    t0 = time.time()
    for k, (ds, m, i) in enumerate(todo):
        if (ds, m, i) in rows and os.path.exists(os.path.join(G.E2_TABLES, f"{ds}__{m}__i{i:03d}.npy")):
            continue
        rows[(ds, m, i)] = prepare_game(ds, m, i, G.E2_TABLES)
        if k % 25 == 0 or k == len(todo) - 1:
            write_exact(exact_path, rows)
            print(f"{k + 1}/{len(todo)} games, {time.time() - t0:.0f} s", flush=True)
    write_exact(exact_path, rows)
    rec = v5_e2(G.E2_TABLES, rows)
    G.write_json_atomic(os.path.join(G.INPUTS_DIR, "v5_e2.json"), rec)
    print(f"V5-E2: {'PASSED' if rec['passed'] else 'FAILED'}")
    return 0 if rec["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
