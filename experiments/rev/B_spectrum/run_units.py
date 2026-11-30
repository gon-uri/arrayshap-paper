"""Item B units: interaction spectrum and error decomposition of the hybrid rule.

Run from the project root with the project's interpreter, one thread:

    .venv/bin/python experiments/rev/B_spectrum/run_units.py --list
    .venv/bin/python experiments/rev/B_spectrum/run_units.py --manifest
    .venv/bin/python experiments/rev/B_spectrum/run_units.py --unit e3__bike_sharing
    .venv/bin/python experiments/rev/B_spectrum/run_units.py --smoke

(on macOS xgboost needs DYLD_LIBRARY_PATH=.venv/lib/python3.12/site-packages/sklearn/.dylibs).
One result file per unit, ``results/units/<ID>.json``, written atomically; a unit whose file exists is
skipped.  A unit with a failed check writes ``results/units/<ID>.FAILED.json`` (diagnostics only) and
exits with status 1.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import spectrum_lib as L  # noqa: E402  (puts experiments/vendor and experiments first on sys.path)

import numpy as np  # noqa: E402

EXP = L.EXP
ROOT = os.path.dirname(EXP)
RESULTS = os.path.join(HERE, "results")
UNITS_DIR = os.path.join(RESULTS, "units")
SMOKE_DIR = os.path.join(RESULTS, "smoke")
TABLES_DIR = os.path.join(RESULTS, "e2_tables")

INSTANCES = list(range(30))
SMOKE_INSTANCE = 30
E3_DATASETS = {"bike_sharing": 12, "adult_census": 14, "real_estate": 15, "breast_cancer": 16}
E3_MODELS = ["poly2", "poly3", "mlp", "knn", "svm"]
E2_DATASETS = {"bike_sharing": 12, "forest_fires": 13, "adult_census": 14, "real_estate": 15,
               "breast_cancer": 30, "nhanesi": 79, "communities_and_crime": 101}
E2_MODELS = ["xgb2", "xgb3", "xgb4", "xgb6", "rf"]
IN_CLASS = {"poly2", "poly3", "xgb2", "xgb3", "xgb4"}
E2_SMALL_MAX_N = 16
BATCH = 20_000                      # batch_size of the rule calls, as common.build_rule

# tolerances
TOL_V1 = 1e-9                       # relative, on nmse (or both below FLOOR)
FLOOR = 1e-16
TOL_V2_E3 = 1e-10                   # relative to ||phi|| (unit, see spectrum_lib.check_unit)
TOL_V2_E2 = 1e-12
TOL_V2_LEAF_TABLE = 1e-10           # max |difference| in units of ||phi||
TOL_ABS = 1e-10                     # V3, V4, V6, V7 (in units of ||phi||), V5 (relative to ||Bz||)
TOL_V8 = 1e-16

EXTRA_COLUMNS = ["block", "sqrt_nmse", "unit"]
EST_E2 = {12: 60, 13: 90, 14: 120, 15: 200, 30: 120, 79: 200, 101: 300}


# =========================================================================== unit registry
def all_units() -> list[dict]:
    units = [dict(id=f"e3__{ds}", block="e3", dataset=ds, n=n, models=list(E3_MODELS), est=90)
             for ds, n in E3_DATASETS.items()]
    for ds, n in E2_DATASETS.items():
        block = "e2_small" if n <= E2_SMALL_MAX_N else "e2_large"
        for m in E2_MODELS:
            units.append(dict(id=f"e2__{ds}__{m}", block=block, dataset=ds, n=n, models=[m], est=EST_E2[n]))
    return units


def unit_by_id(uid: str) -> dict:
    for u in all_units():
        if u["id"] == uid:
            return u
    raise SystemExit(f"unknown unit {uid!r}; see --list")


def result_path(uid: str) -> str:
    return os.path.join(UNITS_DIR, f"{uid}.json")


def rel(path: str) -> str:
    return os.path.relpath(path, ROOT)


# =========================================================================== environment checks
def check_frozen_library() -> str:
    import e3_blackbox as E3
    import shapcub

    vendor = os.path.join(EXP, "vendor")
    if not os.path.abspath(shapcub.__file__).startswith(vendor + os.sep):
        raise RuntimeError(f"shapcub imported from {shapcub.__file__}, not from the frozen copy")
    sha = E3.vendor_sha256()
    if sha != E3.VENDOR_SHA256:
        raise RuntimeError(f"frozen shapcub hash {sha} != {E3.VENDOR_SHA256}")
    if not np.allclose(shapcub.rules._W_HYBRID, L.W_HYBRID, rtol=0, atol=1e-15):
        raise RuntimeError("hybrid weights of the library differ from the closed form")
    return sha


def code_hash() -> str:
    h = hashlib.sha256()
    for f in ("spectrum_lib.py", "run_units.py"):
        h.update(open(os.path.join(HERE, f), "rb").read())
    return h.hexdigest()[:16]


# =========================================================================== stored rows
def load_stored(block: str, dataset: str) -> dict:
    """(model, instance, method) -> stored row (dict) of the rules hybrid, hermite(2,2), simpson_oa."""
    import pandas as pd

    src = "e3" if block == "e3" else "e2"
    path = os.path.join(EXP, "results", src, "all_rows.csv")
    keep = {"hybrid", "hermite(2,2)", "simpson_oa"}
    out = {}
    for chunk in pd.read_csv(path, chunksize=200_000, low_memory=False):
        d = chunk[(chunk.dataset == dataset) & chunk.method.isin(keep) & (chunk.budget_tag == chunk.method)]
        for r in d.to_dict("records"):
            out[(r["model"], int(r["instance"]), r["method"])] = r
    return out


# =========================================================================== games
class TimedGame:
    """Accumulates the seconds spent evaluating the game (cost record)."""

    def __init__(self, game) -> None:
        self.game, self.n = game, game.n
        self.n_players = game.n
        self.seconds = 0.0

    def __call__(self, coalitions):
        t0 = time.perf_counter()
        try:
            return self.game(coalitions)
        finally:
            self.seconds += time.perf_counter() - t0


def e3_table(dataset: str, model: str, instance: int):
    """(table, x, bg, source) of an E3 game.  Saved tables are read and probed, never written."""
    import e3_blackbox as E3

    b = E3.load_bundle(dataset)
    n = b["n"]
    f = E3.output_fn(b["models"][model], model, b["task"])
    x, bg = E3.game_rows(dataset, instance)
    path = E3.table_path(dataset, model, instance)
    if instance < 30:
        if not os.path.exists(path):
            raise FileNotFoundError(f"missing saved E3 table {rel(path)}")
        t = np.load(path)
        probe = E3.probe_masks(dataset, model, instance, n)
        fresh = E3.value_of(f, x, bg, E3.coalition_bits(probe, n))
        if not (t.shape == (1 << n,) and t.dtype == np.float64 and np.isfinite(t).all()
                and np.allclose(t[probe], fresh, rtol=1e-12, atol=1e-12 * max(1.0, np.abs(fresh).max()))):
            raise ValueError(f"saved E3 table {rel(path)} fails the probe check")
        return t, x, bg, "saved"
    t = E3.enumerate_table(f, x, bg, E3.ENUM_ROWS[model])
    return t, x, bg, "enumerated"


def e2_table(game, n: int) -> np.ndarray:
    import e3_blackbox as E3

    N = 1 << n
    out = np.empty(N)
    step = 4096
    for s in range(0, N, step):
        masks = np.arange(s, min(N, s + step))
        out[s: s + len(masks)] = game(E3.coalition_bits(masks, n))
    return out


def save_table(path: str, t: np.ndarray) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path[:-4]}.tmp{os.getpid()}.npy"
    with open(tmp, "wb") as fh:
        np.save(fh, t)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


# =========================================================================== one game
def _close_nmse(ours: float, stored: float) -> tuple[float, bool]:
    if not np.isfinite(stored):
        return np.nan, False
    if ours < FLOOR and stored < FLOOR:
        return 0.0, True
    d = abs(ours - stored) / max(abs(stored), 1e-300)
    return float(d), bool(d <= TOL_V1)


def process_game(block: str, dataset: str, model: str, instance: int, stored: dict, unit_id: str,
                 save_tables: bool) -> dict:
    import common as C
    import e3_blackbox as E3
    import shapcub

    t_start = time.perf_counter()
    t_enum = np.nan
    if block == "e3":
        t_e = time.perf_counter()
        t, x, bg, source = e3_table(dataset, model, instance)
        t_enum = time.perf_counter() - t_e
        n = len(x)
        phi = E3.shapley_direct(t, n)
        ob = E3.order_bound(model, n)
        base = dict(dataset=dataset, n=n, model=model, nominal_depth=ob, realised_order=ob,
                    n_active=int((x[None, :] != bg).any(0).sum()), n_features_used=np.nan,
                    ground_truth="enumeration")
        game = E3.LookupGame(t, n)
    else:
        tree_game, x, bg, b = C.make_game(dataset, model, instance)
        n = tree_game.n
        ens = b["ensembles"][model]
        phi = C.path_exact(ens, x, bg)
        c_leaf = L.leaf_components(ens, x, bg)
        info = b["info"][model]
        base = dict(dataset=dataset, n=n, model=model, nominal_depth=C.NOMINAL_DEPTH[model],
                    realised_order=int(info["realised_order"]),
                    n_active=int((np.asarray(x)[None, :] != np.asarray(bg)).any(0).sum()),
                    n_features_used=int(info["n_features_used"]), ground_truth="paths")
        if block == "e2_small":
            t_e = time.perf_counter()
            t = e2_table(tree_game, n)
            t_enum = time.perf_counter() - t_e
            if save_tables:
                save_table(os.path.join(TABLES_DIR, f"{E3.stem(dataset, model, instance)}.npy"), t)
            game = E3.LookupGame(t, n)
            source = "enumerated"
        else:
            t = None
            game = tree_game
            source = "tree"
    sr = stored.get((model, instance, "hybrid"))
    if sr is not None:                                  # identical row metadata as the stored rows
        for k in ("nominal_depth", "realised_order", "n_active", "n_features_used"):
            if k in sr and sr[k] == sr[k]:
                base[k] = sr[k]
    unit = L.check_unit(phi)
    ns = float(phi @ phi)
    nsd = max(ns, 1e-300)
    val = dict(dataset=dataset, model=model, instance=instance, block=block, n=n, unit_scale=unit,
               small_norm=int(ns < C.SMALL_NORM), table_source=source)

    # ---- spectrum
    if t is not None:
        _, pc = L.popcounts(n)
        m = L.moebius(t, n)
        c = L.per_order_components(m, n, pc)
        M = L.dividend_mass(m, n, pc)
        bz = L.banzhaf_from_table(t, n)
        gt_rel = float(np.linalg.norm(c.sum(0) - phi) / unit)
        # V2
        if block == "e3":
            val.update(V2_resid=gt_rel, V2_pass=bool(gt_rel <= TOL_V2_E3))
        else:
            leaf_sum = float(np.linalg.norm(c_leaf.sum(0) - phi) / unit)
            lt = float(np.abs(c_leaf - c).max() / unit)
            val.update(V2_resid=leaf_sum, V2_leaf_vs_table=lt, V2_table_sum_vs_phi=gt_rel,
                       V2_pass=bool(leaf_sum <= TOL_V2_E2 and lt <= TOL_V2_LEAF_TABLE))
        # V5
        bz_c = L.banzhaf_from_components(c)
        v5 = float(np.linalg.norm(bz - bz_c) / max(float(np.linalg.norm(bz)), 1e-6))
        val.update(V5_resid=v5, V5_pass=bool(v5 <= TOL_ABS))
    else:
        c = c_leaf
        M = None
        bz = L.banzhaf_from_components(c)
        gt_rel = float(np.linalg.norm(c.sum(0) - phi) / unit)
        val.update(V2_resid=gt_rel, V2_pass=bool(gt_rel <= TOL_V2_E2), V5_resid=np.nan, V5_pass=None)
    sp = L.spectrum_summaries(c, phi)
    t_prep = time.perf_counter() - t_start

    # ---- the hybrid (with the levels from the same evaluations)
    timed = TimedGame(game)
    counted = C.CountedGame(timed)
    t0 = time.perf_counter()
    res = shapcub.hybrid(counted, n, seed=instance, levels=True, batch_size=BATCH)
    t_hyb = time.perf_counter() - t0
    lv = {r.rule: r for r in res.levels}
    h22, simp = lv["hermite(2,2)"].values, lv["simpson_oa"].values
    d = L.decompose(phi, c, res.nodes, bz, res.values, simp, h22)
    n_distinct = counted.n_distinct

    # ---- array part by order (tables only)
    t1 = time.perf_counter()
    if t is not None:
        import shapcub.designs as D

        A = D.assign_columns(n, None, instance)
        Dk = L.array_part_by_order(m, n, A, c, pc)
        Ak = L.MID_HYBRID * Dk
        a_k = (Ak ** 2).sum(1) / nsd
        v6a = float(np.linalg.norm(Ak.sum(0) - d["A"]) / unit)
        v6b = float(np.linalg.norm(Ak[:5]) / unit)
        val.update(V6_resid_sum=v6a, V6_resid_low=v6b, V6_pass=bool(v6a <= TOL_ABS and v6b <= TOL_ABS))
        a5, a6 = float(a_k[5]) if n >= 5 else 0.0, float(a_k[6]) if n >= 6 else 0.0
        age7 = float(np.sum(Ak[7:].sum(0) ** 2) / nsd) if n >= 7 else 0.0
    else:
        a_k = None
        a5 = a6 = age7 = np.nan
        val.update(V6_resid_sum=np.nan, V6_resid_low=np.nan, V6_pass=None)
    t_arr = time.perf_counter() - t1

    # ---- checks V1, V3, V4, V7, V8
    def stored_nmse(method):
        r = stored.get((model, instance, method))
        if r is None or not str(r.get("status", "")).startswith("ok"):
            return np.nan
        return float(r["nmse"])

    s_h = stored_nmse("hybrid")
    v1, v1p = _close_nmse(d["nmse"], s_h)
    val.update(V1_stored=s_h, V1_ours=d["nmse"], V1_resid=v1, V1_pass=(v1p if np.isfinite(s_h) else None))
    if sr is not None and np.isfinite(sr.get("n_distinct", np.nan)):
        val["n_distinct_stored"] = int(sr["n_distinct"])
    val["n_distinct"] = int(n_distinct)
    v3 = float(np.linalg.norm(d["Q_nodes"] - d["Q_spec"]) / unit)
    v4 = float(np.linalg.norm(d["err"] - d["Q_nodes"] - d["A"]) / unit)
    val.update(V3_resid=v3, V3_pass=bool(v3 <= TOL_ABS), V4_resid=v4, V4_pass=bool(v4 <= TOL_ABS))
    s22 = stored_nmse("hermite(2,2)")
    v7a, v7ap = _close_nmse(d["h22_nmse"], s22)
    v7b = float(np.linalg.norm(d["H22_err"] - d["H22_pred"]) / unit)
    sS = stored_nmse("simpson_oa")
    v7c, v7cp = _close_nmse(d["s_nmse"], sS)
    v7d = float(np.linalg.norm(d["S_err"] - d["S_Q_nodes"] - d["S_A"]) / unit)
    v7e = float(np.linalg.norm(d["S_Q_nodes"] - d["S_Q_spec"]) / unit)
    parts = [v7b <= TOL_ABS, v7d <= TOL_ABS, v7e <= TOL_ABS]
    if np.isfinite(s22):
        parts.append(v7ap)
    if np.isfinite(sS):
        parts.append(v7cp)
    val.update(V7_h22_stored=s22, V7_h22_resid=v7a, V7_h22_pred_resid=v7b, V7_simpson_stored=sS,
               V7_simpson_resid=v7c, V7_simpson_split_resid=v7d, V7_simpson_spec_resid=v7e,
               V7_pass=bool(all(parts)))
    if model in IN_CLASS:
        val.update(V8_q=d["q"], V8_a=d["a"], V8_pass=bool(d["q"] < TOL_V8 and d["a"] < TOL_V8))
    else:
        val.update(V8_q=np.nan, V8_a=np.nan, V8_pass=None)
    checks = [val[k] for k in val if k.endswith("_pass") and val[k] is not None]
    val["all_pass"] = bool(all(checks))

    # ---- records
    seconds_total = time.perf_counter() - t_start
    dec = dict(block=block, dataset=dataset, n=n, model=model, instance=instance, in_class=int(model in IN_CLASS),
               exact_norm_sq=ns, small_norm=int(ns < C.SMALL_NORM), nmse=d["nmse"], sqrt_nmse=float(np.sqrt(d["nmse"])),
               q=d["q"], a=d["a"], x=d["x"], qs=d["qs"], **{"as": d["as"]}, xs=d["xs"], QF=d["QF"],
               a_5=a5, a_6=a6, a_ge7=age7, mid56=sp["mid56"], tail5=sp["tail5"], tail7=sp["tail7"],
               s_nmse=d["s_nmse"], s_q=d["s_q"], s_a=d["s_a"], s_x=d["s_x"],
               h22_nmse=d["h22_nmse"], h22_pred_nmse=d["h22_pred_nmse"],
               n_distinct=int(n_distinct), seconds_game_eval=timed.seconds,
               seconds_hybrid_overhead=t_hyb - timed.seconds,
               seconds_other=seconds_total - t_hyb, seconds_prep=t_prep, seconds_table=t_enum,
               seconds_array_by_order=t_arr,
               threads=1, table_source=source)
    spec = []
    for k in range(1, n + 1):
        spec.append(dict(block=block, dataset=dataset, n=n, model=model, instance=instance, k=k,
                         N_k=float(sp["N"][k]), share_k=float(sp["share"][k]), proj_k=float(sp["proj"][k]),
                         M_k=float(M[k]) if M is not None else np.nan,
                         a_k=float(a_k[k]) if a_k is not None else np.nan))
    rows = []
    v0, vN = float(res.empty_value), float(res.grand_value)
    head = dict(base, instance=instance, budget_tag="hybrid", budget=int(n_distinct), n_distinct=int(n_distinct),
                seed=instance, exact_norm_sq=ns, small_norm=int(ns < C.SMALL_NORM), gt_rel_diff=gt_rel,
                n_terms=np.nan, underdetermined=np.nan, warnings="", block=block, unit=unit_id,
                maxrss_mb=C.maxrss_mb())

    def row(method, kind, config, e, seconds, status):
        sq = float(e @ e)
        nm = sq / ns if ns >= C.SMALL_NORM else np.nan
        return dict(head, method=method, kind=kind, config=config, nmse=nm, sqrt_nmse=float(np.sqrt(nm)) if nm == nm else np.nan,
                    sq_err=sq, max_abs_err=float(np.abs(e).max()), efficiency_gap=float((phi + e).sum() - (vN - v0)),
                    seconds=seconds, status=status if ns >= C.SMALL_NORM else "ok:small_norm",
                    n_zero=int(np.sum((phi + e == 0.0) & (phi != 0.0))))

    rows.append(row("hybrid", "rule", f"shapcub hybrid seed={instance} (recomputed, item B)", d["err"], t_hyb, "ok"))
    rows.append(row("hybrid:exact_midpoint", "oracle", "hybrid weights with the exact Banzhaf midpoint (q)",
                    d["Q_nodes"], np.nan, "ok:diagnostic"))
    rows.append(row("hybrid:exact_quadrature", "oracle", "array part (8/15)(mid - Bz) alone (a)", d["A"], np.nan,
                    "ok:diagnostic"))
    rows.append(row("simpson_oa:exact_midpoint", "oracle", "Simpson weights with the exact Banzhaf midpoint",
                    d["S_Q_nodes"], np.nan, "ok:diagnostic"))
    rows.append(row("simpson_oa:exact_quadrature", "oracle", "Simpson array part (2/3)(mid - Bz) alone", d["S_A"],
                    np.nan, "ok:diagnostic"))
    rows.append(row("hermite(2,2):predicted", "oracle", "sum_k>=5 -(k-3)(k-4)/12 c_k (thm:beyond (i))",
                    d["H22_pred"], np.nan, "ok:diagnostic"))
    return dict(rows=rows, spectrum=spec, decomp=dec, validation=val)


# =========================================================================== one unit
def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def write_json_atomic(path: str, obj) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as fh:
        json.dump(_clean(obj), fh, allow_nan=True)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def run_unit(u: dict, instances, out_path: str, save_tables: bool, stored: dict | None = None) -> int:
    import common as C

    sha = check_frozen_library()
    t0 = time.time()
    if stored is None:
        stored = load_stored(u["block"], u["dataset"])
    out = dict(rows=[], spectrum=[], decomp=[], validation=[])
    for model in u["models"]:
        for i in instances:
            g = process_game(u["block"], u["dataset"], model, i, stored, u["id"], save_tables)
            for k in ("rows", "spectrum"):
                out[k].extend(g[k])
            out["decomp"].append(g["decomp"])
            out["validation"].append(g["validation"])
            if not g["validation"]["all_pass"]:
                print(f"  CHECK FAILED {u['dataset']} {model} i{i}: "
                      + ", ".join(k for k, v in g["validation"].items() if k.endswith("_pass") and v is False),
                      flush=True)
    import platform

    import numpy
    out["meta"] = dict(unit=u["id"], block=u["block"], dataset=u["dataset"], models=u["models"],
                       instances=list(instances), code=code_hash(), vendor_sha256=sha, numpy=numpy.__version__,
                       python=platform.python_version(), platform=platform.platform(terse=True),
                       seconds=time.time() - t0, maxrss_mb=C.maxrss_mb(), threads=1,
                       finished=time.strftime("%Y-%m-%dT%H:%M:%S"))
    ok = all(v["all_pass"] for v in out["validation"])
    out["meta"]["all_pass"] = ok
    if ok:
        write_json_atomic(out_path, out)
        return 0
    write_json_atomic(out_path[:-5] + ".FAILED.json", out)
    return 1


# =========================================================================== smoke
SMOKE_GAMES = [("e3", "bike_sharing", "mlp"), ("e3", "breast_cancer", "poly3"), ("e2_small", "bike_sharing", "rf"),
               ("e2_small", "forest_fires", "xgb4"), ("e2_large", "communities_and_crime", "xgb6")]


def smoke() -> int:
    t0 = time.time()
    print("smoke: unit tests (pytest)", flush=True)
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", os.path.join(HERE, "tests")],
                       cwd=ROOT)
    if r.returncode != 0:
        print("smoke: unit tests FAILED")
        return 1
    status = 0
    for block, ds, model in SMOKE_GAMES:
        u = dict(id=f"smoke__{block}__{ds}__{model}", block=block, dataset=ds, models=[model])
        path = os.path.join(SMOKE_DIR, f"{u['id']}.json")
        for p in (path, path[:-5] + ".FAILED.json"):
            if os.path.exists(p):
                os.remove(p)
        t1 = time.time()
        rc = run_unit(u, [SMOKE_INSTANCE], path, save_tables=False, stored={})
        print(f"smoke: {block} {ds} {model} i{SMOKE_INSTANCE}: {'checks passed' if rc == 0 else 'CHECKS FAILED'} "
              f"({time.time() - t1:.1f} s; V1 and the stored-row parts of V7 not applicable at instance >= 30)",
              flush=True)
        status |= rc
    print(f"smoke: {'OK' if status == 0 else 'FAILED'} in {time.time() - t0:.1f} s (numbers are not results)")
    return status


# =========================================================================== CLI
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--list", action="store_true")
    g.add_argument("--manifest", action="store_true")
    g.add_argument("--unit")
    g.add_argument("--smoke", action="store_true")
    ap.add_argument("--no-save-tables", action="store_true", help="do not save the E2-small tables")
    a = ap.parse_args(argv)
    if a.list:
        for u in all_units():
            print(u["id"])
        return 0
    if a.manifest:
        for u in all_units():
            print(json.dumps(dict(unit=u["id"], mem_gb=1.0, threads=1, est_seconds=u["est"], where="laptop",
                                  tier=0, result=rel(result_path(u["id"])))))
        return 0
    if a.smoke:
        return smoke()
    u = unit_by_id(a.unit)
    path = result_path(u["id"])
    if os.path.exists(path):
        print(f"{u['id']}: result exists, skipped")
        return 0
    t0 = time.time()
    rc = run_unit(u, INSTANCES, path, save_tables=not a.no_save_tables)
    print(f"{u['id']}: {'done' if rc == 0 else 'CHECKS FAILED (see .FAILED.json)'} in {time.time() - t0:.1f} s",
          flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
