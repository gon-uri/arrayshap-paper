"""Item K units.  Run from the project root, one thread:

    .venv/bin/python experiments/rev/K_target_and_cost/run_units.py --list
    .venv/bin/python experiments/rev/K_target_and_cost/run_units.py --manifest
    .venv/bin/python experiments/rev/K_target_and_cost/run_units.py --unit k1tree__breast_cancer__xgb6
    .venv/bin/python experiments/rev/K_target_and_cost/run_units.py --smoke
    .venv/bin/python experiments/rev/K_target_and_cost/run_units.py --k2-sequential   # job_k2.sh only

(macOS: xgboost and LightGBM need DYLD_LIBRARY_PATH=.venv/lib/python3.12/site-packages/sklearn/.dylibs.)

One result file per unit, ``results/units/<ID>.json``, written atomically (temp file + os.replace);
a unit whose file exists is skipped.  Exit status 3 = blocked (item C's code or files missing);
the pool runner retries such units in its next job.

Units:
  k1tree__<ds>__<model>            K1a on a tree setting (40; n <= 30 on the laptop, else tier 3)
  k1e3__<ds>__<model>__b<k>        K1a-c on E3 poly2/poly3/mlp/knn, instances 5k..5k+4 (96, tier 3)
  k1e3svm__<ds>__b<k>              K1a-c on the E3 svm via item C's closed form (24, tier 3)
  k1csvm__<ds>__b<k>               K1a-c on item C's SVMs at n = 30, 79, 101 (51, tier 3)
  k2__<ds>__<model>__i<i>__<tag>   K2 cost calls (81, tier 4, where = cluster_exclusive: job_k2.sh)
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import numpy as np  # noqa: E402

import klib as K  # noqa: E402
from klib import C  # noqa: E402

E3_N_TRAIN = {"bike_sharing": 4000, "adult_census": 4000, "real_estate": 331, "breast_cancer": 455}
E2_N_TRAIN = {"california_housing": 4000, "bike_sharing": 4000, "forest_fires": 413, "adult_census": 4000,
              "real_estate": 331, "breast_cancer": 455, "nhanesi": 4000, "communities_and_crime": 1595}
TREE_SEC = {"california_housing": 3.0, "bike_sharing": 4.0, "forest_fires": 0.5, "adult_census": 4.0,
            "real_estate": 0.5, "breast_cancer": 0.6, "nhanesi": 4.0, "communities_and_crime": 2.0}
CSVM_BLOCK = {"breast_cancer": 5, "nhanesi": 1, "communities_and_crime": 2}
CSVM_NSV = {"breast_cancer": 106, "nhanesi": 3195, "communities_and_crime": 1166}
HYB_COUNT = {12: 600, 14: 700, 15: 800, 16: 900, 30: 2978, 79: 39088, 101: 43070}   # planning only
TAG_SAFE = {"rules": "rules", "hybrid": "hyb", "hermite(2,2)": "h22"}
TAG_OF = {v: k for k, v in TAG_SAFE.items()}


# =========================================================================== registry
def all_units() -> list[dict]:
    import e3_blackbox as E3

    units = []
    for ds, n in K.E2_DATASETS.items():
        for m in K.E2_MODELS:
            units.append(dict(id=f"k1tree__{ds}__{m}", kind="tree", dataset=ds, model=m, n=n, instances=K.INSTANCES,
                              where="laptop" if n <= 30 else "cluster", tier=3, mem_gb=2.0 if n <= 30 else 3.0,
                              est=30 * (TREE_SEC[ds] + 1.0) + 20))
    for ds, n in K.E3_DATASETS.items():
        N = E3_N_TRAIN[ds]
        for m in K.E3_ENUM_MODELS:
            per = E3.EST_ENUM.get((ds, m), 1.0) / 20 * N * 1.3 + 90
            mem = max(2.0, 3 * N * (1 << n) * 8 / 2**30 + 1.5)
            for k in range(6):
                units.append(dict(id=f"k1e3__{ds}__{m}__b{k}", kind="e3", dataset=ds, model=m, n=n,
                                  instances=list(range(5 * k, 5 * k + 5)), where="cluster", tier=3,
                                  mem_gb=round(mem, 1), est=5 * per))
        for k in range(6):
            units.append(dict(id=f"k1e3svm__{ds}__b{k}", kind="e3svm", dataset=ds, model="svm", n=n,
                              instances=list(range(5 * k, 5 * k + 5)), where="cluster", tier=3, mem_gb=3.0,
                              est=5 * (svm_est(N, int(0.8 * N), n) + 120)))
    for ds, n in K.SVM_DATASETS.items():
        bs = CSVM_BLOCK[ds]
        N = E2_N_TRAIN[ds]
        for k in range(30 // bs):
            insts = list(range(bs * k, bs * k + bs))
            first10 = sum(1 for i in insts if i < 10)
            per = svm_est(N, CSVM_NSV[ds], n)
            P = 20 * HYB_COUNT[n]
            pred_sec = 1.1e-10 * CSVM_NSV[ds] * n                            # per prediction (C probe)
            k1c = len(insts) * 30 * P * pred_sec + first10 * (P * (3 * (1 + 5 + 25) + 30)) * pred_sec / 20 * 20
            units.append(dict(id=f"k1csvm__{ds}__b{k}", kind="csvm", dataset=ds, model="svm", n=n, instances=insts,
                              where="cluster", tier=3, mem_gb=8.0, est=len(insts) * (per + 300) + k1c))
    for ds, m in K2_SETTINGS():
        n = K.SVM_DATASETS[ds]
        for i in (0, 1, 2):
            for tag, safe in TAG_SAFE.items():
                units.append(dict(id=f"k2__{ds}__{m}__i{i}__{safe}", kind="k2", dataset=ds, model=m, n=n,
                                  instances=[i], tag=tag, where="cluster_exclusive", tier=4,
                                  mem_gb=12.0, est=k2_est(n, m, tag)))
    return units


def K2_SETTINGS():
    import k2

    return k2.K2_SETTINGS


def svm_est(N: int, R: int, n: int) -> float:
    """Seconds of the closed form over all N training rows (C probe: about 30 ns per (row, support
    vector, player, node))."""
    return N * R * n * ((n + 1) // 2) * 3e-8


def k2_est(n: int, model: str, tag: str) -> float:
    per_coal = {"svm": {30: 1.7e-4, 79: 5.5e-3, 101: 3.9e-3}, "xgb6": {30: 3e-5, 79: 8e-5, 101: 8e-5},
                "rf": {30: 1e-4, 79: 2e-4, 101: 2e-4}}[model][n]
    reps = 5 + 1 + 1 / 3                       # 5 timing reps, 1 memory rep, Python-heap on instance 0
    over = 5.0 + (3.0 if n <= 30 else 20.0)     # child start + load, estimator overhead (rough)
    if tag == "rules":
        evals = sum(C.rule_count(r, n, 0) for r in C.BUDGET_RULES)
        return reps * (evals * per_coal + 6 * over)
    budget = C.rule_count("hybrid" if tag == "hybrid" else "hermite(2,2)", n, 0)
    return reps * 11 * (budget * per_coal + over)


def unit_by_id(uid: str) -> dict:
    for u in all_units():
        if u["id"] == uid:
            return u
    raise SystemExit(f"unknown unit {uid!r}; see --list")


def result_path(uid: str) -> str:
    return os.path.join(K.UNITS_DIR, f"{uid}.json")


def rel(path: str) -> str:
    return os.path.relpath(path, K.ROOT)


# =========================================================================== environment
def check_frozen_library() -> str:
    import e3_blackbox as E3
    import shapcub

    vendor = os.path.join(K.EXP, "vendor")
    if not os.path.abspath(shapcub.__file__).startswith(vendor + os.sep):
        raise RuntimeError("shapcub is not imported from the frozen copy experiments/vendor")
    sha = E3.vendor_sha256()
    if sha != E3.VENDOR_SHA256:
        raise RuntimeError(f"frozen shapcub hash {sha} != {E3.VENDOR_SHA256}")
    return sha


def code_hash() -> str:
    h = hashlib.sha256()
    for f in ("klib.py", "k1.py", "k2.py", "svm_source.py", "run_units.py"):
        h.update(open(os.path.join(HERE, f), "rb").read())
    return h.hexdigest()[:16]


def versions() -> dict:
    out = dict(python=platform.python_version())
    for mod in ("numpy", "scipy", "sklearn", "shapiq", "xgboost", "lightgbm", "shap", "pandas"):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:  # noqa: BLE001
            out[mod] = "missing"
    return out


def write_json_atomic(path: str, obj) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, default=_jsonable)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _jsonable(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def meta(u: dict, t0: float) -> dict:
    return dict(unit=u["id"], kind=u["kind"], dataset=u["dataset"], model=u["model"], n=u["n"],
                instances=u["instances"], seconds=time.time() - t0, host=K.host_label(), threads=K.blas_threads(),
                code_hash=code_hash(), vendor_sha=check_frozen_library(), versions=versions(),
                written=time.strftime("%Y-%m-%d %H:%M:%S"))


# =========================================================================== one unit
class BlockedError(RuntimeError):
    pass


def c_paired_best(dataset: str, backend) -> str:
    path = backend.paired_table()
    if not path:
        raise BlockedError("item C's paired table (rule hybrid, is_best) does not exist yet")
    import pandas as pd

    p = pd.read_csv(path)
    sel = p[(p.dataset == dataset) & (p.model == "svm") & (p.rule == "hybrid") & (p.is_best.astype(str) == "True")]
    best = str(sel.baseline.iloc[0]).replace("best: ", "").strip() if len(sel) else ""
    if not best:
        raise BlockedError(f"item C's paired table has no is_best row for {dataset} svm hybrid")
    return best


def run_unit(u: dict, smoke: bool = False, out_path: str | None = None, **kw) -> dict:
    import k1

    t0 = time.time()
    check_frozen_library()
    kind = u["kind"]
    if kind == "tree":
        res = k1.tree_unit(u["dataset"], u["model"], u["instances"], smoke=smoke)
    elif kind == "e3":
        src = k1.E3EnumSource(u["dataset"], u["model"])
        st = k1.stored_rows("e3", u["dataset"], u["model"]) if not smoke else dict(best=kw.get("best", ""), inst={})
        res = k1.blackbox_unit(src, u["instances"], st["best"], st, smoke=smoke, unit=u["id"],
                               policies=kw.get("policies"), k1b=kw.get("k1b", True), offbudget=kw.get("offbudget", True))
    elif kind in ("e3svm", "csvm"):
        import svm_source as S

        try:
            be = S.get_backend()
            reason = be.ready()
            if reason:
                raise S.Blocked(reason)
            src_ = None
        except S.Blocked as e:
            raise BlockedError(str(e)) from e
        try:
            src_ = k1.SvmSource("e3svm" if kind == "e3svm" else "csvm", u["dataset"], be)
        except S.Blocked as e:
            raise BlockedError(str(e)) from e
        src = src_
        if kind == "e3svm":
            st = k1.stored_rows("e3", u["dataset"], "svm") if not smoke else dict(best=kw.get("best", ""), inst={})
            best = st["best"]
        else:
            st = dict(best="", inst={})
            best = kw["best"] if smoke else c_paired_best(u["dataset"], be)
        res = k1.blackbox_unit(src, u["instances"], best, st, smoke=smoke, unit=u["id"],
                               policies=kw.get("policies"), k1b=kw.get("k1b", True), offbudget=kw.get("offbudget", True))
    elif kind == "k2":
        import k2

        if u["model"] == "svm" and not kw.get("extra", {}).get("toy"):
            import svm_source as S

            reason = S.c_status()
            if reason:
                raise BlockedError(reason)
        rows = k2.run_k2_unit(u["dataset"], u["model"], u["instances"][0], u["tag"], unit=u["id"],
                              extra=kw.get("extra"), pyheap=kw.get("pyheap"))
        res = dict(k2=rows)
    else:
        raise ValueError(kind)
    res["meta"] = meta(u, t0)
    res["meta"]["smoke"] = smoke
    write_json_atomic(out_path or result_path(u["id"]), res)
    return res


def run_unit_id(uid: str) -> int:
    u = unit_by_id(uid)
    path = result_path(uid)
    if os.path.exists(path):
        print(f"{uid}: result exists ({rel(path)}), skipped")
        return 0
    try:
        res = run_unit(u)
    except BlockedError as e:
        print(f"{uid}: blocked: {e}")
        return 3
    ref = len(res.get("refused", []))
    print(f"{uid}: done in {res['meta']['seconds']:.1f}s -> {rel(path)}" + (f" ({ref} refused games)" if ref else ""))
    return 0


# =========================================================================== K2 sequential job
def k2_sequential() -> int:
    """All K2 units in a fixed order, one after another (job_k2.sh on the exclusive node)."""
    cfg = dict(host=K.host_label(), threads=K.blas_threads(), versions=versions(), code_hash=code_hash(),
               vendor_sha=check_frozen_library(), batch=C.GAME_BATCH, model_cost="real models (no lookup games)",
               concurrent=os.environ.get("K_CONCURRENT", ""), started=time.strftime("%Y-%m-%d %H:%M:%S"))
    for cmd, key in ((["lscpu"], "lscpu"), (["cat", "/proc/meminfo"], "meminfo")):
        try:
            import subprocess

            cfg[key] = subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout
        except Exception:  # noqa: BLE001
            cfg[key] = ""
    write_json_atomic(os.path.join(K.RESULTS, "run_config_k2.json"), cfg)
    blocked, failed = [], []
    for u in [u for u in all_units() if u["kind"] == "k2"]:
        if os.path.exists(result_path(u["id"])):
            continue
        print(f"{time.strftime('%H:%M:%S')} {u['id']}", flush=True)
        try:
            run_unit(u)
        except BlockedError as e:
            blocked.append(u["id"])
            print(f"  blocked: {e}", flush=True)
        except Exception as e:  # noqa: BLE001
            failed.append(u["id"])
            print(f"  FAILED: {type(e).__name__}: {e}", flush=True)
    print(f"K2 sequential: blocked {len(blocked)}, failed {len(failed)}")
    return 0 if not failed else 1


# =========================================================================== smoke
def smoke() -> int:
    """Under 2 minutes; instance 30 and smoke-only draw seeds; numbers are not results."""
    import k2
    import svm_source as S
    import toy_svm

    t0 = time.time()
    out = os.path.join(K.RESULTS, "smoke")
    os.makedirs(out, exist_ok=True)
    checks = {}
    inst = [K.SMOKE_INSTANCE]
    # 1. tree K1a (breast_cancer xgb2, instance 30)
    u = dict(id="smoke_tree", kind="tree", dataset="breast_cancer", model="xgb2", n=30, instances=inst)
    r = run_unit(u, smoke=True, out_path=os.path.join(out, "tree.json"))
    rec = r["k1a"][0]
    checks["tree_phi_vs_path_exact"] = rec["check_phi_vs_reference"] <= K.TOL_PHI
    checks["tree_row_efficiency"] = rec["check_row_efficiency"] <= K.TOL_ROW_EFF
    checks["tree_mc_agree"] = all(m["mc_agree"] == 1 for m in r["mc"])
    print(f"  tree K1a ok ({time.time() - t0:.1f}s)", flush=True)
    # 2. E3 real_estate poly2 instance 30: Phi + validation + one K1b and one K1c policy
    u = dict(id="smoke_e3", kind="e3", dataset="real_estate", model="poly2", n=15, instances=inst)
    r = run_unit(u, smoke=True, out_path=os.path.join(out, "e3.json"), policies=["P0", "P9"], k1b=True,
                 offbudget=False, best="")
    rec = r["k1a"][0]
    checks["e3_table_vs_harness"] = rec["check_table"] <= K.TOL_TABLE
    checks["e3_phi_vs_harness"] = rec["check_phi_vs_reference"] <= K.TOL_PHI
    calls = [c for c in r["calls"] if str(c["status"]).startswith("ok")]
    checks["e3_calls_ok"] = len(calls) >= 4
    # poly2 is of order 2: the hybrid is exact on every game (own-game nmse below the floor)
    checks["e3_hybrid_exact_on_poly2"] = all(c["nmse"] < 1e-20 for c in calls if c["method"] == "hybrid")
    print(f"  E3 K1 ok ({time.time() - t0:.1f}s)", flush=True)
    # 3. item C interface with the toy product-kernel model (K1 path of C's SVMs)
    S.set_backend(toy_svm.ToyBackend(seed=1))
    u = dict(id="smoke_csvm", kind="csvm", dataset=toy_svm.TOY_DATASET, model="svm", n=8, instances=inst)
    r = run_unit(u, smoke=True, out_path=os.path.join(out, "csvm_toy.json"), policies=["P0", "P1", "P6", "P9"],
                 k1b=False, offbudget=False, best="PermutationAntithetic")
    rec = r["k1a"][0]
    checks["toy_svm_phi_rows"] = rec["check_phi_vs_reference"] <= K.TOL_PHI
    checks["toy_svm_row_efficiency"] = rec["check_row_efficiency"] <= K.TOL_ROW_EFF
    checks["toy_svm_calls"] = sum(str(c["status"]).startswith("ok") for c in r["calls"]) >= 5
    print(f"  toy C interface ok ({time.time() - t0:.1f}s)", flush=True)
    # 4. one K2 call with timing and memory children (hybrid, xgb2, n = 30, instance 30)
    spec = dict(dataset="breast_cancer", model="xgb2", instance=K.SMOKE_INSTANCE, n=30, tag="rules", method="hybrid",
                kind="rule", budget=C.rule_count("hybrid", 30, K.SMOKE_INSTANCE), eval="tree", unit="smoke")
    rows = k2.spawn(spec, "time") + k2.spawn(spec, "mem") + k2.spawn(spec, "pyheap")
    t_rows = [x for x in rows if x.get("rep", -9) is not None and x.get("rep", -9) >= 0]
    checks["k2_time_reps"] = len(t_rows) == k2.TIME_REPS and all(str(x["status"]).startswith("ok") for x in t_rows)
    checks["k2_model_time_nonzero_every_rep"] = all(x["seconds_model"] > 0 for x in t_rows)
    mrow = [x for x in rows if x.get("rep") == -1]
    checks["k2_mem_row"] = len(mrow) == 1 and np.isfinite(mrow[0]["peak_rss_mb"])
    # 5. the 100 MB check
    dspec = dict(dataset="none", model="none", instance=0, n=8, tag="dummy", method="dummy100", kind="diagnostic",
                 budget=0)
    dm = k2.spawn(dspec, "mem")[0]
    dp = k2.spawn(dspec, "pyheap")[0]
    checks["mem100_peak_rss"] = 95 <= dm["peak_rss_mb"] <= 130
    checks["mem100_pyheap"] = 95 <= dp["pyheap_peak_mb"] <= 130
    # 6. K2 path for the SVM through the toy backend (black-box and structure-aware evaluation)
    sspec = dict(dataset=toy_svm.TOY_DATASET, model="svm", instance=K.SMOKE_INSTANCE, n=8, tag="rules",
                 method="hybrid", kind="rule", budget=C.rule_count("hybrid", 8, K.SMOKE_INSTANCE), eval="blackbox",
                 toy=True, toy_seed=1, unit="smoke")
    srows = k2.spawn(sspec, "time") + k2.spawn(dict(sspec, eval="structure"), "time")
    checks["k2_toy_svm_both_evaluations"] = len(srows) == 2 * k2.TIME_REPS and all(
        str(x["status"]).startswith("ok") for x in srows)
    write_json_atomic(os.path.join(out, "k2.json"), dict(rows=rows + [dm, dp] + srows))
    elapsed = time.time() - t0
    checks["under_2_minutes"] = elapsed < 120
    summary = dict(checks=checks, seconds=elapsed, mem100=dict(peak_rss_mb=dm["peak_rss_mb"],
                   method=dm["mem_method"], pyheap_peak_mb=dp["pyheap_peak_mb"]),
                   note="smoke: instance 30, smoke-only seeds, toy SVM; numbers are not results")
    write_json_atomic(os.path.join(out, "smoke_summary.json"), summary)
    for k_, v in checks.items():
        print(f"  {'PASS' if v else 'FAIL'}  {k_}")
    print(f"smoke {'passed' if all(checks.values()) else 'FAILED'} in {elapsed:.1f}s; "
          f"100 MB check: rss {dm['peak_rss_mb']:.1f} MB ({dm['mem_method']}), pyheap {dp['pyheap_peak_mb']:.1f} MB")
    return 0 if all(checks.values()) else 1


# =========================================================================== CLI
def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--list", action="store_true")
    g.add_argument("--manifest", action="store_true")
    g.add_argument("--unit")
    g.add_argument("--smoke", action="store_true")
    g.add_argument("--k2-sequential", action="store_true")
    a = p.parse_args(argv)
    if a.list:
        for u in all_units():
            print(f"{u['id']}\t{u['where']}\ttier {u['tier']}\t{u['est'] / 60:.1f} min\t{u['mem_gb']} GB")
        return 0
    if a.manifest:
        for u in all_units():
            print(json.dumps(dict(unit=u["id"], mem_gb=u["mem_gb"], threads=1, est_seconds=int(round(u["est"])),
                                  where=u["where"], tier=u["tier"], result=rel(result_path(u["id"])))))
        return 0
    if a.smoke:
        return smoke()
    if a.k2_sequential:
        return k2_sequential()
    return run_unit_id(a.unit)


if __name__ == "__main__":
    sys.exit(main())
