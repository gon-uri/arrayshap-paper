"""Item E units: FFD-RD with Zhou et al.'s Algorithm 2.

Run from the project root with the project's interpreter, one thread:

    .venv/bin/python experiments/rev/E_ffd_adaptive/run_units.py --list
    .venv/bin/python experiments/rev/E_ffd_adaptive/run_units.py --manifest
    .venv/bin/python experiments/rev/E_ffd_adaptive/run_units.py --unit s1__e3__bike_sharing__mlp
    .venv/bin/python experiments/rev/E_ffd_adaptive/run_units.py --smoke

(on macOS xgboost and LightGBM need DYLD_LIBRARY_PATH=.venv/lib/python3.12/site-packages/sklearn/.dylibs).

Units
* ``s1__<e2|e3>__<dataset>__<model>``: stage 1, Algorithm 2 on the 30 games of a setting, 3 LS seeds,
  all variants; per-game gates G1 (Algorithm 1 = stored FFD-RD row), G2, G3.  Laptop.
* ``v1_wvg``, ``v2_airport``: the paper's two simulations (validation gates).  Laptop.
* ``s2__<e2|e3>__<dataset>__<model>__b<k>``: stage 2 (C3b), every rev-pool baseline at the budget
  B_i of instances 10k..10k+9 (from ``inputs/stage2_budgets.csv``; exit 3 if missing).  Cluster.

One result file per unit, ``results/units/<ID>.json``, written atomically; a unit whose file exists
is skipped.  A failed gate raises (exit status 1, nothing written).
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REV = os.path.dirname(HERE)
EXP = os.path.dirname(REV)
ROOT = os.path.dirname(EXP)
sys.path.insert(0, REV)
sys.path.insert(0, HERE)
from shared import _paths  # noqa: E402,F401  (experiments/vendor first, then experiments, on sys.path)

import numpy as np  # noqa: E402

import alg2  # noqa: E402

RESULTS = os.path.join(HERE, "results")
UNITS_DIR = os.path.join(RESULTS, "units")
SMOKE_DIR = os.path.join(RESULTS, "smoke")
INPUTS = os.path.join(HERE, "inputs")
BUDGETS_FILE = os.environ.get("E_FFD_BUDGETS_FILE") or os.path.join(INPUTS, "stage2_budgets.csv")

INSTANCES = list(range(30))
SMOKE_INSTANCE = 30
N_LS_SEEDS = 3
BLOCK = 10
TIMEOUT = 300.0
BLOCKED_EXIT = 3
TIER = 2                                  # item E
TOL_G1 = 1e-12
FLOOR = 1e-16

E2_DATASETS = {"bike_sharing": 12, "forest_fires": 13, "adult_census": 14, "real_estate": 15,
               "breast_cancer": 30, "nhanesi": 79, "communities_and_crime": 101}
E2_MODELS = ["xgb2", "xgb3", "xgb4", "xgb6", "rf"]
E3_DATASETS = {"bike_sharing": 12, "adult_census": 14, "real_estate": 15, "breast_cancer": 16}
E3_MODELS = ["poly2", "poly3", "mlp", "knn", "svm"]

EXTRA_COLUMNS = ["bench", "sqrt_nmse", "eval_seconds", "overhead_seconds", "threads", "authors_count", "stage", "unit"]


def e3_columns() -> list[str]:
    """Column schema of experiments/results/e3/all_rows.csv (header read, not hard-coded)."""
    with open(os.path.join(EXP, "results", "e3", "all_rows.csv")) as fh:
        return fh.readline().strip().split(",")


def columns() -> list[str]:
    return e3_columns() + EXTRA_COLUMNS


def threads() -> int:
    try:
        return int(os.environ.get("OMP_NUM_THREADS", "1"))
    except ValueError:
        return 1


# =========================================================================== registry
def settings() -> list[tuple[str, str, str, int]]:
    out = [("e2", ds, m, n) for ds, n in E2_DATASETS.items() for m in E2_MODELS]
    out += [("e3", ds, m, n) for ds, n in E3_DATASETS.items() for m in E3_MODELS]
    return out


def est_stage1(bench: str, n: int) -> float:
    if bench == "e3":
        return 120.0
    return {12: 60.0, 13: 60.0, 14: 70.0, 15: 80.0, 30: 150.0, 79: 900.0, 101: 1100.0}[n]


def est_stage2(bench: str, n: int) -> float:
    if bench == "e3":
        return 300.0
    return {12: 300.0, 13: 300.0, 14: 360.0, 15: 420.0, 30: 4200.0, 79: 3600.0, 101: 4500.0}[n]


def mem_stage2(n: int) -> float:
    # 15 GB at n >= 79: measured peak on the cluster 13.0 GB
    return 15.0 if n >= 79 else (3.0 if n == 30 else 2.0)


def tier_of(u: dict) -> int:
    """Stage-2 units at 79 and 101 features run 1.5 h at 13 GB: tier 4, behind items C and D."""
    return 4 if u.get("stage") == "s2" and int(u.get("n", 0)) >= 79 else TIER


def all_units() -> list[dict]:
    units = []
    for bench, ds, m, n in settings():
        units.append(dict(id=f"s1__{bench}__{ds}__{m}", stage="s1", bench=bench, dataset=ds, model=m, n=n,
                          instances=list(INSTANCES), mem_gb=2.0 if n >= 79 else 1.5, where="laptop",
                          est=est_stage1(bench, n)))
    units.append(dict(id="v1_wvg", stage="v", game="wvg", mem_gb=1.5, where="laptop", est=300.0))
    units.append(dict(id="v2_airport", stage="v", game="airport", mem_gb=2.0, where="laptop", est=400.0))
    for bench, ds, m, n in settings():
        for k in range(len(INSTANCES) // BLOCK):
            units.append(dict(id=f"s2__{bench}__{ds}__{m}__b{k}", stage="s2", bench=bench, dataset=ds, model=m,
                              n=n, instances=INSTANCES[k * BLOCK:(k + 1) * BLOCK], mem_gb=mem_stage2(n),
                              where="cluster", est=est_stage2(bench, n)))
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


def code_hash() -> str:
    h = hashlib.sha256()
    for f in ("alg2.py", "paper_games.py", "run_units.py"):
        with open(os.path.join(HERE, f), "rb") as fh:
            h.update(fh.read())
    return h.hexdigest()[:16]


def check_frozen_library() -> str:
    import e3_blackbox as E3
    import shapcub

    vendor = os.path.join(EXP, "vendor")
    if not os.path.abspath(shapcub.__file__).startswith(vendor + os.sep):
        raise RuntimeError(f"shapcub imported from {shapcub.__file__}, not from the frozen copy")
    sha = E3.vendor_sha256()
    if sha != E3.VENDOR_SHA256:
        raise RuntimeError(f"frozen shapcub hash {sha} != {E3.VENDOR_SHA256}")
    return sha


def _jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (set, tuple)):
        return list(o)
    raise TypeError(type(o).__name__)


def write_json_atomic(path: str, obj) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, default=_jsonable)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


# =========================================================================== games
def e2_context(dataset: str, model: str, instance: int) -> dict:
    import e2_regime_map as E2

    ctx = E2.build_context(dataset, model, instance, "paths")
    base = dict(ctx["base"])
    base["gt_rel_diff"] = base.pop("treeshap_rel_diff")     # E3 schema
    ctx["base"] = base
    return ctx


def e3_table(dataset: str, model: str, instance: int):
    """(table, x, bg, source).  Saved tables (instances 0-29) are read and probed, never written;
    instances >= 30 (smoke) are enumerated in memory."""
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
    return E3.enumerate_table(f, x, bg, E3.ENUM_ROWS[model]), x, bg, "enumerated"


def e3_context(dataset: str, model: str, instance: int) -> dict:
    import common as C
    import e3_blackbox as E3

    b = E3.load_bundle(dataset)
    n = b["n"]
    t, x, bg, _src = e3_table(dataset, model, instance)
    sp = E3.spectrum(t, n)
    rec = sp["record"]
    if not (rec["gt_hard_ok"] and rec["eff_hard_ok"]):
        raise ValueError(f"E3 exact values fail the harness check ({dataset} {model} i{instance})")
    exact = sp["phi"]
    ob = E3.order_bound(model, n)
    base = dict(dataset=dataset, n=n, model=model, nominal_depth=ob, realised_order=ob, instance=instance,
                ground_truth="enumeration", gt_rel_diff=rec["gt_rel_diff"],
                n_active=int((x[None, :] != bg).any(0).sum()), n_features_used=np.nan)
    norm = float(np.sum(exact ** 2))
    return dict(game=E3.LookupGame(t, n), exact=exact, v_empty=float(t[0]), v_grand=float(t[-1]), n=n,
                base=base, small_norm=int(norm < C.SMALL_NORM))


def context(bench: str, dataset: str, model: str, instance: int) -> dict:
    return e2_context(dataset, model, instance) if bench == "e2" else e3_context(dataset, model, instance)


def stored_ffd_row(bench: str, dataset: str, model: str, instance: int) -> dict | None:
    """The stored FFD-RD row of a game (E2/E3 per-game checkpoint), or None (instance >= 30)."""
    import pandas as pd

    path = os.path.join(EXP, "results", bench, "games", f"{dataset}__{model}__i{instance:03d}.csv")
    if not os.path.exists(path):
        return None
    d = pd.read_csv(path)
    d = d[(d.method == "ffd_rd") & (d.budget_tag == "ffd_rd")]
    return None if d.empty else d.iloc[0].to_dict()


def g1_check(stored: dict | None, n_distinct: int, nmse: float) -> str:
    """G1: Algorithm 1 = the stored FFD-RD row (count equal, nmse within 1e-12 relative, or both
    below 1e-16).  Returns "pass" or "no_stored_row"; raises on a mismatch."""
    if stored is None:
        return "no_stored_row"
    if int(stored["n_distinct"]) != int(n_distinct):
        raise RuntimeError(f"G1: n_distinct {n_distinct} != stored {stored['n_distinct']}")
    s = float(stored["nmse"])
    if np.isfinite(s) and np.isfinite(nmse):
        if not ((s < FLOOR and nmse < FLOOR) or abs(nmse - s) <= TOL_G1 * abs(s)):
            raise RuntimeError(f"G1: nmse {nmse!r} != stored {s!r}")
    elif np.isfinite(s) != np.isfinite(nmse):
        raise RuntimeError(f"G1: nmse {nmse!r} vs stored {s!r}")
    return "pass"


# =========================================================================== stage 1
def config_alg2(method: str, instance: int, m: int = alg2.M_SQUARES) -> str:
    t2 = alg2.T2_SMALL if method == alg2.T2S else alg2.T2
    direction = "text (Phi^ on Phi~)" if method == alg2.TEXTREG else "code (Phi~ on Phi^)"
    extra = " reshrink" if method == alg2.RESHRINK else ""
    return (f"alg2 t1={alg2.T1} t2={t2} m={m} alpha={alg2.ALPHA} r2={alg2.R2_MIN} spline=gcv "
            f"test={direction}{extra} seed_perm={instance}")


def stage1_game(bench: str, dataset: str, model: str, instance: int, uid: str, check_union: bool) -> dict:
    """All rows and details of one game (3 LS seeds).  Raises on a failed gate."""
    import common as C

    ctx = context(bench, dataset, model, instance)
    n, exact, v0, vN, base = ctx["n"], ctx["exact"], ctx["v_empty"], ctx["v_grand"], ctx["base"]
    seeds = [instance + 1000 * j for j in range(N_LS_SEEDS)]
    t0 = time.perf_counter()
    res = alg2.ffd_rd_corr(ctx["game"], n, perm_seed=instance, ls_seeds=seeds)
    wall = time.perf_counter() - t0
    a1 = res.alg1
    if abs(a1.v0 - v0) > 1e-12 * max(1.0, abs(v0)) or abs(a1.vN - vN) > 1e-12 * max(1.0, abs(vN)):
        raise RuntimeError("v(empty) / v(N) of Algorithm 1 differ from the context")
    rows, details, checks = [], [], {}
    common_row = dict(base, kind="published", maxrss_mb=C.maxrss_mb(), n_terms=np.nan, underdetermined=np.nan,
                      warnings="", threads=threads(), stage="s1", unit=uid, bench=bench)

    def make_row(method, est, seed, count, ev, ov, tag, cfg, extra_status="", ac=np.nan):
        r = dict(common_row, method=method, config=cfg, budget_tag=tag, budget=count, n_distinct=count, seed=seed,
                 **alg2.metrics(est, exact, v0, vN))
        r["status"] += extra_status
        r.update(sqrt_nmse=float(np.sqrt(r["nmse"])) if np.isfinite(r["nmse"]) else np.nan, eval_seconds=ev,
                 overhead_seconds=ov, seconds=ev + ov, authors_count=ac)
        return r

    a1_over = max(0.0, a1.seconds - a1.eval_seconds)
    r_ffd = make_row("ffd_rd", a1.phi, instance, a1.n_distinct, a1.eval_seconds, a1_over, "ffd_rd",
                     f"shapcub ffd_rd seed={instance} (recomputed for gate G1)")
    rows.append(r_ffd)
    checks["G1"] = g1_check(stored_ffd_row(bench, dataset, model, instance), a1.n_distinct, r_ffd["nmse"])
    r_shr = make_row(alg2.SHRINK, res.shrink, instance, a1.n_distinct, a1.eval_seconds, a1_over, alg2.SHRINK,
                     f"Phi~ (v(N)-v(0))/sum(Phi~) seed_perm={instance}",
                     "" if res.shrink_defined else ":shrink_undefined")
    rows.append(r_shr)
    details.append(dict(bench=bench, dataset=dataset, n=n, model=model, instance=instance, seed=instance, method=alg2.SHRINK,
                        branch="shrink", shrink_factor=res.shrink_factor, shrink_defined=int(res.shrink_defined),
                        main_count=a1.n_distinct, authors_count=a1.n_distinct, alg1_count=a1.n_distinct,
                        sum_phi_tilde=float(np.sum(a1.phi))))
    # G2: shrinkage keeps exact values exact
    if np.isfinite(r_ffd["nmse"]) and r_ffd["nmse"] < FLOOR:
        if not (np.isfinite(r_shr["nmse"]) and r_shr["nmse"] < FLOOR):
            raise RuntimeError(f"G2: FFD-RD exact (nmse {r_ffd['nmse']:.1e}) but +shrink nmse {r_shr['nmse']:.1e}")
        checks["G2"] = "pass"
    else:
        checks["G2"] = "not_applicable"
    g3 = []
    for sr in res.seeds:
        per_coal = sr.eval_seconds / sr.ls_new if sr.ls_new else 0.0
        over_seed = max(0.0, sr.seconds - sr.eval_seconds)
        for method, est in sr.estimates.items():
            d = sr.details[method]
            count = d["main_count"]
            if check_union:
                indep = alg2.union_count_independent(a1, sr, alg2.stages_of(method, d))
                if indep != count:
                    raise RuntimeError(f"G3: {method} seed {sr.seed}: count {count} != independent {indep}")
                g3.append(f"{method}@{sr.seed}")
            ev = a1.eval_seconds + (count - a1.n_distinct) * per_coal
            status = ":shrink_undefined" if d.get("shrink_undefined") else ""
            rows.append(make_row(method, est, sr.seed, count, ev, a1_over + over_seed, method,
                                 config_alg2(method, instance), status, ac=d["authors_count"]))
            details.append(dict(bench=bench, dataset=dataset, n=n, model=model, instance=instance, seed=sr.seed, method=method,
                                sum_phi_tilde=float(np.sum(a1.phi)), **d))
    checks["G3"] = f"pass ({len(g3)} counts)" if check_union else "not_checked_on_this_game"
    return dict(rows=rows, details=details, checks=checks, wall_seconds=wall, n=n)


def run_stage1(u: dict, smoke: bool = False) -> dict:
    sha = check_frozen_library()
    out = dict(unit=u["id"], stage="s1", bench=u["bench"], dataset=u["dataset"], model=u["model"], n=u["n"],
               code_hash=code_hash(), vendor_sha256=sha, started=time.time(), rows=[], details=[], games=[])
    for k, i in enumerate(u["instances"]):
        g = stage1_game(u["bench"], u["dataset"], u["model"], i, u["id"], check_union=(k == 0))
        out["rows"] += g["rows"]
        out["details"] += g["details"]
        out["games"].append(dict(instance=i, checks=g["checks"], wall_seconds=g["wall_seconds"]))
    out["finished"] = time.time()
    out["maxrss_mb"] = __import__("common").maxrss_mb()
    return out


# =========================================================================== stage 2
def read_budgets(path: str = BUDGETS_FILE):
    import pandas as pd

    if not os.path.exists(path):
        return None
    return pd.read_csv(path)


def budgets_for(u: dict, path: str = BUDGETS_FILE) -> dict | None:
    """{instance: B_i} for the unit's instances, or None if any is missing (blocked)."""
    d = read_budgets(path)
    if d is None:
        return None
    d = d[(d.bench == u["bench"]) & (d.dataset == u["dataset"]) & (d.model == u["model"])]
    got = {int(r.instance): int(r.budget) for r in d.itertuples()}
    if not all(i in got for i in u["instances"]):
        return None
    return {i: got[i] for i in u["instances"]}


def stage2_seeds(bench: str, n: int, instance: int) -> list[int]:
    import common as C

    if bench == "e3":
        return [instance + 1000 * j for j in range(3)]
    return C.baseline_seeds(n, instance)


class TimedGame:
    def __init__(self, game) -> None:
        self.game, self.n, self.n_players = game, game.n, game.n
        self.seconds = 0.0

    def __call__(self, coalitions):
        t0 = time.perf_counter()
        try:
            return self.game(coalitions)
        finally:
            self.seconds += time.perf_counter() - t0


def baseline_call(ctx: dict, name: str, budget: int, seed: int) -> dict:
    import common as C
    from shared import pool

    n = ctx["n"]
    info: dict = {}
    tg = TimedGame(ctx["game"])
    res = C.run_call(pool.rev_fn(name, n, budget, seed, info), tg, ctx["exact"], ctx["v_empty"], ctx["v_grand"],
                     TIMEOUT)
    terms = C.baseline_terms(name, n, budget)
    res["n_terms"] = terms
    res["underdetermined"] = (int(res["n_distinct"] < terms)
                              if np.isfinite(terms) and res["status"].startswith("ok") else np.nan)
    extra = []
    if info.get("solver"):
        extra.append(f"solver: {info['solver']}")
    if info.get("surrogate"):
        extra.append(f"surrogate: {info['surrogate']}")
    if extra:
        res["warnings"] = " | ".join([w for w in [res.get("warnings", "")] + extra if w])[:400]
    res["eval_seconds"] = tg.seconds
    res["overhead_seconds"] = max(0.0, float(res["seconds"]) - tg.seconds) if np.isfinite(res["seconds"]) else np.nan
    res["config"] = pool.rev_config(name, n, budget)
    return res


BLANK = dict(n_distinct=0, nmse=np.nan, sq_err=np.nan, small_norm=np.nan, max_abs_err=np.nan,
             efficiency_gap=np.nan, seconds=0.0, maxrss_mb=np.nan, n_terms=np.nan, underdetermined=np.nan,
             n_zero=np.nan, warnings="", eval_seconds=0.0, overhead_seconds=0.0)


def stage2_game(bench: str, dataset: str, model: str, instance: int, budget: int, uid: str,
                names: list[str] | None = None, seeds: list[int] | None = None) -> list[dict]:
    """Every rev-pool baseline at ``budget`` on one game (E2 rules: kADD-2 skip, OddSHAP duplicates
    copied as ``ok:same_run_as_<first>``); a failed call is retried once at the end."""
    import common as C
    from shared import pool

    ctx = context(bench, dataset, model, instance)
    n = ctx["n"]
    norm = float(np.sum(ctx["exact"] ** 2))
    rows = []
    odd_runs: dict = {}
    for name in (names if names is not None else [b for b, _ in pool.rev_baselines(n)]):
        for seed in (seeds if seeds is not None else stage2_seeds(bench, n, instance)):
            row = dict(ctx["base"], method=name, kind="baseline", budget_tag="ffd_rd_corr", budget=budget, seed=seed,
                       threads=threads(), stage="s2", unit=uid, bench=bench, authors_count=np.nan, exact_norm_sq=norm,
                       config=pool.rev_config(name, n, budget))
            skip = pool.rev_skip_reason(name, n, budget)
            key = pool.oddshap_dedup_key(name, n, budget, seed)
            if skip:
                row.update(BLANK, status=skip)
            elif key is not None and key in odd_runs:
                first, res = odd_runs[key]
                row.update(res, config=pool.rev_config(name, n, budget), status=f"ok:same_run_as_{first}")
            else:
                res = baseline_call(ctx, name, budget, seed)
                if key is not None and res["status"] == "ok":
                    odd_runs[key] = (name, res)
                row.update(res)
            rows.append(row)
    for row in rows:                                  # one retry of failed calls
        if C.is_failed(row["status"]):
            res = baseline_call(ctx, row["method"], budget, int(row["seed"]))
            res["status"] += ":retried"
            row.update(res)
    for row in rows:
        row["sqrt_nmse"] = float(np.sqrt(row["nmse"])) if np.isfinite(row.get("nmse", np.nan)) else np.nan
    return rows


def run_stage2(u: dict) -> dict | None:
    budgets = budgets_for(u)
    if budgets is None:
        return None
    sha = check_frozen_library()
    from shared import pool

    out = dict(unit=u["id"], stage="s2", bench=u["bench"], dataset=u["dataset"], model=u["model"], n=u["n"],
               code_hash=code_hash(), vendor_sha256=sha, started=time.time(), rows=[], budgets=budgets,
               pool=[b for b, _ in pool.rev_baselines(u["n"])], kadd_validated=pool.kadd_validated())
    for i in u["instances"]:
        out["rows"] += stage2_game(u["bench"], u["dataset"], u["model"], i, budgets[i], u["id"])
    out["finished"] = time.time()
    out["maxrss_mb"] = __import__("common").maxrss_mb()
    return out


# =========================================================================== validation V1, V2
PAPER = {"wvg": dict(n=129, m=6, shrink_count=42_350, spline_count=64_223, sum_phi=10.31, pass_share=0.62),
         "airport": dict(n=257, m=6, count=195_289)}
REPS = 100


def run_paper_game(kind: str, reps: int = REPS) -> dict:
    import paper_games as PG

    game = PG.WVG.paper() if kind == "wvg" else PG.Airport.paper()
    n, m = game.n, PAPER[kind]["m"]
    t0 = time.perf_counter()
    exact = game.exact()
    exact_seconds = time.perf_counter() - t0
    if abs(exact.sum() - (game(np.ones((1, n), bool))[0] - game(np.zeros((1, n), bool))[0])) > 1e-9 * max(1, abs(exact.sum())):
        raise RuntimeError("exact values not efficient")
    reps_out = []
    for r in range(reps):
        res = alg2.ffd_rd_corr(game, n, perm_seed=r, ls_seeds=[r], m=m, small_variant=False)
        sr = res.seeds[0]
        d = sr.details[alg2.MAIN]
        est = sr.estimates[alg2.MAIN]
        rec = dict(rep=r, branch=d["branch"], authors_count=d["authors_count"], main_count=d["main_count"],
                   alg1_count=res.alg1.n_distinct, sum_phi_tilde=float(res.alg1.phi.sum()), r2=d["r2"],
                   p_slope=d["p_slope"], p_intercept=d["p_intercept"], fit=d["fit"],
                   loss_alg2=float(np.sum((est - exact) ** 2)),
                   loss_alg1=float(np.sum((res.alg1.phi - exact) ** 2)),
                   loss_shrink=float(np.sum((res.shrink - exact) ** 2)))
        for I in (3, 4):
            orders = alg2.latin_orders(n, I, np.random.default_rng([r, 10 + I]))
            rec[f"loss_ls{I}"] = float(np.sum((PG.ls_all_players(game, orders) - exact) ** 2))
        reps_out.append(rec)
    import pandas as pd

    d = pd.DataFrame(reps_out)
    shr, spl = d[d.branch == "shrink"], d[d.branch == "spline"]
    checks, reported = {}, {}
    P = PAPER[kind]
    if kind == "wvg":
        if len(shr):
            med = float(shr.authors_count.median())
            checks["count_shrink_within_1pct"] = dict(median=med, paper=P["shrink_count"],
                                                      passed=bool(abs(med / P["shrink_count"] - 1) <= 0.01))
        else:
            checks["count_shrink_within_1pct"] = dict(median=np.nan, paper=P["shrink_count"], passed=False,
                                                      note="no replication took the shrink branch")
        if len(spl) >= 5:
            med = float(spl.authors_count.median())
            checks["count_spline_within_1pct"] = dict(median=med, paper=P["spline_count"],
                                                      passed=bool(abs(med / P["spline_count"] - 1) <= 0.01))
        else:
            checks["count_spline_within_1pct"] = dict(n_spline=len(spl), passed=True,
                                                      note="fewer than 5 spline replications: not applicable")
        reported.update(share_shrink=len(shr) / reps, paper_share_shrink=P["pass_share"],
                        median_sum_phi_tilde=float(d.sum_phi_tilde.median()), paper_sum_phi=P["sum_phi"],
                        sum_phi_tilde_rep0=float(d.sum_phi_tilde.iloc[0]), median_r2=float(d.r2.median()),
                        shrink_median_loss_alg2=float(shr.loss_alg2.median()) if len(shr) else np.nan,
                        shrink_median_loss_ls3=float(shr.loss_ls3.median()) if len(shr) else np.nan,
                        spline_median_loss_alg2=float(spl.loss_alg2.median()) if len(spl) else np.nan,
                        spline_median_loss_ls4=float(spl.loss_ls4.median()) if len(spl) else np.nan)
        reported["alg2_below_ls_shrink"] = bool(reported["shrink_median_loss_alg2"] < reported["shrink_median_loss_ls3"]) if len(shr) else None
        reported["alg2_below_ls_spline"] = bool(reported["spline_median_loss_alg2"] < reported["spline_median_loss_ls4"]) if len(spl) else None
    else:
        med = float(d.authors_count.median())
        checks["count_within_1pct"] = dict(median=med, paper=P["count"], passed=bool(abs(med / P["count"] - 1) <= 0.01))
        checks["spline_in_95_of_100"] = dict(n_spline=len(spl), passed=bool(len(spl) >= 0.95 * reps))
        reported.update(median_loss_alg2=float(d.loss_alg2.median()), median_loss_ls3=float(d.loss_ls3.median()),
                        alg2_below_ls=bool(d.loss_alg2.median() < d.loss_ls3.median()))
    passed = all(c["passed"] for c in checks.values())
    return dict(game=kind, n=n, m=m, reps=reps, exact_seconds=exact_seconds, checks=checks, reported=reported,
                passed=passed, replications=reps_out)


def run_validation(u: dict) -> dict:
    sha = check_frozen_library()
    t0 = time.time()
    out = run_paper_game(u["game"])
    out.update(unit=u["id"], stage="v", code_hash=code_hash(), vendor_sha256=sha, started=t0, finished=time.time())
    return out


# =========================================================================== smoke
SMOKE_GAMES = [("e3", "bike_sharing", "mlp"), ("e2", "bike_sharing", "xgb6"), ("e2", "nhanesi", "xgb6")]
SMOKE_LARGE_NAMES = ["Permutation"]          # n = 79 stage-2 path (heavy rev-pool calls: shared/validate.py smoke)


def run_smoke() -> int:
    """Instance 30 only; numbers are not results and are not printed."""
    t0 = time.time()
    check_frozen_library()
    rows, details, report = [], [], []
    budgets = {}
    for bench, ds, m in SMOKE_GAMES:
        g = stage1_game(bench, ds, m, SMOKE_INSTANCE, f"smoke_s1__{bench}__{ds}__{m}", check_union=True)
        rows += g["rows"]
        details += g["details"]
        mains = [r for r in g["rows"] if r["method"] == alg2.MAIN]
        bad = [r["status"] for r in g["rows"] if not str(r["status"]).startswith("ok")]
        if bad:
            raise RuntimeError(f"smoke stage 1 {bench} {ds} {m}: statuses {bad}")
        budgets[(bench, ds, m)] = max(int(r["n_distinct"]) for r in mains)
        report.append(f"stage 1 {bench} {ds} {m} n={g['n']}: {len(g['rows'])} rows, checks {g['checks']}, "
                      f"{g['wall_seconds']:.1f} s")
    bench, ds, m = "e2", "bike_sharing", "xgb6"
    s2 = stage2_game(bench, ds, m, SMOKE_INSTANCE, budgets[(bench, ds, m)], "smoke_s2", seeds=[SMOKE_INSTANCE])
    rows += s2
    bad = [(r["method"], r["status"]) for r in s2 if not str(r["status"]).startswith(("ok", "skipped:equals"))]
    if bad:
        raise RuntimeError(f"smoke stage 2: {bad}")
    report.append(f"stage 2 {bench} {ds} {m}: {len(s2)} calls ({', '.join(r['method'] for r in s2)}), all ok")
    bench, ds, m = "e2", "nhanesi", "xgb6"
    t1 = time.time()
    s2l = stage2_game(bench, ds, m, SMOKE_INSTANCE, budgets[(bench, ds, m)], "smoke_s2_large",
                      names=SMOKE_LARGE_NAMES, seeds=[SMOKE_INSTANCE])
    rows += s2l
    bad = [(r["method"], r["status"]) for r in s2l if not str(r["status"]).startswith("ok")]
    if bad:
        raise RuntimeError(f"smoke stage 2 (n = 79): {bad}")
    report.append(f"stage 2 {bench} {ds} {m} at budget {budgets[(bench, ds, m)]}: {', '.join(r['method'] for r in s2l)} "
                  f"ok ({time.time() - t1:.1f} s)")
    cols = columns()
    missing = [c for c in cols if any(c not in r for r in rows)]
    if missing:
        raise RuntimeError(f"smoke rows lack columns {missing}")
    write_json_atomic(os.path.join(SMOKE_DIR, "smoke.json"), dict(rows=rows, details=details, report=report))
    for line in report:
        print(line)
    print(f"smoke ok in {time.time() - t0:.1f} s (numbers not reported; written to {rel(SMOKE_DIR)})")
    return 0


# =========================================================================== main
def manifest() -> None:
    for u in all_units():
        print(json.dumps(dict(unit=u["id"], mem_gb=u["mem_gb"], threads=1, est_seconds=u["est"], where=u["where"],
                              tier=tier_of(u), result=rel(result_path(u["id"])))))


def run_unit(uid: str) -> int:
    u = unit_by_id(uid)
    path = result_path(uid)
    if os.path.exists(path):
        print(f"{uid}: result exists, skipped")
        return 0
    if u["stage"] == "s1":
        out = run_stage1(u)
    elif u["stage"] == "v":
        out = run_validation(u)
    else:
        out = run_stage2(u)
        if out is None:
            print(f"{uid}: blocked (budgets missing in {rel(BUDGETS_FILE)})")
            return BLOCKED_EXIT
    write_json_atomic(path, out)
    print(f"{uid}: written {rel(path)}")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--list", action="store_true")
    g.add_argument("--manifest", action="store_true")
    g.add_argument("--unit")
    g.add_argument("--smoke", action="store_true")
    a = p.parse_args(argv)
    if a.list:
        for u in all_units():
            print(f"{u['id']}\t{u['where']}\tmem {u['mem_gb']} GB\test {u['est']:.0f} s")
        return 0
    if a.manifest:
        manifest()
        return 0
    if a.smoke:
        return run_smoke()
    return run_unit(a.unit)


if __name__ == "__main__":
    sys.exit(main())
