"""Item D0: tasks, unit registry, games, calls and rows.

Imported by run_units.py, collect.py, analyze.py and the tests.  Paths are relative to this file;
the harness (``experiments/common.py``, ``e2_regime_map.py``, ``e3_blackbox.py``), the frozen
library and ``experiments/rev/shared`` are imported read-only.  Nothing is written outside
``results/`` of this folder (the E3 coalition tables are read, never re-enumerated into the cache).
"""
from __future__ import annotations

import functools
import glob
import hashlib
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REV = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)
if REV not in sys.path:
    sys.path.insert(0, REV)
from shared import _paths  # noqa: E402  (experiments/ and experiments/vendor first on sys.path)

import numpy as np  # noqa: E402

import ks_stable as K  # noqa: E402

EXP = _paths.EXPERIMENTS
ROOT = _paths.ROOT
RESULTS = os.path.join(HERE, "results")
UNITS_DIR = os.path.join(RESULTS, "units")
LOGS_DIR = os.path.join(RESULTS, "logs")
SMOKE_DIR = os.path.join(RESULTS, "smoke")
INPUTS = os.path.join(HERE, "inputs")
TASKS_CSV = os.path.join(INPUTS, "tasks.csv")
TASKS_JSON = os.path.join(INPUTS, "tasks.json")
E2_ROWS = os.path.join(EXP, "results", "e2", "all_rows.csv")
E3_ROWS = os.path.join(EXP, "results", "e3", "all_rows.csv")

ITEM = "D0_kernelshap"
PART = "D0"
TIER = 2
INSTANCES = list(range(30))
SMOKE_INSTANCES = [30, 31]
TIMEOUT = 600.0                  # soft, per call (stored KernelSHAP calls take at most a few seconds)
NORM_TOL = 1e-9                  # rebuilt ||phi||^2 against the stored exact_norm_sq
GB = 2.0 ** 30

E2_DATASETS = {"california_housing": 8, "bike_sharing": 12, "forest_fires": 13, "adult_census": 14,
               "real_estate": 15, "breast_cancer": 30, "nhanesi": 79, "communities_and_crime": 101}
E3_DATASETS = {"bike_sharing": 12, "adult_census": 14, "real_estate": 15, "breast_cancer": 16}
E2_MODELS = ["xgb2", "xgb3", "xgb4", "xgb6", "rf"]
E3_MODELS = ["poly2", "poly3", "mlp", "knn", "svm"]

# Unit groups: (bench, unit suffix, [(dataset, model), ...]).  n >= 30 trees: one setting per unit;
# n <= 15 trees and E3: one data set per unit (n = 8 joined with n = 12, being under a minute alone).
def _groups() -> list[tuple[str, str, list[tuple[str, str]]]]:
    g = [("E2", "california_housing+bike_sharing",
          [(d, m) for d in ("california_housing", "bike_sharing") for m in E2_MODELS])]
    for d in ("forest_fires", "adult_census", "real_estate"):
        g.append(("E2", d, [(d, m) for m in E2_MODELS]))
    for d in ("breast_cancer", "nhanesi", "communities_and_crime"):
        for m in E2_MODELS:
            g.append(("E2", f"{d}__{m}", [(d, m)]))
    for d in E3_DATASETS:
        g.append(("E3", d, [(d, m) for m in E3_MODELS]))
    return g


# per-game overhead outside the calls (context build: bundle, game, reference, checks), laptop
# seconds, measured in the smoke run (results/smoke/timing.json) and rounded up
OVERHEAD_S = {("E2", 8): 1.0, ("E2", 12): 1.0, ("E2", 13): 1.0, ("E2", 14): 1.0, ("E2", 15): 1.0,
              ("E2", 30): 1.5, ("E2", 79): 3.0, ("E2", 101): 4.0,
              ("E3", 12): 0.5, ("E3", 14): 0.5, ("E3", 15): 0.5, ("E3", 16): 1.0}
CALL_FACTOR = 2.5                # two calls per stored one, plus margin for load
MEM_GB = {"E2_large": 3.0, "E2": 2.0, "E3": 2.0}

EXTRA_COLUMNS = ["part", "bench", "unit", "tier", "threads", "eval_seconds", "estimator_seconds", "sqrt_nmse",
                 "solver", "sample_sha1", "kadd2_same", "rel_to_plain", "exact_norm_check", "code_hash"]
KEY = ["bench", "dataset", "model", "instance", "budget", "budget_tag", "seed"]


# =========================================================================== schema
@functools.lru_cache(maxsize=1)
def e3_columns() -> list[str]:
    with open(E3_ROWS) as f:
        return f.readline().strip().split(",")


def row_columns() -> list[str]:
    return e3_columns() + EXTRA_COLUMNS


# =========================================================================== tasks
@functools.lru_cache(maxsize=1)
def tasks():
    """The task table (inputs/tasks.csv, made by prepare_inputs.py from the stored rows)."""
    import pandas as pd

    if not os.path.exists(TASKS_CSV):
        raise FileNotFoundError(f"{os.path.relpath(TASKS_CSV, ROOT)} missing: run prepare_inputs.py")
    return pd.read_csv(TASKS_CSV, keep_default_na=False)


def tasks_sha256() -> str:
    with open(TASKS_CSV, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def n_of(bench: str, dataset: str) -> int:
    return (E2_DATASETS if bench == "E2" else E3_DATASETS)[dataset]


# =========================================================================== units
def all_units() -> list[dict]:
    T = tasks()
    units = []
    for bench, suffix, games in _groups():
        sel = T[(T.bench == bench) & (T.dataset + "|" + T.model).isin([f"{d}|{m}" for d, m in games])]
        ns = sorted({n_of(bench, d) for d, _ in games})
        n_games = sel.groupby(["dataset", "model", "instance"]).ngroups
        over = sum(OVERHEAD_S[(bench, n_of(bench, d))] * sel[(sel.dataset == d) & (sel.model == m)].instance.nunique()
                   for d, m in games)
        est = CALL_FACTOR * float(sel.stored_seconds.sum()) + over + 20.0
        mem = MEM_GB["E2_large"] if bench == "E2" and max(ns) >= 79 else MEM_GB[bench]
        uid = f"d0__{bench.lower()}__{suffix}"
        units.append(dict(unit=uid, bench=bench, games=games, n=ns, n_games=int(n_games), n_tasks=int(len(sel)),
                          mem_gb=mem, threads=1, est_seconds=int(np.ceil(est)), where="cluster", tier=TIER,
                          result=os.path.relpath(result_path(uid), ROOT)))
    return units


def unit_by_id(uid: str) -> dict:
    for u in all_units():
        if u["unit"] == uid:
            return u
    raise KeyError(uid)


def unit_tasks(u: dict):
    T = tasks()
    keep = (T.bench == u["bench"]) & (T.dataset + "|" + T.model).isin([f"{d}|{m}" for d, m in u["games"]])
    return T[keep].sort_values(["dataset", "model", "instance", "budget", "seed", "budget_tag"])


def result_path(uid: str, out_dir: str | None = None) -> str:
    return os.path.join(out_dir or UNITS_DIR, f"{uid}.csv")


def manifest_line(u: dict) -> str:
    return json.dumps({k: u[k] for k in ("unit", "mem_gb", "threads", "est_seconds", "where", "tier", "result")})


def list_unit_files(units_dir: str | None = None) -> list[str]:
    return sorted(glob.glob(os.path.join(units_dir or UNITS_DIR, "*.csv")))


# =========================================================================== provenance
def code_hash() -> str:
    h = hashlib.sha256()
    for f in ("d0_lib.py", "ks_stable.py", "run_units.py"):
        with open(os.path.join(HERE, f), "rb") as fh:
            h.update(fh.read())
    return h.hexdigest()[:16]


def threads_used() -> int:
    for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        try:
            return int(os.environ[v])
        except (KeyError, ValueError):
            continue
    return 0


def write_atomic(path: str, text: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


# =========================================================================== games
class TimedGame:
    """Accumulates the seconds spent inside the game (cost record)."""

    def __init__(self, game) -> None:
        self.game = game
        self.n = self.n_players = game.n
        self.seconds = 0.0

    def __call__(self, coalitions):
        t0 = time.perf_counter()
        try:
            return self.game(coalitions)
        finally:
            self.seconds += time.perf_counter() - t0


def e2_context(dataset: str, model: str, instance: int) -> dict:
    import e2_regime_map as E2

    ctx = E2.build_context(dataset, model, instance, "paths")
    base = dict(ctx["base"])
    base["gt_rel_diff"] = base.pop("treeshap_rel_diff")
    ctx["base"] = base
    return ctx


def e3_table(dataset: str, model: str, instance: int):
    """The stored coalition table of an E3 game, probed against the model as E3 does (8 interior
    coalitions to 1e-12); read-only (never re-enumerated into the cache)."""
    import e3_blackbox as E3

    b = E3.load_bundle(dataset)
    n = b["n"]
    f = E3.output_fn(b["models"][model], model, b["task"])
    x, bg = E3.game_rows(dataset, instance)
    path = E3.table_path(dataset, model, instance)
    t = np.load(path)
    probe = E3.probe_masks(dataset, model, instance, n)
    fresh = E3.value_of(f, x, bg, E3.coalition_bits(probe, n))
    if not (t.shape == (1 << n,) and t.dtype == np.float64 and np.isfinite(t).all()
            and np.allclose(t[probe], fresh, rtol=1e-12, atol=1e-12 * max(1.0, np.abs(fresh).max()))):
        raise RuntimeError(f"stored E3 table {os.path.basename(path)} fails the model probe")
    return t, x, bg


def e3_enumerated_table(dataset: str, model: str, instance: int):
    """Smoke only (instances >= 30 have no stored table): enumerate in memory, write nothing."""
    import e3_blackbox as E3

    b = E3.load_bundle(dataset)
    f = E3.output_fn(b["models"][model], model, b["task"])
    x, bg = E3.game_rows(dataset, instance)
    return E3.enumerate_table(f, x, bg, E3.ENUM_ROWS[model]), x, bg


def e3_context(dataset: str, model: str, instance: int, enumerate_in_memory: bool = False) -> dict:
    """As ``e3_blackbox.build_context`` (enumeration reference, same base fields), from the stored
    table (or, for the smoke run, a table enumerated in memory)."""
    import common as C
    import e3_blackbox as E3

    b = E3.load_bundle(dataset)
    n = b["n"]
    t, x, bg = (e3_enumerated_table if enumerate_in_memory else e3_table)(dataset, model, instance)
    sp = E3.spectrum(t, n)
    rec = sp["record"]
    if not rec["gt_hard_ok"] or not rec["eff_hard_ok"]:
        raise ValueError("exact Shapley values of the table fail E3's checks")
    exact = sp["phi"]
    ob = E3.order_bound(model, n)
    base = dict(dataset=dataset, n=n, model=model, nominal_depth=ob, realised_order=ob, instance=instance,
                ground_truth="enumeration", gt_rel_diff=rec["gt_rel_diff"],
                n_active=int((x[None, :] != bg).any(0).sum()))
    norm = float(np.sum(exact ** 2))
    blank = dict(n_distinct=0, nmse=np.nan, sq_err=np.nan, exact_norm_sq=norm, small_norm=int(norm < C.SMALL_NORM),
                 max_abs_err=np.nan, efficiency_gap=np.nan, seconds=0.0, maxrss_mb=np.nan,
                 n_terms=np.nan, underdetermined=np.nan, n_zero=np.nan, warnings="")
    return dict(game=E3.LookupGame(t, n), exact=exact, v_empty=float(t[0]), v_grand=float(t[-1]), n=n, base=base,
                blank=blank)


def build_context(bench: str, dataset: str, model: str, instance: int, smoke: bool = False) -> dict:
    if bench == "E2":
        return e2_context(dataset, model, instance)
    return e3_context(dataset, model, instance, enumerate_in_memory=smoke)


# =========================================================================== calls and rows
def _row(ctx: dict, meta: dict, method: str, config: str, task, res: dict, game_s: float) -> dict:
    import common as C

    n = ctx["n"]
    row = dict(ctx["base"])
    row.update(ctx["blank"])
    row.update(res)
    terms = C.baseline_terms("KernelSHAP", n, int(task["budget"]))
    row.update(method=method, kind="baseline", config=config, budget_tag=task["budget_tag"],
               budget=int(task["budget"]), seed=int(task["seed"]), n_terms=terms,
               underdetermined=(int(res["n_distinct"] < terms) if str(res["status"]).startswith("ok") else np.nan),
               eval_seconds=game_s, estimator_seconds=float(res["seconds"]) - game_s,
               sqrt_nmse=float(np.sqrt(res["nmse"])) if np.isfinite(res.get("nmse", np.nan)) else np.nan)
    row.update(meta)
    return row


def run_task(ctx: dict, task, meta: dict, timeout: float = TIMEOUT, check_stored: bool = True) -> list[dict]:
    """The two rows of one task: fresh plain KernelSHAP and KernelSHAP-stable (same sample, checked
    by hash)."""
    import common as C

    n, budget, seed = ctx["n"], int(task["budget"]), int(task["seed"])
    norm_check = np.nan
    if check_stored and "stored_exact_norm_sq" in task and np.isfinite(float(task["stored_exact_norm_sq"])):
        sn = float(task["stored_exact_norm_sq"])
        norm_check = abs(float(np.sum(ctx["exact"] ** 2)) - sn) / max(abs(sn), 1e-300)
    out: dict = {}

    # plain (stored configuration)
    pinfo: dict = {}
    tg = TimedGame(ctx["game"])

    def plain_fn(g):
        out["plain"] = np.asarray(K.plain_estimate(g, n, budget, seed, pinfo), dtype=np.float64)
        return out["plain"]
    res_p = C.run_call(plain_fn, tg, ctx["exact"], ctx["v_empty"], ctx["v_grand"], timeout)
    warn_p = [res_p["warnings"]] if res_p["warnings"] else []
    if check_stored and "stored_n_distinct" in task and int(task["stored_n_distinct"]) != int(res_p["n_distinct"]):
        warn_p.append(f"n_distinct {res_p['n_distinct']} != stored {int(task['stored_n_distinct'])}")
    if norm_check > NORM_TOL:
        warn_p.append(f"exact_norm differs from stored by {norm_check:.2e}")
    res_p["warnings"] = " | ".join(warn_p)
    row_p = _row(ctx, meta, "KernelSHAP", C.baseline_config("KernelSHAP", n, budget), task, res_p, tg.seconds)
    row_p.update(solver="shapiq kernel_shap_iq_routine (np.linalg.solve on normal equations, weights 1e8)",
                 sample_sha1=pinfo.get("sample_sha1", ""), kadd2_same=np.nan, rel_to_plain=np.nan,
                 exact_norm_check=norm_check)

    # stable
    sinfo: dict = {}
    tg = TimedGame(ctx["game"])

    def stable_fn(g):
        return K.stable_estimate(g, n, budget, seed, sinfo)

    def stable_keep(g):
        out["stable"] = np.asarray(stable_fn(g), dtype=np.float64)
        return out["stable"]
    res_s = C.run_call(stable_keep, tg, ctx["exact"], ctx["v_empty"], ctx["v_grand"], timeout)
    warn_s = [res_s["warnings"]] if res_s["warnings"] else []
    if norm_check > NORM_TOL:
        warn_s.append(f"exact_norm differs from stored by {norm_check:.2e}")
    same2 = np.nan
    if "coalitions" in sinfo:
        same2 = K.kadd2_same(n, budget, seed, sinfo["coalitions"], sinfo["log_weights"])
    sha_s = sinfo.get("sample_sha1", "")
    if res_s["status"].startswith("ok") and sha_s != pinfo.get("sample_sha1"):
        res_s.update(status="error:sample_mismatch", nmse=np.nan, sq_err=np.nan, max_abs_err=np.nan,
                     efficiency_gap=np.nan)
    res_s["warnings"] = " | ".join(warn_s)
    row_s = _row(ctx, meta, K.NAME, K.CONFIG, task, res_s, tg.seconds)
    rel = (K._rel(out["stable"], out["plain"]) if "stable" in out and "plain" in out else np.nan)
    row_s.update(solver=sinfo.get("solver", ""), sample_sha1=sha_s, kadd2_same=same2, rel_to_plain=rel,
                 exact_norm_check=norm_check)
    return [row_p, row_s]


def write_rows(rows: list[dict], path: str) -> None:
    import pandas as pd

    df = pd.DataFrame(rows)
    for c in row_columns():
        if c not in df.columns:
            df[c] = np.nan
    write_atomic(path, df[row_columns()].to_csv(index=False))
