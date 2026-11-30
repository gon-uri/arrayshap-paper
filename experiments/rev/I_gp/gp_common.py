"""Item I (ShaplEIG on the E3 games): shared code of the units, the calibration and the checks.

Paths are resolved from this file's location only.  Importing this module sets one BLAS thread per
process (unless the caller set the variables) and puts the frozen library copy
``experiments/vendor`` first on ``sys.path``, then ``experiments`` (for ``common`` and
``e3_blackbox``).  Heavy imports (torch, shapiq's ShaplEIG) happen inside the functions.


"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import csv  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import socket  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(os.path.dirname(HERE))          # experiments/
ROOT = os.path.dirname(EXP)                            # project root
VENDOR = os.path.join(EXP, "vendor")
for _p in (EXP, VENDOR):                               # VENDOR ends up first
    if _p in sys.path:
        sys.path.remove(_p)
    sys.path.insert(0, _p)

GP_PYTHON = os.path.join(HERE, ".venv_gp", "bin", "python")
RESULTS = os.path.join(HERE, "results")
# REV_GP_UNITS_DIR: optional other folder for unit results (a separate laptop run,
# kept apart from results/units until it is complete)
UNITS_DIR = os.path.abspath(os.environ["REV_GP_UNITS_DIR"]) if os.environ.get("REV_GP_UNITS_DIR") \
    else os.path.join(RESULTS, "units")
# inputs of the units live outside results/ because cluster/sync_up.sh does not copy the items' results/
INPUTS_DIR = os.path.join(HERE, "inputs")
AUX_TABLES = os.path.join(INPUTS_DIR, "aux_tables")
E2_TABLES = os.path.join(INPUTS_DIR, "e2_tables")
PILOT_LAPTOP = os.path.join(RESULTS, "pilot_laptop")
DECISION_LAPTOP = os.path.join(PILOT_LAPTOP, "decision.json")
DECISION_CLUSTER = os.path.join(RESULTS, "pilot_cluster", "decision.json")
SMOKE_DIR = os.path.join(HERE, "smoke_out")
B_E2_TABLES = os.path.join(EXP, "rev", "B_spectrum", "results", "e2_tables")   # read-only reuse
E3_RESULTS = os.path.join(EXP, "results", "e3")
E2_RESULTS = os.path.join(EXP, "results", "e2")

# ----------------------------------------------------------------------------- settings
E3_DATASETS = {"bike_sharing": 12, "adult_census": 14, "real_estate": 15, "breast_cancer": 16}
E3_MODELS = ["poly2", "poly3", "mlp", "knn", "svm"]
E2_DATASETS = {"bike_sharing": 12, "forest_fires": 13, "adult_census": 14, "real_estate": 15}
E2_MODELS = ["xgb2", "xgb3", "xgb4", "xgb6", "rf"]
HEADLINE_MODELS = ["mlp", "knn", "svm"]
INSTANCES = list(range(30))
AUX_INSTANCE = 30                 # outside the 30 test instances
SEED_STRIDE = 1000                # seed = instance + 1000 j
N_SEEDS_MAX = 3
CAP_SOFT = 3600.0                 # seconds per call (soft alarm of common.run_call)
CAP_HARD = 3900.0                 # hard end of the unit process
MAX_CANDIDATES = 1024             # ShaplEIG default (kept)
LOW_BUDGET = 200                  # tier B: budgets <= this of a game share one unit
EXACT_TOL = 1e-12                 # shapley_direct(table) against the stored exact values (relative)
V1_TOL = 1e-4
V2_TOL = 1e-3
MEM_GB = 3.0                      # declared peak per unit (laptop calibration: peak RSS 0.9-2.1 GB)
SURROGATE_LOGGER = "shapiq.approximator.shapleig._surrogate"
METHOD = "ShaplEIG"

E3_COLUMNS = [
    "dataset", "n", "model", "nominal_depth", "realised_order", "instance", "method", "kind",
    "config", "budget_tag", "budget", "n_distinct", "seed", "nmse", "sq_err", "exact_norm_sq",
    "small_norm", "max_abs_err", "efficiency_gap", "seconds", "maxrss_mb", "status",
    "ground_truth", "gt_rel_diff", "n_active", "n_terms", "underdetermined", "n_zero", "warnings",
    "n_features_used",
]
EXTRA_COLUMNS = ["sqrt_nmse", "cpu_seconds", "seconds_eval", "seconds_overhead", "threads", "torch_threads", "gp_fit_failed",
                 "estimation_budget", "host", "unit", "tier", "seed_index", "source", "treeshap_rel_diff"]
ROW_COLUMNS = E3_COLUMNS + EXTRA_COLUMNS


def rel(path: str) -> str:
    """Path relative to the project root (for messages and stored records: no absolute paths)."""
    return os.path.relpath(path, ROOT)


# ----------------------------------------------------------------------------- environment
def have_gp_stack() -> bool:
    try:
        import botorch  # noqa: F401
        import gpytorch  # noqa: F401
        import linear_operator  # noqa: F401
        return True
    except Exception:  # noqa: BLE001
        return False


def ensure_gp_env(argv: list[str]) -> None:
    """Re-execute the calling script with the item's environment when the current interpreter has no
    botorch (the pool runner may start every unit with the shared environment)."""
    if have_gp_stack():
        return
    in_gp_env = os.path.realpath(sys.prefix) == os.path.realpath(os.path.join(HERE, ".venv_gp"))
    if os.path.exists(GP_PYTHON) and not in_gp_env:     # (venv interpreters are symlinks to one binary)
        os.execv(GP_PYTHON, [GP_PYTHON, *argv])
    raise SystemExit(f"botorch/gpytorch/linear_operator missing and no item environment at {rel(GP_PYTHON)}")


def set_torch_threads() -> int:
    import torch

    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:            # already set in this process
        pass
    return torch.get_num_threads()


def check_vendor() -> None:
    import e3_blackbox as E3
    import shapcub

    path = os.path.realpath(shapcub.__file__)
    if not path.startswith(os.path.realpath(VENDOR) + os.sep):
        raise RuntimeError(f"shapcub imported from {rel(path)}, not from the frozen copy")
    if E3.vendor_sha256() != E3.VENDOR_SHA256:
        raise RuntimeError("frozen shapcub copy has another content hash")


def versions() -> dict:
    import importlib.metadata as md
    import platform

    out = {"python": platform.python_version()}
    for p in ("numpy", "scipy", "shapiq", "torch", "botorch", "gpytorch", "linear-operator"):
        try:
            out[p] = md.version(p)
        except md.PackageNotFoundError:
            out[p] = ""
    return out


def config_string() -> str:
    v = versions()
    return (f"shapiq {v['shapiq']} ShaplEIG defaults (init=n+1; max_candidates={MAX_CANDIDATES}; "
            f"refit=every_iteration; warmstart=False); botorch {v['botorch']} gpytorch {v['gpytorch']} "
            f"linear_operator {v['linear-operator']} torch {v['torch']} python {v['python']}")


# ----------------------------------------------------------------------------- games
def subgame_table(table, n_from: int, n_to: int):
    """Table of the sub-game on players 0..n_to-1 with the others always absent: t[m] for m < 2^n_to."""
    import numpy as np

    if len(table) != 1 << n_from or n_to > n_from:
        raise ValueError("bad sub-game request")
    return np.ascontiguousarray(table[: 1 << n_to])


def permuted_table(table, n: int, perm):
    """Table of the game w(S) = v(perm^-1 S): player i of w is player perm[i] of v.
    Then phi_w[i] = phi_v[perm[i]]."""
    import numpy as np

    perm = np.asarray(perm)
    m = np.arange(1 << n, dtype=np.int64)
    src = np.zeros_like(m)
    for i in range(n):
        src |= ((m >> i) & 1) << int(perm[i])
    return np.ascontiguousarray(table[src])


class TimedGame:
    """A table game that measures the seconds spent inside its calls and the moment at which each
    batch of coalitions was asked for (progress record of the BED loop)."""

    def __init__(self, game) -> None:
        self.game = game
        self.n = self.n_players = game.n
        self.seconds = 0.0
        self.rows = 0
        self.t0 = time.perf_counter()
        self.c0 = time.process_time()
        self.trace: list[tuple[int, float, float]] = []   # (rows asked so far, wall s since t0, cpu s since c0)

    def __call__(self, coalitions):
        t = time.perf_counter()
        out = self.game(coalitions)
        self.seconds += time.perf_counter() - t
        import numpy as np

        self.rows += int(np.atleast_2d(coalitions).shape[0])
        self.trace.append((self.rows, time.perf_counter() - self.t0, time.process_time() - self.c0))
        return out


class FitFailureCounter(logging.Handler):
    """Counts the GP-fit failures that shapiq's surrogate logs instead of raising."""

    def __init__(self) -> None:
        super().__init__(level=logging.ERROR)
        self.count = 0

    def emit(self, record) -> None:  # noqa: D401
        self.count += 1


def shapleig_fn(n: int, budget: int, seed: int, info: dict):
    """callable(counted_game) -> Shapley estimate (player order).  ShaplEIG is constructed inside the
    call, so that construction is timed, as for the E3 baselines.  All defaults are kept; only the
    progress bar is switched off."""
    import numpy as np

    def fn(game):
        from shapiq.approximator import ShaplEIG

        approx = ShaplEIG(n, random_state=seed, show_progress=False)
        info["defaults"] = dict(initial_design_size=approx.initial_design_size, max_candidates=approx.max_candidates,
                                refit=approx.refit, warmstart=approx.warmstart)
        iv = approx.approximate(budget, game)
        info["estimation_budget"] = int(iv.estimation_budget)
        return np.array([iv[(i,)] for i in range(n)], dtype=np.float64)

    return fn


def run_shapleig(table, n: int, exact, budget: int, seed: int, timeout: float = CAP_SOFT,
                 timing_only: bool = False) -> tuple[dict, dict]:
    """One ShaplEIG call through ``common.run_call`` (distinct-coalition charging).  Returns (fields of
    the row, extra info incl. the progress trace and the estimate).  With ``timing_only`` the exact
    values are not used: zeros are passed and every error field is blanked."""
    import numpy as np

    import common as C
    import e3_blackbox as E3

    torch_threads = set_torch_threads()
    lg = logging.getLogger(SURROGATE_LOGGER)
    counter = FitFailureCounter()
    lg.addHandler(counter)
    info: dict = {}
    timed = TimedGame(E3.LookupGame(table, n))
    est_holder: dict = {}
    inner = shapleig_fn(n, budget, seed, info)

    def fn(counted):
        timed.t0, timed.c0 = time.perf_counter(), time.process_time()
        est = inner(counted)
        est_holder["est"] = est
        return est

    ex = np.zeros(n) if timing_only else np.asarray(exact, dtype=np.float64)
    try:
        out = C.run_call(fn, timed, ex, float(table[0]), float(table[-1]), timeout=timeout)
    finally:
        lg.removeHandler(counter)
    out["cpu_seconds"] = time.process_time() - timed.c0
    out["seconds_eval"] = timed.seconds
    out["seconds_overhead"] = out["seconds"] - timed.seconds
    out["threads"] = 1
    out["torch_threads"] = torch_threads
    out["gp_fit_failed"] = counter.count
    out["estimation_budget"] = info.get("estimation_budget", np.nan)
    if counter.count:
        w = out.get("warnings", "") or ""
        out["warnings"] = (w + (" | " if w else "") + f"gp_fit_failed={counter.count}")[:300]
    if timing_only:
        for k in ("nmse", "sq_err", "max_abs_err", "efficiency_gap", "n_zero", "exact_norm_sq", "small_norm"):
            out[k] = np.nan
        if str(out["status"]).startswith("ok"):
            out["status"] = "ok:timing_only"
    elif str(out["status"]) == "ok" and out["n_distinct"] < budget:
        out["status"] = f"ok:under_budget({out['n_distinct']})"
    out["sqrt_nmse"] = float(np.sqrt(out["nmse"])) if np.isfinite(out.get("nmse", np.nan)) else np.nan
    extra = dict(trace=timed.trace, defaults=info.get("defaults"), estimate=est_holder.get("est"))
    return out, extra


def exact_check(table, n: int, phi_stored) -> tuple:
    """(exact values from the table, relative difference to the stored ones)."""
    import numpy as np

    import e3_blackbox as E3

    phi = E3.shapley_direct(table, n)
    ref = np.asarray(phi_stored, dtype=np.float64)
    d = float(np.linalg.norm(phi - ref) / max(np.linalg.norm(ref), 1e-300))
    return phi, d


def nmse_of(est, exact) -> float:
    import numpy as np

    return float(np.sum((np.asarray(est) - exact) ** 2) / np.sum(exact ** 2))


# ----------------------------------------------------------------------------- inputs
def read_csv_dicts(path: str) -> list[dict]:
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


_INPUT_CACHE: dict = {}


def game_inputs(src: str) -> dict:
    """{(dataset, model, instance): row of inputs/<src>_games.csv}."""
    if src not in _INPUT_CACHE:
        path = os.path.join(INPUTS_DIR, f"{src}_games.csv")
        if not os.path.exists(path):
            raise FileNotFoundError(f"{rel(path)} missing: run prepare_inputs.py first")
        _INPUT_CACHE[src] = {(r["dataset"], r["model"], int(r["instance"])): r for r in read_csv_dicts(path)}
    return _INPUT_CACHE[src]


def parse_budgets(s: str) -> list[tuple[int, str]]:
    """'34:hermite(1,1);80:grid:5n' -> [(34, 'hermite(1,1)'), (80, 'grid:5n')]."""
    out = []
    for part in s.split(";"):
        if part:
            b, tag = part.split(":", 1)
            out.append((int(b), tag))
    return out


def budgets_for(src: str, dataset: str, model: str, instance: int) -> list[tuple[int, str]]:
    return parse_budgets(game_inputs(src)[(dataset, model, instance)]["budgets"])


def hybrid_budget(src: str, dataset: str, model: str, instance: int) -> tuple[int, str]:
    hits = [(b, t) for b, t in budgets_for(src, dataset, model, instance) if "hybrid" in t.split("|")]
    if len(hits) != 1:
        raise ValueError(f"no unique hybrid budget for {dataset} {model} {instance}: {hits}")
    return hits[0]


def tier_b_budgets(src: str, dataset: str, model: str, instance: int, n: int) -> list[tuple[int, str]]:
    """Every stored budget except the hybrid's, up to 1024 + n + 1."""
    return [(b, t) for b, t in budgets_for(src, dataset, model, instance)
            if "hybrid" not in t.split("|") and b <= MAX_CANDIDATES + n + 1]


def stored_phi(src: str, dataset: str, model: str, instance: int, n: int):
    import numpy as np

    r = game_inputs(src)[(dataset, model, instance)]
    return np.array([float(r[f"phi_{i}"]) for i in range(n)])


def base_fields(src: str, dataset: str, model: str, instance: int) -> dict:
    r = game_inputs(src)[(dataset, model, instance)]
    out = dict(dataset=dataset, n=int(r["n"]), model=model, nominal_depth=r["nominal_depth"],
               realised_order=r["realised_order"], instance=instance, ground_truth="enumeration",
               gt_rel_diff=r.get("gt_rel_diff", ""), n_active=r.get("n_active", ""),
               treeshap_rel_diff=r.get("treeshap_rel_diff", ""), n_features_used=r.get("n_features_used", ""))
    return out


def e3_table(dataset: str, model: str, instance: int):
    """Saved E3 table (read only; the E3 cache is never written here)."""
    import numpy as np

    import e3_blackbox as E3

    path = E3.table_path(dataset, model, instance)
    if not os.path.exists(path):
        raise FileNotFoundError(f"saved E3 table {rel(path)} missing")
    t = np.load(path)
    n = E3_DATASETS[dataset]
    if t.shape != (1 << n,) or t.dtype != np.float64 or not np.isfinite(t).all():
        raise ValueError(f"saved E3 table {rel(path)} has the wrong shape, type or non-finite values")
    return t


def aux_table(dataset: str, model: str, instance: int = AUX_INSTANCE):
    """E3 table of an instance outside the test instances, built by this item (inputs/aux_tables/)
    with the E3 functions; cached there."""
    import numpy as np

    import e3_blackbox as E3

    if instance < len(INSTANCES):
        raise ValueError("aux tables are only for instances outside the 30 test instances")
    path = os.path.join(AUX_TABLES, E3.stem(dataset, model, instance) + ".npy")
    n = E3_DATASETS[dataset]
    if os.path.exists(path):
        t = np.load(path)
        if t.shape == (1 << n,) and np.isfinite(t).all():
            return t
    b = E3.load_bundle(dataset)
    f = E3.output_fn(b["models"][model], model, b["task"])
    x, bg = E3.game_rows(dataset, instance)
    t = E3.enumerate_table(f, x, bg, E3.ENUM_ROWS[model])
    if not np.isfinite(t).all():
        raise ValueError("non-finite aux table")
    save_npy_atomic(path, t)
    return t


# ----------------------------------------------------------------------------- files
def write_atomic(path: str, data: bytes) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = os.path.join(os.path.dirname(path), f".{os.path.basename(path)}.tmp{os.getpid()}")
    with open(tmp, "wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def save_npy_atomic(path: str, arr) -> None:
    import numpy as np

    buf = io.BytesIO()
    np.save(buf, arr)
    write_atomic(path, buf.getvalue())


def rows_to_csv(rows: list[dict]) -> bytes:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=ROW_COLUMNS, extrasaction="ignore", lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow({k: ("" if v is None else v) for k, v in r.items()})
    return buf.getvalue().encode()


def write_rows_atomic(path: str, rows: list[dict]) -> None:
    write_atomic(path, rows_to_csv(rows))


def write_json_atomic(path: str, obj) -> None:
    write_atomic(path, (json.dumps(obj, indent=1, default=_json_default) + "\n").encode())


def _json_default(o):
    import numpy as np

    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return str(o)


def host() -> str:
    """Host label stored in the rows: the node name inside a Slurm job, otherwise a generic label (the
    laptop's host name would carry a personal name)."""
    import platform

    if os.environ.get("SLURM_JOB_ID"):
        return socket.gethostname().split(".")[0]
    return f"laptop-{platform.system().lower()}-{platform.machine()}"


# ----------------------------------------------------------------------------- calibration rule
def time_exponent(ratio_h32: float | None, b_h32: float = 834.0, b_hyb: float = 528.0) -> float:
    """k of the time model T(B) = T(B_hyb) (B / B_hyb)^k: from the measured T(H(3,2)) / T(hybrid) at
    n = 16, or 4 if not measured."""
    import math

    if ratio_h32 is None or not (ratio_h32 > 0) or not math.isfinite(ratio_h32):
        return 4.0
    return math.log(ratio_h32) / math.log(b_h32 / b_hyb)


def pilot_decision(T: dict[int, float], cap: float = CAP_SOFT) -> dict:
    """The calibration rule for tier A.
    T: seconds per call at the hybrid budget, by n (12, 14, 15, 16)."""
    import math

    affordable = {n: bool(t <= cap) for n, t in T.items()}
    Tbar = sum(T.values()) / len(T)
    ch3 = 1800 * Tbar * 1.3 / 3600.0
    ch1 = 600 * Tbar * 1.3 / 3600.0
    if ch3 <= 800:
        seeds, instances, rule = 3, 30, "3 seeds on all 30 instances (1800 * Tbar * 1.3 <= 800 core-hours)"
    elif ch1 <= 800:
        seeds, instances, rule = 1, 30, "1 seed (seed = instance) on all 30 instances (600 * Tbar * 1.3 <= 800)"
    else:
        seeds, instances, rule = 1, 10, "1 seed on instances 0-9 of every setting"
    n_calls = sum(5 * instances * seeds for n in T if affordable[n])
    core_hours = sum(5 * instances * seeds * T[n] for n in T if affordable[n]) / 3600.0
    return dict(T=T, Tbar=Tbar, projected_core_hours_3_seeds=ch3, projected_core_hours_1_seed=ch1,
                seeds=seeds, instances=instances, rule=rule, affordable_n=affordable,
                tier_a_calls=n_calls, tier_a_core_hours=core_hours,
                tier_a_core_hours_with_margin=1.3 * core_hours if math.isfinite(core_hours) else core_hours)
