#!/usr/bin/env python
"""E2 "regime map": deterministic Shapley rules against sampling / regression baselines at equal
numbers of DISTINCT coalition evaluations, on local explanations of tree models.

One game = (dataset, model, explained instance).  For every game the driver runs the seven
rules of ``shapcub`` at their own evaluation counts, then every baseline at each of the budgets
defined by the rules that ran, and writes ONE checkpoint CSV (atomically).  Existing checkpoints
are skipped, so the run can be killed and restarted at any time.

    python e2_regime_map.py --smoke                       # 8 small games + summary, a few minutes
    python e2_regime_map.py --workers 7 --detach          # the full run (see run_e2.sh)
    python e2_regime_map.py --datasets communities_and_crime --models xgb6 --instances 1 \\
        --workers 1 --out results/e2/timing              # one n = 101 game, for timing
    python e2_regime_map.py --stop                        # stop the driver of --out and its workers

Outputs under ``--out`` (default ``results/e2``): ``games/<dataset>__<model>__i<k>.csv``,
``model_info.csv``, ``validation.json``, ``run_config.json``, ``driver.pid``, ``run.log`` (with
--detach) and ``DONE`` when every requested game has a checkpoint.  Models are trained once per
dataset and cached under ``results/e2/cache`` whatever ``--out`` is.

Robustness (unattended run):
* a dead worker (segfault, out-of-memory kill) does not end the run: the pool is rebuilt and the
  unfinished games are run again; a game that was in flight at two pool deaths is run alone at
  the end and quarantined if the pool dies again (then no DONE marker is written);
* SIGTERM / SIGINT to the driver kills its workers; a worker whose driver has disappeared stops
  before its next call and writes nothing;
* with --detach a small supervisor process restarts a driver that died from a signal;
* calls that timed out are run again at the end, one at a time (timeouts are load dependent);
* checkpoints are fsynced before the atomic rename, and are accepted on resume only if they
  have the expected header; the settings of the first start are stored in run_config.json and a
  resume with other settings or other code is refused.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DYLD_DIR = os.path.join(ROOT, ".venv", "lib", "python3.12", "site-packages", "sklearn", ".dylibs")
THREAD_VARS = ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")

# Single-core seconds of one game with 3 seeds, measured on this machine (see
# run_e2.sh).  Used only to weight the ETA, which is rescaled by the observed throughput.
EST_SECONDS = {
    "california_housing": 3, "bike_sharing": 6, "forest_fires": 6, "adult_census": 6,
    "real_estate": 7, "breast_cancer": 250, "nhanesi": 90, "communities_and_crime": 185,
}
LARGE_N = 30                 # games with n above this use --workers-large
MAX_POOL_RESTARTS = 20       # pool deaths tolerated per phase
MAX_DRIVER_RESTARTS = 5      # driver deaths tolerated by the supervisor (--detach)
WATCHDOG_SECONDS = 1800      # a game running longer than this is reported in the log
STOP_EXIT = 143              # exit code of a driver stopped by SIGTERM / SIGINT


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--datasets", default="all", help="comma-separated dataset names, or 'all'")
    p.add_argument("--models", default="all", help="comma-separated subset of xgb2,xgb3,xgb4,xgb6,rf, or 'all'")
    p.add_argument("--instances", type=int, default=30, help="explained rows per (dataset, model): the first K")
    p.add_argument("--workers", type=int, default=None, help="parallel games (default 7; 3 with --smoke)")
    p.add_argument("--workers-large", type=int, default=None,
                   help="parallel games when n > 30 (default: the same as --workers); these games need 2 to 4.5 GB each")
    p.add_argument("--threads", type=int, default=1, help="OMP / BLAS threads per worker")
    p.add_argument("--timeout", type=float, default=300.0, help="(soft) wall-clock seconds per method call")
    p.add_argument("--seeds", default=None,
                   help="seeds per instance of the stochastic baselines when n <= 30: 'K', or 'K,M' for K seeds when "
                        "n <= 15 and M when 15 < n <= 30 (default 3; 2,1 with --smoke); always 1 for n > 30")
    p.add_argument("--heavy-slots", type=int, default=2,
                   help="largest number of memory-heavy calls (OddSHAP with thousands of terms, about 4.5 GB) "
                        "running at the same time over all workers")
    p.add_argument("--ground-truth", choices=["paths", "treeshap"], default="paths",
                   help="reference Shapley values (see common.py; 'treeshap' is the less accurate one)")
    p.add_argument("--out", default=None, help="output directory (default results/e2, or results/e2/smoke)")
    p.add_argument("--smoke", action="store_true",
                   help="2 datasets (bike_sharing, breast_cancer) x 2 models (xgb3, rf) x 2 instances, "
                        "3 workers, then summarise; a previous results/e2/smoke is deleted first")
    p.add_argument("--summarize", action="store_true", help="run e2_summarize on the output when finished")
    p.add_argument("--detach", action="store_true",
                   help="start a new session (os.setsid), log to <out>/run.log, hold a caffeinate assertion; "
                        "a supervisor restarts the driver if it dies from a signal")
    p.add_argument("--stop", action="store_true", help="send SIGTERM to the driver recorded in <out>/driver.pid and exit")
    p.add_argument("--allow-config-change", action="store_true",
                   help="resume although run_config.json records other settings or another code version")
    return p.parse_args(argv)


def ensure_environment(threads: int) -> None:
    """xgboost needs DYLD_LIBRARY_PATH (stripped by SIP-protected launchers such as caffeinate):
    re-exec with it when it is missing.  Thread counts are fixed before numpy is imported."""
    for v in THREAD_VARS:
        os.environ[v] = str(threads)
    os.environ["PYTHONPATH"] = HERE + os.pathsep + os.environ.get("PYTHONPATH", "")
    if DYLD_DIR not in os.environ.get("DYLD_LIBRARY_PATH", "").split(os.pathsep):
        os.environ["DYLD_LIBRARY_PATH"] = DYLD_DIR + (
            os.pathsep + os.environ["DYLD_LIBRARY_PATH"] if os.environ.get("DYLD_LIBRARY_PATH") else "")
        if os.environ.get("E2_REEXEC") != "1":
            os.environ["E2_REEXEC"] = "1"
            os.execv(sys.executable, [sys.executable] + sys.argv)


def log(msg: str) -> None:
    print(f"[e2 {time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def hms(seconds: float) -> str:
    seconds = int(max(0, seconds))
    return f"{seconds // 3600}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"


def pid_alive(pid: int) -> bool:
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except (PermissionError, OSError):
        return True
    return True


def child_pids(pid: int) -> list[int]:
    try:
        out = subprocess.run(["/usr/bin/pgrep", "-P", str(pid)], capture_output=True, text=True, timeout=10).stdout
        return [int(x) for x in out.split()]
    except Exception:  # noqa: BLE001
        return []


def detach(log_path: str) -> None:
    """Leave the terminal: new session, output to a log file, own caffeinate assertion.

    Must run before any heavy import (it forks).  The calling process stays behind as a
    supervisor: it waits for the driver, so that a caffeinate wrapped around the launch command
    keeps its assertion for the whole run, kills whatever is left of the driver's process group
    when the driver has gone, and starts the driver again (at most ``MAX_DRIVER_RESTARTS``
    times) if it died from a signal.  A requested stop (exit code 143) is not restarted.
    """
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    print(f"[e2] detaching; log: {log_path}", flush=True)
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    restarts = 0
    while True:
        pid = os.fork()
        if pid == 0:
            break
        state = {"stop": False}

        def forward(signum, frame, pid=pid, state=state):       # stop the driver with the supervisor
            state["stop"] = True
            try:
                os.kill(pid, signal.SIGTERM)
            except OSError:
                pass

        signal.signal(signal.SIGTERM, forward)
        signal.signal(signal.SIGINT, forward)
        while True:
            try:
                _, status = os.waitpid(pid, 0)
                break
            except InterruptedError:
                continue
        code = os.waitstatus_to_exitcode(status)
        try:                                 # workers that outlived the driver (it led its group)
            os.killpg(pid, signal.SIGKILL)
        except OSError:
            pass
        if code >= 0 or state["stop"] or restarts >= MAX_DRIVER_RESTARTS:
            os._exit(code if code >= 0 else 128 - code)
        restarts += 1
        with open(log_path, "a") as fh:
            fh.write(f"[e2 {time.strftime('%Y-%m-%d %H:%M:%S')}] supervisor: the driver (pid {pid}) died from signal "
                     f"{-code}; restart {restarts}/{MAX_DRIVER_RESTARTS}\n")
        time.sleep(5)
    os.setsid()
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    fd = os.open(log_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    null = os.open(os.devnull, os.O_RDONLY)
    os.dup2(null, 0)
    os.dup2(fd, 1)
    os.dup2(fd, 2)
    try:  # dies with this process; changes no persistent power setting
        subprocess.Popen(["/usr/bin/caffeinate", "-is", "-w", str(os.getpid())],
                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError as e:
        print(f"[e2] WARNING: could not start caffeinate: {e}", flush=True)


# =========================================================================== checkpoints
def game_path(games_dir: str, dataset: str, model: str, instance: int) -> str:
    return os.path.join(games_dir, f"{dataset}__{model}__i{instance:03d}.csv")


def checkpoint_ok(path: str, columns: list[str]) -> bool:
    """A finished checkpoint: expected header, at least one row, complete last line."""
    try:
        with open(path, "rb") as fh:
            header = fh.readline().decode().rstrip("\r\n").split(",")
            if header != list(columns):
                return False
            if not fh.readline():
                return False
            fh.seek(-1, os.SEEK_END)
            return fh.read(1) == b"\n"
    except (OSError, UnicodeDecodeError):
        return False


def write_atomic(path: str, text: str) -> None:
    """Write to a temporary name, flush to disk, rename."""
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def started_path(path: str) -> str:
    return path[:-4] + ".started"


class DriverGone(BaseException):
    """The driver that dispatched this game no longer exists: stop without writing anything."""


def check_driver(driver_pid: int | None) -> None:
    if driver_pid and (os.getppid() == 1 or not pid_alive(driver_pid)):
        raise DriverGone()


# =========================================================================== one game
def build_context(dataset: str, model_kind: str, instance: int, gt: str) -> dict:
    import numpy as np

    import common as C

    game, x, bg, b = C.make_game(dataset, model_kind, instance)
    n = b["n"]
    exact, ts_diff = C.ground_truth(b["models"][model_kind], b["ensembles"][model_kind], x, bg, gt)
    v_empty, v_grand = (float(v) for v in game(np.array([np.zeros(n, bool), np.ones(n, bool)])))
    info = b["info"][model_kind]
    xf = np.asarray(x, dtype=np.float32)
    n_active = int((xf[None, :] != np.asarray(bg, dtype=np.float32)).any(0).sum())
    base = dict(dataset=dataset, n=n, model=model_kind, nominal_depth=C.NOMINAL_DEPTH[model_kind],
                realised_order=info["realised_order"], instance=instance, ground_truth=gt,
                treeshap_rel_diff=ts_diff, n_active=n_active, n_features_used=info["n_features_used"])
    norm = float(np.sum(exact ** 2))
    blank = dict(n_distinct=0, nmse=np.nan, sq_err=np.nan, exact_norm_sq=norm, small_norm=int(norm < C.SMALL_NORM),
                 max_abs_err=np.nan, efficiency_gap=np.nan, seconds=0.0, maxrss_mb=np.nan,
                 n_terms=np.nan, underdetermined=np.nan, n_zero=np.nan, warnings="")
    return dict(game=game, exact=exact, v_empty=v_empty, v_grand=v_grand, n=n, base=base, blank=blank)


def call_rule(ctx: dict, rule: str, instance: int, timeout: float) -> dict:
    import numpy as np

    import common as C

    res = C.run_call(C.build_rule(rule, ctx["n"], instance), ctx["game"], ctx["exact"], ctx["v_empty"],
                     ctx["v_grand"], timeout)
    res.update(n_terms=np.nan, underdetermined=np.nan)
    return res


def call_baseline(ctx: dict, name: str, budget: int, seed: int, timeout: float,
                  lock_dir: str | None, heavy_slots: int) -> tuple[dict, float]:
    """One baseline call (the estimator is constructed inside the timed, guarded call).  The
    time spent waiting for a heavy slot is returned separately and not charged to the method."""
    import numpy as np

    import common as C

    n = ctx["n"]
    fn = (lambda g: C.build_baseline(name, n, budget, seed)(g))
    waited = 0.0
    if C.estimated_bytes(name, n, budget) > C.HEAVY_BYTES:
        with C.HeavySlot(lock_dir, heavy_slots) as slot:       # bounds the total memory
            res = C.run_call(fn, ctx["game"], ctx["exact"], ctx["v_empty"], ctx["v_grand"], timeout)
        waited = slot.waited
    else:
        res = C.run_call(fn, ctx["game"], ctx["exact"], ctx["v_empty"], ctx["v_grand"], timeout)
    terms = C.baseline_terms(name, n, budget)
    res["n_terms"] = terms
    res["underdetermined"] = (int(res["n_distinct"] < terms)
                              if np.isfinite(terms) and res["status"].startswith("ok") else np.nan)
    return res, waited


def run_game(dataset: str, model_kind: str, instance: int, games_dir: str,
             timeout: float = 300.0, gt: str = "paths", n_seeds: int = 3,
             lock_dir: str | None = None, heavy_slots: int = 2, driver_pid: int | None = None) -> dict:
    """All methods on one game -> one checkpoint CSV.  Never raises: a failure is reported in the
    returned summary (and no checkpoint is written, so the game is retried)."""
    summary = dict(dataset=dataset, model=model_kind, instance=instance, ok=False, seconds=0.0)
    t0 = time.time()
    path = game_path(games_dir, dataset, model_kind, instance)
    marker = started_path(path)
    try:
        check_driver(driver_pid)
        import pandas as pd

        import common as C
        import shap  # noqa: F401  (imported here so that no timed call pays for an import)
        import shapcub  # noqa: F401
        import shapiq.approximator  # noqa: F401

        if checkpoint_ok(path, C.ROW_COLUMNS):
            summary.update(ok=True, skipped=True)
            return summary
        write_atomic(marker, json.dumps(dict(pid=os.getpid(), started=time.time())))
        if os.environ.get("E2_TEST_CRASH") == os.path.basename(path)[:-4]:      # fault injection (tests only)
            os.kill(os.getpid(), signal.SIGKILL)
        ctx = build_context(dataset, model_kind, instance, gt)
        n, base, blank = ctx["n"], ctx["base"], ctx["blank"]
        rows = []

        # ---- rules, each at its own number of distinct coalitions
        budgets: dict[int, list[str]] = {}
        for rule in C.RULES:
            check_driver(driver_pid)
            count = C.rule_count(rule, n, instance)
            row = dict(base, method=rule, kind=C.RULE_KIND[rule], config=f"shapcub {rule} seed={instance}",
                       budget_tag=rule, budget=count, seed=instance)
            reason = C.rule_skip_reason(count, n)
            if reason:
                row.update(blank, status=reason)
            else:
                res = call_rule(ctx, rule, instance, timeout)
                defines = rule in C.BUDGET_RULES or (n <= C.CHEAP_N and rule in C.CHEAP_BUDGET_RULES)
                if res["status"].startswith("ok"):
                    if defines:
                        budgets.setdefault(int(res["n_distinct"]), []).append(rule)
                    if res["n_distinct"] != count:
                        res["status"] += f":count_differs_from_theory({count})"
                elif defines:          # a failed rule still defines its budget (count from theory)
                    budgets.setdefault(int(count), []).append(rule)
                row.update(res)
            rows.append(row)

        # ---- baselines, at every budget defined by the rules
        timed_out: set[str] = set()
        heavy_wait = 0.0
        for budget in sorted(budgets):
            tag = "|".join(budgets[budget])
            odd_runs: dict[tuple[int, int], tuple[str, dict]] = {}
            for name in C.baselines_for(n):
                eta = C.oddshap_factor(name, n, budget) if name.startswith("OddSHAP") else None
                for seed in C.baseline_seeds(n, instance, n_seeds):
                    check_driver(driver_pid)
                    row = dict(base, method=name, kind="baseline", budget_tag=tag, budget=budget, seed=seed)
                    row["config"] = C.baseline_config(name, n, budget)
                    skip = C.baseline_skip_reason(name, n, budget)
                    if skip:
                        row.update(blank, status=skip)
                    elif name in timed_out:
                        row.update(blank, status="skipped:timeout_at_smaller_budget")
                    elif eta is not None and (eta, seed) in odd_runs:
                        # identical configuration and seed as an OddSHAP run just made at this budget
                        first, res = odd_runs[(eta, seed)]
                        row.update(res, status=f"ok:same_run_as_{first}")
                    else:
                        res, waited = call_baseline(ctx, name, budget, seed, timeout, lock_dir, heavy_slots)
                        heavy_wait += waited
                        if res["status"].startswith("timeout"):
                            timed_out.add(name)
                        if eta is not None and res["status"] == "ok":
                            odd_runs[(eta, seed)] = (name, res)
                        row.update(res)
                    rows.append(row)

        check_driver(driver_pid)
        df = pd.DataFrame(rows)[C.ROW_COLUMNS]
        write_atomic(path, df.to_csv(index=False))
        bad = df[df.status.map(C.is_failed)]
        summary.update(ok=True, n=n, rows=len(df), failed_calls=len(bad), maxrss_mb=C.maxrss_mb(), heavy_wait=heavy_wait,
                       timeouts=int(df.status.str.startswith(("timeout", "skipped:timeout")).sum()),
                       budgets=sorted(budgets), slowest=df.sort_values("seconds").iloc[-1][["method", "budget", "seconds"]].tolist())
    except KeyboardInterrupt:
        raise
    except DriverGone:
        summary.update(ok=False, error="driver gone")
        os._exit(0)                      # an orphan: leave at once, nothing to report to
    except BaseException as e:  # noqa: BLE001
        import traceback

        summary.update(ok=False, error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc()[-1500:])
    try:
        os.remove(marker)
    except OSError:
        pass
    summary["seconds"] = time.time() - t0
    return summary


def retry_game(dataset: str, model_kind: str, instance: int, games_dir: str, timeout: float,
               gt: str, lock_dir: str | None, heavy_slots: int, driver_pid: int | None = None) -> dict:
    """Run again the calls of a finished game that timed out (or were skipped after a timeout);
    used at the end of the run with one worker, when the machine is otherwise quiet.  Retried
    rows carry ':retried' in their status and are not retried a second time."""
    summary = dict(dataset=dataset, model=model_kind, instance=instance, ok=False, seconds=0.0, retry=True)
    t0 = time.time()
    try:
        check_driver(driver_pid)
        import pandas as pd

        import common as C
        import shap  # noqa: F401
        import shapcub  # noqa: F401
        import shapiq.approximator  # noqa: F401

        path = game_path(games_dir, dataset, model_kind, instance)
        df = pd.read_csv(path, keep_default_na=True)
        df["status"] = df["status"].astype(str)
        df["warnings"] = df["warnings"].astype(object).where(df["warnings"].notna(), "").astype(str)
        need = df[df.status.str.startswith(("timeout", "skipped:timeout")) & ~df.status.str.contains(":retried")]
        ctx = build_context(dataset, model_kind, instance, gt)
        recovered, again = 0, set()
        for idx, r in need.sort_values(["budget", "seed"]).iterrows():
            check_driver(driver_pid)
            if r.method in again:
                df.loc[idx, "status"] = "skipped:timeout_at_smaller_budget:retried"
                continue
            if r.kind == "baseline":
                res, _ = call_baseline(ctx, r.method, int(r.budget), int(r.seed), timeout, lock_dir, heavy_slots)
            else:
                res = call_rule(ctx, r.method, instance, timeout)
            if res["status"].startswith("timeout"):
                again.add(r.method)
            res["status"] = (res["status"] + ":retried_after_timeout" if res["status"].startswith("ok")
                             else res["status"] + ":retried")
            recovered += int(res["status"].startswith("ok"))
            for k, v in res.items():
                df.loc[idx, k] = v
        write_atomic(path, df[C.ROW_COLUMNS].to_csv(index=False))
        summary.update(ok=True, retried=len(need), recovered=recovered)
    except KeyboardInterrupt:
        raise
    except DriverGone:
        os._exit(0)
    except BaseException as e:  # noqa: BLE001
        import traceback

        summary.update(ok=False, error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc()[-1500:])
    summary["seconds"] = time.time() - t0
    return summary


def prepare(dataset: str) -> dict:
    """Train / cache the models of a dataset and validate its ground truth (cached as JSON)."""
    import common as C

    out = dict(dataset=dataset, ok=False)
    try:
        out["message"] = C.prepare_dataset(dataset)
        vpath = os.path.join(C.CACHE, f"validation_{dataset}.json")
        if os.path.exists(vpath):
            val = json.load(open(vpath))
        else:
            val = C.validate_dataset(dataset)
            write_atomic(vpath, json.dumps(val, indent=1))
        b = C.load_bundle(dataset)
        out.update(ok=True, validation=val, n=b["n"], n_explained=len(b["Xte"]),
                   info={k: dict(v) for k, v in b["info"].items()})
    except BaseException as e:  # noqa: BLE001
        import traceback

        out["message"] = f"FAILED {type(e).__name__}: {e}\n{traceback.format_exc()[-1500:]}"
    return out


# =========================================================================== driver
def code_hash() -> str:
    h = hashlib.sha1()
    for f in ("common.py", "e2_regime_map.py"):
        h.update(open(os.path.join(HERE, f), "rb").read())
    return h.hexdigest()[:16]


def kill_pool() -> None:
    try:
        from joblib.externals.loky import get_reusable_executor

        get_reusable_executor(kill_workers=True).shutdown(wait=True)
    except Exception as e:  # noqa: BLE001
        log(f"could not shut the worker pool down cleanly: {e!r}")


def stop_driver(out_dir: str) -> int:
    pid_file = os.path.join(out_dir, "driver.pid")
    try:
        pid = int(open(pid_file).read().split()[0])
    except (OSError, ValueError, IndexError):
        print(f"[e2] no driver recorded in {pid_file}")
        return 1
    if not pid_alive(pid):
        print(f"[e2] driver {pid} is not running")
        return 0
    os.kill(pid, signal.SIGTERM)
    for _ in range(100):
        if not pid_alive(pid):
            break
        time.sleep(0.1)
    print(f"[e2] sent SIGTERM to driver {pid}: {'stopped' if not pid_alive(pid) else 'still running'}")
    return 0


def main(argv=None) -> int:
    args = parse_args(argv)
    out_dir = os.path.abspath(args.out) if args.out else os.path.join(HERE, "results", "e2", *(["smoke"] if args.smoke else []))
    if args.stop:
        return stop_driver(out_dir)
    if args.smoke and not args.out and os.environ.get("E2_REEXEC") != "1" and os.path.isdir(out_dir):
        import shutil                         # the smoke test always starts from scratch

        shutil.rmtree(out_dir)
    ensure_environment(args.threads)          # may re-exec; before detaching
    if args.detach:
        detach(os.path.join(out_dir, "run.log"))
    sys.path.insert(0, HERE)
    os.makedirs(out_dir, exist_ok=True)
    import fcntl

    lock_fd = os.open(os.path.join(out_dir, "driver.lock"), os.O_CREAT | os.O_RDWR, 0o644)
    try:                                       # one driver per output directory
        fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print(f"[e2] another driver is already running on {out_dir}; not starting a second one", flush=True)
        return 2
    games_dir = os.path.join(out_dir, "games")
    os.makedirs(games_dir, exist_ok=True)
    driver_pid = os.getpid()
    write_atomic(os.path.join(out_dir, "driver.pid"), f"{driver_pid}\n")

    def clear_markers() -> list[str]:
        gone = []
        for f in os.listdir(games_dir):
            if f.endswith(".started"):
                gone.append(f[:-8])
                try:
                    os.remove(os.path.join(games_dir, f))
                except OSError:
                    pass
        return gone

    def on_stop(signum, frame):               # kill the workers with the driver
        try:
            log(f"signal {signum}: stopping, killing the workers (checkpoints are kept; restart to resume)")
        except Exception:  # noqa: BLE001
            pass
        for pid in child_pids(driver_pid):
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
        clear_markers()
        os._exit(STOP_EXIT)

    signal.signal(signal.SIGTERM, on_stop)
    signal.signal(signal.SIGINT, on_stop)

    import joblib
    import pandas as pd

    import common as C
    import e2_regime_map as worker_module  # importable by the workers (PYTHONPATH is set)

    workers = args.workers if args.workers else (3 if args.smoke else 7)
    workers_large = args.workers_large if args.workers_large else workers
    datasets = list(C.DATASETS) if args.datasets == "all" else [d.strip() for d in args.datasets.split(",") if d.strip()]
    models = list(C.MODELS) if args.models == "all" else [m.strip() for m in args.models.split(",") if m.strip()]
    instances = args.instances
    seeds = [int(k) for k in (args.seeds if args.seeds else ("2,1" if args.smoke else "3")).split(",")]
    seeds_small, seeds_mid = seeds[0], seeds[-1]
    if args.smoke:
        datasets = ["bike_sharing", "breast_cancer"] if args.datasets == "all" else datasets
        models = ["xgb3", "rf"] if args.models == "all" else models
        instances = 2 if args.instances == 30 else args.instances
    for d in datasets:
        if d not in C.DATASETS:
            raise SystemExit(f"unknown dataset {d!r}; choose from {list(C.DATASETS)}")
    for m in models:
        if m not in C.MODELS:
            raise SystemExit(f"unknown model {m!r}; choose from {C.MODELS}")
    datasets.sort(key=lambda d: C.DATASETS[d])
    n_seeds = lambda d: seeds_small if C.DATASETS[d] <= 15 else seeds_mid  # noqa: E731

    # ---- settings of the run: a resume with other settings would mix incomparable checkpoints
    config = dict(seeds_n_le_15=seeds_small, seeds_n_le_30=seeds_mid, ground_truth=args.ground_truth,
                  timeout=args.timeout, code=code_hash(), row_columns=C.ROW_COLUMNS)
    cpath = os.path.join(out_dir, "run_config.json")
    have = [f for f in os.listdir(games_dir) if f.endswith(".csv")]
    if os.path.exists(cpath) and have:
        old = json.load(open(cpath))
        diff = {k: (old.get(k), v) for k, v in config.items() if old.get(k) != v}
        if diff:
            msg = (f"{out_dir} holds {len(have)} checkpoints written with other settings "
                   f"(recorded, requested): { {k: v for k, v in diff.items() if k != 'row_columns'} }"
                   + ("; the row format differs" if "row_columns" in diff else ""))
            if not args.allow_config_change:
                log(f"REFUSING TO RESUME: {msg}. Use another --out, delete the checkpoints, or pass --allow-config-change.")
                return 3
            log(f"WARNING, resuming anyway (--allow-config-change): {msg}")
            config["previous"] = old.get("previous", []) + [{k: old.get(k) for k in config if k != "previous"}]
    write_atomic(cpath, json.dumps(dict(config, started=time.strftime("%Y-%m-%d %H:%M:%S")), indent=1))

    for f in os.listdir(games_dir):          # leftovers of a killed run (not of a live process)
        if ".tmp" in f:
            tail = f.rsplit(".tmp", 1)[1]
            if not (tail.isdigit() and pid_alive(int(tail))):
                os.remove(os.path.join(games_dir, f))
    clear_markers()                           # in-flight markers of a run that was killed

    t_start = time.time()
    log(f"pid {driver_pid} | out {out_dir} | datasets {datasets} | models {models} | instances {instances} "
        f"| seeds {seeds_small} (n<=15) / {seeds_mid} (n<=30) / 1 | workers {workers} (n<=30), {workers_large} (n>30) "
        f"x {args.threads} thread(s) | timeout {args.timeout:.0f}s | ground truth {args.ground_truth} | code {config['code']}")

    # ---- phase 0: models (trained once per dataset) and ground-truth validation
    try:
        preps = joblib.Parallel(n_jobs=min(workers_large, len(datasets)))(
            joblib.delayed(worker_module.prepare)(d) for d in datasets)
    except Exception as e:  # noqa: BLE001  (a worker died: once more, one at a time)
        log(f"preparation pool died ({e!r}); preparing the datasets one at a time")
        kill_pool()
        preps = joblib.Parallel(n_jobs=1)(joblib.delayed(worker_module.prepare)(d) for d in datasets)
    usable, info_rows, validation = [], [], {}
    for p in preps:
        d = p["dataset"]
        log(f"prepare {p['message']}")
        if not p["ok"]:
            log(f"DATASET FAILED, skipped: {d}")
            continue
        validation[d] = p["validation"]
        worst = max((v.get("treeshap_vs_reference", 0.0) for v in p["validation"]["models"].values()))
        log(f"validate {d}: {'PASSED' if p['validation']['passed'] else 'FAILED'} "
            f"(largest TreeSHAP-vs-reference distance over the 5 models: {worst:.1e})")
        if not p["validation"]["passed"]:
            log(f"GROUND TRUTH VALIDATION FAILED, dataset skipped: {d}")
            continue
        if p["n_explained"] < instances:
            log(f"WARNING {d}: only {p['n_explained']} explained rows available")
        usable.append((d, min(instances, p["n_explained"])))
        for m, inf in p["info"].items():
            info_rows.append(dict(dataset=d, n=p["n"], model=m, **inf))
    info_path = os.path.join(out_dir, "model_info.csv")
    info = pd.DataFrame(info_rows)
    if os.path.exists(info_path):             # keep the rows of datasets that are not part of this call
        try:
            prev = pd.read_csv(info_path)
            info = pd.concat([prev[~prev.dataset.isin(set(info.dataset))], info], ignore_index=True)
        except Exception:  # noqa: BLE001
            pass
    write_atomic(info_path, info.to_csv(index=False))
    vpath = os.path.join(out_dir, "validation.json")
    if os.path.exists(vpath):
        try:
            validation = {**json.load(open(vpath)), **validation}
        except Exception:  # noqa: BLE001
            pass
    write_atomic(vpath, json.dumps(validation, indent=1))
    all_ok = len(usable) == len(datasets)

    # ---- phase 1: games, small n first
    tasks = [(d, m, i) for d, k in usable for i in range(k) for m in models]
    tasks.sort(key=lambda t: (C.DATASETS[t[0]], t[2], C.MODELS.index(t[1])))
    name_of = lambda t: os.path.basename(game_path(games_dir, *t))  # noqa: E731

    def finished(t) -> bool:
        return checkpoint_ok(game_path(games_dir, *t), C.ROW_COLUMNS)

    for t in tasks:                           # unreadable checkpoints are set aside and run again
        path = game_path(games_dir, *t)
        if os.path.exists(path) and not finished(t):
            os.replace(path, f"{path}.corrupt{int(time.time())}")
            log(f"checkpoint {os.path.basename(path)} is not a complete file of the expected format: set aside, will be run again")

    done_marker = os.path.join(out_dir, "DONE")
    keep_done = False
    if os.path.exists(done_marker):           # keep a DONE that still covers everything requested here
        try:
            prev_done = json.load(open(done_marker))
            covered = set(prev_done.get("game_files", []))
            keep_done = ({name_of(t) for t in tasks} <= covered and all(
                checkpoint_ok(os.path.join(games_dir, f), C.ROW_COLUMNS) for f in covered))
        except Exception:  # noqa: BLE001
            keep_done = False
        if not keep_done:
            os.remove(done_marker)

    crash_path = os.path.join(out_dir, "crash_counts.json")
    try:
        crashes = json.load(open(crash_path))
    except Exception:  # noqa: BLE001
        crashes = {}
    quarantined: set[str] = set()
    failed_once: dict[str, str] = {}
    cost = lambda t: EST_SECONDS.get(t[0], 100) * (n_seeds(t[0]) + 1) / 4 if C.DATASETS[t[0]] <= 30 else EST_SECONDS.get(t[0], 100)  # noqa: E731
    todo0 = [t for t in tasks if not finished(t)]
    log(f"{len(tasks)} games requested, {len(tasks) - len(todo0)} already checkpointed, {len(todo0)} to run")
    lock_dir = os.path.join(out_dir, "locks")
    progress = dict(k=0, total=len(todo0), t0=time.time())

    def watchdog():                           # report games that run for a very long time
        reported = set()
        while True:
            time.sleep(60)
            try:
                for f in os.listdir(games_dir):
                    if f.endswith(".started") and f not in reported:
                        age = time.time() - os.path.getmtime(os.path.join(games_dir, f))
                        if age > WATCHDOG_SECONDS:
                            reported.add(f)
                            log(f"WATCHDOG: {f[:-8]} has been running for {age / 60:.0f} minutes")
            except OSError:
                pass

    threading.Thread(target=watchdog, daemon=True).start()

    def run_pool(todo, n_workers, later_cost_per_worker=0.0) -> bool:
        """Run ``todo`` on a pool; False when the pool died (the caller looks at what is left)."""
        total = sum(cost(t) for t in todo)
        done = 0.0
        t_pool = time.time()
        # at least 2 processes: with n_jobs=1 joblib would run the game inside the driver itself
        results = joblib.Parallel(n_jobs=max(2, n_workers), batch_size=1, pre_dispatch="2*n_jobs",
                                  return_as="generator_unordered")(
            joblib.delayed(worker_module.run_game)(d, m, i, games_dir, args.timeout, args.ground_truth, n_seeds(d),
                                                    lock_dir, args.heavy_slots, driver_pid)
            for d, m, i in todo)
        try:
            for s in results:
                progress["k"] += 1
                done += cost((s["dataset"],))
                elapsed = time.time() - t_pool
                rate = elapsed * n_workers / max(done, 1e-9)          # wall seconds x workers per unit of cost
                eta = (total - done) * rate / n_workers + later_cost_per_worker * rate
                head = f"game {progress['k']}/{progress['total']} {s['dataset']} {s['model']} i{s['instance']}"
                tail = f"elapsed {hms(time.time() - progress['t0'])} | ETA {hms(eta)}"
                if s["ok"] and not s.get("skipped"):
                    log(f"{head} n={s['n']} done in {s['seconds']:.1f}s | rows {s['rows']} | failed calls {s['failed_calls']} "
                        f"| budgets {s['budgets']} | slowest {s['slowest'][0]}@{s['slowest'][1]} {s['slowest'][2]:.1f}s "
                        f"| worker peak RSS {s['maxrss_mb']:.0f} MB | waited for a heavy slot {s['heavy_wait']:.0f}s | {tail}")
                elif s["ok"]:
                    log(f"{head} already checkpointed")
                else:
                    failed_once[name_of((s["dataset"], s["model"], s["instance"]))] = s.get("error", "")
                    log(f"{head} FAILED after {s['seconds']:.1f}s: {s.get('error')}\n{s.get('traceback', '')}")
        except Exception as e:  # noqa: BLE001  (TerminatedWorkerError, BrokenProcessPool, ...)
            log(f"WORKER POOL DIED: {type(e).__name__}: {str(e)[:300]}")
            kill_pool()
            in_flight = clear_markers()
            for g in in_flight:
                crashes[g] = crashes.get(g, 0) + 1
            write_atomic(crash_path, json.dumps(crashes, indent=1))
            log(f"games in flight when the pool died (crash counts): { {g: crashes[g] for g in in_flight} }; rebuilding the pool")
            return False
        return True

    def stem(t) -> str:
        return name_of(t)[:-4]

    phases = [("n <= 30", [t for t in tasks if C.DATASETS[t[0]] <= LARGE_N], workers),
              ("n > 30", [t for t in tasks if C.DATASETS[t[0]] > LARGE_N], workers_large)]
    for pi, (label, phase_tasks, n_workers) in enumerate(phases):
        later = sum(sum(cost(t) for t in pt if not finished(t)) / max(nw, 1) for _, pt, nw in phases[pi + 1:])
        for attempt in range(MAX_POOL_RESTARTS + 1):
            todo = [t for t in phase_tasks if not finished(t) and crashes.get(stem(t), 0) < 2
                    and name_of(t) not in failed_once]
            if not todo:
                break
            if attempt == MAX_POOL_RESTARTS:
                log(f"phase {label}: the pool died {MAX_POOL_RESTARTS} times; giving up on {len(todo)} games")
                break
            log(f"phase {label}: {len(todo)} games on {n_workers} workers" + (f" (pool restart {attempt})" if attempt else ""))
            if run_pool(todo, n_workers, later):
                break

    # ---- games that failed once, or were in flight at two pool deaths: alone, one at a time
    solo = [t for t in tasks if not finished(t)]
    if solo:
        log(f"{len(solo)} unfinished games are run again one at a time")
        progress["total"] += sum(name_of(t) in failed_once for t in solo)
        failed_once.clear()
        for t in solo:
            if not run_pool([t], 1):
                quarantined.add(name_of(t))
                log(f"QUARANTINED {name_of(t)}: the worker died again with the game running alone")

    # ---- calls that timed out: once more, one at a time
    def timeout_rows(t) -> int:
        try:
            st = pd.read_csv(game_path(games_dir, *t), usecols=["status"]).status.astype(str)
            return int((st.str.startswith(("timeout", "skipped:timeout")) & ~st.str.contains(":retried")).sum())
        except Exception:  # noqa: BLE001
            return 0

    retry = [t for t in tasks if finished(t) and timeout_rows(t)]
    if retry:
        log(f"{len(retry)} games have calls that timed out: running those calls again with one worker")
        for t in retry:
            try:
                s = joblib.Parallel(n_jobs=2)(joblib.delayed(worker_module.retry_game)(
                    *t, games_dir, args.timeout, args.ground_truth, lock_dir, args.heavy_slots, driver_pid))[0]
            except Exception as e:  # noqa: BLE001
                log(f"retry of {name_of(t)} died: {e!r}")
                kill_pool()
                continue
            if s["ok"]:
                log(f"retry {name_of(t)}: {s['recovered']}/{s['retried']} calls recovered in {s['seconds']:.0f}s")
            else:
                log(f"retry {name_of(t)} FAILED: {s.get('error')}")

    missing = [t for t in tasks if not finished(t)]
    log(f"finished: {len(tasks) - len(missing)}/{len(tasks)} checkpoints, {len(missing)} games without a checkpoint "
        f"({len(quarantined)} quarantined), wall time {hms(time.time() - t_start)}")
    for t in missing:
        log(f"  missing: {name_of(t)} {failed_once.get(name_of(t), '')}")
    complete = all_ok and not missing
    if complete and not keep_done:
        write_atomic(done_marker, json.dumps(dict(
            finished=time.strftime("%Y-%m-%d %H:%M:%S"), games=len(tasks), datasets=datasets, models=models,
            instances=instances, seeds_n_le_15=seeds_small, seeds_n_le_30=seeds_mid, wall_seconds=time.time() - t_start,
            ground_truth=args.ground_truth, code=config["code"], game_files=sorted(name_of(t) for t in tasks)), indent=1))
        log(f"DONE marker written: {done_marker}")
    elif complete:
        log(f"DONE marker kept (it covers these games and more): {done_marker}")
    else:
        log("NOT complete: no DONE marker (restart the same command to resume)")
    if args.smoke or args.summarize:
        try:
            import e2_summarize

            e2_summarize.summarize(out_dir)
        except Exception as e:  # noqa: BLE001
            import traceback

            log(f"summariser failed: {e!r}\n{traceback.format_exc()[-2000:]}")
    kill_pool()
    return 0 if complete else 1


if __name__ == "__main__":
    sys.exit(main())
