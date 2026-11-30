"""K2 (cost in practice): one call per fresh process, timing and memory measured separately.

Parent side: ``k2_unit_methods`` lists the calls of a unit, ``run_k2_unit`` runs each call as
child processes (``python k2.py --child SPEC --mode time|mem|pyheap``), collects their rows.
Child side: imports, loads the model, builds the game, warms up, then
  time    5 repetitions, each with a new, empty CountedGame (rep 0 is discarded in the tables)
  mem     one call; peak resident memory of the child during the call minus the RSS before it
  pyheap  one call under tracemalloc ("Python-heap peak" only)
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import numpy as np  # noqa: E402

import klib as K  # noqa: E402
from klib import C  # noqa: E402

K2_SETTINGS = [(ds, m) for ds in K.SVM_DATASETS for m in ("svm", "xgb6", "rf")]
K2_INSTANCES = [0, 1, 2]
K2_TAGS = ["rules", "hybrid", "hermite(2,2)"]
TIME_REPS = 5
BASELINES = ["KernelSHAP", "LeverageSHAP", "kADDSHAP-2-unpaired", "OddSHAP", "OddSHAP-eta5", "RegressionMSR",
             "Permutation", "PermutationAntithetic", "SVARM"]
BATCH_SIZES = (1, 10, 100, 2000, 20000)
DUMMY_MB = 100


# =========================================================================== the calls of a unit
def k2_unit_methods(dataset: str, model: str, inst: int, tag: str) -> list[dict]:
    """Call specs (dicts) of one K2 unit; a spec with ``skip`` is recorded, not run."""
    n = K.SVM_DATASETS.get(dataset) or C.DATASETS[dataset]
    base = dict(dataset=dataset, model=model, instance=inst, n=n, tag=tag, eval="tree" if model != "svm" else "blackbox")
    out = []
    if tag == "rules":
        rules = list(C.BUDGET_RULES) + (list(C.CHEAP_BUDGET_RULES) if n <= C.CHEAP_N else [])
        for r in rules:
            cnt = C.rule_count(r, n, inst)
            out.append(dict(base, method=r, kind=C.RULE_KIND[r], budget=cnt, skip=C.rule_skip_reason(cnt, n)))
        if model == "svm":
            out.append(dict(base, method="hybrid", kind="rule", budget=C.rule_count("hybrid", n, inst), skip="",
                            eval="structure"))
            out.append(dict(base, method="svm_closed_form", kind="exact", budget=0, skip=""))
            if n == 101 and inst == 0:
                out.append(dict(base, method="batch_study", kind="diagnostic", budget=0, skip=""))
        else:
            out.append(dict(base, method="path_exact", kind="exact", budget=0, skip=""))
            out.append(dict(base, method="treeshap_interventional", kind="exact", budget=0, skip=""))
        return out
    budget = C.rule_count("hybrid" if tag == "hybrid" else "hermite(2,2)", n, inst)
    names = list(BASELINES) + ["kADDSHAP-3", "PolySHAP-3"]
    from shared import pool

    for b in names:
        skip = ""
        if n > C.CHEAP_N and b == "PolySHAP-3":
            skip = "skipped:infeasible_as_shipped"
        elif n > C.CHEAP_N and b == "kADDSHAP-3" and not pool.kadd_validated():
            skip = "skipped:kadd_solver_not_validated"
        else:
            skip = C.baseline_skip_reason(b, n, budget)
        out.append(dict(base, method=b, kind="baseline", budget=budget, skip=skip))
    return out


# =========================================================================== child: setting
def load_setting(spec: dict):
    """(game, exact, n, extras) of a K2 spec.  Uses the paper's 20 background rows."""
    ds, model, inst = spec["dataset"], spec["model"], int(spec["instance"])
    if spec.get("toy"):                      # smoke/tests only: the toy SVM backend
        import svm_source as S
        from toy_svm import ToyBackend

        S.set_backend(ToyBackend(seed=int(spec.get("toy_seed", 0))))
    if model == "svm":
        import e3_blackbox as E3
        import svm_source as S

        be = S.get_backend()
        d = be.load(ds)
        if d["model"] is None and spec.get("eval") != "structure":
            raise RuntimeError("item C's sklearn model file (inputs/laptop/svm_<dataset>.joblib) is missing")
        Xtr = np.asarray(d["Xtr"], dtype=np.float64)
        x = np.asarray(d["Xte"][inst], dtype=np.float64)
        bg = Xtr[K.paper_bg_index(ds, inst, len(Xtr))]
        f = E3.output_fn(d["model"], "svm", d["task"])
        exact = be.exact(d["params"], x, bg)
        if spec.get("eval") == "structure":
            game = be.value(d["params"], x, bg)
            if not hasattr(game, "n"):
                game = _with_n(game, len(x))
        else:
            game = K.BlackBoxGame(f, x, bg)
        return game, exact, len(x), dict(f=f, x=x, bg=bg, backend=be, params=d["params"])
    game, x, bg, b = C.make_game(ds, model, inst)
    ens = b["ensembles"][model]
    exact = C.path_exact(ens, x, bg)
    return game, exact, game.n, dict(x=x, bg=bg, ens=ens, sk=b["models"][model])


class _with_n:
    def __init__(self, g, n):
        self.g, self.n, self.n_players = g, n, n

    def __call__(self, c):
        return self.g(c)


def method_fn(spec: dict, n: int, extras: dict):
    m, kind, budget, inst = spec["method"], spec["kind"], int(spec["budget"]), int(spec["instance"])
    if m == "dummy100":
        def dummy(_g):
            a = np.ones(DUMMY_MB * 2 ** 20 // 8)
            a[::512] = 2.0
            s = float(a.sum())
            del a
            return np.zeros(n) + 0.0 * s
        return dummy
    if kind in ("rule", "published"):
        return K.rule_fn(m, n, inst)
    if kind == "baseline":
        return K.baseline_fn(m, n, budget, inst)
    if m == "path_exact":
        return lambda _g: C.path_exact(extras["ens"], extras["x"], extras["bg"])
    if m == "treeshap_interventional":
        return lambda _g: C.tree_exact(extras["sk"], extras["x"], extras["bg"])
    if m == "svm_closed_form":
        return lambda _g: extras["backend"].exact(extras["params"], extras["x"], extras["bg"])
    raise ValueError(m)


def warm_up(game, n: int) -> None:
    rng = np.random.default_rng(12345)
    game(rng.random((16, n)) < 0.5)
    import shapcub  # noqa: F401
    from shapiq import approximator  # noqa: F401
    # import the estimators' own dependencies here, so that loading their
    # shared libraries (LightGBM + libomp for OddSHAP, xgboost for RegressionMSR, scipy/sklearn
    # solvers) is part of the setup and not of the measured call ("after imports")
    for mod in ("scipy.linalg", "scipy.optimize", "scipy.special", "sklearn.linear_model", "sklearn.tree",
                "lightgbm", "xgboost"):
        try:
            __import__(mod)
        except Exception:  # noqa: BLE001
            pass


# =========================================================================== child: memory
def rss_mb() -> float:
    import psutil

    return psutil.Process().memory_info().rss / 2 ** 20


def _vmhwm_mb() -> float:
    with open("/proc/self/status") as fh:
        for line in fh:
            if line.startswith("VmHWM:"):
                return float(line.split()[1]) / 1024.0
    raise OSError("VmHWM not found")


class PeakRss:
    """Peak RSS of this process during a block, minus the RSS just before it."""

    def __enter__(self):
        self.before = rss_mb()
        self.method = ""
        self._stop = threading.Event()
        if sys.platform.startswith("linux"):
            try:
                with open("/proc/self/clear_refs", "w") as fh:
                    fh.write("5")
                self.method = "vmhwm_reset"
            except OSError:
                self.method = "ru_maxrss_delta"
        else:
            self.method = "sampled_rss"
            self.peak = self.before

            def sample():
                while not self._stop.is_set():
                    self.peak = max(self.peak, rss_mb())
                    time.sleep(0.005)
            self._thr = threading.Thread(target=sample, daemon=True)
            self._thr.start()
        return self

    def __exit__(self, *exc):
        if self.method == "vmhwm_reset":
            self.peak = _vmhwm_mb()
        elif self.method == "ru_maxrss_delta":
            self.peak = C.maxrss_mb()
        else:
            self._stop.set()
            self._thr.join()
            self.peak = max(self.peak, rss_mb())
        self.delta = max(0.0, self.peak - self.before)
        return False


# =========================================================================== child: one spec
def run_child(spec: dict, mode: str) -> list[dict]:
    t_load = time.perf_counter()
    if spec["method"] == "dummy100":
        game, exact, n, extras = _DummyGame(8), np.zeros(8), 8, {}
    else:
        game, exact, n, extras = load_setting(spec)
    warm_up(game, n)
    setup_rss = rss_mb()
    load_sec = time.perf_counter() - t_load
    common = dict(dataset=spec["dataset"], model=spec["model"], instance=spec["instance"], n=n,
                  method=spec["method"], kind=spec["kind"], budget=spec["budget"], budget_tag=spec["tag"],
                  seed=spec["instance"], part="K2", policy=spec.get("eval", ""), bg_size=C.N_BG,
                  target="empirical", setup_rss_mb=setup_rss, concurrent=int(os.environ.get("K_CONCURRENT", "1")),
                  config=_config(spec, n), unit=spec.get("unit", ""), ground_truth="closed_form" if spec["model"] == "svm" else "paths")
    rows = []
    if spec["method"] == "batch_study":
        return batch_study(spec, extras, common)
    if mode == "time":
        for rep in range(TIME_REPS):
            r = K.run_estimate(lambda g: _build_and_call(spec, n, extras, g), game, exact, exact, K.K2_TIMEOUT)
            row = dict(common, rep=rep, **r)
            row["predictions"] = r["n_distinct"] * C.N_BG
            rows.append(K.finish_row(row))
    elif mode == "mem":
        # the estimator is constructed inside the measured block, as in the timed call
        # (construction inside the timed call)
        counted = C.CountedGame(game)
        with PeakRss() as pk:
            est = _build_and_call(spec, n, extras, counted)
        rows.append(K.finish_row(dict(common, rep=-1, peak_rss_mb=pk.delta, rss_before_mb=pk.before,
                                      mem_method=pk.method, n_distinct=counted.n_distinct,
                                      status="ok" if np.all(np.isfinite(est)) else "error:non_finite")))
    elif mode == "pyheap":
        import tracemalloc

        counted = C.CountedGame(game)
        tracemalloc.start()
        tracemalloc.reset_peak()
        _build_and_call(spec, n, extras, counted)
        peak = tracemalloc.get_traced_memory()[1] / 2 ** 20
        tracemalloc.stop()
        rows.append(K.finish_row(dict(common, rep=-2, pyheap_peak_mb=peak, mem_method="tracemalloc",
                                      n_distinct=counted.n_distinct, status="ok")))
    else:
        raise ValueError(mode)
    for r in rows:
        r["load_seconds"] = load_sec
    return rows


def _build_and_call(spec, n, extras, g):
    """The estimator is constructed inside the timed call."""
    return method_fn(spec, n, extras)(g)


def _config(spec: dict, n: int) -> str:
    m, kind = spec["method"], spec["kind"]
    if kind == "baseline":
        from shared import pool

        return pool.rev_config(m, n, int(spec["budget"]))
    if kind in ("rule", "published"):
        return f"shapcub {m} seed={spec['instance']}" + (" (structure-aware value)" if spec.get("eval") == "structure" else "")
    return m


class _DummyGame:
    def __init__(self, n):
        self.n = self.n_players = n

    def __call__(self, c):
        return np.zeros(len(np.atleast_2d(c)))


def batch_study(spec: dict, extras: dict, common: dict) -> list[dict]:
    """Model seconds per coalition of the black-box SVM at several batch sizes."""
    f, x, bg = extras["f"], extras["x"], extras["bg"]
    n = len(x)
    rng = np.random.default_rng(777)
    rows = []
    for bs in BATCH_SIZES:
        c = rng.random((bs, n)) < 0.5
        Z = np.where(c[:, None, :], x[None, None, :], bg[None, :, :]).reshape(-1, n)
        reps, t_all = 0, 0.0
        while reps < 3 or (t_all < 2.0 and reps < 1000):
            t0 = time.perf_counter()
            f(Z)
            t_all += time.perf_counter() - t0
            reps += 1
        rows.append(K.finish_row(dict(common, method=f"batch_study:{bs}", budget=bs, rep=reps,
                                      seconds_model=t_all / reps / bs, max_batch=bs, status="ok")))
    return rows


# =========================================================================== parent
def spawn(spec: dict, mode: str, timeout: float = 4 * K.K2_TIMEOUT) -> list[dict]:
    """Run one spec in a fresh process; rows (a failed child gives one error row)."""
    cmd = [sys.executable, os.path.abspath(__file__), "--child", json.dumps(spec), "--mode", mode]
    env = dict(os.environ)
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
              "NUMEXPR_NUM_THREADS"):
        env[v] = "1"
    env["PYTHONPATH"] = os.pathsep.join([HERE, env.get("PYTHONPATH", "")]).rstrip(os.pathsep)
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env, cwd=K.ROOT)
        lines = [ln for ln in p.stdout.splitlines() if ln.startswith("K2ROWS ")]
        if p.returncode == 0 and lines:
            return json.loads(lines[-1][len("K2ROWS "):])
        err = (p.stderr.strip().splitlines() or ["no output"])[-1][:150]
        status = f"error:child_exit_{p.returncode}:{err}".replace(",", ";")
    except subprocess.TimeoutExpired:
        status = f"timeout>{timeout:.0f}s(child)"
    return [K.finish_row(dict(dataset=spec["dataset"], model=spec["model"], instance=spec["instance"], n=spec["n"],
                              method=spec["method"], kind=spec["kind"], budget=spec["budget"],
                              budget_tag=spec["tag"], part="K2", status=status, mem_method=mode,
                              unit=spec.get("unit", "")))]


def run_k2_unit(dataset: str, model: str, inst: int, tag: str, unit: str = "", pyheap: bool | None = None,
                extra: dict | None = None, log=print) -> list[dict]:
    rows = []
    specs = k2_unit_methods(dataset, model, inst, tag)
    for spec in specs:
        spec.update(extra or {})
        spec["unit"] = unit
        if spec["skip"]:
            rows.append(K.finish_row(dict(dataset=dataset, model=model, instance=inst, n=spec["n"],
                                          method=spec["method"], kind=spec["kind"], budget=spec["budget"],
                                          budget_tag=tag, part="K2", status=spec["skip"], unit=unit)))
            continue
        t0 = time.time()
        rows += spawn(spec, "time")
        if spec["method"] != "batch_study":
            rows += spawn(spec, "mem")
            if (inst == 0) if pyheap is None else pyheap:
                rows += spawn(spec, "pyheap")
        log(f"  K2 {unit} {spec['method']} ({spec.get('eval')}) {time.time() - t0:.1f}s")
    return rows


def main(argv=None) -> int:
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--child", required=True)
    p.add_argument("--mode", default="time")
    a = p.parse_args(argv)
    spec = json.loads(a.child)
    rows = run_child(spec, a.mode)
    print("K2ROWS " + json.dumps(rows, default=_jsonable))
    return 0


def _jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return str(o)


if __name__ == "__main__":
    sys.exit(main())
