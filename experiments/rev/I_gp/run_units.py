#!/usr/bin/env python
"""Item I units: ShaplEIG (shapiq 1.8.0, defaults) on the E3 games (and the small E2 games).

Interface; run from any folder:

    python experiments/rev/I_gp/run_units.py --list        # units, tiers, projected core-hours
    python experiments/rev/I_gp/run_units.py --manifest    # one JSON line per unit (stdlib only)
    python experiments/rev/I_gp/run_units.py --unit ID     # one unit; skipped if its result exists
    python experiments/rev/I_gp/run_units.py --smoke       # tests + one tiny call, under 2 minutes

``--unit`` and ``--smoke`` need botorch; started with an interpreter without it (for example by the
pool runner's shared environment) they re-execute themselves with ``.venv_gp/bin/python`` of this
folder.  One process, one thread.  Result files: ``results/units/<ID>.csv`` (rows in the column schema
of ``experiments/results/e3/all_rows.csv`` plus extra columns) or ``.json`` (validation units),
written atomically.  Exit status: 0 done or skipped, 1 a check failed, 3 blocked (an input is missing).

Units:
  V-laptop-* / V-cluster-*   validation (V1 full enumeration, V2 wiring, V4 determinism, V5 comparators)
  P__<ds>__mlp__i000__hyb|h32  calibration, timing only (no exact values used)            programme tier 4
  A__<ds>__<model>__i<k>__s<j>  hybrid budget, seed = instance + 1000 j             programme tier 4
  B__<ds>__<model>__i<k>__b<budget> | __low   other budgets <= 1024 + n + 1, seed = instance   tier 6
  C__<ds>__<model>__i<k>       E2 trees n = 12..15, hybrid budget, seed = instance   tier 6
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gp_common as G  # noqa: E402  (stdlib only at import time)

BLOCKED = 3
FAILED = 1
STAND_IN_T = {12: 270.0, 13: 320.0, 14: 370.0, 15: 440.0, 16: 525.0}   # (stand-in)
STAND_IN_FACTOR = 2.0
STARTUP_SECONDS = 15.0
V_UNITS = {   # name -> (where list, est seconds)
    "V1-bike": (["laptop", "cluster"], 120), "V1-bc": (["laptop"], 120), "V2": (["laptop", "cluster"], 240),
    "V4": (["laptop", "cluster"], 120), "V5": (["laptop"], 30),
}
V_SUBGAME_N = 8
V_FULL_BUDGET = 256
V4_BUDGET = 120
V_PERM_SEED = 8
SMOKE_BUDGET = 30


# =========================================================================== decisions and time model
def load_decision() -> tuple[dict | None, str]:
    for path, kind in ((G.DECISION_CLUSTER, "cluster"), (G.DECISION_LAPTOP, "laptop")):
        if os.path.exists(path):
            with open(path) as fh:
                return json.load(fh), kind
    return None, ""


def time_model(decision: dict | None):
    """(T at the hybrid budget by n, exponent k, label)."""
    if decision is None:
        return {n: t * STAND_IN_FACTOR for n, t in STAND_IN_T.items()}, 4.0, "stand-in x2"
    T = {int(n): float(t) for n, t in decision["T"].items()}
    if 13 not in T and 12 in T and 14 in T:
        T[13] = (T[12] * T[14]) ** 0.5
    return T, float(decision.get("exponent", 4.0)), decision.get("source", "")


def est_call(T: dict, k: float, n: int, budget: int, b_hyb: int) -> float:
    return T[n] * (budget / b_hyb) ** k


# =========================================================================== registry
def unit_result(uid: str) -> str:
    ext = ".json" if uid.startswith("V-") else ".csv"
    return os.path.join(G.UNITS_DIR, uid + ext)


def all_units() -> list[dict]:
    """Every unit with its manifest fields (stdlib only: reads the small input CSVs)."""
    units: list[dict] = []
    for name, (wheres, est) in V_UNITS.items():
        for w in wheres:
            units.append(dict(unit=f"V-{w}-{name}", kind="V", check=name, where=w, tier=4, est_seconds=est))
    dec, dec_kind = load_decision()
    T, k, _ = time_model(dec)
    have_inputs = os.path.exists(os.path.join(G.INPUTS_DIR, "e3_games.csv"))
    if have_inputs:
        e3 = G.game_inputs("e3")
        for ds, n in G.E3_DATASETS.items():
            b_hyb, _ = G.hybrid_budget("e3", ds, "mlp", 0)
            units.append(dict(unit=f"P__{ds}__mlp__i000__hyb", kind="P", dataset=ds, model="mlp", instance=0, n=n,
                              budget=b_hyb, where="cluster", tier=4, est_seconds=est_call(T, k, n, b_hyb, b_hyb)))
        b32 = [b for b, t in G.budgets_for("e3", "breast_cancer", "mlp", 0) if "hermite(3,2)" in t.split("|")][0]
        b_hyb16, _ = G.hybrid_budget("e3", "breast_cancer", "mlp", 0)
        units.append(dict(unit="P__breast_cancer__mlp__i000__h32", kind="P", dataset="breast_cancer", model="mlp",
                          instance=0, n=16, budget=b32, where="cluster", tier=4,
                          est_seconds=est_call(T, k, 16, b32, b_hyb16)))
        if dec_kind == "cluster":      # tiers A, B, C only after the deciding (cluster) calibration
            units += tier_a_units(e3, dec, T, k) + tier_b_units(e3, dec, T, k) + tier_c_units(dec, T, k)
    for u in units:
        u["result"] = G.rel(unit_result(u["unit"]))
        u["mem_gb"] = G.MEM_GB
        u["threads"] = 1
        u["est_seconds"] = round(float(u["est_seconds"]) + STARTUP_SECONDS, 1)
    return units


def tier_a_units(e3: dict, dec: dict, T: dict, k: float) -> list[dict]:
    """The seeds and instances of the cluster calibration's decision, for every affordable n."""
    afford = {int(n): bool(v) for n, v in dec["affordable_n"].items()}
    seeds = range(int(dec["seeds"]))
    n_inst = int(dec["instances"])
    ext = os.path.join(os.path.dirname(os.path.abspath(__file__)), "extension.json")
    if os.path.exists(ext):            # more instances for tier A
        with open(ext) as fh:
            n_inst = max(n_inst, int(json.load(fh)["tier_a_instances"]))
    out = []
    for (ds, model, inst), r in sorted(e3.items()):
        n = int(r["n"])
        if not afford.get(n, False) or inst >= n_inst:
            continue
        b, _ = G.hybrid_budget("e3", ds, model, inst)
        for j in seeds:
            out.append(dict(unit=f"A__{ds}__{model}__i{inst:03d}__s{j}", kind="A", dataset=ds, model=model,
                            instance=inst, n=n, seed_index=j, where="cluster", tier=4,
                            est_seconds=est_call(T, k, n, b, b)))
    return out


def tier_b_plan(e3: dict, T: dict, k: float) -> tuple[list[dict], float, list]:
    """All tier-B calls with projected seconds; calls projected above the cap are not run."""
    calls, dropped = [], []
    for (ds, model, inst), r in sorted(e3.items()):
        n = int(r["n"])
        b_hyb, _ = G.hybrid_budget("e3", ds, model, inst)
        for b, tag in G.tier_b_budgets("e3", ds, model, inst, n):
            t = est_call(T, k, n, b, b_hyb)
            (calls if t <= G.CAP_SOFT else dropped).append(dict(dataset=ds, model=model, instance=inst, n=n,
                                                                budget=b, tag=tag, est=t))
    return calls, sum(c["est"] for c in calls) / 3600.0, dropped


def tier_b_units(e3: dict, dec: dict, T: dict, k: float) -> list[dict]:
    calls, ch, _ = tier_b_plan(e3, T, k)
    n_inst = 30 if ch * 1.3 <= 1200 else 10
    groups: dict = {}
    for c in calls:
        if c["instance"] >= n_inst:
            continue
        key = (c["dataset"], c["model"], c["instance"], "low" if c["budget"] <= G.LOW_BUDGET else f"b{c['budget']}")
        groups.setdefault(key, []).append(c)
    out = []
    for (ds, model, inst, g), cs in sorted(groups.items()):
        out.append(dict(unit=f"B__{ds}__{model}__i{inst:03d}__{g}", kind="B", dataset=ds, model=model, instance=inst,
                        n=cs[0]["n"], budgets=[c["budget"] for c in cs], where="cluster", tier=6,
                        est_seconds=sum(c["est"] for c in cs)))
    return out


def tier_c_units(dec: dict, T: dict, k: float) -> list[dict]:
    try:
        e2 = G.game_inputs("e2")
    except FileNotFoundError:
        return []
    calls = []
    for (ds, model, inst), r in sorted(e2.items()):
        n = int(r["n"])
        b, _ = G.hybrid_budget("e2", ds, model, inst)
        b_ref = {12: 410, 13: 438, 14: 466, 15: 496}[n]
        calls.append(dict(dataset=ds, model=model, instance=inst, n=n, est=est_call(T, k, n, b, b_ref)))
    n_inst = 30 if sum(c["est"] for c in calls) / 3600.0 <= 300 else 10
    return [dict(unit=f"C__{c['dataset']}__{c['model']}__i{c['instance']:03d}", kind="C", dataset=c["dataset"],
                 model=c["model"], instance=c["instance"], n=c["n"], where="cluster", tier=6, est_seconds=c["est"])
            for c in calls if c["instance"] < n_inst]


def unit_by_id(uid: str) -> dict:
    """The unit, also when it is not (yet) in the manifest (parsed from its id)."""
    for u in all_units():
        if u["unit"] == uid:
            return u
    parts = uid.split("__")
    if parts[0] in ("A", "C") and len(parts) >= 4:
        u = dict(unit=uid, kind=parts[0], dataset=parts[1], model=parts[2], instance=int(parts[3][1:]))
        if parts[0] == "A":
            u["seed_index"] = int(parts[4][1:])
        return u
    if parts[0] == "B" and len(parts) == 5:
        u = dict(unit=uid, kind="B", dataset=parts[1], model=parts[2], instance=int(parts[3][1:]))
        n = G.E3_DATASETS[u["dataset"]]
        bs = G.tier_b_budgets("e3", u["dataset"], u["model"], u["instance"], n)
        u["budgets"] = ([b for b, _ in bs if b <= G.LOW_BUDGET] if parts[4] == "low" else [int(parts[4][1:])])
        return u
    raise SystemExit(f"unknown unit {uid}")


# =========================================================================== running
class Watchdog:
    """Hard end of a call at CAP_HARD seconds: writes the rows so far plus a timeout row, then exits 0."""

    def __init__(self, path: str, rows: list, row_if_killed: dict, seconds: float = G.CAP_HARD) -> None:
        self.timer = threading.Timer(seconds, self._fire, args=(path, rows, row_if_killed, seconds))
        self.timer.daemon = True

    @staticmethod
    def _fire(path, rows, row, seconds):
        try:
            G.write_rows_atomic(path, [*rows, dict(row, status=f"timeout>{seconds:.0f}s:hard", seconds=seconds)])
        finally:
            os._exit(0)

    def __enter__(self):
        self.timer.start()
        return self

    def __exit__(self, *exc):
        self.timer.cancel()
        return False


def call_row(u: dict, src: str, table, exact, budget: int, tag: str, seed: int, tier: str,
             timing_only: bool = False, seed_index: int = 0) -> tuple[dict, dict]:
    import numpy as np

    n = G.E3_DATASETS.get(u["dataset"]) if src == "e3" else G.E2_DATASETS[u["dataset"]]
    base = G.base_fields(src, u["dataset"], u["model"], u["instance"])
    head = dict(base, method=G.METHOD, kind="baseline", config=G.config_string(), budget_tag=tag, budget=budget,
                seed=seed, n_terms=np.nan, underdetermined=np.nan, host=G.host(), unit=u["unit"], tier=tier,
                seed_index=seed_index, source=src)
    out, extra = G.run_shapleig(table, n, exact, budget, seed, timing_only=timing_only)
    return dict(head, **out), extra


def load_game(src: str, u: dict):
    """(table, exact) with the exact-value check."""
    ds, model, inst = u["dataset"], u["model"], u["instance"]
    if src == "e3":
        table = G.e3_table(ds, model, inst)
        n = G.E3_DATASETS[ds]
    else:
        import numpy as np

        n = G.E2_DATASETS[ds]
        path = os.path.join(G.E2_TABLES, f"{ds}__{model}__i{inst:03d}.npy")
        if not os.path.exists(path) or not os.path.exists(os.path.join(G.INPUTS_DIR, "e2_exact.csv")) \
                or not os.path.exists(os.path.join(G.INPUTS_DIR, "v5_e2.json")):
            raise FileNotFoundError("E2 table, e2_exact.csv or the V5-E2 record missing: run prepare_e2_tables.py")
        with open(os.path.join(G.INPUTS_DIR, "v5_e2.json")) as fh:
            if not json.load(fh).get("passed"):
                raise RuntimeError("V5-E2 did not pass: tier C is not run")
        table = np.load(path)
    if src == "e3":
        phi_ref = G.stored_phi("e3", ds, model, inst, n)
    else:
        rows = {(r["dataset"], r["model"], int(r["instance"])): r
                for r in G.read_csv_dicts(os.path.join(G.INPUTS_DIR, "e2_exact.csv"))}
        r = rows[(ds, model, inst)]
        import numpy as np

        phi_ref = np.array([float(r[f"phi_{i}"]) for i in range(n)])
    exact, d = G.exact_check(table, n, phi_ref)
    if not d <= G.EXACT_TOL:
        raise ValueError(f"exact values from the table differ from the stored ones by {d:.2e} (> {G.EXACT_TOL:g})")
    return table, exact


def run_rows_unit(u: dict, path: str) -> int:
    kind = u["kind"]
    src = "e2" if kind == "C" else "e3"
    try:
        if kind == "P":
            table, exact = G.e3_table(u["dataset"], u["model"], u["instance"]), None   # exact values not used
        else:
            table, exact = load_game(src, u)
    except FileNotFoundError as e:
        print(f"blocked: {e}", file=sys.stderr)
        return BLOCKED
    inst = u["instance"]
    if kind == "P":
        tag = "hybrid" if u["unit"].endswith("__hyb") else "hermite(3,2)"
        b = [(b, t) for b, t in G.budgets_for("e3", u["dataset"], "mlp", inst) if tag in t.split("|")][0]
        plan = [(b[0], b[1], inst, 0)]
    elif kind == "A":
        b, tag = G.hybrid_budget("e3", u["dataset"], u["model"], inst)
        j = int(u["seed_index"])
        plan = [(b, tag, inst + G.SEED_STRIDE * j, j)]
    elif kind == "C":
        b, tag = G.hybrid_budget("e2", u["dataset"], u["model"], inst)
        plan = [(b, tag, inst, 0)]
    else:   # B
        tags = dict(G.budgets_for("e3", u["dataset"], u["model"], inst))
        plan = [(b, tags[b], inst, 0) for b in u["budgets"]]
    rows: list[dict] = []
    for budget, tag, seed, j in plan:
        n = G.E3_DATASETS.get(u["dataset"]) if src == "e3" else G.E2_DATASETS[u["dataset"]]
        killed = dict(G.base_fields(src, u["dataset"], u["model"], inst), method=G.METHOD, kind="baseline",
                      config=G.config_string(), budget_tag=tag, budget=budget, seed=seed, host=G.host(),
                      unit=u["unit"], tier=kind, seed_index=j, source=src, n=n)
        with Watchdog(path, rows, killed):
            row, extra = call_row(u, src, table, exact, budget, tag, seed, kind, timing_only=(kind == "P"),
                                  seed_index=j)
        rows.append(row)
        print(f"{u['unit']}: budget {budget} seed {seed}: {row['status']}, {row['seconds']:.1f} s, "
              f"{row['n_distinct']} distinct", flush=True)
        if kind == "P":
            G.write_json_atomic(path[:-4] + ".trace.json", dict(unit=u["unit"], trace=extra["trace"]))
    G.write_rows_atomic(path, rows)
    return 0


# =========================================================================== validation units
def v_subgame(dataset: str, model: str):
    import e3_blackbox as E3

    t = G.subgame_table(G.aux_table(dataset, model), G.E3_DATASETS[dataset], V_SUBGAME_N)
    return t, E3.shapley_direct(t, V_SUBGAME_N)


def v_call(table, exact, budget: int, seed: int) -> dict:
    out, extra = G.run_shapleig(table, V_SUBGAME_N, exact, budget, seed)
    return dict(status=out["status"], nmse=out["nmse"], n_distinct=out["n_distinct"], seconds=out["seconds"],
                gp_fit_failed=out["gp_fit_failed"], estimation_budget=out["estimation_budget"],
                maxrss_mb=out["maxrss_mb"], warnings=out["warnings"], estimate=extra["estimate"],
                defaults=extra["defaults"])


def run_v_unit(u: dict, path: str) -> int:
    import numpy as np

    check = u["check"]
    rec: dict = dict(unit=u["unit"], check=check, host=G.host(), versions=G.versions(), started=time.strftime("%F %T"))
    seed = G.AUX_INSTANCE
    if check in ("V1-bike", "V1-bc"):
        ds, model = ("bike_sharing", "mlp") if check == "V1-bike" else ("breast_cancer", "svm")
        t, exact = v_subgame(ds, model)
        r = v_call(t, exact, V_FULL_BUDGET, seed)
        rec.update(game=f"{ds} {model} i{G.AUX_INSTANCE:03d}, players 0..7", budget=V_FULL_BUDGET, call=r,
                   tolerance=G.V1_TOL, budget_ok=bool(r["n_distinct"] == V_FULL_BUDGET),
                   passed=bool(r["status"] == "ok" and r["nmse"] < G.V1_TOL and r["n_distinct"] == V_FULL_BUDGET))
    elif check == "V2":
        t, exact = v_subgame("bike_sharing", "mlp")
        perm = np.random.default_rng(V_PERM_SEED).permutation(V_SUBGAME_N)
        tp = G.permuted_table(t, V_SUBGAME_N, perm)
        import e3_blackbox as E3

        exact_p = E3.shapley_direct(tp, V_SUBGAME_N)
        perm_exact_ok = bool(np.allclose(exact_p, exact[perm], rtol=1e-12, atol=1e-15))
        r0 = v_call(t, exact, V_FULL_BUDGET, seed)
        r1 = v_call(tp, exact_p, V_FULL_BUDGET, seed)
        back = np.empty(V_SUBGAME_N)
        back[perm] = r1["estimate"]
        d = float(np.linalg.norm(back - r0["estimate"]) / np.linalg.norm(r0["estimate"]))
        rec.update(perm=perm, unpermuted=r0, permuted=r1, rel_diff_mapped_back=d, tolerance=G.V2_TOL,
                   permuted_exact_ok=perm_exact_ok,
                   passed=bool(perm_exact_ok and r0["nmse"] < G.V1_TOL and r1["nmse"] < G.V1_TOL and d < G.V2_TOL))
    elif check == "V4":
        tmp = os.path.join(G.UNITS_DIR, f".{u['unit']}.child")
        ests = []
        for k in range(2):
            out = f"{tmp}{k}.json"
            subprocess.run([sys.executable, os.path.abspath(__file__), "--v4-child", out], check=True)
            with open(out) as fh:
                ests.append(json.load(fh))
            os.remove(out)
        a, b = np.array(ests[0]["estimate"]), np.array(ests[1]["estimate"])
        rec.update(budget=V4_BUDGET, runs=ests, max_abs_diff=float(np.abs(a - b).max()),
                   identical=bool(np.array_equal(a, b)), passed=bool(np.array_equal(a, b)))
    elif check == "V5":
        import common as C
        import e3_blackbox as E3

        games = []
        for model in G.E3_MODELS:
            g = dict(unit="V5", dataset="breast_cancer", model=model, instance=0)
            table, exact = load_game("e3", g)
            r = G.game_inputs("e3")[("breast_cancer", model, 0)]
            n = int(r["n"])
            counted = C.CountedGame(E3.LookupGame(table, n))
            est = np.asarray(C.build_rule("hybrid", n, int(r["hybrid_seed"]))(counted))
            nm = G.nmse_of(est, exact)
            stored = float(r["hybrid_nmse"])
            d = abs(nm - stored) / max(abs(stored), 1e-300)
            games.append(dict(model=model, nmse=nm, stored_nmse=stored, rel_diff=d, n_distinct=counted.n_distinct,
                              stored_n_distinct=int(r["hybrid_n_distinct"]),
                              ok=bool((d <= 1e-12 or (nm < 1e-16 and stored < 1e-16))
                                      and counted.n_distinct == int(r["hybrid_n_distinct"]))))
        rec.update(games=games, tolerance=1e-12, passed=all(g["ok"] for g in games))
    rec["finished"] = time.strftime("%F %T")
    G.write_json_atomic(path, rec)
    print(f"{u['unit']}: {'PASSED' if rec['passed'] else 'FAILED'}", flush=True)
    return 0 if rec["passed"] else FAILED


def v4_child(out: str) -> int:
    t, exact = v_subgame("bike_sharing", "mlp")
    r = v_call(t, exact, V4_BUDGET, G.AUX_INSTANCE)
    G.write_json_atomic(out, dict(estimate=r["estimate"], seconds=r["seconds"], status=r["status"],
                                  n_distinct=r["n_distinct"], pid=os.getpid()))
    return 0


def run_unit(uid: str) -> int:
    u = unit_by_id(uid)
    path = unit_result(uid)
    if os.path.exists(path):
        print(f"{uid}: result exists, skipped")
        return 0
    G.check_vendor()
    if u["kind"] == "V":
        return run_v_unit(u, path)
    return run_rows_unit(u, path)


# =========================================================================== smoke
def smoke() -> int:
    t0 = time.time()
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", os.path.join(HERE, "tests")],
                       cwd=HERE)
    if r.returncode != 0:
        print("smoke: tests FAILED")
        return 1
    G.check_vendor()
    t, exact = v_subgame("bike_sharing", "mlp")
    out, extra = G.run_shapleig(t, V_SUBGAME_N, exact, SMOKE_BUDGET, G.AUX_INSTANCE)
    rec = dict(game=f"bike_sharing mlp i{G.AUX_INSTANCE:03d} players 0..7 (smoke; not a result)",
               budget=SMOKE_BUDGET, **{k: out[k] for k in ("status", "n_distinct", "seconds", "gp_fit_failed",
                                                          "estimation_budget", "maxrss_mb", "warnings")})
    G.write_json_atomic(os.path.join(G.SMOKE_DIR, "smoke_call.json"), rec)
    ok = str(out["status"]).startswith("ok") and out["n_distinct"] == SMOKE_BUDGET
    m = subprocess.run([sys.executable, os.path.abspath(__file__), "--manifest"], capture_output=True, text=True)
    ok = ok and m.returncode == 0 and all(json.loads(line) for line in m.stdout.splitlines())
    print(f"smoke: {'ok' if ok else 'FAILED'} in {time.time() - t0:.0f} s (call {out['seconds']:.1f} s, "
          f"{out['n_distinct']} distinct, status {out['status']})")
    return 0 if ok else 1


# =========================================================================== list / manifest
MANIFEST_KEYS = ("unit", "mem_gb", "threads", "est_seconds", "where", "tier", "result")


def manifest_lines() -> list[str]:  # noqa: D103
    return [json.dumps({k: u[k] for k in MANIFEST_KEYS}) for u in all_units()]


def print_list() -> None:
    units = all_units()
    dec, kind = load_decision()
    T, k, label = time_model(dec)
    print(f"time model: {label or 'stand-in'}; T at hybrid budget (s): "
          + ", ".join(f"n={n}: {t:.0f}" for n, t in sorted(T.items())) + f"; exponent {k:.2f}")
    print(f"calibration decision: {kind or 'none'}" + (f" ({dec['rule']})" if dec else ""))
    by: dict = {}
    for u in units:
        key = (u["kind"], u["where"], u["tier"])
        c = by.setdefault(key, [0, 0.0])
        c[0] += 1
        c[1] += u["est_seconds"]
    print(f"{'kind':5} {'where':8} {'tier':4} {'units':>6} {'core-h':>9} {'done':>6}")
    for (kd, w, tr), (cnt, sec) in sorted(by.items()):
        done = sum(1 for u in units if (u["kind"], u["where"], u["tier"]) == (kd, w, tr)
                   and os.path.exists(unit_result(u["unit"])))
        print(f"{kd:5} {w:8} {tr:<4} {cnt:6d} {sec / 3600:9.1f} {done:6d}")
    if kind != "cluster":
        print("tiers A, B and C are listed after the cluster calibration's decision "
              f"({G.rel(G.DECISION_CLUSTER)}; run the P units, then decide_pilot.py --source cluster)")
        if dec:
            print(f"provisional ({kind} calibration): tier A {dec['seeds']} seed(s) x {dec['instances']} instances = "
                  f"{dec['tier_a_calls']} calls, {dec['tier_a_core_hours']:.0f} core-hours "
                  f"({dec['tier_a_core_hours_with_margin']:.0f} with the factor 1.3); tier B "
                  f"{dec.get('tier_b_core_hours', float('nan')):.0f}, tier C {dec.get('tier_c_core_hours', float('nan')):.0f} core-hours")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--list", action="store_true")
    g.add_argument("--manifest", action="store_true")
    g.add_argument("--unit")
    g.add_argument("--smoke", action="store_true")
    g.add_argument("--v4-child", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.list:
        print_list()
        return 0
    if a.manifest:
        try:
            print("\n".join(manifest_lines()))
        except BrokenPipeError:
            pass
        return 0
    G.ensure_gp_env([os.path.abspath(__file__), *(sys.argv[1:] if argv is None else argv)])
    if a.v4_child:
        return v4_child(a.v4_child)
    if a.smoke:
        return smoke()
    return run_unit(a.unit)


if __name__ == "__main__":
    sys.exit(main())
