"""Item S2 units: the hybrid's error and verdict under redrawn arrays (column choice and flips).

Run from the project root with the project's interpreter, one thread:

    .venv/bin/python experiments/rev/S2_array_sensitivity/run_units.py --list
    .venv/bin/python experiments/rev/S2_array_sensitivity/run_units.py --manifest
    .venv/bin/python experiments/rev/S2_array_sensitivity/run_units.py --unit T__e3__bike_sharing__mlp
    .venv/bin/python experiments/rev/S2_array_sensitivity/run_units.py --smoke

(on macOS xgboost needs DYLD_LIBRARY_PATH set to the scikit-learn .dylibs folder of the .venv and
OMP_NUM_THREADS=1).  One result file per unit, ``results/units/<ID>.json``, written atomically; a unit
whose file exists is skipped.  Units "<ID>__shift" (shifted rule) repeat unit <ID> and also store the
efficiency gap and the shifted error, in ``results_shift/units/<ID>__shift.json``.  A unit whose draw-0 gate or identity check fails writes
``results/units/<ID>.FAILED.json`` and exits 1.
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
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import s2_lib as S  # noqa: E402

import numpy as np  # noqa: E402

TIER = 2
# Part T: measured on the laptop in the smoke run (seconds per game and draw at n = 16, E3), times 2.
T_SEC_PER_GAME_DRAW = 0.045
# Part M: measured in the smoke run (n = 101, xgb6, instance 30; results/smoke/timing.json):
# 1.19e-4 s per coalition evaluation (20 background rows), 0.49 s game set-up (bundle, exact values, leaf
# components), peak resident memory 0.43 GB; relative cost of the other models from
# (seconds / n_distinct of rule rows).  The declared values below
# are these, rounded up; est_seconds multiplies by SAFETY = 2, mem_gb is about 3 times the measured peak
# (the per-game cache grows with the number of arrays of a unit).
M_SEC_PER_COALITION_XGB6 = 1.2e-4
M_SEC_SETUP = 0.5
M_REL_COST = {"xgb6": 1.0, "rf": 0.4, "xgb2": 0.5, "xgb3": 0.6, "xgb4": 0.7}
M_MEM_GB = 1.5
SAFETY = 2.0
# Correction: at n = 30 the values above
# over-declared by a factor of about 6 (time) and 3.4 (memory).  Measured on the laptop, unit
# M__breast_cancer__rf__b2: 20 s wall for 30 games x 6 arrays, 1.65e-5 s per coalition (rf), 0.03 s game set-up,
# peak resident memory 0.44 GB.  n = 30 units now use these (per-coalition cost scaled by M_REL_COST from rf),
# a set-up of 0.1 s, a fixed overhead of 15 s and 0.9 GB; the per-coalition cost is set to 2.5e-5 (not 1.7e-5) because
# the xgb6 units ran 2.8 times slower than rf (52 to 81 s; M_REL_COST says 2.5).  n = 79 and 101 are unchanged.
M30_SEC_PER_COALITION_RF = 2.5e-5
M30_SEC_SETUP = 0.1
M30_OVERHEAD = 15
M30_MEM_GB = 0.9
N5 ={12: 256, 13: 256, 14: 256, 15: 256, 16: 256, 30: 2048, 79: 32768, 101: 32768}


# =========================================================================== registry
def all_units() -> list[dict]:
    units = []
    for s in S.settings():
        if s["part"] == "T":
            draws = list(range(0, s["n_draws"] + 1))
            # off-class part-T units also run the columns-only arm on the same draws
            arms = ("flip",) if s["in_class"] else S.ARMS
            n_eval = 1 + len(arms) * (len(draws) - 1) + (S.L_DIAG + 1)
            est = SAFETY * T_SEC_PER_GAME_DRAW * 30 * n_eval * max(2.0 ** (s["n"] - 16), 0.25) + 30
            units.append(dict(id=f"T__{s['key']}", setting=s, draws=draws, diag=True, where="laptop",
                              mem_gb=1.0, est=round(est), arms=arms))
        else:
            n_blocks = 1 if s["in_class"] else s["n_draws"] // S.M_BLOCK
            # off-class part-M settings get a second set of units, "c<k>", for the columns-only arm
            for arm, tag in ((("flip", "b"),) if s["in_class"] else (("flip", "b"), ("cols", "c"))):
                for k in range(1, n_blocks + 1):
                    draws = [0] + list(range(S.M_BLOCK * (k - 1) + 1, S.M_BLOCK * k + 1))
                    diag = (k == 1) and not s["in_class"] and arm == "flip"
                    n_arr = len(draws) + (S.L_DIAG if diag else 0)
                    n_end = s["n"] ** 2 + s["n"] + 2
                    per = M_SEC_PER_COALITION_XGB6 * M_REL_COST[s["model"]]
                    mem = M_MEM_GB
                    if s["n"] == 30:
                        per = M30_SEC_PER_COALITION_RF * M_REL_COST[s["model"]] / M_REL_COST["rf"]
                        est = SAFETY * 30 * (M30_SEC_SETUP + per * (n_arr * N5[s["n"]] + n_end)) + M30_OVERHEAD
                        mem = M30_MEM_GB
                    else:
                        est = SAFETY * 30 * (M_SEC_SETUP + per * (n_arr * N5[s["n"]] + n_end)) + 60
                    units.append(dict(id=f"M__{s['dataset']}__{s['model']}__{tag}{k}", setting=s, draws=draws,
                                      diag=diag, where="cluster", mem_gb=mem, est=round(est), arm=arm))
    return units + shift_units(units)


SHIFT_SUFFIX = "__shift"


def shift_units(units: list[dict]) -> list[dict]:
    """Shifted rule: a copy "<id>__shift" of every unit, same draws, same
    computation, whose rows also carry the efficiency gap and the shifted error; result in results_shift/units/.
    Part T and n = 30 run on the laptop (where = "laptop"), n = 79 and 101 on the cluster."""
    out = []
    for u in units:
        v = dict(u, id=u["id"] + SHIFT_SUFFIX, shift=True)
        v["where"] = "cluster" if (u["setting"]["part"] == "M" and u["setting"]["n"] > 30) else "laptop"
        out.append(v)
    return out


def unit_by_id(uid: str) -> dict:
    for u in all_units():
        if u["id"] == uid:
            return u
    raise SystemExit(f"unknown unit {uid!r}; see --list")


def result_path(uid: str, smoke: bool = False) -> str:
    if smoke:
        return os.path.join(S.SMOKE_DIR, f"{uid}.json")
    return os.path.join(S.UNITS_SHIFT_DIR if uid.endswith(SHIFT_SUFFIX) else S.UNITS_DIR, f"{uid}.json")


def manifest_rows() -> list[dict]:
    return [dict(unit=u["id"], mem_gb=float(u["mem_gb"]), threads=1, est_seconds=int(u["est"]), where=u["where"],
                 tier=TIER, result=S.rel(result_path(u["id"]))) for u in all_units()]


def code_hash() -> str:
    h = hashlib.sha256()
    for f in ("s2_lib.py", "run_units.py"):
        h.update(open(os.path.join(HERE, f), "rb").read())
    return h.hexdigest()[:16]


# =========================================================================== output
def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.integer):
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


def maxrss_mb() -> float:
    import resource

    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 2**20 if sys.platform == "darwin" else r / 2**10


# =========================================================================== one unit
def run_unit(u: dict, instances, out_path: str, stored: dict | None = None) -> int:
    s = u["setting"]
    sha = S.check_frozen_library()
    t0 = time.time()
    if stored is None:
        stored = S.load_stored_hybrid(s["src"], s["dataset"])
    out = dict(rows=[], diag=[], gates=[])
    ok = True
    for i in instances:
        st = stored.get((s["dataset"], s["model"], i))
        if s["part"] == "T":
            g = S.process_T(s["block"], s["dataset"], s["model"], i, u["draws"], st, u["diag"],
                            arms=tuple(u.get("arms", ("flip",))), shift=u.get("shift", False))
        else:
            g = S.process_M(s["dataset"], s["model"], i, u["draws"], st, u["diag"], arm=u.get("arm", "flip"),
                            shift=u.get("shift", False))
        out["rows"].extend(g["rows"])
        out["diag"].extend(g["diag"])
        out["gates"].append(dict(instance=i, **g["gate"]))
        if not g["gate"]["ok"]:
            ok = False
            print(f"  GATE FAILED {u['id']} i{i}: {g['gate']}", flush=True)
            break
        if s["part"] == "T":
            worst = max(r["lib_minus_direct"] for r in g["rows"])
            idm = max([d["identity_max"] for d in g["diag"]] or [0.0])
            if not (worst <= S.TOL_DIRECT and idm <= S.TOL_DIRECT):
                ok = False
                print(f"  IDENTITY FAILED {u['id']} i{i}: library-direct {worst:.2e}, flip identity {idm:.2e}",
                      flush=True)
                break
        print(f"  {u['id']} i{i}: {len(g['rows'])} draws, gate rel diff {g['gate']['rel_diff']:.1e} "
              f"({time.time() - t0:.0f} s)", flush=True)
    import numpy

    out["meta"] = dict(unit=u["id"], setting=s, draws=u["draws"], diag=u["diag"], instances=list(instances),
                       arms=list(u.get("arms", [u.get("arm", "flip")])), shift=bool(u.get("shift", False)),
                       code=code_hash(), vendor_sha256=sha, numpy=numpy.__version__,
                       python=platform.python_version(), platform=platform.platform(terse=True),
                       seconds=time.time() - t0, maxrss_mb=maxrss_mb(), threads=1, all_pass=ok,
                       finished=time.strftime("%Y-%m-%dT%H:%M:%S"))
    if ok:
        write_json_atomic(out_path, out)
        return 0
    write_json_atomic(out_path[:-5] + ".FAILED.json", out)
    return 1


# =========================================================================== smoke
SMOKE_UNITS = [("T", "e3", "breast_cancer", "mlp", None), ("T", "e2_small", "real_estate", "rf", None),
               ("M", "e2_large", "communities_and_crime", "xgb6", "flip"),
               ("M", "e2_large", "breast_cancer", "rf", "cols")]       # n = 30 timing, columns-only arm


def smoke() -> int:
    t0 = time.time()
    print("smoke: unit tests (pytest)", flush=True)
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", os.path.join(HERE, "tests")],
                       cwd=S.ROOT)
    if r.returncode != 0:
        print("smoke: unit tests FAILED")
        return 1
    status = 0
    timing = {}
    for part, block, ds, model, arm in SMOKE_UNITS:
        s = S.setting_by(block, ds, model)
        uid = f"smoke__{part}__{ds}__{model}" + (f"__{arm}" if arm == "cols" else "")
        u = dict(id=uid, setting=s, draws=[0, 1, 2], diag=arm != "cols")
        if part == "T":
            u["arms"] = S.ARMS
        else:
            u["arm"] = arm
        path = result_path(uid, smoke=True)
        for p in (path, path[:-5] + ".FAILED.json"):
            if os.path.exists(p):
                os.remove(p)
        t1 = time.time()
        rc = run_unit(u, [S.SMOKE_INSTANCE], path, stored={})
        dt = time.time() - t1
        print(f"smoke: {uid} i{S.SMOKE_INSTANCE}: {'checks passed' if rc == 0 else 'CHECKS FAILED'} ({dt:.1f} s; "
              "draw-0 gate not applicable at instance >= 30)", flush=True)
        status |= rc
        if rc == 0:
            res = json.load(open(path))
            rows = res["rows"]
            if part == "M":
                arr = [r for r in rows if r["draw"] > 0]
                per_coal = np.median([r["model_seconds"] / max(r["new_evaluations"], 1) for r in arr])
                first = [r for r in rows if r["draw"] == 0][0]
                timing[uid] = dict(seconds=dt, setup_seconds=first["seconds_setup"],
                                   draw0_new_evaluations=first["new_evaluations"],
                                   later_draw_new_evaluations=[r["new_evaluations"] for r in arr],
                                   n5=N5[s["n"]], seconds_per_coalition=float(per_coal),
                                   wall_seconds_per_later_draw=[r["wall_seconds"] for r in arr])
            else:
                timing[uid] = dict(seconds=dt, n_draws=len(rows) + S.L_DIAG + 1,
                                   seconds_per_draw=dt / (len(rows) + S.L_DIAG + 1))
            for r in rows:
                print(f"    draw {r['draw']} ({r['arm']}): nmse {r['nmse']:.3e}, distinct {r['n_distinct']}, a {r['a']:.3e}",
                      flush=True)
    write_json_atomic(os.path.join(S.SMOKE_DIR, "timing.json"), timing)
    print("smoke timing:", json.dumps(_clean(timing), indent=1))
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
    a = ap.parse_args(argv)
    if a.list:
        for u in all_units():
            print(u["id"])
        return 0
    if a.manifest:
        for row in manifest_rows():
            print(json.dumps(row))
        return 0
    if a.smoke:
        return smoke()
    u = unit_by_id(a.unit)
    path = result_path(u["id"])
    if os.path.exists(path):
        print(f"{u['id']}: result exists, skipped")
        return 0
    t0 = time.time()
    rc = run_unit(u, S.INSTANCES, path)
    print(f"{u['id']}: {'done' if rc == 0 else 'CHECKS FAILED (see .FAILED.json)'} in {time.time() - t0:.1f} s",
          flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
