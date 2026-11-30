"""Item R: run the units (one per setting; resumable; at most 3 processes).

    .venv/bin/python experiments/rev/R_shift/run.py --list
    .venv/bin/python experiments/rev/R_shift/run.py --unit e3__adult_census__mlp
    caffeinate -is /usr/bin/env DYLD_LIBRARY_PATH=<.venv>/lib/python3.12/site-packages/sklearn/.dylibs \
        OMP_NUM_THREADS=1 .venv/bin/python experiments/rev/R_shift/run.py --all --jobs 3

A unit writes results/units/<key>__rules.csv (and, on table settings, <key>__base.csv) atomically and is
skipped when its files exist.  Children are started through /usr/bin/env with DYLD_LIBRARY_PATH set to the
scikit-learn .dylibs folder of the interpreter's environment (LightGBM for OddSHAP on macOS), found at run
time, and OMP_NUM_THREADS=1.
"""
from __future__ import annotations

import argparse
import glob
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r_lib as R  # noqa: E402


def done(key: str, block: str) -> bool:
    need = [f"{key}__rules.csv"] + ([f"{key}__base.csv"] if block != "e2_large" else [])
    return all(os.path.exists(os.path.join(R.UNITS, f)) for f in need)


def write_atomic(df, path: str) -> None:
    tmp = path + ".tmp"
    df.to_csv(tmp, index=False, float_format="%.17g")
    os.replace(tmp, path)


def run_unit(key: str) -> None:
    import pandas as pd

    s = next(x for x in R.S2.settings() if x["key"] == key)
    if done(key, s["block"]):
        print(f"[R] {key}: done already")
        return
    os.makedirs(R.UNITS, exist_ok=True)
    t0 = time.perf_counter()
    out = R.process_setting(s)
    if s["block"] != "e2_large":
        write_atomic(pd.DataFrame(out["baselines"]), os.path.join(R.UNITS, f"{key}__base.csv"))
    write_atomic(pd.DataFrame(out["rules"]), os.path.join(R.UNITS, f"{key}__rules.csv"))
    print(f"[R] {key}: {len(out['rules'])} rule rows, {len(out['baselines'])} baseline rows, "
          f"{time.perf_counter() - t0:.0f}s", flush=True)


def dylibs() -> str:
    hits = glob.glob(os.path.join(sys.prefix, "lib", "python3*", "site-packages", "sklearn", ".dylibs"))
    return hits[0] if hits else ""


def run_all(jobs: int) -> None:
    order = {"e2_large": 0, "e2_small": 1, "e3": 2}
    todo = [s for s in sorted(R.S2.settings(), key=lambda s: (order[s["block"]], -s["n"])) if not done(s["key"], s["block"])]
    logdir = os.path.join(R.RESULTS, "logs")
    os.makedirs(logdir, exist_ok=True)
    env_args = ["/usr/bin/env", "OMP_NUM_THREADS=1"] + ([f"DYLD_LIBRARY_PATH={dylibs()}"] if dylibs() else [])
    running: list[tuple[str, subprocess.Popen, object]] = []
    failed = []
    while todo or running:
        while todo and len(running) < max(1, min(jobs, 3)):
            s = todo.pop(0)
            fh = open(os.path.join(logdir, f"{s['key']}.log"), "w")
            p = subprocess.Popen(env_args + [sys.executable, os.path.abspath(__file__), "--unit", s["key"]],
                                 stdout=fh, stderr=subprocess.STDOUT, start_new_session=True)
            running.append((s["key"], p, fh))
            print(f"[R] started {s['key']}", flush=True)
        time.sleep(2)
        still = []
        for key, p, fh in running:
            if p.poll() is None:
                still.append((key, p, fh))
            else:
                fh.close()
                print(f"[R] finished {key} (exit {p.returncode})", flush=True)
                if p.returncode:
                    failed.append(key)
        running = still
    print(f"[R] all units processed; failed: {failed}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--unit")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--jobs", type=int, default=3)
    a = ap.parse_args()
    if a.list:
        for s in R.S2.settings():
            print(s["key"], "done" if done(s["key"], s["block"]) else "todo")
    elif a.unit:
        run_unit(a.unit)
    elif a.all:
        run_all(a.jobs)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
