#!/usr/bin/env python
"""The GPU work of item Y, in a fixed order, resumable across jobs (pattern of F's slurm/gpu_runner.py).

    python gpu_runner_y.py plan                  # print the plan (no work)
    python gpu_runner_y.py run --hours 11.9      # inside job_y_gpu.sh: run units until the deadline

Order: select__image (the fresh names and hashes are written and flushed to disk before any model call on
them), g0__image (F's image game 0 rebuilt; a failure stops the job
scored), then enum__f1_image__gNN__cK for NN = 30..89, K = 0..3. Each unit runs as
``run_units.py --unit ID`` in its own process (a crash loses one unit) with ``Y_MANAGE_MODELS=1``; a
finished unit is skipped (its result file is the only record). A unit starts only if its estimate x 1.3
ends before the deadline. A failed unit is retried once (state/retries); a blocked unit (exit 3) stops the
job. Per-unit cap: 1 h for a chunk (F's), 30 min for the others.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
YDIR = os.path.dirname(HERE)
sys.path.insert(0, YDIR)
import y_common as Y  # noqa: E402

F = Y.F
GPU = os.path.join(Y.UNITS, "gpu")
STATE = os.path.join(GPU, "state")
UNIT_LOGS = os.path.join(GPU, "unit_logs")
ATTEMPTS = os.path.join(GPU, "attempts.csv")
EST = {"select__image": 600.0, "g0__image": 300.0, "enum": 125.0}


def log(msg: str) -> None:
    print(f"[y-gpu {time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def plan() -> list[str]:
    out = ["select__image", "g0__image"]
    out += [f"enum__f1_image__g{g:02d}__c{k}" for g in Y.IMAGE_INSTANCES for k in range(F.FAMILIES["f1_image"]["chunks"])]
    return out


def result_path(uid: str) -> str:
    sys.path.insert(0, YDIR)
    import importlib.util
    spec = importlib.util.spec_from_file_location("y_run_units", os.path.join(YDIR, "run_units.py"))
    if "y_run_units" not in sys.modules:
        m = importlib.util.module_from_spec(spec)
        sys.modules["y_run_units"] = m
        spec.loader.exec_module(m)
    return sys.modules["y_run_units"].result_path(uid)


def est(uid: str) -> float:
    return EST.get(uid, EST["enum"])


def cap(uid: str) -> float:
    return 3600.0 if uid.startswith("enum__") else 1800.0


def retries(uid: str) -> int:
    try:
        with open(os.path.join(STATE, "retries", uid)) as fh:
            return int(fh.read().strip() or 0)
    except (OSError, ValueError):
        return 0


def bump(uid: str) -> None:
    F.write_text_atomic(os.path.join(STATE, "retries", uid), str(retries(uid) + 1))


def attempt_row(**kw) -> None:
    new = not os.path.exists(ATTEMPTS)
    os.makedirs(GPU, exist_ok=True)
    with open(ATTEMPTS, "a") as fh:
        if new:
            fh.write("job,unit,start,end,wall_seconds,exit,outcome\n")
        fh.write(",".join(str(kw[k]) for k in ("job", "unit", "start", "end", "wall_seconds", "exit", "outcome")) + "\n")


def run(hours: float, margin_min: float = 15.0) -> int:
    deadline = time.time() + hours * 3600 - margin_min * 60
    job = os.environ.get("SLURM_JOB_ID", "local")
    env = dict(os.environ, Y_MANAGE_MODELS="1")
    log(f"plan of {len(plan())} units; deadline in {hours:.2f} h minus {margin_min:.0f} min")
    for uid in plan():
        if os.path.exists(result_path(uid)):
            continue
        if retries(uid) >= 2:
            log(f"{uid}: failed twice, left missing (reported as missing)")
            continue
        e = est(uid)
        if time.time() + 1.3 * e > deadline:
            log(f"deadline: {uid} (est {e / 60:.1f} min) not started; resubmit to continue")
            return 0
        os.makedirs(UNIT_LOGS, exist_ok=True)
        t0 = time.time()
        cmd = [sys.executable, os.path.join(YDIR, "run_units.py"), "--unit", uid]
        with open(os.path.join(UNIT_LOGS, f"{uid}.log"), "a") as fh:
            fh.write(f"--- job {job} {F.now_iso()}\n")
            fh.flush()
            try:
                rc = subprocess.run(cmd, env=env, stdout=fh, stderr=subprocess.STDOUT, timeout=cap(uid)).returncode
            except subprocess.TimeoutExpired:
                rc = -9
        wall = time.time() - t0
        outcome = "ok" if rc == 0 else ("blocked" if rc == 3 else "failed")
        attempt_row(job=job, unit=uid, start=round(t0), end=round(time.time()), wall_seconds=round(wall, 1),
                    exit=rc, outcome=outcome)
        log(f"{uid}: {outcome} (exit {rc}) in {wall / 60:.1f} min")
        if uid == "select__image" and outcome == "ok":
            with open(Y.SELECTION_LOG) as fh:                 # the record, in the job log too
                for line in fh:
                    if "SELECTION y_image" in line:
                        log(line.strip()[:20000])
        if outcome == "failed":
            bump(uid)
            if uid in ("select__image", "g0__image") and retries(uid) >= 2:
                log(f"{uid} failed twice: stopping before any fresh photograph is scored")
                return 2
        elif outcome == "blocked":
            log(f"{uid} blocked: stopping (see its log)")
            return 0
    log("plan finished")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "plan"])
    ap.add_argument("--hours", type=float, default=11.9)
    a = ap.parse_args(argv)
    if a.cmd == "plan":
        for u in plan():
            print(u)
        return 0
    return run(a.hours)


if __name__ == "__main__":
    raise SystemExit(main())
