#!/usr/bin/env python
"""Fake item for the pool runner's tests: units that sleep, allocate memory, die, fail or block.

Results go to $DUMMY_OUT (required).  $DUMMY_MODE=long makes every unit sleep 30 s.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time

OUT = os.environ.get("DUMMY_OUT", "")
LONG = os.environ.get("DUMMY_MODE") == "long"

UNITS = {
    #  id           mem_gb threads est   where     tier  behaviour
    "ok_a":        (0.5, 1, 2, "cluster", 2, "alloc"),
    "ok_b":        (0.5, 2, 2, "cluster", 2, "sleep"),
    "big":         (3.0, 1, 3, "cluster", 2, "sleep"),
    "oom_once":    (0.5, 1, 1, "cluster", 2, "oom_once"),
    "fail":        (0.2, 1, 1, "cluster", 2, "fail"),
    "block":       (0.2, 1, 1, "cluster", 2, "block"),
    "small_1":     (1.0, 1, 1, "cluster", 2, "sleep"),
    "small_2":     (1.0, 1, 1, "cluster", 2, "sleep"),
    "laptop_only": (0.1, 1, 1, "laptop", 2, "sleep"),
    "tier6":       (0.1, 1, 1, "cluster", 6, "sleep"),
}


def result_path(uid: str) -> str:
    return os.path.join(OUT, f"{uid}.json")


def manifest() -> None:
    for uid, (mem, thr, est, where, tier, _) in UNITS.items():
        print(json.dumps(dict(unit=uid, mem_gb=mem, threads=thr, est_seconds=30 if LONG else est,
                              where=where, tier=tier, result=result_path(uid))))


def run(uid: str) -> int:
    mem, thr, est, where, tier, kind = UNITS[uid]
    path = result_path(uid)
    if os.path.exists(path):
        return 0
    t0 = time.time()
    if LONG:
        time.sleep(30)
    elif kind == "alloc":
        buf = bytearray(300 * 2**20)          # 300 MB, touched
        for i in range(0, len(buf), 4096):
            buf[i] = 1
        time.sleep(1.0)
    elif kind == "sleep":
        time.sleep(1.0)
    elif kind == "oom_once":
        marker = os.path.join(OUT, "oom_once.died")
        if not os.path.exists(marker):
            open(marker, "w").close()
            os.kill(os.getpid(), signal.SIGKILL)     # what the kernel's OOM killer does
        time.sleep(0.5)
    elif kind == "fail":
        raise RuntimeError("deliberate failure")
    elif kind == "block":
        print("input missing: blocked")
        return 3
    rec = dict(unit=uid, start=t0, end=time.time(), omp=os.environ.get("OMP_NUM_THREADS"),
               lock_dir=os.environ.get("REV_LOCK_DIR"))
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as fh:
        json.dump(rec, fh)
    os.replace(tmp, path)
    return 0


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", action="store_true")
    p.add_argument("--list", action="store_true")
    p.add_argument("--unit")
    a = p.parse_args()
    if not OUT:
        print("DUMMY_OUT not set", file=sys.stderr)
        return 2
    os.makedirs(OUT, exist_ok=True)
    if a.manifest:
        manifest()
        return 0
    if a.list:
        print("\n".join(UNITS))
        return 0
    return run(a.unit)


if __name__ == "__main__":
    sys.exit(main())
