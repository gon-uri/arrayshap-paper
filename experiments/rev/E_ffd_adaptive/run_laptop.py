"""The laptop part of item E: unit tests, V1 and V2 (gates), then the 55 stage-1 units, then collect.

    .venv/bin/python experiments/rev/E_ffd_adaptive/run_laptop.py --detach      # from the project root
    .venv/bin/python experiments/rev/E_ffd_adaptive/run_laptop.py --status

``--detach`` starts this script again in its own session (setsid) under ``caffeinate -is`` (macOS;
idle and system sleep prevented while it runs, NOT a closed lid) with output in
``results/laptop.log``.  At most 3 unit processes at a time, one thread each.  Units whose result
file exists are skipped, so an interrupted run is resumed by starting it again.  The child
environment is set here (macOS strips DYLD_* from processes started through system binaries such
as caffeinate, so it is re-exported for every child).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
PY = os.path.join(ROOT, ".venv", "bin", "python")
RESULTS = os.path.join(HERE, "results")
LOG = os.path.join(RESULTS, "laptop.log")
STATUS = os.path.join(RESULTS, "laptop_status.json")
MAX_PROCS = 3


def child_env() -> dict:
    env = dict(os.environ)
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS",
              "NUMEXPR_NUM_THREADS"):
        env[v] = "1"
    if sys.platform == "darwin":
        env["DYLD_LIBRARY_PATH"] = os.path.join(ROOT, ".venv", "lib", "python3.12", "site-packages", "sklearn",
                                                ".dylibs")
    return env


def log(msg: str) -> None:
    print(time.strftime("%Y-%m-%d %H:%M:%S"), msg, flush=True)


def status(**kw) -> None:
    os.makedirs(RESULTS, exist_ok=True)
    tmp = STATUS + f".tmp{os.getpid()}"
    with open(tmp, "w") as fh:
        json.dump(dict(kw, pid=os.getpid(), time=time.time()), fh)
    os.replace(tmp, STATUS)


def run_units(ids: list[str], env: dict) -> dict:
    """Run units, at most MAX_PROCS at a time; returns {id: exit code}."""
    pending, running, done = list(ids), {}, {}
    while pending or running:
        while pending and len(running) < MAX_PROCS:
            uid = pending.pop(0)
            lf = open(os.path.join(RESULTS, "logs", f"{uid}.log"), "w")
            p = subprocess.Popen([PY, os.path.join(HERE, "run_units.py"), "--unit", uid], cwd=ROOT, env=env,
                                 stdout=lf, stderr=subprocess.STDOUT)
            running[p.pid] = (uid, p, lf, time.time())
            log(f"start {uid}")
        time.sleep(1.0)
        for pid in list(running):
            uid, p, lf, t0 = running[pid]
            rc = p.poll()
            if rc is not None:
                lf.close()
                done[uid] = rc
                del running[pid]
                log(f"end {uid} exit {rc} ({time.time() - t0:.0f} s)")
                status(phase="units", done=len(done), failed=sum(v != 0 for v in done.values()), total=len(ids))
    return done


def main_run() -> int:
    env = child_env()
    os.makedirs(os.path.join(RESULTS, "logs"), exist_ok=True)
    sys.path.insert(0, HERE)
    import run_units as RU

    status(phase="tests")
    log("unit tests")
    rc = subprocess.run([PY, "-m", "pytest", "-q", "-p", "no:cacheprovider", os.path.join(HERE, "tests")],
                        cwd=ROOT, env=env).returncode
    if rc != 0:
        log("unit tests failed: stop")
        status(phase="stopped", reason="tests failed")
        return 1
    status(phase="validation")
    done = run_units(["v1_wvg", "v2_airport"], env)
    passed = {}
    for uid in ("v1_wvg", "v2_airport"):
        try:
            with open(RU.result_path(uid)) as fh:
                passed[uid] = bool(json.load(fh).get("passed"))
        except (OSError, ValueError):
            passed[uid] = False
    log(f"validation exit codes {done}, passed {passed}")
    if not all(passed.values()):
        log("a validation gate failed: stage 1 is not started")
        status(phase="stopped", reason=f"validation: {passed}")
        return 1
    ids = [u["id"] for u in sorted((u for u in RU.all_units() if u["stage"] == "s1"), key=lambda u: -u["est"])]
    status(phase="units", done=0, failed=0, total=len(ids))
    done = run_units(ids, env)
    failed = [k for k, v in done.items() if v != 0]
    log(f"stage 1 finished: {len(done) - len(failed)} ok, failed {failed}")
    subprocess.run([PY, os.path.join(HERE, "collect.py")], cwd=ROOT, env=env)
    status(phase="finished", failed=failed)
    return 0 if not failed else 1


def detach() -> int:
    os.makedirs(RESULTS, exist_ok=True)
    cmd = [PY, os.path.abspath(__file__), "--run"]
    if sys.platform == "darwin":
        cmd = ["/usr/bin/caffeinate", "-is"] + cmd
    with open(LOG, "a") as out:
        p = subprocess.Popen(cmd, cwd=ROOT, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                             start_new_session=True)
    print(f"started pid {p.pid} (own session); log {os.path.relpath(LOG, ROOT)}")
    return 0


def main() -> int:
    a = argparse.ArgumentParser()
    g = a.add_mutually_exclusive_group(required=True)
    g.add_argument("--detach", action="store_true")
    g.add_argument("--run", action="store_true")
    g.add_argument("--status", action="store_true")
    args = a.parse_args()
    if args.detach:
        return detach()
    if args.status:
        print(open(STATUS).read() if os.path.exists(STATUS) else "no status yet")
        return 0
    return main_run()


if __name__ == "__main__":
    sys.exit(main())
