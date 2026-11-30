#!/usr/bin/env python
"""The GPU work of item F, in the order, resumable across chained jobs.

    python gpu_runner.py runlist                 # print the run list from the calibration (no GPU work)
    python gpu_runner.py run --hours 23.5        # inside job_gpu.sh: run units until the deadline
    F_CALIB=l40s F_ORDER=text_first python gpu_runner.py run --hours 12   # job_gpu_f2.sh

Order: F1-image (30 images x 4 chunks, then the V5 model check), then the
image games of the run list in priority order (4 chunks, then V6), then the VLM's cache is deleted and
the text games of the run list follow (language model fetched on demand). The run list and the VLM
precision come from ``results/units/calib/calib.json`` (``run_units.runlist``: the longest prefix of the
priority order that fits 22 GPU-hours with 10 % margin; switch to bfloat16 for the VLM only by that
timing rule).

Each unit runs as ``run_units.py --unit ID`` in its own process (a crash loses one unit) with
``F_MANAGE_MODELS=1``; a finished unit is skipped (its result file is the only record), so resubmitting
the job continues. A unit is started only if its estimate x 1.3 ends before the job's deadline. F2 cap:
the wall seconds of the calibration and of every F2 unit are added in ``state/f2_ledger.json``; an F2
unit whose estimate would take the ledger beyond 22 h is not started (its game is "not completed"). A
failed unit is retried once (``state/retries``); a second failure leaves its game incomplete.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
FDIR = os.path.dirname(HERE)
sys.path.insert(0, FDIR)
import fcommon as F  # noqa: E402

STATE = os.path.join(F.UNITS, "gpu", "state")
LEDGER = os.path.join(STATE, "f2_ledger.json")
UNIT_LOGS = os.path.join(F.UNITS, "gpu", "unit_logs")
ATTEMPTS = os.path.join(F.UNITS, "gpu", "attempts.csv")


def log(msg: str) -> None:
    print(f"[gpu {time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def load_calib() -> dict:
    import run_units as R
    c = R.calib()
    if c is None:
        raise SystemExit("calibration missing: run the calibration job first (job_calib.sh)")
    return c


def order() -> str:
    """``F_ORDER``: "image_first" (default, the RTX 2000 job) or "text_first" (the L40S
    job: F2 only, text games, then the language model's cache is deleted, then the image games)."""
    o = os.environ.get("F_ORDER", "image_first")
    if o not in ("image_first", "text_first"):
        raise SystemExit(f"F_ORDER={o!r}: expected image_first or text_first")
    return o


def f2_units(fam: str, g: int) -> list[str]:
    return [f"enum__{fam}__g{g:02d}__c{k}" for k in range(4)] + [f"v6__{fam}__g{g:02d}"]


def plan_text_first(c: dict) -> list[str]:
    """A23: no F1-image unit (the RTX 2000 job enumerates F1-image); the text games of the run list in
    priority order (listed twice: the second pass retries a unit that failed once), the deletion of the
    language model, then the image games of the run list in priority order (also twice)."""
    games = [tuple(x) for x in c["runlist"]["games"]]
    txt = [u for fam, g in games if fam == "f2_text" for u in f2_units(fam, g)]
    img = [u for fam, g in games if fam == "f2_image" for u in f2_units(fam, g)]
    return txt + txt + ["@delete_lm"] + img + img


def plan(c: dict) -> list[str]:
    if order() == "text_first":
        return plan_text_first(c)
    rl = c["runlist"]
    out = [f"enum__f1_image__g{g:02d}__c{k}" for g in range(30) for k in range(4)]
    out.append("v5img__f1_image__g00")
    games = [tuple(x) for x in rl["games"]]
    for fam, g in games:
        if fam == "f2_image":
            out += [f"enum__f2_image__g{g:02d}__c{k}" for k in range(4)] + [f"v6__f2_image__g{g:02d}"]
    out.append("@delete_vlm")
    for fam, g in games:
        if fam == "f2_text":
            out += [f"enum__f2_text__g{g:02d}__c{k}" for k in range(4)] + [f"v6__f2_text__g{g:02d}"]
    return out


def ledger() -> dict:
    try:
        with open(LEDGER) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return {}


def add_ledger(uid: str, seconds: float) -> None:
    d = ledger()
    d[uid] = d.get(uid, 0.0) + seconds
    F.write_json_atomic(LEDGER, d)


def f2_hours(c: dict) -> float:
    """F2 GPU hours so far: this calibration, the earlier RTX 2000 calibration when the L40S calibration
    carries it (``prior_f2_seconds``), and every F2 unit in the ledger."""
    return (float(c.get("seconds", 0.0)) + float(c.get("prior_f2_seconds", 0.0)) + sum(ledger().values())) / 3600.0


def est(uid: str) -> float:
    import run_units as R
    kind, fam = uid.split("__")[0], uid.split("__")[1]
    if kind == "enum":
        return R.est_gpu(fam)
    if kind == "v6":
        return R.est_gpu(fam, "v6")
    return 300.0


def unit_cap(uid: str, e: float) -> float:
    """Per-unit wall-clock cap: 1 h for an F1-image chunk; 2.5 x the estimate
    (at least 30 min) for the others."""
    if uid.startswith("enum__f1_image"):
        return 3600.0
    return max(1800.0, 2.5 * e)


def retries(uid: str) -> int:
    p = os.path.join(STATE, "retries", uid)
    try:
        with open(p) as fh:
            return int(fh.read().strip() or 0)
    except (OSError, ValueError):
        return 0


def bump(uid: str) -> None:
    F.write_text_atomic(os.path.join(STATE, "retries", uid), str(retries(uid) + 1))


def attempt_row(**kw) -> None:
    new = not os.path.exists(ATTEMPTS)
    os.makedirs(os.path.dirname(ATTEMPTS), exist_ok=True)
    with open(ATTEMPTS, "a") as fh:
        if new:
            fh.write("job,unit,start,end,wall_seconds,exit,outcome\n")
        fh.write(",".join(str(kw[k]) for k in ("job", "unit", "start", "end", "wall_seconds", "exit", "outcome")) + "\n")


def reserved_hours(c: dict, uid: str, first: str | None = None) -> float:
    """Hours kept free for the text games of the run list that come BEFORE this image game in the
    priority order and are not finished yet. The image games run first (
    VLM first), so without this reservation an overrun of the projections would cut the text games
    (priorities 2, 4, 6) instead of the last image games (priorities 7-9).

    With the text-first order of the L40S job (``first="f2_text"``) the roles swap: a text unit
    keeps free the projected hours of the unfinished image games that precede it in the priority order."""
    import run_units as R
    first = first or ("f2_text" if order() == "text_first" else "f2_image")
    later = "f2_image" if first == "f2_text" else "f2_text"
    p = uid.split("__")
    if p[0] not in ("enum", "v6") or p[1] != first:
        return 0.0
    rl = c["runlist"]
    prio = {(f, g): i for i, (f, g) in enumerate(F.PRIORITY)}
    me = prio[(first, int(p[2][1:]))]
    ph = rl.get("per_game_hours") or {}
    img_key = "f2_image_bf16" if rl.get("vlm_precision") == "bfloat16" else "f2_image"
    out = 0.0
    for fam, g in (tuple(x) for x in rl["games"]):
        if fam == later and prio[(fam, g)] < me and not os.path.exists(R.result_path(f"v6__{fam}__g{g:02d}")):
            out += float(ph.get(f"{img_key if fam == 'f2_image' else fam}|{g}", 0.0))
    return out


def run(hours: float, margin_min: float = 15.0) -> int:
    import run_units as R
    c = load_calib()
    rl = c["runlist"]
    deadline = time.time() + hours * 3600 - margin_min * 60
    job = os.environ.get("SLURM_JOB_ID", "local")
    os.environ["F_VLM_PRECISION"] = rl["vlm_precision"]      # est() of this process uses the run list's rate
    lm = rl.get("lm_precision", "bfloat16")                  # A23: float32 with the L40S calibration
    os.environ["F_LM_PRECISION"] = lm
    env = dict(os.environ, F_MANAGE_MODELS="1", F_VLM_PRECISION=rl["vlm_precision"], F_LM_PRECISION=lm)
    image_games = [g for f, g in rl["games"] if f == "f2_image"]
    if order() == "text_first" and c.get("setup") != "l40s":
        raise SystemExit("F_ORDER=text_first needs the L40S calibration (F_CALIB=l40s, calib_l40s.json)")
    refused: set[str] = set()                                # units refused by the F2 cap in this run
    log(f"order {order()}; run list {rl['games']} (VLM {rl['vlm_precision']}, LM {lm}, projected "
        f"{rl['projected_hours']:.1f} h); F2 ledger {f2_hours(c):.2f} h")
    for uid in plan(c):
        if uid == "@delete_lm":
            pending = [u for u in plan(c) if u.startswith(("enum__f2_text", "v6__f2_text"))
                       and not os.path.exists(R.result_path(u)) and retries(u) < 2 and u not in refused]
            if pending:
                log(f"text games not finished ({len(pending)} units pending): the image phase waits")
                return 0
            sys.path.insert(0, HERE)
            import fetch
            fetch.delete("qwen35_4b")
            continue
        if uid == "@delete_vlm":
            if os.environ.get("F_HOLD_TEXT") == "1":
                # the text games are
                # held until the precision of the language model is settled (bf16 rounding of about
                # 0.1 to 0.25 in the log-odds was measured in the calibration).
                log("F_HOLD_TEXT=1: image phase done or stopped; the language model phase is held")
                return 0
            done = all(os.path.exists(R.result_path(f"v6__f2_image__g{g:02d}")) or retries(f"v6__f2_image__g{g:02d}") >= 2
                       or _capped(c) for g in image_games)
            if not done:
                log("image games not finished: the language model phase waits")
                return 0
            sys.path.insert(0, HERE)
            import fetch
            fetch.delete("qwen3vl_2b")
            continue
        if os.path.exists(R.result_path(uid)):
            continue
        if retries(uid) >= 2:
            continue
        if os.environ.get("F_ONLY_F1") == "1" and uid.split("__")[1].startswith("f2"):
            # this job enumerates F1-image only; the F2 games run on
            # the larger GPU in float32.
            log("F_ONLY_F1=1: F1-image done or stopped; F2 units are left to the other job")
            return 0
        e = est(uid)
        if time.time() + 1.3 * e > deadline:
            log(f"deadline: {uid} (est {e / 60:.0f} min) not started; resubmit to continue")
            return 0
        is_f2 = uid.split("__")[1].startswith("f2")
        res = reserved_hours(c, uid) if is_f2 else 0.0
        if is_f2 and (f2_hours(c) + e / 3600.0 + res) > F.F2_CAP_HOURS:
            log(f"F2 cap: {uid} not started (ledger {f2_hours(c):.2f} h + {e / 3600:.2f} h + {res:.2f} h reserved "
                f"for higher-priority games of the other family > {F.F2_CAP_HOURS} h)")
            refused.add(uid)
            continue
        os.makedirs(UNIT_LOGS, exist_ok=True)
        t0 = time.time()
        cmd = [sys.executable, os.path.join(FDIR, "run_units.py"), "--unit", uid]
        with open(os.path.join(UNIT_LOGS, f"{uid}.log"), "a") as fh:
            fh.write(f"--- job {job} {F.now_iso()}\n")
            fh.flush()
            try:
                rc = subprocess.run(cmd, env=env, stdout=fh, stderr=subprocess.STDOUT, timeout=unit_cap(uid, e)).returncode
            except subprocess.TimeoutExpired:
                rc = -9
        wall = time.time() - t0
        if is_f2:
            add_ledger(uid, wall)
        outcome = "ok" if rc == 0 else ("blocked" if rc == 3 else "failed")
        attempt_row(job=job, unit=uid, start=round(t0), end=round(time.time()), wall_seconds=round(wall, 1),
                    exit=rc, outcome=outcome)
        log(f"{uid}: {outcome} (exit {rc}) in {wall / 60:.1f} min")
        if outcome == "failed":
            bump(uid)
        elif outcome == "blocked":
            log(f"{uid} blocked: stopping (see its log)")
            return 0
    log("plan finished")
    return 0


def _capped(c: dict) -> bool:
    return f2_hours(c) >= F.F2_CAP_HOURS


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["runlist", "run", "plan"])
    ap.add_argument("--hours", type=float, default=23.5)
    a = ap.parse_args(argv)
    if a.cmd == "runlist":
        c = load_calib()
        print(json.dumps(c["runlist"], indent=1))
        return 0
    if a.cmd == "plan":
        for u in plan(load_calib()):
            print(u)
        return 0
    return run(a.hours)


if __name__ == "__main__":
    raise SystemExit(main())
