#!/usr/bin/env python
"""One pool runner for the units of every item.

    python experiments/rev/cluster/pool_runner.py A_design_weights C_kernel_large \
        [--tiers 2] [--where cluster] [--max-mem-gb 140] [--max-threads 32] [--max-hours 23.5]

Run from the project root (job_pool.sh does it inside a Slurm job).  What it does:

* reads the manifest of every item named on the command line
  (``python experiments/rev/<item>/run_units.py --manifest``: one JSON object per line with
  ``unit, mem_gb, threads, est_seconds, where, tier, result``), keeps the units whose ``where``
  and ``tier`` are selected, and orders them by tier, then longest first;
* skips a unit whose result file exists (the result file is the only record of completion), and a
  unit marked failed by an earlier job (``state/failed/``; ``--retry-failed`` clears this);
* admits a unit only while the sum of declared memory stays <= ``--max-mem-gb`` and the sum of
  declared threads <= ``--max-threads``, and only if its estimated time (times ``--speed``) ends
  before the deadline; a unit that was first in line but blocked for more than ``--starve-seconds``
  stops the back-filling of smaller units until it fits;
* runs each unit as ``python experiments/rev/<item>/run_units.py --unit ID`` in its own process
  group with ``OMP/OPENBLAS/MKL/VECLIB/NUMEXPR_NUM_THREADS`` = its declared threads, and
  ``REV_LOCK_DIR`` = a node-local folder (``/tmp/rev_locks_<job id>``) for heavy-slot locks;
* claims a unit with a file ``state/claims/<item>__<unit>.claim`` (exclusive create) holding the
  Slurm job id, host and runner pid; a claim whose job is no longer running (``squeue``), or which
  belongs to another runner process of this same job, is stale and is taken over;
* logs every attempt (start, end, wall seconds, peak RSS of the child from ``wait4``, exit status,
  outcome) to ``logs/pool_<job id>.csv``, and the unit's output to ``logs/units/<item>/<unit>.log``;
* a unit that died from memory (SIGKILL / exit 137 / ``MemoryError`` in its log) is retried once,
  alone on the node; the retry counter is a file ``state/retries/<item>__<unit>`` so a resubmission
  does not retry it again; a second memory death, or any other failure, marks it failed;
  exit code 3 means "blocked" (an input is missing): released, not marked failed;
* stops admitting at ``deadline - margin`` and, if units are still running at ``deadline - kill
  margin``, terminates them (their claims are released; they rerun in the next job), then exits 0.

A unit may run twice in a rare race on a stale claim (two jobs taking it over in the same
instant); this costs time only, because units are deterministic and write their result atomically.

``--peak-factor F`` (default 0 = off) admits by an effective memory learned from measured peaks:
for a family (item plus unit id with its ``i<k>``/``s<k>`` fields made anonymous) with at least 3
``ok`` observations of ``peak_rss_gb`` (all ``logs/pool_*.csv`` at start, plus this run), the
effective memory is ``max(1.0, F * max peak + 0.5)``, rounded up to 0.1 GB, not capped by the
declared value (with 1 or 2 observations it only raises a family whose peak exceeded the declared
value); it is capped at ``--max-mem-gb``.  A memory death counts as an observation of twice the
declared memory and stops all charging below declared memory for the rest of the run (also when an
earlier CSV written with the option holds one).  The CSV then gets a last column ``eff_mem_gb``.
Without the option nothing changes.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import re
import signal
import socket
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
               "NUMEXPR_NUM_THREADS")
BLOCKED_EXIT = 3
LOG_FIELDS = ["job_id", "host", "item", "unit", "tier", "mem_gb", "threads", "est_seconds", "attempt",
              "alone", "start", "end", "wall_seconds", "peak_rss_gb", "exit_status", "outcome"]
EFF_FIELD = "eff_mem_gb"              # last column, only with --peak-factor > 0
MIN_OBS = 3                           # observations before a family's effective memory is used
ANON_FIELD = re.compile(r"^([is])\d+$")


def now() -> float:
    return time.time()


def log(msg: str) -> None:
    print(f"[pool {time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


# =========================================================================== jobs and claims
def node_name() -> str:
    """The Slurm node name, or a hash of the host name (no machine or user name in any file)."""
    import hashlib

    return os.environ.get("SLURMD_NODENAME") or "h" + hashlib.sha1(socket.gethostname().encode()).hexdigest()[:10]


def own_job_id() -> str:
    return os.environ.get("SLURM_JOB_ID") or f"local-{node_name()}-{os.getpid()}"


class JobOracle:
    """Is a job (by the id written in a claim) still running?  Slurm ids are checked against
    ``squeue`` (cached for 30 s); local ids ``local-<host>-<pid>`` against the process table when
    the host is this one.  When squeue cannot be asked, a job counts as alive (conservative)."""

    def __init__(self, ttl: float = 30.0) -> None:
        self.ttl, self._t, self._ids = ttl, -1e9, None

    def slurm_ids(self):
        if now() - self._t > self.ttl:
            try:
                out = subprocess.run(["squeue", "-h", "-o", "%i", "-t", "PENDING,RUNNING,CONFIGURING,COMPLETING,SUSPENDED"],
                                     capture_output=True, text=True, timeout=60)
                self._ids = set(out.stdout.split()) if out.returncode == 0 else None
            except (OSError, subprocess.SubprocessError):
                self._ids = None
            self._t = now()
        return self._ids

    def alive(self, job_id: str) -> bool:
        if job_id.startswith("local-"):
            host, pid = job_id[len("local-"):].rsplit("-", 1)
            if host != node_name():
                return True
            return pid_alive(int(pid))
        ids = self.slurm_ids()
        return True if ids is None else job_id.split("_")[0] in ids or job_id in ids


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


class Claims:
    def __init__(self, state_dir: str, job_id: str, oracle: JobOracle) -> None:
        self.dir = os.path.join(state_dir, "claims")
        os.makedirs(self.dir, exist_ok=True)
        self.job_id, self.oracle = job_id, oracle
        self.me = dict(job_id=job_id, host=node_name(), pid=os.getpid())

    def path(self, key: str) -> str:
        return os.path.join(self.dir, f"{key}.claim")

    def read(self, key: str):
        try:
            with open(self.path(key)) as fh:
                return json.load(fh)
        except FileNotFoundError:
            return None
        except (OSError, ValueError):
            return {}          # being written right now: treat as live

    def is_stale(self, c: dict) -> bool:
        if not c or "job_id" not in c:
            return False
        if c["job_id"] == self.job_id:            # an earlier runner process of this same job
            return not (c.get("pid") == os.getpid() and c.get("host") == self.me["host"])
        return not self.oracle.alive(str(c["job_id"]))

    def try_claim(self, key: str) -> bool:
        p = self.path(key)
        c = self.read(key)
        if c is not None:
            if not self.is_stale(c):
                return False
            tomb = f"{p}.stale.{self.job_id}.{os.getpid()}"
            try:
                os.rename(p, tomb)
            except FileNotFoundError:
                return False
            try:
                os.unlink(tomb)
            except OSError:
                pass
        try:
            fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            return False
        with os.fdopen(fd, "w") as fh:
            json.dump(dict(self.me, time=now()), fh)
        return True

    def release(self, key: str) -> None:
        c = self.read(key)
        if c and c.get("job_id") == self.job_id and c.get("pid") == os.getpid():
            try:
                os.unlink(self.path(key))
            except FileNotFoundError:
                pass


# =========================================================================== manifests
def read_manifest(items_dir: str, item: str, python: str) -> list[dict]:
    script = os.path.join(items_dir, item, "run_units.py")
    out = subprocess.run([python, script, "--manifest"], cwd=ROOT, capture_output=True, text=True,
                         timeout=600, env=unit_env(1, None))
    if out.returncode != 0:
        raise RuntimeError(f"{item}: --manifest exited {out.returncode}: {out.stderr[-2000:]}")
    units = []
    for line in out.stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        u = json.loads(line)
        missing = {"unit", "mem_gb", "threads", "est_seconds", "where", "tier", "result"} - set(u)
        if missing:
            raise ValueError(f"{item}: unit {u.get('unit')} lacks {sorted(missing)}")
        u["item"], u["script"] = item, script
        u["key"] = f"{item}__{u['unit']}".replace(os.sep, "_")
        u["result_abs"] = u["result"] if os.path.isabs(u["result"]) else os.path.join(ROOT, u["result"])
        units.append(u)
    return units


def unit_env(threads: int, lock_dir: str | None) -> dict:
    env = dict(os.environ)
    for v in THREAD_VARS:
        env[v] = str(max(1, int(threads)))
    if lock_dir:
        env["REV_LOCK_DIR"] = lock_dir
    env.setdefault("PYTHONUNBUFFERED", "1")
    return env


def tier_ok(u: dict, tiers) -> bool:
    return tiers is None or int(u["tier"]) in tiers


# =========================================================================== state files
def counter_path(state_dir: str, key: str) -> str:
    return os.path.join(state_dir, "retries", key)


def read_counter(state_dir: str, key: str) -> int:
    try:
        return int(open(counter_path(state_dir, key)).read().strip() or 0)
    except (FileNotFoundError, ValueError):
        return 0


def write_counter(state_dir: str, key: str, value: int) -> None:
    p = counter_path(state_dir, key)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = f"{p}.tmp{os.getpid()}"
    with open(tmp, "w") as fh:
        fh.write(str(value))
    os.replace(tmp, p)


def failed_path(state_dir: str, key: str) -> str:
    return os.path.join(state_dir, "failed", f"{key}.json")


def mark_failed(state_dir: str, key: str, info: dict) -> None:
    p = failed_path(state_dir, key)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = f"{p}.tmp{os.getpid()}"
    with open(tmp, "w") as fh:
        json.dump(info, fh)
    os.replace(tmp, p)


def tail(path: str, nbytes: int = 4000) -> str:
    try:
        with open(path, "rb") as fh:
            fh.seek(0, 2)
            fh.seek(max(0, fh.tell() - nbytes))
            return fh.read().decode(errors="replace")
    except OSError:
        return ""


def rss_gb(ru_maxrss: int) -> float:
    return ru_maxrss / 2**30 if sys.platform == "darwin" else ru_maxrss / 2**20


def is_memory_death(status: int, log_tail: str) -> bool:
    if os.WIFSIGNALED(status) and os.WTERMSIG(status) == signal.SIGKILL:
        return True
    if os.WIFEXITED(status) and os.WEXITSTATUS(status) == 137:
        return True
    return "MemoryError" in log_tail or "std::bad_alloc" in log_tail or "Cannot allocate memory" in log_tail


def exit_text(status: int) -> str:
    if os.WIFSIGNALED(status):
        return f"signal:{os.WTERMSIG(status)}"
    return str(os.WEXITSTATUS(status))


# =========================================================================== measured peaks
def family_key(item: str, unit: str) -> str:
    """Item plus unit id with instance and seed fields made anonymous: fields are joined by "__";
    a field ``i<digits>`` becomes ``i#`` and ``s<digits>`` becomes ``s#``; all others (data set,
    model, part, budget index) stay, because memory depends on them."""
    fields = [ANON_FIELD.sub(r"\1#", f) for f in str(unit).split("__")]
    return f"{item}/{'__'.join(fields)}"


def valid_peak(x) -> float | None:
    """A peak in GB, or None when it is not a finite number >= 0 ("nan" parses as a float and
    would make ``max`` meaningless)."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) and v >= 0 else None


def is_memory_death_row(row: dict) -> bool:
    """A CSV row of a memory death: ``oom_retry``, or ``failed`` by SIGKILL / exit 137."""
    return row.get("outcome") == "oom_retry" or (
        row.get("outcome") == "failed" and row.get("exit_status") in (f"signal:{int(signal.SIGKILL)}", "137"))


def read_peaks(log_dir: str, packed_deaths: list | None = None) -> dict[str, list[float]]:
    """family -> peak_rss_gb of every ``ok`` row in ``log_dir/pool_*.csv`` (files with or without
    the ``eff_mem_gb`` column; unreadable rows, and peaks that are not finite numbers >= 0, are
    skipped).  A memory death in a file that has the ``eff_mem_gb`` column (written by a run with
    the option on) is appended to ``packed_deaths`` as ``file: item/unit``."""
    obs: dict[str, list[float]] = {}
    for path in sorted(glob.glob(os.path.join(log_dir, "pool_*.csv"))):
        try:
            with open(path, newline="") as fh:
                reader = csv.DictReader(fh)
                packed = EFF_FIELD in (reader.fieldnames or ())
                for row in reader:
                    if not row.get("item") or not row.get("unit"):
                        continue
                    if packed and packed_deaths is not None and is_memory_death_row(row):
                        packed_deaths.append(f"{os.path.basename(path)}: {row['item']}/{row['unit']}")
                    if row.get("outcome") != "ok":
                        continue
                    peak = valid_peak(row.get("peak_rss_gb"))
                    if peak is None:
                        continue
                    obs.setdefault(family_key(row["item"], row["unit"]), []).append(peak)
        except (OSError, csv.Error, UnicodeDecodeError) as e:
            log(f"peak observations: cannot read {os.path.basename(path)}: {e}")
    return obs


def effective_mem(declared: float, peaks, factor: float) -> float:
    """Memory to admit a unit with.  ``e = max(1.0, factor * max(peaks) + 0.5)`` rounded UP to
    0.1 GB.  With ``factor <= 0`` or no observation: declared.  With fewer than MIN_OBS
    observations: declared, raised to ``e`` when a peak exceeded the declared value (raising is
    always safe, so one observation suffices).  Otherwise ``e``, not capped by the declared value."""
    declared = float(declared)
    peaks = [p for p in peaks if valid_peak(p) is not None]
    if factor <= 0 or not peaks:
        return declared
    top = max(peaks)
    e = max(1.0, math.ceil(round((factor * top + 0.5) * 10, 6)) / 10)
    if len(peaks) < MIN_OBS:
        return max(declared, e) if top > declared else declared
    return e


# =========================================================================== deadline
def slurm_deadline() -> float | None:
    jid = os.environ.get("SLURM_JOB_ID")
    if not jid:
        return None
    try:
        out = subprocess.run(["squeue", "-h", "-j", jid, "-o", "%e"], capture_output=True, text=True, timeout=60)
        s = out.stdout.strip()
        if out.returncode == 0 and s and s not in ("N/A", "Unknown"):
            return time.mktime(time.strptime(s, "%Y-%m-%dT%H:%M:%S"))
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    return None


# =========================================================================== the pool
class Pool:
    def __init__(self, args) -> None:
        self.a = args
        self.state = args.state_dir
        self.job_id = own_job_id()
        self.host = node_name()
        self.claims = Claims(self.state, self.job_id, JobOracle())
        self.lock_dir = os.path.join(args.local_tmp, f"rev_locks_{self.job_id}")
        os.makedirs(self.lock_dir, exist_ok=True)
        os.makedirs(args.log_dir, exist_ok=True)
        self.csv_path = os.path.join(args.log_dir, f"pool_{self.job_id}.csv")
        self.running: dict[int, dict] = {}       # pid -> unit record
        self.done_here: set[str] = set()        # keys finished, failed or blocked in this job
        self.stop = False
        t0 = now()
        dl = slurm_deadline()
        self.deadline = min(x for x in (dl, t0 + 3600 * args.max_hours) if x is not None)
        self.blocked_since: dict[str, float] = {}
        self.counts = dict(ok=0, failed=0, oom_retry=0, blocked=0, killed_deadline=0, no_result=0)
        self.factor = float(getattr(args, "peak_factor", 0.0) or 0.0)
        self.safe = False                       # after a memory death: never admit below declared
        packed_deaths: list[str] = []
        self.peaks: dict[str, list[float]] = read_peaks(args.log_dir, packed_deaths) if self.factor > 0 else {}
        if packed_deaths:
            self.safe = True
            log(f"peak factor: {len(packed_deaths)} memory deaths in earlier runs with the option (first: "
                f"{packed_deaths[0]}); no unit is admitted below its declared memory (move that CSV out of "
                f"the log folder once understood)")
        self.log_fields = LOG_FIELDS + [EFF_FIELD] if self.factor > 0 else LOG_FIELDS

    # ---------------------------------------------------------------- bookkeeping
    def write_log(self, rec: dict) -> None:
        new = not os.path.exists(self.csv_path) or os.path.getsize(self.csv_path) == 0
        fields = self.log_fields
        if not new:                  # appending (e.g. a requeued job): keep the file's own columns
            with open(self.csv_path, newline="") as fh:
                fields = next(csv.reader(fh), None) or fields
        with open(self.csv_path, "a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            if new:
                w.writeheader()
            w.writerow({k: rec.get(k, "") for k in fields})

    def mem_of(self, u: dict) -> float:
        """Memory a unit is charged with now: declared when the option is off; otherwise the
        effective memory of its family (at least the declared one after a memory death), capped at
        --max-mem-gb so that a family whose estimate outgrows the node still runs, alone."""
        decl = float(u["mem_gb"])
        if self.factor <= 0:
            return decl
        fam = u.get("_family")
        if fam is None:
            fam = u["_family"] = family_key(u["item"], u["unit"])
        eff = effective_mem(decl, self.peaks.get(fam, ()), self.factor)
        if self.safe:
            eff = max(eff, decl)
        return min(eff, max(decl, float(self.a.max_mem_gb)))

    def used(self) -> tuple[float, int]:
        if self.factor <= 0:
            mem = sum(float(r["mem_gb"]) for r in self.running.values())
        else:
            # a running unit is charged the larger of what it was admitted with and its family's
            # current estimate, so a memory death re-charges the siblings already running
            mem = sum(max(float(r[EFF_FIELD]), self.mem_of(r)) for r in self.running.values())
        return mem, sum(int(r["threads"]) for r in self.running.values())

    def alone_running(self) -> bool:
        return any(r.get("alone") for r in self.running.values())

    # ---------------------------------------------------------------- one unit
    def launch(self, u: dict, alone: bool) -> None:
        log_path = os.path.join(self.a.log_dir, "units", u["item"], f"{u['unit']}.log".replace(os.sep, "_"))
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        fh = open(log_path, "ab")
        fh.write(f"\n=== job {self.job_id} host {self.host} start {time.strftime('%Y-%m-%d %H:%M:%S')}"
                 f" alone={alone}\n".encode())
        fh.flush()
        cmd = [self.a.python, u["script"], "--unit", str(u["unit"])]
        p = subprocess.Popen(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                             env=unit_env(u["threads"], self.lock_dir), start_new_session=True)
        fh.close()
        eff = self.mem_of(u)
        rec = dict(u, pid=p.pid, start=now(), alone=alone, log_path=log_path,
                   attempt=read_counter(self.state, u["key"]) + 1)
        rec[EFF_FIELD] = eff
        self.running[p.pid] = rec
        mem_txt = f"{u['mem_gb']} GB" if eff == float(u["mem_gb"]) else f"{eff:.1f} GB (declared {float(u['mem_gb']):.1f})"
        log(f"start {u['key']} pid {p.pid} mem {mem_txt} threads {u['threads']}"
            f"{' ALONE' if alone else ''} (in use: {self.used()[0]:.1f} GB, {self.used()[1]} threads)")

    def finish(self, pid: int, status: int, ru) -> None:
        r = self.running.pop(pid)
        end = now()
        key = r["key"]
        txt = tail(r["log_path"])
        ok_exit = os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0
        mem_death = False
        if r.get("killed"):
            outcome = "killed_deadline"
        elif ok_exit and os.path.exists(r["result_abs"]):
            outcome = "ok"
        elif ok_exit:
            outcome = "no_result"
        elif os.WIFEXITED(status) and os.WEXITSTATUS(status) == BLOCKED_EXIT:
            outcome = "blocked"
        elif is_memory_death(status, txt):
            mem_death = True
            n = read_counter(self.state, key)
            if n < 1:
                write_counter(self.state, key, n + 1)
                outcome = "oom_retry"
            else:
                outcome = "failed"
        else:
            outcome = "failed"
        self.write_log(dict(r, job_id=self.job_id, host=self.host, end=f"{end:.1f}", start=f"{r['start']:.1f}",
                            wall_seconds=f"{end - r['start']:.1f}", peak_rss_gb=f"{rss_gb(ru.ru_maxrss):.3f}",
                            exit_status=exit_text(status), outcome=outcome, alone=int(bool(r.get("alone")))))
        self.counts[outcome] = self.counts.get(outcome, 0) + 1
        if self.factor > 0 and (outcome == "ok" or mem_death):
            # a memory death counts as at least twice the declared memory, so that the family is
            # not packed tightly again in this run
            peak = rss_gb(ru.ru_maxrss)
            if mem_death:
                peak = max(peak, 2.0 * float(r["mem_gb"]))
            if valid_peak(peak) is not None:
                self.peaks.setdefault(family_key(r["item"], r["unit"]), []).append(peak)
            if mem_death and not self.safe:
                # the kernel kills the largest process, not necessarily the family that was packed
                # too tightly: from now on no unit is charged below its declared memory
                self.safe = True
                log(f"peak factor: memory death of {key}; from now on no unit is admitted below its declared memory")
        if outcome in ("failed", "no_result"):
            mark_failed(self.state, key, dict(job_id=self.job_id, exit_status=exit_text(status), outcome=outcome,
                                              time=end, log=os.path.relpath(r["log_path"], ROOT)))
        if outcome != "oom_retry":
            self.done_here.add(key)
        self.claims.release(key)
        log(f"end {key} {outcome} exit {exit_text(status)} wall {end - r['start']:.1f}s peak {rss_gb(ru.ru_maxrss):.2f} GB")

    def reap(self, block: bool = False) -> None:
        """Collect finished units (only our own unit pids are waited for, so that other children,
        such as squeue, are left to their own callers)."""
        while self.running:
            got = False
            for pid in list(self.running):
                try:
                    wpid, status, ru = os.wait4(pid, os.WNOHANG)
                except ChildProcessError:
                    self.running.pop(pid, None)
                    continue
                if wpid == pid:
                    self.finish(pid, status, ru)
                    got = True
            if got or not block:
                return
            time.sleep(0.1)

    def terminate_all(self, why: str) -> None:
        if not self.running:
            return
        log(f"terminating {len(self.running)} running units: {why}")
        for pid, r in self.running.items():
            r["killed"] = True
            try:
                os.killpg(pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        t0 = now()
        while self.running and now() - t0 < self.a.term_grace:
            self.reap()
            time.sleep(0.2)
        for pid in list(self.running):
            try:
                os.killpg(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        while self.running:
            self.reap(block=True)

    # ---------------------------------------------------------------- selection
    def eligible(self, u: dict) -> bool:
        key = u["key"]
        if key in self.done_here or any(r["key"] == key for r in self.running.values()):
            return False
        if os.path.exists(u["result_abs"]):
            self.done_here.add(key)
            return False
        if os.path.exists(failed_path(self.state, key)):
            self.done_here.add(key)
            return False
        return True

    def run(self, units: list[dict]) -> int:
        units = sorted(units, key=lambda u: (int(u["tier"]), -float(u["est_seconds"])))
        if self.factor > 0:
            self.log_families(units)
        # by declared memory only: an effective memory is capped at --max-mem-gb (see mem_of)
        too_big = [u for u in units if float(u["mem_gb"]) > self.a.max_mem_gb
                   or int(u["threads"]) > self.a.max_threads]
        for u in too_big:
            eff_txt = "" if self.mem_of(u) == float(u["mem_gb"]) else f", effective {self.mem_of(u):.1f} GB"
            log(f"never admitted (declares {u['mem_gb']} GB / {u['threads']} threads{eff_txt}): {u['key']}")
            self.done_here.add(u["key"])
        stop_admit = self.deadline - self.a.margin_seconds
        kill_at = self.deadline - self.a.kill_margin_seconds
        log(f"job {self.job_id} on {self.host}: {len(units)} units selected; limits {self.a.max_mem_gb} GB, "
            f"{self.a.max_threads} threads; admission stops at {time.strftime('%H:%M:%S', time.localtime(stop_admit))}")

        def on_term(signum, frame):
            self.stop = True
        signal.signal(signal.SIGTERM, on_term)
        signal.signal(signal.SIGINT, on_term)

        while True:
            self.reap()
            if self.stop:
                self.terminate_all("signal received")
                break
            if now() >= kill_at:
                self.terminate_all("deadline")
                break
            pending = [u for u in units if self.eligible(u)]
            if not pending and not self.running:
                break
            if now() < stop_admit and not self.alone_running():
                self.admit(pending, stop_admit)
            if not self.running:
                # nothing could start: every remaining unit is claimed by a live job, or none fits in time
                startable = [u for u in pending if self.fits_time(u, stop_admit)]
                if not startable:
                    log("no remaining unit fits before the deadline")
                    break
                if all(not self.claimable(u["key"]) for u in startable):
                    log(f"the {len(startable)} remaining units are claimed by other running jobs")
                    break
                time.sleep(self.a.poll_seconds * 5)
            time.sleep(self.a.poll_seconds)
        log(f"exit: {self.counts}")
        try:
            os.rmdir(self.lock_dir)
        except OSError:
            pass
        return 0

    def log_families(self, units: list[dict], limit: int = 40) -> None:
        """One line per family of the selected units whose effective memory differs from the declared one."""
        fams: dict[str, dict] = {}
        for u in units:
            fams.setdefault(family_key(u["item"], u["unit"]), u)
        diff = []
        for fam, u in sorted(fams.items()):
            eff, decl = self.mem_of(u), float(u["mem_gb"])
            if eff != decl:
                peaks = self.peaks.get(fam, [])
                diff.append(f"family {fam}: {len(peaks)} observations, max peak {max(peaks):.2f} GB, "
                            f"effective {eff:.1f} GB (declared {decl:.1f})")
        log(f"peak factor {self.factor}: {sum(len(v) for v in self.peaks.values())} observations of "
            f"{len(self.peaks)} families; {len(diff)} of {len(fams)} selected families admitted by measured peaks")
        for line in diff[:limit]:
            log(line)
        if len(diff) > limit:
            log(f"... and {len(diff) - limit} more families")

    def claimable(self, key: str) -> bool:
        c = self.claims.read(key)
        return c is None or self.claims.is_stale(c)

    def fits_time(self, u: dict, stop_admit: float) -> bool:
        return now() + float(u["est_seconds"]) * self.a.speed <= self.deadline - self.a.kill_margin_seconds \
            and now() < stop_admit

    def admit(self, pending: list[dict], stop_admit: float) -> None:
        head_blocked = False
        for u in pending:
            key = u["key"]
            if not self.fits_time(u, stop_admit):
                continue
            alone = read_counter(self.state, key) >= 1
            mem, thr = self.used()
            if alone:
                fits = not self.running
            else:
                fits = mem + self.mem_of(u) <= self.a.max_mem_gb and thr + int(u["threads"]) <= self.a.max_threads
            if not fits:
                first = self.blocked_since.setdefault(key, now())
                if alone or now() - first > self.a.starve_seconds:
                    head_blocked = True       # reserve the node for this unit: no more back-filling
                    break
                continue
            if not self.claims.try_claim(key):
                continue
            if os.path.exists(u["result_abs"]):         # finished elsewhere meanwhile
                self.claims.release(key)
                self.done_here.add(key)
                continue
            self.blocked_since.pop(key, None)
            self.launch(u, alone)
            if alone:
                break
        _ = head_blocked


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("items", nargs="+", help="item folders under --items-dir, e.g. A_design_weights")
    p.add_argument("--tiers", default="", help="comma-separated tiers to run (default: all)")
    p.add_argument("--where", default="cluster", help="run units whose 'where' equals this (default cluster)")
    p.add_argument("--max-mem-gb", type=float, default=140.0)
    p.add_argument("--max-threads", type=int, default=int(os.environ.get("SLURM_CPUS_ON_NODE", 0)) or min(32, os.cpu_count() or 1))
    p.add_argument("--max-hours", type=float, default=24.0, help="own limit if there is no Slurm deadline")
    p.add_argument("--margin-seconds", type=float, default=900.0, help="stop admitting this long before the deadline")
    p.add_argument("--kill-margin-seconds", type=float, default=300.0, help="terminate running units this long before it")
    p.add_argument("--term-grace", type=float, default=60.0)
    p.add_argument("--speed", type=float, default=1.0, help="multiplier of est_seconds (cluster seconds per laptop second)")
    p.add_argument("--starve-seconds", type=float, default=900.0)
    p.add_argument("--poll-seconds", type=float, default=1.0)
    p.add_argument("--peak-factor", type=float, default=0.0,
                   help="admit by F x the largest measured peak of the unit's family (+0.5 GB, at least 1 GB) once "
                        "it has 3 ok observations in logs/pool_*.csv or this run; 0 (default) = declared memory; "
                        "otherwise at least 1")
    p.add_argument("--retry-failed", action="store_true", help="clear failed markers of the selected units first")
    p.add_argument("--dry-run", action="store_true", help="print the selected units and exit")
    p.add_argument("--items-dir", default=os.path.join(ROOT, "experiments", "rev"))
    p.add_argument("--state-dir", default=os.path.join(HERE, "state"))
    p.add_argument("--log-dir", default=os.path.join(HERE, "logs"))
    p.add_argument("--local-tmp", default=os.environ.get("REV_LOCAL_TMP", "/tmp"))
    p.add_argument("--python", default=sys.executable)
    a = p.parse_args(argv)
    if a.peak_factor != 0 and not a.peak_factor >= 1.0:
        p.error(f"--peak-factor must be 0 (off) or at least 1, not {a.peak_factor}")
    a.max_threads = min(a.max_threads, 32)
    a.tier_set = {int(t) for t in a.tiers.split(",") if t.strip()} or None
    return a


def main(argv=None) -> int:
    a = parse_args(argv)
    units = []
    for item in a.items:
        units += [u for u in read_manifest(a.items_dir, item, a.python) if u["where"] == a.where and tier_ok(u, a.tier_set)]
    if a.retry_failed:
        for u in units:
            for p in (failed_path(a.state_dir, u["key"]), counter_path(a.state_dir, u["key"])):
                if os.path.exists(p):
                    os.unlink(p)
    if a.dry_run:
        todo = [u for u in units if not os.path.exists(u["result_abs"])]
        for u in todo:
            print(json.dumps({k: u[k] for k in ("item", "unit", "tier", "mem_gb", "threads", "est_seconds")}))
        print(f"{len(todo)} of {len(units)} selected units without a result; "
              f"{sum(float(u['est_seconds']) * int(u['threads']) for u in todo) / 3600:.1f} core-hours declared")
        return 0
    return Pool(a).run(units)


if __name__ == "__main__":
    sys.exit(main())
