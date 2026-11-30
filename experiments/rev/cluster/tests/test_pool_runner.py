"""Tests of pool_runner.py with a dummy item (fake units that sleep, allocate, die, fail, block).

    .venv/bin/python -m pytest experiments/rev/cluster/tests -q
"""
from __future__ import annotations

import csv
import json
import os
import signal
import socket
import subprocess
import sys
import time

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
CLUSTER = os.path.dirname(HERE)
sys.path.insert(0, CLUSTER)
import pool_runner as P  # noqa: E402


def run_pool(tmp_path, *extra, mode="", timeout=120):
    env = dict(os.environ, DUMMY_OUT=str(tmp_path / "out"), DUMMY_MODE=mode)
    env.pop("SLURM_JOB_ID", None)
    cmd = [sys.executable, os.path.join(CLUSTER, "pool_runner.py"), "dummy_item",
           "--items-dir", HERE, "--state-dir", str(tmp_path / "state"), "--log-dir", str(tmp_path / "logs"),
           "--local-tmp", str(tmp_path / "tmp"), "--poll-seconds", "0.1", *extra]
    t0 = time.time()
    out = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout)
    return out, time.time() - t0


def read_logs(tmp_path):
    rows = []
    for f in sorted((tmp_path / "logs").glob("pool_*.csv")):
        with open(f) as fh:
            rows += list(csv.DictReader(fh))
    return rows


def max_concurrent(rows, field, cap_rows=None):
    """Largest sum of `field` over units running at the same instant."""
    ev = []
    for r in rows:
        ev.append((float(r["start"]), 1, r))
        ev.append((float(r["end"]), 0, r))
    cur, best, live = 0.0, 0.0, set()
    for t, kind, r in sorted(ev, key=lambda e: (e[0], e[1])):
        key = (r["unit"], r["start"])
        if kind == 1:
            live.add(key)
            cur += float(r[field])
        else:
            live.discard(key)
            cur -= float(r[field])
        best = max(best, cur)
    return best


@pytest.fixture(scope="module")
def first_run(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("pool")
    out, wall = run_pool(tmp, "--tiers", "2", "--max-mem-gb", "4", "--max-threads", "3")
    return tmp, out, wall


def test_exit_and_outcomes(first_run):
    tmp, out, wall = first_run
    assert out.returncode == 0, out.stdout + out.stderr
    rows = read_logs(tmp)
    by = {}
    for r in rows:
        by.setdefault(r["unit"], []).append(r["outcome"])
    assert by["ok_a"] == ["ok"] and by["ok_b"] == ["ok"] and by["big"] == ["ok"]
    assert by["small_1"] == ["ok"] and by["small_2"] == ["ok"]
    assert by["oom_once"] == ["oom_retry", "ok"]
    assert by["fail"] == ["failed"]
    assert by["block"] == ["blocked"]
    assert "laptop_only" not in by and "tier6" not in by          # filtered by where and tier


def test_admission_limits(first_run):
    tmp, _, _ = first_run
    rows = read_logs(tmp)
    assert max_concurrent(rows, "mem_gb") <= 4.0 + 1e-9
    assert max_concurrent(rows, "threads") <= 3
    assert max_concurrent(rows, "threads") >= 2                  # it did run units in parallel


def test_memory_retry_alone_and_counter(first_run):
    tmp, _, _ = first_run
    rows = read_logs(tmp)
    retry = [r for r in rows if r["unit"] == "oom_once" and r["outcome"] == "ok"][0]
    assert retry["alone"] == "1" and retry["attempt"] == "2"
    s, e = float(retry["start"]), float(retry["end"])
    others = [r for r in rows if r is not retry and float(r["start"]) < e and float(r["end"]) > s]
    assert not others, others
    assert P.read_counter(str(tmp / "state"), "dummy_item__oom_once") == 1
    first = [r for r in rows if r["unit"] == "oom_once" and r["outcome"] == "oom_retry"][0]
    assert first["exit_status"] == f"signal:{int(signal.SIGKILL)}"


def test_failed_marker_and_blocked(first_run):
    tmp, _, _ = first_run
    assert os.path.exists(P.failed_path(str(tmp / "state"), "dummy_item__fail"))
    assert not os.path.exists(P.failed_path(str(tmp / "state"), "dummy_item__block"))
    assert "deliberate failure" in (tmp / "logs" / "units" / "dummy_item" / "fail.log").read_text()


def test_peak_memory_and_threads(first_run):
    tmp, _, _ = first_run
    rows = read_logs(tmp)
    a = [r for r in rows if r["unit"] == "ok_a"][0]
    assert float(a["peak_rss_gb"]) >= 0.28                        # 300 MB touched
    rec_b = json.loads((tmp / "out" / "ok_b.json").read_text())
    rec_a = json.loads((tmp / "out" / "ok_a.json").read_text())
    assert rec_b["omp"] == "2" and rec_a["omp"] == "1"
    assert rec_a["lock_dir"].startswith(str(tmp / "tmp"))         # node-local lock folder
    for r in rows:
        assert float(r["wall_seconds"]) >= 0 and r["start"] and r["end"]


def test_claims_released(first_run):
    tmp, _, _ = first_run
    assert list((tmp / "state" / "claims").glob("*.claim")) == []


def test_second_run_skips_finished(first_run):
    tmp, _, _ = first_run
    n_before = len(read_logs(tmp))
    out, _ = run_pool(tmp, "--tiers", "2", "--max-mem-gb", "4", "--max-threads", "3")
    assert out.returncode == 0
    new = read_logs(tmp)[n_before:]
    assert [r["unit"] for r in new] == ["block"]                  # only the blocked unit is tried again


def test_dry_run_lists_selection(tmp_path):
    out, _ = run_pool(tmp_path, "--tiers", "2", "--dry-run")
    assert out.returncode == 0
    units = [json.loads(line)["unit"] for line in out.stdout.splitlines() if line.startswith("{")]
    assert set(units) == {"ok_a", "ok_b", "big", "oom_once", "fail", "block", "small_1", "small_2"}


def test_deadline_terminates_and_exits(tmp_path):
    # limit 12 s, admission stops at 4 s, running units are ended at 8 s; units sleep 30 s
    out, wall = run_pool(tmp_path, "--tiers", "2", "--max-hours", str(12 / 3600), "--margin-seconds", "8",
                         "--kill-margin-seconds", "4", "--term-grace", "2", "--max-threads", "2",
                         "--max-mem-gb", "100", mode="long")
    assert out.returncode == 0, out.stderr
    # est_seconds = 30 does not fit before the deadline, so nothing is admitted
    assert wall < 10 and read_logs(tmp_path) == []
    out, wall = run_pool(tmp_path, "--tiers", "2", "--max-hours", str(12 / 3600), "--margin-seconds", "8",
                         "--kill-margin-seconds", "4", "--term-grace", "2", "--max-threads", "2",
                         "--max-mem-gb", "100", "--speed", "0.01", mode="long")
    assert out.returncode == 0, out.stderr
    rows = read_logs(tmp_path)
    assert rows and all(r["outcome"] == "killed_deadline" for r in rows)
    assert wall < 14
    assert list((tmp_path / "state" / "claims").glob("*.claim")) == []
    assert not list((tmp_path / "out").glob("*.json"))


# --------------------------------------------------------------------- claims (unit level)
class FakeOracle:
    def __init__(self, alive_ids):
        self.alive_ids = set(alive_ids)

    def alive(self, job_id):
        return job_id in self.alive_ids


def write_claim(c, key, **kw):
    with open(c.path(key), "w") as fh:
        json.dump(kw, fh)


def test_claim_exclusive_and_stale(tmp_path):
    c = P.Claims(str(tmp_path), "1000", FakeOracle({"1000", "2000"}))
    assert c.try_claim("x")
    assert not c.try_claim("x")                       # our own live claim
    other = P.Claims(str(tmp_path), "2000", FakeOracle({"1000", "2000"}))
    assert not other.try_claim("x")                   # held by a running job
    write_claim(c, "y", job_id="999", host="h", pid=1)  # job 999 no longer runs
    assert c.try_claim("y") and c.read("y")["job_id"] == "1000"
    write_claim(c, "z", job_id="1000", host=P.node_name(), pid=os.getpid() + 1)   # earlier runner of this job
    assert c.try_claim("z")
    c.release("x")
    assert c.read("x") is None


def test_local_job_ids(tmp_path):
    o = P.JobOracle()
    assert o.alive(f"local-{P.node_name()}-{os.getpid()}")
    p = subprocess.Popen([sys.executable, "-c", "pass"])
    p.wait()
    assert not o.alive(f"local-{P.node_name()}-{p.pid}")
    assert o.alive("local-some-other-host-1")        # other host: cannot tell, conservative


def test_memory_death_detection():
    killed = 0x09                                     # wait status of a SIGKILLed child
    assert P.is_memory_death(killed, "")
    assert P.is_memory_death(137 << 8, "")
    assert P.is_memory_death(1 << 8, "Traceback ... MemoryError: Unable to allocate 20 GiB")
    assert not P.is_memory_death(1 << 8, "RuntimeError: deliberate failure")
    assert not P.is_memory_death(15, "")              # SIGTERM is not a memory death
