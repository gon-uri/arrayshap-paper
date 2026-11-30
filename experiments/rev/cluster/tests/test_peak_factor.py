"""Tests of --peak-factor (admission by measured peaks of a unit's family).

    .venv/bin/python -m pytest experiments/rev/cluster/tests -q
"""
from __future__ import annotations

import csv
import os
import signal
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
CLUSTER = os.path.dirname(HERE)
sys.path.insert(0, CLUSTER)
sys.path.insert(0, HERE)
import pool_runner as P  # noqa: E402
from test_pool_runner import max_concurrent, read_logs, run_pool  # noqa: E402


def write_csv(path, rows, fields=P.LOG_FIELDS):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})


def obs_row(item, unit, peak, outcome="ok", **kw):
    return dict(dict(job_id="1", host="h", item=item, unit=unit, tier=2, mem_gb=6.0, threads=1, est_seconds=10,
                     attempt=1, alone=0, start=0.0, end=1.0, wall_seconds=1.0, peak_rss_gb=peak, exit_status=0,
                     outcome=outcome), **kw)


# --------------------------------------------------------------------- pure functions
def test_family_key_examples():
    assert P.family_key("X", "svm__nhanesi__i020__s2__light") == "X/svm__nhanesi__i#__s#__light"
    assert P.family_key("X", "e2l__nhanesi__i04") == "X/e2l__nhanesi__i#"
    assert P.family_key("X", "s2__e2__nhanesi__xgb3__b0") == "X/s#__e2__nhanesi__xgb3__b0"
    assert P.family_key("X", "d1__communities_and_crime__xgb2__i07") == "X/d1__communities_and_crime__xgb2__i#"
    assert P.family_key("X", "B__nhanesi__rf__i003") == "X/B__nhanesi__rf__i#"
    # the item is part of the family; budget index, model and data set stay
    assert P.family_key("Y", "e2l__nhanesi__i04") != P.family_key("X", "e2l__nhanesi__i04")
    assert P.family_key("X", "s2__e2__nhanesi__xgb3__b1") != P.family_key("X", "s2__e2__nhanesi__xgb3__b0")
    assert P.family_key("X", "a__i1x__si3") == "X/a__i1x__si3"          # only whole fields i<k>, s<k>


def test_effective_memory_by_observation_count():
    assert P.effective_mem(6.0, [], 1.5) == 6.0
    assert P.effective_mem(6.0, [2.6, 2.4], 1.5) == 6.0                  # 2 observations: declared
    assert P.effective_mem(6.0, [2.6, 2.4, 2.5], 1.5) == 4.4              # 1.5 * 2.6 + 0.5
    assert P.effective_mem(3.0, [0.1, 0.2, 0.3], 1.5) == 1.0              # floor of 1 GB
    assert P.effective_mem(6.0, [2.6, 2.4, 2.5], 0.0) == 6.0              # option off
    assert P.effective_mem(11.0, [7.8, 7.0, 7.5], 1.5) == 12.2


def test_under_declaring_family_is_raised():
    assert P.effective_mem(12.0, [13.0, 13.2, 13.1], 1.5) == 20.3        # not capped by the declared 12


def test_read_old_and_new_csv(tmp_path):
    write_csv(tmp_path / "pool_100.csv", [obs_row("A", "m__d__i01", 1.0), obs_row("A", "m__d__i02", 2.0),
                                          obs_row("A", "m__d__i03", 9.0, outcome="failed"),
                                          obs_row("A", "m__d__i04", "", outcome="ok")])
    write_csv(tmp_path / "pool_200.csv", [obs_row("A", "m__d__i05", 3.0, eff_mem_gb=5.0)],
              fields=P.LOG_FIELDS + [P.EFF_FIELD])
    write_csv(tmp_path / "other.csv", [obs_row("A", "m__d__i06", 50.0)])   # not a pool log
    obs = P.read_peaks(str(tmp_path))
    assert sorted(obs["A/m__d__i#"]) == [1.0, 2.0, 3.0]


# --------------------------------------------------------------------- the pool object
def make_pool(tmp_path, *extra):
    a = P.parse_args(["dummy_item", "--state-dir", str(tmp_path / "state"), "--log-dir", str(tmp_path / "logs"),
                      "--local-tmp", str(tmp_path / "tmp"), *extra])
    return P.Pool(a)


def fake_unit(tmp_path, unit, mem):
    return dict(item="dummy_item", unit=unit, key=f"dummy_item__{unit}", mem_gb=mem, threads=1, tier=2,
                est_seconds=1, result_abs=str(tmp_path / "none.json"))


def test_option_off_keeps_declared_and_old_columns(tmp_path):
    os.makedirs(tmp_path / "logs")
    write_csv(tmp_path / "logs" / "pool_1.csv", [obs_row("dummy_item", "big", 0.1)] * 3)
    pool = make_pool(tmp_path)
    assert pool.factor == 0 and pool.peaks == {} and pool.log_fields == P.LOG_FIELDS
    assert pool.mem_of(fake_unit(tmp_path, "big", 3.0)) == 3.0
    pool.running[1] = dict(fake_unit(tmp_path, "big", 3.0), **{P.EFF_FIELD: 3.0})
    assert pool.used() == (3.0, 1)


def test_memory_death_counts_twice_declared(tmp_path):
    os.makedirs(tmp_path / "logs")
    write_csv(tmp_path / "logs" / "pool_1.csv", [obs_row("dummy_item", "fam__i1", 0.5),
                                                 obs_row("dummy_item", "fam__i2", 0.5),
                                                 obs_row("dummy_item", "fam__i3", 0.5)])
    pool = make_pool(tmp_path, "--peak-factor", "1.5")
    u = fake_unit(tmp_path, "fam__i9", 4.0)
    assert pool.mem_of(u) == 1.3                                          # 1.5 * 0.5 + 0.5, rounded up
    log_path = tmp_path / "u.log"
    log_path.write_text("")
    pool.running[42] = dict(u, pid=42, start=P.now(), alone=False, log_path=str(log_path), attempt=1,
                            **{P.EFF_FIELD: 1.3})
    pool.finish(42, int(signal.SIGKILL), types.SimpleNamespace(ru_maxrss=0))
    assert pool.peaks["dummy_item/fam__i#"][-1] == 8.0
    assert pool.mem_of(u) == 12.5                                         # 1.5 * 8 + 0.5
    rows = read_logs(tmp_path)
    new = [r for r in rows if r["unit"] == "fam__i9"][0]
    assert new["outcome"] == "oom_retry" and new["mem_gb"] == "4.0" and new[P.EFF_FIELD] == "1.3"


# --------------------------------------------------------------------- regressions
def fake_running(pool, tmp_path, pid, unit, mem, eff, threads=1):
    log_path = tmp_path / f"{unit}.log"
    log_path.write_text("")
    pool.running[pid] = dict(fake_unit(tmp_path, unit, mem), threads=threads, pid=pid, start=P.now(), alone=False,
                             log_path=str(log_path), attempt=1, **{P.EFF_FIELD: eff})


def test_non_finite_or_negative_peaks_are_ignored(tmp_path):
    # "nan" parses as a float; max() with a leading nan is nan and the 1 GB floor would win
    assert P.effective_mem(12.0, [float("nan"), 13.0, 13.1], 1.5) == P.effective_mem(12.0, [13.0, 13.1, 13.0], 1.5)
    assert P.effective_mem(6.0, [float("nan")] * 3, 1.5) == 6.0
    write_csv(tmp_path / "pool_1.csv", [obs_row("A", "m__i1", "nan"), obs_row("A", "m__i2", "inf"),
                                        obs_row("A", "m__i3", "-1"), obs_row("A", "m__i4", "abc"),
                                        obs_row("A", "m__i5", "2.5")])
    assert P.read_peaks(str(tmp_path)) == {"A/m__i#": [2.5]}


def test_half_written_last_line_is_not_an_observation(tmp_path):
    p = tmp_path / "pool_1.csv"
    write_csv(p, [obs_row("A", "m__i1", 1.0)] * 3)
    full = open(p).read()
    # a runner is appending a row right now: cut inside the peak (outcome comes after the peak)
    with open(p, "a") as fh:
        fh.write("1,h,A,m__i9,2,6.0,1,10,1,0,0.0,1.0,1.0,1")
    assert P.read_peaks(str(tmp_path)) == {"A/m__i#": [1.0, 1.0, 1.0]}
    with open(p, "w") as fh:                                  # cut inside "ok"
        fh.write(full + "1,h,A,m__i9,2,6.0,1,10,1,0,0.0,1.0,1.0,40.0,0,o")
    assert P.read_peaks(str(tmp_path)) == {"A/m__i#": [1.0, 1.0, 1.0]}


def test_one_observation_above_declared_raises(tmp_path):
    # the under-declaring family has one unit per (model, budget) and so never 3 observations
    assert P.effective_mem(12.0, [13.04], 1.5) == 20.1
    assert P.effective_mem(12.0, [13.0, 13.2], 1.5) == 20.3
    assert P.effective_mem(6.0, [2.6], 1.5) == 6.0                        # lowering still needs 3
    assert P.effective_mem(3.0, [1.7] * 3, 1.5) == 3.1                    # 3.05 rounded up, not to 3.0


def test_effective_memory_capped_at_node_budget(tmp_path):
    os.makedirs(tmp_path / "logs")
    write_csv(tmp_path / "logs" / "pool_1.csv", [obs_row("dummy_item", "huge", 95.0)] * 3)
    pool = make_pool(tmp_path, "--peak-factor", "1.5", "--max-mem-gb", "140")
    u = fake_unit(tmp_path, "huge", 100.0)
    assert P.effective_mem(100.0, [95.0] * 3, 1.5) == 143.0
    assert pool.mem_of(u) == 140.0              # runs when the node's memory is free, never "never admitted"
    started = []
    pool.launch = lambda unit, alone: started.append(unit["unit"])
    pool.admit([u], P.now() + 3600)
    assert started == ["huge"]
    pool.claims.release(u["key"])


def test_unit_whose_estimate_outgrows_node_mid_run_does_not_block_forever(tmp_path):
    os.makedirs(tmp_path / "logs")
    write_csv(tmp_path / "logs" / "pool_1.csv", [obs_row("dummy_item", "w__i1", 10.0)] * 3)
    pool = make_pool(tmp_path, "--peak-factor", "1.5", "--max-mem-gb", "140")
    pool.peaks["dummy_item/w__i#"].append(100.0)                          # e.g. a memory death of 2 x 50
    u = fake_unit(tmp_path, "w__i2", 50.0)
    assert pool.mem_of(u) == 140.0                                        # 150.5 capped: fits an empty node


def test_memory_death_recharges_running_siblings_and_stops_packing(tmp_path):
    os.makedirs(tmp_path / "logs")
    write_csv(tmp_path / "logs" / "pool_1.csv",
              [obs_row("dummy_item", "fam__i1", 0.5)] * 3 + [obs_row("dummy_item", "oth__i1", 0.5)] * 3)
    pool = make_pool(tmp_path, "--peak-factor", "1.5")
    for pid in (101, 102, 103):
        fake_running(pool, tmp_path, pid, f"fam__i{pid}", 4.0, 1.3)
    fake_running(pool, tmp_path, 104, "oth__i9", 4.0, 1.3)
    assert pool.used()[0] == 4 * 1.3
    pool.finish(101, int(signal.SIGKILL), types.SimpleNamespace(ru_maxrss=0))
    assert pool.safe
    # siblings now charged at 12.5 each (family raised), the other family at its declared 4.0
    assert abs(pool.used()[0] - (12.5 + 12.5 + 4.0)) < 1e-9
    assert pool.mem_of(fake_unit(tmp_path, "oth__i2", 4.0)) == 4.0        # no unit below declared any more
    # finishing a unit removes exactly what it was charged: used() never drifts or goes negative
    for pid in (102, 103, 104):
        pool.finish(pid, 0, types.SimpleNamespace(ru_maxrss=0))
    assert pool.used() == (0, 0)


def test_memory_death_in_earlier_packed_run_starts_safe(tmp_path):
    os.makedirs(tmp_path / "logs")
    write_csv(tmp_path / "logs" / "pool_1.csv", [obs_row("dummy_item", "fam__i1", 0.5)] * 3)
    pool = make_pool(tmp_path, "--peak-factor", "1.5")
    assert not pool.safe and pool.mem_of(fake_unit(tmp_path, "fam__i2", 4.0)) == 1.3
    # a memory death in an old-format CSV (run without the option) does not count ...
    write_csv(tmp_path / "logs" / "pool_2.csv", [obs_row("dummy_item", "x", 9.0, outcome="oom_retry")])
    assert not make_pool(tmp_path, "--peak-factor", "1.5").safe
    # ... one in a CSV written with the option does
    write_csv(tmp_path / "logs" / "pool_3.csv",
              [obs_row("dummy_item", "x", 9.0, outcome="failed", exit_status=f"signal:{int(signal.SIGKILL)}",
                       eff_mem_gb=1.0)], fields=P.LOG_FIELDS + [P.EFF_FIELD])
    pool = make_pool(tmp_path, "--peak-factor", "1.5")
    assert pool.safe and pool.mem_of(fake_unit(tmp_path, "fam__i2", 4.0)) == 4.0
    assert not make_pool(tmp_path).safe                                   # option off: nothing read


def test_peak_factor_below_one_is_refused(tmp_path):
    import pytest
    for bad in ("0.5", "-1", "nan"):
        with pytest.raises(SystemExit):
            P.parse_args(["dummy_item", "--peak-factor", bad])
    assert P.parse_args(["dummy_item", "--peak-factor", "1"]).peak_factor == 1.0
    assert P.parse_args(["dummy_item"]).peak_factor == 0.0


def test_head_of_queue_reservation_with_effective_memory(tmp_path):
    os.makedirs(tmp_path / "logs")
    write_csv(tmp_path / "logs" / "pool_1.csv", [obs_row("dummy_item", "s__i1", 0.5)] * 3)
    pool = make_pool(tmp_path, "--peak-factor", "1.5", "--max-mem-gb", "10", "--starve-seconds", "0")
    fake_running(pool, tmp_path, 201, "s__i201", 4.0, 1.3)
    head = fake_unit(tmp_path, "head", 9.5)                                # no observations: declared
    small = fake_unit(tmp_path, "s__i2", 4.0)
    pool.blocked_since[head["key"]] = P.now() - 10
    pool.admit([head, small], P.now() + 3600)
    assert list(pool.running) == [201]                                    # small not back-filled
    pool.running.clear()


# --------------------------------------------------------------------- runs with the dummy item
def test_run_option_off_csv_unchanged(tmp_path):
    out, _ = run_pool(tmp_path, "--tiers", "2", "--max-mem-gb", "4", "--max-threads", "3")
    assert out.returncode == 0, out.stdout + out.stderr
    with open(next((tmp_path / "logs").glob("pool_*.csv"))) as fh:
        assert next(csv.reader(fh)) == P.LOG_FIELDS
    assert "declared" not in out.stdout and "peak factor" not in out.stdout


def test_run_packs_more_than_declared(tmp_path):
    os.makedirs(tmp_path / "logs")
    # earlier job (old CSV without eff_mem_gb): "big" (declares 3.0 GB) peaked at 0.2 GB three times
    write_csv(tmp_path / "logs" / "pool_seed.csv", [obs_row("dummy_item", "big", 0.2)] * 3)
    out, _ = run_pool(tmp_path, "--tiers", "2", "--max-mem-gb", "4", "--max-threads", "8", "--peak-factor", "1.5")
    assert out.returncode == 0, out.stdout + out.stderr
    assert "mem 1.0 GB (declared 3.0)" in out.stdout
    assert "family dummy_item/big: 3 observations, max peak 0.20 GB, effective 1.0 GB (declared 3.0)" in out.stdout
    rows = [r for r in read_logs(tmp_path) if r["job_id"] != "1"]
    by = {}
    for r in rows:
        by.setdefault(r["unit"], []).append(r["outcome"])
    assert by["big"] == ["ok"] and by["small_1"] == ["ok"] and by["oom_once"] == ["oom_retry", "ok"]
    big = [r for r in rows if r["unit"] == "big"][0]
    assert big["mem_gb"] == "3.0" and big[P.EFF_FIELD] == "1.0"
    assert max_concurrent(rows, "mem_gb") > 4.0 + 1e-9                    # more than the declared memory allows
    assert max_concurrent(rows, P.EFF_FIELD) <= 4.0 + 1e-9                # within the effective limit
