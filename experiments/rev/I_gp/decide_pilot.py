#!/usr/bin/env python
"""Apply the timing-calibration rule of item I to the calibration units P.

    python experiments/rev/I_gp/decide_pilot.py --source cluster

T_n = seconds of ``P__<dataset>__mlp__i000__hyb`` (a call that timed out counts as above the cap); the
exponent k of the time model from the measured ratio T(P h32) / T(P breast_cancer hyb).
Writes ``results/pilot_cluster/decision.json`` (seeds and instances of tier A, the affordable n, projected
core-hours of tiers A, B, C), which ``run_units.py`` reads to list the units of tiers A, B and C.
Only seconds are read: no error of any call.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gp_common as G  # noqa: E402


def cluster_T() -> tuple[dict, dict, float | None]:
    rows = {}
    for f in glob.glob(os.path.join(G.UNITS_DIR, "P__*.csv")):
        r = G.read_csv_dicts(f)[0]
        rows[os.path.basename(f)[:-4]] = r
    T, ratio = {}, None
    for ds, n in G.E3_DATASETS.items():
        r = rows.get(f"P__{ds}__mlp__i000__hyb")
        if r is None:
            raise SystemExit(f"calibration unit P__{ds}__mlp__i000__hyb has no result yet")
        T[n] = float(r["seconds"]) if r["status"].startswith("ok") else math.inf
    h = rows.get("P__breast_cancer__mlp__i000__h32")
    if h is not None and h["status"].startswith("ok") and math.isfinite(T[16]):
        ratio = float(h["seconds"]) / T[16]
    return T, rows, ratio


def projections(T: dict, k: float, dec: dict) -> dict:
    import run_units as R

    e3 = G.game_inputs("e3")
    Tm = dict(T)
    Tm[13] = math.sqrt(T[12] * T[14])
    calls, ch_b, dropped = R.tier_b_plan(e3, Tm, k)
    out = dict(tier_b_core_hours=ch_b, tier_b_core_hours_with_margin=1.3 * ch_b,
               tier_b_instances=30 if 1.3 * ch_b <= 1200 else 10, tier_b_calls=len(calls),
               tier_b_not_run_above_cap=len(dropped))
    try:
        e2 = G.game_inputs("e2")
        ref = {12: 410, 13: 438, 14: 466, 15: 496}
        ch_c = sum(Tm[int(r["n"])] * (G.hybrid_budget("e2", *key)[0] / ref[int(r["n"])]) ** k
                   for key, r in e2.items()) / 3600.0
        out.update(tier_c_core_hours=ch_c, tier_c_instances=30 if ch_c <= 300 else 10)
    except FileNotFoundError:
        pass
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=["cluster"], required=True)
    a = ap.parse_args(argv)
    T, calls, ratio = cluster_T()
    out_path = G.DECISION_CLUSTER
    note = "calibration units P (instance 0, seed 0), timing only"
    if sorted(T) != sorted(G.E3_DATASETS.values()):
        raise SystemExit(f"calibration times missing for some n: {sorted(T)}")
    k = G.time_exponent(ratio)
    dec = G.pilot_decision(T)
    dec.update(source=a.source, note=note, exponent=k, ratio_h32_over_hybrid=ratio, calls=calls)
    dec.update(projections(T, k, dec))
    G.write_json_atomic(out_path, dec)
    print(json.dumps({key: v for key, v in dec.items() if key != "calls"}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
