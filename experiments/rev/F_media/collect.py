#!/usr/bin/env python
"""Collect the unit files of item F (re-runnable; reads only ``results/units``).

    python experiments/rev/F_media/collect.py [--units DIR] [--out DIR]

Writes to ``--out`` (default ``results/``):
    all_rows.csv      every method row (E3 columns + family, threads, overhead_seconds, model_seconds,
                      sqrt_nmse), from units/methods/*.json
    games.csv         one row per game: spectrum, exact phi, enumeration seconds, validation flags
    checks.csv        the library check per game (verdict class, headline, fired checks)
    validation.json   V1-V8, per game where applicable
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fcommon as F  # noqa: E402

EXTRA = ["family", "threads", "overhead_seconds", "model_seconds", "sqrt_nmse"]


def load_json(p):
    with open(p) as fh:
        return json.load(fh)


def stem_of(p: str) -> str:
    return os.path.basename(p).rsplit(".", 1)[0]


def table_of(fam: str, g: int, units: str):
    import enumeration as EN
    from run_units import v6_tolerance
    tol = v6_tolerance(fam, g, units)
    return EN.assemble(fam, g, units, tol if tol is not None else F.TOL_ANCHOR_FP32)


def collect(units: str = F.UNITS, out: str = F.RESULTS, families=None) -> dict:
    import pandas as pd
    os.makedirs(out, exist_ok=True)
    fams = families or list(F.FAMILIES)
    val: dict = dict(written=F.now_iso(), games={}, v1={}, v8=None, v5img=None)
    rows, games, checks = [], [], []
    found = set()
    for sub in ("methods", "live", "enum"):
        for p in glob.glob(os.path.join(units, sub, "*__g*.*")):
            if ".FAILED" in p or ".tmp" in p:
                continue
            b = os.path.basename(p).split("__")
            if b[0] in fams:
                found.add((b[0], int(b[1][1:3])))
    for fam, g in sorted(found):
        if True:
            stem = F.game_stem(fam, g)
            rec: dict = dict(family=fam, game=g)
            mp = os.path.join(units, "methods", f"{stem}.json")
            lp = os.path.join(units, "live", f"{stem}.json")
            if not os.path.exists(mp) and not glob.glob(os.path.join(units, "enum", f"{stem}__c*.npz")):
                continue
            t = None
            if glob.glob(os.path.join(units, "enum", f"{stem}__c*.npz")):
                try:
                    t, tv = table_of(fam, g, units)
                    rec["table"] = {k: v for k, v in tv.items() if k not in ("meta0", "versions")}
                except Exception as e:  # noqa: BLE001
                    rec["table"] = dict(status=f"error: {type(e).__name__}: {e}"[:300])
            m = load_json(mp) if os.path.exists(mp) else None
            lv = load_json(lp) if os.path.exists(lp) else None
            if m is not None:
                for r in m["rows"]:
                    rows.append(r)
                gi = dict(m["ginfo"], family=fam, hybrid_budget=m["hybrid_budget"])
                rec["v2"] = dict(gt_ok=bool(gi.get("gt_ok")), eff_ok=bool(gi.get("eff_ok")),
                                 gt_rel_diff=gi.get("gt_rel_diff"), efficiency_rel=gi.get("efficiency_rel"))
                rec["oddshap_surrogate"] = m.get("oddshap_surrogate")
                games.append(gi)
            if lv is not None:
                lib = lv["library"]
                checks.append(dict(family=fam, instance=g, verdict_status=lib["status"],
                                   verdict_class=lib["verdict_class"], headline=lib["headline"],
                                   fired=" ".join(lib["fired"]), pair_index_rule=lib["pair_index_rule"],
                                   efficiency_gap=lib["efficiency_gap"]))
                if m is not None:
                    a, b = np.asarray(lib["raw_values"]), np.asarray(m["hybrid_raw"])
                    rel = float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-300))
                    rec["v5"] = dict(rel_diff=rel, ok=bool(rel < F.TOL_V5))
            # V6 / V7 (F2)
            for kind in ("v6", "xcheck"):
                p = os.path.join(units, kind, f"{stem}.npz")
                if os.path.exists(p) and t is not None:
                    with np.load(p) as z:
                        dlt = t[z["masks"]] - z["values"]
                    rec[kind] = dict(n=int(len(dlt)), max_abs=float(np.max(np.abs(dlt))),
                                     rms=float(np.sqrt(np.mean(dlt ** 2))))
            val["games"][stem] = rec
    # V5 on the model (F1-image game 0)
    p5 = os.path.join(units, "v5img", "f1_image__g00.npz")
    m0 = os.path.join(units, "methods", "f1_image__g00.json")
    if os.path.exists(p5) and os.path.exists(m0):
        with np.load(p5) as z:
            live = z["raw_values"]
        vend = None
        t, _ = table_of("f1_image", 0, units)
        if t is not None:
            vend = np.asarray(_vendor_hybrid_seed0(t, 16))
            val["v5img"] = dict(max_abs=float(np.max(np.abs(live - vend))),
                                ok=bool(np.max(np.abs(live - vend)) <= F.TOL_ANCHOR_FP32))
    for p in sorted(glob.glob(os.path.join(units, "v1", "*.json"))):
        if not p.endswith(".FAILED.json"):
            r = load_json(p)
            val["v1"][stem_of(p)] = dict(ok=r["ok"], rows_compared=r["rows_compared"], n_mismatches=r["n_mismatches"])
    p8 = os.path.join(units, "v8", "v8.json")
    if os.path.exists(p8):
        val["v8"] = load_json(p8)
    if rows:
        df = pd.DataFrame(rows)
        F.write_csv_atomic(os.path.join(out, "all_rows.csv"), df)
    if games:
        F.write_csv_atomic(os.path.join(out, "games.csv"), pd.DataFrame(games))
    if checks:
        F.write_csv_atomic(os.path.join(out, "checks.csv"), pd.DataFrame(checks))
    F.write_json_atomic(os.path.join(out, "validation.json"), val)
    print(f"collect: {len(rows)} rows, {len(games)} games, {len(checks)} library checks -> {out}")
    return val


def _vendor_hybrid_seed0(t, n):
    """The frozen hybrid with seed 0 on a table, computed in a child process (frozen library)."""
    import subprocess
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        tp = os.path.join(d, "t.npy")
        np.save(tp, t)
        code = ("import sys, json, numpy as np; sys.path.insert(0, %r); import methods as M; "
                "print(json.dumps(M.vendor_estimate(np.load(%r), %d, 'hybrid', 0).tolist()))" % (HERE, tp, n))
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
        return json.loads(r.stdout.strip().splitlines()[-1])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--units", default=F.UNITS)
    ap.add_argument("--out", default=F.RESULTS)
    ap.add_argument("--families", nargs="*", default=None)
    a = ap.parse_args(argv)
    collect(a.units, a.out, a.families)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
