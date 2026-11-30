"""Collect the unit files of item S2 into results/rows.csv, results/diag.csv and results/collect.json.

    .venv/bin/python experiments/rev/S2_array_sensitivity/collect.py [--smoke]
    .venv/bin/python experiments/rev/S2_array_sensitivity/collect.py --shift   # results_shift/units -> results_shift/

With --shift (shifted rule) the rows carry, besides every unshifted column, the columns gap, gap_rel,
nmse_sh, sqrt_nmse_sh, shift_identity and gap_minus_direct (s2_lib.shift_fields); the expected units are the
"<ID>__shift" units of run_units.py.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_units as R  # noqa: E402
import s2_lib as S  # noqa: E402

import pandas as pd  # noqa: E402


def collect(units_dir: str = S.UNITS_DIR, out_dir: str = S.RESULTS, expected: list[str] | None = None) -> dict:
    files = sorted(glob.glob(os.path.join(units_dir, "*.json")))
    ok_files = [f for f in files if not f.endswith(".FAILED.json")]
    failed = [os.path.basename(f)[:-12] for f in files if f.endswith(".FAILED.json")]
    rows, diag, metas = [], [], []
    for f in ok_files:
        d = json.load(open(f))
        if not isinstance(d, dict) or "meta" not in d:        # e.g. results/smoke/timing.json
            continue
        uid = d["meta"]["unit"]
        for r in d["rows"]:
            rows.append(dict(r, unit=uid))
        for r in d["diag"]:
            diag.append(dict(r, unit=uid))
        metas.append(dict(unit=uid, seconds=d["meta"]["seconds"], maxrss_mb=d["meta"]["maxrss_mb"],
                          code=d["meta"]["code"], platform=d["meta"]["platform"]))
    os.makedirs(out_dir, exist_ok=True)
    rdf = pd.DataFrame(rows)
    if len(rdf):
        # part-M units all carry draw 0 (arm "bench", the gate); keep one copy per game, draw and arm
        if "arm" not in rdf:
            rdf["arm"] = "flip"
        rdf["arm"] = rdf["arm"].fillna("flip").where(rdf["draw"] != 0, "bench")
        rdf = rdf.sort_values(["block", "dataset", "model", "instance", "arm", "draw", "unit"])
        rdf = rdf.drop_duplicates(["block", "dataset", "model", "instance", "arm", "draw"], keep="first")
    rdf.to_csv(os.path.join(out_dir, "rows.csv"), index=False)
    pd.DataFrame(diag).to_csv(os.path.join(out_dir, "diag.csv"), index=False)
    present = sorted(m["unit"] for m in metas)
    expected = expected if expected is not None else [u["id"] for u in R.all_units()]
    info = dict(n_units_present=len(present), units_present=present, failed=failed,
                missing=[u for u in expected if u not in present], n_rows=len(rdf), n_diag=len(diag),
                seconds_total=sum(m["seconds"] for m in metas),
                max_rss_mb=max([m["maxrss_mb"] for m in metas] or [0.0]),
                codes=sorted({m["code"] for m in metas}))
    with open(os.path.join(out_dir, "collect.json"), "w") as fh:
        json.dump(info, fh, indent=1)
    return info


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="collect results/smoke into results/smoke/collected")
    ap.add_argument("--shift", action="store_true", help="collect results_shift/units into results_shift/")
    a = ap.parse_args()
    if a.shift:
        info = collect(S.UNITS_SHIFT_DIR, S.RESULTS_SHIFT,
                       expected=[u["id"] for u in R.all_units() if u["id"].endswith(R.SHIFT_SUFFIX)])
    elif a.smoke:
        info = collect(S.SMOKE_DIR, os.path.join(S.SMOKE_DIR, "collected"), expected=[])
    else:
        info = collect(expected=[u["id"] for u in R.all_units() if not u["id"].endswith(R.SHIFT_SUFFIX)])
    print(f"collected {info['n_units_present']} units ({info['n_rows']} rows, {info['n_diag']} diagnostic rows); "
          f"missing {len(info['missing'])}, failed {len(info['failed'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
