#!/usr/bin/env python
"""Collect the unit files of item Y (re-runnable; reads only ``results/units`` and the selection records).

    python experiments/rev/Y_fresh_media/collect.py

Item F's ``collect.collect`` does the work (tables with V3/V4, V2 from the methods units, V5 from the live
units, rows, games, library checks), called with Y's folders. Written to ``results/``:
    all_rows.csv, games.csv, checks.csv, validation.json          (F's collect; rows carry set = fresh)
    y_validation.json   completeness per family, V5 against the shifted frozen hybrid, the direct shifted
                        nmse against the identity, G0, the selection records
    identity_direct.csv one row per estimate at the hybrid's budget: direct shifted nmse vs identity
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
import y_common as Y  # noqa: E402

F = Y.F
Y.f_modules()


def _load(p):
    with open(p) as fh:
        return json.load(fh)


def collect(units: str = Y.UNITS, out: str = Y.RESULTS, families=Y.FAMILIES, expected=None) -> dict:
    import pandas as pd
    if Y.RSHIFT not in sys.path:
        sys.path.insert(0, Y.RSHIFT)
    import r_lib as R
    C = Y.load_f("collect")
    fams = list(families)
    val = C.collect(units, out, fams)
    expected = expected or {f: Y.INSTANCES.get(f, []) for f in fams}
    yv: dict = dict(written=F.now_iso(), families={}, v5_shifted={}, identity={}, g0={}, selection={})
    ident = []
    for fam in fams:
        ok_games = []
        for g in expected.get(fam, []):
            stem = F.game_stem(fam, g)
            rec = val["games"].get(stem, {})
            t_ok = (rec.get("table") or {}).get("status") == "ok"
            v2_ok = bool((rec.get("v2") or {}).get("gt_ok") and (rec.get("v2") or {}).get("eff_ok"))
            v5_ok = bool((rec.get("v5") or {}).get("ok"))
            mp, lp = os.path.join(units, "methods", f"{stem}.json"), os.path.join(units, "live", f"{stem}.json")
            if os.path.exists(mp) and os.path.exists(lp):
                m, lv = _load(mp), _load(lp)
                gi = m["ginfo"]
                sh = R.shift(np.asarray(m["hybrid_raw"], float), float(gi["v_empty"]), float(gi["v_grand"]))[0]
                lib = np.asarray(lv["library"]["values"], float)
                d = float(np.linalg.norm(lib - sh) / max(np.linalg.norm(sh), 1e-300))
                yv["v5_shifted"][stem] = dict(rel_diff=d, ok=bool(d < F.TOL_V5))
                rows = {(r["method"], None if r["method"] == "hybrid" else int(r["seed"])): r for r in m["rows"]
                        if (r["method"] == "hybrid" and r["budget_tag"] == "hybrid")
                        or (r["kind"] == "baseline" and "hybrid" in str(r["budget_tag"]).split("|"))}
                for k, ds in (m.get("direct_shifted") or {}).items():
                    key = ("hybrid", None) if k == "hybrid" else (k.split("|")[0], int(k.split("|")[1]))
                    r = rows.get(key)
                    if r is None or r.get("nmse") is None or not np.isfinite(r["nmse"]):
                        continue
                    corr = float(r["efficiency_gap"]) ** 2 / float(r["n"]) / float(r["exact_norm_sq"])
                    idv = max(float(r["nmse"]) - corr, 0.0)
                    ident.append(dict(family=fam, instance=g, estimator=k, nmse_row=r["nmse"], nmse_direct=ds["nmse"],
                                      nmse_sh_direct=ds["nmse_sh"], nmse_sh_identity=idv,
                                      rel_diff_sh=abs(ds["nmse_sh"] - idv) / max(ds["nmse_sh"], 1e-300)))
            if t_ok and v2_ok and v5_ok and yv["v5_shifted"].get(stem, {}).get("ok"):
                ok_games.append(g)
        n_exp = len(expected.get(fam, []))
        need = Y.COMPLETE_MIN.get(fam, n_exp)
        failed = sorted(os.path.basename(p) for p in glob.glob(os.path.join(units, "*", f"{fam}__g*.FAILED.json")))
        yv["families"][fam] = dict(expected=n_exp, complete=len(ok_games), complete_games=ok_games,
                                   missing=[g for g in expected.get(fam, []) if g not in ok_games],
                                   incomplete=len(ok_games) < need, threshold=need, failed_units=failed)
    if ident:
        idf = pd.DataFrame(ident)
        F.write_csv_atomic(os.path.join(out, "identity_direct.csv"), idf)
        yv["identity"] = dict(estimates=len(idf), max_rel_diff_sh=float(idf.rel_diff_sh.max()),
                              median_rel_diff_sh=float(idf.rel_diff_sh.median()))
    for p in sorted(glob.glob(os.path.join(units, "g0", "*.json"))):
        if not p.endswith(".FAILED.json"):
            r = _load(p)
            yv["g0"][os.path.basename(p)[:-5]] = dict(ok=r.get("ok"), games=r.get("games"))
    for p in (Y.ARCHIVE_JSON,):
        if os.path.exists(p):
            yv["selection"]["image_archive"] = _load(p)
    for p, k in ((Y.TEXT_CSV, "text_csv_sha256"), (Y.IMAGE_CSV, "image_csv_sha256")):
        if os.path.exists(p):
            yv["selection"][k] = Y.sha256_file(p)
    digests = set()
    for sub in ("methods", "live"):
        for p in glob.glob(os.path.join(units, sub, "*.json")):
            if not p.endswith(".FAILED.json"):
                digests.add(_load(p).get("y_frozen_digest"))
    yv["frozen_digests_in_units"] = sorted(str(x) for x in digests)
    F.write_json_atomic(os.path.join(out, "y_validation.json"), yv)
    for fam, r in yv["families"].items():
        print(f"collect Y {fam}: {r['complete']} of {r['expected']} games complete"
              + (" (INCOMPLETE)" if r["incomplete"] else ""))
    return yv


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--units", default=Y.UNITS)
    ap.add_argument("--out", default=Y.RESULTS)
    a = ap.parse_args(argv)
    collect(a.units, a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
