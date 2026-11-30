#!/usr/bin/env python
"""Item J: concatenate the unit files.

    collect.py            results/units/*.json -> results/{all_rows,games,checks}.csv, run_config.json,
                          DONE (only when every unit of run_units.py --list has a result)
    collect.py --smoke    results/smoke/smoke.json -> results/smoke/{all_rows,games,checks}.csv

Re-runnable at any time (reads only the unit files).
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, HERE)


def load(paths):
    rows, checks, games, metas, lives = [], [], [], [], []
    for p in paths:
        with open(p) as f:
            d = json.load(f)
        rows += d.get("rows", [])
        checks += d.get("checks", [])
        games += d.get("games", [])
        metas.append(d.get("meta", {}))
        if d.get("live_library"):
            lives.append(d["live_library"])
    return rows, checks, games, metas, lives


def vendor_hash() -> str:
    h = hashlib.sha256()
    for f in sorted(glob.glob(os.path.join(ROOT, "experiments", "vendor", "shapcub", "*.py"))):
        h.update(os.path.basename(f).encode())
        with open(f, "rb") as fh:
            h.update(fh.read())
    return h.hexdigest()


def write_csv(df, path):
    tmp = path + ".tmp"
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def collect(smoke: bool = False) -> dict:
    import pandas as pd

    import methods as M
    import run_units as R

    if smoke:
        out_dir = os.path.join(HERE, "results", "smoke")
        paths = [os.path.join(out_dir, "smoke.json")]
    else:
        out_dir = os.path.join(HERE, "results")
        paths = sorted(glob.glob(os.path.join(R.UNITS_DIR, "*.json")))
    rows, checks, games, metas, lives = load(paths)
    os.makedirs(out_dir, exist_ok=True)
    df = pd.DataFrame(rows)
    df = df.reindex(columns=M.ROW_COLUMNS + [c for c in df.columns if c not in M.ROW_COLUMNS])
    write_csv(df, os.path.join(out_dir, "all_rows.csv"))
    gd = pd.DataFrame(games).drop_duplicates("game_id") if games else pd.DataFrame()
    write_csv(gd, os.path.join(out_dir, "games.csv"))
    write_csv(pd.DataFrame(checks, columns=M.CHECK_COLUMNS), os.path.join(out_dir, "checks.csv"))
    expected = list(R.units()) if not smoke else ["smoke"]
    present = {m.get("unit") for m in metas}
    missing = [u for u in expected if u not in present]
    hashes = sorted({lv.get("lib_hash", "") for lv in lives})
    cfg = dict(item="J_controlled_games", n_units_expected=len(expected), n_units_present=len(present),
               missing_units=missing, n_rows=len(df), n_games=len(gd), n_checks=len(checks),
               n_checks_failed=int(sum(not c["passed"] for c in checks)),
               live_library=dict(versions=sorted({lv.get("version", "") for lv in lives}), lib_hash=hashes,
                                 consistent=len(hashes) <= 1),
               vendor_shapcub_hash=vendor_hash(),
               versions=sorted({json.dumps(m.get("versions", {}), sort_keys=True) for m in metas}),
               core_seconds=sum(float(m.get("seconds", 0) or 0) for m in metas),
               max_unit_rss_mb=max([float(m.get("maxrss_mb", 0) or 0) for m in metas] + [0.0]))
    with open(os.path.join(out_dir, "run_config.json"), "w") as f:
        json.dump(cfg, f, indent=1)
    done = os.path.join(out_dir, "DONE")
    if not smoke and not missing:
        open(done, "w").write("all units present\n")
    elif os.path.exists(done) and missing:
        os.remove(done)
    print(f"collected {len(paths)} files: {len(df)} rows, {len(gd)} games, {len(checks)} checks "
          f"({cfg['n_checks_failed']} failed); missing units: {len(missing)}")
    return cfg


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    collect(a.smoke)
    return 0


if __name__ == "__main__":
    sys.exit(main())
