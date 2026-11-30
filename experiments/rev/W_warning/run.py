"""Item W: the library's check on every E2 and E3 game with the hybrid (one unit per setting).

    python run.py --list | --manifest | --unit ID | --smoke

A unit is ``<block>__<dataset>__<model>`` with block e3 (saved tables), e2s (saved tables of item
B, n <= 15) or e2l (tree game rebuilt from the cached models, n = 30, 79, 101; needs xgboost).
It writes ``results/units/<unit>.csv`` atomically and skips a finished unit.  Each row joins the
library's verdict record with the stored benchmark row of the hybrid (seed = instance) and a gate.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

import w_lib as W


def all_units() -> list[str]:
    out = [f"e3__{d}__{m}" for d in W.E3_N for m in W.E3_MODELS]
    out += [f"e2s__{d}__{m}" for d in W.E2_SMALL for m in W.E2_MODELS]
    out += [f"e2l__{d}__{m}" for d in W.E2_LARGE for m in W.E2_MODELS]
    return out


def unit_path(unit: str) -> str:
    return os.path.join(W.UNITS, unit + ".csv")


def stored_rows(block: str, dataset: str, model: str):
    import pandas as pd

    path = W.E3_ROWS if block == "e3" else W.E2_ROWS
    cols = ["dataset", "model", "instance", "method", "seed", "nmse", "sq_err", "exact_norm_sq",
            "efficiency_gap", "n_distinct", "status"]
    d = pd.read_csv(path, usecols=cols, low_memory=False)
    d = d[(d.dataset == dataset) & (d.model == model) & (d.method == "hybrid")]
    return {int(r.instance): r for r in d.itertuples()}


def run_unit(unit: str, instances=W.INSTANCES, out: str | None = None) -> str:
    import pandas as pd

    out = out or unit_path(unit)
    if os.path.exists(out):
        return out
    block, dataset, model = unit.split("__")
    stored = stored_rows(block, dataset, model)
    rows = []
    for i in instances:
        game, n, B = W.load_game(block, dataset, model, i)
        rec = W.library_check(game, n, seed=i, background_rows=B)
        s = stored.get(i)
        row = dict(block=block, dataset=dataset, n=n, model=model, instance=i,
                   in_class=int(model in W.IN_CLASS), **rec)
        if s is not None:
            row.update(stored_nmse=float(s.nmse), stored_sq_err=float(s.sq_err),
                       exact_norm_sq=float(s.exact_norm_sq), stored_gap=float(s.efficiency_gap),
                       stored_n_distinct=int(s.n_distinct), stored_seed=int(s.seed))
            tol = max(10 * rec["floor_G"], 1e-9 * abs(float(s.efficiency_gap)))
            row["gate_gap"] = int(abs(rec["gap"] - float(s.efficiency_gap)) <= tol)
            row["gate_count"] = int(rec["n_eval"] == int(s.n_distinct))
            row["gate_seed"] = int(int(s.seed) == i)
        else:
            row.update(gate_gap=0, gate_count=0, gate_seed=0)
        rows.append(row)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    tmp = f"{out}.tmp{os.getpid()}"
    pd.DataFrame(rows).to_csv(tmp, index=False)
    os.replace(tmp, out)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--manifest", action="store_true")
    ap.add_argument("--unit")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.list:
        print("\n".join(all_units()))
    elif a.manifest:
        for u in all_units():
            big = u.startswith("e2l") and ("nhanesi" in u or "communities" in u)
            print(json.dumps(dict(unit=u, mem_gb=4 if big else 1, threads=1, est_seconds=150 if big else 10,
                                  where="laptop", tier=None, result=W.rel(unit_path(u)))))
    elif a.unit:
        print(W.rel(run_unit(a.unit)))
    elif a.smoke:
        import tempfile

        import pandas as pd

        with tempfile.TemporaryDirectory() as td:
            for u in ("e3__bike_sharing__poly2", "e3__adult_census__mlp", "e2s__real_estate__xgb4",
                      "e2l__breast_cancer__rf"):
                p = run_unit(u, instances=range(2), out=os.path.join(td, u + ".csv"))
                d = pd.read_csv(p)
                print(u, d[["instance", "gap", "stored_gap", "floor_G", "fired", "gate_gap", "gate_count"]]
                      .to_string(index=False))
    else:
        ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
