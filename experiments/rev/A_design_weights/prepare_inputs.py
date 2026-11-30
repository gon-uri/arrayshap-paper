"""Extract the stored E2/E3 rule rows that check 1 compares against.

    .venv/bin/python experiments/rev/A_design_weights/prepare_inputs.py

Reads ``experiments/results/{e2,e3}/all_rows.csv`` (read-only) and writes
``experiments/rev/A_design_weights/inputs/stored_rules.csv``: one row per (study, dataset, model,
instance, method) for method in {hybrid, hermite(2,2)} at its own budget tag, instances 0-29, with
the stored nmse, n_distinct and status.  The per-game checkpoints (``results/*/games``) are not
synced to the cluster; ``inputs/`` is.  Nothing is printed about the errors.
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import alib as L  # noqa: E402

import pandas as pd  # noqa: E402

METHODS = ("hybrid", "hermite(2,2)")


def main() -> int:
    frames = []
    for study, settings in (("e2", L.E2_DATASETS), ("e3", L.E3_DATASETS)):
        path = os.path.join(L.EXP, "results", study, "all_rows.csv")
        d = pd.read_csv(path, usecols=["dataset", "n", "model", "instance", "method", "budget_tag", "nmse",
                                       "n_distinct", "status"])
        d = d[d.method.isin(METHODS) & (d.method == d.budget_tag) & d.dataset.isin(list(settings))
              & d.instance.isin(L.INSTANCES)]
        d = d[[settings[ds] == n for ds, n in zip(d.dataset, d.n)]]
        d.insert(0, "study", study)
        frames.append(d.drop(columns=["budget_tag"]))
    out = pd.concat(frames, ignore_index=True)
    dup = out.duplicated(["study", "dataset", "model", "instance", "method"])
    if dup.any():
        raise SystemExit(f"duplicate stored rows: {int(dup.sum())}")
    os.makedirs(L.INPUTS, exist_ok=True)
    tmp = L.STORED_RULES + f".tmp{os.getpid()}"
    out.to_csv(tmp, index=False)
    os.replace(tmp, L.STORED_RULES)
    counts = out.groupby(["study", "method"]).size().to_dict()
    print(f"wrote {os.path.relpath(L.STORED_RULES, L.ROOT)}: {len(out)} rows {counts}")
    expected = {("e2", m): len(L.E2_DATASETS) * len(L.E2_MODELS) * 30 for m in METHODS}
    expected |= {("e3", m): len(L.E3_DATASETS) * len(L.E3_MODELS) * 30 for m in METHODS}
    missing = {k: expected[k] - counts.get(k, 0) for k in expected if counts.get(k, 0) != expected[k]}
    if missing:
        print(f"WARNING: rows missing against the expected counts: {missing}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
