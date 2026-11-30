"""Task table of item D0 from the stored KernelSHAP rows.

    .venv/bin/python experiments/rev/D0_kernelshap/prepare_inputs.py

Reads experiments/results/e2/all_rows.csv and e3/all_rows.csv (read-only) and writes
inputs/tasks.csv (one line per stored KernelSHAP row: bench, dataset, n, model, instance, budget,
budget_tag, seed, stored_n_distinct, stored_exact_norm_sq, stored_seconds) and inputs/tasks.json
(counts, sha256 of tasks.csv and of the two source files).  The stored nmse is not copied.
Deterministic; refuses to overwrite a tasks.csv with different content unless --force.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import d0_lib as L  # noqa: E402

COLS = ["bench", "dataset", "n", "model", "instance", "budget", "budget_tag", "seed", "stored_n_distinct",
        "stored_exact_norm_sq", "stored_seconds"]


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build():
    import pandas as pd

    frames = []
    for bench, path in (("E2", L.E2_ROWS), ("E3", L.E3_ROWS)):
        d = pd.read_csv(path, low_memory=False, usecols=["dataset", "n", "model", "instance", "method", "budget",
                                                         "budget_tag", "seed", "n_distinct", "exact_norm_sq",
                                                         "seconds", "status"])
        k = d[d.method == "KernelSHAP"].copy()
        k["bench"] = bench
        k = k.rename(columns={"n_distinct": "stored_n_distinct", "exact_norm_sq": "stored_exact_norm_sq",
                              "seconds": "stored_seconds"})
        frames.append(k)
    T = pd.concat(frames, ignore_index=True)
    for c in ("n", "instance", "budget", "seed", "stored_n_distinct"):
        T[c] = T[c].astype(int)
    T = T.sort_values(["bench", "dataset", "model", "instance", "budget", "seed", "budget_tag"]).reset_index(drop=True)
    if T.duplicated(L.KEY).any():
        raise SystemExit("duplicate stored KernelSHAP rows")
    return T, T[COLS]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    T, out = build()
    buf = io.StringIO()
    out.to_csv(buf, index=False, float_format="%.17g")
    text = buf.getvalue()
    if os.path.exists(L.TASKS_CSV) and not a.force:
        with open(L.TASKS_CSV) as f:
            if f.read() != text:
                raise SystemExit("inputs/tasks.csv exists with different content (use --force)")
    L.write_atomic(L.TASKS_CSV, text)
    info = dict(rows=len(out), by_bench=out.bench.value_counts().to_dict(),
                statuses=T.status.value_counts().to_dict(),
                by_n=out.groupby(["bench", "n"]).size().rename("rows").reset_index().to_dict("records"),
                tasks_sha256=hashlib.sha256(text.encode()).hexdigest(),
                sources={os.path.relpath(p, L.ROOT): sha256_file(p) for p in (L.E2_ROWS, L.E3_ROWS)})
    L.write_atomic(L.TASKS_JSON, json.dumps(info, indent=1, default=int) + "\n")
    print(json.dumps({k: info[k] for k in ("rows", "by_bench", "statuses", "tasks_sha256")}, default=int))
    return 0


if __name__ == "__main__":
    sys.exit(main())
