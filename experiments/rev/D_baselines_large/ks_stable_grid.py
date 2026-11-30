"""KernelSHAP with the stable solve of item D0 at the D3 grid budgets of n <= 30.

No new comparison mixes stored and newly computed KernelSHAP
rows, and D0's stable KernelSHAP is part of the pool D is analysed with.  The d3s units ran shapiq's
own KernelSHAP solve on the cluster at the grid budgets (the config string of those rows says
"stable lstsq solve", which is the harness's label; V0 showed that the harness's stable solve is
never reached for KernelSHAP).  This script recomputes, on the laptop, KernelSHAP-stable
(``D0_kernelshap/ks_stable.stable_estimate``: shapiq's paired sample and weights for the same
(n, budget, seed), empty and grand coalition exact, gelsy) for every KernelSHAP row of the d3s unit
files, on the same game (``d_lib.build_context``) and seed.  No other method is touched.

    .venv/bin/python experiments/rev/D_baselines_large/ks_stable_grid.py --part K/P   (K = 0..P-1)

One CSV per (dataset, model) under results/ks_stable_grid/, written atomically; existing files are
skipped.  Columns: dataset, n, model, instance, method, budget_tag, budget, seed, n_distinct, nmse,
status, seconds, solver, cluster_nmse (the d3s row of shapiq's solve, same game, budget and seed).
"""
from __future__ import annotations

import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "D0_kernelshap"))
import d_lib as L  # noqa: E402

OUT = os.path.join(L.RESULTS, "ks_stable_grid")


def main(argv=None) -> int:
    import numpy as np
    import pandas as pd
    import common as C
    import ks_stable as K

    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="0/1")
    a = ap.parse_args(argv)
    k, p = (int(x) for x in a.part.split("/"))
    files = [f for f in L.list_unit_files() if os.path.basename(f).startswith("d3s__")]
    rows = pd.concat([pd.read_csv(f, low_memory=False) for f in files], ignore_index=True)
    ks = rows[(rows.method == "KernelSHAP") & rows.status.astype(str).str.startswith("ok")]
    settings = sorted(ks.groupby(["dataset", "model"]).groups)
    for j, (ds, model) in enumerate(settings):
        if j % p != k:
            continue
        path = os.path.join(OUT, f"{ds}__{model}.csv")
        if os.path.exists(path):
            continue
        t0 = time.time()
        out = []
        sub = ks[(ks.dataset == ds) & (ks.model == model)]
        for inst, g in sub.groupby("instance"):
            ctx = L.build_context(ds, model, int(inst))
            n = ctx["n"]
            for r in g.itertuples():
                info: dict = {}
                res = C.run_call(lambda game: K.stable_estimate(game, n, int(r.budget), int(r.seed), info),
                                 ctx["game"], ctx["exact"], ctx["v_empty"], ctx["v_grand"], L.TIMEOUT)
                out.append(dict(dataset=ds, n=n, model=model, instance=int(inst), method="KernelSHAP-stable",
                                budget_tag=r.budget_tag, budget=int(r.budget), seed=int(r.seed),
                                n_distinct=res["n_distinct"], nmse=res["nmse"], status=res["status"],
                                seconds=res["seconds"], solver=str(info.get("solver", "")),
                                cluster_nmse=float(r.nmse), cluster_n_distinct=int(r.n_distinct)))
        L.write_atomic(path, pd.DataFrame(out).to_csv(index=False))
        print(f"{ds} {model}: {len(out)} rows, {time.time() - t0:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
