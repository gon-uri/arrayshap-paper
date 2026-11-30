#!/usr/bin/env python
"""Supplementary analysis of item I (descriptive).

    python experiments/rev/I_gp/analyze_supplement.py      (after collect.py and analyze.py)

Why it exists.  Tier A ran on instances 0-9 only (calibration rule), while
analyze.py prints the medians of the hybrid and of the best baseline over all 30 instances, and
``e2_summarize.paired_table`` ranks a baseline only when it is available on at least half of the
instances, so ShaplEIG (10 of 30) can never become "best" there by construction.  This script puts
every method on the same 10 instances:

* per setting at the hybrid budget: medians over instances 0-9 of the hybrid, ShaplEIG, the stored
  best baseline (chosen on 30 instances) and the baseline with the lowest median on
  the same 10 instances (ShaplEIG excluded), and the rank of ShaplEIG among all baselines on those
  instances ("is it ever the best baseline", additional: the check cannot answer it);
* d against the best-on-10 baseline (descriptive, chosen after seeing the data);
* seconds per call of ShaplEIG against the stored seconds of the hybrid and the best baseline on the
  same games, and against the cost of one model evaluation (enum_seconds / 2^n of games.csv);
* warnings, GP-fit failures, budget accounting, efficiency gap.

Ratio orientation as in analyze.py (log10(nmse comparator / nmse rule under test); floor 1e-16).
Outputs: results/supplement_settings.csv, results/supplement_timing.csv, results/supplement.md.
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gp_common as G  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import e2_summarize as S  # noqa: E402
from analyze import load_merged, verdict  # noqa: E402

SEED = 20261117
# None: the explanations where ShaplEIG rows are present (0-29);
# the supplement follows the data (analyze_shift.py sets it).
INSTANCES = None


def main() -> int:
    rng = np.random.default_rng(SEED)
    df = load_merged(os.path.join(G.RESULTS, "merged_e3_rows.csv"))
    INSTANCES = globals()["INSTANCES"]
    if INSTANCES is None:
        INSTANCES = sorted(int(i) for i in df[df.method == G.METHOD].instance.unique())
    rng_txt = f"{min(INSTANCES)}-{max(INSTANCES)}"
    paired = pd.read_csv(os.path.join(G.E3_RESULTS, "paired.csv"))
    games = pd.read_csv(os.path.join(G.E3_RESULTS, "games.csv"))
    pi = S.per_instance(df)
    pi = pi[(pi.budget_tag == "hybrid") & pi.instance.isin(INSTANCES)]
    raw = df[(df.method == G.METHOD)]
    rows, trows = [], []
    for ds, n in G.E3_DATASETS.items():
        for model in G.E3_MODELS:
            g = pi[(pi.dataset == ds) & (pi.model == model)]
            hyb = g[g.method == "hybrid"].set_index("instance").nmse
            sei = g[g.method == G.METHOD].set_index("instance").nmse
            pb = paired[(paired.dataset == ds) & (paired.model == model) & (paired.rule == "hybrid") & paired.is_best]
            best30 = pb.baseline.iloc[0].replace("best: ", "")
            base = g[(g.kind == "baseline")]
            meds = base.groupby("method").nmse.median().sort_values()
            n_inst = base.groupby("method").instance.nunique()
            others = meds.drop(G.METHOD, errors="ignore")
            best10 = others.index[0]
            rank = int((meds.index.tolist().index(G.METHOD) + 1)) if G.METHOD in meds.index else np.nan
            row = dict(dataset=ds, n=n, model=model, headline=model in G.HEADLINE_MODELS,
                       n_shapleig=len(sei), n_baselines=len(meds) - (G.METHOD in meds.index),
                       med10_hybrid=hyb.median(), med10_shapleig=sei.median() if len(sei) else np.nan,
                       best30=best30, med10_best30=meds.get(best30, np.nan),
                       best10=best10, med10_best10=others.iloc[0], n_inst_best10=int(n_inst[best10]),
                       shapleig_rank_among_baselines=rank,
                       shapleig_is_best_baseline=bool(rank == 1),
                       hybrid_below_all_baselines=bool(hyb.median() < meds.min()) if len(meds) else np.nan)
            for k in ("hybrid", "shapleig", "best30", "best10"):
                row[f"sqrt_med10_{k}"] = float(np.sqrt(row[f"med10_{k}"])) if np.isfinite(row[f"med10_{k}"]) else np.nan
            b10 = g[g.method == best10].set_index("instance").nmse
            c0 = S.compare(hyb, b10, rng)   # hybrid against the best other baseline on the same 10 instances
            row.update(hyb_vs_best10_median=c0["median_log10_ratio"], hyb_vs_best10_lo=c0["ci_lo"],
                       hyb_vs_best10_hi=c0["ci_hi"],
                       hyb_vs_best10_verdict=verdict(c0["ci_lo"], c0["ci_hi"], "hybrid better", "hybrid worse"))
            if len(sei):
                c = S.compare(b10, sei, rng)
                row.update(dB10_median=c["median_log10_ratio"], dB10_lo=c["ci_lo"], dB10_hi=c["ci_hi"],
                           dB10_verdict=verdict(c["ci_lo"], c["ci_hi"], "best-on-10 better", "ShaplEIG better"),
                           dB10_won=c["frac_won"], dB10_lost=c["frac_lost"])
                ch = S.compare(hyb, sei, rng)
                row.update(dH_won=ch["frac_won"], dH_lost=ch["frac_lost"], dH_n_pairs=ch["n_pairs"])
            rows.append(row)
            # timing on the same games
            r = raw[(raw.dataset == ds) & (raw.model == model)]
            if len(r):
                ok = r[r.status == "ok"]
                gm = games[(games.dataset == ds) & (games.model == model) & games.instance.isin(INSTANCES)]
                per_coal = float((gm.enum_seconds / 2.0 ** n).median())
                hsec = g[g.method == "hybrid"].seconds
                bsec = g[g.method == best30].seconds
                trows.append(dict(dataset=ds, n=n, model=model, calls=len(r), ok=len(ok),
                                  timeouts=int((~r.status.str.startswith("ok")).sum()),
                                  sec_median=ok.seconds.median(), sec_p90=ok.seconds.quantile(0.9),
                                  sec_max=ok.seconds.max(), overhead_share=float((ok.seconds_overhead / ok.seconds).median()),
                                  hybrid_sec_median=hsec.median(), best30_sec_median=bsec.median(),
                                  ratio_shapleig_over_hybrid=ok.seconds.median() / hsec.median(),
                                  sec_per_coalition=float((ok.seconds / ok.n_distinct).median()),
                                  model_sec_per_coalition=per_coal,
                                  maxrss_mb_max=ok.maxrss_mb.max()))
    t = pd.DataFrame(rows)
    tt = pd.DataFrame(trows)
    G.write_atomic(os.path.join(G.RESULTS, "supplement_settings.csv"), t.to_csv(index=False).encode())
    G.write_atomic(os.path.join(G.RESULTS, "supplement_timing.csv"), tt.to_csv(index=False).encode())

    a = raw.copy()
    w = a.warnings.astype(str)
    lines = [f"# Item I, supplementary (descriptive) analysis on instances {rng_txt}", "",
             f"All medians over instances {rng_txt} (ShaplEIG: those with an estimate). best30 = stored best baseline "
             f"(chosen on 30 instances); best10 = lowest median on instances {rng_txt} among the stored baselines.", "",
             "```", t.drop(columns=["headline"]).to_string(index=False, float_format=lambda x: f"{x:.3g}"), "```", "",
             "## Timing (seconds per call; ShaplEIG on one cluster core, stored E3 seconds for the others)", "",
             "```", tt.to_string(index=False, float_format=lambda x: f"{x:.3g}"), "```", "",
             "## Pooled timing by n", ""]
    ok = a[a.status == "ok"]
    for n, gg in ok.groupby("n"):
        lines.append(f"- n={n}: {len(gg)} calls, median {gg.seconds.median():.0f} s, p90 {gg.seconds.quantile(0.9):.0f} s, "
                     f"max {gg.seconds.max():.0f} s")
    lines.append(f"- all: median {ok.seconds.median():.0f} s, p90 {ok.seconds.quantile(0.9):.0f} s, max {ok.seconds.max():.0f} s; "
                 f"timeouts {int((a.status != 'ok').sum())} of {len(a)}")
    lines += ["", "## Warnings and accounting", "",
              f"- calls with 'Very small noise values' NumericalWarning: {int(w.str.contains('Very small noise').sum())} of {len(a)}",
              f"- calls with scipy_minimize OptimizationWarning (FAILURE): {int(w.str.contains('OptimizationWarning').sum())} "
              f"({', '.join(sorted(a[w.str.contains('OptimizationWarning')].unit))})",
              f"- calls with GP-fit failures logged by shapiq: {int((pd.to_numeric(a.gp_fit_failed) > 0).sum())}",
              f"- ok calls with n_distinct != budget: {int((ok.n_distinct != ok.budget).sum())}; with estimation_budget != budget: "
              f"{int((ok.estimation_budget != ok.budget).sum())}",
              f"- seed == instance in every row: {bool((a.seed == a.instance).all())}; distinct hosts: {a.host.nunique()} (cluster CPU node); "
              f"threads: {sorted(a.threads.unique())}",
              f"- |efficiency gap| of ShaplEIG (ok calls): median {ok.efficiency_gap.abs().median():.2e}, "
              f"max {ok.efficiency_gap.abs().max():.2e}"]
    G.write_atomic(os.path.join(G.RESULTS, "supplement.md"), ("\n".join(lines) + "\n").encode())
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
