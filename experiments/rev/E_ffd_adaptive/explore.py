"""Item E, further analyses (labelled "exploratory" wherever reported).

    .venv/bin/python experiments/rev/E_ffd_adaptive/explore.py [--paper-games]

Reads the unit files (through collect.py) and the stored E2/E3 rows (read-only). Writes to results/:
* ``exploratory_simpson.csv``: per setting, the Simpson rule with the hybrid's shared array (stored
  ``simpson_oa`` rows) against FFD-RD+corr, each at its own cost; rule under test Simpson, ratio
  log10(nmse FFD-RD+corr / nmse Simpson); plus the hybrid against FFD-RD (stored), for context.
* ``exploratory_branch_runs.csv``: per setting outside the exactness class and per branch, the
  (instance, seed) runs of FFD-RD+corr and how its nmse compares with FFD-RD and FFD-RD+shrink.
* ``exploratory_costs.csv``: extra distinct coalitions of FFD-RD+corr over FFD-RD per n and branch,
  the authors' undeduplicated count, and the cost ratio to the hybrid.
* ``exploratory_shrink_factor.csv``: |shrink factor - 1| per setting.
* ``exploratory_c3b_availability.csv``: rev-pool baselines available on fewer than 30 instances.
* with ``--paper-games``: ``exploratory_paper_games.json``: V1/V2 run again with the same seeds,
  recording the branch and loss under the paper-text regression direction as well (about 2 min).
"""
from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import alg2  # noqa: E402
import analyze as A  # noqa: E402
import collect  # noqa: E402
import run_units as RU  # noqa: E402

OUT = RU.RESULTS


def simpson(new, stored, rng):
    E = A.E2S()
    pin = A.per_instance(new)
    pis = A.per_instance(stored)
    rows = []
    for (bench, ds, model), g in pin[pin.method == alg2.MAIN].groupby(A.KEYS):
        s = pis[(pis.bench == bench) & (pis.dataset == ds) & (pis.model == model)]
        own = lambda m, src: src[(src.method == m) & (src.budget_tag == m)].set_index("instance")  # noqa: E731
        corr, sim, hyb, ffd = own(alg2.MAIN, g), own("simpson_oa", s), own("hybrid", s), own("ffd_rd", s)
        head = dict(bench=bench, dataset=ds, n=int(g.n.iloc[0]), model=model,
                    realised_order=int(g.realised_order.iloc[0]), in_class=int(g.realised_order.iloc[0]) <= 4,
                    cost_simpson=float(sim.cost.median()), cost_corr=float(corr.cost.median()),
                    cost_hybrid=float(hyb.cost.median()),
                    median_nmse_simpson=float(sim.nmse.median()), median_nmse_corr=float(corr.nmse.median()))
        c = E.compare(sim.nmse, corr.nmse, rng, A.FLOOR)
        h = E.compare(hyb.nmse, ffd.nmse, rng, A.FLOOR)
        rows.append(dict(head, sim_vs_corr=c["median_log10_ratio"], sim_lo=c["ci_lo"], sim_hi=c["ci_hi"],
                         sim_verdict=A.verdict(c["ci_lo"], c["ci_hi"]), sim_frac_won=c["frac_won"],
                         hyb_vs_ffd=h["median_log10_ratio"], hyb_ffd_lo=h["ci_lo"], hyb_ffd_hi=h["ci_hi"],
                         hyb_ffd_verdict=A.verdict(h["ci_lo"], h["ci_hi"])))
    return pd.DataFrame(rows)


def branch_runs(new, details):
    v = A.valid(new)
    s1 = v[v.stage == "s1"]
    corr = s1[s1.method == alg2.MAIN][A.KEYS + ["n", "realised_order", "instance", "seed", "nmse", "n_distinct"]]
    ffd = s1[s1.method == "ffd_rd"][A.KEYS + ["instance", "nmse", "n_distinct"]].rename(
        columns={"nmse": "nmse_ffd", "n_distinct": "cost_ffd"})
    shr = s1[s1.method == alg2.SHRINK][A.KEYS + ["instance", "nmse"]].rename(columns={"nmse": "nmse_shrink"})
    det = details[details.method == alg2.MAIN][A.KEYS + ["instance", "seed", "branch", "authors_count",
                                                       "shrink_factor", "fit"]]
    r = corr.merge(ffd, on=A.KEYS + ["instance"]).merge(shr, on=A.KEYS + ["instance"]).merge(
        det, on=A.KEYS + ["instance", "seed"])
    fl = lambda x: np.maximum(x, A.FLOOR)  # noqa: E731
    r["l_vs_ffd"] = np.log10(fl(r.nmse_ffd) / fl(r.nmse))        # > 0: corr more accurate than FFD-RD
    r["l_vs_shrink"] = np.log10(fl(r.nmse_shrink) / fl(r.nmse))  # > 0: corr more accurate than shrink
    r["extra"] = r.n_distinct - r.cost_ffd
    r["extra_authors"] = r.authors_count - r.cost_ffd
    r["in_class"] = r.realised_order <= 4
    return r


def summarise_branches(r):
    out = []
    for (bench, ds, model, branch), g in r[~r.in_class].groupby(A.KEYS + ["branch"]):
        out.append(dict(bench=bench, dataset=ds, n=int(g.n.iloc[0]), model=model, branch=branch, runs=len(g),
                        better_than_ffd=int((g.l_vs_ffd > 0).sum()), worse_than_ffd=int((g.l_vs_ffd < 0).sum()),
                        median_l_vs_ffd=float(g.l_vs_ffd.median()),
                        better_than_shrink=int((g.l_vs_shrink > 0).sum()),
                        worse_than_shrink=int((g.l_vs_shrink < 0).sum()),
                        median_l_vs_shrink=float(g.l_vs_shrink.median()), median_extra=float(g.extra.median())))
    return pd.DataFrame(out)


def costs(r, table):
    out = []
    hyb = table.groupby("n").cost_hybrid.median()
    for (n, branch), g in r.groupby(["n", "branch"]):
        out.append(dict(n=int(n), branch=branch, runs=len(g), cost_ffd=float(g.cost_ffd.median()),
                        extra_median=float(g.extra.median()), extra_min=int(g.extra.min()), extra_max=int(g.extra.max()),
                        extra_rel=float((g.extra / g.cost_ffd).median()),
                        extra_authors_median=float(g.extra_authors.median()),
                        cost_corr_median=float(g.n_distinct.median()), cost_hybrid=float(hyb.get(n, np.nan)),
                        ratio_corr_hybrid=float(g.n_distinct.median() / hyb.get(n, np.nan))))
    return pd.DataFrame(out)


def shrink_factor(r):
    g = r.drop_duplicates(A.KEYS + ["instance"])
    return g.groupby(A.KEYS + ["n", "in_class"]).shrink_factor.apply(
        lambda s: float(np.median(np.abs(s - 1)))).rename("median_abs_factor_minus_1").reset_index()


def availability(new):
    v = new[(new.stage == "s2")]
    ok = v.status.astype(str).str.startswith("ok")
    g = v.assign(ok=ok).groupby(A.KEYS + ["n", "method"]).apply(
        lambda d: d[d.ok].instance.nunique(), include_groups=False).rename("instances_available").reset_index()
    return g[g.instances_available < 30]


def paper_games():
    import paper_games as PG

    res = {}
    for kind in ("wvg", "airport"):
        game = PG.WVG.paper() if kind == "wvg" else PG.Airport.paper()
        n, m = game.n, RU.PAPER[kind]["m"]
        exact = game.exact()
        reps = []
        for rep in range(RU.REPS):
            gr = alg2.ffd_rd_corr(game, n, perm_seed=rep, ls_seeds=[rep], m=m, small_variant=False)
            sr = gr.seeds[0]
            rec = {"rep": rep}
            for meth, tag in ((alg2.MAIN, "code"), (alg2.TEXTREG, "text")):
                d = sr.details[meth]
                rec[f"branch_{tag}"] = d["branch"]
                rec[f"authors_{tag}"] = d["authors_count"]
                rec[f"loss_{tag}"] = float(np.sum((sr.estimates[meth] - exact) ** 2))
            rec["loss_alg1"] = float(np.sum((gr.alg1.phi - exact) ** 2))
            reps.append(rec)
        d = pd.DataFrame(reps)
        summ = {}
        for tag in ("code", "text"):
            sh = d[d[f"branch_{tag}"] == "shrink"]
            sp = d[d[f"branch_{tag}"] == "spline"]
            summ[tag] = dict(share_shrink=len(sh) / len(d),
                             authors_shrink=float(sh[f"authors_{tag}"].median()) if len(sh) else None,
                             authors_spline=float(sp[f"authors_{tag}"].median()) if len(sp) else None,
                             median_loss=float(d[f"loss_{tag}"].median()))
        summ["median_loss_alg1"] = float(d.loss_alg1.median())
        res[kind] = summ
    with open(os.path.join(OUT, "exploratory_paper_games.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps(res, indent=1))


def main() -> int:
    units = collect.load_units()
    new, details, _ = collect.tables(units)
    stored = A.load_stored(set(zip(new.bench, new.dataset, new.model)))
    rng = np.random.default_rng(A.RNG_SEED + 1)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.max_rows", 200)
    sim = simpson(new, stored, rng)
    sim.to_csv(os.path.join(OUT, "exploratory_simpson.csv"), index=False)
    r = branch_runs(new, details)
    sb = summarise_branches(r)
    sb.to_csv(os.path.join(OUT, "exploratory_branch_runs.csv"), index=False)
    table = pd.read_csv(os.path.join(OUT, "table_alg2_all.csv"))
    c = costs(r, table)
    c.to_csv(os.path.join(OUT, "exploratory_costs.csv"), index=False)
    sf = shrink_factor(r)
    sf.to_csv(os.path.join(OUT, "exploratory_shrink_factor.csv"), index=False)
    av = availability(new)
    av.to_csv(os.path.join(OUT, "exploratory_c3b_availability.csv"), index=False)
    print(sim.to_string(float_format=lambda x: f"{x:.3g}"))
    print(sb.to_string(float_format=lambda x: f"{x:.3g}"))
    print(c.to_string(float_format=lambda x: f"{x:.3g}"))
    print(sf.to_string(float_format=lambda x: f"{x:.3g}"))
    print(av.to_string())
    if "--paper-games" in sys.argv:
        paper_games()
    return 0


if __name__ == "__main__":
    sys.exit(main())
