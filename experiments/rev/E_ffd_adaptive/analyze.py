"""Item E analysis.

    .venv/bin/python experiments/rev/E_ffd_adaptive/analyze.py

Reads only the unit files (through collect.py) and the stored E2/E3 rows (read-only), and writes
``results/summary.md`` (machine-written), ``results/comparisons.csv``, ``results/table_alg2.csv`` and ``.tex``,
``results/branches.csv``, ``results/exactness.csv`` and ``results/fig_alg2.pdf``.

Orientation: every ratio is log10(nmse of the comparator / nmse of the
rule under test) (``e2_summarize.compare(rule, comparator)``; positive: the rule under test is more
accurate).  Verdict per setting: bootstrap 95 % interval of the median ratio over the instances
entirely above 0 "better", entirely below 0 "worse", otherwise "not distinguished" (side of the
rule under test).  Floor 1e-16, sensitivity 1e-12.
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import alg2  # noqa: E402
import collect  # noqa: E402
import run_units as RU  # noqa: E402

FLOOR = 1e-16
FLOOR_SENS = 1e-12
MIN_AVAILABLE = 15
RNG_SEED = 20261114
KEYS = ["bench", "dataset", "model"]
CMP_COLUMNS = ["comparison", "bench", "dataset", "n", "model", "realised_order", "in_class", "rule", "comparator",
               "orientation", "n_pairs", "median_log10_ratio", "ci_lo", "ci_hi", "verdict", "bound", "frac_won",
               "frac_tied", "frac_lost", "sign_p", "sign_p_holm", "rule_median_nmse", "rule_median_sqrt_nmse",
               "base_median_nmse", "base_median_sqrt_nmse", "ratio_floor_1e-12", "tag", "note"]


def E2S():
    import e2_summarize

    return e2_summarize


def verdict(lo: float, hi: float) -> str:
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return "not distinguished (no interval)"
    if lo > 0:
        return "better"
    if hi < 0:
        return "worse"
    return "not distinguished"


# =========================================================================== inputs
def valid(d: pd.DataFrame) -> pd.DataFrame:
    return d[d.status.astype(str).str.startswith("ok") & np.isfinite(pd.to_numeric(d.nmse, errors="coerce"))]


def per_instance(d: pd.DataFrame) -> pd.DataFrame:
    """Per (setting, instance, method, tag): nmse mean over seeds, first seed, costs."""
    d = valid(d).copy()
    d["budget_tag"] = d.budget_tag.astype(str).str.split("|")
    d = d.explode("budget_tag").sort_values("seed")
    return d.groupby(KEYS + ["n", "realised_order", "instance", "method", "kind", "budget_tag"], as_index=False).agg(
        nmse=("nmse", "mean"), nmse_seed0=("nmse", "first"), cost=("n_distinct", "mean"),
        cost_max=("n_distinct", "max"), budget=("budget", "max"), n_seeds=("seed", "nunique"))


def load_stored(settings: set) -> pd.DataFrame:
    """Stored E2/E3 rows (read-only) of the settings analysed: rules and baselines."""
    cols = ["dataset", "n", "model", "realised_order", "instance", "method", "kind", "budget_tag", "budget",
            "n_distinct", "seed", "nmse", "status"]
    out = []
    for bench in ("e2", "e3"):
        ds = {d for b, d, _ in settings if b == bench}
        if not ds:
            continue
        for ch in pd.read_csv(os.path.join(RU.EXP, "results", bench, "all_rows.csv"), usecols=cols,
                              chunksize=200_000, low_memory=False):
            ch = ch[ch.dataset.isin(ds) & (ch.instance < 30)]
            ch = ch[[(bench, d, m) in settings for d, m in zip(ch.dataset, ch.model)]]
            if len(ch):
                out.append(ch.assign(bench=bench))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=cols + ["bench"])


# =========================================================================== comparisons
def _cmp(rule: pd.Series, comp: pd.Series, rng) -> dict:
    E = E2S()
    c = E.compare(rule, comp, rng, FLOOR)
    c["ratio_floor_1e-12"] = E.compare(rule, comp, rng, FLOOR_SENS)["median_log10_ratio"]
    j = pd.concat([rule.rename("r"), comp.rename("b")], axis=1, join="inner").dropna()
    c["rule_median_sqrt_nmse"] = float(np.sqrt(j.r).median()) if len(j) else np.nan
    c["base_median_sqrt_nmse"] = float(np.sqrt(j.b).median()) if len(j) else np.nan
    c["verdict"] = verdict(c["ci_lo"], c["ci_hi"])
    return c


def best_baseline(pi: pd.DataFrame, tag: str) -> tuple[str | None, pd.Series | None, dict]:
    """Lowest median per-instance nmse among baselines available on >= 15 instances."""
    b = pi[(pi.kind == "baseline") & (pi.budget_tag == tag)]
    meds = {}
    for name, g in b.groupby("method"):
        if g.instance.nunique() >= MIN_AVAILABLE:
            meds[name] = float(g.nmse.median())
    if not meds:
        return None, None, meds
    best = min(meds, key=meds.get)
    return best, b[b.method == best].set_index("instance").nmse, meds


def covering_tag(stored_pi: pd.DataFrame, B: pd.Series) -> str | None:
    """C3a: the existing budget tag with the smallest median budget whose budget is >= B_i on
    every instance."""
    cand = []
    for tag, g in stored_pi[stored_pi.kind == "baseline"].groupby("budget_tag"):
        bud = g.groupby("instance").budget.max()
        bi = bud.reindex(B.index)
        if bi.notna().all() and (bi >= B).all():
            cand.append((float(bud.median()), tag))
    return min(cand)[1] if cand else None


def analyze_frames(new: pd.DataFrame, details: pd.DataFrame, stored: pd.DataFrame) -> dict:
    rng = np.random.default_rng(RNG_SEED)
    pin = per_instance(new)
    pis = per_instance(stored) if len(stored) else pin.iloc[:0]
    rows, table, br, ex = [], [], [], []
    for (bench, ds, model), g in pin[pin.method.isin(alg2.ALL_METHODS + ["ffd_rd"])].groupby(KEYS):
        n = int(g.n.iloc[0])
        order = int(g.realised_order.iloc[0])
        in_class = order <= 4
        head = dict(bench=bench, dataset=ds, n=n, model=model, realised_order=order, in_class=in_class)
        s = pis[(pis.bench == bench) & (pis.dataset == ds) & (pis.model == model)]

        def own(method, src):
            x = src[(src.method == method) & (src.budget_tag == method)]
            return x.set_index("instance")

        corr, shr = own(alg2.MAIN, g), own(alg2.SHRINK, g)
        ffd = own("ffd_rd", s) if len(own("ffd_rd", s)) else own("ffd_rd", g)
        hyb = own("hybrid", s)

        def add(comp, rule_name, rule_s, comp_name, comp_s, orient, tag="", note=""):
            c = _cmp(rule_s, comp_s, rng) if rule_s is not None and comp_s is not None else {}
            rows.append(dict(head, comparison=comp, rule=rule_name, comparator=comp_name, orientation=orient,
                             tag=tag, note=note, **c))
            return c

        c1a = add("C1a", alg2.MAIN, corr.nmse, "ffd_rd", ffd.nmse, "log10(nmse FFD-RD / nmse FFD-RD+corr)")
        c1b = add("C1b", "hybrid", hyb.nmse if len(hyb) else None, alg2.MAIN, corr.nmse,
                  "log10(nmse FFD-RD+corr / nmse hybrid)")
        add("C1b_seed0", "hybrid", hyb.nmse if len(hyb) else None, alg2.MAIN, corr.nmse_seed0,
            "log10(nmse FFD-RD+corr (LS seed j=0) / nmse hybrid)")
        add("C1a_seed0", alg2.MAIN, corr.nmse_seed0, "ffd_rd", ffd.nmse,
            "log10(nmse FFD-RD / nmse FFD-RD+corr (LS seed j=0))")
        add("C2", alg2.SHRINK, shr.nmse, "ffd_rd", ffd.nmse, "log10(nmse FFD-RD / nmse FFD-RD+shrink)")
        # C3b: rev pool at B_i (new stage-2 rows)
        best, bs, _ = best_baseline(pin[(pin.bench == bench) & (pin.dataset == ds) & (pin.model == model)],
                                    "ffd_rd_corr")
        c3b = add("C3b", alg2.MAIN, corr.nmse, f"best rev pool: {best}" if best else "rev pool: not run yet",
                  bs, "log10(nmse best baseline / nmse FFD-RD+corr)", tag="ffd_rd_corr")
        # C3a: stored E2/E3 pool at the smallest covering tag
        B = corr.cost_max if len(corr) else pd.Series(dtype=float)
        tag = covering_tag(s, B) if len(s) and len(B) else None
        if tag is None:
            add("C3a", alg2.MAIN, None, "stored E2/E3 pool: not covered", None,
                "log10(nmse best baseline / nmse FFD-RD+corr)", note="not covered")
        else:
            best_a, bsa, _ = best_baseline(s, tag)
            add("C3a", alg2.MAIN, corr.nmse, f"best stored E2/E3 pool: {best_a}", bsa,
                "log10(nmse best baseline / nmse FFD-RD+corr)", tag=tag)
        for v in (alg2.RESHRINK, alg2.TEXTREG, alg2.T2S):
            vv = own(v, g)
            if vv.empty:
                continue
            add("C6_vs_corr", v, vv.nmse, alg2.MAIN, corr.nmse, f"log10(nmse FFD-RD+corr / nmse {v})")
            add("C6_vs_hybrid", "hybrid", hyb.nmse if len(hyb) else None, v, vv.nmse,
                f"log10(nmse {v} / nmse hybrid)")
        # costs
        cost_corr = float(corr.cost.median()) if len(corr) else np.nan
        cost_hyb = float(hyb.cost.median()) if len(hyb) else np.nan
        dg = details[(details.bench == bench) & (details.dataset == ds) & (details.model == model)] \
            if len(details) else details
        dm = dg[dg.method == alg2.MAIN] if len(dg) else dg
        share_shrink = float((dm.branch == "shrink").mean()) if len(dm) else np.nan
        table.append(dict(head, cost_ffd_rd=float(ffd.cost.median()) if len(ffd) else np.nan,
                          cost_corr_median=cost_corr, cost_corr_min=float(corr.cost.min()) if len(corr) else np.nan,
                          cost_corr_max=float(corr.cost_max.max()) if len(corr) else np.nan, cost_hybrid=cost_hyb,
                          cost_ratio_corr_hybrid=cost_corr / cost_hyb if cost_hyb else np.nan,
                          cost_not_above_hybrid=bool(cost_corr <= cost_hyb) if np.isfinite(cost_hyb) else None,
                          share_shrink=share_shrink,
                          **{f"median_nmse_{k}": float(x.nmse.median()) if len(x) else np.nan
                             for k, x in (("ffd_rd", ffd), ("shrink", shr), ("corr", corr), ("hybrid", hyb))},
                          **{f"median_sqrt_nmse_{k}": float(np.sqrt(x.nmse).median()) if len(x) else np.nan
                             for k, x in (("ffd_rd", ffd), ("shrink", shr), ("corr", corr), ("hybrid", hyb))},
                          c3b_best=best or "", c3b_best_median_nmse=c3b.get("base_median_nmse", np.nan),
                          c1a_ratio=c1a.get("median_log10_ratio", np.nan), c1a_verdict=c1a.get("verdict", ""),
                          c1b_ratio=c1b.get("median_log10_ratio", np.nan), c1b_ci_lo=c1b.get("ci_lo", np.nan),
                          c1b_ci_hi=c1b.get("ci_hi", np.nan), c1b_verdict=c1b.get("verdict", ""),
                          c3b_ratio=c3b.get("median_log10_ratio", np.nan), c3b_verdict=c3b.get("verdict", "")))
        # C4 branches
        if len(dm):
            fits = dm.fit.fillna("").replace("", "none(shrink)").value_counts().to_dict()
            br.append(dict(head, runs=len(dm), share_shrink=share_shrink,
                           median_p_slope=float(dm.p_slope.median()), median_p_intercept=float(dm.p_intercept.median()),
                           median_r2=float(dm.r2.median()), share_decided_differently=float(dm.decided_differently.mean()),
                           fits="; ".join(f"{k}: {v}" for k, v in sorted(fits.items()))))
        # C5 exactness class
        if in_class and len(corr):
            runs = valid(new[(new.bench == bench) & (new.dataset == ds) & (new.model == model)
                             & (new.method == alg2.MAIN)])
            ffd_exact = set(ffd.index[ffd.nmse < FLOOR])
            rr = runs[runs.instance.isin(ffd_exact)]
            dd = dm.set_index(["instance", "seed"]) if len(dm) else None
            for branch in ("shrink", "spline"):
                sel = [dd.loc[(i, sd), "branch"] == branch if dd is not None and (i, sd) in dd.index else False
                       for i, sd in zip(rr.instance, rr.seed)]
                rb = rr[np.array(sel, dtype=bool)] if len(rr) else rr
                bad = rb[rb.nmse >= FLOOR]
                ex.append(dict(head, branch=branch, runs_ffd_exact=len(rb), runs_destroyed=len(bad),
                               median_nmse_destroyed=float(bad.nmse.median()) if len(bad) else np.nan,
                               median_extra_cost=float((rb.n_distinct - ffd.cost.reindex(rb.instance).values).median())
                               if len(rb) else np.nan))
    cmp_df = pd.DataFrame(rows).reindex(columns=CMP_COLUMNS)
    E = E2S()
    for comp in ("C1a", "C1b"):
        msk = cmp_df.comparison == comp
        cmp_df.loc[msk, "sign_p_holm"] = E.holm(cmp_df.loc[msk, "sign_p"].values)
    return dict(comparisons=cmp_df, table=pd.DataFrame(table), branches=pd.DataFrame(br), exactness=pd.DataFrame(ex))


def headline(res: dict) -> dict:
    t, c = res["table"], res["comparisons"]
    out_cls = t[~t.in_class.astype(bool)] if len(t) else t
    c1b = c[(c.comparison == "C1b") & (~c.in_class.astype(bool))]
    beats = c1b[c1b.verdict == "worse"]                     # interval of log10(corr / hybrid) below 0
    cheap = out_cls.set_index(KEYS).cost_not_above_hybrid if len(out_cls) else pd.Series(dtype=object)
    key = list(zip(beats.bench, beats.dataset, beats.model))
    n_cheap = sum(bool(cheap.get(k, False)) for k in key)
    return dict(settings_outside_class=len(out_cls), corr_beats_hybrid=len(beats),
                corr_beats_hybrid_cost_not_above=n_cheap, corr_beats_hybrid_higher_cost=len(beats) - n_cheap,
                corr_lower_point_median=int((c1b.median_log10_ratio < 0).sum()),
                c1b_ratio_range=(float(c1b.median_log10_ratio.min()), float(c1b.median_log10_ratio.max()))
                if len(c1b) else (np.nan, np.nan))


# =========================================================================== outputs
def sci(x) -> str:
    return "" if not np.isfinite(x) else f"{x:.2e}"


def write_tex(t: pd.DataFrame, path: str) -> None:
    lines = [r"\begin{tabular}{llrrrrrrrl}", r"\toprule",
             r"data set & model & $n$ & cost FFD-RD & cost +corr & cost hybrid & nmse +corr & nmse hybrid & "
             r"$\log_{10}(\mathrm{nmse}_{+corr}/\mathrm{nmse}_{hyb})$ & verdict (hybrid) \\", r"\midrule"]
    for r in t.itertuples():
        lines.append(f"{r.dataset.replace('_', ' ')} & {r.model} & {r.n} & {r.cost_ffd_rd:.0f} & "
                     f"{r.cost_corr_median:.0f} & {r.cost_hybrid:.0f} & {sci(r.median_nmse_corr)} & "
                     f"{sci(r.median_nmse_hybrid)} & {r.c1b_ratio:.2f} [{r.c1b_ci_lo:.2f}, {r.c1b_ci_hi:.2f}] & "
                     f"{r.c1b_verdict} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")


def md(d: pd.DataFrame, cols: list[str]) -> str:
    if d.empty:
        return "(none)\n"
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in d[cols].itertuples(index=False):
        out.append("| " + " | ".join(sci(v) if isinstance(v, float) and abs(v) < 1e-2 and v != 0 else
                                     (f"{v:.3g}" if isinstance(v, float) else str(v)) for v in r) + " |")
    return "\n".join(out) + "\n"


def figure(t: pd.DataFrame, path: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, grid, slate, up, down = "#15171C", "#676D78", "#E4E6EA", "#3A4150", "#EE5D3B", "#4F5FD6"
    groups = [("E2, n ≤ 15", (t.bench == "e2") & (t.n <= 15)), ("E2, n = 30", (t.bench == "e2") & (t.n == 30)),
              ("E2, n ≥ 79", (t.bench == "e2") & (t.n >= 79)), ("E3", t.bench == "e3")]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.4))
    for ax, (title, m) in zip(axes, groups):
        d = t[m]
        for r in d.itertuples():
            ax.annotate("", xy=(r.cost_corr_median, max(r.median_nmse_corr, FLOOR)),
                        xytext=(r.cost_ffd_rd, max(r.median_nmse_ffd_rd, FLOOR)),
                        arrowprops=dict(arrowstyle="->", color=muted, lw=0.8))
            ax.scatter(r.cost_hybrid, max(r.median_nmse_hybrid, FLOOR), marker="*", s=60, color=up, zorder=3)
            if np.isfinite(r.c3b_best_median_nmse):
                ax.scatter(r.cost_corr_median, max(r.c3b_best_median_nmse, FLOOR), s=14, color=down, zorder=3)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(title, loc="left", color=ink, fontsize=10, fontweight="bold")
        ax.grid(True, color=grid, lw=0.5)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.tick_params(colors=muted, labelsize=8)
        ax.set_xlabel("distinct coalitions (median)", color=muted, fontsize=8)
    axes[0].set_ylabel("median nmse", color=muted, fontsize=8)
    fig.suptitle("FFD-RD → FFD-RD+corr (arrows), hybrid (stars), best rev-pool baseline at +corr's cost (dots)",
                 x=0.01, ha="left", color=ink, fontsize=10)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    _ = slate


def write_outputs(res: dict, val: dict, out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    res["comparisons"].to_csv(os.path.join(out_dir, "comparisons.csv"), index=False)
    res["table"].to_csv(os.path.join(out_dir, "table_alg2_all.csv"), index=False)
    t = res["table"]
    tout = t[~t.in_class.astype(bool)] if len(t) else t
    tout.to_csv(os.path.join(out_dir, "table_alg2.csv"), index=False)
    res["branches"].to_csv(os.path.join(out_dir, "branches.csv"), index=False)
    res["exactness"].to_csv(os.path.join(out_dir, "exactness.csv"), index=False)
    if len(tout):
        write_tex(tout, os.path.join(out_dir, "table_alg2.tex"))
    if len(t):
        figure(t, os.path.join(out_dir, "fig_alg2.pdf"))
    h = headline(res)
    c = res["comparisons"]
    L = ["# Item E: FFD-RD with Algorithm 2 — report", "",
         "Orientation of every ratio: log10(nmse of the comparator / nmse of the rule under test); positive = the "
         "rule under test is more accurate. Verdict: bootstrap 95 % interval of the median ratio over instances "
         "(above 0 better / below 0 worse / otherwise not distinguished), floor 1e-16 (1e-12 sensitivity column). "
         "C3b = rev pool (new runs at B_i); C3a = against the stored E2/E3 pool.", "",
         "## Headline (26 settings outside the exactness class)", "",
         f"- settings outside the class: {h['settings_outside_class']}",
         f"- FFD-RD+corr more accurate than the hybrid (C1b interval below 0): {h['corr_beats_hybrid']} "
         f"(at a cost not above the hybrid's: {h['corr_beats_hybrid_cost_not_above']}; at a higher cost: "
         f"{h['corr_beats_hybrid_higher_cost']}); point median lower: {h['corr_lower_point_median']}",
         f"- range of median log10(nmse FFD-RD+corr / nmse hybrid): {h['c1b_ratio_range']}", ""]
    for comp, title in (("C1b", "C1b: rule under test hybrid, comparator FFD-RD+corr"),
                        ("C1a", "C1a: rule under test FFD-RD+corr, comparator FFD-RD"),
                        ("C2", "C2: rule under test FFD-RD+shrink, comparator FFD-RD"),
                        ("C3b", "C3b: rule under test FFD-RD+corr, comparator best rev-pool baseline at B_i"),
                        ("C3a", "C3a: rule under test FFD-RD+corr, comparator best stored E2/E3 baseline at the covering tag")):
        L += [f"## {title}", "", md(c[c.comparison == comp],
                                    ["bench", "dataset", "model", "comparator", "rule_median_nmse",
                                     "rule_median_sqrt_nmse", "base_median_nmse", "base_median_sqrt_nmse",
                                     "median_log10_ratio", "ci_lo", "ci_hi", "verdict", "ratio_floor_1e-12",
                                     "frac_won", "sign_p", "sign_p_holm"]), ""]
    L += ["## C4: branches (FFD-RD+corr)", "", md(res["branches"], list(res["branches"].columns)) if len(res["branches"]) else "(none)", "",
          "## C5: exactness class", "", md(res["exactness"], list(res["exactness"].columns)) if len(res["exactness"]) else "(none)", "",
          "## Validation (V1, V2)", ""]
    for uid, v in val.get("paper_games", {}).items():
        L.append(f"- {uid}: passed = {v.get('passed')}; checks = {v.get('checks')}; reported = {v.get('reported')}")
    with open(os.path.join(out_dir, "summary.md"), "w") as fh:
        fh.write("\n".join(L) + "\n")


def main() -> int:
    units = collect.load_units()
    new, details, val = collect.tables(units)
    if new.empty:
        print("no rows yet")
        return 0
    settings = set(zip(new.bench, new.dataset, new.model))
    stored = load_stored(settings)
    res = analyze_frames(new, details, stored)
    write_outputs(res, val, RU.RESULTS)
    print(f"written {RU.rel(os.path.join(RU.RESULTS, 'summary.md'))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
