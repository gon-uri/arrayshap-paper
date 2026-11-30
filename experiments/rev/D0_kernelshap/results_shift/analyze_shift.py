"""Item D0 re-scored with the shift.

    PYTHONPATH=experiments/vendor:experiments .venv/bin/python \
        experiments/rev/D0_kernelshap/results_shift/analyze_shift.py [--work DIR] [--conv raw,P,S]

D0's question: does replacing the stored KernelSHAP (shapiq's solve) by KernelSHAP-stable change any
verdict or count?  Here the same question is asked with shifted values.  Per stored row (one seed)
    nmse_sh = max(sq_err - gap^2 / n, 0) / |phi|^2,   gap = `efficiency_gap` (common.run_call)
(`R_shift/r_lib.nmse_sh_from_stored`, imported).  No model call.

The item's own code runs unchanged (analyze.main, report_tables.*); only the rows it reads are
replaced, through its module globals (STORED, d0_lib.E2_ROWS / E3_ROWS / RESULTS), by shifted copies
in a work folder:
  raw (R, gate)  the stored files; must reproduce results/analysis and results/report
  P   (primary)  every row of E2, E3 and D0 shifted: rules, FFD-RD, every baseline, both KernelSHAPs
  S   (secondary) only our rules (kind == "rule") shifted; FFD-RD, baselines and both KernelSHAPs raw
Writes results_shift/<conv>/analysis/ and <conv>/report/ (the item's file names), gate_raw.csv,
summary_shift.md (GENERATED).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
ITEM = os.path.dirname(HERE)
REV = os.path.dirname(ITEM)
sys.path.insert(0, ITEM)
import d0_lib as L  # noqa: E402
import analyze as A0  # noqa: E402  (D0's analyze; imported before R_shift is on the path)
import report_tables as RT  # noqa: E402

sys.path.insert(1, os.path.join(REV, "R_shift"))
import r_lib as RL  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

warnings.filterwarnings("ignore")
CONVS = ["raw", "P", "S"]
ORIG = dict(E2=L.E2_ROWS, E3=L.E3_ROWS, D0=os.path.join(L.RESULTS, "all_rows.csv"), RESULTS=L.RESULTS)


def rel(p):
    return os.path.relpath(p, L.ROOT)


def shift_file(src: str, dst: str, conv: str) -> dict:
    d = pd.read_csv(src, low_memory=False)
    nm = pd.to_numeric(d.nmse, errors="coerce")
    sh = RL.nmse_sh_from_stored(d.sq_err, d.efficiency_gap, d.n, d.exact_norm_sq)
    m = np.isfinite(nm.values)
    if conv == "S":
        m &= (d.kind == "rule").values
    if np.isnan(sh[m]).any():
        raise RuntimeError(f"missing gap on valid rows of {rel(src)}")
    d.loc[m, "nmse"] = sh[m]
    if "sqrt_nmse" in d.columns:
        d.loc[m, "sqrt_nmse"] = np.sqrt(sh[m])
    d.to_csv(dst, index=False)
    return dict(file=rel(src), rows=len(d), rows_shifted=int(m.sum()))


def run(conv: str, work: str) -> dict:
    out = os.path.join(HERE, conv)
    an, rp = os.path.join(out, "analysis"), os.path.join(out, "report")
    os.makedirs(an, exist_ok=True)
    os.makedirs(rp, exist_ok=True)
    info = {}
    if conv == "raw":
        e2, e3, d0, res_dir = ORIG["E2"], ORIG["E3"], ORIG["D0"], ORIG["RESULTS"]
    else:
        wd = os.path.join(work, conv)
        os.makedirs(wd, exist_ok=True)
        e2, e3 = os.path.join(wd, "e2_rows.csv"), os.path.join(wd, "e3_rows.csv")
        res_dir = wd
        d0 = os.path.join(wd, "all_rows.csv")
        info["E2"] = shift_file(ORIG["E2"], e2, conv)
        info["E3"] = shift_file(ORIG["E3"], e3, conv)
        if conv == "P":
            info["D0"] = shift_file(ORIG["D0"], d0, conv)
        else:                                   # S: KernelSHAP rows are baselines, kept raw
            import shutil
            shutil.copyfile(ORIG["D0"], d0)
    # redirect the item's module globals to the rows of this convention
    L.E2_ROWS, L.E3_ROWS, L.RESULTS = e2, e3, res_dir
    A0.STORED = {"E2": e2, "E3": e3}
    RT.AN, RT.OUT = an, rp
    try:
        A0.main(["--rows", d0, "--out", an])
        RT.main()
    finally:
        L.E2_ROWS, L.E3_ROWS, L.RESULTS = ORIG["E2"], ORIG["E3"], ORIG["RESULTS"]
        A0.STORED = {"E2": ORIG["E2"], "E3": ORIG["E3"]}
    with open(os.path.join(out, "rows_used.json"), "w") as fh:
        json.dump(dict(convention=conv, shifted=info), fh, indent=1)
    return info


# =========================================================================== gate
def cmp_csv(new: str, old: str, keys: list[str]) -> dict:
    a, b = pd.read_csv(new), pd.read_csv(old)
    for k in keys:
        a[k], b[k] = a[k].astype(str), b[k].astype(str)
    j = a.merge(b, on=keys, how="outer", suffixes=("_n", "_o"), indicator=True)
    nd, maxd, cols = 0, 0.0, set()
    for c in [c for c in b.columns if c in a.columns and c not in keys]:
        x, y = j[c + "_n"], j[c + "_o"]
        if x.dtype == bool or y.dtype == bool or x.dtype == object or y.dtype == object:
            x, y = x.astype(object).fillna('').astype(str), y.astype(object).fillna('').astype(str)
        xn = pd.to_numeric(x, errors="coerce").astype(float)
        yn = pd.to_numeric(y, errors="coerce").astype(float)
        if xn.notna().any() or yn.notna().any():
            both = xn.notna() & yn.notna() & np.isfinite(xn) & np.isfinite(yn)
            d = np.abs(xn[both] - yn[both])
            if len(d):
                maxd = max(maxd, float(d.max()))
            k = int((d > 1e-12).sum()) + int((xn.isna() != yn.isna()).sum())
        else:
            k = int((x.astype(object).fillna('').astype(str) != y.astype(object).fillna('').astype(str)).sum())
        if k:
            cols.add(c)
        nd += k
    return dict(output=rel(old), rows_new=len(a), rows_stored=len(b), unmatched=int((j._merge != "both").sum()),
                cells_differing=nd, max_abs_numeric_diff=maxd, columns_differing=";".join(sorted(cols)))


def gate() -> pd.DataFrame:
    n, o = os.path.join(HERE, "raw"), L.RESULTS
    cell = ["bench", "dataset", "model", "budget_tag"]
    g = [cmp_csv(f"{n}/analysis/cells_A_stored_vs_stable.csv", f"{o}/analysis/cells_A_stored_vs_stable.csv", cell),
         cmp_csv(f"{n}/analysis/cells_B_plain_vs_stable.csv", f"{o}/analysis/cells_B_plain_vs_stable.csv", cell),
         cmp_csv(f"{n}/analysis/cells_C_stored_vs_plain.csv", f"{o}/analysis/cells_C_stored_vs_plain.csv", cell),
         cmp_csv(f"{n}/analysis/best_baseline.csv", f"{o}/analysis/best_baseline.csv",
                 ["bench", "dataset", "model", "rule"]),
         cmp_csv(f"{n}/report/hybrid_vs_ks.csv", f"{o}/report/hybrid_vs_ks.csv", ["bench", "dataset", "model"]),
         cmp_csv(f"{n}/report/targets.csv", f"{o}/report/targets.csv", ["bench", "dataset", "model", "target"]),
         cmp_csv(f"{n}/report/per_setting.csv", f"{o}/report/per_setting.csv", ["bench", "dataset", "model"]),
         cmp_csv(f"{n}/report/order2.csv", f"{o}/report/order2.csv", ["bench", "dataset", "model", "budget_tag", "budget"]),
         cmp_csv(f"{n}/report/fig4_curves.csv", f"{o}/report/fig4_curves.csv", ["bench", "dataset", "model", "budget"])]
    a = json.load(open(f"{n}/analysis/analysis.json"))
    b = json.load(open(f"{o}/analysis/analysis.json"))
    for k in ("A", "B", "C_platform", "kadd2"):
        g.append(dict(output=f"{rel(o)}/analysis/analysis.json [{k}]", rows_new=1, rows_stored=1, unmatched=0,
                      cells_differing=int(json.dumps(a[k], sort_keys=True) != json.dumps(b[k], sort_keys=True)),
                      max_abs_numeric_diff=np.nan, columns_differing=""))
    ca, cb = a["best"].get("changes", {}), b["best"].get("changes", {})
    g.append(dict(output=f"{rel(o)}/analysis/analysis.json [best.changes]", rows_new=1, rows_stored=1, unmatched=0,
                  cells_differing=int(ca != cb), max_abs_numeric_diff=np.nan, columns_differing=""))
    return pd.DataFrame(g)


# =========================================================================== summary
def load(conv):
    d = os.path.join(HERE, conv)
    r = dict(js=json.load(open(f"{d}/analysis/analysis.json")))
    for k, p in (("A", "analysis/cells_A_stored_vs_stable.csv"), ("best", "analysis/best_baseline.csv"),
                 ("hk", "report/hybrid_vs_ks.csv"), ("tg", "report/targets.csv"), ("o2", "report/order2.csv"),
                 ("f4", "report/fig4_curves.csv"), ("ps", "report/per_setting.csv"), ("k2", "analysis/kadd2_check.csv")):
        r[k] = pd.read_csv(os.path.join(d, p))
    return r


def md(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def summary(gt: pd.DataFrame):
    R = {c: load(c) for c in CONVS}
    L_ = ["# Item D0 re-scored with the shift (generated by analyze_shift.py; do not edit)", "",
          "Shift per stored row (per seed) through the projection identity nmse_sh = max(sq_err - gap^2/n, 0)/|phi|^2. "
          "**raw** = stored values (gate); **P** = every method shifted (rules, FFD-RD, every baseline, both "
          "KernelSHAPs; best baseline re-selected); **S** = our rules shifted, FFD-RD and all baselines as stored. "
          "D0's own code (analyze.main, report_tables) on the rows of each convention; same generator seeds. "
          "Orientation as in D0: log10(nmse stored KS / nmse KS-stable) for A, log10(nmse baseline / nmse rule) "
          "elsewhere; positive = the second-named more accurate.", "",
          "## Gate: raw against the stored outputs", "", md(list(gt.columns), gt.values.tolist()), ""]
    # A
    rows = []
    for c in CONVS:
        a = R[c]["js"]["A"]
        v = a["verdicts"]
        rows.append([c, a["cells"], f"{v.get('better', 0)}/{v.get('not distinguished', 0)}/{v.get('worse', 0)}",
                     f"{a['median_range'][0]:+.4f} to {a['median_range'][1]:+.2f}", a["cells_beyond_1_1"],
                     a["rows"]["stable_less_accurate_by_1_1"]])
    L_ += ["## (1) Stored KernelSHAP against KernelSHAP-stable (A), 485 cells", "",
           md(["convention", "cells", "stable better / n.d. / worse", "median log10 range", "cells beyond factor 1.1",
               "runs where stable is >1.1x less accurate"], rows), ""]
    a0, ap = R["raw"]["A"], R["P"]["A"]
    k = ["bench", "dataset", "model", "budget_tag"]
    j = a0.merge(ap, on=k, suffixes=("_r", "_p"))
    ch = j[j.verdict_r != j.verdict_p]
    L_ += [f"Cells whose A-verdict differs raw -> P: {len(ch)}"
           + (": " + "; ".join(f"{r.bench} {r.dataset} {r.model} {r.budget_tag}: {r.verdict_r} -> {r.verdict_p} "
                                f"({r.median_log10_ratio_r:+.3g} -> {r.median_log10_ratio_p:+.3g})"
                                for r in ch.head(40).itertuples()) if len(ch) else "") + ".", ""]
    # per setting outside order two
    rows = []
    for c in CONVS:
        p = R[c]["ps"]
        o2 = p.model.isin(["xgb2", "poly2"])
        rows.append([c, f"{p[~o2].A_min.min():+.4f} to {p[~o2].A_max.max():+.3f}",
                     f"{p[o2].A_min.min():+.2f} to {p[o2].A_max.max():+.2f}",
                     int((p[o2].budgets_beyond_factor2.fillna('').astype(str).str.len() > 0).sum())])
    L_ += ["Per setting (report/per_setting.csv):", "",
           md(["convention", "A cell range, 48 settings without order two", "A cell range, 12 order-two settings",
               "order-two settings with a budget beyond factor 2"], rows), ""]
    # best baseline
    rows = []
    for c in CONVS:
        ch_ = R[c]["js"]["best"].get("changes", {})
        rows.append([c] + [ch_.get(x, "n/a") for x in ("hybrid_best_changed", "hybrid_best_changed_material",
                                                       "hybrid_verdict_changed", "any_rule_best_changed",
                                                       "any_rule_best_changed_material", "any_rule_verdict_changed")])
    L_ += ["## (2) Best baseline and verdicts with KernelSHAP replaced by KernelSHAP-stable (375 + 55 cells)", "",
           md(["convention", "hybrid: best changed", "material", "hybrid: verdict changed", "any rule: best changed",
               "material", "any rule: verdict changed"], rows), ""]
    for c in CONVS:
        b = R[c]["best"]
        x = b[b.best_changed | b.verdict_changed]
        L_.append(f"- {c}: " + ("; ".join(f"{r.bench} {r.dataset} {r.model} {r.rule}: {r.best_stored} "
                                          f"{r.median_log10_ratio_stored:+.3f} {r.verdict_stored} -> {r.best_stable} "
                                          f"{r.median_log10_ratio_stable:+.3f} {r.verdict_stable}"
                                          for r in x.itertuples()) if len(x) else "no change"))
    L_.append("")
    # hybrid vs KS
    rows = []
    for c in CONVS:
        h = R[c]["hk"]
        o = h[h.off_class]
        rows.append([c, len(o), int((o.lo_stable > 0).sum()),
                     f"{o.hybrid_vs_ks_stable.min():.2f} to {o.hybrid_vs_ks_stable.max():.2f}",
                     f"{o.hybrid_vs_ks_stored.min():.2f} to {o.hybrid_vs_ks_stored.max():.2f}",
                     f"{(o.hybrid_vs_ks_stable - o.hybrid_vs_ks_stored).abs().max():.4f}",
                     f"{o.ks_stable_rank_among_baselines.min()} to {o.ks_stable_rank_among_baselines.max()}",
                     f"{o.log10_ks_stable_over_best.min():.2f}"])
    L_ += ["## Hybrid against KernelSHAP at the hybrid's budget, 26 settings outside the class", "",
           md(["convention", "settings", "hybrid better than KS-stable", "median log10 ratio vs KS-stable",
               "vs stored KS", "largest |stable - stored| (dex)", "rank of KS-stable among baselines",
               "smallest log10(KS-stable / best other)"], rows), "",
           "In S the hybrid is shifted and KernelSHAP is not; in P both are; the ranks in S and raw are among raw "
           "baselines, in P among shifted ones.", ""]
    # targets
    rows = []
    for c in CONVS:
        t = R[c]["tg"]
        only = t.ks_stable_cheapest_or_tied & (t.ks_stable < t.best_other_baseline) & (t.ks_stable < t.best_rule)
        rows.append([c, len(t), int(t.winner_changes.sum()), int(only.sum()),
                     int((t.ks_stable < t.ks_stored).sum())])
    L_ += ["## (3) Evaluations to a target (report/targets.csv)", "",
           md(["convention", "cells", "cheapest count or KS winner changes", "KS-stable strictly cheapest of all",
               "KS-stable reaches earlier than stored KS"], rows), ""]
    for c in CONVS:
        t = R[c]["tg"]
        x = t[t.winner_changes]
        if len(x):
            L_.append(f"- {c}: " + "; ".join(f"{r.bench} {r.dataset} {r.model} {r.target:g}: cheapest "
                                              f"{r.cheapest_stored:g} -> {r.cheapest_stable:g}" for r in x.itertuples()))
    L_.append("")
    # order two
    rows = []
    for c in CONVS:
        o = R[c]["o2"]
        full = o[~o.odd_budget]
        rows.append([c, int(o.rows.sum()), int(o.exact_stable.sum()), int(o.exact_stored.sum()),
                     int(full.not_exact_full_rank_even.sum()), f"{full.max_nmse_stable_full_rank_even.max():.2g}"])
    L_ += ["## (4) Order-two games (report/order2.csv)", "",
           md(["convention", "stable runs", "exact (stable)", "exact (stored)",
               "not exact though paired and full rank", "largest nmse there"], rows), ""]
    # fig 4
    rows = []
    for c in CONVS:
        f = R[c]["f4"]
        for (b, ds, m), g in f.groupby(["bench", "dataset", "model"]):
            i = g.log10_stored_over_stable.abs().idxmax()
            rows.append([c, f"{b} {ds} {m}", f"{g.loc[i].log10_stored_over_stable:+.3f}", f"{g.loc[i].budget:g}",
                         f"{g.loc[i].stored:.3g} -> {g.loc[i].stable:.3g}"])
    L_ += ["## Figure 4 dashed line (report/fig4_curves.csv)", "",
           md(["convention", "panel", "largest log10(stored / stable)", "budget", "median nmse stored -> stable"], rows),
           ""]
    rows = []
    for c in CONVS:
        k2 = R[c]["js"]["kadd2"]
        rows.append([c, k2["rows"], f"{k2['max_rel_diff_nmse']:.2g}", k2["above_1e_6"]])
    L_ += ["## Paired kADD-SHAP-2 against KernelSHAP-stable where theory says equal", "",
           md(["convention", "runs", "largest relative nmse difference", "above 1e-6"], rows), ""]
    with open(os.path.join(HERE, "summary_shift.md"), "w") as fh:
        fh.write("\n".join(L_) + "\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", default=None)
    ap.add_argument("--conv", default="raw,P,S")
    ap.add_argument("--summary-only", action="store_true")
    a = ap.parse_args(argv)
    work = a.work or tempfile.mkdtemp(prefix="d0_shift_")
    if not a.summary_only:
        for c in a.conv.split(","):
            print(f"convention {c}", flush=True)
            run(c, work)
    gt = gate()
    gt.to_csv(os.path.join(HERE, "gate_raw.csv"), index=False)
    summary(gt)
    print(f"wrote {rel(HERE)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
