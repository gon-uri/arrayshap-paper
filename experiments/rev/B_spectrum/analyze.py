"""Item B analysis: decomposition table, primary outcomes P1 / P2, secondary outcomes, figures.

    .venv/bin/python experiments/rev/B_spectrum/analyze.py

Refuses to run unless ``results/DONE`` exists (written by collect.py when all 39 units are present
and every check passed).  Re-runnable from the unit files alone (plus the stored E2/E3 inputs
``paired.csv`` and ``all_rows.csv``, read only).
 "Primary outcome".

Ratio orientation everywhere: log10(nmse comparator / nmse hybrid); positive = the hybrid is more
accurate.  Margins are "against the stored E2/E3 pool".
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(os.path.dirname(HERE))
RESULTS = os.path.join(HERE, "results")
FLOOR = 1e-16
FLOOR_SENS = 1e-12
TARGET = ["E3 mlp", "E3 knn"]
COMPARISON = ["E3 svm", "E2 rf (n<=15)", "E2 rf (n>=30)"]
OFF_CLASSES = ["E3 svm", "E3 mlp", "E3 knn", "E2 xgb6 (n<=15)", "E2 rf (n<=15)", "E2 xgb6 (n>=30)", "E2 rf (n>=30)"]
IN_CLASS = {"poly2", "poly3", "xgb2", "xgb3", "xgb4"}
RATIO_HEADER = ("log10(nmse best baseline / nmse hybrid), against the stored E2/E3 pool; "
                "positive: the hybrid is more accurate")


# =========================================================================== decision rules (tested)
def class_of(block: str, model: str, n: int) -> str:
    if model in IN_CLASS:
        return f"in-class {model}"
    if block == "e3":
        return f"E3 {model}"
    return f"E2 {model} ({'n<=15' if n <= 16 else 'n>=30'})"


def verdict(lo: float, hi: float) -> str:
    """Interval rule (on log10(comparator / hybrid))."""
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return "not available"
    if lo > 0:
        return "better"
    if hi < 0:
        return "worse"
    return "not distinguished"


def p1_rule(settings: pd.DataFrame, col: str = "qs_med") -> dict:
    """Verdict 'supported' / 'partly supported' / 'not supported' on the per-setting
    median quadrature share.  Settings whose statistic is undefined are left out and counted."""
    s = settings[settings.cls.isin(TARGET + COMPARISON)]
    undefined = s[~np.isfinite(s[col])]
    s = s[np.isfinite(s[col])]
    tgt, cmp_ = s[s.cls.isin(TARGET)][col], s[s.cls.isin(COMPARISON)][col]
    cmed = s.groupby("cls")[col].median()
    out = dict(n_target=int(len(tgt)), n_comparison=int(len(cmp_)), n_undefined=int(len(undefined)),
               min_target=float(tgt.min()) if len(tgt) else np.nan,
               max_comparison=float(cmp_.max()) if len(cmp_) else np.nan,
               class_medians={k: float(v) for k, v in cmed.items()})
    if any(c not in cmed for c in TARGET + COMPARISON):
        out["verdict"] = "not decidable (a class has no defined setting)"
    elif out["min_target"] > out["max_comparison"]:
        out["verdict"] = "supported"
    elif min(cmed[c] for c in TARGET) > max(cmed[c] for c in COMPARISON):
        out["verdict"] = "partly supported"
    else:
        out["verdict"] = "not supported"
    return out


def p2_rule(settings: pd.DataFrame) -> dict:
    """Attribution of the margin gap between mlp/knn and svm/rf settings."""
    tgt = settings[settings.cls.isin(TARGET)]
    cmp_ = settings[settings.cls.isin(COMPARISON)]
    G_h = float(tgt.log_nmse_hyb_med.median() - cmp_.log_nmse_hyb_med.median())
    G_b = float(tgt.log_nmse_best_med.median() - cmp_.log_nmse_best_med.median())
    D = G_h - G_b
    out = dict(G_h=G_h, G_b=G_b, D=D, s_h=np.nan)
    if not np.isfinite(D):
        out["label"] = "not decidable"
    elif D <= 0:
        out["label"] = "the margin is not smaller on mlp/knn (against the stored pool)"
    else:
        s_h = G_h / D
        out["s_h"] = s_h
        out["label"] = "hybrid side" if s_h >= 2 / 3 else ("baseline side" if s_h <= 1 / 3 else "both sides")
    return out


def lg(x, floor=FLOOR):
    return np.log10(np.maximum(np.asarray(x, dtype=float), floor))


# =========================================================================== stored inputs
def stored_best(src: str) -> pd.DataFrame:
    p = pd.read_csv(os.path.join(EXP, "results", src, "paired.csv"))
    h = p[(p.rule == "hybrid") & p.is_best].copy()
    h["best"] = h.baseline.str.replace("best: ", "", regex=False)
    return h


def best_per_instance(src: str, best: pd.DataFrame) -> pd.DataFrame:
    """Per instance nmse of the setting's best baseline at the hybrid's budget, seeds averaged, as in
    e2_summarize.per_instance (valid rows: status ok* and finite nmse; budget tags exploded)."""
    cols = ["dataset", "model", "instance", "method", "kind", "budget_tag", "nmse", "status"]
    d = pd.read_csv(os.path.join(EXP, "results", src, "all_rows.csv"), usecols=cols, low_memory=False)
    d = d[d.kind == "baseline"]
    d = d[d.status.astype(str).str.startswith("ok") & np.isfinite(d.nmse)]
    d = d.assign(budget_tag=d.budget_tag.astype(str).str.split("|")).explode("budget_tag")
    d = d[d.budget_tag == "hybrid"]
    key = best[["dataset", "model", "best"]].rename(columns={"best": "method"})
    d = d.merge(key, on=["dataset", "model", "method"])
    return d.groupby(["dataset", "model", "instance"], as_index=False).nmse.mean().rename(columns={"nmse": "nmse_best"})


# =========================================================================== analysis
def spearman(a, b) -> float:
    from scipy.stats import spearmanr

    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3 or np.ptp(a[ok]) == 0 or np.ptp(b[ok]) == 0:
        return np.nan
    return float(spearmanr(a[ok], b[ok]).statistic)


def per_setting(dec: pd.DataFrame, best: pd.DataFrame, bpi: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    gates = []
    dec = dec.copy()
    dec["cls"] = [class_of(b, m, n) for b, m, n in zip(dec.block, dec.model, dec.n)]
    dec = dec.merge(bpi, on=["dataset", "model", "instance"], how="left")
    rows = []
    for (block, ds, n, model), g in dec.groupby(["block", "dataset", "n", "model"]):
        cls = g.cls.iloc[0]
        use = g[g.small_norm == 0]
        r = dict(block=block, dataset=ds, n=int(n), model=model, cls=cls, n_games=len(g),
                 n_small_norm=int((g.small_norm == 1).sum()), n_qs_undefined=int((~np.isfinite(use.qs)).sum()))
        for c in ("nmse", "sqrt_nmse", "q", "a", "x", "qs", "as", "xs", "QF", "a_5", "a_6", "a_ge7", "mid56",
                  "tail5", "tail7", "s_nmse", "s_q", "s_a", "s_x", "h22_nmse", "h22_pred_nmse"):
            v = use[c].astype(float)
            r[f"{c}_med"] = float(np.nanmedian(v)) if np.isfinite(v).any() else np.nan
        src = "e3" if block == "e3" else "e2"
        sb = best[(best.src == src) & (best.dataset == ds) & (best.model == model)]
        if len(sb) == 1 and use.nmse_best.notna().any():
            sb = sb.iloc[0]
            nb, nh = use.nmse_best.values, use.nmse.values
            lr = lg(nb) - lg(nh)
            r.update(best=sb.best, margin=float(sb.median_log10_ratio), ci_lo=float(sb.ci_lo), ci_hi=float(sb.ci_hi),
                     verdict=verdict(float(sb.ci_lo), float(sb.ci_hi)), margin_floor_1e12=float(sb["ratio_floor_1e-12"]),
                     margin_recomputed=float(np.median(lr)), n_best=int(np.isfinite(nb).sum()),
                     log_nmse_best_med=float(np.median(lg(nb))), log_nmse_hyb_med=float(np.median(lg(nh))),
                     nmse_best_med=float(np.median(nb)),
                     oracle_margin_q=float(np.median(lg(nb) - lg(use.q.values))),
                     oracle_margin_a=float(np.median(lg(nb) - lg(use.a.values))),
                     within_rho_q=spearman(lr, lg(use.q.values)), within_rho_tail7=spearman(lr, lg(use.tail7.values)))
            # consistency with the stored summary (the analysis must reproduce the stored margin)
            if len(use) == 30 and abs(r["margin_recomputed"] - r["margin"]) > 1e-9:
                gates.append(f"{block} {ds} {model}: recomputed margin {r['margin_recomputed']:.12g} != stored {r['margin']:.12g}")
            if len(use) == 30 and abs(r["nmse_best_med"] - float(sb.base_median_nmse)) > 1e-9 * abs(float(sb.base_median_nmse)):
                gates.append(f"{block} {ds} {model}: best-baseline median nmse differs from paired.csv")
        rows.append(r)
    return pd.DataFrame(rows), gates


def class_table(st: pd.DataFrame) -> pd.DataFrame:
    rows = []
    cols = ["nmse_med", "sqrt_nmse_med", "q_med", "a_med", "x_med", "qs_med", "as_med", "xs_med", "QF_med", "a_5_med",
            "a_6_med", "a_ge7_med", "tail7_med", "mid56_med", "nmse_best_med", "margin"]
    for cls in OFF_CLASSES:
        g = st[st.cls == cls]
        if g.empty:
            continue
        r = dict(cls=cls, n_settings=len(g))
        for c in cols:
            v = g[c].astype(float) if c in g else pd.Series(dtype=float)
            v = v[np.isfinite(v)]
            r[c] = float(v.median()) if len(v) else np.nan
            r[c + "_lo"] = float(v.min()) if len(v) else np.nan
            r[c + "_hi"] = float(v.max()) if len(v) else np.nan
        r["log_nmse_best_med"] = float(g.log_nmse_best_med.median())
        r["log_nmse_hyb_med"] = float(g.log_nmse_hyb_med.median())
        r["verdicts"] = "; ".join(f"{k} {v}" for k, v in g.verdict.value_counts().items())
        rows.append(r)
    return pd.DataFrame(rows)


def correlations(st: pd.DataFrame) -> pd.DataFrame:
    off = st[st.cls.isin(OFF_CLASSES)].copy()
    preds = {"log10 tail7": lg(off.tail7_med), "log10 q": lg(off.q_med), "log10 a": lg(off.a_med),
             "mid56": off.mid56_med.values, "log10 nmse_best": off.log_nmse_best_med.values}
    rows = []
    for name, v in preds.items():
        off["_p"] = v
        rho = spearman(off.margin, off._p)
        lodo = []
        for ds in sorted(off.dataset.unique()):
            k = off[off.dataset != ds]
            lodo.append(spearman(k.margin, k._p))
        rows.append(dict(predictor=name, n_settings=len(off), spearman=rho, lodo_min=float(np.nanmin(lodo)),
                         lodo_max=float(np.nanmax(lodo))))
    return pd.DataFrame(rows)


# =========================================================================== output
def fmt(x, sci=True):
    if x is None or not np.isfinite(x):
        return "n/a"
    return f"{x:.2e}" if sci else f"{x:.2f}"


def write_tex(ct: pd.DataFrame, path: str) -> None:
    lines = [r"% item B decomposition table: medians over settings of per-setting medians, [range]",
             r"% margin: " + RATIO_HEADER,
             r"\begin{tabular}{lrrrrrrrr}", r"\toprule",
             r"class & settings & nmse & $q$ & $a$ & $q/\mathrm{nmse}$ & $a/\mathrm{nmse}$ & $x/\mathrm{nmse}$ & margin \\",
             r"\midrule"]
    for _, r in ct.iterrows():
        lines.append(f"{r.cls} & {r.n_settings} & {fmt(r.nmse_med)} & {fmt(r.q_med)} & {fmt(r.a_med)} & "
                     f"{fmt(r.qs_med, False)} & {fmt(r.as_med, False)} & {fmt(r.xs_med, False)} & {fmt(r.margin, False)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")


def figures(spec: pd.DataFrame, st: pd.DataFrame) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sys.path.insert(0, HERE)
    import spectrum_lib as L

    ink, ink2, grid, slate = "#15171C", "#4A505C", "#E4E6EA", "#3A4150"
    up, down = "#EE5D3B", "#4F5FD6"
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": grid, "axes.labelcolor": ink2, "xtick.color": ink2,
                         "ytick.color": ink2, "axes.spines.top": False, "axes.spines.right": False})
    made = []

    def panel_bars(ax, sub, kmax):
        per_ds = sub.groupby(["dataset", "k"]).N_k.median().unstack(0)
        per_ds = per_ds.reindex(range(1, kmax + 1))
        med, lo, hi = per_ds.median(axis=1), per_ds.min(axis=1), per_ds.max(axis=1)
        ks = np.arange(1, kmax + 1)
        ax.axvspan(4.5, 6.5, color=grid, alpha=0.6, lw=0)
        ax.bar(ks, med.values, width=0.6, color=slate)
        ax.vlines(ks, lo.values, hi.values, color=ink2, lw=0.8)
        ax.set_yscale("log")
        ax.set_ylim(1e-12, 1e4)
        ax.grid(axis="y", color=grid, lw=0.5)
        ax.set_xticks(ks[::2] if kmax > 10 else ks)
        ax2 = ax.twinx()
        ax2.plot(ks, [abs(L.r_hybrid(k)) for k in ks], color=up, lw=1.4, label="|r(k)| hybrid")
        ax2.plot(ks, [abs(L.r_h22(k)) for k in ks], color=down, lw=1.0, ls="--", label="|r(k)| H(2,2)")
        ax2.plot(ks, [abs(L.r_simpson(k)) for k in ks], color=ink2, lw=1.0, ls=":", label="|r(k)| Simpson")
        ax2.set_ylim(0, 2.0)
        ax2.spines["right"].set_visible(True)
        return ax2

    panels = [("e3", "svm", "E3 svm"), ("e3", "mlp", "E3 mlp"), ("e3", "knn", "E3 knn"),
              ("e2_small", "xgb6", "E2 xgb6"), ("e2_small", "rf", "E2 rf")]
    fig, axes = plt.subplots(1, 5, figsize=(13, 3.0), sharey=True)
    for ax, (block, model, title) in zip(axes, panels):
        sub = spec[(spec.block == block) & (spec.model == model)]
        ax2 = panel_bars(ax, sub, 16)
        ax.set_title(title, loc="left", fontsize=9, color=ink)
        ax.set_xlabel("order k")
    axes[0].set_ylabel("median N_k = ||c_k||^2 / ||phi||^2")
    ax2.legend(loc="upper right", frameon=False, fontsize=7)
    fig.suptitle("Interaction spectrum by order and the relative error weights |r(k)| (n <= 16; orders 5-6 shaded: array only)",
                 x=0.01, ha="left", fontsize=10, fontweight="bold", color=ink)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        p = os.path.join(RESULTS, f"fig_spectrum.{ext}")
        fig.savefig(p, dpi=150)
        made.append(p)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(7, 3.0), sharey=True)
    for ax, model in zip(axes, ["xgb6", "rf"]):
        sub = spec[(spec.block == "e2_large") & (spec.model == model)]
        panel_bars(ax, sub, 8)
        ax.set_title(f"E2 {model}, n = 30, 79, 101", loc="left", fontsize=9, color=ink)
        ax.set_xlabel("order k")
    axes[0].set_ylabel("median N_k")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        p = os.path.join(RESULTS, f"fig_spectrum_large.{ext}")
        fig.savefig(p, dpi=150)
        made.append(p)
    plt.close(fig)

    cats = {"E3 svm": "#2F6DB5", "E3 mlp": "#D9480F", "E3 knn": "#C2255C", "E2 xgb6 (n<=15)": "#2B8A3E",
            "E2 xgb6 (n>=30)": "#5C940D", "E2 rf (n<=15)": "#5F3DC4", "E2 rf (n>=30)": "#862E9C"}
    off = st[st.cls.isin(OFF_CLASSES)]
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.3), sharey=True)
    for ax, col, lab in zip(axes, ["q_med", "a_med"], ["log10 q (quadrature part)", "log10 a (array part)"]):
        for cls, g in off.groupby("cls"):
            ax.scatter(lg(g[col]), g.margin, s=22, color=cats.get(cls, slate), label=cls, zorder=3)
        ax.grid(color=grid, lw=0.5)
        ax.set_xlabel(lab)
    axes[0].set_ylabel("margin, log10(nmse best / nmse hybrid)")
    axes[1].legend(frameon=False, fontsize=7, loc="best")
    fig.suptitle("Margin over the best baseline (stored E2/E3 pool) against the two parts of the hybrid's error",
                 x=0.01, ha="left", fontsize=10, fontweight="bold", color=ink)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        p = os.path.join(RESULTS, f"fig_margin.{ext}")
        fig.savefig(p, dpi=150)
        made.append(p)
    plt.close(fig)
    return made


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(fmt(v) if isinstance(v, float) else str(v) for v in r.values) + " |")
    return "\n".join(out)


def main() -> int:
    if not os.path.exists(os.path.join(RESULTS, "DONE")):
        print("results/DONE missing: run all units and collect.py first (analysis starts only after DONE)")
        return 1
    dec = pd.read_csv(os.path.join(RESULTS, "decomp.csv"))
    spec = pd.read_csv(os.path.join(RESULTS, "spectrum.csv"))
    val = pd.read_csv(os.path.join(RESULTS, "validation.csv"))
    best = pd.concat([stored_best("e2").assign(src="e2"), stored_best("e3").assign(src="e3")], ignore_index=True)
    bpi = pd.concat([best_per_instance("e2", best[best.src == "e2"]), best_per_instance("e3", best[best.src == "e3"])],
                    ignore_index=True)
    st, gates = per_setting(dec, best, bpi)
    if gates:
        print("ANALYSIS CONSISTENCY GATE FAILED (stopped):\n  " + "\n  ".join(gates))
        with open(os.path.join(RESULTS, "analysis_gate_failed.txt"), "w") as fh:
            fh.write("\n".join(gates) + "\n")
        return 1
    st.to_csv(os.path.join(RESULTS, "settings.csv"), index=False)
    ct = class_table(st)
    ct.to_csv(os.path.join(RESULTS, "table_decomposition.csv"), index=False)
    write_tex(ct, os.path.join(RESULTS, "table_decomposition.tex"))
    p1 = p1_rule(st)
    p1_qf = p1_rule(st, "QF_med")
    p2 = p2_rule(st)
    cor = correlations(st)
    cor.to_csv(os.path.join(RESULTS, "correlations.csv"), index=False)
    spec["cls"] = [class_of(b, m, n) for b, m, n in zip(spec.block, spec.model, spec.n)]
    spec_cls = spec[spec.cls.isin(OFF_CLASSES)].groupby(["cls", "k"])[["N_k", "share_k", "proj_k", "M_k", "a_k"]].median()
    spec_cls.to_csv(os.path.join(RESULTS, "spectrum_by_class.csv"))
    figs = figures(spec, st)
    off = st[st.cls.isin(OFF_CLASSES)]
    inc = st[~st.cls.isin(OFF_CLASSES)]
    pass_cols = [c for c in val.columns if c.endswith("_pass")]
    vsum = pd.DataFrame([dict(check=c[:-5], applied=int(val[c].notna().sum()), failed=int((val[c] == False).sum()),  # noqa: E712
                              max_resid=float(np.nanmax(val[[k for k in val.columns if k.startswith(c[:2]) and "resid" in k]].values))
                              if any(k.startswith(c[:2]) and "resid" in k for k in val.columns) else np.nan)
                         for c in pass_cols if c != "all_pass"])

    L = []
    L.append("# Item B: interaction spectrum and error decomposition of the hybrid — report\n")
    L.append(f"Games: {len(dec)} ({int(dec.small_norm.sum())} with ||phi||^2 < 1e-12, left out of medians). "
             f"Off-class settings: {len(off)}. All checks V1-V8 passed (results/DONE).\n")
    L.append("## Validation gates\n")
    L.append(md_table(vsum) + "\n")
    L.append(f"In-class settings (validation only, V8): {len(inc)}; max per-setting median q = "
             f"{fmt(inc.q_med.max())}, a = {fmt(inc.a_med.max())}.\n")
    L.append("## Primary outcome P1 (error split of the hybrid)\n")
    L.append("Wording: for each model class, the median over settings of the per-setting median "
             "quadrature share qs = q/nmse, with the medians of as, xs, q, a, x, nmse and QF. Expectation: qs larger on "
             "mlp and knn than on svm and the random forests (8 mlp/knn settings against 4 svm + 7 rf settings).\n")
    L.append(f"**Verdict: {p1['verdict']}.** Smallest per-setting median qs among the {p1['n_target']} mlp/knn settings: "
             f"{fmt(p1['min_target'])}; largest among the {p1['n_comparison']} svm/rf settings: {fmt(p1['max_comparison'])}; "
             f"settings with undefined qs: {p1['n_undefined']}. Class medians of qs: "
             + ", ".join(f"{k} {fmt(v)}" for k, v in p1["class_medians"].items()) + ".\n")
    L.append("xgb6: the quadrature part is exactly zero by `prop:oa` (c) on every game (realised order <= 6); "
             "its qs = 0 is structural and is not counted as evidence.\n")
    L.append(f"(Secondary, the original QF rule applied to the same sets: {p1_qf['verdict']}.)\n")
    L.append("Decomposition table (medians over settings of per-setting medians; [min, max] over settings). Margin: "
             + RATIO_HEADER + ".\n")
    show = ct[["cls", "n_settings", "nmse_med", "sqrt_nmse_med", "q_med", "a_med", "x_med", "qs_med", "qs_med_lo",
               "qs_med_hi", "as_med", "xs_med", "QF_med", "a_5_med", "a_6_med", "a_ge7_med", "tail7_med", "mid56_med",
               "nmse_best_med", "margin", "margin_lo", "margin_hi", "verdicts"]]
    L.append(md_table(show) + "\n")
    L.append("## Primary outcome P2 (margin split, against the stored E2/E3 pool)\n")
    L.append(f"G_h (hybrid side) = {p2['G_h']:.3f}, G_b (baseline side) = {p2['G_b']:.3f}, margin gap D = G_h - G_b = "
             f"{p2['D']:.3f}, s_h = {fmt(p2['s_h'], False)}. **Attribution: {p2['label']}.**\n")
    L.append(md_table(ct[["cls", "n_settings", "margin", "log_nmse_best_med", "log_nmse_hyb_med", "verdicts"]]) + "\n")
    L.append("## Per-setting values\n")
    L.append(md_table(st[["block", "dataset", "n", "model", "best", "margin", "verdict", "margin_floor_1e12",
                          "log_nmse_best_med", "log_nmse_hyb_med", "q_med", "a_med", "qs_med", "as_med", "xs_med",
                          "QF_med", "mid56_med", "tail7_med", "oracle_margin_q", "oracle_margin_a",
                          "n_small_norm", "n_qs_undefined"]]) + "\n")
    L.append("## Secondary outcomes\n")
    L.append("Correlations across the off-class settings (Spearman of the margin with each predictor; leave-one-data-set-"
             "out range). Descriptive; no p-values (settings share data sets).\n")
    L.append(md_table(cor) + "\n")
    L.append(f"Within settings (30 instances): Spearman of the per-instance log ratio with log10 q: median "
             f"{fmt(np.nanmedian(off.within_rho_q), False)} [{fmt(np.nanmin(off.within_rho_q), False)}, "
             f"{fmt(np.nanmax(off.within_rho_q), False)}]; with log10 tail7: median {fmt(np.nanmedian(off.within_rho_tail7), False)} "
             f"[{fmt(np.nanmin(off.within_rho_tail7), False)}, {fmt(np.nanmax(off.within_rho_tail7), False)}].\n")
    L.append("Spectrum by class: `spectrum_by_class.csv`; figures: " + ", ".join(os.path.basename(f) for f in figs) + ".\n")
    L.append("Oracle margins (kind = oracle; not an equal-information comparison) are in the per-setting table.\n")
    L.append("## Further analyses\n")
    L.append("None.\n")
    with open(os.path.join(RESULTS, "report.md"), "w") as fh:
        fh.write("\n".join(L))
    with open(os.path.join(RESULTS, "primary.json"), "w") as fh:
        json.dump(dict(P1=p1, P1_QF=p1_qf, P2=p2), fh, indent=1, default=float)
    print(json.dumps(dict(P1=p1, P2=p2), indent=1, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
