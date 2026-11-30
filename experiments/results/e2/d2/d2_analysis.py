#!/usr/bin/env python
"""D2: error-versus-budget view of E2 (calls-to-target, budget multipliers, figures).

Reads ../all_rows.csv and ../model_info.csv (read-only); writes only into this directory.
Conventions follow e2_summarize.py: valid rows = status startswith 'ok' and finite nmse; a baseline
budget shared by several rules ('a|b' tags) is listed under each tag; seeds are averaged (mean
nmse) within an instance; medians / quartiles are over instances; nmse < 1e-16 is exact.
"""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
E2 = os.path.dirname(HERE)
FLOOR = 1e-16
TARGETS = [1e-2, 1e-3, 1e-4, 1e-6, 1e-8, 1e-12]
RULES = ["hermite(1,1)", "hermite(2,1)", "hermite(2,2)", "hermite(3,2)", "simpson_oa", "hybrid", "ffd_rd"]
GAME_KEYS = ["dataset", "n", "model", "realised_order", "instance", "budget_tag", "method", "kind"]
MODELS = ["xgb2", "xgb3", "xgb4", "xgb6", "rf"]


def ngroup(n):
    return "n<=15" if n <= 15 else ("n=30" if n == 30 else "n>=79")


# ------------------------------------------------------------------ 1. curves
def load():
    df = pd.read_csv(os.path.join(E2, "all_rows.csv"), low_memory=False)
    df["status"] = df.status.astype(str)
    df = df[df.status.str.startswith("ok") & np.isfinite(df.nmse)].copy()
    df["budget_tag"] = df.budget_tag.astype(str).str.split("|")
    df = df.explode("budget_tag")
    # a rule is listed only under its own tag
    df = df[(df.kind == "baseline") | (df.budget_tag == df.method)]
    pi = df.groupby(GAME_KEYS, as_index=False).agg(nmse=("nmse", "mean"), budget=("budget", "first"),
                                                   seeds=("seed", "nunique"))
    return pi


def curves_table(pi):
    rows = []
    for key, g in pi.groupby(["dataset", "n", "model", "realised_order", "method", "kind", "budget_tag"]):
        x = g.nmse.values
        rows.append(dict(zip(["dataset", "n", "model", "order_bound", "method", "kind", "budget_tag"], key),
                         budget=float(np.median(g.budget)), budget_min=int(g.budget.min()), budget_max=int(g.budget.max()),
                         n_instances=len(g), n_exact=int((x < FLOOR).sum()),
                         median_nmse=float(np.median(x)), q25_nmse=float(np.quantile(x, 0.25)),
                         q75_nmse=float(np.quantile(x, 0.75)), seeds=int(g.seeds.max())))
    c = pd.DataFrame(rows)
    # a shared baseline run (tag 'hybrid|ffd_rd') can appear as two identical points; keep one
    c = c.drop_duplicates(["dataset", "model", "method", "budget", "median_nmse"])
    c = c.sort_values(["n", "dataset", "model", "kind", "method", "budget"]).reset_index(drop=True)
    return c


# ------------------------------------------------------------------ 2. calls to target
def calls_to_target(b, e, t):
    """b ascending budgets, e median nmse (clipped at FLOOR). Returns (calls, how).
    how: 'at_min' (target met at the smallest measured budget; true need <= calls), 'measured' (met at a
    measured point whose predecessor misses it - only when that point is exact: step, no interpolation),
    'interp', 'extrap', 'not_reached'."""
    b = np.asarray(b, float)
    e = np.maximum(np.asarray(e, float), FLOOR)
    if e[0] <= t:
        return b[0], "at_min"
    for i in range(1, len(b)):
        if e[i] <= t:
            if e[i] <= FLOOR * 1.000001:       # jump to exactness (regression hits its term count): no power law
                return b[i], "measured"
            lb0, lb1, le0, le1 = np.log(b[i - 1]), np.log(b[i]), np.log(e[i - 1]), np.log(e[i])
            return float(np.exp(lb0 + (np.log(t) - le0) * (lb1 - lb0) / (le1 - le0))), "interp"
    k = min(3, len(b))
    if k < 2:
        return np.nan, "not_reached"
    slope = np.polyfit(np.log(b[-k:]), np.log(e[-k:]), 1)[0]
    if slope >= -0.05:
        return np.inf, "not_reached"
    return float(b[-1] * (t / e[-1]) ** (1.0 / slope)), "extrap" if k == 3 else "extrap2"


def method_calls(cur, t):
    """Per method of one cell: calls to reach t."""
    out = {}
    for m, g in cur.groupby("method"):
        g = g.sort_values("budget")
        if g.kind.iloc[0] != "baseline":
            r = g.iloc[0]
            out[m] = (r.budget, "rule") if max(r.median_nmse, FLOOR) <= t else (np.nan, "rule_miss")
        else:
            out[m] = calls_to_target(g.budget.values, g.median_nmse.values, t)
    return out


def classify(winners):
    rules = [w for w in winners if w in RULES]
    bases = [w for w in winners if w not in RULES and w != "exhaustive"]
    if "exhaustive" in winners and not rules and not bases:
        return "exhaustive", "exhaustive"
    if rules and bases:
        return "tie rule=baseline", "tie: " + "/".join(rules) + " = " + "/".join(bases[:2]) + ("…" if len(bases) > 2 else "")
    if rules:
        if "hybrid" in rules:
            return "hybrid", "hybrid" + ("" if len(rules) == 1 else " (=" + "/".join(r for r in rules if r != "hybrid") + ")")
        return "other rule", "/".join(rules)
    return "baseline", "/".join(bases)


def winners_table(curves, info):
    rows = []
    for (ds, model), cur in curves.groupby(["dataset", "model"]):
        n = int(cur.n.iloc[0])
        order = int(cur.order_bound.iloc[0])
        for t in TARGETS:
            mc = method_calls(cur, t)
            for mode in ("measured", "with_extrap"):
                ok = {"interp", "measured", "at_min", "rule"} | ({"extrap", "extrap2"} if mode == "with_extrap" else set())
                cand = {m: c for m, (c, how) in mc.items() if how in ok and np.isfinite(c)}
                cand["exhaustive"] = 2.0 ** n
                best = min(cand.values())
                win = sorted([m for m, c in cand.items() if c <= best * (1 + 1e-9)])
                cat, label = classify(win)
                base = {m: c for m, c in cand.items() if m not in RULES and m != "exhaustive"}
                rule = {m: c for m, c in cand.items() if m in RULES}
                bb = min(base, key=base.get) if base else None
                br = min(rule, key=rule.get) if rule else None
                rows.append(dict(dataset=ds, n=n, model=model, order_bound=order, target=t, mode=mode,
                                 winner_class=cat, winner=label, winner_calls=best,
                                 winner_how=",".join(sorted({mc[w][1] for w in win if w in mc})) or "exhaustive",
                                 best_rule=br, best_rule_calls=rule.get(br, np.nan),
                                 best_baseline=bb, best_baseline_calls=base.get(bb, np.nan),
                                 best_baseline_how=mc[bb][1] if bb else "",
                                 hybrid_calls=cand.get("hybrid", np.nan), exhaustive_calls=2.0 ** n))
    w = pd.DataFrame(rows)
    w["n_group"] = w.n.map(ngroup)
    w["order_group"] = np.where(w.order_bound <= 4, "order<=4", "order>4")
    return w


def per_method_calls(curves):
    rows = []
    for (ds, model), cur in curves.groupby(["dataset", "model"]):
        for t in TARGETS:
            for m, (c, how) in method_calls(cur, t).items():
                rows.append(dict(dataset=ds, n=int(cur.n.iloc[0]), model=model,
                                 order_bound=int(cur.order_bound.iloc[0]), target=t, method=m, calls=c, how=how))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ 3. budget multiplier
def multipliers(curves):
    rows = []
    for (ds, model), cur in curves.groupby(["dataset", "model"]):
        n = int(cur.n.iloc[0])
        for _, r in cur[cur.kind != "baseline"].iterrows():
            e = max(r.median_nmse, FLOOR)
            if e <= FLOOR:
                continue          # rule exact (median): no finite multiplier
            best, bhow, bm = np.inf, "not_reached", None
            for m, g in cur[cur.kind == "baseline"].groupby("method"):
                g = g.sort_values("budget")
                c, how = calls_to_target(g.budget.values, g.median_nmse.values, e)
                if np.isfinite(c) and c < best:
                    best, bhow, bm = c, how, m
            # best baseline at the rule's own budget
            same = cur[(cur.kind == "baseline") & (cur.budget_tag == r.method)]
            bsame = same.loc[same.median_nmse.idxmin()] if len(same) else None
            rows.append(dict(dataset=ds, n=n, model=model, order_bound=int(r.order_bound), rule=r.method,
                             rule_budget=r.budget, rule_median_nmse=r.median_nmse,
                             best_baseline_same_budget=None if bsame is None else bsame.method,
                             its_median_nmse=np.nan if bsame is None else bsame.median_nmse,
                             rule_wins_at_budget=None if bsame is None else bool(r.median_nmse < bsame.median_nmse),
                             cheapest_baseline_for_rule_error=bm, its_calls=best, how=bhow,
                             factor=best / r.budget if np.isfinite(best) else np.inf,
                             factor_is_upper_bound=(bhow == "at_min"),
                             factor_vs_exhaustive=2.0 ** n / r.budget))
    m = pd.DataFrame(rows)
    m["n_group"] = m.n.map(ngroup)
    m["order_group"] = np.where(m.order_bound <= 4, "order<=4", "order>4")
    return m


# ------------------------------------------------------------------ 4. figures
# Baselines shown per panel, rule fixed before plotting: the K_SHOW baselines with the lowest mean
# log10(median nmse) over the cell's budget grid (among those run at every budget of the cell),
# plus KernelSHAP.  Colours are fixed per method (Paul Tol 'muted', colour-blind safe) in every panel.
K_SHOW = 4
COLORS = {"OddSHAP-eta": "#332288", "OddSHAP": "#88CCEE", "PermutationAntithetic": "#CC6677",
          "OddSHAP-eta5": "#117733", "kADDSHAP-3": "#AA4499", "kADDSHAP-2-unpaired": "#DDCC77",
          "LeverageSHAP": "#44AA99", "kADDSHAP-2": "#999933", "RegressionMSR": "#882255",
          "PolySHAP-3": "#555555", "KernelSHAP": "#777777", "Permutation": "#555555", "SVARM": "#555555"}
RULE_MARK = {"hermite(1,1)": "v", "hermite(2,1)": "^", "hermite(2,2)": "D", "hermite(3,2)": "P",
             "simpson_oa": "s", "ffd_rd": "X", "hybrid": "*"}
RULE_SHORT = {"hermite(1,1)": "H(1,1)", "hermite(2,1)": "H(2,1)", "hermite(2,2)": "H(2,2)", "hermite(3,2)": "H(3,2)",
              "simpson_oa": "Simpson-OA", "ffd_rd": "FFD-RD", "hybrid": "hybrid"}
SHORT = {"KernelSHAP": "KernelSHAP", "LeverageSHAP": "LeverageSHAP", "kADDSHAP-2": "kADD-2", "kADDSHAP-2-unpaired": "kADD-2 unpaired",
         "kADDSHAP-3": "kADD-3", "PolySHAP-3": "PolySHAP-3", "OddSHAP": "OddSHAP", "OddSHAP-eta": "OddSHAP-η",
         "OddSHAP-eta5": "OddSHAP-η5", "RegressionMSR": "RegressionMSR", "Permutation": "Permutation",
         "PermutationAntithetic": "Perm. antithetic", "SVARM": "SVARM"}
MLAB = {"xgb2": "xgboost d2", "xgb3": "xgboost d3", "xgb4": "xgboost d4", "xgb6": "xgboost d6", "rf": "random forest d8"}
YMIN = 3e-17


def shown_baselines(cur, k=K_SHOW):
    b = cur[cur.kind == "baseline"].copy()
    b["l"] = np.log10(np.maximum(b.median_nmse, FLOOR))
    s = b.groupby("method").l.agg(["size", "mean"])
    s = s[s["size"] == s["size"].max()].drop("KernelSHAP", errors="ignore").sort_values("mean")
    return list(s.index[:k])


def repel(ax, texts, min_gap_px=1.0, iters=200):
    """Push direct labels apart vertically (display space) so they do not overlap."""
    fig = ax.figure
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    for _ in range(iters):
        moved = False
        boxes = [t.get_window_extent(r) for t in texts]
        for i in range(len(texts)):
            for j in range(i + 1, len(texts)):
                a, b = boxes[i], boxes[j]
                if a.x1 < b.x0 or b.x1 < a.x0:
                    continue
                ov = min(a.y1, b.y1) - max(a.y0, b.y0) + min_gap_px
                if ov > 0:
                    up, dn = (i, j) if a.y0 + a.y1 >= b.y0 + b.y1 else (j, i)
                    for idx, sgn in ((up, 1), (dn, -1)):
                        x, y = texts[idx].get_position()
                        texts[idx].set_position((x, y + sgn * ov / 2 * 72 / fig.dpi + sgn * 0.3))
                    moved = True
                    boxes = [t.get_window_extent(r) for t in texts]
        if not moved:
            break


def panel(ax, cur, title, label=True, small=False):
    n = int(cur.n.iloc[0])
    lw = 1.0 if small else 1.7
    texts = []
    for m in shown_baselines(cur) + ["KernelSHAP"]:
        g = cur[cur.method == m].sort_values("budget")
        if g.empty:
            continue
        y = np.maximum(g.median_nmse.values, YMIN * 1.5)
        col = COLORS.get(m, "#555555")
        ax.plot(g.budget, y, "--" if m == "KernelSHAP" else "-", color=col, lw=lw, marker="o",
                ms=2.2 if small else 3.2, zorder=3)
        ax.fill_between(g.budget, np.maximum(g.q25_nmse, YMIN * 1.5), np.maximum(g.q75_nmse, YMIN * 1.5),
                        color=col, alpha=0.13, lw=0, zorder=2)
        if label:
            texts.append(ax.annotate(SHORT.get(m, m), (g.budget.values[-1], y[-1]), xytext=(5, 0),
                                     textcoords="offset points", fontsize=8, color="#222222", va="center"))
    rtexts = []
    for _, r in cur[cur.kind != "baseline"].sort_values("budget").iterrows():
        y = max(r.median_nmse, YMIN * 1.5)
        hy = r.method == "hybrid"
        ax.plot([r.budget], [y], RULE_MARK[r.method], color="black", mfc="black" if hy else "white",
                ms=(12 if hy else 6.5) * (0.65 if small else 1), mew=1.1, zorder=5)
        if hy and not small:
            ax.vlines(r.budget, max(r.q25_nmse, YMIN * 1.5), max(r.q75_nmse, YMIN * 1.5), color="black", lw=0.9, zorder=4)
        if label:
            rtexts.append(ax.annotate(RULE_SHORT[r.method], (r.budget, y), xytext=(0, -10), textcoords="offset points",
                                      fontsize=7.5, ha="center", va="top", color="black",
                                      fontweight="bold" if hy else "normal"))
    ax.axvline(n * n - n + 2, color="#444444", ls=":", lw=1.0, zorder=1)
    ax.axhline(1e-4, color="#aaaaaa", lw=0.7, zorder=1)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_title(title, fontsize=7.5 if small else 10, loc="left")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(labelsize=6 if small else 8)
    if small:
        from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
        ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 3.0)))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}" if v < 1e5 else f"{v:.0e}"))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_yticks([1e0, 1e-4, 1e-8, 1e-12, 1e-16])
    return texts, rtexts


def figures(curves):
    plt.rcParams.update({"font.family": "sans-serif", "pdf.fonttype": 42})
    fixed = [("breast_cancer", "rf"), ("communities_and_crime", "xgb6"), ("adult_census", "rf")]
    sub = curves[[(d, m) in fixed for d, m in zip(curves.dataset, curves.model)]]
    ylo = max(YMIN, np.min(np.maximum(sub.q25_nmse, YMIN)) / 5)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4), sharey=True)
    for ax, (ds, mo) in zip(axes, fixed):
        cur = curves[(curves.dataset == ds) & (curves.model == mo)]
        n = int(cur.n.iloc[0])
        ax.set_ylim(ylo, 3)
        ax.set_xlim(cur.budget.min() / 1.4, cur.budget.max() * 4.5)
        texts, rtexts = panel(ax, cur, f"{ds.replace('_', ' ')}, {MLAB[mo]} (n = {n})")
        ax.set_xlabel("model evaluations")
        ax.annotate("n²−n+2", (n * n - n + 2, 1.5), xytext=(3, 0), textcoords="offset points", fontsize=7, color="#444444")
        repel(ax, texts)
        repel(ax, rtexts)
    axes[0].set_ylabel("nmse (median over 30 instances)")
    fig.text(0.01, 0.01, "Lines: baselines, median with 25–75% band over instances (4 strongest in the cell + KernelSHAP, dashed). "
             "Black markers: deterministic rules at their fixed budget (filled star = hybrid, with its interquartile bar). "
             "Dotted: n²−n+2; grey: nmse = 1e-4.", fontsize=7, color="#444444")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(os.path.join(HERE, "headline.png"), dpi=200)
    fig.savefig(os.path.join(HERE, "headline.pdf"))
    plt.close(fig)

    dss = curves.groupby("dataset").n.first().sort_values().index
    fig, axes = plt.subplots(len(dss), 5, figsize=(15, 2.5 * len(dss)), sharey=True)
    for i, ds in enumerate(dss):
        for j, mo in enumerate(MODELS):
            ax = axes[i, j]
            cur = curves[(curves.dataset == ds) & (curves.model == mo)]
            ax.set_ylim(YMIN, 3)
            ax.axhspan(YMIN, 1e-16, color="#eeeeee", lw=0, zorder=0)
            panel(ax, cur, f"{ds} (n={int(cur.n.iloc[0])}), {mo}", label=False, small=True)
            ax.set_xlim(cur.budget.min() / 1.4, cur.budget.max() * 1.4)
    from matplotlib.lines import Line2D
    used = [m for m in COLORS if m in set(curves.method) and any(
        m in shown_baselines(c) for _, c in curves.groupby(["dataset", "model"]))]
    h = [Line2D([], [], color=COLORS[m], label=SHORT[m]) for m in used]
    h += [Line2D([], [], color=COLORS["KernelSHAP"], ls="--", label="KernelSHAP")]
    h += [Line2D([], [], ls="", marker=RULE_MARK[r], color="black", mfc="black" if r == "hybrid" else "white",
                 label=RULE_SHORT[r]) for r in RULES]
    fig.legend(handles=h, loc="lower center", ncol=9, fontsize=7.5, frameon=False)
    fig.suptitle("Median nmse vs model evaluations, every (dataset, model); band = 25–75% over instances; grey strip = exact "
                 "(< 1e-16); dotted = n²−n+2; per panel the 4 strongest baselines + KernelSHAP", fontsize=9)
    fig.tight_layout(rect=(0.01, 0.045, 1, 0.985))
    fig.savefig(os.path.join(HERE, "curves_all.pdf"))
    plt.close(fig)


# ------------------------------------------------------------------ main
def main():
    pi = load()
    curves = curves_table(pi)
    curves.to_csv(os.path.join(HERE, "curves.csv"), index=False)
    per_method_calls(curves).to_csv(os.path.join(HERE, "calls_per_method.csv"), index=False)
    winners_table(curves, None).to_csv(os.path.join(HERE, "calls_to_target.csv"), index=False)
    multipliers(curves).to_csv(os.path.join(HERE, "budget_multiplier.csv"), index=False)
    figures(curves)


def figures_only():
    figures(pd.read_csv(os.path.join(HERE, "curves.csv")))


if __name__ == "__main__":
    import sys
    figures_only() if "--figures" in sys.argv else main()
