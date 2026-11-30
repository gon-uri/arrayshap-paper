"""Controlled games (item J): the hybrid rule against the best baseline at its own budget, as a function of the
interaction order k of the residual. Two versions:

  fig_controlled.pdf       6.0 x 2.0 in, one panel: median log10 ratio of squared errors against k
  fig_controlled_wide.pdf  6.0 x 2.8 in, the same panel (a) and (b) the hybrid's median relative error (%)

every estimator is scored after the shift (convention P:
the hybrid's values shifted by -gap/n, J's "hybrid+eff" rows; every baseline shifted through the projection
identity; best baseline chosen after the fact among the shifted baselines).
Source: data/J_primary_shift.csv, a copy of experiments/rev/J_controlled_games/results_shift/primary_P.csv
(J's own paired_table on the shifted rows): the 55 cells
of the primary outcome (games with a part of order at most four plus a residual of order k,
relative size 0.3, 20 games per cell), rule "hybrid" against the best baseline after the fact. Columns used:
median_log10_ratio (log10 of nmse(best baseline) / nmse(hybrid), positive = the hybrid is more accurate, both
clipped at 1e-16), ci_lo / ci_hi (bootstrap 95 % interval of that median), rule_median_nmse and
rule_sqrt_median_nmse (relative error = sqrt of the median nmse), n_rule_exact, n_base_exact, verdict.

Marks for values outside the plotting range of panel (a):
  * k = 4: both methods are exact (median nmse below the floor 1e-16 for the hybrid and kADD-SHAP-3); the
    median log ratio is 0 by the floor, drawn as an open circle on the zero line: "both exact".
  * k = 5, 6 where the median log ratio exceeds 10 (n = 17, 32 at k = 5; n = 65 at k = 5, 6): the hybrid's
    median error is below the floor (the median game is exact for the hybrid), so the ratio is the floor's
    artefact (11.5 to 12.4); drawn as a filled up-triangle at the top edge: "hybrid exact". Their intervals
    are not drawn.
In panel (b) the same cells (hybrid's median nmse below 1e-16) are drawn at the bottom edge with the same
triangle. Lines connect the plotted points of one n and break where a value is drawn at an edge.

Colour: one hue (the library's teal ramp, light to dark) by n; solid lines for n = 16, 32, 64 (powers of
two) and dashed for 17, 33, 65 (arrays of the next size). Each plotted number is written to
fig_controlled.csv.
Run: .venv/bin/python paper/figs/fig_controlled.py
"""
import csv
import os

import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullLocator

from figcheck import check_layout, save
from style import HERE, TEXT_W, plt, setup_lib

SRC = os.path.join(HERE, "data", "J_primary_shift.csv")
NS = [16, 17, 32, 33, 64, 65]
KS = [4, 5, 6, 7, 8, 10, 12, 15, 19, 24]
FLOOR = 1e-16
Y_LO, Y_HI = -3.5, 2.8          # plotting range of the log ratio (panel a)
Y_EDGE = 2.55                   # where off-scale ratios (> 10) are drawn, inside the top edge
PT = 8.0                        # type at print size (nothing below 7 pt; 8 pt throughout)
TY = {"title": 8.5, "label": PT, "tick": PT, "axis": PT, "small": PT}
LW, MS = 1.1, 3.4
DODGE = 0.14                    # horizontal offset between the n at one k (in units of k)
W = TEXT_W


def load():
    rows = list(csv.DictReader(open(SRC)))
    rows = [r for r in rows if r["dataset"] == "J_order" and r["rule"] == "hybrid" and r["is_best"] == "True"]
    assert len(rows) == 55, len(rows)
    out = {}
    for r in rows:
        n, k = int(r["n"]), int(r["k"])
        out[(n, k)] = dict(
            ratio=float(r["median_log10_ratio"]), lo=float(r["ci_lo"]), hi=float(r["ci_hi"]),
            verdict=r["verdict"], best=r["best_name"], rule_nmse=float(r["rule_median_nmse"]),
            base_nmse=float(r["base_median_nmse"]), rel=float(r["rule_sqrt_median_nmse"]),
            rule_exact=int(r["n_rule_exact"]), base_exact=int(r["n_base_exact"]), pairs=int(r["n_pairs"]))
    return out


def kind(c):
    """How a cell is drawn in panel (a): 'tie' (both exact), 'top' (hybrid exact, ratio off scale) or 'in'."""
    if c["rule_nmse"] < FLOOR and c["base_nmse"] < FLOOR:
        assert c["ratio"] == 0.0
        return "tie"
    if c["ratio"] > Y_EDGE:
        assert c["rule_nmse"] < FLOOR and c["ratio"] > 10
        return "top"
    assert Y_LO < c["ratio"] < Y_EDGE and c["hi"] < Y_HI, c
    return "in"


def colours(t):
    cmap = LinearSegmentedColormap.from_list("teal", list(t.teal))
    return {n: cmap(0.08 + 0.92 * i / (len(NS) - 1)) for i, n in enumerate(NS)}


def dash(n):
    return "-" if n in (16, 32, 64) else (0, (3.0, 1.5))


def xk(n, k):
    return k + (NS.index(n) - 2.5) * DODGE


def style_x(ax, t):
    ax.set_xlim(3.4, 24.6)
    ax.xaxis.set_major_locator(FixedLocator(KS)); ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels([str(k) for k in KS])
    ax.grid(True, axis="x", color=t.grid, lw=0.5, zorder=0)
    ax.tick_params(axis="both", labelsize=TY["tick"], pad=2.5)
    ax.set_axisbelow(True)


def panel_ratio(ax, t, data, col, words=True):
    style_x(ax, t)
    ax.set_ylim(Y_LO, Y_HI)
    ax.yaxis.set_major_locator(FixedLocator([-3, -2, -1, 0, 1, 2])); ax.yaxis.set_minor_locator(NullLocator())
    ax.set_yticklabels(["−3", "−2", "−1", "0", "+1", "+2"])
    ax.grid(True, axis="y", color=t.grid, lw=0.5, zorder=0)
    ax.axhline(0, color=t.zero, lw=1.0, zorder=1)
    plotted = []
    for n in NS:
        segs, cur = [], []
        for k in KS:
            c = data.get((n, k))
            if c is None:
                continue
            kd = kind(c)
            x = xk(n, k)
            if kd == "tie":
                ax.plot([x], [0], "o", ms=MS, mfc=t.surface, mec=col[n], mew=0.9, zorder=4)
                plotted.append((n, k, x, 0.0, "", "", "both exact (drawn on the zero line)"))
                if cur:
                    segs.append(cur); cur = []
                continue
            if kd == "top":
                ax.plot([x], [Y_EDGE], "^", ms=MS + 1.2, mfc=col[n], mec=t.surface, mew=0.5, zorder=5)
                plotted.append((n, k, x, Y_EDGE, "", "", f"hybrid exact; median log ratio {c['ratio']:.2f} drawn "
                                "at the top edge"))
                if cur:
                    segs.append(cur); cur = []
                continue
            ax.plot([x, x], [c["lo"], c["hi"]], color=col[n], lw=0.6, solid_capstyle="butt", zorder=2)
            cur.append((x, c["ratio"]))
            plotted.append((n, k, x, c["ratio"], c["lo"], c["hi"], c["verdict"]))
        if cur:
            segs.append(cur)
        for s in segs:
            xs, ys = zip(*s)
            ax.plot(xs, ys, color=col[n], lw=LW, ls=dash(n), marker="o", ms=MS, mfc=col[n], mec=t.surface,
                    mew=0.5, zorder=3)
    if words:   # the two regions, in empty corners: top right (above zero) and bottom left (below zero)
        kw = dict(fontsize=TY["label"], color=t.ink2)
        ax.text(24.4, 2.45, "↑ ArraySHAP more accurate", va="center", ha="right", **kw)
        ax.text(3.7, -3.2, "↓ best baseline more accurate", va="center", ha="left", **kw)
    return plotted


def panel_relerr(ax, t, data, col):
    style_x(ax, t)
    ax.set_yscale("log")
    lo, hi = 0.06, 250.0
    ax.set_ylim(lo, hi)
    ax.yaxis.set_major_locator(FixedLocator([0.1, 1, 10, 100])); ax.yaxis.set_minor_locator(NullLocator())
    ax.set_yticklabels(["0.1", "1", "10", "100"])
    ax.grid(True, axis="y", color=t.grid, lw=0.5, zorder=0)
    plotted = []
    for n in NS:
        segs, cur = [], []
        for k in KS:
            c = data.get((n, k))
            if c is None:
                continue
            x = xk(n, k)
            if c["rule_nmse"] < FLOOR:
                ax.plot([x], [lo * 1.25], "^", ms=MS + 1.2, mfc=col[n], mec=t.surface, mew=0.5, zorder=5)
                plotted.append((n, k, x, "", "hybrid exact (median nmse below 1e-16); drawn at the bottom edge"))
                if cur:
                    segs.append(cur); cur = []
                continue
            pct = 100.0 * c["rel"]
            assert lo < pct < hi
            cur.append((x, pct))
            plotted.append((n, k, x, pct, ""))
        if cur:
            segs.append(cur)
        for s in segs:
            xs, ys = zip(*s)
            ax.plot(xs, ys, color=col[n], lw=LW, ls=dash(n), marker="o", ms=MS, mfc=col[n], mec=t.surface,
                    mew=0.5, zorder=3)
    return plotted


def legend(fig, t, col, x, y, extra=True):
    hs = [Line2D([], [], color=col[n], lw=LW, ls=dash(n), marker="o", ms=MS, mfc=col[n], mec=t.surface, mew=0.5)
          for n in NS]
    labels = [f"$n$ = {NS[0]}"] + [str(n) for n in NS[1:]]
    if extra:
        hs += [Line2D([], [], ls="", marker="^", ms=MS + 1.2, mfc=t.ink2, mec=t.surface, mew=0.5),
               Line2D([], [], ls="", marker="o", ms=MS, mfc=t.surface, mec=t.ink2, mew=0.9)]
        labels += ["ArraySHAP exact", "both exact"]
    return fig.legend(hs, labels, loc="upper left", bbox_to_anchor=(x, y), bbox_transform=fig.transFigure,
                      ncol=len(hs), frameon=False, fontsize=TY["label"], labelcolor=t.ink2, handlelength=2.0,
                      handletextpad=0.4, columnspacing=1.0, borderpad=0, borderaxespad=0)


def narrow(t, data, col):
    H = 2.0
    LEFT, RIGHT = 0.33, 0.06
    TOPLEG, TOPUNIT = 0.17, 0.17
    BOTTOM = 0.36
    fig = plt.figure(figsize=(W, H), dpi=72)
    ph = H - TOPLEG - TOPUNIT - BOTTOM
    ax = fig.add_axes([LEFT / W, BOTTOM / H, (W - LEFT - RIGHT) / W, ph / H])
    plotted = panel_ratio(ax, t, data, col)
    legend(fig, t, col, 0.0, 1 - 0.01 / H)
    fig.text(0.0, (BOTTOM + ph + 0.05) / H, "median log$_{10}$ of (squared error of the best baseline at "
             "ArraySHAP's budget / squared error of ArraySHAP)", fontsize=TY["axis"], color=t.ink2, ha="left",
             va="bottom")
    ax.text(0, -0.22 / ph, "interaction order $k$ of the residual", transform=ax.transAxes, fontsize=TY["axis"],
            color=t.ink2, ha="left", va="top")
    check_layout(fig, min_pt=PT)
    save(fig, "fig_controlled")
    return plotted


def wide(t, data, col):
    H = 2.8
    LEFT, GAP, RIGHT = 0.33, 0.42, 0.06
    TITLE, TOPLEG, TOPUNIT = 0.19, 0.19, 0.17
    BOTTOM = 0.36
    fig = plt.figure(figsize=(W, H), dpi=72)
    ph = H - TITLE - TOPLEG - TOPUNIT - BOTTOM
    pw = (W - LEFT - GAP - RIGHT) / 2
    ax = fig.add_axes([LEFT / W, BOTTOM / H, pw / W, ph / H])
    bx = fig.add_axes([(LEFT + pw + GAP) / W, BOTTOM / H, pw / W, ph / H])
    panel_ratio(ax, t, data, col)
    panel_relerr(bx, t, data, col)
    top = 1 - 0.01 / H
    fig.text(0.0, top, "(a) ArraySHAP against the best baseline", fontsize=TY["title"], fontweight="bold", color=t.ink,
             ha="left", va="top")
    fig.text((LEFT + pw + GAP - 0.33) / W, top, "(b) ArraySHAP's error", fontsize=TY["title"], fontweight="bold",
             color=t.ink, ha="left", va="top")
    legend(fig, t, col, 0.0, 1 - (TITLE + 0.02) / H)
    yu = (BOTTOM + ph + 0.05) / H
    fig.text(0.0, yu, "median log$_{10}$ ratio of squared errors", fontsize=TY["axis"], color=t.ink2, ha="left",
             va="bottom")
    fig.text((LEFT + pw + GAP - 0.33) / W, yu, "median relative error (%)", fontsize=TY["axis"], color=t.ink2,
             ha="left", va="bottom")
    for a in (ax, bx):
        a.text(0, -0.22 / ph, "interaction order $k$", transform=a.transAxes, fontsize=TY["axis"],
               color=t.ink2, ha="left", va="top")
    check_layout(fig, min_pt=PT)
    save(fig, "fig_controlled_wide")


def write_csv(data, plotted):
    path = os.path.join(HERE, "fig_controlled.csv")
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["n", "k", "best_baseline", "median_log10_ratio", "ci95_lo", "ci95_hi", "verdict",
                    "drawn_as", "hybrid_median_nmse", "hybrid_median_relative_error_pct", "hybrid_exact_games",
                    "games"])
        for n in NS:
            for k in KS:
                c = data.get((n, k))
                if c is None:
                    continue
                kd = kind(c)
                drawn = {"tie": "both exact: open circle on the zero line (a); triangle at the bottom edge (b)",
                         "top": "hybrid exact: triangle at the top edge (a) and the bottom edge (b)",
                         "in": "point"}[kd]
                w.writerow([n, k, c["best"], f"{c['ratio']:.4f}", f"{c['lo']:.4f}", f"{c['hi']:.4f}", c["verdict"],
                            drawn, f"{c['rule_nmse']:.4g}",
                            "0 (exact)" if c["rule_nmse"] < FLOOR else f"{100 * c['rel']:.3g}",
                            c["rule_exact"], c["pairs"]])
    print(f"wrote fig_controlled.csv: {sum(1 for _ in open(path)) - 1} cells")


def main():
    t = setup_lib()
    data = load()
    col = colours(t)
    plotted = narrow(t, data, col)
    wide(t, data, col)
    write_csv(data, plotted)


if __name__ == "__main__":
    main()
