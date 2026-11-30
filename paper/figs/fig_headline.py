"""Figure 6 (fig:headline) of the article (Section 7): model evaluations against error in three settings,
coloured like Figures 2 and 3 (fig_profile.py, fig_glance.py). Every estimator is scored after the shift
(convention P: the hybrid, the other rules, FFD-RD and every baseline shifted by -gap/n); the curves are read by
curves_lib from data/curves_shift.csv.

Marks of the rules: they are coloured by the ingredient they read. End-layer rules H11, H21, H22, H32: teal
filled squares (tokens.teal[2], #248A75; H(2,2) in Figure 2). The Simpson rule S: orange filled circle
(tokens.categories[1], #E08A1E). FFD-RD (Simpson's rule, one array per feature): open square with an orange
edge. The hybrid: the ink star, drawn larger than the shared STAR_MS so that it stands out among the rule
points. Labels stay ink. VARIANT = "B" adds a thin ink edge round each coloured rule mark and draws the
coloured marks one step larger.
Writes fig_headline.pdf (this folder) and a PNG preview into $FIG_V2_PREVIEW (default: preview/), with the
layout checks of figcheck.py; 6.0 in wide, no text below 9 pt.

Lines: medians over 30 instances of the seed-averaged nmse, bands: 25-75 % over instances.
Baselines shown: KernelSHAP plus the four strongest of the panel (lowest median error at the
hybrid's budget, one per family; see curves_lib.strongest).  Rules: one point each (their
budget is fixed).  Dotted vertical line: lower bound n^2 - n + 2 for exactness on interaction
order 4 (any method that sees the model only through coalition values); thin horizontal line:
nmse 1e-4 (about 1 % relative error).  The baselines of each panel are named in a legend under that
panel's title (line and marker as drawn; legends sit under the subtitle), in the order in
which their lines end, from the largest error to the smallest.  Input: data/curves_shift.csv (via curves_lib).

Style: the library's visual style (style.setup_lib), sized for a 6.5 in text block at
100 % (no text below 7 pt).  Baselines: muted colours, open markers, KernelSHAP grey and dashed;
rules: ink, filled.
"""
import os

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, LogFormatterMathtext, NullLocator

from matplotlib import patheffects

from curves_lib import SETTINGS, curves, strongest
from figcheck import check_layout, pdf_fonts, pdf_size_in
from style import (HERE, LINE_W, MARK_MS, METHOD_STYLE, PREVIEW, PRETTY, RULE_MS, TEXT_W, TYPE, plt,
                   setup_lib)

VARIANT = "A"
END_RULES = ("hermite(1,1)", "hermite(2,1)", "hermite(2,2)", "hermite(3,2)")


def save_v2(fig, name):
    path = os.path.join(HERE, f"{name}.pdf")
    fig.savefig(path)
    fonts = pdf_fonts(path)
    assert fonts and all(fonts.values()), fonts
    out = os.environ.get("FIG_V2_PREVIEW", PREVIEW)
    os.makedirs(out, exist_ok=True)
    fig.savefig(os.path.join(out, f"{name}.png"), dpi=200)
    w, h = pdf_size_in(path)
    print(f"wrote {name}.pdf: {w:.2f} x {h:.2f} in; fonts embedded: {len(fonts)}")


def rule_mark(ax, t, rule, x, y):
    """Draw one rule's mark; return its size (pt). Colour by the ingredient the rule reads (Figures 2, 3)."""
    end_c, arr_c = t.teal[2], t.categories[1]
    b = VARIANT == "B"
    edge, ew = (t.ink, 0.6) if b else (t.surface, 0.7)
    if rule == "hybrid":
        ax.plot(x, y, "*", mfc=t.ink, mec=t.surface, ms=HYB_MS, mew=0.6, zorder=6)
        return HYB_MS
    if rule == "ffd_rd":
        ms = RULE_MS + (0.4 if b else 0)
        ax.plot(x, y, "s", mfc=t.surface, mec=arr_c, ms=ms, mew=1.3, zorder=6)
        if b:   # thin ink outline outside the orange edge
            ax.plot(x, y, "s", mfc="none", mec=t.ink, ms=ms + 1.9, mew=0.5, zorder=6)
        return ms
    if rule in END_RULES:
        ms = RULE_MS + (0.6 if b else 0.2)
        ax.plot(x, y, "s", mfc=end_c, mec=edge, ms=ms, mew=ew, zorder=6)
        return ms
    ms = RULE_MS + (1.2 if b else 0.6)     # Simpson
    ax.plot(x, y, "o", mfc=arr_c, mec=edge, ms=ms, mew=ew, zorder=6)
    return ms

RULES = ["hybrid", "simpson_oa", "hermite(1,1)", "hermite(2,1)", "hermite(2,2)", "hermite(3,2)", "ffd_rd"]
RULE_LABEL = {"hybrid": "ArraySHAP", "simpson_oa": "S", "hermite(1,1)": "H11", "hermite(2,1)": "H21",
              "hermite(2,2)": "H22", "hermite(3,2)": "H32", "ffd_rd": "FFD"}
# fixed placements where the automatic choice moved a label away from its marker (checked by eye)
# panel (b): Simpson's dot sits under FFD-RD's square; its label goes below left, clear of the square
PREFER = {1: {"simpson_oa": (-1, -1, "right", "top")}}   # fixed placements (panel: {rule: offset})
HALO = patheffects.withStroke(linewidth=2.2, foreground="#FFFFFF")   # surface ring over lines
HYB_MS = 11.5          # the hybrid's star (STAR_MS of style.py is 9.5)
PANEL_TITLE = [("(a) Neural network", "Adult census"), ("(b) Random forest", "Breast cancer"),
               ("(c) Boosted trees (depth 6)", "Communities")]

# layout in inches (figure 6.5 in wide, printed at 100 %), top to bottom: panel title, legend of the
# panel, y-axis title, plot, x tick labels and x-axis title
W = TEXT_W
LEFT = 0.36            # y tick labels
GAP = 0.17             # between panels
RIGHT = 0.05           # right margin (markers at the largest budget)
TOP_TITLE = 0.37       # panel title (two lines)
LEG_H = 0.98           # legend: five baselines, one per row
TOP_UNIT = 0.19        # y-axis title line
PLOT_H = 1.95
BOTTOM = 0.40          # x tick labels and x-axis title
PW = (W - LEFT - 2 * GAP - RIGHT) / 3
H = TOP_TITLE + LEG_H + TOP_UNIT + PLOT_H + BOTTOM


def handle(m, t):
    col, mk, ls = METHOD_STYLE[m]
    return Line2D([], [], color=col, lw=LINE_W, ls=ls, marker=mk, ms=MARK_MS,
                  mfc=t.surface if mk != "x" else col, mec=col, mew=0.8)


def legend(fig, t, methods, x, y):
    """One row per baseline (line and marker as drawn, then the name), top left corner at (x, y)."""
    return fig.legend([handle(m, t) for m in methods], [PRETTY[m] for m in methods], loc="upper left",
                      bbox_to_anchor=(x, y), bbox_transform=fig.transFigure, ncol=1, frameon=False,
                      fontsize=TYPE["label"], labelcolor=t.ink2, handlelength=2.4, handletextpad=0.6,
                      labelspacing=0.28, borderpad=0, borderaxespad=0)


def lo_x(cur, n):
    return min(cur.budget.min(), 2 * n) / 1.5


def bbox_pts(artist, renderer):
    b = artist.get_window_extent(renderer)
    return np.array([b.x0, b.y0, b.x1, b.y1])


def overlap(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return max(w, 0) * max(h, 0)


def place_rule_labels(ax, fig, t, pts, obstacles, line_pts, prefer):
    """Greedy placement of the rule labels: for each rule, the candidate offset with the least overlap
    with placed labels, markers, the curves and the axes edge (offsets in points)."""
    r = fig.canvas.get_renderer()
    cands = [(1, 0, "left", "center"), (-1, 0, "right", "center"), (0, -1, "center", "top"),
             (0, 1, "center", "bottom"), (1, -1, "left", "top"), (-1, -1, "right", "top"),
             (1, 1, "left", "bottom"), (-1, 1, "right", "bottom")]
    axb = bbox_pts(ax, r)
    placed = []
    for rule, x, y, ms in pts:
        best = None
        options = [c + (f,) for f in (0, 1, 2) for c in cands]
        if rule in prefer:
            options = [prefer[rule] + (0,)]
        for pref, (sx, sy, ha, va, far) in enumerate(options):
            d = ms / 2 + 1.8 + 5.0 * far
            if sx and sy:
                d *= 0.75
            # a label moved away from its marker gets a hairline leader, so that it is never ambiguous
            arrow = dict(arrowstyle="-", color=t.ink2, lw=0.5, shrinkA=0.5, shrinkB=ms / 2 + 0.5) if far else None
            ann = ax.annotate(RULE_LABEL[rule], (x, y), xytext=(sx * d, sy * d), textcoords="offset points",
                              ha=ha, va=va, fontsize=TYPE["label"], color=t.ink, arrowprops=arrow,
                              fontweight="bold" if rule == "hybrid" else "normal", zorder=7,
                              path_effects=[HALO])
            b = bbox_pts(ann, r)
            pad = b + np.array([-2.5, -1.5, 2.5, 1.5])     # keep neighbouring labels apart
            pen = sum(overlap(pad, o) for o in placed) * 10 + sum(overlap(b, o) for o in obstacles) * 10
            inside = (line_pts[:, 0] > b[0]) & (line_pts[:, 0] < b[2]) & (line_pts[:, 1] > b[1]) & (
                line_pts[:, 1] < b[3])
            pen += 1.0 * inside.sum()
            out = max(axb[0] - b[0], 0) + max(b[2] - axb[2], 0) + max(axb[1] - b[1], 0) + max(b[3] - axb[3], 0)
            pen += 400 * out + pref * 0.4 + 8 * far
            if best is None or pen < best[0]:
                if best is not None:
                    best[1].remove()
                best = (pen, ann, b)
            else:
                ann.remove()
        placed.append(best[2])
    return placed


def main():
    t = setup_lib()
    fig = plt.figure(figsize=(W, H), dpi=72)          # 1 display unit = 1 pt
    axes = []
    for k in range(3):
        x0 = LEFT + k * (PW + GAP)
        axes.append(fig.add_axes([x0 / W, BOTTOM / H, PW / W, PLOT_H / H]))
    for k, (ax, s) in enumerate(zip(axes, SETTINGS)):
        cur, _, _ = curves(s)
        n = s["n"]
        hb = float(cur[cur.method == "hybrid"].budget.iloc[0])
        shown = ["KernelSHAP"] + strongest(cur, hb)

        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_ylim(1e-9, 1e1)
        ax.set_xlim(lo_x(cur, n), cur.budget.max() * 1.12)
        x_lo, x_hi = ax.get_xlim()
        dec = [10.0 ** e for e in range(0, 7) if x_lo <= 10.0 ** e <= x_hi]
        ax.xaxis.set_major_locator(FixedLocator(dec)); ax.xaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_major_locator(FixedLocator([10.0 ** e for e in range(-8, 1, 2)]))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_major_formatter(LogFormatterMathtext()); ax.yaxis.set_major_formatter(LogFormatterMathtext())
        ax.grid(True, which="major", color=t.grid, lw=0.5, ls="-", zorder=0)
        ax.set_axisbelow(True)
        if k > 0:
            ax.tick_params(labelleft=False)

        # reference lines
        lb = n * n - n + 2
        ax.axvline(lb, color=t.ink2, ls=(0, (1, 1.6)), lw=0.9, zorder=1)
        # the bound's value at the top of its line, inside the plot (the caption says what the line is)
        ax.annotate(f"{lb:,}", (lb, 1), xycoords=("data", "axes fraction"), xytext=(3, -1),
                    textcoords="offset points", ha="left", va="top", fontsize=TYPE["small"], color=t.ink2)
        ax.axhline(1e-4, color=t.zero, lw=0.8, zorder=1)
        ax.text(lo_x(cur, n) * 1.4, 0.75e-4, "$10^{-4}$\n($\\approx$1%)", fontsize=TYPE["small"],
                color=t.muted, va="top", ha="left")

        # baselines
        ends, line_pts = [], []
        for m in shown:
            c = cur[(cur.method == m) & (cur.kind == "baseline")].sort_values("budget")
            col, mk, ls = METHOD_STYLE[m]
            ax.fill_between(c.budget, c.q25_nmse, c.q75_nmse, color=col, alpha=0.13, lw=0, zorder=2)
            ax.plot(c.budget, c.median_nmse, color=col, lw=LINE_W, ls=ls, marker=mk, ms=MARK_MS,
                    mfc=t.surface if mk != "x" else col, mec=col, mew=0.8, zorder=3)
            ends.append((float(c.budget.iloc[-1]), float(c.median_nmse.iloc[-1]), m))
        fig.canvas.draw()
        tr = ax.transData
        for m in shown:
            c = cur[(cur.method == m) & (cur.kind == "baseline")].sort_values("budget")
            xs = np.geomspace(c.budget.min(), c.budget.max(), 400)
            ys = 10 ** np.interp(np.log10(xs), np.log10(c.budget), np.log10(c.median_nmse))
            line_pts.append(tr.transform(np.c_[xs, ys]))
        line_pts = np.vstack(line_pts)

        r = fig.canvas.get_renderer()

        # rules: ink, filled; FFD-RD an open square, the hybrid a star
        pts, obstacles = [], []
        for rule in RULES:
            c = cur[cur.method == rule]
            if c.empty:
                continue
            x, y = float(c.budget.iloc[0]), float(c.median_nmse.iloc[0])
            ms = rule_mark(ax, t, rule, x, y)
            if rule not in ("hybrid",):
                ms = RULE_MS     # label placement as in fig_headline.py (same positions)
            pts.append((rule, x, y, ms))
            xd, yd = tr.transform((x, y))
            obstacles.append(np.array([xd - ms / 2, yd - ms / 2, xd + ms / 2, yd + ms / 2]))
        for txt in ax.texts + [c for c in ax.get_children() if hasattr(c, 'xyann')]:  # the notes are obstacles too
            obstacles.append(bbox_pts(txt, r))
        place_rule_labels(ax, fig, t, pts, obstacles, line_pts, PREFER.get(k, {}))

        # panel title (left-aligned, two lines) and axis titles
        x_title = (LEFT if k == 0 else LEFT + k * (PW + GAP)) / W
        y_top = 1 - 0.02 / H
        fig.text(x_title - (LEFT - 0.02) / W * (k == 0), y_top, PANEL_TITLE[k][0], fontsize=TYPE["title"],
                 fontweight="bold", color=t.ink, ha="left", va="top")
        fig.text(x_title - (LEFT - 0.02) / W * (k == 0), y_top - 0.18 / H, f"{PANEL_TITLE[k][1]}, $n$ = {n}",
                 fontsize=TYPE["subtitle"], color=t.ink2, ha="left", va="top")
        # legend under the panel title: the baselines of this panel, in the order in which their lines end
        by_end = [m for _, _, m in sorted(ends, key=lambda e: -e[1])]
        legend(fig, t, by_end, x_title - (LEFT - 0.02) / W * (k == 0), 1 - (TOP_TITLE + 0.05) / H)
        ax.text(0, -0.24 / PLOT_H, "model evaluations", transform=ax.transAxes, fontsize=TYPE["axis"], color=t.ink2,
                ha="left", va="top")
    fig.text(0.02 / W, (BOTTOM + PLOT_H + 0.075) / H, "normalised squared error", fontsize=TYPE["axis"],
             color=t.ink2, ha="left", va="bottom")
    check_layout(fig)
    save_v2(fig, "fig_headline")


if __name__ == "__main__":
    main()
