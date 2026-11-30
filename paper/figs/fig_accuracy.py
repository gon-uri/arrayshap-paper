"""Figure 5 (fig:regime) of the article (Section 7): accuracy at equal cost, ArraySHAP (key "hybrid") against the
best baseline of each setting at ArraySHAP's own number of evaluations; 6.0 in wide, type 9 pt.

Every estimator is scored after the shift (convention P: the hybrid, the other rules, FFD-RD and every baseline
shifted by -gap/n; the best baseline chosen after the fact among the shifted baselines). Inputs, all in data/
next to this script (copies of result files of the experiments):
  (a) tree benchmark: paired_e2_shift.csv (n <= 30) and D_p1_best_shift.csv (n = 79 and 101: item D's pool,
      in which tuned OddSHAP, SVARM and kADD-SHAP-3 were also run; convention P, "against the rev pool");
  (b) black-box benchmark, n = 12 to 16: paired_e3_shift.csv;
  (c) black boxes with 30 to 101 features (item C: RBF support-vector machines and block-additive networks):
      C_headline_shift.csv (columns P_*).
PolySHAP-3 was not run at 79 and 101 features (items C and D): those columns carry a dagger.

Cell: median over the 30 explanations of log10(nmse of the best baseline / nmse of the hybrid), both sides
clipped at 1e-16, printed as a ratio; ratios whose bootstrap interval spans more than a factor of three are
printed to two significant figures. Verdict: bootstrap 95 % interval of the median log10 ratio entirely above
0 "better", entirely below 0 "worse", otherwise "not distinguished"; drawn as a small marker in the cell's
corner (triangle up, circle, triangle down) for the settings outside the hybrid's class (cells where the
hybrid is exact on every explanation carry no mark).

Colour: the ratio is one unsigned magnitude, so it gets one hue, light to dark (RAMPS; the default is
"cerulean"); its lightness rises monotonically, so it reads in greyscale, and every number keeps at least
4.5:1 contrast against its cell (checked). "exact" cells are white with a thin grey border and text in
secondary ink; "not run" cells are hatched. Neither relies on colour.

Writes fig_accuracy.pdf and fig_accuracy_cells.csv (every drawn cell) next to this script and a PNG preview into
$FIG_V2_OUT (default: preview/). FIG5_RAMP=<name> draws the figure with another ramp of RAMPS, into
$FIG_V2_OUT only (fig_accuracy_<name>.pdf/.png and _cells.csv).
Run: .venv/bin/python paper/figs/fig_accuracy.py
"""
import csv
import os
import sys

import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from figcheck import check_layout, pdf_fonts, pdf_size_in
from style import DATASET_PRETTY, HERE, PREVIEW, ROOT, TEXT_W, plt, setup_lib

DATA = os.path.join(HERE, "data")
PT = 9.0
TYPE = {"title": 9.0, "label": PT, "tick": PT, "small": PT}

POLY_MISSING_FROM = 79   # PolySHAP-3 not run from this n on (items C and D): dagger on the column label
E2_MODELS = [("xgb2", "boosted, depth 2"), ("xgb3", "boosted, depth 3"), ("xgb4", "boosted, depth 4"),
             ("xgb6", "boosted, depth 6"), ("rf", "random forest")]
E3_MODELS = [("poly2", "polynomial, degree 2"), ("poly3", "polynomial, degree 3"), ("svm", "SVM, RBF kernel"),
             ("knn", "nearest neighbours"), ("mlp", "neural network")]
C_MODELS = [("svm", "SVM, RBF kernel"), ("block_mlp", "block-additive network")]
C_DATASETS = [("breast_cancer", 30), ("nhanesi", 79), ("communities_and_crime", 101)]
VMAX = 3.0
WIDE = np.log10(3.0)     # an interval wider than a factor of three: two significant figures

# Colour ramps, light to dark (low to high ratio). The light end is a near-white tint, as in the
# library's slate ramp, so that a ratio near 1 reads as "little advantage".
RAMPS = {
    "slate_blue": ("#EDF1F7", "#C3D0E3", "#86A0C4", "#456791", "#1B3150"),
    "teal": ("#E3F2EC", "#72BFA8", "#248A75", "#156A5A", "#0C4A40"),          # library teal + a light tint
    "cerulean": ("#E6F3F9", "#9FD0E6", "#3C9FCB", "#0A6F9C", "#0A3E5C"),      # around categories[2]
    "violet": ("#F1EBF8", "#D3BFEA", "#A47BD3", "#7A3FB8", "#45216D"),        # around categories[0]
    "slate": None,                                                            # the library's slate ramp
}
RAMP = os.environ.get("FIG5_RAMP", "cerulean")

W = TEXT_W
LABEL_W_A = 1.08         # panel (a)'s row labels ("boosted, depth 2")
LABEL_W_B = 1.28         # panel (b)'s row labels ("polynomial, degree 2"); the colour scale under them
NCOL = 8
CW = (W - LABEL_W_A - 0.01) / NCOL   # one column width for all three panels
RH_A, RH_B = 0.30, 0.235  # row heights: panel (a) has two-line cells, panels (b) and (c) one line
TITLE_H = 0.30
XLAB_H = 0.53
GAP = 0.18               # between panel (a)'s column labels and panel (b)'s title
INSET = 0.05             # half the gutter between cells, as a share of the column width
LAB_C = 0.19             # panel (c): each row's label on its own line above the row
PAD = 5.0                # points between cells and their row and column labels
MARK = {"better": "^", "not distinguished": "o", "worse": "v"}
MARK_MS = 4.2
CELLS = []               # every drawn cell (fig_accuracy_cells.csv)
CONTRAST = []            # (text, contrast ratio against its cell) of every number on a filled cell


def load_paired(name):
    p = pd.read_csv(os.path.join(DATA, name))
    return p[(p.rule == "hybrid") & (p.is_best)].copy()


def load_trees():
    """Tree benchmark: E2 (shifted) up to 30 features, item D's pool (shifted) at 79 and 101."""
    p = load_paired("paired_e2_shift.csv")
    p = p[p.n < POLY_MISSING_FROM]
    d = pd.read_csv(os.path.join(DATA, "D_p1_best_shift.csv"))
    d = d[(d.rule == "hybrid") & (d.is_best) & (d.convention == "P") & (d.pool == "against the rev pool")]
    assert len(d) == 10, len(d)
    return pd.concat([p, d[p.columns]], ignore_index=True)


def load_large():
    """Item C: one record per setting, in the columns the cell rule reads (convention P)."""
    c = pd.read_csv(os.path.join(DATA, "C_headline_shift.csv"))
    out = pd.DataFrame(dict(dataset=c.dataset, n=c.n, model=c.model, baseline=c.P_best,
                            median_log10_ratio=c.P_median_log10_ratio, ci_lo=np.log10(c.P_ci_lo),
                            ci_hi=np.log10(c.P_ci_hi), n_rule_exact=0, n_pairs=c.P_won + c.P_lost + c.P_tied,
                            bound="", frac_won=c.P_won / (c.P_won + c.P_lost + c.P_tied), frac_tied=0.0,
                            n_base_exact=0, verdict_file=c.P_verdict))
    assert (c.P_bound.isna()).all()
    return out


def _lib():
    if ROOT not in sys.path:
        sys.path.append(ROOT)
    from shapcub import style as lib
    return lib


def cell_text_colour(fc):
    return _lib().cell_text_colour(fc)


def hexof(fc):
    from matplotlib.colors import to_hex
    return to_hex(fc)


def verdict(r):
    if r.ci_lo > 0:
        return "better"
    if r.ci_hi < 0:
        return "worse"
    return "not distinguished"


def ratio_text(r):
    ratio = float(r.median_log10_ratio)
    x = 10 ** ratio
    if float(r.ci_hi) - float(r.ci_lo) > WIDE and x >= 100:
        x = float(f"{x:.2g}")
    if x >= 10:
        return f"{x:,.0f}"
    return f"{x:.1f}"


def tile(ax, xi, yi, rh, cw, **kw):
    ax.add_patch(plt.Rectangle((xi - .5 + INSET, yi - .5 + INSET * cw / rh), 1 - 2 * INSET,
                               1 - 2 * INSET * cw / rh, **kw))


def col_label(d, n):
    name = {"communities_and_crime": "Commu-nities"}.get(d, DATASET_PRETTY[d]).replace("-", "- ")
    name = name.replace("- ", "-\n").replace(" ", "\n", 1) if " " in name else name
    dag = "†" if n >= POLY_MISSING_FROM else ""
    return f"{name}\n$n$ = {n}{dag}"


def mark(ax, v, xi, yi, rh, cw, colour):
    """The verdict mark in the cell's top-right corner, 0.075 in from the tile's edges."""
    x = xi + 0.5 - INSET - 0.075 / cw
    y = yi - 0.5 + INSET * cw / rh + 0.075 / rh
    ax.plot([x], [y], ls="", marker=MARK[v], ms=MARK_MS, mfc=colour, mec="none", alpha=0.72, zorder=5)


def draw_cell(ax, r, xi, yi, rh, cw, t, cmap, norm, counts, panel, d, n, m):
    """One cell of the grid; r is None for a setting that was not run."""
    dark = cmap(1.0)
    if r is None:
        tile(ax, xi, yi, rh, cw, fc=t.surface, ec=t.slate_ramp[1], lw=0, hatch="//////")
        lab = "not run" if n == 8 else "not\nrun"
        ax.text(xi, yi, lab, ha="center", va="center", fontsize=TYPE["small"], color=t.ink2,
                linespacing=0.95, bbox=dict(fc=t.surface, ec="none", pad=0.6))
        return
    ratio = float(r.median_log10_ratio)
    rec = dict(panel=panel, dataset=d, n=n, model=m, baseline=str(r.baseline).replace("best: ", ""),
               median_log10_ratio=round(ratio, 4), ci_lo=round(float(r.ci_lo), 4), ci_hi=round(float(r.ci_hi), 4),
               won=int(round(float(r.frac_won) * int(r.n_pairs))), explanations=int(r.n_pairs))
    if int(r.n_rule_exact) == int(r.n_pairs):
        if r.bound == "=" and ratio == 0:
            txt = "exact" if r.frac_tied > 0.995 else f"exact\n{int(r.n_base_exact)}/30"
            tile(ax, xi, yi, rh, cw, fc=t.surface, ec=t.slate_ramp[1], lw=0.8)
            ax.text(xi, yi, txt, ha="center", va="center", fontsize=TYPE["label"], color=t.ink2, linespacing=0.88)
            CELLS.append(dict(rec, text=txt.replace("\n", " "), kind="both exact", verdict=""))
            return
        tile(ax, xi, yi, rh, cw, fc=dark, ec=t.slate_ramp[3], lw=0, hatch="//")
        txt = f"$\\geq10^{{{int(np.floor(ratio))}}}$"
        ax.text(xi, yi, txt, ha="center", va="center", fontsize=TYPE["label"], color=cell_text_colour(dark))
        CONTRAST.append((txt, _lib().contrast_ratio(cell_text_colour(dark), hexof(dark))))
        CELLS.append(dict(rec, text=f">=10^{int(np.floor(ratio))}", kind="only the hybrid exact", verdict=""))
        return            # in the hybrid's class: no verdict mark (the verdicts are for settings outside it)
    fc = cmap(norm(min(ratio, VMAX)))
    tile(ax, xi, yi, rh, cw, fc=fc, ec="none", lw=0)
    if r.bound == "≥":
        assert r.n_rule_exact > 15   # the median explanation is among the exact ones
        txt = f"$\\geq10^{{{int(np.floor(ratio))}}}$\n{int(r.n_rule_exact)}/30"
    else:
        txt = ratio_text(r)
    tc = cell_text_colour(hexof(fc))
    ax.text(xi - (0.12 if "\n" in txt else 0.05 / cw), yi, txt, ha="center", va="center",
            fontsize=TYPE["label"], linespacing=0.88, color=tc)
    CONTRAST.append((txt, _lib().contrast_ratio(tc, hexof(fc))))
    v = verdict(r)
    if hasattr(r, "verdict_file"):
        assert v == r.verdict_file, (d, m, v, r.verdict_file)
    counts[v] = counts.get(v, 0) + 1
    mark(ax, v, xi, yi, rh, cw, tc)
    CELLS.append(dict(rec, text=txt.replace("\n", " ").replace("$\\geq10^{", ">=10^").replace("}$", ""),
                      kind="outside the class", verdict=v))


def panel(ax, p, models, ds, t, cmap, norm, rh, cw, counts, name, row_labels=True, col_labels=True):
    for yi, (m, _) in enumerate(models):
        for xi, (d, n) in enumerate(ds):
            r = p[(p.dataset == d) & (p.model == m)]
            draw_cell(ax, None if r.empty else r.iloc[0], xi, yi, rh, cw, t, cmap, norm, counts, name, d, n, m)
    ax.set_xlim(-.5, len(ds) - .5); ax.set_ylim(len(models) - .5, -.5)
    ax.set_xticks(range(len(ds)))
    if col_labels:
        ax.set_xticklabels([col_label(d, n) for d, n in ds], fontsize=TYPE["tick"], linespacing=0.95,
                           color=t.ink2, va="top")
    else:
        ax.set_xticklabels([])
    ax.set_yticks(range(len(models)))
    ax.set_yticklabels([lab for _, lab in models] if row_labels else [], fontsize=TYPE["label"], color=t.ink)
    ax.tick_params(length=0, pad=PAD)
    ax.patch.set_visible(False)


def keys(fig, t, cmap, norm, H, y_b, counts):
    """(1) The cell kinds that occur and the verdict mark, one row at the right of panel (a)'s title;
    (2) the colour scale in the corner under panel (b)'s row labels."""
    kinds = {c["kind"] for c in CELLS}
    shown = [v for v in ("better", "not distinguished", "worse") if counts.get(v)]
    assert shown == ["better"], counts       # otherwise the key needs an entry per verdict
    words = {"better": "ArraySHAP better", "not distinguished": "not distinguished", "worse": "ArraySHAP worse"}
    sw_w, sw_h = 0.20, 0.13
    y = H - 0.02 - 0.065                      # the centre of the title line
    items = []
    if "both exact" in kinds:
        items.append(("tile", dict(fc=t.surface, ec=t.slate_ramp[1], lw=0.8), "both exact"))
    if "only the hybrid exact" in kinds:
        items.append(("tile", dict(fc=cmap(1.0), ec=t.slate_ramp[3], lw=0, hatch="//"), "only ArraySHAP exact"))
    items += [("mark", v, words[v]) for v in shown]
    r = fig.canvas.get_renderer()
    x = W - 0.01                              # right-aligned with the cells, laid out from the right
    for kind, spec, lab in reversed(items):
        tx = fig.text(x / W, y / H, lab, fontsize=TYPE["small"], color=t.ink2, ha="right", va="center")
        x -= tx.get_window_extent(r).width / 72 + 0.06
        if kind == "tile":
            sax = fig.add_axes([(x - sw_w) / W, (y - sw_h / 2) / H, sw_w / W, sw_h / H]); sax.axis("off")
            sax.add_patch(Rectangle((0.04, 0.06), 0.92, 0.88, transform=sax.transAxes, **spec))
            x -= sw_w
        else:
            fig.add_artist(Line2D([(x - 0.06) / W], [y / H], ls="", marker=MARK[spec], ms=MARK_MS * 1.15,
                                  mfc=t.ink2, mec="none", transform=fig.transFigure))
            x -= 0.12
        x -= 0.28                             # between two entries
    # (2) colour scale: title, bar, tick labels
    top = y_b - 0.03
    fig.text(0.02 / W, top / H, "baseline/ArraySHAP", fontsize=TYPE["small"], color=t.ink2, ha="left",
             va="top")
    bar_y = top - 0.28
    cax = fig.add_axes([0.04 / W, bar_y / H, 1.05 / W, 0.09 / H])
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.outline.set_visible(False)
    cb.set_ticks([0, 1, 2, 3]); cb.set_ticklabels(["1", "10", "100", "$\\geq$1000"])
    cb.ax.tick_params(labelsize=TYPE["tick"], length=0, pad=3.5, labelcolor=t.ink2)


def make_cmap(t):
    stops = list(t.slate_ramp) if RAMPS[RAMP] is None else list(RAMPS[RAMP])
    return LinearSegmentedColormap.from_list(f"fig5_{RAMP}", stops)


def draw():
    t = setup_lib()
    cmap = make_cmap(t)
    norm = Normalize(0, VMAX)
    p2, p3, pc = load_trees(), load_paired("paired_e3_shift.csv"), load_large()
    H = 2 * (TITLE_H + XLAB_H) + 5 * (RH_A + RH_B) + GAP
    fig = plt.figure(figsize=(W, H), dpi=72)
    y_a = H - TITLE_H - 5 * RH_A                      # bottom of panel (a)'s cells
    y_b = y_a - XLAB_H - GAP - TITLE_H - 5 * RH_B     # bottom of panel (b)'s cells
    top_b = y_b + 5 * RH_B
    counts = {"a": {}, "b": {}, "c": {}}
    CELLS.clear(); CONTRAST.clear()

    # Panel (a) draws the seven data sets with n = 12 to 101 (California housing, n = 8, is not shown: the
    # rule needs over a quarter of its 256 coalitions, so it was not run). The column width stays that of
    # eight columns, and the seven columns end at the right margin, so that panel (c) still sits under
    # (a)'s last three; (a)'s row labels move right with its cells.
    ds_a = p2.drop_duplicates("dataset").sort_values("n")[["dataset", "n"]].values.tolist()
    assert [n for _, n in ds_a] == [12, 13, 14, 15, 30, 79, 101], ds_a
    x_a = LABEL_W_A + (NCOL - len(ds_a)) * CW
    a0 = fig.add_axes([x_a / W, y_a / H, len(ds_a) * CW / W, 5 * RH_A / H])
    panel(a0, p2, E2_MODELS, ds_a, t, cmap, norm, RH_A, CW, counts["a"], "(a)")
    fig.text(0.0, 1 - 0.02 / H, "(a) Tree benchmark (exact values from the trees)", fontsize=TYPE["title"],
             fontweight="bold", color=t.ink, ha="left", va="top")

    a1 = fig.add_axes([LABEL_W_B / W, y_b / H, 4 * CW / W, 5 * RH_B / H])
    ds_b = p3.drop_duplicates("dataset").sort_values("n")[["dataset", "n"]].values.tolist()
    panel(a1, p3, E3_MODELS, ds_b, t, cmap, norm, RH_B, CW, counts["b"], "(b)")
    y_title_b = (top_b + TITLE_H - 0.02) / H
    fig.text(0.0, y_title_b, "(b) Black-box benchmark (exact values from all $2^n$ coalitions)",
             fontsize=TYPE["title"], fontweight="bold", color=t.ink, ha="left", va="top")

    # (c): item C, the same rows as models and columns as data sets; each row's label on its own line above
    # it. Its columns have the width of the others and sit under panel (a)'s last three (the same data sets).
    x_c = LABEL_W_A + (NCOL - len(C_DATASETS)) * CW
    w_c = len(C_DATASETS) * CW
    assert x_c - (LABEL_W_B + 4 * CW) > 0.35, x_c      # the gap between (b) and (c)
    # the title ends at the right margin (it is 0.05 in wider than the three columns)
    fig.text(1.0, y_title_b, "(c) Large black-box benchmark", fontsize=TYPE["title"],
             fontweight="bold", color=t.ink, ha="right", va="top")
    y = top_b
    for k, (m, lab) in enumerate(C_MODELS):
        fig.text((x_c + INSET * CW) / W, (y - 0.0) / H, lab, fontsize=TYPE["label"], color=t.ink, ha="left",
                 va="top")
        y -= LAB_C + RH_B
        ax = fig.add_axes([x_c / W, y / H, w_c / W, RH_B / H])
        panel(ax, pc, [(m, lab)], C_DATASETS, t, cmap, norm, RH_B, CW, counts["c"], "(c)", row_labels=False,
              col_labels=(k == len(C_MODELS) - 1))
    keys(fig, t, cmap, norm, H, y_b, {v: sum(c.get(v, 0) for c in counts.values()) for v in MARK})
    check_layout(fig, min_pt=PT)
    worst = min(CONTRAST, key=lambda c: c[1])
    assert worst[1] >= 4.5, worst
    out = os.environ.get("FIG_V2_OUT", PREVIEW)
    os.makedirs(out, exist_ok=True)
    name = "fig_accuracy" if "FIG5_RAMP" not in os.environ else f"fig_accuracy_{RAMP}"
    path = os.path.join(HERE if "FIG5_RAMP" not in os.environ else out, f"{name}.pdf")
    fig.savefig(path)
    fonts = pdf_fonts(path)
    assert fonts and all(fonts.values()), fonts
    fig.savefig(os.path.join(out, f"{name}.png"), dpi=200)
    w, h = pdf_size_in(path)
    print(f"wrote {path}: {w:.2f} x {h:.2f} in; fonts embedded: {len(fonts)}; ramp {RAMP}; "
          f"lowest number contrast {worst[1]:.2f}:1 ({worst[0]!r})")
    with open(os.path.join(HERE if "FIG5_RAMP" not in os.environ else out, f"{name}_cells.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(CELLS[0]))
        wr.writeheader(); wr.writerows(CELLS)
    print("verdicts (a) trees:", counts["a"], " (b) black boxes, n = 12-16:", counts["b"],
          " (c) black boxes, n = 30-101:", counts["c"])
    plt.close(fig)


if __name__ == "__main__":
    draw()
