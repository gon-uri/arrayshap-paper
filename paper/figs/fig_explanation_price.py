"""Figure 1 (fig:price): one explanation and its price, n = 14, the running example.

(a) The 14 exact Shapley values (bars, direction colours; all 16,384 coalitions) and the hybrid rule's
    values (ink ticks; 466 evaluations), rows ordered by |exact value|, direct value labels (exact, two
    significant digits). The hybrid's values are those of Algorithm 1, after the shift:
    relative error 2.0% (2.2% before the shift); the top five features keep their order (asserted).
(b) One logarithmic axis of evaluations at n = 14: on the left the lower bounds R(14, t) for t = 2, 3, 4
    (Theorem 1: 28, 106, 184), on the right the rules exact on those orders, H(1,1), H(2,1), H(2,2)
    (30, 121, 212), the hybrid (466) and all coalitions (16,384), each at its height on the axis.

Inputs: running_example.json (written by running_example.py with the frozen library copy).
Style: the library's: direction colours, ink ticks, no frame, left-aligned bold panel headings,
legend row under the heading; at the journal's text width of 6.0 in, no text below 9 pt.
Run: .venv/bin/python fig_explanation_price.py (from this folder)

Height 2.62 in; the label under (b) names the quantity: "model evaluations (logarithmic axis)". Writes fig_explanation_price.pdf (this folder) and a PNG preview into $FIG_V2_PREVIEW
(default: preview/).
"""
import json
import os

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Rectangle

from figcheck import check_layout, pdf_fonts, pdf_size_in
from style import HERE, PREVIEW, TEXT_W, TYPE, plt, setup_lib

W, H = TEXT_W, 2.62
HEAD_Y = 0.03          # top of the panel headings (from the top, in)
LEG_Y = 0.25           # top of the legend row
ROWS_TOP = 0.53        # top of the first bar row
PITCH = 0.135          # row pitch (in)
N = 14
LABEL_R = 1.08         # right edge of the row labels (in from the left)
AX_L, AX_R = 1.16, 2.86   # the bars' axis (in)
B_AXIS = 4.43          # x of panel (b)'s axis (in)
B_LEFT = 3.42          # left edge of panel (b)


def fmt2(v):
    """Two significant digits with sign; 0 for a value at rounding level."""
    if abs(v) < 1e-12:
        return "0"
    s = f"{v:+#.2g}"          # keeps a trailing zero (-0.030)
    assert "e" not in s, s
    return s.replace("-", "−")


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


def main():
    t = setup_lib()
    d = json.load(open(os.path.join(HERE, "running_example.json")))
    names, ex, raw = d["names"], np.array(d["exact"]), np.array(d["hybrid"])
    # the hybrid rule ends with the shift (Algorithm 1, step 5), so the ticks are
    # its values after the shift: raw - gap/n, gap = sum(raw) - (v(N) - v(empty)). Exact values add up.
    gap = raw.sum() - (d["v_full"] - d["v_empty"])
    hy = raw - gap / len(raw)
    assert abs(ex.sum() - (d["v_full"] - d["v_empty"])) < 1e-12 and abs(hy.sum() - ex.sum()) < 1e-12
    rel = np.linalg.norm(hy - ex) / np.linalg.norm(ex)
    order = np.argsort(-np.abs(ex), kind="stable")
    assert list(np.argsort(-np.abs(hy), kind="stable")[:5]) == list(order[:5])   # top five in order
    print(f"hybrid after the shift: gap {gap:.4e}, relative error {rel:.4f} (raw {d['hybrid_rel_error']:.4f})")
    fig = plt.figure(figsize=(W, H), dpi=72)
    y_in = lambda k: H - ROWS_TOP - PITCH * (k + 0.5)          # noqa: E731  row centre, inches from bottom

    # ---------------- (a) bars
    # x range: the data plus room for the value labels (0.40 in) at both ends
    dlo, dhi = min(ex.min(), hy.min()), max(ex.max(), hy.max())
    per_in = (dhi - dlo) / (AX_R - AX_L - 0.80)
    lo, hi = dlo - 0.40 * per_in, dhi + 0.40 * per_in
    ax = fig.add_axes([AX_L / W, (H - ROWS_TOP - N * PITCH) / H, (AX_R - AX_L) / W, N * PITCH / H])
    ax.set_xlim(lo, hi); ax.set_ylim(N, 0)
    ax.set_xticks([]); ax.set_yticks([])
    ax.patch.set_visible(False)
    ax.axvline(0, color=t.zero, lw=0.9, zorder=1)
    thick = 0.58
    for k, i in enumerate(order):
        v = ex[i]
        col = t.up if v >= 0 else t.down
        if abs(v) > 1e-12:
            ax.add_patch(FancyBboxPatch((min(0, v), k + 0.5 - thick / 2), abs(v), thick,
                                        boxstyle="round,pad=0,rounding_size=0.0015", fc=col, ec="none", lw=0,
                                        mutation_aspect=40, zorder=2))
            ax.add_patch(Rectangle((0 if v > 0 else v * 0.5, k + 0.5 - thick / 2), abs(v) * 0.5, thick, fc=col,
                                   ec="none", lw=0, zorder=2))   # square at the baseline
        ax.plot([hy[i]] * 2, [k + 0.5 - 0.42, k + 0.5 + 0.42], color=t.ink, lw=1.3, solid_capstyle="butt", zorder=4)
        end = max(v, hy[i]) if v >= 0 else min(v, hy[i])
        xt = end + 0.05 * per_in * (1 if v >= 0 else -1)
        ax.text(xt, k + 0.5, fmt2(v), ha="left" if v >= 0 else "right", va="center", fontsize=TYPE["value"],
                color=t.ink2)
        fig.text(LABEL_R / W, y_in(k) / H, names[i], ha="right", va="center", fontsize=TYPE["label"], color=t.ink)
    # direction cue at the zero line, under the rows
    x0 = AX_L + (0 - lo) / (hi - lo) * (AX_R - AX_L)
    yc = (H - ROWS_TOP - N * PITCH - 0.05) / H
    fig.text((x0 - 0.05) / W, yc, "← lowers the probability", ha="right", va="top", fontsize=TYPE["axis"],
             color=t.ink2)
    fig.text((x0 + 0.05) / W, yc, "raises it →", ha="left", va="top", fontsize=TYPE["axis"], color=t.ink2)

    # heading and legend row of (a)
    fig.text(0.02 / W, 1 - HEAD_Y / H, "(a) The explanation: 14 Shapley values", ha="left", va="top",
             fontsize=TYPE["title"], fontweight="bold", color=t.ink)
    ly = 1 - (LEG_Y + 0.07) / H
    sw = fig.add_axes([0.02 / W, ly - 0.035 / H, 0.22 / W, 0.07 / H]); sw.axis("off")
    sw.set_xlim(0, 2); sw.set_ylim(0, 1)
    sw.add_patch(Rectangle((0, 0), 0.95, 1, fc=t.down, ec="none")); sw.add_patch(Rectangle((1.05, 0), 0.95, 1, fc=t.up, ec="none"))
    fig.text(0.30 / W, ly, "exact (all 16,384 coalitions)", ha="left", va="center", fontsize=TYPE["label"], color=t.ink2)
    lx = 2.30
    fig.add_artist(Line2D([lx / W] * 2, [ly - 0.065 / H, ly + 0.065 / H], color=t.ink, lw=1.3, solid_capstyle="butt"))
    fig.text((lx + 0.08) / W, ly, f"ArraySHAP ({d['hybrid_evaluations']})", ha="left", va="center",
             fontsize=TYPE["label"], color=t.ink2)

    # ---------------- (b) the price on one log axis
    fig.text(B_LEFT / W, 1 - HEAD_Y / H, "(b) Its price: evaluations at $n$ = 14", ha="left", va="top",
             fontsize=TYPE["title"], fontweight="bold", color=t.ink)
    fig.text((B_AXIS - 0.10) / W, 1 - (LEG_Y + 0.07) / H, "lower bound", ha="right", va="center",
             fontsize=TYPE["label"], color=t.ink2)
    fig.text((B_AXIS + 0.10) / W, 1 - (LEG_Y + 0.07) / H, "exact rules", ha="left", va="center",
             fontsize=TYPE["label"], color=t.ink2)
    y_bot, y_top = H - ROWS_TOP - N * PITCH + 0.06, H - ROWS_TOP - 0.02      # axis extent (in)
    l_lo, l_hi = np.log10(20), np.log10(16384) + 0.04
    yv = lambda v: y_bot + (np.log10(v) - l_lo) / (l_hi - l_lo) * (y_top - y_bot)   # noqa: E731
    fig.add_artist(Line2D([B_AXIS / W] * 2, [y_bot / H, y_top / H], color=t.zero, lw=0.9))
    for e in range(2, 5):   # decade ticks, unlabelled except by the numbers at the entries
        fig.add_artist(Line2D([(B_AXIS - 0.03) / W, (B_AXIS + 0.03) / W], [yv(10 ** e) / H] * 2, color=t.zero, lw=0.7))
    cap = fig.text((B_AXIS) / W, (y_bot - 0.06) / H, "model evaluations (logarithmic axis)", ha="center", va="top",
                   fontsize=TYPE["axis"], color=t.muted)
    w_cap = cap.get_window_extent(fig.canvas.get_renderer()).width / 72
    cap.set_x(max(B_AXIS, B_LEFT + w_cap / 2) / W)   # centred on the axis, not left of the panel's heading
    lb, he = d["lower_bound"], d["hermite"]
    left = [(lb["2"], "order \u2264 2"), (lb["3"], "order \u2264 3"), (lb["4"], "order \u2264 4")]
    right = [(he["1,1"], "H(1,1)", False), (he["2,1"], "H(2,1)", False), (he["2,2"], "H(2,2)", False),
             (d["hybrid_evaluations"], "ArraySHAP", True), (d["all"], "all coalitions", False)]
    for v, lab in left:
        y = yv(v) / H
        fig.add_artist(Line2D([(B_AXIS - 0.07) / W, B_AXIS / W], [y, y], color=t.ink2, lw=0.9))
        fig.text((B_AXIS - 0.10) / W, y, f"{lab}  ", ha="right", va="center", fontsize=TYPE["label"], color=t.ink2)
        fig.text((B_AXIS - 0.10) / W, y, f"{v:,}", ha="right", va="center", fontsize=TYPE["label"], color=t.ink,
                 alpha=0)  # measured below
    for v, lab, bold in right:
        y = yv(v) / H
        fig.add_artist(Line2D([B_AXIS / W, (B_AXIS + 0.07) / W], [y, y], color=t.ink, lw=0.9))
        fig.add_artist(Line2D([B_AXIS / W], [y], marker="*" if bold else "o", ms=8.5 if bold else 3.6, mfc=t.ink,
                              mec=t.surface, mew=0.6, ls=""))
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    # left entries: "order t" in secondary ink, then the number in ink next to the axis
    for txt in list(fig.texts):
        if txt.get_alpha() == 0:
            txt.remove()
    for v, lab in left:
        y = yv(v) / H
        num = fig.text((B_AXIS - 0.10) / W, y, f"{v:,}", ha="right", va="center", fontsize=TYPE["label"], color=t.ink)
        wnum = num.get_window_extent(r).width / 72
        for txt in fig.texts:
            if txt.get_text() == f"{lab}  ":
                txt.set_text(lab)
                txt.set_x((B_AXIS - 0.10 - wnum - 0.07) / W)
    for v, lab, bold in right:
        y = yv(v) / H
        num = fig.text((B_AXIS + 0.10) / W, y, f"{v:,}", ha="left", va="center", fontsize=TYPE["label"], color=t.ink,
                       fontweight="bold" if bold else "normal")
        wnum = num.get_window_extent(r).width / 72
        fig.text((B_AXIS + 0.10 + wnum + 0.07) / W, y, lab, ha="left", va="center", fontsize=TYPE["label"],
                 color=t.ink if bold else t.ink2, fontweight="bold" if bold else "normal")
    check_layout(fig)
    save_v2(fig, "fig_explanation_price")


if __name__ == "__main__":
    main()
