"""Figure 2 (fig:profile): one feature's profile and the weight error of three rules.

Content: (a) occupation's profile, its signed area (the exact Shapley value),
the end layers' readings (heights and slopes at p = 0 and p = 1), the exact midpoint and the array's
estimate of it, the hybrid's quartic through them and its area; (b) the weight error e(k) of H(2,2),
Simpson and the hybrid per group size k. Data: running_example.json.

Colour and layout:
* Colour with one meaning across Figures 2 and 3. The two ingredients of the hybrid get one colour each,
  from the library's tokens: the end layers teal (tokens.teal[2], #248A75), the orthogonal array amber-orange
  (tokens.categories[1], #E08A1E). The rules follow their ingredients: H(2,2) reads only the end layers
  (teal, squares), the Simpson rule reads the array's midpoint (orange, circles), and the hybrid, which
  combines both, stays ink with the star it has in Figures 1 and 6. Coral and indigo keep their one job:
  the area's tint (the area is negative: it lowers the output). Colour is never the only cue: markers
  differ (square / circle / star), every curve has a direct label.
* (b): the vertical range is chosen for the comparison (-0.47 to 0.22, a labelled tick every 0.1); H(2,2)
  leaves it at k = 12; the exit is marked with a down-pointing triangle at the bottom edge and the value
  where the curve ends (k = 24) is written next to it, so nothing is hidden.
* Air: 3.20 in tall; the legend of (a) has its own rows with space above and below; panel (b)
  is wider and its labels sit clear of the curves.

Writes fig_profile.pdf (this folder) and a PNG preview into $FIG_V2_PREVIEW (default: preview/, as
fig_profile.png).
Run: .venv/bin/python fig_profile.py (from this folder)
"""
import json
import os

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator

from figcheck import check_layout, pdf_fonts, pdf_size_in
from style import HERE, PREVIEW, TEXT_W, TYPE, plt, setup_lib

W, H = TEXT_W, 3.20
TOP = 0.03
LEG1, LEG2 = 0.37, 0.58   # centres of the two legend rows of (a) (in from the top)
PLOT_TOP = 0.90           # top of the plots (in from the top)
PLOT_BOT = 0.55           # bottom of the plots (in from the bottom): ticks and axis title
A_L, A_R = 0.52, 2.98     # panel (a) plot, in
B_L, B_R = 3.86, 5.93     # panel (b) plot, in
FEATURE = "occupation"
STAR_MS_B = 6.4


def tint(hexcol, share, surface="#FFFFFF"):
    import matplotlib.colors as mc
    a, s = np.array(mc.to_rgb(hexcol)), np.array(mc.to_rgb(surface))
    return tuple(s + share * (a - s))


def fmt2(v):
    return f"{v:+#.2g}".replace("-", "−")


def quartic(g0, d0, gm, g1, d1):
    """Coefficients (c0..c4) of the polynomial with q(0)=g0, q'(0)=d0, q(1/2)=gm, q(1)=g1, q'(1)=d1."""
    A = np.array([[1, 0, 0, 0, 0], [0, 1, 0, 0, 0], [1, .5, .25, .125, .0625], [1, 1, 1, 1, 1], [0, 1, 2, 3, 4]], float)
    return np.linalg.solve(A, np.array([g0, d0, gm, g1, d1]))


def colours(t):
    """The paper's colours for the hybrid's two ingredients (library tokens)."""
    return t.teal[2], t.categories[1]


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
    END_C, ARR_C = colours(t)
    d = json.load(open(os.path.join(HERE, "running_example.json")))
    P = d["profile"][FEATURE]
    p, g = np.array(P["p"]), np.array(P["g"])
    c = quartic(P["g0"], P["slope0"], P["mid_array"], P["g1"], P["slope1"])
    q = sum(c[k] * p ** k for k in range(5))
    area_q = float(sum(c[k] / (k + 1) for k in range(5)))
    assert abs(area_q - P["hybrid"]) < 1e-12, (area_q, P["hybrid"])   # the hybrid's value is the curve's area

    fig = plt.figure(figsize=(W, H), dpi=72)
    ph = H - PLOT_TOP - PLOT_BOT
    ax = fig.add_axes([A_L / W, PLOT_BOT / H, (A_R - A_L) / W, ph / H])
    bx = fig.add_axes([B_L / W, PLOT_BOT / H, (B_R - B_L) / W, ph / H])
    kw = dict(fontsize=TYPE["label"], color=t.ink2)

    # ---------------- (a)
    ax.fill_between(p, 0, g, where=g >= 0, color=tint(t.up, 0.22), lw=0, zorder=1, interpolate=True)
    ax.fill_between(p, 0, g, where=g <= 0, color=tint(t.down, 0.22), lw=0, zorder=1, interpolate=True)
    ax.axhline(0, color=t.zero, lw=0.9, zorder=2)
    ax.plot(p, g, color=t.ink, lw=1.5, zorder=4)
    ax.plot(p, q, color=t.ink2, lw=1.2, ls=(0, (3.5, 2.0)), zorder=5)
    # end heights and slopes (end layers): short tangents and a dot, teal
    for x0, y0, s in ((0.0, P["g0"], P["slope0"]), (1.0, P["g1"], P["slope1"])):
        xs = np.array([x0, x0 + 0.13]) if x0 == 0 else np.array([x0 - 0.13, x0])
        ax.plot(xs, y0 + s * (xs - x0), color=END_C, lw=2.8, solid_capstyle="round", zorder=6)
        ax.plot([x0], [y0], "o", ms=6.0, mfc=END_C, mec=t.surface, mew=1.0, zorder=7, clip_on=False)
    # the exact midpoint (ink dot) inside the ring of the array's estimate (orange)
    ax.plot([0.5], [P["mid"]], "o", ms=3.4, mfc=t.ink, mec=t.ink, mew=0, zorder=8)
    ax.plot([0.5], [P["mid_array"]], "o", ms=8.0, mfc="none", mec=ARR_C, mew=1.6, zorder=9)
    ax.set_xlim(0, 1)
    ylo, yhi = -0.19, 0.075
    ax.set_ylim(ylo, yhi)
    ax.xaxis.set_major_locator(FixedLocator([0, 0.5, 1])); ax.set_xticklabels(["0", "1/2", "1"])
    ax.yaxis.set_major_locator(FixedLocator([-0.15, -0.1, -0.05, 0, 0.05]))
    ax.set_yticklabels(["−0.15", "−0.10", "−0.05", "0", "0.05"])
    ax.tick_params(axis="y", pad=5)
    ax.tick_params(axis="x", pad=5)
    ax.grid(True, axis="x", color=t.grid, lw=0.5)
    ax.set_axisbelow(True)
    # direct labels
    ax.annotate(f"alone {fmt2(P['g0'])}", (0, P["g0"]), xytext=(8, -2), textcoords="offset points", ha="left",
                va="center", **kw)
    ax.annotate(f"in full context {fmt2(P['g1'])}", (1, P["g1"]), xytext=(1, 0.045), textcoords="data",
                ha="right", va="center", arrowprops=dict(arrowstyle="-", color=t.muted, lw=0.6, shrinkA=2, shrinkB=5), **kw)
    ax.annotate("midpoint", (0.5, P["mid"]), xytext=(-9, 12), textcoords="offset points", ha="right", va="bottom",
                **kw)
    ax.text(0.5, -0.128, f"area = Shapley value {fmt2(P['area'])}", ha="center", va="center",
            fontsize=TYPE["label"], color=t.ink)
    ax.text(0, -0.30 / ph, "share of the other features present, $p$", transform=ax.transAxes, ha="left", va="top",
            fontsize=TYPE["axis"], color=t.ink2)
    fig.text(0.02 / W, 1 - TOP / H, "(a) Occupation’s profile and its area", ha="left",
             va="top", fontsize=TYPE["title"], fontweight="bold", color=t.ink)
    # legend rows of (a): what the marks are; a row each for the exact quantities and the rule's
    items1 = [(Line2D([], [], color=t.ink, lw=1.5), "profile"),
              (Line2D([], [], ls="", marker="o", ms=3.4, mfc=t.ink, mec=t.ink), "midpoint")]
    items2 = [(Line2D([], [], color=END_C, lw=2.8, marker="o", ms=6.0, mfc=END_C, mec=t.surface, mew=1.0),
               "end layers"),
              (Line2D([], [], ls="", marker="o", ms=8.0, mfc="none", mec=ARR_C, mew=1.6), "array’s midpoint"),
              (Line2D([], [], color=t.ink2, lw=1.2, ls=(0, (3.5, 2.0))), f"ArraySHAP’s curve, area {fmt2(P['hybrid'])}")]
    lkw = dict(loc="center left", frameon=False, fontsize=TYPE["label"], labelcolor=t.ink2, handlelength=1.7,
               handletextpad=0.45, columnspacing=1.3, borderpad=0, borderaxespad=0)
    row1 = items1 + items2[:1]
    row2 = items2[1:]
    fig.legend([h for h, _ in row1], [s for _, s in row1], bbox_to_anchor=(0.0, 1 - LEG1 / H), ncol=len(row1), **lkw)
    fig.legend([h for h, _ in row2], [s for _, s in row2], bbox_to_anchor=(0.0, 1 - LEG2 / H), ncol=len(row2), **lkw)

    # ---------------- (b)
    we = d["weight_error"]
    k = np.array(we["k"])
    ylo_b, yhi_b = -0.47, 0.22
    bx.axhline(0, color=t.zero, lw=0.9, zorder=1)
    styles = {"H22": dict(color=END_C, marker="s", ms=3.7, mfc=END_C, mec=t.surface, mew=0.5, lw=1.3),
              "simpson": dict(color=ARR_C, marker="o", ms=4.0, mfc=ARR_C, mec=t.surface, mew=0.5, lw=1.3),
              "hybrid": dict(color=t.ink, marker="*", ms=STAR_MS_B, mfc=t.ink, mec=t.surface, mew=0.4, lw=1.4)}
    for key in ("H22", "simpson", "hybrid"):
        y = np.array(we[key])
        bx.plot(k, y, zorder=3 if key != "hybrid" else 4, clip_on=True, **styles[key])
    bx.set_xlim(0.3, 24.7); bx.set_ylim(ylo_b, yhi_b)
    bx.xaxis.set_major_locator(FixedLocator([1, 5, 10, 15, 20, 24]))
    ticks = [-0.4, -0.3, -0.2, -0.1, 0, 0.1, 0.2]
    bx.yaxis.set_major_locator(FixedLocator(ticks))
    bx.set_yticklabels([("0" if v == 0 else f"{v:.1f}".replace("-", "−")) for v in ticks])
    bx.tick_params(axis="y", pad=5)
    bx.tick_params(axis="x", pad=5)
    bx.grid(True, axis="y", color=t.grid, lw=0.5); bx.set_axisbelow(True)
    # where H(2,2) leaves the range: interpolate the crossing of the bottom edge, mark it at the edge
    h22 = np.array(we["H22"])
    j = int(np.argmax(h22 < ylo_b))
    kx = k[j - 1] + (ylo_b - h22[j - 1]) / (h22[j] - h22[j - 1]) * (k[j] - k[j - 1])
    bx.plot([kx], [ylo_b], marker="v", ms=6.0, mfc=END_C, mec=END_C, ls="", clip_on=False, zorder=6)
    bx.annotate(f"{h22[-1]:.2f} at $k$ = {k[-1]}".replace("-", "−"), (kx, ylo_b), xytext=(6, 2),
                textcoords="offset points", ha="left", va="bottom", fontsize=TYPE["small"], color=t.muted)
    e10 = we["H22"][9]
    bx.annotate("H(2,2)", (8, we["H22"][7]), xytext=(-8, 0), textcoords="offset points", ha="right", va="center",
                fontsize=TYPE["label"], color=t.ink)
    bx.annotate("Simpson", (21, we["simpson"][20]), xytext=(0, 7), textcoords="offset points", ha="center",
                va="bottom", fontsize=TYPE["label"], color=t.ink)
    bx.annotate("ArraySHAP", (21, we["hybrid"][20]), xytext=(2, -9), textcoords="offset points", ha="center", va="top",
                fontsize=TYPE["label"], color=t.ink, fontweight="bold")
    bx.text(0, -0.30 / ph, "group size $k$", transform=bx.transAxes, ha="left", va="top", fontsize=TYPE["axis"],
            color=t.ink2)
    fig.text((B_L - 0.42) / W, 1 - TOP / H, "(b) Weight error per group size", ha="left", va="top",
             fontsize=TYPE["title"], fontweight="bold", color=t.ink)
    fig.text((B_L - 0.42) / W, 1 - LEG1 / H, "rule’s weight minus 1/$k$", ha="left", va="center",
             fontsize=TYPE["label"], color=t.ink2)
    check_layout(fig)
    save_v2(fig, "fig_profile")
    print(f"hybrid curve area {area_q:+.4f}; exact {P['area']:+.4f}; H(2,2) error at k = 10: {e10:+.4f}; "
          f"H(2,2) leaves the range at k = {kx:.2f}")


if __name__ == "__main__":
    main()
