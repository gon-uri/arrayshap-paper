"""Figure fig:glance (Section 5): the hybrid's coalitions, readings and errors at a glance, for the
running example (running_example.json).

Colour and layout:
* The hybrid's two ingredients get one colour each, as in fig_profile.py, from the library's tokens:
  end layers teal (tokens.teal[2], #248A75), the orthogonal array amber-orange (tokens.categories[1],
  #E08A1E). (a) end-layer bars filled teal, array rows as orange-edged boxes with a light orange fill, the
  two coalitions in both as a teal dot with an orange ring, the coalitions not evaluated in the grid grey;
  (b) the end readings teal (dots and tangents), the midpoint an orange ring; (c) ink: the hybrid's values
  are the ink stars of Figures 1, 2 and 6, the exact values an open diamond as the exact index of
  Figure 4, the right triangle of the two errors lightly filled. Coral and indigo are not used (they mean
  direction). Markers and shapes still separate every element in greyscale.
* Air: 2.88 in tall; a clear gap between (a) and (b) and between (b) and (c); the labels of the
  readings sit away from their marks; the legend of (a) has a wider pitch.

Writes fig_glance.pdf (this folder) and a PNG preview into $FIG_V2_PREVIEW (default: preview/, as
fig_glance.png).
Run: .venv/bin/python fig_glance.py (from this folder)
"""
import json
import os
import subprocess
import sys
from math import comb

import numpy as np

N, INSTANCE = 14, 0           # the running example: adult census network, n = 14, first test instance
END = (0, 1, 2, 12, 13, 14)   # sizes of the end layers of the hybrid (at most two present or absent)


def numbers():
    """Row sizes of the running example's array and the evaluation count (frozen library copy)."""
    from style import VENDOR
    sys.path.insert(0, VENDOR)
    import shapcub
    from shapcub import designs, rules as R, theory
    assert os.path.dirname(os.path.abspath(shapcub.__file__)) == os.path.join(VENDOR, "shapcub")
    A, _ = R._assign_columns(None, N, INSTANCE, True)      # the hybrid's own array (running_example.py)
    A = np.asarray(A, dtype=bool)
    assert A.shape == (256, N) and len({r.tobytes() for r in A}) == 256
    assert designs.check_strength5(A)
    assert np.all(A.sum(0) == 128)                          # every feature present in half the rows
    sizes = A.sum(1)
    hist = np.bincount(sizes, minlength=N + 1).tolist()
    layers = [comb(N, k) for k in range(N + 1)]
    n_end = sum(layers[k] for k in END)
    overlap = int(sum(hist[k] for k in END))
    total = n_end + len(A) - overlap
    assert total == theory.n_evaluations("hybrid", N, seed=INSTANCE)
    # the two shared rows are the empty and the full coalition
    assert overlap == 2 and hist[0] == 1 and hist[N] == 1
    print(json.dumps(dict(hist=hist, layers=layers, n_end=n_end, rows=len(A), overlap=overlap,
                          total=total, all=1 << N)))


if len(sys.argv) > 1 and sys.argv[1] == "--numbers":
    numbers()
    sys.exit(0)

import matplotlib.colors as mc  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Polygon, Rectangle  # noqa: E402

from figcheck import check_layout, pdf_fonts, pdf_size_in  # noqa: E402
from style import HERE, PREVIEW, STAR_MS, TEXT_W, TYPE, plt, setup_lib  # noqa: E402

W, H = TEXT_W, 2.88
FEATURE = "occupation"

# layout, inches from the bottom-left corner
L_X = 0.02                     # left margin of the left column (headings, gutter)
XA0, XA1 = 1.22, 3.52          # size 0 and size 14 in (a); p = 0 and p = 1 in (b)
BW = 0.12                      # bar width
LENS = 0.76                    # height of the tallest bar (size 7)
A_TOP = 2.53                   # top of the tallest bar
B_HEAD = 1.43                  # top of the heading of (b)
B_TOP, B_BOT = 1.10, 0.62      # (b): y of the top and bottom of the profile's range
C_L = 3.95                     # left edge of panel (c)
C_X0, C_Y0, C_S = 4.42, 0.50, 1.30   # (c): origin of the sketch and its unit (in)


def blend(hexcol, share, surface="#FFFFFF"):
    a, s = np.array(mc.to_rgb(hexcol)), np.array(mc.to_rgb(surface))
    return tuple(s + share * (a - s))


def arrow(ax, xy0, xy1, color, lw=0.9, ms=7, z=6):
    ax.add_patch(FancyArrowPatch(xy0, xy1, arrowstyle="-|>", mutation_scale=ms, lw=lw, color=color,
                                 shrinkA=0, shrinkB=0, zorder=z))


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
    out = subprocess.run([sys.executable, os.path.abspath(__file__), "--numbers"], capture_output=True,
                         text=True, cwd=HERE, check=True)
    nb = json.loads(out.stdout.strip().splitlines()[-1])
    d = json.load(open(os.path.join(HERE, "running_example.json")))
    assert nb["total"] == d["hybrid_evaluations"] == 466 and nb["all"] == d["all"] == 16384
    assert nb["n_end"] == d["hermite"]["2,2"] == 212
    assert nb["n_end"] + nb["rows"] - nb["overlap"] == nb["total"]
    P = d["profile"][FEATURE]
    hyb = 7 / 30 * (P["g0"] + P["g1"]) + 1 / 60 * (P["slope0"] - P["slope1"]) + 8 / 15 * P["mid_array"]
    assert abs(hyb - P["hybrid"]) < 1e-12          # the weights of the figure give the hybrid's value

    END_C = t.teal[2]                             # end layers (as fig_profile.py)
    ARR_C = t.categories[1]                       # the orthogonal array (as fig_profile.py)
    ARR_F = blend(ARR_C, 0.22)                    # light fill of the array's boxes
    REST_C = t.grid                               # coalitions not evaluated
    fig = plt.figure(figsize=(W, H), dpi=72)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
    T = dict(fontsize=TYPE["label"], color=t.ink2)
    HEAD = dict(fontsize=TYPE["title"], fontweight="bold", color=t.ink, va="top", ha="left")
    pitch = (XA1 - XA0) / N
    xk = lambda k: XA0 + k * pitch                                     # noqa: E731
    cmax = max(nb["layers"])
    hk = lambda c: LENS * np.sqrt(c / cmax)                            # noqa: E731
    YM = A_TOP - LENS / 2

    # ---------------- (a) the coalitions, one bar per size
    ax.text(L_X, H - 0.03, f"(a) Coalitions evaluated: {nb['n_end']} + {nb['rows']} − {nb['overlap']} = "
            f"{nb['total']} of {nb['all']:,}", **HEAD)
    for k in range(N + 1):
        c, a = nb["layers"][k], nb["hist"][k]
        h = hk(c)
        ax.add_patch(Rectangle((xk(k) - BW / 2, YM - h / 2), BW, h, lw=0,
                               fc=END_C if k in END else REST_C, zorder=2))
        if a and k not in END:
            ha = hk(a)
            ax.add_patch(Rectangle((xk(k) - BW / 2, YM - ha / 2), BW, ha, lw=1.0, ec=ARR_C, fc=ARR_F,
                                   zorder=3))
    for k in (0, N):   # the empty and the full coalition: end layer and array row
        ax.plot([xk(k)], [YM], "o", ms=5.6, mfc=END_C, mec=ARR_C, mew=1.4, zorder=4)
    # gutter legend, top-aligned with the bars
    gy, gstep = A_TOP - 0.06, 0.15
    sw = 0.13
    items = (("rect", END_C, None, f"end layers: {nb['n_end']}"),
             ("rect", ARR_F, ARR_C, f"array rows: {nb['rows']}"),
             ("dot", END_C, ARR_C, f"in both: {nb['overlap']}"),
             ("rect", REST_C, None, "not evaluated"))
    for j, (kind, fc, ec, label) in enumerate(items):
        y = gy - j * gstep
        if kind == "rect":
            ax.add_patch(Rectangle((L_X + 0.005, y - 0.045), sw, 0.09, lw=1.0 if ec else 0, ec=ec or "none", fc=fc))
        else:
            ax.plot([L_X + 0.005 + sw / 2], [y], "o", ms=5.6, mfc=fc, mec=ec, mew=1.4)
        ax.text(L_X + sw + 0.08, y, label, ha="left", va="center", **T)
    ax.text(L_X, gy - 4 * gstep, "bar height ∝ √count", ha="left", va="center", fontsize=TYPE["small"],
            color=t.muted)
    ny = A_TOP - LENS - 0.04                    # one baseline for the sizes, under the tallest bar
    for k in range(N + 1):
        ax.text(xk(k), ny, f"{k}", ha="center", va="top", fontsize=TYPE["tick"], color=t.ink2)
    ax.text(L_X, ny, "features present", ha="left", va="top", **T)

    # ---------------- (b) occupation's profile and its five readings
    ax.text(L_X, B_HEAD, "(b) Five readings of each feature’s profile", **HEAD)
    p, g = np.array(P["p"]), np.array(P["g"])
    glo, ghi = -0.158, -0.025
    X = lambda q: XA0 + q * (XA1 - XA0)                               # noqa: E731
    Y = lambda v: B_BOT + (v - glo) / (ghi - glo) * (B_TOP - B_BOT)   # noqa: E731
    ax.plot(X(p), Y(g), color=t.muted, lw=1.1, zorder=3)
    for q0, y0, s in ((0.0, P["g0"], P["slope0"]), (1.0, P["g1"], P["slope1"])):
        qs = np.array([q0, q0 + 0.085]) if q0 == 0 else np.array([q0 - 0.085, q0])
        ax.plot(X(qs), Y(y0 + s * (qs - q0)), color=END_C, lw=2.8, solid_capstyle="round", zorder=4)
        ax.plot([X(q0)], [Y(y0)], "o", ms=6.0, mfc=END_C, mec=t.surface, mew=1.0, zorder=5)
    xm, ym = X(0.5), Y(P["mid_array"])
    ax.plot([xm], [ym], "o", ms=7.0, mfc=t.surface, mec=ARR_C, mew=1.6, zorder=6)
    # labels: the five readings named as in Algorithm 1: the left height in the gutter beside its dot, the
    # left slope under it (the curve rises away to the right), the midpoint under the hump, the right
    # height and slope under the right end
    yl = Y(P["g0"])
    ax.text(X(0) - 0.12, yl, "alone × 7/30", ha="right", va="center", **T)
    ax.text(L_X, yl - 0.19, "pairs at the bottom × 1/60", ha="left", va="center", **T)
    ax.text(xm, ym - 0.12, "midpoint × 8/15", ha="center", va="top", **T)
    yr = Y(P["g1"])
    ax.text(X(1), yr - 0.22, "in full context × 7/30", ha="right", va="center", **T)
    ax.text(X(1), yr - 0.22 - 0.165, "pairs at the top × −1/60", ha="right", va="center", **T)
    ax.text(L_X, 0.13, "ends from the end layers, midpoint from the array", ha="left", va="bottom",
            fontsize=TYPE["small"], color=t.muted)

    # ---------------- (c) the shift, sketched for two features
    ax.text(C_L, H - 0.03, "(c) One shift for all values", **HEAD)
    ax.text(C_L, H - 0.36, "the same amount for every feature", ha="left", va="center", **T)
    U = lambda u, v: (C_X0 + u * C_S, C_Y0 + v * C_S)                 # noqa: E731
    top = 1.20
    ax.plot(*zip(U(0, 0), U(1.20, 0)), color=t.zero, lw=0.9, zorder=1)
    ax.plot(*zip(U(0, 0), U(0, top)), color=t.zero, lw=0.9, zorder=1)
    ax.text(*U(1.20, -0.05), "value of feature 1", ha="right", va="top", **T)
    ax.text(*U(0.04, top), "value of feature 2", ha="left", va="center", **T)
    csum = 0.98                                   # the line u + v = csum: values that add up
    ax.plot(*zip(U(0.12, csum - 0.12), U(0.96, csum - 0.96)), color=t.ink, lw=1.1, zorder=2)
    B = (0.18, 0.22)                              # before the shift
    sh = (csum - B[0] - B[1]) / 2                 # the same shift for both coordinates
    Pp = (B[0] + sh, B[1] + sh)                   # after: the orthogonal projection onto the line
    E = (Pp[0] + 0.33, Pp[1] - 0.33)              # exact values, on the line
    # the right triangle before - after - exact, lightly filled: the two errors are its hypotenuse and a leg
    ax.add_patch(Polygon([U(*B), U(*Pp), U(*E)], closed=True, fc=t.slate_ramp[0], ec="none", zorder=1.2))
    ax.plot(*zip(U(*B), U(*E)), color=t.muted, lw=1.0, ls=(0, (1.2, 1.6)), zorder=2)
    ax.plot(*zip(U(*Pp), U(*E)), color=t.ink, lw=2.8, solid_capstyle="butt", zorder=3)
    # right-angle mark at the projection
    r = 0.075
    e1, e2 = np.array([1, -1]) / np.sqrt(2), np.array([-1, -1]) / np.sqrt(2)   # along the line, towards B
    q = np.array(Pp)
    sq = [q + r * e1, q + r * (e1 + e2), q + r * e2]
    ax.plot(*zip(*[U(*v) for v in sq]), color=t.ink2, lw=0.7, zorder=3)
    arrow(ax, U(*B), U(Pp[0] - 0.045, Pp[1] - 0.045), t.ink2, lw=1.1)
    ax.plot(*U(*E), "D", ms=5.4, mfc=t.surface, mec=t.ink, mew=1.0, zorder=7)
    ax.plot(*U(*B), "*", ms=STAR_MS, mfc=t.surface, mec=t.ink, mew=0.9, zorder=7)
    ax.plot(*U(*Pp), "*", ms=STAR_MS, mfc=t.ink, mec=t.surface, mew=0.5, zorder=7)
    ax.text(*U(B[0], B[1] - 0.08), "before", ha="center", va="top", **T)
    ax.text(U(*Pp)[0] - 0.16, U(*Pp)[1] + 0.01, "after", ha="right", va="center", **T)   # in the wedge
    ax.text(*U(E[0] + 0.06, E[1] + 0.015), "exact", ha="left", va="bottom", **T)
    ax.text(W - 0.02, U(0, 1.0)[1], "values that add up to\nprediction minus\naverage prediction", ha="right",
            va="top", linespacing=1.25, **T)
    yt = U(0, (B[1] + E[1]) / 2 - 0.08)[1]           # top of the label; the line is nearest at that height
    x_line = C_X0 + C_S * (csum - (yt - C_Y0) / C_S)
    ax.text(x_line - 0.12, yt, "error", ha="right", va="top", fontsize=TYPE["small"], color=t.muted)
    mx, my = (Pp[0] + E[0]) / 2, (Pp[1] + E[1]) / 2
    ax.text(*U(mx + 0.06, my + 0.04), "error", ha="left", va="bottom", fontsize=TYPE["small"], color=t.muted)

    # flow (b) -> (c): each feature's weighted sum is its value before the shift; the arrow crosses the
    # y axis through a knock-out
    ya = U(*B)[1]
    xg = U(0, 0)[0]
    ax.add_patch(Rectangle((xg - 0.03, ya - 0.035), 0.06, 0.07, lw=0, fc=t.surface, zorder=1.5))  # knock-out
    arrow(ax, (XA1 + 0.20, ya), (U(*B)[0] - 0.11, ya), t.ink2)
    ax.text(xg - 0.10, ya + 0.06, "weighted\nsum", ha="right", va="bottom", linespacing=1.15, **T)

    check_layout(fig)
    save_v2(fig, "fig_glance")


if __name__ == "__main__":
    main()
