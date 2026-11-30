"""Figure 4 (fig:worked) of the article (Section 6.1): the running example explained with interactions, drawn by
shapcub 0.2.0.

Content: the values with their three chained parts (on its own, + in pairs,
+ in groups of 3+) for the six largest features plus race as a named row (the feature without effect in
this game), the other seven in one row; the four largest pairs as dumbbells with the library's pair index
(its tick) and the exact index from all 16,384 coalitions (an open diamond added by this script).

The library draws: shapcub.explain_game(TableGame(table), 14, method="hybrid", seed=0, background_rows=20,
output_kind="probability"), defaults otherwise (values shifted to add up; pair index "simpson+projection"),
and expl.plot(width=W_LIB, compact=True, title=False, notes=False, max_display=6, top=4, share=1.0). One
change of the bar selection, made here and nowhere in the library: the library's row selection
(shapcub.plots._bar_rows, the largest values first) is wrapped so that race is drawn as a named row after
the six largest.

Size: 6.0 x 5.0 in, the frame of the page budget. The library keeps its row pitches and
marks in inches whatever the width, so the figure is drawn on a canvas 1/SCALE = 1/0.865 times the text width,
with the library's type floor raised so that every text is 8 pt or more after the PDF is scaled by SCALE to
6.0 in; marks and row pitches are 0.865 of the library's. White space above and below is cut. The part
labels of the legend use the paper's vocabulary ("alone", "+ in pairs", "+ in larger groups"; the library
says "on its own" and "+ in groups of 3+"), mapped in this script only.

Checks: the drawn values are the rule's values after the shift (Algorithm 1, step 5): the library's
displayed values equal the frozen copy's values after the shift ("hybrid_shifted" of running_example.json,
written by running_example.py with experiments/vendor/shapcub), and its values before the shift equal the frozen
copy's ("hybrid"); the exact pair index is computed here from the table by the Moebius transform, independently
of both libraries.
Run: .venv/bin/python paper/figs/fig_worked.py
"""
import json
import os
import sys
import warnings

import numpy as np

from figcheck import check_layout, crop_scale_pdf, pdf_fonts, pdf_size_in, preview_png
from style import E3, HERE, ROOT, TEXT_W

sys.path.insert(0, ROOT)
import shapcub  # noqa: E402  (current library)
from shapcub import games, plots as _plots  # noqa: E402
from matplotlib.backends.backend_agg import FigureCanvasAgg  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.text import Text  # noqa: E402

assert shapcub.__version__ == "0.2.0", shapcub.__version__

N, INSTANCE = 14, 0
TABLE = os.path.join(E3, "cache", "678b605124", "tables", "adult_census__mlp__i000.npy")
# Print size (5.0 in tall, the frame of the page budget): the library draws the figure on a
# canvas 1/SCALE times the text width with its type floor (shapcub.style.MIN_PT) raised to FLOOR_PT/SCALE, and
# the saved PDF is scaled by SCALE to the text width of 6.0 in. At print size every text is FLOOR_PT or more and
# marks and row pitches are SCALE times the library's; nothing else changes. White space above and below is cut.
SCALE = float(os.environ.get("WORKED_SCALE", "0.865"))
FLOOR_PT = float(os.environ.get("WORKED_FLOOR", "8.0"))
from shapcub import style as _libstyle  # noqa: E402
_libstyle.MIN_PT = FLOOR_PT / SCALE
W_LIB = TEXT_W / SCALE
MODE = f"canvas {W_LIB:.3f} in, floor {FLOOR_PT:g} pt at print size"
MAX_DISPLAY, TOP_PAIRS, NAMED = 6, 4, "race"
DIAMOND_MS = 6.2
# The paper's vocabulary for the three parts (Section 6: "alone", "in pairs", "in larger
# groups"); the library's legend says "on its own" and "+ in groups of 3+". The labels are mapped here, for
# this figure only; the "+" of the chained parts is kept.
VOCAB = {"on its own": "alone", "+ in pairs": "+ in pairs", "+ in groups of 3+": "+ in larger groups"}


def use_paper_vocabulary():
    from shapcub import style as S
    from dataclasses import dataclass
    base = S.LegendEntry

    @dataclass(frozen=True)
    class PaperLegendEntry(base):
        def __post_init__(self):
            object.__setattr__(self, "label", VOCAB.get(self.label, self.label))
    PaperLegendEntry.__name__ = "LegendEntry"
    S.LegendEntry = PaperLegendEntry


def moebius(table, n):
    m = np.array(table, dtype=float)
    idx = np.arange(1 << n)
    for i in range(n):
        hi = idx[(idx & (1 << i)) != 0]
        m[hi] -= m[hi ^ (1 << i)]
    return m


def exact_pair_index(table, n):
    m = moebius(table, n)
    idx = np.arange(1 << n)
    size = np.array([bin(k).count("1") for k in range(1 << n)])
    I = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            K = (1 << i) | (1 << j)
            sel = (idx & K) == K
            I[i, j] = I[j, i] = np.sum(m[sel] / (size[sel] - 1))
    return I


def main():
    ref = json.load(open(os.path.join(HERE, "running_example.json")))
    names = ref["names"]
    table = np.load(TABLE)
    I = exact_pair_index(table, N)
    k_named = names.index(NAMED)

    orig = _plots._bar_rows

    def bar_rows(expl, max_display):             # the six largest, then race, then the rest in one row
        shown, rest = orig(expl, max_display)
        if k_named in shown:
            return shown, rest
        return np.append(shown, k_named), rest[rest != k_named]
    _plots._bar_rows = bar_rows
    use_paper_vocabulary()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        e = shapcub.explain_game(games.TableGame(table), N, seed=INSTANCE, feature_names=names, background_rows=20,
                                 output_kind="probability", output_name="predict_proba[:, 1] (class '>50K')",
                                 method="hybrid")
    sw = [str(w.message) for w in caught if issubclass(w.category, shapcub.ShapcubWarning)]
    raw = np.asarray(e.raw_values)
    assert np.abs(raw - np.array(ref["hybrid"])).max() < 1e-12      # same rule as the frozen copy
    shown_values = np.asarray(e.values)                              # what the figure draws: after the shift
    assert np.abs(shown_values - np.array(ref["hybrid_shifted"])).max() < 1e-12
    assert int(e.n_evaluations) == ref["hybrid_evaluations"]

    fig = e.plot(width=W_LIB, compact=True, title=False, notes=False, max_display=MAX_DISPLAY, top=TOP_PAIRS,
                 share=1.0)
    fig.set_dpi(72)
    FigureCanvasAgg(fig)
    r = fig.canvas.get_renderer()
    fig.draw(r)

    def gid(a):
        return (a.get_gid() or "") if hasattr(a, "get_gid") else ""

    def one(g):
        hits = fig.findobj(lambda o: gid(o) == g)
        assert len(hits) == 1, (g, hits)
        return hits[0]

    ext = lambda a: a.get_window_extent(r)  # noqa: E731
    ticks = [a for a in fig.findobj(lambda o: gid(o).startswith("shapcub/ledger/index/")) if isinstance(a, Line2D)]
    assert len(ticks) == TOP_PAIRS, [gid(a) for a in ticks]
    shown = []
    for a in ticks:
        i, j = (int(k) for k in gid(a).rsplit("/", 1)[1].split(","))
        ax, y = a.axes, float(np.mean(a.get_ydata()))
        lo, hi = sorted(ax.get_xlim())
        assert lo < I[i, j] < hi
        dots = [o for o in ax.get_children() if isinstance(o, Line2D) and o.get_marker() not in (None, "None", "")
                and gid(o).startswith("shapcub/ledger/")]
        z = min([o.get_zorder() for o in dots] + [a.get_zorder()]) - 0.5
        ax.plot([I[i, j]], [y], marker="D", ls="", mfc="none", mec=a.get_color(), mew=0.8, ms=DIAMOND_MS, zorder=z,
                gid=f"paper/ledger/exact/{i},{j}")
        shown.append((names[i], names[j], float(np.asarray(e.pair_index)[i, j]), float(I[i, j])))
    # legend entry for the diamond, after the library's last entry ("pair index"), with the library's spacing
    g0, g1, g2 = (one(f"shapcub/ledger/legend/{k},glyph") for k in range(3))
    l0, l2 = one("shapcub/ledger/legend/0,label"), one("shapcub/ledger/legend/2,label")
    cx = lambda a: 0.5 * (ext(a).x0 + ext(a).x1)  # noqa: E731
    gx = ext(l2).x1 + (cx(g1) - ext(l0).x1)
    tg = g0.get_transform()
    xg, yg = tg.inverted().transform((gx, 0.5 * (ext(g0).y0 + ext(g0).y1)))
    label_txt = "exact index"
    tl = l2.get_transform()
    xl = tl.inverted().transform((gx + ext(l0).x0 - cx(g0), tl.transform(l2.get_position())[1]))
    label = Text(xl[0], xl[1], label_txt, transform=tl, fontsize=l2.get_fontsize(), color=l2.get_color(),
                 fontfamily=l2.get_fontfamily(), fontweight=l2.get_fontweight(), ha=l2.get_ha(), va=l2.get_va(),
                 gid="paper/ledger/legend/exact,label")
    fig.add_artist(label)
    fig.draw(r)
    right = max(ext(t).x1 for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip() and t is not label)
    if ext(label).x1 > right:     # does not fit after "pair index": a second legend line, under the first entry
        label.remove()
        dy = 1.35 * l0.get_fontsize()
        xg, yg = tg.inverted().transform((cx(g0), 0.5 * (ext(g0).y0 + ext(g0).y1) - dy))
        xl = tl.inverted().transform((ext(l0).x0, tl.transform(l0.get_position())[1] - dy))
        label = Text(xl[0], xl[1], label_txt, transform=tl, fontsize=l0.get_fontsize(), color=l0.get_color(),
                     fontfamily=l0.get_fontfamily(), fontweight=l0.get_fontweight(), ha=l0.get_ha(), va=l0.get_va(),
                     gid="paper/ledger/legend/exact,label")
        fig.add_artist(label)
    glyph = Line2D([xg], [yg], transform=tg, marker="D", ls="", mfc="none", mec=g2.get_color(), mew=0.8,
                   ms=DIAMOND_MS, gid="paper/ledger/legend/exact,glyph")
    fig.add_artist(glyph)
    fig.draw(r)

    min_pt = check_layout(fig, scale=SCALE, min_pt=FLOOR_PT)
    texts = [t for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()]
    for t in texts:
        if t is not label:
            assert not ext(t).overlaps(ext(glyph)), t.get_text()
    bars = [t.get_text() for t in fig.findobj(lambda o: gid(o).startswith("shapcub/bars/label/"))]
    W, H = (float(x) for x in fig.get_size_inches())
    tb = fig.get_tightbbox(r)
    lo_in = min([tb.y0] + [ext(t).y0 / 72 for t in texts])
    hi_in = max([tb.y1] + [ext(t).y1 / 72 for t in texts])
    y0, y1 = max(0.0, lo_in - 0.04), min(H, hi_in + 0.04)
    out = os.path.join(HERE, "fig_worked.pdf")
    import matplotlib
    with matplotlib.rc_context({"pdf.fonttype": 42}):
        fig.savefig(out)
        preview_png(fig, "fig_worked_canvas", scale=SCALE)
    crop_scale_pdf(out, y0 * 72, y1 * 72, SCALE)
    fonts = pdf_fonts(out)
    assert fonts and all(fonts.values()), fonts
    w, h = pdf_size_in(out)
    assert abs(w - TEXT_W) < 1e-6, w
    # preview of the saved band at print size
    from PIL import Image
    im = Image.open(os.path.join(HERE, "preview", "fig_worked_canvas.png"))
    dpi_px = im.size[0] / W
    band = im.crop((0, int((H - y1) * dpi_px), im.size[0], int((H - y0) * dpi_px)))
    band.save(os.path.join(HERE, "preview", "fig_worked.png"))
    os.remove(os.path.join(HERE, "preview", "fig_worked_canvas.png"))
    print(f"wrote fig_worked.pdf: {w:.2f} x {h:.2f} in (mode {MODE}, library canvas {W_LIB:.3f} in, scale {SCALE:.4f}); smallest "
          f"text {min_pt:.1f} pt at print size; fonts embedded: {len(fonts)}")
    print("bar rows:", bars)
    print("warning:", sw)
    print("pairs (library index, exact):", [(a, b, round(x, 4), round(y, 4)) for a, b, x, y in shown])
    k = names.index(NAMED)
    print(f"drawn values = the rule's values after the shift (largest difference to the frozen copy "
          f"{np.abs(shown_values - np.array(ref['hybrid_shifted'])).max():.1e})")
    print(f"race: displayed {float(e.values[k]):+.2e}, before the shift {raw[k]:+.2e}; parts alone {float(e.alone[k]):+.1e}, pairs "
          f"{float(e.pairs_part[k]):+.1e}, 3+ {float(e.higher_part[k]):+.2e}")


if __name__ == "__main__":
    main()
