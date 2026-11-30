"""Figure 8 (fig:example-text) of the article, Appendix A.2: the text example, drawn by shapcub 0.2.0.

Content: the library's composite of the text example of Qwen3.5-4B (eight sentences, deletion removal, all 256
coalitions): t.plot(triples=True, width=7.25, compact=True, title=False, notes=False, theme="light"). No model
call: the stored explanation results/text_example/expl_main.shapcub.npz is loaded.

Type: as for Figure 7 (fig_card_image.py), the library's type floor (shapcub.style.MIN_PT, 7 pt) is raised
before drawing, so the library measures and reflows its layout with the larger type. The figure is drawn
7.25 in wide with a floor of 9.67 pt and its PDF scaled to the text width (factor 6.0/7.25), so the smallest
type prints at 8 pt, the floor of the article's dense figures, and the figure, 6.2 in high,
leaves room for its caption on a float page (drawn at 6.0 in with a 9 pt floor it is 7.8 in high). Two words change: the library's axis titles
"Pair effect on the output" and "Three-way effect on the output" read "Pair interaction" and "Three-way
interaction", the words of the article. Nothing else in the library changes. White space above and below the
drawing is cut. Numbers are checked against media_numbers.txt (Shapley values of the sister
and cities sentences, the triple of the three facts).
Run: .venv/bin/python paper/figs/fig_example_text.py
"""
import os
import sys
import warnings

import numpy as np

from figcheck import check_layout, crop_scale_pdf, pdf_fonts, pdf_size_in, preview_png
from style import HERE, PREPRINT_FIGS, ROOT, TEXT_W

sys.path.insert(0, ROOT)
import shapcub  # noqa: E402
from shapcub import style as _libstyle  # noqa: E402
from matplotlib.backends.backend_agg import FigureCanvasAgg  # noqa: E402
from matplotlib.text import Text  # noqa: E402

assert shapcub.__version__ == "0.2.0", shapcub.__version__
DRAW_W = 7.25                # drawn width (in); the PDF is scaled by TEXT_W / DRAW_W
SCALE = TEXT_W / DRAW_W
PRINT_PT = 8.0               # smallest type at print size
_libstyle.MIN_PT = PRINT_PT / SCALE + 1e-6
TXT = os.path.join(ROOT, "results", "text_example")
RENAME = {"Pair effect on the output": "Pair interaction",
          "Three-way effect on the output": "Three-way interaction"}
warnings.simplefilter("ignore")


def media_numbers():
    out = {}
    for ln in open(os.path.join(PREPRINT_FIGS, "media_numbers.txt")):
        if ": " in ln:
            k, v = ln.rstrip("\n").rsplit(": ", 1)
            out[k] = v
    return out


def main():
    t = shapcub.load(os.path.join(TXT, "expl_main.shapcub.npz"))
    names = list(t.feature_names)
    mn = media_numbers()
    for n in ("sister", "employers", "cities"):
        assert abs(float(np.asarray(t.values)[names.index(n)]) - float(mn[f"text value {n}"])) < 1e-9, n
    tr = t.triple("sister", "employers", "cities")
    for key, v in (("absent", tr.absent), ("present", tr.present), ("index", tr.index)):
        assert abs(float(v) - float(mn[f"text triple {key}"])) < 1e-9, key
    fig = t.plot(triples=True, width=DRAW_W, compact=True, title=False, notes=False, theme="light")
    fig.set_dpi(72)
    if not hasattr(fig.canvas, "get_renderer"):
        FigureCanvasAgg(fig)
    r = fig.canvas.get_renderer()
    fig.draw(r)
    hit = [x for x in fig.findobj(Text) if x.get_visible() and x.get_text() in RENAME]
    assert sorted(x.get_text() for x in hit) == sorted(RENAME), [x.get_text() for x in hit]
    for x in hit:
        x.set_text(RENAME[x.get_text()])
    fig.draw(r)
    min_pt = check_layout(fig, scale=SCALE, min_pt=PRINT_PT)
    W, H = (float(x) for x in fig.get_size_inches())
    assert abs(W - DRAW_W) < 1e-9, W
    texts = [x for x in fig.findobj(Text) if x.get_visible() and x.get_text().strip()]
    tb = fig.get_tightbbox(r)
    lo = min([tb.y0] + [x.get_window_extent(r).y0 / 72 for x in texts])
    hi = max([tb.y1] + [x.get_window_extent(r).y1 / 72 for x in texts])
    y0, y1 = max(0.0, lo - 0.04), min(H, hi + 0.04)
    out = os.path.join(HERE, "fig_example_text.pdf")
    import matplotlib
    with matplotlib.rc_context({"pdf.fonttype": 42}):
        fig.savefig(out)
        preview_png(fig, "fig_example_text_canvas", scale=SCALE)
    crop_scale_pdf(out, y0 * 72, y1 * 72, SCALE)
    fonts = pdf_fonts(out)
    assert fonts and all(fonts.values()), fonts
    w, h = pdf_size_in(out)
    from PIL import Image
    im = Image.open(os.path.join(HERE, "preview", "fig_example_text_canvas.png"))
    px = im.size[0] / W
    im.crop((0, int((H - y1) * px), im.size[0], int((H - y0) * px))).save(os.path.join(HERE, "preview",
                                                                                      "fig_example_text.png"))
    os.remove(os.path.join(HERE, "preview", "fig_example_text_canvas.png"))
    print(f"wrote fig_example_text.pdf: {w:.2f} x {h:.2f} in; smallest text {min_pt:.1f} pt at print size; fonts embedded: "
          f"{len(fonts)}")
    print(f"  triple (sister, employers, cities): absent {tr.absent:+.2f}, present {tr.present:+.2f}, "
          f"index {tr.index:+.2f}")


if __name__ == "__main__":
    main()
