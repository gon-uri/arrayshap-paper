"""Figure 7 (fig:cards) of the article: the image interaction card, drawn by shapcub 0.2.0.

Content: the pair (left cat, right cat) under the two questions "How many cats?" and "Is
there a cat?" of Qwen3-VL-2B-Instruct, nine players, blur removal, with every other player absent (blurred)
and present: shapcub.compare_cards([count, yes], ("left cat", "right cat"), labels=[...], width=6.0,
compact=True, title=False, notes=False, theme="light"). No model call: the stored explanations under
examples/showcase_image/ are loaded.

Type: the library keeps type at its default size with a floor of 7 pt (shapcub.style.MIN_PT); the journal's
figures need 9 pt, so this script raises that floor to 9 pt before drawing (the
library then measures and reflows its layout with the larger type). Nothing else in the library changes.
White space above and below the drawing is cut. Numbers on the card are checked against the
media_numbers.txt (pair absent, present and index under both questions).
Run: .venv/bin/python paper/figs/fig_card_image.py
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
_libstyle.MIN_PT = 9.0
IMG = os.path.join(ROOT, "examples", "showcase_image")
warnings.simplefilter("ignore")


def media_numbers():
    out = {}
    for ln in open(os.path.join(PREPRINT_FIGS, "media_numbers.txt")):
        if ": " in ln:
            k, v = ln.rstrip("\n").rsplit(": ", 1)
            out[k] = v
    return out


def main():
    y = shapcub.load(os.path.join(IMG, "expl_cats_ehrenbach_yes.shapcub.npz"))
    c = shapcub.load(os.path.join(IMG, "expl_cats_ehrenbach_count.shapcub.npz"))
    names = list(y.feature_names)
    L, R = names.index("left cat"), names.index("right cat")
    mn = media_numbers()
    for q, e in (("count", c), ("yes", y)):
        for key, arr in (("absent", e.pair_absent), ("present", e.pair_present), ("index", e.pair_index)):
            ref = float(mn[f"image {q}: pair {key}"])
            assert abs(float(np.asarray(arr)[L, R]) - ref) < 1e-9, (q, key, ref)
    fig = shapcub.compare_cards([c, y], ("left cat", "right cat"), labels=["'How many cats?'", "'Is there a cat?'"],
                                width=TEXT_W, compact=True, title=False, notes=False, theme="light")
    fig.set_dpi(72)
    if not hasattr(fig.canvas, "get_renderer"):
        FigureCanvasAgg(fig)
    r = fig.canvas.get_renderer()
    fig.draw(r)
    # The library places each row's formula ("= both - only left cat - ...") right after that row's header,
    # so the four formulas start at slightly different x. Align them on one left edge (the rightmost start).
    eqs = [t for t in fig.findobj(Text) if t.get_visible() and t.get_text().lstrip().startswith("= both")]
    assert len(eqs) == 4, [t.get_text() for t in eqs]
    assert all(t.get_ha() == "left" for t in eqs), [t.get_ha() for t in eqs]
    x_disp = max(t.get_window_extent(r).x0 for t in eqs)
    for t in eqs:
        tr = t.get_transform()
        x_now = t.get_window_extent(r).x0
        px, py = tr.transform(t.get_position())
        t.set_position(tuple(tr.inverted().transform((px + x_disp - x_now, py))))
    fig.draw(r)
    min_pt = check_layout(fig)
    W, H = (float(x) for x in fig.get_size_inches())
    assert abs(W - TEXT_W) < 1e-9, W
    texts = [t for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()]
    tb = fig.get_tightbbox(r)
    lo = min([tb.y0] + [t.get_window_extent(r).y0 / 72 for t in texts])
    hi = max([tb.y1] + [t.get_window_extent(r).y1 / 72 for t in texts])
    y0, y1 = max(0.0, lo - 0.04), min(H, hi + 0.04)
    out = os.path.join(HERE, "fig_card_image.pdf")
    import matplotlib
    with matplotlib.rc_context({"pdf.fonttype": 42}):
        fig.savefig(out)
        preview_png(fig, "fig_card_image_canvas")
    crop_scale_pdf(out, y0 * 72, y1 * 72, 1.0)
    fonts = pdf_fonts(out)
    assert fonts and all(fonts.values()), fonts
    w, h = pdf_size_in(out)
    from PIL import Image
    im = Image.open(os.path.join(HERE, "preview", "fig_card_image_canvas.png"))
    px = im.size[0] / W
    im.crop((0, int((H - y1) * px), im.size[0], int((H - y0) * px))).save(os.path.join(HERE, "preview",
                                                                                      "fig_card_image.png"))
    os.remove(os.path.join(HERE, "preview", "fig_card_image_canvas.png"))
    print(f"wrote fig_card_image.pdf: {w:.2f} x {h:.2f} in; smallest text {min_pt:.1f} pt; fonts embedded: {len(fonts)}")
    for q, e in (("How many cats?", c), ("Is there a cat?", y)):
        print(f"  {q}: absent {float(e.pair_absent[L, R]):+.2f}, present {float(e.pair_present[L, R]):+.2f}, "
              f"index {float(e.pair_index[L, R]):+.2f}")


if __name__ == "__main__":
    main()
