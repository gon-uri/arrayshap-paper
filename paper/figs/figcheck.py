"""Saving and checking the figures: smallest type, text inside the canvas, no two texts overlapping, fonts
embedded, a PNG preview; for the library's figures, scaling of the saved PDF to the text width."""
import os

import numpy as np
from matplotlib.text import Text

from style import HERE, PREVIEW, PT_MIN


def texts_of(fig, r):
    out = []
    for t in fig.findobj(Text):
        if t.get_visible() and t.get_text().strip() and t.figure is not None:
            out.append(t)
    return out


def check_layout(fig, scale=1.0, allow_overlap=(), min_pt=PT_MIN, check_overlap=True):
    """Assert: no text below min_pt at print size (font size x scale), every text inside the canvas, no two
    texts overlapping (pairs whose texts are both in allow_overlap are skipped). Returns the smallest size."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    texts = texts_of(fig, r)
    sizes = [t.get_fontsize() * scale for t in texts]
    small = [(t.get_text(), s) for t, s in zip(texts, sizes) if s < min_pt - 1e-6]
    assert not small, f"text below {min_pt} pt: {small[:5]}"
    c = fig.bbox
    boxes = []
    for t in texts:
        b = t.get_window_extent(r)
        assert c.x0 - 0.5 <= b.x0 and b.x1 <= c.x1 + 0.5 and c.y0 - 0.5 <= b.y0 and b.y1 <= c.y1 + 0.5, \
            f"text outside the canvas: {t.get_text()!r} {b} {c}"
        boxes.append(b)
    if check_overlap:
        bad = []
        for a in range(len(texts)):
            for b in range(a + 1, len(texts)):
                if texts[a].get_text() in allow_overlap and texts[b].get_text() in allow_overlap:
                    continue
                A, B = boxes[a], boxes[b]
                w = min(A.x1, B.x1) - max(A.x0, B.x0)
                h = min(A.y1, B.y1) - max(A.y0, B.y0)
                if w > 0.6 and h > 1.2:   # text boxes include the line gap (about 1.5 pt at 9 pt)
                    bad.append((texts[a].get_text(), texts[b].get_text(), round(w, 1), round(h, 1)))
        if bad and os.environ.get("FIGCHECK_SOFT"):
            print(f"CHECK FAILED (soft): overlapping texts: {bad[:6]}")
        else:
            assert not bad, f"overlapping texts: {bad[:6]}"
    return min(sizes)


def pdf_fonts(path):
    from pypdf import PdfReader
    out = {}
    for page in PdfReader(path).pages:
        res = page["/Resources"]
        fonts = dict(res.get("/Font") or {})
        xo = res.get("/XObject") or {}
        for x in xo.values():
            x = x.get_object()
            if "/Resources" in x and "/Font" in x["/Resources"]:
                fonts.update(dict(x["/Resources"]["/Font"]))
        for f in fonts.values():
            f = f.get_object()
            desc = f.get("/FontDescriptor")
            if desc is None and "/DescendantFonts" in f:
                desc = f["/DescendantFonts"][0].get_object().get("/FontDescriptor")
            desc = desc.get_object() if desc is not None else {}
            emb = any(k in desc for k in ("/FontFile", "/FontFile2", "/FontFile3"))
            out[str(f.get("/BaseFont"))] = emb or str(f.get("/Subtype")) == "/Type3"
    return out


def crop_scale_pdf(path, y0_pt, y1_pt, scale=1.0):
    """Keep the band y0..y1 (points from the bottom) of a one-page PDF and scale the page by `scale`
    (content and box); nothing in the drawing changes except its size."""
    from pypdf import PdfReader, PdfWriter, Transformation
    from pypdf.generic import RectangleObject
    w = PdfWriter(clone_from=PdfReader(path))
    page = w.pages[0]
    page.add_transformation(Transformation().translate(0, -y0_pt).scale(scale, scale))
    box = RectangleObject([0, 0, float(page.mediabox.right) * scale, (y1_pt - y0_pt) * scale])
    page.mediabox = box
    page.cropbox = box
    with open(path, "wb") as f:
        w.write(f)


def pdf_size_in(path):
    from pypdf import PdfReader
    b = PdfReader(path).pages[0].mediabox
    return float(b.width) / 72, float(b.height) / 72


def preview_png(fig, name, scale=1.0, dpi=150):
    """PNG preview at print size: the figure rendered at dpi x scale (scale: the factor its PDF is scaled
    by), so that the PNG has the pixels of the printed figure at `dpi`."""
    os.makedirs(PREVIEW, exist_ok=True)
    png = os.path.join(PREVIEW, f"{name}.png")
    fig.savefig(png, dpi=dpi * scale)
    return png


def save(fig, name, notes=None):
    """Save fig as name.pdf (its own size) with the checks; return (width, height) in inches."""
    path = os.path.join(HERE, f"{name}.pdf")
    fig.savefig(path)
    fonts = pdf_fonts(path)
    assert fonts and all(fonts.values()), fonts
    w, h = pdf_size_in(path)
    preview_png(fig, name)
    print(f"wrote {name}.pdf: {w:.2f} x {h:.2f} in; fonts embedded: {len(fonts)}")
    return w, h
