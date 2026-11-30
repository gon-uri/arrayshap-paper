"""Figure N4.1 of the additional notes and every number of the image and text examples that the article,
the online appendix and the additional notes quote (media_numbers.txt). No model call: everything is read from saved
explanations and tables.

Inputs: the text example under results/text_example/ (expl_main.shapcub.npz, included; the variants
expl_<variant>.shapcub.npz, verification/, main.json and hub_Qwen_Qwen3.5-4B.json, not included), the text
example on SmolLM3-3B (examples/showcase_text/expl.npz) and the image example under examples/showcase_image/
(saved explanations, tables and output of the example script; not included, as they hold the photographs).
This script therefore does not run from this repository; its outputs are provided: media_numbers.txt here,
and Figure N4.1 in the additional notes.

    .venv/bin/python paper/common/fig_media.py      (shapcub 0.2.0)

Writes, next to this file:
  fig_media_text.pdf    the library's composite of the text example: t.plot(triples=True, **PAPER)
  fig_media_image.pdf   shapcub.compare_cards([count, yes], ("left cat", "right cat"), **PAPER)
  fig_media_triple.pdf  t.plot.triple("sister", "employers", "cities", context=0, **PAPER)  (Figure N4.1)
  media_numbers.txt     one "key: value" per line (full precision; the text rounds)

PAPER = dict(width=6.5, compact=True, title=False, notes=False, theme="light"). Each PDF is the library's
canvas with only the white space above and below the drawing cut (page box).
"""
from __future__ import annotations

import csv
import itertools
import json
import math
import os
import sys
import warnings

import numpy as np
import matplotlib

matplotlib.use("Agg")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)
import shapcub  # noqa: E402

EX = os.path.join(ROOT, "examples")
TXT = os.path.join(ROOT, "results", "text_example")
IMG = os.path.join(EX, "showcase_image")
IMG2 = os.path.join(IMG, "v2_qwen3.5-4b")
PAPER = dict(width=6.5, compact=True, title=False, notes=False, theme="light")
OUT: list[str] = []
warnings.simplefilter("ignore")


def put(key: str, value) -> None:
    if isinstance(value, (float, np.floating)):
        value = float(value)
        value = repr(round(value, 12))
    OUT.append(f"{key}: {value}")


# ------------------------------------------------------------------ figures
def _crop_pdf(path, y0_pt, y1_pt):
    """Keep the band y0..y1 (points from the bottom) of a one-page PDF; nothing in the drawing changes."""
    from pypdf import PdfReader, PdfWriter, Transformation
    from pypdf.generic import RectangleObject
    w = PdfWriter(clone_from=PdfReader(path))
    page = w.pages[0]
    page.add_transformation(Transformation().translate(0, -y0_pt))
    box = RectangleObject([0, 0, float(page.mediabox.right), y1_pt - y0_pt])
    page.mediabox = box
    page.cropbox = box
    with open(path, "wb") as f:
        w.write(f)


def save(fig, name: str) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.text import Text
    if not hasattr(fig.canvas, "get_renderer"):
        FigureCanvasAgg(fig)
    r = fig.canvas.get_renderer()
    W, H = fig.get_size_inches()
    assert abs(W - 6.5) < 1e-9, W
    texts = [t for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()]
    min_pt = min(t.get_fontsize() for t in texts)
    tb = fig.get_tightbbox(r)
    dpi = fig.dpi
    lo = min([tb.y0] + [t.get_window_extent(r).y0 / dpi for t in texts])
    hi = max([tb.y1] + [t.get_window_extent(r).y1 / dpi for t in texts])
    y0, y1 = max(0.0, lo - 0.04), min(H, hi + 0.04)
    out = os.path.join(HERE, f"{name}.pdf")
    with matplotlib.rc_context({"pdf.fonttype": 42}):
        fig.savefig(out)
    _crop_pdf(out, y0 * 72, y1 * 72)
    put(f"figure {name}: width in", round(float(W), 3))
    put(f"figure {name}: drawn height in", round(float(y1 - y0), 3))
    put(f"figure {name}: smallest text pt", round(float(min_pt), 2))


# ------------------------------------------------------------------ helpers on a stored table
def table(expl):
    """{coalition bitmask: output} from the explanation's stored coalitions."""
    C = np.asarray(expl._coalitions, dtype=bool)
    v = np.asarray(expl._raw_table, dtype=float)
    masks = C.astype(np.int64) @ (np.int64(1) << np.arange(C.shape[1], dtype=np.int64))
    return dict(zip(masks.tolist(), v.tolist()))


def rank_of(value_abs: float, others_abs) -> int:
    return 1 + int(sum(1 for o in others_abs if o > value_abs + 1e-12))


def triple_rank(expl, idx):
    """(rank of the triple among all triples by |index|, largest |index| of another triple)."""
    df = expl.interactions(order=3, top=math.comb(len(expl.feature_names), 3))
    key = tuple(sorted(idx))
    vals = {tuple(p): float(i) for p, i in zip(df["players"], df["index"])}
    me = abs(vals[key])
    others = [abs(v) for k, v in vals.items() if k != key]
    return rank_of(me, others), max(others), len(vals)


def pair_rank(expl, i, j):
    P = np.abs(np.asarray(expl.pair_index))
    n = P.shape[0]
    others = [P[a, b] for a, b in itertools.combinations(range(n), 2) if {a, b} != {i, j}]
    return rank_of(P[i, j], others), max(others), n * (n - 1) // 2


def table_game(d: dict, f=lambda x: x):
    def game(C):
        C = np.asarray(C, dtype=bool)
        m = C.astype(np.int64) @ (np.int64(1) << np.arange(C.shape[1], dtype=np.int64))
        return np.array([f(d[int(k)]) for k in m])
    return game


def sigmoid(z):
    return 1.0 / (1.0 + math.exp(-z))


# ================================================================== text example
t = shapcub.load(os.path.join(TXT, "expl_main.shapcub.npz"))
names = list(t.feature_names)
ix = {n: k for k, n in enumerate(names)}
S, E, Cc = ix["sister"], ix["employers"], ix["cities"]
put("text players", ", ".join(names))
put("text n players", len(names))
put("text coalitions evaluated", int(t.n_evaluations))
put("text model calls", int(t.n_model_calls))
put("text method", t.method)
put("text verdict", t.verdict.headline)
put("text prediction (full text, log-odds)", float(t.prediction))
put("text reference (empty text, log-odds)", float(t.baseline))
for n_, v in zip(names, t.values):
    put(f"text value {n_}", float(v))
put("text efficiency gap", float(t.efficiency_gap))
for n_, v in zip(names, t.full_context):
    put(f"text full context {n_}", float(v))
vals = np.asarray(t.values)
distract = [k for k in range(len(names)) if k not in (S, E, Cc)]
put("text value rank of sister (by value, of 8)", 1 + int(np.sum(vals > vals[S])))
put("text distractors with a value above sister", ", ".join(names[k] for k in distract if vals[k] > vals[S]))
tr = t.triple("sister", "employers", "cities")
put("text triple absent", tr.absent)
put("text triple present", tr.present)
put("text triple index", tr.index)
put("text triple guarantees", json.dumps(tr.guarantees))
rk, nxt, ntr = triple_rank(t, (S, E, Cc))
put("text triple rank (by |index|)", rk)
put("text triple next largest |index|", nxt)
put("text number of triples", ntr)
put("text triple index / next largest", tr.index / nxt)
labels = ["none", "sister", "employers", "cities", "sister + employers", "sister + cities",
          "employers + cities", "sister + employers + cities"]
order = [(), (S,), (E,), (Cc,), (S, E), (S, Cc), (E, Cc), (S, E, Cc)]
dt = table(t)
full = (1 << len(names)) - 1
grp = (1 << S) | (1 << E) | (1 << Cc)
for lab, sub in zip(labels, order):
    m = sum(1 << p for p in sub)
    put(f"text cell others absent: {lab}", dt[m])
    put(f"text cell others present: {lab}", dt[(full & ~grp) | m])
for a, b in ((S, E), (E, Cc), (S, Cc)):
    nm = f"{names[a]} x {names[b]}"
    put(f"text pair {nm} absent", float(t.pair_absent[a, b]))
    put(f"text pair {nm} present", float(t.pair_present[a, b]))
    put(f"text pair {nm} index", float(t.pair_index[a, b]))
    put(f"text pair {nm} rank (of 28, by |index|)", pair_rank(t, a, b)[0])
put("text pairs drawn in the figure", 8)
put("text pairs not drawn (summed)", 28 - 8)
# probability scale p = sigmoid(log-odds) = p(A) / (p(A) + p(B)), from the stored table, no model call
tp = shapcub.explain_game(table_game(dt, sigmoid), len(names), feature_names=names)
put("text probability prediction", float(tp.prediction))
put("text probability reference", float(tp.baseline))
trp = tp.triple(S, E, Cc)
put("text probability triple absent", trp.absent)
put("text probability triple present", trp.present)
put("text probability triple index", trp.index)
rkp, nxtp, _ = triple_rank(tp, (S, E, Cc))
put("text probability triple rank", rkp)
put("text probability triple next largest |index|", nxtp)
for n_, v in zip(names, tp.values):
    put(f"text probability value {n_}", float(v))
# the empty text rendered without the space after "Notes:"
vt = np.load(os.path.join(TXT, "verification", "table_main.npz"))
Cv, vv = np.asarray(vt["C"], dtype=bool), np.asarray(vt["v"], dtype=float)
dv = dict(zip((Cv.astype(np.int64) @ (np.int64(1) << np.arange(8, dtype=np.int64))).tolist(), vv.tolist()))
alt = dict(dt)
alt[0] = dv[0]
ta = shapcub.explain_game(table_game(alt), len(names), feature_names=names)
tra = ta.triple(S, E, Cc)
put("text empty text, other rendering (no space after 'Notes:')", dv[0])
put("text other rendering: triple absent", tra.absent)
put("text other rendering: triple index", tra.index)
put("text other rendering: triple rank", triple_rank(ta, (S, E, Cc))[0])
put("text other rendering: next largest |index|", triple_rank(ta, (S, E, Cc))[1])
put("text other rendering: largest change of a value",
    float(np.max(np.abs(np.asarray(ta.values) - np.asarray(t.values)))))
others = [k for k in range(256) if k != 0]
put("text other rendering: largest difference on the other 255 coalitions",
    max(abs(dv[k] - dt[k]) for k in others))
# chain test (independent code; flips.json): links 1 = sister, 3 = employers, 6 = cities
fl = json.load(open(os.path.join(TXT, "verification", "flips.json")))
for k, lab in (("1", "sister"), ("3", "employers"), ("6", "cities"), ("1+3", "sister + employers"),
               ("1+6", "sister + cities"), ("3+6", "employers + cities"), ("1+3+6", "all three")):
    put(f"text flip {lab}: full text", fl[k]["full"])
    put(f"text flip {lab}: facts only", fl[k]["facts_only"])
fulls = [fl[k]["full"] for k in ("1", "3", "6", "1+3", "1+6", "3+6", "1+3+6")]
expect = [-1, -1, -1, +1, +1, +1, -1]                  # an odd number of flips points to Celdrin
put("text flips with the expected sign, full text (of 8 incl. none)",
    1 + sum(1 for f, s in zip(fulls, expect) if f * s > 0))
put("text flips with the expected sign, facts only (of 8 incl. none)",
    (fl["none"]["facts_only"] > 0) + sum(1 for k, s in zip(("1", "3", "6", "1+3", "1+6", "3+6", "1+3+6"), expect)
                                         if fl[k]["facts_only"] * s > 0))


def triple_from_rows(rows):
    """absent and present of the three facts from 16 rows {ctx, sub, v} (independent runs)."""
    out = {}
    for ctx in (0, 1):
        tot = 0.0
        for r in rows:
            if r["ctx"] == ctx:
                tot += (-1) ** (3 - sum(r["sub"])) * r["v"]
        out[ctx] = tot
    return out[0], out[1]


for nm in ("filler", "reword"):
    rows = json.load(open(os.path.join(TXT, "verification", f"triple_{nm}.json")))
    a_, p_ = triple_from_rows(rows)
    put(f"text {nm}: triple absent", a_)
    put(f"text {nm}: triple present", p_)
    full_rows = [r["v"] for r in rows if r["ctx"] == 1 and sum(r["sub"]) == 3]
    put(f"text {nm}: full text", full_rows[0])

# variants: the same design rerun (all 256 coalitions each)
VARIANTS = ("main", "rename1", "rename2", "rename3", "reorder", "placeholder", "swap_options")
held = {"rank1": 0, "prob_rank1": 0, "pairs_present_larger": 0, "pairs": 0}
idx_all, nxt_all = [], []
for var in VARIANTS + ("oneword",):
    e = shapcub.load(os.path.join(TXT, f"expl_{var}.shapcub.npz"))
    nm = list(e.feature_names)
    s_, e_, c_ = nm.index("sister"), nm.index("employers"), nm.index("cities")
    trv = e.triple(s_, e_, c_)
    r_, n_, _ = triple_rank(e, (s_, e_, c_))
    d_ = table(e)
    ep = shapcub.explain_game(table_game(d_, sigmoid), len(nm), feature_names=nm)
    rp, _, _ = triple_rank(ep, (s_, e_, c_))
    put(f"text variant {var}: full text", float(e.prediction))
    put(f"text variant {var}: reference", float(e.baseline))
    put(f"text variant {var}: values sister / employers / cities",
        " / ".join(f"{float(e.values[k]):+.4f}" for k in (s_, e_, c_)))
    dis = [k for k in range(len(nm)) if k not in (s_, e_, c_)]
    put(f"text variant {var}: largest |value| of a distractor", float(max(abs(e.values[k]) for k in dis)))
    put(f"text variant {var}: triple absent / present / index",
        f"{trv.absent:+.4f} / {trv.present:+.4f} / {trv.index:+.4f}")
    put(f"text variant {var}: triple rank / next largest |index|", f"{r_} / {n_:.4f}")
    put(f"text variant {var}: probability-scale triple index / rank", f"{ep.triple(s_, e_, c_).index:+.4f} / {rp}")
    if var == "oneword":
        continue
    idx_all.append(trv.index)
    nxt_all.append(n_)
    held["rank1"] += r_ == 1
    held["prob_rank1"] += rp == 1
    for a, b in ((s_, e_), (e_, c_), (s_, c_)):
        held["pairs"] += 1
        held["pairs_present_larger"] += e.pair_present[a, b] > e.pair_absent[a, b]
put("text variants (design runs incl. main)", len(VARIANTS))
put("text variants: triple rank 1", held["rank1"])
put("text variants: triple index min", min(idx_all))
put("text variants: triple index max", max(idx_all))
put("text variants: next largest |index| min", min(nxt_all))
put("text variants: next largest |index| max", max(nxt_all))
put("text variants: probability-scale rank 1", held["prob_rank1"])
put("text variants: fact pairs larger with the others present", f"{held['pairs_present_larger']} of {held['pairs']}")

# figures (text)
save(t.plot(triples=True, **PAPER), "fig_media_text")
save(t.plot.triple("sister", "employers", "cities", context=0, **PAPER), "fig_media_triple")

# ================================================================== image example
y = shapcub.load(os.path.join(IMG, "expl_cats_ehrenbach_yes.shapcub.npz"))
c = shapcub.load(os.path.join(IMG, "expl_cats_ehrenbach_count.shapcub.npz"))
inames = list(y.feature_names)
L, R = inames.index("left cat"), inames.index("right cat")
assert list(c.feature_names) == inames
put("image players", ", ".join(inames))
put("image n players", len(inames))
put("image share of pixels in 'rest'", y.media.player_params["leftover_fraction"])
put("image blur sigma px", y.media.removal_params["sigma"])
put("image size (h x w)", f"{y.media.input.shape[0]} x {y.media.input.shape[1]}")
for q, e in (("yes", y), ("count", c)):
    put(f"image {q}: output", e.output_label if hasattr(e, "output_label") else e.output_name)
    put(f"image {q}: coalitions evaluated", int(e.n_evaluations))
    put(f"image {q}: model calls", int(e.n_model_calls))
    put(f"image {q}: verdict", e.verdict.headline)
    put(f"image {q}: prediction", float(e.prediction))
    put(f"image {q}: reference", float(e.baseline))
    put(f"image {q}: value left cat", float(e.values[L]))
    put(f"image {q}: value right cat", float(e.values[R]))
    put(f"image {q}: alone left cat", float(e.alone[L]))
    put(f"image {q}: alone right cat", float(e.alone[R]))
    put(f"image {q}: pair absent", float(e.pair_absent[L, R]))
    put(f"image {q}: pair present", float(e.pair_present[L, R]))
    put(f"image {q}: pair index", float(e.pair_index[L, R]))
    rk_, nx_, npairs = pair_rank(e, L, R)
    put(f"image {q}: pair rank (by |index|)", rk_)
    put(f"image {q}: next largest |pair index|", nx_)
    put(f"image {q}: number of pairs", npairs)
    d_ = table(e)
    full = (1 << len(inames)) - 1
    g = (1 << L) | (1 << R)
    for lab, m in (("neither", 0), ("only left cat", 1 << L), ("only right cat", 1 << R), ("both", g)):
        put(f"image {q}: cell others absent: {lab}", d_[m])
        put(f"image {q}: cell others present: {lab}", d_[(full & ~g) | m])
    catfree = [k for k in d_ if not (k & g)]
    put(f"image {q}: coalitions without either cat", len(catfree))
    put(f"image {q}: of these, log-odds > 0", sum(1 for k in catfree if d_[k] > 0))
    ep = shapcub.explain_game(table_game(d_, sigmoid), len(inames), feature_names=inames)
    put(f"image {q}: probability prediction", float(ep.prediction))
    put(f"image {q}: probability reference", float(ep.baseline))
    put(f"image {q}: probability pair absent", float(ep.pair_absent[L, R]))
    put(f"image {q}: probability pair present", float(ep.pair_present[L, R]))
    put(f"image {q}: probability pair index", float(ep.pair_index[L, R]))
    put(f"image {q}: probability pair rank", pair_rank(ep, L, R)[0])
    put(f"image {q}: probability value left cat", float(ep.values[L]))
    put(f"image {q}: probability value right cat", float(ep.values[R]))
dc = table(c)
full = (1 << len(inames)) - 1
g = (1 << L) | (1 << R)
put("image count: effect of the right cat, others present, left cat blurred",
    dc[(full & ~g) | (1 << R)] - dc[full & ~g])
put("image count: effect of the right cat, others present, left cat shown", dc[full] - dc[(full & ~g) | (1 << L)])
put("image count: effect of the right cat, others absent, left cat blurred", dc[1 << R] - dc[0])
put("image count: effect of the right cat, others absent, left cat shown", dc[g] - dc[1 << L])

# robustness of the image example (each an exact game of its own)
ROB = (("grey removal", "expl_cats_ehrenbach_{q}_grey", "left cat", "right cat"),
       ("chair photo, blur", "expl_cats_chair_{q}", "black cat", "tabby cat"),
       ("chair photo, grey", "expl_cats_chair_{q}_grey", "black cat", "tabby cat"),
       ("two dogs, blur", "expl_staffordshire_dogs_{q}", "dark dog", "white dog"))
for lab, stem, a, b in ROB:
    for q in ("yes", "count"):
        e = shapcub.load(os.path.join(IMG, stem.format(q=q) + ".shapcub.npz"))
        nm = list(e.feature_names)
        i_, j_ = nm.index(a), nm.index(b)
        rk_, _, npairs = pair_rank(e, i_, j_)
        put(f"image robustness {lab}, {q}: n players / coalitions", f"{len(nm)} / {e.n_evaluations}")
        put(f"image robustness {lab}, {q}: pair absent / present / index",
            f"{e.pair_absent[i_, j_]:+.4f} / {e.pair_present[i_, j_]:+.4f} / {e.pair_index[i_, j_]:+.4f}")
        put(f"image robustness {lab}, {q}: pair rank of", f"{rk_} of {npairs}")

# the image games with Qwen3.5-4B (same photo, players, questions, removal; folder v2_qwen3.5-4b/)
for run, a, b in (("main_blur_count", "left cat", "right cat"), ("main_blur_yes", "left cat", "right cat"),
                  ("main_grey_count", "left cat", "right cat"), ("main_grey_yes", "left cat", "right cat"),
                  ("chair_blur_count", "black cat", "tabby cat"), ("chair_blur_yes", "black cat", "tabby cat"),
                  ("main_blur_yesany", "left cat", "right cat"), ("main_grey_yesany", "left cat", "right cat"),
                  ("chair_blur_yesany", "black cat", "tabby cat")):
    e = shapcub.load(os.path.join(IMG2, f"expl_{run}.shapcub.npz"))
    nm = list(e.feature_names)
    i_, j_ = nm.index(a), nm.index(b)
    rk_, nx_, npairs = pair_rank(e, i_, j_)
    put(f"image qwen {run}: output", e.output_name)
    put(f"image qwen {run}: prediction / reference", f"{e.prediction:+.4f} / {e.baseline:+.4f}")
    put(f"image qwen {run}: pair absent / present / index",
        f"{e.pair_absent[i_, j_]:+.4f} / {e.pair_present[i_, j_]:+.4f} / {e.pair_index[i_, j_]:+.4f}")
    put(f"image qwen {run}: pair rank of / next largest", f"{rk_} of {npairs} / {nx_:.4f}")
    d_ = table(e)
    gg = (1 << i_) | (1 << j_)
    ff = (1 << len(nm)) - 1
    put(f"image qwen {run}: cells others present (neither, only {a}, only {b}, both)",
        ", ".join(f"{d_[(ff & ~gg) | m]:+.4f}" for m in (0, 1 << i_, 1 << j_, gg)))
# greedy first answer token recorded for every coalition of the count question, main photo, blur
with open(os.path.join(IMG2, "table_main_blur_count.csv")) as f:
    rows = list(csv.DictReader(f))
catfree = [r for r in rows if r["left_cat"] == "0" and r["right_cat"] == "0"]
put("image qwen main_blur_count: coalitions without either cat", len(catfree))
put("image qwen main_blur_count: of these, greedy first token '2'", sum(1 for r in catfree if r["greedy_first_token"].strip() == "2"))
put("image qwen main_blur_count: of these, log-odds > 0", sum(1 for r in catfree if float(r["log_odds"]) > 0))

# figure (image)
save(shapcub.compare_cards([c, y], ("left cat", "right cat"),
                           labels=["'How many cats?'", "'Is there a cat?'"], **PAPER), "fig_media_image")

# ------------------------------------------------------------------ further media figures
# text: the sister x employers interaction with only the cities sentence added (distractors deleted)
ab = lambda *ps: sum(1 << q for q in ps)  # noqa: E731
full_t = (1 << len(names)) - 1
put("text pair sister x employers, only cities present", dt[ab(S, E, Cc)] - dt[ab(S, Cc)] - dt[ab(E, Cc)] + dt[ab(Cc)])
put("text full text without the sister sentence", dt[full_t & ~(1 << S)])
for var in VARIANTS:
    e = shapcub.load(os.path.join(TXT, f"expl_{var}.shapcub.npz"))
    nm = list(e.feature_names)
    s_ = nm.index("sister")
    dis = [k for k in range(len(nm)) if nm[k] not in ("sister", "employers", "cities")]
    put(f"text variant {var}: sister above every distractor", bool(all(e.values[s_] > e.values[k] for k in dis)))
    d_ = table(e)
    put(f"text variant {var}: full text without the sister sentence", d_[((1 << len(nm)) - 1) & ~(1 << s_)])
# text: the full text scored again on its own (main.json) against the explanation's prediction
mj = json.load(open(os.path.join(TXT, "main.json")))
put("text full text scored alone minus prediction", mj["full_alone"] - mj["prediction"])
# text: the same design on SmolLM3-3B (examples/showcase_text/expl.npz)
sm = shapcub.load(os.path.join(EX, "showcase_text", "expl.npz"))
nm = list(sm.feature_names)
s_, e_, c_ = nm.index("sister"), nm.index("employers"), nm.index("cities")
put("SmolLM3-3B: value sister", float(sm.values[s_]))
put("SmolLM3-3B: largest |value| of a distractor",
    float(max(abs(sm.values[k]) for k in range(len(nm)) if k not in (s_, e_, c_))))
put("SmolLM3-3B: triple index", sm.triple(s_, e_, c_).index)
put("SmolLM3-3B: triple rank / next", "%d / %.4f" % triple_rank(sm, (s_, e_, c_))[:2])
dsm = table(sm)
smp = shapcub.explain_game(table_game(dsm, sigmoid), len(nm), feature_names=nm)
put("SmolLM3-3B: probability-scale triple index", smp.triple(s_, e_, c_).index)
put("SmolLM3-3B: probability-scale triple rank", triple_rank(smp, (s_, e_, c_))[0])
put("SmolLM3-3B: full text, log-odds", float(sm.prediction))
put("SmolLM3-3B: full text, probability", sigmoid(float(sm.prediction)))
# image: grey removal, coalitions without either cat
for q in ("yes", "count"):
    e = shapcub.load(os.path.join(IMG, f"expl_cats_ehrenbach_{q}_grey.shapcub.npz"))
    d_ = table(e)
    nm = list(e.feature_names)
    gg = (1 << nm.index("left cat")) | (1 << nm.index("right cat"))
    ff = (1 << len(nm)) - 1
    cf = [k for k in d_ if not (k & gg)]
    put(f"image grey {q}: coalitions without either cat, log-odds > 0", f"{sum(d_[k] > 0 for k in cf)} of {len(cf)}")
    put(f"image grey {q}: both cats grey, other players present", d_[ff & ~gg])
# image: the full image scored again on its own (output.txt, written by the example script)
k_ = 0
for ln in open(os.path.join(IMG, "output.txt")):
    if ln.startswith("check: full image scored alone"):
        k_ += 1
        put(f"image full image scored alone, check {k_}: difference", ln.strip().split()[-1])
# image qwen: greedy first answer token of the presence question without either cat
with open(os.path.join(IMG2, "table_main_blur_yes.csv")) as f:
    rows = list(csv.DictReader(f))
cf = [r for r in rows if r["left_cat"] == "0" and r["right_cat"] == "0"]
put("image qwen main_blur_yes: of the cat-free coalitions, greedy first token yes (any case)",
    sum(1 for r in cf if r["greedy_first_token"].strip().lower() == "yes"))
for fn in ("table_main_blur_yes.csv", "table_main_blur_count.csv"):
    with open(os.path.join(IMG2, fn)) as f:
        rows = list(csv.DictReader(f))
    bg = [r for r in rows if r["left_cat"] == "0" and r["right_cat"] == "0"
          and all(r[k] == "1" for k in r if k not in ("left_cat", "right_cat", "log_odds", "greedy_first_token"))]
    put(f"image qwen {fn}: both cats blurred, others present: greedy first token", repr(bg[0]["greedy_first_token"]))
# image: the hybrid run with 12 SLIC players (saved; not all coalitions)
for q in ("yes", "count"):
    e = shapcub.load(os.path.join(IMG, f"expl_cats_ehrenbach_{q}_slic12_hybrid.shapcub.npz"))
    put(f"image SLIC-12 hybrid {q}: method / coalitions", f"{e.method} / {e.n_evaluations}")
    put(f"image SLIC-12 hybrid {q}: verdict", e.verdict.headline)

# hub metadata of Qwen3.5-4B (the model of the text example)
hub = json.load(open(os.path.join(TXT, "hub_Qwen_Qwen3.5-4B.json")))
put("hub Qwen/Qwen3.5-4B: created", hub["created"])
put("hub Qwen/Qwen3.5-4B: license", hub["license"])
put("hub Qwen/Qwen3.5-4B: parameters in the safetensors", hub["total"])
put("shapcub version", shapcub.__version__)

with open(os.path.join(HERE, "media_numbers.txt"), "w") as f:
    f.write("# written by paper/common/fig_media.py from the saved explanations of the image and text examples (no model call)\n")
    f.write("\n".join(OUT) + "\n")
print("\n".join(OUT))
