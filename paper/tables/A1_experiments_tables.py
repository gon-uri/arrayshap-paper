"""Two generated tables of the experiments: the table with one row per setting, in Appendix B of the
article, "Experimental Protocol and Results for Every Setting", and the
table of outcome counts of the rules at their own budgets, in Part 3 of the additional notes (Section oa3:stored). No model call; no number is computed by hand.

Writes:
  A1_persetting.tex           (next to this script) Table tab:persetting: the headline table
                              (tab:headline, 06_headline.tex) with one row per setting, 34 rows
                              in its eight blocks and in its order
  ../online/tables/oa3_rules.tex
                              Table oa3:tab:rules: outcomes (better / not distinguished / worse) of each
                              rule at its own budget against the best baseline, by group of settings
  A1_experiments_tables.txt   (next to this script) every printed row with its source, and the checks
                              below

Every estimator is scored after the shift and the best baseline is re-selected among the shifted
baselines (convention "P" of the result files), as in the headline table.

Sources (paths from the project root):
  tree and black-box benchmarks, 26 settings outside the hybrid's class
      experiments/rev/R_shift/paper_numbers/figs/data/paired_e2_P.csv, paired_e3_P.csv
      (rows with is_best: a rule against the best baseline at the rule's own budget; rows with
      baseline == "ffd_rd (own budget)" are not used: FFD-RD's column comes from the file below)
  the four tree settings with 79 and 101 features, all 12 baselines
      experiments/rev/D_baselines_large/results_shift/p1_best.csv (convention P, pool "against the rev
      pool"): same medians as the paired table, whose rows have 9 baselines there; its intervals are
      those of Part 3 of the additional notes (the table of all baselines at 79 and 101 features) and of the cells
      of Figure fig:regime
  large black-box benchmark, 6 settings
      experiments/rev/C_kernel_large/results_shift/headline_shift.csv (columns P_*) and
      secondary_shift.csv (kind "hybrid vs FFD-RD")
  text and image classifiers, one setting each (all 60 sentences and 90 photographs)
      experiments/rev/Y_fresh_media/results/analysis/pooled_P/primary.csv and rule_vs_rule.csv
      (comparator ffd_rd); same format as experiments/rev/F_media/results_shift/f1_P/
  FFD-RD at its own budget, 26 settings
      experiments/rev/E_ffd_adaptive/results_shift/table_outside.csv (hyb_vs_ffd_P), the column
      "hybrid over Alg. 1" of the table on FFD-RD's correction in Part 3 of the additional notes

Rounding. The table prints every ratio with the digits that
Part 3 of the additional notes prints for it (the ratio, its interval ends, the ratio with one seed and FFD-RD's ratio follow the functions
ratio, sig2 and f of online/tables/oa3_tables.py and oa3_tables_b.py, copied here so that this script
needs no package (below 10 one decimal, from 10 on the unit, from 1,000 on two figures, from 1e5 on
m.m x 10^e). In the one setting where the hybrid is exact on the median explanation the three
ratios are lower bounds: their cells show ">= 10^9", as the headline table and Figure fig:regime
do, and the note under the table gives the bounds with their digits (1.9e9 with its interval, 1.9e9
with one seed, 3.8e9 for FFD-RD), where they do not widen three columns. The headline table and
Figure fig:regime round one more ratio (rule of tables/06_headline_numbers.py, imported: two
figures, three from 100 on where the 95% interval spans at most a factor of three): 416 reads 420
there; the note says so, and checks 2 and 3 compare the headline form of each ratio (kept beside the
printed one) with those two floats. Relative errors in % with two significant digits.

Checks (the script stops if one fails; each is recorded in A1_experiments_tables.txt):
  1. every row agrees with the per-setting record of 06_headline_numbers.py (best baseline, outcome,
     share, ratio, the hybrid's error);
  2. the ranges of every block, built from the cells this table prints, are the cells of the
     headline table as printed in 06_headline.tex;
  3. every ratio is the text of its cell in Figure fig:regime (figs/fig_accuracy_cells.csv);
  4. the counts of Table oa3:tab:rules reproduce the counts quoted in the further comparisons of
     Appendix B (section appx:exp-further) and in Part 3 of the additional notes (H(1,1): 22, 9 and 1
     of 32 tree settings; H(2,2): 4, 14 and 8 of 26; the Simpson rule: 10 and 12; H(3,2): 8, and a
     higher median error than the best baseline in 6 of 8; FFD-RD: 12, 1 and 1 of 14);
  5. the ranges quoted for FFD-RD in Appendix B (section appx:exp-further) (3.1 to 85 with 12 to 16
     features; 16 to over 800
     with 30 to 101).

Run from the project root:  python3 paper/tables/A1_experiments_tables.py
"""
import csv
import importlib.util
import math
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
REV = os.path.join("experiments", "rev")
P_E2 = os.path.join(REV, "R_shift", "paper_numbers", "figs", "data", "paired_e2_P.csv")
P_E3 = os.path.join(REV, "R_shift", "paper_numbers", "figs", "data", "paired_e3_P.csv")
D_BEST = os.path.join(REV, "D_baselines_large", "results_shift", "p1_best.csv")
C_HEAD = os.path.join(REV, "C_kernel_large", "results_shift", "headline_shift.csv")
C_SEC = os.path.join(REV, "C_kernel_large", "results_shift", "secondary_shift.csv")
F_PRIM = os.path.join(REV, "Y_fresh_media", "results", "analysis", "pooled_P", "primary.csv")
F_RULE = os.path.join(REV, "Y_fresh_media", "results", "analysis", "pooled_P", "rule_vs_rule.csv")
E_OUT = os.path.join(REV, "E_ffd_adaptive", "results_shift", "table_outside.csv")
CELLS = os.path.join("paper", "figs", "fig_accuracy_cells.csv")
HEADLINE_TEX = os.path.join(HERE, "06_headline.tex")
EXACT = 1e-16
HEADER = ("% generated by tables/A1_experiments_tables.py from the result files, every estimator after "
          "the shift; do not edit by hand\n")

_spec = importlib.util.spec_from_file_location("headline", os.path.join(HERE, "06_headline_numbers.py"))
H = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(H)          # ROWS (the eight blocks), load(), ratio_text(), rel_text(), sig()

MODEL = {"xgb6": "depth 6", "rf": "forest", "svm": "SVM", "mlp": "network", "knn": "kNN",
         "block_mlp": "block net."}
MODEL_ORDER = {m: i for i, m in enumerate(["xgb6", "rf", "svm", "mlp", "knn", "block_mlp", "-"])}
DATA = {"bike_sharing": "bike sharing", "forest_fires": "forest fires", "adult_census": "Adult census",
        "real_estate": "real estate", "breast_cancer": "breast cancer", "nhanesi": "NHANES\\,I",
        "communities_and_crime": "communities", "f1_text": "IMDb", "f1_image": "Imagenette"}
BASE = {"kADDSHAP-3": "kADD-SHAP-3", "OddSHAP-eta5": "OddSHAP-t", "OddSHAP": "OddSHAP",
        "RegressionMSR": "RegressionMSR"}
LOG = []


def log(line=""):
    LOG.append(line)


def read(path):
    with open(os.path.join(ROOT, path), newline="") as f:
        return list(csv.DictReader(f))


# ------------------------------------------------------------------ formats of Part 3 of the additional notes
def tex_int(v):
    return f"{int(round(v)):,}".replace(",", "{,}")


def oa_ratio(lr):
    """oa3_tables.ratio: a median log10 ratio as a ratio of squared errors; from 1,000 on the same
    two digits are written out (1.3e3 -> 1{,}300), from 1e5 on in scientific notation."""
    r = 10 ** lr
    if r >= 1000:
        e = int(math.floor(math.log10(r)))
        m = float(f"{r / 10 ** e:.1f}")
        if m >= 10:
            m, e = m / 10, e + 1
        if e >= 5:
            return f"${m:.1f}\\cdot10^{{{e}}}$"     # 4.3 x 10^8, as oa3_tables.ratio prints it
        return tex_int(m * 10 ** e)
    if r >= 10:
        return f"{r:.0f}"
    return f"{r:.1f}"


def oa_sig2(x):
    """oa3_tables_b.sig2: two significant figures, thousands separated."""
    e = int(math.floor(math.log10(abs(x))))
    v = round(x, 1 - e)
    if v >= 1e5:
        e = int(math.floor(math.log10(v)))
        return f"${v / 10 ** e:.1f}\\cdot10^{{{e}}}$"
    if v >= 10:
        return tex_int(v)
    return f"{v:.{max(0, 1 - e)}f}"


def oa_f(lr):
    """oa3_tables_b.table_E.f: the ratio of FFD-RD's error to the hybrid's."""
    r = 10 ** lr
    return f"{r:.2f}" if r < 1 else (f"{r:.1f}" if r < 10 else oa_ratio(lr))


def head_ratio(s, lr=None):
    """The ratio as the headline table prints it (rule of 06_headline_numbers.ratio_text), in TeX."""
    t = H.ratio_text(dict(s, lr=s["lr"] if lr is None else lr))
    if t.startswith(">= 10^"):
        return "$\\ge10^{" + t[6:] + "}$"
    return t.replace(",", "{,}")


def rel_pct(nmse):
    return H.rel_text(nmse)          # "exact" below 1e-16, else two significant digits (in %)


def plain(tex):
    """A TeX cell as plain text, for comparisons with the headline table and the figure."""
    t = (tex.replace("{,}", ",").replace("$", "").replace("\\ge", ">= ").replace("\\cdot", "x")
         .replace("{", "").replace("}", ""))
    return re.sub(r"\s+", " ", t).strip()


# ------------------------------------------------------------------ the 34 settings
def load():
    head = H.load()                  # the records behind the headline table, by (source, data, model)
    wanted = {k for _, keys in H.ROWS for k in keys}      # the 34 settings of its eight blocks
    rec = {}
    paired = {"e2": read(P_E2), "e3": read(P_E3)}
    drev = [r for r in read(D_BEST) if r["convention"] == "P" and r["pool"] == "against the rev pool"
            and r["is_best"] == "True" and r["rule"] == "hybrid"]
    eout = {(r["bench"], r["dataset"], r["model"]): r for r in read(E_OUT)}
    for src in ("e2", "e3"):
        for r in paired[src]:
            if r["rule"] != "hybrid" or r["is_best"] != "True":
                continue
            key = (src, r["dataset"], r["model"])
            if key not in wanted:
                continue
            source = (P_E2 if src == "e2" else P_E3) + ": rule == hybrid, is_best"
            if src == "e2" and int(r["n"]) >= 79:      # all 12 baselines: the rows of item D
                d = [x for x in drev if x["dataset"] == r["dataset"] and x["model"] == r["model"]]
                assert len(d) == 1, key
                d = d[0]
                for k in ("median_log10_ratio", "rule_median_nmse", "base_median_nmse", "frac_won"):
                    assert abs(float(d[k]) - float(r[k])) <= 1e-2 * abs(float(r[k])), (key, k)
                assert d["baseline"] == r["baseline"] and d["bound"] == r["bound"], key
                r = d
                source = D_BEST + ": convention P, rev pool, rule == hybrid, is_best"
            e = eout[(src, r["dataset"], r["model"])]
            rec[key] = dict(
                kind="paired", n=int(r["n"]), model=r["model"], data=r["dataset"],
                evals=(tex_int(float(r["budget_min"])) if r["budget_min"] == r["budget_max"]
                       else f"{tex_int(float(r['budget_min']))}--{tex_int(float(r['budget_max']))}"),
                hyb=float(r["rule_median_nmse"]), base=float(r["base_median_nmse"]),
                best=r["baseline"].replace("best: ", ""), lr=float(r["median_log10_ratio"]),
                lo=float(r["ci_lo"]), hi=float(r["ci_hi"]), bound=r["bound"].strip(),
                won=float(r["frac_won"]), n_exact=int(r["n_rule_exact"]),
                ci=f"[{oa_ratio(float(r['ci_lo']))}, {oa_ratio(float(r['ci_hi']))}]",
                seed0=float(r["seed0_median_log10_ratio"]),
                ffd=oa_f(float(e["hyb_vs_ffd_P"])), ffd_lr=float(e["hyb_vs_ffd_P"]),
                ffd_cost=float(e["cost_hybrid"]) / float(e["cost_ffd"]),
                verdict=("better" if float(r["ci_lo"]) > 0 else "worse" if float(r["ci_hi"]) < 0
                         else "not distinguished"), src=source)
    csec = [r for r in read(C_SEC) if r["kind"] == "hybrid vs FFD-RD"]
    for r in read(C_HEAD):
        f = [x for x in csec if x["dataset"] == r["dataset"] and x["model"] == r["model"]]
        assert len(f) == 1
        rec[("c", r["dataset"], r["model"])] = dict(
            kind="c", n=int(r["n"]), model=r["model"], data=r["dataset"], evals=tex_int(float(r["hybrid_budget"])),
            hyb=float(r["P_hybrid_median_nmse"]), base=float(r["P_best_median_nmse"]), best=r["P_best"],
            lr=float(r["P_median_log10_ratio"]), lo=math.log10(float(r["P_ci_lo"])),
            hi=math.log10(float(r["P_ci_hi"])), bound=(r["P_bound"] or "").strip(),
            won=int(r["P_won"]) / 30.0, n_exact=0,
            ci=f"[{oa_sig2(float(r['P_ci_lo']))}, {oa_sig2(float(r['P_ci_hi']))}]",
            seed0=math.log10(float(r["P_ratio_seed0"])), seed0_txt=oa_sig2(float(r["P_ratio_seed0"])),
            ffd=oa_sig2(float(f[0]["P_ratio"])), ffd_lr=math.log10(float(f[0]["P_ratio"])), ffd_cost=None,
            verdict=r["P_verdict"],
            src=C_HEAD + ": columns P_*; FFD-RD: " + C_SEC + ", kind hybrid vs FFD-RD")
    frule = {r["family"]: r for r in read(F_RULE) if r["comparator"] == "ffd_rd"}
    for r in read(F_PRIM):
        rec[("f", r["family"], "-")] = dict(
            kind="f", n=int(r["n"]), model="-", data=r["family"], evals=tex_int(float(r["hybrid_budget"])),
            hyb=float(r["hybrid_median_nmse"]), base=float(r["best_median_nmse"]), best=r["best_baseline"],
            lr=float(r["median_log10_best_over_hybrid"]), lo=float(r["ci_lo"]), hi=float(r["ci_hi"]),
            bound=(r["bound"] or "").strip(), won=float(r["frac_won"]), n_exact=0,
            ci=f"[{oa_ratio(float(r['ci_lo']))}, {oa_ratio(float(r['ci_hi']))}]",
            seed0=None, ffd=oa_ratio(float(frule[r["family"]]["median_log10_ratio"])),
            ffd_lr=float(frule[r["family"]]["median_log10_ratio"]), ffd_cost=None, verdict=r["verdict"],
            src=F_PRIM + "; FFD-RD: " + F_RULE + ", comparator ffd_rd")
    return head, rec


def cells(s):
    """The printed cells of one setting."""
    model = {"f1_text": "text", "f1_image": "image"}.get(s["data"], MODEL.get(s["model"]))
    ratio_head = head_ratio(s)       # as the headline table and Figure fig:regime print it (checks)
    bound = s["hyb"] < EXACT         # the hybrid exact on the median explanation: lower bounds
    assert bound == bool(s["bound"]), s
    ci, ffd, note = s["ci"], s["ffd"], None
    if bound:
        # The three ratios of the row are lower bounds. Their digits (those of Part 3 of the additional notes) are
        # printed in the note under the table, where they do not widen three columns; the cells show
        # the power of ten, as the headline table and Figure fig:regime do.
        assert s["kind"] == "paired" and ratio_head.startswith("$\\ge10^{"), s
        ratio = seed0 = ratio_head
        ffd = "$\\ge10^{%d}$" % int(math.floor(s["ffd_lr"]))
        assert int(math.floor(s["seed0"])) == int(math.floor(s["lr"])), s
        note = dict(ratio=oa_ratio(s["lr"]), ci=s["ci"], seed0=oa_ratio(s["seed0"]), ffd=s["ffd"],
                    n_exact=s["n_exact"])
        ci = ""
    elif s["kind"] == "paired":      # the digits of Part 3 of the additional notes (its table of the 26 settings)
        ratio = oa_ratio(s["lr"])
        seed0 = oa_ratio(s["seed0"])
    else:                            # large black-box benchmark, text and image: the two forms agree
        ratio = ratio_head
        seed0 = "--" if s["seed0"] is None else head_ratio(s, lr=s["seed0"])
        assert plain(ratio) == plain(lsig2_or_ratio(s)), (s["data"], ratio)
    hyb = rel_pct(s["hyb"])          # "exact": exact on the median explanation (21 of 30, note)
    return dict(model=model, data=DATA[s["data"]], n=str(s["n"]), evals=s["evals"], hyb=hyb,
                best=BASE[s["best"]], base=rel_pct(s["base"]), ratio=ratio, ratio_head=ratio_head,
                ci=ci, won=f"{100 * s['won']:.0f}\\%", seed0=seed0, ffd=ffd, note=note)


def lsig2_or_ratio(s):
    """The ratio as Part 3 of the additional notes printed it for a setting outside the paired tables: two
    significant figures (oa3_tables_b.sig2) in the large black-box benchmark, oa3_tables.ratio for the
    text and image classifiers."""
    return oa_sig2(10 ** s["lr"]) if s["kind"] == "c" else oa_ratio(s["lr"])


def block_order(keys, rec):
    return sorted(keys, key=lambda k: (MODEL_ORDER[k[2]], rec[k]["n"]))


# ------------------------------------------------------------------ checks
def check_headline(head, rec, blocks):
    """Checks 1 and 2: the per-setting records and the printed ranges of the headline table."""
    tex = open(HEADLINE_TEX, encoding="utf-8").read()
    body = tex.split("\\midrule")[1].split("\\bottomrule")[0]
    printed = [[c.strip() for c in line.replace("\\\\", "").split("&")]
               for line in body.strip().split("\n") if "&" in line]
    assert len(printed) == len(blocks) == 8, len(printed)
    for (label, keys), row in zip(blocks, printed):
        cs = []
        for k in keys:
            s, h = rec[k], head[k]
            assert s["best"] == h["best"] and s["verdict"] == h["verdict"], k
            assert abs(s["lr"] - h["lr"]) < 1e-9 and abs(s["won"] - h["won"]) < 1e-12, k
            assert abs(s["hyb"] - h["hyb"]) <= 1e-2 * h["hyb"] and s["bound"] == h["bound"], k
            assert s["n"] == h["n"], k
            cs.append((s, cells(s)))
        ns = sorted(s["n"] for s, _ in cs)
        feat = (f"{ns[0]}--{ns[-1]}" if ns[0] != ns[-1] else str(ns[0]))
        better = sum(s["verdict"] == "better" for s, _ in cs)
        won = sorted(cs, key=lambda x: x[0]["won"])
        won_t = (won[0][1]["won"] if won[0][0]["won"] == won[-1][0]["won"]
                 else f"{won[0][1]['won'].rstrip('%').rstrip(chr(92))}--{won[-1][1]['won']}")
        fin = sorted([x for x in cs if not x[0]["bound"]], key=lambda x: x[0]["lr"])
        bnd = [x for x in cs if x[0]["bound"]]
        rat = (fin[0][1]["ratio_head"] if len(fin) == 1
               else f"{fin[0][1]['ratio_head']}--{fin[-1][1]['ratio_head']}")
        if bnd:
            rat += "; " + ", ".join(x[1]["ratio_head"] for x in bnd)
        inexact = sorted([x for x in cs if x[0]["hyb"] >= EXACT], key=lambda x: x[0]["hyb"])
        err = (inexact[0][1]["hyb"] if len(inexact) == 1
               else f"{inexact[0][1]['hyb']}--{inexact[-1][1]['hyb']}")
        if len(inexact) < len(cs):
            err = "exact--" + inexact[-1][1]["hyb"]
        mine = [feat, f"{better} of {len(cs)}", plain(won_t), plain(rat), plain(err)]
        theirs = [re.sub(r"[^0-9-]", "", row[1]).strip("-") if "word" in row[1] or "region" in row[1]
                  else plain(row[1]),
                  plain(row[2].replace("\\textbf", "")), plain(row[3]), plain(row[4]), plain(row[5])]
        mine = [m.replace("\\%", "%").replace("\\", "") for m in mine]
        theirs = [t.replace("\\%", "%").replace("\\", "") for t in theirs]
        assert mine == theirs, (label, mine, theirs)
        log(f"check 2 ok: {label}, n {feat}: {' | '.join(mine)}   == tables/06_headline.tex")
    log("check 1 ok: 34 settings agree with the records of tables/06_headline_numbers.py")


def check_figure(rec):
    """Check 3: the ratio of each tabular setting is the text of its cell in Figure fig:regime."""
    cells_csv = {(r["dataset"], r["model"], r["n"]): r for r in read(CELLS)}
    n = 0
    for k, s in rec.items():
        if k[0] == "f":
            continue
        c = cells_csv[(s["data"], s["model"], str(s["n"]))]
        mine = plain(cells(s)["ratio_head"]).replace(">= ", ">=")
        text = c["text"]
        if s["bound"]:
            assert text == f"{mine} {s['n_exact']}/30", (k, mine, text)
        else:
            assert text == mine, (k, mine, text)
        assert c["verdict"] == s["verdict"] and int(c["won"]) == round(30 * s["won"]), k
        assert c["baseline"] == s["best"], k
        assert abs(float(c["ci_lo"]) - s["lo"]) < 6e-4 and abs(float(c["ci_hi"]) - s["hi"]) < 6e-4, \
            (k, c["ci_lo"], s["lo"], c["ci_hi"], s["hi"])
        n += 1
    assert n == 32
    log("check 3 ok: 32 tabular ratios, outcomes, shares, best baselines and intervals agree with "
        "figs/fig_accuracy_cells.csv (the cells of Figure fig:regime)")


# ------------------------------------------------------------------ Table tab:persetting
def table_persetting(rec, blocks):
    # [p]: with its notes and caption the table is taller than a top float may be (0.95 of the page)
    L = [r"\begin{table}[p]", r"\centering\scriptsize", r"\setlength{\tabcolsep}{2.6pt}",
         r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}l l r r r l r l r r r@{}}", r"\toprule",
         r" & & & \multicolumn{2}{c}{ArraySHAP's} & & its & error ratio & smaller & one & FFD- \\",
         r"model & data set & $n$ & budget & error & best baseline & error & [95\% interval] & "
         r"error & seed & RD \\", r"\midrule"]
    first = True
    notes = []
    for label, keys in blocks:
        if not first:
            L.append(r"\addlinespace")
        first = False
        log(f"## block: {label}")
        for k in block_order(keys, rec):
            s = rec[k]
            c = cells(s)
            L.append(" & ".join([c["model"], c["data"], c["n"], c["evals"], c["hyb"], c["best"], c["base"],
                                 f"{c['ratio']} {c['ci']}".strip(), c["won"], c["seed0"], c["ffd"]]) + r" \\")
            log("   " + " | ".join(plain(x) for x in [c["model"], c["data"], c["n"], c["evals"], c["hyb"],
                                                      c["best"], c["base"], (c["ratio"] + " " + c["ci"]).strip(),
                                                      c["won"].replace("\\", ""), c["seed0"], c["ffd"]])
                + f"   [{s['src']}]")
            if c["note"]:
                notes.append(c["note"])
                log("      bounds of this row, printed in the note: " + plain(
                    f"{c['note']['ratio']} {c['note']['ci']} | one seed {c['note']['seed0']} | "
                    f"FFD-RD {c['note']['ffd']}"))
    assert len(notes) == 1 and notes[0]["n_exact"] == 21, notes
    b = notes[0]
    L += [r"\bottomrule", r"\end{tabular*}",
          r"\par\smallskip{\raggedright\scriptsize",
          r"Budget: ArraySHAP's number of evaluations. "
          r"Models: boosted trees of depth 6; random forest; support-vector machine (SVM); neural network; "
          r"nearest neighbours (kNN); block-additive network (block net.); the text and the image "
          r"classifier. Communities: communities and crime. OddSHAP-t: tuned OddSHAP. Exact: ArraySHAP "
          r"was exact on 21 of the 30 explanations and in the median, so the three ratios of this row are "
          r"lower bounds (${\ge}$): " + b["ratio"] + " with the interval " + b["ci"] + ", " + b["seed0"]
          + " with one seed and " + b["ffd"] + r" for FFD-RD. With 79 and 101 features 12 baselines "
          r"compete (Online Appendix~2). Table~\ref{tab:headline} and Figure~\ref{fig:regime} "
          r"print the ratio 416 as 420.\par}",
          r"\caption{The headline table (Table~\ref{tab:headline}) with one row per setting: ArraySHAP "
          r"against the best baseline at ArraySHAP's budget, every estimator "
          r"shifted; ArraySHAP was better in all 34. Errors: median relative errors in \%. "
          r"Ratio: the best baseline's "
          r"normalised squared error over ArraySHAP's, median of the per-explanation ratios (30 per "
          r"setting; 60 sentences, 90 photographs), with its 95\% bootstrap interval. Smaller error: share of explanations with the smaller error for "
          r"ArraySHAP. One seed: the ratio with each stochastic baseline's first seed. "
          r"FFD-RD: its squared error over ArraySHAP's, each at its own budget.}",
          r"\label{tab:persetting}", r"\end{table}"]
    with open(os.path.join(HERE, "A1_persetting.tex"), "w") as f:
        f.write(HEADER + "\n".join(L) + "\n")


# ------------------------------------------------------------------ Table oa3:tab:rules (Part 3 of the additional notes)
RULES = [("hermite(1,1)", "$H(1,1)$"), ("hermite(2,1)", "$H(2,1)$"), ("hermite(2,2)", "$H(2,2)$"),
         ("hermite(3,2)", "$H(3,2)$"), ("simpson_oa", "Simpson rule"), ("ffd_rd", "FFD-RD"),
         ("hybrid", r"\textbf{ArraySHAP}")]
GROUPS = ["deep 12-15", "deep 30", "deep 79-101", "svm", "net"]


def verdict(r):
    lo, hi = float(r["ci_lo"]), float(r["ci_hi"])
    return 0 if lo > 0 else (2 if hi < 0 else 1)


def table_rules():
    rows = [dict(r, study="e2") for r in read(P_E2)] + [dict(r, study="e3") for r in read(P_E3)]
    best = [r for r in rows if r["is_best"] == "True"]
    drev = [dict(r, study="e2") for r in read(D_BEST) if r["convention"] == "P"
            and r["pool"] == "against the rev pool" and r["is_best"] == "True"]
    # with 79 and 101 features: the rows with all 12 baselines replace those with 9
    best = [r for r in best if not (r["study"] == "e2" and int(r["n"]) >= 79)] + drev

    def group(r):
        n, m = int(r["n"]), r["model"]
        if r["study"] == "e2" and m in ("xgb6", "rf") and n >= 12:
            return "deep 12-15" if n <= 15 else ("deep 30" if n == 30 else "deep 79-101")
        if r["study"] == "e3" and m == "svm":
            return "svm"
        if r["study"] == "e3" and m in ("mlp", "knn"):
            return "net"
        return None
    cnt = {ru: {g: [0, 0, 0] for g in GROUPS} for ru, _ in RULES}
    run = {ru: {g: 0 for g in GROUPS} for ru, _ in RULES}
    higher = {ru: {g: 0 for g in GROUPS} for ru, _ in RULES}
    for r in best:
        g = group(r)
        if g is None or r["rule"] not in cnt:
            continue
        cnt[r["rule"]][g][verdict(r)] += 1
        run[r["rule"]][g] += 1
        higher[r["rule"]][g] += float(r["rule_median_nmse"]) > float(r["base_median_nmse"])
    size = {"deep 12-15": 8, "deep 30": 2, "deep 79-101": 4, "svm": 4, "net": 8}
    L = [r"\begin{table}[t]", r"\centering\footnotesize", r"\setlength{\tabcolsep}{5.8pt}",
         r"\begin{tabular}{@{}l c c c c c c@{}}", r"\toprule",
         r" & \multicolumn{3}{c}{boosted trees (depth 6), forests} & support-vector & networks, nearest & \\",
         r" & $n=12$--$15$ & $n=30$ & $n=79$, $101$ & machines & neighbours & all \\",
         r"rule & 8 settings & 2 settings & 4 settings & 4 settings & 8 settings & 26 settings \\", r"\midrule"]
    tot = {}
    for ru, name in RULES:
        cs, t, complete = [], [0, 0, 0], True
        for g in GROUPS:
            if run[ru][g] == 0:
                cs.append("--")
                complete = False
                continue
            assert run[ru][g] == size[g], (ru, g, run[ru][g])
            b, n_, w = cnt[ru][g]
            cs.append(f"{b}/{n_}/{w}")
            t = [t[0] + b, t[1] + n_, t[2] + w]
        tot[ru] = t
        cs.append(f"{t[0]}/{t[1]}/{t[2]}" if complete else f"{t[0]}/{t[1]}/{t[2]} of {sum(t)}")
        L.append(name + " & " + " & ".join(cs) + r" \\")
        log(f"   {ru}: " + " | ".join(cs))
    L += [r"\bottomrule", r"\end{tabular}",
          r"\caption{Each rule at its own budget against the best baseline at that budget, in the 26 "
          r"settings of the tree and black-box benchmarks outside ArraySHAP's class, every estimator "
          r"shifted. Entry: the number of settings in which the rule was better / not distinguished / "
          r"worse, by the 95\% bootstrap interval of the median log error ratio. --: not run, or not "
          r"compared with the baselines at its budget. With 79 and 101 features, 12 baselines.}",
          r"\label{oa3:tab:rules}", r"\end{table}"]
    # the table is printed by Part 3 of the additional notes, next to its account of the rules at their own budgets
    with open(os.path.join(HERE, os.pardir, "online", "tables", "oa3_rules.tex"), "w") as f:
        f.write(HEADER + "\n".join(L) + "\n")

    # check 4: the counts quoted in the further comparisons of Appendix B and in Part 3 of the additional notes
    h11 = [r for r in best if r["rule"] == "hermite(1,1)" and r["study"] == "e2" and r["model"] != "xgb2"]
    v = [verdict(r) for r in h11]
    assert (len(h11), v.count(0), v.count(1), v.count(2)) == (32, 22, 9, 1), (len(h11), v)
    assert tot["hermite(2,2)"] == [4, 14, 8], tot["hermite(2,2)"]
    s = cnt["simpson_oa"]
    assert s["deep 12-15"][0] + s["deep 30"][0] == 10 and s["svm"][0] + s["net"][0] == 12
    assert cnt["hermite(3,2)"]["deep 12-15"] == [8, 0, 0] and higher["hermite(3,2)"]["net"] == 6
    assert cnt["hybrid"]["net"] == [8, 0, 0] and tot["hybrid"] == [26, 0, 0]
    assert cnt["hermite(2,1)"]["deep 12-15"] == [8, 0, 0] and cnt["hermite(2,1)"]["svm"] == [4, 0, 0]
    f = cnt["ffd_rd"]
    deep = [sum(f[g][i] for g in ("deep 12-15", "deep 30", "deep 79-101")) for i in range(3)]
    assert deep == [12, 1, 1] and f["svm"] == [4, 0, 0] and f["net"] == [0, 2, 6], (deep, f)
    # H(3,2) against the hybrid on the eight deep-tree settings with 12 to 15 features
    h32 = [r for r in best if r["rule"] == "hermite(3,2)" and group(r) == "deep 12-15"]
    hyb = {(r["dataset"], r["model"]): r for r in best if r["rule"] == "hybrid" and group(r) == "deep 12-15"}
    assert all(float(r["rule_median_nmse"]) < float(hyb[(r["dataset"], r["model"])]["rule_median_nmse"])
               for r in h32) and len(h32) == 8
    b32 = sorted({int(r["budget_min"]) for r in h32} | {int(r["budget_max"]) for r in h32})
    bh = sorted({int(r["budget_min"]) for r in hyb.values()} | {int(r["budget_max"]) for r in hyb.values()})
    assert (b32[0], b32[-1], bh[0], bh[-1]) == (378, 697, 410, 496), (b32, bh)
    log("check 4 ok: H(1,1) 22/9/1 of 32 tree settings outside its class; H(2,2) 4/14/8 of 26; Simpson "
        "better in 10 deep-tree and 12 black-box settings; H(3,2) better in 8 of 8 deep-tree settings "
        "with 12 to 15 features, with a lower median error than the hybrid in all 8 (378 to 697 "
        "evaluations against 410 to 496), and a higher median error than the best baseline in 6 of 8 "
        "network and nearest-neighbour settings; FFD-RD 12/1/1 of 14 deep-tree settings, 4 of 4 "
        "support-vector machines, 0/2/6 on networks and nearest neighbours")


def check_ffd(rec):
    """Check 5: the ranges quoted in Appendix B, section appx:exp-further,
    for the hybrid against FFD-RD at its own budget."""
    small = [s for s in rec.values() if s["n"] <= 16 and s["data"] not in ("f1_text", "f1_image")]
    large = [s for s in rec.values() if s["n"] >= 30]
    assert len(small) == 20 and len(large) == 12
    r = sorted(10 ** s["ffd_lr"] for s in small)
    assert (f"{r[0]:.1f}", f"{r[-1]:.0f}") == ("3.1", "85"), (r[0], r[-1])
    c = sorted(s["ffd_cost"] for s in small)     # ratio of the median costs; the text's 0.97 to 1.03
    assert 0.97 <= c[0] and c[-1] <= 1.03, (c[0], c[-1])   # is the range per explanation
    fin = sorted(10 ** s["ffd_lr"] for s in large if not s["bound"])
    assert f"{fin[0]:.0f}" == "16" and 800 < fin[-1] < 900 and len(fin) == 11, (fin[0], fin[-1], len(fin))
    cl = sorted(s["ffd_cost"] for s in large if s["ffd_cost"] is not None)
    assert (f"{cl[0]:.1f}", f"{cl[-1]:.1f}") == ("1.5", "1.9"), (cl[0], cl[-1])
    log("check 5 ok: FFD-RD's squared error over the hybrid's, each at its own budget: 3.1 to 85 with 12 "
        f"to 16 features (20 settings; ratio of the median costs {c[0]:.2f} to {c[-1]:.2f}); 16 to "
        f"{fin[-1]:.0f} with 30 to 101 features (11 settings; in the twelfth the hybrid is exact on the "
        "median explanation; on the six trees the hybrid uses 1.5 to 1.9 times FFD-RD's evaluations)")


def main():
    head, rec = load()
    blocks = H.ROWS
    assert sum(len(k) for _, k in blocks) == 34 == len(rec)
    log("# A1_experiments_tables.txt -- written by A1_experiments_tables.py; do not edit by hand.")
    log("# Convention P: every estimator shifted, best baseline re-selected among the shifted baselines.")
    log("")
    log("# Table tab:persetting (A1_persetting.tex): model | data set | n | evaluations | hybrid's error % | "
        "best baseline | its error % | ratio [95% interval] | smaller error | one seed | FFD-RD   [source]")
    table_persetting(rec, blocks)
    log("")
    log("# Table oa3:tab:rules (online/tables/oa3_rules.tex): better/not distinguished/worse by group "
        "(deep trees 12-15 | 30 | 79-101 | support-vector machines | networks, nearest neighbours | all)")
    table_rules()
    log("")
    log("# Checks")
    check_headline(head, rec, blocks)
    check_figure(rec)
    check_ffd(rec)
    holm = [float(r["sign_p_holm"]) for p in (P_E2, P_E3) for r in read(p)
            if r["rule"] == "hybrid" and r["is_best"] == "True"
            and (p == P_E2 and r["model"] in ("xgb6", "rf") and int(r["n"]) >= 12
                 or p == P_E3 and r["model"] in ("svm", "mlp", "knn"))]
    log(f"note: Holm-adjusted sign test over the 26 settings (not printed in the table): largest p "
        f"{max(holm):.2g} (the paired tables, column sign_p_holm)")
    seed = [10 ** s["seed0"] for s in rec.values() if s["seed0"] is not None]
    log(f"note: one seed per baseline: smallest median ratio {min(seed):.3g} over {len(seed)} settings; "
        f"over the 26 of the tree and black-box benchmarks "
        f"{min(10 ** s['seed0'] for k, s in rec.items() if k[0] in ('e2', 'e3')):.3g}")
    with open(os.path.join(HERE, "A1_experiments_tables.txt"), "w") as f:
        f.write("\n".join(LOG) + "\n")
    print("\n".join(LOG))


if __name__ == "__main__":
    main()
