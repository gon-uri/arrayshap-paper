"""Numbers of the headline table (Table 3, tab:headline, 06_headline.tex, Section 7).

Every entry is read from the shifted result files:
every estimator scored after the shift, the best baseline re-selected among the shifted baselines
(convention "P" of the result files). No model call; no number is computed by hand.

Sources (paths from the project root):
  tree and black-box benchmarks, 26 settings
      experiments/rev/R_shift/paper_numbers/figs/data/paired_e2_P.csv
      experiments/rev/R_shift/paper_numbers/figs/data/paired_e3_P.csv
      (rows rule == hybrid and baseline == "best: ...": the best baseline at the hybrid's budget)
  large black-box benchmark (item C), 6 settings
      experiments/rev/C_kernel_large/results_shift/headline_shift.csv   (columns P_*)
  text and image classifiers, one setting each (60 sentences, 90 photographs)
      experiments/rev/Y_fresh_media/results/analysis/pooled_P/primary.csv
      (all 60 sentences and 90 photographs of the benchmark, every estimator shifted; the same file
      format as experiments/rev/F_media/results_shift/f1_P/primary.csv)

Per setting: verdict (bootstrap interval of the median log10 ratio);
share of explanations on which the hybrid had the smaller error (of 30 per tabular setting, of 60
sentences and of 90 photographs); ratio = 10^(median log10 of the best baseline's normalised squared
error over the hybrid's); the hybrid's relative error = sqrt(median
normalised squared error). A row of the table gives counts and ranges over its settings.

Rounding: relative errors in % with two
significant digits; a ratio whose 95% interval spans more than a factor of three to two figures,
other ratios to two figures below 100 and to three figures from 100 on (as Figure fig:regime prints
them); a ratio flagged as a bound (the hybrid exact on the median explanation) is printed as
">= 10^k". "exact" = median normalised squared error below 1e-16.

Run from the project root:  python3 paper/tables/06_headline_numbers.py
Writes paper/tables/06_headline_numbers.txt next to this script.
"""
import csv
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
P_E2 = os.path.join("experiments", "rev", "R_shift", "paper_numbers", "figs", "data", "paired_e2_P.csv")
P_E3 = os.path.join("experiments", "rev", "R_shift", "paper_numbers", "figs", "data", "paired_e3_P.csv")
C_HEAD = os.path.join("experiments", "rev", "C_kernel_large", "results_shift", "headline_shift.csv")
F_PRIM = os.path.join("experiments", "rev", "Y_fresh_media", "results", "analysis", "pooled_P", "primary.csv")
EXACT = 1e-16

# Rows of the table, in print order: (label, list of (source, dataset, model)).
DEEP_SMALL = [("e2", d, m) for d in ("bike_sharing", "forest_fires", "adult_census", "real_estate")
              for m in ("xgb6", "rf")]
DEEP_LARGE = [("e2", d, m) for d in ("breast_cancer", "nhanesi", "communities_and_crime")
              for m in ("xgb6", "rf")]
E3_DATA = ("bike_sharing", "adult_census", "real_estate", "breast_cancer")
SVM_SMALL = [("e3", d, "svm") for d in E3_DATA]
NET_SMALL = [("e3", d, m) for d in E3_DATA for m in ("mlp", "knn")]
C_DATA = ("breast_cancer", "nhanesi", "communities_and_crime")
SVM_LARGE = [("c", d, "svm") for d in C_DATA]
NET_LARGE = [("c", d, "block_mlp") for d in C_DATA]
TEXT = [("f", "f1_text", "-")]
IMAGE = [("f", "f1_image", "-")]

ROWS = [
    ("boosted trees (depth 6), random forests", DEEP_SMALL),
    ("boosted trees (depth 6), random forests", DEEP_LARGE),
    ("support-vector machines", SVM_SMALL),
    ("support-vector machines", SVM_LARGE),
    ("neural networks, nearest neighbours", NET_SMALL),
    ("block-additive neural networks", NET_LARGE),
    ("text classifier", TEXT),
    ("image classifier", IMAGE),
]


def read(path):
    with open(os.path.join(ROOT, path), newline="") as f:
        return list(csv.DictReader(f))


def load():
    """One record per setting: n, verdict, won share, log ratio and interval, bound flag, hybrid nmse."""
    rec = {}
    for src, path in (("e2", P_E2), ("e3", P_E3)):
        for r in read(path):
            if r["rule"] != "hybrid" or not r["baseline"].startswith("best:"):
                continue
            ci_lo, ci_hi = float(r["ci_lo"]), float(r["ci_hi"])
            if ci_lo > 0:
                verdict = "better"
            elif ci_hi < 0:
                verdict = "worse"
            else:
                verdict = "not distinguished"
            rec[(src, r["dataset"], r["model"])] = dict(
                n=int(r["n"]), verdict=verdict, won=float(r["frac_won"]),
                lr=float(r["median_log10_ratio"]), lo=ci_lo, hi=ci_hi, bound=r["bound"].strip(),
                hyb=float(r["rule_median_nmse"]), best=r["baseline"][6:],
                src=f"{path}: rule == hybrid, baseline == {r['baseline']}")
    for r in read(C_HEAD):
        rec[("c", r["dataset"], r["model"])] = dict(
            n=int(r["n"]), verdict=r["P_verdict"], won=int(r["P_won"]) / 30.0,
            lr=float(r["P_median_log10_ratio"]), lo=math.log10(float(r["P_ci_lo"])),
            hi=math.log10(float(r["P_ci_hi"])), bound=(r["P_bound"] or "").strip(),
            hyb=float(r["P_hybrid_median_nmse"]), best=r["P_best"],
            src=f"{C_HEAD}: dataset == {r['dataset']}, model == {r['model']}, columns P_*")
    for r in read(F_PRIM):
        rec[("f", r["family"], "-")] = dict(
            n=int(r["n"]), verdict=r["verdict"], won=float(r["frac_won"]), games=int(r["games"]),
            lr=float(r["median_log10_best_over_hybrid"]), lo=float(r["ci_lo"]), hi=float(r["ci_hi"]),
            bound=(r["bound"] or "").strip(), hyb=float(r["hybrid_median_nmse"]), best=r["best_baseline"],
            src=f"{F_PRIM}: family == {r['family']}")
    return rec


def sig(x, k):
    """x to k significant figures, thousands separated by a comma."""
    if x == 0:
        return "0"
    e = math.floor(math.log10(abs(x)))
    v = round(x, -e + k - 1)
    if v >= 100:
        return f"{int(round(v)):,}"
    dec = max(0, -int(math.floor(math.log10(abs(v)))) + k - 1)
    return f"{v:.{dec}f}"


def ratio_text(s):
    if s["bound"]:
        return f">= 10^{int(math.floor(s['lr']))}"
    r = 10 ** s["lr"]
    wide = 10 ** (s["hi"] - s["lo"]) > 3
    return sig(r, 2 if (wide or r < 100) else 3)


def rel_text(nmse):
    if nmse < EXACT:
        return "exact"
    return sig(100 * math.sqrt(nmse), 2)


def main():
    rec = load()
    out = ["# 06_headline_numbers.txt -- written by 06_headline_numbers.py; do not edit by hand.",
           "# Convention P: every estimator shifted, best baseline re-selected among the shifted baselines.",
           "# Per setting: n | best baseline | verdict | won | ratio [95% interval] (printed) | hybrid rel. error % | source",
           ""]
    for label, keys in ROWS:
        sets = [rec[k] for k in keys]
        ns = sorted(s["n"] for s in sets)
        better = sum(s["verdict"] == "better" for s in sets)
        won = [s["won"] for s in sets]
        finite = [s for s in sets if not s["bound"]]
        bounds = [s for s in sets if s["bound"]]
        lo_r = min(finite, key=lambda s: s["lr"])
        hi_r = max(finite, key=lambda s: s["lr"])
        exact = [s for s in sets if s["hyb"] < EXACT]
        inexact = [s for s in sets if s["hyb"] >= EXACT]
        lo_e = min(inexact, key=lambda s: s["hyb"])
        hi_e = max(inexact, key=lambda s: s["hyb"])
        out.append(f"## ROW: {label}; n = {ns[0]}-{ns[-1]}; settings {len(sets)}")
        for k, s in zip(keys, sets):
            out.append(f"   {k[1]:22s} {k[2]:9s} n={s['n']:<3d} best {s['best']:14s} {s['verdict']:18s} "
                       f"won {round(s.get('games', 30) * s['won']):2d}/{s.get('games', 30)} ({100 * s['won']:.0f}%)  "
                       f"ratio {10 ** s['lr']:.4g} [{10 ** s['lo']:.3g}, {10 ** s['hi']:.3g}]{' bound' if s['bound'] else ''}"
                       f" -> {ratio_text(s)}  | hybrid {rel_text(s['hyb'])}{'' if s['hyb'] < EXACT else '%'} (nmse {s['hyb']:.3e})  | {s['src']}")
        rng = (f"{ratio_text(lo_r)}-{ratio_text(hi_r)}" if len(finite) > 1 else ratio_text(finite[0]))
        if bounds:
            rng += "; " + ", ".join(ratio_text(s) for s in bounds)
        won_txt = (f"{100 * min(won):.0f}-{100 * max(won):.0f}%" if min(won) < max(won)
                   else f"{100 * won[0]:.0f}%")
        err = (f"{rel_text(lo_e['hyb'])}-{rel_text(hi_e['hyb'])}" if len(inexact) > 1
               else rel_text(inexact[0]["hyb"]))
        if exact:  # the lower end of the range is an exact median (printed "exact")
            err = "exact-" + rel_text(hi_e["hyb"])
        out.append(f"   TABLE: features {ns[0]}-{ns[-1]} | better {better} of {len(sets)} | won {won_txt} | "
                   f"ratio {rng} | hybrid rel. error {err}%")
        out.append("")
    tab = [s for k, s in rec.items() if k[0] in ("e2", "e3", "c")
           and any(k in keys for _, keys in ROWS[:6])]
    out.append(f"## ALL TABULAR: better {sum(s['verdict'] == 'better' for s in tab)} of {len(tab)}; "
               f"won {100 * min(s['won'] for s in tab):.0f}-{100 * max(s['won'] for s in tab):.0f}%")
    with open(os.path.join(HERE, "06_headline_numbers.txt"), "w") as f:
        f.write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
