"""Builders of LaTeX tables from the result files (read-only inputs):

  table1  rules, guarantees, evaluations, lower bounds
  table2  hybrid and FFD-RD against the best baseline, grouped by model class
  table3  which method needed the fewest evaluations (three counts per cell), and every winner behind it,
          with its count

online/tables/oa3_tables_b.py runs table2 and table3 on the shifted paired tables. Run as a script, this
file writes the three tables as .tex files into paper/sections/ (the folder must exist).

Sources: e2/paired.csv, e3/paired.csv (Table 2); e2/d2/calls_to_target.csv (mode 'measured') and
e3/calls_to_target.csv (Table 3); e2/d2/curves.csv and e3/cells.csv for the measured budgets and
the frozen shapcub.theory (lower bounds, design sizes) for Table 1.
"""
import os
import sys

import numpy as np
import pandas as pd

from calls_lib import winners
from results_lib import FAM, best_rows, counts, hybrid_vs_ffd
from style import D2, E3, SECTIONS, VENDOR

sys.path.insert(0, VENDOR)
from shapcub import theory as T  # noqa: E402

LABEL = {"thm:hermite": r"\ref{thm:hermite}", "prop:oa": r"\ref{prop:oa}"}


def fmt_e(x):
    if x < 1e-16:
        return "exact"
    m, e = f"{x:.1e}".split("e")
    return rf"${m}\cdot10^{{{int(e)}}}$"


def fmt_s(x):
    """Short scientific notation for narrow columns: 2.8e-8."""
    if x < 1e-16:
        return "exact"
    m, e = f"{x:.1e}".split("e")
    return f"{m}e{int(e)}"


def fmt_ratio(lr):
    r = 10 ** lr
    return f"{r:.0f}" if r >= 10 else f"{r:.1f}"


def rng(vals, f):
    vals = sorted(vals)
    a, b = f(vals[0]), f(vals[-1])
    return a if a == b else f"{a}--{b}"


# ----------------------------------------------------------------- Table 1
def measured_budgets():
    """Measured numbers of distinct evaluations: n = 16 from E3, n = 30 and 101 from E2."""
    c3 = pd.read_csv(os.path.join(E3, "cells.csv"))
    c2 = pd.read_csv(os.path.join(D2, "curves.csv"))
    out = {}
    for r in ["hermite(1,1)", "hermite(2,1)", "hermite(2,2)", "hermite(3,2)", "simpson_oa", "hybrid", "ffd_rd"]:
        x = c3[(c3.n == 16) & (c3.method == r)]
        out[(r, 16)] = (int(x.budget_min.min()), int(x.budget_max.max())) if len(x) else None
        for n in (30, 101):
            y = c2[(c2.n == n) & (c2.method == r)]
            out[(r, n)] = (int(y.budget_min.min()), int(y.budget_max.max())) if len(y) else None
    return out


def table1():
    mb = measured_budgets()
    OUT_H = r"outside: no guarantee (can return zero for every feature on a threshold model)"
    rows = [
        ("hermite(1,1)", "$H(1,1)$ (paired end points)", 2,
         r"classical (paired sampling); " + OUT_H, ("hermite", 1, 1)),
        ("hermite(2,1)", "$H(2,1)$", 3,
         r"calls close to the lower bound; " + OUT_H, ("hermite", 2, 1)),
        ("hermite(2,2)", "$H(2,2)$", 4,
         r"calls close to the lower bound; " + OUT_H, ("hermite", 2, 2)),
        ("simpson_oa", "Simpson (shared array)", 4, r"end values and midpoint only, weights $\tfrac16,\tfrac16,\tfrac23$; same class", ("simpson_oa",)),
        ("hybrid", r"\textbf{hybrid}", 4,
         r"outside: error only from groups of $\ge5$ interacting features", ("hybrid",)),
        ("ffd_rd", r"FFD-RD \citep{zhou2026}", 4, r"published rule; equals a Simpson rule (Prop.~\ref{prop:oa})", ("ffd_rd",)),
    ]
    lines = [r"\begin{table}[!tbp]", r"\centering\small",
             r"\caption{What each rule gives, and what it costs. ``Exact up to order $k$'' means exact "
             r"Shapley values for every model whose interaction order is at most $k$ (no group of more "
             r"than $k$ features interacts). Model evaluations are numbers of distinct coalitions as "
             r"measured in the experiments ($n=16$: black-box benchmark; $n=30,101$: tree benchmark; a "
             r"range when the count depends on the random column assignment); "
             r"$H(3,2)$ at $n=101$ was not run and its count is the design size. Lower bound: no method "
             r"that sees the model only through coalition values, adaptive or randomised with zero error, "
             r"can be exact for every model of that order with fewer evaluations (Theorem~\ref{thm:cost}); "
             r"the bound is not attained in general. "
             r"Guarantees: Theorems~\ref{thm:endlayer} and~\ref{thm:beyond} (end-layer rules), "
             r"Proposition~\ref{prop:oa} (Simpson, hybrid and the published FFD-RD rule).}",
             r"\label{tab:whatyouget}",
             r"\begin{tabular}{@{}l c >{\raggedright\arraybackslash}p{4.75cm} rrr@{}}", r"\toprule",
             r"& exact up & & \multicolumn{3}{c}{model evaluations} \\ \cmidrule(l){4-6}",
             r"rule & to order & guarantee in words & $n=16$ & $n=30$ & $n=101$ \\", r"\midrule"]
    bounds = {}
    for key, name, order, words, spec in rows:
        cells = []
        for n in (16, 30, 101):
            m = mb.get((key, n))
            if m is None:
                if spec[0] == "hermite":
                    v = T.hermite_count(n, spec[1], spec[2])
                    cells.append(f"{v:,}".replace(",", r"\,") + r"$^\ast$")
                else:
                    cells.append("--")
            else:
                cells.append((f"{m[0]:,}" if m[0] == m[1] else f"{m[0]:,}--{m[1]:,}").replace(",", r"\,"))
        lines.append(f"{name} & {order} & {words} & " + " & ".join(cells) + r" \\")
        bounds[order] = [T.lower_bound(n, order) for n in (16, 30, 101)]
    # H(3,2) as the order-5 end-layer rule
    h32 = [T.hermite_count(n, 3, 2) for n in (16, 30, 101)]
    mb32 = [mb.get(("hermite(3,2)", n)) for n in (16, 30, 101)]
    cells = [(f"{m[0]:,}".replace(",", r"\,") if m else f"{h:,}".replace(",", r"\,") + r"$^\ast$")
             for m, h in zip(mb32, h32)]
    idx = next(i for i, l in enumerate(lines) if l.startswith("Simpson"))
    lines.insert(idx, r"$H(3,2)$ & 5 & calls close to the lower bound; " + OUT_H + " & "
                 + " & ".join(cells) + r" \\")
    bounds[5] = [T.lower_bound(n, 5) for n in (16, 30, 101)]
    lines.append(r"\midrule")
    for k in (2, 3, 4, 5):
        b = " & ".join(f"{v:,}".replace(",", r"\,") for v in bounds[k])
        lines.append(rf"\multicolumn{{3}}{{@{{}}l}}{{lower bound, any method exact up to order {k}}} & {b} \\")
    ex = " & ".join([f"{2**16:,}".replace(",", r"\,"), r"$1.1\cdot10^{9}$", r"$2.5\cdot10^{30}$"])
    lines.append(rf"\multicolumn{{3}}{{@{{}}l}}{{all coalitions ($2^n$)}} & {ex} \\")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\par\smallskip\footnotesize $^\ast$\,not run; number of coalitions in the design.",
              r"\end{table}"]
    return "\n".join(lines) + "\n", bounds, mb


# ----------------------------------------------------------------- Table 2
GROUPS = [  # (study, models, label, n-filter, size label)
    ("e2", ["xgb2", "xgb3", "xgb4"], "Boosted, depth 2--4", lambda n: 12 <= n <= 30, "12--30"),
    ("e2", ["xgb2", "xgb3", "xgb4"], "", lambda n: n >= 79, "79--101"),
    ("e3", ["poly2", "poly3"], "Polynomial, degree 2--3", lambda n: True, "12--16"),
    ("e2", ["xgb6"], "Boosted, depth 6", lambda n: 12 <= n <= 15, "12--15"),
    ("e2", ["xgb6"], "", lambda n: n == 30, "30"),
    ("e2", ["xgb6"], "", lambda n: n >= 79, "79--101"),
    ("e2", ["rf"], "Random forest", lambda n: 12 <= n <= 15, "12--15"),
    ("e2", ["rf"], "", lambda n: n == 30, "30"),
    ("e2", ["rf"], "", lambda n: n >= 79, "79--101"),
    ("e3", ["svm"], "SVM (RBF kernel)", lambda n: True, "12--16"),
    ("e3", ["knn"], "Nearest neighbours", lambda n: True, "12--16"),
    ("e3", ["mlp"], "Neural network", lambda n: True, "12--16"),
]


def group_stats(rule):
    out = []
    for study, models, label, nf, nlab in GROUPS:
        p = best_rows(study, rule)
        g = p[p.model.isin(models) & p.n.apply(nf)]
        allexact = bool((g.n_rule_exact == g.n_pairs).all())
        bounds = g[g.bound == "≥"]
        free = g[g.bound != "≥"]
        out.append(dict(study=study, label=label, nlab=nlab, k=len(g), inst=int(g.n_pairs.sum()), allexact=allexact,
                        med=list(g.rule_median_nmse), base=sorted({FAM[b.replace("best: ", "")] for b in g.baseline}),
                        basemed=list(g.base_median_nmse), lr=list(free.median_log10_ratio),
                        lr_bound=list(bounds.median_log10_ratio), bound_exact=list(bounds.n_rule_exact),
                        won=list(g.frac_won), tied=list(g.frac_tied), lost=list(g.frac_lost),
                        rows=g))
    return out


def table2():
    H = group_stats("hybrid"); F = group_stats("ffd_rd")
    L = [r"\begin{table}[!tbp]", r"\centering\footnotesize",
         r"\caption{The hybrid rule and the published FFD-RD rule, each against the best baseline of "
         r"each setting at the rule's own number of evaluations. Error: median over 30 instances of "
         r"the normalised squared error, as a range over the settings of the group. Ratio: median over "
         r"instances of (error of the best baseline)/(error of the rule); larger is better for the rule. "
         r"Won: share of instances in which the rule was more accurate (range over settings). The best baseline is chosen per "
         r"setting after the fact, which favours the baselines; at $n\ge79$ four baselines (kADD-SHAP-3, PolySHAP-3, "
         r"tuned OddSHAP, SVARM) were not run. ``Exact'': below $10^{-16}$ on every "
         r"instance; ``tie'': the rule and the best baseline were both exact (median). Rows with order at most 4 "
         r"are the rules' exactness class (Proposition~\ref{prop:oa}). FFD-RD is Algorithm~1 of "
         r"\citet{zhou2026}, without their adaptive bias correction (their Algorithm~2), which was not run. "
         r"Sources: \texttt{e2/summary.md}, \texttt{e3/summary.md} (section ``Each rule against the best "
         r"baseline'').}", r"\label{tab:main}",
         r"\setlength{\tabcolsep}{4pt}\resizebox{\textwidth}{!}{%",
         r"\begin{tabular}{@{}l l r l l r r r r@{}}", r"\toprule",
         r"& & & \multicolumn{4}{c}{hybrid} & \multicolumn{2}{c}{FFD-RD} \\ \cmidrule(lr){4-7}\cmidrule(l){8-9}",
         r"models & $n$ & sett. & error & best baseline & ratio & won & ratio & won \\",
         r"\midrule"]
    def exact_ratio(x):
        """Ratio and won cells for a group in which the rule was exact on every instance."""
        g = x["rows"]
        tie = g[(g.bound == "=") & (g.median_log10_ratio == 0)]
        bnd = g[g.bound == "≥"]
        if len(bnd) == 0:
            return "tie", "--"
        k = int(np.floor(bnd.median_log10_ratio.min()))
        r = rf"tie in {len(tie)}; $\geq10^{{{k}}}$ in {len(bnd)}$^b$"
        w = rng([100 * v for v in g.frac_won], lambda v: f"{v:.0f}") + r"\%"
        return r, w

    def err_cell(x):
        g = x["rows"]
        part = g[(g.rule_median_nmse < 1e-16) & (g.n_rule_exact < g.n_pairs)]
        free = g[g.rule_median_nmse >= 1e-16]
        out = rng(list(free.rule_median_nmse), fmt_s) if len(free) else ""
        for _, r in part.iterrows():
            out += (", " if out else "") + rf"exact on {int(r.n_rule_exact)}/{int(r.n_pairs)}$^a$"
        return out

    for h, f in zip(H, F):
        if h["allexact"]:
            herr = rf"exact ({h['inst']}/{h['inst']})"
            hr, hw = exact_ratio(h)
            hb = "--" if hr == "tie" else "/".join(h["base"])
        else:
            herr = err_cell(h)
            hb = "/".join(h["base"])
            hr = rng(h["lr"], fmt_ratio) if h["lr"] else ""
            if h["lr_bound"]:
                hr = (hr + "; " if hr else "") + rf"$\geq10^{{{int(np.floor(min(h['lr_bound'])))}}}$\,$^a$"
            hw = rng([100 * w for w in h["won"]], lambda x: f"{x:.0f}") + r"\%"
        if f["allexact"]:
            fr, fw = exact_ratio(f)
        else:
            fr = rng(f["lr"], fmt_ratio) if f["lr"] else ""
            fw = rng([100 * w for w in f["won"]], lambda x: f"{x:.0f}") + r"\%"
        L.append(f"{h['label']} & {h['nlab']} & {h['k']} & {herr} & {hb} & {hr} & {hw} & {fr} & {fw} \\\\")
        if h["label"].startswith("Polynomial"):
            L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}}",
          r"\par\smallskip\footnotesize $^a$\,NHANES\,I (n = 79), depth-6 boosting: the hybrid was exact on "
          r"21 of 30 instances (median error below $10^{-16}$), so the median ratio is only a lower bound. "
          r"$^b$\,At $n\ge79$ the best baseline (OddSHAP) was not exact on the depth-3 and depth-4 trees of "
          r"communities and crime and the depth-4 trees of NHANES\,I, so the rules' ratio is only a lower bound; "
          r"on the depth-3 trees of NHANES\,I the tie is by median only (OddSHAP was exact on 24 of 30 instances "
          r"at the hybrid's budget and 16 of 30 at FFD-RD's).",
          r"\end{table}"]
    return "\n".join(L) + "\n", H, F


# ----------------------------------------------------------------- Table 3
def label3(lab):
    """Readable label for a winner from calls_lib.winners()."""
    if isinstance(lab, str):
        return lab
    kind, m = lab
    if kind == "tie":
        return f"{FAM[m]} = baseline"
    if kind == "ffd":
        return "FFD-RD"
    names = sorted({FAM[x].replace(" (tuned)", "") for x in m.split("/")})
    if kind == "baseline" and len(names) > 1:
        return "baselines tied"
    return "/".join(names).replace("antithetic permutation", "antith.\\ perm.")


def censored_where(w):
    """Footnote text: the n at which right-censored rule wins occur (computed, not typed)."""
    c = w[w.censored]

    def lst(v):
        v = [str(int(k)) for k in sorted(set(v))]
        v[0] = f"$n={v[0]}$"
        return v[0] if len(v) == 1 else ", ".join(v[:-1]) + " and " + v[-1]
    parts = []
    if (c.study == "e2").any():
        parts.append(f"tree benchmark at {lst(c[c.study == 'e2'].n)}")
    if (c.study == "e3").any():
        parts.append(f"black-box benchmark at {lst(c[c.study == 'e3'].n)}, where $100n$ exceeds a quarter "
                     f"of $2^n$")
    return "in the " + ", and in the ".join(parts)


RULE_LABELS = ("H(", "Simpson", "hybrid")   # labels of our rules in label3() output
TARGETS3 = [(1e-2, "$10^{-2}$", "(10\\%)"), (1e-3, "$10^{-3}$", "(3\\%)"), (1e-4, "$10^{-4}$", "(1\\%)"),
            (1e-6, "$10^{-6}$", "(0.1\\%)")]
CLASSES = ["rule", "tie", "baseline", "none"]


def groups3():
    """The five groups of settings of Table 3 (polynomial models omitted): (short head, n line, filter)."""
    e2 = lambda x: x[x.study == "e2"]  # noqa: E731
    deep = lambda x: e2(x)[e2(x).order_group == "order>4"]  # noqa: E731
    return [
        ("Trees, depth $\\le4$", "$n=8$--$101$", lambda x: e2(x)[e2(x).order_group == "order<=4"]),
        ("Deep trees$^b$", "$n=8$--$15$", lambda x: deep(x)[deep(x).n_group == "n<=15"]),
        ("Deep trees$^b$", "$n=30$", lambda x: deep(x)[deep(x).n_group == "n=30"]),
        ("Deep trees$^b$", "$n=79$--$101$", lambda x: deep(x)[deep(x).n_group == "n>=79"]),
        ("Neural network, kNN, SVM", "$n=12$--$16$", lambda x: x[(x.study == "e3") & ~x.model.str.startswith("poly")]),
    ]


def class_of_label(lab):
    """Class of a detailed-table label, derived from its text only (independent of calls_lib.cls)."""
    if lab == "none reached":
        return "none"
    if " = baseline" in lab:
        return "tie"
    if lab == "FFD-RD":
        return "ffd"
    if lab.startswith(RULE_LABELS):
        return "rule"
    return "baseline"


def cell3(sub):
    """Summary of one cell of Table 3: class counts, censored rule wins, most frequent winner."""
    n = len(sub)
    k = {c: int((sub.cls == c).sum()) for c in CLASSES + ["ffd"]}
    cens = int(sub.censored.sum())
    # the three counts (and "none reached") cover every setting of the cell
    assert k["ffd"] == 0, "FFD-RD won a cell alone: Table 3 needs a column for it"
    assert sum(k[c] for c in CLASSES) == n, (k, n)
    assert cens <= k["rule"]
    # agreement with the detailed breakdown (classes recomputed from the printed labels)
    det = counts(sub.lab)
    kd = {c: 0 for c in CLASSES + ["ffd"]}
    for lab, m in det:
        kd[class_of_label(lab.replace("$^c$", ""))] += m
    assert kd == k, (kd, k)
    assert sum(m for lab, m in det if lab.endswith("$^c$")) == cens
    assert sum(m for _, m in det) == n
    # most frequent winner: censored and clean wins of the same method merged; "none reached" is no winner
    names = counts(sub[sub.cls != "none"].lab.str.replace("$^c$", "", regex=False))
    if names and (len(names) == 1 or names[0][1] > names[1][1]):
        top = names[0]
    else:
        top = None   # two or more winners equally frequent (or none reached anywhere)
    return dict(n=n, cens=cens, top=top, **{c: k[c] for c in CLASSES}), det


def table3():
    """Table 3 (main text: three counts per cell) and its detailed breakdown (appendix), same data."""
    w = winners()
    w["lab"] = w.label.apply(label3) + np.where(w.censored, "$^c$", "")
    G = groups3()
    S, D = {}, {}
    for t, _, _ in TARGETS3:
        x = w[np.isclose(w.target, t)]
        for j, (_, _, f) in enumerate(G):
            S[(t, j)], D[(t, j)] = cell3(f(x))
    # every setting of the table is in exactly one group
    for t, _, _ in TARGETS3:
        x = w[np.isclose(w.target, t)]
        assert sum(S[(t, j)]["n"] for j in range(len(G))) == len(x[(x.study == "e2") | ~x.model.str.startswith("poly")])
    foot_b = (r"$^b$\,Deep trees: boosted trees of depth 6 and random forests (interaction order above 4). ")
    foot_c = (r"$^c$\,Right-censored: the rule won, but the baselines were run only up to less than twice its "
              r"number of evaluations (" + censored_where(w) + ").")

    # ------------------------------------------------------------- main text: three counts per cell
    def num(v, bold):
        return f"\\textbf{{{v}}}" if bold else v

    def rule_txt(s):
        clean = s["rule"] - s["cens"]
        if s["cens"] == 0:
            return str(clean)
        return f"{s['cens']}$^c$" if clean == 0 else f"{clean}+{s['cens']}$^c$"

    gw = r">{\centering\arraybackslash}p{2.86cm}"
    L = [r"\begin{table}[!tbp]", r"\centering\footnotesize",
         r"\caption{Which method reached a target accuracy with the fewest model evaluations. "
         r"Each cell counts the settings (a data set and a model, 30 instances each) in which one of our "
         r"rules was strictly cheapest (\emph{rule}), a rule and a baseline tied (\emph{tie}), a baseline "
         r"was strictly cheapest (\emph{base}), or no method reached the target (\emph{none}); below the "
         r"counts is the most frequent winner, with its count (censored wins included; --: several equally "
         r"frequent; ``$X$ = baseline'': rule $X$ tied with a baseline; ``baselines tied'': several baselines, "
         r"no rule, tied). Bold: the largest of the four counts of a cell. FFD-RD, counted apart from our "
         r"rules, was never strictly cheapest. Every method "
         r"is charged the distinct coalitions it evaluated, at the budgets at which it was actually run, "
         r"without interpolation (Section~\ref{sec:calls}); polynomial models are omitted. Every winner "
         r"with its count is in Table~\ref{tab:which-detail} (Appendix~\ref{app:which-detail}).}",
         r"\label{tab:which}",
         r"\newcolumntype{C}[1]{>{\centering\arraybackslash}p{#1}}", r"\setlength{\tabcolsep}{1.8pt}",
         r"\begin{tabular}{@{}l" + " C{0.78cm}C{0.42cm}C{0.62cm}C{0.66cm}" * len(G) + r"@{}}",
         r"\toprule",
         " & " + " & ".join(f"\\multicolumn{{4}}{{c}}{{{h.replace('Neural network', 'Neural net')}}}"
                            for h, _, _ in G) + r" \\",
         " & " + " & ".join(f"\\multicolumn{{4}}{{c}}{{{nl}}}" for _, nl, _ in G) + r" \\",
         " & " + " & ".join(f"\\multicolumn{{4}}{{c}}{{{S[(1e-2, j)]['n']} settings}}" for j in range(len(G)))
         + r" \\",
         "".join(f"\\cmidrule(lr){{{2 + 4 * j}-{5 + 4 * j}}}" for j in range(len(G))),
         "target & " + " & ".join(["rule & tie & base & none"] * len(G)) + r" \\",
         r"\midrule"]
    for t, tl, rel in TARGETS3:
        nums, tops = [], []
        for j in range(len(G)):
            s = S[(t, j)]
            big = max(s[c] for c in CLASSES)
            nums += [num(rule_txt(s), s["rule"] == big), num(str(s["tie"]), s["tie"] == big),
                     num(str(s["baseline"]), s["baseline"] == big), num(str(s["none"]), s["none"] == big)]
            top = "--" if s["top"] is None else f"{s['top'][0]} ({s['top'][1]})"
            tops.append(f"\\multicolumn{{4}}{{{gw}}}{{\\scriptsize\\itshape {top}}}")
        L.append(tl + " & " + " & ".join(nums) + r" \\")
        L.append(rel + " & " + " & ".join(tops) + r" \\[3pt]")
    L += [r"\bottomrule", r"\end{tabular}",
          r"\par\smallskip\raggedright\footnotesize " + foot_b + r"$^c$\,Right-censored rule wins: in the "
          r"\emph{rule} column, $k^c$ or $a$+$k^c$ means $k$ right-censored wins (and $a$ uncensored ones), for which the baselines "
          r"were run only up to less than twice the rule's number of evaluations (" + censored_where(w) + ").",
          r"\end{table}"]
    main = "\n".join(L) + "\n"

    # ------------------------------------------------------------- appendix: every winner with its count
    A = [r"\begin{table}[!htbp]", r"\centering\footnotesize",
         r"\caption{Detailed counts behind Table~\ref{tab:which}: which method reached a target accuracy "
         r"with the fewest model evaluations, counted over settings (a data set and a model; 30 instances "
         r"each), with the convention of Section~\ref{sec:calls} (budgets at which a method was run, no "
         r"interpolation, distinct coalitions charged). Entries are method and number of settings, then the "
         r"number of settings in the group; ``$X$ = baseline'': rule $X$ and at least one baseline reached the "
         r"target at the same number of evaluations; ``baselines tied'': several baselines, no rule, did; "
         r"``none reached'': no method reached the target within the budgets at which it was run (at most a "
         r"quarter of $2^n$ coalitions). FFD-RD is listed under its own name. Polynomial models are omitted. "
         r"Sources: \texttt{e2/d2/curves.csv} with \texttt{e2/all\_rows.csv}, \texttt{e3/cells.csv}; computed "
         r"by \texttt{figs/calls\_lib.py}.}",
         r"\label{tab:which-detail}",
         r"\setlength{\tabcolsep}{4pt}",
         r"\begin{tabular}{@{}l l >{\raggedright\arraybackslash}p{10.2cm}@{}}", r"\toprule",
         r"settings & target (rel.\ error) & winners and number of settings \\",
         r"\midrule"]
    for j, (h, nl, _) in enumerate(G):
        for i, (t, tl, rel) in enumerate(TARGETS3):
            head = [h.replace("Neural network", "Neural net"), nl, f"{S[(t, j)]['n']} settings", ""][i]
            cell = "; ".join(f"{l.replace(' = ', '~=~')}~{k}" for l, k in D[(t, j)]) + f" (of {S[(t, j)]['n']})"
            A.append(f"{head} & {tl} {rel} & {cell} \\\\")
        A.append(r"\midrule" if j < len(G) - 1 else r"\bottomrule")
    A += [r"\end{tabular}",
          r"\par\smallskip\raggedright\footnotesize " + foot_b + foot_c,
          r"\end{table}"]
    detail = "\n".join(A) + "\n"
    return main, detail, S, D, w


def main():
    t1, _, _ = table1(); t2, _, _ = table2(); t3, t3d, _, _, _ = table3()
    for name, txt in [("table_whatyouget.tex", t1), ("table_main.tex", t2), ("table_which.tex", t3),
                      ("table_which_detail.tex", t3d)]:
        with open(os.path.join(SECTIONS, name), "w") as fh:
            fh.write("% generated by common/tables.py from the result files; do not edit by hand\n" + txt)
        print("wrote", name)


if __name__ == "__main__":
    main()
