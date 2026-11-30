"""Item W: tables (a) to (e) from the units, item J's rows and item F's live units.

    python analyze.py          -> results/games.csv, table_a.csv .. table_e.csv, sweep.csv,
                                  spike.csv, summary.json, table_warning.tex
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np
import pandas as pd

import w_lib as W

FAMILIES = ["J", "E3", "E2", "F"]
FAMILY_NAME = {"J": "controlled games (J)", "E3": "black-box models (E3)", "E2": "tree ensembles (E2)",
               "F": "text and images (F)"}


# --------------------------------------------------------------------------- one table of all games
def games_bench() -> pd.DataFrame:
    files = sorted(glob.glob(os.path.join(W.UNITS, "*.csv")))
    if len(files) != 55:
        raise SystemExit(f"{len(files)} of 55 units present")
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    bad = d[(d.gate_gap != 1) | (d.gate_count != 1) | (d.gate_seed != 1)]
    if len(bad):
        raise SystemExit(f"{len(bad)} games fail the gate")
    out = pd.DataFrame(dict(
        family=np.where(d.block == "e3", "E3", "E2"), setting=d.dataset, model_class=d.model, n=d.n,
        instance=d.instance, in_class=d.in_class.astype(bool), nmse=d.stored_nmse, sq_err=d.stored_sq_err,
        exact_norm_sq=d.exact_norm_sq, gap=d.gap, R=d.R, floor_G=d.floor_G, floor_R=d.floor_R,
        fired=d.fired.astype(int), status=d.status, stored_gap=d.stored_gap))
    out["status_warning"] = out.status != "no_warning"
    out["value_bits_lib"] = (out.fired & (W.BIT_D1 | W.BIT_D2)) > 0
    dec = pd.read_csv(W.B_DECOMP)
    dec = dec.assign(family=np.where(dec.block == "e3", "E3", "E2"))[["family", "dataset", "model", "instance", "q", "a"]]
    dec = dec.rename(columns=dict(dataset="setting", model="model_class"))
    return out.merge(dec, on=["family", "setting", "model_class", "instance"], how="left")


def games_j() -> pd.DataFrame:
    d = pd.read_csv(W.J_ROWS, low_memory=False)
    h = d[(d.method == "hybrid") & d.warn_status.notna()].copy()
    out = pd.DataFrame(dict(
        family="J", setting=h.model, model_class=h.dataset, n=h.n, instance=h.instance,
        in_class=(h.realised_order <= 4).values, nmse=h.nmse, sq_err=h.sq_err, exact_norm_sq=h.exact_norm_sq,
        gap=h.gap_stat, R=h.R_stat, floor_G=h.floor_G, floor_R=h.floor_R, fired=h.warn_fired.astype(int),
        status=h.warn_status, stored_gap=h.efficiency_gap, q=h.q, a=h.a))
    out["status_warning"] = out.status != "no_warning"
    out["value_bits_lib"] = (out.fired & (W.BIT_D1 | W.BIT_D2)) > 0
    return out.reset_index(drop=True)


def games_f() -> pd.DataFrame:
    a = pd.read_csv(os.path.join(W.REV, "F_media", "results", "all_rows.csv"), low_memory=False)
    a = a[a.method == "hybrid"].set_index(["family", "instance"])
    rows = []
    for f in sorted(glob.glob(os.path.join(W.F_LIVE, "*.json"))):
        fam, g = os.path.basename(f)[:-5].split("__")
        inst = int(g[1:])
        lib = json.load(open(f))["library"]
        ch = {c["id"]: c for c in lib["checks"]}
        r = a.loc[(fam, inst)]
        d1, d2 = ch.get("D1"), ch.get("D2")
        rows.append(dict(family="F", setting=fam, model_class=fam, n=int(r.n), instance=inst, in_class=False,
                         nmse=float(r.nmse), sq_err=float(r.sq_err), exact_norm_sq=float(r.exact_norm_sq),
                         gap=float(lib["efficiency_gap"]),
                         R=(15.0 / 8.0) * d2["statistic"] if d2 else np.nan,
                         floor_G=d1["threshold"] if d1 else np.nan, floor_R=d2["threshold"] if d2 else np.nan,
                         fired=(W.BIT_D1 if d1 and d1["fired"] else 0) | (W.BIT_D2 if d2 and d2["fired"] else 0),
                         status="warning" if lib["fired"] else "no_warning", stored_gap=float(r.efficiency_gap),
                         q=np.nan, a=np.nan))
    out = pd.DataFrame(rows)
    out["status_warning"] = out.status != "no_warning"
    out["value_bits_lib"] = (out.fired & (W.BIT_D1 | W.BIT_D2)) > 0
    return out


def all_games() -> pd.DataFrame:
    g = pd.concat([games_j(), games_bench(), games_f()], ignore_index=True)
    s, s1, s2 = W.check_statistic(g.gap, g.R, g.floor_G, g.floor_R)
    g["s"], g["s_D1"], g["s_D2"] = s, s1, s2
    g["warned"] = g.s > 1
    if not (g.warned == g.value_bits_lib).all():
        raise SystemExit("check statistic disagrees with the library's fired bits")
    g["rel_err"] = np.sqrt(g.nmse)
    g["nmse_sh"] = np.maximum((g.sq_err - g.gap ** 2 / g.n) / g.exact_norm_sq, 0.0)
    g["rel_err_sh"] = np.sqrt(g.nmse_sh)
    g["gap_lb"] = W.gap_lower_bound(g.gap, g.n, g.exact_norm_sq)                    # <= rel_err always
    g["s_D1_stored"] = np.abs(g.stored_gap) / g.floor_G
    return g


# --------------------------------------------------------------------------- tables
def table_a(g: pd.DataFrame, mult: float = 1.0) -> pd.DataFrame:
    rows = []
    for fam in FAMILIES:
        for scope in ("all", "outside"):
            x = g[g.family == fam]
            if scope == "outside":
                x = x[~x.in_class]
            w = x.s > mult
            for thr in (0.01, 0.10):
                for err in ("rel_err", "rel_err_sh"):
                    r = W.two_by_two(w, x[err], thr)
                    rows.append(dict(family=fam, scope=scope, multiplier=mult, error=err, threshold=thr,
                                     games=len(x), warned=int(w.sum()), **r))
    return pd.DataFrame(rows)


def table_b(g: pd.DataFrame) -> pd.DataFrame:
    x = g[g.in_class]
    rows = []
    for (fam, mc), y in x.groupby(["family", "model_class"]):
        rows.append(dict(family=fam, model_class=mc, games=len(y), warned=int(y.warned.sum()),
                         status_warning=int(y.status_warning.sum()), max_s=float(y.s.max()),
                         max_s_D1=float(y.s_D1.max()), max_s_D2=float(y.s_D2.max()),
                         max_s_D1_stored_gap=float(y.s_D1_stored.max()),
                         warned_at_tenth=int((y.s > 0.1).sum()), max_rel_err=float(y.rel_err.max())))
    return pd.DataFrame(rows)


def table_c(g: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (fam, mc), y in g[~g.in_class].groupby(["family", "model_class"]):
        rho, lo, hi = W.spearman_ci(y.s, y.nmse)
        rho2, lo2, hi2 = W.spearman_ci(y.gap_lb, y.rel_err)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = y.rel_err / y.gap_lb
        ratio = ratio[np.isfinite(ratio)]
        w, u = y[y.warned], y[~y.warned]
        rows.append(dict(family=fam, model_class=mc, games=len(y), warned=int(y.warned.sum()),
                         rho_s_nmse=rho, rho_s_lo=lo, rho_s_hi=hi,
                         rho_gaplb_relerr=rho2, rho_gaplb_lo=lo2, rho_gaplb_hi=hi2,
                         rho_s_q=W.spearman(y.s, y.q), rho_s_a=W.spearman(y.s, y.a),
                         median_err_over_gap_lb=float(np.median(ratio)) if len(ratio) else np.nan,
                         median_rel_err_warned=float(w.rel_err.median()) if len(w) else np.nan,
                         median_rel_err_unwarned=float(u.rel_err.median()) if len(u) else np.nan,
                         median_rel_err=float(y.rel_err.median())))
    for fam in FAMILIES:
        y = g[g.family == fam]
        w, u = y[y.warned], y[~y.warned]
        rows.append(dict(family=fam, model_class="(all games)", games=len(y), warned=int(y.warned.sum()),
                         rho_s_nmse=W.spearman(y.s, y.nmse), rho_gaplb_relerr=W.spearman(y.gap_lb, y.rel_err),
                         median_rel_err_warned=float(w.rel_err.median()) if len(w) else np.nan,
                         median_rel_err_unwarned=float(u.rel_err.median()) if len(u) else np.nan,
                         median_rel_err=float(y.rel_err.median())))
    return pd.DataFrame(rows)


def table_deciles(g: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for fam in FAMILIES:
        y = g[g.family == fam].copy()
        y["decile"] = pd.qcut(y.rel_err.rank(method="first"), 10, labels=False) + 1
        for dcl, z in y.groupby("decile"):
            rows.append(dict(family=fam, decile=int(dcl), games=len(z), rel_err_min=float(z.rel_err.min()),
                             rel_err_max=float(z.rel_err.max()), share_warned=float(z.warned.mean()),
                             share_in_class=float(z.in_class.mean())))
    return pd.DataFrame(rows)


def sweep(g: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for fam in FAMILIES:
        y = g[g.family == fam]
        out = y[~y.in_class]
        for k in range(-2, 13):
            m = 10.0 ** k
            r = W.two_by_two(out.s > m, out.rel_err, 0.01)
            r10 = W.two_by_two(out.s > m, out.rel_err, 0.10)
            rows.append(dict(family=fam, multiplier=m, in_class_warned=int((y[y.in_class].s > m).sum()),
                             in_class_games=int(y.in_class.sum()), outside_games=len(out),
                             outside_warned=int((out.s > m).sum()),
                             sens_1pct=r["sensitivity"], spec_1pct=r["specificity"],
                             sens_10pct=r10["sensitivity"], spec_10pct=r10["specificity"]))
    return pd.DataFrame(rows)


def table_e(g: pd.DataFrame, k: int = 5) -> pd.DataFrame:
    rows = []
    for fam in FAMILIES:
        u = g[(g.family == fam) & ~g.warned].sort_values("rel_err", ascending=False).head(k)
        for r in u.itertuples():
            rows.append(dict(family=fam, setting=r.setting, model_class=r.model_class, instance=r.instance,
                             in_class=bool(r.in_class), rel_err=r.rel_err, s=r.s, q=r.q, a=r.a))
    # warned outside-class explanations with the SMALLEST statistic relative to their error
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- (e) a blind spot, made concrete
def spike_demo() -> pd.DataFrame:
    """The blind spot made concrete: in-class games (E3 poly2, bike_sharing,
    instances 0-4), changed ONLY on coalitions that the hybrid does not evaluate.  Two changes:
    (1) one coalition of size n/2 raised by c = v(N) - v(empty); (2) feature 0 given an extra effect
    c on every unevaluated coalition that contains it.  Every evaluated value, hence the estimate and
    every check, is unchanged; the exact values move."""
    rows = []
    n = W.E3_N["bike_sharing"]
    idx = np.arange(1 << n)
    for inst in range(5):
        t = np.load(os.path.join(W.E3_TABLES, W.stem("bike_sharing", "poly2", inst) + ".npy"))
        seen = []

        def rec(c, t=t):
            m = np.atleast_2d(np.asarray(c, bool)).astype(np.int64) @ (1 << np.arange(n))
            seen.append(m)
            return t[m]

        base = W.library_check(rec, n, seed=inst)
        evaluated = np.zeros(1 << n, bool)
        evaluated[np.concatenate(seen)] = True
        phi = phi_exact_table(t, n)
        c = float(t[-1] - t[0])
        rng = np.random.default_rng(inst)
        size = np.array([bin(i).count("1") for i in idx])
        cand = idx[(size == n // 2) & ~evaluated]
        changes = {"one coalition": np.isin(idx, rng.choice(cand, 1)),
                   "feature 0 on unevaluated coalitions": ((idx & 1) == 1) & ~evaluated}
        for name, mask in changes.items():
            t2 = t + c * mask
            after = W.library_check(W.LookupGame(t2, n), n, seed=inst)
            phi2 = phi_exact_table(t2, n)
            est = phi                                   # the hybrid's estimate: unchanged, and exact before
            rows.append(dict(game=W.stem("bike_sharing", "poly2", inst), change=name,
                             coalitions_changed=int(mask.sum()), evaluated_changed=int((mask & evaluated).sum()),
                             height=c, gap_before=base["gap"], gap_after=after["gap"], fired_before=base["fired"],
                             fired_after=after["fired"],
                             rel_err_after=float(np.linalg.norm(est - phi2) / np.linalg.norm(phi2))))
    return pd.DataFrame(rows)


def phi_exact_table(t: np.ndarray, n: int) -> np.ndarray:
    from math import factorial

    idx = np.arange(1 << n)
    size = np.array([bin(i).count("1") for i in idx])
    wt = np.array([factorial(k) * factorial(n - k - 1) / factorial(n) for k in range(n)])
    phi = np.zeros(n)
    for i in range(n):
        off = idx[(idx >> i) & 1 == 0]
        phi[i] = np.sum(wt[size[off]] * (t[off | (1 << i)] - t[off]))
    return phi


# --------------------------------------------------------------------------- tex
def fmt_frac(a: int, b: int) -> str:
    return f"{a:,}/{b:,}"


def table_tex(g: pd.DataFrame, sw: pd.DataFrame) -> str:
    lines = [r"\begin{tabular}{@{}lrrrrrrr@{}}", r"\toprule",
             r" & \multicolumn{2}{c}{inside the class} & \multicolumn{5}{c}{outside the class} \\",
             r"\cmidrule(lr){2-3}\cmidrule(l){4-8}",
             r"Family & warned & largest $s$ & smallest $s$ & err.\ $>1\%$ warned & err.\ $\le1\%$ warned & "
             r"err.\ $\le10\%$ warned & Spearman $\rho(s,\mathrm{err})$ \\", r"\midrule"]
    for fam in FAMILIES:
        y = g[g.family == fam]
        ins, out = y[y.in_class], y[~y.in_class]
        big, small, small10 = out[out.rel_err > 0.01], out[out.rel_err <= 0.01], out[out.rel_err <= 0.10]
        rhos = [W.spearman(z.s, z.nmse) for _, z in out.groupby("model_class")]
        rhos = [r for r in rhos if np.isfinite(r)]
        rr = f"${min(rhos):+.2f}$ to ${max(rhos):+.2f}$" if rhos else "--"
        ms = f"{ins.s.max():.2f}" if len(ins) else "--"
        lo = float(out.s.min())
        e = int(np.floor(np.log10(lo)))
        m = int(round(lo / 10 ** e))
        if m == 10:
            m, e = 1, e + 1
        mn = f"{lo:.1f}" if lo < 10 else f"${m}\\cdot10^{{{e}}}$"
        lines.append(f"{FAMILY_NAME[fam]} & {fmt_frac(int(ins.warned.sum()), len(ins)) if len(ins) else '--'} & {ms} & {mn} & "
                     f"{fmt_frac(int(big.warned.sum()), len(big))} & {fmt_frac(int(small.warned.sum()), len(small))} & "
                     f"{fmt_frac(int(small10.warned.sum()), len(small10))} & {rr} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def main() -> int:
    os.makedirs(W.RESULTS, exist_ok=True)
    g = all_games()
    g.to_csv(os.path.join(W.RESULTS, "games.csv"), index=False)
    ta = pd.concat([table_a(g, m) for m in (1.0, 0.1, 10.0)], ignore_index=True)
    ta.to_csv(os.path.join(W.RESULTS, "table_a.csv"), index=False)
    tb = table_b(g)
    tb.to_csv(os.path.join(W.RESULTS, "table_b.csv"), index=False)
    tc = table_c(g)
    tc.to_csv(os.path.join(W.RESULTS, "table_c.csv"), index=False)
    td = table_deciles(g)
    td.to_csv(os.path.join(W.RESULTS, "table_d_deciles.csv"), index=False)
    sw = sweep(g)
    sw.to_csv(os.path.join(W.RESULTS, "sweep.csv"), index=False)
    te = table_e(g)
    te.to_csv(os.path.join(W.RESULTS, "table_e.csv"), index=False)
    sp = spike_demo()
    sp.to_csv(os.path.join(W.RESULTS, "spike.csv"), index=False)
    with open(os.path.join(W.RESULTS, "table_warning.tex"), "w") as fh:
        fh.write("% Item W (experiments/rev/W_warning/analyze.py). Warned = check D1 or D2 fired; s = check\n"
                 "% statistic over its threshold; err = relative error sqrt(nmse) of the raw values.\n")
        fh.write(table_tex(g, sw))
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(ta[(ta.error == "rel_err")].to_string(index=False))
    print(tb.to_string(index=False))
    print(tc.to_string(index=False))
    print(td.to_string(index=False))
    print(sw.to_string(index=False))
    print(te.to_string(index=False))
    print(sp.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
