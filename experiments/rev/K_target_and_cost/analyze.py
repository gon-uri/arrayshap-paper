"""Item K analysis: tables and summary.md from the collected unit files (re-runnable).

    .venv/bin/python experiments/rev/K_target_and_cost/collect.py
    .venv/bin/python experiments/rev/K_target_and_cost/analyze.py

Rules:
* medians of nmse are lower medians with a percentile bootstrap of the lower median;
  every nmse comes with its relative error sqrt(nmse);
* verdicts (K1c) by the interval rule on
  log10(nmse_target other / nmse_target P0) (positive: the hybrid with 20 rows is more accurate),
  floor 1e-16, sensitivity 1e-12; sign test + Holm next to it;
* across settings: counts and ranges of per-setting medians only (no pooled interval
  is formed here.
Outputs: results/k1a_settings.csv, k1b_table.csv, k1c_policies.csv, k1c_verdicts.csv,
k2_table.csv, summary.md.
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import klib as K  # noqa: E402

SEED = 20261114
FLOORS = (1e-16, 1e-12)


def S2():
    import e2_summarize

    return e2_summarize


def read(name: str) -> pd.DataFrame | None:
    p = os.path.join(K.RESULTS, name)
    return pd.read_csv(p, low_memory=False) if os.path.exists(p) else None


def fmt(x, digits=2) -> str:
    if x is None or not np.isfinite(x):
        return "n/a"
    return f"{x:.{digits}g}" if abs(x) >= 1e-3 or x == 0 else f"{x:.{digits}e}"


def nm(x) -> str:
    """nmse with its relative error."""
    if x is None or not np.isfinite(x):
        return "n/a"
    if x < K.FLOOR:
        return "exact (<1e-16)"
    return f"{x:.2e} (rel. {np.sqrt(x):.2e})"


def verdict(lo: float, hi: float) -> str:
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return "n/a"
    return "better" if lo > 0 else "worse" if hi < 0 else "not distinguished"


# =========================================================================== K1a
def k1a_settings(d: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    rows = []
    for (fam, ds, model, n), g in d.groupby(["family", "dataset", "model", "n"]):
        ok = g[(g.refused == 0) & (g.get("small_norm", 0) == 0)] if "small_norm" in g else g[g.refused == 0]
        n_ref = int(g.refused.sum())
        r = dict(family=fam, dataset=ds, model=model, n=n, N=int(ok.N.iloc[0]) if len(ok) else np.nan,
                 n_instances=len(ok), refused=n_ref, evaluable=int(n_ref <= K.MAX_REFUSED))
        for col in ["s2", "F", "nmse_paper20", "exp_nmse20", "R20", "R20_paper", "B_match", "nmse_hyb"] + \
                [f"Bstar_{t:.0e}" for t in K.TAUS]:
            if col in ok:
                m, lo, hi = K.boot_lower_median(ok[col].to_numpy(dtype=float), rng)
                r[col], r[col + "_lo"], r[col + "_hi"] = m, lo, hi
        for t in K.TAUS:
            r[f"tau_above_floor_{t:.0e}"] = int(t > r.get("F", np.nan)) if np.isfinite(r.get("F", np.nan)) else np.nan
        r["frac_hyb_below_floor"] = float(ok.hyb_below_floor.mean()) if "hyb_below_floor" in ok else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


# =========================================================================== K1b
def k1b_table(calls: pd.DataFrame) -> pd.DataFrame:
    S = S2()
    rng = np.random.default_rng(SEED + 1)
    d = calls[(calls.part == "K1b") & calls.status.astype(str).str.startswith("ok")]
    rows = []
    for (ds, model, method), g in d.groupby(["dataset", "model", "method"]):
        base = g[g.policy == "paper20"].set_index("instance")
        for tag in sorted(set(g.policy) - {"paper20"}):
            o = g[g.policy == tag].set_index("instance")
            j = base[["nmse", "nmse_target"]].join(o[["nmse", "nmse_target"]], rsuffix="_B", how="inner").dropna(
                subset=["nmse", "nmse_B"])
            lr = np.log10(np.maximum(j.nmse_B, K.FLOOR) / np.maximum(j.nmse, K.FLOOR))
            med, lo, hi = S.boot_median(lr.to_numpy(), rng)
            rows.append(dict(dataset=ds, model=model, method=method, B=tag, n_pairs=len(j),
                             nmse_B20=K.lower_median(j.nmse), nmse_B=K.lower_median(j.nmse_B),
                             nmse_target_B20=K.lower_median(j.nmse_target), nmse_target_B=K.lower_median(j.nmse_target_B),
                             median_log10_ownB_over_own20=med, ci_lo=lo, ci_hi=hi))
    return pd.DataFrame(rows)


# =========================================================================== K1c
def k1c_tables(calls: pd.DataFrame):
    S = S2()
    rng = np.random.default_rng(SEED + 2)
    d = calls[(calls.part == "K1c") & calls.policy.astype(str).str.match(r"^P\d$")].copy()
    ok = d[d.status.astype(str).str.startswith("ok") & np.isfinite(d.nmse_target.astype(float))]
    pi = ok.groupby(["dataset", "model", "n", "policy", "instance"], as_index=False).agg(
        nmse_target=("nmse_target", "mean"), method=("method", "first"), bg_size=("bg_size", "first"),
        predictions=("predictions", "median"), n_draws=("draw", "nunique"))
    pol_rows, ver_rows = [], []
    for (ds, model, n), g in pi.groupby(["dataset", "model", "n"]):
        meds = {}
        for pol, h in g.groupby("policy"):
            m, lo, hi = K.boot_lower_median(h.nmse_target.to_numpy(), rng)
            meds[pol] = m
            pol_rows.append(dict(dataset=ds, model=model, n=n, policy=pol, method=h.method.iloc[0],
                                 bg_size=h.bg_size.iloc[0], median_predictions=h.predictions.median(),
                                 n_instances=len(h), median_nmse_target=m, ci_lo=lo, ci_hi=hi,
                                 rel_err=np.sqrt(m) if np.isfinite(m) else np.nan))
        skipped = d[(d.dataset == ds) & (d.model == model) & ~d.status.astype(str).str.startswith("ok")]
        for pol, h in skipped.groupby("policy"):
            pol_rows.append(dict(dataset=ds, model=model, n=n, policy=pol, method=h.method.iloc[0],
                                 n_instances=0, status=str(h.status.iloc[0]), n_skipped_rows=len(h)))
        p0 = g[g.policy == "P0"].set_index("instance").nmse_target
        others = {p: v for p, v in meds.items() if p != "P0" and np.isfinite(v)}
        best = min(others, key=others.get) if others else ""
        for pol in sorted(others) + (["best:" + best] if best else []):
            name = pol.split(":")[-1]
            o = g[g.policy == name].set_index("instance").nmse_target
            rec = dict(dataset=ds, model=model, n=n, comparator=pol, comparator_method=g[g.policy == name].method.iloc[0])
            for fl in FLOORS:
                c = S.compare(p0, o, rng, floor=fl)          # log10(other / P0): positive = P0 better
                tag = "" if fl == FLOORS[0] else "_floor1e-12"
                rec.update({f"median_log10_ratio{tag}": c["median_log10_ratio"], f"ci_lo{tag}": c["ci_lo"],
                            f"ci_hi{tag}": c["ci_hi"], f"verdict{tag}": verdict(c["ci_lo"], c["ci_hi"])})
                if not tag:
                    rec.update(n_pairs=c["n_pairs"], frac_won=c["frac_won"], frac_lost=c["frac_lost"],
                               sign_p=c["sign_p"], bound=c["bound"])
            ver_rows.append(rec)
    ver = pd.DataFrame(ver_rows)
    if len(ver):
        for comp_kind in ("best", "named"):
            sel = ver.comparator.str.startswith("best:") if comp_kind == "best" else ~ver.comparator.str.startswith("best:")
            if comp_kind == "best":
                ver.loc[sel, "sign_p_holm"] = S.holm(ver.loc[sel, "sign_p"].to_numpy())
            else:
                for pol, idx in ver[sel].groupby("comparator").groups.items():
                    ver.loc[idx, "sign_p_holm"] = S.holm(ver.loc[idx, "sign_p"].to_numpy())
    return pd.DataFrame(pol_rows), ver


# =========================================================================== K2
def k2_table(k2: pd.DataFrame) -> pd.DataFrame:
    # batch-study rows carry rep = number of repetitions; they are not timing repetitions (code
    # and are tabulated by k2_batch_table
    k2 = k2[~k2.method.astype(str).str.startswith("batch_study")]
    t = k2[(k2.rep >= 1) & k2.status.astype(str).str.startswith("ok")]
    # repetition 0 (discarded from the medians) includes one-off costs such as building and caching
    # the mother array (designs._oa5_mother is lru-cached); reported as a descriptive column
    t0 = k2[(k2.rep == 0) & k2.status.astype(str).str.startswith("ok")].groupby(
        ["dataset", "model", "method", "budget_tag", "policy"]).seconds_total.median().rename("seconds_total_rep0")
    per = t.groupby(["dataset", "model", "n", "method", "budget_tag", "policy", "instance"], as_index=False).agg(
        seconds_total=("seconds_total", "median"), seconds_model=("seconds_model", "median"),
        seconds_estimator=("seconds_estimator", "median"), n_distinct=("n_distinct", "median"),
        nmse=("nmse", "first"), rep_ratio=("seconds_total", lambda s: s.max() / max(s.min(), 1e-12)),
        n_reps=("rep", "nunique"))
    mem = k2[(k2.rep == -1)].groupby(["dataset", "model", "method", "budget_tag", "policy", "instance"]).agg(
        peak_rss_mb=("peak_rss_mb", "first"), mem_method=("mem_method", "first"))
    heap = k2[(k2.rep == -2)].groupby(["dataset", "model", "method", "budget_tag", "policy"]).pyheap_peak_mb.max()
    per = per.join(mem, on=["dataset", "model", "method", "budget_tag", "policy", "instance"])
    rows = []
    for key, g in per.groupby(["dataset", "model", "n", "method", "budget_tag", "policy"]):
        r = dict(zip(["dataset", "model", "n", "method", "budget_tag", "evaluation"], key), n_instances=len(g))
        for c in ("seconds_total", "seconds_model", "seconds_estimator", "peak_rss_mb", "n_distinct"):
            r[c], r[c + "_min"], r[c + "_max"] = g[c].median(), g[c].min(), g[c].max()
        r["estimator_over_model"] = r["seconds_estimator"] / max(r["seconds_model"], 1e-12)
        r["max_repeat_ratio"] = g.rep_ratio.max()
        r["median_nmse"] = g.nmse.median()
        r["median_rel_err"] = np.sqrt(r["median_nmse"]) if np.isfinite(r["median_nmse"]) else np.nan
        r["mem_method"] = ",".join(sorted(set(g.mem_method.dropna().astype(str))))
        r["python_heap_peak_mb"] = heap.get(key[:2] + key[3:], np.nan)
        r["seconds_total_rep0_median"] = t0.get(key[:2] + key[3:], np.nan)
        rows.append(r)
    return pd.DataFrame(rows)


def k2_batch_table(k2: pd.DataFrame) -> pd.DataFrame:
    b = k2[k2.method.astype(str).str.startswith("batch_study") & k2.status.astype(str).str.startswith("ok")]
    return b[["dataset", "model", "n", "instance", "method", "budget", "rep", "seconds_model"]].rename(
        columns={"budget": "batch_size", "rep": "n_repetitions", "seconds_model": "model_seconds_per_coalition"})


# =========================================================================== the fixed sentence
def template(ev: pd.DataFrame, label: str) -> str:
    """Fixed sentence, filled with ranges over the settings of
    ``ev`` (per-setting lower medians; ranges, no pooled interval)."""
    def rng_(c, d=2):
        x = ev[c].to_numpy(dtype=float)
        x = x[np.isfinite(x)]
        return (fmt(x.min(), d), fmt(x.max(), d)) if len(x) else ("n/a", "n/a")

    b = {t: rng_(f"Bstar_{t:.0e}", 3) for t in K.TAUS}
    r20 = ev.dropna(subset=["R20"]) if "R20" in ev else ev.iloc[0:0]
    lb = " (lower bounds where the hybrid's error is below the floor 1e-16)" if len(r20) and \
        (r20.frac_hyb_below_floor >= 0.5).any() else ""
    Ns = sorted({int(v) for v in ev.N.dropna()})
    return (f"[{label}] Against the full training set as background (N = {', '.join(map(str, Ns))} rows), a background "
            f"of B rows drawn without replacement contributes an nmse of s2 (N-B)/(B(N-1)), with s2 between "
            f"{rng_('s2')[0]} and {rng_('s2')[1]} (median over the explanations of each setting). It falls below 1e-2 "
            f"at about {b[1e-2][0]}-{b[1e-2][1]} rows, 1e-4 at about {b[1e-4][0]}-{b[1e-4][1]} and 1e-6 at about "
            f"{b[1e-6][0]}-{b[1e-6][1]} rows. With the paper's 20 rows it is "
            + (f"{fmt(r20.R20.min())} to {fmt(r20.R20.max())} times the hybrid's error at its budget{lb}"
               if len(r20) else "(no hybrid comparison in these settings)")
            + f". The training set itself pins down the explanation for further data only to about F = s2/N, between "
            f"{rng_('F')[0]} and {rng_('F')[1]}. The rules' accuracy beyond the background term is meaningful for a "
            f"fixed reference set (the explained game is then the target, as in audits that must be reproducible, or "
            f"with deterministic removal as for images and text) and not for an explanation against the training-set "
            f"background unless B is at least B_match"
            + (f" ({fmt(r20.B_match.min(), 3)} to {fmt(r20.B_match.max(), 3)} rows)." if len(r20) else "."))


# =========================================================================== summary
def write(df: pd.DataFrame, name: str) -> None:
    p = os.path.join(K.RESULTS, name)
    tmp = f"{p}.tmp{os.getpid()}"
    df.to_csv(tmp, index=False)
    os.replace(tmp, p)


def summary(st: pd.DataFrame | None, mc: pd.DataFrame | None, k1b: pd.DataFrame | None,
            pols: pd.DataFrame | None, ver: pd.DataFrame | None, k2t: pd.DataFrame | None,
            inst: pd.DataFrame | None) -> str:
    L = ["# Item K: summary", "",
         "Generated by analyze.py from results/units (re-runnable). Target `train_full` = the game on all N "
         "training rows. nmse values are lower medians over instances, with the relative error sqrt(nmse).", ""]
    L += ["## Primary outcome", ""]
    if st is None or not len(st):
        L += ["No K1a unit has run yet.", ""]
    else:
        for fam, g in st.groupby("family"):
            ev = g[g.evaluable == 1]
            L.append(f"**{fam}** ({len(g)} settings, {len(ev)} evaluable): s2 between {fmt(ev.s2.min())} and "
                     f"{fmt(ev.s2.max())} (median over the instances of each setting); F = s2/N between "
                     f"{fmt(ev.F.min())} and {fmt(ev.F.max())}.")
            for t in K.TAUS:
                c = f"Bstar_{t:.0e}"
                L.append(f"- B*({t:.0e}) (FPC, against train_full): {fmt(ev[c].min(), 3)} to {fmt(ev[c].max(), 3)} rows; "
                         f"tau above the floor F in {int(ev[f'tau_above_floor_{t:.0e}'].sum())} of {len(ev)} settings.")
            r = ev.dropna(subset=["R20"]) if "R20" in ev else ev.iloc[0:0]
            if len(r):
                L.append(f"- R20 (expected background error of 20 rows / hybrid's own-game error, a ratio, not a sum): "
                         f"{fmt(r.R20.min())} to {fmt(r.R20.max())} over {len(r)} settings; R20_paper "
                         f"{fmt(r.R20_paper.min())} to {fmt(r.R20_paper.max())}; B_match {fmt(r.B_match.min(), 3)} "
                         f"to {fmt(r.B_match.max(), 3)} rows. Settings whose hybrid median is below the floor 1e-16: "
                         f"ratios there are lower bounds.")
            L.append("")
            L.append("Fixed sentence: " + template(ev, fam))
            L.append("")
        cols = ["family", "dataset", "model", "n", "N", "n_instances", "refused", "s2", "F", "nmse_paper20"] + \
            [f"Bstar_{t:.0e}" for t in K.TAUS] + ["R20", "R20_paper", "B_match", "nmse_hyb"]
        L += ["Every setting (lower medians over instances; intervals in results/k1a_settings.csv):", "",
              "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        for _, r in st.sort_values(["family", "n", "dataset", "model"]).iterrows():
            L.append("| " + " | ".join(str(r[c]) if c in ("family", "dataset", "model", "n", "N", "n_instances", "refused")
                                       else (nm(r[c]) if c in ("nmse_paper20", "nmse_hyb") else fmt(r.get(c, np.nan), 3))
                                       for c in cols) + " |")
        L += ["", "For trees the per-row exact values are cheap (all training rows in seconds), so the allocation "
              "question of K1c is empty for trees: the best practice there is exact interventional values on all rows.", ""]
    L += ["## Secondary outcomes", ""]
    if mc is not None and len(mc):
        dis = mc[(mc.mc_deterministic == 0) & (mc.mc_agree == 0)]
        L.append(f"(i) Monte Carlo vs analytic (FPC): {len(mc[mc.mc_deterministic == 0]) - len(dis)} of "
                 f"{len(mc[mc.mc_deterministic == 0])} (setting, instance, B) cells within 3 MC standard errors; "
                 f"{len(dis)} outside (expected about 0.3% by chance; listed in results/k1a_mc.csv, not fixed).")
        q = mc[mc.mc_deterministic == 0].groupby("B").agg(two_median=("two_median", "median"), two_p90=("two_p90", "median"))
        L.append("(ii) Two-draw nmse, median over instances and settings of the per-instance median / 90th percentile: " +
                 "; ".join(f"B={b}: {nm(r.two_median)} / {nm(r.two_p90)}" for b, r in q.iterrows()))
        L.append("")
    if k1b is not None and len(k1b):
        L.append("(iii) K1b: per setting and method, log10(own-game nmse at B / at B = 20), median and interval in "
                 "results/k1b_table.csv.")
    if inst is not None and "repro_ok" in inst:
        rp = inst.dropna(subset=["repro_ok"])
        L.append(f"(v) Reproduction of the stored B = 20 hybrid nmse (instance 0 rerun): {int(rp.repro_ok.sum())} of "
                 f"{len(rp)} instances within 1e-10 relative (or both below 1e-16).")
    if ver is not None and len(ver):
        b = ver[ver.comparator.str.startswith("best:")]
        Z = len(b)
        Y = int((b.verdict == "worse").sum())
        L.append(f"(iv) K1c: at the hybrid's prediction budget with 20 rows, the best other policy (chosen after the fact) "
                 f"had a lower error against the training-set background than the hybrid with 20 rows in {Y} of {Z} "
                 f"settings (bootstrap interval rule; 'better' for the hybrid in "
                 f"{int((b.verdict == 'better').sum())}, not distinguished in {int((b.verdict == 'not distinguished').sum())}). "
                 + ("Y >= Z/2: the practice section must state that the hybrid's accuracy pays only when the background "
                    "is fixed." if Z and Y >= Z / 2 else ""))
        L.append("Per named policy: results/k1c_verdicts.csv (orientation log10(other / P0), positive: P0 more accurate).")
    L += ["", "## Cost (time and memory)", ""]
    if k2t is None or not len(k2t):
        L += ["No K2 unit has run yet (K2 runs as one sequential job on an exclusive node, job_k2.sh)."]
    else:
        L += ["For these model classes exact algorithms are cheaper; the table describes black-box use. "
              "Times: median over instances of the median of repetitions 1-4 (repetition 0 discarded); peak memory = "
              "child peak RSS minus RSS before the call; Python-heap peak (tracemalloc) only on instance 0. "
              "Full table: results/k2_table.csv."]
    L += ["", "## Failed or refused calls", ""]
    ref = read("refused.csv")
    L.append(f"{0 if ref is None else len(ref)} refused games (results/refused.csv).")
    L += ["", "## Notes", "",
          "None.", "",
          "## Reporting notes", "",
          "- K1 estimator calls (K1b/K1c) record time as diagnostics only (pool workers run concurrently); no K1 time "
          "enters the paper.", ""]
    return "\n".join(L)


def main() -> int:
    inst = read("k1a_instances.csv")
    mc = read("k1a_mc.csv")
    calls = read("calls.csv")
    k2 = read("k2_rows.csv")
    st = k1a_settings(inst) if inst is not None else None
    if st is not None:
        write(st, "k1a_settings.csv")
    k1b = pols = ver = k2t = None
    if calls is not None and len(calls):
        k1b = k1b_table(calls)
        write(k1b, "k1b_table.csv")
        pols, ver = k1c_tables(calls)
        write(pols, "k1c_policies.csv")
        write(ver, "k1c_verdicts.csv")
    if k2 is not None and len(k2):
        k2t = k2_table(k2)
        write(k2t, "k2_table.csv")
        write(k2_batch_table(k2), "k2_batch_study.csv")
    txt = summary(st, mc, k1b, pols, ver, k2t, inst)
    p = os.path.join(K.RESULTS, "summary.md")
    with open(p + ".tmp", "w") as fh:
        fh.write(txt)
    os.replace(p + ".tmp", p)
    print(f"wrote {os.path.relpath(p, K.ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
