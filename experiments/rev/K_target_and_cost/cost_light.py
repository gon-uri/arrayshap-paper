"""Light cost table: time and memory of the methods from what
the large-feature runs already recorded.  No new model call.

    .venv/bin/python experiments/rev/K_target_and_cost/cost_light.py

Sources (read only, paths relative to the project root):
* experiments/rev/C_kernel_large/results/units/*.csv   item C: SVM (product-form evaluation) and
  block-additive MLP (block lookup tables), n = 30, 79, 101; per call: seconds, seconds_model,
  seconds_estimator, model_calls, maxrss_mb, threads (light / kadd units 1 thread, heavy units 8).
* experiments/rev/D_baselines_large/results/units/*.csv item D: trees (xgb2/3/4/6, rf); D1
  (OddSHAP-eta5, SVARM) and D2 (kADD-SHAP-3) at n = 79, 101 at the rule budgets; D3S at n = 30 on a
  grid (100n = 3000, 0.7 % above the hybrid's 2978); per call: seconds, eval_seconds,
  estimator_seconds, maxrss_mb, threads (1).
* experiments/rev/cluster/logs/pool_*.csv   per unit: host, start, end, wall_seconds, peak_rss_gb.
* experiments/results/e2/all_rows.csv        trees on the shared laptop (5-7 concurrent workers,
  1 thread each); seconds of the whole call only.  Kept apart from the cluster numbers.

Memory.  maxrss_mb of a row is the high-water mark of the unit's process at the end of the call
(ru_maxrss): it contains imports, the model, the game and every earlier call of the same unit.  It
is an upper bound on the process peak during the call, and equals it when the call raised the mark
(column `mem_exact_share`).  It is never a memory increment of the method alone.

Outputs (results/): COST_LIGHT.md, table_cost_light.tex, cost_light_rows.csv (aggregated cells),
cost_light_units.csv (unit-level wall time, peak and node load).
"""
from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
REV = os.path.join(ROOT, "experiments", "rev")
OUT = os.path.join(HERE, "results")

NS = {30: "breast_cancer", 79: "nhanesi", 101: "communities_and_crime"}
RULE_ORDER = ["hermite(1,1)", "hermite(2,1)", "hermite(2,2)", "hermite(3,2)", "simpson_oa", "ffd_rd", "hybrid"]
RULE_LABEL = {"hermite(1,1)": "H(1,1)", "hermite(2,1)": "H(2,1)", "hermite(2,2)": "H(2,2)",
              "hermite(3,2)": "H(3,2)", "simpson_oa": "Simpson-OA", "ffd_rd": "FFD-RD", "hybrid": "hybrid"}
BASE_ORDER = ["KernelSHAP", "LeverageSHAP", "kADDSHAP-2", "kADDSHAP-2-unpaired", "kADDSHAP-3", "PolySHAP-3",
              "OddSHAP", "OddSHAP-eta5", "RegressionMSR", "Permutation", "PermutationAntithetic", "SVARM"]
TREES = ["xgb2", "xgb3", "xgb4", "xgb6", "rf"]


def rel(p: str) -> str:
    return os.path.relpath(p, ROOT)


# =========================================================================== reading
def read_units(folder: str) -> pd.DataFrame:
    frames = []
    for f in sorted(glob.glob(os.path.join(folder, "*.csv"))):
        d = pd.read_csv(f, low_memory=False)
        d["row_in_unit"] = np.arange(len(d))
        d["unit_file"] = os.path.basename(f)[:-4]
        frames.append(d)
    d = pd.concat(frames, ignore_index=True)
    # did the call raise the process high-water mark? then maxrss_mb is the call's own process peak
    d["maxrss_mb"] = pd.to_numeric(d["maxrss_mb"], errors="coerce")
    prev = d.groupby("unit_file")["maxrss_mb"].transform(lambda s: s.ffill().shift(1).cummax())
    d["mem_raised"] = (d["maxrss_mb"] > prev) | (prev.isna() & d["maxrss_mb"].notna())
    d.loc[d["row_in_unit"] == 0, "mem_raised"] = True   # first call: the mark includes setup only
    return d


def tags(s) -> list[str]:
    return str(s).split("|")


def pool_logs() -> pd.DataFrame:
    frames = [pd.read_csv(f) for f in sorted(glob.glob(os.path.join(REV, "cluster", "logs", "pool_*.csv")))]
    p = pd.concat(frames, ignore_index=True)
    p = p[p["start"].notna() & p["end"].notna()].copy()
    # node labels instead of machine names (project rule: no machine names in files)
    p["host"] = p["host"].map({h: f"node {chr(65 + i)}" for i, h in enumerate(sorted(p["host"].dropna().unique()))})
    # load of the node during a unit: time-weighted sum of the declared threads of the OTHER units of
    # this project running on the same host (all pool jobs, all attempts); other users are not seen
    p["other_threads"] = np.nan
    p["other_units"] = np.nan
    for host, g in p.groupby("host"):
        s, e, th = g["start"].to_numpy(), g["end"].to_numpy(), g["threads"].fillna(1).to_numpy()
        for idx, (a, b) in zip(g.index, zip(s, e)):
            dur = max(b - a, 1e-9)
            ov = np.clip(np.minimum(e, b) - np.maximum(s, a), 0, None) / dur
            ov[g.index.get_loc(idx)] = 0.0
            p.at[idx, "other_threads"] = float((ov * th).sum())
            p.at[idx, "other_units"] = float(ov.sum())
    return p


# =========================================================================== aggregation
def q(x: pd.Series) -> tuple[float, float, float]:
    x = pd.to_numeric(x, errors="coerce").dropna().to_numpy()
    if len(x) == 0:
        return (np.nan, np.nan, np.nan)
    return (float(np.median(x)), float(np.percentile(x, 10)), float(np.percentile(x, 90)))


def cell(rows: pd.DataFrame, model_col: str, est_col: str) -> dict:
    """Per explanation (instance): mean over seeds of the times and evaluations, max of the memory;
    then median, 10th and 90th percentile over explanations."""
    g = rows.groupby("instance")
    per = pd.DataFrame({
        "n_distinct": g["n_distinct"].mean(),
        "model_s": g[model_col].mean(),
        "est_s": g[est_col].mean(),
        "total_s": g["seconds"].mean(),
        "mem_mb": g["maxrss_mb"].max(),
    })
    out = dict(explanations=len(per), calls=len(rows), threads=",".join(str(int(t)) for t in sorted(rows["threads"].dropna().unique())),
               mem_exact_share=float(rows["mem_raised"].mean()))
    for c in per.columns:
        out[c], out[c + "_p10"], out[c + "_p90"] = q(per[c])
    return out


def c_table(c: pd.DataFrame) -> pd.DataFrame:
    recs = []
    for n, ds in NS.items():
        for model in ["svm", "block_mlp"]:
            g = c[(c["dataset"] == ds) & (c["model"] == model)]
            hyb = g[(g["method"] == "hybrid") & g["status"].str.startswith("ok")]
            hb = int(hyb["budget"].median())
            for rule in RULE_ORDER:
                r = g[(g["method"] == rule)]
                ok = r[r["status"].str.startswith("ok")]
                rec = dict(source="C", machine="cluster", n=n, model=model, method=RULE_LABEL[rule], kind="rule",
                           at="own budget", budget=float(ok["budget"].median()) if len(ok) else np.nan,
                           status=";".join(sorted(r["status"].unique())))
                if len(ok):
                    rec.update(cell(ok, "seconds_model", "seconds_estimator"))
                recs.append(rec)
            for b in BASE_ORDER:
                r = g[(g["method"] == b) & g["budget_tag"].map(lambda t: "hybrid" in tags(t))]
                ok = r[r["status"] == "ok"]
                rec = dict(source="C", machine="cluster", n=n, model=model, method=b, kind="baseline",
                           at="hybrid budget", budget=hb, status=";".join(sorted(r["status"].unique())) or "not in pool")
                if len(ok):
                    rec.update(cell(ok, "seconds_model", "seconds_estimator"))
                recs.append(rec)
    return pd.DataFrame(recs)


def d_table(d: pd.DataFrame) -> pd.DataFrame:
    recs = []
    for n, ds in [(79, "nhanesi"), (101, "communities_and_crime")]:
        for model in TREES + ["all trees"]:
            g = d[(d["dataset"] == ds) & d["part"].isin(["D1", "D2"])]
            if model != "all trees":
                g = g[g["model"] == model]
            for m in ["OddSHAP-eta5", "SVARM", "kADDSHAP-3"]:
                r = g[(g["method"] == m) & (g["budget_tag"] == "hybrid") & (g["status"] == "ok")]
                if model == "all trees":
                    r = r.assign(instance=r["model"] + "_" + r["instance"].astype(str))
                rec = dict(source="D", machine="cluster", n=n, model=model, method=m, kind="baseline",
                           at="hybrid budget", budget=float(r["budget"].median()))
                rec.update(cell(r, "eval_seconds", "estimator_seconds"))
                recs.append(rec)
    # n = 30 on the grid budget 100n = 3000 (the hybrid's budget is 2978)
    g = d[(d["dataset"] == "breast_cancer") & (d["part"] == "D3S") & (d["budget_tag"] == "grid:100n")]
    for model in TREES + ["all trees"]:
        gg = g if model == "all trees" else g[g["model"] == model]
        for m in BASE_ORDER:
            r = gg[(gg["method"] == m) & (gg["status"] == "ok")]
            if not len(r):
                continue
            if model == "all trees":
                r = r.assign(instance=r["model"] + "_" + r["instance"].astype(str))
            rec = dict(source="D3S", machine="cluster", n=30, model=model, method=m, kind="baseline",
                       at="100n = 3000", budget=3000.0)
            rec.update(cell(r, "eval_seconds", "estimator_seconds"))
            recs.append(rec)
    return pd.DataFrame(recs)


def e2_table(e: pd.DataFrame) -> pd.DataFrame:
    recs = []
    for n, ds in NS.items():
        g = e[e["dataset"] == ds]
        for model in TREES:
            gm = g[g["model"] == model]
            for rule in RULE_ORDER:
                r = gm[(gm["method"] == rule) & gm["status"].str.startswith("ok")]
                if len(r):
                    recs.append(dict(n=n, model=model, method=RULE_LABEL[rule], kind="rule", at="own budget",
                                     budget=float(r["budget"].median()), **dict(zip(["total_s", "total_s_p10", "total_s_p90"],
                                                                                   q(r.groupby("instance")["seconds"].mean())))))
            for b in BASE_ORDER:
                r = gm[(gm["method"] == b) & (gm["budget_tag"] == "hybrid") & (gm["status"] == "ok")]
                if len(r):
                    recs.append(dict(n=n, model=model, method=b, kind="baseline", at="hybrid budget",
                                     budget=float(r["budget"].median()), **dict(zip(["total_s", "total_s_p10", "total_s_p90"],
                                                                                   q(r.groupby("instance")["seconds"].mean())))))
    t = pd.DataFrame(recs)
    t["source"], t["machine"] = "E2", "laptop"
    return t


def units_table(c: pd.DataFrame, d: pd.DataFrame, p: pd.DataFrame) -> pd.DataFrame:
    p = p[p["item"].isin(["C_kernel_large", "D_baselines_large"])].copy()
    p = p.sort_values("end").groupby("unit").tail(1)          # last attempt of each unit
    p = p[p["outcome"] == "ok"]
    meta = pd.concat([c[["unit_file", "dataset", "model"]].drop_duplicates("unit_file"),
                      d[["unit_file", "dataset", "model", "part"]].drop_duplicates("unit_file")])
    meta["n"] = meta["dataset"].map({v: k for k, v in NS.items()})
    p = p.merge(meta, left_on="unit", right_on="unit_file", how="inner")
    p = p[p["part"] != "D3L"]        # D3 above the hybrid's budget: 90 of 93 units skipped at once; reported apart
    p["part"] = np.where(p["item"] == "C_kernel_large", p["unit"].str.split("__").str[-1], p["part"])
    p["family"] = np.where(p["model"].isin(TREES), "trees", p["model"])
    recs = []
    for (item, part, fam, n), g in p.groupby(["item", "part", "family", "n"]):
        rec = dict(item=item, part=part, family=fam, n=int(n), units=len(g), threads=int(g["threads"].median()),
                   hosts=",".join(sorted(g["host"].unique())))
        for col, name in [("wall_seconds", "wall_s"), ("peak_rss_gb", "peak_gb"), ("other_threads", "other_threads")]:
            rec[name], rec[name + "_p10"], rec[name + "_p90"] = q(g[col])
        recs.append(rec)
    return pd.DataFrame(recs)


# =========================================================================== formatting
def f(x, digits=2) -> str:
    if x is None or not np.isfinite(x):
        return "--"
    if x == 0:
        return "0"
    if abs(x) >= 10:
        return f"{x:,.0f}"
    return f"{x:.{digits}g}" if abs(x) >= 1e-3 else f"{x:.1e}"


def fq(r, key, digits=2) -> str:
    if not np.isfinite(r.get(key, np.nan)):
        return "--"
    return f"{f(r[key], digits)} [{f(r[key + '_p10'], digits)}, {f(r[key + '_p90'], digits)}]"


def fi(x) -> str:
    return "--" if not np.isfinite(x) else f"{x:,.0f}"


def md_c(t: pd.DataFrame, model: str) -> str:
    lines = ["| n | method | at | evaluations | model s | estimator s | process peak MB | threads | peak = own call |",
             "|---|---|---|---|---|---|---|---|---|"]
    for _, r in t[t["model"] == model].iterrows():
        if not np.isfinite(r.get("est_s", np.nan)):
            why = {"skipped:evaluations>60000": "skipped: above the harness's cap of 60,000 evaluations",
                   "skipped:equals_paired_KernelSHAP_when_determined": "skipped: same estimator as KernelSHAP at n > 30",
                   "not in pool": "not run: dense p x p matrix of 54 / 236 GB as shipped (Section 7)",
                   "": "not in item C's design above n = 30"}.get(r["status"], r["status"])
            lines.append(f"| {r['n']} | {r['method']} | {r['at']} | -- | -- | -- | -- | -- | {why} |")
            continue
        lines.append(f"| {r['n']} | {r['method']} | {r['at']} | {fi(r['n_distinct'])} | {fq(r, 'model_s')} | "
                     f"{fq(r, 'est_s')} | {fq(r, 'mem_mb', 3)} | {r['threads']} | {r['mem_exact_share']:.0%} |")
    return "\n".join(lines)


def tex_table(c: pd.DataFrame, d: pd.DataFrame) -> str:
    def cellq(r, key, digits=2):
        if not np.isfinite(r.get(key, np.nan)):
            return "--"
        return f"{f(r[key], digits)} ({f(r[key + '_p10'], digits)}--{f(r[key + '_p90'], digits)})".replace("e-0", "e-")

    L = [r"% Generated by experiments/rev/K_target_and_cost/cost_light.py; do not edit by hand.",
         r"\begin{table}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{4pt}",
         r"\caption{Cost per explanation as recorded by the large-feature runs on shared, loaded cluster nodes "
         r"(AMD EPYC 9354; one thread per call except where marked). Median over the 30 explanations "
         r"(10th--90th percentile); seeds averaged within an explanation. Model: the RBF support vector "
         r"machines of the black-box benchmark at 30, 79 and 101 features, evaluated through their product form. Rules at their own number of "
         r"evaluations, baselines at the hybrid's. \emph{Model} is the time inside the model, "
         r"\emph{estimator} everything else in the call (sampling, solve, arithmetic). \emph{Peak} is the "
         r"high-water mark of the process at the end of the call: it includes the interpreter, the model, the "
         r"game and earlier calls of the same process, and is an upper bound for the call. Times are good to "
         r"an order of magnitude; the load of the nodes varied.}",
         r"\label{tab:cost-light}",
         r"\begin{tabular}{@{}llrrrr@{}}", r"\toprule",
         r"$n$ & method & evaluations & model (s) & estimator (s) & peak (MB) \\", r"\midrule"]
    for n in [30, 79, 101]:
        rows = c[(c["model"] == "svm") & (c["n"] == n)]
        first = True
        for _, r in rows.iterrows():
            if not np.isfinite(r.get("est_s", np.nan)):
                if r["status"].startswith("skipped:evaluations"):
                    reason = r"not run ($>60{,}000$ evaluations)"
                elif "equals_paired" in r["status"] or r["method"] == "PolySHAP-3":
                    continue                    # kADD-2 paired: identical to KernelSHAP; PolySHAP-3: line below
                else:
                    reason = r"not run in this benchmark (design: $n=30$ only)"
                L.append(f"{n if first else ''} & {r['method']} & \\multicolumn{{4}}{{l}}{{{reason}}} \\\\")
                first = False
                continue
            name = r["method"] + (r"$^{\dagger}$" if r["threads"] == "8" else "")
            if r["kind"] == "rule":
                name = r"\textit{" + name + "}"
            L.append(f"{n if first else ''} & {name} & {fi(r['n_distinct'])} & {cellq(r, 'model_s')} & "
                     f"{cellq(r, 'est_s')} & {cellq(r, 'mem_mb', 3)} \\\\")
            first = False
        if n == 30:
            pass
        else:
            L.append(f" & PolySHAP-3 & \\multicolumn{{4}}{{l}}{{not run (dense $p\\times p$ matrix of "
                     f"{'54' if n == 79 else '236'}\\,GB as shipped)}} \\\\")
        L.append(r"\midrule" if n != 101 else r"\bottomrule")
    L += [r"\end{tabular}",
          r"\par\smallskip\raggedright $^{\dagger}$ 8 threads (the run's memory-heavy part); not comparable with the "
          r"single-thread rows. Rules in italics. Paired kADD-SHAP-2 equals KernelSHAP for $n>30$ and is not "
          r"listed there; OddSHAP with the adapted factor equals OddSHAP at these budgets.",
          r"\end{table}"]
    return "\n".join(L) + "\n"


def main() -> None:
    c = read_units(os.path.join(REV, "C_kernel_large", "results", "units"))
    d = read_units(os.path.join(REV, "D_baselines_large", "results", "units"))
    e = pd.read_csv(os.path.join(ROOT, "experiments", "results", "e2", "all_rows.csv"), low_memory=False)
    p = pool_logs()

    ct, dt, et, ut = c_table(c), d_table(d), e2_table(e), units_table(c, d, p)
    cells = pd.concat([ct, dt, et], ignore_index=True)
    cells.to_csv(os.path.join(OUT, "cost_light_rows.csv"), index=False)
    ut.to_csv(os.path.join(OUT, "cost_light_units.csv"), index=False)
    with open(os.path.join(OUT, "table_cost_light.tex"), "w") as fh:
        fh.write(tex_table(ct, dt))
    # the markdown is assembled by write_md (kept separate so the numbers print for checking)
    write_md(ct, dt, et, ut, c, d, p)


def host_compare(c: pd.DataFrame, p: pd.DataFrame) -> str:
    """Model seconds of the SVM hybrid by host (same CPU type, different load)."""
    last = p.sort_values("end").groupby("unit").tail(1)[["unit", "host", "other_threads"]]
    h = c[(c["method"] == "hybrid") & (c["model"] == "svm")].merge(last, left_on="unit_file", right_on="unit")
    lines = ["| n | host | explanations | hybrid model s (median) | per 1,000 evaluations | other threads on the node (median) |",
             "|---|---|---|---|---|---|"]
    for (n, host), g in h.groupby(["n", "host"]):
        lines.append(f"| {n} | {host} | {len(g)} | {f(g['seconds_model'].median())} | "
                     f"{f(1000 * (g['seconds_model'] / g['n_distinct']).median())} | {f(g['other_threads'].median())} |")
    return "\n".join(lines)


def R(t: pd.DataFrame, **kw) -> dict:
    m = np.ones(len(t), dtype=bool)
    for k, v in kw.items():
        m &= (t[k] == v).to_numpy()
    rows = t[m]
    if len(rows) != 1:
        raise KeyError(f"{kw}: {len(rows)} rows")
    return rows.iloc[0].to_dict()


def pct(a: float, b: float) -> str:
    return f"{100 * a / b:.1f}%" if a / b >= 0.01 else f"{100 * a / b:.2f}%"


def md_trees_cluster(dt: pd.DataFrame) -> str:
    lines = ["| n | model | method | evaluations | model s | estimator s | process peak MB | peak = own call |",
             "|---|---|---|---|---|---|---|---|"]
    for _, r in dt[dt["source"] == "D"].iterrows():
        lines.append(f"| {r['n']} | {r['model']} | {r['method']} | {fi(r['n_distinct'])} | {fq(r, 'model_s')} | "
                     f"{fq(r, 'est_s')} | {fq(r, 'mem_mb', 3)} | {r['mem_exact_share']:.0%} |")
    return "\n".join(lines)


def md_trees30(dt: pd.DataFrame) -> str:
    t = dt[(dt["source"] == "D3S")]
    lines = ["| method | model s, five trees pooled | estimator s, five trees pooled | estimator s, range of the five per-model medians |",
             "|---|---|---|---|"]
    for m in BASE_ORDER:
        a = t[(t["method"] == m) & (t["model"] == "all trees")]
        if not len(a):
            continue
        a = a.iloc[0].to_dict()
        per = t[(t["method"] == m) & (t["model"] != "all trees")]["est_s"]
        lines.append(f"| {m} | {fq(a, 'model_s')} | {fq(a, 'est_s')} | {f(per.min())} to {f(per.max())} |")
    lines.append("| model alone, per tree model (median, KernelSHAP rows) | " + ", ".join(
        f"{mm} {f(R(t, model=mm, method='KernelSHAP')['model_s'])}" for mm in TREES) + " | | |")
    return "\n".join(lines)


def md_e2(et: pd.DataFrame) -> str:
    lines = ["| n | method | at | evaluations | seconds of the whole call: median of the five per-model medians | smallest to largest per-model median |",
             "|---|---|---|---|---|---|"]
    for (n, meth, at), g in et.groupby(["n", "method", "at"], sort=False):
        lines.append(f"| {n} | {meth} | {at} | {fi(g['budget'].median())} | {f(g['total_s'].median())} | "
                     f"{f(g['total_s'].min())} to {f(g['total_s'].max())} |")
    return "\n".join(lines)


def md_units(ut: pd.DataFrame) -> str:
    lines = ["| item | part | model | n | units | threads | wall s per unit | peak GB per unit | threads of other units on the node |",
             "|---|---|---|---|---|---|---|---|---|"]
    for _, r in ut.iterrows():
        lines.append(f"| {r['item'].split('_')[0]} | {r['part']} | {r['family']} | {r['n']} | {r['units']} | {r['threads']} | "
                     f"{fq(r, 'wall_s', 3)} | {fq(r, 'peak_gb')} | {fq(r, 'other_threads')} |")
    return "\n".join(lines)


def write_md(ct, dt, et, ut, c, d, p) -> None:
    S = lambda n, m, mod="svm": R(ct, n=n, model=mod, method=m)          # noqa: E731
    h30, h79, h101 = S(30, "hybrid"), S(79, "hybrid"), S(101, "hybrid")
    b101 = {m: S(101, m) for m in BASE_ORDER if np.isfinite(S(101, m).get("est_s", np.nan))}
    b79 = {m: S(79, m) for m in BASE_ORDER if np.isfinite(S(79, m).get("est_s", np.nan))}
    order101 = sorted(b101, key=lambda m: b101[m]["est_s"])
    cd = p[p["item"].isin(["C_kernel_large", "D_baselines_large"])].sort_values("end").groupby("unit").tail(1)
    load = q(cd["other_threads"])
    d3l = d[(d["part"] == "D3L") & (d["status"] == "ok")]
    d3l_runs = p[p["unit"].str.startswith("d3lbk") & (p["wall_seconds"] > 60)]
    heavy2 = c[(c["method"] == "OddSHAP-eta5") & c["budget_tag"].astype(str).str.contains("2hyb") & (c["status"] == "ok")]
    hv = heavy2.groupby("n").agg(mem=("maxrss_mb", "median"), s=("seconds", "median"))
    tr = lambda n, m: R(dt, source="D", n=n, model="all trees", method=m)  # noqa: E731
    e2h = et[(et["method"] == "hybrid")].groupby("n")["total_s"].median()

    T = []
    T.append("# Cost of the methods in time and memory (light version of K2)\n")
    T.append("Built by `experiments/rev/K_target_and_cost/cost_light.py` from rows already recorded; no new model "
             "call. (The dedicated run K2 on an idle "
             "exclusive node is not run; `job_k2.sh` stays ready). Companion files: `table_cost_light.tex`, "
             "`cost_light_rows.csv` (every aggregated cell), `cost_light_units.csv` (per-unit wall time, peak and node load).\n")

    T.append("## 1. What the numbers are\n")
    T.append(f"""- **Machine.** Items C and D ran on two cluster nodes of the same type (labelled node A and node B here; AMD EPYC 9354, 32 cores; the host is recorded in every unit log), shared with the other units of the pool. During a C or D unit the other units of this project on the same node had declared {f(load[0])} threads in the median ({f(load[1])} to {f(load[2])}, 10th to 90th percentile) of the node's 32; jobs of other users, if any, are not visible. The tree benchmark E2 ran on the shared laptop (Apple M1 Pro, 5 to 7 concurrent workers). The two machines are never mixed in one column: Tables 1 to 3 are cluster, Table 4 is laptop.
- **Threads.** One BLAS/OpenMP thread per call (threadpoolctl checked), except item C's "heavy" units (calls estimated above 6 GB: OddSHAP-eta5 at the hybrid's budget and above at n = 79 and 101), which ran with 8 threads. Their seconds are marked and not comparable with the rest. Item D ran OddSHAP-eta5 with one thread on the trees, which gives the single-thread figure.
- **Time.** `model s` = time inside the model function, below the cache of distinct coalitions (C: `seconds_model`; D: `eval_seconds`), summed over the call. `estimator s` = the rest of the call: building the estimator, sampling, the cache, the solve or the rule's arithmetic (C: `seconds_estimator`; D: `estimator_seconds`). One perf_counter interval per call, one repetition, no warm-up discarded. E2 has only the whole call (`seconds`).
- **The model's cost is item-specific.** The SVM of item C is evaluated through its product form (vectorised NumPy over 2,000 coalitions times 20 background rows), not through scikit-learn's `predict`; item C's design estimates that scikit-learn would take about 6 minutes for 2^16 coalitions at n = 79 on the laptop, about 5.5 ms per coalition against 0.4 ms for the product form on the cluster (different machines, so only the order of magnitude: about ten times). The SVMs have 106, 3,195 and 1,166 support vectors at n = 30, 79 and 101 (C `model_info.csv`), which is why n = 79 is the slowest model. The block-additive MLP of item C is evaluated from per-block lookup tables built beforehand, so its `model s` is the cost of a lookup, not of a network. The trees are evaluated by `TreeGame` (xgboost / scikit-learn on the 20 rows).
- **Memory.** `process peak MB` is `maxrss_mb` of the row: the high-water mark of the unit's process (ru_maxrss) at the end of the call. It contains the interpreter and libraries (about 200 MB), the model, the game and every earlier call of the same process. It is an upper bound on the process peak during the call, and equals it when the call raised the mark (column `peak = own call`: share of the calls that did). It is not the memory of the method alone. Within a unit, calls run by increasing budget, rules first.
- **Units.** GB = 1,024 MB.
- **Aggregation.** Per explanation (instance): times and evaluations averaged over the three seeds, memory the largest of the three; then the median over the 30 explanations with the 10th and 90th percentiles in brackets. `evaluations` = distinct coalitions evaluated (Permutation and antithetic sampling draw duplicates, which are charged once).
""")

    T.append("## 2. Table 1: RBF SVM, item C, cluster\n")
    T.append("Rules at their own number of evaluations; baselines at the hybrid's (2,978 / 39,088 / 43,070 at n = 30 / 79 / 101).\n")
    T.append(md_c(ct, "svm") + "\n")
    T.append("## 3. Table 2: block-additive MLP, item C, cluster (model = lookup, so `estimator s` is almost the whole call)\n")
    T.append(md_c(ct, "block_mlp") + "\n")
    T.append("## 4. Table 3: trees, item D, cluster\n")
    T.append("(a) n = 79 and 101 at the hybrid's budget. Item D ran only the three baselines that E2 lacked at these n (one thread); "
             "`all trees` pools the 150 explanations of the five tree models (descriptive only).\n")
    T.append(md_trees_cluster(dt) + "\n")
    T.append("(b) n = 30 (breast cancer), at 100n = 3,000 evaluations, 0.7% above the hybrid's 2,978 (item D's grid has no point at 2,978). "
             "Pooled over the five tree models (150 explanations, three seeds each).\n")
    T.append(md_trees30(dt) + "\n")
    T.append("The rules were not run on the cluster for trees. Their cost there is the evaluation of their coalitions plus the arithmetic of "
             f"Table 1: at n = 101, about {f(tr(101, 'SVARM')['model_s'])} s of tree evaluation for 43,070 coalitions (Table 3a, model s) plus about "
             f"{f(h101['est_s'])} s. This is an inference from other rows, not a measurement.\n")
    T.append("## 5. Table 4: trees, benchmark E2, shared laptop (whole call only)\n")
    T.append("Seconds of the whole call (model and estimator together), 1 thread per worker, 7 workers at n = 30 and 5 at n > 30. "
             "Median over the 30 explanations per tree model, then the median of the five models, with the smallest and largest per-model median. "
             "E2 did not run kADD-SHAP-3, PolySHAP-3, OddSHAP-eta5 and SVARM above n = 30 (item D did, Table 3a). "
             "E2's `maxrss_mb` is a worker-lifetime mark over many games and is not reported.\n")
    T.append(md_e2(et) + "\n")
    T.append("## 6. Table 5: units of the pool (cluster logs)\n")
    T.append("From `experiments/rev/cluster/logs/pool_*.csv`, last attempt of each unit; wall time of the whole unit (all its calls) and the peak resident memory of "
             "the unit's process tree as the pool measured it. A C light unit at n >= 79 holds about 140 calls (every light baseline at every budget, and the rules for seed 0). "
             "11 of the 2,128 C and D units have no pool-log row (their unit logs show they ran on the same two nodes) and are missing here only.\n")
    T.append(md_units(ut) + "\n")
    T.append("Model seconds of the SVM hybrid by node (same CPU type):\n")
    T.append(host_compare(c, p) + "\n")

    T.append("## 7. Methods that could not run at a budget, and how it was handled\n")
    T.append(f"""- **PolySHAP-3 at n = 79 and 101**: not run. As shipped in shapiq it builds a dense p x p matrix (p = 82,240 / 171,802 terms): 54 GB / 236 GB at any budget. Item D's kernel route passed its validation but its units (tier 6) were not reached before the pool ended (D `not_run.csv`: "not run: gate, tier or compute cap"). At n = 30 it ran: the slowest method of all at the hybrid's budget ({f(S(30, 'PolySHAP-3')['est_s'])} s beyond the model, Table 1).
- **kADD-SHAP-3 at n = 79 and 101**: shapiq's solver as wrapped in the harness would allocate a p x p normal matrix (54 / 236 GB); it ran through the shared minimum-norm solver (`shared/kadd_kernel.py`), in its own single-thread unit. Above the hybrid's budget, at 1.5 times it (64,605 evaluations, n = 101, xgb6), shapiq's sample was not paired and the solver took the full path: {len(d3l[d3l['budget_tag'] == 'grid:1.5xhybrid'])} explanations finished, each needing about {f(d3l[d3l['budget_tag'] == 'grid:1.5xhybrid']['maxrss_mb'].median() / 1024, 2)} GB and {f(d3l[d3l['budget_tag'] == 'grid:1.5xhybrid']['seconds'].median() / 60, 2)} minutes; two attempts were killed for memory (out-of-memory retries at 17.5 GB declared) and one by the job's deadline. The other 90 units of that class were skipped by the pruning rule (target reached at a smaller budget), not for cost.
- **OddSHAP-eta5 at n = 79 and 101**: its dense design (about budget/5 terms) was estimated above 6 GB at the hybrid's budget, so item C ran it in separate 8-thread units declared at 36 to 48 GB. Measured process peaks: {f(S(79, 'OddSHAP-eta5')['mem_mb'] / 1024, 2)} / {f(S(101, 'OddSHAP-eta5')['mem_mb'] / 1024, 2)} GB at the hybrid's budget, and {f(hv.loc[79, 'mem'] / 1024, 3)} / {f(hv.loc[101, 'mem'] / 1024, 3)} GB at twice it ({f(hv.loc[79, 's'] / 60, 2)} / {f(hv.loc[101, 's'] / 60, 2)} minutes per call on 8 threads). With one thread on the trees (item D) it took {f(tr(101, 'OddSHAP-eta5')['est_s'])} s beyond the model at n = 101 (Table 3a).
- **H(3,2) at n = 79 and 101**: skipped by the harness's cap of 60,000 evaluations (it needs 176,954 at n = 101); a choice of the benchmark, not a failure. Simpson-OA ran in E2 at all n (Table 4) but was run by item C only at n = 30, by design.
- **Paired kADD-SHAP-2 at n > 30**: not run because it is the same estimator as KernelSHAP there (skip rule of the harness); not a cost issue.
- **Timeouts**: none. No C or D call hit its soft timeout (900 s light, 3,600 s kadd and heavy); E2 recorded none either (300 s).
""")

    rule_share = [h["est_s"] / h["model_s"] for h in (h79, h101)]
    T.append("## 8. Reading\n")
    T.append(f"""1. **The rules' own cost is negligible next to the model.** At n = 101 the hybrid's arithmetic took {f(h101['est_s'])} s ({f(h101['est_s_p10'])} to {f(h101['est_s_p90'])}) against {f(h101['model_s'])} s inside the SVM for its {fi(h101['n_distinct'])} evaluations, i.e. {pct(h101['est_s'], h101['model_s'])} of the model time; at n = 79, {f(h79['est_s'])} s against {f(h79['model_s'])} s ({pct(h79['est_s'], h79['model_s'])}); at n = 30, {f(h30['est_s'])} s against {f(h30['model_s'])} s. With a near-free model (block lookups, Table 2) the hybrid's whole call stays under {f(R(ct, n=101, model='block_mlp', method='hybrid')['est_s_p90'] + R(ct, n=101, model='block_mlp', method='hybrid')['model_s_p90'], 2)} s at n = 101. Every rule's process stayed below {f(np.ceil(ct[(ct['kind'] == 'rule') & (ct['model'] == 'svm')]['mem_mb_p90'].max() / 100) * 100, 3)} MB with the SVM and {f(R(ct, n=101, model='block_mlp', method='hybrid')['mem_mb'], 3)} MB with lookups, including the interpreter, the model and the game.
2. **At equal evaluations, the SVM's evaluation time is the same for every method** (the model column of Table 1 is flat at about {f(h101['model_s'])} s at n = 101 and {f(h79['model_s'])} s at n = 79, except the 8-thread rows, faster, and kADD-SHAP-3, slower, whose separate units presumably met busier nodes: 29 against 18 other threads in the median at n = 79, Table 5). So the comparison at equal evaluations in the paper is also a comparison at roughly equal model time; the methods differ only in what they add.
3. **What the baselines add at n = 101 (SVM, hybrid's budget, beyond the model):** """ + "; ".join(
        f"{m} {f(b101[m]['est_s'])} s" + (" (8 threads)" if b101[m]["threads"] == "8" else "") for m in order101) + f""". OddSHAP, kADD-SHAP (unpaired order 2 and order 3) and SVARM take one to two minutes per explanation, 6 to 14 times the SVM's own evaluation time; KernelSHAP, LeverageSHAP and RegressionMSR take 0.5 to 3 s.
4. **Not every baseline is heavier than the rules.** Antithetic permutation sampling added {f(b101['PermutationAntithetic']['est_s'])} s at n = 101 and {f(b79['PermutationAntithetic']['est_s'])} s at n = 79, the same order as the hybrid ({f(h101['est_s'])} s, {f(h79['est_s'])} s), and plain permutation sampling {f(b101['Permutation']['est_s'])} s. On cost alone these samplers match the rules; the rules' advantage over them is accuracy at equal evaluations (items C and D), not time.
5. **Memory.** The calls whose mark is their own peak: kADD-SHAP-3 {f(b101['kADDSHAP-3']['mem_mb'] / 1024, 2)} GB and OddSHAP-eta5 {f(b101['OddSHAP-eta5']['mem_mb'] / 1024, 2)} GB at n = 101, OddSHAP {f(b101['OddSHAP']['mem_mb'] / 1024, 2)} GB; on the trees (one thread) OddSHAP-eta5 {f(tr(101, 'OddSHAP-eta5')['mem_mb'] / 1024, 2)} GB and kADD-SHAP-3 {f(tr(101, 'kADDSHAP-3')['mem_mb'] / 1024, 2)} GB. For KernelSHAP, LeverageSHAP, RegressionMSR, the permutation samplers and SVARM at n >= 79 the mark (2.2 to 2.6 GB) was set earlier in the same process (by OddSHAP-eta5 at 400n), so the table gives only an upper bound for them; up to 400n, before OddSHAP-eta5 raised it, these methods did not lift the mark above the 1.3 to 1.5 GB set by other calls, which suggests a similar figure at the hybrid's budget but does not measure it. The rules' marks (under 0.8 GB) were set by the rules themselves or by the setup, and with the SVM mostly by the model's evaluation buffers (2,000 coalitions x 20 rows per batch), not by the rule.
6. **Trees.** At n = 79 and 101 a tree model took about 2 to 4 s to evaluate the hybrid's 39,088 / 43,070 coalitions on the cluster (Table 3a), while OddSHAP-eta5 added {f(tr(101, 'OddSHAP-eta5')['est_s'])} s, SVARM {f(tr(101, 'SVARM')['est_s'])} s and kADD-SHAP-3 {f(tr(101, 'kADDSHAP-3')['est_s'])} s at n = 101 (one thread). On the laptop (Table 4) the hybrid's whole call took {f(e2h.loc[79])} s / {f(e2h.loc[101])} s at n = 79 / 101, KernelSHAP and the permutation samplers about the same, OddSHAP and unpaired kADD-SHAP-2 20 to 45 s. At n = 30 every method except kADD-SHAP-3 and PolySHAP-3 cost well under a second on either machine.
7. **Variability.** The 10th-90th percentile ranges are narrow for the arithmetic and the model (within a factor of about 1.5), wider for OddSHAP-eta5 on trees (its time depends on the game: {f(R(dt, source='D', n=79, model='xgb2', method='OddSHAP-eta5')['est_s'])} s on xgb2 against {f(R(dt, source='D', n=79, model='xgb6', method='OddSHAP-eta5')['est_s'])} s on xgb6 at n = 79). The SVM's model time differed between the two nodes by up to about 20% (Section 6), which is the scale of the load effect.
""")

    T.append("## 9. What these numbers can and cannot support\n")
    T.append("""- **Can:** orders of magnitude. That the rules' arithmetic is a fraction of a percent of an SVM's evaluation time and well under a second at 101 features; that OddSHAP, kADD-SHAP and SVARM add one to two minutes per explanation at the hybrid's budget, and OddSHAP and kADD-SHAP-3 2.5 to 4.5 GB; that antithetic permutation sampling is as cheap as the rules; which methods could not run and why; the per-unit cost of the benchmark.
- **Cannot:** percentages or ratios between close methods (e.g. hybrid against antithetic permutation, or KernelSHAP against RegressionMSR): one unrepeated interval per call on nodes whose other cores were busy to a varying degree, no idle exclusive node, no repetition with the first discarded. Differences below a factor of about 2 are not resolved. The 8-thread rows cannot be compared with the single-thread rows.
- **Cannot:** memory of a method alone. The figure is the peak of the process, which includes the interpreter, the model, the game and earlier calls; for most baselines at n >= 79 it is only an upper bound set by an earlier, larger call. No tracemalloc or reset-peak measurement exists for these runs.
- **Cannot:** the cost of a black-box SVM or network. The SVM was evaluated through a structure-aware product form and the MLP through lookup tables; with scikit-learn's `predict` the model time would be about ten times larger (C design, laptop estimate set against cluster rows), which would make the estimators' overhead relatively smaller, not larger.
- **Cannot:** comparisons with the laptop numbers (Table 4) in one column; they are a different machine and a different concurrency.
""")

    with open(os.path.join(OUT, "COST_LIGHT.md"), "w") as fh:
        fh.write("\n".join(T))


if __name__ == "__main__":
    main()
