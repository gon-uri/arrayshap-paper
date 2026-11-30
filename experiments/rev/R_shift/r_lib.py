"""Item R: what the efficiency shift does on every benchmark (functions).

The shift: phi_sh = phi_raw - gap / n, gap = sum(phi_raw) - (v(N) - v(empty)).  It is the orthogonal
projection onto the hyperplane {sum = v(N) - v(empty)}, so |phi_sh - phi|^2 = |phi_raw - phi|^2 - gap^2/n
for any estimate.  Games are rebuilt as item S2 does (``s2_lib``); rules are called as
``common.build_rule`` does, baselines as ``common.build_baseline`` (as the stored-benchmark table script does).
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REV = os.path.dirname(HERE)
S2_DIR = os.path.join(REV, "S2_array_sensitivity")
if S2_DIR not in sys.path:
    sys.path.insert(0, S2_DIR)
import s2_lib as S2  # noqa: E402  (puts experiments/ and experiments/vendor first on sys.path)

import numpy as np  # noqa: E402

EXP = S2.EXP
ROOT = S2.ROOT
RESULTS = os.path.join(HERE, "results")
UNITS = os.path.join(RESULTS, "units")
FLOOR = 1e-16
FLOOR_SENS = 1e-12
EFF_TOL = 1e-8                      # "efficient by construction": largest relative gap at most this
NULL_TOL = 1e-12                    # null feature on a table: |v(S+i) - v(S)| <= NULL_TOL * max |v|
RULES = ["hermite(1,1)", "hermite(2,1)", "hermite(2,2)", "hermite(3,2)", "simpson_oa", "hybrid", "ffd_rd"]
BATCH = 20_000                      # as common.build_rule


def rel(path: str) -> str:
    return os.path.relpath(path, ROOT)


# =========================================================================== the shift
def shift(est: np.ndarray, v_empty: float, v_grand: float) -> tuple[np.ndarray, float]:
    """(shifted values, gap)."""
    est = np.asarray(est, dtype=float)
    gap = float(est.sum() - (v_grand - v_empty))
    return est - gap / len(est), gap


def error_record(est: np.ndarray, phi: np.ndarray, v_empty: float, v_grand: float) -> dict:
    """Raw and shifted errors of one estimate, the gap and the identity check."""
    est = np.asarray(est, dtype=float)
    phi = np.asarray(phi, dtype=float)
    n = len(phi)
    sh, gap = shift(est, v_empty, v_grand)
    ns = float(phi @ phi)
    sq = float((est - phi) @ (est - phi))
    sq_sh = float((sh - phi) @ (sh - phi))
    small = ns < S2.SMALL_NORM
    d = abs(v_grand - v_empty)
    return dict(
        n=n, exact_norm_sq=ns, small_norm=int(small), sq_err=sq, sq_err_sh=sq_sh, gap=gap,
        gap_rel=abs(gap) / d if d > 1e-9 * max(float(np.abs(phi).max()), 1e-300) else np.nan,
        nmse=np.nan if small else sq / ns, nmse_sh=np.nan if small else sq_sh / ns,
        gap_share=(gap * gap / n) / sq if sq > FLOOR * max(ns, 1e-300) else np.nan,
        identity_abs=abs(sq_sh - (sq - gap * gap / n)) / max(ns, 1e-300),
        phi_sum_minus_dv=float(phi.sum() - (v_grand - v_empty)) / max(float(np.abs(phi).max()), 1e-300))


def nmse_sh_from_stored(sq_err, gap, n, norm) -> np.ndarray:
    """Shifted nmse through the identity from stored columns (clipped at 0)."""
    sq_err, gap, n, norm = (np.asarray(a, dtype=float) for a in (sq_err, gap, n, norm))
    return np.maximum(sq_err - gap * gap / n, 0.0) / norm


# =========================================================================== rules
def run_rule(rule: str, game, n: int, seed: int) -> np.ndarray:
    """Raw values of a rule, called exactly as common.build_rule (frozen library copy)."""
    import shapcub

    if rule.startswith("hermite"):
        a, b = (int(c) for c in rule[8:-1].split(","))
        return np.asarray(shapcub.hermite(game, n, a, b, batch_size=BATCH).values, dtype=float)
    if rule == "simpson_oa":
        return np.asarray(shapcub.simpson_oa(game, n, seed=seed, batch_size=BATCH).values, dtype=float)
    if rule == "hybrid":
        return np.asarray(shapcub.hybrid(game, n, seed=seed, batch_size=BATCH).values, dtype=float)
    if rule == "ffd_rd":
        return np.asarray(shapcub.ffd_rd(game, n, seed=seed, batch_size=BATCH).values, dtype=float)
    raise ValueError(rule)


def null_features_table(t: np.ndarray, n: int) -> list[int]:
    """Features i with v(S + i) = v(S) for every S (to NULL_TOL of max |v|), bit i = feature i."""
    tol = NULL_TOL * max(float(np.abs(t).max()), 1e-300)
    out = []
    for i in range(n):
        v = t.reshape(-1, 2, 1 << i)
        if float(np.abs(v[:, 1, :] - v[:, 0, :]).max()) <= tol:
            out.append(i)
    return out


def null_features_rows(x: np.ndarray, bg: np.ndarray) -> list[int]:
    """Sufficient condition: the explained row equals every background row in that feature."""
    return [int(j) for j in np.nonzero((np.asarray(bg) == np.asarray(x)[None, :]).all(0))[0]]


def null_record(est: np.ndarray, sh: np.ndarray, phi: np.ndarray, nulls: list[int]) -> dict:
    if not nulls:
        return dict(n_null=0, null_raw_rel=np.nan, null_sh_rel=np.nan, null_raw_max=np.nan, null_sh_max=np.nan)
    m = max(float(np.abs(phi).max()), 1e-300)
    r, s = float(np.abs(est[nulls]).max()), float(np.abs(sh[nulls]).max())
    return dict(n_null=len(nulls), null_raw_rel=r / m, null_sh_rel=s / m, null_raw_max=r, null_sh_max=s)


def load_game(block: str, dataset: str, model: str, instance: int):
    """(game callable, exact phi, v_empty, v_grand, null features, source) of one benchmark game."""
    import common as C
    import e3_blackbox as E3

    if block in ("e3", "e2_small"):
        t, phi, source = S2.load_table_game(block, dataset, model, instance)
        n = len(phi)
        return E3.LookupGame(t, n), phi, float(t[0]), float(t[-1]), null_features_table(t, n), source
    tree_game, x, bg, b = C.make_game(dataset, model, instance)
    n = tree_game.n
    phi = np.asarray(C.path_exact(b["ensembles"][model], x, bg), dtype=float)
    v = np.asarray(tree_game(np.array([np.zeros(n, bool), np.ones(n, bool)])), dtype=float)
    return tree_game, phi, float(v[0]), float(v[1]), null_features_rows(x, bg), "tree"


# =========================================================================== stored rows
def load_stored(src: str, dataset: str, model: str):
    """All stored rows of one setting (pandas DataFrame)."""
    import pandas as pd

    path = os.path.join(EXP, "results", src, "all_rows.csv")
    cols = ["dataset", "n", "model", "instance", "method", "kind", "budget_tag", "budget", "n_distinct", "seed",
            "nmse", "sq_err", "exact_norm_sq", "efficiency_gap", "status"]
    parts = []
    for ch in pd.read_csv(path, usecols=cols, chunksize=250_000, low_memory=False):
        parts.append(ch[(ch.dataset == dataset) & (ch.model == model)])
    return pd.concat(parts, ignore_index=True)


def gate(nmse: float, stored_nmse: float, n_distinct: int, stored_budget) -> tuple[bool, float]:
    ok, rd = S2.gate_ok(nmse, dict(nmse=stored_nmse, budget=stored_budget), n_distinct)
    return ok, rd


def has_tag(tag, name: str) -> bool:
    return name in str(tag).split("|")


# =========================================================================== one setting
def process_setting(s: dict, instances=range(30), baselines: bool = True, log=print) -> dict:
    """Rules on every game of a setting; baselines (recomputed from the table) at the hybrid's budget on
    table settings.  Returns dict(rules=[rows], baselines=[rows])."""
    import common as C

    src = s["src"]
    st = load_stored(src, s["dataset"], s["model"])
    st_ok = st[st.status.astype(str).str.startswith("ok")]
    rule_rows, base_rows = [], []
    for inst in instances:
        t0 = time.perf_counter()
        game, phi, v0, vN, nulls, source = load_game(s["block"], s["dataset"], s["model"], inst)
        n = len(phi)
        base = dict(key=s["key"], block=s["block"], src=src, dataset=s["dataset"], n=n, model=s["model"],
                    in_class=int(s["in_class"]), instance=inst, v_empty=v0, v_grand=vN,
                    nulls=" ".join(map(str, nulls)), source=source)
        sr = st_ok[(st_ok.instance == inst) & (st_ok.kind != "baseline")]
        hyb_budget = None
        for rule in RULES:
            r = sr[(sr.method == rule) & (sr.budget_tag == rule)]
            if r.empty:
                continue
            r = r.iloc[0]
            cg = C.CountedGame(game)
            t1 = time.perf_counter()
            est = run_rule(rule, cg, n, int(r.seed))
            sec = time.perf_counter() - t1
            sh, _ = shift(est, v0, vN)
            rec = error_record(est, phi, v0, vN)
            ok, rd = gate(rec["nmse"], float(r.nmse), cg.n_distinct, r.budget)
            stored_id = float(nmse_sh_from_stored(r.sq_err, r.efficiency_gap, n, r.exact_norm_sq)) \
                if np.isfinite(r.sq_err) else np.nan
            rule_rows.append(dict(base, method=rule, kind="rule" if rule != "ffd_rd" else "published",
                                  seed=int(r.seed), budget=int(r.budget), n_distinct=cg.n_distinct,
                                  stored_nmse=float(r.nmse), stored_gap=float(r.efficiency_gap), gate_ok=int(ok),
                                  gate_rel_diff=rd, nmse_sh_identity_stored=stored_id, seconds=sec,
                                  **rec, **null_record(est, sh, phi, nulls)))
            if rule == "hybrid":
                hyb_budget = int(r.budget)
        if baselines and s["block"] in ("e3", "e2_small") and hyb_budget is not None:
            b = st_ok[(st_ok.instance == inst) & (st_ok.kind == "baseline")]
            b = b[b.budget_tag.apply(lambda x: has_tag(x, "hybrid"))]
            for r in b.itertuples(index=False):
                cg = C.CountedGame(game)
                fn = C.build_baseline(r.method, n, int(r.budget), int(r.seed))
                t1 = time.perf_counter()
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    try:
                        est = np.asarray(fn(cg), dtype=float).reshape(-1)
                        status = "ok"
                    except Exception as e:  # noqa: BLE001
                        est, status = np.full(n, np.nan), f"error:{type(e).__name__}"
                sec = time.perf_counter() - t1
                if status == "ok" and np.isfinite(est).all():
                    sh, _ = shift(est, v0, vN)
                    rec = error_record(est, phi, v0, vN)
                    ok, rd = gate(rec["nmse"], float(r.nmse), cg.n_distinct, int(r.n_distinct))
                else:
                    sh, rec, ok, rd = est, {}, False, np.nan
                base_rows.append(dict(base, method=r.method, kind="baseline", seed=int(r.seed), budget=int(r.budget),
                                      n_distinct=cg.n_distinct, stored_n_distinct=int(r.n_distinct),
                                      stored_nmse=float(r.nmse), stored_gap=float(r.efficiency_gap),
                                      stored_sq_err=float(r.sq_err), status=status, gate_ok=int(ok),
                                      gate_rel_diff=rd, seconds=sec, **rec,
                                      **(null_record(est, sh, phi, nulls) if rec else {})))
        log(f"[R] {s['key']} i{inst}: {time.perf_counter() - t0:.1f}s")
    return dict(rules=rule_rows, baselines=base_rows)


# =========================================================================== statistics
def boot_verdict(base_nmse, rule_nmse, rng, floor: float = FLOOR):
    """(median log10 ratio, lo, hi, verdict, won, lost) of comparator / rule (positive: rule better)."""
    d = S2.log_ratio(base_nmse, rule_nmse, floor)
    med, lo, hi = S2.boot_median(d, rng)
    return med, lo, hi, S2.verdict(lo, hi), int((d > 0).sum()), int((d < 0).sum())


def verdict_short(v: str) -> str:
    return {"better": "better", "worse": "worse", "not distinguished": "n.d.", "undefined": "undef."}.get(v, v)


# =========================================================================== calls to target
TARGETS = [1e-2, 1e-3, 1e-4, 1e-6]
OURS = ["hermite(1,1)", "hermite(2,1)", "hermite(2,2)", "hermite(3,2)", "simpson_oa", "hybrid"]


def group_of(m: str) -> str:
    if m in OURS:
        return "rule"
    if m == "ffd_rd":
        return "ffd"
    return "baseline"


def winners(c):
    """The convention of paper/common/calls_lib.winners (copied; checked in analyze.py against
    the original on the raw curves).  ``c``: columns study, dataset, n, model, order_bound, method, kind,
    budget_tag, budget (distinct, median), median_nmse (clipped)."""
    import pandas as pd

    rows = []
    for (study, ds, model), cur in c.groupby(["study", "dataset", "model"]):
        n = int(cur.n.iloc[0])
        order = int(cur.order_bound.iloc[0])
        maxb = float(cur[cur.kind == "baseline"].budget.max())
        for t in TARGETS:
            cand = {}
            for m, g in cur.groupby("method"):
                ok = g[g.median_nmse <= t * (1 + 1e-12)]
                if len(ok):
                    cand[m] = float(ok.budget.min())
            row = dict(study=study, dataset=ds, n=n, model=model, order=order, target=t, max_baseline_budget=maxb)
            rb = {m: v for m, v in cand.items() if group_of(m) == "rule"}
            bb = {m: v for m, v in cand.items() if group_of(m) == "baseline"}
            row["best_rule"] = min(rb, key=rb.get) if rb else None
            row["best_rule_calls"] = min(rb.values()) if rb else np.inf
            row["best_base"] = min(bb, key=bb.get) if bb else None
            row["best_base_calls"] = min(bb.values()) if bb else np.inf
            row["hybrid_calls"] = cand.get("hybrid", np.inf)
            if not cand:
                row.update(cls="none", label="none reached", calls=np.nan)
            else:
                best = min(cand.values())
                win = [m for m, v in cand.items() if v <= best * (1 + 1e-9)]
                gs = {group_of(m) for m in win}
                r = sorted(m for m in win if group_of(m) == "rule")
                if "rule" in gs and "baseline" in gs:
                    row.update(cls="tie", label=str(("tie", r[0])))
                elif "rule" in gs:
                    row.update(cls="rule", label=str(("rule", "/".join(r))))
                elif "ffd" in gs and "baseline" not in gs:
                    row.update(cls="ffd", label=str(("ffd", "ffd_rd")))
                else:
                    row.update(cls="baseline", label=str(("baseline", "/".join(sorted(
                        m for m in win if group_of(m) == "baseline")))))
                row["calls"] = best
            rows.append(row)
    w = pd.DataFrame(rows)
    w["base_le_rules"] = np.isfinite(w.best_base_calls) & (w.best_base_calls <= w.best_rule_calls)
    w["base_lt_rules"] = np.isfinite(w.best_base_calls) & (w.best_base_calls < w.best_rule_calls * (1 - 1e-9))
    w["censored"] = (w.cls == "rule") & (w.max_baseline_budget < 2 * w.calls)
    return w
