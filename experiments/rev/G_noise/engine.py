"""Item G, blocks A, B and R: games, method calls under noise, aggregation, checks V1, V3, V5.

Imported by ``run_units.py`` after the environment is fixed (threads, library path).  Uses the
harness read-only: ``common`` (run_call, rules, baselines, seeds, skips), ``e3_blackbox`` (tables,
exact values; never ``get_table``/``build_context``/``run_game``), the frozen ``shapcub`` and the
shared rev pool (``experiments/rev/shared/pool.py``).
"""
from __future__ import annotations

import os
import platform
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))          # experiments/rev  (package ``shared``)
sys.path.insert(0, HERE)
from shared import _paths  # noqa: E402,F401  (puts experiments/ and experiments/vendor/ first)

import noise as NZ  # noqa: E402

E3_COLUMNS = [
    "dataset", "n", "model", "nominal_depth", "realised_order", "instance", "method", "kind",
    "config", "budget_tag", "budget", "n_distinct", "seed", "nmse", "sq_err", "exact_norm_sq",
    "small_norm", "max_abs_err", "efficiency_gap", "seconds", "maxrss_mb", "status",
    "ground_truth", "gt_rel_diff", "n_active", "n_terms", "underdetermined", "n_zero", "warnings",
    "n_features_used",
]
EXTRA_COLUMNS = [
    "block", "tau_index", "tau", "sigma", "scale_s", "v_range", "n_draws", "n_draws_ok", "nmse_sd",
    "rel_err", "noise_factor", "noise_factor_exact", "nmse_formula", "max_linear_dev", "v3_ok",
    "sampler_seeds", "tier", "pool_label", "value_seconds", "estimator_seconds", "threads", "v1",
    "v1_unit_failed", "replication", "efficiency_gap_factor",
]
COLUMNS = E3_COLUMNS + EXTRA_COLUMNS
V3_REL = 1e-9
V3_ROUND = 1e-12


# =========================================================================== checks of the inputs
def check_frozen() -> str:
    import e3_blackbox as E3
    import shapcub

    if not os.path.abspath(shapcub.__file__).startswith(os.path.join(_paths.VENDOR, "shapcub")):
        raise RuntimeError(f"shapcub imported from {shapcub.__file__}, not from the frozen copy")
    h = E3.vendor_sha256()
    if h != NZ.VENDOR_SHA256:
        raise RuntimeError(f"frozen shapcub hash {h} != {NZ.VENDOR_SHA256}")
    return h


def check_e3_key() -> str:
    import e3_blackbox as E3

    k = E3.spec_hash()
    if k != NZ.E3_CACHE_KEY:
        raise RuntimeError(f"E3 cache key {k} != {NZ.E3_CACHE_KEY}: refusing to read E3 tables")
    return k


def check_lightgbm() -> str:
    from shapiq import approximator as A

    from shared import pool

    ap = A.OddSHAP(12, interaction_factor=10, random_state=0)
    pool.assert_lightgbm_surrogate(ap)
    return type(ap._surrogate_template).__name__


# =========================================================================== game contexts
def e3_table_in_memory(dataset: str, model: str, instance: int) -> np.ndarray:
    """All 2^n values for an instance without a stored table (smoke: instance >= 30); nothing
    is written."""
    import e3_blackbox as E3

    b = E3.load_bundle(dataset)
    f = E3.output_fn(b["models"][model], model, b["task"])
    x, bg = E3.game_rows(dataset, instance)
    return E3.enumerate_table(f, x, bg, E3.ENUM_ROWS[model])


def e3_stored_info(dataset: str, model: str, instance: int):
    import pandas as pd

    import e3_blackbox as E3

    path = E3.info_path(E3.results_root(), dataset, model, instance)
    return pd.read_csv(path).iloc[0] if os.path.exists(path) else None


def e3_context(dataset: str, model: str, instance: int, table: np.ndarray | None = None) -> dict:
    import common as C
    import e3_blackbox as E3

    b = E3.load_bundle(dataset)
    n = int(b["n"])
    x, bg = E3.game_rows(dataset, instance)
    info = None
    if table is None:
        check_e3_key()
        table = np.load(E3.table_path(dataset, model, instance))
        info = e3_stored_info(dataset, model, instance)
    if table.shape != (1 << n,) or not np.isfinite(table).all():
        raise ValueError("bad E3 table")
    exact = E3.shapley_direct(table, n)
    v5 = np.nan
    if info is not None:                              # V5: exact values against the stored phi_*
        stored = np.array([info[f"phi_{i}"] for i in range(n)], dtype=float)
        v5 = float(np.linalg.norm(exact - stored) / max(np.linalg.norm(stored), 1e-300))
        if not (v5 <= 1e-12 or np.linalg.norm(exact - stored) <= 1e-12 * max(1.0, np.abs(table).max())):
            raise RuntimeError(f"V5: exact values differ from the stored ones by {v5:.2e}")
    ob = E3.order_bound(model, n)
    norm = float(np.sum(exact ** 2))
    base = dict(dataset=dataset, n=n, model=model, nominal_depth=ob, realised_order=ob, instance=instance,
                ground_truth="enumeration",
                gt_rel_diff=float(info["gt_rel_diff"]) if info is not None else np.nan,
                n_active=int((x[None, :] != bg).any(0).sum()), n_features_used=np.nan)
    return dict(source="e3", game=E3.LookupGame(table, n), exact=exact, norm=norm, n=n, base=base,
                v_empty=float(table[0]), v_grand=float(table[-1]), v5=v5,
                f=E3.output_fn(b["models"][model], model, b["task"]), x=x, bg=bg, table=table)


def e2_context(dataset: str, model: str, instance: int) -> dict:
    import common as C

    game, x, bg, b = C.make_game(dataset, model, instance)
    n = int(b["n"])
    exact = C.path_exact(b["ensembles"][model], x, bg)
    cached = NZ.CachedGame(game)
    v = cached(np.array([np.zeros(n, bool), np.ones(n, bool)]))
    info = b["info"][model]
    xf = np.asarray(x, dtype=np.float32)
    base = dict(dataset=dataset, n=n, model=model, nominal_depth=C.NOMINAL_DEPTH[model],
                realised_order=info["realised_order"], instance=instance, ground_truth="paths", gt_rel_diff=np.nan,
                n_active=int((xf[None, :] != np.asarray(bg, dtype=np.float32)).any(0).sum()),
                n_features_used=info["n_features_used"])
    return dict(source="e2", game=cached, exact=exact, norm=float(np.sum(exact ** 2)), n=n, base=base,
                v_empty=float(v[0]), v_grand=float(v[1]), v5=np.nan, f=game.predict_rows, x=x, bg=bg,
                tree_game=game)


# =========================================================================== methods
def pool_names(n: int) -> list[str]:
    import common as C

    names = set(C.baselines_for(n))
    if n >= 79:
        names |= set(NZ.LARGE_EXTRA)
    return [b for b in C.BASELINES if b in names]


def pool_label(n: int) -> str:
    return NZ.POOL_LABEL_LARGE if n >= 79 else NZ.POOL_LABEL_SMALL


def method_specs(block: str, n: int, instance: int, light_only: bool = False, draws: int | None = None) -> list[dict]:
    """Rules (blocks A, B) or hybrid_rep (block R), then the baselines of the pool."""
    import common as C

    R = draws if draws is not None else NZ.DRAWS[block]
    out = []
    m = C.rule_count("hybrid", n, instance)
    if block == "R":
        r = NZ.replication_factor(n, m)
        budget = m + (r - 1) * (2 * n + 2)
        out.append(dict(name="hybrid_rep", kind="rule", tier="rule", rule="hybrid", count=m, budget=budget,
                        budget_tag="hybrid_rep", R=R, seeds=[instance], skip="", replication=r,
                        config=f"shapcub hybrid seed={instance}; sizes 0,1,n-1,n averaged over r={r} replicates"))
        tag = "hybrid_rep"
    else:
        budget, tag = m, "hybrid"
        for rule in C.RULES:
            count = C.rule_count(rule, n, instance)
            skip = C.rule_skip_reason(count, n)
            if not skip and block == "B" and n > 30 and rule in NZ.RULES_ONLY_SMALL:
                skip = "skipped:not_in_G_design_at_n>30"
            out.append(dict(name=rule, kind=C.RULE_KIND[rule], tier="rule", rule=rule, count=count, budget=count,
                            budget_tag=rule, R=R, seeds=[instance], skip=skip, replication=1,
                            config=f"shapcub {rule} seed={instance}"))
    heavy = NZ.HEAVY.get(n, set())
    for name in pool_names(n):
        tier = "heavy" if name in heavy else "light"
        if light_only and tier == "heavy":
            continue
        seeds = C.baseline_seeds(n, instance, 3)
        Rb = NZ.HEAVY_DRAWS if tier == "heavy" else R
        out.append(dict(name=name, kind="baseline", tier=tier, budget=budget, budget_tag=tag, R=Rb, seeds=seeds,
                        skip=C.baseline_skip_reason(name, n, budget), replication=1,
                        config=_config(name, n, budget)))
    return out


def _config(name: str, n: int, budget: int) -> str:
    from shared import pool

    return pool.rev_config(name, n, budget)


def draw_seed(spec: dict, r: int) -> int:
    return spec["seeds"][r % len(spec["seeds"])]


def seeds_used(spec: dict) -> list[int]:
    return sorted({draw_seed(spec, r) for r in range(spec["R"])}, key=spec["seeds"].index)


def method_fn(spec: dict, n: int, seed: int):
    import common as C

    if spec["kind"] in ("rule", "published"):
        return C.build_rule(spec["rule"], n, seed)
    from shared import pool

    name, budget = spec["name"], spec["budget"]
    return lambda g: pool.rev_fn(name, n, budget, seed)(g)        # constructed inside the timed call


def dedup_key(spec: dict, n: int, seed: int):
    import common as C

    if spec["kind"] == "baseline" and spec["name"].startswith("OddSHAP"):
        return (C.oddshap_factor(spec["name"], n, spec["budget"]), seed)
    return None


def call(fn, game: NZ.NoisyGame, exact, v_empty: float, v_grand: float, timeout: float):
    """common.run_call on the noisy game; returns (row dict, estimate or None)."""
    import common as C

    cap: dict = {}

    def wrapped(g):
        est = fn(g)
        cap["est"] = np.asarray(est, dtype=np.float64).reshape(-1).copy()
        return est

    s0 = game.seconds
    res = C.run_call(wrapped, game, exact, v_empty, v_grand, timeout)
    res["value_seconds"] = game.seconds - s0
    return res, cap.get("est")


# =========================================================================== V1 (reproduction)
V1_TIGHT = (1e-20, 1e-6)
V1_LOOSE = (1e-12, 1e-3)


def v1_tolerance():
    return V1_TIGHT if platform.system() == "Darwin" and os.environ.get("G_V1_LOOSE") != "1" else V1_LOOSE


def v1_compare(new_nmse: float, new_sq: float, new_nd: int, ref: dict | None, tol=None) -> str:
    """'ok', 'no_reference', 'ref_not_ok' or 'fail:<what>'."""
    if ref is None:
        return "no_reference"
    if not str(ref["status"]).startswith("ok"):
        return "ref_not_ok"
    thr, rel = tol or v1_tolerance()
    if int(ref["n_distinct"]) != int(new_nd):
        return f"fail:n_distinct {new_nd} != {int(ref['n_distinct'])}"
    old, new = float(ref["nmse"]), float(new_nmse)
    if not np.isfinite(old):                 # small-norm game: compare the squared error
        old, new = float(ref["sq_err"]), float(new_sq)
    if not np.isfinite(new):
        return "fail:non_finite"
    if old > thr:
        d = abs(np.log10(max(new, 1e-300) / old))
        return "ok" if d < rel else f"fail:log10_ratio={d:.1e}"
    return "ok" if new <= thr or abs(np.log10(max(new, 1e-300) / max(old, 1e-300))) < rel else f"fail:new={new:.1e}>thr"


def reference_rows(source: str, dataset: str, n: int, model: str) -> dict:
    """{(instance, method, seed): {nmse, sq_err, n_distinct, status}} of the stored rows V1 needs."""
    import pandas as pd

    path = os.path.join(NZ.INPUTS, "v1_reference.csv.gz")
    if os.path.exists(path):
        d = pd.read_csv(path)
        d = d[(d.source == source) & (d.dataset == dataset) & (d.n == n) & (d.model == model)]
    else:
        d = build_reference(source, dataset, n, model)
    return {(int(r.instance), r.method, int(r.seed)): dict(nmse=r.nmse, sq_err=r.sq_err, n_distinct=r.n_distinct,
                                                           status=r.status) for r in d.itertuples()}


def build_reference(source: str, dataset: str | None = None, n: int | None = None, model: str | None = None):
    import pandas as pd

    path = os.path.join(_paths.EXPERIMENTS, "results", source, "all_rows.csv")
    cols = ["dataset", "n", "model", "instance", "method", "kind", "budget_tag", "seed", "nmse", "sq_err",
            "n_distinct", "status"]
    d = pd.read_csv(path, usecols=cols)
    if dataset is not None:
        d = d[(d.dataset == dataset) & (d.n == n) & (d.model == model)]
    else:
        keep = NZ.E3_DATASETS if source == "e3" else NZ.E2_DATASETS
        d = d[d.dataset.isin(list(keep)) & d.n.isin(list(keep.values()))]
        if source == "e2":
            d = d[d.model.isin(NZ.B_MODELS)]
    tags = d.budget_tag.astype(str).str.split("|")
    is_rule = (d.kind != "baseline") & (d.budget_tag.astype(str) == d.method)
    is_base = (d.kind == "baseline") & tags.map(lambda t: "hybrid" in t)
    d = d[is_rule | is_base].drop(columns=["kind", "budget_tag"]).copy()
    d["source"] = source
    return d[d.instance < NZ.N_INSTANCES]


# =========================================================================== rule weights
class RuleWeights:
    def __init__(self, rule: str, n: int, seed: int, rep_sizes=None, r: int = 1) -> None:
        import check_weights as CW

        E, W, _ = CW.assemble(rule, n, seed)
        self.E, self.W, self.absW = E, W, np.abs(W)
        self.rep_sizes = set(rep_sizes or ())
        rs = np.ones(len(E))
        if self.rep_sizes:
            rs[np.isin(E.sum(1), list(self.rep_sizes))] = r
        self.w2 = np.sum(W * W / rs[None, :], axis=1)            # per-player variance factor
        self.kappa = float(self.w2.sum() / n)
        # efficiency gap under noise: sum_i est_i - (v(N) - v(empty)) = sigma g^T z (+ noise-free gap)
        g = W.sum(0).copy()
        size = E.sum(1)
        g[size == n] -= 1.0
        g[size == 0] += 1.0
        self.gap_factor = float(np.sum(g * g / rs))

    def check(self, dev: np.ndarray, sigma: float, fields, v_noisy_E: np.ndarray):
        """(max |dev - sigma W z| / (|W||sigma z|), ok) for one draw."""
        z = NZ.z_effective(fields, self.E, self.rep_sizes)
        pred = sigma * (self.W @ z)
        scale_noise = self.absW @ np.abs(sigma * z)
        tol = V3_REL * scale_noise + V3_ROUND * (self.absW @ np.abs(v_noisy_E))
        err = np.abs(dev - pred)
        return float(np.max(err / np.maximum(scale_noise, 1e-300))), bool(np.all(err <= tol))


# =========================================================================== one game
def run_game(block: str, ctx: dict, levels: list[int], *, light_only: bool = False, draws: int | None = None,
             timeout: float = 300.0, reference: dict | None = None, log=print) -> dict:
    """All methods of one game at tau = 0 and every level and draw.  Returns
    {'rows': [...], 'draws': {...}, 'ruledev': {...}}."""
    import common as C

    n, exact, base_game = ctx["n"], ctx["exact"], ctx["game"]
    b = ctx["base"]
    ds, model, inst = b["dataset"], b["model"], b["instance"]
    norm = ctx["norm"]
    s_g = float(np.sqrt(norm / n))
    v_range = abs(ctx["v_grand"] - ctx["v_empty"])
    specs = method_specs(block, n, inst, light_only=light_only, draws=draws)
    threads = os.environ.get("OMP_NUM_THREADS", "")
    reps = NZ.rep_sizes(n) if block == "R" else None
    fields_cache: dict = {}

    def fields(r: int, nrep: int = 1):
        out = []
        for q in range(nrep):
            if (r, q) not in fields_cache:
                fields_cache[(r, q)] = NZ.NoiseField(NZ.noise_key(ds, model, inst, r, q))
            out.append(fields_cache[(r, q)])
        return out

    weights: dict = {}
    for s in specs:
        if s["kind"] != "baseline" and not s["skip"]:
            weights[s["name"]] = RuleWeights(s["rule"], n, inst, reps if s["name"] == "hybrid_rep" else None,
                                             s["replication"])
    D = {k: [] for k in ("method", "tau_index", "draw", "seed", "sq_err", "dev_sq", "eff_gap", "seconds",
                         "value_seconds", "n_distinct", "ok", "status")}
    ruledev: dict = {}
    rows = []

    def record(spec, k, r, seed, res, dev_sq):
        D["method"].append(spec["name"])
        D["tau_index"].append(k)
        D["draw"].append(r)
        D["seed"].append(seed)
        D["sq_err"].append(res["sq_err"])
        D["dev_sq"].append(dev_sq)
        D["eff_gap"].append(res["efficiency_gap"])
        D["seconds"].append(res["seconds"])
        D["value_seconds"].append(res["value_seconds"])
        D["n_distinct"].append(res["n_distinct"])
        D["ok"].append(bool(str(res["status"]).startswith("ok")))
        D["status"].append(str(res["status"]))

    # ---- tau = 0: every (method, seed used)
    est0: dict = {}
    res0: dict = {}
    v1: dict = {}
    runs0: dict = {}          # OddSHAP names with the same (eta, seed) are one run (E2 rule)
    for s in specs:
        if s["skip"]:
            continue
        for seed in seeds_used(s):
            dk = dedup_key(s, n, seed)
            if dk is not None and dk in runs0:
                first, res, est = runs0[dk]
                res = dict(res, status=f"ok:same_run_as_{first}")
            else:
                g = NZ.NoisyGame(base_game, 0.0, [])
                res, est = call(method_fn(s, n, seed), g, exact, ctx["v_empty"], ctx["v_grand"], timeout)
                if s["name"] == "hybrid_rep":
                    res["n_distinct"] = res["n_distinct"] + (s["replication"] - 1) * (2 * n + 2)
                if dk is not None and str(res["status"]) == "ok":
                    runs0[dk] = (s["name"], res, est)
            est0[(s["name"], seed)] = est
            res0[(s["name"], seed)] = res
            if reference is not None:
                v1[(s["name"], seed)] = v1_compare(res["nmse"], res["sq_err"], res["n_distinct"],
                                                   reference.get((inst, s["name"], seed)))
        log(f"  tau=0 {s['name']}: {res0[(s['name'], seeds_used(s)[0])]['status']}")

    for s in specs:
        if s["skip"]:
            continue
        for r in range(s["R"]):
            seed = draw_seed(s, r)
            record(s, -1, r, seed, res0[(s["name"], seed)], 0.0)

    # ---- levels and draws
    for k in levels:
        sigma = NZ.TAU[k] * s_g
        Rmax = max((s["R"] for s in specs if not s["skip"]), default=0)
        for r in range(Rmax):
            runs: dict = {}
            for s in specs:
                if s["skip"] or r >= s["R"]:
                    continue
                seed = draw_seed(s, r)
                nrep = s["replication"] if s["name"] == "hybrid_rep" else 1
                fl = fields(r, nrep)
                g = NZ.NoisyGame(base_game, sigma, fl, reps if nrep > 1 else None)
                ends = np.array([np.zeros(n, bool), np.ones(n, bool)])
                v_e, v_g = (float(x) for x in g(ends))
                g.seconds = 0.0
                dk = dedup_key(s, n, seed)
                if dk is not None and dk in runs:
                    first, res, est = runs[dk]
                    res = dict(res, status=f"ok:same_run_as_{first}")
                else:
                    res, est = call(method_fn(s, n, seed), g, exact, v_e, v_g, timeout)
                    if s["name"] == "hybrid_rep":
                        res["n_distinct"] = res["n_distinct"] + (s["replication"] - 1) * (2 * n + 2)
                    if dk is not None and str(res["status"]) == "ok":
                        runs[dk] = (s["name"], res, est)
                e0 = est0.get((s["name"], seed))
                dev_sq = np.nan
                if est is not None and e0 is not None:
                    dev = est - e0
                    dev_sq = float(dev @ dev)
                    if s["name"] in weights:
                        rw = weights[s["name"]]
                        vE = g(rw.E)
                        lin, ok = rw.check(dev, sigma, fl, vE)
                        key = (s["name"], k)
                        acc = ruledev.setdefault(key, dict(sum=np.zeros(n), sumsq=np.zeros(n), max_dev=0.0,
                                                           v3_ok=True, count=0, w2=rw.w2))
                        acc["sum"] += dev
                        acc["sumsq"] += dev * dev
                        acc["max_dev"] = max(acc["max_dev"], lin)
                        acc["v3_ok"] &= ok
                        acc["count"] += 1
                record(s, k, r, seed, res, dev_sq)

    # ---- aggregation: one row per (method, level)
    Dm = {key: np.asarray(v) for key, v in D.items()}
    for s in specs:
        for k in [-1] + list(levels):
            tau = 0.0 if k < 0 else NZ.TAU[k]
            sigma = tau * s_g
            row = dict(b, method=s["name"], kind=s["kind"], config=s["config"], budget_tag=s["budget_tag"],
                       budget=s["budget"], seed=s["seeds"][0], block=block, tau_index=k, tau=tau, sigma=sigma,
                       scale_s=s_g, v_range=v_range, sampler_seeds=";".join(str(x) for x in seeds_used(s)),
                       tier=s["tier"], pool_label=pool_label(n), threads=threads, replication=s["replication"],
                       exact_norm_sq=norm, small_norm=int(norm < C.SMALL_NORM))
            if s["kind"] == "baseline":
                row["n_terms"] = C.baseline_terms(s["name"], n, s["budget"])
            if s["skip"]:
                row.update(status=s["skip"], n_draws=0, n_draws_ok=0, n_distinct=0, seconds=0.0)
                rows.append(row)
                continue
            sel = (Dm["method"] == s["name"]) & (Dm["tau_index"] == k)
            okm = Dm["ok"][sel]
            sq = Dm["sq_err"][sel].astype(float)
            nd = Dm["n_distinct"][sel].astype(float)
            n_ok = int(okm.sum())
            Rk = int(sel.sum())
            statuses = [str(x) for x in Dm["status"][sel]]
            row.update(n_draws=Rk, n_draws_ok=n_ok)
            valid = okm & np.isfinite(sq)
            enough = n_ok * 2 >= max(Rk, 1)
            if enough and valid.any():
                nm = sq[valid] / norm if norm >= C.SMALL_NORM else np.full(valid.sum(), np.nan)
                row.update(sq_err=float(sq[valid].mean()), nmse=float(np.mean(nm)) if norm >= C.SMALL_NORM else np.nan,
                           nmse_sd=float(np.std(nm, ddof=1)) if len(nm) > 1 else np.nan)
                row["rel_err"] = float(np.sqrt(row["nmse"])) if np.isfinite(row["nmse"]) else np.nan
            row["n_distinct"] = float(nd.mean()) if len(nd) else 0
            row["seconds"] = float(Dm["seconds"][sel].mean()) if Rk else np.nan
            row["value_seconds"] = float(Dm["value_seconds"][sel].mean()) if Rk else np.nan
            row["estimator_seconds"] = row["seconds"] - row["value_seconds"]
            eg = Dm["eff_gap"][sel].astype(float)
            eg = eg[np.isfinite(eg)]
            row["efficiency_gap"] = float(np.sqrt(np.mean(eg ** 2))) if len(eg) else np.nan
            # status: ok when every draw succeeded (copies keep their ok:same_run_as_ marker)
            first_res = res0[(s["name"], draw_seed(s, 0))]
            if n_ok == Rk and Rk > 0:
                copies = [x for x in statuses if x.startswith("ok:same_run_as_")]
                row["status"] = copies[0] if len(copies) == len(statuses) else (
                    "ok:small_norm" if any(x == "ok:small_norm" for x in statuses) else "ok")
            else:
                bad = [x for x in statuses if not x.startswith("ok")]
                row["status"] = f"{bad[0] if bad else 'no_draws'}:{Rk - n_ok}_of_{Rk}_draws_failed"
            row["maxrss_mb"] = first_res.get("maxrss_mb", np.nan)
            row["warnings"] = str(first_res.get("warnings", ""))[:240]
            row["n_zero"] = first_res.get("n_zero", np.nan)
            row["max_abs_err"] = first_res.get("max_abs_err", np.nan) if k < 0 else np.nan
            if s["kind"] == "baseline" and np.isfinite(row.get("n_terms", np.nan)) and enough:
                row["underdetermined"] = int(row["n_distinct"] < row["n_terms"])
            if k >= 0 and sigma > 0:
                dv = Dm["dev_sq"][sel].astype(float)
                dv = dv[np.isfinite(dv)]
                row["noise_factor"] = float(dv.mean() / (n * sigma ** 2)) if len(dv) else np.nan
            if s["name"] in weights:
                kap = weights[s["name"]].kappa
                row["noise_factor_exact"] = kap
                row["efficiency_gap_factor"] = weights[s["name"]].gap_factor
                nm0 = _nmse0(s, res0, norm)
                row["nmse_formula"] = nm0 + tau ** 2 * kap if np.isfinite(nm0) else np.nan
                acc = ruledev.get((s["name"], k))
                if acc is not None:
                    row["max_linear_dev"] = acc["max_dev"]
                    row["v3_ok"] = int(acc["v3_ok"])
            if k < 0 and reference is not None:
                vals = [v1.get((s["name"], sd), "no_reference") for sd in seeds_used(s)]
                bad = [v for v in vals if v.startswith("fail")]
                row["v1"] = bad[0] if bad else ("ok" if all(v == "ok" for v in vals) else
                                                 ",".join(sorted(set(vals))))
            rows.append(row)
    rd = {f"{name}|{k}": dict(sum=a["sum"], sumsq=a["sumsq"], count=a["count"], w2=a["w2"], sigma=NZ.TAU[k] * s_g)
          for (name, k), a in ruledev.items()}
    return dict(rows=rows, draws={k: list(v) for k, v in D.items()}, ruledev=rd, instance=inst,
                v1_failed=any(str(x).startswith("fail") for x in v1.values()))


def _nmse0(spec, res0, norm):
    vals = [res0[(spec["name"], draw_seed(spec, r))]["sq_err"] for r in range(spec["R"])]
    vals = [v for v in vals if np.isfinite(v)]
    return float(np.mean(vals) / norm) if vals and norm > 0 else np.nan
