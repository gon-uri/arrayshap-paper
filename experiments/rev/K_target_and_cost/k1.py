"""K1 (what "exact" refers to): per-unit work for trees (K1a only) and black-box games
(K1a, K1b, K1c)."""
from __future__ import annotations

import os
import time

import numpy as np

import klib as K
from klib import C

POLICIES = ["P0", "P1", "P2", "P3", "P4", "P5", "P6", "P7", "P8", "P9"]


# =========================================================================== stored rows
def stored_rows(src: str, dataset: str, model: str, paired_path: str | None = None,
                rows_path: str | None = None) -> dict:
    """Stored B = 20 rows of a setting: {'best': name, 'inst': {i: dict(nmse_hyb, hyb_budget,
    nmse_best, nmse_best_seed0, nmse_h22)}}.  ``src`` = 'e2' or 'e3' (experiments/results/<src>)."""
    import pandas as pd

    base = os.path.join(K.EXP, "results", src)
    paired_path = paired_path or os.path.join(base, "paired.csv")
    rows_path = rows_path or os.path.join(base, "all_rows.csv")
    out = dict(best="", inst={})
    if os.path.exists(paired_path):
        p = pd.read_csv(paired_path)
        sel = p[(p.dataset == dataset) & (p.model == model) & (p.rule == "hybrid") & (p.is_best.astype(str) == "True")]
        if len(sel):
            out["best"] = str(sel.baseline.iloc[0]).replace("best: ", "").strip()
    if not os.path.exists(rows_path):
        return out
    keep = {"hybrid", "hermite(2,2)", out["best"]}
    cols = ["dataset", "model", "instance", "method", "kind", "budget_tag", "budget", "n_distinct", "seed", "nmse",
            "status"]
    frames = []
    for ch in pd.read_csv(rows_path, usecols=cols, chunksize=250_000, low_memory=False):
        d = ch[(ch.dataset == dataset) & (ch.model == model) & ch.method.isin(keep)]
        if len(d):
            frames.append(d)
    if not frames:
        return out
    d = pd.concat(frames)
    d = d[d.status.astype(str).str.startswith("ok") & np.isfinite(d.nmse)].copy()
    d["budget_tag"] = d.budget_tag.astype(str).str.split("|")
    d = d.explode("budget_tag")
    for inst, g in d.groupby("instance"):
        r = {}
        h = g[(g.method == "hybrid") & (g.budget_tag == "hybrid")]
        if len(h):
            r["nmse_hyb"] = float(h.nmse.mean())
            r["hyb_budget"] = int(h.n_distinct.iloc[0])
        h22 = g[(g.method == "hermite(2,2)") & (g.budget_tag == "hermite(2,2)")]
        if len(h22):
            r["nmse_h22"] = float(h22.nmse.mean())
        if out["best"]:
            bb = g[(g.method == out["best"]) & (g.kind == "baseline") & (g.budget_tag == "hybrid")]
            if len(bb):
                r["nmse_best"] = float(bb.nmse.mean())
                s0 = bb[bb.seed == inst]
                r["nmse_best_seed0"] = float(s0.nmse.iloc[0]) if len(s0) else np.nan
        out["inst"][int(inst)] = r
    return out


# =========================================================================== trees (K1a only)
def tree_unit(dataset: str, model: str, instances, smoke: bool = False) -> dict:
    b = C.load_bundle(dataset)
    ens = b["ensembles"][model]
    Xtr = b["Xtr"]
    N, n = Xtr.shape
    stored = stored_rows("e2", dataset, model) if not smoke else dict(best="", inst={})
    recs, mc, refused = [], [], []
    for inst in instances:
        game, x, bg, _ = C.make_game(dataset, model, inst)
        pidx = K.paper_bg_index(dataset, inst, N)
        if not np.array_equal(Xtr[pidx], bg):
            raise RuntimeError(f"{dataset} i{inst}: paper background rows not reproduced")
        t0 = time.perf_counter()
        Phi = K.tree_phi_rows(ens, x, Xtr)
        phi_sec = time.perf_counter() - t0
        ref = C.path_exact(ens, x, bg)
        diff = K.rel_l2(Phi[pidx].mean(0), ref)
        fx = float(game.predict_rows(np.asarray(x, dtype=np.float32)[None, :])[0])
        fb = game.predict_rows(np.asarray(Xtr, dtype=np.float32))
        scale = max(abs(fx), float(np.abs(fb).max()), 1e-300)
        eff = float(np.abs(Phi.sum(1) - (fx - fb)).max() / scale)
        ok = (diff <= K.TOL_PHI or np.linalg.norm(ref) ** 2 < C.SMALL_NORM) and eff <= K.TOL_ROW_EFF
        base = dict(family="tree", dataset=dataset, model=model, n=n, instance=inst, phi_seconds=phi_sec,
                    check_phi_vs_reference=diff, check_row_efficiency=eff, refused=int(not ok))
        if not ok:
            refused.append(dict(base, reason=f"phi diff {diff:.2e} / row efficiency {eff:.2e}"))
            recs.append(base)
            continue
        rec, rows = K.k1a_instance(Phi, pidx, dataset, inst, smoke)
        s = stored["inst"].get(inst, {})
        rec.update(K.derived_ratios(rec, s.get("nmse_hyb", np.nan)))
        rec.update(best_baseline=stored["best"], nmse_best=s.get("nmse_best", np.nan),
                   hyb_budget=s.get("hyb_budget", np.nan))
        recs.append(dict(base, **rec))
        mc += [dict(family="tree", dataset=dataset, model=model, n=n, instance=inst, **r) for r in rows]
    return dict(k1a=recs, mc=mc, calls=[], refused=refused)


# =========================================================================== black-box sources
class E3EnumSource:
    """E3 poly2/poly3/mlp/knn: per-row tables by enumeration (lookups serve every K1b/K1c game)."""
    family = "e3"

    def __init__(self, dataset: str, model: str) -> None:
        import e3_blackbox as E3

        key = os.path.basename(E3.cache_dir())
        if key != K.E3_REF_CACHE:
            raise RuntimeError(f"E3 cache key {key} != {K.E3_REF_CACHE} (harness changed?)")
        self.E3 = E3
        self.dataset, self.model = dataset, model
        b = E3.load_bundle(dataset)
        self.task = b["task"]
        self.f = E3.output_fn(b["models"][model], model, self.task)
        self.Xtr = np.asarray(b["Xtr"], dtype=np.float64)
        self.N, self.n = self.Xtr.shape
        self.W = K.shapley_matrix(self.n)
        self.T = None

    def prepare(self, inst: int) -> dict:
        E3 = self.E3
        x, bg = E3.game_rows(self.dataset, inst)
        self.x = x
        t0 = time.perf_counter()
        self.T = K.enum_tables(self.f, x, self.Xtr, E3.ENUM_ROWS[self.model])
        self.Phi = self.T @ self.W
        sec = time.perf_counter() - t0
        pidx = K.paper_bg_index(self.dataset, inst, self.N)
        if not np.array_equal(self.Xtr[pidx], bg):
            raise RuntimeError("paper background rows not reproduced")
        tab = self.T[pidx].mean(0)
        if inst < 30:
            ref_t = np.load(E3.table_path(self.dataset, self.model, inst))
            ref_phi = gameinfo_phi(self.dataset, self.model, inst, self.n)
        else:           # smoke: a fresh enumeration of the paper game by the harness
            ref_t = E3.enumerate_table(self.f, x, bg, E3.ENUM_ROWS[self.model])
            ref_phi = E3.shapley_direct(ref_t, self.n)
        tdiff = float(np.abs(tab - ref_t).max() / max(np.abs(ref_t).max(), 1e-300))
        pdiff = K.rel_l2(self.Phi[pidx].mean(0), ref_phi)
        ok = tdiff <= K.TOL_TABLE and (pdiff <= K.TOL_PHI or float(ref_phi @ ref_phi) < C.SMALL_NORM)
        return dict(pidx=pidx, phi_seconds=sec, check_table=tdiff, check_phi_vs_reference=pdiff, ok=ok,
                    reason="" if ok else f"table {tdiff:.2e} / phi {pdiff:.2e}")

    def game(self, idx):
        w = K.counts_of(idx, self.N)
        B = float(w.sum())
        return K.LookupGame((w @ self.T) / B, self.n), (w @ self.Phi) / B


class SvmSource:
    """SVMs through item C's backend: E3 svm (n = 12..16, E3 models) or C1 (n = 30, 79, 101)."""

    def __init__(self, family: str, dataset: str, backend) -> None:
        import e3_blackbox as E3
        import svm_source as S

        self.family, self.dataset, self.model = family, dataset, "svm"
        self.E3, self.S, self.backend = E3, S, backend
        if family == "e3svm":
            b = E3.load_bundle(dataset)
            self.task = b["task"]
            self.sk = b["models"]["svm"]
            self.params = backend.params_of(self.sk, self.task)
            self.Xtr = np.asarray(b["Xtr"], dtype=np.float64)
            self.rows = lambda i: E3.game_rows(dataset, i)
        else:
            d = backend.load(dataset)
            self.task, self.sk, self.params = d["task"], d["model"], d["params"]
            self.f_params = d["f"]
            self.Xtr = np.asarray(d["Xtr"], dtype=np.float64)
            Xte = np.asarray(d["Xte"], dtype=np.float64)
            self.rows = lambda i: (Xte[i], self.Xtr[K.paper_bg_index(dataset, i, len(self.Xtr))])
        # output used by the per-row efficiency check: sklearn for the E3 svm, C's parameter form
        # for C's SVMs (no sklearn object is needed on the cluster for K1)
        self.f = E3.output_fn(self.sk, "svm", self.task) if family == "e3svm" else self.f_params
        self.N, self.n = self.Xtr.shape

    def prepare(self, inst: int) -> dict:
        x, bg = self.rows(inst)
        self.x = np.asarray(x, dtype=np.float64)
        pidx = K.paper_bg_index(self.dataset, inst, self.N)
        if not np.array_equal(self.Xtr[pidx], bg):
            raise RuntimeError("paper background rows not reproduced")
        t0 = time.perf_counter()
        self.Phi = self.S.phi_rows(self.backend, self.params, self.x, self.Xtr)
        sec = time.perf_counter() - t0
        fx = float(self.f(self.x[None, :])[0])
        fb = self.f(self.Xtr)
        scale = max(abs(fx), float(np.abs(fb).max()), 1e-300)
        eff = float(np.abs(self.Phi.sum(1) - (fx - fb)).max() / scale)
        if self.family == "e3svm" and inst < 30:
            ref_phi = gameinfo_phi(self.dataset, "svm", inst, self.n)
        else:
            ref_phi = self.backend.exact(self.params, self.x, bg)
        pdiff = K.rel_l2(self.Phi[pidx].mean(0), ref_phi)
        ok = pdiff <= K.TOL_PHI and eff <= K.TOL_ROW_EFF
        return dict(pidx=pidx, phi_seconds=sec, check_row_efficiency=eff, check_phi_vs_reference=pdiff, ok=ok,
                    reason="" if ok else f"phi {pdiff:.2e} / row efficiency {eff:.2e}")

    def game(self, idx):
        w = K.counts_of(idx, self.N)
        g = self.S.WeightedValueGame(self.backend, self.params, self.x, self.Xtr[np.asarray(idx)])
        return g, (w @ self.Phi) / float(w.sum())


def gameinfo_phi(dataset: str, model: str, inst: int, n: int) -> np.ndarray:
    import pandas as pd

    p = os.path.join(K.EXP, "results", "e3", "gameinfo", f"{dataset}__{model}__i{inst:03d}.csv")
    g = pd.read_csv(p)
    return g[[f"phi_{i}" for i in range(n)]].iloc[0].to_numpy(dtype=np.float64)


# =========================================================================== black-box unit
def blackbox_unit(src, instances, best: str, stored: dict, smoke: bool = False, timeout: float = K.K1_TIMEOUT,
                  policies=None, k1b: bool = True, offbudget: bool = True, unit: str = "") -> dict:
    """K1a + K1b + K1c on one black-box setting.  ``best``: the setting's best baseline at the
    hybrid budget (Table 2 convention); ``stored``: stored B = 20 rows (stored_rows) or empty."""
    ds, model, n, N = src.dataset, src.model, src.n, src.N
    recs, mc, calls, refused = [], [], [], []
    policies = policies or POLICIES
    for inst in instances:
        prep = src.prepare(inst)
        base = dict(family=src.family, dataset=ds, model=model, n=n, instance=inst,
                    phi_seconds=prep["phi_seconds"], check_phi_vs_reference=prep["check_phi_vs_reference"],
                    check_table=prep.get("check_table", np.nan),
                    check_row_efficiency=prep.get("check_row_efficiency", np.nan), refused=int(not prep["ok"]))
        if not prep["ok"]:
            refused.append(dict(base, reason=prep["reason"]))
            recs.append(base)
            continue
        Phi, pidx = src.Phi, prep["pidx"]
        phiN = Phi.mean(0)
        rec, rows = K.k1a_instance(Phi, pidx, ds, inst, smoke)
        mc += [dict(family=src.family, dataset=ds, model=model, n=n, instance=inst, **r) for r in rows]
        ctx = dict(dataset=ds, model=model, n=n, instance=inst, unit=unit, phiN=phiN, timeout=timeout,
                   family=src.family)

        def call(part, policy, draw, method, kind, budget, idx, fn, config, budget_tag="", ctx=ctx):
            game, exact = src.game(idx)
            r = K.run_estimate(fn, game, exact, ctx["phiN"], ctx["timeout"])
            row = dict(dataset=ctx["dataset"], n=ctx["n"], model=ctx["model"], instance=ctx["instance"],
                       method=method, kind=kind, config=config, budget_tag=budget_tag or policy, budget=budget,
                       seed=ctx["instance"], ground_truth="per_row_exact", part=part, policy=policy, draw=draw,
                       bg_size=len(idx), target="empirical", setting_source=ctx["family"], unit=ctx["unit"], **r)
            row["predictions"] = r["n_distinct"] * len(idx)
            calls.append(K.finish_row(row))
            return row

        def hybrid_fn(_inst=inst):
            return K.rule_fn("hybrid", n, _inst)

        # ---- the hybrid on the paper's game (B = 20): nmse_hyb for C's SVMs, reproduction check
        r_paper = call("K1b", "paper20", 0, "hybrid", "rule", C.rule_count("hybrid", n, inst), pidx, hybrid_fn(),
                       f"shapcub hybrid seed={inst}", "hybrid")
        hyb_budget = int(r_paper["n_distinct"])
        s = stored.get("inst", {}).get(inst, {})
        nmse_hyb = s.get("nmse_hyb", np.nan) if src.family in ("e3", "e3svm") else r_paper["nmse"]
        rec.update(K.derived_ratios(rec, nmse_hyb))
        rec.update(best_baseline=best, nmse_best=s.get("nmse_best", np.nan), hyb_budget=hyb_budget,
                   nmse_hyb_in_unit=r_paper["nmse"])
        if np.isfinite(s.get("nmse_hyb", np.nan)):
            a, b_ = r_paper["nmse"], s["nmse_hyb"]
            rec["repro_rel_diff"] = 0.0 if (a < K.FLOOR and b_ < K.FLOOR) else abs(a - b_) / max(abs(b_), 1e-300)
            rec["repro_ok"] = int(rec["repro_rel_diff"] <= 1e-10)
        recs.append(dict(base, **rec))

        # ---- K1b: own-game error at B = 100, 500 (first draw of K1a), B = 20 for pairing
        if k1b and (inst in K.K1B_INSTANCES or smoke):
            for B in (20,) + K.K1B_B:
                if B >= N:
                    continue
                idx = pidx if B == 20 else K.mc_draws(ds, inst, B, N, R=1, smoke=smoke)[0]
                tag = "paper20" if B == 20 else f"B{B}"
                if B != 20:
                    call("K1b", tag, 0, "hybrid", "rule", C.rule_count("hybrid", n, inst), idx, hybrid_fn(),
                         f"shapcub hybrid seed={inst}", "hybrid")
                call("K1b", tag, 0, "hermite(2,2)", "rule", C.rule_count("hermite(2,2)", n, inst), idx,
                     K.rule_fn("hermite(2,2)", n, inst), f"shapcub hermite(2,2) seed={inst}", "hermite(2,2)")
                if best:
                    call("K1b", tag, 0, best, "baseline", hyb_budget, idx, K.baseline_fn(best, n, hyb_budget, inst),
                         C.baseline_config(best, n, hyb_budget), "hybrid")

        # ---- K1c: fixed prediction budget P = 20 x n_distinct(hybrid)
        P = 20 * hyb_budget
        counts = {r: C.rule_count(r, n, inst) for r in ("hermite(2,2)", "hermite(2,1)", "hermite(1,1)")}
        plan = {
            "P0": ("hybrid", "rule", 20, None),
            "P1": ("hermite(2,2)", "rule", P // counts["hermite(2,2)"], None),
            "P2": ("hermite(2,1)", "rule", P // counts["hermite(2,1)"], None),
            "P3": ("hermite(1,1)", "rule", min(4000, P // counts["hermite(1,1)"]), None),
            "P4": ("KernelSHAP", "baseline", 100, 2 * ((P // 100) // 2)),
            "P5": ("KernelSHAP", "baseline", 500, 2 * ((P // 500) // 2)),
            "P6": ("PermutationAntithetic", "baseline", 100, 2 * ((P // 100) // 2)),
            "P7": ("PermutationAntithetic", "baseline", 500, 2 * ((P // 500) // 2)),
            "P8": (best, "baseline", 20, hyb_budget),
            "P9": ("enumeration", "exact", P // (1 << n) if n <= 16 else 0, (1 << n) if n <= 16 else None),
        }
        for pol in policies:
            method, kind, B, m = plan[pol]
            reason = ""
            if pol == "P9" and n > 16:
                reason = "skipped:n>16"
            elif pol == "P8" and not method:
                reason = "skipped:no_best_baseline"
            elif B < 1:
                reason = "skipped:bg_size<1"
            elif kind == "baseline" and (m < 2 * n or m >= 2 ** n):
                reason = f"skipped:budget_outside_range(m={m})"
            if reason:
                calls.append(K.finish_row(dict(dataset=ds, n=n, model=model, instance=inst, method=method or "",
                                               kind=kind, budget=m if m else np.nan, part="K1c", policy=pol,
                                               status=reason, bg_size=B, unit=unit, setting_source=src.family,
                                               target="empirical", seed=inst)))
                continue
            for d in range(K.K1C_DRAWS):
                idx = K.k1c_draw(ds, inst, B, d, N, smoke)
                if pol == "P9":
                    w = K.counts_of(idx, N)
                    est = (w @ Phi) / B
                    tn = float(phiN @ phiN)
                    row = dict(dataset=ds, n=n, model=model, instance=inst, method="enumeration", kind="exact",
                               config="all 2^n coalitions (exact own game)", budget=1 << n, n_distinct=1 << n,
                               seed=inst, nmse=0.0, status="ok", part="K1c", policy=pol, draw=d, bg_size=B,
                               predictions=(1 << n) * B, target="empirical", setting_source=src.family, unit=unit,
                               nmse_target=float(((est - phiN) ** 2).sum() / tn) if tn >= C.SMALL_NORM else np.nan,
                               target_norm_sq=tn, ground_truth="per_row_exact")
                    calls.append(K.finish_row(row))
                    continue
                if kind == "rule":
                    cnt = C.rule_count(method, n, inst)
                    call("K1c", pol, d, method, kind, cnt, idx, K.rule_fn(method, n, inst),
                         f"shapcub {method} seed={inst}", method)
                else:
                    call("K1c", pol, d, method, kind, m, idx, K.baseline_fn(method, n, m, inst),
                         C.baseline_config(method, n, m), pol)
        if offbudget and (inst in K.K1B_INSTANCES or smoke):
            for B in K.K1B_B:
                idx = K.k1c_draw(ds, inst, B, 0, N, smoke)
                call("K1c", f"off_B{B}", 0, "hybrid", "rule", C.rule_count("hybrid", n, inst), idx, hybrid_fn(),
                     f"shapcub hybrid seed={inst}", "hybrid")
    return dict(k1a=recs, mc=mc, calls=calls, refused=refused)
