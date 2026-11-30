"""Item J: methods on one game.

* ``core_game``: the frozen hybrid with its free levels H(2,2) and Simpson, the exact-midpoint
  oracles, hybrid / Simpson averaged over L = 1, 4, 16 random column flips, the ``+eff`` versions,
  the error split as in item B (q, a, x, qs, as, xs, QF), the per-game predictions (quadrature part,
  array part, flip MSE) and the identity gates.
* ``regression_on_E``: KernelSHAP@E (minimum-norm kADD-SHAP order 1) and kADDSHAP-3@E on the
  hybrid's own coalition set, "own" weighting, by the shared solver, all games of one column seed in
  one factorisation.
* ``baseline_call``: kADDSHAP-3 (shapiq's own paired sample, shared minimum-norm solver), OddSHAP
  eta 10 / 5 (LightGBM surrogate asserted), PermutationAntithetic, at a given budget.

Rows carry the header of ``experiments/results/e3/all_rows.csv`` followed by ``J_COLUMNS``.
"""
from __future__ import annotations

import os
import sys
import time
from functools import lru_cache
from fractions import Fraction

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REV = os.path.dirname(HERE)
for _p in (REV, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import shared._paths  # noqa: E402,F401  (frozen library first, then experiments/)

import common as C  # noqa: E402
import games as G  # noqa: E402

E3_COLUMNS = ["dataset", "n", "model", "nominal_depth", "realised_order", "instance", "method", "kind", "config",
              "budget_tag", "budget", "n_distinct", "seed", "nmse", "sq_err", "exact_norm_sq", "small_norm",
              "max_abs_err", "efficiency_gap", "seconds", "maxrss_mb", "status", "ground_truth", "gt_rel_diff",
              "n_active", "n_terms", "underdetermined", "n_zero", "warnings", "n_features_used"]
J_COLUMNS = ["game_id", "rel_err", "q", "a", "x", "qs", "as", "xs", "QF", "pred_q", "pred_a", "pred_flip_nmse",
             "L", "array_rows", "array_seed", "null_max_abs", "null_rms", "null_rel", "gap_rel", "seconds_eval",
             "threads", "warn_status", "warn_fired", "fired_values", "fired_D3", "fired_D4", "gap_stat", "R_stat",
             "floor_G", "floor_R", "s_end", "pair_nmse", "pair_trap_nmse", "live_raw_maxdiff", "live_adj_maxdiff",
             "solver"]
ROW_COLUMNS = E3_COLUMNS + J_COLUMNS
CHECK_COLUMNS = ["game_id", "dataset", "n", "model", "instance", "check", "method", "value", "tol", "passed"]

RULE_ROWS = ["hybrid", "hermite(2,2)", "simpson_oa", "hybrid_flipL1", "hybrid_flipL4", "hybrid_flipL16",
             "simpson_flipL1", "simpson_flipL4", "simpson_flipL16"]
ORACLE_ROWS = ["hybrid_exactmid", "simpson_exactmid"]
LINEAR_METHODS = RULE_ROWS + ORACLE_ROWS + [m + "+eff" for m in RULE_ROWS + ORACLE_ROWS] + ["KernelSHAP@E", "kADDSHAP-3@E"]
FLIP_L = (1, 4, 16)
TOL_ID = 1e-10          # identity gates, relative to ||phi||
EXACT_NMSE = 1e-20
BASELINES = ["kADDSHAP-3", "OddSHAP", "OddSHAP-eta5", "PermutationAntithetic"]
BASE_CONFIG = {
    "kADDSHAP-3": ("shapiq kADDSHAP order 3 paired (shapiq 1.8.0 sample and weights); minimum-norm solve by "
                   "rev/shared/kadd_kernel (exact efficiency)"),
    "OddSHAP": "shapiq OddSHAP eta=10 (default); LightGBM surrogate asserted",
    "OddSHAP-eta5": "shapiq OddSHAP eta=5; LightGBM surrogate asserted",
    "PermutationAntithetic": "antithetic permutation pairs (batched)",
}


# ------------------------------------------------------------------------------ constants
@lru_cache(maxsize=None)
def e_const(rule: str, k: int) -> Fraction:
    from shapcub import theory

    if rule == "hybrid":
        return theory.quadrature_error_constant(theory.HYBRID_CONDITIONS, k)
    if rule == "simpson_oa":
        return theory.quadrature_error_constant(theory.SIMPSON_CONDITIONS, k)
    if rule == "hermite(2,2)":
        return theory.error_constant(2, 2, k)
    raise ValueError(rule)


def size_sum(game: G.Game, rule: str) -> np.ndarray:
    """sum_{T containing i} m(T) e_rule(|T|): the exact quadrature error vector of the rule (for
    the hybrid and Simpson: with the exact midpoint)."""
    return game.size_sum(lambda t: float(e_const(rule, t)), lambda t: e_const(rule, t))


def weights():
    from shapcub.rules import _W_HYBRID, _W_SIMPSON

    return _W_HYBRID, _W_SIMPSON


# ------------------------------------------------------------------------------ row helpers
def base_row(game: G.Game, gt_rel_diff: float) -> dict:
    c = game.cell
    order = max([len(T) for T in game.groups] + ([len(game.thr_G)] if game.thr_G is not None and game.lam else [0]))
    return dict(dataset=c.sweep, n=game.n, model=c.label,
                nominal_depth=c.k if c.family == "sparse" else G.resolve_g(c, game.n),
                realised_order=order, instance=game.rep,
                ground_truth="closed_form" + (";enum" if game.n <= 17 else ""), gt_rel_diff=gt_rel_diff,
                n_active=G.n_active(game.n), n_features_used=G.n_active(game.n), game_id=game.gid, threads=1,
                array_seed=G.column_seed(game.rep), warnings="")


def err_fields(est: np.ndarray, phi: np.ndarray, v0: float, vN: float, nulls: np.ndarray) -> dict:
    norm = float(phi @ phi)
    d = est - phi
    sq = float(d @ d)
    out = dict(sq_err=sq, exact_norm_sq=norm, small_norm=int(norm < C.SMALL_NORM), max_abs_err=float(np.abs(d).max()),
               efficiency_gap=float(est.sum() - (vN - v0)), n_zero=int(np.sum((est == 0.0) & (phi != 0.0))),
               status="ok")
    if not np.isfinite(est).all():
        out.update(status="error:non_finite_estimate", nmse=np.nan, rel_err=np.nan)
    elif norm >= C.SMALL_NORM:
        out["nmse"] = sq / norm
        out["rel_err"] = float(np.sqrt(out["nmse"]))
    else:
        out.update(status="ok:small_norm", nmse=np.nan, rel_err=np.nan)
    rms_phi = float(np.sqrt(norm / len(phi))) if norm > 0 else np.nan
    z = est[nulls]
    out["null_max_abs"] = float(np.abs(z).max()) if len(z) else np.nan
    out["null_rms"] = float(np.sqrt(np.mean(z ** 2))) if len(z) else np.nan
    out["null_rel"] = out["null_rms"] / rms_phi if rms_phi and np.isfinite(rms_phi) else np.nan
    sabs = float(np.abs(phi).sum())
    out["gap_rel"] = abs(out["efficiency_gap"]) / sabs if sabs > 0 else np.nan
    return out


def split(est: np.ndarray, exactmid: np.ndarray, phi: np.ndarray) -> dict:
    """Error split as item B: Q = exactmid - phi, A = est - exactmid."""
    ns = max(float(phi @ phi), 1e-300)
    Q, A = exactmid - phi, est - exactmid
    q, a, x = float(Q @ Q / ns), float(A @ A / ns), float(2 * (Q @ A) / ns)
    nmse = float((est - phi) @ (est - phi) / ns)
    out = dict(q=q, a=a, x=x, QF=q / (q + a) if q + a > 0 else np.nan)
    if nmse >= 1e-16:
        out.update(qs=q / nmse, **{"as": a / nmse}, xs=x / nmse)
    else:
        out.update(qs=np.nan, **{"as": np.nan}, xs=np.nan)
    return out


def check(checks: list, game: G.Game, name: str, method: str, value: float, tol: float, passed=None) -> None:
    if passed is None:
        passed = bool(np.isfinite(value) and value <= tol)
    checks.append(dict(game_id=game.gid, dataset=game.cell.sweep, n=game.n, model=game.cell.label,
                       instance=game.rep, check=name, method=method, value=float(value), tol=float(tol),
                       passed=passed))


# ------------------------------------------------------------------------------ array predictions
def pred_array_part(game: G.Game, A: np.ndarray) -> np.ndarray | None:
    """Predicted array part (8/15)(hBz(A) - Bz) of the hybrid from row fractions, sparse games only
    (dividends of size <= 4 contribute exactly 0 by strength 5)."""
    if game.thr_G is not None and game.lam != 0.0:
        return None
    from predict import group_array_part

    out = np.zeros(game.n)
    for T, c in zip(game.groups, game.coefs):
        if len(T) >= 5:
            out += c * group_array_part(A, T)
    return out


def _walsh_sq_counts(codes: np.ndarray, bits: int, N: int) -> np.ndarray:
    """c_A(W)^2 for every W (local mask) from the pattern codes of the projected array."""
    h = np.bincount(codes, minlength=1 << bits).astype(np.float64)
    m = 1
    while m < len(h):
        h = h.reshape(-1, 2, m)
        h = np.concatenate([h[:, 0] + h[:, 1], h[:, 0] - h[:, 1]], axis=1).reshape(-1)
        m *= 2
    return (h / N) ** 2




def flip_variance(game: G.Game, A: np.ndarray, max_k: int = 12) -> np.ndarray | None:
    """V_i = sum_U beta_U^2 c_A(U sd {i})^2 (the closed form),
    for sparse games whose residual dividends have size <= max_k, and threshold games with
    g <= max_k.  Returns None when not computed."""
    N, n = A.shape
    Ai = A.astype(np.int64)
    if game.thr_G is not None and game.lam != 0.0:
        g, q = len(game.thr_G), game.thr_q
        if g > max_k:
            return None
        groups = [tuple(int(x) for x in game.thr_G)]
        bu = {}
        for u in range(5, g + 1):
            bu[u] = game.lam * float(sum(Fraction(__import__("math").comb(g - u, t - u)) * G.thr_dividend(t, q)
                                         * Fraction(1, 2 ** t) for t in range(max(u, q), g + 1)))
        owned = {groups[0]: [(W, bu[bin(W).count("1")] ** 2) for W in range(1 << g) if bin(W).count("1") >= 5]}
    else:
        big = [T for T in game.groups if len(T) >= 5]
        if not big:
            return np.zeros(n)
        if max(len(T) for T in big) > max_k:
            return None
        beta = game.walsh_sparse()
        groups = sorted(set(big), key=lambda T: (-len(T), T))
        seen, owned = set(), {}
        for T in groups:
            lst = []
            k = len(T)
            for W in range(1 << k):
                if bin(W).count("1") < 5:
                    continue
                U = tuple(T[j] for j in range(k) if (W >> j) & 1)
                if U in seen:
                    continue
                seen.add(U)
                lst.append((W, beta[U] ** 2))
            owned[T] = lst
    V = np.zeros(n)
    for T, lst in owned.items():
        if not lst:
            continue
        k = len(T)
        Ws = np.array([w for w, _ in lst], dtype=np.int64)
        b2 = np.array([b for _, b in lst])
        code = np.zeros(N, dtype=np.int64)
        for j, t in enumerate(T):
            code |= Ai[:, t] << j
        cT = _walsh_sq_counts(code, k, N)        # natural (Hadamard) order: position = mask W
        inT = set(T)
        for j, t in enumerate(T):               # i in T: W = U sd {i} within T
            V[t] += float(b2 @ cT[Ws ^ (1 << j)])
        for i in range(n):                      # i not in T: W = U + {i}
            if i in inT:
                continue
            c1 = _walsh_sq_counts(code | (Ai[:, i] << k), k + 1, N)
            V[i] += float(b2 @ c1[Ws | (1 << k)])
    return V


# ------------------------------------------------------------------------------ live-library worker
class WarnClient:
    """The current library in a separate process (warn_worker.py); one JSON line per game."""

    def __init__(self) -> None:
        import json
        import subprocess

        self._json = json
        env = dict(os.environ)
        env.pop("PYTHONPATH", None)
        self.p = subprocess.Popen([sys.executable, "-I", os.path.join(HERE, "warn_worker.py")],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env, bufsize=1)
        self.hello = json.loads(self.p.stdout.readline())

    def __call__(self, game: G.Game, seed: int) -> dict:
        self.p.stdin.write(self._json.dumps(dict(spec=game.spec(), seed=seed)) + "\n")
        self.p.stdin.flush()
        line = self.p.stdout.readline()
        if not line:
            raise RuntimeError("warn_worker died")
        return self._json.loads(line)

    def close(self) -> None:
        try:
            self.p.stdin.close()
            self.p.wait(timeout=30)
        except Exception:  # noqa: BLE001
            self.p.kill()


# ------------------------------------------------------------------------------ core
def exact_quantities(game: G.Game, enumerate_small: bool = True) -> dict:
    phi, bz = game.shapley(), game.banzhaf()
    v0, vN = game.grand_values()
    out = dict(phi=phi, bz=bz, v0=v0, vN=vN, gt_rel_diff=np.nan)
    if enumerate_small and game.n <= 17:
        import e3_blackbox

        t = G.enumerate_values(game)
        pe = e3_blackbox.shapley_direct(t, game.n)
        out["gt_rel_diff"] = float(np.linalg.norm(pe - phi) / max(np.linalg.norm(phi), 1e-300))
    return out


def array_of(n: int, seed) -> np.ndarray:
    from shapcub import designs

    return np.array(designs.assign_columns(n, None, seed), dtype=bool)


def flip_counts(n: int, A: np.ndarray, F: np.ndarray, Ls=FLIP_L) -> dict:
    """Distinct coalitions of D(2,2) + the first L flipped arrays (hybrid) and of the Simpson nodes
    (empty, singletons, n-1 sets, grand) + the first L flipped arrays."""
    from shapcub import designs

    eye = np.eye(n, dtype=bool)
    simp = np.vstack([np.zeros((1, n), bool), eye, ~eye, np.ones((1, n), bool)])
    D = designs.end_layers(n, 2, 2)
    out = {}
    for L in Ls:
        arr = np.vstack([A ^ F[l][None, :] for l in range(L)])
        out[("hybrid", L)] = len(designs.unique_coalitions(np.vstack([D, arr]))[0])
        out[("simpson", L)] = len(designs.unique_coalitions(np.vstack([simp, arr]))[0])
    return out


def core_game(game: G.Game, warn: WarnClient | None = None, exact: dict | None = None) -> tuple[list, list, dict]:
    """(rows, checks, error vectors by method) of the closed-form side for one game."""
    import shapcub
    from shapcub import theory

    WH, WS = weights()
    n, c = game.n, game.cell
    s = G.column_seed(game.rep)
    ex = exact or exact_quantities(game)
    phi, bz, v0, vN = ex["phi"], ex["bz"], ex["v0"], ex["vN"]
    nphi = float(np.linalg.norm(phi))
    rows, checks, errs = [], [], {}
    br = base_row(game, ex["gt_rel_diff"])
    if game.n <= 17:
        check(checks, game, "C1_enum", "", ex["gt_rel_diff"], TOL_ID)
    check(checks, game, "C1_efficiency", "", abs(phi.sum() - (vN - v0)) / max(np.abs(phi).sum(), 1e-300), TOL_ID)

    # --- hybrid with its levels
    cg = C.CountedGame(game)
    game.eval_seconds = 0.0
    t0 = time.perf_counter()
    res = shapcub.hybrid(cg, n, seed=s, levels=True)
    sec_h = time.perf_counter() - t0
    ev_h = game.eval_seconds
    lv = {r.rule: r for r in res.levels}
    check(checks, game, "C8_neval", "hybrid", abs(res.n_evaluations - cg.n_distinct), 0)
    A = array_of(n, s)
    nd = res.nodes
    hyb_em = WH @ np.array([nd["g0"], nd["dg0"], bz, nd["g1"], nd["dg1"]])
    sim_em = WS @ np.array([nd["g0"], bz, nd["g1"]])

    # --- flips
    F = G.flip_masks(c, n, game.rep)
    cgF = C.CountedGame(game)
    hv, sv = [], []
    sec_f, ev_f, nd_f = {}, {}, {}
    game.eval_seconds = 0.0
    t0 = time.perf_counter()
    for l in range(G.N_FLIPS):
        r = shapcub.hybrid(cgF, n, array=A ^ F[l][None, :], seed=None, levels=True, check_array=(n <= 33))
        if l == 0:
            check(checks, game, "C8_neval", "hybrid_flipL1", abs(r.n_evaluations - cgF.n_distinct), 0)
        hv.append(r.values)
        sv.append([x for x in r.levels if x.rule == "simpson_oa"][0].values)
        if l + 1 in FLIP_L:
            sec_f[l + 1] = time.perf_counter() - t0
            ev_f[l + 1] = game.eval_seconds
            nd_f[l + 1] = cgF.n_distinct
    fc = flip_counts(n, A, F)
    for L in FLIP_L:
        check(checks, game, "C8_neval", f"hybrid_flipL{L}", abs(fc[("hybrid", L)] - nd_f[L]), 0)

    # --- predictions per game
    pq_h = size_sum(game, "hybrid")
    pq_s = size_sum(game, "simpson_oa")
    pe_22 = size_sum(game, "hermite(2,2)")
    pa = pred_array_part(game, A)
    V = flip_variance(game, A)
    ns = max(nphi ** 2, 1e-300)
    check(checks, game, "C3_Q_hybrid", "hybrid", np.linalg.norm((hyb_em - phi) - pq_h) / max(nphi, 1e-300), TOL_ID)
    check(checks, game, "C3_Q_simpson", "simpson_oa", np.linalg.norm((sim_em - phi) - pq_s) / max(nphi, 1e-300), TOL_ID)
    check(checks, game, "C3_H22", "hermite(2,2)",
          np.linalg.norm((lv["hermite(2,2)"].values - phi) - pe_22) / max(nphi, 1e-300), TOL_ID)
    A_h = res.values - hyb_em
    A_s = lv["simpson_oa"].values - sim_em
    check(checks, game, "C3_A_simpson_5_4", "simpson_oa", np.linalg.norm(A_s - 1.25 * A_h) / max(nphi, 1e-300), TOL_ID)
    if pa is not None:
        check(checks, game, "C3_A_hybrid", "hybrid", np.linalg.norm(A_h - pa) / max(nphi, 1e-300), TOL_ID)

    # --- assemble the estimates
    est = {
        "hybrid": (res.values, "rule", res.n_evaluations, res.n_evaluations, sec_h, ev_h, hyb_em, 0),
        "hermite(2,2)": (lv["hermite(2,2)"].values, "rule", lv["hermite(2,2)"].n_evaluations,
                         lv["hermite(2,2)"].n_evaluations, np.nan, np.nan, None, 0),
        "simpson_oa": (lv["simpson_oa"].values, "rule", lv["simpson_oa"].n_evaluations,
                       lv["simpson_oa"].n_evaluations, np.nan, np.nan, sim_em, 0),
    }
    for L in FLIP_L:
        est[f"hybrid_flipL{L}"] = (np.mean(hv[:L], axis=0), "rule", fc[("hybrid", L)], nd_f[L], sec_f[L], ev_f[L],
                                   hyb_em, L)
        est[f"simpson_flipL{L}"] = (np.mean(sv[:L], axis=0), "rule", fc[("simpson", L)], fc[("simpson", L)],
                                    np.nan, np.nan, sim_em, L)
    est["hybrid_exactmid"] = (hyb_em, "oracle", np.nan, np.nan, np.nan, np.nan, None, 0)
    est["simpson_exactmid"] = (sim_em, "oracle", np.nan, np.nan, np.nan, np.nan, None, 0)
    configs = {
        "hybrid": "frozen shapcub.hybrid(levels=True), column seed = rep mod 5",
        "hermite(2,2)": "level H(2,2) of the hybrid call",
        "simpson_oa": "level simpson_oa of the hybrid call (same array, same midpoint)",
        "hybrid_exactmid": "_W_HYBRID . (g0, dg0, exact Banzhaf, g1, dg1) from the hybrid's nodes (oracle)",
        "simpson_exactmid": "_W_SIMPSON . (g0, exact Banzhaf, g1) from the hybrid's nodes (oracle)",
    }
    live = warn(game, s) if warn is not None else None
    if live is not None and live.get("ok"):
        live["_I_exact"] = game.pair_index()
    for name, (e, kind, budget, ndist, sec, evs, em, L) in est.items():
        for eff in (False, True):
            v = e - (e.sum() - (vN - v0)) / n if eff else e
            m = name + ("+eff" if eff else "")
            row = dict(br, method=m, kind=kind + ("_effcorr" if eff else ""),
                       config=configs.get(name, f"mean of {L} frozen hybrids on A ^ F_l (S convention); "
                                                f"{'Simpson levels' if name.startswith('simpson') else 'hybrid values'}")
                       + ("; minus gap/n" if eff else ""),
                       budget_tag=name, budget=budget, n_distinct=ndist, seed=s, seconds=sec if not eff else np.nan,
                       seconds_eval=evs if not eff else np.nan, maxrss_mb=C.maxrss_mb(), L=L if L else np.nan,
                       array_rows=len(A) if name not in ("hermite(2,2)", "hybrid_exactmid", "simpson_exactmid") else np.nan,
                       n_terms=np.nan, underdetermined=np.nan)
            row.update(err_fields(v, phi, v0, vN, game.nulls))
            if em is not None and not eff:
                row.update(split(v, em, phi))
            if name == "hybrid" and not eff:
                row["pred_q"] = float(pq_h @ pq_h / ns)
                row["pred_a"] = float(pa @ pa / ns) if pa is not None else np.nan
            if name == "simpson_oa" and not eff:
                row["pred_q"] = float(pq_s @ pq_s / ns)
                row["pred_a"] = float(1.5625 * pa @ pa / ns) if pa is not None else np.nan
            if name == "hermite(2,2)" and not eff:
                row["pred_q"] = float(pe_22 @ pe_22 / ns)
            if name.startswith("hybrid_flipL") and not eff and V is not None:
                row["pred_flip_nmse"] = float((pq_h @ pq_h + (256.0 / 225.0) / L * V.sum()) / ns)
            if name == "hybrid" and live is not None:
                _attach_live(row, live, res.values, phi, n)
            if name == "hybrid" and eff and live is not None and live.get("ok"):
                adj = np.asarray(live["adjusted"])
                row["live_adj_maxdiff"] = float(np.abs(adj - v).max() / max(np.abs(phi).max(), 1e-300))
            rows.append(row)
            errs[m] = v - phi
            if eff and np.isfinite(row.get("nmse", np.nan)):     # check 4: projection never hurts
                raw = [r for r in rows if r["method"] == name][0]
                if np.isfinite(raw.get("nmse", np.nan)):
                    check(checks, game, "C4_effproj", name, max(0.0, row["nmse"] - raw["nmse"]),
                          1e-12 * raw["nmse"] + 1e-28)
    # exactness gates (check 2)
    k_low = (game.lam == 0.0) or (c.family == "sparse" and c.k <= 4)
    k_emid_h = c.family == "sparse" and (c.k <= 6 or game.lam == 0.0)
    for r in rows:
        m = r["method"]
        base = m.replace("+eff", "")
        exact_expected = k_low or (base == "hybrid_exactmid" and k_emid_h)
        if base == "simpson_exactmid":
            exact_expected = k_low
        if exact_expected and r["status"] == "ok":
            check(checks, game, "C2_exact", m, r["nmse"], EXACT_NMSE)
    if live is not None:
        if live.get("ok"):
            check(checks, game, "C6_live_raw", "hybrid", rows[0]["live_raw_maxdiff"], 1e-12)
            check(checks, game, "C6_live_adj", "hybrid+eff",
                  [r for r in rows if r["method"] == "hybrid+eff"][0]["live_adj_maxdiff"], 1e-12)
        else:
            check(checks, game, "C6_live_ok", "hybrid", 1.0, 0.0, passed=False)
    return rows, checks, errs


def _attach_live(row: dict, live: dict, frozen: np.ndarray, phi: np.ndarray, n: int) -> None:
    if not live.get("ok"):
        row["warn_status"] = "error:" + str(live.get("error", ""))[:120]
        return
    raw = np.asarray(live["raw"])
    sc = max(np.abs(phi).max(), 1e-300)
    row["live_raw_maxdiff"] = float(np.abs(raw - frozen).max() / sc)
    fired = int(live["fired"])
    bits = live["bits"]
    row.update(warn_status=live["status"], warn_fired=fired,
               fired_values=int(bool(fired & (bits["D1"] | bits["D2"] | bits["D4"] | bits["D6"]))),
               fired_D3=int(bool(fired & bits["D3"])), fired_D4=int(bool(fired & bits["D4"])),
               gap_stat=live["gap"], R_stat=live["R"], floor_G=live["floor_G"], floor_R=live["floor_R"],
               s_end=live["s_end"])
    I = live.get("_I_exact")
    if I is not None:
        iu = np.triu_indices(n, 1)
        den = float(np.sum(I[iu] ** 2))
        for key, col in (("pair_index", "pair_nmse"), ("pair_trap", "pair_trap_nmse")):
            P = np.asarray(live[key])
            row[col] = float(np.sum((P[iu] - I[iu]) ** 2) / den) if den > 0 else np.nan


def linearity_checks(games_by_label: dict, errs: dict, checks: list, methods=None) -> None:
    """Check 5: e(rho) = e(0) + (lam_rho / lam_pure) e(pure) for every linear method; the
    proportional form only where the method is exact at rho = 0.  ``games_by_label``: label -> Game
    of one J_amplitude rep (same draw), ``errs``: label -> {method: error vector}."""
    g0 = games_by_label.get("k8_s8_pm_rho0")
    gp = games_by_label.get("k8_s8_pm_pure")
    if g0 is None or gp is None:
        return
    e0, ep = errs["k8_s8_pm_rho0"], errs["k8_s8_pm_pure"]
    for lab, g in games_by_label.items():
        if lab in ("k8_s8_pm_rho0", "k8_s8_pm_pure"):
            continue
        t = g.lam / gp.lam
        nphi = float(np.linalg.norm(g.shapley()))
        for m in (methods or LINEAR_METHODS):
            if m not in errs[lab] or m not in e0 or m not in ep:
                continue
            pred = e0[m] + t * ep[m]
            den = np.linalg.norm(e0[m]) + t * np.linalg.norm(ep[m]) + 1e-12 * nphi
            check(checks, g, "C5_affine", m, float(np.linalg.norm(errs[lab][m] - pred) / den), 1e-9)
            n0 = float(e0[m] @ e0[m]) / max(float(g0.shapley() @ g0.shapley()), 1e-300)
            if n0 <= EXACT_NMSE and np.linalg.norm(ep[m]) > 0 and float(g.cell.rho) >= 1e-6:
                # proportional form, only for methods exact at rho = 0: ||e(rho)|| / lam = ||e(pure)|| / lam_pure
                ref = np.linalg.norm(ep[m]) / gp.lam
                r = abs(np.linalg.norm(errs[lab][m]) / g.lam - ref) / ref
                check(checks, g, "C5_proportional", m, r, 1e-6)


# ------------------------------------------------------------------------------ regressions on E
def coalition_set(n: int, seed: int) -> np.ndarray:
    from shapcub import designs

    return designs.unique_coalitions(np.vstack([designs.end_layers(n, 2, 2), array_of(n, seed)]))[0]


def own_weights(E: np.ndarray, which: str) -> np.ndarray:
    from shared import fixed_sampler as FS

    n = E.shape[1]
    if which == "KernelSHAP":
        ap = C.stable_regression("KernelSHAP")(n, pairing_trick=True, random_state=0)
    else:
        ap = C.stable_regression("kADDSHAP")(n, max_order=3, pairing_trick=True, random_state=0)
    la = FS.weighting_log_adj(E, "own", ap._sampler._sampling_weights)
    return np.exp(ap._init_log_kernel_weights(1)[E.sum(1)] + la)


def regression_on_E(n: int, seed: int, games: list, exacts: list) -> tuple[list, list, dict]:
    """KernelSHAP@E (kADD order 1) and kADDSHAP-3@E on E for all ``games`` (same column seed)."""
    from shared import kadd_kernel

    E = coalition_set(n, seed)
    rows, checks, errs = [], [], {}
    V = np.empty((len(E), len(games)))
    evs = []
    for j, g in enumerate(games):
        g.eval_seconds = 0.0
        V[:, j] = g.values(E)
        evs.append(g.eval_seconds)
    out = {}
    for name, order, wk in (("KernelSHAP@E", 1, "KernelSHAP"), ("kADDSHAP-3@E", 3, "kADDSHAP")):
        w = own_weights(E, wk)
        t0 = time.perf_counter()
        res = kadd_kernel.solve_kadd(E, w, V, order=order)
        out[name] = (res, time.perf_counter() - t0)
    for j, (g, ex) in enumerate(zip(games, exacts)):
        br = base_row(g, ex["gt_rel_diff"])
        errs[g.gid] = {}
        for name, (res, sec) in out.items():
            est = res.phi[:, j]
            row = dict(br, method=name, kind="regression_on_E",
                       config=(f"minimum-norm kADD-SHAP order {res.order} on the hybrid's coalition set E, weighting "
                               "'own' (shapiq kernel x own size distribution), rev/shared/kadd_kernel; "
                               f"one factorisation for {len(games)} games"),
                       budget_tag="hybrid", budget=len(E), n_distinct=len(E), seed=seed,
                       seconds=sec / len(games), seconds_eval=evs[j], maxrss_mb=C.maxrss_mb(),
                       n_terms=float(C.n_model_terms(g.n, res.order)), underdetermined=np.nan,
                       solver=res.tag(), warnings="" if res.separated else "kadd_kernel rank not separated")
            row.update(err_fields(est, ex["phi"], ex["v0"], ex["vN"], g.nulls))
            rows.append(row)
            errs[g.gid][name] = est - ex["phi"]
            if (g.lam == 0.0 or (g.cell.family == "sparse" and g.cell.k <= 4)) and name == "kADDSHAP-3@E" \
                    and row["status"] == "ok":
                check(checks, g, "C2_exact", name, row["nmse"], EXACT_NMSE)
        check(checks, g, "C9_solver_separated", "kADDSHAP-3@E", 0.0 if out["kADDSHAP-3@E"][0].separated else 1.0, 0.0)
    return rows, checks, errs


def regression_reference_checks(n: int, seed: int, games: list, exacts: list, checks: list) -> None:
    """Check 7 and the shapiq-path validation of the shared solver on E (n <= 33, <= 3 games):
    K3 == kADD-4 and KS == kADD-2 (full path), and the shapiq estimators on a FixedSampler."""
    from shared import fixed_sampler as FS
    from shared import kadd_kernel

    E = coalition_set(n, seed)
    games, exacts = games[:3], exacts[:3]
    V = np.column_stack([g.values(E) for g in games])
    for name, lo, hi, wk in (("KernelSHAP@E", 1, 2, "KernelSHAP"), ("kADDSHAP-3@E", 3, 4, "kADDSHAP")):
        w = own_weights(E, wk)
        a = kadd_kernel.solve_kadd(E, w, V, order=lo).phi
        b = kadd_kernel.solve_kadd(E, w, V, order=hi, path="full").phi
        for j, g in enumerate(games):
            nphi = np.linalg.norm(exacts[j]["phi"])
            check(checks, g, f"C7_order{lo}_eq_order{hi}", name, float(np.linalg.norm(a[:, j] - b[:, j]) / nphi), 1e-6)
        # shapiq path: the harness's estimator with E on a FixedSampler
        for j, g in enumerate(games):
            if wk == "KernelSHAP":
                ap = C.stable_regression("KernelSHAP")(n, pairing_trick=True, random_state=0)
            else:
                ap = C.stable_regression("kADDSHAP")(n, max_order=3, pairing_trick=True, random_state=0)
            la = FS.weighting_log_adj(E, "own", ap._sampler._sampling_weights)
            FS.install(ap, FS.FixedSampler(E, la))
            est = C.sv_from_iv(ap.approximate(len(E), FS.FixedGame(E, values=V[:, j])), n)
            nphi = np.linalg.norm(a[:, j])
            rel = float(np.linalg.norm(est - a[:, j]) / nphi)
            if wk == "KernelSHAP":
                # shapiq's KernelSHAP solves the normal equations with a 1e8 efficiency penalty (V0
                # diagnosis): recorded, gated only at 1e-4
                check(checks, g, "C7_shapiq_path", name, rel, 1e-4)
            else:
                check(checks, g, "C7_shapiq_path", name, rel, 1e-6)


# ------------------------------------------------------------------------------ baselines
def lightgbm_ok() -> str:
    """'' if LightGBM imports (OddSHAP's surrogate), else the reason."""
    try:
        from lightgbm import LGBMRegressor  # noqa: F401
        return ""
    except Exception as e:  # noqa: BLE001
        return f"{type(e).__name__}: {e}"


def baseline_fn(name: str, n: int, budget: int, seed: int, info: dict):
    from shared import pool

    if name == "kADDSHAP-3":
        return lambda game: pool.kadd_kernel_estimate(game, n, budget, seed, 3, info)
    if name in ("OddSHAP", "OddSHAP-eta5"):
        eta = 10 if name == "OddSHAP" else 5

        def run(game):
            from shapiq import approximator as Ap

            ap = Ap.OddSHAP(n, interaction_factor=eta, random_state=seed)
            pool.assert_lightgbm_surrogate(ap)
            info["surrogate"] = type(ap._surrogate_template).__name__
            return C.sv_from_iv(ap.approximate(budget, game), n)
        return run
    if name == "PermutationAntithetic":
        return C.build_baseline(name, n, budget, seed)
    raise ValueError(name)


def baseline_terms(name: str, n: int, budget: int) -> float:
    if name == "kADDSHAP-3":
        return float(C.n_model_terms(n, 3))
    if name.startswith("OddSHAP"):
        eta = 10 if name == "OddSHAP" else 5
        return float(min(2.0 ** n, -(-budget // eta)))
    return float("nan")


def baseline_call(game: G.Game, ex: dict, name: str, budget: int, budget_tag: str) -> dict:
    n = game.n
    seed = G.baseline_seed(game.cell, n, game.rep)
    br = base_row(game, ex["gt_rel_diff"])
    row = dict(br, method=name, kind="baseline", config=BASE_CONFIG[name], budget_tag=budget_tag, budget=budget,
               seed=seed, array_seed=np.nan)
    if name == "OddSHAP-eta5" and n == 65:
        row.update(status="skipped:eta5_n65_cost", n_distinct=0, nmse=np.nan, seconds=np.nan)
        return row
    info: dict = {}
    game.eval_seconds = 0.0
    out = C.run_call(baseline_fn(name, n, budget, seed, info), game, ex["phi"], ex["v0"], ex["vN"], C.TIMEOUT)
    row.update(out)
    row["seconds_eval"] = game.eval_seconds
    if row.get("nmse") is not None and np.isfinite(row.get("nmse", np.nan)):
        row["rel_err"] = float(np.sqrt(row["nmse"]))
    nt = baseline_terms(name, n, budget)
    row["n_terms"] = nt
    row["underdetermined"] = int(row["n_distinct"] < nt) if np.isfinite(nt) else np.nan
    row["solver"] = info.get("solver", info.get("surrogate", ""))
    if info.get("separated") is False:
        row["warnings"] = (row.get("warnings", "") + " | kadd_kernel rank not separated").strip(" |")
    return row
