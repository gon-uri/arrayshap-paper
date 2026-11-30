"""Validation gates of item A on synthetic games.  No test instance.

Run from the project root, one part at a time (one thread; on macOS with DYLD_LIBRARY_PATH as in
run_units.py):

    .venv/bin/python experiments/rev/A_design_weights/validate.py --part fullenum

Parts (each writes ``validation/<part>.json`` with ``passed`` and one record per comparison):

  fullenum      check 4: all 2^10 coalitions, game of full order, "kernel" weighting: every
                regression returns the exact Shapley values (nmse < 1e-16; KernelSHAP < 1e-10).
  identities    check 6: KS vs K2 on E (n = 12, 14, 16; three weightings; <= 1e-5) and the
                block-separation identity at solver level (kernel solver order 1, odd block, vs
                order 2, full path; <= 1e-8).
  check7_small  check 7: K3-ks (shared kernel solver) vs K3 (shapiq, harness gelsy) on E, three
                weightings, 20 random games each at n = 14 and 16 (<= 1e-6).
  check7_n30    the same at n = 30 (20 games; about 12 min on one thread: a pool unit).
  explicit16    check 7, second half: the kernel table against the explicit X X^T of shapiq's
                regression matrix on rows of E at n = 16, orders 3 and 5 (odd and all sizes): with
                the exact gamma table 1e-12; with shapiq's float gamma table 1e-11 (recorded).
  plumbing_n30  check 3 at n = 30: shapiq's own sample at the hybrid budget copied into a
                FixedSampler reproduces KS, K3, O10, O5, P3 to 1e-10 (n = 12, 14 are in the shared
                tests).
  record        validation/summary.json from the part files present (validation/ for parts run
                here, results/validation/ for the pool units validate__<part>, synced down).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import alib as L  # noqa: E402

import numpy as np  # noqa: E402

from shared import fixed_sampler as FS  # noqa: E402
from shared import kadd_kernel as KK  # noqa: E402
from shared import testgames as TG  # noqa: E402

PARTS = ["fullenum", "identities", "check7_small", "check7_n30", "explicit16", "plumbing_n30"]


def write_atomic(path: str, text: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def nmse(a, b) -> float:
    return float(np.sum((np.asarray(a) - b) ** 2) / np.sum(np.asarray(b) ** 2))


def fit(est, n, E, vals, weighting, seed=0):
    la = L.log_adj(E, est, weighting)
    return np.asarray(L.shapiq_fn(est, n, seed, E, la)(FS.FixedGame(E, values=vals)), dtype=np.float64)


def part_fullenum():
    n = 10
    E = TG.all_coalitions(n)
    recs = []
    for gs in (0, 1):
        g = TG.rich_game(n, gs)
        vals, ex = g(E), TG.brute_shapley(n, g)
        for est in L.SHAPIQ_ESTIMATORS:
            v = nmse(fit(est, n, E, vals, "kernel"), ex)
            tol = L.TOL_KS_EXACT if est == "KernelSHAP" else L.TOL_EXACT
            recs.append(dict(game=gs, estimator=est, nmse=v, tol=tol, ok=v < tol))
        for order in (3, 5):
            v = nmse(KK.solve_kadd(E, L.kernel_weights(E, "kernel"), vals, order=order).phi, ex)
            recs.append(dict(game=gs, estimator=f"kernel solver order {order}", nmse=v, tol=L.TOL_EXACT,
                             ok=v < L.TOL_EXACT))
    return recs


def part_identities():
    recs = []
    for n in (12, 14, 16):
        for seed in (0, 7):
            E, _ = L.build_E(n, seed)
            g = TG.rich_game(n, seed)
            vals = g(E)
            for w in L.WEIGHTINGS:
                d = L.rel(fit("KernelSHAP", n, E, vals, w), fit("kADDSHAP-2", n, E, vals, w))
                recs.append(dict(n=n, seed=seed, weighting=w, what="KS vs K2 (shapiq)", rel=d, tol=L.TOL_CHECK6_KS,
                                 ok=d <= L.TOL_CHECK6_KS))
                wt = L.kernel_weights(E, w)
                d = L.rel(KK.solve_kadd(E, wt, vals, order=1).phi, KK.solve_kadd(E, wt, vals, order=2, path="full").phi)
                recs.append(dict(n=n, seed=seed, weighting=w, what="kernel order 1 (odd) vs order 2 (full)", rel=d,
                                 tol=L.TOL_CHECK6_KERNEL, ok=d <= L.TOL_CHECK6_KERNEL))
    return recs


def _check7(ns, n_games):
    recs = []
    for n in ns:
        for gi in range(n_games):
            seed = gi % 3                       # three different E per n
            E, _ = L.build_E(n, seed)
            g = TG.rich_game(n, 100 + gi) if gi % 2 == 0 else TG.order_k_game(n, 6, seed=100 + gi, n_terms=80)
            vals = g(E)
            for w in L.WEIGHTINGS:
                a = fit("kADDSHAP-3", n, E, vals, w)
                res = KK.solve_kadd(E, L.kernel_weights(E, w), vals, order=3)
                d = L.rel(res.phi, a)
                recs.append(dict(n=n, game=gi, seed=seed, weighting=w, rel=d, tol=L.TOL_CHECK7, ok=d <= L.TOL_CHECK7,
                                 rank=res.rank, m_kernel=res.m_kernel, separated=bool(res.separated)))
    return recs


def part_explicit16():
    from shapiq.approximator.regression import base as rb

    n = 16
    E, _ = L.build_E(n, 0)
    rng = np.random.default_rng(0)
    rows = E[np.sort(rng.choice(len(E), 200, replace=False))]
    recs = []
    for order in (3, 5):
        ap = L.make_shapiq("kADDSHAP-3", n, 0)
        gi, D = KK._gamma_exact(order)
        exact_gamma = np.array([[gi[k][j] / D if j <= k else 0.0 for j in range(order + 1)]
                                for k in range(order + 1)])
        sizes = np.array([len(T) for T in L.make_shapiq(f"kADDSHAP-{order}", n, 0).interaction_lookup])
        s = rows.sum(1)
        inter = rows.astype(np.int64) @ rows.T.astype(np.int64)
        # gamma: the exact rational table (the check of the kernel formula, tol 1e-12) and shapiq's own
        # float table (scipy's float Bernoulli numbers carry noise up to 3e-13 at order 5, shared
        # README; recorded with tol 1e-11, A10)
        for gname, gam, tol in (("exact", exact_gamma, 1e-12), ("shapiq", ap._get_kadd_weights(order), 1e-11)):
            X, _ = rb._get_regression_matrices(np.zeros(n + 1), gam, np.zeros(len(rows)), rows, order, n)
            X = np.asarray(X, dtype=np.float64)
            for name, keep in (("odd", sizes % 2 == 1), ("all", np.ones(len(sizes), bool))):
                if len(keep) != X.shape[1]:
                    raise RuntimeError("term lookup does not match the regression matrix")
                G = KK.kernel_table(n, sorted(set(sizes[keep].tolist())))
                K = G[s[:, None], s[None, :], inter]
                Xk = X[:, keep]
                ref = Xk @ Xk.T
                d = float(np.abs(K - ref).max() / np.abs(ref).max())
                recs.append(dict(n=n, order=order, terms=name, gamma=gname, rel=d, tol=tol, ok=d <= tol))
    return recs


def part_plumbing_n30():
    import common as C

    n, budget, seed = 30, 2978, 0
    g = TG.rich_game(n, 1)
    recs = []
    for est in ("KernelSHAP", "kADDSHAP-3", "OddSHAP", "OddSHAP-eta5", "PolySHAP-3"):
        ap = L.make_shapiq(est, n, seed)
        ref = C.sv_from_iv(ap.approximate(budget, g), n)
        coal, la = FS.log_adj_from_sampler(ap._sampler)
        fg = FS.FixedGame(coal, game=g)
        ap2 = FS.install(L.make_shapiq(est, n, seed), FS.FixedSampler(coal, la))
        out = C.sv_from_iv(ap2.approximate(len(coal), fg), n)
        d = L.rel(out, ref)
        recs.append(dict(n=n, budget=budget, estimator=est, rel=d, tol=1e-10, ok=bool(d <= 1e-10),
                         all_evaluated=fg.n_evaluated == len(coal)))
        recs[-1]["ok"] = recs[-1]["ok"] and recs[-1]["all_evaluated"]
    return recs


FUNCS = {"fullenum": part_fullenum, "identities": part_identities,
         "check7_small": lambda: _check7((14, 16), 20), "check7_n30": lambda: _check7((30,), 20),
         "explicit16": part_explicit16, "plumbing_n30": part_plumbing_n30}


def run_part(part: str, out_path: str | None = None) -> bool:
    t0 = time.time()
    recs = FUNCS[part]()
    ok = bool(recs) and all(r["ok"] for r in recs)
    out = dict(part=part, passed=ok, seconds=round(time.time() - t0, 1), n_comparisons=len(recs), records=recs,
               date=time.strftime("%Y-%m-%d %H:%M"))
    path = out_path or os.path.join(L.VALIDATION_DIR, f"{part}.json")
    write_atomic(path, json.dumps(out, indent=1, default=float))
    worst = {}
    for r in recs:
        key = "nmse" if "nmse" in r else "rel"
        worst[key] = max(worst.get(key, 0.0), float(r[key]))
    print(f"{part}: {'passed' if ok else 'FAILED'} ({len(recs)} comparisons, worst {worst}, {out['seconds']} s)")
    return ok


def record() -> bool:
    summ = {}
    for p in PARTS:
        cands = [os.path.join(L.VALIDATION_DIR, f"{p}.json"), os.path.join(L.RESULTS, "validation", f"{p}.json")]
        f = next((c for c in cands if os.path.exists(c)), None)     # laptop parts / pool units (synced down)
        if f:
            d = json.load(open(f))
            summ[p] = dict(passed=d["passed"], n=d["n_comparisons"], date=d["date"])
        else:
            summ[p] = dict(passed=None, note="not run")
    ok = all(v["passed"] for v in summ.values())
    write_atomic(os.path.join(L.VALIDATION_DIR, "summary.json"), json.dumps(dict(passed=ok, parts=summ), indent=1))
    print(json.dumps(summ, indent=1))
    return ok


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", required=True, choices=PARTS + ["record"])
    a = ap.parse_args(argv)
    if a.part == "record":
        return 0 if record() else 1
    return 0 if run_part(a.part) else 1


if __name__ == "__main__":
    sys.exit(main())
