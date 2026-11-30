"""Numbers of the running example (Figures fig:price, fig:profile, fig:glance and the check of fig:worked), computed
with the FROZEN library copy
(experiments/vendor/shapcub, as every benchmark number of the paper) and written to running_example.json.
The figures are drawn by separate scripts with the current library's style; the two libraries are never
on one sys.path.

Running example: the network of the black-box benchmark on Adult census, n = 14, first test instance;
all 2^14 coalition values in experiments/results/e3/cache/678b605124/tables/adult_census__mlp__i000.npy
(bit i = feature i); exact values cross-checked against experiments/results/e3/gameinfo/.

the hybrid rule ends with the shift (Algorithm 1, step 5): every value moves by -gap/n, with
gap = (sum of the values before the shift) - (v(N) - v(empty)). The JSON keeps "hybrid" = the values BEFORE the
shift (the weighted sums of Algorithm 1, steps 1 to 4; fig_explanation_price.py applies the shift itself and
fig_profile.py and fig_glance.py draw the readings), and adds the rule's values after the shift:
"hybrid_shifted", "gap", "gap_over_n", "hybrid_shifted_rel_error", "hybrid_shifted_nmse" (checked against
experiments/rev/R_shift/paper_numbers/figs/data/running_example_shift.json when that file is present).

Run: .venv/bin/python paper/figs/running_example.py
"""
import json
import os
import sys
from fractions import Fraction

import numpy as np
import pandas as pd

from style import E3, HERE, VENDOR

sys.path.insert(0, VENDOR)
import shapcub  # noqa: E402  (frozen copy)
from shapcub import rules as R, theory  # noqa: E402

assert os.path.dirname(os.path.abspath(shapcub.__file__)) == os.path.join(VENDOR, "shapcub"), shapcub.__file__

DATASET, MODEL, INSTANCE, N = "adult_census", "mlp", 0, 14
TABLE = os.path.join(E3, "cache", "678b605124", "tables", f"{DATASET}__{MODEL}__i{INSTANCE:03d}.npy")
GAMEINFO = os.path.join(E3, "gameinfo", f"{DATASET}__{MODEL}__i{INSTANCE:03d}.csv")
NAMES = {  # display names of the 14 adult_census columns
    "age": "age", "capital-gain": "capital gain", "capital-loss": "capital loss",
    "hours-per-week": "hours per week", "fnlwgt": "sampling weight", "workclass": "work class",
    "education": "education", "marital-status": "marital status", "occupation": "occupation",
    "relationship": "relationship", "race": "race", "sex": "sex",
    "native-country": "native country", "education-num": "education (years)",
}
PROFILE_FEATURES = ["occupation"]


def feature_names():
    import joblib
    b = joblib.load(os.path.join(E3, "cache", "678b605124", f"{DATASET}.joblib"))
    return [NAMES[f] for f in b["feature_names"]]


def moebius(table, n):
    m = np.array(table, dtype=float)
    idx = np.arange(1 << n)
    for i in range(n):
        hi = idx[(idx & (1 << i)) != 0]
        m[hi] -= m[hi ^ (1 << i)]
    return m


def main():
    names = feature_names()
    table = np.load(TABLE)
    assert table.shape == (1 << N,)
    full = (1 << N) - 1
    idx = np.arange(1 << N)
    size = np.array([bin(k).count("1") for k in range(1 << N)])
    m = moebius(table, N)
    phi = np.array([np.sum(m[(idx >> i) & 1 == 1] / size[(idx >> i) & 1 == 1]) for i in range(N)])
    gi = pd.read_csv(GAMEINFO).iloc[0]
    phi_csv = np.array([gi[f"phi_{k}"] for k in range(N)])
    assert np.abs(phi - phi_csv).max() < 1e-12, np.abs(phi - phi_csv).max()
    assert abs(table[0] - gi.v_empty) < 1e-12 and abs(table[full] - gi.v_grand) < 1e-12

    # the hybrid rule (frozen copy), seed = instance, as in the benchmark
    res = shapcub.hybrid(lambda C: table[np.atleast_2d(np.asarray(C, bool)).astype(np.int64) @ (1 << np.arange(N))],
                         N, seed=INSTANCE, levels=True)
    hyb = np.asarray(res.values, float)
    rel = float(np.sqrt(np.sum((hyb - phi) ** 2) / np.sum(phi ** 2)))

    # the array's midpoint estimate (the hybrid's own array) and the four end quantities, per feature
    A, _ = R._assign_columns(None, N, INSTANCE, True)
    A = np.asarray(A, dtype=bool)
    vA = table[A.astype(np.int64) @ (1 << np.arange(N))]
    chi = 2 * A.astype(float) - 1
    mid_est = 2.0 / len(A) * (chi * vA[:, None]).sum(0)

    # the shift (Algorithm 1, step 5): the same amount for every feature, so that the values add up to
    # v(N) - v(empty); it costs no evaluation (both coalitions are among the end layers)
    gap = float(hyb.sum() - (table[full] - table[0]))
    hyb_sh = hyb - gap / N
    assert abs(hyb_sh.sum() - (table[full] - table[0])) < 1e-12
    rel_sh = float(np.sqrt(np.sum((hyb_sh - phi) ** 2) / np.sum(phi ** 2)))
    # projection identity: squared error after = squared error before - gap^2 / n
    assert abs(np.sum((hyb_sh - phi) ** 2) - (np.sum((hyb - phi) ** 2) - gap ** 2 / N)) < 1e-15

    out = dict(names=names, v_empty=float(table[0]), v_full=float(table[full]), exact=phi.tolist(),
               hybrid=hyb.tolist(), hybrid_evaluations=int(res.n_evaluations), hybrid_rel_error=rel,
               hybrid_nmse=rel ** 2, array_rows=int(len(A)))
    out.update(hybrid_shifted=hyb_sh.tolist(), gap=gap, gap_over_n=gap / N, hybrid_shifted_rel_error=rel_sh,
               hybrid_shifted_nmse=rel_sh ** 2,
               hybrid_note="hybrid: values before the shift (Algorithm 1, steps 1-4); hybrid_shifted: the rule's "
                           "values (after step 5, the shift by -gap/n)")
    ref = os.path.join(os.path.dirname(os.path.dirname(HERE)), "experiments", "rev",
                       "R_shift", "paper_numbers", "figs", "data", "running_example_shift.json")
    if os.path.exists(ref):
        r = json.load(open(ref))
        assert np.abs(np.array(r["hybrid"]) - hyb_sh).max() < 1e-15 and abs(r["gap"] - gap) < 1e-15
        assert abs(r["hybrid_rel_error"] - rel_sh) < 1e-15
    # cost ladder at n = 14 (Theorem 1 and the end-layer rules' counts)
    out["lower_bound"] = {t: int(theory.lower_bound(N, t)) for t in (2, 3, 4)}
    out["hermite"] = {f"{a},{b}": int(theory.n_evaluations("hermite", N, a=a, b=b))
                      for a, b in ((1, 1), (2, 1), (2, 2))}
    out["hybrid_count_theory"] = int(theory.n_evaluations("hybrid", N, seed=INSTANCE))
    out["all"] = 1 << N
    assert out["hybrid_count_theory"] == out["hybrid_evaluations"]

    # profiles g_i(p) = sum_k M_k p^k (1-p)^(n-1-k), M_k = sum over |S| = k, i not in S of v(S+i) - v(S)
    prof = {}
    for nm in PROFILE_FEATURES:
        i = names.index(nm)
        S = idx[(idx >> i) & 1 == 0]
        d = table[S | (1 << i)] - table[S]
        M = np.array([d[size[S] == k].sum() for k in range(N)])
        g0, g1 = float(table[1 << i] - table[0]), float(table[full] - table[full ^ (1 << i)])
        others = [j for j in range(N) if j != i]
        d0 = float(sum(table[(1 << i) | (1 << j)] - table[1 << j] - table[1 << i] + table[0] for j in others))
        d1 = float(sum(table[full] - table[full ^ (1 << i)] - table[full ^ (1 << j)] + table[full ^ (1 << i) ^ (1 << j)]
                       for j in others))
        p = np.linspace(0, 1, 401)
        g = sum(M[k] * p ** k * (1 - p) ** (N - 1 - k) for k in range(N))
        mid = float(sum(M[k] * 0.5 ** (N - 1) for k in range(N)))
        # checks: ends, slopes (numerical), area = exact value, the hybrid's formula from these five numbers
        assert abs(g[0] - g0) < 1e-12 and abs(g[-1] - g1) < 1e-12
        h = 1e-6
        gp = lambda x: sum(M[k] * x ** k * (1 - x) ** (N - 1 - k) for k in range(N))  # noqa: E731
        assert abs((gp(h) - gp(0)) / h - d0) < 1e-4 and abs((gp(1) - gp(1 - h)) / h - d1) < 1e-4
        from math import comb
        area = float(sum(M[k] / (N * comb(N - 1, k)) for k in range(N)))
        assert abs(area - phi[i]) < 1e-12
        hyb_formula = 7 / 30 * (g0 + g1) + 1 / 60 * (d0 - d1) + 8 / 15 * mid_est[i]
        assert abs(hyb_formula - hyb[i]) < 1e-12, (hyb_formula, hyb[i])
        prof[nm] = dict(p=p.tolist(), g=g.tolist(), g0=g0, g1=g1, slope0=d0, slope1=d1, mid=mid,
                        mid_array=float(mid_est[i]), area=float(phi[i]), hybrid=float(hyb[i]),
                        hybrid_true_mid=float(7 / 30 * (g0 + g1) + 1 / 60 * (d0 - d1) + 8 / 15 * mid))
    out["profile"] = prof

    # weight error per group size (Theorem 4 (i) for H(2,2); Theorem 6, thm:oa, for Simpson and the hybrid),
    # closed forms of the rules, checked against the frozen copy's exact quadrature constants
    ks = list(range(1, 25))
    e22 = [0.0 if k <= 4 else -(k - 3) * (k - 4) / (12 * k) for k in ks]
    eS = [0.0 if k <= 4 else (1 + 4 * 2.0 ** (1 - k)) / 6 - 1 / k for k in ks]
    eH = [0.0 if k <= 6 else 7 / 30 - (k - 1) / 60 + 16 / 15 * 2.0 ** (-k) - 1 / k for k in ks]
    for k, a in zip(ks, e22):
        if k > 4:
            assert abs(float(theory.error_constant(2, 2, k)) - a) < 1e-12, (k, theory.error_constant(2, 2, k), a)
    simp = [(0, 0), (0.5, 0), (1, 0)]
    hybc = [(0, 0), (0, 1), (0.5, 0), (1, 0), (1, 1)]
    for k, a, b in zip(ks, eS, eH):
        if k >= 3:
            qs = float(theory.quadrature_error_constant([(Fraction(x), d) for x, d in simp], k))
            qh = float(theory.quadrature_error_constant([(Fraction(x), d) for x, d in hybc], k))
            assert abs(qs - a) < 1e-12 and abs(qh - b) < 1e-12, (k, qs, a, qh, b)
    out["weight_error"] = dict(k=ks, H22=e22, simpson=eS, hybrid=eH)
    with open(os.path.join(HERE, "running_example.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("hybrid evaluations", out["hybrid_evaluations"], "relative error after the shift %.4f (before %.4f); "
          "gap %+.4e, every value moves by %+.4e" % (rel_sh, rel, gap, -gap / N))
    print("lower bounds", out["lower_bound"], "end-layer rules", out["hermite"], "all", out["all"])
    for nm, d in prof.items():
        print(nm, {k: round(v, 4) for k, v in d.items() if not isinstance(v, list)})
    print("wrote running_example.json")


if __name__ == "__main__":
    main()
