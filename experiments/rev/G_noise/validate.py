#!/usr/bin/env python
"""Item G: validation gates that take longer than a unit test.

Run from the project root (one part at a time):

    .venv/bin/python experiments/rev/G_noise/validate.py --part v2      # 10^6 coalitions, ~10 s
    .venv/bin/python experiments/rev/G_noise/validate.py --part v4      # 2000 draws, ~1 min
    .venv/bin/python experiments/rev/G_noise/validate.py --part v1ref   # writes inputs/v1_reference.csv.gz
    .venv/bin/python experiments/rev/G_noise/validate.py --part v1      # tau = 0 on stored instances
    .venv/bin/python experiments/rev/G_noise/validate.py --part record  # results/validation/g_validation.json

v1 runs every method of a game at tau = 0 only (no noise) and compares with the stored, published
E2/E3 rows; it prints pass/fail per method and the largest |log10 ratio|, never an error
value.  Outputs go to ``results/validation/``.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

V1_GAMES = [("e3", "bike_sharing", "mlp", 0), ("e3", "breast_cancer", "svm", 0), ("e3", "adult_census", "poly3", 1),
            ("e2", "breast_cancer", "xgb2", 0)]


def out_dir() -> str:
    import noise as NZ

    d = os.path.join(NZ.RESULTS, "validation")
    os.makedirs(d, exist_ok=True)
    return d


def save(part: str, rec: dict) -> None:
    path = os.path.join(out_dir(), f"{part}.json")
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as fh:
        json.dump(rec, fh, indent=1, default=float)
    os.replace(tmp, path)


# =========================================================================== V2
def v2_check(m: int = 1_000_000, n: int = 40) -> dict:
    """Moments, KS, correlations between draws and replicates, order invariance."""
    import numpy as np
    from scipy import stats

    import noise as NZ

    rng = np.random.default_rng(12345)
    C = rng.random((m, n)) < 0.5
    z0 = NZ.hash_normal(NZ.noise_key("v2", "m", 0, 0, 0), C)
    z1 = NZ.hash_normal(NZ.noise_key("v2", "m", 0, 1, 0), C)
    zr = NZ.hash_normal(NZ.noise_key("v2", "m", 0, 0, 1), C)
    se = 1.0 / np.sqrt(m)
    mean, var, m4 = float(z0.mean()), float(z0.var()), float(np.mean(z0 ** 4))
    ks = stats.kstest(z0, "norm")
    c_draw = float(np.corrcoef(z0, z1)[0, 1])
    c_rep = float(np.corrcoef(z0, zr)[0, 1])
    perm = rng.permutation(min(m, 20000))
    sub = C[: len(perm)]
    f = NZ.NoiseField(NZ.noise_key("v2", "m", 0, 0, 0))
    order = bool(np.array_equal(f(sub[perm]), z0[: len(perm)][perm]) and np.array_equal(f(sub), z0[: len(perm)]))
    checks = dict(mean=abs(mean) < 4 * se, var=abs(var - 1) < 4 * np.sqrt(2) * se,
                  m4=abs(m4 - 3) < 4 * np.sqrt(96) * se, ks=ks.pvalue > 1e-3,
                  corr_draws=abs(c_draw) < 4 * se, corr_replicates=abs(c_rep) < 4 * se, order=order)
    return dict(m=m, mean=mean, var=var, m4=m4, ks_p=float(ks.pvalue), corr_draws=c_draw, corr_replicates=c_rep,
                checks={k: bool(v) for k, v in checks.items()}, passed=bool(all(checks.values())))


# =========================================================================== V4
def v4_check(draws: int = 2000, n: int = 12, seed: int = 0) -> dict:
    """Additive game: every rule exact without noise; mean ||est - phi||^2 / (n sigma^2) within 3
    standard errors of the factor from the weights, and the named closed forms equal it."""
    from fractions import Fraction

    import numpy as np

    import check_weights as CW
    import common as C
    import noise as NZ

    a = np.linspace(-1.0, 2.0, n)

    class Additive:
        def __init__(self):
            self.n = n

        def __call__(self, c):
            return np.atleast_2d(np.asarray(c, dtype=float)) @ a

    base = Additive()
    out = {}
    for rule in C.RULES:
        E, W, A = CW.assemble(rule, n, seed)
        kappa = float(np.sum(W * W) / n)
        fn = C.build_rule(rule, n, seed)
        e0 = np.asarray(fn(base), dtype=float)
        nmse0 = float(np.sum((e0 - a) ** 2) / np.sum(a ** 2))
        x = np.empty(draws)
        for r in range(draws):
            g = NZ.NoisyGame(base, 1.0, [NZ.NoiseField(NZ.noise_key("v4", rule, 0, r, 0))])
            est = np.asarray(fn(g), dtype=float)
            x[r] = np.sum((est - a) ** 2) / n
        mean, se = float(x.mean()), float(x.std(ddof=1) / np.sqrt(draws))
        closed = {"hermite(1,1)": Fraction(1), "simpson_oa": None, "ffd_rd": CW.closed_l2sq_ffd(n)}.get(rule)
        if rule == "simpson_oa":
            closed = Fraction(1, 9) + Fraction(8, 3 * len(A))
        rec = dict(kappa_weights=kappa, nmse0=nmse0, mc_mean=mean, mc_se=se, z=(mean - kappa) / se,
                   exact_ok=nmse0 < 1e-24, mc_ok=abs(mean - kappa) <= 3 * se)
        if closed is not None:
            rec["closed_form"] = float(closed)
            rec["closed_ok"] = abs(float(closed) - kappa) <= 1e-12 * max(1.0, kappa)
        out[rule] = rec
    passed = all(r["exact_ok"] and r["mc_ok"] and r.get("closed_ok", True) for r in out.values())
    return dict(n=n, draws=draws, rules=out, passed=bool(passed))


# =========================================================================== V1
def v1ref() -> str:
    import pandas as pd

    import engine as EN
    import noise as NZ

    d = pd.concat([EN.build_reference("e3"), EN.build_reference("e2")], ignore_index=True)
    os.makedirs(NZ.INPUTS, exist_ok=True)
    path = os.path.join(NZ.INPUTS, "v1_reference.csv.gz")
    tmp = path + f".tmp{os.getpid()}.csv.gz"
    d.to_csv(tmp, index=False, compression="gzip")
    os.replace(tmp, path)
    return f"{len(d)} rows -> {os.path.relpath(path)}"


def v1_run(games=V1_GAMES) -> dict:
    """tau = 0 only; compares with the stored rows; prints no error value."""
    import engine as EN

    EN.check_frozen()
    EN.check_lightgbm()
    res = []
    for src, ds, model, inst in games:
        t0 = time.time()
        if src == "e3":
            EN.check_e3_key()
            import noise as NZ

            ctx = EN.e3_context(ds, model, inst)
            block = "A"
        else:
            ctx = EN.e2_context(ds, model, inst)
            block = "B"
        ref = EN.reference_rows(src, ds, ctx["n"], model)
        out = EN.run_game(block, ctx, [], reference=ref, log=lambda m: None)
        for r in out["rows"]:
            res.append(dict(source=src, dataset=ds, model=model, instance=inst, method=r["method"],
                            status=str(r.get("status")), v1=str(r.get("v1", ""))))
        print(f"{src} {ds} {model} i{inst}: {time.time() - t0:.1f} s; " +
              ", ".join(f"{r['method']}={r.get('v1', '')}" for r in out["rows"]), flush=True)
    bad = [r for r in res if r["v1"].startswith("fail")]
    return dict(games=[list(g) for g in games], rows=res, n_fail=len(bad), n_ok=sum(r["v1"] == "ok" for r in res),
                tolerance=list(EN.v1_tolerance()), passed=len(bad) == 0)


def record() -> dict:
    parts = {}
    for p in ("v2", "v4", "v1"):
        path = os.path.join(out_dir(), f"{p}.json")
        parts[p] = json.load(open(path)).get("passed") if os.path.exists(path) else None
    rec = dict(parts=parts, passed=all(v is True for v in parts.values()),
               written=time.strftime("%Y-%m-%d %H:%M:%S"))
    save("g_validation", rec)
    return rec


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--part", required=True, choices=["v2", "v4", "v1ref", "v1", "record"])
    a = p.parse_args(argv)
    import run_units

    run_units.ensure_environment()
    import engine  # noqa: F401

    if a.part == "v2":
        rec = v2_check()
    elif a.part == "v4":
        rec = v4_check()
    elif a.part == "v1ref":
        print(v1ref())
        return 0
    elif a.part == "v1":
        rec = v1_run()
    else:
        rec = record()
    if a.part != "record":
        save(a.part, rec)
    summary = {k: v for k, v in rec.items() if k in ("passed", "checks", "n_fail", "n_ok", "parts")}
    print(json.dumps(summary, default=str))
    return 0 if rec.get("passed") else 1


if __name__ == "__main__":
    sys.exit(main())
