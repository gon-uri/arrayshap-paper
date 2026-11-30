"""Analysis helpers (tau*, verdict, ratio of sums) and block C on a synthetic model."""
import numpy as np

import analyze as AN
import blockc as BC
import e3_blackbox as E3


def test_tau_star_cases():
    taus = [1e-4, 1e-3, 1e-2, 1e-1]
    r = AN.tau_star(taus, [1.0, 0.5, -0.5, -1.0], 1.2)
    assert r["status"] == "crossed" and r["lo"] == 1e-3 and r["hi"] == 1e-2
    assert abs(np.log10(r["tau_star"]) + 2.5) < 1e-12
    assert AN.tau_star(taus, [1, 1, 1, 1], 1)["status"] == "above the largest level"
    assert AN.tau_star(taus, [-1, 1, 1, 1], 1)["status"] == "below the smallest level"
    assert AN.tau_star(taus, [0, 0, 0, 0], 0.0)["status"] == "no advantage without noise"
    r = AN.tau_star(taus, [1, -1, 1, -1], 1)
    assert r["n_sign_changes"] == 3 and r["hi"] == 1e-3


def test_verdict_and_ratio():
    assert AN.verdict(0.1, 0.5) == "better" and AN.verdict(-0.5, -0.1) == "worse"
    assert AN.verdict(-0.1, 0.2) == "not distinguished"
    rho, lo, hi = AN.ratio_of_sums_ci([1, 2, 3, 4], [1, 2, 3, 4], [0, 0, 1, 1], np.random.default_rng(0), 200)
    assert rho == 1 and lo == 1 and hi == 1


def test_block_c_on_a_synthetic_model():
    n = 12
    rng = np.random.default_rng(3)
    x = rng.normal(size=n)
    bg = rng.normal(size=(20, n))
    A = rng.normal(size=(n, n))

    def f(Z):
        return np.tanh(np.atleast_2d(Z) @ A).sum(1)

    t = E3.enumerate_table(f, x, bg, 8192)
    exact = E3.shapley_direct(t, n)
    ctx = dict(source="e3", base=dict(dataset="synthetic", model="tanh", instance=31), n=n, norm=float(exact @ exact),
               v_empty=float(t[0]), v_grand=float(t[-1]), f=f, x=x, bg=bg, table=t)
    rows = BC.run_c_game(ctx)
    assert len(rows) == 7
    for r in rows:
        assert r["v7_ok"] == 1 and r["identity_ok"] == 1
        assert abs(r["tau_eq_20"] - r["tau_eq_1"] / np.sqrt(20)) < 1e-12
        assert np.isfinite(r["hetero_ratio"]) and r["hetero_ratio"] > 0
    # hetero term recomputed independently for the hybrid rule
    import check_weights as CW

    E, W, _ = CW.assemble("hybrid", n, 31)
    Y = BC.per_row_outputs(f, x, bg, E, "e3")
    het = float(np.sum((W * W) @ Y.var(1, ddof=1)))
    h = [r for r in rows if r["rule"] == "hybrid"][0]
    assert abs(h["hetero_nmse_B1"] - het / ctx["norm"]) <= 1e-12 * het / ctx["norm"]


def test_v1_exclusion_is_per_game_and_explained_methods_are_kept(tmp_path):
    import pandas as pd

    rows = []
    for inst, v1 in ((0, "ok"), (1, "fail:log10_ratio=3e-03")):
        for m in ("hybrid", "KernelSHAP"):
            rows.append(dict(dataset="d", n=12, model="m", instance=inst, method=m, status="ok", nmse=1e-3,
                             warnings="", v1=v1 if m == "KernelSHAP" else "ok"))
    pd.DataFrame(rows).to_csv(tmp_path / "all_rows.csv", index=False)
    df, _, _ = AN.load(str(tmp_path))
    assert list(df[df.instance == 1].valid) == [False, False] and df[df.instance == 0].valid.all()
    df, _, _ = AN.load(str(tmp_path), v1_explained=["KernelSHAP"])
    assert df.valid.all()
