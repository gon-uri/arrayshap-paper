#!/usr/bin/env python
"""Validation of item C's ground truth and plumbing.

Every part writes ``inputs/validation/<part>[_<dataset or n>].json`` with ``passed``; ``--part
record`` combines them into ``inputs/validation.json`` (``run_units.py --unit`` refuses test
instances unless it says passed).  Each part runs in under 5 minutes on one thread.

    validate.py --part rows                      # x and background = C.make_game (E2), 93 games
    validate.py --part v1 --dataset nhanesi      # SVM from npz = sklearn on train + explained rows
    validate.py --part v2 --dataset nhanesi      # vectorised v = E3.value_of(sklearn), every C1 game
    validate.py --part v3                        # 120 E3 svm games: exact + orders vs stored enumeration
    validate.py --part v4 --dataset nhanesi      # brute force on 16- and 20-player sub-games
    validate.py --part v5 --dataset nhanesi      # A vs B, efficiency (all C1 games); A vs mpmath (subset)
    validate.py --part v6 --dataset nhanesi      # C2: tables vs direct forward, exact checks, sub-game
    validate.py --part v7 --n 79                 # plumbing control: order-3 game, rules of order >= 3 exact
    validate.py --part v8                        # kappa * 2.2e-16 < 1e-10 on every C1 game
    validate.py --part record
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import c_lib as L  # noqa: E402

VDIR = os.path.join(L.INPUTS, "validation")
TOL = 1e-10
SUB_INSTANCES = (0, 1, 2)


def log(msg):
    print(f"[validate {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def out(name: str, rec: dict) -> dict:
    rec["written"] = time.strftime("%Y-%m-%d %H:%M:%S")
    L.write_json(os.path.join(VDIR, f"{name}.json"), rec)
    log(f"{name}: passed={rec['passed']}  " + ", ".join(f"{k}={v:.2e}" for k, v in rec.items()
                                                       if k.startswith("max_") and isinstance(v, float)))
    return rec


def rel(a, b) -> float:
    return float(np.linalg.norm(np.asarray(a) - np.asarray(b)) / max(np.linalg.norm(b), 1e-300))


def svm_sklearn(dataset):
    import joblib

    d = joblib.load(os.path.join(L.INPUTS, "laptop", f"svm_{dataset}.joblib"))
    return L.e3().output_fn(d["model"], "svm", d["task"])


# =========================================================================== parts
def part_rows():
    C = L.common()
    bad = []
    for ds in L.DATASETS:
        for i in L.PREP_INSTANCES:
            _, x, bg, _ = C.make_game(ds, "xgb2", i)
            x2, bg2 = L.game_rows(ds, i)
            if not (np.array_equal(np.asarray(x, np.float64), x2) and np.array_equal(np.asarray(bg, np.float64), bg2)):
                bad.append(f"{ds}:{i}")
    return out("rows", dict(check="x and background equal C.make_game(dataset, 'xgb2', i)",
                            games=len(L.DATASETS) * len(L.PREP_INSTANCES), mismatches=bad, passed=not bad))


def part_v1(ds):
    import productgame as PG
    import prepare as P

    p = PG.load_params(L.svm_path(ds))
    f = svm_sklearn(ds)
    X, y, task, tr, te, hold = P.split(ds)
    Z = np.concatenate([X[tr], X[te]])
    a, b = PG.svm_output(p, Z), f(Z)
    m = float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300))
    return out(f"v1_{ds}", dict(check="V1 npz SVM vs sklearn output", rows=len(Z), max_rel=m, tol=TOL, passed=m <= TOL))


def part_v2(ds, instances):
    E3 = L.e3()
    f = svm_sklearn(ds)
    n = L.DATASETS[ds]
    worst, per = 0.0, {}
    for i in instances:
        game, _, x, bg = L.build_svm_game(ds, i)
        rng = np.random.default_rng([20261114, L.common().crc(ds), i, 2])
        S = np.concatenate([np.zeros((1, n), bool), np.ones((1, n), bool), rng.random((500, n)) < rng.random((500, 1))])
        a, b = game(S), E3.value_of(f, x, bg, S)
        m = float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300))
        per[str(i)] = m
        worst = max(worst, m)
    return out(f"v2_{ds}", dict(check="V2 vectorised v vs E3.value_of(sklearn) on empty, grand, 500 random",
                                games=len(per), per_game=per, max_rel=worst, tol=TOL, passed=worst <= TOL))


def part_v3():
    import pandas as pd

    import productgame as PG

    E3 = L.e3()
    files = sorted(glob.glob(os.path.join(L.common().HERE, "results", "e3", "gameinfo", "*__svm__*.csv")))
    worst_phi, worst_ord, bad = 0.0, 0.0, []
    for fpath in files:
        gi = pd.read_csv(fpath).iloc[0]
        ds, i = gi["dataset"], int(gi["instance"])
        b = E3.load_bundle(ds)
        p = PG.svm_params(b["models"]["svm"], b["task"])
        x, bg = E3.game_rows(ds, i)
        n = int(gi["n"])
        LU, LW, coef, const = PG.game_pairs(p, x, bg)
        phi, _ = PG.product_shapley(LU, LW, coef)
        ref = np.array([gi[f"phi_{k}"] for k in range(n)])
        e_phi = rel(phi, ref)
        orders = PG.product_orders(LU, LW, coef, kmax=4)
        d = PG.order_descriptors(ref, orders)
        e_ord = max(abs(d[f"{c}{k}"] - gi[f"{c}{k}"]) for c in ("tail_gt", "div_proj_") for k in (1, 2, 3, 4))
        worst_phi, worst_ord = max(worst_phi, e_phi), max(worst_ord, e_ord)
        if e_phi > TOL or e_ord > 1e-8:
            bad.append(f"{ds}:{i}")
    return out("v3", dict(check="V3/V3b C1 closed form vs saved E3 enumeration (svm games)", games=len(files),
                          max_rel_phi=worst_phi, max_abs_orders=worst_ord, tol_phi=TOL, tol_orders=1e-8, failed=bad,
                          passed=bool(len(files) == 120 and not bad)))


def sub_game_setup(ds, i, n_free, salt):
    n = L.DATASETS[ds]
    rng = np.random.default_rng([20261114, L.common().crc(ds), i, salt])
    free = np.sort(rng.choice(n, n_free, replace=False))
    present = rng.random(n) < 0.5
    return free, present


def full_coalitions(free, present, masks):
    import e3_blackbox as E3

    bits = E3.coalition_bits(masks, len(free))
    S = np.tile(present, (len(masks), 1))
    S[:, free] = bits
    return S


def part_v4(ds):
    import productgame as PG

    E3 = L.e3()
    n = L.DATASETS[ds]
    rec = dict(check="V4 brute force on sub-games vs product-game formula", per_game={})
    worst, worst_sk = 0.0, 0.0
    masks = np.arange(1 << 16)
    for i in SUB_INSTANCES:
        game, (LU, LW, coef), x, bg = L.build_svm_game(ds, i)
        free, present = sub_game_setup(ds, i, 16, 4)
        S = full_coalitions(free, present, masks)
        t = game(S)
        phi_d, mob = E3.shapley_direct(t, 16), E3.moebius(t, 16)
        phi_m = E3.per_order_shapley(mob, 16, lambda k: 1.0 / k).sum(0)
        fl = PG.fold(LU, LW, coef, free, present)
        phi_f, _ = PG.product_shapley(*fl)
        e = max(rel(phi_f, phi_d), rel(phi_m, phi_d))
        r = dict(rel_formula_vs_direct=rel(phi_f, phi_d), rel_moebius_vs_direct=rel(phi_m, phi_d))
        if i == 0:                                   # sklearn on the sub-game (all at n = 30, 2048 otherwise)
            f = svm_sklearn(ds)
            sel = masks if n <= 30 else np.sort(np.random.default_rng([7, i]).choice(masks, 2048, replace=False))
            sk = E3.value_of(f, x, bg, S[sel])
            r["sklearn_coalitions"] = int(len(sel))
            r["sklearn_max_rel"] = float(np.max(np.abs(sk - t[sel])) / max(np.max(np.abs(sk)), 1e-300))
            worst_sk = max(worst_sk, r["sklearn_max_rel"])
        rec["per_game"][str(i)] = r
        worst = max(worst, e)
    # one 20-player sub-game (instance 0, 512 seeded pairs; degree-19 integrand, q = 10 nodes)
    _, (LU, LW, coef), _, _ = L.build_svm_game(ds, 0)
    pr = np.sort(np.random.default_rng([20261114, 20]).choice(len(coef), min(512, len(coef)), replace=False))
    free, present = sub_game_setup(ds, 0, 20, 20)
    LUf, LWf, cf = PG.fold(LU[pr], LW[pr], coef[pr], free, present)
    sub = PG.ProductGame(LUf, LWf, cf, 0.0)
    t20 = sub(E3.coalition_bits(np.arange(1 << 20), 20))
    phi20 = E3.shapley_direct(t20, 20)
    phi20_f, _ = PG.product_shapley(LUf, LWf, cf)          # q = 10
    rec["sub20_rel"] = rel(phi20_f, phi20)
    rec.update(max_rel=worst, max_rel_sklearn=worst_sk, max_rel_sub20=rec["sub20_rel"], tol=TOL,
               passed=bool(worst <= TOL and worst_sk <= TOL and rec["sub20_rel"] <= TOL))
    return out(f"v4_{ds}", rec)


def part_v5(ds):
    import productgame as PG

    n = L.DATASETS[ds]
    worst_ab, worst_eff, flags = 0.0, 0.0, []
    for i in L.PREP_INSTANCES:
        gi = L.load_gameinfo("svm", ds, i)
        worst_ab, worst_eff = max(worst_ab, gi["gt_rel_diff"]), max(worst_eff, gi["efficiency_rel"])
        if not (gi["gt_ok"] and gi["eff_ok"]):
            flags.append(i)
    worst_c, n_pairs = 0.0, 0
    for i in SUB_INSTANCES:
        _, (LU, LW, coef), _, _ = L.build_svm_game(ds, i)
        rng = np.random.default_rng([20261114, L.common().crc(ds), i, 5])
        pr = rng.choice(len(coef), 64, replace=False)
        A = PG.product_shapley_pairs(LU[pr], LW[pr])
        for k, p in enumerate(pr):
            players = np.arange(n) if n <= 30 else np.sort(rng.choice(n, 8, replace=False))
            c = PG.esp_shapley_mp(LU[p], LW[p], players)
            worst_c = max(worst_c, rel(A[k, players], c))
            n_pairs += 1
    return out(f"v5_{ds}", dict(check="V5 A vs B and efficiency (every C1 game); A vs mpmath 50 digits per pair",
                                games=len(L.PREP_INSTANCES), max_rel_ab=worst_ab, max_rel_eff=worst_eff,
                                flagged_games=flags, mp_pairs=n_pairs, max_rel_mp=worst_c,
                                players_per_pair=n if n <= 30 else 8, tol=TOL, tol_mp=1e-12,
                                passed=bool(worst_ab <= TOL and worst_eff <= TOL and not flags and worst_c <= 1e-12)))


def part_v6(ds):
    import block_mlp as BM

    E3 = L.e3()
    n = L.DATASETS[ds]
    p = BM.load(L.bmlp_path(ds))
    f = lambda Z: BM.output(p, Z)  # noqa: E731
    worst_tab, worst_gt, worst_eff = 0.0, 0.0, 0.0
    for i in L.PREP_INSTANCES:
        game, (tables, blocks), x, bg = L.build_bmlp_game(ds, i)
        rng = np.random.default_rng([20261114, L.common().crc(ds), i, 6])
        S = np.concatenate([np.zeros((1, n), bool), np.ones((1, n), bool), rng.random((500, n)) < rng.random((500, 1))])
        a, b = game(S), E3.value_of(f, x, bg, S)
        worst_tab = max(worst_tab, float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300)))
        gi = L.load_gameinfo("block_mlp", ds, i)
        worst_gt, worst_eff = max(worst_gt, gi["gt_rel_diff"]), max(worst_eff, gi["efficiency_rel"])
    # 16-player sub-game across at least two blocks (instance 0), enumerated by direct forward passes
    game, (tables, blocks), x, bg = L.build_bmlp_game(ds, 0)
    rng = np.random.default_rng([20261114, L.common().crc(ds), 16])
    k1, k2 = 0, 1
    free = np.sort(np.concatenate([rng.choice(blocks[k1], 8, replace=False), rng.choice(blocks[k2], 8, replace=False)]))
    present = rng.random(n) < 0.5
    S = full_coalitions(free, present, np.arange(1 << 16))
    t = E3.value_of(f, x, bg, S)
    phi_direct = E3.shapley_direct(t, 16)
    phi_blocks = np.zeros(16)                       # block-wise: each block's restricted game, from its table
    for t_k, blk in zip(tables, blocks):
        fb = np.nonzero(np.isin(free, blk))[0]      # positions in `free` of the block's free players
        if not len(fb):
            continue
        pos = {int(j): q for q, j in enumerate(blk)}
        fixed_mask = sum(1 << pos[int(j)] for j in blk if present[j] and j not in set(free.tolist()))
        m = len(fb)
        sub = np.empty(1 << m)
        for mask in range(1 << m):
            full = fixed_mask
            for q in range(m):
                if (mask >> q) & 1:
                    full |= 1 << pos[int(free[fb[q]])]
            sub[mask] = t_k[full]
        phi_blocks[fb] = E3.shapley_direct(sub, m)
    e_sub = rel(phi_blocks, phi_direct)
    with open(os.path.join(VDIR, f"v6_torch_{ds}.json")) as fh:
        torch_rec = json.load(fh)
    return out(f"v6_{ds}", dict(check="V6 C2: tables vs direct forward (500 random per game), direct vs Moebius, "
                                "efficiency, 16-player cross-block sub-game", games=len(L.PREP_INSTANCES),
                                max_rel_table=worst_tab, max_rel_gt=worst_gt, max_rel_eff=worst_eff,
                                max_rel_sub16=e_sub, max_rel_torch=torch_rec["max_rel"],
                                passed=bool(worst_tab <= 1e-12 and worst_gt <= TOL and worst_eff <= TOL
                                            and e_sub <= TOL and torch_rec["passed"])))


class DividendGame:
    """Seeded random game of order 3: all singletons, 100 random pairs, 200 random triples."""

    def __init__(self, n: int, seed: int) -> None:
        if n * (n - 1) // 2 < 100 or n * (n - 1) * (n - 2) // 6 < 200:
            raise ValueError(f"n = {n} has too few pairs or triples for this game")
        rng = np.random.default_rng([20261114, n, seed])
        T = [(i,) for i in range(n)]
        pairs = set()
        while len(pairs) < 100:
            pairs.add(tuple(sorted(rng.choice(n, 2, replace=False).tolist())))
        triples = set()
        while len(triples) < 200:
            triples.add(tuple(sorted(rng.choice(n, 3, replace=False).tolist())))
        self.terms = T + sorted(pairs) + sorted(triples)
        self.m = rng.normal(size=len(self.terms))
        self.n = self.n_players = n

    def exact(self):
        phi = np.zeros(self.n)
        for T, m in zip(self.terms, self.m):
            for i in T:
                phi[i] += m / len(T)
        return phi

    def __call__(self, coalitions):
        c = np.atleast_2d(np.asarray(coalitions, dtype=bool))
        out = np.zeros(len(c))
        for T, m in zip(self.terms, self.m):
            out += m * c[:, list(T)].all(1)
        return out


def part_v7(n):
    C, E3 = L.common(), L.e3()
    g = DividendGame(n, 0)
    exact = g.exact()
    v0, v1 = (float(v) for v in g(np.array([np.zeros(n, bool), np.ones(n, bool)])))
    norm = float(exact @ exact)
    ctx = dict(game=g, exact=exact, v_empty=v0, v_grand=v1, n=n, base={}, blank={})
    res, bad = {}, []
    for rule in L.rules_for(n):
        if C.rule_skip_reason(C.rule_count(rule, n, 0), n) or E3.rule_order(rule) < 3:
            continue
        r = L.call_rule(ctx, rule, 0, 900.0)
        res[rule] = dict(status=r["status"], nmse=r["nmse"])
        if not (r["status"].startswith("ok") and np.isfinite(r["nmse"]) and r["nmse"] < 1e-16):
            bad.append(rule)
    return out(f"v7_{n}", dict(check="V7 plumbing: order-3 dividend game, rules of exactness order >= 3 exact",
                               exact_norm_sq=norm, rules=res, failed=bad, max_nmse=max(v["nmse"] for v in res.values()),
                               passed=bool(res and not bad)))


def part_v8():
    bad, worst = [], 0.0
    for ds in L.DATASETS:
        for i in L.PREP_INSTANCES:
            gi = L.load_gameinfo("svm", ds, i)
            worst = max(worst, gi["kappa"])
            if not gi["kappa_ok"]:
                bad.append(f"{ds}:{i}")
    return out("v8", dict(check="V8 kappa * 2.2e-16 < 1e-10 on every C1 game (flagged otherwise)",
                          games=len(L.DATASETS) * len(L.PREP_INSTANCES), max_kappa=worst, flagged=bad,
                          passed=True, note="V8 flags games; it does not fail the validation"))


REQUIRED = (["rows", "v3", "v8"] + [f"{p}_{ds}" for p in ("v1", "v2", "v4", "v5", "v6", "v6_torch") for ds in L.DATASETS]
            + [f"v7_{n}" for n in L.DATASETS.values()])


def part_record():
    parts, missing = {}, []
    for name in REQUIRED:
        path = os.path.join(VDIR, f"{name}.json")
        if not os.path.exists(path):
            missing.append(name)
            continue
        with open(path) as f:
            parts[name] = bool(json.load(f)["passed"])
    passed = bool(not missing and all(parts.values()))
    L.write_json(L.VALIDATION_PATH, dict(passed=passed, parts=parts, missing=missing,
                                         written=time.strftime("%Y-%m-%d %H:%M:%S")))
    log(f"validation.json: passed={passed} missing={missing} failed={[k for k, v in parts.items() if not v]}")
    return passed


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", required=True,
                    choices=["rows", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "record"])
    ap.add_argument("--dataset", choices=list(L.DATASETS))
    ap.add_argument("--n", type=int)
    ap.add_argument("--instances")
    a = ap.parse_args(argv)
    import prepare as P

    t0 = time.time()
    if a.part == "rows":
        r = part_rows()
    elif a.part == "v1":
        r = part_v1(a.dataset)
    elif a.part == "v2":
        r = part_v2(a.dataset, P.parse_instances(a.instances))
    elif a.part == "v3":
        r = part_v3()
    elif a.part == "v4":
        r = part_v4(a.dataset)
    elif a.part == "v5":
        r = part_v5(a.dataset)
    elif a.part == "v6":
        r = part_v6(a.dataset)
    elif a.part == "v7":
        r = part_v7(a.n)
    elif a.part == "v8":
        r = part_v8()
    else:
        return 0 if part_record() else 1
    log(f"{a.part} done in {time.time() - t0:.0f}s")
    return 0 if r["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
