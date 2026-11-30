#!/usr/bin/env python
"""Laptop preparation of item C: models, cluster inputs, exact values, rule budgets.

Run from the project root with the project's interpreter, one thread:

    prepare.py --part models  --dataset breast_cancer        # SVM + block network, rows, fit statistics
    prepare.py --part mlpref  --dataset breast_cancer        # unconstrained sklearn MLP (fit statistics only)
    prepare.py --part tables  --dataset nhanesi --instances 0-9
    prepare.py --part exact   --model svm --dataset nhanesi --instances 0-9
    prepare.py --part budgets --n 101
    prepare.py --part info                                   # merge fit statistics -> inputs/model_info.csv

Every part writes its files atomically and skips what exists (``--force`` recomputes).  Nothing
here runs a rule or a baseline.  No result of the experiment is printed.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import c_lib as L  # noqa: E402

LAPTOP = os.path.join(L.INPUTS, "laptop")          # sklearn objects (laptop validation only)


def log(msg):
    print(f"[prepare {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def parse_instances(spec: str | None) -> list[int]:
    if not spec:
        return list(L.PREP_INSTANCES)
    out = []
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def split(dataset: str):
    """E2/E3's split: (X, y, task, train idx, explained idx (100), hold-out idx)."""
    C = L.common()
    X, y, task = C.load_xy(dataset)
    perm = np.random.default_rng([C.SEED_SPLIT, C.crc(dataset)]).permutation(len(X))
    ntr = min(C.N_TRAIN_MAX, int(0.8 * len(X)))
    return X, y, task, perm[:ntr], perm[ntr: ntr + C.N_TEST_KEEP], perm[ntr:]


def scores(f, task, X, y) -> dict:
    s = f(X)
    if task == "classification":
        from sklearn.metrics import roc_auc_score

        return dict(accuracy=float(np.mean((s > 0.0) == (y > 0.5))), auc=float(roc_auc_score(y, s)))
    return dict(r2=float(1.0 - np.sum((y - s) ** 2) / np.sum((y - y.mean()) ** 2)))


# =========================================================================== parts
def part_models(dataset: str, force: bool) -> None:
    import joblib

    import block_mlp as BM
    import productgame as PG

    C, E3 = L.common(), L.e3()
    os.makedirs(LAPTOP, exist_ok=True)
    n = L.DATASETS[dataset]
    X, y, task, tr, te, hold = split(dataset)
    Xtr, ytr = X[tr], y[tr]
    # --- same rows as E2 (bundle) and the E2 background seeds
    b2 = joblib.load(C.bundle_path(dataset))
    assert np.array_equal(b2["Xtr"], Xtr) and np.array_equal(b2["Xte"], X[te]), "split differs from E2's bundle"
    inst = np.arange(len(te))
    bg_idx = np.stack([np.random.default_rng([C.SEED_BG, C.crc(dataset), int(i)]).choice(len(Xtr), C.N_BG, replace=False)
                       for i in inst])
    rows = dict(instances=inst, X=X[te], bg=Xtr[bg_idx], bg_idx=bg_idx, train_idx=tr, test_idx=te)
    if force or not os.path.exists(L.rows_path(dataset)):
        tmp = L.rows_path(dataset)[:-4] + f".tmp{os.getpid()}.npz"
        np.savez(tmp, **rows)
        os.replace(tmp, L.rows_path(dataset))
    info = {}
    # --- C1: E3's svm pipeline on the E2 training rows
    if force or not os.path.exists(L.svm_path(dataset)):
        t0 = time.time()
        m = E3.build_model("svm", task).fit(Xtr[: E3.SVM_TRAIN_MAX], ytr[: E3.SVM_TRAIN_MAX])
        p = PG.svm_params(m, task)
        PG.save_params(L.svm_path(dataset), p)
        joblib.dump(dict(model=m, task=task), os.path.join(LAPTOP, f"svm_{dataset}.joblib"))
        f = E3.output_fn(m, "svm", task)
        info["svm"] = dict(task=task, n=n, n_train=int(min(len(Xtr), E3.SVM_TRAIN_MAX)), n_support=int(len(p["sv"])),
                           gamma=p["gamma"], fit_seconds=time.time() - t0,
                           **{f"train_{k}": v for k, v in scores(f, task, Xtr, ytr).items()},
                           **{f"test_{k}": v for k, v in scores(f, task, X[hold], y[hold]).items()})
        log(f"{dataset}: svm trained, {len(p['sv'])} support vectors, {time.time() - t0:.1f}s")
    # --- C2: block network
    if force or not os.path.exists(L.bmlp_path(dataset)):
        from sklearn.preprocessing import StandardScaler

        t0 = time.time()
        sc = StandardScaler().fit(Xtr)
        Xs = sc.transform(Xtr)
        if task == "classification":
            ym, ys, yt = 0.0, 1.0, ytr
        else:
            ym, ys = float(ytr.mean()), float(ytr.std())
            yt = (ytr - ym) / ys
        blocks = BM.partition(dataset, n)
        w = BM.train(Xs, yt, blocks, task, log=lambda s: log(f"{dataset} block_mlp {s}"))
        torch_fwd = w.pop("_torch_forward")
        p = dict(w, mu=sc.mean_.astype(np.float64), sd=sc.scale_.astype(np.float64), out_mean=ym, out_scale=ys,
                 task=task, K=len(blocks), **{f"block_{k}": b for k, b in enumerate(blocks)})
        BM.save(L.bmlp_path(dataset), p)
        pl = BM.load(L.bmlp_path(dataset))
        f = lambda Z: BM.output(pl, Z)  # noqa: E731
        # V6 (first check): numpy float64 forward vs torch float32 forward (sanity, 1e-5)
        Zc = np.concatenate([Xtr, X[te]])
        f64 = f(Zc)
        f32 = ym + ys * torch_fwd(((Zc - pl["mu"]) / pl["sd"]).astype(np.float32)).astype(np.float64)
        rel = float(np.max(np.abs(f64 - f32)) / max(np.max(np.abs(f64)), 1e-300))
        L.write_json(os.path.join(L.INPUTS, "validation", f"v6_torch_{dataset}.json"),
                     dict(check="V6 numpy float64 vs torch float32 forward", rows=len(Zc), max_rel=rel, tol=1e-5,
                          passed=bool(rel <= 1e-5)))
        info["block_mlp"] = dict(task=task, n=n, n_train=len(Xtr), blocks="|".join(str(len(b)) for b in blocks),
                                 fit_seconds=time.time() - t0, epochs=BM.EPOCHS,
                                 **{f"train_{k}": v for k, v in scores(f, task, Xtr, ytr).items()},
                                 **{f"test_{k}": v for k, v in scores(f, task, X[hold], y[hold]).items()})
        log(f"{dataset}: block_mlp trained ({'/'.join(str(len(b)) for b in blocks)}), {time.time() - t0:.1f}s, "
            f"torch check {rel:.1e}")
    ipath = os.path.join(L.INPUTS, "fit", f"{dataset}.json")
    old = {}
    if os.path.exists(ipath):
        with open(ipath) as fh:
            old = json.load(fh)
    old.update(info)
    L.write_json(ipath, old)


def part_mlpref(dataset: str, force: bool) -> None:
    """The unconstrained sklearn MLP (64, 64) on all n features, as E3 trains it (fit statistics)."""
    E3 = L.e3()
    ipath = os.path.join(L.INPUTS, "fit", f"{dataset}.json")
    with open(ipath) as fh:
        old = json.load(fh)
    if "mlp_unconstrained" in old and not force:
        return
    X, y, task, tr, te, hold = split(dataset)
    t0 = time.time()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        m = E3.build_model("mlp", task).fit(X[tr], y[tr])
    rec = dict(task=task, n=L.DATASETS[dataset], n_train=len(tr), fit_seconds=time.time() - t0,
               fit_warnings="; ".join(sorted({w.category.__name__ for w in caught})),
               explained_output="P(y=1)" if task == "classification" else "prediction")
    rec.update({f"train_{k}": v for k, v in E3.score_of(m, "mlp", task, X[tr], y[tr]).items()})
    rec.update({f"test_{k}": v for k, v in E3.score_of(m, "mlp", task, X[hold], y[hold]).items()})
    old["mlp_unconstrained"] = rec
    L.write_json(ipath, old)
    log(f"{dataset}: unconstrained MLP fitted ({time.time() - t0:.1f}s)")


def part_tables(dataset: str, instances, force: bool) -> None:
    import block_mlp as BM

    p = BM.load(L.bmlp_path(dataset))
    os.makedirs(os.path.join(L.INPUTS, "tables"), exist_ok=True)
    for i in instances:
        path = L.table_path(dataset, i)
        if os.path.exists(path) and not force:
            continue
        t0 = time.time()
        x, bg = L.game_rows(dataset, i)
        tables, const = BM.block_tables(p, x, bg)
        tmp = path[:-4] + f".tmp{os.getpid()}.npz"
        np.savez(tmp, const=const, **{f"t_{k}": t for k, t in enumerate(tables)})
        os.replace(tmp, path)
        log(f"{dataset} i{i:03d}: block tables {time.time() - t0:.1f}s")


def exact_svm(dataset: str, i: int) -> dict:
    import productgame as PG

    E3 = L.e3()
    n = L.DATASETS[dataset]
    p = PG.load_params(L.svm_path(dataset))
    x, bg = L.game_rows(dataset, i)
    t0 = time.perf_counter()
    LU, LW, coef, const = PG.game_pairs(p, x, bg)
    game = PG.ProductGame(LU, LW, coef, const)
    v0, v1 = (float(v) for v in game(np.array([np.zeros(n, bool), np.ones(n, bool)])))
    phi_a, kap = PG.product_shapley(LU, LW, coef)
    t_a = time.perf_counter() - t0
    phi_b, _ = PG.product_shapley(LU, LW, coef, q=n)
    orders = PG.product_orders(LU, LW, coef, kmax=4)
    na = float(np.linalg.norm(phi_a))
    dv = v1 - v0
    scale = max(abs(v0), abs(v1))
    rec = dict(dataset=dataset, n=n, model="svm", instance=i, task=p["task"], ground_truth="product_game_gl",
               realised_order=n, n_pairs=int(len(coef)), q_a=int(math.ceil(n / 2)), q_b=n,
               v_empty=v0, v_grand=v1, exact_norm_sq=na ** 2,
               gt_rel_diff=float(np.linalg.norm(phi_a - phi_b) / max(na, 1e-300)),
               efficiency_rel=float(abs(phi_a.sum() - dv) / max(np.abs(phi_a).sum(), abs(dv), 1e-300)),
               table_scale=scale, kappa=float(np.linalg.norm(kap) / max(na, 1e-300)),
               order_sum_check=float(np.linalg.norm(orders.sum(0) - phi_a) / max(na, 1e-300)),
               gt_seconds_a=t_a, seconds=time.perf_counter() - t0)
    floor_abs = 1e-12 * max(scale, 1e-300)
    gt_abs, eff_abs = float(np.linalg.norm(phi_a - phi_b)), float(abs(phi_a.sum() - dv))
    rec["gt_ok"] = bool(rec["gt_rel_diff"] <= E3.GT_TOL or gt_abs <= floor_abs)
    rec["eff_ok"] = bool(rec["efficiency_rel"] <= E3.EFF_TOL or eff_abs <= floor_abs)
    rec["gt_hard_ok"] = bool(rec["gt_rel_diff"] <= E3.GT_TOL_HARD or gt_abs <= floor_abs)
    rec["eff_hard_ok"] = bool(rec["efficiency_rel"] <= E3.EFF_TOL_HARD or eff_abs <= floor_abs)
    rec["kappa_ok"] = bool(rec["kappa"] * 2.2e-16 < 1e-10)          # V8
    rec.update(PG.order_descriptors(phi_a, orders))
    x_, bg_ = x, bg
    rec["n_active"] = int((x_[None, :] != bg_).any(0).sum())
    rec.update({f"phi_{k}": float(v) for k, v in enumerate(phi_a)})
    rec.update({f"phib_{k}": float(v) for k, v in enumerate(phi_b)})
    return rec


def exact_bmlp(dataset: str, i: int) -> dict:
    import block_mlp as BM

    E3 = L.e3()
    n = L.DATASETS[dataset]
    game, (tables, blocks), x, bg = L.build_bmlp_game(dataset, i)
    t0 = time.perf_counter()
    ex = BM.block_exact(tables, blocks, n)
    phi = ex["phi"]
    v0, v1 = (float(v) for v in game(np.array([np.zeros(n, bool), np.ones(n, bool)])))
    na = float(np.linalg.norm(phi))
    dv = v1 - v0
    scale = max(max(float(np.abs(t).max()) for t in tables), abs(game.const))
    rec = dict(dataset=dataset, n=n, model="block_mlp", instance=i, ground_truth="block_enumeration",
               realised_order=int(max(len(b) for b in blocks)), blocks="|".join(str(len(b)) for b in blocks),
               v_empty=v0, v_grand=v1, exact_norm_sq=na ** 2,
               gt_rel_diff=float(np.linalg.norm(phi - ex["phi_moebius"]) / max(na, 1e-300)),
               efficiency_rel=float(abs(phi.sum() - dv) / max(np.abs(phi).sum(), abs(dv), 1e-300)),
               table_scale=scale, seconds=time.perf_counter() - t0)
    floor_abs = 1e-12 * max(scale, 1e-300)
    gt_abs, eff_abs = float(np.linalg.norm(phi - ex["phi_moebius"])), float(abs(phi.sum() - dv))
    rec["gt_ok"] = bool(rec["gt_rel_diff"] <= E3.GT_TOL or gt_abs <= floor_abs)
    rec["eff_ok"] = bool(rec["efficiency_rel"] <= E3.EFF_TOL or eff_abs <= floor_abs)
    rec["gt_hard_ok"] = bool(rec["gt_rel_diff"] <= E3.GT_TOL_HARD or gt_abs <= floor_abs)
    rec["eff_hard_ok"] = bool(rec["efficiency_rel"] <= E3.EFF_TOL_HARD or eff_abs <= floor_abs)
    rec.update(BM.spectrum_record(phi, ex["per_order"], ex["m2"]))
    rec["n_active"] = int((x[None, :] != bg).any(0).sum())
    rec.update({f"phi_{k}": float(v) for k, v in enumerate(phi)})
    return rec


def part_exact(model: str, dataset: str, instances, force: bool) -> None:
    for i in instances:
        path = L.gameinfo_path(model, dataset, i)
        if os.path.exists(path) and not force:
            continue
        rec = (exact_svm if model == "svm" else exact_bmlp)(dataset, i)
        L.write_json(path, rec)
        log(f"{model} {dataset} i{i:03d}: exact values {rec['seconds']:.1f}s "
            f"(checks: gt {'ok' if rec['gt_ok'] else 'FLAG'}, eff {'ok' if rec['eff_ok'] else 'FLAG'})")


def part_budgets(n: int, force: bool) -> None:
    budgets = {}
    if os.path.exists(L.BUDGETS_PATH):
        with open(L.BUDGETS_PATH) as f:
            budgets = json.load(f)
    if str(n) in budgets and not force:
        return
    t0 = time.time()
    C = L.common()
    out = {}
    fixed = {}
    for rule in L.budget_rules_for(n):
        if rule.startswith("hermite"):
            fixed[rule] = L.realised_rule_count(rule, n, 0)
    for i in L.PREP_INSTANCES:
        rec = dict(fixed)
        for rule in L.budget_rules_for(n):
            if rule not in rec:
                rec[rule] = L.realised_rule_count(rule, n, i)
            th = C.rule_count(rule, n, i)
            if th != rec[rule]:
                log(f"n={n} i{i}: {rule} realised {rec[rule]} != theory {th}")
        out[str(i)] = rec
    budgets[str(n)] = out
    L.write_json(L.BUDGETS_PATH, budgets)
    log(f"n={n}: rule budgets of {len(out)} instances ({time.time() - t0:.0f}s)")


def part_info() -> None:
    import pandas as pd

    rows = []
    for ds in L.DATASETS:
        p = os.path.join(L.INPUTS, "fit", f"{ds}.json")
        if not os.path.exists(p):
            continue
        with open(p) as f:
            d = json.load(f)
        for model, rec in d.items():
            rows.append(dict(dataset=ds, model=model, **rec))
    L.write_atomic(L.MODEL_INFO_PATH, pd.DataFrame(rows).to_csv(index=False))
    log(f"model_info.csv: {len(rows)} rows")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", required=True, choices=["models", "mlpref", "tables", "exact", "budgets", "info"])
    ap.add_argument("--dataset", choices=list(L.DATASETS))
    ap.add_argument("--model", choices=L.MODELS)
    ap.add_argument("--instances")
    ap.add_argument("--n", type=int)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    inst = parse_instances(a.instances)
    if a.part == "models":
        part_models(a.dataset, a.force)
    elif a.part == "mlpref":
        part_mlpref(a.dataset, a.force)
    elif a.part == "tables":
        part_tables(a.dataset, inst, a.force)
    elif a.part == "exact":
        part_exact(a.model, a.dataset, inst, a.force)
    elif a.part == "budgets":
        part_budgets(a.n, a.force)
    else:
        part_info()
    return 0


if __name__ == "__main__":
    sys.exit(main())
