"""Item G, block C: how noisy is sampled imputation (no noise simulated).

For one game: the model output for each of the 20 background rows separately on (i) the union of
the coalitions of the rules and (ii) 2000 uniformly drawn coalitions.  From the sample variance
s^2(S) over the rows: tau_eq(B) for B = 1, 20, 100 and, per rule, the exact heteroscedastic noise
term of Lemma 0 with fresh rows per coalition.  Checks: V7 (the mean over the rows reproduces the
stored table value (E3) or the game value (E2)) and the identity for the
hybrid rule (library rule on the mean game = mean of the rule over the single-row games).
"""
from __future__ import annotations

import time
import zlib

import numpy as np

import engine as EN
import noise as NZ

C_COLUMNS = ["dataset", "n", "model", "instance", "source", "rule", "n_coalitions", "kappa_bar", "scale_s", "v_range",
             "s_over_v_range", "mean_s2_uniform", "tau_eq_1", "tau_eq_20", "tau_eq_100", "hetero_nmse_B1",
             "hetero_nmse_B20", "hetero_nmse_B100", "hetero_ratio", "v7_dev", "v7_ok", "identity_dev", "identity_ok",
             "small_norm", "seconds"]
ROW_BATCH = 2000         # coalitions per model call (x 20 rows)


def uniform_coalitions(dataset: str, instance: int, n: int, m: int = NZ.C_UNIFORM) -> np.ndarray:
    rng = np.random.default_rng([NZ.BLOCK_SEED, zlib.crc32(dataset.encode()), instance])
    return rng.random((m, n)) < 0.5


def per_row_outputs(f, x, bg, coal: np.ndarray, source: str) -> np.ndarray:
    """(m, n_bg) model outputs f(x_S, b_notS), float64, in batches."""
    x = np.asarray(x)
    bg = np.atleast_2d(np.asarray(bg))
    if source == "e2":
        x, bg = x.astype(np.float32), bg.astype(np.float32)
    out = np.empty((len(coal), len(bg)))
    for s in range(0, len(coal), ROW_BATCH):
        mk = coal[s: s + ROW_BATCH]
        Z = np.where(mk[:, None, :], x[None, None, :], bg[None, :, :]).reshape(-1, len(x))
        out[s: s + len(mk)] = np.asarray(f(Z), dtype=np.float64).reshape(len(mk), len(bg))
    return out


def rule_list(source: str, n: int, instance: int) -> list[str]:
    import common as C

    out = []
    for rule in C.RULES:
        if C.rule_skip_reason(C.rule_count(rule, n, instance), n):
            continue
        if source == "e2" and n > 30 and rule in NZ.RULES_ONLY_SMALL:
            continue
        out.append(rule)
    return out


def run_c_game(ctx: dict, identity: bool = True) -> list[dict]:
    import check_weights as CW
    import common as C

    t0 = time.perf_counter()
    b = ctx["base"]
    ds, model, inst, n = b["dataset"], b["model"], b["instance"], ctx["n"]
    src = ctx["source"]
    norm = ctx["norm"]
    s_g = float(np.sqrt(norm / n))
    v_range = abs(ctx["v_grand"] - ctx["v_empty"])
    rules = rule_list(src, n, inst)
    RW = {r: CW.assemble(r, n, inst)[:2] for r in rules}
    U = uniform_coalitions(ds, inst, n)
    allc = np.vstack([U] + [RW[r][0] for r in rules])
    keys = NZ.packed_keys(allc)
    idx: dict = {}
    for k in keys:
        idx.setdefault(k, len(idx))
    pos = np.fromiter((idx[k] for k in keys), dtype=np.int64, count=len(keys))
    first = np.zeros(len(idx), dtype=np.int64)
    first[pos[::-1]] = np.arange(len(keys))[::-1]
    distinct = allc[first]
    Y = per_row_outputs(ctx["f"], ctx["x"], ctx["bg"], distinct, src)
    mean = Y.mean(1)
    # V7: the mean over the rows reproduces the game
    if src == "e3":
        w = (1 << np.arange(n)).astype(np.int64)
        ref = ctx["table"][distinct.astype(np.int64) @ w]
    else:
        ref = np.asarray(ctx["tree_game"](distinct), dtype=np.float64)
    scale = max(float(np.abs(ref).max()), 1e-300)
    v7 = float(np.abs(mean - ref).max() / scale)
    s2 = Y.var(1, ddof=1)
    s2u = float(s2[pos[: len(U)]].mean())
    tau_eq = {B: (np.sqrt(s2u / B) / s_g if s_g > 0 else np.nan) for B in NZ.C_B}
    rows = []
    off = len(U)
    ident = np.nan
    for r in rules:
        E, W = RW[r]
        p = pos[off: off + len(E)]
        off += len(E)
        kappa = float(np.sum(W * W) / n)
        het = float(np.sum((W * W) @ s2[p]))                     # sum_i sum_S w^2 s^2(S)
        if r == "hybrid" and identity:
            fn = C.build_rule("hybrid", n, inst)
            a = np.asarray(fn(CW.TableGame(E, mean[p])), dtype=float)
            bsum = np.zeros(n)
            for j in range(Y.shape[1]):
                bsum += np.asarray(fn(CW.TableGame(E, Y[p, j])), dtype=float)
            bm = bsum / Y.shape[1]
            sc = np.abs(W) @ np.abs(mean[p])
            ident = float(np.max(np.abs(a - bm) / np.maximum(sc, 1e-300)))
        small = int(norm < C.SMALL_NORM)
        rows.append(dict(dataset=ds, n=n, model=model, instance=inst, source=src, rule=r, n_coalitions=len(E),
                         kappa_bar=kappa, scale_s=s_g, v_range=v_range,
                         s_over_v_range=s_g / v_range if v_range > 0 else np.nan, mean_s2_uniform=s2u,
                         tau_eq_1=tau_eq[1], tau_eq_20=tau_eq[20], tau_eq_100=tau_eq[100],
                         hetero_nmse_B1=het / norm if not small else np.nan,
                         hetero_nmse_B20=het / 20 / norm if not small else np.nan,
                         hetero_nmse_B100=het / 100 / norm if not small else np.nan,
                         hetero_ratio=het / (n * s2u * kappa) if s2u > 0 and kappa > 0 else np.nan,
                         v7_dev=v7, v7_ok=int(v7 <= 1e-12), small_norm=small))
    for row in rows:
        row["identity_dev"] = ident
        row["identity_ok"] = int(ident <= 1e-10) if np.isfinite(ident) else np.nan
        row["seconds"] = time.perf_counter() - t0
    return rows
