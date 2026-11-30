#!/usr/bin/env python
"""Extract the small per-game inputs of item I from the stored E3 and E2 results (read only).

    python experiments/rev/I_gp/prepare_inputs.py          # any Python 3.12 with pandas

Writes ``inputs/e3_games.csv`` and ``inputs/e2_games.csv``: one row per game with the
stored budgets (the distinct (budget, budget_tag) pairs of the game's KernelSHAP rows, which reproduce
``e3_blackbox.baseline_budgets``), ``nominal_depth``, ``realised_order``, ``gt_rel_diff``/``treeshap_rel_diff``,
``n_active``, the stored hybrid row (seed, n_distinct, nmse; used by check V5 only) and, for E3, the
exact values ``phi_*`` of ``games.csv``.  No ShaplEIG output is read or written.
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gp_common as G  # noqa: E402

import pandas as pd  # noqa: E402

USE = ["dataset", "n", "model", "nominal_depth", "realised_order", "instance", "method", "budget_tag", "budget",
       "n_distinct", "seed", "nmse", "status", "n_active"]


def budgets_string(g: pd.DataFrame) -> str:
    k = g[["budget", "budget_tag"]].drop_duplicates().sort_values(["budget", "budget_tag"])
    if k.budget.duplicated().any():
        raise ValueError("one budget with two tags")
    return ";".join(f"{int(b)}:{t}" for b, t in zip(k.budget, k.budget_tag))


def extract(src: str, datasets: dict, models: list[str]) -> pd.DataFrame:
    root = G.E3_RESULTS if src == "e3" else G.E2_RESULTS
    extra = ["gt_rel_diff"] if src == "e3" else ["treeshap_rel_diff", "n_features_used"]
    d = pd.read_csv(os.path.join(root, "all_rows.csv"), usecols=USE + extra)
    d = d[d.dataset.isin(datasets) & d.model.isin(models) & d.instance.isin(G.INSTANCES)]
    keys = ["dataset", "model", "instance"]
    ks = d[d.method == "KernelSHAP"].groupby(keys).apply(budgets_string, include_groups=False).rename("budgets")
    hyb = d[(d.method == "hybrid") & (d.budget_tag == "hybrid")].set_index(keys)
    if hyb.index.duplicated().any():
        raise ValueError("more than one hybrid row per game")
    first = d.sort_values("method").groupby(keys).first()
    out = pd.DataFrame(dict(
        n=first.n, nominal_depth=first.nominal_depth, realised_order=first.realised_order, n_active=first.n_active,
        **{c: first[c] for c in extra},
    )).join(ks).join(hyb[["seed", "n_distinct", "nmse", "status"]].rename(columns=lambda c: f"hybrid_{c}"))
    if src == "e3":
        games = pd.read_csv(os.path.join(root, "games.csv"))
        games = games[games.dataset.isin(datasets) & games.model.isin(models) & games.instance.isin(G.INSTANCES)]
        phi = [c for c in games.columns if c.startswith("phi_")]
        out = out.join(games.set_index(keys)[["v_empty", "v_grand", "enum_seconds", *phi]])
    out = out.reset_index().sort_values(keys)
    expect = len(datasets) * len(models) * len(G.INSTANCES)
    if len(out) != expect or out.budgets.isna().any():
        raise ValueError(f"{src}: {len(out)} games with budgets, expected {expect}")
    return out


def main() -> int:
    os.makedirs(G.INPUTS_DIR, exist_ok=True)
    for src, ds, models in (("e3", G.E3_DATASETS, G.E3_MODELS), ("e2", G.E2_DATASETS, G.E2_MODELS)):
        out = extract(src, ds, models)
        path = os.path.join(G.INPUTS_DIR, f"{src}_games.csv")
        G.write_atomic(path, out.to_csv(index=False).encode())
        print(f"{G.rel(path)}: {len(out)} games")
    return 0


if __name__ == "__main__":
    sys.exit(main())
