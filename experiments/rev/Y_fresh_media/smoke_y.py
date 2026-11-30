#!/usr/bin/env python
"""Smoke case of item Y (``run_units.py --smoke``): synthetic inputs only, one process, results under
``results/smoke/``. NOT part of the experiment; no conclusion is drawn from it.

Path exercised, with Y's own unit bodies (the same functions as the experiment):
1. two smoke families registered in memory only (n = 11, the smallest n at which the hybrid runs):
   ``ysmoke_text`` (DistilBERT SST-2, [MASK], log-odds; 3 synthetic sentences of 11 words) and
   ``ysmoke_image`` (ViT-B/32-384, blur, log-odds; 1 synthetic 384 x 384 image, 1 x 11 stripes; the table
   in 2 chunks; one image game only, to stay within 10 minutes on the laptop); instances 90-92 (outside F's 0-29 and Y's 30-89);
2. enumeration units (all 2,048 coalitions, V3 anchor, V4 probes), methods units (7 rules, 13 baselines at
   every budget, 3 seeds, frozen library, direct shifted errors), live units (library check);
3. Y's collect and Y's analysis (item F's analysis through ``analyze_shift``, conventions P and raw);
4. independent checks of the exact values: (a) the live library's ``games.exact_shapley_from_table`` on
   every smoke table against the ground truth of the methods units (E3's ``spectrum``); (b) two games with
   7 players (a 7-word sentence, a 7-stripe image), whose Shapley values are computed by brute force over
   all 5,040 orderings from model calls keyed by sets of players (no bit masks), against the table of the
   enumeration path.
"""
from __future__ import annotations

import itertools
import json
import os
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import y_common as Y  # noqa: E402

F = Y.F
ROOT_UNITS = os.path.join(Y.SMOKE, "units")
OUT = os.path.join(Y.SMOKE, "results")
ANA = os.path.join(Y.SMOKE, "analysis")
GAMES = {"ysmoke_text": (90, 91, 92), "ysmoke_image": (90,)}   # 1 image game: the laptop budget of 10 min
N = 11
SENTENCES = {90: "The quiet little film was never quite as clever as hoped.",          # written for the smoke test
             91: "A warm and funny story that kept every viewer smiling throughout.",
             92: "The plot drags badly and the jokes simply never land well."}
SENTENCE_7 = "A bright, charming film well worth seeing."
SMOKE_FAMS = {"ysmoke_text": dict(n=N, dataset="smoke_sentences", model="distilbert_sst2", games=3, chunks=1,
                                  device="laptop", precision="float32"),
              "ysmoke_image": dict(n=N, dataset="smoke_images", model="vit_b32_384", games=1, chunks=2,
                                   device="laptop", precision="float32")}


def synthetic_image(k: int):
    import numpy as np
    y, x = np.mgrid[0:384, 0:384] / 383.0
    img = np.stack([0.5 + 0.4 * np.sin((6 + k) * x), 0.5 + 0.4 * np.cos((5 + 2 * k) * y), 0.3 + 0.5 * x * y], -1)
    img[100 + 20 * k:220 + 20 * k, 140 - 30 * k:300 - 30 * k] = [0.9, 0.2 + 0.2 * k, 0.1]
    return np.clip(img, 0, 1).astype(np.float32)


def y_module(name: str):
    """Y's own module ``name`` loaded as ``y_<name>`` (F's module of the same name keeps its slot)."""
    import importlib.util
    key = f"y_{name}"
    if key in sys.modules:
        return sys.modules[key]
    spec = importlib.util.spec_from_file_location(key, os.path.join(HERE, f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[key] = mod
    spec.loader.exec_module(mod)
    return mod


def register(RU) -> None:
    A = sys.modules["analyze"]
    for fam, f in SMOKE_FAMS.items():
        F.FAMILIES[fam] = f
        F.FAMILY_LABEL[fam] = fam
        A.FAMILY_OF[f["dataset"]] = fam
    G1 = sys.modules["f1_games"]
    for g in GAMES["ysmoke_text"]:
        RU.SMOKE_INPUTS[("ysmoke_text", g)] = (lambda dev, g=g: G1.text_game(SENTENCES[g], g, n_expected=N, device="cpu",
                                                                            family="ysmoke_text"))
    for g in GAMES["ysmoke_image"]:
        RU.SMOKE_INPUTS[("ysmoke_image", g)] = (lambda dev, g=g: G1.image_game(synthetic_image(g - 90), g, grid=(1, N),
                                                                             patch=None, family="ysmoke_image"))


def brute_force_check(kind: str) -> dict:
    """Shapley values of a 7-player game by all 7! orderings, from model calls keyed by frozensets."""
    import numpy as np
    EN = sys.modules["enumeration"]
    G1 = sys.modules["f1_games"]
    sys.modules["run_units"]._free_models()               # cached adapters belong to an earlier import
    F.use_live()
    from shapcub.games import exact_shapley_from_table
    n = 7
    if kind == "text":
        gd = G1.text_game(SENTENCE_7, 93, n_expected=n, device="cpu", family="ysmoke_text")
    else:
        gd = G1.image_game(synthetic_image(3), 93, grid=(1, n), patch=None, family="ysmoke_image")
    # (i) the enumeration path: masks 0..127 through run_chunk (bit i <-> player i)
    p = os.path.join(ROOT_UNITS, "bruteforce", f"{kind}__n7.npz")
    EN.run_chunk(gd, 0, p, lo=0, hi=1 << n, with_probes=False)
    t = EN.load_chunk(p)["values"]
    # (ii) brute force: every subset as a frozenset, scored once as a boolean row built from the set
    subsets = [frozenset(c) for k in range(n + 1) for c in itertools.combinations(range(n), k)]
    rows = np.zeros((len(subsets), n), dtype=bool)
    for r, s in enumerate(subsets):
        rows[r, list(s)] = True
    vals = gd.score(rows)
    v = {s: float(x) for s, x in zip(subsets, vals)}
    phi_bf = np.zeros(n)
    perms = 0
    for order in itertools.permutations(range(n)):
        cur = frozenset()
        for i in order:
            nxt = cur | {i}
            phi_bf[i] += v[nxt] - v[cur]
            cur = nxt
        perms += 1
    phi_bf /= perms
    # (iii) the table's values by E3's spectrum (frozen) and the live library's exact routine
    phi_live = exact_shapley_from_table(t)
    M = sys.modules["methods"]
    _, _, E3 = M.modules()
    phi_e3 = E3.spectrum(t, n)["phi"]
    scale = float(np.linalg.norm(phi_bf))
    return dict(kind=kind, n=n, orderings=perms, coalitions=len(subsets),
                rel_diff_bruteforce_vs_e3=float(np.linalg.norm(phi_bf - phi_e3) / scale),
                rel_diff_bruteforce_vs_live=float(np.linalg.norm(phi_bf - phi_live) / scale),
                max_abs_table_vs_set_calls=float(max(abs(t[sum(1 << i for i in s)] - v[s]) for s in subsets)),
                efficiency_bf=float(phi_bf.sum() - (v[frozenset(range(n))] - v[frozenset()])))


def main() -> int:
    import numpy as np
    import pandas as pd
    F.ensure_dyld()
    os.environ["HF_HUB_OFFLINE"] = "1"
    t_all = time.time()
    shutil.rmtree(Y.SMOKE, ignore_errors=True)
    Y.f_modules()
    RU = sys.modules.get("__main__")
    if not hasattr(RU, "SMOKE_INPUTS"):                     # called from a test or another driver
        RU = y_module("run_units")
    register(RU)
    timing = {}
    for kind in ("enum", "methods", "live"):                # live library, then frozen, then live
        for fam in SMOKE_FAMS:
            for g in GAMES[fam]:
                uids = ([f"enum__{fam}__g{g}__c{c}" for c in range(SMOKE_FAMS[fam]["chunks"])] if kind == "enum"
                        else [f"{kind}__{fam}__g{g}"])
                for uid in uids:
                    t0 = time.time()
                    assert RU.run_unit(uid, ROOT_UNITS) == 0, uid
                    timing.setdefault(f"{kind}_{fam}", []).append(time.time() - t0)
    YC = y_module("collect")
    yv = YC.collect(ROOT_UNITS, OUT, list(SMOKE_FAMS), expected={f: list(GAMES[f]) for f in SMOKE_FAMS})
    YA = y_module("analyze")
    t0 = time.time()
    YA.analyze(smoke=True, results=OUT, units=ROOT_UNITS, outroot=ANA, fams=list(SMOKE_FAMS), gate=False, pooled=False)
    timing["analysis"] = [time.time() - t0]
    # independent check (a): live exact routine on every smoke table vs the methods units' ground truth
    F.use_live()
    from shapcub.games import exact_shapley_from_table
    EN, FR = sys.modules["enumeration"], sys.modules["run_units"]
    games = pd.read_csv(os.path.join(OUT, "games.csv"))
    chk_a = []
    for gi in games.itertuples():
        t, _ = FR.table_for(gi.family, int(gi.instance), ROOT_UNITS)
        phi_gt = np.array([getattr(gi, f"phi_{i}") for i in range(N)])
        phi_live = exact_shapley_from_table(t)
        chk_a.append(dict(family=gi.family, instance=int(gi.instance),
                          rel_diff=float(np.linalg.norm(phi_live - phi_gt) / np.linalg.norm(phi_gt)),
                          gt_rel_diff_e3=float(gi.gt_rel_diff)))
    chk_b = [brute_force_check("text"), brute_force_check("image")]
    rates = {}
    for fam in SMOKE_FAMS:
        secs = []
        for g in GAMES[fam]:
            for c in range(SMOKE_FAMS[fam]["chunks"]):
                secs.append(EN.load_chunk(F.enum_path(fam, g, c, ROOT_UNITS))["meta"]["sec_per_coalition"])
        rates[fam] = dict(ms_per_coalition=1e3 * float(np.median(secs)),
                          device=EN.load_chunk(F.enum_path(fam, GAMES[fam][0], 0, ROOT_UNITS))["meta"]["device"])
    prim = pd.read_csv(os.path.join(ANA, "smoke_P", "primary.csv"))
    rows = pd.read_csv(os.path.join(OUT, "all_rows.csv"))
    rep = dict(label="SMOKE CASE: synthetic inputs, not part of the experiment; no conclusion is drawn from it",
               seconds_total=time.time() - t_all, timing={k: float(np.sum(v)) for k, v in timing.items()}, rates=rates,
               rows=len(rows), methods=sorted(rows.method.unique()), validation=yv,
               exact_check_live_vs_e3=chk_a, exact_check_bruteforce=chk_b,
               primary=json.loads(prim.to_json(orient="records")))
    ok = (all(r["rel_diff"] < 1e-10 for r in chk_a)
          and all(c["rel_diff_bruteforce_vs_e3"] < 1e-10 and c["rel_diff_bruteforce_vs_live"] < 1e-10
                  and c["max_abs_table_vs_set_calls"] <= F.TOL_ANCHOR_FP32 for c in chk_b)
          and all(not v["incomplete"] for v in yv["families"].values()) and len(prim) == 2)
    rep["ok"] = bool(ok)
    F.write_json_atomic(os.path.join(Y.SMOKE, "smoke_report.json"), rep)
    print(json.dumps(dict(ok=rep["ok"], seconds=round(rep["seconds_total"]), rates=rates,
                          live_vs_e3_max=max(r["rel_diff"] for r in chk_a),
                          bruteforce=[{k: c[k] for k in ("kind", "rel_diff_bruteforce_vs_e3", "rel_diff_bruteforce_vs_live",
                                                         "max_abs_table_vs_set_calls")} for c in chk_b]), indent=1))
    print(f"smoke {'OK' if ok else 'FAILED'} in {time.time() - t_all:.0f} s (results/smoke; not part of the experiment)")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
