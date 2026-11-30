#!/usr/bin/env python
"""Smoke run of item F (``run_units.py --smoke``): synthetic inputs only, results under results/smoke/.

1. F1-text path: a synthetic 11-word sentence (DistilBERT SST-2, mask removal, log-odds), all 2,048
   coalitions through the chunked enumeration with the anchor check and probes.
2. F1-image path: a synthetic 384 x 384 image, 1 x 11 stripes (ViT-B/32-384, blur, log-odds), 2,048
   coalitions.
3. Methods loop (frozen library) and live checks (live library) on both tables, each in its own process.
4. collect + analyze on the smoke folder.
Nothing from here enters the results.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fcommon as F  # noqa: E402

ROOT = os.path.join(F.SMOKE, "units")
OUT = os.path.join(F.SMOKE, "results")
SENTENCE = "The quiet little film was never quite as clever as hoped."   # synthetic, written for the smoke test
SMOKE_GAME = 30                                                          # outside instances 0..29
N = 11                                                                   # players (2,048 coalitions; the hybrid runs)


def synthetic_image():
    import numpy as np
    y, x = np.mgrid[0:384, 0:384] / 383.0
    img = np.stack([0.5 + 0.4 * np.sin(6 * x), 0.5 + 0.4 * np.cos(5 * y), 0.3 + 0.5 * x * y], -1)
    img[100:220, 140:300] = [0.9, 0.2, 0.1]
    return np.clip(img, 0, 1).astype(np.float32)


def part_enum() -> None:
    import numpy as np
    F.use_live()
    import enumeration as EN
    import f1_games as G1
    from shapcub import language
    tok, _, _ = G1.load_text_model("cpu")
    sentence = SENTENCE
    assert language.units(sentence, unit="word", tokenizer=tok).n == N
    jobs = [("f1_text", G1.text_game(sentence, SMOKE_GAME, n_expected=N, device="cpu")),
            ("f1_image", G1.image_game(synthetic_image(), SMOKE_GAME, grid=(1, N), patch=None))]
    for fam, gd in jobs:
        assert gd.n == N
        p = os.path.join(ROOT, "enum_raw", f"{fam}__g{SMOKE_GAME}.npz")
        meta = EN.run_chunk(gd, 0, p, lo=0, hi=1 << gd.n, with_probes=True)
        d = EN.load_chunk(p)
        t = d["values"]
        v3 = float(np.max(np.abs(t[d["anchor_masks"]] - d["anchor_values"])))
        v4 = float(np.max(np.abs(t[d["probe_masks"]] - d["probe_values"])))
        assert v3 <= F.TOL_ANCHOR_FP32 and v4 <= F.TOL_ANCHOR_FP32, (fam, v3, v4)
        os.makedirs(os.path.join(ROOT, "tables"), exist_ok=True)
        np.save(os.path.join(ROOT, "tables", f"{fam}__g{SMOKE_GAME}.npy"), t)
        print(f"smoke enum {fam}: {1 << gd.n} coalitions in {meta['seconds']:.1f} s on {meta['device']}; "
              f"V3 {v3:.1e}, V4 {v4:.1e}", flush=True)


def part_methods() -> None:
    import numpy as np
    import run_units as R
    for fam in ("f1_text", "f1_image"):
        t = np.load(os.path.join(ROOT, "tables", f"{fam}__g{SMOKE_GAME}.npy"))
        f = F.FAMILIES[fam]
        out = R.methods_payload(t, N, fam, SMOKE_GAME, f["dataset"], f["model"], 0.0, dict(status="smoke"))
        F.write_json_atomic(os.path.join(ROOT, "methods", f"{fam}__g{SMOKE_GAME}.json"), out)
        print(f"smoke methods {fam}: {len(out['rows'])} rows in {out['seconds']:.1f} s", flush=True)


def part_live() -> None:
    import numpy as np
    import run_units as R
    for fam in ("f1_text", "f1_image"):
        t = np.load(os.path.join(ROOT, "tables", f"{fam}__g{SMOKE_GAME}.npy"))
        out = R.live_payload(t, N, SMOKE_GAME)
        F.write_json_atomic(os.path.join(ROOT, "live", f"{fam}__g{SMOKE_GAME}.json"), out)
        print(f"smoke live {fam}: verdict {out['library']['verdict_class']}, {out['seconds']:.1f} s", flush=True)


def part_report() -> None:
    import collect
    import analyze
    val = collect.collect(ROOT, OUT, ["f1_text", "f1_image"])
    for stem, r in val["games"].items():
        assert r.get("v5", {}).get("ok"), (stem, r.get("v5"))
        assert r["v2"]["gt_ok"] and r["v2"]["eff_ok"], stem
    analyze.analyze(OUT, ROOT, figure=False)


def child(part: str) -> None:
    r = subprocess.run([sys.executable, os.path.abspath(__file__), part], env=dict(os.environ, HF_HUB_OFFLINE="1"))
    if r.returncode:
        raise SystemExit(f"smoke part {part} failed ({r.returncode})")


def main() -> int:
    F.ensure_dyld()
    if len(sys.argv) > 1:
        dict(enum=part_enum, methods=part_methods, live=part_live, report=part_report)[sys.argv[1]]()
        return 0
    t0 = time.time()
    shutil.rmtree(F.SMOKE, ignore_errors=True)
    for part in ("enum", "methods", "live", "report"):
        child(part)
    print(f"smoke OK in {time.time() - t0:.0f} s (results/smoke; not results)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
