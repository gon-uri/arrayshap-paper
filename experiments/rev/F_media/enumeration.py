"""Chunked, resumable enumeration of all 2^n coalitions of a game, and the assembly of a table with
its validation (V3 anchor, V4 integrity).

A chunk unit scores the masks [lo, hi) (bit i <-> player i, as ``E3.coalition_bits``) with the game's
own callable (the anchor explanation's renderer, adapter and target) and writes ONE npz atomically:

    values (float64, hi - lo), lo, hi, anchor_masks, anchor_values, [probe_masks, probe_values],
    arrays of the game (label map / token ids), meta (JSON string: seconds, device, versions, ...)

``assemble`` concatenates the chunks of a game and checks: every index written exactly once, no NaN,
the anchor of every chunk identical up to the tolerance, the table equal to the anchor on the anchor's
coalitions, the singly re-scored probes equal to the table.
"""
from __future__ import annotations

import json
import os
import time

import numpy as np

import fcommon as F


def score_masks(score, masks: np.ndarray, n: int, sub: int = F.SUB) -> np.ndarray:
    out = np.empty(len(masks), dtype=np.float64)
    for s in range(0, len(masks), sub):
        out[s:s + sub] = score(F.bits(masks[s:s + sub], n))
    return out


def public_meta(meta: dict) -> dict:
    return {k: v for k, v in meta.items() if not k.startswith("_")}


def run_chunk(gd, chunk: int, path: str, lo: int | None = None, hi: int | None = None,
              with_probes: bool | None = None, extra_meta: dict | None = None) -> dict:
    """Enumerate one chunk of the game ``gd`` (a ``f1_games.GameDef``) and write ``path`` atomically."""
    n = gd.n
    if lo is None:
        lo, hi = F.chunk_range(gd.family, chunk)
    a_masks, a_vals = gd.anchor()
    t0 = time.perf_counter()
    masks = np.arange(lo, hi, dtype=np.int64)
    vals = score_masks(gd.score, masks, n)
    sec = time.perf_counter() - t0
    if not np.isfinite(vals).all():
        raise ValueError(f"non-finite values in chunk {chunk} ({int((~np.isfinite(vals)).sum())})")
    arrays = dict(values=vals, lo=np.int64(lo), hi=np.int64(hi), anchor_masks=a_masks, anchor_values=a_vals)
    probe_sec = 0.0
    if with_probes if with_probes is not None else chunk == 0:
        pm = F.probe_masks(gd.family, gd.game, n)
        t1 = time.perf_counter()
        arrays["probe_masks"] = pm
        arrays["probe_values"] = np.array([gd.score(F.bits([m], n))[0] for m in pm], dtype=np.float64)
        probe_sec = time.perf_counter() - t1
    inside = (a_masks >= lo) & (a_masks < hi)
    v3_here = float(np.max(np.abs(vals[a_masks[inside] - lo] - a_vals[inside]))) if inside.any() else None
    meta = dict(public_meta(gd.meta), family=gd.family, game=gd.game, chunk=chunk, n=n, lo=lo, hi=hi,
                seconds=sec, probe_seconds=probe_sec, sec_per_coalition=sec / max(1, hi - lo),
                anchor_points=int(len(a_masks)), anchor_max_abs_diff_in_chunk=v3_here,
                versions=F.versions(), live_hash=F.live_hash(), code_hash=F.code_hash(), written=F.now_iso(),
                **(extra_meta or {}))
    for k, v in gd.arrays.items():
        arrays[f"game_{k}"] = v
    arrays["meta"] = np.array(json.dumps(meta, default=F._jsonable))
    F.write_npz_atomic(path, **arrays)
    return meta


def load_chunk(path: str) -> dict:
    with np.load(path, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    d["meta"] = json.loads(str(d["meta"]))
    return d


def chunks_present(family: str, game: int, root: str = F.UNITS) -> list[int]:
    return [c for c in range(F.FAMILIES[family]["chunks"]) if os.path.exists(F.enum_path(family, game, c, root))]


def assemble(family: str, game: int, root: str = F.UNITS, tol: float | None = None) -> tuple[np.ndarray | None, dict]:
    """(table or None, validation record). The table is None when a chunk is missing or V3/V4 fail."""
    fam = F.FAMILIES[family]
    n, k = fam["n"], fam["chunks"]
    N = 1 << n
    rec = dict(family=family, game=game, n=n, chunks_expected=k)
    paths = [F.enum_path(family, game, c, root) for c in range(k)]
    missing = [c for c, p in enumerate(paths) if not os.path.exists(p)]
    rec["chunks_missing"] = missing
    if missing:
        rec["status"] = "incomplete"
        return None, rec
    t = np.full(N, np.nan)
    written = np.zeros(N, dtype=np.int64)
    anchors, metas, probes = [], [], None
    for p in paths:
        d = load_chunk(p)
        lo, hi = int(d["lo"]), int(d["hi"])
        t[lo:hi] = d["values"]
        written[lo:hi] += 1
        anchors.append((d["anchor_masks"], d["anchor_values"]))
        metas.append(d["meta"])
        if "probe_masks" in d:
            probes = (d["probe_masks"], d["probe_values"])
    tol = F.TOL_ANCHOR_FP32 if tol is None else float(tol)
    rec["tolerance"] = tol
    rec["v4_once"] = bool((written == 1).all())
    rec["v4_finite"] = bool(np.isfinite(t).all())
    am, av = anchors[0]
    rec["anchor_same_masks"] = bool(all(np.array_equal(a[0], am) for a in anchors))
    rec["anchor_chunk_spread"] = float(max(np.max(np.abs(a[1] - av)) for a in anchors)) if rec["anchor_same_masks"] else np.inf
    rec["targets_equal"] = len({json.dumps([m.get("target"), m.get("target_label")]) for m in metas}) == 1
    rec["v3_max_abs"] = float(np.max(np.abs(t[am] - av))) if rec["v4_finite"] else np.inf
    rec["v3_ends_max_abs"] = float(max(abs(t[0] - av[am == 0][0]) if (am == 0).any() else 0.0,
                                       abs(t[-1] - av[am == N - 1][0]) if (am == N - 1).any() else 0.0))
    rec["v4_probes_max_abs"] = (float(np.max(np.abs(t[probes[0]] - probes[1]))) if probes is not None else None)
    rec["seconds"] = float(sum(m["seconds"] for m in metas))
    rec["sec_per_coalition"] = rec["seconds"] / N
    rec["device"] = metas[0].get("device")
    rec["meta0"] = {k: v for k, v in metas[0].items() if k not in ("versions",)}
    rec["versions"] = metas[0].get("versions")
    ok = (rec["v4_once"] and rec["v4_finite"] and rec["anchor_same_masks"] and rec["targets_equal"]
          and rec["anchor_chunk_spread"] <= tol and rec["v3_max_abs"] <= tol
          and (rec["v4_probes_max_abs"] is not None and rec["v4_probes_max_abs"] <= tol))
    rec["status"] = "ok" if ok else "failed_validation"
    return (t if ok else None), rec
