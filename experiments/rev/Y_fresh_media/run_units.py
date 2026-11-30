#!/usr/bin/env python
"""Item Y units. Item F's unit bodies, imported.

    python experiments/rev/Y_fresh_media/run_units.py --list
    python experiments/rev/Y_fresh_media/run_units.py --manifest
    python experiments/rev/Y_fresh_media/run_units.py --dry-run [--where laptop|cluster]
    python experiments/rev/Y_fresh_media/run_units.py --unit enum__f1_text__g30__c0
    python experiments/rev/Y_fresh_media/run_units.py --smoke

Laptop: the project's ``.venv`` with ``HF_HUB_OFFLINE=1`` (nothing is downloaded). Cluster GPU: item F's
venv in F's GPU work folder (``slurm/job_y_gpu.sh``). One result file per unit, written atomically;
a unit whose result exists is skipped, so any run can be interrupted and resumed. Exit 3 = blocked (an
input or a gate is missing, or the unit needs CUDA and there is none).

Units (instances: text 30-59, images 30-89; F's games 0-29 only in the G0 checks):

    g0refs                     F's stored tables -> inputs/g0_refs.npz (+ F's image list)   laptop
    g0__text                   F's text games 0, 29 rebuilt with the live library            laptop
    g0__harness                F's methods payload on F's tables f1_text/f1_image g00        laptop
    g0__image                  F's image game 0 rebuilt on the GPU (file from the archive)    GPU
    select__text               the 30 fresh sentences (tokenizer only)                       laptop
    select__image              download, check, extract positions 1-9, record (no model)     cluster
    enum__f1_text__gNN__c0     the 2^14 table of a fresh sentence (live library)            laptop
    enum__f1_image__gNN__cK    one quarter of the 2^16 table of a fresh photograph            GPU
    methods__<fam>__gNN        E3 methods loop on the table (frozen library) + direct shift   laptop
    live__<fam>__gNN           library check, exact pairs, shapiq pair estimators           laptop

Gates enforced here: a text enumeration needs g0__text and g0__harness passed; an image enumeration
needs g0__image passed; a methods unit needs g0__harness passed.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import y_common as Y  # noqa: E402

F = Y.F
Y.f_modules()
FR = sys.modules["run_units"]          # item F's run_units (methods_payload, live_payload, table_for, ...)
BLOCKED = 3
CHUNK_EST = 125.0                      # seconds per image chunk of 16,384 (F job 24240: 2.0 min)
FRESH_FAMS = set(Y.FAMILIES)


class Blocked(Exception):
    pass


# =========================================================================== registry
def all_units() -> list[dict]:
    u = [dict(unit="g0refs", where="laptop", mem_gb=1.0, est_seconds=10),
         dict(unit="g0__text", where="laptop", mem_gb=2.0, est_seconds=60),
         dict(unit="g0__harness", where="laptop", mem_gb=2.0, est_seconds=120),
         dict(unit="select__text", where="laptop", mem_gb=2.0, est_seconds=40),
         dict(unit="select__image", where="cluster", mem_gb=4.0, est_seconds=300, partition="gpu_rtx_2000"),
         dict(unit="g0__image", where="cluster", mem_gb=4.0, est_seconds=120, partition="gpu_rtx_2000")]
    for g in Y.TEXT_INSTANCES:
        u.append(dict(unit=f"enum__f1_text__g{g:02d}__c0", where="laptop", mem_gb=2.0, est_seconds=250))
    for g in Y.IMAGE_INSTANCES:
        for c in range(F.FAMILIES["f1_image"]["chunks"]):
            u.append(dict(unit=f"enum__f1_image__g{g:02d}__c{c}", where="cluster", mem_gb=4.0,
                          est_seconds=CHUNK_EST, partition="gpu_rtx_2000"))
    for fam in Y.FAMILIES:
        for g in Y.INSTANCES[fam]:
            u.append(dict(unit=f"methods__{fam}__g{g:02d}", where="laptop", mem_gb=1.0,
                          est_seconds=55 if fam == "f1_image" else 30))
            u.append(dict(unit=f"live__{fam}__g{g:02d}", where="laptop", mem_gb=1.0, est_seconds=6))
    for x in u:
        x.setdefault("threads", 1)
        x["tier"] = 7
        x["result"] = Y.rel(result_path(x["unit"]))
    return u


def parse(uid: str) -> dict:
    p = uid.split("__")
    kind = p[0]
    d = dict(kind=kind, uid=uid)
    if kind in ("enum", "methods", "live"):
        d["family"], d["game"] = p[1], int(p[2][1:])
        if kind == "enum":
            d["chunk"] = int(p[3][1:])
        fam = d["family"]
        if fam not in F.FAMILIES:
            raise KeyError(uid)
        if fam in FRESH_FAMS and d["game"] not in Y.INSTANCES[fam]:
            raise KeyError(f"{uid}: game {d['game']} is not a Y instance of {fam}")
        if kind == "enum" and not 0 <= d["chunk"] < F.FAMILIES[fam]["chunks"]:
            raise KeyError(uid)
    elif kind in ("g0", "select"):
        if uid not in ("g0__text", "g0__harness", "g0__image", "select__text", "select__image"):
            raise KeyError(uid)
    elif uid != "g0refs":
        raise KeyError(uid)
    return d


def result_path(uid: str, root: str = Y.UNITS) -> str:
    d = parse(uid)
    k = d["kind"]
    if k == "enum":
        return F.enum_path(d["family"], d["game"], d["chunk"], root)
    if k in ("methods", "live"):
        return os.path.join(root, k, f"{F.game_stem(d['family'], d['game'])}.json")
    if uid == "select__text":
        return Y.TEXT_CSV
    if uid == "select__image":
        return Y.IMAGE_CSV
    if uid == "g0refs":
        return Y.G0_REFS
    return os.path.join(root, "g0", f"{uid}.json")


# =========================================================================== gates
def gate_ok(uid: str) -> bool:
    p = result_path(uid)
    if not os.path.exists(p):
        return False
    with open(p) as fh:
        return bool(json.load(fh).get("ok"))


def check_gates(d: dict) -> None:
    kind, fam = d["kind"], d.get("family")
    fresh = (kind in ("enum", "methods", "live") and fam in FRESH_FAMS) or d["uid"] == "select__image"
    if not fresh:
        return
    need = []
    if kind == "enum":
        need = ["g0__text", "g0__harness"] if fam == "f1_text" else ["g0__image"]
    elif kind == "methods":
        need = ["g0__harness"]
    missing = [u for u in need if not gate_ok(u)]
    if missing:
        raise Blocked(f"G0 gate: {', '.join(missing)} not passed")


# =========================================================================== helpers
def need_cuda() -> str:
    import torch
    if not torch.cuda.is_available():
        raise Blocked("this unit runs on the cluster GPU (no CUDA device here)")
    return "cuda"


def ensure_vit() -> None:
    """On the cluster (Y_MANAGE_MODELS=1): ViT at the pinned revision, fetched only if absent, by F's
    fetch.py with its log redirected into Y (nothing is written into F's results)."""
    if os.environ.get("Y_MANAGE_MODELS") != "1":
        return
    fx = Y.load_f("fetch", "slurm")
    fx.LOG = os.path.join(Y.UNITS, "gpu", "fetch_log.jsonl")
    fx.ensure("vit_b32_384")


# smoke inputs (synthetic; registered only by smoke_y.py, never in an experiment run)
SMOKE_INPUTS: dict = {}


def build_game(fam: str, g: int, device: str | None = None):
    """The game of one Y instance through F's builders (live library). ``use_live`` re-imports the library,
    so when it has to (another copy is loaded) F's cached model adapters, built against the previous
    import, are dropped first. In an experiment run every unit is its own process."""
    sc = sys.modules.get("shapcub")
    if sc is None or not os.path.abspath(sc.__file__).startswith(os.path.join(F.LIVE, "shapcub") + os.sep):
        FR._free_models()
        F.use_live()
    G1 = sys.modules["f1_games"]
    if (fam, g) in SMOKE_INPUTS:
        return SMOKE_INPUTS[(fam, g)](device)
    if fam == "f1_text":
        return G1.text_game(Y.text_instance(g), g, device=device or "cpu")
    if fam == "f1_image":
        try:
            p = Y.image_instance(g)
        except (FileNotFoundError, KeyError) as e:
            raise Blocked(f"photograph of instance {g} not available: {e}")
        return G1.image_game(G1.load_imagenette(p), g, device=device)
    raise KeyError(fam)


def gpu_peak() -> dict:
    return FR.gpu_peak()


def frozen_digest() -> str | None:
    try:
        with open(Y.FROZEN) as fh:
            return json.load(fh)["digest"]
    except (OSError, ValueError, KeyError):
        return None


# =========================================================================== unit bodies
def unit_g0refs(d: dict, root: str) -> None:
    """Reference values of F's stored tables for G0 (anchor coalitions and 64 seeded interior ones) and a
    byte copy of F's image list (positions 1-3), so that the cluster job needs nothing from F's results."""
    import numpy as np
    EN = sys.modules["enumeration"]
    arrays = {}
    for fam, g in [("f1_text", x) for x in Y.G0_TEXT_GAMES] + [("f1_image", Y.G0_IMAGE_GAME)]:
        t, rec = EN.assemble(fam, g, F.UNITS, F.TOL_ANCHOR_FP32)
        if t is None:
            raise RuntimeError(f"F's table {fam} g{g} does not assemble: {rec.get('status')}")
        c0 = EN.load_chunk(F.enum_path(fam, g, 0, F.UNITS))
        m = F.seeded_masks(Y.G0_SEED, g, F.FAMILIES[fam]["n"], Y.G0_N, interior=True)
        key = f"{fam}__g{g:02d}"
        arrays[f"{key}__anchor_masks"] = c0["anchor_masks"]
        arrays[f"{key}__anchor_values"] = c0["anchor_values"]
        arrays[f"{key}__masks"] = m
        arrays[f"{key}__values"] = t[m]
    meta = dict(source="F_media/results/units/enum (stored tables)", seed=Y.G0_SEED, n_masks=Y.G0_N,
                written=F.now_iso())
    F.write_npz_atomic(result_path(d["uid"]), meta=np.array(json.dumps(meta)), **arrays)
    dst = os.path.join(Y.INPUTS, "f1_image_instances.csv")
    shutil.copyfile(Y.F_IMAGE_CSV, dst + ".tmp")
    os.replace(dst + ".tmp", dst)
    if Y.sha256_file(dst) != Y.sha256_file(Y.F_IMAGE_CSV):
        raise RuntimeError("copy of F's image list differs")


def _refs() -> dict:
    import numpy as np
    if not os.path.exists(Y.G0_REFS):
        raise Blocked(f"{Y.rel(Y.G0_REFS)} missing (run unit g0refs on the laptop and sync it)")
    with np.load(Y.G0_REFS) as z:
        return {k: z[k] for k in z.files}


def _g0_compare(gd, key: str, refs: dict) -> dict:
    import numpy as np
    EN = sys.modules["enumeration"]
    am, av = gd.anchor()
    out = dict(game=key)
    same = np.array_equal(am, refs[f"{key}__anchor_masks"])
    out["anchor_masks_equal"] = bool(same)
    out["anchor_max_abs"] = float(np.max(np.abs(av - refs[f"{key}__anchor_values"]))) if same else float("inf")
    m = refs[f"{key}__masks"]
    t0 = time.perf_counter()
    v = EN.score_masks(gd.score, m, gd.n)
    out["seconds_per_coalition"] = (time.perf_counter() - t0) / len(m)
    out["interior_max_abs"] = float(np.max(np.abs(v - refs[f"{key}__values"])))
    out["target"] = gd.meta.get("target")
    out["ok"] = bool(same and out["anchor_max_abs"] <= F.TOL_ANCHOR_FP32 and out["interior_max_abs"] <= F.TOL_ANCHOR_FP32)
    return out


def unit_g0_text(d: dict, root: str) -> None:
    G1 = sys.modules["f1_games"]
    refs = _refs()
    F.use_live()
    games = []
    for g in Y.G0_TEXT_GAMES:
        gd = G1.text_game(G1.text_instance(g), g, device="cpu")       # F's sentence list (read only)
        games.append(_g0_compare(gd, f"f1_text__g{g:02d}", refs))
    out = dict(games=games, ok=all(x["ok"] for x in games), tolerance=F.TOL_ANCHOR_FP32, live_hash=F.live_hash(),
               versions=F.versions(), written=F.now_iso())
    F.write_json_atomic(result_path(d["uid"]), out)
    if not out["ok"]:
        raise RuntimeError(f"G0 text failed: {games}")


def unit_g0_image(d: dict, root: str) -> None:
    import pandas as pd
    G1 = sys.modules["f1_games"]
    device = need_cuda()
    refs = _refs()
    if not os.path.exists(Y.POSITIONS_CSV):
        raise Blocked("selection not done (select__image)")
    ref = pd.read_csv(os.path.join(Y.INPUTS, "f1_image_instances.csv"))
    r0 = ref[ref.instance == Y.G0_IMAGE_GAME].iloc[0]
    path = os.path.join(Y.IMAGE_DIR, str(r0.relpath))
    if not os.path.exists(path) or Y.sha256_file(path) != r0.sha256:
        raise Blocked(f"F's photograph {r0.relpath} missing or changed")
    ensure_vit()
    F.use_live()
    gd = G1.image_game(G1.load_imagenette(path), Y.G0_IMAGE_GAME, device=device)
    res = _g0_compare(gd, f"f1_image__g{Y.G0_IMAGE_GAME:02d}", refs)
    out = dict(games=[res], ok=res["ok"], tolerance=F.TOL_ANCHOR_FP32, live_hash=F.live_hash(), versions=F.versions(),
               written=F.now_iso(), **gpu_peak())
    F.write_json_atomic(result_path(d["uid"]), out)
    if not out["ok"]:
        raise RuntimeError(f"G0 image failed: {res}")


def unit_g0_harness(d: dict, root: str) -> None:
    """F's methods payload, run again on F's stored tables, against F's stored methods rows."""
    import numpy as np
    out = dict(games=[], written=F.now_iso())
    for fam in ("f1_text", "f1_image"):
        t, rec = FR.table_for(fam, 0, F.UNITS)
        f = F.FAMILIES[fam]
        new = FR.methods_payload(t, f["n"], fam, 0, f["dataset"], f["model"], rec["sec_per_coalition"], rec)
        with open(os.path.join(F.UNITS, "methods", f"{F.game_stem(fam, 0)}.json")) as fh:
            old = json.load(fh)
        key = lambda r: (r["method"], int(r["budget"]), int(r["seed"]), str(r["budget_tag"]))  # noqa: E731
        a, b = {key(r): r for r in new["rows"]}, {key(r): r for r in old["rows"]}
        bad = []
        for k in b:
            if k not in a:
                bad.append(f"{k} missing")
                continue
            ra, rb = a[k], b[k]
            if str(ra["status"]).split(":")[0] != str(rb["status"]).split(":")[0]:
                bad.append(f"{k} status {ra['status']} vs {rb['status']}")
                continue
            if int(ra["n_distinct"] or 0) != int(rb["n_distinct"] or 0):
                bad.append(f"{k} n_distinct")
                continue
            x, y = ra["nmse"], rb["nmse"]
            if x is not None and y is not None and np.isfinite(y):
                if abs(x - y) > F.TOL_V1 * max(abs(y), 1e-300) and not (x < 1e-16 and y < 1e-16):
                    bad.append(f"{k} nmse {x} vs {y}")
        out["games"].append(dict(family=fam, rows_new=len(a), rows_stored=len(b), mismatches=bad[:20],
                                 n_mismatches=len(bad), seconds=new["seconds"]))
    out["ok"] = all(g["n_mismatches"] == 0 and g["rows_new"] == g["rows_stored"] for g in out["games"])
    F.write_json_atomic(result_path(d["uid"]), out)
    if not out["ok"]:
        raise RuntimeError(f"G0 harness failed: {out['games']}")


def unit_select(d: dict, root: str) -> None:
    import select_y as SY
    if d["uid"] == "select__text":
        SY.select_text()
        return
    rc = SY.main(["image", "--fetch"])
    if rc:
        raise RuntimeError(f"image selection stopped (exit {rc}); see {Y.rel(Y.ARCHIVE_JSON)}")


def unit_enum(d: dict, root: str) -> None:
    EN = sys.modules["enumeration"]
    fam = d["family"]
    device = None
    if fam in ("f1_image", "ysmoke_image") and (fam, d["game"]) not in SMOKE_INPUTS:
        device = need_cuda()
        ensure_vit()
    gd = build_game(fam, d["game"], device=device)
    extra = dict(gpu_peak(), set="smoke" if fam not in FRESH_FAMS else "fresh", y_frozen_digest=frozen_digest())
    meta = EN.run_chunk(gd, d["chunk"], result_path(d["uid"], root), extra_meta=extra)
    print(f"{d['uid']}: {meta['seconds']:.1f} s, {meta['sec_per_coalition'] * 1e3:.3f} ms/coalition", flush=True)


def direct_shifted(payload: dict) -> dict:
    """Shifted nmse of every estimate stored at the hybrid's budget, computed directly from the estimate
    (item R's ``error_record``), next to the identity used by the analysis."""
    import numpy as np
    if Y.RSHIFT not in sys.path:
        sys.path.insert(0, Y.RSHIFT)
    import r_lib as R
    gi = payload["ginfo"]
    n = int(gi["n"])
    phi = np.array([gi[f"phi_{i}"] for i in range(n)], float)
    v0, vN = float(gi["v_empty"]), float(gi["v_grand"])
    out = {"hybrid": R.error_record(np.asarray(payload["hybrid_raw"], float), phi, v0, vN)}
    for k, e in payload["baseline_estimates_at_hybrid_budget"].items():
        if isinstance(e, list):
            out[k] = R.error_record(np.asarray(e, float), phi, v0, vN)
    return {k: {c: v[c] for c in ("nmse", "nmse_sh", "gap", "sq_err", "sq_err_sh")} for k, v in out.items()}


def unit_methods(d: dict, root: str) -> None:
    fam, g = d["family"], d["game"]
    t, rec = FR.table_for(fam, g, root)
    f = F.FAMILIES[fam]
    out = FR.methods_payload(t, f["n"], fam, g, f["dataset"], f["model"], rec["sec_per_coalition"], rec)
    label = "fresh" if fam in FRESH_FAMS else "smoke"
    for r in out["rows"]:
        r["set"] = label
    out["direct_shifted"] = direct_shifted(out)
    out["y_frozen_digest"] = frozen_digest()
    F.write_json_atomic(result_path(d["uid"], root), out)


def unit_live(d: dict, root: str) -> None:
    fam, g = d["family"], d["game"]
    t, _ = FR.table_for(fam, g, root)
    out = FR.live_payload(t, F.FAMILIES[fam]["n"], g)
    out["y_frozen_digest"] = frozen_digest()
    F.write_json_atomic(result_path(d["uid"], root), out)


BODIES = {"g0refs": unit_g0refs, "g0__text": unit_g0_text, "g0__harness": unit_g0_harness,
          "g0__image": unit_g0_image, "select__text": unit_select, "select__image": unit_select}
KIND_BODIES = dict(enum=unit_enum, methods=unit_methods, live=unit_live)


def run_unit(uid: str, root: str = Y.UNITS, force: bool = False) -> int:
    d = parse(uid)
    out = result_path(uid, root)
    if os.path.exists(out) and not force:
        print(f"{uid}: result exists, skipped")
        return 0
    t0 = time.time()
    try:
        check_gates(d)
        (BODIES.get(uid) or KIND_BODIES[d["kind"]])(d, root)
    except Blocked as b:
        print(f"{uid}: BLOCKED: {b}", flush=True)
        return BLOCKED
    except Exception as e:  # noqa: BLE001
        tb = traceback.format_exc()
        F.write_json_atomic(out + ".FAILED.json", dict(unit=uid, error=f"{type(e).__name__}: {e}"[:2000],
                                                      traceback=tb[-4000:], written=F.now_iso()))
        print(tb, file=sys.stderr, flush=True)
        return 1
    print(f"{uid}: done in {time.time() - t0:.1f} s", flush=True)
    return 0


# =========================================================================== CLI
def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--list", action="store_true")
    g.add_argument("--manifest", action="store_true")
    g.add_argument("--dry-run", action="store_true", help="what would run next, the gates and the time; runs nothing")
    g.add_argument("--unit")
    g.add_argument("--smoke", action="store_true")
    ap.add_argument("--where", choices=["laptop", "cluster"], default=None)
    a = ap.parse_args(argv)
    if a.unit or a.smoke:
        F.ensure_dyld()
    if a.list or a.manifest or a.dry_run:
        units = [u for u in all_units() if not a.where or u["where"] == a.where]
        todo = []
        for u in units:
            done = os.path.exists(os.path.join(F.ROOT, u["result"]))
            if a.list:
                print(f"{u['unit']}\t{u['where']}\t{u['est_seconds']}\t{'done' if done else ''}")
            elif a.manifest:
                print(json.dumps(u))
            elif not done:
                todo.append(u)
        if a.dry_run:
            for gname in ("g0__text", "g0__harness", "g0__image"):
                print(f"{gname}: {'passed' if gate_ok(gname) else 'not passed'}")
            by = {}
            for u in todo:
                by.setdefault((u["where"], u["unit"].split("__")[0] + ("__" + u["unit"].split("__")[1]
                                                                         if "__" in u["unit"] else "")), []).append(u)
            for (w, k), us in sorted(by.items()):
                print(f"{w:8s} {k:22s} {len(us):4d} units, {sum(x['est_seconds'] for x in us) / 3600:.2f} h "
                      f"(first: {us[0]['unit']})")
            print(f"{len(todo)} of {len(units)} units to run; nothing was run")
        return 0
    if a.smoke:
        import smoke_y
        return smoke_y.main()
    return run_unit(a.unit)


if __name__ == "__main__":
    raise SystemExit(main())
