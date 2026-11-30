#!/usr/bin/env python
"""Item Y: the fresh instance lists, by item F's own selection rules.

    python experiments/rev/Y_fresh_media/select_y.py text             # laptop, tokenizer only (no forward pass)
    python experiments/rev/Y_fresh_media/select_y.py image --fetch     # cluster job: download, check, extract, delete

Both call item F's functions (``select_f1.select_text``, ``select_f1.select_image``) with explicit output
paths under ``Y_fresh_media/``; ``select_f1.main`` is never called (its defaults write into F's results).

Text: F's walk with 30 per label. Its ranks 1-15 must reproduce F's list (rows, labels, sentences); ranks
16-30 are Y's sentences and must reproduce (rows, labels, ranks, hashes), or
nothing is written. Instance = 30 + position among the 30 fresh sentences in walk order.

Image: the archive's sha256 is checked. Positions 1-3 of every class folder are read in memory and must
equal F's 30 files (names and sha256) before anything is extracted; if they do not, nothing is extracted
and the selection stops (exit 2). If the archive's sha256 differs from F's but positions 1-3 match, the
new hash is recorded as a deviation and the selection proceeds. Positions 1-9 are
extracted (1-3 for the reproduction check G0, 4-9 are Y's photographs); the archive is deleted. The 60
fresh names and hashes are written to ``results/y_image_instances.csv`` and as one line of
``results/selection/selection_log.txt`` (flushed to disk) before any model call on them.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
import tarfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import y_common as Y  # noqa: E402

F = Y.F
STOP = 2


# =========================================================================== text
def select_text(parquet: str | None = None, out_dir: str | None = None, f_csv: str = Y.F_TEXT_CSV,
                expected=None) -> str:
    import pandas as pd
    S = Y.load_f("select_f1")
    out_dir = out_dir or Y.RESULTS
    walk_csv = os.path.join(out_dir, "selection", "text_walk_30_per_label.csv")
    out_csv = os.path.join(out_dir, os.path.basename(Y.TEXT_CSV))
    expected = Y.FRESH_TEXT if expected is None else expected
    S.select_text(parquet=parquet, out=walk_csv, per_label=30)
    w = pd.read_csv(walk_csv).sort_values("instance").reset_index(drop=True)   # walk order
    w["rank_in_label"] = w.groupby("label").cumcount() + 1
    first = w[w.rank_in_label <= 15]
    fresh = w[w.rank_in_label > 15].reset_index(drop=True)
    fd = pd.read_csv(f_csv).sort_values("instance")
    if not (list(first.row) == list(fd.row) and list(first.label) == list(fd.label)
            and list(first.sentence) == list(fd.sentence)):
        raise SystemExit("STOP: ranks 1-15 of the walk do not reproduce item F's 30 sentences")
    fresh["instance"] = [30 + k for k in range(len(fresh))]
    fresh["sha12"] = [Y.sha12(s) for s in fresh.sentence]
    got = [(int(r.instance), int(r.row), int(r.label), int(r.rank_in_label), r.sha12) for r in fresh.itertuples()]
    if got != [tuple(x) for x in expected]:
        bad = [(a, b) for a, b in zip(got, expected) if tuple(a) != tuple(b)]
        raise SystemExit(f"STOP: the fresh sentences differ from the fixed list ({len(bad)} rows; first {bad[:2]})")
    if len(set(fresh.sentence)) != len(fresh) or set(fresh.sentence) & set(fd.sentence):
        raise SystemExit("STOP: duplicate sentence (within the fresh set or with item F's)")
    F.write_csv_atomic(out_csv, fresh[["instance", "row", "label", "rank_in_label", "sha12", "sentence"]])
    print(f"y_text: 30 fresh sentences match the fixed list -> {Y.rel(out_csv)} (sentences not printed)")
    return out_csv


# =========================================================================== image
def _val_members(tf: tarfile.TarFile) -> dict:
    """{class folder: members sorted by file name}, exactly as ``select_f1.select_image`` groups them."""
    by_class: dict[str, list] = {}
    for m in tf.getmembers():
        if not m.isfile():
            continue
        parts = m.name.split("/")
        if len(parts) == 4 and parts[1] == "val" and parts[3].lower().endswith((".jpeg", ".jpg", ".png")):
            by_class.setdefault(parts[2], []).append(m)
    return {c: sorted(v, key=lambda m: m.name.split("/")[3]) for c, v in by_class.items()}


def check_first_three(tgz: str, ref_csv: str = Y.REF_IMAGE_CSV) -> tuple[bool, list[str]]:
    """Positions 1-3 of every class (read in memory, nothing written) against F's 30 names and hashes."""
    import pandas as pd
    ref = pd.read_csv(ref_csv).sort_values("instance")
    problems = []
    with tarfile.open(tgz, "r:gz") as tf:
        by = _val_members(tf)
        classes = sorted(by)
        if len(classes) != Y.N_CLASSES:
            return False, [f"{len(classes)} class folders, expected {Y.N_CLASSES}"]
        for ci, c in enumerate(classes):
            for fi, m in enumerate(by[c][:3]):
                r = ref[ref.instance == 3 * ci + fi]
                if len(r) != 1:
                    problems.append(f"F instance {3 * ci + fi} missing in the reference list")
                    continue
                r = r.iloc[0]
                h = hashlib.sha256(tf.extractfile(m).read()).hexdigest()
                if (c, m.name.split("/")[3], h) != (r.class_folder, r.file, r.sha256):
                    problems.append(f"class {c} position {fi + 1}: {m.name.split('/')[3]} {h[:12]} != "
                                    f"{r.file} {str(r.sha256)[:12]}")
    return not problems, problems


def select_image(tgz: str, ref_csv: str = Y.REF_IMAGE_CSV, out_dir: str = Y.IMAGE_DIR,
                 positions_csv: str = Y.POSITIONS_CSV, image_csv: str = Y.IMAGE_CSV,
                 archive_json: str = Y.ARCHIVE_JSON, log: str = Y.SELECTION_LOG,
                 expected_sha: str = Y.ARCHIVE_SHA256) -> int:
    import pandas as pd
    S = Y.load_f("select_f1")
    sha, size = Y.sha256_file(tgz), os.path.getsize(tgz)
    deviation = sha != expected_sha
    ok, problems = check_first_three(tgz, ref_csv)
    rec = dict(url=F.IMAGENETTE_URL, bytes=size, sha256=sha, expected_sha256=expected_sha,
               archive_matches=not deviation, first_three_match=ok, problems=problems[:30], checked=F.now_iso())
    if not ok:
        rec["status"] = "stopped: positions 1-3 differ from item F's photographs; nothing extracted"
        F.write_json_atomic(archive_json, rec)
        Y.log_line(log, f"STOP archive sha256 {sha}: positions 1-3 differ from F ({len(problems)} problems)")
        print(rec["status"], problems[:5], flush=True)
        return STOP
    if deviation:
        rec["deviation"] = ("archive sha256 differs from item F's; positions 1-3 match F's 30 files, so the "
                            "selection proceeds; reported as a deviation")
    per_class = IMAGE_LAST = Y.IMAGE_POSITIONS[-1]
    S.select_image(tgz, out_dir=out_dir, out_csv=positions_csv, per_class=per_class)
    p = pd.read_csv(positions_csv)
    p["class_pos"] = p.instance // IMAGE_LAST
    p["position"] = p.instance % IMAGE_LAST + 1
    p = p.rename(columns={"instance": "position_index"})
    ref = pd.read_csv(ref_csv).sort_values("instance")
    first = p[p.position <= 3].sort_values(["class_pos", "position"])
    if list(first.sha256) != list(ref.sha256) or list(first.file) != list(ref.file):
        raise SystemExit("STOP: extracted positions 1-3 differ from item F's (after the in-memory check passed)")
    fresh = p[p.position >= Y.IMAGE_FIRST_POS].copy()
    fresh["instance"] = [Y.image_instance_number(int(c), int(k)) for c, k in zip(fresh.class_pos, fresh.position)]
    fresh = fresh.sort_values("instance")[["instance", "class_pos", "class_folder", "position", "file", "relpath",
                                            "bytes", "sha256", "files_in_class"]]
    if list(fresh.instance) != Y.IMAGE_INSTANCES or len(set(fresh.sha256)) != len(fresh):
        raise SystemExit("STOP: fresh photographs incomplete or duplicated")
    F.write_csv_atomic(image_csv, fresh)
    rec["status"] = "ok"
    rec["fresh_csv"] = Y.rel(image_csv)
    rec["fresh_csv_sha256"] = Y.sha256_file(image_csv)
    F.write_json_atomic(archive_json, rec)
    line = "; ".join(f"{int(r.instance)}:{r.relpath}:{r.sha256}" for r in fresh.itertuples())
    Y.log_line(log, f"SELECTION y_image archive {sha} (deviation={deviation}) csv_sha256 {rec['fresh_csv_sha256']} | {line}")
    print(f"SELECTION y_image: {len(fresh)} fresh photographs fixed before any model call; csv sha256 "
          f"{rec['fresh_csv_sha256']}", flush=True)
    print(f"SELECTION y_image hashes | {line}", flush=True)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["text", "image"])
    ap.add_argument("--fetch", action="store_true", help="image: download the archive into Y/data, delete it after")
    ap.add_argument("--tgz", default=None)
    a = ap.parse_args(argv)
    if a.kind == "text":
        select_text()
        return 0
    if os.path.exists(Y.IMAGE_CSV):
        print(f"{Y.rel(Y.IMAGE_CSV)} exists: selection already done, nothing changed")
        return 0
    tgz = a.tgz or os.path.join(Y.DATA, "imagenette2-320.tgz")
    if a.fetch:
        tgz = Y.load_f("select_f1").fetch_imagenette(Y.DATA)
    try:
        return select_image(tgz)
    finally:
        if a.fetch and os.path.exists(tgz):
            os.remove(tgz)


if __name__ == "__main__":
    raise SystemExit(main())
