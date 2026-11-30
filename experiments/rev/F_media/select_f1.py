#!/usr/bin/env python
"""F1 instance lists, by fixed rules.

    python select_f1.py text                     # laptop: data/imdb/plain_text/test-00000-of-00001.parquet
    python select_f1.py image --fetch            # cluster env job: download Imagenette-320, keep the 30 images

Text rule: replace "<br />" by a space; the review's first sentence (``language.units(review,
unit="sentence")``); kept if ``language.units(sentence, unit="word", tokenizer=tok)`` has exactly 14 units
and the tokenized sentence (special tokens included) has at most 64 tokens. Walk the test split in the
order of ``default_rng([20261110, crc32(b"imdb")]).permutation(25000)``; the first 15 qualifying
sentences with label 0 and the first 15 with label 1; instance k = the k-th accepted in walk order.
If one label has fewer than 15, the rest come from the other label in walk order.

Image rule: the validation folder of imagenette2-320; for each of the 10 class folders in sorted order
the first 3 files in sorted file-name order; instance = 3 * class position + file position. Only these
30 files are extracted (read from the archive by name, written under our own names); the archive is
deleted afterwards. The sha256 of every kept file is recorded.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fcommon as F  # noqa: E402

N_WORDS = 14
MAX_TOKENS = 64
PER_LABEL = 15


def select_text(parquet: str | None = None, out: str | None = None, per_label: int = PER_LABEL) -> str:
    import numpy as np
    import pandas as pd
    F.use_live()
    from shapcub import language

    from f1_games import load_text_model
    parquet = parquet or os.path.join(F.DATA, "imdb", F.IMDB[2])
    out = out or os.path.join(F.RESULTS, "f1_text_instances.csv")
    d = pd.read_parquet(parquet)
    if len(d) != 25000:
        raise ValueError(f"the IMDb test split has {len(d)} rows, expected 25000")
    tok, _, _ = load_text_model("cpu")
    order = np.random.default_rng([20261110, zlib.crc32(b"imdb")]).permutation(25000)
    acc = {0: [], 1: []}
    rows = []
    spare = []                                  # qualifying sentences beyond 15 of a label (fallback rule)
    for row in order:
        review = str(d.text.iloc[row]).replace("<br />", " ")
        label = int(d.label.iloc[row])
        try:
            su = language.units(review, unit="sentence")
            if su.n < 1:
                continue
            a, b = (int(x) for x in su.spans[0])
            sentence = review[a:b]
            wu = language.units(sentence, unit="word", tokenizer=tok)
        except Exception:  # noqa: BLE001  (a review the splitter cannot handle does not qualify)
            continue
        if wu.n != N_WORDS or len(tok(sentence)["input_ids"]) > MAX_TOKENS:
            continue
        if len(acc[label]) < per_label:
            acc[label].append(row)
            rows.append(dict(row=int(row), label=label, sentence=sentence))
        else:
            spare.append(dict(row=int(row), label=label, sentence=sentence))
        if all(len(v) >= per_label for v in acc.values()):
            break
    fallback = 2 * per_label - len(rows)
    for s in spare[:max(0, fallback)]:
        rows.append(s)
    rows = sorted(rows, key=lambda r: list(order).index(r["row"]))
    for k, r in enumerate(rows):
        r["instance"] = k
    df = pd.DataFrame(rows)[["instance", "row", "label", "sentence"]]
    df.attrs["fallback_used"] = fallback
    F.write_csv_atomic(out, df)
    print(f"{len(df)} instances -> {out} (labels: {df.label.value_counts().to_dict()}; fallback {max(0, fallback)})")
    return out


def select_image(tgz: str, out_dir: str | None = None, out_csv: str | None = None, per_class: int = 3) -> str:
    import tarfile

    import pandas as pd
    out_dir = out_dir or os.path.join(F.DATA, "imagenette")
    out_csv = out_csv or os.path.join(F.RESULTS, "f1_image_instances.csv")
    with tarfile.open(tgz, "r:gz") as tf:
        members = [m for m in tf.getmembers() if m.isfile()]
        by_class: dict[str, list] = {}
        for m in members:
            parts = m.name.split("/")
            if len(parts) == 4 and parts[1] == "val" and parts[3].lower().endswith((".jpeg", ".jpg", ".png")):
                by_class.setdefault(parts[2], []).append(m)
        classes = sorted(by_class)
        if len(classes) != 10:
            raise ValueError(f"{len(classes)} class folders in the validation set, expected 10")
        rows = []
        for ci, c in enumerate(classes):
            files = sorted(by_class[c], key=lambda m: m.name.split("/")[3])
            for fi, m in enumerate(files[:per_class]):
                fname = m.name.split("/")[3]
                if not all(ch.isalnum() or ch in "._-" for ch in fname) or not all(ch.isalnum() for ch in c):
                    raise ValueError(f"unexpected file name {m.name!r}")
                rel = f"{c}/{fname}"
                dest = os.path.join(out_dir, c, fname)
                os.makedirs(os.path.dirname(dest), exist_ok=True)
                data = tf.extractfile(m).read()
                with open(dest + ".tmp", "wb") as fh:
                    fh.write(data)
                os.replace(dest + ".tmp", dest)
                rows.append(dict(instance=ci * per_class + fi, class_folder=c, file=fname, relpath=rel,
                                 bytes=len(data), sha256=hashlib.sha256(data).hexdigest(),
                                 files_in_class=len(files)))
    df = pd.DataFrame(rows)
    F.write_csv_atomic(out_csv, df)
    print(f"{len(df)} images -> {out_dir}; list -> {out_csv}")
    return out_csv


def fetch_imagenette(dest_dir: str) -> str:
    import urllib.request
    os.makedirs(dest_dir, exist_ok=True)
    path = os.path.join(dest_dir, "imagenette2-320.tgz")
    req = urllib.request.Request(F.IMAGENETTE_URL, headers={"User-Agent": "generic-client"})
    with urllib.request.urlopen(req, timeout=600) as r, open(path + ".part", "wb") as fh:
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            fh.write(b)
    os.replace(path + ".part", path)
    return path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["text", "image"])
    ap.add_argument("--fetch", action="store_true", help="image: download the archive first, delete it after")
    ap.add_argument("--tgz", default=None)
    a = ap.parse_args(argv)
    if a.kind == "text":
        select_text()
        return 0
    tgz = a.tgz or os.path.join(F.DATA, "imagenette2-320.tgz")
    if a.fetch:
        tgz = fetch_imagenette(F.DATA)
    h = hashlib.sha256()
    with open(tgz, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    print(f"archive {os.path.basename(tgz)}: {os.path.getsize(tgz)} bytes, sha256 {h.hexdigest()}")
    F.write_json_atomic(os.path.join(F.RESULTS, "imagenette_archive.json"),
                        dict(url=F.IMAGENETTE_URL, bytes=os.path.getsize(tgz), sha256=h.hexdigest(), fetched=F.now_iso()))
    select_image(tgz)
    if a.fetch:
        os.remove(tgz)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
