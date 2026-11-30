#!/usr/bin/env python
"""Model files on the cluster: download (safetensors and configuration only, pinned revision, Xet
disabled), test presence, delete (the VLM is deleted before the LM is fetched).

    python fetch.py ensure vit_b32_384 qwen3vl_2b
    python fetch.py delete qwen3vl_2b
    python fetch.py status

HF_HOME must be set by the job script (a folder inside ~/arrayshap-paper/F_media_gpu). Every download and
deletion is appended to results/units/gpu/fetch_log.jsonl (repository, revision, files, bytes, seconds).
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import fcommon as F  # noqa: E402

PATTERNS = ["*.json", "*.safetensors", "*.txt", "*.jinja"]
LOG = os.path.join(F.UNITS, "gpu", "fetch_log.jsonl")


def _env() -> str:
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("HF_XET_CHUNK_CACHE_SIZE_BYTES", "0")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    home = os.environ.get("HF_HOME")
    if not home:
        raise SystemExit("HF_HOME is not set (the job script sets it inside the project folder)")
    return home


def repo_dir(key: str) -> str:
    mid, _ = F.MODEL_IDS[key]
    return os.path.join(_env(), "hub", "models--" + mid.replace("/", "--"))


def present(key: str) -> bool:
    _, rev = F.MODEL_IDS[key]
    snap = os.path.join(repo_dir(key), "snapshots", rev)
    return os.path.isdir(snap) and any(f.endswith((".safetensors", ".safetensors.index.json")) for f in os.listdir(snap))


def _log(rec: dict) -> None:
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    with open(LOG, "a") as fh:
        fh.write(json.dumps(rec) + "\n")


def ensure(key: str) -> None:
    if present(key):
        return
    _env()
    from huggingface_hub import snapshot_download
    mid, rev = F.MODEL_IDS[key]
    t0 = time.time()
    path = snapshot_download(mid, revision=rev, allow_patterns=PATTERNS)
    files = sorted(os.listdir(path))
    size = sum(os.path.getsize(os.path.join(path, f)) for f in files)
    _log(dict(action="download", key=key, repo=mid, revision=rev, files=files, bytes=size,
              seconds=round(time.time() - t0, 1), when=F.now_iso()))
    print(f"downloaded {mid}@{rev[:10]}: {len(files)} files, {size / 1e9:.2f} GB in {time.time() - t0:.0f} s", flush=True)


def delete(key: str) -> None:
    d = repo_dir(key)
    if os.path.isdir(d):
        shutil.rmtree(d)
        _log(dict(action="delete", key=key, repo=F.MODEL_IDS[key][0], when=F.now_iso()))
        print(f"deleted {d}", flush=True)
    xet = os.path.join(_env(), "xet")
    if os.path.isdir(xet):
        shutil.rmtree(xet)


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    cmd, keys = argv[0], argv[1:]
    if cmd == "ensure":
        for k in keys:
            ensure(k)
    elif cmd == "delete":
        for k in keys:
            delete(k)
    elif cmd == "status":
        for k in F.MODEL_IDS:
            print(k, "present" if present(k) else "absent")
    else:
        raise SystemExit(f"unknown command {cmd}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
