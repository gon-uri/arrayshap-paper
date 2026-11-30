#!/usr/bin/env python
"""Compare the versions installed on the cluster with the laptop's .venv.

    python compare_versions.py laptop_versions.json cluster_freeze.txt

Prints one line per package of the lock and exits 1 if a locked package differs or is missing,
or if the interpreter versions differ.  ``xgboost-cpu`` on the cluster is compared with
``xgboost`` on the laptop (same module, CPU-only wheel).
"""
from __future__ import annotations

import json
import platform
import re
import sys

ALIASES = {"xgboost-cpu": "xgboost"}


def norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def read_freeze(path: str) -> dict[str, str]:
    out = {}
    for line in open(path):
        line = line.strip()
        if "==" in line and not line.startswith("#"):
            k, v = line.split("==", 1)
            out[ALIASES.get(norm(k), norm(k))] = v.strip()
    return out


def compare(laptop: dict[str, str], cluster: dict[str, str]) -> list[tuple[str, str, str, str]]:
    rows = []
    for k in sorted(set(laptop) | set(cluster)):
        a, b = laptop.get(k, "-"), cluster.get(k, "-")
        rows.append((k, a, b, "same" if a == b else "DIFFERENT"))
    return rows


def main(argv: list[str]) -> int:
    lap = json.load(open(argv[1]))
    clu = read_freeze(argv[2])
    rows = compare({norm(k): v for k, v in lap["packages"].items()}, clu)
    bad = [r for r in rows if r[3] != "same"]
    py_ok = lap["python"] == platform.python_version()
    print(f"python: laptop {lap['python']}  cluster {platform.python_version()}  {'same' if py_ok else 'DIFFERENT'}")
    for k, a, b, s in rows:
        print(f"{k:22s} laptop {a:14s} cluster {b:14s} {s}")
    print(f"{len(rows) - len(bad)} of {len(rows)} packages identical; differences: {[r[0] for r in bad] or 'none'}")
    return 0 if (not bad and py_ok) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
