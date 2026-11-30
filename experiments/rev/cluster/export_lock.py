#!/usr/bin/env python
"""Export the lock file of the cluster environment from the project's .venv.

Run on the laptop from the project root with the project's interpreter:

    .venv/bin/python experiments/rev/cluster/export_lock.py

Writes, next to this file:
* ``requirements.lock``      exact pins of everything the experiments import (numpy, scipy, pandas,
                             scikit-learn, xgboost, lightgbm, shapiq, joblib, shap, pytest) and the
                             closure of their dependencies, as installed in .venv;
* ``laptop_versions.json``   the same versions plus the interpreter version, for the comparison
                             with the cluster (compare_versions.py).

CPU only: ``xgboost`` is replaced by ``xgboost-cpu`` at the same version (the same ``xgboost``
module, without the ``nvidia-nccl-cu13`` dependency that the Linux ``xgboost`` wheel pulls in);
torch and every ``nvidia-*`` package are refused.  The environment is installed with
``uv pip install --no-deps -r requirements.lock`` so nothing outside this list can enter.
"""
from __future__ import annotations

import importlib.metadata as md
import json
import os
import platform
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOTS = ["numpy", "scipy", "pandas", "scikit-learn", "xgboost", "lightgbm", "shapiq", "joblib",
         "threadpoolctl", "shap", "pytest"]
RENAME = {"xgboost": "xgboost-cpu"}
FORBIDDEN = re.compile(r"^(torch|nvidia-.*|triton|cuda-.*)$")


def norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def marker_applies(marker: str) -> bool:
    """Evaluate the environment marker for Linux x86-64, CPython 3.12 (the cluster)."""
    if not marker:
        return True
    try:
        from packaging.markers import Marker

        env = dict(sys_platform="linux", platform_system="Linux", platform_machine="x86_64",
                   os_name="posix", python_version="3.12", python_full_version="3.12.15",
                   implementation_name="cpython", platform_python_implementation="CPython", extra="")
        return Marker(marker).evaluate(env)
    except Exception:  # noqa: BLE001  (be inclusive when a marker cannot be parsed)
        return True


def closure() -> tuple[dict[str, str], list[str]]:
    seen: dict[str, str] = {}
    absent: list[str] = []
    stack = list(ROOTS)
    while stack:
        name = stack.pop()
        key = norm(name)
        if key in seen or key in absent:
            continue
        try:
            dist = md.distribution(name)
        except md.PackageNotFoundError:
            absent.append(key)
            continue
        seen[key] = dist.version
        for req in dist.requires or []:
            spec, _, marker = req.partition(";")
            if "extra" in marker:
                continue
            if not marker_applies(marker.strip()):
                continue
            stack.append(re.split(r"[ <>=!~\[(]", spec.strip())[0])
    return seen, absent


def main() -> int:
    pins, absent = closure()
    bad = [k for k in pins if FORBIDDEN.match(k)]
    lock = {RENAME.get(k, k): v for k, v in pins.items() if not FORBIDDEN.match(k)}
    lines = ["# Exported from the project's .venv by export_lock.py; install with",
             "#   uv pip install --no-deps -r requirements.lock",
             f"# laptop interpreter: CPython {platform.python_version()}; CPU only "
             "(xgboost -> xgboost-cpu, no torch, no nvidia-*)"]
    lines += [f"{k}=={v}" for k, v in sorted(lock.items())]
    with open(os.path.join(HERE, "requirements.lock"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    with open(os.path.join(HERE, "laptop_versions.json"), "w") as fh:
        json.dump(dict(python=platform.python_version(), packages=dict(sorted(pins.items()))), fh, indent=1)
    print(f"{len(lock)} pins written; dropped as GPU/torch: {bad}; required but not installed "
          f"(markers for other platforms or old Pythons): {absent}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
