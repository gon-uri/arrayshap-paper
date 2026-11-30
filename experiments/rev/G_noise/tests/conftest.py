"""Paths for the tests of item G (relative to this file).  Run from the project root:

    env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        DYLD_LIBRARY_PATH=.venv/lib/python3.12/site-packages/sklearn/.dylibs \
        .venv/bin/python -m pytest -q -p no:cacheprovider experiments/rev/G_noise/tests/
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
G = os.path.dirname(HERE)
REV = os.path.dirname(G)
for p in (REV, G):
    if p not in sys.path:
        sys.path.insert(0, p)
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
from shared import _paths  # noqa: E402,F401
