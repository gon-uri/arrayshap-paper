import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ITEM = os.path.dirname(HERE)
REV = os.path.dirname(ITEM)
for p in (REV, ITEM):
    if p not in sys.path:
        sys.path.insert(0, p)
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")

from shared import _paths  # noqa: E402,F401  (frozen shapcub and the harness on sys.path)
