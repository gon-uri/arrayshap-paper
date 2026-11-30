import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

ITEM = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REV = os.path.dirname(ITEM)
for p in (REV, ITEM):
    if p not in sys.path:
        sys.path.insert(0, p)

import shared._paths  # noqa: E402,F401  (experiments/ and the frozen library on sys.path)
