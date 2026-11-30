import os
import sys

ITEM = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ITEM not in sys.path:
    sys.path.insert(0, ITEM)
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import klib  # noqa: E402,F401  (puts experiments/ and the frozen library on sys.path)
