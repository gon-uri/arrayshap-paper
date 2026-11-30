import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
J = os.path.dirname(HERE)
REV = os.path.dirname(J)
for p in (REV, J):
    if p not in sys.path:
        sys.path.insert(0, p)

import shared._paths  # noqa: E402,F401  (experiments/ and the frozen library on sys.path)

SMOKE_REP = 950          # draws outside the experiment (experiment reps are 0..19)
