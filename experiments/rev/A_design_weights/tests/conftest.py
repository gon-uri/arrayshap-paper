import os
import sys

ITEM = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ITEM, os.path.dirname(ITEM)):
    if p not in sys.path:
        sys.path.insert(0, p)

import alib  # noqa: E402,F401  (puts experiments/ and the frozen library on sys.path)
