import os
import sys

REV = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REV not in sys.path:
    sys.path.insert(0, REV)

import shared._paths  # noqa: E402,F401  (experiments/ and the frozen library on sys.path)
