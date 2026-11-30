import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ITEM = os.path.dirname(HERE)
sys.path.insert(0, ITEM)
import c_lib  # noqa: E402,F401  (puts rev/, experiments/ and the frozen library on sys.path)
