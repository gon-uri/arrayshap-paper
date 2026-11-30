"""Put the frozen library and the experiment harness on ``sys.path`` (relative to this file).

``experiments/vendor`` (the frozen shapcub) comes first, then ``experiments`` (``common.py``,
``e2_regime_map.py``, ...).  Nothing in those folders is modified.
"""
from __future__ import annotations

import os
import sys

SHARED = os.path.dirname(os.path.abspath(__file__))
REV = os.path.dirname(SHARED)
EXPERIMENTS = os.path.dirname(REV)
ROOT = os.path.dirname(EXPERIMENTS)
VENDOR = os.path.join(EXPERIMENTS, "vendor")


def setup() -> None:
    for p in (EXPERIMENTS, VENDOR):          # VENDOR ends up first
        if p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)


setup()
