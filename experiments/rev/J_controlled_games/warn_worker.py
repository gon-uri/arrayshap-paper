"""Item J: the CURRENT library's warning checks, in a separate process.

Started by ``methods.WarnClient`` as ``python -I warn_worker.py`` (isolated: no PYTHONPATH, so the
frozen copy in ``experiments/vendor`` can never be imported here).  The project root (current
``shapcub``) and this folder (``games.py``, which imports no shapcub) are put on ``sys.path``.

Protocol: first line written is a hello record (library version, file of the imported package,
content hash of ``shapcub/*.py``); then for every JSON line {"spec": {...}, "seed": s} read from
stdin, one JSON line with ``explain_game(game, n, method="hybrid", seed=s)``'s raw and adjusted
values, verdict status, fired check bits and statistics, ``pair_index`` and
``pair_index_raw["trapezoid"]``.
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import sys
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path[:] = [p for p in sys.path if os.path.basename(p.rstrip(os.sep)) != "vendor"]
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)


def library_hash() -> str:
    h = hashlib.sha256()
    for f in sorted(glob.glob(os.path.join(ROOT, "shapcub", "*.py"))):
        h.update(os.path.basename(f).encode())
        with open(f, "rb") as fh:
            h.update(fh.read())
    return h.hexdigest()


def main() -> int:
    import numpy as np

    import shapcub
    from shapcub import diagnostics as D

    import games as G

    lib_file = os.path.abspath(shapcub.__file__)
    ok_lib = lib_file.startswith(os.path.join(ROOT, "shapcub") + os.sep) and "vendor" not in lib_file
    hello = dict(version=getattr(shapcub, "__version__", ""), file=os.path.relpath(lib_file, ROOT),
                 lib_hash=library_hash(), current_library=bool(ok_lib), bits=dict(D.CHECK_BITS))
    print(json.dumps(hello), flush=True)
    if not ok_lib:
        return 2
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req = json.loads(line)
        sp = req["spec"]
        try:
            game = G.make_game(sp["sweep"], int(sp["n"]), sp["label"], int(sp["rep"]))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                e = shapcub.explain_game(game.values, game.n, method="hybrid", seed=int(req["seed"]))
            d = e.diagnostics
            out = dict(ok=True, game_id=game.gid, raw=np.asarray(e.raw_values, float).tolist(),
                       adjusted=np.asarray(e.values, float).tolist(), status=str(e.verdict.status),
                       fired=int(d["fired"]), bits=dict(D.CHECK_BITS),
                       **{k: float(d[k]) for k in ("gap", "R", "C", "F", "s_end", "floor_G", "floor_R",
                                                    "floor_C", "floor_F")},
                       n_evaluations=int(e.n_evaluations),
                       pair_index=np.asarray(e.pair_index, float).tolist(),
                       pair_trap=np.asarray(e.pair_index_raw["trapezoid"], float).tolist())
        except Exception as ex:  # noqa: BLE001
            out = dict(ok=False, error=f"{type(ex).__name__}: {ex}"[:300])
        print(json.dumps(out), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
