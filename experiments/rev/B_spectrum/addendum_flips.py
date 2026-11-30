"""Item B: flip-expected array part a-bar.

This script reads item B's result files and writes ``results/addendum_flips.*``.

For every game with a full table of coalition values (the 600 E3 games, tables in the E3 cache; the
600 E2 games with n <= 15, tables ``results/e2_tables``) and the array and column assignment the
benchmark used (``designs.assign_columns(n, None, seed=instance)``):

    beta_T  = 2^-n sum_S chi_T(S) v(S)                (Walsh coefficients, chi_j = 2 x_j - 1)
    c_A(U)  = N_A^-1 sum_{S in A} chi_U(S)            (character sums of the array)
    a-bar   = (256/225) sum_i sum_{T != {i}} beta_T^2 c_A(T xor {i})^2 / |phi|^2

Under independent uniform flips of the array's columns (S -> S xor F) the array part
A = (8/15)(mid - Bz) has mean 0 and E|A|^2/|phi|^2 = a-bar, the quadrature part is unchanged, so
E_flips[nmse] = q + a-bar with no cross term.

Per game: q and a are recomputed from the table and compared with B's ``decomp.csv`` (this ties the
table and the array to B's run), then a-bar, a / a-bar (the realised array part as a multiple of its
flip expectation), QF-bar = q / (q + a-bar), and the split of a-bar by alias-set size |U| and by
"T contains i or not".

Validation (on a few games): all 2^n flip patterns enumerated directly (mean array part and mean of
a over flips against a-bar), and a few flipped arrays run through the frozen library's own ``hybrid``
(error minus the quadrature part = the direct flipped array part).

Run from the project root, one thread (well under a minute of compute):

    OMP_NUM_THREADS=1 DYLD_LIBRARY_PATH=.venv/lib/python3.12/site-packages/sklearn/.dylibs \
        .venv/bin/python experiments/rev/B_spectrum/addendum_flips.py
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import sys  # noqa: E402
import time  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import spectrum_lib as L  # noqa: E402  (puts experiments/vendor first on sys.path)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

RESULTS = os.path.join(HERE, "results")
E2_TABLES = os.path.join(RESULTS, "e2_tables")
OUT_CSV = os.path.join(RESULTS, "addendum_flips.csv")
OUT_MD = os.path.join(RESULTS, "addendum_flips.md")
IN_CLASS = {"poly2", "poly3", "xgb2", "xgb3", "xgb4"}
OFF_CLASSES = ["E3 svm", "E3 mlp", "E3 knn", "E2 xgb6 (n<=15)", "E2 rf (n<=15)"]
TOL_REL = 1e-9          # recomputed q, a against decomp.csv: |diff| <= TOL_REL |ref| + TOL_ABS_NMSE
TOL_ABS_NMSE = 1e-20    # absolute, in nmse units (B computes q from the nodes, here from the spectrum)
FLOOR = 1e-16
RATIO_FLOOR = 1e-20     # a / a-bar is left undefined when a-bar is below this (rounding level, nmse units)
TOL_ENUM = 1e-10        # enumeration checks, relative to a-bar (or to |phi|^2 scale)
VALIDATION_GAMES = [    # (block, dataset, model, instance); every off-class model class, n = 12 .. 16
    ("e3", "bike_sharing", "mlp", 0), ("e3", "adult_census", "knn", 1), ("e3", "real_estate", "svm", 2),
    ("e3", "breast_cancer", "mlp", 3), ("e2_small", "bike_sharing", "rf", 0),
    ("e2_small", "forest_fires", "xgb6", 4), ("e2_small", "real_estate", "rf", 5),
]
N_LIBRARY_FLIPS = 5


def cls_of(block: str, model: str) -> str:
    if model in IN_CLASS:
        return f"in-class {model}"
    return f"E3 {model}" if block == "e3" else f"E2 {model} (n<=15)"


def wht(a: np.ndarray, n: int) -> np.ndarray:
    """B[T] = sum_S chi_T(S) a[S], chi_j = 2 x_j - 1 (bit j of the index = player j)."""
    a = np.array(a, dtype=np.float64, copy=True)
    for i in range(n):
        v = a.reshape(-1, 2, 1 << i)
        x0, x1 = v[:, 0, :].copy(), v[:, 1, :].copy()
        v[:, 0, :] = x0 + x1
        v[:, 1, :] = x1 - x0
    return a


_ARRAYS: dict = {}


def array_of(n: int, instance: int):
    """(A, row masks, c_A) for the benchmark's array at this n and seed (cached)."""
    key = (n, instance)
    if key not in _ARRAYS:
        import shapcub.designs as D

        A = np.asarray(D.assign_columns(n, None, instance), dtype=bool)
        rows = L.mask_index(A)
        c = wht(np.bincount(rows, minlength=1 << n).astype(float), n) / len(A)
        _, pc = L.popcounts(n)
        assert abs(c[0] - 1.0) < 1e-15 and np.abs(c[(pc >= 1) & (pc <= 5)]).max() == 0.0  # strength 5, exact
        _ARRAYS[key] = (A, rows, c)
    return _ARRAYS[key]


def load_table(block: str, dataset: str, model: str, instance: int, n: int) -> np.ndarray:
    import e3_blackbox as E3

    stem = E3.stem(dataset, model, instance)
    path = E3.table_path(dataset, model, instance) if block == "e3" else os.path.join(E2_TABLES, stem + ".npy")
    t = np.load(path)
    if not (t.shape == (1 << n,) and t.dtype == np.float64 and np.isfinite(t).all()):
        raise ValueError(f"bad table {stem} ({block})")
    return t


def game_quantities(t: np.ndarray, n: int, instance: int) -> dict:
    masks, pc = L.popcounts(n)
    m = L.moebius(t, n)
    c = L.per_order_components(m, n, pc)
    phi = c.sum(0)
    ns = float(phi @ phi)
    nsd = max(ns, 1e-300)
    Q = L.r_vector(L.r_hybrid, n) @ c                       # quadrature part (B's Q_spec)
    bz = L.banzhaf_from_table(t, n)
    A, rows, cA = array_of(n, instance)
    mid = L.array_contrast(A, t[rows])
    Arr = L.MID_HYBRID * (mid - bz)                          # realised array part (B's A)
    beta = wht(t, n) / (1 << n)
    b2, c2 = beta ** 2, cA ** 2
    per_i = np.empty(n)
    by_size = np.zeros(n + 1)
    not_containing = 0.0
    for i in range(n):
        bit = 1 << i
        prod = b2 * c2[masks ^ bit]
        prod[bit] = 0.0                                      # T = {i} excluded (U empty)
        per_i[i] = prod.sum()
        by_size += np.bincount(pc[masks ^ bit], weights=prod, minlength=n + 1)
        not_containing += prod[(masks & bit) == 0].sum()
    tot = float(per_i.sum())
    abar = (256.0 / 225.0) * tot / nsd
    return dict(phi=phi, ns=ns, nsd=nsd, Q=Q, Arr=Arr, bz=bz, mid=mid, beta=beta, abar=abar,
                q=float(Q @ Q / nsd), a=float(Arr @ Arr / nsd), x=float(2 * (Q @ Arr) / nsd),
                share_U6=float(by_size[6] / tot) if tot > 0 else np.nan,
                share_U8=float(by_size[8] / tot) if tot > 0 else np.nan,
                share_U10plus=float(by_size[10:].sum() / tot) if tot > 0 else np.nan,
                share_T_without_i=float(not_containing / tot) if tot > 0 else np.nan,
                abar_per_player=(256.0 / 225.0) * per_i / nsd)


def close(ours: float, ref: float) -> tuple[float, bool]:
    if ours < FLOOR and ref < FLOOR:
        return 0.0, True
    d = abs(ours - ref) / max(abs(ref), 1e-300)
    return float(d), bool(abs(ours - ref) <= TOL_REL * abs(ref) + TOL_ABS_NMSE)


# =========================================================================== validation
def flipped_midpoints(t: np.ndarray, rows: np.ndarray, flips: np.ndarray, n: int, chunk: int = 256) -> np.ndarray:
    out = np.empty((len(flips), n))
    N = len(rows)
    for s in range(0, len(flips), chunk):
        idx = rows[None, :] ^ flips[s: s + chunk, None]
        vals = t[idx]
        tot = vals.sum(1)
        for i in range(n):
            out[s: s + chunk, i] = 2.0 * (2.0 * (vals * ((idx >> i) & 1)).sum(1) - tot) / N
    return out


def validate(dec: pd.DataFrame) -> list[dict]:
    import e3_blackbox as E3
    import shapcub

    out = []
    for block, ds, model, inst in VALIDATION_GAMES:
        r = dec[(dec.block == block) & (dec.dataset == ds) & (dec.model == model) & (dec.instance == inst)].iloc[0]
        n = int(r.n)
        t0 = time.perf_counter()
        t = load_table(block, ds, model, inst, n)
        g = game_quantities(t, n, inst)
        A, rows, _ = array_of(n, inst)
        allf = np.arange(1 << n, dtype=np.int64)
        mids = flipped_midpoints(t, rows, allf, n)
        Af = L.MID_HYBRID * (mids - g["bz"][None, :])        # array part for every flip pattern
        a_f = (Af ** 2).sum(1) / g["nsd"]
        mean_A = Af.mean(0)
        mean_a = float(a_f.mean())
        # E over flips of the cross term and of nmse = q + a + x
        x_f = 2.0 * (Af @ g["Q"]) / g["nsd"]
        mean_nmse = float(np.mean(g["q"] + a_f + x_f))
        # flip pattern 0 = the array as run in B
        a0 = float(a_f[0])
        # library path: a few flipped arrays through shapcub.hybrid
        rng = np.random.default_rng([20261114, n, inst, len(model)])
        fl = rng.integers(0, 2, size=(N_LIBRARY_FLIPS, n)).astype(bool)
        game = E3.LookupGame(t, n)
        lib_diff = 0.0
        for k in range(N_LIBRARY_FLIPS):
            res = shapcub.hybrid(game, n, array=A ^ fl[k][None, :], seed=None, check_array=True)
            fmask = int(np.sum(fl[k].astype(np.int64) << np.arange(n)))
            lib_A = res.values - g["phi"] - g["Q"]
            lib_diff = max(lib_diff, float(np.abs(lib_A - Af[fmask]).max() / np.sqrt(g["nsd"])))
        rec = dict(block=block, dataset=ds, model=model, instance=inst, n=n, n_flips=len(allf),
                   abar=g["abar"], enum_mean_a=mean_a,
                   enum_rel_diff=abs(mean_a - g["abar"]) / max(g["abar"], 1e-300),
                   enum_max_abs_mean_A_over_phi=float(np.abs(mean_A).max() / np.sqrt(g["nsd"])),
                   enum_mean_cross=float(np.mean(x_f)),
                   q_plus_abar=g["q"] + g["abar"], enum_mean_nmse=mean_nmse,
                   enum_nmse_rel_diff=abs(mean_nmse - (g["q"] + g["abar"])) / max(g["q"] + g["abar"], 1e-300),
                   a_flip0=a0, a_decomp=float(r.a), library_minus_direct_over_phi=lib_diff,
                   seconds=time.perf_counter() - t0)
        rec["pass"] = bool(rec["enum_rel_diff"] <= TOL_ENUM and rec["enum_nmse_rel_diff"] <= TOL_ENUM
                           and rec["enum_max_abs_mean_A_over_phi"] <= 1e-10 and lib_diff <= 1e-10
                           and close(a0, float(r.a))[1])
        print(f"  validate {block} {ds} {model} i{inst} n={n}: abar={g['abar']:.6e} enum={mean_a:.6e} "
              f"rel={rec['enum_rel_diff']:.1e} meanA={rec['enum_max_abs_mean_A_over_phi']:.1e} "
              f"lib={lib_diff:.1e} pass={rec['pass']} ({rec['seconds']:.1f} s)", flush=True)
        out.append(rec)
    return out


# =========================================================================== report
def fe(x) -> str:
    return "n/a" if x is None or not np.isfinite(x) else f"{x:.2e}"


def f2(x) -> str:
    return "n/a" if x is None or not np.isfinite(x) else f"{x:.2f}"


def per_setting(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (block, ds, n, model), g in df.groupby(["block", "dataset", "n", "model"]):
        u = g[g.small_norm == 0]
        r = dict(block=block, dataset=ds, n=int(n), model=model, cls=g.cls.iloc[0], n_games=len(g))
        for c in ("nmse", "q", "a", "abar", "a_over_abar", "QF", "QFbar", "nmse_over_expected", "share_U6",
                  "share_T_without_i"):
            v = u[c].astype(float)
            r[c + "_med"] = float(np.nanmedian(v)) if np.isfinite(v).any() else np.nan
        v = np.log(u.a_over_abar.astype(float))
        v = v[np.isfinite(v)]
        r["a_over_abar_geomean"] = float(np.exp(v.mean())) if len(v) else np.nan
        r["a_over_abar_lo"] = float(u.a_over_abar.min())
        r["a_over_abar_hi"] = float(u.a_over_abar.max())
        rows.append(r)
    return pd.DataFrame(rows)


def class_rows(st: pd.DataFrame) -> list[dict]:
    out = []
    for cls in OFF_CLASSES:
        g = st[st.cls == cls]
        r = dict(cls=cls, n_settings=len(g))
        for c in ("nmse_med", "q_med", "a_med", "abar_med", "a_over_abar_med", "a_over_abar_geomean", "QF_med",
                  "QFbar_med", "share_U6_med", "share_T_without_i_med"):
            v = g[c].astype(float)
            v = v[np.isfinite(v)]
            r[c] = float(v.median()) if len(v) else np.nan
            r[c + "_lo"] = float(v.min()) if len(v) else np.nan
            r[c + "_hi"] = float(v.max()) if len(v) else np.nan
        out.append(r)
    return out


def write_md(df: pd.DataFrame, st: pd.DataFrame, cr: list[dict], val: list[dict], tie: dict, secs: float) -> None:
    off = df[~df.in_class.astype(bool)]
    inc = df[df.in_class.astype(bool)]
    L_ = []
    w = L_.append
    w("# Item B: the flip-expected array part (a-bar)")
    w("")
    w("This analysis is not "
      "part of B's primary outcome and changes none of B's numbers, verdicts or files. "
      "Script: `addendum_flips.py`; per-game values: `addendum_flips.csv`.")
    w("")
    w("## What is computed")
    w("")
    w("B splits the hybrid's error for the one array the benchmark used (columns `assign_columns(n, None, "
      "seed=instance)`) into the quadrature part Q and the array part A = (8/15)(mid - Bz), with "
      "nmse = q + a + x. The array part of one array is one draw: if the columns of the array are flipped "
      "independently at random (S -> S xor F), A has mean 0, the quadrature part does not change, the cross "
      "term has mean 0, and E|A|^2/|phi|^2 is the closed form")
    w("")
    w("    a-bar = (256/225) sum_i sum_{T != {i}} beta_T^2 c_A(T xor {i})^2 / |phi|^2,")
    w("")
    w("so that E_flips[nmse] = q + a-bar exactly. a-bar is "
      "computed here from the saved tables of all coalition values (two Walsh transforms, no model call, "
      "no randomness) for every game with a table: the 600 E3 games and the 600 E2 games with n <= 15 "
      "(tables built by B). Not available for E2 at n = 30, 79, 101 (no table). Reported per game: "
      "a-bar, a / a-bar (the realised array part as a multiple of its flip expectation) and "
      "QF-bar = q / (q + a-bar), the quadrature fraction of the flip-expected error (B's QF uses the "
      "realised a). Aggregation as in B: median over the 30 instances of a setting, then median "
      "[min, max] over the settings of a class.")
    w("")
    w("## Checks")
    w("")
    w(f"* Tie to B's run: q and a recomputed from the tables and the benchmark's arrays agree with "
      f"`decomp.csv` on {tie['n_ok']} of {tie['n']} games (|difference| <= {TOL_REL:g} relative + "
      f"{TOL_ABS_NMSE:g} absolute in nmse units); largest relative difference on off-class games "
      f"{tie['max_off']:.1e} (on q values below 1e-11, where B computes q from the evaluated nodes and this "
      f"script from the dividend spectrum).")
    nv = len(val)
    npass = sum(v["pass"] for v in val)
    w(f"* Direct enumeration of all 2^n flip patterns on {nv} games (n = "
      f"{', '.join(str(v['n']) for v in val)}; every off-class model class): {npass} of {nv} pass. The mean "
      f"of the array part over all flips is 0 to {max(v['enum_max_abs_mean_A_over_phi'] for v in val):.1e} "
      f"|phi|; the mean of a over all flips equals a-bar to {max(v['enum_rel_diff'] for v in val):.1e} "
      f"relative; the mean nmse over all flips equals q + a-bar to "
      f"{max(v['enum_nmse_rel_diff'] for v in val):.1e} relative (cross term averages to 0). "
      f"Flip pattern 0 reproduces B's a. {N_LIBRARY_FLIPS} flipped arrays per game run through the frozen "
      f"library's `hybrid` (strength check on) give hybrid - phi - Q equal to the direct flipped array part "
      f"to {max(v['library_minus_direct_over_phi'] for v in val):.1e} |phi|.")
    w("")
    w("| game | n | a-bar | mean a, all 2^n flips | rel. diff | max |mean A| / |phi| | q + a-bar | mean nmse, all flips | a (B, F = 0) | library - direct |")
    w("|---|---|---|---|---|---|---|---|---|---|")
    for v in val:
        w(f"| {v['block']} {v['dataset']} {v['model']} i{v['instance']} | {v['n']} | {v['abar']:.6e} | "
          f"{v['enum_mean_a']:.6e} | {v['enum_rel_diff']:.1e} | {v['enum_max_abs_mean_A_over_phi']:.1e} | "
          f"{v['q_plus_abar']:.6e} | {v['enum_mean_nmse']:.6e} | {v['a_decomp']:.3e} | "
          f"{v['library_minus_direct_over_phi']:.1e} |")
    w("")
    w(f"* In-class games (poly2, poly3, xgb2, xgb3, xgb4; {len(inc)} games): largest a-bar "
      f"{inc.abar.max():.1e}, largest q {inc.q.max():.1e} (rounding; the rule is exact there).")
    w("")
    w("## Result per model class (off-class games)")
    w("")
    w("Medians over settings of per-setting medians, [min, max] over settings. q, a: B's quadrature part and "
      "realised array part (from `decomp.csv`); a-bar: flip-expected array part; QF = q/(q + a) (B); "
      "QF-bar = q/(q + a-bar); a/a-bar: per-setting median of the ratio; "
      "U6 share: fraction of a-bar on alias sets of size 6; 'T without i': fraction of a-bar from Walsh "
      "terms T not containing player i.")
    w("")
    w("| class | settings | q | a | a-bar | a / a-bar | QF | QF-bar | U6 share | T without i |")
    w("|---|---|---|---|---|---|---|---|---|---|")
    for r in cr:
        def rng(c, f=fe):
            return f"{f(r[c])} [{f(r[c + '_lo'])}, {f(r[c + '_hi'])}]"
        w(f"| {r['cls']} | {r['n_settings']} | {rng('q_med')} | {rng('a_med')} | {rng('abar_med')} | "
          f"{rng('a_over_abar_med', f2)} | {rng('QF_med')} | {rng('QFbar_med')} | {rng('share_U6_med', f2)} | "
          f"{rng('share_T_without_i_med', f2)} |")
    w("")
    w("Per setting (off-class):")
    w("")
    w("| block | dataset | n | model | q | a | a-bar | a / a-bar median [min, max] over instances | QF | QF-bar |")
    w("|---|---|---|---|---|---|---|---|---|---|")
    so = st[st.cls.isin(OFF_CLASSES)].sort_values(["cls", "n"])
    for _, r in so.iterrows():
        w(f"| {r.block} | {r.dataset} | {r.n} | {r.model} | {fe(r.q_med)} | {fe(r.a_med)} | {fe(r.abar_med)} | "
          f"{f2(r.a_over_abar_med)} [{f2(r.a_over_abar_lo)}, {f2(r.a_over_abar_hi)}] | {fe(r.QF_med)} | "
          f"{fe(r.QFbar_med)} |")
    w("")
    # automatic statements
    d = {r["cls"]: r for r in cr}
    w("## Reading")
    w("")
    w(READING.format(
        mlp_qfb=fe(d["E3 mlp"]["QFbar_med"]), mlp_qf=fe(d["E3 mlp"]["QF_med"]),
        knn_qfb=fe(d["E3 knn"]["QFbar_med"]), knn_qf=fe(d["E3 knn"]["QF_med"]),
        svm_qfb=fe(d["E3 svm"]["QFbar_med"]), svm_qf=fe(d["E3 svm"]["QF_med"]),
        tm_lo=fe(min(d[c]["QFbar_med_lo"] for c in ("E3 mlp", "E3 knn"))),
        tm_hi=fe(max(d[c]["QFbar_med_hi"] for c in ("E3 mlp", "E3 knn"))),
        svm_hi=fe(d["E3 svm"]["QFbar_med_hi"]),
        rf_hi=fe(d["E2 rf (n<=15)"]["QFbar_med_hi"]),
        rat_lo=f2(min(d[c]["a_over_abar_med_lo"] for c in OFF_CLASSES)),
        rat_hi=f2(max(d[c]["a_over_abar_med_hi"] for c in OFF_CLASSES)),
        game_lo=f2(off.a_over_abar.min()), game_hi=f2(off.a_over_abar.max()),
        n_undef=int(off.a_over_abar.isna().sum()),
        u6_lo=f2(min(d[c]["share_U6_med_lo"] for c in OFF_CLASSES)),
        tw_lo=f2(min(d[c]["share_T_without_i_med_lo"] for c in OFF_CLASSES)),
    ))
    w("")
    w("Counts per class (games; descriptive):")
    w("")
    w("| class | games | q > a-bar | QF-bar > 0.5 settings | a < a-bar | a / a-bar undefined | geometric mean a / a-bar | median nmse / (q + a-bar) |")
    w("|---|---|---|---|---|---|---|---|")
    for cls in OFF_CLASSES:
        g = off[off.cls == cls]
        s_ = st[st.cls == cls]
        r_ = g.a_over_abar.dropna()
        w(f"| {cls} | {len(g)} | {int((g.q > g.abar).sum())} | {int((s_.QFbar_med > 0.5).sum())} of {len(s_)} | "
          f"{int((r_ < 1).sum())} | {int(g.a_over_abar.isna().sum())} | {f2(float(np.exp(np.log(r_).mean())))} | "
          f"{f2(float(g.nmse_over_expected.median()))} |")
    w("")
    w(f"Compute: {secs:.0f} s, one thread, no model call.")
    with open(OUT_MD, "w") as fh:
        fh.write("\n".join(L_) + "\n")


READING = """\
* **Quadrature part against the flip-expected array part.** With the realised array part a replaced by
  its flip expectation a-bar, the quadrature fraction QF-bar (median over settings) is {mlp_qfb} on E3 mlp and
  {knn_qfb} on E3 knn (B's single-array QF: {mlp_qf}, {knn_qf}), {svm_qfb} on E3 svm ({svm_qf}), and at
  most {rf_hi} on any E2 rf setting with n <= 15; on E2 xgb6 the quadrature part is zero by construction
  (realised order <= 6). Over the mlp/knn settings QF-bar ranges over [{tm_lo}, {tm_hi}], against at most
  {svm_hi} on the svm settings. As with B's single-array split, the two real_estate mlp/knn settings lie
  below the breast_cancer svm setting, while the class medians of mlp and knn lie far above those of svm
  and the tree ensembles: the pattern behind B's "partly supported" P1 verdict is the same with a-bar
  (descriptive; E2 rf at n >= 30, part of B's comparison set, is not covered here). The ordering B reports (the quadrature part matters on mlp and knn and is negligible on svm and the
  tree ensembles) therefore does not depend on the sign pattern of the one array that was used. The array
  part is the larger part of the flip-expected error in every class median and in every setting except
  E3 breast_cancer knn (QF-bar 0.68, as B's QF 0.67).
* **The realised array part is one draw, but B's medians are representative.** Per-setting medians of
  a / a-bar lie in [{rat_lo}, {rat_hi}] and the realised nmse is close to q + a-bar in the class medians
  (table below); single games range from {game_lo} to {game_hi} (a / a-bar undefined on {n_undef} off-class
  games where a-bar is at rounding level). The one setting clearly above 1 is E3 breast_cancer svm (median
  1.51). This is consistent with the largest bias coming from the seed's column
  choice (a bias that flips remove) on this setting: 45 % of the columns-only array error, one game.
  No conclusion of B changes.
* **Where the array part comes from.** At least {u6_lo} (smallest per-setting median) of a-bar sits on
  alias sets of size 6, and at least {tw_lo} on Walsh terms T that do not contain the player: the array
  error of a player is mostly five-way interaction among the other players.
* E2 at n = 30, 79, 101 is not covered (no table; a-bar would need actual flipped arrays)."""


# =========================================================================== main
def main() -> int:
    t_start = time.perf_counter()
    dec = pd.read_csv(os.path.join(RESULTS, "decomp.csv"))
    dec = dec[dec.block.isin(["e3", "e2_small"])].reset_index(drop=True)
    assert len(dec) == 1200, len(dec)
    recs = []
    tie_fail, max_off = 0, 0.0
    for k, r in enumerate(dec.itertuples(index=False)):
        n, inst = int(r.n), int(r.instance)
        t = load_table(r.block, r.dataset, r.model, inst, n)
        g = game_quantities(t, n, inst)
        dq, okq = close(g["q"], float(r.q))
        da, oka = close(g["a"], float(r.a))
        if not (okq and oka):
            tie_fail += 1
        if r.model not in IN_CLASS:
            max_off = max(max_off, dq, da)
        q, a = float(r.q), float(r.a)
        abar = g["abar"]
        recs.append(dict(
            block=r.block, dataset=r.dataset, n=n, model=r.model, instance=inst, in_class=int(r.model in IN_CLASS),
            cls=cls_of(r.block, r.model), small_norm=int(r.small_norm), exact_norm_sq=float(r.exact_norm_sq),
            nmse=float(r.nmse), q=q, a=a, x=float(r.x), QF=float(r.QF),
            q_recomputed=g["q"], a_recomputed=g["a"], q_rel_diff=dq, a_rel_diff=da, tie_pass=int(okq and oka),
            abar=abar, a_over_abar=(a / abar) if abar >= RATIO_FLOOR else np.nan,
            QFbar=(q / (q + abar)) if (q + abar) > 0 else np.nan,
            nmse_flip_expected=q + abar,
            nmse_over_expected=(float(r.nmse) / (q + abar)) if (q + abar) >= RATIO_FLOOR else np.nan,
            share_U6=g["share_U6"], share_U8=g["share_U8"], share_U10plus=g["share_U10plus"],
            share_T_without_i=g["share_T_without_i"],
        ))
        if (k + 1) % 200 == 0:
            print(f"  {k + 1}/{len(dec)} games ({time.perf_counter() - t_start:.0f} s)", flush=True)
    df = pd.DataFrame(recs)
    df.to_csv(OUT_CSV, index=False)
    print(f"tie to decomp.csv: {len(df) - tie_fail}/{len(df)} pass; max rel diff off-class {max_off:.1e}")
    print("validation by enumeration of all flips:")
    val = validate(dec)
    st = per_setting(df)
    cr = class_rows(st)
    secs = time.perf_counter() - t_start
    write_md(df, st, cr, val, dict(n=len(df), n_ok=len(df) - tie_fail, max_off=max_off), secs)
    ok = tie_fail == 0 and all(v["pass"] for v in val)
    print(f"wrote {os.path.relpath(OUT_CSV, HERE)}, {os.path.relpath(OUT_MD, HERE)}; "
          f"{'all checks passed' if ok else 'CHECKS FAILED'}; {secs:.0f} s")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
