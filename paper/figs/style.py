"""Shared paths and style of the figures of the article.

The text width is the journal's 6.0 in; the smallest type is 9 pt, so every TYPE size is 9 pt or more;
the paths are resolved from this folder. The library's tokens and font stack are read from the
current library (shapcub in the project root), imported lazily so that scripts which put the frozen
copy (experiments/vendor/shapcub) on sys.path for numbers never see the current library.
"""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
# project root: two levels above this folder (ROOT/paper/figs)
ROOT = os.path.dirname(os.path.dirname(HERE))
E2 = os.path.join(ROOT, "experiments", "results", "e2")
E3 = os.path.join(ROOT, "experiments", "results", "e3")
D2 = os.path.join(E2, "d2")
VENDOR = os.path.join(ROOT, "experiments", "vendor")
PREPRINT_FIGS = os.path.join(ROOT, "paper", "common")
PREVIEW = os.path.join(HERE, "preview")

TEXT_W = 6.0           # \textwidth of jmlr2e (true inches)
PT_MIN = 9.0           # smallest type at print size (points)
TYPE = {"title": 9.5, "subtitle": 9.0, "label": 9.0, "tick": 9.0, "axis": 9.0, "small": 9.0, "value": 9.0}
LINE_W = 1.1           # baseline lines (pt)
MARK_MS = 3.6          # baseline markers (pt)
RULE_MS = 4.8          # rule markers (pt)
STAR_MS = 9.5          # the hybrid's star

PRETTY = {
    "KernelSHAP": "KernelSHAP", "LeverageSHAP": "Leverage SHAP", "OddSHAP": "OddSHAP",
    "OddSHAP-eta": "OddSHAP (adapted)", "OddSHAP-eta5": "OddSHAP (tuned)",
    "kADDSHAP-2": "kADD-SHAP-2", "kADDSHAP-2-unpaired": "kADD-SHAP-2 (unpaired)",
    "kADDSHAP-3": "kADD-SHAP-3", "PolySHAP-3": "PolySHAP-3", "RegressionMSR": "RegressionMSR",
    "Permutation": "permutation", "PermutationAntithetic": "antithetic sampling", "SVARM": "SVARM",
    "hermite(1,1)": "H(1,1)", "hermite(2,1)": "H(2,1)", "hermite(2,2)": "H(2,2)",
    "hermite(3,2)": "H(3,2)", "simpson_oa": "Simpson", "hybrid": "hybrid", "ffd_rd": "FFD-RD",
}
DATASET_PRETTY = {
    "california_housing": "California housing", "bike_sharing": "Bike sharing",
    "forest_fires": "Forest fires", "adult_census": "Adult census", "real_estate": "Real estate",
    "breast_cancer": "Breast cancer", "nhanesi": "NHANES I", "communities_and_crime": "Communities",
}
FLOOR = 1e-16  # nmse below this counts as exact (convention of the result summaries)

# Baselines: a fixed colour, marker and line style per method (checked with the
# palette validator and a colour-vision simulation); open markers, so that baselines read differently
# from the rules (ink, filled). KernelSHAP is the neutral reference: grey and dashed. The library's coral
# and indigo are not used for baselines (they mean direction).
METHOD_STYLE = {  # method: (colour, marker, line style)
    "KernelSHAP": ("#7D8596", "x", (0, (3.2, 1.6))),
    "LeverageSHAP": ("#6B6400", ">", "-"),
    "OddSHAP": ("#1F66A6", "v", "-"), "OddSHAP-eta": ("#1F66A6", "v", "-"),
    "OddSHAP-eta5": ("#5AA5E0", "v", "-"),
    "kADDSHAP-2": ("#E0A100", "^", "-"), "kADDSHAP-2-unpaired": ("#E0A100", "^", "-"),
    "kADDSHAP-3": ("#95561A", "^", "-"),
    "PolySHAP-3": ("#A2286E", "p", "-"), "RegressionMSR": ("#0F9D5C", "D", "-"),
    "PermutationAntithetic": ("#D486C0", "h", "-"), "Permutation": ("#D486C0", "h", "-"),
    "SVARM": ("#D486C0", "h", "-"),
}


def _lib_style():
    if ROOT not in sys.path:
        sys.path.append(ROOT)
    from shapcub import style as lib
    return lib


def lib_tokens():
    """Light tokens of the library (surface, inks, grid, zero line, direction pair, slate ramp)."""
    return _lib_style().TOKENS["light"]


def setup_lib():
    """rcParams: the library's font stack, mathtext in the same face, ink colours, no frame, ticks
    without marks, TrueType fonts embedded in the PDF."""
    lib = _lib_style()
    t = lib.TOKENS["light"]
    fam = lib.font_family()
    face = fam[0]
    plt.rcParams.update(plt.rcParamsDefault)
    plt.rcParams.update({
        "font.family": fam, "font.size": TYPE["label"], "pdf.fonttype": 42, "ps.fonttype": 42,
        "mathtext.fontset": "custom", "mathtext.rm": face, "mathtext.it": f"{face}:italic",
        "mathtext.bf": f"{face}:bold", "mathtext.sf": face, "mathtext.cal": face, "axes.unicode_minus": True,
        "text.color": t.ink, "axes.labelcolor": t.ink2, "axes.edgecolor": t.zero,
        "axes.facecolor": t.surface, "figure.facecolor": t.surface, "savefig.facecolor": t.surface,
        "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
        "axes.spines.bottom": False, "axes.grid": False,
        "xtick.color": t.muted, "ytick.color": t.muted, "xtick.labelcolor": t.ink2,
        "ytick.labelcolor": t.ink2, "xtick.labelsize": TYPE["tick"], "ytick.labelsize": TYPE["tick"],
        "xtick.major.size": 0, "ytick.major.size": 0, "xtick.minor.size": 0, "ytick.minor.size": 0,
        "xtick.major.pad": 3.0, "ytick.major.pad": 3.0, "lines.solid_capstyle": "round",
        "lines.dash_capstyle": "butt", "hatch.linewidth": 0.6,
    })
    return t
