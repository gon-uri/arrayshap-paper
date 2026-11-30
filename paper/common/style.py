"""Shared paths, labels and style of the practice-half figures and tables (read-only inputs)."""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# project root: two levels above this folder
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
E2 = os.path.join(ROOT, "experiments", "results", "e2")
E3 = os.path.join(ROOT, "experiments", "results", "e3")
D2 = os.path.join(E2, "d2")
VENDOR = os.path.join(ROOT, "experiments", "vendor")
HERE = os.path.dirname(os.path.abspath(__file__))
SECTIONS = os.path.join(os.path.dirname(HERE), "sections")

# Okabe--Ito palette (colour-blind safe); fixed assignment per method, never by rank.
OI = {"black": "#000000", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73",
      "yellow": "#F0E442", "blue": "#0072B2", "vermillion": "#D55E00", "purple": "#CC79A7"}
BASELINE_COLOR = {
    "KernelSHAP": "#7f7f7f",
    "OddSHAP": OI["blue"], "OddSHAP-eta": OI["blue"], "OddSHAP-eta5": OI["sky"],
    "kADDSHAP-3": OI["vermillion"], "kADDSHAP-2": OI["orange"], "kADDSHAP-2-unpaired": OI["orange"],
    "PolySHAP-3": OI["purple"], "RegressionMSR": OI["green"], "LeverageSHAP": OI["yellow"],
    "PermutationAntithetic": "#a6761d", "Permutation": "#a6761d", "SVARM": "#a6761d",
}
PRETTY = {
    "KernelSHAP": "KernelSHAP", "LeverageSHAP": "Leverage SHAP", "OddSHAP": "OddSHAP",
    "OddSHAP-eta": "OddSHAP (adapted)", "OddSHAP-eta5": "OddSHAP (tuned)",
    "kADDSHAP-2": "kADD-SHAP-2", "kADDSHAP-2-unpaired": "kADD-SHAP-2 (unpaired)",
    "kADDSHAP-3": "kADD-SHAP-3", "PolySHAP-3": "PolySHAP-3", "RegressionMSR": "RegressionMSR",
    "Permutation": "permutation", "PermutationAntithetic": "antithetic permutation", "SVARM": "SVARM",
    "hermite(1,1)": "H(1,1)", "hermite(2,1)": "H(2,1)", "hermite(2,2)": "H(2,2)",
    "hermite(3,2)": "H(3,2)", "simpson_oa": "Simpson", "hybrid": "hybrid", "ffd_rd": "FFD-RD",
}
DATASET_PRETTY = {
    "california_housing": "California housing", "bike_sharing": "Bike sharing",
    "forest_fires": "Forest fires", "adult_census": "Adult census", "real_estate": "Real estate",
    "breast_cancer": "Breast cancer", "nhanesi": "NHANES\u00a0I", "communities_and_crime": "Communities",
}
FLOOR = 1e-16  # nmse below this counts as exact (convention of the result summaries)


def setup():
    plt.rcParams.update({
        "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5, "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5, "legend.fontsize": 6.5, "axes.spines.top": False,
        "axes.spines.right": False, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
        "ytick.major.width": 0.6, "pdf.fonttype": 42, "font.family": "DejaVu Sans",
    })


# ---------------------------------------------------------------- style of Figures 1 and 2 (library look)
# Figures 1 and 2 follow the shapcub visual style: the library's
# font stack and ink tokens, no frame, hairline solid grid, ticks without marks, left-aligned panel
# titles, white surface, vector PDF with embedded fonts, nothing below 7 pt at print size. The tokens
# and the font stack are read from the library (shapcub.style, the package in ROOT, not the vendor
# copy); it is imported here lazily, only by these two figures, so that scripts that put the vendor
# copy on sys.path never see the library. The data of both figures come from the result files only.
PT_MIN = 7.0          # smallest type at print size (points)
TYPE = {"title": 8.0, "subtitle": 7.0, "label": 7.0, "tick": 7.0, "axis": 7.0, "small": 7.0}
LINE_W = 1.1          # baseline lines (pt)
MARK_MS = 3.4         # baseline markers (pt)
RULE_MS = 4.6         # rule markers (pt); the hybrid's star is larger
STAR_MS = 9.0

# Baselines: a fixed colour, marker and line style per method, from a muted categorical set checked
# with the dataviz palette validator (light mode, all pairs within each panel of Fig. 1) and the
# Machado 2009 colour-vision simulation.  Methods
# of one family (never drawn in the same panel) share a hue at two lightness steps.  Markers are open
# (white face), so the baselines read differently from the rules (ink, filled).  KernelSHAP is the
# neutral reference: grey and dashed.  Not used: the library's coral and indigo (they mean direction).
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


def lib_tokens():
    """Light tokens of the library (surface, inks, grid, zero line, slate ramp)."""
    if ROOT not in sys.path:
        sys.path.append(ROOT)
    from shapcub import style as lib
    return lib.TOKENS["light"]


def setup_lib():
    """rcParams of Figures 1 and 2: the library's font stack (installed faces, DejaVu Sans last as the
    glyph fallback), mathtext in the same face, ink colours, no frame, ticks without marks, TrueType
    (Type 42) fonts embedded in the PDF."""
    if ROOT not in sys.path:
        sys.path.append(ROOT)
    from shapcub import style as lib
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
