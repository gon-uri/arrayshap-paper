"""Numbers of Table 2's last column (tab:boundary, Section 1.2): median relative error on the running
example's model, every estimator after the shift (convention P; the rule's values before the shift are an ablation of the additional notes).

Source: experiments/rev/R_shift/paper_numbers/boundary_shift.csv (provided as data), computed from the
stored rows of experiments/results/e3/paired.csv (dataset == adult_census, model == mlp: the network of
the running example, 30 persons) with every estimate shifted (phi - gap/n); the column
raw_reproduces_printed records that the raw medians reproduce the unshifted numbers. Columns used here: P_nmse (every estimator shifted). For an estimator
with a free budget the median is taken at the hybrid's budget; for a rule with a fixed cost (FFD-RD,
H(2,2)) at its own budget. Relative error = sqrt(median nmse), in % with two significant digits
. Medians over the 30 persons, seeds averaged within a person.

Run from the project root:  python3 paper/tables/01_boundary_numbers.py
Writes paper/tables/01_boundary_numbers.txt next to this script.
"""
import csv
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
SRC = os.path.join("experiments", "rev", "R_shift", "paper_numbers", "boundary_shift.csv")

# Rows of Table 2, in the order of the table (names as in boundary_shift.csv, column "row").
ROWS = [
    "antithetic sampling",
    "KernelSHAP",
    "Leverage SHAP",
    "kADD-SHAP-3, paired",
    "PolySHAP (order 3)",
    "OddSHAP",
    "FFD-RD (own budget)",
    "H(2,2) (own budget)",
    "hybrid",
]


def pct2(nmse):
    """Relative error sqrt(nmse) in % with two significant digits."""
    r = 100.0 * math.sqrt(nmse)
    return f"{r:.2g}" if r < 100 else f"{r:.0f}"


def main():
    with open(os.path.join(ROOT, SRC), newline="") as f:
        table = {r["row"]: r for r in csv.DictReader(f)}
    out = ["# 01_boundary_numbers.txt -- written by 01_boundary_numbers.py; do not edit by hand.",
           f"# Source: {SRC} (convention P: every estimator shifted).",
           "# Running example's network (adult_census, mlp, 30 persons); before the shift: column raw (ablation only).",
           "# row | relative error % (shifted) | median nmse (shifted) | before the shift % | budget | flags"]
    for name in ROWS:
        r = table[name]
        nmse = float(r["P_nmse"])
        assert pct2(nmse) == r["P_pct"], (name, pct2(nmse), r["P_pct"])
        assert r["raw_reproduces_printed"] == "True", name
        out.append(f"{name:24s} | {pct2(nmse):>4s} | {nmse:.3e} | {r['raw_pct']:>4s} | {r['budget']} | {r['flags']}")
    # RegressionMSR and SVARM, not in boundary_shift.csv, from the shifted paired
    # table of the black-box benchmark (convention P), rule == hybrid, at the hybrid's budget; the same
    # medians as boundary_shift.csv for the estimators both files hold (KernelSHAP 1.092e-02).
    paired = os.path.join("experiments", "rev", "R_shift", "paper_numbers", "figs", "data", "paired_e3_P.csv")
    with open(os.path.join(ROOT, paired), newline="") as f:
        prow = {r["baseline"]: r for r in csv.DictReader(f)
                if r["dataset"] == "adult_census" and r["model"] == "mlp" and r["rule"] == "hybrid"}
    assert abs(float(prow["KernelSHAP"]["base_median_nmse"]) - float(table["KernelSHAP"]["P_nmse"])) < 1e-12
    out.append(f"# Source of the next rows: {paired} (adult_census, mlp, rule hybrid, base_median_nmse).")
    for name, key in (("RegressionMSR", "RegressionMSR"), ("SVARM", "SVARM")):
        nmse = float(prow[key]["base_median_nmse"])
        out.append(f"{name:24s} | {pct2(nmse):>4s} | {nmse:.3e} |    - | 466-466 (hybrid's budget) | -")
    out.append("# flags (experiments/results/e3/summary.md): † under-determined fit, kept in every statistic.")
    with open(os.path.join(HERE, "01_boundary_numbers.txt"), "w") as f:
        f.write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
