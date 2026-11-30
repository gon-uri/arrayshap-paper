# ArraySHAP: code and results of the paper

This repository accompanies the article

> **The Price of Exact Shapley Values: Lower Bounds by Interaction Order, Deterministic Rules, and ArraySHAP**
> Gonzalo Uribarri and Antonis Matakos (Stockholm University), 2026.

It holds the code that ran every experiment reported in the article, its online appendix and its
additional notes, the result files behind every table and figure that is computed from experiments
(in summarised form), and the scripts that turn those result files into the tables and figures. The
three documents are in [`paper/`](paper/):

- [`paper/article.pdf`](paper/article.pdf)
- [`paper/online_appendix.pdf`](paper/online_appendix.pdf)
- [`paper/additional_notes.pdf`](paper/additional_notes.pdf): additional notes with the full account of the further theory and of every experiment; the online appendix is a short version of them

The method itself is implemented in the library shapcub. The benchmarks ran with a frozen copy of its
rule modules, included in `experiments/vendor/` (see "Library versions" below); the tables, the figures
and the text and image experiments use shapcub 0.2.0, which `requirements.txt` installs.

**Naming.** ArraySHAP appears in all code and result files under the key `hybrid`. The other rules
of the article carry the keys `hermite(a,b)` for H(a,b), `simpson_oa` for the Simpson rule with the
shared array, and `ffd_rd` for FFD-RD.

## Contents

| Folder | What it holds |
|---|---|
| `paper/` | the three PDFs and the scripts that write the tables and figures |
| `paper/tables/` | numbers of the article's Tables 2 and 3, and Table 4 (Appendix B) |
| `paper/online/tables/` | the tables of Parts 3 and 4 of the additional notes (Sections N3 and N4) |
| `paper/figs/` | the article's figures; `figs/data/` holds copies of the result files they read |
| `paper/common/` | plotting and table helpers shared by the scripts above, the media figure of the additional notes (Figure N4.1), and `media_numbers.txt` (numbers of the image and text examples) |
| `experiments/` | `e2_regime_map.py` and `e3_blackbox.py`: the tree benchmark and the black-box benchmark; `common.py`: data sets, models and the 13 baselines; `run_e2.sh`, `run_e3.sh`: full runs; `results/e2/d2/d2_analysis.py`: error against budget on the tree benchmark (used by item D) |
| `experiments/vendor/` | the frozen copy of shapcub's rule modules that the benchmarks ran with (the runners check its content hash) |
| `experiments/rev/<item>/` | one folder per further experiment (list below); `shared/` holds code used by several of them, `cluster/` the Slurm job scripts and the pool runner |
| `results/text_example/` | the saved explanation of the text example (Figure 8) |
| `scripts/` | `fetch_raw_results.sh`: download of the raw result files (see "Raw result files") |

The experiment folders under `experiments/rev/`:

| Folder | Experiment |
|---|---|
| `A_design_weights` | regressions on ArraySHAP's own coalitions against its closed form |
| `B_spectrum` | how ArraySHAP's error splits into its parts, per model class |
| `C_kernel_large` | the large black-box benchmark (support-vector machines and block-additive networks, 30 to 101 features) |
| `D0_kernelshap` | KernelSHAP with shapiq's solver against a numerically stable solve |
| `D_baselines_large` | all baselines at 79 and 101 features (tuned OddSHAP, SVARM, kADD-SHAP-3) |
| `E_ffd_adaptive` | FFD-RD with and without its adaptive correction |
| `F_media` | text and image games: sentiment classifier, image classifier, and two vision-language and language models (16 features, all coalitions) |
| `G_noise` | noise factors of the rules |
| `I_gp` | ShaplEIG on the black-box benchmark |
| `J_controlled_games` | controlled games of known interaction order |
| `K_target_and_cost` | background size and cost |
| `P_pairs_tabular` | pair indices on the tabular benchmarks |
| `R_shift` | scoring of every estimator after the shift (the convention of all numbers in the article), and the files the paper's scripts read |
| `S2_array_sensitivity` | sensitivity to the array's column assignment |
| `W_warning` | the check against class membership |
| `Y_fresh_media` | the text and image benchmark on 60 sentences and 90 photographs |

Each folder holds the units runner (`run_units.py` or `run.py`), `collect.py` and `analyze.py` where
they apply, and its tests (`tests/`). Result files are under `results/` and `results_shift/`; this
repository includes the ones that the paper's scripts read.

## Installation

Python 3.12 (the experiments ran with CPython 3.12.15).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` pins shapcub 0.2.0 (installed from its repository; it is not on PyPI), shapiq 1.8.0 (the baselines) and the versions of every other
package the experiments import. The packages of the text and image experiments (PyTorch,
Transformers and their dependencies) are listed in a separate block of the file; the tables and
figures do not need them. The GP-based baseline of item I runs in its own environment, pinned in
`experiments/rev/I_gp/requirements_gp.lock` (macOS) and `requirements_gp_linux.lock` (Linux).

On macOS, xgboost needs the OpenMP library that scikit-learn ships; the shell scripts set

```bash
export DYLD_LIBRARY_PATH=.venv/lib/python3.12/site-packages/sklearn/.dylibs
```

## Reproducing the tables and figures

From the repository root, one thread each (a few seconds per script; none calls a model):

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

# article
python paper/tables/01_boundary_numbers.py      # Table 2, last column
python paper/tables/06_headline_numbers.py      # Table 3
python paper/figs/fig_accuracy.py               # Figure 5 (also writes fig_accuracy_cells.csv)
python paper/tables/A1_experiments_tables.py    # Table 4, and Table N3.8 of the additional notes
python paper/figs/fig_explanation_price.py      # Figure 1
python paper/figs/fig_profile.py                # Figure 2
python paper/figs/fig_glance.py                 # Figure 3
python paper/figs/fig_worked.py                 # Figure 4
python paper/figs/fig_headline.py               # Figure 6
python paper/figs/fig_example_text.py           # Figure 8
python paper/figs/fig_controlled.py             # Figure 9

# additional notes
python paper/online/tables/oa3_tables.py        # Table N3.14
python paper/online/tables/oa3_tables_a.py      # Tables N3.3 and N3.28
python paper/online/tables/oa3_tables_b.py      # Tables N3.4 to N3.7 and N3.9 to N3.13
python paper/online/tables/oa3_tables_c.py      # Tables N3.15 to N3.17
python paper/online/tables/oa3_tables_d.py      # Tables N3.18 to N3.23
python paper/online/tables/oa3_tables_e.py      # Tables N3.24 to N3.27, N3.29 to N3.31, N4.1, N4.2
python paper/online/tables/oa3_tables_i.py      # Table N3.32
```

Each script writes its outputs next to itself: LaTeX tables (`.tex`), figures (`.pdf`, with a PNG
preview under `paper/figs/preview/`), and a text file of every printed number with its source file
(`*_numbers.txt`). Tables 2 and 3 of the article are typeset from the numbers that their scripts
print. Each figure script checks its layout before saving (smallest type, overlaps, embedded fonts).
With the pinned versions the outputs reproduce the paper's files byte for byte; the figure PDFs
differ only in their creation date.

Three scripts need files that are not in this repository:

- `paper/figs/running_example.py` writes `paper/figs/running_example.json` (the numbers of the running
  example, included) from the black-box benchmark's model cache, which `experiments/run_e3.sh` creates.
- `paper/figs/fig_card_image.py` (Figure 7) and `paper/common/fig_media.py` (Figure N4.1 and
  `paper/common/media_numbers.txt`, included) read the saved explanations of the image example and
  further files of the text example. These hold the photographs and are not distributed, so Figure 7
  and Figure N4.1 are not redrawn from this repository; the numbers they print are in
  `paper/common/media_numbers.txt`.

The files under `results_shift/` of items B, C, D0, D, E, F, G, I and J are written by that item's
`results_shift/analyze_shift.py` from the raw result files (see "Raw result files"). Some result files
that the scripts above read are provided as data, as they were computed by steps that compare against
the paper's sources: under `experiments/rev/R_shift/paper_numbers/` (the shifted
numbers of the two benchmarks: `boundary_shift.csv`, `calls_to_target_shift.csv`,
`topfive_shift_checks.csv`, `online_tables/P/`, `figs/data/`), the tables under
`experiments/rev/R_shift/fill/K_D0/`, `fill/W/`, `fill/nulls/` and `fill/small_counts/`, and
`experiments/rev/S2_array_sensitivity/results_shift/paper_rows/`. `fill/threshold_partial/threshold_partial.py`
recomputes its table from scratch. Item I's `results_shift/summary_30_explanations.csv`,
`summary_30_explanations.md` and `verify_30.txt` (summaries of its unit files, with the seconds per
call) are provided as data too.

## Where each result comes from

Experiment folders are under `experiments/`. The tree benchmark (`e2`) and the black-box benchmark
(`e3`) enter the article's numbers through `rev/R_shift`, which scores every estimator after the shift.

| Table or figure | Script | Experiment folders it reads |
|---|---|---|
| Article, Table 2 (last column) | `paper/tables/01_boundary_numbers.py` | `rev/R_shift` (from `e3`) |
| Article, Table 3 | `paper/tables/06_headline_numbers.py` | `rev/R_shift` (from `e2`, `e3`), `rev/C_kernel_large`, `rev/Y_fresh_media` |
| Article, Table 4 (Appendix B) | `paper/tables/A1_experiments_tables.py` | `rev/R_shift` (from `e2`, `e3`), `rev/C_kernel_large`, `rev/D_baselines_large`, `rev/E_ffd_adaptive`, `rev/Y_fresh_media` |
| Article, Figure 1 | `paper/figs/fig_explanation_price.py` | `paper/figs/running_example.json` (from `e3`, `rev/R_shift`) |
| Article, Figure 2 | `paper/figs/fig_profile.py` | `paper/figs/running_example.json` (from `e3`, `rev/R_shift`) |
| Article, Figure 3 | `paper/figs/fig_glance.py` | `paper/figs/running_example.json` (from `e3`, `rev/R_shift`) |
| Article, Figure 4 | `paper/figs/fig_worked.py` | `e3` (coalition table of the running example), `paper/figs/running_example.json` |
| Article, Figure 5 | `paper/figs/fig_accuracy.py` | `paper/figs/data/` (from `rev/R_shift`, `rev/D_baselines_large`, `rev/C_kernel_large`) |
| Article, Figure 6 | `paper/figs/fig_headline.py` | `paper/figs/data/curves_shift.csv` (from `rev/R_shift`) |
| Article, Figure 7 | `paper/figs/fig_card_image.py` | saved explanations of the image example (not distributed); `paper/common/media_numbers.txt` |
| Article, Figure 8 | `paper/figs/fig_example_text.py` | `results/text_example/`; `paper/common/media_numbers.txt` |
| Article, Figure 9 | `paper/figs/fig_controlled.py` | `paper/figs/data/J_primary_shift.csv` (from `rev/J_controlled_games`) |
| Notes, Table N3.3 | `paper/online/tables/oa3_tables_a.py` | `rev/D0_kernelshap` |
| Notes, Table N3.4 | `paper/online/tables/oa3_tables_b.py` | `rev/R_shift` (from `e2`, `e3`) |
| Notes, Table N3.5 | `paper/online/tables/oa3_tables_b.py` | `rev/R_shift` (from `e2`, `e3`), `rev/C_kernel_large`, `rev/D_baselines_large` |
| Notes, Tables N3.6, N3.7, N3.9 | `paper/online/tables/oa3_tables_b.py` | `rev/R_shift` (from `e2`, `e3`) |
| Notes, Table N3.8 | `paper/tables/A1_experiments_tables.py` | `rev/R_shift` (from `e2`, `e3`), `rev/C_kernel_large`, `rev/D_baselines_large`, `rev/E_ffd_adaptive`, `rev/Y_fresh_media` |
| Notes, Tables N3.10, N3.11 | `paper/online/tables/oa3_tables_b.py` | `rev/R_shift` (from `e2`, `e3`), `rev/D_baselines_large` |
| Notes, Table N3.12 | `paper/online/tables/oa3_tables_b.py` | `rev/D_baselines_large` |
| Notes, Table N3.13 | `paper/online/tables/oa3_tables_b.py` | `rev/E_ffd_adaptive` |
| Notes, Table N3.14 | `paper/online/tables/oa3_tables.py` | `rev/P_pairs_tabular` |
| Notes, Table N3.15 | `paper/online/tables/oa3_tables_c.py` | `rev/B_spectrum` |
| Notes, Table N3.16 | `paper/online/tables/oa3_tables_c.py` | `rev/S2_array_sensitivity` |
| Notes, Table N3.17 | `paper/online/tables/oa3_tables_c.py` | `rev/G_noise` |
| Notes, Table N3.18 | `paper/online/tables/oa3_tables_d.py` | `rev/A_design_weights` |
| Notes, Tables N3.19 to N3.21 | `paper/online/tables/oa3_tables_d.py` | `rev/J_controlled_games` |
| Notes, Table N3.22 | `paper/online/tables/oa3_tables_d.py` | `rev/R_shift/fill/threshold_partial` |
| Notes, Table N3.23 | `paper/online/tables/oa3_tables_d.py` | `rev/R_shift/fill/nulls` (from `rev/J_controlled_games`) |
| Notes, Tables N3.24 to N3.27 | `paper/online/tables/oa3_tables_e.py` | `rev/Y_fresh_media`, `rev/F_media` |
| Notes, Table N3.28 | `paper/online/tables/oa3_tables_a.py` | `rev/R_shift`, `rev/C_kernel_large`, `rev/D_baselines_large`, `rev/E_ffd_adaptive`, `rev/F_media`, `rev/G_noise`, `rev/Y_fresh_media` |
| Notes, Table N3.29 | `paper/online/tables/oa3_tables_e.py` | `rev/F_media` |
| Notes, Table N3.30 | `paper/online/tables/oa3_tables_e.py` | `rev/W_warning`, `rev/R_shift/fill/W` |
| Notes, Table N3.31 | `paper/online/tables/oa3_tables_e.py` | `rev/R_shift/fill/K_D0` (from `rev/K_target_and_cost`) |
| Notes, Table N3.32 | `paper/online/tables/oa3_tables_i.py` | `rev/I_gp` |
| Notes, Figure N4.1 | `paper/common/fig_media.py` | saved explanations of the image and text examples (not distributed) |
| Notes, Tables N4.1, N4.2 | `paper/online/tables/oa3_tables_e.py` (functions of `oa4_tables.py`) | `paper/common/media_numbers.txt` (written by `fig_media.py` from the saved image and text explanations) |

Table 1 of the article holds evaluation counts and lower bounds, which follow from the theory
(`shapcub.theory`); Tables 5 to 7 of the article and Tables N1.1 to N1.4, N3.1 and N3.2 of the
additional notes hold no experimental results.

The online appendix is a short version of the additional notes, and its tables are among theirs:
Tables OA1.1 and OA1.2 are Tables N1.3 and N1.4, Tables OA2.1 and OA2.2 are Tables N3.1 and N3.2,
Tables OA2.3 and OA2.4 are Tables N3.10 and N3.11, and Tables OA2.5 and OA2.6 are Tables N3.19 and
N3.20.

## Rerunning an experiment

Each experiment is split into units (one data set, model, instance or chunk of games per unit). A
unit writes one result file, atomically; a runner skips units whose file exists, so an interrupted run
resumes where it stopped. The usual sequence for an item is

```bash
python experiments/rev/<item>/run_units.py --unit <unit>   # or: --list to see the units
python experiments/rev/<item>/collect.py                   # gathers the unit files
python experiments/rev/<item>/analyze.py                   # tables and checks of the item
```

`experiments/run_e2.sh` and `experiments/run_e3.sh` run the two benchmarks in full (detached and
resumable; `status` and `stop` as arguments). On a Slurm cluster, `experiments/rev/cluster/job_pool.sh`
runs the units of several items on one node through `pool_runner.py`; set the account and the partition
in the job scripts to those of your cluster. The tabular data sets are loaded at run time by shapiq's
benchmark loader; the text and image experiments download a sentiment data set, photographs and
pretrained models from the Hugging Face hub at run time. Some later analyses read the result files of
earlier items (for example, every item scored after the shift reads `rev/R_shift`); the docstring at
the top of each script names its inputs and outputs.

## Library versions

The tree and black-box benchmarks and the further items that call the rules ran with the frozen copy
in `experiments/vendor/shapcub`: the modules `designs`, `games`, `rules`, `shapiq_compat` and `theory`
of shapcub 0.1.0, which are identical to those of shapcub 0.2.0. The runners import the frozen copy first
and refuse to run if its content hash (`af742c1644a51ec9`, also in `experiments/vendor/SHAPCUB_SNAPSHOT_HASH`)
differs (`E3_ALLOW_UNFROZEN=1` overrides the check of `e3_blackbox.py`). The raw result files record the
hash `85da15a787013c7a`: the same code, with one docstring sentence of `rules.hermite` worded differently. The text and image experiments
(items F and Y) used the media layer of shapcub 0.2.0, installed from `requirements.txt`.

Practical points:

- Item B's `results_shift/analyze_shift.py` reads the coalition tables of the black-box benchmark's
  cache (`experiments/run_e3.sh` creates it); with `--reuse-tables` it reads the per-game values of
  `results_shift/games_tables.csv` from B's raw-results archive instead.
- The validation records that the runners and analyses check before they start are included:
  `experiments/rev/A_design_weights/validation/`, `experiments/rev/D_baselines_large/polyshap_validation/`
  and `experiments/rev/shared/validation/` (the kADD-SHAP kernel solver).
- Item J's analysis reads the closed-form predictions that `python experiments/rev/J_controlled_games/predict.py`
  writes (they are also in J's raw-results archive).
- Items F, J (warning check), P and Y import the current library from a `shapcub/` folder at the
  repository root and check that they do; put the package folder of shapcub 0.2.0 there, for example
  `git clone --branch v0.2.0 https://github.com/gon-uri/shapcub ../shapcub && ln -s ../shapcub/shapcub shapcub`.
- The image games of item F (F2) read three CC0 photographs from Wikimedia Commons, the 1280-pixel
  renditions of `File:Ehrenbach,_two_cats,_one_stretching.jpg`, `File:Two_DHS_cats_resting_on_a_chair.jpg`
  and `File:Two_dogs,_staffordshire_bull_terriers.jpg`, saved as `cats_ehrenbach.jpg`, `cats_chair.jpg`
  and `staffordshire_dogs.jpg` in `experiments/rev/F_media/data/photos/`.
- Item I lists its units of tiers A, B and C after the timing-calibration units P have run and
  `experiments/rev/I_gp/decide_pilot.py --source cluster` has written their decision (the decision of the
  runs is in I's raw-results archive).
- LightGBM (OddSHAP's surrogate) needs the OpenMP library, as xgboost does (see Installation).

## Tests

Each experiment folder has its tests; run them one folder at a time from the repository root,
for example `python -m pytest experiments/rev/G_noise/tests`. Tests that need the raw result files,
caches or prepared inputs (see "Raw result files") are reported as skipped, naming the
missing file. The tests of items F, J (warning check), P and Y need the `shapcub/` folder at the
repository root (see "Library versions"). One test of item F (`test_v1_methods_loop_reproduces_e3`) needs the black-box
benchmark's table cache, which `experiments/run_e3.sh` creates, and fails without it.

## Hardware and run time

As documented in the run scripts:

- Tree benchmark (`run_e2.sh`, 1,200 games): about 25 core-hours on a laptop CPU, 5 to 7.5 hours of
  wall time with 5 to 7 workers; up to about 4.6 GB for one OddSHAP call at 101 features, about 17 GB
  at the peak with 5 workers.
- Black-box benchmark (`run_e3.sh`, 600 games): about 1.8 core-hours, 20 to 45 minutes with 4 to 7
  workers, under 0.85 GB per worker.
- Cluster items: Slurm jobs on whole 32-core CPU nodes with a 24-hour limit per job; the cost table
  of item K ran as one sequential job on one exclusive node (at most 72 hours of node time).
- ShaplEIG (item I): each call is limited to 3,600 seconds.
- Text and image games (items F and Y): GPU jobs on an NVIDIA RTX 2000 and an NVIDIA L40S; the
  enumeration of all coalitions is split into chunks of 16,384 coalitions.

The laptop scripts use macOS's `caffeinate` to keep the machine awake during long runs.

## Raw result files

The raw per-unit result files of the experiments and the tables collected from them (3.0 GB, 8,721
files) are attached to release v1.0 of this repository as one archive per experiment (0.86 GB in total,
from 0.7 MB for item P to 406 MB for item G). To download and unpack them where the scripts expect them:

```bash
bash scripts/fetch_raw_results.sh            # all experiments
bash scripts/fetch_raw_results.sh G_noise    # one experiment (e2, e3 or a folder name of experiments/rev/)
```

The script uses the GitHub CLI (`gh release download`) when it is installed and curl otherwise, and checks
the SHA-256 of each archive before unpacking it. Without the script:

```bash
gh release download v1.0 --repo gon-uri/arrayshap-paper --pattern 'G_noise.tar.gz'
# or: curl -fLO https://github.com/gon-uri/arrayshap-paper/releases/download/v1.0/G_noise.tar.gz
tar -xzf G_noise.tar.gz     # from the repository root
```

Not included: logs and test runs of the runners, the trained-model and coalition-table caches and the
prepared inputs, which the runners rebuild (`experiments/run_e3.sh` for the black-box benchmark's cache,
the `prepare*.py` scripts of the items). The data sets and pretrained models are public and are
downloaded at run time by the experiment code; they are not redistributed here.

## License

The code and the result files are under the MIT license; see [`LICENSE`](LICENSE). The three PDFs in
[`paper/`](paper/) are under the Creative Commons Attribution 4.0 license (CC BY 4.0), as printed on
them.

## How to cite

```bibtex
@misc{uribarri2026price,
  author = {Uribarri, Gonzalo and Matakos, Antonis},
  title  = {The Price of Exact Shapley Values: Lower Bounds by Interaction Order,
            Deterministic Rules, and {ArraySHAP}},
  year   = {2026}
}
```
