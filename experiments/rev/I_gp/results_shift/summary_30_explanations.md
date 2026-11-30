# Item I on 30 explanations

Convention P (every method shifted; verdict by the bootstrap interval of the median). d_H = median over explanations of log10(nmse ShaplEIG / nmse hybrid), both clipped at 1e-16; 95 % percentile-bootstrap interval of the median (item I's own bootstrap, from table_gp_P.csv). Relative error = sqrt(median nmse) on the explanations where ShaplEIG has a value. The columns and counts marked "10 expl." or "10 explanations" give the outcome on explanations 0-9 alone.

## Unit files

- 450 files, 450 rows, 15 settings, one row per file: True, explanations 0-29 in every setting: True; method ['ShaplEIG'].
- Status: {'ok': 442, 'timeout>3600s': 8}. Hosts: {'laptop-darwin-arm64': 274, 'cluster-cpu-04': 176}.
- Calls at the 3600 s limit: 8, all on the cluster (8); in explanations 0-9: 2, in 10-29: 6.
- Missing values: a call at the limit has no estimate; analyze.py and analyze_shift.py compare on the explanations where ShaplEIG has a value. analyze.py marks a setting incomplete when more than 3 calls failed (adult poly3, 5 failed, is marked; it is a polynomial control and not in the headline count) and reports d_H with the failed calls as losses of ShaplEIG.

| setting | ok / at limit (explanations) | laptop / cluster calls |
|---|---|---|
| bike network | 30 / 0 | 20 / 10 |
| bike kNN | 30 / 0 | 20 / 10 |
| bike SVM | 30 / 0 | 20 / 10 |
| bike poly2 | 30 / 0 | 20 / 10 |
| bike poly3 | 29 / 1 (19) | 18 / 12 |
| adult network | 30 / 0 | 20 / 10 |
| adult kNN | 30 / 0 | 20 / 10 |
| adult SVM | 28 / 2 (0 17) | 11 / 19 |
| adult poly2 | 30 / 0 | 20 / 10 |
| adult poly3 | 25 / 5 (0 15 16 17 20) | 8 / 22 |
| breast network | 30 / 0 | 20 / 10 |
| breast kNN | 30 / 0 | 20 / 10 |
| breast SVM | 30 / 0 | 19 / 11 |
| breast poly2 | 30 / 0 | 20 / 10 |
| breast poly3 | 30 / 0 | 18 / 12 |

## The 9 settings outside the class

| setting | k with value | at limit | rel. error hybrid | rel. error ShaplEIG | d_H [95 %] | ratio | outcome | hybrid smaller | outcome, 10 expl. (d_H [95 %]) |
|---|---|---|---|---|---|---|---|---|---|
| bike network | 30 | 0 | 0.712 % | 0.927 % | 0.23 [0.17, 0.39] | 1.7 | better | 25/30 | better (0.21 [0.07, 0.43], k=10) |
| bike kNN | 30 | 0 | 1.38 % | 1.53 % | 0.07 [0.00, 0.28] | 1.17 | better | 20/30 | not distinguished (0.07 [-0.04, 0.33], k=10) |
| bike SVM | 30 | 0 | 0.0504 % | 0.133 % | 0.75 [0.71, 0.89] | 5.67 | better | 30/30 | better (0.81 [0.61, 0.93], k=10) |
| adult network | 30 | 0 | 2.4 % | 2.76 % | 0.08 [-0.05, 0.22] | 1.2 | not distinguished | 19/30 | not distinguished (0.19 [-0.00, 0.44], k=10) |
| adult kNN | 30 | 0 | 1.48 % | 1.77 % | 0.17 [0.05, 0.25] | 1.49 | better | 22/30 | not distinguished (0.13 [-0.09, 0.26], k=10) |
| adult SVM | 28 | 2 | 0.0256 % | 0.124 % | 1.42 [0.99, 1.77] | 26.2 | better | 28/28 | better (1.77 [0.86, 1.92], k=9) |
| breast network | 30 | 0 | 2.54 % | 2.87 % | 0.03 [-0.03, 0.20] | 1.07 | not distinguished | 17/30 | not distinguished (0.01 [-0.13, 0.30], k=10) |
| breast kNN | 30 | 0 | 2.9 % | 3.6 % | 0.17 [0.03, 0.23] | 1.49 | better | 23/30 | better (0.24 [0.18, 0.44], k=10) |
| breast SVM | 30 | 0 | 0.0161 % | 0.162 % | 2.05 [1.79, 2.25] | 111 | better | 30/30 | better (2.04 [1.89, 2.25], k=10) |

## The 6 polynomial controls (inside the class)

| setting | k with value | at limit | rel. error hybrid | rel. error ShaplEIG | d_H [95 %] | ratio | outcome | hybrid smaller | outcome, 10 expl. (d_H [95 %]) |
|---|---|---|---|---|---|---|---|---|---|
| bike poly2 | 30 | 0 | 1.05e-13 % | 0.000102 % | ≥ 4.01 [3.72, 4.20] | ≥ 1.03e+04 | better | 30/30 | better (3.96 [3.69, 4.30], k=10) |
| bike poly3 | 29 | 1 | 5.49e-14 % | 0.042 % | ≥ 9.25 [8.73, 9.45] | ≥ 1.77e+09 | better | 29/29 | better (9.32 [8.38, 9.89], k=10) |
| adult poly2 | 30 | 0 | 7.28e-14 % | 9.4e-05 % | ≥ 3.95 [3.73, 4.07] | ≥ 8.83e+03 | better | 30/30 | better (3.84 [3.58, 4.06], k=10) |
| adult poly3 | 25 | 5 | 4.56e-14 % | 0.294 % | ≥ 10.94 [10.62, 11.09] | ≥ 8.63e+10 | better | 25/25 | better (10.81 [9.76, 11.09], k=9) |
| breast poly2 | 30 | 0 | 9.26e-14 % | 0.000524 % | ≥ 5.38 [4.71, 6.00] | ≥ 2.39e+05 | better | 30/30 | better (5.26 [4.52, 5.96], k=10) |
| breast poly3 | 30 | 0 | 4.93e-14 % | 1.58 % | ≥ 12.40 [12.21, 12.74] | ≥ 2.5e+12 | better | 30/30 | better (12.25 [12.09, 12.79], k=10) |

In the polynomial controls the hybrid is exact (nmse below the 1e-16 floor), so d_H is a lower bound (≥) and ShaplEIG can at most tie it on an explanation.

Dependence on the bootstrap's random seed (P, 9 settings outside the class): the same per-explanation d, 200 bootstrap seeds of 2000 resamples each; share of seeds giving the verdict above, and range over seeds of the share of resampled medians at or below 0 (the verdict 'better' needs it below 2.5 %).

| setting | outcome | seeds with same verdict | share of medians ≤ 0 |
|---|---|---|---|
| bike network | better | 100 % | 0.0-0.1 % |
| bike kNN | better | 71 % | 1.5-3.4 % |
| bike SVM | better | 100 % | 0.0-0.0 % |
| adult network | not distinguished | 100 % | 6.2-9.6 % |
| adult kNN | better | 100 % | 0.1-0.9 % |
| adult SVM | better | 100 % | 0.0-0.0 % |
| breast network | not distinguished | 100 % | 16.2-20.6 % |
| breast kNN | better | 100 % | 0.0-0.4 % |
| breast SVM | better | 100 % | 0.0-0.0 % |

- Verdicts that a different bootstrap seed changes in more than 5 % of seeds: bike kNN (better in 71 % of seeds, otherwise not distinguished).

## Counts

- 9 settings outside the class, hybrid against ShaplEIG (P): better 7, not distinguished 2, worse 0 (10 explanations: better 5, not distinguished 4, worse 0).
- Settings where the hybrid is not better (P): adult network (not distinguished), breast network (not distinguished).
- Verdicts that differ between explanations 0-9 and all 30 (P; 0-9 → 30): bike kNN: not distinguished → better; adult kNN: not distinguished → better.
- The same under raw scoring (not the paper's convention, for the record): breast kNN: not distinguished → worse.
- 26 tabular settings outside the class, ShaplEIG among the baselines (P; count_26.csv): better 24, not distinguished 2, worse 0 (10 explanations: 22 / 4 / 0).
- 26 tabular settings outside the class, ShaplEIG among the baselines (raw; count_26.csv): better 21, not distinguished 4, worse 1 (10 explanations: 21 / 5 / 0).
  Not better under P: e3__adult_census__mlp, e3__breast_cancer__mlp.

## ShaplEIG against the best other baseline (P; d_B = median log10(nmse ShaplEIG / nmse best other), negative: ShaplEIG more accurate)

| setting | best other | d_B [95 %] | verdict | verdict, 10 expl. |
|---|---|---|---|---|
| bike network | OddSHAP-eta5 | -0.86 [-1.00, -0.73] | ShaplEIG better | ShaplEIG better |
| bike kNN | OddSHAP-eta5 | -0.62 [-0.78, -0.55] | ShaplEIG better | ShaplEIG better |
| bike SVM | kADDSHAP-3 | -0.89 [-1.06, -0.75] | ShaplEIG better | ShaplEIG better |
| bike poly2 | PermutationAntithetic | 4.01 [3.71, 4.20] | best baseline better | best baseline better |
| bike poly3 | kADDSHAP-3 | 9.25 [8.73, 9.45] | best baseline better | best baseline better |
| adult network | OddSHAP | -0.77 [-0.84, -0.67] | ShaplEIG better | ShaplEIG better |
| adult kNN | OddSHAP-eta5 | -0.73 [-0.83, -0.63] | ShaplEIG better | ShaplEIG better |
| adult SVM | kADDSHAP-3 | -0.43 [-0.64, 0.00] | not distinguished | not distinguished |
| adult poly2 | PermutationAntithetic | 3.95 [3.71, 4.08] | best baseline better | best baseline better |
| adult poly3 | kADDSHAP-3 | 10.94 [10.62, 11.09] | best baseline better | best baseline better |
| breast network | OddSHAP | -0.42 [-0.50, -0.32] | ShaplEIG better | ShaplEIG better |
| breast kNN | OddSHAP | -0.46 [-0.52, -0.39] | ShaplEIG better | ShaplEIG better |
| breast SVM | kADDSHAP-3 | -0.89 [-1.21, -0.79] | ShaplEIG better | ShaplEIG better |
| breast poly2 | PermutationAntithetic | 5.38 [4.71, 6.00] | best baseline better | best baseline better |
| breast poly3 | kADDSHAP-3 | 12.40 [12.21, 12.77] | best baseline better | best baseline better |

- ShaplEIG has the lowest median nmse of all baselines on its own explanations (P) in 9 of 15 settings: adult kNN, adult network, adult SVM, bike kNN, bike network, bike SVM, breast kNN, breast network, breast SVM; not in: adult poly2 (best PermutationAntithetic, rank 10), adult poly3 (best kADDSHAP-3, rank 2), bike poly2 (best PermutationAntithetic, rank 10), bike poly3 (best kADDSHAP-3, rank 2), breast poly2 (best PermutationAntithetic, rank 10), breast poly3 (best kADDSHAP-3, rank 2).
- Factor by which ShaplEIG is more accurate than the best other baseline, 9 settings outside the class: 2.61-7.78 as 10^(-d_B) (the median paired ratio); 1.95-7.69 as the ratio of the two median nmse on ShaplEIG's explanations. Per setting (10^(-d_B) / ratio of medians): bike network 7.20 / 6.98; bike kNN 4.18 / 5.13; bike SVM 7.70 / 7.69; adult network 5.92 / 5.53; adult kNN 5.40 / 4.90; adult SVM 2.68 / 1.95; breast network 2.61 / 3.16; breast kNN 2.90 / 2.41; breast SVM 7.78 / 7.52.

## Seconds per call (ShaplEIG: ok calls on the cluster only; hybrid: stored E3 seconds on the same games)

- ShaplEIG, all 168 cluster ok calls: median 690 s, range 160-3598 s; plus 8 cluster calls stopped at 3600 s. Hybrid on the 450 games: median 0.000372 s, range 0.00032-0.0012 s; ratio of medians 1855715.
- The cluster calls are explanations 0-9 (all ran there; 148 ok: median 614 s, range 160-3598 s) plus 20 calls of explanations 10-29 that had reached the limit on the shared laptop and were run there (median 2464 s, range 1377-3573 s); these calls were selected for being slow, so medians that include them lean upward. Both methods are timed by common.run_call around the estimator on the same tabulated games, where a model evaluation is a table look-up (ShaplEIG's seconds_eval: median 0.016 s per call); the hybrid's seconds are the stored E3 values of the benchmark run.
- The unselected figure is explanations 0-9 on the cluster (median 614 s); the overall cluster median includes these slow calls and leaves out the 8 calls stopped at the limit and the 274 laptop calls (the laptop was shared, so its wall-clock seconds are not reported: one laptop ok call took 3597 s wall clock against 1892 s CPU).
- Calls at the limit are not random: 7 of the 8 are adult (n = 14) poly3 or SVM; the rest: bike poly3 explanation 19; and 7 ok calls took more than 3300 s: adult poly3 explanation 4 (3598 s, cluster), adult poly3 explanation 24 (3348 s, cluster), adult poly3 explanation 29 (3318 s, cluster), adult SVM explanation 8 (3329 s, cluster), adult SVM explanation 16 (3573 s, cluster), adult SVM explanation 29 (3371 s, cluster), bike poly3 explanation 22 (3597 s, laptop). A slightly shorter limit would have removed more of the hardest games from the same settings; the bounds below cover the calls that did hit it.
- n = 12: 51 cluster ok calls, median 309 s, range 160-3197 s.
- n = 14: 64 cluster ok calls, median 1011 s, range 311-3598 s.
- n = 16: 53 cluster ok calls, median 891 s, range 414-2673 s.

| setting | cluster ok calls | median s | range s | hybrid median s |
|---|---|---|---|---|
| bike network | 10 | 218 | 166-437 | 0.00034 |
| bike kNN | 10 | 202 | 177-340 | 0.00034 |
| bike SVM | 10 | 235 | 160-464 | 0.00033 |
| bike poly2 | 10 | 550 | 430-1025 | 0.00034 |
| bike poly3 | 11 | 688 | 497-3197 | 0.00034 |
| adult network | 10 | 477 | 311-1344 | 0.00038 |
| adult kNN | 10 | 567 | 328-1014 | 0.00037 |
| adult SVM | 17 | 1808 | 494-3573 | 0.00035 |
| adult poly2 | 10 | 816 | 488-1386 | 0.00037 |
| adult poly3 | 17 | 2093 | 345-3598 | 0.00037 |
| breast network | 10 | 926 | 437-1215 | 0.00044 |
| breast kNN | 10 | 695 | 414-1462 | 0.00041 |
| breast SVM | 11 | 785 | 545-2610 | 0.00039 |
| breast poly2 | 10 | 1446 | 1037-1617 | 0.00042 |
| breast poly3 | 12 | 586 | 451-2673 | 0.00041 |

## Calls at the limit: bounds

Each failed explanation added as a ShaplEIG win (d = -50) or as a hybrid win (d = +50); same bootstrap of the median (2000 resamples, seed 20261118). Hybrid rank on the failed explanations: rank of its nmse among the 30 (1 = smallest).

| setting | at limit | outcome as analysed | if ShaplEIG wins them | if the hybrid wins them | hybrid rank on failed |
|---|---|---|---|---|---|
| bike poly3 | 1 | better (9.25) | better (9.22 [8.49, 9.40]) | better (9.26 [8.73, 9.59]) | n/a (hybrid exact) |
| adult SVM | 2 | better (1.42) | better (1.34 [0.90, 1.70]) | better (1.45 [1.07, 1.85]) | 25 7 |
| adult poly3 | 5 | better (10.94) | better (10.81 [10.40, 11.05]) | better (11.05 [10.81, 11.21]) | n/a (hybrid exact) |

- The outcome is the same under both bounds in every affected setting: True.

Everything rests on one ShaplEIG seed per explanation (seed = explanation).
