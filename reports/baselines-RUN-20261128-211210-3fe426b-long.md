# Baseline comparison (validation = only step-8 OOS window; test untouched)

| policy | candidates | trades | hit | Wilson LB | PF_net | exp_R | maxDD % |
|---|---|---|---|---|---|---|---|
| step7/always_long | None | 78 | 0.0000 | 0.0000 | 0.6967 | -0.0926 | -2.51 |
| step7/momentum | None | 38 | 0.0000 | 0.0000 | 0.8430 | -0.0455 | -0.64 |
| step7/random_seed0 | None | 29 | 0.0000 | 0.0000 | 0.7774 | -0.0948 | -0.50 |
| step7/random_seed1 | None | 20 | 0.0000 | -0.0000 | 0.6976 | -0.0754 | -0.68 |
| step7/random_seed2 | None | 24 | 0.0000 | 0.0000 | 0.5749 | -0.1372 | -1.08 |
| step7/random_seed3 | None | 23 | 0.0000 | -0.0000 | 0.8797 | -0.0321 | -0.46 |
| step7/random_seed4 | None | 21 | 0.0476 | 0.0085 | 1.2153 | 0.0261 | -0.21 |
| model/logit/val | 3243 | 14 | 0.0000 | 0.0000 | 0.1346 | -0.3507 | -1.44 |
| model/logit/train+val | 3243 | 77 | 0.0390 | 0.0133 | 0.7746 | -0.0790 | -1.68 |
| model/xgb/val | 3243 | 16 | 0.0000 | 0.0000 | 0.8684 | -0.0236 | -0.45 |
| model/xgb/train+val | 3243 | 50 | 0.0800 | 0.0315 | 1.8929 | 0.1463 | 0.00 |

Notes: step-7 rows use their own ``val`` segment metrics; model rows use
the calibrated daily-channel threshold and the same engine skip logic.
``val`` is the only out-of-sample window at step 8 (the model saw train);
test is excluded from every model run (ADR-0012). n_candidates for step-7
rows lives in their own reports (the val candidate count differs).
