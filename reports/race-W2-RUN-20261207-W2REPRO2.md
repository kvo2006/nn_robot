# W2 race side (classifier-primary) — RUN-20261207-W2REPRO2

- predictions.parquet SHA256: `30be70e58e335f661cc3d446b62ca0b25789186932a9fba8872b4d1fa60bf7f8`
- git SHA: `47d4969` · config: `configs\train_w2_race.yaml`
- pairs / covered / train-T / val-T: 10883 / 10883 / 6494 / 1557
- features: 37 (C, K, X, E, saw)

## M3 population (report)

- n_T (val T-either) = **1557**; n_tie = 0 (definitional), n_cens = 0
- n_excl_neither (chop+none) = 557; n_excl_both = 0
- row-level train+val adm: n_tie_rows = 104, n_bothcens_rows = 5 (pinned bcens ref = 10; pinned tie 267 includes the test-only rows — construction check, test not evaluated)

## Gate (T-20261206-09, amended)

| criterion | value | target | ok |
|---|---|---|---|
| accuracy | 0.4978 | >= 0.53 | False |
| 95% day-CI LB | 0.4616 | > 0.50 | False |
| acc_naive (coin) | 0.5042 (side +1) | fair 0.5 / pinned ref 0.5358 | — |
| dL | -0.0127 | >= 0.05 | False |
| within-day null p | 0.214 | <= 0.05 | False |
| WFCV | 5/5 | >= 4/5 | True |

## Max-cell rule null (MED-8, custom)

- observed max-cell: **0.5986** (carry_z_252:lo@0.75); p = 0.005, n_cells = 222, null mean 0.5500 / max 0.5658

## MED-7 economics (report)

- p_composed = 0.4192 (T'_saw 0.8421 x U' 0.4978)
- E[r|win] = +1.650R, E[r|lose] = -1.011R, EV_model_measured = +0.3137R, N_min = 23.9/мес

## Judge (val, threshold, cap 10/мес, c_R<=0.10, t1_ts, cluster=family)

- n = 2114, n_selected = 93, rate = 9.91/мес
- precision = 0.3441, Wilson LB = 0.2554
- EV_net = -0.1104R, AUC-PR = 0.3829
- baseline always_long = 0.3344, random@k = 0.3344 ± 0.0380

- stress: x1.5 EV = -0.1698R, x2 EV = -0.1011R

**VERDICT: FAIL**

