# Passive-fill edge report — RUN-20261209-203040-de6326f

- run: `RUN-20261209-203040-de6326f` (git `de6326f`)
- verdict: **FAIL**
- deterministic_payload_sha256: `2607e536a1e6066d52f80557496aa7f0d2dc088e18bde362ba3f4763c43281ec`

## Universe
- shares (coverage >= 0.95): 142 selected / 300 total; 47 excluded (no valid h)
- futures group: 523 contracts (report-only)

## Split (union 1m day calendar)
- train 1495 / val 319 / test 319 days; val_start 2024-12-24, test_start 2025-12-26
- test days never loaded; audit `n_test_days_never_loaded` = 319, bars dropped = 29328135

## Per-tier edge (mean bp/fill)

| tier | segment | n_fills | fill_rate | edge bp | CI | saved bp | as bp | h bp | sleeve IR |
|---|---|---|---|---|---|---|---|---|---|
| narrow | train | 10186667 | 0.473559 | -1.273321 | [-1.392154, -1.174067] | -1.215929 | 0.057392 | 2.963202 | -1.158598 |
| narrow | val | 2921753 | 0.438308 | -1.47069 | [-1.618726, -1.333939] | -1.543025 | -0.072334 | 3.005848 | -1.808398 |
| mid | train | 9456263 | 0.488365 | -1.34246 | [-1.471955, -1.233612] | -1.22365 | 0.11881 | 3.124231 | -1.147189 |
| mid | val | 3008568 | 0.457604 | -1.58043 | [-1.732335, -1.437667] | -1.534253 | 0.046177 | 2.745277 | -1.738916 |
| wide | train | 7476473 | 0.467663 | -1.495606 | [-1.635923, -1.383003] | -1.36725 | 0.128356 | 3.131447 | -1.095584 |
| wide | val | 2896889 | 0.437437 | -1.605423 | [-1.74989, -1.465707] | -1.582393 | 0.02303 | 2.926291 | -1.967906 |
| futures | train | 9823991 | 0.51231 | -2.001152 | [-2.134668, -1.885121] | -1.88312 | 0.118032 | 1.647497 | -1.52639 |
| futures | val | 2238161 | 0.504651 | -2.087849 | [-2.200624, -1.984504] | -1.855445 | 0.232404 | 1.378846 | -2.354613 |

## Gate (wide tier)
- bits:
- `train_edge_ge_165`=False; `train_n_ge_5000`=True; `val_edge_ge_05`=False; `train_edge_ge_10`=False; `train_n_ge_20`=True; `val_edge_gt_0`=False
- verdict: **FAIL**
- ir_equiv_lowturn(train) = -0.05011

R4 passive execution (PLAN §4.4/§5 F3). Gate on the wide tier (names with the widest PIT half-spreads). Futures/narrow/mid report-only. corr-to-F2 and book level IR are measured at wave F2; standalone sleeve IR reported as fill-level income only.
