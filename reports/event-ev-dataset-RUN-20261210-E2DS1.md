# E2 event dataset

- run_id: `RUN-20261210-E2DS1` (git b767ed4f7d5101133d67fec9f3cf52f193ac41e1)
- version: ev-e2-ds-1
- payload sha256: `3e72bfc4db7c3bff37a0e0f58f152f11f21b076b215547fc4e633852e687b17e`
- n_trainval: 784 (seg {'train': 574, 'val': 210})
- n_costed: 780 / n_costed+entry: 780

## Слепой anchor (тот же движок first-passage, все costed)

| combo | n | EV (net R) | hit | R_train | R_val |
|---|---|---|---|---|---|
| `b1.0_main` | 780 | 0.121 | 0.3885 | 0.1299 | 0.0967 |
| `b1.0_eve` | 602 | 0.1262 | 0.5033 | 0.1337 | 0.1086 |
| `b1.5_main` | 780 | 0.1791 | 0.2513 | 0.1919 | 0.1444 |
| `b1.5_eve` | 526 | 0.1274 | 0.3726 | 0.1204 | 0.1417 |
