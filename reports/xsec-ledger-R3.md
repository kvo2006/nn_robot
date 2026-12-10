# ΣIR²-ledger R3 (второй транш широты) — RUN-20261210-112728-2774950

- **verdict**: `FAIL`
- **canonical**: `True`
- **panel**: `data/reference/xsec_panel/RUN-20261208-xsec1/panel.parquet`
- **tier**: `liquid`  **hold**=5  **cost_one_way**=0.0007
- **git_sha** 2774950 / generated 2026-12-10T11:27:28.241379+00:00
- **deterministic_payload_sha256**: `90975db7fb3b2a639af71c65f561927e46d3c7f28764292a71cddf25b1c35070`
- **test read but never used days**: 412
- **front_calendar**: `data/reference/front_v2/RUN-20261201-062645-b199927/front_calendar.parquet`
- **daily_lake**: `data/raw/moex_iss_v3/RUN-20261202-114407-209a008/daily`

## Паспорт сигналов (7 бп, прямой счёт месячных сумм)
| sig | mech sign | train netIR | val netIR | train rankIC (t) | val rankIC (t) | train mono | val mono | gross bps/d | turn/d | \|IR\|≥0.30 | select |
|---|---|---|---|---|---|---|---|---|---|---|---|
| rate_load | - | -0.102 | -0.483 | 0.0033(t 0.51) | -0.0014(t -0.2) | -0.333 | -0.297 | +0.350 | 0.2573 | – | – |
| fx_load | + | -0.336 | +0.256 | 0.0003(t 0.05) | 0.0132(t 1.53) | -0.370 | +0.733 | -2.030 | 0.2599 | – | – |
| fut_load | + | -0.300 | -0.044 | -0.0124(t -2.04) | -0.0024(t -0.31) | -0.442 | +0.745 | -1.340 | 0.2552 | – | – |
| oil_load | + | -0.203 | +0.262 | -0.0072(t -1.18) | 0.008(t 1.2) | -0.176 | +0.515 | -0.410 | 0.2572 | – | – |
| size_small | - | +0.266 | +0.065 | -0.0053(t -0.88) | -0.0008(t -0.11) | +0.855 | +0.115 | +3.460 | 0.0501 | – | – |

## cost-ladder (net IR/mo по прямым месячным суммам)
| sig | seg | 7bp | 5bp | 3bp | 2bp | 1bp | 0bp |
|---|---|---|---|---|---|---|---|
| rate_load | train | -0.102 | -0.0657 | -0.0294 | -0.0113 | 0.0069 | 0.0251 |
| rate_load | val | -0.4828 | -0.4155 | -0.3479 | -0.314 | -0.2801 | -0.2462 |
| fx_load | train | -0.3361 | -0.2915 | -0.2466 | -0.2241 | -0.2015 | -0.1788 |
| fx_load | val | 0.2558 | 0.2912 | 0.3259 | 0.343 | 0.3598 | 0.3765 |
| fut_load | train | -0.3005 | -0.2511 | -0.2018 | -0.1772 | -0.1526 | -0.1281 |
| fut_load | val | -0.044 | 0.0248 | 0.0937 | 0.1283 | 0.1629 | 0.1975 |
| oil_load | train | -0.2028 | -0.1555 | -0.1082 | -0.0845 | -0.0609 | -0.0373 |
| oil_load | val | 0.2615 | 0.3204 | 0.3794 | 0.409 | 0.4385 | 0.468 |
| size_small | train | 0.266 | 0.2746 | 0.2832 | 0.2875 | 0.2918 | 0.296 |
| size_small | val | 0.0648 | 0.0724 | 0.08 | 0.0838 | 0.0876 | 0.0914 |

## yearly net IR (по календарным годам, @7 бп)
| sig | seg | годы (net IR/мес) |
|---|---|---|
| rate_load | train | 2019:0.0113 2020:-0.4422 2021:-0.16 2022:0.0374 2023:-0.0043 |
| rate_load | val | 2023:0.2614 2024:-0.4209 2025:-1.1143 |
| fx_load | train | 2019:3.4257 2020:-0.3595 2021:-0.8005 2022:0.1876 2023:-0.3939 |
| fx_load | val | 2023:0.4357 2024:0.2021 2025:- |
| fut_load | train | 2019:-0.4871 2020:-0.428 2021:-0.331 2022:-0.3101 2023:-0.0263 |
| fut_load | val | 2023:-0.1419 2024:-0.0701 2025:0.2672 |
| oil_load | train | 2019:-1.7841 2020:-0.386 2021:-0.3733 2022:0.0078 2023:-0.1047 |
| oil_load | val | 2023:0.7147 2024:0.3598 2025:-0.658 |
| size_small | train | 2019:1.261 2020:-0.3356 2021:0.5995 2022:-0.0985 2023:0.6898 |
| size_small | val | 2023:-0.1405 2024:0.2131 2025:-0.2951 |

## CPCV (6 contiguous train folds, purge 11 / embargo 5, @7bp)
| sig | mean_net_ir | n_positive | stability_ok |
|---|---|---|---|
| rate_load | -0.1124 | 3 | False |
| fx_load | -0.2789 | 2 | False |
| fut_load | -0.2883 | 1 | False |
| oil_load | -0.2032 | 1 | False |
| size_small | 0.2274 | 4 | True |

## ρ̄ — r3-only
- names: ['rate_load', 'fx_load', 'fut_load', 'oil_load', 'size_small'], **ρ̄ = 0.007642**, n_common_days = 1038
- note: Pearson corr of daily rank-IC, 5 components


## ρ̄ — r3 + lowturn
- names: ['rate_load', 'fx_load', 'fut_load', 'oil_load', 'size_small', 'lowturn'], **ρ̄ = 0.006169**, n_common_days = 1038
- note: Pearson corr of daily rank-IC, 6 components


## ρ̄ — r3 + 6-F2-книга
- names: ['rate_load', 'fx_load', 'fut_load', 'oil_load', 'size_small', 'lowturn', 'month_end', 'maxret_20', 'low_vol', 'res_mom', 'mom_12_1'], **ρ̄ = 0.012918**, n_common_days = 151
- note: Pearson corr of daily rank-IC, 11 components


## Отбор (план §8, net IR_c ≥ +0.30 в обоих сегментах, @7 бп)
- selected (signed, 0): []
- abs-ge-0.30 (report): []
- avg net IR_c (train/val): None / None (train-only @7 бп)
- gate bits: {"n_abs_ge_2": false, "avg_selected_ge_030": false, "rho_le_015": true}
- **gate_pass** = `False`


## Проекция IR_p (§1)
- формула: IR_p = IR_c·√(n/(1+(n−1)ρ̄))
- n=0 (selected), ρ̄_used=0.012918 (r3+book)
- **IR_p(train)**=None  **IR_p(val)**=None  **conserv(min)**=`None`


## Бюджет §10 (@3 бп, val)
- R3-tranche audit: avg IR_c 0.0 → IR_p 0.0 → 0.0 %/кв (n=1, ρ̄=0.012918)
- existing-book reference (F2): avg 0.0953 → 2.09 %/кв, required_avg_ir 0.34624808773479165, gap 333%
- book reconstruction (this run, 6 components @3 бп): avg 0.09533333333333333 (rel-diff 0.035% vs F2 0.0953, tol 2%) → recon_ok=True
- combined (book + R3 selected): n=6, avg 0.0953 → IR_p 0.2263 → **2.5 %/кв**, required 0.3462 (gap 263.2%) → target_met=False
- 14-position target: avg 0.3332 (= required_avg_ir(14, 0.10))


## Покрытие (coverage-holes регистрируются, не ошибка)
- rate_load: days-with-data train 1092/1925, val 412/412, non-NaN cells 426307
- fx_load: days-with-data train 1092/1925, val 254/412, non-NaN cells 319442
- fut_load: days-with-data train 1088/1925, val 412/412, non-NaN cells 425106
- oil_load: days-with-data train 1344/1925, val 412/412, non-NaN cells 463857
- size_small: days-with-data train 1925/1925, val 412/412, non-NaN cells 717489
