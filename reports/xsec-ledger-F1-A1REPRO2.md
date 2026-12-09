# ΣIR²-ledger F1 (зоопарк) — F1-A1REPRO2

- **verdict**: `zoo insufficient, R4 main`
- **canonical**: `True`
- **panel**: `data/reference/xsec_panel/RUN-20261208-xsec1/panel.parquet`
- **tier**: `liquid`  **hold**=5  **cost_one_way**=0.0007
- **git_sha** d46042b / generated 2026-12-09T16:44:36.052819+00:00
- **deterministic_payload_sha256**: `3b82848c9484d14cabd381bcd171ba69cbbf49fe281918a5c365f0f3aa66eb8f`
- **test read but never used days**: 412
- **dividends_source**: `D:\Projects\nn_robot\data\raw\dividends\RUN-20261209-153338-86195cf\dividends.parquet`

## Паспорт сигналов (7 бп, прямой счёт месячных сумм)
| sig | train netIR | val netIR | train rankIC (t) | val rankIC (t) | train mono | val mono | gross bps/d | turn/d | select |
|---|---|---|---|---|---|---|---|---|---|
| amihud | -0.537 | -0.412 | 0.0037(t 0.63) | -0.0045(t -0.62) | +0.576 | +0.067 | -1.10 | 0.3238 | – |
| rev_5 | -0.403 | -0.717 | 0.0009(t 0.13) | 0.0085(t 1.05) | -0.806 | -0.321 | -2.92 | 0.3391 | – |
| rev_1_oc | -0.561 | -0.629 | 0.012(t 1.79) | 0.0382(t 5.0) | -0.685 | +0.358 | -1.49 | 0.3283 | – |
| maxret_20 | -0.229 | +0.160 | -0.0042(t -0.69) | 0.014(t 2.12) | -0.612 | +0.418 | -1.12 | 0.2572 | – |
| mom_12_1 | -0.079 | -0.184 | -0.0029(t -0.47) | -0.0057(t -0.74) | +0.333 | -0.212 | +0.67 | 0.2580 | – |
| mom_3_1 | -0.167 | -0.516 | 0.0021(t 0.36) | -0.0139(t -1.94) | +0.418 | -0.552 | +0.17 | 0.2557 | – |
| low_vol | -0.248 | +0.139 | 0.0087(t 1.41) | 0.0193(t 2.69) | -0.297 | +0.527 | -0.73 | 0.2651 | – |
| res_mom | -0.066 | -0.111 | -0.0015(t -0.24) | 0.0054(t 0.7) | +0.273 | +0.418 | +0.91 | 0.2598 | – |
| month_end | +0.006 | -0.183 | 0.0063(t 0.34) | -0.0003(t -0.01) | -0.067 | +0.321 | +1.24 | 0.1691 | – |
| div_yield | -0.533 | -0.559 | -0.0134(t -1.81) | 0.0018(t 0.18) | -0.782 | -0.224 | -6.68 | 0.2557 | – |
| ex_date | - | - | nan(t None) | nan(t None) | +nan | +nan | +0.00 | 0.0000 | – |

## cost-ladder (net IR/mo по прямым месячным суммам)
| sig | seg | 7bp | 5bp | 3bp | 2bp | 1bp | 0bp |
|---|---|---|---|---|---|---|---|
| amihud | train | -0.537 | -0.4364 | -0.3342 | -0.2826 | -0.2307 | -0.1785 |
| amihud | val | -0.4121 | -0.2612 | -0.1081 | -0.0309 | 0.0467 | 0.1246 |
| rev_5 | train | -0.4031 | -0.3533 | -0.3029 | -0.2775 | -0.2519 | -0.2262 |
| rev_5 | val | -0.7168 | -0.6282 | -0.5388 | -0.4937 | -0.4484 | -0.403 |
| rev_1_oc | train | -0.5615 | -0.4698 | -0.3756 | -0.3275 | -0.2789 | -0.2297 |
| rev_1_oc | val | -0.6291 | -0.4888 | -0.3439 | -0.2699 | -0.1948 | -0.1187 |
| maxret_20 | train | -0.2294 | -0.1897 | -0.1497 | -0.1295 | -0.1093 | -0.089 |
| maxret_20 | val | 0.1599 | 0.2148 | 0.2693 | 0.2964 | 0.3234 | 0.3503 |
| mom_12_1 | train | -0.0793 | -0.0432 | -0.007 | 0.0111 | 0.0292 | 0.0473 |
| mom_12_1 | val | -0.1845 | -0.1465 | -0.1085 | -0.0895 | -0.0704 | -0.0514 |
| mom_3_1 | train | -0.1672 | -0.1143 | -0.0615 | -0.0352 | -0.009 | 0.0173 |
| mom_3_1 | val | -0.5156 | -0.4562 | -0.3969 | -0.3672 | -0.3376 | -0.308 |
| low_vol | train | -0.248 | -0.1979 | -0.1474 | -0.1221 | -0.0966 | -0.0711 |
| low_vol | val | 0.1392 | 0.1847 | 0.23 | 0.2525 | 0.275 | 0.2974 |
| res_mom | train | -0.0656 | -0.0279 | 0.0097 | 0.0286 | 0.0474 | 0.0662 |
| res_mom | val | -0.1106 | -0.0715 | -0.0326 | -0.0132 | 0.0062 | 0.0256 |
| month_end | train | 0.0061 | 0.0447 | 0.0832 | 0.1024 | 0.1216 | 0.1407 |
| month_end | val | -0.1826 | -0.1259 | -0.069 | -0.0404 | -0.0116 | 0.0171 |
| div_yield | train | -0.5333 | -0.5026 | -0.4717 | -0.4561 | -0.4405 | -0.4249 |
| div_yield | val | -0.5589 | -0.5187 | -0.4784 | -0.4582 | -0.438 | -0.4177 |
| ex_date | train | - | - | - | - | - | - |
| ex_date | val | - | - | - | - | - | - |

## CPCV (6 contiguous train folds, purge 11 / embargo 5, @7bp)
| sig | mean_net_ir | n_positive | stability_ok |
|---|---|---|---|
| amihud | -0.557 | 0 | False |
| rev_5 | -0.5677 | 1 | False |
| rev_1_oc | -0.6625 | 0 | False |
| maxret_20 | -0.3997 | 1 | False |
| mom_12_1 | -0.2651 | 3 | False |
| mom_3_1 | -0.2201 | 1 | False |
| low_vol | -0.2789 | 1 | False |
| res_mom | -0.1825 | 3 | False |
| month_end | 0.1325 | 3 | False |
| div_yield | -0.6019 | 0 | False |
| ex_date | None | 0 | False |

## ρ̄ (Pearson corr daily rank-IC, train+val common days)
- names: ['amihud', 'rev_5', 'rev_1_oc', 'maxret_20', 'mom_12_1', 'mom_3_1', 'low_vol', 'res_mom', 'month_end', 'div_yield'], **ρ̄ = 0.04728**, n_common_days = 172
- note: Pearson corr of daily rank-IC, 10 components


## Отбор (гейт PLAN §5 F1, net IR_c ≥ +0.10 в обоих сегментах)
- selected (0): []
- avg net IR_c (train/val): None / None
- gate bits: {"n_ge_10": false, "rho_le_015": true, "avg_ge_025": false, "ir_p_ge_050": false}
- **gate_pass** = `False`


## Проекция IR_p (§1)
- формула: IR_p = IR_c·√(n/(1+(n−1)ρ̄))
- n=0, avg train=None, avg val=None, ρ̄_used=0.04728
- **IR_p(train)**=None  **IR_p(val)**=None
- **IR_p (conserv, min)** = `None`


## Аудит бюджета (§10)
- avg IR_c 0.2234 → IR_p 0.5513 → **2.0121 %/мес = 6.16 %/кв**
- required avg IR_c: 0.3332 (gap 49.11%) → target_met=False
- note: Appendix A is the FIRST tranche only; closing the budget needs second tranche (R3) + selection |IR_c|>=0.30 + R4 passive fills


## Покрытие дивидендов
- events 1220 / secids 181 / matched_u 181 / ≥3 события 139

## Компонента #1 — lowturn (референс, НЕ в отборе)
| seg | rankIC | mono | gross bps/d | turn/d | grossIR(direct) | netIR@7bp |
|---|---|---|---|---|---|---|
| train | +0.0241 | +0.333 | +3.25 | 0.3159 | 0.3451 | 0.1104 |
| val | +0.0341 | +0.527 | +3.38 | 0.3055 | 0.385 | 0.1438 |
