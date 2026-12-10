# ΣIR²-ledger F2 (нетто-книга) — RUN-20261210-070825-68a9d6a

- **verdict**: `FAIL <0.55 -> R3 (breadth across classes/events) is the only handle; R1-netting exhausted by measurement`
- **gate_pass**: `False`
- **canonical**: `True`
- **panel**: `data/reference/xsec_panel/RUN-20261208-xsec1/panel.parquet`
- **tier**: `liquid`  **hold**=5  **side_frac**=0.2
- **cost ladder**: [7.0, 5.0, 3.0, 2.0, 1.0, 0.0] bp; **gate base**: 3.0 bp
- **git_sha** 68a9d6a / generated 2026-12-10T07:08:26.033004+00:00
- **deterministic_payload_sha256**: `bab0b07410e1f7e0616848d521a3dec4254e0929ae01c19a5e26beefa0b3fb05`
- **test read but never used days**: 412


## Гейт (T-20261209-04, 5 бит fail-closed)
- gate bits: {"turn_ratio_train_le_080": true, "turn_ratio_val_le_080": true, "ir_p_val_ge_070": false, "delta_lowturn_ge_035": false, "ci_lb_gt_0": false}
- **gate_pass** = `False`
- IR_p(train,@3bp) = `0.0387`   IR_p(val,@3bp) = `0.3391`
- lowturn-alone IR_p(val,@3bp) = `0.2828`   **Δ = 0.0563**
- turn_ratio (train/val) = 0.6527937188536739 / 0.6593935623294941
- bootstrap: {"n_months": 20, "B": 2000, "q": 0.05, "seed": 20261209, "mean_pct": 0.2861, "lb_pct": -0.006, "median_pct": 0.2869, "p95_pct": 0.6029, "lb_gt_0": false, "note": "mean of resampled calendar-month net profits (raw %), B-final"}


## Веса (train-only ковариация, OOF)
- components: {"lowturn": 0.2, "month_end": 0.2, "maxret_20": 0.2, "low_vol": 0.2, "res_mom": 0.1, "mom_12_1": 0.1}
- cluster_weights: {"liquidity": 0.2, "calendar": 0.2, "lottery": 0.2, "volatility": 0.2, "momentum": 0.2}
- cov_meta: {"n_days": 789, "note": "np.cov (ddof=1), train-active days only", "ipf_reason": "plain IPF risk-parity hits a non-positive risk contribution; min off-diag corr = -0.187, min eigval = 7.04e-06 (equal-cluster fallback, pre-reg)"}
- fallback: `equal_cluster_weights (IPF degenerate on train)`  ipf_converged: `None`
- tail_cap: {"capped": [], "passes": 0}


## Cost-ladder нетто-книги (net IR/mo по прямым месячным суммам)
| seg | grossIR | 7bp | 5bp | 3bp | 2bp | 1bp | 0bp | turn_ratio |
|---|---|---|---|---|---|---|---|---|
| train | 0.1399 | -0.0952 | -0.0284 | **0.0387** | 0.0724 | 0.1061 | 0.1399 | 0.653 |
| val | 0.4462 | 0.1933 | 0.2666 | **0.3391** | 0.3751 | 0.4108 | 0.4462 | 0.659 |

## Паспорта компонент (net IR/mo по прямым месячным суммам)
| comp | cluster | train 7bp | train 3bp | val 7bp | val 3bp |
|---|---|---|---|---|---|
| lowturn | liquidity | 0.1104 | 0.2446 | 0.1438 | 0.2828 |
| month_end | calendar | 0.0061 | 0.0832 | -0.1826 | -0.069 |
| maxret_20 | lottery | -0.2294 | -0.1497 | 0.1599 | 0.2693 |
| low_vol | volatility | -0.248 | -0.1474 | 0.1392 | 0.23 |
| res_mom | momentum | -0.0656 | 0.0097 | -0.1106 | -0.0326 |
| mom_12_1 | momentum | -0.0793 | -0.007 | -0.1845 | -0.1085 |

## lowturn-alone (референс, гейт-Δ)
| seg | grossIR | 7bp | 5bp | 3bp |
|---|---|---|---|---|
| train | 0.3451 | 0.1104 | 0.1775 | 0.2446 |
| val | 0.385 | 0.1438 | 0.2137 | 0.2828 |

## ρ̄ (Pearson corr daily rank-IC, train+val common days)
- names: ['lowturn', 'month_end', 'maxret_20', 'low_vol', 'res_mom', 'mom_12_1'], **ρ̄ = 0.102956**, n_common_days = 172
- note: Pearson corr of daily rank-IC, 6 components


## Проекция IR_p (report-only, §1)
- n=6, avg_net_ir_val=0.0953, ρ̄_used=0.102956
- **IR_p_projected** = `0.1897`  (report-only: ir_p(avg net IR_c @3bp val, n=6, rho_bar))


## Аудит бюджета (§10)
- avg IR_c 0.0953 → IR_p 0.1897 → **0.6925 %/мес = 2.09 %/кв**
- required avg IR_c: 0.413 (gap 333.24%) → target_met=False
- note: Appendix A is the FIRST tranche only; closing the budget needs second tranche (R3) + selection |IR_c|>=0.30 + R4 passive fills


## Placebo (report-only): sign-перестановка 5 не-lowturn книг, фикс-веса
- {"n_iters": 200, "n_valid": 200, "seed": 20261209, "cost_bp": 3.0, "flipped": ["month_end", "maxret_20", "low_vol", "res_mom", "mom_12_1"], "observed_ir_p": 0.3391, "mean_null_ir_p": 0.0685, "median_null_ir_p": 0.0929, "q05_null_ir_p": -0.2848, "p_null_ge_observed": 0.105, "pct_null_ge_observed": 10.5, "note": "report-only (N_trials=1 -> deflated PBO N/A); flips the 5 non-lowturn books with the fixed pre-reg weights"}


## Годовая таблица net IR (@3bp, прямой счёт месячных сумм)
| year | seg | months | net %/мо | net IR |
|---|---|---|---|---|
| 2019 | train | 2 | 0.2087 | 2.3818 |
| 2020 | train | 11 | -0.1139 | -0.1411 |
| 2021 | train | 12 | -0.3648 | -0.6064 |
| 2022 | train | 12 | 0.5147 | 0.6057 |
| 2023 | train | 8 | 0.0675 | 0.0586 |
| 2023 | val | 4 | 0.4969 | 0.5473 |
| 2024 | val | 12 | 0.4514 | 0.5137 |
| 2025 | val | 4 | -0.4204 | -3.1024 |
