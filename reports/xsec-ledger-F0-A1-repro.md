# ΣIR²-ledger F0 — RUN-20261209-133824-b78759a

- **verdict**: `PASS`
- **panel**: `data/reference/xsec_panel/RUN-20261208-xsec1/panel.parquet`
- **hold**=5 **cost_one_way**=0.0007
- **invariant**: IR_p ≥ 0.822 (ΣIR² 0.676, σ_max 3.65 %/мес)
- **git_sha** b78759a / generated 2026-12-09T13:38:24.054874+00:00
- **test read but never used days**: 412

## Компонента #1 — lowturn (паспорт судьи S0)
| seg | rankIC | t | mono | gross bps/d | turn/d | net Sh | net %/mo | gross IR (direct) |
|---|---|---|---|---|---|---|---|---|
| train | +0.0241 | +3.86 | +0.333 | +3.25 | 0.3159 | +0.110 | +0.183 | **0.3451** |
| val | +0.0341 | +4.23 | +0.527 | +3.38 | 0.3055 | +0.144 | +0.245 | **0.385** |

## cost-ladder (прямой счёт месячных сумм, %/мес и net-IR)
| seg | cost | cost %/mo | net %/mo | net IR/mo | net/gross |
|---|---|---|---|---|---|
| train | 7bp | 0.3878 | 0.1827 | 0.1104 | 0.3202 |
| train | 5bp | 0.277 | 0.2935 | 0.1775 | 0.5144 |
| train | 3bp | 0.1662 | 0.4043 | 0.2446 | 0.7087 |
| train | 2bp | 0.1108 | 0.4596 | 0.2781 | 0.8058 |
| train | 1bp | 0.0554 | 0.515 | 0.3116 | 0.9029 |
| train | 0bp | 0.0 | 0.5704 | 0.3451 | 1.0 |
| val | 7bp | 0.4234 | 0.2454 | 0.1438 | 0.3669 |
| val | 5bp | 0.3024 | 0.3664 | 0.2137 | 0.5478 |
| val | 3bp | 0.1815 | 0.4873 | 0.2828 | 0.7287 |
| val | 2bp | 0.121 | 0.5478 | 0.3171 | 0.8191 |
| val | 1bp | 0.0605 | 0.6083 | 0.3511 | 0.9096 |
| val | 0bp | 0.0 | 0.6688 | 0.385 | 1.0 |

## F0-гейт: прямой счёт vs план §2.2 (≤2%)
- train: pass=True gross_pct_mo 0.5704 vs 0.5704 (0.0%); sigma_pct_mo 1.6529 vs 1.6529 (0.0%)
- val (информационно): pass=True gross_pct_mo 0.6688 vs 0.6688; sigma_pct_mo 1.737 vs 1.737

## corr-матрица (daily rank-IC)
- names: ['lowturn'], ρ̄ = None, n_common_days = 1185
- note: single component -> 1x1 placeholder; rho_bar from F1

## Проекция IR_p (§1)
- формула: IR_p = IR_c * sqrt(n / (1 + (n-1)*rho))
- Appendix A: avg net IR_c = 0.2236 → **IR_p(14, 0.1) = 0.5516**
| n \ ρ̄ | ρ̄=0.05 | ρ̄=0.1 | ρ̄=0.15 | ρ̄=0.2 |
|---|---|---|---|---|
| n=10 | 0.5871 | 0.5129 | 0.4612 | 0.4225 |
| n=14 | 0.6512 | 0.5516 | 0.487 | 0.4409 |
| n=16 | 0.676 | 0.5656 | 0.4961 | 0.4471 |
| n=20 | 0.716 | 0.5871 | 0.5096 | 0.4564 |
| n=24 | 0.747 | 0.6029 | 0.5192 | 0.4628 |

## Аудит бюджета (§10)
- avg IR_c 0.2236 → IR_p 0.5516 → **2.0133 %/мес = 6.16 %/кв**
- required avg IR_c: 0.3332 (gap 49.02%) → target_met=False
- note: Appendix A is the FIRST tranche only; closing the budget needs second tranche (R3) + selection |IR_c|>=0.30 + R4 passive fills

## S0-канон (diff, жёсткие допуски)
- **s0_baseline_ok**: `True`
- train: ΔrankIC 0.0 ΔnetSh 0.0 Δturn 0.0
- val: ΔrankIC 0.0 ΔnetSh 0.0 Δturn 0.0