# Lift-ledger — траектория к 9 %/квартал (PLAN-20261206 W1)

Read-only: test (day > 2025-09-26) не читается. Цель/риск/сплит не меняются.

## 1. Карта геометрий (576 клеток)
- n_cells **576**, gate_ok **278**, рабочая область (k_sl≥1, timeout≤10%%): **151**
- F = base·(1+b_net): среднее рабочей области **0.9350** ⇒ EV ≈ L−1
- max EV (вся карта): **+0.0370 R** (max %/кв +0.367)  — из геометрии больше не выжать
- min money-lift (278 gate_ok, без капа): **1.3876×**

| N/мес | L* @ F=0.935 | EV_req (R) | p* (b_net 1.57) |
|---|---:|---:|---:|
| 10 | **1.872** | 0.750 | 0.681 |
| 13 | **1.687** | 0.577 | 0.614 |
| 20 | **1.471** | 0.375 | 0.535 |
| 30 | **1.337** | 0.250 | 0.487 |

## 2. Потолок стороны (Frozen 1.0/1.65/H30, train+val)
- пар **10883** (не 12 940 — теряются где одна сторона исключена roll/gap)
- y_long 0.3964 / y_short 0.3434 / pooled **0.3699**
- both-win 0.0000 / neither-win 0.2602 / oracle-side **0.7398 = 2.00×**
- требуемая точность стороны: L=1.20 → 0.600, L=1.30 → 0.650, L=1.45 → 0.725, L=1.60 → 0.800

## 3. Леджджер (каждая волна добавляет строку — даже при вкладе 0)

| channel | seg | base | L | CI | null_p | WFCV | by-year | EV_net | EV_CI | F | rate | state
|---|---|---|---|---|---|---|---|---|---|---|---|---
| static side per-asset (train->val) | val | +0.371 | +1.008 | — | — | — | — | — | — | +0.935 | 10.000 | DEAD (baseline #0)
| static side expanding-PIT (2020-2025) | train+val | +0.370 | +0.998 | — | — | — | 0.925-1.086 | — | — | +0.935 | 10.000 | DEAD (baseline #0)
| M_* close_loc_ma21|hi (edge-bank A) | val | +0.432 | +1.199 | — | — | 4/5 (screen) | — | -0.126 | [-0.398, +0.159] | +0.935 | 10.000 | NOT-VALIDATED (judge EV<0, CI contains 0)
| B_* b_eur_ret_21 (long) | train+val | +0.470 | +1.270 | — | +0.001 | 5/5 | — | — | — | +0.935 | — | DEAD (EUR/RUB discontinued 2024-06-11)
| oracle side ceiling (either=0.7398) | train+val | +0.740 | +2.000 | — | — | — | — | — | — | +0.935 | — | CEILING (protocol headroom)
| map max EV cell (0.75/3.0/H60) | train+val | +0.212 | +1.109 | — | — | — | — | +0.037 | — | +0.935 | — | MAP-EXHAUSTED (geometry only)
| drift side GBDT (18 PIT, dynamic) | val | +0.500 | +1.008 | [0.468, 0.542] | +1.000 | 1/6 | 1/7 | -0.243 | [-0.466, +0.019] | +0.935 | +9.900 | FAIL (no dynamic side signal; acc 0.5042 < 0.56)
| RN q_rn block (options RND→passage) | val (confirm) | +0.371 | +1.080 | — | +0.070 | 4/5 | 0/7 | — | — | +0.935 | — | FAIL (skill −0.0205; best cell q_rn_ratio mid 1.080 p 0.019; max-cell null 0.07/0.452 ≫ 0.05; ΔL vs W2 +0.072 < 0.10; reduced-W2 acc 0.4988 p 0.495)

## 4. Остаток пути
Для каждого измерения с `ev` и `rate`: остаток в R = 7.5/N − EV; в %/кв = 0.4%·3N·остаток.

- `M_* close_loc_ma21|hi (edge-bank A)`: EV -0.126R @ 10.0/мес → остаток **+0.876R** = осталось +10.51%/кв
- `drift side GBDT (18 PIT, dynamic)`: EV -0.243R @ 9.9/мес → остаток **+1.001R** = осталось +11.89%/кв
