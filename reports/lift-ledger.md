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
| multigeom-576 | val | +0.379 | +0.977 | [0.2592483660130719, 0.5] | +0.000 | 7/7 | 197d | +0.043 | [-0.38040549973872584, 0.507089350452245] | +0.935 | +8.635 | FAIL
| multigeom-576 | val | +0.379 | +0.977 | [0.2592483660130719, 0.5] | +0.000 | 7/7 | 197d | +0.043 | [-0.38040549973872584, 0.507089350452245] | +0.935 | +8.635 | FAIL
| sig-path | val | +0.340 | +1.044 | — | +0.136 | 2/6 | — | -0.091 | [-0.366, +0.194] | +0.935 | +9.914 | FAIL  (null_p=0.136>0.05; wfcv 2/6)
| sig-path | val | +0.340 | +1.044 | — | +0.136 | 2/6 | — | -0.091 | [-0.366, +0.194] | +0.935 | +9.914 | FAIL  (null_p=0.136>0.05; wfcv 2/6)
| meta-portfolio | val | +0.340 | — | — | — | 0/0 | — | — | — | +0.935 | — | FAIL  (degenerate: funnel degeneracy: q_train=0.8261 > val p_raw max 0.8122 -> 0 selected val rows; selected train is single-class y (n=610) - XGB not fit; no N reaches tier-1/tier-2 with stress x1.5 >= 0; wfcv 0/0; null max p nan > 0.05; funnel selected 0 val rows -> meta not evaluable)
| meta-portfolio | val | +0.340 | — | — | — | 0/0 | — | — | — | +0.935 | — | FAIL  (degenerate: funnel degeneracy: q_train=0.8261 > val p_raw max 0.8122 -> 0 selected val rows; selected train is single-class y (n=610) - XGB not fit; no N reaches tier-1/tier-2 with stress x1.5 >= 0; wfcv 0/0; null max p nan > 0.05; funnel selected 0 val rows -> meta not evaluable)
| chop-coin oracle (T'=1.0, U'=0.50) — 8-slot ceiling | train+val | +0.370 | +1.352 | — | — | — | — | +0.284 | — | +0.935 | 29.000 | CEILING (chop-coin oracle: N_min 26.36 <= N_max 29.0 -> 8-slot path open; working-H=45, eligible [30,45,60]; DD p5@8s -1.474%)
| RN q_travel (within-day rank, F4 pairs) | train+val | +0.740 | +1.000 | [-0.0019, +0.0401] | +0.029 | — | — | — | — | +0.935 | — | NO-RANKING (day-block CI spans 0; within-day null_p 0.029 weak, not claimed; q_dir -0.0124 -> RN unusable for W4 pivot, hazard instead; bias -0.0945)
| kill-test saw-channel (mean ret_vol_corr_21 + x_vol_percentile_252, low) | val | +0.737 | +1.143 | — | — | — | — | — | — | +0.935 | — | PAIRED (T'@13%=0.8421, day-LB 0.7853; 0.80<=T'<0.85 -> saw-channel only in pair W2/W4, W1 standalone NOT funded; LB-branch LEAD fails; single ret_vol_corr_21 0.8021; diff_CI [-0.0568,+0.0509]; test not read)
| classifier-side T-either (37 C/K/X/E+saw) | val | +0.504 | +0.987 | [0.4616, 0.5312] | +0.214 | 5/5 | — | -0.110 | [-0.3521, 0.1455] | +0.935 | +9.914 | FAIL (acc 0.4978 < 0.53; dL -0.013 < 0.05; null_p 0.214 > 0.05; judge EV -0.110R CI spans 0; stress x1.5 -0.170/x2 -0.101)
| composite conditional-geometry ceiling (T'_saw 0.8421 x coin U' 0.50) | val | +0.370 | +1.138 | n/a (analytic fold; T' day-LB 0.7853 W0.5) | +0.214 | 5/5 (W2 side) | - | +0.082 | [analytic, no sampling CI] | +0.935 | 29.000 | FAIL by construction: p 0.421 < p* at ANY N (0.4866..0.6812); EV +0.082R; N_min 91.8 > N_max 29.0 (8 slots); P1/P2/P3 converge (0 mismatch)
| hazard-trend screen (ret_vol_corr_21+x_vol_percentile_252+htz, low) | val | +0.740 | +1.098 | [-0.060,0.053] | +0.183 | 0/5 | 2024:64/2 2025:149/2 | +0.043 | — | +0.950 | 22.700 | FAIL (T'@13% 0.8122, LB 0.7521, wfcv 0/5, null p 0.1830; ceiling: EV +0.043R, N_min 173/mo, @29 +1.51%/q; PASS=ceiling-only, W4 only by owner)
| intraday entry-confirm sign(ret_k)==winner, honest rd>k (frozen 1.0/1.65/H30) | val | +0.628 | +1.007 | [-0.030, +0.039] | +0.001 | 5/5 (nominal) | 2024:0.647(n402) 2025:0.626(n745) | — | — | +0.935 | — | FAIL (reclassified): nominal gate PASS (U' 0.6330, LB 0.598) is a geometric artifact; obs == U0(geo) 0.6283, z +0.34, day-CI [-0.030,+0.039] contains 0; within-day null 0.001 is INVALID for rd>k-conditioned population (mechanical barrier asymmetry) -> correct null = gambler's ruin on frozen barriers; composite T'*U'=0.5330 -> lhs 6.51 < 7.5; test not read
| cross-sectional carry+momentum rank (median split, long strong-half/short weak-half) | val | +0.480 | +0.959 | [-0.0498, +0.0134] | — | 1/5 | 2024:0.438(n404) 2025:0.474(n720) | — | — | +0.935 | — | FAIL (U' 0.4609 < U0geo 0.4804; excess -0.0195, day-CI [-0.0498,+0.0134] contains 0, z -1.35; WFCV 1/5; law lhs -0.053 << 7.5; carry_only -0.0320 anti-rank, momentum_only +0.0319 NS; cross-sectional rank adds no info over barrier geometry; test not read)
| options risk-reversal o_rr_25d directional rank (LOW rr=call skew -> LONG / HIGH rr=put skew -> SHORT; within-day pct-rank median split, feed -(rr)) | val | +0.484 | +1.063 | [-0.0161, +0.0775] | — | 3/5 | 2024:0.493(n146) 2025:0.531(n192) | — | — | +0.935 | — | FAIL (U' 0.5148 > U0geo 0.4840, excess +0.0308 but day-CI [-0.0161,+0.0775] contains 0, z +1.17; WFCV 3/5; law lhs 2.00 << 7.5 -> U'>=0.659 required; coverage 365/1557 val T (23.4%); smile_corr spearman -0.067 perm_p 0.974 NS; combo_rr_smile excess +0.0375 CI contains 0; tercile excess +0.0672 CI [0.0016,+0.1303] marginal report-only - not gating, direction NOT flipped; O_*/q_rn register confirmed dead; test not read)
| structural first-passage T' (sklearn LR 21p: 5 cont + 15 family dummies + tau fixed, PIT D-1, daily moex_iss_v3, top-13% rank select) | val | +0.737 | +0.990 | [-0.0562, +0.0520] | +0.634 | 0/5 | 2024:0.755(n106) 2025:0.713(n167) | — | — | +0.935 | 29.100 | FAIL (conforming amendment-1 model: 21 params family-dummies + fixed tau; T'@13% 0.7289 < 0.87, LB 0.6727 < 0.80, WFCV 0/5, null p 0.6336 > 0.05, Brier skill -0.0092 < 0; beta_width sign -0.379 vs pre-reg >=0 recorded (never re-defined on val); anti-selects vs always-T 0.7365/random 0.7359; revert static saw anchor T'=0.8421; test not read)
| touch-triggered entry: continuation after +1 ATR touch (SL=entry i.e. 1 ATR risk, TP=k ATR, holding 30d from touch, roll-free) | val | +0.398 | +0.983 (k2.5) | — | — | — | 2024:0.894 2025:0.944 (k2.5 lift) | — | — | — | — | FAIL (martingale: k2.0 p 0.4947 vs p0 0.500; k2.5 0.3934 vs 0.400; k3.0 0.3326 vs 0.3333; k1.65 0.5931 vs 0.6061; train lifts 1.06-1.19 vanish on val -> no stable continuation; same construction fade p 0.4962 vs 0.500; n train 5450 / val 1332; probes .tmp/probe_ttm2.py, reports/probe-ttm2-screen.json; test not read) |
| session-clock sign rules (open-hour->rest, gap->main, gap-reversal, main->evening, evening->next-gap) on 1m lake, front contract-days | val | +0.500 | +0.984..+1.027 | [0.4849,0.5013] (S4 0.5137 +-0.0149) | — | — | — | — | — | — | — | FAIL (S1 0.4921, S2 0.4974, S3 0.4730, S4 0.5137, S5 0.4621; n train 14609-16681 / val 4265-4467; best lift 1.027 << required 1+7.5/F; .tmp/probe_sessions.py, reports/probe-sessions-screen.json; test not read) |
| volume/flow as SIDE conditioner (rvol20, dOI, turnover=VOL/OI, ats=VOL/NUMTRADES, vwap_dev=WAPRICE/CLOSE-1, 1m cdelta=signed-volume, vz20; 5 quintiles each, train thresholds) | val | +0.375 | +0.943..+1.035 | all val quintiles 0.3539-0.3884 (CI +-0.03) | — | — | — | — | — | — | — | FAIL (8 features x 5 quintiles: every cell within +-0.03 of base 0.3754 -> no side ranking; OI x price quadrant val 0.3619-0.3737; 1m cdelta null too; ISS 1m value=0 so ruble VWAP/aggressor unavailable; scripts/screen_volume_flow.py, reports/probe-volume-flow-screen.json; test not read) |
| volume as EVENT conditioner at short H (T5/T10) + saturation check (T30) | val | T30 0.9915 / T5 0.6730 / T10 0.8815 | vz20 T5 0.6676->0.7348 (train 0.6045->0.6892) | — | — | — | — | — | — | — | OPEN->T-20261207-10 (T30 saturated -> no room at H=30; vz20 weakly consistent on train AND val but ATR-correlated -> increment test mandatory; turnover monotone on val only 0.6550->0.7474 with flat train 0.666/0.647/0.678/0.666/0.641 -> artifact) |
| volume AT TOUCH (turnover(a-1) terciles) x continuation after +1 ATR touch | val | +0.400 | +2.11..+3.12 (val) / +1.09..+1.23 (train) | q0 0.3385 / q1 0.3767 / q2 0.4835 (n 257/507/455) | — | — | — | — | — | — | — | OPEN->T-20261207-11 (val lift 0.846->1.209 k2.5, 0.887->1.246 k3.0 but train flat 1.118->1.153/1.153->1.228 -> trail not signal; 12 cells -> multiplicity control required) |



## 4. Остаток пути
Для каждого измерения с `ev` и `rate`: остаток в R = 7.5/N − EV; в %/кв = 0.4%·3N·остаток.

- `M_* close_loc_ma21|hi (edge-bank A)`: EV -0.126R @ 10.0/мес → остаток **+0.876R** = осталось +10.51%/кв
- `drift side GBDT (18 PIT, dynamic)`: EV -0.243R @ 9.9/мес → остаток **+1.001R** = осталось +11.89%/кв
- `multigeom-576`: EV +0.043R @ 8.6/мес → остаток **+0.826R** = осталось +8.56%/кв
- `multigeom-576`: EV +0.043R @ 8.6/мес → остаток **+0.826R** = осталось +8.56%/кв
- `sig-path`: EV -0.091R @ 9.9/мес → остаток **+0.848R** = осталось +10.09%/кв
- `sig-path`: EV -0.091R @ 9.9/мес → остаток **+0.848R** = осталось +10.09%/кв
- `chop-coin oracle (T'=1.0, U'=0.50) — 8-slot ceiling`: EV +0.284R @ 29.0/мес → остаток **-0.026R** = ✓ цель достигнута
- `classifier-side T-either (37 C/K/X/E+saw)`: EV -0.110R @ 9.9/мес → остаток **+0.867R** = осталось +10.31%/кв
- `composite conditional-geometry ceiling (T'_saw 0.8421 x coin U' 0.50)`: EV +0.082R @ 29.0/мес → остаток **+0.177R** = осталось +6.16%/кв
- `hazard-trend screen (ret_vol_corr_21+x_vol_percentile_252+htz, low)`: EV +0.043R @ 22.7/мес → остаток **+0.287R** = осталось +7.82%/кв
