# Lift-ledger — траектория к 9 %/квартал (PLAN-20261206 W1)

Read-only: test (day > 2025-09-26) не читается. Цель/риск/сплит не меняются.

## 0. W0 — xsec-alpha-factory (PLAN-20261208d): данные + сплит (заморожено 2026-12-08)

Frozen panel `data/reference/xsec_panel/RUN-20261208-xsec1/panel.parquet`:
rows **583 260** / secids **494** / days **2749** (2016-01-04…2026-12-07), purge **11** / embargo **5**.
Сплит — глобальная day-axis 70/15/15 (`split.py::split_day_grid`, `chrono_split`): **day_fractions
0.7003 / 0.1499 / 0.1499** (val_ok ✓ test_ok ✓), `chronology_ok=true` (train_day_max 2023-09-12 <
val_day_min 2023-09-13, overlap test∩val∩train **0**, block_changes **2**). Calendar = валидные OHLC-дни
(`_ohlc_valid`; халт-плейсхолдеры 2022-02-28…03-23 исключены). Forward-coverage h∈{1,3,5,10,21} =
0.9948/0.9894/0.9843/0.9721/0.9472 (h≤10 ≥0.95 ✓). **sha `a04866cda044…` == manifest, `--reuse`
байт-стабилен; gates.all_pass=true** (W0 done_when met). Отчёт `reports/xsec-panel-RUN-20261208-xsec1.json`.
Дефект S0 исправлен (глобальная хронология вместо per-secid 70/15/15; test-строки больше не делят день с
train). test не читался; цель/риск/сплит/purge не менялись; frozen-сторы S0/labels/F2–F5 не тронуты.

## 0а. W1 — xsec alpha-factory (PLAN-20261208d, канон `xsec-factory-W1CANON2`, 2026-12-08)

- Сетка **2240 real + 2240 placebo** (8 семейств × 4 преобразования × h{1,3,5,10,21} × 2 веса × 7 условий),
  train-only селекция (sim 2016-01-04…2023-09-12, **active 800/1925 дней**, 93 мес / 8 лет),
  net one-way 0.10 %/0.07 %, day-block CI B=2000 seed 20261208, **deflated Sharpe за N_trials=2240** + PBO.
- **gate.pass=false: real 0 / placebo 0.** **max_sharpe 0.260** (top-1 `mom/minr/h1/quint/reg1`) < 0.35,
  **n_ge_sr_star 0** (sr_star 0.3626), **deflated 95 % LB −0.0145 %/мес**, **PBO 0.625 > 0.3** (report).
- **Best-по-дефляции = index 1844 `risk/tz/h10/quint/reg3`**: train net **+0.0131 %/мес**, sharpe 0.172,
  years «+» 2/8 (2020/2021), день-CI [−0.048, +2.97]·10⁻² %/мес; **val (report-only) net +0.033 %/мес,
  sharpe 0.028, день-CI [−0.463, +0.602] ∋ 0**, dd p5 −1.95 % ⇒ шум, FAIL подтверждён.
- Детерминизм: репро того же run-id → **payload_sha256 `d3c32087c196…` байт-идентичен**. Первый канон
  `W1CANON` (**сломанная вселенная 331.9 имён/день**, баг-1 NaN-eligible, max_sharpe 0.249) — superseded,
  сохранён как история; 3 фикса (universe-NaN→False / PBO `.T` / best по всем 2240) + 3 регрессионных теста.
- test не читался (0 test-строк); цель/риск/сплит не менялись; frozen panel `a04866cd…` не тронута;
  **далее — ветка §4.1 плана** (forward-микроструктура ADR-0022 и/или платные данные — решение владельца);
  W2 (T-03) не финансируется до решения.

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
| TQBR 1m coverage — free-ISS availability gate (s0, TRIALS T-20261207-12); names with >=0.95 of trading days >=50 bars/2019-2026 | 2019-2026 | 142.000 | +0.710 | [n/a] | — | data | day thick-rate 2019 0.435..2026 0.700; 2023-2026 window 162/300 | — | — | +1.000 | — | DATA-BLOCKED: names_1m_coverage 142/300 < 200 (gate min); 4/5 bits PASS (board TQBR, VALUE>0 1.0, 0 unexplained/1136, split 0.706/0.1466/0.1474 sha 2ca591b9 reused); free-ISS TQBR 1m scarcity proven by live probe (lake==ISS bar-by-bar, 0 fetch-gap) and bounded-selection argument; not a code/selection bug; S1/S2 gated pending owner decision (EXP-20261208-001 S3a; A=retarget <=142 ADR/B=2023-2026 window still FAIL/C=paid 1m); test not read
| xsec alpha-factory 2240 cells (deflated Sharpe+PBO, 2240 placebo; train select, val report-only) | train | — | — | day-CI best [−0.050, +0.297]e-2 %/mo; val [−0.463, +0.602] ∋ 0 | placebo 0/2240 | — | best cell 2/8 pos (2020, 2021) | +0.0131 | val CI ∋ 0 | — | — | FAIL (max_sharpe 0.260<0.35; n_ge_sr_star 0; deflated LB −0.0145 %/mo; PBO 0.625>0.3; best=1844 risk/tz/h10/quint/reg3; val +0.033 %/mo CI ∋ 0 → PLAN §4.1: forward-ms ADR-0022 + paid data (owner); W2 not funded; test not read)
| IC-first S0 lowturn judge (canon quad: rankIC/mono/spread/PnL, cost 7bp) | train/val | — | — | — | — | — | rankIC +0.0241/+0.0341 | netSh 0.110/0.144 | — | +0.935 | 0.316/0.305 turn | CANON BASE (PASS): gross 3.25/3.38 bps/d, mono +0.333/+0.527, sign IC each year >0, down/up +8.13/−1.37/+3.83/+2.79; anti-test lowrange PASS (mono −0.782, flip); canonical recipe `scripts/xsec_eval_baseline.py` → `reports/xsec-s0-baseline.json`, commit 2b20b5b; 2 critics 2/2 PASS; test not read (audit 412)
| IC-first S2a rank-buffer+EWMA (6 cells: span{3,4,5} × hold{10,15}) | both | 0.110/0.144 (base netSh) | — | — | — | — | rankIC span3 +0.0270/+0.0304 | min netSh +0.012 (train −0.090…+0.012 / val +0.124…+0.325) | +0.935 | 0.088–0.128 turn/d | FAIL (pre-reg T-20261208-12): ceiling min_turn_day_max **0.0977** ✓ / max_net_sharpe_mo_min **0.012** ✗ (need ≥0.25 both); buffer cuts turnover 0.316→~0.09 ok, but ALSO gross 3.25→0.19–0.75 bps/d train (0.5/0.5 legs only while in state; many train days ≈0 exposure) → cost 0.7 bp/d eats train gross; val netSh 0.124–0.325; 2 critics 2/2 PASS (VER-20261209-001); test not read; → S2b family fan)
| IC-first S2b family fan (6: size/flow/oc/vwapdev/rateb/monthend) | both | 0.110/0.144 (lowturn base) | — | — | — | — | F4c val rankIC −0.0706 (t −8.75); F4b val −0.0382 (t −5.00); F4a val −0.0329 (t −4.91) | all signals netSh<0.25; ΣIR²=0.0 (<0.676) | +0.935 | F4a turn 0.3255/d | FAIL (pre-reg T-20261208-13): n_pass_signals **0/6**; corr-gate 4 violations (F4a⇄F4b 0.561, F4a⇄F4c 0.412, F4b⇄F4c 0.564, F4a⇄F6a 0.302, train-days 789); intraday block (F4a/b/c) strong train mono (+0.939/+0.818/−0.345) but **significant val flip** (rankIC −0.033/−0.038/−0.071, t −4.9/−5.0/−8.75) = short-term cross-sectional reversal, not stable edge; F1a size static tilt negative (both seg); F5a rateβ/F6a month-end in noise (\|t\|≤1.2, F6a 115/57 IC-days); lowturn reference == canon S0 byte-identical (sanity PASS); verdict FAIL → **fallback OrderLog/execution (PLAN §5.2)**; 2 critics 2/2 PASS (VER-20261209-002); test not read (audit 412); frozen panel untouched)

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
- `xsec alpha-factory (W1)`: best cell val net +0.033 %/мес (CI ∋ 0) → до цели 3.0 %/мес осталось **+2.97 %/мес**; путь закрыт в форм-факторе дневных+1m-агрегатов → ветка §4.1 (forward-микроструктура ADR-0022 и/или платные данные, решение владельца)
