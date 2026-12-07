# P0-b intraday entry-confirmation — ICONF-P0bG

- trial: **T-20261207-02** · plan: PLAN-20261207-goal-path · git `650767e`
- val_end (PIT assert): `2025-09-26` · config: `configs\train_intraday_confirm.yaml`
- anchors: adm pairs 10883, val T 1557, dy-balance 0.5042

## Coverage (val T-pairs)

| k | val_T | covered | rate | abstain no-bars | abstain ret=0 | honest pop | unfiltered U' | unfiltered n |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1557 | 1553 | 0.9974 | 4 | 15 | 1147 | 0.6951 | 1538 |
| 2 | 1557 | 1549 | 0.9949 | 8 | 5 | 730 | 0.7811 | 1544 |
| 3 | 1557 | 1548 | 0.9942 | 9 | 1 | 462 | 0.8449 | 1547 |

## Gate (primary k=1, honest population `T & adm_30 & val & dec!=0 & rd>k`)

| bit | value | target | ok |
|---|---:|---:|---:|
| U' | 0.6330 | ≥ 0.55 | True |
| day-CI LB | 0.5979 | > 0.50 | True |
| acc_naive (train-pinned, same rows) | 0.5048 (side +1) | — | — |
| ΔL | 0.2539 | ≥ 0.05 | True |
| within-day null p | 0.0010 | ≤ 0.05 | True |
| WFCV | 5/5 (fold U' ['0.669', '0.606', '0.710', '0.583', '0.614']) | ≥ 4/5 | True |
| n_pop | 1147 | — | — |

## Geometric-null audit (КОРРЕКТИРОВКА pre-registered gate, T-20261207-02)

Пред-registered гейт сравнивал U' с «монеткой» (train-pinned / within-day null). Это НЕВЕРНО для популяции `rd > k`: условие «победитель ещё не определён в окне» делает шансы барьеров механически асимметричными. Правильный нуль — геометрия барьеров (gambler's ruin, frozen 1.0/1.65, от измеренного x1 = ret_k/atr, без свободных параметров): `P(win|geometry) = (sl+x)/(sl+tp)` для long, `1 − (sl+x)/(sl+tp)` для short.

| metric | value |
|---|---:|
| observed U' | 0.6330 |
| geometric-null U0(geo) | 0.6283 |
| excess (obs − U0geo) | +0.0046 (se 0.0136, z +0.34) |
| day-block 95% CI of residual | [-0.0303, +0.0390] (n=1147, days=175) |
| contains zero | True |

**Verdict: FAIL**
- nominal gate pass: True
- reclassified: True
- reason: nominal gate PASS is within noise of the barrier-geometry null (gambler's ruin on frozen barriers 1.0/1.65 from measured x1); the rd>k-conditioned population has mechanically asymmetric near/far barrier odds, so a coin/within-day null is invalid; observed == geometric null -> no information edge -> honest FAIL

**Итог: nominal PASS = геометрический артефакт (observed ≈ U0geo, CI ⊇ 0) → честный FAIL. Intraday-confirmation канал не несёт информации сверх геометрии барьеров.**

## By-year (primary honest population, правильный знаменатель)

| year | n | U' |
|---|---:|---:|
| 2024 | 402 | 0.6468 |
| 2025 | 745 | 0.6255 |

## Composite reference (report-only, не гейт)
- T' (saw, W0.5) = 0.8421; U' (этот шаг) = 0.6330 ⇒ p = T'·U' = 0.5330
- закон F·((1+b_net)·p−1) ≥ 7.5 (F = honest fill @8 слотов 17.62/мес): 6.508 ⇒ НЕ достигнут

## Артефакты
- decisions: `data\processed\intraday_confirm\v1\ICONF-P0bG\decisions.parquet` sha `90bfbb4775d94613e8193faf8420f45e43ed869614ec2b4f2bd435eef8b35f7b`
- payload: sha `6562450e4a554a9edc3dec4dab0ab1fe0aec0c510cd63d35c5568be32f6e40a2` · json: `reports\iconf-P0b-ICONF-P0bG.json`
- воспроизведение: `.\.venv\Scripts\python.exe scripts\train_intraday_confirm.py --config configs/train_intraday_confirm.yaml --run-id ICONF-P0bG --repro`
