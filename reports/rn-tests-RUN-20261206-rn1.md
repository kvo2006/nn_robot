# rn_tests — TASK-B · W3 q_rn harness (T-20261206-03, run RUN-20261206-rn1)

git b0f5aa5 · json sha256 3dbda9fa22c88c013b35989e8ddca70709ae03f330d80cfdfc42760f0726186c

Pre-registration: `docs/experiments/TRIALS.md` T-20261206-03 + `docs/research/PLAN-20261206-lift-program.md` §3. **test (day > 2025-09-26) не используется**: только assert + сводка.

## Сегменты (строки лейблов)
- long: train 8769 / val 2114 / test 2057 (не читается)
- short: train 8769 / val 2114 / test 2057 (не читается)

## (a) Калибровка q_rn_long vs y_long на val
- n 2114 · base 0.3713 · Brier nan · Brier_base 0.2334 · **skill +nan** · slope +nan · **gate_a False**

| decile | n | mean_y | mean_q |
|---|---:|---:|---:|
| 0 | 2114 | 0.37133396404919583 | nan |
| 1 | 0 | - | - |
| 2 | 0 | - | - |
| 3 | 0 | - | - |
| 4 | 0 | - | - |
| 5 | 0 | - | - |
| 6 | 0 | - | - |
| 7 | 0 | - | - |
| 8 | 0 | - | - |
| 9 | 0 | - | - |

## (b) Премия y − q_rn (train+val, test исключён)
| сторона | n(quoted) | премия mean | премия median | mean_y | mean_q |
|---|---:|---:|---:|---:|---:|
| long | 8985 | 0.06840459917776912 | -0.26919999718666077 | 0.39232053422370616 | 0.3239159350459371 |
| short | 8985 | 0.020956825044488873 | -0.29064998030662537 | 0.34234835837506955 | 0.3213915333305807 |

## (c) Verbatim W1-гейт (субпроцесс)
- status: **run**
- **long**: status failed
  - returncode 0: 
- **short**: status failed
  - returncode 0: 

## (4) q_rn_ratio — сокращённый W2-гейт (val, dy-строки)
- n 1281 · accuracy 0.49882903981264637 · Wilson 95% [0.471492, 0.526173]
- within-day null p 0.495 (null 0.4977131698443174±0.011057331469197754) · **gate_4 False**

## Общий вердикт блока q_rn
- (a) gate_a: **False** · (4) gate_4: **False** · (c) W1-gate: run
- PASS-формула (TRIALS): PASS ⇔ (a) И [(c) ИЛИ ΔL≥+0.10 поверх W2] — заполняет оркестратор после наличия реального блока.

