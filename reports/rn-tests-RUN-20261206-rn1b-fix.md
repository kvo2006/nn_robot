# rn_tests — TASK-B · W3 q_rn harness (T-20261206-03, run RUN-20261206-rn1b-fix)

git b0f5aa5 · json sha256 f06f35306ecb50818e488dabcb42bb35cf4c740fd9ed681131e8757183ddcf91

Pre-registration: `docs/experiments/TRIALS.md` T-20261206-03 + `docs/research/PLAN-20261206-lift-program.md` §3. **test (day > 2025-09-26) не используется**: только assert + сводка.

## Сегменты (строки лейблов)
- long: train 8769 / val 2114 / test 2057 (не читается)
- short: train 8769 / val 2114 / test 2057 (не читается)

## (a) Калибровка q_rn_long vs y_long на val
- n 1741 · base 0.3573 · Brier 0.2343 · Brier_base 0.2296 · **skill -0.0205** · slope +0.1542 · **gate_a False**

| decile | n | mean_y | mean_q |
|---|---:|---:|---:|
| 0 | 175 | 0.3028571428571429 | 0.1749931382567073 |
| 1 | 174 | 0.3793103448275862 | 0.2675962581716735 |
| 2 | 174 | 0.3735632183908046 | 0.29877441624800366 |
| 3 | 175 | 0.3485714285714286 | 0.31581199152129036 |
| 4 | 173 | 0.3352601156069364 | 0.3297421870204066 |
| 5 | 174 | 0.367816091954023 | 0.34501981786612806 |
| 6 | 175 | 0.42857142857142855 | 0.35888999121529713 |
| 7 | 173 | 0.32947976878612717 | 0.3711361173604954 |
| 8 | 174 | 0.42528735632183906 | 0.38288418520456075 |
| 9 | 174 | 0.28160919540229884 | 0.40003648451690016 |

## (b) Премия y − q_rn (train+val, test исключён)
| сторона | n(quoted) | премия mean | премия median | mean_y | mean_q |
|---|---:|---:|---:|---:|---:|
| long | 8985 | 0.06840459917776912 | -0.26919999718666077 | 0.39232053422370616 | 0.3239159350459371 |
| short | 8985 | 0.020956825044488873 | -0.29064998030662537 | 0.34234835837506955 | 0.3213915333305807 |

## (c) Verbatim W1-гейт (субпроцесс)
- status: **run**
- **long**: status ok
  - block_accepted: False · passing cells 0
  - global_base_cost_ok confirm: 0.36036772216547497 · max-cell null emp_p 0.07
  - `q_rn_long`: max lift 1.0728897764356338 (bin hi), passing 0
  - `q_rn_ratio`: max lift 1.080342007353103 (bin mid), passing 0
  - `q_rn_short`: max lift 1.0541180758017492 (bin hi), passing 0
- **short**: status ok
  - block_accepted: False · passing cells 0
  - global_base_cost_ok confirm: 0.37351859419697586 · max-cell null emp_p 0.452
  - `q_rn_long`: max lift 1.0276989617160373 (bin lo), passing 0
  - `q_rn_ratio`: max lift 1.0460265930097692 (bin lo), passing 0
  - `q_rn_short`: max lift 1.0290599634061763 (bin lo), passing 0

## (4) q_rn_ratio — сокращённый W2-гейт (val, dy-строки)
- n 1281 · accuracy 0.49882903981264637 · Wilson 95% [0.471492, 0.526173]
- within-day null p 0.495 (null 0.4977131698443174±0.011057331469197754) · **gate_4 False**

## Общий вердикт блока q_rn
- (a) gate_a: **False** · (4) gate_4: **False** · (c) W1-gate: run
- PASS-формула (TRIALS): PASS ⇔ (a) И [(c) ИЛИ ΔL≥+0.10 поверх W2] — заполняет оркестратор после наличия реального блока.

