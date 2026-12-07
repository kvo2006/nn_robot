# Structural first-passage T' kill-test — `TREND-P0a-verify1`

- H=30 k_sl=1.0 k_tp=1.65 (frozen control, ADR-0020), frac 0.13, B=2000 seed=20261206, test NOT read.
- Pairs: train/val adm_30 = 8769/2114; T_train 0.7406 / T_val base 0.7365 / n_val_T 1557 / 197 days (anchors OK=True).
- git 61eb33eae54547615d8692a7da91a1ab9d5d0662

## Модель (sklearn LR, 21 params: log_width, jump_share, vr_5_21, vol_of_vol, xcorr_21 + 15 family dummies (16-1), tau fixed 1.0 NOT estimated)

- Monotonicity pre-registered: `beta_width >= 0`; fitted train sign -> `beta_log_width = -0.3793` (sign OK=False).
- HAR-RV(log) OLS fit rows 8687 (coefs beta0=-3.533, beta_d=0.011, beta_w=0.246, beta_m=0.494).

## Gate (val, primary 13%)

| bit | value | gate |
|---|---|---|
| T'@13% | **0.7289** | >= 0.87 |
| day-block LB | 0.6727 (diff_CI [-0.0562,+0.0520]) | >= 0.80 |
| WFCV | 0/5 | >= 4/5 |
| within-day null | p=0.6336 (random 0.7359±0.0250) | <= 0.05 |
| Brier skill | -0.0092 (main 0.19616, atr 0.19437, n 2102) | > 0 |

**Selection**: n_pop 2102 (coverage 0.9943), k=273, n_sel 273, rate 29.10/мес.

## Вердикт (TRIALS amendment 5): **FAIL**

- PASS (все биты) → структурный T'-движок найден, в леджедр, композит T'·U'.
- PARTIAL (0.84≤T'<0.87 ∧ LB≥0.80) → T' в леджедр, центр тяжести на U'/ёмкость.
- FAIL (T'<0.84 ИЛИ LB<0.80) → вернуть T'=0.8421, FAIL в леджедр (ADR-0024).

## Отчёты (не гейт)

- saw-channel контроль T'@13% = 0.8421 (EXP-20261207-001, статичный, НЕ пересчитывается); always-T val 0.7365.
- by_year: 2024: 0.7547 (n 106); 2025: 0.7126 (n 167)
- max-cell null p=0.0100 (best xcorr_21_lo, obs 0.8145).
- n_cross proxy: spearman vs p_hat -0.0087, mean sel 1.6410 / all 1.6088.