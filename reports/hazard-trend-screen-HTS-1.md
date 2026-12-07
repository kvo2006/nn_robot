# W4-GATE screen «hazard-trend» — `HTS-1`

- H=30 k_sl=1.0 k_tp=1.65 (frozen control ADR-0020), frac_main 0.13, B=2000 seed=20261206, within-day null 999, WFCV folds=5 per-fold T'@13% >= 0.84.
- test (day > 2025-09-26) ИСКЛЮЧЁН до построения пар; assert day<=VAL_END прошёл.
- pairs 23362; adm train/val = 8769/2114; T_train 0.7406 / T_val base 0.7365 / either pooled 0.7398 (anchors OK=True).
- git 7a771384aa950e5362a781ac1d7287216e7ff33f · pool/f4/mgrid sha c27a2f9e0a5f6df6/6046ecd4abc72c60/26ab5ef4bf2f678a

## T'@13% (val) по score

| score | features | thr(train) | n | rate/мес | T' | L(vs 0.7398) | day-LB | diff_CI | null_p | by-year T' |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **PRIMARY hazard-trend** | ret_vol_corr_21, x_vol_percentile_252, htz | 0.3124 | 213 | 22.7 | **0.8122** | 1.098 | 0.7521 | [-0.0601,+0.0529] | 0.1830 | 2024:0.734, 2025:0.846 |
| CONTROL saw (якорь) | ret_vol_corr_21, x_vol_percentile_252 | 0.2480 | 190 | 20.3 | **0.8421** | 1.138 | 0.7853 | [-0.0568,+0.0509] | 0.0080 | 2024:0.764, 2025:0.874 |
| ALT-1 e_tp_over_exp_park (report) | e_tp_over_exp_park | 0.1300 | 230 | 24.5 | **0.7000** | 0.946 | 0.6289 | [-0.0711,+0.0662] | 0.7250 | 2024:0.757, 2025:0.673 |
| ALT-2 time_to_first_1pct_move_ma21 (report) | time_to_first_1pct_move_ma21 | 0.1296 | 0 | 0.0 | **nan** | nan | nan | [+nan,+nan] | nan | 2024:nan, 2025:nan |

## WFCV (per-fold T'@13%, threshold порог >= 0.84 pre-run)

| fold | n_selected | T' | fold-base either | PASS(>=0.84) |
|---|---:|---:|---:|---:|
| 0 | 117 | 0.7778 | 0.7427 | fail |
| 1 | 306 | 0.7222 | 0.7523 | fail |
| 2 | 65 | 0.7231 | 0.6934 | fail |
| 3 | 313 | 0.7284 | 0.7565 | fail |
| 4 | 172 | 0.7151 | 0.7327 | fail |

WFCV гейт-бит: **0/5** (≥4/5 → False).

## Gate T-20261206-13 (amended)

| criterion | value | target | ok |
|---|---|---|---|
| T'@13% | 0.8122 | >= 0.87 | False |
| day-block LB | 0.7521 | >= 0.80 | False |
| WFCV | 0/5 | >= 4/5 | False |
| within-day null p | 0.1830 | <= 0.05 | False |

**VERDICT (gate T-13): FAIL** — FAIL -> стоп: ceiling-decomposition + развилка владельцу (W4 НЕ запускается)

## Экономический потолок (ОТДЕЛЬНО от вердикта; сторона монетка U'=0.50)

- p = T'·0.50 = **0.4061**; L = T'/0.7398 = **1.098**
- F = fairness(0.3699,1.569) = 0.950273; EV = L·F − 1 = **+0.0433R**
- N_min = 7.5/EV = **173.3/мес** vs N_max(8 слотов) = 29.0
- %/квартал @29 = **+1.51**; @20 = +1.04
- путь к цели 9 %/кв: **False** (требуется EV·29 ≥ 7.5)

- **MATERIAL (ам. SpecAudit):** даже PASS-скрин = только ceiling-обновление, НЕ путь к цели и НЕ
  обоснование финансирования полного W4 (W4-исследование — только по явному решению владельца).
