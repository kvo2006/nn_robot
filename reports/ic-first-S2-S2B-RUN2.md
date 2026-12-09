# xsec-s2b RUN-20261209-095210-8a75259

- **verdict**: `FAIL` (trial T-20261208-13)
- **panel**: `data/reference/xsec_panel/RUN-20261208-xsec1/panel.parquet`
- **cost_one_way**=0.0007 **hold**=5 **train_end**=2023-09-12
- **git_sha** 8a75259 / generated 2026-12-09T09:52:10.949655+00:00
- **payload_sha256**: `1f72de6e10207057c7c3e0de32b3809c962ad0ea4a504e5e67130bec83528222`
- **test read but never used days**: 412
- **config**: {'issuesize_source': 'cache', 'issuesize_n': 263, 'one_min_root': 'data/raw/moex_shares/RUN-20261207-224128-ca68936/candles', 'rgbitr': 'data/raw/w1_basis/RUN-20261203-183500-w1bv/rgbitr.parquet', 'month_end_days': 3, 'rateb_window': 126, 'rateb_min_periods': 63, 'rateb_z_window': 126, 'rateb_z_min': 63}

| signal | seg | rankIC | t | IC-days | mono | gross bps/d | turn/d | net Sh | net %/mo | down/up bps | pass |
|---|---|---|---|---|---|---|---|---|---|---|---|
| F1a_size | train | +0.0053 | +0.88 | 789 | -0.867 | -4.60 | 0.0500 | -0.397 | -0.867 | -10.5/+1.0 |  |
| F1a_size | val | +0.0008 | +0.11 | 396 | -0.018 | -0.91 | 0.0347 | -0.119 | -0.227 | -1.3/-0.4 |  |
| F4a_flow | train | +0.0070 | +1.16 | 789 | +0.939 | +1.87 | 0.3255 | -0.075 | -0.071 | +1.9/+1.9 |  |
| F4a_flow | val | -0.0329 | -4.91 | 396 | -0.188 | +0.62 | 0.3247 | -0.484 | -0.327 | +0.6/+0.7 |  |
| F4b_oc | train | -0.0120 | -1.79 | 789 | +0.818 | +1.33 | 0.3274 | -0.144 | -0.168 | +1.1/+1.6 |  |
| F4b_oc | val | -0.0382 | -5.00 | 396 | -0.224 | +0.58 | 0.3229 | -0.439 | -0.333 | -0.3/+1.7 |  |
| F4c_vwapdev | train | -0.0390 | -5.56 | 789 | -0.345 | +0.30 | 0.3248 | -0.313 | -0.347 | +0.4/+0.2 |  |
| F4c_vwapdev | val | -0.0706 | -8.75 | 396 | -0.830 | -0.51 | 0.3203 | -0.665 | -0.545 | -0.2/-0.9 |  |
| F5a_rateb | train | -0.0040 | -0.61 | 789 | -0.273 | -0.16 | 0.1284 | -0.067 | -0.186 | -1.0/+0.6 |  |
| F5a_rateb | val | -0.0078 | -1.20 | 396 | +0.042 | -0.84 | 0.0980 | -0.159 | -0.302 | -3.8/+3.0 |  |
| F6a_monthend | train | +0.0063 | +0.34 | 115 | -0.067 | +1.24 | 0.1691 | +0.006 | +0.009 | +2.9/-0.3 |  |
| F6a_monthend | val | -0.0003 | -0.01 | 57 | +0.321 | +0.10 | 0.1622 | -0.183 | -0.206 | +2.2/-2.6 |  |

## corr (Pearson daily gross, common active train days)
| pair | corr |
|---|---|
| F1a_size<->F4a_flow | 0.1248 |
| F1a_size<->F4b_oc | -0.0208 |
| F1a_size<->F4c_vwapdev | -0.0449 |
| F1a_size<->F5a_rateb | 0.1467 |
| F1a_size<->F6a_monthend | 0.0265 |
| F1a_size<->lowturn | 0.014 |
| F4a_flow<->F4b_oc | 0.5609 |
| F4a_flow<->F4c_vwapdev | 0.4124 |
| F4a_flow<->F5a_rateb | 0.0013 |
| F4a_flow<->F6a_monthend | 0.3015 |
| F4a_flow<->lowturn | -0.137 |
| F4b_oc<->F4c_vwapdev | 0.5642 |
| F4b_oc<->F5a_rateb | 0.0135 |
| F4b_oc<->F6a_monthend | 0.138 |
| F4b_oc<->lowturn | -0.2009 |
| F4c_vwapdev<->F5a_rateb | 0.0026 |
| F4c_vwapdev<->F6a_monthend | 0.1215 |
| F4c_vwapdev<->lowturn | -0.0376 |
| F5a_rateb<->F6a_monthend | -0.0073 |
| F5a_rateb<->lowturn | -0.0488 |
| F6a_monthend<->lowturn | -0.187 |

## done_when / вердикт
- **n_pass_signals**: 0 / 6
- **corr_gate_ok**: False (violations ['F4a_flow<->F4b_oc', 'F4a_flow<->F4c_vwapdev', 'F4a_flow<->F6a_monthend', 'F4b_oc<->F4c_vwapdev'])
- **sum_ir2**: 0.0 (components []) gate_ok=False
- **best_partial**: n=0 subset=[] sum_ir2=0.0
- **verdict**: `FAIL`

## per-signal failed bits
| signal | seg | failed bits | year-fail | coverage-holes |
|---|---|---|---|---|
| F1a_size | train | ['rank_ic_ge_0.02', 'monotonicity_ge_0.3', 'gross_bps_day_ge_2.0', 'net_sharpe_mo_ge_0.25'] | [] | [2019] |
| F1a_size | val | ['rank_ic_ge_0.02', 'monotonicity_ge_0.3', 'gross_bps_day_ge_2.0', 'net_sharpe_mo_ge_0.25', 'no_flip', 'year_sign_ok'] | [2023, 2025] | [] |
| F4a_flow | train | ['rank_ic_ge_0.02', 'gross_bps_day_ge_2.0', 'net_sharpe_mo_ge_0.25', 'year_sign_ok'] | [2021, 2023] | [2019] |
| F4a_flow | val | ['rank_ic_ge_0.02', 'monotonicity_ge_0.3', 'gross_bps_day_ge_2.0', 'net_sharpe_mo_ge_0.25', 'year_sign_ok'] | [2023, 2024, 2025] | [] |
| F4b_oc | train | ['rank_ic_ge_0.02', 'gross_bps_day_ge_2.0', 'net_sharpe_mo_ge_0.25', 'year_sign_ok'] | [2020, 2021, 2022, 2023] | [2019] |
| F4b_oc | val | ['rank_ic_ge_0.02', 'monotonicity_ge_0.3', 'gross_bps_day_ge_2.0', 'net_sharpe_mo_ge_0.25', 'year_sign_ok'] | [2023, 2024, 2025] | [] |
| F4c_vwapdev | train | ['rank_ic_ge_0.02', 'monotonicity_ge_0.3', 'gross_bps_day_ge_2.0', 'net_sharpe_mo_ge_0.25', 'year_sign_ok'] | [2020, 2021, 2022, 2023] | [2019] |
| F4c_vwapdev | val | ['rank_ic_ge_0.02', 'monotonicity_ge_0.3', 'gross_bps_day_ge_2.0', 'net_sharpe_mo_ge_0.25', 'no_flip', 'year_sign_ok'] | [2023, 2024, 2025] | [] |
| F5a_rateb | train | ['rank_ic_ge_0.02', 'monotonicity_ge_0.3', 'gross_bps_day_ge_2.0', 'net_sharpe_mo_ge_0.25', 'year_sign_ok'] | [2021, 2022] | [2019] |
| F5a_rateb | val | ['rank_ic_ge_0.02', 'monotonicity_ge_0.3', 'gross_bps_day_ge_2.0', 'net_sharpe_mo_ge_0.25', 'year_sign_ok'] | [2023, 2024] | [] |
| F6a_monthend | train | ['rank_ic_ge_0.02', 'monotonicity_ge_0.3', 'gross_bps_day_ge_2.0', 'net_sharpe_mo_ge_0.25', 'year_sign_ok'] | [2022] | [2019, 2020, 2023] |
| F6a_monthend | val | ['rank_ic_ge_0.02', 'gross_bps_day_ge_2.0', 'net_sharpe_mo_ge_0.25', 'no_flip', 'year_sign_ok'] | [2024] | [2023, 2025] |

## registered coverage blockers

- **F1b_div**: BLOCKED-for-data: dividends недоступны публично (у securities/{secid}.json блок dividends отсутствует; iss/cci/corp-actions/dividends отдаёт HTML-auth-стену).
- **F2_basis**: infeasible-by-coverage: фьючерс на отдельные акции покрывает 4/494 имён (SBRF/GAZR/LKOH/AFLT) - кросс-секционный ранг нуждается в >=40 имён/день.
- **F3_iv**: infeasible-by-coverage: опционы на отдельные акции покрывают 4/494 имён.
- **F5b_banks**: infeasible: нет секторной классификации на диске (report-only).

## lowturn reference (base)
- val net_sharpe_mo: 0.144
- train: {'rank_ic': 0.0241, 'monotonicity': 0.333, 'gross_bps_day': 3.25, 'net_sharpe_mo': 0.11}
- val: {'rank_ic': 0.0341, 'monotonicity': 0.527, 'gross_bps_day': 3.38, 'net_sharpe_mo': 0.144}