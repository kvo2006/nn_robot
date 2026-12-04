# Reconciliation приёмки геометрии метки (W0.4)

- Единственный источник правила допустимости: `configs/label_geometry_acceptance.yaml` (active profile: **`adr0020`**). Критерии читаются из YAML, не из кода (`labels_v2.acceptance`).
- А-прогоны (новый контракт): `recheck-geometry-RECHECK-FINAL-A.json`, `recheck-geometry-RECHECK-CORRIDOR-A.json`.
- Frozen-эталон чисел (не перезаписывался): `recheck-geometry-RECHECK-FINAL.json`, `recheck-geometry-RECHECK-CORRIDOR.json`.
- Точек всего: **66** (final 18 + corridor 48).
- **Числовая сверка с frozen** (поля k_sl, ratio, k_tp, h, n_tv, n_cost_ok, base_all, base_cost_ok, timeout_share, sl_share, avg_holding_days, c_R_median, cost_ok_share, b_net, ev_at_p070, required_lift_cost_ok, required_lift_all, year_base_min, year_base_max, capacity_per_month, throughput_cap_per_month): **0 расхождений** — числа (base/b_net/c_R/timeout/hold/throughput) не изменились; diff только по флагу допустимости.
- `legacy_script` воспроизводит frozen-`eligible`: **66/66** ✓ (профиль == пре-W0.4 inline-правило).

## Итог по профилям

- eligible@**adr0020** (активный): **6** / 66.
- eligible@legacy_script (исторический): **0** / 66.
- Выбранная точка ADR-0020 **1.0/1.65/H30**: ПРИНЯТА@adr0020; НЕ ПРИНЯТА@legacy_script.

## 66 точек: base/b_net/cost_ok/hold/throughput + статус по обоим профилям

| k_sl | ratio | H | base(ok) | b_net | cost_ok | hold | thr | n_ok | adr0020 | legacy_script |
|---|---|---|---|---|---|---|---|---|---|---|
| 1.5 | 1.55 | 30 | 0.416 | 1.500 | 0.888 | 9.9 | 6.4 | 11436 | **F:**b_net,hold,throughput | **F:**hold,throughput,year_spread |
| 1.25 | 1.55 | 30 | 0.414 | 1.492 | 0.802 | 7.6 | 8.2 | 10324 | **F:**b_net,hold | **F:**year_spread |
| 1.5 | 1.6 | 30 | 0.407 | 1.550 | 0.888 | 10.1 | 6.2 | 11436 | **F:**hold,throughput | **F:**hold,throughput,year_spread |
| 1.25 | 1.6 | 30 | 0.407 | 1.542 | 0.802 | 7.8 | 8.1 | 10324 | **F:**hold | **F:**year_spread |
| 1.25 | 1.65 | 30 | 0.400 | 1.592 | 0.802 | 8.0 | 7.9 | 10324 | **F:**hold,throughput | **F:**throughput,year_spread |
| 1.5 | 1.65 | 30 | 0.398 | 1.600 | 0.888 | 10.3 | 6.1 | 11436 | **F:**hold,throughput | **F:**hold,throughput,year_spread |
| 1.0 | 1.55 | 30 | 0.393 | 1.485 | 0.672 | 5.5 | 11.5 | 8651 | **F:**b_net | **F:**cost_ok,year_spread |
| 1.25 | 1.55 | 20 | 0.387 | 1.493 | 0.807 | 7.1 | 8.8 | 13544 | **F:**b_net,hold | **F:**year_spread |
| 1.0 | 1.6 | 30 | 0.385 | 1.535 | 0.672 | 5.6 | 11.2 | 8651 | **PASS** | **F:**cost_ok,year_spread |
| 1.0 | 1.55 | 20 | 0.384 | 1.485 | 0.683 | 5.2 | 12.1 | 11469 | **F:**b_net | **F:**cost_ok,year_spread |
| 1.0 | 1.65 | 30 | 0.379 | 1.585 | 0.672 | 5.8 | 10.9 | 8651 | **PASS** | **F:**cost_ok,year_spread | **← ADR-0020**
| 1.25 | 1.6 | 20 | 0.378 | 1.543 | 0.807 | 7.3 | 8.7 | 13544 | **F:**hold | **F:**year_spread |
| 1.0 | 1.6 | 20 | 0.376 | 1.535 | 0.683 | 5.3 | 11.8 | 11469 | **PASS** | **F:**cost_ok,year_spread |
| 1.25 | 1.65 | 20 | 0.370 | 1.593 | 0.807 | 7.4 | 8.5 | 13544 | **F:**hold | **F:**year_spread |
| 1.5 | 1.55 | 20 | 0.370 | 1.500 | 0.893 | 8.9 | 7.1 | 14986 | **F:**b_net,timeout,hold,throughput | **F:**hold,throughput,year_spread |
| 1.0 | 1.65 | 20 | 0.369 | 1.585 | 0.683 | 5.5 | 11.5 | 11469 | **PASS** | **F:**cost_ok,year_spread |
| 1.5 | 1.6 | 20 | 0.360 | 1.550 | 0.893 | 9.1 | 7.0 | 14986 | **F:**timeout,hold,throughput,year_base | **F:**hold,throughput,year_spread |
| 1.5 | 1.65 | 20 | 0.349 | 1.600 | 0.893 | 9.2 | 6.8 | 14986 | **F:**timeout,hold,throughput,year_base | **F:**hold,throughput,year_spread |
| 1.5 | 1.45 | 30 | 0.435 | 1.400 | 0.888 | 9.4 | 6.7 | 11436 | **F:**b_net,hold,throughput | **F:**b_net,hold,throughput,year_spread |
| 1.25 | 1.45 | 30 | 0.429 | 1.392 | 0.802 | 7.3 | 8.6 | 10324 | **F:**b_net,hold | **F:**b_net,year_spread |
| 1.5 | 1.55 | 30 | 0.416 | 1.500 | 0.888 | 9.9 | 6.4 | 11436 | **F:**b_net,hold,throughput | **F:**hold,throughput,year_spread |
| 1.25 | 1.55 | 30 | 0.414 | 1.492 | 0.802 | 7.6 | 8.2 | 10324 | **F:**b_net,hold | **F:**year_spread |
| 1.0 | 1.45 | 30 | 0.409 | 1.385 | 0.672 | 5.2 | 12.1 | 8651 | **F:**b_net | **F:**b_net,cost_ok,year_spread |
| 1.25 | 1.45 | 20 | 0.405 | 1.393 | 0.807 | 6.8 | 9.2 | 13544 | **F:**b_net,hold | **F:**b_net,year_spread |
| 1.0 | 1.45 | 20 | 0.402 | 1.385 | 0.683 | 5.0 | 12.7 | 11469 | **F:**b_net | **F:**b_net,cost_ok,year_spread |
| 0.75 | 1.45 | 30 | 0.400 | 1.377 | 0.439 | 3.5 | 18.0 | 5649 | **F:**b_net,c_R,cost_ok | **F:**b_net,c_R,cost_ok,year_spread |
| 0.75 | 1.45 | 20 | 0.395 | 1.377 | 0.447 | 3.4 | 18.5 | 7493 | **F:**b_net,c_R,cost_ok | **F:**b_net,c_R,cost_ok,year_spread |
| 1.0 | 1.55 | 30 | 0.393 | 1.485 | 0.672 | 5.5 | 11.5 | 8651 | **F:**b_net | **F:**cost_ok,year_spread |
| 1.25 | 1.7 | 30 | 0.393 | 1.642 | 0.802 | 8.2 | 7.7 | 10324 | **F:**hold,throughput | **F:**hold,throughput,year_spread |
| 1.5 | 1.45 | 20 | 0.392 | 1.400 | 0.893 | 8.6 | 7.4 | 14986 | **F:**b_net,timeout,hold,throughput | **F:**b_net,hold,throughput,year_spread |
| 1.5 | 1.7 | 30 | 0.391 | 1.650 | 0.888 | 10.5 | 6.0 | 11436 | **F:**hold,throughput | **F:**hold,throughput,year_spread |
| 0.75 | 1.45 | 14 | 0.391 | 1.376 | 0.454 | 3.3 | 19.0 | 8753 | **F:**b_net,c_R,cost_ok | **F:**b_net,c_R,cost_ok,year_spread |
| 1.0 | 1.45 | 14 | 0.388 | 1.385 | 0.691 | 4.8 | 13.2 | 13336 | **F:**b_net | **F:**b_net,cost_ok,year_spread |
| 1.25 | 1.55 | 20 | 0.387 | 1.493 | 0.807 | 7.1 | 8.8 | 13544 | **F:**b_net,hold | **F:**year_spread |
| 0.75 | 1.55 | 30 | 0.386 | 1.477 | 0.439 | 3.7 | 17.2 | 5649 | **F:**b_net,c_R,cost_ok | **F:**c_R,cost_ok,year_spread |
| 1.0 | 1.55 | 20 | 0.384 | 1.485 | 0.683 | 5.2 | 12.1 | 11469 | **F:**b_net | **F:**cost_ok,year_spread |
| 0.75 | 1.55 | 20 | 0.381 | 1.477 | 0.447 | 3.6 | 17.7 | 7493 | **F:**b_net,c_R,cost_ok | **F:**c_R,cost_ok,year_spread |
| 0.75 | 1.55 | 14 | 0.376 | 1.476 | 0.454 | 3.5 | 18.2 | 8753 | **F:**b_net,c_R,cost_ok | **F:**c_R,cost_ok,year_spread |
| 1.0 | 1.7 | 30 | 0.372 | 1.635 | 0.672 | 5.9 | 10.6 | 8651 | **PASS** | **F:**cost_ok,year_spread |
| 1.5 | 1.55 | 20 | 0.370 | 1.500 | 0.893 | 8.9 | 7.1 | 14986 | **F:**b_net,timeout,hold,throughput | **F:**hold,throughput,year_spread |
| 1.25 | 1.45 | 14 | 0.369 | 1.393 | 0.812 | 6.3 | 10.1 | 15654 | **F:**b_net,timeout | **F:**b_net,year_spread |
| 1.0 | 1.55 | 14 | 0.368 | 1.485 | 0.691 | 5.0 | 12.7 | 13336 | **F:**b_net | **F:**cost_ok,year_spread |
| 1.25 | 1.9 | 30 | 0.365 | 1.842 | 0.802 | 8.8 | 7.1 | 10324 | **F:**hold,throughput,year_base | **F:**hold,throughput,year_spread |
| 0.75 | 1.7 | 30 | 0.362 | 1.627 | 0.439 | 3.9 | 16.0 | 5649 | **F:**c_R,cost_ok | **F:**c_R,cost_ok,year_spread |
| 1.25 | 1.7 | 20 | 0.361 | 1.643 | 0.807 | 7.5 | 8.4 | 13544 | **F:**hold | **F:**year_spread |
| 1.0 | 1.7 | 20 | 0.361 | 1.635 | 0.683 | 5.6 | 11.3 | 11469 | **PASS** | **F:**cost_ok,year_spread |
| 1.5 | 1.9 | 30 | 0.359 | 1.850 | 0.888 | 11.3 | 5.6 | 11436 | **F:**hold,throughput,year_base | **F:**hold,throughput,year_spread |
| 0.75 | 1.7 | 20 | 0.357 | 1.627 | 0.447 | 3.8 | 16.4 | 7493 | **F:**c_R,cost_ok | **F:**c_R,cost_ok,year_spread |
| 0.75 | 1.7 | 14 | 0.350 | 1.626 | 0.454 | 3.7 | 16.9 | 8753 | **F:**c_R,cost_ok | **F:**c_R,cost_ok,year_spread |
| 1.0 | 1.9 | 30 | 0.349 | 1.835 | 0.672 | 6.4 | 9.8 | 8651 | **F:**year_base | **F:**cost_ok,year_spread |
| 1.25 | 1.55 | 14 | 0.348 | 1.493 | 0.812 | 6.5 | 9.7 | 15654 | **F:**b_net,timeout | **F:**year_spread |
| 1.0 | 1.7 | 14 | 0.342 | 1.635 | 0.691 | 5.3 | 12.0 | 13336 | **F:**year_base | **F:**cost_ok,year_spread |
| 1.5 | 1.45 | 14 | 0.340 | 1.400 | 0.895 | 7.6 | 8.3 | 17270 | **F:**b_net,timeout,hold,year_base | **F:**b_net,timeout,year_spread |
| 1.5 | 1.7 | 20 | 0.338 | 1.650 | 0.893 | 9.4 | 6.7 | 14986 | **F:**timeout,hold,throughput,year_base | **F:**hold,throughput,year_spread |
| 0.75 | 1.9 | 30 | 0.337 | 1.827 | 0.439 | 4.3 | 14.7 | 5649 | **F:**c_R,cost_ok,year_base | **F:**c_R,cost_ok,year_spread |
| 1.0 | 1.9 | 20 | 0.335 | 1.835 | 0.683 | 6.0 | 10.5 | 11469 | **F:**year_base | **F:**cost_ok,year_spread |
| 0.75 | 1.9 | 20 | 0.333 | 1.827 | 0.447 | 4.1 | 15.2 | 7493 | **F:**c_R,cost_ok,year_base | **F:**c_R,cost_ok,year_spread |
| 1.25 | 1.9 | 20 | 0.329 | 1.843 | 0.807 | 8.0 | 7.8 | 13544 | **F:**base,timeout,hold,throughput,year_base | **F:**base,hold,throughput,year_spread |
| 0.75 | 1.9 | 14 | 0.323 | 1.826 | 0.454 | 4.0 | 15.8 | 8753 | **F:**base,c_R,cost_ok,year_base | **F:**base,c_R,cost_ok,year_spread |
| 1.25 | 1.7 | 14 | 0.318 | 1.643 | 0.812 | 6.8 | 9.3 | 15654 | **F:**base,timeout,hold,year_base | **F:**base,timeout,year_spread |
| 1.5 | 1.55 | 14 | 0.315 | 1.500 | 0.895 | 7.8 | 8.1 | 17270 | **F:**base,timeout,hold,year_base | **F:**base,timeout,year_spread |
| 1.0 | 1.9 | 14 | 0.311 | 1.835 | 0.691 | 5.6 | 11.2 | 13336 | **F:**base,year_base | **F:**base,cost_ok,year_spread |
| 1.5 | 1.9 | 20 | 0.301 | 1.850 | 0.893 | 9.9 | 6.4 | 14986 | **F:**base,timeout,hold,throughput,year_base | **F:**base,timeout,hold,throughput,year_spread |
| 1.25 | 1.9 | 14 | 0.281 | 1.843 | 0.812 | 7.1 | 8.8 | 15654 | **F:**base,timeout,hold,year_base | **F:**base,timeout,year_spread |
| 1.5 | 1.7 | 14 | 0.280 | 1.650 | 0.895 | 8.1 | 7.7 | 17270 | **F:**base,timeout,hold,throughput,year_base | **F:**base,timeout,hold,throughput,year_spread |
| 1.5 | 1.9 | 14 | 0.242 | 1.850 | 0.895 | 8.5 | 7.5 | 17270 | **F:**base,timeout,hold,throughput,year_base | **F:**base,timeout,hold,throughput,year_spread |

_Числа взяты из А-прогонов и frozen-отчётов без пересчёта; флаги — чистой функцией `labels_v2.acceptance` по обоим профилям на одной и той же записи._
