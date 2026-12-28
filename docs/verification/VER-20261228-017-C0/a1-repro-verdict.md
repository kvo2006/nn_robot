# VER-20261228-017 C0 — A1 независимое воспроизведение

> Прогоны A1: 2026-12-28, ночь (после VER-016). Слепой прогон — авторские вердикты не использовались; все числа — только из собственных прогонов A1 и чтения файлов. Скоры компонентов и батарея — frozen/read-only.

## Вердикт: REPRODUCED (PASS)

Результат C0 воспроизведён A1 независимо и полностью:

- Все 5 ворот C0, метрики книги ансамбля, книг компонентов, декорреляция и n_finite совпали с авторским каноном значение-в-значение (таблица «Факты»).
- Канон==RERUN байт-в-байт в A1-дереве (.tmp/c0_a1): max_dG=0.0, payload_matches=True, battery_payload_matches=True, payload_sha256 CANON и RERUN идентичны (27f629b2…).
- Причина различия payload_sha256 A1 (27f629b2…) и автора (23bf93ca…) — только путь ensemble-score (.tmp/c0_a1/canon.S.npz vs reports/surge-c0-ensemble-20261228.S.npz; путь-зависимость зафиксирована в пре-реге AMEND-C0). После замены пути payload_sha A1 == 23bf93ca… байт-в-байт (проверено скриптом).
- Вердикт кирпича подтверждён: **C0 = честный FAIL, кандидата нет** (4/5 ворот провалены; прошёл только placebo_n >= 100), test не читался (n_test_read=0 во всех 4 отчётах батареи).

## Факты (из прогонов A1)

### Задача 2 — независимая проверка компонентов и нормализации
| Проверка | Значение A1 | Ожидание/автор | Статус |
|---|---|---|---|
| shape каждого скор-файла | (20087, 153), float64 | (20087, 153) | OK |
| finite каждого компонента | 1 117 419 (gbdt70/n1/B1) | 1 117 419 | OK |
| per-slot signed-rank: моя реализация (scipy rankdata average) vs signed_rank_component | max|Δ| = 0.0 (все 3) | ~ 0 | OK |
| r_c диапазон | [-1.0, 1.0], NaN где NaN | (-1,1) | OK |
| Декорреляция train-only (scipy.spearmanr, независимо) | n_train_cells 498279; пары gbdt70~n1 0.437285, gbdt70~B1 0.449935, n1~B1 0.240513 | 498279; 0.437285/0.449935/0.240513 | OK (Δ=0.0) |
| G_ens независимая сборка (mean по включённым, все конечны) | finite 1 117 419; max|G_ens - script build_ensemble| = 0.0 | 1 117 419 | OK |
| G автора reports/...S.npz vs G A1 canon.S.npz | max|dG| (finite) = 0.0; finite-маска совпадает | 0 | OK |

### Задача 3 — CANON (A1, exit 0)
| Ключ | Значение |
|---|---|
| payload_sha256 | 27f629b276763da42389a48a5252f390bed9402496d22e30bead07983091aa17 |
| selected / selected_all | [gbdt70, n1, B1] / True |
| corr.pairs.abs_rho | gbdt70~n1 0.437285 · gbdt70~B1 0.449935 · n1~B1 0.240513 |
| n_finite | 1 117 419 |
| gate_mean_ens_gt_max | False (mean_ens 0.384, mean_max_comp 1.948) |
| gate_delta_ci_lb_gt_0 | False (delta_ci_lb -2.432) |
| gate_pbo_le_02 | False (pbo 0.4286) |
| gate_placebo_n_ge_100 | True (placebo_n 128) |
| gate_cost_le_027 | False (cost_drag_pct 0.448) |
| gate_pass | False |
| n_test_read | 0 |
| elapsed_s | 477.5 |

### Задача 4 — RERUN (A1, exit 0)
| Ключ | Значение |
|---|---|
| payload_sha256 | 27f629b276763da42389a48a5252f390bed9402496d22e30bead07983091aa17 (== CANON) |
| rerun.max_dG | 0.0 |
| rerun.payload_matches | True |
| rerun.battery_payload_matches | True |
| elapsed_s | 621.3 |

### Задача 5 — сверка с авторским каноном (reports/surge-c0-ensemble-20261228.payload.json)
| Ключ | Автор | A1 | Статус |
|---|---|---|---|
| payload_sha256 | 23bf93caf6b7de0faf966babd984acdb3281c713325ca353962d2de362a36b57 | проверен при чтении | OK |
| selected | [gbdt70, n1, B1] | совпало | OK |
| corr.pairs.abs_rho | 0.437285 / 0.449935 / 0.240513 | 0.437285 / 0.449935 / 0.240513 | OK |
| n_finite | 1 117 419 | 1 117 419 | OK |
| c0_gates | mean False(0.384) · ΔCI False(-2.432) · pbo False(0.4286) · placebo_n True(128) · cost False(0.448) · gate_pass False | идентично | OK |
| comp mean_pct | gbdt70 1.948 · n1 -0.086 · B1 0.138 | 1.948 / -0.086 / 0.138 | OK |
| comp ci_lb | gbdt70 1.331 · n1 -0.577 · B1 -0.382 | идентично | OK |
| книга ансамбля | mean_pct 0.384 · cost_drag 0.448 · n 1047 · worst -3.42 · maxdd -23.07 | 0.384/0.448/1047 | OK |
| ci_lb ансамбля | -0.187 | -0.187 | OK |
| component battery payload_sha (gbdt70/n1/B1) | 7b8e1100… / 0ed6bbd2… / 719f1740… | совпали байт-в-байт (общий путь .tmp/c0_components) | OK |
| payload_sha после замены ensemble path на авторский | 23bf93ca… | 23bf93ca… (== автор) | OK |

### Задача 6 — аудит
- n_test_read == 0 во всех 4 отчётах батареи A1 (gbdt70/n1/B1/ансамбль) — test не читался (ADR-0044). OK.
- fail-fast в скрипте: surge_c0_ensemble_20261228.py:276-278 — n_test_days != 0 -> AssertionError; :260-261 — --placebo-n < 100 -> SystemExit.
- батарея: surge_cand2_accept_20261228.py:776-777 — placebo_n < 100 -> ValueError; surge_a1_accept_20261227.py:235 — assert res.audit["n_test_in_aggregates"] == 0. OK.

### Задача 7 — внутренняя согласованность и вердикт кирпича
- mean_ens 0.384 не больше max(mean компонентов = gbdt70 1.948) ⇒ gate_mean False — корректно.
- Δ CI LB = -2.432 отрицательный (ансамбль хуже лучшего компонента в попарной месяц-серии) ⇒ gate_delta False — корректно.
- PBO 0.4286 > 0.2, cost 0.448 > 0.27 ⇒ обе False. placebo_n 128 >= 100 ⇒ True.
- Итог: 4/5 ворот FAIL, gate_pass=False ⇒ **C0 = честный FAIL, кандидата нет** — вердикт автора сходится.
- Ансамблевая книга (судья v5): verdict «МАРГИН-ПРИЁМКА FAIL» — подтверждено (mean 0.384 < 3.0 и т.д.); TP 35/1047 (3.3 %), что согласуется с «D@8 ≠ книга» (B1).

## Команды и exit-коды

| # | Команда (A1, из D:\Projects\nn_robot) | Результат | Exit |
|---|---|---|---|
| 1 | .venv\Scripts\python.exe - (inline: load_component + независимый signed-rank, все 3 компонента) | shape/finite OK, max|Δ|=0.0 | 0 |
| 2 | .venv\Scripts\python.exe - (inline: независимая декорреляция scipy.spearmanr) | n_train_cells 498279, пары совпали | 0 |
| 3 | .venv\Scripts\python.exe - (inline: независимая сборка G_ens) | finite 1 117 419, max|Δ|=0.0 | 0 |
| 4 | .venv\Scripts\python.exe -m pytest tests\test_surge_c0_ensemble_20261228.py -q | 14 passed in 1.48s | 0 |
| 5 | .venv\Scripts\python.exe - (inline: G автора vs G A1) | max|dG|=0.0, маски совпали | 0 |
| 6 | .\scripts\run.ps1 scripts\diag\surge_c0_ensemble_20261228.py --components --out .tmp\c0_a1\canon | payload 27f629b2…, gate_pass False, n_test_read 0 | 0 |
| 7 | .\scripts\run.ps1 scripts\diag\surge_c0_ensemble_20261228.py --components --compare .tmp\c0_a1\canon --out .tmp\c0_a1\canon | max_dG 0.0, payload_matches True, battery True | 0 |
| 8 | .venv\Scripts\python.exe - (inline: comp payload_sha == автор; после замены пути sha == 23bf93ca…) | совпали | 0 |

Консольные логи: logs/console/20261228_215058_scripts_diag_surge_c0_ensemble_20261228.py.log (CANON) и 20261228_220031_...log (RERUN). Артефакты A1: .tmp/c0_a1/canon.{json,payload.json,md,S.npz}.

## Kоманда воспроизведения

`сначала CANON:` .\scripts\run.ps1 scripts\diag\surge_c0_ensemble_20261228.py --components --out .tmp\c0_a1\canon

`затем RERUN:` .\scripts\run.ps1 scripts\diag\surge_c0_ensemble_20261228.py --components --compare .tmp\c0_a1\canon --out .tmp\c0_a1\canon

(A1 выполнил обе, exit 0/0, payload 27f629b2… дважды, max_dG=0.0).

## Подтверждение для владельца

Подтверждаю: результат C0 воспроизведён A1 **байт-в-байт дважды** (CANON и RERUN в .tmp/c0_a1, max_dG=0.0, payload_sha идентичны, battery_payload_matches=True). Все воротные числа, книги компонентов, декорреляция и скор-матрица совпадают с авторским каноном значение-в-значение. Единственное отличие payload_sha — путь ensemble-score (ожидаемая путь-зависимость пре-рега). Вердикт **«C0 = честный FAIL, кандидата нет» подтверждаю; test не читался (n_test_read=0). Каждое число в этом файле получено командой/чтением файла, ничего не выдумано.
