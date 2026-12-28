# A1 — независимое воспроизведение с нуля

VER-20261228-018-C1 (C1 brick: SURGE-3 far-queue «5m-тайминг входа при часовом решении», scripts/diag/surge_c1_timing_20261228.py).
Роль: независимое воспроизведение с нуля (reduced 2/2, решение владельца 2026-12-06). Слепой прогон: не читал
reports/surge-c1-5m-timing-20261228.* и не сверял ответ с чужими вердиктами; все числа вычислены моим прогоном.

Порядок: пре-рег AMEND-C1 (docs/experiments/TRIALS.md, строка 5122) + EXP-20261228-011 + unit-тесты → канон в
собственной .tmp-директории → RERUN с --compare → самостоятельная сверка ворот по моим числам → git-sanity.

## Проверки

| # | Проверка | Доказательство (команда + tail + file:line) | PASS/FAIL |
|---:|---|---|---|
| 1 | Пре-рег прочитан до прогона | TRIALS.md:5122-5215 (AMEND-C1: gates 1-6, parity |Δmean|≤0.01, n_test=0, canon==RERUN); EXP-20261228-011 прочитан как спецификация вопроса | PASS |
| 2 | Юнит-тесты контракта | `.\\.venv\Scripts\python.exe -m pytest tests\\test_surge_c1_timing_20261228.py -q` → выход `11 passed in 7.82s` (0 skipped) | PASS |
| 3 | Быстрый гейт | `powershell -File .\\scripts\\test_fast.ps1` → `383 passed in 8.38s`, `exit code: 0` | PASS |
| 4 | Канон в собственном каталоге | `.\\...\\surge_c1_timing_20261228.py --out .tmp\\c1_a1\\canon` → exit 0, elapsed 237.0 s; payload_sha256 `d6ce4881611c24eb983af6f782fa4a241f6f821facfbd3524f78404a81207ed3` | PASS |
| 5 | RERUN байт-в-байт | `.\\...\\surge_c1_timing_20261228.py --out .tmp\\c1_a1\\rerun --compare .tmp\\c1_a1\\canon` → RERUN_EXIT=0, `"payload_matches": true`, payload_sha256 тот же `d6ce4881…` (см. «Числа»; строго исключены elapsed/generated/payload/rerun — scripts/diag/surge_c1_timing_20261228.py:83,99-102) | PASS |
| 6 | Parity-gate | parity в каноне: `parity_d_mean 0.0`, `e7_reduced_mean 1.948`, `e7_battery_mean 1.948` → |Δ|=0.0 ≤ 0.01; `n_test_read 0` | PASS |
| 7 | n_test=0 / PIT | main() assert n_test_days==0 (scripts/diag/surge_c1_timing_20261228.py:436-438); build_5m_tables фильтрует свечи ≤ val_end (строка 141) и assert max день выхода ≤ 2025-04-23 (строки 200-201) — канон exit 0; моя независимая проверка: grid (hg_hourly_300) max day = 2025-04-23 = val_end; s0.VAL_END = 2025-04-23 23:00 (surge_d0_20261224.py:74) | PASS |
| 8 | best5m = max-mean(T10,C15) | max(1.835, 0.411) = 1.835 → T10; gates dict `best5m_variant: "T10"` — согласуется с книгами | PASS |
| 9 | Ворота 1-6 согласованы с книгами | Пересчитано из моих книг (см. «Числа»): mean 1.835>1.948 ✗; ΔCI LB −0.505>0 ✗; PBO 0.1286≤0.2 ✓; placebo 0.5938≤0.05 ✗; cost 0.653≤min(0.27,0.647+0.02)=0.27 ✗; n 1700≥100 ✓ → `gate_pass:false` | PASS |
| 10 | C15 абстенция и числа | C15 n_missed 1543 ≥ 0, n_attempts 2858, n_ep 465029 из слотов 971346 (47.87 %) — согласуется с пре-регом AMEND-C1 | PASS |
| 11 | Якорь E7 1.948 | E7-reduced 1.948 == E7-battery 1.948 == опубликованный C0 gbdt70 mean 1.948 (docs/experiments/EXP-20261228-010-c0-ensemble-fail.md:50) | PASS |
| 12 | git-sanity: никакой исходник не тронут | `git status --short`: только pre-existing изменения сессии (TRIALS.md M, EXP/VER/reports/scripts/tests ??); мои выходы — только .tmp/c1_a1 (gitignored); исходники src/scripts/tests/reports НЕ изменены мной | PASS |

## Числа

Мои воспроизведённые значения (из канона .tmp/c1_a1/canon.payload.json и вывода прогона):

| метрика | E7 (T+7'/1m, контроль) | T10 (5m-grid delay-10) | C15 (5m-confirm) |
|---|---:|---:|---:|
| mean %/мес | 1.948 | 1.835 | 0.411 |
| CI LB (B=2000, seed 20261228) | 1.331 | 1.226 | −0.233 |
| Δ CI LB (best5m−E7, парный) | — | **−0.505** | — |
| PBO (CSCV 9 конфигов) | 0.300 | 0.1286 | 0.5286 |
| placebo_p (n_perm=128) | 0.8359 | 0.5938 | 0.0703 |
| cost_drag %/мес | 0.647 | 0.653 | 0.493 |
| n_trades (≥ book n) | 1716 | 1700 | 1285 |
| n_attempts / n_missed | 1734 / 1 | 1723 / 1 | 2858 / 1543 |
| maxDD | −8.27 | −10.47 | −20.0 |
| by_year (+) | 6/7 | 6/7 | 4/7 |

- **best5m = T10** (max-mean).
- Ворота (PASS = все): 1) mean −0.113 ✗ · 2) ΔCI LB −0.505 ✗ · 3) PBO 0.1286 ✓ · 4) placebo 0.5938 ✗ ·
  5) cost 0.653 > min(0.27, 0.667) ✗ · 6) n 1700 ✓ ⇒ **gate_pass = false** (честный FAIL кирпича, как и ожидал пре-рег).
- Parity: **parity_d_mean = 0.0** (reduced 1.948 vs battery 1.948); |Δ| = 0.0 ≤ 0.01.
- **n_test_read = 0** (ADR-0044; main assert n_test_days==0, exit 0).
- canon==RERUN: payload_sha256 canon `d6ce4881611c24eb983af6f782fa4a241f6f821facfbd3524f78404a81207ed3` ==
  rerun (тот же), PAYLOAD_MATCHES=true, RERUN exit 0. Файловые SHA raw payload.json различаются (34b5c0f9… vs
  37a8f9a8…) — ожидаемо и по контракту корректно: канонный хэш исключает поля rerun/elapsed_s/generated_utc/
  payload_sha256 (surge_c1_timing_20261228.py:83; script сам сравнивает через payload_sha, а не байты файла).
- meta: thr0 0.030306; cfg_dep = {k:4, q:0.85, dec:0.65, floor:−0.02, mask:both, k_sl:2.0} (зафиксирован из
  full-батареи E7); C15 stats {n_grid_rows 971346, n_mapped 971346, n_skip 0, n_ep 465029}.
- PIT 5m-карт: grid max day 2025-04-23 = val_end; свечи фильтруются day≤val_end до построения таблиц; сырые
  candles-файлы содержат и post-val_end дни (до 2026-12-07) — ожидаемо (raw шире), но в таблицы не попадают.

## Вердикт

**REPRODUCED (PASS).**

- Канон в моём каталоге `.tmp/c1_a1/canon`: exit 0; RERUN с `--compare`: exit 0, `payload_matches: true`,
  payload_sha256 byte-идентичен (`d6ce4881…`).
- Parity-gate гигиены: |Δmean E7-reduced vs E7-battery| = 0.0 ≤ 0.01; n_test_read = 0.
- Все ворота C1 согласованы с моими воспроизведёнными книгами; `gate_pass = false` — честный FAIL кирпича по
  пре-регу AMEND-C1 (mean, ΔCI LB, placebo, cost). Никаких расхождений/блокеров с моей стороны не найдено.

Замечания (не блокеры, задокументированные):
1. Raw payload.json канона и RERUN'а байтово различаются, но канонный хэш контракта одинаков (исключённые поля) —
   контракт «canon==RERUN» удовлетворён ровно в том виде, как его определяет script (payload_sha, а не байты файла).
2. E7/T10 имеют n_missed=1 (единичный не-fill судьи), C15 — 1543 (абстенция по дизайну, n_attempts 2858 > E7 1734 —
   счётчик судьи v5 учитывает попытку повторно при отсутствии fill; пре-рег это допускает).
3. CPU-джоб ~237 с/прогон обоснован (numpy-rollout судьи, RULES §6); GPU не требуется и не использовался — скор
   gbdt70 уже обучен на GPU (EXP-009).
