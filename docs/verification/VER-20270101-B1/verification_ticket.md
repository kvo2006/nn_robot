# VER-20270101-B1 — панель на всём озере (шаг B1, PLAN-20270101 «FULL-STACK»)

- **Артефакт:** панель B1 (материализация): `scripts/diag/b1_lake_panel_20270101.py`,
  `tests/test_b1_lake_panel.py` (в test_fast.ps1), отчёт `reports/b1-lake-panel-20270101.{json,md}`,
  кэш `.tmp/b1_lake_hourly_20270101.parquet` (gitignored).
- **Git SHA:** 60dbfc5 (до коммита), будет зафиксирован в отчёте `audit.git_sha`.
- **Автор (не проверяет):** оркестратор (A1/A2 — независимые субагенты).
- **Критерии приёмки:** PLAN-20270101 B1 (DoD), пре-рег T-20270101-B1 (TRIALS.md), ADR-0093, гейты
  драйвера (n_test=0, parity raw бит-в-бит, adjust-базис атрибуция, признаки same-basis share≥99.9 %).
- **Пакет контекста:** `scripts/diag/b1_lake_panel_20270101.py`, `tests/test_b1_lake_panel.py`,
  `reports/b1-lake-panel-20270101.json`, `.tmp/b1_lake_hourly_20270101.parquet`,
  `.tmp/hg_hourly_300.parquet`, `data/raw/dividends/RUN-20261215-075954-4f86c04/dividends.parquet`,
  канон-функции `surge_g5_base_adjusted_v2_20261230.py`, `g5_shared_20261230.py`, `g5_dataset_20261230.py`.

## Волна 1 — воспроизведение и корректность (reduced 2/2, решение владельца 2026-12-06)

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A1 | Независимое воспроизведение с нуля | **PASS** | свои команды `scripts/diag/b1_lake_panel_20270101.py`→`logs/verification/B1/a1_verify_b1.py`: 247/23 174/1 793/64.5/0.9998, raw max_rel 0.0, базис 81+72 (diff == отчёт), dev <1e-6, n_test=0 |
| A2 | Ревью кода/логики против спецификации | **PASS** | `file:line`: hourly_agg b1:133-156, build_b1_cache :199-242, adjust_basis :370, basis_attribution :394, гейты :641-658; parity честная, n_test=0 |

## Итог

- Оба PASS: **да**
- Блокирующие замечания: нет (2 некритичных в A2: усреднение долей согласия по 51 фиче при share=1.0/maxΔ=0.0 — не влияет; молчаливый `except: continue` с видом только счётчиков)
- Что исправлено и какие волны перезапущены: нет (reduced 2/2; оба вердикта PASS без правок)
- Решение оркестратора: артефакт B1 принят, коммит `wip/lp-net`, STATE → B2
- Подпись/дата: оркестратор, 2027-01-01
