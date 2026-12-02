# EXP-20261202-005 — Пакет B2: блок микроструктурных признаков `M_*` (PLAN-20261202 §3 B2, фаза P2′)

- **Статус:** passed (приёмка B2 3/3; feature-блок, tooling-пакет, не гипотеза)
- **Автор/оркестратор:** opencode исполнил субагент (ses_dc90e7129f…), приёмка/интеграция — оркестратором
- **Дата:** 2026-12-02
- **Git SHA (сборки):** `3e9d212` (write-time в run.json/отчёте, до интеграционного коммита)
- **Конфиг:** `configs/microstructure_v3.yaml` (min_bars_for_features, decision_utc_time 16:05 UTC, last_hour_minutes, open_range_first_bars, z_threshold, pct_move, ma_windows 5/10/21, min_contracts…; config_sha256 в run.json)
- **Данные (входы, read-only frozen):** labels `data/processed/labels_v2/RUN-20261201-112000-b4cbe99/long` (23 890 меток); 1m-лейк candles: `RUN-20261128-211210-3fe426b` + `RUN-20261130-214437-b199927` (later-wins); daily merged — календарь
- **Сплит (наследуется от меток):** train 15 799 / val 3 827 / test 3 898
- **GPU:** не требуется (CPU-только, ~20 с/прогон ≤ 30 мин)
- **Связанные ADR:** ADR-0014 (план V2), ADR-0016 (feature set E1); **блокер данных:** ISS 1m `value=0` у фьючерсов → `amihud` из |ret|/VOLUME, `vwap_dev` из объёмно-взвешенного окна OHLC
- **Связанные документы:** [PLAN-20261202 §3 B2](../research/PLAN-20261202-max-extraction.md#L82) (P2′)

## 1. Проблема и цель (до запуска)

NOTE-20261202 (edge-first) показал отсутствие сигнала в 53 daily+1m-агрегатах; один из
главных кандидатов нового сигнального набора (P1) — **микроструктура 1m**: реализованная
волатильность (rv/bv), jump-мера, дисбаланс объёма, профиль дня, Amihud. Цель B2 —
построить блок `M_*` (F3) из существующего 1m-лейка:

- PIT строго: окно `[00:00 UTC, 16:05 UTC)` дня D (как G4), MA — по завершённым дням до D−1;
- 0 дроп строк: каждая метка получает строку блока, при тонком дне/отсутствии баров — `micro_na=True`;
- детерминизм байт-в-байт; frozen F2/labels/C-блок не трогать.

**Критерии приёмки (из плана, зафиксированы до запуска):** PIT-тест (подмена будущего),
0 строк дропнуто (23 890 = 23 890), покрытие по 16 семьям ≥80 % суммарно + отчёт,
CPU-время ≤ 30 мин, детерминизм, pytest.

## 2. Метод

- `src/nn_robot/data/features_v3.py` — M-блок добавлен аддитивно (C-код не тронут):
  - `micro_features_from_window` — 12 raw-формул: `rv_1m` (Σr²), `bv_1m` (BNS bipower,
    μ1=√(2/π)), `jump_share`=(rv−bv)/rv, `signed_volume_imbalance` (tick-rule × VOLUME),
    `vwap_dev`, `close_loc` (0..1), `amihud_intraday`=mean(|r|/VOLUME) (ISS value=0 →
    VOLUME-база, задокументировано), `volume_share_last_hour`, `open_range_break`,
    `bars_above_vwap_share`, `max_abs_ret_z` (частота |r|>3σ), `time_to_first_1pct_move`.
  - `per_day_micro_frame` — окно `[00:00, day+16:05)` UTC (begin строго < decision); дни
    с ≥`min_bars_for_features` баров; сортировка детерминирована.
  - `_rolling_prev_mean` — MA по «наблюдаемым» (finite) дням `k-w..k-1` (только прошлое),
    min_periods=w; длина n+1 → день D после последнего дня фрейма даёт последние w дней.
  - `attach_micro_to_labels` — привязка 1:1 к меткам: raw дня D из его окна (как G4); MA —
    строго по дням до D; не в фрейме → NaN + `micro_na=True` (0 дроп). `micro_coverage_report`.
- `scripts/features_v3.py` — CLI `--block C|M` (C-путь вынесен в `_build_c` без изменения
  логики, `_build_m` новый, `_load_candles` later-wins v1→v2, `_write_artifacts`).
- `configs/microstructure_v3.yaml`, `tests/test_microstructure_v3.py` (12: golden, PIT-подмены
  будущего, сдвиг окна МА, тонкий день→`micro_na`, 0-дроп, детерминизм).

## 3. Результаты (validation/населённость)

| Метрика | Значение |
|---|---:|
| rows (= метки, 0 дроп) | **23 890 / 23 890** |
| контракты / колонки | 519 / **51** (2 identity + 12 raw + 36 MA + `micro_na`) |
| coverage TOTAL (micro_na=False) | **96.76 %** (23 117/23 890) |
| 14/16 семейств (Si, AF, CR, EU, GD, GZ, LK, NA, SF, SR, SV, …) | **100 %** |
| PD / PT / BR | 93.6 % / 95.6 % / 99.9 % |
| **MMI (структурное исключение)** | **1.51 %** (9/595): MA near-illiquid — 94…1 393 баров за всю историю, <30/день → нет дня с raw; тот же корень, что «MMI 1m 0.34–0.82» в STATE §4 |
| MA-finite share | 96.9 %; `time_to_first_1pct_move` 24.1 % (1 %-движение не всегда к 16:05) |
| sha256 `micro.parquet` | `3056bb54418f0f861b2ddedcd4b43d1d1e905299db9fe525a38888fa28967c57` |
| тесты | M 12 + C 9 = **21 passed exit 0** (полный pytest 619 passed) |

**Независимый байт-репро (оркестратор):** повтор `.\scripts\run.ps1 scripts\features_v3.py
--run-id RUN-20261202-175000-tb2 --block M --out-root .tmp\repro-tb2` → micro.parquet sha
**`3056BB54…67C57` == artifact == report (MATCH)**; повтор 3-х прогонов у субагента (173000/174000/175000) идентичен.
**C-регрессия:** повтор C-блока после рефактора → `carry.parquet` sha `76AB0E50…BD6A8` == frozen C/v1 (byte-identical), coverage MMI 35.126 % и totals не изменились.

## 4. Test

Не применимо: B2 — feature-блок, обучение/кандидат не производятся; блок не читает
test-метки для отбора (labels frozen, 1:1). test-оценка сигнала — шагами D1/D2 через
единую метрику-судью T3.

## 5. Проверка

- [x] Волны 1–3 (A1–A6) — в составе финального цикла P9 (план §7). Уже покрыто:
  - pytest `tests/test_microstructure_v3.py` + `test_features_v3_carry.py` — **21 passed exit 0**;
  - PIT-тесты (подмена будущих баров/дней не меняет строку D; сдвиг окна МА меняет);
  - **независимый байт-репро** M (rerun == artifact == report sha) и **C-регрессия** (frozen byte-identical);
  - frozen F2/labels не тронуты; code-review оркестратора PIT-ядра (окно `[00:00,16:05)`, MA по дням до D — чисто);
  - C-отчёт `reports/features-C-…json` восстановлен к коммиту T2 (перегенерирован агентом при smoke — non-material, артефакт byte-identical).
- **Примечание (неблокирующее, non-material):** рефактор `_write_artifacts` не пишет
  `labels_artifact`/`daily_dirs` в C/M-отчёты (C-frozen; input-доки — в run.json). Учесть в F3.

## 6. Решение

Пакет B2 **принят** (приёмка 3/3). Блок `M_*` (F3/M/v1, 51 колонка) — вход для feature
store **F3** и обучения D1/D2; оценивается метрикой-судьёй T3.

## 7. Воспроизведение

```powershell
.\scripts\run.ps1 scripts\features_v3.py --run-id RUN-<id> --block M
.\scripts\run.ps1 -m pytest tests\test_microstructure_v3.py tests\test_features_v3_carry.py -q
```

Артефакты: `data/processed/features_v3/M/v1/{micro.parquet,manifest.json,run.json,coverage_by_family.{csv,json}}`;
отчёт `reports/features-M-v1-RUN-20261202-175000-tb2.json`.
