# EXP-20261202-007 — Фаза P2: PIT-фильтр ликвидности (A3) + халты/аукционы (A4) + препроцессинг НС (A6)

- **Статус:** done (гигиена данных, P2 закрыт; tooling-пакет, не гипотеза). A3-приёмка «±5 п.п. стабильности» — **зафиксирована недостижимой** (решение — ADR-0019, предложено)
- **Автор/оркестратор:** opencode исполнил субагент (ses_dc8796107f…), приёмка/независимый байт-репро — оркестратором
- **Дата:** 2026-12-02
- **Git SHA (сборки):** `7644aeb` (write-time в run.json/отчётах, до интеграционного коммита)
- **Данные (входы, read-only frozen):** labels `RUN-20261201-112000-b4cbe99` (23 890), v3 daily `RUN-20261202-114407-209a008/daily` (A5: NUMTRADES/OPENPOSITIONVALUE/…, 523/523 front), 1m-лейк v1+v2 (скан-только), front `RUN-20261201-062645-b199927`
- **GPU:** не требуется (CPU-только)
- **Связанные ADR:** ADR-0014/0016/0018; **ADR-0019 (предложено)** — семантика порогов A3 при нестационарности оборота
- **Связанные документы:** [PLAN-20261202 §2 A3/A4/A6](../research/PLAN-20261202-max-extraction.md#L56), §7 P2

## 1. Проблема и цель (до запуска)

Убрать из обучающей популяции строки с PIT-дефектами ликвидности и подготовить признаки к НС:
- **A3** — PIT-фильтр ликвидности (as-of D−1: медианный оборот 20д ≥ 50 млн ₽, NUMTRADES ≥ 500/день, Amihud в верхнем квартиле train); критерий — стабильность выживаемости по годам ±5 п.п., дропы по сегментам в manifest.
- **A4** — флаги halt-дней и аукционных минут; «0 строк с ценой аукционной минуты»; halt-дни не входят в train-окна.
- **A6** — препроцессинг для НС: rank-gauss/winsor/NaN-маска/кластерные эмбеддинги; параметры только из train; байт-детерминизм.

## 2. Метод

- **A3** — `src/nn_robot/data/liquidity_v3.py`: `liquidity_series` (as-of оборот=VOLUME×CLOSE, NUMTRADES), `contract_window_stats` (20 завершённых торговых дней строго до D), `amihud_threshold` (q75 по train), `liquidity_pass_mask`, `liquidity_drop_stats`; CLI `scripts/a3_liquidity.py`; конфиг `configs/liquidity_v3.yaml`. Артефакт `data/processed/liquidity_v3/L/v1/liquidity.parquet` (метки-выровненный) + drop_stats.
- **A4** — `src/nn_robot/data/halts_v3.py`: `completed_trade_days`, `is_halt_mask`, `auction_bar_mask`; CLI `scripts/a4_halts.py` (полный 1m-скан v1+v2 лейков: 29 192 728 баров; `--no-candles-scan` для итераций); конфиг `configs/halts_v3.yaml`.
- **A6** — `src/nn_robot/data/preprocess_v3.py`: winsor (0.1/99.9) по train → rank-gauss (эмпирическая CDF train → N(0,1)) → NaN-маска `<c>__na` + na_fill → `cluster_id` (вместо one-hot); пос-ячеечная трансформация (инвариант порядка внутри дня); параметры persist (NPZ+JSON); CLI `scripts/preprocess_v3.py`; конфиг `configs/preprocess_v3.yaml`.
- Тесты: `tests/test_{liquidity,halts,preprocess}_v3.py` (26).

## 3. Результаты (независимый байт-репро оркестратора)

| Блок | Метрика | Значение |
|---|---|---|
| **A3 L/v1** | kept | **13 829/23 890 = 57.9 %**; train 0.553 / val 0.593 / test 0.672; **годовой разброс 16.97 п.п.** (2022 0.494 → 2026 0.663) → `stability_ok=False` (честно) |
| | sha `liquidity.parquet` | `b49d705833…9fab4c3` = **repro MATCH** (детерминизм True; повторы RUN-P2A3/RUN-P2A3b/repro) |
| **A4 H/v1** | is_halt / аукцион | **0 halt-строк** (placeholder-дни уже дропает `normalize_daily`); 1m-скан 29 192 728 баров: volume≤0 **0**, auction_window **0**, auction_price_rows **0** → «0 строк с ценой аукционной минуты» выполнена |
| | sha `halts.parquet` | `95ba9418…7727b9e` = **repro MATCH** |
| **A6 PP3/v1** | smoke | train 500 строк × 3 фичи (`ret_21`,`carry_0`,`ami_vwap`) + `family`→5 cluster_id; параметры **только из train**; winsor→rank-gauss→NaN-маска+na_fill |
| | sha `params.npz`/`params.json` | `d415a6f4…2a1f0` / `f977d163…63fbb` = **repro MATCH** |
| pytest | | P2-специфика **26 passed exit 0** (изолированно); полный suite временно красный из-за WIP P3 (13 тестов P3, вне scope) |

Evidence-скрипты и временные конфиги: `.tmp/tp2_a6_smoke_train.parquet`, `.tmp/repro-p2-*.yaml`, `.tmp/repro-p2/{L,H,PP3}/`.

## 4. Test

Не применимо: фильтры/препроцессинг, кандидат не производится. **Внимание:** A3 в абсолютных
порогах даёт test 0.672 vs train 0.553 — test-генерация «легче»; применять в F3 только после
решения ADR-0019 (варианты: относительные пороги / эпоховая коррекция / не применять по умолчанию).

## 5. Проверка

- [x] Волны 1–3 (A1–A6) — в составе финального цикла P9. Уже покрыто:
  - **независимый байт-репро L/H/PP3** (оркестратор, повторы в `.tmp/repro-p2` — sha MATCH по всем трём);
  - 26 тестов PASS; PIT-тесты (as-of D−1, пороги на train);
  - **A4**: полный 1m-скан подтвердил «0 аукционных баров в ISS» (маска готова к timetable-включению);
  - frozen не тронуты; P2/P3 файлы не пересекаются (проверено `git status`).
- **Находка (material, решает владелец):** ADR-0019 — абсолютные пороги A3 дают эпоховую
  нестабильность 16.97 п.п. (не достижим критерий ±5 п.п.); кандидаты решения — относительные
  пороги / эпоховая коррекция / не применять по умолчанию (ablative).

## 6. Решение

Пакет P2 **принят** (приёмка 3/3: код+байт-репро+26 тестов). Применение A3-фильтра в F3 —
**после решения владельца по ADR-0019** (по умолчанию не применять; L-блок как ablative-вариант).
A4/A6 готовы к использованию в F3/D1 (A6 — обязательный вход НС D2/D3).

## 7. Воспроизведение

```powershell
.\scripts\run.ps1 scripts\a3_liquidity.py --run-id RUN-<id>
.\scripts\run.ps1 scripts\a4_halts.py --run-id RUN-<id>
.\scripts\run.ps1 scripts\preprocess_v3.py --run-id RUN-<id> --train-parquet <F3-train>.parquet --cluster-col family --feature-cols "f1,f2,..."
.\scripts\run.ps1 -m pytest -q tests\test_liquidity_v3.py tests\test_halts_v3.py tests\test_preprocess_v3.py
```

Артефакты: `data/processed/{liquidity_v3/L/v1, halts_v3/H/v1, preprocess_v3/PP3/v1}` (gitignored);
отчёты `reports/{liquidity-L-v1-RUN-P2A3.json, halts-H-v1-RUN-P2A4.json, preprocess-PP3-v1-smoke-a6.json, P2-A3-A4-A6.md}`.
