# VER-20261201-008 — V2 данные T1–T3 (front-календарь, ISS-ингест/QA, daily-метки + sweep)

- **Артефакт:** код (`src/nn_robot/data/{front_v2,ingest_v2,labels_v2}.py`,
  `scripts/{build_front_universe,ingest_front,labels_daily,label_sweep}.py`,
  `configs/{universe_v2,ingest_v2,labels_v2}.yaml`), данные (T1 front-календарь,
  T2 ISS-лейк + QA, T3 labels_v2 + sweep k/k/H) — этап T1–T3 по `docs/PROJECT_PLAN_V2.md`
  (ADR-0014), ветка `wip/phase2-v2`.
- **Git SHA:** `b4cbe99` (плюс финальные правки после sweep/freeze — фиксируется в записях)
- **Автор (не проверяет):** opencode (оркестратор) — автор артефактов
- **Оркестратор:** opencode + владелец (kvo2006)
- **Критерии приёмки:**
  - T1: `docs/architecture/front-universe.md` §2, PROJECT_PLAN_V2 §2.2/§2.4 —
    front по max OI (fallback volume), 16 семейств 2019–2026, покрытие 1m ≥0.95/год
    (задокументированные исключения не блокируют), roll/expiry-поля.
  - T2: PROJECT_PLAN_V2 §2.4 QA-гейты: покрытие ≥95% (или документированные
    исключения: MA-семья, halt 2022-02/03, тонкая ликвидность), OHLC-инварианты,
    дубли `(secid, begin)`, сверка ISS↔T-Invest (open ≥99.5%, |Δclose|>0.1% ≤10%),
    манифест+SHA256, fail-fast.
  - T3: PROJECT_PLAN_V2 §3–4: одно решение/день, ATR PIT, SL-first, гэп open+slip,
    split по торговым дням 70/15/15 (val,test ≤15%), purge=H, embargo=5, sweep **только
    на train/val** (test не трогается), целевая событийность 8–15%, `b_net ≥ 1.7`,
    выбор по EV/покрытию/стабильности по годам; freeze меток + manifest/SHA256/run.json.
- **Пакет контекста (для субагентов):** см. отдельные пакеты A1–A6; ключевые файлы:
  - `docs/PROJECT_PLAN_V2.md` §1–4, 12
  - `docs/architecture/front-universe.md`, `docs/decisions/ADR-0013.md`, `ADR-0014.md`
  - `src/nn_robot/data/front_v2.py`, `ingest_v2.py`, `labels_v2.py`
  - `configs/universe_v2.yaml`, `ingest_v2.yaml`, `labels_v2.yaml`
  - Артефакты:
    - `data/reference/front_v2/RUN-20261201-062645-b199927/front_calendar.parquet` (+manifest)
    - `data/raw/moex_iss_v2/RUN-20261130-214437-b199927/` (daily/candles/specs/qa/run.json)
    - `data/processed/labels_v2/labels-default-k2.0-kt3.4-h3/long/` (523 parquet + manifest.json)
    - `reports/labels-labels-default-k2.0-kt3.4-h3-long.json`
    - sweep: `reports/label-sweep-<run>.{json,md}` (+ freeze-метки после выбора k/k/H)

## Заявленные оркестратором цифры (для сравнения)

- T1 `RUN-20261201-062645-b199927`: front 28 843 строки, 16 семейств, 523 контракта,
  gap-дней 80 (0.28%), диапазон 2019-01-10…2026-11-30, coverage pairs 624/624 (100% с ≥1 1m),
  config_hash `42dd7f1a…`.
- T2 `RUN-20261130-214437-b199927`: resolve 1404, daily 768 контрактов, candles 523/523
  (7 488 чанков, 0 ошибок), specs 63/759 metadata_not_served; QA: coverage_fail 28
  (документировано), ohlc_violations 4 (дефектная минута ISS 2022-04-27 10:27 UTC),
  duplicate 0, crosscheck 5/5 PASS (ISS≈T-Invest, max diff 0.00%).
- labels default (k=2.0/3.4, H=3): samples 25 978, y_rate 1.82%, timeout 88.6%, gap_sl 0.12%.
- **sweep + freeze (ADR-0015):** `sweep-ext-20261201-2` (cost-aware, `c_R≤0.10`, cost_ok≥0.70, rate 9–15%, b_net≥1.9, H≤7) → **1 eligible: 1.5/3.0/H7** (rate 10.25%, b_net 1.937, EV +0.0103R, cost_ok 72.3%). 1.25 отклонён (c_R>0.10, EV<0), H8 — capacity. Frozen labels `RUN-20261201-112000-b4cbe99`: **23 890 меток, y_rate 10.9%, timeout 53.4%**; train 15 799/1 800, val 3 827/403, **test 3 898/362** (2025-10-03…2026-11-11); test не использовался для выбора.

## Волна 1 — воспроизведение и корректность

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A1 | Независимое воспроизведение с нуля | PASS/FAIL | команды, числа, SHA256 |
| A2 | Ревью кода/логики против спецификации | PASS/FAIL | `file:line`, тесты |

## Волна 2 — данные и статистика

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A3 | Утечки, point-in-time, выживаемость, roll | PASS/FAIL | проверки, запросы, границы |
| A4 | CV, калибровка, CI, множественные сравнения | PASS/FAIL | метрики, расчёты |

## Волна 3 — адверсариальная и операционная

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A5 | Стресс: гэпы, ликвидность, API, издержки | PASS/FAIL | сценарии, результаты |
| A6 | Приёмка, runbook, документация | PASS/FAIL | чек-лист, ссылки |

## Итог

- Все 6 PASS: **да/нет**
- Блокирующие замечания:
- Что исправлено и какие волны перезапущены:
- Решение оркестратора:
- Подпись/дата:

> Вердикт без доказательств недействителен. Автор артефакта не может быть проверяющим.
