# VER-20261201-008 — V2 данные T1–T3 (front-календарь, ISS-ингест/QA, daily-метки + sweep)

- **Артефакт:** код (`src/nn_robot/data/{front_v2,ingest_v2,labels_v2}.py`,
  `scripts/{build_front_universe,ingest_front,labels_daily,label_sweep}.py`,
  `configs/{universe_v2,ingest_v2,labels_v2}.yaml`), данные (T1 front-календарь,
  T2 ISS-лейк + QA, T3 labels_v2 + sweep k/k/H) — этап T1–T3 по `docs/PROJECT_PLAN_V2.md`
  (ADR-0014), ветка `wip/phase2-v2`.
- **Git SHA:** `4737143` (freeze 1.5/3.0/H7) → финальные правки (split_summary, docs, verification) — `126ead2` (вся серия T1–T3: `e98054e..126ead2`)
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
| A1 | Независимое воспроизведение с нуля | **PASS** | 4 подшага с нуля на `4737143` (worktree clean): T1 front байт-идентичен эталону (parquet `27DC6D97…` в двух независимых build, manifest.pipeline csv-дигест `575bbcb9…`); frozen labels `23890`/10.91% совпали, **519/519** parquet sha256 == эталонный manifest (0 несовпадений, 0 пропусков; 4 zero-row-контракта BRG9/MAU3/MAZ2/SFM1 без файла в обоих); cost-aware sweep eligible=1 best 1.5/3.0/H7 (все 12 грид-метрик равны: b_net 1.936936, event_rate 0.10253, ev_net 0.010347, cost_ok 0.723071); QA офлайн coverage_fail=28, ohlc_violations=4 (реальные дефекты минуты 2022-04-27 10:27 UTC против каноничных `1m.parquet`), crosscheck 5/5 ok. Разбор метрик заявлено/получено в отчёте A1. |
| A2 | Ревью кода/логики против спецификации | **PASS** (6 LOW) | `_attach_costs` — **точное зеркало** `CostModel.breakdown` (costs.py:232-277), сходится 1-в-1; freeze 1.5/3.0/H7 ⇄ ADR-0015 ⇄ отчёты сходятся; тесты 60 passed (T2/T3) + полный pytest 507. LOW (не блокируют): front_v2.py:326-349 fallback max_volume не в ранжировании; ingest_v2.py:976-979 crosscheck n_common ~2×; coverage<0.95 без fail-fast; label_sweep.py:146 `CostModel()` на дефолтах; crosscheck сверяет только close; contract_families.yaml Si fee 3.88 vs 3.81. |

## Волна 2 — данные и статистика

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A3 | Утечки, point-in-time, выживаемость, roll | **PASS** | `.tmp/audit_a3.py` (+`_result.json`): независимый PIT-пересчёт 80 строк — ATR строго ≤D-1 (0 несовпадений), entry=open(D+1)·(1+2bps) (0), timeout fill=close(D+H) (0), decision_ts.day==day (0); сплит 1400/299/299, **train t1≥val = 0**, **val t1≥test = 0**; 516 смен front (466 roll + 50 liquidity, OI(D) нового ≥ старого) — 0 необъяснимых; 0 окон меток через roll/expiry/gap; метки 1m НЕ читают (риск только для F2); семейные константы — без lookahead; 2022-02-28..03-23 — 224 front-строки/77 меток на реальных барах, **0 меток на NaN-бар** (SRH2/RIH2 без OHLC → без меток). |
| A4 | CV, калибровка, CI, множественные сравнения | **PASS** (MED/LOW) | Холодный пересчёт: сплит 1400/299/299 дней (70.07/14.96/14.96 ≤15%), границы 2024-07-26/2025-09-26; метки 15 799/3 827/3 898 (y 1 800/403/362), пересечения t1 с границами = 0; event_rate cost-ok 10.2530%, b_net 1.936936, ev_net +0.010347, cost_ok 0.723071 (совпало до 6 знака); мощность test: 362/3898 → Wilson CI [8.42%,10.24%], 14.1 мес → 113–141 сделок ≥100; приёмка при n=100 hit 0.70 → LB 0.604. **MED:** SE(ev_net)=0.00851 → z=1.216, p=0.224, CI [−0.0063,+0.0270] ⊃ 0 — +0.0103R в пределах шума (edge проверяется тестовым hit, не этим числом); PBO-аналог P(max z>1.22│null)=0.76 (N=12). **LOW (док):** b_net 1.25-комбо в ADR-0015 (2.29/2.09) подразумевает median c_R=0.11, фактический 0.070 (cost-ok)/0.089 (все) — решение не меняется (1.25 отклонён по cost_ok<0.70 и EV<0). |

## Волна 3 — адверсариальная и операционная

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A5 | Стресс: гэпы, ликвидность, API, издержки | **PASS** (2 MED + LOW) | 10 сценариев (`.tmp/a5_redteam/`): (1) битые daily-бары 465/28 763 (1.6%: 460 all-NaN placeholder, 17 vol/OI=0 MMI) — метки их не читают; (2) gap_sl 125 (0.52%), mean r −1.29, консервативно; (3) дублей 0, v1∩v2=0 (later-wins не срабатывает — нет дабл-счёта); (4) маппинг 523/519 в семейства 0 mismatch, константы RI/BR/GD/Si сверены с листингом ✓; (5) roll: dte<5 = 0, 516 switch ни один в dte<5, 0 нарушений span; (6) **MED:** независимый повтор sweep совпал (cost_ok 0.72307, rate 0.10253, n_cost_ok 14 191), но при slippage×1.2/fee×1.1 → cost_ok 0.665 < 0.70 (25.7% строк c_R>0.10: GD/SF/Si/EU/NA) — пересчитать/зафиксировать чувствительность до E1; (7) halt 2022: 224 front-строки, 0 gap, 77 меток корректны, 293 (1.2%) окно охватывает no-data-день — соответствует рынку; (8) **MED:** ~251 решений/мес, ~28 TP/мес, крос-корреляция TP CR-Si 0.73/EU-Si 0.70/CR-EU 0.67 → нужна селективность ≤4% и лимиты (3 поз./кластер) на E1; (9) честность: test маскирован до выбора, 3 898/362 (2025-10-03…2026-11-11) — точно; сплит-граница не персистена (→ закрыто `split_summary` в run.json); (10) отказоустойчивость: retry 4, Permanent fail-fast, идемпотентность — ok. Доп.: 1m-coverage 596/624≥0.95, 28 пар <0.95 (MMI 0.34–0.82, halt-пары, PTU2) → вход в F2 требует явного liquidity/coverage-гейта. |

## Правки после волны 3 (закрытие замечаний A6/A5)

- **`src/nn_robot/data/labels_v2.py` + `scripts/labels_daily.py`:** добавлена `split_summary` — машиночитаемая split-сводка (n_days, границы train/val/test, purge=H, embargo=5, rows/y по сегментам) в `run.json` frozen-артефакта. Аддитивно: parquet/labels-байты не меняются (детерминизм проверяется байт-в-байт при перегенерации). Тест `test_split_summary_matches_masks_and_reports` (34 passed в test_labels_v2).
- **Задокументировано:** семантика sha front_calendar (csv-дигест контента, не parquet-файл); «523 контракта vs 519 parquet» = 4 zero-row (BRG9/MAU3/MAZ2/SFM1). Сплит-граница (boundary_val_test 2025-09-26, первый test-день решений 2025-10-03 после embargo) теперь в run.json — снимает неоднозначность.
- **В трекер E1 (не блокирует T1–T3):** MED6 cost_ok при стресс-допусках; MED8 корреляция/селективность/capacity; 1m-coverage-гейт в F2; daily-QA фильтр all-NaN placeholder-строк (1.6%).

## Итог

- Все 6 PASS: **ДА** (A1, A2, A3, A4, A5, A6 — все PASS; A2-lite по малой правке `split_summary` — см. запись)
- Блокирующие замечания: **нет**
- Что исправлено и какие волны перезапущены: после волн 1–3 добавлена `split_summary` (split-сводка в run.json) + тест — аддитивная правка без изменения меток/логики; проверена A2-lite + байт-в-байт при перегенерации; затронутые волны перезапуска не требуют (числа/байты labels не изменились).
- Решение оркестратора: **merge в main** после коммита (SHA см. в commit), frozen labels `RUN-20261201-112000-b4cbe99` (1.5/3.0/H7, ADR-0015) — эталон для E1; MED A5 → трекер E1.
- Подпись/дата: opencode (оркестратор) + владелец, 2026-12-01

> Вердикт без доказательств недействителен. Автор артефакта не может быть проверяющим.
