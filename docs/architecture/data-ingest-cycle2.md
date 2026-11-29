# Спецификация: цикл 2 — ingest истории + universe-снимок + data quality (G1)

**Статус:** в работе · **Цикл:** 2 (шаг B плана) · **Дата:** 2026-11-28
**Референсы:** [PROJECT_PLAN.md](../PROJECT_PLAN.md) §4.2–§4.6 (вселенная/дата-лейк/quality), §8.6 (G1),
[RULES.md](../RULES.md) §1 (6 проверок), §5 (хранение), [data-ingest.md](data-ingest.md) (адаптеры, cycle 1, frozen `0a9d2b6`).

Единственная спецификация (single source of truth) для T-2a (ingest) и T-2b (universe + quality).
Код/имена — английский, документация — русская. Сеть в unit-тестах запрещена (моки); токены субагентам не передаются.

---

## 1. Цель и рамки

Построить пайплайн первого ingest истории MOEX FORTS 2019–2026 и отчёты для G1:

1. **`scripts/ingest.py`** — массовая загрузка из MOEX ISS (1m свечи, дневная история, листинг/спецификации, комиссии) с чанкованием окон, манифестами, идемпотентностью и per-contract failure handling.
2. **`scripts/universe_snapshot.py`** — отчёт по ликвидности/ГО/комиссиям/экспирации, filialnый research- и tradable-universe (§4.2).
3. **`scripts/data_quality.py`** — блокирующие checks §4.5 (Q1–Q10), `quality.json` на каждый датасет + сводный отчёт.

Живой ingest (реальная загрузка) выполняет **оркестратор после интеграции**, НЕ субагенты. Первый run ограничен стартовым пулом (§6), полный universe (~100 инструментов) — отдельные батчи.

## 2. Поток (passes)

```
Pass 0  securities:   снимок листинга FORTS (research universe) + specs всех контрактов стартового пула
Pass 1  daily:        дневная история по контрактам пула (2019..2026), LOТVOLUME join, манифесты
Pass 2  liquidity:    ранг ликвидности per family-year (proxy turnover), отбор top_k контрактов
Pass 3  candles 1m:   селектированные контракты, чанки по месяцу, идемпотентно, PageLimitError → сплит окна
Pass 4  crosscheck:   (опционально, --crosscheck) ISS vs T-Invest 1m на выборке 2..3 figi-year
```

Каждый pass пишет свой каталог под одним `run_id` (см. §4) и JSONL-лог `logs/ingest/<run_id>.jsonl`.
Per-contract ошибка **не роняет весь run**: контракт помечается failed (таблица failed с текстом ошибки), run продолжается.
Флаг `--stop-on-error` — полный abort. Инвариант: повторный запуск того же `run_id` не дублирует/не перезаписывает готовые датасеты (FileExistsError от клиентов).

## 3. Разрешение контрактов (universe) — важные следствия survivorship и покрытия

Текущий листинг ISS содержит только живые контракты (ближние месяцы). Чтобы получить исторические
(2019–2023) контракты семьи (например SiZ9, SiU0), генерируем **кандидатов SECID** и подтверждаем их
**через data-эндпоинт**, а не метаданные:

- month code: Jan=F, Feb=G, Mar=H, Apr=J, May=K, Jun=M, Jul=N, Aug=Q, Sep=U, Oct=V, Nov=X, Dec=Z;
- year digit = последняя цифра года (2019→9 … 2026→6; внутри окна уникальны);
- кандидат `SECID = <ASSETCODE><month><digit>`;
- **вечные** (perpetual): детекция по сентинелу листинга ISS `LASTTRADEDATE = 2100-01-01` (маркер бессрочности в самих данных, а не жёсткий список). На снимке 2026-11-28 таких **63** контракта: классические FORTS-вечные {IMOEXF, CNYRUBF, USDRUBF, GLDRUBF, GAZPF} (их реальные ASSETCODE — {IMOEX, CNYRUBTOM, USDRUBTOM, GLDRUBTOM, GAZPF}, совпадает только GAZPF), а также EURRUBF (EURRUBTOM), SLVRUBF (SLVRUBTOM), SBERF и листинги 2026 (US-акции, крипто). Пул ингеста включает только IMOEXF/USDRUBF/CNYRUBF; с данными из 63 — только эти 3 (все в tradable-6). Дополнительно `PERPETUAL_ASSETCODES` в `universe.py` держит оба пространства имён (SECID и реальный ASSETCODE) как fallback для имён вне сентинела (фиксы по A5 VER-20261128-003: U3 — SECID↔ASSETCODE, U5 — сентинел).

**Проверено live (2026-11-28):** `get_security_specs`/`securities/<SECID>.json` отдаёт данные только для
ТЕКУЩИХ контрактов; для истёкших (SiM6, SiZ5, SiZ1, SiZ9) и несуществующих (ZZZ9) — PermanentError
(«empty securities block»). При этом **история доступна для истёкших**: `get_daily_history(SiZ9,2019)`=246,
`get_candles(SiZ1,2021-10)`=20740, `get_candles(SiZ9,2019-12)`=10460. Для несуществующего SECID
daily/candles возвращают **пустой DF rows=0** (без ошибки).

Поэтому:

- **Подтверждение существования и активный год — через daily**: `get_daily_history(secid, year)`
  даёт `rows>0` ⇒ контракт существует и торговался в этот год; `rows==0` ⇒ нет данных (skip).
  Активное окно = **наблюдаемое** `[min TRADEDATE, max TRADEDATE]` по данным, не из спецификации.
- Пробуем кандидата только по его же годам `{year-1, year} ∩ config.years` (декабрьский SiZ0 листится
  в декабре предыдущего года и торгуется ~2-3 года; прочие — в своём году).
- **Метаданные исторических контрактов недоступны** (метаданные только для живых) → заполняются
  **семейными дефолтами из живой пары ASSETCODE** (LOTVOLUME, BUYSELLFEE, INITIALMARGIN-справочно),
  с пометкой `metadata_source: family_reference_live_<SECID>`. У живых контрактов — истинные метаданные.
- Запрос daily для кандидата = данные, нужные в Pass 1 (без лишних запросов). Несуществующие кэшируются
  в `missing-probes.json` (пусто по всем пробным годам).

Покрытие по семьям неоднородно (MIX/CR — с ~2020-х, IMOEXF — с 2023-11, BR 1m исторически мала) —
это честно отражается в данных и отчёте Q8 и НЕ является ошибкой инжекта.

## 4. Дата-лейк (единственный формат; ср. план §4.4)

```
data/raw/moex_iss/securities/<run_id>/securities.parquet   (+manifest.json, quality.json)
data/raw/moex_iss/specs/<run_id>/<SECID>.json              (спецификация контракта)   [+<SECID>.manifest.json]
data/raw/moex_iss/daily/<run_id>/<SECID>.parquet         (year* cоединяется в один файл) [+manifest, quality]
data/raw/moex_iss/candles/<run_id>/<SECID>/1m.parquet    (все годы селектированного контракта) [+manifest, quality]
data/raw/moex_iss/candles/<run_id>/<SECID>/1d.parquet    (при желании; можно не складывать — daily уже есть)
data/raw/tinkoff/history/<figi>/<year>/                  (от клиента get_history_year, только crosscheck)
reports/universe-<run_id>.md | .csv
reports/data-quality-<run_id>.md | .json
logs/ingest/<run_id>.jsonl
```

- `<run_id> = RUN-YYYYMMDD-HHMMSS-<sha7>` (по RULES §4.3).
- Каждый parquet — одна схема (см. §5), без дублей `(SECID, begin)`/`(SECID, TRADEDATE)`, отсортирован.
- `manifest.json` пишут **клиенты** (уже реализовано, `write_manifest=...`), поля по data-ingest §8.
- `quality.json` рядом с датасетом пишет **`scripts/data_quality.py`** (Q1–Q3, Q5, Q10 per-dataset; Q4/Q6/Q7/Q8/Q9 — сводные по всем датасетам), схема: `{run_id, datasets:{<dataset_id>:{checks:{Q1:{status, metrics, evidence}}}}}`.
- Неизменяемость: новый run — новый `<run_id>`; raw не перезаписывается (клиенты refuse при `forbid_overwrite=true`).

## 5. Схемы DataFrame (точно по клиентам cycle 1)

| Таблица | Колонки | Замечания |
|---|---|---|
| securities | SECID, BOARDID, SHORTNAME, SECNAME, LATNAME, ASSETCODE, LOTVOLUME, INITIALMARGIN, MINSTEP, STEPPRICE, LASTTRADEDATE, LASTDELDATE, SECTYPE, BUYSELLFEE, FRSTTRADE | `get_futures_securities(write_manifest=...)` |
| specs | dict по `get_security_specs(SECID)` | сохранить JSON-ом |
| daily | TRADEDATE (naive дата), OPEN, HIGH, LOW, CLOSE, VOLUME, OPENPOSITION | `get_daily_history(SECID, year, write_manifest=...)`, объединить годы в один файл |
| candles 1m | begin (UTC aware), open, high, low, close, volume, value | `get_candles(SECID, from, till, "1", write_manifest=...)` |

**Ликвидность (Pass 2):** в daily нет VALUE → proxy `turnover_rub = CLOSE * VOLUME * LOTVOLUME`
(LOTVOLUME из securities/specs). Оборот по франшизе: sum/медиана turnover_rub по контракту за год → ранг.
Ранг глобальный (по всем семьям) и per-family; селекция `top_k` per family-year.

## 6. Стартовый пул (первый run) и параметры ingest

```yaml
# configs/ingest.yaml
pool: [Si, MIX, BR, GD, CR, RI, NG, GZ, SR, IMOEXF, USDRUBF, CNYRUBF]   # 12 семей, кластеры fx/index/energy/metal/stock/perpetual
years: [2019,2020,2021,2022,2023,2024,2025,2026]
intervals: [1m]
top_k_per_family_year: 2         # фронт+деференс, для roll-признаков
chunk_by: month                 # разрезка окна свечей
split_on_page_limit: true       # PageLimitError -> сплит окна пополам (не resume)
crosscheck_sample: [("Si","Z6"), ("BR","Z6")]   # (ASSETCODE, суффикс SECID) для Pass 4 (пример)
max_contracts_candles: null      # лимит числа контрактов на 1m (null = без лимита)
```

Финальные значения параметров фиксирует оркестратор при первом live-run; субагенты реализуют механизм,
тесты — на фикстурах (маленькие числа, мок-клиент).

## 7. data quality checks (Q1–Q10; = план §4.5)

| ID | Проверка | Статус | Доказательство в отчёте |
|---|---|---|---|
| Q1 | OHLC: `low <= open,close <= high`, `volume >= 0`, `open/high/low/close > 0` | per-dataset | count нарушений, примеры (secid, begin) |
| Q2 | Дубли `(secid, interval, begin)` | per-dataset | count, пример |
| Q3 | Пропуски vs торговое расписание (регулярная + вечерняя сессия по периоду) | per-dataset | ожидаемое vs фактическое число баров, разрывы>порога |
| Q4 | Монотонность времени + tz (UTC), выходные/праздники | сводно | первая_запись/последняя, паузы, кандидаты-праздники |
| Q5 | Скачки `close` (robust-детекция MAD/1.4826 + floor 2%) — список для ручной проверки | per-dataset | secid, begin, Δ% (не блокирует, WARN) |
| Q6 | Сверка ISS vs T-Invest на пересечении (композит «один тейп», ADR-0009): opens совпадают почти всегда, T-Invest close внутри диапазона ISS-бара, bulk- и дневная близость | Pass 4 | n_общих баров, доли/средние, пороги `Q6_*` |
| Q7 | Roll/expiry: нет контрактов с перекрытием вне активного окна; нет дублей | сводно | проверка по [FRSTTRADE, LASTTRADEDATE] |
| Q8 | Survivorship: старые/истёкшие контракты присутствуют (резолв по §3) | сводно | n_резолвнутых исторических, n_живых в листинге |
| Q9 | Point-in-time: признаки `t` не используют данные > `t` | by-construction | пометка PASS (данные сырые, feature-слой — в Phase 2) |
| Q10 | Стабильность схемы: parquet-схема зафиксирована; новые/удалённые колонки → явная ошибка | per-dataset | список ожидаемых колонок на датасет, матч/мисматч |

Коды Q1..Q10 фиксированы (используются в отчётах и тикете). Проверка с BLOCK-порогом (Q2-дубли,
Q1-нарушение OHLC, Q6-композит «один тейп») → итоговый статус файла `FAIL`, иначе `PASS` (WARN не блокирует).
Агрегатный статус RUN (а также `_status` в отчёте и exit code `data_quality.py`) — `FAIL`, если
блокирующий FAIL есть в любом per-dataset **или** в summary-проверке Q6 (Q6 — только summary-проверка,
иначе перепутанный/сдвинутый фид молча прошёл бы run).
Под Q6 подразумевается композитный критерий из ADR-0009 (побаровый `close <= 0.1%` заменён — брокерская
реконструкция 1m-close Т-Инвест недостижима по конструкции; фиды — один биржевой тейп).

## 8. universe_snapshot (Pass 2 + отчёт)

Вход: securities + daily + specs. Выход: `reports/universe-<run_id>.csv` и `.md` с колонками:
`SECID, ASSETCODE, SHORTNAME, SECTYPE (regular/perpetual), FRSTTRADE, LASTTRADEDATE, LOTVOLUME,
GO (INITIALMARGIN ₽), BUYSELLFEE (₽/контракт), years_with_data, median_turnover_rub_per_year (по годам) ,
mean_volume, source (resolved/generated)`.

Фильтры tradable (§4.2, вычисляемые сейчас): `median daily turnover_rub >= 50 млн ₽`,
`до экспирации >= 10 торговых дней`, не подозрительный fee-tier. **Отложено (не вычисляем в этом цикле):**
спред ≤ 15 bps (нужны стаканы/1m depth), `c_R <= 0.10` (риск/сл — Phase 2), капитал 250k (sizing — Phase 2/G7).
Эти отложенные пункты помечаются в отчёте `DEFERRED` с причиной. Кластер инструмента — по ASSETCODE/конвенции
(index/fx/energy/metal/stock/perpetual), выводится в отчёт. Конвенция распознаёт и секционные коды, и **реальные
ASSETCODE из листинга ISS** (CR→`CNY`→fx, GD→`GOLD`→metal, GZ→`GAZR`→stock, RI→`RTS`→index, вечные —
`IMOEX/CNYRUBTOM/USDRUBTOM/GLDRUBTOM/GAZPF`) — см. `CLUSTER_BY_ASSETCODE` в `universe.py` (фикс по A5
VER-20261128-003, F1: секционные коды уже были, реальные ASSETCODE добавлены; см. также §3 для perpetual).

## 9. CLI

```
.\scripts\run.ps1 scripts\ingest.py --config configs\ingest.yaml --run-id RUN-... [--passes 0,1,2,3] [--crosscheck]
.\scripts\run.ps1 scripts\universe_snapshot.py --run-id RUN-...
.\scripts\run.ps1 scripts\data_quality.py --run-id RUN-...
```

Оба отчёта детерминированы относительно данных; seed не нужен (без случайности).

## 10. Критерии G1 (после первого live-run; подписывает оркестратор)

1. Есть `data/raw/moex_iss/*` для стартового пула 2019–2026: securities+specs+daily+candles(1m), манифесты.
2. `data_quality` отчёт: Q1–Q10 пройдены (нет BLOCK); список WARN задокументирован.
3. Сверка ISS vs T-Invest (Pass 4, выборка) — композитный критерий «один тейп» (ADR-0009): open-совпадения ≥ 99.5% (Wilson LB), close ∈ [low,high] 100%, баров |Δclose| > 0.1% ≤ 10%, mean|Δclose| ≤ 0.05% (детали §7/Q6).
4. `universe_snapshot`: liquity/ГО/комиссии/экспирация, tradable-фильтр с DEFERRED-пометками.
5. Воспроизводимость: повторный запуск тех же passes идемпотентен (skip готовых), тот же run_id.
6. Весь код цикла 2 прошёл 6 проверок (A1–A6) — тикет VER-20261128-003.

## 11. Разделение задач

- **T-2a (ingest):** §1(1), §2 (passes 0–4), §3 (разрешение контрактов), §5 (схемы), `scripts/ingest.py`, `configs/ingest.yaml`, `src/nn_robot/data/ingest.py`, `tests/test_ingest.py`. Использует существующих клиентов как есть (НЕ менять `src/nn_robot/data/moex_iss.py`, `tinkoff_rest.py`, `transport.py`).
- **T-2b (universe+quality):** §1(2,3), §7 (Q1–Q10), §8, `scripts/universe_snapshot.py`, `scripts/data_quality.py`, `src/nn_robot/data/universe.py`, `src/nn_robot/data/quality.py`, `tests/test_quality.py`, `tests/test_universe.py`. Читает дата-лейк §4. Не вызывает сеть.

**Запреты для субагентов:** git commit/push/checkout; изменение чужих файлов (списки выше не пересекаются);
сетевые вызовы в тестах; токены; запись вне проекта; запуск реального ingest `/^reports/|data/raw/` вне фикстур `.tmp/`.
</content>
</invoke>
