# VER-20261128-003 — ingest + universe + data quality (cycle 2)

- **Артефакт:** цикл 2 (шаг B): `scripts/ingest.py` (passes 0–4), `scripts/universe_snapshot.py`, `scripts/data_quality.py`, модули `src/nn_robot/data/{ingest,universe,quality}.py`, `configs/ingest.yaml`, `reports/` (первый live-run стартового пула)
- **Git SHA:** `RUN-20261128-211210-3fe426b` (данные); freeze кода — после 6 PASS (текущая ветка `wip/cycle2-ingest`)
- **Автор (не проверяет):** T-2a (ingest), T-2b (universe+quality) — субагенты-имплементаторы
- **Оркестратор:** opencode
- **Критерии приёмки:** [data-ingest-cycle2.md](../architecture/data-ingest-cycle2.md) §10 (G1), план §4.2–§4.6, §8.6 (G1)
- **Пакет контекста:** spec §1–§11; дата-лейк §4–§5; тесты tests/test_ingest.py, test_quality.py, test_universe.py
- **Статус:** **ЗАКРЫТ — 6/6 PASS (2026-11-29)**; freeze кода `b9df91e` (wip/cycle2-ingest) → merged в main; данные `RUN-20261128-211210-3fe426b`

## Заметки оркестратора (2026-11-28, до запуска)

- **Блокер резолва найден live-пробой:** `get_security_specs`/`securities/<SECID>.json` отдаёт данные
  только для ТЕКУЩИХ контрактов; истёкшие (SiM6, SiZ5, SiZ1, SiZ9) и несуществующие (ZZZ9) → PermanentError.
  История (daily + 1m candles) для истёкших доступна (SiZ9/2019: daily 246, candles 10460; SiZ5/2025: daily 246).
  → `resolve_contracts` переведён на подтверждение через daily-данные (rows>0 ⇒ существует), активное окно —
  наблюдаемое, метаданные исторических — семейные дефолты (`metadata_source: family_reference_live_<SECID>`).
  Спека §3 обновлена. (Проверено live 2026-11-28; MIX/CR — поздний листинг, BR 1m исторически мала — норма.)
- **Дефект парсера T-Invest-истории (Pass 4) найден на живом прогоне:** bulk-архив `get_history_year`
  — спецификация с `;`-разделителем БЕЗ заголовка (`figi;time;open;high;low;close;volume;`), а
  `load_tinkoff_history_year` парсил как запятые+заголовок → пустая сверка (`crosscheck_no_tinkoff` на SiZ6/BRZ6 2026),
  хотя архивы скачаны (SiZ6 261 файл, BRZ6 207 файлов). Парсер переписан толерантно к обоим форматам
  (`_read_tinkoff_history_csv`, фикс `180 passed`); Pass 4 перезапущен на том же run_id (идемпотентно).
- **Материальная находка (Q6):** побаровый порог «close ≤ 0.1%» недостижим по конструкции — T-Invest 1m-close это брокерская реконструкция; фиды — один тейп (opens 99.7%+, close всегда в баре ISS). **ADR-0008** (ISS — основная история, T-Invest — исполнение), **ADR-0009** (композит «один тейп» + скоуп G1) — приняты владельцем 2026-11-29.
- **Исправления качества (реальные данные):** Q1 — неторговые дни ISS (NULL/0.0-сентинел) теперь `no_trade_rows`, не нарушение (343→2 FAIL, 2 подлинных артефакта в неторгуемых контрактах); Q5 — robust MAD/1.4826 + floor 2% (10σ ломался на гладких рядах).
- **Финальный прогон data_quality** (после изменений): Q1 FAIL×2 / PASS×484; Q2 PASS×487; Q3 FAIL×125 (non-blocking, покрытие за весь срок жизни; активное окно плотное)/WARN×359/PASS×2; Q4 WARN; Q5 WARN×52/PASS×309; **Q6 PASS** (композит: SiZ6 99.71% opens, close-in-range 100%, mean 0.012%; BRZ6 99.86%/100%/0.033%); Q7 PASS; Q8 PASS (350 исторических, история до 2023); Q9 PASS; Q10 PASS×487. Trade-6 (IMOEXF, CNYRUBF, USDRUBF, SiZ6, SRZ6, GZZ6): Q1/Q2/Q10 PASS; Q3 non-blocking (активное окно 448–1009 бар/день).
- **G1:** письмо [gate-g1-RUN-20261128-211210-3fe426b.md](../../reports/gate-g1-RUN-20261128-211210-3fe426b.md) — G1 ПРИНЯТ с кавеатами (решение владельца, ADR-0009); блокирующих FAIL, кроме 2 задокументированных артефактов в неторгуемых контрактах, нет.

## Волна 1 — воспроизведение и корректность

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A1 | Независимое воспроизведение | **PASS** (пересдача №5, freeze `b9df91e`) | [A1-reproducer.md](../../logs/verification/VER-20261128-003/A1-reproducer.md): pytest **195 passed exit 0**; data_quality FAIL → git clean (байт-в-байт); universe **886 / 0 фантомов / 6 tradable**; U5 — 63 perpetual (58 вне фикс-5, `days_to_expiry` NaN, изоморфизм sentinel↔сектип); U3/U4 регрессии (0 данных в `other`, 0 tradable в `other`); U1/U2 union == 886; SHA256 7 артефактов |
| A2 | Ревью кода против spec cycle-2 | **PASS** (пересдача №5, freeze `b9df91e`) | [A2-code-review.md](../../logs/verification/VER-20261128-003/A2-code-review.md): U5 — sentinel-first в `classify_sectype`/`classify_cluster` (universe.py), `last` до сектипа, классические 5 — семейные кластеры, `ingest.py`/`quality.py`/скрипты не тронуты (diff пуст); U1–U4 закрыты; спека §3/§8/§10 согласована; 195 passed. Блокеров нет |

## Исправления по A2 (2026-11-29, повторная сдача)

- **F1 (материальный):** агрегация статуса централизована в `summarize_status()` (`src/nn_robot/data/quality.py`) — FAIL, если блокирующий FAIL в любом per-dataset **или** в summary-проверке Q6; `_status`/exit code теперь учитывает summary. CLI `scripts/data_quality.py` использует её; `_status` пишется в отчёт-JSON. End-to-end sanity: битый Q6-evidence → `_status=FAIL` (`.tmp/f1_sanity.py`).
- **F2 (minor):** `_fetch_window` на PageLimitError-ветке теперь пишет объединённый месячный parquet — повторный pass 3 того же run_id не перекачивает сеть.
- **F3/F5:** в письме G1 задокументирован скоуп Q7 (живые контракты; исторические — через Q8); из `tests/README.md` убрана stale-ссылка на `test_no_lookahead.py`.
- Тесты: добавлены `summarize_status`-тесты (Q6-blocking-регрессия), расширен `test_pagelimit_splits_window_in_half` (идемпотентность split). **192 passed exit 0.**

## Исправления U1/U2 (2026-11-29, universe-счётчик)

- **U1:** `universe_snapshot.load_lake` и `data_quality.load_specs` через `glob("*.json")` принимали ingest-клиентские sidecar'ы `<SECID>.manifest.json` как контрактные спеки → фантомные SECID (`BRF0.manifest`) и завышенный размер universe (1248 вместо реальных 887). Найдено в A4 (Wave 2).
- **U2 (финальная пересдача Wave 1):** после U1 `iter_spec_files` всё ещё принимал `missing-probes.json` (кэш подтверждённо-несуществующих контрактов ingest) как контракт → universe 887 = 886 реальных + 1 фантом; Q7 `contracts` 887. Найдено в финальной пересдаче A2.
- **Фикс:** общий хелпер `iter_spec_files()` в `src/nn_robot/data/universe.py` исключает **оба** служебных файла — `<SECID>.manifest.json` и `missing-probes.json` (константа `SPEC_MISSING_PROBES`; зеркалит исключение `ingest.py:263` при on-disk reload); используется обоими скриптами; регрессионный тест `test_iter_spec_files_excludes_manifest_sidecars` расширен на `missing-probes.json`. **193 passed exit 0.**
- **Отчёты перегенерированы:** universe **886 контрактов / 0 фантомов**, 6 tradable; Q7 `contracts` 886; данные-качества Q1–Q10 без изменений по вердиктам; `_status=FAIL` (ожидаем). Числа §1 письма G1 уточнены (536 securities / 361 daily (11+350) / 125 датасетов · 2 892 чанка / **361 real specs** + служебные `*.manifest.json` и `missing-probes.json`).

## Волна 2 — данные и статистика

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A3 | Point-in-time, манифесты, idempotency, survivorship, layout | **PASS** (пересдача №5, freeze `b9df91e`) | [A3-leakage.md](../../logs/verification/VER-20261128-003/A3-leakage.md): sweep 125 датасетов/10.4M строк — max begin ≤ дата ingest, tz-UTC, 0 дублей; сумма чанков == 1m.parquet (125/125); ~1246 пустых месячных чанков после экспирации не искажают суммы; идемпотентность (байт-в-байт SHA); manifest specs 361+361+1; Q7=886; U5 — 63 sentinel ↔ 63 perpetual, с данными только 3; survivorship tradable-6 без пустых месяцев; non-material — трекер LOW |
| A4 | Значения лимитеров/через CFO, окна, счёт рядов, сверка ISS/T-Invest | **PASS** (пересдача №5, freeze `b9df91e`) | [A4-statistician.md](../../logs/verification/VER-20261128-003/A4-statistician.md): `quality.py` diff пуст (U5 не трогал статистику); пороги/BLOCKING_CHECKS не подогнаны; Q6 пересчитан (SiZ6/BRZ6 Wilson LB open 99.678/99.829% ≥ 99.5%); Q3/Q5 окна совпадают; candles 10 414 294 / дублей 0; Q1-артефакты ровно 2; `_status=FAIL` честен; data-quality JSON байт-идентичен |

## Исправление U3 (2026-11-29, perpetual-классификация; финальная пересдача №3)

- **A5 (финальная пересдача №2) вернул FAIL** с новой материальной находкой: perpetual-контракты мисклассифицировались. В `securities.parquet` реальные ASSETCODE вечных = `IMOEX / CNYRUBTOM / USDRUBTOM / GLDRUBTOM` (совпадает только `GAZPF`), а `PERPETUAL_ASSETCODES` в `universe.py` содержал SECID-имена (`IMOEXF/CNYRUBF/USDRUBF/GLDRUBF`). `build_universe_snapshot` сверял ASSETCODE из листинга → 4/5 perpetual маркировались `regular`/`other` с `days_to_expiry=19070` (LASTTRADEDATE 2100-01-01), что противоречило спеке §3/§8 и письму G1 §5. Spec `data-ingest-cycle2.md` §3 (стр. 45) тоже называл ASSETCODE SECID-имена. Заметка: `ingest.py` определял perpetual верно (по pool-SECID-именам, `ingest.py:409-413`), поэтому данные не пострадали (вечные листингуются 2022–2023+, IMOEXF с 2023-11), а доходы/чарты волн остались корректны.
- **Фикс:** `PERPETUAL_ASSETCODES` теперь покрывает **оба** пространства имён (реальные ASSETCODE + SECID/pool-имена); в `CLUSTER_BY_ASSETCODE` добавлены реальные ключи (`IMOEX→index`, `CNYRUBTOM/USDRUBTOM→fx`, `GLDRUBTOM→metal`). Спека §3 уточнена (SECID ↔ реальный ASSETCODE). Тест расширен (включая data-real фикстуру `ASSETCODE=IMOEX`, SECTYPE=`IM`). **193 passed exit 0.**
- **Отчёты перегенерированы:** все 5 perpetual = `perpetual` (`index/fx/fx/metal/stock`), `days_to_expiry=NaN`; universe **886 / 6 tradable / Q7 886 / `_status=FAIL`** — числа НЕ изменились, изменились только корректные ярлыки (письмо G1 стало точнее, правки чисел не требуются).
- Волны 1–3 перезапускаются на новом freeze (финальная пересдача №3).

## Финальная пересдача №3 (freeze ba61c58) и исправление U4 (F1+F2, A5)

- **Пересдача №3 на freeze `ba61c58`:** A1 PASS (193 passed, байт-в-байт регенерация, 886/0/6, perpetual-классификация U3 подтверждена, SHA), A2 PASS (F1/F2/U1/U2/U3 закрыты по фактам: `securities.parquet` IMOEXF→`IMOEX`/…, `ingest.py`/`family_of` не тронуты, 193 passed), A3 PASS (PIT 10.4M строк, чанки 2892, идемпотентность SHA, manifest 361+361+1, Q7=886, perpetual-консистентность), A4 PASS (`quality.py` дифф пуст, U3-ярлыки не искажают окна/tradable-6, Q6 Wilson LB 99.678/99.829%, 10 414 294 строк/0 дублей), A6 PASS (G1 с кавеатами, числа 886/6/361/536/125·2892, 193 passed, git чист, блокеров нет).
- **A5 (пересдача №3) вернул FAIL с двумя НОВЫМИ материальными находками:**
  - **F1 — cluster=other у фронтов (тот же класс, что U3, но по оси кластера).** Реальные ASSETCODE `CNY/GOLD/GAZR/RTS` отсутствовали в `CLUSTER_BY_ASSETCODE` (`universe.py:59-80`), тогда как секционные CR/GD/GZ/RI там были → `CRZ6/GDZ6/GZZ6/RIZ6` получали `cluster=other`; **GZZ6 — в tradable-6**. Риск: правило «1 позиция на кластер» (RULES §8.2) получило бы неверную группировку. **Фикс (U4):** добавлены реальные ключи `CNY→fx`, `GOLD→metal`, `GAZR→stock`, `RTS→index`; спека §8 уточнена (конвенция покрывает секционные коды И реальные ASSETCODE).
  - **F2 — 0-row ломает Q4 с raw-трейсбеком.** Легитимное пустое окно (ISS `data==[]`) крашило `check_q4` (AttributeError/IndexError на строках 530/560-561) → отчёт не писался, вердикт скрыт, несогласовано с Q3/Q6 (0-row → явный PASS). В текущем лейке пустых нет (min 5 425 строк) — гэп латентный. **Фикс (U4):** guard `len(df)==0` в `check_q4` → PASS с `first/last=None`, как Q3/Q6.
  - Остальные сценарии A5 (U3 perpetual, F2-чанки/PageLimit, порчи→FAIL, manifest/probe, Q6/F1 честные → PASS/exit 0, операционные байт-в-байт) выживают.
- **Отчёты после U4:** `universe.md` — только `GZZ6` cluster `other→stock` (остальные ярлыки уже были корректны); `data_quality` — **байт-в-байт** (F2 не меняет вывод на существующих данных, пустых окон нет). Числа: universe **886 / 6 tradable / 0 tradable в other / Q7 886 / `_status=FAIL`** — не изменились. Тесты: **194 passed exit 0** (+ `test_q4_pass_on_empty_window`, + регрессии F1).
- Волны 1–3 перезапускаются на новом freeze (финальная пересдача №4).

## Исправление U5 (2026-11-29, сентинельная детекция вечных; пересдача №4)

- **A5 (пересдача №4) вернул FAIL** с новой материальной находкой (тот же класс U3/F1, но по оси детекции): в теме всего **63 контракта с perpetual-сентинелом `LASTTRADEDATE=2100-01-01`** в листинге (`securities.parquet`), а `PERPETUAL_ASSETCODES` был жёстким списком из 5 → **58** вне фиксированной пятёрки (EURRUBF/EURRUBTOM, SLVRUBF/SLVRUBTOM, SBERF, BTCUSDF/ETHUSDF/…, US-акции) маркировались `regular`/`other` с `days_to_expiry=19070` — противоречило листингу проекта (спека §3 «вечные = 5» тоже была неверна). EURRUBF: FRSTTRADE 2022-04-26 синхронен с CNYRUBF/USDRUBF, TOM-стиль. **Данные/числа не пострадали:** из 63 сентинельных с данными — только 3 (CNYRUBF/IMOEXF/USDRUBF, все уже perpetual и в tradable-6); 58 — без данных (вне пула, не торгуются).
- **Фикс (U5):** `classify_sectype`/`classify_cluster` принимают `last_tradedate`; первичная детекция вечного — сентинел `PERPETUAL_LASTTRADEDATE_SENTINEL=2100-01-01` (данные, не список), `PERPETUAL_ASSETCODES` — именной fallback (fixtures/pool). `build_universe_snapshot` считает `last` до сектипа и передаёт его. Спека §3 и §10 обновлены (63 вечных на снимке; пул ингеста/данные — 3; Q6 — композитный критерий ADR-0009 вместо stale «close ≤ 0.1%»). Тесты: + `test_sentinel_perpetual_in_snapshot` + регрессии в `test_cluster_and_sectype_classification`. **195 passed exit 0.**
- **Отчёты после U5:** universe **63 perpetual** (58 за пределами пятёрки теперь корректны, `days_to_expiry=NaN`, кластер `perpetual` для неизвестных), tradable-6/886/Q7 886 unchanged; `universe.md` — добавлен кластер `'perpetual'` в сводку распределения; `data_quality` — **байт-в-байт**. Письмо G1: правок чисел не требуется (утверждения «вечные=5» нет), обновлено «193 теста → 195» (соответствия тестам, §6).
- Волны 1–3 перезапускаются на новом freeze (финальная пересдача №5).

## Волна 3 — адверсариальная и операционная

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A5 | Red team: сентинел/таксономия (U5), чанки/PageLimit, битые данные, manifest/probe, Q6/F1, операционные, G1-консистентность | **PASS** (пересдача №5, freeze `b9df91e`) | [A5-red-team.md](../../logs/verification/VER-20261128-003/A5-red-team.md): **7/7 сценариев выживают** — (1) сентинел-таксономия: 63 sentinel == 63 perpetual, 0 ложных-positive, 0 пропущенных вечных с данными (данные∩perpetual = те же 3), `days_to_expiry` 63+350 NaN (perpetual + исторические reason `expiry:unknown`, tradable 0), кластеры tradable-6 верны («1 позиция на кластер» не ломается); (2) чанки/PageLimit (2892, 1246 пустых, sum==1m 125/125); (3) битые данные → Q1/Q2/Q3 FAIL, пустое окно → Q4 PASS без краша (F2); (4) manifest/probe исключены обоими скриптами; (5) Q6/F1 CLI e2e (сдвинутый open → FAIL/exit 1); (6) операционные (SHA байт-в-байт, 0 дублей, без секретов/абс.путей); (7) G1-консистентность (числа письма==отчётов, без «вечные=5»). Новых материальных находок нет |
| A6 | Приёмка: G1-критерии, отчёты, воспроизводимость, docs, merge | **PASS** (пересдача №5, freeze `b9df91e`) | [A6-acceptance.md](../../logs/verification/VER-20261128-003/A6-acceptance.md): G1 ПРИНЯТ с кавеатами (ADR-0009); 63 perpetual (классические 5 → index/fx/fx/metal/stock, 58 вне → `perpetual`, days NaN), GZZ6→stock/CRZ6→fx/GDZ6→metal/RIZ6→index, 0 данных и 0 tradable в `other`; числа 886/6/361/536/125·2892/Q7=886 согласованы; 195 passed exit 0 + SHA байт-в-байт; тикет с историей U1→U5; git чист; блокеров к merge нет |

## Итог

- **Все 6 PASS:** **да — 6/6** (пересдача №5, freeze `b9df91e`) — A1/A2 (Волна 1), A3/A4 (Волна 2), A5/A6 (Волна 3)
- **Блокирующие замечания:** нет. `_status=FAIL` data_quality — осознанный: 2 Q1-артефакта (GZM2/SiM2) в неторгуемых контрактах, задокументированы в ADR-0009/письме G1; tradable-6 чистые (Q1/Q2/Q10 PASS, Q6 PASS, Q3 non-blocking)
- **Что исправлено и какие волны перезапущены:** U1 (manifest-sidecar счётчик) → A5/A6 повторно; U2 (missing-probes) → A2 повторно; U3 (SECID↔ASSETCODE вечных) → все 3 волны (пер. №3); U4/F1+F2 (кластеры реальных ASSETCODE; 0-row Q4-краш) → все 3 волны (пер. №4); U5 (сентинельная детекция вечных `2100-01-01`) → все 3 волны (пер. №5). После каждой волны-пересдачи — полные 6 вердиктов с доказательствами.
- **Решение оркестратора:** G1 **ПРИНЯТ** с кавеатами (решение владельца, ADR-0009); данные `RUN-20261128-211210-3fe426b` и код freeze `b9df91e` замораживаются; VER закрыт; merge `wip/cycle2-ingest` → `main`.
- **Подпись/дата:** opencode (оркестратор), 2026-11-29. Владелец принял ADR-0008/0009 и G1-скоуп ранее (2026-11-29).

> Вердикт без доказательств недействителен. Автор артефакта не может быть проверяющим.
