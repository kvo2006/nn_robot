# EXP-20261211-002 — F6 forced-flow: паспорта механизмов M2/M3 (PLAN-20261211i)

- **Статус:** M2 **PASS** (z 3.56, corr(M1) −0.12) / M3 **FAIL** (z −0.36, corr(M1) −0.17) — волна закрыта
  честно по pre-registered гейту T-20261211-26; `test` не тратился
- **Автор/оркестратор:** opencode
- **Дата:** 2026-12-11
- **Git SHA:** HEAD канона `7a2c986` (правки `require_hl_equal` незакоммичены на моменте прогона);
  коммит волны (код+конфиг+тесты+отчёты+доки) — после; тег `ff-F6-done` переносится на коммит волны
- **Конфиг:** `configs/ff_mechanisms.yaml` (секции `ff6.{shared,m2,m3}`; `m2.require_hl_equal: true`)
- **Модуль/CLI/тесты:** `src/nn_robot/data/ff_mechanisms.py` (`FF6_VERSION 1.0`),
  `scripts/ff_f6.py`, `tests/test_ff_mechanisms.py` (**14 тестов**; полный pytest **1832 passed exit 0**)
- **Отчёт (проверяемый):** `reports/ff-F6-M2M3-RUN-20261211-160619-7a2c986.{json,md}` (payload_sha256
  `690dbc06…`) + per-mech `reports/ff-F6-M2-160619-…` / `reports/ff-F6-M3-160619-…`; фреймы (gitignored)
  `data/processed/ff_f6/RUN-20261211-160619-7a2c986/{m2_events,m2_tv,m3_events,m3_tv}.parquet`
  + `manifest.json` (sha всех фреймов). **RERUN `RUN-20261211-160937-7a2c986` — payload и 4/4 фрейма
  байт-идентичны (детерминизм ×2).**
- **История (не удалять):** wideset-канон `145056-80d4a4f` (payload `536566e6…`) + RERUN
  `150014-80d4a4f` входят в коммит `7a2c986` — закрыт как протокол БЕЗ фильтра `high==low`;
  post-hoc MEDIUM (A2 VER-20261211-002) уточнил M2-определение: аукционный принт = ровно один бар
  c `high==low` ⇒ superseded, история сохранена.
- **Данные (frozen, только чтение):** M2 — `data/raw/moex_shares/RUN-20261207-224128-ca68936/candles/`
  (1m-лейк акций, 300 имён); M3 — `data/reference/front_v2/RUN-20261201-062645-b199927/front_calendar.parquet`
  (516 свитчей) + `data/raw/moex_iss_v3/RUN-20261202-114407-209a008/daily` (v3-дневки);
  агрегация по day-axis `data/reference/xsec_panel/RUN-20261208-xsec1/panel.parquet`;
  corr-референс M1 — `data/processed/ff_f0/RUN-20261211-112752-0adeadc/ev.parquet`
- **GPU:** — (F6 — CPU numpy/pandas, ~1 мин; GPU — только F3/F2)
- **Связанные ADR:** ADR-0032 (портфель механизмов, этот план); ADR-0030/0031 (предыдущий контур)

## 1. Гипотеза (до просмотра test)

F6 — паспорт механизмов **широты** портфеля (PLAN-20261211i §3/§6-F6): дополнительные ноги к M1
(чья oracle-ёмкость F0 закрыл числом: 2.8/мес EV_max≥0.72). Pre-reg: T-20261211-26 (TRIALS.md),
под-триалы 26M2 и 26M3.

- **M2 — аукцион закрытия 18:45 (дисбаланс → next-open реверс):** событие `(name,day)` = окно
  `m∈[1115,1124]` ≥5 баров и ровно один принт `m=1125` **c `high==low`** (аукционный принт;
  уточнение MEDIUM, `require_hl_equal=true`); сигнал
  `V_sig = Σ sign(close_i − close_{i−1})·volume_i` (tick-rule; первый бар окна берёт prev = бар
  `m−1` того же дня); `pos = −sign(V_sig)`; доходность `ret = open(D+1)/print_close(D) − 1`
  (open — принт `m=599`, fallback `m=600`, sorted `.first()`); `σ20` — PIT (shift-1) std 1m-закрытий
  принта 18:45 по собственному лейку (только дни с `high==low` принтом); `R = pos·ret/σ20`.
- **M3 — экспирация/ролл фьючерсов (базис → сходимость):** событие `(family, day)` = день свитча
  front-контракта (`front_switch=True` из front_calendar, **не** days_to_expiry — проба показала
  0 свитч-дней при dtE=5); `b = close_old(D_s)/close_new(D_s) − 1`; `pos = −sign(b)` (шорт старого
  при контанго-бasis); ход `ret_conv = close_old(expiry_last)/close_old(D_s) − 1` (последний
  TRADEDATE старого контракта из v3-дневки); `σ20_old` PIT через `D_s−1` (date-indexed);
  `R = pos·ret_conv/σ20`; min window days ≥ 2.

**Гейт T-20261211-26M2/M3 (единый централизованный `mechanism_gate`, fail-closed на None):**
`z ≥ 0.4` (day-clustered t среднего дневного mean-R) **∧** `|corr(Mx, M1)| ≤ 0.3` (общие дни,
frozen-панель, train/val). Kill `z < 0.4` → механизм закрывается числом.
**Дерево §8:** PASS → механизм — кандидат в портфель (нога для F1/F4); FAIL → не финансируется.

Конвенции (pre-reg):
- агрегация только train/val через day-axis frozen-панели (test-дни — **только маска**, `other` = дни
  вне календаря панели — исключаются честно);
- CI — day-block bootstrap B=2000 seed 20261211 (единственный RNG, байт-детерминизм);
- payload_sha256 без {run_id, git_sha, generated_utc, payload_sha256, frames}; run через
  `.\scripts\run.ps1 scripts\ff_f6.py`.

## 2. Фикс протокола (A2 MEDIUM) и его эффект

**Проблема:** wideset-протокол допускал любой одиночный принт 18:45 без проверки на аукционный
характер → в тесте событийный набор был шире pre-reg определения «аукцион».

**Фикс:** `M2Config.require_hl_equal: true` (default) — принт 18:45 обязан иметь `high==low`
(одиночный аукционный принт); `load_shares_day` эмитит `high/low`; `_name_sigma20` фильтрует базис
σ только по аукционным дням; `build_m2_events` валидирует per-day (нескольких принтов в день нет).

**Эра-эффект (проверено пробниками, НЕ баг):** в train/val доля дней с одиночным `high==low`
принтом 18:45 = **1.0000** (2019–2024 принт всегда одиночный; фильтр вакуумный → `(name,day)`
набор байт-идентичен wideset, меняется только σ20-ряд и z), в test — **0.5821** (с 2025 принт
дробится, 2026 ~17 % дней). Поэтому test-аудит упал 32 215 → 19 534 честно отсечёнными
неаукционными днями (`.tmp/probe_f6_diff.py`: train/val only-old 0, test only-old 12 681 все
`high!=low`; `.tmp/probe_f6_aucfrac.py`: 16 крупных имён, test auction-доля 0.5821).

## 3. Метод и артефакты

- `ff_mechanisms.py` (`FF6_VERSION 1.0`): `FF6Shared`/`M2Config`/`M3Config`/`FF6Config` (pydantic),
  `load_shares_day`/`_name_sigma20` (PIT shift-1, date-indexed), `build_m2_events` (векторизовано:
  lookup next-open по exactly-one-print дням + монотонный `jnext`-указатель, **без** O(days²);
  первый бар окна читает только `m−1`), `build_m3_events`, `segment_events` (day-axis,
  seg ∈ {train,val,test,other}), `day_cluster_z`, `day_block_ci` (B=2000, seed),
  `corr_with_m1` (общие дни), `mechanism_gate` (fail-closed).
- CLI `ff_f6.py`: `--config/--report/--data-root`; combined `ff-F6-M2M3-<run_id>` + per-mech
  `ff-F6-M2|M3-<run_id>`; `payload_sha256`; audit-биты test; манифест фреймов; детерминизм ×2.
- Тесты (14): +2 новых — `test_build_m2_events_excludes_non_auction_print` и
  `test_build_m2_events_require_hl_equal_flag`; остальные как v1 (sigma20 PIT, day-cluster z,
  day-block CI, сегменты, M2/M3 синтетика, гейт fail-closed).

## 4. Метрики validation (train+val, test исключён)

### M2 — аукцион закрытия 18:45: **PASS**
- n 117 778 событий до сегментации (300 файлов / 279 имён с событиями) → **train/val 94 748**
  (train 61 151 / val 33 597, days 1557); **z = 3.5602** (mean **0.0078 R**, hit 0.4675, naive_t 3.5384);
- **CI95 [0.0044, 0.0155], LB 0.0044 > 0**; `signed_share` mean −0.0011 / median 0.0 (names 241) —
  знак сигнала сбалансирован (не тренд длинного распада);
- **corr(M2, M1) = −0.1163** (общих дней 379) ≤ 0.3 → ортогональность к M1 выполнена;
- by_year: 2019 +0.0215 … 2024 +0.0011 **все положительны** (n 8465…20844); 2025 −0.0106 (n 6082) —
  единственный отрицательный, зашумлён коротким хвостом;
- gate: z_ge_gate **True** ∧ corr_le_gate **True** → **pass=True**.

### M3 — экспирация/ролл: **FAIL**
- n 302 до сегментации (12 price-missing/no-window отброшены из 516 свитчей; 16 семейств)
  → **train/val 205** (train 119 / val 86, days 101); **z = −0.3581** (mean **−0.3777 R**,
  hit 0.4927, naive_t −1.9293);
- **CI95 [−0.5196, 0.41] ∋ 0, LB −0.5196**; basis: n_pos 67 / n_neg 138, mean_abs_b 0.017545
  (p05 0.00169 / p95 0.04576) — дисбаланс контанго, `pos=−sign(b)` шортил старый контракт;
- by_year: 2020 +0.6319 (n 8) / 2023 +0.0158, но 2021 −0.3983 / 2022 −0.2974 / 2024 −0.7985 /
  2025 −1.0575 — сходимость базиса НЕ выкупается контрактом (пере-ролл до экспирации, разрыв
  свитча не компенсируется удержанием до expiry_last);
- **corr(M3, M1) = −0.1731** (общих дней 28) ≤ 0.3 — ортогональность есть, но z убивает;
- gate: z_ge_gate **False** ∧ corr_le_gate True → **pass=False**.

## 5. Дерево решений (§8) → **verdict `M2-PASS / M3-FAIL`**

| механизм | z | corr(M1) | гейт | вердикт |
|---|---|---|---|---|
| M2 (аукцион 18:45) | **3.5602** | **−0.1163** | pass=True | **PASS** — кандидат в портфель |
| M3 (экспирация/ролл) | **−0.3581** | −0.1731 | pass=False | **FAIL** — закрыт числом |

Чтение (честно, по числам): **M2 — реальный и значимый механизм** (z 3.56, CI LB 0.0044>0,
положителен в 6 из 7 лет, corr к M1 −0.12) с большим объёмом (~102 события/день до селекции —
кросс-секционная теснота это забота F1-селективности/ёмкости, не паспорта). **M3 — не даёт edge**:
205 событий, mean R отрицательно, CI ∋ 0; удержание старого контракта до expiry_last не реализует
сходимость базиса (роллы происходят раньше конвергенции). M1-остаток (F0, Q5 y 0.62R) остаётся
легатом портфеля; к нему теперь можно добавить ногу M2. M5 (резюме после halt) — следующий
кандидат широты; M4 (индекс) в этом циклировании не трогаем (нет ингеста состава IMOEX).

## 6. Audit (test)

- `n_test_events_read_but_never_used = 19 625` (M2 test 19 534 + M3 test 91); `test_events_in_aggregates = 0`;
  `other` = 3 496 событий M2 (дни вне календаря панели / неаукционные принты 18:45) — честно
  исключены, не в агрегаты.
- test не читался / не сжигался; frozen (панель, лейки, front_calendar, ev.parquet M1) не тронуты;
  цель/риск 0.4 %/сплит 70/15/15 не менялись; живая торговля запрещена (G7/G8).

## 7. Детерминизм и воспроизведение

- Детерминизм: единственный RNG — day-block bootstrap `default_rng(20261211)`, B=2000;
  M2/M3-конструкция детерминирована (порядок файлов, sorted `.first()`, без RNG).
- Команда воспроизведения:
  `.\scripts\run.ps1 scripts\ff_f6.py` (payload_sha256 **`690dbc06…`** байт-идентичен при том же
  входе, ✓ подтверждён RERUN `RUN-20261211-160937-7a2c986` — 4/4 фрейма sha 1-в-1);
  smoke-детерминизм: `.\scripts\run.ps1 scripts\ff_f6.py --config .tmp\ff6_smoke.yaml …` (payload
  `a5c45ad1…` ×2); полный pytest: `.\scripts\run.ps1 -m pytest -q` (**1832 passed exit 0**).

## 8. Роль в плане

F6-широта закрыта честно: **M2 PASS (нога портфеля), M3 FAIL (закрыт числом)** → тег `ff-F6-done`
(перенесён на коммит волны). Следующее — **F1 аукционная cost-модель** (T-20261211-21): вход в
принт аукциона открытия **09:59** / выход в принт закрытия **18:45**, per-event `cost_R ≤ 0.08σ`
на Q5, участие ≤5 % объёма, ёмкость ≥4.56·E (**E = механика M2-входа в next-open + M2-выхода**);
порог из Q5 = **0.069σ**; корреляционный повтор M1↔M2 — в F4-аллокаторе (`corr(M1,M2) ≤ 0.3`,
уже измерено −0.1163). M1-остаток — легат (Q5 y 0.62R), не якорь; M5 — кандидат следующей волны
широты. **Verification: VER-20261211-002 (reduced-scope 2/2, A1+A2) — зарегистрирован; тикет
закрывается после вердиктов 2/2 PASS (тег `ff-F6-verified`).**
