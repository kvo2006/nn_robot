# STATE — текущее состояние проекта

Обновляется **после каждой задачи**. Это первое, что читает оркестратор в новой сессии, чтобы не перечитывать репозиторий.

- **Дата:** 2026-11-30
- **Фаза:** 2 — labels & backtest (шаг 5 «labels/weights/split» **закрыт: VER-20261130-004 6/6 PASS, merged в main**, эталонный набор меток 2 575 146 заморожен; шаг 6 «cost/slippage model» **закрыт: VER-20261130-005 6/6 PASS, merged в main**; шаг 7 «event-driven backtest» **закрыт: VER-20261130-006 6/6 PASS, merged в main**; следующий шаг — baseline-модели + feature-сборка датасета)
- **Модель:** **нет**. Ни одна нейросеть не обучена; данные/лейк истории есть (RUN-20261128-211210-3fe426b), эталонный набор меток (2 575 146), cost/slippage model и event-driven backtest-движок (бейзлайны + метрики + стресс + отчёты) готовы и merged; baseline-модели не начаты.
- **Живая торговля:** запрещена
- **Владелец:** пользователь (kvo2006), исполнитель — opencode + субагенты

## 1. Цель и рамки (кратко)

- Фьючерсы MOEX FORTS через Т-Инвестиции, тариф «Трейдер».
- <= 10 новых сделок/мес; калиброванная `P(TP раньше SL) >= 0.70` (95% Wilson LB >= 0.60); >= 9% за квартал; месячная просадка не ниже -3%.
- Каждая сделка: SL по рынку + TP.
- Сплит: train / validation / test; **validation <= 15%**, **test <= 15%**; по умолчанию 70/15/15; test — последний непрерывный отрезок, используется один раз; после успеха артефакт запускается без дообучения.
- Ансамбль нейросетей + GBDT-бейзлайны + мета-модель + калибровка + conformal-отказ.

## 2. Что уже сделано

- [x] Изучены предметная область, T-Invest API, тарифы, MOEX ISS.
- [x] Проверены GPU/CUDA, Python, пакеты, RAM/CPU, диски.
- [x] Проверен доступ к MOEX ISS (HTTP fallback), минутные свечи на проверенных контрактах 2019–2026, история, спецификации фьючерсов.
- [x] Зафиксированы комиссии «Трейдер» и биржевые сборы.
- [x] Создан каркас проекта, конфиги, README, ADR, шаблоны.
- [x] Создан план и правила (см. ссылки).
- [x] Зафиксирован сплит 70/15/15 и добавлен `tests/test_validation_split.py`.
- [x] Добавлены `scripts/check_env.py`, `scripts/run.ps1`, `scripts/bootstrap.ps1`; GPU и split проверены.
- [x] Открыт verification-тикет [VER-20261128-001](verification/VER-20261128-001-bootstrap.md), статус PENDING (6 проверок).
- [x] Проведён аудит плана: исправлены Wilson LB (0.60), expectancy (0.75R), fit на train+val, время решения 18:55, квалификация sandbox/2019.
- [x] Git-workflow добавлен в план/правила: commit + push после каждой задачи/вехи, WIP-ветки, запрет секретов; первый commit `bfa48f0` запушен.
- [x] Добавлены `AGENTS.md` (opencode) и `opencode.jsonc` с instructions.
- [x] Локальный `.venv` создан; CUDA-PyTorch 2.14, пакеты установлены; `requirements.lock.txt` сгенерирован.
- [x] Cоздан `.env` (gitignored), account_id записан; CA-bundle Минцифры собран; REST проверен с `verify=True`.
- [x] Токен проверен: read-only, `ACCOUNT_ACCESS_LEVEL_READ_ONLY`; полный доступ отсутствует.
- [x] **Цикл 1 завершён: data-адаптеры** (`src/nn_robot/data/`: transport, moex_iss, tinkoff_rest), `configs/data_sources.yaml`, `check_env.py` блок data_modules; тесты (115 passed); спецификация `docs/architecture/data-ingest.md`; verification [VER-20261128-002](verification/VER-20261128-002-data-adapters.md) — **6 PASS** (A1-F..A6-F), заморожено `0a9d2b6`, merged в main.
- [x] Smoke (read-only токен + CA): ISS listing 536, specs SiZ6 28 ключей, buysellfee 3.81 ₽, candles SiZ6 tz-UTC, daily 230; T-Invest futures 608, accounts, margin — все PASS.
- [ ] **Безопасность:** read-only токен случайно попал в вывод сессии — отозвать/перевыпустить.
- [ ] Full-access trade-токен (текущий read-only), пополнение до 250 000 ₽, маржинальная торговля, sandbox.
- [ ] Проверка стоп-заявок на боевом контуре 1 контрактом.
- [x] **Цикл 2 (шаг B) завершён:** `scripts/ingest.py` (passes 0–4, чанкование окон, манифесты), `scripts/universe_snapshot.py`, `scripts/data_quality.py`, модули `src/nn_robot/data/{ingest,universe,quality}.py`. Первый live-run `RUN-20261128-211210-3fe426b`: 886 контрактов / 6 tradable (IMOEXF, CNYRUBF, USDRUBF, SiZ6, SRZ6, GZZ6), Q7=886, data_quality `_status=FAIL` — только 2 Q1-артефакта (GZM2/SiM2) в неторгуемых (ADR-0009). Verification [VER-20261128-003](verification/VER-20261128-003-cycle2-ingest.md) — **6 PASS** (ретраи U1–U5), freeze `b9df91e`, merged в main. **G1 ПОДПИСАН** (письмо [gate-g1-RUN-20261128-211210-3fe426b.md](../reports/gate-g1-RUN-20261128-211210-3fe426b.md), кавеаты — ADR-0009). Тесты: **195 passed**.
- [ ] **Фаза 2, шаг 5 (labels/weights/split) — реализация готова на `wip/phase2-labeling`, ждёт verification 3×2:**
  - [x] Спека [labeling.md](architecture/labeling.md) + `configs/labels.yaml` (k_sl=2.0, k_tp=3.4, H=3, ATR 14 Wilder daily PIT, split 0.70/0.15/0.15 purge horizon embargo 5).
  - [x] `src/nn_robot/data/labels.py` (triple-barrier + meta-target, SL-first, гэп-филлы, вертикаль H по торговым дням), `weights.py` (average uniqueness O(N log N), time-decay, class weights), `split.py` (chrono 70/15/15, purge/embargo, WFCV) + тесты `test_{labels,no_lookahead,weights,split}.py`. Полный pytest **260 passed exit 0**.
  - [x] CLI `scripts/label.py` (лейк → `data/processed/labels/<run>/<side>/`, manifest+SHA256, отчёт `reports/labels-<run>-<side>.json`); детерминизм байт-в-байт (SiZ6 sha `88942bff`).
  - [x] Прогон на лейке: tradable-6 long **2 575 146 меток**; y-rate 1.4%, timeout 91.6% (несбаланс от стартовых k/H — тюнинг на validation). Smoke-интеграция — все инварианты §7 PASS, сплит ровно 70/15/15, purge/embargo −59 030 (отчёт [labels-...-smoke.json](../reports/labels-RUN-20261128-211210-3fe426b-long-smoke.json)).
  - [ ] Verification [VER-20261130-004](verification/VER-20261130-004-labeling.md) 3×2 → merge в main → шаг 6 (cost model).
  - [x] **VER-20261130-004 ЗАКРЫТ 6/6 PASS** (A1–A6 + CLI-повтор R1/R2); фиксы MED1/MED2 `88da3c7`; эталонный набор меток заморожен `RUN-20261128-211210-3fe426b/long` (2 575 146); **merged в main**. Шаг 5 завершён → **следующий шаг 6: cost model**.
- [x] **Фаза 2, шаг 6 (cost/slippage model) — завершён, merged в main:**
  - [x] Спека [cost-model.md](architecture/cost-model.md) + **ADR-0010** (консервативная агрегация брокер+сбор+слиппедж; без двойного учёта — fill меток уже содержит слиппедж).
  - [x] `src/nn_robot/backtest/{costs,sizing}.py` (CostsConfig/CostBreakdown/CostModel: тиры 0.040/0.030/0.025% + доп.список 0.080%, BUYSELLFEE, слиппедж 2/10/0 bps, stress ×2, c_R-фильтр ≤0.10; sizing: риск 0.4%, equity_min, contracts floor+reason, go_check util 35%/буфер 2.5×) + `tests/test_{costs,sizing}.py`. Полный pytest **314 passed exit 0**.
  - [x] Golden Si: круг 73.64 ₽, c_R_cash 0.178/0.089/0.059/0.044/0.030 (план §2.3), c_R full со слиппеджем → SL≥3% проходит фильтр.
  - [x] [VER-20261130-005](verification/VER-20261130-005-cost-model.md) **ЗАКРЫТ 6/6 PASS** (A1–A6 + пересдачи R1–R4); фиксы MED1 `5974ac9` (max_cost_r из risk.yaml + tier_pct fail-fast), MED2 `4724308` (guards входов — garbage не проходит c_R-фильтр); **merged в main**. Шаг 6 завершён → **следующий шаг 7: event-driven backtest**.
- [x] **Фаза 2, шаг 7 (event-driven backtest) — завершён, merged в main:**
  - [x] Спека [backtest-engine.md](architecture/backtest-engine.md) + **ADR-0011** (метки = ground-truth fills, движок добавляет только cash; `net_R = r_multiple − c_R_cash`); `configs/{backtest,contracts}.yaml`.
  - [x] `src/nn_robot/backtest/{engine,broker_sim,fills,metrics,stress,reports,baselines}.py` (v0.2.0, чистые функции): event loop по t0, портфельные лимиты (≤3 поз., ≤1 на контракт/кластер, purge), метрики (hit/Wilson/PF/expectancy/segments/max monthly DD), cost-stress ×1.5/×2, отчёты по §8 (seed/trade-book/versions/sha.labels/ISO-timestamps), бейзлайны always_long/momentum/random(5 сидов).
  - [x] Тесты `test_{engine,fills,metrics,stress,reports,baselines}.py`; полный pytest **393 passed exit 0**; golden Si §9 совпадает (cash 73.64, c_R_cash 0.089233566, PF_net 1.3668).
  - [x] Реальный прогон на эталоне: always_long **468 сделок** (hit 1.28%, PF_net 0.962, exp_R −0.0148, DD −1.72%), momentum 280 (PF 1.116), random 99–128 (PF 0.650–1.080); отчёты `reports/backtest/RUN-20261128-211210-3fe426b/long/`.
  - [x] [VER-20261130-006](verification/VER-20261130-006-backtest-engine.md) **ЗАКРЫТ 6/6 PASS** (W1: A1/A2 FAIL→MED `213e71c`→A1-R/A2-R PASS; W2: A3 утечки PASS, A4 статистика PASS; W3: A5 red-team PASS, A6 приёмка PASS); LOW-5 A5 → трекер шага 8 (ГО по книге, gap-поля в trade-book, side-фильтр, 4× cash-комбо, max_concurrent). Шаг 7 завершён → **следующий шаг 8: baseline-модели + feature-сборка датасета**.

## 3. Проверенные факты

| Факт | Значение | Источник |
|---|---|---|
| GPU | RTX 5060 Ti, 16 ГБ, sm_120, bf16 | `nvidia-smi`, torch |
| RAM / CPU | 63 ГБ / Ryzen 5 7600X, 6C/12T | Win32_ComputerSystem |
| Python (venv) | 3.14.7, torch 2.14.0+cu132 | явный запуск venv python |
| Активный venv | `D:/Projects/nn_robot/.venv` — локальный | `check_env.py` |
| Транспорт T-Invest | REST `invest-public-api.tbank.ru/rest/...`; SDK на Python 3.14 не работает | ADR-0007 |
| TLS | `configs/certs/ca_bundle.pem`; MOEX/REST verify=True OK | `verified_probe.py` |
| Токен | read-only (`ACCOUNT_ACCESS_LEVEL_READ_ONLY`) | `UsersService/GetAccounts` |
| Счёт | один `ACCOUNT_TYPE_TINKOFF`, OPEN; `liquidPortfolio 23 126,89 ₽` | `GetMarginAttributes` |
| Счёт (план) | 250 000 ₽ | владелец |
| Lock | `requirements.lock.txt`, 78 строк | `pip freeze` |
| Git | `main`, первый commit `bfa48f0` в `origin/main` | `git log`, `git ls-remote` |
| TLS REST | `tinkoff_rest=OK`, MOEX `https=OK` | `check_env.py` |
| Комиссия «Трейдер», фьючерсы | 0,040% / 0,030% / 0,025% за сторону по дневному обороту; 0,080% доп. список | PDF тарифа от 18.11.2026 |
| Обслуживание «Трейдер» | 0 или 390 ₽/мес (0 при отсутствии сделок) | help.tbank.ru |
| T-Invest лимиты | котировки 300/мин, ордера 100/мин, стоп-ордера 50/мин | investAPI/limits |
| История T-Invest | архив минутных свечей по 1 году за запрос | investAPI/head-marketdata |
| Sandbox | стоп-заявок в `SandboxService` нет | investAPI/sandbox |
| ISS TLS | с CA-bundle HTTPS 200 (без bundle — ошибка цепочки) | verified probe |
| ISS история | минутные свечи с 2019 на проверенных контрактах, пагинация `start` | ISS candles/history |
| Si-12.26 | цена 82 525 ₽, ГО 12 631,31 ₽, шаг 1 ₽, сбор 3,81 ₽/контракт | ISS securities |

## 4. Открытые вопросы / блокеры

### Текущие блокеры research (Phase 2–4)

1. **Бэктест-пайплайн:** triple-barrier + meta-label + weights + split, cost/slippage model и event-driven backtest **закрыты** (VER-20261130-004/005/006 — 6/6 PASS каждая, merged, эталон 2 575 146 меток, `backtest/{costs,sizing,engine,broker_sim,fills,metrics,stress,reports,baselines}` в репо); **не начато: baseline-модели + feature-сборка датасета (шаг 8)**.
2. **Модели:** нет baseline-моделей, purged CV и обучения; нейросети ещё не начинали.
3. **Комиссии:** подтвердить, включены ли биржевые сборы в брокерскую комиссию (сбор за контракт 3,81 ₽ зафиксирован, но агрегация с комиссией брокера не проверена).
4. **Налоги:** НДФЛ с финансового результата; включить в net-цель после консультации.
5. **LOW (данные для обучения):** 1m-история длинно-датированных контрактов (SiZ6/GZZ6/SRZ6 до рампы ликвидности) разрежена (1 бар/день, дни без баров) → окно метки `[t0,t1]` до 5 торговых дней (гэп до entry-бара); экспозиция ≤ H=3, вертикаль не баг. Закрыть liquidity-гейтом при сборке датасета (шаг 8, ADR-0009 Q6).

### Открытые LOW шага 7 — бэктест (трекер после VER-20261130-006, не блокируют)

- **ГО считается по одной позиции, не по сумме книги** (engine.py:274-295, sizing.go_check): при текущем конфиге макс. портфельный ГО≈8%<35% — безопасно, но при росте ГО-контрактов проверять портфель (шаг 8/live).
- **gap_sl/barrier/is_timeout нет в trade-book отчёта** (reports.py): 1 исполненная gap-сделка (r≈−1.02) в отчёте невидима.
- **always_long без side-фильтра** (baselines.py:128; engine.py:403) — корректно только для long-паркетов; для смешанных side нужен фильтр.
- **max_concurrent не срабатывает никогда** (real count=0): 3 кластера + one_per_cluster структурно дают ≤3 позиции.
- **cash_multiplier(engine)×cost_sensitivity(stress)=4×** достижимо программно; через CLI/YAML недостижимо (`from_yaml` не читает cash_multiplier, pinned=1.0) — добавить assert в cost_sensitivity при необходимости.

### Открытые LOW data-адаптеров (трекер cycle-1, не блокируют)

- `ssl.SSLError` ретраится как Transient (лучше Permanent); bucket capacity==rate → burst до 2×; битый zip остаётся на диске при DataError; absolute data_root допустим конфигом (не активирован); candles не фильтруются [start,end] на клиенте; `pd.to_datetime` без формата warning (ingest.py:615).

### Открытые LOW ingest/universe/quality (трекер cycle-2, не блокируют, VER-20261128-003 6 PASS)

- `quality.py:453` — молчаливый дроп inf-скачков при close=0; `universe_snapshot.py:141` — relative `--reports-dir` → ValueError после записи; ~1246 пустых месячных chunk-parquet после экспирации (вне 487 датасетов, не влияют на суммы); фикстурный `logs/ingest/RUN-20211111-*.jsonl` (~765 КБ от pytest); securities-manifest sha256≠parquet при `_pass0`; `liquidity/`+`crosscheck/` вне дерева §4 + chunk-сосед листа; 0-row/usable-0 Q3/Q6 PASS-нюансы; Q6 float-граница; stale «close>0.1%» в `PROJECT_PLAN.md:332` (актуальный критерий — композит Q6, ADR-0009); 350 исторических regular без LASTTRADEDATE → `days_to_expiry=NaN` by design (не tradable).

### Live-предпосылки (отложены до G7+G8, сейчас НЕ нужны)

- Пополнение до 250 000 ₽ — это **параметр планирования** для universe/sizing, а не требование пополнить счёт сейчас.
- Full-access trade-токен, маржинальная торговля, sandbox-счёт, проверка стоп-заявок 1 контрактом — только после PASS test.
- Текущий read-only токен достаточен для данных; TLS уже решён через CA-bundle.
- Read-only токен был случайно выведен; отозвать/перевыпустить можно позже, это не блокирует research.

## 5. Следующие 10 действий

1. ✅ ~~Написать `src/nn_robot/data/tinkoff_rest.py` + smoke~~ — готово (VER-20261128-002 6 PASS).
2. ✅ ~~Написать `src/nn_robot/data/moex_iss.py` + smoke~~ — готово.
3. ✅ ~~Цикл 2 (шаг B): ingest истории 2019–2026 + universe-снимок + data quality~~ — готово (RUN-20261128-211210-3fe426b, VER-20261128-003 6 PASS, 195 passed).
4. ✅ ~~Универсум-снимок + data quality + подписать G1~~ — готово; **G1 подписан** с кавеатами (ADR-0009).
5. ✅ ~~Реализовать triple-barrier labeling + meta-labeling (ADR-0002) + unit-тесты на отсутствие утечек; сплит 70/15/15 хронологический с purge/embargo~~ — **готово, merged в main** (labels.py/weights.py/split.py, 2 575 146 меток tradable-6, эталон заморожен; VER-20261130-004 6/6 PASS).
6. ✅ ~~Реализовать cost/slippage model (комиссии, сборы, GO, 0.4% риск) и golden-тест на Si~~ — **готово** (ADR-0010, `backtest/{costs,sizing}.py`, 314 passed, golden Si совпадает с планом §2.3; VER-20261130-005 6/6 PASS, merged в main).
7. ✅ ~~Реализовать event-driven backtest + baseline (always-long, momentum, GBDT); критерий pass = point >= 0.70 и Wilson LB >= 0.60, >= 100 сделок test~~ — **готово** (движок + always_long/momentum/random-контроль + метрики/стресс/отчёты; golden §9 совпал; VER-20261130-006 6/6 PASS, merged в main; GBDT → шаг 8).
8. Обучить baseline-модели на GPU, purged CV; feature-сборка датасета (liquidity-гейт ADR-0009); только потом TCN/Transformer (ансамбль + мета-модель + калибровка + conformal).
9. (VER-20261128-001 bootstrap всё ещё не закрыт; VER-20261128-002 и VER-20261128-003 закрыты 6 PASS.)
10. Live-предпосылки (токен/деньги/маржа) — только после G7/G8.

## 6. Принятые решения

- [ADR-0001](decisions/ADR-0001-data-sources.md) — T-Invest для исполнения, ISS + T-Invest для истории, HTTP fallback для ISS.
- [ADR-0002](decisions/ADR-0002-labeling.md) — triple-barrier + meta-labeling; 70% = P(TP раньше SL).
- [ADR-0003](decisions/ADR-0003-split-and-deploy.md) — 70/15/15, test один раз, немедленный запуск принятого артефакта.
- [ADR-0004](decisions/ADR-0004-verification.md) — 3 волны × 2 субагента, контекст-экономия.
- [ADR-0005](decisions/ADR-0005-project-local-runtime.md) — все скрипты, логи, кэши и venv внутри проекта.
- [ADR-0006](decisions/ADR-0006-risk-budget.md) — риск 0,4%/сделка, R:R >= 1,7, kill-switch.
- [ADR-0007](decisions/ADR-0007-tinkoff-transport-and-tls.md) — REST вместо SDK, проверенный TLS/CA, read-only/trade токены.
- [ADR-0008](decisions/ADR-0008-iss-primary-tinkoff-execution.md) — ISS — основная история 2019–2026, T-Invest — исполнение.
- [ADR-0009](decisions/ADR-0009-q6-composite-and-g1-scope.md) — Q6 композит «один тейп»; G1 скоуп = tradable-6 с кавеатами.

## 7. Ссылки

- [План](PROJECT_PLAN.md)
- [Правила](RULES.md)
- [Индекс документации](README.md)
- [Шаблоны](templates/)
- [Журнал](journal/)
