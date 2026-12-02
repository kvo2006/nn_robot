# STATE — текущее состояние проекта

Обновляется **после каждой задачи**. Это первое, что читает оркестратор в новой сессии, чтобы не перечитывать репозиторий.

- **Дата:** 2026-12-02
- **Действующий план:** **[PROJECT_PLAN_V2](PROJECT_PLAN_V2.md)** (ADR-0014): rolling front-контракты 2019–2026, **одно решение в день**, time-based split, затем ансамбль E1–E6. Старый `PROJECT_PLAN.md` действует в части целей/риска/gates.
- **Фаза:** 2 → **D1 edge-first (2026-12-02)**: E1-цепочка (F2/v1, F2/v1b/G4) исчерпана (оба NO_GO, VER-20261201-010/011 6/6 PASS, merged); разведочный экран плотной цели подтвердил отсутствие устойчивого сигнала (WFCV IC −0.018±0.034) и показал, что гейт `hit≥0.70` требует +15.3 %/квартал (SR≈13.6), а цель 9 % — `p≈0.456` (SR≈7.9). Предложены **ADR-0017** (edge-гейт + приёмка v2) и 10 направлений — [NOTE-20261202](research/NOTE-20261202-edge-first.md). Ждёт решения владельца; E2/E3 не запускать, test не читать.
- **Модель:** v1-бейзлайны logit/XGB обучены (NO_GO, MDL-20261130-001/002) — остаются как воспроизводимый baseline. E1-GBDT (V2, MDL-20261201-003/004) — честный NO_GO, заморожен. **Повтор E1 на F2/v1b (G4 intraday, MDL-20261201-005/006) — тоже честный NO_GO** (1m до 16:05 даёт слабый, но статистически реальный ранжирующий сигнал — PR-AUC значимо > shuffle-null, однако lift vs v1 незначим и precision ≈ base/random → операционной точности нет). Нейросети (TCN/Transformer/ensemble) **не запускаются до нового сигнального feature set** (не форсировать; кандидаты — label-барьеры/горизонт через ADR, классификатор-вторично, микроструктура).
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
- [x] **Фаза 2, шаг 8 (feature/dataset + baseline-модели) — реализован на `wip/phase2-baselines`, NO_GO:**
  - [x] Спека [features.md](architecture/features.md) + `configs/features.yaml` + ADR-0012 (обучение на полной популяции, test не трогаем).
  - [x] `src/nn_robot/data/{features,dataset}.py` (PIT-признаки §3, liquidity-гейт, split/purge/embargo, au/cls_w, manifest c `segment_stats`), `src/nn_robot/models/baselines.py` (logit + XGB-GPU, purged WFCV, isotonic/Platt, порог **на daily-канале**), CLI `scripts/{features,train_baseline,backtest_model}.py`; pytest **447 passed exit 0**.
  - [x] Датасет F1/v1: 2 575 146 → 2 495 422 (drop 3.10%), parquet SHA256 детерминирован; события: train 31 570 / val 3 430 / **test 0** (y=1).
  - [x] Обучение: logit 37 с, XGB-GPU 40 с; оба `status=NO_GO` (precision 1.6%/1.8% на 584 daily-val кандидатах, 4 позитива; WFCV PR-AUC 0.0084/0.0869).
  - [x] Интеграция с движком шага 7: `model_probability_mask` + `scripts/backtest_model.py`, test исключён (`test_touched=false`, 449 строк); val: logit 14 сделок/0 побед/PF 0.135, xgb 16/0/0.868; train+val 77/50 сделок.
  - [x] Отчёты `reports/backtest-model/RUN-.../long/{logit,xgb}.json|.md`, сравнение `reports/baselines-RUN-...-long.md`; model cards MDL-20261130-001/002; EXP-20261130-001 (failed/NO_GO).
  - [ ] **Блокер (ADR-0013, предложено):** test без событий (k_tp=3.4/H=3, ATR вырос → TP 7.1% за 3 дня), test=2.8 мес из-за row-count сплита → G7 «≥100 сделок» недостижим. Решение: rolling front-контракты 2019–2026 + time-based сплит (отдельный ADR) + пересмотр k_tp/H только на train/val.
  - [ ] Verification [VER-20261130-007](verification/VER-20261130-007-step8-baselines.md) 3×2 — PENDING; merge в main только после 6 PASS.
- [x] **Фаза 2 (V2), T1 (front-календарь + покрытие 1m) — реализован на `wip/phase2-v2` (первые прогоны сделаны):**
  - [x] Спека [front-universe.md](architecture/front-universe.md) + `configs/universe_v2.yaml` (16 семейств, реальные secid-префиксы).
  - [x] `src/nn_robot/data/front_v2.py` (roll max-OI/fallback volume, неделя экспирации, `days_to_expiry`, `is_gap`, coverage 1m) + `scripts/build_front_universe.py` + `tests/test_front_v2.py` (10 passed); полный pytest **457 passed**.
  - [x] Прогон на v1-лейке `RUN-20261130-201034-60f3316`: **13 152 front-строки, 7 семейств** (Si/RI/BR/GD/SR/GZ/CR), 274 контракта, 35 gap-дней; **покрытие 1m 151/320 (47%) ≥0.95** — половина front-контрактов без 1m.
  - [x] **T1 на полном лейке `RUN-20261201-062645-b199927`:** daily = v1 + v2 (later-wins) → **28 843 front-строки / 16 семейств / 523 контракта / 80 gap-дней (0.28%)**, coverage pairs **624/624** (100% с ≥1 1m-днём), диапазон 2019-01-10…2026-11-30, config_hash `42dd7f1a…`.
- [x] **Фаза 2 (V2), T2 (ISS-ингест для front-universe) — реальный прогон + QA завершены на `wip/phase2-v2`:**
  - [x] `src/nn_robot/data/ingest_v2.py` (6 стейджей: resolve/daily/specs/front/candles/qa) + `scripts/ingest_front.py` + `configs/ingest_v2.yaml` + `tests/test_ingest_v2.py`.
  - [x] Прогон `RUN-20261130-214437-b199927`: resolve **1404** кандидата, daily **768** контрактов (9 семейств вне v1), candles **523/523** (7 488 чанков, 0 ошибок), specs 63/759 `metadata_not_served` (исторические не в listing, expiry из daily).
  - [x] **QA PASS с задокументированными исключениями:** crosscheck ISS↔T-Invest **5/5 ok** (max diff 0.00%, n_common 2 964–6 052 мин; фикс декода Quotation `{units,nano}`); duplicate_begin **0** (фикс чтения canonical `1m.parquet`); ohlc_violations **4** (дефектная минута ISS 2022-04-27 10:27 у GZM2/SFM2/SRU2/SiM2 — не пайплайн); coverage 1m <0.95 — **28 пар** (MA-семья near-illiquid → liquidity-гейт; H2-2022 = halt торгов 2022-02-28…03-23 — рыночный факт; PTU2 — тонкая ликвидность).
  - [x] Детерминизм подтверждён; полный pytest **506 passed exit 0** (с регрессионными тестами на оба QA-фикса и object-day concat).
  - [x] **T3 завершён (ADR-0015):** cost-aware sweep `sweep-ext-20261201-2` (12 комбо; `c_R≤0.10`, cost_ok≥0.70, rate 9–15%, b_net≥1.9, H≤7) → **ровно 1 eligible: k_sl=1.5, k_tp=3.0, H=7** (rate 10.25%, b_net 1.937, EV +0.0103R, cost_ok 72.3%). Frozen labels `RUN-20261201-112000-b4cbe99`: 523 контракта, **23 890 меток, y_rate 10.9%, timeout 53.4%**; train 15 799/1 800, val 3 827/403, **test 3 898/362** (2025-10-03…2026-11-11). 1.25 отклонён (`c_R>0.10`, EV<0), H8 — capacity. Следующий шаг — E1 GBDT.
  - [x] **VER-20261201-008 (T1–T3) ЗАКРЫТ 6/6 PASS, merged в main:** A1 репро с нуля (T1 parquet байт-идентичен, **519/519** labels sha256 == manifest, sweep best 1.5/3.0/H7); A2 code-review (6 LOW, `_attach_costs`⇄`CostModel.breakdown` 1-в-1); A3 утечки (0 пересечений сплита, 0 необъяснимых roll, 0 меток на NaN-бар); A4 статистика (сплит 1400/299/299 дней, мощность test 113–141 сделок ≥100; MED: +0.0103R в пределах шума — z=1.22); A5 red-team (2 MED); A6 приёмка. Правки: `split_summary` в run.json frozen (split-сводка **rows 15 799/3 827/3 898, y 1 800/403/362**, границы 2024-07-26/2025-09-26, purge=H7, embargo=5; parquet байт-идентичны — 0 sha mismatch); pytest **508 passed exit 0**.
  - [x] **E1 — F2/v1 feature store реализован на `wip/phase2-v2` (к VER):** `src/nn_robot/data/{features_v2,dataset_v2}.py` (PIT G1/G2/G3, Wilder-ATR-14 QC vs atr_pct, DaySplit masks purge=7/embargo=5, au/cls_w, liquidity-гейт 30), `scripts/features_v2.py`, `tests/test_features_v2.py` (21); полный pytest **529 passed exit 0**. Прогон **`RUN-20261201-154118`** → `data/processed/features_v2/F2/v1`: population 23 890/519, split-assert PASS (**rows 15 799/3 827/3 898, y 1 800/403/362**), gate 23 128/23 890 (3.19%), 515 parquet, manifest/run.json (config `e4e460cf…`, git `a1b4fe5`, seed=None), отчёт `reports/features-F2-v1.json`.
  - [x] **E1 — аудит данных против спеки (E1-B) PASS → Прил. A features-v2.md:** спека выполнима, блокеров нет. Фактура: 0 меток без бара `< day`, ATR-QC **23 890/23 890 ≡ atr_pct** (очистка daily идентична лейблеру), contract_id==front secid **0/23 890**, сплит совпал точно (15 799/3 827/3 898, excluded 366); гейт: **403 insufficient_daily_days** (train 334/val 62/**test 0**) vs raw-подсчёт аудита 234 — разница в семантике очистки (NaN-OHLC placeholder дропаются тождественно лейблеру), предмет волны A1; G3-серии полные (frac 1.0); 670 меток (2.8%) были бы `intraday_na` под 1m-гейтом — только G4 (off в v1); 517 пустых daily-parquet пропускаются, 80 NaN-secid front-строк вне label-диапазона дропаются.
  - [x] **E1 — verification 3×2 [VER-20261201-009](verification/VER-20261201-009-F2-feature-store.md) ЗАКРЫТ 6/6 PASS (merge в main):** A1 байт-репро (515/515 sha, split/gate/ATR-QC точно, 234-vs-403 — семантика очистки), A2 code-review (4 LOW/INFO, pytest 529), A3 утечки (10/10: 0 PIT-нарушений, G3 23 128/23 128, survivorship 0/23 890, 1m не читается), A4 статистика (доли 14.96/14.96 ≤15%, мощность test [134,182] ≥100; **MED1** контракт фич 40+cluster+4 `*_na` / **MED2** ECE по сегментам → в ADR-0016+спека §7), A5 red-team (12 сценариев, 0 утечек/inf; 4 MED-1..4 → трекер F2 §4), A6 приёмка (10/10, команда воспроизведения в §6). Код/данные не менялись (байт-идентичны); правки — только docs. **`train_gbdt` постановка готова (MED-вводные в §4).**
- [x] **E1 — `train_gbdt` реализован + GPU-прогон → честный NO_GO на `wip/phase2-v2`:** [EXP-20261201-002](experiments/EXP-20261201-002-E1-GBDT.md), [MDL-20261201-003](models/MDL-20261201-003-GBDT-E1.md), [MDL-20261201-004](models/MDL-20261201-004-Logit-E1.md).
  - [x] `src/nn_robot/models/gbdt_v2.py` (контракт фич ровно 40+cluster+4 `*_na` A4-MED1; пересчёт au/cls_w на отгейтченном train MED-3; purged WFCV по дням train, folds=6, purge=7/embargo=5, **min_train_fraction=0.30** MED-4; ES через конструктор xgboost, dual-fit determinism; порог — ранжирование по калиброванной P на val, **cost-фильтр после порога** MED-2, `max_selectivity=0.0372` MED-3; **EV = p·E[r|1]−(1−p)|E[r|0]|−c_median** MED-1, E[r|·] из r_multiple; ECE по сегментам; бейзлайны always_long/random(5)) + `scripts/train_gbdt.py` (CLI, артефакты models_v2 + reports) + `tests/test_gbdt_v2.py` (22); **pytest 550 passed exit 0** (529+21; прогон `test_train_gbdt_xgb_end_to_end` на CUDA — determinism True).
  - [x] **Прогоны:** xgb `RUN-20261201-195105-e1xgb` (7.4 с, determinism verified=True), logit `RUN-20261201-194802-e1logit` (0.8 с) → **оба status=NO_GO** (precision_below_min_precision): val precision xgb 0.1003 vs base 0.1065 vs random 0.1047±0.0014 → **модель неотличима от случайного входа**; WFCV PR-AUC xgb 0.1164±0.0405 / logit 0.1214±0.0366 (lift ~1.1×); EV −0.0245R / −0.0235R; ECE val 0.0060 (калибровка ок.); cost_ok base 0.7679 (MED6 консистентно); **test не сожжён** (порога нет → power-check записан, не для принятия).
  - [x] **Verification 3×2 [VER-20261201-010](verification/VER-20261201-010-E1-GBDT-NO-GO.md) ЗАКРЫТ 6/6 PASS (merge в main):** A1 байт-репро (повторный прогон → fit_result байт-сравним, model/preprocessor/calibrator sha идентичны эталону, 12/12 утверждений), A2 code-review (контракт 45, WFCV/ES/калибровка чисты; MED: max_selectivity 0.0372→0.0250, n_folds 4/6), A3 утечки 10/10 (PIT: бар D+1 строку D не меняет, OOF 100% train, 0 val/test в фолдах/ES), A4 статистика 8/8 (SEM 0.0202≠std, z=0.49, EV<0 воспроизведён, null z=0.59), A5 red-team 10/10 (стресс усиливает NO_GO; M2: cost_ok top-140 0.93 — спека H3 поправлена), A6 приёмка 10/10 (merge NO_GO допустим). Некритичные правки — только docs; код/данные не менялись. **Итог: merge в main; E1 GBDT — честный NO_GO, baseline заморожен; E2 не запускать до сигнального feature set.**
- [x] **Фаза 2 (V2), D1 — edge-first диагноз + 10 новых направлений (записка, 2026-12-02, `wip/phase2-edge-direction`):** [NOTE-20261202](research/NOTE-20261202-edge-first.md) + **ADR-0017 (предложено)** + `scripts/edge_screen.py` (research-экран: плотная цель `r_multiple`, within-day IC, purged WFCV, permutation-null, EV@10 сделок/мес; test не читается).
  - **Экран (разведочный, train 15 465 → val 3 765):** target `r_multiple` → val pooled IC **+0.0747** (perm p=0.005), **within-day +0.0229**, EV_net@2.5 % **+0.225R**; но purged WFCV внутри train **IC −0.018 ± 0.034** (фолды +0.002/−0.040/−0.059/+0.026), within-day −0.038; по годам 2024 +0.323 vs 2025 +0.083; по кластерам commodities +0.482 / stocks −0.119; naive `−ret_5` +0.180 не хуже GBDT → **сигнала нет** (target `y`: WFCV IC +0.008 ± 0.025, разброс wdIC 0.28). Регрессор против `y`: rank IC **+0.0011**.
  - **Экономика (frozen-метки, `--econ`):** `E[r|1]=+2.0`, `E[r|0]=−0.1984` (таймаут **+0.339R**, 53.4 %, SL-first −1.004R), `c_R=0.0624`, `sd_R=1.033`, base 0.1091, break-even **p=0.1186**. `EV(p)=2.1984p−0.2608`: p=0.20 → +0.179R → **+2.2 %/квартал** (SR≈1.9); p=0.25 → +0.289R → +3.5 %/квартал; **9 %/квартал ⇒ p=0.456 (4.18× lift, SR≈7.9)**; **70 % ⇒ +15.3 %/квартал (SR≈13.6)**. DD −3 % не связывает (P(месяц<−3 %)≤0.2 % при EV≥0.2R) — связывает edge.
  - **Вывод:** остановка вызвана не моделями, а (a) отсутствием информации в текущих 53 фичах, (b) несовместимостью гейта 0.70 с целью 9 %. Предложены: edge-гейт D1 (ADR-0017), денежная цель по умолчанию, приёмка v2 (вариант A: `EV≥+0.10R`@≤10/мес, PF≥1.25, DD≥−3 %, n≥100) и 10 направлений (P0: carry/term structure из существующего v1-лейка, короткая сторона, экран; P1: кросс-секция, ре-ингест daily без потерь, календарь, микроструктура forward). **Проверено 2026-12-02:** `/iss/analytics/futoi/*` → 404 (позиции недоступны); `SWAPRATE` пуст (0.0/None) — carry считать из front-vs-next; v1-daily-лейк содержит всю кривую (`SiH0…SiH9`, 361 контракт), v2 — только front.
  - **Тесты:** `tests/test_edge_screen.py` (4: контракт фич, within-day IC, EV-фронт, экономика на синтетике) → полный pytest **569 passed exit 0**.
  - **Проверка возражения «комиссия + слиппедж съедят прибыль» (NOTE §2.1, ADR-0017 D6):** через проверенный `CostModel` (ADR-0010) на 23 890 метках. На 250 тыс. ₽ и риске 1 000 ₽ торгуемы **8 из 16** семейств (AF, CR, GZ, MMI, NA, SF, SR, SV; 6 534 решения = 27.4 %); Si (411 тыс. ₽, c_R 0.103, 46 % дней), GD (784 тыс., 0.131, 23 %), SF (0.142, 19 %) — отсекаются. Медиана издержек на торгуемом наборе **31.3 ₽ = 3.1 % риска** (c_R 0.0669) → 30 сделок/квартал = **0.38 % счёта** + платформа **0.47 %** = ~0.85 %/квартал; издержки = 4 % от gross для цели 9 %, 11 % для 3 %, 16 % для 2 %. 40 сделок/мес = **6.1 % счёта/квартал** (вся вселенная) → **вариант B (частота) отозван**. Стоп ×2 → c_R 0.0335, ×4 → 0.0167 (`c_R ∝ 1/стоп`): широкий стоп/H=20–30 — условие cost-viability, а не опция.


- [x] **Фаза 2 (V2), G4/intraday F2/v1b (повтор E1) — verification ЗАКРЫТ 6/6 PASS + merged в main (эксперимент завершён):**
  - [x] Спека [f2-v1b-intraday.md](architecture/f2-v1b-intraday.md) + `configs/features_v2_v1b.yaml` (F2/v1b, `include_intraday=true`, `min_intraday_minutes=30`).
  - [x] Разведка 1m-лейка: 523 каноник. / ~28.9М строк; сессия 06:00–20:49 UTC; **PIT `begin < 16:05 UTC`**; coverage 624 пар / 28 <0.95 / 670 меток; `decision_ts`=16:05 у всех 23 890 строк.
  - [x] `features_v2.py`: G4-константы (7 колонок) + `FEATURES_V2B_SCHEMA` + селекторы (v1 байт-идентичен при `include_intraday=false` — **515/515 parquet совпали**), `build_intraday_features` (чистая, PIT, count сохраняется при гейт/тонком, OPEN==0 guard), MED-4 `gap_d0` winsor ±0.10; `dataset_v2.py` `DATASET_V2_SCHEMA_V2B`; `scripts/features_v2.py` `_load_intraday` (later-roots-win, MED B), coverage-гейт пер-пар; `gbdt_v2.py` контракт 53/45, M4 assert, M3 (0 drop), `require_used_folds`; `configs/train_gbdt_v1b.yaml` (max_selectivity 0.0250, folds 7, min_train_fraction 0.10). pytest **565 passed**.
  - [x] Сборка **`F2/v1b RUN-20261202-010510-bcdeb8c`**: population 23 890→23 128 (gate 3.19 %, G4 не дропает строки), split-assert PASS 15 799/3 827/3 898 (y 1800/403/362), 515 parquet, manifest `93ba57979e99…`; G4-missingness train 3.05 %/val 3.03 %/test 5.72 %.
  - [x] **Байт-сверка с золотым аудитом B: 9/11 сэмплов в сторе = независимому расчёту (7 G4 + флаг); MAM2/MAH4 — gate-дни (`insufficient_daily_days`), не G4.**
  - [x] **Повтор E1 на GPU (xgb 10.4 c / logit 0.99 c) → честный NO_GO:** WFCV PR-AUC **0.1344±0.0380 / 0.1435±0.0336** (v1 0.1164/0.1214), val precision 0.1003 ≈ base 0.1065 ≈ random 0.1047±0.0014, EV −0.0245R < 0, ECE val 0.0151/0.0047, cost_ok 0.7679, determinism verified=True, WFCV 7/7 used. test — только power-check (3 315, prec 0.0941, LB 0.0846), **не сожжён**.
  - [x] Документы: EXP-20261201-003, MDL-20261201-005/006; отчёты `reports/features-F2-v1b.json`, `reports/train_gbdt-RUN-20261202-010510-bcdeb8c-{xgb,logit}.json|md`; репрo-команды в EXP §7.
  - [x] **Verification 3×2 [VER-20261201-011](verification/VER-20261201-011-G4-v1b-E1.md) ЗАКРЫТ 6/6 PASS (merge в main):** A1 байт-репро с нуля (v1 и v1b **515/515**, fit_result/артефакты xgb+logit байт-идентичны эталону, 12/12 утверждений, pytest 565); A2 code-review 9 п. PASS (2 LOW: нет unit-теста raise require_used_folds, нет теста all-NaN `_drop_all_bad`); A3 утечки PASS + **MED-2 coverage-гейт (secid,year) full-year → lookahead** (162 lookahead-inflated train-строки: PTU2 144 + RIM2 18; **0 в val/test** → приёмка не затронута); A4 статистика PASS + MED-1 (null-перм GPU: within-day p≈0.02 → **PR-AUC значимо > shuffle-null — слабый, но реальный ранжирующий сигнал**; lift vs v1 незначим z=0.73; precision/EV без изменений → NO_GO честен) + LOW-2/3; A5 red-team 8/8 сценариев («NO_GO не разбит»; 2 MED: слиппедж семейно-константный, XGB-calibrated 4 ур. на val; 1 LOW минута-дефект) + A6 приёмка 10/10 (блокеров 0). Правки — только docs (word-fix MED-1, медиумы в трекер); код/данные/метрики не менялись. **Вывод по v1b: G4 даёт слабый, но статистически реальный ранжирующий сигнал (PR-AUC значимо > shuffle-null, p≈0.02), однако lift vs v1 незначим (z=0.73) и precision/EV без изменений → 0.70-hit селекция не достижима; E2 TCN НЕ форсировать до нового сигнального feature set. Трекер v1b: MED-2 coverage-гейт as-of-D (A3), MED-A5 (slippage ликвидно-зависимый, XGB-калибровка), MED6/MED8 — в будущие итерации.**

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
| **База комиссии (факт, 2026-12-02)** | **0,040% берётся от ГО, не от стоимости контракта**: BR-7.26 — 6.03/6.50/6.66/6.71 ₽ за контракт = 0.0400% ± 0.15% от ГО (16.4–18.6 тыс. ₽) при нотионале 69–77 тыс.; модель A (0.04% нотионала) завышает комиссию в ~5 раз | `OperationsService/GetOperations` (407 операций) + `InstrumentsService/Futures`; ADR-0018 |
| **Тариф счёта (факт)** | в истории комиссия по акциям = **0.2996–0.3009%** → тариф **«Инвестор»**, не «Трейдер» (0.04%); для фьючерсов ставка та же | там же |
| Биржевой сбор / обслуживание | отдельных операций `BUYSELLFEE` и платы 390 ₽/мес в истории **нет** — сбор не списывается отдельной строкой (частично закрывает Q5); плата требует подтверждения выпиской | там же |
| Обслуживание «Трейдер» | 0 или 390 ₽/мес (0 при отсутствии сделок) | help.tbank.ru |
| T-Invest лимиты | котировки 300/мин, ордера 100/мин, стоп-ордера 50/мин | investAPI/limits |
| История T-Invest | архив минутных свечей по 1 году за запрос | investAPI/head-marketdata |
| Sandbox | стоп-заявок в `SandboxService` нет | investAPI/sandbox |
| ISS TLS | с CA-bundle HTTPS 200 (без bundle — ошибка цепочки) | verified probe |
| ISS история | минутные свечи с 2019 на проверенных контрактах, пагинация `start` | ISS candles/history |
| Si-12.26 | цена 82 525 ₽, ГО 12 631,31 ₽, шаг 1 ₽, сбор 3,81 ₽/контракт | ISS securities |
| Frozen labels V2 | `RUN-20261201-112000-b4cbe99`, 1.5/3.0/H7 (ADR-0015), 23 890 меток, test 3 898/362 (2025-10-03…2026-11-11); split в run.json | `data/processed/labels_v2/.../run.json` |

## 4. Открытые вопросы / блокеры

### Текущие блокеры research (Phase 2–4)

0. **Информационный блокер (главный, 2026-12-02):** текущий набор фич (F2/v1 и v1b,
   53 фичи: G1 daily + G2 контракт/фронт + G3 cross-asset + G4 1m) **не содержит
   устойчивого сигнала** — 3 независимых протокола (EXP-20261201-002/003 +
   разведочный экран плотной цели NOTE-20261202 §1.3: purged WFCV IC −0.018 ± 0.034,
   within-day −0.038) дают одинаковый вывод. Плюс **несовместимость приёмки с целью**:
   `hit ≥ 0.70` ⇒ +15.3 %/квартал (SR ≈ 13.6), `9 %/квартал` ⇒ `p ≈ 0.456`
   (4.18× lift, SR ≈ 7.9); связывающее ограничение — edge, не DD. Направление
   следующего шага зафиксировано в [NOTE-20261202](research/NOTE-20261202-edge-first.md)
   (P0: carry/term structure из существующего v1-лейка, короткая сторона, edge-screen;
   P1: кросс-секция, ре-ингест daily без потерь, календарь, микроструктура forward).
   **Требуется решение владельца по ADR-0017 (предложено): edge-гейт + приёмка v2.**
   До решения: E2/E3 не запускать, test не читать, риск/частоту не менять.

1. **Бэктест-пайплайн:** triple-barrier + meta-label + weights + split, cost/slippage model и event-driven backtest **закрыты** (VER-20261130-004/005/006 — 6/6 PASS каждая, merged, эталон 2 575 146 меток, `backtest/{costs,sizing,engine,broker_sim,fills,metrics,stress,reports,baselines}` в репо); **шаг 8 (features/dataset + baseline-модели) реализован, NO_GO** — см. §2 и ADR-0013.
2. **Модели:** logit и XGB-GPU на **F2/v1 (E1)** — оба NO_GO (precision ≈ base/random, PR-AUC 0.116/0.121, EV<0; MDL-20261201-003/004). **Повтор E1 на F2/v1b (G4 intraday, MDL-20261201-005/006) — тоже NO_GO** (WFCV PR-AUC 0.1344±0.0380 / 0.1435±0.0336 — **слабый, но статистически реальный ранжирующий сигнал**: значимо > shuffle-null p≈0.02, однако lift vs v1 незначим z=0.73 и val precision 0.1003 ≈ base 0.1065 ≈ random 0.1047±0.0014 → операционной точности нет; EV −0.0245R; determinism verified=True; EXP-20261201-003). **Вывод: daily+1m-агрегаты до 16:05 (F2/v1 и v1b) не дают 0.70-селекцию при sel≤2.5% — GBDT/logit без операционного сигнала.** E2 TCN/E3 Transformer **не запускать до нового сигнального feature set** (не форсировать). Трекер v1b: MED-2 coverage-гейт as-of-D (A3), MED6/MED8 — в будущие итерации.
3. **Диагноз v1 (ADR-0013) → решение V2 (ADR-0014):** test без событий и row-count сплит были следствием снимка tradable-6 и минутных меток. V2: rolling front 2019–2026 (16 инструментов), одно решение в день, time-based split, sweep барьеров на train/val. Это **рабочий путь к G7**, а не блокер. **T1/T2/T3 закрыты** (front 28 843/16 семейств, ISS QA PASS с документированными исключениями, frozen labels 1.5/3.0/H7; VER-20261201-008 **6/6 PASS, merged в main**; см. §2). **E1 (GBDT) — честный NO_GO; повтор E1 на G4/v1b — тоже NO_GO** (EXP-20261201-003): диагноз по признакам, а не по данным — **daily+1m-агрегаты не дают сигнала для 0.70-селекции при ≤10 сделок/мес. Далее: не форсировать E2; кандидаты нового feature set — label-барьеры/горизонт (через ADR), классификатор-вторично (meta-labeling), микроструктура; MED8/MED6 — в будущие итерации.**
4. **Данные:** MOEX ISS отдаёт `value=0` для 1m-фьючерсов → `vwap_dev_d0` полностью NaN (logit отбрасывает, XGB игнорирует), `vwap_dev_na` константа; исправление — новый feature set v2/другой источник.
5. **Комиссии:** подтвердить, включены ли биржевые сборы в брокерскую комиссию (сбор за контракт 3,81 ₽ зафиксирован, но агрегация с комиссией брокера не проверена).
6. **Налоги:** НДФЛ с финансового результата; включить в net-цель после консультации.
7. **LOW/данные:** liquidity-гейт шага 8 реализован (drop 3.10%, `insufficient_bars_day_decision`=21 201); разреженная 1m-история дальних контрактов остаётся частью selection-bias блокера (ADR-0013): бэктест 2022–2026 опирается на вечные контракты, а SiZ6/SRZ6/GZZ6 почти не имеют истории до рампы.

### Открытые LOW шага 7 — бэктест (трекер после VER-20261130-006, не блокируют)

- **ГО считается по одной позиции, не по сумме книги** (engine.py:274-295, sizing.go_check): при текущем конфиге макс. портфельный ГО≈8%<35% — безопасно, но при росте ГО-контрактов проверять портфель (шаг 8/live).
- **gap_sl/barrier/is_timeout нет в trade-book отчёта** (reports.py): 1 исполненная gap-сделка (r≈−1.02) в отчёте невидима.
- **always_long без side-фильтра** (baselines.py:128; engine.py:403) — корректно только для long-паркетов; для смешанных side нужен фильтр.
- **max_concurrent не срабатывает никогда** (real count=0): 3 кластера + one_per_cluster структурно дают ≤3 позиции.
- **cash_multiplier(engine)×cost_sensitivity(stress)=4×** достижимо программно; через CLI/YAML недостижимо (`from_yaml` не читает cash_multiplier, pinned=1.0) — добавить assert в cost_sensitivity при необходимости.

### Медиум V2 T1–T3 (трекер E1, найдены A5 red-team, не блокируют merge)

- **MED6 cost_ok под стрессом:** gate cost_ok≥0.70 (ADR-0015) держит base case 0.72307, но при slippage×1.2 / fee×1.1 → **0.665 < 0.70** — выбранное комбо 1.5/3.0/H7 в заявленных stress-допусках перестаёт быть eligible (25.7% строк c_R>0.10: GD/SF/Si/EU/NA). До E1: пересчитать/задокументировать чувствительность порога или зафиксировать его как stress-sensitive (не закрыт в движке — stress ×1.5/×2 уже есть).
- **MED8 корреляция/селективность:** ~251 решений/мес и ~28 TP/мес без фильтра; крос-корреляция TP: CR-Si 0.73, EU-Si 0.70, CR-EU 0.67, NA-SF 0.51; ≥3 TP/день — 397 дней (20%). Для лимита ≤10 сделок/мес нужна селективность ≤4%; лимиты 3 позиции + 1/кластер гасят FX-тройку. Учесть на E1 (порог/отбор, correlation-cluster в модели).
- **1m-coverage-гейт в F2:** coverage_1m ≥0.95 у 596/624 пар; 28 исключений (MMI 0.34–0.82 почти теряют 1m-признаки — 595 меток MMI, halt-пары, PTU2). Ликвидность/coverage-гейт для 1m-признаков — явный вход F2.
- **LOW A5:** 465/28 763 битых daily-баров (1.6%, из них 460 all-NaN placeholder-строк в лейке) — метки их не читают; 293 метки (1.2%) имеют окно через no-data-день контракта — соответствует рынку; завести в daily-QA фильтр all-NaN placeholder-строк.

### Медиум E1-F2 (трекер F2, найдены A5 red-team VER-20261201-009, не блокируют merge; учесть в `train_gbdt`)

- **MED-1 асимметрия нормализации:** `features_v2._normalize_daily:187-209` дропает dup TRADEDATE, `labels_v2._normalize_daily:205-218` — нет. В данных 0 dup; guard — ATR-QC fail-fast (features_v2.py:441-471). Унифицировать в E1 (единый `_normalize_daily` для меток/фич — RULES §7 один код).
- **MED-2 OPEN==0 → gap_d0=−1.0 молча** (`features_v2._normalize_daily` не фильтрует OPEN==0): в real-данных 0 строк (совпадает с CLOSE==0, дропается), но synthetic-фид сломал бы — добавить PIT-дроп/assert.
- **MED-3 au/cls_w считаются на train ДО гейта** (15 799) vs обучение на 15 465 (дроп 334, ~2.1% смещение нормировки) — в `train_gbdt` пересчитать au/cls_w на отгейтченном train (или задокументировать масштаб).
- **MED-4 выбросы gap_d0:** 17 строк >|10%|, макс 21.9% (RIM2 2022-03-24 — реальный halt-reopen); без винзоризации — GBDT-устойчивость, мониторинг на E1 (feature cliffs).
- (A4, закрыты в VE) **MED контракт фич/калибровка** перенесены в ADR-0016/спека §7: подавать ровно FEATURE_V2_NAMES(40)+cluster+4 `*_na` (не 55 — протечка таргета); ECE по сегментам (y_rate 11.4→10.5→9.3%, χ² p=0.0006), EV по фактическому test-rate.

### Медиум v1b (трекер VER-20261201-011, найдены A3/A4/A5, не блокируют merge; учесть в следующем feature set)

- **MED-2 (A3) coverage-гейт (secid,year) — full-year → lookahead:** гейт считается по покрытию 1m за весь календарный год, включая дни после D — 162 lookahead-inflated строки (full-PASS/as-of-FAIL), все train (PTU2 144 + RIM2 18), **0 в val/test** → метрики приёмки не затронуты, NO_GO честный. **Фикс: гейт as-of-D (trailing/MTD) либо задокументировать lookahead** — для будущего feature set.
- **MED (A5) слиппедж семейно-константный, не ликвидно-зависимый:** «тонкие» строки (intraday_na, halt-дни) имеют c_R 0.039 < 0.071 у обычных → модель недооценивает издержки на тонкой ликвидности. Модель ликвидно-зависимого slippage — в будущие итерации cost-model.
- **MED (A5) XGB-calibrated probs — 4 уникальных значения на val (logit 22):** селекция тонкого хвоста для XGB невыразима (дискретизация). Рассмотреть Platt/более гранулярную калибровку или скоринг-преобразование в будущих моделях.
- **LOW (A5) дефектная минута 2022-04-27 10:27 UTC:** 3 train-строки в сторе, эффект +0.034% realized_vol/0% range — отчётно не меняется; фильтр оставить в daily/1m-QA (есть в QA-исключениях).
- **LOW (A4) MED8 day-TP-корреляции зависят от определения/периода:** пересчёт CR-Si 0.44/EU-Si 0.64/CR-EU 0.36/NA-SF 0.44 (vs трекер 0.73/0.70/0.67/0.51) — направление то же, нужен единый протокол расчёта перед использованием в отборе фич.
- **LOW (A2) покрытие тестами:** нет unit-теста ветки raise `require_used_folds`; нет теста all-NaN-ветки `_drop_all_bad`.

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
8. ✅ ~~Обучить baseline-модели на GPU, purged CV; feature-сборка датасета (liquidity-гейт ADR-0009)~~ — **готово на `wip/phase2-baselines`, NO_GO**: F1/v1 (2 495 422), logit+XGB-GPU, daily-порог, интеграция с движком, отчёты, model cards, EXP-20261130-001; pytest **447 passed**.
9. ✅ ~~**T1 (V2):** `scripts/build_front_universe.py` + `configs/universe_v2.yaml` → front-календарь 2019–2026 по 12 базовым инструментам (OI/volume), отчёт покрытия 1m по контрактам/годам~~ — **готово (полный лейк `RUN-20261201-062645-b199927`: 28 843 front-строки / 16 семейств / 523 контракта; первый прогон на v1 — 7 семейств, 47% пар)**.
10. **T2–T3 (V2):** ~~ingest 1m/daily/specs (ISS + T-Invest fallback), QA-гейты~~ — **готово (`RUN-20261130-214437-b199927`, QA PASS с исключениями)**; ~~sweep + freeze меток~~ — **готово (ADR-0015, frozen 1.5/3.0/H7, `RUN-20261201-112000-b4cbe99`, 23 890 меток, test 3 898/362)**; verification [VER-20261201-008](verification/VER-20261201-008-T1T3-v2-data-and-labels.md) **6/6 PASS + merged в main**; **E1:** F2/v1 feature store построен (`RUN-20261201-154118`, 23 890/519, split-assert PASS, gate 23 128/3.19%, `data/processed/features_v2/F2/v1`), аудит (E1-B) PASS (Прил. A), **verification [VER-20261201-009](verification/VER-20261201-009-F2-feature-store.md) 6/6 PASS + merged в main**; **`train_gbdt` реализован + прогон на GPU → честный NO_GO** (xgb `RUN-20261201-195105-e1xgb`, logit `RUN-20261201-194802-e1logit`; val precision ≈ base/random, WFCV PR-AUC 0.116/0.121, EV<0, determinism verified=True; EXP-20261201-002, MDL-20261201-003/004; **pytest 550 passed**; test не сожжён) → **verification 3×2 [VER-20261201-010](verification/VER-20261201-010-E1-GBDT-NO-GO.md) ЗАКРЫТ 6/6 PASS + merged в main (`bcdeb8c`; NO_GO честный, артефакты+доки смержены)** → **E2 TCN НЕ запускать до сигнального feature set: шаг = G4/intraday F2/v1b + повтор E1-протокола (max_selectivity 0.0250, WFCV ≥6 folds)**. **G4/v1b ЗАВЕРШЁН → честный NO_GO (`wip/phase2-v1b`):** спека `docs/architecture/f2-v1b-intraday.md`, конфиги `features_v2_v1b.yaml`/`train_gbdt_v1b.yaml`, feature store **F2/v1b `RUN-20261202-010510-bcdeb8c`** (23 128 строк, gate 3.19%, G4 не дропает, split-assert PASS, v1 байт-идентичен 515/515), повтор E1 (xgb 10.4 c / logit 0.99 c) → **оба NO_GO** (WFCV PR-AUC 0.1344±0.0380/0.1435±0.0336 — слабый, но статистически реальный ранжирующий сигнал: значимо > shuffle-null p≈0.02, lift vs v1 незначим z=0.73; val precision 0.1003 ≈ base/random; EV −0.0245R; **pytest 565 passed**; test не сожжён, power-check 3 315/prec 0.0941/LB 0.0846); EXP-20261201-003, MDL-20261201-005/006; **verification [VER-20261201-011](verification/VER-20261201-011-G4-v1b-E1.md) ЗАКРЫТ 6/6 PASS + merged в main** (A1/A2/A3/A4/A5/A6 PASS; MED-2 coverage-гейт as-of-D, MED-A5 slippage/XGB-калибровка — трекер §4) → **E2 TCN НЕ форсировать до нового сигнального feature set** (кандидаты: label-барьеры/горизонт через ADR, классификатор-вторично, микроструктура; MED8/MED6 — в будущие итерации). Детали — `PROJECT_PLAN_V2.md`, EXP-20261201-002/003, спека v1b.

11. **D1 (2026-12-02) — ADR-0017 (edge-гейт + приёмка v2) остаётся открытым, но работу не блокирует.** Владелец: **цель не меняем** (hit ≥ 0.70, 9 %/квартал, DD −3 %, ≤10 сделок/мес). Работа идёт по [PLAN-20261202](research/PLAN-20261202-max-extraction.md).
11а. **C1 (2026-12-02, P0) — издержки: ADR-0018** (**принято и реализовано**): `commission_basis: margin` (0.040 % от **ГО**, факт по 4 сделкам BR), `go_ratio` по 16 семействам, движок/sweep/train_gbdt прокидывают ГО, `notional` оставлен для воспроизведения; `tests/test_costs_margin.py` (6) → pytest **575 passed**. Re-check на train+val: `cost_ok` при k_sl=1.0 → 0.718 (было 0.424), при 1.25 → 0.833 (было 0.612); sweep 30 комбо — eligible 5, победитель **не изменился** (`1.5/3.0/H7`, EV_sweep **+0.0568R** vs +0.0103R). **Пересмотр freeze не нужен.** Осталось: 3×2 verification (VER); сверить тариф («Инвестор» на счёте → планируется «Трейдер») и плату 390 ₽/мес; откалибровать stop-слиппедж по реальным fills.
12. **Передача исполнителю (PLAN-20261202).** Оркестратор выдаёт пакеты задач ≤300 слов; исполняет другая модель (≤2 субагента одновременно). Первые три пакета готовы: **T3** (метрика-судья `scripts/eval_harness.py`), **T2** (carry/term-structure `features_v3.py`, блок `C_*`), **T1** (ре-ингест daily с `SETTLEPRICE/WAPRICE/NUMTRADES/OPENPOSITIONVALUE`). Дальше по фазам P1→P10: блоки фич B1–B5 (A1–A7 гигиена), feature store **F3**, D1 деревья (XGBRanker/LGBM), D2 TCN мульти-таск, D3 cross-asset attention, D4/D5 ансамбль+conformal, P9 stress/PBO + 6 проверок, P10 один запуск test.
13. **Правила исполнения (жёстко):** PIT-тест каждого нового блока до merge; test не читается; единая метрика-судья `precision@10 сделок/мес`; ablation-таблица по блокам; stop-rule — если после P9 `precision@10/мес < 0.70` на val, test не запускается, фиксируется NO_GO с разбором вклада блоков.

14. ✅ **T0 (PLAN-20261202) — контракт `predictions.parquet` (`wip/t0-predictions`).** `gbdt_v2.py` (`PREDICTIONS_SCHEMA_V2`, `prediction_frame`, `FitResultV2.predictions`), `scripts/train_gbdt.py` (пишет `predictions.parquet` + SHA256), `tests/test_gbdt_v2.py` (+2). GPU-прогон на frozen F2/v1b (`configs/train_gbdt_v1b.yaml`): `RUN-20261202-135500-t0pred` (xgb+logit), повтор `RUN-20261202-140100-t0pred2` (xgb) → **SHA стабилен**. Приёмка PASS: файл для xgb/logit, **val=3 765 / test=3 898**, `p_calibrated` ∈ [0,1], WFCV PR-AUC 0.1344±0.0380 / 0.1435±0.0336 (воспроизведены), determinism verified=True; pytest **577 passed exit 0**. Отличие val-точности/EV/EV от отчёта VER-011 (prec 0.1003→0.1047, EV −0.0245→+0.000036, cost_ok 0.768→0.951) — следствие ADR-0018 (база=ГО) в текущем `costs.yaml`; WFCV-AUC/порог/NO_GO не изменились. Далее: **T3** (`scripts/eval_harness.py`) на этих предсказаниях; **T1/T2 — параллельно (CPU)**.

15. ✅ **T1 + T2 + T3 (PLAN-20261202 §8) — исполнены, приняты, запушены на `wip/t0-predictions` (2026-12-02).** Путь коммитов: T3 `9c6a5b2`→`3339536`→`2fb7cf8`, T2 `4e22d91`, T1 `8288483`. Полный pytest **607 passed exit 0**. Merge в main — после P9 (полный 3×2 verification).
    - **T3 — метрика-судья `scripts/eval_harness.py` (EXP-20261202-002, приёмка PASS):** ранг внутри дня → cost-фильтр `c_R≤0.10` (база ГО) → лимиты (≤1 кластер / ≤3 поз. / H=7) → `k=round(0.025·N)` → precision@k / Wilson LB / EV_net / AUC-PR + кривая 10/20/40 сделок/мес; контроли `always_long` / **random@k 5 сидов** / baseline E1 xgb; отчёты `reports/eval-RUN-<id>-<seg>.{json,md}` (прямые файлы, коммитятся), test помечен «report-only power-check». **Val (xgb t0pred, k=94): precision@94 0.1064** (E1 0.1047 base rate cost-ok, Δ=0.002 ✓), EV_net +0.1846, **AUC-PR 0.1288** (E1 WFCV 0.1344±0.038, Δ=0.006 ✓), **random 0.1191±0.0318 ✓**; повтор байт-идентичен (JSON sha `EC177B58…`). Test (report-only): prec@97 0.1753, AUC-PR 0.1145 — не для решений. **Инсайт:** precision 0.1047 из отчёта E1 — base rate (порог пропускает все val) → судья честно подтверждает «сигнала нет» на текущих фичах. 14 тестов.
    - **T2 — carry/term-structure блок `C_*` (EXP-20261202-003, приёмка PASS, F3/C/v1):** `features_v3.py` + CLI + конфиг + 9 тестов; PIT строго (`searchsorted(side='left')−1`, OI ≤ D−1), 0 дроп (23 890/23 890), 16/16 семейств, **coverage TOTAL 94.92 %** (15/16 ≥91 %; **MMI 35.13 %** — структурное исключение, один front торгует ~2/3 дней); sha `carry.parquet` `76ab0e50…bd6a8`; **независимый байт-репро оркестратора MATCH** (rerun == committed == report). Вход для feature store F3/D1.
    - **T1 — ре-ингест daily полных колонок в новый root `moex_iss_v3` (EXP-20261202-004, приёмка PASS):** `DAILY_HISTORY_COLUMNS` (11 колонок: +SETTLEPRICE/WAPRICE/NUMTRADES/OPENPOSITIONVALUE), `ingest_v2.py` поле `lake` (default `moex_iss_v2` — **frozen v1/v2 байт-неизменны: baseline 26 685 файлов → 0 changed/0 missing/0 added**), per-secid+индекс манифесты, чистая `daily_columns_qa` (гейт «NaN ≤1% на торговых строках»), `--lake/--daily-families`, `configs/ingest_v3.yaml`, `scripts/qa_daily_columns.py`. Прогон `RUN-20261202-114407-209a008`: 1404/1404 handled 0 failed, 526 непустых (полная кривая), **523/523 front непустые** (v2 — 249/523), presence 100 %, NaN на торговых строках 0.0 % (WAPRICE 14.65 % overall — все на днях без сделок, рыночный факт); детерминизм 96/96 byte-identical; QA `pass: True`; 24 теста. **Кавеат владельцу:** семантика гейта — «NaN ≤1 % на торговых строках».
    - **Следующее (P1→P10):** B1-гигиена (A1–A7) → feature store **F3** (G1–G4 + C + B-блоки на v3-лейке) → D1 деревья (XGBRanker/LGBM) → D2 TCN → D3 attention → D4/D5 ансамбль+conformal → P9 stress/PBO + полный 3×2 → P10 один запуск test под судьёй T3. Stop-rule: precision@10/мес < 0.70 на val после P9 ⇒ NO_GO без test.

16. ✅ **B2 (P2′) + A1/A2 (P1) — приняты и запушены на `wip/t0-predictions` (2026-12-02).** Полный pytest **638 passed exit 0**. Merge в main — после P9.
    - **B2 — микроструктура 1m `M_*` (F3/M/v1, `88bd245`, EXP-20261202-005):** 12 raw-метрик + MA 5/10/21, PIT `[00:00,16:05 UTC)` дня D (как G4), MA строго по дням до D−1; `amihud` по VOLUME (ISS `value=0`); **23 890/23 890 (0 дроп), 519 контрактов, 51 колонка, coverage 96.76 %** (14/16 семейств 100 %; **MMI 1.51 %** — структурно near-illiquid); sha `3056bb54…`; независимый байт-репро MATCH; **C-регрессия byte-identical** (`carry 76ab0e50…`); 12+9 тестов.
    - **A1 — as-of 1m-coverage-гейт (MED-2 A3; `8fa0266`, EXP-20261202-006):** `coverage_mode legacy|as_of_trailing` (default legacy), `coverage_trailing_days=168`; `as_of_trailing_coverage_ok` (окно `(D−168,D)` строго до D, бары `begin<16:05`); legacy воспроизводит F2/v1b байт-идентично; новый `F2/v1b-asof` (frozen не тронут). **Гейт-flips: train 178 G4-dropped (⊇ A3-162), val 0, test 69 (вкл. 3 MATERIAL lookahead MAM6/MAU6 2026) → 0 lookahead в val/test by construction**; non-G4 0 mismatch.
    - **A2 — единый `normalize_daily` (MED-1/MED-2 F2):** общий `src/nn_robot/data/daily_common.py`, делегируют оба `labels_v2`/`features_v2` (dup→first, all-NaN drop, OPEN==0+gap-guard→NaN, OHLC-invariants опционально). **Warm-up byte-identity (независимо подтверждён): labels 523/523, F2/v1b 519/519, F2/v1 519/519** per-contract sha — 0 mismatch (519/515/515 файлов на диске; 4 пустых parquet в манифестах).
    - **Следующее (план §7):** P2 (A3/A4 ликвидность/halt + A6 `preprocess_v3`) ∥ P2′-расширение → P3 (B3/B4/B5) → **P4 feature store F3** (G1–G4-asof + C + M + B-блоки, ablation-таблица) → P5 D1 деревья (GPU) → P6 D2 TCN → P7 D3 → P8 ENS+conformal → P9 stress/PBO + полный 3×2 → P10 test. GPU-фазы только последовательно.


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
- [ADR-0010](decisions/ADR-0010-cost-model.md) — консервативная агрегация издержек, без двойного учёта слиппеджа.
- [ADR-0011](decisions/ADR-0011-backtest-engine.md) — метки = ground-truth fills; движок добавляет только cash.
- [ADR-0012](decisions/ADR-0012-baselines-step8.md) — обучение на полной популяции; test не трогается на шаге 8.
- [ADR-0013](decisions/ADR-0013-test-segment-infeasible.md) — test без событий + row-count сплит → диагноз v1; расширение истории/rolling front + time-based split (**предложено**).
- [ADR-0014](decisions/ADR-0014-plan-v2-rolling-universe-daily-labels.md) — **действующий план V2:** rolling front 2019–2026, дневные метки, time-based split, ансамбль E1–E6 (**принято**).
- [ADR-0015](decisions/ADR-0015-cost-aware-barriers-freeze.md) — **frozen барьеры 1.5/3.0/H7** по cost-aware sweep; 1.25 отклонён (`c_R>0.10`), H8 — capacity (**принято**).
- [ADR-0016](decisions/ADR-0016-f2-e1-features-scope.md) — **E1:** F2/v1 daily-first feature set (G1/G2/G3), протокол обучения (WFCV ≥6, ECE≤0.05, порог на val ≤4%, EV>0, cost-чувствительность stress-sensitive, test — только power-check); G4/intraday — F2/v1b (**принято**).
- [ADR-0017](decisions/ADR-0017-edge-screen-gate-and-kpi-tiers.md) — **edge-first:** обязательный IC/EV-экран (within-day IC ≥ +0.03, WFCV ≥ +0.03, perm p ≤ 0.05, EV ≥ +0.10R@≤10/мес) перед любым обучением; денежная цель по умолчанию; приёмка v2 (EV/DD/PF вместо `hit ≥ 0.70`), 0.70/9 % — west (**предложено**, блокирует research до решения владельца).
- [ADR-0018](decisions/ADR-0018-commission-base-margin.md) — **база комиссии = ГО** (0.040 % от ГО, подтверждено историей операций), слиппедж — отдельная калибровка, frozen-барьеры подлежат повторному sweep (**предложено**).

## 7. Ссылки

- [План](PROJECT_PLAN.md)
- [Правила](RULES.md)
- [Индекс документации](README.md)
- [Шаблоны](templates/)
- [Журнал](journal/)
