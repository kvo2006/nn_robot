# STATE — текущее состояние проекта

Обновляется **после каждой задачи**. Это первое, что читает оркестратор в новой сессии.

**Бюджет контекста (ADR-0035).** Здесь только **актуальный срез**: ≤ 400 строк / ≤ 30 КБ.
История обновлений, закрытые чек-листы и прошлые циклы — `docs/journal/` и
[archive/STATE-history-2026-12.md](archive/STATE-history-2026-12.md) (в сессию **не** грузится).
Правило: новое вытесняет устаревшее в архив, а не копится. Гард: `tests/test_docs_budget.py`
(`scripts/check_docs_budget.py`).

## 0. Сейчас — 2026-12-20, обновление-54 (**действующий план — [PLAN-20261219s «DATA-FIRST → GPU-NN»](research/PLAN-20261219s-data-first-gpu-nn.md)**, [PROMPT-20261219s-short](research/PROMPT-20261219s-short.md), [ADR-0042](decisions/ADR-0042-data-first-gpu-nn-ban-derived-gates.md), пре-рег T-20261219-61…66; шаги: 0 git-фиксация терминала (**done**) → D0 диагностика (**done**) → D1 гипотезы (**done**) → D2 признаки/таргеты (**done**) → D3 модели на GPU (**done**) → **D4 кандидат (сейчас)** → D5 freeze + один `test`; единственный числовой порог — T-20261217-54; ≤10 д, ≤26 GPU-ч)

**Терминал GOAL-3 рев. 2:** H0 PASS (`hg-H0-done`), H1 FAIL (`hg-H1-done`), G0 PASS (`hg-G0-done`), G1 FAIL (`hg-G1-done`), G2 FAIL (`hg-G2-done`), G4 → §4 D10 ([PLAN-20261218p](research/PLAN-20261218p-goal3.md), [PROMPT-20261218p-short](research/PROMPT-20261218p-short.md), [ADR-0041](decisions/ADR-0041-goal3-plan-after-h1-kill.md)); фиксация — тег `hg-goal3-final` (шаг 0 сделан). Предыдущие: [PLAN-20261217n «HOURGLASS-PORTFOLIO» (ревизия 3)](research/PLAN-20261217n-portfolio-hourglass.md) ·
[ADR-0038](decisions/ADR-0038-hourglass-portfolio-hourly-restructuring.md) +
[ADR-0039](decisions/ADR-0039-hourglass-portfolio-drop-calendar-stop-and-hard-turnover-caps.md) +
[ADR-0040](decisions/ADR-0040-hourglass-portfolio-latency-and-runtime-margins.md); [ADR-0036](decisions/ADR-0036-hourglass-hourly-big-move-selection.md) +
[ADR-0037](decisions/ADR-0037-hourglass-rev2-goal3-risk-sizing-wide-geometry-api.md) — история. Ветка `wip/lp-net`.

**Ревизия 3 (запрос владельца, 2026-12-17):** объект — **качественный портфель, которым модель управляет каждый час**
(состояние портфеля + рынок + 100–300 имён → enter/add/trim/hold/exit/flat; SL/TP пересматриваются в улучшающую
сторону; f_i ∈ [0.25 %, 1.5 %], Σrisk ≤5 %, вал. экспозиция ≤100 % без плеча; режим invested/defensive/**cash**;
**пустой портфель штатен**). Cost-aware правило: act ⇔ E[improvement] > cost + δ, гистерезис, штраф γ·turnover;
guardrail cost drag ≤0.30 %/мес, сделок ≤10/мес (≤30 report) — жёстких лимитов текучести нет. **Числа-основание**
(`reports/probe-plan-h0-portfolio2-20261217.json`, 40 имён, 75 мес): EW40 +0.515 %/мес / maxDD −51.0; композит k=5
trail8/TP20 +1.693/−26.48; +risk-off **+1.367/−16.46** (пусто 22.0 %); sharpe20 + оба фильтра +1.102/−13.16; IC
fwd-20д: sharpe20 0.069, mom20 0.067, composite 0.056. **Гейты H3/H4:** `mean ≥ 3.0 %/мес ∧ p5 ≥ −3.0 % ∧ worst
stopped ≥ −3.0 % ∧ maxDD ≥ −10 % ∧ CI LB>0 ∧ placebo` (он же T-20261217-54), cost drag ≤0.30 %/мес, cost×1.5 знак
сохранён. **Модель (H2-класс):** P1 Portfolio-state encoder, P2 Quality head, P3 Action policy, P4 SL/TP/trailing head,
P5 cost-aware правило, P6 портфельная цель `r_port − λ·CVaR − γ·turnover − μ·maxDD`, P7 risk-off/empty gate.
**Волны H0–H4:** H0 данные+судья → H1 скрины → H2 GPU-модель → H3 ансамбль+политика → H4 freeze+test.
**Параметры (ADR-0038 §8 + ADR-0039/0040):** чекпоинт −3 % → defensive (state-based, без календарного кэша);
SL 2–10 % (или ATR), **TP ≥ 2×SL всегда**, trailing только вверх; тайминг ADR-0040 (снимок T+5′, вход ≥T+7′, missed ≤1 %).

**H0 ЗАКРЫТ (2026-12-17, тег `hg-H0-done`, EXP-20261217-004/VER 2/2; канон `reports/hg-h0-20261217.{json,md}`
payload `e18a97db…`): Anchor/constraints/quality/timing — True; план+guards 7′ **+0.584/−6.36**; **Oracle-развилка:**
геометрия-оракул −0.302 (потолок <3 %) vs **hold-оракул +6.8/+4.567** ⇒ информация есть, стопы гасят геометрию;
H1 — абляция геометрии. Фиксы канона: DRIFT_REJECT 3000→30 бп, MDE with-replacement, гэп-филл выхода. test не читался.

**История ревизий 1–2 и EVENT-FOUNDRY** (PLAN-20261217m, EXP-20261217-001/002/003, journal/2026-12-17.md, archive):
E0–E2 FAIL/kill, E3 weak (max SK 0.0738), X5 сохранён; 1m-лейк 300 имён; 40 имён → 692 145 часовых баров / 1589 дн;
mean |1h| 36.5 бп; **round-trip 14.5 бп**; часовой реверс IC −0.035…−0.090 (gross 2.6–4.2 бп против cost 14.6 бп →
признак, не альфа).

**GOAL-3 рев. 2 — H1/G0/G1/G2/G4 закрыты (2026-12-18…19, теги, EXP-20261218-001…005/VER 2/2; каноны
`reports/hg-h1-20261217.{json,md}` (payload `877634bb…`), `reports/hg-g0-20261218.{json,md}` (`010fa78f…`),
`reports/hg-g1-20261218.{json,md}` (`095f1a83…`), `reports/hg-g2-20261218.{json,md}` (`f6b095d1…`),
`reports/hg-goal3-final-20261218.{json,md}` (`48a1421f…`)):** H1 FAIL (дневные скрины не бьют comp);
G0 PASS — часовой судья `judge_rollout_hourly` (решение каждый час, вход 1m ≥ T+7′, SL-first, TP ≥ 2×SL, trailing вверх,
дневной стоп 2 %/−3 %, чекпоинт −3 % → defensive, ≤5 позиций, Σrisk ≤5 %), базы comp **+0.074/−16.17**,
reversal +0.219/−15.76, анкор **0.584/−6.36 anchor_ok True**; **IC_req(3.0)=1.244 (extrap), MDE₈₀(IC)=0.015,
IC_bar = max(MDE₈₀, IC_req/3) = 0.4145**; G1 FAIL — any_screen_pass=False, FDR 0/24, OOF IC всех 24 ∈ [−0.0053,
+0.0114] ≪ IC_bar, S_U (153u) не помогает; G2 FAIL — событийный трек X5 `sf_ds1` any_scenario_pass=False, FDR 0/4,
OOF-IC недостижим (разреженный трек), книги Δmean<0; X5 закрыт. **G4/терминал (T-20261218-59) — «план исчерпан»
§4 D10:** `data/raw/forward/` отсутствует (0 complete-сессий < 60) → экран D_* недостижим; frozen: IC_bar=0.4145,
лучший OOF IC **+0.0114** (разрыв 0.4031), лучшая книга **+0.859/−8.64** — артефакт МС (FDR q=0.480 ∧ IC 0.0009);
база comp +0.074/−16.17; n_test=0/lookahead_ok; живая торговля запрещена (G7/G8). **Чтение (ADR-0042, отменяет
прежний вывод):** кандидата 3 %/мес в GOAL-3 рев. 2 нет (G1 FAIL дн./час, G2 FAIL); это опровергает подход
(безусловное ранжирование, средняя IC, порог 0.4145), а не информацию; новый план — [PLAN-20261219s](research/
PLAN-20261219s-data-first-gpu-nn.md) (D0–D5). Детали — journal/2026-12-18.md, journal/2026-12-19.md, PLAN §4.

**D0/D1 ЗАКРЫТЫ (2026-12-19, EXP-20261219-001/002, VER 2/2; каноны `df-d0-20261219`
payload `b8a3962e…`, `df-d1-20261219` payload `813e073a…`):** диагностика (идио 52.48 %, power 0.16 R/сделку ⇒
40.54× к comp; judge-oracle H8 +1.227; див. пред-экз `DV_-5..-1` H8 −60.6 бп, 7/7) ⇒ **IC ≠ top-k EV**, метрики
D3 — top-k EV/precision@k/hit; 6 событийно-условных гипотез → **FDR 0/6 → отбор fallback H-div-pre + H-shock**
(диагностические зоны, не альфа). Детали — journal/2026-12-19.md.

**D2 ЗАКРЫТ (2026-12-19→20, EXP-20261219-003, VER-20261219-003 2/2 A1+A2 PASS; канон
`reports/df-d2-20261219.{json,md}` payload `6429437e…`, канон==RERUN ×2; `tests/test_d2_*` 24; pytest 2179
passed/1 skip): immutable датасет 153u — **1 197 785 валидных час. баров / 20087 слотов / 1589 дн
(≤2025-04-23, `test` не читался)**; features.raw f16 37 PIT-признаков / targets f32 9 (ret_net_h{1,4,8,24},
tp_before_sl_24, barrier_outcome_24, meta_ok, is_top5_h8, rank_pct_h8); сплит по дням train 85.02 % /
val 14.98 % (n_test=0); кэш `data/processed/datasets/df-d2-20261219/` (features.raw `b9187185f2ad…`).
Пер-фич PIT-safe кэпы (raw 1m-озеро 7 имён искажено, vwap_dev до 5.2e7 бп) — clip 94 283 obs (7.87 %, только
кэш); сектора 40/153 (obs 57.8 %), опционы 4/153 → вне датасета (флаг `opts_cov`); **манифест без самозаписи
(фикс по A1)**, тензоры не менялись. Инварианты True (n_test=0, lookahead_ok, panel ≤ VAL_END, val ≤15 %,
детерминизм). Топ-риск D3 (A2): div-announcement lookahead `days_to_div` (кавеат в манифесте).
**Переход D2 → D3** (T-20261219-64, пре-рег до кода): GPU обязателен, L1–L5, purged CV 8 блоков
purge 8/embargo 24, метрики top-k EV/precision@k/hit, ≤12 GPU-ч.

**D3 ЗАКРЫТ (2026-12-19→20, EXP-20261219-004, VER-20261219-004 2/2 A1+A2 PASS; канон
`reports/df-d3-20261219.{json,md}` payload `43b3efaa…`, канон==RERUN ×2; `tests/test_d3_*` 31; pytest 2210
passed/1 skip): лестница L1 ridge → L2 GBDT-rank → L3 MLP → L4 TCN → L5 TCN+cross-attn на immutable
df-d2-20261219, одни purged-фолды (8 блоков, purge 8/embargo 24 own-bar, fold 0 warm-up), NN на GPU (RTX
5060 Ti, bf16, 5 сидов, early stop/ECE≤0.05 только на val):** OOF-книги судьи (delay7 k=5 plan+guards):
L1 +0.076/−17.82 (IC 0.0016), L2 −0.345/−32.65 (IC **0.0668**, top-kEV **22.4**),
**L3 +0.340/−8.34** (IC 0.0166 — лучшая книга), L4 +0.071/−19.44 (IC 0.0184), L5 −0.289/−25.44
(IC **−0.0092** — cross-attn edge не извлёк, зафиксирован честно). QA 5/5 PASS (n_test=0,
lookahead_ok, missed≤1 %, cost≤0.30 %/мес). **Парсимония → удержан L3; правило кандидата (max OOF IC среди
QA-passing) → L2** — корректная двоякость двух независимых правил (A2); **D4 строит
политику на ОБОИХ L2+L3 (T-20261219-65)**. Диагностика: placebo L2 −0.036 «не хуже» книги −0.345;
latency 300 имён L3 p50 0.46 мс / L5 3.1 мс (≪ ADR-0040); ECE L5 0.0004 ≤ 0.05; GPU 2.31 ч ×3 ≈ 6.9 ≤ 12 ✓.
`test` не читался (n_test=0); frozen не тронуты. **Переход D3 → D4** (T-20261219-65). Детали — journal/2026-12-20.

**Git и инварианты:** WIP ≤60 мин; конец волны = pytest exit 0 + commit + tag `hg-G<n>-done` + push
`wip/lp-net --tags` + STATE/NEXT/journal/TRIALS (пре-рег до прогона) + EXP/MDL/VER (reduced 2/2). test не
читался/не сжигался; frozen read-only; цель/риск/сплит 70/15/15/геометрия не менялись; живая торговля запрещена (G7/G8).

## 1. Цель и рамки (кратко)

- Фьючерсы MOEX FORTS через Т-Инвестиции, тариф «Трейдер»; в HOURGLASS — акции MOEX TQBR (шорт/плечо доступны),
  фьючерсы/индекс/опционы — как рыночные признаки.
- **Цель: 3.0 % в месяц** (ревизия 3, ADR-0038/0039/0040). Портфель: ≤5 позиций, ≤1 на кластер; риск на позицию
  f_i ∈ [0.25 %, 1.5 %], сумма рисков ≤5 %, вал. экспозиция ≤100 % без плеча, усреднение вниз запрещено; сайзинг и
  геометрия — выход модели/аллокатора. Предохранители: чекпоинт −3 % (месяц / просадка от макс. капитала за 21 торг.
  день) → defensive с выходом по состоянию рынка; дневной стоп 2 %; пустой портфель — штатное состояние.
  Текучесть: жёстких лимитов нет — экономический порог + гистерезис + γ·turnover; отчётный guardrail
  cost drag ≤0.30 %/мес, сделок ≤10/мес (≤30 report). Тайминг: снимок T+5 мин, вход ≥T+7 мин (базово), инференс
  p50≤10/p95≤30/hard 60 с fail-closed, стресс +15/+60 мин. Торгуем только акции MOEX TQBR (шорт доступен, без плеча);
  фьючерсы/индекс/опционы — только информация. Калиброванная `P(TP раньше SL) >= 0.70` — цель tier-2.
- Каждая сделка: SL по рынку + TP; **TP ≥ 2×SL всегда** (на входе и при пересмотрах; инвариант `TP − price ≥ 2×(price − SL)`,
  шорт зеркально; trailing только вверх при сохранении инварианта, иначе TP поднимается/сделка закрывается).
- Сплит: train / validation / test; **validation <= 15%**, **test <= 15%**; по умолчанию 70/15/15; test — последний непрерывный отрезок, используется один раз; после успеха артефакт запускается без дообучения.
- Ансамбль нейросетей + GBDT-бейзлайны + мета-модель + калибровка + conformal-отказ.

## 2. Блокеры и ограничения (актуальные)

- **Информационный блокер (главный, с 2026-12-02; подтверждён кумулятивно):** устойчивого кандидата не дал ни
  один набор признаков/модель/протокол — E1 GBDT и G4/v1b, P5–P8 D1–D4, W2 TCN на F4, W1 S/K/B/V, I5, W_*,
  goal-path 4 волны, **E1 8 каналов**, **E2 panel-pretrain 361k + M2** → «стена в информации фич, не в
  форм-факторе» (oracle T0.3 0.9324); **формулировка «стена информации» отменена (ADR-0042):** итог формулируется как
  «подход/гипотеза X не извлёк edge на данных Y» (числа). **2026-12-18 — H1 (дневные скрины rev3):** не бьют базу `comp`
  (kill-ворота; hold-оракул +4.567 реализуемо не восстанавливается — отсутствует навык отбора).
  **2026-12-18 — G1 (часовые скрины rev3, T-20261218-56):** **any_screen_pass=False, FDR 0/24, OOF IC всех
  24 тестов ∈ [−0.0053, +0.0114] при IC_bar=0.4145; S_U (153 имени) не помогает (cost>0.30)** — часовой
  кросс-секционный навык отсутствует вне зависимости от признаков/универсума; «+0.785» S_H1|H8 — артефакт МС.
  **Частота (ревизия 2 плана, 2026-12-18):** канон-судья H0/H1 — дневной (`judge_rollout`), ревизия 3 требует
  часовое управление ⇒ часовой судья `judge_rollout_hourly` построен в G0.
  **2026-12-18 — G2 (событийный трек X5 в часовом судье, T-20261218-57):** **any_scenario_pass=False,
  FDR 0/4, OOF-IC не определён** (разреженный трек: ≤6 конечных ячеек/слот — гейт IC ≥ IC_bar провален по
  построению); все 4 сценария Δmean<0 к базе comp ⇒ событийный канал тоже без навыка («стена в информации»,
  3-е подтверждение после H1/G1); X5 закрыт (§4 D6 → G4).
  **2026-12-19 — G4/терминал (T-20261218-59):** `data/raw/forward/` отсутствует (0 complete-сессий < 60;
  сбор ADR-0022 требует ≥60 торговых дней) → **§4 D10 «план исчерпан»** — GOAL-3 ревизии 2 закрыт:
  **лучший OOF IC +0.0114 ≪ IC_bar 0.4145; лучшая книга +0.859/−8.64 — артефакт МС (FDR q=0.480 ∧ IC 0.0009)**;
  кандидата 3 %/мес в доступной информации нет; единственный неразведанный источник — forward-микроструктура
  ADR-0022 (≥60 торговых дней реального сбора); новый план — [PLAN-20261219s](research/PLAN-20261219s-data-first-gpu-nn.md) (ADR-0042).
  **2026-12-19 — D0 (диагностика, T-20261219-61, без гейта):** единственная устойчивая условная структура —
  **див. пред-экз окно `DV_-5..-1` H8 −60.6 бп net, n 15 890, 7/7**; навык не утверждается (механизм проверит D1);
  потолки (lookahead-инт.): judge-oracle H8 +1.227 / H24 +1.500; средняя IC не инвариантна к top-k EV (D0-D) ⇒
  метрики D3 — top-k EV/precision@k/hit.
  **2026-12-20 — D3 (лестница L1–L5 на GPU, T-20261219-64, payload `43b3efaa…`):** лучшая книга L3
  +0.340/−8.34 (~1/9 цели), лучший OOF IC L2 **0.0668 ≪ 0.4145**, кандидат L2 по книге хуже placebo
  (−0.345 vs −0.036) — edge не извлекла ни одна ступень, включая GPU-NN (L5 cross-attn IC −0.0092);
  информационный блокер подтверждён и для NN-формфактора.
  MED/LOW-трекеры прошлых циклов — [архив §4](archive/STATE-history-2026-12.md).
- **Сайзинг/предохранители (ADR-0038 §8 + ADR-0039 + ADR-0040):** риск на позицию f_i ∈ [0.25 %, 1.5 %], сумма рисков
  ≤5 %, вал. экспозиция ≤100 % без плеча; чекпоинт −3 % → defensive (state-based release), дневной стоп 2 %, ≤5 позиций,
  ≤1 на кластер; дефолт ≤10 новых сделок/мес (n≤30 — report); жёсткие лимиты текучести сняты (экономический порог +
  гистерезис + γ·turnover; guardrail cost drag ≤0.30 %/мес, trades ≤10/мес); тайминг ADR-0040. Владелец делегировал
  выбор параметров. Для frozen-продукта X5 (13 сделок/мес) конфликт с S7 остаётся.
- **`test` не сожжён и не читался**; сжигается один раз на G5 (freeze + один `test`) по правилу ADR-0036/0037;
  EVENT-FOUNDRY E4/E5 не финансируются.
- **Живая торговля запрещена** до G7 + G8.
- **Live-предпосылки (отложены, research не блокируют):** пополнение до 250 000 ₽ — параметр планирования, не
  требование; full-access trade-токен, маржинальная торговля, sandbox-счёт и проверка стоп-заявок 1 контрактом —
  после PASS test; read-only токена достаточно для данных.
- **Хвосты харденинга (не блокируют, при следующем касании кода):** гео-null привести к T-условному `(1∓x)/2`
  (`intraday_confirm.py:373-440`, `cross_rank.py:84-87`), coverage-гейт as-of-D, ликвидно-зависимый slippage,
  гранулярная калибровка XGB — детали в [архиве §4](archive/STATE-history-2026-12.md).

## 3. Следующие шаги

**Действующий план — [PLAN-20261219s «DATA-FIRST → GPU-NN»](research/PLAN-20261219s-data-first-gpu-nn.md)** (ADR-0042; пре-рег T-20261219-61…66; ветка `wip/lp-net`):

0. **Шаг 0 (≤0.25 д):** закоммитить незакоммиченный терминал G4 + tag `hg-goal3-final` + push `--tags`; гарды
   `tests/test_plan_feasibility.py`, `tests/test_docs_budget.py` — зелёные. **ВЫПОЛНЕН (коммит `7bfbeba`, тег.)**
1. **D0 диагностика данных (≤2 д):** декомпозиция дисперсии (рынок/сектор/имя/время), power/потолки 3 %/мес,
   event-study по бакетам (|ret|, volume-z, время/аукцион, гэп, вола, ликвидность, события, режим) → net EV
   после 14.5 бп; чувствительность метрик (средняя IC≈0 vs top-k EV) → `reports/df-d0-*`.
   **ВЫПОЛНЕН (2026-12-19, §0): переход D0 → D1.**
2. **D1 гипотезы с механизмом (≤1 д):** 5–8 событийно-условных гипотез, судья `judge_rollout_hourly`,
   отбор 2–3 (net EV/сделку, n, CI, стабильность по годам, FDR; fallback — 2 с наибольшим point EV).
   **ВЫПОЛНЕН (2026-12-19, §0): 6 гипотез, FDR 0/6, отбор fallback → H-div-pre + H-shock; переход D1 → D2.**
3. **D2 признаки/таргеты (≤1.5 д):** 1m-микроструктура 300 имён (hard-cut ≤2025-04-23), residual-доходности,
   события/календарь/опционы; таргеты net return / P(TP раньше SL) / мета-разметка / top-k ранг; тензор-кэш + QA.
   **ВЫПОЛНЕН (2026-12-19→20, §0): immutable датасет 153u, payload `6429437e…`, VER 2/2 PASS; переход D2 → D3.**
   Детали — `reports/df-d2-20261219.{json,md}`, EXP-20261219-003.
4. **D3 модели на GPU (≤3 д, ≤12 GPU-ч, обязательно) — ВЫПОЛНЕН (2026-12-19→20, §0, payload `43b3efaa…`,
   VER 2/2 PASS; pytest 2210):** лестница L1 ridge → L2 GBDT → L3 low-cap MLP →
   L4 TCN → L5 TCN+cross-attention на одних purged-фолдах (8 блоков, purge 8/embargo 24 own-bar); правило
   парсимонии и правило выбора кандидата — до прогона (**зафиксированы в пре-реге T-20261219-64**); ансамбль
   5 сидов, калибровка на val (ECE ≤ 0.05), abstention, OOF → судья; топ-k EV/precision@k/hit + книга
   (средний IC — диагностика); `run.json`. GPU подтверждён (RTX 5060 Ti 16 ГБ, sm 12.0, bf16). Детали —
   `reports/df-d3-20261219.{json,md}`, EXP-20261219-004.
5. **D4 кандидат (≤1.5 д, ≤8 GPU-ч) — СЕЙЧАС:** политика/сайзинг/risk-off/геометрия/тайминг ADR-0038/0039/0040
   на ОБОИХ L2+L3 (двоякость правил, пре-рег T-20261219-65); latency
   300 имён; стресс +15′/+60′; OOF train+val книга по T-20261217-54.
6. **D5 freeze + один `test` (≤1 д, ≤2 GPU-ч):** fit train+val, model card, один прогон test; PASS → deploy (G7/G8);
   FAIL → test сожжён, честный отчёт. **Единственный числовой порог — T-20261217-54**; промежуточных порогов и
   терминала «план исчерпан» нет; `data/raw/forward` не используется; `test` не читать до D5; ≤10 д, ≤26 GPU-ч.

**Закрыто (история):** GOAL-3 рев. 2 — H0 PASS, H1 FAIL, G0 PASS, G1 FAIL (OOF IC ≤ +0.0114), G2 FAIL, G4 → D10
(`reports/hg-goal3-final-20261218.{json,md}`: лучший OOF IC +0.0114, лучшая книга +0.859/−8.64 — артефакт МС, база
comp +0.074/−16.17, анкор +0.584/−6.36; `test` не читался); EVENT-FOUNDRY закрыт (E3 weak, max SK 0.0738; X5 закрыт
в G2). Параметры ADR-0038 §8 + ADR-0039/0040 — в силе.

Закрытые пункты прошлых циклов («10 действий», §5а «lift-1.6», §8 PLAN-20261205, PLAN-20261207 goal-path) —
[архив](archive/STATE-history-2026-12.md); дневник — [journal/](journal/).

## 4. Принятые решения (индекс ADR)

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
- [ADR-0016](decisions/ADR-0016-f2-e1-features-scope.md) — **E1:** F2/v1 daily-first feature set, протокол обучения (WFCV ≥6, ECE≤0.05, порог на val ≤4%, EV>0); G4/intraday — F2/v1b (**принято**).
- [ADR-0017](decisions/ADR-0017-edge-screen-gate-and-kpi-tiers.md) — **edge-first:** IC/EV-экран перед обучением; судья `--protocol threshold`, EV на `c_R_cash`, edge-гейт в lift (lift ≥1.20, n≥300, perm p≤0.05); приёмка v2 не вводилась (**принято**).
- [ADR-0018](decisions/ADR-0018-commission-base-margin.md) — **база комиссии = ГО** (0.040 %), слиппедж — отдельная калибровка (**принято**).
- [ADR-0019](decisions/ADR-0019-liquidity-filter-nonstationarity.md) — абс. PIT-пороги A3 (50 млн ₽/500/Amihud-q75) в F3 **не применять** (нестабильность 16.97 п.п.), L-блок — ablative (**принято**).
- [ADR-0020](decisions/ADR-0020-label-geometry-refreeze.md) — **геометрия `k_sl=1.00, k_tp=1.65, H=30`**: база 0.379, timeout 0.013, lift **1.85x**, `b_net=1.585`, `EV@0.70=+0.806R` (**принято**).
- [ADR-0021](decisions/ADR-0021-short-side-and-cross-section.md) — **short-метки + объединённый пул + кросс-секционный ранг** (пул ×2, market-neutral) (**принято**).
- [ADR-0022](decisions/ADR-0022-forward-microstructure-collection.md) — **forward-сбор стакана/ленты** (18:45–18:58 MSK, depth 10/20/50, retention 180 дн) — единственный не дозакачиваемый источник (**принято**).
- [ADR-0023](decisions/ADR-0023-no-wait-and-judge-cluster-fix.md) — **«no-wait»**: research НЕ гейтируется forward-данными; судья v2 исправлен (`--cluster-map`/`--cluster-calendar`, `cluster_warning`); порог/частота/риск не меняются (**принято**).
- [ADR-0024](decisions/ADR-0024-no-idle.md) — **«no-idle»**: никогда не завершаться «только на новых данных» (FAIL); при исчерпании источника — другие данные/инструменты, W3 — фон (**принято**).
- [ADR-0025](decisions/ADR-0025-two-tier-acceptance.md) — **two-tier**: tier-1 `EV_net ≥ +0.10R` + CI кр. 0 + DD p5 ≥ −3 % + n≥100; tier-2 без изменений (hit ≥0.70, LB ≥0.60, test ≥100); кап частоты снят для tier-1 (**принято**).
- [ADR-0026](decisions/ADR-0026-conditional-geometry-fold-and-capacity.md) — **W3 fold** (FAIL by construction, p=0.421 < p*; N_min 91.8 ≫ N_max 29.0); слоты 3→6/8 — необходимо, не достаточно; tier-2 кап без изменений (**предложено**).
- [ADR-0029](decisions/ADR-0029-lp-net-intraday-1m.md) — **LP-Net:** смена объекта поиска — внутридневной
  ликвидность-провайдинг на 1m, снятие NN-гейта.
- [ADR-0030](decisions/ADR-0030-plan-v2-event-first.md) — **план v2 «EV-FIRST»:** событийный контур несущий,
  отзыв чисел плана g, полная автономия исполнения.
- [ADR-0031](decisions/ADR-0031-e2-event-contour-insufficient.md) — **E2 LP-Event-Net:** событийный контур
  insufficient (kill, числа).
- [ADR-0032](decisions/ADR-0032-forced-flow-mechanism-portfolio.md) — **«FORCED-FLOW»:** портфель механизмов
  принудительного потока + структурные головы.
- [ADR-0033](decisions/ADR-0033-signal-forge-ranking-object.md) — **«SIGNAL-FORGE»:** объект обучения —
  ранжирование, гейт — книга, а не пер-событийная LB.
- [ADR-0034](decisions/ADR-0034-event-foundry-panel-pretrain-power-gate.md) — **«EVENT-FOUNDRY»:** предобучение
  на панели/M2, гейт навыка по частичному rank-IC (мощность), `test` отложен до финального артефакта
  (**принято**).
- [ADR-0035](decisions/ADR-0035-context-budget-state-archive.md) — **бюджет контекста:** `STATE.md` — только
  актуальный срез, история в journal/archive, `opencode.jsonc` грузит лишь `STATE.md`, гард-тест (**принято**).
- [ADR-0036](decisions/ADR-0036-hourglass-hourly-big-move-selection.md) — **«HOURGLASS»:** часовой кросс-секционный
  отбор крупных движений акций MOEX (14.5 бп round-trip, reversal IC −0.035…−0.090, base p_tp 5.2 % при 2:1),
  EV_R-цель `7.285/n`, G-FREQ-фронтьер n≤10/30 (**принято 2026-12-17**).
- [ADR-0042](decisions/ADR-0042-data-first-gpu-nn-ban-derived-gates.md) — **«DATA-FIRST → GPU-NN»:** запрет
  производных порогов и терминала «план исчерпан», GPU-обучение обязательно (D3), метрики в решательном
  пространстве, `data/raw/forward` не используется (**принято 2026-12-19**).
- **Решение владельца (2026-12-06, kvo2006) — scope verification research-цикла:** reduced-scope verification **2/2 (A1+A2)** для research/FAIL-артефактов до первого кандидата (W1/W2/W3 and onward; W4–W6); полная 3×2 — только при кандидате и перед merge в `main`. Вердикты W2/W3 (закрыты парой A1+A2) остаются в силе; волны 2–6 для них не добиваются (RULES §10.5 — явное решение владельца; записи: TRIALS «Решение владельца», VER-20261206-001/002, journal 2026-12-06).

## 5. Проверенные факты (среда, счёт, тарифы)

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
| **Цель (определение, уточнено владельцем 2026-12-07)** | **9 %/квартал — ДО налогов и ДО платы за тариф** (net после комиссий/сборов/слиппеджа) ⇒ закон `F·EV ≥ 7.5` остаётся. Отчётность после цели: плата 390 ₽/мес = 0.47 %/кв, НДФЛ 13 % ≈ 1.34 %/кв ⇒ при выполнении цели остаётся **7.19 %/кв**; для 9 % «после всего» нужен `F·EV ≥ 9.07`. Годовой НДФЛ одним списанием 13 376 ₽ = **5.35 % эквити** ⇒ резерв 0.39 %/мес, иначе нарушается −3 %/мес |
| **Комиссия по акциям (история 771 операции — провенанс «эры Инвестора»)** | медиана **0.3000 %** (n=265, p10 0.2996 / p90 0.3004, notional 590 968 ₽). **В расчётах НЕ используется: тариф «Трейдер» окончательный — 0.05 %/сторона (биржа включена)**; после переключения S0 сверяет факт |
| **Комиссия по фьючерсам (история — провенанс)** | медиана **0.1000 %** (n=22, p10=p90=0.1000 %, |payment| 416 192 ₽) — также «эра Инвестора»; после переключения ожидается 0.040/0.030/0.025 % по тарифу ⇒ ADR-0018 сверяется по первым операциям |
| **Заём бумаг (ФАКТ)** | `MARGIN_FEE` = **2 × 40 ₽ за 3 года** (26–27.05.2026 при шорт-нотионале ~7,4 тыс. ₽) ⇒ покрытые шорты бесплатны, плата возникает при недостатке обеспечения (40 ₽/день = 0.40R на ногу за 10 дней) |
| Статус инвестора | **неквалифицированный, ТЕСТЫ Т-Инвестиций ПРОЙДЕНЫ (2026-12-07)** ⇒ доступны шорт/плечо/производные ⇒ продукт по акциям **двусторонний** (long top / short bottom). Проверено `InstrumentsService/Shares`: ликвидных доступных **80**, шортуемых **73**, qual-only среди них **0**. Экономика: K=15 на сторону, gross 1.11× капитала, fill 63/мес, `c_R` 0.031 ⇒ gross EV ≥ 0.150R (stress с займом +0.09R ≥ 0.240R); стоимость займа бумаг — S0 меряет по операциям | решение владельца 2026-12-07; `scripts/probe_short_universe.py` |
| Биржевой сбор / обслуживание | отдельных операций `BUYSELLFEE` и платы 390 ₽/мес в истории **нет** — сбор не списывается отдельной строкой (частично закрывает Q5); плата требует подтверждения выпиской | там же |
| Обслуживание «Трейдер» | 0 или 390 ₽/мес (0 при отсутствии сделок) | help.tbank.ru |
| T-Invest лимиты | котировки 300/мин, ордера 100/мин, стоп-ордера 50/мин | investAPI/limits |
| История T-Invest | архив минутных свечей по 1 году за запрос | investAPI/head-marketdata |
| Sandbox | стоп-заявок в `SandboxService` нет | investAPI/sandbox |
| ISS TLS | с CA-bundle HTTPS 200 (без bundle — ошибка цепочки) | verified probe |
| ISS история | минутные свечи с 2019 на проверенных контрактах, пагинация `start` | ISS candles/history |
| Si-12.26 | цена 82 525 ₽, ГО 12 631,31 ₽, шаг 1 ₽, сбор 3,81 ₽/контракт | ISS securities |
| Frozen labels V2 | `RUN-20261201-112000-b4cbe99`, 1.5/3.0/H7 (ADR-0015), 23 890 меток, test 3 898/362 (2025-10-03…2026-11-11); split в run.json | `data/processed/labels_v2/.../run.json` |

## 6. Ссылки

- [План](PROJECT_PLAN.md)
- [Правила](RULES.md)
- [Индекс документации](README.md)
- [Шаблоны](templates/)
- [Журнал](journal/)
- [Архив истории STATE](archive/STATE-history-2026-12.md)
- [Архив документации](archive/)

## История

- История обновлений STATE и закрытые циклы: [archive/STATE-history-2026-12.md](archive/STATE-history-2026-12.md).
- Дневник по датам: [journal/](journal/README.md).
- Ссылки на архив из этого файла заменяют прежние разделы «Что уже сделано», «Следующие 10 действий», §5а, §8.
