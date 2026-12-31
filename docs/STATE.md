# STATE — текущее состояние проекта

Обновляется **после каждой задачи**. Это первое, что читает оркестратор в новой сессии.

**Бюджет контекста (ADR-0035).** Здесь только **актуальный срез**: ≤ 400 строк / ≤ 30 КБ.
История обновлений, закрытые чек-листы и прошлые циклы — `docs/journal/` и
[archive/STATE-history-2026-12.md](archive/STATE-history-2026-12.md) (в сессию **не** грузится).
Новое вытесняет устаревшее в архив. Гард: `tests/test_docs_budget.py`.

> **НЕ ОСТАНАВЛИВАТЬСЯ (ADR-0066):** пока план не выполнен — работа идёт до конца; терминал — только честный FAIL/успех с числом.
> **СЛЕДУЮЩИЙ ШАГ: L13** (новый рычаг — feature-representation reset; L9 — опция владельца) — план [PLAN-20261230 «SIGNAL-RESET»](research/PLAN-20261230-signal-reset.md) рев. 3: цепочка N0–N5, L5, L3, L7, L11, L12 ✓ (FAIL/сняты числами, ADR-0073…0083, детали §0/§3/§4) → **L13** → повтор N5 → N6. `test` не читался (n_test=0).

## 0. Сейчас — 2026-12-31, обновление-111: **N5 книга FAIL (ADR-0077) · L5 не подтверждён (ADR-0078) · L3-дневной FAIL (ADR-0079) · L9-ADR готов (ADR-0080) · L7 стек FAIL (ADR-0081) · L11 уверенность FAIL (ADR-0082) · L12 тайминг FAIL (ADR-0083) · СЛЕДУЮЩИЙ ШАГ L13**: канон N5 (`g8-n5-book-20261231.*`) на GBDT `trend_ret_8` (судья v6 k4/H24/dec .65/floor −2%/guards, контроль N1 PASS): mean **0.927 %/мес** (p5 −3.23, worst −4.56, maxDD −20.76, n 1350, T 4.276, cost 0.63, r_w **36.41 бп**; by-year 6/7 ≥100 сд.); placebo z 5.06/4.82 · DSR-PSR 0.278<0.5 · PBO 0.125 · FDR 3/46; mean/p5/worst/maxDD ✗, CI LB/T/cost/OOF-5 ✓ → **CANDIDATE=НЕТ**; **L5** (`g8-l5-geometry-20261231.*`): 13 конфигов — ни один не лучше k4 (лучший ksl1.5 0.675/33.45; maxDD ≤ −16 ⇒ потолок mean ≈1.0–1.1 ≪3.0); **L3** (`g9-l3-20261231.*`, payload `cad33e87…`, 20 дневных фич): mean **−0.295**/r_w **4.66 бп** → FAIL (дневн. ~8× слабее часового); **L7** (`g8-l7-stack-20261231.*`, 4 frozen OOF-скора — g5trend/g6_1m/g7a_xs/retnet24, маска 1 129 180): ens_rank **0.494**/26.84, ridge **0.034**/15.41, xgb **0.177**/20.43 — ни один не бьёт базу (**IC — узкое место**); CANDIDATE=НЕТ; **L9-ADR** ([ADR-0080](decisions/ADR-0080-l9-forts-economics.md): FORTS, комиссия ~2 бп RT vs 14.5, потолок ≈1.8–2.0 <3.0; зона владельца); **L11** (`g8-l11-confidence-20261231.*`) и **L12** (`g8-l12-timing-20261231.*`) — FAIL ([ADR-0082](decisions/ADR-0082-l11-confidence-fail-go-l12.md)/[ADR-0083](decisions/ADR-0083-l12-timing-fail-go-l13.md)): |G|-гейт θ train-fold1..6 (PIT) q60/q70/q80 mean **0.586/0.400/0.655** (r_w 35.79/29.76/**42.71**) — все < 0.927; delay_min {15,60} (ep×F) **−0.199/0.323** vs 0.927 — поздние входы строго хуже (эдж в раннем T+7′); оба parity Δ=0, ver 2/2 PASS; IC — узкое место (4-е подтверждение); NEXT=L13 (feature-representation reset); N6/test отложены (ADR-0044); ver 2/2: N4a/N4b/L5/L3/L7/L11/L12. `test` не читался (n_test=0).

**G0–G4 — история, n_test=0.** `test` не читался (n_test=0, ADR-0044); живая торговля запрещена (G7/G8).

- **frozen `g5-20261230` (payload `c0669c94…`):** dividend-adjusted, маска G3, 153u∩short73; **1 197 705 obs** (train 926 715/val 270 990, n_test=0); **51 фича/13 таргетов** adj; purged WFCV-8, canon==RERUN.
- **Инварианты ретро (детали — архив/journal/ADR):** Шаг A (`4f7fc5ec…`, ADR-0071): gbdt70 raw 1.476 → adj **−0.596 %/мес** (r_w 48.45→−3.69); оракул 11.974→adj 9.91; **87.8 % P&L сырой книги = 71 сделка через ex-день** ⇒ дивиденд-артефакт; ADR-0067: риск-кап `0.015` не в ед. нач. капитала ⇒ фикс `risk_cap_nav=True`; ADR-0068 (владелец): только доступные данные — панель ≤2025-04-23 (153 им.) ∩ T-Invest (80/73), заповедный test 2025-10-01…2026-12-07 не материализуется (чтение раз на G8); G1 (`dd97e1ed…`): U 79/73 (freeze `4b1f80db…`); G2 (`cfbb09a3…`): корп. действия 10, relist 24; G3 ✓ (`8841c4ce…`, ADR-0069): канон-маска — shortable gbdt70 **1.476** (r_w 48.45), оракул 11.974; G4 ✗ (ADR-0070): **n_pass=0**; G5 ✗ / G5-target ✗ (ADR-0072): лучший r_w **48.92 < 50** (`trend_ret_8:xgb_md6_lr03_n800`), cvext `5f599d94…`; отчёты `g5-*`.

**Предыдущие (история, закрыты):** [PLAN-20261218p «GOAL-3»](research/PLAN-20261218p-goal3.md) (ADR-0041) и
[PLAN-20261217n «HOURGLASS-PORTFOLIO»](research/PLAN-20261217n-portfolio-hourglass.md)
(ADR-0036…0040; теги `hg-*`) — итоги ниже в этом §0.

**Гейт T-20261217-54 (единственный числовой порог):** `mean ≥ 3.0 %/мес ∧ p5 ≥ −3.0 ∧ worst ≥ −3.0 ∧ maxDD ≥ −10 ∧
CI LB>0 ∧ placebo`. Объект — портфель, управляемый по часам (режимы invested/defensive/cash); параметры
ADR-0038 §8 + ADR-0039/0040 (чекпоинт −3 % → defensive; **TP ≥ 2×SL всегда**; тайминг T+5′/T+7′, missed ≤1 %).

**История (закрыто; journal/2026-12-17…19, [архив](archive/STATE-history-2026-12.md)):** EVENT-FOUNDRY (E0–E2 FAIL, E3 weak), H0-20261217 (+0.584/−6.36), GOAL-3 рев.2 (OOF IC ≤ +0.0114, FDR 0/24) → терминал отменён ADR-0042; далее — [PLAN-20261219s](research/PLAN-20261219s-data-first-gpu-nn.md).

**DATA-FIRST (PLAN-20261219s, закрыт 2026-12-20):** D0/D1 ⇒ IC ≠ top-k EV; D2 immutable 153u (1 197 785 бар/20 087 слотов ≤2025-04-23, 37 фич/9 таргетов); D3 лестница → **L3 +0.340/−8.34** (GPU 6.9 ч); D4 cost-aware — ни одна книга не прошла T-20261217-54; `test` цел (ADR-0044).

**Git и инварианты:** конец волны = pytest exit 0 + commit + tag + push `wip/lp-net --tags` +
STATE/NEXT/journal/TRIALS (пре-рег до прогона) + EXP/MDL/VER (reduced 2/2). test не читался; сплит/геометрия
не менялись; живая торговля запрещена.

## 1. Цель и рамки (кратко)

- **Цель: 3.0 % в месяц** (T-20261217-54, ADR-0038/0039/0040). Объект — акции MOEX TQBR (шорт доступен, без плеча);
  фьючерсы/индекс/опционы — только информация. Сайзинг/предохранители/текучесть/тайминг — ADR-0038 §8 + ADR-0039/0040
  (f_i, Σrisk ≤ 5 %, ≤5 позиций, ≤1 на кластер; чекпоинт −3 % → defensive; дневной стоп 2 %; cost drag ≤0.30 %/мес,
  сделок ≤10/мес (≤30 report); снимок T+5′/вход ≥T+7′/инференс p50≤10/p95≤30/hard 60 с fail-closed, стресс +15/+60′).
  Калиброванная `P(TP раньше SL) >= 0.70` — цель tier-2.
- Каждая сделка: SL по рынку + TP; **TP ≥ 2×SL всегда** (на входе и при пересмотрах; инвариант `TP − price ≥ 2×(price − SL)`,
  шорт зеркально; trailing только вверх при сохранении инварианта, иначе TP поднимается/сделка закрывается).
- Сплит: 70/15/15 по умолчанию; **validation <= 15%**, **test <= 15%**; test — последний непрерывный отрезок, один раз; после успеха артефакт запускается без дообучения.
- Ансамбль нейросетей + GBDT-бейзлайны + мета-модель + калибровка + conformal.

## 2. Блокеры и ограничения (актуальные)

- **Блокер «информация» (с 2026-12-02, кумулятивно; «стена» отменена — ADR-0042; вердикт = «X не извлёк edge на Y» с числами):** кандидата не дал ни один набор/модель/протокол (E1/E2/W*/I5/D0–D4/H2/B7; детали — §0/§3, архив, journal). Устойчивые факты: див. пред-экз `DV_-5..-1` H8 **−60.6 бп net** (n 15 890, 7/7); метрики = top-k EV/precision@k/hit; потолок канон-harness **+1.78 %/мес даже для оракула** (HH-P0, edge +37 бп/сделку); H2-перепрогон EV 16.1/17.4/2.2 бп — кандидата нет, остаток ≠ 0 (placebo p 0.09, FDR 2/3); B7 (M0a+M0b) EVg 15.2±6.22, mean ≈ 0 %/мес при cost 1.02 %, PBO(CSCV)=1.0. Неразведанные: forward (снято ADR-0068), hourly E6/M6.
- **Сайзинг/предохранители (ADR-0038 §8 + ADR-0039 + ADR-0040):** f_i ∈ [0.25 %, 1.5 %], Σrisk ≤ 5 %, gross ≤ 100 %
  без плеча; чекпоинт −3 % → defensive (state-based release), дневной стоп 2 %, ≤5 позиций, ≤1 на кластер; дефолт
  ≤10 новых сделок/мес. Тайминг ADR-0040. Владелец делегировал выбор параметров. Для frozen-продукта X5 (13 сделок/мес)
  конфликт с S7 остаётся.
- **`test` не сожжён и не читался**; читается ровно один раз на **G7** (заповедник 2025-10-01…2026-12-07, ADR-0044);
- **Живая торговля запрещена** до G7 + G8.
- **Live-предпосылки (отложены, research не блокируют):** пополнение до 250 000 ₽ — параметр планирования, не
  требование; full-access trade-токен, маржинальная торговля, sandbox-счёт и проверка стоп-заявок 1 контрактом —
  после PASS test; read-only токена достаточно для данных.
- **Хвосты харденинга (не блокируют):** **кросс-сессионный детерминизм NN** (B6: refit M0b 7.8±10.45 vs канон 25.0 — kernel-float дрейф, pearson 0.717; Δ к прошлым числам valid only same-day — `reports/bm-b6-20261223-drift-note.md`), гео-null → T-условный `(1∓x)/2` (`intraday_confirm.py:373-440`), coverage-гейт as-of-D, ликвидно-зависимый slippage, гранулярная калибровка XGB — детали в [архиве §4](archive/STATE-history-2026-12.md).

## 3. Следующие шаги

**АКТИВНЫЙ ПЛАН — [PLAN-20261230 «SIGNAL-RESET»](research/PLAN-20261230-signal-reset.md) рев. 3** (мягкий формат, [промпт](research/PROMPT-20261230-short.md)): **N0 ✓** измеритель (0.927, placebo z 4.83) → **N1 ✓** [ADR-0073](decisions/ADR-0073-n1-edge-persists-ceiling-33-73b.md) (потолок 33.73/67.81) → **N2 ✓** (гейт 0/4, [ADR-0074](decisions/ADR-0074-n2-g6-1m-gate-not-met-0-of-4.md)) → **N3 ✓** (гейт 0/10, [ADR-0075](decisions/ADR-0075-n3-g7-cross-asset-gate-not-met-0-of-10.md)) → **N4a ✓ 0/12** → **N4b ✓ NN снят** ([ADR-0076](decisions/ADR-0076-n4-nn-numremoved-go-n5-gbdt.md)) → **N5 ✓ книга FAIL** ([ADR-0077](decisions/ADR-0077-n5-book-fail-next-lever-l5.md): mean 0.927; ver 2/2) → **L5 ✓ не подтверждён** ([ADR-0078](decisions/ADR-0078-l5-frontier-not-confirmed-go-l3-daily.md)) → **L3 ✓ FAIL** ([ADR-0079](decisions/ADR-0079-l3-daily-fail-go-l9-adr.md): r_w **4.66 бп** vs 36.41; ver 2/2) → **L9-ADR готов (ADR-0080, зона владельца)** → **L7 ✓ FAIL** ([ADR-0081](decisions/ADR-0081-l7-stack-fail-go-l11-l12.md): стек не бьёт базу; ver 2/2) → **L11 ✓ FAIL** ([ADR-0082](decisions/ADR-0082-l11-confidence-fail-go-l12.md): |G|-гейт < 0.927; ver 2/2) → **L12 ✓ FAIL** ([ADR-0083](decisions/ADR-0083-l12-timing-fail-go-l13.md): поздние входы хуже; ver 2/2) → **L13** (новый рычаг — feature-representation reset) → повтор N5 → **N6** один `test`; ошибка = ремонт, не остановка.

**[PLAN-20261229](research/PLAN-20261229-goal3.md) рев.5 (ADR-0071/0072) — ВЫПОЛНЕН (терминальная FAIL-ветвь):** G0–G4 история (G4 FAIL, ADR-0070); G5 парад — все FAIL (лучший r_w 43.83 бп); G5-target (72 триала) — лучший `trend_ret_8:xgb_md6_lr03_n800` r_w **48.92 < 50**, mean 0.782 → терминал (ADR-0072); test не читался. Дальше — только другой источник сигнала (⇒ L3).

**Закрытые планы (детали — [архив](archive/STATE-history-2026-12.md), journal/, ADR; промпты PROMPT-20261220t-short.md, PROMPT-20261221u-short.md):** SURGE-3
([PLAN-20261227x](research/PLAN-20261227x-surge3.md): кандидатов НЕТ, все входы FAIL; лестница S0–S8; B0 ✓ → B1 ✗ frozen-батарея честный FAIL) ·
SURGE-2/TANDEM-5 ([PLAN-20261226w](research/PLAN-20261226w-surge2-tandem.md), ADR-0054/0055: judge v5; R0 parity ✓, R1/R2/R3a/R3b FAIL, adopted=[]) ·
SURGE-1H (P0 ✓, P1–P3 FAIL) · BIGMOVE-1H ([PLAN-20261221u](research/PLAN-20261221u-bigmove-1h.md), B0–B7 FAIL; ADR-0047-bigmove-geometry-sequence-ensemble.md/0048) ·
HARVESTER-1H ([PLAN-20261220t](research/PLAN-20261220t-hourly-harvester.md), ADR-0045-horizon-exit-harness-judge-v2.md/0046; остаток b1/n1 16.1/17.4 бп) ·
[DATA-FIRST](research/PLAN-20261219s-data-first-gpu-nn.md) (D0–D4 FAIL, ADR-0042/0044) · GOAL-3/EH-циклы — [архив](archive/STATE-history-2026-12.md).
Параметры ADR-0038 §8 + ADR-0039/0040 — в силе; дневник — [journal/](journal/); числа закрытых циклов — с унаследованным риск-капом (ADR-0067).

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
- [ADR-0022](decisions/ADR-0022-forward-microstructure-collection.md) — **forward-сбор стакана/ленты** (18:45–18:58 MSK, depth 10/20/50, retention 180 дн) — единственный не дозакачиваемый источник (**отозвано 2026-12-29, ADR-0068**: сбор не ведётся).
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
- [ADR-0043](decisions/ADR-0043-test-discipline-fast-gate-and-budget.md) — дисциплина тяжёлых тестов (skipif, не в
  быстром гейте), бюджет контекста (**принято**).
- [ADR-0044](decisions/ADR-0044-test-only-on-goal-achieved.md) — **`test` используется ТОЛЬКО при достижении цели**
  по T-20261217-54; без целевого кандидата D5 не запускается и `test` не сжигается (**принято 2026-12-20, решение
  владельца**).
- [ADR-0045](decisions/ADR-0045-horizon-exit-harness-judge-v2.md) — **judge v2 (horizon-exit):** второй
  канонический часовой судья (signed k≤5, SL 2 %/ATR, TP=2×SL, gap-fill, time-exit свои бары + потолок,
  guards по close NAV, PIT-ликвидность, шорт `1−x/entry`); T-20261217-54 не меняется; канонический судья
  не отменяется (**принято владельцем 2026-12-20 после верификации V**).
- [ADR-0046](decisions/ADR-0046-loader-dtype-from-manifest.md) — **dtype признаков из манифеста** (`files.features.raw.dtype`; df-d2 f16, df-h1 f32); первый прогон H2 аннулирован (float32 читался как float16 → ~74 % мусор); перепрогон обязателен до выводов о H3/H4 (**принято 2026-12-21**).
- [ADR-0067](decisions/ADR-0067-risk-cap-units-arithmetic-and-belu.md) — **единицы риск-капа судьи + арифметика цели:** `risk_cap_nav=True` (кап/пол от текущего NAV; дефолт `False` ≡ v4/v5), пере-замер (оракул 4.876→21.70 %/мес; gbdt70 1.785→2.347), BELU-дробление не скорректировано, `cost ≤ 0.30` → отчётный guardrail, приёмочный `cost ≤ 1.0 %/мес`, внутренний маргин ≤0.5× оракула (**принято 2026-12-29**).
- [ADR-0068](decisions/ADR-0068-available-data-only-no-forward.md) — **только доступные сейчас данные:** forward-сбор (ADR-0022) отозван, никаких ожиданий будущих данных и фоновых сборов; исчерпание доступного = честный FAIL с числом (ADR-0042) (**принято 2026-12-29, указание владельца**).
- [ADR-0069](decisions/ADR-0069-canon-mask-corp-actions-hash-freeze.md) — **канон G3:** маска корп. действий (split/consolidation из бел. списка G2, `1557d99c…`) вместо noBELU; big_dividend не маскируется; хэш-заморозка + правило заповедника (чтение один раз на G8, n_test=0); канон `8841c4ce…`: gbdt70|shortable 1.476 %/мес, r_w 48.45 бп, Ω 9.77 % (**принято 2026-12-29**).
- [ADR-0070](decisions/ADR-0070-g4-dividend-adjusted-fail-plan-done.md) — **G4 — честный FAIL → ПЛАН ВЫПОЛНЕН:** raw M1a_s +50.79 бп — артефакт див-гэпа (шорт обязан вернуть дивиденд); AMEND на adjusted: **n_pass=0** (M1a_s −37.35 · M1a_l +8.35 · M1b_l −19.98 · M1b_s −9.02 бп), EV_base_adj −5.13; M2/M8 NO-GO; экраны — только на adjusted-цене (**принято 2026-12-29**).
- [ADR-0071](decisions/ADR-0071-dividend-adjusted-only-and-g5-parade.md) — **все оценки — только на dividend-adjusted; очередь рев.4 (G5–G7):** gbdt70 на G3 1.476 %/мес — дивидендный артефакт (adj **−0.596**, r_w −3.69); adj-оракул 9.91 (r_w 417); G5 парад моделей, ворота `r_w ≥ 50 бп ∧ mean > 0` OOF ≥5/7; G4 — история; терминал — только из G7 или FAIL-ветвей (**принято 2026-12-30**).
- [ADR-0072](decisions/ADR-0072-g5-target-fail-plan-done.md) — **G5-target — честный FAIL → терминал PLAN-20261229:** 72 триала; лучший `trend_ret_8:xgb_md6_lr03_n800` r_w **48.92 бп < 50** (mean 0.782, Ω 11.73 %, 5/7); все 8 осей слабее якорной регрессии; cvext 7/7; DSR 106; дальше — другой источник сигнала (**принято 2026-12-30**).
- [ADR-0073](decisions/ADR-0073-n1-edge-persists-ceiling-33-73b.md) — **N1: эдж не гаснет; потолок набора на 2024–25 = 33.73 бп (k=4)/67.81 (top-1):** r_w 37.29 (19–23)→33.73 (24–25), t=0.03; «распад 262→33» = артефакт q-гейта (N0); топ-1 2024 67.81/2025 255.96 ⇒ ограничение = участие/плотность; N0/N1 2/2 PASS (**принято 2026-12-30**).
- [ADR-0074](decisions/ADR-0074-n2-g6-1m-gate-not-met-0-of-4.md) — **N2 (g6, 1m): гейт 0/4:** same-day контроль бит-в-бит N1; g6 ΔIC_all −0.002/Δr_w_all −2.1 (24–25 +19.4 при ΔIC +0.004 — < гейта), g5g6 Δr_w_all −13.4; 1m не поднял потолок → N3 (**принято 2026-12-30**).
- [ADR-0075](decisions/ADR-0075-n3-g7-cross-asset-gate-not-met-0-of-10.md) — **N3 (g7, кросс-актив/дневной): гейт 0/10:** payload `7dae560f…`, 30 фич/4 группы, as-of D-1, n_test=0; Δr_w_all index/global/basis/daily_mom −30.2/−31.6/−15.4/−4.2 (all −6.3); live 24–25 daily_mom ΔIC **+0.017** (edge −12), all Δr_w **+13.8** < гейта → N4 (**принято 2026-12-30**).
- [ADR-0076](decisions/ADR-0076-n4-nn-numremoved-go-n5-gbdt.md) — **N4 закрыт; NN снят числом → N5 с GBDT `trend_ret_8`:** N4a 0/12 (verified 2/2) + N4b set transformer NN (ES-фикс `c1ea77b`): mean **−0.424±0.308 %/мес**, r_w **4.43±7.84 бп**, r_w24–25 −1.59±10.2 — 5/5 сидов слабее GBDT **36.41**; `beat_gbdt=false ×2` (**принято 2026-12-31**).
- [ADR-0077](decisions/ADR-0077-n5-book-fail-next-lever-l5.md) — **N5 — честный FAIL без кандидата → следующий рычаг L5/L8:** книга v6 на `trend_ret_8` mean **0.927** (p5 −3.23/worst −4.56/maxDD −20.76, n 1350, T 4.276, cost 0.63, r_w 36.41); DSR-PSR 0.278<0.5, PBO 0.125, FDR 3/46; потолок 33.73 бп (24–25) и хвосты — узкое место ⇒ L5/L8, N6/test отложен (ADR-0044) (**принято 2026-12-31**).
- [ADR-0078](decisions/ADR-0078-l5-frontier-not-confirmed-go-l3-daily.md) — **L5/L8 — фронтьер не подтверждён → L3 (дневной масштаб):** свип 13 конфигов (k/H/SL-TP/dec/guards/floor) — ни один не лучше контроля k4 (0.927/36.41); лучший ksl1.5 0.675/33.45; хвостовые ворота с mean>0.927 нигде (maxDD ≤ −16); потолок mean ≈1.0–1.1 ≪ 3.0 = не хватает сигнала (IC), не политики (**принято 2026-12-31**).
- [ADR-0079](decisions/ADR-0079-l3-daily-fail-go-l9-adr.md) — **L3 «дневной масштаб» — FAIL по числам → L9-ADR/L7:** датасет `g9-20261231` (payload `cad33e87…`, 20 дневных фич, as-of D-1, PIT, n_test=0); l3-книга mean **−0.295 %/мес** (p5 −2.83, worst −4.09, maxDD −37.21, n 1014, T 2.961, r_w **4.66 бп**) — в ~8× слабее канона (36.41), хвосты ✗; диагноз: на акциях сигнала для mean 3.0 нет (IC 0.01–0.05 vs ≈0.10); ver 2/2 PASS (**принято 2026-12-31**).
- [ADR-0080](decisions/ADR-0080-l9-forts-economics.md) — **L9 (FORTS-фьючерсы): экономика ~10× ниже издержек, но сигнал — узкое место; зона владельца.** Комиссия 0.04 % от ГО ≈ 0.9–1.3 бп/сторона (≈1.9–2.7 бп RT) vs 7.25 бп/сторона акций; ролл-дрейф −0.97 бп/день (SBER −0.31, GAZP −2.17); чистая экономия ≈ +8…+12.5 бп/сделку ⇒ потолок mean ≈ **1.8–2.0 %/мес < 3.0**; юниверс 1m-фьючерсов на диске частичный (125 контрактов, SR/GZ ✓, LK ✗ — нужен досбор); маржинальная торговля/gross>100 % — смена объекта ⇒ старт только по решению владельца; работа идёт на акциях (**подготовлено 2026-12-31**).
- [ADR-0081](decisions/ADR-0081-l7-stack-fail-go-l11-l12.md) — **L7 «ансамбль/стек на frozen-скорах» — FAIL → L11/L12:** 4 frozen OOF-скора (g5trend/g6_1m/g7a_xs/retnet24, маска 1 129 180, fold-consistent), контроль parity Δ=0; ens_rank **0.494**/26.84, stack_ridge **0.034**/15.41, stack_xgb (CUDA) **0.177**/20.43 — ни один не бьёт базу (Δmean −0.374…−0.517), мета-веса ridge→≈0 ⇒ стек не создаёт сигнала сверх лучшей базы; узкое место — IC набора, не комбинация; ver 2/2 PASS (**принято 2026-12-31**).
- **Решение владельца (2026-12-06, kvo2006) — scope верификации research-цикла:** reduced **2/2 (A1+A2)** для research/FAIL-артефактов до первого кандидата; полная 3×2 — только при кандидате и перед merge; W2/W3-вердикты в силе (RULES §10.5; TRIALS, VER-20261206-001/002).

- [ADR-0082](decisions/ADR-0082-l11-confidence-fail-go-l12.md) — **L11 «калибровка по уверенности» (|G|-магнитудный гейт) — FAIL → L12:** frozen `trend_ret_8`, судья v6 канон N5, θ_q = q-квантиль |G| по train fold1..6 (θ 0.00066/0.00092/0.00134, PIT), гейт |G|<θ→NaN, контроль parity Δ=0; q60/q70/q80 mean **0.586/0.400/0.655** (r_w 35.79/29.76/**42.71**) — все < 0.927, maxDD ≤ −12 ⇒ FAIL (чем строже гейт — выше per-trade эдж, ниже участие); IC — узкое место, не политика; ver 2/2 PASS (**принято 2026-12-31**).
- [ADR-0083](decisions/ADR-0083-l12-timing-fail-go-l13.md) — **L12 «тайминг входов» (delay_min-свип entry-map) — FAIL → L13 (новый рычаг):** единственная переменная `ep = build_entry_map(ent, dm)`, dm ∈ {7, 15, 60} (в таблице других нет), dividend-масштаб F, контроль dm7 Δ=0; dm15 mean **−0.199**/r_w 8.74, dm60 **0.323**/23.55 vs 0.927 ⇒ поздние входы строго хуже (эдж в раннем заполнении T+7′); 4-е подтверждение «IC — узкое место», L10 заморожена G1; ver 2/2 PASS (**принято 2026-12-31**).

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
| **База комиссии (факт, 2026-12-02)** | **0,040 % от ГО, не от нотионала контракта**: BR-7.26 6.03–6.71 ₽/контракт = 0.0400 %±0.15 % от ГО при нотионале 69–77 тыс.; модель A (0.04 % нотионала) завышает ~5× | `OperationsService/GetOperations` (407) + `Futures`; ADR-0018 |
| **Цель (определение, уточнено владельцем 2026-12-07)** | **9 %/квартал — ДО налогов и ДО платы за тариф** (net после издержек) ⇒ `F·EV ≥ 7.5`; после цели: плата 390 ₽/мес = 0.47 %/кв, НДФЛ 13 % ≈ 1.34 %/кв ⇒ остаётся **7.19 %/кв**; для 9 % «после всего» нужен `F·EV ≥ 9.07`. Годовой НДФЛ 13 376 ₽ = **5.35 % экити** ⇒ резерв 0.39 %/мес, иначе нарушается −3 %/мес |
| **Комиссия по акциям (история 771 операции — провенанс «эры Инвестора»)** | медиана **0.3000 %** (n=265, p10 0.2996 / p90 0.3004, notional 590 968 ₽). **В расчётах НЕ используется: тариф «Трейдер» окончательный — 0.05 %/сторона (биржа включена)**; после переключения S0 сверяет факт |
| **Комиссия по фьючерсам (история — провенанс)** | медиана **0.1000 %** (n=22, p10=p90=0.1000 %, |payment| 416 192 ₽) — также «эра Инвестора»; после переключения ожидается 0.040/0.030/0.025 % по тарифу ⇒ ADR-0018 сверяется по первым операциям |
| **Заём бумаг (ФАКТ)** | `MARGIN_FEE` = **2 × 40 ₽ за 3 года** (26–27.05.2026 при шорт-нотионале ~7,4 тыс. ₽) ⇒ покрытые шорты бесплатны, плата возникает при недостатке обеспечения (40 ₽/день = 0.40R на ногу за 10 дней) |
| Статус инвестора | **неквалифицированный, ТЕСТЫ ПРОЙДЕНЫ (2026-12-07)** ⇒ доступны шорт/плечо/производные ⇒ продукт **двусторонний**. `Shares`: ликвидных **80**, шортуемых **73**, qual-only **0**. Экономика K=15/сторону, gross 1.11×, fill 63/мес, `c_R` 0.031 ⇒ gross EV ≥ 0.150R (stress с займом +0.09R ≥ 0.240R) | решение владельца 2026-12-07; `scripts/probe_short_universe.py` |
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
