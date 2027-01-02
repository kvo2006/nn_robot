# STATE — текущее состояние проекта

Обновляется **после каждой задачи**. Это первое, что читает оркестратор в новой сессии.

**Бюджет контекста (ADR-0035).** Здесь только **актуальный срез**: ≤ 400 строк / ≤ 30 КБ.
История обновлений, закрытые чек-листы и прошлые циклы — `docs/journal/` и
[archive/STATE-history-2026-12.md](archive/STATE-history-2026-12.md) (в сессию **не** грузится).
Новое вытесняет устаревшее в архив. Гард: `tests/test_docs_budget.py`.

> **НЕ ОСТАНАВЛИВАТЬСЯ (ADR-0066):** пока план не выполнен — работа идёт до конца; терминал — только честный FAIL/успех с числом.
> **СЛЕДУЮЩИЙ ШАГ: R2** — каденция 30m/15m, контур широты (R1) — действующий план [PLAN-20270101 «FULL-STACK»](research/PLAN-20270101-fullstack.md) (мягкий формат; принят 2027-01-01, [ADR-0088](decisions/ADR-0088-fullstack-plan-and-arithmetic-fixes.md)); промпт — [PROMPT-20270101-short](research/PROMPT-20270101-short.md). После E1 (improves, [ADR-0098](decisions/ADR-0098-e1-policy-sizing-improves-g1.md), политика G1-E1=dec 0.5): R2 (каденция 30m/15m, широта) / затем F1 (кандидат → один test) / FORTS (ADR-0091) — число, не стоп. Предыдущие [PLAN-20261230](research/PLAN-20261230-signal-reset.md) закрыт честным FAIL ([ADR-0087](decisions/ADR-0087-l16-directional-resid-fail-plan-terminal.md)); `test` не читался (n_test=0).

## 0. Сейчас — 2027-01-02, обновление-126: **E1 ✓ (PLAN-20270101)** (C1 — 125). **E1** — политика+сайзинг на frozen OOF-скоре G1 ([ADR-0098](decisions/ADR-0098-e1-policy-sizing-improves-g1.md); `reports/e1-policy-20270101`, n_test=0, CPU 32 s, GPU 0): sweep (k/H/dec/guards/геометрия SL-TP) книгой judge v6 на G1, отбор argmax ΔEV_train (2019–2023), гейт train∧val∧full∧r_w∧cost. **Книга improves**: `dec=0.5` (дробный Келли консервативнее 0.65) **+1.320 %/мес** vs канон G1 +0.643 (×2.05; ΔEV_train +0.8281, ΔEV_val +0.3218, r_w +50.54 vs 30.83, n 1433, T 3.745, maxDD −16.4); cost 12.5/19 знак стабилен; комбо/оси не лучше → **политика G1-E1 = dec=0.5** (кандидатная к F1); → каденция 30m/15m (широта, R1) / F1. Reduced 2/2 PASS (VER-20270101-E1); ворота/риски/test не менялись; n_test=0.

## 0. Сейчас — 2027-01-02, обновление-125: **C1 ✗ (PLAN-20270101)** ([ADR-0097](decisions/ADR-0097-c1-trade-target-fail-to-e1.md); `reports/c1-trade-target-20270101`, n_test=0, GPU 7.2 мин). Таргет=сделка (метка=зеркало судьи v6, паритет 1257/1257 бит-в-бит, replay 0.0): книга v6 c1(AU) **−1.129 %/мес** vs G1 +0.643 (Δ mean −1.772, Δ r_w −47.25, 0/7 лет, t −3.81; c1nw −1.331; ΔIC24 −0.0207) → **FAIL; сделочный таргет из той же X90 исчерпан; → E1 / каденция 30m/15m / FORTS**. VER-20270101-C1 2/2 PASS; n_test=0.

## 0. Сейчас — 2027-01-01, обновление-122: **B2 ✓ (PLAN-20270101)** ([ADR-0094](decisions/ADR-0094-b2-feature-groups-delta-ev.md); n_test=0): **G1 (51+g6-36+спред-3=90) — первый gainer** (ΔIC24 **+0.0116**, t=10.75, CI>0, 5/7 лет); G2/G3 сняты; **ΔEV-книга** −0.015 → **+0.643 %/мес** (Δ r_w +16.67, improves); IC ×1.74 остаётся; VER 2/2 PASS (VER-20270101-B2). n_test=0.

## 0. Сейчас — 2027-01-01, обновление-121: **B1 ✓ (PLAN-20270101)** ([ADR-0093](decisions/ADR-0093-b1-lake-panel.md)): панель озера — **23 174 сл. · 1 793 дн · 247 soft · coverage 95.55 %**, parity 9/9; n/мес часовая 29.5 → каденция 30m/15m; **IC-разрыв (0.063, ×3.35)**; n_test=0.

## 0. Сейчас — 2026-12-31, обновление-115: **ПЛАН-20261230 ВЫПОЛНЕН честным FAIL** (ADR-0077..0087, архив): канон N5 mean **0.927 %/мес** (maxDD −20.76, r_w 36.41, placeb. z 5.06) → **CANDIDATE=НЕТ**; L3/L5/L7/L11–L16 ✗, L15 PARTIAL; **L16 ✗ — 8-е подтверждение IC-узкого-места**; n_test=0.

**G0–G4 — история, n_test=0** (ADR-0044); живая торговля запрещена (G7/G8).

- **frozen `g5-20261230` (payload `c0669c94…`):** adj, маска G3, 153u∩short73; **1 197 705 obs** (train 926 715/val 270 990, n_test=0); 51 фича/13 таргетов; purged WFCV-8.
- **Инварианты ретро (детали — архив/journal/ADR):** Шаг A (ADR-0071): gbdt70 raw 1.476 → adj **−0.596 %/мес** — див-артефакт; ADR-0068 (владелец): только доступные данные (≤2025-04-23, 153 ∩T-Invest); G1–G3 ✓ (ADR-0069); G4 ✗ (ADR-0070); G5 ✗/G5-target ✗ (ADR-0072) r_w 48.92<50; отчёты `g5-*`.

**Предыдущие (история, закрыты, [архив](archive/STATE-history-2026-12.md)):** PLAN-20261218p «GOAL-3» (ADR-0041) · PLAN-20261217n «HOURGLASS» (ADR-0036…0040).

**Гейт T-20261217-54 (единственный числовой порог):** `mean ≥ 3.0 %/мес ∧ p5 ≥ −3.0 ∧ worst ≥ −3.0 ∧ maxDD ≥ −10 ∧
CI LB>0 ∧ placebo`. Объект — портфель, управляемый по часам (режимы invested/defensive/cash); параметры
ADR-0038 §8 + ADR-0039/0040 (чекпоинт −3 % → defensive; **TP ≥ 2×SL всегда**; тайминг T+5′/T+7′, missed ≤1 %).

**История (закрыто; journal/2026-12-17…19, [архив](archive/STATE-history-2026-12.md)):** EVENT-FOUNDRY FAIL, H0-20261217 (+0.584/−6.36), GOAL-3 рев.2 FAIL → [PLAN-20261219s](research/PLAN-20261219s-data-first-gpu-nn.md).

**DATA-FIRST (PLAN-20261219s, закрыт 2026-12-20):** D0/D1 ⇒ IC ≠ top-k EV; D2 immutable 153u (1 197 785 бар/20 087 слотов ≤2025-04-23, 37/9); D3 → **L3 +0.340/−8.34** (GPU 6.9 ч); D4 cost-aware — ни одна книга не прошла T-20261217-54; `test` цел (ADR-0044).

**Git и инварианты:** конец волны = pytest exit 0 + commit + tag + push `wip/lp-net --tags` +
STATE/NEXT/journal/TRIALS (пре-рег до прогона) + EXP/MDL/VER (reduced 2/2). test не читался; сплит/геометрия
не менялись; живая торговля запрещена.

## 1. Цель и рамки (кратко)

- **Цель: 3.0 % в месяц** (T-20261217-54, ADR-0038/0039/0040). Объект — акции MOEX TQBR (шорт доступен, без плеча);
  фьючерсы/индекс/опционы — только информация. Сайзинг/предохранители/текучесть/тайминг — ADR-0038 §8 + ADR-0039/0040
  (Σrisk ≤ 5 %, ≤5 позиций, ≤1 на кластер; чекпоинт −3 % → defensive; дневной стоп 2 %; cost drag ≤0.30 %/мес,
  сделок ≤10/мес; вход ≥ T+7′; инференс p95 ≤ 30 с, hard 60 с fail-closed).
  Калиброванная `P(TP раньше SL) >= 0.70` — цель tier-2.
- Каждая сделка: SL по рынку + TP; **TP ≥ 2×SL всегда** (на входе и при пересмотрах; инвариант `TP − price ≥ 2×(price − SL)`,
  шорт зеркально; trailing только вверх при сохранении инварианта, иначе TP поднимается/сделка закрывается).
- Сплит: 70/15/15 по умолчанию; **validation <= 15%**, **test <= 15%**; test — последний непрерывный отрезок, один раз; после успеха артефакт запускается без дообучения.
- Ансамбль нейросетей + GBDT-бейзлайны + мета-модель + калибровка.

## 2. Блокеры и ограничения (актуальные)

- **Блокер «информация» (с 2026-12-02, кумулятивно; «стена» отменена — ADR-0042; вердикт = «X не извлёк edge на Y» с числами):** кандидата не дал ни один набор/модель/протокол; **8 независимых подтверждений «IC — узкое место» (ADR-0073…0087; N5 книга 0.927 ≪ 3.0, IC ≈ 0.02 ≪ 0.10)**; история собеседований E1/E2/W*/I5/D0–D4/H2/B7 — §0/§3, архив, journal. Устойчивые факты: див. пред-экз `DV_-5..-1` H8 **−60.6 бп net** (n 15 890, 7/7); потолок канон-harness **+1.78 %/мес даже для оракула** (HH-P0, edge +37 бп/сделку). Неразведанные: forward (снято ADR-0068), hourly E6/M6.
- **Сайзинг/предохранители (ADR-0038 §8 + ADR-0039/0040):** дефолт ≤10 новых сделок/мес; gross ≤ 100 % без плеча;
  владелец делегировал выбор параметров; frozen X5 (13 сделок/мес) ⇄ S7 — конфликт остаётся.
- **`test` не сожжён и не читался**; читается ровно один раз на **G7** (заповедник 2025-10-01…2026-12-07, ADR-0044);
- **Живая торговля запрещена** до G7 + G8.
- **Live-предпосылки (отложены, research не блокируют):** пополнение до 250 000 ₽ — параметр планирования, не
  требование; full-access trade-токен, маржинальная торговля, sandbox-счёт и проверка стоп-заявок 1 контрактом —
  после PASS test; read-only токена достаточно для данных.
- **Хвосты харденинга (не блокируют):** детерминизм NN (B6 refit 7.8±10.45 vs 25.0, pearson 0.717 — same-day valid), гео-null → T-условный `(1∓x)/2`, coverage-гейт as-of-D, slippage, калибровка XGB — [архив §4](archive/STATE-history-2026-12.md).

## 3. Следующие шаги

**Активный план — [PLAN-20270101 «FULL-STACK»](research/PLAN-20270101-fullstack.md)** (мягкий формат; [ADR-0088](decisions/ADR-0088-fullstack-plan-and-arithmetic-fixes.md); промпт [PROMPT-20270101-short](research/PROMPT-20270101-short.md)). **A1 ✓** — PIT-издержки в судье v6; канон 0.442/−0.182 %/мес (ADR-0089). **A2 ✓** — test=319/2133=14.96 %≤15 % (2025-12-26…2026-12-07), freed→train/val purge 21 дн (ADR-0090). **A3 ✓** — FORTS — опция владельца, потолок 1.34–1.43 % (ADR-0091). **R1 ✓** — Шарп 0.199/maxDD/σ 4.45; k-фронтьер не через k (k=4 лучший); пул 38.8, gate_util 0.023; **IC-разрыв 0.063 остаётся** (ADR-0092). **B1 ✓** — панель озера 23 174 сл./1 793 дн/247 soft, coverage 95.55 %, parity по базису, n/мес 29.5 (ADR-0093). **B2 ✓** — **G1 (90 фич) gainer: ΔIC24 +0.0116** (t=10.75, 5/7 лет); книга +0.643 %/мес (ADR-0094). **D1 ✓** — GBDT-rank ΔIC24 −0.0131, книга −1.127 (ADR-0095). **D2 ✓** — set-attention 1m ΔIC24 −0.0327, книга −0.933 (ADR-0096). **C1 ✗** — таргет=сделка ΔIC24 −0.0207, книга −1.129 (ADR-0097). **E1 ✓** — политика на frozen G1: **dec=0.5 → книга +1.320 %/мес** (vs 0.643, r_w 50.54, cost 12.5/19 стабилен) → политика G1-E1 (ADR-0098). Очередь: **R2 (каденция 30m/15m, контур широты)** (n 29.5→75/мес; IC-разрыв 0.063 остаётся) · **F1** кандидат → полная 3×2 → один `test`.

**История волны 2026-12 (закрыта):** [PLAN-20261230](research/PLAN-20261230-signal-reset.md) рев.3 — терминальный честный FAIL ([ADR-0087](decisions/ADR-0087-l16-directional-resid-fail-plan-terminal.md)); [PLAN-20261229](research/PLAN-20261229-goal3.md) — G5/G5-target FAIL ([ADR-0071](decisions/ADR-0071-dividend-adjusted-only-and-g5-parade.md), [ADR-0072](decisions/ADR-0072-g5-target-fail-plan-done.md)); ход пройден числами N0→N5 → L3/L5/L7/L11–L16; детали — ADR-0073…0087, [архив](archive/STATE-history-2026-12.md), [journal](journal/README.md).

**Закрытые планы (числа — в ADR и архиве):** [PLAN-20261220t «HARVESTER-1H»](research/PLAN-20261220t-hourly-harvester.md) · [PLAN-20261221u «BIGMOVE-1H»](research/PLAN-20261221u-bigmove-1h.md) · [PLAN-20261224v «SURGE-1H»](research/PLAN-20261224v-surge-1h.md) · [PLAN-20261226w «SURGE-2»](research/PLAN-20261226w-surge2-tandem.md) · [PLAN-20261227x «SURGE-3»](research/PLAN-20261227x-surge3.md) · [PLAN-20261219s «DATA-FIRST»](research/PLAN-20261219s-data-first-gpu-nn.md); промпты `PROMPT-20261220t-short.md`, `PROMPT-20261221u-short.md`. ADR линий: [ADR-0045](decisions/ADR-0045-horizon-exit-harness-judge-v2.md), [ADR-0047](decisions/ADR-0047-bigmove-geometry-sequence-ensemble.md), [ADR-0048](decisions/ADR-0048-hard-monthly-floor.md).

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
- [ADR-0069](decisions/ADR-0069-canon-mask-corp-actions-hash-freeze.md) — **канон G3:** маска корп. действий (split/consolidation, `1557d99c…`) вместо noBELU; big_dividend не маскируется; хэш-заморозка + заповедник (один раз на G8, n_test=0); канон `8841c4ce…`: gbdt70|shortable 1.476 %/мес, r_w 48.45 (**принято 2026-12-29**).
- [ADR-0070](decisions/ADR-0070-g4-dividend-adjusted-fail-plan-done.md) — **G4 — честный FAIL → ПЛАН ВЫПОЛНЕН:** raw M1a_s +50.79 бп — артефакт див-гэпа (шорт обязан вернуть дивиденд); AMEND на adjusted: **n_pass=0** (M1a_s −37.35 · M1a_l +8.35 · M1b_l −19.98 · M1b_s −9.02 бп), EV_base_adj −5.13; M2/M8 NO-GO; экраны — только на adjusted-цене (**принято 2026-12-29**).
- [ADR-0071](decisions/ADR-0071-dividend-adjusted-only-and-g5-parade.md) — **все оценки — только dividend-adjusted; очередь рев.4 (G5–G7):** gbdt70 на G3 1.476 %/мес — див-артефакт (adj **−0.596**, r_w −3.69); adj-оракул 9.91; G5 парад, ворота `r_w ≥50` OOF ≥5/7; G4 — история; терминал — из G7 или FAIL-ветвей (**принято 2026-12-30**).
- [ADR-0072](decisions/ADR-0072-g5-target-fail-plan-done.md) — **G5-target — честный FAIL → терминал PLAN-20261229:** 72 триала; лучший `trend_ret_8:xgb_md6_lr03_n800` r_w **48.92 < 50** (mean 0.782, 5/7); все 8 осей слабее якорной регрессии; дальше — другой источник сигнала (**принято 2026-12-30**).
- **Волна 2026-12 (PLAN-20261229/20261230, ADR-0071…0087) — закрыта честным FAIL:** G5-парад/G5-target → N0–N5 (книга 0.927 %/мес, r_w 36.41, n 1350, T 4.276, [ADR-0077](decisions/ADR-0077-n5-book-fail-next-lever-l5.md)) → рычаги L3/L5/L7/L11–L16 числами; **L16 FAIL** → терминал ([ADR-0087](decisions/ADR-0087-l16-directional-resid-fail-plan-terminal.md)); `test` не читался. Полные тексты — ADR-0073…0087 и [архив](archive/STATE-history-2026-12.md) ([ADR-0080](decisions/ADR-0080-l9-forts-economics.md): FORTS-потолок 1.34–1.43 %/мес — cost-бюджет, зона владельца).
- **Решение владельца (2026-12-06, kvo2006) — scope верификации research-цикла:** reduced **2/2 (A1+A2)** для research/FAIL-артефактов до первого кандидата; полная 3×2 — только при кандидате и перед merge; W2/W3-вердикты в силе (RULES §10.5; TRIALS, VER-20261206-001/002).
- [ADR-0088](decisions/ADR-0088-fullstack-plan-and-arithmetic-fixes.md) — **принят PLAN-20270101 «FULL-STACK» + поправки арифметики:** `T` — оборот (4.276 об/мес) против 18.75 сделок/мес; связывает хвост (maxDD/σ 4.45 ⇒ месячный Шарп ≥ 1.34 против 0.199, ×6.7); закон Шарп ≈ √n·1.755·IC·1.4 проверен (0.200 vs 0.199) ⇒ широта n→75/мес + IC→0.063 + c ≤ 3 бп; FORTS 1.34–1.43 %/мес; заповедник 397 дн = 18.6 %/15.3 %; выходные сессии с 2025-03-01; «8 независимых» → «8 коррелированных» (**принято 2027-01-01**).
- [ADR-0089](decisions/ADR-0089-a1-pit-costs-canon-book-rescale.md) — **A1: PIT-издержки из 1m врезаны в судью v6** (`cost_mat/adv/sigma/impact_coef`, parity при None бит-в-бит); канон-книга N5: V1 спред+5 бп комиссии **0.442 %/мес** (c_bp 17.19, RT mean 16.47 бп, доля RT>14.5 = 55.8 %), V2 +sqrt-импакт **−0.182** (c_bp 26.92); **плоская ставка 7.25 занижена** (Δc +2.46…+12.19 бп, выживает 47.7 %); ворота/сплит/test не меняются; следующий шаг A2 (**принято 2027-01-01**).
- [ADR-0090](decisions/ADR-0090-a2-reserve-reslice-calendar.md) — **A2: пере-нарезка заповедника** (`test` = последние floor(0.15·N) торговых дней озера; **319/2133 = 14.9555 % ≤ 15 %** → 2025-12-26…2026-12-07; freed 225 дн → train/val с purge/embargo 21 торг.дн, последний лабельный 2025-12-02; coverage 98.7–99.35 %; `test` не читается, n_test=0; след. шаг A3 (**принято 2027-01-01**).
- [ADR-0091](decisions/ADR-0091-a3-forts-object-option.md) — **A3: объект FORTS — опция владельца** (ADR-0080 + ADR-0088): c ≈ 2–6.5 бп RT; **честный потолок 1.34–1.43 %/мес** (1.88 — двойной счёт); ценность — cost-бюджет (оборот ×5 ≤ 1 %/мес); узкое место — сигнал; включение — зона владельца (**принято 2027-01-01**).
- [ADR-0092](decisions/ADR-0092-r1-breadth-risk-shape.md) — **R1: широта и форма риска** (канон k=4, parity N1 PASS): **месячный Шарп 0.199 · maxDD/σ 4.45**; k-фронтьер **не через k** (k=1 — тонкий top-1; среди k≥2 канон k=4 лучший); двусторонность long 670/short 680 (r_net 33.02/28.21); пул 38.8 ≫ MIN_NAMES 10, 92.1 % слотов способны, gate_util 0.023 ⇒ лимит — каденция/политика входа, не имена; проекция 153→300 × 30m → n 73.5/мес, Шарп@IC.019 0.40 ≪ 1.34 ⇒ **IC-разрыв остаётся (нужен IC ≈ 0.063, ×3.35)**; маршрут → B1 (широта) + B2/D (IC); след. шаг B1 (**принято 2027-01-01**).
- [ADR-0093](decisions/ADR-0093-b1-lake-panel.md) — **B1: панель на всём озере — материализация** (не кандидат, не FAIL): QA ≤2025-12-02 soft **247**; панель **23 174 слота · 1 793 дн · имён/слот 64.5 · coverage 95.55 %**; **parity по базису** (raw бит-в-бит, 81 F = канону, 72 freed-дивиденда атрибутированы, канон-51 share 1.0); 9/9 гейтов PASS; **n/мес часовая 29.5** — ориентир 75 требует каденции 30m/15m; IC-разрыв остаётся; n_test=0; след. шаг B2 (**принято 2027-01-01**).
- [ADR-0094](decisions/ADR-0094-b2-feature-groups-delta-ev.md) — **B2: группы новой информации — первый «gainer»** (не кандидат, диагностика): **G1 (51+g6-1m-36+спред-3=90) ΔIC24 +0.0116** (0.0246→0.0362, t=10.75, CI>0, 5/7 лет); G2/G3 сняты; ΔEV-книга v6: −0.015 → +0.643 %/мес (Δ r_w +16.67 бп, improves, n_test=0); **IC ×1.74 остаётся**; 1m-путь; далее D1 (**принято 2027-01-01**).
- [ADR-0095](decisions/ADR-0095-d1-gbdt-rank-fail-to-d2.md) — **D1: GBDT-rank на базе G1 — честный FAIL** (не кандидат): ΔIC24 vs G1 **−0.0131** (t −6.25, CI<0, 2/7 лет); книга worsens (+0.643 → **−1.127 %/мес**, r_w −18.12); **1m-путь исчерпан на GBDT-rank → D2**; sanity base/G1 PASS; n_test=0; след. шаг D2 (**принято 2027-01-01**).
- [ADR-0096](decisions/ADR-0096-d2-1m-set-attention-fail-to-c1.md) — **D2: кастомная set-attention на 1m-входе — честный FAIL** (не кандидат): ΔIC24 vs G1 **−0.0327** (t −18.42, CI lo −0.0356<0, 0/7 лет); книга worsens (+0.643 → **−0.933 %/мес**); **1m-путь исчерпан и на D2 → C1 / каденция 30m/15m**; sanity PASS; GPU 9.3 ч; n_test=0; след. шаг C1 (**принято 2027-01-02**).
- [ADR-0097](decisions/ADR-0097-c1-trade-target-fail-to-e1.md) — **C1: таргет = сделка — честный FAIL** (не кандидат): метка-сделка = зеркало судьи v6 (паритет vs G1 **1257/1257**, replay 0.0); книга worsens (+0.643 → **−1.129 %/мес** c1(AU), Δ mean −1.772, Δ r_w −47.25, 0/7 лет, t −3.81; c1nw −1.331); ΔIC24 **−0.0207** (t −9.88, CI<0) → **сделочный таргет из той же X90 исчерпан → E1 / каденция 30m/15m / FORTS**; C2 не активируется; GPU 7.2 мин; n_test=0; след. шаг E1 (**принято 2027-01-02**).
- [ADR-0098](decisions/ADR-0098-e1-policy-sizing-improves-g1.md) — **E1: политика+сайзинг на frozen OOF G1 — IMPROVES** (не кандидат): sweep k/H/guards/dec/геометрия SL-TP книгой judge v6, отбор argmax **train**-ΔEV (гейт train∧val∧full∧r_w∧cost 12.5/19); **dec=0.5 → книга +1.320 %/мес** vs канон +0.643 (×2.05; ΔEV_train +0.8281, ΔEV_val +0.3218, r_w +50.54 vs 30.83, n 1433, T 3.745, maxDD −16.4); cost-знак стабилен; комбо/оси не лучше; **политика G1-E1 = dec=0.5** (дробный Келли консервативнее) — кандидатная к F1; CPU 32 s, GPU 0; n_test=0; след. шаг каденция 30m/15m (широта, R1) (**принято 2027-01-02**).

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
