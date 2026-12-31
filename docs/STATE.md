# STATE — текущее состояние проекта

Обновляется **после каждой задачи**. Это первое, что читает оркестратор в новой сессии.

**Бюджет контекста (ADR-0035).** Здесь только **актуальный срез**: ≤ 400 строк / ≤ 30 КБ.
История обновлений, закрытые чек-листы и прошлые циклы — `docs/journal/` и
[archive/STATE-history-2026-12.md](archive/STATE-history-2026-12.md) (в сессию **не** грузится).
Новое вытесняет устаревшее в архив. Гард: `tests/test_docs_budget.py`.

> **НЕ ОСТАНАВЛИВАТЬСЯ (ADR-0066):** пока план не выполнен — работа идёт до конца; терминал — только честный FAIL/успех с числом.
> **СЛЕДУЮЩИЙ ШАГ: N5** — план [PLAN-20261230 «SIGNAL-RESET»](research/PLAN-20261230-signal-reset.md) рев. 3: N0 ✓ · N1 ✓ ([ADR-0073](decisions/ADR-0073-n1-edge-persists-ceiling-33-73b.md), потолок 33.73/67.81) · **N2 ✓ гейт 0/4** · **N3 ✓ гейт 0/10** ([ADR-0074](decisions/ADR-0074-n2-g6-1m-gate-not-met-0-of-4.md), [ADR-0075](decisions/ADR-0075-n3-g7-cross-asset-gate-not-met-0-of-10.md)) · **N4a ✓ 0/12 verified 2/2** · **N4b ✓ NN снят числом (ADR-0076)** → **N5** (книга, GBDT `trend_ret_8`) → N6. Кандидата нет; `test` не читался (n_test=0).

## 0. Сейчас — 2026-12-31, обновление-106: **N4 ✓ закрыт (N4a 0/12 + N4b NN снят, ADR-0076), СЛЕДУЮЩИЙ ШАГ N5 (книга)**: N4b set transformer NN (`g8-n4b-20261230.*`) — mean **−0.424±0.308 %/мес**, r_w **4.43±7.84 бп** (LB95 −3.04), r_w24–25 −1.59±10.2 (5/5 сидов ниже контроля; контроль GBDT 0.927/**36.41**, r_w24–25 33.73, PASS 2 %; `beat_gbdt=false ×2`); прогон-1 аннулирован (ES мёртв, `NaN*0` — фикс `c1ea77b`+тест `test_g8_n4b_loss_nonan`); N4a 0/12 (16 скоров, verified 2/2) → **N5 с GBDT `trend_ret_8`** (судья v6, T ≤ 6.9; приёмка mean ≥ 3.0/p5/worst/maxDD/CI LB>0 + placebo/DSR/PBO/FDR/стресс). `test` не читался (n_test=0).

**G0–G4 — история, n_test=0.** `test` не читался (n_test=0, ADR-0044); живая торговля запрещена (G7/G8).

- **Данные G5 → frozen `g5-20261230` (2026-12-30, payload `c0669c94…`):** dividend-adjusted, маска G3, 153u∩short73; **1 197 705 obs** (train 926 715/val 270 990, n_test=0); **51 фича/13 таргетов** adj; purged WFCV-8, canon==RERUN.
- **Шаг A / базис (2026-12-30, payload `4f7fc5ec…`, [ADR-0071](decisions/ADR-0071-dividend-adjusted-only-and-g5-parade.md)):** канон-книга v5 на **dividend-adjusted** (v2.1): gbdt70 raw 1.476 → adj **−0.596 %/мес** (r_w 48.45→−3.69 бп, n 981); оракул raw 11.974→**9.91** (r_w 417); **87.8 % P&L сырой книги = 71 сделка, пересекающая ex-день** (98.6 % — шорты за 1 д. до ex) ⇒ **сырая база — дивидендный артефакт** (нужен r_w ≈ 102 бп = 24 % оракула); отчёты `g5-base-adjusted-v2-20261230.*`.
- **Баг (ADR-0067):** `judge_hh_v4/v5` риск-кап `0.015` в единицах нач. капитала ⇒ `w` падает как `1/nav`; фикс `risk_cap_nav=True` (дефолт `False` ≡ v4/v5 бит-в-бит; тест `test_surge_judge_v5_risknav.py`, 4 теста). `cash_break` — диагностический.
- **Только доступные данные (ADR-0068, владелец 2026-12-29):** forward-сбор отозван, фоновых сборов нет; рабочий набор — панель 2019-01-03…2025-04-23 (153 им.) ∩ T-Invest (80 доступных / 73 шортуемых), 523 фьючерса 1m, дневные цены, опционы, дивиденды, IMOEX, календарь; **заповедный test** 2025-10-01…2026-12-07 (301 торг. день = 15.0 % по RULES §3), буфер 2025-04-24…09-30 (119 дн); в панель не материализуются, чтение раз на G8.
- **G1 ✓ (2026-12-29, payload `dd97e1ed…`):** вселенная заморожена: панель 153 ∩ T-Invest-nonqual ∩ VALTODAY≥50M → **U_tradable 79 / U_shortable 73** (freeze `4b1f80db…`); на shortable gbdt70 mean 1.258 (r_w 44.6), оракул 11.76 (497) ⇒ эдж в нешортуемых/неликвидах; VER 2/2, n_test=0.
- **G2 ✓ (2026-12-29, payload `cfbb09a3…`):** корп. действия: 10 = 6 split + 1 consolidation + 3 big_dividend, relist 24, unexplained **0**; hourly-гэпов вне белого списка 0; таблица `1557d99c…`; VER 2/2.
- **G3 ✓ (2026-12-29, payload `8841c4ce…`, [ADR-0069](decisions/ADR-0069-canon-mask-corp-actions-hash-freeze.md)):** канон с маской корп. действий (6 событий/87 слотов): shortable gbdt70 mean **1.476** (r_w 48.45, T 4.539, Ω 9.77 %), оракул 11.974; tradable 1.647; n_test=0.
- **G4 ✗ (2026-12-29, [ADR-0070](decisions/ADR-0070-g4-dividend-adjusted-fail-plan-done.md)):** альфа-скрининг M1–M10 — **n_pass=0**: raw M1a_s +50.79 — артефакт див-гэпа; adj EV_base −5.13; M5a +11.3 (7/7), M7a +17.2 (5/7) — ниже планки 30 бп; M2/M8 NO-GO; VER 2/2.
- **G5 ✗ → G5-target ✗ (2026-12-30, T-G5 + T-G5T, [ADR-0072](decisions/ADR-0072-g5-target-fail-plan-done.md)):** парад R1–R5 — все FAIL (лучший `xgb_md6_lr03` r_w 43.83 бп, mean 0.568); волна осей (9×8=72) — **pass_all 0**, лучший r_w **48.92 бп < 50** (`trend_ret_8:xgb_md6_lr03_n800`, mean 0.782); cvext (payload `5f599d94…`, 7/7 лет OOF) вердикт не меняет; test не читался. Отчёты `reports/g5-*`, `reports/g5-target-20261230.*`.

**Закрытые волны (детали — [архив](archive/STATE-history-2026-12.md), `journal/`, EXP):** SURGE-3 (C0/C1 FAIL · C2 NO-GO · C3 BLOCKER) · SURGE-2/TANDEM-5 (R0 ✓ · R1–R3b FAIL) · SURGE-1H (P0 ✓ · P1–P3 FAIL) · BIGMOVE-1H (B0–B7 FAIL) · HARVESTER-1H (H0–H2) · DATA-FIRST (D0–D4) · GOAL-3/EVENT-FOUNDRY · HOURGLASS-2/3 · PLAN-20261205..18. Все числа этих волн — с унаследованным риск-капом (ADR-0067).

**Предыдущие (история, закрыты):** [PLAN-20261218p «GOAL-3»](research/PLAN-20261218p-goal3.md) (ADR-0041) и
[PLAN-20261217n «HOURGLASS-PORTFOLIO» (рев. 3)](research/PLAN-20261217n-portfolio-hourglass.md)
(ADR-0036…0040; теги `hg-H0-done`…`hg-G2-done`, `hg-goal3-final`) — итоги ниже в этом §0.

**Гейт T-20261217-54 (единственный числовой порог):** `mean ≥ 3.0 %/мес ∧ p5 ≥ −3.0 ∧ worst ≥ −3.0 ∧ maxDD ≥ −10 ∧
CI LB>0 ∧ placebo`. Объект — портфель, управляемый по часам (режимы invested/defensive/cash); параметры
ADR-0038 §8 + ADR-0039/0040 (чекпоинт −3 % → defensive; **TP ≥ 2×SL всегда**; тайминг T+5′/T+7′, missed ≤1 %).

**История (закрыто; детали — journal/2026-12-17…19, [архив](archive/STATE-history-2026-12.md)):** EVENT-FOUNDRY (E0–E2 FAIL, E3 weak), H0-20261217 (+0.584/−6.36), GOAL-3 рев.2 (OOF IC ≤ +0.0114, FDR 0/24; G4 — нет forward) → терминал отменён ADR-0042; продолжение — [PLAN-20261219s](research/PLAN-20261219s-data-first-gpu-nn.md).

**DATA-FIRST (PLAN-20261219s, закрыт 2026-12-20):** D0/D1 ⇒ IC ≠ top-k EV; D2 immutable 153u (1 197 785 бар / 20 087 слотов / 1589 дн ≤2025-04-23, 37 фич/9 таргетов); D3 лестница → **L3 +0.340/−8.34** (GPU 6.9 ч); D4 cost-aware → ни одна книга не прошла T-20261217-54; `test` не сжигается (ADR-0044).

**Git и инварианты:** конец волны = pytest exit 0 + commit + tag волны + push `wip/lp-net --tags` +
STATE/NEXT/journal/TRIALS (пре-рег до прогона) + EXP/MDL/VER (reduced 2/2). test не читался; цель/риск/сплит
70/15/15/геометрия не менялись; живая торговля запрещена.

## 1. Цель и рамки (кратко)

- **Цель: 3.0 % в месяц** (T-20261217-54, ADR-0038/0039/0040). Объект — акции MOEX TQBR (шорт доступен, без плеча);
  фьючерсы/индекс/опционы — только информация. Портфель: ≤5 позиций, ≤1 на кластер; f_i ∈ [0.25 %, 1.5 %],
  Σrisk ≤ 5 %, вал. экспозиция ≤100 %, усреднение вниз запрещено; сайзинг/геометрия — выход модели/аллокатора.
  Предохранители: чекпоинт −3 % (месяц / DD от макс. за 21 торг. день) → defensive; дневной стоп 2 %; пустой
  портфель — штатно. Текучесть: экономический порог + гистерезис + γ·turnover; отчётный guardrail cost drag
  ≤0.30 %/мес, сделок ≤10/мес (≤30 report). Тайминг: снимок T+5′, вход ≥T+7′, инференс p50≤10/p95≤30/hard 60 с
  fail-closed, стресс +15/+60′. Калиброванная `P(TP раньше SL) >= 0.70` — цель tier-2.
- Каждая сделка: SL по рынку + TP; **TP ≥ 2×SL всегда** (на входе и при пересмотрах; инвариант `TP − price ≥ 2×(price − SL)`,
  шорт зеркально; trailing только вверх при сохранении инварианта, иначе TP поднимается/сделка закрывается).
- Сплит: train / validation / test; **validation <= 15%**, **test <= 15%**; по умолчанию 70/15/15; test — последний непрерывный отрезок, используется один раз; после успеха артефакт запускается без дообучения.
- Ансамбль нейросетей + GBDT-бейзлайны + мета-модель + калибровка + conformal-отказ.

## 2. Блокеры и ограничения (актуальные)

- **Блокер «информация» (с 2026-12-02, подтверждён кумулятивно; формулировка «стена информации» отменена — ADR-0042, вердикт только как «X не извлёк edge на Y» с числами):** кандидата не дал ни один набор/модель/протокол (волны E1/E2/W*/I5/goal-path/D0–D4/H2/B7; каталог-детали — §0/§3, [архив](archive/STATE-history-2026-12.md), journal). Устойчивые факты: див. пред-экз окно `DV_-5..-1` H8 **−60.6 бп net** (n 15 890, 7/7; D0 2026-12-19); метрики = top-k EV/precision@k/hit; потолок канон-harness **+1.78 %/мес даже для оракула** (HH-P0, `reports/hh-p0-20261220.md`, edge +37 бп/сделку); H2-перепрогон EV 16.1/17.4/2.2 бп — кандидата нет, но остаток ≠ 0 (placebo p 0.09, FDR 2/3); B7 (ансамбль M0a+M0b) EVg 15.2±6.22, mean ≈ 0 %/мес при cost 1.02 %, PBO(CSCV)=1.0. Неразведанные источники: forward-фон (снято ADR-0068) и hourly-lookback (E6/M6).
- **Сайзинг/предохранители (ADR-0038 §8 + ADR-0039 + ADR-0040):** f_i ∈ [0.25 %, 1.5 %], Σrisk ≤ 5 %, gross ≤ 100 %
  без плеча; чекпоинт −3 % → defensive (state-based release), дневной стоп 2 %, ≤5 позиций, ≤1 на кластер; дефолт
  ≤10 новых сделок/мес. Тайминг ADR-0040. Владелец делегировал выбор параметров. Для frozen-продукта X5 (13 сделок/мес)
  конфликт с S7 остаётся.
- **`test` не сожжён и не читался**; читается ровно один раз на **G7** (заповедник 2025-10-01…2026-12-07, ADR-0044);
- **Живая торговля запрещена** до G7 + G8.
- **Live-предпосылки (отложены, research не блокируют):** пополнение до 250 000 ₽ — параметр планирования, не
  требование; full-access trade-токен, маржинальная торговля, sandbox-счёт и проверка стоп-заявок 1 контрактом —
  после PASS test; read-only токена достаточно для данных.
- **Хвосты харденинга (не блокируют, при следующем касании кода):** **кросс-сессионный детерминизм обучения NN**
  (B6: контроль refit M0b сегодня 7.8±10.45 vs канон B3 25.0 — kernel-float дрейф, fold-1 pearson 0.717; любые Δ к
  «числам прошлых волн» валидны только same-day; деталь — `reports/bm-b6-20261223-drift-note.md`), гео-null привести
  к T-условному `(1∓x)/2`
  (`intraday_confirm.py:373-440`, `cross_rank.py:84-87`), coverage-гейт as-of-D, ликвидно-зависимый slippage,
  гранулярная калибровка XGB — детали в [архиве §4](archive/STATE-history-2026-12.md).

## 3. Следующие шаги

**АКТИВНЫЙ ПЛАН — [PLAN-20261230 «SIGNAL-RESET»](research/PLAN-20261230-signal-reset.md) рев. 3** (мягкий формат, [промпт](research/PROMPT-20261230-short.md)): **N0 ✓** измеритель (0.927, placebo z 4.83) → **N1 ✓** [ADR-0073](decisions/ADR-0073-n1-edge-persists-ceiling-33-73b.md) (потолок 33.73/67.81) → **N2 ✓** (гейт 0/4, [ADR-0074](decisions/ADR-0074-n2-g6-1m-gate-not-met-0-of-4.md): 1m не поднял, 24–25 +19.4 < гейта; отчёты `g6-*`) → **N3 ✓** (гейт 0/10, [ADR-0075](decisions/ADR-0075-n3-g7-cross-asset-gate-not-met-0-of-10.md): кросс-актив не поднял, 4 группы сняты, live 24–25 < гейта; отчёты `g7-*`) → **N4a ✓ 0/12 verified 2/2** (отчёты `g8-n4a-*`: риск-норм./квантильные GBDT не подняли) → **N4b ✓ NN снят числом** ([ADR-0076](decisions/ADR-0076-n4-nn-numremoved-go-n5-gbdt.md), отчёт `g8-n4b-*`: set transformer mean −0.424±0.308, r_w 4.43±7.84 vs GBDT 36.41, 5/5 сидов слабее) → **N5** книга на GBDT `trend_ret_8` (судья v6, T ≤ 6.9) → **N6** один `test`; ошибка = ремонт, не остановка.

**[PLAN-20261229](research/PLAN-20261229-goal3.md) рев.5 ([ADR-0071](decisions/ADR-0071-dividend-adjusted-only-and-g5-parade.md), [ADR-0072](decisions/ADR-0072-g5-target-fail-plan-done.md)) — ВЫПОЛНЕН (терминальная FAIL-ветвь):** G0–G4 история (G4 FAIL, ADR-0070); G5 парад — все FAIL (лучший r_w 43.83 бп); G5-target (9×8=72, CV 7/7 лет) — лучший `trend_ret_8:xgb_md6_lr03_n800` mean 0.782 %/мес, r_w **48.92 бп < 50** → терминал (ADR-0072); test не читался (n_test=0). Дальше — только другой источник сигнала (час. lookback E6/M6, микроструктурный — forward отозван ADR-0068); все оценки — только на dividend-adjusted.

**SURGE-3 — [PLAN-20261227x](research/PLAN-20261227x-surge3.md) рев.1 (выполнен 2026-12-28):** цель — кандидат с A1 3×2 → единственный `test` (ADR-0044). **Кандидата НЕТ — все входы FAIL; test не читался (n_test=0); ПЛАН ВЫПОЛНЕН.** Лестница S0–S8 ✓; кандидаты-1–4 FAIL (cand1 k=3 · cand2 T-104 · диагнозы 105 (0/24)/106 (gbdt70 +70.5) · cand3 gbdt70 1.587 · cand4 mlp70 −0.399; EXP-002…007); B0 ✓ → B1 ✗ (D_book@8(val) +56.49 PASS, frozen-батарея mean **+0.138 → ЧЕСТНЫЙ FAIL**; EXP-009, VER-016); очередь дальних C0–C3 — всё не дало (L2-ансамбль · 5m · options IV NO-GO · forward BLOCKER; EXP-010…013) ⇒ закрыт; узкое место — конвертация «ранг→исполнение» судьи v5.

**Закрыт — SURGE-2/TANDEM-5, [PLAN-20261226w](research/PLAN-20261226w-surge2-tandem.md) (ADR-0054 ред.2, ADR-0055 — judge v5):** политика книги **judge v5** (конвикшн-сайзинг + жёсткий месячный пол; frozen v4 не тронут). **R0 ✓** (T-…95, VER 2/2: parity v5≡v4; PASS-точка k=5 both90 dec .65 −2 % → 3.364/−2.20/−2.66/−7.07, n=2240; n_test=0). **R1 ✗** (вложенный отбор нестабилен; OOF-пул 4.139/−2.78/−3.22/−12.69). **R2 ✗** (CI/placebo/FDR ✓, но PBO 0.2629 ✗, cost drag 0.837 ✗). **R3a ✗** (mean 5.326 ✓ / p5 −3.15 ✗ / worst −5.15 ✗ / cost 0.615 ✗). **R3b ✗** (CI LB <0); adopted=[]; **R4 нет (ADR-0044)**. Детали/числа — journal 2026-12-26/27.

**SURGE-1H (пред. план, закрыт 2026-12-26, P3 FAIL; детали — §0/архив):** P0 ✓ · P1/P2 ✗ G2 ·
P3 ✗ G2 («IC 0.5158» — артефакт blend; канон `de3f8cd1…`); очередь — E6/M6 · T8 · options IV.

**Предыдущие планы (закрыты; детали — §0/архив/journal):** [BIGMOVE-1H](research/PLAN-20261221u-bigmove-1h.md)
(B0–B7 FAIL; [ADR-0047](decisions/ADR-0047-bigmove-geometry-sequence-ensemble.md)/0048; [PROMPT-20261221u-short](research/PROMPT-20261221u-short.md)) ·
[HARVESTER-1H](research/PLAN-20261220t-hourly-harvester.md) · [PROMPT-20261220t-short](research/PROMPT-20261220t-short.md) (ADR-0045/0046; остаток b1/n1 16.1/17.4 бп) ·
[DATA-FIRST](research/PLAN-20261219s-data-first-gpu-nn.md) (D0–D4 FAIL, ADR-0042/0044) ·
GOAL-3 рев.2 / EVENT-FOUNDRY (лучший OOF IC +0.0114, книга +0.859/−8.64) · прошлые циклы — [архив](archive/STATE-history-2026-12.md).
Параметры ADR-0038 §8 + ADR-0039/0040 — в силе; дневник — [journal/](journal/).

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
- [ADR-0075](decisions/ADR-0075-n3-g7-cross-asset-gate-not-met-0-of-10.md) — **N3 (g7, кросс-актив/дневной): гейт 0/10; 4 группы сняты числами:** payload `7dae560f…`, 30 фич/4 группы, as-of D-1, n_test=0; Δr_w_all index/global/basis/daily_mom/all −30.2/−31.6/−15.4/−4.2/−6.3 (ΔIC_all −0.012/−0.010/+0.001/+0.006/−0.013); live 24–25: daily_mom ΔIC **+0.017** (edge −12), all Δr_w **+13.8** (< гейта) → N4 (**принято 2026-12-30**).
- [ADR-0076](decisions/ADR-0076-n4-nn-numremoved-go-n5-gbdt.md) — **N4 закрыт; NN снят числом → N5 с GBDT `trend_ret_8`:** N4a 0/12 (verified 2/2) + N4b set transformer NN (ES-фикс `c1ea77b`+`test_g8_n4b_loss_nonan`): mean **−0.424±0.308 %/мес**, r_w **4.43±7.84 бп** (LB95 −3.04), r_w24–25 −1.59±10.2 — 5/5 сидов слабее GBDT **36.41**; `beat_gbdt=false ×2` → **N5** (судья v6, T ≤ 6.9) (**принято 2026-12-31**).
- **Решение владельца (2026-12-06, kvo2006) — scope верификации research-цикла:** reduced **2/2 (A1+A2)** для research/FAIL-артефактов до первого кандидата; полная 3×2 — только при кандидате и перед merge; W2/W3-вердикты в силе (RULES §10.5; TRIALS, VER-20261206-001/002).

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
