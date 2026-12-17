# NEXT — указатель возобновления (читать вторым после `docs/STATE.md`)

Назначение: **единственная точка продолжения** после сжатия контекста / новой сессии. Обновляется в конце
каждой волны. См. [PLAN-20261207-goal-path](research/PLAN-20261207-goal-path.md) и
[PROMPT-20261207-goal-path](research/PROMPT-20261207-goal-path.md).

> **Бюджет контекста (ADR-0035, 2026-12-16):** `docs/STATE.md` — компактный актуальный срез (≤ 400 строк);
> история вытеснена в [archive/STATE-history-2026-12.md](archive/STATE-history-2026-12.md) и `journal/`;
> `opencode.jsonc` грузит только `STATE.md`. Гард: `tests/test_docs_budget.py`.
## Действующий план (с 2026-12-17, ревизия 3): [PLAN-20261217n «HOURGLASS-PORTFOLIO»](research/PLAN-20261217n-portfolio-hourglass.md)

**Промпт исполнителю: [PROMPT-20261217n-short](research/PROMPT-20261217n-short.md).** ·
**[простыми словами](research/PLAIN-20261217n-portfolio.md).**
**Решения: [ADR-0038](decisions/ADR-0038-hourglass-portfolio-hourly-restructuring.md) +
[ADR-0039](decisions/ADR-0039-hourglass-portfolio-drop-calendar-stop-and-hard-turnover-caps.md) +
[ADR-0040](decisions/ADR-0040-hourglass-portfolio-latency-and-runtime-margins.md).**

**Ревизия 3 (запрос владельца: качественный портфель без крупных просадок):** объект — **портфель, которым модель
управляет каждый час**: на входе состояние портфеля (позиции, веса, PnL, пики, уровни SL/TP) + рынок + 100–300 имён;
на выходе действия enter/add/trim/hold/exit/flat, уровни SL/TP (пересмотр в улучшающую сторону, trailing вверх),
размер f_i ∈ [0.25 %, 1.5 %] (сумма рисков ≤5 %, вал. экспозиция ≤100 % без плеча), режим invested/defensive/**cash (пустой портфель)**. Пустой портфель разрешён и штатен при
стрессе/высокой волатильности/отсутствии кандидатов с положительным ожиданием после издержек. Cost-aware правило:
act ⇔ E[improvement] > cost + δ (δ ≥ 0.029 % эквити на замену 20 %-й позиции + буфер), гистерезис, штраф γ·turnover,
отчётный guardrail (≤0.30 %/мес, ≤10 сделок/мес) — жёстких лимитов текучести нет.
**Числа (`reports/probe-plan-h0-portfolio2-20261217.json`, 40 имён, 2019-01…2025-04, 75 мес):** EW40 +0.515 %/мес,
p5 −10.28, худший −27.2, maxDD −51.0; композит k=5 trail 8 %/TP 20 %: +1.693 %/мес, p5 −7.04, maxDD −26.48,
trades 4.19/мес, cost 0.123 %/мес, exit 237 trail : 65 TP; +risk-off (vol рынка ≤ p70, разрешено 65.1 % дней):
**+1.367 %/мес, p5 −4.43, худший −5.20, maxDD −16.46, пусто 22.0 %**; +MA100: +1.131, maxDD −15.03, пусто 25.7 %;
оба: +0.882, p5 −4.25, maxDD −13.33, пусто 27.8 %; sharpe20 + оба: **+1.102 %/мес, maxDD −13.16, пусто 29.8 %**;
placebo + фильтры: +0.439, maxDD −10.1; частая пила (rank-exit 15): 7.92 сделки/мес, cost 0.227, mean 1.068,
maxDD −38.9 (хуже). Качество 20д: 23.43 % / 12.26 %; IC fwd-20д: sharpe20 0.069 (t 11.7), mom20 0.067, composite 0.056.
**Модель:** ревизия 2 + P1 Portfolio-state encoder, P2 Quality head, P3 Action policy, P4 SL/TP/trailing head,
P5 cost-aware правило, P6 портфельная цель `r_port − λ·CVaR − γ·turnover − μ·maxDD`, P7 risk-off/empty gate.
**Волны:** **H0** данные через API + портфельный судья + канон → **H1** скрины качества/реструктуризации →
**H2** Portfolio-модель (GPU) → **H3** ансамбль+политика+сайзинг+risk-off (OOF `mean ≥ 3.0 %/мес ∧ p5 ≥ −3 % ∧
worst stopped ≥ −3 % ∧ maxDD ≥ −10 % ∧ CI LB>0 ∧ placebo`, cost drag ≤ 0.30 %/мес) → **H4** freeze + один `test`.
**Параметры (ADR-0038 §8 + поправка ADR-0039, владелец делегировал 2026-12-17):** календарный «кэш до конца месяца»
отменён; чекпоинт −3 % с начала месяца или при текущей просадке от максимума капитала за последние 21 торговый день → **defensive** (новые входы запрещены,
позиции под trailing SL/TP), выход по состоянию рынка (risk-off снят), без календарного сброса; дневной стоп 2 %
(новые входы запрещены; при −3 % от начала дня — кэш); ≤5 позиций, ≤1 на кластер; f_i ∈ [0.25 %, 1.5 %], сумма
рисков ≤5 %, вал. экспозиция ≤100 % без плеча, усреднение вниз запрещено; **жёсткие лимиты текучести сняты** —
экономический порог действия (калиброванная выгода > cost + δ), гистерезис, штраф γ·turnover; отчётный guardrail
cost drag ≤0.30 %/мес, сделок ≤10/мес (≤30 report); мин. удержание/часовые капы — только абляции; SL 2–10 % (или ATR),
**TP ≥ 2×SL всегда** (на входе и при пересмотрах; trailing только вверх при сохранении TP ≥ 2×SL, иначе TP поднимается
или сделка закрывается); пустой портфель штатен; торгуем только акции MOEX TQBR, фьючерсы/индекс/опционы — информация.
Пробник constraints: state-based release +1.046/p5 −4.28/worst −5.68/maxDD −13.49 vs календарный +0.988/−3.61/−4.72/
−13.73; без risk-off maxDD −26.5…−27.8 %; замены 9.78/мес cost 0.275 %/мес → p5 −5.39/maxDD −18.05.
**Тайминг (ADR-0040, с запасом):** снимок данных T+5 мин (Δ_data=max(2×p95 публикации,5 мин); H0 измеряет живьём; транспорт
ISS 59/89 мс — `reports/probe-plan-h0-latency-20261217.json`); вход — первая минутная свеча ≥T+Δ_data+Δ_infer+Δ_exec,
базово **T+7 мин** (5+1+1);
инференс p50≤10/p95≤30/hard 60 с, fail-closed; только закрытые свечи, пропуск к T+15/возраст >90 мин → абстенция;
SL-first в минуте, гэп-филл, сверка с брокером; судья повторяет тайминг; стресс +15 мин (знак сохраняется) / +60 мин
(отчёт); latency-поля p50/p95/p99, missed≤1 %.

## H0 — итог (2026-12-17, тег `hg-H0-done`; EXP-20261217-004, VER-20261217-004 reduced 2/2; полный pytest
## 2070 passed, 1 skipped)

- **Канон:** `src/nn_robot/signal/hg_portfolio_metrics.py`, `src/nn_robot/data/hg_hourly.py`, `scripts/diag/hg_h0_20261217.py`,
  тесты `test_hg_h0.py` (21)+`test_hg_hourly.py` (8) = 29; `reports/hg-h0-20261217.{json,md}`, payload `e18a97db…`,
  канон==RERUN (детерминизм ×2). **Anchor PLAN §7/пробники — все True** (K5 +1.693/−26.48, risk-off +1.367/−16.46,
  оба +0.882/−13.33, sharpe20 +1.102; IC 0.069/0.067/0.056; качество 23.43/12.26 %; allow 0.651/0.67/0.553;
  constraints state +1.046/−13.49). **Тайминг ADR-0040 True** (с гэп-филлом ADR-0040 §4): план+guardrails 7′
  **+0.584 %/мес / maxDD −6.36**/0.89 tpm/пусто 30.0 %; pure 7′ +0.724/−15.62; null placebo 7′ +0.251/−15.76;
  стресс +15′ знак сохранён, missed≤1 %, lookahead_ok, n_test=0, infer p95 10 с. **MDE₈₀**: mean 0.69 %/мес
  (SE 0.2777), maxDD 12.69 пп (SE 5.1059) — месяц-блок **with-replacement**, B=2000, seed 20261214.
- **Oracle-развилка (оба пре-рег):** геометрия-оракул trail8/TP20 = **−0.302 %/мес** (False) ⇒ при текущей геометрии
  даже идеальный отбор не даёт 3 %/мес; **hold-оракул** (20 торг. дней без стопов) = **+6.8 %/мес** (без фильтра) /
  **+4.567 %/мес** (оба фильтра) ⇒ **информация есть, геометрию гасят стопы**. План НЕ останавливаем; **H1 обязан
  включить абляцию геометрии стопов/выхода** (narrow SL/trail, hold-подобный выход) и мерить расстояние до цели.
- **Найденный в пути фикс (в TRIALS до канона):** `DRIFT_REJECT_BP` 3000→**30 бп** (был мёртв); MDE-бутстрап
  с циклической перестановки → **with-replacement**; цикл judge_rollout → один проход; **гэп-филл выхода
  (ADR-0040 §4)** — `gap_fill_exit` + open-массив + 5 юнит-тестов (медиум первой проверки A2; таймин-стенд
  переснят). test не читался; frozen не
  тронуты; цель 3 %/сплит/риск не менялись; CPU-only; живая торговля запрещена (G7/G8).
- **Следующее — H1:** скрины качества/реструктуризации (GBDT/ridge + портфельные правила; OOF mean/p5/worst/maxDD,
  cost drag, placebo, FDR; **+ абляция геометрии выходов**), гейт: улучшение к базе (Δmean>0 или ΔmaxDD<0, CI LB>0)
  + отчёт расстояния до цели; стресс +15′ знак сохранён.

## Предыдущая ревизия (история, заменена ревизией 3): [PLAN-20261217m «HOURGLASS»](research/PLAN-20261217m-hourglass.md)

**Промпт: [PROMPT-20261217m-short](research/PROMPT-20261217m-short.md).** ·
**[простыми словами](research/PLAIN-20261217m-hourglass.md).**
**Решения: [ADR-0036](decisions/ADR-0036-hourglass-hourly-big-move-selection.md) +
[ADR-0037](decisions/ADR-0037-hourglass-rev2-goal3-risk-sizing-wide-geometry-api.md).**

**Ревизия 2 (поправки владельца 2026-12-17):** цель — **3.0 %/мес**; **риск на сделку не фиксирован 0.4 %** —
обязательны только TP и SL, размер позиции `f_i ∈ [0.25 %, 2.0 %]` определяет модель/аллокатор (портфельные
предохранители по умолчанию 1 %/день, −3 %/мес, ≤3 позиций, ≤1 на кластер — подтверждаются владельцем); **часовые
свечи — через API** (T-Invest/ISS, сверка с 1m ≤1 бп/бар); **геометрия расширена** на многодневные горизонты.

**Объект (числа 2026-12-17, train/val, `test` не читался; `reports/probe-plan-h0-*.json`):** EVENT-FOUNDRY закрыт weak
(E3 max SK 0.0738, fed: —) → **часовая кросс-секция акций MOEX** (300 имён 1m-лейка, 135 148 308 баров / 5.85 ГБ;
train ≤2023-09-12 / val ≤2025-04-23 / test с 2025-04-24). 40 ликвидных имён → 692 145 часовых баров / 1589 дн;
mean |1h| 36.5 бп; Roll half-spread med 2.26 бп; **round-trip 14.5 бп** (2×5 бп + 2×2.26 бп); cost_R 0.095 при
SL 150 бп. Supply ≥100/200/300/500 бп: h4 24.57/7.83/3.17/0.90 %, h8 38.75/15.61/7.10/2.12 %. Узкие барьеры:
SL100/TP100/H4 p_tp 19.43 %, net −0.177R; SL150/TP300/H8 p_tp 5.20 %, net −0.1185R. **Сигнал есть:** кросс-секционный
rank-IC часового реверса по годам 2019…2025Q1 = −0.035/−0.056/−0.054/−0.077/−0.090/−0.072/−0.085 (t до −25.8), но
сырой реверс gross 2.65–4.15 бп против cost 14.6 бп → net −11 бп/сделку; книга топ-10/мес −0.362 %/мес (p5 −1.313,
worst −11.574, 22/76 мес +) ⇒ реверс — признак, не альфа.
**Ревизия 2 — широкая геометрия и месячный supply (`probe-plan-h0-wide`):** 20-дн ход вверх ≥10 % у **26.69 %**
имя-месяцев (≈10.7 из 40 имён/мес), ≥20 % — 7.35 %; вниз ≥10 % — 23.54 %, ≥20 % — 6.98 %. SL300/TP600/10д:
p_tp **26.07 %**, cost_R **0.0479**, net **+0.0239R**; SL300/TP900/10д (3:1): p_tp **14.55 %**, net **+0.0635R**;
SL400/TP800/10д: p_tp 19.41 %, net +0.0358R; SL500/TP1000/10д: p_tp 13.98 %, net +0.0378R (лонг-дрейф 2019–2025 ⇒
drift-null обязателен). **Арифметика:** месяц = `100·Σ f_i·R_i`, `3.0 % = 100·f·n·EV_R` ⇒ `EV_R = 3/(f_%·n)`:
f=1 %, n=10 → **0.30R**; f=1 %, n=5 → 0.60R; f=1.5 %, n=5 → 0.40R; f=0.5 %, n=10 → 0.60R; f=1 %, n=20 → 0.15R.
Нужная P(TP first): 2:1 (base 26.07 %) → 37.2/43.6/56.2 % для EV 0.2/0.3/0.5R; 3:1 (base 14.55 %) → 20.7/25.6/34.1 %
(lift ×1.67–1.76 до EV 0.30R). Oracle при f=1 %, n=10: 2:1 → 19.5 %/мес, 3:1 → 29.5 %/мес. Дефолт частоты ≤10/мес
(совместим с f=1 %, n=10), n≤30 — report; отдельный ADR по частоте не нужен.

**Модель «Hourglass» (PLAN §2):** foundation-предтренировка на 135M 1m баров (masked patch + next-patch +
cross-asset masked + twin-контраст), двухсостоятельный кросс-секционный трансформер (stock-state + relation-state,
MASTER/RRST), 1m flow TCN/SSM + аукционные принты, market-токены (IMOEX/RTS/Si/BR + IV/skew опционов), regime MoE
(TRA/DoubleAdapt), path-analog kNN/signature, hazard-головы P(TP first|широкая геометрия g) + квантили MFE/MAE +
c_hat + **голова геометрии g** + **голова сайзинга f_i**, decision-focused SoftTopK_EV (utility = f_i·net_r_i)/
ListNet/SPO+, гетерогенный ансамбль (Hourglass/GBDT/kNN/flow/N-HiTS/TabM), isotonic/CQR, CRC, абстенция и аллокатор
(капы 10/30, стопы 1 %/день и −3 %/мес, ≤3 позиций). **Волны:** **H0** стор через API+судья+канон (anchor §7, first-passage
узкий/широкий, MDE по f, test 0) → **H1** скрины F1–F8 на широкой и узкой сетке (precision@k/EV_R/книга при f=1 %,
CI LB>0, FDR) → **H2** pretrain+Hourglass (transfer ΔEV_R ≥ +0.05R или precision@k +10 %, голова геометрии/сайзинга,
twin-placebo) → **H3** ансамбль+decision+аллокатор+сайзинг (книга OOF mean ≥ 3.0 %/мес при f≤1 %, n≤10; p5 ≥ −3,
EV_R ≥ 0.30R; report n≤30 / f до 2 %; ECE ≤ 0.05, cost×1.5) → **H4** freeze + один `test` (book + n ≥ 100 + CI LB>0).
**Git:** WIP ≤60 мин; конец волны = полный pytest exit 0 + commit + tag `hg-H<n>-done` + push origin wip/lp-net --tags +
STATE/NEXT/journal/TRIALS (пре-рег до прогона) + EXP/MDL/VER (reduced 2/2; полная 3×2 на H4/merge). `test` не читается
до H4; субагентов ≤2.

## Предыдущий план (закрыт weak 2026-12-17): [PLAN-20261215k «EVENT-FOUNDRY»](research/PLAN-20261215k-event-foundry.md)

**Промпт исполнителю: [PROMPT-20261215k-short](research/PROMPT-20261215k-short.md).**
**Решение: [ADR-0034](decisions/ADR-0034-event-foundry-panel-pretrain-power-gate.md).**

**Почему сменился план (числа 2026-12-15, train/val, `test` не читался):** S4 обучал `SFMlp(17→64→32→1)` / attn по
строкам поданной матрицы (full-batch 400 эпох, MSE+hinge, ≈3.3k параметров) — заявленных Stage A (pretrain на панели),
Stage B (listwise), Stage C (SPO+), path-энкодера и ансамбля в коде нет ⇒ «S4 KILL» — это KILL MLP. Гейт Δ книги был
почти пуст по мощности: канон X5 воспроизведён 1-в-1 (train 3.035 / p5 −2.574; trainval 1.913/−6.484; месяц =
`d_ex.to_period('M')`), null SD Δ книги 0.290 → **MDE₈₀ 0.720 %/мес** (B=600; контроль B=300: 0.289/0.718), гейт +0.15
(+CI LB>0) имел мощность ≈12–13 %, а частичный rank-IC имеет **MDE₈₀ 0.099** (q99 0.105; в ~3× чувствительнее в
единицах навыка). Мощность SK-гейта (point≥0.10∧CI LB>0): ≈50 % при IC 0.10, ≈90 % при 0.15, ≈99 % при 0.20.
Кривая навык→деньги (60 повт., измеряемый pred IC): 0.02→+0.13…+0.22; 0.08→+0.26…+0.28; 0.12–0.13→+0.34…+0.44;
0.18→+0.49…+0.59; 0.27→+0.61…+0.79 (train; trainval +0.60…+0.96); точный остаток λ=0.7 → +1.27; S4 pred IC 0.078 →
ожидаемо +0.28±0.03 (измерено +0.109, CI [−0.386,+0.679]) — согласуется. **Цена навыка:** trainval-дефицит
+1.001 %/мес ⇒ предсказатель IC ≈ 0.27–0.28 (финальный скор ≈0.30, λ=0.70 → +0.96±0.02) = ×3.5–3.6 к S4. Оракул при
капах X5 = 7.694/7.087 (зазор +4.66/+5.17); капы связывают (M1a берётся 49.3 % потока, M1b 34.3 %) ⇒ модель —
отбор/абстенция. Масштаб: панель train **361 736 строк / 1 925 дней** (2016-01-04…2023-09-12; val 95 593/412, test
125 931/412), train-события 2019-01…2023-09 (57 кал. мес, 48 с событиями), 1m 300 имён, опционы 13 активов
(2019–2026), M2 94 748 событий, дивидендный стор грузился с 2019-01-01, а T-Invest отдаёт с 2014 (SBER 12 vs 7,
LKOH 26 vs 16; TATN с 2017) → +2016–2018 ≈+454 строки → месяцев 48 → ~78, событий +~60 % (оценка 1143 → ~1850).

**Волны:** **E0 ✅ ЗАКРЫТ 2026-12-16** (`ef-E0-done`, EXP-20261216-001, VER-20261216-001 2/2 PASS; канон+RERUN
байт-идентичны, pytest 1994 passed exit 0) → **E1 ⛔ FAIL** (fed: —) ∥ **E2 ⛔ kill** (transfer SK 0.0120) →
**E3** FoundryNet (от GBDT/TabM без panel-энкодера; адаптеры, path, twin-контраст, listwise+pinball+SPO+,
CPCV-6 × 5 сидов) → **E4** гетерогенный ансамбль (TabM/GBDT/NAM/EB) + allocator v2 (абстенция, 6–10 сделок/мес)
→ **E5** freeze + один `test`; **E6** резерв ширины (M6/M8/halt/время решения).
**Гейты:** SK (primary) = частичный rank-IC, PASS ⇔ point ≥ 0.10 ∧ CI LB > 0 ∧ placebo ≥ q99; BK (secondary) =
Δ книги X5 ≥ +0.30 %/мес ∧ CI LB > 0; при SK PASS и BK нет — не kill, а «деньги впереди мощности» → E4.
**Открытый вопрос владельцу (до S7):** X5 = 8+5 = 13 сделок/мес против G-FREQ ≤10 — нужен ADR/решение; `test` на
правиле-X5 без согласования не сжигается (trainval 1.913, placebo False).
**Git:** WIP ≤60 мин; конец волны = полный `pytest` exit 0 + commit + tag `ef-E<n>-done` + `push origin wip/lp-net
--tags` + STATE/NEXT/journal/TRIALS (пре-рег до прогона) + EXP/MDL/VER (reduced 2/2).

### E0 — итог (2026-12-16, канон `reports/ef-s0-20261215.{json,md}`, payload `67dc9d86…`)

- **Канон-судья готов:** `src/nn_robot/signal/ef_metrics.py` (CPU, без torch) — `zfam`/`book`(X5 caps
  8/5, RISK 0.004, event cost)/`partial_rank_ic`(SK, внутриклеточные ранги)/`sk_stats`(month-block bootstrap
  B=2000 seed 20261214 + placebo B=200 seed 20261213)/`bk_stats`(Д книги X5 vs blind `zfam(dyield)`)/`power_tables`
  (B=600 seed 20261213 + B=300 seed 20261215)/`sk_gate_power`/`oracle_and_caps`/`skill_money_curve` (60 повт.
  seed 20261215). Anchor S6 X5 **1-в-1** (3.035/−2.574/−16.007; V0 4.064/−4.408; trainval 1.913/−6.484).
- **Мощность:** Δ-book SD 0.290 → **MDE₈₀ 0.720** (q99 1.363); partial IC SD 0.040 → **MDE₈₀ 0.099** (q99
  внутриклеточный 0.092 / recheck4-глобальный 0.105 — SD/MDE равны, документально); контроль 0.289/0.718,
  IC 0.044/0.11; SK-гейт 50/90/99.4 %.
- **Позитив-контроль:** SK 0.703 (CI [0.673,0.736], LB>0), BK Δ **+1.2715** (CI [0.798,1.792]) = §0 «λ=0.7→+1.27».
- **Оракул/капы:** 7.694/7.087 (gap +4.66/+5.17); кап-связывание M1a 49.3 %/M1b 34.3 %; кривая 0.02→+0.219 …
  0.27→+0.611 train, trainval +0.963.
- **SF-DS2** (`reports/sf-ds2-20261215.{json,md}`, payload `ff07905b…`, parquet sha `606d00c4…`): M1a 574 verbatim
  E2DS2 + M1b **950/85 мес** (дивиденды 2014+, declared ≤ 2023-09-12) = train **1524**, **val/test 0/0**,
  train_only_ok, pit 0, lookahead_ok; факт «85 мес / 1524 соб.» vs оценка «~78 / ~1850» (оценка грубая).
- **Ранк-конвенция (важно для E1+):** SK-метрика и placebo — **внутри клетки** (он же probe_plan10/recheck2/3);
  probe_recheck4 (первичная мощность) ранжировал глобально — разница только в q99 null (0.105 vs 0.092),
  SD/MDE тождественны; обе величины в репорте.
- **Инварианты:** test не читался/не сжигался; цель/риск 0.4 %/сплит 70/15/15/геометрия frozen; живая торговля
  запрещена (G7/G8).

### E1 + E2 — итог (2026-12-16/17; теги `ef-E1-done` + `ef-E2-done`, EXP-20261217-001/-002,
### VER-20261217-001/-002 reduced 2/2 PASS, 0 BLOCKER; полный pytest 2021 passed, 1 skipped)

- **E1 = FAIL (fed: —):** каналы C1–C8 не дают навыка по канон-судье (`reports/ef-e1-20261216.{json,md}`,
  payload `5592860a…`; `scripts/diag/ef_e1_20261216.py`, `tests/test_ef_e1.py` 13). **C1** первый час
  SK 0.101 (CI 0.035..0.165, FDR q 0.032, placebo да) — проходит пре-рег, но **leak-check на `net_R_post11` =
  0.018 (LB≤0)** → «pre-reg PASS, но не tradable входом 11:00», не fed; C6 0.090 / C8 0.070 (placebo нет);
  C2 −0.035 / C3 −0.020 / C4 0.033 / C5 −0.061 / C7 0.048 — FAIL. **C1-cost (вход 11:00):** дрейф
  R−R_post11 mean +0.101 / med +0.057 / p90 +1.147 (первый час несёт движение); cost_R frozen 2.1 бп/σ.
  MEDIUM-трекеры для E3+ (не PIT): C7 фича на полном дне 10:00–18:45, C4/C8 as-of `d_ex` для M1b.
- **E2 = FAIL/kill ветки Stage A:** панельный pretrain + M2 не переносится (`reports/ef-e2-20261216.{json,md}`,
  payload `ebfc2899…`; `src/nn_robot/models/ef_panel.py`, `scripts/diag/ef_e2_20261216.py`,
  `tests/test_ef_e2.py` 14). **Transfer SK 0.0120** ≤ 0.03 (гейт §5) → kill; per-seed все <0; BK Δ −0.7449;
  panel-val IC ≈ −0.006..−0.008 при train +0.088 (переобучение без переноса); **M2-ablation Δ −0.0077**
  (M2 не помогает); M2 val Spearman 0.9996 = артефакт конструкции (R=−sign(V_sig)·ret/σ детерминированно
  выражается через входы), не навык. GPU RTX 5060 Ti bf16, peak 110 MB, canon ~1177 s; детерминизм ×2.
  MEDIUM-трекер для E3+: матч событий ≤ день входа −1 (у E2 — на `d_ex`, 816/868 после закрытия 5-дн окна).
- **Вывод:** информационный блокер подтверждён и для panel-pretrain (361k) + M2 + 8 каналов. Продукт-минимум =
  правило `dyield` + издержки + широта (X5, S6). **E3 — от GBDT/TabM, без panel-энкодера и без каналов**;
  PIT-дисциплина событий (матч ≤ день входа −1, фичи только до времени решения).

### E3 — итог (2026-12-17; тег `ef-E3-done`, EXP-20261217-003, VER-20261217-003 reduced 2/2 PASS; полный
### pytest 2041 passed, 1 skipped)

- **E3 = weak (нет навыка; решение владельцу по пре-регу):** FoundryNet на GBDT/TabM без panel-энкодера и без
  каналов (`reports/ef-e3-20261217.{json,md}`, payload `f68b2070…`; `src/nn_robot/models/ef_net.py`,
  `scripts/diag/ef_e3_20261217.py`, `tests/test_ef_e3.py` 17). 6 конфигов × 5 сидов × CPCV-6, purge 21, 300
  эпох, AMEND E3-1 (двухстадийный остаток E1-verbatim + исключение `dividend_net` из X при rank-IC гейте +
  ns-fix утечки времени). OOF 1292.
- **Результаты:** max SK **0.0738** (`tabm_mse_no_adapt`, CI [0.002, 0.141] LB>0, но point < 0.10, placebo
  0.0738 < q99 0.0843, q_bh 0.239 — не прошёл гейт/FDR); **первичный `tabm_spop` = 0.0193** (механизм
  Stage B+C не лучше MSE); gbdt_mse 0.0000 (константа — на остатке структуры нет); fold-сигнал no_adapt
  передний (+0.240 → −0.014, regime-специфичный). **FDR rejected = [];** BK max +0.225 (MDE 0.720 — не значим);
  калибровка primary +0.095 (ok). GPU RTX 5060 Ti bf16, peak 100 MB, canon ~1158 s; детерминизм ×2.
- **Вывод:** последний форм-фактор (per-event GBDT/TabM на полном PIT-наборе) не даёт навыка сверх правила
  dyield — **третье независимое подтверждение информационной стены** (после E1 каналы, E2 panel-pretrain).
  Механизм обучения (listwise/SPO+/FiLM) снова не помогает (проблема — в информации фич). **Гейты E4
  недостижимы** (SK ≥ 0.25 / BK ≥ +0.30 при max 0.074/+0.225) → формальный E4/E5 гарантированно FAIL.
  Продукт-минимум = правило `dyield` + издержки + широта (**X5, S6**); G-FREQ-конфликт (X5 = 13 сделок/мес
  > 10) — ADR владельцу до S7. **Вердикт «weak» ⇒ решение владельцу** (закрыть EVENT-FOUNDRY / иной путь).
  test не читался; frozen не тронуты; цель/риск 0.4 %/сплит/геометрия не менялись; живая торговля запрещена.

## Предыдущий план (закрыт S6 PASS 2026-12-15): [PLAN-20261213j «SIGNAL-FORGE»](research/PLAN-20261213j-signal-forge.md)

**Промпт исполнителю: [PROMPT-20261213j-short](research/PROMPT-20261213j-short.md).**
**Решение: [ADR-0033](decisions/ADR-0033-signal-forge-ranking-object.md).**

**S0b (2026-12-13, перепроверка):** обучение SF-Net — **безусловная волна S4** (S1 её не отменяет);
гейт модели = **Δ книги к `dyield` ≥ +0.15 %/мес с bootstrap CI LB > 0**, а **не IC**.
Измерено: blind `dyield` 1.107 %/мес на E2DS2 (34 OOF-мес, per-event cost), ridge-остаток +0.087
CI [−0.093,+0.275], GBDT-остаток +0.120 CI [−0.063,+0.319], GBDT-на-R −0.326, оракул 2.297 (+1.189
CI [+0.634,+1.838]); ridge IC 0.248 при книге **хуже** правила (1.312–1.421 vs 1.528 на daily-пуле).
Отчёты: `reports/sf-readiness-20261213.json`, `reports/sf-path-probe-20261213.json`.

**Почему сменился объект (числа, `test` не читался):** гейт F3 `LB(EV̂)₉₀ ≥ 0.72` при `q = 1.4086`
требует `EV̂ ≥ 2.1286`, max `EV̂ = 0.3998` ⇒ **гейт пуст для любой модели** (сигнал есть: слепой Q5
на val n=32/**+0.7765R**/hit 0.625). Замер S0 (`reports/plan-signal-forge-20261213.json`, sha
`65F0FCB6…279FA0`): **n_eff = 6.906 сделок/мес** при капе ≤10 ⇒ нужен EV **1.0548R**; **потолок M1
оракулом = 2.017 %/мес (6.17 %/кв)** при измеренных издержках и **2.577 (7.93 %/кв)** при 2.1 бп
⇒ одним M1 цель 9 %/кв не набирается даже при идеальном ранжировании. **Целевая конфигурация:
M1a-модель (1.1–1.7 %/мес, измерено) + ≥1.2 %/мес из других семейств при `cost_R ≤ 0.069σ`.**
Широта (`reports/plan-family-supply-20261213.json`, sha `5F8DC395…50E5`): M1a 13.33/мес,
**M1b announcement 822/11.42** (эффект ЛОНГ: +0.142σ 1д, +0.574σ 5д), M1c 12.53,
M2 94.7 тыс (EV 0.0078R → контекст), опционы 25 618 parquet; панель 457 329 строк / 253 имени.

**Волны:** **S0/S0b** ✅ → **S1 channel screen** (K1 имя/история, K2 микроструктура дня входа, K3
кросс-секция, K4 опционы; гейт Δ ≥ +0.10…+0.15, CI LB>0) ∥ **S1b family screen** (mean n ≥25/кв ∧
median ≥20/кв; net R ≥0.30; placebo p≤0.01; FDR) ∥ **S2 cost ladder** (медиана `cost_R ≤ 0.069σ`) →
**S3 SF-DS1** → **S4 SF-Net (безусловно)** → **S5 ensemble/allocator** (book ≥ 2.914 %/мес, p5 ≥ −3 %) →
**S6 один `test`**. Git: каждая волна — `pytest` exit 0 + commit + tag `sf-S<n>-done` + push origin
wip/lp-net --tags + STATE/NEXT/journal/TRIALS (пре-рег ДО прогона).

**S0c/S0d/S0e/S0f (2026-12-13/14) — статусы в STATE (обновл. 28–31):** недельное движение частотно,
но направление ценовыми фичами не ловится (лифт 0.68–1.25 ≪ 2.40–2.82); управление S0f поднимает
hit 42.4→45.0 % и срезает хвост p5 −3.24 %, но blind-вход ≈ 0; часовой цикл S0e — диспетчер (cost_R
акций 0.331 ≫ 0.069), не альфа.

**S1e (2026-12-14, KILL; тег `sf-S1e-done`):** фильтры входа поверх недельной позиции —
`reports/sf-s1e-20261214.{json,md}` (payload `18754ba3…`, RERUN байт-идентичен, детерминизм ×2,
seed 20261214; движок `src/nn_robot/signal/s1e.py` committed `3492fe9`, вход 09:59, H=10 managed
half@+1R/BE/rest@+3R, cost_R 0.075, топ-10/мес книга, 0-fill 76 мес). Все фильтры **Δ < 0**:
F1 (M1b long) n308 Δ **−0.7418** [LB −1.127, p>0 0.0005] hit 0.38; F2 (M1a short) n280 Δ **−0.3388**
[LB −0.732] hit 0.44; F3 (price) n910 Δ **−0.4063** [LB −0.828] hit 0.49 (placebo 0.065); F4 GBDT не
запускался (`run:false`, F1–F3 не прошли); placebo p>0.01, FDR q 0.195–0.395. F0 blind n 68 811,
книга **+0.2993 %/мес** (value-тильт топ-10, не альфа), p5 −2.455. **Material-фикс:** co-clearing дубли
`(secid,d_ex)` (LKOH/CHMF/MAGN/EUTR) → точные дубль-сделки F1=13/F2=6 дропнуты детерминированно
(`n_dup_dropped_F1/F2`); аудит test 125 931 строки маски / **0 в агрегатах**. **Kill → книга =
события F2+F1** (n 588, hit 0.4065, **−0.4197 %/мес**, p5 −2.1397, Δ −0.719 [LB −1.104]);
диспетчер/управление сохраняются. Капитал/ГО: 8 %×3 = 24 % < 35 % → `go_ok:true`,
est_concurrency_top10 4.76. **Следующее:** S2 cost-ladder → S3 SF-DS1 → S4 SF-Net (безусловно) →
S5 ensemble/allocator → S6 один `test`.

**S1 (2026-12-14, FAIL; тег `sf-S1-done`):** channel screen K1–K4 —
`reports/sf-s1-20261214.{json,md}` (payload `e88ea0b6…`, RERUN байт-идентичен, детерминизм ×2,
seed 20261214; E2DS2 574/210, test-строк 0, дублей 17 сохранены, secid 138; двухстадийный OOF
6 месяц-блоков, purge 21д, остаток `z(net_R)−b1·z(dyield)`, скор `dy_z+w·pz`, топ-10/мес,
month-block bootstrap B=2000 seed-per-channel). **Гейт волны (Δ ≥ +0.15 ∧ LB>0): FAIL у всех** —
K1 (EB имя/история) n458 Δ **−0.138** [−0.277,−0.002] (share 0.711 PASS, но Δ нет); K2 (1m аукцион)
n482 Δ **+0.001** [−0.239,+0.257]; K3 (day cross-section) n482 Δ **+0.048** [−0.099,+0.219];
K4 (O_* IV/skew) n482 Δ **−0.074** [−0.170,+0.006] **coverage-limited** (15<30, 21 всего, 4 secid).
**`fed_to_s4=[]`** — в S4 не подаётся; **S4 (SF-Net) — безусловна** (входы S1 не выбирают).
Report-only: resid-IC 0.061/0.1631/0.1354/−0.0569 (IC не гейт); flat_0.069 повторяет направление.
Blind-база 1.107–1.160 %/мес, p5 −2.591. Audit: test 0; n_skipped_no_0959 169. pytest 1906 passed.
**Чтение:** дешёвые каналы (имя/история, 1m-аукцион, day-агрегаты, IV/skew на недопокрытии) не дают Δ
к правилу `dyield` на E2DS2-остатке; продукт-минимум = dyield + издержки + широта; S4 обучение идёт
безусловно. EXP-20261214-002; VER-20261214-002 закрыт 2/2 PASS (A1 байт-репро + A2 слепое ревью,
0 BLOCKER / 1 MEDIUM M1 merge-инфляция K2–K4 — вердикт не влияет / 4 LOW).

**S2 (2026-12-14, `futures-only`; тег `sf-S2-done`):** cost-ladder per-event `cost_R` по каналам
исполнения — `reports/sf-s2-20261214.{json,md}` (payload `5fa0e236…`, RERUN байт-идентичен, детерминизм
×2, без RNG; E2DS2 574/210, test-строк 0, дублей 17 сохранены, secid 138; пре-рег T-20261214-38,
гейт = PLAN строка 482, **только по издержкам**, IC/Δ книги не гейт: на Q5∧capacity `median ≤ 0.069σ ∧
p90 ≤ 0.10σ` → pass, `median > 0.10σ` → kill). **Каналы (med/p90 / вердикт, rate/мес):** `_fut`
(2.1 бп/σ) n156 **0.01241/0.02384 → PASS** (5.03); `_auc` (оба принта 2C) n26 **0.07295/0.12621 →
PARTIAL** (2.17, n_skipped_capacity 93); `_0959` (2C+1h, вход 09:59) n135 **0.10829/0.22853 → KILL**
(4.35); `_1845` (2C+1h, выход 18:45) n124 **0.10677/0.20562 → KILL** (4.0); `cont` (2C+2h, E1 verbatim)
n156 **0.16911/0.50323 → KILL** (5.03). wave_gate passed `['_fut']`/partial `['_auc']`/killed
`['_0959','_1845','cont']`, futures_only true. Ladder-hits: cont 0.2133; _0959/_1845/_auc 0.1118 (auc
краем); `_fut` 0.069 и 0.0106; stress ×1.5 сохраняет порядок. Audit: test 0; cont_recompute vs
E2DS2 cost_R diff 0.0 (780 costed); n_q5 156. pytest 1906 passed. **Чтение:** S3/SF-DS1 и S4/SF-Net —
на **фьючерсной cost-ноге** (2.1 бп); акционные непрерывные/сегментные каналы на Q5-событиях не
торгуемы под 0.069σ (подтверждает F1-KILL аукционного пути M1 и S0e/S0f); S4 безусловна. EXP-20261214-003;
VER-20261214-003 ЗАКРЫТ (reduced-scope 2/2 — A1+A2 PASS). **Следующее:** S3 SF-DS1 (на фьючерсной ноге) →
S4 SF-Net (безусловно) → S5 decision/ensemble → S6 allocator/DD → S7 один `test`.

**S3 (2026-12-14, PASS; тег `sf-S3-done`):** единый событийный датасет **SF-DS1** (M1a+M1b) —
`scripts/diag/sf_ds1_20261214.py` + `tests/test_sf_ds1.py` (7 passed) →
`reports/sf-ds1-20261214.{json,md}` (payload `71bab0fc…`, parquet `130A8DE7…`, RERUN байт-идентичен,
детерминизм ×2, без RNG; пре-рег T-20261214-39). **M1a** = E2DS2 verbatim (ex-date short, 574/210,
test-строк 0, `cost_R_stock` сохранён) + **M1b** = объявление дивидендов (long 5д, event-day первый
panel-день ≥ declared, σ readiness ddof=1, дропы → kept 1147 = 622/230/295-аудит); артефакт
**1636 = train 1196/val 440**; cost `0.00021/σ` (futures-нога S2). **Гейт: `test_events_in_aggregates`
0 ✓, `pit_flagged_rows` 0 ✓, `lookahead_ok` true ✓**; M1b rate **11.83/мес**, secid 159, месяцы 72;
σ-аудит median 0.0 / max 1.748992 (35 clip-строк; рабочая σ = канон E2DS2). pytest **1913 passed exit 0**.
VER-20261214-004 ЗАКРЫТ reduced-scope 2/2 (A1 байт-репро PASS + A2 слепое ревью PASS, **0 BLOCKER /**
1 MEDIUM латентный `_ex_date_after` (диагностическая `d_ex` M1b, трекер) / 1 LOW `lookahead_ok`-константа**).
**Следующее — S4 SF-Net (обучение, БЕЗУСЛОВНО):** вход `data/processed/sf_ds1/RUN-20261214-164954-sfds1/sf_ds1.parquet`
(1636 строк train/val); гейт модели = **Δ книги к `dyield` ≥ +0.15 %/мес с блочным bootstrap CI LB > 0**
(S0b, не IC); дальше S5 decision/ensemble → S6 allocator/DD → S7 один `test`.

**S4 SF-Net (2026-12-14, KILL; тег `sf-S4-done`):** безусловная волна — пре-рег T-20261214-40
(AMEND A1 входной фильтр `0.003<dyield<0.20` → 1560 = 1143/417; AMEND A2 `ret_d` исключён → d=17 =
15 числовых + 2 family one-hot). `src/nn_robot/models/sf_net.py` + `scripts/diag/sf_s4_20261214.py`
(verbatim S1: двухстадийный OOF `y=z(net_R)`, `b1=dot(y,dy)/dot(dy,dy)`, `res=y−b1·dy`, 6 expanding
month-блоков, purge 21д, блок 0 skip; Arch-A MLP/B feature-attn ×2; 5 сидов {7,11,15,19,23}; первичный =
Arch-A 5-сид. ensemble mean БЕЗ best-of-N; full-batch 400 эпох, Adam 1e-3 wd 1e-4, MSE+0.5·hinge,
AMP bf16, det-algos, `require_cuda`) + `tests/test_sf_s4.py` (14, вкл. leak-guard `|corr(фича,R)|<0.5`).
Канон `reports/sf-s4-20261214.{json,md}` (payload `0fc7005424…`, run_dir `RUN-s4-79a57e6`), **RERUN
байт-идентичен (×2), A1 свежий прогон (×3)**. **Первичный (train-OOF, event_cost): Δ +0.109 %/мес,
CI95 [−0.386,+0.679] → CI LB ≤ 0 → KILL**; книга 3.114 vs blind 3.005; resid_ic 0.0777; placebo real
0.109 < q99 0.2723; гейт-биты 2/5 (только frozen-инварианты); w-ladder в шуме; trainval report-only
(Arch-A +0.238 LB≤0 / Arch-B seed11 +0.549 / combined10 +0.165 LB−0.334); аудит n_kept 1560, secid 138,
month_train 48, test 0/0, d_in 17. pytest **1927 passed exit 0**. VER-20261214-005 ЗАКРЫТ reduced-scope
2/2 (A1 байт-репро + A2 слепое ревью 13/13, 0 BLOCKER / 0 MEDIUM / 2 LOW non-material). **Чтение:
SIGNAL-FORGE KILL-семейство (S1/S2/S4) — нелинейный ранкер Δ≈0 над правилом `dyield`; NN не деплоится;
продукт по умолчанию = правило `dyield` + издержки (futures-нога 2.1 бп) + широта; `fed_to_s4=[]`.**
**Следующее — S5 decision/ensemble** (S4-KILL: продукт = правило + издержки + широта) → S6
allocator/DD → S7 один `test`.

**S5 breadth-book (2026-12-14, REDUCE; тег `sf-S5-done`):** книга продукта по умолчанию
(правило `dyield` + futures-нога 2.1 бп + широта M1a short ex-date + M1b long 5д) — НЕ NN.
Пре-рег T-20261214-41 в TRIALS ДО прогонов. `scripts/diag/sf_s5_20261214.py` (verbatim S4-функции без
импорта `sf_net`; + семейные книги, combined union→NaN→0, стоп floor −3.0, corr, CI B=2000 seed
20261214, placebo B=200 seed 20261213, gate-bits) + `tests/test_sf_s5.py` (16) → `reports/sf-s5-20261214.{json,md}`
(payload `37b04082…`, git `7faf0d1`, RERUN байт-идентичен — детерминизм ×2, A1 свежий прогон ×3; CPU-only).
**Продукт:** топ-10/мес × RISK 0.004 × 100 по месячному `z(dyield)` внутри family×месяц (M1a-short/M1b-long,
направление в R); combined = сумма семей; cost event (гейт) / flat_0.069 (report); scope train (гейт) +
trainval (report). **Гейт 3 primary (train combined %/мес): mean 4.064 ≥ 2.914 ✓ / raw p5 −4.408 ≥ −3.0 ✗ /
worst со стопом floor −3.0 → −3.0 ✓ → n_primary_true 2/3 → REDUCE** (снижение риска/широты, не подгонка).
Supporting: corr(train) 0.326 ✗(≤0.3), both>0 ✓, CI [2.253,5.996] LB>0 ✓, placebo 4.064 ≥ q99 3.8529 ✓.
Книги (event): M1a 1.28/−2.872; M1b 2.784/−5.607; combined 4.064/−4.408/worst −13.529 (стоп −3.0);
flat (report) 3.764/−4.855. trainval (report): combined 2.611/−6.901, corr 0.195, CI [0.977,4.3],
placebo 2.6105 ≥ 2.5297; M1a 1.243/−2.539; M1b 1.368/−7.604. Аудит: 1560 = 1143/417 (drops le 63/ge 13),
n_secid 138, n_month_train 48, test 0/0, pit_flagged_rows 0, lookahead_ok true. pytest **1943 passed exit 0**.
VER-20261214-006 ЗАКРЫТ reduced-scope 2/2 PASS (A1 байт-репро + независимый пересчёт max|Δ|=0.000; A2 слепое
ревью 8/8, 0 BLOCKER / 0 MEDIUM / 3 LOW non-material — LOW-1 `month`-колонка frozen sf_ds1 → трекер данных).
EXP-20261214-006; TRIALS T-20261214-41 выполнено (REDUCE). **Чтение:** mean выше цели (диверсификация
M1a+M1b), но train-p5 −4.408 (2×топ-10 = 8 % нотионала/мес) и corr 0.326 — шире лимита −3 %/corr ≤0.3.
**Следующее — S6 allocator/DD** (учёт хвоста/размера семей, снижение риска/широты) → S7 один `test`.
test не читался/не сжигался (0 test-строк); frozen (sf_ds1/events_e2/1m/O/v1/dividends raw/панель) не
тронуты; цель/риск 0.4 %/сплит 70/15/15/геометрия не менялись; живая торговля запрещена (G7/G8).

**S6 allocator/DD (2026-12-15, PASS; тег `sf-S6-done`):** REDUCE-реализация S5 — распределение месячного
риск-бюджета (cap/семейство/месяц) + честный DD-контур (месячный стоп −3 %, envelope raw/stopped).
Per-trade риск RISK=0.004 frozen; меняется только широта. Пре-рег T-20261214-42 в TRIALS ДО прогонов.
`scripts/diag/sf_s6_20261214.py` (verbatim S5-функции без импорта `sf_net`, CPU-only, sys.path-fix) +
`tests/test_sf_s6.py` (24) → `reports/sf-s6-20261214.{json,md}` (payload `24195f2c…`, git `38a60a4`, канон+
RERUN+RERUN2+A1-репро байт-идентичны — детерминизм ×3/×4). **Аллокатор:** клетка (cap_M1a, cap_M1b),
сколько топ-событий семьи в месячной книге по `z(dyield)` внутри семьи (направление в R); combined =
union+NaN→0; номинал %/мес = (cap_a+cap_b)·0.004·100. Решётка: V0(10,10)=8.0 якорь (в отбор НЕ входит) +
X1..X6 (7.2/7.2/6.4/6.0/5.2/4.0). **Правило (train primary):** PASS-клетка = X1..X6 с
`mean≥2.914 ∧ raw p5≥−3 ∧ worst со стопом≥−3`; min номинал, tie → выше raw p5; V0 вне; никакого post-hoc.
**Выбрана X5 (8,5), номинал 5.2 %/мес** (n_pass 4 {X2,X3,X4,X5}; X6 mean 2.808 < 2.914; X1 raw p5 −4.899).
**Гейт X5 (train, 3 primary ⇒ PASS): mean 3.035 ✓ / raw p5 −2.574 ✓ / worst со стопом −3.0 ✓; corr 0.180 ≤ 0.3 ✓,
both>0 ✓, CI [1.578,4.481] LB>0 ✓, placebo 3.0350 vs q99 3.0416 ✗ (supporting, честно); DD raw −17.814 /
stopped −4.806; P(мес<−3 %)=0.0417.** Решётка train (mean/p5/corr): V0 4.064/−4.408/0.326; X1 3.928/−4.899/0.373;
X2 3.810/−1.853/0.335; X3 3.674/−2.383/0.376; X4 3.171/−1.853/0.141; X5 3.035/−2.574/0.180; X6 2.808/−3.221/0.155.
trainval (report-only, X5): mean 1.913 < 2.914, p5 −6.484, DD raw −41.084/stopped −18.47, CI [0.62,3.207],
placebo 1.9126 < q99 2.2309. Аудит: 1560 = 1143/417, n_secid 138, n_month_train 48, test 0/0, lookahead_ok true.
pytest **1967 passed exit 0**. VER-20261214-007 ЗАКРЫТ reduced-scope 2/2 PASS (A1 байт-репро payload 1-в-1 +
независимый пересчёт selection/гейта/DD 9/9 до 3 знаков; A2 слепое ревью 7/7, 0 BLOCKER / 0 MEDIUM / 3 LOW
non-material). EXP-20261214-007; TRIALS T-20261214-42 выполнено (PASS). **Чтение:** REDUCE сработал — снижение
широты (8→8/5) выводит raw p5 из −4.408 в −2.574 при mean 3.035 ≥ 2.914 и primary 3/3 ⇒ **S6 PASS — продукт =
выбранный аллокатор X5 (cap_M1a 8 / cap_M1b 5, номинал 5.2 %/мес) заморожен для S7 — один `test`**. Honest
caveat: supporting placebo X5 False на волосок, trainval mean 1.913 < 2.914 (report-only).
**Следующее — S7 один `test`** (судья §7 Book-гейт на test; PASS → frozen+deploy+live G7/G8, FAIL → test
сжигается/развилка; согласование с владельцем перед запуском S7; полная 3×2 — только при кандидате/merge в
`main`). test не читался/не сжигался (0 test-строк); frozen (sf_ds1/events_e2/1m/O/v1/dividends raw/панель) не
тронуты; цель/риск 0.4 %/сплит 70/15/15/геометрия не менялись; живая торговля запрещена (G7/G8) до S7 PASS.

## Предыдущий план (superseded 2026-12-13 в части объекта/гейтов): [PLAN-20261211i «FORCED-FLOW»](research/PLAN-20261211i-forced-flow.md)


**Промпт исполнителю: [PROMPT-20261211i-forced-flow](research/PROMPT-20261211i-forced-flow.md)**
(короткая версия: [PROMPT-20261211i-short](research/PROMPT-20261211i-short.md)).
**Решение: [ADR-0032](../decisions/ADR-0032-forced-flow-mechanism-portfolio.md).** Pre-reg: T-20261211-20…26.

**Закон цели (не пересматривать):** 2.914 %/мес = 10 сделок × 0.4 % × EV_R ⇒ **EV_R ≥ 0.7285**;
`cost_R = c0/σ` ⇒ при Q5 (R_gross **0.7892**) нужно **cost_R ≤ 0.069σ ≈ 13.7 бп** round-trip.

**Что измерено (2026-12-11, train/val, дедуп → 767 событий, 11.98/мес):** Q5 R **0.789** [0.547;1.047],
hit **0.734**; cost 0.2133σ → net **0.576**; cost 0.10 → 0.689; cost 0.05 → **0.739**; событий/мес с
net ≥0.72: **3.36 / 3.70 / 3.88**; blind-книга top-10 = **1.134 %/мес** (нужно 2.914), p5 −2.69 %,
worst −5.65 %; **общность риска 0.7097** (ANOVA R²); принт **18:45 = аукцион (91.7 % дней `high==low`,
1.11 % объёма дня, медиана 0.21 %)**, принт **09:59 = аукцион открытия (85.6 %)**, 10:00 — не аукцион;
опционы — **48 722 696 строк / 13 активов × 1970 дней**; **покупка данных исключена** (§3 плана).
Отчёты: `reports/plan-ev-budget-20261211.json`, `reports/plan-verify-20261211.json`.

**Волны:** **F0 контроли/остаток/`EV_max` — ЗАКРЫТ FAIL (`ff-F0-done`, EXP-20261211-001, payoff: Q5 y
**0.6209** [0.3341, 1.0619] реальный и событийный, factor-kill 0.0239; но n(EV_max≥0.72)=**2.8/мес < 6.0** →
дерево §8: **«M1 закрыт числом; бюджет в M2/M3»**) → **F6-широта M2/M3 паспорта — ЗАКРЫТА
(`ff-F6-done`, EXP-20261211-002): **M2 PASS (аукцион 18:45, `require_hl_equal` фикс: z 3.5602,
CI [0.0044,0.0155] LB>0, corr(M1) −0.1163)** — кандидат в портфель (нога F1); **M3 FAIL
(экспирация/ролл: z −0.3581, CI ∋ 0 — закрыт числом)** → **F1 аукционная cost-модель —
ЗАКРЫТА KILL (`ff-F1-done` + `ff-F1-verified`, EXP-20261211-003, VER-20261211-003 2/2 PASS):
канон `reports/ff-f1-RUN-20261211-203548-7a29b6d.{json,md}` payload `0d80c664…` (RERUN `204049`
байт-идентичен; A1-репро `210412-21ff4ca` равнозначен; фреймы `b8525577…`/`b4125e5d…`),
`src/nn_robot/backtest/auction_cost.py` + `scripts/auction_cost.py` + `configs/auction_cost.yaml` +
`tests/test_auction_cost.py` (21; pytest **1853 passed exit 0**). **kill_1 True (mean cost_R 0.11182σ
> 0.10σ)**, cost_bit False (median 0.10064σ / p90 0.16732σ, Q5∧capacity n=26), rate_bit False
(3.37/мес < 6, n_pass_capacity 118); аукционный вход/выход M1 (09:59/18:45, per-event E1-identical cost)
на торгуемом размере НЕ дешевле непрерывного (фильтр ёмкости оставляет из Q5 26 событий; σ-ярус ≥3 %
→ n=1); **аукционный путь M1 закрыт, бюджет → M2/M3; M1 в книге — непрерывной формой E1
(Q5 net R 0.558/hit 0.679, уже измерено)**; audit test 293/0; test не сжигался) → **F2 implied-prior —
ЗАКРЫТ KILL (`ff-F2-done` + `ff-F2-verified`, EXP-20261211-004, VER-20261211-004 2/2 PASS):
канон `reports/ff-f2-RUN-20261212-010940-9b727b2.{json,md}` payload `8b1aa42dedc2e918…` (RERUN `012235`
байт-идентичен; фреймы `5fe5b02d…`/`6e567cd6…`); `src/nn_robot/data/options_implied.py` +
`src/nn_robot/backtest/implied_prior.py` + `scripts/ff_f2.py` + `configs/ff_f2.yaml` +
`tests/test_options_implied.py` (22; pytest **1875 passed exit 0**). Фикс измерения (pre-canon guard):
yield-cap `|D̂/S| ≤ 1.0` убрал dual price-scale garbage (D̂ −46k..−62k) → per-event D̂ sane
(SBRF 2024 +33.84 ✓); **ΔEV −0.23289 [CI −1.661,+1.362] < kill 0.05 → KILL** (consensus-фильтр ухудшает
книгу −0.506 vs −0.273); R²-бит 0.413 формально ≥0.20, но неинформативен (n=8=7 уник.×2 имени,
r2_dhat_fund 0.028, LOO [0.331,0.925], общий spot-масштаб) → защита от ложного PASS в EXP §5;
**implied-нога выключена**; audit test 293/0; test не сжигался) →
**F3 структурная модель на GPU — ЗАКРЫТ честным BLOCKED** (fail-closed, `ff-F3-done` + `ff-F3-verified`,
EXP-20261211-005, MDL-20261213-001, VER-20261213-001 **reduced-scope 2/2 PASS (A1+A2)**): канон
`reports/ff-f3-RUN-20261213-094126-f50fac6.{json,md}` payload **`c4be12da2f937b6b…`** (RERUN ×2
`121648`/`165048` + A1 `193432` — payload и фреймы `val_selected bb5f7b83…/config_table 5214940c…/
val_pred 65762de5…` **байт-идентичны**, детерминизм ×3, все на `f50fac6`; pytest 17 passed, exit 0).
CPCV-6 непуст (n_oof=463, best seed15/enc 0.0964R), но conformal-селекция `LB(EV̂) 90 % ≥ 0.72`
(q=1.4086) **не выбрала ни одного val-события** (`n_eligible_val=0/210`) → realized n=0, coverage 0.0<0.6
→ **BLOCKED**; max EV̂ 0.3998 ⇒ max LB −1.0088 (потолок модели ниже порога арифметически); модель
несмещена OOF (0.1201 vs 0.0964), не дегенеративна; ECE 0.1937/Brier 0.2560; **A0 (слепой Q5) n=32/
+0.7765R/hit 0.625**; audit test 293/0, n_val_in_trunk 0, n_val_in_cfgsel 0, aux_leak_trained 0.
**Модельный канал отбора M1 даёт пустой портфель → F3-модель НЕ финансирует F4/F5 через свой канал.**
M1 в книге остаётся в непрерывной форме E1.
**Следующий шаг:** консолидация портфеля — **M1-E1 (непрерывная форма, Q5 net R 0.558/hit 0.679) +
M2-нога (аукцион закрытия 18:45, PASS F6, corr(M1) −0.1163)** как кандидат книги; F4 аллокатор/DD
(`net ≥2.0 %/мес`, `DD p5 ≥ −3 %`, corr(M1,M2)≤0.3) и F5 один `test` — **только при новом кандидате
(новый информационный вход: W3 forward-сбор ADR-0022 фоном; или развилка владельцу: пере-таргет /
другой класс сделки)**.
**Канон F0:** `reports/ff-f0-RUN-20261211-112752-0adeadc.{json,md}` (payload `8e654708…`, git `0adeadc`);
фреймы gitignored; pytest **1832 passed exit 0**; test не читался (293/0).
**Канон F6:** `reports/ff-F6-M2M3-RUN-20261211-160619-7a2c986.{json,md}` (payload `690dbc06…`, HEAD `7a2c986`;
RERUN `160937-7a2c986` байт-идентичен; пре-fix wideset канон `145056-80d4a4f` payload `536566e6…` —
superseded, история); `src/nn_robot/data/ff_mechanisms.py` + `scripts/ff_f6.py` +
`configs/ff_mechanisms.yaml` (`m2.require_hl_equal: true`) + `tests/test_ff_mechanisms.py` (14;
pytest **1832 passed exit 0**); audit test 19 625/0 (эра-эффект: test auction-доля 0.5821); test не сжигался.
**Следующий шаг (по дереву §8 после F1-KILL): F2 implied-prior из опционов** (T-20261211-22) — вторая
нога ансамбля FORCED-FLOW: риск-нейтральная мера/подмножество событий с опционным покрытием
(лейк 48 722 696 строк / 13 активов × 1970 дн), гейт **ΔEV ≥ +0.10R** на опционном подмножестве
без потери частоты M2-ноги; corr-повтор M1↔M2 (измерено −0.1163) — в F4. M1-нога в книге — в
непрерывной форме E1 (Q5 net 0.558). M3 не финансируется; M5 (halt) — следующий кандидат широты.

**Git (обязательно):** после каждой волны `commit + tag ff-F<n>-done + push origin wip/lp-net --tags`;
плюс `reports/`, EXP, строка TRIALS (до прогона), `STATE.md`, `NEXT.md`, `journal/`, `run.json`.
Запуск только через `.\scripts\run.ps1` (в PATH чужой venv — зафиксировано 2026-12-11).

## Предыдущий план (superseded 2026-12-11 в части объекта): [PLAN-20261210h-event-first](research/PLAN-20261210h-event-first.md)


**Промпт исполнителю: [PROMPT-20261210h-event-first](research/PROMPT-20261210h-event-first.md)**
(короткая версия: [PROMPT-20261210h-short](research/PROMPT-20261210h-short.md)).
**План v2 «EV-FIRST» — полный и автономный** (волны E0–E4 + L0–L4, гейты, команды, дерево решений,
график, git-протокол, DoD — всё в файле; вопросы владельцу запрещены кроме 4 триггеров).
**Причина смены:** перепроверка нашла материальную ошибку — экс-дата MOEX = **`last_buy_date` + 1 день**
(гэп −3.69 % против +0.25 % на `record_date`); числа плана g **отозваны** ([ADR-0030](../decisions/ADR-0030-plan-v2-event-first.md),
[отчёт](../reports/verify-events-LPNET-20261210.md)).

**Канонические числа (791 событие train/val, `test` исключён, 10.5/мес):** слепой шорт
`open(d_ex)→close(d_ex)` — **R 0.362 / hit 0.607** (train 0.322 / 0.624, val 0.469 / 0.562);
квинтили yield: Q2 0.069R → **Q5 (10.7 %) R 0.776 [CI95 0.526…1.026], hit 0.731**
(train 0.757 / 0.762, **val 0.844 / 0.618**), **placebo p = 0.002**. Честно: hit_val 0.618 < 0.70 ⇒
цель по hit не достигнута, достигнут EV — этот разрыв закрывает модель в E2.
**Гейт E2:** OOF `hit ≥0.70 ∧ EV ≥0.72R ∧ n ≥100 ∧ ECE ≤0.05 ∧ CI LB(EV) > 0.30 ∧ Δ к слепому ≥ +0.10R`
∧ placebo q99. **E3:** 8–10 сделок/мес, DD p5 ≥ −3 %, net ≥ 2.0 %/мес.
**Реверс (1m) — второй контур:** short-only EV max 0.275R (hit 0.738), long ≈ монетка, книга IR 0.276
(placebo p<0.005, но t = 1.47 за 32 мес) → L0 EV1-стор → L1 леджер на T1 (net@3 0.261) →
L2 стоимость/широта (IR_p ≥ 0.33) → L3 LP-Net (Δ ≥ +0.15) → **L4 один `test`**.

**E0 ЗАКРЫТ PASS (`ev-E0-done`, EXP-20261210-002, TRIALS T-20261210-08, VER-20261210-001):**
`src/nn_robot/data/events.py` + `scripts/events_ledger.py` + `configs/events.yaml` + `tests/test_events.py`
(31 passed; полный pytest exit 0). Канон **784 train/val воспроизведён field-for-field** (reconcile PASS,
issues 0; против committed `reports/verify-events-LPNET-20261210.json`): n_raw 1157 {train 628, val 236,
test 293 (audit 0 в агрегатах)}; фильтр `0.3 %<yield<20 %` 864→784; **все R 0.362 / hit 0.607**;
**Q5 (10.72 %) R 0.776 [0.526..1.026] / hit 0.731**; Spearman 0.1403; **placebo p 0.002 / q95 0.623**;
mean gap d_ex −1.14 %. Дубликаты `(secid,d_ex)`: 16 co-clearing (легитимные разные дивиденды) + 1 истинный
дубль лейка (AQUA) — канон БЕЗ дедупликации. **Реконсилиация 791→784 (честно):** канон = 784; «791» —
счёт отозванного record-date-диагностика `div_trainval.py` (superseded). Record-date audit (справочно):
gap_rd −1.19 % ≈ гэп d_ex (rd==d_ex 699/784), НЕ воспроизводит «+0.25 %». Детерминизм `events.parquet`
sha `1e77e246…` ×2 байт-идентичен (ключ — row-order лейка без сортировки; сортировка ломает CI/placebo).
test не тронут; frozen не изменены; живая торговля запрещена (G7/G8).
**E1 ЗАКРЫТ PASS (`ev-E1-done`, EXP-20261210-003, TRIALS T-20261210-09, VER-20261210-002 2/2 PASS):**
`src/nn_robot/data/event_baseline.py` + `scripts/event_baseline.py` + `configs/event_baseline.yaml` +
`tests/test_event_baseline.py` (13 passed; полный pytest **1755 passed exit 0**). Отчёт
`reports/event-baseline-E1-RUN-20261210-192322-4d4c39a.{json,md}` (payload `618e9577…`).
**Baseline PASS 1-в-1** (re-computed из frozen-входов через `events.compute_events`): R **0.362** /
hit **0.607** (train 0.322/0.624, val 0.469/0.562) в ±0.02; 784 события (574/210); audit test 293/0.
**Издержки** (2×0.05 % + 2×Roll-PIT 1m, НДФЛ отдельно): 780/784 costed, спред round-trip mean **27.47 бп**
(med 12.07/p95 93.12); net **R 0.151 / hit 0.533**; **Q5 (10.72 %) net R 0.558 / hit 0.679**
(train 0.697 / val 0.618). **Шорт-доступность:** 67/138 событийных secid → 437/784 событий (55.74 %).
**DD p5 (0.4 %/событие):** net costed **−3.56 % < −3 %** (полный слепой пул не DD-безопасен);
**tradable (shortable∧costed) −1.86 % ✓ / Q5 −2.05 % ✓**. Costed-«пол» для E2 определён.
**Следующее — E2** (T-20261210-10): LP-Event-Net на GPU (LightGBM baseline + NN), гейт OOF
`hit ≥0.70 ∧ EV ≥0.72R ∧ n≥100 ∧ ECE≤0.05 ∧ CI LB(EV)>0.30 ∧ Δ≥+0.10R ∧ placebo q99`;
kill E2 EV < 0.50R → событийный контур insufficient (ADR с числами).

## Предыдущий план (superseded 2026-12-10, числа §0.1/§2.1 отозваны): [PLAN-20261210g-lp-net](research/PLAN-20261210g-lp-net.md)

**Промпт исполнителю: [PROMPT-20261210g-lp-net](research/PROMPT-20261210g-lp-net.md).**
**Объект сменён: минутка, а не дневная кросс-секция.** Измерено 2026-12-10 и **перепроверено независимым
кодом** ([verify](../reports/verify-LPNET-20261210.md); [diag](../reports/diag-LPNET-20261210.md)):
**фейд последнего часа вечерней сессии (19:00–23:50 MSK) предсказывает движение основной сессии D+1**
(таргет `T1` = open(≥10:00) D+1 → close(≤18:50) D+1, всё из 1m) —
IC **+0.0407 (t 5.70) train / +0.0726 (t 9.80) val**; lag-placebo train **+0.0020 (t 0.27)** → lookahead нет;
PIT-вселенная (32 имени по train) **+0.0362/+0.0787**; VWAP-версия **+0.0177 (t 2.40) / +0.0369** (слабее);
net@3 q20 h2 — **train IR 0.261 / val 0.644**, худший мес −3.13 %; книга 50/50 с `lowturn` на T1 —
**0.221 (train 0.190 / val 0.631)**, corr P&L **−0.171**; `ΣIR²` train **0.0686** (10.1 % цели).
Поправки перепроверки: **`close` панели = вечернее закрытие** (все P&L — на одном T1); 1m-покрытие даёт
**69 имён** в ликвидной вселенной и **32** наблюдаемых в train; VWAP-версия ниже Bonferroni-порога;
**2026 ≈ 0**; прежние 0.287/0.1025 складывали два разных таргета (исправлено).
**Placebo (200 перестановок, [отчёт](../reports/placebo-LPNET-20261210.md)):** IC 0.0428 vs 0.0003±0.0035 (**12 σ**),
IR книги 0.276 vs −0.412±0.121 (**p<0.005**), но `t = 0.259·√32 = 1.47` ⇒ «лучше монетки» статистически
не доказано; нужно **IR ≥ 0.41** (24 мес) / ≥ 0.33 (36 мес). **Литература:** механизм подтверждён
(Heston/Korajczyk/Sadka 2010 — реверс из дисбалансов ликвидности; Aboody et al. 2018 — сентимент ночных
доходностей разворачивается), **прирост ML не гарантирован** (Gu/Kelly/Xiu 2020: «до удвоения» на 30k акций)
⇒ реалистично **+0.03…+0.10 IR**. **Порядок волн:** **L2 = стоимость и широта** (2.1 бп против 12–16 бп;
≥100 имён с 1m в train) → **L3 = LP-Net falsification-first** (линейный / LightGBM / LP-Net, гейт по Δ;
Δ<+0.05 = kill NN, Δ>+0.25 = leak-аудит) → L4 мета ≤10 сделок → L5 ΣIR² → L6 test.

**Обновление 2026-12-10 (обновление-13): решающий вклад модели → событийный контур E0–E4**
([отчёт](../reports/event-LPNET-20261210.md)). Барьеры 1m: short-side max **EV +0.275R** (hit 0.738),
long ≈ монетка ⇒ на вечернем реверсе EV 0.72R недостижим (разрыв ×2.6…×6). Дивидендные отсечки
(791 событие train/val, test исключён, 10.5/мес): слепой шорт open→close **R 0.299 / hit 0.609**
(train 0.220), **верхний квинтиль yield — R 0.377 train / 0.798 val, hit 0.726 / 0.706** ⇒ целевой
профиль уже наблюдён. **Несущий контур:** E0 леджер (+маска test до агрегации, фильтр yield>20 %) →
E1 baseline/издержки → **E2 модель EV на GPU** (гейт OOF **hit ≥0.70 ∧ EV ≥0.72R** ∧ Δ ≥+0.25R) →
E3 упаковка 8–10 сделок/мес + DD ≥−3 % → E4 новые события. L-контур (реверс) — второй.
**Волны:** **L0** frozen 1m-стор `EV1` (volume-clock пути, QA сессий) → **L1** леджер-компонента
`late_eve` → **L2** **LP-Net v1 на GPU** (volume-clock TCN+GRU, cross-sectional set-transformer,
4 головы `r̂/σ̂/p̂/ĉ`, differentiable soft-top-k, loss = −IR + cost + variance + decorrelation + ECE +
era-adversarial), гейт **OOF net IR ≥ 0.45 ∧ Δ ≥ +0.15 ∧ CI LB ≥ 0.25**, kill при Δ < +0.05 →
**L3** неттинг + **фьючерсная нога 2.1 бп** (главный рычаг: ×6.4 дешевле) → **L4** мета-голова
«≤10 сделок/мес» → **L5** широта до `ΣIR² ≥ 0.676` → **L6** один `test` (только при OOF IR_p ≥ 0.80).
ADR: [ADR-0029](../decisions/ADR-0029-lp-net-intraday-1m.md) (снятие NN-гейта `F2≥0.70` обосновано).
**Git: commit+tag+push в конце каждой волны (PLAN §8), WIP-коммит каждые ≤60 мин.**
`test` не читается (audit 412); цель/риск/сплит не меняются; живая торговля запрещена (G7/G8).

## Предыдущий план (закрыт честным NO_GO 2026-12-10): [PLAN-20261209f-ir-ledger](research/PLAN-20261209f-ir-ledger.md)

**Промпт исполнителю: [PROMPT-20261209f-ir-ledger](research/PROMPT-20261209f-ir-ledger.md).**
**Текущее состояние (обновлено 2026-12-10): F0 PASS → F1 FAIL (0/11) → F3/R4 FAIL → F2 FAIL
(эмпирическая нетто-книга, OOF IR_p 0.339 < 0.70) → R3 FAIL (0 selected) → CEILING опубликован
(честное NO_GO по §5/§8/§9; F4/F5 НЕ финансируются, test не сжигается).** F0: леджер `xsec_ledger.py` готов, `lowturn` =
компонента #1 (train gross 0.5704 %/мес / σ 1.6529 / grossIR 0.3451, val 0.6688/1.737/0.385; netIR
0.1104@7бп / 0.2781@2бп / 0.3116@1бп), audit бюджета IR_p(14,0.10)=0.5516 → 6.16 %/кв, gap 49 %.
**F1 ЗАКРЫТ честным FAIL (0/11, тег `ir-ledger-F1-done`, VER-20261209-004 2/2, payload `3b82848c…`):**
зоопарк 11 сигналов на frozen-панели ни одна `|net IR_c|≥0.10` в обоих; ρ̄=0.04728 (единственный PASS-бит);
CPCV stability_ok=False у всех; div не спасли (coverage 139<200, `div_yield` −0.533/−0.559); аудит Прил. A
avg 0.2234 → IR_p 0.5513 → 6.16 %/кв gap 49.11 %; **§8: <0.40 → R4 — главная волна, F2 на 3–5 лучших**.
**F3/R4 ЗАКРЫТ честным FAIL (тег `ir-ledger-R4-done`, VER-20261209-005 2/2, payload `2607e536…`):**
пассивный лимитный BUY под рынком на 1m (142 акции ≥0.95 QA + 523 фьючерса, сплит 1495/319/319,
test никогда) — **wide-ярус train edge −1.496 бп** (CI [−1.636,−1.383]) **val −1.605 бп**: адверс-селекция
доминирует во всех ярусах (−1.27…−2.09 бп), `ir_equiv_lowturn=−0.0501` → **дверь R4 закрыта**; пассивная
нога в budget НЕ входит.
**F2 ЗАКРЫТ честным FAIL (тег `ir-ledger-F2-done`, VER-20261209-006 2/2, payload `bab0b074…3fb05`):**
нетто-книга 6 компонент (lowturn+month_end+maxret_20+low_vol+res_mom+mom_12_1, кластерный риск-паритет +
tail-cap 0.35, OOF — ковариация только train-активные дни) — гейт 2/5: turn_ratio 0.6528/0.6594 ✓✓,
**IR_p val@3бп = 0.3391 < 0.70** ✗, **Δ к lowturn-alone +0.0563 ≪ +0.35** ✗, **month-block LB −0.006 < 0** ✗ →
**verdict FAIL <0.55 → R3 (широта по классам/событиям) — единственная ручка; R1-неттинг исчерпан измерением**.
Веса = fallback равных кластерных (IPF не сошёлся: min off-diag corr −0.187, eigval 7.04e-06 — честная
причина); ρ̄=0.102956; placebo p=0.105; аудит бюджета avg IR_c 0.0953 → 2.09 %/кв, required 0.413
(gap 333 %); аудит test-дней 412.
**R3 ЗАКРЫТ честным FAIL (0 selected; тег `ir-ledger-R3-done`, VER-20261209-007 2/2, payload `90975db7…`):**
β-нагрузки к классам (rate/fx/fut/oil) + size на frozen-панели, tier liquid @7бп — ни одна |net IR_c| не
достигает 0.30 в обоих: `fx_load` −0.336/+0.256 (flip), `oil_load` −0.203/+0.262, `fut_load` −0.300/−0.044,
`rate_load` −0.102/−0.483; `size_small` +0.266/+0.065 (единственный знако-устойчивый, CPCV 4/6 True, но
<0.30 val). ρ̄ отличный (r3-only **0.007642** / r3+lowturn 0.006169 / r3+6-книга **0.012918**) — корреляционный
гейт не был бы проблемой. Бюджет: combined n=6 avg 0.0953 → IR_p 0.2263 → **2.5 %/кв**, required 0.3462,
**gap 263.2 %**, target_met=False; book recon ok (rel 0.035 %). **Повтор F2 не нужен** (0 компонент вошло).
fx_load val coverage 254/412 (плоские USD-окна — честная причина); ETF BLOCKED-for-data.
Измеренный контекст (не меняется): `lowturn` gross IR 0.345/0.385, net 0.110/0.144@7бп / 0.278/0.317@2бп;
**1 бп = 0.0335 IR/мес**; бюджет `ΣIR²≥0.676` ⇔ средний net IR_c ≥0.333 @n=14/ρ̄0.10.
Волны: **F0 ✓** (PASS, `ir-ledger-F0-done`) → **F1 ✓** (FAIL 0/11, `ir-ledger-F1-done`) →
**F3/R4 ✓** (FAIL, `ir-ledger-R4-done`) → **F2 ✓** (FAIL 0.339, `ir-ledger-F2-done`) →
**R3 ✓** (FAIL 0 selected, `ir-ledger-R3-done`) → **CEILING ✓** (docs-only, `ir-ledger-ceiling-done`,
[отчёт](../reports/ceiling-IR-LEDGER-20261210.md)). **F4/F5 НЕ финансируются** — план §5.255 «F4 не финансируется,
пока F2 < 0.70 (иначе "обучаем на шуме")», §9.322 «не строим NN до IR_p ≥ 0.70», §8 F4 — только при
`IR_p ≥ 0.70` (0.55–0.70 — через F3→R3, выполнена и провалена; строки для <0.55 нет): измерено **F2 = 0.3391
< 0.55**; F5 — при OOF IR_p ≥ 0.80 ∧ CI LB ≥ 0.55 (недостижимо). **Ceiling: R1/R3/R4 — все учебные ручки
плана измерены и исчерпаны; текущая 6-книга = 2.5 %/кв; ΔΣIR² = 0.676 vs ~0.05–0.12 → дефицит 5.9–13.2×
(gap 263.2 %); допущение, которое менять — информация доступных daily-источников MOEX.** **`test` не читается
(audit 412).** Следующий ход (paper/добыча информации, не гейт): только forward-стакан/лента ADR-0022 (сбор
фоном) + I2 window-эмбеддинги 1m; платные данные / другой класс сделки / пере-таргет — fork владельцу (§13.3).
Закрыто навсегда — см. PLAN §2.3 + `ceiling-IR-LEDGER-20261210.md`.
**Git: в конце каждой волны commit+tag+push (PLAN §7).**
**Автономия (PLAN §13): вопросы владельцу запрещены до конца плана** — развилки по дефолтам §13.1,
эскалация только по 4 триггерам (деньги/live, frozen, секрет, цель/риск/сплит); отчёт = файлы+commit, не чат.



## Предыдущий план (superseded 2026-12-09 планом 20261209f): [PLAN-20261208e-ic-first](research/PLAN-20261208e-ic-first.md)

**Промпт исполнителю: [PROMPT-20261208e-ic-first](research/PROMPT-20261208e-ic-first.md)** (копируется целиком, ~125 строк).
Объект — **net-Sharpe после издержек**; цель = `Σ IR² ≥ 0.676` (≈ 5–6 компонент по 0.3). Измеренная база на frozen panel:
`lowturn` (rank-IC train +0.0241 t3.86 / val +0.0341 t4.23; монотонность +0.333/+0.527; оборот 0.3159/0.3055;
**net-Sharpe 0.110/0.144** при cost 7 бп); `lowrange`/`lowvol` — downside-beta (не нейтральная альфа); `mom_1` — сигнала нет.
Волны: **S0 ✓** судья-квадруплет (PASS, ниже) → **S2a ✓** оборот ≤0.10/день при net≥0.25 (FAIL, ниже) → **S2b ✓** ≥6 компонент (div-yield, базис, IV-склон, 1m-поток, ставка, календарь) — **FAIL (0/6, ΣIR²=0.0, ниже)** → **fallback: ветка OrderLog/execution (PLAN §5.2)** (S3–S5 остаются актуальными только при кандидате). `test` не читается до S5.

## Формат строки (обновляй, не дублируй историю — она в journal/STATE/ledger)
```
волна | следующий_конкретный_шаг | done_when (числа) | reproduce_cmd | git_sha
```

## Текущее состояние (обновлено 2026-12-08: действующий план — PLAN-20261208e «xsec-ic-first»)

**Действующий план (с 2026-12-08, поправка владельца после перепроверки): [PLAN-20261208e-xsec-ic-first](research/PLAN-20261208e-xsec-ic-first.md)**,
ветка **`wip/ic-first`**. Заменяет волны W1–W4 плана 20261208d на **IC-first-стадии S1–S5**; W0 (данные+сплит+
панель) остаётся frozen-входом.

**Арифметика цели:** `3 %/мес` ∧ `DD p5 ≥ −3 %` ⇒ `σ ≤ 3.65 %/мес` ⇒ **net-Sharpe ≥ 0.822/мес** (инвариант
к плечу) ⇒ **ΣIR² ≥ 0.676** (ортогональные компоненты; sqrt(0.676)=0.822). Издержка **one-way 6–8 bps**
(Roll 2.1–6.0 + 5 bps комиссия).

**Судья = КВАДРУПЛЕТ на торгуемых днях (≥ 40 имён):** rank-IC(t) по годам ∧ монотонность средних по децилям
∧ торгуемый спред (block-bootstrap) ∧ P&L отдельно на up/down-днях рынка; отбор — только при согласии всех
четырёх. **Запрет** цензуры |r|>25 %→NaN (bad_event — флаг, сплиты через corporate actions) и отбора по
одному rank-IC/pooled-децилям.

**База `lowturn` (единственный выживший кандидат; канон `reports/xsec-s0-baseline.json`):** rank-IC **+0.0241/+0.0341** (t 3.86/4.23), монотонность **+0.333/+0.527**,
gross **3.25/3.38 bps/день**, без переворота по направлению рынка (down/up +8.13/−1.37 / +3.83/+2.79), **net-Sharpe 0.110 train / 0.144 val, знак IC в каждом году >0**. Дефицит: 1 компонента ≈ 0.35 (IR²) ⇒ нужно ещё **4–5 ортогональных (|corr|≤0.3)**.

**Стадии (гейты числовые, пре-рег TRIALS T-20261208-06..11):**
```
S0 | данные+судья: судья-квадруплет байт-детерминирован; lowturn проходит ВСЕ 4 грани в ОБОИХ сегментах; bad_event=флаг (без цензуры) | done_when: met (числа §1.6 воспроизведены) | repro: (S0) | sha: (после S0)
S1 | фабрика компонент (div-yield/value, basis, IV-skew, 1m-flow, rate-rotation OFZ, календарь/ребаланс + w~z/σ², rank-weight, sector-orth, tail-cap), паспорт только судьёй-квадруплетом, |corr|≤0.3 к базе | done_when: реестр компонент с паспортами, N_trials фиксирован | sha: (после S1)
S2 | ≥6 компонент | done_when: каждая rank-IC≥0.02 в ОБОИХ сегментах ∧ монотонность≥+0.3 ∧ спред≥+2 bps/день ∧ без переворота ∧ |corr|≤0.3 ∧ ΣIR²≥0.676 по CPCV-OOF; иначе ветка OrderLog/execution | sha: (после S2)
S3 | OOF-портфель (конструкции весов, sector-orth, tail-cap) | done_when: OOF net-Sharpe>=0.70, Δ vs база>=+0.15, CI LB>0 | sha: (после S3)
S4 | GPU-слой: loss=-Sharpe+λ·ортогональность+era-adversarial | done_when: Delta к S3>=+0.15, CI LB>0, 2 сида байт-идентичны | sha: (после S4)
S5 | приёмка: один test | done_when: net>=3.0 %/мес ∧ DD p5>=-3 % ∧ n>=100 ∧ CI LB>0 ∧ PBO<=0.5; 20 мес val — только подтверждение (t≈1.65) | sha: (после S5)
```

**W0 (данные+сплит) — закрыт ранее (`xsec-W0-done`):** frozen panel `data/reference/xsec_panel/
RUN-20261208-xsec1/panel.parquet` — 583 260 строк / 494 имён / 2 749 дней, sha `a04866cda044…`, chronology_ok,
fwd-coverage h≤10 ≥0.95, day-доли 0.1499/0.1499. **Это вход S0.**

**S0 (судья-квадруплет) — ЗАКРЫТ PASS (`s0-done`, 2026-12-09):** канон = `scripts/xsec_eval_baseline.py` →
`reports/xsec-s0-baseline.json` (рецепт владельца, `2b20b5b`). Production-судья
`src/nn_robot/data/xsec_eval.py` + `scripts/xsec_eval.py` + `configs/xsec_eval.yaml` +
`tests/test_xsec_eval.py` (10 тестов: IC==spearmanr 1e-12, numpy-маска vs `df&series`, mono по-дням≠pooled,
excluded в обороте, P&L только `close.pct_change().shift(-1)`) — **diff к канону на всех трёх жёстких
метриках = 0.0 (train+val), месячные серии 45/20 мес 1-в-1, детерминизм байт-в-байт**. Отчёт
`reports/xsec-eval-RUN-20261208-221547-2b20b5b.{json,md}`, verdict **PASS** (baseline_ok ∧ anti_test);
test не читался (audit-бит `n_test_days_read_but_never_used=412`). Анти-контроль `lowrange` даёт train
mono **−0.782**, flip down/up **+14.28/−27.9** → прибор исправен. Проверка 2 критика (blinded, ≤2): +
CRITIC-A (независимый репро byte-identical + code-review PIT/no-lookahead, 12 конвенций канона корректны) +
CRITIC-B (red-team/leakage: 2-D маски, excluded в обороте, net=gross−cost·turn, test-не-читается на границах
траншей) — оба PASS; 2 LOW исправлены (audit-бит `n_test_days…`, `train_end` 2023-09-12 информативно).
TRIALS T-20261208-06 → выполнено (PASS); EXP-20261208-003; полный pytest **1574 passed exit 0**.
**ВОЛНА S0 / ВЕРДИКТ PASS / СЛЕДУЮЩИЙ ШАГ: S2a (ранговый буфер 0.25–0.75, EWMA 3–5d, hold 10–15;
done_when оборот ≤0.10/день ∧ netSh ≥0.25 в обоих сегментах; иначе ceiling-отчёт → S2b) / COMMIT: `85275ca`**

**S2a (ранговый буфер + EWMA) — ЗАКРЫТ честным FAIL (`s2a-done`, 2026-12-09):** пре-рег
T-20261208-12 (TRIALS ДО прогона; сетка 3×2=6 ячеек EWMA span{3,4,5} × hold{10,15}, cost 7 бп).
`src/nn_robot/data/xsec_eval.py` + `ewma_smooth`/`_buffer_indicators`/`rank_buffer_book` +
`evaluate_signal(..., book=None)` (default → канонический `build_book`, байт-идентичен S0);
`scripts/xsec_s2a.py`; `tests/test_xsec_s2a.py` (15: каузальность public+indicators, ноги 0.5/0.5,
оборот<базы, интеграция с судьёй, default-book без регрессии); полный pytest **1589 passed exit 0**
(1574+15). **Прогон `reports/xsec-s2a-RUN-20261209-065052-4920277.{json,md}`, verdict FAIL** — ни одна
ячейка не достигает done_when: **оборот** 0.316→0.088–0.128 (hold-15 проходят ≤0.10 в ОБОИХ:
train 0.0977–0.0980 / val 0.0874–0.0889), но **net-Sharpe train ОТРИЦАТЕЛЕН во всех 6 ячейках**
(0.012…−0.090; val 0.124–0.325) — буфер режет gross сильнее оборот: exposure 0.5/0.5 лишь при
входе состояния, на многих train-днях ≈0 → 3.25 bps→0.19–0.75 bps/день при cost 0.7 bps/день.
**Потолок (записан):** min_turn_day_max **0.0977** (гейт 0.10 достижим) ∧ max_net_sharpe_mo_min
**0.012** (гейт 0.25 в обоих НЕ достижим, запас +0.238). rankIC span3 +0.0270/+0.0304 (Δ к базе
+0.003/−0.004 — внутри шума), mono val +0.600–0.648. Анти-контроль `lowrange` не изменился.
Детерминизм: повтор байт-идентичен modulo run-id (6/6 cell sha). test не читался; frozen не тронуты.
EXP-20261208-004; TRIALS T-20261208-12 → выполнено (FAIL); леджер строка S2a FAIL.
**ВОЛНА S2a / ВЕРДИКТ FAIL / СЛЕДУЮЩИЙ ШАГ: S2b (семейный вентилятор: div-yield/value, basis
акция↔фьючерс, IV-skew, 1m-flow, rate-rotation, календарь — каждая компонента паспортизуется судьёй-
квадруплетом; done_when ≥6 компонент с rankIC≥0.02 в обоих ∧ mono≥0.3 ∧ спред≥2 bps/день ∧ |corr|≤0.3
∧ ΣIR²≥0.676) / COMMIT: `4920277` + коммит B

**S2b (семейный вентилятор) — ЗАКРЫТ честным FAIL (`s2b-done`):** пре-рег T-20261208-13
(коммиты `33d2a10`→`c5247f0`→`1567160`→`8a75259`, тег `s2b-prereg`, ДО прогонов). Тестируемых сигналов
**6**: F1a size=ln(ISSUESIZE) (кросс-секц. тильт; **коррекция ДО прогона**: ISSUESIZE — снапшот, посуточный
z20 вырожден; ISSUESIZE из нового fetch `data/raw/iss_securities/RUN-*/`, 263 имени) + F4a 1m-flow
(prev-close внутри дня, первый бар исключён из числителя И знаменателя — закреплено SpecAudit) +
F4b (close−open)/range + F4c close/waprice−1 + F5a rateβ к RGBITR (rolling-cov/var 126/min63 + shift(1)
PIT; источник/спецификация закреплены SpecAudit) + F6a month-end (NaN вне событий). **F1b dividends —
BLOCKED-for-data** (нет публичного эндпоинта); F2 basis / F3 опционы — infeasible-by-coverage (4/494);
F5b банки — infeasible (нет секторной классификации). Реализация `src/nn_robot/data/xsec_families.py` +
`scripts/xsec_s2b.py` + `tests/test_xsec_s2b.py` (11); pytest xsec-группа 36 passed. **Прогоны
`reports/ic-first-S2-S2B-{RUN1,RUN2,ORCH1}.{json,md}`, verdict FAIL** — **n_pass_signals 0/6**:
ни один из 6 не даёт rankIC≥0.02 в обоих сегментах; ΣIR²=0.0 (<0.676); corr-гейт 4 нарушения
(F4a⇄F4b +0.561, F4a⇄F4c +0.412, F4b⇄F4c +0.564, F4a⇄F6a +0.302). Интрадей-блок (F4a/b/c) сильные
train-эффекты (mono +0.94/+0.82/−0.35) но **значимый flip в val** (rankIC −0.033/−0.038/−0.071,
t −4.9/−5.0/−8.75) = короткосрочный reversal, не edge; F1a size отрицателен в обоих; F5a/F6a в шуме
(±t≤1.2). **lowturn-референс == канон S0 1-в-1** (санити судьи PASS). Детерминизм: payload_sha256
`1f72de6e10207057c7c3e0de32b3809c962ad0ea4a504e5e67130bec83528222` — 4 независимых прогона
байт-идентичны. test не читался (audit-бит 412); frozen не тронуты. EXP-20261208-005; TRIALS
T-20261208-13 → выполнено (FAIL); леджер строка S2b FAIL. <кРИТИКИ-S2B> **VER-20261209-002 — ЗАКРЫТ 2/2 PASS** (A1 байт-репро ×2 payload `1f72de6e…` идентичен, все точки 1-в-1; A2 слепое ревью PASS; 1 MEDIUM corr-гейт задокументирован — вердикт не меняет, 0/6 и так FAIL). Замена placeholder.


**W1 (фабрика 2240 ячеек) — закрыт честным FAIL (история, `xsec-W1-done`):** max_sharpe 0.260 < 0.35,
deflated LB −0.0145 %/мес, PBO 0.625; метод «поиск ячейки net-Sharpe ≥ 0.35» **заменён** на IC-first
(поправка владельца). EXP-20261208-002, VER-20261208-003 2/2, леджедр `W1-xsec` FAIL.

**Измерено 2026-12-08 (после рекчекa; `scripts/probe_xsec_panel.py` → `reports/probe-xsec-panel.json`):**
панель 583 262 строк / 496 имён / 2 749 дней, **торгуемая вселенная 40–80 ликвидных имён в дне** (среднее
48.8, медиана 41; дней с ≥ 40 — 1475/2749); train ≤ 2023-09-11, val ≤ 2025-04-23; лучшие из 18 наивных
сигналов (net 0.10 %): `mom_5` +0.194 %/мес (t 1.88), `amihud` +0.319 (t 1.72), `mom_12_1` +0.276 (t 1.46) —
порог |t| ≈ 2.9, не проходит ни один; плацебо −0.108 %/мес (= издержки); CI ±0.20…0.37 %/мес (train) и
±0.45…0.81 % (val/test); разрыв до цели — 4.2× (до численного сокращения издержкой 6–8 bps и компонентами).


**Действующий план (с 2026-12-07, решение владельца): [PLAN-20261207c-shares](research/PLAN-20261207c-shares.md)**,
**промпт исполнителю: [PROMPT-20261207c-shares](research/PROMPT-20261207c-shares.md)** —
переключение на **акции MOEX** (рублёвый `value` есть: SBER 9.60 млрд ₽/день 2019, 2.95 млрд 2026; TQBR 511
бумаг; **тариф «Трейдер» окончательно: 0.05 %/сторона (биржа включена)** ⇒ `c_R` 0.019 @стоп 10.8 % (только
комиссия+слиппедж; плата 390 ₽/мес и НДФЛ 13 % — отдельные строки ПОСЛЕ цели); двусторонняя 30 ног — gross
EV ≥ 0.138R, long-only — 0.257R; «Инвестор» в расчётах не используется).


Следующий шаг — **S0 (T-20261207-12)**: ингест TQBR + daily 2016–2026 (`VALUE`/`WAPRICE`/`NUMTRADES`) + 1m с
`value`; QA: ≥200 бумаг с 1m-покрытием ≥0.95 за 2019–2026, 0 необъяснённых |r|>25 % (сплиты), `VALUE>0` ≥99 %,
сплит 70/15/15 с purge/embargo. Затем S1 (событие на рублёвом обороте), S2 (кросс-секция = ширина/fill).
**Статус S0 (2026-12-08): ЗАКРЫТА честным BLOCKED** — 4/5 гейт-бит PASS, единственный `names_1m_coverage`
**FAIL 142/300 < 200** (ограничение free-ISS по TQBR: live-проба бар-в-бар лейк==ISS, окно 2023–2026 всё
равно 162/300; не баг кода/селекции). Данные: resolve 511 / daily 511 (632 304 строки) / candles 300/300
(топ-300 по `value_sum`, `--max-workers 4`, интегритет sha==manifest), split sha `2ca591b9…` reused,
qa_report в `data/raw/moex_shares/RUN-20261207-224128-ca68936/qa/qa_report.json`. **Развилка владельцу
(A: пере-таргет гейта ≤142 имён + ADR / B: окно 2023–2026, всё равно FAIL / C: платный 1m) — EXP §3а.**
S1/S2 формально гейтнуты гейтом S0 до решения владельца; при решении A данные готовы к S1 немедленно.
**Verification 2/2 PASS** (VER-20261208-001: A1 репро 7/7 групп чисел + `--stage qa` reused:true + pytest
15 passed; A2 блокеров 0, MED латентные документированы); commit+push+тег `shares-S0-done` на
`wip/decomposition` (2026-12-08).
**Закон тот же: `F·EV ≥ 7.5`.** Решения владельца 2026-12-07: тариф **«Трейдер»** (факт: **0,05 %/сделка
с ценными бумагами «от 0,05 %» + 390 ₽/мес**, не списывается в месяцы без операций, биржа включена), статус
**неквалифицированный, но ТЕСТЫ ПРОЙДЕНЫ** ⇒ **двусторонняя кросс-секция** (проверено API: ликвидных
доступных **80**, шортуемых **73**, qual-only **0**), депозит **250 000 ₽**. Ветка по умолчанию: K=15 на
сторону (30 ног), стоп 10.8 %, hold ≈ 10 дней, gross 278 тыс. ₽ (1.11×), fill **63/мес**, `c_R` **0.031** ⇒
**gross EV ≥ 0.138R** (net 0.119; stress с займом ≥ 0.240), 3.0 %/мес ≈ 9.4 %/кв **до налогов и платы**
(после платы 0.47 % и НДФЛ 13 % ≈ 1.34 % остаётся **7.19 %/кв**; для 9 % «после всего» нужен `F·EV ≥ 9.07`). **Факты по истории счёта
(771 операция):** шорты были (20 эпизодов / 14 бумаг), заём **2 × 40 ₽ за 3 года** ⇒ покрытые шорты
бесплатны (stress 40 ₽/день = 0.40R на ногу); исторические комиссии 0.3000 % акций / 0.1000 % фьючерсов —
провенанс «эры Инвестора», в расчётах не используются. Fallback — long-only
(`gross EV ≥ 0.269R` при fill 31.5). S0 подтверждает 0.05 % и нулевую плату займа по первым операциям.



Фьючерсные волны (F0/F1/U1/U1b/U2/U3) — **на паузе**, не отменены; фьючерсный `test` не читался.

**План по фьючерсам (пауза): [PLAN-20261207b-fill-and-flow](research/PLAN-20261207b-fill-and-flow.md)**,
промпт: [PROMPT-20261207b-fill-and-flow](research/PROMPT-20261207b-fill-and-flow.md).
**Почему он был другой:** денежный закон `F·EV ≥ 7.5` ⇒ требуемый лифт = `1+7.5/F` и **не зависит от геометрии**

(576 клеток — тупик by construction). Две ручки: `F` (fill) и `U'` (лифт). Коридор: `U'_req` 0.659 @17.62 ·
0.5818 @29 · **0.5535 @38** · 0.5316 @50 · **0.5148 @66** ⇒ измеренный P1-b `U'=0.5148` уже достаточен при
fill 66; `U'=0.55` — при fill 39.5. Обратная проверка: при монетке даже oracle `T'=0.9324` требует fill 37.9,
реальный `T'=0.8421` — fill 91.8 при DD p5 −3.7 % (недопустимо) ⇒ **U' обязан сдвинуться**.
Новые экраны 2026-12-07 закрыли OHLC-события: продолжение/фейд после касания 1 ATR (val lift 0.96–1.00,
n 1332) и session-clock знаки (0.4913–0.5137, n 4 467) — `.tmp/probe_ttm2.py`, `.tmp/probe_sessions.py`,
`reports/probe-*.json`, строки леджера.
Порядок волн: **F0 (0.5 дн.: ISS `trades` как второй источник агрессора в `forward_collect` + бесплатные
сэмплы MOEX OrderLog `ftp.moex.com/pub/info/data/Derivatives%20Market/` (A 447 Мб / B 100 Мб за 1 день) →
схема, парсер, оценка OFI на 1 дне; цены истории — план §8.1: B 4 500 ₽/мес, 12 мес = 45 000 ₽ для гейта U4;
A 15 000 ₽/мес; C 3 750 ₽/мес, всё без НДС ⇒ решение владельца)** →

**F1 (T-20261207-05)** → **U1 позиционирование опционов (T-06: gex/max_pain/OI-стены, рублёвый OI
`OPENPOSITIONVALUE` доступен: Si-2025 `OI>0 & VALUE>0` = 43 611)** → **U1b объём-инкремент к ATR (T-10)** →
**U2 ΔOI×Δцена (T-07)** → **U3 внутридневной свинец 1m (T-08)**; **U4 стакан/лента (T-09) — уже собирается,
параллельно** → **P2/P3** (tier-2 `F·EV ≥ 7.5 ∧ DD p5 ≥ −3 % ∧ n_test ≥ 100`, один test).

Объём проверен 2026-12-07 (`scripts/screen_volume_flow.py`): **сторона — null** (8 признаков × 5 квинтилей,
все val-клетки 0.3539–0.3884 при базе 0.3754), **T30 насыщен (0.9915)**, `vz20`→T5 слабый (train 0.6045→0.6892,
val 0.6676→0.7348, ATR-коррелирован), объём у касания — след (val 1.209/1.246, train плоский) ⇒ нужен
инкремент-тест; `value=0` в ISS-минутках ⇒ рублёвый VWAP/агрессор только из стакана.
Цель/риск/сплит/геометрия не меняются; `test` не читается; frozen не трогаются; живая торговля запрещена.

**Закрытые циклы (история, не переоткрывать):** P0-a — FAIL (T' 0.7289 < 0.87, WFCV 0/5, skill < 0);

P0-b — FAIL (U' 0.6330 = гео-нуль 0.6283); P1-a — FAIL (U' 0.4609, CI ∋ 0); P1-b — FAIL (U' 0.5148, CI ∋ 0);
W2-race — FAIL (acc 0.4978); W3 fold — FAIL by construction (p 0.421, N_min 91.8); T13 — FAIL (0.8122).

После Gate-0 порядок (PLAN-20261207b): **F1** (честный fill) → **U1** (позиционирование опционов) →
**U2** (поток ΔOI×Δцена) → **U3** (внутридневной свинец 1m) → U4 (стакан, фон) → **P2** (decision-focused
EV-портфель, tier-1 paper) → **P3** (один test).
Цель: `U'_req` 0.5535 при fill 38, 0.5316 при fill 50, 0.5148 при fill 66 (все — при `T' = 0.8421`).


**P0-b (T-20261207-02) ЗАКРЫТ FAIL (2026-12-07):** nominal U' 0.6330 (LB 0.598, null_p 0.001, WFCV 5/5)
был геометрическим артефактом — на честной популяции `rd>k` (n=1147) observed U' 0.6330 == аналитический
gambler's-ruin нуль 0.6283 (z +0.34, day-CI [−0.030,+0.039] ∋ 0). «Монетка»-null невалиден для
условия `rd>k` (механическая асимметрия барьеров). EXP-20261207-005, VER-20261207-005 (2/2),
леджер `P0b-iconf` FAIL; test не читался; frozen не тронуты.

**P1-a (T-20261207-03) ЗАКРЫТ FAIL (2026-12-07):** кросс-секционная относительная U' (long сильная
половина дня / short слабая по композиту случай carry_z_252 + x_ret_21_raw, PIT ≤ D−1) — U' **0.4609**
< U0(geo) x=0 **0.4804**, excess −0.0195 (день-CI [−0.0498, +0.0134] ∋ 0, z −1.35), WFCV 1/5,
экономика −0.053 ≪ 7.5 → все биты FAIL. carry анти-ранжирует (−0.0320), momentum +0.0319 NS.
Кумулятивно — направленный скоринг по daily-приорам не ранжирует. EXP-20261207-006,
VER-20261207-006 (2/2, после тега `goal-P1a-done`), леджер `P1a-cross-rank` FAIL; test не читался.
**Следующий ход: P1-b (T-20261207-04)** — Δskew/Δкривизна опционной поверхности (далее P0-a при FAIL).

## Протокол при исчерпании контекста
1. `git status`
2. обновить `docs/NEXT.md` (строка выше) + `docs/STATE.md` + `docs/journal/<дата>.md`
3. `git add -A && git commit -m "..."` 4. `git push origin wip/decomposition`
5. только потом остановка. Новая сессия: `docs/STATE.md` → `docs/NEXT.md` → продолжить со «следующего шага».

## Инварианты (не менять без ADR)
`test` читается один раз; цель ≥9 %/кв/DD≥−3 %/риск 0.4 %; сплит 70/15/15; frozen-сторы не перезаписывать;
frozen-метки; живая торговля запрещена (G7/G8 нет).
