# STATE — текущее состояние проекта

Обновляется **после каждой задачи**. Это первое, что читает оркестратор в новой сессии.

**Бюджет контекста (ADR-0035).** Здесь только **актуальный срез**: ≤ 400 строк / ≤ 30 КБ.
История обновлений, закрытые чек-листы и прошлые циклы — `docs/journal/` и
[archive/STATE-history-2026-12.md](archive/STATE-history-2026-12.md) (в сессию **не** грузится).
Правило: новое вытесняет устаревшее в архив, а не копится. Гард: `tests/test_docs_budget.py`
(`scripts/check_docs_budget.py`).

## 0. Сейчас — 2026-12-27, обновление-81 (**[PLAN-20261226w «SURGE-2/TANDEM-5»](research/PLAN-20261226w-surge2-tandem.md) рев.3: R0 ✓ G0, R1 ✗ G1, R2 ✗ G2 FAIL, R3a ✗ G-R3a FAIL → R3b/§7/владелец; `test` не читался).

**P0 ✓ ЗАКРЫТА 2026-12-25** (T-20261224-82…87 + AMEND-1/2; судья v4 `surge_judge_v4.py`, `test_surge_judge.py` 12; канон `surge-d0-20261225` == RERUN ×2 payload `00cc04fa…`; VER reduced 2/2 (A1 REPRODUCED / A2 PASS 13/13); EXP-20261224-002; тег `sg-P0-done`; n_test=0, max_day=VAL_END; df-h1 62 фичи): `SL_i=max(2 %, k_sl·ATR20_i)`, **`TP_i=4·SL_i`** (8pct отозвана R4 — контроль SL≤4 %), вес-кап `w_i=min(nav/k, 1.5 %/SL_i)`, пол f_i 0.10 % (k=20), Σrisk ≤5 %·NAV, вход кап→cash→пол→Σrisk; **parity v4≡v2 бит-в-бит** 2200/41.4/1.645/−4.77/−7.80/−17.78. **Канон-P0 = замер** (AMEND-2; изоляция E кап+пол OFF ≡ пре-рег точно): проходная **IC 0.135 k=20 4sl k_sl=2 → n=9863 EVg 77.1 / mean 3.635 / p5 −0.17 / worst −3.00 / maxDD −8.95 (PASS)**, k_sl=3 3.246 (PASS), k_sl=1.5 FAIL; IC 0.117 — вне прохода; 8pct контроль FAIL; nested vt → **vt_option_rejected**. Порог T-20261217-54 — единственный числовой. (Детали — [архив](archive/STATE-history-2026-12.md), EXP-20261224-002, journal.)

**P1 ✓ ЗАКРЫТА 2026-12-25 — честный FAIL** (T-20261224-83 + AMEND-3; df-c1 `df-c1-20261225` gitignored = 62 канона df-h1 + **micro 20** + **cross 13** + **cal 8** = f32 [1 197 785 × 103], hard-cut ≤ VAL_END, n_test=0, val 0.1498, payload `c9d657d1…`; абляции **GPU XGB-CUDA** purged WFCV 8, blend λ=0.10, парный bootstrap B=1000: base **0.1134** · +micro **−0.0088** DROP · +cross **−0.0077** DROP · +cal **+0.0115** PASS · **full 0.1130 < 0.135 → G2 FAIL**; selected=[base,+cal]=**70**; канон==RERUN ×2 `7ec3b882…`; λ→IC канона P0 5/5; атрибуция base-рефит 0.1134 vs frozen n1 0.1353; VER 2/2 оба артефакта (A1 REPRODUCED / A2 PASS 9/9; D1–D3 харденинг P2); EXP-20261225-001, ADR-0053; тег `sg-P1-done`; n_test=0). **Блокер (ADR-0042): микро/cross дают значимо отрицательный ΔIC; календарь PIT — единственный плюс.**

**P2 ✓ ЗАКРЫТА 2026-12-25 — честный FAIL** (T-20261224-84 + AMEND-4; модели v3: tuned GBDT L2-rank + MLP rank + constrained simplex-стек, `surge_model.py`, канон-раннер `surge_p2_20261225.py`; df-c1, **70 фич base+cal**, purged WFCV 8, 5 сидов, вложенный отбор hp+вес на train-части fold 1; канон == RERUN ×2 payload `e2b45f37…` **байт-идентичен** (S.npz a/b SHA равны; λ→IC P0 5/5; GPU RTX 5060 Ti, fit ~627 с/прогон): **stack70 (primary) 0.1347 · gbdt70 0.1368 (post-hoc, НЕ ворота) · mlp70 0.1147 · gbdt62 0.1240 · m0b70 (контроль) 0.2331 · n1 (frozen) 0.1354**; G1 **PASS** (≥0.117) · **G2 FAIL** (0.1347<0.135 и vs n1 ΔIC −0.0008, CI [−0.0129,+0.0122] ∋0 — эквивалентен n1); nested fold 1:
w=[0.531, 0.469] (hp_gbdt {md6,lr0.03,mcw200,n200}, hp_mlp {4эп,lr3e-4}); VER reduced 2/2 — A1 REPRODUCED / A2 PASS; EXP-20261225-002; TRIALS AMEND-4/ИТОГ; тег `sg-P2-done`; n_test=0; детали-ΔIC — journal). **Итог: tuned GBDT на 70 даёт 0.1368 (post-hoc ≥ порога), но primary constrained-стек 0.1347 < гейт и эквивалентен n1 — ни один pre-registered primary не достиг G2; стек гасит сильную компоненту. Следующая волна — P3** (T-20261224-85, xLSTM/Mamba, GPU ≤4 ч, безусловна): цель **G2: IC ≥ 0.135 устойчиво (5/6 параметров, все 7 лет > 0)**; при G1-провале — §P3 / T8 forward (ADR-0022) / options IV.

**P3 ✓ ЗАКРЫТА 2026-12-26 — честный FAIL** (T-20261224-85 + AMEND-5/6 (+п.5 фикс финитности); sequence xLSTM/Mamba 120×8 + cross-attn + агрегаты, `surge_seq.py`+`surge_p3_20261225.py`, df-c1 8 base-каналов, purged WFCV 8, nested fold 1, OOF 2..7, robustness fold 2; канон==RERUN ×2 payload `de3f8cd1…`, λ→IC P0 5/5, VER reduced 2/2 (A1/A2 PASS), EXP-20261225-003, `sg-P3-done`; winner mamba {d32,lr1e-3}, fit xl 7767/mb 5861/agg 141 с; по бюджету GPU ~8.2 ч — зафикс. отклонение): blend `z(S)+0.1·z(orc)` **seq 0.5158 / xl 0.1756 / agg 0.2483 / n1 0.1354**, но **raw rank IC ≈ 0** (mb −0.0000 / xl +0.0046 / agg +0.0373 / **n1 +0.0599**) — модели **сколлапсировали в per-slot уровень** (внутрислотовой std p50 0.0066); **«0.5158» = артефакт blend-метрики** (IC(rank_pct_h8 vs ret_net_h24)=0.5189 через `0.1·z(orc)` при level-collapse); **by_year raw 2023 −0.0246 / 2025 −0.0021 < 0 → G2 FAIL** (пре-рег AMEND-5); gap `gate_verdict` без by_year; GPU-ULP-дрейф S (tolerance 1e-3) — хвост. Итог: последовательности/кросс-секция **edge не извлекли** ⇒ следующее — P4 / T8 forward ADR-0022 / options IV (§P3).

**Закрытый план — [PLAN-20261221u «BIGMOVE-1H»](research/PLAN-20261221u-bigmove-1h.md) (рев. 4; B0–B7 закрыты 2026-12-21…24, теги `bm-B0-done`…`bm-B7-done`; детали — §3 и архив):** очередь E/N/T исчерпана числами — все FAIL; якорь n1 H24/TP4 EVg 41.4 (mean +1.65 %/мес, p5 −4.77, worst −7.80), оракул 178.4/315.6; пол T1–T3 убит, хвост-цель 0/3, ансамбль/политика сняты (B7: канон `70de7438…`, OOF EVg 15.2, candidate=false); рабочие — M0b rank-CE / M0-GBDT; **B8 (freeze+test) НЕ запускается (ADR-0044)**; вне очереди — T8 forward-фон (ADR-0022) и E6/M6 (новый тензор hourly L=64–128 + ADR). [PROMPT-20261221u-short](research/PROMPT-20261221u-short.md), [ADR-0047](decisions/ADR-0047-bigmove-geometry-sequence-ensemble.md), [ADR-0048](decisions/ADR-0048-hard-monthly-floor.md).

**Закрытый план — [PLAN-20261220t «HARVESTER-1H»](research/PLAN-20261220t-hourly-harvester.md)** (H0–H2 закрыты 2026-12-21; детали — [архив §0](archive/STATE-history-2026-12.md), journal/2026-12-21): judge v2 (ADR-0045), честный OOF-остаток b1/n1 EVg 16.1/17.4 бп (placebo p 0.091, FDR 2/3), первый прогон H2 аннулирован (loader dtype bug, ADR-0046); `test` не сжигался (ADR-0044); [PROMPT-20261220t-short](research/PROMPT-20261220t-short.md), [ADR-0046](decisions/ADR-0046-loader-dtype-from-manifest.md).


**Предыдущий план (закрыт 2026-12-20): [PLAN-20261219s «DATA-FIRST → GPU-NN»](research/PLAN-20261219s-data-first-gpu-nn.md)**,
[PROMPT-20261219s-short](research/PROMPT-20261219s-short.md), [ADR-0042](decisions/ADR-0042-data-first-gpu-nn-ban-derived-gates.md) + [ADR-0044](decisions/ADR-0044-test-only-on-goal-achieved.md), T-20261219-61…66; D0–D4 (**done**, кандидата 3 %/мес нет) → **D5 не запускался** (ADR-0044, `test` не сжигается); ≤10 д, ≤26 GPU-ч)

**Предыдущие (история, закрыты):** [PLAN-20261218p «GOAL-3»](research/PLAN-20261218p-goal3.md) (ADR-0041) и
[PLAN-20261217n «HOURGLASS-PORTFOLIO» (рев. 3)](research/PLAN-20261217n-portfolio-hourglass.md)
(ADR-0036…0040; теги `hg-H0-done`…`hg-G2-done`, `hg-goal3-final`) — итоги ниже в этом §0. Ветка `wip/lp-net`.

**Ревизия 3 (запрос владельца, 2026-12-17):** объект — портфель, которым модель управляет каждый час
(режимы invested/defensive/**cash**; пустой портфель штатен; cost-aware act ⇔ cost + δ, гистерезис;
cost drag ≤0.30 %/мес). **Гейт T-20261217-54:**
`mean ≥ 3.0 %/мес ∧ p5 ≥ −3.0 ∧ worst ≥ −3.0 ∧ maxDD ≥ −10 ∧ CI LB>0 ∧ placebo` — единственный числовой
порог. **Параметры (ADR-0038 §8 + ADR-0039/0040):** чекпоинт −3 % → defensive (state-based); SL 2–10 % (или
ATR), **TP ≥ 2×SL всегда**, trailing только вверх; тайминг ADR-0040 (снимок T+5′, вход ≥T+7′, missed ≤1 %).

**История (закрыто; детали — journal/2026-12-17…19, archive/STATE-history-2026-12.md, `reports/hg-goal3-final-20261218.*`):** ревизии 1–2, EVENT-FOUNDRY (E0–E2 FAIL, E3 weak; RT 14.5 бп), H0-20261217 (+0.584/−6.36), GOAL-3 рев. 2 (G1/G2 FAIL — OOF IC ≤ +0.0114, FDR 0/24; G4 — нет `data/raw/forward`) → терминал отменён ADR-0042; продолжение — [PLAN-20261219s](research/PLAN-20261219s-data-first-gpu-nn.md).

**DATA-FIRST (PLAN-20261219s, закрыт 2026-12-20; детали — §3, journal/2026-12-19/20, archive):** D0/D1
диагностика ⇒ **IC ≠ top-k EV**, метрики D3/D4 — top-k EV/precision@k/hit; D2 (payload `6429437e…`)
immutable 153u — 1 197 785 час. баров / 20 087 слотов / 1589 дн (≤2025-04-23, `test` не читался), 37 PIT-фич /
9 таргетов, сплит train 85.02 %/val 14.98 %; кавеат A2 `days_to_div` исправлен; D3 (payload `43b3efaa…`)
лестница L1–L5 → **L3 +0.340/−8.34** (GPU 6.9 ч); D4 (payload `449e8f31…`) cost-aware политика на L2+L3 →
**T-20261217-54 не проходит ни одна книга (≈1/10 цели)**, кандидата 3 %/мес нет; `test` не сжигается (ADR-0044).

**Git и инварианты:** конец волны = pytest exit 0 + commit + tag волны + push `wip/lp-net --tags` +
STATE/NEXT/journal/TRIALS (пре-рег до прогона) + EXP/MDL/VER (reduced 2/2). test не читался/не сжигался; frozen
read-only; цель/риск/сплит 70/15/15/геометрия не менялись; живая торговля запрещена (G7/G8).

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
  **2026-12-18 — G1/G2 (часовые скрины rev3, событийный X5):** any_screen_pass=False, FDR 0/24/0/4,
  OOF IC всех тестов ∈ [−0.0053,+0.0114] ≪ IC_bar 0.4145 ⇒ час. кросс-секционный и событийный навык
  отсутствуют; судья `judge_rollout_hourly` построен в G0. **2026-12-19 — G4/терминал:** `data/raw/forward/`
  отсутствует (0 complete-сессий <60; нужен ≥60 торг. дней, ADR-0022) → GOAL-3 рев. 2 закрыт: лучший OOF IC
  +0.0114, лучшая книга +0.859/−8.64 (артефакт МС, FDR q=0.480 ∧ IC 0.0009); единственный неразведанный
  источник — forward-микроструктура ADR-0022; новый план — [PLAN-20261219s](research/PLAN-20261219s-data-first-gpu-nn.md) (ADR-0042).
  **2026-12-19 — D0 (диагностика):** единственная устойчивая условная структура — **див. пред-экз окно
  `DV_-5..-1` H8 −60.6 бп net (n 15 890, 7/7)**; потолки judge-oracle H8 +1.227/H24 +1.500; средняя IC
  не инвариантна к top-k EV ⇒ метрики — top-k EV/precision@k/hit. D3/D4 — лучшая книга L3 +0.340/−8.34,
  кандидата 3 %/мес нет. **HH-P0 (2026-12-20) переформулировал блокер** (подробно — §0): потолок
  канонического harness +1.78 %/мес даже для оракула, а измеренный кросс-секционный edge +37 бп/сделку
  и книги val +3.15 %/мес (`reports/hh-p0-20261220.md`). **2026-12-21 — H2 (df-h1 + B1/N1/softTopK):**
  **первый прогон АННУЛИРОВАН (loader dtype bug, §0, ADR-0046); ПЕРЕПРОГОН ЗАКРЫТ: цель EV ≥65–75 бп не
  достигнута (b1 16.1/n1 17.4/softTopK 2.2 бп), кандидата нет, НО остаток ≠ 0 (b1/n1 placebo p 0.09, FDR 2/3) —
  баг маскировал реальный малый edge; H3 — решение владельца.**
  **2026-12-24 — B7 (ансамбль M0a+M0b / политика / хвост T4–T7):** всё FAIL (числа §0; книга EVg 15.2±6.22,
  mean ≈ 0 %/мес при cost drag 1.02 %/мес; placebo cluster p 0.0099 без CI-робастности, PBO(CSCV)=1.0) ⇒
  блокер подтверждён и на сборках; неразведанные — forward-фон (T8, ADR-0022) и hourly-lookback (E6/M6).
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
- **Хвосты харденинга (не блокируют, при следующем касании кода):** **кросс-сессионный детерминизм обучения NN**
  (B6: контроль refit M0b сегодня 7.8±10.45 vs канон B3 25.0 — kernel-float дрейф, fold-1 pearson 0.717; любые Δ к
  «числам прошлых волн» валидны только same-day; деталь — `reports/bm-b6-20261223-drift-note.md`), гео-null привести
  к T-условному `(1∓x)/2`
  (`intraday_confirm.py:373-440`, `cross_rank.py:84-87`), coverage-гейт as-of-D, ликвидно-зависимый slippage,
  гранулярная калибровка XGB — детали в [архиве §4](archive/STATE-history-2026-12.md).

## 3. Следующие шаги

**SURGE-2/TANDEM-5 — [PLAN-20261226w](research/PLAN-20261226w-surge2-tandem.md) рев.3 (действующий; ADR-0054 ред.2,
ADR-0055 — judge v5):** цель — политика книги **judge v5** (конвикшн-сайзинг `w=nav·W_RANK(dec)`
+ жёсткий месячный пол; frozen v4 не тронут). **R0 ✓ ЗАКРЫТА 2026-12-26 — G0 PASS** (T-20261226-95, `sg2-R0-done`,
EXP-20261226-001, VER 2/2): `judge_hh_v5` в src; parity v5(None,None)≡v4 бит-в-бит
(3115/64.4/2.376/−3.69/−4.19/−11.21); канон==RERUN ×2 `b84c4df8…`; PASS-точка k=5 both90 dec=0.65 пол −2 % →
3.364/−2.20/−2.66/−7.07 (n=2240) = PASS; fast 379, pytest 2478; n_test=0 (ADR-0044).
**R1 ✗ ЗАКРЫТА 2026-12-26 — G1 честный FAIL** (T-20261226-96, `sg2-R1-done`, EXP-20261226-002, VER 2/2): вложенный
отбор по train-фолдам (8 WFCV 8/24, сетка 324, канон==RERUN ×2 `0495be46…`): **выбор нестабилен** (4 конфига
2-2-2-1, f1 вырожден), OOF (pool) 4.139/−2.78/−3.22/−12.69 → p5/worst/dd < ворот; val-mean 4.819 ✓; by-year 7/7 ✓
(2025 0.434) → **FAIL**.
**R2 ✗ ЗАКРЫТА 2026-12-27 — G2 честный FAIL** (T-20261226-97, `sg2-R2-done`, EXP-20261226-003, VER 2/2): стат.
валидность ФИКС-политики R1; канон == RERUN ×2 `AC28681A…`; CI ✓ (lb 2.353), placebo ✓, FDR ✓ (36/36), **но
PBO ✗ 0.2629 > 0.2** → FAIL; guardrail **cost drag 0.837 ✗ > 0.30**; by_year 7/7 (2025 +1.227); D2 — владельцу.
**R3a ✗ ЗАКРЫТА 2026-12-27 — G-R3a честный FAIL** (T-20261226-100, `sg2-R3a-done`, EXP-20261227-001, VER 2/2;
план рев.6, ADR-0058; AMEND R3a-1 по red-team до канона — ворота fold-OOF-пул, PBO на книге, FDR (model,q),
placebo на книге): слот-тайминг M2 (логит/GBDT, 18 PIT-фич, фолды 3..7; канон==RERUN ×2 `52248ba8…`, parity ok):
**fold-OOF-пул mean 5.326 ✓ / p5 −3.15 ✗ / worst −5.15 ✗ / maxDD −7.76 ✓ / cost 0.615 ✗ / n 645 ✓ → FAIL**;
CI LB 2.841 ✓ · placebo p=0.01 ✓ · FDR 8/8 ✓ · PBO 0.1 ✓ · by-year 7/7 ✓; все 5 фолдов fold_fail=True, stable=false;
модальный logit/q0.88/k5/dec0.55/floorNone (deployment 3.31/−1.06/−1.48/−4.47, n 1445; val-seg mean 1.825).
**Итог: тайминг M2 добавляет mean, но не спасает книгу (worst/cost вне ворот); R4 нет (ADR-0044). Следующее —
R3b** (веса `y_R` / B2 1m / E4 kNN; ΔEVg ≥ +25 бп CI∌0) — пре-рег §R3b → реализуется.

**SURGE-1H (пред. план, закрыт 2026-12-26, P3 FAIL; детали — §0/архив):** P0 ✓ · P1/P2 ✗ G2 ·
P3 ✗ G2 («IC 0.5158» — артефакт blend; канон `de3f8cd1…`); очередь — E6/M6 · T8 · options IV.

**Предыдущие планы (закрыты; детали — §0/архив/journal):** [BIGMOVE-1H](research/PLAN-20261221u-bigmove-1h.md)
(B0–B7 FAIL; ADR-0047/0048) ·
[HARVESTER-1H](research/PLAN-20261220t-hourly-harvester.md) (ADR-0045/0046; остаток b1/n1 16.1/17.4 бп) ·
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
