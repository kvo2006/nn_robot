# NEXT — указатель возобновления (читать вторым после `docs/STATE.md`)

> **АКТИВНЫЙ ПЛАН (2027-01-01): [PLAN-20270101 «FULL-STACK»](research/PLAN-20270101-fullstack.md)** — мягкий
> формат ([ADR-0088](decisions/ADR-0088-fullstack-plan-and-arithmetic-fixes.md)); промпт
> [PROMPT-20270101-short](research/PROMPT-20270101-short.md). Следующий шаг — **R2** (каденция 30m/15m — контур
> широты; E1 ✓ [ADR-0098](decisions/ADR-0098-e1-policy-sizing-improves-g1.md): политика G1-E1=dec=0.5, книга
> +1.320 %/мес); актуальный указатель — `docs/STATE.md` §0.
>
> Предыдущий [PLAN-20261230 «SIGNAL-RESET»](research/PLAN-20261230-signal-reset.md) рев.3 закрыт честным FAIL
> ([ADR-0087](decisions/ADR-0087-l16-directional-resid-fail-plan-terminal.md)); `test` не читался (n_test=0).

Назначение: **единственная точка продолжения** после сжатия контекста / новой сессии. Обновляется в конце
каждой волны. См. [PLAN-20261207-goal-path](research/PLAN-20261207-goal-path.md) и
[PROMPT-20261207-goal-path](research/PROMPT-20261207-goal-path.md).

> **ПЛАН ВЫПОЛНЕН (2026-12-31): [PLAN-20261230 «SIGNAL-RESET»](research/PLAN-20261230-signal-reset.md) рев. 3 закрыт терминальным честным FAIL** — кандидата 3 %/мес нет на доступных данных ([ADR-0087](decisions/ADR-0087-l16-directional-resid-fail-plan-terminal.md)). `test` не читался (n_test=0, ADR-0044).
>
> Очередь пройдена числами: **N0 ✓** (0.927) → **N1 ✓** потолок 33.73/67.81 бп ([ADR-0073](decisions/ADR-0073-n1-edge-persists-ceiling-33-73b.md)) → **N2 ✓** гейт 0/4 ([ADR-0074](decisions/ADR-0074-n2-g6-1m-gate-not-met-0-of-4.md)) → **N3 ✓** гейт 0/10 ([ADR-0075](decisions/ADR-0075-n3-g7-cross-asset-gate-not-met-0-of-10.md)) → **N4 ✓** NN снят ([ADR-0076](decisions/ADR-0076-n4-nn-numremoved-go-n5-gbdt.md)) → **N5 ✓ книга FAIL** ([ADR-0077](decisions/ADR-0077-n5-book-fail-next-lever-l5.md): 0.927/36.41) → **L5 ✗** ([ADR-0078](decisions/ADR-0078-l5-frontier-not-confirmed-go-l3-daily.md)) → **L3 ✗** ([ADR-0079](decisions/ADR-0079-l3-daily-fail-go-l9-adr.md)) → **L9-ADR** ([ADR-0080](decisions/ADR-0080-l9-forts-economics.md), зона владельца) → **L7 ✗** ([ADR-0081](decisions/ADR-0081-l7-stack-fail-go-l11-l12.md)) → **L11 ✗** ([ADR-0082](decisions/ADR-0082-l11-confidence-fail-go-l12.md)) → **L12 ✗** ([ADR-0083](decisions/ADR-0083-l12-timing-fail-go-l13.md)) → **L13 ✗** ([ADR-0084](decisions/ADR-0084-l13-representation-fail-go-l14.md)) → **L14 ✗** ([ADR-0085](decisions/ADR-0085-l14-microstructure-fail.md)) → **L15 PARTIAL** ([ADR-0086](decisions/ADR-0086-l15-volonly-partial.md)) → **L16 ✗** ([ADR-0087](decisions/ADR-0087-l16-directional-resid-fail-plan-terminal.md)) — направленный остаток D НЕ усилен 12 PIT-конструкциями (IC24_A 0.021 < 0.025, mean −0.066) → **8-е подтверждение «IC — узкое место»**; рычаги книг N5 исчерпаны.
>
> Числа-основание: `reports/g8-n5-book-20261231.*`, `reports/g8-l15-volonly-20261231.*`, `reports/g8-l16-dirres-20261231.*`.
> Следующая работа — отдельным планом по новому источнику/объекту: L9/FORTS ([ADR-0080](decisions/ADR-0080-l9-forts-economics.md), потолок ≈1.8–2.0 %/мес) и/или новые данные ([ADR-0068](decisions/ADR-0068-available-data-only-no-forward.md)). Актуальный указатель — `docs/STATE.md` §0 (**ПЛАН ВЫПОЛНЕН**).
>
> **История:** PLAN-20261229 «GOAL-3» рев.5 ([ADR-0071](decisions/ADR-0071-dividend-adjusted-only-and-g5-parade.md),
> [ADR-0072](decisions/ADR-0072-g5-target-fail-plan-done.md)) — G5 парад R1–R5 FAIL + G5-target 72 триала, лучший
> `trend_ret_8:xgb_md6_lr03_n800` mean 0.782 %/мес, r_w 48.92 бп < 50, DSR-семейство 106; `test` не читался (n_test=0).

> **Бюджет контекста (ADR-0035, 2026-12-16):** `docs/STATE.md` — компактный актуальный срез (≤ 400 строк);
> история вытеснена в [archive/STATE-history-2026-12.md](archive/STATE-history-2026-12.md) и `journal/`;
> `opencode.jsonc` грузит только `STATE.md`. Гард: `tests/test_docs_budget.py`.

> **Состояние (2026-12-28): [PLAN-20261227x «SURGE-3»](research/PLAN-20261227x-surge3.md) — план выполнен:**
> кандидата 3 %/мес нет ни по одному входу; очередь дальних закрыта — C0 (L2-ансамбль) FAIL · C1 (5m-тайминг) FAIL ·
> C2 (options IV) NO-GO · C3 (forward-фон) BLOCKER (нет `data/raw/forward`); `test` не читался (n_test=0, ADR-0044);
> SURGE-2/TANDEM-5 и предыдущие планы закрыты (детали ниже и в `docs/STATE.md` §3). Следующая работа — при появлении
> forward-данных (ADR-0022, ≥60 торг. дней) новым планом. Актуальный указатель — `docs/STATE.md` §0/§3.

## Предыдущий план (закрыт 2026-12-26): [PLAN-20261224v «SURGE-1H»](research/PLAN-20261224v-surge-1h.md) — ревизия 7 (decision-complete; P0–P3 все закрыты, P3 FAIL)

- **Промпт:** [PROMPT-20261224v-short](research/PROMPT-20261224v-short.md) · **решения (все приняты):**
  [ADR-0049](decisions/ADR-0049-surge-event-trigger-scaled-barriers.md) (ATR-стопы, ред.3) ·
  [ADR-0050](decisions/ADR-0050-portfolio-capacity-k8.md) (k=20, пол f_i 0.10 %) ·
  [ADR-0051](decisions/ADR-0051-voltarget-weight-scaling.md) (vt — OFF-by-default) ·
  [ADR-0052](decisions/ADR-0052-sh-sl-geometry-semantics-tp-4sl.md) (рабочая `TP_i=4·SL_i`; `8pct` отозвана) ·
  **структура:** [surge-model-structure.md](architecture/surge-model-structure.md) (G-A precision@5 ≥ 0.42,
  G-B `a_big ≥ 0.60`, G-C EV ≥ 75 бп) · **пре-рег:** T-20261224-82…87 + AMEND-1/2
  ([TRIALS](experiments/TRIALS.md))
- **Почему (ADR-0042):** объект поиска сменён — крупные часовые движения акций MOEX TQBR; книга judge v4 на
  топ-k по `|скор − μ_слота|`, k ∈ {8, 20}. Единственный числовой порог — T-20261217-54; сплит
  train ≤ 2023-09-12 / val ≤ VAL_END 2025-04-23 / test ≥ 2025-04-24; **`test` не читать до P5** (n_test=0);
  GPU ≤ 12 ч всего, GPU-волны P2/P3 безусловны; вопросы владельцу запрещены (§0.1c п.7).
- **Волны:** **P0 ✅ ЗАКРЫТА 2026-12-25** (judge v4 + канон + vt nested; канон==RERUN ×2 + A1 ×2;
  VER 2/2; теги `sg-P0-done`) → **P1 ✅ ЗАКРЫТА 2026-12-25** (df-c1 103 фичи + абляции ΔIC; FAIL G2
  full 0.113 < 0.135; удержан набор base+cal=70; тег `sg-P1-done`) → **P2 ✅ ЗАКРЫТА 2026-12-25** (модели v3
  на 70: stack70 primary 0.1347 — G1 PASS / G2 FAIL, эквивалентен n1; тег `sg-P2-done`) →
  **P3 ✅ ЗАКРЫТА 2026-12-26 — честный FAIL** (seq xLSTM/Mamba; raw IC ≈ 0, G2 fail по by_year;
  канон==RERUN ×2 `de3f8cd1…`; VER 2/2; тег `sg-P3-done`) → **P4 — СЛЕДУЮЩАЯ (FAIL-запись + переход в
  очередь)** — сборка книги бессмысленна без edge ⇒ P4 фиксирует FAIL и следующая очередь: **E6/M6** (df-b2
  hourly-seq L=64–128 + ADR) · **T8 forward-фон** (ADR-0022) · **options IV** → P5 (freeze + один `test`,
  ADR-0044; только при PASS по T-20261217-54).
- **Бюджет:** ≤12 рабочих дней, ≤12 GPU-ч; ветка `wip/lp-net`; после каждой волны commit+push + тег
  `sg-P<k>-done`.

## P0 — итог (2026-12-25; EXP-20261224-002, VER reduced 2/2; канон==RERUN ×2; теги `sg-P0-done`)

- **Судья v4** (`src/nn_robot/signal/surge_judge_v4.py`): механика judge v2 + per-trade
  `SL_i = max(2 %, k_sl·ATR20_i)`, рабочая **`TP_i = 4·SL_i`** (инвариант TP ≥ 2·SL по построению),
  вес `w_i = min(nav/k, 1.5 %/SL_i)`, пол `f_i ≥ 0.10 %·nav` (RISK_F_FLOOR 0.001), Σrisk ≤ 5 %·nav
  (NAV-относительный), vt — опция. **Parity** v4(atr=None) ≡ v2 бит-в-бит: n 2200, EVg 41.4, mean 1.645,
  p5 −4.77, worst −7.80, maxDD −17.78. Канон-скрипт `scripts/diag/surge_d0_20261224.py`,
  `tests/test_surge_judge.py` 12/12, fast gate **363**.
- **AMEND-2 (фактический канон вместо пре-рег):** пре-рег-числа измерены инструментом R4 с **мёртвыми
  кап+пол** ⇒ замер P0 на мандатных кап+пол зафиксирован как канон (план §0.1c п.1). Изоляция E
  (кап+пол OFF) == пре-рег **точно** ⇒ механика точна, расхождения — только ограничения ADR-0050/0052,
  НЕ баг. Канон: `reports/surge-d0-20261225.{md,json}`, payload `00cc04fa…` == RERUN ×2 (a/b) == A1 ×2
  (a1r1/a1r2), SHA256 payload-файлов `F8D92FC6…` (побайтово). A1 REPRODUCED (сверка A–F, 0 расхождений),
  A2 PASS 13/13.
- **Числа канона (кап+пол ON):** parity PASS; n1 k=5/k=8 `4sl` — 1776/3208 (канон); контроль `8pct`+кап
  k=8 == пре-рег (PASS сверки); IC 0.135 k=20 `8pct`+кап — FAIL (worst −4.23); **проходная точка
  IC 0.135 k=20 `4sl` k_sl=2 — PASS (mean 3.635, p5 −0.17, worst −3.00, maxDD −8.95)**, k_sl=3 PASS,
  k_sl=1.5 FAIL (worst −4.59); IC 0.117 — вне прохода; nested vt — **vt_option_rejected**
  (val: atr+vt 2.242 vs atr-only 3.503).
- **P1 (T-20261224-83) ЗАКРЫТА (FAIL, EXP-20261225-001):** см. блок «**P1 — итог**» ниже (df-c1 103 фичи —
  base 62 + micro 20 + cross 13 + cal 8; абляции ΔIC: G2 full 0.1130 < 0.135 → FAIL; удержан base+cal = 70;
  ADR-0053). Выход: `df-c1`, `tests/test_surge_data.py`, `tests/test_surge_p1.py`, EXP, VER 2/2.

## P1 — итог (2026-12-25; EXP-20261225-001, VER-20261225-001 2/2; тег `sg-P1-done`)

- **Датасет `df-c1-20261225`** (gitignored; VER-пара: A1d REPRODUCED, A2d PASS 13/13): features f32
  [1 197 785 × 103], базис — 62 канона df-h1 (байт-парити) + **G1 micro 20** (1m: RV/skew/kurt 5/15/60,
  jump-MAD, OFI/BVC, VPIN, POC/VA пред. дня, аукц. дисбаланс, нулевые минуты) + **G2 cross 13** (front-
  фьючерсы FORTS shift-1 EU/AF/SV, секторные EW по SECTOR_GROUP, lead-lag рынка) + **G3 cal 8** (экспирации,
  див-окно, праздники/короткие сессии, eom/eoq); hard-cut ≤ VAL_END 2025-04-23, n_test=0, val 0.1498;
  canon==RERUN ×2 payload `c9d657d1…`; сборка CPU ~27 мин. Билдер `scripts/diag/surge_dfc1_20261225.py`,
  `src/nn_robot/data/surge_c1_features.py`; `tests/test_surge_data.py` **13 passed**.
- **Абляции ΔIC** (GPU XGB-CUDA, purged WFCV 8, blend λ=0.10, парный bootstrap B=1000 seed 20261225):
  base **0.1134** · +micro **−0.0088** [−0.0196,−0.0023] DROP · +cross **−0.0077** [−0.0118,−0.0032] DROP ·
  +cal **+0.0115** [0.0067,0.0166] **PASS** · full **0.1130**. **Гейт G2: full 0.1130 < 0.135 → FAIL**
  (честный). selected = [base, +cal]; discarded = [+micro, +cross]. Канон==RERUN ×2 (payload `7ec3b882…`
  байтово, max|ΔIC|=0.0000); λ→IC канона P0 сверена 5/5. Атрибуция: свежий рефит base 0.1134 vs frozen
  H2-n1 0.1353 (Δ −0.0219, честный OOF).
- **VER reduced 2/2 (оба артефакта, слепо):** A1 REPRODUCED (max|Δ|=0.0000), A2 PASS 9/9 (без блокеров;
  D1–D3 — харденинг в бюджет P2). `tests/test_surge_p1.py` **12 passed**; канон-раннер
  `scripts/diag/surge_p1_20261225.py`; отчёты `reports/surge-p1-20261225-real{,-rerun}.{json,md}`
  (payload `7ec3b882…`), `reports/surge-p1-ablation-20261225.md`.
- **Итог:** информационный блокер (ADR-0042) подтверждён и для микро-структуры/кросс-актива (CI∌0
  отрицательные — значимо, не «нет сигнала», а «вредят в этой посадке»); календарь PIT — единственный
  плюс (+0.0115), но недостаточен. **Следующая волна — P2 (T-20261224-84): модели v3 на наборе
  base+cal = 70**; цели G1 IC ≥ 0.117 / G2 IC ≥ 0.135; при G1-провале — план §P3 / forward-фон T8 (ADR-0022) /
  options IV.

## P2 — итог (2026-12-25; EXP-20261225-002, VER-20261225-002 2/2; тег `sg-P2-done`)

- **Прогон:** канон `surge-p2-20261225-real-a` == RERUN `-real-b` ×2, payload `e2b45f37…` **байт-идентичен**
  (SHA256 payload и S.npz a/b совпали; max|ΔIC|=0.0000; λ→IC канона P0 5/5); GPU RTX 5060 Ti, fit ~627 с/прогон.
- **Числа (df-c1, 70 фич = base 62 + cal 8):** **stack70 (primary) 0.1347** · gbdt70 0.1368 (post-hoc, НЕ ворота) ·
  mlp70 0.1147 · gbdt62 0.1240 · m0b70 (контроль) 0.2331 · n1 (frozen) 0.1354. ΔIC: vs gbdt62 +0.0102
  [−0.0004,+0.0216]; vs gbdt70 −0.0023; vs mlp70 +0.0200 [+0.0127,+0.0268]; m0b70−n1 +0.0833 [+0.0518,+0.111].
- **Ворота:** G1 **PASS** (0.1347 ≥ 0.117); **G2 FAIL** (0.1347 < 0.135 и vs n1 ΔIC −0.0008, CI
  [−0.0129,+0.0122] ∋0, prop_pos 0.436) — статистически эквивалентен n1.
- **Вложенный отбор (fold 1, train-часть):** hp_gbdt {md 6, lr 0.03, mcw 200, n_est 200} (inner 0.0810);
  hp_mlp {4эп, lr 3e-4, d 0.0} (inner 0.0183); **w=[0.531, 0.469]**; inner 80/20 (159/40 дн), purge/embargo 8/24.
- **VER reduced 2/2 (слепо):** A1 REPRODUCED (max|Δ|=0.0000; GPU-перезапуск nested байт-в-байт; PIT: 0
  финитных fold-1 в стеке), A2 PASS (чек-лист 1–8; 17 тестов 17 passed). Файлы: `scripts/diag/surge_p2_20261225.py`,
  `src/nn_robot/models/surge_model.py`, `tests/test_surge_model.py` (8) + `tests/test_surge_p2.py` (9);
  отчёты `reports/surge-p2-20261225-real-{a,b}.{json,md,payload.json,run.json}`.
- **Итог:** ни один pre-registered primary не достиг G2; стек гасит сильную компоненту (gbdt70 0.1368 — post-hoc,
  выбор запрещён, PBO). **Следующая волна — P3 (T-20261224-85) безусловно: xLSTM/Mamba 120×8 + cross-sectional
  attention**, GPU ≤4 ч; цель **G2: IC ≥ 0.135 устойчиво (5/6 параметров, все 7 лет > 0)**; при G1-провале —
  план §P3 / forward-фон T8 (ADR-0022) / options IV. `test` не читался (n_test=0, frozen до P5, ADR-0044).

## P3 — итог (2026-12-26; EXP-20261225-003, VER-20261225-003 reduced 2/2 PASS; тег `sg-P3-done`)

- **Прогон:** канон `surge-p3-20261225-real-a` == RERUN `-real-b` ×2, payload `de3f8cd1…` байт-идентичен (payload-файлы
  SHA `627134d9`); S-матрицы agg/n1 **byte-equal**, sequence-модели — до GPU-допуска `S_TOL=1e-3` (max|ΔS| xl 1.5e-08 /
  mb 2.9e-06), ic_diffs все **0.0**; λ→IC канона P0 5/5. GPU RTX 5060 Ti, fit xl 7767 / mb 5861 / agg 141 с;
  суммарно ~8.2 GPU-ч vs ≤4 — отклонение зафиксировано пре-регом (AMEND-6).
- **Модель:** sequence xLSTM/Mamba 120×8 + cross-sectional attention + агрегаты (`src/nn_robot/models/surge_seq.py`,
  канон-раннер `scripts/diag/surge_p3_20261225.py`), df-c1 8 base-каналов, purged WFCV 8, вложенный отбор fold 1
  (**winner = mamba {d32, lr 1e-3, epochs 4}, inner best_ic 0.0275** vs xlstm 0.0102), OOF 2..7, robustness fold 2.
- **Числа (blend `z(S)+0.1·z(orc)`, метрика канона P0, фолды ≥2):** seq/mamba **0.5158** · xlstm 0.1756 ·
  agg 0.2483 · n1 0.1354. **НО raw rank IC (без blend): mamba −0.0000 / xlstm +0.0046 / agg +0.0373 / n1 +0.0599** —
  все sequence-модели слабее n1 ⇒ edge не извлечён. **Диагноз:** «0.5158» = **артефакт blend-метрики** —
  level-collapse S (внутрислотовой std p50 0.0066) ⇒ ранг blend = ранг `orc` (= RANK_TARGET);
  IC(rank_pct_h8, ret24)=0.5189 (подробно — EXP §3a).
- **Ворота:** G1 численно PASS (0.5158 ≥ 0.117) но артефакт; **G2 FAIL по полному пре-регу AMEND-5**: by_year raw
  2023 **−0.0246** / 2025 **−0.0021** < 0 (2019 not_covered структурно). `gates.verdict.g2=true` — **gap харнесса**
  (gate_verdict не включает by_year/robustness) — зафиксирован, учтён.
- **VER reduced 2/2 (слепо):** A1 REPRODUCED (Δ=0.0 все blend-IC / fold_ics / by_year / D2 / canon_table 5/5;
  n_test=0 подтверждён), A2 PASS (чек-лист 1–7: PIT/no-lookahead, вложенный отбор, фикс финитности AMEND-6 п.5,
  D2 по допуску; находки: (а) gate_verdict/by_year gap, (б) «byte-equal» vs GPU-допуск, (в) косметика
  «forward-Euler»→ZOH — исправлена). Тесты: 24 (12+12), fast gate **363**, полный pytest **2459 passed / 1 skip**.
- **Итог:** sequence-кодировщики сколлапсировались в per-slot уровень и **не извлекли кросс-секционного edge** —
  пре-рег гипотеза P3 отклонена (**честный FAIL**). Сборка книги P4 на модели без навыка — пост-hoc, не выполняется
  (план §0.1c п.6/7 — решение исполнителя): **P4 фиксирует FAIL** с числом требуемого IC и переход в очередь
  следующего цикла — **E6/M6** (df-b2 hourly-seq L=64–128 + ADR) · **T8 forward-фон** (ADR-0022, ≥60 торг. дн) ·
  **options IV**. `test` не читался (n_test=0, frozen до P5, ADR-0044).

## Закрытый план (2026-12-21…24): [PLAN-20261221u «BIGMOVE-1H»](research/PLAN-20261221u-bigmove-1h.md)

- **Промпт:** [PROMPT-20261221u-short](research/PROMPT-20261221u-short.md) · **решение:**
  [ADR-0047](decisions/ADR-0047-bigmove-geometry-sequence-ensemble.md) (геометрия «даём прибыли расти»
  H24/c48/SL2/TP4 + объект «крупное движение» + ансамбль sequence-моделей — **предложено**) ·
  **пре-рег:** T-20261221-73…79 ([TRIALS](experiments/TRIALS.md)) · **основание:**
  [reports/bm-p0-20261221](reports/bm-p0-20261221.md) (payload `0b767360…`, канон==RERUN ×2; `test` не читался).
- **Почему (ревизия 4, аудит BM-P2):** (1) хвост не описывается нормальной аппроксимацией (`c_p5 ∈ [1.08,1.48]`,
  `c_worst ∈ [1.17,3.68]`) ⇒ вывод ревизии 2 «нужно ×3.7 к EV_net/SD» снят; без контроля worst ≈ −4…−5 % при
  mean 3 % (у оракула H8/TP2 −4.76 %) ⇒ принят **ADR-0048** (пол −2.0…−3.0 %: закрыть всё по close и запрет
  входов до конца месяца): n1 H24/TP4 mean 1.65 → **2.01 %/мес**, worst −7.80 → **−2.50** (train 0.79→1.14,
  val 4.03→4.44); (2) требуемый EV_gross (самосогл., lift падает с ростом mean) = **60.5 бп** (n1 H24/TP4, nw 6.11;
  наивно 57.6) / 56.9 (H24/TP2, 6.96) / 49.7 (H16/TP2, 8.23) / **54.8** при nw 7.0 / 49.8 при nw 8.0 —
  остаток **+13…+19 бп** к 41.4; (3) геометрия —
  nested-гиперпараметр (H24, `tp_mult` на внутренних фолдах; train→val +13.7 бп); rv-гейт — НЕ рычаг;
  (4) edge живёт в крупных движениях (EV 116 бп при |move| ≥ 4 % против 11 бп), магнитуда предсказуема
  (+0.355), направление — нет.
- **Волны (ревизия 4; GPU-волны безусловны, один вариант не останавливает план — очередь §0.5):**
  **B0 (✅ ЗАКРЫТ 2026-12-21, канон `69ce4d6829…` == RERUN ×2, тег `bm-B0-done`)** → **B1** (CPU) judge v3:
  очередь хвоста T1–T6 (пол −2.5/−2.0/−3.0, dd-пол, двухступенчатый, кулдаун) → B2 (CPU/I-O) `df-b1`
  (32×62 + 5m/15m + кросс-секция + опция `u247` + фон forward) → **B3 ✅ ЗАКРЫТ 2026-12-22** (M0 GBDT+MLP
  на `df-b1`: FAIL Δ<+5 — M0b 25.0 / M0a 4.7 к n1 41.4, E2 снят) → **B4 ✅ ЗАКРЫТ 2026-12-23** (M1+M4
  на `df-b1`: FAIL Δ<+3 — M1 18.4 / M4 −24.3 к M0b 25.0, архитектуры сняты; тег `bm-B4-done`) → **B5
  ✅ ЗАКРЫТ 2026-12-23** (M2 multi-res 5m/15m/hourly на `df-b1`: FAIL Δ<+3 — M2 −0.9, CI [−59.2,+7.4],
  placebo 0.9268; фьюжн нетто-отрицателен — no_cross 21.1 < 25.0; M6-триггер сработал (train 87.52 vs
  val 10.52), но тензора 64–128 hourly в df-b1 нет → не обучался; тег `bm-B5-done`) → **B6 ✅ ЗАКРЫТА
  2026-12-24** (decision-focused loss: FAIL — ядра ev_t1 −7.2 / spo −12.6 / ev_t10 +0.4 (CI∋0), рукав
  ev_cvar +4.5 (CI∋0), ev_event1 −28.3 / ev_event3 −13.2 / ev_moe −13.1; контроль rank-CE 7.8±10.45 —
  кросс-сессионный дрейф vs B3 25.0 (|Δ| 17.2 ≤ 23.34); канон `854b19e0cede…` == RERUN ×2 + A1 ×3–4;
  тег `bm-B6-done`) → **B7 ✅ ЗАКРЫТ 2026-12-24** (ансамбль M0a+M0b /
  политика / хвост T4–T7: FAIL — стек Δ+7.3, CI [−23.9,+38.5] ∋0 (PBO 1.0), политика вся CI∋0/<0, хвост 0/3
  (p5 −3.97, worst −5.33, maxDD −18.83); OOF-книга mean +0.048 %/мес, cost drag 1.021 %/мес, candidate=false;
  канон `70de7438875de8c6…` == RERUN ×2; тег `bm-B7-done`) → **B8 (freeze + один `test`) — НЕ запускается**
  (ADR-0044: кандидата нет). **Очередь §0.5 плана исчерпана числами** — вне очереди: T8 forward (ADR-0022),
  E6/M6 (новый тензор 64–128 hourly + ADR) ⇒ решение владельца. Минимум плана — обучены ≥3 семейства
  (M0 + M1/M2/M4). Git: commit + push `wip/lp-net` + tag `bm-B<k>-done` после каждой волны.
- **Бюджет:** ≤11 рабочих дней, ≤24 GPU-ч (B0/B1 — CPU). **Следующее действие:** **решение владельца по
  следующему источнику edge** (journal/2026-12-24): (a) **T8** — сбор `data/raw/forward` (ADR-0022, ≥60 торг.
  дней), (b) **E6/M6** — новый data-артефакт `df-b2` hourly L=64–128 + ADR, (c) новая форма объекта поиска;
  B0–B7 все закрыты FAIL (числа §0 update-73), `test` не сжигался (ADR-0044).

## B0 — итог (2026-12-21; EXP-20261221-001, VER-20261221-001 reduced 2/2; тег `bm-B0-done`)

- **Канон** `scripts/diag/bm_b0_canon_20261221.py` → `reports/bm-b0-20261221.{json,md}` payload
  **`69ce4d6829dc4379…`** == канон **== RERUN ×2** (байт-идентичен; ~250 с CPU ×2; `test` не читался, n_test=0,
  guard VAL_END 2025-04-23). `tests/test_bm_probe.py` **12/12** (в быстром гейте; **268 passed ~1.7 с**).
  Пре-рег T-20261221-73 + итог-блок — TRIALS.
- **Якоря OOF (judge v2, signed k5, PIT-liq, guards, warmup 60, вход T+7′; df-h1, 153u; `nw_free` ==
  `judge.trades_per_month/5`):** база **n1 H8/c16/SL2/TP2 EVg 17.4, nw 10.12**; WP **n1 H24/c48/SL2/TP2 EVg 30.0,
  nw 6.96** (train-выбор nested); якорь **n1 H24/TP4 EVg 41.4, nw 6.11, mean +1.645, p5 −4.77, worst −7.80**; N3
  **n1 H16/TP2 EVg 26.8, nw 8.23**; b1 H24/TP4 29.3/5.24; **оракул H8/TP2 178.4 / H24/TP4 315.6**.
- **Placebo n=100 (seed 20261221):** n1 H24/TP2, n1 H24/TP4, b1 H24/TP4 — **p 0.0099×3, FDR (BH α=0.2) 3/3
  rejected** ⇒ остаток ≠ 0 подтверждён с p<0.01 (в H2 p 0.0909 @10 перм был пределом мощности).
- **Тариф E11:** `commission_pct_side 0.0005` = **10 бп RT** ⇒ канон судьи 14.5 бп консервативнее на **+4.5 бп
  к EV_net**; книги — обеими строками (EVnet14/EVnet10).
- **Nested (tp_mult по train ≤2023-09-12):** n1 → H24/TP2 (train 29.4/val 29.0; TP4 — свойство val-окна 27.8/71.6 —
  воспроизводит BM-P1); b1 → совпало (TP4); softTopK → TP3 (диагн., EVg 2.2 бп).
- **Вердикт:** B0 **PASS** как волна (канон==RERUN ×2, тесты, placebo, тариф); **результат FAIL цели** —
  самосогласованный требуемый EV 56.9 (H24/TP2) / **60.5** (H24/TP4), **gap(sc) −26.9 / −19.1 бп** (лучшая
  строка; «без пола» −27.6/−22.2), T-20261217-54 (worst ≥ −3) не выполняется (worst −7.80). Base/цель EV
  зафиксированы; источник +«19 бп» — очередь рычагов E/N (B2+), хвост — B1' (пол T1). **Следующая волна —
  B1' (judge v3, пол T1; T-20261221-80).**
- **B1' ✅ ЗАКРЫТ (2026-12-21, VER-20261221-002 2/2; канон `9e3170190d493757…` == RERUN ×2; тесты 12/12,
  гейт 268+12):** judge v3 `bm_floor_judge.py` (пол месячный T1–T3, `floor=None` ≡ judge v2 бит-в-бит —
  строки-якоря B0 воспроизводятся). **Результат: KILL T1–T3 (эксп `EXP-20261221-002`)** — реализованный пол
  НЕ переводит хвост в допуск: worst < −3 на всех уровнях (n1 H24/TP4 −7.8 при 2.0/2.5 %, −8.69 при 3.0 %;
  n1 TP2 −6.19…−9.72), maxDD углубляется (n1 TP4 −17.78 → −26.91…−38.2), mean падает ниже v2 и ниже
  clip-оценки на −0.77…−0.95 пп (n1 TP4 1.645 → 1.064); `candidates=[]` (ни один уровень не проходит
  kill-допуски даже на train). Причины: триггер по `mtd` на закрытии слота не режет gap-провалы (2020-03
  −7.8, 2021-12 −4.94, 2023-02 −5.59 — перепрыгивают порог до проверки); пол сидит в кэше на внутримесячных
  проседаниях (34 триггера при «15 hits» clip) → пропуск отскоков, mean падает; NaN-close позиции
  дозакрываются позже. **Clip-оценка BM-P1 §E признаётся завышенной**. Очередь §0.5: T4 (пол по `dd21`),
  T5 (двухступенчатый), T6 (дневной стоп+пол+кулдаун), в B7 — T7 + риск-сайзинг; **GPU-волны B2–B6
  безусловны (AMEND-2)**. Требуемый EV по BM-P2 (60.5/56.9/49.7/42.8 бп) — только через обучение B3–B6
  и/или успешный T4–T7. **Следующая волна — B3 (первая обученная модель M0).**
- **B2 ✅ ЗАКРЫТ (2026-12-22, VER-20261221-003 PASS 2/2; канон `a3df12aa3860…` == RERUN ×2; тесты 11 + гейт
  291; тег `bm-B2-done`, commit `8792dd1`):** датасет `df-b1-20261221` «BIGMOVE sequences» (153u) — N_obs
  1 197 785 / 20 087 слотов / 1589 дн / n_test 0 / val_day_share 0.14978; сплит train 1351 д ≤ 2024-06-03 /
  val 238 д 2024-06-04…2025-04-23 (2023-09-12 = TRAIN_LIQ_END, не граница); тензоры: hourly_seq (N,32,62) f16,
  subhour_5m (N,36,8) f32, subhour_15m (N,12,8) f32, subhour_auc (N,4) f32, cross_section (N,31) f32, targets
  (N,23) f32; 10/10 инвариантов; индекс == df-h1 byte-copy; no-lookahead = структурный гейт
  `seq_strict_prior_qa` (2000 строк 0 bad) + `disjoint_shift_qa` report-only (**AMEND-4**, пре-рег T-20261221-74);
  parity таргетов с df-h1 exact. **E9/u247 опровергнут:** 1m-лейк + hourly-QA даёт 118 имён ⊂ 153 (0 новых),
  205/247 недостижимо (пороги 400/300/250 → +6/+13/+22; 35 ядерных <1000 дн в лейке) → `df-b1` 153u —
  единственный деливерабл; u247-артефакт удалён (~5.9 ГБ), evidence сохранён. → B3 ✅ (ниже).

## B3 — итог (2026-12-22; EXP-20261221-004, VER-20261221-004 reduced 2/2 PASS; тег `bm-B3-done`, commit `53126cf`)

- **M0 GBDT-bigmove + MLP-4heads на `df-b1`** (T-20261221-81; `src/nn_robot/models/bm_m0_baseline.py`,
  `scripts/diag/bm_b3_20261222.py`, `tests/test_bm_m0.py` 12; `reports/bm-b3-20261222.{json,md,run.json}` +
  `-ablate`): канон **`0912f9cae5b125a0…` == RERUN ×2** (same_S m0a/m0b, OOF 1 117 419), n_test=0,
  max_day=VAL_END; judge v3(`floor=None`)≡v2 на 18 книгах.
- **FAIL по критерию волны (ΔEV < +5 бп к n1 H24/TP4 41.4):** **M0b EVg 25.0** (Δ −16.4, CI [−45.2,+12.4]),
  **M0a EVg 4.7** (Δ −36.7, CI [−67.6,−5.8]); вариант E2 «df-b1 даёт Δ дешёвыми моделями» снят с числами.
- **Абляции M0a H24/TP4 (реюз канон-S):** full 4.7 → no_seq **−6.0** (ядро — sequence), no_subhour 0.3,
  no_cross **8.0** (cross — минимальный/отрицательный) ⇒ рычаг — в архитектуре.
- GPU ~53 мин ≤ 1 ч; гейт 303 (12 новых); `u247`/E9 не мерился. VER PASS 2/2 (A1 9/9 пересчёт + канон×2;
  A2 9/9, кавеаты не-материальные). → B4 ✅ (ниже).

## B4 — итог (2026-12-23; EXP-20261221-005, VER-20261221-005 reduced 2/2 PASS; тег `bm-B4-done`, commit `0e6166c`)

- **M1 crossformer + M4 GRU на `df-b1`** (T-20261221-75; `src/nn_robot/models/bm_m1_crossformer.py`,
  `bm_m4_gru.py`, `scripts/diag/bm_b4_20261222.py`, `tests/test_bm_m1.py` 12; `reports/bm-b4-20261222.{json,md,run.json}`
  + `-ablate`): канон `0b72a2e6f91e1d54…` == RERUN ×2 + A1-воспроизведение ×3 с нуля; n_test=0,
  max_day=VAL_END; v2==v3(floor=None).
- **FAIL по критерию (ΔEV к M0b H24/TP4 25.0 ≥ +3 бп с CI):** **M1 EVg 18.4** (Δ −6.6, CI [−41.8,+28.6],
  nw 3.64, mean +0.131, p5/worst/maxDD −7.41/−13.19/−35.78; placebo 0.0732), **M4 EVg −24.3** (Δ −49.3,
  CI [−82.1,−16.5], nw 3.49, mean −1.371; placebo 0.0244 — анти-альфа) ⇒ **M1/M4 сняты числами**, рабочие —
  M0/GBDT.
- **Абляции M1 (full 18.4, реюз канон-S):** no_subhour **−1.5** (субчас — осн. сигнал), no_interstock **10.9**
  (меж-имённое внимание даёт вклад), no_cross **16.4** (мин.) ⇒ претендент следующей волны — 1m-модальность.
- GPU train ~3.1 ч + VER ~5.5 ч ≤ 6 ч, VRAM 1.38 ГБ; гейт 315 (12 новых). VER PASS 2/2 (A1 10/10 с нуля;
  A2 9/9). **Следующая волна — B5 (M2 1m-энкодер + M6 условно; GPU ≤6 ч; T-20261221-76; ΔEV к M0 ≥ +3 бп с CI).**

## B5 — итог (2026-12-23; EXP-20261221-006, VER-20261221-006 reduced 2/2 PASS; тег `bm-B5-done`)

- **M2 multi-resolution + M6 условно на `df-b1`** (T-20261221-76; `src/nn_robot/models/bm_m2_multires.py` —
  ветви 5m(36×8)/15m(12×8)/hourly(32×62) + auc + cross + market → fusion-MLP/GRU, те же головы; НЕ `bm_m6_long.py`
  — M6 не строился; `scripts/diag/bm_b5_20261223.py`, `tests/test_bm_m2.py` 12; `reports/bm-b5-20261223.{json,md,run.json}`
  + `-ablate.*`): канон `8b9f82f50954a768…` == RERUN ×3 (bit-identical) + A1-воспроизведение с нуля байт-идентично
  (S sha `a3361072…`); n_test=0, max_day=VAL_END; v2==v3(floor=None).
- **Пре-рег-уточнение (до кода):** в immutable `df-b1` НЕТ сырого 1m-тензора (манифест B2: hourly L=32,
  subhour 5m/15m/auc, cross 31) ⇒ «1m-ветка» M2 = **5m subhour-разрешение** (finest available; продолжение вывода B4
  no_subhour 18.4→−1.5); критерий/базис не меняются.
- **FAIL по критерию (ΔEV к M0b H24/TP4 25.0 ≥ +3 бп с CI):** **M2 EVg −0.9** (se 12.38, Δ −25.9,
  CI [−59.2,+7.4] ∋0, nw 3.68, mean −0.569 %/мес, p5/worst/maxDD −5.21/−9.74/−60.8, EVnet10 −10.9;
  placebo **0.9268** (40 перм)); все 9 геометрий Δ<0 (H8/TP4 [−61.4,−11.0], H16/TP3 [−58.6,−3.8] — значимо
  хуже) ⇒ **multi-resolution fusion снят с числами**, рабочие — M0/GBDT.
- **Абляции M2 (full −0.9, реюз канон-S): все ветви fusion НЕТТО-ОТРИЦАТЕЛЬНЫ** — no_5m **+5.6**, no_15m +9.3,
  no_hourly **+16.6**, no_cross **+21.1** (лучшая всё ещё < M0b 25.0); 5m — самая ценная ветвь (удалять наименее
  выгодно), cross — наиболее вредна в ансамбле ⇒ вывод для B6: ядерные бранчи 5m/15m/hourly, без cross.
- **M6: триггер недообучения СРАБОТАЛ** (train-OOF EV 87.52 ≥ 1.5×10.52 val, ratio 8.32), **но M6 НЕ обучался**:
  в immutable `df-b1` нет тензора 64–128 hourly (hourly_seq L=32) — построение нового = новый data-артефакт вне
  скоупа (нужен ADR); числа триггера зафиксированы.
- GPU train 5.16 ч ≤ 6 ч, VRAM 0.51 ГБ (fit M2 2440 s); гейт 327 (12 новых). VER PASS 2/2 (A1 байт-идентичен на
  S/payload; A2 9/9 + follow-up закрыл нематериальный мета-пункт ablate-run.json). **Следующая волна — B6
  (обучение: EV-loss, SPO+, CVaR, event-веса, MoE (M5); GPU ≤4 ч; T-20261221-77; Δ к rank-CE контролю ≥ +3 бп с CI).**

## B6 — итог (2026-12-24; EXP-20261221-007, VER-20261221-007 reduced 2/2 PASS; тег `bm-B6-done`)

- **Decision-focused обучение поверх M0b** (T-20261221-77; `src/nn_robot/models/bm_b6_loss.py`,
  `scripts/diag/bm_b6_20261223.py`, `tests/test_bm_b6.py` 12; `reports/bm-b6-20261223.{json,md,run.json}` +
  `-ablate.*` + `-drift-note.md`): канон `854b19e0cede01d…` == RERUN ×2 (same_S ×5 byte-идентичны, payload_match)
  + A1-воспроизведение с нуля ×3–4 (RUN1/RUN2/arms/run3, включая NaN-битпаттерны); n_test=0, max_day=VAL_END;
  v2==v3(floor=None) на всех 45 книгах; audit_lookahead.
- **Контроль = rank-CE (refit M0b-арх на тех же purged-фолдах): 7.8±10.45.** Гейт консистентности |Δ к B3
  25.0| = 17.2 ≤ 23.34 — OK, но **материальная находка: кросс-сессионный kernel-float дрейф обучения MLP**
  (модуль с `53126cf` не менялся, данные `a3df12aa…`, fold-1 pearson 0.717/0.471; Δ к числам прошлых волн валидны
  только same-day). Drift-note честно фиксирует.
- **FAIL по критерию (ΔEV к same-day контролю ≥ +3 бп с CI∌0):** ядра ev_t0.1 −1.3 / **ev_t1 −7.2**
  (CI [−42.0,+27.6]) / ev_t10 +0.4 (CI∋0) / **spo −12.6** (CI [−41.4,+16.2]); рукава (τ=10.0, реюз канон-S)
  **ev_cvar +4.5** (CI [−26.5,+35.5] ∋0) / ev_event1 −28.3 / ev_event3 −13.2 / ev_moe −13.1. Placebo: control
  0.3333 / ev_t10 0.2857. M6-проба: trigger False (32.81 vs −1.4), masked-patch не запускался.
- **Вердикт: контур «как обучаем» снят с числами; рабочий — M0b rank-CE / M0-GBDT.**
- GPU builder ~3.0 ч ≤ 4 ч, VER A1 ~4.2 ч (≤6 ч лимита субагента); гейт **339**; полный pytest **2369/1/exit 0**.
  **Следующая волна — B7 (ансамбль + политика + OOF-книга + отчёт T-20261217-54; хвост × геометрия, пол вкл/выкл).**

## B7 — итог (2026-12-24; EXP-20261221-008, VER-20261221-008 reduced 2/2 PASS; тег `bm-B7-done`)

- **Ансамбль M0a+M0b + политика + хвост T4–T7 на `df-b1`** (T-20261221-78 AMEND-1; `src/nn_robot/models/bm_b7_ens.py`,
  `scripts/diag/bm_b7_20261224.py`, `tests/test_bm_b7.py` 12; `reports/bm-b7-20261224.{json,md,run.json}` +
  `-ablate.*`): канон `70de7438875de8c6…` == RERUN ×2 (same_S {m0a,m0b,ens} true, payload_match); n_test=0,
  max_day=VAL_END; CPU-only (~0.9 ч, GPU 0 ч); manifest `a3df12aa…`.
- **Компоненты (OOF, purged WFCV 8, purge 8 / embargo 24):** M0b — реюз same-day контроля B6 (`7f0b6d03…`,
  byte, base 7.8±10.45); M0a — GBDT refit CPU same-day. pearson(M0a,M0b) = **0.4704**.
- **FAIL по критерию (ΔEV к same-day base ≥ +3 бп с CI∌0; CI∋0 или < base → снято числами):**
  - **Ансамбль:** ens EVg 15.1, **Δ+7.3, CI [−23.9, +38.5] ∋0 → не взят**; **PBO (CSCV) = 1.0** (выбор w — overfit).
  - **Политика (ядро H24/c48/SL2/TP4):** dg_q0.50 −9.2 / dg_q0.33 −3.7 / cool_24 +0.1 / cluster +7.4 (CI∋0) /
    size_mag +0.9 / T4 +1.5 / T5_2stage −14.8 / T6 +7.2 / T7_risksizing −3.6 — все CI∋0 или <0.
  - **Хвост-цель 0/3:** лучшая форма cluster — p5 −3.97, worst −5.33, maxDD −18.83 (нужно ≥−3/−3/−10);
    пол-свип (ablate) тоже 0/3.
- **OOF-книга T-20261217-54 (final = cluster):** EVg 15.2±6.22, mean **+0.048 %/мес**, cost drag **1.021 %/мес >
  0.30**, missed 38 (1.5 % > 1 %), need_evg 57.2 бп ⇒ **candidate=false** (T-20261217-54 не закрыт; B8 не запускается,
  ADR-0044). Placebo n=100: m0b 0.2178 / cluster 0.0099 (FDR 1/2); CPCV 0.571 несогласован; стресс 15.2 → +60′ −4.8;
  latency p50 0.64 мс; by-year все >0 малы (2.7–36.6 бп).
- **Вердикт: ансамбль / политика / хвост сняты числами; рабочий — M0b rank-CE / M0-GBDT; очередь §0.5 плана
  исчерпана числами** ⇒ **B8 (freeze+test) НЕ запускается; следующий источник — решение владельца** (T8 forward /
  E6-M6 новый тензор / новая форма объекта, §3 STATE, journal/2026-12-24).
- Гейт **351** (12 новых `test_bm_b7.py`); полный pytest exit 0; A1 5/5 + A2 6/6 (слепые; non-material —
  подпись `val_day_share` 0.226 строк vs 14.98 % дней — не утечка). **Следующий шаг — решение владельца.**

## Закрытый план (2026-12-20…21): [PLAN-20261220t «HARVESTER-1H»](research/PLAN-20261220t-hourly-harvester.md)

- **Промпт:** [PROMPT-20261220t-short](research/PROMPT-20261220t-short.md) · **решение:** [ADR-0045](decisions/ADR-0045-horizon-exit-harness-judge-v2.md) (judge v2 / horizon-exit — **принято владельцем 2026-12-20 после верификации V**) · **пре-рег:** T-20261220-67…72 ([TRIALS](experiments/TRIALS.md)) · **основание:** [reports/hh-p0-20261220](reports/hh-p0-20261220.md) (раздел V — верификация).
- **Почему:** (1) канонический судья (trail 8 %/TP 20 %) с идеальным оракулом даёт 1.78–1.80 %/мес (2.8–3.4 сделки/мес, 40–140 тыс. drift-отказов; trail 2 %/TP 4 % — до 3.72 %) ⇒ потолок штатной геометрии ниже цели; (2) реалистичный горизонт-выровненный harness (SL x, TP=2×SL, gap-fill, выход по собственным барам ИЛИ потолку слотов, PIT-ликвидность, guards) даёт оракулу **+10.94 %/мес (SL 1.5 %) / +18.39 % (SL 2 %) / +11.77 % (risk-on)**, random −1.78 %; (3) LGBM с кросс-секционной **rank-pct** целью + **signed** top-5 на val: IC 0.086, EV **+37.3±3.2 бп** (+21.3±3.5 без дивидендных), книги val под реалистичным harness **+0.2…+4.0 %/мес** (EV/сделка +25…+59 бп, maxDD −9…−14 %) ⇒ сигнал есть, кандидата нет; MSE-цель −11.3 бп; long-only ≈ 0.
- **Верификация V (2026-12-20, по условию владельца):** исполнение обязано моделировать gap-fill (иначе книга val +4.652 → −1.013 %/мес), доходность шорта `r = side×(exit/entry−1)`, выход по времени по собственным барам **и** потолку wall-clock, PIT-фильтр ликвидности (медиана часового оборота по train). Утечек нет (перемешанные ярлыки −16.1 бп ≈ random; независимый пересчёт EV совпал; сдвинутый вперёд таргет −3.1±2.1); D2 PIT-тесты зелёные.
- **Шаги (порядок по стоимости рычага, план §0.1 «Мост к цели»):** H0 judge v2 + тесты + канон probe + дивиденды PIT (**✅ ЗАКРЫТ 2026-12-21, VER-20261220-002 PASS 2/2 + арбитраж 2/2; канон `40d99288…`, мост == V до цифры; nw 10.332, EV 58.5 бп, mean +2.73 %/мес, p5 −4.32**) → **H1 (✅ ЗАКРЫТ 2026-12-21, VER-20261220-003, канон `e63f234d…` == RERUN ×2): честный OOF B0 (purged CV 8 блоков по train+val) → остаток ≈ 0 (РТ H8/cap16/SL2: mean −0.868 %/мес, EVg 3.6 ± 5.29 бп, nw 5.61, n 2807, maxDD −59.63); val-оценка H0 — оптимизм; гео-макс SL2.5; политика Δ≈0 (guards — обязательный слой; cooldown после фикса A2: Δnw×EV10 +0.025 в шуме, tail Δp5 +1.65/ΔmaxDD +4.0 → H3); тариф — арифметика; `test` не читался** → **H2 (✅ ПЕРЕПРОГОН ЗАКРЫТ 2026-12-21, VER-20261220-004; первый прогон АННУЛИРОВАН — loader dtype bug, ADR-0046: `load_cache` читал float32 df-h1 как float16, ~74 % признаков мусор, EV −0.8/−2.4/−6.9 были НЕ тестом df-h1; фикс: dtype из манифеста + регрессия `test_load_cache_uses_manifest_dtype`; ПЕРЕПРОГОН на корректных признаках: канон `reports/hh-h2-20261220.*` payload `bd704693…` == RERUN ×2 (A1), EVg b1 +16.1 / n1 +17.4 / softTopK +2.2 бп, цена волны ≥65–75 бп НЕ достигнута ⇒ кандидата 3 %/мес нет; НО остаток ≠ 0 — b1/n1 gross-EV>0, CI>0, placebo p 0.0909, FDR (BH α=0.2) rejected 2 → баг маскировал реальный малый edge; остаток формально ≥10 бп (порог плана набран 16/17 бп), значимость пограничная (p 0.09, 10 перм) → H3 (TCN) — РЕШЕНИЕ ВЛАДЕЛЬЦА; рекомендация — placebo n перм ≥100 или пересмотр геометрии; `test` не читался (n_test=0))** → (H3/H4/H5 — по решению владельца; без целевого кандидата `test` не сжигается, ADR-0044).
- **Цель как тождество (план §0.2):** `R_мес ≈ nw × (EV_gross − cost)`; val (реалистичный harness): nw 10.33, EV_gross 58.5 бп = **31 % оракула** (188 бп), EV_net 44 бп ⇒ R 4.55 %/мес; cost 10 бп RT ⇒ **+0.45 %/мес**; оборот исчерпан (H=4: nw 13.2, EV 16 бп ⇒ 2.13 %/мес); **хвост p5 −4.32 / worst −5.00 — блокер приёмки**; se EV на 376 сделках ±15 бп ⇒ подтверждение только на purged OOF train+val (≈2 500 сделок, se ±4–6 бп).
**H1 (2026-12-21): честный OOF B0 = остаток ≈ 0 (EVg 3.6 ± 5.3 бп, nw 5.61) — числа val были оптимизмом; реальная
цель: `df-h1` признаки должны дать EV_gross ≥65–75 бп на OOF.** **Целевые числа:** EV_gross **≥65–75 бп** (35–40 % оракула) и хвост в допуске −3/−3/−10. **Правило закрытия:** волны закрывают факторы (H1 nw/cost+OOF B0 → H2 EV → H3 хвост → H4 сборка); фактор не закрыт — следующая волна очереди добирает. **Правило вклада:** ΔEV/Δсделок/Δкомиссий/Δp5/Δworst/ΔmaxDD до кода; идея с Δ=0 (CI включает 0) снимается. **Вырезано:** B2 CatBoost/ridge, MSE-протокол, N4 MoE, N3 Transformer+pretraining, «≤2 итерации» fallback. Бюджет ≤7 д, ≤10 GPU-ч.
- **Инварианты:** единственный числовой порог — T-20261217-54; сплит train ≤2023-09-12 / val ≤2025-04-23 / test ≥2025-04-24; `test` не читать до H5; banned: производные пороги, терминал «план исчерпан», MSE как основной протокол, дивидендные признаки без PIT. Бюджет ≤8 рабочих дней, ≤20 GPU-ч; ветка `wip/lp-net`; commit+push после каждой волны + tag `hh-H<k>-done`.

## Закрытый план (2026-12-19…20): [PLAN-20261219s «DATA-FIRST → GPU-NN»](research/PLAN-20261219s-data-first-gpu-nn.md)

- **Промпт:** [PROMPT-20261219s-short](research/PROMPT-20261219s-short.md) · **решение:** [ADR-0042](decisions/ADR-0042-data-first-gpu-nn-ban-derived-gates.md) · **пре-рег:** T-20261219-61…66 ([TRIALS](experiments/TRIALS.md)).
- **Почему:** GOAL-3 рев. 2 закрыт в терминале (§4 D10), NN не обучалась: порог `IC ≥ 0.4145` был недостижим по построению (линейная экстраполяция; IC ≤ 1). Вывод «стена информации» отменён (ADR-0042): опровергнут подход, а не информация.
- **Шаги:** шаг 0 (git-фиксация терминала G4: commit + tag `hg-goal3-final` + push) → D0 диагностика данных (**✅**) → D1 гипотезы с механизмом (**✅**) → D2 признаки/таргеты (**✅**) → D3 модели на GPU (**✅**, лестница L1–L5, payload `43b3efaa…`, канон==RERUN ×2; кандидат L2 / парсимония L3 — двоякость, D4 строит на ОБОИХ) → **D4 сборка кандидата (✅, §ниже)** → **D5 freeze + один `test` (НЕ запускался: кандидата нет, ADR-0044; план закрыт, продолжение — PLAN-20261220t)**.
- **Единственный числовой порог — T-20261217-54** (финальная приёмка, D5); промежуточных абсолютных порогов и терминала «план исчерпан» нет; метрики — в решательном пространстве; `data/raw/forward` не используется; `test` не читать до D5.
- **Бюджет:** ≤10 рабочих дней, ≤26 GPU-ч; конец плана = обученная на GPU модель + числа. Ветка `wip/lp-net`.

## D4 — итог (2026-12-20; EXP-20261220-001, VER-20261220-001 reduced 2/2 A1+A2; полный pytest на закрытии)

- **Cost-aware политика на ОБОИХ L2+L3** (T-20261219-65, пре-рег ДО кода; `src/nn_robot/signal/hg_d4_policy.py`
  чистый numpy без RNG, `scripts/diag/hg_d4_20261220.py`, `tests/test_df_d4.py` 12; `reports/df-d4-20261220.{json,md}`
  payload **`449e8f31…`, канон==RERUN ×2**, `-run.json`): порядок δ-гейт (L3) → uncertainty-abstention (L3, T=1.0) →
  would-hold top-k → cooldown (обе, COOLDOWN_H=4); подавление через `sides=0`, **судья `judge_rollout_hourly`
  байт-идентичен D3/D5**; L3-рефит на тех же purged-фолдах → **bridge == D3 (δ=0,T=0,cd=0): L2 −0.345/−32.65, L3
  +0.340/−8.34 — байт-идентичны**; base_comp 300u −0.513/−39.99 == D3.
- **δ_L3 = 6.0 bp net** (val-only книга судьи, argmax mean: 0 → +0.051, 6 → **+0.131**; 8/10 bp <10 сделок —
  пропущены). Val in-sample для δ — тот же прецедент, что early-stop/Platt D3 (риск selftuning зафиксирован).
- **Книги OOF(train+val) (отчёт по T-20261217-54, НЕ гейт):**
  | Книга | mean %/мес | p5 | worst | maxDD | cost %/мес | сд/мес |
  |---|---|---:|---:|---:|---:|---:|
  | **L2 policy** (cooldown) | −0.034 | −2.72 | −5.25 | −19.73 | 0.088 | 3.60 |
  | **L3 policy** (δ=6,T=1,cd=4) | **+0.299** | −3.27 | −4.41 | −11.13 | 0.046 | 1.78 |
  Стресс +15′/+60′: L3 +0.302/+0.311 (знак сохранён, чуть лучше policy), L2 знак сохранён; **ни одна книга не
  проходит T-20261217-54** (mean от −0.034 до +0.299 ≪ 3.0; CI/placebo — только D5).
- **Честные выводы:** policy-слой на L3 НЕ улучшает ref (+0.299/−11.13 vs +0.340/−8.34 — штрафы за δ/uncertainty/
  cooldown гасят часть дохода); на L2 cooldown сильно улучшает −0.345→−0.034/−32.65→−19.73 (убирает текучесть), но
  mean ≈0; **информационный блокер подтверждён и для policy-слоя** — кандидата 3 %/мес нет; L3 policy ≈ 1/10 цели.
- **Latency L3 300 имён:** p50 **0.393 мс** / p95 1.15 / p99 1.464 (≪ ADR-0040 p50≤10 с). **GPU** RTX 5060 Ti bf16,
  peak 0.07 ГБ (только L3-рефит, без cross-attn), **9.8 мин/прогон, канон+RERUN ≈ 0.33 GPU-ч ≤ 8** ✓.
- **Инварианты все True:** n_test=0 во всех книгах, lookahead_ok, cost drag ≤0.30, missed ≤1 %, val ≤15 %,
  cache_sha_ok, bridge L2/L3 True, base_comp_matches True, delta_chosen_pre_reg True.
- **`test` ≥ 2025-04-24 не читался** (n_test=0); frozen не тронуты; живая торговля запрещена (G7/G8).
- **Переход:** D4 → **D5 — ЗАВИСИТ от цели** (ADR-0044, решение владельца 2026-12-20): `test` используется ТОЛЬКО
  при достижении цели по T-20261217-54 (mea≥3 ∧ p5≥−3 ∧ worst≥−3 ∧ maxDD≥−10 ∧ CI LB>0 ∧ placebo). Кандидата,
  достигающего цели, после D4 нет ⇒ **D5 сейчас не запускается, `test` не сжигается**; когда появится целевой
  кандидат — fit train+val (85 %), model card, один прогон `test`; PASS → deploy (G7/G8); FAIL → `test` сожжён.
  Бюджет: ≤10 д, ≤26 GPU-ч использовано ≈ 9.5 GPU-ч (D3 6.9 + D4 0.33 + D2/D1 CPU).

## D3 — итог (2026-12-20; EXP-20261219-004, VER-20261219-004 reduced 2/2 A1+A2 PASS; полный pytest 2210 passed/1 skip на закрытии)

- **Лестница L1–L5 на immutable df-d2-20261219, одни purged-фолды** (T-20261219-64, `src/nn_robot/models/d3_ladder.py`,
  `src/nn_robot/data/hg_d3_cv.py` + `hg_d3_metrics.py`, `scripts/diag/hg_d3_20261219.py`, `tests/test_d3_*` 31;
  `reports/df-d3-20261219.{json,md}`, payload `43b3efaa…`, канон==RERUN ×2): CV 8 блоков по train-дням, purge 8 /
  embargo 24 own-bar, fold 0 warm-up; имputation — per-feature медиана train-фолда (все ступени); NN (L3/L4/L5) на
  GPU RTX 5060 Ti (bf16, 5 сидов 7/11/15/19/23, early stop + ECE ≤0.05 только на val, deterministic, один GPU-лок).
- **OOF-результаты (книга судьи delay7 k=5 plan+guards, net 14.5 бп; top-k EV бп/сделку; QA 5/5 PASS):**
  | Ступень | OOF IC | top-k EV | книга mean %/мес | maxDD | cost %/мес | сд/мес |
  |---|---|---:|---:|---:|---:|---:|
  | L1 ridge | 0.0016 | +16.286 | +0.076 | −17.82 | 0.211 | 8.8 |
  | **L2 GBDT-rank** | **0.0668** | **+22.449** | −0.345 | −32.65 | 0.096 | 3.9 |
  | **L3 MLP (GPU)** | 0.0166 | +8.737 | **+0.340** | **−8.34** | 0.038 | 1.4 |
  | L4 TCN (GPU) | 0.0184 | +4.954 | +0.071 | −19.44 | 0.069 | 2.8 |
  | L5 TCN+cross-attn (GPU) | −0.0092 | −7.339 | −0.289 | −25.44 | 0.274 | 10.9 |
- **Двоякость правил (задокументирована, A2 PASS):** парсимония → **L3** (Δmean +0.264, maxDD −8.34 лучше); правило
  кандидата (max OOF IC среди QA-passing) → **L2** (IC 0.0668). Это два независимых пре-регистрированных правила,
  не противоречие. **D4 строит политику на ОБОИХ L2+L3** (T-20261219-65, пре-рег зафиксирован ДО кода D4).
- **Диагностика (не гейт):** placebo L2 −0.036 «не хуже» книги кандидата −0.345 (направленный навык L2 в механике
  судьи ≈0); L5 (cross-slot attention) edge не извлёк — честно зафиксирован (ADR-0042); latency 300 имён L3 p50
  0.46 мс / L5 3.1 мс (≪ ADR-0040 p50≤10с); ECE L5 0.0004 ≤0.05 (in-sample); GPU peak 3.11 ГБ, 2.31 ч/прогон ×3 ≈ 6.9
  ≤ 12 GPU-ч ✓; ни одна ступень не достигает T-20261217-54 (порог только D5).
- **`test` ≥ 2025-04-24 не читался** (n_test=0 во всех 5 книгах, lookahead_ok, panel ≤ VAL_END); frozen (цель 3 %,
  риск, сплит 70/15/15, порог T-20261217-54) не тронуты; живая торговля запрещена (G7/G8).
- **Переход:** D3 → **D4** (T-20261219-65, пре-рег ДО кода) — «Сборка кандидата»: политика/сайзинг/risk-off/
  геометрия/тайминг ADR-0038/0039/0040 на L2+L3, cost-aware порог, latency 300 имён, стресс +15′/+60′, OOF
  train+val книга по T-20261217-54 как отчёт (не гейт); `reports/df-d4-20261220.*` + `tests/test_df_d4.py`.

## D2 — итог (2026-12-20; EXP-20261219-003, VER-20261219-003 reduced 2/2 A1+A2 PASS; полный pytest 2179 passed/1 skip на закрытии)

- **Immutable датасет/тензор-кэш 153u** (T-20261219-63, `src/nn_robot/data/hg_d2_features.py` 37 PIT-признаков,
  `hg_d2_dataset.py` 9 таргетов + кэш/манифест, `scripts/diag/hg_d2_20261219.py`; `reports/df-d2-20261219.{json,md}`,
  payload `6429437e…`, канон==RERUN ×2; кэш `data/processed/datasets/df-d2-20261219/`, features.raw f16 1197785×37
  `b9187185f2ad…`): 153 имени из 300 (1m-QA), **1 197 785 валидных час. баров / 20087 слотов / 1589 дн
  (2019-01-03…2025-04-23)**, `test` ≥ 2025-04-24 не читался; сплит по дням train **85.02% / val 14.98%**
  (внешний test отсутствует, n_test=0).
- **Таргеты (9):** `ret_net_h{1,4,8,24}` (fwd own-H close-to-close − 14.5 бп), `tp_before_sl_24` (SL 0.92/TP 1.20,
  delay-7 fill), `barrier_outcome_24`, `meta_ok`, `is_top5_h8`, `rank_pct_h8` (суррогат ранга).
- **QA/клип:** канон-кэпы (raw 1m-озеро 7 имён с искажением value/volume, vwap_dev до 5.2e7 бп) — пер-фич
  абсолютные PIT-safe кэпы только в кэш (raw — для QA): **clip 94 283 obs (7.87%)** = vwap_dev 74 100 +
  days_to_div 20 183; float16 |max| ≤ 6e4. Coverage: сектора 40/153 (obs 57.8%), опционы 4/153 (2.6% < 25% →
  вне датасета, флаг `opts_cov`). Инварианты все True (n_test=0, lookahead_ok, panel ≤ VAL_END, val ≤15%,
  детерминизм ×2). **Фикс по A1:** манифест без самозаписи (циклична по построению; целостность — через
  payload-канон + RERUN); тензоры не менялись.
- **Топ-риск для D3 (A2):** `days_to_div` может ссылаться на экс-дату, объявленную после слота s (forward-PIT,
  кавеат в манифесте); спарсити 70 %-NaN признаков на имputation.
- **Переход:** D2 → **D3** (T-20261219-64, пре-рег зафиксирован ДО кода) — модели на **GPU** (≤12 GPU-ч):
  лестница L1 ridge → L2 GBDT → L3 low-cap MLP → L4 TCN → L5 TCN+cross-attention на одних purged-фолдах
  (8 блоков, purge 8 + embargo 24 own-bar); метрики — top-k EV/precision@k/hit + книга судьи (средний IC —
  диагностика); правило парсимонии и правило выбора кандидата — в пре-реге; `run.json` обязателен.
  GPU подтверждён: RTX 5060 Ti 16 ГБ, sm 12.0, bf16.

## D1 — итог (2026-12-19; EXP-20261219-002, VER-20261219-002 reduced 2/2; полный pytest на закрытии)

- **6 событийно-условных гипотез с механизмом** (T-20261219-62, `src/nn_robot/signal/hg_d1_hypo.py`,
  `scripts/diag/hg_d1_20261219.py`, `tests/test_d1_hypo.py` 12; `reports/df-d1-20261219.{json,md}`, payload
  `813e073a…`, канон==RERUN ×3): судья G0 plan+guards, k=5, trail8/TP20, delay 7, allow=both, 7.25 бп/сторона;
  вход — первый собственный бар событийного дня; метрики в решательном пространстве (net EV/сделку, книга,
  стабильность по годам, CI, FDR BH q=0.10).
  | гипотеза | сделок | mean %/мес | maxDD | cost | **net EV/сделку** | стаб. | p vs comp |
  |---|---|---:|---:|---:|---:|---:|---:|
  | **H-div-pre** (див. пред-экз SHORT) | 55 | +0.124 | −11.41 | 0.018 | **+0.1632** | 3/7 | 0.4325 |
  | H-div-ex (день экс-д. SHORT) | 59 | +0.016 | −13.98 | 0.020 | +0.0195 | 3/7 | 0.5525 |
  | **H-shock** (удар+объём, реверс) | 319 | +0.248 | −11.32 | 0.104 | **+0.0560** | 4/7 | 0.3235 |
  | H-vol (объём ≥2, реверс) | 501 | −0.596 | −38.13 | 0.173 | −0.0856 | 0/7 | 0.958 |
  | H-gap (гэп, fade) | 384 | −0.345 | −36.58 | 0.135 | −0.0647 | 2/7 | 0.820 |
  | H-exp (экспирация, реверс) | 156 | −0.100 | −29.50 | 0.054 | −0.0461 | 3/7 | 0.6315 |
- База comp +0.074/−16.17 (matches G0). **FDR 0/6 значимых** — положительные книги (H-div-pre, H-shock)
  статистически не отличимы от базы (Δmean CI перекрывает 0). **Отбор (fallback): кандидатов 0** (ни
  trades ≥100 ∧ стаб. ≥5/7, ни чистое правило) → **отобраны 2 по point net EV: H-div-pre (+0.1632) и H-shock
  (+0.0560)** — диагностические зоны для D2, не альфа. Sanity (диагностика): lead H-div-pre placebo mean +0.124
  (не отделяет), стресс +15′ +0.152, знак сохранён. Инварианты все True (n_test=0 во всех 6 книгах, lookahead_ok,
  panel/div ≤ VAL_END, missed ≤1 %, детерминизм). `test` не читался; GPU не задействован (40u мала, CPU ~1.3 мин).
- **Переход:** D1 → **D2** (T-20261219-63) — признаки/таргеты под зонами H-div-pre (SHORT-зона пред-экз) и
  H-shock (удар+объём с реверсом); H-vol/H-gap закрыты как отрицатели механизма реверса на 40u; H-exp ≈ 0.


## D0 — итог (2026-12-19; EXP-20261219-001, VER-20261219-001 reduced 2/2; полный pytest на закрытии)

- **Статистика/постановки** (`src/nn_robot/data/hg_d0_stats.py`, `scripts/diag/hg_d0_20261219.py`,
  `tests/test_df_d0.py` 12; `reports/df-d0-20261219.{json,md}`, payload `b8a3962e…`, канон==RERUN ×2):
  дисперсия pooled 692k — рынок EW 36.3 % / сектор 11.21 % / имя 0.0 % / время 0.0 % / **идио 52.48 %**,
  overnight 8.23 %. Power: база 0.004 R/сделку → нужно **0.16 R** (0.304 % NAV) → **40.54×** к comp
  (+0.074/−16.17). Потолки (lookahead-инт.): hold-oracle top-5 H8 188.5 бп / H24 355.7 (hit 0.92);
  judge-oracle H8 **+1.227**/−3.87, H24 +1.500/−5.98. Event-study (net после 14.5 бп): **2 кандидата —
  див. пред-экз `DV_-5..-1` H8 −60.6 бп (n 15890, стаб. 7/7) и `DV_0` H8 −30.67 (n 3160, 6/6)**; MORN
  отвергнут (стаб. 3/3). **Средняя IC не инвариантна к top-k EV** (D1 IC −0.0059 ↔ книга +1.107/p@5 0.9472;
  D2 IC +0.2275 ↔ книга +0.573/p@5 0.0067) ⇒ метрики D3 — top-k EV/precision@k/hit. Инварианты все True
  (`n_test=0`, lookahead_ok, missed≤1 %, base_matches_g0); `test` не читался; `data/raw/forward` не используется;
  GPU не задействован (40u мала).
- **Переход:** `ALWAYS → D1` (T-20261219-62) — событийно-условные гипотезы с механизмом (5–8 шт., судья
  `judge_rollout_hourly`, отбор 2–3 по net EV/n/CI/стабильности/FDR); ключевой вход — див. пред-экз трек.

## Предыдущий план (2026-12-17, ревизия 3): [PLAN-20261217n «HOURGLASS-PORTFOLIO»](research/PLAN-20261217n-portfolio-hourglass.md)

**Промпт исполнителю: [PROMPT-20261217n-short](research/PROMPT-20261217n-short.md).** ·
**[простыми словами](research/PLAIN-20261217n-portfolio.md).**
**Решения: [ADR-0038](decisions/ADR-0038-hourglass-portfolio-hourly-restructuring.md) +
[ADR-0039](decisions/ADR-0039-hourglass-portfolio-drop-calendar-stop-and-hard-turnover-caps.md) +
[ADR-0040](decisions/ADR-0040-hourglass-portfolio-latency-and-runtime-margins.md).**

## Действующий план (с 2026-12-18): [PLAN-20261218p «GOAL-3»](research/PLAN-20261218p-goal3.md) — путь к 3.0 %/мес; **ревизия 2 — часовая частота**

- **Промпт:** [PROMPT-20261218p-short](research/PROMPT-20261218p-short.md) · **простыми словами:** [PLAIN-20261218p](research/PLAIN-20261218p-goal3.md) · **решение:** [ADR-0041](decisions/ADR-0041-goal3-plan-after-h1-kill.md).
- **Почему:** H1 (T-20261217-51) закрыт FAIL (`any_screen_pass=False`, тег `hg-H1-done`), kill-ворота сработали → H2 без пересогласования гейта не финансируется; связывает навык отбора (IC fwd20 0.015–0.043), не геометрия; hold-оракул +4.567/+6.8 — потолок.
- **Арифметика:** Σrisk ≤5 % ⇒ EV_R ≈ 0.6R на месячный оборот риска; «книга ≈ 10–24 × IC» ⇒ нужна IC ≈ 0.13–0.30 дневного горизонта (измерено 0.03–0.07); для часового объекта `IC_req` — из G0; `IC_bar = max(MDE₈₀(IC), IC_req/3)`.
- **Частота:** ревизия 3 требует часового управления («каждый час»); канон-судья H0/H1 дневной (`judge_rollout`) ⇒ числа H0/H1 — дневной объект, часовой НЕ измерялся; G0 строит часовой судья `judge_rollout_hourly` и часовую базу (comp, часовой реверс).
- **Волны** (T-20261218-55…60; пре-рег в TRIALS до прогона): **G0 ✅ «Сколько надо»** + часовой судья и база → **G1** часовые скрины и правила (H=8/24 ч: S_H0 часовые признаки, S_H1 +дневной контекст, S_H2 аукцион/overnight, S_U универсум до ~300, S_M market-context, S_ALL; абляции R правила, G геометрия) → **G2** событийный трек X5 в часовом судье (`sf_ds1`) → **G3** сборка кандидата (GPU только при G1 PASS ∧ IC ≥ IC_bar) → **G4** новая информация (G4.0 — запустить forward-сбор ADR-0022; триггер ≥60 сессий → экран, ≥130 → обучение) → **G5** freeze + один `test`.
- **Развилки (без вопросов владельцу, §4 плана):** G1 PASS ∧ IC ≥ IC_bar → G3; иначе → G2; G2 PASS → G3; G2 FAIL ∧ G1 FAIL → **X5 закрыт (`test` не сжигать) → G4 (D6)**; G3 FAIL → G3-fix ≤2 → G4; G4 FAIL или G5 FAIL → «план исчерпан» (`reports/hg-goal3-final-*`, запись чисел в STATE/journal).
- **Бюджет:** G0 ≤1 д → **закрыт ≈0.5 д**, G1 ≤3 д, G2 ≤2 д, G3 ≤3 д; весь план ≤15 рабочих дней; GPU только в G3; инварианты (цель/сплит/тайминг/риск/`test` до G5/frozen) — не трогать; прежняя развилка A/B/C закрыта этим решением.
- **G0 — итог (канон `reports/hg-g0-20261218.{json,md}`, payload `010fa78f…`, канон==RERUN ×2, EXP-20261218-002,
  VER-20261218-002 2/2):** часовой судья `judge_rollout_hourly` (T-20261218-55) — **D0-инварианты PASS** (детерминизм,
  n_test=0 — `test` с 2025-04-24 не читался, lookahead_ok, missed≤1 %, ≤5 позиций, finite) → **ветка D1 → G1**.
  Базы (plan+guards 7′, allow=both): comp +0.074/−16.17, reversal +0.219/−15.76, анкор дневной 0.584/−6.36.
  skill→money (H=24, 30 повт/ур): книга 0.01→0.11…0.12→0.368 %/мес (realised IC 0.106) — плоская.
  **IC_req(3.0)=1.244 (extrap), MDE₈₀(IC)=0.015, IC_bar = 0.4145** — гейт G1 (OOF IC ≥ IC_bar) жёсткий
  (дизайн; база не подгонялась). 12 новых тестов `test_hg_g0.py`. Следующее — **G1** (T-20261218-56).
- **G1 — итог (2026-12-18, тег `hg-G1-done`, EXP-20261218-003, VER-20261218-003 2/2; canon==RERUN ×2,
  `reports/hg-g1-20261218.{json,md}`, payload `095f1a83…`):** часовые скрины (T-20261218-56,
  `src/nn_robot/signal/hg_hourly_screen.py`, `scripts/diag/hg_g1_20261218.py`, `tests/test_hg_g1.py` 12).
  **FAIL: any_screen_pass=False, FDR 0/24, OOF IC всех 24 тестов ∈ [−0.0053, +0.0114] при IC_bar=0.4145.**
  40u база comp +0.074/−16.17; S_U (153 имени) −0.513/−39.99 — расширение универсума не помогает. Лучший
  книжный Δ (S_H1|ridge|H8: +0.859/−8.64, Δmean LB +0.166 p=0.02) отвергнут FDR (q=0.48) и IC — артефакт МС.
  Метки заморожены (H=8 ret≥+1 %/dd≥−1.5 % — 18.1 %; H=24 ret≥+2 %/dd≥−3 % — 17.7 %); эмбарго = H слотов;
  no-lookahead PASS. **§4: G1 FAIL → D4 → G2** (событийный трек X5 `sf_ds1` в часовом судье, полный H3-гейт,
  T-20261218-57) — немедленно. test не читался; frozen не тронуты; CPU-only.
- **G2 — итог (2026-12-18, тег `hg-G2-done`, EXP-20261218-004, VER-20261218-004 2/2; канон==RERUN ×2,
  `reports/hg-g2-20261218.{json,md}`, payload `f6b095d1…`):** событийный трек X5 в часовом судье
  (T-20261218-57, `src/nn_robot/signal/hg_hourly_event.py`, судья + `sides` SHORT-зеркало,
  `scripts/diag/hg_g2_20261218.py`, `tests/test_hg_g2.py` 11). **FAIL по полному H3-гейту:**
  **any_scenario_pass=False, FDR 0/4, OOF IC не определён** (разреженный трек: ≤6 конечных ячеек/слот,
  0 слотов ≥20 имён → гейт IC ≥ IC_bar=0.4145 провален по построению, честно). **525 usable событий на 40u**
  (M1a short 247, M1b long 278) из 1636 train/val. База comp +0.074/−16.17 (без изменений;
  `sides=None` байт-идентичен long-only). Книги: presence_both −0.134/−23.46 (cost 0.049, 1.86 сд/мес),
  presence_long −0.065/−15.04, presence_short −0.106/−21.05, dyield_both +0.059/−14.44 — все Δmean<0 к базе.
  **§4: G2 FAIL ∧ G1 FAIL → D6 → X5 закрыт (`test` не сжигать) → G4 (D6)** — немедленно, по триггеру
  T-20261218-59 (forward-сбор ADR-0022 / опционы IV-skew). test не читался; frozen не тронуты; CPU-only.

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
- **Следующее — H1 (ВЫПОЛНЕНО 2026-12-18 — see next section).** Скрины качества/реструктуризации (GBDT/ridge +
  портфельные правила; OOF mean/p5/worst/maxDD, cost drag, placebo, FDR; **+ абляция геометрии выходов**),
  гейт: улучшение к базе (Δmean>0 или ΔmaxDD<0, CI LB>0) + отчёт расстояния до цели; стресс +15′ знак сохранён.

## H1 — итог (2026-12-18, тег `hg-H1-done`; EXP-20261218-001, VER-20261218-001 reduced 2/2; полный pytest
## 2082 passed, 1 skipped)

- **FAIL по гейту улучшения (`any_screen_pass=False`):** дневные PIT-скрины качества (ridge/HGB, raw+rank,
  F1–F8, OOF expanding-window 8 блоков, эмбарго 20д, seed 20261218) поверх базы `comp` не дают
  статистически устойчивой книги (`reports/hg-h1-20261217.{json,md}`, payload `877634bb…`,
  канон==RERUN ×2; `src/nn_robot/signal/hg_screen.py`, `scripts/diag/hg_h1_20261217.py`,
  `tests/test_hg_h1.py` 12).
- **Книги (plan+guards 7′, vs база +0.584/−6.36):** **gbdt_rank +0.706/−8.23** (Δmean +0.122, LB −0.256 —
  лучший, НЕ значим), ridge_rank +0.208/−21.66, gbdt_raw +0.496/−9.62, ridge_raw +0.483/−7.10.
  **FDR BH q=0.10 — ни одного значимого** (p 0.30…0.95). Precision@5: ridge_rank 0.304 (lift 1.13),
  gbdt_rank 0.283; family F1..F6 IC fwd20 −0.018…+0.045 ≈ база.
- **Абляция геометрии выходов (обязательная, из H0-развилки):** hold-подобный выход (новая опция
  `exit_mode='hold'` 20д в `judge_rollout`; default `'stop'` byte-identical — H0-канон не переснимался,
  29 H0-тестов PASS) на реализуемых скринах +0.28…+0.44 %/мес **НЕ восстанавливает hold-оракул
  +4.567/+6.8** — связывающее ограничение не геометрия, а отсутствие навыка отбора (near-zero lift).
  Narrow trail4/TP8 на лучшем gbdt_rank +0.854/−9.43 (незначимо, LB −0.229).
- **Гейты:** стресс +15′ знак сохранён (+0.608), +60′ +0.328/−8.60 (отчёт); placebo_worse True
  (+0.314 < +0.706); cost drag ≤0.30 (0.018), missed ≤1 %, `n_test_in_aggregates=0`, `lookahead_ok=true`;
  test не читался; цель НЕ достигнута (mean +0.706 / p5 −2.779 / worst −4.687 / maxDD −8.23;
  gaps mean −2.29, worst −1.69, maxDD +1.77, p5 +0.22).
- **Kill-ворота H1 сработала (пре-рег):** ни один скрин/семейство не улучшает базу → **H2
  (GPU Portfolio-модель, T-20261217-52) по пре-регу НЕ финансировать как есть** (transfer-гейт «над лучшим
  H1» бессмыслен: лучший H1 ≈ база). **Решение владельца по следующему шагу — «Открыто владельцу».**
- **Открыто владельцу (следующий шаг):** (A) H1-loop — расширить признаки/лейблы/правила (часовые/MoE
  признаки, cross-asset/market-контекст, метки с горизонтами >20д, правила реструктуризации) и повторить
  скрины — дешёвое прямое продолжение; (B) всё же H2 с явным caveat (пересогласовать гейт); (C)
  ре-планирование объекта/данных (no-idle ADR-0024). Автор: (A) как низкозатратное продолжение; решение
  за владельцем.

## Предыдущие планы (история — закрыты/superseded; числа и документы: [journal/](journal/README.md), [archive/STATE-history-2026-12.md](archive/STATE-history-2026-12.md), EXP-*, VER-*, reports/)

- **HOURGLASS** (2026-12-17, ревизии 1–3): [PLAN-20261217n-portfolio-hourglass](research/PLAN-20261217n-portfolio-hourglass.md) + [PLAN-20261217m-hourglass](research/PLAN-20261217m-hourglass.md); ADR-0036/0037/0038/0039/0040; H0/H1 — итоги выше и в STATE §0.
- **EVENT-FOUNDRY** (закрыт weak 2026-12-17): [PLAN-20261215k-event-foundry](research/PLAN-20261215k-event-foundry.md); ADR-0034; E0 ✅ / E1 ❌ / E2 ❌ / E3 weak (max SK 0.0738); продукт-минимум X5 сохранён (в GOAL-3 закрыт как альфа-трек на G2, G-FREQ-конфликт частоты остаётся для S7).
- **SIGNAL-FORGE** (закрыт S6 PASS 2026-12-15): [PLAN-20261213j-signal-forge](research/PLAN-20261213j-signal-forge.md); ADR-0033; S0–S6, SF-DS1; продукт по умолчанию = правило dyield + издержки (futures-нога 2.1 бп) + широта (X5).
- **FORCED-FLOW** (superseded 2026-12-13): [PLAN-20261211i-forced-flow](research/PLAN-20261211i-forced-flow.md); ADR-0032; F0–F3/F6; M1 — непрерывная форма E1, M2 PASS (аукцион 18:45), implied-нога KILL.
- **EVENT-FIRST / LP-NET / IR-LEDGER / IC-FIRST / акции / фьючерсы** (2026-12-07…12-10, superseded/closed NO_GO): PLAN-20261210h / -20261210g / -20261209f / -20261208e / -20261207c / -20261207b — ссылки и числа в journal/ и archive; фьючерсный контур на паузе (F0/F1/U1/U1b/U2/U3), фьючерсный `test` не читался.
