# PLAN-20261220t — «HARVESTER-1H»: часовой кросс-секционный отбор крупных движений (long/short, горизонт-выровненный harness, decision-focused обучение)

- **Статус:** действующий план с 2026-12-20 (продолжение PLAN-20261219s: D0–D4 закрыты, D5 не запускался по
  ADR-0044). Ветка `wip/lp-net`. **Бюджет:** ≤8 рабочих дней, ≤20 GPU-ч (RTX 5060 Ti 16 ГБ).
- **Решения:** [ADR-0045](../decisions/ADR-0045-horizon-exit-harness-judge-v2.md) (judge v2 / horizon-exit,
  предложено), [ADR-0042](../decisions/ADR-0042-data-first-gpu-nn-ban-derived-gates.md) (без производных
  порогов и терминала), [ADR-0044](../decisions/ADR-0044-test-only-on-goal-achieved.md) (`test` — только при
  цели), [ADR-0038](../decisions/ADR-0038-hourglass-portfolio-hourly-restructuring.md) /
  [ADR-0039](../decisions/ADR-0039-hourglass-portfolio-drop-calendar-stop-and-hard-turnover-caps.md) /
  [ADR-0040](../decisions/ADR-0040-hourglass-portfolio-latency-and-runtime-margins.md) (риск/геометрия/тайминг).
- **Промпт:** [PROMPT-20261220t-short](PROMPT-20261220t-short.md). **Пре-рег:** T-20261220-67…72
  ([TRIALS](../experiments/TRIALS.md)). **Диагностика-основание:** [reports/hh-p0-20261220](../reports/hh-p0-20261220.md).

## 0. Отправная точка: три числа (probe HH-P0, воспроизводимо, `test` не читался)

1. **Потолок канонического судьи** (`judge_rollout_hourly`, trail 8 %/TP 20 %, plan+guards) с идеальным
   оракулом (будущая 8-баровая доходность): **+1.778 %/мес, 2.79 сделки/мес** (201 вход, 40 523 drift-отказа,
   177/201 выходов — дневной стоп; с `allow=None` +1.795 %/мес); fwd24-оракул +1.731; trail 2/3/5 % —
   +2.10/+2.37/+1.98; trail 2 %/TP 4 % с `allow=None` +3.72; >3 % при штатной геометрии — только без guards
   (+3.50); random −0.451 %/мес. ⇒ **этот harness даёт 1.8–2.1 %/мес на штатной геометрии для любой модели**.
2. **Горизонт-выровненный harness** (SL x, TP = 2x, time-exit H, guards): оракул **+8.92 %/мес / 52.7 сделки/мес
   / EV +91.5 бп/сделка / maxDD −7.17**; random −1.90 %/мес; SL 2 %/TP 4 %: +16.27 %/мес. **Реалистичный
   harness** (gap-fill + выход по собственным барам с потолком + PIT-ликвидность, верификация V):
   оракул **+10.94 %/мес (SL 1.5 %) / +18.39 %/мес (SL 2 %) / +11.77 % (risk-on)**; random −1.78 %/мес.
   Требуемый EV/сделку для 3 %/мес = 3 %/(0.2 × N) ⇒ **34 бп при 44 сделках/мес, 21 бп при 70, 18 бп при 85**.
3. **Базовая модель** (LGBM, цель = кросс-секционный rank-pct доходности 8 own-баров, 37 признаков df-d2,
   train ≤2023-09-12 → val 2024-06-04…2025-04-23, 238 дн): IC 0.0858; **signed top-5 EV +37.3 ± 3.2 бп**
   (17 260 ставок; random −14.9); без дивидендных признаков (PIT-честно) +21.3 ± 3.5; **книги val под
   реалистичным harness: +0.2…+4.0 %/мес** (в зависимости от геометрии и потолка удержания; EV/сделка
   +25…+59 бп, maxDD −9…−14 %, p5 −2…−6 %); MSE-таргет даёт EV −11.3 бп (edge нет), long-only top-5 ≈ 0
   (edge кросс-секционный). **Дефекты первого прохода (V):** нет gap-fill (книга val noDiv SL 2 %/TP 4 %:
   +4.652 → −1.013 %/мес), нет фильтра ликвидности, шорт-доходность `entry/x−1` вместо `1−x/entry`,
   time-exit по слотам панели вместо собственных баров (исправлено в ADR-0045 §2–3, §1).
   Утечки: перемешанные ярлыки −16.1 бп (≈ random), сдвинутый вперёд таргет −3.1 ± 2.1, независимый
   пересчёт EV совпал, D2 PIT-тесты зелёные.

**Вывод (не «стена», а адрес):** сигнал в часовой кросс-секции **есть** (rank-цель + signed-ставки,
+21…+37 бп на ставку), но (i) канонический harness его не монетизирует (ёмкость ×20, drift-отказ, дневной
стоп по intraday-low); (ii) под реалистичным исполнением базовая модель даёт EV/сделка +25…+59 бп, но
**книга +0.2…+4.0 %/мес** — теряет на простоях/защитах и на разбросе по вариантам harness; это **не
кандидат**; (iii) дивидендные признаки дают ~+16 бп и имеют PIT-кавеат — обязателен фикс (H0); (iv) окно
val одно (10 мес) — нужен purged walk-forward по всему train+val (H2/H4).

## 1. Цель, инварианты, метрики

- **Цель:** 3.0 %/мес. **Единственный числовой порог — T-20261217-54 (не менять):** `mean ≥ 3.0 %/мес ∧
  p5 ≥ −3.0 ∧ worst ≥ −3.0 ∧ maxDD ≥ −10 ∧ CI LB > 0 ∧ placebo`, cost drag ≤ 0.30 %/мес, missed ≤ 1 %;
  книга считается `judge v2` (ADR-0045) + отчёт по каноническому судье рядом; `test` (≥ 2025-04-24) —
  ровно один раз на H5 (ADR-0044: только при достижении цели).
- **Инварианты:** сплит 70/15/15 (train ≤2023-09-12 / val ≤2025-04-23 / test ≥2025-04-24); `test` не читать;
  PIT; 14.5 бп RT; k ≤ 5; ≤1 на кластер; `f_i ∈ [0.25 %, 1.5 %]`, Σrisk ≤ 5 %; gross ≤ 100 % без плеча;
  `TP ≥ 2×SL` всегда; SL-first; время решения — закрытие часового бара, вход ≥ T+7 мин (ADR-0040); пустой
  портфель штатен; живая торговля запрещена (G7/G8); `data/raw/forward` не использовать; 1m-хранилище
  содержит test ⇒ hard-cut ≤ `VAL_END` с assert; субагентов ≤ 2 одновременно.
- **Метрики решения:** EV бп/сделка (net), hit TP-раньше-SL, `mean/p5/worst/maxDD` книги judge v2,
  trades/мес (ёмкость 40–120), cost drag, precision@k, placebo. Средняя IC — только диагностика.

## 2. Принципы (что запрещено)

1. Запрещены производные абсолютные пороги и терминал «план исчерпан» (ADR-0042).
2. Запрещено судить модель по средней IC и по long-only top-k: решение — signed top-k в judge v2.
3. MSE-обучение на доходности — только как baseline-контроль (B0), не как основной протокол.
4. Запрещено использовать дивидендные признаки без PIT-фикса (дата объявления ≤ t); до фикса — исключены.
5. Каждый отчёт с числами — в `reports/`, гипотеза и критерии — в TRIALS **до** прогона; все триалы (в т.ч.
   неудачные) логируются; тест — один раз; frozen-файлы read-only.

## 3. Волны (H0–H5)

### H0 — канон + judge v2 + PIT-фикс (0.5–1 д; CPU; T-20261220-67)

1. `src/nn_robot/signal/hh_harvest_judge.py` — детерминированный numpy-судья `judge v2` (ADR-0045; параметры
   заморожены до кода): `sides ∈ {0,±1}`, `r = side×(exit/entry−1)`, SL 2 % (или ATR 1.5–3 %), TP = 2×SL,
   H ∈ {4,8,24} собственных баров, **выход по времени = собственные бары H ИЛИ потолок `wall_cap` ≤ 2×H
   слотов**, **`gap-fill`** (бар открылся за уровнем → исполнение по open), SL-first, трейлинг только в
   улучшающую сторону с инвариантом `TP ≥ 2×SL`, guards (дневной стоп 2 %/−3 % по close NAV; чекпоинт −3 %
   по дневным close, state-based release), пропуск кандидата без фила (без `break`), **PIT-фильтр
   ликвидности** (медианный часовой оборот по train ≥ 3 млн ₽ — порог фиксируется в H0), `warmup 60` дн.
   **Мост-инвариант:** книги `judge v2` на оракуле/random воспроизводят числа верификации V
   (`reports/hh-p0-20261220.md`): оракул SL 1.5 %/H8 +10.94 %/мес, SL 2 %/H8 +18.39 %/мес, random −1.78 %/мес.
2. `tests/test_hh_judge.py` (≤12 тестов): TP≥2×SL в каждой сделке, SL-first, шорт-зеркало (и корректная
   доходность шорта), gap-fill, time-exit по собственным барам + потолок, guards, детерминизм, `n_test=0`,
   no-lookahead (шок после t), cost/missed, PIT-ликвидность (порог только по train).
3. `scripts/diag/hh_h0_20261220.py`: канон probe HH-P0 → `reports/hh-h0-20261220.{json,md}`,
   `канон == RERUN ×2`, EXP-20261220-002, VER reduced 2/2.
4. Дивиденды PIT: `days_to_div`/`div_pre_window`/`div_ex_day` пересобрать по дате объявления
   (`announcement_date ≤ t`) или исключить; зафиксировать в манифесте.

### H1 — датасет v2 `df-h1` (1.5 д; CPU/I-O + GPU-срезы; T-20261220-68)

- 1m-озеро 300 имён (hard-cut ≤ `VAL_END`): BVC signed-volume (Easley, López de Prado, O'Hara 2012),
  VPIN-прокси, realized skew/kurt (Amaya et al. 2015), jump-тест (bipower), Amihud (2002), VWAP-dev,
  range-pos, active-minute density, аукционные/пограничные эффекты (10:00, 18:00), time-of-day.
- Кросс-актив/режим: IMOEX hourly PIT (лаги), EW-рынок, breadth/dispersion, секторные остатки,
  overnight gap, дни до экспирации, дивиденды PIT; лаги 1–3 слота.
- Таргеты: `ret_net` H ∈ {2,4,8,24}; `rank_pct` внутри слота; барьерные исходы (SL 2 %/TP 4 %, H 8/24;
  SL 1.5 %/TP 3 %); `meta` (успех сетапа); `magnitude` (|move| ≥ ATR-порога).
- Кэш f16 memmap + манифест SHA256 + QA + тесты no-lookahead; `n_test_in_aggregates = 0`.

### H2 — лестница моделей и decision-focused обучение на GPU (2.5 д, ≤12 GPU-ч; T-20261220-69)

- **B0** baseline rank-pct LGBM (37 признаков df-d2, воспроизводит probe); **B1** GBDT-rank
  (lambdarank/попарный, GPU hist) на df-h1; **B2** CatBoost/ridge.
- **N1** MLP multitask: голова ранга (listwise CE/ListNet по рангу внутри слота), голова 3-класса барьера
  (TP/SL/timeout), голова magnitude (quantile/Huber), голова meta.
- **N2** per-name причинный TCN по 1m/5m (multi-resolution) + табличная голова.
- **N3** cross-sectional Transformer: имена как токены слота, market-state token, market-guided gating
  (MASTER-стиль, Li et al. AAAI 2024), temporal routing (TRA-стиль, Lin et al. KDD 2021), pretraining
  masked-patch на 1m (PatchTST-стиль, Nie et al. ICLR 2023) → fine-tune.
- **N4** mixture-of-experts по режиму (vol/breadth) с маршрутизатором (OT/TRA-стиль).
- **E** мета-модель (P(TP раньше SL | кандидат)), изотоническая калибровка на OOF, conformal-abstention.
- **Decision-focused loss:** дифференцируемый top-k (Blondel et al. ICML 2020) / SPO+ (Elmachtoub &
  Grigas) на утилите «сумма signed net-return топ-k слота»; сравнение с rank-pct CE на одних фолдах.
- **Протокол:** purged walk-forward CV (8 блоков, purge 8 / embargo 24 own-bar, fold 0 warm-up), один набор
  фолдов для всех ступеней; 5 сидов на NN; bf16; early stop/калибровка только на val; CPCV/PBO для
  топ-конфигураций; FDR по конфигам; ансамбль — constrained logit stacking / rank-average с весами OOF.
- **Оценка:** judge v2 (EV/сделку, mean/p5/worst/maxDD, trades/мес, cost drag), placebo, стресс +15′/+60′,
  latency 300 имён. Правила парсимонии и выбора кандидата фиксируются в TRIALS до прогона.

### H3 — политика и ёмкость (1 д; T-20261220-70)

- Per-trade геометрия (SL=ATR×m ∈ [1.5 %, 3 %], TP=2×SL, H по модели), entry-политика (signed top-k,
  δ-гейт по ожидаемому EV, гистерезис/cooldown), портфель (k=5, ≤1 кластер, вес `nav/k`), ликвидностный
  PIT-фильтр (медианный оборот/спред по train), cost drag ≤ 0.30 %/мес, trades 40–120/мес, latency 300
  имён (p50 ≤10 с / p95 ≤30 с), стресс +15′/+60′.

### H4 — OOF-книга train+val и отчёт T-20261217-54 (1–2 д; T-20261220-71)

- Полная OOF-книга (walk-forward, train+val), отчёт по пунктам T-20261217-54 (report), placebo, FDR,
  yr-stability; при достижении — кандидат, иначе ≤2 итерации признаков/моделей (все в TRIALS, с числами).

### H5 — freeze + один `test` (≤1 д, ≤2 GPU-ч; T-20261220-72)

- Только если T-20261217-54 достигнут (ADR-0044): fit train+val (85 %), model card `MDL-…`, манифесты,
  SHA256, **один** прогон `test` (≥2025-04-24). PASS → freeze/deploy (G7/G8); FAIL → `test` сожжён, честный
  отчёт; новый цикл — только на новых данных/объектах.


## 4. Структуры модели и обучения: что пробуем (и как проверяем числом)

| Идея | Механизм | Как проверяется (число) |
|---|---|---|
| Кросс-секционная ранговая цель (ListNet/rank-pct CE) | отбор топ-k — задача ранжирования; MSE по доходности тратит ёмкость на уровень, а не на порядок | signed top-5 EV/сделку vs MSE-контроль (probe: +37.3 vs −11.3 бп) |
| Signed long/short ставки | edge кросс-секционный (long-only ≈ 0); рынок дрейфует | EV(signed) − EV(long-only); gross ≤ 100 % |
| Decision-focused loss (soft top-k / SPO+) | напрямую максимизировать утилиту «сумма net-return отобранных top-k» | ΔEV к rank-pct CE на одних фолдах; PBO |
| Factorize magnitude × direction | крупные движения предсказуемы по magnitude (вола/jump/attention), направление — отдельная голова; торгуем только magnitude-хвост | precision@k по |move|, EV на хвосте, hit-rate TP-раньше-SL |
| Competing-risks hazard (TP/SL/timeout) | выход — гонка барьеров; дискретная модель выживания (MTLR-стиль, Fotso 2018) даёт P(TP first) и ожидаемое время | калибровка P(TP first) (ECE ≤ 0.05), EV в judge v2 |
| Meta-labeling + conformal abstention | фильтр «стоит ли торговать кандидата» поверх primary-модели (López de Prado 2018) | precision/EV до/после; доля abstention; покрытие |
| Cross-sectional Transformer + market gating (MASTER/TRA) | кросс-имя внимание + роутинг паттернов; рыночный токен как gate | OOF EV vs LGBM; PBO; латентность |
| TCN по 1m/5m (multi-resolution) | микроструктурный контекст часа (BVC-поток, всплески, VWAP-dev) | ΔIC/ΔEV vs табличная B1; абляция каналов |
| Self-supervised pretraining (PatchTST-стиль) на 1m | 300 имён × 7 лет 1m — большой неразмеченный корпус; masked-patch → fine-tune | ΔEV vs обучение с нуля (тот же бюджет эпох) |
| Regime MoE (vol/breadth) + DoubleAdapt/DDG-DA | режимы и concept drift; адаптация данных/модели к сдвигу | EV по годам/режимам; min год; стабильность |
| Deep ensembles (5 сидов) + stacking | дисперсия предсказаний → abstention; diversity penalty | EV ансамбля vs средней модели; ECE |
| Дивидендный PIT-канал | дивидендный календарь как событие (ex-date) с датой объявления | EV с/без при строгом PIT (probe: +16 бп) |

## 5. Git и сохранение прогресса (обязательно)

- **После каждой волны:** пре-рег в TRIALS **до** кода → код + тесты → `.\scripts\test_fast.ps1` после
  каждой правки (≤60 с) → полный `pytest` на закрытии волны → `канон == RERUN ×2` → EXP-…, VER-… (reduced
  2/2) → **commit + push `wip/lp-net` + tag `hh-H<k>-done`** → STATE/NEXT/journal/TRIALS обновлены.
- **WIP-коммит не реже ±60 мин**; незавершённое — в `wip/<topic>`, `main` — только после 6 PASS/DoD.
- **Никогда не коммитить:** `.env`, `.venv`, токены, `data/raw/*`, `data/processed/datasets/*` (только
  манифесты), `artifacts/*`, сырые `logs/*`; отчёты — `reports/*.md|json`; кэши — `.tmp/` (gitignored).
- Перед commit: `git status`, `git diff --cached`, скан секретов/крупных файлов.
- Неудачная волна = коммит FAIL-отчёта с числами (история провалов не удаляется, RULES §4).

## 6. Бюджет и стоп-условия

- **Время:** H0 ≤1 д; H1 ≤1.5 д; H2 ≤2.5 д; H3 ≤1 д; H4 ≤2 д; H5 ≤1 д; всего ≤8 рабочих дней.
- **GPU:** ≤20 GPU-ч (H1 срезы ≤2; H2 ≤12; H3 ≤2; H4 ≤2; H5 ≤2). Одна GPU-очередь.
- **CPU-джобы > 5 мин** — только I/O (сборка 1m-признаков) с обоснованием в EXP.
- **Стоп-условия:** только нарушение инвариантов (баг) или физическая недоступность данных. Терминал
  «план исчерпан» не применяется.

## 7. Что считается выполнением плана

1. H0: judge v2 + тесты + канон probe (reduced VER 2/2), ADR-0045 (решение владельца зафиксировано).
2. H1: immutable `df-h1` + QA + тесты no-lookahead, манифест SHA256.
3. H2: лестница B0–B2/N1–N4/E на GPU, OOF-числа всех ступеней, `run.json` (git SHA, seed, manifest SHA,
   GPU/VRAM/время), ансамбль.
4. H3–H4: политика, OOF-книга train+val, отчёт по T-20261217-54 (оба судьи), placebo/FDR.
5. H5: один `test` (только при цели) + model card; commit + push + теги по волнам; STATE/NEXT/journal.

## 8. Исследования-ориентиры (структуры и обучение)

- MASTER: Market-Guided Stock Transformer (Li et al., AAAI 2024, arXiv:2312.15235).
- TRA: Temporal Routing Adaptor + Optimal Transport (Lin et al., KDD 2021, arXiv:2106.12950).
- DoubleAdapt (Zhao et al., KDD 2023, arXiv:2306.09862); DDG-DA (Li et al., AAAI 2022) — concept drift.
- SPO+ / Smart «Predict, then Optimize» (Elmachtoub & Grigas, arXiv:1710.08005) — decision-focused loss.
- Fast Differentiable Sorting and Ranking (Blondel et al., ICML 2020, arXiv:2002.08871).
- PatchTST (Nie et al., ICLR 2023, arXiv:2211.14730) — masked-patch pretraining.
- Deep survival MTLR (Fotso, 2018, arXiv:1801.05512); DeepHit (Lee et al., AAAI 2018) — competing risks.
- López de Prado (2018) — triple-barrier, meta-labeling, purged CV; Bailey et al. — PBO/CPCV.
- Gu, Kelly, Xiu (2020, RFS) — эмпирические ML-факторы; Guijarro-Ordonez, Pelger, Zanotti (2021) — deep
  statistical arbitrage; Gao, Han, Li, Zhou (2018, JFE) — market intraday momentum; Heston, Korajczyk, Sadka
  (2010, JF) — intraday reversals; Lou, Polk, Skouras (2019, JFE) — overnight vs intraday; Bali, Cakici,
  Whitelaw (2011, JFE) — MAX-эффект; Amihud (2002); Amaya et al. (2015, JFE) — realized skewness;
  Easley, López de Prado, O'Hara (2012) — VPIN/BVC; Lakshminarayanan et al. (2017) — deep ensembles;
  Angelopoulos & Bates (2021) — conformal prediction.

## 9. Ссылки

- [STATE](../STATE.md) · [NEXT](../NEXT.md) · [TRIALS](../experiments/TRIALS.md)
- [ADR-0045](../decisions/ADR-0045-horizon-exit-harness-judge-v2.md) ·
  [ADR-0042](../decisions/ADR-0042-data-first-gpu-nn-ban-derived-gates.md) ·
  [ADR-0044](../decisions/ADR-0044-test-only-on-goal-achieved.md)
- [PLAN-20261219s](PLAN-20261219s-data-first-gpu-nn.md) (предыдущий; D0–D4 закрыты) ·
  [reports/hh-p0-20261220](../reports/hh-p0-20261220.md)
- Код: `src/nn_robot/signal/hg_hourly_judge.py` (канонический судья), `src/nn_robot/data/hg_d0_stats.py`
  (`forward_own_returns`), `scripts/diag/hh_p0_*.py` (зонд HH-P0)

