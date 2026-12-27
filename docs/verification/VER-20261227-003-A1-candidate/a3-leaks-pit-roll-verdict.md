# VER-20261227-003-A1-candidate — A3 (утечки / point-in-time / roll / survivorship)

- **Роль:** A3 — верификатор PIT/утечек/roll/survivorship кандидата `k=3, q=0.85` (PLAN-20261227x SURGE-3,
  T-20261227-102; пре-рег в `docs/experiments/TRIALS.md` §T-20261227-102).
- **Дата:** 2026-12-28. **Работал слепо** (вердиктов A1/A2 не читал).
- **Артефакты:** `scripts/diag/surge_a1_accept_20261227.py` (батарея), `scripts/diag/probe_gate_k3_20261227.py`
  и `verify_gate_k3_20261227.py` (книга кандидата), `scripts/diag/surge_d0_20261224.py` (`_load_impl`, ATR),
  `src/nn_robot/signal/surge_judge_v5.py`, `hh_harvest_judge.py`, `hg_hourly_judge.py`,
  `data/processed/datasets/df-c1-20261225/manifest.json`, EXP-20261225-002, P1/P2-харнессы, feature-builder
  `hg_d2h1_features.py`, universe-builder `hg_g1_build_su_300.py` / `hg_g1_build_su_entry.py`.
- **Слепые числовые проверки (эта сессия):** `reports/surge-p2-20261225-real-b.S.npz` → `gbdt70` shape
  **(20087, 153)**; кэш `.tmp/hg_hourly_300.parquet` → **153 secid**, min_day 2019-01-03, **max_day
  2025-04-23 == VAL_END**; слоты 20087. Покрытие gbdt70: 18 128/20 087 слотов с ≥1 финитной ячейкой,
  train 12 144 / val 5 984 слотов, ~78.8 имён/слот в val; **max слот с финитным скором = 2025-04-23 23:00**
  (== VAL_END, test-строк нет).

## Вердикт: **PASS**

Все 7 направлений проверки подтверждены кодом (`file:line`) и числовыми пробами. Утечек point-in-time,
lookahead, roll и survivorship в кандидатной пайплайне не обнаружено. BLOCKER/HIGH — **0**. MED — 1
(не PIT-дефект, передача в A5/PBO). LOW — 3 (документационные/граничные замечания).

## Таблица проверок

| # | Проверка | `file:line` | Находка | Оценка |
|---|---|---|---|---|
| 1 | Сплит-дисциплина и провенанс скора gbdt70 (OOF, без val/test-утечки; max_day ≤ VAL_END) | `surge_p2_20261225.py:641-656` (`make_folds`/`model_oof_cv`), `surge_p1_20261225.py:288-297` (relabel split→train), `hg_d3_cv.py:147-237` (purge 8/embargo 24 own-bars, fold 0 warm-up), `surge_a1_accept_20261227.py:143-144,235`; EXP-20261225-002 §3 (канон==RERUN ×2, payload `e2b45f37…`); manifest df-c1 (n_test=0, hard-cut ≤ VAL_END) | gbdt70 — OOF по внешним фолдам 1..7: каждая ячейка предсказана моделью, обученной только на строго более ранних (purged/embargoed) ячейках; fold 0 (warm-up) → NaN (снижение покрытия, не утечка). df-c1 без test; кэш и панель жёстко обрезаны на VAL_END; **численно max слот со скором = 2025-04-23 23:00**. Гард в батарее: assert `n_test_in_aggregates==0` на каждом прогоне (`surge_a1_accept:235`). | PASS |
| 2 | 7 фич гейта M2 PIT; logit/Z/q — только train (hidx≤TRAIN_END); `v=rolling(60).std` — казуальность | `surge_a1_accept_20261227.py:152-176,189-216`; `probe_gate_k3_20261227.py:24-26,44-46` | Все 7 фич слот-локальны/прошлы: dev.std & sd_g — строки скора слота; `v[i]=rolling(60,30).std(mk)` — окно [i−59, i] (только прошлое; расчёт на полном ряду с последующим подмножеством допустим — в точке i используются только mk[0..i]); `n_names`, `hour`, `mk64[i]=ew_mkt_ret_1h` (каузально, ≤ слота), `h11`. q90v, масштаб (медиана/mean/std) и порог q — **только** по hidx≤TRAIN_END (канон) / строки<eval (nested, `surge_a1_accept:418-434`). `ret24m` (label) — только supervision y и диагностика, не вход гейта. | PASS |
| 3 | k_sl ATR: каузальный, по собственным барам, без centred-окон | `surge_d0_20261224.py:160-172`; `surge_judge_v5.py:406-413` | TR/prev по собственным валидным барам (`prev = [cl0,cl[:-1]]`), `rolling(20, minp=8).mean()` — назадсмотрящее, не центрированное; пишется только в валидные бары; всякое `atr_arr[s,col]` только при `isfinite(C[s])` (v5:359). `SL_i=max(0.02, 2.0·ATR20_i)` — канон (k_sl=2.0 в `surge_a1_accept:70,228`; ADR-0049/0052). | PASS |
| 4 | Книга/судья: gap-fill по open того же бара; вход ≥T+7′; liq train-only; vol-target отсутствует | `surge_judge_v5.py:256-276,353-356,392-402`; `surge_d0_20261224.py:136-137`; `hh_harvest_judge.py:104-131`; `surge_a1_accept:223-237` | gap-fill — open того же бара (известен на s). Вход через entry_map (delay=7; `hg_g1_build_su_entry.py:34`; `build_hourly_entry_table` «first 1m bar ≥ T+7′, next-session для последнего часа»; audit `fill_semantics` v5:468) — реальная задержка исполнения, не lookahead. `train_liquidity_mask` — только hidx≤TRAIN_LIQ_END (2023-09-12) — PIT. `w_scale` не передаётся (None) — vol-targeting выключен, скрытого масштабирования нет. | PASS |
| 5 | Survivorship: универсум не по будущим доходностям; выходы имён — через valid-маску | `hg_g1_build_su_300.py:29-52`; `surge_judge_v5.py:358-359,392-396`; manifest df-c1 (n_names 153) | Универсум = **все** имена в 1m-leak (`data/raw/moex_shares/RUN-…/candles`, all dirs), прошедшие QA по числу баров (≥500 часовых) — критерий доступности данных, не будущих доходностей. Численно кэш = 153 имени. Имена без бара в слоте → valid=False → исключены (`isfinite(C[s])`); отсутствие fill → `n_missed_fill` (отчёт). Survivorship-выбора «по выжившим» нет. | PASS |
| 6 | Roll (фьючерсы) — только информативно; `mk` назадсмотрящий | `surge_a1_accept:156-176` (7 фич без days_to_exp/sector), `hg_d2h1_features.py:257-281`, manifest caveats (G2 futures shift-1) | Гейт/книга не используют `days_to_exp`/`exp_window`/`sector` (это входы модели P2, PIT-документированы в манифесте; не в гейте). `mk = ew_mkt_ret_1h` = EW mean по именам слотовых 1h-доходностей слота s (`_ew_market_features:264-277`) — назадсмотрящее, будущих баров нет. | PASS |
| 7 | Аудит-ассерты батареи: `n_test_in_aggregates==0` действительно проверяет max_day ≤ VAL_END | `surge_a1_accept:235`; `surge_judge_v5.py:461-464` | `res.audit["n_test_in_aggregates"]` = число дней панели с `pd.Timestamp(d) > VAL_END` (VAL_END=2025-04-23 из `hg_portfolio_metrics`), assert==0 на **каждом** вызове судьи (facts, placebo≥128/конфиг×9, stress10, nested фолды). Панель строится с жёстким `AssertionError` при дне > VAL_END (`hg_hourly_judge.py:111-112`). Численно подтверждено: max_day кэша = 2025-04-23. | PASS |

## Findings (BLOCKER / HIGH / MED / LOW)

- **BLOCKER:** нет.
- **HIGH:** нет.
- **MED (1):**
  - **M1 — вне PIT-скоупа A3, передаю в A5/A6:** компонента `gbdt70` выбрана как кандидат **post-hoc** по OOF
    (в P2 primary = stack70 FAIL; gbdt70 0.1368 — «not a gate», см. EXP-20261225-002 §3/§7). Это вопрос
    данных-сноопинга/множественных сравнений, а не утечки: сам OOF-скор PIT-чист, но выбор компоненты мог
    быть подогнан под OOF. Смягчение уже встроено в батарею A1 (PBO/CPCV ≤0.2, placebo/FDR, nested-выбор k) —
    решает A5/A6, не A3.
- **LOW (3):**
  - **L1 — документационно:** кэш назван `hg_hourly_300` / «universe 300», фактически 153 имени после QA
    (наименование-наследие экрана G1 S_U); численно проверено — не расхождение данных.
  - **L2 — граничные ранние слоты:** `M_BOTH = where(isfinite(v), …, True)` — при NaN `v` (начало ряда,
    <30 наблюдений) условие волатильности не применяется (маска True) — только ослабляет фильтр на раннем
    train, утечки нет (`surge_a1_accept:154`).
  - **L3 — граничный бар ATR:** у первого валидного бара имени `prev=cl[0]` (сам), TR=(H−L)/cl[0] —
    безобидный граничный артефакт, каузальность не нарушается (`surge_d0:168`).

## Что не удалось проверить из данных источников (нет предположения PASS!)

Один под-пункт ч. 4 проверен по артефакту и docstring, а не перечитан с нуля: точная реализация
`hg_hourly_judge.build_hourly_entry_table` (1m-бар → `entry_open` для T+7′). Доказательство при необходимости:
`src/nn_robot/signal/hg_hourly_judge.py` → `def build_hourly_entry_table` (окно `delay_min`, выбор первого 1m-бара
`>= decision+delay`, next-session для последнего часа). Верифицировано в предыдущих волнах (H0/H2, ADR-0040);
в этой сессии подтверждены: сам entry-кэш существует с `delay_min∈{7,15,60}` (numeric probe), `build_entry_map`
фильтрует по delay=7 (`hh_harvest_judge.py:104-115`), семантика зафиксирована в audit
(`surge_judge_v5.py:468`). Не считаю это блокером: это механизм исполнения, не источник будущих данных для
решения.

## Вывод

Кандидатная пайплайна **PIT-чиста** по всем проверенным осям: скор gbdt70 — честный OOF без test; гейт M2 —
train-only (scale/logit/threshold), фичи каузальны; ATR и `mk` — назадсмотрящие; ликвида-маска train-only;
vol-target выключен; универсум без survivorship-отбора по доходностям; `n_test_in_aggregates==0` жёстко
проверяется на каждом прогоне и численно подтверждено (max_day == VAL_END).
