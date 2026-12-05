# PROMPT-20261205-W0 — пакет субагенту: goal-distance + edge-bank + DD-оболочка

**Роль:** субагент-исполнитель. Читать только перечисленные файлы, не весь репозиторий.
**План:** [PLAN-20261205-target-recovery](PLAN-20261205-target-recovery.md) §0, §2-W0.

## Цель

Оцифровать «расстояние до цели» (код + тесты), довести единственный положительный кандидат
проекта до судьи v2 и измерить, выдержит ли снятие капа частоты лимит DD −3 %.

## Задачи (по порядку, каждая — атомарный артефакт)

**1. `scripts/goal_distance.py` + `tests/test_goal_distance.py`** (чистые функции, без IO):
`required_precision(base, b_net, trades_per_month) = (1 + 7.5/N) / (1 + b_net)`, `required_lift`,
`quarterly_return_pct = 100·0.004·3N·EV`, `dd_sigma_pct = 1.03·0.4 %·√N`;
CLI: `--econ-json reports/touch-grid-RUN-20261205-touchgrid1-econ.json --trades-cap 10 --run-id <id>`
→ `reports/goal-distance-<id>.{json,md}`.
Критерии: frozen-клетка (1.0, 1.65, 30) → требуемый лифт **1.851**; минимум по **278** gate_ok
клеткам: при cap 10 → **1.782**, без cap → **1.388**; **0 клеток** с положительным кварталом при
наблюдаемой базе (max `-0.126`); два прогона байт-идентичны; pytest зелёный.


**2. `scripts/build_edgebank_preds.py`** — предсказания правила `close_loc_ma21` (**только long**,
12 940 строк; в W2-фрейме нет колонки `side`, поэтому собирать от лейблов, а не от предсказаний):
- входы: `data/processed/labels_v2/RUN-20261203-W02lab-1/long/*.parquet` (**420 файлов**; колонки
  `day, decision_ts, contract_id, side, entry, sl, tp, y, barrier, is_timeout, is_gap_sl,
  fill_price, r_multiple, atr_pct, t1_ts, k_sl, k_tp, h` — **`c_R`/`segment`/`cluster` отсутствуют**)
  + `data/processed/features_v4/M/grid/mgrid.parquet` (**12 940 × 51**, нужен `close_loc_ma21`),
  join 1:1 по `(contract_id, day)` (после join assert `len == 12 940`, иначе ValueError);
- переиспользовать `load_labels`, `_load_families`, `_load_go_ratios`, `attach_cost` (издержки) и
  `segment_masks` (граница search-половины train для порога `q2`) из `scripts/w1_lift_harness.py`
  (`sys.path.insert(0, str(Path(__file__).parent))`); дублировать cost/segment-логику **запрещено**
  (RULES §7); `c_R` — только через `attach_costs_to_labels` (база ГО, ADR-0018), `segment` —
  `day_axis_split` по уникальным дням front-календаря (1400/299/299), `cluster` = константа `'F4'`
  (валидатор судьи требует лишь не-NaN; реальные кластеры подаются через `--cluster-calendar`);
- **две вариации, pre-registered:** `A` — `p_raw` = within-day percentile `close_loc_ma21`;
  `B` — `p_raw` = A, но у строк ниже порога `q2` — 0, где `q2` = квантиль 2/3 non-NaN значений на
  **search-половине train** (первые 700 дней), т.е. точная реплика скринированной клетки `hi`;
- `p_calibrated = p_raw`; колонки ровно `PREDICTIONS_SCHEMA_V2` (9):
  `contract_id, day, segment, p_calibrated, p_raw, y, r_multiple, c_R, cluster`;
  выход `data/processed/models_edgebank/v1/RUN-<id>/{A,B}/predictions.parquet` + SHA256;
- **санити (обязательно, до судьи):** для `B` на confirm (2-я половина train + val) —
  `base_cost_ok ≈ 0.4321`, `n_cost_ok ≈ 1208`, терцили `0.358 / 0.306 / 0.432`; расхождение > 0.005
  → остановиться и разобраться (не подгонять).


**3. Судья v2 (val; `test` не читать) — отдельно для `A` и `B`:**

```powershell
.\scripts\run.ps1 scripts\eval_harness.py --pred data\processed\models_edgebank\v1\RUN-<id>\<A|B>\predictions.parquet `
  --segment val --protocol threshold --max-trades-per-month 10 --score p_raw --holding-ts-col t1_ts `
  --run-id edgebank-<id>-<A|B> `
  --cluster-calendar data\reference\front_v2\RUN-20261201-062645-b199927\front_calendar.parquet
```

`--holding-ts-col t1_ts` — удержание по факту (лейблы его содержат), а не плоское H=30.
Плюс cost-stress ×1.5/×2 (`src/nn_robot/backtest/stress.py`) и `scripts/pbo_harness.py` на selected-наборе.
Для варианта `B` метрику `auc_pr` **не интерпретировать** (масса нулей искажает ранг-метрику) —
решают `precision@k` / `EV_net` / `rate`.

**3б. `scripts/dd_envelope.py`** — DD-оболочка для решения S2 (ADR-0025). Вход — **frozen-лейблы**
(`data/processed/labels_v2/RUN-20261203-W02lab-1/long` + `RUN-20261203-W03lab-short/short`,
по 12 940 строк: `day, contract_id, side, y, r_multiple, t1_ts`), а **не** пул `touch_grid` (в пуле
нет реализованного R для таймаутов; там только `tp_<k_tp>`/`sl_<k_sl>`/`y_control`, пул нужен лишь
для `hold`/capacity). Метод: для каждого календарного месяца — выборка сделок под лимиты (≤ 3
одновременных, ≤ 1 на кластер, удержание из `t1_ts`) до `N` сделок/мес; исход: win с вероятностью
`p` (seed фиксирован) → `+k_tp`, иначе эмпирический `r_multiple` строк с `y=0`; PnL =
`0.4 % · Σr`; выход — распределение месячной доходности и внутримесячной просадки для
`N = 10 / 20 / 30` и `p ∈ {base, p*}`. Санити: при `p = base` средний месяц ≈
`returns_quarter_pct/3` из карты; `N = 10` воспроизводит `throughput 10.87/мес`.

**4. Отчёт `reports/edgebank-W0-<id>.md`:** для `A` и `B` — precision@k, Wilson LB, EV_net +
`ev_ci_95`, DD, rate/мес, стресс ×1.5/×2, PBO/deflated; отдельная таблица DD-оболочки (N=10/20/30,
`p=base` и `p=p*`); вердикт tier-1 по каждому варианту отдельно (без выбора «лучшего» постфактум).

## Критерий приёмки

- tier-1 PASS (для варианта) ⇔ `ev_ci_95` не накрывает 0 **и** `rate ≥ 5/мес` **и** EV при stress ×1.5 > 0.
- S2-условие: DD-оболочка даёт 5-й процентиль месяца ≥ −3 % при `p = p*` и `N = 30` (иначе кап
  частоты в ADR-0025 не снимается).
- Любой FAIL — фиксируется числами; пороги/геометрия/сплит не подгоняются.

**5. `docs/decisions/ADR-0025-two-tier-acceptance.md`** (по шаблону `docs/decisions/README.md`,
≤ 1 страница): решение уже принято в [PLAN §2-W1](PLAN-20261205-target-recovery.md) — два уровня
приёмки (research/paper `EV ≥ +0.10R` / deploy = цель без изменений), кап частоты снимается только
для research/paper и только после DD-оболочки W0.4, гейт `lift ≥ 1.20` не блокирует tier-1-кандидата
с CI-EV > 0. Обновить строку статуса в `docs/STATE.md` §8.

## Запреты

`test` не читать (и не печатать его метрики); frozen-метки F2–F5, oracle, существующие
`predictions.parquet` не перезаписывать; геометрию, пороги приёмки, риск 0.4 %, сплит не менять;
сеть не нужна; STATE/RULES/ADR не править; логи — только в `logs/`.

## Бюджет и формат ответа

≤ 2 ч CPU (GPU не нужен). Ответ ≤ 200 слов: сделано / SHA артефактов / ключевые числа по A и B /
вердикт tier-1 и S2-условия / что дальше; ссылки `file:line`.

## Перепроверено перед выдачей (2026-12-05)

Числа выше подтверждены двумя независимыми путями: (а) моей формулой `EV = p(1+b_net) − 1`;
(б) из сохранённых полей карты `ev_at_measured_p` / `returns_quarter_pct` → **1.7822 / 1.3876 /
1.8514**, 0 из 278 клеток с положительным кварталом. Факты по артефактам (лейблы 420 файлов /
12 940 строк / нет `c_R`; `PREDICTIONS_SCHEMA_V2` = 9 колонок; `close_loc_ma21` в `mgrid`) получены
чтением файлов, а не из документации.

