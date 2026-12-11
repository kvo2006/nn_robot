# EXP-20261211-001 — F0 forced-flow: контроли/остаток/σ-селекция/EV_max (PLAN-20261211i, M1)

- **Статус:** failed (F0-гейт не достигнут — oracle-хвост `EV_max` тонкий; волна закрыта честным FAIL по
  pre-registered дереву §8; `test` не тратился)
- **Автор/оркестратор:** opencode
- **Дата:** 2026-12-11
- **Git SHA:** входит в коммит F0 на `wip/lp-net` (generation HEAD `0adeadc`); тег `ff-F0-done`
- **Конфиг:** `configs/forced_flow.yaml` (`f0` секция); `configs/events.yaml` (E0-канон входов)
- **Модуль/CLI/тесты:** `src/nn_robot/data/event_controls.py` (`ff-f0-1`, 784 строк),
  `scripts/ff_f0.py`, `tests/test_event_controls.py` (22 теста; полный pytest **1818 passed exit 0**)
- **Отчёт:** `reports/ff-f0-RUN-20261211-112752-0adeadc.{json,md}` (payload_sha256
  `8e654708e3c7820e2020da7a8a00d34b47a13761739f5340651223f5f5a3680e`); фреймы (gitignored)
  `data/processed/ff_f0/RUN-20261211-112752-0adeadc/{events,tv,ev,controls_by_event,controls_long,residual,ev_max}.parquet`
  + `manifest.json` (sha всех фреймов)
- **Данные (frozen, только чтение):** `data/reference/xsec_panel/RUN-20261208-xsec1/panel.parquet`
  (sha `a04866cd…`), `data/raw/moex_shares/RUN-20261207-224128-ca68936/candles/` (1m-лейк акций, PIT-Roll),
  `reports/plan-ev-budget-20261211.json` (шаг-1 канон Q5: R 0.7892/hit 0.7338)
- **GPU:** — (F0 — CPU numpy/pandas, ~1 мин; GPU — только F3)
- **Связанные ADR:** ADR-0032 (этот план); ADR-0031/0030 (предыдущий контур)

## 1. Гипотеза (до просмотра test)

F0 — не модель, а **механизм-идентификация M1 (дивидендная отсечка)**: (а) воспроизвести канон бюджета
784→767/Q5; (б) ответить «эффект событийный или факторный» через matched-контроли (§4.1); (в) измерить,
сколько событий проходят σ-селекцию `cost_R ≤ 0.069σ`; (г) измерить oracle-потолок `EV_max` при идеальной
геометрии (§4.2) **до** обучения. Pre-reg: T-20261211-20 (TRIALS.md).

**Гейт F0:** Q5 `y` (остаток к matched-контролю) **≥ +0.30R** с CI LB > 0 **и** `n(EV_max ≥ 0.72) ≥ 6/мес`.
**Kill F0:** `y` контролей ≥ 0.5 → M1 = фактор (M1b), модель на панели, ADR-0033.
**Дерево §8 (автономно):** если y≥0.30 ∧ EV-хвост ≥6/мес → F1; если y<0.30 ∧ контроли≥0.5 → M1b→F1;
иначе → **M1 закрыт числом; бюджет в M2/M3**.

Конвенции (pre-reg):
- контроли: то же secid, месяц, weekday; дни не-события (все сегменты — только как маска исключения);
  σ_20д ±20 %, оборот (панель `value`) ±50 %; на train/val; `y = (mean(r_ctrl) − r_ev)/σ_ev`
  (short-signed R, соответствует канону `R = −ret/σ`);
- шаг-1 сверяется с `reports/plan-ev-budget-20261211.json` (дедуп `(secid,d_ex)` → 767; Q5 `dyield.rank≥0.80`
  → R 0.7892/hit 0.7338, tol ±0.02), **не** с E0-каноном 784;
- `EV_max`: closed-form first-passage `p=(1−e^{−2μb})/(1−e^{−2μ(a+b)})`,
  `EV = p·(a/b) − (1−p) − c0/b`, сетка a,b ≤ 5.0 шаг 0.25, **единственное ограничение `b ≥ c0/0.069`**
  (`rr_cap` по умолчанию None — выключен, остаётся ручкой);
- издержки пер-событийные, E1-схема verbatim: 2×0.05 % + 2×Roll-PIT half-spread (1m-лейк акций,
  окно 20/min_valid 5);
- CI/бутстрап: day-block B=2000, seed 20261211; детерминизм ×2 (registration seed).

## 2. Метод и артефакты

- `event_controls.py`: `first_passage_p` (closed form, μ→0 лимит `b/(a+b)`, стабильна для больших |μ|),
  `first_passage_p_mc` (Euler-MC, sanity ±1 %), `ev_geometry`/`ev_top` (argmax с only-ограничением
  `b ≥ c0/0.069`), `F0Config` (pydantic, `rr_cap=None`), `quintile_table`/`reproduce_budget`/
  `load_budget_q5` (шаг-1 assert vs хард-констант CANON_Q5_* 0.7892/0.7338/10.76 ±0.02),
  `_panel_day_table`/`day_sigma_long`/`matched_controls`/`attach_residual`/`factor_report`,
  `attach_cost_r`/`sigma_selection_report`/`ev_max_screen`/`dayblock_boot_label`/`compute_controls`.
- CLI `ff_f0.py`: 5 шагов (шаг-1 репро → контроли/y → σ-селекция → EV_max → дерево §8), persist 7 фреймов
  + manifest, отчёт json+md, `payload_sha256` (без run_id/git_sha/generated_utc/payload_sha/frames),
  audit-биты test: `n_test_events_read_but_never_used` / `test_events_in_report_aggregates` /
  `n_test_days_used_as_control_exclusion`.
- Тесты (22): first-passage лимиты + MC; `ev_top` argmax + only-ограничение + uncostable→None +
  rr_cap defaultNone; квинтили/бюджет (pass/fail/жёсткие константы); matched-контроли на синтетике
  (сегменты/месяц/weekday/исключение/гейты; аудит-бит; детерминизм); остаток; factor-z; bootstrap ×2.

## 3. Метрики validation (train+val, test исключён)

### Шаг 1 — канон бюджета: **PASS**
- n_raw 1157 → trainval 784 (train 574/val 210) → **dedup 767**; n_months 64, rate 11.98/мес;
- Q5 (top-20 % по `dyield.rank`, n=154): **R 0.7892** (CI95 [0.5469, 1.0472]) / **hit 0.7338** /
  yield 10.76 % / gap −1.94 % / σ 1.98 %; `reproduce_budget pass=True`, issues 0.

### Шаг 2 — контроли и остаток y (§4.1)
- matched **387/767**, unmatched 380 (имена без контроля в train/val); ctrl-days/event median **1.0**;
  **Q5 y mean 0.6209, CI95 [0.3341, 1.0619], LB 0.3341** (n 55, days 44) → `q5_y_point_ge_030=True`,
  `q5_y_lb_gt_0=True`; all-y mean 0.314 CI [0.1921, 0.5082];
- **factor-kill: НЕ сработал** — ordinary-day short-z matched имён (dedup (secid,day), n 593):
  **mean_z 0.0239, hit_short 0.5177** ≪ порога 0.5 → M1 **не** переклассифицируется в фактор
  (эффект событийный, не факторный).

### Шаг 3 — σ-селекция (cost_R, E1-схема)
- n_costed 763/767 (h-coverage 0.9948, gaps 0); cost_R **mean 0.2113 / median 0.1517 / p95 0.5748**;
- **n(cost_R ≤ 0.069) = 77 → 1.2/мес** (цель порога — из закона `EV_R ≥ 0.7285`);
- σ-ярусы (0.01–0.015/0.015–0.02/0.02–0.03): 187/161/178; σ ≥2 %: 288 событий, из них cost_R≤thr — 68
  (`cost_R ∝ 1/σ`, поэтому на σ-ярусе порог проще).

### Шаг 4 — EV_max (oracle §4.2, идеальная геометрия, до обучения)
- n with residual+cost **342** (425 без одного из двух); **EV_max median 0.9316 / p90 2.7984**;
- **n(EV_max ≥ 0.72) = 179 → 2.8/мес** (target **6.0/мес**) → **tail_ok=False**;
- Q5 subset: n 154, EV-finite 49, n(EV_max≥0.72) 31; median EV_max там 1.1779, p90 2.8844.

## 4. Дерево решений (§8) → **verdict FAIL, branch `M1-closed-M2M3`**

| бит | значение | ветка |
|---|---|---|
| step1_reprod_ok | **True** | канон 767/Q5 воспроизведён |
| q5_y ≥0.30 ∧ LB>0 | **True** | остаток событийный, значим (LB 0.334) |
| n(EV_max≥0.72) ≥ 6/мес | **False** (2.8) | гейт F0 провален |
| factor_kill (контроли ≥0.5) | **False** (0.024) | M1 НЕ фактор (не M1b) |
| → **branch** | **M1-closed-M2M3** | «ни то, ни другое» → **M1 закрыт числом; бюджет в M2/M3** |

Чтение (честно, по числам): остаток M1 **реален и событиен** (Q5 y 0.62R, LB 0.33; в обычные дни тех же
имён short-z ≈ 0.024 — монетка), но **oracle-потолок EV_max при идеальной геометрии даёт только 2.8/мес**
событий с EV_max ≥ 0.72 — бюджет 10 сделок/мес не набирается даже на потолке, до модели (селекция может
только **сузить** хвост). Свободный порог `cost_R ≤ 0.069σ` оставляет 1.2/мес — тот же диагноз. M1 не
является якорем книги; по дереву бюджет идёт в M2 (аукцион закрытия 18:45) / M3 (экспирация/ролл).

## 5. Audit (test)

- `n_test_events_read_but_never_used = 293`; `test_events_in_report_aggregates = 0`;
  `n_test_days_used_as_control_exclusion = 130` (только маска исключения; контроли — train/val).
- test не читался / не сжигался; frozen (панель, канон E0, лейки) не тронуты;
  цель/риск 0.4 %/сплит 70/15/15 не менялись; живая торговля запрещена (G7/G8).

## 6. Детерминизм и воспроизведение

- Детерминизм: `default_rng(20261211)` зарегистрирован; `quintile_table` — один rng на вызов;
  `dayblock_boot_label` — resample по дням (registered seed, b); bootstrap B=2000.
- Команда воспроизведения:
  `.\scripts\run.ps1 scripts\ff_f0.py` (payload_sha256 байт-идентичен при том же входе; run_id — новый);
  полный pytest: `.\scripts\run.ps1 -m pytest -q`.
- Материальная правка модуля до канона: `first_passage_p` переписан на численно стабильную форму
  (expm1-переполнение при больших |μ|) — значения в реалистичном режиме не изменились, покрыто тестами
  (лимиты + MC ±1 %).

## 7. Роль в плане

F0 закрыт честным FAIL → тег `ff-F0-done`. Следующее — по дереву §8: **бюджет в M2/M3** (паспорт M2
аукцион закрытия 18:45: tick-rule-signed объём последних 10 мин → next-open реверс, гейт `z ≥ 0.4`;
M3 экспирация/ролл фьючерсов, corr с M1 ≤ 0.3). M1 остаётся легатом портфеля (реальный событийный
остаток Q5 y 0.62R), но не якорем.
