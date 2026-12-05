# EXP-20261205-001 — touch-grid: непрерывный first-passage движок + карта геометрии метки (P0+P1)

- **Дата:** 2026-12-05 · **Ветка:** `wip/touch-grid` · **Тип:** инженерный базис (P0 судья + P1 карта геометрии)
- **Пре-registration:** [TRIALS](TRIALS.md) T-20261205-01..07 (критерии до прогонов)
- **План:** [PLAN-20261205-first-passage](../research/PLAN-20261205-first-passage.md)
- **Автор/исполнитель:** оркестратор; проверка — VER-20261205-001 (3×2)

## 1. Гипотеза и критерии (до прогона)

Гипотеза (инженерная, не торговая): для любого H ≠ 30 recheck-инструмент прошлого
цикла брал только 25 880 строк H=30-выживших — это survivorship/misinspection
для остальных горизонтов. Непрерывный touch-движок с полного front-календаря и
per-H адмиссией должен дать **полную, несмещённую карту геометрии метки** (576 ячеек)
с обязательным контролем: (1.0, 1.65, 30) на пересечении с frozen метками —
y/barrier 25 880/25 880, base 0.37218.

Критерии приёмки (PLAN §5, TRIALS):
1. P0 (судья): `tests/test_eval_harness.py` покрывает (a) удержание из `t1_ts`,
   (b) fail-fast дегенеративного `p_std`, (c) day-block CI; back-compat без `t1_ts`/без `p_seed`.
2. Движок: контроль (1.0,1.65,30) → y 25 880/25 880, barrier 25 880/25 880, base **0.37218**.
3. Экономика: 576 клеток; гейты `throughput ≥ 7.5/мес` **и** `c_R_median ≤ 0.10`; test в экономику не входит.
4. Детерминизм: повторный прогон `build_touch_grid` → байт-идентичный parquet (SHA256).
5. Материальный артефакт — 3×2 verification 6/6 PASS до merge.

**Test не читается** (экономика считается на train+val; test в отчёте не агрегируется).

## 2. Данные и манифест

| Вход | Путь | Факт |
|---|---|---|
| front календарь | `data/reference/front_v2/RUN-20261201-062645-b199927/front_calendar.parquet` | 28 843 стр., 80 NaN-secid → dedup (secid,day) **28 763** ×2 = population **57 526** |
| daily lake | `data/raw/moex_iss/daily/RUN-20261128-211210-3fe426b` + `data/raw/moex_iss_v2/RUN-20261130-214437-b199927/daily` | `load_daily_lake` |
| frozen labels (контроль) | `RUN-20261203-W02lab-1/long` + `RUN-20261203-W03lab-short/short` | 12 940 × 2 = **25 880** |
| конфиг | `configs/labels_v2.yaml` (labels_v2, ADR-0020), `contract_families.yaml`, `costs.yaml`, `risk.yaml` | ADR-0018 margin |

Пул (`RUN-20261205-touchgrid1`): `pool.parquet` **sha256 `c27a2f9e0a5f6df6b5bdd6ce6193819b29d92d6fd3053db23aede3050166da46`**,
rows **56 052** (front-dedup строки с баром+PIT atr+front-day+next-open, ×2 стороны),
contracts **522** / 16 assets, config_hash `3469e73726a92b37`, git `263bcb6`.

> Отклонение от плана §3 «28 769 / 57 538»: фактический dedup 28 763 (план не вычитал
> 80 NaN-secid строк). Документируется как факт; на контроль (пересечение с frozen) не влияет.

## 3. Сплит

Хронологический день-осевой (как frozen): train `day ≤ 2024-07-26`, val `≤ 2025-09-26`, иначе test.
Пул rows по сегментам: `{train 37 304, val 9 420, test 9 328}`. **Экономика — train+val** (test исключён до агрегации).
Per-H адмиссия: `adm_<H>` = бары `D+1..D+H` есть **и** `_span_reason(front_index, None, day[D], day[D+H]) = None`
(roll/expiry-неделя для этого H). Purge/embargo не трогаются (геометрия, не модель).

## 4. Метод

- P0: `eval_harness.py` — `apply_limits` с `holding_ts_col` (dense-rank `day ∪ t1_date`,
  fallback плоское `H` при отсутствии), `P_STD_MIN=1e-4` fail-fast, `day_block_ci` B=2000 seed=20261205.
- P1: `first_passage.py` — векторный скан по `HMAX=60`: `cummax_high`/`cummin_low` по окну
  `D+1..D+j`; пер-уровневые `T_profit[k_tp]`/`T_loss[k_sl]` (1-based, sentinel 61 HMAX+1);
  комбо `(a,b,H)`: `tp_h=min(T_profit[b],H+1)`, `sl_h=min(T_loss[a],H+1)`,
  `y=(tp_h≤H)&(tp_h<sl_h)` (SL-first, ADR-0002), `barrier`, `t1=min(tp_h,sl_h,H)`.
- Решётка: K_SL 8 × K_TP 12 × H 6 = 576 (контроль `(1.0,1.65,30)` — обычный член).
- Издержки: `attach_costs_to_labels` (margin ADR-0018), `c_R = (комиссия+слиппедж)/SL-дистанция`,
  cost-ok `c_R ≤ 0.10`, `c_R_median` по всем adm-строкам.
- Экономика клетки (train+val): base_all / base_cost_ok / timeout_share / hold=mean(t1) /
  throughput=3·21/hold / c_R_median / b_net=k_tp/k_sl−c_R_median / ev@measured =
  p·b−(1−p) / ev@0.70 = 0.70·b−0.30 / required_lift=0.70/p /
  returns_quarter_pct=100·0.004·(throughput·3)·ev@measured / underpowered = n_cost_ok<300;
  block-CI по дням для base_cost_ok и EV (B=2000, seed 20261205).
- GPU: не требуется (CPU I/O + векторные numpy-расчёты, < 5 мин; RULES §6.2 допустимо).

## 5. Метрики (validation train+val)

**Контроль (обязательный, TRIALS T-20261205-05):**

| Метрика | Ожидание (план) | Факт |
|---|---|---|
| пересечение (contract_id, day, side) | 25 880 | **25 880** ✓ |
| y mismatch vs frozen | 0 | **0** ✓ |
| barrier mismatch | 0 | **0** ✓ |
| base (все строки контроля, оба side, все сегменты) | 0.37218 | **0.372179** ✓ |
| n_pool_only (в пуле, нет в frozen) | — | 0 |

**Экономика карты (576 ячеек):** gate_ok **278**, underpowered **0**, контроль-ячейка
(1.0,1.65,30) train+val: n_valid 21 766, n_cost_ok 14 652, base_cost_ok **0.367936**
(CI95 [0.36239, 0.37361]), hold 5.797, throughput **10.87/мес**, c_R_median 0.0810,
b_net 1.5690, **ev@measured −0.0548** (ev_ci95 [−0.0690, −0.0402]), ev@0.70 +0.7983,
required_lift 1.902, returns/квартал −0.71 %.

**Честное наблюдение карты (уточнено A4/VEC статистикой):** все 278 gate_ok ячеек имеют
`ev_at_measured_p` < 0 как точечная оценка (лучшая −0.0125), **но** лучшая ячейка внутри шума:
day-block CI (−0.057, +0.029) включает 0; только **8/278** пересекают 0 на уровне CI
(«consistent with no positive edge», а не «все значимо отрицательные»). Экономически
осмысленные ячейки (EV@0.70 > +0.5R): min required_lift 1.60, медиана 2.80, только 20/94
< 1.85 → **1.85× (ADR-0020) достижим узко**, и контроль-ячейка (1.0,1.65,30, req_lift 1.902)
на узком конце. Это карта, а не кандидат; для выбора геометрии нужен отдельный критерий
владельца; кандидата для test нет.

## 6. Test

Не читался, не сжигался. Экономика считается на train+val; поле `segment` в пуле есть,
но test исключён на этапе агрегации (assert в `geometry_econ`).

## 7. Проверки

- VER-20261205-001 (3×2, волны A1–A6 слепы) — **ЗАКРЫТ 6/6 PASS (2026-12-05)**:
  A1 байт-репро, A2 code-review, A3 утечки, A4 статистика, A5 red team, A6 приёмка
  (доказательства в тикете).
- pytest: `tests/test_first_passage.py` (15) + `tests/test_geometry_econ.py` (6) + P0
  `tests/test_eval_harness.py` (39); полный `pytest -q` — **1025 passed exit 0**.

## 8. Решение и влияние

- **P0+P1 приняты как инженерный базис** (6/6 PASS); запушены на `wip/touch-grid`
  (не `main`).
- Влияние на план: карта геометрии (576) заменяет recheck-`build_population`; движок —
  единый источник меток/баз для будущих циклов (не только H=30). Цель/риск/сплит не менялись.
- Карта экономики — **вход для будущего выбора геометрии** (кандидата для test нет:
  все gate_ok EV<0 в шуме, «consistent with no positive edge at measured base»;
  1.85× ADR-0020 достижим узко; связывающее ограничение — EV/payoff).
- После merge: дальше по PLAN-20261204 «no-wait» — research на всех доступных данных
  (W3 forward-сбор ADR-0022 — фоном, не гейт; ADR-0023/0024).

## 9. Команда воспроизведения

```
scripts\run.ps1 scripts/build_touch_grid.py --run-id RUN-20261205-touchgrid1 --verbose
scripts\run.ps1 scripts/geometry_econ.py  --run-id RUN-20261205-touchgrid1 --verbose
scripts\run.ps1 -m pytest -q
```
Артефакты: `data/processed/touch_grid/v1/RUN-20261205-touchgrid1/{pool.parquet,run.json,manifest.json}`,
`reports/touch-grid-RUN-20261205-touchgrid1.{json,md}`,
`reports/touch-grid-RUN-20261205-touchgrid1-econ.{json,md}`.
