# EXP-20261208-002 — W1: альфа-фабрика 2240×2240 (TRIALS T-20261208-02) — ЗАКРЫТА честным FAIL

- **Статус:** **ЗАКРЫТА** (2026-12-08, волна W1 цикла PLAN-20261208d «xsec-alpha-factory»). Гейт
  TRIALS T-20261208-02 — **честный FAIL**: `n_pass_real 0 / n_pass_placebo 0`, **max_sharpe 0.260 < 0.35**,
  deflated 95 % LB **−0.0145 %/мес**, **PBO 0.625 > 0.3**. Наблюдение — «дневные+1m-кросс-секционные
  агрегаты не содержат ячейки с устойчивым net-Sharpe ≥ 0.35» — согласуется с probe (18 наивных сигналов,
  ни один не прошёл порог |t|≈2.9) и закрывает ветку §2 плана.
- **Автор/оркестратор:** opencode (владелец: kvo2006); **дата прогона:** 2026-12-08
- **Git SHA:** `517a8b6` в payload (HEAD на момент прогона; фиксы кода — в коммите закрытия волны,
  `git_sha` канона = `517a8b6` по дизайну payload); **тег при закрытии** — `xsec-W1-done`
- **Конфиг:** `scripts/xsec_factory.py` CLI (артефакт) — см. §7; все семейства/преобразования/веса/условия/h
  — пре-регистрация TRIALS.md:1253-1299 (ДО прогона, никаких пост-хок выборов)
- **Данные (входы, frozen, не менялись):** panel `data/reference/xsec_panel/RUN-20261208-xsec1/panel.parquet`
  (sha `a04866cd…`); 1m `data/raw/moex_shares/RUN-20261207-224128-ca68936/candles/`; IMOEX
  `data/raw/imoex/RUN-20261208-imoex-full/imoex_daily.parquet` (sha `d15ea888…`)
- **Pre-registration:** TRIALS T-20261208-02 (+ N_trials = 2240 фиксировано)

## 1. Гипотеза и критерии (зафиксированы ДО прогона — TRIALS T-20261208-02)

Существует ячейка сетки `(семейство 8 × преобразование 4 × h 5 × вес 2 × условие 7) = 2 240` (+2 240
плацебо), где портфель топ/bottom-20 % по дневному score, удерживаемый траншами HOLD=10 по активным дням,
даёт **net-Sharpe ≥ 0.35/мес** (≥ 1.3 %/мес ≈ 3.9 %/кв) с **day-block CI LB > 0 после дефляции за
N_trials=2240**, **≥ 6/10 лет «+»**, и **плацебо не проходит** тот же фильтр. Вселенная зафиксирована
§0.0 плана (медианный оборот 20 дн ≥ 50 млн ₽ ∧ age ≥ 120 дн; активный день при ≥ 40 eligible;
radix-гейт ≥ 40). Селекция — только train; val — отчёт единственной лучшей (под дефляцией) ячейки;
**test не читается**. FAIL ⇒ честный FAIL + ветка §4 плана.

## 2. Метод

- **B1-фичи → wide:** `build_gdata` (`scripts/xsec_factory.py`) собирает 90 фич 8 семейств
  (mom/onin/liq/risk/pos/gap/volpro/regime) из frozen panel + 1m + IMOEX, все PIT (данные ≤ D);
  `fwd_ret_h` — таргеты из panel (pivot + reindex к `(days, secids)`), не фичи.
- **Сетка** (`xsec_grid.py::run_grid`): `make_scores` (z / rank / tz / minr), `make_weights` (quint — top+
  bottom 20 % → 0.5/0.5, gross 1.0; rw — линейный ранг-вес; regime-tone·0.5 для family `regime`),
  `condition_masks` (none/reg1-4/disp_lo/disp_hi, пороги только train), `smooth_tranches` HOLD=10 по
  активным дням, `cell_series`/`cell_stats` (monthly 0-fill, mean/sd/sharpe/t/dd_p5/pos_frac/годs),
  `dayblock_ci` (B=2000 seed 20261208), `gate_verdict` (real≥1 ∧ placebo 0 ∧ sr>sr_star(2240) ∧ psr≥0.95
  ∧ ≥6/10 последних годов > 0), `_run_pbo` (report-only, S=512, `pboc_cscv` без дефектного `.T`).
- **Плацебо:** единый shared uniform rank `rng(20261208)`, тот же код-путь `_run_all_cells` (действует
  multiplicity сетки, честная дефляция).
- **Издержки:** net one-way ∈ {0.0010, 0.0007} (на 0.05 % «Трейдер»×2 и 0.03/0.035 % гипотез);
  `net_t = r_t − cost·turnover_t` (активные дни), turnover = |W_t − W_{t−1}|.sum.

## 3. Результаты (канон `xsec-factory-W1CANON2`, train-only)

| Параметр | Значение | Требование | Вердикт |
|---|---:|---:|---|
| real / placebo cells | 2240 / 2240 | — | ✅ структура |
| sim окно | 2016-01-04…2023-09-12 (1925 дн), active **800** | train | — |
| n_months / n_years | 93 / 8 | — | — |
| **max_sharpe** | **0.260198** (mom/minr/h1/quint/reg1) | ≥ 0.35 | ❌ |
| **n_ge_sr_star** | **0** (sr_star 0.362588) | ≥ 1 | ❌ |
| **max_deflated_lb_pct** | **−0.014538** | > 0 | ❌ |
| **n_pass_real / n_pass_placebo** | **0 / 0** | ≥ 1 / 0 | ❌ |
| **PBO_le_0.5** | **0.625** (rel_rank_mean 0.388) | ≤ 0.3 (report-only) | ❌ |
| годы «+» (best cell) | 2/8 (2020, 2021) | ≥ 6/10 | ❌ |
| gate.pass | **false** | true | ❌ |

**Best-по-дефляции** (index **1844** = `risk/tz/h10/quint/reg3`): train net **+0.0131 %/мес** (cost 0.001),
sharpe 0.1719, t 1.658, day-CI [−0.048, +2.97]·10⁻² %/мес, dd p5 −0.112 %, pos_month_frac 0.086
(8.6 % — большинство месяцев без активных дней), turnover 0.082/день.

**Val-отчёт (report-only, pre-reg:1293-1295)** той же ячейки (скрипт `.tmp/val_report_best_cell.py`,
PIT-condition из train): 57 активных дней на val, **net +0.033 %/мес (cost 0.001), sharpe 0.028, t 0.123,
day-CI [−0.463, +0.602] ∋ 0**, dd p5 −1.95 %, годы 2023 +0.0015 / 2024 +0.0094 / 2025 0.0 → **шум,
подтверждает FAIL** (train-ячейка дефляционно в минусе). Отчёты
`reports/xsec-factory-xsec-factory-W1CANON2-val.{json,md}`.

**Детерминизм:** репро того же run-id в `--data-root data/reference/xsec_factory_repro --out
reports\repro` → **payload_sha256 `d3c32087c196b6d03743b263efae416c415cf2225d35fd5fbf900294e80085e4`
байт-идентичен**; отчёт `reports\repro\xsec-factory-xsec-factory-W1CANON2.json`. (W1REPRO — другой run-id —
другой payload по дизайну: `run_id`/`git_sha` входят в payload.)

### Инцидент вселенной (superseded, зафиксирован честно)

Первый канон `xsec-factory-W1CANON` на **сломанной вселенной — 331.9 имён/день** (баг 1:
`lw.notna()` после `astype(float)` на wide-маске → NaN-ячейки засчитывались как eligible) дал
max_sharpe 0.249331 и PBO `null`. **Найден и исправлен 3 дефекта** (до канона): (1) **universe-NaN → False**
(новый `eligible_wide`, `build_gdata` переведён на него) — реальная вселенная 50.06 имён/день, медиана 42,
активных train-дней 800/1925 = 0.416 (совпадает с пре-рег-конвенцией); (2) **PBO `.T`** →
`pboc_cscv(sub, sub_obs, …)` (дефект давал NaN-столбцы); (3) **best по всем 2240** с корректным
`max_deflated_lb_pct`. 3 регрессионных теста (`test_xsec_grid.py`). Проверка вселенной до канона:
`.tmp/verify_universe_fix.py` через `build_gdata` → 50.06/42/800-1925. Первый канон не перезаписывался
(история провала сохраняется, ADR-0024).

## 4. Test

Не читается (селекция — train; val — report-only; test зарезервирован для tier-2 W4). 0 test-строк не сжигалось.

## 5. Проверка

- [x] Волна 1: воспроизведение (A1) + код/логика против спеки (A2) — reduced-scope **2/2 PASS**
      (решение владельца 2026-12-06: full 3×2 только для кандидата; FAIL-артефакт — 2/2). A1 —
      независимый репро чисел канона/детерминизма + тесты; A2 — слепое ревью фиксов (баги 1–3)
      против пре-рег и исправленной вселенной.
- Ссылка: `docs/verification/VER-20261208-003-W1-alpha-factory.md`

## 6. Решение

**Волна W1 закрыта честно: FAIL** (2026-12-08, тег `xsec-W1-done`). Ни одна из 2240 ячеек (и 2240 плацебо
контролей) не даёт net-Sharpe ≥ 0.35 с положительным дефляционным LB; лучшая реальная ячейка — 0.260 с
дефляционной LB −0.0145 %/мес; на val она даёт +0.033 %/мес, CI ∋ 0. **Чтение: кросс-секционная
нормализация (z/rank/tz/minr) × семейства дневных+1m-агрегатов не содержит торгового сигнала в заявленном
гейте.** Соответствует probe (18 наивных сигналов, порог |t|≈2.9 никто не прошёл) и всей серии FAIL
NEXT/STATE (стена — в информации фич, не в форм-факторе сигнала). Применяется **ветка §4.1 плана**:
дневные+1m-агрегаты исчерпаны ⇒ **forward-микроструктура (ADR-0022, стакан/лента, уже собирается)** и/или
**платные исторические данные** (MOEX OrderLog/1m, пакет B 4 500 ₽/мес — решение владельца). W2 (T-03)
не финансируется до решения (гейты W1-W2 не достигнуты). Цель/риск/сплит/purge не менялись; test не
читался/не сжигался; frozen (panel/лейк/IMOEX) не тронуты; живая торговля запрещена (G7/G8).

## 7. Воспроизведение

```powershell
# канонический прогон (train-only; существующий run-id = exit 1)
.\scripts\run.ps1 scripts\xsec_factory.py --run-id xsec-factory-W1CANON2 --segments train --costs "0.0010,0.0007"
# байт-детерминизм (репро того же run-id в другом data-root)
.\scripts\run.ps1 scripts\xsec_factory.py --run-id xsec-factory-W1CANON2 --segments train --costs "0.0010,0.0007" --data-root data\reference\xsec_factory_repro
# val-отчёт лучшей (под дефляцией) ячейки, report-only
.\scripts\run.ps1 .tmp\val_report_best_cell.py
# проверка вселенной (фикс 1) до канона
.\scripts\run.ps1 .tmp\verify_universe_fix.py
```

Артефакты: `data/reference/xsec_factory/xsec-factory-W1CANON2/{run.json,manifest.json,cells.json}` +
`reports/xsec-factory-xsec-factory-W1CANON2.{json,md}` (+`-val.{json,md}`); репро —
`data/reference/xsec_factory_repro/`; superseded-кандидат — `reports/xsec-factory-xsec-factory-W1CANON.{json,md}`
и `data/reference/xsec_factory/xsec-factory-W1CANON/` (сохранён как история).
