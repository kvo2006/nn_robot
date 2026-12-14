# EXP-20261214-007 — S6: аллокатор (cap/семейство/месяц) + DD-оболочка (SIGNAL-FORGE, T-20261214-42)

- **Статус:** **ВЫПОЛНЕНО — PASS** (канон+RERUN+RERUN2 байт-идентичны, детерминизм ×2/×3;
  VER-20261214-007 reduced-scope 2/2 PASS; гипотеза и критерии — ДО прогонов, RULES §7.1/§9.1)
- **Автор/оркестратор:** opencode (владелец: kvo2006)
- **Дата:** 2026-12-14 (пре-рег) / 2026-12-15 (канон, верификация)
- **Git SHA:** ветка `wip/lp-net` (HEAD канона `38a60a4`, тег `sf-S5-done`); пре-рег —
  незакоммиченная правка `docs/experiments/TRIALS.md` (T-20261214-42, закоммичена в волне)
- **Метка:** безусловная волна S6 SIGNAL-FORGE (rule-based, NO GPU, NO NN, CPU-only); REDUCE-реализация S5

## 1. Гипотеза и критерии (ДО test; test не читался)

- **Контекст:** S5 REDUCE (VER-20261214-006): combined.train raw p5 **−4.408 < −3** при mean 4.064 и
  worst со стопом −3.0; corr(train) 0.326 > 0.3; M1b хвостатее (p5 −5.607). §7: «ниже →
  **снижение риска/широты, не подгонка**». S6 = **аллокатор + DD-оболочка**: распределение месячного
  риск-бюджета (число позиций в месяц по семьям = cap) + честный DD-контур (месячный стоп −3 %,
  envelope raw/stopped). Per-trade риск **RISK=0.004 не меняется** (риск/цель/сплит frozen); меняется
  только **широта** (cap/семейство/месяц) — ровно та ручка, которую назвал REDUCE.
- **Вход:** frozen `data/processed/sf_ds1/RUN-20261214-164954-sfds1/sf_ds1.parquet` (1636 =
  train 1196/val 440; test-строк в файле **0**; `cost_frac=0.00021` у всех; `cost_R` null 0).
  `base_transform` verbatim S5 (`day=d_ex`, `month=d_ex.to_period("M")`, `net_R = R − cost_R`);
  входной фильтр verbatim AMEND A1 `0.003 < dyield < 0.20` → **1560 = train 1143 / val 417**.
- **Аллокатор (решётка фиксирована пре-рег, uniform 0.4 %/сделку):** клетка = (cap_M1a, cap_M1b) —
  сколько топ-событий семьи в месячной книге по `z(dyield)` внутри семьи (направление в `R`);
  `book_from_score` verbatim S5, mode `event` (гейт) / `flat_0.069` (report). Combined = `B_M1a + B_M1b`
  (union месяцев, NaN→0). Номинал %/мес = (cap_a+cap_b)·RISK·100. Таблица: V0(10,10)=8.0 якорь,
  X1(8,10)=7.2 X2(10,8)=7.2 X3(8,8)=6.4 X4(10,5)=6.0 X5(8,5)=5.2 X6(5,5)=4.0.
- **Правило выбора (train primary, детерминировано):** PASS-клетка = X1..X6 с
  `mean≥2.914 ∧ raw p5≥−3 ∧ worst со стопом≥−3`; выбрать **min номинал**, tie → выше raw p5;
  никакого post-hoc; V0 вне отбора (якорь-повторитель S5, `anchor_ok`).
- **Гейт S6 (Book-гейт §7 на выбранной клетке, scope `train` primary):** 3 primary-бита S5
  (mean≥2.914 / raw p5≥−3 / worst со стопом floor −3.0 ≥ −3) + supporting
  `corr_families_le_0_3` (≤0.3), `both_families_positive`, `ci_lb_gt_0` (month-block bootstrap
  B=2000 seed 20261214), placebo (perm `dyield` within (family,month), B=200 seed 20261213,
  real ≥ q99, клеточные cap-ы). **Verdict:** PASS ⇔ существует PASS-клетка X1..X6 (выбранная по
  правилу) → продукт = выбранный аллокатор замораживается для S7 (один `test`); иначе FAIL
  (REDUCE-REMAINING), развилка владельцу, test не сжигается. `trainval` — report-only.
- **test** никогда не агрегируется: `test_events_in_aggregates=0` ∧ `pit_flagged_rows=0` ∧
  `lookahead_ok=true` (в файле 0 test-строк; audit `n_test_events_read_but_never_used=0`).

## 2. Метод

- **CLI:** `scripts/diag/sf_s6_20261214.py` — verbatim-копии `base_transform`/`apply_yield_band`/
  `z_by_month`/`book_from_score`/`delta_bootstrap`/`permute_within_month`/`mean_ci_lb`/`scope_report`/
  `gate_bits`/`sha256_file`/`git_sha`/`render_md` из `sf_s5_20261214.py` (measurement-протокол S5),
  БЕЗ импорта `sf_net` (NN не участвует), CPU-only + `book_from_score(...,cap)`, `family_book_at`,
  `alloc_books`, `max_drawdown` (пик-впадина кумулятивной месячной книги, dropna, len<2→0.0),
  `dd_envelope` (стоп floor −3.0), `alloc_placebo` (пер-клеточные cap-ы, B=200 seed 20261213),
  `allocator_selection` (правило выбора), `cell_report`, CLI/render_md.
- **Запуск:** канон `.\scripts\run.ps1 scripts\diag\sf_s6_20261214.py` + RERUN + независимая копия
  (`--out-suffix=-rerun`) — payload байт-идентичен (детерминизм ×3; diff только `generated_utc`);
  A1-репро с нуля `--out-suffix=-a1` — payload 1-в-1. smoke → `.tmp/` (gitignored). CPU-only, короткий
  расчёт.
- **Тесты:** `tests/test_sf_s6.py` (24, in-memory CPU; parity vs s5, amp-семантика `book_from_score`,
  решётка/номинал, правило выбора/anchRing, DD-семантика пик-впадина, envelope, CI/placebo, gate-bits,
  scope plumbing).

## 3. Ключевые числа (канон `reports/sf-s6-20261214.{json,md}`; payload `24195f2ccf3abd8bb801662dab1f56bd4daa46e4f2e273fe35f31fa7f042a443`, git `38a60a4`)

- **anchor_ok true:** V0 combined.train mean **4.064** / raw p5 **−4.408** = S5 канон 1-в-1
  (`matches_s5_report: true`, ANCHOR_TOL 0.001).
- **Selection (train primary):** **n_pass_cells 4** = {X2, X3, X4, X5}; **selected = X5 (8,5),
  номинал 5.2 %/мес** (min notional; X6 не проходит mean 2.808 < 2.914; X1 не проходит raw p5 −4.899).
- **Решётка (train, event, %/мес mean/p5/corr):** V0 4.064/−4.408/0.326; X1 3.928/−4.899/0.373;
  X2 3.810/−1.853/0.335; X3 3.674/−2.383/0.376; X4 3.171/−1.853/0.141; **X5 3.035/−2.574/0.180**;
  X6 2.808/−3.221/0.155.
- **Гейт X5 (train):** mean **3.035** ≥ 2.914 (True); raw p5 **−2.574** ≥ −3 (True); worst raw
  **−16.007** / со стопом **−3.0** (True) → **n_primary_true 3/3 → verdict PASS**; supporting:
  corr(семей) **0.180** ≤ 0.3 (True); both>0 (True); month-block CI **[1.578, 4.481]** LB>0
  (True, B=2000 seed 20261214); placebo real 3.0350 vs q99 3.0416 → **False** (B=200 seed 20261213,
  честный отчёт). DD-оболочка X5 train: maxDD **raw −17.814 / stopped −4.806**; P(мес<−3 %)=0.0417;
  n_months_below_floor 2 (из 48).
- **Scope `trainval` (report-only, 1560, выбранная X5):** mean **1.913** < 2.914, p5 −6.484, worst raw
  −16.007 (7 мес < floor) / стоп −3.0; corr 0.115; CI [0.62, 3.207] LB>0; placebo 1.9126 < q99 2.2309
  (False); DD raw −41.084 / stopped −18.47; P(мес<−3 %)=0.1094.
- **Аудит:** band `[0.003, 0.2]` → n_drop_le 63 / n_drop_ge 13 / n_kept **1560** = train 1143 / val 417;
  n_secid 138; n_month_train 48; **test-строк в файле 0 / в агрегатах 0**; pit_flagged_rows 0;
  lookahead_ok true; продукт
  (`dyield rule + costs (futures 2.1bp) + breadth allocator (cap/семейство/месяц); selected X5`),
  `nn_deployed=false`.

## 4. Вердикт

- **PASS** — по пре-регу T-20261214-42: существует PASS-клетка (**X5**, cap_M1a 8 / cap_M1b 5,
  номинал 5.2 %/мес, min notional среди прошедших {X2,X3,X4,X5}) по детерминированному правилу на train;
  гейт на выбранной клетке — primary 3/3 (mean 3.035, raw p5 −2.574, worst со стопом −3.0).
  **Продукт = выбранный аллокатор замораживается для S7 — один `test`.** test не читался/не сжигался;
  frozen-входы (sf_ds1) не тронуты; цель/риск 0.4 %/сплит 70/15/15/геометрия не менялись;
  живая торговля запрещена (G7/G8) до S7 PASS.

## 5. Команда воспроизведения (исполнено: канон + RERUN + A1-репро байт-идентичны; полный pytest 1967 passed exit 0)

```powershell
.\scripts\run.ps1 scripts\diag\sf_s6_20261214.py            # канон CPU (гейт train + report trainval)
.\scripts\run.ps1 -m pytest tests\test_sf_s6.py -q          # unit (24 passed)
.\scripts\run.ps1 -m pytest -q                              # полный pytest (1967 passed exit 0)
# детерминизм ×2/×3: повтор той же команды при том же git SHA -> payload_sha256 байт-идентичен
# (--smoke -> .tmp/, не коммитится; --out-suffix=-a1 -> reports/sf-s6-20261214-a1.*)
```

## 6. Проверки (выполнено — reduced-scope 2/2 PASS)

- **VER-20261214-007 ЗАКРЫТ 2/2 PASS** при фиксированном HEAD канона `38a60a4` ДО коммита:
  **A1** байт-репро с нуля (свежий прогон → payload `24195f2c…` 1-в-1, diff только `generated_utc`,
  MD sha256 байт-идентичен; V0-якорь == S5 4.064/−4.408; независимый пересчёт selection/гейта/DD
  (`.tmp/a1_dd_check.py`, 9/9 полей DD до 3 знаков); 24 passed; audit test 0/0) + **A2** слепое ревью
  7/7 пунктов пре-рега T-20261214-42 (`file:line`, решётка/правило/гейт/DD/PIT/детерминизм/тесты;
  pytest 24 + полный 1967; **0 BLOCKER / 0 MEDIUM / 3 LOW non-material**: LOW-1 мёртвая переменная
  `ballad` (s6:200-201); LOW-2 `n_months` — счётчик, явная дробь не выводится; LOW-3 хардкод
  `n_test_events_read_but_never_used=0` — конвенция S5 (s5:365), свойство frozen sf_ds1, аудировано в S3).
  Полный pytest 1967 passed exit 0. Тег `sf-S6-done` после 2/2 PASS; полная 3×2 — только при
  кандидате/merge в `main`.

## 7. Ограничения/риски (честные оговорки)

- **Supporting placebo на выбранной клетке X5 = False на волосок** (real 3.0350 vs q99 3.0416, B=200):
  supporting-бит, не гейтит PASS (primary 3/3), но фиксируется в отчёте как неусиленный факт —
  в S7 тест обязан дать подтверждение на невиданных данных.
- **trainval report-only: X5 mean 1.913 < 2.914** при расширенной истории (train+val 4 1560 событий) —
  деградация согласуется с S5 trainval (combined 2.611) и выбором не управляет; на test-горизонте
  (S7) mean может быть ниже — один `test` покажет честно.
- **DD raw по кумулятивной месячной книге** (raw −17.814 / stopped −4.806) — идёт от 48 месячных точек
  (train), стоп floor −3.0 срезает хвост; P(мес<−3 %)=0.0417 (2/48) — в пределах заявленного риска.
- **Ограничение мощности:** 1560 событий, месячная кластеризация учтена блочным bootstrap B=2000 и
  placebo B=200 (пер-клеточные cap-ы); VER-007 A3/A4-пункты покрываются reduced-scope
  (A2 file:line + аудит-счётчики канона: test 0/0, pit 0, lookahead_ok).
- **Направление семьи в `R` не переопределяется** (M1a short / M1b long фиксированы пре-рег S5);
  `flat_0.069` — report-only (A2-нок).
