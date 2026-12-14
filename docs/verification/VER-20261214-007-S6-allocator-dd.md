# VER-20261214-007 — S6: аллокатор (cap/семейство/месяц) + DD-оболочка (SIGNAL-FORGE, тег `sf-S6-done`)

- **Артефакт:** аллокатор/DD `scripts/diag/sf_s6_20261214.py` (verbatim S5-функции `base_transform`/
  `apply_yield_band`/`z_by_month`/`book_from_score`/`delta_bootstrap`/`permute_within_month`/
  `mean_ci_lb`/`scope_report`/`gate_bits`; + `book_from_score(...,cap)`, `family_book_at`, `alloc_books`,
  `max_drawdown` (пик-впадина кумулятивной месячной книги), `dd_envelope` (стоп floor −3.0),
  `alloc_placebo` (пер-клеточные cap-ы, B=200 seed 20261213), `allocator_selection` (правило выбора),
  `cell_report`, CLI/render_md; БЕЗ импорта `sf_net`, CPU-only) + тесты `tests/test_sf_s6.py` (24) +
  вход (frozen `data/processed/sf_ds1/RUN-20261214-164954-sfds1/sf_ds1.parquet`, band `0.003<dyield<0.20`
  → 1560 = train 1143/val 417, 0 test-строк) + канон `reports/sf-s6-20261214.{json,md}` + метрики
  (решётка клеток/правило выбора/гейт/DD/audit) + документы с числами (TRIALS T-20261214-42,
  EXP-20261214-007, STATE update-38) — материальный.
- **Git SHA:** HEAD канона `38a60a4` (незакоммиченные пре-рег/harness/тесты/отчёт до коммита волны —
  A1/A2 работают на этом HEAD, payload 1-в-1); финальный HEAD волны = коммит + тег `sf-S6-done`
  (docs+reports+scripts+tests в одном коммите, push `wip/lp-net --tags`).
- **Автор (не проверяет):** opencode (оркестратор — автор артефакта; субагенты — только проверка).
- **Критерии приёмки:** `docs/experiments/TRIALS.md` T-20261214-42 (пре-рег до прогона —
  решётка/правило/гейт/DD зафиксированы, строки 2370–2428) и `docs/research/PLAN-20261213j-signal-forge.md`
  (§6 стр. 486, §7 Book-гейт 498–500). **S6 = REDUCE-реализация S5**: распределение месячного риск-бюджета
  (cap/семейство/месяц) + честный DD-контур (месячный стоп −3 %, envelope raw/stopped). Per-trade риск
  **RISK=0.004 FROZEN**; меняется только широта (cap/семейство/месяц). **Решётка** (uniform 0.4 %/сделку):
  V0(10,10) номина 8.0 **якорь S5 — в отбор НЕ входит** (обязан байт-повторить S5: mean 4.064 / raw p5
  −4.408, ANCHOR_TOL 0.001) + X1(8,10) 7.2 X2(10,8) 7.2 X3(8,8) 6.4 X4(10,5) 6.0 X5(8,5) 5.2 X6(5,5) 4.0.
  **Правило выбора (train primary, фиксировано):** PASS-клетка = X1..X6 с `mean≥2.914 ∧ raw p5≥−3 ∧
  worst со стопом≥−3`; выбрать **min номинал**, tie → выше raw p5; никакого post-hoc; V0 вне отбора.
  **Гейт (Book-гейт §7 на выбранной клетке):** те же 3 primary-бита S5 (mean / raw p5 / worst со стопом
  floor −3.0) + supporting `corr_families_le_0_3` (≤0.3), `both_families_positive`, `ci_lb_gt_0`
  (month-block B=2000 seed 20261214), placebo (perm `dyield` within (family,month), B=200 seed 20261213,
  real ≥ q99, клеточные cap-ы). **DD-оболочка** у каждой клетки/выбранной: mean/p5/worst, `n_months_below_floor`,
  maxDD пик-впадина кумулятивной книги (raw/stopped), P(month<−3 %), номинал. **Verdict:** PASS ⇔
  существует PASS-клетка X1..X6 на train (выбранная по правилу) → продукт = выбранный аллокатор
  замораживается для S7 (один `test`); иначе **S6 FAIL (REDUCE-REMAINING)**: развилка владельцу, test не сжигается.
  `trainval` — report-only (не управляет выбором).
- **Масштаб проверки:** по решению владельца (2026-12-06, research-цикл) — reduced-scope **2/2 (A1+A2)**;
  полная 3×2 — только при кандидате/merge в `main` (ветка `wip/lp-net`, не `main`).

## Факты канона (2026-12-15 — канон+RERUN+RERUN2 выполнены, детерминизм подтверждён)

- Канон `reports/sf-s6-20261214.{json,md}` (та же команда, HEAD `38a60a4`) + RERUN (без суффикса) +
  независимая копия `reports/sf-s6-20261214-rerun.{json,md}` — **payload байт-идентичен везде, кроме
  `generated_utc`** (payload_sha256 ≡ `24195f2ccf3abd8bb801662dab1f56bd4daa46e4f2e273fe35f31fa7f042a443`,
  MD sha256 ≡).
- **anchor_ok true**: V0 combined.train mean **4.064** / raw p5 **−4.408** (= S5 канон 1-в-1,
  `matches_s5_report: true`).
- **Selection (train primary):** **n_pass_cells 4**, pass_cells = **{X2, X3, X4, X5}**, **selected = X5
  (8,5), номинал 5.2 %/мес** (min notional; X6 не проходит mean 2.808 < 2.914; X1 не проходит raw p5
  −4.899).
- **Гейт на выбранной X5 (train):** mean **3.035** ≥ 2.914 (True); raw p5 **−2.574** ≥ −3 (True);
  worst raw **−16.007** / со стопом **−3.0** (True) → **n_primary_true 3/3 → verdict PASS**;
  supporting: corr(семей) **0.180** ≤ 0.3 (True); both>0 (True); month-block CI **[1.578, 4.481]** LB>0
  (True, B=2000 seed 20261214); placebo real 3.0350 vs q99 3.0416 → **False** (B=200, честный отчёт).
  DD-оболочка X5 train: maxDD **raw −17.814 / stopped −4.806**; P(мес<−3 %)=0.0417; n_months_below_floor 2.
- **Решётка (train, event, %/мес mean/p5/corr):** V0 4.064/−4.408/0.326; X1 3.928/−4.899/0.373;
  X2 3.810/−1.853/0.335; X3 3.674/−2.383/0.376; X4 3.171/−1.853/0.141; **X5 3.035/−2.574/0.180**;
  X6 2.808/−3.221/0.155.
- **Scope `trainval` (report-only, выбранная X5, 1560):** mean **1.913** < 2.914, p5 −6.484, worst raw
  −16.007 (7 мес < floor) / стоп −3.0; corr 0.115; CI [0.62, 3.207] LB>0; placebo 1.9126 < q99 2.2309
  (False); DD raw −41.084 / stopped −18.47; P(мес<−3 %)=0.1094.
- **Аудит:** band `[0.003, 0.2]` → n_drop_le 63 / n_drop_ge 13 / n_kept **1560** = train 1143 / val 417;
  n_secid 138; n_month_train 48; **test-строк в файле 0 / в агрегатах 0**; pit_flagged_rows 0;
  lookahead_ok true; продукт `dyield rule + costs (futures 2.1bp) + breadth allocator (cap/семейство/месяц);
  selected X5`, nn_deployed false.
- Полный pytest **1967 passed exit 0** (1943 S5 + 24 sf_s6 unit).

## Волна 1 — воспроизведение и корректность

| Агент | Роль | Вердикт | Доказательства (фактические) |
|---|---|---|---|
| А1 | Независимое воспроизведение с нуля | **PASS** | прогон `--out-suffix=-a1` → `reports/sf-s6-20261214-a1.{json,md}`; payload_sha256 **`24195f2c…` == эталон 1-в-1** (diff только `generated_utc`), MD sha256 байт-идентичен; V0-якорь == S5 (mean 4.064 / p5 −4.408, matches_s5_report); автономный пересчёт selection (n_pass 4, selected X5) и гейта X5 (primary 3/3, corr 0.180, CI [1.578, 4.481], placebo False) совпали; `.tmp/a1_dd_check.py` — все 9/9 полей DD-оболочки до 3 знаков; pytest test_sf_s6 24 passed exit 0; audit test 0/0 |
| A2 | Ревью кода/логики против спецификации | **PASS** | слепое ревью 7/7 пунктов пре-рега T-20261214-42 vs код с `file:line` (s6:65-73/76-78/120-148/151-182/239-258/261-263/285-286/325/362-364 → s5.325-344); решётка/номинал/правило/гейт/DD/PIT/детерминизм/тесты все PASS; **0 BLOCKER / 0 MEDIUM / 3 LOW non-material** (L1 s6:200-201 мёртвая `ballad`; L2 `n_months` счётчик; L3 хардкод аудит-счётчика по конвенции S5); pytest 24 + полный 1967 |

## Волна 2 — данные и статистика

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A3 | Утечки, PIT, roll, survivorship | — | reduced-scope (полная 3×2 только перед merge в `main`); вход — frozen sf_ds1 (S3 VER-004 PASS), направление семьи в `R` (не переопределяется), `test_events_in_aggregates=0`/`pit_flagged_rows=0`/`lookahead_ok=true` — проверены A2 с file:line и аудит-счётчиками канона |
| A4 | CV, калибровка, CI, множественные сравнения | — | там же; month-block bootstrap B=2000 seed 20261214 (CI LB>0 — supporting), placebo q99 B=200 seed 20261213 (пер-клеточные cap-ы); N_trials пре-закреплён (1 решётка + детерминированное правило, без подбора) |

## Волна 3 — адверсариальная и операционная

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A5 | Стресс: гэпы, ликвидность, издержки | — | reduced-scope; стоп floor −3.0 + DD-оболочка raw/stopped; event_cost (futures-нога 2.1 бп, S2-PASS); REDUCE-семантика: снижение широты (cap), не подгонка |
| A6 | Приёмка, документация, готовность | — | там же; docs-as-code в коммите волны (TRIALS/EXP/journal/STATE/NEXT/VER); продукт заморожен для S7 (один `test`) |

## Итог

- 6 PASS: reduced-scope **2/2 (A1+A2) — ЗАКРЫТ 2026-12-15** (A1 байт-репро с нуля payload 1-в-1 +
  независимый пересчёт selection/гейта/DD; A2 слепое ревью 7/7, 0 BLOCKER / 0 MEDIUM / 3 LOW
  non-material; полный pytest 1967 passed exit 0 — лог `logs/console/20261215_004202_-m.log`).
- Интерпретация (независимо подтверждена): код после канона `38a60a4` НЕ менялся (волна — только docs +
  новые untracked отчёты). **S6 = PASS** ⇔ существует PASS-клетка (X5) по правилу выбора пре-рега → **продукт
  = выбранный аллокатор (X5: cap_M1a 8 / cap_M1b 5, номинал 5.2 %/мес) замораживается для S7 — один `test`.**
  Honest caveat: supporting placebo на выбранной клетке False (3.0350 vs q99 3.0416) и trainval mean 1.913
  < 2.914 (report-only) — задокументированы (EXP-007 §7, TRIALS), PASS не гейтят (primary 3/3).
- Блокирующие замечания: —
- Решение оркестратора: **S6 = PASS** (T-20261214-42). test не читался/не сжигался; frozen-входы не
  тронуты; цель/риск 0.4 %/сплит 70/15/15/геометрия не менялись; живая торговля запрещена (G7/G8);
  медаль — коммит + тег `sf-S6-done` + push `wip/lp-net --tags`; согласование с владельцем по S7 (один `test`).
- Подпись/дата: opencode, 2026-12-15.
