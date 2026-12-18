# VER-20261218-004 — G2: событийный трек X5 `sf_ds1` в часовом судье (GOAL-3, часовая частота)

- **Артефакт:** код `src/nn_robot/signal/hg_hourly_event.py` (новый), расширение судьи `sides`
  (`src/nn_robot/signal/hg_hourly_judge.py`, SHORT-зеркало), раннер `scripts/diag/hg_g2_20261218.py`, тесты
  `tests/test_hg_g2.py` (11), отчёт `reports/hg-g2-20261218.{json,md}` (payload `f6b095d1…`),
  EXP-20261218-004-G2-event-track-hourly.md
- **Git SHA:** ветка `wip/lp-net`, HEAD `dcd37c5` (G1); G2-канон; тег `hg-G2-done` (после VER)
- **Автор (не проверяет):** opencode
- **Оркестратор:** opencode
- **Критерии приёмки:** `docs/experiments/TRIALS.md` T-20261218-57 (пре-рег: полный H3-гейт §1 → mean ≥3.0 ∧
  p5 ≥−3.0 ∧ worst stopped ≥−3.0 ∧ maxDD ≥−10 ∧ CI LB>0 ∧ placebo ∧ +15′ знак ∧ cost ≤0.30 ∧ missed ≤1 %
  ∧ n_test=0 ∧ lookahead ∧ **OOF IC ≥ IC_bar=0.4145** ∧ FDR BH q≤0.10; ветвление §4 **D6 → X5 закрыт → G4**),
  `docs/research/PLAN-20261218p-goal3.md` (§3.2 G2, §4 D6), ADR-0038/0039/0040; reduced-scope 2/2 (решение
  владельца 2026-12-06).
- **Пакет контекста (для A1/A2):** `src/nn_robot/signal/hg_hourly_event.py` (load/usable/build/placebo/
  sparse-ic/monthly-stop), `src/nn_robot/signal/hg_hourly_judge.py` (судья `judge_rollout_hourly` + `sides`
  SHORT-зеркало, `build_hourly_panels`), `scripts/diag/hg_g2_20261218.py`, `tests/test_hg_g2.py`;
  вспомогательные `hg_hourly_screen.py` (`book_src`/`gate_result`/`oof_ic`, IC_BAR=0.4145),
  `hg_screen.py` (`paired_bootstrap`/`bh_fdr`); данные 40u `.tmp/probe_hourly40.parquet` +
  `.tmp/hg_hourly_entry_40.parquet`; события frozen `data/processed/sf_ds1/RUN-20261214-170742-sfds1/sf_ds1.parquet`
  (1636 train/val, test 0 строк). Команды:
  `.\scripts\run.ps1 -m pytest tests\test_hg_g2.py -q` (11 passed),
  `.\scripts\run.ps1 scripts\diag\hg_g2_20261218.py` (канон+RERUN, payload==`f6b095d1…`), полный pytest
  (2117 passed/1 skip). Ожидаемые числа: база comp +0.074/−16.17 (cost 0.25, пусто 46.3 %); **n_usable=525
  (M1a short 247, M1b long 278), дедуп (secid,entry_day) по макс |dyield|, tie→M1b, входной день = первый
  panel-день ≥ базиса (M1a d_ex, M1b declared_date), ≤VAL_END; счёт конечен только во входном дне (PIT)**;
  **any_scenario_pass=False, FDR 0/4, OOF IC mean_ic=None (0 слотов ≥20 имён), primary presence_both
  −0.134/−23.46/cost 0.049/1.86 сд-мес, Δmean −0.208, LB −0.882, p 0.7155**; другие книги presence_long
  −0.065/−15.04, presence_short −0.106/−21.05, dyield_both +0.059/−14.44; `n_test_in_aggregates=0`,
  `lookahead_ok=true`; **`sides=None` байт-идентичен explicit long-only** (канон-база comp не изменилась);
  канон==RERUN байт-идентичны (payload==). FAIL-вердикт ожидаем, НЕ подгонять к PASS.

## Волна 1 — воспроизведение и корректность (reduced 2/2)

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A1 | Независимое воспроизведение с нуля | **PASS** | Независимая проба `.tmp/a1_g2_probe.py` (собственный mapping/scores/metric; судья как объект проверки). PANEL 692 145/40/1589 дн, max 2025-04-23 ≤ VAL_END, 0 test-дней. События: 1636 train/val (0 test-строк), **usable 525 (M1a 247 short / M1b 278 long)**, отброс 1105 вне 40u/0 вне календаря/0 после VAL_END — mapping **байт-в-байт равно** `hge.usable_events`. PIT: 6483 конечных ячеек == 6483 ненулевых sides, finite только во входном дне, sides=±1 посегментно. Книги через `judge_rollout_hourly` (k=5/trail .08/TP .20/delay 7′/plan/guards/allow both/7.25 бп): **comp +0.074/−16.17** (cost 0.25, empty 46.3, 9.86, n_entered 710, missed 2); **presence_both −0.134/−23.46** (cost 0.049, 1.86, Δmean −0.208, LB −0.882, p 0.7155); presence_long −0.065/−15.04 (1.58); presence_short −0.106/−21.05 (0.85); dyield_both +0.059/−14.40 (1.89) — boot d_maxdd/LB/p_mean/p_maxdd/n_months=72 совпали во всех 4. Гейт: **any_scenario_pass=False, FDR 0/4, sparse IC mean_ic=None** (max_finite_per_slot 6 < 20, 0 слотов ≥20 имён); placebo −0.011, +15′ −0.155 (знак сохранён). Целостность: n_test=0, lookahead_ok=True, `sides=None` байт-идентичен явному long-only, судья детерминирован; **payload_sha256 `f6b095d1…` на двух прогонах канона**, reports == после нормализации generated_utc/timing; `pytest tests/test_hg_g2.py` → 11 passed (24.7 s). INFO (не материал): в пре-реге TRIALS «train 1281 + val 355», фактический frozen train 1196 / val 440 (сумма 1636 совпадает; G2 читает train∪val — гейт-номера не меняются). |
| A2 | Ревью кода/логики против спецификации | **PASS** | `hg_hourly_event.py` PIT корректен (M1a базис `d_ex`/M1b `declared_date`, `entry_day` первый panel-день ≥ базиса ≤ VAL_END, дедуп детерминирован (max |dyield|, tie→M1b) :126‑150); счёт конечен только во входном дне (:192), `R` не используется как фича; placebo seed 20261218 сохраняет месяц-ставку (:208‑222); `sparse_ic_audit` честен — `mean_ic=None`/`meets_ic_bar=False` при 0 слотов ≥20 имён (:260‑270); Judge SHORT-зеркало: вход `cash += notional − fee`, SL сверху/TP снизу (:674‑675), SL-first (:507‑510), NAV `−units·px` для шорта (:533,690), дневной стоп по HIGH (:575‑578), `_stop_review_short` трейлинг вниз + инвариант `close−TP≥2·(SL−close)` (:366‑373), гэп-филл зеркально (:386‑390); `sides=None` → long-путь нетронут (:669). Пробы A2: `.tmp/probe_a2_g2.py` — шорт на падающей синтетике **+2.87 %** vs лонг **−1.53 %**; инвариант слак 4.0 на входе / 2.32 после трейлинга; **база comp на реальном панеле mean +0.074/maxDD −16.17/cost 0.25/n_test=0/lookahead_ok=True** байт-в-байт; `pytest tests/test_hg_g2.py` → 11 passed; отчёт воспроизводит n_usable 525, presence_both −0.134/−23.46, FDR 0/4, any_scenario_pass=False. Minor (не дефект): при объявлении днём позже открытия первые слоты M1b-дня формально до публикации — следует пре-регу дословно, на вердикт не влияет. |

## Волны 2–3

Полный 3×2 — только при кандидате и перед merge в `main` (решение владельца 2026-12-06); для G2 (research,
numerical gate, FAIL) — reduced 2/2.

## Итог

- **2/2 PASS** (A1 — независимое воспроизведение, байт-в-байт + n_test=0/lookahead/determinism; A2 — ревью кода против спека, PIT/short-зеркало/placebo/sparse-IC честность/byte-identity `sides=None`).
- Блокирующие замечания: **нет**. Minor (не материал): (1) A1 — пре-рег TRIALS «train 1281+val 355» vs факт frozen train 1196/val 440 (сумма 1636; G2 от сплита не зависит); (2) A2 — при объявлении днём позже открытия первые слоты M1b-дня формально до публикации (следует пре-регу дословно). Оба замечания на вердикт не влияют, записаны для протокола.
- Вердикт: **G2 ЗАКРЫТ — FAIL по полному H3-гейту** (any_scenario_pass=false, FDR 0/4, OOF IC sparse-null;
  все 4 сценария отрицательны к базе comp; → D6).
- Решение оркестратора: → **D6 → X5 закрыт (`test` не сжигать) → G4 (D6)** (план §4; T-20261218-59 по триггеру).
- Подпись/дата: opencode, 2026-12-18
