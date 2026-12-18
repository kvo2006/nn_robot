# VER-20261218-003 — G1: часовые скрины и правила (GOAL-3, часовая частота)

- **Артефакт:** код `src/nn_robot/signal/hg_hourly_screen.py`, раннер `scripts/diag/hg_g1_20261218.py`,
  тесты `tests/test_hg_g1.py` (12), отчёт `reports/hg-g1-20261218.{json,md}` (payload `095f1a83…`),
  S_U-данные `.tmp/hg_hourly_300.parquet` (153 имени), `.tmp/hg_hourly_entry_300.parquet`,
  EXP-20261218-003
- **Git SHA:** ветка `wip/lp-net`, HEAD `6613caf` (канон), тег `hg-G1-done` (после VER)
- **Автор (не проверяет):** opencode
- **Оркестратор:** opencode
- **Критерии приёмки:** `docs/experiments/TRIALS.md` T-20261218-56 (пре-рег: гейт `any_screen_pass` ∧ FDR ∧
  placebo ∧ ±15′ ∧ cost ∧ missed ∧ n_test=0 ∧ lookahead ∧ **OOF IC ≥ IC_bar=0.4145**; замороженные пороги меток:
  H=8 → ret≥+1 % ∧ dd≥−1.5 % (18.1 %), H=24 → ret≥+2 % ∧ dd≥−3 % (17.7 %)), `docs/research/PLAN-20261218p-goal3.md`
  (§3.2 G1, §4 развилка D4), ADR-0038/0039/0040 (параметры/тайминг); reduced-scope 2/2 для research-артефакта
  до первого кандидата.
- **Пакет контекста (для A1/A2):** модуль `src/nn_robot/signal/hg_hourly_screen.py` + раннер
  `scripts/diag/hg_g1_20261218.py` + тесты `tests/test_hg_g1.py`; G0-модуль `src/nn_robot/signal/hg_hourly_judge.py`
  (судья `judge_rollout_hourly`) и `hg_portfolio_metrics.py` (`paired_bootstrap`/`bh_fdr`/`shuffle_placebo`,
  COST_BP_PER_SIDE 7.25, VAL_END 2025-04-23); данные 40u `.tmp/probe_hourly40.parquet` +
  `.tmp/hg_hourly_entry_40.parquet`, S_U `.tmp/hg_hourly_300.parquet` + `.tmp/hg_hourly_entry_300.parquet`;
  кандидат `data/raw/moex_shares/RUN-20261207-224128-ca68936/candles`;
  команды: `.\scripts\run.ps1 -m pytest tests\test_hg_g1.py -q`,
  `.\scripts\run.ps1 scripts\diag\hg_g1_20261218.py` (канон+RERUN ×2, payload==), полный `pytest`.
  Ожидаемые числа: **any_screen_pass=False, FDR 0/24 значимых, OOF IC всех 24 тестов ∈ [−0.0053, +0.0114] при
  IC_bar=0.4145, best_ic=0.0114, best_book_mean=0.859**; базы: 40u comp +0.074/−16.17 (cost 0.25, пусто 46.3 %),
  S_U comp −0.513/−39.99 (cost 0.557, пусто 59.2 %); лучший книжный Δ S_H1|ridge|H8 +0.859/−8.64 (Δmean LB
  +0.166 p=0.02, FDR q=0.480, IC 0.0009); `n_test_in_aggregates=0`, `lookahead_ok`; канон==RERUN байт-идентичны.

## Волна 1 — воспроизведение и корректность (reduced 2/2)

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A1 | Независимое воспроизведение с нуля | **PASS** | `run.ps1 -m pytest tests\test_hg_g1.py` → 12 passed; полный независимый повтор раннера ≈18 мин: `payload_sha256=095f1a83…` байт-в-байт == канон (различие только `generated_utc`/`timing_s`); any_screen_pass=false, n_tested=24, ic_bar=0.4145, best_ic=0.0114, best_book_mean=0.859; prevalence H8=0.1813/H24=0.1770; OOF IC S_H0|ridge|H8 −0.002; FDR 0/24 (min p=0.02>0.004167); S_H1|ridge|H8 +0.859/−8.64 (LB +0.166, p=0.02, q=0.48, IC 0.0009); S_U −0.513/−39.99, cost>0.30; кэши 40u/SU заканчиваются 2025-04-23=VAL_END, n_test_in_aggregates=0, lookahead_ok. Minor: эмбарго в слотах vs own-bar метки (при IC≈0 без влияния). |
| A2 | Ревью кода/логики против спецификации | **PASS** | pytest test_hg_g1.py 12 passed; прокси-прогон: base H8 0.1813/H24 0.177 (==пре-рег), OOF IC S_H0|ridge|H8 −0.002; построчная проверка меток (hг_360-366/61-64, train_mask `slot_pos+H<b0` L444), признаков (own-bar, S_H1 shift-1д), OOF/IC (N_BLOCKS=8, warmup 250, embargo=H, IC_BAR=0.4145), книги/судьи (k=5, trail .08/TP .20, delay 7′, cost 7.25 бп), гейта (8 условий в `screen_pass` hg_g1_20261218.py:216-230), детерминизма, S_U (153 имени, QA ≥500 баров, ≤VAL_END). Minor×5 (термины up_move8/h_vol_share, overnight-прокси, окно месяц-бустрапа с кэш-месяцами, фикс-комиссия 7.25 бп без per-name PIT, различение D2/D3 в print) — не влияют на вердикт/числа. |

## Волны 2–3

Полный 3×2 — только при кандидате и перед merge в `main` (решение владельца 2026-12-06); для G1 (research,
numerical gate, FAIL) — reduced 2/2.

## Итог

- **2/2 PASS** (A1 — независимое воспроизведение, байт-в-байт канон; A2 — ревью кода vs спецификации).
- Блокирующие замечания: нет (A1 minor: эмбарго OOF в слотах vs own-bar-метки — при IC≈0 без влияния;
  A2 minor×5 — терминология/прокси, не влияют на числа).
- Вердикт: **G1 ЗАКРЫТ — FAIL по гейту улучшения** (any_screen_pass=False, FDR 0/24, OOF IC всех 24 тестов
  ∈ [−0.0053, +0.0114] при IC_bar=0.4145; S_H1|ridge|H8 книга +0.859/−8.64 отвергнута FDR/IC — артефакт
  множественных сравнений; S_U 153 имени не помогает, cost>0.30).
- Решение оркестратора: → **ветка D4 → G2** (план §4; T-20261218-57, событийный трек X5 `sf_ds1` в часовом
  судье, полный H3-гейт §1).
- Подпись/дата: opencode, 2026-12-18

> Вердикт без доказательств недействителен. Автор артефакта не может быть проверяющим.
