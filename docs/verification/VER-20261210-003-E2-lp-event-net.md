# VER-20261210-003 — E2 LP-Event-Net: OOF гейт, слепой Δ, placebo (PLAN-20261210h EV-FIRST)

- **Артефакт:** `src/nn_robot/models/event_ev.py`, `src/nn_robot/data/event_ev_dataset.py`,
  `scripts/train_event_ev.py`, `configs/event_ev.yaml`, `tests/test_event_ev.py` (28),
  `tests/test_event_ev_dataset.py`; отчёт `reports/event-ev-model-RUN-20261211-020535-ev2net.{json,md}`;
  канон датасета `reports/event-ev-dataset-RUN-20261210-E2DS2.{json,md}` (payload …,
  n_trainval 784 {574/210}, n_costed 780, audit test 293/0); ADR-0031, EXP-20261210-004, MDL-20261210-001
- **Git SHA:** `ddf2af7f79b29ff474da2ef36a79771160a51620` (ветка `wip/lp-net`, тег `ev-E2-done`);
  в отчёте `git_sha` = ddf2af7
- **Вердикт:** **KILL** — выбранный `b1.0_main` EV +0.0149R < 0.50R → событийный контур insufficient
  (ADR-0031); max OOF EV по 20 конфигам +0.0149R; 20/20 отрисованы без post-hoc выбора.
- **Автор (не проверяет):** opencode (оркестратор — автор; проверка субагентами A1/A2 слепая)
- **Критерии приёмки:** TRIALS T-20261210-10 (pre-reg, N_trials=20 = 5 сидов×2b×2exit, все рендерятся):
  OOF гейт `hit ≥ 0.70 ∧ EV ≥ 0.72R ∧ n ≥ 100 ∧ ECE ≤ 0.05 ∧ CI LB(EV) > 0.30 (day-block B=2000,
  seed 20261210) ∧ Δ к слепому (тот же 1m-touch движок) ≥ +0.10R ∧ placebo (перестановка hit внутри дня)
  real ≥ q99`; kill `EV < 0.50R` → событийный контур insufficient (ADR с числами); N_trials все отрисованы,
  пост-hoc выбора сида/b/exit нет. PLAN-20261210h §6 (E2 спека).
- **Пакет контекста:**
  - `src/nn_robot/models/event_ev.py` (весь модуль), `scripts/train_event_ev.py`,
    `configs/event_ev.yaml`, `src/nn_robot/data/event_ev_dataset.py`, `tests/test_event_ev.py`,
    `tests/test_event_ev_dataset.py`;
  - отчёт `reports/event-ev-model-<run>.{json,md}` + датасет-канон `event-ev-dataset-RUN-20261210-E2DS2.*`;
  - входы (read-only, gitignored): `data/processed/events_e2/RUN-20261210-E2DS2/events_e2.parquet`
    (sha `3e72bfc4…`); 1m-лейк панели (d_lb/d_ex на каждое событие);
  - слепые якоря того же движка (из датасет-канона): b1.0_main 0.121/0.3885, b1.0_eve 0.1262/0.5033,
    b1.5_main 0.1791/0.2513, b1.5_eve 0.1274/0.3726 (EV/hit) — Δ-база, НЕ E1 close-to-close
    (net R 0.151/hit 0.533, Q5 0.558/0.679 — для сверки, не для Δ);
  - эксклюзия: **не коммитить** `data/processed/events_e2/*`, `data/raw/**`, `data/reference/**`;
    `reports/xsec-book-F2-F2-*` (4 stale untracked) не трогать.
  - Команды:
    ```powershell
    .\scripts\run.ps1 scripts\train_event_ev.py train            # прогон (GPU, 20 конфигов + LGBM)
    .\scripts\run.ps1 -m pytest tests/test_event_ev.py tests/test_event_ev_dataset.py -q
    ```
    RERUN детерминистичен (seeds {7,11,15,19,23}, `torch.use_deterministic_algorithms(True)`);
    отличаются только `run_id/git_sha/generated_utc`-метаполя, все прочие поля 1-в-1 с каноном.

## Волна 1 — воспроизведение и корректность (reduced-scope 2/2, решение владельца 2026-12-06)

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A1 | Независимое воспроизведение с нуля против канона (OOF-числа, гейт-биты, детерминизм, no-test-leak) | **PASS** | pytest `tests/test_event_ev.py tests/test_event_ev_dataset.py` **41 passed exit 0**. GPU **RERUN `RUN-20261211-024718-ev2net`** (RTX 5060 Ti, cuda=true): recursive diff vs канона `RUN-20261211-020535-ev2net`, игнорируя только `run_id`/`git_sha` → **0 substantive field diffs** (b1.0_main n47/hit 0.2128/EV +0.0149/ECE 0.3252/CI_LB −0.1754, verdict KILL, все 4 ячейки + lgbm + sel_preview 1-1). Re-derived leaderboard: max OOF EV = **b1.0_main +0.0149** == `chosen` (без пост-hoc по сиду). Гейт-биты по порогам `configs/event_ev.yaml`: hit/ev/n/ece/ci_lb/delta_blind False, placebo True → verdict False; `kill_triggered=True` (EV<0.50). Δ_blind = 0.0149−(−0.0736) = **+0.0885** ✓; blind EV из parquet (OOF ~630) −0.0739 ≈ −0.0736 (tol ≤3e-4). n_oof=630 = фолды 1..4 (fold 0 дропнут). **Placebo-вырожденность подтверждена** (p=1.0, real==q99==null_mean 0.2128; перестановка hit внутри дня инертна при детерминированной селекции по p̂ — не баг harness'а). **Test-leak 0** (guard `event_ev.py:249-254` + audit 293/0). Note (non-material): коммитный отчёт хранит 4 OOF-ансамбль-ячейки (средние по 5 сидам), а не 20 per-seed строк; 20 прогонов структурно присутствуют (`event_ev.py:644`, RERUN байт-детерминирован) — пре-reg «все рендерятся» на уровне прогона, выбор по OOF max EV делает сид-подгонку невозможной. |
| A2 | Слепое ревью кода против спеки (таргеты first-touch по 1m, PIT≤d_lb, CPCV purge/embargo, гейт-биты, placebo, kill, детерминизм, отчёт) | **PASS** | pytest **41 passed** (4.23s, CPU-only). 7/7 чек-лист ✓: гейт-биты (`event_ev.py:114-124,798-822`, `event_ev.yaml:75-87`); kill `ev<0.50→KILL` (`event_ev.py:965-973`, JSON:520-522); no-test-leak guard `seg⊆{train,val}` (`event_ev.py:249-254`) + audit 293/0; CPCV chrono K=5 по d_ex, purge, OOF=630=784−fold0; портфель `EV̂=p(b+1)−1−ĉ`, ранг `EV/σ`, dedupe, cap_per_day=3, глоб. rate ≈10/21·n_days; таргеты first-passage + PIT≤d_lb + `gap_1m` только вход; выбор b/exit по OOF max EV, 20 сид-ранов в отчёте. Числа JSON↔md↔EXP↔ADR 1-в-1. Findings non-blocking: **LOW-1** placebo-вырожденность (помечено «вырожденно»), **LOW-2** blind-anchor n=780 (все costed) vs model-blind n=630 (OOF) — скоупы разные, задокументировано, **LOW-3** ECE только на выбранном портфеле (разреженные бины); **INFO** early-stop на том же OOF-фолд-окне (мягкий оптимизм, pre-reg) + p̂ квантован (bf16). KILL не меняется. |

> Reduced-scope 2/2 (A1+A2) для research-волн до первого кандидата (решение владельца,
> TRIALS «Решение владельца», VER-20261206-001/002). Волны 2/3 (A3–A6) — только при кандидате
> и перед merge в `main`.

## Волна 2 — данные и статистика

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A3 | Утечки, point-in-time, выживаемость, roll | — (reduced) | в полный 3×2 при кандидате |
| A4 | CV, калибровка, CI, множественные сравнения (20 конфигов, day-block CI, placebo) | — (reduced) | в полный 3×2 при кандидате |

## Волна 3 — адверсариальная и операционная

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A5 | Стресс: гэпы, ликвидность, издержки, заём шорт, тонкий вечер | — (reduced) | в полный 3×2 при кандидате |
| A6 | Приёмка, documentation, runbook | — (reduced) | в полный 3×2 при кандидате |

## Итог

- **2/2 PASS (reduced-scope, решение владельца 2026-12-06):**
  - **A1 PASS** — независимый байт-репро с нуля: GPU RERUN `RUN-20261211-024718-ev2net` == канон
    (0 substantive diffs modulo run_id/git_sha), все OOF-числа/гейт-биты/kill 1-в-1, placebo-вырожденность
    подтверждена как корректная семантика перестановки, test-leak 0 (audit 293/0);
  - **A2 PASS** — слепое ревью 7/7, 0 BLOCKER, 3 LOW + 1 INFO задокументированы (KILL не меняют).
- **Решение оркестратора:** VER-20261210-003 **ЗАКРЫТ 2/2 PASS** — вердикт **KILL** подтверждён
  независимо (EV выбранного +0.0149R ≪ 0.50R; max OOF EV по 20 конфигам +0.0149R); событийный
  контур insufficient ([ADR-0031](../decisions/ADR-0031-e2-event-contour-insufficient.md)).
  Тег: `ev-E2-verified`. Волны 2/3 (A3–A6) — полный 3×2 только при кандидате и перед merge в `main`.

> Вердикт без доказательств недействителен. Автор артефакта не может быть проверяющим.
> A1/A2 работают слепо, не видя вердиктов друг друга.
