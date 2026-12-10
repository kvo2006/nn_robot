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
| A1 | Независимое воспроизведение с нуля против канона (OOF-числа, гейт-биты, детерминизм, no-test-leak) | **PENDING** | |
| A2 | Слепое ревью кода против спеки (таргеты first-touch по 1m, PIT≤d_lb, CPCV purge/embargo, гейт-биты, placebo, kill, детерминизм, отчёт) | **PENDING** | |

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

- Вердикты A1/A2 — после прогона.
- Решение оркестратора — после закрытия 2/2.

> Вердикт без доказательств недействителен. Автор артефакта не может быть проверяющим.
> A1/A2 работают слепо, не видя вердиктов друг друга.
