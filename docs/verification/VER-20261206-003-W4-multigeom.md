# VER-20261206-003 — W4: плотная решётка геометрий (multigeom-576, argmax EV̂)

- **Артефакт:** код (`src/nn_robot/models/multigeom_v1.py`, `scripts/train_multigeom.py`,
  `configs/train_multigeom.yaml`, `tests/test_multigeom.py`) + predictions
  `data/processed/models_v4/train_multigeom/v1/RUN-20261206-w4canon/` (sha `161cc9c8…`) + отчёты
  `reports/train_multigeom-RUN-20261206-w4canon.{json,md}` + eval+`reports/eval-w4-RUN-20261206-w4canon-val.{json,md}`
  + леджджер-строка W4 (FAIL).
- **Git SHA:** commit волны W4 (см. git log; ветка `wip/lift-program`, тег `lift-W4-done`); frozen входы
  (pool/F4/econ) и frozen labels/F2–F5/oracle не тронуты.
- **Автор (не проверяет):** субагент Build (W4) + оркестратор (гейт-ΔL и юнит-тесты)
- **Оркестратор:** opencode (main agent)
- **Критерии приёмки:** `docs/research/PLAN-20261206-lift-program.md` §4 (T-20261206-04); метод зафиксирован:
  `docs/experiments/TRIALS.md` «W4 (T-20261206-04) — метод зафиксирован ДО прогона», §7 (аmend: ΔL в ×-единицах
  на тех же выбранных строках). **PASS ⇔ `(L ≥ 1.25 ИЛИ ΔL ≥ +0.12)` ∧ `EV_ci_95 ∌ 0` ∧ `stress ×1.5 > 0`**.
  test (`day > 2025-09-26`) не читается.
- **Измерено (кан. `RUN-20261206-w4canon`, репро `w4canon2` — pred sha `161cc9c8…`, eval json `36309b20…`
  байт-идентичны):** WFCV PR-AUC 0.3717..0.3777 (7/7), judge precision **0.3704** (CI [0.2592,0.5000], n=81,
  8.63/мес), base_always_long 0.3790, control_base 0.3664, **prec_ctrl_same 0.3704 → L 0.9772, L_ctrl 0.9772,
  ΔL +0.0000**, EV_net +0.0425 (CI [−0.380,+0.507]), stress ×1.5 −0.1546 / ×2 −0.0669, deflated AUPR E[max|null]
  0.1959. **ВЕРДИКТ: FAIL** ([EXP-20261206-004](experiments/EXP-20261206-004-W4-multigeom.md),
  [MDL-20261206-002](models/MDL-20261206-002-multigeom-576-W4.md)). test не сожжён.
- **Пакет контекста:**
  - Входы: `data/processed/touch_grid/v1/RUN-20261205-touchgrid1/pool.parquet` (sha `c27a2f9e…`),
    `data/processed/features_v4/F4/v1/f4.parquet` (sha `6046ecd4abc7…`), econ-отчёт (только архив).
  - Команды: `.\scripts\run.ps1 scripts\train_multigeom.py --run-id RUN-20261206-w4canon --config configs/train_multigeom.yaml`,
    репро `... --run-id RUN-20261206-w4canon2 ...`; `.\scripts\run.ps1 -m pytest tests\test_multigeom.py -q` (17).
  - Бейзлайн леджера: W3 FAIL `L 1.080, EV …` (строки `reports/lift-ledger.json`).

## Волна 1 — воспроизведение и корректность

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A1 | Независимое воспроизведение с нуля (pool+F4 → model → predictions → судья/гейт) | PASS/FAIL | команды, SHA256, сверка всех чисел с EXP (≤1e-3) |
| A2 | Ревью кода/логики против TRIALS-метода (EV̂ один раз, argmax cOk∧adm, timeout=−1, те же-строки ΔL, no-test) | PASS/FAIL | `file:line`, pytest; доп. A2-rerun гейт-фикса |

## Волна 2 — данные и статистика

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A3 | Утечки/point-in-time: train-only пейоффы g_win/g_loss, adm_<H> гейт, r_multiple-конвенция, отсутствие test | — | не требуется по решению владельца (2/2 до кандидата) |
| A4 | Статистика: EV_ci, stress, дефлейтинг N=576, PBO/мн. сравнения | — | не требуется по решению владельца |

## Волна 3 — адверсариальная и операционная

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A5 | Стресс: cell-дегенерация, no-trade, портфельные лимиты, корреляции клеток | — | не требуется по решению владельца |
| A6 | Приёмка: соответствие PLAN §4, ледджер, EXP/MDL/TRIALS, документация | — | не требуется по решению владельца |

## Итог

- Волна 1: **A2 PASS** (слепое ревью 8/8; 3 LOW устранены — секция отчёта `bases` дополнена `prec_ctrl_same`/
  `L_ctrl`, плюс LOW зафиксирован) + **A2-rerun (слепое ревью гейт-фикса ΔL) PASS** (8/8, pytest 1218); **A1 PASS** —
  независимый байт-репро из scratch `.tmp\w4a1` (6 redirect-правок корня вывода, логика 0): predictions == эталон
  (`pd.testing.assert_frame_equal` exact; pred sha `161cc9c8…`, eval-json `36309b20…` во втором прогоне совпал
  байт-в-байт), все числа гейта/судей/дефлейтинга = реф (|d|=0), test rows 0, day max 2025-09-25, `y_control`/`t1_ts`
  присутствуют; репозиторий не мутирован (scratch-only, `reports/lift-ledger.json` mtime до прогона).
- Волна 2 (A3/A4) и Волна 3 (A5/A6): **не требуются по решению владельца от 2026-12-06** — reduced-scope
  verification **2/2 (A1+A2)** для FAIL/research-артефактов до первого кандидата; полная 3×2 — только для
  кандидата и merge в `main` (записи: TRIALS «Решение владельца», STATE §6, journal 2026-12-06).
- Блокирующие замечания: нет (все pre-registered гейты FAIL — честный отрицательный результат волны).
