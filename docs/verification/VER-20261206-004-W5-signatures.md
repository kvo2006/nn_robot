# VER-20261206-004 — W5: лог-сигнатуры пути (SG) — инкрементальный lift над F4

- **Артефакт:** код (`src/nn_robot/data/features_signature.py`, `scripts/build_signature_features.py`,
  `configs/features_signature.yaml`, `src/nn_robot/models/sig_v1.py`, `scripts/train_w5.py`,
  `configs/train_w5.yaml`, `tests/test_{features_signature,sig_v1,train_w5}.py`) + SG-блок
  `data/processed/features_v4/SG/v1/` (`sg.parquet` sha `6601b328…`, 21 null-реплик) + predictions
  `data/processed/w5_predictions/v1/RUN-20261206-w5canon/` (A `63b8fcd5…` / B `6d9e61a6…`) + отчёты
  `reports/w5-sig-RUN-20261206-w5canon.{json,md}`, `reports/eval-w5-RUN-20261206-w5canon-val.{json,md}`
  (+ `-repro` — байт-идентичны) + леджджер-строка W5 `sig-path` (FAIL).
- **Git SHA:** commit волны W5 (см. git log; ветка `wip/lift-program`, тег `lift-W5-done`); frozen входы
  (labels/F4/1m/SG/options) не тронуты.
- **Автор (не проверяет):** субагенты TASK-A (SG-блок) / TASK-B (harness) + оркестратор (гейт и интеграция)
- **Оркестратор:** opencode (main agent)
- **Критерии приёмки:** `docs/research/PLAN-20261206-lift-program.md` §5 (T-20261206-05); метод зафиксирован:
  `docs/experiments/TRIALS.md` «W5 (T-20261206-05) — метод зафиксирован ДО прогона».
  **PASS ⇔ `ΔL ≥ +0.07` ∧ `real-vs-shuffled p ≤ 0.05` (K=21) ∧ `WFCV B>A в ≥4/6`**.
  test (`day > 2025-09-26`) не читается; цель/риск/сплит/геометрия не меняются.
- **Измерено (кан. `RUN-20261206-w5canon`, репро `w5canon-repro` — pred sha `63b8fcd5…`/`6d9e61a6…`,
  eval-json `4FEA25B5…` байт-идентичны; w5-sig-пейлоад 0 diffs вне run_id):** base 0.3400,
  L_A **0.9488** / L_B **1.0437**, **ΔL +0.0949** (≥+0.07 ✅); **null_p 0.1364** (2/21 ≥ B, ❌);
  **WFCV 2/6** (❌); судья B: precision 0.3548, rate 9.91/мес, EV −0.0913R (CI [−0.366,+0.194] ∋ 0),
  AUC-PR A 0.3802/B 0.3779, stress ×1.5 −0.1826/×2 −0.0256; random 0.3441±0.0282. **ВЕРДИКТ: FAIL**
  ([EXP-20261206-005](experiments/EXP-20261206-005-W5-signatures.md),
  [MDL-20261206-003](models/MDL-20261206-003-sig-path-W5.md)). test не сожжён (0 test-строк).
- **Пакет контекста:**
  - Входы: `data/processed/features_v4/F4/v1/f4.parquet` (sha `6046ecd4…`), long-лейбл
    `labels_v2/RUN-20261203-W02lab-1/long` (12 940, ADR-0020), SG `.../SG/v1/sg.parquet` (sha `6601b328…`).
  - Команды: `.\scripts\run.ps1 scripts\train_w5.py --run-id RUN-20261206-w5canon --config configs/train_w5.yaml`;
    репро `... --run-id RUN-20261206-w5canon-repro ...`; `.\scripts\run.ps1 -m pytest tests\test_train_w5.py
    tests\test_sig_v1.py tests\test_features_signature.py -q`.
  - Бейзлайн леджера: W4 FAIL `L 0.9772, ΔL +0.0000` (строки `reports/lift-ledger.json`).

## Волна 1 — воспроизведение и корректность

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A1 | Независимое воспроизведение с нуля (SG→F4+SG→GBDT A/B/N_k→судья/гейт) | PASS/FAIL | команды, SHA256, сверка всех чисел гейта/судьи с EXP (≤1e-3), test=0, репо не мутирован |
| A2 | Ревью кода/логики против TRIALS-метода (вкл. 4 фикса harness + фикс судьи; PIT SG ≤D-1; shuffle-null валиден; ΔL-конвенция; no-test) | PASS/FAIL | `file:line`, pytest, перечень находок |

## Волна 2 — данные и статистика

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A3 | Утечки/point-in-time, coverage-гейт, отсутствие test | — | не требуется по решению владельца (2/2 до кандидата) |
| A4 | Статистика: null-распределение, множественные сравнения, fold-бутстрап | — | не требуется по решению владельца |

## Волна 3 — адверсариальная и операционная

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A5 | Стресс, дегенерация, лимиты | — | не требуется по решению владельца |
| A6 | Приёмка: PLAN §5, ледджер, EXP/MDL/TRIALS, документация | — | не требуется по решению владельца |

## Итог

- Волна 1:
  - **A2 PASS** (слепое ревью, 6/6 критических проверок PASS — PIT/shuffle `d[0]`, gate-алгебра ΔL, null p
    (1+2)/22, WFCV B>A purged, judge-bridge ns-day/t1_ts/cluster, детерминизм; pytest 118 passed; фикс судьи
    dtype bool/int64 — ранг-нейтрален, eval-json байт-прежний; side_selector CUDA — fail-closed). 3 LOW
    non-material (L1 `sg_na` на «любая» не-конечная фича; L2 `d[0]` не перемешивается — консервативный null
    задокументирован; L3 PerformanceWarning `train_w5.py:337-338`) — приняты задокументированно.
  - **A1 — PASS** (репро с нуля, GPU, scratch `.tmp\w5a1`, 5 redirect-правок корня вывода, логика 0):
    predictions == эталон по SHA256 (`63b8fcd5…`/`6d9e61a6…`) **и** `pd.assert_frame_equal` exact
    (10 883×11, dtypes совпали); все числа гейта/судьи = реф (|d|=0.000: base 0.339987, L_A 0.9488,
    L_B 1.0437, ΔL +0.0949, null_p 0.1364, wfcv 2/6, EV −0.0913, stress ×1.5 −0.1826/×2 −0.0256, prec 0.3548,
    rate 9.91, AUC-PR A 0.3802/B 0.3779, 21 N_* ≤ 1e-3); eval-json == эталон (sha prefix `4FEA25B5…`);
    **0 test-строк** (day.max 2025-09-26 ≤ val_end); репо не мутирован (lift-ledger.json/canonical mtime и
    хэши не тронуты; M `lift-ledger.md` mtime 17:05 < старт A1 17:15 — внешний рендер, не A1).
- Волны 2–3: **не требуются по решению владельца от 2026-12-06** — reduced-scope verification **2/2 (A1+A2)**
  для research/FAIL-артефактов до первого кандидата; полная 3×2 — только для кандидата и merge в `main`
  (записи: TRIALS «Решение владельца», STATE §6, journal 2026-12-06; прецедент W2/W3/W4 — VER-20261206-001/002/003).
- **Итог: verification 2/2 PASS (A1 + A2).**
- Измеренный вердикт волны: **FAIL** (все pre-registered клетки гейта FAIL: null_p 0.1364 и WFCV 2/6;
  ΔL +0.0949 точечно выше барьера +0.07, но не робастен — fold-bootstrap P(>0)=0.023 (B хуже A);
  EV −0.0913R (CI ∋ 0)). Блокирующих замечаний нет — честный отрицательный результат волны.
