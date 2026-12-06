# VER-20261206-005 — W6: meta-labeling + EV-портфель + capacity (метод T-20261206-06)

- **Артефакт:** код (`src/nn_robot/models/meta_portfolio_v1.py`, `scripts/train_w6.py`,
  `configs/train_w6.yaml`, `tests/test_meta_portfolio_v1.py`, `tests/test_train_w6.py`) + артефакт-прогнозы
  `data/processed/w6_predictions/meta/v1/RUN-20261206-w6canon/` (predictions_meta.parquet sha `C70A0826…`;
  репро `-repro` байт-идентичен) + отчёты `reports/w6-meta-RUN-20261206-w6canon.{json,md}` (+ `-repro`,
  `reports/capacity-RUN-20261206-w6canon.{json,md}`) + леджджер-строка W6 `meta-portfolio` (FAIL).
- **Git SHA:** commit волны W6 `f6ea035` (ветка `wip/lift-program`, тег `lift-W6-done`); frozen входы
  (labels/F4/SG/W5-preds) не тронуты.
- **Автор (не проверяет):** оркестратор (opencode) — постановка контракта и интеграция; build канона/репро —
  субагент Build (волна W6).
- **Оркестратор:** opencode (main agent)
- **Критерии приёмки:** `docs/experiments/TRIALS.md` W6 block (T-20261206-06; SpecAudit M1–M3 + 2 MEDs
  зафиксированы ДО прогона): **FAIL = честный контракт** (ADR-0024). Гейт: tier-1 `EV ≥ +0.10R ∧ CI ∌ 0 ∧
  DD p5 ≥ −3 % ∧ n ≥ 100 (M3 hard)`, tier-2 `EV ≥ 7.5/N_realized` (M1/M2), meta > no-meta ≥4/6 WFCV,
  permutation/random null p ≤ 0.05, stress ×1.5/×2, детерминизм ×2 байт-id, MED-3 n/base_rate по сегменту.
  test (`day > 2025-09-26`) не читается; цель/риск/сплит/геометрия не меняются.
- **Измерено (кан. `RUN-20261206-w6canon`, репро `-repro` байт-идентичен: pred sha `C70A0826…`, все отчётные
  блоки идентичны):** **дегенеративная воронка** — spearman(p_raw,y) train 0.8287 / val 0.0252; `q_train`
  0.826058 > val p_raw max 0.8122 → **n_sel_val 0**, избранный train single-class `y` (610/610, y-rate 1.0) →
  мета необучаема/неоцениваема (`_degenerate_report`, `meta_portfolio_v1.py:283-285`); base 0.3400;
  **ВЕРДИКТ: FAIL** (контрактный запрет на паузу; гейт `controls.pass = false`). M3: `n=0 < 100` — FAIL по
  мощности в явном виде. Capacity: dd_envelope слоты {3,4,6} s2 PASS (p5 @N30 −1.48/−1.52/−1.58 % ≥ −3 %).
  test не сожжён (0 test-строк).
  ([EXP-20261206-006](experiments/EXP-20261206-006-W6-meta-portfolio.md),
  [MDL-20261206-004](models/MDL-20261206-004-meta-portfolio-W6.md)).
- **Пакет контекста:**
  - Входы: long-лейбл `labels_v2/RUN-20261203-W02lab-1/long` (12 940, ADR-0020), F4 `.../F4/v1/f4.parquet`
    (sha `6046ecd4…`), SG `.../SG/v1/sg.parquet` (sha `6601b328…`), primary W5 arm-B
    `data/processed/w5_predictions/v1/RUN-20261206-w5canon/predictions_B.parquet` (sha `6d9e61a6…`).
  - Команды: `.\scripts\run.ps1 scripts\train_w6.py --run-id RUN-20261206-w6canon` (device=cuda, non-smoke);
    репро `... --run-id RUN-20261206-w6canon-repro ...`;
    `.\scripts\run.ps1 -m pytest tests\test_train_w6.py tests\test_meta_portfolio_v1.py -q`.
  - Бейзлайн леджера: W5 FAIL `sig-path L 1.0437, null_p 0.136, wfcv 2/6, EV −0.091R`.

## Волна 1 — воспроизведение и корректность

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A1 | Независимое воспроизведение с нуля (frozen primary+F4+SG → воронка p_raw≥q_train PIT → дегенеративный FAIL-путь → судья/гейт/capacity) | **PASS** | `.\scripts\run.ps1 .tmp\w6a1\train_w6.py --config configs\train_w6.yaml --run-id RUN-20261206-w6a1 --out .tmp\w6a1\out\reports` exit 0; 3 redirect-правки корня вывода (ROOT/LEDGER_DEFAULT/out_root), логика 0; `predictions_meta.parquet` **sha `C70A082667…C6850` = эталон**; `assert_frame_equal` exact (empty 0×11, схема та же); отчётный JSON **207 leaves, 0 числовых diffs** (13 строк = только run_id/git_sha); run.json/dd-envelope 0 числовых diffs; диагноз воронки точь-в-точь (spearman 0.8287/0.0252, q_train 0.8261, val_p_max 0.8122, n_sel 610/0, y_rate 1.0, single_class, `_degenerate_report` guard `meta_portfolio_v1.py:283-285`); capacity p5 @N30 **−1.4837/−1.5233/−1.5751 %** совпал; **test=0** (guard `train_w6.py:182,187-190`, val_end `train_w6.yaml:14`); репо не мутирован (ledger sha `0B40350C…` не тронут) |
| A2 | Ревью кода/логики против TRIALS-метода (дегенеративный путь `_degenerate_report` корректен и не маскирует FAIL; PIT-funnel; M1/M2/M3; no-meta/random-контроли; no-test; детерминизм) | **PASS** | 10/10 проверок PASS с `file:line`: primary frozen read-only (`train_w6.py:162-230`), q_train train-only PIT (`:441-442`; `meta_portfolio_v1.py:127-190`), meta WFCV 7/7/5/≥6 + изотоника/conformal только на OOF (`meta_portfolio_v1.py:258,272-276,492-499`, fail-fast `:286-290`; E[r|·] train-only `:447-461`), EV̂ формула и fill = judge `_selection`/`apply_limits` (`:464-471`), bridge byte-identical + `_dt_ns` (`:647-666,474-478`), M1 `7.5/N_realized`=0.9375@8 (`:583-639`; тесты `:67-99,107-123`), дегенеративный путь корректен/детектирован/байт-детерминирован (`train_w6.py:257-410,456-469`; тесты `:242-273`), no-test все пути (`train_w6.py:182-190`), no-meta абляция + capacity слоты {3,4,6} (`:527-529,772-774`, `measure_capacity 623-671`), детерминизм (seeded RNG + `deterministic_histogram`+`random_state` `sig_v1.py:172-173`). **MATERIAL 0.** LOW: L1 test-hermeticity (`test_main_smoke_no_side_effects` — rglob читал каталог) — **исправлен оркестратором** (`.is_file()`, 2 точки) → full suite **1308 passed exit 0**; L2 (`apply_group_calibration` на пустом квартиле — недостижим, robust-только) и L3 (conformal-калибровка OOF — стандартный split, без val-утечки) приняты задокументированно |

## Волна 2 — данные и статистика

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A3 | Утечки/point-in-time, coverage, отсутствие test | — | не требуется по решению владельца (2/2 до кандидата) |
| A4 | Статистика: null, множественные сравнения, fold-бутстрап | — | не требуется по решению владельца |

## Волна 3 — адверсариальная и операционная

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A5 | Стресс, дегенерация, лимиты | — | не требуется по решению владельца |
| A6 | Приёмка: PLAN §6, ледджер, EXP/MDL/TRIALS, документация | — | не требуется по решению владельца |

## Итог

- Волна 1:
  - **A1 — PASS** (репро с нуля, GPU, scratch `.tmp\w6a1`, 3 redirect-правки корня вывода, логика 0):
    `predictions_meta.parquet` sha `C70A082667…C6850` == эталон; отчёт 207 leaves, 0 числовых diffs;
    диагноз воронки (spearman 0.8287/0.0252, q_train 0.8261, n_sel 610/0, single-class) и capacity
    p5 @N30 −1.4837/−1.5233/−1.5751 % точь-в-точь; **0 test-строк**; репо не мутирован.
  - **A2 — PASS** (ревью кода/логики против TRIALS-метода, 10/10 проверок PASS с `file:line`);
    MATERIAL 0. LOW: L1 (test-hermeticity `test_main_smoke_no_side_effects`) — исправлен оркестратором
    (`rglob` → `if p.is_file()`, 2 точки), полный pytest **1308 passed exit 0**; L2/L3 — приняты
    задокументированно.
- Волны 2–3: **не требуются** (решение владельца; полная 3×2 — только для кандидата и merge в `main`).
- Измеренный вердикт волны: **FAIL (degenerate funnel)** — мета-слой неоцениваем (0 val-строк), что
  подтверждает стену в информации фич (серия W2/W3/W4/W5/W6). Блокирующих замечаний нет.
- **Итог: verification 2/2 PASS (A1 + A2); блокирующих замечаний нет — честный отрицательный результат
  волны W6.**
