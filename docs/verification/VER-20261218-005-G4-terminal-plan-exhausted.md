# VER-20261218-005 — G4/терминал «план исчерпан» (GOAL-3 ревизия 2, часовая частота)

- **Артефакт:** компилятор терминала `src/nn_robot/signal/hg_goal3_final.py` (новый), раннер
  `scripts/diag/hg_goal3_final_20261218.py`, тесты `tests/test_hg_goal3_final.py` (10), отчёт
  `reports/hg-goal3-final-20261218.{json,md}` (payload `48a1421f…`, канон == RERUN == RERUN),
  EXP-20261218-005-G4-terminal-plan-exhausted.md
- **Git SHA:** ветка `wip/lp-net`; база — frozen каноны G0/G1/G2 (`010fa78f…`/`095f1a83…`/`f6b095d1…`);
  HEAD — терминальный коммит; тег `hg-goal3-final` (после VER).
- **Автор (не проверяет):** opencode
- **Оркестратор:** opencode
- **Критерии приёмки:** `docs/experiments/TRIALS.md` T-20261218-59 (пре-рег: G4 триггерный —
  ≥60 complete forward-сессий `data/raw/forward/*/manifest.json status == complete` → экран D_*; ожидание
  `data/raw/forward/` отсутствует ⇒ 0 < 60 ⇒ **G4 FAIL → D10 «план исчерпан»**; артефакт
  `reports/hg-goal3-final-20261218.{json,md}`, канон==RERUN==RERUN), `docs/research/PLAN-20261218p-goal3.md`
  (§3.4 G4, §4 D10, §5 «не изобретать волн/порогов»); reduced-scope 2/2 (решение владельца 2026-12-06).
- **Пакет контекста (для A1/A2):** `src/nn_robot/signal/hg_goal3_final.py` (load_canon payload-верификация
  fail-fast, check_forward ADR-0022, compile_terminal — сбор frozen G0/G1/G2 чисел: IC-реестр
  IC_bar=0.4145/IC_req(3.0)=1.2436/MDE₈₀=0.015; лучший OOF IC из 24 G1-скринов; лучшая книга из G1+G2;
  statuses волн; чтение §4 D10), `scripts/diag/hg_goal3_final_20261218.py`, `tests/test_hg_goal3_final.py`
  (10; payload-детерминизм ×2, fail-fast на дрейф payload). Вход: frozen каноны
  `reports/hg-g{0,1,2}-20261218.json`; forward-каталог `data/raw/forward/` (ожидается отсутствие). Команды:
  `.\scripts\run.ps1 scripts\diag\hg_goal3_final_20261218.py` (канон+RERUN, payload==`48a1421f…`),
  `.\scripts\run.ps1 -m pytest tests\test_hg_goal3_final.py -q` (10 passed), полный pytest
  (2127 passed/1 skip), `test_docs_budget.py` (7 passed). **Ожидаемые числа:** IC_bar=0.4145, лучший OOF IC
  +0.0114 (G1 S_ALL|gbdt_rank|H8, meets_ic_bar=False, разрыв 0.4031), лучшая книга +0.859/−8.64 (G1
  S_H1|ridge_rank|H8, rejected: FDR q=0.480 ∧ IC 0.0009 — артефакт МС), база comp +0.074/−16.17 (cost 0.25,
  пусто 46.3 %, 9.86 сд/мес), реверс +0.219/−15.76, анкор дневной +0.584/−6.36 (anchor_ok=True), G2
  any_scenario_pass=False/FDR 0/4/OOF IC None (спарс), forward complete=0 < 60 → g4_pass=False → ветка
  **D10 → «план исчерпан» (терминал)**, G3/G5 not invoked, n_test=0/test_burned=False/lookahead_ok по всем
  канонам, живая торговля запрещена (G7/G8), владельцу вопросов не задавалось. Терминал ожидаем, НЕ
  подгонять к PASS, новые волны/пороги не изобретать.

## Волна 1 — воспроизведение и корректность (reduced 2/2)

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A1 | Независимое воспроизведение с нуля | (заполняется — A1 работает) | |
| A2 | Ревью кода/логики против спецификации | (заполняется — A2 работает) | |

## Волны 2–3

Полный 3×2 — только при кандидате и перед merge в `main` (решение владельца 2026-12-06); для G4/терминала
(research, numerical gate, FAIL/terminus) — reduced 2/2.

## Итог

- 2/2 PASS:
- Блокирующие замечания:
- Вердикт: **G4 ЗАКРЫТ — FAIL по триггеру** (0 forward-сессий < 60; экран D_* недостижим) → **D10**.
- Решение оркестратора: → **«план исчерпан» — терминальное состояние GOAL-3 ревизии 2** (запись IC_req/
  лучший OOF IC/лучшая книга в STATE/journal + `reports/hg-goal3-final-20261218.{json,md}`; `test` не сжигался;
  живая торговля запрещена; следующий план — снаружи).
- Подпись/дата: opencode, 2026-12-19
