# VER-20261206-006 — W0: декомпозиция решения (reduced-scope 2/2, PASS)

- **Артефакт:** `scripts/decomp_diag.py` + `tests/test_decomp_diag.py` (**18 тестов**); прогон ×2
  `DECOMP-W0`/`DECOMP-W0-REPRO` (json SHA `4004fa575cac…` байт-идентичен); отчёты
  `reports/decomp-DECOMP-W0.{json,md}`; леджедр +2 строки (chop-coin ceiling, RN q_travel);
  EXP-20261206-007; TRIALS T-20261206-07 → выполнено (PASS); STATE §5а.
- **Git SHA:** commit волны W0 `34eae99` (ветка `wip/decomposition`, тег `decomp-W0-done`).
  Тег поставлен **до** запуска слепых проверок — осознанное отклонение (тот же прецедент, что W6);
  задокументировано в `docs/journal/2026-12-06.md`.
- **Автор (не проверяет):** оркестратор (opencode).
- **Критерии приёмки:** TRIALS T-20261206-07 — якоря (`T/either/chop/none/U/both`, supply `adm_30`) 0 mismatch
  ×2; H-таблица 6 H × 8×12 × 2 стороны; потолки (side 2.00×; chop-coin EV +0.2845R); `q_travel/q_dir`-тест;
  `dd_envelope --slots 3,4,6,8`; рабочий H по правилу §0.6 (H=45, `T := either`); полный pytest **1326 passed exit 0**.
- **Волна 1 — A1 (Reproducer): PASS**
  - Независимый репро с нуля (`.tmp/a1_w0_repro.py`): `pool.parquet` (sha `c27a2f9e…`) → пары/состояния →
    H-таблица → потолки → q-тесты → dd-панель 4 слотов.
  - **10 групп якорей совпали до полной точности float**; `decomp-DECOMP-W0.json` sha
    `4004fa575cac…` байт-идентичен; worktree чист; test (day > 2025-09-26) не читался.
- **Волна 1 — A2 (Code-review): PASS**
  - 18 тестов + полный pytest 1326 passed; хэши входов совпали; математика самосогласована
    (EV(p*(N)) = 7.5/N точно, p* точно, DD-панель консистентна); утечек PIT 0.
  - **M1** (не блокирует): закрепить `T := either` в формулировке правила H §0.6 (H=45 = argmax either) —
    исправлено правкой TRIALS/плана в коммите W0.5. **L1** (не-материальное): повторная нормализация
    `within_day_null_p`.
- **Итог: 2/2 PASS.** Reduced-scope 2/2 по решению владельца 2026-12-06 для research-волн до первого
  кандидата; полная 3×2 — только при кандидате и перед merge в `main`. Код/данные W0 не менялись после
  вердиктов; правки — только docs (M1).
