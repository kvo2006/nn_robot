# VER-20261128-001 — bootstrap: план, правила, конфиги, скрипты

- **Артефакт:** документация + каркас Phase 0
- **Git SHA:** нет коммита (worktree untracked)
- **Автор (не проверяет):** opencode (оркестратор)
- **Статус:** `PENDING` — 6 независимых субагентов ещё не запускались
- **Ревизия:** после аудита и настройки окружения 2026-11-28 (Wilson gate 0.60, expectancy 0.75R, fit train+val, 18:55, sandbox/2019, REST+CA, read-only token)
- **Критерии:** соответствие требованиям пользователя; split 70/15/15; val/test <= 15%; 3×2; хранение внутри проекта; GPU-only; немедленный запуск после test

## Scope

- `docs/PROJECT_PLAN.md`, `docs/RULES.md`, `AGENTS.md`, `opencode.jsonc`, `README.md`, `docs/STATE.md`
- `configs/*.yaml`
- `scripts/run.ps1`, `scripts/bootstrap.ps1`, `scripts/check_env.py`
- `tests/test_validation_split.py`

## Уже собранные доказательства (не заменяют 6 проверок)

| Проверка | Результат | Где |
|---|---|---|
| pytest | 5 passed | `logs/env/pytest_last2.txt` |
| env doctor (strict) | exit 0; python/temp/packages/split/GPU/TLS OK; gRPC SKIP (optional) | `logs/env/20261128T114805Z/env_report.md` |
| GPU | RTX 5060 Ti, bf16, ~48 TFLOPS | `env_report.json` |
| split | 0.70/0.15/0.15, все assert true | `env_report.json` |
| YAML | 7/7 parse OK | `logs/env/yaml_last.txt` |
| Markdown | 34 проектных файла, 0 битых ссылок | `logs/env/final_scan8.txt` |
| Маркеры незавершённых секций | 0 | `logs/env/final_scan8.txt` |
| PowerShell | `run.ps1`, `bootstrap.ps1` syntax OK | `logs/env/ps_syntax4.txt` |
| REST T-Invest | verify=True OK, read-only account | `logs/env/verified_probe.txt` |
| Локальный venv | `.venv`, CUDA-PyTorch 2.14 | `logs/env/env_final_green.txt` |

## Волна 1 — воспроизведение и корректность

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A1 | Независимо повторить pytest/check_env/YAML/ссылки с нуля | PENDING | — |
| A2 | Ревью плана/правил/скриптов против требований | PENDING | — |

## Волна 2 — данные и статистика

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A3 | Проверить сплит, purge/embargo, отсутствие random split, test-once | PENDING | — |
| A4 | Проверить экономику 9%/-3%/70%, Wilson LB, R:R, sizing | PENDING | — |

## Волна 3 — адверсариальная и операционная

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A5 | Red team: гэпы, комиссии, лимиты API, sandbox без стопов, малый счёт | PENDING | — |
| A6 | Приёмка: README/STATE/runbook/rollback, хранение внутри проекта, GPU | PENDING | — |

## Итог

- Все 6 PASS: **нет (PENDING)**
- Блокирует merge/релиз/live: **да, до 6 PASS**
- Следующее действие: запустить A1–A6 по узким пакетам, сложить вердикты и доказательства в этот каталог, обновить статус.
