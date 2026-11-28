# Verification — доказательства проверок

Каждый материальный артефакт получает тикет `VER-YYYYMMDD-NNN-slug` по шаблону `docs/templates/verification_ticket.md`.

## Структура

```text
docs/verification/VER-20261201-001-tcn-baseline/
  ticket.md                 # 6 вердиктов + итог
  wave1-a1-reproduce.md
  wave1-a2-code-review.md
  wave2-a3-leakage.md
  wave2-a4-statistics.md
  wave3-a5-stress.md
  wave3-a6-acceptance.md
  evidence/                 # компактные JSON/CSV/PNG, не гигантские логи
```

Сырые логи — в `logs/verification/VER-.../` (gitignored), в тикете — ссылки и хэши.

## Правила

- 3 волны × 2 субагента; слепые вердикты; автор не проверяет себя.
- PASS только с доказательствами (команда, вывод, `file:line`, метрика, SHA256).
- Любое изменение артефакта аннулирует затронутые проверки; критичные изменения — все 3 волны заново.
- Провал блокирует merge/релиз/live.
