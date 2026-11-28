# Decisions — архитектурные решения (ADR)

| ID | Решение | Статус |
|---|---|---|
| [ADR-0001](ADR-0001-data-sources.md) | T-Invest для исполнения, ISS + T-Invest для истории, HTTP fallback для ISS | принято |
| [ADR-0002](ADR-0002-labeling.md) | Triple-barrier + meta-labeling; 70% = P(TP раньше SL) | принято |
| [ADR-0003](ADR-0003-split-and-deploy.md) | Сплит 70/15/15, test один раз, немедленный запуск артефакта | принято |
| [ADR-0004](ADR-0004-verification.md) | 3 волны × 2 субагента + экономия контекста | принято |
| [ADR-0005](ADR-0005-project-local-runtime.md) | Всё runtime/логи/кэши внутри проекта | принято |
| [ADR-0006](ADR-0006-risk-budget.md) | Риск 0,4%/сделка, R:R >= 1,7, kill-switch | принято |
| [ADR-0007](ADR-0007-tinkoff-transport-and-tls.md) | REST вместо SDK, проверенный TLS/CA, read-only/trade токены | принято |

Новое решение — по шаблону `docs/templates/adr.md`. Решения не удаляются; изменённые помечаются «заменено» со ссылкой.
