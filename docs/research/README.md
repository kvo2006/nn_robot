# NOTES — исследовательские записки

Записки фиксируют **диагноз и направления** (что проверено, что предлагается, чем это
подтверждено). Записка — не артефакт приёмки: числа в ней становятся обязательными
только после оформления `EXP-...` + verification 3×2 (RULES §2). Решения — через ADR.

| Записка | Тема | Статус |
|---|---|---|
| [NOTE-20261202](NOTE-20261202-edge-first.md) | Почему проект остановился и что делать: edge-first, экономика 70%/9%, 10 идей, план 48 ч | DRAFT (предложение) |
| [PLAN-20261202](PLAN-20261202-max-extraction.md) | Данные/фильтры, блоки фич B1–B5, мульти-таск супервизия, деревья+TCN+attention+ансамбль, пакеты задач для исполнителя | SUPERSEDED |
| [PLAN-20261215k](PLAN-20261215k-event-foundry.md) · [PROMPT-short](PROMPT-20261215k-short.md) | EVENT-FOUNDRY: панельный pretrain + M2 + каналы C1–C8; закрыт weak 2026-12-17 (E3 max SK 0.0738) | CLOSED |
| [PLAN-20261217m](PLAN-20261217m-hourglass.md) · [PROMPT-short](PROMPT-20261217m-short.md) · **[простыми словами](PLAIN-20261217m-hourglass.md)** | **HOURGLASS (ревизия 2, ADR-0037):** часовой кросс-секционный отбор крупных движений акций MOEX; цель 3 %/мес, свободный сайзинг f∈[0.25 %,2 %], широкая геометрия (p_tp 26.1 %/14.6 %, cost_R 0.048), API-свечи, EV_R=3/(f_%·n); ADR-0036 объект/структура | SUPERSEDED (rev3) |
| [PLAN-20261217n](PLAN-20261217n-portfolio-hourglass.md) · [PROMPT-short](PROMPT-20261217n-short.md) · **[простыми словами](PLAIN-20261217n-portfolio.md)** | **HOURGLASS-PORTFOLIO (ревизия 3, ADR-0038):** часовое управление качественным портфелем; пустой портфель разрешён; SL/TP пересматриваются (trailing); cost-aware реструктуризация; числа: EW40 +0.515/maxDD −51 %, композит +1.693/−26.5 %, +risk-off +1.367/p5 −4.43/maxDD −16.5 %/empty 22 %; гейты mean ≥3 %/мес, maxDD ≥−10 % | ACTIVE |

Связанные: [../decisions/](../decisions/), [../experiments/](../experiments/),
[../STATE.md](../STATE.md).
