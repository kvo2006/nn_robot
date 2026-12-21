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
| [PLAN-20261217n](PLAN-20261217n-portfolio-hourglass.md) · [PROMPT-short](PROMPT-20261217n-short.md) · **[простыми словами](PLAIN-20261217n-portfolio.md)** | **HOURGLASS-PORTFOLIO (ревизия 3, ADR-0038 + ADR-0039 + ADR-0040):** часовое управление качественным портфелем; пустой портфель разрешён; SL/TP пересматриваются (trailing); cost-aware реструктуризация (экономический порог вместо жёстких капов текучести); чекпоинт −3 % → defensive с выходом по состоянию рынка (без календарного кэша); числа: EW40 +0.515/maxDD −51 %, композит +1.693/−26.5 %, +risk-off +1.367/p5 −4.43/maxDD −16.5 %/empty 22 %; гейты mean ≥3 %/мес, maxDD ≥−10 % | CLOSED (superseded PLAN-20261218p → PLAN-20261219s) |
| [PLAN-20261218p](PLAN-20261218p-goal3.md) · [PROMPT-short](PROMPT-20261218p-short.md) | **GOAL-3 (ревизия 2, часовая частота, ADR-0041):** волны G0–G5; терминал §4 D10 (2026-12-19): NN не обучалась, порог 0.4145 недостижим по построению | CLOSED |
| [PLAN-20261219s](PLAN-20261219s-data-first-gpu-nn.md) · [PROMPT-short](PROMPT-20261219s-short.md) | **DATA-FIRST → GPU-NN (ADR-0042):** D0 диагностика данных → D1 гипотезы → D2 признаки/таргеты → D3 модели на GPU (обязательно, лестница L1–L5) → D4 кандидат → D5 freeze + один `test`; единственный числовой порог — T-20261217-54; запрет производных порогов и терминала «план исчерпан» | CLOSED (D0–D4; D5 не запускался, ADR-0044) |
| [PLAN-20261220t](PLAN-20261220t-hourly-harvester.md) · [PROMPT-short](PROMPT-20261220t-short.md) | **HARVESTER-1H (ADR-0045):** часовой кросс-секционный long/short отбор крупных движений; judge v2 (horizon-exit: SL 2 %/ATR, TP=2×SL, time-exit H, guards), датасет `df-h1` (1m-микроструктура + кросс-актив), decision-focused обучение (signed top-k, listwise/soft-top-k/SPO+), TCN/Transformer/MoE/pretraining, ансамбль; H0–H5; единственный числовой порог — T-20261217-54; основание `reports/hh-p0-20261220.md` | CLOSED (H0–H2; H3 — решение владельца) |
| [PLAN-20261221u](PLAN-20261221u-bigmove-1h.md) · [PROMPT-short](PROMPT-20261221u-short.md) | **BIGMOVE-1H (ADR-0047, предложено):** ловля крупных часовых движений ансамблем sequence-моделей — геометрия «даём прибыли расти» H24/c48/SL2/TP4 (n1 17.4 → 41.4 бп EVg, положителен все 7 лет), кросс-секционный Transformer (MASTER-стиль) + multi-resolution 1m-энкодер + GBDT-контроль, decision-focused EV-loss + CVaR + event-веса, корректная метрика `nw_free`; волны B0–B6; порог T-20261217-54; основание `reports/bm-p0-20261221.md` | ACTIVE |

Связанные: [../decisions/](../decisions/), [../experiments/](../experiments/),
[../STATE.md](../STATE.md).
