# NOTE-20261203 — Цикл goal-recovery: геометрия достижима, edge не найден. Честный NO_GO по stop-rule 4, test не запускается

- **Дата:** 2026-12-04 · **Ветка:** `wip/goal-recovery` · **Git SHA (закрытие):** `e090257`
  (+ VER эвиденс `logs/verification/VER-20261203-004/`, отчёты `reports/recheck-geometry-*-VER004-A{1,6}.*`)
- **План:** [PLAN-20261203-goal-recovery.md](PLAN-20261203-goal-recovery.md) §3/§5 stop-rule 4:
  после W2 `hit < 0.70` на val при стабильном trigger ⇒ **NO_GO, test не запускать**,
  продолжать W3-сбор; повторный цикл — только на новых данных.
- **Связано:** [VER-20261203-004](../verification/VER-20261203-004-geometry-refreeze.md) (W0 3×2, **6/6 PASS**),
  [VER-20261204-001](../verification/VER-20261204-001-W2-W4.md) (W2/W4 3×2, **6/6 PASS**),
  [VER-20261204-002](../verification/VER-20261204-002-W0.4-acceptance.md) (W0.4 3×2, **6/6 PASS**),
  [EXP-20261203-009](../experiments/EXP-20261203-009-W2-TCN-F4-NO-GO.md) (W2 NO_GO),
  [TRIALS.md](../experiments/TRIALS.md) (T-20261203-01..13),
  [STATE.md](../STATE.md) (§18–18д, §4 медимы).

## 1. Что было сделано в цикле (итог)

| Фаза | Артефакт | Результат | Приёмка |
|---|---|---|---|
| W0.1 судья v2 | `eval_harness.py` `--protocol threshold`, EV на `c_R_cash`, per-seed, rate по дням | forced_k воспроизводит P9 (0.1458/0.1243) | EXP-20261203-005 |
| W0.2 метки 1.0/1.65/H30 | `configs/labels_v2.yaml` + `RUN-20261203-W02lab-1/long` (12 940) | база 0.3756 (recheck-протокол 0.3791, Δ0.0038) | EXP-20261203-005 |
| W0.3 карта достижимости | `reachability.py` long+short, 22+22 ячейки | max base family_PT 0.4247 / family_LK 0.4395, max-cell null NS | EXP-20261203-006 |
| W0.4 единый контракт приёмки | `label_geometry_acceptance.yaml` + reconcile 66 точек | 1.0/1.65/H30 PASS@adr0020; legacy 66/66 | VER-20261204-002 6/6 PASS |
| **W0 — полный 3×2** | VER-20261203-004 | **6/6 PASS** (репро/код/утечки/статистика/red team/приёмка) | ЗАКРЫТ 2026-12-04 |
| W1 блоки S/K/B/V | `features_v4.{S,K,B,V}` (52 фичи) | S/K/V REJECTED; B PASS@long **но мёртвая нить** (EUR/RUB оборван 2024-06-11) | EXP-20261203-007 |
| W1′ short + F4 | `data/processed/features_v4/F4/v1` (25 880 × 168, 160 фич, side 0/1) | база short 0.360 ≥0.33 — пул расширен | EXP-20261203-008 |
| W2 модель (TCN + meta + conformal) | `models_v4/W2tcn/v1/RUN-20261204-W2tcn1` | **NO_GO** (ниже) | EXP-20261203-009, VER-20261204-001 6/6 PASS |
| W3 forward-сбор (ADR-0022) | `collect_orderbook.py` + automation `aut_2402af8b…` (18:44 MSK, будни) | старт 2026-12-04; ~130 дн до пригодности | runbook |
| W4 PBO/deflected harness | `selection_bias.py` + `pbo_harness.py` (28 тестов) | golden P9-B воспроизведён (PBO 0.057, SR* 0.185) | EXP-20261203-010 |

## 2. W2 — кандидата нет (NO_GO, числа)

TCN на F4, судья v2, val, `--protocol threshold`, p_raw:

| метрика | значение | контроль |
|---|---|---|
| prec@k (k=27) | **0.296** (LB 0.159) | base_cost_ok 0.366; random 0.385±0.081 |
| EV_net | **−0.291R** (c_R) | <0 ⇒ кандидат не отобран |
| AUC-PR val | 0.3718 | ≈ base (0.367) |
| WFCV PR-AUC | 0.3667±0.0331 | ≈ base-rate |
| rate | **2.88/мес** (запрошено 93 → вошло 27, кластер-фриз режет 71 %) | гейт 7.5–10/мес НЕ достигнут |
| p_std (5 сидов) | 2e-5 (дегенеративная калибровка) | — |

Вывод: **0.70-hit @ ≤10 сделок/мес недостижим** на текущем F4 (160 фич G/C/S/K/B/V+X/R/E+side).
test прочитан только как report-only power-check, **не сожжён** (TRIALS.md:23, VER-20261204-001).

## 3. Почему «геометрия не помогла» (измерено, не предположено)

ADR-0020 перевёл базу 0.109 → 0.379 (требуемый lift 6.31x → 1.85x) — это арифметика, а не сигнал.
Разрыв «геометрия ≠ edge» подтверждён всеми измерителями цикла:

- устойчивый lift на старых протоколах: 1.34x (P9), хвост 1.81x;
- W0.3 max-cell lift: **1.18x** (family_PT long, family_LK short) — в шуме (max-cell null NS);
- W1: 0 блоков с робастным lift ≥1.20 (B-единственный на вымершем инструменте, dead wire);
- W2: prec@27 0.296 < base 0.366 ⇒ **lift ≈ 0.81x** (ранжирование хуже случайного на val).

**Второй измеренный блокер (A5 VER-20261203-004, MED-A5-1): скорость.** Даже при идеальном
ранжировании реальный исполняемый rate ≈ 2.88/мес (кластер-фриз + ≤3 позиции) → 13.3 мес дают
n≈38 ≪ 100 для test и LB≈0.552 < 0.60. Throughput по пулу 10.9/мес ≠ исполняемый rate.

Плюс MED-A5-2 (плата 390 ₽/мес = −0.47 %/кв → нетто ≈9.2 %; движковый stress ×2 меняет выбор)
и MED-A5-3 (iid-Wilson LB 0.6041 хрупок; n_eff≈67 → LB≈0.578). Все MED — в STATE §4.

## 4. Вклад в следующий цикл (что проверено 6 агентами, что не менять)

- **Не менять:** цель, сплит 70/15/15, риск 0.4 %, тест (не сожжён), frozen метки/F3/F4,
  частота ≤10/мес, гейт 0.70.
- **Приняты:** ADR-0020 (геометрия), ADR-0021 (short+кросс-секция), ADR-0022 (forward-сбор),
  ADR-0017 amend (судья threshold, EV на `c_R_cash`, lift-гейт ≥1.20 в ячейке),
  ADR-0019 вариант 3 (A3 ликвидность ablative, не в F3). — всё VE или допущено к merge.
- **Единственный не дозакачиваемый источник — W3 forward (ADR-0022):** сбор запущен
  (automation), ~130 торговых дн до пригодности; блок `D_*` (spread, depth imbalance, OFI,
  VPIN-прокси) — следующий шаг после сбора. Повторный research-цикл — **только на новых данных**
  (stop-rule 4).
- **Медимы-фиксы на будущее (STATE §4 «Медиум VER-20261203-004»):** (1) roll-переэксклюзия для
  пересчитываемого H в `scan_combo` (Δ0.004, не lookahead); (2) N2-скорость как гейт W2-приёмки
  (rate ≥7.5/мес, ≥8 кластеров); (3) плата 390 ₽/мес + stress-пересчёт базы в критерий;
  (4) кластер-робастный CI (n_eff/block-bootstrap) для Wilson LB ≥0.60.

## 5. Команды воспроизведения

```powershell
# W0-пере-вывод геометрии (evidence VER-20261203-004)
.\scripts\run.ps1 scripts\recheck_geometry.py --grid quick --run-id RECHECK-QUICK-VER004-A1
.\scripts\run.ps1 scripts\recheck_geometry.py --grid final --run-id RECHECK-FINAL-VER004-A1 --acceptance-rule adr0020
.\scripts\run.ps1 scripts\recheck_geometry.py --grid corridor --run-id RECHECK-CORRIDOR-VER004-A1 --acceptance-rule adr0020
.\scripts\run.ps1 scripts\recheck_geometry.py --reconcile
# W2 (EXP-20261203-009)
.\scripts\run.ps1 scripts\train_d4.py --config configs/train_d4_f4.yaml --run-id RUN-20261204-W2tcn1
.\scripts\run.ps1 scripts\eval_harness.py --pred data/processed/models_v4/W2tcn/v1/RUN-20261204-W2tcn1/predictions.parquet --segment val --protocol threshold
.\scripts\run.ps1 -m pytest -q   # 935 passed (W0), 922 (W2/W4)
```

## 6. Вердикт

**NO_GO честный**: цикл goal-recovery выполнил W0.1–W4, все три materials 3×2 PASS (6/6 каждая),
но W2 не дал кандидата с `hit ≥ 0.70` на val при стабильном trigger → **test не запускается и не
сожжён**; живая торговля запрещена (G7/G8 нет). Продолжается W3-сбор forward-данных (не
дозакачиваемый источник); следующий research-цикл — только на новых данных (ADR-0022, ≈130 дней).
