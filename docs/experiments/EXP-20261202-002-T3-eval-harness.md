# EXP-20261202-002 — Пакет T3: метрика-судья `eval_harness.py` (PLAN-20261202 §6 E1)

- **Статус:** passed (приёмка T3 3/3; это tooling-пакет, не гипотеза)
- **Автор/оркестратор:** opencode (kvo2006)
- **Дата:** 2026-12-02
- **Git SHA:** `209a008` (ветка `wip/t0-predictions`; T3-коммит следует сразу после)
- **Конфиг:** DEFAULT-`eval_harness` (selectivity 0.025, c_R≤0.10, H=7, ≤3 поз., ≤1 кластер, score=`p_raw`)
- **Данные (вход):** T0 `predictions.parquet` xgb `data/processed/models_v2/E1/v1b/xgb/RUN-20261202-135500-t0pred/predictions.parquet` (sha256 `510588b2…`)
- **Сплит отчёта:** val 3 765 (отбор) / test 3 898 (только power-check)
- **GPU:** не требуется (чистый pandas-судья)
- **Связанные ADR:** ADR-0016 (E1/F2 протокол), ADR-0018 (база комиссии = ГО), ADR-0014 (план V2)
- **Связанные документы:** [PLAN-20261202 §6 E1](../research/PLAN-20261202-max-extraction.md#L167) и §8 T3 (L271),
  [EXP-20261202-001](../experiments/EXP-20261202-001-T0-predictions.md) (вход),

## 1. Проблема и цель (до запуска)

У E1-цикла не было единого измерителя: `precision` считалась train_gbdt'ом по
пороговой селекции (все 3 765 val проходят порог → precision = base rate), а
WFCV PR-AUC — по OOF raw-пробаблам. План §6 E1 требует одной жёсткой дефиниции:
**ранг внутри дня → cost-фильтр → лимиты → k → precision@k/Wilson/EV_net/AUC-PR + контроли**.
Цель T3 — реализовать этот судью детерминированно и воспроизводимо, чтобы блоки
фич (T2, B1–B5) и модели (D1–D4) сравнивались по одной метрике.

**Критерии приёмки (из плана, зафиксированы до запуска):** на E1-предсказаниях
судья выдаёт `precision@94 ≈ 0.10` и `AUC-PR ≈ 0.13` (совпадает с отчётом E1 ±0.01);
`random@k` даёт σ из 5 сидов; повторный прогон байт-идентичен. test — только в
режиме отчёта (power-check), без отбора.

## 2. Метод

- `scripts/eval_harness.py` (новый, чистый core для тестов):
  - `validate_predictions` — контракт `PREDICTIONS_SCHEMA_V2` (типы, p∈[0,1], NaN-guard, сортировка).
  - `rank_within_day` — ранг по `score` внутри дня (1 = лучший; ти-брейк `contract_id`).
  - `apply_limits` — последовательный walk (day, −score, contract_id): cost-фильтр
    `c_R ≤ 0.10` **до** подсчёта (и defense-in-depth внутри walk), `≤1 позиция на
    кластер`, `≤3 одновременно`, удержание H=7 торговых дней; помечает `entered`
    и `enter_rank` (диагностика).
  - `judge_metrics` — конвейер §6 E1: `k = round(0.025·N_segment)` (val → 94);
    отбор = **топ-k по рангу внутри дня** среди вошедших (feasible) сделок
    (D5 «топ-k в день»); метрики `precision@k` (=hit rate), Wilson LB 95 %
    (`backtest.metrics.wilson_lower_bound`), `EV_net` = mean(`r_multiple − c_R`)
    по отбору, `AUC-PR` (raw) + диагностика `AUC-PR calibrated`; кривая
    `10/мес (k)`, `20/мес`, `40/мес`; контроли `always_long` (base rate на
    cost-ok), `random@k` (5 сидов 11/17/23/29/31 → mean±σ), baseline `E1 xgb` —
    сама модель (= precision@k).
  - CLI: `--pred/--segment(val|test)/--run-id/--out/--score(п_raw)/--yaml`,
    пишет `reports/eval-RUN-<id>-<seg>.{json,md}` (прямые файлы в корне отчётов,
    по конвенции репозитория **reports/*.{json,md} коммитятся**) с `pred_sha256`,
    `config_hash`, `n_rows_by_segment`, `git_sha`; test-отчёт помечен «report-only power-check».
- `tests/test_eval_harness.py` (14): контракт схемы/типов, ранги в день,
  cost-фильтр, лимиты (кластер+holding, max_positions), границы метрик,
  `k = round(0.025·N)`, 5 сидов, кривая, `score_col` threading, CLI smoke (json+md+config_hash).
- Прогон: `.\scripts\run.ps1 scripts\eval_harness.py --pred <...> --segment val|test --run-id RUN-...`

## 3. Результаты (validation, val 3 765, k=94)

| Метрика | E1 xgb на F2/v1b (val) |
|---|---:|
| precision@94 (= hit rate) | **0.1064** (E1-отчёт 0.1047 = base rate cost-ok; Δ=0.002) |
| Wilson LB 95 % | 0.0588 |
| EV_net (mean r_multiple − c_R, 94 сделок) | +0.1846 R |
| AUC-PR (p_raw, val) | **0.1288** (E1 WFCV 0.1344±0.038; Δ=0.006) |
| AUC-PR (p_calibrated, диагностика) | 0.1130 (4 уникальных значения — известный MED VER-011) |
| кривая 20/мес / 40/мес | 0.0984 / 0.0984 |
| always_long (base rate, cost-ok 3 582) | 0.1047 (375/3582) |
| random@k mean ± σ (5 сидов) | **0.1191 ± 0.0318** |
| cost-ok (c_R ≤ 0.10) | 3 582 / 3 765 (95.1 %) |
| k (requested / entered) | 94 / 94 (n_entered 122) |

**Чтение:** precision@k ≈ base rate ≈ random ± σ — модель не имеет операционного
сигнала (подтверждает NO_GO VER-20261201-011); судья воспроизводит это честно и
детерминированно. EV_net +0.185R положителен, но это среднее по 94 сделкам с
Y-положительными хвостами (E[r|1]=+2.0) при precision ≈ base — не «решение»;
блоки фич сравниваются по AUC-PR/EV_net (n=3765), не по precision@k (правило §6 E1).

## 4. Test (report-only power-check, не для отбора)

| Метрика | E1 xgb (test 3 898, k=97) |
|---|---:|
| precision@k | 0.1753 (17/97) — описательно; **не используется для решений** |
| Wilson LB 95 % | 0.1124 |
| EV_net | +0.1215 R |
| AUC-PR (p_raw) | 0.1145 |
| always_long | 0.0952 (362/3802) |
| random@k mean ± σ | 0.0928 ± 0.0184 |

test прочитан один раз в режиме отчёта; выбор порога/фич/моделей по нему не
производился. Одиночное наблюдение 0.175 не интерпретируется как сигнал (модель
NO_GO, n=97, множественные сравнения, RULES §9); финальный E5-запуск теста —
только после 6/6 PASS всего цикла P9.

## 5. Проверка

- [x] Волна 1/2/3 (A1–A6) — **в составе финального цикла P9** (план §7):
  tooling-пакет, как и T0. Уже покрыто эксплуатационными удостоверениями:
  - pytest `tests/test_eval_harness.py` — **14 passed exit 0**;
  - **байт-идентичный повтор**: два прогона `--run-id RUN-20261202-t3val-xgb` →
    JSON sha `EC177B58…` == `EC177B58…` (MATCH);
  - input `predictions.parquet` sha `510588b2…` (T0, не изменён); frozen F2/v1b
    не тронуты (судья только читает parquet);
  - git_sha `209a008` в json+md.
- Расхождение точности с E1-отчётом (0.1064 vs 0.1047) объяснено: отчёт считает
  precision **по пороговой селекции (все cost-ok val)**, судья — **по топ-94**;
  обе ≈ base rate, Δ=0.002 — в допуске ±0.01.

## 6. Решение

Пакет T3 **принят** (приёмка 3/3). `scripts/eval_harness.py` — единая метрика-судья
для всех следующих пакетов (T2-блок C_*, B1–B5, D1–D4, P9). Приоритеты: rank-внутри-дня
по `p_raw` (совпадает с базисом WFCV PR-AUC); `--score p_calibrated` доступен как
диагностика (4 уникальных значения у XGB — MED VER-011, не default).

## 7. Воспроизведение

```powershell
# судья на T0 xgb (val — отбор, test — только отчёт)
.\scripts\run.ps1 scripts\eval_harness.py --pred data\processed\models_v2\E1\v1b\xgb\RUN-20261202-135500-t0pred\predictions.parquet --segment val --run-id RUN-20261202-t3val-xgb
.\scripts\run.ps1 scripts\eval_harness.py --pred data\processed\models_v2\E1\v1b\xgb\RUN-20261202-135500-t0pred\predictions.parquet --segment test --run-id RUN-20261202-t3test-xgb
# тесты
.\scripts\run.ps1 -m pytest tests\test_eval_harness.py -q
```

Артефакты: `reports/eval-RUN-20261202-t3val-xgb-val.{json,md}`,
`reports/eval-RUN-20261202-t3test-xgb-test.{json,md}`.
