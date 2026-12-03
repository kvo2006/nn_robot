# EXP-20261203-004 — Фаза P7: D3 cross-asset attention на F3/v1 — честный NO_GO (значимо хуже D2)

- **Статус:** done — **NO_GO по стоп-правилу плана** (precision@10 сделок/мес ≪ 0.70) и,
  более того, **значимо хуже D2 (TCN)** по ранжированию; ≈ деревьев D1. Кросс-секция
  сигнала не дала; слабое положительное в проекте — только глубокий sequential-контекст.
- **Автор/исполнитель:** opencode (GPU-прогон + анализ); код — субагент D3-prep (ses_dc6a19cc…)
- **Дата:** 2026-12-03 · **Git SHA (код):** `6b0c0f5` (D3 harness)
- **Данные:** feature store **F3/v1** (`24c5b9cb84d5…7da6`, 23 890 × 155, 135 фич;
  split 15 799/3 827/3 898); frozen labels ADR-0015; комиссия от ГО (ADR-0018)
- **GPU:** RTX 5060 Ti 16 ГБ, bf16 AMP, **run_time 686.6 с**, params **621 325 (<3M)**,
  WFCV **used_folds 7/7** (5 сидов), seeds [7, 11, 15, 19, 23]
- **Архитектура:** cross-asset attention: панель [n, W·16 семейств, C] (day-major),
  **W=8** решающих дней, токены = семьи дня; **causal-маска по времени**
  (`day_offset(k) ≤ day_offset(q)`; кросс-секция внутри дня без ограничений);
  d_model 128, **4 heads, 3 layers**, dim_feedforward 512, dropout 0.15; эмбеддинги
  family/cluster/days-to-expiry (days_to_expiry ≤ D-1, M4-guard как канал входа=эмбеддинг);
  **math attention** (без nn.MultiheadAttention — детерминизм); 52 канала-фичи.
  Мульти-таск головы — те же, что D2 (y BCE/r Huber/barrier CE-3/hazard 8 bins).
  **Калибровка Platt по умолчанию** (D2-урок: isotonic давал 14 уникальных → здесь на
  val **1 368 уникальных p_calibrated**, дегенерация снята).
- **Метрика-судья:** [eval_harness.py](../../scripts/eval_harness.py) (T3): rank внутри дня →
  cost-фильтр c_R≤0.10 → лимиты (≤1 кластер/≤3 поз./H=7) → k=round(0.025·N_val)=96 →
  precision@k / Wilson LB / EV_net / AUC-PR; контроли always_long / random@96 (5 сидов)
- **План:** [PLAN-20261202 §5 D3, §7 P7](../research/PLAN-20261202-max-extraction.md)
- **Артефакт:** `data/processed/models_v3/E3attn/v1/RUN-20261203-P7D3/predictions.parquet`
  sha `5483e88bb682…` (gitignored); отчёты `reports/train_d3-RUN-20261203-P7D3.*`,
  `reports/eval-RUN-20261203-P7D3-attn-val-*`

## 1. Гипотеза (до запуска)

Кросс-секционный контекст (16 семейств дня D через causal-маску по времени) поверх
тех же фич F3 даст ранжирующий сигнал ≥ D2 TCN (0.1447) и > деревьев D1 (0.1243):
ΔAUC-PR > 0 vs D2 на судье T3 (val), WFCV ≥ 6 фолдов.

## 2. Метод

- Панель: последние W=8 решающих дней на контракт, позиция (день, семья); отсутствующие
  семьи дня — маска (no-lookahead); эмбеддинги family(16)/cluster(4)/days-to-expiry(32 бина).
- Causal: день D не видит D'>D; внутри дня attention по всем 16 семьям (cross-sectional).
- Обучение: AdamW lr 1e-3, wd 1e-5, batch 256, max 30 эпох, early-stop на последних
  15 % дней train; seed + deterministic torch + фиксированный порядок батчей; bf16 AMP.
- 5 сидов → mean p + `p_std` (p_std_mean 1e-05 — сиды почти идентичны, ensemble ≈ 1).
- Purged WFCV по train-дням: folds=7, purge=7 (=H), embargo=5, min_train_fraction 0.10,
  require_used_folds=6 → **7/7**.
- Калибровка **Platt** (OOF train), порог на val (max_selectivity 0.025, c_R≤0.10,
  cost_ok на финале); test — только power-check (не прочитан).

## 3. Результаты (val, судья T3, k=96)

| Метрика | D3 attention | D2 TCN | D1 xgb (135) | baseline E1 | random@96 |
|---|---|---|---|---|---|
| precision@96 | 0.0938 (9/96) | 0.1458 | 0.1458* | 0.1064 | 0.1188±0.014 |
| Wilson LB 95% | 0.0501 | 0.0889 | 0.0889* | — | — |
| AUC-PR (p_raw) | 0.1162 | **0.1447** | 0.1243 | 0.1288 | — |
| AUC-PR (cost-ok) | 0.1110 | 0.1384 | — | — | — |
| EV_net | +0.012R | +0.143R | +0.116R | +0.185R | — |
| WFCV PR-AUC | 0.1259±0.0322 | 0.1400±0.0364 | 0.1312±0.030 | 0.1344±0.038 | — |
| ROC-AUC val | 0.5544 | 0.6227 | 0.5600 | — | — |
| always_long | 0.1035 | 0.1035 | 0.1035 | 0.1035 | — |

*хgb @96 совпал с TCN случайно; сравнение ранжирования — строго по AUC-PR/бутстрапу.

**Paired-bootstrap (2 000 семплов, val 3 827, выровнено по contract_id/day):**
- **D3 − D2 = −0.0289 ± 0.0074, 95 % CI [−0.0434, −0.0149], 0.0 % бутстрапов > 0 →**
  **D3 значимо ХУЖЕ D2 по ранжированию.**
- D3 − D1 = −0.0084 ± 0.0074, 95 % CI [−0.0230, +0.0060] (включает 0) → D3 ≈ деревья.
- D2 − D1 = +0.0205 ± 0.0076, CI [0.0062, 0.0355], 99.8 % > 0 — **повторно подтверждено**
  (консистентно с независимым аудитом VER-20261203-002).

## 4. Вывод по шуму/сигналу и по гейту

- **NO_GO по стоп-правилу:** precision@10 сделок/мес ≈ 0.094 ≪ 0.70; Wilson LB 0.050 ≪
  0.60 → 0.70-hit при ≤10/мес недостижима; test не читается/не сжигается.
- **Кросс-секционный контекст сигнала не дал:** D3 значимо хуже D2 (CI исключает 0,
  0 % > 0); Δ vs D1 незначима. Источник слабого положительного в проекте — **временнáя
  глубина sequential-контекста** (окно 90 дней у D2), а не кросс-секция дня.
  Дизайн-фактор: D3 использует W=8 дней панели против 90-дневного окна D2 — меньше
  временнóго контекста при добавлении кросс-секционного; при таком компромиссе
  кросс-секция не окупается.
- **P7-уроки для P8/D4 и дальше:** (a) дегенерация калибровки НЕ исправлена на
  уровне выхода (p_raw по-прежнему ∈ [0.99991, 1.0], p_std 1e-05) — Platt лишь дал
  больше уникальных значений, не изменив ранжирующий хвост; (b) направление на более
  широкие последовательности (не кросс-секцию) и ансамбль D4 (stacking
  [tree, tcn, attn, carry, trend, regime]) — D4/D5; (c) «signature» TCN-сигнала
  (D2>D1, стабильно воспроизводится бутстрапом) — единственный повод продолжать.

## 5. Test

**Не прочитан, не сожжён.** test — только power-check в `train_d3`-отчёте.
Размораживание — только по решению P10 после P9.

## 6. Проверка

- [x] Полный pytest **760 passed exit 0** (19 новых attention + 741 база, без регрессий).
- [x] CPU-smoke байт-идентичен (predictions sha `F70E4BD7A20A…C239BC685`, независимо
      воспроизведён координатором).
- [x] GPU-прогон `RUN-20261203-P7D3` (686.6 с, used_folds 7/7, params 621 325),
      **репро-прогон `RUN-P7D3-REPRO` байт-идентичен** (predictions sha `5483E88B…` MATCH).
- [x] Судья T3 val прогонён (reports/eval-RUN-20261203-P7D3-attn-val-val.{json,md}).
- [x] Paired-bootstrap D3 vs D2/D1 (2 000 семплов) + cost-ok срез + ROC/Spearman.
- [x] Аудит утечек PIT D3 — независимый субагент (read-only, реальный F3):
      **23/23 PASS, утечек не найдено** (панель ≤ D, causal-маска, days_to_expiry
      ≤ D-1, WFCV purge/embargo, веса полной длины с P6-FIX, каналы без будущего,
      survivorship 0; 2 INFO: OOV-fallback не срабатывал на реальных данных, веса
      фолдов наследуют F3 au/cls_w как D2).
- [x] Волны A1–A6 — финальный полный 3×2 на P9 (часть evidence накоплена здесь).

## 7. Решение

**NO_GO зафиксирован честно** (гейт недостижим, D3 значимо хуже D2), **артефакт сохранён
как baseline D3** для stacking D4. Не-утечки подтверждены (23/23 PASS, INFO: OOV-fallback
0 срабатываний; веса наследуют F3). План: **продолжить по §7 → P8 (D4 ансамбль +
conformal)**: stacking [p_tree, p_tcn, p_attn, carry_prior, trend_prior, regime],
constrained logit (неотрицательные, сумма 1), фит на purged OOF, diversity-penalty,
калибровка isotonic по кластерам (ECE ≤ 0.05). Направление сильного прироста — не
кросс-секция (закрыто P7), а глубина последовательностей + ансамбль моделей.

## 8. Воспроизведение

```powershell
.\scripts\run.ps1 scripts\train_d3.py --run-id RUN-20261203-P7D3 --config configs\train_d3.yaml
.\scripts\run.ps1 scripts\eval_harness.py --pred data\processed\models_v3\E3attn\v1\RUN-20261203-P7D3\predictions.parquet --segment val
.\scripts\run.ps1 .tmp\analyze_d3.py
.\scripts\run.ps1 -m pytest -q tests\test_attention_v3.py
```
