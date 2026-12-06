# EXP-20261206-005 — W5: лог-сигнатуры пути (log-signature) как инкрементальный lift над F4 (PLAN-20261206 §5)

- **Статус:** **FAIL** (pre-reg T-20261206-05; verification 2/2: A1 репро + A2 code-review — см. VER-20261206-004)
- **Автор/оркестратор:** opencode (владелец: kvo2006)
- **Дата:** 2026-12-06
- **Git SHA:** ветка `wip/lift-program` (HEAD после коммита волны W5 — см. git log; тег `lift-W5-done`)
- **Конфиг:** `configs/train_w5.yaml` (pinned): F4 160 + SG 27 + `sg_na` = 188 фич (arm B; arm A = 160 + `sg_na`),
  XGBClassifier CUDA `deterministic_histogram` (как D1/W2), seeds null `2026120601..2026120621` (K=21),
  WFCV 7 folds / purge 7 / embargo 5 / require ≥6 used, судья: `eval_harness.py --segment val --protocol threshold
  --max-trades-per-month 10 --cost-r-max 0.10 --holding-ts-col t1_ts` (score `p_raw`, кластер = family),
  stress ×1.5/×2 через масштабированные `c_R`/`c_R_cash`.
- **Данные (входы НЕ пересчитывались):**
  - frozen **long-метки `labels_v2/RUN-20261203-W02lab-1/long`** (12 940 строк, ADR-0020 1.0/1.65/H30);
    `y` = label.y, `t1_ts` = label.t1_ts, `c_R`/`c_R_cash` = `attach_costs_to_labels` (единый источник, ADR-0010).
  - F4: `data/processed/features_v4/F4/v1/f4.parquet` (sha `6046ecd4…`, 168 колонок; long-подмножество).
  - SG-блок: `data/processed/features_v4/SG/v1/sg.parquet` (12 940 × 27 + `sg_na`, sha `6601b328…`, coverage
    0.9698 = 12 549/12 940; MMI 0.0247) + `sg_shuf_<seed>_*.parquet` ×21 (перестановка внутридневных
    приращений, level-1 инвариант, день d[0] сохранён, M не перемешивается).
  - Сплит по `day`: train `≤ 2024-07-26` (8 756), val `≤ 2025-09-26` (2 112), **test `day > 2025-09-26`
    жёстко дропается при загрузке + fail-fast assert (`day.max() ≤ 2025-09-26`); test не читался/не сжигался.**
  - Примечание: `sg_coverage.n_rows=10 883` в отчёте `build_signature_features` — это coverage-счёт общих
    `(contract_id, day)` ключей блок-лейбла (через `pool`-мост), не число обучающих строк; val-число строк 2 112.

## Гипотеза и гейт (pre-reg TRIALS T-20261206-05, зафиксировано ДО прогона)

Агрегаты (F4) теряют **порядок** движения дня. Признаки «формы пути» — точная лог-сигнатура ур. 2–3
5-минутного пути `Z=(X,V)` (X = норм. цена, V = объём) + running max/min + статистики порядка +
AC lag1/2 + кросс-ассетный lead-lag против средне-рыночной траектории дня M — дают инкрементальный lift
поверх F4, которого нет у перемешанных внутридневных приращений.

**Гейт (PASS ⇔ все три):** `ΔL = L_B − L_A ≥ +0.07` (×-единицы, одна вселенная = одни строки, база =
судья `always_long` precision на val = 0.3400); real-vs-shuffled `p ≤ 0.05`
(`p = (1 + #{k: prec(N_k) ≥ prec(B)})/(K+1)`, K=21); WFCV `B > A` в ≥4/6 used folds.
Доп. фиксация (не гейт): stress ×1.5/×2 EV, EV_ci, AUC-PR(A/B), gradient check, coverage, детерминизм ×2.

## Что было исправлено в harness до канона (регрессионные тесты в `tests/test_train_w5.py`, 16+)

1. **thin-day guard** — строки с all-NaN SG и `sg_na != 1` → `ValueError` (защита от молчаливого дропа).
2. **shuffle prefix collision** — префикс фич `shuf_<seed>_<c>` (было `shuf_<c>` → коллизии между репликами);
   smoke `null_p` 1.0 → 0.75.
3. **CUDA check** — xgboost 3.4.1 не имеет `device_count`/`DEVICE_CUDA`; `sig_v1` использует проверенный
   toy-fit-пробу `cuda_available_xgb` из `gbdt_v2` (тот же фикс в `side_selector.py` — скрытая мина W2).
4. **merge collision** — метки и F4 оба несут `atr_pct/barrier/r_multiple/y/side` → pandas-суффиксы `_x/_y`
   ломали fit на `atr_pct`; `drop_label_collisions` (verifies byte-identity, иначе ValueError).
   Плюс фикс проекции label-meta `y/r_multiple/barrier` (они в `core` F4, вне `f4_feats`).
Плюс **фикс судьи** `scripts/eval_harness.py` (явный `dtype=bool`/`np.int64` для `entered`/`enter_rank`;
байт-идентичен непустой ранее) + регрессионный тест.

## Канон (GPU) + репро (GPU) — детерминизм

- **Канон `RUN-20261206-w5canon`**: W5 run_id, smoke=False, GPU (RTX 5060 Ti, 16 ГБ).
- **Репро `RUN-20261206-w5canon-repro`**: `predictions_A.parquet` sha `63b8fcd5…`, `predictions_B.parquet`
  sha `6d9e61a6…`, eval-json `4FEA25B5…` — **байт-идентичны канону**; `w5-sig-*.json` — пейлоад байт-эквивалентен
  (0 diffs вне полей run_id/путей, проверено независимым diff-скриптом).

## Метрики (val, канон)

**Гейт — FAIL.**

| criterion | value | target | ok |
|---|---|---|---|
| base (always_long) | 0.3400 | — | — |
| L_A = prec_A/base | 0.9488 (prec 0.3226) | — | — |
| L_B = prec_B/base | 1.0437 (prec 0.3548) | — | — |
| ΔL = L_B − L_A | **+0.0949** | ≥ +0.07 | ✅ |
| real-vs-shuffled p | **0.1364** (2/21 реплик ≥ B) | ≤ 0.05 | ❌ |
| WFCV B>A | **2/6** used folds | ≥ 4/6 | ❌ |

**Судья (B, threshold, cap 10/мес, c_R≤0.10, t1_ts):** n 2 112, n_days 197, k 93/93, n_cost_ok 1 553;
precision@k **0.3548** (wilson LB 0.2651; day-block CI (0.2529, 0.4607)); rate 9.91/мес;
EV_net **−0.0913R** (day-block CI [−0.3659, +0.1935] ∋ 0); AUC-PR A 0.3802 / **B 0.3779**;
stress ×1.5 −0.1826R / ×2 −0.0256R; gradient spearman 0.0252 / roc_auc 0.5150 (сигнал отсутствует).
Контроли: always_long 0.3400 (528/1 553), random@k 0.3441 ± 0.0282 (20 сидов) — **B 0.3548
≈ random/always_long**.

**Null (real-vs-shuffled):** prec(B) 0.3548; из 21 перемешанных реплик 2 (N_2026120602 0.3656, N_2026120606
0.3871) ≥ B → `p = (1+2)/(21+1) = 0.1364`. SG после перемешивания даёт ту же точность — сигнатуры не несут
информации сверх случайного пути.

**Fold-level paired-bootstrap (дополнение, SpecAudit MED):** used folds 6; fold diffs B−A
[−0.0017, −0.0147, −0.0054, +0.0007, +0.0026, −0.0073]; mean **−0.0043**, 95% CI **[−0.0091, −0.0001]**
(исключает 0), P(>0) = 0.023 → **B значимо ХУЖЕ A на уровне фолдов** (not just «не лучше»).

## Вердикт: честный FAIL

SG-блок даёт точечный прирост на судье (ΔL +0.095 ×, выше барьера +0.07), **но неотличим от permutation-null**
(2/21 совпадений, p 0.136) и **не робастен по фолдам** (B>A 2/6; fold-bootstrap P(>0)=0.023 — B хуже A).
Кумулятивно с W2 (drift-side) / W3 (q_rn) / W4 (multigeom): стена — в информации фич, а не в форм-факторе
сигнала. hit ≥ 0.70 (tier-2) не достижим; **test НЕ запускался/не сжигался** (0 test-строк);
живая торговля запрещена; цель/риск/сплит/геометрия не менялись; frozen-входы (labels/F4/1m/SG) не тронуты.

## Проверка

- Verification 2/2 (A1 + A2) — [VER-20261206-004](verification/VER-20261206-004-W5-signatures.md)
  (reduced-scope по решению владельца 2026-12-06; полная 3×2 — только кандидат/merge в `main`).
- Полный pytest **1279 passed exit 0** (оркестратор, ~98 c).

## Команда воспроизведения

```text
.\scripts\run.ps1 scripts\train_w5.py --run-id RUN-20261206-w5canon --config configs/train_w5.yaml
.\scripts\run.ps1 scripts\train_w5.py --run-id RUN-20261206-w5canon-repro --config configs/train_w5.yaml   # детерминизм
.\scripts\run.ps1 -m pytest tests\test_train_w5.py tests\test_sig_v1.py tests\test_features_signature.py -q
```

## Артефакты

- predictions: `data/processed/w5_predictions/v1/RUN-20261206-w5canon/{predictions_A,predictions_B}.parquet`
  (+ run.json), sha `63b8fcd5…`/`6d9e61a6…`; репро — байт-идентичен.
- Отчёты: `reports/w5-sig-RUN-20261206-w5canon.{json,md}` (+ `-repro`), `reports/eval-w5-RUN-20261206-w5canon-val.{json,md}` (+ `-repro`),
  SG-block coverage `reports/w1-SG-RUN-20261206-SGreal.{json,md}`.
- Леджер: строка W5 `sig-path` **FAIL** (L 1.0437, null_p 0.136, wfcv 2/6, EV −0.091R).
