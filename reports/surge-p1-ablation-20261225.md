# SURGE P1 — абляции ΔIC групп df-c1 РЕАЛЬНЫЙ ПРОГОН (T-20261224-83, AMEND-3)

- **Статус:** ✅ **READY = true** — `data/processed/datasets/df-c1-20261225/` (VER 2/2 принят оркестратором).
- **Дата:** 2026-12-25 · волна P1 · план [PLAN-20261224v](research/PLAN-20261224v-surge-1h.md).
- **Device/engine:** `gpu` / `xgboost` (CUDA, `tree_method=hist`, 400 деревьев, 7 обученных фолдов WFCV 8) —
  GPU-выбор фиксирован (CPU-путь ≫ 2 ч; фактически ~4.3 мин/прогон).
- **payload_sha256 (канон == RERUN):** `7ec3b8824fa527da3528d84c53dee9cd5a39e484acd9b9a5c005c6d50341866a` — **побайтово равны**.
- Отчёты: `reports/surge-p1-20261225-real.{json,md,payload.json,S.npz}` + `real-rerun.*`.

## Контракт-проверка артефакта — PASS

| файл | SHA256 (диск == манифест/контракт) |
|---|---|
| features.raw f32 [1197785, 103] | `ec390902ddffb5b0632f8f20367dc80befcb5f8bdd3b7684566697d43c3e23ae` ✅ |
| targets.raw f32 [1197785, 12] | `e3d5f00aa2bb17cbbddd2665d319635a5f2b0f63b6ae40398550982d49641eb1` ✅ |
| index.parquet | `ede53c8b7bcbf10cef055e172ba9f4dc34c4f555bc31e68219525a7987923d8f` ✅ |
| group.json | `087c5a6295ac7f65f4c79543623f840890d814e2ee1f82451def610293f8a167` (манифест) ✅ |
| manifest payload | `c9d657d13a09c8caa3c384de6072c0b9dac87bfbca985a4e3f391ccaec31352f` ✅ |

Инварианты индекса: N_obs 1 197 785, names 153, slots 20 087, day-сплит train 1351 / val 238 (**0.1498**) хронологически (train max 2024-06-03 < val min 2024-06-04), **n_test=0**, hard-cut max day = 2025-04-23 = VAL_END. Группы: base 62 / micro 20 / cross 13 / cal 8 = **103** фичи.

## Конфиги (колонки из group.json; n_features)

| конфиг | колонок | состав |
|---|---|---|
| base | 62 | canonical df-h1 |
| +G1 (+micro) | 82 | base + 1m-микроструктура (RV/skew/kurt/jump/OFI/VPIN/POC-VA/аукционы) |
| +G2 (+cross) | 75 | base + кросс-актив (фьючерсы EU/AF/SV shift-1, сектор, lead-lag market) |
| +G3 (+cal) | 70 | base + календарь PIT (экспирация, дивы, праздники, eom/eoq) |
| full | 103 | base + micro + cross + cal |

## IC конфигов + парный bootstrap (B=1000, seed=20261225, 7 фолдов)

| конфиг | IC | ΔIC vs base | CI 2.5–97.5 % | вердикт |
|---|---:|---:|---|---|
| **base** | **0.1134** | — | — | base |
| +micro | 0.1039 | **−0.0088** | [−0.0196, −0.0023] | **DROP** (CI∌0, отрицательное) |
| +cross | 0.1060 | **−0.0077** | [−0.0118, −0.0032] | **DROP** (CI∌0, отрицательное) |
| +cal | 0.1247 | **+0.0115** | [0.0067, 0.0166] prop_pos 1.0 | **PASS** (ΔIC ≥ +0.01 ∧ CI∌0) |
| full | 0.1130 | +0.0006 | [−0.0055, 0.0087] | full (гейт-таргет) |

- **selected = base + PASS-группы:** `['base', '+cal']`; **discarded:** `['+micro', '+cross']`.
- **Гейт G2 (full blended IC ≥ 0.135):** full_ic = **0.1130** → **FAIL** (0.113 < 0.135).

## Канон == RERUN (GPU: номинальный tolerance, факт — байт-точность)

RERUN `--compare`: **`byte_equal: true`** по всем 5 конфигам (max|ΔS| = 0.0), `ic_diffs` все **0.0** (max |ΔIC| = 0.0000), payload-файлы побайтово равны. XGBoost-CUDA детерминирован даже на GPU — дрейфа нет, tolerance (1e-3) не понадобился.

## Сверка метода с каноном P0 (λ→IC таблица, df-h1 + H2-n1 S) — PASS

| λ | 0.05 | 0.075 | 0.10 | 0.15 | 0.20 |
|---|---|---|---|---|---|
| ожид. | 0.0983 | 0.1171 | 0.1353 | 0.1707 | 0.204 |
| измер. | 0.0983 | 0.1171 | 0.1353 | 0.1707 | 0.204 |

## Итог и рекомендация P2

- **Волновой гейт G2 (full IC ≥ 0.135) НЕ пройден** — честный FAIL с числами (0.113). Ни один конфиг/полный набор не достигает проходной IC 0.135; даже base 0.1134 ниже G1-цели P2 (0.117).
- **Удержана одна группа +cal** (ΔIC +0.0115, CI [0.0067, 0.0166]). Micro и cross — **сброшены** (ΔIC < 0, CI∌0 в отрицательную сторону; лестница микроструктуры и кросс-актива не извлекла edge в этой посадке ABL на df-c1/GBDT-ранке).
- **Рекомендация P2 (T-20261224-84, план §P2):** идти на модели v3 (tuned GBDT L2-rank + MLP + constrained-стек, purged WFCV 8, 5 сидов) с **набором `62 base + 8 cal = 70` фич** (канон + прошедшая группа, per P1-правило), контроли n1/rank-CE; цели G1 IC ≥ 0.117 / проход G2 IC ≥ 0.135 (парный CI к n1). Механика: +cal — признаки экспираций/календаря PIT; при G1-провале в P2 — следующее решение по плану (P3, отклонение от канона).

## Run-инфо

- **fit_time (device=gpu, xgboost):** base 51.4 · +micro 54.6 · +cross 50.3 · +cal 48.2 · full 55.8 с (сумма **260.3 с**); RERUN 258.5 с; elapsed канона 283 с (вкл. canon-table).
- **Reproduce:**
  ```
  $env:PYTHONPATH="src;scripts"; .\.venv\Scripts\python.exe scripts\diag\surge_p1_20261225.py --out reports\surge-p1-20261225-real --verify-canon-table
  $env:PYTHONPATH="src;scripts"; .\.venv\Scripts\python.exe scripts\diag\surge_p1_20261225.py --out reports\surge-p1-20261225-real-rerun --compare reports\surge-p1-20261225-real --verify-canon-table
  ```
