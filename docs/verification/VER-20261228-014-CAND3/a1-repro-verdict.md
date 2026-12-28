# VER-20261228-014-CAND3 — A1: независимое воспроизведение кандидата-3 `G=gbdt70` (T-20261228-107)

**Агент:** A1 (слепой верификатор, независимое воспроизведение с нуля).
**Дата:** 2026-12-28. **Хост:** Windows, `D:\Projects\nn_robot`, venv `.venv`.
**Роль-правило:** AGENTS.md §2 / RULES §7 — волна 1, A1.

## Контекст

Проверяемый артефакт — FAIL-приёмка кандидата-3 SURGE-3 (пре-рег `docs/experiments/TRIALS.md` `### T-20261228-107`):

- **Скор:** `scripts/diag/surge_cand3_gbdt70_score_20261228.py` → `reports/surge-cand3-gbdt70.S.npz`, key `G` = frozen `gbdt70` из `reports/surge-p2-20261225-real-b.S.npz`. Ожидаемый payload скор-сборки: `ed4b12e7…`.
- **Батарея:** `scripts/diag/surge_cand3_gbdt70_accept_20261228.py` (тонкая обёртка над frozen `surge_cand2_accept_20261228.py::run_experiment`). Ожидаемый payload батареи: `9bffd1bd…`.

A1 задача: пересобрать скор и перезапустить батарею с нуля, сравнить с закоммиченными артефактами, независимо проконтролировать книгу судьи v5 и n_test, затем вынести вердикт.

Запреты (соблюдены): не читались `docs/experiments/EXP-20261228-005*`, `docs/verification/VER-20261228-014*(*a2*)`, `reports/surge-cand3-gbdt70-accept-20261228.md` (выводы); тестовый сегмент не читался; frozen-файлы не изменялись; GPU не использовался.

## 1. Неизменность frozen-источников

| Источник | Проверка | Результат |
|---|---|---|
| `reports/surge-p2-20261225-real-b.S.npz` | git-ignored (крупный бинарник), не в git; SHA256 `E9EC75C5…`; key `gbdt70` shape (20087,153) float64, n_finite 1 117 419 | PASS (источник подтверждён содержимым: sha `e0d7e7ed…` байт-уровня gbdt70) |
| `src/nn_robot/signal/surge_judge_v5.py` | `git status --porcelain` = пусто (нет модификаций); HEAD `f4bf129` (R0 SURGE-2) | PASS |
| `scripts/diag/surge_cand2_accept_20261228.py` | `git status --porcelain` = пусто; HEAD `8408c9c` (cand2 B2) | PASS |

git status (рабочее дерево): `M docs/experiments/TRIALS.md` (пре-рег автора, не трогал), untracked — скрипты/отчёты кандидата-3 (включая `EXP-20261228-005`, запрещён к чтению). Frozen-источники — без изменений.

## 2. Пересборка скора с нуля

Команда:
```powershell
Measure-Command { .\scripts\run.ps1 scripts\diag\surge_cand3_gbdt70_score_20261228.py --out reports\surge-cand3-gbdt70-vrfy.S.npz }
```
Вывод: exit 0, elapsed **0.45 с**, `payload_sha256 = ed4b12e79d9b76b7910a542973b4996f217d0169cf08bcdec90952664969eaeb` (= `ed4b12e7…`), n_finite 1 117 419, mean −0.006841, share_gt0 0.419682.

Сравнение `G` (numpy):
```python
np.asarray(vrfy).tobytes() == np.asarray(committed).tobytes()  # True
np.asarray(vrfy).tobytes() == np.asarray(frozen_gbdt70).tobytes()  # True
np.array_equal(vrfy, frozen, equal_nan=True)  # True
```
- vrfy == committed == frozen `gbdt70` **байт-в-байт** (sha `e0d7e7ed…`). Отличие payload-файлов скор-сборки — только имя out (провенанс), метрики совпадают.

**Проверка 1 (скор) — PASS.**

## 3. Перезапуск батареи (канон vs RERUN vs vrfy)

Три независимых прогона (все CPU, placebo Pool):
1. **RERUN (мой, vrfy-скор):** `.scripts\run.ps1 scripts\diag\surge_cand3_gbdt70_accept_20261228.py --score reports\surge-cand3-gbdt70-vrfy.S.npz --out reports\surge-cand3-gbdt70-accept-20261228-vrfy` — 127.3 с, exited 0.
2. **EXACT (мой, коммиченный скор):** `--score reports\surge-cand3-gbdt70.S.npz --out reports\surge-cand3-gbdt70-accept-20261228-exact` — 137.2 с, exited 0.

Сравнение payload (SHA256 файлов):
```
committed  B523FC13BD9D8C944441AC4F10773D45AD10A0F01005EF57DBB60BE172338487  surge-cand3-gbdt70-accept-20261228.payload.json
rerun      B523FC13... (тот же)                                             surge-cand3-gbdt70-accept-20261228-rerun.payload.json
exact      B523FC13... (тот же)                                             surge-cand3-gbdt70-accept-20261228-exact.payload.json
```
- **committed == rerun == exact** → payload-файлы идентичны байт-в-байт.
- Пересчитанный `payload_sha256` из committed = **`9bffd1bd18778ef93d8fc80c773c61df352f57c53614b912bb40f4b2931476d0`** (= `9bffd1bd…`), идентичен напечатанному в моём exact-прогоне.
- vrfy-payload отличается от committed **ровно одной строкой** — `score_path` (имя файла `-vrfy` vs `S.npz`); все остальные поля (глубинное сравнение по ключам, исключив `generated_utc/elapsed_s/payload_sha256`) — **0 отличий**.

**Проверка 2 (payload-идентичность) — PASS.**

## 4. Канон == RERUN

Прогон RERUN (committed-скор) дал `payload_sha256 = 9bffd1bd…` — совпадает с pre-reg «канон==RERUN payload `9bffd1bd…`». Канон из архивного прогона и мой RERUN — байт-в-байт (SHA256 payload.json совпадают).

## 5. Аудит n_test

- `surge_cand3_gbdt70_score_20261228.py` — **не содержит** ссылок на `test`/считывания test-сегмента (grep: нет совпадений по `n_test|test_end|2025-04-23|test`); берёт только frozen `gbdt70`.
- `surge_cand2_accept_20261228.py` (frozen, строки 36, 128, 368, 765-768, 962-985):
  - `assert res.audit["n_test_in_aggregates"] == 0` в каждом прогоне (строка 368); оба моих прогона exited 0 → гате не сработал.
  - `VAL_END_TS = pd.Timestamp("2025-04-23")` (строка 128); `_n_test_days` считает слоты с d0 > val_end (должно быть 0).
- Итоговые аудит-поля обоих моих прогонов: `n_test=0`, `n_test_days=0`, `n_test_in_aggregates=0`, `missed_ratio 0.000577`, `n_attempts 1734`, `n_missed 1`.
- Независимый контроль: judge v5 напрямую → `audit["n_test_in_aggregates"]=0`, `audit["val_end"]="2025-04-23"`.

**`test` не читался (n_test=0), дню ≤ 2025-04-23 — PASS (ADR-0044).**

## 6. Независимый контроль книги (мимо wrapper)

Собственный скрипт `logs/a1-s3-independent-ctrl.py`: загружает frozen `gbdt70` из `reports/surge-cand3-gbdt70.S.npz`, строит judge v5 напрямую (`signed=True, k=4, q0.85, mask=M_BOTH, dec=0.65, floor=-0.020, k_sl=2.0, tp_rule=4sl, SL=ATR, cluster=сектор-карта df-c1, conc-капы в судье`), НЕ через `run_experiment`. Результат:

```
n_trades 1716 · n_attempts 1734 · n_missed_fill 1
audit n_test_in_aggregates: 0 · val_end: 2025-04-23
book: {'n': 1716, 'ev_gross_bp': 45.1, 'ev_net14_bp': 30.6, 'se_bp': 9.1, 'nw_free': 5.96,
       'trades_per_month': 23.83, 'mean_pct': 1.948, 'std_pct': 3.579, 'p5_pct': -2.22,
       'worst_pct': -2.51, 'maxdd_pct': -8.27, 'cost_drag_pct': 0.647,
       'exit_mix': {'time': 1060, 'sl': 542, 'tp': 57, 'dstop': 57}}
G sha256: e0d7e7ed...· n_finite 1 117 419 · thr_q85 0.030305864475667476
```
Идентично канону deployment (в payload): n=1716, mean_pct 1.948, worst −2.51, maxDD −8.27, cost_drag 0.647, exit-mix 1060/542/57/57.

**Проверка 3 (независимая книга) — PASS.**

## 7. Таблица проверок

| № | Проверка | Доказательство | Результат |
|---|---|---|---|
| 1 | Frozen-источники неизменны | `git status --porcelain` (judge, cand2 accept = чисто); HEAD judge `f4bf129`, cand2 `8408c9c`; SHA256 frozen npz `E9EC75C5…` | PASS |
| 2 | Скор-сборка payload `ed4b12e7…` | пересборка: `ed4b12e79d9b76b7910a542973b4996f217d0169cf08bcdec90952664969eaeb`, exit 0 | PASS |
| 3 | `G` байт-в-байт == committed == frozen gbdt70 | `tobytes()` равенства True x2; `array_equal(equal_nan=True)` True; sha `e0d7e7ed…` | PASS |
| 4 | Батарея payload `9bffd1bd…` | RERUN exact-прогон: `9bffd1bd18778ef93d8fc80c773c61df352f57c53614b912bb40f4b2931476d0`; payload.json committed==rerun==exact (SHA `B523FC13…`) | PASS |
| 5 | Канон == RERUN | payload JSON байт-в-байт идентичны | PASS |
| 6 | n_test=0, тест не читался | asserts в frozen батарее (стр. 368), audit n_test=0/n_test_days=0; скор-скрипт не содержит test-ссылок; val_end 2025-04-23 | PASS |
| 7 | Независимая книга judge v5 (k=4,q0.85) | n_trades **1716**, book == канон deployment (mean_pct 1.948, worst −2.51, maxDD −8.27, cost_drag 0.647) | PASS |
| 8 | Все заявленные метрики совпадают | таблица «заявлено vs пересчитано» ниже | PASS |

## 8. Заявлено vs пересчитано

| Метрика | Заявлено | Пересчитано (мой RERUN/vrfy или exact) | Совпадает |
|---|---|---|---|
| margin mean | 1.587 | 1.587 | ✓ |
| margin p5 | −2.82 | −2.82 | ✓ |
| margin worst | −3.47 | −3.47 | ✓ |
| margin maxDD | −13.51 | −13.51 | ✓ |
| margin cost | 0.775 | 0.775 | ✓ |
| val-mean | 0.894 | 0.894 | ✓ |
| train-mean | 2.413 | 2.413 | ✓ |
| PBO | 0.3 | 0.3 | ✓ |
| k_f mode | 3 (fallback k=4) | k_f_list [4,5,3,3], mode 3, fallback_rule «k_f if in {4,5} else 4» → deploy_k=4 | ✓ |
| month_block_p | 0.8359 | 0.8359 | ✓ |
| placebo p (n=128) | 0 (n=128) | 0.0 (placebo_n 128) | ✓ |
| FDR q | 0 | 0.0 | ✓ |
| CI LB | 1.331 | 1.331 | ✓ |
| conc_ok | false | false | ✓ |
| stress20 (20 бп RT) mean | 1.685 | 1.685 | ✓ |
| n (книга deployment) | 1716 | 1716 | ✓ |
| n_test | 0 | 0 | ✓ |
| by-year | 6/7 | 6/7 (2025 −0.8009) | ✓ |
| verдикт | МАРГИН-ПРИЁМКА FAIL | идентичен (строка verdict в payload) | ✓ |
| payload скор | `ed4b12e7…` | `ed4b12e79d9b…` | ✓ |
| payload батарея | `9bffd1bd…` | `9bffd1bd18778ef93d8fc80c773c61df352f57c53614b912bb40f4b2931476d0` | ✓ |

Отклонений нет. Единственное отличие vrfy-прогона — имя `score_path` в payload (имя файла `-vrfy`), при exact-прогоне с коммиченным именем файла payload идентичен committed байт-в-байт.

## 9. GPU / время

- GPU: **не использовался** (прогоны CPU-only; placebo Pool n=8 — ок по RULES §6).
- CPU: скор — **0.45 с**; батарея RERUN — **127.3 с**; батарея EXACT — **137.2 с**; независимый контроль — ~60 с. Суммарно в пределах лимита ≤30 мин.

## 10. Артефакты и SHA256

| Артефакт | SHA256 |
|---|---|
| `reports/surge-cand3-gbdt70.S.npz` (committed) | `15AD96C2456F82137D326A95A21C8BB2A398ADF1DC6E6ED0990844A5B0413CFA` |
| `reports/surge-cand3-gbdt70-vrfy.S.npz` (мой) | `15AD96C2456F82137D326A95A21C8BB2A398ADF1DC6E6ED0990844A5B0413CFA` (тот же) |
| `reports/surge-cand3-gbdt70-accept-20261228.payload.json` (committed) | `B523FC13BD9D8C944441AC4F10773D45AD10A0F01005EF57DBB60BE172338487` |
| `reports/surge-cand3-gbdt70-accept-20261228-rerun.payload.json` | тот же `B523FC13BD…` |
| `reports/surge-cand3-gbdt70-accept-20261228-exact.payload.json` (мой) | тот же `B523FC13BD…` |
| `reports/surge-cand3-gbdt70-accept-20261228-vrfy.payload.json` (мой; отличиe — score_path) | `E50431D051481A61B18BB6474F81581F0A91700B2D5077DD2B67F2CED86FFE31` |
| `reports/surge-p2-20261225-real-b.S.npz` (frozen) | `E9EC75C5E0F4D2F162B70AC1DA9F3939FEF501B1D996AE6E9632BD7C2529E809` |
| gbdt70 байт-срез внутри frozen (G) | `e0d7e7ed113a7c40be21a156e7e344bf0adf50f7211e3e216e772559b6f56962` |

## 11. Заключение

**VERDICT: PASS** — артефакт кандидата-3 `G=gbdt70` (T-20261228-107) воспроизведён с нуля и подтверждён:

1. **Скор** пересобран: payload `ed4b12e7…`, `G` байт-в-байт == committed == frozen gbdt70 (sha `e0d7e7ed…`, n_finite 1 117 419).
2. **Батарея** перезапущена: RERUN payload `9bffd1bd…`, payload.json committed == rerun == exact байт-в-байт (SHA `B523FC13…`) → канон==RERUN.
3. **n_test=0** (тест не читался, val_end 2025-04-23) — подтверждено asserts, audit-полями и независимым контролем.
4. **Независимый контроль** (judge v5 напрямую, k=4/q0.85, мимо wrapper): книга n=1716 идентична канону deployment; все метрики (mean 1.587, worst −3.47, maxDD −13.51, PBO 0.3, conc_ok false, stress20 1.685, month_block_p 0.8359, CI LB 1.331, by-year 6/7) совпали.

Артефакт **FAIL** (маргин-приёмка не пройдена: mean 1.587 < 3.0, worst −3.47 < −2.5, cost 0.775 > 0.27, val-mean 0.894 < 3.0, PBO 0.3 > 0.2, conc_ok false, stress20 1.685 < 2.7, month_block_p 0.8359 > 0.05) — **независимо подтверждён** как байт-в-байт точно соответствие заявленным числам. Кандидат-3 закрыт честно (как кандидат-2), `test` не сожжён.
