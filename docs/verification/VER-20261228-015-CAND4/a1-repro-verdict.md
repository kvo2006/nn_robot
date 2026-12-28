# VER-20261228-015 CAND4 — A1 независимое воспроизведение (кандидат-4 G=mlp70)

## Вердикт: REPRODUCED

Кандидат-4 (`G = frozen mlp70`, чистый направленный вход) воспроизведён независимо из сырых скриптов:
скор-сборка байт-в-байт == канон (SHA256 файла `2e870141…`), payload `7f1571d2…`; батарея при том же
`score_path` даёт payload `c2250222…` — байт-в-байт равен канону (canon == RERUN == мой прогон с каноническим
score-файлом). Все числовые результаты (deployment, книга, сегменты, marigin, PBO/FDR/placebo, аудит) идентичны
канону. `test` не читался (n_test_read=0, val_end 2025-04-23). **FAIL-артефакт подтверждён честно (маргин — FAIL).**

## Доказательства (команда + вывод payload_sha + file:line)

1. **Скор-сборка (свой out):**
   `.\scripts\run.ps1 scripts\diag\surge_cand4_mlp70_score_20261228.py --out reports\ver015-a1-score.npz`
   → `{"payload_sha256": "7f1571d209a80f8b7eec07fb3d9684498b8b317e2df7233a56e20aab197d9b29", "n_finite": 1117419, "mean": -0.061093, "share_gt0": 0.260756}` (exit 0).
   Ожидаемый канон `7f1571d2…` — СОВПАЛ.
   `reports\ver015-a1-score.npz` SHA256 `2e870141d8c6491580aaf9d8bf7128f4bc7332afb3c9d5ad45d31fb2630555ee`
   **== канону `reports\surge-cand4-mlp70.S.npz` (та же SHA). Файл байт-в-байт идентичен.**

2. **Батарея (свой score, два прогона):**
   ```
   .\scripts\run.ps1 scripts\diag\surge_cand4_mlp70_accept_20261228.py --score reports\ver015-a1-score.npz --out reports\surge-cand4-mlp70-accept-ver015-a1
   .\scripts\run.ps1 scripts\diag\surge_cand4_mlp70_accept_20261228.py --score reports\ver015-a1-score.npz --out reports\surge-cand4-mlp70-accept-ver015-a1-rerun
   ```
   Оба → `payload_sha256: a5f60aff4eda21fbf3d4c487622d0fb605ddf8134e9c2e46b042c8c546f52328` — мой canon == RERUN
   (байт-в-байт: `.payload.json` SHA `23D5D827…` у обоих, exit 0). Числа идентичны канону (см. §ниже).

3. **Байт-эквивалентность payload канону (решающий прогон, score-файл канона read-only):**
   ```
   .\scripts\run.ps1 scripts\diag\surge_cand4_mlp70_accept_20261228.py --score reports\surge-cand4-mlp70.S.npz --out reports\surge-cand4-mlp70-accept-ver015-a1-samescore
   ```
   → `payload_sha256: c2250222cfa0a5905d0f51d54970f8bc7527a8f516bb887435d065a60902b21b` **== канон (байт-в-байт)**.
   Расхождение `a5f60aff…` у моих прогонов с `ver015-a1-score.npz` объясняется тем, что `payload_sha256`
   вычисляется из `report` **включая поле `score_path`** (исключаются только `generated_utc`/`elapsed_s`/
   `payload_sha256`; `surge_a1_accept_20261227.py:806-811`) и `score_path` — это строка `--score`
   (`surge_cand2_accept_20261228.py:999`). При том же score_path прогон даёт ровно канонический хэш — это доказывает
   детерминизм/воспроизводимость логики (out-префикс в payload не входит).

## Сравнение канон==RERUN (обе собственные батареи + прогон с каноническим score)

| Метрика | Канон (EXP-007) | Мой ver015-a1 | Мой ver015-a1-rerun | samescore |
|---|---|---|---|---|
| payload_sha256 | c2250222… | a5f60aff… (score_path иной) | a5f60aff… (== мой) | **c2250222… ✓ == канон** |
| deployment k/q/k_f/k_mode/k_f_in_45 | 4/0.85/4/4/true | 4/0.85/4/4/true | 4/0.85/4/4/true | 4/0.85/4/4/true |
| nested_k k_f_list / mode | [4,3,4,5] / 4 | [4,3,4,5] / 4 | [4,3,4,5] / 4 | [4,3,4,5] / 4 |
| book n | 930 | 930 | 930 | 930 |
| mean_pct | −0.399 | −0.399 | −0.399 | −0.399 |
| p5_pct | −3.00 | −3.00 | −3.00 | −3.00 |
| worst_pct | −3.95 | −3.95 | −3.95 | −3.95 |
| maxdd_pct | −40.77 | −40.77 | −40.77 | −40.77 |
| cost_drag_pct | 0.462 | 0.462 | 0.462 | 0.462 |
| exit_mix (time/SL/dstop/TP) | 504/316/99/11 | 504/316/99/11 | 504/316/99/11 | 504/316/99/11 |
| ev_gross_bp / ev_net14_bp | 2.2 / −12.3 | 2.2 / −12.3 | 2.2 / −12.3 | 2.2 / −12.3 |
| segments train mean | −0.193 | −0.193 | −0.193 | −0.193 |
| segments val mean | −0.866 | −0.866 | −0.866 | −0.866 |
| ci_lb (B=2000) | −0.903 | −0.903 | −0.903 | −0.903 |
| placebo p_deployment (n=128) | 0.5547 | 0.5547 | 0.5547 | 0.5547 |
| fdr q_bh_min | 0.3984 | 0.3984 | 0.3984 | 0.3984 |
| pbo (CSCV) | 0.4571 | 0.4571 | 0.4571 | 0.4571 |
| month_block_p | 0.4062 | 0.4062 | 0.4062 | 0.4062 |
| stress20 (rt20.0 mean, n) | −0.59 (897) | −0.59 (897) | −0.59 (897) | −0.59 (897) |
| by_year положит. | 2/7 (2020,2021) | 2/7 (2020,2021) | 2/7 | 2/7 |
| margin.conc_ok | false | false | false | false |
| verdict | МАРГИН-ПРИЁМКА FAIL | МАРГИН-ПРИЁМКА FAIL | МАРГИН-ПРИЁМКА FAIL | МАРГИН-ПРИЁМКА FAIL |

Все прогоны: exit code 0, `margin_pass=false`, verdict `МАРГИН-ПРИЁМКА FAIL` (все gate/inner/NEXT пороги списком).

## Скор байт-в-байт (проверка G == frozen mlp70)

- `reports\ver015-a1-score.npz` provenance: `payload_sha256 7f1571d2…`, `source_mlp70_sha256 7423fd3b…`,
  `n_finite 1117419`, `mean −0.061093`, `share_gt0 0.260756`, `shape [20087,153]`.
- SHA256 байтов `G` (float64 tobytes) в моём npz == `7423fd3b…` == `source_mlp70_sha256` == SHA256 байтов
  `np.asarray(frozen['mlp70'], dtype=float64).tobytes()` из `reports/surge-p2-20261225-real-b.S.npz`
  (вычислено независимо). ⇒ слой значений `G` идентичен frozen key `mlp70` байт-в-байт.
- Сами npz-файлы (мой `ver015-a1-score.npz` vs канон `surge-cand4-mlp70.S.npz`) — SHA256 одинаковый
  `2e870141…` (байт-в-байт).

## n_test=0

- `splits.n_test_read = 0`, `val_end = 2025-04-23`, `first_val_day = 2023-09-13` (у всех моих прогонов).
- `audit.n_test_in_aggregates = 0`, `audit.n_test_days = 0`; `margin.n_test = 0`, `margin.n_test_days = 0`.
- test не читался (ADR-0044); протокол пре-рега T-20261228-110 соблюдён (k∈{4,5}, q∈{0.85,0.88,0.90}, судья v5,
  канонические вороны, fallback k=4/q0.85 по правилу nested-k; канон==RERUN).

## Замечания / расхождения

1. **Единственное «расхождение» — не расхождение по существу:** мой `a5f60aff…` вместо `c2250222…` в прогонах с
   собственным score-файлом объясняется полем `score_path` в payload (`--score` путь). При использовании
   канонического score-файла payload байт-в-байт == канону → логика полностью воспроизводима. Зафиксировано как
   свойство схемы провенанса (недефект; прецедент: score_path в payload — для кандидатов-2/3 фиксировался через
   одинаковый `--score`, а не через `--out`).
2. Все числовые метрики (включая by-year, PBO, FDR, placebo, CI) совпадают с каноном EXACT (не «± округление»).
3. Некорректный вывод PowerShell в «by_year positive/total 0/0» — артефакт проверки типов PS; маргин даёт
   `by_year_n_pos=2, by_year_total=7`, положительные годы подтверждены (2020, 2021).
4. Воспроизведение CPU: по канону ~125 с, мои прогоны за ~2:20–2:24 лог-времени (в т.ч. старт venv/I-O), GPU 0 —
   соответствует бюджету CPU-прогона.
