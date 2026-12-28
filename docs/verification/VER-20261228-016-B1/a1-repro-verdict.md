# VER-20261228-016 B1 — A1 независимое воспроизведение (Stage B1, T-20261228-109/AMEND-T109-B1)

## Вердикт: REPRODUCED (PASS)

Stage B1 (`scripts/diag/surge_b1_book_train_20261228.py`) воспроизведён независимо двумя полными GPU-прогонами
(canon + RERUN: 7 фолдов XGBRanker + kill-гейт D_book + frozen-батарея судьи v5). Байт-в-байт: max|ΔS|=0.0,
payload_sha256 и battery-payload sha идентичны (`3237ce1f…`/`d9b20ae…`), все числовые поля совпадают; независимый
пересчёт S по npz подтверждает shape (20087×153), score_finite 1 117 419, max|ΔS|=0.0. Аудит: n_test_days=0,
audit.n_test_in_aggregates=0, test не читался (ADR-0044), GPU использован (xgboost/CUDA, RTX 5060 Ti).

## Факты (из прогонов A1)

| Ключ | Значение |
|---|---|
| canon payload_sha256 | `3237ce1f…` |
| model / cfg / n_feat / n_est | gbdt / `+cal` / 70 / 400 |
| движок/device (фолды 1–7) | xgboost / gpu; n_fit 57 693 → 965 058 |
| n_sup / score_finite | 1 192 844 / 1 117 419 |
| n_slots × m_names | 20087 × 153 |
| d_book (val, n_slots 4639) | k4 +78.54 (CI 70.1…87.28) · k5 +70.48 (62.37…78.18) · k8 +56.49 (49.7…62.96) |
| kill_gate_G_B1_1.passed | true (D_book@8 56.49, ci_lo 49.7) |
| battery.deployment | k=5/q0.85, k_f=5, k_f_in_45=true |
| battery.book | n=1028, mean **+0.138**, p5 −2.46, worst −3.26, maxDD −21.7, cost 0.301, ev_gross 5.3 / ev_net14 −9.2, exit_mix time 482/SL 452/dstop 62/TP 32 |
| battery.segments | train 0.403 (52 мес) / val −0.57 (19 мес) |
| battery.ci_lb / placebo_p | −0.382 / 0.078125 |
| battery.by_year | 4/7 положительных (2022 +1.357; 2024 −1.2211) |
| battery.verdict | МАРГИН-ПРИЁМКА FAIL |
| battery.audit | n_test_in_aggregates 0, n_test_days 0, n_clusters 7 |
| n_test_days | 0 (val_end 2025-04-23) |
| rerun | max_dS 0.0 · payload_matches true · battery_payload_matches true · payload_sha256 == канон |
| S SHA256 (npz) | `0695EA7A…` (canon == rerun) |

## Команды и exit-коды

1. `.\scripts\run.ps1 scripts/diag/surge_b1_book_train_20261228.py --out reports/verification/VER-T109-B1-A1/canon` → exit 0.
2. `... --out .../rerun --compare .../canon` → на пре-фиксном коде exit 1:
   `FileNotFoundError '...\canon.S.npz'` — **процедурный дефект пути**: скрипт писал S-npz плоско
   (`reports/<stem>.S.npz`), а `--compare` читал `base.parent/<base.name>.S.npz` — при вложенном `--out` они
   расходятся. При каноническом layout автора (`--out reports/surge-b1-book-train-20261228`) дефект не проявлялся.
3. Workaround (только раскладка файла, не параметры): скопировал свой `reports/canon.S.npz`
   → `reports/verification/VER-T109-B1-A1/canon.S.npz` (SHA идентичен) и повторил пункт 2 → **exit 0**.
4. Независимый пересчёт S (canon vs rerun npz): max|ΔS|=0.0, маски равны → exit 0.

**Дефект пути исправлен автором после этого отчёта (non-material, результаты байт-в-байт не изменились):**
`score_npz = out.parent/<out.name>.S.npz` (рядом с отчётом, вложенные папки поддержаны), `--compare` читает S по
`ROOT/base_p['score_npz']` и батарея кормится канон-файлом via base_p; канон и RERUN перепрогнаны на исправленном
скрипте — payload `3237ce1f…`/battery `d9b20ae…` **байт-в-байт идентичны** до-исправленным. Фикс подтверждён
RERUN `--compare` exit 0.
