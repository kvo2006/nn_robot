# A1 — независимое воспроизведение канона P0 (VER reduced 2/2, SURGE-1H)

Агент: A1 (слепое воспроизведение с нуля). Дата: 2026-12-25. Только чтение +
создание отчётных файлов; `src/`, `tests/`, `docs/`, git не трогались.

## Команды

```
# два независимых процесса (канон == RERUN-условие), расписаны через scripts\run.ps1:
.\scripts\run.ps1 scripts\diag\surge_d0_20261224.py --out reports\surge-d0-20261225-a1r1
.\scripts\run.ps1 scripts\diag\surge_d0_20261224.py --out reports\surge-d0-20261225-a1r2
# оба: exit code 0, CPU, GPU 0
$env:PYTHONPATH="src;$env:PYTHONPATH"; .\.venv\Scripts\python.exe -m pytest tests\test_surge_judge.py -q
# -> 12 passed in 0.94s
```

## SHA256 всех payload-файлов

| файл | SHA256 |
|---|---|
| `reports/surge-d0-20261225-a.payload.json` (эталон) | `F8D92FC63E1B7812B00D1C3A4DDF80B0EB02ED0D36C8B8423F4C9A40E091FB1A` |
| `reports/surge-d0-20261225-b.payload.json` (эталон RERUN) | `F8D92FC63E1B7812B00D1C3A4DDF80B0EB02ED0D36C8B8423F4C9A40E091FB1A` |
| `reports/surge-d0-20261225-a1r1.payload.json` (моё, прогон 1) | `F8D92FC63E1B7812B00D1C3A4DDF80B0EB02ED0D36C8B8423F4C9A40E091FB1A` |
| `reports/surge-d0-20261225-a1r2.payload.json` (моё, прогон 2) | `F8D92FC63E1B7812B00D1C3A4DDF80B0EB02ED0D36C8B8423F4C9A40E091FB1A` |

`payload_sha256` (поле в `.json`-отчётах): `00cc04fa46028c1a1b2a67a2600aaf703c26cfad3172fb949473ffb0c8efbff8` — у `a`, `b`, `a1r1`, `a1r2` одинаковый (совпадает с пре-рег AMEND-каноном).

## Байтовая идентичность (побайтово, ReadAllBytes)

- a vs a1r1: identical=True
- a vs a1r2: identical=True
- a1r1 vs a1r2: identical=True

Все три payload (эталон `-a`, мои `a1r1`, `a1r2`) побайтово идентичны (28 943 байта).
⇒ канон == RERUN ×2(эталон) + ×2(моё воспроизведение); канон воспроизведён с нуля.

## Построчная сверка A–F («зарегистрировано → воспроизведено»)

Все значения ниже прочитаны из `reports/surge-d0-20261225-a1r1.payload.json` (моё измерение)
и сверены с `reports/surge-d0-20261225.md` (зарегистрировано).

### A — Parity v4(fixed)≡v2 (отчёт §2)

| метрика | зарегистрировано | воспроизведено (a1r1) | статус |
|---|---|---|---|
| n | 2200 | 2200 | OK |
| EVg | 41.4 | 41.4 | OK |
| mean | 1.645 | 1.645 | OK |
| p5 | −4.77 | −4.77 | OK |
| worst | −7.80 | −7.80 (=−7.8) | OK |
| maxDD | −17.78 | −17.78 | OK |

`parity_bit_equal: true`; все 7 чеков (metrics/eq/trades/trade_geo/pos_counts/costs/audit) `equal=true`.

### B1 — «есть» n1 4sl (отчёт §3, MISMATCH от пре-рег из-за кап+пол ON)

| строка | метрика | зарегистрировано (meas) | воспроизведено | статус |
|---|---|---|---|---|
| k=5 | n / mean / EVg | 1776 / 1.806 / 66.2 | 1776 / 1.806 / 66.2 | OK |
| k=5 | p5 / worst / maxDD / nw | −3.86 / −5.90 / −22.49 / 4.93 | −3.86 / −5.90 / −22.49 / 4.93 | OK |
| k=8 | n / mean / EVg | 3208 / 1.196 / 40.0 | 3208 / 1.196 / 40.0 | OK |
| k=8 | p5 / worst / maxDD / nw | −3.56 / −4.45 / −17.24 / 5.57 | −3.56 / −4.45 / −17.24 / 5.57 | OK |

### C — контроль 8pct с капом (отчёт §3 B2; ветка отозвана)

| строка | метрика | зарегистрировано | воспроизведено | статус |
|---|---|---|---|---|
| n1 k=8 кап | n / mean / worst / maxDD | 3196 / 1.994 / −5.10 / −18.24 | 3196 / 1.994 / −5.10 / −18.24 | OK |
| IC 0.135 k=20 кап | n / mean / worst / maxDD | 10911 / 3.921 / −4.23 / −9.00 | 10911 / 3.921 / −4.23 / −9.00 | OK |

R3-числа (2.321 / 4.692 / worst −1.77) присутствуют **только** как `revoked_ref`
(`n1_k8_8pct_noenforce` n=3447, mean 2.321, worst −4.18; `ic135_k20_8pct_noenforce` n=10888, mean 4.692, worst −1.77)
с пометкой `note: "ветка '8pct' ОТОЗВАНА (R4/AMEND-1): нарушение TP≥2·SL при SL_i>4 %; строки — контроль отчёта"`.
В `.md` эти числа не упоминаются как рабочие (B2 помечена «ветка отозвана; контроль отчёта r4 §2»).
→ требование шага 6 выполнено: R3-8pct числа только revoked, не рабочие.

### D — проходная точка IC 0.135 k=20 4sl и IC 0.117 (отчёт §3 B3/B4)

| строка | метрика | зарегистрировано | воспроизведено | gate | статус |
|---|---|---|---|---|---|
| k_sl=1.5 | n / mean / p5 / worst / maxDD | 10120 / 3.655 / −0.12 / −4.59 / −8.91 | 10120 / 3.655 / −0.12 / −4.59 / −8.91 | false (FAIL worst) | OK |
| k_sl=2.0 | n / mean / EVg / p5 / worst / maxDD | 9863 / 3.635 / 77.1 / −0.17 / −3.00 / −8.95 | 9863 / 3.635 / 77.1 / −0.17 / −3.00 / −8.95 | true (PASS) | OK |
| k_sl=3.0 | n / mean / p5 / worst / maxDD | 9687 / 3.246 / −0.59 / −2.83 / −6.12 | 9687 / 3.246 / −0.59 / −2.83 / −6.12 | true (PASS) | OK |
| IC 0.117 k_sl=1.5 (вне прохода) | mean / p5 / worst / maxDD | 3.323 / −1.00 / −3.90 / −8.01 | 3.323 / −1.00 / −3.90 / −8.01 | false | OK |
| IC 0.117 k_sl=2.0 (вне прохода) | mean / p5 / worst / maxDD | 3.229 / −0.93 / −3.79 / −8.18 | 3.229 / −0.93 / −3.79 / −8.18 | false | OK |
| IC 0.117 k_sl=3.0 (вне прохода) | mean / p5 / worst / maxDD | 2.855 / −1.50 / −2.85 / −7.87 | 2.855 / −1.50 / −2.85 / −7.87 | false | OK |

### E — D_verdict (отчёт §6)

`D_nested_vt.verdict = "vt_option_rejected"`; `val_confirmation.adopt_vt_option = false`;
выбран `(W20, γ0.5, clip0.5, q0.50)`; val: atr+vt 2.242 vs atr-only 3.503 — совпадает.

### F — канон == RERUN ×2 (отчёт §8)

- эталон a/b: SHA256 `F8D92FC6…`, побайтово идентичны — подтверждено (зарегистрировано).
- мои a1r1/a1r2: тот же SHA256, побайтово идентичны эталону — **воспроизведено**.
- `payload_sha256` = `00cc04fa…` совпадает у всех четырёх отчётов.

## pytest

`.\scripts\run.ps1 -m pytest tests\test_surge_judge.py -q` → **12 passed in 0.94s**.
В тест-файле ровно 12 функций `test_*` (parity×7-chk, determinism+n_test=0, TP≥2·SL (вкл. 8pct-кап),
per-trade SL_i, k_sl=0/atr=None→v2, SL-first, gap, short, Σrisk-гейт, вес-кап+пол, vt, param-validation).

## Вердикт

**REPRODUCED.** Канон P0 (AMEND-1, ADR-0052/0050) воспроизведён с нуля двумя независимыми
процессами; payload побайтово идентичен эталону a/b (SHA256 `F8D92FC6…`); все строки A–F
совпали «как зарегистрировано». Ожидаемые MISMATCH-статусы строк (B1/B2 k20/B3/B4 vs пре-рег
R2/R3 без кап+пол) воспроизведены точно (`V_overall = "HAS MISMATCH"`, те же 9 mismatch_rows),
что подтверждает честный вывод волны P0: канон с мандатными кап+пол не равен пре-рег-числам
(последние измерены без ограничений), без подгонки. Дельта по всему канону = 0.
