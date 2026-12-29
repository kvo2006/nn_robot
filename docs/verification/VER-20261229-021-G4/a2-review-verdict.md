# A2 — ревью кода против спецификации: G4 screen + M3 + AMEND adjusted (вердикт: PASS)

- **Дата:** 2026-12-29 · **Сессия субагента:** ses_d3e6f5037ffe2NWU1m1ViPpNIq (raw), ses_d3e07f6c5ffduJS2GGZ70Q7V9k (AMEND)
- **Объект:** `scripts/diag/surge_g4_screen_20261229.py`, `scripts/diag/surge_g4_m3_futures_20261229.py`, `scripts/diag/surge_g4_m1_adjusted_20261229.py`, `tests/test_surge_g4_{screen,m3_futures,m1_adjusted}.py`, `reports/g4-*.20261229.{json,md}`
- **Спецификация:** `docs/experiments/TRIALS.md` (пре-рег T-20261229-116 `bedaeaa` + AMEND G4-1 `5a01c84`), `docs/research/PLAN-20261229-goal3.md` §3/§4/§4a.

## Чек-лист

| № | Пункт | Вердикт | file:line / доказательство |
|---|---|---:|---|
| 1 | Маска G3 и restrict shortable применены к каждому варианту | PASS | `g4_screen.py:315-316` (mask_score_events → restrict_columns), whitelist `1557d99c…` сверен |
| 2 | Z-стандартизация только train (d_ex ≤ 2023-09-12); PIT `declared ≤ слот` | PASS | `g4_screen.py:416,433`; `m1_adjusted.py:170` |
| 3 | AMEND: коррекция дивидендов корректна (ex = первый панельный день после last_buy; add-back от ex_rank; NaN сохранены; assert mask_nan_preserved) | PASS | `m1_adjusted.py:145,162-172,185-209`, тест `test_surge_g4_m1_adjusted.py:138-156` |
| 4 | Планка и вердикт по формуле AMEND | PASS | `g4_screen.py:238-245` plank_verdict: `(EV≥base×1.15 И EV≥30) ИЛИ EV≥60` ∧ годы≥5/7 ∧ FDR BH≤0.10 |
| 5 | EV_base меряется на той же (adjusted) панели | PASS | `m1_adjusted.py:296-297` measure(Gr_base, panel_adj) — сравнимость планки |
| 6 | Заповедник не читается (n_test=0, panel ≤ 2025-04-23) | PASS | assert `audit_panel` `g4_screen.py:315-320`; `VAL_END_TS=2025-04-23` `cand2_accept:128`; отчёт n_test_read=0 |
| 7 | Воспроизводимость (payload детерминирован, sha, seed) | PASS | payload `7bcba095…` (raw), `d17a7b87…` (adj) **пересчитан = MATCH**; seed 20261229; git `5a01c847…` |
| 8 | Пересчитывается именно семья M1 (4 варианта), M3–M10 не пересчитываются | PASS | `m1_adjusted.py:103-108` VARIANTS = 4 M1; обоснование AMEND: TRIALS:5481-5482 (не ex-дата-стратегии, проиграли ≥7.5–102 бп) |
| 9 | Тесты артефакта в быстром гейте, синтетические | PASS | `tests/test_surge_g4_*.py` 22+10+10, в `scripts/test_fast.ps1` |

## Кавеаты (не блокеры)

- ex-день add-back — по **глобальным** панельным дням (side='right'), окна M1 — по per-name дням (side='left'+1); при `last_buy_date` = неторговый день расход 1 день (спека требует side='right'; parity подтверждена — на числа не влияет).
- `per_year_net_bp` в `hg_d3_metrics` хранится в долях (5 бп гранулярность) — минор.
- PIT-гейт `declared ≤ слот` в add-back избыточен при declared<ex, но соответствует AMEND.

## Итог

**PASS** — блокеров нет, 9/9 пунктов; вердикт **FAIL** (ни один M1 на adjusted не прошёл планку: M1a_l 4/7 лет <5, EV 8.3 бп ≪ 30) честный по формуле.
