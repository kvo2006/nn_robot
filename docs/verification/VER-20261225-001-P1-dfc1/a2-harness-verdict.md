# A2 (волна 1, артефакт 2) — ревью кода/логики абляционного харнесса P1 против AMEND-3

Объект: `scripts/diag/surge_p1_20261225.py`, `tests/test_surge_p1.py`, потребление
`src/nn_robot/data/surge_c1_features.py`/`scripts/diag/surge_dfc1_20261225.py` (только маппинг
колонок → группы). Спецификация: AMEND-3 (`docs/experiments/TRIALS.md` §3993–4009) + пре-рег P1 (§3890–3898).
Расчётные проверки — в `.tmp/ver-p1-a2/` (`audit_contract.py`, `audit_boot.py`, `pytest_p1.out`).

## Пункты (PASS/FAIL/недоступно)

1. **Контракт колонок — PASS** (гэп обороны D1): 103 колонки, первые 62 byte==df-h1; каждая ровно в одной
   группе {base 62, micro 20, cross 13, cal 8}; ассемблер ловит дубли/несовпадение групп жёстко
   (`surge_dfc1_20261225.py:158-163`); раннер тихо кладёт отсутствующую колонку в `'other'`
   (`surge_p1_20261225.py:266`) — на реальном артефакте `'other'` пуст.
2. **Метрика IC — PASS** (численно на реальных данных): `_zs`/`_xrank`/`rank_ic` побайтово те же, что в
   каноне P0 (`surge_d0_20261224.py`); таблица λ→IC {0.0983/0.1171/0.1353/0.1707/0.204} — p1 == d0 == CANON
   5/5; LAMBDA=0.10, MIN_NAMES=20, orc=rank_pct_h8, ret24=ret_net_h24.
3. **Purged WFCV 8 — PASS**: relabel split→train; fold0 warm-up исключён (`:294`); purge хвоста train +
   embargo головы eval обе стороны границы (`hg_d3_cv.py:203-218`); train/eval дизъюнктны; без RNG/страт.
4. **Imputation — PASS**: медиана только по train-фолду; impute(standardize=False); признак read-only memmap.
5. **Bootstrap — PASS**: ресэмплятся фолды (не строки), B=1000, seed=20261225 (`:105`), percentile [2.5,97.5];
   CI совпал с ручным счётом на fold-дельтах.
6. **Вердикты и гейт — PASS**: PASS = ΔIC ≥ 0.01 ∧ CI∌0; DROP = ΔIC < 0.01; FAIL_CI = ΔIC ≥ 0.01 ∧ CI∋0;
   G2 = IC(full) ≥ 0.135; детерминированы от чисел, без подгонки.
7. **Детерминизм/RERUN — PASS** (+D2): payload без generated_utc/elapsed/fit_time; RNG только
   `default_rng(seed)` в bootstrap; `compare_runs` пишет флаги, но не падает при расхождении (`:860-895`,
   main всегда `return 0`) — факт RERUN байт-идентичен, дефект оберегающий.
8. **Безопасность данных — PASS**: guard день > VAL_END → AssertionError (`:228-232`); n_test=0;
   `data/raw/forward` не читается.
9. **Тесты — PASS 12/12** (7.39 с): rank_ic-формула, blend/NaN-маска, group_verdict, purged-CV маски,
   impute median-fill, ΔIC=0 ∧ CI∋0 для тождественных конфигов, детерминизм, noise-DROP + positive control,
   no-test guard + dtype из manifest.

## Итог

- **Блокеры: нет. Все 9 пунктов PASS** (п.1 с гэпом D1, п.7 с дефектом D2).
- **Дефекты (некритичные):** D1 — тихая ветвь `'other'`; D2 — отсутствие fail-fast при расхождении RERUN;
  D3 — тестовые пробелы (`compare_runs`, `_payload`, fail-fast по колонкам, невырожденный bootstrap).
- **Рекомендация:** закрыть D1–D3 харденингом в бюджете следующей волны (P2) — не меняют вывод FAIL.
- Дата/подпись: дата 2026-12-25, агент A2 (VER-пара артефакта 2).
