# VER-20261209-007 — R3: второй транш широты (β-нагрузки к классам + size) (ΣIR²-леджер)

- **Артефакт:** код (`xsec_r3.py`, `scripts/xsec_r3.py`, `configs/xsec_r3.yaml`, `tests/test_xsec_r3.py`),
  канонический прогон R3 (гейт fail-closed 3 бита, отбор в книгу, решение §8: 0 selected → ceiling,
  повтор F2 не запускается)
- **Git SHA:** `2774950` (HEAD до коммита волны; проверка на закоммиченном состоянии после тега — см. Итог)
- **Автор (не проверяет):** оркестратор opencode; **проверяющие:** 2 слепых субагента A1+A2
- **Оркестратор:** opencode
- **Критерии приёмки:** план PLAN-20261209f §5 R3 + §10 (бюджет) + §13.1 (автономия; ETF BLOCKED-for-data);
  пре-рег TRIALS T-20261209-05 (N_trials=5); EXP-20261209-005
- **Пакет контекста:** `reports/xsec-ledger-R3.{json,md}` (канон `RUN-20261210-112728-2774950`,
  payload sha `90975db7fb3b2a639af71c65f561927e46d3c7f28764292a71cddf25b1c35070`) +
  `xsec-ledger-R3-RERUN.{json,md}` (тот же payload sha) + `xsec-ledger-R3-R3-SMOKE.*` (смоук `--no-cpcv`),
  `src/nn_robot/data/xsec_r3.py`, `scripts/xsec_r3.py`, `configs/xsec_r3.yaml`, `tests/test_xsec_r3.py`,
  TRIALS.md T-20261209-05, EXP-20261209-005

## Результат канона (для проверяющих; решение §8)

- Канон `RUN-20261210-112728-2774950`: **`deterministic_payload_sha256` = `90975db7fb3b2a639af71c65f561927e46d3c7f28764292a71cddf25b1c35070`**
  — канон == R3-RERUN байт-в-байт (объявлено; проверяется A1). Смоук `R3-SMOKE --no-cpcv` — тот же вердикт.
- **Список/знаки/пороги зафиксированы пре-рег ДО прогона** (TRIALS T-20261209-05): 5 компонент на frozen-панели
  `a04866cd…` (rate_load −, fx_load +, fut_load +, oil_load +, size_small −), tier liquid, net IR_c @7бп,
  гейт отбора: `|net IR_c|≥0.30` в ОБОИХ (train ∧ val) ∧ ρ̄≤0.15; PASS → повтор F2-гейта, FAIL → честный FAIL + ceiling.
- **Гейт R3 (fail-closed):** биты {n_abs_ge_2=False, avg_selected_ge_030=False, rho_le_015=True (ρ̄ r3-only 0.007642,
  n 1038)} → **verdict FAIL, n_selected=0, projection IR_p=None**.
- Паспорта @7бп (train/val): rate_load −0.102/−0.483; fx_load −0.336/+0.256 (знак-flip); fut_load −0.300/−0.044;
  oil_load −0.203/+0.262 (знак-flip); size_small +0.266/+0.065 (единственный знако-устойчивый; CPCV mean 0.2274,
  npos 4/6, stability_ok=True, но <0.30 в val → не отобран).
- **ρ̄ (report-only):** r3-only 0.007642 (n 1038) / r3+lowturn 0.006169 / r3+6-F2-книга **0.012918** (n_common 151).
- **Бюджет §10:** book recon avg 0.0953333 (rel 0.035 % vs F2, tol 2 %, recon_ok=True); combined n=6 avg 0.0953 →
  IR_p 0.2263 → 2.5 %/кв, required 0.3462, gap 263.2 %, target_met=False; 14-position target avg 0.3332.
- Покрытие: fx_load val 254/412 (плоские USD-окна → NaN), регистрируется как честная причина; ETF BLOCKED-for-data.
- **Решение:** повтор F2-гейта НЕ запускается (0 компонент вошло — книга осталась 6-компонентной F2); ceiling:
  R1/R3/R4 — все учебные ручки плана измерены и исчерпаны; следующее — F4 (GPU cost-aware ранкер). Аудит
  `n_test_days_read_but_never_used=412` (test никогда в статистиках). Полный pytest 1711 passed exit 0 (1698+13).
- **Статус:** PENDING (волны ниже заполняются слепыми субагентами).

## Волна 1 — воспроизведение и корректность (reduced-scope 2/2, решение владельца 2026-12-06)

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A1 | Независимое воспроизведение с нуля (байт-детерминизм, 1-в-1 числа отчёта, test не в статистиках) | **PASS** | Fresh-репро `R3-A1REPRO` (`.\scripts\run.ps1 scripts\xsec_r3.py --run-id R3-A1REPRO`, exit 0; отчёты `reports/xsec-ledger-R3-R3-A1REPRO.{json,md}`): **payload sha `90975db7fb3b2a639af71c65f561927e46d3c7f28764292a71cddf25b1c35070` == канон == RERUN == A1REPRO** (stable-dict canon==mine True, 0 несовпадений по ключам; только meta различаются). Ключевые точки 1-в-1 (до последней цифры): гейт-биты {n_abs_ge_2:false, avg_selected_ge_030:false, rho_le_015:true}, n_selected=0, abs_ge_030=[], verdict FAIL, projection IR_p null; паспорта @7бп train/val rate_load −0.102/−0.4828, fx_load −0.3361/+0.2558, fut_load −0.3005/−0.044, oil_load −0.2028/+0.2615, size_small +0.266/+0.0648 (CPCV 0.2274, 4/6); ρ̄ r3-only 0.007642 (1038) / +lowturn 0.006169 / +6-F2-книга 0.012918 (151); бюджет book_recon 0.09533333333333333 rel 0.03497726477789052 % ok=True; combined IR_p 0.2263 → 2.5 %/кв, required 0.3462, gap 263.2 %, target_met=False; existing_book n=6 required 0.34624808773479165; coverage fx_load val 254/412; audit 412. PIT: `_rate_beta_series` (`xsec_families.py:165-179`) `.shift(1)`, `xsec_r3.py:191` proxy reindex, `:169-175` pct_change→reindex (NaN вне истории прокси), z sd=0→NaN (`:43-53`), `fut_basket_return` EW front 2019+ (`:229+`). pytest `test_xsec_r3.py` **13 passed exit 0**. frozen-панель sha `a04866cda044…` не изменена; канон не перезаписан; ничего не коммитил |
| A2 | Слепой пре-рег/конструкций/PIT/детерминизм/гейт-формул аудит против TRIALS T-20261209-05 (не видит вердикта) | **PASS** | Дизайн честный, гейт fail-closed совпадает с пре-регом; **независимое применение гейта к паспортам 1-в-1 даёт те же биты**. 5 сигналов, знаки встроены в конструкцию (`xsec_r3.py:320`; TRIALS.md:1353; EXP §2, N_trials=5), пост-хок-поиска нет. PIT: cov/var 126/63 ≤ t + `.shift(1)` (`xsec_families.py:165-179`), z 20/12 sd=0→NaN (:43-53), size константа без z (:59-84), coverage-holes → NaN + coverage_report (fx_load val 254/412, `xsec_r3.py:381-394`); PIT-тест в комплекте. Гейт `r3_selection:327-343` — SIGNED ≥+0.30 в ОБОИХ сегментах (модуль не переворачивается), `r3_gate:359-378` — 3 бита, None→False, PASS ⇔ все; пересчёт на net_ir@7бп: rate −0.102/−0.483, fx −0.336/+0.256 (flip), fut −0.301/−0.044, oil −0.203/+0.262 (flip), size +0.266/+0.065 → **0 отобрано**, projection n=0 → ir_p null (не выдумано); отчёт совпадает (`xsec-ledger-R3.json:2516-2542,2820-2828`). Бюджет `ir_p=IR_c·sqrt(n/(1+(n−1)ρ̄))`, `required_avg_ir`, `budget_audit` (`xsec_ledger.py:204-257`): combined n=6 avg 0.0953 → IR_p 0.2263 ✓ 2.5 %/кв, required 0.3462, gap 263 %, target_met false; book_recon 0.095333 rel 0.035 % tol 2 % ok=true; двойного счёта нет (combined = book_vals + sel(пусто), `scripts/xsec_r3.py:437-451`). Test: `evaluate_signal` итерирует только (train,val) (`xsec_eval.py:422-426,441,483-485`), audit 412. Детерминизм: pure/no-RNG, stable-key payload (`scripts:511-514`), канон==RERUN байт-в-байт, sha `90975db7…`; pytest 13 passed. **2 LOW не материальны** (audit-бит — отчётный счётчик, не assert, но test исключён по конструкции; ISSUESIZE — снапшот-константа, зарегистрирована пре-рег F1a) — приняты задокументированно; код после вердиктов не менялся |

## Итог

- **VER-20261209-007 ЗАКРЫТ: 2/2 PASS** (reduced-scope, решение владельца 2026-12-06).
- **A1 PASS** — независимый byte-repro с нуля: payload sha `90975db7…` идентичен в каноне, RERUN и fresh-прогоне
  `R3-A1REPRO` (0 несовпадений по stable-dict); гейт-биты/n_selected/паспорта/ρ̄/бюджет/audit 412/coverage 254/412
  1-в-1 до последней цифры; PIT подтверждён (`.shift(1)`, proxy reindex, NaN-не-fill); `test_xsec_r3.py` 13 passed
  exit 0; frozen-панель `a04866cd…` не изменена; коммитов не делал.
- **A2 PASS** — слепое ревью дизайна: 5 компонент/знаки 1-в-1 с пре-регом T-20261209-05, знак встроен в конструкцию,
  гейт fail-closed и строгий (SIGNED ≥+0.30 в обоих, модуль не переворачивается, None→False), независимое
  применение гейта даёт 0 отобранных (projection IR_p null — не выдумано), PIT без lookahead, детерминизм pure/
  no-RNG, бюджет без двойного счёта, test никогда в статистиках (audit 412); 2 LOW не материальны (приняты
  задокументированно; код после вердиктов не менялся).
- **Вердикт волны:** FAIL честный — 0 selected (ни одна из 5 β/size-компонент не достигла |net IR_c|≥0.30 в обоих;
  fx/oil — знак-flip, rate/fut — отрицательные, size_small +0.266/+0.065 знако-устойчив, но <0.30 в val).
  **Повтор F2-гейта НЕ запускается** (0 компонент вошло — книга осталась 6-компонентной F2). **Ceiling: R1/R3/R4 —
  все учебные ручки плана измерены и исчерпаны**; единственная германтичная дверь — F4 (GPU cost-aware ранкер на
  текущих 6 компонентах, гейт Δ≥+0.10); F5 — только при OOF IR_p ≥0.80 ∧ CI LB ≥0.55. test не читался
  (audit 412); цель/риск/сплит не менялись; живая торговля запрещена.
- **Волна:** EXP-20261209-005; TRIALS T-20261209-05 → выполнено (FAIL); STATE (обновление-8)/journal/NEXT обновлены;
  из коммита волны исключены пре-фиксные `xsec-book-F2-F2-RERUN.*`/`xsec-book-F2-F2-SMOKE.*` (F2, payload 4b5c1d57).

> Вердикт без доказательств недействителен. Автор артефакта не может быть проверяющим.
