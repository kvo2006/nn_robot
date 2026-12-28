# VER-20261227-007-S5 — A2: ревью кода против спецификации

**Артефакт:** `scripts/diag/surge_s5_meta_20261227.py` (+ `tests/test_surge_s5_meta_20261227.py`)
**Задача/план:** T-20261227-103, SURGE-3 (PLAN-20261227x), шаг S5 (meta) лестницы обучаемости (ADR-0064)
**Вердикт A2:** **PASS** (BLOCKER 0 · HIGH 0 · MED 0 · LOW 2)
**Дата:** 2026-12-28 · **Режим:** слепой (другие вердикты не читались; a1-repro — пропущен по инструкции)

Спецификация: `docs/decisions/ADR-0064-learnability-based-decomposition.md` (S5 — планка AUC ≥ 0.55 ∧ EV > 0;
«решается» — только по обученной модели), `docs/experiments/TRIALS.md` → `### T-20261227-103` (пре-рег B-таблица,
строка S5: `meta_8`≡`tp_before_sl_8`, AUC ≥ 0.55 ∧ EV фильтра > 0), `docs/research/PLAN-20261227x-surge3.md:117`.
Эталоны каркаса (verbatim-реюзы): `surge_s1_volnext_20261227.py`, `surge_s2_inplay_20261227.py`,
`surge_d0_20261224.py`, `src/nn_robot/data/hg_d2h1_features.py`.

## Заключение по provenance ret_net_h24 — **подтверждено (claims TRUE)**

Проверено прямо в билдере фич:
- `hg_d2h1_features.py:194` — `COST_BP_RT = 14.5` (константа, нет val/test в происхождении).
- `hg_d2h1_features.py:811-812` — `out[f"ret_net_h{hh}"] = fwd - COST_BP_RT / 1e4` ⇒ **`ret_net_h24` в df-h1/df-c1
  уже «net» 14.5 бп RT** (форвардный own-24h close-to-close минус издержки).
Следствие (честно задокументировано в артефакте `s5:5-14, 47, 333-339`): пре-рег метка
`1[ret_net_h24 − 0.00145 > 0]` экономически = «gross 24h-возврат > 29 бп». Формула пре-рега не менялась,
подгонки порога нет. Код строит метку ровно по этой формуле. **Утверждение не ложно** (не HIGH/BLOCKER).

## Таблица проверок (check · file:line · результат)

| # | Проверка | file:line | Результат |
|---|---|---|---|
| 1 | **Метка PIT:** `meta = 1[ret_net_h24 − 0.00145 > 0]`; rt_cost = 2×7.25 бп константа | `s5:70-72, 115-126` | PASS — RT_COST = 0.00145 const; `y[fin] = (r24 − RT_COST > 0)` |
| 2 | **Provenance:** `ret_net_h24` уже net 14.5 бп RT | `hg_d2h1_features.py:194, 811-812` + `s5:9-14, 47` | PASS — клейм подтверждён в билдере (прямая NET-вычитал, см. выше) |
| 3 | **NaN-обработка** метки | `s5:122-125` | PASS — y=NaN на не-конечных r24; строки исключаются маской `fin` из обучения и OOF |
| 4 | **meta_8 ≡ tp_before_sl_8 на 100 %** + своя построенная метка | `s5:129-143, 16-17` | PASS — assert по содержимому И по NaN-маске (100 % = `n_finite==n_equal`); S5 строит свою метку (`build_meta_label`), `meta_8` не используется |
| 5 | **70 фич = base62 + cal8** (реюз верный) | `s5:106-108` → `s1:89-93` | PASS — `[c for c in fn if grp[c] in ("base","cal")]`, assert len==70; канон base 62 / cal 8 |
| 6 | **Train-only стандартизация** | `s5:228` → `s1:185-191` | PASS — med/mu/sd по `is_train & fin` (без val/test) |
| 7 | **CV:** 8 purged WFCV verbatim `build_folds` (purge 8/embargo 24, c=[0,146,…,1167]), фолд 0 warm-up, OOF 1..7 | `s5:238, 245-259` → `s1:119-158, 161-178` | PASS — импорт из S1 (тот же `build_folds`, verbatim r1; тест `test_build_folds_verbatim_r1` сверяет trainmask/evalmask с r1); канон c-boundaries совпадают; warm-up пропущен |
| 8 | **Val-конвенция = S1/S2** (final fit на train, early-stop хвост 15 %) | `s5:289-294, 188-198` | PASS — cut 85 %, fit_all/stop_all, predict на val; **нет per-name индексного сплита** (фолды slot-уровень, применены ко всем именам слота) ⇒ MED не ставится |
| 9 | **AUC pooled OOF** — Mann–Whitney по строкам | `s5:271, 260` → `s2:136-148` | PASS — `auc_binary` verbatim из S2 (Wilcoxon–Mann–Whitney, rankdata) |
| 10 | **EV ф фильтра**: per-slot top-3 по P(meta), EV = mean(r24 − 0.00145), бп; OOF + val по годам; n_trades | `s5:150-173, 272-297, 277-286, 301-311` | PASS (LOW 1 — см. ниже) — стабильная сортировка, бп конверсия, объединение сделок, знаменатель согласован (`n_trades` = Σ min(k, размер слота)) |
| 11 | **База EV честно** (в т.ч. отрицательная) | `s5:176-181, 274, 298` | PASS — база reported всегда (канон: OOF +16.56 / val −46.54 бп; improvement считается) |
| 12 | **Детерминизм/честность:** seed, n_jobs=1, early-stop ctor, payload без generated_utc/elapsed_s, канон==RERUN, вердикт без пост-hoc тюнинга | `s5:62, 76-81, 188-198, 447-451, 313-324` | PASS — seed 20261227; n_jobs=1; `early_stopping_rounds` в ctor + `eval_set` в fit = корректно для установленного xgboost 3.4.1 (`requirements.lock.txt:78`); канон==RERUN: payload `-a`/`-b` **байт-идентичны** (сверено); BAR пре-рег, `auc_ok = auc >= 0.55` жёстко, тюнинга порога нет (LOW 2 — см. ниже). |
| 13 | **Тесты:** лёгкие якоря с допуском; heavy — NNR_HEAVY=1 skip; нет ослабленных assert | `tests/test_surge_s5_meta_20261227.py:66-168, 174-204` | PASS — см. pytest ниже |

## Замечания (severity)

- **BLOCKER: 0**
- **HIGH: 0**
- **MED: 0**
- **LOW 1 (EV-фильтр, `s5:150-173, 154`):** пре-рег в тексте артефакта/плана говорит «per-slot top-3 имён»;
  реализация берёт `min(k, число строк в слоте)` (не исключает слоты с <3 конечными именами). Поведение
  задокументировано в докстринге («или меньше, если в слоте < k строк»), детерминировано и **согласовано со
  знаменателем** (n_trades = Σ выбранных). Практический эффект на часовых слотах (153 имени) пренебрежимо мал.
  Рекомендация: зафиксировать «top-3 (или меньше)» в пре-рег формулировке при следующем касании.
- **LOW 2 (контроль payload_sha256, `s5:447-458`):** hash считается по `json.dumps(... sort_keys=True)` **без
  indent**, а payload-файл пишется с `indent=2` ⇒ прямое хеширование файла не воспроизводит поле
  `payload_sha256` (воспроизводимо только повторным тем же вызовом dumps). Паттерн идентичен S1/S2 и не влияет
  на канон==RERUN (файлы-пейлоады байт-идентичны — проверено), поэтому только LOW/инфо.

## Сверка отчёта канона (числа — не ground truth, но консистентны с кодом и вердиктом)

Canonical `reports/surge-s5-20261227-a.json` (payload_sha `950c7576…`; рабочий tree чист после полного
прочтения/восстановления): audit val_day_min 2024-06-04 / max 2025-04-23, n_rows_day_gt_VAL_END = 0, n_test = 0;
meta8_eq_tp8 equal=true (n 1 197 105 == 1 197 105); folds c=[0,146,…,1167]; OOF auc 0.4724 (< 0.55 ✗), EV_filt
OOF +9.11 (>0 ✓), база OOF +16.56 (честно positive, improvement −7.45); val auc 0.5217, EV_filt val −30.52 (✗),
база val −46.54 (честно negative); val по годам: 2024 −64.21 (✗ EV ≤ 0), 2025 +22.18 (✓) → val_years_ok=False;
verdict = **«НЕ решается»** — соответствует пре-рег планке (auc_oof_ok=false, ev_filt_val_ok=false). Вердикт
вынесен ТОЛЬКО по обученной модели (OOF/val), без пост-hoc тюнинга.

## pytest (лёгкий гейт, как в задании)

Команда: `.\scripts\run.ps1 -m pytest tests/test_surge_s5_meta_20261227.py -q -k "not heavy"`
Результат: **10 passed, 2 skipped** (~7 с). 2 skipped = heavy-тесты (`canon_rerun_payload_byte_identical`,
`s5_metrics_and_verdict`) — требуют `NNR_HEAVY=1` + наличия отчётов (ожидаемо, `ADR-0043`).

## Воспроизводимость (самопрогон, без права трогать артефакт)

Само-прогон кода на `--device cpu` дал те же числа (auc/base/EV/n_trades и вердикт «НЕ решается») с тем же
payload-содержимым (кроме поля `params.device`, из-за явного `--device cpu`; ожидаемо). Канонические файлы `-a`
были восстановлены из git (`git checkout`) — рабочий tree чист, никаких правок артефакта/тестов/данных не
внесено, коммитов нет.

## Вывод

Код соответствует спецификации: метка PIT-чистая (rt_cost константный, provenance net-вычитания подтверждён —
`hg_d2h1_features.py:194,811-812`), 70 фич и стандартизация реюзом S1, CV verbatim r1/S1/S2 без per-name сплита,
метрики согласованы со спецификацией, детерминизм и честность вердикта подтверждены (канон==RERUN byte-identical).
Ни одного блокера/среднего дефекта. **PASS.**
