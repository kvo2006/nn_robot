# VER-20261228-015 CAND4 — A2 ревью обёртки/контракта

Дата: 2026-12-28. Слепое ревью кода/контракта кандидата-4 SURGE-3 (без обмена с A1).
Ревью ТОЛЬКО против пре-рега T-20261228-110 и frozen-контрактов. Ничего не модифицировано.

## Вердикт: **PASS** — 0 BLOCKER, 0 HIGH, 0 MEDIUM, 2 LOW (информационные, прецеденты cand3)

## Находки

### LOW-1 | `scripts/diag/surge_cand4_mlp70_score_20261228.py:51-65` | абсолютный путь в провенансе скора
`prov["frozen_source"] = str(pathlib.Path(a.frozen))` — абсолютный путь источника хранится в провенансе и **входит в
вход `payload_sha256`** (payload_sha считается по `json.dumps(prov,...)`, строка 63-64). Не секрет, результаты не
затрагивает; A1 воспроизвёл `7f1571d2…` байт-в-байт на этой машине. Замечание к тексту EXP-007 §5 п.4 («вне
payload_sha256»): фактически `frozen_source` ВНУТРИ входа payload_sha — на другой машине путь иной → payload_sha
скора разойдётся (кросс-машинная байт-воспроизводимость скора машино-зависима). Прецедент cand3. Исправление —
низкий приоритет (нормализовать путь или исключить из payload_sha).

### LOW-2 | `docs/experiments/EXP-20261228-007-cand4-mlp70-fail.md:96-97` | уточнение по H/wall — для кандидата-4 расхождения НЕТ
Заметка EXP §5 п.3 «H=24/wall_cap=48 (не «H8/2H» из пре-рега)» — перенос из прецедента cand3 (EXP-005 §5). Для
канона T-110 сам пре-рег заявляет ровно frozen-значения: «судья v5 (signed, SL=ATR·2.0/floor 2 %, TP=4·SL, H24,
wall 48, warmup 60)» (TRIALS.md:4944) ≡ фактические `s0.H_CANON=24`/`WALL_CANON=48` (surge_d0_20261224.py:79) и
вызов батареи `_run_judge` (surge_cand2_accept_20261228.py:358-363). **Пре-рег Т-110 с фактическим НЕ расходится.**

## Соответствие пре-регу T-110 (протокол/вороны/запреты)

Wrapper `scripts/diag/surge_cand4_mlp70_accept_20261228.py` — побайт-копия обёртки кандидата-3
(`git diff --no-index surge_cand3_gbdt70_accept_20261228.py surge_cand4_mlp70_accept_20261228.py`): изменены ТОЛЬКО
докстрока/заголовки, `DEF_NPZ`, константы `EXP`/`TKT`, `report["experiment"]`/`report["pre_reg_ticket"]`, `--out`
default. Вызов frozen-батареи байт-идентичен cand3:
`b.run_experiment(score_path=a.score, n_workers=a.n_workers, use_pool=True, placebo_n=a.placebo_n, sl_fill=a.sl_fill)`
(cand4:102-103 ≡ cand3:97-98). **Ни один параметр по умолчанию не изменён** (sl_fill="worst", placebo_n=b.PLACEBO_N=128).

Frozen-батарея run_experiment подтверждает все вороны пре-рега:
- k∈{4,5}, q∈{0.85,0.88,0.90}, dec 0.65, floor −2 %, mask both (surge_cand2_accept_20261228.py:89-99,146-157);
- судья v5 signed, SL=max(2 %, k_sl·ATR20 k_sl=2.0), TP=4·SL, H24/wall48, warmup 60, risk_sum_cap=0.05, cluster
  (батарея:358-363);
- gate/inner/NEXT — evaluate_margin (батарея:712-757) = пре-рег п.4945-4947 (mean≥3.0, p5≥−3.0, worst≥−3.0,
  maxDD≥−10, CI LB>0, placebo≤0.05, n≥100 | worst≥−2.5, cost≤0.27, val-mean≥3.0, by-year≥5/7 | PBO≤0.2,
  kf∈{4,5}, FDR≤0.10, placebo n≥100, month-block≤0.05, cluster, conc_ok, stress20≥2.7∧n≥100, **n_test=0**) —
  все ключи совпали 1:1;
- cost-стресс STRESS_PER_SIDE=(7.25,10,15,20,25) (батарея:124), nested-k 4 фолда q=0.85 (батарея:653,93,826-834),
  SL worst-fill default (батарея:772,918), капы name≤20 %/sector≤30 % (батарея:120-121).

Скор-сборка (`surge_cand4_mlp70_score_20261228.py:45-49`): `G = np.asarray(frozen["mlp70"], dtype=np.float64)` —
**без трансформаций/инверсий/сдвигов** (знак/конвикшен — только текстовые метаданные prov, строка 54), shape
(20087,153) валидируется. Диск: shape (20087,153), finite 1 117 419, mean −0.061093, share>0 0.260756 ≡ EXP-007 §1.
Тест `tests/test_surge_cand4_20261228.py:59-69` дополнительно assert'ит побайтно G ≡ frozen mlp70 (значения и
NaN-маска).

Запреты пре-рега соблюдены:
- `test` не читается: батарея d1=VAL_END_TS 2025-04-23 (батарея:128,791); судья v5 считает
  `n_test_in_aggregates` по слотам > VAL_END (surge_judge_v5.py:461-465) и `_run_judge` жёстко assert'ит ==0
  (батарея:368); отчёт: canon==RERUN payload `c2250222…`, audit n_test=0, n_test_days=0, n_test_read: 0 (md строка 3);
- frozen не тронуты: `git status` — surge_cand2_accept_20261228.py / surge_judge_v5.py / surge_d0_20261224.py /
  reports/surge-p2-20261225-real-b.S.npz / df-c1 **не изменены**; скрипты единственно читают (np.load; df-c1 —
  `np.memmap(mode="r")`, батарея:185) и пишут только в out/score-файлы;
- никакого нового обучения; deployment строго по правилу nested-k (fallback 4), без post-hoc отбора клеток
  (батарея:834-836).

## Заключение

Обёртка кандидата-4 есть точная копия обёртки кандидата-3 (только метаданные/score), вызывающая тот же frozen
freezed `run_experiment` батареи кандидата-2 с байт-идентичными параметрами; скор G записывается из frozen mlp70
без каких-либо преобразований; test не читается (жуют два независимых аудита + assert); frozen-неприкосновенность
подтверждена git status. Пре-рег T-110 с фактическим исполнением по всем воронам/запретам совпадает. Находки —
2 LOW (провенанс-путь и уточнение к EXP), ни одна не влияет на честность FAIL-результата.
