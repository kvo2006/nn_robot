# Короткий промпт для модели (SURGE-2 / TANDEM; PLAN-20261226w, 2026-12-26)

- План: `docs/research/PLAN-20261226w-surge2-tandem.md` (рев. 1). Структура: §4 (каскад G0 → E1–E5 → C1/C2).
- Числа-основание: `reports/probe-plan-20261226.md` (payload `64250279d5aaac66290c7a4130be32e195872997f6d6bc4f41eb6c0728e13b63`),
  воспроизведение: `python scripts/diag/probe_plan_20261226.py`.
- ADR-0054 — **предложено** (метрика решения EV@k; blend-IC не ворота; барьерные метки судьи). ADR-0044/0049–0053 в силе.

## Промпт (для запуска)

```text
Работай без вопросов владельцу. Читай docs/STATE.md, затем PLAN-20261226w-surge2-tandem.md (рев.1) и ADR-0054.
Основание — reports/probe-plan-20261226.md (payload 64250279…); test НЕ читать (n_test=0, ADR-0044).
Ветка wip/lp-net. Сплит train ≤2023-09-12 / val ≤2025-04-23 (VAL_END) / test ≥2025-04-24. Судья judge v4 read-only,
геометрия заморожена: SL_i=max(2 %, k_sl·ATR20_i), TP_i=4·SL_i, k=20, k_sl=2, w_i=min(nav/k,1.5 %/SL_i),
Σrisk ≤5 %·nav, пол f_i 0.10 %, signed=True. Живая торговля запрещена. Субагентов ≤2 одновременно.

ЧТО ИЗМЕРЯТЬ (главное изменение против P2/P3):
- Ворота — EV@20 (прокси судьи v4 на OOF: top-20 по |s−mean_slot|, знак=знак(s−mean_slot), payoff=sign·ret_net_h24 −14.5 бп).
  Проходная точка R3/R4 = EV@20 47.9 бп (≡ сырой IC смеси z(n1)+0.10·z(orc) = 0.1353; книга 4.399/−0.02/−0.53/−7.34).
- Диагностика — IC_raw: per-slot ранговый Pearson (_rank_ic_raw, min_names=20, ret_net_h24), БЕЗ оракула.
- Blend-IC (z(S)+λ·z(orc)) воротами быть не может: n1 сам даёт 0.1353 ≥ 0.135, m0b70 0.2331 — артефакт (сырой 0.0214).
- База сейчас: n1 EV@20 +13.2 / gbdt70 +20.9 / stack70 +20.8 / rv_1m +20.5 / оракул +269.9; цель ≥47.9.

ВОЛНЫ (каждая заканчивается числом; GPU-волны безусловны; FAIL не останавливает):
Q0 (CPU ≤0.5 д) — ADR-0054 в силу; единый оценщик EV@k + IC_raw; переоценка OOF n1/gbdt70/stack70/m0b70 + книга
   judge v4; тест-гард «blend-IC не ворота»; канон==RERUN ×2; EXP/VER 2/2.
Q1 (CPU ≤0.5 д) — df-d1 метки судьи: sl_i=max(2 %, k_sl·ATR20_i), tp_i=4·sl_i, H=24 own-бара, вход delay-7,
   SL-first, gap-fill → y_b4sl∈{−1,+1,0}, y_R (TP +4R / SL −1R / timeout clip(ret_H/sl_i,−1,4)), y_mag=1[|ret24|≥4 %];
   QA: P(TP-first | r≥+4 %)∈[0.70,0.80], timeout [0.28,0.45]; сверка с barrier_outcome_24; тест «нет будущего»; n_test=0.
Q2 (CPU ≤1.5 д) — признаки B1 path-shape, B2 1m trigger-anatomy (118 имён + маска покрытия), B3 cross-asset 5m/15m/1h
   (Si/RTS, USD/CNY, IMOEX, breadth), B4 kNN-аналог PIT (k=200, expanding, embargo 24), B5 premium/asym (up/down var,
   max_1h_ret, rv_5/rv_60); абляция блоков ОДНОЙ моделью E1 (WFCV 8): принять блок только при ΔEV@20 CI ∌0
   или ΔIC_raw ≥ +0.01 CI ∌0; иначе блок отброшен числом.
Q3 (GPU ≤6 ч) — E1 GBDT-listwise (group=slot, relevance=y_R, вес 1+|y_R|), E2 MLP-listwise с внутрислотовой
   нормировкой (pairwise-CE по слоту + мульти-таск: знак/ y_R Huber / y_mag BCE / pinball), E4 kNN-аналог;
   обучение на строках гейта (rank(rv_1m)≥0.8 ∨ rank(amihud)≥0.8, доля 32.6 %) + контроль «на всех»;
   вложенный hp (train-часть fold 1), 5 сидов, fp32, канон==RERUN ×2. Ворота G1: EV@20 ≥28.0 ∧ IC_raw ≥0.085 ∧ Δ(gbdt70) CI∌0.
Q4 (GPU ≤6 ч) — E3 sequence (Mamba/GRU 24–120 баров, каналы нормируются ПО СЛОТУ на каждом шаге, asset embedding,
   loss ТОЛЬКО group-softmax по слоту — лечит коллапс P3 в per-slot level), E5 специалисты (rule, factor-residual,
   раздельные long/short головы), C1 комбайнер (равный ранк-средний по слоту; изотоника P(TP-first);
   EV_i=p_i·TP_i−(1−p_i)·SL_i; мягкий роутер час×вола×тренд только при CI∌0), C2 абстенция (|EV_i|<cost+δ → 0).
   Ворота G2: EV@20 ≥36.0 ∧ IC_raw ≥0.100 ∧ by-year ≥5/7.
Q5 (CPU ≤1 д) — OOF-книги judge v4 (4sl, k=8/20, nested k_sl∈{1.5,2,3}, vt/hour/δ), полный отчёт T-20261217-54
   (placebo ≥100, FDR, PBO/CPCV, by-year, стресс, cost drag ≤0.30 %, missed ≤1 %, тариф 10 бп).
   Ворота G3: EV@20 ≥47.9 ∧ IC_raw ≥0.135 ∧ T-20261217-54.
Q6 (≤0.5 д) — freeze + ОДИН test только при G3 (ADR-0044); иначе test не сжигать, FAIL-число в отчёт.

ЗАПРЕТЫ: pooled-цели/скор-уровень слота; MSE-доходности; подгонка весов ансамбля под OOF; post-hoc выбор компоненты
после чисел; производные пороги и «план исчерпан»; test до Q6; коммит data/raw/*, datasets/*, artifacts/*, logs/*.

GIT (прогресс сохраняется в git обязательно): пре-рег T-20261226-88…94 + AMEND ДО кода → код+тесты →
.\\scripts\\test_fast.ps1 после каждой правки → полный pytest на закрытии волны → канон==RERUN ×2 → EXP + VER (reduced 2/2)
→ commit + push wip/lp-net + tag sg2-Q<k>-done → STATE/NEXT/journal/TRIALS. WIP-коммит ≤60 мин; main только после 6 PASS.
STATE ≤30 000 символов (ADR-0035): только ссылки и строка чисел; подробности — journal/archive.
```

## Проверить до старта

- `docs/STATE.md` — P3 закрыт честным FAIL; `test` не сжигался (ADR-0044).
- `reports/probe-plan-20261226.md` — числа §0 плана; повтор: `python scripts/diag/probe_plan_20261226.py` (payload совпадает).
- Пре-рег T-20261226-88…94 в `docs/experiments/TRIALS.md` — внести до кода Q0.
