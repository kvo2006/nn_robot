# Короткий промпт для модели (SURGE-2 / TANDEM, рев. 2; PLAN-20261226w, 2026-12-26)

- План: `docs/research/PLAN-20261226w-surge2-tandem.md` (рев. 2). Структура: §4 (S1 бакет → S2 эксперты → C1/C2).
- Числа-основание (книга judge v4, OOF, 4sl, k_sl=2):
  `reports/probe-plan-judge-20261226.md` (payload `7e98fcb502af783976d4528db34dbad5daafa95cd9c063a068acac1f9e2e0a89`),
  `reports/probe-plan-20261226.md` (payload `26e71d9f…`).
- ADR-0054 — **предложено, ред. 2** (ворота = книга judge v4; экран `D@k`; сырой `IC_raw` — диагностика;
  **blend-IC и прокси-EV@k запрещены как ворота**; таргет — барьерные метки судьи). ADR-0044/0049–0053 в силе.

## Промпт (для запуска)

```text
Работай без вопросов владельцу. Читай docs/STATE.md, затем PLAN-20261226w-surge2-tandem.md (рев.2) и ADR-0054 (ред.2).
Основание — reports/probe-plan-judge-20261226.md (payload 7e98fcb5…). test НЕ читать (n_test=0, ADR-0044).
Ветка wip/lp-net. Сплит train ≤2023-09-12 / val ≤2025-04-23 (VAL_END) / test ≥2025-04-24. judge v4 read-only:
SL_i=max(2 %, k_sl·ATR20_i), TP_i=4·SL_i, w_i=min(nav/k,1.5 %/SL_i), Σrisk ≤5 %·nav, пол f_i 0.10 %, signed, guards, liq.
Живая торговля запрещена. Субагентов ≤2 одновременно. Прогресс — в git после каждой волны.

МЕТРИКИ (главное):
- Ворота = КНИГА judge v4 (4sl, k_sl=2): mean, p5, worst, maxDD, σ месяца, EVg, by-year. Прогон ~1 с (CPU) — звать на каждом кандидате.
  PASS = T-20261217-54: mean ≥3.0 ∧ p5 ≥−3.0 ∧ worst ≥−3.0 ∧ maxDD ≥−10 ∧ CI LB >0 ∧ placebo; cost drag ≤0.30 %/мес; n ≥100.
- Экран (секунды, НЕ ворота): D@k = средний sign(s−μ)·ret_net_h24 выбранных top-k по |s−μ| (k=8); сравнение только при long-share 0.40–0.55.
- Диагностика: IC_raw (per-slot rank IC к ret_net_h24, без оракула) и by-year.
- ЗАПРЕЩЕНО как ворота: blend-IC (z(S)+λ·z(orc); n1 сам 0.1353 ≥ 0.135) и прокси EV@20 (двойной вычет стоимости + не ранжирует как судья).
ЯКОРЯ (книга, k=5 / k=8 / k=20): n1 1.806 / 1.196 / 1.204; gbdt70 2.952 / 2.376 / 1.062 (D@8 61.7, IC_raw 0.0717);
stack70 — / 1.863 / 1.157; m0b70 — / 1.473 / 0.470; mix0.1 (IC_raw 0.1353, D@8 91.1) 2.764 / 3.156 / 3.635 PASS;
rv_1m 0.711 / −0.588 / −0.513 (контрол «не сигнал»); оракул 4.398 / 5.060 / 6.392.
Маски allow: h≥11 (k=8: mean 2.376→3.152) и vol≤q90 по train (k=5: maxDD −15.33→−9.57, worst −5.26→−4.01); both k=5 3.014/−3.51/−4.02/−10.23.
ПРОХОДНОЙ РЕГИОН: mix0.1 k=8 both 3.050/−0.82/−1.88/−5.07 PASS; k=20 both 3.238/−0.82/−2.57/−6.52 PASS; σ 2.91–2.96 (у gbdt70 4.89–4.96).

ВОЛНЫ (каждая заканчивается числом; GPU-волны безусловны; FAIL не останавливает):
Q0 (CPU ≤0.5 д) — ADR-0054 ред.2 в силу; единый оценщик book()+D@k (переиспользовать scripts/diag/probe_plan_judge_20261226.py);
   канон-таблица якорей и масок (payload 7e98fcb5… ×2); тест-гарды «blend-IC не ворота», «D@k — экран»; EXP/VER 2/2.
Q1 (CPU ≤0.5 д) — df-d1: y_b4sl∈{−1,+1,0}, y_R (TP +4R / SL −1R / timeout clip(ret_H/sl_i,−1,4)), y_mag=1[|ret24|≥4 %];
   геометрия judge v4 (ATR-стопы, TP=4·SL, H=24, delay-7, SL-first, gap-fill); QA: P(TP-first | r24 ≥+4 %)∈[0.70,0.80],
   timeout 0.28–0.45; сверка с barrier_outcome_24 (сейчас 27.5 %/22.7 % endpoint-победителей = SL-first); тест «нет будущего»; n_test=0.
Q2 (CPU ≤1.5 д) — признаки B1 path-shape / B2 1m trigger-anatomy (118 имён + маска) / B3 cross-asset 5m–1h / B4 kNN-аналог PIT
   (k=200, expanding, embargo 24) / B5 premium-asym (up/down var, max_1h_ret); абляция блоков ОДНОЙ моделью E1 (WFCV 8):
   принять при ΔD@8 CI∌0 ИЛИ ΔIC_raw ≥ +0.01 CI∌0; иначе блок отброшен числом. K1: если ни один блок не дал ΔD@8 > 0 →
   Q3 сразу на L6 (1m) и L7 (kNN) как основные источники.
Q3 (GPU ≤6 ч) — S1 (p_play = P(|ret24|≥4 %), precision@5 ≥0.42) + E1 GBDT-listwise (group=slot, relevance=y_R, вес 1+|y_R|)
   + E2 MLP-listwise (внутрислотовая нормировка входов/цели, pairwise-CE по слоту + мульти-таск знак/Huber/BCE/pinball)
   + E4 kNN-аналог; обучение на гейте (rank(rv_1m)≥0.8 ∨ rank(amihud)≥0.8, 32.6 %) + контроль «на всех»; вложенный hp;
   5 сидов; fp32; канон==RERUN ×2. Ворота G1: D@8 ≥70 ∧ IC_raw ≥0.085 ∧ книга mean ≥3.0 на train И val.
   K2: D@8 < 70 → Q4 обязан включать L2 (двухступенчатость) и L3 (форма скора).
Q4 (GPU ≤6 ч) — E3 sequence (Mamba/GRU 24–120, каналы нормируются ПО СЛОТУ на каждом шаге, контроль внутрислотовой sd ≥0.05,
   early-stop по внутрислотовому IC, объяснить коллапс P3 числом; loss pairwise-CE по слоту как в P3), E5 специалисты
   (rule, factor-residual, раздельные long/short), C1 комбайнер (ранк-средний по слоту; изотоника P(TP-first);
   EV_i=p_i·TP_i−(1−p_i)·SL_i; форма скора {raw,rank,EV}; роутер час×вола×тренд только при CI∌0; декорреляция ≤0.7),
   C2 маски h≥11 / vol≤q90 / both, k∈{5,8,20}, k_sl∈{1.5,2,3}, vt — вложенно по train.
   Ворота G2: D@8 ≥80 ∧ IC_raw ≥0.100 ∧ mean ≥3.0 ∧ p5 ≥−3.0 ∧ worst ≥−3.5 ∧ maxDD ≥−10 ∧ σ ≤3.6 ∧ by-year ≥5/7.
Q5 (CPU ≤1 д) — OOF-книги + полный отчёт T-20261217-54 (placebo ≥100, FDR, PBO/CPCV, by-year, стресс, cost drag ≤0.30 %,
   missed ≤1 %, тариф 10 бп). Ворота G3: T-20261217-54 с запасом (worst ≥−3.0, train-worst ≥−2.5, D@8 ≥90, IC_raw ≥0.120).
   K3: D@8 <80 или σ >3.6 → кандидата не собирать, FAIL-число в отчёт, очередь L11/L12 (forward-фон, options).
Q6 (≤0.5 д) — freeze + ОДИН test только при G3 (ADR-0044); иначе test не сжигать.

ЗАПРЕТЫ: blend-IC и прокси-EV@k как ворота; pooled-цели / скор-уровень слота; MSE-доходности; подгонка весов под OOF;
post-hoc выбор компоненты; производные пороги и «план исчерпан»; test до Q6; коммит data/raw/*, datasets/*, artifacts/*, logs/*.
GIT: пре-рег T-20261226-88…94 + AMEND ДО кода → код+тесты → .\scripts\test_fast.ps1 после каждой правки → полный pytest на
закрытии волны → канон==RERUN ×2 → EXP + VER (reduced 2/2) → commit + push wip/lp-net + tag sg2-Q<k>-done →
STATE/NEXT/journal/TRIALS. WIP ≤60 мин; main только после 6 PASS. STATE ≤30 000 символов (ADR-0035).
```

## Проверить до старта

- `docs/STATE.md` — P3 закрыт честным FAIL; `test` не сжигался (ADR-0044).
- `reports/probe-plan-judge-20261226.md` — якоря §0.2–0.3; повтор: `python scripts/diag/probe_plan_judge_20261226.py` (~1.5 мин, payload совпадает).
- Пре-рег T-20261226-88…94 в `docs/experiments/TRIALS.md` — внести до кода Q0.
