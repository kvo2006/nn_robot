# Короткий промпт для модели (SURGE-2 / TANDEM-5, рев. 3; PLAN-20261226w, 2026-12-26)

- План: `docs/research/PLAN-20261226w-surge2-tandem.md` (рев. 3; ядро — §3 политика книги judge v5).
- Числа: `reports/probe-plan-policy-20261226.md` (payload `d8c615b85dac3e74c266840a0b7e70287bb286faea55f9eb61f6ada7b6308262`),
  `reports/probe-plan-judge-20261226.md` (`7e98fcb5…`), `reports/probe-plan-20261226.md` (`26e71d9f…`).
- ADR-0054 (ред. 2: метрика — книга) + **ADR-0055 (предложено: judge v5 — сайзинг по убеждённости + месячный пол)**.

## Промпт (для запуска)

```text
Работай без вопросов владельцу. Читай docs/STATE.md, затем PLAN-20261226w-surge2-tandem.md (рев.3), ADR-0054, ADR-0055.
Основание — reports/probe-plan-policy-20261226.md (payload d8c615b8…). test НЕ читать (n_test=0, ADR-0044).
Ветка wip/lp-net. Сплит train ≤2023-09-12 / val ≤2025-04-23 / test ≥2025-04-24. Frozen judge v4 НЕ менять.

ГЛАВНОЕ (измерено, не гипотеза): книга judge v4 с равными весами nav/k НЕ использует градиент уверенности.
Профиль EV по рангу пика (gbdt70, val): +171.9/+105.0/+71.1/+56.1/+47.7/+34.7/+31.4/+14.0 бп.
Сайзинг по убеждённости w_i = nav*W_RANK[r_i-1], W_RANK = normalize(dec^j, sum=1, gross<=100%),
+ жёсткий месячный пол (mtd <= FLOOR -> закрыть всё, входы запрещены до конца месяца) дают на СУЩЕСТВУЮЩЕЙ модели
gbdt70: k=5, маска h>=11 & vol<=q90 (q90 по train), dec=0.65, пол -2% -> mean 3.364 / p5 -2.20 / worst -2.66 /
maxDD -7.07 (n=2240, cost drag 0.473 %/мес) = PASS T-20261217-54 с запасом. train +3.75/-2.66; val +2.44/-0.90.
Вторая точка k=8 dec=0.65 пол -2%: 3.170/-2.57/-3.00/-9.35. Parity патча: v5(W_RANK=None,FLOOR_MTD=None) == v4 бит-в-бит
(n=3115, EVg 64.4, 2.376/-3.69/-4.19/-11.21).

ЧЕГО НЕ ДЕЛАТЬ (снято числами): blend-IC и прокси-EV@20 как ворота; равновесный ансамбль (хуже gbdt70); k=3/4/6;
tp_rule='2sl'; H=8/12; long-only/short-only; trailing-выход (mean 2.80-3.19, whipsaw); vt; прямой классификатор
знака на гейте (best_iter=0, точность = доля большинства 0.558); цель в R-единицах ret/sl (best_iter=3).

ВОЛНЫ (каждая заканчивается числом; FAIL не останавливает — работает очередь §7):
R0 (CPU <=0.5 д) — judge v5 в src/ (новая функция judge_hh_v5 или параметры sizing_dec/floor_mtd с дефолтами OFF;
   v4 frozen не трогать); parity-тест v5(None,None) == v4; тесты инвариантов (f_i<=1.5% nav, f_i>=0.10%, Σrisk<=5% nav,
   gross<=100%, TP>=2*SL, пол закрывает позиции и блокирует входы до конца месяца, сброс при смене месяца,
   детерминизм); канон PASS-точки k=5 both dec=0.65 пол -2% (3.364/-2.20/-2.66/-7.07) == RERUN x2;
   scripts/diag/probe_plan_policy_20261226.py — канон-раннер; EXP/VER 2/2.
R1 (CPU <=1 д) — вложенный отбор политики ТОЛЬКО по train-фолдам (8 purged WFCV, purge 8 / embargo 24):
   сетка k{5,8,20} x dec{0.55,0.65,0.70} x floor{None,-2%,-2.5%} x маска{none,h>=11,h>=11&vol<=q90} x k_sl{1.5,2,3};
   правило отбора: max train-mean при train-worst >= -2.7 и train-dd >= -9; затем применяем к val;
   напечатать разброс выбранных параметров по фолдам. Ворота G1: OOF mean >=3.1 & p5 >=-2.7 & worst >=-2.8 &
   maxDD >=-9.0 & val-mean >=2.8 & by-year >=5/7.
R2 (CPU <=0.5 д) — CI LB (month-block bootstrap B=1000 seed 20261225) > 0; placebo >=100 (перемешивание внутри слота,
   та же политика); FDR (BH) q <= 0.10 по сетке; PBO/CPCV <= 0.2 по сетке; by-year; стресс 10 бп; missed <=1%;
   cost drag <=0.30 %/мес. Ворота G2.
R3 (GPU <=6 ч, УСЛОВНО: только если val-mean < 3.0 или нужен запас) — модель-маргин: (1) барьерные метки судьи
   (sl_i=max(2%,k_sl*ATR20_i), tp_i=4*sl_i, H=24, delay-7, SL-first, gap-fill -> y_b4sl, y_R в R, y_mag) как ВЕСА
   строк/пар (таргет остаётся сырой ранговый — он единственный обучается); (2) B2 1m trigger-anatomy (118 имён +
   маска покрытия); (3) E4 kNN-аналог (PIT, expanding, k=200); (4) форма скора (bounded-rank/EV); ансамбль только
   с декорреляцией (pairwise rank corr <= 0.7). Ворота: Δmean >= +0.3 пп CI∌0 или ΔD@8 >= +10% CI∌0.
R4 (<=1 д) — полный отчёт T-20261217-54 на OOF с маргином (worst >=-2.8, maxDD >=-9, val-mean >=3.0), model card,
   SHA256; ОДИН test только при G3 (ADR-0044); иначе FAIL-число и очередь §7 (L1..L4).

ЗАПРЕТЫ: менять frozen judge v4; подгонять dec/floor/k по OOF; blend-IC/прокси как ворота; pooled-цели;
MSE-доходности; post-hoc выбор; производные пороги и «план исчерпан»; test до R4; коммит data/raw/*, datasets/*,
artifacts/*, logs/*.
GIT: пре-рег T-20261226-95…99 + AMEND ДО кода → код+тесты → .\scripts\test_fast.ps1 после каждой правки → полный
pytest на закрытии волны → канон==RERUN x2 → EXP + VER (reduced 2/2) → commit + push wip/lp-net + tag sg2-R<k>-done
→ STATE/NEXT/journal/TRIALS. WIP <=60 мин; main только после 6 PASS. STATE <=30 000 символов (ADR-0035).
```

## Проверить до старта

- `reports/probe-plan-policy-20261226.md` — parity=True, профиль пика, PASS-точки; повтор: `python scripts/diag/probe_plan_policy_20261226.py`.
- Пре-рег T-20261226-95…99 в `docs/experiments/TRIALS.md` — внести до кода R0.
