# Короткий промпт для модели (SURGE-1H, рев. 5; PLAN-20261224v, 2026-12-24)

- План: `docs/research/PLAN-20261224v-surge-1h.md` (рев. 5). Структура: `docs/architecture/surge-model-structure.md`.
- Числа: `reports/surge-r1-recheck-20261224.md` (`fde205c8…`), `surge-r2-v4-books-20261224.md`, `surge-r3-vt-20261224.md`.
- Решения: ADR-0049 (ATR-стопы), ADR-0050 (k=8/20; пол f_i 0.25 %→0.10 % для k=20), ADR-0051 (vt — опция).
  В силе: ADR-0042, 0044, 0045 (judge v2 read-only), 0046, 0047, 0048.

## Промпт (для запуска)

```text
Ты — исполнитель nn_robot (ветка wip/lp-net). Прочитай docs/STATE.md, затем действуй по
docs/research/PLAN-20261224v-surge-1h.md (рев. 5) и docs/architecture/surge-model-structure.md.
Прими ADR-0049 (judge v4: per-trade ATR-стопы), ADR-0050 (k=8/20), ADR-0051 (vol-targeting — опция).
Цель 3.0 %/мес; единственный порог — T-20261217-54: mean ≥ 3.0 %/мес ∧ p5 ≥ −3.0 ∧ worst ≥ −3.0 ∧
maxDD ≥ −10 ∧ CI LB>0 ∧ placebo. Сплит train ≤2023-09-12 / val ≤2025-04-23 (VAL_END) / test ≥2025-04-24;
test НЕ читать до P5; judge v2/v3 read-only; data/raw/forward не использовать; живая торговля запрещена;
субагентов ≤2.

ЧТО ДОКАЗАНО (R1→R3b; не переоткрывать):
- База n1: IC 0.0599, EVg 41.4, nw 6.11, mean 1.645, σ 5.353, p5 −4.77, worst −7.80, maxDD −17.78.
- Оракул rank_pct_h8: k=5 worst −3.35/maxDD −11.85 (гейт невыполним) → k=8 worst +1.83/maxDD −6.21.
- ATR-стопы В КНИГЕ (после инфорса TP≥2·SL, R4): рабочая ветка `TP_i=4·SL_i`; проходная точка IC 0.135,
  k=20: mean 4.399, p5 −0.02, worst −0.53, maxDD −7.34 (PASS, k_sl 1.5/2/3 — 3/3); n1 k=8 `4sl`: mean 1.685.
  `8pct` (TP 8 % при широких ATR-SL: 811/3447 сделок SL>4 %, max 22.7 %) — ОТОЗВАНА: с капом SL=min(SL,TP/2)
  n1 k=8 mean 1.997/worst −5.10/maxDD −18.24, IC 0.135 k=20 mean 4.131/worst −4.23 FAIL.
  parity fixed ≡ judge v2 точный; Σrisk-гейт NAV-относительный: Σf_i ≤ 5 %·nav; вес w_i=min(nav/k,1.5 %/SL_i).
- Проходная точка §0.1b: IC ≥ 0.135 при k=20 + ATR `4sl` (IC 0.117 — вне прохода).
- Vol-targeting (w ∝ √(v_med/v_t), clip 0.4–1) — ОПЦИЯ (хрупок; при 0.135 не нужен).
- Инвариант (AGENTS §8): `TP_i ≥ 2×SL_i` на КАЖДУЮ сделку (тест), вес `w_i=min(nav/k,1.5 %/SL_i)`,
  `Σrisk ≤ 5 %·nav`, пол f_i 0.10 % при k=20; ADR-0052 (решение владельца по риск-семантике).
- Структурный зонд: magnitude-гейт rv≥0.8 даёт precision@5 0.405 (= оракул 0.402); n1 sign-accuracy на
  крупных движениях внутри гейта 0.541 train / 0.554 val (sign-IC на гейте 0.092/0.067).
- Снято: событийный лонг, 15m-сетка, k<5, k>5 на n1, hour-гейт main, пол −2.5 % как лечение хвоста,
  risk-off по market-vol.

СТРУКТУРА (docs/architecture/surge-model-structure.md; обязательна для P2–P3) — каскад SURGE-M:

M1 магнитуда/гейт: P(|r24|≥4 %), квантили |r|, σ_i (GBDT+MLP; rv, realized vol 5/15/60м, jump, bigbars_120,
amihud, POC/value area, аукц. дисбаланс) → G-A: precision@5 ≥ 0.42.
M2 sign-эксперты ТОЛЬКО на гейте: цель = знак барьерного исхода (TP-first vs SL-first под геометрией judge v4:
SL_i=max(2 %,k_sl·ATR20_i), TP 8 %, H24, вход T+7′), вес по |r|; 6 экспертов = сессия {main, h18, eve} ×
вол-бакет {rv_q≥0.8, <0.8}; внутри: GBDT (listwise/L2-rank по EV) + MLP (multitask) + xLSTM/Mamba 120×8 +
cross-sectional attention (MASTER/HIST, market token); обязательны кросс-секционные ранги sign-признаков
(ret_overnight, ret_tod_z, ret_1h, range_pos, vwap_dev, auc_open_ret, bvc_signed_vol) → G-B: a_big ≥ 0.60
(train и val ≥ 0.58; у n1 0.541/0.554).
M3 EV-голова: EV_hat = P(up)·E[r|up] − (1−P(up))·E[|r||down] − cost; изотоника на OOF; порог абстенции;
топ-k по EV_hat; ансамбль — равный ранк-средний (веса НЕ подбирать, PBO-урок B7) → G-C: EV ≥ 75 бп при
k=20 + ATR (эквивалент IC 0.135) → T-20261217-54.

ВОЛНЫ: P0 (CPU ≤1 д) judge v4 `src/nn_robot/signal/surge_judge_v4.py` (механика judge v2 без изменений +
per-trade SL_i/TP_i + Σrisk ≤5 %·nav + w_scale vt; parity ≡ v2 бит-в-бит; канон R1/R2/R3/R3b; nested vt;
tests/test_surge_judge.py) → P1 (CPU/I-O ≤2 д) `df-c1`: 62 канона + 1m-микроструктура (tick-rule/OFI, VPIN,
realized skew/kurt, jump, POC/value area, аукц. дисбаланс) + кросс-актив (индекс/фьючерсы/сектор, lead-lag) +
календарь PIT; абляции ΔIC по группам (purged WFCV 8, парный bootstrap) → P2 (GPU ≤6 ч) `surge_model.py`:
SURGE-M M1+M2 (GBDT+MLP; ≤300 признаков; 5 сидов; вложенный выбор эпох/lr/dropout; детерминизм
CUBLAS_WORKSPACE_CONFIG=:4096:8 + use_deterministic_algorithms(True) + fp32, или same-day paired control;
контроли n1 и rank-CE); ворота G-A, G-B → P3 (GPU ≤4 ч) `surge_seq.py`: xLSTM и Mamba 120×8 +
cross-sectional attention; абляция «120→агрегаты»; ворота G-B → P4 (CPU ≤1 д) `surge_policy.py`: сборка книги
(ATR k_sl/TP nested, vt nested-опция, k=8/20, гарды, hour-маска/порог nested, пол), OOF-книга train+val +
отчёт T-20261217-54 (placebo ≥100, FDR, PBO/CPCV, by-year, стресс, cost drag ≤0.30 %, missed ≤1 %,
тариф 10 бп); ворота G-C → P5 freeze + один test (только при цели, ADR-0044).
ПРАВИЛО ВКЛАДА: до кода объявить Δ; Δ с CI∋0 снимается; непрошедший вариант — следующий из §0.4; терминал
«план исчерпан» НЕ применяется (ADR-0042). NESTED: k_sl, TP, vt, k, hour-маска, порог — на train-фолдах.
ЗАПРЕЩЕНО: per-trade эффект без книги; Σrisk в абсолюте (только 5 %·nav); веса ансамбля подгонкой;
производные пороги; MSE как основной протокол; дивиденды без PIT; test до P5; тихий CPU; правки judge v2/v3;
ручной вес вместо w=nav/k.
GIT: пре-рег T-20261224-82…87 в TRIALS до кода → код+тесты → .\scripts\test_fast.ps1 → полный pytest на
закрытии → канон==RERUN ×2 → EXP/VER (reduced 2/2) → commit + push wip/lp-net + tag sg-P<k>-done →
STATE/NEXT/journal/TRIALS. Прогресс в git обязателен; WIP ≤60 мин; в STATE сохранить ссылки PLAN-20261221u /
PROMPT-20261221u / ADR-0047 (гард) и ≤30 КБ.
```

## Проверить до старта

- `docs/STATE.md` — B0–B7 FAIL, `test` не сжигался (ADR-0044).
- Пре-рег T-20261224-82…87 в TRIALS — до кода P0.

## Продолжение P0 после R4 (решение владельца по ADR-0052 — вариант B)

```text
Продолжай P0. Решение владельца: ADR-0052, вариант B — рабочая геометрия TP_i = 4·SL_i (tp_rule='4sl');
ветка 8pct отозвана (только контрольная строка с капом SL <= 4 %). Прочитай план рев.6 (§0.1b),
docs/decisions/ADR-0052-sh-sl-geometry-semantics-tp-4sl.md, reports/surge-r4-invariant-fix-20261224.md,
AMEND-1 в TRIALS (T-20261224-82…87).
В surge_judge_v4.py:
1) рабочая геометрия: SL_i = max(2 %, k_sl·ATR20_i), TP_i = 4·SL_i; тест «нет сделки с TP_i < 2·SL_i»;
   enforce_tp2sl оставь страховкой (для 4sl — no-op, для 8pct — кап);
2) вес w_i = min(nav/k, 1.5 %/SL_i) (обязателен при k=8: SL до ~22 % иначе f_i > 1.5 %); Σrisk-гейт
   Σf_i <= 5 %·nav; пол f_i >= 0.10 % при k=20;
3) parity v4(fixed) ≡ judge v2 бит-в-бит — не должен измениться (2200 / 41.4 / 1.645 / −4.77 / −7.80 / −17.78).
Канон P0 пересними (канон==RERUN ×2) и зафиксируй ожидаемые числа:
- n1 k=5 4sl: EV 49.5, mean 1.921, p5 −3.80, worst −5.65, maxDD −13.23;
- n1 k=8 4sl: EV 43.2, mean 1.685, p5 −3.88, worst −6.22, maxDD −16.78;
- проходная точка: IC 0.135, k=20, 4sl, k_sl=2: mean 4.399, p5 −0.02, worst −0.53, maxDD −7.34 (PASS);
  k_sl=1.5: 4.146/−0.96/−2.85/−8.16; k_sl=3: 3.693/−0.03/−2.72/−8.17; IC 0.117 — вне прохода (worst −3.59…−5.23);
- 8pct (контроль, с капом): n1 k=8 mean 1.997, p5 −3.98, worst −5.10, maxDD −18.24; IC 0.135 k=20 mean 4.131,
  worst −4.23 (FAIL). Числа R3 по 8pct (2.321 / 4.692 / worst −1.77) — ОТОЗВАНЫ, в отчёт только как «revoked».
Если канон не совпал — стоп и вопрос, не чинить втихую.
Закрой P0: reports/surge-d0-*, EXP-20261224-002, VER reduced 2/2, commit + push wip/lp-net + tag sg-P0-done,
STATE/NEXT/journal. Затем P1 (df-c1: 1m-микроструктура + кросс-актив + календарь; абляции ΔIC по группам) →
P2 (SURGE-M: M1 гейт + M2 sign-эксперты только на гейте; ворота G-A precision@5 >= 0.42, G-B a_big >= 0.60) →
P3 (xLSTM/Mamba 120×8 + cross-sec; G-B) → P4 (сборка книги: 4sl, k=8/20, гарды, nested k_sl; OOF-книга +
отчёт T-20261217-54; G-C: EV >= 75 бп при k=20 + ATR 4sl) → P5 (freeze + один test только при цели).
Не трогать: цель/T-20261217-54, сплит, test до P5, judge v2/v3, data/raw/forward; новые отклонения от
ожиданий — AMEND в TRIALS до прогона.
```

