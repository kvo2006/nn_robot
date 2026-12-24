# Короткий промпт для модели (SURGE-1H, ревизия 5; PLAN-20261224v, 2026-12-24)

План: `docs/research/PLAN-20261224v-surge-1h.md` (ревизия 5). Числа-основание:
`reports/surge-r1-recheck-20261224.md` (`fde205c8…`), `reports/surge-r2-v4-books-20261224.md`,
`reports/surge-r3-vt-20261224.md` (исправлен Σrisk-гейт, ATR-книги, vol-targeting, проходные точки).
Решения (предложены): ADR-0049 (ATR-стопы `SL=max(2 %,k_sl·ATR20_i)`, TP 8 %), ADR-0050 (k=8/20; пол f_i
0.25 % → 0.10 % для k=20), ADR-0051 (vol-targeting `w ∝ √(v_med/v_t)`, clip 0.4–1).
В силе: ADR-0042, 0044, 0045 (judge v2 read-only), 0046, 0047, 0048.

## Ультра-короткий промпт (для запуска)

```text
Ты — исполнитель nn_robot (ветка wip/lp-net). Прочитай docs/STATE.md, затем действуй по
docs/research/PLAN-20261224v-surge-1h.md (рев.5). Прими ADR-0049 (judge v4: ATR-стопы), ADR-0050 (k=8/20),
ADR-0051 (vol-targeting). Цель 3.0 %/мес; единственный порог — T-20261217-54: mean ≥ 3.0 %/мес ∧ p5 ≥ −3.0
∧ worst ≥ −3.0 ∧ maxDD ≥ −10 ∧ CI LB>0 ∧ placebo. Сплит train ≤2023-09-12 / val ≤2025-04-23 (VAL_END) /
test ≥2025-04-24; test НЕ читать до P5; judge v2/v3 read-only; data/raw/forward не использовать; живая
торговля запрещена; субагентов ≤2.

ЧТО ДОКАЗАНО (R1→R3; не переоткрывать):
- База n1 (IC 0.0599): EVg 41.4, nw 6.11, mean 1.645, σ 5.353, p5 −4.77, worst −7.80, maxDD −17.78.
- Оракул rank_pct_h8: k=5 worst −3.35/maxDD −11.85 (гейт невыполним) → k=8 worst +1.83/maxDD −6.21.
- ATR-стопы (SL_i=max(2 %,2·ATR20_i), TP 8 %) В КНИГЕ: k=8 mean 1.645→2.321, p5 −4.77→−3.11,
  worst −7.80→−4.18, maxDD −17.78→−11.38 (parity fixed ≡ judge v2 точный; Σrisk-гейт NAV-относительный!).
- Vol-targeting s_t=clip(sqrt(v_med/v_t),0.4,1): ОПЦИЯ (R3b). ATR + k=20 при IC 0.135 проходит БЕЗ vt:
  mean 4.692, p5 0.00, worst −1.77, maxDD −6.70; 5/6 параметров (k_sl 2/3 × TP 8 %/4·SL); train 3.65 /
  val 7.70; все 7 лет > 0 (1.38…6.48 %/мес). IC 0.117 — 1/6 (borderline); IC 0.098 — только с vt на одном
  наборе (хрупко: W20/W120/lin/lo.5 — fail); anti-vt хвост рушит; const 0.6 ≠ vt.
- Снято: событийный лонг (2024 −36), 15m-сетка (nw_free инвариант), k<5 (кэш), k>5 на n1, hour-гейт main,
  пол −2.5 % как лечение хвоста, risk-off по market-vol.
⇒ Требуемый IC: ≥0.135 (G2, устойчиво) против текущего 0.060 (×2.25); 0.117 — пограничный (1/6 параметров). Основной проход: ATR-стопы + k=20, IC 0.135 → mean 4.69, p5 0.00, worst −1.77, maxDD −6.70 (5/6 параметров; train 3.65 / val 7.70; 7/7 лет > 0). Vol-targeting — ОПЦИЯ (хрупок).

СТРУКТУРА (docs/architecture/surge-model-structure.md; обязательна для P2–P3): каскад M1 магнитуда/гейт
(rv-гейт уже precision@5 0.405 = оракул 0.402) → M2 sign-классификатор ТОЛЬКО на гейте (6 экспертов
сессия×вол-бакет; GBDT + MLP + xLSTM/Mamba 120×8 + cross-sectional attention; вес по |r|; цель — знак
барьерного исхода под геометрией judge v4) → M3 EV-голова (изотоника, топ-k). Узкое место — точность знака
`a_big` на крупных движениях: n1 0.541 train / 0.554 val; цель ≥ 0.60 (→ EV ~75 бп). Ворота: G-A precision@5
≥ 0.42; G-B a_big ≥ 0.60 (train и val ≥ 0.58); G-C EV ≥ 75 бп при k=20 + ATR.

ВОЛНЫ: P0 (CPU ≤1 д) `src/nn_robot/signal/surge_judge_v4.py` — механика judge v2 без изменений + per-trade
SL_i/TP_i + Σrisk `Σf_i ≤ 5 %·nav` + `w_scale` (vt); parity fixed ≡ v2 бит-в-бит; канон R1/R2/R3; nested-выбор
vt (окно 20/60/120, γ 0.5/1.0, клип 0.25/0.4/0.5, порог q50/q75/q90) на train-фолдах; tests/test_surge_judge.py
→ P1 (CPU/I-O ≤2 д) `df-c1`: 62 канона + 1m-микроструктура (OFI/tick-rule, VPIN, realized skew/kurt 5/15/60м,
jump, POC/value area, аукционный дисбаланс) + кросс-актив (индекс/фьючерсы/сектор, lead-lag) + календарь PIT;
абляции ΔIC по группам (purged WFCV 8, парный bootstrap); цель IC ≥ 0.135 → P2 (GPU ≤6 ч)
`src/nn_robot/models/surge_model.py`: GBDT L2-rank (tuned, early stop на внутренних фолдах) + MLP + constrained-
стек (только при PBO<0.5); ≤300 признаков; 5 сидов; детерминизм (CUBLAS_WORKSPACE_CONFIG=:4096:8,
use_deterministic_algorithms(True), fp32) или same-day paired control; контроли n1 и rank-CE; **G1: IC ≥ 0.117; проход G2: IC ≥ 0.135**
(парный CI ∌0 к n1) → P3 (GPU ≤4 ч) `surge_seq.py`: xLSTM и Mamba 120×8 + cross-sectional attention
(MASTER/HIST-стиль), абляция «120→агрегаты»; **G2: IC ≥ 0.135** → P4 (CPU ≤1 д) `surge_policy.py`: сборка книги
(ATR k_sl/TP nested, vt nested, k=8/20, гарды, hour-маска/порог nested, пол), OOF-книга train+val + отчёт
T-20261217-54 (placebo ≥100, FDR, PBO/CPCV, by-year, стресс, cost drag ≤0.30 %, missed ≤1 %, тариф 10 бп) →
P5 freeze + один test (только при цели, ADR-0044).
ПРАВИЛО ВКЛАДА: до кода объявить Δ; Δ с CI∋0 снимается; непрошедший вариант — следующий из §0.4; терминал
«план исчерпан» НЕ применяется. NESTED: k_sl, TP, vt, k, hour-маска, порог — на train-фолдах.
ЗАПРЕЩЕНО: per-trade эффект без книги; Σrisk в абсолюте (только 5 %·nav); производные пороги; MSE как
основной протокол; дивиденды без PIT; test до P5; тихий CPU; правки judge v2/v3; ручной вес вместо w=nav/k.
GIT: пре-рег T-20261224-82…87 в TRIALS до кода → код+тесты → .\scripts\test_fast.ps1 → полный pytest на
закрытии → канон==RERUN ×2 → EXP/VER (reduced 2/2) → commit + push wip/lp-net + tag sg-P<k>-done →
STATE/NEXT/journal/TRIALS. Прогресс в git обязателен; WIP ≤60 мин; в STATE сохранить ссылки PLAN-20261221u /
PROMPT-20261221u / ADR-0047 (гард) и ≤30 КБ.
```

## Проверить до старта

- `reports/surge-r3-vt-20261224.md` — проходные точки и рецептура; `reports/surge-r2-v4-books-20261224.md` — книги и фронтир.
- `docs/STATE.md` — B0–B7 FAIL, `test` не сжигался (ADR-0044).
- Пре-рег T-20261224-82…87 в TRIALS — до кода P0.
