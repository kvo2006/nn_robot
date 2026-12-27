# ADR-0061: аудит N-программы против передового уровня (2025–2026) — что добавить в данные, метки, архитектуры и обучение

- **Статус: предложено (2026-12-27)** — по требованию владельца «не любительский примитивный уровень».
  Аудит по четырём осям (данные/признаки → метки → архитектуры → обучение/оценка) против свежих работ
  (arXiv id в конце). Ничего из измеренного не отменяется; N1–N7 перестраиваются в N1–N10 (§19 плана).
- **Вердикт:** текущая N-программа (ADR-0060/§18) — **грамотный baseline, не SOTA**.

| ось | что сейчас в N | что на передовом уровне | дефицит |
|---|---|---|---|
| **Данные** | 70–103 табличных признака, CSRankNorm, маски h≥11/vol | часовые OHLCV + **1m-микроструктура** + кросс-актив (индекс/фьючерсы/FX) + сектор + календарь; **per-slot rank→Gaussian** для входов и целей; **vol-scaling**; **сектор/маркет-резидуализация**; маски пропусков каналом; **веса уникальности** перекрывающихся меток; scaler только по train | нет 1m-тензора; нет vol-scaling/резидуализации; нет масок/весов уникальности |
| **Метки** | CSRankNorm-ранг + многогоризонтность h8/h24 | вол-нормированный **остаток vs рынок/сектор**, ранг-гаусс; **path-метки** (trend return / signed path area / quadratic variation); барьерные; multi-horizon; веса по \|R\| | нет резидуализации/vol-scaling/весов уникальности; path только как лосс |
| **Архитектуры** | «правильный MLP» + SSL 60-бар RevIN-Transformer + peer/vq/moe | (1) пер-актив temporal encoder (PatchTST/TSMixer/GRU/Mamba) + **cross-asset attention** (MASTER/iTransformer/HIST) с market/sector токенами и **asset embeddings**; (2) **K-line foundation-модели** (Kronos 12B баров; KiT flow-matching) — zero-shot признаки/инициализация; (3) **masked patch pretrain** на панели; (4) VQ-горлышко (PRISM-VQ), wavelet (S3G); (5) MoE/режимы (TRA/RAVEN), DoubleAdapt; (6) граф/пиры + retrieval | MLP как «флагман»; нет cross-asset attention как класса; нет переиспользования foundation-моделей; претрейн узкий (60 баров, 1 актив) |
| **Лоссы** | pairwise/CSRankNorm + extreme-rank | **listwise (ListNet/LambdaLoss/ApproxNDCG)** по слоту; **soft-Spearman (IC-loss)**; **много-задачность** (знак/магнитуда/барьер/путь/вола); **прямая оптимизация Sharpe/EV** портфеля; label smoothing | нет listwise/IC-loss/Sharpe как спецификации; нет набора абляций лоссов |
| **Обучение** | AdamW+cosine+warmup, dropout, EMA/SWA, 10 сидов, 30–60 эпох | + **веса уникальности**, **аугментация** (слотовый mixup/маскирование/джиттер/варп), **deep ensembles 10–20**, **nested CV + Optuna/Hyperband**, ранняя остановка по **ICIR/rank-IC**, **rolling refit**, HAC-значимость IC | нет uniqueness-весов; нет байес-поиска; нет ICIR как критерия; нет плана адаптации в live |
| **Оценка** | IC_raw, D@8, EVg, книга, CI, placebo, FDR, PBO | + **ICIR**, **RankIC@k/NDCG@k**, **precision@k по крупным**, **deflated Sharpe**, **HAC t-stat** (Hubble: двойной отчёт RankIC и Pearson IC), turnover | нет ICIR/NDCG/DSR/HAC в протоколе N |

## Решение (что добавляем; детали — план §19)

1. **Тензор данных T-1:** часовые O/H/L/C/V + 1m-микроструктура (118 имён, маска покрытия) + кросс-актив
   (IMOEX, Si/RTS, USD/CNY) + сектор + календарь; всё PIT, hard-cut ≤ VAL_END.
2. **Нормировка:** per-slot rank→Gaussian для входов и целей; vol-scaling цели (÷ rolling σ); сектор/маркет-
   резидуализация; маски пропусков; scaler только по train.
3. **Метки:** multi-horizon (h4/h8/h24) ранговые; **barrier** (геометрия judge v4); **path** (3 компоненты);
   **веса уникальности** (перекрытие горизонтов) и по |R|.
4. **Модели (каталог кандидатов):** B0 GBDT (есть), B1 MLP-CSRankNorm, **T1** пер-актив encoder (PatchTST/TSMixer/GRU) +
   cross-asset attention (MASTER/iTransformer/HIST, asset embedding, market token), **T2** masked-patch pretrain
   на панели, **T3** Kronos/KiT-признаки (готовая foundation-модель, zero-shot embeddings), **T4** VQ/wavelet,
   **T5** MoE/TRA + DoubleAdapt, **T6** peer-graph/retrieval (kNN в обученном эмбеддинге).
5. **Лоссы (абляция):** pairwise (есть) → **listwise/NDCG** → **soft-Spearman (IC)** → **multi-task** →
   **Sharpe/EV fine-tune**; крайние ранги с весом (MAPLE).
6. **Обучение:** nested purged WFCV 8 (purge 8 / embargo 24), uniqueness-веса, AdamW+cosine+warmup, EMA/SWA,
   grad-clip, AMP bf16, аугментация (слотовый mixup, маскирование, jitter, варп), early-stop по **ICIR/rank-IC**,
   10–20 сидов, deep ensembles, гиперпоиск **Optuna/Hyperband** (вложенно, счёт множественных сравнений),
   rolling refit / DoubleAdapt.
7. **Оценка:** IC_raw + **ICIR** + RankIC@k/NDCG@k + precision@k + top-k EV + turnover/cost + **PBO/CPCV** +
   **DSR** + by-year + placebo + **HAC t-stat**; финальный судья — книга judge v5.
8. **Приоритет по ожиданию:** T-1 (данные) → B1/T1 (архитектура+нормировка) → лоссы → T3 (foundation) →
   T4/T5/T6 → ансамбль.

- **Последствия:** N1–N7 из ADR-0060 перестраиваются в N1–N10 (§19) с теми же воротами
  (ΔEVg ≥ +25 бп CI ∌ 0 **или** ΔD@8 ≥ +10 % CI ∌ 0); бюджет GPU — не экономить (ADR-0060: 40–60 ч, не потолок).
  Страховка (политика книги `k=3/q0.85`, mean 3.048 / cost 0.249) остаётся в силе.
- **Ссылки:** [PLAN-20261226w](../research/PLAN-20261226w-surge2-tandem.md) §19,
  [PROMPT-20261226w-short](../research/PROMPT-20261226w-short.md), [ADR-0060](ADR-0060-neural-restart-methodology.md),
  [ADR-0054](ADR-0054-decision-metric-raw-ic-and-barrier-labels.md).
- **Поправка 2026-12-27 (ADR-0062):** строка «Данные» читается так: 20 micro-агрегатов из 1m-лейка **уже есть**
  в df-c1 (P1: ΔIC −0.0088 → DROP); отсутствуют именно **последовательности 1m** (тензоры) и нормировка/метки
  (residual-vol, веса уникальности). Kronos — MIT, `NeoQuasar/Kronos-small` (24.7M, ctx 512) + `Kronos-Tokenizer-base`.
- **Оговорка:** ссылки на конкретные числа чужих работ (RankIC 0.05–0.08, +13 %/год при 26 бп) — **не переносить**
  на наш рынок; это ориентир «что вообще достижимо моделью», а не обещание. Наша проверка — только через ворота
  и книгу на наших данных.
- **Источники (arXiv, проверено 2026-12-27):** Kronos 2508.02739 · KiT 2609.34507 · holding-path 2612.39572 ·
  PRISM-VQ 2605.13407 · S3G 2603.24236 · MASTER 2312.15235 · HIST 2110.13716 · iTransformer 2310.06625 ·
  PatchTST 2211.14730 · TRA 2106.12950 · DoubleAdapt 2306.09862 · RAVEN 2606.24062 · MAPLE 2607.24131 ·
  listwise long-short 2104.12484 · ranking losses 2510.14156 · CSRankNorm 2005.13665 · augmentation 2010.15111 /
  2602.17865 / 2601.10143 · alpha-mining (LLM+MCTS) 2505.11122 · Hubble 2604.09601.
