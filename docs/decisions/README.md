# Decisions — архитектурные решения (ADR)

| ID | Решение | Статус |
|---|---|---|
| [ADR-0001](ADR-0001-data-sources.md) | T-Invest для исполнения, ISS + T-Invest для истории, HTTP fallback для ISS | принято |
| [ADR-0002](ADR-0002-labeling.md) | Triple-barrier + meta-labeling; 70% = P(TP раньше SL) | принято |
| [ADR-0003](ADR-0003-split-and-deploy.md) | Сплит 70/15/15, test один раз, немедленный запуск артефакта | принято |
| [ADR-0004](ADR-0004-verification.md) | 3 волны × 2 субагента + экономия контекста | принято |
| [ADR-0005](ADR-0005-project-local-runtime.md) | Всё runtime/логи/кэши внутри проекта | принято |
| [ADR-0006](ADR-0006-risk-budget.md) | Риск 0,4%/сделка, R:R >= 1,7, kill-switch | принято |
| [ADR-0007](ADR-0007-tinkoff-transport-and-tls.md) | REST вместо SDK, проверенный TLS/CA, read-only/trade токены | принято |
| [ADR-0008](ADR-0008-iss-primary-tinkoff-execution.md) | ISS — основная история 2019–2026, T-Invest — исполнение | принято |
| [ADR-0009](ADR-0009-q6-composite-and-g1-scope.md) | Q6 композит «один тейп»; G1 скоуп = tradable-6 с кавеатами | принято |
| [ADR-0010](ADR-0010-cost-model.md) | Консервативная агрегация издержек; без двойного учёта слиппеджа | принято |
| [ADR-0011](ADR-0011-backtest-engine.md) | Метки = ground-truth fills; движок добавляет только cash | принято |
| [ADR-0012](ADR-0012-baselines-step8.md) | Обучающая популяция шага 8; test не трогается | принято |
| [ADR-0013](ADR-0013-test-segment-infeasible.md) | Test без событий и row-count сплит — блокер G7; расширить историю/перейти на time-based split | предложено |
| [ADR-0014](ADR-0014-plan-v2-rolling-universe-daily-labels.md) | План V2: rolling front 2019–2026, дневные метки, time-based split, ансамбль E1–E6 | принято |
| [ADR-0015](ADR-0015-cost-aware-barriers-freeze.md) | Cost-aware выбор барьеров: frozen 1.5/3.0/H7; 1.25 отклонён по c_R, H8 — по capacity | принято |
| [ADR-0016](ADR-0016-f2-e1-features-scope.md) | E1: F2/v1 daily-first feature set + протокол обучения; G4 — отдельной версией F2/v1b | принято |
| [ADR-0017](ADR-0017-edge-screen-gate-and-kpi-tiers.md) | Edge-гейт перед обучением (IC/EV-экран) + приёмка v2: EV/DD вместо `hit ≥ 0.70`, 0.70/9 % — west | предложено |
| [ADR-0018](ADR-0018-commission-base-margin.md) | База комиссии = ГО (0.04 % от ГО, факт), а не стоимость контракта; калибровка слиппеджа; пересмотр frozen-барьеров | предложено |
| [ADR-0042](ADR-0042-data-first-gpu-nn-ban-derived-gates.md) | DATA-FIRST → GPU-NN: запрет производных порогов (`IC_bar`/`IC_req`/kill-гейтов) и терминала «план исчерпан»; GPU-обучение обязательно (D3); метрики в решательном пространстве; `data/raw/forward` не используется | принято 2026-12-19 |
| [ADR-0043](ADR-0043-test-discipline-fast-gate-and-budget.md) | Тестовая дисциплина: быстрый гейт `scripts/test_fast.ps1` (~1 с) после каждой правки; полный pytest (~9 мин) — на закрытии волны/перед merge; ≤12 новых тестов на волну; тяжёлые data-тесты — `skipif` и не в быстром гейте | принято 2026-12-19 |

| [ADR-0054](ADR-0054-decision-metric-raw-ic-and-barrier-labels.md) | Метрика решения — **книга judge v4** (ред. 3: `judge v5` = v4 + сайзинг + месячный пол, parity обязателен); экран `D@k`; `IC_raw` — диагностика; **blend-IC и прокси-EV@20 не могут быть воротами** (n1=0.1353 ≥ 0.135; прокси дважды вычитал стоимость); таргет — барьерные метки геометрии судьи | предложено, ред. 2 (2026-12-26) |
| [ADR-0055](ADR-0055-judge-v5-conviction-sizing-monthly-floor.md) | **`judge v5`:** сайзинг по убеждённости `w_i=nav·W_RANK[r_i−1]` (`dec^j`, ΣW=1; капы v4 сохранены) + жёсткий месячный пол (ADR-0048); parity `v5(None,None) ≡ v4`; на gbdt70 k=5 both dec=0.65 пол −2 % → **3.364/−2.20/−2.66/−7.07 PASS**; отбор — вложенно по train (max train-mean при train-worst ≥ −2.7) | предложено 2026-12-26 |
| [ADR-0056](ADR-0056-compute-budget-and-cost-identity.md) | **Бюджет вычислений волны** (стат-слой ≤ 5 мин CPU; общая нуль-раздача placebo; PBO-сетка ≤ 64; ×8 воркеров; `canon==RERUN ×2`) + **тождество издержек** `mean ≈ cost_drag×EVg/14.5 бп ⇒ EVg ≳ 145 бп` при `cost ≤ 0.30, mean ≥ 3.0`; закрыты D2 («10 бп RT» = 5 бп/сторона) и «выбор очереди» (→ R3' sniper/abstention + модель-маргин) | предложено 2026-12-27 |
| [ADR-0057](ADR-0057-vectorize-book-batch-cpu-not-gpu-loop.md) | **Батч-векторизация книги вместо GPU:** stateful-цикл 20k слотов на CUDA НЕ ускоряется (замер: numpy 3.99 с против torch-CUDA 5.80 с при B=256, launch overhead); ускоряет ось батча (config×perm×fold) на CPU-numpy: 15.6 мс/прогон (×51), экран ×900; 25 200 прогонов: 5.6 ч → 6.5 мин (1 проц.) → 0.8 мин (8 проц.); батч-книга в ворота — только после parity с judge v4/v5; скрипт > 60 с — батч/параллелизм/heavy | предложено 2026-12-27 |
| [ADR-0058](ADR-0058-task-decomposition-slot-timing-ensemble.md) | **Декомпозиция: конвейер простых моделей** (M0 маски → M1 «в игре» precision@5 0.405=оракул → **M2 гейт уверенности скора** `conv=max|s−μ|/sd`, `sd_g` (абеляция: режим-only 1.231 — провал) → M3 fine-rank → M4 сайзинг+пол → M5 книга); связка **OOF PASS 3.090/−1.51/−2.66/−5.64, cost 0.293 (канон судьи), n=1120**; by-year 7/7; CI LB 2.175; placebo p=0.000; перепроверка 2026-12-27 (`reports/verify-plan-decompose-20261227.md`) | предложено 2026-12-27 |
| [ADR-0059](ADR-0059-book-protocol-continuous-canon-and-feasible-selection.md) | **Прибор книги:** канон = континуальная OOF-траектория (per-fold рестарт — диагностика; cost 0.615 vs 0.293), месячный пол -2 % всегда ON, правило отбора без недостижимых ограничений (hard-cost <=0.27 не достижим ни одним из 96 конфигов -> fallback -> floor=None -> worst -5.15), сетка 6 конфигов k{3,4,5}xq{0.85,0.88}; новая PASS-точка **k=3 q=0.85: 3.048/-1.29/-2.01/-5.28, cost 0.249, n=933, EVg 147.9**, by-year 7/7, CI LB 2.17, placebo p=0.000 | предложено 2026-12-27 |
| [ADR-0060](ADR-0060-neural-restart-methodology.md) | **Нейросетевой перезапуск N1–N6:** «предсказание — тупик» снято (не доказано; прежние NN были методически слабы: нет CSRankNorm, сырой endpoint-ранг, 4 эпохи/dropout 0.0, seq 8 каналов -> коллапс, отбор по blend-IC; нет аугментации/претрейна/peer-стоп-градиента/VQ/MoE/адаптации); рецепт: CSRankNorm (2005.13665), path-ранжирование (2612.39572), extreme-rank listwise (2607.24131), MASTER/HIST, RevIN SSL претрейн, S3G wavelet, PRISM-VQ, TRA/DoubleAdapt, аугментация; ворота dEVg >= +25 бп или dD@8 >= +10 % CI∌0; бюджет GPU <=12 ч | предложено 2026-12-27 |

Новое решение — по шаблону `docs/templates/adr.md`. Решения не удаляются; изменённые помечаются «заменено» со ссылкой.
