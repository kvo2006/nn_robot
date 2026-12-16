# EXP-20261217-002 — E2: Stage A panel-pretrain + M2-предобучение (EVENT-FOUNDRY, T-20261215-45)

- **Статус:** **ВЫПОЛНЕНО — FAIL/kill** (transfer SK **0.0120 ≤ 0.03** → ветка Stage A закрыта честно
  по правилу плана; гипотеза и критерии — ДО прогонов, пре-рег T-20261215-45 в TRIALS до канона;
  канон+RERUN байт-идентичны, детерминизм ×2, GPU; VER-20261217-002 2/2 — см. тикет)
- **Автор/оркестратор:** opencode (владелец: kvo2006)
- **Дата:** 2026-12-15 (пре-рег T-20261215-45) / 2026-12-16 (канон+RERUN, GPU) / 2026-12-17 (верификация)
- **Git SHA:** ветка `wip/lp-net` (HEAD канона `8f26047a2738`), тег `ef-E2-done`
- **GPU:** NVIDIA GeForce RTX 5060 Ti 16 ГБ (CUDA 12.0, torch 2.14.0+cu132), bf16 AMP,
  `torch.use_deterministic_algorithms(True)`; старт 711 MB/0% → конец 1103 MB/1%, torch peak alloc
  110 MB; elapsed канон 1177 s / RERUN 1192 s.
- **Метка:** волна E2 plan-20261215k (GPU; Stage A panel-pretrain + M2 weak-supervision)

## 1. Гипотеза и критерии (ДО test; test не читался)

- **Контекст:** план EVENT-FOUNDRY §2.2/2.3/2.6: панельный pretrain `PanelSetEncoder` (Stage A) на
  **361 736 строках** панели train (2016-01-04…2023-09-12) должен дать переносимые эмбеддинги дней/имён
  на события; M2 (94 748 аукционных событий) — weak-supervision flow-энкодер как стартовая проекция.
- **Гейты (пре-рег T-20261215-45):**
  1. **Transfer SK > 0.03** при переносе на события sf_ds2 (гейт; иначе честный kill ветки Stage A);
  2. panel-val IC > 0 (report, не гейт; val не используется ни для обучения, ни для early stopping);
  3. M2-ablation Δ (report — вклад M2-предобучения);
  4. детерминизм ×2 (канон == RERUN, payload sha256 байт-идентичен, исключая generated_utc).
- **Судья:** `ef_metrics.sk_stats` (частичный rank-IC скор|dyield vs net_R, month-block bootstrap
  B=2000 seed 20261214, внутриклеточный placebo B=200 seed 20261213); `bk_stats` (Δ книги X5 vs
  blind `zfam(dyield)`) — вторичный отчёт.
- **test** не читается/не сжигается; панель val — только отчёт; цель/риск/сплит/геометрия frozen;
  живая торговля запрещена (G7/G8).

## 2. Метод

- **Stage A (`src/nn_robot/models/ef_panel.py`):** PanelSetEncoder — вход день×name: фичи панели
  (ret/vol/range/turnover/value/age/mkt-relative) + secid-эмбеддинг 16 + day_ctx 8 (mkt_ret/vol);
  2 блока self-attention (d=64, 4 головы, dropout 0.1) по именам дня; головы: per-day ListNet на
  rank-gauss(fwd_ret_5) + 0.5·fwd_ret_21 + 0.5· masked-feature reconstruction 15 % (упрощение per-day
  softmax отмечено в коде). AdamW lr 3e-4 wd 1e-2, 30 эпох, батч = 8 дней, AMP bf16 (loss fp32),
  `use_deterministic_algorithms(True)`, seeds {7,11,15,19,23}. Выход: emb_panel[secid,day] (32) + day_ctx (8).
- **Панель:** train **359 327 строк / 1914 дней** (после исключения 2409 excluded-строк; исходно
  361 736/1 925), val 91 778/396, secids 253; test не читался. Обучение — только train-часть (assert).
- **Transfer:** событиям sf_ds2 сопоставляется emb_panel[secid, day=d_ex] (нет строки → ближайший
  прошлый день этого secid, PIT); скор = детерминированный линейный ридаут 32+8 → `zfam`;
  `sk_stats` → transfer SK. Событий band-fi **1442** (868 M1b + 574 M1a), PIT-matched 1442 (1440 exact),
  клеток 78 / мес 46.
- **M2 (`M2FlowEncoder`):** MLP от M2-фич (signed_share, v_sig, window_bars, ret, sigma20) →
  представление-предсказание направления/реверса, таргет tanh(R/2); обучение на segment==train
  (61 151 соб.); стартовая проекция используется в событийном ридауте; **ablation «без M2»** → Δ.

## 3. Результаты (канон `reports/ef-e2-20261216.{json,md}`, payload `ebfc2899…`)

| Метрика | Значение | Комментарий |
|---|---:|---|
| **Transfer SK (ens, гейт > 0.03)** | **0.0120** CI [−0.0480, +0.0727], LB>0 False; placebo 0.0120 < q99 0.0806 | **FAIL/kill** |
| per-seed SK | s7 −0.0346 · s11 −0.0085 · s15 −0.0344 · s19 −0.0447 · s23 −0.0260 | ни один > 0.03 |
| SK @ d_ex−1 (PIT-1d sens.) | 0.0236 CI [−0.033, +0.083] | отчёт |
| **BK** (ens, капы X5) | **Δ −0.7449 %/мес** CI [−1.5031, +0.0191]; blind 2.4742 → model 1.7293 | отчёт |
| Panel-val IC | head5 ens **−0.0061** (–0.0/−0.0116/0.0039/−0.0086/−0.0111); ridge ens **−0.0085**; train ens +0.0879 | модель обучилась train, не переносится |
| M2 val alignment | Spearman **0.9996**, sign-agree 0.932 (tanh(R/2); val 33 597) | «поток→реверс» near-детерминирован в своей популяции, НЕ переносится на дивиденды |
| M2-ablation Δ | covered 989 соб.: SK без M2 0.0481 → с M2 0.0404; **Δ −0.0077** (full-events −0.0070) | M2 не помогает transfer |

**Вердикт:** transfer SK ≤ 0.03 → **честный kill ветки Stage A** (план §5 kill-правило «Stage A не
переносится; остаются GBDT/TabM и каналы»). GPU-бюджет соблюдён (Stage A 5 сидов × 30 эпох =
162–163 с/сид, всё ≤ 1.5 ч).

## 4. Test

Не выполняется (kill; test не читался/не сжигался).

## 5. Проверка

- [x] Волна 1: воспроизведение (A1) + код/логика (A2) — reduced-scope 2/2 (решение владельца 2026-12-06);
- [ ] Волна 2–3 (A3–A6): полная 3×2 — только при кандидате/merge в `main`.
- Ссылка: `docs/verification/VER-20261217-002`.

## 6. Решение

- **E2 = FAIL/kill**: панельный pretrain на 361k строк не переносится на события (transfer SK 0.0120),
  M2 не помогает (Δ −0.0077), panel-val IC ≈ −0.006..−0.008 при train +0.088 (переобучение без переноса).
  Это **мощное подтверждение информационного блокера**: даже panel-pretrain + M2 weak-supervision не
  дают измеримого навыка на дивидендных событиях.
- Stage A ветка закрыта: **F-Foundry panel-энкодер не подаётся в E3**. Остаются (план §5): GBDT/TabM +
  каналы (E1 fed: — ⇒ каналов нет) — т.е. E3 упирается в «стену фич». Продукт-минимум: правило `dyield` +
  издержки + широта (X5, S6).
- План: E3 FoundryNet (без panel-энкодера), E4 ансамбль/allocator, E5 freeze + один test —
  но при отсутствии навыка входа E3/E4 работают на продукте X5 + отбор; G-FREQ конфликт — владельцу до S7.
- Инварианты не нарушены: test не читался, цель/риск/сплит/геометрия frozen, frozen-входы не тронуты.

## 7. Воспроизведение

```powershell
.\scripts\run.ps1 scripts\diag\ef_e2_20261216.py             # канон → reports/ef-e2-20261216.{json,md} (GPU ~20 мин)
.\scripts\run.ps1 scripts\diag\ef_e2_20261216.py --rerun      # детерминизм ×2 (payload совпадает)
.\scripts\run.ps1 scripts\diag\ef_e2_20261216.py --smoke      # быстрый смоук → .tmp/
.\scripts\run.ps1 -m pytest tests\test_ef_e2.py -q            # 14 passed (CPU)
```

- Канон payload `ebfc2899ac00f5c2433c4dd411c9d728864fb4b0f9f2750025bd5e3167ec8d25`; RERUN байт-идентичен
  (кроме generated_utc); witness emb sha `d740b26b…`. Полный pytest (оркестратора) — 2021 passed, 1 skipped.
- MDL-id: волна E2 (панельный энкодер kill) — не формируется отдельный model card для замороженного
  артефакта (нет PASS-модели); при отсутствии кандидата MDL не обязателен (план §9 — волны research).
