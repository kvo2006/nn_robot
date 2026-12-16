# VER-20261217-002 — E2: Stage A panel-pretrain + M2 (EVENT-FOUNDRY, тег `ef-E2-done`)

- **Артефакт:** канон волны E2 — `src/nn_robot/models/ef_panel.py` (PanelSetEncoder 2×Attn d=64/h=4,
  ListNet rank-gauss fwd5 + 0.5·fwd21 + 0.5·recon, AdamW 3e-4/wd 1e-2, AMP bf16, детерминизм-хелперы,
  CUDA fail-fast + M2FlowEncoder), канон-скрипт `scripts/diag/ef_e2_20261216.py`,
  тесты `tests/test_ef_e2.py` (14), канон-репорты `reports/ef-e2-20261216.{json,md}` (канон) +
  `reports/ef-e2-20261216-rerun.{json,md}`, пре-рег `T-20261215-45` — **материальный** (числа, kill-решение).
- **Git SHA:** HEAD канона `8f26047a2738` (ветка `wip/lp-net`; финальный HEAD волны — коммит + тег `ef-E2-done`).
- **Автор (не проверяет):** opencode (оркестратор — автор артефакта; субагенты — только проверка).
- **Критерии приёмки:** `docs/experiments/TRIALS.md` T-20261215-45 (пре-рег ДО прогона), `docs/research/
  PLAN-20261215k-event-foundry.md` §2.2/2.3/2.6 (структура Stage A, протокол), §5 (E2, kill-transfer SK ≤ 0.03),
  ADR-0034.
- **Масштаб проверки:** по решению владельца (2026-12-06, research-цикл) — reduced-scope **2/2 (A1+A2)**;
  полная 3×2 — только при кандидате/merge в `main` (ветка `wip/lp-net`, не `main`).

## Что обязано повториться (пре-рег T-20261215-45)

1. **Transfer SK ≤ 0.03 ⇒ FAIL/kill** (гейт) на событиях sf_ds2 (1442 band-fi, PIT-матчинг, линейный ридаут
   32+8 → zfam, судья `ef_metrics.sk_stats`: month-block bootstrap B=2000 seed 20261214, placebo B=200
   seed 20261213).
2. Panel-val IC (report, не гейт): head5/ridge ens ≤ 0 (train IC > 0 ⇒ переобучение без переноса).
3. M2-ablation: Δ transfer SK «без M2» (должен быть ≈ 0/отрицательный — M2 не помогает).
4. Детерминизм: канон == RERUN (payload_sha256 байт-идентичен, кроме generated_utc; witness emb_sha совпал).
5. CUDA fail-fast: `torch.cuda.is_available()` == False → RuntimeError (не тихий CPU); GPU-лог записан.
6. Инварианты: test-сегмент панели не читался; train — только train-часть панели; M2 — segment==train;
   цель/риск 0.4 %/сплит 70/15/15/геометрия frozen; frozen-входы (sf_ds1/панель/sf_ds2) не изменены.

## Факты канона (2026-12-16; канон + RERUN выполнены автором)

- Transfer SK **0.0120** CI [−0.0480, +0.0727], LB>0 False, placebo 0.0120 < q99 0.0806 → **verdict FAIL/kill**.
  per-seed SK: −0.0346/−0.0085/−0.0344/−0.0447/−0.0260; SK@d_ex−1 0.0236.
- BK Δ **−0.7449 %/мес** CI [−1.5031, +0.0191] (blind 2.4742 → model 1.7293). Panel-val IC head5 −0.0061 /
  ridge −0.0085 (train +0.0879). M2: Spearman 0.9996 / sign-agree 0.932; ablation covered 989: SK без M2 0.0481
  → с M2 0.0404 (Δ **−0.0077**; full-events Δ −0.0070).
- Панель: train 359 327/1914 (2409 excluded), val 91 778/396, secids 253; события 1442, клеток 78/мес 46.
- GPU: RTX 5060 Ti, старт 711 MB/#0% → конец 1103 MB/#1%, peak torch alloc 110 MB; elapsed канон 1177 s /
  RERUN 1192 s. payload канона `ebfc2899ac00f5c2433c4dd411c9d728864fb4b0f9f2750025bd5e3167ec8d25`;
  RERUN байт-идентичен; witness emb_sha `d740b26b…`. `tests/test_ef_e2.py` 14 passed; полный pytest
  **2021 passed, 1 skipped, exit 0**.

## Волна 1 — воспроизведение и корректность

| Агент | Роль | Вердикт | Доказательства (заполняет субагент) |
|---|---|---|---|
| A1 | Независимое воспроизведение с нуля | **PASS** | 2 независимых полных GPU-прогона (canon+rerun; `.tmp/a1-e2-20261217/{a1-canon,a1-rerun}`): payload **`ebfc2899…`** == авторский канон == авторский rerun (детерминизм ×2 через независимые сессии), 45 метрик до последнего знака (transfer SK 0.012033148…, CI, placebo, per-seed, BK −0.7449, val IC, M2-ablation Δ −0.0077, πанель 359 327/1914, события 1442, emb_sha `d740b26b…`); независимо пересчитан payload по логике finalize (MATCH_STORED); `test_ef_e2.py` 14 passed; инварианты: panel test (125 931) не читается (assert train/val), M2 segment==train, sf_ds2 sha `606d00c4…` не изменён, frozen read-only, CUDA fail-fast. 0 BLOCKER / 2 MEDIUM (GPU util 0–15 % <70 % — by design, д=64, батч 8; M2 Spearman 0.9996 — таргет почти детерминированно выражается через входы `R=−sign(V_sig)·ret/σ`, артефакт конструкции, не навык) / 3 LOW |
| A2 | Ревью кода/логики против спецификации | **PASS** | слепое ревью 9/9 пунктов с `file:line` (пре-рег `ef_e2:61,588`, `sk_stats` B=2000/seed 20261214 + placebo B=200/seed 20261213; Stage A структура `ef_panel.py:60-71,186-237,302-328,413-448`; упрощение masked-attn помечено `:19-24`; обучение только train `ef_e2:153,499`; PIT-матчер `:294-314` (0 нарушений, 1440/1442 exact); M2 ablaция реальная `:654-683`; детерминизм/хэш `ef_panel:155-180`, `ef_e2:67-68`; CUDA fail-fast `:484-485`; данные/аудит). **0 BLOCKER / 2 MEDIUM**: (M1) transfer SK для M1b матчится на день `d_ex`, для 816/868 событий 5-дневное окно уже закрыто (lag med 11 дн) — метрика ближе к «дескриптору реализованного исхода»; kill не ложный (FAIL в поблажливом режиме: 0.0120 ≪ 0.03, placebo False), трекер для E3+ (матч ≤ день входа −1); (M2) M2-«навык» = реконструкция формулы метки (проверено: \|R−pos·ret/σ\| max err 0.0, sign 1.0) — в E3/E4 трактовать как детерминированную фичу / 3 LOW (15 тестов vs постановка «14»; witness.identical=False по дизайну, payload-хэш — критерий; gpu.util не верифицирован). Консенсус с A1 по M2-интерпретации |

## Волна 2 — данные и статистика

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A3 | Утечки, PIT, roll, survivorship | — | reduced-scope; PIT-матчинг emb_panel[secid, d_ex] (+ ближайший прошлый день); panel val — только отчёт (нет early stopping по val); M2 segment==train; test не читался |
| A4 | CV, калибровка, CI, множественные сравнения | — | 5 сидов, ensemble mean (не best-of-N); month-block bootstrap B=2000 (CI) + placebo B=200; M2-ablation — отдельный прогон; FDR контекст |

## Волна 3 — адверсариальная и операционная

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A5 | Стресс: гэпы, ликвидность, издержки | — | reduced-scope; книга — event cost (futures-нога 2.1 бп), RISK 0.004; GPU-бюджет соблюдён (Stage A ≤1.5 ч); kill — информационный, не издержечный |
| A6 | Приёмка, документация, готовность | — | docs-as-code в коммите волны (TRIALS/EXP/journal/STATE/NEXT/VER); инварианты (test не читался, цель/риск/сплит/геометрия frozen); честный kill зафиксирован |

## Итог

- 6 PASS: reduced-scope **2/2 (A1+A2) — ЗАКРЫТ 2026-12-17** (A1 два независимых GPU-прогона payload 1-в-1,
  45 метрик до знака; A2 слепое ревью 9/9 пунктов; **0 BLOCKER** у обоих).
- Блокирующие замечания: — (0 BLOCKER). MEDIUM-трекеры для E3+ (не влияют на вердикт kill): (M1) transfer SK
  для M1b матчится на `d_ex` — для 816/868 событий 5-дневное окно уже закрыто (lag med 11 дн); E3+ — матч
  ≤ день входа −1; (M2) M2 Spearman 0.9996 = реконструкция формулы метки R=−sign(V_sig)·ret/σ (не выученный
  навык) — в E3/E4 трактовать M2-вклад как детерминированную фичу.
- Что исправлено: низкоуровневые LOW — документация (количество тестов); волны перезапуска не требовались.
- Решение оркестратора: **E2 = FAIL/kill** (T-20261215-45; transfer SK **0.0120 ≤ 0.03** → ветка Stage A
  закрыта по правилу плана §5; M2 не помогает Δ −0.0077; panel-val IC ≈ −0.006..−0.008 при train +0.088).
  test не читался/не сжигался; панель val — только отчёт; frozen-входы не тронуты; цель/риск 0.4 %/сплит
  70/15/15/геометрия не менялись; живая торговля запрещена (G7/G8); медаль — коммит + тег `ef-E2-done` +
  push `wip/lp-net --tags`.
- Подпись/дата: opencode, 2026-12-17.
