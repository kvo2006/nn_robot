# EXP-20261214-002 — S1: channel screen K1–K4 (PLAN-20261213j, T-20261214-37)

- **Статус:** **FAIL** (честный; гейт T-20261214-37, pre-reg до прогона; reduced-scope 2/2 (A1+A2)
  запускается оркестратором ПОСЛЕ commit+tag — паттерн VER-2026xxx)
- **Автор/оркестратор:** opencode (владелец: kvo2006)
- **Дата:** 2026-12-14
- **Git SHA:** ветка `wip/lp-net` (канон HEAD `cc861a7`; тег `sf-S1-done`)

## 1. Гипотеза и критерии (ДО test; test не читался)

- **Объект волны S1 (SIGNAL-FORGE):** дешёвый канальный скрин K1–K4 на событиях E2DS2 (574 train/
  210 val) до обучения SF-Net: даёт ли канал прирост книги к **blind-правилу `dyield`** (топ-10/мес,
  остаточный двухстадийный OOF). S4 (обучение SF-Net) безусловна; S1 только выбирает входы.
- **Гейт (T-20261214-37, зафиксирован ДО прогона):** **хотя бы один канал Δ книги к blind(dyield)
  ≥ +0.15 %/мес ∧ блочный bootstrap CI LB > 0** (event_cost). Подача канала в S4: K1/K2 — Δ ≥ +0.15 ∧
  CI LB > 0 (K1 ещё share-of-names sign-consistent ≥ 0.6); K3/K4 — Δ ≥ +0.10 ∧ CI LB > 0 (K4 — не
  coverage-limited, n_covered_OOF < 30 → отчёт, не финализация). **Kill:** канал не прошёл → не подаётся.
- **Данные/метод:** frozen E2DS2 (784 событий, 138 secid, 64 мес; test-строк в файле 0); метка
  `net_R = R − cost_R`; з-score по месяцу; двухстадийный OOF (6 expanding месяц-блоков `np.array_split`,
  purge 21д, fit = месяцы < старт — 21д, skip len(fit)<40); ridge λ=1e-2 по остатку `res = y − b1·dy`;
  скор = `dy_z + w·pz` (w=1.0 канон); книга топ-10/мес, риск 0.40 %; Δ к blind; блочный bootstrap B=2000
  seed 20261214 CI95. cost-режимы: `event_cost` (гейт) / `flat_0.069` (report).

## 2. Метод

- **CLI:** `scripts/diag/sf_s1_20261214.py` — чистые функции: `build_base`, `z_by_month`,
  `book_from_score` (top-10/мес × 0.004 × 100), `delta_bootstrap` (month-aligned, B=2000, seed per
  channel `rng(SEED‖ch)`), `k1_eb_block`/`kappa_for` (LOO-shrunk fit / pooled-shrunk OOF, kappa
  `τ²/(τ²+σ²/n)`, degenerate → 0), `k1_share_bit` (n≥5, |mean|>0, ≥0.6 block sign-consistent),
  `k2_features` (1m `begin`-MSK < 10:00 = аукцион 09:59; `n_skipped_no_0959`), `k3_features` (day
  aggregate PIT), `k4_features` (O-панель via 2-char contract map, as-of < d_ex, coverage-ветка),
  `run_channel` (гейт: `wave_pass` = Δ≥0.15 ∧ LB>0; `fed_to_s4` = per-channel ∧ share ∧ not coverage-limited),
  `render_md`. Канальный RNG детерминирован (`SEED‖ch`, SEED=20261214).
- **Каналы:** K1 (EB имя/история, фича `k1_eb`), K2 (1m аукцион `k2_auc_*`), K3 (day cross-section
  `k3_*` + `mkt_ret_20`/`mkt_vol_20`), K4 (O_* `o_*` на покрытом подмножестве, coverage-limited).
- **Запуск:** `.\scripts\run.ps1 scripts\diag\sf_s1_20261214.py` (канон + RERUN ×2 байт-идентичны).
- **Тесты:** полный pytest exit 0 (существующий набор; пред-прогон compile-check `.tmp/s1_compile_check.py`).

## 3. Ключевые числа (канон `reports/sf-s1-20261214.json`, payload `e88ea0b6…`)

| канал | n_oof | книга канал %/мес | blind %/мес | Δ %/мес [CI LB, UB] | LB>0 | share | coverage | гейт |
|---|---|---|---|---|---|---|---|---|
| K1 | 458 | 0.97 (p5 −2.576) | 1.107 (p5 −2.591) | **−0.138** [−0.277, −0.002] | нет | 0.711 PASS | — | FAIL |
| K2 | 482 | 1.161 (p5 −3.039) | 1.16 | **+0.001** [−0.239, +0.257] | нет | — | — | FAIL |
| K3 | 482 | 1.208 (p5 −2.849) | 1.16 | **+0.048** [−0.099, +0.219] | нет | — | — | FAIL |
| K4 | 482 | 1.086 (p5 −2.916) | 1.16 | **−0.074** [−0.170, +0.006] | нет | — | limited(15) | FAIL/coverage |

- **Blind-база (event_cost):** 1.107–1.160 %/мес, p5 −2.591 (месячный топ-10, 34 OOF-месяца).
- **`fed_to_s4 = []`** — ни один канал не подаётся на вход SF-Net (Kill пре-рега); S4 безусловна.
- **Report-only:** resid-IC (IC дискредитирован, не гейт) K1 0.061 / K2 0.1631 / K3 0.1354 / K4 −0.0569;
  w-лестница {0.1..0.5} и LGBM-res не выходят из шума (K1 LGBM None — нет `_z`-колонок); flat_0.069
  повторяет направление Δ (K1 −0.136 / K2 +0.03 / K3 +0.063 / K4 −0.068).
- **Audit:** `n_test_events_read_but_never_used 0` (в E2DS2 0 строк `seg=='test'`); co-clearing дублей
  `(secid,d_ex)` 17 (сохранены — parity blind/канал, в отличие от дропа S1e); `n_secid 138`;
  `n_month_train 48`; `n_skipped_no_0959 169` (K2, report). Детерминизм ×2 (canon == RERUN, payload 1-в-1).

## 4. Вердикт

**FAIL** по пре-регу: ни один канал K1–K4 не дал Δ ≥ +0.15 %/мес с CI LB > 0 (волна
`passed_any_channel=false`; самые близкие — K3 +0.048 и K2 +0.001, оба CI ∋ 0; K1/K4 отрицательны).
K1 share-of-names PASS (0.711), но Δ −0.138 — имя/история не ранжирует за dyield. K4 coverage-limited
(15 < 30 in OOF, 21 всего) — IV/skew на 4 secid неинформативен (согласуется с F2/фичевым O_* =
«опционные дневные ISS → ноль информации»). **Kill:** в S4 ничего не подаётся; продукт-минимум =
правило dyield + издержки + широта; S4 обучение — безусловная волна (входы S1 не выбирают).
Чтение: стена в информации фич на E2DS2-остатке, не в форм-факторе канала; S1-fail не блокирует S4.

## 5. Команда воспроизведения

```powershell
.\scripts\run.ps1 scripts\diag\sf_s1_20261214.py   # канон + RERUN (payload 1-в-1)
.\scripts\run.ps1 -m pytest                          # полный pytest exit 0
```

## 6. Проверки

- [VER-20261214-002](verification/VER-20261214-002-S1-channel-screen.md) — **reduced-scope 2/2,
  ЗАКРЫТ PASS** (2026-12-14): A1 независимая перегенерация байт-идентична (payload повторным расчётом
  `e88ea0b6…` MATCH, 35/35 свёрка, `git diff` пуст, pytest exit 0) + A2 слепое ревью
  (**0 BLOCKER, 1 MEDIUM M1** — merge-инфляция K2–K4 на неуникальном `(secid,day)` (n_oof 458 vs 482),
  Δ внутри канала на тех же строках → **вердикт FAIL не меняется**; принят документированно, фикс
  dedup перед merge обязателен при положительном гейте; 4 LOW не материальны). Полная 3×2 — только
  при кандидате/merge в `main` (решение владельца 2026-12-06).
- Детерминизм: payload hash исключает `generated_utc` (содержит `git_sha` — канон/перегенерация
  различаются только `git_sha/generated_utc/payload_sha256`, контент байт-идентичен), seed 20261214.
- `test` не читался (в E2DS2 0 строк `seg=='test'` → audit-бит 0 по конструкции); frozen read-only.

## 7. Ограничения/риски

- K4 coverage тех же 4 secid (SBER/GAZP/LKOH/AFLT → SR/GZ/LK/AF), n_covered_OOF 15 — вывод по K4
  только «coverage-limited», не «канал мёртв»; F2/фичи-O_* уже дали независимые ноль-измерения.
- co-clearing дубли 17 сохранены (splits не различаем); влияют на blind и канал симметрично.
- Report-only (LGBM/w-лестница/IC/flat) не проходят множественные сравнения (не гейт, не best-of-N).
- w_canon=1.0 и ridge λ=1e-2 зафиксированы пре-регом; джиттер этих двух гиперпараметров не исследован
  (K3/K2-эффекты слабы, ≤ +0.05).
