# Архив STATE — история (2026-12)

Перенесено из [STATE.md](../STATE.md) 2026-12-16 (ADR-0035: бюджет контекста).
Источник: `docs/STATE.md`, git `4f86c04`, 1759 строк / 265116 символов.

Файл **не загружается** в сессию агента автоматически: читать только нужный раздел по ссылке.
Актуальный срез — всегда [STATE.md](../STATE.md); дневник — [journal/](../journal/).

Содержимое блоков — дословно, без правок (нумерация строк исходного файла указана в подписи).

## Обновления 38…1 (журнал изменений STATE, новые сверху)

> Источник: `docs/STATE.md:42-853` (git `4f86c04`).

- **Дата:** 2026-12-15 (обновление-38, **S6 ALLOCATOR/DD PASS — продукт = аллокатор X5 заморожен для S7**,
  ветка `wip/lp-net`, тег `sf-S6-done`, HEAD канона `38a60a4`). Реализует REDUCE-исход S5: пре-рег
  T-20261214-42 в TRIALS ДО прогонов. Реализация: `scripts/diag/sf_s6_20261214.py` (verbatim S5-функции
  `base_transform`/`apply_yield_band`/`z_by_month`/`book_from_score(...,cap)`/`delta_bootstrap`/
  `permute_within_month`/`mean_ci_lb`/`scope_report`/`gate_bits`, БЕЗ импорта `sf_net`, CPU-only,
  sys.path-fix) + `tests/test_sf_s6.py` (24, фикстуры/torch-free). Канон `reports/sf-s6-20261214.{json,md}`
  (payload **`24195f2ccf3abd8bb801662dab1f56bd4daa46e4f2e273fe35f31fa7f042a443`**, git `38a60a4`) + RERUN +
  RERUN2 + A1-репро — **байт-идентичны везде (детерминизм ×3/×4**, diff только `generated_utc`,
  MD sha256 ≡). **Продукт (заморожен для S7):** аллокатор = решётка клеток (cap_M1a, cap_M1b),
  uniform RISK 0.004/сделку, combined = union+NaN→0, per-семейные книги топ-cap/месяц по `z(dyield)`
  внутри семьи (направление в R, не инвертируется), NOMINAL %/мес = (cap_a+cap_b)·0.004·100.
  **Выбор (train primary, детерминированное правило):** PASS-клетка = X1..X6 с
  `mean≥2.914 ∧ raw p5≥−3 ∧ worst со стопом≥−3`; min-номинал, tie → выше p5; V0(10,10)=8.0 —
  якорь-повторитель S5 (в отбор НЕ входит). **Выбрана X5 (8,5), номинал 5.2 %/мес** (n_pass 4
  {X2,X3,X4,X5}; X6 mean 2.808 < 2.914; X1 raw p5 −4.899 < −3). **Гейт X5 (train, 3 primary ⇒ PASS):**
  mean **3.035** ≥ 2.914 **(True)**; raw p5 **−2.574** ≥ −3 **(True)**; worst raw −16.007 / со стопом
  **−3.0 (True)** → **n_primary_true 3/3 → verdict PASS**. Supporting: corr(семей) **0.180** ≤ 0.3 (True),
  both mean>0 (True), month-block CI **[1.578, 4.481]** LB>0 (True, B=2000 seed 20261214); **placebo
  False** (real 3.0350 vs q99 3.0416, B=200 seed 20261213 — честный supporting, не гейт).
  DD-оболочка X5 train: maxDD **raw −17.814 / stopped −4.806**; P(мес<−3 %)=0.0417 (2/48);
  n_months_below_floor 2. Решётка train (mean/p5/corr): V0 4.064/−4.408/0.326; X1 3.928/−4.899/0.373;
  X2 3.810/−1.853/0.335; X3 3.674/−2.383/0.376; X4 3.171/−1.853/0.141; **X5 3.035/−2.574/0.180**;
  X6 2.808/−3.221/0.155. **trainval (report-only, X5, 1560):** mean **1.913** (< 2.914), p5 −6.484,
  worst стоп −3.0, corr 0.115, CI [0.62, 3.207] LB>0, placebo 1.9126 < q99 2.2309 (False), DD raw
  −41.084 / stopped −18.47, P(мес<−3 %)=0.1094. Аудит: band `0.003<dyield<0.20` → n_kept **1560** =
  train 1143/val 417 (M1a train 574, M1b train 569), n_secid 138, n_month_train 48; **test-строк в файле
  0 / в агрегатах 0**; pit_flagged_rows 0; lookahead_ok true; продукт заморожен («dyield rule + costs
  (futures 2.1bp) + breadth allocator cap/семейство/месяц; selected X5»), nn_deployed false.
  Полный pytest **1967 passed exit 0** (1943 + 24). **VER-20261214-007 ЗАКРЫТ reduced-scope 2/2 PASS**
  (A1 байт-репро payload 1-в-1 + независимый пересчёт selection/гейта/DD 9/9 до 3 знаков, 24 passed;
  A2 слепое ревью 7/7, 0 BLOCKER / 0 MEDIUM / 3 LOW non-material — мёртвая `ballad` s6:200-201,
  счётчик `n_months`, хардкод аудит-счётчика по конвенции S5). **Чтение:** REDUCE сработал — снижение
  широты (cap/семейство/месяц, 8→8/5 позиций) выводит raw p5 из −4.408 в **−2.574** при mean 3.035 ≥
  2.914 и 3/3 primary ⇒ **S6 PASS, продукт заморожен для S7 — один `test`**; supporting placebo False
  на волосок (3.0350 vs q99 3.0416) и trainval mean 1.913 < 2.914 — честные оговорки (EXP-007 §7),
  PASS не гейтят. test не читался/не сжигался (0 test-строк); frozen (sf_ds1/events_e2/1m/O/v1/dividends
  raw/панель) read-only; цель/риск 0.4 %/сплит 70/15/15/геометрия не менялись; живая торговля запрещена
  (G7/G8) до S7 PASS. EXP-20261214-007; VER-20261214-007; TRIALS T-20261214-42 выполнено (PASS).
  **Следующее:** S7 — один `test` (продукт = аллокатор X5, заморожен; судья §7 Book-гейт на test;
  PASS → frozen+deploy+live (G7/G8), FAIL → test сжигается/развилка); согласование с владельцем перед
  запуском S7; полная 3×2 — только при кандидате/merge в `main`.

- **Дата:** 2026-12-14 (обновление-37, **S5 breadth-book REDUCE — книга продукта по умолчанию
  (правило `dyield` + издержки + широта M1a+M1b): mean выше цели, но левый хвост глубже −3 %/мес;
  REDUCE → снижение риска/широты; вход S6 allocator/DD готов**, ветка `wip/lp-net`, тег `sf-S5-done`).
  Пре-рег T-20261214-41 в TRIALS ДО прогонов. Реализация: `scripts/diag/sf_s5_20261214.py` (verbatim
  S4-функции `base_transform`/`z_by_month`/`book_from_score`/`delta_bootstrap`/`permute_within_month`/
  `sha256_file`/`git_sha`/`render_md`, БЕЗ импорта `sf_net`; + семейные книги, `combined_series` (union →
  NaN→0), `apply_monthly_stop` floor −3.0, `corr_books`, `mean_ci_lb` B=2000 seed 20261214,
  `breadth_placebo` B=200 seed 20261213, gate-bits) + `tests/test_sf_s5.py` (16).
  Канон `reports/sf-s5-20261214.{json,md}` (payload **`37b04082b6de040d8d957847c499fdad13fbabada174b2a54cc62a2283b6e7e2`**,
  git `7faf0d1`) + **RERUN байт-идентичен → детерминизм ×2; A1 — ещё один свежий прогон**.
  **Продукт по умолчанию** (после S4-KILL): per-семейные книги топ-10/мес × RISK 0.004 × 100 по
  месячному `z(dyield)` внутри `family×месяц` (M1a-short/M1b-long, направление в R, не инвертируется);
  combined = сумма семей; cost `event` (per-event cost_R, гейт) / `flat_0.069` (report); scope `train`
  (гейт) + `trainval` (report).
  **Гейт (3 primary, PASS ⇔ 3/3): `train` combined mean** 4.064 %/мес ≥ 2.914 **(True)**; raw месячный
  **p5 −4.408 ≥ −3.0 (False)**; worst со стопом floor −3.0 → **−3.0 (True)** → **n_primary_true 2/3 →
  verdict REDUCE**. Supporting: corr(семей) **0.326 ≤ 0.3 (False)**, both mean>0 (True), month-block CI
  **[2.253, 5.996] LB>0 (True)**, placebo real 4.064 ≥ q99 3.8529 (True). Книги (event, %/мес): M1a
  574/48 м 1.28/−2.872; M1b 569/48 2.784/−5.607; combined 1143/48 **4.064/−4.408/worst −13.529
  (стоп −3.0)**; flat (report) 3.764/−4.855. **trainval (report-only, 1560):** combined mean 2.611
  (< 2.914), p5 −6.901, worst −14.663 (стоп −3.0), corr 0.195, CI [0.977, 4.3] LB>0, placebo 2.6105 ≥
  2.5297; M1a 784/64 1.243/−2.539; M1b 776/64 1.368/−7.604. Аудит: band `0.003<dyield<0.20` → n_kept
  **1560** = train 1143/val 417 (drops le 63/ge 13); M1a train 574, M1b train 569; n_secid 138;
  n_month_train 48; **test-строк в файле 0 / в агрегатах 0**; pit_flagged_rows 0; lookahead_ok true.
  Полный pytest **1943 passed exit 0** (1927 + 16). **VER-20261214-006 ЗАКРЫТ reduced-scope 2/2 PASS**
  (A1 байт-репро — payload 1-в-1, diff только timestamp, независимый пересчёт mean/p5/corr/n_kept
  макс.Δ=0.000, 16 passed; A2 слепое ревью 8/8 пунктов пре-рега, **0 BLOCKER / 0 MEDIUM / 3 LOW
  non-material** — LOW-1 `month`-колонка в frozen sf_ds1 (~1 мес лаг у M1b, перезаписывается скриптом,
  числа не влияют) → трекер данных; LOW-2 commit+push после верификации; LOW-3 «OOF mean» → scope
  `train` зафиксирован пре-регом). **Чтение:** книга продукта по умолчанию даёт mean выше цели
  (диверсификация M1a+M1b), но train-p5 −4.408 и corr 0.326 указывают: 2×топ-10 (8 % нотионала/мес)
  слишком широко для лимита −3 %; **REDUCE = снижение риска/широты (не подгонка); S6 allocator/DD
  обязан учесть хвост/размер семей** (raw p5 после стопа semantics: пре-рег фиксирует p5 НЕ после стопа).
  test не читался/не сжигался (0 test-строк); frozen (sf_ds1/events_e2/1m/O/v1/dividends raw/панель)
  read-only; цель/риск 0.4 %/сплит 70/15/15/геометрия не менялись; живая торговля запрещена (G7/G8).
  EXP-20261214-006; TRIALS T-20261214-41 выполнено (REDUCE). **Следующее:** S6 allocator/DD (учёт
  хвоста/размера семей, снижение риска/широты) → S7 один `test`.

- **Дата:** 2026-12-14 (обновление-36, **S4 SF-Net KILL — сольный ранкер не бьёт правило `dyield`;
  продукт по умолчанию = правило + издержки + широта; вход S5 готов**, ветка `wip/lp-net`, тег
  `sf-S4-done`). Пре-рег T-20261214-40 в TRIALS (AMEND A1 входной фильтр `0.003<dyield<0.20` → популяция
  **1560 = train 1143/val 417**; AMEND A2 `ret_d` исключён — механическая утечка цели M1a → **d=17** =
  15 числовых + 2 family one-hot). Реализация: `src/nn_robot/models/sf_net.py` + `scripts/diag/sf_s4_20261214.py`
  (verbatim S1: двухстадийный OOF `y=z(net_R)`, `b1=dot(y,dy)/dot(dy,dy)`, `res=y−b1·dy`, 6 expanding
  month-блоков, purge 21д, блок 0 skip; Arch-A MLP/B feature-attn ×2; 5 сидов {7,11,15,19,23}; первичный =
  Arch-A 5-сид. ensemble mean БЕЗ best-of-N; Arch-B/combined10 — report-only; full-batch, epochs 400,
  Adam lr 1e-3 wd 1e-4, MSE+0.5·hinge 1024 пар, AMP bf16 loss fp32, `use_deterministic_algorithms(True)`,
  `require_cuda` fail-fast) + `tests/test_sf_s4.py` (14, вкл. leak-guard `|corr(фича,R)|<0.5` на M1a).
  Канон `reports/sf-s4-20261214.{json,md}` (payload **`0fc7005424f49a29c82e891c155e082fd0ab844a6836451e357cc7b6ed133ccc`**,
  run_dir `RUN-s4-79a57e6`); **RERUN байт-идентичен (детерминизм ×2), A1 — третий свежий GPU-прогон ×3**.
  **Первичный (train-OOF, event_cost): Δ к blind(dyield) +0.109 %/мес, CI95 [−0.386, +0.679] → CI LB ≤ 0 →
  KILL** (гейт Δ≥0.15 и CI LB>0 — False); книга канала 3.114 vs blind 3.005 %/мес; resid_ic 0.0777;
  per-seed train seed7 −0.019/seed11 +0.217/seed15 +0.014/seed19 −0.045/seed23 +0.019 (сидовая дисперсия =
  шум). **Placebo** (perm `pred_resid` в месяце, B=200 seed 20261213): real 0.109 < **q99 0.2723** → False.
  **Гейт-биты n_bits_true 2/5** (только константные инварианты frozen S3) → **verdict KILL**.
  **w-ladder** {w0.1 +0.017, w0.2 +0.072, w0.3 +0.127, w0.5 +0.081} — монотонного усиления нет (в шуме).
  **trainval (report-only, 1560):** Arch-A ens +0.238 (LB ≤0) / Arch-B seed-11 +0.549 / combined10 +0.165
  (LB −0.334). Аудит: n_kept 1560 (drops le 63/ge 13), n_secid 138, n_month_train 48, test-строк в файле
  **0** и в агрегатах **0**, pit_flagged_rows 0, lookahead_ok true, d_in 17. Полный pytest **1927 passed
  exit 0** (1913 + 14). **VER-20261214-005 ЗАКРЫТ reduced-scope 2/2 PASS** (A1 байт-репро: payload + 4
  OOF-parquet sha 1-в-1, спот-числа 1-в-1, 14 passed; A2 слепое ревью 13/13 пунктов пре-рега, 0 BLOCKER /
  0 MEDIUM / **2 LOW non-material** — LOW-1 `render_md` вложение `ensemble`-ключа: полная таблица конфигов
  только в JSON, display-only, вердикт не затронут; LOW-2 константные гейт-биты из frozen S3 — инвариант по
  конструкции; приняты, код после канона не менялся). **Чтение:** S4 подтверждает SIGNAL-FORGE
  KILL-семейство (S1/S2/S4) — информация SF-DS1 уже исчерпана линейным правилом `dyield`, нелинейный
  ранкер Δ≈0; **NN не деплоится; продукт по умолчанию = правило `dyield` + издержки (futures-нога 2.1 бп) +
  широта**; `fed_to_s4=[]` подтверждён. test не читался/не сжигался; frozen (sf_ds1/events_e2/1m/O/v1/
  dividends raw/панель) read-only; цель/риск 0.4 %/сплит 70/15/15/геометрия не менялись; живая торговля
  запрещена (G7/G8). EXP-20261214-005; TRIALS T-20261214-40 выполнено (KILL). **Следующее:** S5
  decision/ensemble (S4-KILL: продукт = правило + издержки + широта) → S6 allocator/DD → S7 один `test`.

- **Дата:** 2026-12-14 (обновление-35, **S3 SF-DS1 PASS — единый событийный датасет M1a+M1b собран,
  гейт-биты 0/0/true, вход S4 готов**, ветка `wip/lp-net`, тег `sf-S3-done`).
  `scripts/diag/sf_ds1_20261214.py` + `tests/test_sf_ds1.py` (7 passed) →
  `reports/sf-ds1-20261214.{json,md}` (payload **`71bab0fc8147640be976f1f7c6c68cef337afb1528bf0ddac488af85acd16b58`**,
  parquet `data/processed/sf_ds1/RUN-20261214-164954-sfds1/sf_ds1.parquet` sha **`130A8DE7…`**; RERUN
  байт-идентичен — детерминизм ×2 (все 4 RUN-каталога + эталон `.tmp/sf-ds1-canon-20261214/` 1-в-1),
  без RNG). Состав: **M1a** (ex-date short, E2DS2 verbatim: R/sigma/dyield/gap/ret_*/value_20/seg/
  cost_R_stock, 784 = train 574/val 210, test-строк 0 в файле) + **M1b** (объявление дивидендов, long 5д:
  declared_date из dividends raw против xsec1-панели, event-day = первый panel-день ≥ declared
  (`searchsorted side='left'`), R=`+(c[i+5]/o[i]−1)/σ`, σ = readiness raw 19-return ddof=1 (окно до i−2,
  defensive guard i<22→NaN, байт-нейтральный), дропы: no_panel 0/len<25 0/i<21 40/i+5≥len 3/dup 26 →
  kept **1147** = 622/230/295 (295 — только audit)). Артефакт **1636 = train 1196/val 440**;
  cost: `cost_frac 0.00021` (futures-нога S2) у обеих семей, M1a сохраняет E2DS2 `cost_R_stock`.
  **Гейт (пре-рег T-20261214-39, до прогонов): `test_events_in_aggregates` 0 ✓, `pit_flagged_rows` 0 ✓,
  `lookahead_ok` true ✓**; audit: `n_test_events_read_but_never_used` 295 (test не агрегирован);
  M1b secid 159 (train+val), месяцы 72, **rate 11.83/мес**, day-range 2018-11-13…2025-04-23;
  `sigma_rc_vs_e2` n 784, median/p90 reldiff 0.0, max 1.748992 (LSNG), n>1e-3 35 (clip-строки, рабочая
  σ = канон E2DS2); `m1a_d_ex_panel_coverage` 784; overlap M1b-day/M1a-d_ex 17; co-clearing M1a 17
  (parity с E2/S1). pytest **1913 passed exit 0** (лог `logs/console/20261214_165043_-m.log`).
  **VER-20261214-004 ЗАКРЫТ reduced-scope 2/2 PASS** (A1 байт-репро — canon+rerun payload/parquet 1-в-1,
  masked-JSON/MD identical, spot-check M1a/M1b пересчётом, `seg=='test'` строк 0; A2 слепое ревью —
  0 BLOCKER / **1 MEDIUM (латентный)** `_ex_date_after` диагностическая колонка `d_ex` M1b +
  overlap-бит, событийный день/фичи/гейт не затронуты (трекер перед использованием d_ex M1b) /
  1 LOW `lookahead_ok`-константа; код после канона не менялся — только docs). **Чтение:** целевая
  конфигурация широты (M1a + M1b) реализована; S4 SF-Net — **безусловная волна**, вход =
  `sf_ds1.parquet` (1636 строк train/val), обучение не зависит от выбора каналов S1 (fed_to_s4=[]).
  test не читался/не сжигался; frozen (events_e2/1m/O/v1/dividends raw/панель) не тронуты; цель/риск
  0.4 %/сплит 70/15/15/геометрия не менялись; живая торговля запрещена (G7/G8). EXP-20261214-004;
  TRIALS T-20261214-39 выполнено (PASS). **Следующее:** S4 SF-Net (обучение, безусловно; гейт модели =
  Δ книги к `dyield` ≥ +0.15 %/мес, CI LB>0) → S5 decision/ensemble → S6 allocator/DD → S7 один `test`.**

- **Дата:** 2026-12-14 (обновление-34, **S2 cost-ladder: `futures-only` — только фьючерсная нога на Q5
  проходит бюджет `cost_R ≤ 0.069σ`; акционные каналы KILL (кроме `_auc` PARTIAL)**, ветка `wip/lp-net`,
  тег `sf-S2-done`).
  `scripts/diag/sf_s2_20261214.py` → `reports/sf-s2-20261214.{json,md}`
  (payload **`5fa0e2364b50430295a4152006729ec449cd899e69ed91588afe20f278eb6a81`**, RERUN байт-идентичен,
  детерминизм ×2, без RNG, seed не нужен; события E2DS2 784 = train 574/val 210, test-строк 0,
  co-clearing дублей `(secid,d_ex)` 17 сохранены (parity с blind/S1), secid 138, месяцы train 48/val 17,
  1m прочитано 138/missing 0). Пре-рег T-20261214-38 (TRIALS 1844–1892, до прогона); гейт = PLAN строка
  482, **только по издержкам** (IC/Δ книги не гейт): на Q5∧capacity подвыборке канала `median cost_R ≤
  0.069σ ∧ p90 ≤ 0.10σ` → pass; `median > 0.10σ` → kill («только фьючерсная нога»). **Каналы
  (медиана/p90 / вердикт, rate/мес):** `_fut` (2.1 бп / σ, без принтов/ёмкости) n156 **0.01241/0.02384 →
  PASS** (5.0323); `_auc` (оба принта 09:59/18:45, `2C`) n26 **0.07295/0.12621 → PARTIAL** (2.1667,
  n_skipped_capacity 93 — capacity/feasibility bottleneck), `_0959` (вход принтом 09:59, `2C+1h`) n135
  **0.10829/0.22853 → KILL** (4.3548, −21 entry_ok), `_1845` (выход принтом 18:45, `2C+1h`) n124
  **0.10677/0.20562 → KILL** (4.0, −32 exit_ok), `cont` (`2C+2h`, E1 verbatim) n156 **0.16911/0.50323 →
  KILL** (5.0323). wave_gate: passed `['_fut']`, partial `['_auc']`, killed `['_0959','_1845','cont']`,
  **futures_only true**. Ladder-hits: cont 0.2133; _0959/_1845/_auc 0.1118 (auc краем, med 0.07295 чуть
  выше бюджета); `_fut` 0.069 и 0.0106; stress ×1.5 сохраняет порядок (fut 0.0186/0.0358). Audit:
  `n_test_events_read_but_never_used=0`, `test_events_in_aggregates=0`,
  `cont_recompute_vs_cost_R_max_abs_diff=0.0` (E1-сверка на 780 costed), `n_q5=156`; pytest **1906 passed
  exit 0**. **Чтение:** S3/SF-DS1 и S4/SF-Net строятся на **фьючерсной cost-ноге** (2.1 бп); акционные
  непрерывные/сегментные каналы на Q5-событиях не торгуемы под 0.069σ (подтверждает F1-KILL аукционного
  пути M1 и S0e/S0f); S4 обучение безусловно (S2 её не меняет); `_auc` PARTIAL (не KILL) — при
  появлении ликвидных аукционных событий вне Q5 пересмотр только с новой пре-регистрацией.
  test не читался/не сжигался; frozen (events_e2/1m/O/v1) не тронуты; цель/риск 0.4 %/сплит 70/15/15/
  геометрия не менялись; живая торговля запрещена (G7/G8). EXP-20261214-003; TRIALS T-20261214-38
  выполнено (futures-only); VER-20261214-003 ЗАКРЫТ (reduced-scope 2/2 — A1+A2 PASS);
  **Следующее:** S3 SF-DS1 (на фьючерсной cost-ноге) → S4 SF-Net (безусловно) → S5 decision/ensemble →
  S6 allocator/DD → S7 один `test`.

- **Дата:** 2026-12-14 (обновление-33, **S1 channel screen K1–K4: FAIL — ни один канал не даёт Δ
  к blind `dyield`; `fed_to_s4=[]`; S4 остаётся безусловной**, ветка `wip/lp-net`, тег `sf-S1-done`).
  `scripts/diag/sf_s1_20261214.py` → `reports/sf-s1-20261214.{json,md}`
  (payload **`e88ea0b64abe1dcb3187d8986662defb0b6f223ccf6ebe7a1f870e7b1617f31f`**, RERUN байт-идентичен,
  детерминизм ×2, seed 20261214; события E2DS2 784 = train 574/val 210, test-строк 0, co-clearing дублей
  `(secid,d_ex)` 17 сохранены как события (parity blind/канал — в отличие от S1e-дропа), secid 138,
  месяцы train 48; двухстадийный OOF (6 expanding месяц-блоков, purge 21д, fit < block_start−21д,
  skip len(fit)<40), остаток `res = z(net_R) − b1·z(dyield)` OLS ridge λ=1e-2, скор `dy_z + w·pz`
  (w=1.0 канон), книга топ-10/мес × 0.004 × 100 %/мес, Δ к blind, month-block bootstrap B=2000
  seed-per-channel; cost-режимы `event_cost` (гейт)/`flat_0.069` (report); вход 09:59, K2 — 1m
  аукцион MSK<10:00 (`n_skipped_no_0959` 169, report), K4 — IV/skew из O-панели (4 secid)).
  **Гейт волны (Δ ≥ +0.15 %/мес ∧ CI LB>0): FAIL у всех —** K1 (EB имя/история, `k1_eb`) n_oof 458
  Δ **−0.138** [LB −0.277, UB −0.002] (share-of-names 0.711 PASS, но Δ нет; resid-IC 0.061),
  K2 (1m аукцион) n_oof 482 Δ **+0.001** [−0.239, +0.257] (resid-IC 0.1631), K3 (day cross-section
  `k3_*`+`mkt_ret_20`/`mkt_vol_20`) n_oof 482 Δ **+0.048** [−0.099, +0.219] (resid-IC 0.1354),
  K4 (O_* IV/skew) n_oof 482 Δ **−0.074** [−0.170, +0.006] (**coverage-limited: n_covered_OOF 15 < 30,
  all train+val 21** — 4 secid, неинформативно; resid-IC −0.0569). `passed_any_channel=false`,
  **`fed_to_s4=[]`** — в S4 ничего не подаётся; **S4 (обучение SF-Net) — безусловная волна**
  (входы S1 не выбирают). Report-only: resid-IC (IC дискредитирован как гейт по S0b) 0.061/0.1631/
  0.1354/−0.0569; w-лестница {0.1..0.5} и LGBM-res не выходят из шума (K1 LGBM None — нет `_z`-колонок);
  flat_0.069 повторяет направление (K1 −0.136/K2 +0.03/K3 +0.063/K4 −0.068). Blind-база (event_cost)
  1.107–1.160 %/мес, p5 −2.591. **Kill по пре-регу → продукт-минимум: правило `dyield` + издержки +
  широта**; S1-fail не блокирует S4. Audit: `n_test_events_read_but_never_used=0` (в E2DS2 0 строк
  `seg=='test'`); pytest **1906 passed exit 0**. EXP-20261214-002; TRIALS T-20261214-37 выполнено
  (FAIL); **VER-20261214-002 ЗАКРЫТ reduced-scope 2/2 PASS (A1 байт-репро payload 1-в-1 35/35 + A2
  слепое ревью, 0 BLOCKER / 1 MEDIUM M1 merge-инфляция K2–K4 — вердикт не влияет, принят документированно /
  4 LOW)**; journal 2026-12-14. test не читался/не сжигался; frozen (events_e2/1m/O/v1) не тронуты;
  цель/риск 0.4 %/сплит 70/15/15/геометрия не менялись; живая торговля запрещена (G7/G8).
  **Следующее:** S2 cost-ladder (медиана `cost_R ≤ 0.069σ`) → S3 SF-DS1 → S4 SF-Net (безусловно) →
  S5 decision/ensemble → S6 allocator/DD → S7 один `test`.**

- **Дата:** 2026-12-14 (обновление-32, **S1e — фильтры входа поверх недельной позиции НЕ дают Δ;
  книга остаётся событийной F2+F1; KILL по пре-регу**, ветка `wip/lp-net`, тег `sf-S1e-done`).
  `scripts/diag/sf_s1e_20261214.py` + движок `src/nn_robot/signal/s1e.py` (committed `3492fe9`) →
  `reports/sf-s1e-20261214.{json,md}` (payload **`18754ba37da710e1…0405c6a3`**, RERUN байт-идентичен,
  детерминизм ×2, seed 20261214; 60 ликвидных имён, 2019-01…2025-04, вход 09:59 single-print, барьеры
  на 1m, H=10 managed half@+1R/BE/rest@+3R, SL 5 %, cost_R 0.075, 101 244 принта, месячная топ-10
  книга, 0-fill 76 мес). **Материальный фикс:** co-clearing дубли `(secid,d_ex)` в `events_e2`
  (LKOH/CHMF/MAGN/EUTR) и same-day dividend-маппинги давали **точные дубль-сделки F1=13/F2=6**
  (двойной счёт позиции) → детерминированный дроп `(secid,entry_day)` в `main()`
  (`n_dup_dropped_F1/F2`). **Гейт (Δ≥+0.15 %/мес ∧ CI LB>0, пре-рег T-20261214-36): FAIL у всех —
  F1 (M1b long) n308 Δ −0.7418 [LB −1.127, p>0 0.0005] hit 0.38, F2 (M1a short ex-day) n280 Δ −0.3388
  [LB −0.732] hit 0.44, F3 (price) n910 Δ −0.4063 [LB −0.828] hit 0.49 (placebo 0.065); F4 GBDT —
  `run:false` (F1–F3 не прошли); placebo p>0.01 у всех, FDR q 0.195–0.395. F0_blind n 68 811: hit 0.4771,
  книга **+0.2993 %/мес** (value-тильт топ-10, не альфа), p5 −2.455. **Kill → книга = события F2+F1**
  (n 588, hit 0.4065, mean_R_net −0.171, **книга −0.4197 %/мес**, p5 −2.1397, Δ −0.719 [LB −1.104],
  cap3_greedy −0.3856); диспетчер (managed-выход, часовой цикл = диспетчер без альфы S0e) и управление
  сохраняются. Капитал/ГО: 8 %/позицию, ≤3 = 24 % < 35 % → `go_ok:true`, est_concurrency_top10 4.76.
  Audit: test 125 931 строк маски, **0 в агрегатах** (457 329 train/val); n_skipped_no_0959
  F0 2579/F1 24/F2 7/F3 32; n_purged_boundary_F1 1. EXP-20261214-001; TRIALS T-20261214-36 выполнено
  (KILL); **VER-20261214-001 ЗАКРЫТ reduced-scope 2/2 PASS (A1 байт-репро + A2 слепое ревью,
  0 BLOCKER/0 MEDIUM)**; journal 2026-12-14. test не читался/не сжигался; frozen (panel/events_e2/dividends/1m) не
  тронуты; цель/риск 0.4 %/сплит 70/15/15/геометрия не менялись; живая торговля запрещена (G7/G8).
  **Следующее:** S1-family screen (S1) каналы K1–K4 → S2 cost-ladder → S3 SF-DS1 → S4 SF-Net (безусловная) → S5 decision/ensemble → S6 allocator/DD
  → S7 один `test`.**

- **Дата:** 2026-12-14 (обновление-31, **S0f — недельная позиция + часовое управление: горизонт решает
  издержки, управление решает хвост, но не альфу**, ветка `wip/lp-net`, тег `sf-S0f-done`).
  `scripts/diag/sf_managed_exit_probe_20261214.py` → `reports/sf-managed-exit-probe-20261214.json`
  (60 ликвидных имён, 2019–2024, **69 358 имя-дней**, горизонт 10 дней, long): при **SL 5 %**
  **`cost_R` = 0.075** (против **0.331** при часовой сделке и 0.004 на фьючерсе) ⇒ «ловить 5–15 % за неделю»
  в 4.4 раза дешевле по издержкам, чем часовые сделки. Форма выхода при одних входах: plain TP15/SL5 —
  hit 42.4 %, mean gross R **+0.044**, p5 −3.53 %; **managed (половина на +5 %=+1R, BE, остаток до +15 %)** —
  hit **45.0 %**, mean gross R +0.019, p5 **−3.24 %**. ⇒ управление поднимает hit (+2.6 пп) и срезает
  левый хвост, но средний R не увеличивает (победители обрезаются); blind-вход ≈ 0 (net −0.03…−0.06).
  Капитал сходится: ноционал 0.4 %/5 % = **8 % капитала**, ≤3 позиции = 24 %, три убытка = −1.2 %.
  Добавлена волна **S1e** + T-20261213-35 (гейт: Δ книги к blind ≥ +0.15 %/мес, CI LB > 0; hit ≥45 %;
  cost_R ≤0.075 акции / ≤0.01 фьючерс; p5 ≥ −3 %). test не читался; frozen не тронуты; цель/риск/сплит
  не менялись; живая торговля запрещена (G7/G8).

- **Дата:** 2026-12-14 (обновление-30, **S0e — часовой цикл: каденция = диспетчер, не альфа**,
  ветка `wip/lp-net`, тег `sf-S0e-done`). `scripts/diag/sf_hourly_probe_20261213.py` →
  `reports/sf-hourly-probe-20261213.json` (6 ликвидных имён, 2022, **15 206 часовых баров**, 1m→часы MSK):
  средний **|ход за час| 53.5 бп**, медианная часовая σ **56.6 бп**, спред+комиссия акций **27.5 бп**
  (≈ половина среднего хода); IC(реверс 1ч→следующий) **+0.015**, кросс-секционная книга час→час k=3
  **−1.49 бп/сделку** (t −1.36, IR год −2.3) ⇒ наивный часовой реверс не работает. При SL = 2σ_час = 113 бп:
  **`cost_R` акции 0.331** (цель 0.069 — не проходит), **фьючерс 2.1 бп → 0.019** (проходит).
  ⇒ часовой цикл экономически возможен **только на фьючерсной ноге / аукционных принтах**; его роль —
  диспетчер (вход в 09:59/18:45, досрочный выход, реакция на события), альфа остаётся событийной.
  Правило ограничивает сделки, не решения: ≈11 основных + 5 вечерних слотов ⇒ ~70 тыс. «имя-час» кандидатов
  в месяц при капе 10 (отбор ~1:7000) ⇒ скор сопоставим между часами (кросс-секционная нормировка на час).
  Добавлена волна **S1d** + T-20261213-34. test не читался; frozen не тронуты; цель/риск/сплит не менялись;
  живая торговля запрещена (G7/G8).

- **Дата:** 2026-12-13 (обновление-29, **S0d — разрешение баров: дневной бар занижает базу TP-first на 4.6 пп**,
  ветка `wip/lp-net`, тег `sf-S0d-done`). `scripts/diag/sf_resolution_probe_20261213.py` →
  `reports/sf-resolution-probe-20261213.json`: 12 самых ликвидных имён с 1m, **2022-01…2023-06**, 4 224 имя-дня,
  одинаковые входы и барьеры. При **5 %/2 %/5д** P(TP раньше SL): **дневки 18.2 % vs минутки 22.8 %**
  (**Δ +4.6 пп**; «дневки сказали SL, минутки — TP» в **5.5 %** случаев, обратно 2.6 %); при **3 %/1.5 %**:
  27.4 % vs 30.8 % (Δ +3.4 пп). ⇒ требуемый лифт к базе — **×2.40**, а не ×2.82; **все S1c-прогоны — на 1m,
  вход по принту аукциона 09:59**, дневной бар — только быстрый скрин. Разрешения: дневки 494 имени 2016–2026;
  минутки ~300 имён 2019-01…2026-12 (~657 тыс. баров/имя); часовок как стора нет (агрегируются из 1m).
  Вывод «движение ценовыми сигналами не ловится» не изменился. test не читался; frozen не тронуты;
  цель/риск/сплит не менялись; живая торговля запрещена (G7/G8).

- **Дата:** 2026-12-13 (обновление-28, **S0c — проверка гипотезы «ловить недельные движения 3–10 %»**,
  ветка `wip/lp-net`, тег `sf-S0c-done`). `scripts/diag/sf_weekly_probe_20261213.py` →
  `reports/sf-weekly-probe-20261213.json` (панель train/val, 455 820 имя-дней, барьеры по daily high/low,
  **SL-первым**). **Поставка есть:** ход ≥3 %/5д у **82.2 %** имя-дней (**3 346/мес**), ≥5 % — **58.6 %**
  (2 384/мес), ≥10 % — **25.1 %** (1 021/мес). **Но база низкая:** P(TP раньше SL) при 5 %/2 % = **19.4 %**,
  нужно **54.7 %** (лифт **×2.82**); 10 %/2 %: база 7.8 %, нужно 31.9 % (×4.09); 3 %/1.5 %: 25.9 % → 65.9 %
  (×2.55). Простые ценовые сигналы дают лифт **0.68–1.25** (лучший reversal_5 ×1.25; книги −0.63…−2.54 %/мес)
  ⇒ «движение вообще» ценовыми фичами не ловится; лифт должен дать **событие с вынужденным контрагентом**.
  Первый измеренный кандидат: **M1b (объявление) +0.574σ/5д** (лонг) ≈0.57R gross / 0.38R net при SL 2 %
  ⇒ ~1.5 %/мес при 10 сделках без ранкера. Добавлена волна **S1c weekly-move screen** (T-20261213-33;
  гейт `hit ≥ required`, bootstrap CI LB>0, placebo p≤0.01, n≥25/кв). test не читался; frozen не тронуты;
  цель/риск/сплит не менялись; живая торговля запрещена (G7/G8).

- **Дата:** 2026-12-13 (обновление-27, **S0b — перепроверка «дойдёт ли план до обучения и окупится ли»:
модель НЕ бьёт бесплатное правило; гейт переведён с IC на Δ книги; обучение сделано безусловным**,
ветка `wip/lp-net`, тег `sf-S0b-done`). **Измерено (train/val, `test` не агрегировался):**
`scripts/diag/sf_readiness_20261213.py` → `reports/sf-readiness-20261213.json`;
`scripts/diag/sf_path_probe_20261213.py` → `reports/sf-path-probe-20261213.json`.
**Readiness:** 1m-покрытие событий **99.91 %** (178/179 имён) → path-ветвь возможна; M1a **35.7 события/кв**
(медиана 40, min 5), M1b 34.8 (медиана 26) ⇒ гейт «n ≥ 40/кв» **был невыполним** и исправлен на
«mean ≥ 25 ∧ median ≥ 20»; M1b на 1 дне: шорт **−0.142σ** (лонг +0.142σ), на 5 днях **+0.574σ** (лонг).
**Главное:** на E2DS2 (574 train, 34 OOF-мес, 458 событий, per-event cost) blind `dyield` = **1.107 %/мес**,
ridge-остаток 1.195 (**+0.087 CI [−0.093,+0.275]**), GBDT-остаток 1.227 (**+0.120 CI [−0.063,+0.319]**),
GBDT-на-`R` 0.782 (**−0.326**), **оракул 2.297 (+1.189 CI [+0.634,+1.838])**; на daily-пуле blind 1.528 vs
ridge 1.312–1.421 (**модель хуже правила**). **IC дискредитирован как гейт:** ridge IC 0.248 (median 0.321),
GBDT 0.130 — книга при этом хуже blind. **Решение:** гейт модели = **Δ книги к `dyield` ≥ +0.15 %/мес
с блочным bootstrap CI LB > 0**; добавлена волна S1 «channel screen» (K1 имя/история OOF-TE+EB,
K2 микроструктура дня входа, K3 кросс-секция, K4 опционная IV как вход) — гейт канала Δ ≥ +0.10…+0.15 при
CI LB>0; **S4 (обучение SF-Net) — безусловная волна**, S1 не может её отменить (только выбирает входы).
План/ADR/промпт обновлены; TRIALS T-20261213-32 (channel screen) пре-рег, T-27 гейт исправлен.
test не читался (870 в readiness — только сегментная маска, 0 в агрегатах; path-probe 0);
frozen не тронуты; цель/риск 0.4 %/сплит 70/15/15 не менялись; живая торговля запрещена (G7/G8).

- **Дата:** 2026-12-13 (обновление-26, **новый план [PLAN-20261213j «SIGNAL-FORGE»](research/PLAN-20261213j-signal-forge.md)
  + [PROMPT-20261213j-short](research/PROMPT-20261213j-short.md) + [ADR-0033](decisions/ADR-0033-signal-forge-ranking-object.md);
  ветка `wip/lp-net`, HEAD `b7bcca8` + этот коммит). **Диагноз F3 числом:** гейт `LB(EV̂)₉₀ ≥ 0.72`
  при `q = 1.4086` требует `EV̂ ≥ 2.1286`, а max `EV̂ = 0.3998` ⇒ гейт пуст для **любой** модели
  (не «нет сигнала»: слепой Q5 на val = n 32 / **+0.7765R** / hit 0.625).
  **Замер S0 (новые артефакты, детерминизм seed 20261213, `test` не агрегировался):**
  `scripts/diag/plan_signal_forge_20261213.py` + `reports/plan-signal-forge-20261213.json`
  (sha256 `65F0FCB6…279FA0`, **детерминизм ×2 — повтор побайтово**); `scripts/diag/plan_family_supply_20261213.py` +
  `reports/plan-family-supply-20261213.json` (sha256 `5F8DC395…50E5`).
  **Числа:** пул M1 767/64 мес = 11.98/мес (медиана **9**), **n_eff при капе ≤10 = 6.906 сделок/мес**
  ⇒ требуемый EV **1.0548R** (а не 0.7285); **потолок M1 оракулом (top-10 по реализованному R):
  2.017 %/мес = 6.17 %/кв** при cost 0.2133, 2.416/7.42 %/кв при 0.069, **2.577/7.93 %/кв** при 2.1 бп
  ⇒ на одном M1 цель 9 %/кв недостижима даже при 100 % точности ранжирования;
  лестница навыка (cost 0.069): ρ 0→0.812, 0.2→0.999, 0.3→1.101, 0.4→1.215 %/мес (blind dyield 1.081);
  solver: **3 семейства при cost 0.069 требуют ρ ≈ 0.176** (при 0.2133 — 0.541); DD-симуляция
  (копула, 4000 путей): 3 сем./0.069/ρ0.4/corr0 → mean **3.724 %/мес**, p5 −2.86 %, но **4.7 % месяцев
  < −3 %** ⇒ месячный стоп обязателен; широта в наличии: M1a 13.33/мес, **M1b announcement 822/11.42**,
  M1c 12.53, M2 ~94.7 тыс (EV 0.0078R — только контекст), опционы 25 618 parquet, панель 457 329 train/val строк
  /253 имени/2337 дней. **Следующее — S1 family screen** (M1b/M6/M8/M1c: `n ≥ 40/кв`, `mean net R ≥ 0.30`
  при cost 0.069, `hit ≥ 0.55`, `|corr M1a| ≤ 0.3`, placebo p≤0.01, FDR) → **S2 cost ladder**
  (медиана `cost_R ≤ 0.069σ`) → S3 SF-DS1 → S4 SF-Net (IC ≥ 0.20) → S5 decision/ensemble
  (book ≥ 2.914 %/мес, p5 ≥ −3 %) → S6 allocator/DD → S7 один `test`. Git: каждая волна —
  commit + tag `sf-S<n>-done` + push + STATE/NEXT/journal/TRIALS. test не читался (293/0); frozen не тронуты;
  цель/риск 0.4 %/сплит 70/15/15/геометрия не менялись; живая торговля запрещена (G7/G8).

- **Дата:** 2026-12-13 (обновление-25, **F3 полный 10-конфиг GPU-канон — честный BLOCKED (fail-closed); детерминизм ×3; reduced-scope verification 2/2 (A1+A2) PASS; теги `ff-F3-done` + `ff-F3-verified`**,
  ветка `wip/lp-net`, HEAD `f50fac6`). Канон `reports/ff-f3-RUN-20261213-094126-f50fac6.{json,md}`
  (payload `c4be12da2f937b6b…`); **RERUN ×2 без коммитов** (`121648`/`165048`) + **A1 репро с нуля `193432`** —
  payload **1-в-1** и все 3 фрейма (`val_selected bb5f7b83…`/`config_table 5214940c…`/`val_pred 65762de5…`)
  **1-в-1** (все на `f50fac6`); фреймы gitignored `data/processed/ff_f3/RUN-*-f50fac6/` + manifest.
  **Вердикт BLOCKED:** conformal-селекция `LB(EV̂) 90 % ≥ 0.72` (q=1.4086, n_calib 463, mean_resid −0.0237
  ≈ несмещён) **не выбрала ни одного val-события** (`n_eligible_val=0/210`) ⇒ realized n=0, coverage 0.0 < 0.6
  ⇒ fail-closed BLOCKED (не false-PASS). Причина числом: max EV̂_val **0.3998R** ⇒ max LB **−1.0088** ≪ 0.72 —
  потолок модели ниже селекционного порога арифметически; модель НЕ дегенеративна (EV̂ −0.067…+0.400),
  несмещена OOF (mean_actual 0.1201 vs mean_pred 0.0964); ECE 0.1937/Brier 0.2560 (n_pos 111).
  CPCV-6 на полном окне непуст (n_oof=463, best seed15/enc 0.0964R; seed_median 7:0.032/11:0.041/15:0.072/
  19:0.040/23:0.049). **A0 (слепой Q5, val, те же капы): n=32, +0.7765R, hit 0.625**; Δ(model−A0) NaN (0 сделок).
  Audit: test read/never-used **293**, test_in_aggregates **0**; n_val_in_trunk 0; n_val_in_cfgsel 0;
  aux_leak_trained 0 (aux_leak_excluded 399 — train-only по конструкции); модель-входы только E2DS2/frozen (A9).
  pytest весь exit 0 (test_forced_flow.py — 17 passed, CUDA). test не сжигался; frozen read-only;
  цель/риск 0.4 %/сплит 70/15/15/геометрия не менялись; живая торговля запрещена (G7/G8).
  **Честный вывод:** модельный канал отбора M1 даёт **пустой портфель** — **F3-модель НЕ финансирует F4/F5**
  через свой канал (селективный протокол `LB(EV̂)≥0.72` недостижим при потолке модели); **M1 в книге остаётся
  в непрерывной форме E1** (Q5 net R 0.558/hit 0.679, измерено ранее) — согласуется с E2 (стена в информации
  фич, не в протоколе/форм-факторе; oracle-потолок T0.3 0.9324 достижим). **Следующее:** M1-E1-книга + M2-нога
  (PASS F6) — кандидат портфеля; развилка владельцу (пере-таргет / другой класс сделки / только новый
  информационный вход — W3 forward-сбор ADR-0022 фоном, не гейт); F4 аллокатор/DD и F5 один test — только
  при новом кандидате.
- **Дата:** 2026-12-13 (обновление-24, **F3 структурная forced-flow модель реализована, smoke ×2 byte-identical; канон + 3×2 verification — отдельная задача**,
  ветка `wip/lp-net`, commit `d0dba18`; TRIALS T-20261211-23 + аменды A1..A10).
  Стек: `src/nn_robot/models/forced_flow.py` (1802) + `src/nn_robot/models/m1_encoder.py` (130) +
  `scripts/ff_f3.py` (294) + `configs/forced_flow.yaml` (блок `f3:`) + `tests/test_forced_flow.py`
  (**11 passed, pytest exit 0, CUDA**). Контракт: A2 конечн.-горизонт first-passage
  `EV_R(a,b)=[p_tp·a−p_sl·b+p_to·E[x_to]−c0]/b` (c0=cost_R, без σ-скейла), решётка a,b∈[0.5,5] step 0.25,
  `b≥c0/0.069`; A3 CPCV-6 внутри train → выбор конфига по OOF-train (5 сидов × encoder on/off), фит на
  train-only, гейт на val; A4 conformal LB(EV̂)0.90≥0.72 + капы ≤1/(d_ex,secid)/≤3/день/rate; A5 hinge на
  train-only day-boot LB; A7 A0=blind Q5 на те же val+капы (beat +0.15R, kill <+0.05R→F6); A9 энкодер читает
  ТОЛЬКО E2DS2 `events_e2.parquet`; A10 placebo d_ex-reshuffle в месяце. Гейт 7 бит на val (EV≥0.72∧hit≥0.70∧
  n≥100∧CI LB(EV)>0.30∧ECE≤0.05∧Δ≥+0.15R∧placebo q99), coverage<0.6→BLOCKED, kill Δ<+0.05R.
  **Материальные фиксы до smoke:** (1) корень дивергенции loss — `M1Encoder._sum` использовал ±1e9 sentinel
  для pmin/pmax, **592/784** E2DS2 событий имеют пустые вечерние окна → голова ±1.4e8 → NLL=NaN; фикс
  ±inf-sentinel (`torch.where(m.bool(), df, ±inf)`) + `torch.isfinite`-fallback (torch.nanmin/nanmax в сборке
  НЕТ — AttributeError, обойдено намеренно; verbose-min/max теперь конечны). (2) `ev_mean=−inf` (нерешабельная
  строка) → hinge=inf → loss=inf; фикс finite-masked mean. (3) мёртвые smoke-reductions починены:
  `rules_grid` прокинут в `_train_trunk/_cpcv_oof/_train_event_model` (в полном каноне rules_grid==cfg →
  байт-нейтрально), smoke b-решётка до полного рубежа 5.0.
  **Честность feasibility:** cost_R в R-единицах (не ×σ), q50 train 0.169→lo_b 2.44; полный канон (b≤5.0 ⇒
  c0≤0.345) восстанавливает выполнимость — train **459/574 (80 %)**, val-gate **197/210 (94 %)**; `n_oof=0`
  в smoke — артефакт purge(6)/embargo(5) на узком окне (свёртки CPCV пусты), fail-closed корректен.
  **Smoke ×2 byte-identical:** `RUN-20261213-020046-605ad86` == `020131-605ad86` — payload
  **`18a95da5708867c0…`**, фреймы val_selected `132816f5…`/config_table `90aaf8e3…`/val_pred `97f85fc1…`
  1-в-1; траектория loss конечна/убывает (trunk 16.22 → event −0.50→−0.58); verdict FAIL (n=1≪100);
  audit `aux_leak_trained=0/test_in_aggregates=0/n_val_in_trunk=0/n_val_in_cfgsel=0`; coverage 1.0 (не BLOCKED).
  Stale pre-fix отчёты `011757/012138` → `.tmp/stale-ff-f3/`. audit test **293/0**; frozen (events_e2/ff0/panel)
  read-only; цель/риск/сплит не менялись; test не сжигался; живая торговля запрещена (G7/G8).
  **Следующее — F3 полный 10-конфиг GPU-канон без `--smoke` (`.\scripts\run.ps1 scripts\ff_f3.py`) →
  гейт 7 бит + 3×2 verification (канон+RERUN+A1..A6) → тег `ff-F3-verified` → F4 аллокатор/DD → F5 один
  `test`.** M1 в книге — непрерывный E1 (Q5 net 0.558); M2-нога (PASS, F6) — кандидат портфеля.
- **Дата:** 2026-12-12 (обновление-23, **F2 implied-prior из опционов ЗАКРЫТ честным KILL**, теги
  `ff-F2-done` + `ff-F2-verified`, ветка `wip/lp-net`; EXP-20261211-004, TRIALS T-20261211-22 выполнено
  (KILL), VER-20261211-004 **ЗАКРЫТ 2/2 PASS (reduced-scope)**;
  `src/nn_robot/data/options_implied.py` + `src/nn_robot/backtest/implied_prior.py` +
  `scripts/ff_f2.py` + `configs/ff_f2.yaml` + `tests/test_options_implied.py`
  (**22 теста; полный pytest 1875 passed exit 0**). Канон `reports/ff-f2-RUN-20261212-010940-9b727b2.{json,md}`
  (payload `8b1aa42dedc2e918…`, HEAD `9b727b2`; RERUN `012235-9b727b2` — payload и оба фрейма
  `ev.parquet 5fe5b02d…` (784) / `options_subset.parquet 6e567cd6…` (8) байт-идентичны; фреймы gitignored
  `data/processed/ff_f2/RUN-20261212-010940-9b727b2/` + manifest).
  **Фикс измерения (pre-canon guard, не изменение данных):** в опционном лейке на одном expiry смешаны
  per-share и legacy ×100/×10 серии (LKOH/SBER сплиты) → «грязные» D̂ −46k..−62k; Guard-1 band
  `k∈[0.25·S,4·S]` (strike-scale) + **Guard-2 per-strike `|D̂/S| ≤ max_abs_yield=1.0`** (yield-cap),
  применяются и к отбору экспирации, и к медиане, и к surface («селекция == измерение»); регрессии:
  band+cap→+33 (SBRF 2024 ✓), wide+cap=1000→мусор, LKOH-×10 → cap+band +400 / без cap < −1000.
  **Числа: footprint n_masked 784 (574/210) → опционные активы 21 → n_options_subset 8 (coverage 1.02 %,
  2 имени, 2022–2024; 5 LKOH pre-split abstain) — ΔEV −0.23289 (ev_base −0.272682 → ev_leg −0.505571,
  n_traded 7/n_abstain 1, q75 ≤ 0.098444) < kill 0.05 → KILL (fail-closed, CI95(Δ) [−1.661,+1.362] ∋ 0);
  R²-бит r2_dhat_gap 0.413107 формально ≥0.20, но НЕинформативен (n=8=7 уникальных×2 имени, LOO
  [0.331,0.925], общий spot-масштаб: r2_yield_gap 0.913 / r2_dhat_gap_abs 0.953, **r2_dhat_fund 0.028**
  — implied не несёт фундаментального дивиденда); by_name LKOH n 6 mean net_R +0.129 / SBER n 2 −1.478;
  audit test **293 прочитан / 0 в агрегатах**. **Вердикт KILL → дерево §8: «implied-нога выключена»** —
  consensus-фильтр ухудшает книгу (−0.506 vs −0.273 на тех же событиях); кумулятивно с O_*/q_rn/P1-b —
  4-е независимое измерение «опционные дневные ISS → ноль информации для M1»; первичный экономический
  гейт фейлит, R²-бит — артефакт шкалы (не PASS). **M1 в книге — непрерывная форма E1 (Q5 net R 0.558);
  M2-нога (PASS, F6) — кандидат портфеля. Следующее — F3 структурная модель (GPU, T-20261211-23) →
  F4 аллокатор/DD → F5 один `test`**; M3 не финансируется; M5 (halt) — следующий кандидат широты.
  Audit: детерминизм ×2 (canon==RERUN) + A1-репро; test не сжигался; frozen (events/panel/лейки/опционы/
  E1 attach_costs) не тронуты; цель/риск/сплит не менялись; живая торговля запрещена (G7/G8). Промежуточные
  «грязные» отчёты `232139…003156` superseded → `.tmp/stale-ff-f2/` (журнал 2026-12-12). non-material:
  карточка EXP-20261211-003 (F1) отсутствует на диске (упомянута в доках) — зафиксировано, не блокер.

  `ff-F1-done` + `ff-F1-verified`, ветка `wip/lp-net`; EXP-20261211-003, TRIALS T-20261211-21 выполнено
  (KILL), VER-20261211-003 **ЗАКРЫТ 2/2 PASS (reduced-scope)**;
  `src/nn_robot/backtest/auction_cost.py` + `scripts/auction_cost.py` + `configs/auction_cost.yaml` +
  `tests/test_auction_cost.py` (**21 тест; полный pytest 1853 passed exit 0**). Канон
  `reports/ff-f1-RUN-20261211-203548-7a29b6d.{json,md}` (payload `0d80c664b1…f0709`, HEAD `7a29b6d`;
  RERUN `204049-7a29b6d` — payload и оба фрейма байт-идентичны; A1-репро с нуля `210412-21ff4ca` == канон;
  фреймы gitignored `data/processed/ff_f1/RUN-20261211-203548-7a29b6d/` + manifest; отчёт-доказательство A1
  `reports/ff-f1-RUN-20261211-210412-21ff4ca.{json,md}`).
  **Числа: M1 аукционный вход/выход (09:59/18:45 MSK, per-event E1-identical cost, capacity ≥4.56·E) —**
  **kill_1 True: mean cost_R 0.11182σ > 0.10σ → KILL (fail-closed, kill-wins)**; footprint 767 (574/210,
  дедуп 1177→784 фильтр→767)→Q5 154; cost_bit False (Q5∧capacity n 26/12 мес, **median 0.10064σ / p90
  0.16732σ**); rate_bit False (3.3714/мес: n_pass_capacity 118/35; календарный 1.5526/76 — report-only);
  экономика Q5∧cap n 26 gross R 0.2584/**net 0.14658**/hit 0.5; **n(cost_R≤0.069)=5 (0.4167/мес) ≪ 10**;
  capacity порог 1 140 000 ₽ (notional 0.228·E = 57 000 ₽), n 118/43 имён, participation p50 1.39 %/p90
  4.17 % (≤5 % ✓), loss no_print 231/auc_ok 536/low_capacity 418/cost_na 4; audit test **293 прочитан /
  285 / 0 в агрегатах**. **Вердикт KILL → дерево §8: «бюджет в M2/M3»** — аукционный путь M1 на
  торгуемом размере НЕ дешевле непрерывного (фильтр ёмкости оставляет из Q5 26 событий; на
  крупноликвидных именах Roll-спред широк); σ-ярус ≥3 % (отдельный пробник) → n=1 (EUTR) — аукционный
  канал закрыт; **M1 остаётся в книге в непрерывной форме E1 (Q5 net R 0.558/hit 0.679, уже измерено)**.
  Audit: детерминизм ×2 (canon==RERUN) + A1-репро ×3; test не сжигался; frozen (events/panel/лейк/E1
  attach_costs) не тронуты; цель/риск/сплит не менялись; живая торговля запрещена (G7/G8).
  **Следующее — F2 implied-prior из опционов (T-20261211-22, по дереву §8 после F1-KILL: M2-нога F1 уже
  PASS (F6, аукцион 18:45 → next-open реверс, corr(M1) −0.1163) — кандидат в портфель; F2 = implied-prior
  из опционной поверхности как вторая нога ансамбля, гейт ΔEV ≥ +0.10R на опционном подмножестве), затем
  F3 GPU → F4 аллокатор/DD → F5 один `test`. M3 не финансируется; M5 (halt) — следующий кандидат широты.**
- **Дата:** 2026-12-11 (обновление-21, **F6 M2/M3 паспорта ЗАКРЫТЫ честно: M2 PASS / M3 FAIL-числом**, тег
  `ff-F6-done`, ветка `wip/lp-net`; EXP-20261211-002, TRIALS T-20261211-26 выполнено;
  `src/nn_robot/data/ff_mechanisms.py` + `scripts/ff_f6.py` + `configs/ff_mechanisms.yaml` +
  `tests/test_ff_mechanisms.py` (**14 тестов; полный pytest 1832 passed exit 0**). Канон
  `reports/ff-F6-M2M3-RUN-20261211-160619-7a2c986.{json,md}` (payload `690dbc06…`, HEAD `7a2c986`;
  RERUN `160937-7a2c986` — payload и 4/4 фрейма байт-идентичны; фреймы gitignored
  `data/processed/ff_f6/RUN-20261211-160619-7a2c986/` + manifest). **Фикс протокола (A2 MEDIUM):
  `m2.require_hl_equal: true`** — принт 18:45 обязан быть одиночным баром c `high==low` (аукцион);
  эра-эффект: в train/val фильтр вакуумный (100 % аукционных дней, 2019–2024 принт всегда одиночный)
  → `(name,day)` совпадает с wideset (старый канон `145056-80d4a4f` payload `536566e6…` — superseded,
  история в commit `7a2c986`), в test принт дробится с 2025 (доля аукцион. 0.5821) → честное отсечение
  12 681 события (`.tmp/probe_f6_{diff,aucfrac}.py`).
  **Числа:** **M2 (аукцион закрытия 18:45, tick-rule-signed объём `m∈[1115,1124]` → next-open реверс) —
  PASS:** n 94 748 train/val (61 151/33 597, 1557 дней, 279/300 имён, событий до сегм. 117 778),
  **z 3.5602**, mean **0.0078 R**, hit 0.4675, naive_t 3.5667, **CI95 [0.0044, 0.0155] LB>0**,
  signed_share mean −0.0011 (names 241), **corr(M1) −0.1163** (379 общих дней), by_year 2019…2024 все
  положительные (2025 −0.0106 n 6082) → гейт `z≥0.4 ∧ corr≤0.3` **pass=True — кандидат в портфель (нога F1)**.
  **M3 (экспирация/ролл, `pos=−sign(basis)`, удержание old до expiry_last) — FAIL (закрыт числом):**
  n 205 (119/86, 101 день), **z −0.3581**, mean **−0.3777 R**, hit 0.4927, CI95 [−0.5196, 0.41] ∋ 0,
  basis n_pos 67/n_neg 138, mean_abs_b 0.0175, corr(M1) −0.1731 (28 дней) — ортогональность есть, но
  `z<0.4` → kill (ролл раньше конвергенции; сходимость «сырого» контракта нехеджирована — честная
  оговорка пре-рега). Audit: test **читался только маской — 19 625** (M2 19 534 + M3 91), **0 в
  агрегатах**; `other` = 3 496 событий M2 (дни вне панели / неаукционные принты) исключены честно
  (пробник `.tmp/probe_f6_panel.py`: панель train 1925/val 412≤2025-04-23/test 412≥2025-04-24 — границы
  подтверждены). Детерминизм ×2 (canon==RERUN) + smoke ×2 (`a5c45ad1…`, 2 имени). test не сжигался;
  frozen не тронуты; цель/риск/сплит не менялись; живая торговля запрещена (G7/G8).
  **Следующее — F1 аукционная cost-модель (T-20261211-21):** вход принт открытия **09:59** / выход
  принт **18:45**, per-event `cost_R ≤ 0.08σ` на Q5, участие ≤5 % объёма, ёмкость ≥4.56·E, порог из
  Q5 = **0.069σ**; затем F2 implied → F3 GPU → F4 аллокатор/DD (corr-повтор M1↔M2 = −0.1163 ≤0.3 ✓)
  → F5 один `test`. M3 не финансируется; M5 (halt) — кандидат следующей волны широты; M4 — только
  после ингеста состава IMOEX. **VER-20261211-002 ЗАКРЫТ 2/2 PASS (reduced-scope)** — A1 байт-репро
  с нуля `RUN-20261211-165442-d665eef` == канон `160619` (payload `690dbc06…`, 4/4 фрейма, 31 число,
  audit 19 625/0, pytest 14) + A2 слепое ревью 0 BLOCKER/0 MEDIUM (non-material примечания приняты);
  doc-fix: M2 `naive_t` 3.5384→**3.5667** (опечатка доков, значения нового канона; исторические
  `145056`/`150014` не тронуты). Тег `ff-F6-verified` + push (commit `b71fb14`).**
  ветка `wip/lp-net`; EXP-20261211-001, TRIALS T-20261211-20 выполнено (FAIL → `M1-closed-M2M3`);
  `src/nn_robot/data/event_controls.py` + `scripts/ff_f0.py` + `configs/forced_flow.yaml` +
  `tests/test_event_controls.py` (**22 теста; полный pytest 1818 passed exit 0**). Канон
  `reports/ff-f0-RUN-20261211-112752-0adeadc.{json,md}` (payload_sha256 `8e654708…`;
  фреймы gitignored `data/processed/ff_f0/RUN-20261211-112752-0adeadc/`, 7 parquet + manifest;
  git `0adeadc`). **Числа:** шаг-1 репро канона 767/Q5 **R 0.7892 [0.5469,1.0472] / hit 0.7338** pass=True;
  контроли matched **387/767**, **Q5 y 0.6209 CI [0.3341,1.0619] LB>0 → y-гейт True** (all-y 0.314);
  **factor-kill False** (ordinary-day short-z 0.0239 / hit 0.5177 ≪ 0.5 → M1 — событийный остаток, не фактор);
  σ-селекция cost_R mean 0.2113/med 0.1517/p95 0.5748 → **n(cost_R≤0.069)=77 (1.2/мес)**;
  **EV_max: n(both) 342, median 0.9316; n(EV_max≥0.72)=179 → 2.8/мес < 6.0 → tail FAIL** (Q5 subset
  n 154/EV-finite 49/≥0.72 31/median 1.1779). **Вердикт FAIL → дерево §8 строка 3: «M1 закрыт числом;
  бюджет в M2/M3»** — остаток M1 реален и событийно значим, но oracle-хвост EV_max тонок (2.8/мес);
  селекция может только сузить хвост; бюджет 10/мес не набирается даже на потолке до модели.
  Audit: test **293 прочитан, 0 в агрегатах** (`n_test_days_used_as_control_exclusion 130` — только маска).
  test не тратился; frozen не тронуты; цель/риск 0.4 %/сплит 70/15/15 не менялись; живая торговля запрещена
  (G7/G8). **Следующее — M2/M3** (M2 аукцион закрытия 18:45: tick-rule-signed объём последних 10 мин →
  next-open реверс, гейт z≥0.4; M3 экспирация/ролл, corr с M1 ≤0.3), затем F1 аукционная cost-модель
  (вход 09:59 / выход 18:45, гейт `cost_R ≤0.08σ`).
  **VER-20261211-001 ЗАКРЫТ 2/2 PASS** (reduced-scope по решению владельца): A1 — байт-репро с нуля
  `RUN-20261211-115531-bb9d5cf` == канон (7/7 фреймов sha 1-в-1, payload_sha256 `8e654708…` совпал и при
  независимом пересчёте, 31/31 ключевых чисел, 22 теста, audit 293/0/130); A2 — слепое ревью 12/12
  (0 BLOCKER/0 MEDIUM, 2 LOW + 2 INFO приняты, код не менялся). Тег `ff-F0-verified` + push.

- **Дата:** 2026-12-11 (обновление-18, **новый план [PLAN-20261211i «FORCED-FLOW»](research/PLAN-20261211i-forced-flow.md)**
  + [PROMPT-20261211i](research/PROMPT-20261211i-forced-flow.md) + [ADR-0032](decisions/ADR-0032-forced-flow-mechanism-portfolio.md);
  TRIALS T-20261211-20…26 pre-reg до прогонов). **Смена объекта после E2 KILL:** не «одна модель на одном
  механизме», а **портфель из 5 механизмов принудительного потока** (M1 дивидендная отсечка, M2 аукцион
  закрытия 18:45, M3 экспирация/ролл, M4 ребаланс индекса — BLOCKED-for-data, M5 резюме после halt)
  + структурная модель: метка = остаток к matched-контролю (не `hit`), головы `μ̂/σ̂/λ̂` → аналитический
  first-passage `p(a,b)` → **геометрия как переменная решения**, implied-prior из опционов как вторая нога
  ансамбля, иерархическое частичное пулирование, conformal `LB(EV)` вместо argmax `p̂`.
  **Закон цели (числа):** 2.914 %/мес = 10 × 0.4 % × EV_R ⇒ **EV_R ≥ 0.7285**; `cost_R = c0/σ` ⇒ порог
  **0.069σ ≈ 13.7 бп** round-trip (комиссия 10 бп ⇒ на спред ≤3.7 бп — возможно только в аукционе).
  **Измерено 2026-12-11** (`reports/plan-ev-budget-20261211.json`, `scripts/diag/plan_ev_budget.py`, канон
  verify5c, train/val, дедуп `(secid,d_ex)` → 767 событий, 11.98/мес): квинтили R_gross **Q1 0.273 / Q2 0.043 /
  Q3 0.224 / Q4 0.423 / Q5 0.789** [CI95 0.547…1.047] hit **0.734** (Q5 n 154, dyield 10.76 %, σ 1.98 %);
  **cost-сценарии (Q5 net / событий-мес с net ≥0.72):** 0.2133σ → **0.576** / 3.36; 0.10 → 0.689 / 3.70;
  0.05 → **0.739** / 3.88; месячная книга blind top-10 → **1.134 %/мес** (нужно 2.914), p5 **−2.69 %**,
  worst −5.65 %; **общность риска 0.7097** (ANOVA R² между-дневной доли дисперсии R, 188 дней с ≥2 событиями) ⇒ DD-лимит
  требует несезонных механизмов. **Аукционы (перепроверено 60 имён, 64 986 «имя-день»,
  `reports/plan-verify-20261211.json`):** 18:45 MSK — аукционный принт (**91.7 %** дней `high==low`),
  средний вес **1.11 %** объёма дня (медиана 0.21 %); **09:59 — принт аукциона открытия (85.6 %)**;
  10:00 — самая объёмная *непрерывная* минута (single-print 17.2 %), **не аукцион**.
  **Опционный актив:** 25 610 parquet-файлов, **13 активов × 1970 дней, 48 722 696 строк** (в `run.json`
  записано 3.47 M — подмножество, не экстраполировать). **Покупка данных исключена** как экономически
  нецелесообразная: план использует только имеющиеся активы проекта.
  **Диагноз E2 (5 причин с числами):** неверная метка (`hit` при фиксированном b: база 0.3905 при b=1.0 и
  0.2571 при b=1.5); n=784 против ~50 признаков + NN (ECE 0.3252, p̂∈[0.45,0.56]); селекция по некалиброванному
  p̂ (hit 0.2128 < blind 0.3905); издержки как константа (59 % gross); отсутствие pooled-структуры.
  **Обнаружен риск процесса:** `python` в PATH = чужой venv `D:\Projects\trades\patchtst_stock_predictor\.venv`
  ⇒ все прогоны только через `.\scripts\run.ps1` (числа выше пересчитаны проектным `.venv`, логи `logs/console/`).
  `test` не читался (293/0), frozen не тронуты, цель/риск 0.4 %/сплит не менялись; живая торговля запрещена (G7/G8).
  **Следующее — F0** (контроли/остаток/`EV_max`, гейт Q5 `y ≥ +0.30R` ∧ `n(EV_max ≥0.72) ≥6/мес`) → F1
  (аукционная cost-модель: вход 09:59 / выход 18:45, гейт `cost_R ≤0.08σ` **и** ≥6 событий/мес после
  фильтра ёмкости `объём аукциона ≥4.56·E`) → F2 (implied) → F3 (GPU) → F4 (DD) → F5 (один `test`).

- **Дата:** 2026-12-11 (обновление-17, **E2 LP-Event-Net ЗАКРЫТ KILL — событийный контур insufficient**,
  `wip/lp-net`, тег `ev-E2-done`, EXP-20261210-004, TRIALS T-20261210-10 выполнено (KILL),
  [ADR-0031](decisions/ADR-0031-e2-event-contour-insufficient.md) c числами,
  MDL-20261210-001. GPU-канон `reports/event-ev-model-RUN-20261211-020535-ev2net.{json,md}`
  (git `ddf2af7`, датасет `RUN-20261210-E2DS2`: 784 train/val {574/210}, n_costed 780, audit test 293/0).
  **20 конфигов = 5 сидов {7,11,15,19,23} × b{1.0,1.5} × exit{main,eve} — все отрисованы; выбор
  b/exit по OOF max EV (пре-решенно): `b1.0_main` n 47 (rate 3.24/мес), hit **0.2128**, EV **+0.0149R
  ≪ 0.50R**, ECE 0.3252, CI LB(EV) −0.1754 (day-block B=2000 seed 20261210), Δ к слепому (тот же
  1m-touch движок, blind_ev −0.0736) **+0.0885 < +0.10R**, placebo 0.2128/0.2128 **вырожден** (p=1.0 —
  выбор детерминирован по p̂). Max OOF EV по всем 20 = **+0.0149R**; остальные конфиги EV<0
  (b1.0_eve −0.1383, b1.5_main −0.0608, b1.5_eve −0.1173); hit модели **хуже слепого** (0.2128 vs
  0.3905); ECE 0.25–0.33 (калибровка не выучена, p̂∈[0.45,0.56]); LGBM-baseline местами выше
  (b1.5_main +0.0801, gate False). Гейт-биты: только n≥100 у b1.5 (145) и вырожденный placebo; все
  остальные False в 20/20. **Kill по pre-reg (EV<0.50R) → ADR-0031: E3/E4 не финансируются; `test`
  не тратится; единственный путь к «решающему вкладу» — новые данные (M6 forward ADR-0022, идёт
  фоном, история ≈0; I2-эмбеддинги) или платные (fork владельца PLAN §7.3); второй контур L0–L4
  остаётся (test только при E- или L-гейте IR_p ≥0.80 ∧ CI LB ≥0.55).** Фиксы GPU до канона:
  loss в fp32 вне autocast (BCE unsafe), predict bf16→fp32 перед numpy, `default=str` в сериализаторе
  (pd.Timestamp в sel_preview); end-to-end GPU-smoke PASS; determinism (seeds + deterministic_algorithms)
  — числа воспроизводимы. test не читался/не сжигался (audit 293/0); frozen (лейк/панель/канон) не
  тронуты; цель/риск 0.4 %/сплит не менялись; живая торговля запрещена (G7/G8).
  **VER-20261210-003 ЗАКРЫТ 2/2 PASS (reduced-scope): A1 байт-репро с нуля — GPU RERUN
  `RUN-20261211-024718-ev2net` == канон (0 substantive diffs modulo run_id/git_sha), все OOF-числа/
  гейт-биты/kill 1-в-1, placebo-вырожденность подтверждена, test-leak 0; A2 слепое ревью 7/7,
  0 BLOCKER, 3 LOW + 1 INFO задокументированы (тег `ev-E2-verified`). Затем no-idle (ADR-0024):
  I2 (1m-window-эмбеддинги) / M6-forward / L0-старт (frozen 1m-стор EV1);
  TODO владельцу — fork §7.3 (платные данные).**

- **Дата:** 2026-12-10 (обновление-16, **E1 событийный baseline ЗАКРЫТ PASS**, `wip/lp-net`, тег `ev-E1-done`,
  EXP-20261210-003, TRIALS T-20261210-09 выполнено (PASS),
  `src/nn_robot/data/event_baseline.py` + `scripts/event_baseline.py` + `configs/event_baseline.yaml` +
  `tests/test_event_baseline.py` (**13 passed**; полный pytest exit 0). Отчёт
  `reports/event-baseline-E1-RUN-20261210-192322-4d4c39a.{json,md}` (payload sha `618e9577…`).
  **Baseline гейт PASS 1-в-1:** re-computed через `events.compute_events` из frozen-входов (без
  processed-артефакта) — R **0.362** / hit **0.607** (train 0.322/0.624, val 0.469/0.562) в ±0.02; 784
  события train/val (574/210); audit test 293 прочитанных, **0 в агрегатах**. **Издержки в R:** 780/784
  costed (h-покрытие 0.9949, h_na 4, gaps 0); спред round-trip mean **27.47 бп** / med 12.07 / p95 93.12;
  cost_R mean 0.2133; **нетто: R 0.151 / hit 0.533** (train 0.535 / val 0.529); **Q5 (yield 10.72 %, n 156):
  gross R 0.776/hit 0.731 → net R 0.558 / hit 0.679** (train hit 0.697, val hit 0.618); НДФЛ 13 % отдельной
  строкой. **Шорт-доступность** (T-Invest Shares read-only, snapshot sha `aa06a3f5…` as-of
  2026-12-10T19:23:22Z; снимок gitignored, sha в отчёте): TQBR/SMAL 97 шортуемых; **67/138 событийных secid
  шортуемы → 437/784 событий (55.74 %)**, 6.83 событий/мес; торгуемое (costed∧shortable, n=433): net R 0.093
  / hit 0.524 (train 0.133/0.55, val −0.023/0.451). **Месячная DD (0.4 %/событие) vs −3 %:** net costed p5
  **−3.56 %** (worst −6.43 %) < −3 % — полный слепой пул НЕ DD-безопасен; **торгуемое p5 −1.86 % ✓** и **Q5
  p5 −2.05 % ✓**; gross −2.86 %; dedup −3.56 %; train −3.47 % / val −3.18 %. Честная ревизия «73 шортуемых»:
  73 — оценка всей вселенной акций (probe), E1 меряет событийное покрытие 55.74 % (заём — future wave).
  **Смысл для E2:** costed «пол» = Q5 net R 0.558/hit 0.679, торгуемое R 0.093/hit 0.524; риск DD найден —
  E2 обязан держать DD p5 ≥ −3 %. Детерминизм: no-RNG (кроме E0-канона), per-имя 1m чтения в порядке
  файлов; payload sha в коммитном JSON; снимок пишется один раз. Репро: `.\scripts\run.ps1
  scripts\event_baseline.py` (без снимка — один live-fetch read-only). test не читался/не сжигался (audit
  293/0); frozen (лейк/панель/канон) не тронуты; цель/риск 0.4 %/сплит не менялись; CPU ~8 мин (numpy, без
  GPU-пути — §6.2); живая торговля запрещена (G7/G8). **Следующее — E2 LP-Event-Net (GPU, T-20261210-10):
  baseline LightGBM + NN, гейт OOF hit ≥0.70 ∧ EV ≥0.72R ∧ n≥100 ∧ ECE≤0.05 ∧ CI LB(EV)>0.30 ∧ Δ≥+0.10R ∧
  placebo q99; kill E2 EV <0.50R → контур insufficient (ADR).**
  [VER-20261210-002](verification/VER-20261210-002-E1-event-baseline.md) — **ЗАКРЫТ 2/2 PASS**
  (A1 независимый байт-репро: RERUN `RUN-20261210-194503-84ea39e`, 0 non-metadata diffs, snapshot sha
  `aa06a3f5…` == канон, pytest 13; A2 слепое ревью 10/10, cost-идентичность/PIT/объект-bool/DD корректны,
  0 BLOCKER, 2 LOW/INFO приняты).
- **Дата:** 2026-12-10 (обновление-15, **E0 событийный леджер ЗАКРЫТ PASS**, `wip/lp-net`, тег `ev-E0-done`,
  EXP-20261210-002, TRIALS T-20261210-08 выполнено, [VER-20261210-001](verification/VER-20261210-001-E0-event-ledger.md)).
  `src/nn_robot/data/events.py` + `scripts/events_ledger.py` + `configs/events.yaml` + `tests/test_events.py`
  (**31 passed**; полный pytest exit 0). **Канон 784 train/val воспроизведён field-for-field**
  (reconcile PASS, issues 0, против committed `reports/verify-events-LPNET-20261210.json`): n_raw 1157
  {train 628, val 236, **test 293**}; фильтр `0.3 %<yield<20 %` 864→784 (66 ≤min / 14 ≥max);
  **все R 0.362 / hit 0.607** (train 0.322 / 0.624, val 0.469 / 0.562); **Q5 (yield 10.72 %)
  R 0.776 [CI95 0.526…1.026] / hit 0.731** (train 0.757 / 0.762, **val 0.844 / 0.618**);
  Spearman 0.1403; **placebo 500: p 0.002 / q95 0.623**; mean gap d_ex **−1.14 %**.
  **Audit-бит (маска test ДО агрегации):** 293 test-события прочитаны, **0 в агрегатах**.
  **Аудит дубликатов `(secid,d_ex)`:** raw 23 / trainval 17 групп; **16 = co-clearing** (две разные
  дивиденды на одну отсечку — легитимно, E1 суммирует), **1 = истинный дубль лейка (AQUA 2024-07-08)**;
  канон воспроизведён БЕЗ дедупликации (все 784 строки). **Record-date audit (справочно):**
  mean gap на record-date (то же pre) −1.19 % ≈ гэп d_ex, rd==d_ex 699/784, rd==d_lb 12 — НЕ воспроизводит
  отозванное «+0.25 % на record_date». **Реконсилиация счётчиков (честно):** канонический committed JSON =
  **784**; «791» в ранних версиях плана/TRIALS — счёт отозванного record-date-диагностика `div_trainval.py`
  (superseded); E0 воспроизводит канон 784 1-в-1, «791» в доках — историческая запись. **Детерминизм:**
  `events.parquet` sha `1e77e246…` байт-идентичен ×2 (ключ — row-order лейка БЕЗ сортировки: `rng.choice`
  bootstrap зависит от порядка строк внутри квинтиля; сортировка ломает CI/placebo — проверено).
  Ребаланс/экспирация — `BLOCKED-for-data` stub (M3/M4 → E4). test не тронут; frozen (лейк/панель/канон)
  не изменены; цель/риск/сплит не менялись; живая торговля запрещена (G7/G8).
  **Следующее — E1** (baseline/издержки/шорт-доступность/DD, T-20261210-09).
- **Дата:** 2026-12-10 (обновление-14, **план v2: [PLAN-20261210h «EV-FIRST»](research/PLAN-20261210h-event-first.md)**
  + [PROMPT-20261210h](research/PROMPT-20261210h-event-first.md); ADR-0030; числа плана g **отозваны**).
  **Перепроверка нашла материальную ошибку:** экс-дата MOEX = **`last_buy_date` + 1 торговый день**
  (гэп **−3.69 %** на `d_ex` против **+0.25 %** на `record_date`) — прежние событийные числа считались
  на день ПОСЛЕ отсечки и отозваны. **Новые канонические числа** (полный набор, панель, `test` исключён;
  `scripts/diag/verify5a-c.py`, `reports/verify-events-LPNET-20261210.json`): 791 событие train/val,
  **10.5/мес**; слепой шорт `open(d_ex)→close(d_ex)`: **R 0.362 / hit 0.607** (train 0.322 / 0.624,
  val 0.469 / 0.562); квинтили yield: Q2 0.069R → **Q5 (10.7 %) R 0.776 [CI95 0.526…1.026] / hit 0.731**
  (train 0.757 / 0.762, **val 0.844 / 0.618**); **placebo 500 перестановок: p = 0.002**; Spearman(yield,R)
  0.140. Честно: **hit_val = 0.618 < 0.70** ⇒ цель по hit на Q5 не достигнута, достигнут только EV —
  именно этот разрыв должна закрыть модель. Чувствительность: выход `close 23:50` даёт R 0.776,
  `main close 18:50` — 0.374 (n=205), т.е. время выхода — параметр E2/E3. Реверс (1m): short-only
  EV max **0.275R** (hit 0.738), long ≈ монетка, книга IR 0.276, placebo p<0.005 — второй контур.
  **Структура:** несущий **E0** леджер (+маска test ДО агрегации, audit-бит, `ex_date()` с тестом
  «гэп ≈ −yield») → **E1** baseline/издержки/шорт-доступность/DD → **E2 LP-Event-Net на GPU**
  (гейт OOF **hit ≥0.70 ∧ EV ≥0.72R ∧ n≥100 ∧ ECE≤0.05 ∧ CI LB(EV)>0.30 ∧ Δ ≥+0.10R** ∧ placebo q99) →
  **E3** 8–10 сделок/мес + DD ≥−3 % + net ≥2.0 %/мес → **E4** M3/M4; второй контур **L0–L4**
  (EV1-стор, леджер на T1 net@3 0.261, стоимость/широта IR_p ≥0.33, LP-Net Δ ≥+0.15) → **L4 один `test`**.
  План **полностью автономен**: волны/гейты/команды/дерево решений/график расписаны в h, вопросы
  владельцу запрещены кроме 4 триггеров. Инцидент `process-fail` (283 test-события в одном агрегате)
  зафиксирован и карантинирован. frozen не тронуты; цель/риск 0.4 %/сплит 70/15/15 не менялись;
  живая торговля запрещена (G7/G8).

- **Дата:** 2026-12-10 (обновление-13, **требование «решающий вклад модели» → смена объекта: событийный
  контур**, [отчёт](../reports/event-LPNET-20261210.md)). Измерено: **(1) на вечернем реверсе решающий
  вклад невозможен арифметически** — барьеры первого касания по 1m (160 381 сделка, `scripts/diag/barrier_1m.py`):
  short-side максимум **EV +0.275R** (hit 0.738 при TP/SL 0.8/1.2σ), long ≈ монетка (0.603, EV +0.006R);
  геометрии 0.3/0.45…0.8/1.2 → short EV +0.054…+0.275R. Цель требует **EV ≈ 0.72R** (10×0.4%×EV=2.9%/мес)
  ⇒ разрыв ×2.6…×6, «выучить» его из тех же данных нельзя. **(2) На дивидендных отсечках — возможен
  и измерен** (T-Invest PIT `declared_date`; **791 событие train/val, test ИСКЛЮЧЁН**, 10.5 события/мес):
  слепой шорт open→close дня отсечки даёт **R 0.299 / hit 0.609** (train 0.220R / 0.608, val 0.520 / 0.614);
  по квинтилям yield градиент монотонный: Q1 0.227R/0.579 → **Q5 (yield 10.8 %) 0.467R / hit 0.722
  (train 0.377 / 0.726, val 0.798 / 0.706)** — **целевой профиль (hit ≥0.70, EV ≥0.72R) уже наблюдён
  в обоих сегментах**; ширина сигнала 0.11…0.80R > требуемого прироста +0.42R; масштаб хода 1–2 %
  (в 10× крупнее 25 бп реверса); частота 10.5/мес = лимиту цели. Линейные прокси гэп не объясняют
  (corr(yield,gap) 0.015), но внутридневное продолжение имеет монотонный градиент ⇒ структура
  условная → работа для модели. **Новая структура плана:** несущий контур **E0** событийный леджер
  (+маска test ДО агрегации, фильтр `yield>20 %`) → **E1** baseline/издержки/шорт-доступность →
  **E2 модель EV событий на GPU** (гейт: OOF **hit ≥0.70 ∧ EV ≥0.72R** ∧ n≥100 ∧ ECE≤0.05 ∧ CI LB>0.30 ∧
  Δ к слепому ≥+0.25R) → **E3** упаковка 8–10 сделок/мес + DD ≥−3 % → **E4** новые события; второй контур
  **L0–L4** (вечерний реверс, книга IR 0.26, гейты по Δ/placebo) сохранён. **Инцидент протокола:**
  первый прогон `div_quintiles.py` включил 283 test-события в агрегат → числа карантинированы (план
  только train/val), пороги на test не подбирались, `test` не сожжён; записано как `process-fail`.
  ADR-0029 поправка-3, PLAN §0.1/§4/§5 переписаны; frozen не тронуты; цель/риск/сплит не менялись;
  живая торговля запрещена (G7/G8).

- **Дата:** 2026-12-10 (обновление-12, **проверка «не монетка» + литература + переработка порядка волн**,
  [отчёт](../reports/placebo-LPNET-20261210.md), `scripts/diag/placebo_lp.py`). **Placebo** (200 перестановок
  сигнала внутри дня, та же кросс-секция/оборот/издержки): реальный IC **0.0428** против placebo
  **0.0003 ± 0.0035** → **12 σ** (p<0.005); IR книги **0.276** (train 0.259 / val 0.650) против placebo
  **−0.412 ± 0.121** (max −0.025) → p<0.005. **Но `t = IR·√N`: при 32 мес экспозиции t = 1.47** ⇒
  сигнал доказан, а книга «лучше монетки» статистически **нет**; для t=2 нужно **IR ≥ 0.41** (24 мес)
  или ≥ 0.33 (36 мес); IR 0.26 требует 59 мес. **Литература** (внешняя валидация механизма): Heston/
  Korajczyk/Sadka (2010, JF) — краткосрочный реверс = временные дисбалансы ликвидности (+часть
  bid-ask bounce, поэтому VWAP/path обязательны); Aboody et al. (2018, JFQA) — высокие ночные доходности
  = сентимент и разворачиваются; Bogousslavsky (2021, JFE), Lou/Polk/Skouras (2019, JFE) — отдельная
  кросс-секция ночных/внутридневных доходностей; **прирост ML**: Gu/Kelly/Xiu (2020, RFS) — «до удвоения»
  на ~30 000 акций × 94 признака, Zhang/Zohren/Roberts (2020) — decision-focused Sharpe работает.
  **Вывод: ×1.7 от модели не обещаем**, реалистично **+0.03…+0.10 IR** ⇒ **порядок волн изменён:
  L2 = стоимость и широта** (фьючерсная нога 2.1 бп против 12–16 бп; ≥100 имён с 1m в train),
  **L3 = LP-Net falsification-first** (три baseline, гейт по Δ; Δ<+0.05 = kill, Δ>+0.25 = leak-аудит),
  гейт «не монетка» = placebo p ≤ 0.01 ∧ IR_p ≥ 0.33. `test` не читался (audit 412); frozen не тронуты;
  цель/риск 0.4 %/сплит 70/15/15 не менялись; живая торговля запрещена (G7/G8).

- **Дата:** 2026-12-10 (обновление-11, **перепроверка LP-NET независимым кодом — PASS с 5 поправками**,
  отчёт [verify-LPNET-20261210](../reports/verify-LPNET-20261210.md), скрипты `scripts/diag/verify1..4*.py`,
  числа `reports/verify-LPNET-20261210-{ic,econ,slices}.json`). Механизм подтверждён: фейд последнего часа
  вечерней сессии → основная сессия D+1, таргет `T1` целиком из 1m: IC **+0.0407 (t 5.70) train /
  +0.0726 (t 9.80) val**; lag-placebo train **+0.0020 (t 0.27)** (lookahead нет); PIT-вселенная
  (32 имени, отбор по train) **+0.0362/+0.0787**; ликвидная половина **+0.0330/+0.0774**.
  **Поправки (внесены в план §2.1, ADR-0029, PROMPT):** (1) **`close` frozen-панели = ВЕЧЕРНЕЕ закрытие
  23:50** (`|close/eve_last|=0.00 бп` vs `|close/main_last|≈18–27 бп`) ⇒ все P&L/книги — на одном таргете
  `T1`, `lowturn` перерегистрируется (на T1 его net@3 train **0.023**, на close→close было 0.164);
  (2) 1m-покрытие даёт **69 имён** в ликвидной вселенной и **32** наблюдаемых в train (не 172) → задача
  вселенной в L0; (3) VWAP-версия **+0.0177 (t 2.40)** — ниже Bonferroni-порога 3.08 (N=24) ⇒ вход модели,
  но не доказательство; (4) **2026 ≈ 0** (+0.0055; PIT-32 −0.0127) ⇒ «положителен в каждом году» запрещено;
  (5) книга 50/50 на общем T1 = **0.221 (train 0.190 / val 0.631)**, corr P&L **−0.171**, `ΣIR²` train
  **0.0686 (10.1 %)** — прежние 0.287/0.1025 складывали два разных таргета (материальная ошибка, исправлена
  до старта L0). Экономика T1: net@3 q20 h2 **train IR 0.261 / val 0.644**, net@5 train 0.061, худший мес
  **−3.13 %**, val bootstrap LB(5 %) **0.294**; gate L2 — Δ к baseline **0.261**, не 0.281.
  `test` не читался (audit 412); frozen не тронуты; цель/риск 0.4 %/сплит 70/15/15 не менялись;
  живая торговля запрещена (G7/G8).

- **Дата:** 2026-12-10 (обновление-10, **смена плана: PLAN-20261210g «LP-Net» на 1m, ветка `wip/lp-net`**;
  ADR-0029 снимает NN-гейт `F2≥0.70` обоснованием, а не «на глаз»). Причина — прямое измерение минутного
  лейка (300 файлов, 172 имени ≥400 дн, 2019-01-03…2026-12-07; `reports/diag-LPNET-20261210.md`,
  скрипты `scripts/diag/diag5..8b.py`, числа `reports/diag-LPNET-20261210-*.json`): **дневные прокси
  внутридневного движения — шум** (`close_loc` спред train **+1.40 бп, t 0.27**; прежние «t −3.5/−5.7»
  были раздуты неактивными днями), **а минутное окно даёт сигнал**: фейд последнего часа **вечерней**
  сессии (19:00–23:50 MSK) предсказывает `open(D+1)→close(D+1)` — IC **+0.0450 (t 5.80) train /
  +0.0601 (t 7.68) val**, положителен в **каждом** году 2020–2026 (0.034…0.067); VWAP-версия
  (устойчива к «последнему принту») **+0.0330 (t 4.09) / +0.0464 (t 5.99)**; `late_main` (последний час
  основной сессии) **не работает** (+0.0179 train / −0.0027 val). Экономика на чистом таргете (1592
  активных дня): gross IR **0.469** (q20 h1/h2), σ_дн 33.7–43.3 бп; **net@3 бп IR 0.281** (tr 0.166 /
  val 0.423), net@5 0.136; β-нейтраль не меняет вывод; ρ(P&L) к `lowturn` **0.026** (сигналы ~ортогональны);
  **книга 50/50 net@3: IR 0.287 (tr 0.244 / val 0.431), σ_дн падает 36.5→25.1 бп, DD p5 мес −0.96 %,
  худший мес −3.06 %** → `ΣIR²` **0.1025** (15.2 % от 0.676) против 0.0268 у одной `lowturn`.
  Red-team: эффект сильнее при **толстом** хвостовом объёме (+0.063/+0.072), не исчезает на ликвидной
  трети (+0.030/+0.064) и на свежих барах (+0.045/+0.060), но ~1/3 живёт в последних 40 мин (микроструктура)
  — зафиксировано риском в ADR-0029. **Разрыв стал качественным:** `IR_c` 0.28 → 0.45–0.50 (×1.7) при
  ρ̄ ≤ 0.05 ⇒ нужно 6–8 компонент вместо 13–78; главный рычаг — **фьючерсная нога 2.1 бп против 12–16 бп**
  на акциях (1 бп = 0.0335 IR/мес). План: **L0** frozen 1m-стор `EV1` (volume-clock пути 32×6/16×6, QA
  сессий 2019/2020/2022, stale) → **L1** компонента `late_eve` в леджер → **L2** **LP-Net v1 на GPU**
  (TCN+GRU + cross-sectional set-transformer + 4 головы `r̂/σ̂/p̂/ĉ` + differentiable soft-top-k;
  loss = −IR + cost + variance + **decorrelation** + ECE + era-adversarial; bf16 AMP, 5 сидов,
  детерминизм) с гейтом **OOF net IR ≥ 0.45 ∧ Δ к линейному (0.281) ≥ +0.15 ∧ CI LB ≥ 0.25**, kill при
  Δ < +0.05 → **L3** неттинг+фьючерсы → **L4** мета-голова ≤10 сделок/мес → **L5** широта до
  `ΣIR² ≥ 0.676` → **L6** один `test` (только при OOF `IR_p ≥ 0.80`). GPU RTX 5060 Ti 16 GB —
  полное распоряжение, обучение только на CUDA. test не читался (audit 412); frozen не тронуты;
  цель/риск 0.4 %/сплит 70/15/15 не менялись; живая торговля запрещена (G7/G8).

- **Дата:** 2026-12-09 (обновление-3, **смена плана: PLAN-20261209f «ΣIR²-леджер»**, ветка `wip/ic-first`). Причина смены — три диагностики на frozen-данных: (1) **издержка съедает 68 %/63 %** gross-IR единственной живой компоненты: `lowturn` gross **0.345/0.385 IR-мес** (прямой счёт месячных сумм: 0.5704/0.6688 %/мес ÷ σ 1.6529/1.7370; активных дней **17.53/19.8, НЕ 21** — прежние 0.412/0.416 были завышены формулой `turn×21` и **исправлены**), net **0.110/0.144** при 7 бп, **0.278/0.317 при 2 бп (×2.5)**, 0.312/0.351 при 1 бп; курс **1 бп = 0.0335 IR/мес** — значит связывающая ручка = стоимость исполнения, а не альфа; (2) **горизонт не спасает**: при той же экспозиции `rolling_mean(H)` gross 3.25→**0.70/0.98/0.79/0.45** bps/д для H=10/15/20/30 (net IR 0.110→−0.069/0.020/0.029/0.001) — альфа живёт ≈2 дня, поэтому FAIL S2a закономерен, а не баг; (3) **широта lowturn не расширяется**: 48.5 имён → gross 3.25, вся вселенная 187.9 имён → gross **0.93**; (4) **term-structure carry (хедж near/far по знаку базиса, 8 семейств, 358 контрактов, 2019–2026) = 0**: Sh **0.069 train / −0.053 val**, худший месяц −2.96 %/−6.9 % — «структурный арбитраж на кривой» закрыт измерением. План: инвариант `ΣIR² ≥ 0.676` ⇔ `IR_p = IR_c·sqrt(n/(1+(n−1)ρ̄))`; **бюджет: средний net IR_c ≥ 0.333 при n=14/ρ̄0.10** (0.837/мес → 9.4 %/кв), при n=20/ρ̄0.10 ≥0.313; **Приложение A (14 позиций, средняя цель 0.223) — только первый транш, цели не берёт** ⇒ обязательны второй транш (R3), R4 и отбор `|IR_c|≥0.30`; ручки **R1 стоимость** (акции round-trip 12–16 бп против фьючерсов **≈2.1 бп**, ×6.4; пассивные лимиты 7→5 бп даёт net IR 0.110→0.178, фьючерсная нога 7→1.1 бп → 0.312), **R2 зоопарк с портфельным гейтом** (вместо per-signal, который дал 0/6), **R3 широта по классам/событиям**, **R4 пассивное исполнение (издержка меняет знак; требуется edge ≥ +1.65 бп, чтобы компонента дошла до IR 0.40)**; волны **F0** (леджер+cost-ladder+тесты) → **F1** (зоопарк: ≥10 компонент `|IR_c|≥0.10` ∧ ρ̄≤0.15 ∧ проекция IR_p ≥0.50 ∧ средний net IR_c ≥0.25) → **F2** (нетто-книга, OOF IR_p ≥0.70, `turn_net/Σturn ≤0.8`) → **F3** (пассивные филлы: edge/fill ≥ **+1.65** бп, n≥5000) → **F4** (GPU cost-aware ранкер + era-adversarial, Δ≥+0.10) → **F5** (один test, **только при OOF IR_p ≥0.80 ∧ CI LB ≥0.55**). **Разблокировано:** дивиденды — ISS не отдаёт (200, только `description`/`boards`), **T-Invest `InstrumentsService/GetDividends` отдаёт PIT-поля** (SBER 2019–2026: 7 событий, `declaredDate`/`lastBuyDate`/`recordDate`) ⇒ +2 компоненты; `InstrumentsService/Shares` = 1909 инструментов с `issueSize`/`apiTradeAvailableFlag`. **Закрытые ветки (не переоткрывать):** фабрика 2240 ячеек (PBO 0.625), per-signal гейт (0/6), буфер/EWMA, долгий холд, расширение вселенной lowturn, carry кривой, барьерный lift, плечо вместо IR (16× ⇒ σ 26 %/мес), положительный скос вместо Sharpe (усечение −3 % снижает среднее). test не читался; frozen не тронуты; живая торговля запрещена. Диагностики: `.tmp/ana_amplifiers.py`, `.tmp/ana_carry.py`, `.tmp/probe_divs_tinkoff.py` → `.tmp/*.json`. Документы: `docs/research/PLAN-20261209f-ir-ledger.md` + `PROMPT-20261209f-ir-ledger.md`. **Перепроверка (та же дата, по требованию владельца):** числа исправлены **прямым счётом месячных сумм** (`.tmp/ana_decomp.py` → `.tmp/decomp-h{5,10,15,20}.json`; активных дней **17.53/19.8, а не 21**) — прежние gross IR 0.412/0.416 и «издержка 73 %» были завышены формулой `turn×21` и заменены на **0.345/0.385** и **68/63 %**; добавлены **аудит бюджета** (PLAN §10: Приложение A даёт 0.551 IR → 6.2 %/кв ⇒ второй транш компонент обязателен, требуется средний net IR_c ≥0.333 при n=14/ρ̄0.10), **гейт F5** (test финансируется только при OOF IR_p ≥0.80 ∧ CI LB ≥0.55), **количественное требование R4** (edge ≥ +1.65 бп, выведено из 0.40·σ−gross), **поправка на train↔val динамику** (h10: train 0.094 vs val 0.473 — val-«длинный холд» не аргумент), и **§13 «Политика автономии: вопросы владельцу запрещены до конца плана»** с 4 триггерами эскалации (деньги/live, frozen, секрет, цель/риск/сплит) и таблицей дефолтных решений. Коммит `b69a223` (первая версия) + текущий (исправления).
- **2026-12-10 (обновление-7): F2 ЗАКРЫТ честным FAIL — эмпирическая нетто-книга измерена, OOF IR_p 0.339◄0.70 (EXP-20261209-004, TRIALS T-20261209-04 выполнено FAIL, VER-20261209-006 ЗАКРЫТ 2/2 PASS, тег `ir-ledger-F2-done`).** Книга = 6 компонент (lowturn + month_end + maxret_20 + low_vol + res_mom + mom_12_1, знаки от механизма, зафиксированы в F1/NEXT), кластеры liquidity/calendar/lottery/volatility/momentum, кластерный риск-паритет + tail-cap 0.35, **OOF** (ковариация — только train-активные дни, test никогда). Канон `RUN-20261210-070825-68a9d6a` == RERUN2 == (пост-фиксные репро A1 `F2-A1REPRO{2}`) байт-в-байт,
payload **`bab0b074…3fb05`** (прогоны `F2-RERUN`/`F2-SMOKE` — до фикса бродкаст-бага, payload `4b5c1d57…`, в коммит не входят). **Гейт (5 бит): 2/5 PASS** — turn_ratio train/val **0.6528/0.6594** ≤0.8 ✓✓; **IR_p val@3бп = 0.3391 < 0.70** ✗ (train 0.0387); **Δ к lowturn-alone = +0.0563 ≪ +0.35** ✗ (0.2828); **month-block bootstrap LB = −0.006 < 0** ✗ (B=2000 seed 20261209, mean 0.2861 %/мес) → **verdict FAIL <0.55 → R3 (широта по классам/событиям) — единственная ручка; R1-неттинг исчерпан измерением**. **Веса = fallback равных кластерных (0.2×5; внутри momentum 0.1+0.1); IPF НЕ сошёлся на реальной train-ковариации — честная причина: min off-diag corr кластерных P&L −0.187, min eigval 7.04e-06** (ключ `ipf_reason` в отчёте, fallback детерминирован, tail-cap capped []). **НАЙДЕН И ИСПРАВЛЕН ДО КАНОНА МАТЕРИАЛЬНЫЙ БАГ:** `cluster_books`/`cluster_pnl` (Series×DataFrame бродкаст → кластерный P&L тождественно 0 → ковариация 0 → ложный fallback; pandas 3.0.6/numpy 2.5.3); фикс — кластерная книга = per-(day,secid) поэлементное среднее (DataFrame), P&L = `(book_c·r_next).sum(axis=1)` + 3 регрессионных теста; **числа книги не изменились** (fallback веса те же — измерение `assemble_book` всегда было корректным; восстановлена честность причины). ρ̄ daily rank-IC = **0.102956** (n_common 172); placebo 200/seed: p=**0.105** (mean_null 0.0685, q05 −0.2848); IR_p-проекция 0.1897; аудит бюджета avg IR_c 0.0953 → **2.09 %/кв**, required 0.413 (gap 333 %), target_met=False; yearly val 2023 +0.5473/2024 +0.5137/2025 −3.1024 (последний строго отрицателен); audit **`n_test_days_read_but_never_used=412`** (test никогда в статистиках). Полный pytest **1698 passed exit 0** (1673+25). frozen (панель `a04866cd…`/каноны F0/F1/F3/F4/метки/touch_grid) не тронуты; цель/риск/сплит не менялись; живая торговля запрещена. **Следующее — R3 (второй транш широты по классам/событиям: OFZ/ETF/интрадей-фьючерсы/события; T-Invest `GetDividends`/`Shares` уже разблокированы; гейт повтор F2) — единственная оставшаяся ручка; без R3 F4/F5 недостижимы (ΣIR² ≪ 0.676).**
- **2026-12-10 (обновление-8): R3 ЗАКРЫТ честным FAIL, 0 selected (EXP-20261209-005, TRIALS T-20261209-05 выполнено FAIL, VER-20261209-007 ЗАКРЫТ 2/2 PASS, тег `ir-ledger-R3-done`).** Второй транш широты — 5 компонент на frozen-панели `a04866cd…` (β-нагрузки к классам + size), знаки/пороги зафиксированы пре-рег ДО прогона: `src/nn_robot/data/{xsec_r3}.py`, `scripts/{xsec_r3}.py`, `configs/xsec_r3.yaml`, `tests/test_xsec_r3.py` (13); полный pytest **1711 passed exit 0** (1698+13). Канон `RUN-20261210-112728-2774950` == R3-RERUN байт-в-байт (payload **`90975db7fb3b2a639af71c65f561927e46d3c7f28764292a71cddf25b1c35070`**; два фикса CLI без изменения логики: escape шапки таблицы + None-print при 0 selected). **Гейт R3 (fail-closed): {n_abs_ge_2:false, avg_selected_ge_030:false, rho_le_015:true} → verdict FAIL, n_selected=0, projection IR_p=null.** Паспорта @7бп (train/val): `rate_load` −0.102/−0.483, `fx_load` **−0.336/+0.256** (flip), `fut_load` −0.300/−0.044, `oil_load` **−0.203/+0.262** (flip), `size_small` **+0.266/+0.065** (единственный знако-устойчивый; CPCV mean 0.2274, **npos 4/6 stability_ok=True**, но <0.30 в val → не отобран). **ρ̄ отличный** — r3-only **0.007642** (n 1038) / r3+lowturn **0.006169** / r3+6-F2-книга **0.012918** (n 151): корреляционный гейт не был бы проблемой, стена — сила сигналов. **Бюджет §10:** book recon avg **0.0953333** (rel 0.035 % vs F2, tol 2 %, recon_ok=True); **combined n=6 avg 0.0953 → IR_p 0.2263 → 2.5 %/кв, required 0.3462, gap 263.2 %, target_met=False**; 14-position target avg 0.3332. Покрытие: `fx_load` val **254/412** — плоские USD-окна (0-дисперсия β-окна 126д → NaN у всех имён; прокси usd 2019-01-03…2026-12-01, n 1577) = честная причина, не баг; **ETF BLOCKED-for-data** (лейка ETF нет, §13.1). **Повтор F2-гейта НЕ запускается (решение по факту 0 selected):** 0 компонент вошло в книгу — расширять нечем, книга осталась 6-компонентной F2. **Ceiling: R1/R3/R4 — все учебные ручки плана измерены и исчерпаны**; германтичная незакрытая дверь — **F4 (GPU cost-aware ранкер + era-adversarial, Δ≥+0.10) на текущих 6 компонентах**, затем F5 (один test при OOF IR_p ≥0.80 ∧ CI LB ≥0.55). test не читался (audit **`n_test_days_read_but_never_used=412`**); frozen (панель/каноны F0/F1/F2/F3/метки/touch_grid) не тронуты; цель/риск/сплит не менялись; живая торговля запрещена.
- **2026-12-10 (обновление-9): CEILING плана ΣIR² опубликован — честное NO_GO по плану §5/§8/§9 (отчёт `reports/ceiling-IR-LEDGER-20261210.md`, тег `ir-ledger-ceiling-done`, docs-only, код не менялся; TRIALS T-20261209-06, journal 2026-12-10).** **ИСПРАВЛЕНИЕ ИНТЕРПРЕТАЦИИ обновления-8** («германтичная незакрытая дверь — F4»): это **ошибка интерпретации пре-рег гейтов** — план §5.255 «F4 не финансируется, пока F2 < 0.70 (иначе "обучаем на шуме")», §9.322 «не строим NN до того, как линейная книга дала IR_p ≥ 0.70» и §8 F4 — только при `IR_p ≥ 0.70` (полоса 0.55–0.70 — через F3→R3, выполнена и провалена). Измеренный **F2 = 0.3391 < 0.55** ⇒ **F4 НЕ финансируется**; F5 тоже (гейт OOF IR_p ≥ 0.80 ∧ CI LB ≥ 0.55; 0.339 ≪ 0.80); **test не сжигается**. **Дефицит ΔΣIR² (план §10):** бюджет **0.676** (0.822²) vs книга **0.0512** (проекция 0.2263², ρ̄ 0.0129) / **0.1150** (эмпирика 0.3391²) → **не хватает 5.9–13.2×**; required avg IR_c 0.3462 (n6/ρ̄ 0.0129) vs измеренное 0.0953 → **gap 263.2 %**, target_met=false. **Измеренный максимум каждой ручки (все canonical + VER 2/2 PASS):** R1 cost — одна компонента max ≈0.35 net даже @1 бп (0.312/0.351); R3 широта — **0 selected** из 5; R4 пассив — **отрицательна** (−1.5 бп, все ярусы <0); F1 зоопарк — 0/11; F2 книга — 0.339; горизонт (H=10..30 обрушивает), широта (48→188 имён 3.25→0.93), carry кривой = 0. **Вывод:** все учебные ручки плана (R1/R3/R4/F1/F2) **измерены и исчерпаны** — дефицит в информации доступных daily-источников MOEX, не в протоколе/мощности/геометрии (oracle T0.3 prec 0.9324 — потолок судьи достижим). **Какое допущение менять (план §8: НЕ порог/геометрию/сплит):** информация ежедневных кросс-секционных признаков вселенной MOEX (40–80 имён, 1m-агрегаты, опционная поверхность ISS, кривая, макро) недостаточна для ΣIR² ≥ 0.676. Fork владельцу (§13.3, без вопросов в чат): A) forward-стакан/лента ADR-0022 (сбор фоном `aut_2402af8b…` с 2026-12-04, retention 180 дн) + I2 window-эмбеддинги 1m — единственный недозакачиваемый источник, paper; B) платные данные (деньги — решение владельца); C) другой класс сделки (новые данные + pre-reg + ADR); D) пере-таргет (только владелец, ADR). F4/F5 обоснованы **только** когда будущий вход даст линейную книгу OOF IR_p ≥ 0.70 / ≥ 0.80. test не читался (audit 412); цель/риск 0.4 %/сплит 70/15/15/геометрия frozen не менялись; frozen (панель `a04866cd…`/каноны F0/F1/F2/F3/метки/touch_grid) не тронуты; живая торговля запрещена (G7/G8).
- **2026-12-09 (обновление-6): F3/R4 ЗАКРЫТ честным FAIL — пассивное лимитное исполнение измерено ОТРИЦАТЕЛЬНЫМ (EXP-20261209-003, TRIALS T-20261209-03 выполнено FAIL, VER-20261209-005 ЗАКРЫТ 2/2 PASS, тег `ir-ledger-R4-done`).** Пассивный лимитный BUY под рынком на 1m (консервативная модель филла `low_{t+1}<P`, PIT-полспред Roll за [D−20,D−1), edge = mean(mid_{t+2..t+6})−P): `src/nn_robot/data/passive_fill.py`, `scripts/xsec_f3.py`, `configs/passive_fill.yaml`, `tests/test_passive_fill.py` (25); полный pytest **1673 passed exit 0**. Канон `RUN-20261209-202554-de6326f` == RERUN байт-в-байт (payload `2607e536a1e6066d52f80557496aa7f0d2dc088e18bde362ba3f4763c43281ec`). Вселенная **142 акции** (1m coverage ≥0.95, ровно пре-рег) + 523 фьючерса (report-only); сплит 1495/319/319 (val_start 2024-12-24, test_start 2025-12-26); **test не грузился** (audit `n_test_days_never_loaded=319`, 29 328 135 баров дропнуты на чтении). **Гейт (wide-ярус) FAIL:** train edge **−1.496 бп** (n 7 476 473, day-block CI [−1.636,−1.383]) **< +1.0**, val **−1.605 бп** (n 2 896 889, CI [−1.750,−1.466]) < +0.5; `ir_equiv_lowturn=−0.0501`. **Все ярусы отрицательны** (train/val): narrow −1.273/−1.471, mid −1.342/−1.580, wide −1.496/−1.605, futures −2.001/−2.088 бп; median ≈ −0.03…−0.45 (хвост крупных AS тянет mean); CI исключает 0 — систематика: adverse selection доминирует над сэкономленным спредом (5-мин fair value ниже цены филла). **Дверь R4 закрыта (§8: edge < +1.0 бп); R1 (стоимость исполнения) — ЕДИНСТВЕННАЯ ручка; пассивная нога в budget НЕ входит** (измерена отрицательной на единицу оборота). **Следующее — F2 (нетто-книга на 3–5 кандидатах F1**: `month_end`/`maxret_20`/`low_vol`/`res_mom`/`mom_12_1` — слабые/знаковые флипы, исследовательски; OOF IR_p ≥0.70, `turn_net/Σturn ≤0.8`, R1-экономика 7→5 бп/фьючерсная нога).
- **2026-12-09 (обновление-5): F1 ЗАКРЫТ честным FAIL, 0/11 (EXP-20261209-002, TRIALS T-20261209-02 выполнено FAIL, VER-20261209-004 ЗАКРЫТ 2/2 PASS, тег `ir-ledger-F1-done`).** Зоопарк = 11 сигналов (9 панель + 2 дивидендных через T-Invest `GetDividends`, стор `data/raw/dividends/RUN-20261209-153338-86195cf/`, 1220 событий): `src/nn_robot/data/{xsec_zoo,dividends}.py`, `scripts/{xsec_f1,ingest_dividends}.py`, `tests/test_{xsec_zoo,dividends}.py` (17+18); полный pytest **1648 passed exit 0**. Канон `F1-CANON2` (tier liquid, `--dividends latest`): **`n_selected=0`, verdict «zoo insufficient, R4 main», §8 <0.40**; панельные сигналы net IR@7бп отрицательны или модуль<0.10/знак-flip (лучший train `month_end` +0.0061; `maxret_20`/`low_vol` val +0.160/+0.139 при train<0); **CPCV stability_ok=False у всех 11**; **ρ̄=0.04728** (≤0.15 ✓ — единственный PASS-бит); **lowturn-референс = канон F0 1-в-1** (0.3451/0.385, net@7бп 0.1104/0.1438); аудит Прил. A avg 0.2234 → IR_p 0.5513 → 6.16 %/кв gap 49.11 %; **дивиденды не спасли** (coverage ≥3 = 139 < 200 — fallback пре-рега; `div_yield` −0.533/−0.559; `ex_date` вырожден после `−z20` rolling 20/min12 — coverage_note); **детерминизм** payload `3b82848c…` канон==rerun (фикс: `canonical` исключён из stable-хеша); test не читался (audit 412). **Следующее (по §8 <0.40): R4 (пассивное исполнение: лимиты 7→5 бп + фьючерсная нога ≈2.1 бп, edge ≥ +1.65 бп, n≥5000) — ГЛАВНАЯ волна; F2 на 3–5 лучших кандидатов** (`month_end`/`maxret_20`/`low_vol`/`res_mom`/`mom_12_1`, слабые/знаковые флипы — только исследовательски).
- **2026-12-09 (обновление-4): F0 ЗАКРЫТ PASS (EXP-20261209-001, VER-20261209-003 ЗАКРЫТ 2/2 PASS (A1+A2 слепые), тег `ir-ledger-F0-done`).** Производственный леджер `src/nn_robot/data/xsec_ledger.py` + CLI `scripts/xsec_ledger.py` + `configs/xsec_ledger.yaml` + **13 тестов**; полный pytest **1613 passed exit 0**. `lowturn` зарегистрирован компонентой #1: паспорт судьи S0 (train rankIC +0.0241 t3.86 mono +0.333 gross 3.25 bps/d turn 0.3159 netSh 0.110 net%/мес 0.183 / val +0.0341 t4.23 mono +0.527 3.38/0.3055/0.144/0.245) + **cost-ladder прямым счётом месячных сумм** (gross **0.5704 %/мес train / 0.6688 val**, σ **1.6529 / 1.737**, grossIR **0.3451 / 0.385** — 1-в-1 с планом §2.2, rel diff 0.0 %; netIR train 0.1104@7бп / 0.2781@2бп / 0.3116@1бп) + corr-механика (1×1 placeholder, ρ̄ из F1) + проекция `IR_p(14,0.10)` + аудит бюджета §10 (**avg IR_c 0.2236 → 0.5516 → 6.16 %/кв, gap 49.02 %, target_met=False** — подтверждён: Приложение A только первый транш). `s0_baseline_ok=True` (ΔIC/ΔSh/Δturn 0.0); verdict **PASS** fail-closed; audit `n_test_days_read_but_never_used`=412; байт-детерминизм ×2. Отчёты `reports/xsec-ledger-F0.{json,md}`. test не читался; frozen-панель/канон не тронуты; цель/риск/сплит не менялись; живая торговля запрещена. **Следующее — F1 (зоопарк компонент: первый транш Приложение A + второй транш R3, гейт `|IR_c|≥0.10` оба сегмента ∧ ρ̄≤0.15 ∧ проекция IR_p ≥0.50 ∧ средний net IR_c ≥0.25); дивиденды — T-Invest `GetDividends` (ингест `data/raw/dividends/`).**

- **Предыдущая дата (история S0/S2a/S2b):** 2026-12-09 (обновление 2026-12-09: **S0 — судья-квадруплет реализован и ПРИНЯТ (PASS)**, ветка `wip/ic-first`). канон = `scripts/xsec_eval_baseline.py` → `reports/xsec-s0-baseline.json` (рецепт владельца, commit `2b20b5b` — воспроизводимый источник истины; старые числа базы `.0263/.0342`, mono `+.24/+.54`, netSh `0.16/0.35–0.47`, turn `0.312` — **STALE, заменены каноном**). Production-судья `src/nn_robot/data/xsec_eval.py` + `scripts/xsec_eval.py` + `configs/xsec_eval.yaml` + `tests/test_xsec_eval.py` (10 тестов: 5 обязательных судьи — IC==spearmanr 1e-12, numpy-маска вместо `df&series`, mono по-дням≠pooled, excluded в обороте, P&L только `close.pct_change().shift(-1)`; + формула/интеграция) + спека `docs/architecture/xsec-eval.md` + EXP-20261208-003. **Квадруплет lowturn (train/val):** rankIC **0.0241** (t 3.86, 789 дн) **/ 0.0341** (t 4.23, 396 дн), знак IC в каждом году >0; mono **0.333 / 0.527**; gross **3.25 / 3.38** bps/день; turn **0.3159 / 0.3055**; netSh **0.110 / 0.144**; net%/мес **0.183 / 0.245**; down/up **+8.13/−1.37 / +3.83/+2.79** (все гейт-биты T-20261208-06 ✓). **Анти-контроль `lowrange`** (ставка на падение рынка): train mono **−0.782**, flip down/up **+14.28/−27.9** → PASS (прибор исправен). **test НЕ читался** (hard-mask, audit-бит `n_test_days_read_but_never_used=412`, числа только train/val). Допуски к канону: |ΔIC|≤0.0005, |ΔSh|≤0.005, |Δturn|≤0.002; monthly-серии 45/20 мес — 1-в-1; диффы все 0.0. Детерминизм байт-в-байт. Канонический отчёт `reports/xsec-eval-RUN-20261208-221547-2b20b5b.{json,md}`, verdict **PASS** (baseline_ok ∧ anti_test). **Проверка 2 субагента-критика (blinded): CRITIC-A PASS** (независимый репро канона byte-identical + code-review на PIT/no-lookahead, 12 конвенций канона корректны) **+ CRITIC-B PASS** (red-team/leakage: 2-D маски везде, excluded в обороте, net=gross−cost·turn без двойного учёта, test не читается на границах траншей, вырождения 1-месячного сегмента задокументированы); 2 LOW (audit-бит переименован `n_test_days…`, `train_end` уточнён на 2023-09-12 информативно — сегменты срезаются по `segment`) исправлены. pre-reg TRIALS T-20261208-06 → **выполнено (PASS)**. Полный pytest **1574 passed exit 0**. Цель/риск/сплит не менялись; frozen-панель `a04866cd…` не тронута. **S2a ЗАКРЫТ честным FAIL (2026-12-09, тег `s2a-done`):** пре-рег T-20261208-12 (сетка 3×2=6 ячеек EWMA span{3,4,5}×hold{10,15}, cost 7 бп) ДО прогона (коммит A `4920277` — пре-рег+код+тесты). `src/nn_robot/data/xsec_eval.py` + `ewma_smooth`/`_buffer_indicators`/`rank_buffer_book` + `evaluate_signal(book=None)` (default → канонический `build_book`, байт-идентичен S0) + `scripts/xsec_s2a.py` + `tests/test_xsec_s2a.py` (15); полный pytest **1589 passed exit 0** (1574+15). **Отчёт `reports/xsec-s2a-RUN-20261209-065052-4920277.{json,md}`, verdict FAIL** — ни одна ячейка: **оборот** 0.316→0.088–0.128 (hold-15 проходят ≤0.10 в обоих: train 0.0977–0.0980 / val 0.0874–0.0889), но **net-Sharpe train ОТРИЦАТЕЛЕН во всех 6** (0.012…−0.090; val 0.124–0.325): буфер режет gross сильнее оборот (exposure 0.5/0.5 лишь при состоянии; 3.25→0.19–0.75 bps/день train при cost 0.7 bps/день). **Потолок:** min_turn_day_max **0.0977** ✓(0.10) / max_net_sharpe_mo_min **0.012** ✗(0.25, запас +0.238); rankIC span3 +0.0270/+0.0304 — в шуме к базе; mono val +0.600–0.648. Детерминизм байт-в-байт (повтор, 6/6 cell sha). Анти-контроль не изменился. EXP-20261208-004; TRIALS T-20261208-12 → выполнено (FAIL); леджер строка S2a FAIL. **Проверка 2 слепых критика (reduced-scope 2/2, [VER-20261209-001](verification/VER-20261209-001-S2a-rank-buffer.md)) — 2/2 PASS** (A1 байт-репро канона стало: payload идентичен modulo run-id, 6/6 cell sha, все 18 гейт-бит+ceiling пересчитаны 1-в-1, 412 test-days не читались, pytest 25 passed; A2 слепое ревью 7/7 PASS, 2 LOW не материальны). test не читался; frozen не тронуты. **S2b ЗАКРЫТ честным FAIL (2026-12-09, тег `s2b-done`):** пре-рег TRIALS T-20261208-13 (коммиты `33d2a10`→`c5247f0`→`1567160`→`8a75259`, тег `s2b-prereg`, ДО прогонов; слепой spec/red-team аудит пре-рега PASS, 2 MEDIUM закреплены: F4a prev-close/знаменатель, F5a источник/спецификация). Тестируемых сигналов **6**: F1a size=ln(ISSUESIZE) (кросс-секц. тильт; **коррекция ДО прогона** — ISSUESIZE снапшот, посуточный z20 вырожден; новый fetch `data/raw/iss_securities/RUN-*/`, 263 имени) + F4a 1m-flow (prev-close внутри дня, 1-й бар исключён из числителя И знаменателя) + F4b (close−open)/range + F4c close/waprice−1 + F5a rateβ к RGBITR (rolling-cov/var 126/min63 + shift(1) PIT) + F6a month-end (NaN вне событий). **F1b dividends BLOCKED-for-data** (нет публичного эндпоинта); F2 basis / F3 опционы infeasible-by-coverage (4/494 имён); F5b банки infeasible (нет секторной классификации). Реализация `src/nn_robot/data/xsec_families.py` + `scripts/xsec_s2b.py` + `tests/test_xsec_s2b.py` (11; полный pytest см. журнал). **Отчёт `reports/ic-first-S2-S2B-RUN1.{json,md}` (канон) + RUN2 (cache) + ORCH1 (повтор), verdict FAIL — n_pass_signals 0/6**: ни один сигнал не даёт rankIC≥0.02 в обоих; ΣIR²=0.0 (<0.676); corr-гейт 4 нарушения (F4a⇄F4b +0.561, F4a⇄F4c +0.412, F4b⇄F4c +0.564, F4a⇄F6a +0.302). **Интрадей-блок (F4a/b/c):** сильные train-эффекты (mono +0.939/+0.818/−0.345) но **значимый flip в val** (rankIC −0.033/−0.038/−0.071, t −4.91/−5.00/−8.75) = короткосрочный кросс-секционный reversal, не edge; F1a size — отрицательный тильт в обоих сегментах; F5a/F6a в шуме (t ≤ ±1.2, F6a 115/57 IC-дней). **lowturn-референс == канон S0 1-в-1** (санити судьи PASS). Детерминизм: payload_sha256 `1f72de6e10207057c7c3e0de32b3809c962ad0ea4a504e5e67130bec83528222` — 4 независимых прогона (fetch/cache/ORCH/критик ×2) байт-идентичны. EXP-20261208-005; TRIALS T-20261208-13 → выполнено (FAIL); леджер строка S2b FAIL. **Проверка 2 слепых критика (reduced-scope 2/2, [VER-20261209-002](verification/VER-20261209-002-S2b-families.md)) — 2/2 PASS** (A1 байт-репро ×2 fresh `1f72de6e…` идентичен, все точки 1-в-1, спот-чеки F4a/F6a, pytest 11 passed; A2 слепое ревью PASS — конструкции/PIT/детерминизм 1-в-1; **1 MEDIUM** `_corr_matrix` (scripts/xsec_s2b.py:191-213) аттенюирует |corr| к 0 на днях нулевой экспозиции 2016-2018 — вердикт НЕ меняет (все 6 и так FAIL; нарушения — пары с совпавшим покрытием ≫0.3), задокументирован в трекер для S3; LOW coverage-hole 2016-2018 в coverage_notes). test не читался/не сжигался (audit `n_test_days_read_but_never_used=412`); цель/риск/сплит не менялись; frozen-панель `a04866cd…` не тронута. **Ceiling: ΣIR²=0.0, n_pass 0/6** → **следующий шаг — ветка OrderLog/execution (PLAN §5.2 fallback)**: forward-микроструктура (лоб/лента, ADR-0022 — фоном уже собирается) + execution-readiness как единственный незакрытый информационный источник; S3–S5 (портфель/GPU/test) остаются актуальными только при кандидате. Проба-факт: basis акций недоступен (нет фьючерсов на отдельные акции), секундный OrderLog — предлагаемый источник VWAP/поток/дисп: ISS не отдаёт.
- **Предыдущая дата (история):** 2026-12-08 (обновление 2026-12-08: **ПОПРАВКА ВЛАДЕЛЬЦА после перепроверки (числа воспроизведены) — разворот «xsec-alpha-factory» на IC-first**, ветка `wip/ic-first`, план [PLAN-20261208e-xsec-ic-first](research/PLAN-20261208e-xsec-ic-first.md), пре-рег TRIALS T-20261208-06..11. Отменены тезисы `mom_1`=era-robust (rank-IC t −0.0143±0.0377 — мусор) и «условный IC по широте» (широта конфаундирована с эрой). **Судья = квадруплет на торгуемых днях (≥40 имён):** rank-IC(t) по годам ∧ монотонность средних по децилям ∧ торгуемый спред (block-bootstrap) ∧ P&L отдельно на up/down-днях; отбор — только при согласии всех четырёх; запрет цензуры |r|>25 %→NaN (bad_event — флаг, сплиты через corporate actions). Издержка измерена **one-way 6–8 bps** (Roll 2.1–6.0 + 5 bps комиссии). **База `lowturn`** (rank-IC .0263/.0342, монотонность +.24/+.54, спред +2.0/+9.5 bps/день, без переворота, beta-нейтраль; Sharpe 0.16 train / 0.35–0.47 val, 7/7 лет — **STALE, канон см. выше**). **Дефицит ΣIR² ≥ 0.676** (=0.822²); есть 1 компонента ≈0.35 ⇒ нужно ещё 4–5 ортогональных (|corr|≤0.3): div-yield/value, basis спот↔фьючерс, IV-skew, 1m-flow, rate-rotation OFZ, календарь/ребаланс + конструкции (`w~z/σ²`, rank-weight, sector-orth, tail-cap). **S2 done_when:** ≥6 компонент, каждая rank-IC≥0.02 в обоих сегментах ∧ монотонность≥+0.3 ∧ спред≥+2 bps/день ∧ без переворота ∧ |corr|≤0.3 ∧ ΣIR²≥0.676 по CPCV-OOF; иначе ветка OrderLog/execution. **S3:** OOF Sharpe≥0.70; **S4 (GPU):** loss=−Sharpe+λ·ортогональность+era-adversarial, Δ≥+0.15; **S5 (один test):** net≥3.0 %/мес ∧ DD p5≥−3 % ∧ n≥100 ∧ CI LB>0 ∧ PBO≤0.5. **val (20 мес) — только подтверждение (t≈1.65), решает CPCV на торгуемых днях.** test не читается до S5; цель/риск/сплит не меняются; frozen не трогать.)
- **Предыдущий (superseded этой поправкой к циклу «xsec-alpha-factory»):** волна W1 плана 20261208d закрыта честным FAIL — гейт не достигнут: max_sharpe 0.260 < 0.35, deflated 95 % LB −0.0145 %/мес, PBO 0.625 > 0.3, плацебо 0/2240; лучшая ячейка на val — шум; ветка §4.1 (forward-микроструктура ADR-0022 и/или платные данные) остаётся fallback при FAIL S2; тег `xsec-W1-done`, VER-20261208-003 2/2 PASS. W0 (frozen panel `a04866cd…`) — вход S0.
- **Предыдущий план (superseded 2026-12-08 новым PLAN-20261208d):** **[PLAN-20261207c-shares](research/PLAN-20261207c-shares.md)** — переключение на **акции MOEX**: рублёвый оборот `value` в 1m есть (SBER 9.60 млрд ₽/день 2019, 2.95 млрд 2026; 500/500 строк), TQBR — 511 бумаг. **Цель — 9 %/кв ДО налогов и ДО платы за тариф** (закон `F·EV ≥ 7.5` без изменений); плата 390 ₽/мес (0.47 %/кв) и НДФЛ 13 % (1.34 %/кв) — отдельные строки: после них при выполнении цели остаётся **7.19 %/кв**; для 9 % «после всего» нужен `F·EV ≥ 9.07`. **Тариф — «Трейдер» окончательно (0.05 %/сторона, биржа включена; «Инвестор» выведен из расчётов):** `c_R` 0.019 @стоп 10.8 % (только комиссия+слиппедж) ⇒ long-only K=15 — gross EV ≥ 0.257R; **двусторонняя K=15×2 (30 ног, gross 1.11×, fill 63/мес) — gross EV ≥ 0.138R**. Волны S0 (данные/QA) → S1 (событие на рублёвом обороте) → S2 (двусторонняя кросс-секция) → S3 (forward-микроструктура) → S4 (сборка/приёмка). Статус: неквалифицированный, тесты пройдены (шорт 73 бумаги); заём бумаг измерен (80 ₽ за 3 года ⇒ покрытые шорты бесплатны). Решения владельца: частота = портфель, тариф = «Трейдер», шорт-лист, ADR-0028. Пре-регистрация: TRIALS T-20261207-12..14. **Промпт исполнителю: [PROMPT-20261207c-shares](research/PROMPT-20261207c-shares.md).**
- **План по фьючерсам (пауза, не отменён):** **[PLAN-20261207b-fill-and-flow](research/PLAN-20261207b-fill-and-flow.md)** — денежный закон `F·EV ≥ 7.5` сведён к двум ручкам: требуемый лифт `1+7.5/F` (геометрия-инвариант) и honest fill; `U'_req` 0.659@17.62 → **0.5535@38** → 0.5148@66 при `T'=0.8421`. Волны F0/F1/U1/U2/U3/U4 — на паузе после переключения на акции. Промпт: [PROMPT-20261207b](research/PROMPT-20261207b-fill-and-flow.md); указатель: [NEXT](NEXT.md).
- **Действующий план (архив, цель/риск/gates):** **[PROJECT_PLAN_V2](PROJECT_PLAN_V2.md)** (ADR-0014): rolling front-контракты 2019–2026, **одно решение в день**, time-based split, затем ансамбль E1–E6. Старый `PROJECT_PLAN.md` действует в части целей/риска/gates.
- **S0 (T-20261207-12, 2026-12-08) — ЗАКРЫТА честным BLOCKED:** TQBR-лейк `data/raw/moex_shares/RUN-20261207-224128-ca68936/` (resolve 511 / daily 511, 632 304 строки / candles **300/300** топ-300 по `value_sum`, `--max-workers 4`, интегритет sha==manifest), QA: **4/5 бит PASS** (board TQBR; `VALUE>0` 1.0; corp 0 unexplained из 1136 кандидатов, known 387/387; split 0.706/0.1466/0.1474, sha `2ca591b9…`, purge 1/emb 5, reused), **`names_1m_coverage` FAIL 142/300 < 200** — **ограничение free-ISS по TQBR** (live-проба лейк==ISS бар-в-бар; окно 2023–2026 всё равно 162/300; не баг кода/селекции — топ-300 уже максимально ликвидные). EXP-20261208-001; **verification reduced-scope 2/2 [VER-20261208-001](verification/VER-20261208-001-S0-shares.md) ЗАКРЫТ 2/2 PASS** (A1 репро всех 7 групп чисел + `--stage qa` re-run reused:true + pytest 15 passed; A2 блокеров 0, MED-1/2 латентные + 4 LOW документированы); TRIALS T-12 → выполнено (BLOCKED), леджер `S0-data` DATA-BLOCKED, полный non-GPU pytest **1517 passed**. **Развилка владельцу (A: пере-таргет гейта ≤142 имён + ADR / B: окно 2023–2026 — всё равно FAIL / C: платный 1m)** — EXP §3а; S1/S2 формально гейтнуты гейтом S0 до решения; test не читался/не сжигался; цель/риск/сплит не менялись; живая торговля запрещена.

- **Действующий план (с 2026-12-08): [PLAN-20261208d-xsec-alpha-factory](research/PLAN-20261208d-xsec-alpha-factory.md)** +
  [PROMPT-20261208d-xsec](research/PROMPT-20261208d-xsec.md). Смена объекта: принимается **денежный путь**
  (`net %/мес`, DD p5), а не per-trade hit; поиск — **фабрика** (**2 240** ячеек, плацебо в каждой, deflated
  Sharpe/PBO) + **cross-sectional set-transformer** (loss = −Sharpe портфеля, heads rank/vol/abstention, MoE
  по режимам) + cost-aware портфель на измеренном спреде. Волны W0 (сплит+панель) → W1 (фабрика) → W2 (модель)
  → W3 (портфель/исполнение/DD) → W4 (один `test`). Пре-регистрация: TRIALS T-20261208-01..05.
  **W0 ЗАКРЫТ (2026-12-08, `wip/xsec-alpha-factory`, тег `xsec-W0-done`, commit `04f87f4`; verification
  **reduced-scope 2/2 [VER-20261208-002](verification/VER-20261208-002-W0-xsec-panel.md) ЗАКРЫТ 2/2 PASS**
  — A1 байт-репро с нуля (sha `a04866cd…` == frozen, 0 различающихся ячеек, все числа 1-в-1) + A2
  code-review (0 BLOCKER; **MED-1** унификация сплит-календаря build_split↔панель к S1 / LOW-1/2 — трекер)):** дефект S0 исправлен —
  `split.py::split_day_grid` (глобальная day-axis 70/15/15, `chrono_split`, purge **11**/embargo **5**, гейт
  `chronology_ok`; `build_split`/`_split_summary`/`qa_report` переведены на него, `val_ok`/`test_ok` — на
  day-долях); **frozen panel `data/reference/xsec_panel/RUN-20261208-xsec1/panel.parquet` — 583 260 строк /
  494 имён / 2 749 дней** (2016-01-04…2026-12-07), day_fractions 0.7003/0.1499/0.1499, `chronology_ok=true`
  (train_day_max 2023-09-12 < val_day_min 2023-09-13, overlap 0, block_changes 2), fwd-coverage h≤10 ≥0.95
  (1:0.9948…10:0.9721), n_excluded 7462; split-календарь = только валидные OHLC-дни (халт-плейсхолдеры
  2022-02-28…03-23 исключены — иначе 415/2767=0.151 > 0.15); **sha `a04866cda044…` == manifest, `--reuse`
  байт-стабилен, gates.all_pass=true**. pytest **1527 passed** (было 1517; +10 новые split/xsec-тесты,
  батч 39 passed). Отчёт `reports/xsec-panel-RUN-20261208-xsec1.json`. **Следующий шаг — W1 (альфа-фабрика,
  2 240 ячеек, N_trials фиксируется в TRIALS до прогона).**
- **W1/B2 (2026-12-08, `wip/xsec-alpha-factory`):** grid-движок
  `src/nn_robot/data/xsec_grid.py` (wide `[n_day,n_secid]`, z/rank/tz/minr scores, regime-tone×0.5 weights,
  quint/rw top+bottom 20%, radix-gate ≥40, conditions train-only, monthly 0-fill stats, dayblock CI B=2000
  seed 20261208, gate: real≥1 ∧ placebo 0 ∧ sr>sr_star(2240) ∧ psr≥0.95 ∧ ≥6/10 годов, дефлейтинг встроен,
  smoke-пропуск gate/PBO) + CLI `scripts/xsec_factory.py` (B1-фичи → wide + `fwd_ret_*` из frozen-panel,
  frozen-артефакты + `payload_sha256`, `--reuse`→exit 1, PBO report-only subsample ≤512) + 16 тестов.
  **pytest 34 passed exit 0** (B1 не тронут). **Smoke ×2 (`--smoke-days 400`, CPU ~51 с): окно
  2022-01-18…2023-09-12, 2240×2240, structure_ok=True, payload sha `0669653e8b…` байт-идентичен (2 data-root),
  exit 0.** Исправлено до smoke: fwd из panel (B1 не эмитит), `gate["pass"]`-guards в smoke-mode, primary-cost
  в `gate_verdict`. test не читался; **канонный full-run — train-окно целиком (2016-01-04…2023-09-12,
  1925 дн, active 800), CI/дефлейтинг встроены** — см. W1 CANON ниже.
- **W1 CANON — ЗАКРЫТ честным FAIL (2026-12-08, `xsec-factory-W1CANON2`, `wip/xsec-alpha-factory`):**
  **gate.pass=false, n_pass_real 0 / n_pass_placebo 0.** Два найденных ранее бага (3 дефекта) затронули
  входной слой: (1) NaN-eligible-маска (старый канон `W1CANON` — сломанная вселенная **331.9 имён/день**,
  max_sharpe 0.249331 — **superseded, сохранён как история**); новая `eligible_wide` (NaN→False) даёт
  реальную вселенную **50.06 имён/день / медиана 42 / train-active 800/1925 = 0.416** (пре-рег конвенция);
  (2) PBO `.T`; (3) best по всем 2240. 3 регрессионных теста, pytest 37 passed. **Канон (train-only, 93 мес/
  8 лет, costs 0.0010/0.0007): max_sharpe 0.260198 < 0.35, n_ge_sr_star 0 (sr_star 0.3626), deflated 95% LB
  −0.0145 %/мес, PBO 0.625 > 0.3 (report)**; best-по-дефляции index 1844 `risk/tz/h10/quint/reg3`
  (train +0.0131 %/мес, годы «+» 2/8; **val (report-only) +0.033 %/мес, день-CI [−0.463, +0.602] ∋ 0**, dd p5
  −1.95 %); плацебо 0/2240. **Байт-детерминизм:** репро того же run-id → payload_sha256
  `d3c32087c196…` байт-идентичен. EXP-20261208-002; TRIALS T-20261208-02 → выполнено (FAIL); леджер `W1-xsec`
  FAIL; VER-20261208-003 ЗАКРЫТ 2/2 PASS (A1 независимый байт-репро канона + clean-eligibility + val отчёт;
  A2 code-review — 0 блокеров, 3 LOW приняты). **Чтение: кросс-секц. нормализация × 90 дневных+1m-агрегатов не
  даёт ячейки ≥0.35 (согласуется с probe-порогом |t|≈2.9). Далее — ветка §4.1 плана: forward-микроструктура
  (ADR-0022) и/или платные данные (OrderLog/1m пакет B 4500 ₽/мес — решение владельца); W2 (T-03) не
  финансируется до решения.** test не читался; цель/риск/сплит не менялись; frozen panel не тронута;
  живая торговля запрещена (G7/G8).
- **Замеры 2026-12-08, ПОСЛЕ рекчекa (`scripts/probe_xsec_panel.py` → `reports/probe-xsec-panel.json`), train-only:**
  панель **583 262 строки / 496 имён / 2 749 дней** (2016-01-04…2026-12-07), но **торгуемая вселенная —
  40–80 ликвидных имён в дне** (среднее 48.8, медиана 41; дней с ≥ 40 имён — **1475/2749 = 53.7 %**; по годам
  2016 15 → 2023 71.5 → 2026 78.9). **Арифметика цели:** `3 %/мес` ∧ `DD p5 ≥ −3 %` ⇒ `σ ≤ 3.65 %/мес` ⇒
  **net-Sharpe ≥ 0.822/мес ≈ 2.85 годовых**, инвариант к плечу/размеру. Измерено (net 0.10 % one-way):
  `mom_5` **+0.194 %/мес** (t 1.88), `amihud` +0.319 (t 1.72), `mom_12_1` +0.276 (t 1.46) — при пороге
  **\|t\| ≈ 2.9** для 18 триалов **не проходит ни один**; **плацебо −0.108 %/мес** = чистые издержки;
  σ реальных сигналов 1.0–1.8 %/мес ⇒ CI ±0.20…0.37 %/мес (train), ±0.45…0.81 % (val/test);
  события индексов IMOEX/RTSI: 7 включений (t 0.73) / 13 исключений (t 0.14). Разрыв до цели — **4.2×**.
- **Рекчек 2026-12-08 нашёл 3 бага в первой версии пробника (числа исправлены):** мёртвый guard `MIN_NAMES`
  (`lw.notna()` после `astype(float)` = 496 колонок), прогрев 250 дней (убивал весь 2016 и занижал вселенную),
  транши по календарным дням вместо активных (разбавляло экспозицию и издержки). Независимая long-format
  реализация подтвердила знаки/порядок величин (расхождение ~0.1 %/мес из-за определения траншей).
- **НАЙДЕН МАТЕРИАЛЬНЫЙ ДЕФЕКТ S0 (2026-12-08, не был пойман VER-20261208-001; подтверждён независимым
  методом):** `ingest_shares.build_split` (`src/nn_robot/data/ingest_shares.py:936-940`) делит 70/15/15
  **внутри каждого имени**, а не по глобальному календарю ⇒ **413 из 415 test-дней** и **93 815 из 94 836
  test-строк (98.9 %)** имеют календарный день, присутствующий в train; 1165 val-дней в train;
  `segment_block_changes` **1532**; внутри имени сплит хронологичен (**0 нарушений на 511 имён**);
  `train_day_max` 2026-12-03 > `test_day_min` 2025-04-21 (SBER: train ≤ 2023-09-04, test 2025-04-21…;
  ABIO при короткой истории: train ≤ 2025-12-08, test с 2026-06-11). Гейт-бит `split_70_15_15` = **True**
  проверяет только доли (0.706/0.1466/0.1474) ⇒ **PASS ложный**; A1 воспроизводил числа, A2 читал код, но
  семантику «per-secid» не поймал. Исправление — первое действие W0 (через `data/split.py::chrono_split`+
  `purge_embargo`, purge 11 / embargo 5) + гейт-бит `chronology_ok` + тест-регрессия. **До исправления
  панельные/кросс-секционные метрики на этом сплите считать нельзя** (утечка).
- **Фаза:** 2 → **goal-recovery-цикл ЗАКРЫТ честным NO_GO (2026-12-04, merged в main `03e7cfc..6a46061`)**: PLAN-20261203 (W0.1–W4) выполнен — W0-все данные/метки/судья и 3 verification 3×2 **6/6 PASS** (VER-20261203-004 W0, VER-20261204-001 W2/W4, VER-20261204-002 W0.4), но **W2 (TCN на F4) не дал кандидата** (prec@27 0.296 < base 0.366, EV −0.291R, rate 2.88/мес) → **stop-rule 4: test НЕ запускается/не сожжён**; живая торговля запрещена (G7/G8 нет). ADR-0020 (геометрия 1.0/1.65/H30, база 0.379, требуемый lift 1.85x) + ADR-0021/0022/0017-amend/0019 приняты. **Новый цикл PLAN-20261204 «no-wait» (ADR-0023, 2026-12-04): research НЕ блокируется forward-сбором** — W3-сбор идёт фоном (ADR-0022, automation `aut_2402af8b…` 18:44 MSK будни, старт 2026-12-04, ≈130 торговых дн), параллельно идёт опционно-информационный цикл: options history ISS 2019–2026 + Black-76 IV + блок `O_*` (20–25 фич) → **F5 = F4 + O_*** → tail-first TCN (5 сидов, судья v2 threshold, conformal) → при `lift<1.20` честный NO_GO без test + ceiling-отчёт. Шаг 1 (судья v2 + починка кластерного канала, rate W2 2.88→7.89/мес, NO_GO не изменился) — принят, TRIALS pre-reg T-20261204-01..04. Итог goal-recovery-цикла — [NOTE-20261203-goal-recovery-NO-GO](research/NOTE-20261203-goal-recovery-NO-GO.md). E2/E3 на старом F3/F4 не запускать, test не читать. **PLAN-20261204 «no-wait» (опционы) — цикл ЗАКРЫТ честным NO_GO (2026-12-05)**: options history 13/13 семейств × 1962/1962 дн (физический лейк 24 361 348 строк), identity 401 314 SECID; блок `O_*` 22 фичи (coverage 0.8226), F5 182 фичи; **T-02 lift-гейт REJECTED long+short** (max устойчивый 1.126 < 1.20); **T-03 TCN на F5 — NO_GO** (prec 0.2973 < base 0.3664, EV −0.235R, ΔF5−F4≈0 → O_* без ранжирующей информации) → **stop-rule 4: test НЕ запускается/не сожжён**, ceiling-отчёт `reports/ceiling-OPTIONS-NO-GO.md`; **VER-20261204-003 — 6/6 PASS, merged в main (fast-forward)**; следующий research-цикл — на всех доступных данных (W3 forward-сбор ADR-0022 — фоном, не гейт; ADR-0023/0024). **PLAN-20261205 target-recovery (S1–S5) — цикл ЗАКРЫТ честным NO_GO по kill-criteria S5 (2026-12-05/06, `wip/target-recovery`, HEAD `10c1aa2` + батч W2/W3/I5; pytest **1089 passed**):** W0 (T-10/11/15) закрыт (goal-distance 1.851/1.782/1.388; edge-bank A/B **tier-1 FAIL** — EV<0 под судьёй; DD-envelope **S2 PASS** p5 −1.4753 %; ADR-0025 принят), затем **ни один из новых информационных каналов не дал лифта**: W2 спред front/next (T-12) → **NO_GO** (base_cost_ok 0.156/0.167 ≪ 0.55, c_R 0.658 ≫ 0.10, throughput 6.1 < 7.5; экономика убита издержками двух ног; **T-13 не запускался**), W3 `W_*` макро (T-14) → **REJECTED long+short** (0/36; max `w_vix_z252|lo` 1.221 WFCV 2/4), I5 вся кривая (T-16) → **REJECTED long+short** (0/66; max 1.156/1.164, null NS) → **kill-criteria: required/observed = 1.782/1.199 ≈ 1.49 > 1.05** → **ceiling-отчёт [reports/ceiling-TARGET-2026.md](reports/ceiling-TARGET-2026.md)**; развилка владельцу: пере-таргет / другой класс сделки / orderbook+I2 в paper; цель/риск/сплит/test не менялись, test не сжигался, живая торговля запрещена (G7/G8 нет); W3 forward-сбор (ADR-0022) — фоном.
- **Модель:** v1-бейзлайны logit/XGB обучены (NO_GO, MDL-20261130-001/002) — остаются как воспроизводимый baseline. E1-GBDT (V2, MDL-20261201-003/004) — честный NO_GO, заморожен. **Повтор E1 на F2/v1b (G4 intraday, MDL-20261201-005/006) — тоже честный NO_GO** (1m до 16:05 даёт слабый, но статистически реальный ранжирующий сигнал — PR-AUC значимо > shuffle-null, однако lift vs v1 незначим и precision ≈ base/random → операционной точности нет). Нейросети (TCN/Transformer/ensemble) **не запускаются до нового сигнального feature set** (не форсировать; кандидаты — label-барьеры/горизонт через ADR, классификатор-вторично, микроструктура).
- **Живая торговля:** запрещена
- **Владелец:** пользователь (kvo2006), исполнитель — opencode + субагенты


## §2. Что уже сделано (закрытый чек-лист)

> Источник: `docs/STATE.md:862-948` (git `4f86c04`).

## 2. Что уже сделано

- [x] Изучены предметная область, T-Invest API, тарифы, MOEX ISS.
- [x] Проверены GPU/CUDA, Python, пакеты, RAM/CPU, диски.
- [x] Проверен доступ к MOEX ISS (HTTP fallback), минутные свечи на проверенных контрактах 2019–2026, история, спецификации фьючерсов.
- [x] Зафиксированы комиссии «Трейдер» и биржевые сборы.
- [x] Создан каркас проекта, конфиги, README, ADR, шаблоны.
- [x] Создан план и правила (см. ссылки).
- [x] Зафиксирован сплит 70/15/15 и добавлен `tests/test_validation_split.py`.
- [x] Добавлены `scripts/check_env.py`, `scripts/run.ps1`, `scripts/bootstrap.ps1`; GPU и split проверены.
- [x] Открыт verification-тикет [VER-20261128-001](verification/VER-20261128-001-bootstrap.md), статус PENDING (6 проверок).
- [x] Проведён аудит плана: исправлены Wilson LB (0.60), expectancy (0.75R), fit на train+val, время решения 18:55, квалификация sandbox/2019.
- [x] Git-workflow добавлен в план/правила: commit + push после каждой задачи/вехи, WIP-ветки, запрет секретов; первый commit `bfa48f0` запушен.
- [x] Добавлены `AGENTS.md` (opencode) и `opencode.jsonc` с instructions.
- [x] Локальный `.venv` создан; CUDA-PyTorch 2.14, пакеты установлены; `requirements.lock.txt` сгенерирован.
- [x] Cоздан `.env` (gitignored), account_id записан; CA-bundle Минцифры собран; REST проверен с `verify=True`.
- [x] Токен проверен: read-only, `ACCOUNT_ACCESS_LEVEL_READ_ONLY`; полный доступ отсутствует.
- [x] **Цикл 1 завершён: data-адаптеры** (`src/nn_robot/data/`: transport, moex_iss, tinkoff_rest), `configs/data_sources.yaml`, `check_env.py` блок data_modules; тесты (115 passed); спецификация `docs/architecture/data-ingest.md`; verification [VER-20261128-002](verification/VER-20261128-002-data-adapters.md) — **6 PASS** (A1-F..A6-F), заморожено `0a9d2b6`, merged в main.
- [x] Smoke (read-only токен + CA): ISS listing 536, specs SiZ6 28 ключей, buysellfee 3.81 ₽, candles SiZ6 tz-UTC, daily 230; T-Invest futures 608, accounts, margin — все PASS.
- [ ] **Безопасность:** read-only токен случайно попал в вывод сессии — отозвать/перевыпустить.
- [ ] Full-access trade-токен (текущий read-only), пополнение до 250 000 ₽, маржинальная торговля, sandbox.
- [ ] Проверка стоп-заявок на боевом контуре 1 контрактом.
- [x] **Цикл 2 (шаг B) завершён:** `scripts/ingest.py` (passes 0–4, чанкование окон, манифесты), `scripts/universe_snapshot.py`, `scripts/data_quality.py`, модули `src/nn_robot/data/{ingest,universe,quality}.py`. Первый live-run `RUN-20261128-211210-3fe426b`: 886 контрактов / 6 tradable (IMOEXF, CNYRUBF, USDRUBF, SiZ6, SRZ6, GZZ6), Q7=886, data_quality `_status=FAIL` — только 2 Q1-артефакта (GZM2/SiM2) в неторгуемых (ADR-0009). Verification [VER-20261128-003](verification/VER-20261128-003-cycle2-ingest.md) — **6 PASS** (ретраи U1–U5), freeze `b9df91e`, merged в main. **G1 ПОДПИСАН** (письмо [gate-g1-RUN-20261128-211210-3fe426b.md](../reports/gate-g1-RUN-20261128-211210-3fe426b.md), кавеаты — ADR-0009). Тесты: **195 passed**.
- [ ] **Фаза 2, шаг 5 (labels/weights/split) — реализация готова на `wip/phase2-labeling`, ждёт verification 3×2:**
  - [x] Спека [labeling.md](architecture/labeling.md) + `configs/labels.yaml` (k_sl=2.0, k_tp=3.4, H=3, ATR 14 Wilder daily PIT, split 0.70/0.15/0.15 purge horizon embargo 5).
  - [x] `src/nn_robot/data/labels.py` (triple-barrier + meta-target, SL-first, гэп-филлы, вертикаль H по торговым дням), `weights.py` (average uniqueness O(N log N), time-decay, class weights), `split.py` (chrono 70/15/15, purge/embargo, WFCV) + тесты `test_{labels,no_lookahead,weights,split}.py`. Полный pytest **260 passed exit 0**.
  - [x] CLI `scripts/label.py` (лейк → `data/processed/labels/<run>/<side>/`, manifest+SHA256, отчёт `reports/labels-<run>-<side>.json`); детерминизм байт-в-байт (SiZ6 sha `88942bff`).
  - [x] Прогон на лейке: tradable-6 long **2 575 146 меток**; y-rate 1.4%, timeout 91.6% (несбаланс от стартовых k/H — тюнинг на validation). Smoke-интеграция — все инварианты §7 PASS, сплит ровно 70/15/15, purge/embargo −59 030 (отчёт [labels-...-smoke.json](../reports/labels-RUN-20261128-211210-3fe426b-long-smoke.json)).
  - [ ] Verification [VER-20261130-004](verification/VER-20261130-004-labeling.md) 3×2 → merge в main → шаг 6 (cost model).
  - [x] **VER-20261130-004 ЗАКРЫТ 6/6 PASS** (A1–A6 + CLI-повтор R1/R2); фиксы MED1/MED2 `88da3c7`; эталонный набор меток заморожен `RUN-20261128-211210-3fe426b/long` (2 575 146); **merged в main**. Шаг 5 завершён → **следующий шаг 6: cost model**.
- [x] **Фаза 2, шаг 6 (cost/slippage model) — завершён, merged в main:**
  - [x] Спека [cost-model.md](architecture/cost-model.md) + **ADR-0010** (консервативная агрегация брокер+сбор+слиппедж; без двойного учёта — fill меток уже содержит слиппедж).
  - [x] `src/nn_robot/backtest/{costs,sizing}.py` (CostsConfig/CostBreakdown/CostModel: тиры 0.040/0.030/0.025% + доп.список 0.080%, BUYSELLFEE, слиппедж 2/10/0 bps, stress ×2, c_R-фильтр ≤0.10; sizing: риск 0.4%, equity_min, contracts floor+reason, go_check util 35%/буфер 2.5×) + `tests/test_{costs,sizing}.py`. Полный pytest **314 passed exit 0**.
  - [x] Golden Si: круг 73.64 ₽, c_R_cash 0.178/0.089/0.059/0.044/0.030 (план §2.3), c_R full со слиппеджем → SL≥3% проходит фильтр.
  - [x] [VER-20261130-005](verification/VER-20261130-005-cost-model.md) **ЗАКРЫТ 6/6 PASS** (A1–A6 + пересдачи R1–R4); фиксы MED1 `5974ac9` (max_cost_r из risk.yaml + tier_pct fail-fast), MED2 `4724308` (guards входов — garbage не проходит c_R-фильтр); **merged в main**. Шаг 6 завершён → **следующий шаг 7: event-driven backtest**.
- [x] **Фаза 2, шаг 7 (event-driven backtest) — завершён, merged в main:**
  - [x] Спека [backtest-engine.md](architecture/backtest-engine.md) + **ADR-0011** (метки = ground-truth fills, движок добавляет только cash; `net_R = r_multiple − c_R_cash`); `configs/{backtest,contracts}.yaml`.
  - [x] `src/nn_robot/backtest/{engine,broker_sim,fills,metrics,stress,reports,baselines}.py` (v0.2.0, чистые функции): event loop по t0, портфельные лимиты (≤3 поз., ≤1 на контракт/кластер, purge), метрики (hit/Wilson/PF/expectancy/segments/max monthly DD), cost-stress ×1.5/×2, отчёты по §8 (seed/trade-book/versions/sha.labels/ISO-timestamps), бейзлайны always_long/momentum/random(5 сидов).
  - [x] Тесты `test_{engine,fills,metrics,stress,reports,baselines}.py`; полный pytest **393 passed exit 0**; golden Si §9 совпадает (cash 73.64, c_R_cash 0.089233566, PF_net 1.3668).
  - [x] Реальный прогон на эталоне: always_long **468 сделок** (hit 1.28%, PF_net 0.962, exp_R −0.0148, DD −1.72%), momentum 280 (PF 1.116), random 99–128 (PF 0.650–1.080); отчёты `reports/backtest/RUN-20261128-211210-3fe426b/long/`.
  - [x] [VER-20261130-006](verification/VER-20261130-006-backtest-engine.md) **ЗАКРЫТ 6/6 PASS** (W1: A1/A2 FAIL→MED `213e71c`→A1-R/A2-R PASS; W2: A3 утечки PASS, A4 статистика PASS; W3: A5 red-team PASS, A6 приёмка PASS); LOW-5 A5 → трекер шага 8 (ГО по книге, gap-поля в trade-book, side-фильтр, 4× cash-комбо, max_concurrent). Шаг 7 завершён → **следующий шаг 8: baseline-модели + feature-сборка датасета**.
- [x] **Фаза 2, шаг 8 (feature/dataset + baseline-модели) — реализован на `wip/phase2-baselines`, NO_GO:**
  - [x] Спека [features.md](architecture/features.md) + `configs/features.yaml` + ADR-0012 (обучение на полной популяции, test не трогаем).
  - [x] `src/nn_robot/data/{features,dataset}.py` (PIT-признаки §3, liquidity-гейт, split/purge/embargo, au/cls_w, manifest c `segment_stats`), `src/nn_robot/models/baselines.py` (logit + XGB-GPU, purged WFCV, isotonic/Platt, порог **на daily-канале**), CLI `scripts/{features,train_baseline,backtest_model}.py`; pytest **447 passed exit 0**.
  - [x] Датасет F1/v1: 2 575 146 → 2 495 422 (drop 3.10%), parquet SHA256 детерминирован; события: train 31 570 / val 3 430 / **test 0** (y=1).
  - [x] Обучение: logit 37 с, XGB-GPU 40 с; оба `status=NO_GO` (precision 1.6%/1.8% на 584 daily-val кандидатах, 4 позитива; WFCV PR-AUC 0.0084/0.0869).
  - [x] Интеграция с движком шага 7: `model_probability_mask` + `scripts/backtest_model.py`, test исключён (`test_touched=false`, 449 строк); val: logit 14 сделок/0 побед/PF 0.135, xgb 16/0/0.868; train+val 77/50 сделок.
  - [x] Отчёты `reports/backtest-model/RUN-.../long/{logit,xgb}.json|.md`, сравнение `reports/baselines-RUN-...-long.md`; model cards MDL-20261130-001/002; EXP-20261130-001 (failed/NO_GO).
  - [ ] **Блокер (ADR-0013, предложено):** test без событий (k_tp=3.4/H=3, ATR вырос → TP 7.1% за 3 дня), test=2.8 мес из-за row-count сплита → G7 «≥100 сделок» недостижим. Решение: rolling front-контракты 2019–2026 + time-based сплит (отдельный ADR) + пересмотр k_tp/H только на train/val.
  - [ ] Verification [VER-20261130-007](verification/VER-20261130-007-step8-baselines.md) 3×2 — PENDING; merge в main только после 6 PASS.
- [x] **Фаза 2 (V2), T1 (front-календарь + покрытие 1m) — реализован на `wip/phase2-v2` (первые прогоны сделаны):**
  - [x] Спека [front-universe.md](architecture/front-universe.md) + `configs/universe_v2.yaml` (16 семейств, реальные secid-префиксы).
  - [x] `src/nn_robot/data/front_v2.py` (roll max-OI/fallback volume, неделя экспирации, `days_to_expiry`, `is_gap`, coverage 1m) + `scripts/build_front_universe.py` + `tests/test_front_v2.py` (10 passed); полный pytest **457 passed**.
  - [x] Прогон на v1-лейке `RUN-20261130-201034-60f3316`: **13 152 front-строки, 7 семейств** (Si/RI/BR/GD/SR/GZ/CR), 274 контракта, 35 gap-дней; **покрытие 1m 151/320 (47%) ≥0.95** — половина front-контрактов без 1m.
  - [x] **T1 на полном лейке `RUN-20261201-062645-b199927`:** daily = v1 + v2 (later-wins) → **28 843 front-строки / 16 семейств / 523 контракта / 80 gap-дней (0.28%)**, coverage pairs **624/624** (100% с ≥1 1m-днём), диапазон 2019-01-10…2026-11-30, config_hash `42dd7f1a…`.
- [x] **Фаза 2 (V2), T2 (ISS-ингест для front-universe) — реальный прогон + QA завершены на `wip/phase2-v2`:**
  - [x] `src/nn_robot/data/ingest_v2.py` (6 стейджей: resolve/daily/specs/front/candles/qa) + `scripts/ingest_front.py` + `configs/ingest_v2.yaml` + `tests/test_ingest_v2.py`.
  - [x] Прогон `RUN-20261130-214437-b199927`: resolve **1404** кандидата, daily **768** контрактов (9 семейств вне v1), candles **523/523** (7 488 чанков, 0 ошибок), specs 63/759 `metadata_not_served` (исторические не в listing, expiry из daily).
  - [x] **QA PASS с задокументированными исключениями:** crosscheck ISS↔T-Invest **5/5 ok** (max diff 0.00%, n_common 2 964–6 052 мин; фикс декода Quotation `{units,nano}`); duplicate_begin **0** (фикс чтения canonical `1m.parquet`); ohlc_violations **4** (дефектная минута ISS 2022-04-27 10:27 у GZM2/SFM2/SRU2/SiM2 — не пайплайн); coverage 1m <0.95 — **28 пар** (MA-семья near-illiquid → liquidity-гейт; H2-2022 = halt торгов 2022-02-28…03-23 — рыночный факт; PTU2 — тонкая ликвидность).
  - [x] Детерминизм подтверждён; полный pytest **506 passed exit 0** (с регрессионными тестами на оба QA-фикса и object-day concat).
  - [x] **T3 завершён (ADR-0015):** cost-aware sweep `sweep-ext-20261201-2` (12 комбо; `c_R≤0.10`, cost_ok≥0.70, rate 9–15%, b_net≥1.9, H≤7) → **ровно 1 eligible: k_sl=1.5, k_tp=3.0, H=7** (rate 10.25%, b_net 1.937, EV +0.0103R, cost_ok 72.3%). Frozen labels `RUN-20261201-112000-b4cbe99`: 523 контракта, **23 890 меток, y_rate 10.9%, timeout 53.4%**; train 15 799/1 800, val 3 827/403, **test 3 898/362** (2025-10-03…2026-11-11). 1.25 отклонён (`c_R>0.10`, EV<0), H8 — capacity. Следующий шаг — E1 GBDT.
  - [x] **VER-20261201-008 (T1–T3) ЗАКРЫТ 6/6 PASS, merged в main:** A1 репро с нуля (T1 parquet байт-идентичен, **519/519** labels sha256 == manifest, sweep best 1.5/3.0/H7); A2 code-review (6 LOW, `_attach_costs`⇄`CostModel.breakdown` 1-в-1); A3 утечки (0 пересечений сплита, 0 необъяснимых roll, 0 меток на NaN-бар); A4 статистика (сплит 1400/299/299 дней, мощность test 113–141 сделок ≥100; MED: +0.0103R в пределах шума — z=1.22); A5 red-team (2 MED); A6 приёмка. Правки: `split_summary` в run.json frozen (split-сводка **rows 15 799/3 827/3 898, y 1 800/403/362**, границы 2024-07-26/2025-09-26, purge=H7, embargo=5; parquet байт-идентичны — 0 sha mismatch); pytest **508 passed exit 0**.
  - [x] **E1 — F2/v1 feature store реализован на `wip/phase2-v2` (к VER):** `src/nn_robot/data/{features_v2,dataset_v2}.py` (PIT G1/G2/G3, Wilder-ATR-14 QC vs atr_pct, DaySplit masks purge=7/embargo=5, au/cls_w, liquidity-гейт 30), `scripts/features_v2.py`, `tests/test_features_v2.py` (21); полный pytest **529 passed exit 0**. Прогон **`RUN-20261201-154118`** → `data/processed/features_v2/F2/v1`: population 23 890/519, split-assert PASS (**rows 15 799/3 827/3 898, y 1 800/403/362**), gate 23 128/23 890 (3.19%), 515 parquet, manifest/run.json (config `e4e460cf…`, git `a1b4fe5`, seed=None), отчёт `reports/features-F2-v1.json`.
  - [x] **E1 — аудит данных против спеки (E1-B) PASS → Прил. A features-v2.md:** спека выполнима, блокеров нет. Фактура: 0 меток без бара `< day`, ATR-QC **23 890/23 890 ≡ atr_pct** (очистка daily идентична лейблеру), contract_id==front secid **0/23 890**, сплит совпал точно (15 799/3 827/3 898, excluded 366); гейт: **403 insufficient_daily_days** (train 334/val 62/**test 0**) vs raw-подсчёт аудита 234 — разница в семантике очистки (NaN-OHLC placeholder дропаются тождественно лейблеру), предмет волны A1; G3-серии полные (frac 1.0); 670 меток (2.8%) были бы `intraday_na` под 1m-гейтом — только G4 (off в v1); 517 пустых daily-parquet пропускаются, 80 NaN-secid front-строк вне label-диапазона дропаются.
  - [x] **E1 — verification 3×2 [VER-20261201-009](verification/VER-20261201-009-F2-feature-store.md) ЗАКРЫТ 6/6 PASS (merge в main):** A1 байт-репро (515/515 sha, split/gate/ATR-QC точно, 234-vs-403 — семантика очистки), A2 code-review (4 LOW/INFO, pytest 529), A3 утечки (10/10: 0 PIT-нарушений, G3 23 128/23 128, survivorship 0/23 890, 1m не читается), A4 статистика (доли 14.96/14.96 ≤15%, мощность test [134,182] ≥100; **MED1** контракт фич 40+cluster+4 `*_na` / **MED2** ECE по сегментам → в ADR-0016+спека §7), A5 red-team (12 сценариев, 0 утечек/inf; 4 MED-1..4 → трекер F2 §4), A6 приёмка (10/10, команда воспроизведения в §6). Код/данные не менялись (байт-идентичны); правки — только docs. **`train_gbdt` постановка готова (MED-вводные в §4).**
- [x] **E1 — `train_gbdt` реализован + GPU-прогон → честный NO_GO на `wip/phase2-v2`:** [EXP-20261201-002](experiments/EXP-20261201-002-E1-GBDT.md), [MDL-20261201-003](models/MDL-20261201-003-GBDT-E1.md), [MDL-20261201-004](models/MDL-20261201-004-Logit-E1.md).
  - [x] `src/nn_robot/models/gbdt_v2.py` (контракт фич ровно 40+cluster+4 `*_na` A4-MED1; пересчёт au/cls_w на отгейтченном train MED-3; purged WFCV по дням train, folds=6, purge=7/embargo=5, **min_train_fraction=0.30** MED-4; ES через конструктор xgboost, dual-fit determinism; порог — ранжирование по калиброванной P на val, **cost-фильтр после порога** MED-2, `max_selectivity=0.0372` MED-3; **EV = p·E[r|1]−(1−p)|E[r|0]|−c_median** MED-1, E[r|·] из r_multiple; ECE по сегментам; бейзлайны always_long/random(5)) + `scripts/train_gbdt.py` (CLI, артефакты models_v2 + reports) + `tests/test_gbdt_v2.py` (22); **pytest 550 passed exit 0** (529+21; прогон `test_train_gbdt_xgb_end_to_end` на CUDA — determinism True).
  - [x] **Прогоны:** xgb `RUN-20261201-195105-e1xgb` (7.4 с, determinism verified=True), logit `RUN-20261201-194802-e1logit` (0.8 с) → **оба status=NO_GO** (precision_below_min_precision): val precision xgb 0.1003 vs base 0.1065 vs random 0.1047±0.0014 → **модель неотличима от случайного входа**; WFCV PR-AUC xgb 0.1164±0.0405 / logit 0.1214±0.0366 (lift ~1.1×); EV −0.0245R / −0.0235R; ECE val 0.0060 (калибровка ок.); cost_ok base 0.7679 (MED6 консистентно); **test не сожжён** (порога нет → power-check записан, не для принятия).
  - [x] **Verification 3×2 [VER-20261201-010](verification/VER-20261201-010-E1-GBDT-NO-GO.md) ЗАКРЫТ 6/6 PASS (merge в main):** A1 байт-репро (повторный прогон → fit_result байт-сравним, model/preprocessor/calibrator sha идентичны эталону, 12/12 утверждений), A2 code-review (контракт 45, WFCV/ES/калибровка чисты; MED: max_selectivity 0.0372→0.0250, n_folds 4/6), A3 утечки 10/10 (PIT: бар D+1 строку D не меняет, OOF 100% train, 0 val/test в фолдах/ES), A4 статистика 8/8 (SEM 0.0202≠std, z=0.49, EV<0 воспроизведён, null z=0.59), A5 red-team 10/10 (стресс усиливает NO_GO; M2: cost_ok top-140 0.93 — спека H3 поправлена), A6 приёмка 10/10 (merge NO_GO допустим). Некритичные правки — только docs; код/данные не менялись. **Итог: merge в main; E1 GBDT — честный NO_GO, baseline заморожен; E2 не запускать до сигнального feature set.**
- [x] **Фаза 2 (V2), D1 — edge-first диагноз + 10 новых направлений (записка, 2026-12-02, `wip/phase2-edge-direction`):** [NOTE-20261202](research/NOTE-20261202-edge-first.md) + **ADR-0017 (предложено)** + `scripts/edge_screen.py` (research-экран: плотная цель `r_multiple`, within-day IC, purged WFCV, permutation-null, EV@10 сделок/мес; test не читается).
  - **Экран (разведочный, train 15 465 → val 3 765):** target `r_multiple` → val pooled IC **+0.0747** (perm p=0.005), **within-day +0.0229**, EV_net@2.5 % **+0.225R**; но purged WFCV внутри train **IC −0.018 ± 0.034** (фолды +0.002/−0.040/−0.059/+0.026), within-day −0.038; по годам 2024 +0.323 vs 2025 +0.083; по кластерам commodities +0.482 / stocks −0.119; naive `−ret_5` +0.180 не хуже GBDT → **сигнала нет** (target `y`: WFCV IC +0.008 ± 0.025, разброс wdIC 0.28). Регрессор против `y`: rank IC **+0.0011**.
  - **Экономика (frozen-метки, `--econ`):** `E[r|1]=+2.0`, `E[r|0]=−0.1984` (таймаут **+0.339R**, 53.4 %, SL-first −1.004R), `c_R=0.0624`, `sd_R=1.033`, base 0.1091, break-even **p=0.1186**. `EV(p)=2.1984p−0.2608`: p=0.20 → +0.179R → **+2.2 %/квартал** (SR≈1.9); p=0.25 → +0.289R → +3.5 %/квартал; **9 %/квартал ⇒ p=0.456 (4.18× lift, SR≈7.9)**; **70 % ⇒ +15.3 %/квартал (SR≈13.6)**. DD −3 % не связывает (P(месяц<−3 %)≤0.2 % при EV≥0.2R) — связывает edge.
  - **Вывод:** остановка вызвана не моделями, а (a) отсутствием информации в текущих 53 фичах, (b) несовместимостью гейта 0.70 с целью 9 %. Предложены: edge-гейт D1 (ADR-0017), денежная цель по умолчанию, приёмка v2 (вариант A: `EV≥+0.10R`@≤10/мес, PF≥1.25, DD≥−3 %, n≥100) и 10 направлений (P0: carry/term structure из существующего v1-лейка, короткая сторона, экран; P1: кросс-секция, ре-ингест daily без потерь, календарь, микроструктура forward). **Проверено 2026-12-02:** `/iss/analytics/futoi/*` → 404 (позиции недоступны); `SWAPRATE` пуст (0.0/None) — carry считать из front-vs-next; v1-daily-лейк содержит всю кривую (`SiH0…SiH9`, 361 контракт), v2 — только front.
  - **Тесты:** `tests/test_edge_screen.py` (4: контракт фич, within-day IC, EV-фронт, экономика на синтетике) → полный pytest **569 passed exit 0**.
  - **Проверка возражения «комиссия + слиппедж съедят прибыль» (NOTE §2.1, ADR-0017 D6):** через проверенный `CostModel` (ADR-0010) на 23 890 метках. На 250 тыс. ₽ и риске 1 000 ₽ торгуемы **8 из 16** семейств (AF, CR, GZ, MMI, NA, SF, SR, SV; 6 534 решения = 27.4 %); Si (411 тыс. ₽, c_R 0.103, 46 % дней), GD (784 тыс., 0.131, 23 %), SF (0.142, 19 %) — отсекаются. Медиана издержек на торгуемом наборе **31.3 ₽ = 3.1 % риска** (c_R 0.0669) → 30 сделок/квартал = **0.38 % счёта** + платформа **0.47 %** = ~0.85 %/квартал; издержки = 4 % от gross для цели 9 %, 11 % для 3 %, 16 % для 2 %. 40 сделок/мес = **6.1 % счёта/квартал** (вся вселенная) → **вариант B (частота) отозван**. Стоп ×2 → c_R 0.0335, ×4 → 0.0167 (`c_R ∝ 1/стоп`): широкий стоп/H=20–30 — условие cost-viability, а не опция.


- [x] **Фаза 2 (V2), G4/intraday F2/v1b (повтор E1) — verification ЗАКРЫТ 6/6 PASS + merged в main (эксперимент завершён):**
  - [x] Спека [f2-v1b-intraday.md](architecture/f2-v1b-intraday.md) + `configs/features_v2_v1b.yaml` (F2/v1b, `include_intraday=true`, `min_intraday_minutes=30`).
  - [x] Разведка 1m-лейка: 523 каноник. / ~28.9М строк; сессия 06:00–20:49 UTC; **PIT `begin < 16:05 UTC`**; coverage 624 пар / 28 <0.95 / 670 меток; `decision_ts`=16:05 у всех 23 890 строк.
  - [x] `features_v2.py`: G4-константы (7 колонок) + `FEATURES_V2B_SCHEMA` + селекторы (v1 байт-идентичен при `include_intraday=false` — **515/515 parquet совпали**), `build_intraday_features` (чистая, PIT, count сохраняется при гейт/тонком, OPEN==0 guard), MED-4 `gap_d0` winsor ±0.10; `dataset_v2.py` `DATASET_V2_SCHEMA_V2B`; `scripts/features_v2.py` `_load_intraday` (later-roots-win, MED B), coverage-гейт пер-пар; `gbdt_v2.py` контракт 53/45, M4 assert, M3 (0 drop), `require_used_folds`; `configs/train_gbdt_v1b.yaml` (max_selectivity 0.0250, folds 7, min_train_fraction 0.10). pytest **565 passed**.
  - [x] Сборка **`F2/v1b RUN-20261202-010510-bcdeb8c`**: population 23 890→23 128 (gate 3.19 %, G4 не дропает строки), split-assert PASS 15 799/3 827/3 898 (y 1800/403/362), 515 parquet, manifest `93ba57979e99…`; G4-missingness train 3.05 %/val 3.03 %/test 5.72 %.
  - [x] **Байт-сверка с золотым аудитом B: 9/11 сэмплов в сторе = независимому расчёту (7 G4 + флаг); MAM2/MAH4 — gate-дни (`insufficient_daily_days`), не G4.**
  - [x] **Повтор E1 на GPU (xgb 10.4 c / logit 0.99 c) → честный NO_GO:** WFCV PR-AUC **0.1344±0.0380 / 0.1435±0.0336** (v1 0.1164/0.1214), val precision 0.1003 ≈ base 0.1065 ≈ random 0.1047±0.0014, EV −0.0245R < 0, ECE val 0.0151/0.0047, cost_ok 0.7679, determinism verified=True, WFCV 7/7 used. test — только power-check (3 315, prec 0.0941, LB 0.0846), **не сожжён**.
  - [x] Документы: EXP-20261201-003, MDL-20261201-005/006; отчёты `reports/features-F2-v1b.json`, `reports/train_gbdt-RUN-20261202-010510-bcdeb8c-{xgb,logit}.json|md`; репрo-команды в EXP §7.
  - [x] **Verification 3×2 [VER-20261201-011](verification/VER-20261201-011-G4-v1b-E1.md) ЗАКРЫТ 6/6 PASS (merge в main):** A1 байт-репро с нуля (v1 и v1b **515/515**, fit_result/артефакты xgb+logit байт-идентичны эталону, 12/12 утверждений, pytest 565); A2 code-review 9 п. PASS (2 LOW: нет unit-теста raise require_used_folds, нет теста all-NaN `_drop_all_bad`); A3 утечки PASS + **MED-2 coverage-гейт (secid,year) full-year → lookahead** (162 lookahead-inflated train-строки: PTU2 144 + RIM2 18; **0 в val/test** → приёмка не затронута); A4 статистика PASS + MED-1 (null-перм GPU: within-day p≈0.02 → **PR-AUC значимо > shuffle-null — слабый, но реальный ранжирующий сигнал**; lift vs v1 незначим z=0.73; precision/EV без изменений → NO_GO честен) + LOW-2/3; A5 red-team 8/8 сценариев («NO_GO не разбит»; 2 MED: слиппедж семейно-константный, XGB-calibrated 4 ур. на val; 1 LOW минута-дефект) + A6 приёмка 10/10 (блокеров 0). Правки — только docs (word-fix MED-1, медиумы в трекер); код/данные/метрики не менялись. **Вывод по v1b: G4 даёт слабый, но статистически реальный ранжирующий сигнал (PR-AUC значимо > shuffle-null, p≈0.02), однако lift vs v1 незначим (z=0.73) и precision/EV без изменений → 0.70-hit селекция не достижима; E2 TCN НЕ форсировать до нового сигнального feature set. Трекер v1b: MED-2 coverage-гейт as-of-D (A3), MED-A5 (slippage ликвидно-зависимый, XGB-калибровка), MED6/MED8 — в будущие итерации.**


## §4. Открытые вопросы / блокеры и MED/LOW-трекеры прошлых циклов

> Источник: `docs/STATE.md:982-1099` (git `4f86c04`).

## 4. Открытые вопросы / блокеры

### Текущие блокеры research (Phase 2–4)

0. **Информационный блокер (главный, 2026-12-02):** текущий набор фич (F2/v1 и v1b,
   53 фичи: G1 daily + G2 контракт/фронт + G3 cross-asset + G4 1m) **не содержит
   устойчивого сигнала** — 3 независимых протокола (EXP-20261201-002/003 +
   разведочный экран плотной цели NOTE-20261202 §1.3: purged WFCV IC −0.018 ± 0.034,
   within-day −0.038) дают одинаковый вывод. Плюс **несовместимость приёмки с целью**:
   `hit ≥ 0.70` ⇒ +15.3 %/квартал (SR ≈ 13.6), `9 %/квартал` ⇒ `p ≈ 0.456`
   (4.18× lift, SR ≈ 7.9); связывающее ограничение — edge, не DD. Направление
   следующего шага зафиксировано в [NOTE-20261202](research/NOTE-20261202-edge-first.md)
   (P0: carry/term structure из существующего v1-лейка, короткая сторона, edge-screen;
   P1: кросс-секция, ре-ингест daily без потерь, календарь, микроструктура forward).
   **Требуется решение владельца по ADR-0017 (предложено): edge-гейт + приёмка v2.**
   До решения: E2/E3 не запускать, test не читать, риск/частоту не менять.
   **Обновление 2026-12-03 (P9-закрытие, `VER-20261203-003` 6/6 PASS):** блокер
   подтверждён на полном F3 (135 фич, D1–D4 + ансамбль) — ни один кандидат не выходит
   из шума, стоп-рул: test не запускается (см. P9-запись и
   [NOTE-20261203-P9](research/NOTE-20261203-P9-NO-GO.md)). Найден слабый положительный
   сигнал (red team A5): дневной top-1%/день prec 0.19 vs perm-null 0.105±0.018 — но
   **протокольный потолок forced-k = 0.333** делает гейт 0.70 недостижимым без
   no-trade/порогового протокола; MED-1 (EV судьи `c_R` → `c_R_cash`) — в трекер.
   Следующий цикл — по NOTE-P9 §6.
   **Разрешение 2026-12-03 (измерено, не предположено):** блокер разложен на три
   причины с числами — (1) протокол `forced-k` (потолок 0.333; частота считалась по
   доле строк: `k=96` на val = 6.7 сделки/мес), (2) **геометрия метки** (frozen
   1.5/3.0/H7 → база 0.109, timeout 0.534, требуемый lift 6.31x), (3) исчерпанная
   информация (устойчивый lift 1.34x, хвост 1.81x). Приняты
   [ADR-0020](decisions/ADR-0020-label-geometry-refreeze.md) (геометрия 1.0/1.65/H30:
   база **0.379**, lift **1.85x**, `EV@0.70 = +0.806R` → 9.7 %/квартал),
   [ADR-0017 amend](decisions/ADR-0017-edge-screen-gate-and-kpi-tiers.md) (судья
   threshold, `c_R_cash`, lift-единицы), [ADR-0021](decisions/ADR-0021-short-side-and-cross-section.md)
   (short+кросс-секция), [ADR-0022](decisions/ADR-0022-forward-microstructure-collection.md)
   (forward-сбор), [ADR-0019](decisions/ADR-0019-liquidity-filter-nonstationarity.md)
   (вариант 3); план — [PLAN-20261203-goal-recovery](research/PLAN-20261203-goal-recovery.md),
   проверка — [VER-20261203-004](verification/VER-20261203-004-geometry-refreeze.md)
   (PENDING 3×2). **Цель не менялась.**

1. **Бэктест-пайплайн:** triple-barrier + meta-label + weights + split, cost/slippage model и event-driven backtest **закрыты** (VER-20261130-004/005/006 — 6/6 PASS каждая, merged, эталон 2 575 146 меток, `backtest/{costs,sizing,engine,broker_sim,fills,metrics,stress,reports,baselines}` в репо); **шаг 8 (features/dataset + baseline-модели) реализован, NO_GO** — см. §2 и ADR-0013.
2. **Модели:** logit и XGB-GPU на **F2/v1 (E1)** — оба NO_GO (precision ≈ base/random, PR-AUC 0.116/0.121, EV<0; MDL-20261201-003/004). **Повтор E1 на F2/v1b (G4 intraday, MDL-20261201-005/006) — тоже NO_GO** (WFCV PR-AUC 0.1344±0.0380 / 0.1435±0.0336 — **слабый, но статистически реальный ранжирующий сигнал**: значимо > shuffle-null p≈0.02, однако lift vs v1 незначим z=0.73 и val precision 0.1003 ≈ base 0.1065 ≈ random 0.1047±0.0014 → операционной точности нет; EV −0.0245R; determinism verified=True; EXP-20261201-003). **Вывод: daily+1m-агрегаты до 16:05 (F2/v1 и v1b) не дают 0.70-селекцию при sel≤2.5% — GBDT/logit без операционного сигнала.** E2 TCN/E3 Transformer **не запускать до нового сигнального feature set** (не форсировать). Трекер v1b: MED-2 coverage-гейт as-of-D (A3), MED6/MED8 — в будущие итерации.
3. **Диагноз v1 (ADR-0013) → решение V2 (ADR-0014):** test без событий и row-count сплит были следствием снимка tradable-6 и минутных меток. V2: rolling front 2019–2026 (16 инструментов), одно решение в день, time-based split, sweep барьеров на train/val. Это **рабочий путь к G7**, а не блокер. **T1/T2/T3 закрыты** (front 28 843/16 семейств, ISS QA PASS с документированными исключениями, frozen labels 1.5/3.0/H7; VER-20261201-008 **6/6 PASS, merged в main**; см. §2). **E1 (GBDT) — честный NO_GO; повтор E1 на G4/v1b — тоже NO_GO** (EXP-20261201-003): диагноз по признакам, а не по данным — **daily+1m-агрегаты не дают сигнала для 0.70-селекции при ≤10 сделок/мес. Далее: не форсировать E2; кандидаты нового feature set — label-барьеры/горизонт (через ADR), классификатор-вторично (meta-labeling), микроструктура; MED8/MED6 — в будущие итерации.**
4. **Данные:** MOEX ISS отдаёт `value=0` для 1m-фьючерсов → `vwap_dev_d0` полностью NaN (logit отбрасывает, XGB игнорирует), `vwap_dev_na` константа; исправление — новый feature set v2/другой источник.
5. **Комиссии:** подтвердить, включены ли биржевые сборы в брокерскую комиссию (сбор за контракт 3,81 ₽ зафиксирован, но агрегация с комиссией брокера не проверена).
6. **Налоги:** НДФЛ с финансового результата; включить в net-цель после консультации.
7. **LOW/данные:** liquidity-гейт шага 8 реализован (drop 3.10%, `insufficient_bars_day_decision`=21 201); разреженная 1m-история дальних контрактов остаётся частью selection-bias блокера (ADR-0013): бэктест 2022–2026 опирается на вечные контракты, а SiZ6/SRZ6/GZZ6 почти не имеют истории до рампы.

### Открытые LOW шага 7 — бэктест (трекер после VER-20261130-006, не блокируют)

- **ГО считается по одной позиции, не по сумме книги** (engine.py:274-295, sizing.go_check): при текущем конфиге макс. портфельный ГО≈8%<35% — безопасно, но при росте ГО-контрактов проверять портфель (шаг 8/live).
- **gap_sl/barrier/is_timeout нет в trade-book отчёта** (reports.py): 1 исполненная gap-сделка (r≈−1.02) в отчёте невидима.
- **always_long без side-фильтра** (baselines.py:128; engine.py:403) — корректно только для long-паркетов; для смешанных side нужен фильтр.
- **max_concurrent не срабатывает никогда** (real count=0): 3 кластера + one_per_cluster структурно дают ≤3 позиции.
- **cash_multiplier(engine)×cost_sensitivity(stress)=4×** достижимо программно; через CLI/YAML недостижимо (`from_yaml` не читает cash_multiplier, pinned=1.0) — добавить assert в cost_sensitivity при необходимости.

### Медиум V2 T1–T3 (трекер E1, найдены A5 red-team, не блокируют merge)

- **MED6 cost_ok под стрессом:** gate cost_ok≥0.70 (ADR-0015) держит base case 0.72307, но при slippage×1.2 / fee×1.1 → **0.665 < 0.70** — выбранное комбо 1.5/3.0/H7 в заявленных stress-допусках перестаёт быть eligible (25.7% строк c_R>0.10: GD/SF/Si/EU/NA). До E1: пересчитать/задокументировать чувствительность порога или зафиксировать его как stress-sensitive (не закрыт в движке — stress ×1.5/×2 уже есть).
- **MED8 корреляция/селективность:** ~251 решений/мес и ~28 TP/мес без фильтра; крос-корреляция TP: CR-Si 0.73, EU-Si 0.70, CR-EU 0.67, NA-SF 0.51; ≥3 TP/день — 397 дней (20%). Для лимита ≤10 сделок/мес нужна селективность ≤4%; лимиты 3 позиции + 1/кластер гасят FX-тройку. Учесть на E1 (порог/отбор, correlation-cluster в модели).
- **1m-coverage-гейт в F2:** coverage_1m ≥0.95 у 596/624 пар; 28 исключений (MMI 0.34–0.82 почти теряют 1m-признаки — 595 меток MMI, halt-пары, PTU2). Ликвидность/coverage-гейт для 1m-признаков — явный вход F2.
- **LOW A5:** 465/28 763 битых daily-баров (1.6%, из них 460 all-NaN placeholder-строк в лейке) — метки их не читают; 293 метки (1.2%) имеют окно через no-data-день контракта — соответствует рынку; завести в daily-QA фильтр all-NaN placeholder-строк.

### Медиум E1-F2 (трекер F2, найдены A5 red-team VER-20261201-009, не блокируют merge; учесть в `train_gbdt`)

- **MED-1 асимметрия нормализации:** `features_v2._normalize_daily:187-209` дропает dup TRADEDATE, `labels_v2._normalize_daily:205-218` — нет. В данных 0 dup; guard — ATR-QC fail-fast (features_v2.py:441-471). Унифицировать в E1 (единый `_normalize_daily` для меток/фич — RULES §7 один код).
- **MED-2 OPEN==0 → gap_d0=−1.0 молча** (`features_v2._normalize_daily` не фильтрует OPEN==0): в real-данных 0 строк (совпадает с CLOSE==0, дропается), но synthetic-фид сломал бы — добавить PIT-дроп/assert.
- **MED-3 au/cls_w считаются на train ДО гейта** (15 799) vs обучение на 15 465 (дроп 334, ~2.1% смещение нормировки) — в `train_gbdt` пересчитать au/cls_w на отгейтченном train (или задокументировать масштаб).
- **MED-4 выбросы gap_d0:** 17 строк >|10%|, макс 21.9% (RIM2 2022-03-24 — реальный halt-reopen); без винзоризации — GBDT-устойчивость, мониторинг на E1 (feature cliffs).
- (A4, закрыты в VE) **MED контракт фич/калибровка** перенесены в ADR-0016/спека §7: подавать ровно FEATURE_V2_NAMES(40)+cluster+4 `*_na` (не 55 — протечка таргета); ECE по сегментам (y_rate 11.4→10.5→9.3%, χ² p=0.0006), EV по фактическому test-rate.

### Медиум v1b (трекер VER-20261201-011, найдены A3/A4/A5, не блокируют merge; учесть в следующем feature set)

- **MED-2 (A3) coverage-гейт (secid,year) — full-year → lookahead:** гейт считается по покрытию 1m за весь календарный год, включая дни после D — 162 lookahead-inflated строки (full-PASS/as-of-FAIL), все train (PTU2 144 + RIM2 18), **0 в val/test** → метрики приёмки не затронуты, NO_GO честный. **Фикс: гейт as-of-D (trailing/MTD) либо задокументировать lookahead** — для будущего feature set.
- **MED (A5) слиппедж семейно-константный, не ликвидно-зависимый:** «тонкие» строки (intraday_na, halt-дни) имеют c_R 0.039 < 0.071 у обычных → модель недооценивает издержки на тонкой ликвидности. Модель ликвидно-зависимого slippage — в будущие итерации cost-model.
- **MED (A5) XGB-calibrated probs — 4 уникальных значения на val (logit 22):** селекция тонкого хвоста для XGB невыразима (дискретизация). Рассмотреть Platt/более гранулярную калибровку или скоринг-преобразование в будущих моделях.
- **LOW (A5) дефектная минута 2022-04-27 10:27 UTC:** 3 train-строки в сторе, эффект +0.034% realized_vol/0% range — отчётно не меняется; фильтр оставить в daily/1m-QA (есть в QA-исключениях).
- **LOW (A4) MED8 day-TP-корреляции зависят от определения/периода:** пересчёт CR-Si 0.44/EU-Si 0.64/CR-EU 0.36/NA-SF 0.44 (vs трекер 0.73/0.70/0.67/0.51) — направление то же, нужен единый протокол расчёта перед использованием в отборе фич.
- **LOW (A2) покрытие тестами:** нет unit-теста ветки raise `require_used_folds`; нет теста all-NaN-ветки `_drop_all_bad`.

### Медиум W0.4 (трекер VER-20261204-002, найдены A5 red-team, не блокируют merge; харденинг при следующем изменении)

- **MED-1 (A5) пустой профиль YAML:** `load_label_geometry_acceptance` принимает профиль с `criteria: []` → любая точка становится `eligible=true` молча. Текущие профили непусты (66/66 сверено). Фикс: валидация «непустой criteria» + тест.
- **MED-2 (A5) `--reconcile` не детектирует удаление точки из A-JSON:** обратная сверка frozen→A отсутствует (total 66→65, mismatch 0, rc=0). Фикс: reverse-check «каждая frozen-точка обязана присутствовать в A + total совпадают» + тест.
- **MED-3 (A5) `eligible_count` по строкам, не по уникальным (k_sl,ratio,h):** дубль eligible-точки между сетками засчитывался бы молча. В текущих данных 6 eligible уникальны (двойного учёта нет — A1/A4/A5 независимо подтвердили 6/66). Фикс: семантика уникальных геометрий или явный отказ от дублей.
- **LOW (A5) YAML без integrity/version:** защита единого источника истины — только git-review. Фикс: поле `schema_version`/проверка суммы при харденинге.

### Медиум VER-20261203-004 (W0-цикл, найдены A3/A5 в 3×2 2026-12-04, не блокируют; учёт в W4/W5 приёмке)

- **MED-A3 (roll для H=30):** `recheck_geometry.py::scan_combo` пере-применяет exclude roll/expiry только для канонического H=7; при пере-счёте H=30 **2 385/15 387 строк (15.5 %)** пересекают смену front в [D..D+30]; base 0.3791→0.3742 (без roll-cross) — Δ0.0035–0.0049 в допуске 0.005, не lookahead, приёмку не колеблет. **Фикс (след. харденинг):** пере-эксклюдять _span_reason для пересчитываемого H.
- **MED-A5-1 (N2 скорость — второй блокер):** реальный W2: запрошено 93 → вошло 27 (71 % срезано кластер-фризом), rate **2.88/мес** (не 10.9 по пулу) → 13.3 мес n≈38 ≪ 100. **Фикс:** `holding`/rate ≥7.5/мес и ≥8 кластеров — обязательный гейт W2-приёмки, не только throughput по пулу.
- **MED-A5-2 (плата в критерии приёмки):** EV@0.70 = +0.809R не вычитает плату 390 ₽/мес (−0.47 %/кв → нетто ≈9.2 %/кв); движковый stress ×2 (slippage-only) → c_R′≈0.109 > 0.10 → cost_ok-пул схлопывается. **Фикс:** плата + stress-пересчёт базы в критерий приёмки W2/W4.
- **MED-A5-3 (кластер-робастный CI):** iid-Wilson LB(0.70,100)=0.6041 хрупок (запас 0.004; n=95 → 0.5961); с корреляциями (CR-Si 0.44–0.73) n_eff≈67 → LB≈0.578 < 0.60. **Фикс:** Wilson с n_eff/block-bootstrap для LB ≥0.60.
- **LOW (A4) pre-reg-доказательство:** отчёты+скрипт+ADR+TRIALS в одном атомарном коммите → git не доказывает «критерии раньше результата» (структура честная, временное доказательство — утверждение). LOW (A4): year-count по n≥50, заявлено n≥400.

### Открытые LOW data-адаптеров (трекер cycle-1, не блокируют)

- `ssl.SSLError` ретраится как Transient (лучше Permanent); bucket capacity==rate → burst до 2×; битый zip остаётся на диске при DataError; absolute data_root допустим конфигом (не активирован); candles не фильтруются [start,end] на клиенте; `pd.to_datetime` без формата warning (ingest.py:615).

### Открытые LOW ingest/universe/quality (трекер cycle-2, не блокируют, VER-20261128-003 6 PASS)

- `quality.py:453` — молчаливый дроп inf-скачков при close=0; `universe_snapshot.py:141` — relative `--reports-dir` → ValueError после записи; ~1246 пустых месячных chunk-parquet после экспирации (вне 487 датасетов, не влияют на суммы); фикстурный `logs/ingest/RUN-20211111-*.jsonl` (~765 КБ от pytest); securities-manifest sha256≠parquet при `_pass0`; `liquidity/`+`crosscheck/` вне дерева §4 + chunk-сосед листа; 0-row/usable-0 Q3/Q6 PASS-нюансы; Q6 float-граница; stale «close>0.1%» в `PROJECT_PLAN.md:332` (актуальный критерий — композит Q6, ADR-0009); 350 исторических regular без LASTTRADEDATE → `days_to_expiry=NaN` by design (не tradable).

### Live-предпосылки (отложены до G7+G8, сейчас НЕ нужны)

- Пополнение до 250 000 ₽ — это **параметр планирования** для universe/sizing, а не требование пополнить счёт сейчас.
- Full-access trade-токен, маржинальная торговля, sandbox-счёт, проверка стоп-заявок 1 контрактом — только после PASS test.
- Текущий read-only токен достаточен для данных; TLS уже решён через CA-bundle.
- Read-only токен был случайно выведен; отозвать/перевыпустить можно позже, это не блокирует research.

### Pending pre-merge verification — PLAN-20261205 target-recovery (W0/W2/W3/I5, `wip/target-recovery`, 2026-12-05/06)

- **VER-20261205-002 — W0** (6 items, §8): `scripts/{goal_distance,build_edgebank_preds,dd_envelope}.py` + 27 тестов, ADR-0025, `reports/goal-distance-WR20261205{a,b}.*`, `eval-edgebank-20261205-eb2-{A,B}-val.*`, `edgebank-stress-edgebank-20261205-eb2.json`, `dd-envelope-RUN-20261205-ddenv1.{json,md}`, `edgebank-W0-20261205.md`. **Полный 3×2 verification обязателен до merge в `main`** (RULES §1; автор не проверяет себя). Тикет создан: `docs/verification/VER-20261205-002-W0-target-recovery.md`, волны PENDING.
- **VER-20261205-003 — W2/W3/I5** (батч 2026-12-05/06): `spread_v2.py`+`build_spread_labels.py` (9 тестов, `labels_spread/RUN-20261205-235000-daily`, отчёты spread-*), `features_w.py`+`build_w.py`+`configs/features_w.yaml` (6 тестов, `W/v1` sha `b9d145e8…`, `w1-W-*.{json,md}`), `features_i5.py`+`build_i5.py`+`configs/features_i5.yaml` (6 тестов, `I5/v1` sha `548d1b97…`, `w1-I5-*.{json,md}`), whitelist `W|I5` в `w1_lift_harness.py`, EXP-20261205-003/004/005, `reports/ceiling-TARGET-2026.md`. Полный 3×2 обязателен до merge в `main`.
- **Материальный фикс судьи `_union_day_rank`** (eval_harness.py, per-row `t1_ts` holding при numpy-2: `datetime64[ns].tolist()` → int ns) — входит в VER-20261205-002; обратная совместимость: fallback плоского `H` покрыт тестами (вариант без `t1_ts` байт-воспроизводит прежнее поведение).
- **Медиум (A6-вводный):** 17 пустых gap-месяцев в train+val-диапазоне frozen-лейбла — пред-существующие дыры (0 строк и до cost), в dd-envelope считаются как плоские 0 % (задокументировано `n_nonempty_months=64/81`); не баг конвейера, но учесть в приёмке отчётности DD-оболочки.
- **Кавеаты субагентов (в scope A2/A3):** спред — close-resolution (нет внутридневных high/low спреда), издержки без ГО-неттинга, ATR as-of-D−1, по-ножный слиппедж; `i5_basis_10`=0 (нет семьи с ≥10 рангами), 2026 far-фичи I5 NaN (лейк 2026 ≤4 Si-контракта); W_* `^VXMT` Yahoo 404 — документировано, не фича.
- **test не читался/не сжигался** ни в одном артефакте цикла (T-10..16); выбор «лучшей» вариации постфактум запрещён (A/B оба FAIL, без post-hoc).


## §5. Следующие 10 действий (закрытые пункты)

> Источник: `docs/STATE.md:1100-1199` (git `4f86c04`).

## 5. Следующие 10 действий

1. ✅ ~~Написать `src/nn_robot/data/tinkoff_rest.py` + smoke~~ — готово (VER-20261128-002 6 PASS).
2. ✅ ~~Написать `src/nn_robot/data/moex_iss.py` + smoke~~ — готово.
3. ✅ ~~Цикл 2 (шаг B): ingest истории 2019–2026 + universe-снимок + data quality~~ — готово (RUN-20261128-211210-3fe426b, VER-20261128-003 6 PASS, 195 passed).
4. ✅ ~~Универсум-снимок + data quality + подписать G1~~ — готово; **G1 подписан** с кавеатами (ADR-0009).
5. ✅ ~~Реализовать triple-barrier labeling + meta-labeling (ADR-0002) + unit-тесты на отсутствие утечек; сплит 70/15/15 хронологический с purge/embargo~~ — **готово, merged в main** (labels.py/weights.py/split.py, 2 575 146 меток tradable-6, эталон заморожен; VER-20261130-004 6/6 PASS).
6. ✅ ~~Реализовать cost/slippage model (комиссии, сборы, GO, 0.4% риск) и golden-тест на Si~~ — **готово** (ADR-0010, `backtest/{costs,sizing}.py`, 314 passed, golden Si совпадает с планом §2.3; VER-20261130-005 6/6 PASS, merged в main).
7. ✅ ~~Реализовать event-driven backtest + baseline (always-long, momentum, GBDT); критерий pass = point >= 0.70 и Wilson LB >= 0.60, >= 100 сделок test~~ — **готово** (движок + always_long/momentum/random-контроль + метрики/стресс/отчёты; golden §9 совпал; VER-20261130-006 6/6 PASS, merged в main; GBDT → шаг 8).
8. ✅ ~~Обучить baseline-модели на GPU, purged CV; feature-сборка датасета (liquidity-гейт ADR-0009)~~ — **готово на `wip/phase2-baselines`, NO_GO**: F1/v1 (2 495 422), logit+XGB-GPU, daily-порог, интеграция с движком, отчёты, model cards, EXP-20261130-001; pytest **447 passed**.
9. ✅ ~~**T1 (V2):** `scripts/build_front_universe.py` + `configs/universe_v2.yaml` → front-календарь 2019–2026 по 12 базовым инструментам (OI/volume), отчёт покрытия 1m по контрактам/годам~~ — **готово (полный лейк `RUN-20261201-062645-b199927`: 28 843 front-строки / 16 семейств / 523 контракта; первый прогон на v1 — 7 семейств, 47% пар)**.
10. **T2–T3 (V2):** ~~ingest 1m/daily/specs (ISS + T-Invest fallback), QA-гейты~~ — **готово (`RUN-20261130-214437-b199927`, QA PASS с исключениями)**; ~~sweep + freeze меток~~ — **готово (ADR-0015, frozen 1.5/3.0/H7, `RUN-20261201-112000-b4cbe99`, 23 890 меток, test 3 898/362)**; verification [VER-20261201-008](verification/VER-20261201-008-T1T3-v2-data-and-labels.md) **6/6 PASS + merged в main**; **E1:** F2/v1 feature store построен (`RUN-20261201-154118`, 23 890/519, split-assert PASS, gate 23 128/3.19%, `data/processed/features_v2/F2/v1`), аудит (E1-B) PASS (Прил. A), **verification [VER-20261201-009](verification/VER-20261201-009-F2-feature-store.md) 6/6 PASS + merged в main**; **`train_gbdt` реализован + прогон на GPU → честный NO_GO** (xgb `RUN-20261201-195105-e1xgb`, logit `RUN-20261201-194802-e1logit`; val precision ≈ base/random, WFCV PR-AUC 0.116/0.121, EV<0, determinism verified=True; EXP-20261201-002, MDL-20261201-003/004; **pytest 550 passed**; test не сожжён) → **verification 3×2 [VER-20261201-010](verification/VER-20261201-010-E1-GBDT-NO-GO.md) ЗАКРЫТ 6/6 PASS + merged в main (`bcdeb8c`; NO_GO честный, артефакты+доки смержены)** → **E2 TCN НЕ запускать до сигнального feature set: шаг = G4/intraday F2/v1b + повтор E1-протокола (max_selectivity 0.0250, WFCV ≥6 folds)**. **G4/v1b ЗАВЕРШЁН → честный NO_GO (`wip/phase2-v1b`):** спека `docs/architecture/f2-v1b-intraday.md`, конфиги `features_v2_v1b.yaml`/`train_gbdt_v1b.yaml`, feature store **F2/v1b `RUN-20261202-010510-bcdeb8c`** (23 128 строк, gate 3.19%, G4 не дропает, split-assert PASS, v1 байт-идентичен 515/515), повтор E1 (xgb 10.4 c / logit 0.99 c) → **оба NO_GO** (WFCV PR-AUC 0.1344±0.0380/0.1435±0.0336 — слабый, но статистически реальный ранжирующий сигнал: значимо > shuffle-null p≈0.02, lift vs v1 незначим z=0.73; val precision 0.1003 ≈ base/random; EV −0.0245R; **pytest 565 passed**; test не сожжён, power-check 3 315/prec 0.0941/LB 0.0846); EXP-20261201-003, MDL-20261201-005/006; **verification [VER-20261201-011](verification/VER-20261201-011-G4-v1b-E1.md) ЗАКРЫТ 6/6 PASS + merged в main** (A1/A2/A3/A4/A5/A6 PASS; MED-2 coverage-гейт as-of-D, MED-A5 slippage/XGB-калибровка — трекер §4) → **E2 TCN НЕ форсировать до нового сигнального feature set** (кандидаты: label-барьеры/горизонт через ADR, классификатор-вторично, микроструктура; MED8/MED6 — в будущие итерации). Детали — `PROJECT_PLAN_V2.md`, EXP-20261201-002/003, спека v1b.

11. **D1 (2026-12-02) — ADR-0017 (edge-гейт + приёмка v2) остаётся открытым, но работу не блокирует.** Владелец: **цель не меняем** (hit ≥ 0.70, 9 %/квартал, DD −3 %, ≤10 сделок/мес). Работа идёт по [PLAN-20261202](research/PLAN-20261202-max-extraction.md).
11а. **C1 (2026-12-02, P0) — издержки: ADR-0018** (**принято и реализовано**): `commission_basis: margin` (0.040 % от **ГО**, факт по 4 сделкам BR), `go_ratio` по 16 семействам, движок/sweep/train_gbdt прокидывают ГО, `notional` оставлен для воспроизведения; `tests/test_costs_margin.py` (6) → pytest **575 passed**. Re-check на train+val: `cost_ok` при k_sl=1.0 → 0.718 (было 0.424), при 1.25 → 0.833 (было 0.612); sweep 30 комбо — eligible 5, победитель **не изменился** (`1.5/3.0/H7`, EV_sweep **+0.0568R** vs +0.0103R). **Пересмотр freeze не нужен.** Осталось: 3×2 verification (VER); сверить тариф («Инвестор» на счёте → планируется «Трейдер») и плату 390 ₽/мес; откалибровать stop-слиппедж по реальным fills.
12. **Передача исполнителю (PLAN-20261202).** Оркестратор выдаёт пакеты задач ≤300 слов; исполняет другая модель (≤2 субагента одновременно). Первые три пакета готовы: **T3** (метрика-судья `scripts/eval_harness.py`), **T2** (carry/term-structure `features_v3.py`, блок `C_*`), **T1** (ре-ингест daily с `SETTLEPRICE/WAPRICE/NUMTRADES/OPENPOSITIONVALUE`). Дальше по фазам P1→P10: блоки фич B1–B5 (A1–A7 гигиена), feature store **F3**, D1 деревья (XGBRanker/LGBM), D2 TCN мульти-таск, D3 cross-asset attention, D4/D5 ансамбль+conformal, P9 stress/PBO + 6 проверок, P10 один запуск test.
13. **Правила исполнения (жёстко):** PIT-тест каждого нового блока до merge; test не читается; единая метрика-судья `precision@10 сделок/мес`; ablation-таблица по блокам; stop-rule — если после P9 `precision@10/мес < 0.70` на val, test не запускается, фиксируется NO_GO с разбором вклада блоков.

14. ✅ **T0 (PLAN-20261202) — контракт `predictions.parquet` (`wip/t0-predictions`).** `gbdt_v2.py` (`PREDICTIONS_SCHEMA_V2`, `prediction_frame`, `FitResultV2.predictions`), `scripts/train_gbdt.py` (пишет `predictions.parquet` + SHA256), `tests/test_gbdt_v2.py` (+2). GPU-прогон на frozen F2/v1b (`configs/train_gbdt_v1b.yaml`): `RUN-20261202-135500-t0pred` (xgb+logit), повтор `RUN-20261202-140100-t0pred2` (xgb) → **SHA стабилен**. Приёмка PASS: файл для xgb/logit, **val=3 765 / test=3 898**, `p_calibrated` ∈ [0,1], WFCV PR-AUC 0.1344±0.0380 / 0.1435±0.0336 (воспроизведены), determinism verified=True; pytest **577 passed exit 0**. Отличие val-точности/EV/EV от отчёта VER-011 (prec 0.1003→0.1047, EV −0.0245→+0.000036, cost_ok 0.768→0.951) — следствие ADR-0018 (база=ГО) в текущем `costs.yaml`; WFCV-AUC/порог/NO_GO не изменились. Далее: **T3** (`scripts/eval_harness.py`) на этих предсказаниях; **T1/T2 — параллельно (CPU)**.

15. ✅ **T1 + T2 + T3 (PLAN-20261202 §8) — исполнены, приняты, запушены на `wip/t0-predictions` (2026-12-02).** Путь коммитов: T3 `9c6a5b2`→`3339536`→`2fb7cf8`, T2 `4e22d91`, T1 `8288483`. Полный pytest **607 passed exit 0**. Merge в main — после P9 (полный 3×2 verification).
    - **T3 — метрика-судья `scripts/eval_harness.py` (EXP-20261202-002, приёмка PASS):** ранг внутри дня → cost-фильтр `c_R≤0.10` (база ГО) → лимиты (≤1 кластер / ≤3 поз. / H=7) → `k=round(0.025·N)` → precision@k / Wilson LB / EV_net / AUC-PR + кривая 10/20/40 сделок/мес; контроли `always_long` / **random@k 5 сидов** / baseline E1 xgb; отчёты `reports/eval-RUN-<id>-<seg>.{json,md}` (прямые файлы, коммитятся), test помечен «report-only power-check». **Val (xgb t0pred, k=94): precision@94 0.1064** (E1 0.1047 base rate cost-ok, Δ=0.002 ✓), EV_net +0.1846, **AUC-PR 0.1288** (E1 WFCV 0.1344±0.038, Δ=0.006 ✓), **random 0.1191±0.0318 ✓**; повтор байт-идентичен (JSON sha `EC177B58…`). Test (report-only): prec@97 0.1753, AUC-PR 0.1145 — не для решений. **Инсайт:** precision 0.1047 из отчёта E1 — base rate (порог пропускает все val) → судья честно подтверждает «сигнала нет» на текущих фичах. 14 тестов.
    - **T2 — carry/term-structure блок `C_*` (EXP-20261202-003, приёмка PASS, F3/C/v1):** `features_v3.py` + CLI + конфиг + 9 тестов; PIT строго (`searchsorted(side='left')−1`, OI ≤ D−1), 0 дроп (23 890/23 890), 16/16 семейств, **coverage TOTAL 94.92 %** (15/16 ≥91 %; **MMI 35.13 %** — структурное исключение, один front торгует ~2/3 дней); sha `carry.parquet` `76ab0e50…bd6a8`; **независимый байт-репро оркестратора MATCH** (rerun == committed == report). Вход для feature store F3/D1.
    - **T1 — ре-ингест daily полных колонок в новый root `moex_iss_v3` (EXP-20261202-004, приёмка PASS):** `DAILY_HISTORY_COLUMNS` (11 колонок: +SETTLEPRICE/WAPRICE/NUMTRADES/OPENPOSITIONVALUE), `ingest_v2.py` поле `lake` (default `moex_iss_v2` — **frozen v1/v2 байт-неизменны: baseline 26 685 файлов → 0 changed/0 missing/0 added**), per-secid+индекс манифесты, чистая `daily_columns_qa` (гейт «NaN ≤1% на торговых строках»), `--lake/--daily-families`, `configs/ingest_v3.yaml`, `scripts/qa_daily_columns.py`. Прогон `RUN-20261202-114407-209a008`: 1404/1404 handled 0 failed, 526 непустых (полная кривая), **523/523 front непустые** (v2 — 249/523), presence 100 %, NaN на торговых строках 0.0 % (WAPRICE 14.65 % overall — все на днях без сделок, рыночный факт); детерминизм 96/96 byte-identical; QA `pass: True`; 24 теста. **Кавеат владельцу:** семантика гейта — «NaN ≤1 % на торговых строках».
    - **Следующее (P1→P10):** B1-гигиена (A1–A7) → feature store **F3** (G1–G4 + C + B-блоки на v3-лейке) → D1 деревья (XGBRanker/LGBM) → D2 TCN → D3 attention → D4/D5 ансамбль+conformal → P9 stress/PBO + полный 3×2 → P10 один запуск test под судьёй T3. Stop-rule: precision@10/мес < 0.70 на val после P9 ⇒ NO_GO без test.

16. ✅ **B2 (P2′) + A1/A2 (P1) — приняты и запушены на `wip/t0-predictions` (2026-12-02).** Полный pytest **638 passed exit 0**. Merge в main — после P9.
    - **B2 — микроструктура 1m `M_*` (F3/M/v1, `88bd245`, EXP-20261202-005):** 12 raw-метрик + MA 5/10/21, PIT `[00:00,16:05 UTC)` дня D (как G4), MA строго по дням до D−1; `amihud` по VOLUME (ISS `value=0`); **23 890/23 890 (0 дроп), 519 контрактов, 51 колонка, coverage 96.76 %** (14/16 семейств 100 %; **MMI 1.51 %** — структурно near-illiquid); sha `3056bb54…`; независимый байт-репро MATCH; **C-регрессия byte-identical** (`carry 76ab0e50…`); 12+9 тестов.
    - **A1 — as-of 1m-coverage-гейт (MED-2 A3; `8fa0266`, EXP-20261202-006):** `coverage_mode legacy|as_of_trailing` (default legacy), `coverage_trailing_days=168`; `as_of_trailing_coverage_ok` (окно `(D−168,D)` строго до D, бары `begin<16:05`); legacy воспроизводит F2/v1b байт-идентично; новый `F2/v1b-asof` (frozen не тронут). **Гейт-flips: train 178 G4-dropped (⊇ A3-162), val 0, test 69 (вкл. 3 MATERIAL lookahead MAM6/MAU6 2026) → 0 lookahead в val/test by construction**; non-G4 0 mismatch.
    - **A2 — единый `normalize_daily` (MED-1/MED-2 F2):** общий `src/nn_robot/data/daily_common.py`, делегируют оба `labels_v2`/`features_v2` (dup→first, all-NaN drop, OPEN==0+gap-guard→NaN, OHLC-invariants опционально). **Warm-up byte-identity (независимо подтверждён): labels 523/523, F2/v1b 519/519, F2/v1 519/519** per-contract sha — 0 mismatch (519/515/515 файлов на диске; 4 пустых parquet в манифестах).
    - **P2 — данные: A3 ликвидность `L/v1` + A4 халты `H/v1` + A6 препроцессинг `PP3/v1` (`e78b0f3`, EXP-20261202-007):** A3 PIT (as-of D−1, окно 20д) `liquidity_v3.py`: оборот≥50М/L NUMTRADES≥500/Amihud≤q75(train); kept **13 829/23 890 (57.9 %)**, train 0.553/val 0.593/test 0.672, годовой разброс **16.97 п.п.** → `stability_ok=False`; **ADR-0019 (предложено): абсолютные пороги дают эпоховую нестабильность — в F3 A3 не применять до решения владельца (варианты: относительные пороги / эпоховая коррекция / ablative)**. A4 `halts_v3.py`: 1m-скан 29 192 728 баров — volume≤0=0, аукционных=0 → «0 строк с ценой аукционной минуты» ✓, is_halt=0; A6 `preprocess_v3.py`: winsor→rank-gauss→NaN-маска+na_fill→cluster_id, параметры только из train. **Байт-репро оркестратора MATCH** (b49d7058…/95ba9418…/d415a6f4…); 26 тестов.
    - **P3 — блоки X/R/E (`4ba4b6a`, EXP-20261202-008):** B3 кросс-секция `X_*` (20), B4 календарь `R_*` (10), B5 расстояние-до-барьера `E_*` (11, формулы v2 `sigma_ref·√H`, §12) аддитивно в `features_v3.py` + CLI `--block X|R|E`; 0 дроп (23 890/23 890), coverage X 100 %/R 100 %/E 96.9 % (MMI near-illiquid). **Гейт §7 P3 (var>0 ∧ |corr(day)|<0.1) применён как СЕЛЕКТОР (не ослаблен):** независимый пересчёт оркестратора → fail 15/41 (time_trend: X dispersion16 −0.674/eig1 −0.321/eig2 +0.309/fx_carry +0.117, E rv-ratio +0.230, E c_R-тройка ±0.137 — точные линейные преобразования c_R, `collinear_with_c_R`; constant: R roll_week/cbr_meeting=0; no_data: X macro, R cbr_meeting_days_to); **`model_columns` = прошедшие гейт — X 12/20, R 7/10, E 6/11** (raw-колонки остаются для ablation §6 E4; acceptance_pass=false, model_ready=true). **E байт-репро MATCH** (`22c55ec0…`), raw sha неизменны до/после FIX; 4 бага источника исправлены (parkinson PIT, wide reindex, dead line, int64-day). **Наследуемое:** PIT z-score варианты трендовых колонок (dispersion/eigs, E rv-ratios) — к решению на D1/D3.
    - **P4 — feature store F3 (uncommitted на 2026-12-03, EXP-20261203-001, приёмка PASS):** `src/nn_robot/data/f3_store.py` + `scripts/build_f3.py` + `configs/f3_store.yaml` + `tests/test_f3_store.py` (11). **f3.parquet: 23 890 × 155 (135 фич), 0 дроп**, split-assert 15 799/3 827/3 898 (y 1 800/403/362), 366 excluded сохранены; **sha `24c5b9cb84d5…7da6` идентичен в 3 прогонах (0020/0033 + независимый репро оркестратора `RUN-P4-REPRO-COORD`)**; G-align без coverage-дропа (762 гейт-строки → NaN + `g_na`, гейт не ослаблен), G-verify 515 контрактов/32 445 значений = v1b-asof; X/R/E только `model_columns` (12/7/6); frozen sha входов = манифестам (все changed=false). Ablation: G 47 (cov 1.0, g_na 4.88 %), C 7 (0.9492), M 49 (0.9676), X 12 (0.9579), R 7 (1.0), E 6 (0.9274); all-NaN фич 0. gate: **П5 после приёмки D1-prep.** Следующее (план §7): **P5 D1 деревья (XGBRanker/LGBM, GPU, строго по одному)** → P6 D2 TCN → P7 D3 → P8 ENS+conformal → P9 stress/PBO + полный 3×2 → P10 test. GPU-фазы только последовательно. До решения владельца по ADR-0019/0017: A3-фильтр не применять, E2/E3 не форсировать.
    - **P5 — D1 деревья на F3 (XGBRanker/LGBM, GPU) → честный NO_GO (EXP-20261203-002, MDL-20261203-001/002, committed `da32412`):** D1 harness `trees_v3.py`/`train_d1.py`/`train_d1.yaml`/`test_trees_v3.py` (15 тестов; M4 fail-fast на meta-утечку, 140 фич из манифеста F3 runtime, monotone carry_rank, WFCV 7/purge 7/embargo 5). GPU-прогон `RUN-20261203-P5D1`: xgb 25.5 с (CUDA)/lgbm 18.5 с, **used_folds 7/7**, детерминизм байт-идентичен (повтор репро-оркестратора: xgb `5282336e…`, lgbm `a6ab0820…`). **Судья T3 (val, k=96): precision@96 xgb 0.0938 (LB 0.050)/lgbm 0.1042; AUC-PR 0.1229/0.1188 vs baseline E1 0.1288 → Δ −0.006/−0.010; random@96 0.1188±0.014 (обе модели ≤ random); EV +0.007R/+0.052R ≈ 0.** WFCV PR-AUC 0.1324±0.028 ≈ E1 → **140 фич F3 не добавили ранжирующей информации**; xgb-калибровка на val почти константа [0.1315,0.1444] (MED-A5 v1b подтверждён); **lgbm-калибровка — 1 уникальное значение (константа)**. **Независимый аудит [VER-20261203-001](verification/VER-20261203-001-D1-independent-audit.md) PASS** (судья байт-в-байт, утечек нет, модели ≤ random). **КОРРИГЕНДУМ (D2-prep):** F3-схема имеет label-метаданные `tp/fill_price/k_sl/k_tp/h` вне META_EXCLUDED_V2 → в P5D1 были фич-ами (140; k_* константы, tp/fill_price — price-level на D, без будущего); фикс в train_d1.yaml + **канонический прогон `RUN-20261203-P5D1C` (135 фич, детерминизм `A7F472B7…`): NO_GO без изменений** — судья val prec@96 xgb 0.1458 (LB 0.089)/lgbm 0.1042; AUC-PR 0.1243/0.1112; Wil LB ≪ 0.60; 0.70-hit недостижим. test не прочитан. **Следующее: P6 D2 TCN (GPU, строго по одному).**
    - **P6 — D2 TCN на F3 (GPU, 5 сидов) → NO_GO по гейту; направленное улучшение ранжирования TCN vs D1 на val (требует подтверждения на P7/P9) (EXP-20261203-003, MDL-20261203-003, harness `fb6d528`):** `tcn_v3.py`/`train_d2.py`/`train_d2.yaml`/`test_tcn_v3.py` (19+1 тестов; dilated-causal TCN, window 90 × 134 канала + cluster, 7 блоков d_model 128, dropout 0.15, bf16 AMP, params **365 325 <2M**; мульти-таск: y BCE/r Huber/barrier CE-3/hazard 8; 5 сидов [7,11,15,19,23] + p_std; WFCV 7/purge 7/embargo 5/require 6). **P6-FIX (важно):** первый GPU-прогон упал CUDA device-side assert — **OOB-индекс весов** `w_fit=w_all[fit_idx]` (длина len(fit_idx)) индексировался глобальными индексами `w_fit[chunk]` (chunk = элементы fit_idx, до 23 889); на реальном F3 **6 147/13 050** fit-строк имеют глобальный idx ≥ len(fit_idx) (смоук не ловил: синтетика непрерывна). Фикс `w_fit = w_all / w_all[fit_idx].mean()` (полная длина, тот же скейл) + регрессионный тест; полный pytest **741 passed exit 0**; smoke sha `E73DC13C…` сохранён. **GPU-прогон `RUN-20261203-P6D2` (569.7 с, used_folds 7/7): судья T3 val prec@96 0.1458 (Wil LB 0.089), AUC-PR 0.1447 (cal 0.1494), EV +0.143R, WFCV PR-AUC 0.1400±0.0364 = макс. в проекте; random@96 0.1188±0.014.** **Статистика: paired-bootstrap ΔAUC-PR vs D1 = +0.0212±0.0078, 95% CI [0.0064, 0.0369] (исключает 0, 99% > 0); ROC-AUC val 0.6227 (D1 0.560); within-day Spearman(p_raw,y) +0.106; ECE 0.0077.** Вывод: sequential-контекст дал ранжирование лучше деревьев, **но робастность НЕ подтверждена** (независимый аудит [VER-20261203-002](verification/VER-20261203-002-P6-significance-audit.md): джиттер p_raw на 1e-4 уничтожает результат — AP→0.114, prec@96 0.042–0.198 → заявление о «значимом сигнале» смягчено до «направленного, требует подтверждения на P7/P9», число не используется как аргумент значимости); точность @96 ≈ base rate и Wilson LB 0.089 ≪ 0.60 → **0.70-hit недостижим, NO_GO по стоп-правилу** (test не прочитан). Ограничения: дегенеративная калибровка (p_raw ≈ 1.0, 14 уникальных после isotonic, p_std 3e-05 — ансамбль ≈ 1 сид), thr=0 (порог не найден). **Детерминизм подтверждён повторным репро-прогоном — predictions sha `058652139682…` байт-идентичен** (RUN-P6D2-REPRO). **Следующее (по плану §7): P7 D3 attention (кросс-контрактный контекст + фикс дегенерации калибровки).**
    - **P7 — D3 cross-asset attention на F3 (GPU) → честный NO_GO, значимо ХУЖЕ D2 (EXP-20261203-004, MDL-20261203-004, harness `6b0c0f5`):** `attention_v3.py`/`train_d3.py`/`train_d3.yaml`/`test_attention_v3.py` (19 тестов; sparse panel [n, W·16, C] day-major, **W=8**, causal-маска по времени, эмбеддинги family/cluster/days-to-expiry (≤D-1), math attention d128/**4h/3L** <3M (params **621 325**), мульти-таск как D2, **Platt-калибровка по умолчанию** (дегенерация isotonic снята: val **1 368 уникальных** p_calibrated), P6-FIX весов, WFCV 7/purge 7/embargo 5, 5 сидов). CPU-smoke байт-детерминирован (`F70E4BD7…`), **полный pytest 760 passed exit 0** (741+19). **GPU-прогон `RUN-20261203-P7D3` (686.6 с, used_folds 7/7): судья T3 val prec@96 0.0938 (Wil LB 0.050), AUC-PR 0.1162, EV +0.012R; WFCV PR-AUC 0.1259±0.0322; random@96 0.1188±0.014.** **Paired-bootstrap (2 000): D3−D2 = −0.0289±0.0074, 95%CI [−0.0434,−0.0149], 0 % > 0 → значимо ХУЖЕ D2; D3−D1 −0.0084 (CI включает 0) ≈ деревья; D2−D1 = +0.0205 (99.8 % > 0) —** **сигнал D2>D1 воспроизведён.** Вывод: кросс-секция W=8 не окупает потерю временнóй глубины (D2 — окно 90) → источник слабого сигнала — глубина последовательностей; p_raw по-прежнему ∈ [0.99991, 1.0], p_std 1e-05. Детерминизм: репро `RUN-P7D3-REPRO` байт-идентичен (`5483E88B…`). **Аудит утечек PIT: 23/23 PASS, утечек не найдено.** test не прочитан. **Следующее: P8 (D4) stacking [p_tree, p_tcn, p_attn, carry, trend, regime] на purged OOF + conformal.**
    - **P8 — D4/D5 constrained ensemble stack на F3 (реализовано, судья T3, real-run) → честный NO_GO ([NOTE-20261203](research/NOTE-20261203-D4-ensemble.md)):** `ensemble_v4.py` (constrained logit: convex-комбинация Brier/SLSQP + детерминированный projected-gradient fallback для плоского дизайна — SLSQP вставал на real F3 «Positive directional derivative»; simplex w≥0, Σw=1; свой purged WFCV 7/purge 7/embargo 5/require≥6 → OOF fold-mean; isotonic по 4 кластерам; conformal split α=0.10; veto carry∧trend; EV-гейт p_min), `train_d4.py`, `train_d4.yaml`, `tests/test_ensemble_v4.py` (**22 теста; полный pytest **782 passed exit 0**, независимо подтверждено). Входы: within-day %-ранги p_raw (D2/D3 дегенеративны) + 3 приора (carry_rank/mkt_trend_60/x_vol_percentile_252, train median-impute+min-max). **Smoke байт-детерминирован** (2 прогона: predictions/weights/conformal SHA256 идентичны). **Real `RUN-20261203-035518-ens`** (0.5 с, 7/7 фолдов, OOF-покрытие 0.580): **веса [0.630 tree/0.087 tcn/0.063 attn/0.127 carry/0.000 trend/0.093 regime]**, simplex ✓; conformal **q=1.0, rejects 0** (дегенеративная калибровка); ECE по кластерам 0.038–0.097, но **OOS val 0.1186 / test 0.1145 ≫ 0.05**; threshold p_min=0.1042 → rejected val 2 285/3 827 (conf 0/thr 2 095/veto 190). **Судья T3 (val, k=96) — независимо подтверждено оркестратором: `p_calibrated` precision 0.0729 (LB 0.0358), AUC-PR 0.1108; `p_raw` precision 0.125 (LB 0.073), AUC-PR 0.1172; оба слоя ≤ always_long 0.1035 и random 0.1188±0.014; AUC-PR < baseline E1 (0.1288)** → стек не тянет edge из edge-free входов. test (report-only power-check) prec 0.103/AUC-PR 0.090/EV −0.045 — **не сожжён**. **Детерминизм real подтверждён** (`RUN-20261203-REPRO-ens`: predictions/weights/conformal байт-идентичны). Вывод: NO_GO честный — подтверждает блокер #0 (информация в фичах, не в моделях); calibration OOS деградирует. **Далее P9:** stress/PBO + полный 3×2 verification (артефакт материален).
- [x] **P9 — финал фазы «максимальное извлечение сигнала» → честный NO_GO по stop-rule, test не запускается (2026-12-03, `wip/t0-predictions`, [NOTE-20261203-P9](research/NOTE-20261203-P9-NO-GO.md), [VER-20261203-003](verification/VER-20261203-003-P9-D1-D4-NO-GO.md) 6/6 PASS):**
  - **Ablation D1 (вклад блоков, GPU):** G base / C ≈0 (−0.002) / **M вредит (−0.021 AUC-PR)** / X ≈0 (+0.004) / R+E +0.010; ни одна подвыборка 56…135 не выходит из шума random 0.1188±0.014 / base 0.1035. Trial-лог 6 GPU-прогонов; полная подвыборка байт-в-байт = канон D1 (`a7f472b7…`).
  - **Cost-stress судьи (лучший кандидат D2):** prec@96/EV ×1 0.1458/**+0.143** → ×1.5 0.1042/+0.019 → ×2 0.1146/**−0.039**: edge тает при ×1.5 и уходит в минус при ×2.
  - **PBO/CPCV + deflated (P9-B):** PBO 0.057 (12 стр.) / 0.086 (4 ансамбля) — низкое за счёт фолдовой корреляции (общая base-rate), не edge; **deflated Sharpe D2 SR*_N16=0.185 > obs 0.138 (PSR≈0.33)**; **deflated AUC-PR E[max|N=16]=0.176 > D2 0.145 (P≈0.98)**; perm-null ансамбля D2 p≈0.039, «лучший сид» — артефакт best-of-5; Holm m=6: p=0.010 fail порог 0.0083. **A4: fold-level paired bootstrap D2−D1 = +0.0087±0.0164, CI [−0.0238,+0.0405] — значимость D2>D1 на уровне фолдов НЕ воспроизводится (направленное, не робастное).**
  - **Red team (A5, 7/7 сценариев — NO_GO выживает):** top-1%/день 0.19 vs perm-null 0.105±0.018 (z≈5 — слабое реальное ранжирующее ядро в данных, но ≪ 0.70); **oracle: 0.70 емкостно достижим, но forced-k протокол кэпает идеальную модель на 0.333** → гейт несовместим с протоколом (ADR-0017); 8 торгуемых семейств prec 0.083 < base; worst-квартал 2024Q3 0.071; **MED-1: двойной учёт слиппеджа в EV судьи** (`r−c_R` вместо `r−c_R_cash`, eval_harness.py:222-223 vs engine.py:20/394; EV занижен ~0.045R, консервативно, гейт не затрагивает); MED-2: протокольный потолок; MED-3: per-seed pred не сохраняются.
  - **6/6 PASS (VER-20261203-003):** A1 байт-репро D1–D4 (sha `a7f472b7/0586521396/5483e88b/8baa1667`, 12/12, pytest **782 passed**), A2 code-review, A3 утечки 0 PIT, A4 статистика, A5 red team, A6 приёмка. **Запушено в `wip/t0-predictions`; merged в main** (fast-forward).
  - **Итог фазы: stop-rule §9 — кандидата prec@10 сделок/мес ≥ 0.70 на val нет (лучший prec@96 0.1458, LB 0.089 ≪ 0.60) ⇒ test НЕ запускается/не сожжён; живая торговля запрещена (G7/G8 нет).** Слабый положительный факт: дневной top-1%/день и D2>D1 ранжирование — направленные, не робастные. **Следующий цикл — по рекомендациям NOTE §6** (источник сигнала: day-level top-1%/день, carry/структурные приоры ADR-0019; Edge-гейт ADR-0017; фикс EV судьи; per-seed логирование; N_trials фиксация).

17. ✅ **PLAN-20261202 (P0–P9, D1–D4) закрыт — P10 (test) ОТМЕНЁН по stop-rule §9** (кандидата prec@10/мес ≥ 0.70 на val нет, лучший 0.1458). **test не запускать/не сжигать.** Итог фазы + следующий цикл — [NOTE-20261203-P9-NO-GO](research/NOTE-20261203-P9-NO-GO.md) §5а/§6; verification [VER-20261203-003](verification/VER-20261203-003-P9-D1-D4-NO-GO.md) 6/6 PASS; merge в main (fast-forward, после коммита закрытия).


18. ✅ **2026-12-03 — новый цикл принят (цель не менялась): [PLAN-20261203-goal-recovery](research/PLAN-20261203-goal-recovery.md), ADR-0020/0021/0022, ADR-0017 amend, ADR-0019 вариант 3, [VER-20261203-004](verification/VER-20261203-004-geometry-refreeze.md) — **ЗАКРЫТ 6/6 PASS (2026-12-04)**.**
    - **Корень стены измерен, а не предположен:** frozen-метка 1.5/3.0/H7 даёт базу `p(y=1)=0.1091` при **timeout 0.5344** → требуемый lift до `hit 0.70` = **6.31x**, при наблюдённом максимуме **1.81x** (P9). Причина — геометрия, а не рынок.
    - **Независимый пере-счёт `scripts/recheck_geometry.py`:** репликатор барьеров воспроизводит канонический лейблер **точно** (0 расхождений по `y/barrier/r_multiple`, база 0.109125, timeout 0.534366), зеркало издержек совпадает с `CostModel.breakdown` (`max|Δc_R|=0`). 74 комбо пере-считаны (quick 8 / corridor 48 / final 18), отчёты `reports/recheck-geometry-RECHECK-*.{json,md}`.
    - **Найденный коридор (ADR-0020):** `k_sl=1.00, k_tp=1.65, H=30` → база **0.379** (train+val, cost_ok), timeout 0.013, hold 5.8 дн, `c_R` 0.065, **b_net 1.585**, **EV@0.70 = +0.806R → 9.7 %/квартал**, cost_ok 0.67, throughput 10.9 сделок/мес. Требуемый lift падает **6.31x → 1.85x** (2022 — 2.33x, база 0.300). Ёмкость test: до 145 сделок ≥ 100.
    - **Наблюдённый устойчивый lift остаётся 1.34x** (prec@6.7 сделки/мес 0.1458; при 10/мес был бы ниже), хвост 1.81x → **разрыв ~1.4x** — это предмет W1 (новые данные: `S_*` settle/OI-flow из v3, `K_*` кривая, `B_*` базис к споту/ставкам, `V_*` кросс-венью) и W2 (TCN+meta+conformal). W3 (forward-сбор стакана/ленты, ADR-0022) стартует параллельно — единственный не дозакачиваемый источник.
    - **Исправлены дефекты протокола:** `forced-k` потолок 0.333, EV на `c_R` вместо `c_R_cash` (MED-1), частота считалась по доле строк (`k=96` на val = **6.7 сделки/мес**, а не 10), per-seed предсказания не сохранялись (MED-3), `N_trials` не регистрировались (`docs/experiments/TRIALS.md`).
18а. ✅ **W0 (судья v2 + канонические метки 1.0/1.65/H30) — реализован и принят, на `wip/goal-recovery` (2026-12-03), [EXP-20261203-005](experiments/EXP-20261203-005-W0-judge-v2-and-labels.md); полный 3×2 — VER-20261203-004 ЗАКРЫТ 6/6 PASS (2026-12-04).**
    - **W0.1 — судья v2** (`scripts/eval_harness.py`, 13 новых тестов): `--protocol threshold|forced_k` (default threshold), rate по дням `n_selected/(n_days/21)`, threshold → `k_cap=floor(rate·n_days/21)` + `p_min` + abstention; EV на `c_R_cash` (fallback `c_R` + пометка `ev_basis`; в P5D1C нет `c_R_cash`); random@20 сидов; per-seed `p_seed_<i>`; детерминированный `selected.parquet`. **Приёмка на P9-каноне val:** forced_k **prec 0.1458333 / AUC-PR 0.124303 / k=96 / wilson 0.0889**; n_days **287** (не 299) → rate 7.02/мес; threshold rate 8.93/мес (k_cap 136→122). **Байт-детерминизм:** json SHA `D6553327…` идентичен при 2 run-id; pytest **799 passed exit 0** (было 782). Прогоны: `reports/eval-ORCH-W01-{forcedk,forcedk-2,thr}-val.{json,md}`.
    - **W0.2 — канонические метки** (`configs/labels_v2.yaml` labels_v2 → 1.0/1.65/30, legacy ADR-0015 закомментирован; `src/nn_robot/backtest/costs.py::attach_costs_to_labels` — единый источник cost (margin ADR-0018); `scripts/labels_daily.py` `report_stats` по recheck-протоколу + детерминированный `created_utc`): прогон **`RUN-20261203-W02lab-1/long`** → **12 940 меток** (523 контракта); recheck-база (cost-ok train+val без purge/embargo) **0.375649** vs RECHECK-FINAL 0.3791 (**Δ 0.0038 ≤ 0.005 ✓**), timeout 0.0130, c_R med 0.065204, cost_ok 0.673, b_net 1.5848, EV@0.70 0.809, база по годам 0.3068(2022)…0.4569(2023), throughput 10.76/мес; сплит **1400/299/299** (2024-07-26/2025-09-26), purge=30/embargo=5; **байт-детерминизм rerun 0 mismatch** (manifest `79A3FAF7…`, run.json `59CE702C…`, report `F3EF85BE…`). Frozen ADR-0015 (519 файлов) и F3 store не тронуты. **Критерий «n ≥ 20 000» отозван оркестратором** (унаследован от H=7; решение commit `7cd64ed` → n_total ≥ 12 000, факт 12 940). **Новая база данных для W1/W2 — эти метки.** Тесты: `tests/test_labels_daily.py` (5) + обновлён `test_labels_v2.py`; pytest 799 passed.
    - **Далее:** W0.3 карта достижимости (long/short, T-20261203-05/06) → W1 блоки S/K/B/V (T-20261203-07..10) → W1′ short-пул (T-11) → W2 модель (T-12) → W4 PBO (T-13). Судья v2 — рабочий инструмент пакетов W1–W5. test не читать, цель/риск/сплит не менять.
18б. ✅ **W0.3 карта достижимости long+short — принят (2026-12-03, на `wip/goal-recovery`), [EXP-20261203-006](experiments/EXP-20261203-006-W0.3-reachability.md).** Pre-registered сетка 22 ячеек (TRIALS.md, до прогона): pop + 6 quant-медианных (`x_vol_percentile_252`/`carry_rank`/`days_to_expiry`, порог только на search-половине train) + 15 семейств; search = 1-я половина train (700 дн), confirm = 2-я + val (999 дн; ось = front-календарь, assert 1400/299); test не читался. `scripts/reachability.py` + `tests/test_reachability.py` (13); null = shared-relabeling (исправляет вырожденный within-cell null); max-cell permutation null по 22. **Long (sha `a7a397ef…`, детерминизм ре-раном):** confirm global 0.3604; **max base @ n≥300 и @≥7.5/мес = family_PT 0.4247** (n 558, thr 11.73, lift 1.18, p 0.001); max-cell null **emp_p 0.485 (NS)**. **Short (sha `488eb81f…`, метки `RUN-20261203-W03lab-short`, base_cost_ok 0.360033, детерминизм 0 mismatch):** confirm global 0.3735; **max = family_LK 0.4395** (n 405, thr 8.51, lift 1.18, p 0.003); max-cell null **emp_p 0.224 (NS)**. **Вердикт:** гейт-условие W2 «база ≥0.33 при ≥7.5/мес» выполняется структурно (композиция семейств), гипотеза «база ≥0.55 в PIT-ячейке» НЕ подтвердилась; лучшие ячейки в шуме, max lift 1.18 ≪ 1.85x → разрыв закрывают только **W1 (S/K/B/V, требование lift ≥1.20 в ячейке, ADR-0017)** и W2. pytest **812 passed exit 0**. Следующее: W1 блоки T-20261203-07..10.
18в. ✅ **W1 — информационные блоки S/K/B/V + pre-registered lift-гейт (2026-12-03, на `wip/goal-recovery`), [EXP-20261203-007](experiments/EXP-20261203-007-W1-blocks.md).** Гейт (TRIALS.md, до прогона): блок ПРИНЯТ ⇔ ∃ ячейка `lift ≥1.20` @ `n_cost_ok≥300`, per-cell perm p≤0.05 (shared-relabel 999), WFCV ≥4/5, block max-cell null p<0.05; test не читался. `features_v4.{S,K,B,V}` (CPU, детерминизм ре-раном; v3-лейк для S/K, ISS для B, Yahoo v8 proxy для V — stooq заблокирован) + генерик `scripts/w1_lift_harness.py`; pytest **841 passed exit 0**.
    - **S** (14 фич, 0 дроп, cov 1.0) — **REJECTED** (0 ячеек lift≥1.20; long max-cell p 0.017 / short 0.512).
    - **K** (11 фич) — **REJECTED** (3 ячейки lift 1.221–1.258 @ n 311–700, p 0.001, max-cell null 0.001 — но **WFCV 2–3/5 < 4/5**); short p 0.2.
    - **B** (19 фич, ISS SBER/GAZP/LKOH/IMOEX/RGBI/RGBITR/USD/CNY/EUR, PIT ≤ D−1) — **PASS@long**: `b_eur_ret_21__hi` lift **1.270**, n 1634, p 0.001, **WFCV 5/5**, max-cell null 0.002; **КАВЕАТ (честно): EUR/RUB (TOM) оборван 2024-06-11 → сигнал мёртвая нить на val/live**; short p 0.053.
    - **V** (8 фич) — **REJECTED** (0 проходных; long p 0.001 / short 0.039 — блок-уровень значим, ячейка-уровень нет).
    - **Вывод:** единственный PASS живёт на вымершем инструменте → **forward-edge W1 не добавил**; stop-rule 3 W2 **не блокирует** (база ≥0.33 ✓ + B дал блок lift≥1.20 ✓) → W2 запускается и честно решается на val. **Далее:** W1′ short-пул (обеспечен W0.3: base_cost_ok 0.360 ≥ 0.33 — тянем как канал) → **F4-стор (G/C/S/K/B/V+X/R/E+side) → W2 TCN на GPU (одна очередь)** → W4 PBO/deflated → W5 один test.
18г. ✅ **F4-стор (T-11, W1′ short-пул) + W3 forward payload реализованы (2026-12-03, на `wip/goal-recovery`, коммит `3041deb`), [EXP-20261203-008](experiments/EXP-20261203-008-F4-store.md).** F4 = G/C + X/R/E(гейт-селектор) + S/K/B/V (+side): **25 880 × 168, 160 фич**, дроп 0, side 0/1 = long/short (12 940/12 940), сплит train/val/test 17 512/4 224/4 144 (2024-07-26/2025-09-26), sha `6046ecd4abc7…` (байт-детерминизм r1=r2), M_*/label-meta 0; pytest **882 passed**. W3 (forward-сбор стакана/ленты, ADR-0022): `src/nn_robot/data/forward_collect.py`, `configs/forward_collect.yaml`, runbook; live-расписание ведёт оркестратор (payload согласован). **Далее: W2 TCN на GPU** (адаптер `dataset_v4.py`, pre-reg TRIALS T-12).
18е. 🔄 **W0.4 — единый контракт приёмки геометрии метки (ADR-0020) + reconciliation — ЗАКРЫТ 6/6 PASS, verification [VER-20261204-002](verification/VER-20261204-002-W0.4-acceptance.md)), на `wip/goal-recovery` (2026-12-04), [EXP-20261204-001](experiments/EXP-20261204-001-W0.4-acceptance-reconciliation.md)).** Устранён дубль правила допустимости точки геометрии: единый `configs/label_geometry_acceptance.yaml` (active `adr0020` = ADR-0020 §2; `legacy_script` = пре-W0.4 inline-правило для воспроизведения; генерические op range/ge/le/spread, fail-closed) + чистая `labels_v2.acceptance(point, profile)`; `metrics_for` делегирует флаг (второго inline-правила нет); CLI `--acceptance-rule` (default adr0020), `--run-id` обязателен, `--reconcile`. Сопутствующие фиксы репликатора (числа не меняют): pandas-3.0 merge-guard `day`→datetime64[ns], `_frozen_combo` читает комбо из самих frozen-меток (1.5/3.0/H7), не из дрейфующего `labels_v2.yaml`. Полный pytest **935 passed** (+13). А-прогоны FINAL-A (18)/CORRIDOR-A (48) под adr0020: числовая сверка с frozen **0 расхождений**; `legacy_script` воспроизводит frozen-eligible **66/66**; eligible adr0020=**6**/legacy=0; **1.0/1.65/H30 = PASS@adr0020** (legacy `F:cost_ok,year_spread`); `--reconcile` байт-детерминирован. Отчёт `reports/geometry-acceptance-reconciliation.{md,json}`. Frozen-отчёты/метки/F3/F4 не тронуты; test не читался. **Merge в main выполнен 2026-12-04 (fast-forward `03e7cfc..6a46061`).**
18д. ✅ **W4 harness selection-bias (коммит `7f3a1df`) + фикс OOM-бага (коммит `31f43e7`), [EXP-20261203-010](experiments/EXP-20261203-010-W4-harness.md).** `backtest/selection_bias.py` (pure: normal_cdf/ppf erfc+bisection/Newton, zbar, pboc_cscv full/sampled, deflated_sharpe/aupr, selection_lift_audit) + `scripts/pbo_harness.py` + `tests/test_selection_bias.py` (**28**); golden P9-B воспроизведены (PBO 0.057142857, SR* 0.185, PSR 0.326, E[max|16] 0.1753); pytest **910 passed**. **OOM-фикс:** `_complementary_pairs` больше не материализует `list(combinations(t, t//2))` до проверки лимита — `math.comb` до генерации, полный перебор только при ≤1e6 пар, иначе ValueError (fail-fast), сэмплирование через unranking (детерминизм сохранён); регрессия 2026-12-04 (t=299 → 157 ГиБ, зависание) закрыта; `.tmp/w4verify.py` удалён. **W2 (TCN на F4) → честный NO_GO** (EXP-20261203-009, GPU `RUN-20261204-W2tcn1`, судья v2 val: prec@27 0.296, EV −0.291R, AUC-PR 0.372 ≈ base, random 0.385±0.081; WFCV PR-AUC 0.3667 ≈ base-rt; test не читался/не сожжён) → **W4 acceptance НЕ триггерится** (кандидата нет); harness готов, стартует на будущего кандидата. Серия D2/D3/W2: единый вывод — стена в информации фич (нужны новые данные/фичи, W3 forward-сбор ADR-0022); цель/риск/сплит не менялись. pytest **922 passed** (910 + 12 W2-адаптер). **Verification 3×2 [VER-20261204-001](verification/VER-20261204-001-W2-W4.md) ЗАКРЫТ 6/6 PASS** (A1 GPU byte-repro `f0d4cca7…` == эталон; A2 code-review чист, 6 LOW; A3 утечки 10/10; A4 стат-обоснование NO_GO; A5 red team 7/7 атак отражены, max альт-скоринг 0.4815, один **MED: cluster='F4' → глоб. кэп 1 поз. в судье, edge не маскирует**; A6 приёмка, блокеров 0). **Merge в main выполнен 2026-12-04 (fast-forward `03e7cfc..6a46061`); test не сожжён; MED/LOW в трекер W5 (окно ≈45 дн из-за F4 2 строки/(contract,day), `c_R_cash` в predictions, `model_seed{i}.pt`).**
18ж. ✅ **W0-цикл goal-recovery — verification [VER-20261203-004](verification/VER-20261203-004-geometry-refreeze.md) ЗАКРЫТ 6/6 PASS (2026-12-04, HEAD `e090257`):** A1 репро с нуля (quick/final/corridor, репликатор 0 mismatch, **2 244 построчных проверки vs frozen и -A → 0 mismatch**, ячейка 1.0/1.65/H30 все 10 чисел точь-в-точь: base 0.379147, b_net 1.584888, EV@0.70 0.809421, required_lift 1.8462, throughput 10.9; reconcile 66/6/0, SHA `2C42E5C6…`; pytest 935); A2 code-review (репликатор==labeler 0, cost_mirror==CostModel 0, eligible только через `acceptance()`, YAML==ADR-0020 §2); A3 утечки (**0 PIT-нарушений**, test исключён, survivorship 0; MED: H=30 roll-пере-эксклюзия 2 385/15 387, Δ base 0.0035–0.0049 ≤0.005, не lookahead); A4 статистика (pre-reg 74+TRIALS:9-13, N=91=74+12+5, Wilson CI [0.369,0.389], арифметика b_net/EV/9.7 % сошлась, DD−3 % не связывает, «≥8 семейств» в YAML:53-58); A5 red team (**8/8 атак числами:** stress×1.5/×2 EV +0.787/+0.764R (флип only ×2.304), плата 390 ₽/мес −0.47 %/кв → нетто ≈9.2 %, stress×2 → cost_ok-пул схлопывается, **N2-скорость — 2-й блокер (rate 2.88/мес реальный, n≈38), iid-Wilson хрупок (LB 0.6041@100 / 0.578 с n_eff≈67)**, worst-год lift 2.28–2.33x vs наблюдаемые 1.34x/1.18x/0.81x — N1 первичен); A6 приёмка (0 блокеров, цель не менялась, ADR-0020 заменяет только freeze ADR-0015, docs-as-code, frozen целы). **Итог цикла — [NOTE-20261203-goal-recovery-NO-GO](research/NOTE-20261203-goal-recovery-NO-GO.md): W2 NO_GO → по stop-rule 4 test НЕ запускается/не сожжён; живая торговля запрещена; продолжается W3 forward-сбор (automation `aut_2402af8b…`, 18:44 MSK будни, старт 2026-12-04); следующий research-цикл — на всех доступных данных (ADR-0022/0023/0024, W3 — фоном, не гейт).** Медимы W0-цикла — STATE §4 «Медиум VER-20261203-004»; TRIALS дополнен закрытием. **Merge в main выполнен 2026-12-04 (fast-forward `03e7cfc..6a46061`, pytest 935 passed exit 0, pushed).**

19. ✅ **PLAN-20261204 «no-wait» (ADR-0023) — ЦИКЛ ЗАКРЫТ честным NO_GO (2026-12-05, `wip/no-wait-options`).** Цель/риск/сплит/геометрия не менялись; W3 forward-сбор идёт фоном (не гейт).
    - **Шаг 1 (судья v2 + кластерный канал) принят (2026-12-04):** `--cluster-map`/`--cluster-calendar` (contract_id→семейство, exact+longest-prefix, `MA*→MMI`), W2-пере-прогон val threshold p_raw: as-is rate 2.88/мес (n=27, prec 0.2963) → calendar rate 7.89/мес (n=74, prec 0.2703, EV −0.364R); NO_GO W2 не изменился; pytest 967.
    - **Шаг 2 (T-01/02 — данные, фичи, гейт):** опционный лейк ISS 2019–2026 полный — 13/13 семейств × 1962/1962 дн, физический лейк **24 361 348 строк** (`RUN-20261204-142502-dbebb05`, sha `bce5f2fc…`; `run.json rows_total=3 474 934` = resume-кредит последней инвокации LK/CR/NA/SF — MED-doc, VER-20261204-003); identity полная 401 314 SECID (`RUN-20261204-IDENT-ALL`, sha `53bf6720…`, decoder_mismatch 0, 16 «none» — десятичные страйки SILV, документировано); **O_*** 22 фичи (`RUN-20261205-OALL`, sha `dbe82445…`, coverage **0.8226**, 0 дроп, MMI/PD/PT=0 % — опционов нет); **F5** 182 = 160 F4 + 22 O_* (`RUN-20261205-F5ALL`, sha `a64bf55b…`, 0 дроп, split 17 512/4 224/4 144). **Lift-гейт T-02 — REJECTED long+short** (`reports/w1-O-long-W1-O-ALL-long.{json,md}`, `reports/w1-O-short-O-short-W1-O-ALL-short.{json,md}`): long max устойчивый **1.126 < 1.20** (n≥300), max-cell null p 0.052 (лиф 1.267 @ n=138 <300, wfcv 2/5 — артефакт МС); short max 1.09, max-cell null p 0.859.
    - **Шаг 3 (T-03 — TCN на F5):** `RUN-20261205-D5tcn-F5` (525 с, 5 сидов [7,11,15,19,23], params 371 213, conformal q 0.6319/25 rejected, p_std 4e-5) → **NO_GO** (`precision_below_min_precision`); судья v2 val (threshold, p_raw, cluster-calendar 15): prec@74 **0.2973** < base 0.3664 < random **0.3703±0.048**, **EV −0.235R** (c_R_cash), AUC-PR 0.3699 ≈ F4 0.3718 → **ΔF5−F4≈0, O_* не добавила ранжирующей информации** (lift 0.81x vs base); per-seed prec 0.270–0.351.
    - **Шаг 4 (T-04 — стоп) сработал:** lift<1.20 подтверждён на всех уровнях (блок, модель, ΔF5≈F4) → **stop-rule 4: test НЕ запускается/не сожжён**; ceiling-отчёт `reports/ceiling-OPTIONS-NO-GO.md`; живая торговля запрещена.
    - Артефакты: EXP-20261204-002 (данные + гейт), EXP-20261204-003 (D5-TCN), [options-o-block.md](architecture/options-o-block.md), TRIALS T-20261204-01..04 закрыты, pytest **997 passed exit 0**, **VER-20261204-003 — ЗАКРЫТ 6/6 PASS, merged в main (fast-forward)**.
    - **Вывод цикла:** опционная дневная информация ISS (O_* → F5) не содержит сигнала сверх F4; следующий research-цикл — на всех доступных данных (W3 forward-сбор ADR-0022 — фоном, не гейт; ADR-0023/0024).

20. ✅ **PLAN-20261205-first-passage (P0+P1) — реализован, verification 3×2 ЗАКРЫТ 6/6 PASS, запушен на `wip/touch-grid` (не `main`) (2026-12-05).** Цель/риск/сплит/тест не менялись; W3-сбор фоном.
    - **P0 судья (`eval_harness.py`):** (a) удержание из `t1_ts` (`--holding-ts-col`, dense-rank `day∪t1_date`, fallback плоский `H` — back-compat байт-идентичен); (b) fail-fast дегенеративного пер-сидового `p_std<1e-4`; (c) day-block bootstrap CI (B=2000, seed 20261205) для precision@k/EV_net. `tests/test_eval_harness.py` 39.
    - **P1 движок (`first_passage.py` + `build_touch_grid.py` + `geometry_econ.py`):** непрерывный first-passage по полному front-календарю: `T_profit[k_tp]`/`T_loss[k_sl]`, per-H адмиссия (`_span_reason` для каждого H), решётка **8×12×6=576**, экономика клетки (train+val, гейты `throughput≥7.5 ∧ c_R_median≤0.10`, underpowered n<300, block-CI по дням).
    - **Прогон `RUN-20261205-touchgrid1`:** population **57 526** (front dedup 28 763×2 после дропа 80 NaN-secid; план «57 538/28 769» исправлен — A2/A3), pool rows 56 052 (522 контракта/16 assets), segment {train 37 304, val 9 420, test 9 328}, pool sha `c27a2f9e…`; **контроль (1.0,1.65,30): 25 880/25 880 y, barrier 0 mismatch, base 0.372179, control_ok=True**.
    - **Экономика 576:** gate_ok **278**, underpowered 0; контроль-ячейка train+val base_cost_ok 0.367936, thr 10.87/мес, EV@measured −0.0548, EV@0.70 +0.7983, req_lift 1.9025. **Честная карта (уточнено A4/A5):** лучшее gate_ok EV −0.0125 в шуме (CI ∋ 0), только 8/278 пересекают 0 на уровне CI → **«consistent with no positive edge at measured base»**; 10 ячеек с точечной EV>0 — вне гейта и в шуме (+0.0370 @0.75/3.0/60); 1.85× (ADR-0020) достижим узко (связывает EV/payoff, не lift); стресс fee×1.5/slip×2 убивает top-ячейку; **test не читался/не сожгён**.
    - pytest **1025 passed exit 0**; EXP-20261205-001, TRIALS T-20261205-01..07 закрыты, журнал, **VER-20261205-001 — ЗАКРЫТ 6/6 PASS** (A1, A2, A3, A4, A5, A6; A6-SCM-блокер устранён коммитом на `wip/touch-grid`); **commit+push на `wip/touch-grid`**. Дальше — по PLAN-20261204 «no-wait» (research на всех доступных данных, W3-сбор ADR-0022 фоном, не гейт; ADR-0023/0024); карта экономики — вход для будущего выбора геометрии.

21. 🔄 **no-idle (ADR-0024) — 4 подзадачи на `wip/no-idle` (2026-12-05): calendar-fallback (Sub-1) + ADR-0024/чистка фраз (Sub-2) закрыты; T0.3 oracle-headroom (Sub-3) + I1 Q_*/M-ablation (Sub-4) измерены, вердикты закрыты.** Цель/риск/сплит/геометрия не менялись; W3-сбор фоном, не гейт; **test не читался**.
    - **Sub-1 — retry+fallback торгового календаря (готово, вердикт рабочий):** `forward_collect.py` — `TradingCalendar` (frozenset+coverage, fail-fast вне покрытия), `_discover_daily_root` (новейший RUN-*/daily из `moex_iss_v3`), `build_local_calendar` (union TRADEDATE, 2003 даты, coverage 2019-01-03…2026-12-01), `make_trading_day_checker` (weekend fast-path, ISS с retry, `DataError`→fallback на локальный календарь, ленивая сборка при 1-м отказе ISS; без fallback — прежний `DataError` fail-fast). Живая проверка: внутри coverage sanity совпал, вне — DataError (fail-fast OK). `configs/forward_collect.yaml` + `scripts/collect_orderbook.py` wiring; `tests/test_forward_collect.py` +6 → **37 passed** (см. журнал).
    - **Sub-2 — ADR-0024 (принято, в STATE §6) + чистка фраз «только на новых данных/ждём/~130»** в STATE.md (4 правки), TRIALS.md (3), EXP-20261203-009, EXP-20261204-003, EXP-20261205-001; grep-проверка — остались только корректные отрицания ADR-0023 и числовые план-ожидания.
    - **Sub-3 — T0.3 oracle-headroom (измерено, EXP-20261205-002 §3.2):** `p_raw=p_calibrated=y` в W2-фрейме → судья val threshold @≤10/мес: **precision@74 = 0.9324 (Wilson LB 0.851), rate 7.9/мес; always_long 0.366, random 0.370±0.048; AUC-PR 1.0; EV +1.411R**. forced_k идентичен (ёмкость портфеля 74). Oracle `data/processed/oracle/v1/oracle-headroom.parquet` (sha `CC962277…`), отчёты `reports/eval-oracle-headroom-F4-val-{thr,fk}-val.{json,md}`. **Чтение: стена — в информации фич (реальный W2: prec 0.270–0.296), не в протоколе; hit≥0.70 ёмкостно достижим.**
    - **Sub-4 — I1: блок Q_* (17 1m-структурных фич) + M_* grid-rebuild → pre-reg T-20261205-08/09 (TRIALS.md ДО прогона) → ОБА REJECTED (EXP-20261205-002):**
      - `src/nn_robot/data/features_q.py` + `scripts/build_q_features.py` + `configs/features_q.yaml` + `tests/test_features_q.py` (8) → **Q/v1** 12 940×17 (sha `da172f42c20f…`, coverage **0.9698**), **M/grid** 12 940×49 (sha `26ab5ef4bf2f…`); байт-детерминизм повтором 0 mismatch; 420 контрактов, 25.3M бар-строк.
      - **Q_* REJECTED:** long max `q_vol_of_vol|lo` lift **1.127** (n 448, p 0.015, WFCV 5/5), short max `q_vol_first30_share|hi` **1.092** (n 1255, p 0.006, WFCV 2/5) — ни одна ячейка @n≥300 не даёт lift ≥ 1.20.
      - **M_* grid REJECTED:** long max `close_loc_ma21|hi` lift **1.199** (n 1208, p 0.001, WFCV 4/5 — «на волосок», только lift-бит не сходится), short max `open_range_break_ma21|mid` **1.189** (n 1396, p 0.001, WFCV 4/5).
      - **Ablation: M_* > Q_*** (max lift 1.199 vs 1.127 long) — Q_* комплементарных структурных 1m-фич выше существующего M_* не даёт; **1m-канал (G4+M_*+Q_*) исчерпан, до требуемого 1.85x (ADR-0020) далеко**; test не читался; max-cell null: Q long 0.023 / M long 0.026 / M short 0.007 (блок-следы значимы, лифт-гейт решает).
    - **Дальше (конкретные T-ID, research на всех доступных данных):**
      - **I5** — вселенная/полная daily-кривая (SETTLEPRICE/WAPRICE/NUMTRADES/OPENPOSITION до и вне front; term-structure/ко-варная структура из v3-лейка `moex_iss_v3`, 526 непустых контрактов) — следующий информационный блок за ежедневными (Q_*/M_* не прошли).
      - **I2** — 1m-последовательности как ПРИЗНАКИ окна D (rolling-моменты/распределение баров по кластерам внутри дня, end-of-day фиксация 16:05) — не surface-агрегаты (исчерпаны), а векторные эмбеддинги окна для TCN/D2-потока.
      - **W2-execution-readiness** (параллельно, CPU/доки): execution-адаптер, paper/shadow, runbooks (start/stop/kill/reconcile/rollback), мониторинг — строить впрок для будущего кандидата; не гейтится до PASS test.
    - **Verification 3×2: Sub-1/Sub-4 — артефакты материальны → задача на полный 3×2 зарегистрирована перед merge в `main`** (сейчас — `wip/no-idle`, не `main`; RULES §10).


## §5а. Цикл «lift-1.6» (2026-12-06)

> Источник: `docs/STATE.md:1200-1340` (git `4f86c04`).

## 5а. Действующий цикл (2026-12-06): «lift-1.6» — [PLAN-20261206](research/PLAN-20261206-lift-program.md)

**Куда идём (числа, не мнения):** карта 576 геометрий даёт `max EV = +0.037R` (+0.37 %/квартал) и
`F = base·(1+b_net) = 0.935` (рабочая область) … `0.988` (H=60) ⇒ **`EV_R = L·F − 1 ≈ L − 1`**; требуемый
`L* = (1 + 7.5/N)/F` = **1.79–1.86× @10/мес, 1.61–1.68× @13, 1.40–1.46× @20, 1.28–1.33× @30**.
При R:R 1.65 денежная цель при N=20–30 = **hit 0.487–0.535** (0.70 — артефакт капа 10/мес). Цель не меняется.

**Ред. 2 — перепроверено и исправлено** (`scripts/diag_side_potential.py`, `scripts/diag_target_stats.py`,
`tests/test_target_stats.py` **7 passed**):

- **Сторона:** хотя бы одна сторона выигрывает в **73.98 %** asset-day (`both-win 0.0000`, `neither 0.2602`) ⇒
  потолок стороны **2.00×** от pooled (0.3699), а не «1.11–1.65×». Нужная точность выбора: **0.60 / 0.65 /
  0.725 / 0.80** для L = 1.20 / 1.30 / 1.45 / 1.60. Дисперсия `d_y` объясняется «днём» лишь на **22.3 %**
  ⇒ задача по активам, не «режим рынка».
- **Статическая сторона мёртва:** «сторона на актив по train» на val = **1.008×**; expanding-window PIT
  (2020–2025, 9 628 строк) = **0.998×** ⇒ работает только динамическая компонента (W2 — полноценная волна).
- **Исправлена ошибка ред. 1:** tier-2 `EV ≥ 0.577R` соответствовал N=13; правильный критерий — **`EV ≥ 7.5/N`**
  (0.375R @N=20, 0.25R @N=30); метки W4 — **29.8M** (25 880 × 1152), не 14.9M.

**Цель не меняется**, меняется представление сигнала и траектория. Диагностика:
`.\scripts\run.ps1 scripts\diag_target_stats.py` (+ `tests/test_target_stats.py`).

1. **W1 (0.5–1 д)** — `scripts/lift_ladder.py` + `reports/lift-ledger.md`: единая величина `L` (CI по дням),
   `EV = L·F − 1`, требуемый `L` по N, остаток пути в R и %/квартал. Санити: воспроизводит `max EV +0.037R`
   и `min money-lift 1.388` из `touch-grid-…-econ.json`.
2. **W2 (3–4 д, T-20261206-01/02)** — `side.parquet` (**10 883 пары**) + `features_drift.py` (12–18 PIT-фич:
   наклон кривой front/next/3rd, carry_rank, momentum 5/21/63 в ATR, vol-adj trend, кросс-моментум,
   ставка/курс-прокси, `days_to_expiry`, позиция в 21-дневном коридоре). Гейт: **`accuracy ≥ 0.62`
   (CI LB ≥ 0.56), `L_side ≥ 1.20×`**, WFCV ≥ 4/5, perm-null внутри дня p ≤ 0.05, ≥5/7 лет,
   `EV_net > 0` @ rate ≥ 7.5/мес, stress ×1.5 > 0. Baseline #0 (не повторять): 1.008× / 0.998×.
3. **W3 (3–4 д, T-20261206-03)** — риск-нейтральная `q_rn = P(TP раньше SL)` из опционной поверхности
   (24.36M строк лейка, Breeden–Litzenberger / смесь логнормалей + Монте-Карло на GPU): калибровка `y` vs
   `q_rn`, премия `y − q_rn`, селекция по терцилю (verbatim W1-гейт). Это «чужая модель», а не переработка
   агрегатов (`O_*` был про фичи, не про меру).
4. **W4 (4–6 д, T-20261206-04)** — плотная решётка как супервизия: **29.8M меток** (25 880 строк × 576
   геометрий × 2 стороны) + квантильные головы по `r_multiple`, решение `argmax EV̂` по решётке = геометрия
   на строку.
5. **W5 (3–5 д, T-20261206-05)** — лог-сигнатуры пути (ур. 2–3) с null «перемешать приращения внутри дня».
6. **W6 (3–5 д, T-20261206-06)** — meta-labeling на отобранной популяции + EV-ранжированный портфель под
   лимиты + capacity (`dd_envelope.py` для N ∈ {8,13,20,30} и слотов {3,4,6}; замер: 3 слота/hold 5.8 д →
   **8/мес** ⇒ для N=20–30 нужен hold ≤ 3 д или ADR владельца). tier-1 (ADR-0025) → paper;
   tier-2: **`EV ≥ 7.5/N`** (0.375R @N=20, 0.25R @N=30 ⇔ hit 0.535/0.487 при R:R 1.65) → один test.

**Git (обязательно):** ветка `wip/lift-program`; коммит = волна (код+тесты+отчёты+EXP/MDL/TRIALS+STATE+journal+
строка леджера), push после каждой волны, тег `lift-W<n>-done`; провал тоже коммитится; при исчерпании контекста —
сначала commit+push. Промпт исполнителю: [PROMPT-20261206](research/PROMPT-20261206-lift-program.md).

**W1 (lift-ladder + леджджер) — ЗАВЕРШЕН (2026-12-06, verification 2/2 PASS, тег `lift-W1-done`):**
`src/nn_robot/backtest/lift_ladder.py` (EV = L·F − 1, L* = (1+7.5/N)/F, остаток в R и %/кв, сторона:
`side_ceiling`/`side_lift_from_accuracy`/`required_side_accuracy`, `cell_measured_lift` guard F>1, леджджер
`validate_ledger_row`/`add_ledger_row`), `scripts/lift_ladder.py` (CLI, sanity 5 якорей fail-fast →
`reports/lift-ledger.{md,json}` + снапшот `reports/lift-ladder-<run-id>.*`), `tests/test_lift_ladder.py`
**17 passed**. Якоря (все OK): `max_ev_all +0.0370`, `min_money_lift 1.3876`, `fairness 0.9350`,
`n_pairs 10 883`, `either 0.7398`, `pooled 0.3699`; детерминизм ×2 байт-идентичен (json+md). Леджджер — с 6
baseline-строками (измеренные факты PLAN §0.4/§0.5; EV не выдуман). A1 (репро с нуля: pyarrow-пересчёт
10 883/0.7398/0.3699, 2 057 test-строк исключено per side, `scripts:46/159`) и A2 (code-review, математика
самосогласована с `target_stats`, фабрикаций нет) — оба **PASS**; LOW L1 (guard F>1)/L2 (dead-code)/L5
(assert y∈{0,1}+тесты) устранены в коммите, L3/L4 приняты задокументированно. test не читался/не сжигался.

**W2 (динамический side-selector) — ЗАВЕРШЕН честным FAIL (2026-12-06, T-20261206-02, verification 2/2 A1+A2 — тикет VER-20261206-001):**
`side_labels.py` → `side.parquet` (**10 883 пары**, sha `1130b021…`) + `features_drift.py` (**18 PIT-фич ≤ D−1**, sha `7aaad14a…`) + `side_selector.py` (WFCV purged 7/purge30/embargo5, Platt на OOF, within-day null 999, max-cell 199, day-block CI, year-таблица OOF/holdout) + `train_side_selector.py` (CLI: канонический судья v2 subprocess `--score p_raw` threshold cap 10/мес `c_R≤0.10` `--holding-ts-col t1_ts` cluster=family, stress ×1.5/×2, PIT-assert `day ≤ 2025-09-26`). **Исправлен материальный баг моста к судье: `day` обязан быть `datetime64[ns]`** (строковый day в pandas≥3 → `datetime64[us]` asi8 1.7e15 vs `t1_ts` ns 1.7e18 → `_union_day_rank` разномасштабные ранги → 3 слота портфеля занимались на 1-й день val, rate 0.32/мес; все канонические predictions прошлых волн хранят ns-day; фикс — нормализация в `build_side_predictions` + регрессионный тест). **Прогон `W2SIDE3` (GPU, канон): GATE FAIL (partial=False).** acc **0.5042** (95 % day-CI [0.468, 0.542], n 1557) < 0.62, CI LB 0.468 < 0.56 → **L_side 1.0083 < 1.20**; WFCV 1/6 фолдов > 0.55 ([0.495,0.502,0.432,0.507,0.569,0.525]); within-day null p **1.000** (null_std 0.0 — решение константно); max-cell null p 0.005 (GD 0.773, бонус); by-year 1/7 лет > 0.55; **судья EV −0.2429R (CI [−0.466,+0.019])**, rate 9.91/мес, stress ×1.5 −0.1428R/×2 −0.0249R; judge precision **0.2903 < random 0.3355±0.031 < always_long 0.3402** → top-k по p_raw анти-отбирает. **Модель вырождена:** весь val `p_raw > 0.5` (min 0.500014) → решение ≡ всегда long; даже raw-`p_raw` не даёт ни одного short → acc = P(longwin|dy), измерено честно (не артефакт калибровки). Gradient-check (добавлен в отчёт): spearman(p_raw, longwin|dy) **+0.0337**, roc_auc **0.5194** — сигнала нет. Абляция `--with-asset` (33 фичи, `W2SIDE3A`): roc_auc 0.5149 — статический приор не помогает. Правило-бейзлайн sign(carry)×sign(trend): acc 0.4583 (coverage 29.5 %). **Детерминизм байт-идентичен** (`W2SIDE3R`, predictions sha `39c20f83…` — 3 независимых GPU-прогона). **Вывод: аккуратно подтверждает мёртвую статическую сторону (1.008×/0.998×) — динамической компоненты в daily-приорах нет; acc < 0.56 → не тянет даже partial-PASS → не фича для стека W4/W6; это не дефект протокола/судьи (oracle 0.9324 @ 7.9/мес — потолок достижим, стена — информация фич).** EXP-20261206-002, MDL-20261206-001, строка леджера **FAIL** (L 1.008, EV −0.243R), pytest **1152 passed exit 0**, test не читался/не сжигался. **Verification VER-20261206-001 2/2 PASS (A1+A2):** A1 — байт-репро `39c20f83…` + все числа гейта совпали (36-точечная сверка, ~28/28 ок), `day=datetime64[ns]` подтверждён чтением; A2 — слепое ревью, утечек/PIT 0, математика честна, 3 LOW: LOW-1 `cuda_available_xgb` fallback fail-fast **исправлен** (fail-closed False + 2 теста, 48 passed), LOW-2 (граничный 2024 в year-диагностике) и LOW-3 (in-sample Platt в train-year acc) приняты документально (числа не меняют). doc-fix по A1: stress ×2 канона = **−0.0249R** (не −0.3243 — это ×1.5 абляции W2SIDE3A); оба < 0, вердикт FAIL не меняется. **Следующее — W3 (T-20261206-03): риск-нейтральная `q_rn = P(TP раньше SL)` из опционной поверхности (24.36M строк лейка `RUN-20261204-142502-dbebb05`, Breeden–Litzenberger / смесь логнормалей + Монте-Карло на GPU) — калибровка `y` vs `q_rn`, премия `y − q_rn`, селекция по терцилю (verbatim W1-гейт); это «чужая модель» (мера), не агрегаты `O_*`.**

**W3 (T-20261206-03) — ЗАВЕРШЕН честным FAIL (2026-12-06, verification 2/2 A1+A2 — тикет VER-20261206-002):**
метод зафиксирован в TRIALS ДО прогона; `rn_density.py`/`implied_passage.py`/`build_rn.py`/`configs/rn.yaml`/`rn_tests.py`
(+28+16 тестов). **Блок `RN/v1/rn.parquet`: 12 940 × (q_rn_long, q_rn_short, q_rn_ratio), 0 дроп, coverage 0.8226
(= O_*), byte-детерминизм ×2 sha `ab30ec830d47…`** (прогоны `RUN-20261206-rn1/rn2`, MC 20k seed 20261206;
mixture 22 188 / single 840). **Гейты (кан `rn1b`, метрики байт-идентичны `rn1b-repro`):** (a) **FAIL** — Brier
skill **−0.0205** (q_rn хуже константного прогноза; slope +0.154 слабый), n 1741; (c) **FAIL** —
`block_accepted=false` long+short, лучший лифт **q_rn_ratio mid 1.080** (p 0.019, WFCV 4/5) / q_rn_long hi 1.073
(p 0.017) ≪ 1.20, **max-cell null 0.07/0.452** (МС объясняет точечные p); **ΔL vs W2 +0.072 < 0.10**; (4) **FAIL**
— acc **0.4988** (CI [0.4715, 0.5262]), within-day p 0.495; (b) премия long mean +0.068 (медиана −0.269) — без
ранжирующей силы. **Материальные фиксы волны (измерение): GPU-баг MC (CPU-параметры vs CUDA-`e` → RuntimeError,
фикс + регрессия) и NaN в `calibration_stats` (непокрытые пары портили Brier → попарный отброс + 2 регрессии);
первый прогон `rn1` помечен артефакт-баг; whitelist `w1_lift_harness |RN`.** **Вердикт: опционная мера q_rn
не добавляет информации (согласуется с мёртвым O_*: стена — в ISS-surfase-информации, не «мера vs агрегаты»);
oracle-потолок T0.3 не трогает; это не дефект протокола.** Леджер: строка FAIL (L 1.080, skill −0.0205);
EXP-20261206-003, TRIALS T-20261206-03 → выполнено (FAIL); pytest **1198 passed exit 0**; test не читался/не
сжигался; цель/риск/сплит не менялись. **Следующее — W4 (T-20261206-04): плотная решётка как супервизия
(29.8M меток 25 880×576×2, квантильные головы, `argmax EV̂`), гейт L ≥ 1.25× или ΔL ≥ +0.12 поверх W2+W3,
EV_ci ∌ 0, stress ×1.5 > 0, дефлейтинг N=576+ — GPU одна очередь.**
**Волна закрыта (2026-12-06): commit `a36f747` + push + тег `lift-W3-done` на `wip/lift-program` (a36f747).**
2 MATERIAL дефекта A2 исправлены + 3 регресс-теста (smoke больше не пишет в канонический `RN/v1` через
`resolve_out_root`; `rn_tests.w1_json_path` теперь находит JSON-отчёт harness'а — `(c)`-гейт реально
исполняется, `status: run`, числа сохранились); **A2-rerun (слепое ревью фиксов) PASS**, полный pytest
**1201 passed exit 0**, test не читался. W4 — **ЗАВЕРШЕН честным FAIL (2026-12-06, verification 2/2 A1+A2 — тикет VER-20261206-003)**:
метод заморожен в TRIALS (блок W4), вход `pool.parquet`/`econ`/F4 подтверждены; разбито на 2 параллельных субагента
(Build `multigeom_v1` + harness; SpecAudit red-team design до GPU). SpecAudit до прогона → **5 MATERIAL-дефектов
контракта** (двойной счёт издержек в EV̂; несравнимость p̂ между клетками; judge-bridge без t1_ts/c_R; отсутствие
adm-гейта; база ΔL на чужих вселенных) → TRIALS W4 §1–9 переписан. **Material-фикс гейт-математики (pre-canonical):**
старое `dL = L − raw_ctrl_rate` (единичный микс → +0.578 тривиально) → **ΔL в ×-единицах на ТЕХ ЖЕ выбранных
судьёй строках** (`prec_ctrl_same` = mean frozen 1.0/1.65/30 `y_control` по его же сделкам; `ΔL=(precision−prec_ctrl_same)/base`);
`y_control` добавлена в `build_predictions` (+ фикс отбрасывания колонки возвращаемым селектором, найден поведенческим
probe; регрессия). Прямой `judge_metrics` == CLI (`_assert_close`); pytest **1218 passed exit 0**. **Канон
`RUN-20261206-w4canon` (GPU) + репро `w4canon2` (pred sha `161cc9c8…` / eval `36309b20…` байт-идентичны):** WFCV
PR-AUC (контроль-клетка) 0.3717–0.3777 (7/7), judge precision **0.3704** (CI [0.2592,0.5000], n=81, 8.63/мес),
AUC-PR 0.3069, EV +0.0425 (CI [−0.380,+0.507]); `base_always_long` 0.3790, `control_base` 0.3664, **`prec_ctrl_same`
0.3704 → L 0.9772, L_ctrl 0.9772, ΔL +0.0000**; stress ×1.5 −0.1546/×2 −0.0669; deflated E[max|null] 0.1959 →
**гейт FAIL (L<1.25 ∧ ΔL<0.12 ∧ EV_ci ∌ 0 ∧ stress<0)** — argmax-выбор геометрии из 576 клеток НЕ даёт лифта над
frozen-контролем на тех же сделках; модель ≈ случай (precision ≈ base ≈ control); стена в информации фич (как
W2/W3/P9), не в форм-факторе супервизии. EXP-20261206-004, MDL-20261206-002, леджджер-строка FAIL; test не
читался/не сжигался (0 test-строк, day max 2025-09-25). **Следующее — W5 (T-20261206-05, лог-сигнатуры пути)
→ W6 (T-20261206-06, meta + EV-портфель + capacity).**

**W5 — ЗАВЕРШЕН честным FAIL (2026-12-06, T-20261206-05, verification 2/2 PASS — тикет VER-20261206-004):**
метод заморожен в TRIALS ДО прогона; `features_signature.py`/`build_signature_features.py`/`sig_v1.py`/
`train_w5.py` (+19+16+17 тестов). SG-блок `SG/v1`: 12 940×30 (27 SG + `sg_na`), sha `6601b328…`, coverage
0.9698 (MMI 0.0247), 21 null-реплики (перестановка внутридневных приращений, level-1 инвариант). **4 фикса
harness (регрессии):** thin-day guard; shuffle prefix collision; CUDA-проверка xgboost 3.4.1 (`cuda_available_xgb`
из `gbdt_v2`, тот же фикс `side_selector.py`); merge collision label/F4 (`drop_label_collisions`) + фикс судьи
`eval_harness.py` (dtype bool/int64). pytest **1279 passed exit 0**. **Канон `RUN-20261206-w5canon` (GPU) +
репро `w5canon-repro` — байт-идентичны** (pred sha `63b8fcd5…`/`6d9e61a6…`, eval-json `4FEA25B5…`): судья v2
val threshold кап 10/мес c_R≤0.10 t1_ts — base 0.3400, **L_A 0.9488 / L_B 1.0437, ΔL +0.0949 (≥+0.07 ✅)**,
prec 0.3548, rate 9.91/мес, **EV −0.0913R** (CI [−0.366,+0.194] ∋ 0), AUC-PR A 0.3802 / B 0.3779,
stress ×1.5 −0.1826 / ×2 −0.0256, random 0.3441±0.0282; **null_p 0.1364 ❌** (2/21 реплик ≥ B), **WFCV 2/6 ❌** →
**GATE FAIL**. Fold-level paired-bootstrap: mean(B−A) −0.0043, CI [−0.0091,−0.0001], P(>0)=0.023 → **B значимо
ХУЖЕ A по фолдам**. Вывод: «форма пути» (лог-сигнатура) информационно пуста — неотличима от shuffle-null и
fold-хуже; кумулятивно с W2/W3/W4 стена в информации фич, не в форм-факторе сигнала. EXP-20261206-005,
MDL-20261206-003, леджджер-строка `sig-path` FAIL (L 1.0437, null_p 0.136, wfcv 2/6, EV −0.091R); test не
читался/не сжигался (0 test-строк); цель/риск/сплит/геометрия не менялись; живая торговля запрещена.
**Следующее — W6 (T-20261206-06, meta-labeling) → commit+push+tag `lift-W5-done` на `wip/lift-program`.**

**W6 — ЗАВЕРШЕН честным FAIL (degenerate funnel) (2026-12-06, T-20261206-06, verification 2/2 PASS — VER-20261206-005; тег `lift-W6-done`):**
метод заморожен в TRIALS ДО прогона (SpecAudit M1–M3 + 2 MEDs); `meta_portfolio_v1.py`/`train_w6.py`/
`configs/train_w6.yaml` (+18+11 тестов): frozen primary = W5 arm-B (sha `6d9e61a6…`), воронка `p_raw ≥ q_train`
(15 сделок/мес, PIT), meta XGB CUDA, purged WFCV 7/7/5/≥6, изотоника по 4 кластер-квартилям, conformal α=0.10,
EV̂ = p̂·E[r|1]−(1−p̂)·|E[r|0]|−c_R_cash, судья v2 threshold cap 10/мес c_R≤0.10 t1_ts N∈{8,13,20,30}, M1
(`EV ≥ 7.5/N_realized`) / M2 (rate реализованный) / M3 (n≥100 жёстко), capacity dd_envelope слоты {3,4,6}.
**Дегенеративная воронка (главный результат, измерение):** frozen primary in-sample на train — spearman
(p_raw,y) **train 0.8287 / val 0.0252**; `q_train 0.826058 > val p_raw max 0.8122` → **0 val-строк**; избранный
train **610/610 `y=1`** (single-class → XGB `ValueError`) → дегенеративный путь `_degenerate_report` (честный
FAIL с диагностикой воронки, пустой портфель + empty-schema judge-frame). **Канон `RUN-20261206-w6canon` +
репро `-repro` — байт-идентичны** (pred sha `C70A0826…`, все отчётные блоки, capacity p5 @N30
−1.4837/−1.5233/−1.5751 %). **Гейт FAIL по конструкции:** controls.pass=false, M3 `n=0<100`, base 0.3400;
capacity s2 PASS во всех слотах (DD не связывает — связывает информация). Вердикт: мета-слой неоцениваем;
кумулятивно с W2/W3/W4/W5 — **стена в информации фич** (oracle T0.3 0.9324 — потолок достижим). EXP-20261206-006,
MDL-20261206-004, леджджер 2 строки `meta-portfolio` FAIL; pytest **1308 passed exit 0**; test не читался/не
сжигался (0 test-строк); цель/риск/сплит/геометрия не менялись; frozen-входы (labels/F4/SG/W5-preds) не тронуты;
живая торговля запрещена. **Итог лифт-программы PLAN-20261206: W1–W6 все FAIL (леджер) — информационные
источники в доступных данных исчерпаны; следующее — сводка владельцу + развилка (пере-таргет / другой класс
сделки / orderbook+I2 в paper — ADR-0022 фоном, не гейт); паузы нет (ADR-0024).**


## §8. PLAN-20261205-target-recovery (закрыт NO_GO)

> Источник: `docs/STATE.md:1379-1618` (git `4f86c04`).

## 8. PLAN-20261205-target-recovery — как выйти из цикла NO_GO (предложение, 2026-12-05)

**Статус:** **W0 выполнен честно, оба кандидата tier-1 FAIL + S2 PASS; commit на `wip/target-recovery` (2026-12-05); полный 3×2 пре-merge verification зарегистрирован (см. §4).** Сводка — [reports/edgebank-W0-20261205.md](../reports/edgebank-W0-20261205.md).
Документы: [план](research/PLAN-20261205-target-recovery.md) ·
[промпт W0](research/PROMPT-20261205-W0-goal-distance.md) · TRIALS T-20261205-10..15.
**Перепроверено 2026-12-05 (вторая итерация):** числа подтверждены независимым путём (из полей
`ev_at_measured_p`/`returns_quarter_pct`) → **1.7822 / 1.3876 / 1.8514**, и **0 из 278** клеток
с положительным кварталом (max −0.126); 3 поправки внесены — см. §8-исправления ниже.

- **Диагноз в одном числе:** по 278 gate_ok клеткам карты `touch-grid` цель `9 %/кв` при риске 0.4 %
  требует лифта **≥ 1.782× при капе ≤10 сделок/мес** (пол 1.78× — геометрию не обмануть) и
  **≥ 1.388× при снятии капа** (ёмкость 28.8/мес); frozen-клетка даёт 1.851× (сходится с ADR-0020).
  Факт: блоки ≤ 1.199× (M_* `close_loc_ma21|hi`, n 1208, p 0.001, WFCV 4/5), модели **0.81×** на
  актуальной геометрии (на legacy F3 — 0.70–1.41× при требуемых 6.31×), oracle 0.932 @ 7.9/мес →
  **недостача ≈1.5× лифта**, и она не в протоколе/мощности, а в информации.
- **Найдена положительная клетка:** `M_* close_loc_ma21|hi` (long, база 0.4321 vs global 0.3604) при
  frozen `b_net` 1.569 → **EV +0.11R** ≈ 1.4 %/кв ≈ 5.7 %/год; отклонена только битом `1.199 < 1.200`.
- **Решения:** S1 edge-bank (судья v2 на этой клетке, вариации A/B → tier-1/paper); S2 снять кап
  частоты (ADR-0025: 1.78× → 1.32–1.45×) — **условно**, только если DD-оболочка W0.4 даёт 5-й
  процентиль месяца ≥ −3 % (iid-оценка 0.4 %, но 14.5 % при 3 позициях в одну сторону и 31 % при
  полной корреляции); S3 относительная стоимость — спред front/next, **лейбл-пространство ни разу
  не строилось**; S4 `W_*` глобальные макро (Brent/DXY/UST10/VIX/S&P — не проверялись);
  S5 kill-criteria и `ceiling-TARGET-2026.md` вместо тредмилла.
- **Исправления после перепроверки:** (1) «модели 0.81–0.95×» → 0.81× (актуальная) / 0.70–1.41×
  (legacy); (2) «DD safe при N=30» → только по iid, отсюда обязательный W0.4/T-15; (3) промпт
  первой версии опирался на W2-фрейм без колонки `side` → сборка edge-bank теперь от long-лейблов
  (`labels_v2/RUN-20261203-W02lab-1/long`, 420 файлов, 12 940 строк, `c_R` нет) + `mgrid`
  через `attach_costs_to_labels`; добавлено `--holding-ts-col t1_ts`.
- **W0 выполнен (2026-12-05, `wip/target-recovery`, commit + push; полный 3×2 пре-merge verification зарегистрирован в §4):**
  - **W0.1** `scripts/goal_distance.py` (13 тестов) + `reports/goal-distance-WR20261205{a,b}.{json,md}`: требуемый lift frozen-клетки **1.8514**, минимум при капе **1.7822**, без капа **1.3876**; **0 из 278** gate_ok клеток с положительным кварталом (max −0.126 %); sha `0f6385dd…`.
  - **W0.2** `scripts/build_edgebank_preds.py` (4 теста): A/B = within-day pct `close_loc_ma21` (B: 0 ниже q2_search=0.5395); sanity байт-совпадает с W1-M (hi lift 1.1991, WFCV 4/5); детерминизм eb1/eb2 подтверждён.
  - **W0.3** судья v2 на val (threshold, кап 10/мес, p_raw, t1_ts, cluster-calendar 15, `ev_basis=c_R`; **чинится судья**: `_union_day_rank` для per-row t1_ts holding, numpy-2 — материальный фикс, учтён в 3×2): **A: prec 0.3548, EV −0.126R, CI [−0.398, +0.159] ∋ 0**; **B: prec 0.2903, EV −0.294R, CI [−0.554, +0.014] ∋ 0** → **оба tier-1 FAIL** (EV-CI покрывает 0; stress ×1.5/×2 EV<0 у обоих). PBO/deflated: B значимо хуже random (precision_z −1.90), A +0.381 (p=0.352).
  - **W0.4** `scripts/dd_envelope.py` (10 тестов): пул 14 634 cost-ok train+val (база 0.367842), честный жадный fill **~8/мес** (N30 8.05 — кап не связывает), payoff net; **S2 PASS: p5 месяца при p=p*(30)=0.4866, N=30 = −1.4753 % ≥ −3 %** (net; gross −1.33 %); determinism sha `fb4539c5…` ×2. Santy mean мес (base,N10) −0.197 vs map −0.238 (объяснимо менее идеалистичным fill).
  - **W0.5** [ADR-0025](decisions/ADR-0025-two-tier-acceptance.md) — **принято** (см. §6).
  - **W0.6** [reports/edgebank-W0-20261205.md](../reports/edgebank-W0-20261205.md) — A/B судья + stress + PBO + DD-таблица + вердикты; pytest **1052 passed exit 0**.
- **Следующий шаг:** A/B кандидаты edge-не подтвердили (честный FAIL, без post-hoc «лучшего»); S2 условие снятия капа для research выполнено. Далее — **I5** (вселенная/полная daily-кривая v3: SETTLEPRICE/WAPRICE/NUMTRADES/OPENPOSITION вне front, term-structure/ко-вар) и **I2** (1m-последовательности окна D как векторные признаки для TCN/D2), W3-сбор фоном; pre-merge 3×2 verification артефактов W0 (STATE §4) — перед merge в `main`; `main` по-прежнему не трогаем, test не читаем.

**PLAN-20261205 — цикл ЗАКРЫТ честным NO_GO по kill-criteria S5 (2026-12-05/06, `wip/target-recovery`).** Статус: W0 (T-10/11/15, commit `10c1aa2`), затем W2 (T-12), W3 (T-14), I5 (T-16) — артефакты на ветке (не `main`), pytest **1089 passed** (подтверждён оркестратором). Итог:
- **W2 спред front/next (T-12, EXP-20261205-005) — NO_GO оба side:** `base_cost_ok` 0.1558/0.1669 ≪ 0.55 (CI [0.127,0.186]/[0.137,0.196]), `throughput` 6.06/6.11 < 7.5, **`c_R_median` 0.658 ≫ 0.10**, `EV@measured` −0.69R/−0.67R, `required_lift` 4.49/4.19; cost-фильтр выживает 2.9 % (629/21 981; доминируют PD/MMI); ATR_спреда med 0.24 % vs round-trip издержки двух ног → **T-13 (лифт-скрин спреда) НЕ запускался** (условен на T-12 PASS; стоп §2-W2.5). `labels_spread/RUN-20261205-235000-daily/{long,short}`, long sha `1c9d45ca…`/short `508d7672…`, детерминизм ×2.
- **W3 `W_*` (T-14, EXP-20261205-003) — REJECTED long+short:** Yahoo v8 (Brent/WTI/DXY/UST10/VIX/S&P/HG/GC; `^VXMT` 404) → `W/v1` 12 фич coverage 1.0 sha `b9d145e8…`; 0/36 проходных; max `w_vix_z252|lo` 1.221@1189 WFCV 2/4; short `w_brn_ret_63|hi` 1.2005@475 WFCV 2/4; max-cell null p 0.001 (блок-след значим, ячейки нет). Внешнее макро не даёт устойчивого лифта.
- **I5 вся кривая (T-16, EXP-20261205-004) — REJECTED long+short:** 24 фичи (1490 контрактов), 12 940, 0 дроп, sha `548d1b97…`; 0/66; max lift @n≥300 1.156/1.164; max-cell null NS 0.115/0.435. Полная кривая не добавила информации сверх S/K.
- **Kill-criteria:** `required/observed = 1.782 / 1.199 ≈ 1.49 > 1.05`; даже по единственной «проходной» мёртвой ячейке B_* 1.270 → 1.40 > 1.05 → **[ceiling-TARGET-2026.md](../reports/ceiling-TARGET-2026.md)** (измеренная оболочка + развилка владельцу: пере-таргет / другой класс сделки / orderbook+I2 в paper). Оставшиеся ходы — только W3 стакан (ADR-0022, фоном, ≈6 мес) и I2 1m-window-эмбеддинги (GPU): это paper/добыча информации, не кандидат-гейт.
- **Цель/риск/сплит/test не менялись; test не читался/не сжигался; frozen labels/F2–F5/oracle не тронуты; живая торговля запрещена.** Пре-merge 3×2: **VER-20261205-002** (W0) + **VER-20261205-003** (W2/W3/I5) зарегистрированы (§4), волны — после интеграционного коммита этого батча. Commit+push на `wip/target-recovery` (не `main`).


---

### PLAN-20261206b — «декомпозиция решения» (предложен 2026-12-06; ветка `wip/decomposition`)

- **Контекст:** lift-программа W1–W6 закрыта всеми FAIL (леджер: 6 волн, 0 кандидатов; стена — в
  информации). Новый цикл меняет **постановку**, а не только признаки:
  [PLAN-20261206b-decomposition](research/PLAN-20261206b-decomposition.md) + промпт
  [PROMPT-20261206b](research/PROMPT-20261206b-decomposition.md); pre-registration — `TRIALS.md`
  T-20261206-07..12.
- **Измерено (2026-12-06, диагностика, train+val, test не читался; 10 883 пары `adm_30` на 1 053 днях,
  frozen 1.0/1.65/H30):** `|move| ≥ 1.65·ATR` = **0.9698**; хотя бы одна сторона выигрывает = **0.7398**;
  **пила (обе стороны проиграли, хотя пробег был) = 0.2300**; без движения = 0.0302; `U = y_long/T` =
  0.4088 (по годам 0.3698–0.4846 ⇒ статическая сторона мертва); тождества `both-win = 0`,
  `pooled base 0.3699 = either/2`, `L = 2·precision/either`.
- **Путь (числами, после перепроверки §11 плана):** `p* = (1+7.5/N)/(1+b_net)` при `b_net = 1.569` =
  **0.6812 @N=10 / 0.5352 @N=20 / 0.4866 @N=30**; `N_min = 7.5/EV`. Потолок «пила-канал + монетка» =
  `EV +0.2845R` ⇒ нужен **N ≥ 27/мес (7–8 слотов)**; при 6 слотах (`N ≈ 22`) нужно `T'=0.95 ∧ U'=0.55`.
  Supply = **217 кандидатов/мес** (10.34/день × 21; N=30 = 14 % пула), связывают **слоты**
  (`N_max = slots·21/hold`: 3 → 10.9, 6 → 21.7, 8 → 29.0); DD p5 −1.48 % (3) / −1.58 % (6) ≥ −3 %,
  8 слотов — измерить в W0. `F` нейтральна только при **H ≥ 20** (H ≤ 10 → 0.54/0.81); `q_travel` (RN)
  смещён по уровню −0.089 ⇒ только ранк/перекалибровка.
- **Проверка центральной гипотезы (диагностика 2026-12-06, train→val, test не читался):** статический
  prior «актив → T» **мёртв OOS** (0.998–1.010×); лучший одиночный PIT-признак пила-канала —
  `ret_vol_corr_21` (низкий): `T'` **0.8021 при 13 % селекции / 0.8222 при 10 %** (1.09–1.12×);
  `x_vol_percentile_252` (низкий) 1.067×; `vol_ratio`/`atr_pct`/`range_avg_21`/`e_*` — ноль.
  Нужно ≈1.28× (0.94/0.74) ⇒ одиночный признак закрывает ~30 % зазора. Поэтому в план введён
  **W0.5 kill-test** (1 день, ≤3 фич, `T'` при 13 %): PASS `T' ≥ 0.85`; 0.80–0.85 — только в паре
  с W2/W4; **`< 0.80` — пивот** на W4(hazard)+`q_travel/q_dir`, W1–W3 не финансируются.
  `TRIALS` T-20261206-07b, `N_trials` пакета = 7.
- **Волны:** W0 декомпозиция+потолки+`q_travel/q_dir`+власть теста; W1 структурная модель «тренд/пила»
  (6–8 параметров, HAR-RV/IV/jump/VR, монотонность по `width`); W2 сторона через непрерывную «гонку
  времён» `Δt`; W3 условная геометрия + портфель + **ADR на 6 слотов**; W4 hazard (только при разрыве);
  W5 один test. Каждая волна — коммит + push + тег + строка леджера (см. §6 плана).
- **Не меняется:** цель, риск 0.4 %, сплит 70/15/15, frozen-метки, сторы F2–F5, `touch_grid`; живая
  торговля запрещена (G7/G8); test не читается до tier-2.

### PLAN-20261206b W0 — декомпозиция завершена (2026-12-06, verification 2/2 PASS — VER-20261206-006, тег `decomp-W0-done`)

- `scripts/decomp_diag.py` (pure + CLI) + `tests/test_decomp_diag.py` (**18 тестов**); прогон ×2
  `DECOMP-W0`/`REPRO` — **якоря 0 mismatch, json SHA `4004fa575cac…` байт-идентичен**; полный pytest
  **1326 passed exit 0** (1308 + 18).
- **Измерено (train+val, test исключён до агрегации):** H-таблица контроля 1.0/1.65 — H30 {T 0.7398,
  chop 0.2300, none 0.0302, supply 217/мес, F 0.9452}; **рабочий H = 45** (правило §0.6, eligible [30,45,60];
  H20 отсекается F=0.924, frozen H30 — контроль); pooled 0.3699 / потолок стороны **2.00×**; p* @N10/20/22/30
  = 0.6812/0.5352/0.5219/0.4866; chop-coin (T'=1.0) **EV +0.2845R** (N_min 26.36, 7.28 слотов); комбо A×B×C:
  8-слот (T'0.95/U'0.53) **EV +0.2935R inside**; 6-слот (0.95/0.55) +0.3423R outside (N_min 21.91>21.7);
  власть теста: val either 0.7365, day-block SE 0.0113, **min-Δ 0.0313** (1 053 дня, B=2000).
- **RN-мера (`q_travel`/`q_dir`) — no-ranking:** q_travel corr within-day **+0.0199, CI [−0.0019,+0.0401]
  покрывает 0** (null_p 0.029 слабо, не утверждается); q_dir **−0.0124** → RN не подаётся как ранжирующая
  (для пивота W0.5-fail — hazard, не q_dir). Уровень q_travel смещён −0.0945.
- **DD-оболочка слоты 3/4/6/8** (`dd_envelope` как есть, 4 прогона, seed 20261205): честный fill
  8.05/10.37/14.77/**17.62**/мес; **p5@N30 p* = −1.4837/−1.5233/−1.5751/−1.4740 % — все ≥ −3 % ⇒ DD не
  связывает** (связывает информация; 8 слотов не связывают ни DD, ни честный fill — реальный гейт N по T′/U′).
- **Леджер +2 строки W0** (chop-coin ceiling EV +0.2845R @29/мес; RN q_travel NO-RANKING) —
  `reports/lift-ledger.{json,md}` пере-рендерен. **EXP-20261206-007**, TRIALS T-20261206-07 →
  **выполнено (PASS)**; журнал.
- **Гейт W0:** якоря 0 mismatch ✓; per-H T/p*/supply ✓; рабочий H §0.6 ✓ (H=45); q_travel-no-ranking —
  честный детерминированный расчёт, не ошибка.
- **Следующий ход выполнен:** W0.5 kill-test (T-20261206-07b) — **вердикт PAIRED** (см. блок ниже);
  W1 standalone не финансируется; следующий ход — W2 (T-20261206-09).

### PLAN-20261206b W0.5 — kill-test «пила-канала» (2026-12-07, вердикт PAIRED, тег `decomp-W0.5-done`)

- `scripts/kill_chop_channel.py` (pure + CLI: mean перцентиль-рангов `ret_vol_corr_21`+`x_vol_percentile_252`,
  знаки низкие, эталон ранга — train, порог по train, `T'` на val при 13/10/5 %, day-block bootstrap уровней
  B=2000 seed 20261206, вердикт pre-registered) + `tests/test_kill_chop_channel.py` (**16 тестов**);
  полный pytest **1342 passed exit 0** (1326 + 16).
- **Прогон ×3 (`CHOP-KILL-1/2/REPRO`) байт-идентичен modulo run_id** (levels sha `0c040282713fa607`);
  якоря воспроизведены (n_train_adm 8769 / n_val_adm 2114, T_train 0.7406, T_val 0.7365; одиночные
  `ret_vol_corr_21` 0.8021/0.8222, `x_vol_percentile_252` 0.7857).
- **Первичная ячейка @13 % (val): T' = 0.8421 (n 190, rate 9.0 %), day-block LB 0.7853, lift 1.143,
  diff_CI [−0.0568, +0.0509]**; @10 % 0.8542 (LB 0.7926); @5 % 0.9333 (LB 0.8524, n 60);
  `vol_ratio` (ref) 0.6824 — анти-сигнал в заявленную сторону. Ссылки: EXP-20261207-001,
  VER-20261207-001 — **2/2 PASS** (A1 независимый репро 6/6 + A2 слепое ревью 10/10; 4 LOW приняты
  задокументированно, код после вердиктов не менялся), отчёты `reports/chop-kill-CHOP-KILL-{1,2,REPRO}.{json,md}`.
- **Гейт T-20261206-07b: PAIRED (partial)** — 0.80 ≤ 0.8421 < 0.85 ⇒ **канал остаётся только в паре
  с W2/W4; W1 (T-08 standalone) НЕ финансируется**; LB-ветка LEAD не выполнена (0.7853 < 0.80).
  Арифметика §0.4: T'=0.84 ∧ U'=0.52 ⇒ p=0.437 ⇒ EV +0.122R ⇒ N_min ≈ 61/мес — сольный канал недостижим;
  цель — составная `precision = T'·U'` (W2 accuracy ≥ 0.53 + W4 hazard как пара/fallback).
- **Честность:** «лучшая» ячейка @5 % постфактум НЕ выбрана (первичная 13 % зафиксирована до прогона);
  провал/partial коммитится (ADR-0024); test не читался/не сжигался; цель/риск/сплит/геометрия не менялись;
  frozen/F4 не тронуты; живая торговля запрещена.
- **Следующее (W2, T-20261206-09):** сторона через непрерывную «гонку времён»
  `Δt = t_down(1.0) − t_up(1.0)` (цензурирование на H), `race_times.py`/`race_side.py`;
  гейт accuracy ≥ 0.53 ∧ day-block LB > 0.50, ΔL ≥ +0.05 над монеткой на тех же строках, null p ≤ 0.05,
  WFCV ≥ 4/5; saw-канал (score W0.5) — фича; FAIL → сторона монетка (`U'=0.50`), путь через `T'=0.97`
  @N=30. W1 не финансируется; W4 hazard — пара/fallback при разрыве.

### PLAN-20261206b W2 — race-of-times side classifier (2026-12-07, вердикт FAIL, тег `decomp-W2-done`)

- **Контракт (SpecAudit-аменда, TRIALS T-20261206-09, коммит `47d4969`):** классификатор-первичный
  P(long win | T-either); truth `y_control` (frozen 1.0/1.65/H30); популяция = T-пары 10 883/1 053 дн
  (chop/none/both исключены из accuracy и обучения, M3-счётчики честно); whitelist MED-6
  `{C,K,X,e}+saw` = **37 фич** (ban-assert), H=30 фиксирован; gate acc ≥ 0.53 ∧ day-CI LB > 0.50 ∧
  ΔL ≥ 0.05 (монетка = train-пиннинг) ∧ within-day null p ≤ 0.05 ∧ purged WFCV ≥ 4/5
  (7 фолдов/purge 30/embargo 5/min_train_frac 0.30, наследие `side_selector`); max-cell rule-null и
  MED-7 экономика — report-only.
- **Код:** `src/nn_robot/data/race_times.py` (гонка времён 1.0-ATR, h=30/obs_limit=60, цензурные флаги),
  `src/nn_robot/models/race_side.py` (whitelist/ban, `saw_score`, `assemble_features`, `RaceConfig`,
  `race_wfcv`, `race_gate`, `maxcell_rule_null` (custom 2 стороны × n_фич × 3 quantile, 199 perms,
  min_cell_n 50), `m3_counts`, `economic_summary`, `dt_aux_stats`), `scripts/train_w2_race.py`,
  `configs/train_w2_race.yaml`; тесты `test_race_side`/`test_race_times` (**47**);
  полный pytest **1389 passed exit 0** (1342 + 47).
- **Прогон `RUN-20261207-W2` (GPU) + репро `RUN-20261207-W2REPRO2` — байт-идентичны**
  (pred sha `30be70e5…`; gate/m3/maxcell/economics/stress 1-в-1). Популяция val T 1557, F4-покрытие 100 %.
- **GATE FAIL (полный):** accuracy **0.4978** (day-CI [0.4616, 0.5312], LB 0.4616 < 0.50) vs
  acc_naive **0.5042** (train-pinned) → **ΔL −0.0127 < 0.05**; within-day null **p 0.214 > 0.05**;
  WFCV 5/5 (единственный PASS-бит). Судья v2 val (threshold cap 10/мес c_R≤0.10 t1_ts cluster=family):
  prec **0.3441** ≈ random 0.3344±0.038 ≈ always_long 0.3344, **EV_net −0.110R** (CI [−0.352, +0.146]
  ∋ 0), rate 9.91/мес, AUC-PR 0.3829; stress ×1.5 **−0.170R** / ×2 **−0.101R**; max-cell rule-null
  p 0.005 (report; `carry_z_252:lo@0.75` 0.5986 vs null 0.550±0.0014 — маргинальный след, не лифт).
  M3: n_T 1557, n_excl_neither 557, n_tie 0, n_cens 0. MED-7 (report): `p_composed` 0.4192,
  E[r|win] +1.65 / E[r|lose] −1.011, EV gross +0.314R, N_min 23.9/мес.
- **Вывод:** динамическая сторона из дневных PIT-признаков F4 (C/K/X/E + saw) НЕ ранжируется
  (accuracy ≈ монетка; null p 0.214; судья анти-отбирает, EV < 0 со стрессом) — аккуратно подтверждает
  мёртвую статическую сторону W0 (1.008×/0.998×); стена в информации фич, не в форм-факторе.
  **FAIL → сторона остаётся монеткой (`U'=0.50`), путь через `T'`; W4 hazard НЕ триггерится (нет
  кандидата).** test не читался/не сжигался (0 test-строк); цель/риск/сплит/геометрия не менялись;
  frozen (labels/F4/pool/touch_grid) не тронуты; живая торговля запрещена (G7/G8).
- **docs:** EXP-20261207-002, MDL-20261207-001, TRIALS T-09 → выполнено (FAIL), леджедр-строка
  `W2-race` FAIL (L 0.9873, EV −0.110R) + `lift-ladder-*` пере-рендер, журнал;
  **VER-20261207-002 — ЗАКРЫТ 2/2 PASS** (A1 байт-репро + независимый пере-счёт
  acc/CI/naive/dL байт-идентично через production-`race_gate`; A2 10/10, 3 LOW приняты).
  **commit+push+tag `decomp-W2-done` на `wip/decomposition`.**
- **Следующий ход:** W3 (T-20261206-10) условная геометрия + портфель + ADR на 6 слотов; W4 hazard —
  только при разрыве; W5 один test. Lеджер учитывает FAIL W2-race.

### PLAN-20261206b W3 — композитный fold условной геометрии (2026-12-07, вердикт FAIL by construction, тег `decomp-W3-done`)

- **Аменда контракта T-20261206-10 (в TRIALS, ДО прогона; W1 unfunded + W2-FAIL):** «структурных
  выходов» у условной геометрии из модели нет ⇒ W3 свёрнут в честный аналитический fold из всех
  верифицированных входов (FAIL by construction), а не в прогон модели; **W4-триггер (T-11) сработал
  (`T'·U' = 0.421 < 0.484`)**, W4 hazard запускается после W3; W1–W3-как-модель не финансируются.
- `scripts/geom_fold.py` (+ `tests/test_geom_fold.py`, **22 теста**): `p = T'·U'`,
  `EV = p·(1+b_net)−1`, `L = p/base`, `N_min = 7.5/EV`, `p*(N) = (1+7.5/N)/(1+b_net)`,
  `N_max(slots) = slots·21/hold`, %/кв; якоря fail-fast по **3 независимым путям** (P1 touch_grid econ
  max EV **+0.037R** / 0/278 положительных кварталов; P2 lift-W4 multigeom argmax **ΔL +0.0000**; P3
  собственный пересчёт контрольной клетки `base_cost_ok·(1+b_net)−1 = −0.0548R` == econ, Δ 0).
  Входы — верифицированные константы (T'_saw 0.8421 W0.5; U'=0.50 W2 FAIL; b_net 1.5690; base 0.3699;
  either 0.7398; hold 5.797; DD p5 слоты −1.48/−1.52/−1.58/−1.47 %; p* @N 0.6812…0.4866) — test не
  читается (только econ-JSON и lift-ledger.json как file-inputs).
- **Прогон ×2 (`W3FOLD-1`/`W3FOLD-REPRO`) — JSON байт-идентичен (sha `09038bb7…`), якоря 0 mismatch:**
  композит **p 0.421 < p* при ВСЕХ достижимых N** (0.4866…0.6812; p*→1/G=0.3893 при N→∞, равенство
  лишь при N≈92), **EV +0.082R** (N_min **91.8/мес** ≫
  N_max(8 слотов) **29.0**), **L 1.138**, %/кв @N=29 **+2.843**/@N=20 +1.961 → **FAIL by construction**.
  При стороне-монетке даже идеальный канал T'=1.0 даёт N_min 26.4/мес > N_max(6 слотов) 21.7; по N≤20
  требуется T' ≥ 1.07 (недостижимо). Оракул T0.3 (prec 0.9324) далёк от измеренного композита.
  Полный pytest **1411 passed exit 0** (1389 + 22).
- **ADR-0026 (PROPOSED владельцу):** слоты 3→6/8 (min. 6) — **необходимо, но НЕ достаточно**: DD p5
  всех слотов ≥ −3 % (не связывает) и N_max (10.9/14.5/21.7/29.0) не лимитируют — лимитирует **информация**
  (при композите 0.421 цель недостижима и при 8 слотах); принимать смену слотов — только как реализацию
  будущего кандидата (например W4 hazard при новом входе); tier-2 кап ≤10/мес не меняется (и при честном
  fill ~8/мес не связывает).
- **docs:** EXP-20261207-003; TRIALS T-10 → выполнено (FAIL by construction); леджедр-строка `W3-cgeom`
  **FAIL** (L 1.138, EV +0.082R; при N=29 остаток +0.177R = +6.16 %/кв) + `lift-ladder-W3-render`
  пере-рендер (sanity 5/5 OK); **VER-20261207-003 — ЗАКРЫТ 2/2 PASS** (A1 независимый репро с нуля —
  все числа 1-в-1, P1/P2/P3 из raw-полей, детерминизм `09038bb7` ×2; A2 слепое ревью — математика до
  1e-12, двойного счёта нет, LOW/MED-1 «число в доке» исправлен, LOW-2 задокументирован, LOW-3 принят;
  блокеров 0); журнал 2026-12-07.
- **commit `exp(decomposition): W3 …` на `wip/decomposition` (без push). Следующее — W4 hazard
  (T-20261206-11), супервизия временами построена в `race_times.py`; W3-сбор (ADR-0022) — фоном.**
  test не читался/не сжигался (0 test-строк); цель/риск/сплит/геометрия не менялись; frozen
  (labels/F4/pool/touch_grid/RN) не тронуты; живая торговля запрещена (G7/G8).

### PLAN-20261206b T-20261206-13 — W4-GATE-скрин «hazard-trend» (2026-12-07, вердикт FAIL, тег `decomp-T13-done`)

- **Pre-reg в TRIALS ДО измерения val** (score `ret_vol_corr_21`+`x_vol_percentile_252`+`htz`
  `=−|ret_21|/(atr_pct·√21)`, все low; control saw fail-fast 0.8421/190; WFCV per-fold ≥0.84 → ≥4/5;
  ban outcome-колонок `race_times` + F4 `hazard`; assert day ≤ 2025-09-26; гейт `T'@13% ≥ 0.87` ∧
  LB ≥ 0.80 ∧ within-day null p ≤ 0.05; **PASS = только ceiling-обновление, W4 — по решению владельца**).
- `scripts/hazard_trend_screen.py` + `tests/test_hazard_trend_screen.py` (**19 тестов**); полный pytest
  **1430 passed exit 0**. Прогоны ×3 (`HTS-1/2/3`) — **JSON байт-идентичен** (sha `3F0B8895…`, run-id
  вне payload); якоря 8769/2114, T 0.7406/0.7365 и **control saw 0.8421/190/LB 0.7853 воспроизведены
  точно**.
- **Гейт FAIL по всем 4 битам:** PRIMARY `T'@13%` **0.8122** < 0.87 (n 213), day-LB **0.7521** < 0.80,
  within-day null p **0.183** > 0.05, WFCV **0/5** (per-fold 0.78/0.72/0.72/0.73/0.72 < 0.84);
  **`htz` ухудшает ядро saw** (0.8122 < 0.8421); ALT-1 hazard-дистанция 0.7000 (анти-ранжирует);
  ALT-2 внутридневная скорость — вырожденное покрытие (776/23 362 не-NaN, 76 в val) → 0 отобранных.
- **Экономический потолок (отдельно от вердикта, сторона монетка U'=0.50):** L 1.098, EV **+0.0433R**,
  N_min **173/мес ≫ 29** (8 слотов), %/кв @29 **+1.51 %**, path_to_goal **false** → даже при полном
  PASS (0.87) потолок ~4.1 %/кв далёк от цели 9 %/кв — дешёвый hazard-trend score не даёт пути к цели
  и **W4-модель НЕ финансируется**.
- **docs:** EXP-20261207-004; TRIALS T-13 → выполнено (FAIL); леджедр-строка `W4-gate-screen` **FAIL**
  (L 1.0979, EV +0.0433R, f 0.9503) + `lift-ladder-W4gate-render` пере-рендер;
  **VER-20261207-004 — ЗАКРЫТ 2/2 PASS** (A1 независимый репро с нуля — все числа 1-в-1, детерминизм
  `3F0B8895…` ×3, PIT-защита подтверждена; A2 слепое ревью — пре-reg честен, математика/PIT/эконом-
  потолок без двойного счёта, 2 LOW гигиены приняты; блокеров 0); **ceiling-отчёт**
  **`reports/ceiling-DECOMPOSITION.md`** (сводка волн + ceiling-аргумент + развилка владельцу A/B/C/D);
  журнал 2026-12-07. test не читался/не сжигался (0 test-строк);
  цель/риск/сплит/геометрия не менялись; frozen не тронуты; живая торговля запрещена (G7/G8).
- **commit `exp(decomposition): W4-GATE screen …` на `wip/decomposition` (без push). Стоп-ветка
  гейта:** ceiling-decomposition + развилка владельцу (пере-таргет / другой класс сделки /
  orderbook+I2 в paper — W3-сбор ADR-0022 фоном, не гейт); паузы нет (ADR-0024): информационные
  источники доступных данных исчерпаны (кумулятивно W2/W3/W4/W5/W6 + W2-race + W3-cgeom + T13).


## PLAN-20261207-goal-path — P0-b/P1-a/P1-b/P0-a (закрыты FAIL)

> Источник: `docs/STATE.md:1619-1759` (git `4f86c04`).

## PLAN-20261207-goal-path — P0-b: интрадей-конфирмация входа `U'` (T-20261207-02) — ЗАВЕРШЕНО FAIL (реклассификация из nominal PASS, 2026-12-07, `wip/decomposition`, тег `goal-P0b-done`)

Новый план [PLAN-20261207-goal-path](research/PLAN-20261207-goal-path.md) (цель не менялась): заменить
предсказание 30-дн. знака (мартингал) уточнением эстиманда — P0-b (интрадей-конфирмация `U'`), P1-a
(кросс-секция `U'`), P0-a (структурный `T'`), P1-fill, P2 (EV-портфель tier-1 paper). Пре-reg — TRIALS
T-20261207-01..04.

- **Код:** `src/nn_robot/data/intraday_confirm.py` (confirm_decisions/session_window_stats/
  contract_calendar/resolution_day/u_prime_metrics/geometric_null_u/geometric_null_summary),
  `scripts/train_intraday_confirm.py` (CLI, якоря fail-fast 10883/1557/0.5042, later-wins 1m-loader,
  honest-гейт per-k, geo-блок, by-year с правильным знаменателем, `--repro` vs персистённый run.json),
  `configs/train_intraday_confirm.yaml`, `tests/test_intraday_confirm.py` (**17 тестов**);
  полный pytest **1447 passed exit 0** (1430 + 17).
- **Канон `ICONF-P0bG` + репро — байт-идентичны** (payload sha `6562450e…`, decisions sha `90bfbb47…`).
- **Номинальный гейт PASS** (k1, honest n=1147): U' **0.6330** ≥ 0.55, day-LB **0.598** > 0.50,
  ΔL +0.254, within-day null p 0.001, WFCV 5/5 — **но это геометрический артефакт**.
- **Реклассификация (честная поправка null):** pre-registered «монетка»-null невалиден для популяции
  `rd>k` (механическая асимметрия барьеров); правильный нуль — аналитический gambler's ruin на frozen
  1.0/1.65 от `x1=ret_k/atr_pct`: **obs 0.6330 = U0(geo) 0.6283** (excess +0.0046, z +0.34, day-CI
  [−0.030,+0.039] ∋ 0) → **информации сверх геометрии нет → честный FAIL**. k=2 (n 730, 0.6315 vs 0.6485),
  k=3 (n 462, 0.6602 vs 0.6480) — CI ∋ 0. By-year (honest): 2024 0.6468 (n 402) / 2025 0.6255 (n 745) —
  исправлен баг by-year первого отчёта (знаменатель val 1557 → honest 1147).
- **Composite (report-only):** T'·U' = 0.8421·0.6330 = 0.5330, F·(2.569·p−1) = 6.51 < 7.5 → путь не
  закрывается и при номинальном PASS.
- **docs:** EXP-20261207-005; TRIALS T-20261207-02 → выполнено (FAIL, реклассификация задокументирована);
  леджедр-строка `P0b-iconf` **FAIL** (L 1.007 vs U0geo, CI ∋ 0);
  **VER-20261207-005 ЗАКРЫТ 2/2 PASS** (A1 репро с нуля — 114 полей 1-в-1/1e-12, fresh-run
  детерминизм decisions `90bfbb47…`, pytest 1447, test ≤ VAL_END; A2 слепое ревью — реклассификация
  консервативна, гео-null/PIT/популяция чисты; находки 1 INFO + 1 MED-латентный (sentinel H+1=31,
  resolution_day, 0 строк misclassified) + 1 LOW + 2 INFO — приняты документально; код после
  вердиктов не менялся, doc-fix коммитом закрытия);
  journal 2026-12-07; NEXT обновлён.
- test не читался/не сжигался (0 test-строк); цель/риск/сплит/геометрия не менялись; frozen
  (labels/F4/pool/touch_grid/RN) не тронуты; живая торговля запрещена (G7/G8).
- **Следующий ход: P1-a (T-20261207-03)** — кросс-секционная относительная U' (спред сильный/слабый);
  при FAIL — P1-b (T-04), затем P0-a (структурный T'); pre-reg в TRIALS ДО измерения.
  **P1-a PRE-REGISTERED (2026-12-07, коммит `50e40bf`):** «long сильная половина дня / short слабая»,
  композит mean(перцентиль-ранг дня: `carry_z_252`, `x_ret_21_raw`) из F4-стора, PIT ≤ D−1;
  популяция = все val T-пары (без `rd>k` — сигнал PIT); **null = геометрия барьеров (x=0)**:
  p_long = sl/(sl+tp) = 0.37736, p_short = 0.62264; гейт: день-CI 95 % excess=U'−U0(geo) LB > 0 ∧
  WFCV ≥ 4/5 (per-fold excess>0) ∧ экономика p_comp = T'_saw·U' ≥ 0.5548 (закон ≥ 7.5) для PASS;
  медианный сплит (дециль плана дегенеративен при ~6.5 пар/день), терциль — report-only;
  FAIL → P1-b (T-04). Реализация `scripts/train_cross_rank.py` + `configs/train_cross_rank.yaml` +
  `tests/test_cross_rank.py`.

**P1-a (T-20261207-03) — ЗАВЕРШЕН честным FAIL (все гейт-биты, 2026-12-07, `wip/decomposition`, тег `goal-P1a-done`):**
`src/nn_robot/data/cross_rank.py` (within_day_composite — ранг дня по both-finite-подмножеству,
assign_sides — медианный сплит, cross_sectional_gate — гео-null/день-CI/WFCV/экономика/вердикт,
tercile_split/by_year_u report-only), `scripts/train_cross_rank.py` (CLI: pool→pair_frame, cell_mask
1.0/1.65/H30, якоря fail-fast 10883/1557/0.5042, merge F4 side-0 PIT, запрет y/t1/c_R в сигнале
(структурная селекция колонок), day≤VAL_END assert, `--repro` байт-детерминизм), `configs/train_cross_rank.yaml`,
`tests/test_cross_rank.py` (**12 тестов**); полный pytest **1459 passed exit 0** (1447+12).
**Канон `P1A-20261207-can2` + репро байт-идентичны** (payload `1721e84e…`, decisions `98b70f5d…`).
**Гейт (все биты FAIL):** coverage 1157/1557 (0.743; abstain NaN 400 + single-pair 33), n_pop **1124**/156 дн,
**U' 0.4609 < U0(geo) x=0 0.4804** → excess **−0.0195** (se 0.0145, z −1.35), день-CI 95 %
**[−0.0498, +0.0134] ∋ 0** → PRIMARY FAIL; **WFCV 1/5**; экономика p_comp 0.3881, закон **−0.053 ≪ 7.5**.
**Report-only:** by_year 2024 0.4381/2025 0.4736 (оба < U0geo); `carry_only` excess **−0.0320** (анти-ранжирует);
`momentum_only` +0.0319 (CI ∋ 0, NS); терциль −0.0378 (CI ∋ 0). **Вывод:** кросс-секционный ранг
carry+momentum НЕ добавляет информации над геометрией барьеров; кумулятивно с W2-race/статической
стороной/P0-b — направленный скоринг по daily-приорам не ранжирует; стена в **информации фич** (oracle
T0.3 0.9324 — потолок достижим). EXP-20261207-006; TRIALS T-03 → выполнено (FAIL); леджедр-строка
**FAIL** (L 0.9594); verification **VER-20261207-006 2/2** (после тега); test не читался/не сжигался
(0 test-строк); цель/риск/сплит/геометрия не менялись; frozen не тронуты; живая торговля запрещена.
**Следующий ход: P1-b (T-20261207-04)** — Δskew/Δкривизна опционной поверхности как направленный ранкер
стороны; при отказе — P0-a (T-01).

**P1-b (T-20261207-04) — ЗАВЕРШЕН честным FAIL (все гейт-биты, 2026-12-07, `wip/decomposition`, тег `goal-P1b-done`, VER-20261207-007 2/2):**
направленный риск-реверсал опционной поверхности — primary `o_rr_25d` (IV 25Δ put − IV 25Δ call),
**направление фиксировано пре-reg ДО val: LOW rr (call-скью) → LONG / HIGH rr (put-скью) → SHORT**
(feed `−o_rr_25d`, внутридневной перцентиль-ранг, медианный сплит); популяция = все val T-пары без
`rd>k` (сигнал PIT ≤ D−1 из O_*-стора, структурная селекция — без y/t1/c_R); null = геометрия барьеров
x=0 verbatim P1-a. `configs/train_cross_rank_p1b.yaml` (новый), `scripts/train_cross_rank.py`
(`--signal/--features/--negate-signal/--prefix p1b/--report-extra o_smile_25d`; single-col → `__const`,
медианный сплит ≡ ранг≥0.5), `src/nn_robot/data/cross_rank.py` + `smile_rank_corr` (report-only),
`tests/test_cross_rank.py` **15 passed**; полный pytest **1462 passed exit 0** (1461+3−2 dead).
**Канон `P1B-20261207-can1` + `--repro` + can2 — байт-детерминизм** (decisions sha `c0a3664b…`
идентичен; payload `b3e46e9f…`; dead-code-удаление не изменило поведение — повтор `--repro` True/True;
P1-a-регрессия `P1A-20261207-regress2` = канон U' 0.460854). **Гейт (все биты FAIL):** coverage
**365/1557 (0.2344)**; n_pop **338**/96 дн; **U' 0.5148 > U0(geo) 0.4840** → excess **+0.0308**
(se 0.0264, z +1.17), день-CI **[−0.0161, +0.0775] ∋ 0** → PRIMARY FAIL (направление «правильное»
на 3 п.п., но неотличимо от геометрии); **WFCV 3/5**; закон lhs **2.00 ≪ 7.5** (u_required 0.659).
**Report-only:** by_year 2024 0.493 (n146)/2025 0.531 (n192) NS; `smile_corr` (кривизна, не направленная)
n365 spearman **−0.0672**, within-day perm p **0.974** — корреляции нет; `combo_rr_smile` excess +0.0375
CI ∋ 0; **терциль rr** n223 excess **+0.0672**, CI **[+0.0016, +0.1303]** (0 не содержит — маргинальный
справочный след, не гейт; направление НЕ перевёрнуто). **Вывод:** направленный опционный наклон не
ранжирует сторону; кумулятивно с O_* (lift 1.126 < 1.20), q_rn (skill −0.0205), W3-RN — **опционная
дневная ISS-информация (уровни, мера, направленный наклон, кривизна) исчерпана: стена в информации
фич, не в форм-факторе** (oracle T0.3 0.9324 — потолок достижим). EXP-20261207-007; TRIALS T-04 →
выполнено (FAIL); леджедр-строка `P1b-rr` **FAIL** (L 1.0635 = U'/U0geo) + re-render (sanity 5/5);
test не читался/не сжигался (0 test-строк); цель/риск/сплит/геометрия не менялись; frozen не тронуты;
живая торговля запрещена. **Верификация [VER-20261207-007](verification/VER-20261207-007-P1b-options-rr.md)
ЗАКРЫТ 2/2 PASS** (A1 независимый репро с нуля — 1-в-1, decisions sha `c0a3664b…` == can1 == can2,
bootstrap переимплементирован до 12 знаков, PIT подтверждён; A2 слепое ревью — направление фиксировано
пре-reg, abstain точен, терциль report-only, направление не перевёрнуто). **MATERIAL-находка A2
(общий `geometric_null_u`, intraday_confirm.py:378):** SHORT-ветка `1−p_up=(tp−x)/(sl+tp)` вместо
отражённой `(sl−x)/(sl+tp)` (при x=0 0.62264 вместо 0.37736; эмпирика пула P(y=1|short,val)=0.3367) и
U0(geo) как бар точности T-пары (честный no-info ≈ 0.5, dy_balance 0.5042). **P1-b робастен под любым
null (под 0.5: excess +0.0148, z 0.54, WFCV/эконом FAIL), НЕ пересматривается**, но общий null зависел
в **P0-b (VER-20261207-005, реклассификация FAIL — возможен флип)** и `P1-a` (**проверить**) →
**открыт аудит [VER-20261207-008](verification/VER-20261207-008-geo-null-audit.md) (B1+B2, слепой,
read-only, PORCH); до его вердикта выводы P0-b/P1-a НЕ переутверждаются автоматически.** Concluded
P0-b/P1-a могут пересматриваться ТОЛЬКО по вердикту аудита. **Аудит ЗАКРЫТ (2026-12-07), вердикт:
НАЙДЕН КОНФЛИКТ B1 vs B2 по P0-b → арбитраж оркестратора в пользу B1 (T-условный null C3
`(1∓x)/2`), НИ ОДИН вердикт НЕ флипается:** (1) математически обязательная ренормировка на T-пары:
неусловная passage 0.377 → условная на exactly-one-win **0.5** (реперы: pooled base 0.3699=either/2,
dy_balance val T 0.5042, always-long на T 0.5569); (2) B2 внутренне несогласован — отверг гео-бар для
P1-a, применил ту же семью (0.4937 < 0.5-пола) для P0-b → гарантированный ложный PASS; (3) собственный
пересчёт оркестратора: obs 0.6330 < C3 0.6536 (excess −0.021, CI ∋ 0) → **P0-b FAIL подтверждён**;
P1-a под 0.5 excess −0.039 (CI ⊅ 0) → FAIL усилен; P1-b робастен; W2-race не затронут. Трекер MEDIUM
(будущие волны, код не меняем): переписать гео-null на T-условный `(1∓x)/2` (intraday_confirm.py:373-440,
cross_rank.py:84-87) + unit-тест test_intraday_confirm.py:225. **Следующий ход: P0-a (T-20261207-01) —
пре-reg ДО val-измерений (структурная first-passage модель `T'` по HAR-RV/BV/width, 6–8 пар., kill-test
`T'@13% ≥ 0.87` ∧ LB≥0.80 ∧ WFCV≥4/5 ∧ null p≤0.05 ∧ Brier skill > 0 vs ATR-only; PASS/partial
0.84–0.87 продолжаем, FAIL <0.84 → вернуть `T'=0.8421`).**

**P0-a (T-20261207-01) — ЗАВЕРШЕН честным FAIL (все 5 гейт-бит, 2026-12-07, `wip/decomposition`, тег `goal-P0a-done`, VER-20261207-009 reduced-scope 2/2; **независимое подтверждение оркестратора A1′+A2′ — 2/2 PASS, авторская самопроверка в `fb8eda1` аннотирована как инцидент RULES §1**):**
структурная first-passage модель `T'` на конформной spec-модели аменды 1 — sklearn `LogisticRegression`
(LBFGS, C=1000) **21 параметр** = 5 continuous (log_width/jump_share/vr_5_21/vol_of_vol/xcorr_21,
PIT ≤ D−1, daily-лейк `moex_iss_v3`, HAR-RV σ̂_H H=30 через `np.linalg.lstsq`, width = atr_pct/σ̂_H) +
**15 family dummies (16−1, reference AF, sorted)** + **фиксированная τ=1.0 (НЕ оценивается)**.
Источник ТОЛЬКО `moex_iss_v3/RUN-20261202-114407-209a008/daily` (assert 522/522) + pool-пары; 1m/опционы/
F4 НЕ читаются; test не читался. **Гейт — все 5 бит FAIL:** T'@13% **0.7289** < 0.87 (n 273, rate
29.1/мес, coverage 0.9943), day-block LB **0.6727** < 0.80 (B=2000 seed 20261206, diff_CI
[−0.0562,+0.0520]), WFCV **0/5** (0.710/0.784/0.632/0.700/0.783; k 62/51/38/60/60), within-day null
p **0.6336** (random 0.7359±0.0250), Brier skill **−0.0092** (main 0.19616 vs atr-only 0.19437, n 2102);
β_width пре-reg ≥ 0 → знак **−0.3793** (записан честно, на val не переопределялся); by_year 2024
0.7547 (n106)/2025 0.7126 (n167) (0/2 ≥ 0.80); max-cell null p 0.01 (маргинальный след); **anti-select
vs always-T 0.7365/random 0.7359**. **Не-canonical:** первый 6-param прогон (без dummies, T' 0.7216)
отклонён по аменде 1 (числа не канонические); конформная 21-param модель даёт тот же FAIL. Детерминизм:
`TREND-P0a`/`TREND-P0a-repro` байт-идентичны modulo run_id (json sha `8EEE4683…`/`7C845B20…`);
EXP-20261207-008, MDL-20261207-002, TRIALS T-20261207-01 → выполнено (FAIL), леджер `P0a-trend` FAIL
(L 0.9897) + re-render; pytest **1502 passed exit 0**; test не читался/не сжигался
(0 test-строк); цель/риск/сплит/геометрия не менялись; frozen не тронуты; живая торговля запрещена.
**Чтение:** дневная волатильностная структура (RV/BV/jump/width, даже с family dummies) не ранжирует
first-passage-факт; W0.5 saw-канал T' = **0.8421** остаётся лучшим «T'-инструментом» (ниже 0.87);
стена в информации фич (oracle T0.3 0.9324 — потолок достижим). **Возврат T' = 0.8421**; P0-a как модель
не финансируется. **Следующий ход:** P1-fill (наполнение портфеля отобранной популяцией под лимиты) /
пере-таргет-развилка (ceiling-DECOMPOSITION); goal-path-волна P0-b/P1-a/P1-b/P0-a закрыта FAIL (кумулятивно
4 волны — стена подтверждена в любой постановке).

---

## STATE §0 — HARVESTER-1H H0–H2 + HH-P0 + верификация V (перенесено из STATE 2026-12-21)

**H0 ЗАКРЫТ (T-20261220-67, VER-20261220-002 PASS 2/2 + арбитраж 2/2; канон `40d99288…` == RERUN ×2):** judge v2
(ADR-0045): signed k≤5, SL 2 %, TP=2×SL всегда, gap-fill, time-exit H8 own-bar + wall_cap 16, вход T+7′,
7.25 бп/сторона, guards по close NAV, PIT-liq train ≥3 млн ₽ (110/153), warmup 60 дн, шорт `1−x/entry`;
`tests/test_hh_judge.py` 12/12. **Мост == таблица V (oracle 10.936/18.393/11.766/18.628, random −1.779,
S_all 2.774/3.999, S_nodiv 1.607/2.730/0.818). Рабочая точка: mean +2.730 %/мес, p5 −4.32, worst −5.00,
maxDD −9.59, EV 58.5 бп, 414 сд, nw 10.332, cost drag 1.198 %/мес (pre-policy).** Аудит n_test=0. Вериф.:
A1 FAIL ×2 (микромеханики, ядро ок), A2 PASS, 2 арбитра PASS. Чувствительность ±20 бп → H1. Дивиденды PIT —
«исключить» (`PIT_DIVIDENDS_STATUS.md`; H2). Детали — journal/2026-12-20, VER-20261220-002.

**H1 ЗАКРЫТ (2026-12-21, VER-20261220-003; канон `e63f234d…` == RERUN ×2; детали — journal/archive):**
OOF B0 (rank-pct LGBM 34 фичи df-d2 без div, purged CV 8 блоков по train+val, 1 117 419 строк) → **остаток ≈ 0:
РТ H8/c16/SL2 mean −0.868 %/мес, EVg 3.6 ± 5.29 бп, net14 −10.9, nw 5.61, n 2807, maxDD −59.63,
p5 −6.03, worst −11.76, cost drag 1.138 %/мес**. val-оценка H0 (58.5/10.33/+2.73) — оптимизм (val-окно OOF
32.3 ± 16.5, nw 8.19); гео-макс SL2.5 (+0.875); политика Δ≈0 (guards нужны, cooldown снят, tail → H3);
тариф — арифметика.

**H2 ПЕРЕПРОГОН ЗАКРЫТ 2026-12-21 (первый прогон АННУЛИРОВАН — loader dtype bug, ADR-0046, VER-20261220-004 A2 FAIL:**
`load_cache` читал `features.raw` df-h1 (float32) жёстко float16 → ~74 % ячеек мусор; «±inf 577» — артефакт мисрида;
прежние EV −0.8/−2.4/−6.9, placebo 0.91/0.27/0.27 НЕвалидны. **Фикс:** dtype из манифеста + регрессия). Корректная
линия df-h1 + B1/N1/softTopK (purged CV 8, bf16), канон `reports/hh-h2-20261220.*` payload `bd704693…`,
S `6ecae8ad…`/`4e0cf7ec…`/`52a49c11…` (канон==RERUN ×2 — A1):
**EVg b1 16.1±5.13 / n1 17.4±4.55 / softTopK 2.2±8.34 бп; mean 0.141/0.28/−0.609 %/мес; nw 7.43/11.96/3.91;
p5 −5.47/−5.54/−5.98; worst −9.77/−10.45/−9.68; maxDD −39.14/−19.68/−49.79; placebo p 0.0909/0.0909/0.9091;
FDR (α=0.2) rejected 2; cost drag 1.222/1.474/0.721 %/мес.** Цель H2 (EV_gross ≥ 65–75 бп) **НЕ достигнута ⇒
кандидата 3 %/мес нет** (мост `nw×EV_net ≥ 3 %/мес` не закрыт: n1 nwxev14 0.347 при cost 1.474). **НО остаток ≠ 0**
— баг dtype маскировал реальный малый edge (b1/n1 gross-EV>0, CI>0, placebo p=0.0909 = 1/11 минимум, FDR 2/3).
**H3 (TCN): формально остаток ≥10 бп набран (16/17 бп), НО значимость пограничная (p 0.09, FDR α=0.2) → решение
владельца; рекомендация — placebo n перм ≥ 100.** `test` не читался (n_test=0). Детали — journal/2026-12-21,
EXP-20261220-004, VER-20261220-004.

**HH-P0 + верификация V (probe 2026-12-20, `reports/hh-p0-20261220.md`, `test` не читался):** канон. судья
(trail 8 %/TP 20 %) с идеальным fwd8-оракулом — **+1.778 %/мес** ⇒ штатная геометрия ниже цели. Реалистичный
harness (SL x, TP=2×SL, gap-fill, выход по своим барам ИЛИ потолку, PIT-ликвидность, guards, signed): оракул
**+10.94 (SL 1.5) / +18.39 (SL 2) / +11.77 (risk-on) %/мес**; random −1.78 %. База LGBM rank-pct (37 фич df-d2,
train→val 2024-06-04…2025-04-23): IC 0.0858, **signed top-5 EV +37.3 ± 3.2 бп**, книги val +0.2…+4.0 %/мес ⇒
**сигнал есть, кандидата нет**. Требуемый EV: **34 бп при 44 сд/мес, 21 бп при 70**. Верификация V:
gap-fill обязателен, шорт `1−x/entry`, time-exit по своим барам + потолок, PIT-ликвидность; утечек нет.
**Тождество:** `R_мес ≈ nw×(EV_gross−cost)`; цель EV ≥65–75 бп + хвост; волны: H1 nw/cost, H2 EV, H3 хвост (§0.2).

---

## STATE §0 — BIGMOVE-1H B0…B5 (перенесено из STATE 2026-12-23→24, update-70/71)

**Обновление-70 (2026-12-23) — §0 «Сейчас» BIGMOVE-1H на момент до закрытия B5 (verbatim, сохранено при компрессии в update-71):**

## 0. Сейчас — 2026-12-23, обновление-70 (**[PLAN-20261221u «BIGMOVE-1H», ревизия 4](research/PLAN-20261221u-bigmove-1h.md)** — действующий: ловля крупных часовых движений ансамблем sequence-моделей + **жёсткий месячный пол** (ADR-0048) + **очередь рычагов §0.5** (E1–E11 / N1–N4 / T1–T8): непрошедший вариант заменяется следующим, GPU-волны безусловны. Основания: зонд [bm-p0](../reports/bm-p0-20261221.md) (`0b767360…`), верификация [bm-p1](../reports/bm-p1-20261221.md) (`a717fb9e…`), аудит [bm-p2](../reports/bm-p2-20261221.md) (`ddfe6c21…`), канон [bm-b0](../reports/bm-b0-20261221.md) (`69ce4d6829…`) и канон пола [bm-b1](../reports/bm-b1-20261221.md) (`9e317019…`) — все канон==RERUN ×2, `test` не читался. **База OOF:** n1 H24/c48/SL2/TP2 EVg 30.0 (nw_free 6.96), n1 H24/c48/SL2/TP4 EVg 41.4 (nw 6.11, mean +1.65 %/мес, p5 −4.77, worst −7.80), оракул 178.4/315.6. **Верифицировано:** геометрия — nested-гиперпараметр (train→val +13.7 бп: n1 15.3 → 29.0; TP4 — свойство val-окна: train 27.8/val 71.6); rv-гейт НЕ рычаг (41.4 → 26.8 при rv≥0.7); β книги к EW −0.021 (нейтральна, R² 0.0005); **расширение 153→247 ОПРОВЕРГНУТО замером B2** (E9: 205 имён ≥1000 дн в 1m-лейке → hourly-QA даёт 118 ⊂ 153, 0 новых; недостижимо ни при каком пороге; 35 ядерных имён <1000 дн в лейке). **Хвост (аудит BM-P2: нормальная аппроксимация неверна — c_p5 ∈ [1.08,1.48], c_worst ∈ [1.17,3.68]; вывод «×3.7 к EV_net/SD» снят):** без контроля worst ≈ −4…−5 % при mean 3 % (у оракула H8/TP2 −4.76 %); **пол −2.0…−3.0 %: clip-оценка BM-P1 §E (1.65→2.01, worst→−2.50) ОПРОВЕРГНУТА замером B1'** (пол УХУДШАЕТ mean и углубляет maxDD). **Требуемый EV_gross (BM-P2, самосогл.: lift падает с ростом mean):** 60.5 бп (n1 H24/TP4, nw 6.11; наивно 57.6) / 56.9 (H24/TP2) / 49.7 (H16/TP2) / 42.8 (H8/TP2) / 54.8 (nw 7.0) / 49.8 (nw 8.0) ⇒ остаток **+13…+19 бп** (лучшая строка −19.1; без пола 63.6). Мост `R_мес ≈ nw_free × (EV_gross − 14.5)/100 + lift`, `nw_free = (сделок/мес)/5`; **рывок хвоста — через T4–T7/риск-сайзинг, а не пол T1–T3** (числа ниже). **Волны (ревизия 4: GPU-волны безусловны, очередь рычагов §0.5 — непрошедший вариант заменяется следующим, остановки нет): B0 — ЗАКРЫТ 2026-12-21** (канон `69ce4d6829…` == RERUN ×2; VER-20261221-001; EXP-20261221-001; тесты 12/12, гейт 268): якоря OOF зафиксированы — база **n1 H8/TP2 EVg 17.4 / nw 10.12**, WP **n1 H24/TP2 30.0 / 6.96**, якорь **n1 H24/TP4 41.4 / 6.11** (mean +1.65, p5 −4.77, worst −7.80), N3 H16/TP2 26.8 / 8.23, b1 H24/TP4 29.3/5.24, оракул **178.4 / 315.6**; **placebo n=100 p 0.0099×3, FDR 3/3** (H2 p0.09 @10 перм был пределом мощности); **тариф E11 = 10 бп RT (+4.5 к EV_net)**; требуемый EV (самосогл.) 56.9/60.5 ⇒ gap(sc) **−26.9/−19.1** (источник очереди E/N) → **B1' — ЗАКРЫТ 2026-12-21: KILL T1–T3 (канон `9e317019…` == RERUN ×2; VER-20261221-002 2/2; EXP-20261221-002; гейт 268+12; judge v3 `bm_floor_judge.py`, `floor=None` ≡ v2 бит-в-бит — якоря B0 воспроизведены):** простой месячный пол НЕ переводит хвост — worst < −3 на всех уровнях (n1 H24/TP4 −7.8…−8.69; TP2 −6.19…−9.72), **maxDD углубляется** (−17.78→−26.91…−38.2), **mean падает** на −0.77…−0.95 пп, `candidates=[]`; причины (gap-провалы 2020-03/2021-12/2023-02, пол в кэше на проседаниях 34 триггера, NaN-close) — journal/EXP. **Clip-оценка BM-P1 §E завышена** → очередь хвоста **T4** (пол по `dd21`), T5 (двухступенчатый), T6 (дневной стоп+пол+кулдаун), в B7 — T7 (conformal-абстенция+мета) + риск-сайзинг → **B2 — ЗАКРЫТ 2026-12-22** (`df-b1-20261221` 153u: канон `a3df12aa…` == RERUN ×2, 10/10 инвариантов, 1 197 785 obs / 20 087 слотов / n_test 0 / val 14.98 %, train ≤2024-06-03 / val ≤2025-04-23; индекс == df-h1 byte-copy; VER-20261221-003 PASS 2/2; **E9/u247 ОПРОВЕРГНУТ** — hourly-QA даёт 118 имён ⊂ 153 (0 новых), 35 ядерных <1000 дн в лейке ⇒ u247 снят, артефакт удалён; тег `bm-B2-done`) → **B3 — ЗАКРЫТ 2026-12-22** (commit `53126cf` + тег `bm-B3-done`; канон `0912f9cae5b125a0…` == RERUN ×2, same_S m0a/m0b, OOF 1 117 419; VER-20261221-004 PASS 2/2; EXP-20261221-004; тест-гейт 303 (12 новых); GPU ~53 мин ≤ 1 ч; n_test=0, max_day=VAL_END): **M0a GBDT EVg 4.7 (Δ −36.7, CI [−67.6,−5.8]) / M0b MLP-4heads EVg 25.0 (Δ −16.4, CI [−45.2,+12.4]) к n1 H24/TP4 41.4 — FAIL (Δ<+5) ⇒ E2 «df-b1 даёт Δ дешёвыми моделями» снят**; абляции M0a H24/TP4 (реюз S): full 4.7 → no_seq −6.0 (ядро — sequence), no_subhour 0.3, no_cross 8.0 (cross — мин/отриц.; рычаг — архитектура) → **B4 — ЗАКРЫТ 2026-12-23** (commit `0e6166c` + тег `bm-B4-done`; канон `0b72a2e6…` == RERUN ×2 + A1 ×3 с нуля; VER-20261221-005 PASS 2/2 (A1 10/10 + A2 9/9); EXP-20261221-005; гейт 315 (12 новых); GPU train ~3.1 ч ≤ 6 ч + VER ~5.5 ч; n_test=0, max_day=VAL_END): **M1 crossformer EVg 18.4 (Δ −6.6, CI [−41.8,+28.6]) / M4 GRU EVg −24.3 (Δ −49.3, CI [−82.1,−16.5]) к M0b 25.0 — FAIL (Δ<+3 ∧ CI∌0) ⇒ архитектуры сняты числами**; абляции M1 (anchor 18.4): no_subhour −1.5 (субчас — осн. сигнал), no_interstock 10.9, no_cross 16.4 (мин.); placebo m1 0.0732 / m4 0.0244 (анти-α) → **B5 (ТЕКУЩАЯ: M2 multi-resolution 1m-энкодер + M6 длинный lookback условно; GPU ≤6 ч, T-20261221-76; ΔEV к M0 ≥ +3 бп с CI — иначе снимается числами)** → B6 (обучение: EV-loss, SPO+, CVaR, event-веса, M5 MoE) → B7 (ансамбль + политика + OOF-книга + отчёт T-20261217-54) → B8 (freeze + один `test`). Минимум плана — обучены ≥3 семейства (M0 + два из M1/M2/M4/M5/M6). [PROMPT-20261221u-short](research/PROMPT-20261221u-short.md), [ADR-0047](decisions/ADR-0047-bigmove-geometry-sequence-ensemble.md) и [ADR-0048](decisions/ADR-0048-hard-monthly-floor.md) (приняты; пол = вариант T1, не гейт; дополнен результатом B1'), T-20261221-73…81 (AMEND-1…4); ≤11 д, ≤24 GPU-ч; T-20261217-54 — единственный числовой порог)


**Обновление-71 (2026-12-24) — дозапись: B5 закрыт, B6 открыт.**

- B5: commit `6f17e00` + тег `bm-B5-done`; канон `8b9f82f50954a768…` == RERUN ×3 (bit-identical) + A1 с нуля ×2 (S byte-идентичен строителеву, sha `a3361072…`); VER-20261221-006 PASS 2/2; EXP-20261221-006; гейт 327 (12 новых, `tests/test_bm_m2.py`); GPU 5.16 ч ≤ 6 ч, VRAM 0.51 ГБ; n_test=0, max_day=VAL_END 2025-04-23; judge v2==v3(floor=None) на 9 книгах.
- **M2 anchor H24/c48/SL2/TP4 EVg −0.9** (se 12.38, Δ к M0b 25.0 = −25.9, CI [−59.2,+7.4] ∋0, nw 3.68 (18.38 сд/мес), mean −0.569 %/мес, p5/worst/maxDD −5.21/−9.74/−60.8, EVnet10 −10.9); placebo p **0.9268** (40 перм); все 9 геометрий Δ<0 (H8/TP4, H16/TP3 — значимо хуже). **FAIL (Δ<+3 ∧ CI∌0) ⇒ multi-resolution fusion снят с числами**; рабочие — M0/GBDT.
- **Абляции (full −0.9, реюз канон-S; все ветви fusion нетто-отрицательны):** no_5m 5.6 / no_15m 9.3 / no_hourly 16.6 / no_cross 21.1 (лучшая < 25.0; 5m — самая ценная ветвь, cross — наиболее вредна ⇒ B6: ядерные ветви 5m/15m/hourly без cross). Канон-отчёт не перезаписан (`confirmed=True`); `-ablate.run.json` used_canon_S:true / ablation_only:true.
- **M6: триггер недообучения СРАБОТАЛ** (train-OOF EV 87.52 ≥ 1.5×10.52 val, ratio 8.32), **но M6 НЕ обучался** — в immutable df-b1 нет тензора 64–128 hourly (hourly_seq L=32, по манифесту); новый тензор = новый data-артефакт вне скоупа (нужен ADR).
- **NOTE (не-материально, VER-20261221-006):** `-ablate.json` payload A1 `160d6d7d…` vs builder `217da4d7…` — научный вывод байт-идентичен (после вырезки эфемерных полей ТОЧНО, 18307 симв.); отличаются только metadata `ablation.fit_s_total`/`max_mem_gb` и построчные `fit_s` (времена).
- Очередь §0.5 → **B6 (T-20261221-77: обучение, decision-focused EV-loss/SPO+/CVaR/event-веса/MoE M5; контроль = rank-CE refit M0b на тех же фолдах; ΔEV ≥ +3 бп с CI; GPU ≤4 ч)** — открыт. `test` не читался.

**update-71 (2026-12-24) — §0 «BIGMOVE-1H» до B5 (verbatim, дозалит при update-72; архивная копия §0 перед переходом к B6/B7):**
## 0. Сейчас — 2026-12-24, обновление-71 (**[PLAN-20261221u «BIGMOVE-1H», ревизия 4](research/PLAN-20261221u-bigmove-1h.md)** — действующий: ловля крупных часовых движений ансамблем sequence-моделей + **жёсткий месячный пол** (ADR-0048) + **очередь рычагов §0.5** (E1–E11 / N1–N4 / T1–T8): непрошедший вариант заменяется следующим, GPU-волны безусловны, остановки нет. Основания: зонд [bm-p0](../reports/bm-p0-20261221.md) (`0b767360…`), верификация [bm-p1](../reports/bm-p1-20261221.md) (`a717fb9e…`), аудит [bm-p2](../reports/bm-p2-20261221.md) (`ddfe6c21…`), канон [bm-b0](../reports/bm-b0-20261221.md) (`69ce4d6829…`), канон пола [bm-b1](../reports/bm-b1-20261221.md) (`9e317019…`) — канон==RERUN ×2, `test` не читался. **База OOF:** n1 H24/TP2 EVg 30.0 (nw_free 6.96), **якорь n1 H24/c48/SL2/TP4 41.4** (nw 6.11, mean +1.65 %/мес, p5 −4.77, worst −7.80), оракул 178.4/315.6. **Верифицировано:** геометрия — nested-гиперпараметр (train→val +13.7 бп: n1 15.3→29.0), rv-гейт НЕ рычаг (41.4→26.8), β книги к EW −0.021, **153→247 ОПРОВЕРГНУТО замером B2/E9** (hourly-QA 118 ⊂ 153, 0 новых). **Хвост (аудит BM-P2: нормальная аппроксимация неверна — c_p5 ∈ [1.08,1.48], c_worst ∈ [1.17,3.68]; «×3.7 к EV_net/SD» снят):** без контроля worst ≈ −4…−5 % при mean 3 %; **пол T1–T3 УБИТ замером B1'** (clip-оценка BM-P1 §E опровергнута — пол ухудшает mean и углубляет maxDD) ⇒ **рывок хвоста — через T4–T7/риск-сайзинг, а не пол T1–T3**; требуемый EV_gross (BM-P2, самосогл.: lift падает с ростом mean) ≈ 60.5 (n1 H24/TP4, nw 6.11) / 56.9 (H24/TP2) / 42.8 (H8/TP2) ⇒ остаток **+13…+19 бп**; мост `R_мес ≈ nw_free × (EV_gross − 14.5)/100 + lift`, nw_free = (сделок/мес)/5, тариф **E11 = 10 бп RT**. **Рабочая модель — M0/GBDT**; архитектурные рычаги исчерпаны числами: M1 crossformer 18.4 / M4 GRU −24.3 (B4), M2 multi-res −0.9 (B5) — все FAIL Δ<+3 к M0b. **Волны (GPU-волны безусловны, очередь §0.5 — непрошедший вариант заменяется следующим): B0 ✓ 2026-12-21** (канон `69ce4d6829…` == RERUN ×2; якоря OOF: база n1 H8/TP2 17.4 / WP n1 H24/TP2 30.0 / якорь n1 H24/TP4 41.4, N3 26.8, b1 29.3; placebo n=100 p 0.0099×3, FDR 3/3) → **B1' ✓ 2026-12-21** (KILL T1–T3, канон `9e317019…`; VER-20261221-002 2/2) → **B2 ✓ 2026-12-22** (`df-b1-20261221` 153u: канон `a3df12aa…`; 1 197 785 obs / 20 087 слотов / n_test 0 / val 14.98 %; E9/u247 опровергнут) → **B3 ✓ 2026-12-22** (канон `0912f9ca…`, commit `53126cf`; M0a GBDT 4.7 / **M0b MLP-4heads 25.0** Δ<+5 к n1 41.4 — FAIL, рабочие M0/GBDT) → **B4 ✓ 2026-12-23** (канон `0b72a2e6…`, commit `0e6166c`; M1 18.4 / M4 −24.3 Δ<+3 к M0b — FAIL; субчас — осн. сигнал M1) → **B5 ✓ ЗАКРЫТ 2026-12-23** (commit `6f17e00` + тег `bm-B5-done`; канон `8b9f82f5…` == RERUN ×3 + A1 с нуля ×2; VER-20261221-006 PASS 2/2; EXP-20261221-006; гейт 327; GPU 5.16 ч ≤ 6 ч; n_test=0, max_day=VAL_END): **M2 multi-res 5m/15m/hourly+auc+cross+market EVg −0.9** (se 12.38, **Δ к M0b 25.0 = −25.9, CI [−59.2,+7.4] ∋0**, nw 3.68, mean −0.569 %/мес, placebo **0.9268**) — **FAIL ⇒ multi-resolution fusion снят числами**; абляции (все ветви fusion нетто-отрицательны): full −0.9 → no_5m 5.6 / no_15m 9.3 / no_hourly 16.6 / no_cross 21.1 (лучшая < 25.0; 5m — ценная ветвь, cross — вреден в ансамбле ⇒ B6 без cross); **M6-триггер сработал (train-OOF 87.52 ≥ 1.5×10.52, ratio 8.32), НЕ обучался** — нет тензора 64–128 hourly в df-b1 (hourly_seq L=32; новый data-артефакт вне скоупа, нужен ADR) → **B6 (ТЕКУЩАЯ: обучение — decision-focused EV-loss, SPO+, CVaR-по-месяцам, event-веса `1+α|ret|/σ`, MoE (M5) 3 эксперта; GPU ≤4 ч, T-20261221-77; **контроль = rank-CE** refit M0b-арх на тех же фолдах (гейт ≈25.0 в 2·se, иначе блок прогона); ΔEV к контролю ≥ +3 бп с CI∌0 — иначе снимается числами)** → B7 (ансамбль + политика + OOF-книга + отчёт T-20261217-54; хвост × геометрия, пол вкл/выкл) → B8 (freeze + один `test`). Минимум плана — обучены ≥3 семейства (фактически M0+M1+M2+M4). [PROMPT-20261221u-short](research/PROMPT-20261221u-short.md), [ADR-0047](decisions/ADR-0047-bigmove-geometry-sequence-ensemble.md), [ADR-0048](decisions/ADR-0048-hard-monthly-floor.md) (приняты; пол = вариант T1, не гейт; дополнен результатом B1'), T-20261221-73…81 (AMEND-1…4); ≤11 д, ≤24 GPU-ч; T-20261217-54 — единственный числовой порог).

**Закрытый план — [PLAN-20261220t «HARVESTER-1H»](research/PLAN-20261220t-hourly-harvester.md)** (H0–H2 закрыты 2026-12-21; детали — [архив §0](archive/STATE-history-2026-12.md), journal/2026-12-21): judge v2 (ADR-0045), честный OOF-остаток b1/n1 EVg 16.1/17.4 бп (placebo p 0.091, FDR 2/3), первый прогон H2 аннулирован (loader dtype bug, ADR-0046); `test` не сжигался (ADR-0044); [PROMPT-20261220t-short](research/PROMPT-20261220t-short.md), [ADR-0046](decisions/ADR-0046-loader-dtype-from-manifest.md).


**Предыдущий план (закрыт 2026-12-20): [PLAN-20261219s «DATA-FIRST → GPU-NN»](research/PLAN-20261219s-data-first-gpu-nn.md)**,
[PROMPT-20261219s-short](research/PROMPT-20261219s-short.md), [ADR-0042](decisions/ADR-0042-data-first-gpu-nn-ban-derived-gates.md) + [ADR-0044](decisions/ADR-0044-test-only-on-goal-achieved.md), T-20261219-61…66; D0–D4 (**done**, кандидата 3 %/мес нет) → **D5 не запускался** (ADR-0044, `test` не сжигается); ≤10 д, ≤26 GPU-ч)

**Предыдущие (история, закрыты):** [PLAN-20261218p «GOAL-3»](research/PLAN-20261218p-goal3.md) (ADR-0041) и
[PLAN-20261217n «HOURGLASS-PORTFOLIO» (рев. 3)](research/PLAN-20261217n-portfolio-hourglass.md)
(ADR-0036…0040; теги `hg-H0-done`…`hg-G2-done`, `hg-goal3-final`) — итоги ниже в этом §0. Ветка `wip/lp-net`.

**Ревизия 3 (запрос владельца, 2026-12-17):** объект — портфель, которым модель управляет каждый час
(состояние + рынок + 100–300 имён → enter/add/trim/hold/exit/flat; `f_i ∈ [0.25 %, 1.5 %]`, Σrisk ≤5 %,
экспозиция ≤100 % без плеча; режимы invested/defensive/**cash**; пустой портфель штатен; cost-aware
act ⇔ E[improvement] > cost + δ, гистерезис; cost drag ≤0.30 %/мес). **Гейт T-20261217-54:**
`mean ≥ 3.0 %/мес ∧ p5 ≥ −3.0 ∧ worst ≥ −3.0 ∧ maxDD ≥ −10 ∧ CI LB>0 ∧ placebo` — единственный числовой
порог. **Параметры (ADR-0038 §8 + ADR-0039/0040):** чекпоинт −3 % → defensive (state-based); SL 2–10 % (или
ATR), **TP ≥ 2×SL всегда**, trailing только вверх; тайминг ADR-0040 (снимок T+5′, вход ≥T+7′, missed ≤1 %).

**История (закрыто; детали — journal/2026-12-17…19, archive/STATE-history-2026-12.md, `reports/hg-goal3-final-20261218.*`):** ревизии 1–2, EVENT-FOUNDRY (E0–E2 FAIL, E3 weak, X5; RT 14.5 бп — признак, не альфа), H0-20261217 (EXP-…004: +0.584/−6.36), GOAL-3 рев. 2 (G0 PASS — судья `judge_rollout_hourly`; G1/G2 FAIL — OOF IC ≤ +0.0114, FDR 0/24; G4 — нет `data/raw/forward`) → терминал «план исчерпан» отменён ADR-0042; продолжение — [PLAN-20261219s](research/PLAN-20261219s-data-first-gpu-nn.md).

**DATA-FIRST (PLAN-20261219s, закрыт 2026-12-20; детали — §3, journal/2026-12-19/20, archive):** D0/D1
диагностика ⇒ **IC ≠ top-k EV**, метрики D3/D4 — top-k EV/precision@k/hit; D2 (payload `6429437e…`)
immutable 153u — 1 197 785 час. баров / 20 087 слотов / 1589 дн (≤2025-04-23, `test` не читался), 37 PIT-фич /
9 таргетов, сплит train 85.02 %/val 14.98 %; кавеат A2 `days_to_div` исправлен; D3 (payload `43b3efaa…`)
лестница L1–L5 → **L3 +0.340/−8.34** (GPU 6.9 ч); D4 (payload `449e8f31…`) cost-aware политика на L2+L3 →
**T-20261217-54 не проходит ни одна книга (≈1/10 цели)**, кандидата 3 %/мес нет; `test` не сжигается (ADR-0044).

**Git и инварианты:** WIP ≤60 мин; конец волны = pytest exit 0 + commit + tag волны (`hg-G<n>-done`/`hh-H<n>-done`) + push
`wip/lp-net --tags` + STATE/NEXT/journal/TRIALS (пре-рег до прогона) + EXP/MDL/VER (reduced 2/2). test не
читался/не сжигался; frozen read-only; цель/риск/сплит 70/15/15/геометрия не менялись; живая торговля запрещена (G7/G8).


> **update-71 → update-72 (2026-12-24):** B6 ЗАКРЫТА (FAIL: decision-focused loss снят числами; канон `854b19e0cede…` == RERUN ×2 + A1 ×3–4 с нуля; VER-20261221-007 PASS 2/2; кросс-сессионный дрейф MLP-обучения B3 25.0 → 7.8, |Δ| 17.2 ≤ 23.34 — открытый пункт харденинга); B7 (ансамбль + политика + OOF-книга, T-20261217-54) — ТЕКУЩАЯ. Детали — STATE §0 update-72, journal/2026-12-24, TRIALS B6 ИТОГ, NEXT B6-итог, EXP/VER-20261221-007.

**update-72 (2026-12-24) — §0 «BIGMOVE-1H» до B7 (verbatim, дозалит при update-73; архивная копия перед закрытием B7):**
## 0. Сейчас — 2026-12-24, обновление-72 (**[PLAN-20261221u «BIGMOVE-1H», ревизия 4](research/PLAN-20261221u-bigmove-1h.md)** — действующий: ловля крупных часовых движений ансамблем sequence-моделей + **жёсткий месячный пол** (ADR-0048) + **очередь рычагов §0.5** (E1–E11 / N1–N4 / T1–T8): непрошедший вариант заменяется следующим, GPU-волны безусловны, остановки нет. Основания: зонд [bm-p0](../reports/bm-p0-20261221.md) (`0b767360…`), верификация [bm-p1](../reports/bm-p1-20261221.md) (`a717fb9e…`), аудит [bm-p2](../reports/bm-p2-20261221.md) (`ddfe6c21…`), канон [bm-b0](../reports/bm-b0-20261221.md) (`69ce4d6829…`), канон пола [bm-b1](../reports/bm-b1-20261221.md) (`9e317019…`) — канон==RERUN ×2, `test` не читался. **База OOF:** n1 H24/TP2 EVg 30.0 (nw_free 6.96), **якорь n1 H24/c48/SL2/TP4 41.4** (nw 6.11, mean +1.65 %/мес, p5 −4.77, worst −7.80), оракул 178.4/315.6. **Верифицировано:** геометрия — nested-гиперпараметр (train→val +13.7 бп: n1 15.3→29.0), rv-гейт НЕ рычаг (41.4→26.8), β книги к EW −0.021, **153→247 ОПРОВЕРГНУТО замером B2/E9** (hourly-QA 118 ⊂ 153, 0 новых). **Хвост (аудит BM-P2: нормальная аппроксимация неверна — c_p5 ∈ [1.08,1.48], c_worst ∈ [1.17,3.68]; «×3.7 к EV_net/SD» снят):** без контроля worst ≈ −4…−5 % при mean 3 %; **пол T1–T3 УБИТ замером B1'** (clip-оценка BM-P1 §E опровергнута — пол ухудшает mean и углубляет maxDD) ⇒ **рывок хвоста — через T4–T7/риск-сайзинг, а не пол T1–T3**; требуемый EV_gross (BM-P2, самосогл.: lift падает с ростом mean) ≈ 60.5 (n1 H24/TP4, nw 6.11) / 56.9 (H24/TP2) / 42.8 (H8/TP2) ⇒ остаток **+13…+19 бп**; мост `R_мес ≈ nw_free × (EV_gross − 14.5)/100 + lift`, nw_free = (сделок/мес)/5, тариф **E11 = 10 бп RT**. **Рабочая модель — M0/GBDT**; архитектурные рычаги исчерпаны числами: M1 crossformer 18.4 / M4 GRU −24.3 (B4), M2 multi-res −0.9 (B5) — все FAIL Δ<+3 к M0b. **Волны (GPU-волны безусловны, очередь §0.5 — непрошедший вариант заменяется следующим): B0 ✓ 2026-12-21** (канон `69ce4d6829…` == RERUN ×2; якоря OOF: база n1 H8/TP2 17.4 / WP n1 H24/TP2 30.0 / якорь n1 H24/TP4 41.4, N3 26.8, b1 29.3; placebo n=100 p 0.0099×3, FDR 3/3) → **B1' ✓ 2026-12-21** (KILL T1–T3, канон `9e317019…`; VER-20261221-002 2/2) → **B2 ✓ 2026-12-22** (`df-b1-20261221` 153u: канон `a3df12aa…`; 1 197 785 obs / 20 087 слотов / n_test 0 / val 14.98 %; E9/u247 опровергнут) → **B3 ✓ 2026-12-22** (канон `0912f9ca…`, commit `53126cf`; M0a GBDT 4.7 / **M0b MLP-4heads 25.0** Δ<+5 к n1 41.4 — FAIL, рабочие M0/GBDT) → **B4 ✓ 2026-12-23** (канон `0b72a2e6…`, commit `0e6166c`; M1 18.4 / M4 −24.3 Δ<+3 к M0b — FAIL; субчас — осн. сигнал M1) → **B5 ✓ ЗАКРЫТ 2026-12-23** (commit `6f17e00` + тег `bm-B5-done`; канон `8b9f82f5…` == RERUN ×3 + A1 с нуля ×2; VER-20261221-006 PASS 2/2; EXP-20261221-006; гейт 327; GPU 5.16 ч ≤ 6 ч; n_test=0, max_day=VAL_END): **M2 multi-res 5m/15m/hourly+auc+cross+market EVg −0.9** (se 12.38, **Δ к M0b 25.0 = −25.9, CI [−59.2,+7.4] ∋0**, nw 3.68, mean −0.569 %/мес, placebo **0.9268**) — **FAIL ⇒ multi-resolution fusion снят числами**; абляции (все ветви fusion нетто-отрицательны): full −0.9 → no_5m 5.6 / no_15m 9.3 / no_hourly 16.6 / no_cross 21.1 (лучшая < 25.0; 5m — ценная ветвь, cross — вреден в ансамбле ⇒ B6 без cross); **M6-триггер сработал (train-OOF 87.52 ≥ 1.5×10.52, ratio 8.32), НЕ обучался** — нет тензора 64–128 hourly в df-b1 (hourly_seq L=32; новый data-артефакт вне скоупа, нужен ADR) → **B6 ✓ ЗАКРЫТА 2026-12-24** (канон `854b19e0cede…` == RERUN ×2 + A1 с нуля ×3–4; VER-20261221-007 PASS 2/2; EXP-20261221-007; гейт 339; GPU ~3.0 ч ≤ 4 ч; n_test=0; **кросс-сессионный дрейф MLP-обучения**: контроль refit M0b сегодня **7.8±10.45** vs канон B3 **25.0** (|Δ| 17.2 ≤ 23.34; модуль с `53126cf` не менялся, данные `a3df12aa…`, fold-1 pearson 0.717 — kernel-float, не баг)): **decision-focused loss FAIL** — ядра Δ к same-day контролю: ev_t0.1 −1.3 / **ev_t1 −7.2** / ev_t10 +0.4 / **spo −12.6** (все CI∋0), рукава: ev_cvar +4.5 (CI∋0) / ev_event1 −28.3 / ev_event3 −13.2 / ev_moe −13.1; placebo control 0.3333 / ev_t10 0.2857; M6-триггер **False** (32.81 vs −1.4, не обучалась) ⇒ **контур «как обучаем» снят числами, рабочий — M0b rank-CE / M0-GBDT** → **B7 (ТЕКУЩАЯ: ансамбль + политика + OOF-книга + отчёт T-20261217-54; хвост × геометрия, пол вкл/выкл)** → B8 (freeze + один `test`). Минимум плана — обучены ≥3 семейства (фактически M0+M1+M2+M4). [PROMPT-20261221u-short](research/PROMPT-20261221u-short.md), [ADR-0047](decisions/ADR-0047-bigmove-geometry-sequence-ensemble.md), [ADR-0048](decisions/ADR-0048-hard-monthly-floor.md) (приняты; пол = вариант T1, не гейт; дополнен результатом B1'), T-20261221-73…81 (AMEND-1…4); ≤11 д, ≤24 GPU-ч; T-20261217-54 — единственный числовой порог).

**Закрытый план — [PLAN-20261220t «HARVESTER-1H»](research/PLAN-20261220t-hourly-harvester.md)** (H0–H2 закрыты 2026-12-21; детали — [архив §0](archive/STATE-history-2026-12.md), journal/2026-12-21): judge v2 (ADR-0045), честный OOF-остаток b1/n1 EVg 16.1/17.4 бп (placebo p 0.091, FDR 2/3), первый прогон H2 аннулирован (loader dtype bug, ADR-0046); `test` не сжигался (ADR-0044); [PROMPT-20261220t-short](research/PROMPT-20261220t-short.md), [ADR-0046](decisions/ADR-0046-loader-dtype-from-manifest.md).


**Предыдущий план (закрыт 2026-12-20): [PLAN-20261219s «DATA-FIRST → GPU-NN»](research/PLAN-20261219s-data-first-gpu-nn.md)**,
[PROMPT-20261219s-short](research/PROMPT-20261219s-short.md), [ADR-0042](decisions/ADR-0042-data-first-gpu-nn-ban-derived-gates.md) + [ADR-0044](decisions/ADR-0044-test-only-on-goal-achieved.md), T-20261219-61…66; D0–D4 (**done**, кандидата 3 %/мес нет) → **D5 не запускался** (ADR-0044, `test` не сжигается); ≤10 д, ≤26 GPU-ч)

**Предыдущие (история, закрыты):** [PLAN-20261218p «GOAL-3»](research/PLAN-20261218p-goal3.md) (ADR-0041) и
[PLAN-20261217n «HOURGLASS-PORTFOLIO» (рев. 3)](research/PLAN-20261217n-portfolio-hourglass.md)
(ADR-0036…0040; теги `hg-H0-done`…`hg-G2-done`, `hg-goal3-final`) — итоги ниже в этом §0. Ветка `wip/lp-net`.

**Ревизия 3 (запрос владельца, 2026-12-17):** объект — портфель, которым модель управляет каждый час
(состояние + рынок + 100–300 имён → enter/add/trim/hold/exit/flat; `f_i ∈ [0.25 %, 1.5 %]`, Σrisk ≤5 %,
экспозиция ≤100 % без плеча; режимы invested/defensive/**cash**; пустой портфель штатен; cost-aware
act ⇔ E[improvement] > cost + δ, гистерезис; cost drag ≤0.30 %/мес). **Гейт T-20261217-54:**
`mean ≥ 3.0 %/мес ∧ p5 ≥ −3.0 ∧ worst ≥ −3.0 ∧ maxDD ≥ −10 ∧ CI LB>0 ∧ placebo` — единственный числовой
порог. **Параметры (ADR-0038 §8 + ADR-0039/0040):** чекпоинт −3 % → defensive (state-based); SL 2–10 % (или
ATR), **TP ≥ 2×SL всегда**, trailing только вверх; тайминг ADR-0040 (снимок T+5′, вход ≥T+7′, missed ≤1 %).

**История (закрыто; детали — journal/2026-12-17…19, archive/STATE-history-2026-12.md, `reports/hg-goal3-final-20261218.*`):** ревизии 1–2, EVENT-FOUNDRY (E0–E2 FAIL, E3 weak, X5; RT 14.5 бп — признак, не альфа), H0-20261217 (EXP-…004: +0.584/−6.36), GOAL-3 рев. 2 (G0 PASS — судья `judge_rollout_hourly`; G1/G2 FAIL — OOF IC ≤ +0.0114, FDR 0/24; G4 — нет `data/raw/forward`) → терминал «план исчерпан» отменён ADR-0042; продолжение — [PLAN-20261219s](research/PLAN-20261219s-data-first-gpu-nn.md).

**DATA-FIRST (PLAN-20261219s, закрыт 2026-12-20; детали — §3, journal/2026-12-19/20, archive):** D0/D1
диагностика ⇒ **IC ≠ top-k EV**, метрики D3/D4 — top-k EV/precision@k/hit; D2 (payload `6429437e…`)
immutable 153u — 1 197 785 час. баров / 20 087 слотов / 1589 дн (≤2025-04-23, `test` не читался), 37 PIT-фич /
9 таргетов, сплит train 85.02 %/val 14.98 %; кавеат A2 `days_to_div` исправлен; D3 (payload `43b3efaa…`)
лестница L1–L5 → **L3 +0.340/−8.34** (GPU 6.9 ч); D4 (payload `449e8f31…`) cost-aware политика на L2+L3 →
**T-20261217-54 не проходит ни одна книга (≈1/10 цели)**, кандидата 3 %/мес нет; `test` не сжигается (ADR-0044).

**Git и инварианты:** WIP ≤60 мин; конец волны = pytest exit 0 + commit + tag волны (`hg-G<n>-done`/`hh-H<n>-done`) + push
`wip/lp-net --tags` + STATE/NEXT/journal/TRIALS (пре-рег до прогона) + EXP/MDL/VER (reduced 2/2). test не
читался/не сжигался; frozen read-only; цель/риск/сплит 70/15/15/геометрия не менялись; живая торговля запрещена (G7/G8).


> **update-72 → update-73 (2026-12-24):** B7 ЗАКРЫТА (FAIL: ансамбль M0a+M0b/policy/хвост сняты числами; канон `70de7438875de8c6…` == RERUN ×2; VER-20261221-008 PASS 2/2; candidate=false); B8 (freeze+test) НЕ запускается (ADR-0044); очередь §0.5 плана исчерпана числами (остались T8-фон forward ADR-0022 — следующий цикл; E6/M6 — новый тензор 64–128 hourly + ADR). Детали — STATE §0 update-73, journal/2026-12-24, TRIALS B7 ИТОГ, NEXT, EXP/VER-20261221-008.


> **update-73 → update-75 (2026-12-25):** SURGE-1H (PLAN-20261224v рев.7, decision-complete; ADR-0049…0053).
> P0 ✓ ЗАКРЫТА: судья v4 surge_judge_v4.py (канон surge-d0-20261225 == RERUN ×2, payload \ 0cc04fa…\,
> VER 2/2, EXP-20261224-002, тег \sg-P0-done\); геометрия \SL_i=max(2 %, k_sl·ATR20_i)\, \TP_i=4·SL_i\,
> w_i=min(nav/k, 1.5 %/SL_i), пол 0.10 %, Σrisk ≤5 %·NAV; проходная IC 0.135 k=20 → n=9863 EVg 77.1 /
> mean 3.635 / p5 −0.17 / worst −3.00 / maxDD −8.95 (PASS); k_sl=2 3.635 / k_sl=3 3.246 (PASS) / k_sl=1.5 FAIL;
> IC 0.117 вне прохода; 8pct-ветка revoke (только контроль S≤4); канон-P0 = замер (AMEND-2 §0.1c п.1).
> P1 ✓ ЗАКРЫТА — честный FAIL (T-20261224-83 + AMEND-3): df-c1 \df-c1-20261225\ gitignored (62 канона df-h1 +
> micro 20 + cross 13 + cal 8 = f32 [1 197 785 × 103], hard-cut ≤ VAL_END, n_test=0); абляции GPU XGB-CUDA
> purged WFCV 8, blend λ=0.10, парный bootstrap B=1000: base 0.1134 · +micro −0.0088 DROP · +cross −0.0077 DROP ·
> +cal +0.0115 PASS · **full 0.1130 < 0.135 → G2 FAIL**; selected=[base,+cal]=70; канон==RERUN ×2 payload
> \7ec3b882…\; атрибуция base-рефит 0.1134 vs frozen n1 0.1353; VER 2/2 оба артефакта (A1 REPRODUCED / A2 PASS
> 9/9; D1–D3 харденинг P2); EXP-20261225-001, ADR-0053; тег \sg-P1-done\. Следующая волна — P2 (T-20261224-84:
> модели v3 tuned GBDT + MLP + constrained-стек на 70 фичах, G1 ≥0.117 / G2 ≥0.135 ∧ CI∌0 vs n1). См. EXP-20261224-002,
> EXP-20261225-001, VER-20261224-00x, journal/2026-12-25.



## 2026-12-28 update-90 (вытеснено update-91)

## 0. Сейчас — 2026-12-28, обновление-90 ([PLAN-20261227x «SURGE-3»](research/PLAN-20261227x-surge3.md) рев.1): **КАНДИДАТ-4 `G=mlp70` ✗ ЗАКРЫТ 2026-12-28 — ЧЕСТНЫЙ FAIL** (T-20261228-110, `sg3-cand4-FAIL`, EXP-007, VER-015 2/2 PASS (A1 REPRODUCED байт-в-байт `7f1571d2…`/`c2250222…`); открыт сканом T-108 Stage A (`861c5a7e…`, EXP-006): **mlp70 — единственный frozen-скор направленнее gbdt70** — D@8 k8 **+97.7 бп** val, CI 56.9…142.1 ∌0, bot −76.0 (k5 115.7/k4 109.1) ⇒ case SHOT по правилу): deployment k=4/q0.85 (nested-k mode 4 стабилен), n=930 — **mean −0.399** ✗ (train −0.193/val −0.866, ≥3.0) · worst −3.95 ✗ · **maxDD −40.77** ✗ · cost 0.462 ✗ · **CI LB −0.903** ✗ · placebo 0.5547 ✗ · PBO 0.4571 ✗ · FDR 0.3984 ✗ · conc false ✗ · stress20 −0.59 ✗ · by-year 2/7 ✗; k_f_in_45 ✓ · **n_test=0 ✓**; exit-mix time 504/SL 316/dstop 99/**TP 11 (1.2 %)** · ev_gross 2.2/ev_net −12.3 бп. **УРОК: D@8 ≠ книга** — mlp70 (D@8 +97.7) дал ХУДШУЮ книгу, чем gbdt70 (D@8 59.8 → +1.587): топ-|G|-политика + signed-судья (TP почти не реализуется) + падающий val; **frozen P2-скоры ЗАКРЫТЫ целиком (cand1 k=3 / cand2 / cand3 gbdt70 / cand4 mlp70 — все FAIL)**. **Пред. входы:** кандидат-3 (gbdt70 mean 1.587, потолок 2.595 < 3.0; VER-014), диагност-106 (gbdt70 D@8 +70.5 бп), кандидат-1/2, диагноз-105 (0/24) — **входы SURGE-3 ИСЧЕРПАНЫ**. **Лестница S0–S8 ✓** (`sg3-S0…S8-done`, якоря: S1 .6544/.8194 · S2 .3348 · S4 .7683 · S6 .557 · S8 .4095 · q85 .587032). **B0 (Stage B CPU ✓ 2026-12-28, `sg3-B0-done`, EXP-008; канон==RERUN `cbd8c407…`/`cc6c45b7…`):** целевое **Y_book** = реализованная net-доходность длинной позиции геометрии судьи v5 (delay-7, sl=max(2 %,2·ATR20), tp=4·sl, H24/wall48, gap-fill, 7.25 бп/стор.): **D_book@8 val gbdt70 +42.78** (CI 38.7…47.0) > mlp70 +18.55 — порядок = реальные книги ⇒ гейты K1/K2/K3 ✓; **Оракул (G=Y_book, полная frozen-батарея): mean +4.892 %/мес** (CI LB +4.002, placebo 0.0, by_year 7/7, worst 0, maxDD −5.41, cost 0.125, train 6.006/val 2.076, n_test=0) ⇒ **B0-K4: CONTINUE_StageB (mean ≥ 3.0)** — обучение оправдано (кавеат: даже у идеального предиктора val 2.08 < inner-val 3.0 ⇒ полный внутренний маргин маловероятен). **Далее: B1 GPU — обучение предиктора Y_book** (XGB-GPU/NN, df-c1 70 фич frozen, purged WFCV, пре-рег AMEND ДО GPU, kill-gate D_book val) → кандидат → полная батарея → A1 3×2 → единственный test. **`test` не читался.**


## 2026-12-28 update-92 (вытеснено update-93)

## 0. Сейчас — 2026-12-28, обновление-92 ([PLAN-20261227x «SURGE-3»](research/PLAN-20261227x-surge3.md) рев.1): **SURGE-3 закроется очередью дальних — C0 ЗАКРЫТ 2026-12-28 (T-109/AMEND-C0, sg3-C0-FAIL, EXP-010, VER-017 2/2) = ЧЕСТНЫЙ FAIL кирпича, кандидата нет; дальше C1.** Канон==RERUN байт-в-байт (payload `23bf93ca…`, max|dG|=0.0, payload_matches+battery_payload_matches=true). **C0 — L2-ансамбль готовых направленных OOF-скоров `G_B1`+`G_gbdt70`+`G_n1`** (frozen, (20087,153), р_c = sign(G)·per-slot-rank(|G|), декорреляция train-only Spearman |ρ|: gbdt70~n1 0.437 · gbdt70~B1 0.450 · n1~B1 0.241 ≤ 0.70 ⇒ S={все 3}, finite 1 117 419, CPU ~8 мин/прогон — скоры уже обучены на GPU в EXP-005/009, RULES §6 обосновано): **книга ансамбля (судья v5, n=1047): mean +0.384** · p5 −2.49 · worst −3.42 · maxDD −23.07 · cost 0.448 · CI LB −0.187 · placebo p 0.000 · PBO 0.429 · by-year 2019…2025 [5/7 −6/7]. **Ворота C0: mean_ens > max(mean комп.) — 0.384 > 1.948 (gbdt70) ✗ · Δ CI LB −2.432 ✗ · PBO 0.429 ✗ · cost 0.448 ✗ · placebo_n 128 ✓ ⇒ gate_pass=false.** Компоненты: gbdt70 **1.948** (cost 0.647) / n1 −0.086 / B1 +0.138. **НОВЫЙ урок «ансамбль не спасает»:** декорреляция и так ≤0.45, но ранк-усреднение гасит сильного (gbdt70), cost растёт (0.448), узкое место прежнее — конвертация «ранг→исполнение» судьи v5 (B1: D@8≠книга, TP=4·sl ≈3 %). **СУРГE-3 входы на НЕУЛУЧШАЕМЫ книги; C1 5m-тайминг → C2 options IV → C3 forward-фон (нет данных — блокер, идём дальше) → ПЛАН ВЫПОЛНЕН.** test НЕ читался (n_test=0, ADR-0044). update-91 — [архив §0](archive/STATE-history-2026-12.md).
