# VER-20261213-001 — F3 forced-flow структурная модель (GPU) (тег `ff-F3-verified`)

- **Артефакт:** код (`src/nn_robot/models/forced_flow.py`,
  `src/nn_robot/models/m1_encoder.py`, `scripts/ff_f3.py`, `configs/forced_flow.yaml` §`f3`,
  `tests/test_forced_flow.py`, **17 тестов**) + вывод (канон `reports/ff-f3-RUN-<id>.{json,md}`) +
  метрики — материальный.
- **Git SHA:** пре-рег `1512e39`; realized-аменда A2 `605ad86`; фикс root-cause NaN `59dd039`;
  smoke ×2 `f50fac6`; **HEAD канона `f50fac6`** (канон `RUN-20261213-094126-f50fac6`).
- **Автор (не проверяет):** opencode (оркестратор — автор артефакта; Build-субагент — исполнитель кода).
- **Оркестратор:** opencode.
- **Критерии приёмки:** `docs/experiments/TRIALS.md` T-20261211-23 (аменды A1–A10, коммиты `1512e39`,
  `605ad86`) и `docs/research/PLAN-20261211i-forced-flow.md` §6-F3: гейт 7 бит на val
  (`EV ≥ 0.72` ∧ `hit ≥ 0.70` ∧ `n ≥ 100` ∧ `CI LB(EV) > 0.30` ∧ `ECE ≤ 0.05` ∧ `Δ vs A0 ≥ +0.15R` ∧
  `placebo q99`), coverage ≥ 0.6 иначе BLOCKED, kill `Δ < +0.05R`; **контракт A1–A10** (см. TRIALS блок
  ~1656–1770): A1 train-only ствол/aux + aux-маска (`aux_leak=0`); A2 конеч-горизонт first-passage
  T=390 (eigenfunction, валидация vs MC 1 %), `EV_R(a,b)=[p_tp·a−p_sl·b+p_to·E[x_to]−c0]/b` c0=cost_R
  без σ-скейла, решётка 19×19 step 0.25, `b ≥ c0/0.069`, **realized на d_ex OHLC frozen-панели**
  (path_day = d_lb пре-эксп, аменда `605ad86`); A3 CPCV-6 OOF-train → конфиг по медиане сида, фит
  train-only, гейт на val; A4 conformal `LB(EV̂) 0.90 ≥ 0.72` селекция + капы ≤1/(secid,d_ex)/≤3/d_ex/
  rate-кап; A5 hinge(EV_LB−0.72) train-only день-кластерный LB (B=2000 seed 20261211); A6 супервизия
  y-finite 387 + y-NaN 380 pooled EB + контроли 593; A7 A0 = слепой Q5 на тех же val+капы (beat +0.15R);
  A8 fp32 NLL/passage/EV вне autocast, bf16 ствол, determinism ×2; A9 энкодер ТОЛЬКО E2DS2 (784/574/210);
  A10 placebo d_ex reshuffle в месяце (seed 20261211, фичи frozen).
- **Масштаб проверки:** по решению владельца (2026-12-06, research-цикл) — reduced-scope **2/2 (A1+A2)**;
  полная 3×2 — только при кандидате/merge в `main` (ветка `wip/lp-net`, не `main`).

## Факты канона (заполнено после прогонов, 2026-12-13)

- **Канон:** `RUN-20261213-094126-f50fac6` — payload_sha256 `c4be12da2f937b6b…`;
  **RERUN #1** `RUN-20261213-121648-f50fac6` — payload **1-в-1**, фреймы 1-в-1
  (`val_selected` `bb5f7b83…` / `config_table` `5214940c…` / `val_pred` `65762de5…`), git `f50fac6`;
  **RERUN #2** — в процессе, байт-сверка ниже (Детерминизм ×2);
  фреймы gitignored `data/processed/ff_f3/RUN-<id>/` + manifest (канон `...-094126-...`).
- **Footprint:** E2DS2 784 {train 574, val 210}; n_val_gate 210 (cost_R notna у всех);
  контроли 593; test 293 (маска только, 0 в агрегатах).
- **Config-table (A3, 10 конфигов = 5 сидов × encoder on/off):** CPCV-6 НЕпуст (n_oof=463 — артефакт
  пустых фолдов smoke-окна не воспроизводится на полном окне); top: seed15+enc 0.096418, seed23+enc
  0.058517, seed11+enc 0.050044, seed7−enc 0.047675, seed15−enc 0.047502, seed19+enc 0.041362;
  seed_median {7:0.0323, 11:0.0412, 15:0.0720, 19:0.0405, 23:0.0492}; best_config seed15/use_enc=true.
- **Вердикт:** **BLOCKED** — conformal-селекция `LB(EV̂) 90 % ≥ 0.72` не выбрала ни одного val-события
  (`n_eligible_val=0/210`) ⇒ realized n=0 ⇒ coverage 0.0 (< 0.6) ⇒ fail-closed BLOCKED, **не false-PASS**.
- **realized** на val: n **0**, mean_net_R/hit/ci_lb **NaN** (нет сделок), coverage **0.0**, n_no_path 0.
- **A0 baseline (val, те же капы):** n=32 (Q5-ранг), mean_net_R **+0.7765R**, hit 0.625;
  **Δ (model−A0) = NaN** (не вычисляем — 0 сделок).
- **Conformal (OOF-train):** n_calib 463, **q=1.4086** (90 % |остаток|), mean_pred_oof **0.0964**,
  mean_actual_oof **0.1201** (mean_resid −0.0237 ≈ несмещён), calib_cov 1.0; max EV̂ на val **0.3998**
  ⇒ max LB −1.0088 ≪ 0.72 — порог недостижим арифметически (не дегенеративная модель, а отсутствие
  ранжирования EV достаточно высоко).
- **ECE/Brier:** ece **0.1937** / brier 0.2560 (n 210, n_pos 111) — ≪ гейта 0.05;
  **placebo** mean/q99 **NaN** (не вычислены — нет выбранных сделок).
- **Audit:** aux_leak_trained 0 (aux_leak_excluded 399 — train-only по конструкции); n_val_in_trunk 0;
  n_val_in_cfgsel 0; test read/never-used **293**, test_in_aggregates **0**; model-входы — только
  E2DS2/frozen (A9).
- **pytest:** полный exit 0 (test_forced_flow.py — 17 passed, CUDA); smoke ×2 byte-identical payload
  `1d673d1f…` (fail-closed BLOCKED coverage 0.0 на narrow-окне; док-фикс Build).
- **Инженерные фиксы до smoke (Build):** (1) `M1Encoder._sum` ±1e9 sentinel → NaN NLL на 592/784
  (пустые вечерние окна); фикс ±inf-sentinel + isfinite-fallback; (2) `ev_mean=−inf` (нерешабельная
  строка) → hinge/loss=inf; фикс finite-masked mean. (3) rules_grid прокинут во все training-пути
  (canon-neutral), smoke b-решётка до рубежа 5.0.

## Пакет контекста

- **Входы (frozen, read-only):** `configs/forced_flow.yaml` §`f3`
  (`events_e2` `RUN-20261210-E2DS2/events_e2.parquet`, `ff0_root` `RUN-20261211-112752-0adeadc`,
  `panel` `RUN-20261208-xsec1/panel.parquet`, `test_n_events 293`); пре-рег TRIALS T-20261211-23;
  план PLAN-20261211i §6-F3.
- **Команды:** `.\\scripts\\run.ps1 scripts\\ff_f3.py` (канон, без `--smoke`);
  `.\scripts\run.ps1 scripts\ff_f3.py --smoke 4` (dev cut);
  `.\scripts\run.ps1 -m pytest -q` (полный); `.\scripts\run.ps1 -m pytest -q tests\test_forced_flow.py`.
- **Запрещено субагентам:** изменять любые файлы в репо (read-only аудит; репро пишет в новый run_id);
  читать полный 1m-лейк (`data/raw/moex_shares/.../candles`), только E2DS2-пути;
  агрегировать test в статистики вне audit-бита; использовать `python` напрямую
  (только `.\scripts\run.ps1`); передавать секреты.

## Волна 1 — воспроизведение и корректность

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A1 | Независимое байт-репро с нуля | PENDING | (заполнить; запускается после RERUN, GPU-очередь) |
| A2 | Слепое ревью кода/логики против спеки | **PASS** | см. §A2 ниже (0 BLOCKER / 0 MEDIUM; 2 LOW) |

## Волна 2 — данные и статистика

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A3 | Утечки, point-in-time, выживаемость, roll | — (не требуется, reduced-scope) | — |
| A4 | CV, калибровка, CI, множественные сравнения | — (не требуется, reduced-scope) | — |

## A1 — независимый байт-репро с нуля — **PASS**

Свежий GPU-канон с нуля (тот же frozen-вход/конфиг, свой run_id): `RUN-20261213-193432-f50fac6`,
git `f50fac6`, **exit 0**, verdict BLOCKED. Команда: `.\scripts\run.ps1 scripts\ff_f3.py` (GPU).

- **Payload** `c4be12da2f937b6b612409531762f667a8f384c9e1e8b30c8b39e382f825dd4b` — **1-в-1** (по контракту
  исключены volatile-ключи `run_id/git_sha/generated_utc/frames/device`; `torch.use_deterministic_algorithms`).
- **Фреймы 3/3 1-в-1** (эталон 094126 vs A1 193432): `val_selected` `BB5F7B8343E2…`(0) ✓,
  `config_table` `5214940C2AD4…`(10) ✓, `val_pred` `65762DE5456F…`(210) ✓.
- **Числа 1-в-1 (все):** n_eligible_val 0/210; realized n 0, coverage 0.0; conformal n_calib 463,
  q 1.4086, mean_pred_oof 0.0964/mean_actual_oof 0.1201; max EV̂ 0.3998, max LB −1.0088;
  ECE 0.1937/Brier 0.2560; best_config seed15/enc 0.096418 (n 463); A0 n 32/+0.7765R/hit 0.625;
  audit 0/0/0; test 293/0; E2DS2 574/210, val_gate 210, controls 593.
- **pytest** `tests\test_forced_flow.py` — **17 passed**, exit 0.
- **Расхождения:** нет (только run_id/generated_utc — исключены из payload, `forced_flow.py:1978`).

## A2 — слепое ревью — **PASS**

Слепой субагент (read-only/CPU, без права CUDA/pytest во время канона): ревью фикс-коммита `59dd039`
(+98/−19, только `forced_flow.py`) + модулей против контракта A1–A10.

- **Fix 1** `_passage_up_vec` 126–195: sentinel `mu→±1.0` только в невыбранной ветке (161–173);
  `torch.where` роутит градиент с весом 0 на невыбранных строках; `p=where(mu==0, b/(a+b), …)` не
  изменён → байт-идентично на выбранных.
- **Fix 2** `passage_finite` 255–256/276: `kapp.clamp(−6,6)` только к eigen/exp-поправкам; `p_up_inf`
  (276) сохраняет истинные µ/σ и ведёт `p_tp/p_sl/p_to`; байт-нейтрально при |κ|≤6.
- **Fix 3** 308–309: `den_safe==raw` при `p_to>1e-9` → частное байт-идентично; вырожденные строки
  обнуляются пре-существующим `where(p_to>1e-9)`.
- **Fix 4** 733–734 + 1121/1146/1176: `logsig`-clamp идентичен при raw∈[−3,2]; NaN-`vol20` маскируются
  `sig_ok`.
- **Runtime:** `.tmp/f3_event_loss_trace.json` (30 эпох: loss 79.88 → 0.5926; `adapter_bias_nan 0`,
  `heads_h0_nan 0`, `enc_head_nan 0`) — epoch-1 NaN устранён; hinge/ev finite-mask (1333–1335).
- **Утечки/аудит:** `load_f3_event_frame` hard-assert `seg∈{train,val}` (757–760); audit 1909–1924
  (test 293/0); A9: энкодер читает только E2DS2 `events_e2.parquet`.
- **Fail-closed:** пустые выборки conformal/placebo/EV-grid → guard + BLOCKED (не false-PASS).
- **Детерминизм:** seeds + `enable_determinism`; smoke ×2 byte-identical (фреймы 1-в-1).
- **LOW (не блокируют):** L1 `mu_hat.detach()` на нечётных эпохах только при `cfg.smoke>0` (smoke-путь
  ≠ canon; известно, задокументировано); L2 счёт тестов в доках 11→17 (non-material, исправлено).

## Итог

- **Резолюция:** PENDING → **BLOCKED, verification reduced-scope 2/2 PASS (A1+A2)**.
  Канон `RUN-20261213-094126-f50fac6` payload `c4be12da…`, verdict **BLOCKED** (0 selected ⇒ coverage 0.0);
  честная интерпретация — модели EV̂ (max 0.3998R) не достигает conformal-порога LB≥0.72 при q=1.4086;
  модель несмещена OOF (0.1201 vs 0.0964), не дегенеративна, но канал отбора даёт пустой портфель ⇒
  **F3-модельный канал M1 не финансирует F4/F5**; M1 в книге остаётся в непрерывной форме E1
  (Q5 net R 0.558). Детерминизм ×3: канон == RERUN #1 `121648` == RERUN #2 `165048` == A1 `193432`
  (payload `c4be12da…` + фреймы 1-в-1, все на `f50fac6`).
- **Коммит закрытия:** VER Итог (A1+A2 PASS) + journal + STATE/NEXT + канон/RERUN×2/A1-repro-отчёты;
  код/данные/канон не менялись. Тег `ff-F3-verified` (+`ff-F3-done`).
