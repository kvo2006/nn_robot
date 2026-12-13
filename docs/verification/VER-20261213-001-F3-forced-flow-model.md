# VER-20261213-001 — F3 forced-flow структурная модель (GPU) (тег `ff-F3-verified`)

- **Артефакт:** код (`src/nn_robot/models/forced_flow.py`,
  `src/nn_robot/models/m1_encoder.py`, `scripts/ff_f3.py`, `configs/forced_flow.yaml` §`f3`,
  `tests/test_forced_flow.py`, **11 тестов**) + вывод (канон `reports/ff-f3-RUN-<id>.{json,md}`) +
  метрики — материальный.
- **Git SHA:** HEAD канона `d0dba18`; аменда A2 (realized на d_ex OHLC) `605ad86`; пре-рег `1512e39`;
  коммит волны (STATE+journal+TRIALS) `0e49bae`/`d0dba18`.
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

- **Канон:** `RUN-<id>` — payload_sha256 `<...>`; **RERUN** `RUN-<id>` — payload_sha256 **идентичен**;
  фреймы: `val_selected.parquet`/`config_table.parquet`/`val_pred.parquet` (sha 1-в-1); фреймы gitignored
  `data/processed/ff_f3/RUN-<id>/` + manifest.
- **Footprint:** E2DS2 784 {train 574, val 210}; n_val_gate (cost_R notna) <...>; контроли 593; test 293/0.
- **Config-table (A3, 10 конфигов = 5 сидов × encoder on/off):** <...>; seed_median <...>; best_config <...>.
- **Вердикт:** <PASS/FAIL/KILL/BLOCKED> (<краткая причина>).
- **realized** на val: n <...>, mean_net_R <...>, hit <...>, ci_lb <...>, coverage <...>, n_no_path <...>.
- **A0 baseline (val, те же капы):** mean_net_R <...>, hit <...>; **Δ (model−A0) = <...>R**.
- **ECE/Brier** <...>; **placebo** mean <...> / q99 <...>.
- **Audit:** aux_leak_trained 0; n_val_in_trunk 0; n_val_in_cfgsel 0; test read/never-used 293,
  test_in_aggregates 0; coverage <...>.
- **pytest:** полный **<...> passed exit 0**; smoke ×2 byte-identical payload `18a95da5…` (док-фикс Build).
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
| A1 | Независимое байт-репро с нуля | PENDING | (заполнить) |
| A2 | Слепое ревью кода/логики против спеки | PENDING | (заполнить) |

## Волна 2 — данные и статистика

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A3 | Утечки, point-in-time, выживаемость, roll | — (не требуется, reduced-scope) | — |
| A4 | CV, калибровка, CI, множественные сравнения | — (не требуется, reduced-scope) | — |

## A1 — независимый байт-репро с нуля — PENDING

## A2 — слепое ревью — PENDING

## Итог

- **Резолюция:** PENDING.
- **Коммит закрытия:** VER Итог (A1+A2 PASS) + journal + STATE/NEXT + канон/RERUN/A1-repro-отчёты;
  код/данные/канон не менялись. Тег `ff-F3-verified`.
