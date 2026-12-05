# Ceiling-отчёт — PLAN-20261204 «no-wait» / опционная информация (ADR-0023, TRIALS T-20261204-01..04)

- **Дата:** 2026-12-05 · **Ветка:** `wip/no-wait-options` · **Вердикт:** **честный NO_GO** — test не читался, не сожжён; живая торговля запрещена (G7/G8 нет).
- **Пре-registration:** [TRIALS.md](../docs/experiments/TRIALS.md) T-20261204-01..04, [ADR-0023](../docs/decisions/ADR-0023-no-wait-and-judge-cluster-fix.md) §1: «при `lift < 1.20` — честный NO_GO с ceiling-отчётом; test не читается».
- **Гипотеза цикла:** опционная поверхность ISS 2019–2026 (Black-76 IV, блок `O_*` 22 фичи, F5 = F4 + O_*) добавляет ранжирующую информацию, которой не хватило в F4 → TCN на F5 даст `hit ≥ 0.70` @ 8–10 сделок/мес.

## 1. Что выполнено (все шаги плана, числа измеримы)

| Шаг | Артефакт | Результат |
|---|---|---|
| T-01 ингест | `data/raw/options_history/RUN-20261204-142502-dbebb05` | **13/13 семейств × 1962/1962 дн**, физический лейк **24 361 348 строк** (run.json `rows_total=3 474 934` — resume-кредит 4 до-качанных семейств, см. трекер VER-20261204-003), 0 errors (resume 2026-12-04) |
| identity | `data/processed/options_identity/RUN-20261204-IDENT-ALL/option_identity.parquet` | 401 314 SECID, by_source lake+decode 311 894 / desc 82 154 / listing 7 250 / none 16 (0.004 %, десятичные страйки SILV, NaN по контракту); **decoder_mismatch 0**; sha `53bf6720…` |
| O_* блок | `data/processed/features_v4/O/v1/o.parquet` | 22 фичи, 12 940 ключей, **0 дроп**, coverage 0.8226 (12/15 семейств 100 %; CR 98.8 %, SF 96.1 %, **MMI/PD/PT 0 %** — опционов нет, NaN-маска); sha `dbe82445…` |
| F5 | `data/processed/features_v5/F5/v1/f5.parquet` | 25 880 строк, 0 дроп, **182 = 160 F4 + 22 O_***, split 17 512/4 224/4 144; sha `a64bf55b…` |
| T-02 lift-гейт | `reports/w1-O-long-W1-O-ALL-long.{json,md}`, `reports/w1-O-short-O-short-W1-O-ALL-short.{json,md}` | **long REJECTED / short REJECTED** (см. §2) |
| T-03 TCN на F5 | `data/processed/models_v5/D5tcn/v1/RUN-20261205-D5tcn-F5/` | **NO_GO** (см. §3) |
| T-04 | этот отчёт | **NO_GO + ceiling** |

## 2. T-02 — lift-гейт блока O_* (не прошёл)

Критерий (pre-reg): ∃ фича-ячейка (терциль) `lift ≥ 1.20` @ `n_cost_ok ≥ 300` на confirm,
per-cell perm p ≤ 0.05 (999, shared-relabel), WFCV ≥ 4/5, block max-cell null p < 0.05.

| Сторона | global base_cost_ok | лучшая ячейка (lift) | max-cell null emp_p | вердикт |
|---|---|---|---|---|
| long | 0.36037 (n 4 895) | `o_term_spread_13 mid` **1.267** @ n **138 < 300**, wfcv 2/5; при n≥300 макс 1.126 (`o_atm_iv_rank_252 lo`, wfcv 4/5) | **0.052** (obs_max 0.4565 = q95 null → артефакт МС) | **REJECTED** |
| short | 0.37352 (n 4 894) | `o_oi_atm_share lo` **1.09** (n 631, p 0.035, wfcv 1/5) | **0.859** (obs_max < null mean) | **REJECTED** |

- 0 проходных ячеек на обеих сторонах; единственная ячейка с lift>1.20 (long 1.267) имеет
  n=138 < 300 и wfcv 2/5 → не проходит ни одного гейт-бита кроме per-cell p.
- Ни одна O_* фича не даёт самостоятельного ячейки-сигнала ≥1.20 при достаточной n.

## 3. T-03 — TCN на F5 (5 сидов, судья v2) → NO_GO

Запущен как pre-registered (мультивариатная проверка — O_* мог работать только в комбинации).

| Метрика (val, судья v2 threshold, p_raw, cluster-calendar 15 кластеров) | F5 (O_*) | F4-бейзлайн (справка) |
|---|---|---|
| precision@k (n=74) | **0.2973** | 0.2703 |
| always_long base_cost_ok | 0.3664 | 0.3664 |
| random@74 (20 сидов) | 0.3703 ± 0.0479 | 0.3703 ± 0.048 |
| EV_net (c_R_cash) | **−0.235R** | −0.319R |
| AUC-PR (p_raw) | 0.3699 | 0.3718 |
| WFCV PR-AUC (5 сидов) | 0.3637 ± 0.0328 | — |
| per-seed prec | 0.270–0.351 | — |

- **prec 0.2973 < base 0.3664, < random; lift vs base = 0.81x → ранжирование хуже случайного.**
- **ΔF5−F4 ≈ 0** (AUC-PR 0.3699 vs 0.3718, ΔEV +0.08R в шуме) → **O_* не добавила
  ранжирующей информации** к F4. Опционная поверхность (даже в комбинации с F4 через TCN)
  не содержит сигнала, которого не было в дневной/перекрёстной информации.
- p_std 4e-5 (дегенеративная калибровка), conformal q 0.6319 (25/4224 rejected), thr=0.

## 4. Почему «больше данных/фич не поможет» (ceiling-аргумент)

1. **Требуемый lift vs наблюдаемый:** цель hit 0.70 при base_cost_ok 0.3664 ⇔ **lift 1.91x**
   (ADR-0020 требует 1.85x при base 0.379). Наблюдаемые максимумы: ячейка-1.267 (n=138, хрупкая),
   устойчивый при n≥300 — **1.126**, модель на F5 — **0.81x**. Разрыв 1.91x vs ≤1.13x = 1.7–2.3x
   не закрыть ничем в пределах O_*.
2. **O_* — та же информация, что в F4, в другой кодировке:** IV/RV (волатильность уже в
   F4-G1: `x_vol_percentile_252` и пр.), term-spread/put-call (направленный риск уже в carry
   `C_*`), OI-flow (аналог settle/OI `S_*` из W1, уже REJECTED). Новая «информация» не ортогональна —
   поэтому F5 ≡ F4.
3. **Покрытие структурно ограничено:** MMI/PD/PT — 0 % (опционов на них нет), CR/SF опции
   с 2021–2023 (ранние годы NaN), 25-delta smile-Kолонки ~70 % NaN. Сам опционный рынок
   покрывает только крупные ликвидные семейства, которые уже в F4.
4. **Историческая черта ISS options:** только дневные OHLC/SETTLEPRICE/OI — нет стакана/ленты;
   IV-поверхность восстанавливается из settle по 1-му ближнему сроку. Это агрегат, а не
   микроструктура; микроструктурный канал (порядок, дисбаланс) — только W3 forward (ADR-0022),
   уже копится фоном.
5. **Стабильность:** О_*-ячейки 1.2x в long и 1.09x в short нестабильны по WFCV (1–2/5),
   best-ячейка 1.267 — на границе max-cell null (p 0.052). Это классический шум множественных
   сравнений (88 ячеек × 2 стороны).

## 5. Вывод

- Блок `O_*` (22 фичи) **не прошёл pre-registered lift-гейт** (T-02, long+short REJECTED).
- ТCN на F5 (T-03, 5 сидов) — **NO_GO**: prec 0.2973 < base/random, EV < 0, F5 ≈ F4.
- **stop-rule 4 плана: test НЕ запускается/не сожжён.** Живая торговля запрещена (G7/G8 нет).
- **Единственный не дозакачиваемый источник новых данных** — W3 forward-сбор стакана/ленты
  (ADR-0022, automation `aut_2402af8b…`), продолжается фоном (~130 торговых дн).
- Следующий research-цикл — **только на новых данных** (этот цикл зафиксировал: опционная
  дневная информация ISS исчерпана и не помогает).

## 6. Воспроизведение

```powershell
# identity (полный)
.\scripts\run.ps1 scripts\option_identity.py --config configs/options_ingest.yaml --lake data/raw/options_history/RUN-20261204-142502-dbebb05 --run-id RUN-20261204-IDENT-ALL
# O_*
.\scripts\run.ps1 scripts\build_o_features.py --config configs/features_o.yaml --identity data/processed/options_identity/RUN-20261204-IDENT-ALL/option_identity.parquet --lake data/raw/options_history/RUN-20261204-142502-dbebb05 --run-id RUN-20261205-OALL
# F5
.\scripts\run.ps1 scripts\build_f5.py --config configs/f5_store.yaml --run-id RUN-20261205-F5ALL
# T-02 lift-гейт long / short
.\scripts\run.ps1 scripts\w1_lift_harness.py --block data/processed/features_v4/O/v1/o.parquet --block-name O --labels-dir data/processed/labels_v2/RUN-20261203-W02lab-1/long --front data/reference/front_v2/RUN-20261201-062645-b199927/front_calendar.parquet --families-config configs/contract_families.yaml --side long --run-id W1-O-ALL-long --out-prefix reports/w1-O-long
.\scripts\run.ps1 scripts\w1_lift_harness.py --block data/processed/features_v4/O/v1/o.parquet --block-name O --labels-dir data/processed/labels_v2/RUN-20261203-W03lab-short/short --front data/reference/front_v2/RUN-20261201-062645-b199927/front_calendar.parquet --families-config configs/contract_families.yaml --side short --run-id W1-O-ALL-short --out-prefix reports/w1-O-short
# T-03 TCN на F5 (GPU, одна очередь)
.\scripts\run.ps1 scripts\train_d5.py --config configs/train_d5.yaml --run-id RUN-20261205-D5tcn-F5
# судья v2
.\scripts\run.ps1 scripts\eval_harness.py --pred data/processed/models_v5/D5tcn/v1/RUN-20261205-D5tcn-F5/predictions.parquet --segment val --protocol threshold --score p_raw --cluster-calendar data/reference/front_v2/RUN-20261201-062645-b199927/front_calendar.parquet --run-id judge-D5tcn-F5-val-thr
```

## 7. Ссылки

- EXP-20261204-002 (гипотеза/данные/вердикт), TRIALS.md T-20261204-01..04.
- F4-bейзлайн: `reports/eval-judge-D5tcn-F4-val-thr-val.{json,md}` (prec 0.2703, EV −0.319R).
- NOTE-20261203-goal-recovery-NO-GO (предыдущий цикл), ADR-0023, ADR-0022 (W3 forward).
