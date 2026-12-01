# VER-20261201-009 — F2/v1 feature store (E1 GBDT baseline, датасет)

- **Артефакт:** код (`src/nn_robot/data/{features_v2,dataset_v2}.py`,
  `scripts/features_v2.py`, `tests/test_features_v2.py`, `configs/features_v2.yaml`),
  данные (F2/v1 store `data/processed/features_v2/F2/v1`, прогон
  `RUN-20261201-154118`), документы (`docs/architecture/features-v2.md`,
  `docs/decisions/ADR-0016`) — этап E1 (неделя 3) по `docs/PROJECT_PLAN_V2.md`,
  ветка `wip/phase2-v2`.
- **Git SHA:** `be0d5aa` (реализация F2/v1 от E1-A); финальные правки (доки VER, ADR-0016,
  спека, STATE/journal) — финальный SHA пинается по завершении (как в VER-20261201-008).
- **Автор (не проверяет):** E1-A (субагент-реализатор); спецификация — оркестратор
- **Оркестратор:** opencode + владелец (kvo2006)
- **Критерии приёмки:**
  - PIT: daily строго `<= D-1` (исключение — `gap_d0 = OPEN[D]/CLOSE[D-1] − 1`);
    никогда `CLOSE[D]/HIGH[D]/LOW[D]`; 1m не читается (`include_intraday=false`).
  - Группы G1 (daily) + G2 (контракт/фронт) + G3 (cross-asset) — ровно по списку
    спеки §2; полный fixed порядок `FEATURES_V2_SCHEMA` (55 колонок).
  - Сплит: ровно frozen labels run.json (rows 15 799/3 827/3 898, y 1 800/403/362),
    purge=H7, embargo=5; границы до гейтов; assert в коде.
  - Гейт `min_daily_days=30` — PIT, независим от сегмента, drop-stat в manifest
    (не молчаливый дроп; test должен остаться 3 898/0 дропов).
  - ATR-QC: `vol_atr ≡ atr_pct` (допуск 1e-6) на каждой метке — fail-fast иначе.
  - Детерминизм: идентичные входы → идентичные байты parquet; manifest+SHA256+run.json.
- **Пакет контекста (для субагентов):** см. отдельные пакеты A1–A6; ключевые файлы:
  - `docs/architecture/features-v2.md` (спека, включая Прил. A — аудит данных)
  - `docs/decisions/ADR-0016-f2-e1-features-scope.md`, `docs/PROJECT_PLAN_V2.md` §5–6,11
  - `configs/features_v2.yaml`
  - `src/nn_robot/data/features_v2.py`, `dataset_v2.py`, `scripts/features_v2.py`,
    `tests/test_features_v2.py`
  - Артефакты:
    - `data/processed/features_v2/F2/v1/` (515 parquet + manifest.json + run.json)
    - `reports/features-F2-v1.json`
    - Входы frozen: labels `data/processed/labels_v2/RUN-20261201-112000-b4cbe99/long`,
      front `data/reference/front_v2/RUN-20261201-062645-b199927/front_calendar.parquet`,
      merged daily (v1+v2), `configs/contract_families.yaml`

## Заявленные оркестратором цифры (для сравнения)

- Прогон `RUN-20261201-154118` (E1-A): population **23 890/519** (0 лишних/пропущенных
  contract_id против frozen labels), **kept 23 128** (3.19%), **515 parquet**.
- split-assert **PASS**: rows 15 799/3 827/3 898, y 1 800/403/362, дни 1400/299/299,
  границы 2024-07-26/2025-09-26.
- drop_stats: insufficient_daily_days **403** (train 334 / val 62 / **test 0**),
  purged_by_split 366, purged_by_gate_overlap 7 → 396 уникальных сетевых дропов
  (366+396=762 = n_dropped; 76 2 = population−kept? нет: 23 890−23 128 = 762 ✓).
- ATR-QC: **0 несовпадений** (vol_atr ≡ atr_pct на 23 890).
- config_sha256 `e4e460cf…`; детерминизм подтверждён (515/515 parquet sha).

## Предметы волн (в рамках спеки/Прил. A)

1. **Счёт «234 vs 334/403»:** аудит E1-B видел 234 train-строки <30 raw-баров;
   реализация (после `_normalize_daily`, дроп NaN-OHLC) — 403 insufficient (334 train).
   A1 независимо пересчитывает с той же семантикой очистки; A2 проверяет логику.
2. **ATR-QC повторно** (сверка на 100% строк, не выборке).
3. **1m не читается** (G4 off): A3 — доказательство отсутствия чтения 1m в коде
   F2 и в run.json (include_intraday=false).
4. **G3-серии полные** (frac 1.0 всех активов) — гейт не нужен; A4 сверяет.
5. **Обучения ещё нет** — это только feature store; `train_gbdt` — следующий артефакт.

## Волна 1 — воспроизведение и корректность

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A1 | Независимое воспроизведение с нуля | **PASS** | `.tmp/f2_a1/` (verify_a1.py/pit_a1.py/det_a1.py; run-id RUN-20261201-A1-1/-2). Все 6 сверок: (a) population 23 890/519 точно; (b) split rows 15 799/3 827/3 898, y 1 800/403/362, дни 1400/299/299, границы 24-07-26/25-09-26 — свои маски purge=7/embargo=5; (c) гейт 403 (train 334/val 62/test 0/excluded 7), overlap 7, kept 23 128; (d) ATR-QC 23 890/23 890, mismatches 0, max\|diff\|=0.0e00 (свой Wilder-RMA 14 по очищенному daily); (e) **515/515 parquet sha256 == эталонный manifest**; (f) детерминизм: 2 прогона байт-в-байт 515/515. **Item 234 vs 403:** raw-подсчёт аудита = 234 (train); после очистки daily (drop NaN-OHLC placeholder + close==0, та же, что у лейблера: MAU6:10, PTZ1:15) = 403 (train +100→334, val 62, excluded 7) — расхождение только семантика очистки, test 0/0. PIT (300 строк/6 контрактов): шок OPEN[D] меняет только gap_d0; шок CLOSE/HIGH/LOW/VOLUME[D] — ничего. `pytest tests/test_features_v2.py`: **21 passed exit 0**. INFO: git_sha манифеста `a1b4fe5` < HEAD `be0d5aa`, но code_sha совпадает — эталон до финального feat-коммита, артефакты эквивалентны. |
| A2 | Ревью кода/логики против спецификации | **PASS** (4 LOW/INFO) | `file:line` по 11 пунктам; SHA256 кода == code_sha256 в run.json (3/3); G1/G2/G3 = 40 фич против FEATURES_V2_SCHEMA 55; PIT-инвариант `< day` доказан кодом (features_v2.py:533-546) + real-data; ATR-QC fail-fast (441-471, tol 1e-6), очистка idempotent лейблеру (187-209); гейт честный (403/366/7→762, **test 0**), split-assert rows+y (dataset_v2.py:115-135, границы 24-07-26/25-09-26); AU∈[0,1] train-only, cls_w=0 вне train; детерминизм (no RNG/datetime); G4 off (NotImplementedError, нет 1m); тесты 21/21 не-тавтология (golden+shock), полный pytest **529 passed**. LOW: (1) G3 строится из raw-лейка (NaN-OHLC placeholder → ffill≤10) — покрыто аудитом coverage 1.0, нужен daily-QA-фильтр (уже LOW A5); (2) `expected_split=None` → split-assert молча SKIPPED; (3) `_git_sha()` best-effort → null при отказе git; INFO: by_segment без «excluded» (23 524<23 890), totals авторитетны; `_normalize_daily` лишние `.dt.normalize()`/`drop_duplicates` vs лейблер (e2e 1e-12). |

## Волна 2 — данные и статистика

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A3 | Утечки, point-in-time, выживаемость, roll | **PASS** | `.tmp/f2_a3/` (a3_out.json/a3_verdict.md): 10 проверок на real-data. 1) PIT daily: мутации O/H/L/C/Vol/OI в баре D и всех будущих (6 контрактов × 12 строк) — меняется только gap_d0 от OPEN[D], всё прочее 0. 2) G3: 23 128/23 128 == production cross-asset (строка p−1), 0 mismatch. 3) front_switch_lag1: [D]→0, [D−1]→lag1; 0/271 mismatch. 4) OI[D]/VOLUME[D]→0; OI[D−1]/OPEN[D−1] видны (power-контроль). 5) Сплит: max_t1_train 2024-07-25 < bnd 07-26; val/test за границей+embargo; rows 15 799/3 827/3 898, y 1 800/403/362. 6) ручной пересчёт ret_1/gap_d0/vol_atr 300 строк — 0 mismatch. 7) grep: нет чтения 1m/candles; include_intraday=false; check_intraday_flag→NotImplementedError. 8) survivorship: (contract_id,day)==front secid **0/23 890 mismatch**; 302 экспирированных pre-2024 контракта присутствуют (2019–2026). 9) au/cls_w вне train=0; cls_w={0.56429,4.38861}=n/(2n_c). 10) NaN-флаги == isnan по 23 128, нет NaN при конечном прошлом. Не-блокеры: wide 1992 дня ⊂ front 1998 (6 без данных, PIT-безопасно); n_cross_na=155 (ранние строки, NaN+флаг, задокументировано). |
| A4 | CV, калибровка, CI, множественные сравнения | **PASS** (2 MED-guardrail) | `.tmp/f2_a4/` (check_a4.py/g1_pit.py): (1) дни 1400/299/299 = 70.07/14.96/14.96% (≤15% ✔); строки 67.2/16.3/16.6 (INFO, день-ось); y_rate 11.39/10.53/9.29%; (2) гейт 403=334+62+0+7 ✔, 762=403+366−7 ✔, test 0, пост-гейт y_rate 11.48/10.65/9.29; (3) PIT: 226/226 fret_mkt=≤D-1 (max diff<1e-9), мутация CLOSE[D]×1e6 не меняет fret_*/corr (0/226), G1 ret_1/gap_d0 246/246 точно, ATR-QC 23 128/23 128; (4) au∈[0,0.333]⊂[0,1], пересчёт au 0.0 diff, val/test au>0=0, cls_w={0.564,4.389}=n/(2n_c) train-only; (5) сегменты дизъюнктны, test вне фолдов, purge=7/embargo=5 точно frozen; (6) мощность: p=0.04 n=3898 → ~156, Wilson CI [134,182] ≥100; p=0.03 → 117, CI [98,140] **LB 98<100 (держать 4%)**; val 151 → hit CI ≈[0.623,0.767]; (7) детерминизм 10/10 и 515/515 sha, seed=None; (8) честность: гейт PIT, cls_w/au train-only, test — только power. **MED1:** в served-паркете есть label-колонки r_multiple/barrier/is_timeout/is_gap_sl — `train_gbdt` подаёт РОВНО FEATURE_V2_NAMES(40)+cluster+4 `*_na`, не все 55 (иначе протечка таргета). **MED2:** y_rate 11.4→10.5→9.3% значимо (χ² p=0.0006, z=3.98) — режим рынка (по годам 8.0–14.6%, rate test НИЖЕ, не завышен), не утечка; ECE≤0.05 OOF train+val может не переноситься — считать ECE по сегментам и EV по фактической test-rate. |

## Волна 3 — адверсариальная и операционная

| Агент | Роль | Вердикт | Доказательства |
|---|---|---|---|
| A5 | Стресс: гэпы, ликвидность, API, издержки | **PASS** (4 MED → трекер E1) | `.tmp/f2_a5/s{1..6}*.py`: 12 сценариев. S12 truncation-PIT: усечённая история ≤D → 150 строк, 0 расхождений, только gap_d0=OPEN[D]. S7/S7b: 2×пересборка байт-идентична, build==артефакт, assemble порядок-инвариантен. S8: дубли (contract_id,day)=0. S3: меток вне front=0, front не даёт 2 secid/asset/day. S6: purge H=7 — 0 train c t1≥2024-07-26, 0 val c t1≥2025-09-26, val/test не раньше границ. S1: raw daily 145 269 баров — 0 dup/inf/HIGH<LOW/CLOSE<0; CLOSE==0=86 (дроп); в фичах 0 inf. S4: cross_na=155 совпал с аудитом, 0 строк False+NaN, spread макс|diff|=0.0. S5: gap_d0>|10%|=17, макс 21.9% (RIM2 2022-03-24) — реальные halt-reopen 2022 + тонкие MAH3, не коррупция. S2: 4 контракта (BRH9/CRM2/MAM4/MAU4, n 9–14)<30 → полный дроп (корректный гейт). S10: include_intraday=True→NotImplementedError; день вне front/daily→ValueError fail-fast; пустые labels→(0,55) молча (LOW). S11: 1 186 строк/50 контрактов med VOL≤20 (MA/MMI near-illiquid, вне gate). **MED** (трекер E1): MED-1 асимметрия `_normalize_daily` (features дропает dup TRADEDATE, labels — нет; сейчас 0 dup, guard ATR-QC fail-fast); MED-2 OPEN==0 не фильтруется → gap_d0=−1.0 молча (в данных 0 строк, synthetic сломал бы); MED-3 au/cls_w считаются на train до гейта (15 799) vs обучение на 15 465 (~2.1% смещение норм.) — пересчитать в train_gbdt; MED-4 17 выбросов gap_d0 без винзоризации — мониторинг E1. Утечек PIT/inf/NaN/краха нет. |
| A6 | Приёмка, runbook, документация | **PASS** (LOW) | Чек-лист 10/10: (1) артефакты 515 parquet + manifest (per-contract sha256, split_assert PASS) + run.json (config e4e460cf…, git a1b4fe5, code_sha256×3, seed null, split, drop_stats, schema, feature_list/40); (2) команда воспроизведения — `.\scripts\run.ps1 scripts\features_v2.py --run-id …` (LOW: плашка «README/ARCH» в §6 → заменена на точную команду, command в run.json отсутствует); (3) критерии §7 в спека (PIT/gate/split/ATR-QC/детерминизм); (4) docs-as-code (спека+Прил. A, ADR-0016, config, journal, STATE; русский, отн. ссылки); (5) тесты 21 passed, полный pytest **529 passed**; (6) git show be0d5aa — код/конфиг/доки/тесты/отчёт, без данных/логов/токенов; git status — только тикет-доки; (7) цифры тикета==отчёт (23 890/519, 23 128, 762=403+366−7, 334/62/0, config e4e460cf…, 515 parquet, SiZ6 sha 5f8e334); (8) готовность train_gbdt — WFCV/purge/калибровка/≤4% в ADR-0016; **MED1/MED2 перенесены из тикета в ADR-0016+спека §7** (контракт фич 40+cluster+4 `*_na`, ECE по сегментам/факт. rate); (9) честность — критерии до запуска, test не выбирает; (10) идентификаторы/журнал ok (EXP/MDL ещё нет по плану). |

## Итог

- Все 6 PASS: **да** (A1/A2 волна 1; A3/A4 волна 2; A5/A6 волна 3 — слепо, парами)
- Блокирующие замечания: **нет** (BLOCKER/FAIL 0; A2 — 4 LOW/INFO; A5 — 4 MED → трекер E1)
- Что исправлено и какие волны перезапущены: правок в код/данные не требовалось — F2/v1
  воспроизведён байт-в-байт. Документационные замечания A6 закрыты до merge: MED1/MED2
  (контракт фич 40+cluster+4 `*_na`; ECE по сегментам) перенесены в ADR-0016 и спека §7;
  команда воспроизведения зафиксирована в §6; Прил. A спеки — фактура аудита E1-B. Перезапуск
  волн не потребовался (изменения — только docs, не код/данные/метрики).
- MED трекера E1 (из A5, не блокируют merge, учитывать в `train_gbdt`):
  MED-1 асимметрия `_normalize_daily` (dup TRADEDATE; сейчас 0 dup, guard ATR-QC);
  MED-2 OPEN==0 → gap_d0=−1.0 молча (в данных 0 строк; добавить guard);
  MED-3 au/cls_w до гейта (15 799 vs 15 465, ~2.1 %) — пересчитать/документировать на E1;
  MED-4 17 выбросов gap_d0 без винзоризации — мониторинг E1.
- Решение оркестратора: **PASS → merge в main**; затем `train_gbdt` (purged WFCV ≥6, ECE по
  сегментам, порог на val ≤4% селективности, test один раз).
- Подпись/дата: opencode (оркестратор) + владелец (kvo2006), 2026-12-01

> Вердикт без доказательств недействителен. Автор артефакта не может быть проверяющим.
