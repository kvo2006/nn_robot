# A1 — независимое воспроизведение probe-чисел

VER-20261228-019-C2 · brick C2 «options IV (probe)» = NO-GO transition · волна 1 (A1), reduced 2/2 (решение владельца 2026-12-06).
Слепое воспроизведение: все числа пересчитаны независимо с нуля; вердикт автора EXP-20261228-012 НЕ принимался на веру.
Все команды — read-only, venv ./.venv/Scripts/python.exe (Python 3.14.7), Windows PowerShell.

## Проверки

| пункт | evidence (команда + вывод + file:line) | PASS/FAIL |
|---|---|---|
| P1 (артефакты + sha) | Test-Path o.parquet=True, identity=True, lake=True (13 семейств + run.json); sha16(o.parquet)=dbe824451a471444 (hashlib по файл-байтам) — совпадает с dbe824451a47… (TRIALS.md:124, EXP-20261204-002:90); rows=12 940; contract_id nunique=420; day min 2019-01-24 / max 2026-10-08 / nunique 1 211; identity=401 314 SECID / 13 ASSETCODE; физическая сумма лейка по manifest = 24 361 348 строк | **PASS** |
| P2 (покрытие панели) | pd.read_parquet(.tmp/hg_hourly_300.parquet, columns=[secid]) → n_panel=153; пересечение с {SBER,SBERP,GAZP,LKOH,AFLT} = [AFLT, GAZP, LKOH, SBER, SBERP] = 5/153 = 3.27% ≤ 14 (коридор AMEND-C2 «если ≤14») | **PASS** |
| P3 (гранularity) | list(o.columns) = 24 колонки: contract_id + day + 22 o_* (o_atm_iv…o_iv_max_min); day dtype datetime64[ns], N=1 211; внутридневных timestamp-колонок НЕТ. AMEND-C2:5234 — ISS дневные OHLC/SETTLE/OI, внутридневного IV нет | **PASS** |
| P4 (prior REJECTED/NO_GO) | TRIALS.md:124 T-20261204-02 O_* lift-гейт REJECTED (long+short): long max 1.126<1.20 @n≥300; 1.267@n=138<300 хрупкая wfcv 2/5; short max 1.09 wfcv 1/5; TRIALS.md:125 T-03 TCN F5: prec 0.2973<base 0.3664/random, EV −0.235R, ΔF5−F4≈0 → NO_GO; TRIALS.md:126 T-20261204-04 честный NO_GO (test не сожжён); reports/ceiling-OPTIONS-NO-GO.md:3 «честный NO_GO», :82 «опционная дневная информация ISS исчерпана и не помогает»; EXP-20261204-002-O-block-lift-gate.md существует | **PASS** |
| rule (решающее правило) | AMEND-C2 TRIALS.md:5246: «если P2(≤14) ∧ P3(дневные) ∧ P4(prior REJECTED/NO_GO) → C2=NO-GO transition», :5247 «новый расчёт/GPU/обучение НЕ выполняются»; :5249 «если хоть один пункт ломается и остаётся НЕпротестированный дешёвый инжект — малый инжект по шаблону C1». Все ключи выполнены → NO-GO, инжект не требуется | **PASS** |

## Числа

- **n_panel = 153** (unique secid в .tmp/hg_hourly_300.parquet).
- Покрытые equity-тикеры панели (совпадение ASSETCODE-семейств фьюч. опционов → торговые тикеры: SBRF→SBER, GAZR→GAZP, LKOH→LKOH, AFLT→AFLT): **SBER, SBERP, GAZP, LKOH, AFLT = 5 тикеров** (SBERP — преф SBRF-семейства; A1 учитывает его как есть).
- **n covered = 5 / 153, покрытие = 3.27% ≤ 14** ⇒ самостоятельного O_*-канала для 153-панели нет. Прочие 9 семейств (BR/CNY/EU/GOLD/NASD/RTS/SILV/SPYF/Si) — FX/индексы/товары, coverage акций = 0.
- **o.parquet:** sha256[16] = dbe824451a471444; rows = **12 940**; contract_id nunique = **420**; day range = **2019-01-24 … 2026-10-08** (nunique 1 211); 24 колонки (22 o_* + contract_id + day).
- **Внутридневных колонок НЕТ:** единственная временная колонка — day (datetime64[ns], дневная). ISS options — дневные OHLC/SETTLE/OI (ceiling §4.4, AMEND-C2:5234) ⇒ для часовой панели O_* — час-константные повторы дневных значений, нового внутричасового измерения нет.
- Сопутствующие факты: identity = 401 314 SECID / 13 ASSETCODE (Si 75 168, SBRF 54 942, GAZR 53 278, BR 40 714, CNY 36 606, GOLD 33 102, RTS 31 356, LKOH 22 114, EU 19 432, SILV 16 754, AFLT 8 548, SPYF 7 476, NASD 1 824); лейк = 13 семейств × годовые manifest-файлы, сумма rows = 24 361 348 (AFLT 472 631 / BR 2 859 139 / CNY 1 780 224 / EU 1 514 716 / GAZR 3 550 156 / GOLD 2 535 956 / LKOH 1 881 884 / NASD 164 380 / RTS 1 859 937 / SBRF 3 044 158 / Si 3 604 211 / SILV 467 318 / SPYF 626 638).

## Вердикт

**REPRODUCED (PASS).**

P1–P4 полностью воспроизводятся с нуля собственными командами (выводы выше). По пре-регистрированному решающему
правилу (TRIALS.md:5246): P2 (5/153 = 3.27% ≤ 14) ∧ P3 (дневные, нет внутридневных колонок) ∧ P4 (prior
REJECTED/NO_GO: T-02 lift-гейт long+short REJECTED, T-03 F5≡F4, T-04 честный NO_GO, ceiling-отчёт)
⇒ **C2 = NO-GO transition, новый расчёт/GPU/обучение НЕ выполняются** — правило требует именно NO-GO, а НЕ инжект.
Инжект по шаблону C1 не триггерится (нет остаточного НЕпротестированного дешёвого канала: ни ≥15 имён покрытия, ни
внутридневного IV).

**Расхождения/замечания (не влияют на вердикт, зафиксированы):**
1. Имя файла EXP-20261204-002 в этом вердикте = EXP-20261204-002-O-block-lift-gate.md (полное имя; ссылка по ID корректна).
2. run.json лейка rows_total=3 474 934 — это resume-кредит последней инвокации (4 семейства LK/CR/NA/SF), а НЕ физический
   объём лейка; физический = 24 361 348 строк (A1 подтвердил суммой годовых manifest по 13 семействам; та же оговорка —
   VER-20261204-003 MED/LOW, документирована). На числа P-gate влияния нет.
3. Pre-reg AMEND-C2:5227 пишет «coverage 0.8226 по 15 семействам»; identity содержит 13 ASSETCODE-семейств, а
   EXP-20261204-002:89-90 раскрывает «12 семейств 100 %, CR 98.8 %, SF 96.1 %, MMI/PD/PT=0 %». Нюанс формулировки
   количества «семейств» в описании O_*-блока; решающий P2 (покрытие имён 153-панели) меряется по панели и уровня
   вердикта не меняет.
4. Число «семейств» покрытия O_* не является входом P-гейта; P2 = 5/153 воспроизведён A1 независимо.

(Следует из слепого пересчёта; вердикт A2 читается отдельно.)