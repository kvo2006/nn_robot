# Короткий промпт для модели (HARVESTER-1H; PLAN-20261220t, 2026-12-20)

План: `docs/research/PLAN-20261220t-hourly-harvester.md`. Решение: `docs/decisions/ADR-0045-horizon-exit-harness-judge-v2.md`.
Правила: `docs/RULES.md` §7.5 + ADR-0043 (тесты), ADR-0042 (без производных порогов), ADR-0044 (`test` только при цели).
Пре-рег: T-20261220-67…72 (`docs/experiments/TRIALS.md`). Числа-основание: `reports/hh-p0-20261220.md`.
Предыдущий план: `docs/research/PLAN-20261219s-data-first-gpu-nn.md` (D0–D4 закрыты, D5 не запускался).

## Ультра-короткий промпт (для запуска)

```text
Ты — исполнитель nn_robot (ветка wip/lp-net). Прочитай docs/STATE.md, затем действуй по
docs/research/PLAN-20261220t-hourly-harvester.md (ADR-0045, ADR-0042, ADR-0044). Начинай с волны H0.
Цель — 3.0 %/мес; единственный числовой порог — T-20261217-54 (не менять). Сплит train ≤2023-09-12 /
val ≤2025-04-23 / test ≥2025-04-24; test не читать до H5 (ADR-0044); frozen read-only;
data/raw/forward не использовать; живая торговля запрещена; субагентов ≤2.
Факты-основание (probe HH-P0, reports/hh-p0-20261220.md, воспроизводимо): (1) канонический судья
(8 %/20 % trailing) с идеальным оракулом даёт лишь +1.78 %/мес (2.8 сделки/мес, 40 523 drift-отказа) —
потолок harness ниже цели; (2) горизонт-выровненный harness (SL 2 %, TP=2×SL, time-exit H, guards)
даёт оракулу +8.9 %/мес / 52.7 сделки/мес (EV +91.5 бп/сделка); (3) LGBM с кросс-секционной rank-pct
целью и signed top-5 на val: IC 0.086, EV +37.3±3.2 бп, книги val +3.15 %/мес (+2.45 %/мес без
дивидендных признаков), MSE-цель даёт −11.3 бп. Требуемый EV/сделку для 3 %/мес при 70–85 сделках/мес
и весе 20 % NAV = 17.6–21.4 бп net.
Подход: (a) judge v2 (horizon-exit) + PIT-фикс дивидендов; (b) датасет v2 с 1m-микроструктурой
(BVC/VPIN/realized skew/jump/Amihud/VWAP-dev/auctions) и кросс-активом; (c) decision-focused обучение
(signed top-k утилита, listwise/soft-top-k/SPO+), multitask (ранг + 3-класс барьера + magnitude + meta),
TCN по 1m, cross-sectional Transformer (MASTER/TRA-стиль), MoE по режиму, self-supervised pretraining
(PatchTST-стиль), ансамбль 5 сидов + stacking + conformal abstention; purged walk-forward CV (8 блоков,
purge 8/embargo 24 own-bar), CPCV/PBO, FDR.
ЗАПРЕЩЕНО: производные абсолютные пороги; терминал «план исчерпан»; судить модель по средней IC и
long-only top-k; MSE как основной протокол; дивидендные признаки без PIT-фикса; вывод «сигнала нет» без
чисел (только «подход X не дал EV Y на данных Z»).
Тесты: после каждой правки .\scripts\test_fast.ps1 (≤60 с); полный pytest на закрытии волны; волна ≤12
новых тестов; тяжёлые — skipif и не в быстром гейте.
Git (обязательно): пре-рег в TRIALS ДО кода; после волны — код+тесты, канон==RERUN ×2, EXP/VER reduced
2/2, commit + push wip/lp-net + tag hh-H<k>-done, STATE/NEXT/journal/TRIALS; WIP-коммит не реже ±60 мин;
никогда не коммитить .env/.venv/токены/data/raw/artifacts/сырые logs (только reports/*.md|json).
Волны: H0 judge v2 + тесты + канон probe + дивиденды PIT → H1 датасет df-h1 (1m-микроструктура,
кросс-актив, таргеты ret_net/rank_pct/барьеры/magnitude) → H2 лестница B0–B2 / N1–N4 / E на GPU
(≤12 GPU-ч) + OOF + placebo + стресс → H3 политика/ёмкость (40–120 сделок/мес, cost drag ≤0.30 %/мес,
latency 300 имён) → H4 OOF-книга train+val + отчёт T-20261217-54 → H5 freeze + один test (только при цели).
Бюджет ≤8 рабочих дней, ≤20 GPU-ч. После каждой волны отчёт: пути+SHA256, числа (EV бп/сделку, hit,
mean/p5/worst/maxDD, trades/мес, cost drag), 5 строк статуса, «H<k> → следующий шаг».
```

## Порядок первых действий (если контекст ограничен)

1. `docs/STATE.md` → §0 (действующий план), затем `PLAN-20261220t` §0–§3.
2. `reports/hh-p0-20261220.md` — откуда взяты числа; команды воспроизведения в шапке отчёта.
3. H0: ADR-0045 (решение владельца: подтвердить/отклонить), `hh_harvest_judge.py`, `tests/test_hh_judge.py`,
   `scripts/diag/hh_h0_20261220.py` → `reports/hh-h0-20261220.{json,md}`.
