# T1 — front-universe calendar на полном лейке (2026-12-01)

Пересборка T1 после T2-ингеста: daily-лейк = v1 (frozen `RUN-20261128-211210-3fe426b`)
+ v2 (`data/raw/moex_iss_v2/RUN-20261130-214437-b199927/daily`), later-wins. 1m-покрытие —
по v1+v2 candle-лейкам. Код/спека/тесты: `docs/architecture/front-universe.md`,
`src/nn_robot/data/front_v2.py`, `src/nn_robot/data/ingest_v2.py`, `scripts/build_front_universe.py`.

## Результат (run `RUN-20261201-062645-b199927`)

- **Front-строк:** 28 843 · семейств: **16** · контрактов: **523**
- **Gap-дней:** 80 (0.28% от front-строк) · диапазон: **2019-01-10 … 2026-11-30**
- **Coverage pairs (контракт, год):** 624; контрактов с ≥1 1m-днём: **624**
- Против первого прогона (v1 только, 13 152 строки / 7 семейств / покрытие 1m 47%) —
  полный лейк покрывает все 16 семейств и 100% пар с 1m-данными.
- `is_gap` (80) — в основном дни приостановки торгов FORTS 2022-02-28…2022-03-23
  и разрывы на переходах контрактов; обрабатываются в T3 (исключение/гэп-филл).

## QA T2 (run `RUN-20261130-214437-b199927`, стадия qa)

- **Cross-check ISS ↔ T-Invest REST:** 5/5 PASS (текущие front AFZ6, BRZ6, CRZ6, EUZ6, GDZ6;
  n_common 2 964–6 052 мин; max diff ≈ 0.00%, макс 1.4e-14% — float-шум).
- **OHLC-инварианты:** 4 реальных артефакта данных (одна минута 2022-04-27 10:27 UTC у GZM2,
  SFM2, SRU2, SiM2 — `close` вне [low, high]); дефектный печатный тик на стороне ISS,
  не пайплайн. Влияет только на 1m-фичи (не на daily-метки).
- **Coverage 1m < 0.95:** 28 пар = семья MA/mini-index (near-illiquid, уйдёт по liquidity-гейту),
  H2-2022 контракты (AFH2/BRJ2/GZH2/LKH2/RIH2/SRH2 — 16 отсутствующих дней = halt 2022),
  PTU2 (тонкая ликвидность).
- **Duplicate_begin:** 0 после фикса QA-чтения canonical `1m.parquet`
  (раньше ошибочно 523/523 из-за двойного чтения 1m.parquet + месячных зеркал).

## Проверки

- Полный pytest **505 passed exit 0** (в т.ч. регрессионные тесты на оба фикса QA).
- Детерминизм: без сети/рандома; `config_hash` = `42dd7f1ae3653d…`.
- Manifest + SHA256: `data/reference/front_v2/RUN-20261201-062645-b199927/` и
  `data/raw/moex_iss_v2/RUN-20261130-214437-b199927/qa/run.json`.

## Воспроизведение

```powershell
.\scripts\run.ps1 scripts\build_front_universe.py --config configs/universe_v2.yaml `
  --daily-dir data/raw/moex_iss/daily/RUN-20261128-211210-3fe426b `
  --daily-dir data/raw/moex_iss_v2/RUN-20261130-214437-b199927/daily `
  --candles-dir data/raw/moex_iss/candles/RUN-20261128-211210-3fe426b `
  --candles-dir data/raw/moex_iss_v2/RUN-20261130-214437-b199927/candles
```
