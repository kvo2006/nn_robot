# T1 — front-universe calendar, первый прогон (2026-11-30)

Полный отчёт: `reports/front-universe/front-RUN-20261130-201034-60f3316.md|json`
(артефакты на диске, в git не коммитятся). Код/спека/тесты: `docs/architecture/front-universe.md`,
`src/nn_robot/data/front_v2.py`, `scripts/build_front_universe.py`, `tests/test_front_v2.py`.

## Результат (v1-лейк `RUN-20261128-211210-3fe426b`)

- **Front-строк:** 13 152 · семейств: 7 (Si, RI, BR, GD, SR, GZ, CR) · контрактов: 274
- **Gap-дней:** 35 (0.27%) · диапазон: 2019-01-10 … 2026-11-27
- **Покрытие 1m:** 151/320 пар «контракт-год» ≥ 0.95 (47%); 154 контракта имеют ≥1 1m-день
- **Скоуп T2:** daily+1m для 9 недостающих семейств (SV, EU, AF, LK, PT, PD, MMI, NA, SF)
  и 1m для front-контрактов без свечей (BRF*, SRZ*, SRU9…), затем пересборка T1 на полном лейке.
- **Качество roll:** 31 switch на семейство в год (~ по экспирациям), gap-дней < 0.3%,
  `front_switch`/`days_to_expiry`/`is_roll_window` в календаре.

## Проверки

- `tests/test_front_v2.py` — 10 passed; полный pytest **457 passed exit 0**.
- Детерминизм: без сети/рандома; `config_sha256` = `42dd7f1ae3…` во всех артефактах.
- Manifest + SHA256: `data/reference/front_v2/RUN-20261130-201034-60f3316/`.

## Воспроизведение

```powershell
.\\scripts\\run.ps1 scripts\\build_front_universe.py \\
  --config configs/universe_v2.yaml \\
  --daily-dir data/raw/moex_iss/daily/RUN-20261128-211210-3fe426b \\
  --candles-dir data/raw/moex_iss/candles/RUN-20261128-211210-3fe426b
```
