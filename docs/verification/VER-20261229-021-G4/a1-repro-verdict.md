# A1 — независимое воспроизведение G4: raw-экран M1a_s + adjusted AMEND (вердикт: PASS)

- **Дата:** 2026-12-29 · **Сессия субагента:** ses_d3e6f5038fferVPT86djaORqyW (raw-экран), ses_d3e07f6c5ffeMwgUrje9GdsXJY (AMEND)
- **Скрипты:** `.tmp/a1_g4_m1a_s_20261229.py` (raw), `.tmp/ver_a1_m1a_s_20261229.py` (raw диагностика, коммит `5a01c84`), `.tmp/ver_a1_g41.py` (adjusted, sha `54a34afe95bc0005688607cfd3090a8ec62b796216f2a4e2cee562bc5f1cbdeb`)
- **Логи:** `logs/console/20261229_*` (raw screen `7bcba095…`, adjusted `d17a7b87…`)
- **Данные:** hourly-панель судьи (153), gbdt70 `G` (`surge-cand3-gbdt70.S.npz`), бел. список `RUN-g2/table.json` (sha `1557d99c…`), allленная `RUN-20261228-g1/universe.json` (73), дивиденды `RUN-20261215-075954-4f86c04/dividends.parquet`.

## Методика (слепая, свой код)

RAW (screen): независимая реализация M1a_s — pre-ex окно [−5,−1] по собственным торговым дням имени, ex = первый собственный день после `last_buy_date`, yield = `dividend_net / close(d_ex−6)`, z по train-событиям (d_ex ≤ 2023-09-12), G = −|z| (short) на днях pre-окна, PIT-гейт `declared_date ≤ день слота`; маска G3 + restrict shortable; `topk_ev_hit` k=5/H=8/cost 14.5 на `masked_panel_copy`.

AMEND (adjusted): собственная реализация add-back — ex = первый **панельный** торг. день после `last_buy_date` (searchsorted `side='right'`), `adj_close = masked_close + Σ dividend_net` для `ex_rank ≤ day_idx` И `declared ≤ слот-день`, NaN маски сохранены; EV_base на adjusted-панели; M1a_l/M1a_s (pre-ex −5..−1) + M1b_l/M1b_s (post +1..+3); sign-перестановки p (B=100, seed 20261229), BH-FDR (4).

## Результат (автор ↔ A1)

RAW-экран (payload `7bcba095…`):

| вариант | EV бп (автор) | EV бп (A1) | Δ |
|---|---:|---:|---:|
| M1a_s | 50.794 | 50.794 | 0.000 |
| M1a_l | −79.794 | −79.794 | 0.000 |
| M1b_l | −25.390 | −25.390 | 0.000 |
| M1b_s | −3.610 | −3.610 | 0.000 |
| EV_base | 9.040 | 9.040 | 0.000 |

AMEND-adjusted (payload `d17a7b8791b0eb1e6d83270c4fff9032790ed1326c74223851649d5366f4a63a`):

| значение | автор | A1 | Δ |
|---|---:|---:|---:|
| EV_base_adj | −5.133 (n 90586) | −5.133 (90586) | 0.000 |
| M1a_s adj | −37.347 (0/7, p 1.0) | −37.347 (0/7, p 1.0) | 0.000 |
| M1a_l adj | +8.347 (4/7, p 0.01, fdr sig) | +8.347 (4/7, p 0.01, sig) | 0.000 |
| M1b_l adj | −19.977 (0/7) | −19.977 (0/7) | 0.000 |
| M1b_s adj | −9.023 (1/7, p 0.04) | −9.023 (1/7, p 0.04) | 0.000 |

Контроль парности `EV_long + EV_short = −2×14.5 = −29.0 бп` — совпал raw (−79.794+50.794) и adj (+8.347−37.347; −19.977−9.023). Add-back/маска/PIT бит-в-бит: события 1085/1085, имён 115/115, `affected_slots` 990859/990859, Σdnet 503 019 334.09/…, `parity_events=True`, `parity_adj_close=True`, `mask_nan_preserved=True`.

## Диагностика (A1, коммит `5a01c84` — пре-рег AMEND)

RAW M1a_s — **артефакт**: панель не dividend-adjusted, механический гэп ex-дня (−div) в H=8 форварде засчитан шорту. У 713/4280 сделок вычет `dividend_net/close` из форварда даёт **net-EV −40.37 бп** (Δ −91.2). Шорт обязан вернуть дивиденд ⇒ raw +50.8 бп не реализуем. Зарегистрировано **до** пересчёта.

## Инварианты

`n_test_read = 0`; panel max `2025-04-23` (заповедник не читался); whitelist sha `1557d99c…` (assert); маска 6 событий/87 слотов; shortable 73. git `5a01c847…`.

## Итог

**PASS** — raw и adjusted числа бит-в-бит; скорректированный итог **overall FAIL** (n_pass=0) подтверждён независимо; гипотеза AMEND (raw M1a_s — артефакт) подтверждена.
