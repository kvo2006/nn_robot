# Side pairs (W2) — W2

Read-only: test (day > 2025-09-26) не читается. Сплит/цель не меняются.

- **pairs 10883** (не 12 940 — теряются, где одна сторона исключена roll/gap)
- y_long 0.3964 / y_short 0.3434 / pooled **0.3699**
- both 0.0000 / neither 0.2602 / oracle-side **0.7398 = 2.00×**
- d_y day-share 0.223 (остальное — внутри дня)
- unknown asset: 0

Инварианты: schema, y бинарны, d_y∈{-1,0,1}, день-ключ уникален — PASS (validate_side_frame).

