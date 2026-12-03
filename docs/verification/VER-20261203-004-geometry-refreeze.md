# VER-20261203-004 — пере-вывод геометрии метки + решения цикла (3×2)

- **Статус:** **PENDING** (3 волны × 2 субагента не запускались)
- **Дата открытия:** 2026-12-03 · **Ветка:** `wip/goal-recovery`
- **Артефакт на проверке (материальный):**
  - [ADR-0020](../decisions/ADR-0020-label-geometry-refreeze.md) — новая геометрия метки
    `k_sl=1.00, k_tp=1.65, H=30` (замена freeze ADR-0015);
  - [ADR-0021](../decisions/ADR-0021-short-side-and-cross-section.md),
    [ADR-0022](../decisions/ADR-0022-forward-microstructure-collection.md),
    [ADR-0017 amend](../decisions/ADR-0017-edge-screen-gate-and-kpi-tiers.md),
    [ADR-0019](../decisions/ADR-0019-liquidity-filter-nonstationarity.md) (вариант 3);
  - [PLAN-20261203-goal-recovery](../research/PLAN-20261203-goal-recovery.md);
  - `scripts/recheck_geometry.py` + отчёты `reports/recheck-geometry-RECHECK-*.{json,md}`;
  - `docs/experiments/TRIALS.md` (pre-registration).
- **Цель:** цель проекта (hit ≥0.70, LB ≥0.60, n ≥100, 9 %/квартал, DD ≥−3 %,
  ≤10 сделок/мес) **не менялась**; проверить, что решения не ослабляют гейт и что
  числа воспроизводятся.
- **Запрет:** merge в `main` и любые действия по test — только после 6/6 PASS.

## Что должны доказать волны (не подсказывать ответ)

| Волна | Агент | Проверка | Требуемое доказательство |
|---|---|---|---|
| W1 | A1 | Независимое воспроизведение с нуля | повтор `scripts/recheck_geometry.py --grid corridor|final` → те же числа (база 0.379, lift 1.85, b_net 1.585, c_R 0.065) и те же SHA256 JSON; `pytest -q` зелёный |
| W1 | A2 | Ревью кода/логики против спецификации | `scripts/recheck_geometry.py`: репликатор совпадает с `label_daily_contract` (0 расхождений) и зеркало издержек с `CostModel.breakdown` (max|Δ|=0); нет ли скрытого lookahead (H-окно, atr ≤D−1, front/roll) |
| W2 | A3 | Утечки / PIT / roll | ни одна фича/окно не использует данные > D (для 1m — `begin < 16:05 UTC`); окна не пересекают roll/экспирацию; test-строки не участвуют в выборе |
| W2 | A4 | Статистика и множественные сравнения | 74 комбо — зафиксированы в TRIALS **до** прогона; deflated/PBO-план учитывает N=91; база по годам и сегментам воспроизводится; нет «лучший из многих» без поправки |
| W3 | A5 | Red team: экономика, лимиты, реализуемость | `b_net ≥1.50` при `c_R ≤0.10`; EV@0.70 = +0.806R → 9.7 %/квартал; DD ≥−3 % при p=0.70/10 сделок; throughput ≥8/мес при ≤3 позициях; ≥8 семейств сайзятся при 250 тыс. ₽; stress ×1.5/×2 не переворачивает экономику |
| W3 | A6 | Приёмка: полнота доков/процесса | ADR-0020 заменяет только freeze-часть ADR-0015 (остальное действует); решения не меняют цель/риск/частоту/сплит; STATE/journal обновлены; есть команда воспроизведения |

## Артефакты доказательств (создать при прогоне)

- `docs/verification/VER-20261203-004/` — по одному файлу на агента (`A1.md … A6.md`)
  с командами, выводом, `file:line`, SHA256.
- `logs/verification/VER-20261203-004/` — логи прогонов.

## Связанные документы

- [NOTE-20261203-P9](../research/NOTE-20261203-P9-NO-GO.md) — откуда пришли.
- [VER-20261203-003](VER-20261203-003-P9-D1-D4-NO-GO.md) — 6/6 PASS предыдущей фазы.
- [ADR-0015](../decisions/ADR-0015-cost-aware-barriers-freeze.md) — заменяемый freeze.
