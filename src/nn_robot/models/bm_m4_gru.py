"""B4 — M4: лёгкий GRU-энкодер на `df-b1` (PLAN-20261221u «BIGMOVE-1H», пре-рег T-20261221-75).

M4 — «дешёвая страховка» волны B4: однонаправленный ручной GRU d=64 по L=32 часовым
барам + sub-hour (5m/15m/аукционы) + конкатенация кросс-секционных рангов (cross ×31);
**без inter-stock attention** (ablation-by-construction, ≈×2.6 меньше параметров, чем M1).
Головы — magnitude/barrier/direction/ev (общие с n1/M0b/M1; скор судьи — ev-голова).

Реализация живёт в ``bm_m1_crossformer`` (единый протокол фита/детерминизма/абляций);
данный модуль — тонкая фасадная точка реэкспорта для зеркальности M1/M4 в артефактах B4
(``reports/bm-b4-*.{json,md}``, ``EXP-20261221-005``). Использование: M4 — variant ``'m4'``
в ``fit_predict_sequence`` канона ``scripts/diag/bm_b4_20261222.py``.
"""
from __future__ import annotations

from nn_robot.models.bm_m1_crossformer import (  # noqa: F401
    M4Gru,
    SEEDS_B4,
    M4_D,
    M4_EPOCHS,
    M4_BATCH,
    M4_LR,
    M4_WD,
)

__all__ = [
    "M4Gru",
    "SEEDS_B4",
    "M4_D",
    "M4_EPOCHS",
    "M4_BATCH",
    "M4_LR",
    "M4_WD",
]
