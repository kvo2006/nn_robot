"""W2 (PLAN-20261206): построение ``side.parquet`` — пары long/short одного (contract_id, day).

Read-only: test (day > VAL_END) НЕ читается; сплит 70/15/15 не меняется. Источник — frozen-метки
ADR-0020 (1.0/1.65/H30) long+short, внутринний merge по (contract_id, day) на train+val.

Определения (согласованы с ``scripts/diag_side_potential.py``, тот же загрузчик):
    d_y = y_long - y_short  ∈ {-1, 0, +1}   # +1: выиграл long; 0: whipsaw/timeout; -1: выиграл short
    d_r = r_long - r_short                   # (знаковая разность r_multiple)
    asset    = семейство из front-календаря (contract_id -> asset)
    segment  = train | val по ``day <= TRAIN_END``
    year     = день[:4]

Артефакт ``data/processed/side/v1/side.parquet`` (10 883 пары) + manifest со SHA256 + детерминизм ×2.
Все функции модуля чистые (I/O/RNG — в CLI).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd

VALID_SIDE_SCHEMA: list[str] = [
    "contract_id", "day", "y_long", "y_short", "r_long", "r_short",
    "d_y", "d_r", "asset", "segment", "year",
]


def normalize_labels(
    frame: pd.DataFrame,
    *,
    prefix: str,
    val_end: str,
    drop_test: bool = True,
) -> pd.DataFrame:
    """Подготовка меток одной стороны: день-строка, фильтр day <= val_end, переименование y/r.

    ``prefix`` — "long"/"short"; source-колонки ``y``/``r_multiple`` переименовываются
    в ``y_<prefix>``/``r_<prefix>``. ``drop_test=True`` исключает day > val_end (test
    не читается). Функция не мутирует вход.
    """
    if {"contract_id", "day", "y", "r_multiple"}.issubset(frame.columns) is False:
        raise ValueError("label frame must have columns contract_id/day/y/r_multiple")
    out = frame[["contract_id", "day", "y", "r_multiple"]].copy()
    out["day"] = pd.to_datetime(out["day"], errors="coerce").dt.strftime("%Y-%m-%d")
    out = out.dropna(subset=["contract_id", "day"])
    if drop_test:
        out = out[out["day"] <= val_end]
    out = out.rename(columns={
        "y": f"y_{prefix}",
        "r_multiple": f"r_{prefix}",
    })
    out = out.sort_values(["contract_id", "day"], kind="stable").reset_index(drop=True)
    return out


def build_side_frame(
    long_frame: pd.DataFrame,
    short_frame: pd.DataFrame,
    asset_map: Mapping[str, str],
    *,
    train_end: str,
) -> pd.DataFrame:
    """Пары long/short: inner merge по (contract_id, day) + производные d_y/d_r и метаданные.

    Строки уже отфильтрованы по val_end (см. :func:`normalize_labels`). Ассет не найден в
    ``asset_map`` -> "UNKNOWN" (не дропаем; счётчики в CLI предупреждают). Детерминизм:
    сорт по (contract_id, day), stable, без RNG.
    """
    if "y_long" not in long_frame or "y_short" not in short_frame:
        raise ValueError("expected normalize_labels()ed frames (y_long/y_short present)")
    merged = long_frame.merge(
        short_frame, on=["contract_id", "day"], how="inner", suffixes=("", "")
    )
    if "r_long" not in merged.columns or "r_short" not in merged.columns:
        raise ValueError("merge lost r_long/r_short — check column prefixes")
    d = merged["y_long"] - merged["y_short"]
    if not set(pd.unique(d.dropna())).issubset({-1.0, 0.0, 1.0}):
        raise ValueError("d_y outside {-1,0,+1} — y_long/y_short must be binary")
    out = merged[["contract_id", "day", "y_long", "y_short", "r_long", "r_short"]].copy()
    out["d_y"] = d
    out["d_r"] = out["r_long"] - out["r_short"]
    out["asset"] = out["contract_id"].astype(str).map(asset_map).fillna("UNKNOWN")
    out["segment"] = out["day"].map(lambda d: "train" if d <= train_end else "val")
    out["year"] = out["day"].str[:4]
    out = out[VALID_SIDE_SCHEMA].sort_values(
        ["contract_id", "day"], kind="stable").reset_index(drop=True)
    return out


def side_summary(frame: pd.DataFrame) -> dict[str, float | int]:
    """Сводка по парам: n, either, pooled, both/neither, доля day-дисперсии d_y (совместимо с диагнозом)."""
    if not len(frame):
        raise ValueError("empty side frame")
    n = float(len(frame))
    yl = frame["y_long"].to_numpy(dtype=float)
    ys = frame["y_short"].to_numpy(dtype=float)
    neither = float(((yl == 0) & (ys == 0)).mean())
    both = float(((yl == 1) & (ys == 1)).mean())
    d = (frame["d_y"].to_numpy(dtype=float))
    mu = float(d.mean())
    day_mean = d - mu
    total = float(((d - mu) ** 2).mean())
    day_grp = frame.groupby("day")["d_y"].transform("mean").to_numpy(dtype=float)
    between = float(((day_grp - mu) ** 2).mean())
    return {
        "n_pairs": int(n),
        "n_days": int(frame["day"].nunique()),
        "n_assets": int(frame["asset"].nunique()),
        "y_long": float(yl.mean()),
        "y_short": float(ys.mean()),
        "pooled": float((yl.mean() + ys.mean()) / 2.0),
        "both": both,
        "neither": neither,
        "either": 1.0 - neither,
        "ceiling_lift": (1.0 - neither) / max((float(yl.mean()) + float(ys.mean())) / 2.0, 1e-12),
        "d_y_mean": mu,
        "d_y_day_share": between / total if total > 0 else float("nan"),
        "n_unknown_asset": int((frame["asset"] == "UNKNOWN").sum()),
    }


SIDE_SUMMARY_KEYS: tuple[tuple[str, int], ...] = (
    ("n_pairs", 0), ("n_days", 0), ("n_assets", 0), ("y_long", 4), ("y_short", 4),
    ("pooled", 4), ("both", 4), ("neither", 4), ("either", 4), ("ceiling_lift", 3),
    ("d_y_mean", 4), ("d_y_day_share", 3), ("n_unknown_asset", 0),
)


def format_side_summary(summary: Mapping[str, Any]) -> str:
    """Человеко-читаемая сводка по ключам :data:`SIDE_SUMMARY_KEYS`."""
    lines = []
    for key, dec in SIDE_SUMMARY_KEYS:
        val = summary.get(key)
        if isinstance(val, float):
            lines.append(f"{key:>16} = {val:.{dec}f}")
        else:
            lines.append(f"{key:>16} = {val}")
    return "\n".join(lines)


def validate_side_frame(frame: pd.DataFrame) -> None:
    """Инварианты артефакта: схема, бинарность y, d_y∈{-1,0,1}, нет тест-строк, без дублей ключа."""
    if list(frame.columns) != VALID_SIDE_SCHEMA:
        raise ValueError(f"side frame schema mismatch:\n  got  {list(frame.columns)}\n  want {VALID_SIDE_SCHEMA}")
    if frame.empty:
        raise ValueError("side frame is empty")
    if len(frame) != frame.groupby(["contract_id", "day"]).ngroups:
        raise ValueError("duplicate (contract_id, day) keys in side frame")
    if not set(pd.unique(frame["y_long"])).issubset({0.0, 1.0}) \
            or not set(pd.unique(frame["y_short"])).issubset({0.0, 1.0}):
        raise ValueError("y_long/y_short must be binary")
    if not set(pd.unique(frame["d_y"])).issubset({-1.0, 0.0, 1.0}):
        raise ValueError("d_y must be in {-1, 0, +1}")


def attach_features(
    side: pd.DataFrame,
    features: pd.DataFrame,
    *,
    feature_cols: Sequence[str],
) -> pd.DataFrame:
    """Прикрепление drift-фич к парам по (contract_id, day) с NaN на отсутствие (0 дроп).

    ``features`` — склейка блоков с колонками ['contract_id', 'day'] + feature_cols, уже
    PIT-выровненных к меткам (та же семантика, что в features_v3/v4 attach_*). Пары без
    фичи получают NaN; строки not-drop. Возвращает side + feature_cols.
    """
    if {"contract_id", "day"}.issubset(features.columns) is False:
        raise ValueError("features must have contract_id/day")
    missing = [c for c in feature_cols if c not in features.columns]
    if missing:
        raise ValueError(f"features missing columns: {missing}")
    keep = ["contract_id", "day", *feature_cols]
    ff = features[keep].copy()
    ff["day"] = pd.to_datetime(ff["day"], errors="coerce").dt.strftime("%Y-%m-%d")
    out = side.merge(ff, on=["contract_id", "day"], how="left", suffixes=("", "_f"))
    return out
