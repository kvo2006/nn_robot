"""Dataset assembly for step-8 baselines (docs/architecture/features.md §5-§7).

Pure, deterministic functions -- no I/O, no RNG, no config-file reads at
runtime. The only loaders live in ``scripts/features.py``.

Pipeline (called per run by the CLI):

1. :func:`assemble_dataset` -- takes the **full** (all-contract) feature
   population, assigns ``segment`` (train/val/test) via
   ``split.purge_embargo`` on the *full population of labels before the
   liquidity gate* (spec §7: boundaries are fixed on the full set), and adds
   the training weights ``au``/``cls_w`` (0 for any non-train row).
2. :func:`apply_liquidity_gate` -- PIT drop (spec §5): rows whose completed
   daily history is shorter than ``min_daily_days`` **or** whose day-D bars
   before the decision are fewer than ``min_bars_day_before_decision`` are
   removed, with a drop-statistics dict that the CLI writes into the manifest
   (never a silent drop).

The gates never depend on the segment: both split and drop use only ``t0``/
``t1`` rows present in :func:`features.build_features_for_contract` (drop also
uses its PIT gate columns).
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from nn_robot.data import split as sp
from nn_robot.data.features import (
    DATASET_COLUMNS,
    FEATURE_NAMES,
    FLAG_COLUMNS,
    GATE_COLUMNS,
    FeatureConfig,
)
from nn_robot.data.weights import average_uniqueness, class_weights

# Final dataset schema written by the CLI (features.md §6): identity/labels +
# segment/weights + features §3 + cluster + missingness flags §3.4. The PIT
# gate columns stay out of the served frame (they are consumed by the gate).
DATASET_SCHEMA: list[str] = [
    "secid", "t0", "t1", "y", "side", "segment", "au", "cls_w",
    *FEATURE_NAMES, "cluster", *FLAG_COLUMNS,
]

# Network-free re-export used by scripts/tests.
__all__ = [
    "DATASET_SCHEMA",
    "trade_day_calendar",
    "split_population",
    "assemble_dataset",
    "apply_liquidity_gate",
    "build_manifest",
    "FEATURE_NAMES",
    "FLAG_COLUMNS",
]


def trade_day_calendar(df: pd.DataFrame) -> np.ndarray:
    """Unique calendar days (UTC) of ``t0`` in the label population (spec §7).

    Returns ``datetime64[ns]`` (naive UTC midnights) sorted ascending; used as
    the ``trade_days`` calendar for :func:`split.purge_embargo`.
    """
    t0 = pd.to_datetime(df["t0"], errors="raise", utc=True)
    return np.unique(
        t0.dt.tz_convert("UTC").dt.tz_localize(None)
        .dt.normalize().astype("datetime64[ns]").to_numpy()
    )


def _t0_t1(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    req = {"t0", "t1", "y", "side"}
    missing = req - set(df.columns)
    if missing:
        raise ValueError(f"df missing required columns {sorted(missing)}")
    t0 = pd.to_datetime(df["t0"], errors="raise", utc=True)
    t1 = pd.to_datetime(df["t1"], errors="raise", utc=True)
    if t1.isna().any():
        raise ValueError("df['t1'] contains NaT -- the label population must be labeled")
    return t0, t1


def split_population(
    df: pd.DataFrame,
    config: FeatureConfig,
    trade_days: Any = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Segment masks for the full (pre-gate) label population (spec §7).

    Boundaries are derived deterministically on the full population:

    - ``B1 = max(t0[train])`` with ``chrono_split`` (70/15/15 by sample count);
    - ``B2 = max(t0[train ∪ val])``;
    then :func:`split.purge_embargo`` applies purge + embargo (spec §7,
    ``embargo_trading_days`` from ``config.split``).

    Returns ``(train_mask, val_mask, test_mask, boundaries)`` where
    ``boundaries = {"train_val": B1, "val_test": B2}`` (datetime).
    """
    t0, t1 = _t0_t1(df)
    if trade_days is None:
        trade_days = trade_day_calendar(df)
    frac = (config.split.train_fraction,
            config.split.validation_fraction,
            config.split.test_fraction)
    tr0, va0, te0 = sp.chrono_split(t0, t1=t1, train_fraction=frac[0],
                                    validation_fraction=frac[1], test_fraction=frac[2])
    b1 = t0[tr0].max()
    b2 = t0[tr0 | va0].max()
    boundaries: dict[str, Any] = {"train_val": b1, "val_test": b2}
    tr, va, te = sp.purge_embargo(
        t0, t1, boundaries, trade_days=trade_days,
        embargo_trading_days=config.split.embargo_trading_days,
        train_fraction=frac[0], validation_fraction=frac[1], test_fraction=frac[2],
    )
    return tr, va, te, boundaries


def assemble_dataset(
    df: pd.DataFrame,
    config: FeatureConfig,
    *,
    trade_days: Any = None,
) -> pd.DataFrame:
    """Add ``segment``, ``au``, ``cls_w`` columns to the full feature population.

    - ``segment``: ``train``/``val``/``test`` from :func:`split_population`
      (computed on the full population *before* the liquidity gate) and
      ``excluded`` for labels purged/embargoed by the split (spec §7) -- those
      rows are removed downstream by :func:`apply_liquidity_gate` and never
      leak into a segment ("unavailable", spec §6);
    - ``au``: average uniqueness computed **within the train subset** (length
      aligned to train rows, 0 elsewhere) -- cross-contract overlapping label
      windows are down-weighted (spec §7, ``sample_weight = au ⊙ cls_w``);
    - ``cls_w``: balanced inverse-frequency class weights within train
      (0 elsewhere).

    Pure and deterministic: identical input df (same row order) yields an
    identical output. ``trade_days`` is optional and only pins the calendar in
    tests; production derives it from ``df``.
    """
    tr, va, te, _ = split_population(df, config, trade_days=trade_days)
    n = len(df)
    # purge/embargo (spec §7) removes boundary-crossing and embargoed labels:
    # they are in *none* of the returned masks and must NOT leak into any
    # segment (previously the np.where fallback pushed them into ``test``,
    # inflated it past 15% and contaminated it with border rows).
    segment = np.where(tr, "train", np.where(va, "val", np.where(te, "test", "excluded")))
    out = df.copy()

    au = np.zeros(n, dtype=np.float64)
    if config.weights.au and np.any(tr):
        au[tr] = average_uniqueness(df.loc[tr, ["t0", "t1"]])

    cls_w = np.zeros(n, dtype=np.float64)
    if config.weights.class_weights and np.any(tr):
        cls_w[tr] = class_weights(df.loc[tr, "y"])

    out["segment"] = pd.Series(segment, index=df.index, dtype=object)
    out["au"] = au
    out["cls_w"] = cls_w
    return out


def apply_liquidity_gate(
    df: pd.DataFrame,
    config: FeatureConfig,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """PIT liquidity gate (spec §5); returns (kept, drop_stats).

    A row is dropped when its completed daily history is shorter than
    ``min_daily_days`` **or** it has fewer than
    ``min_bars_day_before_decision`` completed day-D bars before the decision
    (features.md §5, ADR-0009 Q6). Rows purged/embargoed by the split
    (``segment == "excluded"``, spec §7) are dropped here as well. Both gate
    conditions are PIT (only ``D-1`` and the day-D bars ``begin < t0``).
    Far-from-history NaN is NOT a drop reason (XGBoost handles it; logit
    imputes on train later -- spec §5).

    ``drop_stats`` (JSON-serializable) reports counts by reason and by segment
    so the manifest never hides a silent drop.
    """
    for col in GATE_COLUMNS:
        if col not in df.columns:
            raise ValueError(f"df missing gate column {col!r} (call build_features_for_contract first)")
    g = config.liquidity_gate
    cond_daily = (df["n_daily_closed"] < g.min_daily_days).to_numpy()
    cond_bars = (df["n_bars_d0"] < g.min_bars_day_before_decision).to_numpy()
    drop = cond_daily | cond_bars

    stats: dict[str, Any] = {
        "by_reason": {
            "insufficient_daily_days": int(cond_daily.sum()),
            "insufficient_bars_day_decision": int(cond_bars.sum()),
            "both": int((cond_daily & cond_bars).sum()),
        },
    }
    if "segment" in df.columns:
        seg_str = df["segment"].astype(str).to_numpy()
        # Rows purged/embargoed by the split (segment == "excluded", spec §7)
        # are removed here as well and reported separately -- never silently.
        purged = seg_str == "excluded"
        drop = drop | purged
        seg_stats: dict[str, Any] = {}
        for seg in ("train", "val", "test"):
            m = seg_str == seg
            seg_stats[seg] = {
                "input": int(m.sum()),
                "kept": int((m & ~drop).sum()),
                "dropped": int((m & drop).sum()),
            }
        stats["by_reason"]["purged_by_split"] = int(purged.sum())
        stats["by_segment"] = seg_stats

    n_in = len(df)
    n_drop = int(drop.sum())
    stats["n_input"] = n_in
    stats["n_kept"] = int(n_in - n_drop)
    stats["n_dropped"] = n_drop
    stats["drop_fraction"] = float(n_drop / n_in) if n_in else 0.0

    kept = df.loc[~drop].copy()
    missing_schema = [c for c in DATASET_SCHEMA if c not in kept.columns]
    if missing_schema:
        raise ValueError(f"kept frame missing schema columns {missing_schema}")
    order = [c for c in DATASET_SCHEMA if c in kept.columns] + \
            [c for c in kept.columns if c not in DATASET_SCHEMA and c not in GATE_COLUMNS]
    kept = kept[order].reset_index(drop=True)
    return kept, stats


def build_manifest(
    *,
    run_id: str,
    side: str,
    feature_set: str,
    version: str,
    config: FeatureConfig,
    git_sha: str | None,
    config_sha256: str,
    code_sha256: Mapping[str, str],
    per_contract: Sequence[Mapping[str, Any]],
    drop_stats: Mapping[str, Any],
    split_boundaries: Mapping[str, str],
    feature_list: Sequence[str],
    segment_stats: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Pure manifest builder (features.md §6) -- JSON-serializable, no secrets.

    ``split_boundaries`` must already be a dict of ISO strings (the CLI formats
    the datetime boundaries) and ``per_contract`` a list of per-contract metas
    (each already JSON-friendly). The CLI adds only ``created_utc`` on top.
    ``segment_stats`` (optional) records per-segment row/positive counts before
    and after the gate, so a segment with no events (e.g. y=1 in test) is
    visible in the artifact instead of hiding behind a total y-rate.
    """
    n_input = int(sum(m.get("n_input", 0) for m in per_contract))
    n_kept = int(sum(m.get("n_kept", 0) for m in per_contract))
    n_dropped = int(sum(m.get("n_dropped", 0) for m in per_contract))
    return {
        "run_id": run_id,
        "side": side,
        "feature_set": feature_set,
        "version": version,
        "config": {
            "feature_set": config.feature_set,
            "version": config.version,
            "liquidity_gate": config.liquidity_gate.model_dump(),
            "feature_windows": config.feature_windows.model_dump(),
            "split": config.split.model_dump(),
            "weights": config.weights.model_dump(),
        },
        "feature_list": list(feature_list),
        "flag_columns": list(FLAG_COLUMNS),
        "git_sha": git_sha,
        "sha256_features_yaml": config_sha256,
        "sha256_code": {str(k): v for k, v in dict(code_sha256).items()},
        "split_boundaries": dict(split_boundaries),
        "drop_stats": dict(drop_stats),
        "segment_stats": dict(segment_stats) if segment_stats is not None else {},
        "per_contract": [dict(m) for m in per_contract],
        "totals": {"input": n_input, "kept": n_kept, "dropped": n_dropped,
                   "drop_fraction": float(n_dropped / n_input) if n_input else 0.0},
    }
