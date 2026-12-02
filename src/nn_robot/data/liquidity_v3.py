"""A3 PIT liquidity filter (PLAN-20261202 section 3 A3, section 8 P2).

For every label decision day ``D`` of a contract the filter derives, as-of
``D-1`` (strictly before ``D``), trailing liquidity statistics over the
``turnover_window`` completed trading days from the *enriched* v3 daily lake
(requires A5: ``NUMTRADES``):

- ``med_turnover``   = median of ``VOLUME * CLOSE`` over the window;
- ``med_numtrades``  = median of ``NUMTRADES`` over the window;
- ``mean_amihud``    = mean of ``|ret| / turnover`` over the window.

Gates (PLAN section 3 A3; thresholds are the plan line values, configurable):

- ``med_turnover >= min_median_turnover`` (default 50 000 000 RUB);
- ``med_numtrades >= min_median_numtrades`` (default 500/day);
- ``mean_amihud <= amihud_quantile`` quantile of the *train* rows only
  (``amihud_reference="train"`` -- same category as A6 "fit on train only").

Everything here is *pure* (no I/O, no RNG); the only loaders live in
``scripts/a3_liquidity.py``. Cleaning delegates to the single shared
``daily_common.normalize_daily`` (RULES section 7): placeholder no-trade rows
are dropped there, so a completed bar exists IFF the contract traded that day.

Determinism / artifacts (acceptance for P2, PLAN section 8 P2):
- the window is ``(D - window, D)`` via ``searchsorted(side='left')``, i.e. only
  bars ``<= D-1``, and is measured per contract on its own trading calendar;
- ``liquidity_drop_stats`` reports the survival share by decision-day year and
  by train/val/test segment so the PLAN acceptance ("stable across years,
  +/-5 p.p.") can be audited. On the real lake the spread is ~16 p.p. because
  turnover is non-stationary (2022 structural break + secular growth 2019-2026)
  -- that is a documented finding, never a silent threshold change.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from nn_robot.data.daily_common import normalize_daily

# Project root, computed from this file (src/nn_robot/data/liquidity_v3.py):
# parents[0]=data, [1]=nn_robot, [2]=src, [3]=<project root>.
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_LIQUIDITY_V3_YAML = PROJECT_ROOT / "configs" / "liquidity_v3.yaml"

# Final label-aligned table written by the CLI (identity + stats + gate + flag).
LIQUIDITY_V3_SCHEMA: list[str] = [
    "contract_id", "day", "segment",
    "med_turnover", "med_numtrades", "mean_amihud", "liquidity_ok",
]

_WINDOW_OUT_SHAPE = 3  # med_turnover, med_numtrades, mean_amihud


class LiquidityV3Config(BaseModel):
    """A3 liquidity-gate config (``configs/liquidity_v3.yaml``).

    Paths live in the same section but are used by the CLI only; the pure module
    reads the numeric knobs. Defaults mirror the committed config.
    """

    feature_set: str = "F3"
    version: str = "L/v1"
    block: str = "L"
    # trailing window length (completed trading days), as-of D-1
    turnover_window: int = Field(default=20, ge=2)
    # median daily turnover (VOLUME*CLOSE, RUB) over the window
    min_median_turnover: float = Field(default=50.0e6, gt=0.0)
    # median daily number of trades over the window
    min_median_numtrades: float = Field(default=500.0, gt=0.0)
    # Amihud = |ret|/turnover, upper-quartile rows are dropped
    amihud_quantile: float = Field(default=0.75, gt=0.0, lt=1.0)
    # quantile reference population: "train" = fitted on train rows only (A6-style)
    amihud_reference: str = Field(default="train", pattern=r"^(train|population)$")
    # PLAN acceptance: max-min survival share across years in percentage points
    stability_tolerance_pp: float = Field(default=5.0, gt=0.0)
    # CLI-only input paths (relative to project root) + split knobs (frozen)
    labels_dir: str = ""
    daily_dir: str = ""
    front_calendar_path: str = ""
    purge_days: int = 7
    embargo_days: int = 5
    out_root: str = "data/processed/liquidity_v3"
    reports_root: str = "reports"

    @classmethod
    def from_yaml(cls, path: Path | str | None = None) -> "LiquidityV3Config":
        """Load the ``liquidity_v3`` section of configs/liquidity_v3.yaml."""
        import yaml

        cfg_path = Path(path) if path is not None else DEFAULT_LIQUIDITY_V3_YAML
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or "liquidity_v3" not in raw:
            raise ValueError(f"{cfg_path}: expected a top-level 'liquidity_v3' key")
        return cls.model_validate(raw["liquidity_v3"])


def liquidity_series(daily: pd.DataFrame) -> pd.DataFrame:
    """Completed bars with turnover / Amihud series, sorted by ``TRADEDATE``.

    Pure. The shared ``normalize_daily`` drops placeholder no-trade and
    zero-close rows, so ``turnover`` is only defined on days the contract
    actually traded. ``NUMTRADES`` is coerced here (it is not part of
    ``daily_common.OPTIONAL_DAILY_COLS``).

    Returns columns ``[TRADEDATE, close, volume, numtrades, turnover, amihud]``.
    """
    df = normalize_daily(daily)
    cols = ["TRADEDATE", "close", "volume", "numtrades", "turnover", "amihud"]
    if len(df) == 0:
        return pd.DataFrame(columns=cols)
    close = df["CLOSE"].to_numpy(dtype=float)
    if "VOLUME" in df.columns:
        volume = df["VOLUME"].to_numpy(dtype=float)
    else:
        volume = np.full(len(df), np.nan)
    if "NUMTRADES" in df.columns:
        numtrades = df["NUMTRADES"].to_numpy(dtype=float)
    else:
        numtrades = np.full(len(df), np.nan)
    turnover = np.where(np.isfinite(volume) & (volume > 0), volume * close, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        amihud = np.abs(np.concatenate(([np.nan], close[1:] / close[:-1] - 1.0))) / turnover
    amihud[~np.isfinite(amihud)] = np.nan
    return pd.DataFrame({
        "TRADEDATE": df["TRADEDATE"].to_numpy(dtype="datetime64[ns]"),
        "close": close,
        "volume": volume,
        "numtrades": numtrades,
        "turnover": turnover,
        "amihud": amihud,
    }, columns=cols)


def contract_window_stats(
    series: pd.DataFrame,
    decision_days: Sequence[Any],
    *,
    window: int = 20,
) -> np.ndarray:
    """As-of-``D-1`` trailing-window stats for one contract (pure, vectorised).

    For each decision day ``D`` returns ``[med_turnover, med_numtrades,
    mean_amihud]`` computed on the up-to-``window`` completed bars strictly
    before ``D`` (``searchsorted(side='left')``; ``min_periods=1`` -> early
    history uses however many bars exist). Days with no completed bar before
    ``D`` are NaN (and fail the gates by construction).

    ``series`` is the output of :func:`liquidity_series`; ``decision_days`` is
    the contract's label decision day column (normalized inside).
    """
    days = series["TRADEDATE"].to_numpy(dtype="datetime64[ns]")
    n = len(series)
    target = np.asarray(
        pd.DatetimeIndex(pd.to_datetime(np.asarray(decision_days)))
        .normalize()
        .to_numpy(dtype="datetime64[ns]"),
    )
    out = np.full((len(target), _WINDOW_OUT_SHAPE), np.nan)
    if n == 0 or len(target) == 0:
        return out
    w = int(window)
    roll_median = lambda col: (  # noqa: E731 - tiny local naming aid
        series[col].rolling(w, min_periods=1).median().to_numpy()  # type: ignore[attr-defined]
    )
    roll_mean = series["amihud"].rolling(w, min_periods=1).mean().to_numpy()  # type: ignore[attr-defined]
    roll_to = roll_median("turnover")
    roll_nt = roll_median("numtrades")
    pos = np.searchsorted(days, target, side="left")
    valid = pos >= 1
    idx = np.clip(pos[valid] - 1, 0, n - 1)  # window ending at last bar < D
    out[valid, 0] = roll_to[idx]
    out[valid, 1] = roll_nt[idx]
    out[valid, 2] = roll_mean[idx]
    return out


def amihud_threshold(
    stats: pd.DataFrame,
    reference_mask: np.ndarray,
    *,
    quantile: float = 0.75,
) -> float:
    """Amihud cut-off = ``quantile`` of the reference rows' ``mean_amihud``.

    Pure. ``reference_mask`` selects the fitting rows (train only for
    ``amihud_reference="train"``). NaN reference values are excluded; if no
    finite value exists a ``ValueError`` is raised (the caller must not make
    up a threshold).
    """
    vals = stats.loc[reference_mask, "mean_amihud"].to_numpy(dtype=float)
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        raise ValueError("amihud_threshold: no finite reference values")
    return float(np.nanquantile(vals, quantile))


def liquidity_pass_mask(
    stats: pd.DataFrame,
    *,
    min_median_turnover: float,
    min_median_numtrades: float,
    amihud_cutoff: float,
) -> np.ndarray:
    """Boolean ``liquidity_ok`` per row: all three gates must hold.

    NaN on any statistic fails the gate (a row without measurable liquidity is
    not tradeable at the claimed costs). Pure.
    """
    ok = (
        (stats["med_turnover"] >= min_median_turnover)
        & (stats["med_numtrades"] >= min_median_numtrades)
        & (stats["mean_amihud"] <= amihud_cutoff)
    )
    return ok.fillna(False).to_numpy(dtype=bool)


def liquidity_drop_stats(
    stats: pd.DataFrame,
    *,
    segment: np.ndarray,
    year: np.ndarray,
    pass_mask: np.ndarray,
    tolerance_pp: float = 5.0,
) -> dict[str, Any]:
    """Per-year + per-segment survival report incl. the +/-pp stability check.

    Pure bookkeeping (no bytes of the input frame are touched). ``segment`` is
    ``"train"/"val"/"test"/"excluded"`` per row; ``year`` the decision-day year.

    Returns a JSON-ready dict (also placed into run.json/manifest by the CLI).
    """
    if not (len(stats) == len(segment) == len(year) == len(pass_mask)):
        raise ValueError("liquidity_drop_stats: length mismatch")
    by_year: list[dict[str, Any]] = []
    for y in np.sort(np.unique(year)):
        m = year == y
        n, k = int(m.sum()), int(pass_mask[m].sum())
        by_year.append({
            "year": int(y), "n": n, "kept": k, "dropped": n - k,
            "keep_ratio": round(float(k / n), 4) if n else None,
        })
    ratios = [r["keep_ratio"] for r in by_year if r["keep_ratio"] is not None]
    spread_pp = round(100.0 * (max(ratios) - min(ratios)), 2) if ratios else None
    by_segment: dict[str, dict[str, Any]] = {}
    for seg in ("train", "val", "test", "excluded"):
        m = segment == seg
        n, k = int(m.sum()), int(pass_mask[m].sum())
        by_segment[seg] = {
            "n": n, "kept": k, "dropped": n - k,
            "keep_ratio": round(float(k / n), 4) if n else None,
        }
    return {
        "population": int(len(stats)),
        "kept": int(pass_mask.sum()),
        "dropped": int((~pass_mask).sum()),
        "by_year": by_year,
        "by_segment": by_segment,
        "year_spread_pp": spread_pp,
        "stability_ok": bool(spread_pp is not None and spread_pp <= tolerance_pp),
        "stability_tolerance_pp": tolerance_pp,
    }


__all__ = [
    "LIQUIDITY_V3_SCHEMA", "LiquidityV3Config", "liquidity_series",
    "contract_window_stats", "amihud_threshold", "liquidity_pass_mask",
    "liquidity_drop_stats", "DEFAULT_LIQUIDITY_V3_YAML",
]
