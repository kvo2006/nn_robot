"""A4 halt / auction-minute flags (PLAN-20261202 section 3 A4, section 8 P2).

Two distinct concepts, both *pure* here (I/O lives in ``scripts/a4_halts.py``):

1. **Halt days.** A decision day ``D`` of a contract is a halt day if the
   contract has *no completed daily bar* on ``D`` (no trades). The v3 daily
   lake carries such days either as all-NaN placeholder rows or not at all;
   the single shared ``daily_common.normalize_daily`` drops both, so a
   completed bar on day ``D`` exists IFF the contract traded on ``D``.
   ``is_halt_mask`` is exactly this test: absence of a completed bar. Because
   the labeler needs a close on ``D`` to build a label, measured on the frozen
   labels the mask is ~all-False; its real value is that *feature* windows
   (G-series / M-block) must not count halt days as trading days, and this
   module provides the flag + the completed-day lookup to enforce that.

2. **Auction minutes.** The ISS 1m history contains *no* auction bars
   (measured on the frozen lake: 0 bars with ``volume == 0``), so no
   label/feature row can carry an auction-minute price. ``auction_bar_mask``
   flags any bar whose ``begin`` falls inside the configurable auction window
   ``[day + auction_utc_start, day + auction_utc_start + auction_minutes)``
   (default ``auction_minutes = 0`` -> no exclusion); enabling it later is a
   config flip, not a pipeline rebuild. The acceptance "0 rows with an
   auction-minute price" is (a) asserted on the real lake by the scan in the
   CLI and (b) unit-tested with an injected auction bar.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from nn_robot.data.daily_common import normalize_daily

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_HALTS_V3_YAML = PROJECT_ROOT / "configs" / "halts_v3.yaml"

# Final label-aligned table written by the CLI.
HALTS_V3_SCHEMA: list[str] = ["contract_id", "day", "is_halt"]

# A "single trading minute" in nanoseconds (for auction-window arithmetic).
_MINUTE_NS = 60 * 10**9


class HaltsV3Config(BaseModel):
    """A4 halt/auction config (``configs/halts_v3.yaml``).

    Paths are used by the CLI only; the pure module reads the auction knobs.
    """

    feature_set: str = "F3"
    version: str = "H/v1"
    block: str = "H"
    # auction window start (UTC) of each trading day; bars with begin in
    # [day+start, day+start+auction_minutes) are flagged as auction bars.
    auction_utc_start: str = Field(default="06:00")
    # 0 = ISS already excludes auction minutes (measured); >0 enables the mask.
    auction_minutes: int = Field(default=0, ge=0)
    # CLI-only input paths
    labels_dir: str = ""
    daily_dir: str = ""
    candles_roots: list[str] = Field(default_factory=list)
    out_root: str = "data/processed/halts_v3"
    reports_root: str = "reports"

    @classmethod
    def from_yaml(cls, path: Path | str | None = None) -> "HaltsV3Config":
        """Load the ``halts_v3`` section of configs/halts_v3.yaml."""
        import yaml

        cfg_path = Path(path) if path is not None else DEFAULT_HALTS_V3_YAML
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or "halts_v3" not in raw:
            raise ValueError(f"{cfg_path}: expected a top-level 'halts_v3' key")
        return cls.model_validate(raw["halts_v3"])


def completed_trade_days(daily: pd.DataFrame) -> np.ndarray:
    """Sorted unique normalized days on which the contract actually traded.

    Pure: applies the single shared cleanup (``normalize_daily``) and returns
    the ``TRADEDATE`` column as ``datetime64[ns]``.
    """
    df = normalize_daily(daily)
    if len(df) == 0:
        return np.empty(0, dtype="datetime64[ns]")
    return df["TRADEDATE"].to_numpy(dtype="datetime64[ns]")


def is_halt_mask(
    completed_days: np.ndarray,
    decision_days: Sequence[Any],
) -> np.ndarray:
    """True where the decision day is *not* a completed trading day (halt).

    Pure. ``completed_days`` is :func:`completed_trade_days` output.
    """
    target = np.asarray(
        pd.DatetimeIndex(pd.to_datetime(np.asarray(decision_days)))
        .normalize()
        .to_numpy(dtype="datetime64[ns]"),
    )
    if len(completed_days) == 0:
        return np.ones(len(target), dtype=bool)
    pos = np.searchsorted(completed_days, target)
    hit = (
        (pos < len(completed_days))
        & (completed_days[np.clip(pos, 0, len(completed_days) - 1)] == target)
    )
    return ~hit


def auction_bar_mask(
    begin: np.ndarray,
    *,
    auction_utc_start: str = "06:00",
    auction_minutes: int = 0,
) -> np.ndarray:
    """True for bars whose ``begin`` falls in the auction window of their day.

    Pure. ``begin`` casts to ``datetime64[ns]`` (UTC); the window is
    ``[day + auction_utc_start, day + auction_utc_start + auction_minutes)``.
    With ``auction_minutes == 0`` nothing is flagged.
    """
    arr = pd.DatetimeIndex(pd.to_datetime(np.asarray(begin))).as_unit("ns")
    out = np.zeros(len(arr), dtype=bool)
    if auction_minutes <= 0 or len(arr) == 0:
        return out
    hh, mm = (int(x) for x in auction_utc_start.split(":"))
    start_ns = (hh * 60 + mm) * _MINUTE_NS
    span_ns = int(auction_minutes) * _MINUTE_NS
    norm = arr.normalize()
    tod = arr.asi8 - norm.asi8  # ns since UTC midnight of the same civil day
    out = (tod >= start_ns) & (tod < start_ns + span_ns)
    return out


__all__ = [
    "HALTS_V3_SCHEMA", "HaltsV3Config", "completed_trade_days",
    "is_halt_mask", "auction_bar_mask", "DEFAULT_HALTS_V3_YAML",
]
