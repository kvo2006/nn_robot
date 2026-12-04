"""T3: daily-decision triple-barrier labels, time-based split and k/H sweep.

PROJECT_PLAN_V2 §3 (Разметка) + §4 (Сплит time-based): one decision per
``(contract_id, trading day)`` on the rolling front calendar; entry = next
daily open + entry-slippage; SL/TP barriers scaled by a **point-in-time** Wilder
ATR, strictly ``<= D-1`` (a daily decision never reads D's own close); vertical
barrier ``H`` trading days; SL-first on a simultaneous touch (ADR-0002); gap
fill at the day open shifted adversely; labels spanning a roll / expiry-week /
gap in the front calendar are excluded.

Split (§4) is on the **trading-day** axis (not row-count): 70/15/15 of the
unique days, test = last contiguous tail, purge = ``H + lookback`` (default
``purge_horizon: H``) and embargo = the first ``embargo_days`` trading days of
each segment head. Test is never consulted by the sweep.

Module is pure/deterministic (no RNG, no network, no absolute paths) and
reuses ``atr_wilder`` from ``nn_robot.data.labels``. It does **not** modify
``labels.py``/``split.py``/``front_v2.py`` -- the new day-axis split lives here.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, model_validator

from nn_robot.data.labels import atr_wilder

# Project root, computed from this file (src/nn_robot/data/labels_v2.py):
# parents[0]=data, [1]=nn_robot, [2]=src, [3]=<project root>.
# Never hard-code absolute paths (e.g. Windows drive letters) anywhere.
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_LABELS_V2_YAML = PROJECT_ROOT / "configs" / "labels_v2.yaml"

_BPS = 1e4  # basis points per unit (1 bps = 1e-4)
_DAY_NS = 86_400 * 1_000_000_000
MAX_SEGMENT_FRACTION = 0.15  # val/test hard caps (RULES §3.1)

# Exact output schema (T3 data model: decision_ts, entry/exit levels, y,
# r_multiple net of slippage, t0/t1 timestamps, is_timeout, is_gap_*).
LABELS_V2_COLUMNS: list[str] = [
    "day", "decision_ts", "contract_id", "side",
    "entry", "sl", "tp", "y", "barrier", "is_timeout", "is_gap_sl",
    "fill_price", "r_multiple", "atr_pct", "t1_ts",
    "k_sl", "k_tp", "h",
]

_DAILY_REQUIRED = ("TRADEDATE", "OPEN", "HIGH", "LOW", "CLOSE")
_FRONT_REQUIRED = (
    "day", "secid", "days_to_expiry", "is_roll_window", "front_switch", "is_gap",
)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


class LabelsV2Config(BaseModel):
    """Daily triple-barrier parameters (configs/labels_v2.yaml ``labels_v2``).

    Sweep defaults: k_sl=2.0, k_tp=3.4, H=3 are the *starting point*; the sweep
    never tunes these on test. All magic numbers live here / in the YAML.
    """

    k_sl: float = Field(default=2.0, gt=0.0)
    k_tp: float = Field(default=3.4, gt=0.0)
    h_trading_days: int = Field(default=3, ge=1)
    atr_period: int = Field(default=14, ge=1)
    entry_slippage_bps: float = Field(default=2.0, ge=0.0)
    gap_slippage_bps: float = Field(default=10.0, ge=0.0)
    roll_days_before_expiry: int = Field(default=5, ge=1)
    window_utc_min: list[str] = Field(default_factory=lambda: ["15:45", "16:05"])
    split_fractions: list[float] = Field(
        default_factory=lambda: [0.70, 0.15, 0.15]
    )
    # "H" -> purge = label vertical (h_trading_days); an int overrides it with
    # H + explicit lookback (feature lookback is a later-stage input).
    purge_horizon: str | int = Field(default="H")
    embargo_days: int = Field(default=5, ge=0)
    timeout_is_loss: bool = True

    @model_validator(mode="after")
    def _validate(self) -> "LabelsV2Config":
        if self.purge_horizon != "H":
            if not isinstance(self.purge_horizon, int) or int(self.purge_horizon) < 0:
                raise ValueError(
                    f"purge_horizon must be 'H' or a non-negative int, "
                    f"got {self.purge_horizon!r}"
                )
        if type(self.split_fractions) is not list or len(self.split_fractions) != 3:
            raise ValueError("split_fractions must be [train, validation, test]")
        tr, va, te = (float(x) for x in self.split_fractions)
        if not (0.0 < tr < 1.0 and 0.0 < va < 1.0 and 0.0 < te < 1.0):
            raise ValueError("split_fractions must each be in (0, 1)")
        if tr + va + te > 1.0 + 1e-12:
            raise ValueError("split_fractions sum to more than 1.0")
        if va > MAX_SEGMENT_FRACTION + 1e-12 or te > MAX_SEGMENT_FRACTION + 1e-12:
            raise ValueError(
                f"validation/test fractions must be <= {MAX_SEGMENT_FRACTION}"
            )
        if len(self.window_utc_min) != 2:
            raise ValueError("window_utc_min must have exactly [start, end] HH:MM")
        for hm in self.window_utc_min:
            _hm_to_timedelta(hm)  # raises on a malformed HH:MM
        return self

    @classmethod
    def from_yaml(cls, path: Path | str | None = None) -> "LabelsV2Config":
        """Load the ``labels_v2`` section of configs/labels_v2.yaml (root
        resolved from ``__file__``); ``path`` is overridden only in tests."""
        import yaml

        cfg_path = Path(path) if path is not None else DEFAULT_LABELS_V2_YAML
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or "labels_v2" not in raw:
            raise ValueError(f"{cfg_path}: expected a top-level 'labels_v2' key")
        return cls.model_validate(raw["labels_v2"])

    def purge_trading_days(self) -> int:
        """Purge horizon in trading days: ``H`` (config default) or an int."""
        if self.purge_horizon == "H":
            return int(self.h_trading_days)
        return int(self.purge_horizon)


class SweepConfig(BaseModel):
    """Barrier sweep grid + selection rule (configs/labels_v2.yaml ``sweep``).

    Selection is only ever on train+val (test untouched). A combo is eligible
    iff event rate in ``[target_event_min, target_event_max]`` on daily
    candidates AND ``b_net = k_tp/k_sl - cost_r >= min_b_net`` AND coverage
    ``>= min_coverage``; the best eligible is chosen by ``ev_net``.
    """

    k_sl_min: float = Field(default=1.5, gt=0.0)
    k_sl_max: float = Field(default=1.75, gt=0.0)
    k_sl_step: float = Field(default=0.25, gt=0.0)
    k_tp_min: float = Field(default=2.75, gt=0.0)
    k_tp_max: float = Field(default=3.25, gt=0.0)
    k_tp_step: float = Field(default=0.25, gt=0.0)
    h_min: int = Field(default=6, ge=1)
    h_max: int = Field(default=7, ge=1)
    target_event_min: float = Field(default=0.09, ge=0.0, le=1.0)
    target_event_max: float = Field(default=0.15, ge=0.0, le=1.0)
    min_b_net: float = Field(default=1.9, gt=0.0)
    cost_r_estimate: float = Field(default=0.05, ge=0.0)
    min_coverage: int = Field(default=10, ge=1)
    min_year_samples: int = Field(default=5, ge=1)
    #: Доля train+val решений, проходящих фактический cost-фильтр ``c_R <= max_cost_r``.
    #: Если в labels есть ``cost_ok``/``c_R``/``c_R_cash`` (cost-aware sweep), метрики
    #: считаются только по cost-ok строкам, а ``b_net = k_tp/k_sl - median(c_R)``.
    min_cost_ok_share: float = Field(default=0.70, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate(self) -> "SweepConfig":
        if self.k_sl_min > self.k_sl_max or self.k_tp_min > self.k_tp_max:
            raise ValueError("sweep *_min must be <= *_max")
        if self.h_min > self.h_max:
            raise ValueError("sweep h_min must be <= h_max")
        if self.target_event_min > self.target_event_max:
            raise ValueError("target_event_min must be <= target_event_max")
        return self

    @classmethod
    def from_yaml(cls, path: Path | str | None = None) -> "SweepConfig":
        import yaml

        cfg_path = Path(path) if path is not None else DEFAULT_LABELS_V2_YAML
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or "sweep" not in raw:
            raise ValueError(f"{cfg_path}: expected a top-level 'sweep' key")
        return cls.model_validate(raw["sweep"])


# ---------------------------------------------------------------------------
# Primitives
# ---------------------------------------------------------------------------


def _hm_to_timedelta(hm: str) -> pd.Timedelta:
    """''HH:MM'' -> Timedelta; raises on malformed input (fail fast, no silent 0)."""
    try:
        hour_s, minute_s = str(hm).split(":")
        hour, minute = int(hour_s), int(minute_s)
    except (ValueError, AttributeError) as exc:
        raise ValueError(f"window_utc_min element must be 'HH:MM', got {hm!r}") from exc
    if not (0 <= hour < 24 and 0 <= minute < 60):
        raise ValueError(f"window_utc_min element out of range: {hm!r}")
    return pd.Timedelta(hours=hour, minutes=minute)


def _day_ts(day: Any, hm: str) -> pd.Timestamp:
    """A daily bar's representative UTC timestamp = ``day + HH:MM`` (the window
    end by default). One fixed convention keeps ``decision_ts``/``t1_ts``
    deterministic and the day-axis ordering trivial."""
    return pd.Timestamp(day).normalize() + _hm_to_timedelta(hm)


def _normalize_daily(daily: pd.DataFrame) -> pd.DataFrame:
    """Trading-day bars: numeric OHLC, drop NaN/zero-close rows, sort by date.

    Delegates to the shared :func:`daily_common.normalize_daily` (one cleaning
    path for labels and features, RULES §7 / MED-1 F2): dup ``TRADEDATE`` ->
    keep first, all-NaN placeholder rows -> drop, ``OPEN==0`` rows kept numeric
    (the features ``gap_d0`` site guards them to NaN). On the frozen daily lake
    those branches are no-ops (0 dups / 0 OPEN==0-with-CLOSE!=0), so the relabel
    is byte-identical to the frozen ``RUN-20261201-112000-b4cbe99`` (warm-up).
    """
    from nn_robot.data.daily_common import normalize_daily

    return normalize_daily(daily)


def _build_front_index(
    front_family: pd.DataFrame | None,
    contract_id: str,
    days_before_expiry: int,
) -> dict[str, Any] | None:
    """Family-level front lookup indexed by normalized ``day``.

    ``front_family`` is one family's slice of ``front_v2.build_front_calendar``
    output (all trading days: front secid, gap days, roll windows included).
    """
    if front_family is None or len(front_family) == 0:
        return None
    for col in _FRONT_REQUIRED:
        if col not in front_family.columns:
            raise ValueError(f"front_family must have a {col!r} column")
    ff = front_family.copy()
    ff["day"] = pd.to_datetime(ff["day"], errors="coerce").dt.normalize()
    for col in ("days_to_expiry", "is_roll_window", "front_switch", "is_gap"):
        ff[col] = pd.to_numeric(ff[col], errors="coerce")
    ff = ff.dropna(subset=["day"]).drop_duplicates(subset=["day"])
    return {
        "df": ff.set_index("day"),
        "contract": str(contract_id),
        "dbe": int(days_before_expiry),
    }


def _is_front_day(front_index: dict[str, Any] | None, day: Any) -> bool:
    """True iff the contract is the non-gap front contract on ``day``."""
    if front_index is None:
        return True
    key = pd.Timestamp(day).normalize()
    if key not in front_index["df"].index:
        return False
    row = front_index["df"].loc[key]
    return (not bool(row["is_gap"])) and str(row["secid"]) == front_index["contract"]


def _span_reason(
    front_index: dict[str, Any] | None,
    expiry_ts: np.datetime64 | None,
    day_lo: Any,
    day_hi: Any,
) -> str | None:
    """Roll/expiry/gap exclusion reason for a label window ``[day_lo, day_hi]``.

    Returns ``None`` when the window is clean. With a front calendar: every
    family trading day in the span must be the same non-gap front contract,
    outside its roll/expiry window (``days_to_expiry > days_before_expiry``).
    Without it: a plain ``expiry`` date fallback -- the window must end strictly
    before `expiry`.
    """
    if front_index is not None:
        ff = front_index["df"]
        lo = pd.Timestamp(day_lo).normalize()
        hi = pd.Timestamp(day_hi).normalize()
        sub = ff.loc[(ff.index >= lo) & (ff.index <= hi)]
        if len(sub) == 0:
            return "roll/expiry"
        for _, row in sub.iterrows():
            if bool(row["is_gap"]) or str(row["secid"]) != front_index["contract"]:
                return "roll"
            if bool(row["is_roll_window"]):
                return "expiry-week"
            dte = row["days_to_expiry"]
            if pd.notna(dte) and float(dte) <= float(front_index["dbe"]):
                return "expiry-week"
        return None
    if expiry_ts is not None:
        if pd.Timestamp(day_hi).normalize().to_datetime64() >= expiry_ts:
            return "expiry"
    return None


# ---------------------------------------------------------------------------
# Daily triple-barrier labeling
# ---------------------------------------------------------------------------


def label_daily_contract(
    daily: pd.DataFrame,
    *,
    config: LabelsV2Config,
    side: int = 1,
    contract_id: str = "",
    front_family: pd.DataFrame | None = None,
    expiry: date | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Label one contract's daily decision rows (PROJECT_PLAN_V2 §3).

    Parameters
    ----------
    daily : the contract's daily bars (TRADEDATE + OHLC; VOLUME/OPENPOSITION
        optional). ``side`` : +1 long / -1 short.
    config : :class:`LabelsV2Config`.
    contract_id : SECID, copied into the output for reporting.
    front_family : one family's front calendar (rows for all trading days) --
        restricts decisions to front days and excludes windows spanning
        roll/expiry/gap. When omitted, only an explicit ``expiry`` fallback (or
        no exclusion at all) is applied.
    expiry : LASTTRADEDATE-based fallback exclusion for tests without a front
        calendar (labels whose window reaches the expiry are excluded).

    Returns
    -------
    ``(labels_df, meta)`` -- valid decision rows (schema :data:`LABELS_V2_COLUMNS`)
    and per-call counters. Deterministic; ``r_multiple`` is net of entry + gap
    slippage (cash/commission is out of scope for T3 labels).
    """
    if int(side) not in (1, -1):
        raise ValueError(f"side must be +1 or -1, got {side!r}")
    bars = _normalize_daily(daily)
    n = len(bars)
    h = int(config.h_trading_days)
    entry_slip = float(config.entry_slippage_bps) / _BPS
    gap_slip = float(config.gap_slippage_bps) / _BPS
    hm_end = config.window_utc_min[1]

    days = bars["TRADEDATE"].astype("datetime64[ns]").to_numpy()
    opens = bars["OPEN"].to_numpy(dtype=float)
    highs = bars["HIGH"].to_numpy(dtype=float)
    lows = bars["LOW"].to_numpy(dtype=float)
    closes = bars["CLOSE"].to_numpy(dtype=float)

    atr = atr_wilder(bars, config.atr_period)
    atr_pct: dict[np.datetime64, float] = {}
    if len(atr):
        atr_pct = {
            k: float(v)
            for k, v in zip(
                atr.index.to_numpy(dtype="datetime64[ns]"),
                atr["atr_pct"].to_numpy(dtype=float),
            )
        }

    front_index = _build_front_index(front_family, contract_id, config.roll_days_before_expiry)
    expiry_ts = np.datetime64(expiry, "D") if expiry is not None else None

    meta = {
        "n_labeled": 0, "n_excluded_atr": 0, "n_excluded_window": 0,
        "n_excluded_not_front": 0, "n_excluded_roll": 0,
    }
    records: list[dict[str, Any]] = []

    for i in range(1, n):
        if i + h > n - 1:
            meta["n_excluded_window"] += 1  # vertical barrier needs D..D+H bars
            continue
        d_ref = days[i - 1]
        if d_ref not in atr_pct or not math.isfinite(atr_pct[d_ref]):
            meta["n_excluded_atr"] += 1  # insufficient PIT history (period warmup)
            continue
        if not _is_front_day(front_index, days[i]):
            meta["n_excluded_not_front"] += 1
            continue
        reason = _span_reason(front_index, expiry_ts, days[i], days[i + h])
        if reason is not None:
            meta["n_excluded_roll"] += 1
            continue

        atr_val = float(atr_pct[d_ref])  # strictly <= D-1 (PIT)
        entry = opens[i + 1] * (1.0 + side * entry_slip)
        sl = entry * (1.0 - side * config.k_sl * atr_val)
        tp = entry * (1.0 + side * config.k_tp * atr_val)

        hit_j: int | None = None
        barrier = "time"
        is_timeout = True
        gap_sl = False
        fill = closes[i + h]
        y = 0
        for j in range(i + 1, i + h + 1):  # scan days D+1..D+H (vertical)
            w_open, w_high, w_low = opens[j], highs[j], lows[j]
            if side == 1:
                tp_hit = w_high >= tp
                sl_hit = w_low <= sl
            else:  # mirrored short geometry
                tp_hit = w_low <= tp
                sl_hit = w_high >= sl
            if not (tp_hit or sl_hit):
                continue
            hit_j = j
            if sl_hit:
                # SL-first on a simultaneous touch (conservative, ADR-0002).
                barrier = "sl"
                is_timeout = False
                gap_sl = bool(w_open <= sl) if side == 1 else bool(w_open >= sl)
                if gap_sl:
                    fill = w_open * (1.0 - side * gap_slip)  # gap fill open+slip
                else:
                    fill = sl
                y = 0
            else:
                barrier = "tp"
                is_timeout = False
                gap_sl = False
                fill = tp
                y = 1
            break
        if hit_j is None:
            hit_j = i + h
            barrier = "time"
            is_timeout = True
            gap_sl = False
            fill = closes[i + h]
            y = 0

        denom = abs(entry - sl)
        r_multiple = side * (fill - entry) / denom if denom > 0.0 else np.nan

        records.append({
            "day": pd.Timestamp(days[i]).normalize(),
            "decision_ts": _day_ts(days[i], hm_end),
            "contract_id": contract_id,
            "side": int(side),
            "entry": entry, "sl": sl, "tp": tp,
            "y": int(y), "barrier": barrier,
            "is_timeout": is_timeout, "is_gap_sl": gap_sl,
            "fill_price": fill, "r_multiple": r_multiple,
            "atr_pct": atr_val, "t1_ts": _day_ts(days[hit_j], hm_end),
            "k_sl": config.k_sl, "k_tp": config.k_tp, "h": h,
        })
        meta["n_labeled"] += 1

    return _build_v2_frame(records), meta


def _build_v2_frame(records: list[dict[str, Any]]) -> pd.DataFrame:
    """Assemble the T3 DataFrame in exact column order with fixed dtypes."""
    out = pd.DataFrame(records, columns=LABELS_V2_COLUMNS)
    if len(out):
        out["day"] = pd.to_datetime(out["day"]).dt.normalize()
        out["decision_ts"] = pd.to_datetime(out["decision_ts"], errors="coerce", utc=True)
        out["t1_ts"] = pd.to_datetime(out["t1_ts"], errors="coerce", utc=True)
        out["side"] = out["side"].astype("int8")
        out["y"] = out["y"].astype("int8")
        out["is_timeout"] = out["is_timeout"].astype(bool)
        out["is_gap_sl"] = out["is_gap_sl"].astype(bool)
        for col in ("entry", "sl", "tp", "fill_price", "r_multiple",
                    "atr_pct", "k_sl", "k_tp"):
            out[col] = out[col].astype("float64")
        out["h"] = out["h"].astype("int64")
    return out


def event_rate_table(labels: pd.DataFrame) -> pd.DataFrame:
    """Per (contract_id, month) labeled/TP counts and event rate.

    ``month`` = the decision day's month; deterministic aggregation for the
    ``reports/labels-<run>-<side>.json`` event table (T3 artifacts).
    """
    if len(labels) == 0:
        return pd.DataFrame(
            columns=["contract_id", "month", "n", "n_tp", "event_rate"])
    df = labels.copy()
    # day may degrade to object when empty frames were concatenated; coerce.
    df["day"] = pd.to_datetime(df["day"], errors="coerce").dt.normalize()
    df = df.dropna(subset=["day"])
    df["month"] = df["day"].dt.to_period("M")
    tbl = (
        df.groupby(["contract_id", "month"], sort=True)
        .agg(n=("y", "size"), n_tp=("y", "sum"))
        .reset_index()
    )
    tbl["event_rate"] = tbl["n_tp"] / tbl["n"]
    return tbl


# ---------------------------------------------------------------------------
# Time-based split (day axis)
# ---------------------------------------------------------------------------


def _validate_split_fractions(
    train_fraction: float, validation_fraction: float, test_fraction: float,
) -> None:
    if not (0.0 < train_fraction < 1.0
            and 0.0 < validation_fraction < 1.0
            and 0.0 < test_fraction < 1.0):
        raise ValueError("fractions must each be in (0, 1)")
    if validation_fraction > MAX_SEGMENT_FRACTION:
        raise ValueError(
            f"validation_fraction {validation_fraction} > "
            f"{MAX_SEGMENT_FRACTION} (hard limit)")
    if test_fraction > MAX_SEGMENT_FRACTION:
        raise ValueError(
            f"test_fraction {test_fraction} > {MAX_SEGMENT_FRACTION} (hard limit)")
    if train_fraction + validation_fraction + test_fraction > 1.0 + 1e-12:
        raise ValueError("fractions sum to more than 1.0")


@dataclass(frozen=True)
class DaySplit:
    """70/15/15 split on the *trading-day* axis (not row count).

    ``masks`` turns label decision-days into train/val/test masks aligned to the
    input labels, applying purge (``t1 > boundary``, horizon = ``purge_days``)
    and embargo (first ``embargo_days`` trading days of a segment head).
    """

    trade_days: np.ndarray  # sorted unique datetime64[ns] (normalized)
    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray
    boundary_train_val: pd.Timestamp  # first validation day (midnight UTC)
    boundary_val_test: pd.Timestamp  # first test day (midnight UTC)

    @property
    def n_train(self) -> int:
        return int(len(self.train_idx))

    @property
    def n_val(self) -> int:
        return int(len(self.val_idx))

    @property
    def n_test(self) -> int:
        return int(len(self.test_idx))

    def masks(
        self, dates: Any, *, purge_days: int = 0, embargo_days: int = 5,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Boolean train/val/test masks aligned to ``dates`` (label decision days).

        - purge: a label whose window reaches its segment boundary
          (``ordinal + purge_days >= segment_start`` -> ``t1 > boundary``) leaves
          the segment.
        - embargo: labels whose decision day is among the first ``embargo_days``
          trading days after their segment boundary are dropped.
        """
        if purge_days < 0:
            raise ValueError(f"purge_days must be >= 0, got {purge_days}")
        if embargo_days < 0:
            raise ValueError(f"embargo_days must be >= 0, got {embargo_days}")
        src = np.asarray(
            pd.DatetimeIndex(pd.to_datetime(np.asarray(dates)))
            .normalize()
            .to_numpy(dtype="datetime64[ns]")
        )
        m = len(self.trade_days)
        ords = np.searchsorted(self.trade_days, src)
        ok = (ords < m) & (self.trade_days[np.clip(ords, 0, m - 1)] == src)
        if not bool(ok.all()):
            bad = [str(x) for x in src[~ok][:5]]
            raise ValueError(
                f"decision dates not present in the trading-day calendar: {bad}")

        n_train, n_val = self.n_train, self.n_val
        tr = (ords < n_train) & (ords + purge_days < n_train)
        va = (ords >= n_train) & (ords < n_train + n_val) \
            & (ords + purge_days < n_train + n_val)
        te = ords >= n_train + n_val
        # embargo the first E trading days of each segment head
        va = va & ~((ords >= n_train) & (ords < n_train + embargo_days))
        te = te & ~((ords >= n_train + n_val) & (ords < n_train + n_val + embargo_days))
        return tr, va, te


def day_axis_split(
    trade_days: Any,
    *,
    train_fraction: float = 0.70,
    validation_fraction: float = 0.15,
    test_fraction: float = 0.15,
    min_days: int = 3,
) -> DaySplit:
    """Chronological 70/15/15 split over *unique trading days* (PROJECT_PLAN_V2 §4).

    ``test`` is the last contiguous tail (never more than 15% of the days);
    ``val`` likewise. Assertions mirror RULES §3.1 (dol fractions <= 15%).
    """
    _validate_split_fractions(train_fraction, validation_fraction, test_fraction)
    days = np.unique(
        pd.DatetimeIndex(pd.to_datetime(np.asarray(trade_days)))
        .normalize()
        .to_numpy(dtype="datetime64[ns]")
    )
    days = np.sort(days)
    n = len(days)
    if n < min_days:
        raise ValueError(
            f"day_axis_split needs >= {min_days} trading days, got {n}")
    n_val = int(np.floor(n * validation_fraction))
    n_test = int(np.floor(n * test_fraction))
    n_train = n - n_val - n_test
    # Hard invariants (RULES §3.1 / V2 §4): val/test each <= 15% of the days.
    assert n_val / n <= MAX_SEGMENT_FRACTION + 1e-12
    assert n_test / n <= MAX_SEGMENT_FRACTION + 1e-12
    assert n_train >= 1
    train_idx = np.arange(n_train, dtype=np.int64)
    val_idx = np.arange(n_train, n_train + n_val, dtype=np.int64)
    test_idx = np.arange(n_train + n_val, n, dtype=np.int64)
    return DaySplit(
        trade_days=days,
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
        boundary_train_val=pd.Timestamp(days[n_train]),
        boundary_val_test=pd.Timestamp(days[n_train + n_val]),
    )


def split_summary(
    config: LabelsV2Config,
    trade_days: Any,
    labels: pd.DataFrame,
) -> dict:
    """Machine-readable 70/15/15 split summary for ``run.json`` (acceptance).

    Pure bookkeeping: masks the labeled rows with the same purge/embargo the
    pipeline applies (``purge = H``/``purge_horizon``, ``embargo_days``). It does
    NOT touch label bytes and is not a labeling/parameter choice (test is only
    reported, never selected on).
    """
    split = day_axis_split(
        pd.to_datetime(np.asarray(trade_days)).normalize(),
        train_fraction=float(config.split_fractions[0]),
        validation_fraction=float(config.split_fractions[1]),
        test_fraction=float(config.split_fractions[2]),
    )
    purge_days = (
        config.h_trading_days if config.purge_horizon == "H"
        else int(config.purge_horizon)
    )
    trm, vam, tem = split.masks(
        labels["day"], purge_days=purge_days, embargo_days=config.embargo_days)
    return {
        "n_days_total": len(split.trade_days),
        "n_days_train": split.n_train,
        "n_days_val": split.n_val,
        "n_days_test": split.n_test,
        "boundary_train_val": str(pd.Timestamp(split.boundary_train_val).date()),
        "boundary_val_test": str(pd.Timestamp(split.boundary_val_test).date()),
        "purge_days": purge_days,
        "embargo_days": config.embargo_days,
        "rows_train": int(trm.sum()),
        "rows_val": int(vam.sum()),
        "rows_test": int(tem.sum()),
        "y_train": int(labels.loc[trm, "y"].sum()),
        "y_val": int(labels.loc[vam, "y"].sum()),
        "y_test": int(labels.loc[tem, "y"].sum()),
    }


# ---------------------------------------------------------------------------
# Sweep (train+val only)
# ---------------------------------------------------------------------------


def sweep_grid(sweep: SweepConfig) -> list[tuple[float, float, int]]:
    """Deterministic barrier grid: k_sl x k_tp x H (ascending, no randomness)."""
    ksl = _arange_grid(sweep.k_sl_min, sweep.k_sl_max, sweep.k_sl_step)
    ktp = _arange_grid(sweep.k_tp_min, sweep.k_tp_max, sweep.k_tp_step)
    hs = list(range(int(sweep.h_min), int(sweep.h_max) + 1))
    return [(float(a), float(b), int(c)) for a in ksl for b in ktp for c in hs]


def _arange_grid(lo: float, hi: float, step: float) -> list[float]:
    """``[lo, lo+step, ...] <= hi`` rounded (no float-drift endpoints)."""
    out: list[float] = []
    v = float(lo)
    while v <= float(hi) + 1e-9:
        out.append(round(v, 10))
        v += float(step)
    return out


def linear_b_net(k_sl: float, k_tp: float, cost_r: float) -> float:
    """``b`` net of costs by a linear approximation: ``k_tp/k_sl - cost_r``.

    ``cost_r`` is the round-trip cost as a fraction of the SL distance (R
    units). This is the approximate branch of the sweep (V2 §3); a full
    :class:`CostModel`-derived cost_R is optional (see :func:`cost_model_b_net`).
    """
    if k_sl <= 0 or k_tp <= 0:
        raise ValueError("k_sl/k_tp must be positive")
    return k_tp / k_sl - float(cost_r)


def cost_model_b_net(
    cost_model: Any, k_sl: float, k_tp: float,
    *, notional: float, daily_turnover: float, buy_sell_fee: float,
    sl_distance_rub: float, additional_list: bool = False,
    margin_per_contract: float | None = None,
) -> float:
    """``b`` net of costs via :class:`nn_robot.backtest.costs.CostModel`.

    Uses the full breakdown's ``c_R`` (cash + slippage) as the cost fraction of
    the SL distance. Optional; the sweep itself runs on the linear estimate.
    ``margin_per_contract`` is required when ``commission_basis="margin"``
    (ADR-0018: T-Invest charges the commission from ГО, not from notional).
    """
    bd = cost_model.breakdown(
        notional=notional, daily_turnover=daily_turnover,
        buy_sell_fee=buy_sell_fee, sl_distance_rub=sl_distance_rub,
        contracts=1, additional_list=additional_list,
        margin_per_contract=margin_per_contract,
    )
    return k_tp / k_sl - float(bd.c_R)


@dataclass(frozen=True)
class SweepRecord:
    k_sl: float
    k_tp: float
    h: int
    b_net: float
    coverage: int  # labeled decisions on train+val
    event_rate: float  # y=1 share on cost-ok train+val daily candidates
    ev_net: float  # mean net R (r_multiple - c_R_cash - cost estimate fallback)
    year_min: float
    year_max: float
    year_stability: float
    eligible: bool
    cost_ok_share: float = 1.0  # share passing c_R <= max_cost_r
    n_cost_ok: int = 0          # cost-ok decisions on train+val
    c_R_median: float = 0.0     # median full cost in R (0 when cost columns absent)


@dataclass(frozen=True)
class SweepReport:
    records: list[SweepRecord]
    best: SweepRecord | None
    eligible_count: int


LabelFn = Callable[[float, float, int], pd.DataFrame]


def run_sweep(
    label_fn: LabelFn,
    sweep: SweepConfig,
    *,
    trade_days: Any,
    train_fraction: float = 0.70,
    validation_fraction: float = 0.15,
    test_fraction: float = 0.15,
    embargo_days: int = 5,
    purge_days: int | None = None,
) -> SweepReport:
    """Evaluate every k/k/H combo **on train+val only** (test never consulted).

    ``label_fn(k_sl, k_tp, h)`` must return a labeled decision frame (at least
    ``day``, ``y``, ``r_multiple``) covering all segments; test rows are masked
    out here, so no labeling choice the sweep observes is ever chosen on test.

    ``purge_days=None`` uses each combo's own ``H`` (``purge = H``, V2 §4);
    an int fixes it for every combo. ``embargo_days`` is the split's embargo.
    """
    split = day_axis_split(
        trade_days,
        train_fraction=train_fraction,
        validation_fraction=validation_fraction,
        test_fraction=test_fraction,
    )
    records: list[SweepRecord] = []
    for k_sl, k_tp, h in sweep_grid(sweep):
        df = label_fn(k_sl, k_tp, h)
        if not {"day", "y"}.issubset(df.columns):
            raise ValueError("label_fn output must have 'day' and 'y' columns")
        pur = h if purge_days is None else max(int(purge_days), h)
        trm, vam, _ = split.masks(df["day"], purge_days=pur, embargo_days=embargo_days)
        sub = df[trm | vam]
        n = int(len(sub))

        # Cost-aware branch (T3 cost audit): labels may carry ``cost_ok``/``c_R``/
        # ``c_R_cash`` from the script. Metrics are then measured only on rows
        # that pass the engine's c_R <= max_cost_r filter, and b uses the actual
        # median c_R -- otherwise the linear plan estimate is used (legacy tests).
        if n and "cost_ok" in sub.columns:
            ok = sub["cost_ok"].astype(bool).to_numpy()
            cost_ok_share = float(ok.mean())
            eval_df = sub.loc[ok]
        else:
            cost_ok_share = 1.0 if n else 0.0
            eval_df = sub
        n_eval = int(len(eval_df))
        event_rate = float(eval_df["y"].mean()) if n_eval else 0.0

        if n_eval and "r_multiple" in eval_df.columns:
            if "c_R_cash" in eval_df.columns:
                ev_net = float((eval_df["r_multiple"] - eval_df["c_R_cash"]).mean())
            else:
                ev_net = float(eval_df["r_multiple"].mean()) - sweep.cost_r_estimate
        elif n_eval:
            rmean = float(event_rate * (k_tp / k_sl) - (1.0 - event_rate))
            ev_net = rmean - sweep.cost_r_estimate
        else:
            ev_net = 0.0

        if n_eval and "c_R" in eval_df.columns:
            c_R_median = float(eval_df["c_R"].median())
            b_net = k_tp / k_sl - c_R_median
        else:
            c_R_median = 0.0
            b_net = linear_b_net(k_sl, k_tp, sweep.cost_r_estimate)

        year_min = year_max = year_stability = np.nan
        if n_eval:
            yr = eval_df["day"].dt.year
            grouped = eval_df.assign(_yr=yr)
            sizes = grouped.groupby("_yr").size()
            keep = sizes[sizes >= sweep.min_year_samples].index
            if len(keep):
                rates = grouped[grouped["_yr"].isin(keep)].groupby("_yr")["y"].mean()
                year_min = float(rates.min())
                year_max = float(rates.max())
                year_stability = float(rates.max() - rates.min())

        eligible = bool(
            sweep.target_event_min <= event_rate <= sweep.target_event_max
            and b_net >= sweep.min_b_net
            and n >= sweep.min_coverage
            and n_eval >= sweep.min_coverage
            and cost_ok_share >= sweep.min_cost_ok_share
        )
        records.append(SweepRecord(
            k_sl=k_sl, k_tp=k_tp, h=h, b_net=b_net,
            coverage=n, event_rate=event_rate, ev_net=ev_net,
            year_min=year_min, year_max=year_max, year_stability=year_stability,
            eligible=eligible,
            cost_ok_share=cost_ok_share, n_cost_ok=n_eval,
            c_R_median=c_R_median,
        ))

    eligible = [r for r in records if r.eligible]
    eligible.sort(key=lambda r: (r.ev_net, r.event_rate, r.coverage), reverse=True)
    best = eligible[0] if eligible else None
    return SweepReport(records=records, best=best, eligible_count=len(eligible))


# ---------------------------------------------------------------------------
# Label-geometry acceptance (W0.4)
# ---------------------------------------------------------------------------
#
# Single source of truth for the label-geometry admissibility rule is
# ``configs/label_geometry_acceptance.yaml`` (see ADR-0020 §2 for the active
# profile and the pre-W0.4 inline rule kept as ``legacy_script``). The pure
# :func:`acceptance` evaluates one *metrics record* (as produced by
# ``scripts/recheck_geometry.py:metrics_for``) against a profile and returns
# only the admissibility flag + failed criteria. Metrics are never recomputed
# here; changing the profile changes only ``eligible``/``failed``.


DEFAULT_LABEL_GEOMETRY_ACCEPTANCE_YAML = (
    PROJECT_ROOT / "configs" / "label_geometry_acceptance.yaml"
)

# Module-level cache of the *default* YAML (tests may bypass it by passing an
# explicit ``path`` to :func:`load_label_geometry_acceptance`).
_GEOMETRY_ACCEPTANCE_CFG: dict[str, Any] | None = None


def load_label_geometry_acceptance(
    path: Path | str | None = None,
) -> dict[str, Any]:
    """Load the label-geometry acceptance config (single source of truth).

    ``path`` overrides the default ``configs/label_geometry_acceptance.yaml``
    (used by tests to prove thresholds are read from the YAML). Returns the
    parsed map with top-level ``active_profile`` and ``profiles``.

    Raises :class:`ValueError` on a malformed schema (missing ``profiles`` with
    at least one entry and each entry carrying a ``criteria`` list).
    """
    global _GEOMETRY_ACCEPTANCE_CFG
    import yaml  # local import (module otherwise avoids a top-level yaml dep)

    if path is None:
        if _GEOMETRY_ACCEPTANCE_CFG is not None:
            return _GEOMETRY_ACCEPTANCE_CFG
        path = DEFAULT_LABEL_GEOMETRY_ACCEPTANCE_YAML
    cfg_path = Path(path)
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("profiles"), dict) \
            or not raw["profiles"]:
        raise ValueError(
            f"{cfg_path}: expected top-level 'profiles' with >= 1 entry")
    for name, prof in raw["profiles"].items():
        if not isinstance(prof, dict) or not isinstance(prof.get("criteria"), list):
            raise ValueError(f"{cfg_path}: profile {name!r} needs a 'criteria' list")
        for crit in prof["criteria"]:
            if not isinstance(crit, dict) or "name" not in crit or "op" not in crit:
                raise ValueError(f"{cfg_path}: profile {name!r} has a malformed criterion")
    if path == DEFAULT_LABEL_GEOMETRY_ACCEPTANCE_YAML:
        _GEOMETRY_ACCEPTANCE_CFG = raw
    return raw


def _criterion_pass(crit: dict[str, Any], point: Mapping[str, Any]) -> bool:
    """Evaluate one YAML criterion against a metrics record (fail-closed)."""
    op = crit["op"]
    if op == "range":
        v = point.get(crit["field"])
        return v is not None and float(crit["low"]) <= float(v) <= float(crit["high"])
    if op == "ge":
        v = point.get(crit["field"])
        return v is not None and float(v) >= float(crit["value"])
    if op == "le":
        v = point.get(crit["field"])
        return v is not None and float(v) <= float(crit["value"])
    if op == "spread":
        lo, hi = point.get(crit["min_field"]), point.get(crit["max_field"])
        return lo is not None and hi is not None \
            and float(hi) - float(lo) <= float(crit["value"])
    raise ValueError(f"unknown acceptance criterion op {op!r}")


def acceptance(
    point: Mapping[str, Any],
    profile: str | Mapping[str, Any],
    *,
    config_path: Path | str | None = None,
) -> dict[str, Any]:
    """Evaluate one geometry point against an acceptance profile.

    Parameters
    ----------
    point : a metrics record as produced by ``recheck_geometry.metrics_for``
        (must carry the fields referenced by the profile's criteria -- missing
        fields fail their criterion fail-closed).
    profile : either a profile *name* resolved from the acceptance YAML
        (``"adr0020"`` or ``"legacy_script"``) or an inline profile dict
        ``{"name": ..., "criteria": [...]}`` for tests/custom rules.
    config_path : override the acceptance YAML (tests prove the rule is read
        from the file).

    Returns
    -------
    ``{"eligible": bool, "failed": [criterion names], "profile": name}``.
    ``eligible`` is pure: it depends only on ``point``, the profile's criteria
    and the YAML thresholds. Numbers are never recomputed in this function.
    """
    cfg = load_label_geometry_acceptance(config_path)
    if isinstance(profile, str):
        name = profile
        prof = cfg["profiles"].get(profile)
        if prof is None:
            raise ValueError(
                f"unknown acceptance profile {profile!r}; "
                f"available: {sorted(cfg['profiles'])}")
    else:
        name = str(profile.get("name", "<inline>"))
        prof = profile
    failed = [
        str(c["name"]) for c in prof["criteria"]
        if not _criterion_pass(c, point)
    ]
    return {"eligible": len(failed) == 0, "failed": failed, "profile": name}


__all__ = [
    "PROJECT_ROOT", "DEFAULT_LABELS_V2_YAML", "LABELS_V2_COLUMNS",
    "MAX_SEGMENT_FRACTION",
    "LabelsV2Config", "SweepConfig", "DaySplit", "SweepRecord", "SweepReport",
    "label_daily_contract", "event_rate_table",
    "day_axis_split", "sweep_grid", "linear_b_net", "cost_model_b_net",
    "run_sweep",
    "DEFAULT_LABEL_GEOMETRY_ACCEPTANCE_YAML",
    "load_label_geometry_acceptance", "acceptance",
]
