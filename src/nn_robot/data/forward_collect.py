"""Forward order-book + tape collection for MOEX FORTS fronts (ADR-0022).

Every trading day, during 18:45-18:58 MSK, snapshots of the order book
(depth 10/20/50) and the last-trades tape are captured for the current front
contract of each family (16 families, ``configs/universe_v2.yaml``) through the
read-only T-Invest MarketDataService and written to per-day partitions:

    <out_root>/<YYYY-MM-DD>/<TICKER>_depth{10,20,50}.parquet
    <out_root>/<YYYY-MM-DD>/<TICKER>_trades.parquet
    <out_root>/<YYYY-MM-DD>/manifest.json

Design constraints (ADR-0022 / RULES):
- read-only contour: only GetOrderBook / GetLastTrades / Futures listing; no orders.
- API budget: ``GetOrderBook + GetLastTrades <= max_quotes_min`` per minute
  (T-Invest quotes limit 300/min). Round spacing is *derived from the budget*
  (``interval_seconds`` is only a floor), jitter adds anti-sync wiggle on top.
- idempotent per day: if the day partition is already ``complete`` the run
  returns ``skipped`` *before* any network; partial partitions (from a crashed
  earlier run) are merged + deduplicated instead of overwritten.
- QA gate (fail-fast, before ``complete`` is written): rows>0, timestamps inside
  the window, no NaN prices, ``ask >= bid`` at level, monotonic depth, per-family
  snapshot count >= ``min_snapshots_per_family``, depth-patch consistency across
  the 10/20/50 captures of one round (tolerance-based), trades present.
- retention 180 days: ``prune`` removes day partitions older than that.

All network is performed by an injectable client; the module itself never
touches the transport beyond mapping payloads, so tests use mocks only.
"""

from __future__ import annotations

import json
import logging
import math
import random
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Protocol

import pandas as pd

from nn_robot.data.transport import (
    DEFAULT_TIMEOUT_S,
    PROJECT_ROOT,
    TRANSIENT_READ_ERRORS,
    DataError,
    PermanentError,
    TransientError,
    make_ssl_context,
    repo_git_sha,
    retry_call,
    sha256_file,
)

logger = logging.getLogger(__name__)

# MOEX MSK is fixed UTC+3 (no DST since 2014): a fixed offset is safe and
# avoids depending on the OS tz-database.
MSK_TZ = timezone(timedelta(hours=3))

SCHEMA_VERSION = "1.0"

ORDERBOOK_COLUMNS = [
    "secid", "captured_ts_utc", "round_index", "depth",
    "side", "level", "price", "quantity",
]
TRADES_COLUMNS = ["secid", "time_utc", "direction", "price", "quantity"]

_DEFAULT_CONFIG_YAML = PROJECT_ROOT / "configs" / "forward_collect.yaml"
_DEFAULT_UNIVERSE_YAML = PROJECT_ROOT / "configs" / "universe_v2.yaml"
_DEFAULT_RETRY = {"attempts": 4, "base_delay_s": 0.5, "max_delay_s": 8.0}

# T-Invest futures-listing column candidates (InstrumentsService/Futures).
# Multiple spellings are probed; if none is present the resolver fails fast
# with FrontResolutionError instead of fabricating ids (task requirement).
_TICKER_COLUMNS = ("ticker",)
_FIGI_COLUMNS = ("figi",)
_EXPIRY_COLUMNS = (
    "expiration_date", "expireDate", "expirationDate", "expire_date",
    "last_trade_date", "lastTradeDate",
)


class QAFailure(DataError):
    """QA gate did not pass; the day partition is not marked complete."""


class FrontResolutionError(DataError):
    """The current front could not be resolved from the futures listing."""


# -- configuration ---------------------------------------------------------


@dataclass(frozen=True)
class ForwardCollectConfig:
    window_start_msk: str = "18:45"
    window_end_msk: str = "18:58"
    interval_seconds: float = 2.0          # spacing floor; budget may raise it
    jitter_seconds: float = 0.25           # anti-sync wiggle added to spacing
    depths: tuple[int, ...] = (10, 20, 50)
    families: tuple[str, ...] = ()         # empty = all families of universe_v2
    max_quotes_min: int = 300              # GetOrderBook + GetLastTrades budget
    min_snapshots_per_family: int = 3
    trades_limit: int = 1000               # GetLastTrades per-call row cap
    require_trades: bool = True            # QA: empty family tape is a failure
    depth_consistency_min_fraction: float = 0.5
    timestamp_slack_s: float = 1.0
    retention_days: int = 180
    retry: dict[str, Any] = field(default_factory=lambda: dict(_DEFAULT_RETRY))
    # ADR-0024: local trading-calendar fallback from the daily lake when the
    # ISS calendar endpoint is unavailable (fail-fast is preserved for days
    # neither source can decide). ``daily_lake_root`` is a project-relative
    # path to a daily lake root (RUN-* layout auto-detected, newest wins).
    calendar_fallback_enabled: bool = True
    daily_lake_root: str | None = None

    @classmethod
    def from_yaml(cls, path: Path | str | None = None) -> "ForwardCollectConfig":
        """Load the ``forward_collect`` section of ``configs/forward_collect.yaml``."""
        import yaml
        cfg_path = Path(path) if path is not None else _DEFAULT_CONFIG_YAML
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"{cfg_path}: expected a YAML mapping")
        section = raw.get("forward_collect")
        if not isinstance(section, dict):
            raise ValueError(f"{cfg_path}: missing 'forward_collect' section")
        cfg = dict(section)
        depths = tuple(sorted(int(d) for d in cfg.pop("depths", cls.depths)))
        families = tuple(str(f) for f in cfg.pop("families", cls.families))
        qa = cfg.pop("qa", None) or {}
        retry = dict(cfg.pop("retry", _DEFAULT_RETRY))
        if "timestamp_slack_s" in qa:
            cfg["timestamp_slack_s"] = qa["timestamp_slack_s"]
        if "require_trades" in qa:
            cfg["require_trades"] = bool(qa["require_trades"])
        if "depth_consistency_min_fraction" in qa:
            cfg["depth_consistency_min_fraction"] = float(qa["depth_consistency_min_fraction"])
        kwargs = {**cfg, "depths": depths, "families": families, "retry": retry}
        allowed = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        unknown = set(kwargs) - allowed
        if unknown:
            raise ValueError(f"{cfg_path}: unknown forward_collect keys: {sorted(unknown)}")
        return cls(**{k: v for k, v in kwargs.items() if v is not None})


@dataclass(frozen=True)
class Family:
    asset: str
    cluster: str
    secid_prefix: str


def load_families(path: Path | str | None = None) -> list[Family]:
    """Read the family list from ``configs/universe_v2.yaml`` (frozen source of
    truth for assets/prefixes/clusters). Fails fast if the section is missing."""
    import yaml
    cfg_path = Path(path) if path is not None else _DEFAULT_UNIVERSE_YAML
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{cfg_path}: expected a YAML mapping")
    entries = raw.get("families")
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"{cfg_path}: missing non-empty 'families' list")
    return [
        Family(asset=str(e["asset"]), cluster=str(e.get("cluster", "")),
               secid_prefix=str(e.get("secid_prefix", e["asset"])))
        for e in entries
        if isinstance(e, dict) and e.get("asset")
    ]


# -- time helpers ----------------------------------------------------------


def msk_to_utc(dt: datetime) -> datetime:
    """Convert a (naive MSK or any tz-aware) datetime to tz-aware UTC."""
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=MSK_TZ)
    return dt.astimezone(timezone.utc)


def parse_msk_time(value: str) -> time:
    for fmt in ("%H:%M:%S", "%H:%M"):
        try:
            return datetime.strptime(value, fmt).time()
        except ValueError:
            continue
    raise ValueError(f"invalid MSK time {value!r} (expected HH:MM or HH:MM:SS)")


def window_to_utc(day: date, start_msk: str, end_msk: str) -> tuple[datetime, datetime]:
    """Return the [start, end] collection windows in tz-aware UTC for ``day``."""
    start = datetime.combine(day, parse_msk_time(start_msk))
    end = datetime.combine(day, parse_msk_time(end_msk))
    if end <= start:
        raise ValueError(f"window end {end_msk} must be after start {start_msk}")
    return msk_to_utc(start), msk_to_utc(end)


# -- payload mapping (pure) ------------------------------------------------


def price_from_quotation(value: Any, *, default: float = float("nan")) -> float:
    """T-Invest Quotation ``{units, nano}`` -> float; str/int floats pass through."""
    if value is None:
        return default
    if isinstance(value, dict):
        units = value.get("units", 0)
        nano = value.get("nano", 0)
        try:
            return int(units) + int(nano) * 1e-9
        except (TypeError, ValueError):
            return default
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return default
    return default


def quantity_from(value: Any, *, default: float = float("nan")) -> float:
    """T-Invest quantities arrive as decimal strings; normalize to float."""
    if value is None:
        return default
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return default
    return default


def orderbook_snapshot(
    secid: str, depth: int, payload: dict[str, Any], *,
    round_index: int, captured_ts_utc: datetime,
) -> list[dict[str, Any]]:
    """Flatten one GetOrderBook payload into ORDERBOOK_COLUMNS rows.

    Asks are emitted best-first ascending in price, bids best-first descending;
    level 1 is the touch. Missing/malformed levels are dropped (no fabricated
    prices), so thin books simply yield fewer rows.
    """
    rows: list[dict[str, Any]] = []
    for side in ("asks", "bids"):
        levels = payload.get(side) or []
        if not isinstance(levels, list):
            continue
        for level, quote in enumerate(levels, start=1):
            if not isinstance(quote, dict):
                continue
            price = price_from_quotation(quote.get("price"))
            qty = quantity_from(quote.get("quantity"))
            rows.append({
                "secid": secid,
                "captured_ts_utc": captured_ts_utc,
                "round_index": round_index,
                "depth": int(depth),
                "side": side,
                "level": level,
                "price": price,
                "quantity": qty,
            })
    return rows


def trades_frame(secid: str, tape: pd.DataFrame) -> pd.DataFrame:
    """Normalize a GetLastTrades frame into TRADES_COLUMNS (UTC-aware).

    Built from column vectors (not incremental assignment into an empty
    DataFrame) so ``secid`` cannot be lost to index alignment.
    """
    if tape is None or tape.empty:
        return pd.DataFrame(columns=TRADES_COLUMNS)
    n = int(len(tape))
    if "time" in tape.columns:
        time_utc = pd.to_datetime(tape["time"], errors="coerce", utc=True)
    else:
        time_utc = pd.Series([pd.NaT] * n, dtype="datetime64[ns, UTC]")
    if "direction" in tape.columns:
        direction = tape["direction"].astype(str)
    else:
        direction = pd.Series([""] * n, dtype="object")
    if "price" in tape.columns:
        price = tape["price"].map(price_from_quotation)
    else:
        price = pd.Series([float("nan")] * n, dtype="float64")
    if "quantity" in tape.columns:
        quantity = tape["quantity"].map(quantity_from)
    else:
        quantity = pd.Series([float("nan")] * n, dtype="float64")
    out = pd.DataFrame({
        "secid": [str(secid)] * n,
        "time_utc": time_utc.to_numpy(),
        "direction": direction.to_numpy(),
        "price": price.to_numpy(),
        "quantity": quantity.to_numpy(),
    })
    return out[TRADES_COLUMNS].reset_index(drop=True)


# -- front resolution ------------------------------------------------------


def _first_present(df: pd.DataFrame, candidates: tuple[str, ...], *, what: str) -> str:
    for col in candidates:
        if col in df.columns:
            return col
    raise FrontResolutionError(
        f"futures listing has none of {what} columns {candidates!r}; "
        f"available: {sorted(df.columns)}"
    )


def resolve_front(
    futures_df: pd.DataFrame, families: list[Family], as_of: date,
) -> dict[str, dict[str, Any]]:
    """Resolve the *current* front contract per family at ``as_of``.

    The front is the non-expired instrument whose ticker starts with the
    family asset/prefix and whose expiry is the earliest (min days-to-expiry).
    Raises :class:`FrontResolutionError` (-> CLI "BLOCKED") when the listing is
    empty, a required column is missing, or no alive contract matches - never
    fabricate ids.
    """
    if futures_df is None or futures_df.empty:
        raise FrontResolutionError("futures listing is empty; cannot resolve fronts")
    df = futures_df.copy()
    ticker_col = _first_present(df, _TICKER_COLUMNS, what="ticker")
    figi_col = _first_present(df, _FIGI_COLUMNS, what="figi")
    expiry_col = _first_present(df, _EXPIRY_COLUMNS, what="expiry")
    df["_ticker"] = df[ticker_col].astype(str).str.strip()
    df["_figi"] = df[figi_col].astype(str).str.strip()
    df["_expiry"] = pd.to_datetime(df[expiry_col], errors="coerce", utc=True)

    resolved: dict[str, dict[str, Any]] = {}
    for fam in families:
        prefixes = tuple(sorted({fam.asset.upper(), fam.secid_prefix.upper()}))
        matched = df[df["_ticker"].str.upper().str.startswith(prefixes)].copy()
        alive = matched[matched["_expiry"].notna()]
        if as_of is not None:
            alive = alive[alive["_expiry"] > pd.Timestamp(as_of, tz="UTC")]
        if alive.empty:
            raise FrontResolutionError(
                f"family {fam.asset}: no active (non-expired) front for prefix "
                f"{prefixes!r} at {as_of} in the futures listing"
            )
        front = alive.sort_values("_expiry").iloc[0]
        expiry = front["_expiry"]
        resolved[fam.asset] = {
            "asset": fam.asset,
            "cluster": fam.cluster,
            "ticker": str(front[ticker_col]),
            "secid": str(front[ticker_col]),
            "figi": str(front[figi_col]),
            "expiry_utc": expiry.isoformat(),
            "days_to_expiry": int((expiry.date() - as_of).days),
        }
    return resolved


# -- API budget ------------------------------------------------------------


class QuotesBudget:
    """Derive a safe round spacing from the per-minute quotes budget.

    ``qpr`` = calls per round (families x (depths + one trades poll)). The
    spacing must guarantee that *any* 60-second sliding window contains at most
    ``max_quotes_min`` calls, so ``spacing >= 60 / floor(max_quotes_min / qpr)``.
    """

    def __init__(self, qpr: int, max_quotes_min: int) -> None:
        if qpr <= 0:
            raise ValueError("quotes per round must be > 0")
        if max_quotes_min <= 0:
            raise ValueError("max_quotes_min must be > 0")
        self.qpr = int(qpr)
        self.max_quotes_min = int(max_quotes_min)

    @property
    def rounds_per_minute(self) -> int:
        """Max whole rounds per minute that stay inside the budget."""
        return max(1, self.max_quotes_min // self.qpr)

    def min_spacing_s(self) -> float:
        """Minimum round spacing (seconds) that keeps every 60s window in budget."""
        return 60.0 / float(self.rounds_per_minute)

    def n_rounds(self, window_s: float, spacing_s: float) -> int:
        """Rounds in a window of ``window_s`` seconds at spacing ``spacing_s``
        (inclusive of both window endpoints)."""
        if spacing_s <= 0:
            return 1
        return 1 + int(max(0.0, window_s) / spacing_s)

    def calls_per_60s(self, spacing_s: float) -> float:
        """Worst-case calls in a 60s window at a stable spacing."""
        if spacing_s <= 0:
            return float("inf")
        return math.ceil(60.0 / spacing_s) * self.qpr


def effective_spacing(cfg: ForwardCollectConfig, qpr: int) -> float:
    """Round spacing = max(config floor, budget-required minimum)."""
    budget = QuotesBudget(qpr, cfg.max_quotes_min)
    return max(float(cfg.interval_seconds), budget.min_spacing_s())


# -- QA --------------------------------------------------------------------


def _window_mask(series: pd.Series, start: datetime, end: datetime, slack_s: float) -> pd.Series:
    slack = timedelta(seconds=slack_s)
    return series.ge(start - slack) & series.le(end + slack)


def check_orderbook_qa(
    ob: pd.DataFrame,
    trades: pd.DataFrame,
    *,
    window_start_utc: datetime,
    window_end_utc: datetime,
    cfg: ForwardCollectConfig,
) -> dict[str, Any]:
    """Run the blocking QA gate; returns a structured report.

    Hard failures (any False -> the caller raises QA and never marks complete):
    - order/trades non-empty, prices non-NaN, timestamps inside the window,
      ask >= bid at level, monotonic depth, per-family snapshot minimum,
      trades present when ``require_trades``.
    - depth-patch consistency (10/20/50 of the same round share the first
      levels) is tolerance-based (``depth_consistency_min_fraction``); it
      accounts for the book moving between the three back-to-back calls.
    """
    checks: dict[str, Any] = {}
    ok = True

    def check(name: str, passed: bool, **extra: Any) -> None:
        nonlocal ok
        checks[name] = {"pass": bool(passed), **extra}
        ok = ok and bool(passed)

    if ob is None or ob.empty:
        check("order_rows", False, n_rows=0)
        return _qa_report(ok, checks, window_start_utc, window_end_utc, cfg)

    n_nan = int(ob["price"].isna().sum())
    check("order_rows", int(len(ob)) > 0, n_rows=int(len(ob)))
    check("no_nan_price", n_nan == 0, n_nan=n_nan)

    outside = int((~_window_mask(ob["captured_ts_utc"], window_start_utc,
                                 window_end_utc, cfg.timestamp_slack_s)).sum())
    check("timestamps_in_window", outside == 0, n_outside=outside)

    # ask >= bid at the same level and monotonic prices, per (secid, round, depth)
    crossed = 0
    non_monotonic = 0
    max_leak = 0
    for (secid, round_index, depth), group in ob.groupby(
            ["secid", "round_index", "depth"], sort=True):
        asks = group[group["side"] == "asks"].sort_values("level")
        bids = group[group["side"] == "bids"].sort_values("level")
        n = min(len(asks), len(bids))
        if n:
            crossed += int((asks["price"].to_numpy()[:n] < bids["price"].to_numpy()[:n]).sum())
        if len(asks) > 1:
            non_monotonic += int((asks["price"].to_numpy()[1:] < asks["price"].to_numpy()[:-1]).sum())
        if len(bids) > 1:
            non_monotonic += int((bids["price"].to_numpy()[1:] > bids["price"].to_numpy()[:-1]).sum())
        max_leak = max(max_leak, max(asks["level"].max(skipna=True) if len(asks) else 0,
                                     bids["level"].max(skipna=True) if len(bids) else 0))
    check("bid_ask_consistency", crossed == 0, n_violations=crossed)
    check("depth_monotonic", non_monotonic == 0, n_violations=non_monotonic)
    check("levels_valid", int(max_leak) >= 1, max_level=int(max_leak))

    # per-family snapshot minimum (distinct captured times per depth file)
    per_family = {}
    counts = ob.groupby(["secid", "depth"])["captured_ts_utc"].nunique().to_dict()
    min_ok = True
    for secid in sorted(ob["secid"].unique()):
        row = {}
        for depth in cfg.depths:
            n = int(counts.get((secid, int(depth)), 0))
            row[str(depth)] = n
            min_ok = min_ok and n >= int(cfg.min_snapshots_per_family)
        per_family[str(secid)] = row
    check("snapshots_min", min_ok, per_family=per_family,
          min_required=int(cfg.min_snapshots_per_family))

    # depth-patch consistency: the first levels of depth10/20/50 in one round
    checked = 0
    consistent = 0
    for (secid, round_index), group in ob.groupby(["secid", "round_index"], sort=True):
        depth_views = {}
        for depth, sub in group.groupby("depth"):
            asks = sub[sub["side"] == "asks"].sort_values("level")
            bids = sub[sub["side"] == "bids"].sort_values("level")
            depth_views[int(depth)] = (asks["price"].to_numpy(), bids["price"].to_numpy())
        if set(depth_views) < set(cfg.depths):
            continue  # round missed a depth -> handled by the other checks
        common = min(len(v[0]) for v in depth_views.values())
        if common == 0:
            continue
        checked += 1
        ask_ref = depth_views[min(cfg.depths)][0][:common]
        bid_ref = depth_views[min(cfg.depths)][1][:common]
        match = True
        for d in cfg.depths:
            if d == min(cfg.depths):
                continue
            if len(depth_views[d][0]) < common or len(depth_views[d][1]) < common:
                match = False
                break
            match = match and bool((depth_views[d][0][:common] == ask_ref).all())
            match = match and bool((depth_views[d][1][:common] == bid_ref).all())
        consistent += int(match)
    fraction = (consistent / checked) if checked else 1.0
    check("depth_patch_consistency",
          fraction >= float(cfg.depth_consistency_min_fraction),
          n_rounds_checked=checked, n_consistent=consistent,
          fraction=round(float(fraction), 4),
          min_fraction=float(cfg.depth_consistency_min_fraction))

    # trades
    if trades is not None and not trades.empty:
        n_trade_nan = int(trades["price"].isna().sum())
        t_outside = int((~_window_mask(trades["time_utc"], window_start_utc,
                                       window_end_utc, cfg.timestamp_slack_s)).sum())
        n_empty_families = 0
        for secid in sorted(ob["secid"].unique()):
            if secid not in set(trades["secid"].unique()):
                n_empty_families += 1
        check("trades_rows", len(trades) > 0, n_rows=int(len(trades)))
        check("trades_no_nan_price", n_trade_nan == 0, n_nan=n_trade_nan)
        check("trades_timestamps_in_window", t_outside == 0, n_outside=t_outside)
        if cfg.require_trades:
            check("trades_present_all_families", n_empty_families == 0,
                  n_empty_families=n_empty_families)
    else:
        check("trades_rows", not cfg.require_trades, n_rows=0)
        if cfg.require_trades:
            check("trades_present_all_families", False, n_empty_families=-1)
    return _qa_report(ok, checks, window_start_utc, window_end_utc, cfg)


def _qa_report(ok: bool, checks: dict[str, Any],
               window_start_utc: datetime, window_end_utc: datetime,
               cfg: ForwardCollectConfig) -> dict[str, Any]:
    return {
        "pass": ok,
        "checks": checks,
        "window_start_utc": window_start_utc.isoformat(),
        "window_end_utc": window_end_utc.isoformat(),
        "schema_version": SCHEMA_VERSION,
    }


# -- storage ---------------------------------------------------------------


def day_dir_for(out_root: Path, day: date) -> Path:
    return Path(out_root) / day.isoformat()


def is_day_complete(day_dir: Path) -> bool:
    """True when the day partition is finalized (manifest.status == complete)."""
    manifest = day_dir / "manifest.json"
    if not manifest.is_file():
        return False
    try:
        data = json.loads(manifest.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return False
    return data.get("status") == "complete"


def load_existing_day(day_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load order-book/trades frames from an existing (possibly partial) day."""
    ob_frames: list[pd.DataFrame] = []
    tr_frames: list[pd.DataFrame] = []
    if not day_dir.is_dir():
        return pd.DataFrame(columns=ORDERBOOK_COLUMNS), pd.DataFrame(columns=TRADES_COLUMNS)
    for path in sorted(day_dir.glob("*_depth*.parquet")):
        try:
            ob_frames.append(pd.read_parquet(path))
        except Exception as exc:  # noqa: BLE001 - a broken file must not hide the rest
            logger.warning("forward-collect: skip unreadable %s: %s", path.name, exc)
    for path in sorted(day_dir.glob("*_trades.parquet")):
        try:
            tr_frames.append(pd.read_parquet(path))
        except Exception as exc:  # noqa: BLE001
            logger.warning("forward-collect: skip unreadable %s: %s", path.name, exc)
    ob = pd.concat(ob_frames, ignore_index=True) if ob_frames \
        else pd.DataFrame(columns=ORDERBOOK_COLUMNS)
    tr = pd.concat(tr_frames, ignore_index=True) if tr_frames \
        else pd.DataFrame(columns=TRADES_COLUMNS)
    return ob, tr


def dedupe_orderbooks(ob: pd.DataFrame) -> pd.DataFrame:
    """Idempotency key ``(secid, depth, captured_ts_utc, side, level)`` (latest wins)
    with a deterministic row order (no duplicate from resume/backfill)."""
    if ob is None or ob.empty:
        return pd.DataFrame(columns=ORDERBOOK_COLUMNS)
    cols = [c for c in ORDERBOOK_COLUMNS if c in ob.columns]
    frame = ob[cols].copy()
    frame["captured_ts_utc"] = pd.to_datetime(frame["captured_ts_utc"], errors="coerce", utc=True)
    frame = frame.dropna(subset=["captured_ts_utc"])
    side_rank = frame["side"].map({"asks": 0, "bids": 1}).fillna(2)
    frame = frame.assign(_side_rank=side_rank)
    frame = (frame.sort_values(["secid", "captured_ts_utc", "depth", "_side_rank", "level"])
             .drop_duplicates(["secid", "captured_ts_utc", "depth", "side", "level"],
                              keep="last")
             .drop(columns=["_side_rank"]))
    return _coerce_orderbook_dtypes(frame).reset_index(drop=True)


def dedupe_trades(tr: pd.DataFrame) -> pd.DataFrame:
    """Trades idempotency key ``(secid, time_utc, direction, price, quantity)``
    (first wins; overlap between consecutive polls is dropped exactly once)."""
    if tr is None or tr.empty:
        return pd.DataFrame(columns=TRADES_COLUMNS)
    cols = [c for c in TRADES_COLUMNS if c in tr.columns]
    frame = tr[cols].copy()
    frame["time_utc"] = pd.to_datetime(frame["time_utc"], errors="coerce", utc=True)
    frame = frame.dropna(subset=["time_utc", "price"])
    frame = (frame.sort_values(["secid", "time_utc", "direction", "price", "quantity"])
             .drop_duplicates(["secid", "time_utc", "direction", "price", "quantity"],
                              keep="first"))
    return _coerce_trades_dtypes(frame).reset_index(drop=True)


def _coerce_orderbook_dtypes(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    for col in ("secid", "side"):
        if col in frame.columns:
            frame[col] = frame[col].astype("string")
    for col in ("depth", "level"):
        if col in frame.columns:
            frame[col] = frame[col].astype("int64")
    for col in ("price", "quantity"):
        if col in frame.columns:
            frame[col] = frame[col].astype("float64")
    return frame


def _coerce_trades_dtypes(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    if "secid" in frame.columns:
        frame["secid"] = frame["secid"].astype("string")
    if "direction" in frame.columns:
        frame["direction"] = frame["direction"].astype("string")
    for col in ("price", "quantity"):
        if col in frame.columns:
            frame[col] = frame[col].astype("float64")
    return frame


def _file_stem(ticker: str) -> str:
    stem = str(ticker).strip().replace("/", "_").replace("\\", "_")
    if not stem:
        raise ValueError("empty futures ticker for file naming")
    return stem


def write_orderbook_files(day_dir: Path, ob: pd.DataFrame, front: dict[str, dict[str, Any]],
                          depth: int) -> None:
    """Write one depth's per-family parquet files (deterministic row order)."""
    day_dir.mkdir(parents=True, exist_ok=True)
    for secid, frame in ob.groupby("secid", sort=False):
        stem = _file_stem(secid)
        sub = frame[frame["depth"] == int(depth)].copy()
        sub = (sub.sort_values(["captured_ts_utc", "round_index", "side", "level"])
               .reset_index(drop=True))
        sub.to_parquet(day_dir / f"{stem}_depth{int(depth)}.parquet", index=False)


def write_trades_files(day_dir: Path, trades: pd.DataFrame) -> None:
    day_dir.mkdir(parents=True, exist_ok=True)
    if trades is None or trades.empty:
        return
    for secid, frame in trades.groupby("secid", sort=False):
        stem = _file_stem(secid)
        sub = frame.sort_values(["time_utc", "direction", "price"]).reset_index(drop=True)
        sub.to_parquet(day_dir / f"{stem}_trades.parquet", index=False)


def _artifact_summary(path: Path) -> dict[str, Any]:
    frame = pd.read_parquet(path)
    ts_col = "captured_ts_utc" if "captured_ts_utc" in frame.columns else "time_utc"
    ts = pd.to_datetime(frame[ts_col], errors="coerce", utc=True).dropna()
    return {
        "sha256": sha256_file(path),
        "rows": int(len(frame)),
        "min_ts_utc": ts.min().isoformat() if len(ts) else None,
        "max_ts_utc": ts.max().isoformat() if len(ts) else None,
    }


def write_manifest(
    day_dir: Path, *, day: date, run_id: str, front: dict[str, dict[str, Any]],
    window_start_utc: datetime, window_end_utc: datetime, status: str,
    qa: dict[str, Any], clock: Callable[[], datetime], git_sha: str,
) -> Path:
    """Write the day manifest (``sort_keys`` -> deterministic content)."""
    artifacts: dict[str, dict[str, Any]] = {}
    if day_dir.is_dir():
        for path in sorted(day_dir.glob("*.parquet")):
            try:
                artifacts[str(path.relative_to(day_dir))] = _artifact_summary(path)
            except Exception as exc:  # noqa: BLE001 - a broken artifact is surfaced in QA
                logger.warning("forward-collect: artifact summary failed for %s: %s",
                               path.name, exc)
    manifest = {
        "dataset": "forward_orderbook",
        "status": status,
        "date": day.isoformat(),
        "run_id": run_id,
        "source": "tinkoff_marketdata_readonly",
        "window_msk": None,
        "window_start_utc": window_start_utc.isoformat(),
        "window_end_utc": window_end_utc.isoformat(),
        "n_front": len(front),
        "front": {k: {kk: vv for kk, vv in v.items()} for k, v in front.items()},
        "artifacts": artifacts,
        "qa": qa,
        "ingest_ts_utc": clock().astimezone(timezone.utc).isoformat(),
        "git_sha": git_sha,
        "schema_version": SCHEMA_VERSION,
    }
    day_dir.mkdir(parents=True, exist_ok=True)
    target = day_dir / "manifest.json"
    target.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True, default=str)
        + "\n", encoding="utf-8",
    )
    return target


def prune_old_days(out_root: Path, *, retention_days: int, today: date,
                   dry_run: bool = False) -> list[Path]:
    """Remove day partitions older than ``retention_days`` (ADR-0022 retention
    180 days). Returns the removed paths. No-op on fresh roots."""
    removed: list[Path] = []
    out_root = Path(out_root)
    if not out_root.is_dir():
        return removed
    for child in sorted(out_root.iterdir()):
        if not child.is_dir():
            continue
        try:
            d = date.fromisoformat(child.name)
        except ValueError:
            continue
        if (today - d).days > retention_days:
            logger.info("forward-collect: pruning %s (age %d d > retention %d d)",
                        child.name, (today - d).days, retention_days)
            if not dry_run:
                # remove nested files/dirs bottom-up so even a partition that
                # grew subdirectories is fully removed
                for sub in sorted(child.rglob("*"), reverse=True):
                    try:
                        if sub.is_dir():
                            sub.rmdir()
                        else:
                            sub.unlink()
                    except OSError:
                        pass
                try:
                    child.rmdir()
                except OSError:
                    pass
            removed.append(child)
    return removed


# -- trading-calendar check -------------------------------------------------


def is_weekend(d: date) -> bool:
    return d.weekday() >= 5


@dataclass(frozen=True)
class TradingCalendar:
    """Local MOEX FORTS trading calendar derived from a daily lake (ADR-0024).

    ``dates`` is the union of every daily bar's ``TRADEDATE`` across the lake
    parquets; ``coverage_start/end`` bound that union. A day *inside* the
    covered range is decided definitively (in the set -> traded, otherwise
    not). A day *outside* the range is genuinely unknown and raises (fail-fast,
    RULES: uncertainty -> stop, never silently skip a potential trading day).
    """

    dates: frozenset[date]
    coverage_start: date
    coverage_end: date

    def covers(self, day: date) -> bool:
        return self.coverage_start <= day <= self.coverage_end

    def is_trading_day(self, day: date) -> bool:
        """Definitive Traded/not for a covered day; fail-fast outside coverage."""
        if not self.covers(day):
            raise DataError(
                f"trading-calendar: {day.isoformat()} outside local-lake coverage "
                f"[{self.coverage_start.isoformat()}, {self.coverage_end.isoformat()}] "
                "(fail-fast; refusing to guess)"
            )
        return day in self.dates


def _discover_daily_root(root: Path) -> Path:
    """Resolve the parquet root to scan.

    Ingest layout (``data/raw/moex_iss_v3/<RUN-...>/daily/<SECID>_parts/``)
    nests runs under the lake root; the *newest* RUN (lexicographic ==
    chronological run-id) and its ``daily/`` subtree win so the freshest
    history is used. A bare parquet root is returned unchanged.
    """
    run_dirs = sorted(
        p for p in root.glob("RUN-*")
        if p.is_dir() and (p / "daily").is_dir()
    )
    if run_dirs:
        return run_dirs[-1] / "daily"
    return root


def _coerce_trade_date(value: Any) -> date | None:
    ts = pd.to_datetime(value, errors="coerce")
    if pd.isna(ts):
        return None
    if hasattr(ts, "normalize"):
        ts = ts.normalize()
    if hasattr(ts, "to_pydatetime"):
        ts = ts.to_pydatetime()
    return date(ts.year, ts.month, ts.day)


def build_local_calendar(daily_root: Path | str | None) -> TradingCalendar:
    """Build :class:`TradingCalendar` = union of TRADEDATE over the daily lake.

    Deterministic: sorted file scan, sorted date set. Scope is restricted to
    the newest ``RUN-*/daily`` subtree when the root follows the ingest layout
    (``_discover_daily_root``). Only the ``TRADEDATE`` column is read, so the
    scan is cheap. Fails fast (:class:`DataError`) when there is no lake, no
    parquet underneath, or no parseable trading date at all — an empty
    calendar must never be reported as "the schedule".
    """
    root = _discover_daily_root(Path(daily_root) if daily_root else PROJECT_ROOT)
    files = sorted(root.rglob("*.parquet"))
    if not files:
        raise DataError(
            f"trading-calendar: no daily parquet files under {root} "
            "(local-lake fallback unavailable)"
        )
    dates: set[date] = set()
    for path in files:
        try:
            frame = pd.read_parquet(path, columns=["TRADEDATE"])
        except Exception as exc:  # noqa: BLE001 - one bad file must not kill the union
            logger.warning("trading-calendar: skipping unreadable %s (%s)", path, exc)
            continue
        if frame is None or "TRADEDATE" not in frame.columns:
            continue
        for value in frame["TRADEDATE"].dropna().unique():
            parsed = _coerce_trade_date(value)
            if parsed is not None:
                dates.add(parsed)
    if not dates:
        raise DataError(
            f"trading-calendar: no TRADEDATE values found under {root} "
            "(local-lake fallback unavailable)"
        )
    return TradingCalendar(
        dates=frozenset(dates),
        coverage_start=min(dates),
        coverage_end=max(dates),
    )


def parse_iss_trading_calendar(payload: dict[str, Any], d: date) -> bool | None:
    """Parse the ``dates`` block of ``iss/calendars/trading`` for ``d``.

    Returns True/False for a traded/non-traded day, or None when the payload
    has no row for that date (unknown -> caller must fail fast, never assume).
    """
    block = (payload or {}).get("dates")
    if not isinstance(block, dict):
        return None
    columns = block.get("columns") or []
    rows = block.get("data") or []
    if "trade_date" not in columns or "is_traded" not in columns:
        return None
    i_date = columns.index("trade_date")
    i_traded = columns.index("is_traded")
    iso = d.isoformat()
    for row in rows:
        if isinstance(row, (list, tuple)) and len(row) > max(i_date, i_traded):
            if row[i_date] == iso:
                value = row[i_traded]
                if value is None:
                    return None
                try:
                    return int(value) == 1
                except (TypeError, ValueError):
                    return None
    return None


def fetch_iss_trading_calendar(
    day: date, *, base_url: str = "https://iss.moex.com/iss/",
    allow_http: bool = False, retry: dict[str, Any] | None = None,
    timeout: float = DEFAULT_TIMEOUT_S,
) -> dict[str, Any]:
    """GET ``iss/calendars/trading.json?date=<day>`` with the project CA bundle.

    Mirrors ``moex_iss`` error handling: 429/5xx + network failures are
    retryable :class:`TransientError`; other HTTP errors are
    :class:`PermanentError`. Never logs the URL query or credentials (none).
    """
    base = str(base_url).rstrip("/") + "/"
    scheme = urllib.parse.urlparse(base).scheme
    if scheme != "https" and not allow_http:
        raise PermanentError(
            f"ISS trading-calendar base_url {scheme}:// requires HTTPS (or "
            "allow_http=True for public reads)"
        )
    query = urllib.parse.urlencode({"date": day.isoformat(), "iss.meta": "off"})
    url = base + "calendars/trading.json?" + query
    ssl_ctx = make_ssl_context()

    def run() -> dict[str, Any]:
        req = urllib.request.Request(url, headers={"User-Agent": "nn_robot-forward/0.1"})
        try:
            resp = urllib.request.urlopen(req, context=ssl_ctx, timeout=timeout)
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 500, 502, 503, 504):
                raise TransientError(f"ISS trading-calendar GET HTTP {exc.code}") from exc
            raise PermanentError(f"ISS trading-calendar GET HTTP {exc.code}") from exc
        except TRANSIENT_READ_ERRORS as exc:
            raise TransientError(
                "ISS trading-calendar GET: transport failure (retryable)"
            ) from exc
        try:
            body = resp.read()
            return json.loads(body.decode("utf-8"))
        except Exception as exc:  # noqa: BLE001 - wrapped as transient per convention
            raise TransientError(
                "ISS trading-calendar GET: malformed JSON in response body (retryable)"
            ) from exc
        finally:
            if hasattr(resp, "close"):
                resp.close()

    return retry_call(run, **({} if retry is None else dict(retry)))


def make_trading_day_checker(
    *, base_url: str = "https://iss.moex.com/iss/", allow_http: bool = False,
    retry: dict[str, Any] | None = None,
    fallback_calendar: TradingCalendar | None = None,
    fallback_lake_root: Path | str | None = None,
) -> Callable[[date], bool]:
    """Default trading-day checker: weekend fast-path then MOEX trading calendar.

    Order of authority (ADR-0024):
      1. weekend -> not a trading day;
      2. MOEX ISS ``calendars/trading`` (with ``retry``) — a definitive row
         (traded or not) wins;
      3. only if ISS is unavailable (transport/HTTP failure after retries) or
         holds no row for the day, fall back to a local lake calendar
         (``fallback_calendar`` or lazily built from ``fallback_lake_root``).
         The local calendar decides definitively inside its coverage range;
    a day that neither ISS nor the local lake can decide raises (fail-fast,
    RULES: uncertainty -> stop) rather than silently skipping a real trading
    day. An unavailable local fallback likewise raises.
    """
    _calendar = fallback_calendar
    _lake_root = Path(fallback_lake_root) if fallback_lake_root is not None else None
    _state = {"built": False}

    def _local(day: date) -> bool:
        if not _state["built"]:
            if _calendar is not None:
                _state["cal"] = _calendar
            elif _lake_root is not None:
                _state["cal"] = build_local_calendar(_lake_root)
            else:
                raise DataError(
                    f"trading-calendar: no is_traded record for {day.isoformat()} "
                    "(fail-fast; refusing to guess)"
                )
            _state["built"] = True
        return _state["cal"].is_trading_day(day)

    def check(day: date) -> bool:
        if is_weekend(day):
            return False
        traded: bool | None = None
        try:
            payload = fetch_iss_trading_calendar(
                day, base_url=base_url, allow_http=allow_http, retry=retry,
            )
            traded = parse_iss_trading_calendar(payload, day)
        except DataError:
            traded = None
        if traded is not None:
            return traded
        logger.warning(
            "trading-calendar: ISS unavailable/unknown for %s -> local-lake "
            "fallback (ADR-0024)", day.isoformat(),
        )
        return _local(day)

    return check


# -- collector --------------------------------------------------------------


class MarketDataClient(Protocol):
    """Read-only market-data surface the collector needs (all injectable)."""

    def get_instruments_futures(self) -> pd.DataFrame: ...

    def get_orderbook_md(self, figi: str, depth: int) -> dict[str, Any]: ...

    def get_last_trades(self, figi: str, from_utc: datetime, to_utc: datetime,
                        limit: int = 1000) -> pd.DataFrame: ...


class ForwardCollector:
    """One-day forward order-book/tape collection run (ADR-0022)."""

    def __init__(
        self,
        cfg: ForwardCollectConfig,
        client: MarketDataClient,
        *,
        families: list[Family] | None = None,
        check_trading_day: Callable[[date], bool] | None = None,
        clock: Callable[[], datetime] | None = None,
        rng: random.Random | None = None,
        out_root: Path | str | None = None,
        qa_reports_dir: Path | str | None = None,
        fallback_lake_root: Path | str | None = None,
    ) -> None:
        if not cfg.depths:
            raise ValueError("at least one order-book depth is required")
        self.cfg = cfg
        self.client = client
        all_families = families or load_families()
        self.families = (
            [f for f in all_families if f.asset in set(cfg.families)]
            if cfg.families else all_families
        )
        if not self.families:
            raise ValueError("family list is empty (config families do not match universe)")
        self.check_trading_day = check_trading_day or make_trading_day_checker(
            fallback_lake_root=fallback_lake_root,
        )
        self.clock = clock or (lambda: datetime.now(timezone.utc))
        self._rng = rng or random.Random()
        self.out_root = Path(out_root) if out_root is not None else \
            PROJECT_ROOT / "data" / "raw" / "forward"
        self.qa_reports_dir = Path(qa_reports_dir) if qa_reports_dir is not None \
            else PROJECT_ROOT / "reports"

    @property
    def qpr(self) -> int:
        """Calls per round: each family x (depths + one last-trades poll)."""
        return len(self.families) * (len(self.cfg.depths) + 1)

    def spacing(self) -> float:
        return effective_spacing(self.cfg, self.qpr)

    def plan(self, day: date) -> dict[str, Any]:
        """Compute the collection plan (no network, no writes)."""
        start_utc, end_utc = window_to_utc(day, self.cfg.window_start_msk,
                                           self.cfg.window_end_msk)
        spacing = self.spacing()
        budget = QuotesBudget(self.qpr, self.cfg.max_quotes_min)
        window_s = (end_utc - start_utc).total_seconds()
        rounds = budget.n_rounds(window_s, spacing)
        return {
            "date": day.isoformat(),
            "window_start_msk": self.cfg.window_start_msk,
            "window_end_msk": self.cfg.window_end_msk,
            "window_start_utc": start_utc.isoformat(),
            "window_end_utc": end_utc.isoformat(),
            "n_families": len(self.families),
            "families": [f.asset for f in self.families],
            "depths": list(self.cfg.depths),
            "qpr": self.qpr,
            "spacing_s": float(spacing),
            "rounds": int(rounds),
            "max_quotes_min": self.cfg.max_quotes_min,
            "calls_per_60s": float(budget.calls_per_60s(spacing)),
            "retention_days": self.cfg.retention_days,
        }

    def run(self, day: date, *, dry_run: bool = False, simulate: bool = False,
            run_id: str | None = None) -> dict[str, Any]:
        """Run (or dry-run) one day's collection. ``simulate`` disables sleeping
        between rounds (tests / replay). Returns a status report dict."""
        report: dict[str, Any] = {"date": day.isoformat(), "status": "ok"}
        day_dir = day_dir_for(self.out_root, day)
        if not dry_run:
            # Dry-run never touches the network: no trading-calendar check.
            trading = self.check_trading_day(day)
            if not trading:
                report.update(status="skipped", reason="non-trading-day",
                              trading_day=False)
                logger.info("forward-collect %s: non-trading day, skipped", day)
                return report
            if is_day_complete(day_dir):
                report.update(status="skipped", reason="already-complete")
                logger.info("forward-collect %s: day partition complete, skipped", day)
                return report
        else:
            if is_day_complete(day_dir):
                report.update(status="skipped", reason="already-complete")
                return report

        plan = self.plan(day)
        report["plan"] = plan
        if dry_run:
            report.update(status="dry-run", written=False)
            logger.info("forward-collect %s: dry-run plan %s", day,
                        json.dumps(plan, default=str))
            return report

        start_utc = datetime.fromisoformat(plan["window_start_utc"])
        end_utc = datetime.fromisoformat(plan["window_end_utc"])
        spacing = float(plan["spacing_s"])
        resolved_run_id = run_id or f"RUN-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}"

        futures_df = self.client.get_instruments_futures()
        front = resolve_front(futures_df, self.families, as_of=day)
        report["front"] = {
            k: {kk: vv for kk, vv in v.items()} for k, v in front.items()
        }

        # per-round cap (safety against a config mistake blowing through the
        # quotes budget): spacing already guarantees it, but assert anyway.
        budget = QuotesBudget(self.qpr, self.cfg.max_quotes_min)
        if budget.calls_per_60s(spacing) > self.cfg.max_quotes_min * 1.01:
            raise DataError(
                f"forward-collect {day}: schedule exceeds quotes budget "
                f"({budget.calls_per_60s(spacing):.1f}/60s > "
                f"{self.cfg.max_quotes_min}/min); fix interval/max_quotes_min"
            )

        ob_frames: list[pd.DataFrame] = []
        tr_frames: list[pd.DataFrame] = []
        prev_poll = start_utc
        n_round = budget.n_rounds((end_utc - start_utc).total_seconds(), spacing)
        for round_index in range(n_round):
            scheduled = start_utc + timedelta(seconds=round_index * spacing)
            jitter_s = self._rng.uniform(0.0, float(self.cfg.jitter_seconds))
            scheduled = scheduled + timedelta(seconds=jitter_s)
            if scheduled > end_utc:
                break
            if not simulate and not dry_run:
                self._sleep_until(scheduled)
            poll_from = prev_poll
            for fam in self.families:
                meta = front[fam.asset]
                # order-book snapshots at the three depths
                for depth in self.cfg.depths:
                    payload = self.client.get_orderbook_md(meta["figi"], int(depth))
                    ob_frames.append(pd.DataFrame(
                        orderbook_snapshot(
                            meta["secid"], int(depth), payload or {},
                            round_index=round_index, captured_ts_utc=scheduled,
                        ),
                        columns=ORDERBOOK_COLUMNS,
                    ))
                # tape since the previous poll (overlaps deduplicated at the end)
                tape = self.client.get_last_trades(
                    meta["figi"], poll_from, scheduled, limit=self.cfg.trades_limit,
                )
                tr_frames.append(trades_frame(meta["secid"], tape))
            prev_poll = scheduled
            self._write_partial(day_dir, ob_frames, tr_frames, front)
            logger.info("forward-collect %s: round %d/%d done", day,
                        round_index + 1, n_round)

        ob = pd.concat(ob_frames, ignore_index=True) if ob_frames \
            else pd.DataFrame(columns=ORDERBOOK_COLUMNS)
        tr = pd.concat(tr_frames, ignore_index=True) if tr_frames \
            else pd.DataFrame(columns=TRADES_COLUMNS)
        # resume: merge any existing (partial) partition and dedupe
        old_ob, old_tr = load_existing_day(day_dir)
        ob = dedupe_orderbooks(pd.concat([old_ob, ob], ignore_index=True))
        tr = dedupe_trades(pd.concat([old_tr, tr], ignore_index=True))

        qa = check_orderbook_qa(ob, tr, window_start_utc=start_utc,
                                window_end_utc=end_utc, cfg=self.cfg)
        self._write_qa_report(day, qa)
        if not qa["pass"]:
            raise QAFailure(
                f"forward-collect {day}: QA gate failed - {json.dumps(qa, default=str)}"
            )

        # write final partitions per family/depth + trades
        for depth in self.cfg.depths:
            write_orderbook_files(day_dir, ob, front, int(depth))
        write_trades_files(day_dir, tr)
        write_manifest(day_dir, day=day, run_id=resolved_run_id, front=front,
                       window_start_utc=start_utc, window_end_utc=end_utc,
                       status="complete", qa=qa, clock=self.clock,
                       git_sha=repo_git_sha())
        report.update(status="ok", written=True, qa=qa,
                      n_order_rows=int(len(ob)), n_trade_rows=int(len(tr)))
        logger.info("forward-collect %s: complete (%d order rows, %d trades)",
                    day, len(ob), len(tr))
        return report

    def _write_qa_report(self, day: date, qa: dict[str, Any]) -> Path:
        """Persist the QA report to ``reports/orderbook-qa-<date>.json``.

        Written for both PASS and FAIL (a failed gate must leave an audit file).
        The manifest embeds the same ``qa`` block; this file is the standalone
        report required by the collection spec (ADR-0022 §4).
        """
        target = self.qa_reports_dir / f"orderbook-qa-{day.isoformat()}.json"
        self.qa_reports_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "date": day.isoformat(),
            "status": "ok" if qa.get("pass") else "qa_failed",
            "qa": qa,
            "dataset": "forward_orderbook",
            "schema_version": SCHEMA_VERSION,
            "ingest_ts_utc": self.clock().astimezone(timezone.utc).isoformat(),
        }
        target.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True,
                       default=str) + "\n", encoding="utf-8",
        )
        return target

    def _sleep_until(self, target: datetime) -> None:
        now = self.clock()
        if now.tzinfo is None:
            now = now.replace(tzinfo=timezone.utc)
        delta = (target - now).total_seconds()
        if delta > 0:
            time.sleep(delta)

    def _write_partial(self, day_dir: Path, ob_frames: list[pd.DataFrame],
                       tr_frames: list[pd.DataFrame],
                       front: dict[str, dict[str, Any]]) -> None:
        """Crash-safety checkpoint: persist everything collected so far."""
        ob = pd.concat(ob_frames, ignore_index=True) if ob_frames \
            else pd.DataFrame(columns=ORDERBOOK_COLUMNS)
        tr = pd.concat(tr_frames, ignore_index=True) if tr_frames \
            else pd.DataFrame(columns=TRADES_COLUMNS)
        for depth in self.cfg.depths:
            write_orderbook_files(day_dir, ob, front, int(depth))
        write_trades_files(day_dir, tr)
        # informational partial manifest (never 'complete'; content is a
        # checkpoint, reproduced deterministically on resume)
        start_utc, end_utc = window_to_utc(
            date.fromisoformat(str(day_dir.name)), self.cfg.window_start_msk,
            self.cfg.window_end_msk,
        )
        write_manifest(day_dir, day=date.fromisoformat(str(day_dir.name)),
                       run_id="partial", front=front,
                       window_start_utc=start_utc, window_end_utc=end_utc,
                       status="partial", qa={}, clock=self.clock,
                       git_sha=repo_git_sha())

    def prune(self, *, today: date | None = None, dry_run: bool = False) -> list[Path]:
        return prune_old_days(self.out_root, retention_days=self.cfg.retention_days,
                              today=today or self.clock().date(), dry_run=dry_run)


__all__ = [
    "MSK_TZ", "SCHEMA_VERSION", "ORDERBOOK_COLUMNS", "TRADES_COLUMNS",
    "ForwardCollectConfig", "Family", "load_families",
    "msk_to_utc", "window_to_utc",
    "price_from_quotation", "orderbook_snapshot", "trades_frame",
    "resolve_front", "FrontResolutionError", "QuotesBudget", "effective_spacing",
    "check_orderbook_qa", "QAFailure", "is_day_complete", "dedupe_orderbooks",
    "dedupe_trades", "prune_old_days", "make_trading_day_checker",
    "parse_iss_trading_calendar", "ForwardCollector",
    "TradingCalendar", "build_local_calendar", "is_weekend",
]
