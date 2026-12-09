"""PIT-safe dividend store for the F1 zoo (T-Invest ``GetDividends``).

Components #10 (``div_yield``) and #11 (``ex_date``) of the ΣIR²-ledger zoo
consume only dividend events with ``declared_date <= D``: a dividend becomes
public at its declaration, so ``last_buy``/``record``/``payment`` dates are all
known no later than the declaration date. This module fetches and stores those
events in one flat table with PIT-safe columns; the F1 signal builder applies
the actual ``declared_date <= D`` filter when it reads the store through
:func:`load_dividends`.

Source: T-Invest `InstrumentsService/GetDividends` (read-only token from env).
Unmapped panel securities simply keep NaN (no-info for the judge's
cross-sectional ranking) - expected when a panel name has no MOEX equity
listing. CPU-only by design (network + light pandas).
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from nn_robot.data.transport import (
    PROJECT_ROOT,
    TransientError,
    repo_git_sha,
    sha256_file,
)
from nn_robot.data.tinkoff_rest import TinkoffRestClient

#: Fixed ingest window (per spec T-F1A).
WINDOW_FROM = "2019-01-01T00:00:00Z"
WINDOW_TO = "2026-12-31T00:00:00Z"

#: Minimum number of names with >=3 events over the window for gate coverage.
GATE_COVERAGE_MIN_NAMES_GE3 = 200

#: Output column order of the dividends store (spec-fixed).
OUT_COLUMNS = [
    "secid", "figi", "dividend_net", "dividend_gross", "currency",
    "declared_date", "last_buy_date", "record_date", "payment_date",
    "regularity", "dividend_type", "created_at",
]

#: Columns a dividend signal builder needs (tolerant reader contract).
REQUIRED_COLUMNS = {"secid", "dividend_net", "declared_date", "last_buy_date"}

_DATE_FIELDS = {
    "declared_date": "declaredDate",
    "last_buy_date": "lastBuyDate",
    "record_date": "recordDate",
    "payment_date": "paymentDate",
}


def parse_quotation(q: dict[str, Any] | None) -> float:
    """Convert a T-Invest ``Quotation`` (units + nano) to float.

    ``None`` (or an unparsable dict) maps to NaN. ``units`` may arrive as a
    string ("1") or int; ``nano`` is put-cit integer 0..1e9.
    """
    if q is None:
        return float("nan")
    try:
        units = int(q.get("units", 0))
        nano = int(q.get("nano", 0))
    except (AttributeError, TypeError, ValueError):
        return float("nan")
    return float(units) + float(nano) / 1e9


def _naive_utc(value: Any) -> Any:
    """T-Invest ISO timestamp (usually ``...Z``) -> tz-naive ``datetime64[ns]``."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return pd.NaT
    try:
        arr = pd.to_datetime([value], utc=True).tz_convert(None).astype("datetime64[ns]")
        return arr[0]
    except (TypeError, ValueError):  # pragma: no cover - defensive
        return pd.NaT


def load_shares_moex(client: TinkoffRestClient | None = None) -> pd.DataFrame:
    """T-Invest MOEX equity shares (ticker/figi/classCode/lot/currency).

    Keeps only ``classCode`` in {"TQBR", "SMAL"}; SPBXM/* usd listings are
    dropped. Duplicate tickers keep the first TQBR, otherwise the first SMAL
    (probe: DIOD/ROST/T appear as TQBR+SPBXM doublets, TQBR is preferred).
    """
    client = client or TinkoffRestClient()
    resp = client._request(
        "POST", "InstrumentsService/Shares",
        body={"instrumentStatus": "INSTRUMENT_STATUS_BASE"},
    )
    items = list((resp or {}).get("instruments", []))
    cols = ["ticker", "figi", "classCode", "lot", "currency"]
    frame = pd.DataFrame(items)
    if frame.empty:
        return pd.DataFrame(columns=cols)
    frame = frame[frame["classCode"].isin({"TQBR", "SMAL"})].copy()
    frame = frame.dropna(subset=["ticker", "figi"])
    frame["_cc_priority"] = frame["classCode"].map({"TQBR": 0, "SMAL": 1}).fillna(2)
    frame = frame.sort_values("_cc_priority").drop_duplicates("ticker", keep="first")
    for col in cols:
        if col not in frame.columns:
            frame[col] = None
    return frame[cols].reset_index(drop=True)


def fetch_dividends(
    client: TinkoffRestClient,
    figi: str,
    from_ts: str = WINDOW_FROM,
    to_ts: str = WINDOW_TO,
) -> list[dict[str, Any]]:
    """Raw dividend events for one figi over [from_ts, to_ts]."""
    resp = client._request(
        "POST", "InstrumentsService/GetDividends",
        body={"figi": str(figi), "from": str(from_ts), "to": str(to_ts)},
    )
    return list((resp or {}).get("dividends", []))


def events_to_df(
    events: list[dict[str, Any]], secid: str, figi: str
) -> pd.DataFrame:
    """Normalize raw events to one store row per event (OUT_COLUMNS order)."""
    rows: list[dict[str, Any]] = []
    for ev in events or []:
        net = ev.get("dividendNet")
        gross = ev.get("dividendGross")
        currency = ""
        if isinstance(net, dict) and net.get("currency"):
            currency = str(net["currency"])
        elif isinstance(gross, dict) and gross.get("currency"):
            currency = str(gross["currency"])
        row: dict[str, Any] = {
            "secid": str(secid),
            "figi": str(figi),
            "dividend_net": parse_quotation(net),
            "dividend_gross": parse_quotation(gross),
            "currency": currency,
            "regularity": ev.get("regularity") or "",
            "dividend_type": ev.get("dividendType") or "",
            "created_at": _naive_utc(ev.get("createdAt")),
        }
        for out_name, raw_name in _DATE_FIELDS.items():
            row[out_name] = _naive_utc(ev.get(raw_name))
        rows.append(row)
    if not rows:
        return pd.DataFrame(columns=OUT_COLUMNS)
    df = pd.DataFrame(rows, columns=OUT_COLUMNS)
    # normalise every date column to tz-naive datetime64[ns] (spec-fixed); on
    # pandas>=3 to_datetime yields [us] unless forced.
    for col in ("declared_date", "last_buy_date", "record_date", "payment_date",
                "created_at"):
        df[col] = df[col].astype("datetime64[ns]")
    return df


def _coerce_matched(
    matched: dict[str, str] | pd.DataFrame,
) -> pd.DataFrame:
    """Normalize the ``matched`` input to a secid/figi/classCode frame."""
    if isinstance(matched, pd.DataFrame):
        frame = matched.reset_index(drop=True)
        secid_col = "ticker" if "ticker" in frame.columns else "secid"
        cc = (
            frame["classCode"] if "classCode" in frame.columns
            else pd.Series([""] * len(frame), index=frame.index)
        )
        return pd.DataFrame({
            "secid": frame[secid_col].astype(str).values,
            "figi": frame["figi"].astype(str).values,
            "classCode": cc.fillna("").astype(str).values,
        })
    rows = [
        {"secid": str(k), "figi": str(v), "classCode": ""}
        for k, v in (matched or {}).items()
    ]
    return pd.DataFrame(rows, columns=["secid", "figi", "classCode"])


def _default_store_root() -> Path:
    return PROJECT_ROOT / "data" / "raw" / "dividends"


def ingest_dividends(
    out_root: Path,
    matched: dict[str, str] | pd.DataFrame,
    *,
    client: TinkoffRestClient | None = None,
    fetcher: Callable[[str], list[dict[str, Any]]] | None = None,
    n_panel_secids: int | None = None,
    from_ts: str = WINDOW_FROM,
    to_ts: str = WINDOW_TO,
    throttle_s: float = 0.25,
    retry_delay_s: float = 5.0,
) -> dict[str, Any]:
    """Fetches dividends for matched secids and writes one RUN-* store.

    ``fetcher(figi) -> list[dict]`` injects the fetch (tests use a mock so no
    network is hit); when ``None`` a real ``TinkoffRestClient`` is required and
    ``fetch_dividends`` is used. A transient error is retried once after 5s;
    a second transient failure aborts (fail fast - a silently truncated store
    would bias coverage). Idempotency: a new RUN-* directory is created per
    call; an existing RUN-* is never overwritten.
    """
    out_root = Path(out_root)
    matched_df = _coerce_matched(matched)
    if not len(matched_df):
        raise ValueError("matched is empty: no secid->figi mappings")

    if fetcher is None:
        if client is None:
            raise ValueError("ingest_dividends needs client= when fetcher= is None")
        fetcher = lambda figi: fetch_dividends(client, figi, from_ts, to_ts)  # noqa: E731

    n_panel = int(n_panel_secids) if n_panel_secids is not None else len(matched_df)

    git_sha = repo_git_sha()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    run_dir = out_root / f"RUN-{stamp}-{git_sha}"
    if run_dir.exists():
        raise FileExistsError(f"refusing to overwrite existing RUN store: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=False)

    frames: list[pd.DataFrame] = []
    fetch_errors = 0
    for secid, figi in zip(matched_df["secid"], matched_df["figi"]):
        try:
            events = fetcher(str(figi))
        except TransientError:
            time.sleep(retry_delay_s)
            try:
                events = fetcher(str(figi))
                fetch_errors += 1  # succeeded on retry
            except TransientError as exc:
                raise TransientError(
                    f"dividend fetch failed after retry for {secid} ({figi})"
                ) from exc
        frame = events_to_df(events, secid=secid, figi=figi)
        if len(frame):
            frames.append(frame)
        if throttle_s > 0:
            time.sleep(throttle_s)

    store = (
        pd.concat(frames, ignore_index=True) if frames
        else pd.DataFrame(columns=OUT_COLUMNS)
    )
    # preserve PIT-safe dtypes on empty/partially-empty stores
    store = store.astype({
        "secid": "str", "figi": "str",
        "dividend_net": "float64", "dividend_gross": "float64",
        "currency": "str", "regularity": "str", "dividend_type": "str",
    })
    for col in ("declared_date", "last_buy_date", "record_date", "payment_date",
                "created_at"):
        store[col] = store[col].astype("datetime64[ns]")

    parquet_path = run_dir / "dividends.parquet"
    store.to_parquet(parquet_path, index=False)

    per_secid = store.groupby("secid").size()
    n_with_ge1 = int((per_secid >= 1).sum())
    n_with_ge3 = int((per_secid >= 3).sum())
    gate_ok = bool(n_with_ge3 >= GATE_COVERAGE_MIN_NAMES_GE3)

    class_hist: dict[str, int] = {}
    for code, cnt in matched_df["classCode"].value_counts().items():
        class_hist[str(code) if str(code) else "unknown"] = int(cnt)

    coverage = {
        "n_panel_secids": n_panel,
        "n_matched": int(len(matched_df)),
        "n_with_ge1_event": n_with_ge1,
        "n_with_ge3_events": n_with_ge3,
        "gate_coverage_ok": gate_ok,
        "gate_min_names_ge3": GATE_COVERAGE_MIN_NAMES_GE3,
        "per_class_code_hist": class_hist,
    }

    run_json = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "git_sha": git_sha,
        "n_matched": int(len(matched_df)),
        "n_with_divs": n_with_ge1,
        "n_with_ge3_events": n_with_ge3,
        "source": "T-Invest GetDividends",
        "window": f"{from_ts}..{to_ts}",
        "fetch_retry_ok": fetch_errors,
    }

    digest = sha256_file(parquet_path)
    manifest = {
        "dividends_parquet_sha256": digest,
        "rows": int(len(store)),
        "columns": list(store.columns),
    }

    (run_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (run_dir / "run.json").write_text(
        json.dumps(run_json, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (run_dir / "coverage.json").write_text(
        json.dumps(coverage, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    summary = {
        "store_root": str(run_dir),
        "run_id": run_dir.name,
        "dividends_parquet": parquet_path.name,
        "sha256": digest,
        "rows": int(len(store)),
        "n_matched": int(len(matched_df)),
        "n_with_divs": n_with_ge1,
        "n_with_ge3_events": n_with_ge3,
        "gate_coverage_ok": gate_ok,
        "per_class_code_hist": class_hist,
    }
    return summary


def _newest_store_path(root: Path) -> Path | None:
    """Newest ``RUN-*/dividends.parquet`` under ``root`` (by name); None if none."""
    runs = sorted(root.glob("RUN-*/dividends.parquet"))
    if not runs:
        files = sorted(root.rglob("*.parquet"))
        runs = [p for p in files if p.parent.name != root.name] or files
    if not runs:
        return None
    return runs[-1]


def load_dividends(
    source: Any = "latest",
    root: str | Path | None = None,
) -> pd.DataFrame | None:
    """Load the dividend store; ``None`` when unavailable (never raises).

    ``source="latest"`` (default) picks the newest ``RUN-*/dividends.parquet``
    under ``root`` (default ``data/raw/dividends``); ``source`` may also be an
    explicit parquet/RUN path. Returns a DataFrame with ``REQUIRED_COLUMNS``
    normalised (secid str, dividend_net float, declared_date/last_buy_date
    tz-naive ``datetime64[ns]``) and rows with NaN in those three kept only if
    the store really carries them; a missing/malformed store returns ``None``
    so the F1 dividend signals degrade to all-NaN instead of failing.
    """
    root_path = Path(root) if root is not None else _default_store_root()
    path: Path | None = None
    if isinstance(source, (str, Path)) and str(source).lower() == "latest":
        path = _newest_store_path(root_path)
    elif source is not None:
        p = Path(str(source))
        if p.is_dir():
            p = p / "dividends.parquet"
        if p.exists():
            path = p
    if path is None:
        return None
    try:
        df = pd.read_parquet(path)
    except Exception:  # noqa: BLE001 - tolerant loader by contract
        return None
    if not REQUIRED_COLUMNS.issubset(df.columns):
        return None
    out = df.copy()
    out["secid"] = out["secid"].astype(str)
    out["dividend_net"] = out["dividend_net"].astype(float)
    for col in ("declared_date", "last_buy_date"):
        out[col] = pd.to_datetime(out[col], errors="coerce").astype("datetime64[ns]")
    out = out.dropna(subset=["declared_date", "last_buy_date", "dividend_net"])
    out = out.reset_index(drop=True)
    out.attrs["source_path"] = str(path)
    return out


__all__ = [
    "parse_quotation", "load_shares_moex", "fetch_dividends", "events_to_df",
    "ingest_dividends", "load_dividends",
    "OUT_COLUMNS", "WINDOW_FROM", "WINDOW_TO",
    "GATE_COVERAGE_MIN_NAMES_GE3", "REQUIRED_COLUMNS",
]
