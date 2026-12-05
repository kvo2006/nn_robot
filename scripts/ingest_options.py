"""CLI: FORTS options history lake ingest (PLAN-20261204 step 2, ADR-0023).

Usage (project root, via scripts/run.ps1):

    .\\scripts\\run.ps1 scripts\\ingest_options.py --config configs/options_ingest.yaml \\
        --front data/reference/front_v2/RUN-20261201-062645-b199927/front_calendar.parquet \\
        [--assets Si,RTS] [--start 2019-01-01] [--end 2026-10-08] \\
        [--run-id RUN-...] [--dry-run] [--limit-days N] [--rate-per-min 1200]

Fetches ``/iss/history/engines/futures/markets/options/securities.json`` per
(asset, trading day) -- ISS ignores ``from``/``till`` for this endpoint
(verified 2026-12-04), so each day is one paginated fetch (limit=100, ``start``
until a short page / ``history.cursor.TOTAL``). Written to
``data/raw/options_history/<run_id>/<ASSETCODE>/``.

Resume: a day is done iff its ``days/<YYYY-MM-DD>.parquet`` exists (0-row
frames are written too, so empty days are recorded). After each run every
covered year is re-consolidated deterministically; the yearly parquet +
manifest + run.json are regenerated (bytes are deterministic given the same
day chunks). Idempotent: re-running skips completed days.

Pure helpers live in ``src/nn_robot/data/options_ingest.py``; network/I/O here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
import urllib.parse
import urllib.request
from datetime import date, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from nn_robot.data.ingest import make_run_id
from nn_robot.data.options_ingest import (
    OPTIONS_HISTORY_COLUMNS,
    consolidate_year,
    normalize_day_frame,
    run_timestamp,
    sha256_bytes,
    sha256_file,
    trading_days_from_front,
)
from nn_robot.data.transport import (
    DEFAULT_TIMEOUT_S,
    RateLimiter,
    TransientError,
    make_ssl_context,
    read_json_body,
    repo_git_sha,
    retry_call,
)

logger = logging.getLogger("ingest_options")

_BASE = "https://iss.moex.com/iss/"
_HIST_PATH = "history/engines/futures/markets/options/securities.json"


def _config_hash(raw: dict[str, Any]) -> str:
    body = json.dumps(raw, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(body).hexdigest()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="scripts/ingest_options.py",
        description="FORTS options history lake ingest (O_* block source).")
    p.add_argument("--config", default="configs/options_ingest.yaml")
    p.add_argument("--front", required=True,
                   help="front_calendar.parquet (trading-day axis)")
    p.add_argument("--asset", action="append", default=None, metavar="ASSET",
                   help="F4 asset to ingest (repeatable; default: all in config)")
    p.add_argument("--start", default=None, help="YYYY-MM-DD override")
    p.add_argument("--end", default=None, help="YYYY-MM-DD override")
    p.add_argument("--run-id", default=None)
    p.add_argument("--out", default="data",
                   help="data root; lake under <out>/raw/options_history/<run>")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--limit-days", type=int, default=None,
                   help="cap per-asset fetched days (smoke)")
    p.add_argument("--rate-per-min", type=float, default=None,
                   help="override rate_limit_per_minute")
    p.add_argument("--stop-on-error", action="store_true")
    return p.parse_args(argv)


def _load_config(path: Path) -> dict[str, Any]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    cfg = raw.get("options_ingest")
    if not isinstance(cfg, dict) or not isinstance(cfg.get("assets"), list):
        raise ValueError(f"{path}: missing options_ingest.assets")
    return cfg


def _fetch_day(session: urllib.request.OpenerDirector, path: str, params: dict,
               limiter: RateLimiter, retry: dict[str, Any]) -> list[list[Any]]:
    """Paginate one (asset, day) with retries; returns raw ISS row list."""
    rows: list[list[Any]] = []
    start = 0
    while True:
        q = dict(params)
        q["start"] = str(start)
        url = f"{_BASE}{path}?{urllib.parse.urlencode(q)}"
        limiter.acquire(1.0)

        def _one() -> Any:
            req = urllib.request.Request(
                url, headers={"User-Agent": "nn_robot-options/0.1"})
            with session.open(req, timeout=DEFAULT_TIMEOUT_S) as resp:
                payload = read_json_body(resp, context="options_history")
            hist = payload.get("history") or {}
            return hist, payload.get("history.cursor") or {}

        hist, cursor = retry_call(_one, **retry)
        cols = hist.get("columns") or []
        data = hist.get("data") or []
        if cols or data:
            rows.extend(data)
        total = None
        try:
            ccols = cursor.get("columns") or []
            cdata = cursor.get("data") or [[]]
            total = (cdata[0][ccols.index("TOTAL")]
                     if cdata and cdata[0] and "TOTAL" in ccols else None)
        except Exception:  # noqa: BLE001 - cursor optional
            total = None
        if total is not None:
            start += max(len(data), 1)
            if start >= int(total) or not data:
                break
        else:
            if len(data) < params.get("limit"):
                break
            start += len(data)
    return rows


def _asset_done(days_dir: Path, d: date) -> bool:
    return (days_dir / f"{d.isoformat()}.parquet").is_file()


def main(argv: list[str] | None = None) -> int:
    _dump_s = os.environ.get("NN_ROBOT_FAULTHANDLER_S")
    if _dump_s:
        import faulthandler
        faulthandler.dump_traceback_later(float(_dump_s), repeat=True,
                                          file=sys.stderr)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    cfg_path = Path(args.config)
    if not cfg_path.is_file():
        print(f"error: config not found: {cfg_path}", file=sys.stderr)
        return 2
    cfg = _load_config(cfg_path)

    front_path = Path(args.front)
    if not front_path.is_file():
        print(f"error: front calendar not found: {front_path}", file=sys.stderr)
        return 2
    front = pd.read_parquet(front_path)

    start = date.fromisoformat(args.start or cfg["start"])
    end = date.fromisoformat(args.end or cfg["end"])
    if args.asset:
        wanted = set(args.asset)
        assets = [a for a in cfg["assets"] if a["asset"] in wanted]
    else:
        assets = list(cfg["assets"])
    if not assets:
        print("error: no assets selected", file=sys.stderr)
        return 2

    all_days = trading_days_from_front(front, start, end)
    if not all_days:
        print(f"error: no trading days in [{start}, {end}]", file=sys.stderr)
        return 2
    run_id = args.run_id or make_run_id()
    root = Path(args.out) / "raw" / "options_history" / run_id
    retry = dict(cfg.get("retry", {}))
    rate = float(args.rate_per_min if args.rate_per_min is not None
                 else cfg.get("rate_limit_per_minute", 1200))
    page_limit = int(cfg.get("page_limit", 100))
    columns = list(cfg.get("columns", OPTIONS_HISTORY_COLUMNS))
    limiter = RateLimiter(rate, 60.0)
    session = urllib.request.build_opener()

    plan: dict[str, Any] = {
        "run_id": run_id, "out": str(root),
        "start": start.isoformat(), "end": end.isoformat(),
        "n_days": len(all_days), "rate_per_minute": rate,
        "page_limit": page_limit, "assets": [a["asset"] for a in assets],
        "config_sha256": _config_hash(cfg),
    }
    print(json.dumps({"plan": plan}, ensure_ascii=False, indent=2))
    if args.dry_run:
        return 0

    ctx = make_ssl_context()
    per_asset: dict[str, dict[str, Any]] = {}
    total_rows = 0
    for asset_cfg in assets:
        asset, ac = asset_cfg["asset"], asset_cfg["assetcode"]
        aroot = root / ac
        days_dir = aroot / "days"
        days_dir.mkdir(parents=True, exist_ok=True)
        fetched_days = 0
        rows_asset = 0
        errors: list[str] = []
        for d in all_days:
            if _asset_done(days_dir, d):
                continue
            if args.limit_days is not None and fetched_days >= args.limit_days:
                break
            params = {
                "date": d.isoformat(), "assetcode": ac, "iss.meta": "off",
                "iss.only": "history,history.cursor",
                "history.columns": ",".join(columns),
                "limit": str(page_limit), "start": "0",
            }
            try:
                print(f"[{asset}] {d.isoformat()} fetch... ", flush=True)
                raw_rows = _fetch_day(session, _HIST_PATH, params, limiter, retry)
                frame = normalize_day_frame(raw_rows, columns)
                print(f"[{asset}] {d.isoformat()} rows={len(frame)} ", flush=True)
            except Exception as exc:  # noqa: BLE001 - per-day isolation
                if args.stop_on_error:
                    raise
                errors.append(f"{d.isoformat()}: {type(exc).__name__}: {exc}")
                continue
            tmp = days_dir / f"{d.isoformat()}.parquet.part"
            frame.to_parquet(tmp, index=False)
            tmp.replace(days_dir / f"{d.isoformat()}.parquet")
            fetched_days += 1
            rows_asset += int(len(frame))
            print(f"[{asset}] {d.isoformat()} saved ", flush=True)
        total_rows += rows_asset
        per_asset[asset] = {
            "assetcode": ac, "days_fetched": fetched_days,
            "days_done": len(list(days_dir.glob("*.parquet"))),
            "rows": rows_asset, "errors": errors,
        }
        # Deterministic yearly consolidation + manifest.
        years = sorted({d.year for d in all_days
                        if (days_dir / f"{d.isoformat()}.parquet").is_file()})
        manifest: dict[str, Any] = {}
        for y in years:
            yf = aroot / f"{y}.parquet"
            frame = consolidate_year(days_dir.glob(f"{y}-*.parquet"))
            if yf.is_file():
                yf.unlink()  # deterministic regeneration (same day chunks)
            frame.to_parquet(yf, index=False)
            manifest[f"{y}.parquet"] = {
                "rows": int(len(frame)),
                "sha256": sha256_file(yf),
            }
        (aroot / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8")
        print(f"{asset}: fetched={fetched_days} rows={rows_asset} "
              f"errors={errors!r} years={years}")

    git = repo_git_sha()
    run_doc = {
        "run_id": run_id,
        "created_utc": run_timestamp(run_id),
        "source": "MOEX ISS options history",
        "schema_version": "1.0",
        "git_sha": git,
        "config_sha256": _config_hash(cfg),
        "front_calendar": str(front_path),
        "start": start.isoformat(), "end": end.isoformat(),
        "n_days": len(all_days),
        "rate_limit_per_minute": rate,
        "page_limit": page_limit,
        "rows_total": total_rows,
        "assets": per_asset,
        "config": cfg,
    }
    (root / "run.json").write_text(
        json.dumps(run_doc, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8")
    print(json.dumps({"status": "ok", "run_id": run_id,
                      "rows_total": total_rows,
                      "run_json_sha256": sha256_file(root / "run.json")},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
