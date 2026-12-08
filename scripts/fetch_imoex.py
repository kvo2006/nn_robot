"""Fetch the MOEX index IMOEX daily CLOSE series (2016..today) from ISS and
cache it as the raw reference for the xsec panel (PLAN-20261208d W0).

Why a *history* block (not the SNDX daily ``candles`` channel used by
``build_b_v``): the panel needs the index level back to 2016-01 while the
candles channel is the 24h-daily slice with a different clock; the plain
``history`` block of the SNDX board serves TRADEDATE/CLOSE exactly once per
trading day, so market-adjusted forward returns are computed on the same
calendar the panel already uses (deterministic, no cross-venue drift).

Reads:  nothing (network only on the first fetch).
Writes (all inside ``data/raw/imoex/<run_id>/``):
    imoex_daily.parquet   (TRADEDATE, CLOSE) -- one row per trading day
    manifest.json         (integrity: sha256 of the parquet, source, window)
    run.json

Idempotent: rerun with the same --run-id verifies the cached sha and reuses
the artifact (no re-download, no FileExistsError). Deterministic: the parquet
bytes are stable for the same ISS payload (no RNG, stable dtypes/order).

Usage:
    .\\scripts\\run.ps1 scripts\\fetch_imoex.py --run-id RUN-20261208-HHMMSS-imoex
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from nn_robot.data.ingest import make_run_id
from nn_robot.data.moex_iss import MoexIssClient
from nn_robot.data.transport import repo_git_sha, sha256_file, write_manifest

SCHEMA_VERSION = "1.0"
ISS_PATH = ("history/engines/stock/markets/index/boards/SNDX/securities/"
            "IMOEX.json")
ISS_COLUMNS = ["TRADEDATE", "CLOSE"]
DEFAULT_FROM = "2016-01-01"
DEFAULT_OUT_ROOT = Path("data/raw/imoex")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--from", dest="from_", default=DEFAULT_FROM,
                    help="window start (inclusive), YYYY-MM-DD")
    ap.add_argument("--till", default=None,
                    help="window end (inclusive), YYYY-MM-DD; "
                         "default: today UTC")
    ap.add_argument("--out-root", default=str(DEFAULT_OUT_ROOT))
    args = ap.parse_args()

    run_id = args.run_id or make_run_id()
    till = args.till or datetime.now(timezone.utc).date().isoformat()
    out_dir = Path(args.out_root) / run_id
    target = out_dir / "imoex_daily.parquet"
    manifest_txt = out_dir / "manifest.json"
    watermark = {"run_id": run_id, "from": args.from_, "till": till}

    if target.exists() and manifest_txt.exists():
        mdoc = json.loads(manifest_txt.read_text(encoding="utf-8"))
        digest = sha256_file(target)
        if (mdoc.get("sha256") or "").lower() != digest:
            raise ValueError(f"imoex_daily sha {digest} != manifest "
                             f"{mdoc.get('sha256')}: {target} corrupt/reused")
        df = pd.read_parquet(target)
        print("reused cached IMOEX series:", json.dumps(
            {"rows": int(len(df)),
             "first": str(df["TRADEDATE"].min()),
             "last": str(df["TRADEDATE"].max())}))
        return

    client = MoexIssClient()
    # ISS caps history pages at 100 rows regardless of the requested limit, so
    # _fetch_pages would stop after the first page (n < page_limit). Align this
    # client's page limit to the server cap -> the loop paginates via `start`
    # and stops only on a truly short page (same workaround as build_b_v).
    client._page_limit = 100
    df = client._fetch_pages(
        ISS_PATH,
        {"from": args.from_, "till": till},
        block="history",
        columns=ISS_COLUMNS,
        source="moex_iss",
        dataset="imoex_daily",
    )
    if not len(df):
        raise ValueError("IMOEX history returned no rows -- cannot build the "
                         "market-adj forward returns")
    df = df.rename(columns=str.upper)
    df["TRADEDATE"] = pd.to_datetime(df["TRADEDATE"]).dt.normalize()
    df["CLOSE"] = pd.to_numeric(df["CLOSE"], errors="coerce")
    df = (df.dropna(subset=["CLOSE"])
            .drop_duplicates(subset=["TRADEDATE"])
            .sort_values("TRADEDATE")
            .reset_index(drop=True))
    if not len(df):
        raise ValueError("IMOEX history: all rows dropped during normalization")
    df = df[["TRADEDATE", "CLOSE"]]
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(target, index=False)
    digest = sha256_file(target)
    write_manifest(
        out_dir, source="moex_iss", dataset="imoex_daily",
        url=(client._build_url(ISS_PATH, {"iss.meta": "off"})
             ) if hasattr(client, "_build_url") else "",
        params=watermark, rows=len(df),
        min_ts=df["TRADEDATE"].min(), max_ts=df["TRADEDATE"].max(),
        sha256=digest, schema_version=SCHEMA_VERSION, git_sha=repo_git_sha(),
    )
    (out_dir / "run.json").write_text(json.dumps(
        {"artifact": "imoex_daily", "run_id": run_id,
         "imoex_daily.parquet": {"sha256": digest, "rows": int(len(df)),
                                 "first": str(df["TRADEDATE"].min()),
                                 "last": str(df["TRADEDATE"].max())},
         "window": {"from": args.from_, "till": till},
         "git_sha": repo_git_sha()},
        ensure_ascii=False, indent=2), encoding="utf-8")
    print("fetched IMOEX:", json.dumps(
        {"run_id": run_id, "rows": int(len(df)),
         "first": str(df["TRADEDATE"].min()),
         "last": str(df["TRADEDATE"].max()),
         "sha256": digest, "path": str(target)}))


if __name__ == "__main__":
    main()
