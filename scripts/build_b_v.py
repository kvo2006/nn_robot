"""Build the W1 feature blocks ``B_*`` (basis to spot/rates) and ``V_*``
(cross-venue underlyings) -- PLAN-20261203 W1 trials T-20261203-09 / -10.

Reads (read-only, never modified):
- labels ``data/processed/labels_v2/RUN-20261203-W02lab-1/long`` and /short
  (W0.2 canonical ADR-0020 geometry) -- the (contract_id, day) decision grid
  (union of both sides; for the canonical W0.3 labels the two key sets are
  identical);
- the merged v1+v2+v3 daily lake (``front_v2.load_daily_lake``) for the front
  contract CLOSEs;

fetches and CACHES raw series (never re-downloads on rerun; idempotent):
- B: MOEX ISS daily closes for SBER/GAZP/LKOH (TQBR), USD000UTSTOM/CNYRUB_TOM/
  EUR_RUB__TOM (selt CETS), IMOEX/RGBI/RGBITR (SNDX daily candles) ->
  ``data/raw/w1_basis/<run>/`` with manifest+SHA256;
- V: daily closes for Brent/Gold/Silver/NG/Platinum/SPX/NDX/EURUSD from the
  Yahoo Finance v8 chart API as a **documented proxy** -- the specified stooq
  CSV channel is blocked for this environment (JS proof-of-work passes but the
  data endpoints return 0 bytes / "Access denied" / HTTP 429; see the raw
  report) -> ``data/raw/w1_venue/<run>/`` with manifest+SHA256. No data is
  fabricated; a symbol whose fetch yields no completed bars is reported as
  missing (NaN columns, zéro-drop).

and writes:
    data/processed/features_v4/B/v1/b.parquet   (B_SCHEMA rows)
    data/processed/features_v4/B/v1/{run,manifest}.json
    data/processed/features_v4/B/v1/coverage_by_family.csv
    data/processed/features_v4/V/v1/v.parquet   (V_SCHEMA rows)
    data/processed/features_v4/V/v1/{run,manifest}.json
    data/processed/features_v4/V/v1/coverage_by_family.csv
    reports/features-B-v1-<run>.json / reports/features-V-v1-<run>.json
    reports/w1-B-<run>.json|md / reports/w1-V-<run>.json|md   (raw coverage/status ONLY)

PIT: every B/V value at decision day ``D`` uses the last completed day ``< D``
(``<= D-1`` only). 0 row drops: ``n_rows == len(grid)``. Deterministic
(no RNG; raw cache reused on rerun); rerun with the same --run-id is
byte-identical for the parquet and the JSON reports.

Usage:
    .\\scripts\\run.ps1 scripts\\build_b_v.py --run-id RUN-20261203-HHMMSS-w1bv
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import ssl
import sys
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from nn_robot.data.front_v2 import UniverseV2Config, family_of_secid, load_daily_lake
from nn_robot.data.moex_iss import MoexIssClient
from nn_robot.data.transport import make_ssl_context, repo_git_sha, sha256_file
from nn_robot.data.w1_bv import (
    B_BASIS_COLUMNS,
    B_SCHEMA,
    V_RET_COLUMNS,
    V_SCHEMA,
    W1BasisConfig,
    W1VenueConfig,
    alignment_stats,
    build_b_table,
    build_v_table,
    coverage_by_family,
    normalize_spot,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
UNIVERSE_V2_YAML = PROJECT_ROOT / "configs" / "universe_v2.yaml"
CA_BUNDLE = PROJECT_ROOT / "configs" / "certs" / "ca_bundle.pem"
DEFAULT_OUT_ROOT = PROJECT_ROOT / "data" / "processed" / "features_v4"
DEFAULT_RAW_ROOT = PROJECT_ROOT / "data" / "raw"
DEFAULT_REPORTS = PROJECT_ROOT / "reports"
# merged daily lake: frozen v1 + v2 + the full-column v3 re-ingest (later wins)
DEFAULT_DAILY = [
    Path("data/raw/moex_iss/daily/RUN-20261128-211210-3fe426b"),
    Path("data/raw/moex_iss_v2/RUN-20261130-214437-b199927/daily"),
    Path("data/raw/moex_iss_v3/RUN-20261202-114407-209a008/daily"),
]
FIXED_RUN_UTC = datetime(2026, 12, 3, 0, 0, 0, tzinfo=timezone.utc)
_RUN_TS_RE = re.compile(r"RUN-(\d{4})(\d{2})(\d{2})-(\d{2})(\d{2})(\d{2})-")
ISS_FROM = "2019-01-01"
ISS_TILL = "2026-12-01"

# B block: ISS endpoints for each raw key (block, columns, per-request params).
# stocks & FX use the history block; indices use the SNDX daily candles block.
ISS_B_SOURCES: dict[str, dict] = {
    "sber":   {"path": "history/engines/stock/markets/shares/boards/TQBR/securities/SBER.json",
               "block": "history", "columns": ["TRADEDATE", "CLOSE"], "params": {}},
    "gazp":   {"path": "history/engines/stock/markets/shares/boards/TQBR/securities/GAZP.json",
               "block": "history", "columns": ["TRADEDATE", "CLOSE"], "params": {}},
    "lkoh":   {"path": "history/engines/stock/markets/shares/boards/TQBR/securities/LKOH.json",
               "block": "history", "columns": ["TRADEDATE", "CLOSE"], "params": {}},
    "usd":    {"path": "history/engines/currency/markets/selt/boards/CETS/securities/USD000UTSTOM.json",
               "block": "history", "columns": ["TRADEDATE", "CLOSE"], "params": {}},
    "cny":    {"path": "history/engines/currency/markets/selt/boards/CETS/securities/CNYRUB_TOM.json",
               "block": "history", "columns": ["TRADEDATE", "CLOSE"], "params": {}},
    "eur":    {"path": "history/engines/currency/markets/selt/boards/CETS/securities/EUR_RUB__TOM.json",
               "block": "history", "columns": ["TRADEDATE", "CLOSE"], "params": {}},
    "imoex":  {"path": "engines/stock/markets/index/boards/SNDX/securities/IMOEX/candles.json",
               "block": "candles", "columns": ["begin", "close"],
               "params": {"interval": "24"}},
    "rgbi":   {"path": "engines/stock/markets/index/boards/SNDX/securities/RGBI/candles.json",
               "block": "candles", "columns": ["begin", "close"],
               "params": {"interval": "24"}},
    "rgbitr": {"path": "engines/stock/markets/index/boards/SNDX/securities/RGBITR/candles.json",
               "block": "candles", "columns": ["begin", "close"],
               "params": {"interval": "24"}},
}

# V block: symbol -> Yahoo chart symbol (stooq CSV blocked; documented proxy).
V_SYMBOLS_YAHOO = {
    "brn": "BZ=F",     # Brent crude
    "gld": "GC=F",     # Gold
    "slv": "SI=F",     # Silver
    "ng": "NG=F",      # Natural gas
    "plt": "PL=F",     # Platinum
    "spx": "^GSPC",    # S&P 500
    "ndx": "^NDX",     # NASDAQ 100
    "eurusd": "EURUSD=X",
}
STOOQ_STATUS = (
    "stooq.com/q/d/l/ (specified channel): BLOCKED in this environment -- the "
    "JS proof-of-work is solvable, but the data endpoint then returns 0 bytes "
    "for futures and 'Access denied'/HTTP 429 for indices/FX. Used the Yahoo "
    "Finance v8 chart API as a documented proxy for the same 8 instruments."
)
_YA_URL = ("https://query1.finance.yahoo.com/v8/finance/chart/{q}?period1={p1}"
           "&period2={p2}&interval=1d&events=history")


def _run_timestamp(run_id: str) -> str:
    """Deterministic created_utc (labels_daily convention)."""
    m = _RUN_TS_RE.match(str(run_id))
    if m:
        y, mo, d, h, mi, s = (int(x) for x in m.groups())
        return datetime(y, mo, d, h, mi, s, tzinfo=timezone.utc).isoformat()
    return FIXED_RUN_UTC.isoformat()


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Raw fetchers
# ---------------------------------------------------------------------------


def fetch_iss_series(client: MoexIssClient, src: dict, key: str) -> pd.DataFrame:
    """Fetch one B raw series (history or candles) into (TRADEDATE, CLOSE)."""
    params = {"from": ISS_FROM, "till": ISS_TILL, **src["params"]}
    df = client._fetch_pages(
        src["path"], params, block=src["block"], columns=src["columns"],
        source="moex_iss", dataset=f"w1_basis/{key}")
    if len(df) == 0:
        return pd.DataFrame(columns=["TRADEDATE", "CLOSE"])
    if src["block"] == "candles":
        df = df.rename(columns={"begin": "TRADEDATE", "close": "CLOSE"})
        df["TRADEDATE"] = pd.to_datetime(df["TRADEDATE"], errors="coerce").dt.date
    return df[["TRADEDATE", "CLOSE"]]


def fetch_yahoo_series(symbol: str, ctx: ssl.SSLContext) -> pd.DataFrame:
    """Fetch one V raw series (Yahoo chart API) into (TRADEDATE, CLOSE)."""
    p1 = int(datetime.strptime(ISS_FROM, "%Y-%m-%d").timestamp())
    p2 = int(datetime.strptime("2026-12-02", "%Y-%m-%d").timestamp())
    url = _YA_URL.format(q=urllib.parse.quote(symbol), p1=p1, p2=p2)
    req = urllib.request.Request(
        url, headers={"User-Agent": "nn_robot-research/0.1 (Mozilla-compatible)"})
    with urllib.request.urlopen(req, context=ctx, timeout=30) as resp:
        body = resp.read()
    data = json.loads(body.decode("utf-8"))
    res = (data.get("chart") or {}).get("result")
    if not res:
        err = (data.get("chart") or {}).get("error")
        raise ValueError(f"yahoo {symbol}: no result ({err})")
    ts = res[0].get("timestamp") or []
    closes = (res[0].get("indicators", {}).get("quote", [{}])[0].get("close")) or []
    if not ts:
        return pd.DataFrame(columns=["TRADEDATE", "CLOSE"])
    dates = [pd.Timestamp(t, unit="s", tz="UTC").normalize().tz_localize(None)
             for t in ts]
    return pd.DataFrame({"TRADEDATE": dates, "CLOSE": closes})


def ensure_raw(
    key: str,
    cache_path: Path,
    fetch: callable,
    *,
    force: bool,
) -> tuple[pd.DataFrame | None, dict]:
    """Idempotent raw cache: reuse an existing parquet or fetch+write."""
    if cache_path.exists() and not force:
        df = pd.read_parquet(cache_path)
        return df, {"cached": True}
    df = fetch()
    if len(df):
        df = normalize_spot(df,
                            date_col="TRADEDATE", close_col="CLOSE")
        df.to_parquet(cache_path, index=False)
    return df, {"cached": False}


# ---------------------------------------------------------------------------
# Reporting helpers
# ---------------------------------------------------------------------------


def raw_status_table(frames: dict[str, pd.DataFrame]) -> list[dict]:
    """Per-series raw availability: rows/first/last/finite-close share."""
    rows: list[dict] = []
    for k in sorted(frames):
        df = frames[k]
        if df is None or len(df) == 0:
            rows.append({"key": k, "rows": 0, "first": None, "last": None,
                         "finite_close_share": 0.0, "source": ""})
            continue
        close = pd.to_numeric(df["CLOSE"], errors="coerce")
        rows.append({
            "key": k, "rows": int(len(df)),
            "first": str(pd.Timestamp(df["TRADEDATE"].iloc[0]).date()),
            "last": str(pd.Timestamp(df["TRADEDATE"].iloc[-1]).date()),
            "finite_close_share": round(float(close.notna().mean()), 6),
            "source": "",
        })
    return rows


def render_raw_md(title: str, status_rows: list[dict], note: str,
                  meta: dict) -> str:
    lines = [f"# {title} · {meta['run_id']}", "",
             f"source availability (raw cache)"
             + (f" · raw root {meta['raw_root']}" if meta.get("raw_root") else ""),
             "", "| key | rows | first | last | finite close |", "|---|---|---|---|---|"]
    for r in status_rows:
        lines.append(f"| {r['key']} | {r['rows']} | {r['first']} | {r['last']} "
                     f"| {r['finite_close_share']} |")
    lines += ["", "## Status notes", "", note.strip(), ""]
    return "\n".join(lines) + "\n"


def write_block_artifacts(
    block: str, table: pd.DataFrame, schema: list[str], family_of: dict,
    feature_cols: list[str], main_cols_for_coverage: list[str],
    run_id: str, labels_dirs: list[str],
    out_root: Path, reports_root: Path, code_shas: dict, meta_extra: dict,
) -> dict:
    """Parquet + run/manifest/coverage artifacts in the S/K convention."""
    out_root.mkdir(parents=True, exist_ok=True)
    pq_name = f"{block.lower()}.parquet"
    pq_path = out_root / pq_name
    table[schema].to_parquet(pq_path, index=False)
    pq_sha = _sha256(pq_path)

    covered = table[main_cols_for_coverage].notna().any(axis=1).to_numpy() \
        if main_cols_for_coverage else np.zeros(len(table), dtype=bool)
    cov = coverage_by_family(table, family_of, covered=covered)
    cov.to_csv(out_root / "coverage_by_family.csv", index=False)
    cov_json = {r["asset"]: {"n_rows": int(r["n_rows"]),
                             "n_covered": int(r["n_covered"]),
                             "coverage": None if pd.isna(r["coverage"])
                             else float(r["coverage"])}
                for r in cov.to_dict("records")}
    total_cov = cov_json.get("TOTAL", {})
    per_feature = {col: round(float(table[col].notna().mean()), 6)
                   for col in feature_cols}

    meta = {
        "run_id": run_id, "version": f"{block}/v1", "block": block,
        "git_sha": repo_git_sha(), "code_sha256": code_shas,
        "created_utc": _run_timestamp(run_id),
        **meta_extra,
    }
    totals = {
        "n_grid": int(len(table)), "n_rows": int(len(table)),
        "n_covered": int(total_cov.get("n_covered", 0)),
        "coverage_total": total_cov.get("coverage"),
        "n_families": int(sum(1 for k in cov_json if k != "TOTAL")),
    }
    run_doc = {**meta, "labels_dirs": labels_dirs, "schema": schema,
               "totals": totals, "coverage_by_family": cov_json,
               "feature_finite_share": per_feature,
               "alignment": alignment_stats(table, table[["contract_id", "day"]])}
    (out_root / "run.json").write_text(
        json.dumps(run_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    manifest_doc = {
        **meta, "labels_dirs": labels_dirs, "schema": schema,
        "artifacts": {
            pq_name: {"sha256": pq_sha, "rows": int(len(table))},
            "coverage_by_family.csv": {
                "sha256": _sha256(out_root / "coverage_by_family.csv"),
                "rows": int(len(cov))},
            "run.json": {"sha256": sha256_file(out_root / "run.json")},
        },
        "totals": totals, "coverage_by_family": cov_json,
    }
    (out_root / "manifest.json").write_text(
        json.dumps(manifest_doc, ensure_ascii=False, indent=2), encoding="utf-8")

    reports_root.mkdir(parents=True, exist_ok=True)
    report_json = {**meta, "totals": totals, "schema": schema,
                   "parquet_sha256": pq_sha,
                   "coverage_by_family": cov_json,
                   "feature_finite_share": per_feature}
    report_path = reports_root / f"features-{block}-v1-{run_id}.json"
    report_path.write_text(
        json.dumps(report_json, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  {pq_name}: n={len(table)} coverage={total_cov.get('coverage')} "
          f"sha {pq_sha}")
    return {"parquet": pq_path, "sha256": pq_sha, "coverage_total": total_cov.get("coverage")}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Build W1 feature blocks B_* (basis/rates) and V_* "
                    "(cross-venue) and cache their raw series.")
    p.add_argument("--run-id", required=True)
    p.add_argument("--labels-dir", action="append", default=None, type=Path,
                   help="label dir(s); default = canonical long + short")
    p.add_argument("--out-root", default=DEFAULT_OUT_ROOT, type=Path)
    p.add_argument("--raw-root", default=DEFAULT_RAW_ROOT, type=Path)
    p.add_argument("--reports-root", default=DEFAULT_REPORTS, type=Path)
    p.add_argument("--daily-dir", action="append", default=None, type=Path)
    p.add_argument("--refetch", action="store_true",
                   help="re-download raw series (default: reuse raw cache)")
    p.add_argument("--blocks", default="B,V",
                   help="comma-separated blocks to build (default B,V)")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    run_id = args.run_id
    print(f"[build_b_v] run={run_id} refetch={args.refetch} "
          f"blocks={args.blocks}")

    univ = UniverseV2Config.from_yaml(UNIVERSE_V2_YAML)

    # ---- 1. grid = union of the labels (contract_id, day) keys ------------
    label_dirs: list[Path] = list(args.labels_dir) if args.labels_dir else [
        PROJECT_ROOT / "data" / "processed" / "labels_v2" /
        "RUN-20261203-W02lab-1" / "long",
        PROJECT_ROOT / "data" / "processed" / "labels_v2" /
        "RUN-20261203-W03lab-short" / "short",
    ]
    parts: list[pd.DataFrame] = []
    for d in label_dirs:
        if not d.is_dir():
            raise SystemExit(f"labels-dir not found: {d}")
        for f in sorted(d.glob("*.parquet")):
            parts.append(pd.read_parquet(f, columns=["contract_id", "day"]))
    lab = pd.concat(parts, ignore_index=True)
    grid = (lab.drop_duplicates(subset=["contract_id", "day"])
            .sort_values(["contract_id", "day"], kind="stable")
            .reset_index(drop=True))
    grid["contract_id"] = grid["contract_id"].astype(str)
    grid["day"] = pd.to_datetime(grid["day"], errors="coerce").dt.normalize()
    if grid["day"].isna().any():
        raise SystemExit("grid contains NaT days")
    print(f"[build_b_v] grid: n_rows={len(grid)} n_contracts="
          f"{grid['contract_id'].nunique()} "
          f"range {grid['day'].min().date()}..{grid['day'].max().date()}")

    family_of: dict[str, str] = {}
    for secid in grid["contract_id"].unique():
        asset = family_of_secid(secid, univ)
        if asset is None:
            raise SystemExit(f"{secid}: cannot map to a V2 family")
        family_of[secid] = asset

    code_shas = {
        "scripts/build_b_v.py": _sha256(Path(__file__).resolve()),
        "src/nn_robot/data/w1_bv.py": _sha256(
            PROJECT_ROOT / "src" / "nn_robot" / "data" / "w1_bv.py"),
    }

    # ---- 2. merged lake for front contract CLOSEs --------------------------
    daily_dirs = [str(d) for d in DEFAULT_DAILY]
    if args.daily_dir:
        for d in args.daily_dir:
            p = str(d)
            if p not in daily_dirs:
                daily_dirs.append(p)
    lake = load_daily_lake([Path(d) for d in daily_dirs])
    contract_frames = {secid: df[["TRADEDATE", "CLOSE"]]
                       for secid, df in lake.items() if secid in family_of}
    print(f"[build_b_v] lake contracts for grid: {len(contract_frames)}")

    b_status_rows: list[dict] = []
    v_status_rows: list[dict] = []

    # ---- 3. B raw series ---------------------------------------------------
    if "B" in args.blocks.split(","):
        raw_dir = args.raw_root / "w1_basis" / run_id
        raw_dir.mkdir(parents=True, exist_ok=True)
        client = MoexIssClient()
        # ISS caps history pages at 100 rows regardless of the requested
        # limit, so _fetch_pages would stop after the first page (n < 500).
        # Align this ephemeral client's page limit to the server cap -> the
        # loop paginates via `start` and stops only on a truly short page.
        client._page_limit = 100
        spot_frames: dict[str, pd.DataFrame] = {}
        b_manifest: dict[str, dict] = {}
        for key, src in ISS_B_SOURCES.items():
            cache = raw_dir / f"{key}.parquet"
            df, info = ensure_raw(key, cache, lambda: fetch_iss_series(
                client, src, key), force=args.refetch)
            spot_frames[key] = df if (df is not None and len(df)) else \
                pd.DataFrame(columns=["TRADEDATE", "CLOSE"])
            if len(spot_frames[key]):
                n_close = int(spot_frames[key]["CLOSE"].notna().sum())
                b_manifest[key] = {
                    "source": "moex_iss", "cached": info["cached"],
                    "rows": int(len(spot_frames[key])), "n_finite_close": n_close,
                    "sha256": _sha256(cache) if cache.exists() else None,
                    "endpoint": src["path"]}
            else:
                b_manifest[key] = {"source": "moex_iss", "cached": info["cached"],
                                   "rows": 0, "n_finite_close": 0,
                                   "sha256": None, "endpoint": src["path"]}
        b_status_rows = raw_status_table(spot_frames)
        b_note = ("B block raw: MOEX ISS daily closes. Stocks SBER/GAZP/LKOH "
                  "(TQBR history), FX USD000UTSTOM/CNYRUB_TOM/EUR_RUB__TOM "
                  "(selt CETS history), indices IMOEX/RGBI/RGBITR (SNDX daily "
                  "candles, interval=24). PIT: a decision at D consumes only "
                  "closes <= D-1 (as-of the last published day). Coverage caveat "
                  "(verified on ISS, indexed here): the FX history block serves "
                  "real closes for USD/RUB and EUR/RUB TOM only up to "
                  "2024-06-11 (CLOSE=0/empty afterwards; USD000UTSTOM reappears "
                  "in 2026) - both `history` and `candles` endpoints confirmed; "
                  "CNYRUB_TOM is complete through 2026-12-01. Semantics during "
                  "a data hole: b_basis_* become NaN (same-day front/ref match "
                  "fails), while day-level spot-return columns keep the last "
                  "published as-of value (stale carry-forward, e.g. EUR over "
                  "2025). No data is fabricated or proxied for B. Families with "
                  "no MOEX spot reference (BR/GD/SV/PT/PD/AF/NA/SF) "
                  "intentionally have NaN b_basis_* columns.")
        (raw_dir / "manifest.json").write_text(json.dumps({
            "run_id": run_id, "git_sha": repo_git_sha(),
            "created_utc": _run_timestamp(run_id),
            "series": b_manifest}, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---- 4. V raw series ---------------------------------------------------
    if "V" in args.blocks.split(","):
        raw_dir = args.raw_root / "w1_venue" / run_id
        raw_dir.mkdir(parents=True, exist_ok=True)
        ctx = make_ssl_context()
        venue_frames: dict[str, pd.DataFrame] = {}
        v_manifest: dict[str, dict] = {}
        for sym, ysym in V_SYMBOLS_YAHOO.items():
            cache = raw_dir / f"{sym}.parquet"
            df, info = ensure_raw(sym, cache, lambda _s=sym, _y=ysym: (
                fetch_yahoo_series(_y, ctx)), force=args.refetch)
            if df is None:
                df = pd.DataFrame(columns=["TRADEDATE", "CLOSE"])
            venue_frames[sym] = df
            v_manifest[sym] = {
                "source": "yahoo-v8-chart-api (stooq blocked)", "cached": info["cached"],
                "rows": int(len(df)), "n_finite_close": int(df["CLOSE"].notna().sum()),
                "sha256": _sha256(cache) if cache.exists() else None,
                "yahoo_symbol": ysym, "stooq_status": STOOQ_STATUS}
        v_status_rows = raw_status_table(venue_frames)
        (raw_dir / "manifest.json").write_text(json.dumps({
            "run_id": run_id, "git_sha": repo_git_sha(),
            "created_utc": _run_timestamp(run_id),
            "channel_status": STOOQ_STATUS,
            "symbols": v_manifest}, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---- 5. build tables + write artifacts --------------------------------
    results: dict[str, dict] = {}
    if "B" in args.blocks.split(","):
        print("[build_b_v] building B block ...")
        b_cfg = W1BasisConfig()
        b_table = build_b_table(grid, spot_frames, contract_frames, family_of, b_cfg)
        b_table = b_table.sort_values(["contract_id", "day"], kind="stable") \
            .reset_index(drop=True)
        if len(b_table) != len(grid):
            raise SystemExit(f"B rows {len(b_table)} != grid {len(grid)}")
        results["B"] = write_block_artifacts(
            "B", b_table, B_SCHEMA, family_of,
            [c for c in B_SCHEMA if c not in ("contract_id", "day")],
            B_BASIS_COLUMNS, run_id, [str(d) for d in label_dirs],
            args.out_root / "B" / "v1", args.reports_root, code_shas,
            {"basis_family_ref": b_cfg.family_ref})

    if "V" in args.blocks.split(","):
        print("[build_b_v] building V block ...")
        v_cfg = W1VenueConfig()
        v_table = build_v_table(grid, venue_frames, v_cfg)
        v_table = v_table.sort_values(["contract_id", "day"], kind="stable") \
            .reset_index(drop=True)
        if len(v_table) != len(grid):
            raise SystemExit(f"V rows {len(v_table)} != grid {len(grid)}")
        results["V"] = write_block_artifacts(
            "V", v_table, V_SCHEMA, family_of,
            [c for c in V_SCHEMA if c not in ("contract_id", "day")],
            V_RET_COLUMNS[:3], run_id, [str(d) for d in label_dirs],
            args.out_root / "V" / "v1", args.reports_root, code_shas,
            {"symbols_yahoo": V_SYMBOLS_YAHOO})

    # ---- 6. raw coverage/status reports (w1-B / w1-V) ----------------------
    args.reports_root.mkdir(parents=True, exist_ok=True)
    if "B" in args.blocks.split(","):
        meta_b = {"run_id": run_id, "git_sha": repo_git_sha(),
                  "raw_root": f"data/raw/w1_basis/{run_id}",
                  "created_utc": _run_timestamp(run_id)}
        note_b = b_note
        b_raw = {"meta": meta_b, "status": b_status_rows, "note": note_b}
        (args.reports_root / f"w1-B-{run_id}.json").write_text(
            json.dumps(b_raw, ensure_ascii=False, indent=2), encoding="utf-8")
        (args.reports_root / f"w1-B-{run_id}.md").write_text(
            render_raw_md("W1 B block — raw basis/rates coverage", b_status_rows,
                          note_b, meta_b), encoding="utf-8")
    if "V" in args.blocks.split(","):
        meta_v = {"run_id": run_id, "git_sha": repo_git_sha(),
                  "raw_root": f"data/raw/w1_venue/{run_id}",
                  "created_utc": _run_timestamp(run_id)}
        note_v = STOOQ_STATUS
        v_raw = {"meta": meta_v, "status": v_status_rows, "note": note_v}
        (args.reports_root / f"w1-V-{run_id}.json").write_text(
            json.dumps(v_raw, ensure_ascii=False, indent=2), encoding="utf-8")
        (args.reports_root / f"w1-V-{run_id}.md").write_text(
            render_raw_md("W1 V block — cross-venue coverage", v_status_rows,
                          note_v, meta_v), encoding="utf-8")

    print("[build_b_v] done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
