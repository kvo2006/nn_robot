"""Fetch and cache the W_* global-macro raw series (T-20261205-14 / W3).

Downloads one daily series per macro raw key from the Yahoo Finance v8 chart
API (documented proxy for the blocked stooq CSV channel -- same channel as the
V block, ``scripts/build_b_v.py``) into a project-local raw cache:

    data/raw/external/w_venue/<run_id>/<key>.parquet   (TRADEDATE, CLOSE)
    data/raw/external/w_venue/<run_id>/manifest.json

Idempotent: an existing per-key parquet is reused unless ``--refetch`` is set,
so a rerun with the same ``--run-id`` never re-downloads. Raw coverage/status
is written to ``reports/w1-W-raw-<run_id>.{json,md}`` (raw-only; the lift-gate
verdict is the harness's job). No data is fabricated: a symbol whose fetch
yields no completed bars is reported missing (NaN downstream, 0 row drops).

Symbols (see ``src/nn_robot/data/features_w.py`` for the choice note):
    brn BZ=F, wti CL=F, dxy DX-Y.NYB (fallback DX=F if empty), ust10 ^TNX,
    vix ^VIX, vix9d ^VIX9D, vxmt ^VXMT (documented only), spx ^GSPC,
    hg HG=F (copper), gld GC=F (gold).

Usage:
    .\\scripts\\run.ps1 scripts\\features_w.py --run-id RUN-YYYYMMDD-HHMMSS-w1w
"""
from __future__ import annotations

import argparse
import hashlib
import json
import ssl
import sys
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from nn_robot.data.features_w import (
    DEFAULT_FEATURES_W_YAML,
    W1MacroConfig,
    W_SYMBOLS_YAHOO,
)
from nn_robot.data.transport import make_ssl_context, repo_git_sha
from nn_robot.data.w1_bv import normalize_spot

PROJECT_ROOT = Path(__file__).resolve().parents[1]
_YAHOO_URL = ("https://{host}.finance.yahoo.com/v8/finance/chart/{q}?"
              "period1={p1}&period2={p2}&interval=1d&events=history")
_YAHOO_HOSTS = ("query1", "query2")
_FIXED_RUN_UTC = datetime(2026, 12, 5, 0, 0, 0, tzinfo=timezone.utc)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _run_timestamp(run_id: str) -> str:
    """Deterministic created_utc (labels_daily convention, fixed from run-id)."""
    import re

    m = re.match(r"RUN-(\d{4})(\d{2})(\d{2})-(\d{2})(\d{2})(\d{2})-", run_id)
    if m:
        y, mo, d, hh, mi, ss = (int(x) for x in m.groups())
        return datetime(y, mo, d, hh, mi, ss, tzinfo=timezone.utc).isoformat()
    return _FIXED_RUN_UTC.isoformat()


def fetch_yahoo_series(symbol: str, ctx: ssl.SSLContext,
                       p1_iso: str, p2_iso: str) -> pd.DataFrame:
    """Fetch one daily series into (TRADEDATE, CLOSE); empty frame if no bars.

    Robustness: ``query1`` -> ``query2`` host fallback (Yahoo hit-or-miss 404s);
    a hard HTTP 404/401/403 means "no data for this symbol" (e.g. delisted
    ``DX=F``, unavailable ``^VXMT``) -> empty frame (missing, never fabricated).
    Any non-HTTP/5xx error after both hosts raises (fail-fast).
    """
    p1 = int(datetime.strptime(p1_iso, "%Y-%m-%d").timestamp())
    p2 = int(datetime.strptime(p2_iso, "%Y-%m-%d").timestamp())
    last_err: Exception | None = None
    for host in _YAHOO_HOSTS:
        url = _YAHOO_URL.format(host=host, q=urllib.parse.quote(symbol),
                                p1=p1, p2=p2)
        req = urllib.request.Request(
            url, headers={"User-Agent": "nn_robot-research/0.1 (Mozilla-compatible)"})
        try:
            with urllib.request.urlopen(req, context=ctx, timeout=30) as resp:
                body = resp.read()
            data = json.loads(body.decode("utf-8"))
            res = (data.get("chart") or {}).get("result")
            if not res:
                err = (data.get("chart") or {}).get("error")
                if isinstance(err, dict) and \
                        str(err.get("code")).lower() in ("not found", "unauthorized",
                                                         "forbidden"):
                    return pd.DataFrame(columns=["TRADEDATE", "CLOSE"])
                raise ValueError(f"yahoo {symbol}: no result ({err})")
            ts = res[0].get("timestamp") or []
            closes = (res[0].get("indicators", {}).get("quote", [{}])[0]
                      .get("close")) or []
            if not ts:
                return pd.DataFrame(columns=["TRADEDATE", "CLOSE"])
            dates = [pd.Timestamp(t, unit="s", tz="UTC")
                     .normalize().tz_localize(None) for t in ts]
            return pd.DataFrame({"TRADEDATE": dates, "CLOSE": closes})
        except urllib.error.HTTPError as e:
            if e.code in (404, 401, 403):
                return pd.DataFrame(columns=["TRADEDATE", "CLOSE"])
            last_err = e
        except (ValueError, KeyError, json.JSONDecodeError) as e:
            last_err = e
        except Exception as e:  # noqa: BLE001 - transport-level, retried below
            last_err = e
    raise ValueError(f"yahoo {symbol}: all hosts failed ({last_err!r})")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="scripts/features_w.py", description="Fetch W_* macro raw series")
    p.add_argument("--config", default=None, type=Path)
    p.add_argument("--run-id", required=True)
    p.add_argument("--raw-root", default=None, type=Path)
    p.add_argument("--reports-root", default=None, type=Path)
    p.add_argument("--refetch", action="store_true",
                   help="re-download raw series (default: reuse the cache)")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg_path = Path(args.config) if args.config else DEFAULT_FEATURES_W_YAML
    cfg = W1MacroConfig.from_yaml(cfg_path)
    raw_root = Path(args.raw_root) if args.raw_root else Path(cfg.raw_root)
    reports_root = Path(args.reports_root) if args.reports_root \
        else Path(cfg.reports_root)

    raw_dir = raw_root / "w_venue" / args.run_id
    raw_dir.mkdir(parents=True, exist_ok=True)
    ctx = make_ssl_context()

    frames: dict[str, pd.DataFrame] = {}
    manifest: dict[str, dict] = {}
    # DX fallback: prefer DX-Y.NYB (index); fall back to DX=F only if empty.
    yahoo_map = dict(W_SYMBOLS_YAHOO)
    for key, ysym in W_SYMBOLS_YAHOO.items():
        if key == "dxy":
            cache = raw_dir / f"{key}.parquet"
            if cache.exists() and not args.refetch:
                df = pd.read_parquet(cache)
                frames[key], manifest[key] = _record(
                    key, df, cache, "yahoo-v8 (DX-Y.NYB)", cached=True)
                continue
            df = fetch_yahoo_series("DX-Y.NYB", ctx, cfg.fetch_from, cfg.fetch_till)
            if len(df) == 0:
                print(f"  dxy: DX-Y.NYB empty -> fallback DX=F")
                df = fetch_yahoo_series("DX=F", ctx, cfg.fetch_from, cfg.fetch_till)
                yahoo_map["dxy"] = "DX=F"
            if len(df):
                df = normalize_spot(df)
                df.to_parquet(cache, index=False)
            frames[key], manifest[key] = _record(
                key, df, cache, "yahoo-v8", cached=False)
            continue

        cache = raw_dir / f"{key}.parquet"
        if cache.exists() and not args.refetch:
            df = pd.read_parquet(cache)
            cached = True
        else:
            df = fetch_yahoo_series(ysym, ctx, cfg.fetch_from, cfg.fetch_till)
            cached = False
            if len(df):
                df = normalize_spot(df)
                df.to_parquet(cache, index=False)
        frames[key], manifest[key] = _record(
            key, df, cache, "yahoo-v8", cached=cached)

    (raw_dir / "manifest.json").write_text(json.dumps({
        "run_id": args.run_id,
        "git_sha": repo_git_sha(),
        "created_utc": _run_timestamp(args.run_id),
        "channel": "yahoo-finance-v8-chart-api (stooq CSV blocked; "
                   "documented proxy reused from build_b_v)",
        "fetch_from": cfg.fetch_from,
        "fetch_till": cfg.fetch_till,
        "symbols": manifest,
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    # raw coverage/status report (raw-only)
    status_rows = []
    for k in sorted(frames):
        df = frames[k]
        if df is None or len(df) == 0:
            status_rows.append({"key": k, "rows": 0, "first": None, "last": None,
                                "finite_close_share": 0.0})
            continue
        close = pd.to_numeric(df["CLOSE"], errors="coerce")
        status_rows.append({
            "key": k, "rows": int(len(df)),
            "first": str(pd.Timestamp(df["TRADEDATE"].iloc[0]).date()),
            "last": str(pd.Timestamp(df["TRADEDATE"].iloc[-1]).date()),
            "finite_close_share": round(float(close.notna().mean()), 6)})
    meta = {"run_id": args.run_id, "git_sha": repo_git_sha(),
            "raw_root": f"data/raw/external/w_venue/{args.run_id}",
            "created_utc": _run_timestamp(args.run_id)}
    doc = {"meta": meta, "status": status_rows,
           "symbols_yahoo": yahoo_map}
    reports_root.mkdir(parents=True, exist_ok=True)
    (reports_root / f"w1-W-raw-{args.run_id}.json").write_text(
        json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [f"# W3 W_* raw -- macro coverage ({args.run_id})", "",
             "| key | rows | first | last | finite close |", "|---|---|---|---|---|"]
    for r in status_rows:
        lines.append(f"| {r['key']} | {r['rows']} | {r['first']} | {r['last']} "
                     f"| {r['finite_close_share']} |")
    lines.append("\nChannel: Yahoo Finance v8 chart API (documented proxy; "
                 "stooq CSV blocked). No data fabricated; missing symbols "
                 "reported (NaN downstream, 0 row drops).")
    (reports_root / f"w1-W-raw-{args.run_id}.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8")

    print(f"[features_w] run={args.run_id} raw_dir={raw_dir}")
    for r in status_rows:
        print(f"  {r['key']}: rows={r['rows']} "
              f"fin_share={r['finite_close_share']} [{r['first']}..{r['last']}]")
    print(f"[features_w] manifest sha files written; done")
    return 0


def _record(key: str, df: pd.DataFrame, cache: Path, channel: str,
            cached: bool) -> tuple[pd.DataFrame, dict]:
    if df is None or len(df) == 0:
        return pd.DataFrame(columns=["TRADEDATE", "CLOSE"]), {
            "channel": channel, "cached": cached, "rows": 0,
            "n_finite_close": 0, "sha256": None}
    return df, {
        "channel": channel, "cached": cached, "rows": int(len(df)),
        "n_finite_close": int(df["CLOSE"].notna().sum()),
        "sha256": _sha256(cache) if cache.exists() else None}


if __name__ == "__main__":
    sys.exit(main())
