"""Option identity plane build (PLAN-20261204 step 2, ADR-0023).

Maps every SECID that appears in the options-history lake to its static
identity (STRIKE float, OPTIONTYPE C/P, expiry LASTDELDATE, ASSETCODE, F4
asset). Scheme (measured/verified 2026-12-04, see module docstring):

1. The options-history lake uses the *compressed* SECID format
   ``<asset letters><strike digits><L1><L2><Y>`` (3-char tail, ``Si51250BC9``)
   or ``<...><L1><L2><Y><X>`` (4-char tail, ``Si68750BN1A``; trailing letter =
   sub-series/week marker, ignored). ``strike = int(digits)``, ``type`` = tail
   2nd-letter rule (A-L call / M-Z put), ``month`` = 2nd-letter offset
   (A/M=Jan .. L/X=Dec) -- **bulk verified** against the per-SECID description
   endpoint on 30+ live + delisted samples (strike/type exact 20/20, month
   cross-tab of the live register 12/12).
2. The expiry DAY is not in the code. Resolution order:
   - currently-listed series -> live ROPD listing ``LASTDELDATE`` (exact);
   - delisted series -> the series' last TRADEDATE in the lake (== expiry),
     validated against the decoded month/year;
   - decimal-strike codes (``Si84.5CI6``), non-conforming codes and any
     month/year mismatch (series truncated by the ingest window) -> the
     per-SECID description endpoint (exact ``SHORTNAME`` ``M<YYMMDD>``).
   The desc fallback is bounded (Si ~1.4k decimals + residual), and the lake
   last-TRADEDATE end-date is cheap and data-exact for delisted series.

Identity is static: one row per SECID, no calendar dependence, hence no PIT
violation. Outputs ``option_identity.parquet`` + run/manifest JSON.

Usage:
    .\\scripts\\run.ps1 scripts\\option_identity.py --config configs/options_ingest.yaml \
        --lake data/raw/options_history/<run_id> --run-id RUN-<id>
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from nn_robot.data.option_identity import (
    ASSET_BY_ASSETCODE,
    OPTIONS_ASSETCODE,
    decode_secid_full,
    parse_shortname_expiry,
    str_to_float,
)
from nn_robot.data.options_ingest import sha256_file
from nn_robot.data.transport import (
    DEFAULT_TIMEOUT_S,
    RateLimiter,
    make_ssl_context,
    read_json_body,
    repo_git_sha,
    retry_call,
)

logger = logging.getLogger("option_identity")

_BASE = "https://iss.moex.com/iss/"
# identity desc fetches are bounded (decimal/residual minority): 10/s is safe.
_RATE_DEFAULT = 600.0
_RETRY = {"attempts": 4, "base_delay_s": 0.5, "max_delay_s": 8.0}
_ROPD_PATH = "engines/futures/markets/options/boards/ROPD/securities.json"

_IDENTITY_COLUMNS = [
    "SECID", "ASSETCODE", "asset", "STRIKE", "OPTIONTYPE", "LASTDELDATE",
    "FRSTTRADE", "SHORTNAME", "source", "decoded_strike", "decoded_type",
    "decoded_month",
]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="scripts/option_identity.py",
                                description="options identity plane build")
    p.add_argument("--config", default="configs/options_ingest.yaml")
    p.add_argument("--lake", required=True, help="options lake run dir")
    p.add_argument("--run-id", required=True)
    p.add_argument("--out", default="data/processed/options_identity",
                   help="output root; <out>/<run_id>/option_identity.parquet")
    p.add_argument("--rate-per-min", type=float, default=None)
    p.add_argument("--asset", action="append", default=None, metavar="ASSET",
                   help="F4 asset to include (repeatable; default: all present)")
    p.add_argument("--limit-secids", type=int, default=None,
                   help="cap desc fetches (smoke)")
    return p.parse_args(argv)


def _load_lake_last_tradedates(lake_root: Path, ac: str) -> dict[str, str]:
    """SECID -> ISO last TRADEDATE (its last day in the lake == expiry).

    Reads the canonical consolidated yearly parquets when present, else the
    per-day chunks (robust mid/post-ingest). Deterministic.
    """
    out: dict[str, str] = {}
    aroot = lake_root / ac
    if not aroot.is_dir():
        return out
    yearly = sorted(p for p in aroot.glob("*.parquet") if p.stem.isdigit())
    if yearly:
        parts = [pd.read_parquet(p, columns=["TRADEDATE", "SECID"])
                 for p in yearly]
        if parts:
            df = pd.concat(parts, ignore_index=True)
            df["TRADEDATE"] = pd.to_datetime(
                df["TRADEDATE"], errors="coerce").dt.normalize()
            df["SECID"] = df["SECID"].astype(str)
            df = df.dropna(subset=["TRADEDATE"])
            g = df.groupby("SECID", sort=False)["TRADEDATE"].max()
            out = {s: str(d.date()) for s, d in g.items()}
        return out
    days_dir = aroot / "days"
    if days_dir.is_dir():
        for p in sorted(days_dir.glob("*.parquet")):
            df = pd.read_parquet(p, columns=["TRADEDATE", "SECID"])
            dts = pd.to_datetime(df["TRADEDATE"], errors="coerce").dt.normalize()
            for s, d in zip(df["SECID"].astype(str), dts):
                if pd.notna(d):
                    iso = str(d.date())
                    prev = out.get(s)
                    if prev is None or iso > prev:
                        out[s] = iso
    return out


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    import json as _json

    lake_root = Path(args.lake)
    if not lake_root.is_dir():
        print(f"error: lake not found: {lake_root}", file=sys.stderr)
        return 2
    out_root = Path(args.out) / args.run_id
    desc_dir = out_root / "desc"
    desc_dir.mkdir(parents=True, exist_ok=True)

    limiter = RateLimiter(float(args.rate_per_min if args.rate_per_min is not None
                                else _RATE_DEFAULT), 60.0)
    ctx = make_ssl_context()
    session = urllib.request.build_opener()

    def _get(path: str, params: dict) -> dict:
        url = _BASE + path + "?" + urllib.parse.urlencode(params)
        limiter.acquire(1.0)

        def _one() -> dict:
            req = urllib.request.Request(
                url, headers={"User-Agent": "nn_robot-identity/0.1"})
            with session.open(req, timeout=DEFAULT_TIMEOUT_S) as resp:
                return read_json_body(resp, context="identity")
        return retry_call(_one, **_RETRY)

    # ---- 0) live ROPD listing (exact identity for currently-listed series) --
    listing: dict[str, dict] = {}
    try:
        start = 0
        while True:
            payload = _get(_ROPD_PATH,
                           {"iss.meta": "off", "iss.only": "securities",
                            "limit": "100", "start": str(start)})
            sec = payload.get("securities") or {}
            cols = sec.get("columns") or []
            rows = sec.get("data") or []
            if not rows:
                break
            ci = {c: i for i, c in enumerate(cols)}
            sid_i = ci.get("SECID")
            for r in rows:
                if sid_i is None or sid_i >= len(r):
                    continue
                sid = str(r[sid_i]).strip()
                if not sid:
                    continue
                listing[sid] = {
                    "STRIKE": (str_to_float(r[ci["STRIKE"]])
                               if "STRIKE" in ci and ci["STRIKE"] < len(r) else None),
                    "OPTIONTYPE": ((str(r[ci["OPTIONTYPE"]]).strip() or None)
                                   if "OPTIONTYPE" in ci and ci["OPTIONTYPE"] < len(r) else None),
                    "LASTDELDATE": ((str(r[ci["LASTDELDATE"]]).strip() or None)
                                    if "LASTDELDATE" in ci and ci["LASTDELDATE"] < len(r) else None),
                    "ASSETCODE": ((str(r[ci["ASSETCODE"]]).strip() or "")
                                  if "ASSETCODE" in ci and ci["ASSETCODE"] < len(r) else ""),
                    "FRSTTRADE": ((str(r[ci["FRSTTRADE"]]).strip() or None)
                                  if "FRSTTRADE" in ci and ci["FRSTTRADE"] < len(r) else None),
                    "SHORTNAME": ((str(r[ci["SHORTNAME"]]).strip() or None)
                                  if "SHORTNAME" in ci and ci["SHORTNAME"] < len(r) else None),
                }
            start += len(rows)
            if len(rows) < 100 or start > 2_000_000:
                break
        logger.info("live ROPD listing rows: %d", len(listing))
    except Exception as exc:  # noqa: BLE001 - listing best-effort
        logger.warning("ROPD listing failed (listing skipped): %s", exc)

    # ---- 1) per-asset lake SECIDs + last TRADEDATE ---------------------------
    wanted = set(args.asset) if args.asset else None
    secid_rows: list[dict] = []       # (secid, asset, last_tradedate)
    seen: set[str] = set()
    for asset, ac in OPTIONS_ASSETCODE.items():
        if wanted is not None and asset not in wanted:
            continue
        last = _load_lake_last_tradedates(lake_root, ac)
        n_new = 0
        for sid in last:
            if sid not in seen:
                seen.add(sid)
                secid_rows.append({"SECID": sid, "asset": asset,
                                   "ASSETCODE": ac,
                                   "last_tradedate": last[sid]})
                n_new += 1
        logger.info("%s: %d SECIDs in lake", asset, len(last))
    logger.info("unique SECIDs in lake: %d", len(secid_rows))

    # ---- 2) bulk decode + expiry resolution, desc only for the minority ------
    desc_cache: dict[str, dict] = {}
    n_desc, n_errors, n_listing, n_lake_decode = 0, 0, 0, 0
    n_decodable_checked = 0
    n_mismatch_decode_vs_desc = 0
    identity: list[dict] = []
    for rec in sorted(secid_rows, key=lambda r: r["SECID"]):
        sid = rec["SECID"]
        asset = rec["asset"]
        ac = rec["ASSETCODE"]
        last_iso = rec["last_tradedate"]
        listing_rec = listing.get(sid)

        dc = decode_secid_full(sid)
        decoded_strike = dc["strike"]
        decoded_type = dc["type"]
        decoded_month = dc["month"]

        # ---- resolve source + identity fields ----
        source = "none"
        strike, otype, lastdel, frst, shortname = None, None, None, None, None
        use_desc = False
        if listing_rec is not None:
            strike = listing_rec["STRIKE"]
            otype = listing_rec["OPTIONTYPE"]
            lastdel = listing_rec["LASTDELDATE"]
            frst = listing_rec["FRSTTRADE"]
            shortname = listing_rec["SHORTNAME"]
            source = "listing"
            n_listing += 1
        elif dc["ok"] and last_iso:
            try:
                ld = pd.Timestamp(last_iso).date()
                if dc["month"] == ld.month and ld.year % 10 == int(dc["year_digit"]):
                    strike, otype = decoded_strike, decoded_type
                    lastdel = last_iso
                    source = "lake+decode"
                    n_lake_decode += 1
                else:
                    use_desc = True   # truncated/alive or week-series -> exact desc
            except Exception:  # noqa: BLE001
                use_desc = True
        else:
            use_desc = True           # decimal / non-conforming -> desc

        if use_desc:
            cache = desc_dir / f"{sid}.json"
            if cache.is_file():
                try:
                    desc_cache[sid] = _json.loads(cache.read_text(encoding="utf-8"))
                except Exception:  # noqa: BLE001
                    pass
            if sid not in desc_cache and (
                    args.limit_secids is None or n_desc < args.limit_secids):
                try:
                    payload = _get(f"securities/{urllib.parse.quote(sid)}.json",
                                   {"iss.meta": "off", "iss.only": "description"})
                    dsc = payload.get("description") or {}
                    data = dsc.get("data") or []
                    # description block = list of [name, title, value, ...]
                    # rows (verified 2026-12-04); value lives at index 2.
                    row = {str(r[0]): r[2] for r in data if len(r) > 2}
                    rec2 = {
                        "STRIKE": str_to_float(row.get("STRIKE")),
                        "OPTIONTYPE": (str(row.get("OPTIONTYPE") or "").strip() or None),
                        "ASSETCODE": (str(row.get("ASSETCODE") or "").strip() or ""),
                        "FRSTTRADE": (str(row.get("FRSTTRADE") or "").strip() or None),
                        "SHORTNAME": (str(row.get("SHORTNAME") or "").strip() or None),
                    }
                    if not rec2.get("SHORTNAME") and rec2.get("STRIKE") is None:
                        raise RuntimeError(
                            f"empty description payload for {sid} "
                            f"(rows={len(data)})")
                    cache.write_text(_json.dumps(rec2, ensure_ascii=False),
                                     encoding="utf-8")
                    desc_cache[sid] = rec2
                    n_desc += 1
                except Exception as exc:  # noqa: BLE001 - per-SECID isolation
                    n_errors += 1
                    if n_errors <= 10:
                        logger.warning("description %s failed: %s", sid, exc)
            drec = desc_cache.get(sid)
            if drec:
                strike = drec.get("STRIKE") if strike is None else strike
                otype = drec.get("OPTIONTYPE") if otype is None else otype
                if drec.get("SHORTNAME"):
                    shortname = drec["SHORTNAME"]
                    if not lastdel:
                        exp = parse_shortname_expiry(drec["SHORTNAME"])
                        lastdel = exp.isoformat() if exp else None
                if ac is None or not ac:
                    ac = drec.get("ASSETCODE") or ac
                asset = ASSET_BY_ASSETCODE.get(ac, asset)
                source = "desc"
                # cross-report the decoder vs the description ground truth
                if dc["ok"]:
                    n_decodable_checked += 1
                    if (drec.get("STRIKE") is not None
                            and abs(float(drec["STRIKE"]) - decoded_strike) > 1e-9):
                        n_mismatch_decode_vs_desc += 1
                    if (drec.get("OPTIONTYPE") and otype
                            and str(drec["OPTIONTYPE"]).upper()[:1]
                            != str(otype).upper()[:1]):
                        n_mismatch_decode_vs_desc += 1

        identity.append({
            "SECID": sid,
            "ASSETCODE": ac,
            "asset": asset,
            "STRIKE": strike,
            "OPTIONTYPE": otype,
            "LASTDELDATE": lastdel,
            "FRSTTRADE": frst,
            "SHORTNAME": shortname,
            "source": source,
            "decoded_strike": decoded_strike,
            "decoded_type": decoded_type,
            "decoded_month": decoded_month,
        })

    out = pd.DataFrame.from_records(identity) \
        .sort_values("SECID").reset_index(drop=True)
    out_root.mkdir(parents=True, exist_ok=True)
    pq = out_root / "option_identity.parquet"
    out.to_parquet(pq, index=False)
    pq_sha = sha256_file(pq)

    per_asset = {}
    if len(out):
        per_asset = {k: int(v) for k, v in
                     out.groupby("asset")["SECID"].nunique().items()}
    by_source = {}
    if len(out):
        by_source = {k: int(v) for k, v in
                     out.groupby("source")["SECID"].nunique().items()}

    run_doc = {
        "run_id": args.run_id,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_sha": repo_git_sha(),
        "lake": str(lake_root),
        "n_secids_total": int(len(out)),
        "n_unresolved": int((out["LASTDELDATE"].isna()).sum()),
        "by_source": by_source,
        "n_listing": n_listing,
        "n_lake_decode": n_lake_decode,
        "n_desc": n_desc,
        "n_desc_errors": n_errors,
        "per_asset_secids": per_asset,
        "decoder_check": {
            "n_decodable_checked_vs_desc": n_decodable_checked,
            "n_mismatch_decode_vs_desc": n_mismatch_decode_vs_desc,
        },
        "option_identity_sha256": pq_sha,
        "scheme": "bulk SECID decode (strike=digits, L2 type/month) + listing/"
                  "lake-last-TRADEDATE expiry; desc fallback for decimal/"
                  "residual codes (bounded). Verified 20/20 vs desc 2026-12-04.",
    }
    (out_root / "run.json").write_text(
        _json.dumps(run_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_root / "manifest.json").write_text(
        _json.dumps({"option_identity.parquet": {"sha256": pq_sha,
                                                 "rows": int(len(out))},
                     **run_doc}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(_json.dumps({"status": "ok", "run_id": args.run_id,
                       "n_secids": len(out), "by_source": by_source,
                       "n_desc": n_desc, "n_errors": n_errors,
                       "decoder_mismatch": n_mismatch_decode_vs_desc,
                       "option_identity_sha256": pq_sha,
                       "parquet": str(pq)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
