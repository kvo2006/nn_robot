"""Build the W3 ``q_rn`` risk-neutral-passage block (PLAN-20261206 T-20261206-03,
method pre-registered in docs/experiments/TRIALS.md).

Reads the F4 grid (``contract_id, day, side, atr_pct``), the options-history lake
(``data/raw/options_history/<run>/<ASSETCODE>/<YYYY>.parquet``), the identity
plane, the front-futures v3 daily lake and the front calendar; produces exactly
one row per unique ``(contract_id, day)`` of the F4 grid (12 940 rows; ``side``
is dropped -- the W1 lift-harness merges 1:1 on ``(contract_id, day)``):

    data/processed/features_v4/RN/v1/rn.parquet  (contract_id, day,
                                                  q_rn_long, q_rn_short, q_rn_ratio)
    data/processed/features_v4/RN/v1/{run,manifest}.json
    data/processed/features_v4/RN/v1/coverage_by_family.csv
    reports/rn-build-<run-id>.json                (build summary, REQUIRED)
    reports/w1-RN-<run-id>.json|md                (raw coverage/status only)

Pipeline (see configs/rn.yaml + TRIALS W3):

1. per (asset, options-day ``D'``): ``select_front_expiry`` (nearest expiry,
   ``T_exp >= 45/365.25``, ``>= 6`` quoted strikes) -> IV smile (put at K<=F,
   call at K>F, ``implied_vol`` Black-76 on the forward, r=0.10, window
   ``|ln(K/F)| <= 3*sigma_atm*sqrt(T)``, drop non-finite/no-arbitrage) ->
   Breeden-Litzenberger density (clip>=0, normalize) -> 2-lognormal mixture in
   log-moneyness with the RN martingale constraint ``sum(w_i e^{mu_i+s_i^2/2})=1``
   (mu2 derived), deterministic LSQ (fixed seed/init/bounds/max_nfev). Fallback:
   single ATM lognormal (TRIALS §4).
2. F = front-futures SETTLEPRICE of the options-day ``D'`` (v3 lake; ``D' < D``
   so F is strictly <= D-1 -- PIT, same source as O_*).
3. q_rn = Monte-Carlo (20k paths GPU / 2k CPU smoke, torch.Generator(seed)),
   per-day drift/vol scaled by Delta=1/252, substeps_per_day=4, horizon H=30;
   frozen barriers 1.0/1.65 (ADR-0020) from F4 ``atr_pct``; SL-first; both sides
   evaluated on the same path ensemble.
4. Grid day D consumes the as-of surface (last TRADEDATE < D) -- NaN-not-drop.

Determinism: no network/RNG-on-the-fly (fixed seed); scipy LSQ + torch draws in a
fixed order (asset -> day -> chunk) -> byte-identical rn.parquet across identical
invocations on the same device (created_utc differs only in the JSONs).

Usage:
    .\\scripts\\run.ps1 scripts\\build_rn.py --run-id RUN-<id> [--config configs/rn.yaml]
    .\\scripts\\run.ps1 scripts\\build_rn.py --run-id SMOKE-RN-... --smoke-limit 40
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from nn_robot.data.front_v2 import UniverseV2Config, family_of_secid, load_daily_lake
from nn_robot.data.implied_passage import (
    DEFAULT_N_PATHS,
    K_SL_DEFAULT,
    K_TP_DEFAULT,
    passage_probabilities_batch,
)
from nn_robot.data.option_identity import OPTIONS_ASSETCODE, OPTIONS_ASSETS
from nn_robot.data.options_ingest import sha256_file
from nn_robot.data.rn_density import compute_surface
from nn_robot.data.transport import repo_git_sha
from nn_robot.data.w1_bv import alignment_stats, coverage_by_family

logger = logging.getLogger("build_rn")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RN_YAML = PROJECT_ROOT / "configs" / "rn.yaml"

# Output columns (fixed order -- byte determinism).
RN_COLUMNS = ["q_rn_long", "q_rn_short", "q_rn_ratio"]


def resolve_out_root(
    base: Path, feature_set: str, version: str, *, smoke: bool, run_id: str,
) -> Path:
    """Feature-store output root.

    Smoke runs MUST NOT write into the frozen canonical block (A2 MATERIAL fix:
    a non-smoke path let ``--smoke-limit`` overwrite the verified ``RN/v1``
    ``rn.parquet``); they land in a throwaway ``SMOKE-<run_id>`` subdirectory.
    """
    root = base / feature_set / version
    if smoke:
        root = root / f"SMOKE-{run_id}"
    return root


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="scripts/build_rn.py", description="W3 q_rn risk-neutral passage block")
    p.add_argument("--config", default=None, type=Path)
    p.add_argument("--grid", default=None, help="override f4.parquet path")
    p.add_argument("--identity", default=None, help="override option_identity.parquet")
    p.add_argument("--lake", default=None, help="override options history run dir")
    p.add_argument("--daily-lake", default=None, help="override front daily lake dir")
    p.add_argument("--front-calendar", default=None, help="override front_calendar.parquet")
    p.add_argument("--run-id", required=True)
    p.add_argument("--smoke-limit", type=int, default=None,
                   help="restrict to the first N sorted keys, n_paths=SMOKE (CPU)")
    p.add_argument("--device", default=None,
                   help="torch device for MC (default: cuda if available else cpu; "
                        "cpu under --smoke-limit)")
    p.add_argument("--out-root", default=None, type=Path)
    p.add_argument("--verbose", action="store_true")
    return p.parse_args(argv)


def _load_lake_asset(lake: Path, ac: str) -> pd.DataFrame:
    """Per-ASSETCODE consolidated yearly parquets -> (TRADEDATE, SECID, SETTLEPRICE)."""
    aroot = lake / ac
    if not aroot.is_dir():
        return pd.DataFrame(columns=["TRADEDATE", "SECID", "SETTLEPRICE"])
    parts = []
    for yf in sorted(aroot.glob("*.parquet")):
        df = pd.read_parquet(yf)
        keep = [c for c in ("TRADEDATE", "SECID", "SETTLEPRICE") if c in df.columns]
        parts.append(df[keep])
    if not parts:
        return pd.DataFrame(columns=["TRADEDATE", "SECID", "SETTLEPRICE"])
    out = pd.concat(parts, ignore_index=True)
    return out[["TRADEDATE", "SECID", "SETTLEPRICE"]]


def _build_asset_settle(
    front_cal: pd.DataFrame,
    daily_lake: dict[str, pd.DataFrame],
) -> dict[str, dict[pd.Timestamp, float]]:
    """{asset: {day: front SETTLEPRICE}} from the front calendar + v3 daily lake."""
    asset_settle: dict[str, dict[pd.Timestamp, float]] = {}
    fc = front_cal.copy()
    fc["day"] = pd.to_datetime(fc["day"], errors="coerce").dt.normalize()
    fc = fc.dropna(subset=["day"])
    for asset, grp in fc.groupby(fc["asset"]):
        out: dict[pd.Timestamp, float] = {}
        for _, row_ in grp.iterrows():
            secid = str(row_.get("secid") or "")
            d = row_["day"]
            dfl = daily_lake.get(secid)
            if dfl is None or len(dfl) == 0:
                continue
            hit = dfl[dfl["TRADEDATE"] == d]
            if len(hit) == 0:
                continue
            settle = pd.to_numeric(hit["SETTLEPRICE"], errors="coerce") \
                .dropna()
            if len(settle):
                f = float(settle.iloc[0])
                if np.isfinite(f) and f > 0:
                    out[pd.Timestamp(d)] = f
        if out:
            asset_settle[asset] = out
    return asset_settle


def _build_surface_panels(
    lakes: dict[str, pd.DataFrame],
    identity_map: pd.DataFrame,
    asset_settle: dict[str, dict[pd.Timestamp, float]],
    assets: list[str],
    r: float,
) -> dict[str, pd.DataFrame]:
    """{asset: one-row-per-options-day panel of RND params} (PIT: options day
    ``D'``, F = front settle on ``D'`` so ``F <= D-1``). Rows with no F or no
    fitted surface are skipped (NaN-not-drop handled by the as-of alignment)."""
    panels: dict[str, pd.DataFrame] = {}
    cols = ["TRADEDATE", "mode", "w", "mu1", "s1", "mu2", "s2",
            "T_exp", "n_strikes", "atm_iv", "F"]
    for asset in assets:
        lake = lakes.get(asset)
        if lake is None or len(lake) == 0:
            panels[asset] = pd.DataFrame(columns=cols)
            continue
        df = lake.copy()
        df["TRADEDATE"] = pd.to_datetime(df["TRADEDATE"], errors="coerce").dt.normalize()
        df["SECID"] = df["SECID"].astype(str)
        df = df.dropna(subset=["TRADEDATE"])
        idf = identity_map[["SECID", "STRIKE", "OPTIONTYPE", "LASTDELDATE"]].copy()
        idf["SECID"] = idf["SECID"].astype(str)
        idf = idf.drop_duplicates("SECID")
        df = df.merge(idf, on="SECID", how="left")
        rows_out: list[dict] = []
        fmap = asset_settle.get(asset, {})
        for d, g in df.groupby(df["TRADEDATE"], sort=True):
            if d not in fmap:
                continue
            surf = compute_surface(g, float(fmap[d]), d, r=r)
            if not surf.fitted:
                continue
            rec = {"TRADEDATE": d, "mode": surf.mode, "w": surf.w,
                   "mu1": surf.mu1, "s1": surf.s1, "mu2": surf.mu2,
                   "s2": surf.s2, "T_exp": surf.T_exp,
                   "n_strikes": surf.n_strikes, "atm_iv": surf.atm_iv,
                   "F": surf.F}
            rows_out.append(rec)
        panel = pd.DataFrame(rows_out, columns=cols)
        if len(panel):
            panel["TRADEDATE"] = pd.to_datetime(panel["TRADEDATE"]).dt.normalize()
            panel = panel.sort_values("TRADEDATE").reset_index(drop=True)
        panels[asset] = panel
    return panels


def _align_params(
    keys: pd.DataFrame,
    panels: dict[str, pd.DataFrame],
) -> tuple[list[int], list[dict]]:
    """For each key (contract_id, day) find the as-of surface (last TRADEDATE < D)
    and extract the MC param dict. Returns ``(row_idx, params)`` for keys that
    need MC; everything else stays NaN."""
    idxs: list[int] = []
    params: list[dict] = []
    for i, row_ in enumerate(keys.itertuples(index=False)):
        cid = str(row_.contract_id)
        day = pd.Timestamp(row_.day).normalize()
        atr = float(row_.atr_pct)
        asset = row_.asset
        if asset not in OPTIONS_ASSETS or not np.isfinite(atr) or atr <= 0:
            continue
        panel = panels.get(asset)
        if panel is None or len(panel) == 0:
            continue
        pdays = panel["TRADEDATE"].to_numpy(dtype="datetime64[ns]")
        pos = int(np.searchsorted(pdays, np.datetime64(day, "ns"), side="left") - 1)
        if pos < 0:
            continue
        surf = panel.iloc[pos]
        w = float(surf["w"])
        mu1 = float(surf["mu1"])
        s1 = float(surf["s1"])
        mu2v = surf["mu2"]
        s2v = surf["s2"]
        mu2 = None if pd.isna(mu2v) else float(mu2v)
        s2 = None if pd.isna(s2v) else float(s2v)
        try:
            if (mu2 is None) != (s2 is None):
                raise ValueError("mixture params must be both set or both None")
            params.append({
                "w": w, "mu1": mu1, "s1": s1, "mu2": mu2, "s2": s2,
                "k_tp": K_TP_DEFAULT, "k_sl": K_SL_DEFAULT, "atr": atr,
            })
        except ValueError:
            continue
        idxs.append(i)
    return idxs, params


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg_path = Path(args.config) if args.config else DEFAULT_RN_YAML
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    rn = raw["rn"]
    if not isinstance(rn, dict):
        raise SystemExit(f"{cfg_path}: expected 'rn' section")

    grid_path = Path(args.grid) if args.grid else PROJECT_ROOT / rn["grid"]
    identity_path = Path(args.identity) if args.identity else PROJECT_ROOT / rn["identity"]
    lake_root = Path(args.lake) if args.lake else PROJECT_ROOT / rn["lake"]
    daily_dir = Path(args.daily_lake) if args.daily_lake else PROJECT_ROOT / rn["daily_lake"]
    front_path = Path(args.front_calendar) if args.front_calendar \
        else PROJECT_ROOT / rn["front_calendar"]
    univ_path = PROJECT_ROOT / rn["universe_yaml"]
    for name, p in (("grid", grid_path), ("identity", identity_path),
                    ("front_calendar", front_path), ("daily_lake", daily_dir),
                    ("universe_yaml", univ_path)):
        if not p.exists():
            raise SystemExit(f"{name} not found: {p}")

    smoke = int(args.smoke_limit) if args.smoke_limit else 0
    n_paths = int(rn["mc"].get("smoke_n_paths", 2000)) if smoke \
        else int(rn["mc"].get("n_paths", DEFAULT_N_PATHS))
    mc_seed = int(rn["mc"]["seed"])
    horizon_days = int(rn["mc"].get("horizon_days", 30))
    substeps = int(rn["mc"].get("substeps_per_day", 4))
    r_val = float(rn["r"])
    k_sl = float(rn["geometry"]["k_sl"])
    k_tp = float(rn["geometry"]["k_tp"])
    assets = list(rn["assets"])

    if args.device:
        device = args.device
    elif smoke:
        device = "cpu"
    else:
        try:
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:  # pragma: no cover - torch is a hard dep, keep CLI sane
            device = "cpu"
    logger.info("device=%s n_paths=%d seed=%d H=%d substeps=%d r=%s",
                device, n_paths, mc_seed, horizon_days, substeps, r_val)

    f4 = pd.read_parquet(grid_path)
    keys = f4[["contract_id", "day", "atr_pct"]] \
        .drop_duplicates(subset=["contract_id", "day"]).reset_index(drop=True)
    keys["contract_id"] = keys["contract_id"].astype(str)
    keys["day"] = pd.to_datetime(keys["day"], errors="coerce").dt.normalize()
    n_keys = int(len(keys))
    if n_keys < 1000:
        raise SystemExit(f"suspicious key count {n_keys}; aborting")
    if smoke:
        keys = keys.sort_values(["contract_id", "day"], kind="stable") \
            .head(smoke).reset_index(drop=True)
        n_keys = int(len(keys))
        logger.info("smoke-limit: restricted to first %d sorted keys", n_keys)

    fam_cfg = UniverseV2Config.from_yaml(univ_path)
    keys["asset"] = keys["contract_id"].map(lambda c: family_of_secid(c, fam_cfg))
    if keys["asset"].isna().any():
        raise SystemExit("some contract_id could not be mapped to a V2 family")

    identity = pd.read_parquet(identity_path)
    front_cal = pd.read_parquet(front_path)
    daily_lake = load_daily_lake([daily_dir])
    asset_settle = _build_asset_settle(front_cal, daily_lake)
    lakes = {a: _load_lake_asset(lake_root, OPTIONS_ASSETCODE[a]) for a in assets}
    n_rows_lake = {a: int(len(df)) for a, df in lakes.items()}

    panels = _build_surface_panels(lakes, identity, asset_settle, assets, r_val)
    n_surface_days = {a: int(len(p)) for a, p in panels.items()}

    idxs, params = _align_params(keys, panels)
    logger.info("keys=%d; MC rows=%d (%d uncovered kept as NaN)",
                n_keys, len(idxs), n_keys - len(idxs))

    q = np.full((n_keys, 3), np.nan, dtype=np.float64)
    if idxs:
        res = passage_probabilities_batch(
            params, n_paths=n_paths, horizon_days=horizon_days,
            substeps_per_day=substeps, device=device, seed=mc_seed)
        for k, i in enumerate(idxs):
            q[i] = res[k]

    out = pd.DataFrame({
        "contract_id": keys["contract_id"].astype(str),
        "day": pd.to_datetime(keys["day"]).dt.normalize(),
    })
    for j, c in enumerate(RN_COLUMNS):
        out[c] = q[:, j]
    out = out.sort_values(["contract_id", "day"], kind="stable").reset_index(drop=True)
    if len(out) != n_keys:
        raise SystemExit(f"out rows {len(out)} != keys {n_keys}")

    # ---- artifacts ---------------------------------------------------------
    # Smoke NEVER touches the canonical block: it must be a throwaway scratch
    # dir, not the frozen RN/v1 (A2 MATERIAL fix: smoke overwrote the verified
    # canonical rn.parquet 2026-12-06). Full runs keep the canonical out_root.
    out_root = resolve_out_root(
        Path(args.out_root) if args.out_root else PROJECT_ROOT / rn["out_root"],
        rn["feature_set"], rn["version"],
        smoke=bool(smoke), run_id=args.run_id,
    )
    out_root.mkdir(parents=True, exist_ok=True)
    pq = out_root / "rn.parquet"
    out.to_parquet(pq, index=False)
    pq_sha = sha256_file(pq)
    config_sha = _sha256(cfg_path)

    grid_keys = out[["contract_id", "day"]].drop_duplicates()
    align = alignment_stats(out, grid_keys)
    covered = out[RN_COLUMNS].notna().any(axis=1).to_numpy()
    fam_of = dict(zip(keys["contract_id"], keys["asset"]))
    cov = coverage_by_family(out, fam_of, covered=covered)
    cov.to_csv(out_root / "coverage_by_family.csv", index=False)
    cov_json = [{"asset": r.asset, "n_rows": int(r.n_rows),
                 "n_covered": int(r.n_covered),
                 "coverage": None if pd.isna(r.coverage) else float(r.coverage)}
                for r in cov.itertuples()]

    mode_tally = _mode_tally(panels)
    run_doc = {
        "run_id": args.run_id,
        "feature_set": rn["feature_set"],
        "version": rn["version"],
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_sha": repo_git_sha(),
        "config_sha256": config_sha,
        "inputs": {
            "grid": str(grid_path), "identity": str(identity_path),
            "lake": str(lake_root), "daily_lake": str(daily_dir),
            "front_calendar": str(front_path), "universe_yaml": str(univ_path),
            "grid_sha256": sha256_file(grid_path),
            "identity_sha256": sha256_file(identity_path),
            "lake_rows_per_asset": n_rows_lake,
        },
        "mc": {
            "device": device, "n_paths": n_paths, "seed": mc_seed,
            "horizon_days": horizon_days, "substeps_per_day": substeps,
            "k_sl": k_sl, "k_tp": k_tp, "r": r_val,
        },
        "surface_modes": mode_tally,
        "n_surface_days_per_asset": n_surface_days,
        "totals": {
            "n_rows": int(len(out)),
            "n_keys": n_keys,
            "n_mc_rows": int(len(idxs)),
            "n_covered": int(covered.sum()),
            "n_columns": int(len(out.columns)),
            "n_feature_columns": int(len(RN_COLUMNS)),
        },
        "alignment": align,
        "coverage_total": cov_json[-1]["coverage"] if cov_json else None,
        "coverage_by_family": cov_json,
        "determinism": {"parquet_sha256": pq_sha, "config_sha256": config_sha},
    }
    (out_root / "run.json").write_text(
        json.dumps(run_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_root / "manifest.json").write_text(
        json.dumps({**run_doc, "artifacts": {
            "rn.parquet": {"sha256": pq_sha, "rows": int(len(out))},
            "coverage_by_family.csv": {
                "sha256": _sha256(out_root / "coverage_by_family.csv")},
            "run.json": {"sha256": sha256_file(out_root / "run.json")}}},
            ensure_ascii=False, indent=2), encoding="utf-8")

    # build summary + raw coverage/status (lift-gate verdict is the harness's job,
    # run separately via w1_lift_harness.py --block rn.parquet --block-name RN).
    reports = PROJECT_ROOT / rn["reports_root"]
    reports.mkdir(parents=True, exist_ok=True)
    summary = {**run_doc,
               "note": "build summary; lift-gate verdict produced separately by "
                       "scripts/w1_lift_harness.py --block rn.parquet --block-name RN"}
    (reports / f"rn-build-{args.run_id}.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    status = {
        "run_id": args.run_id, "block": "RN", "n_rows": n_keys,
        "n_contracts": int(keys["contract_id"].nunique()),
        "coverage_total": cov_json[-1]["coverage"] if cov_json else None,
        "coverage_by_family": cov_json,
        "parquet_sha256": pq_sha,
        "note": "raw coverage/status only; lift-gate verdict is produced by "
                "scripts/w1_lift_harness.py --block rn.parquet --block-name RN",
    }
    (reports / f"w1-RN-{args.run_id}.json").write_text(
        json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [f"# W1 RN block -- raw risk-neutral-passage coverage ({args.run_id})",
             "",
             f"- rows: {n_keys}  contracts: {status['n_contracts']}  "
             f"sha: {pq_sha[:16]}...",
             f"- coverage TOTAL: {status['coverage_total']:.4f}"
             if status["coverage_total"] is not None else "- coverage TOTAL: n/a"]
    lines.append("")
    lines.append("| asset | n_rows | n_covered | coverage |")
    lines.append("|---|---|---|---|")
    for r in cov_json:
        lines.append(
            f"| {r['asset']} | {r['n_rows']} | {r['n_covered']} | "
            f"{r['coverage']:.4f}" if r["coverage"] is not None else
            f"| {r['asset']} | {r['n_rows']} | {r['n_covered']} | n/a |")
    (reports / f"w1-RN-{args.run_id}.md").write_text("\n".join(lines), encoding="utf-8")

    print("=" * 70)
    print(f"RN q_rn block  run_id={args.run_id}  version={rn['version']}")
    print(f"  grid : {len(f4)} rows -> {n_keys} keys, 0 drop")
    print(f"  MC   : device={device} n_paths={n_paths} seed={mc_seed} "
          f"rows={len(idxs)}")
    print(f"  modes : {mode_tally}")
    print(f"  coverage TOTAL: {cov_json[-1]['coverage']:.4f}"
          if cov_json else "  coverage: n/a")
    print(f"  parquet: {pq} (sha {pq_sha[:12]}...)")
    print("=" * 70)
    return 0


def _mode_tally(panels: dict[str, pd.DataFrame]) -> dict[str, int]:
    tally: dict[str, int] = {}
    for asset, panel in panels.items():
        if len(panel) == 0:
            continue
        for mode, cnt in panel["mode"].value_counts(dropna=True).items():
            tally[str(mode)] = tally.get(str(mode), 0) + int(cnt)
    return tally


if __name__ == "__main__":
    sys.exit(main())
