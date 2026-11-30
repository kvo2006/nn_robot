"""Run the event-driven backtest (step 7) over a frozen labels run.

Reads ``data/processed/labels/<run_id>/<side>/<SECID>.parquet`` (frozen
triple-barrier labels = ground-truth fills, ADR-0011), per-contract parameters
from ``configs/contracts.yaml`` and engine config from ``configs/backtest.yaml``
(+ ``risk.yaml``/``costs.yaml`` via the modules). Runs the requested
deterministic baselines (always_long / momentum / random_entries luck-control),
evaluates metrics + cost stress, and writes:

    reports/backtest/<run_id>/<side>/<baseline>.json
    reports/backtest/<run_id>/<side>/<baseline>.md
    reports/backtest/<run_id>/<side>/manifest.json

Usage:
    .\\scripts\\run.ps1 scripts\\backtest.py --run-id RUN-... --side long
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd
import yaml

from nn_robot.backtest.baselines import (
    always_long_mask,
    momentum_mask,
    random_entries_mask,
    select_daily_candidates,
)
from nn_robot.backtest.engine import BacktestConfig, BacktestEngine, BacktestResult
from nn_robot.backtest.metrics import segment_metrics
from nn_robot.backtest.reports import build_report_json, render_markdown
from nn_robot.backtest.stress import cost_sensitivity
from nn_robot.data.transport import PROJECT_ROOT

logger = logging.getLogger("backtest")

LABELS_DEFAULT = PROJECT_ROOT / "data" / "processed" / "labels"
DAILY_DEFAULT = PROJECT_ROOT / "data" / "raw" / "moex_iss"
REPORTS_DIR_DEFAULT = PROJECT_ROOT / "reports" / "backtest"
BACKTEST_YAML = PROJECT_ROOT / "configs" / "backtest.yaml"
CONTRACTS_YAML = PROJECT_ROOT / "configs" / "contracts.yaml"

DEFAULT_RUN_ID = "RUN-20261128-211210-3fe426b"
BASELINES = ("always_long", "momentum", "random")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Event-driven backtest over frozen labels (step 7)."
    )
    parser.add_argument("--run-id", default=DEFAULT_RUN_ID)
    parser.add_argument("--side", default="long", choices=["long", "short"])
    parser.add_argument(
        "--baselines", default=",".join(BASELINES),
        help="comma-separated subset of always_long,momentum,random",
    )
    parser.add_argument("--labels-dir", default=None, type=Path)
    parser.add_argument("--daily-root", default=None, type=Path)
    parser.add_argument("--reports-dir", default=None, type=Path)
    parser.add_argument("--config", default=None, type=Path,
                        help="backtest.yaml override")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _git_sha() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True, timeout=10,
        )
        return out.stdout.strip()
    except Exception:
        return "unknown"


def load_labels(labels_root: Path, run_id: str, side: str) -> tuple[pd.DataFrame, str]:
    """Concatenate per-contract frozen label parquets; return (df, manifest sha).

    A missing contract directory is a hard error (labels are frozen); only
    later secid-level runtime drops carry a warning.
    """
    d = labels_root / run_id / side
    if not d.is_dir():
        raise FileNotFoundError(f"labels dir not found: {d}")
    manifest_path = d / "manifest.json"
    manifest_sha = (
        _sha256_bytes(manifest_path.read_bytes())
        if manifest_path.exists() else "missing"
    )
    frames = [pd.read_parquet(p) for p in sorted(d.glob("*.parquet"))]
    if not frames:
        raise FileNotFoundError(f"no label parquets under {d}")
    df = pd.concat(frames, ignore_index=True)
    logger.info("loaded %d label rows for %d secids (%s, side=%s)",
                len(df), len(frames), run_id, side)
    return df, manifest_sha


def load_contracts_meta(path: Path) -> dict[str, dict]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))["contracts"]
    out: dict[str, dict] = {}
    for secid, v in raw.items():
        out[secid] = {
            "money_per_point": float(v["money_per_point"]),
            "cluster": str(v["cluster"]),
            "additional_list": bool(v["additional_list"]),
            "buy_sell_fee": float(v["buy_sell_fee"]),
            "go": float(v["go"]),
        }
    return out


def load_daily_closes(
    daily_root: Path, run_id: str, secids: list[str],
) -> dict[str, pd.Series]:
    """Point-in-time daily close history per secid (TRADEDATE-indexed)."""
    out: dict[str, pd.Series] = {}
    for secid in secids:
        p = daily_root / "daily" / run_id / f"{secid}.parquet"
        if not p.exists():
            logger.warning("no daily history for %s -- momentum no-signal", secid)
            continue
        d = pd.read_parquet(p)
        d = d[d["CLOSE"].notna()][["TRADEDATE", "CLOSE"]].copy()
        out[secid] = pd.Series(
            d["CLOSE"].to_numpy(dtype=float),
            index=pd.to_datetime(d["TRADEDATE"], utc=True),
        )
    return out


def _mask_for(policy: str, daily_candidates: pd.DataFrame,
              bt_cfg: dict, daily_closes: dict[str, pd.Series],
              seed: int) -> object:
    """Deterministic boolean mask for one policy over daily candidates."""
    if policy == "always_long":
        return always_long_mask(daily_candidates)
    if policy == "momentum":
        m = bt_cfg.get("momentum", {})
        return momentum_mask(
            daily_candidates, daily_closes,
            lookback=int(m.get("lookback_trading_days", 5)),
            threshold=float(m.get("threshold", 0.0)),
        )
    if policy == "random":
        r = bt_cfg.get("random_entries", {})
        return random_entries_mask(
            daily_candidates, fraction=float(r.get("fraction", 0.10)), seed=seed,
        )
    raise ValueError(f"unknown baseline {policy!r}")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    labels_root = args.labels_dir or LABELS_DEFAULT
    daily_root = args.daily_root or DAILY_DEFAULT
    reports_dir = args.reports_dir or REPORTS_DIR_DEFAULT
    cfg_path = args.config or BACKTEST_YAML

    cfg = BacktestConfig.from_yaml(cfg_path)
    contracts_meta = load_contracts_meta(CONTRACTS_YAML)
    labels, manifest_sha = load_labels(labels_root, args.run_id, args.side)

    # Only secids present in contracts.yaml can trade; anything else would be
    # missing money/GO metadata and must not silently enter the engine.
    known_secids = sorted(set(labels["secid"].unique()) & set(contracts_meta))
    orphan = sorted(set(labels["secid"].unique()) - set(contracts_meta))
    if orphan:
        logger.warning("dropping label rows without contracts.yaml entry: %s", orphan)
    if not known_secids:
        logger.error("no candidate secid has a contracts.yaml entry")
        return 2
    labels = labels[labels["secid"].isin(known_secids)].reset_index(drop=True)

    daily_closes = load_daily_closes(daily_root, args.run_id, known_secids)
    all_t0 = labels["t0"]

    daily_candidates = select_daily_candidates(
        labels,
        time_utc=cfg.decision_time_utc,
        window_utc_min=cfg.window_utc_min,
    )
    logger.info("daily candidates: %d of %d label rows",
                len(daily_candidates), len(labels))

    engine = BacktestEngine(config=cfg)
    cfg_sha = _sha256_bytes(cfg_path.read_bytes() + CONTRACTS_YAML.read_bytes())
    git_sha = _git_sha()

    bt_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))["backtest"]["baselines"]
    chosen = [b for b in re.split(r"[\s,;]+", args.baselines) if b]
    bad = [b for b in chosen if b not in BASELINES]
    if not chosen or bad:
        logger.error("unknown baselines: %s", bad or args.baselines)
        return 2

    manifest = {
        "run_id": args.run_id,
        "side": args.side,
        "git_sha": git_sha,
        "labels_manifest_sha256": manifest_sha,
        "config_sha256": cfg_sha,
        "config": cfg.model_dump(),
        "baselines": chosen,
    }

    import nn_robot.backtest as _bt
    module_versions = {
        "nn_robot.backtest": getattr(_bt, "__version__", "?"),
    }
    for _mod_name, _mod in (
        ("costs", "src/nn_robot/backtest/costs.py"),
        ("engine", "src/nn_robot/backtest/engine.py"),
        ("metrics", "src/nn_robot/backtest/metrics.py"),
        ("stress", "src/nn_robot/backtest/stress.py"),
        ("baselines", "src/nn_robot/backtest/baselines.py"),
        ("reports", "src/nn_robot/backtest/reports.py"),
    ):
        _p = PROJECT_ROOT / _mod
        module_versions[f"nn_robot.backtest.{_mod_name}"] = (
            _sha256_bytes(_p.read_bytes()) if _p.exists() else "missing"
        )

    out_dir = reports_dir / args.run_id / args.side
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    for policy in chosen:
        if policy == "random":
            seeds = [int(s) for s in bt_cfg.get("random_entries", {}).get("seeds", [0])]
        else:
            seeds = [-1]
        for seed in seeds:
            mask = _mask_for(policy, daily_candidates, bt_cfg, daily_closes, seed)
            result = engine.run(daily_candidates[mask], contracts_meta)
            overall, by_segment, purged = segment_metrics(
                result.trades, all_t0, equity=cfg.equity_rub
            )
            stress = cost_sensitivity(result.trades)
            report = build_report_json(
                result, policy, overall, by_segment, stress,
                config_sha=cfg_sha, git_sha=git_sha,
                seed=seed if seed >= 0 else None,
                labels_sha=manifest_sha,
                module_versions=module_versions,
            )
            md = render_markdown(report)
            suffix = f"_seed{seed}" if seed >= 0 else ""
            base = policy + suffix
            (out_dir / f"{base}.json").write_text(
                json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            (out_dir / f"{base}.md").write_text(md, encoding="utf-8")
            logger.info(
                "%s: n_trades=%d hit=%.4f wilson_lb=%.4f PF_net=%.3f "
                "expectancy_R=%.3f purged=%d skips=%s",
                base, overall["n_trades"], overall["hit_rate"],
                overall["wilson_lb_95"], overall["profit_factor_net"],
                overall["expectancy_r"], purged,
                report["counts"]["n_skips_by_reason"],
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
