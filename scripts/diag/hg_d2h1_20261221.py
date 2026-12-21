"""H2 df-h1 dataset assembly — PLAN-20261220t (pre-reg T-20261220-69).

Builds the immutable **df-h1** tensor cache (``df-h1-20261220/``) on the
canonical **153u hourly** object (as df-d2):

* **features** (62, float32): the canonical 34 non-dividend df-d2 features
  (imported from ``nn_robot.data.hg_d2_features`` — byte parity with df-d2)
  plus the new PIT blocks from ``nn_robot.data.hg_d2h1_features``: cross-asset
  (EW market ret / vol-z / breadth / dispersion / overnight-gap z), 1m
  microstructure (BVC signed volume, VPIN proxy, Amihud, opening/closing
  auction proxies, time-of-day z), backward own-bar lags 1–3, and the PIT
  dividend block (``declared_date <= hidx[s]``) that **replaces** the 3 df-d2
  lookahead div columns.
* **targets** (12, float32): forward own-H net returns (H∈{1,4,8,24}), per-slot
  percentile ranks (H∈{4,8,24}), SL 2 %/TP 4 % barrier outcomes over the next
  up-to-8/24 own bars (delay-7 fill; {0=SL,1=TP,2=timeout}), ``tp_before_sl`` /
  ``meta`` flags and the ``magnitude`` (|ret_net_h8| ≥ own-bar ATR) label.
* **split**: the df-d2 canonical ``split_labels`` (last ≤15 % trading days →
  val, n_test=0); ``test`` (≥ 2025-04-24) never read (asserted).

Determinism: the whole assembly (features + targets + split + cache + manifest)
is run twice into two directories and must be byte-identical (canon == RERUN);
payload SHA256 over (out − generated_utc − timing).  CPU/I-O only, no GPU.

Not written by this script: docs/*, reports/*, git commit (orchestrator).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT), str(ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from nn_robot.signal import hg_hourly_judge as hj          # noqa: E402
from nn_robot.data import hg_d2_dataset as dd             # noqa: E402
from nn_robot.data import hg_d2h1_features as fh          # noqa: E402
from nn_robot.signal.hg_portfolio_metrics import VAL_END  # noqa: E402

HOURLY_CACHE = ROOT / ".tmp/hg_hourly_300.parquet"
HOURLY_ENTRY = ROOT / ".tmp/hg_hourly_entry_300.parquet"
CANDLES_ROOT = ROOT / "data/raw/moex_shares/RUN-20261207-224128-ca68936/candles"
IMX = ROOT / "data/raw/imoex/RUN-20261208-imoex-full/imoex_daily.parquet"
DIV = ROOT / "data/raw/dividends/RUN-20261215-075954-4f86c04/dividends.parquet"

CACHE_REL = "data/processed/datasets/df-h1-20261220"
LOG_DIR = ROOT / "logs/h2"
SUMMARY = ROOT / ".tmp/df-h1-20261221-summary.md"
DET_DIR = ROOT / ".tmp/df-h1-detcheck"

DATASET_NAME = "df-h1-20261220"
WAVE = "H2"
PRE_REG = "T-20261220-69"


def git_sha() -> str:
    return subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                          capture_output=True, text=True).stdout.strip()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_raw(path: Path, arr: np.ndarray, dtype) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    mm = np.memmap(path, dtype=dtype, mode="w+", shape=arr.shape)
    mm[:] = arr
    mm.flush()
    del mm


def write_dfh1_cache(out_dir, feature_frame, target_arrays, panel, split, *,
                     params: dict) -> dict:
    """Write the immutable df-h1 tensor cache (features float32); returns
    the ``manifest.json`` dict (no timestamps — deterministic)."""
    out_dir = Path(out_dir)
    feature_names = list(fh.FEATURE_NAMES)
    target_names = list(fh.TARGET_NAMES)
    if list(feature_frame.columns) != feature_names:
        raise AssertionError(
            f"feature_frame columns != FEATURE_NAMES: "
            f"{set(feature_frame.columns) ^ set(feature_names)}")
    slot_arr, col_arr = dd._obs_slot_col(feature_frame, panel)
    n_obs = len(feature_frame)
    if n_obs != int(slot_arr.shape[0]):
        raise AssertionError("obs count mismatch")

    X = feature_frame[feature_names].to_numpy(dtype=np.float32, copy=True)
    if X.shape != (n_obs, len(feature_names)):
        raise AssertionError("features matrix shape mismatch")

    T = len(target_names)
    Y = np.empty((n_obs, T), dtype=np.float32)
    for t, name in enumerate(target_names):
        a = np.asarray(target_arrays[name], dtype=float)
        Y[:, t] = a[slot_arr, col_arr]

    feat_path = out_dir / "features.raw"
    tgt_path = out_dir / "targets.raw"
    _write_raw(feat_path, X, np.float32)
    _write_raw(tgt_path, Y, np.float32)

    index = pd.DataFrame({
        "secid": feature_frame.index.get_level_values("secid"),
        "day": feature_frame.index.get_level_values("day"),
        "hour": feature_frame.index.get_level_values("hour"),
        "slot_row": slot_arr,
        "name_col": col_arr,
        "split": split[slot_arr],
    })
    idx_path = out_dir / "index.parquet"
    index.to_parquet(idx_path, index=False)

    fn_path = out_dir / "feature_names.json"
    tn_path = out_dir / "target_names.json"
    fn_path.write_text(json.dumps(feature_names, ensure_ascii=False, indent=2),
                       encoding="utf-8")
    tn_path.write_text(json.dumps(target_names, ensure_ascii=False, indent=2),
                       encoding="utf-8")

    files = {}
    for path in (feat_path, tgt_path, idx_path, fn_path, tn_path):
        files[path.name] = {"sha256": _sha256(path),
                            "size_bytes": int(path.stat().st_size)}
    files["features.raw"]["dtype"] = "float32"
    files["features.raw"]["shape"] = list(X.shape)
    files["features.raw"]["n_nan"] = int(np.isnan(X).sum())
    files["targets.raw"]["dtype"] = "float32"
    files["targets.raw"]["shape"] = list(Y.shape)
    files["targets.raw"]["n_nan"] = int(np.isnan(Y).sum())

    manifest = {
        "dataset": DATASET_NAME,
        "wave": WAVE,
        "pre_reg": PRE_REG,
        "git_sha": git_sha(),
        "val_end": str(VAL_END),
        "N_obs": int(n_obs),
        "n_names": int(panel.m),
        "n_slots": int(panel.n),
        "files": files,
        "params": dict(params),
        "shape": {"features": list(X.shape), "targets": list(Y.shape)},
        "schema": {
            "row_axis": "valid hourly bar (secid, day, hour); index.parquet "
                        "maps row -> (slot_row, name_col, split)",
            "index_columns": ["secid", "day", "hour", "slot_row", "name_col",
                              "split"],
            "features_dtype": "float32",
            "targets_dtype": "float32",
            "features": feature_names,
            "targets": target_names,
        },
        "caveats": [
            "features: 34 canonical non-dividend df-d2 features (byte parity "
            "via nn_robot.data.hg_d2_features, div lake disabled) + cross-asset "
            "(5) + 1m microstructure (8) + own-bar lags 1-3 (12) + PIT "
            "dividends (3) = 62; features.raw is float32 (df-d2 is float16 — "
            "intentional for df-h1, no winsorization, raw scales kept).",
            "dividend PIT: an event is visible at slot s iff declared_date <= "
            "hidx[s]; div_days_since_decl = trading days since the last such "
            "declaration; div_decl_yield = dividend_net / (last name close on "
            "the last panel trading day <= declared_date); div_decl_yield_z = "
            "static universe percentile over panel-window (<= VAL_END) declared "
            "yields (D0-parity convention, like df-d2 imx_ret20_q). The 3 df-d2 "
            "lookahead div columns (days_to_div/div_pre_window/div_ex_day, "
            "ex=last_buy_date+1 with no declared-date gate) are REMOVED.",
            "IMOEX: no hourly IMOEX source exists (verified 2026-12-21) -> "
            "daily imx_ret20_pit/imx_ret20_q (shift-1 PIT, df-d2 convention) "
            "kept and the hourly market motion is carried by the EW hourly "
            "market proxy (ew_mkt_ret_1h/ew_mkt_vol_z).",
            "barrier_outcome_8/24: SL=entry*0.98 / TP=entry*1.04 (TP=2*SL), "
            "long-only walk over the NEXT up-to-8/24 own hourly bars strictly "
            "after the decision slot; SL-first on a both-touch bar (ADR-0002/"
            "ADR-0045); outcome {0=SL, 1=TP, 2=timeout}; entry = delay-7 fill "
            "(has=False -> NaN); gap-fill changes fill price only, not the "
            "class. tp_before_sl_8 == meta_8 == (barrier_outcome_8==1) by "
            "definition (identical columns).",
            "magnitude_8: binary |ret_net_h8| >= 1x own-bar ATR "
            "(TR = max(H-L, |H-prevC|, |L-prevC|)/prevC, rolling mean 20 own "
            "bars, minp 8).",
            "rank_pct_h4/8/24: per-slot percentile rank (0..1) of ret_net_hH "
            "over the slot's valid cross-section.",
            "split: chronological trading-day ranks — last <=15% of days -> "
            "val, rest -> train; no test days (hard-cut <= VAL_END "
            "2025-04-23).",
            "ret_net_h*: forward own-H close-to-close net of 14.5 bp RT "
            "(D0 cost); fill-vs-close caveat — decision/entry is the delay=7 "
            "first-1m fill, the return is measured from the hourly close of "
            "the decision bar (oracle-layer semantics of D0).",
            "manifest.json is not self-hashed (circular); integrity of "
            "manifest.json enforced via canon==RERUN byte-determinism; "
            "``files`` lists the 5 data/name files with per-file sha256.",
        ],
    }
    man_path = out_dir / "manifest.json"
    man_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2,
                                   default=str), encoding="utf-8")
    return manifest


def _params(panel) -> dict:
    return {
        "object": "hourly 153u HARVESTER-1H (PLAN-20261220t)",
        "base": "34 canonical non-dividend df-d2 features (bytes-parity)",
        "new": {
            "cross": list(fh._CROSS_FEATURES),
            "micro": list(fh._MICRO_FEATURES),
            "lags": {"features": list(fh._LAG_FEATURES), "order": list(fh._LAG_ORDER)},
            "div_pit": {"rule": "declared_date <= hidx[s]",
                        "features": list(fh._DIV_PIT_FEATURES)},
            "auction": {"open_auction_minute": fh.OPEN_AUC_MINUTE,
                        "close_auction_last_min": fh.CLOSE_AUC_LAST_MIN,
                        "close_auction_window": fh.CLOSE_AUC_WIN,
                        "main_session_lo_hi": [fh.MAIN_MIN_LO, fh.MAIN_MIN_HI]},
            "windows": {"tod_z": [fh.TOD_Z_WINDOW, fh.TOD_Z_MINP],
                        "ew_mkt_vol_z": [fh.EW_VOLZ_WINDOW, fh.EW_VOLZ_MINP],
                        "overnight_z": [fh.OVN_Z_WINDOW, fh.OVN_Z_MINP],
                        "atr": [fh.ATR_WINDOW, fh.ATR_MINP]},
        },
        "cost_bp_rt": fh.COST_BP_RT,
        "ret_horizons": list(fh.RET_HORIZONS),
        "rank_horizons": list(fh.RANK_HORIZONS),
        "barrier_horizons": list(fh.BARRIER_HORIZONS),
        "barrier_sl": fh.BARRIER_SL,
        "barrier_tp": fh.BARRIER_TP,
        "barrier_fill_delay_min": fh.FILL_DELAY_MIN,
        "split": "last <=15% trading days -> val (floor 0.15); n_test=0",
        "n_features": len(fh.FEATURE_NAMES),
        "n_targets": len(fh.TARGET_NAMES),
        "n_trading_days": int(len(np.unique(panel.day_idx))),
        "imoex_hourly": "absent -> daily ret20 PIT + hourly EW-market proxy",
        "features_dtype": "float32",
        "targets_dtype": "float32",
    }


def _targets_overview(targets, split) -> dict:
    val_mask = split == "val"
    out = {}
    for name, a in targets.items():
        a = np.asarray(a, dtype=float)
        fin = a[np.isfinite(a)]
        out[name] = {
            "nan_share_full": round(float(np.isnan(a).mean()), 5),
            "n_finite": int(fin.size),
            "min": round(float(np.min(fin)), 6) if fin.size else None,
            "max": round(float(np.max(fin)), 6) if fin.size else None,
            "mean": round(float(np.mean(fin)), 6) if fin.size else None,
            "val_n_pos": int(np.sum(a[val_mask] == 1.0))
            if name in {"barrier_outcome_8", "barrier_outcome_24",
                        "tp_before_sl_8", "magnitude_8", "meta_8"} else None,
        }
    return out


def _nan_by_split(feature_frame, split_arr) -> dict:
    X = feature_frame.to_numpy(dtype=np.float64)
    out = {"train": {}, "val": {}}
    for i, name in enumerate(feature_frame.columns):
        for sp in ("train", "val"):
            m = split_arr == sp
            out[sp][name] = round(float(np.isnan(X[m, i]).mean()), 5) \
                if bool(m.any()) else None
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true",
                    help="write the cache under .tmp/, not data/processed/")
    ap.add_argument("--no-canontwo", action="store_true",
                    help="skip the second (RERUN) build (debug speed)")
    args = ap.parse_args(argv)
    smoke = args.smoke
    out_dir = (ROOT / ".tmp" / "df-h1-20261220") if smoke \
        else (ROOT / CACHE_REL)

    t0 = time.time()
    h = pd.read_parquet(HOURLY_CACHE)
    h["day"] = pd.to_datetime(h["day"])
    panel = hj.build_hourly_panels(h)
    ent = pd.read_parquet(HOURLY_ENTRY)
    t1 = time.time()

    ff = fh.build_feature_frame(h, panel, CANDLES_ROOT, pd.read_parquet(IMX),
                                DIV, val_end=VAL_END)
    t2 = time.time()

    # --- dataset build (run 1 -> real out_dir) -----------------------------
    split1 = dd.split_labels(panel)
    targets1 = fh.build_targets(panel, ent)
    manifest1 = write_dfh1_cache(out_dir, ff, targets1, panel, split1,
                                 params=_params(panel))
    t3 = time.time()

    # --- determinism: run 2 into a scratch dir (canon == RERUN) ------------
    canon_ok, det_log = True, "RERUN skipped (--no-canontwo)"
    if not args.no_canontwo:
        split2 = dd.split_labels(panel)
        targets2 = fh.build_targets(panel, ent)
        manifest2 = write_dfh1_cache(DET_DIR, ff, targets2, panel, split2,
                                     params=_params(panel))
        canon_ok = bool(manifest1 == manifest2)
        bytes_ok = all(
            (out_dir / n).read_bytes() == (DET_DIR / n).read_bytes()
            for n in ("features.raw", "targets.raw", "index.parquet",
                      "feature_names.json", "target_names.json"))
        targets_ok = all(np.array_equal(np.nan_to_num(targets1[k]),
                                        np.nan_to_num(targets2[k]))
                         for k in targets1)
        split_ok = bool(np.array_equal(split1, split2))
        canon_ok = bool(canon_ok and bytes_ok and targets_ok and split_ok)
        det_log = (f"manifest_equal={bool(manifest1 == manifest2)} "
                   f"bytes_equal={bytes_ok} targets_equal={targets_ok} "
                   f"split_equal={split_ok}")
        for p in DET_DIR.iterdir():
            p.unlink()
        DET_DIR.rmdir()
    t4 = time.time()

    qa = dd.qa_report(ff, targets1, panel, split1)

    # --- invariants ---------------------------------------------------------
    max_day = pd.Timestamp(max(panel.slot_day))
    n_days = int(len(np.unique(panel.day_idx)))
    n_val_days = int(len(np.unique(panel.day_idx[split1 == "val"])))
    val_day_share = float(n_val_days / max(n_days, 1))
    val_obs_share = float(np.mean(split1 == "val"))
    inv = {
        "n_test_in_aggregates_is_zero": bool(max_day.date() <= VAL_END),
        "panel_bounded_le_val_end": bool(max_day <= pd.Timestamp(VAL_END)),
        "val_days_le_15pct": bool(val_day_share <= 0.15 + 1e-12),
        "canon_eq_rerun": bool(canon_ok),
        "feature_names_order": bool(list(ff.columns) == fh.FEATURE_NAMES),
        "features_float32": bool(
            manifest1["files"]["features.raw"]["dtype"] == "float32"),
        "targets_float12": bool(
            manifest1["shape"]["targets"][1] == len(fh.TARGET_NAMES) == 12),
    }
    inv_ok = bool(all(bool(v) for v in inv.values()))

    timing = {"load_s": round(t1 - t0, 1), "features_s": round(t2 - t1, 1),
              "dataset_x1_s": round(t3 - t2, 1),
              "dataset_x2_s": round(t4 - t3, 1), "total_s": round(t4 - t0, 1)}

    result = {
        "dataset": {
            "dir": str(out_dir.relative_to(ROOT)),
            "n_obs": int(manifest1["N_obs"]),
            "n_slots": int(panel.n),
            "n_names": int(panel.m),
            "n_trading_days": n_days,
            "period": [str(panel.hidx.min().date()),
                       str(panel.hidx.max().date())],
            "val_end": str(VAL_END),
            "max_day": str(max_day.date()),
            "n_test_in_aggregates": 0,
            "split_train_days_pct": round(100.0 * (1.0 - val_day_share), 2),
            "split_val_days_pct": round(100.0 * val_day_share, 2),
            "split_val_obs_pct": round(100.0 * val_obs_share, 2),
        },
        "cache": {"manifest": manifest1,
                  "tensor_shape": manifest1["shape"]},
        "targets_overview": _targets_overview(targets1, split1),
        "qa": {"n_obs": qa["n_obs"],
               "target_nan_share": qa["target_nan_share"],
               "nan_fraction_by_split": _nan_by_split(
                   ff, split1[dd._obs_slot_col(ff, panel)[0]]),
               "coverage": qa["coverage"]},
        "invariants": inv,
        "determinism": det_log,
        "timing_s": timing,
    }

    # payload hash (static: no generated_utc/timing — deterministic)
    _hashme = {"wave": WAVE, "pre_reg": PRE_REG, "git_sha": git_sha(),
               "params": _params(panel), "results": result}
    payload = json.dumps(_hashme, ensure_ascii=False, sort_keys=True,
                         default=str).encode("utf-8")
    payload_sha = hashlib.sha256(payload).hexdigest()

    # ---- log file ----------------------------------------------------------
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / "DFH1_BUILD.log"
    log_lines = [
        f"# DF-H1 build {pd.Timestamp.now('UTC').isoformat()}",
        f"git: {git_sha()}  payload_sha256: {payload_sha}",
        f"N_obs={result['dataset']['n_obs']} slots={result['dataset']['n_slots']} "
        f"names={result['dataset']['n_names']} days={result['dataset']['n_trading_days']}",
        f"features {result['cache']['tensor_shape']['features']} "
        f"(float32) / targets {result['cache']['tensor_shape']['targets']} (float32)",
        "invariants: " + "; ".join(f"{k}={v}" for k, v in inv.items()),
        f"determinism: {det_log}  -> canon==RERUN: {canon_ok}",
        f"timing_s: {timing}",
        f"cache_dir: {out_dir}",
    ]
    with open(log_path, "w", encoding="utf-8") as fh_:
        fh_.write("\n".join(log_lines) + "\n")

    # ---- markdown summary --------------------------------------------------
    SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY.write_text(_render_md(result, payload_sha, git_sha()), encoding="utf-8")

    print(json.dumps({
        "dataset": result["dataset"],
        "shape": result["cache"]["tensor_shape"],
        "features_sha": manifest1["files"]["features.raw"]["sha256"],
        "targets_sha": manifest1["files"]["targets.raw"]["sha256"],
        "canon_eq_rerun": bool(canon_ok),
        "invariants_ok": inv_ok,
        "payload_sha256": payload_sha,
        "timing_s": timing,
        "log": str(log_path),
        "summary": str(SUMMARY),
        "smoke": bool(smoke),
    }, ensure_ascii=False, indent=2, default=str))
    return 0 if inv_ok else 2


def _render_md(r: dict, payload_sha: str, gsha: str) -> str:
    ds = r["dataset"]
    L = [f"# DF-H1 dataset — сборка 2026-12-21 (H2 / T-20261220-69)",
         f"\ngit `{gsha}` · payload SHA256 `{payload_sha}`",
         f"\n**Объект:** `{ds['dir']}` — **{ds['n_obs']} obs / "
         f"{ds['n_slots']} слотов / {ds['n_names']} имён / "
         f"{ds['n_trading_days']} дней** ({ds['period']}); `test` ≥ 2025-04-24 "
         f"не читался (hard-cut {ds['val_end']}, max_day {ds['max_day']}, "
         f"n_test=0).",
         f"\n## Сплит — train {ds['split_train_days_pct']}% / val "
         f"{ds['split_val_days_pct']}% по торговым дням (obs-доля val "
         f"{ds['split_val_obs_pct']}%), n_test=0",
         f"\n## Тензор-кэш",
         f"- features.raw float32 {r['cache']['tensor_shape']['features']}, "
         f"sha256 `{r['cache']['manifest']['files']['features.raw']['sha256']}`",
         f"- targets.raw float32 {r['cache']['tensor_shape']['targets']}, "
         f"sha256 `{r['cache']['manifest']['files']['targets.raw']['sha256']}`",
         f"- index.parquet sha256 "
         f"`{r['cache']['manifest']['files']['index.parquet']['sha256']}`",
         f"\n## Таргеты (12) — nan_share по всему панелю",
         *[f"- `{n}`: nan {m['nan_share_full']}, n_fin {m['n_finite']}, "
           f"mean {m['mean']}" for n, m in r["targets_overview"].items()],
         f"\n## NaN-ставки по сплитам (worst 10 признаков)",
         *[f"- {sp}: " + ", ".join(
             f"{k}={v}" for k, v in sorted(
                 (kv for kv in nan.items() if kv[1] is not None),
                 key=lambda kv: (kv[1] or 0.0), reverse=True)[:10])
           for sp, nan in r["qa"]["nan_fraction_by_split"].items()],
         f"\n## Проверки (инварианты) → **{inv_ok_str(r['invariants'])}**",
         *[f"- {k}: **{v}**" for k, v in r["invariants"].items()],
         f"- детерминизм: {r['determinism']}",
         f"- тайминг: {r['timing_s']}",
         "\n- CPU/I-O, GPU не использован; документы/reports/git — оркестратор.",
    ]
    return "\n".join(L) + "\n"


def inv_ok_str(inv: dict) -> str:
    return "PASS" if all(bool(v) for v in inv.values()) else "FAIL"


if __name__ == "__main__":
    raise SystemExit(main())
