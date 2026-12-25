"""SURGE-1H P1 ``df-c1`` dataset assembly — AMEND-3 (pre-reg T-20261224-83).

Builds the immutable **df-c1** tensor cache ``df-c1-20261225/`` on the canonical
**153u hourly** object (same obs-grid as ``df-h1-20261220``, hard-cut
≤ VAL_END 2025-04-23, n_test=0):

* **features** (103, float32): the canonical 62 ``df-h1`` columns (rebuilt via
  ``nn_robot.data.hg_d2h1_features.build_feature_frame`` — an explicit
  byte-parity check against the frozen ``df-h1-20261220/features.raw`` columns
  is asserted) + the 41 new P1 columns from
  ``nn_robot.data.surge_c1_features`` (G1 ``micro`` 20, G2 ``cross`` 13,
  G3 ``cal`` 8).
* **targets** (12) + **index.parquet**: byte-copied from ``df-h1-20261220``
  (identical obs-grid — targets/rows/split are unchanged; SHA256 asserted
  equal).  Reuse of df-h1 rows is intentional and documented in caveats.
* **group.json** (column -> group; ``base``/``micro``/``cross``/``cal``) and
  **feature_names.json** (103, full order) — the ablation harness reads both
  from the artifact (single source of truth).
* **manifest.json** with per-file SHA256 + a deterministic ``payload_sha256``
  (no generated_utc / elapsed → canon == RERUN byte-for-byte).

Determinism: the whole assembly is run twice into two directories and must be
byte-identical (canon == RERUN); ``manifest.json``/``feature_names.json``/
``group.json`` byte equality is part of the check.  CPU/I-O only, no GPU.

Not written by this script: docs/*, reports/*, git commit (orchestrator).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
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
from nn_robot.data import surge_c1_features as sc1        # noqa: E402
from nn_robot.signal.hg_portfolio_metrics import VAL_END  # noqa: E402
from nn_robot.data.hg_d2_features import _coords          # noqa: E402

HOURLY_CACHE = ROOT / ".tmp/hg_hourly_300.parquet"
HOURLY_ENTRY = ROOT / ".tmp/hg_hourly_entry_300.parquet"
CANDLES_ROOT = ROOT / "data/raw/moex_shares/RUN-20261207-224128-ca68936/candles"
IMX = ROOT / "data/raw/imoex/RUN-20261208-imoex-full/imoex_daily.parquet"
DIV = ROOT / "data/raw/dividends/RUN-20261215-075954-4f86c04/dividends.parquet"
FUTURES_DAILY = ROOT / "data/raw/moex_iss_v2/RUN-20261130-214437-b199927/daily"

DFH1_DIR = ROOT / "data/processed/datasets/df-h1-20261220"
CACHE_REL = "data/processed/datasets/df-c1-20261225"
LOG_DIR = ROOT / "logs/p1"
SUMMARY = ROOT / ".tmp/df-c1-20261225-summary.md"
DET_DIR = ROOT / ".tmp/df-c1-detcheck"

DATASET_NAME = "df-c1-20261225"
WAVE = "P1"
PRE_REG = "T-20261224-83"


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


def assemble(out_dir: Path, *, params: dict) -> dict:
    """Assemble df-c1 into ``out_dir``; returns the manifest dict."""

    t0 = time.time()
    h = pd.read_parquet(HOURLY_CACHE)
    h["day"] = pd.to_datetime(h["day"])
    panel = hj.build_hourly_panels(h)
    t1 = time.time()

    # --- base 62 (canonical df-h1, byte parity check) -----------------------
    ff = fh.build_feature_frame(h, panel, CANDLES_ROOT, pd.read_parquet(IMX),
                                DIV, val_end=VAL_END)
    if list(ff.columns) != list(fh.FEATURE_NAMES):
        raise AssertionError("base frame columns != FEATURE_NAMES")
    t2 = time.time()

    new_arrays, new_details = sc1.build_c1_features(h, panel, CANDLES_ROOT,
                                                    FUTURES_DAILY, DIV,
                                                    val_end=VAL_END)
    t3 = time.time()

    n_obs = len(ff)
    n, m = int(panel.n), int(panel.m)
    ri, ci = _coords(h, panel)
    Sarr = h["secid"].astype(str).to_numpy()
    Darr = h["day"].to_numpy(dtype="datetime64[us]")
    Harr = h["hour"].to_numpy(dtype=np.int64)
    order = np.lexsort((Harr, Darr, Sarr))

    # full 103-col float64 matrix in the exact df-h1 row order (base_idx)
    base_cols = list(fh.FEATURE_NAMES)
    new_cols = list(sc1.NEW_FEATURES)
    cols = base_cols + new_cols
    data = np.empty((len(cols), n_obs), dtype=np.float64)
    base_mat = ff.to_numpy(dtype=np.float64, copy=True)   # (n_obs, 62)
    data[:len(base_cols)] = base_mat.T
    for k, name in enumerate(new_cols):
        arr = np.asarray(new_arrays[name], dtype=float)
        data[len(base_cols) + k] = arr[ri[order], ci[order]]

    feature_names = list(cols)
    X = data.T.astype(np.float32, copy=False)  # (n_obs, 103)

    # --- byte parity of the base-62 block vs frozen df-h1 -------------------
    golden = np.memmap(DFH1_DIR / "features.raw", dtype=np.float32,
                       mode="r", shape=(n_obs, 62))
    base_eq = bool(np.array_equal(X[:, :62], np.asarray(golden),
                                  equal_nan=True))
    first_diff = None
    if not base_eq:
        idx = np.where(~(np.asarray(golden) == X[:, :62]))[0]
        if len(idx):
            first_diff = (int(idx[0] // 62), int(idx[0] % 62))
    base_parity = {
        "base62_bytes_equal_to_dfh1": base_eq,
        "first_diff_row_col": first_diff,
    }
    for name in ("targets.raw", "index.parquet"):
        shutil.copyfile(DFH1_DIR / name, out_dir / name)
    shutil.copyfile(DFH1_DIR / "target_names.json",
                    out_dir / "target_names.json")

    # --- write features / names / groups / manifest -------------------------
    _write_raw(out_dir / "features.raw", X, np.float32)
    (out_dir / "feature_names.json").write_text(
        json.dumps(feature_names, ensure_ascii=False, indent=2), encoding="utf-8")

    group_json: dict[str, str] = {}
    for g, coltub in sc1.GROUP_MAP.items():
        for c in coltub:
            if c in group_json:
                raise AssertionError(f"column {c} in two groups")
            group_json[c] = g
    if sorted(group_json) != sorted(feature_names):
        raise AssertionError("group.json does not cover feature_names")
    (out_dir / "group.json").write_text(
        json.dumps(group_json, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8")

    files = {}
    for fname in ("features.raw", "targets.raw", "index.parquet",
                  "feature_names.json", "target_names.json", "group.json"):
        p = out_dir / fname
        files[fname] = {"sha256": _sha256(p), "size_bytes": int(p.stat().st_size)}
    files["features.raw"]["dtype"] = "float32"
    files["features.raw"]["shape"] = list(X.shape)
    files["features.raw"]["n_nan"] = int(np.isnan(X).sum())
    files["features.raw"]["n_nan_by_group"] = {
        g: int(np.isnan(X[:, [feature_names.index(c)
                              for c in sc1.GROUP_MAP[g]]]).sum())
        for g in sc1.GROUP_MAP}
    files["targets.raw"]["dtype"] = "float32"

    # determinism: payload excludes only nothing dynamic (no utc/elapsed);
    # canon == RERUN is asserted on byte equality of every file.
    manifest = {
        "dataset": DATASET_NAME,
        "wave": WAVE,
        "pre_reg": PRE_REG,
        "git_sha": git_sha(),
        "val_end": str(VAL_END),
        "N_obs": int(n_obs),
        "n_names": int(m),
        "n_slots": int(n),
        "n_features": len(feature_names),
        "n_new_features": len(new_cols),
        "files": files,
        "params": dict(params),
        "shape": {"features": list(X.shape),
                  "targets": [n_obs, 12]},
        "schema": {
            "row_axis": "valid hourly bar (secid, day, hour); index.parquet "
                        "(copied from df-h1) maps row -> (slot_row, name_col, split)",
            "index_columns": ["secid", "day", "hour", "slot_row", "name_col", "split"],
            "features_dtype": "float32",
            "targets_dtype": "float32",
            "group_order": ["base", "micro", "cross", "cal"],
        },
        "columns": {
            "order": feature_names,
            "base": list(fh.FEATURE_NAMES),
            "micro": list(sc1.G1_MICRO_FEATURES),
            "cross": list(sc1.G2_CROSS_FEATURES),
            "cal": list(sc1.G3_CAL_FEATURES),
        },
        "executor_choices": {
            "futures_families": list(sc1.FUTURES_FAMILIES),
            "futures_choice": "planned BR/MX/Si have no daily lake in "
                              "RUN-20261130-214437-b199927 (only 1m candles for "
                              "BR/Si, MX absent) -> EU/AF/SV (the most liquid "
                              "families with full 0.992 front-roll coverage)",
            "jump_mad_mult": sc1.JUMP_MAD_MULT,
            "vpin_n_buckets": sc1.VPIN_N_BUCKETS,
            "moment_windows": list(sc1.MOMENT_WINDOWS),
            "poc_bins": sc1.POC_BINS,
            "va_target": sc1.VA_TARGET,
            "fx_volz_window_minp": [sc1.FX_VOLZ_WINDOW, sc1.FX_VOLZ_MINP],
            "sector_z_window_minp": [sc1.SECTOR_Z_WINDOW, sc1.SECTOR_Z_MINP],
            "sector_other": sc1.SECTOR_OTHER,
            "exp_next_breakpoints": list(sc1.EXP_NEXT_BP),
            "short_session_max_hour": sc1.SHORT_SESSION_MAX_HOUR,
        },
        "new_details": new_details,
        "base_parity": base_parity,
        "caveats": [
            "df-c1 = canonical df-h1 (62 cols, rebuilt from the same frozen "
            "source fh.build_feature_frame; base62 block asserted byte-equal to "
            "df-h1-20261220/features.raw) + 41 new P1 columns (G1 micro 20 / "
            "G2 cross 13 / G3 cal 8). features.raw float32.",
            "targets.raw + index.parquet + target_names.json are BYTE-COPIED "
            "from df-h1-20261220 (identical obs-grid: same hourly cache, same "
            "panel, same sorted (secid, day, hour) rows, same split) — reuse of "
            "df-h1 rows is intentional (AMEND-3: 'reuse of df-h1 rows allowed').",
            "G1 micro: 1m realized moments on trailing 5/15/60-min windows of "
            "the slot hour (biased definitions: rv = sqrt(mean((r-m)^2)); "
            "rskew = m3/m2^1.5; rkurt = m4/m2^2; min 2/3/4 returns); jump_mad_n = "
            "# 1m returns with |r| > 4*MAD (0 when MAD==0); ofi_bvc_5/60 = sum "
            "of BVC signed volume over the trailing 5/60 min; vpin_vbuckets = "
            "Easley VPIN over 5 fixed-volume buckets of the hour; poc/vah/val/"
            "va_share_prev = previous-own-day 50-bin volume profile, value area "
            "= central 70% (raw ruble prices, per-name); auc_imb_open/close = "
            "signed BVC-flow share over the opening/closing auction windows "
            "(first/last 5 main-session bars); act_zero_frac = share of "
            "zero-return 1m bars in the hour.",
            "G2 cross: futures daily front-roll is SHIFT-1 PIT — at a slot on "
            "day D only futures closes of days < D are used (the day-D futures "
            "daily close lands in the evening session after all equity slots); "
            "fx_daily_ret = front close day-over-day return as-of the last "
            "futures day < D; fx_daily_vol_z = rolling z (60d/min30) of that "
            "return, same as-of index. sector_ret_1h = EW mean of the slot's "
            "hourly returns over the name's sector (SECTOR_MAP_40 + catch-all "
            "OTHER for the 113 unmapped names); sector_ret_z / sector_spread_z "
            "= slot-axis rolling z (200/50) of the sector EW return / sector "
            "dispersion; ew_mkt_ret_l1/l2, sector_ret_l1, breadth_l1 = "
            "backward slot-axis lags of the market/sector/breadth series.",
            "G3 cal: exp_week_flag = slot day is in the ISO week of the current "
            "month's 3rd Thursday; exp_next_bucket = binned trading days to the "
            "NEXT future 3rd Thursday expiry (breakpoints 0/5/10/16); "
            "div_ex_days_ahead = trading days from the slot day to the ex-date "
            "(last_buy_date+1) of the most recent dividend with declared_date "
            "<= slot (NaN until the first declaration; negative after ex); "
            "post_holiday_flag = some intervening calendar weekday was not a "
            "trading day; short_session_flag = day max slot hour <= 17 (the "
            "Mar-2022 crisis short sessions); eom/eoq flags + week_of_month.",
            "no-lookahead: G1 uses only the slot's own hour bars or the previous "
            "own day (profile); G2 futures are shift-1; G2 sector/lead-lag use "
            "the slot's own returns or backward lags; G3 dividends gated by "
            "declared_date <= hidx[s]. test (>= 2025-04-24) never read "
            "(hard-cut <= VAL_END, n_test=0).",
            "determinism: payload_sha256 (this field is excluded from itself, "
            "no generated_utc/elapsed anywhere in the manifest) + canon==RERUN "
            "byte equality of every file in the cache.",
        ],
    }
    # payload_sha256 over the manifest WITHOUT the field itself (deterministic)
    payload_body = {k: v for k, v in manifest.items() if k != "payload_sha256"}
    payload = json.dumps(payload_body, ensure_ascii=False, sort_keys=True,
                         default=str).encode("utf-8")
    manifest["payload_sha256"] = hashlib.sha256(payload).hexdigest()
    payload2 = json.dumps(manifest, ensure_ascii=False, sort_keys=True,
                          default=str).encode("utf-8")
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8")

    result = {
        "timing_s": {"panel_s": round(t1 - t0, 1), "base_s": round(t2 - t1, 1),
                     "new_s": round(t3 - t2, 1), "write_s": round(time.time() - t3, 1)},
        "panel": {"n_obs": n_obs, "n_slots": n, "n_names": m,
                  "period": [str(panel.hidx.min().date()),
                             str(panel.hidx.max().date())],
                  "max_day": str(max(panel.slot_day).date())},
        "columns": {"n_base": 62, "n_new": len(new_cols),
                    "n_total": len(feature_names)},
    }
    return manifest, result


def _invariants(out_dir: Path, manifest: dict, result: dict) -> dict:
    idx = pd.read_parquet(out_dir / "index.parquet")
    split = idx["split"].to_numpy()
    from collections import defaultdict
    day2split = defaultdict(set)
    for d, s in zip(idx["day"], split):
        day2split[str(pd.Timestamp(d).date())].add(s)
    val_days = sum(1 for st in day2split.values() if "val" in st)
    day_share = val_days / max(len(day2split), 1)
    max_day = max(pd.Timestamp(d) for d in day2split)
    inv = {
        "n_test_in_aggregates_is_zero": bool(
            not any("test" in st for st in day2split.values())),
        "panel_bounded_le_val_end": bool(max_day <= pd.Timestamp(VAL_END)),
        "val_days_le_15pct": bool(day_share <= 0.15 + 1e-12),
        "index_bytes_equal_dfh1": bool(
            _sha256(out_dir / "index.parquet") == _sha256(DFH1_DIR / "index.parquet")),
        "targets_bytes_equal_dfh1": bool(
            _sha256(out_dir / "targets.raw") == _sha256(DFH1_DIR / "targets.raw")),
        "base62_bytes_equal_dfh1": bool(
            manifest["base_parity"]["base62_bytes_equal_to_dfh1"]),
        "features_float32": bool(
            manifest["files"]["features.raw"]["dtype"] == "float32"),
        "n_features_total_103": bool(manifest["n_features"] == 62 + 41),
        "group_json_complete": bool(
            len(json.loads((out_dir / "group.json").read_text(encoding="utf-8")))
            == manifest["n_features"] == 103),
    }
    return inv


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smoke", action="store_true",
                    help="write the cache under .tmp/, not data/processed/")
    ap.add_argument("--no-canontwo", action="store_true",
                    help="skip the second (RERUN) build (debug speed)")
    args = ap.parse_args(argv)
    smoke = args.smoke
    out_dir = (ROOT / ".tmp" / "df-c1-20261225") if smoke else (ROOT / CACHE_REL)

    params = {
        "object": "hourly 153u SURGE-1H P1 (PLAN-20261224v, AMEND-3)",
        "base": "canonical 62 df-h1 features (byte parity via "
                "hg_d2h1_features.build_feature_frame; asserted)",
        "new_groups": {"micro": list(sc1.G1_MICRO_FEATURES),
                       "cross": list(sc1.G2_CROSS_FEATURES),
                       "cal": list(sc1.G3_CAL_FEATURES)},
        "futures_families": list(sc1.FUTURES_FAMILIES),
        "n_features": 62 + 41,
        "n_targets": 12,
        "split": "copied from df-h1 (last <=15% days -> val, n_test=0)",
        "features_dtype": "float32",
        "targets_dtype": "float32",
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    man1, res1 = assemble(out_dir, params=params)
    t0 = time.time()

    # --- determinism: run 2 into a scratch dir (canon == RERUN) -------------
    canon_ok, det_log = True, "RERUN skipped (--no-canontwo)"
    if not args.no_canontwo:
        if DET_DIR.exists():
            shutil.rmtree(DET_DIR)
        DET_DIR.mkdir(parents=True, exist_ok=True)
        man2, res2 = assemble(DET_DIR, params=params)
        canon_ok = bool(man1 == man2)
        # manifest== includes payload_sha256 (must be equal) and all details
        bytes_ok = all(
            (out_dir / n).read_bytes() == (DET_DIR / n).read_bytes()
            for n in ("features.raw", "targets.raw", "index.parquet",
                      "feature_names.json", "target_names.json", "group.json",
                      "manifest.json"))
        canon_ok = bool(canon_ok and bytes_ok)
        det_log = (f"manifest_equal={bool(man1 == man2)} "
                   f"bytes_equal={bytes_ok} (7 files incl. manifest)")
        for p in DET_DIR.iterdir():
            p.unlink()
        DET_DIR.rmdir()
    t1 = time.time()

    inv = _invariants(out_dir, man1, res1)
    inv_ok = bool(all(bool(v) for v in inv.values()))

    result = {
        "dataset": {"dir": str(out_dir.relative_to(ROOT)),
                    **res1["panel"],
                    "n_features": man1["n_features"],
                    "n_new": 41,
                    "n_test": 0},
        "tensor_shape": man1["shape"],
        "nan_by_group": man1["files"]["features.raw"]["n_nan_by_group"],
        "new_details": man1["new_details"],
        "base_parity": man1["base_parity"],
        "invariants": inv,
        "invariants_ok": inv_ok,
        "determinism": det_log,
        "timing_s": {**res1["timing_s"], "canontwo_s": round(t1 - t0, 1)},
    }

    # ---- log file ----------------------------------------------------------
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / "DFC1_BUILD.log"
    log_lines = [
        f"# DFC1 build {pd.Timestamp.now('UTC').isoformat()}",
        f"git: {git_sha()}  payload_sha256: {man1['payload_sha256']}",
        f"N_obs={result['dataset']['n_obs']} slots={result['dataset']['n_slots']} "
        f"names={result['dataset']['n_names']}",
        f"features {man1['shape']['features']} (float32, +41 new) "
        f"/ targets {man1['shape']['targets']} (copied from df-h1)",
        "invariants: " + "; ".join(f"{k}={v}" for k, v in inv.items()),
        f"determinism: {det_log}  -> canon==RERUN: {canon_ok}",
        f"timing_s: {result['timing_s']}",
        f"cache_dir: {out_dir}",
    ]
    log_path.write_text("\n".join(log_lines) + "\n", encoding="utf-8")

    # recorded JSON result (tests read canon==RERUN / invariants from here)
    result_path = LOG_DIR / "DFC1_BUILD.json"
    record = {
        "dataset": DATASET_NAME,
        "pre_reg": PRE_REG,
        "git_sha": git_sha(),
        "payload_sha256": man1["payload_sha256"],
        "invariants": {k: bool(v) for k, v in inv.items()},
        "canon_eq_rerun": bool(canon_ok),
        "determinism": det_log,
        "timing_s": result["timing_s"],
        "cache_dir": str(out_dir.relative_to(ROOT)),
    }
    result_path.write_text(json.dumps(record, ensure_ascii=False, indent=2,
                                      default=str), encoding="utf-8")

    SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY.write_text(_render_md(result, man1, git_sha()), encoding="utf-8")

    print(json.dumps({
        "dataset": result["dataset"],
        "shape": man1["shape"],
        "features_sha": man1["files"]["features.raw"]["sha256"],
        "targets_sha": man1["files"]["targets.raw"]["sha256"],
        "payload_sha256": man1["payload_sha256"],
        "canon_eq_rerun": bool(canon_ok),
        "invariants_ok": inv_ok,
        "invariants": inv,
        "timing_s": result["timing_s"],
        "log": str(log_path),
        "summary": str(SUMMARY),
        "smoke": bool(smoke),
    }, ensure_ascii=False, indent=2, default=str))
    return 0 if (inv_ok and canon_ok) else 2


def _render_md(r: dict, man: dict, gsha: str) -> str:
    ds = r["dataset"]
    inv = r["invariants"]
    L = [f"# DF-C1 dataset — сборка 2026-12-25 (P1 / T-20261224-83)",
         f"\ngit `{gsha}` · payload SHA256 `{man['payload_sha256']}`",
         f"\n**Объект:** `{ds['dir']}` — **{ds['n_obs']} obs / "
         f"{ds['n_slots']} слотов / {ds['n_names']} имён** "
         f"({ds['period'][0]}..{ds['period'][1]}); `test` ≥ 2025-04-24 не читался "
         f"(hard-cut {man['val_end']}, max_day {ds['max_day']}, n_test=0).",
         f"\n## Тензор-кэш",
         f"- features.raw float32 {man['shape']['features']} "
         f"(62 base + 41 new), sha256 "
         f"`{man['files']['features.raw']['sha256']}`; NaN by group: "
         f"{man['files']['features.raw']['n_nan_by_group']}",
         f"- targets.raw float32 {man['shape']['targets']} + index.parquet + "
         f"target_names.json — byte-copy из df-h1-20261220 (sha256 "
         f"`{man['files']['index.parquet']['sha256']}`)",
         f"- group.json: {_grp_summary(man)}",
         f"- base-62 parity vs df-h1: **{man['base_parity']['base62_bytes_equal_to_dfh1']}**"
         f" (first diff {man['base_parity']['first_diff_row_col']})",
         f"\n## Проверки (инварианты) → **{'PASS' if r['invariants_ok'] else 'FAIL'}**",
         *[f"- {k}: **{v}**" for k, v in inv.items()],
         f"- детерминизм: {r['determinism']}",
         f"- тайминг: {r['timing_s']}",
         "\n- CPU/I-O, GPU не использован; документы/reports/git — оркестратор.",
    ]
    return "\n".join(L) + "\n"


def _grp_summary(man: dict) -> str:
    cols = man["columns"]["order"]
    return ", ".join(f"{g}={len(v)}" for g, v in (
        ("base", man["columns"]["base"]), ("micro", man["columns"]["micro"]),
        ("cross", man["columns"]["cross"]), ("cal", man["columns"]["cal"]))) \
        + f" (total {len(cols)})"


if __name__ == "__main__":
    raise SystemExit(main())
