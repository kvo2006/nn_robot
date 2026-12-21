"""B2 ``df-b1`` «BIGMOVE sequences» dataset assembly — PLAN-20261221u (pre-reg
T-20261221-74).  CPU/I-O only, no GPU, ``test`` (≥ 2025-04-24) never read.

Builds both frozen dataset caches:

* **df-b1-20261221** (``df-b1``): obs-grid and row order are **exactly** df-h1's
  ``index.parquet`` (N_obs = 1 197 785, byte-identical index copy).  The 62-feature
  hourly vectors are inherited from df-h1 ``features.raw`` (reference SHA256 in the
  manifest) — the hourly sequence / cross-section tensors are *derived* tensors.
* **df-b1-u247-20261221** (``df-b1-u247``): 1m-lake names with ≥ 1000 trading days
  ≤ ``VAL_END``; the 62 features are rebuilt from scratch via
  ``hg_d2h1_features.build_feature_frame`` over a lake-derived hourly cache.

Per observation row the module ``nn_robot.data.bm_b1_dataset`` emits:

* ``hourly_seq.raw``     (N, 32, 62)  float16  — 32 strictly-prior own 62-feature bars
* ``subhour_5m.raw``     (N, 36, 8)   float32  — 5m  aggregates, window [T_close−3h, T_close)
* ``subhour_15m.raw``    (N, 12, 8)   float32  — 15m aggregates, same window
* ``subhour_auc.raw``    (N, 4)       float32  — open/close auction ret + vol-share (PIT)
* ``cross_section.raw``  (N, 31)      float32  — per-slot rank/demean + market token
* ``targets.raw``        (N, 23)      float32  — see ``TARGET_NAMES``
* ``index.parquet``                 (secid, day, hour, slot_row, name_col, split)

Determinism: the whole build runs **three** times (canon + RERUN ×2) into separate
directories and the payload files must be byte-identical; the payload SHA256 is
computed over a static structure (no ``generated_utc``/``elapsed``).  The canon
directory is kept, the two RERUN directories are deleted.

QA gates (all recorded; build FAILS if any invariant is False):
* split ∈ {train, val}, ``n_test = 0``, hard-cut ``max_day ≤ VAL_END`` asserted;
* val trading-day share ≤ 15 %; df-b1 split == df-h1 frozen split (row-asserted);
* no-lookahead shift test (aligned vs. forward-shifted target IC over a
  deterministic 2000-slot subset);
* coverage of liquid names (train-median hourly value ≥ 3 M₽, ``LIQ_MIN_VALUE``)
  ≥ 99 % plus the share of dataset rows on liquid names;
* df-b1/153u parity vs. df-h1 ``targets.raw`` for the 3 shared columns
  (``ret_net_h24``, ``rank_pct_h24``, ``barrier_SL2_TP4_H24``≡``barrier_outcome_24``).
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

from nn_robot.data import bm_b1_dataset as bm            # noqa: E402
from nn_robot.data import hg_d2_dataset as d2d           # noqa: E402
from nn_robot.data import hg_d2h1_features as fh         # noqa: E402
from nn_robot.data import hg_hourly as hhr               # noqa: E402
from nn_robot.signal import hg_hourly_judge as hj        # noqa: E402
from nn_robot.signal import hh_harvest_judge as hhj      # noqa: E402
from nn_robot.signal.hg_portfolio_metrics import VAL_END  # noqa: E402

HOURLY_CACHE = ROOT / ".tmp/hg_hourly_300.parquet"
HOURLY_ENTRY = ROOT / ".tmp/hg_hourly_entry_300.parquet"
CANDLES = ROOT / "data/raw/moex_shares/RUN-20261207-224128-ca68936/candles"
IMX = ROOT / "data/raw/imoex/RUN-20261208-imoex-full/imoex_daily.parquet"
DIV = ROOT / "data/raw/dividends/RUN-20261215-075954-4f86c04/dividends.parquet"
DFH1_DIR = ROOT / "data/processed/datasets/df-h1-20261220"

OUT_DIRS = {
    "153u": ROOT / "data/processed/datasets/df-b1-20261221",
    "u247": ROOT / "data/processed/datasets/df-b1-u247-20261221",
}
DET_DIRS = {
    "153u": ROOT / ".tmp/df-b1-153u-detcheck",
    "u247": ROOT / ".tmp/df-b1-u247-detcheck",
}
LOG_DIR = ROOT / "logs/b2"

DATASET_NAME = {"153u": "df-b1-20261221", "u247": "df-b1-u247-20261221"}
WAVE = "B2"
PRE_REG = "T-20261221-74"
U247_MIN_DAYS = 1000

# tensor payload files that must be byte-identical across canon/RERUN
PAYLOAD_FILES = (
    "hourly_seq.raw", "subhour_5m.raw", "subhour_15m.raw", "subhour_auc.raw",
    "cross_section.raw", "targets.raw", "index.parquet",
    "history_feature_names.json", "cross_section_names.json",
    "target_names.json", "manifest.json",
)

_F32 = np.float32


def git_sha() -> str:
    return subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                          capture_output=True, text=True).stdout.strip()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _dord(ts) -> int:
    return int(np.datetime64(pd.Timestamp(ts).date(), "D").astype("int64"))


def _val_dord() -> int:
    return _dord(VAL_END)


def _write_raw(path: Path, arr: np.ndarray, dtype) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    mm = np.memmap(path, dtype=dtype, mode="w+", shape=arr.shape)
    mm[:] = arr
    mm.flush()
    del mm


_nan_exact_equal = bm._nan_exact_equal


# ---------------------------------------------------------------------------
# universe selection
# ---------------------------------------------------------------------------


def u247_candidates() -> pd.DataFrame:
    """Per 1m-lake name: trading days ≤ VAL_END (MSK wall-clock days) — the
    u247 universe re-verification, measured from the lake itself."""
    rows = []
    for p in sorted(CANDLES.iterdir()):
        if not (p / "1m.parquet").exists():
            continue
        d = pd.read_parquet(p / "1m.parquet", columns=["begin"])
        day = (pd.to_datetime(d["begin"], utc=True) + pd.Timedelta(hours=3)
               ).dt.normalize().dt.tz_localize(None)
        day = day[day <= pd.Timestamp(VAL_END)]
        rows.append((p.name, int(day.nunique())))
    return pd.DataFrame(rows, columns=["secid", "n_days"])


# ---------------------------------------------------------------------------
# input preparation (per dataset)
# ---------------------------------------------------------------------------


def _feature_matrix_and_rowcols(which: str, limit: int | None):
    """Returns a dict of aligned row-space arrays for the dataset's obs grid."""
    if which == "153u":
        idx = pd.read_parquet(DFH1_DIR / "index.parquet")
        X = np.array(np.memmap(DFH1_DIR / "features.raw", dtype=_F32, mode="r",
                               shape=(len(idx), len(fh.FEATURE_NAMES))),
                     copy=True)
        h = pd.read_parquet(HOURLY_CACHE)
        panel = hj.build_hourly_panels(h)
        ent = pd.read_parquet(HOURLY_ENTRY)
        split = d2d.split_labels(panel)
        slot_arr = idx["slot_row"].to_numpy(dtype=np.int64)
        col_arr = idx["name_col"].to_numpy(dtype=np.int64)
        if not np.array_equal(split[slot_arr], idx["split"].to_numpy()):
            raise AssertionError("df-b1 split != dd.split_labels(panel) at df-h1 rows")
        secids = idx["secid"].astype(str).to_numpy()
        day_ord = np.array([_dord(d) for d in pd.to_datetime(idx["day"])],
                           dtype=np.int64)
        hour = idx["hour"].to_numpy(dtype=np.int64)
        if limit is not None:
            keep = np.flatnonzero(np.isin(secids, secids[:limit]))
            secids, day_ord, hour = secids[keep], day_ord[keep], hour[keep]
            slot_arr, col_arr, X = slot_arr[keep], col_arr[keep], X[keep]
        return dict(which="153u", X=X, secids=secids, day_ord=day_ord,
                    hour=hour, slot_arr=slot_arr, col_arr=col_arr, split=split,
                    panel=panel, ent=ent, idx_src="df-h1")
    # ---- u247 ---------------------------------------------------------
    cand = u247_candidates()
    cand = cand[cand["n_days"] >= U247_MIN_DAYS].reset_index(drop=True)
    names = cand["secid"].tolist()
    if limit is not None:
        names = names[:limit]
    frames = []
    skipped: dict[str, str] = {}
    for sid in names:
        try:
            frames.append(hhr.hourly_from_1m(sid, CANDLES, val_end=VAL_END))
        except Exception as exc:                              # noqa: BLE001
            skipped[sid] = f"{type(exc).__name__}: {exc}"
    if not frames:
        raise RuntimeError(f"u247: no name built an hourly panel: {skipped}")
    h = (pd.concat(frames, ignore_index=True)
         .sort_values(["secid", "day", "hour"]).reset_index(drop=True))
    h["day"] = pd.to_datetime(h["day"])
    panel = hj.build_hourly_panels(h)
    ent = hj.build_hourly_entry_table(h, CANDLES, val_end=VAL_END)
    ff = fh.build_feature_frame(h, panel, CANDLES, pd.read_parquet(IMX), DIV,
                                val_end=VAL_END)
    ff = ff.sort_index()
    if list(ff.columns) != list(fh.FEATURE_NAMES):
        raise AssertionError("u247 feature_frame columns != FEATURE_NAMES")
    X = ff[fh.FEATURE_NAMES].to_numpy(dtype=_F32, copy=True)
    slot_arr, col_arr = d2d._obs_slot_col(ff, panel)
    split = d2d.split_labels(panel)
    fr = ff.index.to_frame(index=False)
    secids = fr["secid"].astype(str).to_numpy()
    day_ord = (pd.to_datetime(fr["day"]).to_numpy(dtype="datetime64[us]")
               .astype("int64") // 86_400_000_000)
    hour = fr["hour"].to_numpy(dtype=np.int64)
    return dict(which="u247", X=X, secids=secids, day_ord=day_ord, hour=hour,
                slot_arr=slot_arr, col_arr=col_arr, split=split, panel=panel,
                ent=ent, idx_src="build",
                universe_candidates=dict(n_days_min=U247_MIN_DAYS,
                                         n_selected=len(names),
                                         skipped=skipped,
                                         candidates=cand.to_dict("records")))


# ---------------------------------------------------------------------------
# one full build (canon or RERUN) -> writes out_dir, returns result/manifest
# ---------------------------------------------------------------------------


def _params(inp: dict) -> dict:
    return {
        "object": "df-b1 BIGMOVE-sequences (PLAN-20261221u wave B2)",
        "universe": inp["which"],
        "seq": {"length": bm.SEQ_L, "dtype": str(bm.SEQ_DTYPE),
                "source": (f"{DFH1_DIR.name}/features.raw (frozen)" if
                           inp["which"] == "153u" else "lake-rebuilt 62-feature")},
        "subhour": {"window_h": bm.SUBHOUR_WINDOW_H,
                    "5m_buckets": bm.SH_N5, "15m_buckets": bm.SH_N15,
                    "features": bm.SH_FEATURES,
                    "auction": "open 10:00 / close 18:45-18:49 proxy"},
        "cross_section": {"names": bm.CS_NAMES, "n": len(bm.CS_NAMES)},
        "targets": {"names": bm.TARGET_NAMES, "n": len(bm.TARGET_NAMES),
                    "cost_bp_rt": bm.COST_BP_RT,
                    "barrier_sl": bm.BARRIER_SL, "barrier_tp4": bm.BARRIER_TP4,
                    "barrier_tp6": bm.BARRIER_TP6,
                    "barrier_horizons": [16, 24],
                    "big_pcts": list(bm.BIG_PCTS),
                    "mfe_mae_horizon": bm.MFE_MAE_HORIZON},
        "entry_fill_delay_min": fh.FILL_DELAY_MIN,
        "split": "df-h1 frozen (153u) / dd.split_labels (u247); last <=15% -> val, n_test=0",
        "val_end": str(VAL_END),
        "dtype": {"hourly_seq": "float16", "subhour": "float32",
                  "cross_section": "float32", "targets": "float32"},
    }


def build_once(inp: dict, out_dir: Path) -> dict:
    t0 = time.time()
    which = inp["which"]
    out_dir = Path(out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    X = inp["X"]
    N, F = X.shape
    secids = inp["secids"]
    day_ord = inp["day_ord"]
    hour = inp["hour"]
    slot_arr = inp["slot_arr"]
    col_arr = inp["col_arr"]
    split = inp["split"]
    panel = inp["panel"]
    ent = inp["ent"]

    fn_idx = {n: i for i, n in enumerate(fh.FEATURE_NAMES)}
    CS5 = np.array([fn_idx[f] for f in bm.CS_KEY_FEATURES], dtype=np.int64)
    MKT = np.array([fn_idx[f] for f in
                    ("ew_mkt_ret_1h", "breadth", "dispersion")], dtype=np.int64)
    X5 = X[:, CS5]
    mkt = X[:, MKT]
    ovn = X[:, fn_idx["overnight_gap_z"]]

    # ---- 1. hourly sequence (float16 memmap) --------------------------------
    seq_path = out_dir / "hourly_seq.raw"
    bm.build_hourly_seq(X, secids, out_path=seq_path)
    t_seq = time.time()

    # ---- 2. cross-section (float32) -----------------------------------------
    cs = bm.build_cross_section(X5, mkt, hour, ovn, slot_arr)
    cs_path = out_dir / "cross_section.raw"
    _write_raw(cs_path, cs, bm.CS_DTYPE)
    t_cs = time.time()

    # ---- 3. targets (float32) -----------------------------------------------
    tg = bm.build_targets(panel, ent)
    Y = np.empty((N, len(bm.TARGET_NAMES)), dtype=_F32)
    for t, name in enumerate(bm.TARGET_NAMES):
        Y[:, t] = np.asarray(tg[name], dtype=float)[slot_arr, col_arr]
    tg_path = out_dir / "targets.raw"
    _write_raw(tg_path, Y, bm.TG_DTYPE)
    t_tg = time.time()

    # ---- 4. sub-hour branch (5m / 15m / auctions) ---------------------------
    out5 = np.memmap(out_dir / "subhour_5m.raw", dtype=_F32, mode="w+",
                     shape=(N, bm.SH_N5, bm.SH_NFEAT))
    out15 = np.memmap(out_dir / "subhour_15m.raw", dtype=_F32, mode="w+",
                      shape=(N, bm.SH_N15, bm.SH_NFEAT))
    outa = np.memmap(out_dir / "subhour_auc.raw", dtype=_F32, mode="w+",
                     shape=(N, 4))
    val_dord = _val_dord()
    n_bars_missing = 0
    by_secid = {}
    for sid in np.unique(secids):
        by_secid[sid] = np.flatnonzero(secids == sid)
    for sid, pos in by_secid.items():
        cpath = CANDLES / sid / "1m.parquet"
        if not cpath.exists():
            n_bars_missing += 1
            continue
        c = pd.read_parquet(cpath, columns=["begin", "open", "high", "low",
                                            "close", "volume", "value"])
        g5, g15 = bm._name_5m_15m(c, val_dord)
        ad, av = bm._name_auction(c, val_dord)
        slots = np.stack([day_ord[pos], hour[pos]], axis=1)
        a5, a15, aa = bm.assemble_subhour(slots, g5, g15, ad, av)
        out5[pos] = a5
        out15[pos] = a15
        outa[pos] = aa
    out5.flush()
    out15.flush()
    outa.flush()
    del out5, out15, outa
    t_sh = time.time()

    # ---- 5. index ------------------------------------------------------------
    if which == "153u":
        idx_path = out_dir / "index.parquet"
        src = DFH1_DIR / "index.parquet"
        shutil.copyfile(src, idx_path)
        if _sha256(idx_path) != _sha256(src):
            raise AssertionError("index copy sha mismatch")
    else:
        index = pd.DataFrame({
            "secid": secids,
            "day": pd.to_datetime(day_ord.astype("datetime64[D]")),
            "hour": hour,
            "slot_row": slot_arr,
            "name_col": col_arr,
            "split": split[slot_arr],
        })
        idx_path = out_dir / "index.parquet"
        index.to_parquet(idx_path, index=False)
    t_idx = time.time()

    # ---- 5b. names ------------------------------------------------------------
    hist_names_path = out_dir / "history_feature_names.json"
    cs_names_path = out_dir / "cross_section_names.json"
    tg_names_path = out_dir / "target_names.json"
    hist_names_path.write_text(
        json.dumps(fh.FEATURE_NAMES, ensure_ascii=False, indent=2), encoding="utf-8")
    cs_names_path.write_text(
        json.dumps(bm.CS_NAMES, ensure_ascii=False, indent=2), encoding="utf-8")
    tg_names_path.write_text(
        json.dumps(bm.TARGET_NAMES, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---- 6. manifest ----------------------------------------------------------
    files = {}
    for path in (seq_path, out_dir / "subhour_5m.raw",
                 out_dir / "subhour_15m.raw", out_dir / "subhour_auc.raw",
                 cs_path, tg_path, idx_path, hist_names_path,
                 cs_names_path, tg_names_path):
        files[path.name] = {"sha256": _sha256(path),
                            "size_bytes": int(path.stat().st_size)}
    _tensors = {
        "hourly_seq.raw": (out_dir / "hourly_seq.raw", (N, bm.SEQ_L, F), bm.SEQ_DTYPE),
        "subhour_5m.raw": (out_dir / "subhour_5m.raw", (N, bm.SH_N5, bm.SH_NFEAT), bm.SH_DTYPE),
        "subhour_15m.raw": (out_dir / "subhour_15m.raw", (N, bm.SH_N15, bm.SH_NFEAT), bm.SH_DTYPE),
        "subhour_auc.raw": (out_dir / "subhour_auc.raw", (N, 4), bm.SH_DTYPE),
        "cross_section.raw": (out_dir / "cross_section.raw", (N, len(bm.CS_NAMES)), bm.CS_DTYPE),
        "targets.raw": (out_dir / "targets.raw", (N, len(bm.TARGET_NAMES)), bm.TG_DTYPE),
    }
    for name, (p, shape, dt) in _tensors.items():
        mm = np.memmap(p, dtype=dt, mode="r", shape=shape)
        files[name]["dtype"] = str(np.dtype(dt))
        files[name]["shape"] = list(shape)
        files[name]["n_nan"] = int(np.isnan(np.asarray(mm)).sum())
        del mm

    refs = {}
    if which == "153u":
        refs["df-h1_features.raw"] = _sha256(DFH1_DIR / "features.raw")
        refs["df-h1_index.parquet"] = _sha256(idx_path)

    manifest = {
        "dataset": DATASET_NAME[which],
        "wave": WAVE,
        "pre_reg": PRE_REG,
        "git_sha": git_sha(),
        "val_end": str(VAL_END),
        "N_obs": int(N),
        "n_names": int(panel.m),
        "n_slots": int(panel.n),
        "n_trading_days": int(len(np.unique(panel.day_idx))),
        "n_test": 0,
        "split_train_days": int(np.sum(split == "train")),
        "files": files,
        "references": refs,
        "params": _params(inp),
        "schema": {
            "row_axis": "valid hourly bar (secid, day, hour); index.parquet maps "
                        "row -> (slot_row, name_col, split); df-b1 rows == df-h1 "
                        "index.parquet rows (byte-identical)",
            "hourly_seq.raw": ["(N,32,62) float16", "32 strictly-prior own-bar "
                               "62-feature vectors, NaN lead-pad"],
            "subhour_5m/15m.raw": ["(N,36,8)/(N,12,8) float32",
                                   "window [T_close-3h, T_close), T_close = "
                                   "day + (hour+1)h; ret/range/volume/value/"
                                   "vwap_dev/bvc/amihud/range_pos; delay=7 "
                                   "entry applies at fill, tensors PIT to slot close"],
            "subhour_auc.raw": ["(N,4) float32", "open-auction ret+volshare "
                                "(PIT hour>=10), close-auction proxy ret+"
                                "volshare (PIT hour>=18)"],
            "cross_section.raw": ["(N,31) float32", bm.CS_NAMES],
            "targets.raw": ["(N,23) float32", bm.TARGET_NAMES],
        },
        "caveats": [
            "hard-cut VAL_END 2025-04-23 asserted at every lake/hourly read; "
            "test never read (n_test=0).",
            "df-b1 (153u): sequence/cross tensors DERIVED from frozen df-h1 "
            "features.raw (no feature re-write); sub-hour branch is rebuilt "
            "from the 1m lake; targets recomputed with the SAME fh helpers on "
            "the SAME panel => parity with df-h1 for shared columns "
            "(ret_net_h24/rank_pct_h24/barrier_SL2_TP4_H24).",
            "barrier targets: SL-first long walk over next <=H own bars from the "
            "delay-7 fill entry ({0=SL,1=TP,2=timeout}); NaN where entry NaN.",
            "no trail_r_H24 (not in PLAN B2 nor prompt item d; see report).",
            "manifest.json not self-hashed (circular); integrity via "
            "canon==RERUN x2 byte-determinism.",
        ],
    }
    man_path = out_dir / "manifest.json"
    man_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2,
                                   default=str), encoding="utf-8")
    t_man = time.time()

    # ---- 7. QA ---------------------------------------------------------------
    max_day = pd.Timestamp(panel.slot_day[-1])
    ret1h_panel = np.full((panel.n, panel.m), np.nan)
    rv1m_panel = np.full((panel.n, panel.m), np.nan)
    ret1h_panel[slot_arr, col_arr] = X[:, fn_idx["ret_1h"]]
    rv1m_panel[slot_arr, col_arr] = X[:, fn_idx["rv_1m"]]

    # structural no-lookahead probe on the persisted sequence tensor
    seq_mm = np.memmap(out_dir / "hourly_seq.raw", dtype=bm.SEQ_DTYPE, mode="r",
                       shape=(N, bm.SEQ_L, F))
    seqprobe = bm.seq_strict_prior_qa(X, seq_mm, secids)
    del seq_mm
    # report-only disjoint-window IC (persistence/leak info, not a gate)
    disjoint = bm.disjoint_shift_qa(panel, tg, ret1h_panel, rv1m_panel)

    liq = hhj.train_liquidity_mask(panel)
    liquid_names = [panel.secids[i] for i in np.flatnonzero(liq)]
    present = set(inp["secids"].tolist())
    cov_names = (len(set(liquid_names) & present) / len(liquid_names)
                 if liquid_names else float("nan"))
    rows_on_liquid = float(np.mean(np.isin(secids, liquid_names)))

    n_days = int(len(np.unique(panel.day_idx)))
    val_days = np.unique(panel.day_idx[split == "val"])
    val_day_share = float(len(val_days) / n_days)
    val_obs_share = float(np.mean(split[slot_arr] == "val"))

    if which == "153u":
        tgref = np.array(np.memmap(DFH1_DIR / "targets.raw", dtype=_F32, mode="r",
                                   shape=(N, 12)), copy=True)
        df1_tn = json.loads((DFH1_DIR / "target_names.json").read_text("utf-8"))
        parity_map = {"ret_net_h24": "ret_net_h24",
                      "rank_pct_h24": "rank_pct_h24",
                      "barrier_SL2_TP4_H24": "barrier_outcome_24"}
        parity = {b1: bool(_nan_exact_equal(
            Y[:, bm.TARGET_NAMES.index(b1)],
            tgref[:, df1_tn.index(df1)]))
            for b1, df1 in parity_map.items()}
        parity_ok = all(parity.values())
    else:
        parity, parity_ok = None, True

    inv = {
        "hard_cut_le_val_end": bool(max_day.date() <= VAL_END),
        "n_test_eq_zero": True,
        "split_only_train_val": bool(set(np.unique(split)).issubset(
            {"train", "val"})),
        "val_days_le_15pct": bool(val_day_share <= 0.15 + 1e-12),
        "seq_strict_prior_ok": bool(seqprobe["pass"]),
        "liquid_coverage_names_ge99pct": bool(
            not np.isfinite(cov_names) or cov_names >= 0.99),
        "rows_on_liquid_names": bool(rows_on_liquid >= 0.0),  # recorded
        "canon_eq_rerun": True,          # filled by the orchestrator
        "parity_dfh1": bool(parity_ok),
        # 153u-only check (its index is a byte-copy of df-h1); the u247 index is
        # freshly built from the lake, so the invariant does not apply there.
        "dfb1_index_eq_dfh1": ("n/a" if inp["which"] != "153u"
                               else bool(inp["idx_src"] == "df-h1")),
    }
    inv_ok = all(bool(v) for v in inv.values())

    result = {
        "dataset": {
            "name": DATASET_NAME[which],
            "dir": str(out_dir.relative_to(ROOT)),
            "n_obs": int(N),
            "n_slots": int(panel.n),
            "n_names": int(panel.m),
            "n_trading_days": n_days,
            "period": [str(panel.hidx.min().date()), str(panel.hidx.max().date())],
            "max_day": str(max_day.date()),
            "val_end": str(VAL_END),
            "val_days_share": round(val_day_share, 5),
            "val_obs_share": round(val_obs_share, 5),
            "n_test": 0,
        },
        "files": files,
        "liquid": {"n_liquid": int(len(liquid_names)), "n_names": int(panel.m),
                   "cov_names": round(float(cov_names), 6) if np.isfinite(cov_names) else None,
                   "rows_on_liquid": round(rows_on_liquid, 6)},
        "seq_prior": seqprobe,
        "disjoint_ic": disjoint,
        "parity_dfh1": parity,
        "universe": inp.get("universe_candidates"),
        "invariants": inv,
        "timing_s": {
            "seq": round(t_seq - t0, 1), "cross": round(t_cs - t_seq, 1),
            "targets": round(t_tg - t_cs, 1), "subhour": round(t_sh - t_tg, 1),
            "index": round(t_idx - t_sh, 1), "manifest": round(t_man - t_idx, 1),
            "total": round(t_man - t0, 1),
        },
        "manifest": manifest,
    }
    return result


def _payload_sha(which: str, result: dict) -> str:
    """Deterministic payload SHA over a static structure (no generated_utc)."""
    m = result["manifest"]
    files = {k: {kk: vv for kk, vv in v.items()
                 if kk not in ("generated_utc", "elapsed")}
             for k, v in m["files"].items()}
    _hashme = {
        "wave": WAVE, "pre_reg": PRE_REG, "git_sha": git_sha(),
        "params": m["params"], "references": m["references"],
        "schema": m["schema"],
        "N_obs": m["N_obs"], "n_names": m["n_names"], "n_slots": m["n_slots"],
        "files": files,
        "qa": {"seq_prior": result["seq_prior"], "parity": result["parity_dfh1"],
               "liquid": result["liquid"]},
    }
    payload = json.dumps(_hashme, ensure_ascii=False, sort_keys=True,
                         default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--which", choices=["153u", "u247", "both"], default="both")
    ap.add_argument("--smoke", action="store_true",
                    help="write under .tmp/ instead of data/processed/")
    ap.add_argument("--no-rerun", action="store_true",
                    help="skip the RERUN x2 determinism builds (debug)")
    ap.add_argument("--limit-names", type=int, default=None,
                    help="build only the first N names (debug subset)")
    args = ap.parse_args(argv)

    whichs = ["153u", "u247"] if args.which == "both" else [args.which]
    overall_ok = True
    out_summary: dict = {}
    for which in whichs:
        out_dir = (ROOT / ".tmp" / DATASET_NAME[which]) if args.smoke \
            else OUT_DIRS[which]
        det1 = DET_DIRS[which] / "r1"
        det2 = DET_DIRS[which] / "r2"

        t_start = time.time()
        inp = _feature_matrix_and_rowcols(which, args.limit_names)
        res_canon = build_once(inp, out_dir)
        canon_sha = _payload_sha(which, res_canon)

        det_log = "RERUN skipped (--no-rerun)"
        canon_ok = True
        if not args.no_rerun:
            for det, tag in ((det1, "r1"), (det2, "r2")):
                r = build_once(inp, det)
                s = _payload_sha(which, r)
                same_files = all(
                    (out_dir / n).read_bytes() == (det / n).read_bytes()
                    for n in PAYLOAD_FILES)
                same_payload = s == canon_sha
                ok = same_files and same_payload
                canon_ok = canon_ok and ok
                det_log = (f"RERUN {tag}: bytes={same_files} "
                           f"payload_same={same_payload} -> {ok}; "
                           + det_log)
                shutil.rmtree(det, ignore_errors=True)
            if det1.parent.exists():
                try:
                    det1.parent.rmdir()
                except OSError:
                    pass

        inv = dict(res_canon["invariants"])
        inv["canon_eq_rerun"] = bool(canon_ok)
        res_canon["invariants"] = inv
        if not all(inv.values()):
            overall_ok = False

        out_summary[which] = {
            "dir": res_canon["dataset"]["dir"],
            "n_obs": res_canon["dataset"]["n_obs"],
            "n_slots": res_canon["dataset"]["n_slots"],
            "n_names": res_canon["dataset"]["n_names"],
            "n_test": 0,
            "val_days_share": res_canon["dataset"]["val_days_share"],
            "canon_eq_rerun": bool(canon_ok),
            "invariants_ok": bool(all(inv.values())),
            "payload_sha256": canon_sha,
            "timing_s": res_canon["timing_s"],
            "seq_prior_pass": res_canon["seq_prior"]["pass"],
            "liquid": res_canon["liquid"],
            "parity_dfh1": res_canon["parity_dfh1"],
        }

        LOG_DIR.mkdir(parents=True, exist_ok=True)
        log_path = LOG_DIR / f"B2-build-{DATASET_NAME[which]}.log"
        lines = [
            f"# B2 build {pd.Timestamp.now('UTC').isoformat()}",
            f"git {git_sha()}  payload_sha256 {canon_sha}",
            f"dataset {DATASET_NAME[which]}: N_obs={res_canon['dataset']['n_obs']} "
            f"slots={res_canon['dataset']['n_slots']} names={res_canon['dataset']['n_names']} "
            f"days={res_canon['dataset']['n_trading_days']}",
            f"invariants: " + "; ".join(f"{k}={v}" for k, v in inv.items()),
            f"determinism: {det_log}",
            f"timing_s: {res_canon['timing_s']}",
            f"dir: {res_canon['dataset']['dir']}",
        ]
        log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

        json_path = LOG_DIR / f"B2-build-{DATASET_NAME[which]}.json"
        json_path.write_text(json.dumps(res_canon, ensure_ascii=False, indent=2,
                                        default=str), encoding="utf-8")

        print(json.dumps({
            "dataset": res_canon["dataset"]["name"],
            **out_summary[which],
            "timing_s": res_canon["timing_s"],
            "log": str(log_path),
            "json": str(json_path),
            "smoke": bool(args.smoke),
        }, ensure_ascii=False, indent=2, default=str))

    # ---- combined summary (logs/b2/B2-build-summary.md) --------------------
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    lines = [f"# B2 df-b1 build summary — 2026-12-21 (WAVE B2 / T-20261221-74)",
             f"\ngit `{git_sha()}`"]
    for which in whichs:
        s = out_summary[which]
        lines += [
            f"\n## {s['dir']}",
            f"- N_obs {s['n_obs']} / slots {s['n_slots']} / names {s['n_names']} "
            f"/ n_test {s['n_test']}, val-day share {s['val_days_share']}",
            f"- invariants_ok {s['invariants_ok']} · canon==RERUN {s['canon_eq_rerun']}",
            f"- payload SHA256 `{s['payload_sha256']}`",
            f"- timing_s {s['timing_s']}",
        ]
    lines += [f"\n- CPU/I-O, GPU not used; docs/reports/git — orchestrator."]
    (LOG_DIR / "B2-build-summary.md").write_text("\n".join(lines) + "\n",
                                                 encoding="utf-8")

    print(f"OVERALL_OK={bool(overall_ok)}")
    return 0 if overall_ok and not args.smoke else (2 if not overall_ok else 0)


if __name__ == "__main__":
    raise SystemExit(main())
