"""D2 «Признаки и таргеты» — ч.2: таргеты / тензор-кэш / QA (PLAN-20261219s, pre-reg T-20261219-63).

Builds the immutable 153u tensor cache (`df-d2-20261219/`) on the canonical
**hourly** object of GOAL-3 rev.2 (PLAN-20261219s): one observation per valid
hourly bar (secid, day, hour) with

* **targets** (9, ``TARGET_NAMES``): forward own-H net close-to-close returns
  (``- D0_COST_BP_RT`` = 14.5 bp RT), the 24-own-bar SL/TP barrier outcome
  (SL = entry·0.92, TP = entry·1.20, **TP ≥ 2·SL**, SL-first both-touch, gap-fill;
  entry = delay-7 fill, ``has=False`` → NaN), the ``meta_ok`` setup-success label
  and the fwd-H8 top-5 / percentile rank surrogates.  All targets at slot ``s``
  use **only** bars strictly after ``s`` (PIT-forward labels: no lookahead),
  ``test`` ≥ 2025-04-24 is never read (asserted by the panel builder + audit).

* **split**: per-slot ``{train, val}`` by chronological trading-day rank — the
  last ≤15 % of days are ``val``, the rest ``train`` (assert ``val ≤ 15 %``).

* **tensor cache**: ``features.raw`` float16 memmap (N_obs×F), ``targets.raw``
  float32 memmap (N_obs×T), ``index.parquet``, ``feature_names.json`` /
  ``target_names.json`` and a deterministic ``manifest.json`` (per-file SHA256,
  params incl. git SHA, val_end, N_obs, schema, caveats fill-vs-close and
  dividend-announcement PIT).

* **QA report** (informational, not a gate): per-feature NaN fraction by split,
  MAD-outlier counts + clip fraction, per-calendar-year mean/std of key
  features, sector / options coverage.

The **features** themselves are built by the parallel module
:mod:`nn_robot.data.hg_d2_features` (contract: ``build_feature_frame`` →
MultiIndex (secid, day, hour), columns == ``FEATURE_NAMES``) and are **not**
required by this module's own logic or tests.

Determinism: no RNG, ``kind='stable'`` sorts, dict insertion order fixed →
canon == RERUN.  CPU/I-O only; no GPU.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from nn_robot.data.hg_d0_stats import SECTOR_MAP_40
from nn_robot.data.hg_d0_stats import forward_own_returns
from nn_robot.signal.hg_portfolio_metrics import VAL_END

# ---------------------------------------------------------------------------
# frozen D2 target parameters (pre-reg T-20261219-63; do not tune)
# ---------------------------------------------------------------------------

TARGET_NAMES: list[str] = [
    "ret_net_h1", "ret_net_h4", "ret_net_h8", "ret_net_h24",
    "tp_before_sl_24", "barrier_outcome_24", "meta_ok",
    "is_top5_h8", "rank_pct_h8",
]

RET_HORIZONS: tuple[int, ...] = (1, 4, 8, 24)
BARRIER_HORIZON = 24          # up to 24 own hourly bars for the SL/TP walk
BARRIER_SL = 0.08             # SL = entry·(1 - 0.08)  (TP/SL = 2.5 ⇒ TP ≥ 2·SL)
BARRIER_TP = 0.20             # TP = entry·(1 + 0.20)
BARRIER_FILL_DELAY_MIN = 7    # canonical entry fill (ADR-0040)
COST_BP_RT = 14.5             # = D0_COST_BP_RT (net returns subtract this)
FLOAT16_ABS_LIMIT = 6.0e4     # fail-fast guard for the float16 features.raw
VAL_SPLIT_FRACTION = 0.15     # last 15 % of trading days -> 'val' (<= 15 %)

# Per-feature winsorization caps for the float16 features.raw (the CACHE is
# clipped; the raw feature frame is kept for QA outlier stats — pre-reg QA
# "выбросы (|z|>6 MAD: count + clip fraction)").  Absolute caps are PIT-safe
# (no rolling/cross-sectional statistics).  Caps cover the documented raw-lake
# value/volume scale corruption (diagnosed: VTBR/PLZL/T/GMKN/TRNFP/ROLO —
# vwap_dev up to 5.2e7 bp) and far-horizon div/exp counters.  Features not
# listed are inherently bounded (ranks/dummies/ids/flags) and only ride the
# global defensive clip at FLOAT16_ABS_LIMIT.
FEATURE_CLIP_CAPS: dict[str, float] = {
    "vwap_dev": 3000.0,          # bp: ~30% intra-hour close/VWAP deviation
    "jump_max_1m": 5000.0,       # bp: single 1m |log-ret|
    "rv_1m": 5000.0,             # bp: realized vol of 1m returns
    "skew_1m": 200.0,
    "kurt_1m": 500.0,
    "ret_1h": 5000.0,            # bp
    "ret_intraday": 5000.0,
    "ret_overnight": 5000.0,
    "ret_xs_mkt": 5000.0,
    "ret_xs_sector": 5000.0,
    "vol_z": 50.0,
    "val_z": 50.0,
    "log_value": 60.0,
    "days_to_div": 500.0,        # trading days (~2 y ahead)
    "days_to_exp": 200.0,
    "imx_ret20_pit": 1.0,
}

# QA key features (per-calendar-year stats); intersected with the frame columns
QA_KEY_FEATURES: list[str] = [
    "ret_1h", "vol_z", "log_value", "vwap_dev", "rv_1m", "rank_ret_1h",
]


def git_sha() -> str:
    """Short HEAD sha (subprocess; stable for a fixed commit)."""
    return subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                          capture_output=True, text=True).stdout.strip()


def _day_ord(d) -> int:
    """Ordinal calendar day of a ``pd.Timestamp``/datetime (days since epoch)."""
    return int(np.datetime64(pd.Timestamp(d).date(), "D").astype("int64"))


def _entry_price_map(panel, entry_table: pd.DataFrame,
                     delay: int = BARRIER_FILL_DELAY_MIN) -> np.ndarray:
    """(n, m) entry fill price for every slot; NaN where no valid delay-``delay`` fill.

    ``entry_table`` must carry the ``has`` flag — a row with ``has=False`` (or a
    missing row) yields NaN (the pre-reg: ``has=False → NaN`` for the targets).
    """
    tab = entry_table[entry_table["delay_min"] == delay]
    ep: dict[tuple, float] = {}
    for row in tab.itertuples(index=False):
        if bool(row.has):
            ep[(row.secid, pd.Timestamp(row.day), int(row.hour))] = float(row.entry_open)
    C = panel.close
    n, m = C.shape
    out = np.full((n, m), np.nan)
    for j in range(m):
        own = np.flatnonzero(np.isfinite(C[:, j]))
        if len(own) == 0:
            continue
        for s in own:
            key = (panel.secids[j], pd.Timestamp(panel.slot_day[s]),
                   int(panel.slot_hour[s]))
            v = ep.get(key)
            if v is not None:
                out[s, j] = v
    return out


def _barrier_outcomes(panel, entry_price: np.ndarray, *,
                      sl: float, tp: float, horizon: int) -> np.ndarray:
    """(n, m) barrier outcome ∈ {+1 (TP), −1 (SL), 0 (no touch to ``horizon``)}.

    Long-only walk over the **next up-to-``horizon`` own hourly bars after slot
    ``s``** (bars strictly ``> s`` — the no-lookahead invariant).  SL-first on a
    both-touch bar (ADR-0002).  Gap-fill semantics: if the exit bar opened
    *through* the resting barrier the real fill is the bar open — for the
    **outcome class** this changes nothing (the class is the first touched
    barrier), so only the class is stored here (a fill-price variant would need
    the open-high-low, see manifest caveats).  NaN where ``entry_price`` is NaN.
    """
    C, H, L = panel.close, panel.high, panel.low
    n, m = C.shape
    oc = np.full((n, m), np.nan)
    for j in range(m):
        own = np.flatnonzero(np.isfinite(C[:, j]))
        if len(own) == 0:
            continue
        hi_a = H[own, j]
        lo_a = L[own, j]
        ep = entry_price[own, j]
        n_own = len(own)
        for i in np.flatnonzero(np.isfinite(ep)):
            e = float(ep[i])
            s = int(own[i])
            slev = e * (1.0 - sl)
            tlev = e * (1.0 + tp)
            stop = min(n_own, i + 1 + horizon)
            if stop <= i + 1:
                oc[s, j] = 0.0
                continue
            w_lo = lo_a[i + 1:stop]
            w_hi = hi_a[i + 1:stop]
            slh = np.flatnonzero(w_lo <= slev)
            tph = np.flatnonzero(w_hi >= tlev)
            if slh.size and tph.size:
                oc[s, j] = -1.0 if slh[0] <= tph[0] else 1.0
            elif slh.size:
                oc[s, j] = -1.0
            elif tph.size:
                oc[s, j] = 1.0
            else:
                oc[s, j] = 0.0
    return oc


def _slot_cross_rank(panel, H: int, k: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """(is_top_k, rank_pct) of the true forward-H return per slot (surrogates).

    ``is_top_k[s, j]`` ∈ {0, 1} — the name is in the true fwd-H top-``k`` of the
    slot (top = min(k, valid) as in the D0 hold-oracle so narrow slots stay
    defined).  ``rank_pct[s, j]`` = average-tie percentile rank 0..1 of the name
    within the slot's valid fwd-H cross-section.  NaN where no fwd-H is defined.
    """
    fwd = forward_own_returns(panel.close, H)
    n, m = fwd.shape
    is_top = np.full((n, m), np.nan)
    rpct = np.full((n, m), np.nan)
    for s in range(n):
        row = fwd[s]
        fin = np.flatnonzero(np.isfinite(row))
        if len(fin) == 0:
            continue
        vals = row[fin]
        nk = min(k, len(fin))
        top = fin[np.argsort(-vals, kind="stable")[:nk]]
        is_top[s, top] = 1.0
        is_top[s, np.setdiff1d(fin, top)] = 0.0
        ranks = rankdata(vals)
        rpct[s, fin] = (ranks - 1.0) / max(len(fin) - 1.0, 1.0)
    return is_top, rpct


def build_targets(panel, entry_table: pd.DataFrame, *, H=(1, 4, 8, 24),
                  sl=0.08, tp=0.20, horizon=24, cost_rt_bp=14.5
                  ) -> dict[str, np.ndarray]:
    """All D2 targets on the hourly panel (see module docstring for semantics).

    Returns a dict whose keys are exactly ``TARGET_NAMES``; every value is an
    ``(n, m)`` float array aligned with ``panel`` slots/names.  No lookahead:
    every target of slot ``s`` is computed **only** from bars strictly after
    ``s`` (forward PIT labels).  Deterministic.
    """
    C = panel.close
    n, m = C.shape

    # -- forward net own-H returns -----------------------------------------
    out: dict[str, np.ndarray] = {}
    for h in H:
        fwd = forward_own_returns(C, int(h))
        out[f"ret_net_h{h}"] = fwd - cost_rt_bp / 1e4

    # -- SL/TP barrier walk (entry = delay-7 fill) --------------------------
    entry = _entry_price_map(panel, entry_table, delay=BARRIER_FILL_DELAY_MIN)
    oc = _barrier_outcomes(panel, entry, sl=sl, tp=tp, horizon=horizon)
    tpb = np.where(oc == 1.0, 1.0, np.where(np.isnan(oc), np.nan, 0.0))
    out["tp_before_sl_24"] = tpb
    out["barrier_outcome_24"] = oc

    # -- meta_ok = (tp_before_sl_24 == 1) ∨ (ret_net_h8 > 0) -----------------
    r8 = out["ret_net_h8"]
    meta = np.where(tpb == 1.0, 1.0, np.where(r8 > 0.0, 1.0, 0.0)).astype(float)
    meta[np.isnan(tpb) & np.isnan(r8)] = np.nan
    out["meta_ok"] = meta

    # -- fwd-H8 cross-sectional top-5 / percentile --------------------------
    is_top, rpct = _slot_cross_rank(panel, 8, k=5)
    out["is_top5_h8"] = is_top
    out["rank_pct_h8"] = rpct

    order = list(TARGET_NAMES)
    if list(out) != order:
        raise AssertionError(f"build_targets keys != TARGET_NAMES: {list(out)}")
    for name in order:
        a = np.asarray(out[name], dtype=float)
        if a.shape != (n, m):
            raise AssertionError(f"target {name} shape {a.shape} != {(n, m)}")
        out[name] = a
    return out


def split_labels(panel) -> np.ndarray:
    """Per-slot ``'train'``/``'val'`` by trading-day rank (assert val ≤ 15 %).

    Days sorted by rank; the *last* ``floor(n_days·0.15)`` days → ``val``, all
    earlier → ``train``.  ``val ≤ 15 %`` holds by construction (floor) and is
    asserted.  Deterministic; no RNG.
    """
    days = np.unique(panel.day_idx)
    n_days = len(days)
    n_val = int(np.floor(n_days * VAL_SPLIT_FRACTION))
    val_share = n_val / max(n_days, 1)
    if val_share > VAL_SPLIT_FRACTION + 1e-12:
        raise AssertionError(f"val share {val_share:.4f} > {VAL_SPLIT_FRACTION}")
    first_val = int(days[-n_val]) if n_val > 0 else int(days[-1] + 1)
    return np.where(panel.day_idx >= first_val, "val", "train")


# ---------------------------------------------------------------------------
# tensor cache
# ---------------------------------------------------------------------------


def _slot_key(days_ord: np.ndarray, hours: np.ndarray) -> np.ndarray:
    """Unique integer (calendar-day, hour) key — collision-free for hour ≤ 23."""
    return days_ord * 40 + hours


def _obs_slot_col(feature_frame: pd.DataFrame, panel) -> tuple[np.ndarray, np.ndarray]:
    """(slot_row, name_col) of every feature-frame row (index → panel cell)."""
    if len(feature_frame) == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    idx = feature_frame.index
    fr = idx.to_frame(index=False)
    secids = fr["secid"].to_numpy()
    day64 = pd.to_datetime(fr["day"]).to_numpy(dtype="datetime64[us]")
    hours = fr["hour"].to_numpy(dtype=np.int64)

    col_of = {s: i for i, s in enumerate(panel.secids)}
    try:
        col_arr = np.fromiter((col_of[s] for s in secids), dtype=np.int64,
                              count=len(secids))
    except KeyError as exc:
        raise AssertionError(f"feature index contains secid unknown to the panel: {exc}")

    dord_slots = np.array([_day_ord(d) for d in panel.slot_day], dtype=np.int64)
    hour_slots = panel.slot_hour.astype(np.int64)
    tables: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for j in range(panel.m):
        rows = np.flatnonzero(panel.valid[:, j])
        if len(rows) == 0:
            continue
        keys = _slot_key(dord_slots[rows], hour_slots[rows])
        order = np.argsort(keys, kind="stable")
        tables[j] = (keys[order], rows[order])

    keys = _slot_key(day64.astype("int64") // 86_400_000_000, hours)
    slot_arr = np.full(len(secids), -1, dtype=np.int64)
    for j in np.unique(col_arr):
        sel = np.flatnonzero(col_arr == j)
        ksel, rsel = tables[j]
        pos = np.searchsorted(ksel, keys[sel], side="left")
        ok = np.zeros(len(sel), dtype=bool)
        np.greater_equal(pos, 0, out=ok)
        ok &= pos < len(ksel)
        ok &= ksel[np.clip(pos, 0, len(ksel) - 1)] == keys[sel]
        if not ok.all():
            bad = int(np.count_nonzero(~ok))
            raise AssertionError(
                f"feature index does not align with the panel valid bars "
                f"({bad} rows unknown for column {panel.secids[j]})")
        slot_arr[sel] = rsel[pos]
    return slot_arr, col_arr


def _write_raw(path: Path, arr: np.ndarray, dtype) -> None:
    """Write ``arr`` into a fresh memmap of ``dtype`` at ``path`` (persisted)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    mm = np.memmap(path, dtype=dtype, mode="w+", shape=arr.shape)
    mm[:] = arr
    mm.flush()
    del mm


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_tensor_cache(out_dir, feature_frame: pd.DataFrame,
                       target_arrays: dict[str, np.ndarray], panel, split,
                       *, feature_names: list[str], target_names: list[str],
                       params: dict) -> dict:
    """Write the immutable D2 tensor cache; returns the ``manifest.json`` dict.

    Layout (all deterministic): ``features.raw`` float16 memmap (N_obs×F),
    ``targets.raw`` float32 memmap (N_obs×T), ``index.parquet`` (secid, day,
    hour, slot_row, name_col, split), ``feature_names.json``/``target_names.json``
    and ``manifest.json`` (per-file SHA256 + params + git SHA + val_end + N_obs +
    schema + caveats).  ``params`` is merged verbatim (fixed insertion order).
    """
    out_dir = Path(out_dir)
    if set(feature_frame.columns) != set(feature_names):
        raise AssertionError(
            f"feature_frame columns != feature_names: "
            f"{set(feature_frame.columns) ^ set(feature_names)}")
    slot_arr, col_arr = _obs_slot_col(feature_frame, panel)
    n_obs = len(feature_frame)
    if n_obs != int(slot_arr.shape[0]):
        raise AssertionError("obs count mismatch")

    # --- features matrix (reordered to feature_names, float16) --------------
    X = feature_frame[feature_names].to_numpy(dtype=np.float32, copy=True)
    if X.shape != (n_obs, len(feature_names)):
        raise AssertionError("features matrix shape mismatch")

    # --- winsorize for float16 (cache only; raw frame kept for QA outliers) --
    clip_stats: dict[str, int] = {}
    for j, name in enumerate(feature_names):
        cap = FEATURE_CLIP_CAPS.get(name)
        if cap is None:
            continue
        col = X[:, j]
        f = np.isfinite(col)
        cnt = int(np.count_nonzero(np.abs(col[f]) > cap))
        if cnt:
            clip_stats[name] = cnt
            X[:, j] = np.clip(col, -cap, cap)
    n_safe = int(np.count_nonzero(np.abs(X[np.isfinite(X)])
                                  > FLOAT16_ABS_LIMIT))
    if n_safe:
        X = np.clip(X, -FLOAT16_ABS_LIMIT, FLOAT16_ABS_LIMIT)
    n_clipped = int(sum(clip_stats.values()))

    amax = float(np.nanmax(np.abs(X))) if X.size else 0.0
    if np.isfinite(amax) and amax > FLOAT16_ABS_LIMIT:
        raise ValueError(
            f"feature abs max {amax:.3g} exceeds float16 safety {FLOAT16_ABS_LIMIT}")

    # --- targets matrix ------------------------------------------------------
    T = len(target_names)
    Y = np.empty((n_obs, T), dtype=np.float32)
    for t, name in enumerate(target_names):
        a = np.asarray(target_arrays[name], dtype=float)
        Y[:, t] = a[slot_arr, col_arr]

    # --- files ----------------------------------------------------------------
    feat_path = out_dir / "features.raw"
    tgt_path = out_dir / "targets.raw"
    _write_raw(feat_path, X, np.float16)
    _write_raw(tgt_path, Y, np.float32)
    # memmap is not closed with msync on Windows before read_bytes; force close
    # is handled by ``del mm`` — re-open to hash / read shape directly.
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
    fn_path.write_text(json.dumps(list(feature_names), ensure_ascii=False,
                                  indent=2), encoding="utf-8")
    tn_path.write_text(json.dumps(list(target_names), ensure_ascii=False,
                                  indent=2), encoding="utf-8")

    files = {}
    for path in (feat_path, tgt_path, idx_path, fn_path, tn_path):
        files[path.name] = {
            "sha256": _sha256(path),
            "size_bytes": int(path.stat().st_size),
        }
    files["features.raw"]["dtype"] = "float16"
    files["features.raw"]["shape"] = list(X.shape)
    files["features.raw"]["n_nan"] = int(np.isnan(X).sum())
    files["targets.raw"]["dtype"] = "float32"
    files["targets.raw"]["shape"] = list(Y.shape)
    files["targets.raw"]["n_nan"] = int(np.isnan(Y).sum())

    manifest = {
        "dataset": "df-d2-20261219",
        "wave": "D2",
        "pre_reg": "T-20261219-63",
        "git_sha": git_sha(),
        "val_end": str(VAL_END),
        "N_obs": int(n_obs),
        "n_names": int(panel.m),
        "n_slots": int(panel.n),
        "files": files,
        "params": dict(params),
        "shape": {"features": list(X.shape), "targets": list(Y.shape)},
        "clip": {
            "policy": "absolute PIT-safe winsorization applied to the float16 "
                      "cache only; the raw feature frame is kept for QA outlier "
                      "stats (pre-reg D2 QA: count + clip fraction)",
            "caps": dict(FEATURE_CLIP_CAPS),
            "n_clipped_total": n_clipped,
            "clip_fraction": round(n_clipped / max(n_obs, 1), 6),
            "per_feature_counts": clip_stats,
        },
        "schema": {
            "row_axis": "valid hourly bar (secid, day, hour); index.parquet maps row -> (slot_row, name_col, split)",
            "index_columns": ["secid", "day", "hour", "slot_row", "name_col", "split"],
            "features_dtype": "float16",
            "targets_dtype": "float32",
            "features": list(feature_names),
            "targets": list(target_names),
        },
        "caveats": [
            "ret_net_h*: forward own-H close-to-close net of 14.5 bp RT (D0_COST_BP_RT); "
            "fill-vs-close caveat — the decision/entry is the delay=7 first-1m fill, the "
            "return is measured from the hourly close of the decision bar (oracle-layer "
            "semantics of D0).",
            "tp_before_sl_24/barrier_outcome_24: long-only SL/TP walk over the NEXT up-to-24 "
            "own hourly bars strictly after the decision slot; SL=entry*0.92, TP=entry*1.20 "
            "(TP>=2*SL), SL-first both-touch (ADR-0002); no exit within the horizon -> 0; "
            "entry = delay-7 fill, has=False -> NaN. Gap-fill (exit-bar open through the "
            "barrier -> open fill) affects the fill price only; the outcome class is "
            "unchanged and only the class is stored.",
            "meta_ok = (tp_before_sl_24==1) OR (ret_net_h8>0); NaN where both are NaN.",
            "is_top5_h8/rank_pct_h8: surrogates from the true forward-H8 cross-section "
            "(forward-looking labels, analysis only).",
            "split: chronological trading-day ranks — last <=15% of days -> val, rest -> train; "
            "no test days (hard-cut <= VAL_END 2025-04-23).",
            "dividend PIT: ex = last_buy_date+1; days_to_div uses the DIV lake ex-dates — "
            "announcement (declared_date) is NOT enforced, so days_to_div may reference an "
            "ex-date announced after slot s (advisory - forward-PIT caveat, see hg_d2_features).",
            "manifest.json is not self-hashed (a manifest cannot contain a stable hash of "
            "itself - circular by construction; the A1 verifier flagged that a former "
            "self-entry carried a stale sha/size of an earlier draft). Integrity of "
            "manifest.json itself is enforced via the canon payload sha256 and canon==RERUN "
            "byte-determinism; ``files`` lists the 5 data/name files with per-file sha256.",
        ],
    }
    man_path = out_dir / "manifest.json"
    man_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2,
                                   default=str), encoding="utf-8")
    return manifest


# ---------------------------------------------------------------------------
# QA report (informational, not a gate)
# ---------------------------------------------------------------------------


def _year_of(day64: np.ndarray) -> np.ndarray:
    return day64.astype("datetime64[Y]").astype(np.int64) + 1970


def qa_report(feature_frame: pd.DataFrame, target_arrays: dict[str, np.ndarray],
              panel, split) -> dict:
    """QA diagnostics: NaN-by-split, MAD outliers, per-year stats, coverage."""
    slot_arr, col_arr = _obs_slot_col(feature_frame, panel)
    split_arr = split[slot_arr]
    n_obs = len(feature_frame)
    feat_names = list(feature_frame.columns)
    X = feature_frame.to_numpy(dtype=np.float64)

    # --- NaN fraction by split ---------------------------------------------
    nan_split: dict[str, dict[str, float | None]] = {"train": {}, "val": {}}
    for i, name in enumerate(feat_names):
        x = X[:, i]
        for sp in ("train", "val"):
            m = split_arr == sp
            if not bool(m.any()):
                nan_split[sp][name] = None
                continue
            nan_split[sp][name] = round(float(np.isnan(x[m]).mean()), 5)

    # --- MAD outliers (|z| > 6 MAD): count + clip fraction ------------------
    outliers: dict[str, dict] = {}
    for i, name in enumerate(feat_names):
        x = X[:, i]
        fin = x[np.isfinite(x)]
        if len(fin) < 4:
            outliers[name] = {"n_outliers": None, "clip_fraction": None,
                              "median": None, "mad": None,
                              "note": "too few finite values"}
            continue
        med = float(np.median(fin))
        mad = float(np.median(np.abs(fin - med)))
        if mad <= 0.0:
            outliers[name] = {"n_outliers": 0, "clip_fraction": 0.0,
                              "median": round(med, 6), "mad": 0.0,
                              "note": "constant feature (MAD=0)"}
            continue
        n_out = int(np.sum(np.abs(fin - med) > 6.0 * mad))
        outliers[name] = {"n_outliers": n_out,
                          "clip_fraction": round(n_out / len(fin), 5),
                          "median": round(med, 6), "mad": round(mad, 6),
                          "threshold": round(6.0 * mad, 6)}

    # --- per-calendar-year mean/std of key features --------------------------
    year = _year_of(pd.to_datetime(
        feature_frame.index.get_level_values("day")).to_numpy(dtype="datetime64[us]"))
    year_stats: dict[str, dict] = {}
    for name in QA_KEY_FEATURES:
        if name not in feat_names:
            continue
        x = X[:, feat_names.index(name)]
        rows = {}
        for y in np.unique(year[np.isfinite(x)]):
            m = (year == y) & np.isfinite(x)
            rows[str(int(y))] = {"mean": round(float(np.mean(x[m])), 5),
                                 "std": round(float(np.std(x[m])), 5),
                                 "n": int(m.sum())}
        year_stats[name] = rows

    # --- coverage -------------------------------------------------------------
    secids = list(feature_frame.index.get_level_values("secid").unique())
    within = [sid for sid in secids if sid in SECTOR_MAP_40]
    names_share = round(len(within) / len(secids), 4) if secids else None
    s = np.asarray([panel.secids[int(c)] for c in col_arr])
    obs_cov = round(float(np.isin(s, list(SECTOR_MAP_40)).mean()), 4) if n_obs else None
    opts_cov = None
    if "opts_cov" in feat_names:
        oc = X[:, feat_names.index("opts_cov")]
        fin = np.isfinite(oc)
        opts_cov = round(float(np.nanmean(oc)), 4) if bool(fin.any()) else None

    # --- target NaN share over obs --------------------------------------------
    tgt_nan = {}
    for name, a in target_arrays.items():
        a2 = np.asarray(a, dtype=float)
        tgt_nan[name] = round(float(np.isnan(a2[slot_arr, col_arr]).mean()), 5) \
            if n_obs else None

    return {
        "n_obs": int(n_obs),
        "n_features": int(len(feat_names)),
        "n_targets": int(len(target_arrays)),
        "nan_fraction_by_split": nan_split,
        "outliers_mad6": outliers,
        "year_stats": year_stats,
        "coverage": {
            "sector": {
                "map_size": len(SECTOR_MAP_40),
                "names_in_map": len(within),
                "names_share": names_share,
                "obs_share": obs_cov,
            },
            "options": {"opts_cov_mean": opts_cov},
        },
        "target_nan_share": tgt_nan,
    }


def __all__() -> list[str]:
    return ["TARGET_NAMES", "RET_HORIZONS", "BARRIER_HORIZON", "BARRIER_SL",
            "BARRIER_TP", "BARRIER_FILL_DELAY_MIN", "COST_BP_RT",
            "build_targets", "split_labels", "write_tensor_cache", "qa_report"]
