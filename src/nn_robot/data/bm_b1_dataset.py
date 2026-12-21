"""B2 ``df-b1`` «BIGMOVE sequences» dataset module — PLAN-20261221u (pre-reg T-20261221-74).

Builds the frozen **sequence** tensors that feed the BIGMOVE model waves (B3/B4):
history + cross-section + sub-hour microstructure + extended targets.  Two builds
share this module (the thin runner ``scripts/diag/bm_b2_build_20261221.py`` makes
both and enforces canon == RERUN ``×2``):

* **df-b1 (153u)** — obs-grid and rows are **exactly** df-h1's ``index.parquet``
  (``N_obs`` = 1 197 785); the 62-feature hourly vectors are inherited from the
  frozen df-h1 ``features.raw`` (reference SHA256 in the manifest; the sequence
  tensor is a *derived* tensor, float16), so no ``features.raw`` is re-written.
* **df-b1-u247** — same spec on a panel of 1m-lake names with ≥ 1000 trading days
  ≤ ``VAL_END``; the 62 features are rebuilt from scratch via
  ``nn_robot.data.hg_d2h1_features.build_feature_frame`` over the lake-derived
  hourly cache (same builder that made ``hg_hourly_300.parquet``).

Per observation row (a valid hourly bar of a name) the module emits four tensors
plus targets (all aligned with the row index; no lookahead; ``test`` ≥ 2025-04-24
never touched — hard-cut asserted):

1. **hourly_seq.raw** ``(N, 32, 62)`` float16 — the 32 **strictly-prior** own-bar
   62-feature vectors (NaN lead-padding where a name has < 32 prior bars).
2. **subhour_5m.raw** ``(N, 36, 8)`` / **subhour_15m.raw** ``(N, 12, 8)`` float32 —
   5m/15m aggregates over the 3-hour window ``[T_close−3h, T_close)``,
   ``T_close = day + (hour+1)h`` (MSK): ret / range / volume / value / vwap-dev /
   BVC signed volume / amihud / range-pos.  **subhour_auc.raw** ``(N, 4)`` — the
   day's opening auction (10:00, PIT for slots with hour ≥ 10) and closing-auction
   proxy (18:45–18:49, PIT for slots with hour ≥ 18): ret + vol-share each.
   This branch is separate so it can be ablated.
3. **cross_section.raw** ``(N, 31)`` float32 — per-slot ranks + demeaned of the 5
   key features (``ret_1h, vwap_dev, vol_z, rv_1m, bvc_signed_vol``) and a market
   token (EW market return, breadth, dispersion, hour-of-day one-hot, overnight
   gap z).
4. **targets.raw** ``(N, 23)`` float32 — see :data:`TARGET_NAMES`.

Determinism: no RNG; ``kind='stable'`` sorts; the runner runs the whole build
twice into separate dirs and asserts byte-identical payloads.  CPU/I-O only —
no GPU.

PIT / split invariants (encoded in the runner):
* hard-cut ``VAL_END`` = 2025-04-23 asserted whenever a lake/hourly file is read;
* the split is **inherited from df-h1** for the 153u build (canonical last-≤15 %
  trading days → ``val``; n_test=0).  Pre-reg note: 2023-09-12 is
  ``TRAIN_LIQ_END`` (the *liquidity-median* boundary), **not** the dataset split
  boundary; the frozen df-h1 split (val since 2024-06-04) is kept because the
  obs-grid must be EXACTLY df-h1's index.parquet.
* targets at slot ``s`` use only own bars strictly after ``s`` (barriers/walks
  start at ``i+1``); entry price = the canonical delay-7 fill (``has=False`` → NaN).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from nn_robot.data import hg_d2h1_features as fh
from nn_robot.data.hg_d0_stats import _own_mapped, forward_own_returns
from nn_robot.signal.hg_hourly_judge import HourlyPanel

# ---------------------------------------------------------------------------
# frozen parameters (pre-reg T-20261221-74; do not tune)
# ---------------------------------------------------------------------------

SEQ_L = 32                        # hourly-sequence length (own prior bars)
SEQ_DTYPE = np.float16
SH_DTYPE = np.float32             # raw scales (volume/value) — float32 safe
CS_DTYPE = np.float32
TG_DTYPE = np.float32

SUBHOUR_WINDOW_H = 3              # window = [T_close−3h, T_close)
SH_N5 = 36                        # 5m buckets over the window (3 h × 12)
SH_N15 = 12                       # 15m buckets over the window (3 h × 4)
SH_NFEAT = 8

# sub-hour aggregate features (8)
SH_FEATURES: list[str] = [
    "ret", "range", "volume", "value", "vwap_dev", "bvc", "amihud", "range_pos",
]

# cross-section columns (31)
CS_KEY_FEATURES: list[str] = [
    "ret_1h", "vwap_dev", "vol_z", "rv_1m", "bvc_signed_vol",
]
MKT_HOURS: tuple[int, ...] = tuple(range(7, 24))           # 7..23 (17)
CS_NAMES: list[str] = [f"rank_{f}" for f in CS_KEY_FEATURES] + \
    [f"dem_{f}" for f in CS_KEY_FEATURES] + \
    ["mkt_ew_ret", "mkt_breadth", "mkt_dispersion"] + \
    [f"hod_{h}" for h in MKT_HOURS] + ["overnight_gap_z"]

# targets
COST_BP_RT = fh.COST_BP_RT                                # 14.5 bp round-trip
BARRIER_SL = 0.02
BARRIER_TP4 = 0.04
BARRIER_TP6 = 0.06
BIG_PCTS = (2, 4, 6, 8)
MFE_MAE_HORIZON = 24

TARGET_NAMES: list[str] = [
    "ret_net_h16", "ret_net_h24",
    "rank_pct_h16", "rank_pct_h24",
    "barrier_SL2_TP4_H16", "barrier_SL2_TP4_H24", "barrier_SL2_TP6_H24",
    "tp_before_sl_16", "tp_before_sl_24",
    "big_2pct_H16", "big_4pct_H16", "big_6pct_H16", "big_8pct_H16",
    "big_2pct_H24", "big_4pct_H24", "big_6pct_H24", "big_8pct_H24",
    "absret_h16", "absret_h24",
    "mfe_h24", "mae_h24",
    "dir_h16", "dir_h24",
]

# no-lookahead QA (structural probes; thresholds removed — see the QA section)

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _write_block_memmap(path: Path, shape: tuple, dtype: np.dtype):
    """Create a persisted NaN-filled memmap of ``shape`` and return it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    mm = np.memmap(path, dtype=dtype, mode="w+", shape=shape)
    mm[...] = np.nan
    mm.flush()
    return mm


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    from scipy.stats import spearmanr
    rho, _ = spearmanr(a, b)
    return float(rho) if np.isfinite(rho) else 0.0


# ---------------------------------------------------------------------------
# 1 — hourly sequence tensor (derived from the frozen 62-feature vectors)
# ---------------------------------------------------------------------------


def build_hourly_seq(X: np.ndarray, row_secids: np.ndarray, seq_len: int = SEQ_L,
                     dtype=SEQ_DTYPE, out_path: Path | None = None):
    """(N, seq_len, F) tensor of strictly-prior own-bar feature vectors.

    ``X`` is the feature matrix (N, F) in **chronological per-name row order**
    (df-b1: df-h1 ``features.raw`` + its index are already (secid, day, hour)-
    sorted; u247: the freshly built frame is equally sorted).  For each row the
    ``seq_len`` strictly-prior rows of the same secid are taken; rows with fewer
    prior bars get NaN lead-padding.

    Returns the tensor as a numpy array, or writes it to ``out_path`` memmap and
    returns None.
    """
    N, F = X.shape
    secids = row_secids
    change = np.ones(N, dtype=bool)
    if N > 1:
        change[1:] = secids[1:] != secids[:-1]
    starts = np.flatnonzero(change)
    ends = np.append(starts[1:], N)
    if out_path is None:
        out = np.full((N, seq_len, F), np.nan, dtype=dtype)
        use_mm = False
    else:
        out = _write_block_memmap(out_path, (N, seq_len, F), dtype)
        use_mm = True
    for st, en in zip(starts, ends):
        block = X[st:en]
        L = en - st
        pad = np.full((seq_len, F), np.nan, dtype=block.dtype)
        padded = np.vstack([pad, block])
        win = np.stack([padded[i:i + seq_len] for i in range(L)], axis=0)
        # float16 casting of raw float32 scales can overflow (near-zero VWAP
        # denominators ~5e7 > float16 max 65504): clip to the float16 finite
        # range (NaN preserved) instead of producing +-inf.
        win = np.clip(win, -F16_MAX, F16_MAX)
        out[st:en] = win.astype(dtype, copy=False)
    if use_mm:
        out.flush()
        del out
        return None
    return out


# ---------------------------------------------------------------------------
# 2 — sub-hour branch (5m / 15m / auctions) from the 1m lake
# ---------------------------------------------------------------------------


def _name_5m_15m(c: pd.DataFrame, val_dord: int):
    """5m/15m aggregated features of one name over the whole ≤ ``val_dord`` lake.

    ``c`` carries ``begin`` (UTC), ``open``, ``high``, ``low``, ``close``,
    ``volume``, ``value``.  MSK wall-clock minutes; day-ordinal = the MSK day.
    Returns two frames indexed by integer bucket keys ``day_ord*R + min//A``
    (R = buckets/day: 288 for 5m, 96 for 15m) with the :data:`SH_FEATURES`
    columns (keys sorted ascending).
    """
    dex = pd.to_datetime(c["begin"], utc=True) + pd.Timedelta(hours=fh._MSK_OFFSET_H)
    msk_min = (dex.dt.hour * 60 + dex.dt.minute).to_numpy(dtype=np.int64)
    day_na = dex.dt.normalize().dt.tz_localize(None)
    day_ord = (day_na.to_numpy(dtype="datetime64[us]").astype("int64")
               // 86_400_000_000)
    o = c["open"].to_numpy(float)
    cl = c["close"].to_numpy(float)
    hi = c["high"].to_numpy(float)
    lo = c["low"].to_numpy(float)
    volume = c["volume"].to_numpy(float)
    value = c["value"].to_numpy(float)
    keep = ((day_ord <= val_dord) & np.isfinite(o) & np.isfinite(cl)
            & np.isfinite(hi) & np.isfinite(lo) & np.isfinite(volume)
            & np.isfinite(value) & (volume > 0))
    if not bool(np.any(keep)):
        empty = pd.DataFrame(np.empty((0, SH_NFEAT), dtype=float),
                             columns=SH_FEATURES)
        return empty, empty

    sign = fh._bvc_sign(o, cl, volume)
    d = pd.DataFrame({
        "dord": day_ord[keep], "min": msk_min[keep],
        "o": o[keep], "c": cl[keep], "h": hi[keep], "l": lo[keep],
        "volume": volume[keep], "value": value[keep],
        "sv": (sign * volume)[keep], "cpv": (cl * volume)[keep],
    }).sort_values(["dord", "min"], kind="stable")

    def agg(per_day: int, bucket_min: int) -> pd.DataFrame:
        gk = d["dord"] * per_day + d["min"] // bucket_min
        g = d.assign(gk=gk).groupby("gk", sort=True).agg(
            o=("o", "first"), c=("c", "last"), h=("h", "max"), l=("l", "min"),
            volume=("volume", "sum"), value=("value", "sum"),
            sv=("sv", "sum"), cpv=("cpv", "sum"))
        g["ret"] = g["c"] / np.maximum(g["o"], 1e-12) - 1.0
        g["range"] = g["h"] / np.maximum(g["l"], 1e-12) - 1.0
        vw = g["cpv"] / np.maximum(g["volume"], 1e-12)
        g["vwap_dev"] = g["c"] / np.maximum(vw, 1e-12) - 1.0
        g["bvc"] = g["sv"] / np.maximum(g["volume"], 1e-12)
        g["amihud"] = g["ret"].abs() / np.maximum(g["value"], 1e-9)
        sp = g["h"] - g["l"]
        g["range_pos"] = (g["c"] - g["l"]) / np.maximum(sp, 1e-12)
        return g[SH_FEATURES]

    return agg(288, 5), agg(96, 15)


def _name_auction(c: pd.DataFrame, val_dord: int
                  ) -> tuple[np.ndarray, np.ndarray]:
    """PIT auctions of one name: (day_ord_int, [open_ret, open_volshare,
    close_ret, close_volshare]).  Reuses ``hg_d2h1_features._name_1m_h1`` (byte
    parity with df-h1 auction features); open auction from the (day_ord, 10)
    bucket, close-auction proxy from the (day_ord, 18) bucket.
    """
    bf = fh._name_1m_h1(c, val_dord)
    open_d: dict[int, tuple[float, float]] = {}
    close_d: dict[int, tuple[float, float]] = {}
    if not bf.empty:
        dd = bf.index.get_level_values("day_ord").to_numpy(dtype=np.int64)
        hh = bf.index.get_level_values("hour").to_numpy(dtype=np.int64)
        for m, store, cols in ((hh == 10, open_d, ("auc_open_ret",
                                                   "auc_open_vol_share")),
                               (hh == 18, close_d, ("auc_close_ret",
                                                    "auc_close_vol_share"))):
            if not bool(m.any()):
                continue
            for d, r, s in zip(dd[m],
                               np.asarray(bf[cols[0]][m], float),
                               np.asarray(bf[cols[1]][m], float)):
                store[int(d)] = (float(r), float(s))
    if not open_d and not close_d:
        return np.empty(0, dtype=np.int64), np.empty((0, 4), dtype=float)
    rows = []
    for d in sorted(set(open_d) | set(close_d)):
        o_r = open_d.get(d, (np.nan, np.nan))
        c_r = close_d.get(d, (np.nan, np.nan))
        rows.append((d, o_r[0], o_r[1], c_r[0], c_r[1]))
    arr = np.asarray(rows, dtype=float)
    return arr[:, 0].astype(np.int64), arr[:, 1:]


def _assemble_buckets(slots: np.ndarray, g: pd.DataFrame, per_day: int,
                      buckets_per_hour: int, n_buckets: int) -> np.ndarray:
    """Assemble the (K, n_buckets, 8) window tensor for one resolution."""
    K = slots.shape[0]
    out = np.full((K, n_buckets, SH_NFEAT), np.nan, dtype=np.float32)
    if K == 0 or len(g) == 0:
        return out
    keys = g.index.to_numpy(dtype=np.int64)
    vals = np.asarray(g.to_numpy(dtype=np.float64))
    # start bucket of slot h: min//A starts at (h-2)*60/A = (buckets_per_hour)*(h-2)
    dord = slots[:, 0]
    hour = slots[:, 1]
    k0 = dord * per_day + hour * buckets_per_hour - 2 * buckets_per_hour
    kk = k0[:, None] + np.arange(n_buckets)[None, :]      # (K, B)
    pos = np.searchsorted(keys, kk.ravel(), side="left").reshape(K, n_buckets)
    hit = (pos < len(keys)) & (
        keys[np.clip(pos, 0, len(keys) - 1)] == kk)
    out[hit] = vals[np.clip(pos[hit], 0, len(keys) - 1), :]
    return out


def assemble_subhour(slots: np.ndarray, g5: pd.DataFrame, g15: pd.DataFrame,
                     auc_days: np.ndarray, auc_vals: np.ndarray,
                     ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-slot sub-hour tensors.  ``slots``: (K, 2) int (day_ord, hour).
    Returns (K, 36, 8), (K, 12, 8), (K, 4) as float32.
    """
    out5 = _assemble_buckets(slots, g5, 288, 12, SH_N5)
    out15 = _assemble_buckets(slots, g15, 96, 4, SH_N15)
    K = slots.shape[0]
    outa = np.full((K, 4), np.nan, dtype=np.float32)
    if K:
        auc = {int(d): (float(a[0]), float(a[1]), float(a[2]), float(a[3]))
               for d, a in zip(auc_days, auc_vals)}
        hour = slots[:, 1]
        for k, dord in enumerate(slots[:, 0]):
            v = auc.get(int(dord))
            if v is None:
                continue
            if hour[k] >= 10:
                outa[k, 0], outa[k, 1] = v[0], v[1]
            if hour[k] >= 18:
                outa[k, 2], outa[k, 3] = v[2], v[3]
    return out5, out15, outa


# ---------------------------------------------------------------------------
# 3 — cross-section branch
# ---------------------------------------------------------------------------


def _slot_rank_and_demean(X5: np.ndarray, slot_arr: np.ndarray) -> np.ndarray:
    """(N, 10): per-slot [rank(f) | demeaned(f)] for the 5 key features."""
    N = X5.shape[0]
    out = np.full((N, 10), np.nan, dtype=np.float64)
    slots = np.unique(slot_arr)
    for s in slots:
        m = np.flatnonzero(slot_arr == s)
        for f in range(5):
            col = X5[m, f]
            fin = np.isfinite(col)
            if not fin.any():
                continue
            v = col[fin]
            r = np.empty_like(v)
            order = np.argsort(v, kind="stable")
            r[order] = np.arange(1, len(v) + 1)
            pct = (r - 1.0) / max(len(v) - 1, 1)
            out[m[fin], f] = pct
            mu = float(np.mean(v))
            out[m[fin], 5 + f] = v - mu
    return out


def build_cross_section(X5: np.ndarray, ew_breath_disp: np.ndarray,
                        slot_hour: np.ndarray, ovn_gap_z: np.ndarray,
                        slot_arr: np.ndarray, dtype=CS_DTYPE) -> np.ndarray:
    """(N, 31) cross-section tensor (see :data:`CS_NAMES`)."""
    N = X5.shape[0]
    out = np.full((N, 31), np.nan, dtype=dtype)
    rd = _slot_rank_and_demean(X5, slot_arr)
    out[:, 0:10] = rd
    out[:, 10] = ew_breath_disp[:, 0]
    out[:, 11] = ew_breath_disp[:, 1]
    out[:, 12] = ew_breath_disp[:, 2]
    for k, hh in enumerate(MKT_HOURS):
        out[:, 13 + k] = (slot_hour == hh).astype(np.float32)
    out[:, 30] = ovn_gap_z
    return out


# ---------------------------------------------------------------------------
# 4 — targets
# ---------------------------------------------------------------------------


def _tp_flag(oc: np.ndarray) -> np.ndarray:
    return np.where(oc == 1.0, 1.0, np.where(np.isnan(oc), np.nan, 0.0))


def _mfemae(panel: HourlyPanel, entry: np.ndarray, horizon: int = MFE_MAE_HORIZON
            ) -> tuple[np.ndarray, np.ndarray]:
    """(mfe, mae) from the delay-7 entry price over the next ≤ ``horizon`` own
    bars strictly after the slot (long-excursion view).  NaN where entry NaN."""
    C, H, L = panel.close, panel.high, panel.low
    n, m = C.shape
    mfe = np.full((n, m), np.nan)
    mae = np.full((n, m), np.nan)
    for j in range(m):
        own = np.flatnonzero(np.isfinite(C[:, j]))
        if len(own) == 0:
            continue
        hi_a = H[own, j]
        lo_a = L[own, j]
        ep = entry[own, j]
        for i in np.flatnonzero(np.isfinite(ep)):
            e = float(ep[i])
            s = int(own[i])
            stop = min(len(own), i + 1 + horizon)
            if stop <= i + 1:
                continue
            w = np.arange(i + 1, stop)
            mfe[s, j] = float(np.max(hi_a[w]) / e - 1.0)
            mae[s, j] = float(np.min(lo_a[w]) / e - 1.0)
    return mfe, mae


def build_targets(panel: HourlyPanel, entry_table: pd.DataFrame) -> dict[str, np.ndarray]:
    """All df-b1 targets (see :data:`TARGET_NAMES`) on the hourly panel.

    Conventions (df-h1 parity where a column exists there):
    * ``ret_net_hH`` — forward own-H close-to-close net of 14.5 bp RT;
    * ``rank_pct_hH`` — per-slot pct rank of the net return;
    * ``barrier_SL*_TP*_H*`` — SL-first barrier outcome over the next ≤H own bars
      from the delay-7 fill entry ({0=SL, 1=TP, 2=timeout}; NaN where entry NaN);
    * ``tp_before_sl_16/24`` — (barrier == 1) flag of the SL2/TP4 walk;
    * ``big_Xpct_H16/H24`` — (|gross fwd H close-to-close| ≥ X/100) flag;
    * ``absret_hH`` — |gross fwd H|; ``dir_hH`` — (ret_net_hH > 0) flag;
    * ``mfe_h24``/``mae_h24`` — max/min excursion of (high or low − entry)/entry
      over the next ≤24 own bars (long view; NaN where entry NaN).
    """
    C = panel.close
    n, m = C.shape
    out: dict[str, np.ndarray] = {}
    cost = COST_BP_RT / 1e4

    g16 = forward_own_returns(C, 16)
    g24 = forward_own_returns(C, 24)
    n16 = g16 - cost
    n24 = g24 - cost
    out["ret_net_h16"] = n16
    out["ret_net_h24"] = n24
    out["rank_pct_h16"] = fh._slot_pct_rank(n16)
    out["rank_pct_h24"] = fh._slot_pct_rank(n24)

    entry = fh._entry_price_map(panel, entry_table, delay=fh.FILL_DELAY_MIN)
    b16 = fh._barrier_outcomes(panel, entry, sl=BARRIER_SL, tp=BARRIER_TP4, horizon=16)
    b24 = fh._barrier_outcomes(panel, entry, sl=BARRIER_SL, tp=BARRIER_TP4, horizon=24)
    b24t6 = fh._barrier_outcomes(panel, entry, sl=BARRIER_SL, tp=BARRIER_TP6,
                                 horizon=24)
    out["barrier_SL2_TP4_H16"] = b16
    out["barrier_SL2_TP4_H24"] = b24
    out["barrier_SL2_TP6_H24"] = b24t6
    out["tp_before_sl_16"] = _tp_flag(b16)
    out["tp_before_sl_24"] = _tp_flag(b24)

    abs16 = np.abs(g16)
    abs24 = np.abs(g24)
    for x in BIG_PCTS:
        b16x = np.where(abs16 >= x / 100.0, 1.0, 0.0)
        b16x[np.isnan(abs16)] = np.nan
        out[f"big_{x}pct_H16"] = b16x
    for x in BIG_PCTS:
        b24x = np.where(abs24 >= x / 100.0, 1.0, 0.0)
        b24x[np.isnan(abs24)] = np.nan
        out[f"big_{x}pct_H24"] = b24x
    out["absret_h16"] = abs16
    out["absret_h24"] = abs24

    mfe, mae = _mfemae(panel, entry, MFE_MAE_HORIZON)
    out["mfe_h24"] = mfe
    out["mae_h24"] = mae

    d16 = np.where(n16 > 0.0, 1.0, 0.0)
    d24 = np.where(n24 > 0.0, 1.0, 0.0)
    d16[np.isnan(n16)] = np.nan
    d24[np.isnan(n24)] = np.nan
    out["dir_h16"] = d16
    out["dir_h24"] = d24

    if list(out) != TARGET_NAMES:
        raise AssertionError(f"build_targets keys != TARGET_NAMES: {list(out)}")
    for name in TARGET_NAMES:
        a = np.asarray(out[name], dtype=float)
        if a.shape != (n, m):
            raise AssertionError(f"target {name} shape {a.shape} != {(n, m)}")
        out[name] = a
    return out


# ---------------------------------------------------------------------------
# QA — structural no-lookahead probes (+ disjoint-window signal report)
# ---------------------------------------------------------------------------

F16_MAX = float(np.finfo(np.float16).max)      # 65504.0 (finite float16 range)


def _nan_exact_equal(a: np.ndarray, b: np.ndarray) -> bool:
    """Exact nan-aware equality (NaN positions must match exactly)."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape:
        return False
    return bool(np.array_equal(np.nan_to_num(a), np.nan_to_num(b))
                and np.array_equal(np.isnan(a), np.isnan(b)))


def _own_shiftk(A: np.ndarray, k: int) -> np.ndarray:
    """(n, m) — value of the own bar ``k`` ahead placed at the current slot (an
    impossible alignment used only by QA); NaN at each name's last ``k`` bars."""

    def f(x: np.ndarray) -> np.ndarray:
        o = np.full(len(x), np.nan)
        if len(x) > k:
            o[: len(x) - k] = x[k:]
        return o
    return _own_mapped(np.asarray(A, dtype=float), f)


def seq_strict_prior_qa(X: np.ndarray, seq: np.ndarray, secids: np.ndarray,
                        *, n_samples: int = 2000, seed: int = 20261221) -> dict:
    """On-disk strict-prior probe of the persisted ``hourly_seq`` tensor.

    For a deterministic sample of interior rows (≥ 1 prior own bar) the probe
    verifies, against the source feature matrix ``X`` (float32), that
    ``seq[i, SEQ_L-1-t] == X16[i-t]`` for t = 0..min(SEQ_L-1, r) and that the
    lead-pad prefix (t beyond the name's history) is all-NaN — i.e. every one of
    the 32 history slots holds exactly the bar at lag ``t`` (float16-cast,
    nan-aware exact equality).  No slot may carry a value from a bar strictly
    after ``i``: that is the no-lookahead property of the sequence tensor.
    """
    N, F = X.shape
    # expected = clip(X, +-F16_MAX) then float16 — exactly what build_hourly_seq
    # persists (raw float32 overflows float16 for extreme scales -> clipped).
    X16 = np.clip(np.asarray(X, dtype=float), -F16_MAX, F16_MAX).astype(np.float16)
    change = np.ones(N, dtype=bool)
    if N > 1:
        change[1:] = secids[1:] != secids[:-1]
    starts = np.flatnonzero(change)
    row_start = starts[np.searchsorted(starts, np.arange(N), side="right") - 1]
    rng = np.random.default_rng(seed)
    interior = np.flatnonzero((np.arange(N) - row_start) >= 1)
    rng.shuffle(interior)
    sel = interior[:n_samples]
    bad, checked = 0, 0
    for i in sel.tolist():
        st = int(row_start[i])
        ok = True
        for t in range(SEQ_L):
            src = i + t - SEQ_L
            exp = X16[src] if src >= st else np.full(F, np.nan, dtype=np.float16)
            if not _nan_exact_equal(seq[i, t], exp):
                bad += 1
                ok = False
                break
        checked += 1
        if not ok:
            break
    return {"pass": bad == 0, "n_checked": checked, "n_bad": bad,
            "n_rows": int(N), "seq_len": SEQ_L}


def disjoint_shift_qa(panel: HourlyPanel, targets: dict[str, np.ndarray],
                      ret1h: np.ndarray, rv1m: np.ndarray | None, *,
                      n_samples: int = 2000, seed: int = 20261221) -> dict:
    """Report-only disjoint-window IC (persistence/leak probe, NOT a gate).

    Mean |per-slot cross-sectional Spearman IC| of an own-bar feature at slot
    ``s`` against a target at the aligned slot (``T_s``) and at a **disjoint**
    slot ``H+1`` own bars ahead (non-overlapping target window).  ``T_{s+1}`` is
    NOT used: for a horizon-H return it overlaps ``T_s`` in H-1 of H bars, so a
    1-bar shift is statistically meaningless.  A H+1 shift guarantees disjoint
    windows; residual correlation reflects true cross-sectional persistence, so
    this is informational only (no threshold).
    """
    feats: dict[str, np.ndarray] = {"ret_1h": np.asarray(ret1h, dtype=float)}
    if rv1m is not None:
        feats["rv_1m"] = np.asarray(rv1m, dtype=float)
    rng = np.random.default_rng(seed)
    n = int(panel.n)
    sel = np.sort(rng.choice(np.arange(n), size=min(n_samples, n),
                             replace=False))
    specs = (("ret_net_h16", 16), ("ret_net_h24", 24), ("absret_h24", 24))
    rows: dict[str, dict] = {}
    for tn, H in specs:
        T = np.asarray(targets[tn], dtype=float)
        Td = _own_shiftk(T, H + 1)
        rows[tn] = {}
        for fn, F in feats.items():
            ic_a, ic_d = [], []
            for s in sel:
                ok_a = np.isfinite(F[s]) & np.isfinite(T[s])
                ok_d = np.isfinite(F[s]) & np.isfinite(Td[s])
                if ok_a.sum() >= 10:
                    ic_a.append(_spearman(F[s][ok_a], T[s][ok_a]))
                if ok_d.sum() >= 10:
                    ic_d.append(_spearman(F[s][ok_d], Td[s][ok_d]))
            rows[tn][fn] = {
                "horizon": H,
                "n_slots": len(ic_a),
                "mean_abs_ic_aligned": round(float(np.mean(np.abs(ic_a))), 5)
                if ic_a else None,
                "mean_abs_ic_disjoint": round(float(np.mean(np.abs(ic_d))), 5)
                if ic_d else None,
            }
    return rows


__all__ = [
    "SEQ_L", "SEQ_DTYPE", "SH_DTYPE", "CS_DTYPE", "TG_DTYPE",
    "SH_FEATURES", "CS_NAMES", "CS_KEY_FEATURES", "MKT_HOURS", "TARGET_NAMES",
    "COST_BP_RT", "BARRIER_SL", "BARRIER_TP4", "BARRIER_TP6", "BIG_PCTS",
    "MFE_MAE_HORIZON", "SUBHOUR_WINDOW_H",
    "build_hourly_seq", "assemble_subhour", "_name_5m_15m", "_name_auction",
    "build_cross_section", "build_targets",
    "seq_strict_prior_qa", "disjoint_shift_qa", "F16_MAX",
]
