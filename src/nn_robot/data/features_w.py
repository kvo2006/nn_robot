"""W3 block -- ``W_*`` global macro factors (PLAN-20261205 §W3, trial T-20261205-14).

Global macro state is **new external information** for this project: the feature
space so far contains only Russian underlyings (SBER/GAZP/IMOEX/RGBI/USD/CNY/EUR
in ``B_*``, MOEX front contracts in ``C_*``/``K_*``/``S_*``, 1m in ``M_*``/``Q_*``).
Brent/WTI, the US Dollar index, UST-10Y, VIX (+term), S&P 500, copper and gold are
primary drivers for the frontier families BR/GD/Si/CR/CNY and have never been
tested. Task T-20261205-14 pre-registers the same W1 lift gate (verbatim):

    block accepted ⇔ ∃ cell lift ≥ 1.20 @ n_cost_ok ≥ 300, per-cell perm p ≤ 0.05
    (999), WFCV ≥ 4/5, block max-cell null p < 0.05 (long **or** short).

Data channel: the Yahoo Finance v8 chart API as a *documented proxy* (the stooq
CSV channel is blocked in this environment; see ``scripts/w1_lift_harness.py`` /
``scripts/build_b_v.py``). Raw series are fetched and cached by
``scripts/features_w.py`` into ``data/raw/external/w_venue/<run>/`` and assembled
into the key-aligned table by ``scripts/build_w.py``.

PIT (decision at 18:45 MSK = 15:45 UTC of day ``D``):
- US daily bars dated ``t`` only complete **after** 15:45 UTC of ``t`` (4pm ET =
  21:00 UTC), so a decision at ``D`` consumes only macro closes with date ``< D``
  (strictly ``<= D-1``) -- identical to the V block semantics
  (``w1_bv.build_v_table``). No intraday day-``D`` US information leaks.
- UST-10Y (``^TNX``) and VIX (``^VIX``/``^VIX9D``) close after 15:45 UTC the same
  way, so the same as-of rule applies verbatim.
- Every feature is a pure function of the series up to the as-of day; the block
  preserves the decision grid (one row per ``(contract_id, day)`` of the long
  labels, 12 940 rows): **0 row drops**, missing -> NaN (coverage reported).

Feature set (12, pre-registered in TRIALS.md): log-returns 21/63d, 252d level
z-scores for the own-level signal, the UST-10Y yield change and a VIX term-slope.

Determinism: no RNG/network/GPU here (pure); same inputs -> byte-identical frame
(the CLI reuses the cached raw series and a fixed ``created_utc``).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from nn_robot.data.w1_bv import (
    _ns,
    asof_pos,
    normalize_spot,
    log_ret,
)

# ---------------------------------------------------------------------------
# Raw symbol map: raw key -> Yahoo Finance v8 chart symbol.
# ---------------------------------------------------------------------------
# Choice notes (documented, read-only facts):
# - ``dxy`` = DX-Y.NYB (the ICE US Dollar **index**, a continuous cash series, no
#   futures rolls) instead of DX=F -- cleaner for a macro regime feature; DX=F is
#   kept as documented fallback in scripts/features_w.py if the index is empty.
# - ``ust10`` = ^TNX (CBOE 10-Year Treasury yield index, a constant-maturity
#   yield, closing well after 15:45 UTC) instead of ZB=F (bond futures price with
#   roll/basis noise); yield-level *changes* are directly interpretable rates
#   state for the Si/CR/AF families.
# - VIX term: ^VIX9D (short-term 9d) vs ^VIX (30d) is the standard term slope;
#   ^VXMT (6m) is also fetched and reported but not used as a feature.
W_SYMBOLS_YAHOO: dict[str, str] = {
    "brn": "BZ=F",        # Brent crude (near month)
    "wti": "CL=F",        # WTI crude (near month)
    "dxy": "DX-Y.NYB",    # ICE US Dollar Index (continuous index)
    "ust10": "^TNX",      # CBOE 10-Year Treasury yield index (%)
    "vix": "^VIX",        # CBOE VIX 30-day implied vol index
    "vix9d": "^VIX9D",    # CBOE short-term 9-day VIX index (term numerator)
    "vxmt": "^VXMT",      # CBOE 6-month VIX futures index (term: documented only)
    "spx": "^GSPC",       # S&P 500 index
    "hg": "HG=F",         # COMEX copper (near month)
    "gld": "GC=F",        # COMEX gold (near month)
}

# Pre-registered feature set (fixed ordering => deterministic artefact bytes).
W_FEATURES: list[str] = [
    "w_spx_ret_21",    # S&P 500 21d log return (equity risk-on momentum)
    "w_brn_ret_21",    # Brent 21d log return (oil momentum, BR/GD driver)
    "w_brn_ret_63",    # Brent 63d log return (medium oil trend, horizon)
    "w_wti_ret_21",    # WTI 21d log return (oil cross-check/confirm)
    "w_dxy_ret_21",    # USD index 21d log return (dollar, Si/CR/AF/FX driver)
    "w_dxy_z252",      # USD index level z-score (252d) -- own-level regime
    "w_ust10_d_21",    # UST-10Y yield change over 21d (in yield points)
    "w_gld_ret_21",    # Gold 21d log return (safe-haven/risk-off)
    "w_hg_ret_21",     # Copper 21d log return (global growth/China)
    "w_gld_z252",      # Gold level z-score (252d) -- own-level regime
    "w_vix_z252",      # VIX level z-score (252d) -- vol regime
    "w_vix_term_21",   # VIX term slope: VIX9D/VIX - 1 (as-of) -- cross-macro
]

W_SCHEMA: list[str] = ["contract_id", "day", *W_FEATURES]

RET_WINDOWS: tuple[int, int] = (21, 63)
Z_WINDOW: int = 252
DEFAULT_FEATURES_W_YAML = (
    Path(__file__).resolve().parents[3] / "configs" / "features_w.yaml")


class W1MacroConfig(BaseModel):
    """W_* block config (``configs/features_w.yaml`` -> ``features_w`` section).

    Numeric knobs only here; paths are read by the CLIs.
    """

    feature_set: str = "F4"
    version: str = "W/v1"
    block: str = "W"
    # decision instant (UTC) of day D -- macro closes are strictly before D
    decision_utc_time: str = "15:45"
    # log-return windows (trading days of the macro calender), and the level
    # z-score window (strict full window, min_periods == z_window)
    ret_windows: tuple[int, int] = Field(default=RET_WINDOWS)
    z_window: int = Field(default=Z_WINDOW, ge=10)
    # input paths (used by the CLIs only)
    labels_dir: str = "data/processed/labels_v2/RUN-20261203-W02lab-1/long"
    raw_root: str = "data/raw/external"
    out_root: str = "data/processed/features_v4"
    reports_root: str = "reports"
    # fetch window (Yahoo chart API period1/period2; warmup >= z_window)
    fetch_from: str = "2018-01-01"
    fetch_till: str = "2026-12-02"

    @classmethod
    def from_yaml(cls, path: Path | str | None = None) -> "W1MacroConfig":
        import yaml

        cfg_path = Path(path) if path is not None else DEFAULT_FEATURES_W_YAML
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or "features_w" not in raw:
            raise ValueError(f"{cfg_path}: expected a top-level 'features_w' key")
        return cls.model_validate(raw["features_w"])


# ---------------------------------------------------------------------------
# Pure series helpers
# ---------------------------------------------------------------------------


def _zscore(close: np.ndarray, window: int) -> np.ndarray:
    """Trailing ``window``-day z-score of the level with a strict full window."""
    c = pd.Series(np.asarray(close, dtype=float))
    mu = c.rolling(int(window), min_periods=int(window)).mean()
    sd = c.rolling(int(window), min_periods=int(window)).std(ddof=0)
    out = (c - mu) / sd
    return out.to_numpy(dtype=float)


def day_macro_frame(close: np.ndarray, days: np.ndarray,
                    cfg: W1MacroConfig | None = None) -> pd.DataFrame:
    """Per-macro-day frame of derived PIT series.

    Columns ``day, close, r_21, r_63, z252, d21`` where:
    - ``r_w`` = ln(c[t]/c[t-w])   (trading-day log returns)
    - ``z252`` = 252d level z-score (strict full window -> NaN before warmup)
    - ``d21`` = c[t]-c[t-21]      (used for the UST-10Y yield change)
    Values at day ``t`` use only days ``<= t`` (the caller picks ``t < D``).
    """
    cfg = cfg if cfg is not None else W1MacroConfig()
    c = np.asarray(close, dtype=float)
    d = np.asarray(days)  # datetime64[ns] per-macro-day axis
    w21, w63 = (int(w) for w in cfg.ret_windows)
    out = pd.DataFrame({
        "day": d,
        "close": c,
        "r_21": log_ret(c, w21),
        "r_63": log_ret(c, w63),
    })
    out["d21"] = out["close"].diff(int(w21)).to_numpy(dtype=float)
    out["z252"] = _zscore(c, int(cfg.z_window))
    return out


def _asof_le_pos(frame_days: np.ndarray, grid_days: np.ndarray) -> np.ndarray:
    """Index of the last ``frame_days`` entry ``<=`` each ``grid_days`` value
    (same-day-or-before), or -1 when none exists (``side='right'`` as-of).

    Used only for aligning two macro series that are jointly complete at the
    same closing instant (VIX9D vs VIX); the decision-grid as-of is strictly
    before (``asof_pos``).
    """
    fdays = np.asarray(frame_days, dtype=np.int64)
    if fdays.ndim == 0:
        fdays = fdays.reshape(1)
    return (np.searchsorted(fdays, np.asarray(grid_days, dtype=np.int64),
                            side="right") - 1).astype(np.int64)


def _asof_col(frame: pd.DataFrame, col: str, grid_days_ns: np.ndarray) -> np.ndarray:
    """As-of (strictly before) fetch of a frame column onto the grid day axis."""
    arr = frame[col].to_numpy(dtype=float)
    fdays = _ns(frame["day"])
    pos = asof_pos(fdays, grid_days_ns)
    n = len(grid_days_ns)
    vals = np.full(n, np.nan, dtype=np.float64)
    if arr.size and n:
        idx = np.clip(pos, 0, len(arr) - 1)
        take = (pos >= 0) & np.isfinite(arr[idx])
        vals[take] = arr[idx[take]]
    return vals


# ---------------------------------------------------------------------------
# Table builder
# ---------------------------------------------------------------------------


def build_w_table(
    grid: pd.DataFrame,
    macro_frames: "Mapping[str, pd.DataFrame]",
    cfg: W1MacroConfig | None = None,
) -> pd.DataFrame:
    """The full W table (one row per grid row), columns :data:`W_SCHEMA`.

    ``grid`` : DataFrame with ``contract_id`` (str) and ``day`` (datetime64).
    ``macro_frames`` : {raw key: normalized (TRADEDATE, CLOSE) frame}.
    PIT: each raw key's last completed bar strictly before ``D``; 0 row drops,
    missing values -> NaN columns (``coverage_by_family`` reports the share).
    """
    cfg = cfg if cfg is not None else W1MacroConfig()
    n = len(grid)
    if n == 0:
        return pd.DataFrame(columns=W_SCHEMA)

    gdays = _ns(grid["day"])
    out = pd.DataFrame(index=np.arange(n))
    out["contract_id"] = grid["contract_id"].astype(str).to_numpy()
    out["day"] = pd.to_datetime(grid["day"], errors="coerce").dt.normalize()

    def _frame(key: str) -> pd.DataFrame | None:
        f = macro_frames.get(key)
        if f is None or len(f) == 0:
            return None
        return normalize_spot(f)

    # per-symbol derived frames
    sym_cols: dict[str, dict[str, str]] = {
        "spx": {"r_21": "w_spx_ret_21"},
        "brn": {"r_21": "w_brn_ret_21", "r_63": "w_brn_ret_63"},
        "wti": {"r_21": "w_wti_ret_21"},
        "dxy": {"r_21": "w_dxy_ret_21", "z252": "w_dxy_z252"},
        "ust10": {"d21": "w_ust10_d_21"},
        "gld": {"r_21": "w_gld_ret_21", "z252": "w_gld_z252"},
        "hg": {"r_21": "w_hg_ret_21"},
        "vix": {"z252": "w_vix_z252"},
    }

    frames: dict[str, pd.DataFrame] = {}
    for key in set(sym_cols) | {"vix9d"}:
        f = _frame(key)
        if f is None:
            continue
        close = f["CLOSE"].to_numpy(dtype=float)
        days = f["TRADEDATE"].to_numpy()
        frames[key] = day_macro_frame(close, days, cfg)

    for key, cols in sym_cols.items():
        for fcol, wcol in cols.items():
            if key in frames and fcol in frames[key].columns:
                out[wcol] = _asof_col(frames[key], fcol, gdays)
            else:
                out[wcol] = np.full(n, np.nan, dtype=np.float64)

    # VIX term slope: VIX9D/VIX - 1 aligned within the macro calendar.
    # VIX (30d) and VIX9D (9d) close at the *same* US instant, so on a macro
    # day ``t`` both values are jointly complete -> same-day (<=) lookup
    # between the two macro series (not the strictly-before grid as-of).
    term = np.full(n, np.nan, dtype=np.float64)
    if "vix" in frames and "vix9d" in frames:
        vf = frames["vix"]
        v9 = frames["vix9d"]
        vix_days = _ns(vf["day"])
        pos9 = _asof_le_pos(_ns(v9["day"]), vix_days)
        vix_close = vf["close"].to_numpy(dtype=float)
        v9_arr = v9["close"].to_numpy(dtype=float)
        ok9 = pos9 >= 0
        idx9 = np.clip(pos9, 0, len(v9_arr) - 1)
        v9_asof = np.where(ok9, v9_arr[idx9], np.nan)
        num = np.where(np.isfinite(vix_close) & np.isfinite(v9_asof)
                       & (vix_close > 0.0) & (v9_asof > 0.0),
                       v9_asof / vix_close - 1.0, np.nan)
        term = _asof_from_values(vfix_days=vix_days, values=num, grid_days=gdays)
    out["w_vix_term_21"] = term

    return out.reindex(columns=W_SCHEMA).reset_index(drop=True)


def _asof_from_values(vfix_days: np.ndarray, values: np.ndarray,
                      grid_days: np.ndarray) -> np.ndarray:
    """As-of (strictly before) fetch of a values array on the series day axis."""
    pos = asof_pos(vfix_days, np.asarray(grid_days, dtype=np.int64))
    n = len(grid_days)
    vals = np.full(n, np.nan, dtype=np.float64)
    if values.size and n:
        idx = np.clip(pos, 0, len(values) - 1)
        take = (pos >= 0) & np.isfinite(values[idx])
        vals[take] = values[idx[take]]
    return vals


__all__ = [
    "W_SYMBOLS_YAHOO", "W_FEATURES", "W_SCHEMA", "RET_WINDOWS", "Z_WINDOW",
    "W1MacroConfig", "DEFAULT_FEATURES_W_YAML",
    "day_macro_frame", "build_w_table",
]
