"""O_* feature block -- 22 option-surface features (PLAN-20261204 step 2,
ADR-0023, docs/architecture/options-o-block.md §3-§4).

Pipeline (pure, deterministic; no network/I/O here):

1. ``asset_panel`` -- for one F4 asset, one row per options-lake TRADEDATE:
   the surface features + ``sigma_rv_21`` (21d rolling std ddof=1 of
   front-settle log returns, min_periods=21 -- same formula as F4
   ``ret_std_21``).
2. ``add_rolling`` -- 252d percentile/z and 5/21d momentum on the panel (PIT:
   a panel row t's rolling values use only rows <= t).
3. ``build_o_features`` / ``align_panel_to_grid`` -- for every F4
   (contract_id, day) row: family -> asset (OPTIONS_ASSETCODE); as-of panel
   row = last TRADEDATE < day (``searchsorted(side='left') - 1``, mirrors
   features_v4.attach_curve_to_labels PIT "<D"); MMI/PT/PD and pre-listing
   days -> O_* NaN (0-drop by contract).

Expiries are ordered by calendar LASTDELDATE (front = earliest with data);
``T = (lastdel - obs_day)/365.25`` at the panel row day (then consumed as-of
< D; the obs->decision gap is <= a few calendar days -- documented
approximation, immaterial for IV at H<=30). r constant 0.10.

NaN semantics: missing/illiquid -> NaN, rows never dropped. Deterministic byte
output (fixed column order, sorted keys).
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Mapping

import numpy as np
import pandas as pd

from nn_robot.data.option_identity import OPTIONS_ASSETS
from nn_robot.data.options_iv import implied_vol, straddle_price

R_DEFAULT = 0.10
# Spec §4 fixed column order (byte determinism).
O_FEATURES: list[str] = [
    "o_atm_iv", "o_atm_iv_rank_252", "o_iv_rv_ratio", "o_iv_rv_ratio_z",
    "o_iv_mom_5", "o_iv_mom_21", "o_put_iv_25d", "o_call_iv_25d",
    "o_rr_25d", "o_smile_25d", "o_term_spread_12", "o_term_spread_13",
    "o_next_iv", "o_oi_total_log", "o_oi_total_z", "o_oi_put_call_ratio",
    "o_oi_atm_share", "o_vol_total_log", "o_vol_oi_ratio",
    "o_vol_put_call_ratio", "o_straddle_ratio", "o_iv_max_min",
]
SURFACE_FEATURES: list[str] = [
    "o_atm_iv", "o_iv_rv_ratio", "o_iv_mom_5", "o_iv_mom_21",
    "o_put_iv_25d", "o_call_iv_25d", "o_rr_25d", "o_smile_25d",
    "o_term_spread_12", "o_term_spread_13", "o_next_iv",
    "o_oi_total_log", "o_oi_put_call_ratio", "o_oi_atm_share",
    "o_vol_total_log", "o_vol_oi_ratio", "o_vol_put_call_ratio",
    "o_straddle_ratio", "o_iv_max_min",
]
ROLLING_FEATURES: list[str] = [
    "o_atm_iv_rank_252", "o_iv_rv_ratio_z", "o_oi_total_z",
]
WINDOW_252 = 252
WINDOW_RV = 21
ROLL_MIN = 20


def _safe_mean(values: list[float]) -> float:
    vals = [v for v in values if v is not None and np.isfinite(v)]
    return float(np.mean(vals)) if vals else math.nan


def _log1p(x: float) -> float:
    return math.nan if not np.isfinite(x) or x < 0 else math.log1p(x)


def _ratio(a: float, b: float) -> float:
    return a / b if (np.isfinite(a) and np.isfinite(b) and b > 0) else math.nan


def _interp_iv(strikes: np.ndarray, ivs: np.ndarray, target: float) -> float:
    """Linear IV interpolation between the two strikes bracketing ``target``.

    Deterministic; NaN when ``target`` is outside the observed strike range or
    the curve has < 2 usable points (spec §4: "интерполяция двумя ближайшими
    страйками").
    """
    if not np.isfinite(target) or len(strikes) < 2:
        return math.nan
    order = np.argsort(strikes, kind="stable")
    ks = strikes[order]
    vs = ivs[order]
    if target <= ks[0] or target >= ks[-1]:
        return math.nan
    i = int(np.searchsorted(ks, target, side="left"))
    if i <= 0 or i >= len(ks):
        return math.nan
    k0, k1 = ks[i - 1], ks[i]
    v0, v1 = vs[i - 1], vs[i]
    if not (np.isfinite(v0) and np.isfinite(v1) and k1 > k0):
        return math.nan
    return float(v0 + (v1 - v0) * (target - k0) / (k1 - k0))


def _curve_for(frame: pd.DataFrame,
               ivs: Mapping[tuple[float, str], list[float]]) -> dict:
    strikes = np.array(sorted({float(x) for x in frame["STRIKE"]}))
    iv_c = np.array([_safe_mean(ivs.get((k, "C"), [])) for k in strikes])
    iv_p = np.array([_safe_mean(ivs.get((k, "P"), [])) for k in strikes])
    return {"strikes": strikes, "iv_c": iv_c, "iv_p": iv_p}


def _atm_iv(curve: dict) -> tuple[float, float, int]:
    """ATM strike + IV (mean of call/put at the nearest strike)."""
    ks = curve["strikes"]
    j = int(np.argmin(np.abs(ks - curve["_F"])))
    atm = _safe_mean([curve["iv_c"][j], curve["iv_p"][j]])
    return atm, float(ks[j]), j


def surface_features_for_day(
    rows: pd.DataFrame,
    F: float,
    r: float = R_DEFAULT,
) -> dict[str, float]:
    """22 O_* features (pre-rolling) for one asset on one options-lake day.

    ``rows`` columns: SECID, SETTLEPRICE (premium), OPENPOSITION, VOLUME,
    STRIKE, OPTIONTYPE, LASTDELDATE (identity joined upstream), OBS_DAY.
    ``F`` = front futures settle of that day (PIT input).
    """
    out = {name: math.nan for name in O_FEATURES}
    if len(rows) == 0 or not np.isfinite(F) or F <= 0:
        return out
    df = rows.copy()
    for c in ("SETTLEPRICE", "OPENPOSITION", "VOLUME"):
        df[c] = pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=float)
    df["STRIKE"] = pd.to_numeric(df["STRIKE"], errors="coerce")
    df["LASTDELDATE"] = pd.to_datetime(df["LASTDELDATE"], errors="coerce")
    df = df.dropna(subset=["STRIKE", "OPTIONTYPE", "LASTDELDATE"])
    if len(df) == 0:
        return out
    t_days = (df["LASTDELDATE"] - pd.to_datetime(df["OBS_DAY"],
                                                 errors="coerce")).dt.days
    df["T"] = (t_days / 365.25).to_numpy(dtype=float)

    # IV per (strike, type): mean over duplicate secids.
    ivs: dict[tuple[float, str], list[float]] = defaultdict(list)
    valid = 0
    for _, t_row in df.iterrows():
        prem = float(t_row["SETTLEPRICE"])
        strike = float(t_row["STRIKE"])
        otype = str(t_row["OPTIONTYPE"]).strip().upper()[:1]
        tt = float(t_row["T"])
        iv = implied_vol(prem, F, strike, tt, r, otype)
        if np.isfinite(iv):
            ivs[(strike, otype)].append(iv)
            valid += 1
    if valid == 0:
        return out

    by_lastdel = {d: g for d, g in df.groupby(df["LASTDELDATE"])}
    expiries = sorted(by_lastdel)
    front_e = expiries[0]
    f_df = by_lastdel[front_e]
    front_curves = _curve_for(f_df, ivs)
    front_curves["_F"] = F
    ks = front_curves["strikes"]
    if len(ks) == 0:
        return out
    iv_c = front_curves["iv_c"]
    iv_p = front_curves["iv_p"]
    iv_all = np.where(np.isfinite(iv_c), iv_c, iv_p)

    atm_iv, k_atm, j_atm = _atm_iv(front_curves)
    out["o_atm_iv"] = atm_iv
    t_front = float(f_df["T"].median())
    if not (np.isfinite(t_front) and t_front > 0):
        t_front = math.nan

    # 25-delta moneyness (spec: K = F*exp(+-0.25*sigma*sqrt(T))).
    if np.isfinite(atm_iv) and np.isfinite(t_front) and t_front > 0:
        k_put = F * math.exp(-0.25 * atm_iv * math.sqrt(t_front))
        k_call = F * math.exp(+0.25 * atm_iv * math.sqrt(t_front))
        iv25_p = _interp_iv(ks, iv_p, k_put)
        iv25_c = _interp_iv(ks, iv_c, k_call)
        out["o_put_iv_25d"] = iv25_p
        out["o_call_iv_25d"] = iv25_c
        if np.isfinite(iv25_p) and np.isfinite(iv25_c):
            out["o_rr_25d"] = iv25_p - iv25_c
            out["o_smile_25d"] = 0.5 * (iv25_p + iv25_c) - atm_iv

    # IV max-min over all front-expiry (strike,type) values.
    pooled = [v for v in list(iv_c) + list(iv_p) if np.isfinite(v)]
    if len(pooled) >= 2:
        out["o_iv_max_min"] = float(np.max(pooled) - np.min(pooled))

    # OI / volume aggregates (front expiry).
    f_oi = pd.to_numeric(f_df["OPENPOSITION"], errors="coerce").fillna(0.0)
    f_vol = pd.to_numeric(f_df["VOLUME"], errors="coerce").fillna(0.0)
    f_type = f_df["OPTIONTYPE"].astype(str).str.upper().str[0]
    oi_total = float(f_oi.sum())
    oi_calls = float(f_oi[f_type == "C"].sum())
    oi_puts = float(f_oi[f_type == "P"].sum())
    vol_total = float(f_vol.sum())
    vol_calls = float(f_vol[f_type == "C"].sum())
    vol_puts = float(f_vol[f_type == "P"].sum())
    out["o_oi_total_log"] = _log1p(oi_total)
    out["o_oi_put_call_ratio"] = _ratio(oi_puts, max(1.0, oi_calls))
    out["o_vol_total_log"] = _log1p(vol_total)
    out["o_vol_oi_ratio"] = _ratio(vol_total, max(1.0, oi_total))
    out["o_vol_put_call_ratio"] = _ratio(vol_puts, max(1.0, vol_calls))

    # ATM share: OI in the strikes within +/- one strike-step of F.
    if len(ks) >= 2:
        below = ks[ks <= F]
        above = ks[ks >= F]
        step = math.inf
        if len(below) >= 2:
            step = min(step, float(np.diff(below).max()))
        if len(above) >= 2:
            step = min(step, float(np.diff(above).max()))
        if not math.isfinite(step):
            step = float(np.diff(np.sort(ks)).min())
        band = np.abs(ks - F) <= step
        oi_by_strike = pd.to_numeric(f_df["OPENPOSITION"],
                                     errors="coerce").fillna(0.0) \
            .groupby(f_df["STRIKE"]).sum()
        band_oi = sum(float(oi_by_strike.get(k, 0.0)) for k in ks[band])
        out["o_oi_atm_share"] = _ratio(band_oi, oi_total)

    # ATM straddle ratio (Black-76 at atm_iv, front expiry) / F.
    if np.isfinite(atm_iv) and np.isfinite(t_front) and t_front > 0:
        sp = straddle_price(F, k_atm, atm_iv, t_front, r)
        out["o_straddle_ratio"] = _ratio(sp, F)

    # Next / 3rd expiry ATM + term spreads.
    if len(expiries) >= 2:
        nx = _curve_for(by_lastdel[expiries[1]], ivs)
        if len(nx["strikes"]):
            nks = nx["strikes"]
            jn = int(np.argmin(np.abs(nks - F)))
            n_atm = _safe_mean([nx["iv_c"][jn], nx["iv_p"][jn]])
            out["o_next_iv"] = n_atm
            if np.isfinite(atm_iv) and np.isfinite(n_atm):
                out["o_term_spread_12"] = atm_iv - n_atm
    if len(expiries) >= 3:
        th = _curve_for(by_lastdel[expiries[2]], ivs)
        if len(th["strikes"]):
            tks = th["strikes"]
            jt = int(np.argmin(np.abs(tks - F)))
            atm3 = _safe_mean([th["iv_c"][jt], th["iv_p"][jt]])
            if np.isfinite(atm_iv) and np.isfinite(atm3):
                out["o_term_spread_13"] = atm_iv - atm3
    return out


def _percentile_252(s: pd.Series) -> np.ndarray:
    def _pct(a: np.ndarray) -> float:
        return float(np.mean(a <= a[-1])) if len(a) else math.nan
    return s.rolling(WINDOW_252, min_periods=ROLL_MIN).apply(_pct, raw=True) \
        .to_numpy(dtype=float)


def _zscore_252(s: pd.Series) -> np.ndarray:
    x = s.to_numpy(dtype=float)
    m = s.rolling(WINDOW_252, min_periods=ROLL_MIN).mean().to_numpy(dtype=float)
    sd = s.rolling(WINDOW_252, min_periods=ROLL_MIN).std(ddof=1).to_numpy(dtype=float)
    out = np.full(len(x), math.nan, dtype=float)
    ok = np.isfinite(x) & np.isfinite(m) & np.isfinite(sd) & (sd != 0.0)
    out[ok] = (x[ok] - m[ok]) / sd[ok]
    return out


def _ratio_vector(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    out = np.full(len(a), math.nan, dtype=float)
    ok = np.isfinite(a) & np.isfinite(b) & (b > 0)
    out[ok] = a[ok] / b[ok]
    return out


def add_rolling(panel: pd.DataFrame) -> pd.DataFrame:
    """Attach the 252d percentile/z and 5/21d momentum O_* features (PIT)."""
    out = panel.copy()
    if len(out):
        s_atm = pd.Series(pd.to_numeric(out["o_atm_iv"], errors="coerce"))
        out["o_atm_iv_rank_252"] = _percentile_252(s_atm)
        out["o_iv_mom_5"] = (s_atm - s_atm.shift(5)).to_numpy(dtype=float)
        out["o_iv_mom_21"] = (s_atm - s_atm.shift(21)).to_numpy(dtype=float)
        out["o_iv_rv_ratio"] = _ratio_vector(
            pd.to_numeric(out["o_atm_iv"], errors="coerce").to_numpy(dtype=float),
            pd.to_numeric(out["sigma_rv_21"], errors="coerce").to_numpy(dtype=float))
        out["o_iv_rv_ratio_z"] = _zscore_252(pd.Series(out["o_iv_rv_ratio"]))
        out["o_oi_total_z"] = _zscore_252(
            pd.Series(pd.to_numeric(out["o_oi_total_log"], errors="coerce")))
    for col in ROLLING_FEATURES:
        if col not in out.columns:
            out[col] = math.nan
    return out


def build_asset_panel(
    lake: pd.DataFrame,
    identity: Mapping[str, Mapping[str, Any]],
    front_settle: pd.DataFrame,
    r: float = R_DEFAULT,
) -> pd.DataFrame:
    """One-row-per-TRADEDATE panel for one F4 asset (pre-rolling features,
    then :func:`add_rolling`). Wild: NO row is dropped; NaN everywhere else.
    """
    empty = pd.DataFrame(columns=["TRADEDATE", "sigma_rv_21"] + O_FEATURES)
    if len(lake) == 0 or len(front_settle) == 0:
        return empty
    df = lake.copy()
    df["TRADEDATE"] = pd.to_datetime(df["TRADEDATE"],
                                     errors="coerce").dt.normalize()
    df["SECID"] = df["SECID"].astype(str)
    df["OBS_DAY"] = df["TRADEDATE"]
    idf = pd.DataFrame.from_dict({s: v for s, v in identity.items()},
                                 orient="index").reset_index()
    idf = idf.rename(columns={"index": "SECID"})
    idf["SECID"] = idf["SECID"].astype(str)
    keep = [c for c in ("SECID", "STRIKE", "OPTIONTYPE", "LASTDELDATE")
            if c in idf.columns]
    df = df.merge(idf[keep], on="SECID", how="left")
    for c in ("STRIKE", "OPTIONTYPE", "LASTDELDATE"):
        if c not in df.columns:
            df[c] = np.nan

    fset = front_settle.copy()
    fset["TRADEDATE"] = pd.to_datetime(fset["TRADEDATE"],
                                       errors="coerce").dt.normalize()
    fset = fset.dropna(subset=["TRADEDATE", "settle"])
    fset = fset.drop_duplicates("TRADEDATE").sort_values("TRADEDATE") \
        .reset_index(drop=True)
    lc = np.log(fset["settle"].to_numpy(dtype=float))
    lret = np.full(len(fset), np.nan, dtype=float)
    if len(lc) > 1:
        lret[1:] = np.diff(lc)
    fset["sigma_rv_21"] = pd.Series(lret).rolling(WINDOW_RV,
                                                  min_periods=WINDOW_RV) \
        .std(ddof=1).to_numpy(dtype=float)
    fs_map = dict(zip(fset["TRADEDATE"], fset["settle"]))
    smap = dict(zip(fset["TRADEDATE"], fset["sigma_rv_21"]))

    rows_out: list[dict[str, Any]] = []
    for d, g in df.groupby(df["TRADEDATE"]):
        F = fs_map.get(d)
        if F is None or not np.isfinite(F):
            continue
        feats = surface_features_for_day(g, float(F), r=r)
        row = {"TRADEDATE": d}
        for k, v in feats.items():
            row[k] = v
        rows_out.append(row)
    panel = pd.DataFrame(rows_out)
    if len(panel) == 0:
        return empty
    panel["TRADEDATE"] = pd.to_datetime(panel["TRADEDATE"]).dt.normalize()
    panel["sigma_rv_21"] = panel["TRADEDATE"].map(smap)
    for c in O_FEATURES:
        if c not in panel.columns:
            panel[c] = math.nan
    panel = panel[["TRADEDATE", "sigma_rv_21"] + O_FEATURES] \
        .sort_values("TRADEDATE").reset_index(drop=True)
    return add_rolling(panel)


def align_panel_to_grid(
    panel: pd.DataFrame,
    grid: pd.DataFrame,
) -> pd.DataFrame:
    """As-of map of one asset's panel onto the F4 grid rows of that asset.

    ``grid`` : F4 rows restricted to one family (contract_id, day, side).
    For each grid day D the as-of panel row is the last TRADEDATE < D
    (PIT). 0 drops; NaN when no as-of row. Keys deduped to (contract_id, day).
    """
    base = grid[["contract_id", "day"]].copy()
    base["contract_id"] = base["contract_id"].astype(str)
    base["day"] = pd.to_datetime(base["day"]).dt.normalize()
    base = base.drop_duplicates(subset=["contract_id", "day"]) \
        .sort_values(["contract_id", "day"]).reset_index(drop=True)
    out = base.copy()
    for c in O_FEATURES:
        out[c] = math.nan
    if len(panel) == 0:
        return out
    pdays = panel["TRADEDATE"].to_numpy(dtype="datetime64[ns]")
    gdays = base["day"].to_numpy(dtype="datetime64[ns]")
    pos = np.searchsorted(pdays, gdays, side="left") - 1
    valid = pos >= 0
    if valid.sum() == 0:
        return out
    pn = panel[O_FEATURES].to_numpy(dtype=float)
    vals = pn[pos[valid]]  # shape (n_valid, 22)
    idx = np.flatnonzero(valid)
    out.iloc[idx, 2:] = vals
    return out


def build_o_features(
    f4: pd.DataFrame,
    front_calendar: pd.DataFrame,
    lakes: Mapping[str, pd.DataFrame],
    identity: Mapping[str, Mapping[str, Any]],
    daily_lake: Mapping[str, pd.DataFrame],
    family_config: Any,
    r: float = R_DEFAULT,
) -> pd.DataFrame:
    """Full O_* block over the F4 grid (0 drops, fixed column order).

    ``lakes`` : {F4 asset: options-lake rows}; ``daily_lake`` : {front SECID:
    daily frame (TRADEDATE, SETTLEPRICE)}; ``family_config`` : UniverseV2Config
    for ``family_of_secid``. Options-subscribed assets build a panel; MMI/PT/PD
    and missing data -> NaN.
    """
    from nn_robot.data.front_v2 import family_of_secid

    grid = f4[["contract_id", "day", "side"]].copy()
    grid["contract_id"] = grid["contract_id"].astype(str)
    grid["day"] = pd.to_datetime(grid["day"]).dt.normalize()
    grid["_family"] = grid["contract_id"].map(
        lambda c: family_of_secid(c, family_config))

    # per-asset front settle series (front_calendar secid + daily lake settle).
    front_c = front_calendar.copy()
    front_c["day"] = pd.to_datetime(front_c["day"]).dt.normalize()
    asset_series: dict[str, pd.DataFrame] = {}
    for asset, grp in front_c.groupby(front_c["asset"]):
        rows: list[dict[str, Any]] = []
        for _, row_ in grp.iterrows():
            secid = str(row_.get("secid") or "")
            d = row_["day"]
            dfl = daily_lake.get(secid)
            if dfl is None or len(dfl) == 0:
                continue
            d2 = dfl.copy()
            d2["TRADEDATE"] = pd.to_datetime(d2["TRADEDATE"],
                                             errors="coerce").dt.normalize()
            hit = d2[d2["TRADEDATE"] == d]
            if len(hit):
                settle = pd.to_numeric(hit["SETTLEPRICE"], errors="coerce")
                s = float(settle[settle.first_valid_index()]) \
                    if settle.notna().any() else math.nan
                rows.append({"TRADEDATE": d, "settle": s})
        if rows:
            asset_series[asset] = pd.DataFrame(rows)

    parts: list[pd.DataFrame] = []
    # Every grid row must land in exactly one part (0 drops): iterate over the
    # family label with NaN (unmatched contract_id -- theoretical) bucketed as
    # ``__none__`` and emitted as all-NaN, exactly like MMI/PT/PD.
    grid["_fam_key"] = grid["_family"].fillna("__none__")
    for fam_key in sorted(grid["_fam_key"].unique()):
        fam_rows = grid[grid["_fam_key"] == fam_key]
        family = None if fam_key == "__none__" else fam_key
        if family is None or family not in OPTIONS_ASSETS:
            # MMI/PT/PD + unmatched: no options on ISS -> O_* all-NaN.
            parts.append(align_panel_to_grid(pd.DataFrame(), fam_rows))
            continue
        lake = lakes.get(family)
        if lake is None or len(lake) == 0:
            parts.append(align_panel_to_grid(pd.DataFrame(), fam_rows))
            continue
        panel = build_asset_panel(lake, identity,
                                  asset_series.get(family, pd.DataFrame()), r=r)
        parts.append(align_panel_to_grid(panel, fam_rows))
    if not parts:
        out = grid[["contract_id", "day"]].drop_duplicates() \
            .sort_values(["contract_id", "day"]).reset_index(drop=True)
        for c in O_FEATURES:
            out[c] = math.nan
        return out
    out = pd.concat(parts, ignore_index=True) \
        .drop_duplicates(subset=["contract_id", "day"]) \
        .sort_values(["contract_id", "day"]).reset_index(drop=True)
    out["contract_id"] = out["contract_id"].astype(str)
    out["day"] = pd.to_datetime(out["day"]).dt.normalize()
    return out[["contract_id", "day"] + O_FEATURES]


__all__ = [
    "O_FEATURES", "SURFACE_FEATURES", "ROLLING_FEATURES",
    "R_DEFAULT", "WINDOW_252", "WINDOW_RV",
    "surface_features_for_day", "add_rolling", "build_asset_panel",
    "align_panel_to_grid", "build_o_features",
]
