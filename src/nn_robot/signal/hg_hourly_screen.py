"""G1 hourly quality screens — GOAL-3 (PLAN-20261218p, pre-reg T-20261218-56).

Hourly screens (<=6) predicting the forward-H-hour ``quality_H`` label
(``1[fwd_ret >= ret_min and fwd_min_dd >= dd_min]``, H in {8, 24}, embargo = H slots)
from PIT hourly cross-sectional features, then fed through the G0 hourly judge
(:func:`nn_robot.signal.hg_hourly_judge.judge_rollout_hourly`) so each OOF book can be
compared with the same-universe ``comp`` base (paired month-block bootstrap, FDR, placebo,
+15' stress, cost/missed/audit) plus the designed-hard **OOF IC >= IC_bar (0.4145)** gate.

Screens (pre-reg):
  S_H0  hourly-only features (own-bar ret 1/2/4/8/24/40h, vol/range, value, VWAP dev)
  S_H1  S_H0 + daily-context H1 (mom20/sharpe20/lowvol/composite/dd20/ma_ratio20/50/100,
        shifted 1 trading day onto every hour — PIT at each hourly decision)
  S_H2  S_H0 + auction/intraday (day-to-date value share, overnight gap, jumps/asymmetry)
  S_M   S_H0 + market-context (EW own-bar market ret/vol, breadth) — per-slot scalars
  S_ALL S_H0 + S_H1 + S_H2 + S_M
  S_U   S_ALL feature set on the WIDE universe (153 names surviving 1m-leak QA,
        ``data: .tmp/hg_hourly_300.parquet``) — the universe expansion lever
        (PIT per-name costs already in the cache's per-name ``h_bp``)

Models: ridge_rank + HistGB_rank (H1 parity): features are row-wise (per-slot)
cross-sectional ranks; sklearn hard-coded hyper-parameters, no tuning.

Determinism / no-lookahead contract
-----------------------------------
* Expanding-window OOF: block ``k`` predicts slots ``[b_k, b_{k+1})`` from a model trained
  only on rows whose label horizon ends **before** ``b_k`` (embargo = H slots), so no
  training row's forward-H window overlaps the predicted block.
* Every feature of slot ``s`` uses only data through the close of slot ``s``; rolling and
  VWAP are computed on each name's OWN-bar sequence (trading-clock, not calendar slots);
  cross-sectional ranks are within each slot (available at that slot's close).
* All RNG is fixed-seed -> canon and RERUN byte-identical (the report excludes
  ``generated_utc``/``timing_s`` from the payload hash, G0/H1 convention).

CPU-only.  ``test`` (>= VAL_END 2025-04-23) is never read (asserted in the panel/entry
builds and audited ``n_test_in_aggregates=0`` / ``lookahead_ok=true``).
Reference: ``docs/research/PLAN-20261218p-goal3.md`` §G1 + §4 (D2/D3/D4); ``TRIALS.md``
T-20261218-56; G0 ``IC_bar`` in ``docs/STATE.md`` §0.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from nn_robot.signal import hg_hourly_judge as hj
from nn_robot.signal import hg_portfolio_metrics as jm
from nn_robot.signal import hg_screen as hs

# ---------------------------------------------------------------------------
# frozen G1 knobs (pre-registered T-20261218-56; do not tune)
# ---------------------------------------------------------------------------

G1_SEED = 20261218            # OOF model + placebo seed
BOOT_SEED_G1 = 20261218       # paired month-block bootstrap seed (gate spec)
N_BLOCKS = 8                  # expanding-window OOF blocks (H1 parity)
WARMUP_DAYS = 250             # first predicted trading day (covers all feature horizons)
LABEL_H = (8, 24)             # own-hour label horizons
QUALITY_TH = {                # frozen label thresholds (ret_min, dd_min); base-rate ~18%:
    8: (0.01, -0.015),        #   H=8  : fwd_ret >= +1 %  and min_dd >= -1.5 %  (18.1 %)
    24: (0.02, -0.03),        #   H=24 : fwd_ret >= +2 %  and min_dd >= -3 %    (17.7 %)
}
MIN_IC_NAMES = 20             # min names per slot for a valid Spearman IC (G0 parity)
MIN_SAMPLES = 80              # OOF training min rows (H1 parity)
MODELS = ("ridge_rank", "gbdt_rank")
SCREENS = ("S_H0", "S_H1", "S_H2", "S_M", "S_ALL", "S_U")

# G0 outcomes (frozen; STATE §0) - the designed-hard G1 IC gate
IC_BAR = 0.4145               # = max(MDE80(IC)=0.015, IC_req(3.0)/3 = 1.2436/3)
IC_REQ_3PCT = 1.244
MDE80_IC = 0.015

JUMP_W = 8                    # jumps/asymmetry window (own-hour)
ROLL24 = 24                   # primary hourly lookback for vol/range/value
ROLL8 = 8                     # secondary hourly lookback


@dataclass
class HourlyScreenResult:
    """OOF score matrix + ML metadata for one hourly screen/model/horizon."""

    screen: str
    model: str
    H: int
    score: pd.DataFrame            # slot x secid, PIT predicted P(quality) (OOF)
    n_fits: int = 0
    dropped_blocks: list[int] = field(default_factory=list)
    off_mask: np.ndarray = None    # bool (n, m): OOF-predicted cells
    feature_importance: dict[str, float] = field(default_factory=dict)

    @property
    def key(self) -> str:
        return f"{self.screen}|{self.model}|H{self.H}"


# ---------------------------------------------------------------------------
# hourly own-bar feature machinery
# ---------------------------------------------------------------------------


def hourly_feature_dict(panel: hj.HourlyPanel,
                        daily_feats: dict[str, pd.DataFrame] | None = None,
                        *, market: bool = True) -> dict[str, np.ndarray]:
    """PIT hourly feature matrices ``name -> (n, m)`` (raw; own-bar, trading clock).

    ``daily_feats`` — optional "{name: day x secid}" daily features (S_H1): each is
    shifted 1 trading day onto the hourly slots (PIT: the day d-1 close is known at every
    hour of day d).  All per-name features are assembled on the OWN-bar sequence so
    rolling/VWAP never span untraded calendar slots (no lookahead).
    """
    n, m = panel.n, panel.m
    df = _own_long(panel)
    g = df.groupby("j", sort=True)
    slot = df["slot"].to_numpy(int)
    jcol = df["j"].to_numpy(int)
    out: dict[str, np.ndarray] = {}

    # own-bar horizon returns
    for w in (1, 2, 4, 8, 24, 40):
        r = g["c"].transform(lambda s, ww=w: s / s.shift(ww) - 1.0).to_numpy(float)
        out[f"ret{w}"] = _row_into(n, m, slot, jcol, r)

    # realized hourly vol (own-bar std of ret1)
    r1 = g["c"].transform(lambda s: s.pct_change(1, fill_method=None)).to_numpy(float)
    df = df.assign(r1=r1)
    for w in (ROLL8, ROLL24):
        v = df.groupby("j")["r1"].transform(
            lambda s: s.rolling(w, min_periods=max(2, w // 4)).std())
        out[f"vol{w}"] = _row_into(n, m, slot, jcol, v.to_numpy(float))

    # range over the last 24 own bars / close
    hm = df.groupby("j")["h"].transform(
        lambda s: s.rolling(ROLL24, min_periods=8).max())
    lm = df.groupby("j")["l"].transform(
        lambda s: s.rolling(ROLL24, min_periods=8).min())
    out["range24"] = _row_into(n, m, slot, jcol,
                               ((hm - lm) / (df["c"] + 1e-12)).to_numpy(float))

    # 1h range
    out["range1"] = _row_into(n, m, slot, jcol,
                              ((df["h"] - df["l"]) / (df["c"] + 1e-12)).to_numpy(float))

    # value-z over 24 own bars
    lv = np.log(df["v"].clip(lower=1.0).to_numpy(float))
    df = df.assign(lv=lv)
    lvz = df.groupby("j")["lv"].transform(
        lambda s: (s - s.rolling(ROLL24, min_periods=8).mean())
                  .div(s.rolling(ROLL24, min_periods=8).std() + 1e-12))
    out["lval_z24"] = _row_into(n, m, slot, jcol, lvz.to_numpy(float))

    # day-to-date VWAP deviation (PIT).  value = turnover (sum price*volume over the bar);
    # representative bar price p_bar=(o+c)/2 -> volume proxy = value/p_bar; VWAP_dtd =
    # cumsum(value)/cumsum(value/p_bar) within (j, day).  dev = close/VWAP_dtd - 1.
    df["v"] = df["v"].fillna(0.0)
    pbar = 0.5 * (df["o"] + df["c"]).clip(lower=1e-9)
    volpx = df["v"] / pbar
    df = df.assign(volpx=volpx)
    cumv = df.groupby(["j", "day"])["v"].transform("cumsum")
    cumvol = df.groupby(["j", "day"])["volpx"].transform("cumsum")
    vwap = cumv / (cumvol + 1e-12)
    out["vwap_dev"] = _row_into(n, m, slot, jcol,
                                (df["c"] / (vwap + 1e-12) - 1.0).to_numpy(float))

    # day-to-date value share of this own bar (auction/concentration, S_H2)
    cumv_share = df["v"] / (df.groupby(["j", "day"])["v"].transform("cumsum") + 1e-12)
    out["h_vol_share"] = _row_into(n, m, slot, jcol, cumv_share.to_numpy(float))

    # jumps / asymmetry over the last JUMP_W own bars (S_H2)
    up = df.groupby("j")["r1"].transform(
        lambda s: s.rolling(JUMP_W, min_periods=3).max())
    dn = df.groupby("j")["r1"].transform(
        lambda s: s.rolling(JUMP_W, min_periods=3).min().abs())
    out["up_move"] = _row_into(n, m, slot, jcol, up.to_numpy(float))
    out["dn_move"] = _row_into(n, m, slot, jcol, dn.to_numpy(float))
    out["asym8"] = _row_into(n, m, slot, jcol, (up - dn).to_numpy(float))

    # overnight gap: first own bar of a day vs last own close of the previous own day
    cl_last = df.groupby(["j", "day"])["c"].last().rename("last_c")
    cl_last = cl_last.reset_index()
    cl_last["prev_last"] = cl_last.groupby("j")["last_c"].shift(1)
    first = df.groupby(["j", "day"], sort=False)["slot"].first().rename("slot")
    first = first.reset_index()
    merged = first.merge(cl_last[["j", "day", "prev_last"]], on=["j", "day"], how="left")
    firstc = df.groupby(["j", "day"], sort=False).head(1)[["j", "day", "c"]]
    merged = merged.merge(firstc, on=["j", "day"], how="left")
    merged["overnight"] = merged["c"] / (merged["prev_last"] + 1e-12) - 1.0
    ov_map = {(int(r.j), pd.Timestamp(r.day)): float(r.overnight)
              for r in merged.itertuples(index=False)
              if np.isfinite(r.overnight)}
    out["overnight"] = _overnight_matrix(panel, ov_map)

    # ---- market-context (S_M): EW own-bar market ret/vol + breadth (per-slot scalars)
    if market:
        _mkt_fin = np.isfinite(out["ret1"]).any(axis=1)
        mkt_ret = np.full(n, np.nan)
        mkt_ret[_mkt_fin] = np.nanmean(out["ret1"][_mkt_fin], axis=1)
        mkt_ret4 = pd.Series(mkt_ret).rolling(4, min_periods=2).mean().to_numpy()
        mkt_ret24 = pd.Series(mkt_ret).rolling(24, min_periods=8).mean().to_numpy()
        mkt_vol24 = pd.Series(mkt_ret).rolling(24, min_periods=8).std().to_numpy()
        breadth = np.nanmean(out["ret1"] > 0.0, axis=1)
        for nm, arr in (("mkt_ret1", mkt_ret), ("mkt_ret4", mkt_ret4),
                        ("mkt_ret24", mkt_ret24), ("mkt_vol24", mkt_vol24),
                        ("mkt_breadth", breadth)):
            out[nm] = np.repeat(np.asarray(arr)[:, None], m, axis=1)

    # ---- daily context (S_H1): shift each daily feature 1 trading day onto slots
    if daily_feats:
        for nm, daily in daily_feats.items():
            out[f"d_{nm}"] = _daily_to_slots(panel, daily)
    return out


def _own_long(panel: hj.HourlyPanel) -> pd.DataFrame:
    """Long own-bar frame ``(slot, j, day)`` with per-name own-bar OHLCV."""
    C, H, L, O, val, V = (panel.close, panel.high, panel.low, panel.open,
                          panel.value, panel.valid)
    rows = []
    for j in range(panel.m):
        own = np.flatnonzero(V[:, j] & np.isfinite(C[:, j]))
        if len(own) == 0:
            continue
        rows.append(pd.DataFrame({
            "slot": own, "j": j,
            "day": np.asarray(panel.slot_day)[own],
            "c": C[own, j], "h": H[own, j], "l": L[own, j],
            "o": O[own, j], "v": val[own, j],
        }))
    if not rows:
        raise ValueError("no own-bar events")
    return pd.concat(rows, ignore_index=True)


def _row_into(n: int, m: int, slot: np.ndarray, jcol: np.ndarray,
              vals: np.ndarray) -> np.ndarray:
    out = np.full((n, m), np.nan)
    out[slot, jcol] = vals
    return out


def _overnight_matrix(panel: hj.HourlyPanel,
                      ov_map: dict[tuple[int, pd.Timestamp], float]) -> np.ndarray:
    """Put overnight gaps (by (j, day)) into the (n, m) slot matrix (only first bar/day)."""
    n, m = panel.n, panel.m
    out = np.full((n, m), np.nan)
    for s in range(n):
        d = pd.Timestamp(panel.slot_day[s])
        for j in range(m):
            v = ov_map.get((j, d))
            if v is not None:
                out[s, j] = v
    return out


def _daily_to_slots(panel: hj.HourlyPanel, daily: pd.DataFrame) -> np.ndarray:
    """Daily feature (day x secid) shifted one trading day onto every hour of day ``d``."""
    daily = daily.reindex(columns=panel.secids)
    sig = daily.shift(1)                       # day d-1 value known at day d
    day_map = {pd.Timestamp(d): sig.loc[d] for d in sig.index}
    out = np.full((panel.n, panel.m), np.nan)
    for s in range(panel.n):
        row = day_map.get(panel.slot_day[s])
        if row is not None:
            out[s] = pd.to_numeric(pd.Series(row).to_numpy(float), errors="coerce")
    return out


# ---------------------------------------------------------------------------
# screen feature sets
# ---------------------------------------------------------------------------


def hourly_daily_features(daily_panels: jm.Panels) -> dict[str, pd.DataFrame]:
    """Curated PIT daily-context features for S_H1 (H1 families subset, pre-reg)."""
    raw = hs.build_feature_dict(daily_panels, use_ranks=False)
    keep = ["mom20", "sharpe20", "lowvol", "composite", "dd20",
            "ma_ratio20", "ma_ratio50", "ma_ratio100"]
    return {nm: raw[nm] for nm in keep if nm in raw}


def screen_feature_names(screen: str, feats: dict[str, np.ndarray]) -> list[str]:
    """Concrete feature column names for a screen (ordered; pre-reg)."""
    hourly_core = ["ret1", "ret2", "ret4", "ret8", "ret24", "ret40",
                   "vol8", "vol24", "range24", "lval_z24", "vwap_dev",
                   "range1"]
    intraday = ["h_vol_share", "overnight", "up_move", "dn_move", "asym8"]
    market = ["mkt_ret1", "mkt_ret4", "mkt_ret24", "mkt_vol24", "mkt_breadth"]
    daily = [nm for nm in feats if nm.startswith("d_")]
    if screen == "S_H0":
        names = hourly_core
    elif screen == "S_H1":
        names = hourly_core + daily
    elif screen == "S_H2":
        names = hourly_core + intraday
    elif screen == "S_M":
        names = hourly_core + market
    elif screen in ("S_ALL", "S_U"):
        names = hourly_core + daily + intraday + market
    else:
        raise ValueError(f"unknown screen: {screen}")
    return [nm for nm in names if nm in feats]


def feature_long(feats: dict[str, np.ndarray], names: list[str],
                 panel: hj.HourlyPanel) -> pd.DataFrame:
    """Stack selected (n, m) feature matrices into a long ``(slot, secid)`` frame."""
    n, m = panel.n, panel.m
    if not names:
        raise ValueError("no feature columns selected")
    cols = {nm: feats[nm].ravel() for nm in names}
    X = pd.DataFrame(cols)
    X.index = pd.MultiIndex.from_product([np.arange(n), np.arange(m)],
                                         names=["slot", "cid"])
    return X


def rank_features_long(X: pd.DataFrame, panel: hj.HourlyPanel) -> pd.DataFrame:
    """Row-wise (per-slot) cross-sectional rank transform of the long feature frame.

    Market scalars are constant per slot -> pass through unchanged (no cross-sectional
    information, but their time variation is preserved for the linear model).
    """
    n, m = panel.n, panel.m
    Xr = X.copy()
    for nm in X.columns:
        if nm.startswith("mkt_"):
            continue
        arr = X[nm].to_numpy(float).reshape(n, m)
        Xr[nm] = pd.DataFrame(arr, index=pd.RangeIndex(n)).rank(axis=1, pct=True) \
            .to_numpy().ravel()
    return Xr


# ---------------------------------------------------------------------------
# hourly quality labels + forward returns (own-bar forward H)
# ---------------------------------------------------------------------------


def hourly_quality_labels(panel: hj.HourlyPanel, H: int) -> np.ndarray:
    """Realized forward-H ``quality_H`` label: ``1[fwd_ret >= rm and fwd_min_dd >= dm]``.

    Entry = close at own slot ``s``; fwd_ret = close at own slot ``s+H``; fwd_min_dd =
    min low of own slots ``s+1..s+H`` over the entry.  NaN for the tail (label not yet
    realized).
    """
    rm, dm = QUALITY_TH[H]
    n, m = panel.n, panel.m
    C, L = panel.close, panel.low
    Q = np.full((n, m), np.nan)
    for j in range(m):
        cc, ll = C[:, j], L[:, j]
        own = np.flatnonzero(np.isfinite(cc))
        for p in range(len(own) - H):
            k = own[p]
            e = cc[k]
            if not np.isfinite(e) or e <= 0:
                continue
            k2 = own[p + H]
            ret = cc[k2] / e - 1.0
            lows = ll[own[p + 1:p + H + 1]]
            lows = lows[np.isfinite(lows)]
            dd = (lows.min() / e - 1.0) if len(lows) else np.nan
            if np.isfinite(ret) and np.isfinite(dd):
                Q[k, j] = 1.0 if (ret >= rm and dd >= dm) else 0.0
    return Q


def fwd_hourly_returns(panel: hj.HourlyPanel, H: int) -> np.ndarray:
    """Forward-H-own-bar return (slot, secid), NaN near the tail (for the OOF IC)."""
    n, m = panel.n, panel.m
    C = panel.close
    out = np.full((n, m), np.nan)
    for j in range(m):
        col = C[:, j]
        own = np.flatnonzero(np.isfinite(col))
        if len(own) <= H:
            continue
        for p in range(len(own) - H):
            k, k2 = own[p], own[p + H]
            out[k, j] = col[k2] / col[k] - 1.0
    return out


# ---------------------------------------------------------------------------
# OOF ML (expanding-window, embargo = H slots)
# ---------------------------------------------------------------------------


def _make_pipeline(model: str, seed: int):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    if model == "ridge_rank":
        return Pipeline([
            ("sc", StandardScaler()),
            ("clf", LogisticRegression(C=1.0, l1_ratio=0.0, solver="lbfgs",
                                       max_iter=4000)),
        ])
    if model == "gbdt_rank":
        from sklearn.ensemble import HistGradientBoostingClassifier
        return Pipeline([
            ("clf", HistGradientBoostingClassifier(
                max_iter=300, learning_rate=0.05, max_depth=3,
                min_samples_leaf=40, l2_regularization=1.0,
                early_stopping=False, random_state=seed)),
        ])
    raise ValueError(f"unknown model: {model}")


def oos_scores_hourly(panel: hj.HourlyPanel, X: pd.DataFrame, Q: np.ndarray, *,
                      screen: str, model: str, H: int, n_blocks: int = N_BLOCKS,
                      warmup_days: int = WARMUP_DAYS, seed: int = G1_SEED,
                      min_samples: int = MIN_SAMPLES) -> HourlyScreenResult:
    """Expanding-window OOF P(quality_H) with a label-horizon embargo of H slots.

    ``X`` — long (slot, secid) feature frame (rank-transformed for rank models);
    ``Q`` — (n, m) label matrix.  A training row at slot ``s`` is usable when
    ``s + H < b0`` (its forward-H window ends before the block being predicted).
    Deterministic, no lookahead (module contract).
    """
    if model not in MODELS:
        raise ValueError(f"model must be an ML screen, got {model}")
    n, m = panel.n, panel.m
    Xv = X.to_numpy(float)
    feats_ok = np.isfinite(Xv).all(axis=1)
    lab = Q.ravel()
    slot_pos = np.repeat(np.arange(n), m)
    ml = feats_ok & np.isfinite(lab)

    warm_pos = int(np.searchsorted(panel.day_idx, warmup_days, side="left"))
    edges = np.linspace(int(warm_pos), n, n_blocks + 1).astype(int)

    S = np.full((n, m), np.nan)
    off = np.zeros((n, m), dtype=bool)
    last_model = None
    last_pred = np.zeros(n * m, dtype=bool)
    dropped: list[int] = []
    n_fits = 0
    for bi in range(n_blocks):
        b0, b1 = int(edges[bi]), int(edges[bi + 1])
        if b1 <= b0:
            continue
        train_mask = ml & (slot_pos + H < b0)      # embargo: horizon ends before block
        idx_tr = np.flatnonzero(train_mask)
        if len(idx_tr) < min_samples:
            dropped.append(bi)
            continue
        y = lab[idx_tr]
        if int(y.sum()) < 5 or int(y.shape[0] - y.sum()) < 5:
            dropped.append(bi)
            continue
        pipe = _make_pipeline(model, seed)
        pipe.fit(Xv[idx_tr], y)
        n_fits += 1
        last_model = pipe
        pred = feats_ok & (slot_pos >= b0) & (slot_pos < b1)
        if pred.any():
            last_pred = pred
            S.ravel()[pred] = pipe.predict_proba(Xv[pred])[:, 1]
            off.ravel()[pred] = True

    imp: dict[str, float] = {}
    if last_model is not None:
        est = last_model.named_steps.get("clf", last_model)
        names = list(X.columns)
        try:
            if hasattr(est, "feature_importances_"):
                impm = getattr(est, "feature_importances_", None)
            else:
                coeffs = np.asarray(est.coef_)
                impm = np.abs(coeffs[0] if coeffs.ndim > 1 else coeffs)
            if impm is not None:
                imp = {f"{names[j]}": round(float(impm[j]), 5)
                       for j in np.argsort(-np.asarray(impm))[:12]}
        except Exception:  # noqa: BLE001
            imp = {}

    score = pd.DataFrame(S, index=panel.hidx, columns=panel.secids)
    return HourlyScreenResult(
        screen=screen, model=model, H=H, score=score,
        n_fits=n_fits, dropped_blocks=dropped, off_mask=off,
        feature_importance=imp)


# ---------------------------------------------------------------------------
# OOF IC (the designed-hard gate) + gate helpers
# ---------------------------------------------------------------------------


def oof_ic(panel: hj.HourlyPanel, score: pd.DataFrame, H: int,
           min_names: int = MIN_IC_NAMES) -> dict:
    """Per-slot cross-sectional Spearman IC of OOF score vs fwd-H-own-bar ret.

    Averaged over slots with >= ``min_names`` finite pairs (score finite = OOF cells).
    Compared against ``IC_BAR`` downstream.
    """
    fwd = fwd_hourly_returns(panel, H)
    S = score.to_numpy(float)
    rho = []
    for s in range(panel.n):
        a, b = S[s], fwd[s]
        fin = np.isfinite(a) & np.isfinite(b)
        if int(fin.sum()) < min_names:
            continue
        r = spearmanr(a[fin], b[fin], nan_policy="omit").statistic
        if np.isfinite(r):
            rho.append(float(r))
    arr = np.array(rho, dtype=float)
    n_slots = max(len(arr), 1)
    mean = float(np.nanmean(arr)) if len(arr) else float("nan")
    sd = float(np.nanstd(arr, ddof=1)) if len(arr) > 1 else float("nan")
    n_eff = max(n_slots / max(H, 1), 1.0)
    se = sd / np.sqrt(n_eff) if np.isfinite(sd) else float("nan")
    return {
        "mean_ic": round(mean, 4) if np.isfinite(mean) else None,
        "std_ic": round(sd, 4) if np.isfinite(sd) else None,
        "n_slots": int(n_slots), "n_eff": round(float(n_eff), 1),
        "se": round(se, 4) if np.isfinite(se) else None,
        "ic_bar": IC_BAR,
        "meets_ic_bar": bool(np.isfinite(mean) and mean >= IC_BAR),
        "horizon_h": H,
    }


def book_src(res: hj.HourlyJudgedResult) -> dict:
    m = res.metrics
    return {"mean": m["monthly_mean_pct"], "p5": m["monthly_p5_pct"],
            "worst": m["monthly_worst_pct"], "maxdd": m["max_drawdown_pct"],
            "trades_pm": m["trades_per_month"], "cost": m["cost_drag_pct_per_month"],
            "empty": m["pct_hours_empty"], "n_entered": res.n_entered,
            "missed": res.n_missed,
            "missed_share": res.latency["missed_share"],
            "n_test": res.audit["n_test_in_aggregates"],
            "lookahead_ok": res.audit["lookahead_ok"]}


def gate_result(base_src: dict, screen_src: dict, boot: dict) -> dict:
    """Pack the per-screen book-gate verdict (OOF-IC gate is checked separately)."""
    d_mean_ok = (screen_src["mean"] > base_src["mean"] and boot["d_mean_ci_lb"] > 0)
    # Δ|maxDD| < 0  ==  d_maxdd > 0 under the negative-number convention
    d_dd_ok = (screen_src["maxdd"] > base_src["maxdd"] and boot["d_maxdd_ci_lb"] > 0)
    return {
        "d_mean_pct_month": boot["d_mean_pct_month"],
        "d_mean_ci_lb": boot["d_mean_ci_lb"],
        "d_maxdd_pp": boot["d_maxdd_pp"],
        "d_maxdd_ci_lb": boot["d_maxdd_ci_lb"],
        "p_mean": boot["p_mean"], "p_maxdd": boot["p_maxdd"],
        "n_months": boot["n_months"],
        "d_mean_ok": d_mean_ok, "d_maxdd_ok": d_dd_ok,
        "book_ok": bool(d_mean_ok or d_dd_ok),
        "cost_ok": bool(screen_src["cost"] <= 0.30),
        "missed_ok": bool(screen_src["missed_share"] <= 0.01),
        "n_test_in_aggregates": screen_src["n_test"],
        "lookahead_ok": screen_src["lookahead_ok"],
    }


def monthly_of(res: hj.HourlyJudgedResult, hidx: pd.DatetimeIndex) -> pd.Series:
    s = pd.Series(res.eq, index=hidx).dropna()
    return s.resample("ME").last().pct_change().dropna()


__all__ = [
    "HourlyScreenResult", "hourly_feature_dict", "hourly_daily_features",
    "screen_feature_names", "feature_long", "rank_features_long",
    "hourly_quality_labels", "fwd_hourly_returns", "oos_scores_hourly",
    "oof_ic", "book_src", "gate_result", "monthly_of",
    "IC_BAR", "G1_SEED", "MODELS", "SCREENS", "LABEL_H", "QUALITY_TH",
]
