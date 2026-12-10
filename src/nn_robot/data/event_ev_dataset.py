"""E2 event dataset (PLAN-20261210h, wave E2): model input + first-passage targets.

Purpose
-------
Builds the per-event feature/target frame the LP-Event-Net / LightGBM consume,
from **frozen** inputs only:
  * E0 event ledger frame (``events.compute_events`` -> 784 train/val rows,
    ``test`` masked before aggregation, audit bit);
  * frozen xsec panel (PIT ``<= d_lb`` tabular features);
  * frozen 1m shares lake (first-passage targets on ``d_ex``, 1m-path of the
    pre-ex day ``d_lb``);
  * frozen dividend lake (regularity) and securities-size snapshot.

Targets (per event, geometry ``b``): for a **short** entered at the open of the
first 1m bar of ``d_ex``,
  * ``TP = entry*(1 - b*sigma)``, ``SL = entry*(1 + 1*sigma)``,
  * ``hit_b = TP`` first-touched before ``SL`` (first-touch over intraday 1m;
    both-in-one-bar -> SL conservatively);
  * gross ``r_mult_b_variant``: ``+b`` (TP), ``-1`` (SL), else path to the
    day's exit close ``(main 18:50 MSK / evening 23:50 MSK)``:
    ``r = (entry - exit)/entry / sigma``;
  * net ``r_mult_b_variant - cost_R`` (cost_R = (2*commission + 2*PIT Roll
    half-spread)/sigma, E1 convention; NDFL 13 %% is a separate row, never in R).

Guarantees
----------
  * No RNG anywhere in the dataset (byte-deterministic across runs).
  * ``test`` rows of the E0 frame never enter a statistic/aggregate (mask
    before any aggregation; audit bit ``n_test_events_read_but_never_used``).
  * All tabular features are PIT ``<= d_lb`` (lookup at the event's ``d_lb``);
    the ex-open gap is kept **as an input feature only** (known at entry).
  * Frozen panel / dividend lake / shares lake / securities snapshot are
    read-only.
"""
from __future__ import annotations

import json
import hashlib
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from nn_robot.data.events import EventsConfig, compute_events
from nn_robot.data.event_baseline import (
    EventBaselineConfig, bar_days_msk, day_ordinals,
    read_pit_h_by_day,
)
from nn_robot.data.transport import PROJECT_ROOT

DEFAULT_EVENT_EV_YAML = "configs/event_ev.yaml"
EVENT_EV_DATASET_VERSION = "ev-e2-ds-1"

# fixed path-length budgets (pre-reg: path_day[128] + path_eve[64])
PATH_DAY_LEN = 128
PATH_EVE_LEN = 64

# exit-price variants (MSK hour thresholds: main session < 19, evening >= 19)
MAIN_MSK_HOUR = 19


class EventEvDatasetConfig(BaseModel):
    """E2 dataset config (``configs/event_ev.yaml`` section ``event_ev``).

    Paths are project-root relative (RULES §5). Parameters mirror E1/E0 so a
    bare config reproduces the exact same costed frame as E1.
    """

    events_config: str = "configs/events.yaml"
    panel: str = "data/reference/xsec_panel/RUN-20261208-xsec1/panel.parquet"
    shares_candles_root: str = \
        "data/raw/moex_shares/RUN-20261207-224128-ca68936/candles"
    dividends: str = \
        "data/raw/dividends/RUN-20261209-153338-86195cf/dividends.parquet"
    securities_size: str = \
        "data/raw/iss_securities/RUN-20261209-095130-8a75259/securities_size.parquet"
    baseline_shares_snapshot: str = \
        "data/processed/events_baseline/shares_tqbr_smal.snapshot.parquet"

    commission_pct_side: float = Field(default=0.0005, gt=0.0, lt=0.01)
    roll_window_days: int = Field(default=20, ge=2, le=252)
    roll_min_valid: int = Field(default=5, ge=1, le=60)

    # geometries (short): TP at +b*sigma, SL at -1*sigma
    geometries: tuple[float, ...] = (1.0, 1.5)
    exit_variants: tuple[str, ...] = ("main", "eve")
    path_day_len: int = Field(default=PATH_DAY_LEN, ge=16, le=512)
    path_eve_len: int = Field(default=PATH_EVE_LEN, ge=8, le=256)

    @classmethod
    def from_yaml(cls, path: Any = None) -> "EventEvDatasetConfig":
        import yaml

        cfg_path = Path(path if path is not None else DEFAULT_EVENT_EV_YAML)
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or "event_ev" not in raw:
            raise ValueError(f"{cfg_path}: expected a top-level 'event_ev' key")
        return cls.model_validate(raw["event_ev"])


# ---------------------------------------------------------------------------
# 1m session/path helpers
# ---------------------------------------------------------------------------
def _msk_hour(begin: pd.Series) -> np.ndarray:
    """MSK wall-clock hour per 1m bar (UTC begin + 3h)."""
    m = pd.to_datetime(begin) + pd.Timedelta(hours=3)
    return m.dt.hour.to_numpy()


def read_1m_day(shares_root: Path, secid: str, day_ord: int,
                ) -> pd.DataFrame | None:
    """All 1m bars of ``secid`` on MSK day ``day_ord`` (in time order).

    Returns a copy with columns ``[open, high, low, close, msk_hour]`` or None
    when the file/name is missing or the day has no valid bars.
    """
    f = Path(shares_root) / secid / "1m.parquet"
    if not f.exists():
        return None
    t = pd.read_parquet(f, columns=["begin", "open", "high", "low", "close"])
    if len(t) == 0:
        return None
    days = bar_days_msk(t["begin"])
    sel = days == int(day_ord)
    if not sel.any():
        return None
    d = t.loc[sel].copy()
    d["msk_hour"] = _msk_hour(d["begin"])
    ok = (d["open"] > 0) & (d["high"] > 0) & (d["low"] > 0) & (d["close"] > 0)
    d = d.loc[ok]
    if len(d) == 0:
        return None
    return d[["open", "high", "low", "close", "msk_hour"]].reset_index(drop=True)


def first_passage(day: pd.DataFrame, entry: float, tp: float, sl: float,
                  ) -> dict[str, Any]:
    """First-touch over intraday bars from ``entry`` (short side).

    ``tp`` < entry (profit barrier), ``sl`` > entry (loss barrier).  Hit when
    the low first reaches ``tp``; SL-first conservatively when a single bar
    touches both.  Returns flags + exit price at touch.
    """
    tp_first = False
    sl_first = False
    for _, r in day.iterrows():
        lo = float(r["low"]); hi = float(r["high"])
        hit_tp = lo <= tp
        hit_sl = hi >= sl
        if hit_tp and hit_sl:
            sl_first = True
            break
        if hit_tp:
            tp_first = True
            break
        if hit_sl:
            sl_first = True
            break
    return {"hit": tp_first, "tp_first": tp_first, "sl_first": sl_first,
            "touched": tp_first or sl_first}


# ---------------------------------------------------------------------------
# Tabular PIT features (all at d_lb)
# ---------------------------------------------------------------------------
def _panel_lookup(pc: pd.DataFrame, secid: str, day: pd.Timestamp,
                  col: str) -> float | None:
    try:
        v = pc.loc[(str(secid), pd.Timestamp(day)), col]
        return None if pd.isna(v) else float(v)
    except KeyError:
        return None


def panel_pit_features(tv: pd.DataFrame, panel: pd.DataFrame,
                       ) -> pd.DataFrame:
    """Attach PIT tabular features at ``d_lb`` from the frozen panel.

    Cross-sectional market regime (equal-weight close-to-close of the panel's
    cross-section) is computed PIT-ish: the value on calendar day D uses only
    close rows ``<= D`` (rolling over the daily series; the panel's ``close``
    per secid is as-of day close, so a 20-day rolling mean ending at D is PIT).
    """
    out = tv.copy()

    # market regime (PIT: rolling over daily series, value at D uses rows <= D)
    cl = panel.pivot_table(index="day", columns="secid",
                           values="close").sort_index()
    mkt_d = cl.pct_change(fill_method=None).mean(axis=1, skipna=True)
    mkt_ret_20 = mkt_d.rolling(20, min_periods=10).sum()
    mkt_vol_20 = mkt_d.rolling(20, min_periods=10).std()
    regime = pd.DataFrame({
        "mkt_ret_20": mkt_ret_20, "mkt_vol_20": mkt_vol_20}).dropna()

    # per-secid rolling series (chronological, PIT at d_lb)
    pc = panel.set_index(["secid", "day"]).sort_index()
    per: dict[str, pd.DataFrame] = {}
    for s, g in panel.groupby("secid", sort=False):
        gd = g.set_index("day").sort_index()
        roll = pd.DataFrame(index=gd.index)
        roll["close"] = gd["close"]
        roll["value20"] = gd["value"].rolling(20, min_periods=10).sum()
        roll["volume20"] = gd["volume"].rolling(20, min_periods=10).sum()
        roll["nt20"] = gd["numtrades"].rolling(20, min_periods=10).sum()
        roll["amihud20"] = (gd["value"].rolling(20, min_periods=10).sum()
                            / gd["volume"].rolling(20, min_periods=10).sum())
        per[str(s)] = roll

    feats: dict[str, list[float | None]] = {
        "value_20": [], "volume_20": [], "numtrades_20": [], "amihud_20": [],
        "liquid20": [], "pre_g5": [], "pre_g20": [], "dist52": [],
        "mn_cal": [], "mkt_ret_20": [], "mkt_vol_20": [],
    }

    for r in tv.itertuples(index=False):
        sid = str(r.secid)
        dts = pd.Timestamp(r.d_lb)
        rp = per.get(sid)
        feats["liquid20"].append(_panel_lookup(pc, sid, dts, "liquid20"))
        if rp is not None and dts in rp.index:
            prow = rp.loc[dts]
            feats["value_20"].append(_f(prow, "value20"))
            feats["volume_20"].append(_f(prow, "volume20"))
            feats["numtrades_20"].append(_f(prow, "nt20"))
            feats["amihud_20"].append(_f(prow, "amihud20"))
            rp_close = rp["close"].loc[:dts].dropna()
        else:
            feats["value_20"].append(None)
            feats["volume_20"].append(None)
            feats["numtrades_20"].append(None)
            feats["amihud_20"].append(None)
            rp_close = pd.Series(dtype=float)
        if len(rp_close) >= 6:
            feats["pre_g5"].append(float(rp_close.iloc[-1] / rp_close.iloc[-6] - 1.0))
        else:
            feats["pre_g5"].append(None)
        if len(rp_close) >= 21:
            feats["pre_g20"].append(float(rp_close.iloc[-1] / rp_close.iloc[-21] - 1.0))
        else:
            feats["pre_g20"].append(None)
        if len(rp_close) >= 1:
            w = rp_close.iloc[-min(len(rp_close), 252):]
            feats["dist52"].append(float(rp_close.iloc[-1] / w.max() - 1.0))
        else:
            feats["dist52"].append(None)
        mdr = regime.loc[dts] if dts in regime.index else None
        feats["mkt_ret_20"].append(
            None if mdr is None else float(mdr["mkt_ret_20"]))
        feats["mkt_vol_20"].append(
            None if mdr is None else float(mdr["mkt_vol_20"]))
        dl = (pd.to_datetime(r.last_buy_date) - pd.to_datetime(r.declared_date)).days
        feats["mn_cal"].append(float(dl))

    for c, vals in feats.items():
        out[c] = vals
    return out


def _f(row: pd.Series, col: str) -> float | None:
    v = row[col]
    return None if pd.isna(v) else float(v)


def _panel_lookup(panel_indexed: pd.DataFrame, secid: str, day: pd.Timestamp,
                  col: str) -> float | None:
    """Native panel column value at (secid, day) via MultiIndex tuple lookup."""
    try:
        v = panel_indexed.loc[(str(secid), pd.Timestamp(day)), col]
        return None if pd.isna(v) else float(v)
    except KeyError:
        return None


# ---------------------------------------------------------------------------
# Per-event 1m targets + paths
# ---------------------------------------------------------------------------
def d_ex_targets(tv: pd.DataFrame, shares_root: Path,
                 geometries: tuple[float, ...]) -> pd.DataFrame:
    """Compute per-event entry / first-passage targets on ``d_ex``.

    Adds: ``entry``, ``gap_1m`` (input), ``main_close``/``eve_close``,
    per-b ``hit_b``/``r_mult_b_main``/``r_mult_b_eve`` plus availability flags.
    """
    out = tv.copy()
    out["entry"] = np.nan
    out["eve_close"] = np.nan
    out["main_close"] = np.nan
    for b in geometries:
        out[f"hit_b{b}"] = False
        out[f"r_mult_b{b}_main"] = np.nan
        out[f"r_mult_b{b}_eve"] = np.nan

    def _exit_closes(d: pd.DataFrame) -> tuple[float | None, float | None]:
        main = d.loc[d["msk_hour"] < MAIN_MSK_HOUR, "close"]
        eve = d.loc[d["msk_hour"] >= MAIN_MSK_HOUR, "close"]
        mc = float(main.iloc[-1]) if len(main) else None
        ec = float(eve.iloc[-1]) if len(eve) else None
        return mc, ec

    for r in out.itertuples():
        day = read_1m_day(shares_root, str(r.secid), int(r.d_ex_ord))
        if day is None:
            continue
        entry = float(day["open"].iloc[0])
        mc, ec = _exit_closes(day)
        idx = r.Index
        out.at[idx, "entry"] = entry
        out.at[idx, "main_close"] = mc
        out.at[idx, "eve_close"] = ec
        sigma = float(r.sigma)
        if not (sigma > 0):
            continue
        for b in geometries:
            tp = entry * (1.0 - b * sigma)
            sl = entry * (1.0 + 1.0 * sigma)
            fp = first_passage(day, entry, tp, sl)
            out.at[idx, f"hit_b{b}"] = bool(fp["hit"])
            for variant, close in (("main", mc), ("eve", ec)):
                if fp["hit"]:
                    rm = b
                elif fp["sl_first"]:
                    rm = -1.0
                else:
                    if close is None:
                        out.at[idx, f"r_mult_b{b}_{variant}"] = np.nan
                        continue
                    rm = (entry - float(close)) / entry / sigma
                out.at[idx, f"r_mult_b{b}_{variant}"] = rm
    return out


def d_lb_paths(tv: pd.DataFrame, shares_root: Path, *,
               path_day_len: int, path_eve_len: int) -> pd.DataFrame:
    """Per-event 1m-path of the pre-ex day ``d_lb`` (TCN input).

    Returns two fixed-length price-return lists per event plus masks.
    ``path_day``: per-bar ``close/prev_close - 1`` over the whole MSK day
    (returns are day-local; first bar of the day -> 0.0), truncated to
    ``path_day_len``; ``path_eve``: same for the evening session (masked when
    absent).  Emptiness is always signalled by the separate mask, never by
    sentinel price values.
    """
    out = tv.copy()
    out["path_day"] = np.empty(len(out), dtype=object)
    out["path_day_mask"] = np.empty(len(out), dtype=object)
    out["path_eve"] = np.empty(len(out), dtype=object)
    out["path_eve_mask"] = np.empty(len(out), dtype=object)
    out["eve_avail"] = False

    for i, r in enumerate(out.itertuples()):
        day = read_1m_day(shares_root, str(r.secid), int(r.d_lb_ord))
        pd_ = np.zeros(path_day_len, dtype=float)
        pdm = np.zeros(path_day_len, dtype=float)
        pe = np.zeros(path_eve_len, dtype=float)
        pem = np.zeros(path_eve_len, dtype=float)
        if day is not None:
            closes = day["close"].to_numpy(dtype=float)
            rets = np.zeros(len(closes), dtype=float)
            rets[1:] = closes[1:] / closes[:-1] - 1.0
            n = min(len(rets), path_day_len)
            pd_[:n] = rets[:n]
            pdm[:n] = 1.0
            eve = day.loc[day["msk_hour"] >= MAIN_MSK_HOUR]
            if len(eve):
                ec = eve["close"].to_numpy(dtype=float)
                er = np.zeros(len(ec), dtype=float)
                er[1:] = ec[1:] / ec[:-1] - 1.0
                ne = min(len(er), path_eve_len)
                pe[:ne] = er[:ne]
                pem[:ne] = 1.0
                out.iat[i, out.columns.get_loc("eve_avail")] = True
        out.iat[i, out.columns.get_loc("path_day")] = pd_.tolist()
        out.iat[i, out.columns.get_loc("path_day_mask")] = pdm.tolist()
        out.iat[i, out.columns.get_loc("path_eve")] = pe.tolist()
        out.iat[i, out.columns.get_loc("path_eve_mask")] = pem.tolist()
    return out


# ---------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------
def _attach_identity(cfg: EventEvDatasetConfig
                     ) -> tuple[pd.DataFrame, int]:
    """E0 train/val frame with cost PIT h (E1) and d_lb/d_ex ordinals.

    Returns ``(frame, n_test_read)`` where ``n_test_read`` is the E0 audit bit
    (test events read from the ledger but never included in any aggregate).
    """
    root = PROJECT_ROOT
    ev_cfg = EventsConfig.from_yaml(root / cfg.events_config)
    e0r, _events, tv = compute_events(ev_cfg)
    tv = tv.copy()
    tv["secid"] = tv["secid"].astype(str)
    # canonical E1 cost (PIT Roll half-spread at d_ex, E1 config)
    e1cfg = EventBaselineConfig()
    panel = pd.read_parquet(root / cfg.panel)
    tvc = tv.copy()
    tvc = _attach_pre(tvc, panel)
    tvc["d_lb_ord"] = day_ordinals(tvc["d_lb"])
    tvc["d_ex_ord"] = day_ordinals(tvc["d_ex"])
    tvc, gaps = _attach_h_frac(tvc, root / cfg.shares_candles_root,
                               window_days=cfg.roll_window_days,
                               min_valid=cfg.roll_min_valid)
    # _attach_h_frac drops d_ex_ord; both ordinals are needed downstream
    tvc["d_lb_ord"] = day_ordinals(tvc["d_lb"])
    tvc["d_ex_ord"] = day_ordinals(tvc["d_ex"])
    tvc["cost_frac"] = 2 * cfg.commission_pct_side + 2 * tvc["h_frac"]
    tvc["cost_R"] = tvc["cost_frac"] / tvc["sigma"]
    tvc["costed"] = tvc["cost_R"].notna().astype(bool)
    n_test_read = int(e0r.get("audit_bits", {}).get(
        "n_test_events_read_but_never_used", 0))
    return tvc, n_test_read


def _attach_pre(tv: pd.DataFrame, panel: pd.DataFrame) -> pd.DataFrame:
    """pre = panel close at d_lb (E1 verbatim helper)."""
    panel = panel.copy()
    panel["day"] = pd.to_datetime(panel["day"]).astype("datetime64[ns]")
    pc = panel.set_index(["secid", "day"]).sort_index()
    pre: list[float] = []
    for r in tv.itertuples(index=False):
        try:
            pre.append(float(pc.loc[(str(r.secid),
                                     pd.Timestamp(r.d_lb)), "close"]))
        except KeyError:
            pre.append(np.nan)
    out = tv.copy()
    out["pre"] = pre
    return out


def _attach_h_frac(tv: pd.DataFrame, shares_root: Path, *,
                   window_days: int, min_valid: int) -> tuple[pd.DataFrame,
                                                              list[str]]:
    """PIT half-spread fraction at d_ex (E1 verbatim)."""
    out = tv.copy()
    out["h_frac"] = np.nan
    gaps: list[str] = []
    for sid, g in out.groupby("secid", sort=False):
        h_by_day = read_pit_h_by_day(shares_root, sid, window_days=window_days,
                                     min_valid=min_valid)
        if h_by_day is None:
            gaps.append(sid)
            continue
        h = np.asarray([h_by_day.get(int(o), np.nan)
                        for o in g["d_ex_ord"].to_numpy()], dtype=float)
        pre = g["pre"].to_numpy(dtype=float)
        with np.errstate(invalid="ignore", divide="ignore"):
            out.loc[g.index, "h_frac"] = h / pre
    out["h_na"] = out["h_frac"].isna().astype(bool)
    return out.drop(columns=["d_ex_ord"]), gaps


def _attach_dividend_info(tv: pd.DataFrame, dividends_path: Path,
                          securities_path: Path) -> pd.DataFrame:
    """regularity (lake) + ln(ISSUESIZE) (frozen snapshot)."""
    root = PROJECT_ROOT
    out = tv.copy()
    div = pd.read_parquet(root / dividends_path)
    for c in ("secid",):
        div[c] = div[c].astype(str)
    for c in ("declared_date", "last_buy_date", "record_date"):
        div[c] = pd.to_datetime(div[c], errors="coerce")
    div["dividend_net"] = pd.to_numeric(div["dividend_net"], errors="coerce")
    key = ["secid", "declared_date", "last_buy_date", "record_date",
           "dividend_net"]
    div = div.drop_duplicates(subset=key, keep="first").reset_index(drop=True)
    # left (E0 frame) may contain the true lake duplicate AQUA 2024-07-08
    # (two identical rows sharing all 5 keys -> legit, both map to one div row);
    # right is unique on `key` so the merge is row-preserving.
    out = out.merge(div[key + ["regularity"]], on=key, how="left")
    out["regularity"] = out["regularity"].fillna("")
    reg_codes = {"": 0, "Annual": 1, "Semi-Anl": 2, "Quarter": 3, "Irreg": 4}
    out["regularity_code"] = out["regularity"].map(reg_codes).fillna(0).astype(int)
    sec = pd.read_parquet(root / securities_path)
    sec["SECID"] = sec["SECID"].astype(str)
    sec = sec.rename(columns={"SECID": "secid"})
    out = out.merge(sec[["secid", "ISSUESIZE"]], on="secid", how="left",
                    validate="many_to_one")
    out["ln_isssize"] = np.log(out["ISSUESIZE"].astype(float)).where(
        out["ISSUESIZE"].notna())
    return out


def build_event_ev_dataset(
    cfg: EventEvDatasetConfig | None = None,
    *,
    run_id: str | None = None,
    out_root: str | None = None,
) -> dict[str, Any]:
    """Full E2 dataset build -> report dict; persists parquet + manifest.

    Deterministic (no RNG); test excluded before aggregation (audit bit).
    """
    cfg = cfg or EventEvDatasetConfig()
    root = PROJECT_ROOT
    import hashlib as _hl
    import time

    base, n_test_read = _attach_identity(cfg)
    gaps_secids = sorted(set(base.loc[base["h_na"], "secid"]))

    # PIT tabular features
    panel = pd.read_parquet(root / cfg.panel)
    base = panel_pit_features(base, panel)
    base = _attach_dividend_info(base, cfg.dividends, cfg.securities_size)

    # ex-date calendar hallmarks (PIT: d_ex known from declared/last_buy)
    base["ex_month"] = pd.to_datetime(base["d_ex"]).dt.month.astype(int)
    base["ex_dow"] = pd.to_datetime(base["d_ex"]).dt.dayofweek.astype(int)

    # 1m targets + paths
    t = d_ex_targets(base, root / cfg.shares_candles_root,
                     geometries=cfg.geometries)
    t = d_lb_paths(t, root / cfg.shares_candles_root,
                   path_day_len=cfg.path_day_len,
                   path_eve_len=cfg.path_eve_len)

    # gap feature (input only) = entry/pre - 1
    with np.errstate(invalid="ignore", divide="ignore"):
        t["gap_1m"] = t["entry"] / t["pre"] - 1.0

    # costed + availability masks (r_mult NaN <-> no touch & no that exit close)
    t["costed"] = t["cost_R"].notna()
    t["entry_ok"] = t["entry"].notna()
    for b in cfg.geometries:
        for v in cfg.exit_variants:
            t[f"ok_b{b}_{v}"] = (
                t["costed"] & t["entry_ok"]
                & t[f"r_mult_b{b}_{v}"].notna()).astype(bool)

    t = t.reset_index(drop=True)

    # persist (run.json + manifest + parquet)
    rid = run_id or ("RUN-" + time.strftime("%Y%m%d-%H%M%S") + "-ev2")
    if out_root and Path(out_root).is_absolute():
        out_dir = Path(out_root)
    else:
        out_dir = root / (out_root or f"data/processed/events_e2/{rid}")
    out_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = out_dir / "events_e2.parquet"
    t.to_parquet(parquet_path, index=False)
    parquet_sha = _hl.sha256(parquet_path.read_bytes()).hexdigest()

    manifest = {
        "run_id": rid,
        "version": EVENT_EV_DATASET_VERSION,
        "n_trainval": int(len(t)),
        "seg_counts": {k: int(v) for k, v in t["seg"].value_counts().items()},
        "n_test_events_read_but_never_used": int(n_test_read),
        "parquet_sha256": parquet_sha,
        "gaps_secids": gaps_secids,
        "geometries": list(cfg.geometries),
        "exit_variants": list(cfg.exit_variants),
        "path_day_len": cfg.path_day_len,
        "path_eve_len": cfg.path_eve_len,
    }

    report = dataset_report(t, cfg, rid, git_sha_of(), parquet_sha, manifest)
    (out_dir / "run.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=_json_default),
        encoding="utf-8")
    return report


def _json_default(o: Any) -> Any:
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (pd.Timestamp,)):
        return str(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def git_sha_of() -> str:
    try:
        import subprocess
        out = subprocess.run(["git", "rev-parse", "HEAD"],
                             capture_output=True, text=True, cwd=PROJECT_ROOT)
        return out.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def dataset_report(frame: pd.DataFrame, cfg: EventEvDatasetConfig,
                   run_id: str, git_sha: str,
                   payload_sha: str, manifest: dict) -> dict[str, Any]:
    """Numerical report: blind anchors (same engine, all costed), coverage,
    audit bit."""
    tv = frame[frame["seg"].isin(["train", "val"])]
    n_costed = int(tv["costed"].sum())
    n_entry = int((tv["costed"] & tv["entry_ok"]).sum())
    blind: dict[str, Any] = {}
    for b in cfg.geometries:
        for v in cfg.exit_variants:
            rcol = f"r_mult_b{b}_{v}"
            use = tv[tv[f"ok_b{b}_{v}"].astype(bool)]
            r = use[rcol].dropna()
            if len(r):
                blind[f"b{b}_{v}"] = {
                    "n": int(len(r)),
                    "EV": round(float(r.mean()), 4),
                    "hit": round(float(use.loc[r.index, f"hit_b{b}"].mean()), 4),
                    "R_train": round(float(use.loc[use["seg"] == "train",
                                                   rcol].mean()), 4),
                    "R_val": round(float(use.loc[use["seg"] == "val",
                                                 rcol].mean()), 4),
                }
            else:
                blind[f"b{b}_{v}"] = {"n": 0, "EV": None, "hit": None}
    return {
        "version": EVENT_EV_DATASET_VERSION,
        "run_id": run_id,
        "git_sha": git_sha,
        "payload_sha256": payload_sha,
        "n_trainval": int(len(tv)),
        "seg_counts": {k: int(v) for k, v in tv["seg"].value_counts().items()},
        "n_costed": n_costed,
        "n_costed_entry": n_entry,
        "n_test_events_read_but_never_used": int(
            manifest.get("n_test_events_read_but_never_used", 0)),
        "blind_anchor_same_engine": blind,
        "manifest": manifest,
    }
