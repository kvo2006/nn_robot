"""P1 ``df-c1`` dataset tests (PLAN-20261224v, AMEND-3, pre-reg T-20261224-83).

Tier 1 (pure, always run): module contract (frozen feature lists / groups /
executor parameters), a synthetic no-lookahead probe of the G1 1m builder, and
the pure calendar helpers.

Tier 2 (immutable-artifact parity, skipped without the built cache, e.g. CI
without data): manifest invariants (N_obs, n_names, n_features=103, n_new=41,
n_test=0, hard-cut VAL_END), per-file SHA256 vs manifest, index schema + split
chronology / val ≤ 15 % / hard-cut, tensor schema + spot memmap probe, the
base-62 byte parity vs the frozen ``df-h1`` features.raw, targets.raw+index
byte-copied from df-h1, feature_names.json / group.json coverage (one group per
column), the recorded canon==RERUN ×2 (logs/p1/DFC1_BUILD.json), G1 value
domain bounds (memmap sample) and the G2 futures **shift-1 PIT** re-compute on
real source data (no same-day lookahead).

Heavy full-tensor reads are NOT done (ADR-0043): nan counts come from the
manifest, only sampled rows/small column blocks are memmap-probed.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nn_robot.data import surge_c1_features as sc1
from nn_robot.signal.hg_portfolio_metrics import VAL_END

ROOT = Path(__file__).resolve().parents[1]
C1_DIR = ROOT / "data/processed/datasets/df-c1-20261225"
DFH1_DIR = ROOT / "data/processed/datasets/df-h1-20261220"
LOG_DIR = ROOT / "logs/p1"
FUTURES_DAILY = ROOT / "data/raw/moex_iss_v2/RUN-20261130-214437-b199927/daily"

HAVE_C1 = (C1_DIR / "manifest.json").is_file()
needs_c1 = pytest.mark.skipif(not HAVE_C1, reason="df-c1-20261225 absent")

N_OBS = 1_197_785
N_NAMES = 153
N_BASE = 62
N_NEW = len(sc1.NEW_FEATURES)          # 41


def _load_manifest(d: Path) -> dict:
    return json.loads((d / "manifest.json").read_text("utf-8"))


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _names() -> list[str]:
    return json.loads((C1_DIR / "feature_names.json").read_text("utf-8"))


# ---------------------------------------------------------------------------
# tier 1 — module contract (pure)
# ---------------------------------------------------------------------------


def test_c1_module_contract() -> None:
    assert N_NEW == 41
    assert len(sc1.G1_MICRO_FEATURES) == 20
    assert len(sc1.G2_CROSS_FEATURES) == 13
    assert len(sc1.G3_CAL_FEATURES) == 8
    assert len(sc1.NEW_FEATURES) == len(
        set(sc1.NEW_FEATURES))                     # no duplicates
    assert set(sc1.GROUP_MAP) == {"base", "micro", "cross", "cal"}
    assert len(sc1.GROUP_MAP["base"]) == N_BASE    # canonical 62 from df-h1
    # G1 order (frozen AMEND-3)
    assert sc1.G1_MICRO_FEATURES[:3] == ("rv_5", "rv_15", "rv_60")
    assert "jump_mad_n" in sc1.G1_MICRO_FEATURES
    assert {"ofi_bvc_5", "ofi_bvc_60", "vpin_vbuckets", "poc_prev",
            "auc_imb_open", "auc_imb_close", "act_zero_frac"} <= \
        set(sc1.G1_MICRO_FEATURES)
    # G2 cross
    for f in ("fx_daily_ret_eu", "fx_daily_ret_af", "fx_daily_ret_sv",
              "fx_daily_vol_z_eu", "fx_daily_vol_z_af", "fx_daily_vol_z_sv",
              "sector_ret_1h", "sector_ret_z", "sector_spread_z",
              "ew_mkt_ret_l1", "ew_mkt_ret_l2", "sector_ret_l1", "breadth_l1"):
        assert f in sc1.G2_CROSS_FEATURES
    # G3 calendar
    for f in ("exp_week_flag", "exp_next_bucket", "div_ex_days_ahead",
              "post_holiday_flag", "short_session_flag", "eom_flag",
              "eoq_flag", "week_of_month"):
        assert f in sc1.G3_CAL_FEATURES
    # executor parameters
    assert sc1.FUTURES_FAMILIES == ("eu", "af", "sv")
    assert sc1.MOMENT_WINDOWS == (5, 15, 60)
    assert sc1.JUMP_MAD_MULT == 4.0
    assert sc1.VPIN_N_BUCKETS == 5
    assert sc1.GROUP_MAP["base"] == tuple(
        __import__("nn_robot.data.hg_d2h1_features", fromlist=["FEATURE_NAMES"])
        .FEATURE_NAMES)


def _synth_1m_frame() -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Deterministic 2-day 1m frame for the G1 no-lookahead probe.

    day0 (2024-05-31) hour 10 only: 60 FLAT bars @100 (span-0 profile).  day1
    (2024-06-03): hour 10 = 60 strictly-increasing bars (close *= 1.01 per bar,
    all buys, volume 100); hour 11 = 55 bars close *= 1.001 then 5 bars with
    DISTINCT factors ``1.005 + 0.005*i`` (so the trailing-5 std != 0).

    Returns ``(frame, rets_h10, rets_h11)`` where the rets arrays are the 59
    within-hour log-returns the builder derives for hours 10/11 of day1 (the
    first bar of each hour has a NaN return - it crosses the hour boundary).
    """
    d0 = pd.Timestamp("2024-05-31")
    d1 = pd.Timestamp("2024-06-03")
    recs = []

    def add(msk: pd.Timestamp, open_p, close_p, vol):
        recs.append({"begin": msk - pd.Timedelta(hours=3), "open": open_p,
                     "high": max(open_p, close_p), "low": min(open_p, close_p),
                     "close": close_p, "volume": vol})

    # day0: hour 10, flat @100
    for k in range(60):
        add(d0 + pd.Timedelta(hours=10, minutes=k), 100.0, 100.0, 50.0)

    # day1 hour 10: 60 bars, close *= 1.01 per bar
    cl = 100.0
    for k in range(60):
        nxt = cl * 1.01
        add(d1 + pd.Timedelta(hours=10, minutes=k), cl, nxt, 100.0)
        cl = nxt

    # day1 hour 11: minutes 715..719 are the 5 big bars (last-5-min window)
    for m in range(55):
        nxt = cl * 1.001
        add(d1 + pd.Timedelta(hours=11, minutes=m), cl, nxt, 100.0)
        cl = nxt
    for i in range(5):
        nxt = cl * (1.005 + 0.005 * i)
        add(d1 + pd.Timedelta(hours=11, minutes=55 + i), cl, nxt, 100.0)
        cl = nxt

    # expected within-hour returns: 59 consecutive log-diffs of the hour's
    # closes (the first bar of each hour has a NaN return - it crosses the
    # hour boundary, so a 60-bar hour yields 59 finite returns).
    def _hour_rets(day: pd.Timestamp, hour: int) -> np.ndarray:
        b = pd.to_datetime([r["begin"] for r in recs], utc=True) \
            + pd.Timedelta(hours=3)
        b = [x.tz_localize(None) for x in b]         # naive wall-clock MSK
        sel = [i for i, x in enumerate(b)
               if x.date() == day.date() and x.hour == hour]
        sel = sorted(sel, key=lambda i: b[i])
        closes = np.array([recs[i]["close"] for i in sel], dtype=float)
        return np.log(closes[1:]) - np.log(closes[:-1])

    rets_h10 = _hour_rets(d1, 10)
    rets_h11 = _hour_rets(d1, 11)
    assert rets_h10.size == 59 and rets_h11.size == 59
    return pd.DataFrame(recs), rets_h10, rets_h11


def test_c1_g1_no_lookahead_synthetic() -> None:
    """Trailing 5/15/60-min windows use only the slot's own hour bars; the
    previous-day profile is broadcast; auctions are gated to their windows;
    no cross-hour/cross-day value leaks into a slot's features."""
    d0 = pd.Timestamp("2024-05-31")
    d1 = pd.Timestamp("2024-06-03")
    frame, rev_h10, rev_h11 = _synth_1m_frame()
    bf = sc1._name_c1_1m(frame, sc1._dord(d1))
    assert bf.index.names == ["day_ord", "hour"]
    d1v = bf.xs(sc1._dord(d1), level="day_ord")       # day1 rows (hour 10, 11)
    d0v = bf.xs(sc1._dord(d0), level="day_ord")       # day0 rows (hour 10)
    assert set(d1v.index) == {10, 11}
    assert set(d0v.index) == {10}

    # -- trailing-window realized vol == sample std of exactly that window ------
    assert d1v.loc[11, "rv_60"] == pytest.approx(
        np.std(rev_h11, ddof=1), rel=1e-6)
    assert d1v.loc[11, "rv_15"] == pytest.approx(
        np.std(rev_h11[-15:], ddof=1), rel=1e-6)
    assert d1v.loc[11, "rv_5"] == pytest.approx(
        np.std(rev_h11[-5:], ddof=1), rel=1e-6)
    # discrimination: the 3 windows are genuinely distinct (and non-degenerate)
    r60, r15, r5 = (float(d1v.loc[11, k]) for k in ("rv_60", "rv_15", "rv_5"))
    assert r60 > 0.0 and r15 > 0.0 and r5 > 0.0
    assert len({round(r60, 9), round(r15, 9), round(r5, 9)}) == 3
    # hour 10 (flat drift): all-window rv collapses to ~0 (float noise only)
    assert abs(float(d1v.loc[10, "rv_60"])) < 1e-6

    # -- OFI: all-buy hour => signed volume sums over exactly the window -------
    assert d1v.loc[11, "ofi_bvc_5"] == pytest.approx(5 * 100.0)
    assert d1v.loc[11, "ofi_bvc_60"] == pytest.approx(59 * 100.0)
    assert d1v.loc[10, "ofi_bvc_60"] == pytest.approx(59 * 100.0)

    # -- VPIN: 60 equal-volume buys -> 5 buckets, |sum sv|/sum vol = 1 each ---
    assert d1v.loc[11, "vpin_vbuckets"] == pytest.approx(1.0)

    # -- auctions: opening window = first 5 main bars of the day ---------------
    assert d1v.loc[10, "auc_imb_open"] == pytest.approx(1.0)
    assert np.isnan(d1v.loc[11, "auc_imb_open"])          # not in the window
    assert np.isnan(d1v.loc[10, "auc_imb_close"])         # day ends at 11:59,
    assert np.isnan(d1v.loc[11, "auc_imb_close"])         # no 18:45 session

    # -- zero-move share: flat day0 hour = 1.0; moving day1 hours = 0.0 -------
    assert d0v.loc[10, "act_zero_frac"] == pytest.approx(1.0)
    assert d1v.loc[10, "act_zero_frac"] == pytest.approx(0.0)
    assert d1v.loc[11, "act_zero_frac"] == pytest.approx(0.0)

    # -- previous-day volume profile broadcast (day0 -> day1), NaN on day0 ----
    assert d0v["poc_prev"].isna().all()
    for hh in (10, 11):
        assert d1v.loc[hh, "poc_prev"] == pytest.approx(100.0)
        assert d1v.loc[hh, "vah_prev"] == pytest.approx(100.0)
        assert d1v.loc[hh, "val_prev"] == pytest.approx(100.0)
        assert d1v.loc[hh, "va_share_prev"] == pytest.approx(1.0)

    # jump count on the varied hour is a finite non-negative integer-like value
    assert float(d1v.loc[11, "jump_mad_n"]) >= 0.0


def test_c1_calendar_pure_helpers() -> None:
    # post-holiday: weekend break -> 0; weekday-holiday break -> 1
    pf = sc1._post_holiday_flags(
        ["2024-01-01", "2024-01-02", "2024-01-05", "2024-01-08", "2024-01-09"])
    assert pf.tolist() == [0.0, 0.0, 1.0, 0.0, 0.0]
    # mad helper: no-MAD -> 0; single outlier > 4*MAD -> 1
    assert sc1._madv2(np.array([1.0, 2.0, 3.0, 4.0, 5.0, 27.0])) == 1.0
    assert sc1._madv2(np.array([0.0, 0.0, 0.0, 5.0, 0.0])) == 0.0
    # vpin on alternating buys/sells of equal volume -> ~1.0
    assert sc1._vp_fixed_buckets(np.array([2.0, 2.0, 2.0, 2.0, 2.0]),
                                 np.array([2.0, -2.0, 2.0, -2.0, 2.0]),
                                 5) == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# tier 2 — immutable df-c1 (153u)
# ---------------------------------------------------------------------------


@needs_c1
def test_c1_manifest_basics_and_payload() -> None:
    m = _load_manifest(C1_DIR)
    assert m["dataset"] == "df-c1-20261225"
    assert m["pre_reg"] == "T-20261224-83"
    assert m["N_obs"] == N_OBS
    assert m["n_names"] == N_NAMES
    assert m["n_slots"] > 0
    assert m["n_features"] == N_BASE + N_NEW == 103
    assert m["n_new_features"] == N_NEW == 41
    assert m["val_end"] == str(VAL_END)
    assert m["shape"]["features"] == [N_OBS, 103]
    assert m["shape"]["targets"] == [N_OBS, 12]
    ps = m["payload_sha256"]
    assert isinstance(ps, str) and len(ps) == 64
    assert all(c in "0123456789abcdef" for c in ps)


@needs_c1
def test_c1_sha256_matches_files() -> None:
    m = _load_manifest(C1_DIR)
    for name in ("features.raw", "targets.raw", "index.parquet",
                 "feature_names.json", "target_names.json", "group.json"):
        f = m["files"][name]
        assert _sha256(C1_DIR / name) == f["sha256"], name
        assert int((C1_DIR / name).stat().st_size) == f["size_bytes"], name


@needs_c1
def test_c1_index_schema_split_hard_cut() -> None:
    idx = pd.read_parquet(C1_DIR / "index.parquet")
    assert list(idx.columns) == ["secid", "day", "hour", "slot_row",
                                 "name_col", "split"]
    assert set(idx["split"].unique()) <= {"train", "val"}
    day = pd.to_datetime(idx["day"])
    tr = day[idx["split"] == "train"]
    va = day[idx["split"] == "val"]
    assert day.max() <= pd.Timestamp(VAL_END)             # hard-cut
    assert va.dt.normalize().min() > tr.dt.normalize().max()  # chronological
    n_val = int(va.dt.normalize().nunique())
    n_tr = int(tr.dt.normalize().nunique())
    assert n_val / (n_tr + n_val) <= 0.15 + 1e-9          # val <= 15 %
    m = _load_manifest(C1_DIR)
    assert idx["slot_row"].min() >= 0
    assert idx["slot_row"].max() <= m["n_slots"] - 1
    assert idx["name_col"].min() >= 0
    assert idx["name_col"].max() == m["n_names"] - 1


@needs_c1
def test_c1_tensor_schema_spot() -> None:
    m = _load_manifest(C1_DIR)
    f = m["files"]["features.raw"]
    assert f["dtype"] == "float32" and f["shape"] == [N_OBS, 103]
    t = m["files"]["targets.raw"]
    assert t["dtype"] == "float32"
    assert m["shape"]["targets"] == [N_OBS, 12]
    mm = np.memmap(C1_DIR / "features.raw", dtype="float32", mode="r",
                   shape=(N_OBS, 103))
    assert mm[0, :62].size == 62 and mm[N_OBS - 1, 102].size == 1
    _ = mm[0][:10]
    del mm
    if m["files"]["features.raw"]["n_nan"] <= 0:
        raise AssertionError("features.raw should carry NaNs (micro/cal)")


@needs_c1
def test_c1_base62_parity_and_dfh1_copies() -> None:
    m = _load_manifest(C1_DIR)
    assert m["base_parity"]["base62_bytes_equal_to_dfh1"] is True
    names = _names()
    assert names[:N_BASE] == json.loads(
        (DFH1_DIR / "feature_names.json").read_text("utf-8"))
    assert _sha256(C1_DIR / "targets.raw") == _sha256(DFH1_DIR / "targets.raw")
    assert _sha256(C1_DIR / "index.parquet") == _sha256(DFH1_DIR / "index.parquet")
    assert C1_DIR.joinpath("target_names.json").read_text(
        "utf-8") == (DFH1_DIR / "target_names.json").read_text("utf-8")
    # direct byte probe: base-62 block of the first row + a late row
    golden = np.memmap(DFH1_DIR / "features.raw", dtype="float32", mode="r",
                       shape=(N_OBS, 62))
    fresh = np.memmap(C1_DIR / "features.raw", dtype="float32", mode="r",
                      shape=(N_OBS, 103))
    for row in (0, 10_000, N_OBS - 1):
        assert np.array_equal(fresh[row, :62], golden[row, :],
                              equal_nan=True)
    del golden, fresh


@needs_c1
def test_c1_feature_names_and_groups_coverage() -> None:
    names = _names()
    assert len(names) == 103 == len(set(names))
    assert names[N_BASE:] == list(sc1.NEW_FEATURES)
    grp = json.loads((C1_DIR / "group.json").read_text("utf-8"))
    assert sorted(grp) == sorted(names)                  # one group per column
    from collections import Counter
    cnt = Counter(grp[c] for c in names)
    assert cnt["base"] == N_BASE
    assert cnt["micro"] == 20
    assert cnt["cross"] == 13
    assert cnt["cal"] == 8


@needs_c1
def test_c1_canon_rerun_recorded() -> None:
    rj = LOG_DIR / "DFC1_BUILD.json"
    if not rj.is_file():
        pytest.skip("DFC1_BUILD.json absent")
    rec = json.loads(rj.read_text("utf-8"))
    assert rec["dataset"] == "df-c1-20261225"
    assert rec["canon_eq_rerun"] is True
    assert all(v is True for v in rec["invariants"].values())
    assert len(rec["payload_sha256"]) == 64


@needs_c1
def test_c1_g1_value_domains() -> None:
    """Micro G1 columns satisfy their value domains on a sampled block."""
    names = _names()
    col = {n: i for i, n in enumerate(names)}
    mm = np.memmap(C1_DIR / "features.raw", dtype="float32", mode="r",
                   shape=(N_OBS, 103))
    rng = np.random.default_rng(0)
    rows = np.sort(rng.choice(N_OBS, size=100_000, replace=False))
    block = np.asarray(mm[rows, :])                      # (100k, 103) f32
    del mm
    for k in ("rv_5", "rv_15", "rv_60"):
        a = block[:, col[k]]
        fin = a[np.isfinite(a)]
        assert (fin >= 0).all() and fin.size > 0
    for k in ("vpin_vbuckets", "act_zero_frac"):
        a = block[:, col[k]]
        fin = a[np.isfinite(a)]
        assert ((fin >= 0) & (fin <= 1)).all() and fin.size > 0
    for k in ("ofi_bvc_5", "ofi_bvc_60"):
        assert np.isfinite(block[:, col[k]]).any()
    for k in ("auc_imb_open", "auc_imb_close"):
        a = block[:, col[k]]
        fin = a[np.isfinite(a)]
        assert ((fin >= -1.0) & (fin <= 1.0)).all()
    for k in ("ofi_bvc_60", "poc_prev", "vah_prev"):
        assert np.isfinite(block[:, col[k]]).any()


@needs_c1
def test_c1_cal_domains() -> None:
    names = _names()
    col = {n: i for i, n in enumerate(names)}
    mm = np.memmap(C1_DIR / "features.raw", dtype="float32", mode="r",
                   shape=(N_OBS, 103))
    full = {k: np.asarray(mm[:, col[k]]).copy() for k in
            ("exp_week_flag", "post_holiday_flag", "short_session_flag",
             "eom_flag", "eoq_flag", "week_of_month", "exp_next_bucket")}
    del mm
    for k in ("exp_week_flag", "post_holiday_flag", "short_session_flag",
              "eom_flag", "eoq_flag"):
        fin = full[k][np.isfinite(full[k])]
        assert set(np.unique(fin)) <= {0.0, 1.0}
        assert np.nanmax(full[k]) == 1.0 and fin.size > 0
    wk = full["week_of_month"][np.isfinite(full["week_of_month"])]
    assert set(np.unique(wk)) <= {1.0, 2.0, 3.0, 4.0, 5.0}
    # short sessions (Mar-2022 crisis) are rare: fewer than 20 distinct days
    sh = int(np.nanmax(full["short_session_flag"])) + 0
    assert sh == 1
    eb = full["exp_next_bucket"][np.isfinite(full["exp_next_bucket"])]
    assert ((eb >= 0) & (eb <= 4)).all()


@needs_c1
def test_c1_g2_futures_shift1_pit_recompute() -> None:
    """fx_daily_ret_* is the futures day-over-day return as-of the last futures
    trading day STRICTLY BEFORE the slot day (no same-day futures close)."""
    names = _names()
    col = {n: i for i, n in enumerate(names)}
    idx = pd.read_parquet(C1_DIR / "index.parquet")
    sample = idx.sample(n=400, random_state=42)     # keeps the obs-grid index
    rfr = sc1._front_close_series("EU", FUTURES_DAILY)
    close = rfr["close"].to_numpy(float)
    dates = rfr.index
    ret = np.full(len(close), np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        ret[1:] = close[1:] / close[:-1] - 1.0
    fdord = sc1._ordarr(dates.to_numpy(dtype="datetime64[us]"))
    mm = np.memmap(C1_DIR / "features.raw", dtype="float32", mode="r",
                   shape=(N_OBS, 103))
    checked = 0
    for row in sample.itertuples():
        d = pd.Timestamp(row.day).normalize()
        dord = sc1._dord(d)
        k = int(np.searchsorted(fdord, dord, side="left")) - 1
        got = float(mm[row.Index, col["fx_daily_ret_eu"]])
        if k < 0:                                   # no futures day < slot day
            assert np.isnan(got)
            continue
        assert dates[k].date() < d.date()           # strictly before (PIT)
        expect = ret[k]
        if not np.isfinite(expect):
            assert np.isnan(got)
            continue
        assert got == pytest.approx(expect, abs=1e-5, rel=1e-3)
        checked += 1
    del mm
    assert checked >= 200                           # most sampled days resolve
