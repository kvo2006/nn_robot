"""D2 features tests — PLAN-20261219s pre-reg T-20261219-63.

Covers the frozen :func:`nn_robot.data.hg_d2_features.build_feature_frame`
contract: exact :data:`FEATURE_NAMES`, the frame shape (sorted MultiIndex
``(secid, day, hour)``, float dtype, one row per valid hourly bar),
determinism, PIT (1m per-hour input cutoff, IMOEX shift-1, own-bar
backward-only rollings), per-slot percentile ranks in [0, 1], dividend/
expiration windows in trading days, time-of-day features, vwap/geometry
consistency, 1m microstructure units, and (data-gated) the 153u sector/
options coverage fractions.

Tier 1 poly-synthetic fixtures (always run), one Tier 2 153u coverage test
skipped without the G0 hourly cache.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nn_robot.data.hg_d0_stats import (
    HOUR_LABELS,
    SECTOR_GROUPS,
    SECTOR_MAP_40,
)
from nn_robot.data.hg_d2_features import FEATURE_NAMES, build_feature_frame
from nn_robot.data.options_implied import SHARE_TO_ASSETCODE
from nn_robot.signal.hg_hourly_judge import build_hourly_panels

ROOT = Path(__file__).resolve().parents[1]
CACHE300 = ROOT / ".tmp/hg_hourly_300.parquet"
HAVE_300 = CACHE300.is_file()
needs_300 = pytest.mark.skipif(not HAVE_300, reason="153u hourly cache absent")

MSK_H10_UTC = "07:00:00"          # MSK hour 10 == UTC 07:00 (MSK = UTC+3)
MSK_H11_UTC = "08:00:00"

# SBER 1m bars on 2023-02-01: two buckets with >= 2 in-hour log-returns
SMALL_1M_BARS = [
    (f"2023-02-01 {MSK_H10_UTC}", 100.0, 10),   # hour 10 (UTC 07)
    ("2023-02-01 07:20:00", 101.0, 20),
    ("2023-02-01 07:40:00", 103.0, 30),
    (f"2023-02-01 {MSK_H11_UTC}", 104.0, 5),    # hour 11 (UTC 08)
    ("2023-02-01 08:30:00", 105.0, 5),
    ("2023-02-01 08:50:00", 106.0, 5),
]


# ---------------------------------------------------------------------------
# synthetic fixtures (deterministic; the module under test has no RNG)
# ---------------------------------------------------------------------------


def _syn_hourly(n_days: int = 26, secids=("SBER", "VTBR", "GAZP", "XYZ1"),
                hours=(10, 11), start="2023-02-01") -> pd.DataFrame:
    dates = pd.bdate_range(start, periods=n_days)
    base = {"SBER": 100.0, "VTBR": 110.0, "GAZP": 120.0, "XYZ1": 50.0,
            }   # distinct starts -> distinct ret_1h cross-sections
    rows = []
    for sid in secids:
        px = base.get(sid, 100.0)
        for dnum, d in enumerate(dates):
            for h in hours:
                px += 1.0                      # close grows by 1 per own bar
                close = px
                op = px - 0.5
                hi = px + 0.25
                lo = px - 0.75                 # range = 1.0 for every bar
                vol = 1000 + dnum * 10 + h * 100
                value = close * vol + 5000.0   # vwap deviation != 0
                rows.append((sid, d, h, op, hi, lo, close, value, vol, 2.26))
    return pd.DataFrame(
        rows,
        columns=["secid", "day", "hour", "open", "high", "low", "close",
                 "value", "volume", "h_bp"],
    )


def _write_1m(root: Path, secid: str, bars: list[tuple]) -> None:
    """bars: (UTC begin str, close, volume). MSK hour == UTC begin + 3h."""
    if not bars:
        df = pd.DataFrame(columns=["begin", "close", "volume"])
    else:
        df = pd.DataFrame(bars, columns=["begin", "close", "volume"])
        df["begin"] = pd.to_datetime(df["begin"], utc=True)
    p = root / secid
    p.mkdir(parents=True, exist_ok=True)
    df.to_parquet(p / "1m.parquet", index=False)


def _build(root: Path, hourly: pd.DataFrame, imx=None, div=None) -> pd.DataFrame:
    panel = build_hourly_panels(hourly)
    return build_feature_frame(hourly, panel, root, imx, div)


def _small_1m_fixture(root: Path):
    """1m file for SBER only; other names get empty files (all-NaN 1m cols)."""
    _write_1m(root, "SBER", SMALL_1M_BARS)
    for sid in ("VTBR", "GAZP", "XYZ1"):
        _write_1m(root, sid, [])


# ---------------------------------------------------------------------------
# 1. frozen contract
# ---------------------------------------------------------------------------


def test_feature_names_frozen():
    assert len(FEATURE_NAMES) == 37
    assert len(set(FEATURE_NAMES)) == 37
    assert FEATURE_NAMES == [
        "rv_1m", "skew_1m", "kurt_1m", "jump_max_1m", "jump_n_3sig",
        "vwap_dev", "active_min_density", "range_pos", "hour_dir",
        "ret_intraday", "log_value",
        "ret_1h", "ret_overnight", "vol_z", "val_z", "hour_int",
        "hour_MORN", "hour_OPEN", "hour_MID", "hour_PM", "hour_CLOSE",
        "hour_EVE",
        "imx_ret20_pit", "imx_ret20_q", "ret_xs_mkt", "ret_xs_sector",
        "rank_ret_1h", "rank_vwap_dev", "rank_vol_z",
        "days_to_div", "div_pre_window", "div_ex_day",
        "days_to_exp", "exp_window",
        "sector_id", "sector_cov", "opts_cov",
    ]


# ---------------------------------------------------------------------------
# 2. contract shape / dtype / sorted index
# ---------------------------------------------------------------------------


def test_contract_shape_and_dtypes(tmp_path):
    hourly = _syn_hourly()
    root = tmp_path / "candles"
    feats = _build(root, hourly, imx=pd.DataFrame(
        {"TRADEDATE": pd.bdate_range("2022-12-01", "2023-03-15"),
         "CLOSE": 1000.0}), div=None)
    assert feats.shape == (len(hourly), len(FEATURE_NAMES))
    assert list(feats.columns) == FEATURE_NAMES
    assert feats.index.names == ["secid", "day", "hour"]
    assert feats.index.nlevels == 3
    assert feats.index.is_monotonic_increasing
    assert (feats.dtypes == np.float64).all()
    # one known cell: SBER close grows by 1 -> ret_1h = 1/prev_close
    sl = feats.loc["SBER"]
    own = hourly[hourly["secid"] == "SBER"].sort_values(["day", "hour"])
    prevs = own["close"].shift(1)
    got = sl["ret_1h"].to_numpy()
    exp = own["close"].to_numpy() / prevs.to_numpy() - 1.0
    np.testing.assert_allclose(got[1:], exp[1:], atol=1e-12)   # first own bar NaN
    assert np.isnan(got[0])
    # coverage markers
    assert set(feats["opts_cov"].unique()) <= {0.0, 1.0}
    assert feats.loc["SBER", "sector_id"].iloc[0] == SECTOR_GROUPS.index(
        SECTOR_MAP_40["SBER"]) + 1
    assert feats.loc["XYZ1", "sector_id"].iloc[0] == 0.0
    assert feats.loc["XYZ1", "sector_cov"].iloc[0] == 0.0
    assert feats.loc["SBER", "opts_cov"].iloc[0] == 1.0


# ---------------------------------------------------------------------------
# 3. determinism
# ---------------------------------------------------------------------------


def test_determinism(tmp_path):
    hourly = _syn_hourly(n_days=10)
    root = tmp_path / "candles"
    _small_1m_fixture(root)
    imx = pd.DataFrame({"TRADEDATE": pd.bdate_range("2022-12-01", "2023-03-15"),
                        "CLOSE": 1000.0})
    f1 = _build(root, hourly, imx=imx)
    f2 = _build(root, hourly, imx=imx)
    pd.testing.assert_frame_equal(f1, f2, check_dtype=True)


# ---------------------------------------------------------------------------
# 4. 1m PIT: a 1m bar in slot s+1 must not change slot s (per-hour cutoff)
# ---------------------------------------------------------------------------


def test_1m_pit_hour_cutoff(tmp_path):
    hourly = _syn_hourly(n_days=3)
    root = tmp_path / "candles"
    _small_1m_fixture(root)
    f1 = _build(root, hourly, imx=None, div=None)
    # add an extreme 1m bar in MSK hour 11 (slot s+1) and rebuild
    _write_1m(root, "SBER", SMALL_1M_BARS + [("2023-02-01 08:55:00", 10_000.0, 1)])
    f2 = _build(root, hourly, imx=None, div=None)
    key10 = ("SBER", pd.Timestamp("2023-02-01"), 10)
    pd.testing.assert_frame_equal(
        f2.loc[[key10], :], f1.loc[[key10], :])          # hour-10 slot unchanged
    # for every other name (no 1m data) the 1m columns stay all-NaN
    for sid in ("VTBR", "GAZP", "XYZ1"):
        cols = ["rv_1m", "skew_1m", "kurt_1m", "jump_max_1m", "jump_n_3sig",
                "active_min_density"]
        assert f1.loc[sid, cols].isna().all().all()
    # the shock bar DID change its own slot-11 micro row
    key11 = ("SBER", pd.Timestamp("2023-02-01"), 11)
    assert f2.loc[key11, "rv_1m"] != f1.loc[key11, "rv_1m"]


# ---------------------------------------------------------------------------
# 5. IMOEX shift-1 PIT (jump on day d never visible on day d)
# ---------------------------------------------------------------------------


def test_imx_shift1_pit(tmp_path):
    hourly = _syn_hourly(n_days=4, secids=("SBER", "XYZ1"), start="2023-01-02")
    days = list(pd.bdate_range("2022-12-01", "2023-01-05"))
    cls = np.full(len(days), 1000.0)
    jump = pd.Timestamp("2023-01-04")
    cls[days.index(jump)] = 1100.0               # +10% jump on 2023-01-04
    imx = pd.DataFrame({"TRADEDATE": days, "CLOSE": cls})
    root = tmp_path / "candles"

    def _day_imx(f: pd.DataFrame, day: str) -> float:
        m = f.index.get_level_values("day") == pd.Timestamp(day)
        return float(f.loc[m, "imx_ret20_pit"].iloc[0])

    f = _build(root, hourly, imx=imx, div=None)
    # shift(1): the 2023-01-04 close is not known at the 2023-01-04 close
    assert _day_imx(f, "2023-01-04") == pytest.approx(0.0, abs=1e-9)
    assert _day_imx(f, "2023-01-05") == pytest.approx(0.1, abs=1e-9)
    # quartile is a 1..4 label on the pit values (no test leakage)
    q = f["imx_ret20_q"].dropna()
    assert ((q >= 1.0) & (q <= 4.0) & (q == np.floor(q))).all()
    # path input == DataFrame input (tolerant dual handling)
    pth = tmp_path / "imx.parquet"
    imx.to_parquet(pth, index=False)
    f_path = _build(root, hourly, imx=pth, div=None)
    pd.testing.assert_series_equal(f["imx_ret20_pit"], f_path["imx_ret20_pit"])


# ---------------------------------------------------------------------------
# 6. own-bar rollings are backward-only
# ---------------------------------------------------------------------------


def test_own_bar_backward_only(tmp_path):
    hourly = _syn_hourly(n_days=6)
    root = tmp_path / "candles"
    f1 = _build(root, hourly, imx=None, div=None)
    h2 = hourly.sort_values(["secid", "day", "hour"]).reset_index(drop=True)
    last = h2.iloc[-1]                             # last own bar of the panel
    for c in ("close", "value", "volume"):
        h2.loc[h2.index[-1], c] *= 2.0
    f2 = _build(root, h2, imx=None, div=None)
    chg_slot = (last["day"], last["hour"])
    for sid in f1.index.get_level_values("secid").unique():
        for d in f1.index.get_level_values("day").unique():
            for h in f1.index.get_level_values("hour").unique():
                if (d, h) == chg_slot:          # same slot -> same-slot ranks move
                    continue
                for c in FEATURE_NAMES:
                    a = f1.loc[(sid, d, h), c]
                    b = f2.loc[(sid, d, h), c]
                    assert a == b or (np.isnan(a) and np.isnan(b)), \
                        f"leak at {(sid, d, h)} col {c}"
    # and the changed own bar itself reacted
    assert f2.loc[(last["secid"], last["day"], last["hour"]), "vol_z"] != \
        f1.loc[(last["secid"], last["day"], last["hour"]), "vol_z"]


# ---------------------------------------------------------------------------
# 7. per-slot percentile ranks in [0, 1]
# ---------------------------------------------------------------------------


def test_per_slot_rank_bounds(tmp_path):
    hourly = _syn_hourly(n_days=26)                 # 52 own bars >= VOLZ_MINP
    root = tmp_path / "candles"
    f = _build(root, hourly, imx=None, div=None)
    for col in ("rank_ret_1h", "rank_vwap_dev", "rank_vol_z"):
        v = f[col].to_numpy()
        fin = v[np.isfinite(v)]
        assert (fin >= 0.0).all() and (fin <= 1.0).all()
        assert fin.size > 0
    # on a mid slot, hour 10, all 4 names are finite with ranks k/(4-1)
    slots = f.loc[(slice(None), "2023-02-16", 10), "rank_ret_1h"].dropna()
    assert len(slots) == 4
    np.testing.assert_allclose(np.sort(slots.to_numpy()),
                               [0.0, 1 / 3, 2 / 3, 1.0])
    # rank NaN exactly where the underlying feature is NaN
    assert (f["rank_ret_1h"].isna() == f["ret_1h"].isna()).all()


# ---------------------------------------------------------------------------
# 8. dividend / expiration windows (trading days)
# ---------------------------------------------------------------------------


def test_div_exp_windows(tmp_path):
    dates = list(pd.bdate_range("2023-02-06", "2023-02-24"))  # 15 trading days
    assert len(dates) == 15
    hourly = _syn_hourly(n_days=15, secids=("SBER", "XYZ1"), hours=(10,),
                         start="2023-02-06")
    div = pd.DataFrame({"secid": ["SBER"],
                        "last_buy_date": [pd.Timestamp("2023-02-14")]})
    # ex = 2023-02-15 (rank 7 of the 15-day calendar); 3rd Thu of Feb 2023 =
    # 2023-02-16 (rank 8) -> days_to_exp = 8 - rank
    root = tmp_path / "candles"
    f = _build(root, hourly, imx=None, div=div)

    def day_vec(name: str, col: str) -> np.ndarray:
        return np.array([f.loc[(name, d, 10), col] for d in dates])

    for name in ("SBER", "XYZ1"):
        assert len(day_vec(name, "days_to_div")) == len(dates)
    # days_to_div >= 0 until the ex day, NaN after (no further scheduled div)
    np.testing.assert_allclose(day_vec("SBER", "days_to_div"),
                               [7., 6., 5., 4., 3., 2., 1., 0., np.nan,
                                np.nan, np.nan, np.nan, np.nan, np.nan, np.nan],
                               equal_nan=True)
    np.testing.assert_allclose(
        day_vec("SBER", "div_pre_window"),
        [0., 0., 1., 1., 1., 1., 1., 0., 0., 0., 0., 0., 0., 0., 0.])
    np.testing.assert_allclose(
        day_vec("SBER", "div_ex_day"),
        [0., 0., 0., 0., 0., 0., 0., 1., 0., 0., 0., 0., 0., 0., 0.])
    # no dividend -> NaN distance, zero flags (None last_buy -> no ex)
    assert np.isnan(day_vec("XYZ1", "days_to_div")).all()
    assert (day_vec("XYZ1", "div_pre_window") == 0.0).all()
    assert (day_vec("XYZ1", "div_ex_day") == 0.0).all()
    # expiration: Feb 2023 3rd Thursday = 2023-02-16 (rank 8)
    np.testing.assert_allclose(day_vec("SBER", "days_to_exp"),
                               np.arange(8, -7, -1))     # 8..-6
    np.testing.assert_allclose(
        day_vec("SBER", "exp_window"),
        [0., 0., 0., 0., 0., 1., 1., 1., 1., 1., 1., 1., 0., 0., 0.])


# ---------------------------------------------------------------------------
# 9. 153u sector / options coverage (data-gated)
# ---------------------------------------------------------------------------


@needs_300
def test_153u_coverage_fractions():
    h = pd.read_parquet(CACHE300, columns=["secid"])
    secids = set(h["secid"].astype(str).unique())
    assert len(secids) == 153
    cov40 = set(SECTOR_MAP_40) & secids
    cov_opts = set(SHARE_TO_ASSETCODE) & secids
    assert cov40 == set(SECTOR_MAP_40)                      # whole 40u present
    assert len(cov40) / len(secids) == pytest.approx(40 / 153, abs=1e-9)
    assert len(cov_opts) / len(secids) == pytest.approx(4 / 153, abs=1e-9)
    assert cov_opts <= {"AFLT", "GAZP", "LKOH", "SBER"}


# ---------------------------------------------------------------------------
# 10. time-of-day features + overnight
# ---------------------------------------------------------------------------


def test_time_features_and_overnight(tmp_path):
    hourly = _syn_hourly(n_days=5)
    root = tmp_path / "candles"
    f = _build(root, hourly, imx=None, div=None)
    idx = f.index
    assert (f["hour_int"].to_numpy() ==
            idx.get_level_values("hour").to_numpy(dtype=float)).all()
    lab_order = ("MORN", "OPEN", "MID", "PM", "CLOSE", "EVE")
    for row in f.itertuples():
        lab = HOUR_LABELS[str(int(row.hour_int))]
        hot = [getattr(row, f"hour_{l}") for l in lab_order]
        assert sum(hot) == pytest.approx(1.0)
        assert hot[lab_order.index(lab)] == 1.0
    # overnight only on the first own bar of each (name, day) with a prior day
    nsec, ndays = (idx.get_level_values("secid").nunique(),
                   idx.get_level_values("day").nunique())
    ov = f["ret_overnight"].dropna()
    assert len(ov) == nsec * (ndays - 1)
    own = hourly.sort_values(["secid", "day", "hour"])
    for sid in ("SBER", "XYZ1"):
        sub = own[own["secid"] == sid].reset_index(drop=True)
        prev_close = sub["close"].shift(1)
        first = pd.Index(sub["day"]).duplicated(keep="first")
        expected = sub.loc[~first, "open"].to_numpy() / \
            prev_close.loc[~first].to_numpy() - 1.0
        expected = expected[np.isfinite(expected)]      # drop day-1 (no prev)
        got = f.loc[sid, "ret_overnight"].dropna().to_numpy()
        assert len(got) == len(expected)
        np.testing.assert_allclose(got, expected, atol=1e-9)
    # non-first bars have no overnight; plus the very first own bar (no prev)
    for sid in ("SBER", "XYZ1"):
        sub = own[own["secid"] == sid]
        ndays = sub["day"].nunique()
        assert f.loc[sid, "ret_overnight"].isna().sum() == (
            len(sub) - (ndays - 1))


# ---------------------------------------------------------------------------
# 11. vwap / intraday / range geometry
# ---------------------------------------------------------------------------


def test_vwap_ret_geometry(tmp_path):
    hourly = _syn_hourly(n_days=5)
    root = tmp_path / "candles"
    feats = _build(root, hourly, imx=None, div=None)
    h = hourly.copy()
    h["day"] = pd.to_datetime(h["day"]).dt.date
    f2 = feats.reset_index()
    f2["day"] = f2["day"].dt.date
    merged = f2.merge(h, on=["secid", "day", "hour"], how="left",
                      suffixes=("", "_h"))
    assert len(merged) == len(f2)
    vw = merged["close"] / (merged["value"] / merged["volume"])
    np.testing.assert_allclose(merged["vwap_dev"], (vw - 1.0) * 1e4, atol=1e-9)
    np.testing.assert_allclose(merged["log_value"],
                               np.log1p(merged["value"]), atol=1e-9)
    np.testing.assert_allclose(
        merged["range_pos"],
        (merged["close"] - merged["low"]) / (merged["high"] - merged["low"]),
        atol=1e-9)
    np.testing.assert_allclose(
        merged["hour_dir"],
        (merged["close"] - merged["open"]) / (merged["high"] - merged["low"]),
        atol=1e-9)
    np.testing.assert_allclose(merged["ret_intraday"],
                               merged["close"] / merged["open"] - 1.0,
                               atol=1e-9)
    assert (merged["vwap_dev"].abs() > 0.1).all()     # non-trivial deviation


# ---------------------------------------------------------------------------
# 12. 1m microstructure units / NaN structure (independent reference)
# ---------------------------------------------------------------------------


def _ref_1m(bars: list[tuple]) -> dict[int, dict]:
    """Independent pandas reference for the SMALL_1M_BARS buckets."""
    df = pd.DataFrame(bars, columns=["begin", "close", "volume"])
    df["begin"] = pd.to_datetime(df["begin"], utc=True) + pd.Timedelta(hours=3)
    df["hour"] = df["begin"].dt.hour
    out: dict[int, dict] = {}
    for h, sub in df.groupby("hour"):
        dx = np.diff(np.log(sub["close"].to_numpy(float)))
        dnum = sub["begin"].dt.normalize().dt.tz_localize(None) \
            .unique().tolist()[0]
        rv = np.std(dx, ddof=1) if len(dx) >= 2 else np.nan
        out[int(h)] = {
            "rv": rv * 1e4 if np.isfinite(rv) else np.nan,
            "jump_max": np.max(np.abs(dx)) * 1e4 if len(dx) else np.nan,
            "jump_n": (int(np.sum(np.abs(dx) > 3.0 * rv))
                       if np.isfinite(rv) else np.nan),
            "n": len(dx),
            "active_min": len(sub.loc[sub["volume"] > 0, "begin"].dt.minute
                              .unique()) / 60.0,
            "dnum": pd.Timestamp(dnum).date(),
        }
    return out


def test_1m_features_values(tmp_path):
    hourly = _syn_hourly(n_days=3)
    root = tmp_path / "candles"
    _small_1m_fixture(root)
    f = _build(root, hourly, imx=None, div=None)
    key10 = ("SBER", pd.Timestamp("2023-02-01"), 10)
    key11 = ("SBER", pd.Timestamp("2023-02-01"), 11)
    ref = _ref_1m(SMALL_1M_BARS)
    r10, r11 = ref[10], ref[11]
    assert r10["n"] == 2 and r11["n"] == 2
    assert f.loc[key10, "rv_1m"] == pytest.approx(r10["rv"], abs=1e-9)
    assert f.loc[key11, "rv_1m"] == pytest.approx(r11["rv"], abs=1e-9)
    assert f.loc[key10, "jump_max_1m"] == pytest.approx(r10["jump_max"],
                                                        abs=1e-9)
    assert f.loc[key11, "jump_max_1m"] == pytest.approx(r11["jump_max"],
                                                        abs=1e-9)
    # n=2 in each bucket -> skew/kurt require n>=3 -> NaN
    assert np.isnan(f.loc[key10, "skew_1m"])
    assert np.isnan(f.loc[key10, "kurt_1m"])
    assert np.isnan(f.loc[key11, "kurt_1m"])
    # active-minute density: distinct positive-volume minutes / 60
    assert f.loc[key10, "active_min_density"] == pytest.approx(
        r10["active_min"], abs=1e-9)
    assert f.loc[key11, "active_min_density"] == pytest.approx(
        r11["active_min"], abs=1e-9)
    # jump count via the 3-sigma-of-the-same-hour rule (reference-driven)
    assert f.loc[key10, "jump_n_3sig"] == pytest.approx(r10["jump_n"])
    assert f.loc[key11, "jump_n_3sig"] == pytest.approx(r11["jump_n"])
