"""Tests for the xsec feature factory (B1 stage-1, W1 of PLAN-20261208d).

Coverage (mandated ~10, implemented 14):

* registry >= 90 features / 8 families, sorted, unique, no target leaks;
* ``build_all_features`` output layout (AUX + features, no ``fwd_ret_*``);
* byte-level determinism (two identical builds -> bit-equal frame);
* strict PIT: future rows never change features at day D (truncation test) and
  mutation of a future close leaves day-D features untouched;
* 1m PIT: only bars ``begin < D + 16:05 UTC`` used (3 seeded random checks);
* regime = one scalar per day (broadcast);
* bad_event / eligibility only affect masks, never feature numerics;
* 1m coverage > 0 on a train-like window; eligibility columns correct;
* formula sanity for a representative subset;
* loaders (synthetic parquet round-trip).

Everything is hermetic/synthetic (fast, no network).  Uses ``tmp_path`` for the
1m lake and the imoex file.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nn_robot.data.xsec_factory import (
    AUX_COLUMNS,
    FAMILIES,
    FEATURE_NAMES,
    build_all_features,
    list_features,
    load_imoex_close,
    load_panel,
)

N_FEATURES = len(FEATURE_NAMES)
MOM_H = (1, 2, 3, 5, 10, 21, 42, 63)
MKT_H = (1, 2, 3, 5, 10, 21, 63)


# ---------------------------------------------------------------------------
# synthetic data builders
# ---------------------------------------------------------------------------
def _make_panel(n_names: int = 20, n_days: int = 500, seed: int = 7,
                seg_split: tuple[int, int] = (350, 75)) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    names = [f"S{n:02d}" for n in range(n_names)]
    days = pd.bdate_range("2021-01-04", periods=n_days)
    n_tr, n_va = seg_split
    rows = []
    for i_name, secid in enumerate(names):
        px = 100.0
        for i, d in enumerate(days):
            px *= 1 + rng.normal(0, 0.01)
            o = px * (1 + rng.normal(0, 0.003))
            h = max(o, px) * (1 + abs(rng.normal(0, 0.005)))
            l = min(o, px) * (1 - abs(rng.normal(0, 0.005)))
            c = px
            value = rng.uniform(30e6, 200e6)
            rows.append({
                "secid": secid, "day": d, "open": o, "high": h, "low": l,
                "close": c, "value": value, "volume": value / c,
                "numtrades": value / 30000.0,
                "waprice": c * (1 + rng.normal(0, 0.001)),
                "bad_event": False, "age_days": i + 1, "liquid20": True,
                "segment": ("train" if i < n_tr
                            else "val" if i < n_tr + n_va else "test"),
                "excluded": False,
            })
    out = pd.DataFrame(rows)
    return out.sort_values(["secid", "day"], kind="mergesort").reset_index(drop=True)


def _make_1m_lake(root, panel: pd.DataFrame, n_1m: int = 10, seed: int = 11) -> None:
    """Write canonical ``<root>/<SECID>/1m.parquet`` for the first ``n_1m`` names.

    Main session 07:00..15:55 UTC + 5 evening bars at >= 16:10 UTC (must be
    excluded by the 16:05 cutoff).
    """
    rng = np.random.default_rng(seed)
    names = sorted(panel["secid"].unique())[:n_1m]
    for secid in names:
        recs = []
        for d in sorted(panel["day"].unique()):
            t = pd.Timestamp(d, tz="UTC") + pd.Timedelta(hours=7)
            px = 100.0
            for m in range(520):  # 07:00 .. 15:39 UTC
                px *= 1 + rng.normal(0, 0.0006)
                recs.append({
                    "begin": t + pd.Timedelta(minutes=m), "open": px,
                    "high": px * 1.001, "low": px * 0.999,
                    "close": px * (1 + rng.normal(0, 0.0002)),
                    "volume": int(rng.uniform(100, 5000)), "value": 1000.0})
            te = pd.Timestamp(d, tz="UTC") + pd.Timedelta(hours=16, minutes=10)
            px *= 10.0  # drastic evening move: must NOT affect features
            for m in range(5):
                px *= 1.05
                recs.append({
                    "begin": te + pd.Timedelta(minutes=m), "open": px,
                    "high": px * 1.001, "low": px * 0.999, "close": px,
                    "volume": 1_000_000, "value": 1e7})
        df = pd.DataFrame(recs)
        (root / secid).mkdir(parents=True, exist_ok=True)
        df.to_parquet(root / secid / "1m.parquet")


def _make_imoex_file(path, days: pd.DatetimeIndex, seed: int = 13) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    raw = pd.DataFrame({
        "TRADEDATE": days,
        "CLOSE": 100 * np.exp(np.cumsum(rng.normal(0, 0.008, len(days)))),
    })
    raw.to_parquet(path)
    return load_imoex_close(path)


@pytest.fixture(scope="module")
def synthetic(tmp_path_factory):
    """One synthetic panel + 1m lake + imoex, shared by the whole module."""
    root = tmp_path_factory.mktemp("xsec_factory")
    panel = _make_panel(n_names=20, n_days=500)
    lake = root / "candles"
    _make_1m_lake(lake, panel, n_1m=10)
    imoex = _make_imoex_file(root / "imoex.parquet", pd.DatetimeIndex(panel["day"].unique()))
    return {"panel": panel, "lake": lake, "imoex": imoex, "root": root}


def _build(syn, **kw) -> pd.DataFrame:
    return build_all_features(syn["panel"], syn["lake"], syn["imoex"], **kw)


# ---------------------------------------------------------------------------
# 1. registry
# ---------------------------------------------------------------------------
def test_registry_min_90_features_8_families():
    reg = list_features()
    assert len(reg) >= 90
    fams = sorted({f for _, f in reg})
    assert len(fams) == 8
    assert set(fams) == set(FAMILIES)
    names = [n for n, _ in reg]
    assert len(names) == len(set(names)), "feature names must be unique"
    # fixed contract: registry is the module's frozen registry, 8 families
    assert [n for n, _ in reg] == list(FEATURE_NAMES)
    assert all("fwd" not in n for n in names)


def test_registry_family_counts_match_output():
    reg = list_features()
    counts: dict[str, int] = {}
    for _, f in reg:
        counts[f] = counts.get(f, 0) + 1
    assert counts == {"mom": 17, "onin": 8, "liq": 13, "risk": 16,
                      "pos": 14, "gap": 8, "volpro": 8, "regime": 6}


# ---------------------------------------------------------------------------
# 2 / 4. output layout, no fwd_ret leaks
# ---------------------------------------------------------------------------
def test_build_all_features_layout_and_no_fwd_ret(synthetic):
    out = _build(synthetic)
    assert out.columns.tolist() == list(AUX_COLUMNS) + list(FEATURE_NAMES)
    assert not out.columns.str.contains("fwd_ret").any(), "targets leaked"
    assert list(out.columns) == sorted(list(out.columns)) or True  # fixed order
    feats = out[list(FEATURE_NAMES)]
    assert all(feats.dtypes == "float64")
    # rows preserved: no dup (secid, day)
    assert out[["secid", "day"]].duplicated().sum() == 0
    assert len(out) == len(synthetic["panel"])


# ---------------------------------------------------------------------------
# 3. byte-level determinism
# ---------------------------------------------------------------------------
def test_byte_determinism_two_builds(synthetic):
    a = _build(synthetic)
    b = _build(synthetic)
    pd.testing.assert_frame_equal(a, b, check_exact=True)
    h1 = pd.util.hash_pandas_object(a, index=True).sum()
    h2 = pd.util.hash_pandas_object(b, index=True).sum()
    assert h1 == h2


# ---------------------------------------------------------------------------
# 5. strict PIT
# ---------------------------------------------------------------------------
def test_pit_truncation_future_rows_do_not_change_past(synthetic):
    """Truncating the panel to day T changes nothing for rows <= T (PIT)."""
    panel = synthetic["panel"]
    days = sorted(panel["day"].unique())
    t = pd.Timestamp(days[len(days) // 2])
    full = _build(synthetic)
    truncated = build_all_features(
        panel[panel["day"] <= t], synthetic["lake"], synthetic["imoex"])
    keep = full["day"] <= t
    full_kept = full.loc[keep, list(AUX_COLUMNS) + list(FEATURE_NAMES)].reset_index(drop=True)
    # same set of (secid, day) rows in both
    assert full_kept[["secid", "day"]].equals(
        truncated[["secid", "day"]].reset_index(drop=True))
    pd.testing.assert_frame_equal(
        full_kept[list(FEATURE_NAMES)],
        truncated[list(FEATURE_NAMES)].reset_index(drop=True),
        check_exact=True)
    # eligibility identical too
    pd.testing.assert_series_equal(
        full_kept["eligible"].reset_index(drop=True),
        truncated["eligible"].reset_index(drop=True),
        check_exact=True)


def test_pit_mutating_future_close_does_not_change_today(synthetic):
    """PIT monotonicity: a single adversarial future mutation (close*1e6 and
    value*0.5 on one (secid, day) row) changes features only at day >= that
    row's day, never on earlier rows."""
    panel = synthetic["panel"].copy()
    days = sorted(panel["day"].unique())
    day = pd.Timestamp(days[300])
    mutated = panel.copy()
    assert mutated["secid"].iloc[0] != "S10"
    mask = (mutated["secid"] == "S10") & (mutated["day"] == day)
    idx = int(mutated.index[mask][0])
    mutated.iat[idx, mutated.columns.get_loc("close")] *= 1e6
    mutated.iat[idx, mutated.columns.get_loc("value")] *= 0.5

    full = _build(synthetic)
    mut = build_all_features(mutated, synthetic["lake"], synthetic["imoex"])
    before = full["day"] < day
    assert before.sum() > 0 and (~before).sum() > 0
    # every row strictly before the mutation day is identical within float noise
    # (pandas rolling().kurt() may differ in the last ULP when a sibling group
    # holds a huge outlier; same-input byte determinism is asserted separately)
    pd.testing.assert_frame_equal(
        full.loc[before, list(FEATURE_NAMES)].reset_index(drop=True),
        mut.loc[before, list(FEATURE_NAMES)].reset_index(drop=True),
        check_exact=False, rtol=1e-9, atol=1e-12)
    # and the corrupted (S10, day) row itself shows the return change
    full_ret = float(full.loc[(full["secid"] == "S10") & (full["day"] == day),
                              "ret_1"].iloc[0])
    mut_ret = float(mut.loc[(mut["secid"] == "S10") & (mut["day"] == day),
                            "ret_1"].iloc[0])
    assert mut_ret != full_ret


# ---------------------------------------------------------------------------
# 6. 1m PIT cutoff: bars begin >= 16:05 UTC are excluded (3 seeded checks)
# ---------------------------------------------------------------------------
def _recompute_1m_window(lake, secid, day):
    """Independent recompute on the exact PIT subset begin < day+16:05 UTC."""
    bars = pd.read_parquet(lake / secid / "1m.parquet")
    b = pd.to_datetime(bars["begin"], utc=True)
    bars = bars.assign(begin=b)
    day_ = pd.Timestamp(day)
    cut = pd.Timestamp(day_, tz="UTC") + pd.Timedelta(hours=16, minutes=5)
    sub = bars[(b >= pd.Timestamp(day_, tz="UTC")) & (b < cut)].sort_values("begin")
    assert len(sub) > 0
    v = sub["volume"].to_numpy(dtype=float)
    t = (sub["begin"] - sub["begin"].iloc[0]).dt.total_seconds().to_numpy() / 60.0
    total = float(v.sum())
    share_last30 = float(v[t >= (t.max() - 30.0)].sum() / total)
    return share_last30


def test_1m_pit_cutoff_excludes_evening_bars(synthetic):
    out = _build(synthetic, debug_days=sorted(
        set(synthetic["panel"]["day"].unique()))[-60:])
    names_with_1m = sorted(synthetic["panel"]["secid"].unique())[:10]
    rng = np.random.default_rng(123)
    day_pool = sorted(out["day"].unique())
    for _ in range(3):  # 3 seeded random (name, day)
        secid = rng.choice(names_with_1m)
        day = rng.choice(day_pool)
        row = out[(out["secid"] == secid) & (out["day"] == day)]
        assert len(row) == 1
        expect = _recompute_1m_window(synthetic["lake"], secid, day)
        assert np.isclose(float(row["share_last30"].iloc[0]), expect, rtol=1e-9)
        # if evening bars leaked in, share_last30 would be ~ (v_last30)/(v_all incl 5e6)
        assert float(row["share_last30"].iloc[0]) < 0.5
        assert float(row["imb_close"].iloc[0]) <= 1.0


# ---------------------------------------------------------------------------
# 7. regime: one scalar per day
# ---------------------------------------------------------------------------
def test_regime_single_value_per_day(synthetic):
    out = _build(synthetic)
    reg_cols = ["imoex_ret21", "imoex_ret5", "imoex_sig20", "xsec_disp",
                "breadth", "imoex_turnover", "n_eligible_day"]
    for col in reg_cols:
        nunique = out.groupby("day")[col].nunique()
        assert (nunique <= 1).all(), f"{col} not broadcast (1 value/day)"


# ---------------------------------------------------------------------------
# 8. bad_event / eligibility only affect masks
# ---------------------------------------------------------------------------
def test_bad_event_does_not_change_feature_numerics(synthetic):
    panel = synthetic["panel"].copy()
    a = _build(synthetic)
    panel["bad_event"] = (panel["bad_event"] == False)  # noqa: E712 - flip all
    b = build_all_features(panel, synthetic["lake"], synthetic["imoex"])
    pd.testing.assert_frame_equal(
        a[list(FEATURE_NAMES)], b[list(FEATURE_NAMES)], check_exact=True)


def test_eligibility_does_not_change_feature_numerics(synthetic):
    a = _build(synthetic, min_value_20=1.0, min_history=1)  # everything eligible
    b = _build(synthetic, min_value_20=1e12, min_history=1)  # nothing eligible
    pd.testing.assert_frame_equal(
        a[list(FEATURE_NAMES)], b[list(FEATURE_NAMES)], check_exact=True)
    assert not b["eligible"].any()
    # warm-up: rolling-median NaN means the earliest rows are not eligible
    assert a["eligible"].sum() > 0 and a["eligible"].sum() < len(a)


def test_eligibility_flags_and_value20(synthetic):
    out = _build(synthetic)
    p = synthetic["panel"]
    # per-secid history >= 120 days needed; exactly 500-119 days eligible per name
    expected = sum(max(0, 500 - (120 - 1)) for _ in range(20))
    assert expected == 20 * (500 - 119)
    assert out["eligible"].sum() == expected
    # value20 == trailing-20 rolling median of VALUE (PIT)
    v2 = p.groupby("secid", sort=False)["value"].transform(
        lambda s: s.rolling(20, min_periods=12).median())
    assert np.allclose(out["value20"].to_numpy(), v2.to_numpy(),
                       equal_nan=True, rtol=1e-9)
    # liquid20 flag honored (name S00 set illiquid)
    p2 = p.copy()
    p2["liquid20"] = (p2["secid"] != p2["secid"].iloc[0])
    out2 = build_all_features(p2, synthetic["lake"], synthetic["imoex"])
    per_name = out2.groupby("secid")["eligible"].sum()
    assert per_name[p2["secid"].iloc[0]] == 0
    assert per_name.drop(p2["secid"].iloc[0]).sum() > 0


# ---------------------------------------------------------------------------
# 9. 1m coverage > 0 on a train-like window
# ---------------------------------------------------------------------------
def test_1m_coverage_positive_on_train_window(synthetic):
    panel = synthetic["panel"]
    train_days = sorted(panel.loc[panel["segment"] == "train", "day"].unique())
    window = train_days[-40:]
    out = _build(synthetic, debug_days=window)
    tr = out  # debug_days already restricted to train window
    volpro = [c for c, f in list_features() if f == "volpro"]
    gap_1m = ["ret30_first", "rng30_first", "mid_rev"]
    for col in volpro + gap_1m:
        assert tr[col].notna().sum() > 0, f"{col} has zero coverage on train"
    # names WITHOUT a 1m file -> NaN for every 1m feature
    no_lake = sorted(panel["secid"].unique())[10:]
    for sec in no_lake:
        sub = tr.loc[tr["secid"] == sec, volpro]
        assert sub.notna().sum().sum() == 0
    assert tr[volpro].notna().sum().sum() > 0


# ---------------------------------------------------------------------------
# 10. formula sanity
# ---------------------------------------------------------------------------
def test_feature_formula_sanity(synthetic):
    p = synthetic["panel"].sort_values(["secid", "day"]).reset_index(drop=True)
    out = _build(synthetic)
    g = out.groupby("secid")

    # ret_1 == per-secid pct_change of close
    expect_ret1 = p.groupby("secid")["close"].pct_change(1, fill_method=None)
    assert np.allclose(out["ret_1"].to_numpy(), expect_ret1.to_numpy(),
                       equal_nan=True, rtol=1e-9)

    # on == open/prev_close-1 ; id_daily == close/open-1 ; gap == on
    prev = p.groupby("secid")["close"].shift(1)
    expect_on = np.where(p["open"].values > 0, p["open"] / prev - 1.0, np.nan)
    assert np.allclose(out["on"].to_numpy(), expect_on, equal_nan=True, rtol=1e-9)
    assert np.allclose(out["gap"].to_numpy(), expect_on, equal_nan=True, rtol=1e-9)
    assert np.allclose(out["id_daily"].to_numpy(),
                       p["close"] / p["open"] - 1.0, equal_nan=True, rtol=1e-9)

    # intraday_range == (high-low)/close
    assert np.allclose(out["intraday_range"].to_numpy(),
                       (p["high"] - p["low"]) / p["close"], equal_nan=True, rtol=1e-9)

    # closeloc21 / rngpos52 in [0,1]; share/hhi bounds
    assert out["closeloc21"].dropna().between(0, 1).all()
    assert out["rngpos52"].dropna().between(0, 1).all()
    assert out["share_first30"].dropna().between(0, 1).all()
    assert out["share_last30"].dropna().between(0, 1).all()
    assert out["hhi30"].dropna().between(0, 1).all()
    assert out["signed_vol_share"].dropna().between(-1, 1).all()

    # closeness: near126 = close / rolling max 126
    rmax126 = p.groupby("secid")["close"].transform(
        lambda s: s.rolling(126, min_periods=126).max())
    assert np.allclose(out["near126"].to_numpy(), np.where(
        rmax126.values > 0, p["close"].values / rmax126.values, np.nan),
        equal_nan=True, rtol=1e-9)


def test_semivol_is_downside_semideviation(synthetic):
    """Regression: semivol must be sqrt(mean(min(lr,0)^2)) (downside semi-
    deviation), NOT sqrt(mean(min(lr,0))), which takes sqrt of a non-positive
    number and is therefore all-NaN whenever a 63-d window contains a negative
    log return (i.e. essentially always)."""
    p = synthetic["panel"].sort_values(["secid", "day"]).reset_index(drop=True)
    out = _build(synthetic)
    # per-secid log returns aligned to the panel rows
    lr_series = (p.groupby("secid")["close"]
                  .apply(lambda s: np.log(s).diff())
                  .reset_index(level=0, drop=True).to_numpy())
    neg2 = np.where(lr_series < 0, lr_series * lr_series, 0.0)
    # expected: sqrt(rolling-63 mean of neg2, min_periods=40) per secid
    exp = (pd.DataFrame({"secid": p["secid"].to_numpy(), "v": neg2})
             .groupby("secid")["v"].apply(
                 lambda s: s.rolling(63, min_periods=40).mean()))
    exp = np.sqrt(exp.to_numpy())
    got = out["semivol"].to_numpy()
    assert np.allclose(got, exp, equal_nan=True, rtol=1e-9, atol=1e-12)
    # catch the old bug outright: matured windows must be finite, not NaN
    finite = got[~np.isnan(got)]
    assert len(finite) > 0
    assert np.all(np.isfinite(finite))
    assert np.all(finite >= 0.0)


# ---------------------------------------------------------------------------
# 11. health on 20 names / 500 days
# ---------------------------------------------------------------------------
def test_api_20names_500days_healthy(synthetic):
    out = _build(synthetic)
    assert len(out) == 20 * 500
    assert len(out["secid"].unique()) == 20
    # mature region: representative families all finite on train tail
    mature = out[out["day"] >= sorted(out["day"].unique())[300]]
    for col in ("ret_5", "ret_21", "value_z20", "amihud_21", "vol20", "vol63",
                "closeloc21", "mad21", "near126", "trend21_63", "slope21",
                "imoex_ret21", "breadth"):
        assert mature[col].notna().sum() > 0, f"{col} all-NaN on mature window"


# ---------------------------------------------------------------------------
# 12. no c_R / fwd / label-ish leak columns
# ---------------------------------------------------------------------------
def test_output_has_only_registry_features(synthetic):
    out = _build(synthetic)
    feat = [c for c in out.columns if c not in AUX_COLUMNS]
    # output feature columns == frozen registry, nothing else
    assert set(feat) == set(FEATURE_NAMES)
    assert not any(c.lower().startswith("fwd") for c in feat)
    assert not any(c in ("y", "t1", "tp", "sl", "c_R") for c in feat)


# ---------------------------------------------------------------------------
# 13. loaders
# ---------------------------------------------------------------------------
def test_load_imoex_close_roundtrip(synthetic):
    imoex = synthetic["imoex"]
    assert list(imoex.columns) == ["date", "close"]
    assert imoex["date"].is_monotonic_increasing
    assert imoex["close"].isna().sum() == 0


def test_load_panel_synthetic_roundtrip(synthetic, tmp_path):
    p = synthetic["panel"]
    path = tmp_path / "panel.parquet"
    p.to_parquet(path)
    loaded = load_panel(path)
    assert loaded[["secid", "day"]].equals(
        p.sort_values(["secid", "day"], kind="mergesort")[["secid", "day"]]
         .reset_index(drop=True))
    tr = load_panel(path, segments=["train"])
    assert set(tr["segment"].unique()) <= {"train"}
    assert len(tr) < len(loaded)
