"""E2 event-dataset tests (PLAN-20261210h, wave E2).

Tiers:
  * fast pure-function units (first-passage outcomes, session-split exits,
    timeout r_mult path, 1m-path shape/masks, PIT feature lookups) -- no data;
  * one synthetic end-to-end: temp panel + temp 1m lake + temp dividend lake +
    temp securities snapshot, with ``compute_events`` fake, exercising the full
    ``build_event_ev_dataset`` chain (targets -> costs -> paths -> report) and
    its determinism + test-mask-audit contract.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nn_robot.data.event_ev_dataset import (  # noqa: E402
    EventEvDatasetConfig, build_event_ev_dataset,
    d_ex_targets, d_lb_paths, first_passage, panel_pit_features,
    MAIN_MSK_HOUR,
)
from nn_robot.data.event_baseline import bar_days_msk  # noqa: E402


def _epoch_day(ts) -> int:
    return int((pd.Timestamp(ts).normalize()
                - pd.Timestamp("1970-01-01")) / pd.Timedelta(days=1))


def _mk_full_day(msk_day, bars: list[tuple[int, float, float, float, float]]
                 ) -> pd.DataFrame:
    """1m bars for one MSK day.

    ``bars`` = (msk_hour, open, high, low, close); ``begin`` = UTC = msk - 3h.
    """
    rows = []
    for (h, o, hi, lo, cl) in bars:
        rows.append({
            "begin": pd.Timestamp(msk_day) + pd.Timedelta(
                hours=h - 3, minutes=1),
            "open": o, "high": hi, "low": lo, "close": cl,
        })
    df = pd.DataFrame(rows)
    df["begin"] = pd.to_datetime(df["begin"], utc=True)
    return df


def _mk_sequence_day(msk_day, closes: list[float]) -> pd.DataFrame:
    """Daily 1m bars with main session (hours 10..17) + evening (19..23)."""
    bars = []
    hours = [10, 11, 12, 14, 16, 17, 19, 21, 23]
    for i, (h, cl) in enumerate(zip(hours, closes)):
        prev = closes[i - 1] if i else closes[0]
        o = prev
        hi = max(o, cl) * 1.001
        lo = min(o, cl) * 0.999
        bars.append((h, o, hi, lo, cl))
    return _mk_full_day(msk_day, bars)


def _epoch_guard():
    return None


# ---------------------------------------------------------------------------
# first-passage
# ---------------------------------------------------------------------------

def _mk_day(bars):
    return pd.DataFrame(bars, columns=["open", "high", "low", "close"])


def test_first_passage_tp_first():
    day = _mk_day([(100, 100, 99.0, 99.0),      # low 99 > tp 97 -> hold
                   (99.0, 100, 96.0, 96.5)])    # low 96 <= tp 97 -> TP
    fp = first_passage(day, entry=100.0, tp=97.0, sl=103.0)
    assert fp["hit"] is True and fp["tp_first"] is True
    assert fp["sl_first"] is False


def test_first_passage_sl_first():
    day = _mk_day([(100, 101, 99.5, 101.0),      # high 101 < sl 103
                   (101, 104, 102.0, 103.5)])    # high 104 >= sl 103 -> SL
    fp = first_passage(day, entry=100.0, tp=97.0, sl=103.0)
    assert fp["hit"] is False and fp["sl_first"] is True


def test_first_passage_both_in_one_bar_conservative_sl():
    # a single bar whose low <= tp AND high >= sl -> SL conservatively
    day = _mk_day([(100, 104, 96.0, 100.0)])
    fp = first_passage(day, entry=100.0, tp=97.0, sl=103.0)
    assert fp["hit"] is False and fp["sl_first"] is True
    assert fp["touched"] is True


def test_first_passage_no_touch():
    day = _mk_day([(100, 100, 101.0, 99.0),
                   (100, 100, 102.0, 99.0)])
    fp = first_passage(day, entry=100.0, tp=97.0, sl=103.0)
    assert fp == {"hit": False, "tp_first": False, "sl_first": False,
                  "touched": False}


# ---------------------------------------------------------------------------
# session-split exits + timeout r_mult path
# ---------------------------------------------------------------------------

def _mk_tv_row(sigma=0.02, seg="train", dyield=0.06, q=4.0):
    d_lb = pd.Timestamp("2024-03-04")
    d_ex = pd.Timestamp("2024-03-05")
    return pd.DataFrame([{
        "secid": "A", "d_lb": d_lb, "d_ex": d_ex, "ret": -0.01,
        "sigma": sigma, "R": 0.5, "seg": seg, "dyield": dyield, "q": q,
    }])


def test_timeout_r_mult_path_to_main_and_eve_close(tmp_path: Path):
    lake = tmp_path / "candles"
    (lake / "A").mkdir(parents=True)
    # no touch (band [98,102] for entry 100, tp 97/b1.0 -> b*sigma=2): 
    # closes 99.0..99.8 stay inside
    closes = [99.0, 99.2, 99.5, 99.6, 99.7, 99.8, 99.6, 99.6, 99.5]
    d = _mk_sequence_day(pd.Timestamp("2024-03-05"), closes)
    d.to_parquet(lake / "A" / "1m.parquet", index=False)
    tv = _mk_tv_row()
    tv["d_ex_ord"] = _epoch_day("2024-03-05")
    tv["pre"] = 100.0
    out = d_ex_targets(tv, lake, geometries=(1.0,))
    r = out.iloc[0]
    assert bool(r["hit_b1.0"]) is False
    # main close = last close with hour < 19 -> 99.8 (6th bar, hour 17)
    main_c = closes[5]
    rm_main = (r["entry"] - main_c) / r["entry"] / 0.02
    assert r["r_mult_b1.0_main"] == pytest.approx(rm_main, abs=1e-9)
    # eve close = last close with hour >= 19 -> 99.5
    eve_c = closes[-1]
    rm_eve = (r["entry"] - eve_c) / r["entry"] / 0.02
    assert r["r_mult_b1.0_eve"] == pytest.approx(rm_eve, abs=1e-9)


def test_main_missing_sets_main_r_mult_nan(tmp_path: Path):
    lake = tmp_path / "candles"
    (lake / "A").mkdir(parents=True)
    # evening-only day (no hour < 19 bars) -> main exit unavailable
    d = _mk_full_day(pd.Timestamp("2024-03-05"),
                     [(19, 100.0, 100.5, 99.8, 99.9),
                      (23, 99.9, 100.0, 99.7, 99.8)])
    d.to_parquet(lake / "A" / "1m.parquet", index=False)
    tv = _mk_tv_row()
    tv["d_ex_ord"] = _epoch_day("2024-03-05")
    tv["pre"] = 100.0
    out = d_ex_targets(tv, lake, geometries=(1.0,))
    r = out.iloc[0]
    assert r["entry"] == pytest.approx(100.0)
    assert pd.isna(r["r_mult_b1.0_main"])
    assert r["r_mult_b1.0_eve"] == pytest.approx(
        (100.0 - 99.8) / 100.0 / 0.02, abs=1e-9)


def test_exit_closes_session_split(tmp_path: Path):
    lake = tmp_path / "candles"
    (lake / "A").mkdir(parents=True)
    d = _mk_sequence_day(pd.Timestamp("2024-03-05"), [99.0] * 9)
    d.to_parquet(lake / "A" / "1m.parquet", index=False)
    tv = _mk_tv_row()
    tv["d_ex_ord"] = _epoch_day("2024-03-05")
    tv["pre"] = 100.0
    out = d_ex_targets(tv, lake, geometries=(1.0,))
    # bars: hours [10,11,12,14,16,17,19,21,23]
    assert out.iloc[0]["main_close"] == pytest.approx(99.0)
    assert out.iloc[0]["eve_close"] == pytest.approx(99.0)
    main = pd.Series([10, 11, 12, 14, 16, 17])
    assert (_mk_sequence_day(pd.Timestamp("2024-03-05"), [99.0] * 9)
            ["begin"].apply(
                lambda b: (pd.Timestamp(b) + pd.Timedelta(hours=3)).hour) < 19
            ).sum() == len(main)


# ---------------------------------------------------------------------------
# 1m-path shape / masks
# ---------------------------------------------------------------------------

def test_d_lb_paths_shape_masks_and_eve_flag(tmp_path: Path):
    lake = tmp_path / "candles"
    (lake / "A").mkdir(parents=True)
    closes = [100.0, 101.0, 102.0, 99.0, 100.0, 99.5, 100.5, 101.0, 100.0]
    d_full = _mk_sequence_day(pd.Timestamp("2024-03-04"), closes)
    d_full.to_parquet(lake / "A" / "1m.parquet", index=False)
    tv = _mk_tv_row()
    tv["d_lb_ord"] = _epoch_day("2024-03-04")
    out = d_lb_paths(tv, lake, path_day_len=128, path_eve_len=64)
    r = out.iloc[0]
    assert len(r["path_day"]) == 128
    assert len(r["path_day_mask"]) == 128
    assert len(r["path_eve"]) == 64
    assert len(r["path_eve_mask"]) == 64
    # whole day: 9 bars masked, first-bar return 0
    assert int(np.round(np.sum(r["path_day_mask"]))) == 9
    assert r["path_day"][0] == 0.0
    assert r["path_day"][1] == pytest.approx(101.0 / 100.0 - 1.0)
    # evening: 3 bars (hours 19,21,23) masked, mask prefix then zeros
    assert int(np.round(np.sum(r["path_eve_mask"]))) == 3
    assert bool(r["eve_avail"]) is True
    # returns are day-local (first evening bar -> 0)
    assert r["path_eve"][0] == 0.0


def test_d_lb_paths_missing_day_all_masked(tmp_path: Path):
    lake = tmp_path / "candles"
    (lake / "B").mkdir(parents=True)  # empty lake -> no bars
    tv = _mk_tv_row()
    tv["secid"] = "B"
    tv["d_lb_ord"] = _epoch_day("2024-03-04")
    out = d_lb_paths(tv, lake, path_day_len=8, path_eve_len=4)
    r = out.iloc[0]
    assert bool(r["eve_avail"]) is False
    assert int(np.round(np.sum(r["path_day_mask"]))) == 0
    assert int(np.round(np.sum(r["path_eve_mask"]))) == 0
    assert all(v == 0.0 for v in r["path_day"])


# ---------------------------------------------------------------------------
# PIT tabular features
# ---------------------------------------------------------------------------

def _mk_panel(days, secids=("A",)) -> pd.DataFrame:
    rows = []
    for sid in secids:
        for k, d in enumerate(days):
            # monotonically growing close; value/volume/numtrades non-zero
            rows.append({"secid": sid, "day": d,
                         "close": 100.0 + 0.1 * k,
                         "value": 1.0 + 0.01 * k,
                         "volume": 10.0 + 0.01 * k,
                         "numtrades": 100 + k,
                         "liquid20": 0.8 + 0.001 * k})
    df = pd.DataFrame(rows)
    df["day"] = pd.to_datetime(df["day"])
    return df


def _weekdays(n=40, start="2024-01-08"):
    d = pd.Timestamp(start)
    out = []
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d)
        d += pd.Timedelta(days=1)
    return out


def test_panel_pit_features_pit_lookup(tmp_path: Path):
    days = _weekdays()
    panel = _mk_panel(days)
    # event at day index 35 (>= 21 history) -> pre_g5/g20 finite; value at d_lb
    d_lb = days[35]
    tv = pd.DataFrame([{
        "secid": "A", "d_lb": d_lb, "d_ex": days[36],
        "ret": -0.01, "sigma": 0.02, "R": 0.5, "seg": "train",
        "dyield": 0.06, "q": 4.0,
        "declared_date": days[20], "last_buy_date": days[34],
    }])
    out = panel_pit_features(tv, panel)
    r = out.iloc[0]
    # pre_g5 = close[d_lb]/close[d_lb-5] - 1 using only <= d_lb rows
    idx = days.index(d_lb)
    assert r["pre_g5"] == pytest.approx(
        (100.0 + 0.1 * idx) / (100.0 + 0.1 * (idx - 5)) - 1.0)
    assert r["pre_g20"] == pytest.approx(
        (100.0 + 0.1 * idx) / (100.0 + 0.1 * (idx - 20)) - 1.0)
    # dist52 = close / max(close over <=52 window) - 1 (monotone -> 0 range)
    assert r["dist52"] == pytest.approx(0.0, abs=1e-9)
    # value_20/volume_20/numtrades_20 finite at d_lb
    assert np.isfinite(r["value_20"]) and r["value_20"] > 0
    assert np.isfinite(r["volume_20"])
    assert np.isfinite(r["numtrades_20"])
    assert r["liquid20"] == pytest.approx(0.8 + 0.001 * idx)
    # declared -> last_buy calendar days
    assert r["mn_cal"] == pytest.approx((days[34] - days[20]).days)


def test_panel_pit_features_no_forward_rows_used(tmp_path: Path):
    # historical row value at d_lb must not change when days AFTER d_lb change
    days = _weekdays()
    panel_a = _mk_panel(days)
    panel_b = _mk_panel(days).copy()
    future = days.index(days[35]) + 1  # first row after d_lb
    panel_b.loc[future:, "close"] = 999.0
    panel_b.loc[future:, "value"] = 9999.0
    tv = pd.DataFrame([{
        "secid": "A", "d_lb": days[35], "d_ex": days[36],
        "ret": -0.01, "sigma": 0.02, "R": 0.5, "seg": "train",
        "dyield": 0.06, "q": 4.0,
        "declared_date": days[20], "last_buy_date": days[34],
    }])
    oa = panel_pit_features(tv, panel_a).iloc[0]
    ob = panel_pit_features(tv, panel_b).iloc[0]
    for c in ("pre_g5", "pre_g20", "dist52", "value_20", "volume_20",
              "numtrades_20"):
        assert oa[c] == ob[c], f"{c} leaked future rows"


# ---------------------------------------------------------------------------
# synthetic end-to-end (determinism + audit + masks)
# ---------------------------------------------------------------------------

def _mk_synthetic_tv():
    days = _weekdays(n=45)
    d_lb = days[40]
    d_ex = days[41]
    rows = [
        {"secid": "A", "d_lb": d_lb, "d_ex": d_ex, "ret": -0.012,
         "sigma": 0.02, "declared_date": days[20],
         "last_buy_date": days[35], "record_date": days[36],
         "dividend_net": 4.0, "R": 0.5, "seg": "train", "dyield": 0.06,
         "q": 4.0},
        {"secid": "B", "d_lb": d_lb, "d_ex": d_ex, "ret": -0.020,
         "sigma": 0.03, "declared_date": days[21],
         "last_buy_date": days[36], "record_date": days[37],
         "dividend_net": 5.0, "R": 0.5, "seg": "val", "dyield": 0.05,
         "q": 3.0},
        {"secid": "B", "d_lb": days[42], "d_ex": days[43], "ret": 0.005,
         "sigma": 0.03, "declared_date": days[22],
         "last_buy_date": days[38], "record_date": days[39],
         "dividend_net": 5.0, "R": -0.5, "seg": "val", "dyield": 0.07,
         "q": 4.0},
    ]
    return pd.DataFrame(rows)


def _make_fake_compute(tv):
    def _fake(_cfg=None):
        report = {
            "all": {"R": 0.362, "hit": 0.607},
            "audit_bits": {
                "n_test_events_read_but_never_used": 293,
                "test_events_in_report_aggregates": 0,
            },
        }
        return report, pd.DataFrame(), tv
    return _fake


@pytest.fixture
def synth_e2(tmp_path: Path, monkeypatch):
    days = _weekdays(n=45)
    panel = _mk_panel(days, secids=("A", "B"))
    panelf = tmp_path / "panel.parquet"
    panel.to_parquet(panelf, index=False)

    lake = tmp_path / "candles"
    for sid in ("A", "B"):
        (lake / sid).mkdir(parents=True)
        frames = []
        for d in days:
            cl = 100.0 + 0.01 * (d - days[0]).days
            frames.append(_mk_sequence_day(d, [cl] * 9))
        pd.concat(frames, ignore_index=True).to_parquet(
            lake / sid / "1m.parquet", index=False)
    divf = tmp_path / "dividends.parquet"
    pd.DataFrame([{
        "secid": "A", "declared_date": pd.Timestamp(days[20]),
        "last_buy_date": pd.Timestamp(days[35]),
        "record_date": pd.Timestamp(days[36]),
        "dividend_net": 4.0, "regularity": "Annual",
    }]).to_parquet(divf, index=False)
    secf = tmp_path / "securities.parquet"
    pd.DataFrame([{"SECID": "A", "ISSUESIZE": 1_000_000_000},
                  {"SECID": "B", "ISSUESIZE": 2_000_000_000}]).to_parquet(
        secf, index=False)

    tv = _mk_synthetic_tv()
    monkeypatch.setattr("nn_robot.data.event_ev_dataset.compute_events",
                        _make_fake_compute(tv))
    cfg = EventEvDatasetConfig(
        events_config="configs/events.yaml",      # real file, compute faked
        panel=str(panelf),
        shares_candles_root=str(lake),
        dividends=str(divf),
        securities_size=str(secf),
        baseline_shares_snapshot=str(tmp_path / "snap.parquet"),
        roll_min_valid=2,
        geometries=(1.0, 1.5),
        exit_variants=("main", "eve"),
        path_day_len=128,
        path_eve_len=64,
    )
    return cfg


def test_build_end_to_end_and_determinism(synth_e2, tmp_path: Path):
    out_root = str(tmp_path / "ev_out")
    r1 = build_event_ev_dataset(synth_e2, run_id="SYNTH-1", out_root=out_root)
    r2 = build_event_ev_dataset(synth_e2, run_id="SYNTH-1", out_root=out_root)
    # byte-determinism of the persisted parquet
    assert r1["payload_sha256"] == r2["payload_sha256"]
    assert r1["n_trainval"] == 3
    assert sorted(r1["seg_counts"].keys()) == ["train", "val"]
    assert set(r1["seg_counts"]) == {"train", "val"}
    # audit bit carried from the fake E0 report (293 test events were read but
    # never included)
    assert r1["n_test_events_read_but_never_used"] == 293
    # costed + entry count: all 3 events have sweat lake + panel history
    assert r1["n_costed"] == 3
    assert r1["n_costed_entry"] == 3
    # blind anchors: all four (b x exit) combos present, n positive, EV finite
    for k, v in r1["blind_anchor_same_engine"].items():
        assert v["n"] == 3
        assert v["EV"] is not None


def test_build_events_frame_contents(synth_e2, tmp_path: Path):
    out_root = str(tmp_path / "ev_out2")
    report = build_event_ev_dataset(synth_e2, run_id="SYNTH-2",
                                    out_root=out_root)
    parquet = tmp_path / "ev_out2" / "events_e2.parquet"
    df = pd.read_parquet(parquet)
    assert len(df) == 3
    # no test rows anywhere
    assert "test" not in df["seg"].astype(str).tolist()
    # targets present per geometry x exit
    for b in (1.0, 1.5):
        assert f"hit_b{b}" in df.columns
        assert f"r_mult_b{b}_main" in df.columns
        assert f"r_mult_b{b}_eve" in df.columns
        for v in ("main", "eve"):
            assert f"ok_b{b}_{v}" in df.columns
    # tabular features present
    for c in ("dyield", "sigma", "value_20", "liquid20", "pre_g5", "dist52",
              "regularity_code", "ln_isssize", "ex_month", "ex_dow", "mn_cal",
              "gap_1m", "eve_avail"):
        assert c in df.columns
    # A regularity mapped to Annual (code 1), B unmapped -> 0
    ra = df[df["secid"] == "A"].iloc[0]["regularity_code"]
    rb = df[df["secid"] == "B"].iloc[0]["regularity_code"]
    assert ra == 1 and rb == 0
    # ln isssize filled for both
    assert np.isfinite(df["ln_isssize"]).all()
    # entry == first 1m open of d_ex
    assert (df["entry"] > 0).all()
