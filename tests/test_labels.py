"""Triple-barrier labeling tests (docs/architecture/labeling.md §10), fixtures only.

Synthetic daily/candle fixtures, no network, no tokens, no data lake. The
canonical daily fixture has O=100/H=101/L=99/C=100 on every trading day, so
``TR = 2`` and (from the 14th trading day) ``ATR = 2``, ``atr_pct = 0.02``,
which makes SL/TP numbers easy to reason about under the default config.

Note on gaps: entry is the *next bar's open* (with slippage), so the SL level
always lies strictly below/above that open -- a gap through SL can only occur
on a bar **after** the entry bar (labeling.md §5.5).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from nn_robot.data.labels import (
    LABELS_COLUMNS,
    LabelsConfig,
    atr_wilder,
    meta_label,
    trading_days,
    triple_barrier,
)

BDAYS = list(pd.bdate_range("2026-01-01", periods=20))

# Default config from configs/labels.yaml (k_sl=2.0, k_tp=3.4, H=3,
# entry_slippage_bps=2, stop_gap_slippage_bps=10, atr.period=14).
CFG = LabelsConfig.from_yaml()

_CS = 1e4  # basis points per unit (mirrors labels._BPS; fixtures only)


# ---------------------------------------------------------------------------
# Fixture builders
# ---------------------------------------------------------------------------


def make_daily(days=None, open_=100.0, high=101.0, low=99.0, close=100.0) -> pd.DataFrame:
    """Canonical daily: TR=2 every day -> ATR=2, atr_pct=0.02 from day 14."""
    days = list(days) if days is not None else BDAYS
    return pd.DataFrame(
        {
            "TRADEDATE": [pd.Timestamp(d).normalize() for d in days],
            "OPEN": [float(open_)] * len(days),
            "HIGH": [float(high)] * len(days),
            "LOW": [float(low)] * len(days),
            "CLOSE": [float(close)] * len(days),
            "VOLUME": [1000] * len(days),
            "OPENPOSITION": [1] * len(days),
        }
    )


def bar_begin(day_idx: int, hour: int = 10, minute: int = 0) -> pd.Timestamp:
    return pd.Timestamp(BDAYS[day_idx]).tz_localize("UTC") + pd.Timedelta(
        hours=hour, minutes=minute
    )


def make_candles(begins, opens, highs, lows, closes) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "begin": [pd.Timestamp(b) for b in begins],
            "open": list(opens),
            "high": list(highs),
            "low": list(lows),
            "close": list(closes),
        }
    )


def decision_and_scene(day_ohlc) -> pd.DataFrame:
    """Decision bar on day 15 (O/H/L/C given), then one bar per following day.

    ``day_ohlc`` is ``{day_idx: (o, h, l, c)}`` starting from the decision day.
    """
    begins, opens, highs, lows, closes = [], [], [], [], []
    for idx in sorted(day_ohlc):
        o, h, l, c = day_ohlc[idx]
        begins.append(bar_begin(idx))
        opens.append(o)
        highs.append(h)
        lows.append(l)
        closes.append(c)
    return make_candles(begins, opens, highs, lows, closes)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


def test_config_matches_labels_yaml_defaults() -> None:
    cfg = CFG
    assert cfg.k_sl == 2.0 and cfg.k_tp == 3.4
    assert cfg.h_trading_days == 3
    assert cfg.timeout_is_loss is True
    assert cfg.atr.period == 14 and cfg.atr.anchor == "daily"
    assert cfg.entry_slippage_bps == 2.0
    assert cfg.stop_gap_slippage_bps == 10.0
    assert cfg.tp_limit_slippage_bps == 0.0


def test_config_rejects_nonpositive_barriers() -> None:
    with pytest.raises(ValueError):
        LabelsConfig(k_sl=0.0)
    with pytest.raises(ValueError):
        LabelsConfig(k_tp=-1.0)
    with pytest.raises(ValueError):
        LabelsConfig(h_trading_days=0)
    with pytest.raises(ValueError):
        LabelsConfig(atr={"period": 0})  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# trading_days / atr_wilder
# ---------------------------------------------------------------------------


def test_trading_days_excludes_non_trading_rows() -> None:
    daily = make_daily()
    # Non-trading days are NaN-close (or a 0 sentinel), never trading days.
    daily = pd.concat(
        [
            daily,
            pd.DataFrame(
                [
                    {"TRADEDATE": pd.Timestamp("2026-02-09"), "OPEN": np.nan,
                     "HIGH": np.nan, "LOW": np.nan, "CLOSE": np.nan,
                     "VOLUME": 0, "OPENPOSITION": 0},
                    {"TRADEDATE": pd.Timestamp("2026-02-10"), "OPEN": 100.0,
                     "HIGH": 101.0, "LOW": 99.0, "CLOSE": 0.0,
                     "VOLUME": 0, "OPENPOSITION": 0},
                ]
            ),
        ],
        ignore_index=True,
    )
    td = trading_days(daily)
    assert len(td) == 20
    assert td.dtype == np.dtype("datetime64[ns]")
    assert td[0] == np.datetime64("2026-01-01")
    assert td[-1] == np.datetime64(BDAYS[-1])


def test_atr_wilder_manual_recursion() -> None:
    # Every bar is O=10,H=12,L=9,C=11, so TR = max(3,1,2) = 3 on every day;
    # with period=3: ATR[2] = mean(3,3,3) = 3, and the Wilder recursion keeps
    # it at 3 afterwards. atr_pct = ATR / CLOSE (= 11) of that day.
    days = BDAYS[:6]
    daily = make_daily(days=days, open_=10.0, high=12.0, low=9.0, close=11.0)
    frame = atr_wilder(daily, period=3)
    assert len(frame) == 6
    expected_atr = [np.nan, np.nan, 3.0, 3.0, 3.0, 3.0]
    expected_pct = [np.nan, np.nan] + [3.0 / 11.0] * 4
    assert np.allclose(frame["atr"].to_numpy(), expected_atr, equal_nan=True)
    assert np.allclose(frame["atr_pct"].to_numpy(), expected_pct, equal_nan=True)
    assert frame.index.tolist() == [pd.Timestamp(d) for d in days]


def test_atr_wilder_insufficient_history_is_nan() -> None:
    daily = make_daily(close=100.0)
    frame = atr_wilder(daily, period=14)
    assert np.isnan(frame["atr"].iloc[:13]).all()
    assert not np.isnan(frame["atr"].iloc[13:]).any()


# ---------------------------------------------------------------------------
# Triple-barrier scenarios (default config, atr_pct = 0.02)
# ---------------------------------------------------------------------------


def expected_levels(entry_open: float) -> dict[str, float]:
    entry = entry_open * (1.0 + 1 * 2.0 / _CS)
    return {
        "entry": entry,
        "sl": entry * (1.0 - 2.0 * 0.02),
        "tp": entry * (1.0 + 3.4 * 0.02),
    }


def test_tp_first_when_tp_bar_precedes_sl_bar() -> None:
    candles = decision_and_scene(
        {
            15: (100.0, 100.0, 100.0, 100.0),  # decision t
            16: (100.0, 107.5, 99.0, 106.0),   # TP touched first
            17: (106.0, 90.0, 89.0, 90.0),     # would SL, but AFTER the TP bar
        }
    )
    out = triple_barrier(candles, config=CFG, side=1, daily=make_daily())
    row = out.iloc[0]
    levels = expected_levels(100.0)
    assert row["y"] == 1 and row["barrier"] == "tp"
    assert row["is_timeout"] == False and row["gap_sl"] == False  # noqa: E712
    assert row["atr_na"] == False and row["side"] == 1  # noqa: E712
    assert row["t1"] == pd.Timestamp(bar_begin(16))
    assert row["entry"] == pytest.approx(levels["entry"])
    assert row["sl"] == pytest.approx(levels["sl"])
    assert row["tp"] == pytest.approx(levels["tp"])
    assert row["fill_price"] == pytest.approx(levels["tp"])


def test_sl_first_yields_negative1_r() -> None:
    candles = decision_and_scene(
        {
            15: (100.0, 100.0, 100.0, 100.0),
            16: (100.0, 100.5, 95.0, 97.0),  # low crosses SL; no TP touch
        }
    )
    out = triple_barrier(candles, config=CFG, side=1, daily=make_daily())
    row = out.iloc[0]
    levels = expected_levels(100.0)
    assert row["y"] == 0 and row["barrier"] == "sl"
    assert row["is_timeout"] == False and row["gap_sl"] == False  # noqa: E712
    # stop-market touch fills at the SL level -> exactly -1R
    assert row["fill_price"] == pytest.approx(levels["sl"])
    assert row["r_multiple"] == pytest.approx(-1.0, rel=1e-9)


def test_both_barriers_in_one_bar_is_sl() -> None:
    candles = decision_and_scene(
        {
            15: (100.0, 100.0, 100.0, 100.0),
            16: (100.0, 107.5, 95.0, 100.0),  # high >= tp AND low <= sl
        }
    )
    out = triple_barrier(candles, config=CFG, side=1, daily=make_daily())
    row = out.iloc[0]
    assert row["y"] == 0 and row["barrier"] == "sl"
    assert row["is_timeout"] == False  # noqa: E712


def test_timeout_at_h_th_trading_day() -> None:
    # Decision day 15 -> entry day 16 -> H=3 covers days 16,17,18.
    # Day 19 would touch SL but is BEYOND the vertical barrier, so it must not
    # be scanned: the sample times out instead of stopping on a late SL.
    candles = decision_and_scene(
        {
            15: (100.0, 100.0, 100.0, 100.0),
            16: (100.0, 99.5, 98.5, 99.0),
            17: (99.0, 98.5, 97.0, 98.0),
            18: (98.0, 97.5, 96.5, 97.0),  # low 96.5 > sl 96.0192 -> no touch
            19: (97.0, 96.0, 95.0, 95.0),  # outside the H window
        }
    )
    out = triple_barrier(candles, config=CFG, side=1, daily=make_daily())
    row = out.iloc[0]
    assert row["y"] == 0 and row["barrier"] == "time"
    assert row["is_timeout"] == True and row["gap_sl"] == False  # noqa: E712
    # t1 = end of the H-th trading day (last bar scanned), fill = its close.
    assert row["t1"] == pd.Timestamp(bar_begin(18))
    assert row["fill_price"] == pytest.approx(97.0)


def test_gap_through_sl_fills_at_open_with_shift() -> None:
    # Entry bar (day 16) trades normally; day 17 opens below SL -> gap fill.
    candles = decision_and_scene(
        {
            15: (100.0, 100.0, 100.0, 100.0),
            16: (100.0, 100.5, 99.0, 100.0),   # no touch (low 99 > sl ~96)
            17: (95.0, 95.0, 90.0, 91.0),      # opens 95 <= sl 96.0192 -> gap
        }
    )
    out = triple_barrier(candles, config=CFG, side=1, daily=make_daily())
    row = out.iloc[0]
    assert row["y"] == 0 and row["barrier"] == "sl"
    assert row["gap_sl"] == True and row["is_timeout"] == False  # noqa: E712
    expected_fill = 95.0 * (1.0 - 10.0 / _CS)
    assert row["fill_price"] == pytest.approx(expected_fill)
    assert row["fill_price"] < 95.0
    # gap fill is worse than the SL level, hence below -1R
    assert row["r_multiple"] < -1.0


def test_entry_is_next_open_plus_slippage() -> None:
    candles = decision_and_scene(
        {
            15: (100.0, 100.0, 100.0, 100.0),
            16: (100.0, 100.5, 95.0, 97.0),
        }
    )
    out = triple_barrier(candles, config=CFG, side=1, daily=make_daily())
    row = out.iloc[0]
    assert row["entry"] == pytest.approx(100.0 * (1.0 + 2.0 / _CS))
    assert row["entry"] > 100.0  # long entry slippage is adverse


def test_short_mirrors_long() -> None:
    candles = decision_and_scene(
        {
            15: (100.0, 100.0, 100.0, 100.0),
            16: (100.0, 101.0, 92.0, 94.0),  # low <= tp -> short TP
        }
    )
    out = triple_barrier(candles, config=CFG, side=-1, daily=make_daily())
    row = out.iloc[0]
    entry = 100.0 * (1.0 - 2.0 / _CS)
    sl = entry * (1.0 + 2.0 * 0.02)
    tp = entry * (1.0 - 3.4 * 0.02)
    assert row["y"] == 1 and row["barrier"] == "tp"
    assert row["entry"] == pytest.approx(entry)
    assert row["sl"] == pytest.approx(sl) and row["tp"] == pytest.approx(tp)
    assert row["fill_price"] == pytest.approx(tp)
    assert row["sl"] > row["entry"] > row["tp"]  # short geometry


def test_short_gap_through_sl() -> None:
    # Entry bar (day 16) trades normally; day 17 opens above SL -> gap fill.
    candles = decision_and_scene(
        {
            15: (100.0, 100.0, 100.0, 100.0),
            16: (100.0, 100.0, 99.0, 100.0),     # no touch (high 100 < sl)
            17: (105.0, 105.5, 100.0, 102.0),    # opens 105 >= sl -> gap
        }
    )
    out = triple_barrier(candles, config=CFG, side=-1, daily=make_daily())
    row = out.iloc[0]
    entry = 100.0 * (1.0 - 2.0 / _CS)
    sl = entry * (1.0 + 2.0 * 0.02)
    sl_r = row["sl"]
    assert row["y"] == 0 and row["barrier"] == "sl" and row["gap_sl"] == True  # noqa: E712
    expected_fill = 105.0 * (1.0 + 10.0 / _CS)
    assert row["fill_price"] == pytest.approx(expected_fill)
    assert row["fill_price"] > 105.0
    assert sl_r == pytest.approx(sl)


# ---------------------------------------------------------------------------
# r_multiple reference values (labeling.md §10)
# ---------------------------------------------------------------------------


def _reference_config() -> LabelsConfig:
    # TR=1 fixture (O=100,H=101,L=100) -> ATR=1, atr_pct=0.01; with k_sl=1,
    # k_tp=6 and no entry slippage this gives entry=100, sl=99, tp=106.
    return LabelsConfig(
        k_sl=1.0, k_tp=6.0, h_trading_days=3,
        entry_slippage_bps=0.0, stop_gap_slippage_bps=10.0,
        tp_limit_slippage_bps=0.0,
    )


def _reference_daily() -> pd.DataFrame:
    return make_daily(open_=100.0, high=101.0, low=100.0, close=100.0)


def test_r_multiple_long_tp_reference_plus_6r() -> None:
    candles = decision_and_scene(
        {
            15: (100.0, 100.0, 100.0, 100.0),
            16: (100.0, 106.5, 99.5, 106.0),  # high >= 106 -> TP, low > 99
        }
    )
    out = triple_barrier(
        candles, config=_reference_config(), side=1, daily=_reference_daily()
    )
    row = out.iloc[0]
    assert row["entry"] == pytest.approx(100.0)
    assert row["sl"] == pytest.approx(99.0) and row["tp"] == pytest.approx(106.0)
    assert row["fill_price"] == pytest.approx(106.0)
    assert row["y"] == 1
    assert row["r_multiple"] == pytest.approx(6.0, rel=1e-9)


def test_r_multiple_timeout_fill_below_entry_is_negative() -> None:
    day_ohlc = {
        15: (100.0, 100.0, 100.0, 100.0),
        16: (100.0, 99.6, 99.4, 99.5),
        17: (99.5, 99.3, 99.1, 99.2),
        18: (99.3, 99.5, 99.2, 99.3),  # never touches 99 SL / 106 TP
    }
    candles = decision_and_scene(day_ohlc)
    out = triple_barrier(
        candles, config=_reference_config(), side=1, daily=_reference_daily()
    )
    row = out.iloc[0]
    assert row["is_timeout"] == True and row["y"] == 0  # noqa: E712
    assert row["fill_price"] == pytest.approx(99.3)
    assert row["r_multiple"] == pytest.approx(-0.7, rel=1e-9)


# ---------------------------------------------------------------------------
# ATR insufficiency -> atr_na rows
# ---------------------------------------------------------------------------


def test_atr_na_when_history_insufficient() -> None:
    small_daily = make_daily(days=BDAYS[:6])  # fewer than 14 TRs available
    candles = decision_and_scene(
        {
            3: (100.0, 100.0, 100.0, 100.0),
            4: (100.0, 99.5, 98.5, 99.0),
            5: (99.0, 98.5, 97.0, 98.0),
        }
    )
    out = triple_barrier(candles, config=CFG, side=1, daily=small_daily)
    assert len(out) == 2
    assert out["atr_na"].all()
    # non-labels must not be mistaken for real outcomes
    assert out["barrier"].tolist() == ["na", "na"]


def test_mixed_atr_na_and_real_labels() -> None:
    # Bars on days 1,2 (D_ref has no ATR yet) and 15,16,17 (D_ref OK).
    begins = [bar_begin(1), bar_begin(2), bar_begin(15),
              bar_begin(16), bar_begin(17)]
    candles = make_candles(
        begins,
        opens=[100.0] * 5, highs=[101.0] * 5,
        lows=[99.0] * 5, closes=[100.0] * 5,
    )
    out = triple_barrier(candles, config=CFG, side=1, daily=make_daily())
    assert bool(out.loc[0, "atr_na"]) and bool(out.loc[1, "atr_na"])
    assert not bool(out.loc[2, "atr_na"]) and not bool(out.loc[3, "atr_na"])


# ---------------------------------------------------------------------------
# Minimal calling convention (daily=None, pre-joined atr_pct)
# ---------------------------------------------------------------------------


def test_prejoined_atr_pct_column_matches_daily_path() -> None:
    candles = decision_and_scene(
        {
            15: (100.0, 100.0, 100.0, 100.0),
            16: (100.0, 107.5, 99.0, 106.0),
            17: (106.0, 90.0, 89.0, 90.0),
        }
    )
    with_atr = candles.assign(atr_pct=0.02)
    via_atr_col = triple_barrier(with_atr, config=CFG, side=1)
    via_daily = triple_barrier(candles, config=CFG, side=1, daily=make_daily())
    assert_frame_equal(via_atr_col, via_daily)


# ---------------------------------------------------------------------------
# meta_label
# ---------------------------------------------------------------------------


def test_meta_label_side_placeholder_matches_triple_barrier_long() -> None:
    candles = decision_and_scene(
        {
            15: (100.0, 100.0, 100.0, 100.0),
            16: (100.0, 99.5, 95.0, 97.0),
        }
    )
    sides = [1] * len(candles)
    meta = meta_label(candles, side_array=sides, config=CFG, daily=make_daily())
    direct = triple_barrier(candles, config=CFG, side=1, daily=make_daily())
    assert_frame_equal(meta, direct)


def test_meta_label_per_sample_side() -> None:
    # Decision on day 15 (long) and a second decision on day 16 (short).
    candles = decision_and_scene(
        {
            15: (100.0, 100.0, 100.0, 100.0),
            16: (100.0, 101.0, 99.0, 100.0),
            17: (100.0, 101.0, 92.0, 94.0),  # short TP if entered on day 16
            18: (100.0, 101.0, 99.0, 100.0),
        }
    )
    sides = [1, -1, 1, 1]
    out = meta_label(candles, side_array=sides, config=CFG, daily=make_daily())
    assert out.loc[0, "side"] == 1
    assert out.loc[1, "side"] == -1
    short = out.loc[1]
    assert short["barrier"] == "tp" and short["y"] == 1
    assert short["sl"] > short["entry"] > short["tp"]


# ---------------------------------------------------------------------------
# Schema / validation / determinism
# ---------------------------------------------------------------------------


def test_output_schema_exact_columns_and_dtypes() -> None:
    candles = decision_and_scene(
        {
            15: (100.0, 100.0, 100.0, 100.0),
            16: (100.0, 107.5, 99.0, 106.0),
        }
    )
    out = triple_barrier(candles, config=CFG, side=1, daily=make_daily())
    assert out.columns.tolist() == LABELS_COLUMNS
    assert out["side"].dtype == np.int8
    assert out["y"].dtype == np.int8
    assert out["is_timeout"].dtype == bool
    assert out["gap_sl"].dtype == bool
    assert out["atr_na"].dtype == bool
    for col in ("entry", "sl", "tp", "atr_pct", "fill_price", "r_multiple"):
        assert out[col].dtype == np.float64
    assert "UTC" in str(out["t0"].dtype)


def test_reproducible_deterministic_output() -> None:
    candles = decision_and_scene(
        {
            15: (100.0, 100.0, 100.0, 100.0),
            16: (100.0, 107.5, 99.0, 106.0),
        }
    )
    daily = make_daily()
    a = triple_barrier(candles, config=CFG, side=1, daily=daily)
    b = triple_barrier(candles, config=CFG, side=1, daily=daily)
    assert_frame_equal(a, b)


def test_validation_missing_close_column() -> None:
    candles = make_candles(
        [bar_begin(15)], opens=[1.0], highs=[2.0], lows=[0.5], closes=[1.5]
    ).drop(columns=["close"])
    with pytest.raises(ValueError, match="close"):
        triple_barrier(candles, config=CFG, side=1, daily=make_daily())


def test_single_bar_yields_empty_frame_with_exact_schema() -> None:
    # No next bar -> no candidates -> an empty frame with the §7 columns kept.
    candles = make_candles(
        [bar_begin(15)], opens=[1.0], highs=[2.0], lows=[0.5], closes=[1.5]
    )
    out = triple_barrier(candles, config=CFG, side=1, daily=make_daily())
    assert len(out) == 0
    assert out.columns.tolist() == LABELS_COLUMNS


def test_extra_volume_and_value_columns_are_ignored() -> None:
    candles = decision_and_scene(
        {
            15: (100.0, 100.0, 100.0, 100.0),
            16: (100.0, 107.5, 99.0, 106.0),
        }
    )
    candles["volume"] = 100
    candles["value"] = 100_000
    out = triple_barrier(candles, config=CFG, side=1, daily=make_daily())
    assert out.iloc[0]["barrier"] == "tp"
    assert out.columns.tolist() == LABELS_COLUMNS  # no leaked raw columns


def test_validation_duplicate_begin() -> None:
    candles = make_candles(
        [bar_begin(15), bar_begin(15), bar_begin(16)],
        opens=[1.0, 2.0, 3.0], highs=[2.0, 3.0, 4.0],
        lows=[0.5, 1.5, 2.5], closes=[1.5, 2.5, 3.5],
    )
    with pytest.raises(ValueError, match="monotonic"):
        triple_barrier(candles, config=CFG, side=1, daily=make_daily())


def test_validation_unsorted_begin() -> None:
    candles = make_candles(
        [bar_begin(16), bar_begin(15)],
        opens=[1.0, 2.0], highs=[2.0, 3.0], lows=[0.5, 1.5], closes=[1.5, 2.5],
    )
    with pytest.raises(ValueError, match="monotonic"):
        triple_barrier(candles, config=CFG, side=1, daily=make_daily())


def test_validation_bad_side() -> None:
    candles = make_candles(
        [bar_begin(15), bar_begin(16)],
        opens=[1.0, 2.0], highs=[2.0, 3.0], lows=[0.5, 1.5], closes=[1.5, 2.5],
    )
    with pytest.raises(ValueError, match="side"):
        triple_barrier(candles, config=CFG, side=0, daily=make_daily())


def test_meta_label_side_array_validation() -> None:
    candles = make_candles(
        [bar_begin(15), bar_begin(16)],
        opens=[1.0, 2.0], highs=[2.0, 3.0], lows=[0.5, 1.5], closes=[1.5, 2.5],
    )
    with pytest.raises(ValueError, match="side_array"):
        meta_label(candles, side_array=[1, 1, 1], config=CFG, daily=make_daily())
    with pytest.raises(ValueError, match="side_array"):
        meta_label(candles, side_array=[1, 0], config=CFG, daily=make_daily())
