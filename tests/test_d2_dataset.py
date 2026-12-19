"""D2 dataset tests — targets / split / tensor-cache / QA (T-20261219-63).

Pure synthetic (no network, no GPU); **do NOT** require the parallel module
``nn_robot.data.hg_d2_features`` (its own tests cover feature building).  The
feature frame is stubbed in-memory wherever needed.  Exactly 12 tests.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nn_robot.data import hg_d2_dataset as dd
from nn_robot.signal import hg_hourly_judge as hj
from nn_robot.signal.hg_portfolio_metrics import VAL_END

ROOT = Path(__file__).resolve().parents[1]
SESSION_HOURS = (10, 11, 12, 13, 14, 15, 16, 17, 18, 19)


# ---------------------------------------------------------------------------
# synthetic fixtures
# ---------------------------------------------------------------------------


def _frame(rows) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["secid", "day", "hour", "open", "high",
                                       "low", "close", "value", "h_bp"])


def _entry(specs) -> pd.DataFrame:
    out = []
    for sid, day, hour, px, has in specs:
        for dly in (7, 15, 60):
            out.append({"secid": sid, "day": pd.Timestamp(day), "hour": hour,
                        "delay_min": dly, "entry_open": None if not has else px,
                        "entry_begin_min": None if not has else 10 * 60 + dly,
                        "has": has})
    return pd.DataFrame(out)


def _tiny_panel(name_bar_map):
    """Single-day `name -> {hour: (open, high, low, close, value)}` + entry."""
    rows, entries = [], []
    for sid, bars in name_bar_map.items():
        for hour, ohlcv in bars.items():
            o, h, l, c, v = ohlcv
            rows.append((sid, pd.Timestamp("2023-01-03"), hour, o, h, l, c, v, 2.26))
            entries.append((sid, pd.Timestamp("2023-01-03"), hour, 100.0, True))
    return hj.build_hourly_panels(_frame(rows)), _entry(entries)


def _bars(*tuples):
    return {SESSION_HOURS[i]: (o, h, l, c, 1e6)
            for i, (o, h, l, c) in enumerate(tuples)}


def _multi_panel(n_days=20, n_names=3, seed=11):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2023-01-02", periods=n_days)
    rows, entries = [], []
    for sid, base in {"AAA": 90.0, "BBB": 110.0, "CCC": 75.0}.items():
        px = base
        for d in dates:
            for hour in SESSION_HOURS:
                px = px * (1 + rng.normal(0, 0.004))
                rows.append((sid, d, hour, round(px * 0.998, 4),
                             round(px * 1.004, 4), round(px * 0.996, 4),
                             round(px, 4), round(px * 2000.0, 1), 2.26))
    h = _frame(rows)
    panel = hj.build_hourly_panels(h)
    ent = _entry([(sid, d, hour, 100.0, True)
                  for (sid, d, hour) in h[["secid", "day", "hour"]].itertuples(
                      index=False)])
    return panel, ent, h


@pytest.fixture(scope="module")
def mnpanel():
    return _multi_panel()


def _feature_frame(panel, h: pd.DataFrame,
                   feats: dict[str, float] | None = None) -> pd.DataFrame:
    rows = [(panel.secids[j], panel.slot_day[s], int(panel.slot_hour[s]), s, j)
            for s in range(panel.n) for j in range(panel.m)
            if panel.valid[s, j]]
    f = pd.DataFrame(rows, columns=["secid", "day", "hour", "_slot_row", "_name_col"])
    f = f.set_index(["secid", "day", "hour"]).drop(columns=["_slot_row", "_name_col"])
    for k, v in (feats or {}).items():
        f[k] = v
    return f


# ---------------------------------------------------------------------------
# contract + determinism + no-test
# ---------------------------------------------------------------------------


def test_target_names_frozen():
    assert dd.TARGET_NAMES == [
        "ret_net_h1", "ret_net_h4", "ret_net_h8", "ret_net_h24",
        "tp_before_sl_24", "barrier_outcome_24", "meta_ok",
        "is_top5_h8", "rank_pct_h8"]


def test_targets_and_split_deterministic(mnpanel):
    panel, ent, _ = mnpanel
    t1 = dd.build_targets(panel, ent)
    t2 = dd.build_targets(panel, ent)
    assert list(t1) == dd.TARGET_NAMES
    for k in dd.TARGET_NAMES:
        assert t1[k].shape == (panel.n, panel.m)
        assert np.array_equal(np.nan_to_num(t1[k]), np.nan_to_num(t2[k]))
    assert np.array_equal(dd.split_labels(panel), dd.split_labels(panel))


def test_panel_builder_rejects_test_days():
    day = pd.Timestamp(VAL_END) + pd.Timedelta(days=1)
    h = _frame([("AAA", day, 10, 99.0, 101.0, 98.0, 100.0, 1e5, 2.26)])
    with pytest.raises(AssertionError, match=r"VAL_END|test"):
        hj.build_hourly_panels(h)


def test_targets_bounded_le_val_end(mnpanel):
    panel, ent, _ = mnpanel
    assert pd.Timestamp(max(panel.slot_day)).date() <= VAL_END
    t = dd.build_targets(panel, ent)
    for k in dd.TARGET_NAMES:
        assert t[k].shape == (panel.n, panel.m)
        assert np.isnan(t[k][~panel.valid]).all()   # no ghost values


# ---------------------------------------------------------------------------
# split correctness
# ---------------------------------------------------------------------------


def test_split_correctness_val_le_15pct(mnpanel):
    panel, _, _ = mnpanel
    split = dd.split_labels(panel)
    days = np.unique(panel.day_idx)
    n_val = int(np.floor(len(days) * dd.VAL_SPLIT_FRACTION))
    first_val = int(days[-n_val])
    val_share = float(np.mean(split == "val"))
    assert 0.0 < val_share <= 0.15 + 1e-12
    assert int(panel.day_idx[split == "val"].min()) == first_val
    assert int(panel.day_idx[split == "val"].min()) > int(
        panel.day_idx[split == "train"].max())
    for s in range(panel.n):
        assert (split[s] == "val") == (panel.day_idx[s] >= first_val)


# ---------------------------------------------------------------------------
# barrier-outcome formulas on a hand-built panel
# ---------------------------------------------------------------------------


def test_barrier_outcomes_grid():
    # TP first -> +1
    p, e = _tiny_panel({"AAA": _bars((100, 101, 99, 100), (105, 130, 104, 115),
                                     (110, 125, 109, 118), (111, 114, 110, 113))})
    t = dd.build_targets(p, e)
    assert t["barrier_outcome_24"][0, 0] == 1.0 and t["tp_before_sl_24"][0, 0] == 1.0
    # SL first -> -1
    p, e = _tiny_panel({"AAA": _bars((100, 101, 99, 100), (105, 130, 80, 90))})
    t = dd.build_targets(p, e)
    assert t["barrier_outcome_24"][0, 0] == -1.0 and t["tp_before_sl_24"][0, 0] == 0.0
    # both-touch in one bar -> SL-first -> -1
    p, e = _tiny_panel({"AAA": _bars((100, 101, 99, 100), (105, 130, 80, 90))})
    t = dd.build_targets(p, e)
    assert t["barrier_outcome_24"][0, 0] == -1.0
    # no touch -> 0
    p, e = _tiny_panel({"AAA": _bars((100, 101, 99, 100), (101, 119, 94, 118),
                                     (105, 119, 96, 117))})
    t = dd.build_targets(p, e)
    assert t["barrier_outcome_24"][0, 0] == 0.0 and t["tp_before_sl_24"][0, 0] == 0.0
    # gap-fill: exit bar opens THROUGH the barrier -> class unchanged (gap-fill
    # touches the fill price, not the outcome class)
    p, e = _tiny_panel({"AAA": _bars((100, 101, 99, 100), (90, 95, 89, 91))})
    t = dd.build_targets(p, e)
    assert t["barrier_outcome_24"][0, 0] == -1.0


def test_barrier_entry_nan_and_meta():
    # has=False -> NaN targets
    rows = [{"secid": "AAA", "day": pd.Timestamp("2023-01-03"), "hour": 10,
             "delay_min": d, "entry_open": np.nan, "entry_begin_min": None,
             "has": False} for d in (7, 15, 60)]
    h = _frame([("AAA", pd.Timestamp("2023-01-03"), 10, 99.0, 101.0, 98.0,
                 100.0, 1e6, 2.26)])
    panel = hj.build_hourly_panels(h)
    t = dd.build_targets(panel, pd.DataFrame(rows))
    assert np.isnan(t["barrier_outcome_24"][0, 0])
    assert np.isnan(t["tp_before_sl_24"][0, 0])
    # meta_ok == (tp==1) | (ret_net_h8>0)
    p, e = _tiny_panel({"AAA": _bars((100, 101, 99, 100), (105, 130, 80, 90))})
    t = dd.build_targets(p, e)
    s0 = 0
    r8 = t["ret_net_h8"][s0, 0]
    expect = bool(t["tp_before_sl_24"][s0, 0] == 1.0) or bool(np.isfinite(r8) and r8 > 0)
    assert bool(t["meta_ok"][s0, 0]) == expect


# ---------------------------------------------------------------------------
# no-forward: targets at slot s read only bars > s
# ---------------------------------------------------------------------------


def test_no_forward_targets():
    def build(close_vals, high2=130.0, low2=100.0, high1=101.0, high0=101.0):
        rows = [("AAA", pd.Timestamp("2023-01-03"), 10, 99.0, high0, 98.0,
                 close_vals[0], 1e6, 2.26),
                ("AAA", pd.Timestamp("2023-01-03"), 11, 99.0, high1, 98.0,
                 close_vals[1], 1e6, 2.26),
                ("AAA", pd.Timestamp("2023-01-03"), 12, 99.0, high2, low2,
                 close_vals[2], 1e6, 2.26)]
        h = _frame(rows)
        panel = hj.build_hourly_panels(h)
        ent = _entry([("AAA", pd.Timestamp("2023-01-03"), hr, 100.0, True)
                      for hr in (10, 11, 12)])
        return dd.build_targets(panel, ent)
    # s = slot of hour11 (own position 1).  ret_net_h1 at s reads ONLY the
    # decision close C[s] (PIT base) + the future close C[s+1] — never the past.
    a = build([100.0, 101.0, 102.0])["ret_net_h1"][1, 0]      # C[s]=101, C[s+1]=102
    b = build([96.0, 101.0, 102.0])["ret_net_h1"][1, 0]       # past close differs
    assert np.isclose(a, b)                       # past (slot < s) never read
    c = build([100.0, 102.0, 100.0])["ret_net_h1"][1, 0]      # decision close differs
    assert not np.isclose(c, a)                   # PIT base C[s] is allowed
    d = build([100.0, 101.0, 104.0])["ret_net_h1"][1, 0]      # future differs
    assert not np.isclose(d, a)                   # future = the label, allowed
    # barrier walk at s reads bars STRICTLY after s (only hour12 here):
    # perturb highs of slots <= s -> outcome unchanged; the exit bar drives it.
    b_hi_prev = build([100.0, 101.0, 102.0], high0=400.0, high1=400.0,
                      high2=130.0, low2=100.0)["barrier_outcome_24"][1, 0]
    b_lo_prev = build([100.0, 101.0, 102.0], high0=2.0, high1=2.0,
                      high2=130.0, low2=100.0)["barrier_outcome_24"][1, 0]
    assert b_hi_prev == b_lo_prev == 1.0          # slots <= s high ignored (TP)
    b_no_touch = build([100.0, 101.0, 102.0], high2=100.0, low2=95.0
                       )["barrier_outcome_24"][1, 0]
    assert b_no_touch == 0.0                      # future slot absent -> no exit
    b_sl_first = build([100.0, 101.0, 102.0], high2=130.0, low2=80.0
                       )["barrier_outcome_24"][1, 0]
    assert b_sl_first == -1.0                     # both-touch -> SL-first on s+1


# ---------------------------------------------------------------------------
# cache roundtrip + manifest + QA
# ---------------------------------------------------------------------------


def _write_cache(tmp_path, mnpanel):
    panel, ent, h = mnpanel
    ff = _feature_frame(panel, h, feats={"ret_1h": 0.001, "log_value": 15.0})
    targets = dd.build_targets(panel, ent)
    split = dd.split_labels(panel)
    m1 = dd.write_tensor_cache(tmp_path / "A", ff, targets, panel, split,
                               feature_names=list(ff.columns),
                               target_names=dd.TARGET_NAMES, params={"obj": "tiny"})
    m2 = dd.write_tensor_cache(tmp_path / "B", ff, targets, panel, split,
                               feature_names=list(ff.columns),
                               target_names=dd.TARGET_NAMES, params={"obj": "tiny"})
    return ff, targets, split, m1, m2


def test_cache_roundtrip_and_manifest_determinism(tmp_path, mnpanel):
    ff, targets, split, m1, m2 = _write_cache(tmp_path, mnpanel)
    assert m1 == m2                       # deterministic manifest (incl. sha)
    for name in ("features.raw", "targets.raw", "index.parquet",
                 "feature_names.json", "target_names.json", "manifest.json"):
        assert (tmp_path / "A" / name).read_bytes() == (tmp_path / "B" / name).read_bytes()
    X = np.memmap(tmp_path / "A" / "features.raw", dtype=np.float16, mode="r",
                  shape=(len(ff), len(ff.columns)))
    src = ff[list(ff.columns)].to_numpy(dtype=np.float32)
    rows = range(0, len(ff), max(len(ff) // 5, 1))
    assert all(np.allclose(X[r], src[r], atol=1e-3, rtol=1e-2) for r in rows)
    # index/targets alignment + split carried correctly
    idx = pd.read_parquet(tmp_path / "A" / "index.parquet")
    Y = np.memmap(tmp_path / "A" / "targets.raw", dtype=np.float32, mode="r",
                  shape=(len(ff), len(dd.TARGET_NAMES)))
    slot_arr, col_arr = dd._obs_slot_col(ff, mnpanel[0])
    for r in range(0, len(ff), max(len(ff) // 5, 1)):
        s, j = int(idx.loc[r, "slot_row"]), int(idx.loc[r, "name_col"])
        assert (s, j) == (slot_arr[r], col_arr[r])
        assert idx.loc[r, "split"] == split[s]
        for tt, name in enumerate(dd.TARGET_NAMES):
            assert np.isclose(Y[r, tt], targets[name][s, j], atol=1e-6,
                              equal_nan=True)


def test_manifest_schema_and_caveats(tmp_path, mnpanel):
    _, _, _, m1, _ = _write_cache(tmp_path, mnpanel)
    assert m1["git_sha"]
    assert str(m1["val_end"]) == str(VAL_END)
    assert m1["N_obs"] == len(pd.read_parquet(tmp_path / "A" / "index.parquet"))
    assert m1["shape"]["features"] == [m1["N_obs"], 2]
    assert m1["shape"]["targets"] == [m1["N_obs"], 9]
    assert m1["files"]["features.raw"]["dtype"] == "float16"
    assert len(m1["files"]["features.raw"]["sha256"]) == 64
    # regression (A1, VER-20261219-003): every listed file's sha/size must match a
    # recomputation — and manifest.json must NOT be self-hashed (circular/stale).
    for name in m1["files"]:
        p = tmp_path / "A" / name
        assert name != "manifest.json"
        assert p.exists()
        assert m1["files"][name]["sha256"] == dd._sha256(p)
        assert m1["files"][name]["size_bytes"] == p.stat().st_size
    assert "manifest.json" not in m1["files"]
    joined = " ".join(m1["caveats"]).lower()
    assert "fill" in joined and "dividend" in joined
    assert m1["schema"]["index_columns"] == ["secid", "day", "hour",
                                             "slot_row", "name_col", "split"]


def test_qa_report_structure(tmp_path, mnpanel):
    ff, targets, split, _, _ = _write_cache(tmp_path, mnpanel)
    qa = dd.qa_report(ff, targets, mnpanel[0], split)
    assert set(qa["nan_fraction_by_split"]) == {"train", "val"}
    for name in ff.columns:
        assert name in qa["nan_fraction_by_split"]["train"]
        assert name in qa["outliers_mad6"]
    assert 0.0 <= qa["coverage"]["sector"]["names_share"] <= 1.0
    assert qa["n_obs"] == len(ff)
    for name in dd.TARGET_NAMES:
        assert name in qa["target_nan_share"]


def test_cache_and_qa_need_no_feature_module(tmp_path, mnpanel):
    """Full D2 dataset pipeline works with a stubbed frame — no hg_d2_features."""
    panel, ent, h = mnpanel
    ff = _feature_frame(panel, h, feats={"ret_1h": 0.002})
    targets = dd.build_targets(panel, ent)
    split = dd.split_labels(panel)
    man = dd.write_tensor_cache(tmp_path, ff, targets, panel, split,
                                feature_names=["ret_1h"],
                                target_names=dd.TARGET_NAMES, params={})
    assert (tmp_path / "features.raw").exists()
    assert (tmp_path / "index.parquet").exists()
    assert man["shape"]["features"] == [len(ff), 1]
    qa = dd.qa_report(ff, targets, panel, split)
    assert qa["n_obs"] == len(ff)
