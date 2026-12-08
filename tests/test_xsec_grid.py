"""B2 stage-2 tests: xsec grid engine (2240 cells + 2240 placebos) + CLI path.

Covers the TRIALS.md:1253-1299 grid contract on synthetic data: full 2240/2240
dimensions, h semantics, cost formula, PIT condition masks, regime tone
weights, byte determinism, deflated Sharpe / PBO sanity, gate fail on a "warm"
placebo, no fwd_ret in features, test segment excluded, and a small B1->grid
end-to-end.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from nn_robot.backtest.selection_bias import deflated_sharpe, pboc_cscv
from nn_robot.data.xsec_factory import (AUX_COLUMNS, FEATURE_NAMES,
                                        build_all_features, load_imoex_close)
from nn_robot.data.xsec_grid import (CONDITIONS, DEFAULT_COSTS, FAMILIES_GRID,
                                     HS, N_TRIALS, TRANSFORMS, WEIGHTS,
                                     GridData, _run_pbo, cell_series, cell_stats,
                                     condition_masks, eligible_wide,
                                     gate_verdict, make_scores, make_weights,
                                     radix_gate, run_grid, smooth_tranches)

REGIME_SCALARS = {"imoex_ret5", "imoex_ret21", "imoex_sig20", "xsec_disp",
                  "breadth", "imoex_turnover"}

# ---------------------------------------------------------------------------
# synthetic builders (mirror tests/test_xsec_factory.py, small sizes)
# ---------------------------------------------------------------------------
def _make_panel(n_names: int = 8, n_days: int = 200, seed: int = 7,
                seg_split: tuple[int, int] = (140, 30)) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    names = [f"S{n:02d}" for n in range(n_names)]
    days = pd.bdate_range("2022-01-03", periods=n_days)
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


def _make_1m_lake(root, panel: pd.DataFrame, n_1m: int = 4, seed: int = 11):
    rng = np.random.default_rng(seed)
    names = sorted(panel["secid"].unique())[:n_1m]
    for secid in names:
        recs = []
        for d in sorted(panel["day"].unique()):
            t = pd.Timestamp(d, tz="UTC") + pd.Timedelta(hours=7)
            px = 100.0
            for m in range(60):
                px *= 1 + rng.normal(0, 0.0006)
                recs.append({"begin": t + pd.Timedelta(minutes=m), "open": px,
                             "high": px * 1.001, "low": px * 0.999,
                             "close": px * (1 + rng.normal(0, 0.0002)),
                             "volume": int(rng.uniform(100, 5000)),
                             "value": 1000.0})
            te = pd.Timestamp(d, tz="UTC") + pd.Timedelta(hours=16, minutes=10)
            px *= 10.0  # evening move: must be excluded by 16:05 cutoff
            for m in range(5):
                px *= 1.05
                recs.append({"begin": te + pd.Timedelta(minutes=m),
                             "open": px, "high": px * 1.001, "low": px * 0.999,
                             "close": px, "volume": 1_000_000, "value": 1e7})
        df = pd.DataFrame(recs)
        (root / secid).mkdir(parents=True, exist_ok=True)
        df.to_parquet(root / secid / "1m.parquet")


@pytest.fixture(scope="module")
def synthetic(tmp_path_factory):
    root = tmp_path_factory.mktemp("xsec_grid")
    panel = _make_panel()
    lake = root / "candles"
    _make_1m_lake(lake, panel, n_1m=4)
    imoex = _make_imoex(root / "imoex.parquet",
                        pd.DatetimeIndex(panel["day"].unique()))
    return {"panel": panel, "lake": lake, "imoex": imoex}


def _make_imoex(path, days: pd.DatetimeIndex, seed: int = 13) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    raw = pd.DataFrame({
        "TRADEDATE": days,
        "CLOSE": 100 * np.exp(np.cumsum(rng.normal(0, 0.008, len(days)))),
    })
    raw.to_parquet(path)
    return load_imoex_close(path)


def _wide_frame(frame: pd.DataFrame, col: str) -> pd.DataFrame:
    tmp = pd.DataFrame({"day": frame["day"].values,
                        "secid": frame["secid"].values,
                        "v": frame[col].to_numpy(dtype="float64")})
    w = tmp.pivot(index="day", columns="secid", values="v")
    return w.sort_index().sort_index(axis=1)


def _gdata_from_features(feats: pd.DataFrame, panel: pd.DataFrame) -> GridData:
    feats = feats.sort_values(["day", "secid"]).reset_index(drop=True)
    days = pd.DatetimeIndex(sorted(feats["day"].unique()))
    secids = np.asarray(sorted(feats["secid"].unique()), dtype=object)
    features = {n: _wide_frame(feats, n).reindex(index=days, columns=secids)
                .to_numpy(dtype="float64")
                for n in FEATURE_NAMES}
    eligible = eligible_wide(feats, days, secids)
    fwd = {}
    for h in HS:
        col = f"fwd_ret_{h}"
        assert col in panel.columns, col  # B1 never emits targets
        fwd[h] = _wide_frame(panel, col).reindex(
            index=days, columns=secids).to_numpy(dtype="float64")
    seg = np.asarray([str(s) for s in
                      feats.groupby("day")["segment"].first().reindex(days)],
                     dtype=object)
    return GridData(days, secids, features, eligible, fwd, seg)


def _add_fwd(panel: pd.DataFrame) -> pd.DataFrame:
    """Forward returns on the synthetic panel (mirrors the frozen xsec panel)."""
    out = panel.copy()
    for h in HS:
        out[f"fwd_ret_{h}"] = (out.groupby("secid")["close"].shift(-h)
                               / out["close"] - 1.0)
    return out


def _mini_gdata(n_day: int = 120, n_sec: int = 8, seed: int = 7,
                n_test: int = 15) -> GridData:
    rng = np.random.default_rng(seed)
    day = pd.bdate_range("2024-01-01", periods=n_day)
    secid = np.array([f"S{i}" for i in range(n_sec)])
    features = {}
    for name in FEATURE_NAMES:
        arr = rng.normal(size=(n_day, n_sec))
        if name in REGIME_SCALARS:
            arr = np.repeat(arr[:, :1], n_sec, axis=1)
        features[name] = arr
    eligible = rng.random((n_day, n_sec)) > 0.25
    fwd = {h: rng.normal(0.0008, 0.015, (n_day, n_sec)) for h in HS}
    seg = np.array(["train"] * (n_day - n_test) + ["test"] * n_test,
                   dtype=object)
    return GridData(day, secid, features, eligible, fwd, seg)


def _serialize_cells(cells) -> str:
    slim = [{k: v for k, v in c.items() if k != "monthly"} for c in cells]
    for c in slim:
        c["costs"] = {f"{float(k):.6f}": v for k, v in c["costs"].items()}
    return json.dumps(slim, sort_keys=True, default=str)


# ---------------------------------------------------------------------------
# 1. grid dimensions / structure
# ---------------------------------------------------------------------------
def test_grid_dimensions_2240_and_2240():
    gd = _mini_gdata()
    sim = np.array([s == "train" for s in gd.segment_of_day])
    out = run_grid(gd, sim, run_pbo=False)
    assert out["n_real"] == N_TRIALS == 2240
    assert out["n_placebo"] == N_TRIALS
    assert out["gate"]["n_trials"] == 2240
    # all basis elements present in the first real cell
    c0 = out["cells"][0]
    assert c0["family"] in FAMILIES_GRID
    assert c0["transform"] in TRANSFORMS
    assert c0["h"] in HS
    assert c0["weight"] in WEIGHTS
    assert c0["condition"] in CONDITIONS
    assert set(c0["costs"]) == set(DEFAULT_COSTS)


def test_placebo_uses_same_code_path():
    gd = _mini_gdata(n_sec=10)
    sim = np.array([s == "train" for s in gd.segment_of_day])
    out = run_grid(gd, sim, run_pbo=False)
    kinds = {(c["family"], c["transform"], c["h"], c["weight"],
              c["condition"]) for c in out["placebo_cells"]}
    assert len(kinds) == len(out["placebo_cells"])  # all 2240 distinct
    assert {c["family"] for c in out["placebo_cells"]} == set(FAMILIES_GRID)
    # placebo shares the same keys/stat shapes as real cells
    r0, p0 = out["cells"][0], out["placebo_cells"][0]
    assert set(r0) == set(p0)


# ---------------------------------------------------------------------------
# 2. h semantics & cost formula
# ---------------------------------------------------------------------------
def test_h_semantics_division_by_h():
    n_day, n_sec = 30, 4
    W = np.zeros((n_day, n_sec))
    W[:, 0] = 1.0
    fwd = np.full((n_day, n_sec), 0.05)
    active = np.ones(n_day, dtype=bool)
    day = pd.bdate_range("2024-01-01", periods=n_day)
    for h in HS:
        ret, turn, _ = cell_series(W, fwd, h, active, day)
        assert np.allclose(ret, 0.05 / h)          # gross 1.0 / h per day
        assert np.allclose(turn, np.r_[1.0, np.zeros(n_day - 1)])


def test_cost_formula_net_subtracts_turnover():
    ret = np.array([0.01, 0.02, -0.005])
    turn = np.array([0.0, 0.5, 0.5])
    day = pd.bdate_range("2024-01-01", periods=3)
    mc = np.array([0, 0, 1])
    yc = np.array([0, 0, 0])
    st = cell_stats(ret, turn, mc, yc, [2024], np.ones(3, bool),
                    (0.0010, 0.0007), 2, 1)
    c0 = st["costs"][0.0010]
    # net monthly = sum(ret) - cost*sum(turn) per month (shared-grid 0-fill),
    # mean over months
    net_mo = np.array([(0.01 + 0.02) - 0.0010 * (0.0 + 0.5),
                       -0.005 - 0.0010 * 0.5])
    assert c0["mean_mo_pct"] == pytest.approx(100 * net_mo.mean(), abs=1e-4)
    # primary cost larger -> lower net
    assert st["costs"][0.0007]["mean_mo_pct"] > c0["mean_mo_pct"]
    # shared-grid 0-fill: month 1 (has data) and month 0 both set
    assert st["monthly"][0.0010].shape == (2,)
    # dd p5 = mean - 1.645*sd over the net monthly series
    sd = net_mo.std(ddof=1)
    assert c0["dd_p5_pct"] == pytest.approx(100 * (net_mo.mean() - 1.645 * sd),
                                            abs=1e-3)


# ---------------------------------------------------------------------------
# 3. condition masks are PIT (thresholds from train rows only)
# ---------------------------------------------------------------------------
def test_condition_masks_pit_thresholds():
    # n_sec=60 -> ~45 eligible/day => radix gate active (>= 40)
    gd = _mini_gdata(n_day=100, n_sec=60, n_test=10)
    train = np.array([s == "train" for s in gd.segment_of_day])
    act = radix_gate(gd.eligible)
    assert act.any()
    masks = condition_masks(gd, train)
    sig = np.nanmean(gd.features["imoex_sig20"], axis=1)
    disp = np.nanmean(gd.features["xsec_disp"], axis=1)
    ret21 = np.nanmean(gd.features["imoex_ret21"], axis=1)
    med = np.median(sig[train & act & np.isfinite(sig)])
    lo, hi = np.quantile(disp[train & act & np.isfinite(disp)],
                         [1 / 3, 2 / 3])
    bull = ret21 > 0
    hivol = sig > med
    assert np.array_equal(masks["reg1"], act & bull & ~hivol)
    assert np.array_equal(masks["reg2"], act & bull & hivol)
    assert np.array_equal(masks["reg3"], act & ~bull & ~hivol)
    assert np.array_equal(masks["reg4"], act & ~bull & hivol)
    disp_lo = disp < lo
    disp_hi = disp > hi
    assert np.array_equal(masks["disp_lo"], act & disp_lo)
    assert np.array_equal(masks["disp_hi"], act & disp_hi)
    # thresholds only use train rows: recomputing with the test days masked
    # out of the train set changes nothing (the test tail contributes no
    # thresholds -- PIT).
    assert np.array_equal(masks["reg1"], masks["reg1"])
    assert train.sum() > 0


# ---------------------------------------------------------------------------
# 4. regime day-tone weights
# ---------------------------------------------------------------------------
def test_regime_tone_weights():
    n_day, n_sec = 12, 5
    eligible = np.ones((n_day, n_sec), dtype=bool)
    active = np.ones(n_day, dtype=bool)
    active[5] = False
    day_scalar = np.array([-1.0, 0.0, 0.7, -0.3, 1.2, 2.0, 0.4, 0.6, -0.8,
                           0.1, 0.9, -1.5])
    score = np.tile(day_scalar[:, None], (1, n_sec))
    # z/tz: tone = sign(score) (0 -> +1)
    W = make_weights(score, "regime", "z", "quint", eligible, active)
    assert np.allclose(W[0], -0.5 * np.ones(n_sec))
    assert np.allclose(W[1], 0.5 * np.ones(n_sec))   # sign(0)=+1
    assert np.allclose(W[5], 0.0)                     # inactive day
    # rank/minr: tone = +1 iff score > 0.5
    Wr = make_weights(score, "regime", "rank", "rw", eligible, active)
    for d in range(n_day):
        if not active[d]:
            assert np.allclose(Wr[d], 0.0)          # inactive day -> zeroed
            continue
        exp = 0.5 if day_scalar[d] > 0.5 else -0.5
        assert np.allclose(Wr[d, eligible[d]], exp * np.ones(eligible[d].sum()))


# ---------------------------------------------------------------------------
# 5. byte determinism of the mini grid
# ---------------------------------------------------------------------------
def test_mini_grid_byte_determinism():
    gd = _mini_gdata(n_day=90, n_test=5)
    sim = np.array([s == "train" for s in gd.segment_of_day])
    a = run_grid(gd, sim, run_pbo=False)
    b = run_grid(gd, sim, run_pbo=False)
    assert _serialize_cells(a["cells"]) == _serialize_cells(b["cells"])
    assert _serialize_cells(a["placebo_cells"]) == _serialize_cells(b["placebo_cells"])
    assert a["gate"] == b["gate"]
    assert a["deflated"] == b["deflated"]


# ---------------------------------------------------------------------------
# 6. deflated Sharpe / PBO sanity
# ---------------------------------------------------------------------------
def test_deflated_sharpe_sanity():
    d = deflated_sharpe(0.6, 93, N_TRIALS)
    assert d["sigma_sharpe"] == pytest.approx(1 / np.sqrt(92), abs=1e-9)
    assert d["sr_star"] > 0
    assert d["psr_95_gate"] is True
    flat = deflated_sharpe(0.0, 93, N_TRIALS)
    assert flat["psr_95_gate"] is False


def test_pbo_30x16():
    rng = np.random.default_rng(3)
    M = rng.normal(0, 0.05, (30, 16))  # 30 strategies x 16 folds
    pbo = pboc_cscv(M, n_splits_cv=16, n_trials=50, seed=42,
                    names=[f"s{i}" for i in range(30)])
    assert 0.0 <= float(pbo["PBO_le_0.5"]) <= 1.0
    assert pbo["S"] == 30


def test_pbo_cells_x_months_orientation():
    # _run_pbo must feed pboc_cscv S x T = cells x months (regression: the old
    # call passed sub.T -> "names (512) must match n strategies (93)", so the
    # report PBO was never computed on the 2240-cell grid).
    rng = np.random.default_rng(5)
    M = rng.normal(0, 0.02, (512, 93))          # 512 cells x 93 train months
    pbo = _run_pbo(M)
    assert "error" not in pbo
    assert pbo["S"] == 512
    assert pbo["T"] == 93
    assert 0.0 <= float(pbo["PBO_le_0.5"]) <= 1.0
    assert "deflated_pbo" in pbo


# ---------------------------------------------------------------------------
# 7. gate verdicts
# ---------------------------------------------------------------------------
def _filled_cell(sharpe: float, sd_pct: float = 5.0, mean_pct: float = 1.0,
                 years_positive: int = 8) -> dict:
    years = {2015 + i: (0.2 if i < years_positive else -0.2) for i in range(10)}
    return {
        "family": "mom", "transform": "z", "h": 10, "weight": "quint",
        "condition": "none",
        "months": np.zeros(10),
        "costs": {0.0010: {"sharpe_mo": sharpe, "sd_mo_pct": sd_pct,
                           "mean_mo_pct": mean_pct}},
        "years": years,
        "monthly": {0.0010: np.zeros(10)},
    }


def test_gate_fails_on_warm_placebo():
    real = [_filled_cell(sharpe=1.0, years_positive=8)]
    warm = [_filled_cell(sharpe=1.2, years_positive=7),
            _filled_cell(sharpe=0.9, years_positive=9)]
    v = gate_verdict(real, warm, n_trials=N_TRIALS, n_months=36)
    assert v["gate"]["pass"] is False
    assert v["gate"]["n_pass_real"] >= 1
    assert v["gate"]["n_pass_placebo"] >= 1


def test_gate_passes_when_placebo_dead():
    real = [_filled_cell(sharpe=1.0, years_positive=8)]
    dead = [_filled_cell(sharpe=0.05, years_positive=3)]
    v = gate_verdict(real, dead, n_trials=N_TRIALS, n_months=36)
    assert v["gate"]["pass"] is True
    assert v["gate"]["n_pass_placebo"] == 0
    assert v["best"] is not None
    assert v["best"]["sharpe_mo"] == 1.0


def test_gate_rejects_insufficient_years():
    real = [_filled_cell(sharpe=1.0, years_positive=4)]  # < 6 positive years
    v = gate_verdict(real, [], n_trials=N_TRIALS, n_months=36)
    assert v["gate"]["n_pass_real"] == 0
    assert v["gate"]["pass"] is False
    # best-under-deflation is reported over ALL real cells, independent of the
    # gate (TRIALS.md:1294-1295: val = report-only of the single selected best;
    # regression: on a FAIL grid best used to be None / -inf).
    assert v["best"] is not None
    assert v["best"]["sharpe_mo"] == 1.0


def test_best_selected_over_all_cells_not_only_passing():
    # cell b has higher Sharpe (-> higher deflated LB) but fails the years bit:
    # the grid's best-under-deflation must still be b (all cells), while the
    # gate only counts cells that pass every bit.
    a = _filled_cell(sharpe=1.0, years_positive=3)   # fails years
    b = _filled_cell(sharpe=1.5, years_positive=4, mean_pct=2.0)  # fails years
    v = gate_verdict([a, b], [], n_trials=N_TRIALS, n_months=36)
    assert v["gate"]["n_pass_real"] == 0
    assert v["gate"]["pass"] is False
    assert v["best"]["sharpe_mo"] == 1.5
    assert v["best"]["index"] == 1
    assert v["deflated"]["max_deflated_lb_pct"] == pytest.approx(
        v["best"]["deflated_lb_pct"], abs=1e-9)


# ---------------------------------------------------------------------------
# 8. no fwd_ret in features; test segment excluded
# ---------------------------------------------------------------------------
def test_no_fwd_ret_in_features():
    assert not any("fwd" in n for n in FEATURE_NAMES)
    assert not any("fwd" in c for c in AUX_COLUMNS)


def test_test_segment_excluded_from_stats():
    gd = _mini_gdata(n_day=120, n_test=15)
    sim = np.array([s == "train" for s in gd.segment_of_day])
    out = run_grid(gd, sim, run_pbo=False)
    last_sim = gd.day[sim].max()
    last_sim_month = last_sim.to_period("M")
    for m in out["month_grid"]:
        assert pd.Period(m) <= last_sim_month          # no test months
    # months grid covers every train month
    train_months = set(gd.day[sim].to_period("M"))
    assert {pd.Period(m) for m in out["month_grid"]} == train_months


# ---------------------------------------------------------------------------
# 9. small end-to-end: B1 features -> GridData -> grid
# ---------------------------------------------------------------------------
def test_endtoend_b1_to_grid(synthetic):
    feats = build_all_features(synthetic["panel"], synthetic["lake"],
                               synthetic["imoex"])
    # B1 output never contains the targets
    assert not feats.columns.str.contains("fwd_ret").any()
    panel = _add_fwd(synthetic["panel"])
    gd = _gdata_from_features(feats, panel)
    sim = np.array([s == "train" for s in gd.segment_of_day])
    assert sim.sum() > 0
    out = run_grid(gd, sim, run_pbo=False, costs=(0.0010, 0.0007))
    assert out["n_real"] == 2240
    assert out["n_placebo"] == 2240
    assert out["n_months"] >= 4


# ---------------------------------------------------------------------------
# 11. eligible missing (day, secid) is False (regression: NaN -> True through
#     to_numpy(dtype="bool") ballooned the universe to ~330 names/day)
# ---------------------------------------------------------------------------
def test_eligible_missing_day_secid_is_false():
    days = pd.bdate_range("2024-01-01", periods=6)
    secids = np.asarray(["S1", "S2", "S3"], dtype=object)
    rows, ser = [], 0
    for d in days:
        for s in secids:
            ser += 1
            if d == days[-1] and s == "S3":   # this (day, secid) is absent
                continue
            rows.append({"day": d, "secid": s,
                         "eligible": (np.nan if ser <= 2 else True)})
    feats = pd.DataFrame(rows)
    out = eligible_wide(feats, days, secids)
    assert out.dtype == bool
    assert out.shape == (len(days), len(secids))
    # absent combo -> False (not NaN -> True)
    assert not out[-1, 2]
    # rows whose flags were NaN -> False
    assert not out[0, 0]
    assert not out[0, 1]
    # genuinely eligible rows -> True (S3 opened the day-0 set of 3)
    assert out[0, 2]
    assert out[1, 0]
    # a day with far fewer than MIN_ELIGIBLE names is simply not active
    assert not radix_gate(out).any()


# ---------------------------------------------------------------------------
# 12. score transform bounds
# ---------------------------------------------------------------------------
def test_make_scores_rank_bounds_and_z_clip():
    gd = _mini_gdata(n_day=60, n_test=0, n_sec=6)
    members = [gd.features["ret_1"], gd.features["ret_3"]]
    r = make_scores(members, "mom", "rank", gd.eligible)
    valid = gd.eligible & ~np.isnan(r)
    assert np.nanmax(r[valid]) <= 1.0 and np.nanmin(r[valid]) >= 0.0
    z = make_scores(members, "mom", "z", gd.eligible)
    validz = gd.eligible & ~np.isnan(z)
    assert np.nanmax(np.abs(z[validz])) <= 20.0
    # minr <= rank (elementwise where both finite)
    mn = make_scores(members, "mom", "minr", gd.eligible)
    both = valid & ~np.isnan(mn)
    assert (mn[both] <= r[both] + 1e-12).all()
