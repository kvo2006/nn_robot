"""Synthetic tests for ``scripts/reachability.py`` (W0.3 22-cell grid, T-20261203-05).

No network / no tokens / no frozen data / no GPU. The module is loaded straight
from the script file (``scripts/`` is not a package) and exercised on tiny
synthetic label/front/feature frames so the grid arithmetic, threshold-on-search
rule, cost-attach path, permutation p-values, max-cell null, throughput formula,
NaN handling and segment split are pinned without touching real artifacts.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nn_robot.backtest.costs import CostsConfig, CostModel

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "reachability.py"

_rc = None  # module cache


def rc() -> "module":
    global _rc
    if _rc is None:
        spec = importlib.util.spec_from_file_location(
            "reachability_under_test", SCRIPT)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _rc = mod
    return _rc


def _non_cost_ok() -> CostModel:
    # Notional basis -> go_ratios unused; hermetic unit test (no YAML).
    return CostModel(CostsConfig())


def _make_synthetic(tmp_path: Path, *, n_days: int = 60,
                    seed: int = 7) -> tuple[pd.DataFrame, pd.DataFrame, Path]:
    """Synthetic labels + front + f3 parquet over ``n_days`` trade days, three
    contracts (Si/CR/PT families). Some rows get a near-SL (not cost-ok); a few
    carry_rank values are NaN to exercise the NaN path."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2025-01-06", periods=n_days)
    names = [("SiH0", "Si"), ("CRH0", "CR"), ("PTH0", "PT")]
    rows = []
    for d_i, day in enumerate(days):
        for cid, asset in names:
            near = (d_i % 5 == 3)                      # a ~20% near-SL share
            rows.append({
                "day": day, "contract_id": cid,
                "entry": 100.0, "sl": 99.0 if near else 90.0,
                "y": int(rng.random() < 0.42), "side": 1,
            })
    labels = pd.DataFrame(rows)
    # F3 parquet carries the PIT features; labels themselves do NOT (so the
    # {contract_id, day} merge brings the features in with plain column names,
    # exactly like the canonical labels -- F3 label-meta is never used).
    n = len(labels)
    f3 = labels[["contract_id", "day"]].copy()
    rng2 = np.random.default_rng(seed + 1)
    f3["x_vol_percentile_252"] = rng2.random(n) * 100.0
    f3["carry_rank"] = rng2.random(n)
    f3["days_to_expiry"] = rng2.integers(1, 60, n).astype(float)
    f3.loc[::7, "carry_rank"] = np.nan               # NaN rows
    f3_path = tmp_path / "f3.parquet"
    f3.to_parquet(f3_path, index=False)
    front = pd.DataFrame({"day": days.repeat(3),
                          "secid": [n[0] for n in names] * n_days,
                          "asset": [n[1] for n in names] * n_days})
    return labels, front, f3_path


def _families() -> dict[str, tuple[float, float]]:
    return {"Si": (1.0, 2.0), "CR": (1000.0, 0.5), "PT": (82.0, 14.0),
            "MMI": (1.0, 0.3), "NA": (0.8, 4.0)}


def test_grid_is_exactly_22_cells() -> None:
    """The pre-registered grid = 1 pop + 6 quant (3 features x lo/hi) + 15
    families; ids are stable and the grid is not extended."""
    df = pd.DataFrame({"asset": ["Si"] * 4,
                       "x_vol_percentile_252": [1.0, 2.0, 3.0, 4.0],
                       "carry_rank": [1.0, 2.0, 3.0, np.nan],
                       "days_to_expiry": [1.0, 2.0, 3.0, 4.0]})
    thr = {c: 2.5 for c in rc().QUANT_FEATURES}
    cells = rc().build_cells(df, thr)
    assert len(cells) == 22
    ids = [c["id"] for c in cells]
    assert ids[0] == "pop"
    assert set(ids[1:7]) == {"x_vol_percentile_252_lo",
                             "x_vol_percentile_252_hi",
                             "carry_rank_lo", "carry_rank_hi",
                             "days_to_expiry_lo", "days_to_expiry_hi"}
    assert [c["id"] for c in cells[7:]] == [
        f"family_{f}" for f in rc().FAMILIES_15]
    assert len(rc().FAMILIES_15) == 15


def test_cell_masks_match_counts() -> None:
    """For every cell, sum(mask) equals the number of matching rows."""
    df = pd.DataFrame({"asset": ["Si", "Si", "CR", "CR", "MMI"],
                       "x_vol_percentile_252": [1.0, np.nan, 3.0, 4.0, 5.0],
                       "carry_rank": [0.1, 0.2, np.nan, 0.4, 0.5],
                       "days_to_expiry": [1.0, 2.0, 3.0, 4.0, 5.0]})
    thr = {c: 2.5 for c in rc().QUANT_FEATURES}
    cells = rc().build_cells(df, thr)
    for cell in cells:
        if cell["type"] == "pop":
            assert int(cell["mask"].sum()) == 5
        elif cell["type"] == "quant":
            col = cell["feature"]
            v = df[col].dropna()
            expect = int((v <= thr[col]).sum()) if cell["rel"] == "lo" else \
                int((v > thr[col]).sum())
            assert int(cell["mask"].sum()) == expect
        else:
            assert int(cell["mask"].sum()) == int(
                (df["asset"] == cell["family"]).sum())
    # NaN feature rows appear in pop/family but in neither quant side.
    xvol_lo = cells[1]["mask"]; xvol_hi = cells[2]["mask"]
    assert not (xvol_lo | xvol_hi)[1]          # NaN row 1 excluded from quant
    assert xvol_lo[0] != xvol_hi[0]            # row 0 falls in exactly one side


def test_thresholds_from_search_half_only() -> None:
    """quant_thresholds must use ONLY the search rows: the search median differs
    from the full-frame median -> threshold equals the search median."""
    df = pd.DataFrame({"x_vol_percentile_252": [10, 20, 30, 40, 50, 100, 200,
                                                1000],
                       "carry_rank": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
                       "days_to_expiry": [1, 2, 3, 4, 5, 6, 7, 8]})
    search = np.array([True, True, True, True, True, False, False, False])
    thr = rc().quant_thresholds(df, search)
    assert thr["x_vol_percentile_252"] == pytest.approx(30.0)   # median of 5 search rows
    assert thr["x_vol_percentile_252"] != pytest.approx(float(df["x_vol_percentile_252"].median()))
    assert thr["carry_rank"] == pytest.approx(0.3)


def test_cost_attach_path_with_mocked_families(tmp_path) -> None:
    """attach_cost adds c_R/c_R_cash/cost_ok + asset; a near-SL row is NOT
    cost-ok (c_R > max_cost_r 0.10), a far-SL row is."""
    labels = pd.DataFrame({
        "contract_id": ["SiH0", "SiH0"],
        "entry": [100.0, 100.0],
        "sl": [99.9, 90.0],            # near-SL -> cost bad; far-SL -> ok
        "y": [1, 0], "side": [1, 1], "day": pd.to_datetime(["2025-01-06", "2025-01-07"]),
    })
    front = pd.DataFrame({"secid": ["SiH0"], "asset": ["Si"]})
    out = rc().attach_cost(labels, front, {"Si": (1.0, 0.0)}, {},
                           _non_cost_ok())
    assert "c_R" in out and "c_R_cash" in out and "cost_ok" in out
    assert list(out["asset"]) == ["Si", "Si"]
    assert not out.loc[0, "cost_ok"]
    assert out.loc[1, "cost_ok"]
    assert out.loc[1, "c_R"] <= 0.10


def test_perm_p_bounds() -> None:
    """_p_from_null is in [0,1] on a finite null column; None for all-NaN /
    obs None."""
    p = rc()._p_from_null(np.array([0.4, 0.5, 0.6, 0.7, 0.8]), 0.75, n_perm=50)
    assert p is not None and 0.0 <= p <= 1.0
    assert rc()._p_from_null(np.array([np.nan] * 5), 0.5, n_perm=50) is None
    assert rc()._p_from_null(np.array([0.5, 0.6, 0.7]), None, n_perm=50) is None
    # obs well above the null -> the +1 pseudocount keeps a tiny p > 0
    p_small = rc()._p_from_null(np.repeat(0.3, 200), 0.9, n_perm=999)
    assert p_small is not None and p_small <= 0.01


def test_shared_null_is_non_degenerate() -> None:
    """The shared-relabeling null must vary: a cell's base_cost_ok differs
    across relabelings (the naive within-cell null was constant)."""
    rng = np.random.default_rng(0)
    df = pd.DataFrame({
        "asset": ["Si"] * 30,
        "cost_ok": [True] * 30,
        "y": [1.0, 0.0] * 15,
        "x_vol_percentile_252": np.linspace(0, 100, 30),
        "carry_rank": np.linspace(0, 1, 30),
        "days_to_expiry": np.linspace(1, 60, 30),
    })
    cells = [{"id": "pop", "type": "pop",
              "mask": np.ones(len(df), bool)},
             {"id": "split", "type": "quant", "feature": "x_vol_percentile_252",
              "rel": "lo", "threshold": 50.0,
              "mask": df["x_vol_percentile_252"] <= 50.0}]
    seg = np.ones(len(df), bool)
    null = rc().shared_null(df, cells, seg, rng, n_perm=200)
    assert null["null_base"].shape == (200, 2)
    assert null["n_pool"] == 30
    # the pop cell spans the whole pool -> its null base is exactly the pool mean
    assert np.allclose(null["null_base"][:, 0], null["pool_mean"])
    # but a proper subset cell varies around the pool mean (non-degenerate null)
    assert len(set(round(v, 12) for v in null["null_base"][:, 1])) > 1
    assert np.nanstd(null["null_base"][:, 1]) > 0.0
    assert abs(float(null["null_base"][:, 1].mean()) - null["pool_mean"]) < 0.1


def test_cell_metrics_throughput_formula() -> None:
    """throughput == n_cost_ok / (n_days / 21); lift divides by the global base;
    p(perm) read from the null column."""
    df = pd.DataFrame({
        "asset": ["Si", "Si", "Si"],
        "y": [1, 1, 0],
        "cost_ok": [True, True, True],
        "x_vol_percentile_252": [1.0, 2.0, 3.0],
        "carry_rank": [0.1, 0.2, 0.3],
        "days_to_expiry": [1.0, 2.0, 3.0],
    })
    cell = {"id": "pop", "type": "pop",
            "mask": np.ones(len(df), bool)}
    null_col = np.array([0.4, 0.5, 0.66, 0.7, 0.8])
    m = rc().cell_metrics(df, cell, np.ones(len(df), bool), n_days=21,
                          global_base=0.5, null_col=null_col)
    assert m["n"] == 3 and m["n_cost_ok"] == 3
    assert m["base_cost_ok"] == pytest.approx(2 / 3)
    assert m["throughput"] == pytest.approx(3 / (21 / 21.0))   # n_ok/(n_days/21)
    assert m["lift"] == pytest.approx((2 / 3) / 0.5)
    assert 0.0 <= m["p_perm"] <= 1.0
    assert m["p_perm"] == pytest.approx(rc()._p_from_null(null_col, 2 / 3))
    # empty cell -> base/p None
    m0 = rc().cell_metrics(df, cell, np.zeros(len(df), bool), n_days=21,
                           global_base=0.5, null_col=null_col)
    assert m0["n"] == 0 and m0["base_cost_ok"] is None and m0["p_perm"] is None


def test_max_cell_null_returns_distribution(tmp_path) -> None:
    """max_cell_null from the shared matrix: n_perm-length distribution, observed
    max and an empirical p in (0, 1]."""
    labels, front, f3_path = _make_synthetic(tmp_path, n_days=60)
    df = rc().merge_f3(labels, f3_path)
    df = rc().attach_cost(df, front, _families(), {}, _non_cost_ok())
    thr = {c: float(df[c].median()) for c in rc().QUANT_FEATURES}
    cells = rc().build_cells(df, thr)
    search = np.arange(len(df)) < len(df) // 2
    rng = np.random.default_rng(123)
    null = rc().shared_null(df, cells, search, rng, n_perm=30)
    mets = [rc().cell_metrics(df, c, search, n_days=21, global_base=None,
                              null_col=null["null_base"][:, j])
            for j, c in enumerate(cells)]
    mcn = rc().max_cell_null(
        null["null_base"], [m["base_cost_ok"] for m in mets], n_perm=30)
    assert len(mcn["null_max"]) == 30
    assert np.isfinite(mcn["null_max"]).all()
    assert mcn["observed_max"] is not None and mcn["observed_max"] <= 1.0
    assert 0.0 < mcn["emp_p"] <= 1.0
    assert mcn["quantiles"]["0.50"] <= mcn["quantiles"]["0.99"]
    # search pool has >=2 cost-ok rows -> non-degenerate std
    assert mcn["std"] > 0.0


def test_segment_split_correctness() -> None:
    """search/confirm/test are disjoint and cover every row; search = first half
    of train by day, confirm = 2nd half train + val."""
    days = pd.bdate_range("2025-01-06", periods=60)
    df = pd.DataFrame({
        "day": np.repeat(days.to_numpy(), 2),
        "contract_id": ["SiH0", "CRH0"] * 60,
    })
    n_train, n_val = 42, 9
    masks = rc().segment_masks(df, days.to_numpy(), n_train, n_val)
    assert masks["n_days"] == {"search": 21, "confirm": 30, "test": 9}
    s, c, t = masks["search"], masks["confirm"], masks["test"]
    assert int((s | c | t).sum()) == len(df)
    assert int((s & c).sum()) == 0 and int((s & t).sum()) == 0 \
        and int((c & t).sum()) == 0
    # 60 days -> rows per day=2; search=21 days=42 rows; confirm=30 days=60 rows.
    assert int(s.sum()) == 42 and int(c.sum()) == 60 and int(t.sum()) == 18
    # confirm day ranks live in [21, 51); test in [51, 60).
    day_rank = np.searchsorted(np.unique(df["day"].to_numpy()),
                               df["day"].to_numpy())
    assert (c == ((day_rank >= 21) & (day_rank < 51))).all()
    assert (t == (day_rank >= 51)).all()


def test_merge_f3_is_1to1_but_rejects_left_only(tmp_path) -> None:
    """Labels-to-F3 merge on (contract_id, day) is 1:1; a missing F3 row fails."""
    labels, front, f3_path = _make_synthetic(tmp_path, n_days=60)
    merged = rc().merge_f3(labels, f3_path)
    assert len(merged) == len(labels)
    assert set(merged.columns) >= set(rc().F3_KEYS + ["y", "entry", "sl"])
    # Drop one F3 row -> the merge must raise ValueError (expect 0 left_only).
    f3 = pd.read_parquet(f3_path)
    bad = f3.iloc[:-1].to_parquet(tmp_path / "f3_bad.parquet", index=False)
    with pytest.raises(ValueError, match="not in F3"):
        rc().merge_f3(labels, tmp_path / "f3_bad.parquet")


def test_nan_rows_excluded_from_quant_but_in_pop(tmp_path) -> None:
    """NaN feature rows stay in pop/family cells; x_vol/carry cells exclude them."""
    labels, front, f3_path = _make_synthetic(tmp_path, n_days=60)
    df = rc().merge_f3(labels, f3_path)
    df = rc().attach_cost(df, front, _families(), {}, _non_cost_ok())
    thr = rc().quant_thresholds(df, np.ones(len(df), bool))
    cells = rc().build_cells(df, thr)
    pop = cells[0]["mask"]
    xvol = cells[1]["mask"] | cells[2]["mask"]
    carry = cells[3]["mask"] | cells[4]["mask"]
    # Every NaN-carry row appears in pop and in no carry quant cell.
    nan_rows = df["carry_rank"].isna().to_numpy()
    assert int(nan_rows.sum()) > 0
    assert (pop[nan_rows]).all()
    assert not (carry[nan_rows]).any()
    assert xvol.sum() == int(df["x_vol_percentile_252"].notna().sum())


def test_run_screen_deterministic_byte_identity(tmp_path) -> None:
    """run_screen with the same seed/n_perm produces byte-identical json (the
    W0.3 A1 rerun guarantee)."""
    labels, front, f3_path = _make_synthetic(tmp_path, n_days=90)
    cm = _non_cost_ok()
    families = _families()
    r1 = rc().run_screen(labels, f3_path, front, families, {}, cm,
                         seed=20261203, n_perm=25)
    r2 = rc().run_screen(labels, f3_path, front, families, {}, cm,
                         seed=20261203, n_perm=25)
    assert json.dumps(r1, sort_keys=True) == json.dumps(r2, sort_keys=True)
    # every cell reports search+confirm with the 22-cell grid
    assert len(r1["cells"]["search"]) == 22
    assert r1["acceptance"] == r2["acceptance"]


def test_acceptance_thresholds() -> None:
    """acceptance picks the max base_cost_ok under n_cost_ok>=300 and
    throughput>=7.5 — and only among cells that satisfy the constraint."""
    mets = [
        {"id": "a", "n_cost_ok": 320, "base_cost_ok": 0.45,
         "throughput": 6.0},
        {"id": "b", "n_cost_ok": 310, "base_cost_ok": 0.60,
         "throughput": 12.0},
        {"id": "c", "n_cost_ok": 250, "base_cost_ok": 0.90,
         "throughput": 20.0},   # too few rows -> must NOT win n300
        {"id": "d", "n_cost_ok": 400, "base_cost_ok": 0.70,
         "throughput": 7.0},    # below throughput bar -> must NOT win thr75
        {"id": "e", "n_cost_ok": 410, "base_cost_ok": 0.80,
         "throughput": 9.0},    # qualifies for both
    ]
    a = rc().acceptance(mets)
    # n300 maximizes base over n_cost_ok>=300: a/b/d/e -> e (0.80).
    assert a["n300"]["cell"] == "e" and a["n300"]["base_cost_ok"] == 0.80
    assert a["n300"]["n_cost_ok"] == 410
    # thr75 maximizes base over throughput>=7.5: b/c/e -> c (0.90), even though
    # c has n<300 (a low-n high-throughout cell is a legitimate thr75 winner).
    assert a["thr75"]["cell"] == "c" and a["thr75"]["base_cost_ok"] == 0.90
    assert a["thr75"]["throughput"] == 20.0
    # all cells failing a constraint -> None
    empty = [{"id": "x", "n_cost_ok": 10, "base_cost_ok": 0.9,
              "throughput": 1.0}]
    ae = rc().acceptance(empty)
    assert ae["n300"] is None and ae["thr75"] is None
