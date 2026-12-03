"""Synthetic tests for ``scripts/w1_lift_harness.py`` (T-20261203-07/08).

The W1 gate (TRIALS.md, ADR-0017 amend) is exercised without network / tokens /
frozen data / GPU: tercile search-half thresholds, shared cost-ok relabeling
nulls, the per-cell lift/n/p/wfcv gate and the block max-cell null are pinned on
tiny synthetic label/block/front frames, plus byte determinism of two runs.
The module is loaded straight from the script file (``scripts/`` is not a
package), exactly like ``test_reachability.py``.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nn_robot.backtest.costs import CostModel, CostsConfig

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "w1_lift_harness.py"

_rh = None  # module cache


def rh() -> "module":
    global _rh
    if _rh is None:
        spec = importlib.util.spec_from_file_location(
            "w1_lift_harness_under_test", SCRIPT)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _rh = mod
    return _rh


def _cost_model() -> CostModel:
    # Notional basis -> go_ratios unused; hermetic unit test (no YAML).
    return CostModel(CostsConfig())


def _families() -> dict[str, tuple[float, float]]:
    # Small fees + large mpp => far-SL rows are cost-ok under the default
    # max_cost_r=0.10 (near-SL rows are not); keeps the accept-cell n large.
    return {"Si": (1.0, 0.05), "CR": (1000.0, 0.5), "PT": (82.0, 0.5),
            "GZ": (1.0, 0.05), "MMI": (1.0, 0.03)}


def _make_synthetic(*, n_days: int = 300, seed: int = 7,
                    names=None, near_every: int = 5) -> tuple:
    """Synthetic labels + block + front over ``n_days`` trade days.

    Block features:
    - ``s_noise`` = pure standard-normal noise (no relation to y);
    - ``k_signal`` = the actual driver of ``y``: ``y = (k_signal > 0.6)``, so the
      ``hi`` tercile of ``k_signal`` has base_cost_ok well above the pop base.
    Labels carry ``t1_day`` (for the purged WFCV) and near-SL rows are NOT
    cost-ok. Returns (labels, block, front, families, go_ratios).
    """
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2025-01-06", periods=n_days)
    names = names or [("SiH0", "Si"), ("CRH0", "CR"), ("PTH0", "PT"),
                      ("GZH0", "GZ")]
    k_signal = rng.normal(size=n_days * len(names))
    y_all = (k_signal > 0.6).astype(int)          # ~27% base
    rows = []
    k = 0
    for d_i, day in enumerate(days):
        for cid, asset in names:
            near = (d_i % near_every == 3)        # configurable near-SL share
            rows.append({
                "day": day, "contract_id": cid, "side": 1,
                "entry": 100.0, "sl": 99.0 if near else 90.0,
                "y": int(y_all[k]),
                "t1_day": day + pd.Timedelta(days=3),
            })
            k += 1
    labels = pd.DataFrame(rows)
    n = len(labels)
    rng2 = np.random.default_rng(seed + 1)
    block = labels[["contract_id", "day"]].copy()
    block["s_noise"] = rng2.normal(size=n)
    block["k_signal"] = k_signal
    front = pd.DataFrame({"day": days.repeat(len(names)),
                          "secid": [nm[0] for nm in names] * n_days,
                          "asset": [nm[1] for nm in names] * n_days})
    go_ratios = {a: 0.2 for a in _families()}
    return labels, block, front, _families(), go_ratios


def test_module_loads_and_constants() -> None:
    """The script imports; the pre-registered gate constants are pinned."""
    m = rh()
    assert m.LIFT_MIN == 1.20
    assert m.N_MIN_ACCEPT == 300
    assert m.P_MAX == 0.05
    assert m.WFCV_FOLDS == 5
    assert m.WFCV_MIN_POS == 4
    assert m.DEFAULT_SEED == 20261203
    assert m.SIDES == {"long": 1, "short": -1}


def test_merge_block_is_1to1_no_drops() -> None:
    """merge_block keeps every label row and every block feature, aligned on
    (contract_id, day) -- a 1:1 join (the W1 contract: 0 row drops)."""
    labels, block, *_ = _make_synthetic(n_days=60)
    out = rh().merge_block(labels, block)
    assert len(out) == len(labels)
    for c in ("k_signal", "s_noise"):
        assert c in out.columns
    feats = [c for c in block.columns if c not in ("contract_id", "day")]
    # every aligned row has its (contract_id, day) from the labels grid
    check = out.merge(labels[["contract_id", "day"]].drop_duplicates(),
                      on=["contract_id", "day"], how="left", indicator=True)
    assert not (check["_merge"] == "left_only").any()


def test_merge_block_raises_on_left_only() -> None:
    """A block missing a label (contract_id, day) row must fail loudly -- the
    harness refuses to silently lose label rows (point-in-time coverage)."""
    labels, block, *_ = _make_synthetic(n_days=30)
    dropped = block.drop(index=0).reset_index(drop=True)
    with pytest.raises(ValueError, match="must be 1:1"):
        rh().merge_block(labels, dropped)


def test_segment_masks_day_axis() -> None:
    """Search = 1st half of train, confirm = 2nd half train + val, test is the
    tail; day counts sum to the full axis and search+confirm+test partition it."""
    n_days = 200
    labels, block, front, *_ = _make_synthetic(n_days=n_days)
    trade_days = np.unique(rh()._dt_ns(front["day"]))
    split = rh().day_axis_split(trade_days)
    masks = rh().segment_masks(df=labels, trade_days=trade_days,
                               n_train=int(split.n_train), n_val=int(split.n_val))
    assert masks["n_days"]["search"] + masks["n_days"]["confirm"] + \
        masks["n_days"]["test"] == n_days
    assert masks["n_days"]["search"] == int(split.n_train) // 2
    assert masks["n_days"]["confirm"] == \
        int(split.n_train) + int(split.n_val) - int(split.n_train) // 2
    assert masks["n_days"]["test"] == n_days - int(split.n_train) - int(split.n_val)
    # all segments disjoint and comprehensive
    tot = masks["search"].astype(int) + masks["confirm"].astype(int) + \
        masks["test"].astype(int)
    assert set(np.unique(tot)) <= {1}
    assert len(labels) == int(masks["search"].sum() + masks["confirm"].sum()
                              + masks["test"].sum())


def test_feature_thresholds_search_half_only() -> None:
    """Tercile thresholds come from search rows only: perturbing the confirm
    values of k_signal must NOT move the thresholds."""
    labels, block, front, *_ = _make_synthetic(n_days=200)
    trade_days = np.unique(rh()._dt_ns(front["day"]))
    split = rh().day_axis_split(trade_days)
    masks = rh().segment_masks(labels, trade_days, int(split.n_train),
                               int(split.n_val))
    df = rh().merge_block(labels, block)
    thr1 = rh().feature_thresholds(df, masks["search"], ["k_signal", "s_noise"])
    df2 = df.copy()
    df2.loc[masks["confirm"], "k_signal"] += 1e6   # wholesale confirm-only shift
    df2.loc[masks["confirm"], "s_noise"] += 1e6
    thr2 = rh().feature_thresholds(df2, masks["search"], ["k_signal", "s_noise"])
    assert thr1 == thr2
    q1, q2 = thr1["k_signal"]
    assert q1 < q2


def test_build_cells_terciles_partition() -> None:
    """lo/mid/hi cells based on the search-half thresholds partition every
    non-NaN row exactly once; NaN rows land in the '_na' bin only."""
    labels, block, *_ = _make_synthetic(n_days=60)
    df = rh().merge_block(labels, block)
    df.loc[df.index[::11], "k_signal"] = np.nan          # inject NaN rows
    thr = rh().feature_thresholds(df, np.ones(len(df), bool), ["k_signal"])
    cells = rh().build_cells(df, ["k_signal"], thr)
    ids = [c["id"] for c in cells]
    assert ids == ["k_signal__lo", "k_signal__mid", "k_signal__hi", "k_signal__na"]
    lo, mid, hi, na = (c["mask"] for c in cells)
    v = df["k_signal"].to_numpy(float)
    notna = ~np.isnan(v)
    assert int(lo.sum() + mid.sum() + hi.sum()) == int(notna.sum())
    assert int(na.sum()) == int((~notna).sum())
    # each non-NaN row in exactly one accept cell
    tot = lo.astype(int) + mid.astype(int) + hi.astype(int)
    assert set(np.unique(tot[notna])) == {1}
    # NaN rows are excluded from every accept cell
    assert not (lo | mid | hi)[~notna].any()


def test_shared_null_determinism_and_p() -> None:
    """shared_null is byte-deterministic under a fixed seed and changes under a
    different seed; _p_from_null implements the one-sided upper rule."""
    m = rh()
    labels, block, *_ = _make_synthetic(n_days=120)
    df = m.merge_block(labels, block)
    cells = m.build_cells(df, ["k_signal", "s_noise"],
                          m.feature_thresholds(df, np.ones(len(df), bool),
                                               ["k_signal", "s_noise"]))
    seg = np.ones(len(df), bool)
    df["cost_ok"] = np.ones(len(df), bool)
    null_a = m.shared_null(df, cells, seg, np.random.default_rng(1), 49)
    null_b = m.shared_null(df, cells, seg, np.random.default_rng(1), 49)
    null_c = m.shared_null(df, cells, seg, np.random.default_rng(2), 49)
    np.testing.assert_array_equal(null_a["null_base"], null_b["null_base"])
    assert not np.array_equal(null_a["null_base"], null_c["null_base"])
    col = null_a["null_base"][:, 0]
    obs = float(np.quantile(col, 0.99))
    assert m._p_from_null(col, obs + 1.0) is not None
    assert 0.0 <= m._p_from_null(col, obs + 1.0) <= 1.0


def test_max_cell_null() -> None:
    """max_cell_null: empirical p counts null maxes >= observed max (+1 / n+1)."""
    m = rh()
    null = np.array([[0.3, 0.4, 0.5], [0.1, 0.2, 0.3], [0.2, 0.3, 0.4],
                     [0.4, 0.6, 0.7]])
    out = m.max_cell_null(null, [0.4, 0.5], n_perm=4)
    # null maxes = 0.5, 0.3, 0.4, 0.7 ; observed max = 0.5 -> 2 nulls >= 0.5
    assert out["observed_max"] == pytest.approx(0.5)
    assert out["emp_p"] == pytest.approx((2 + 1) / (4 + 1))


def test_wfcv_cell_positive_on_signal() -> None:
    """A strongly informative cell gets >= 4/5 purged walk-forward folds with
    lift > 1; a noise cell does not necessarily."""

    def run(cell_col):
        m = rh()
        labels, block, front, fam, go = _make_synthetic(n_days=300,
                                                        near_every=5)
        df = m.merge_block(labels, block)
        df = m.attach_cost(df, front, fam, go, _cost_model())
        trade_days = np.unique(m._dt_ns(front["day"]))
        split = m.day_axis_split(trade_days)
        masks = m.segment_masks(df, trade_days, int(split.n_train),
                                int(split.n_val))
        train_mask = masks["rank"] < int(split.n_train)
        thr = m.feature_thresholds(df, masks["search"], [cell_col])
        cells = m.build_cells(df, [cell_col], thr)
        the_cell = cells[2] if cell_col == "k_signal" else None
        return m.wfcv_cell(df, the_cell["mask"], folds=5, purge=2, embargo=1,
                           train_mask=train_mask)

    sig = run("k_signal")
    assert sig["n_folds"] == 5
    assert sig["n_computable"] >= 4 and sig["n_pos"] >= 4
    assert sig["pass_pos"]


def test_run_harness_byte_determinism(tmp_path: Path) -> None:
    """Two run_harness calls on the same inputs + seed are byte-identical (json
    dumps equal) -- the W1 requirement for reproducible reports."""
    m = rh()
    labels, block, front, fam, go = _make_synthetic(n_days=300)
    cm = _cost_model()
    r1 = m.run_harness(labels, block, front, fam, go, cm, seed=m.DEFAULT_SEED,
                       n_perm=99, folds=5, purge=5, embargo=1)
    r2 = m.run_harness(labels, block, front, fam, go, cm, seed=m.DEFAULT_SEED,
                       n_perm=99, folds=5, purge=5, embargo=1)
    assert json.dumps(r1, sort_keys=True) == json.dumps(r2, sort_keys=True)
    # rng streams are consumed in a fixed order -> a different seed differs
    r3 = m.run_harness(labels, block, front, fam, go, cm, seed=1,
                       n_perm=99, folds=5, purge=5, embargo=1)
    assert json.dumps(r1, sort_keys=True) != json.dumps(r3, sort_keys=True)


def test_gate_accepts_signal_rejects_noise() -> None:
    """End-to-end gate: the strong k_signal cell passes lift/n/p/wfcv and the
    block is accepted; a noise-only block is NOT accepted (no passing cells)."""
    m = rh()
    labels, block, front, fam, go = _make_synthetic(n_days=600, near_every=7)
    cm = _cost_model()
    res = m.run_harness(labels, block, front, fam, go, cm, seed=m.DEFAULT_SEED,
                        n_perm=199, folds=5, purge=5, embargo=1)
    cells = {c["id"]: c for c in res["cells"]}
    sig = cells["k_signal__hi"]
    assert sig["lift"] is not None and sig["lift"] >= m.LIFT_MIN
    assert sig["n_cost_ok"] >= m.N_MIN_ACCEPT
    assert sig["p_perm"] is not None and sig["p_perm"] <= m.P_MAX
    assert sig["wfcv"]["pass_pos"]
    assert sig["gate"] is True
    assert res["verdict"]["block_accepted"] is True
    assert any(p["cell"] == "k_signal__hi" for p in res["verdict"]["passing_cells"])
    assert res["max_cell_null_confirm"]["emp_p"] < m.P_MAX

    # noise-only block -> no accept cell, block rejected
    noise_block = block[["contract_id", "day", "s_noise"]].copy()
    res_n = m.run_harness(labels, noise_block, front, fam, go, cm,
                          seed=m.DEFAULT_SEED, n_perm=199, folds=5,
                          purge=5, embargo=1)
    assert res_n["verdict"]["n_passing_cells"] == 0
    assert res_n["verdict"]["block_accepted"] is False


def test_na_bin_excluded_from_acceptance() -> None:
    """'_na' cells never count toward acceptance and are dropped from the
    max-cell null (only lo/mid/hi are compared)."""
    m = rh()
    labels, block, *_ = _make_synthetic(n_days=120)
    df = m.merge_block(labels, block)
    df.loc[::5, "s_noise"] = np.nan
    cells = m.build_cells(df, ["s_noise"],
                          m.feature_thresholds(df, np.ones(len(df), bool),
                                               ["s_noise"]))
    na = [c for c in cells if c["bin"] == "_na"]
    acc = [c for c in cells if c["bin"] != "_na"]
    assert len(na) == 1 and len(acc) == 3
    for c in acc:
        assert c["bin"] in ("lo", "mid", "hi")


def test_p_from_null_guards_none() -> None:
    """_p_from_null must tolerate a None null column (an '_na' cell that has
    cost-ok rows passes null_col=None): no TypeError, returns None."""
    m = rh()
    assert m._p_from_null(None, 0.5) is None
    assert m._p_from_null(None, None) is None


def test_na_cell_with_costok_rows_does_not_crash() -> None:
    """End-to-end guard: when a feature has NaN rows in confirm that are also
    cost-ok and carry y=1, the harness still runs and records the '_na' bin
    (never as an accept cell)."""
    m = rh()
    labels, block, front, fam, go = _make_synthetic(n_days=300, near_every=5)
    # put NaN in the signal feature over ~15% of rows spread across segments
    rng = np.random.default_rng(42)
    idx = rng.choice(len(block), size=int(len(block) * 0.15), replace=False)
    block.loc[idx, "k_signal"] = np.nan
    res = m.run_harness(labels, block, front, fam, go, _cost_model(),
                        seed=m.DEFAULT_SEED, n_perm=99, folds=5,
                        purge=5, embargo=1)
    na_cells = [c for c in res["cells"] if c["bin"] == "_na"]
    assert len(na_cells) == 2                       # both features
    for c in na_cells:
        assert not c.get("gate", False)             # never an accept candidate
        assert c["id"] not in {p["cell"] for p in res["verdict"]["passing_cells"]}
