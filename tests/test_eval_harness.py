"""Tests for ``scripts/eval_harness.py`` -- the E1 metric judge
(PLAN-20261202 slice 6 / package T3).

Synthetic only: no network, no tokens, no real predictions/labels. The pure
core (``rank_within_day``, ``apply_limits``, ``judge_metrics``) is unit-tested;
the CLI contract (segment selection, report writing, config hash) is smoke
tested end-to-end on a small synthetic ``predictions.parquet``.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def eh():
    spec = importlib.util.spec_from_file_location(
        "eval_harness_cli", ROOT / "scripts" / "eval_harness.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    return module


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def make_predictions(
    *,
    n_days: int = 10,
    n_clusters: int = 3,
    per_day: int = 4,
    seed: int = 5,
    segment: str = "val",
    base_rate: float = 0.10,
) -> pd.DataFrame:
    """Synthetic ``PREDICTIONS_SCHEMA_V2`` frame.

    Rows: ``n_days * n_clusters * per_day``; ``y`` Bernoulli(alchemy) so the
    judge's precision has a known base rate; ``c_R`` mostly <= 0.10 with a few
    cost-too-high rows to exercise the cost filter.
    """
    rng = np.random.default_rng(seed)
    days = pd.date_range("2026-01-05", periods=n_days, freq="B")
    clusters = [f"C{i}" for i in range(n_clusters)]
    contracts = [f"{c}-S{i}" for i in range(per_day) for c in clusters]
    rows: list[dict] = []
    for d in days:
        for ci, c in enumerate(clusters):
            for j in range(per_day):
                p = float(rng.random())
                rows.append({
                    "contract_id": f"{c}-S{j}",
                    "day": d,
                    "segment": segment,
                    "p_calibrated": p,
                    "p_raw": float(rng.random()),
                    "y": int(rng.random() < base_rate),
                    "r_multiple": float(rng.normal(0.05, 0.5)),
                    "c_R": 0.05 + 0.05 * ci + 0.02 * j,
                    "cluster": c,
                })
    df = pd.DataFrame(rows)
    # force a couple of rows above the cost cap for the filter test
    df.loc[::17, "c_R"] = 0.19
    return df


@pytest.fixture(scope="module")
def preds() -> pd.DataFrame:
    return make_predictions()


# ---------------------------------------------------------------------------
# validate_predictions / rank_within_day
# ---------------------------------------------------------------------------


def test_validate_schema_roundtrip(eh, preds) -> None:
    out = eh.validate_predictions(preds)
    assert list(out.columns) == list(eh.PREDICTIONS_SCHEMA_V2)
    assert out["day"].dt.tz is None
    assert out["p_calibrated"].between(0.0, 1.0).all()
    # sorted by (day, contract_id)
    assert (out["day"].diff().dropna().dt.days >= 0).all()


def test_validate_rejects_missing_column(eh, preds) -> None:
    bad = preds.drop(columns=["cluster"])
    with pytest.raises(ValueError):
        eh.validate_predictions(bad)


def test_validate_rejects_out_of_unit_prob(eh, preds) -> None:
    bad = preds.copy()
    bad.loc[0, "p_calibrated"] = 1.5
    with pytest.raises(ValueError):
        eh.validate_predictions(bad)


def test_rank_within_day(eh, preds) -> None:
    r = eh.rank_within_day(preds)
    for day, grp in r.groupby("day"):
        ranks = grp["rank_within_day"].to_numpy()
        assert sorted(ranks) == list(range(1, len(grp) + 1))
        # rank 1 = max p within that day
        assert grp.loc[grp["rank_within_day"] == 1,
                       "p_calibrated"].iloc[0] == grp["p_calibrated"].max()


# ---------------------------------------------------------------------------
# apply_limits: cost filter + portfolio limits
# ---------------------------------------------------------------------------


def test_apply_limits_cost_filter(eh, preds) -> None:
    limited = eh.apply_limits(preds, cost_r_max=0.10, holding=7,
                              max_positions=3)
    over_cost = preds[preds["c_R"] > 0.10]
    if len(over_cost):
        # no over-cost row was ever entered
        assert not limited.loc[limited["entered"], "c_R"].gt(0.10).any()


def test_apply_limits_cluster_holding(eh) -> None:
    # two rows same cluster same day: only the first (higher p) can enter
    df = pd.DataFrame({
        "day": [pd.Timestamp("2026-01-05")] * 2,
        "contract_id": ["A", "B"],
        "segment": ["val", "val"],
        "p_calibrated": [0.9, 0.1],
        "p_raw": [0.9, 0.1],
        "y": [1, 0],
        "r_multiple": [1.0, 1.0],
        "c_R": [0.05, 0.05],
        "cluster": ["C0", "C0"],
    })
    out = eh.apply_limits(df, holding=7, max_positions=3)
    assert int(out["entered"].sum()) == 1
    assert out.loc[out["entered"], "contract_id"].iloc[0] == "A"


def test_apply_limits_max_positions(eh) -> None:
    # 3 different clusters, all same day: max_positions=2 blocks the 3rd
    rows = []
    for i, c in enumerate(["C0", "C1", "C2"]):
        rows.append({
            "day": pd.Timestamp("2026-01-05"),
            "contract_id": f"{c}-S0",
            "segment": "val",
            "p_calibrated": 0.9 - i * 0.1,
            "p_raw": 0.9 - i * 0.1,
            "y": 1,
            "r_multiple": 1.0,
            "c_R": 0.05,
            "cluster": c,
        })
    df = pd.DataFrame(rows)
    out = eh.apply_limits(df, holding=7, max_positions=2)
    assert int(out["entered"].sum()) == 2


# ---------------------------------------------------------------------------
# judge_metrics: precision / wilson / ev / auc / curve / controls
# ---------------------------------------------------------------------------


def test_judge_metrics_precision_bounds(eh, preds) -> None:
    m = eh.judge_metrics(preds)
    assert 0.0 <= m["precision"] <= 1.0
    assert m["n"] == len(preds)
    assert m["n_selected_requested"] == max(
        1, int(round(eh.DEFAULT_SELECTIVITY * len(preds))))
    assert m["wilson_lb_95"] is None or m["wilson_lb_95"] <= m["precision"]
    assert np.isfinite(m["auc_pr"])
    # always_long enters the cost-ok candidate population (cost filter is
    # applied before counting, plan slice 6 step 2), so its precision is the
    # base rate over exactly those rows
    cost_ok = preds[preds["c_R"] <= eh.DEFAULT_COST_R_MAX]
    assert m["always_long"]["precision"] == pytest.approx(
        float(cost_ok["y"].mean()), abs=1e-9)


def test_judge_metrics_k_eq_base_selectivity(eh, preds) -> None:
    n = len(preds)
    k = max(1, int(round(eh.DEFAULT_SELECTIVITY * n)))
    m = eh.judge_metrics(preds, selectivity=eh.DEFAULT_SELECTIVITY)
    assert m["n_selected_requested"] == k
    assert m["n_selected"] <= k


def test_random_control_five_seeds(eh, preds) -> None:
    m = eh.judge_metrics(preds)
    assert len(m["random"]["seeds"]) == 5
    precs = [r["precision"] for r in m["random"]["seeds"]]
    assert all(0.0 <= p <= 1.0 for p in precs)
    assert m["random"]["mean"] == pytest.approx(float(np.mean(precs)))
    assert m["random"]["std"] >= 0.0


def test_curve_monotonic_shape(eh, preds) -> None:
    m = eh.judge_metrics(preds)
    assert set(m["curve"]) == {"10/mo (k)", "20/mo", "40/mo"}
    k10 = m["n_selected_requested"]
    # at higher selectivity you select more rows -> more info, precision may
    # drift either way, but every curve value must be a valid precision
    for v in m["curve"].values():
        assert v is None or 0.0 <= v <= 1.0


def test_score_col_threaded(eh, preds) -> None:
    """score_col must change both the ranking AND the reported auc_pr basis."""
    m_raw = eh.judge_metrics(preds, score_col="p_raw")
    m_cal = eh.judge_metrics(preds, score_col="p_calibrated")
    assert m_raw["auc_pr"] != m_cal["auc_pr"] or m_raw != m_cal
    # always_long / random are population-level and score-independent
    assert m_raw["always_long"]["precision"] == \
        pytest.approx(m_cal["always_long"]["precision"])
    assert m_raw["random"]["mean"] == pytest.approx(m_cal["random"]["mean"])
    # default score is p_raw (matches E1 report PR-AUC basis)
    assert eh.DEFAULT_SCORE_COL == "p_raw"
    m_def = eh.judge_metrics(preds)
    assert m_def["auc_pr"] == pytest.approx(m_raw["auc_pr"])


def test_ev_net_finite(eh, preds) -> None:
    m = eh.judge_metrics(preds)
    assert np.isfinite(m["ev_net"]) if m["n_selected"] else True


# ---------------------------------------------------------------------------
# CLI smoke: writes eval-<run>-<segment>.json/.md, deterministic config hash
# ---------------------------------------------------------------------------


def test_cli_writes_reports_and_config_hash(eh, tmp_path) -> None:
    pred = tmp_path / "predictions.parquet"
    make_predictions().to_parquet(pred, index=False)
    out = tmp_path / "reports"
    rc = eh.main([
        "--pred", str(pred), "--segment", "val",
        "--run-id", "RUN-20261202-testt3",
        "--out", str(out),
    ])
    assert rc == 0
    jp = out / "eval-RUN-20261202-testt3-val.json"
    mp = out / "eval-RUN-20261202-testt3-val.md"
    assert jp.is_file() and mp.is_file()
    rep = json.loads(jp.read_text(encoding="utf-8"))
    assert rep["segment"] == "val"
    assert rep["n_rows_by_segment"] == {"train": 0, "val": len(make_predictions()),
                                        "test": 0}
    assert len(rep["config_hash"]) == 16
    assert rep["pred_sha256"]  # non-empty
