"""Tests for ``scripts/eval_harness.py`` -- the metric judge v2
(PLAN-20261203 W0.1 / ADR-0017 amend).

Synthetic only: no network, no tokens, no real predictions/labels. The pure
core (``rank_within_day``, ``apply_limits``, ``judge_metrics``) is unit-tested;
the CLI contract (segment selection, report writing, selected.parquet, byte
determinism) is smoke tested end-to-end on a small synthetic
``predictions.parquet``.
"""
from __future__ import annotations

import hashlib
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
    with_c_r_cash: bool = False,
) -> pd.DataFrame:
    """Synthetic ``PREDICTIONS_SCHEMA_V2`` frame.

    Rows: ``n_days * n_clusters * per_day``; ``y`` Bernoulli so the judge's
    precision has a known base rate; ``c_R`` mostly <= 0.10 with a few
    cost-too-high rows to exercise the cost filter.
    """
    rng = np.random.default_rng(seed)
    days = pd.date_range("2026-01-05", periods=n_days, freq="B")
    clusters = [f"C{i}" for i in range(n_clusters)]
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
    if with_c_r_cash:
        # MED-1 A5: c_R_cash preferred for EV; make it differ from c_R
        df["c_R_cash"] = df["c_R"] * 0.95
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


def test_validate_does_not_require_c_r_cash(eh, preds) -> None:
    # P9/P5D1C predictions have no c_R_cash column (MED-1 A5); the judge must
    # accept them and fall back to c_R.
    assert "c_R_cash" not in eh.PREDICTIONS_SCHEMA_V2
    assert "c_R_cash" not in preds.columns
    out = eh.validate_predictions(preds)
    assert "c_R_cash" not in out.columns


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


def test_apply_limits_all_cost_rejected_keeps_columns(eh) -> None:
    # Every row fails the cost filter -> the entered mask must stay a real
    # boolean column (empty list would be float64, and ``df[float_mask]``
    # becomes column-selection -> a 0-column frame -> KeyError on sort).
    # This is the W5 stress x2 edge (scaled c_R pushes the whole pool over
    # the cap); the judge must return an empty selection, not crash.
    df = make_predictions(n_days=4, n_clusters=2, per_day=2)
    df = df.copy()
    df["c_R"] = 0.19  # above cost_r_max=0.10 for every row
    df["p_calibrated"] = df["p_raw"]
    limited = eh.apply_limits(df, cost_r_max=0.10, holding=7, max_positions=3)
    assert limited["entered"].dtype == bool
    assert int(limited["entered"].sum()) == 0
    # end-to-end judge on an all-cost-rejected pool: metrics present, no crash
    # (this is the path that used to raise KeyError('rank_within_day'))
    m = eh.judge_metrics(df)  # default cost_r_max=0.10
    assert m["n_selected"] == 0
    assert np.isnan(m["precision"])
    assert m["rate_per_month"] == 0.0


# ---------------------------------------------------------------------------
# judge_metrics: protocols, precision / wilson / ev / auc / curve / controls
# ---------------------------------------------------------------------------


def test_default_protocol_is_threshold(eh) -> None:
    assert eh.DEFAULT_PROTOCOL == "threshold"
    assert eh.DEFAULT_MAX_TRADES_PER_MONTH == 10.0
    assert len(eh.DEFAULT_RANDOM_SEEDS) == 20


def test_judge_metrics_precision_bounds(eh, preds) -> None:
    m = eh.judge_metrics(preds)  # default protocol = threshold
    assert 0.0 <= m["precision"] <= 1.0
    assert m["n"] == len(preds)
    assert m["protocol"] == "threshold"
    assert m["n_days"] == preds["day"].nunique()
    assert m["wilson_lb_95"] is None or m["wilson_lb_95"] <= m["precision"]
    assert np.isfinite(m["auc_pr"])
    # always_long enters the cost-ok candidate population (cost filter is
    # applied before counting, plan slice 6 step 2), so its precision is the
    # base rate over exactly those rows
    cost_ok = preds[preds["c_R"] <= eh.DEFAULT_COST_R_MAX]
    assert m["always_long"]["precision"] == pytest.approx(
        float(cost_ok["y"].mean()), abs=1e-9)


def test_forced_k_reproduces_old_k(eh, preds) -> None:
    n = len(preds)
    k = max(1, int(round(eh.DEFAULT_SELECTIVITY * n)))
    m = eh.judge_metrics(preds, protocol="forced_k")
    assert m["protocol"] == "forced_k"
    assert m["n_selected_requested"] == k
    assert m["n_selected"] <= k


def test_threshold_rate_cap(eh, preds) -> None:
    n_days = int(preds["day"].nunique())
    max_rate = 10.0
    k_cap = int(np.floor(max_rate * n_days / eh.TRADING_DAYS_PER_MONTH))
    m = eh.judge_metrics(preds, protocol="threshold", max_rate=max_rate)
    assert m["n_selected_requested"] == k_cap
    assert m["n_selected"] <= k_cap
    # rate is measured per trading day, never above the cap
    assert m["rate_per_month"] <= max_rate + 1e-9
    # rate = n_selected / (n_days / 21), NOT k / N_rows
    assert m["rate_per_month"] == pytest.approx(
        m["n_selected"] / (n_days / eh.TRADING_DAYS_PER_MONTH), abs=1e-9)


def test_rate_by_days_both_protocols(eh, preds) -> None:
    n_days = int(preds["day"].nunique())
    for protocol in ("threshold", "forced_k"):
        m = eh.judge_metrics(preds, protocol=protocol)
        expected = m["n_selected"] / (n_days / eh.TRADING_DAYS_PER_MONTH)
        assert m["rate_per_month"] == pytest.approx(expected, abs=1e-9)
        assert m["n_days"] == n_days


def test_threshold_reports_p_min(eh, preds) -> None:
    m = eh.judge_metrics(preds, protocol="threshold")
    if not m["n_selected"]:
        return
    # independently reconstruct the entered-ordered set and the top-k_cap
    ranked = eh.rank_within_day(preds, score_col=eh.DEFAULT_SCORE_COL)
    cost_ok = ranked[ranked["c_R"].fillna(np.inf) <= eh.DEFAULT_COST_R_MAX].copy()
    limited = eh.apply_limits(
        cost_ok, cost_r_max=eh.DEFAULT_COST_R_MAX, holding=eh.DEFAULT_HOLDING,
        max_positions=eh.DEFAULT_MAX_POSITIONS,
        score_col=eh.DEFAULT_SCORE_COL)
    ordered = limited[limited["entered"]].sort_values(
        ["rank_within_day", "day", "contract_id"])
    k_cap = int(np.floor(eh.DEFAULT_MAX_TRADES_PER_MONTH * m["n_days"]
                         / eh.TRADING_DAYS_PER_MONTH))
    k_cap = min(k_cap, len(ordered))
    top = ordered.head(k_cap)
    assert list(m["selected"]["contract_id"]) == list(top["contract_id"])
    assert m["n_selected"] == len(top)
    # p_min = the score of the k_cap-th (last) selected row
    assert m["p_min"] == pytest.approx(
        float(top[eh.DEFAULT_SCORE_COL].iloc[-1]), abs=1e-9)


def test_ev_fallback_to_c_r(eh, preds) -> None:
    m = eh.judge_metrics(preds, protocol="forced_k")
    assert m["ev_basis"] == "c_R"
    sel = m["selected"]
    if len(sel):
        expected = float((sel["r_multiple"] - sel["c_R"]).mean())
        assert m["ev_net"] == pytest.approx(expected, abs=1e-9)


def test_ev_on_c_r_cash_when_present(eh) -> None:
    df = make_predictions(with_c_r_cash=True)
    assert "c_R_cash" in df.columns
    m = eh.judge_metrics(df, protocol="forced_k")
    assert m["ev_basis"] == "c_R_cash"
    sel = m["selected"]
    if len(sel):
        expected = float((sel["r_multiple"] - sel["c_R_cash"]).mean())
        assert m["ev_net"] == pytest.approx(expected, abs=1e-9)


def test_random_control_20_seeds(eh, preds) -> None:
    m = eh.judge_metrics(preds, protocol="threshold")
    assert len(m["random"]["seeds"]) == 20
    # deterministic: repeat gives byte-identical control
    m2 = eh.judge_metrics(preds, protocol="threshold")
    assert [s["precision"] for s in m["random"]["seeds"]] == \
        [s["precision"] for s in m2["random"]["seeds"]]
    assert m["random"]["mean"] == pytest.approx(m2["random"]["mean"])
    assert list(eh.DEFAULT_RANDOM_SEEDS) == list(
        dict.fromkeys(eh.DEFAULT_RANDOM_SEEDS))  # unique
    assert max(eh.DEFAULT_RANDOM_SEEDS) < 100  # small fixed primes


def test_per_seed_empty_when_absent(eh, preds) -> None:
    m = eh.judge_metrics(preds, protocol="threshold")
    assert m["per_seed"] == []


def test_per_seed_computed_when_present(eh, preds) -> None:
    df = preds.copy()
    df["p_seed_10"] = pd.to_numeric(preds["p_raw"]) * 0.9
    df["p_seed_3"] = pd.to_numeric(preds["p_calibrated"]) * 1.1
    # keep scores in unit range for _aupr robustness
    df["p_seed_3"] = df["p_seed_3"].clip(0.0, 1.0)
    df["p_seed_10"] = df["p_seed_10"].clip(0.0, 1.0)
    m = eh.judge_metrics(df, protocol="threshold")
    # columns are sorted by seed int -> [p_seed_3, p_seed_10]
    assert [r["seed"] for r in m["per_seed"]] == [3, 10]
    assert all({"seed", "n_selected", "precision", "n_hits", "auc_pr"}
               <= set(r) for r in m["per_seed"])
    assert eh._per_seed_columns(df) == ["p_seed_3", "p_seed_10"]


def test_curve_monotonic_shape(eh, preds) -> None:
    m = eh.judge_metrics(preds)
    assert set(m["curve"]) == {"10/mo (k)", "20/mo", "40/mo"}
    for v in m["curve"].values():
        assert v is None or 0.0 <= v <= 1.0


def test_score_col_threaded(eh, preds) -> None:
    """score_col must change both the ranking AND the reported auc_pr basis."""
    m_raw = eh.judge_metrics(preds, score_col="p_raw", protocol="threshold")
    m_cal = eh.judge_metrics(preds, score_col="p_calibrated",
                             protocol="threshold")
    assert m_raw["auc_pr"] != m_cal["auc_pr"] or m_raw != m_cal
    # always_long / random are population-level and score-independent
    assert m_raw["always_long"]["precision"] == \
        pytest.approx(m_cal["always_long"]["precision"])
    # default score is p_raw (matches E1 report PR-AUC basis)
    assert eh.DEFAULT_SCORE_COL == "p_raw"
    m_def = eh.judge_metrics(preds, protocol="threshold")
    assert m_def["auc_pr"] == pytest.approx(m_raw["auc_pr"])


def test_ev_net_finite(eh, preds) -> None:
    m = eh.judge_metrics(preds)
    assert np.isfinite(m["ev_net"]) if m["n_selected"] else True


# ---------------------------------------------------------------------------
# CLI smoke: reports, selected.parquet, config hash, byte determinism
# ---------------------------------------------------------------------------


def _cli_report(eh, tmp_path, run_id: str, out: Path) -> dict:
    pred = tmp_path / "predictions.parquet"
    make_predictions().to_parquet(pred, index=False)
    rc = eh.main([
        "--pred", str(pred), "--segment", "val",
        "--run-id", run_id, "--out", str(out),
    ])
    assert rc == 0
    return json.loads(
        (out / f"eval-{run_id}-val.json").read_text(encoding="utf-8"))


def test_cli_writes_reports_and_config_hash(eh, tmp_path) -> None:
    pred = tmp_path / "predictions.parquet"
    make_predictions().to_parquet(pred, index=False)
    out = tmp_path / "reports"
    rc = eh.main([
        "--pred", str(pred), "--segment", "val",
        "--run-id", "RUN-20261203-w01t",
        "--out", str(out),
    ])
    assert rc == 0
    jp = out / "eval-RUN-20261203-w01t-val.json"
    mp = out / "eval-RUN-20261203-w01t-val.md"
    assert jp.is_file() and mp.is_file()
    rep = json.loads(jp.read_text(encoding="utf-8"))
    assert rep["segment"] == "val"
    assert rep["n_rows_by_segment"] == {"train": 0, "val": len(make_predictions()),
                                        "test": 0}
    assert len(rep["config_hash"]) == 16
    assert rep["pred_sha256"]  # non-empty


def test_cli_writes_selected_parquet(eh, tmp_path) -> None:
    pred = tmp_path / "predictions.parquet"
    make_predictions(with_c_r_cash=True).to_parquet(pred, index=False)
    out = tmp_path / "reports"
    rc = eh.main([
        "--pred", str(pred), "--segment", "val",
        "--run-id", "RUN-20261203-w01sel",
        "--out", str(out),
    ])
    assert rc == 0
    sel_path = out / "eval-RUN-20261203-w01sel-val-selected.parquet"
    assert sel_path.is_file()
    sel = pd.read_parquet(sel_path)
    rep = json.loads(
        (out / "eval-RUN-20261203-w01sel-val.json").read_text(encoding="utf-8"))
    assert len(sel) == rep["n_selected"]
    # schema: required cols + c_R_cash (present) + ev_row
    for col in ["day", "contract_id", "score", "rank_within_day", "entered",
                "y", "r_multiple", "c_R", "c_R_cash", "ev_row"]:
        assert col in sel.columns
    # ev_row matches the reported EV basis
    expected = float((sel["r_multiple"] - sel["c_R_cash"]).mean())
    assert rep["ev_basis"] == "c_R_cash"
    assert rep["ev_net"] == pytest.approx(expected, abs=1e-9)
    assert rep["selected_parquet_sha256"]


def test_cli_byte_determinism(eh, tmp_path) -> None:
    out1 = tmp_path / "r1"
    out2 = tmp_path / "r2"
    rep1 = _cli_report(eh, tmp_path, "W01-det-a", out1)
    rep2 = _cli_report(eh, tmp_path, "W01-det-b", out2)
    b1 = (out1 / "eval-W01-det-a-val.json").read_bytes()
    b2 = (out2 / "eval-W01-det-b-val.json").read_bytes()
    assert b1 == b2
    assert hashlib.sha256(b1).hexdigest() == \
        hashlib.sha256(b2).hexdigest()
    assert rep1 == rep2


def test_cli_forced_k_flag(eh, tmp_path) -> None:
    pred = tmp_path / "predictions.parquet"
    make_predictions().to_parquet(pred, index=False)
    out = tmp_path / "reports"
    rc = eh.main([
        "--pred", str(pred), "--segment", "val",
        "--run-id", "RUN-20261203-w01fk",
        "--out", str(out), "--protocol", "forced_k",
    ])
    assert rc == 0
    rep = json.loads(
        (out / "eval-RUN-20261203-w01fk-val.json").read_text(encoding="utf-8"))
    assert rep["protocol"] == "forced_k"
    n = len(make_predictions())
    assert rep["n_selected_requested"] == max(
        1, int(round(eh.DEFAULT_SELECTIVITY * n)))


# ---------------------------------------------------------------------------
# Cluster-cap fix (VER-20261204-001 MED): constant cluster collapses the
# per-cluster rule into a global 1-position cap. Derivation by family and the
# degenerate guard.
# ---------------------------------------------------------------------------


def make_family_predictions(
    *,
    n_days: int = 30,
    families: tuple[str, ...] = ("Si", "BR", "GD"),
) -> pd.DataFrame:
    """Synthetic frame with family-coded ``contract_id`` but a CONSTANT
    degenerate ``cluster`` column (like the W2 ``F4`` artifact)."""
    days = pd.date_range("2026-01-05", periods=n_days, freq="B")
    rows: list[dict] = []
    for d in days:
        for f in families:
            rows.append({
                "contract_id": f + "Z6",      # e.g. SiZ6 / BRZ6 / GDZ6
                "day": d,
                "segment": "val",
                "p_calibrated": 0.9,
                "p_raw": 0.9,
                "y": int((d.dayofyear + len(f)) % 2 == 0),
                "r_multiple": 1.0,
                "c_R": 0.01,                  # all cost-ok (< 0.10)
                "cluster": "F4",              # degenerate constant cluster
            })
    return pd.DataFrame(rows)


def test_cluster_from_contract_exact_then_longest_prefix(eh) -> None:
    # exact secid map wins; longest prefix thereafter; UNKNOWN fallback
    out = eh.cluster_from_contract(
        pd.Series(["SiZ6", "MAU5", "MAH3", "ZZZ1"]),
        exact={"MAU5": "MMI"},
        prefix_map={"Si": "Si", "MA": "MMI", "M": "M_ONLY"},
    )
    assert list(out) == ["Si", "MMI", "MMI", eh.CLUSTER_FALLBACK]
    # exact beats a conflicting prefix (MAU5 exact=MMI over prefix MA->WRONG)
    out2 = eh.cluster_from_contract(
        pd.Series(["MAU5"]), exact={"MAU5": "MMI"}, prefix_map={"MA": "WRONG"})
    assert list(out2) == ["MMI"]


def test_judge_metrics_reports_degenerate_cluster(eh) -> None:
    one = make_predictions(n_clusters=1)
    m1 = eh.judge_metrics(one, max_positions=3, protocol="threshold",
                          max_rate=10.0)
    assert m1["cluster_nunique"] == 1
    assert m1["cluster_warning"] and "global <=1-position cap" in m1["cluster_warning"]
    three = make_predictions(n_clusters=3)
    m3 = eh.judge_metrics(three, max_positions=3, protocol="threshold",
                          max_rate=10.0)
    assert m3["cluster_nunique"] == 3
    assert m3["cluster_warning"] is None


def test_reclustering_by_family_restores_parallel_positions(eh) -> None:
    df = make_family_predictions(n_days=30, families=("Si", "BR", "GD"))
    n_days = int(df["day"].nunique())
    # degenerate constant cluster -> global 1-position cap (1 entry/day)
    base = eh.judge_metrics(
        df, holding=1, max_positions=3, protocol="threshold", max_rate=100.0)
    assert base["cluster_nunique"] == 1
    assert base["n_selected"] == n_days
    # family re-cluster restores up to max_positions=3 simultaneous positions
    recl = df.copy()
    recl["cluster"] = eh.cluster_from_contract(
        recl["contract_id"],
        prefix_map={"Si": "Si", "BR": "BR", "GD": "GD"})
    derived = eh.judge_metrics(
        recl, holding=1, max_positions=3, protocol="threshold", max_rate=100.0)
    assert derived["cluster_nunique"] == 3
    assert derived["n_selected"] == 3 * n_days
    assert derived["rate_per_month"] > base["rate_per_month"]


def test_cli_cluster_map_end_to_end(eh, tmp_path) -> None:
    pred = tmp_path / "predictions.parquet"
    make_family_predictions(n_days=12, families=("Si", "BR", "GD")).to_parquet(
        pred, index=False)
    cpath = tmp_path / "cluster_map.yaml"
    cpath.write_text("Si: Si\nBR: BR\nGD: GD\n", encoding="utf-8")
    out = tmp_path / "reports"
    rc = eh.main([
        "--pred", str(pred), "--segment", "val",
        "--run-id", "RUN-20261204-clustermap",
        "--out", str(out), "--cluster-map", str(cpath),
        "--holding", "1", "--max-positions", "3",
        "--max-trades-per-month", "100",
    ])
    assert rc == 0
    rep = json.loads(
        (out / "eval-RUN-20261204-clustermap-val.json").read_text(encoding="utf-8"))
    assert rep["cluster_source"] == "yaml:cluster_map.yaml"
    assert rep["n_clusters_used"] == 3
    assert rep["n_selected"] == 3 * 12


def test_cli_cluster_calendar_end_to_end(eh, tmp_path) -> None:
    # --cluster-calendar derives secid->family (exact + prefix) from a
    # front_calendar-like parquet; MA* secids map to MMI.
    cal = pd.DataFrame({
        "secid": ["SiZ6", "BRZ6", "GDZ6", "MAZ6"],
        "asset": ["Si", "BR", "GD", "MMI"],
    })
    cal_path = tmp_path / "front_calendar.parquet"
    cal.to_parquet(cal_path, index=False)
    pred = tmp_path / "predictions.parquet"
    df = make_family_predictions(n_days=6, families=("Si", "GD"))
    df = pd.concat([
        df,
        make_family_predictions(n_days=6, families=("MA",)).assign(contract_id="MAZ6"),
    ], ignore_index=True)
    df.to_parquet(pred, index=False)
    out = tmp_path / "reports"
    rc = eh.main([
        "--pred", str(pred), "--segment", "val",
        "--run-id", "RUN-20261204-clustercal",
        "--out", str(out), "--cluster-calendar", str(cal_path),
        "--holding", "1", "--max-positions", "3",
        "--max-trades-per-month", "100",
    ])
    assert rc == 0
    rep = json.loads(
        (out / "eval-RUN-20261204-clustercal-val.json").read_text(encoding="utf-8"))
    assert rep["cluster_source"] == "calendar:front_calendar.parquet"
    assert rep["n_clusters_used"] == 3  # Si, GD, MMI (MA rows map to MMI)


def test_cli_degenerate_cluster_guard(eh, tmp_path) -> None:
    pred = tmp_path / "predictions.parquet"
    make_family_predictions(n_days=6, families=("Si", "BR", "GD")).to_parquet(
        pred, index=False)
    out = tmp_path / "reports"
    rc = eh.main([
        "--pred", str(pred), "--segment", "val",
        "--run-id", "RUN-20261204-degen",
        "--out", str(out),
        "--holding", "1", "--max-positions", "3",
        "--max-trades-per-month", "100",
    ])
    assert rc == 0
    rep = json.loads(
        (out / "eval-RUN-20261204-degen-val.json").read_text(encoding="utf-8"))
    assert rep["cluster_source"] == "as_provided"
    assert rep["cluster_nunique"] == 1
    assert rep["cluster_warning"]


# ---------------------------------------------------------------------------
# P0 (PLAN-20261205): per-row holding from t1_ts, degenerate p_std fail-fast,
# day-block bootstrap CI
# ---------------------------------------------------------------------------


def _flat_frame(n_days: int = 8) -> pd.DataFrame:
    """Small frame with one row per day per cluster; used for holding tests."""
    days = pd.date_range("2026-02-02", periods=n_days, freq="B")
    rows = []
    for d in days:
        rows.append({
            "day": d, "contract_id": f"A{d.strftime('%m%d')}",
            "segment": "val", "p_calibrated": 0.9, "p_raw": 0.9,
            "y": 1, "r_multiple": 1.0, "c_R": 0.01, "cluster": "C0",
        })
    return pd.DataFrame(rows)


def test_apply_limits_flat_backcompat(eh) -> None:
    # P0(a) back-compat: no t1_ts column -> dense-rank day_seq + flat holding,
    # identical walk to pre-P0 behavior.
    df = _flat_frame(n_days=8)
    out = eh.apply_limits(df, holding=3, max_positions=2,
                          holding_ts_col="t1_ts")
    assert out["holding_source"].iloc[0] == "flat"
    # same cluster every day, holding=3 -> an entry every 3rd day onwards
    assert int(out["entered"].sum()) == 3  # days 0, 3, 6
    # day_seq = dense rank of day - 1 (flat semantics)
    seq = out.sort_values("day")["day_seq"].to_numpy()
    assert list(seq) == list(range(len(seq)))


def test_apply_limits_per_row_holding_from_t1(eh) -> None:
    # P0(a): same cluster, held until t1_ts instead of flat holding; a position
    # that releases after 2 calendar days frees the cluster much sooner than a
    # 7-trading-day flat hold, so the t1 path admits strictly more entries.
    df2 = _flat_frame(n_days=8)
    days = pd.date_range("2026-02-02", periods=8, freq="B")
    df2["t1_ts"] = [d + pd.Timedelta(days=2) for d in days]
    flat = eh.apply_limits(df2, holding=7, max_positions=1)
    assert flat["holding_source"].iloc[0] == "flat"
    t1 = eh.apply_limits(df2, holding=7, max_positions=1,
                         holding_ts_col="t1_ts")
    assert t1["holding_source"].iloc[0] == "t1_ts"
    # flat: 7-day holding, 1 pos -> days 0 and 7 (release at day_seq 7)
    assert int(flat["entered"].sum()) == 2
    # t1: release ~2 calendar days later (union calendar also indexes weekend
    # t1 dates, so day_seq spans 0..9) -> entries at seq 0,2,4,7,9
    assert int(t1["entered"].sum()) == 5
    assert int(t1["entered"].sum()) > int(flat["entered"].sum())


def test_judge_metrics_reports_holding_source(eh) -> None:
    m_flat = eh.judge_metrics(make_predictions())
    assert m_flat["holding_source"] == "flat"
    df = make_predictions()
    df["t1_ts"] = pd.to_datetime(df["day"]) + pd.Timedelta(days=2)
    m_t1 = eh.judge_metrics(df, holding_ts_col="t1_ts")
    assert m_t1["holding_source"] == "t1_ts"


def test_p_std_failfast_degenerate(eh, preds) -> None:
    df = preds.copy()
    base = pd.to_numeric(df["p_raw"])
    df["p_seed_7"] = base  # identical seeds -> row std == 0 < 1e-4
    df["p_seed_11"] = base + 1e-9
    with pytest.raises(ValueError, match="degenerate per-seed"):
        eh.judge_metrics(df, protocol="threshold")


def test_p_std_diverse_no_raise(eh, preds) -> None:
    df = preds.copy()
    df["p_seed_7"] = pd.to_numeric(df["p_raw"])
    df["p_seed_11"] = (pd.to_numeric(df["p_calibrated"]) * 0.5).clip(0.0, 1.0)
    m = eh.judge_metrics(df, protocol="threshold")  # no raise
    assert len(m["per_seed"]) == 2


def test_day_block_ci_deterministic_and_bounded(eh, preds) -> None:
    m1 = eh.judge_metrics(preds, protocol="threshold")
    assert m1["n_days"] >= 2  # bootstrap has power
    assert m1["bootstrap"]["block"] == "day"
    assert m1["bootstrap"]["n_boot"] == eh.BOOT_B
    pci, evci = m1["precision_ci_95"], m1["ev_ci_95"]
    assert pci is not None and evci is not None
    assert 0.0 <= pci[0] <= pci[1] <= 1.0
    assert evci[0] <= evci[1]
    # determinism: two calls byte-identical
    m2 = eh.judge_metrics(preds, protocol="threshold")
    assert m1["precision_ci_95"] == m2["precision_ci_95"]
    assert m1["ev_ci_95"] == m2["ev_ci_95"]
    # EV CI brackets the point estimate (sample percentile property is not
    # guaranteed, but the mean must lie within a wide box)
    assert min(evci) - 5 <= m1["ev_net"] <= max(evci) + 5
    # precision CI brackets the point estimate
    assert pci[0] - 1e-9 <= m1["precision"] <= pci[1] + 1e-9


def test_day_block_ci_single_day_none(eh) -> None:
    df = make_predictions(n_days=1)
    m = eh.judge_metrics(df, protocol="threshold", max_rate=100.0)
    assert m["n_days"] == 1
    assert m["precision_ci_95"] is None
    assert m["ev_ci_95"] is None
