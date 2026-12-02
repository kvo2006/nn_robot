"""Tests for ``nn_robot.models.trees_v3`` (D1 tree learners on F3/v1).

Synthetic only: no network, no tokens, no real F3 store (RULES 7/9; the store
fixture :func:`nn_robot.models.trees_v3.synthetic_f3_frame` mirrors the F3
served contract shape). CPU-friendly -- ``xgb_ranker`` is run on ``device='cpu'``
here; the CUDA fail-fast contract is tested via monkey-patch so it holds on any
machine. Config defaults are pinned to ``configs/train_d1.yaml``.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

import nn_robot.models.gbdt_v2 as gv2
import nn_robot.models.trees_v3 as trees
from nn_robot.backtest.costs import CostModel, CostsConfig
from nn_robot.data.features_v2 import FEATURE_V2_NAMES, FEATURE_V2B_NAMES
from nn_robot.models.trees_v3 import (
    F3_EXTRA_EXAMPLE, LgbmV3Config, TreesV3Config, XgbRankerV3Config,
    feature_columns_v3, fit_lgbm_v3, fit_xgb_ranker_v3, predict_score_v3,
    rank_groups_v3, synthetic_f3_frame, wfcv_d1,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIG_YAML = ROOT / "configs" / "train_d1.yaml"


def _cpu_cfg(*, folds: int = 4) -> TreesV3Config:
    return TreesV3Config(
        seed=7,
        walk_forward=gv2.WfCvV2Config(
            folds=folds, purge_trading_days=7, embargo_trading_days=5,
            min_train_fraction=0.05, require_used_folds=0),
        xgb_ranker=XgbRankerV3Config(
            device="cpu", n_estimators=40, learning_rate=0.1, max_depth=3,
            eval_metric="ndcg", early_stopping=True,
            early_stopping_rounds=10, deterministic_histogram=True,
            monotone_columns={"carry_rank": 1},
            categorical_cols=("cluster",)),
        lgbm=LgbmV3Config(
            n_estimators=40, learning_rate=0.1, num_leaves=15,
            min_data_in_leaf=5, early_stopping=True, early_stopping_rounds=10,
            monotone_columns={"carry_rank": 1},
            categorical_cols=("cluster",)),
    )


def _families(n: int = 5) -> dict[str, tuple[float, float]]:
    return {f"C{i + 1}": (1.0, 3.88) for i in range(n)}


def _go_ratios(n: int = 5) -> dict[str, float]:
    return {f"C{i + 1}": 0.15 for i in range(n)}


def _sec2asset(df: pd.DataFrame) -> dict[str, str]:
    return {c: c for c in df["contract_id"].unique()}


def _cost_model() -> CostModel:
    return CostModel(CostsConfig(
        commission_basis="margin", max_cost_r=0.10,
        entry_bps=2.0, stop_market_bps=10.0))


@pytest.fixture(scope="module")
def dataset() -> pd.DataFrame:
    return synthetic_f3_frame(n_train_days=70, n_val_days=20, n_test_days=20,
                              n_families=5)


@pytest.fixture(scope="module")
def cfg() -> TreesV3Config:
    raw = yaml.safe_load(CONFIG_YAML.read_text(encoding="utf-8"))
    return TreesV3Config.model_validate(raw["train_d1"])


# ---------------------------------------------------------------------------
# Config pinning (train_d1.yaml is the single source of truth)
# ---------------------------------------------------------------------------


def test_config_pinned_to_yaml(cfg: TreesV3Config) -> None:
    assert cfg.seed == 7
    assert cfg.rank_group_by == "day"
    assert cfg.walk_forward.folds == 7
    assert cfg.walk_forward.purge_trading_days == 7
    assert cfg.walk_forward.embargo_trading_days == 5
    assert cfg.walk_forward.min_train_fraction == pytest.approx(0.10)
    assert cfg.walk_forward.require_used_folds == 6
    assert cfg.gap_winsor == pytest.approx(0.10)
    th = cfg.threshold
    assert th.target_trades_per_month == (6, 10)
    assert th.min_precision == pytest.approx(0.70)
    assert th.max_selectivity == pytest.approx(0.0250)
    assert th.cost_r_max == pytest.approx(0.10)
    assert cfg.xgb_ranker.device == "cuda"
    assert cfg.xgb_ranker.monotone_columns == {"carry_rank": 1}
    assert cfg.lgbm.monotone_columns == {"carry_rank": 1}
    assert cfg.lgbm.focal_alpha is None and cfg.lgbm.focal_gamma is None


# ---------------------------------------------------------------------------
# F3 feature contract (config/manifest-driven; never hardcoded counts)
# ---------------------------------------------------------------------------


def test_feature_columns_contract(dataset: pd.DataFrame) -> None:
    feats = feature_columns_v3(dataset, extra=F3_EXTRA_EXAMPLE)
    # base G-block (v1b 53) + cluster + *_na flags + C/M/X/R/E extras
    for c in (*FEATURE_V2B_NAMES, "cluster"):
        assert c in feats, c
    assert "carry_rank" in feats and "carry_z_252" in feats
    assert any(c.endswith("_na") for c in feats), "missingness flags as features"
    # M4: no label/meta/outcome/cost columns may appear
    for c in gv2.META_EXCLUDED_V2:
        assert c not in feats, f"leak: {c}"
    # deterministic order (base block first, then extras)
    assert [c for c in FEATURE_V2_NAMES if c in feats][:2] == list(
        FEATURE_V2_NAMES[:2])


def test_feature_columns_missing_and_meta_rejection(dataset: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="missing feature columns"):
        feature_columns_v3(dataset, extra=["no_such_column"])
    # a label/outcome column can never enter the feature set (stripped, M4)
    feats = feature_columns_v3(dataset, extra=[*F3_EXTRA_EXAMPLE, "r_multiple"])
    assert "r_multiple" not in feats and "y" not in feats
    # meta_excluded removes a block column explicitly
    feats2 = feature_columns_v3(dataset, extra=F3_EXTRA_EXAMPLE,
                                meta_excluded=["carry_rank"])
    assert "carry_rank" not in feats2 and "carry_z_252" in feats2


def test_rank_groups_within_day(dataset: pd.DataFrame) -> None:
    g = rank_groups_v3(dataset, "day")
    day = pd.to_datetime(dataset["day"]).dt.normalize()
    assert (g == pd.factorize(day, sort=True)[0]).all()
    # one group per day -> each day's rows share the id
    n_days = day.nunique()
    assert len(np.unique(g)) == n_days
    # groups ordered by day (paired with factorize(sort=True))
    first_of_group = np.flatnonzero(np.r_[True, g[1:] != g[:-1]])
    days_first = day.iloc[first_of_group].to_numpy()
    assert (np.diff(days_first.astype("datetime64[D]")) > np.timedelta64(0, "D")).all()


# ---------------------------------------------------------------------------
# XGBoost within-day ranker (CPU)
# ---------------------------------------------------------------------------


def test_fit_xgb_ranker_cpu(dataset: pd.DataFrame, cfg: TreesV3Config) -> None:
    cfg = cfg.model_copy(deep=True)
    cfg.xgb_ranker.device = "cpu"
    cfg.xgb_ranker.n_estimators = 30
    cfg.xgb_ranker.early_stopping_rounds = 10
    train = dataset[dataset["segment"] == "train"].reset_index(drop=True)
    feats = feature_columns_v3(dataset, extra=F3_EXTRA_EXAMPLE)
    model, info = fit_xgb_ranker_v3(train, feats, cfg.xgb_ranker, cfg.seed,
                                    early_stopping=True)
    p = predict_score_v3(model, info["preprocessor"], train, feats)
    assert len(p) == len(train) and np.isfinite(p).all()
    assert info["early_stopping"] is True
    assert info["best_iteration"] >= 0
    assert info["preprocessor"]["score_kind"] == "margin"
    assert int(info["n_fit_rows"]) < int((train["segment"] == "train").sum())


def test_train_d1_requires_cuda_failfast(monkeypatch: pytest.MonkeyPatch,
                                         dataset: pd.DataFrame) -> None:
    monkeypatch.setattr("nn_robot.models.trees_v3.cuda_available_xgb",
                        lambda: False)
    cfg = _cpu_cfg().model_copy(deep=True)
    cfg.xgb_ranker.device = "cuda"
    with pytest.raises(RuntimeError, match="CUDA"):
        fit_xgb_ranker_v3(dataset, [], cfg.xgb_ranker, cfg.seed,
                          early_stopping=False)


def test_xgb_ranker_double_fit_byte_identical(dataset: pd.DataFrame) -> None:
    cfg = _cpu_cfg()
    cfg.xgb_ranker.n_estimators = 20
    train = dataset[dataset["segment"] == "train"].reset_index(drop=True)
    feats = feature_columns_v3(dataset, extra=F3_EXTRA_EXAMPLE)
    m1, _ = fit_xgb_ranker_v3(train, feats, cfg.xgb_ranker, cfg.seed,
                              early_stopping=True)
    m2, _ = fit_xgb_ranker_v3(train, feats, cfg.xgb_ranker, cfg.seed,
                              early_stopping=True)
    s1 = m1.get_booster().save_raw(raw_format="json")
    s2 = m2.get_booster().save_raw(raw_format="json")
    assert s1 == s2, "XGBRanker CPU double-fit must be byte-identical"


# ---------------------------------------------------------------------------
# LightGBM binary (standard + focal)
# ---------------------------------------------------------------------------


def test_lgbm_standard_deterministic(dataset: pd.DataFrame) -> None:
    cfg = _cpu_cfg()
    cfg.lgbm.n_estimators = 25
    train = dataset[dataset["segment"] == "train"].reset_index(drop=True)
    feats = feature_columns_v3(dataset, extra=F3_EXTRA_EXAMPLE)
    m1, i1 = fit_lgbm_v3(train, feats, cfg.lgbm, cfg.seed, early_stopping=True)
    m2, i2 = fit_lgbm_v3(train, feats, cfg.lgbm, cfg.seed, early_stopping=True)
    p1 = predict_score_v3(m1, i1["preprocessor"], train, feats)
    p2 = predict_score_v3(m2, i2["preprocessor"], train, feats)
    assert np.allclose(p1, p2, rtol=0.0, atol=0.0)
    assert p1.min() >= 0.0 and p1.max() <= 1.0
    assert i1["preprocessor"]["score_kind"] == "prob"


def test_lgbm_focal_path(dataset: pd.DataFrame) -> None:
    cfg = _cpu_cfg()
    cfg.lgbm.n_estimators = 25
    cfg.lgbm.focal_alpha = 0.25
    cfg.lgbm.focal_gamma = 2.0
    train = dataset[dataset["segment"] == "train"].reset_index(drop=True)
    feats = feature_columns_v3(dataset, extra=F3_EXTRA_EXAMPLE)
    m1, i1 = fit_lgbm_v3(train, feats, cfg.lgbm, cfg.seed)
    m2, i2 = fit_lgbm_v3(train, feats, cfg.lgbm, cfg.seed)
    assert i1["focal"] is True and i1["early_stopping"] is False
    p1 = predict_score_v3(m1, i1["preprocessor"], train, feats)
    p2 = predict_score_v3(m2, i2["preprocessor"], train, feats)
    assert np.isfinite(p1).all() and np.isfinite(p2).all()
    assert np.array_equal(p1, p2), "focal double-fit must be deterministic"
    assert p1.min() >= 0.0 and p1.max() <= 1.0   # sigmoid of margin


def test_lgbm_monotone_categorical_zero(dataset: pd.DataFrame) -> None:
    # monotone on carry_rank (numeric) with cluster (categorical) kept -> 0
    cfg = _cpu_cfg()
    cfg.lgbm.n_estimators = 15
    cfg.lgbm.monotone_columns = {"carry_rank": 1}
    train = dataset[dataset["segment"] == "train"].reset_index(drop=True)
    feats = feature_columns_v3(dataset, extra=F3_EXTRA_EXAMPLE)
    model, info = fit_lgbm_v3(train, feats, cfg.lgbm, cfg.seed,
                              early_stopping=False)
    p = predict_score_v3(model, info["preprocessor"], train, feats)
    assert np.isfinite(p).all()
    assert info["monotone_columns"] == {"carry_rank": 1}
    # a monotone constraint on a categorical feature is rejected (LGBM rule)
    cfg2 = _cpu_cfg()
    cfg2.lgbm.monotone_columns = {"cluster": 1}
    with pytest.raises(ValueError, match="categorical"):
        fit_lgbm_v3(train, feats, cfg2.lgbm, cfg.seed, early_stopping=False)


# ---------------------------------------------------------------------------
# Purged WFCV geometry + purity
# ---------------------------------------------------------------------------


def test_wfcv_folds_pure_and_purged(dataset: pd.DataFrame) -> None:
    cfg = _cpu_cfg(folds=4)
    folds = gv2.wf_cv_folds_v2(dataset, cfg.walk_forward)
    seg = dataset["segment"].astype(str).to_numpy()
    day = pd.to_datetime(dataset["day"]).dt.normalize().to_numpy(
        dtype="datetime64[ns]")
    for train_mask, eval_mask, finfo in folds:
        assert (finfo["used"])      # small config: all folds used here
        assert (seg[eval_mask] == "train").all(), "eval must be train only"
        assert not (train_mask & eval_mask).any(), "train/eval disjoint"
        # purge: eval days of this fold never reappear in a later train
        ev_days = np.unique(day[eval_mask])
        tr_days = np.unique(day[train_mask])
        assert (pd.DatetimeIndex(tr_days).max() < pd.DatetimeIndex(ev_days).min())


def test_wfcv_d1_oof_aligned(dataset: pd.DataFrame) -> None:
    cfg = _cpu_cfg(folds=4)
    feats = feature_columns_v3(dataset, extra=F3_EXTRA_EXAMPLE)
    oof, fold_results = wfcv_d1(dataset, cfg, "lgbm", feats)
    n_train = int((dataset["segment"] == "train").sum())
    assert len(oof) == n_train
    # OOF is NaN only on folds that were skipped (used=False / empty); every
    # `used` fold must contribute exactly its eval rows with finite scores.
    exp_covered = 0
    folds_geom = gv2.wf_cv_folds_v2(dataset, cfg.walk_forward)
    for train_mask, eval_mask, finfo in folds_geom:
        if finfo["used"]:
            exp_covered += int(eval_mask.sum())
    assert int(np.isfinite(oof).sum()) == exp_covered
    assert exp_covered >= 0.2 * n_train, "at least one fold must be used"
    assert len(fold_results) == cfg.walk_forward.folds
    for f, (_, _, finfo) in zip(fold_results, folds_geom):
        assert f["used"] == finfo["used"]
        if finfo["used"]:
            assert f["aucpr"] is not None or f["n_pos_eval"] == 0


# ---------------------------------------------------------------------------
# End-to-end trainer on the synthetic F3-shape store
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["lgbm", "xgb_ranker"])
def test_train_d1_end_to_end_cpu(dataset: pd.DataFrame, kind: str) -> None:
    cfg = _cpu_cfg(folds=4)
    res = trees.train_d1(
        dataset, cfg, kind, sec2asset=_sec2asset(dataset),
        families=_families(), cost_model=_cost_model(), go_ratios=_go_ratios(),
        feature_columns=F3_EXTRA_EXAMPLE)
    assert res.model_kind == kind
    assert res.wf_n_used_folds >= 1
    # T0 predictions contract
    pred = res.predictions
    assert pred is not None
    assert list(pred.columns) == gv2.PREDICTIONS_SCHEMA_V2
    assert len(pred) == len(dataset)
    for s, exp in (("train", int((dataset["segment"] == "train").sum())),
                   ("val", int((dataset["segment"] == "val").sum())),
                   ("test", int((dataset["segment"] == "test").sum()))):
        assert int((pred["segment"] == s).sum()) == exp
    assert pred["p_calibrated"].between(0.0, 1.0).all()
    assert res.threshold_result.status in ("OK", "NO_GO")
    # test is power-check only, never selection
    assert res.test_power["n_candidates"] == int(
        (dataset["segment"] == "test").sum())
    # one row per (contract_id, day) preserved
    assert pred["contract_id"].notna().all() and pred["day"].notna().all()
    assert set(res.segment_metrics) <= {"train", "val", "test"}


def test_train_d1_repeat_byte_identical(dataset: pd.DataFrame) -> None:
    cfg = _cpu_cfg(folds=4)
    cfg.lgbm.n_estimators = 20
    kwargs = dict(sec2asset=_sec2asset(dataset), families=_families(),
                  cost_model=_cost_model(), go_ratios=_go_ratios(),
                  feature_columns=F3_EXTRA_EXAMPLE)
    r1 = trees.train_d1(dataset, cfg, "lgbm", **kwargs)
    r2 = trees.train_d1(dataset, cfg, "lgbm", **kwargs)
    pd.testing.assert_frame_equal(
        r1.predictions.sort_values(["day", "contract_id"]).reset_index(drop=True),
        r2.predictions.sort_values(["day", "contract_id"]).reset_index(drop=True))
    # parquet bytes identical (repeat predict byte-identical)
    import io
    b1 = io.BytesIO(); b2 = io.BytesIO()
    r1.predictions.to_parquet(b1, index=False)
    r2.predictions.to_parquet(b2, index=False)
    assert b1.getvalue() == b2.getvalue()
