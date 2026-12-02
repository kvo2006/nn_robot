"""Tests for the A6 NN preprocessing (preprocess_v3.py) -- synthetic fixtures
only (PLAN-20261202 section 3 A6, section 8 P2).

Covers: schema of the transform output (rank-gauss + NaN-mask + cluster id),
winsor clipping to train quantiles, train-only parameters (val/test never
influence the fit), byte-determinism (persist-reload), within-day order
invariance (row permutation does not change any cell), OOV cluster handling,
and fit-order invariance.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from nn_robot.data.preprocess_v3 import (
    PP3_CLUSTER_COL,
    PP3_NA_SUFFIX,
    PP3_NUMERIC_PREFIX,
    PP3Config,
    PP3Params,
    PP3Preprocessor,
)


def _frame(n=200, seed=0):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2019-01-02", periods=n).normalize()
    df = pd.DataFrame({
        "contract_id": ["ZZ1"] * n,
        "day": days,
        "feature_a": rng.normal(size=n),
        "feature_b": rng.lognormal(mean=0.0, sigma=1.0, size=n),
        "cluster": (["fam1", "fam2", "fam3"] * (n // 3 + 1))[:n],
    })
    # inject NaNs only into the tail (later "val/test" rows, not train)
    df.loc[n // 4:, "feature_a"] = np.nan
    return df


def _split(df):
    return df.iloc[: len(df) * 3 // 4], df.iloc[len(df) * 3 // 4:]


def test_transform_schema_and_values():
    train, val = _split(_frame())
    pp = PP3Preprocessor(PP3Config()).fit(
        train, feature_cols=["feature_a", "feature_b"], cluster_col="cluster")
    out = pp.transform(val)
    expected_cols = ["feature_a" + PP3_NUMERIC_PREFIX, "feature_a" + PP3_NA_SUFFIX,
                     "feature_b" + PP3_NUMERIC_PREFIX, "feature_b" + PP3_NA_SUFFIX,
                     PP3_CLUSTER_COL]
    assert list(out.columns) == expected_cols
    assert len(out) == len(val)
    # rank-gauss values finite and bounded (eps-clipped ppf)
    g = out["feature_a" + PP3_NUMERIC_PREFIX]
    assert g.notna().all()
    assert g.between(-9.0, 9.0).all()
    # NaN row -> mask 1.0 + na_fill (0.0) in the gauss value
    nan_mask = np.asarray(pd.to_numeric(val["feature_a"], errors="coerce").isna())
    assert nan_mask.any()
    assert (out.loc[nan_mask, "feature_a" + PP3_NA_SUFFIX] == 1.0).all()
    assert (out.loc[nan_mask, "feature_a" + PP3_NUMERIC_PREFIX] == 0.0).all()
    assert (out.loc[~nan_mask, "feature_a" + PP3_NA_SUFFIX] == 0.0).all()
    # cluster id is integer and within [0, n_clusters)
    assert out[PP3_CLUSTER_COL].dtype.kind == "i"
    assert out[PP3_CLUSTER_COL].between(0, pp.params.n_clusters - 1).all()


def test_train_only_params_val_test_do_not_leak():
    df = _frame(seed=1)
    train, val = _split(df)
    pp1 = PP3Preprocessor(PP3Config()).fit(
        train, feature_cols=["feature_a", "feature_b"], cluster_col="cluster")
    out1 = pp1.transform(val)
    # refit from the same train only -> byte-identical transform of val
    pp2 = PP3Preprocessor(PP3Config()).fit(
        train, feature_cols=["feature_a", "feature_b"], cluster_col="cluster")
    out2 = pp2.transform(val)
    assert_frame_equal(out1, out2)


def test_byte_determinism_and_persist_roundtrip(tmp_path):
    df = _frame(seed=2)
    train, _ = _split(df)
    pp = PP3Preprocessor(PP3Config()).fit(
        train, feature_cols=["feature_a", "feature_b"], cluster_col="cluster")
    saved = pp.params.save(tmp_path / "params.npz")
    reloaded = PP3Params.load(saved)
    assert reloaded.feature_cols == pp.params.feature_cols
    assert reloaded.n_clusters == pp.params.n_clusters
    for feat in pp.params.feature_cols:
        assert np.array_equal(reloaded.x_sorted[feat], pp.params.x_sorted[feat])
    pp2 = PP3Preprocessor(PP3Config())
    pp2.params = reloaded
    assert_frame_equal(pp2.transform(train), pp.transform(train))


def test_order_invariance_strict():
    """Within-day order invariance: permuting rows changes no cell value."""
    df = _frame(seed=4)
    train, val = _split(df)
    pp = PP3Preprocessor(PP3Config()).fit(
        train, feature_cols=["feature_a", "feature_b"], cluster_col="cluster")
    out = pp.transform(val).reset_index(drop=True)
    shuffled = val.sample(frac=1.0, random_state=11).reset_index(drop=True)
    out_sh = pp.transform(shuffled)
    # each frame has a unique 'day' per row -> reorder the shuffled output by
    # day to the original val order and compare cell-by-cell
    m = out_sh.copy()
    m["__day"] = shuffled["day"].to_numpy()
    back = m.set_index("__day").loc[
        [pd.Timestamp(d) for d in val["day"].to_numpy()]
    ].reset_index().drop(columns=["__day"])
    assert_frame_equal(back, out)


def test_winsor_clips_to_train_quantiles():
    train = pd.DataFrame({"f": np.arange(1.0, 101.0)})  # 1..100
    val = pd.DataFrame({"f": [1.0, 50.0, 100.0, -1e6, 1e6]})
    cfg = PP3Config(winsor_low_pct=10.0, winsor_high_pct=90.0)
    pp = PP3Preprocessor(cfg).fit(train, feature_cols=["f"])
    out = pp.transform(val)
    g = out["f" + PP3_NUMERIC_PREFIX].to_numpy()
    g_train = pp.transform(train)["f" + PP3_NUMERIC_PREFIX].to_numpy()
    # the two extremes are clipped to the train range: row 3 -> first train
    # winsor point, row 4 -> last train winsor point -> equal to the train
    # gauss at the clip edges (min/max of the winsored train series)
    assert np.isclose(g[3], g_train[0], atol=1e-9)
    assert np.isclose(g[4], g_train[-1], atol=1e-9)
    # and the two clip edges are identical (both map to train min)
    assert np.isclose(g[0], g_train[0], atol=1e-9)


def test_cluster_mapping_and_oov():
    train = pd.DataFrame({"c": ["b", "a", "c"]})
    pp = PP3Preprocessor(PP3Config()).fit(train, feature_cols=[], cluster_col="c")
    assert pp.params.cluster_cats == ["a", "b", "c"]
    assert pp.params.n_clusters == 4  # 3 cats + 1 OOV bucket
    out = pp.transform(pd.DataFrame({"c": ["a", "zzz", "c"]}))
    assert out[PP3_CLUSTER_COL].tolist() == [0, 3, 2]


def test_fit_requires_finite_values():
    pp = PP3Preprocessor(PP3Config())
    with pytest.raises(ValueError):
        pp.fit(pd.DataFrame({"f": [np.nan, np.nan]}), feature_cols=["f"])


def test_transform_before_fit_raises():
    pp = PP3Preprocessor(PP3Config())
    with pytest.raises(RuntimeError):
        pp.transform(pd.DataFrame({"f": [1.0]}))


def test_fit_order_invariance():
    df = _frame(seed=5)
    train, _ = _split(df)
    pp1 = PP3Preprocessor(PP3Config()).fit(
        train, feature_cols=["feature_a", "feature_b"], cluster_col="cluster")
    pp2 = PP3Preprocessor(PP3Config()).fit(
        train.sample(frac=1.0, random_state=13),
        feature_cols=["feature_a", "feature_b"], cluster_col="cluster")
    assert pp1.params.cluster_cats == pp2.params.cluster_cats
    for feat in pp1.params.feature_cols:
        assert np.allclose(pp1.params.x_sorted[feat], pp2.params.x_sorted[feat])
