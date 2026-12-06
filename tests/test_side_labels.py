"""W2 (PLAN-20261206): side pair builder (side_labels.py).

Covers: normalize_labels (prefix/rename, PIT val_end filter, test excluded),
build_side_frame (inner merge by (contract_id, day), d_y semantics, UNKNOWN
asset fallback, segment/year), side_summary anchors (either/pooled/both/
neither/ceiling_lift), validate_side_frame invariants, attach_features
(0-drop left-join + NaN on missing).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nn_robot.data.side_labels import (
    VALID_SIDE_SCHEMA,
    attach_features,
    build_side_frame,
    normalize_labels,
    side_summary,
    validate_side_frame,
)


def _labels(side: str, n: int = 6, start: str = "2024-01-02") -> pd.DataFrame:
    dates = pd.bdate_range(start, periods=n).strftime("%Y-%m-%d")
    return pd.DataFrame({
        "contract_id": [f"{side}X0"] * n,
        "day": dates,
        "y": [0, 1, 0, 1, 0, 0][:n],
        "r_multiple": [-1.0, 1.65, 0.5, 1.65, -1.0, 0.2][:n],
    })


class TestNormalizeLabels:
    def test_rename_and_pt_filter(self):
        f = _labels("L", n=6)
        out = normalize_labels(f, prefix="long", val_end="2024-01-03", drop_test=True)
        assert {"y_long", "r_long"}.issubset(out.columns)
        assert set(out["day"]) == {"2024-01-02", "2024-01-03"}
        assert list(out.columns[:2]) == ["contract_id", "day"]

    def test_drop_test_false_keeps_all(self):
        f = _labels("L", n=6)
        out = normalize_labels(f, prefix="long", val_end="2024-01-03", drop_test=False)
        assert len(out) == 6

    def test_preserves_order_sorted(self):
        f = pd.DataFrame({
            "contract_id": ["B", "A", "A"],
            "day": ["2024-01-03", "2024-01-04", "2024-01-02"],
            "y": [0, 1, 0],
            "r_multiple": [0.1, 1.6, -1.0],
        })
        out = normalize_labels(f, prefix="long", val_end="2030-01-01")
        assert list(out["contract_id"]) == ["A", "A", "B"]
        assert list(out["day"]) == ["2024-01-02", "2024-01-04", "2024-01-03"]

    def test_missing_column_raises(self):
        with pytest.raises(ValueError, match="contract_id/day/y/r_multiple"):
            normalize_labels(pd.DataFrame({"contract_id": ["A"]}), prefix="long", val_end="x")


class TestBuildSideFrame:
    def _frames(self):
        long_s = pd.DataFrame({
            "contract_id": ["A", "A", "B", "C"],
            "day": ["2024-01-02", "2024-01-03", "2024-01-02", "2024-01-02"],
            "y_long": [0, 1, 1, 0],
            "r_long": [-1.0, 1.65, 1.65, -1.0],
        })
        short_s = pd.DataFrame({
            "contract_id": ["A", "A", "B", "D"],
            "day": ["2024-01-02", "2024-01-03", "2024-01-02", "2024-01-02"],
            "y_short": [1, 0, 1, 0],
            "r_short": [1.65, -1.0, 1.65, 0.0],
        })
        return long_s, short_s

    def test_inner_merge_and_d_y(self):
        long_s, short_s = self._frames()
        side = build_side_frame(long_s, short_s, {"A": "Si"}, train_end="2024-01-02")
        assert len(side) == 3  # C/D dropped (not in both)
        assert list(side["d_y"]) == [-1, 1, 0]
        assert list(side["d_r"]) == pytest.approx([-2.65, 2.65, 0.0])

    def test_asset_map_unknown(self):
        long_s, short_s = self._frames()
        side = build_side_frame(long_s, short_s, {}, train_end="2024-01-02")
        assert set(side["asset"].unique()) == {"UNKNOWN"}

    def test_segment_and_year(self):
        long_s, short_s = self._frames()
        side = build_side_frame(long_s, short_s, {"A": "Si"}, train_end="2024-01-02")
        seg = dict(zip(side["day"], side["segment"]))
        assert seg["2024-01-02"] == "train"
        assert seg["2024-01-03"] == "val"
        assert set(side["year"].unique()) == {"2024"}

    def test_schema_order(self):
        long_s, short_s = self._frames()
        side = build_side_frame(long_s, short_s, {"A": "Si"}, train_end="2024-01-02")
        assert list(side.columns) == VALID_SIDE_SCHEMA


class TestSideSummary:
    def test_anchors(self):
        # exact small frame: y_long [0,1], y_short [0,0]
        side = pd.DataFrame({
            "contract_id": ["A"] * 2, "day": ["2024-01-02", "2024-01-03"],
            "y_long": [0.0, 1.0], "y_short": [0.0, 0.0],
            "d_y": [0.0, 1.0], "asset": ["Si"] * 2,
        })
        s = side_summary(side)
        assert s["y_long"] == pytest.approx(0.5)
        assert s["y_short"] == pytest.approx(0.0)
        assert s["pooled"] == pytest.approx(0.25)
        assert s["neither"] == pytest.approx(0.5)
        assert s["both"] == pytest.approx(0.0)
        assert s["either"] == pytest.approx(0.5)
        assert s["ceiling_lift"] == pytest.approx(2.0)

    def test_empty_raises(self):
        with pytest.raises(ValueError, match="empty"):
            side_summary(pd.DataFrame(columns=["day"]))


class TestValidate:
    def test_ok(self):
        side = pd.DataFrame({
            "contract_id": ["A"] * 2, "day": ["d1", "d2"],
            "y_long": [0, 1], "y_short": [0, 1], "r_long": [0, 0],
            "r_short": [0, 0], "d_y": [0, 0], "d_r": [0, 0],
            "asset": ["Si"] * 2, "segment": ["train"] * 2, "year": ["2024"] * 2,
        })[VALID_SIDE_SCHEMA]
        validate_side_frame(side)  # no raise

    def test_duplicate_key_raises(self):
        side = pd.DataFrame({
            "contract_id": ["A"] * 2, "day": ["d1"] * 2,
            "y_long": [0, 0], "y_short": [0, 0], "r_long": [0, 0],
            "r_short": [0, 0], "d_y": [0, 0], "d_r": [0, 0],
            "asset": ["Si"] * 2, "segment": ["train"] * 2, "year": ["2024"] * 2,
        })[VALID_SIDE_SCHEMA]
        with pytest.raises(ValueError, match="duplicate"):
            validate_side_frame(side)

    def test_bad_d_y_raises(self):
        side = pd.DataFrame({
            "contract_id": ["A"], "day": ["d1"], "y_long": [0], "y_short": [0],
            "r_long": [0], "r_short": [0], "d_y": [2], "d_r": [0],
            "asset": ["Si"], "segment": ["train"], "year": ["2024"],
        })[VALID_SIDE_SCHEMA]
        with pytest.raises(ValueError, match="d_y"):
            validate_side_frame(side)


class TestAttachFeatures:
    def test_left_join_no_drop(self):
        side = pd.DataFrame({"contract_id": ["A", "B"], "day": ["2024-01-02"] * 2, "d_y": [1, -1]})
        feats = pd.DataFrame({"contract_id": ["A"], "day": ["2024-01-02"], "f1": [0.5]})
        out = attach_features(side, feats, feature_cols=["f1"])
        assert len(out) == 2
        assert out["f1"].tolist()[0] == pytest.approx(0.5)
        assert np.isnan(out["f1"].tolist()[1])

    def test_missing_feature_col_raises(self):
        side = pd.DataFrame({"contract_id": ["A"], "day": ["2024-01-02"], "d_y": [1]})
        feats = pd.DataFrame({"contract_id": ["A"], "day": ["2024-01-02"], "f1": [0.5]})
        with pytest.raises(ValueError, match="missing columns"):
            attach_features(side, feats, feature_cols=["f1", "nope"])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
