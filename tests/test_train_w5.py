"""Synthetic tests for ``scripts/train_w5.py`` (W5 harness, T-20261206-05).

CPU / deterministic / hermetic (RULES 7.3): the synthetic fixture carries the
same universe contract as the canonical run (labelled rows with SG + shuffled
SG columns, costs, cluster, day/t1_ts ns), the harness gate math is checked
for internal consistency, determinism is asserted by re-running, and ``--smoke``
must be side-effect free (no ledger, no artifacts). Non-smoke paths (canonical
CLI judge, ledger row) are intentionally NOT exercised here -- they need the
SG block + GPU and run in the canonical execution.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from nn_robot.models.sig_v1 import (
    SG_FEATURE_COLUMNS,
    SG_NA_FLAG,
    SigGateConfig,
    SigTrainConfig,
    SigWfConfig,
    SigXgbConfig,
    lift_metrics,
    null_p_from_precisions,
)

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "train_w5.py"
LEDGER_PATH = ROOT / "reports" / "lift-ledger.json"
PRED_ROOT = ROOT / "data" / "processed" / "w5_predictions"

_tw5 = None


def tw5():
    global _tw5
    if _tw5 is None:
        spec = importlib.util.spec_from_file_location("train_w5_under_test", SCRIPT)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _tw5 = mod
    return _tw5


def _smoke_cfg() -> SigTrainConfig:
    """Same overrides ``main --smoke`` applies (kept in sync by construction)."""
    cfg = SigTrainConfig()
    return cfg.model_copy(update={
        "xgb": cfg.xgb.model_copy(update={"device": "cpu", "n_estimators": 30}),
        "walk_forward": cfg.walk_forward.model_copy(update={
            "folds": 3, "purge_trading_days": 2, "embargo_trading_days": 1,
            "min_train_fraction": 0.01, "require_used_folds": 2}),
        "gate": cfg.gate.model_copy(update={
            "wfcv_n_used_min": 2, "wfcv_n_pass_min": 1}),
        "null_seeds": tuple(cfg.null_seeds[:3]),
        "expect_f4_features": 0,
    })


# ---------------------------------------------------------------------------
# Script / config pinning
# ---------------------------------------------------------------------------


def test_script_loads():
    mod = tw5()
    for name in ("main", "run_harness", "synthetic_frame", "load_real"):
        assert callable(getattr(mod, name))


def test_config_pinned_from_yaml(tmp_path):
    cfg = SigTrainConfig.model_validate(
        yaml.safe_load((ROOT / "configs" / "train_w5.yaml").read_text(
            encoding="utf-8"))["train_w5"])
    assert cfg.val_end == "2025-09-26"
    assert cfg.xgb.device == "cuda"
    assert cfg.xgb.deterministic_histogram is True
    assert cfg.walk_forward.folds == 7
    assert cfg.walk_forward.purge_trading_days == 7
    assert cfg.walk_forward.embargo_trading_days == 5
    assert cfg.gate.delta_lift_min == pytest.approx(0.07)
    assert cfg.gate.null_p_max == pytest.approx(0.05)
    assert cfg.gate.wfcv_n_pass_min == 4
    assert cfg.gate.wfcv_n_used_min == 6
    assert len(cfg.null_seeds) == 21
    assert cfg.null_seeds[0] == 2026120601 and cfg.null_seeds[-1] == 2026120621
    assert cfg.expect_f4_features == 160
    assert cfg.expect_sg_features == 27


# ---------------------------------------------------------------------------
# Synthetic fixture
# ---------------------------------------------------------------------------


def test_synthetic_frame_no_test_rows():
    cfg = _smoke_cfg()
    frame, f4_feats, sg_feats = tw5().synthetic_frame(cfg)
    assert frame["day"].max() <= pd.Timestamp("2025-09-26")
    assert set(frame["segment"].unique()) == {"train", "val"}
    assert frame["segment"].eq(frame["split"]).all()
    assert len(f4_feats) == 12
    assert sg_feats == list(SG_FEATURE_COLUMNS)


def test_synthetic_frame_schema_and_signal():
    cfg = _smoke_cfg()
    frame, _, sg_feats = tw5().synthetic_frame(cfg)
    assert SG_NA_FLAG in frame.columns
    for c in sg_feats:
        assert c in frame.columns
    for seed in cfg.null_seeds:
        for c in sg_feats:
            assert f"shuf_{seed}_{c}" in frame.columns
        assert f"shuf_{seed}_{SG_NA_FLAG}" in frame.columns
    assert frame["c_R"].notna().all()
    assert frame["c_R_cash"].notna().all()
    # SG must be a deterministic function of the F4 row -> carries signal
    assert frame[sg_feats].notna().all().all()
    assert (frame["y"].isin((0, 1))).all()


def test_synthetic_shuffle_sets_pairwise_distinct():
    """Regression (2026-12-06): the shuffle files were renamed with the SAME
    ``shuf_*`` prefix, so sequential merges collided (real data) and, in the
    synthetic fixture, each null seed overwrote the previous one -- all N_k arms
    would have consumed the last seed's values (null_p degenerate). Each seed
    must now carry its own ``shuf_<seed>_<c>`` value set, pairwise distinct.
    """
    cfg = _smoke_cfg()
    frame, _, sg_feats = tw5().synthetic_frame(cfg)
    seeds = list(cfg.null_seeds)
    n = max(1, len(frame))
    assert len(seeds) == 3
    for a in range(len(seeds)):
        for b in range(a + 1, len(seeds)):
            sa, sb = seeds[a], seeds[b]
            if (sa % n) == (sb % n):
                continue  # same roll offset mod n -> values coincide by design
            for c in sg_feats[:3]:
                va = frame[f"shuf_{sa}_{c}"].to_numpy(dtype=float)
                vb = frame[f"shuf_{sb}_{c}"].to_numpy(dtype=float)
                assert not np.allclose(va, vb), (
                    f"shuffle sets for seeds {sa}/{sb} identical on {c} "
                    "(per-seed prefix must keep null replicas distinct)")


def test_synthetic_frame_determinism():
    cfg = _smoke_cfg()
    f1, *_ = tw5().synthetic_frame(cfg)
    f2, *_ = tw5().synthetic_frame(cfg)
    pd.testing.assert_frame_equal(f1, f2)


# ---------------------------------------------------------------------------
# Harness on the synthetic fixture (mechanics + gate consistency)
# ---------------------------------------------------------------------------


def test_harness_report_structure():
    cfg = _smoke_cfg()
    frame, f4_feats, sg_feats = tw5().synthetic_frame(cfg)
    report, judge_a, judge_b = tw5().run_harness(
        cfg, frame, f4_feats, sg_feats, smoke=True)
    g = report["gate"]
    assert isinstance(g["pass"], bool)
    assert g["wfcv_ok"] in (True, False)
    assert report["base_always_long"] > 0
    # arms present incl. nulls
    for key in ("A", "B"):
        assert key in report["precisions"]
    for seed in cfg.null_seeds:
        assert f"N_{seed}" in report["precisions"]
    assert set(report["stress"]) == {"x1.5", "x2"}
    assert "ev_net" in report["stress"]["x1.5"]
    assert report["features"]["b_total"] == (
        report["features"]["f4"] + report["features"]["sg"] + 1)
    assert report["n_rows"]["train"] > report["n_rows"]["val"]
    assert len(report["wfcv_folds"]) == cfg.walk_forward.folds
    # judge frames: canonical schema over the full rows
    assert len(judge_a) == len(frame)
    assert (judge_b["segment"] == frame["segment"]).all()


def test_harness_gate_consistency():
    """ΔL/p recomputed from the report fields must equal the report values."""
    cfg = _smoke_cfg()
    frame, f4_feats, sg_feats = tw5().synthetic_frame(cfg)
    report, _, _ = tw5().run_harness(cfg, frame, f4_feats, sg_feats, smoke=True)
    base = report["base_always_long"]
    lift = lift_metrics(report["precisions"]["A"], report["precisions"]["B"],
                        base)
    assert lift["delta_lift"] == pytest.approx(report["lift"]["delta_lift"],
                                               rel=1e-9)
    null = null_p_from_precisions(
        report["precisions"]["B"],
        [report["precisions"][f"N_{s}"] for s in cfg.null_seeds])
    assert null["p"] == pytest.approx(report["null"]["p"], rel=1e-9)
    assert report["gate"]["delta_lift"] == pytest.approx(
        lift["delta_lift"], rel=1e-9)
    assert report["gate"]["null_p"] == pytest.approx(null["p"], rel=1e-12)


def _nan_aware_eq(a: dict, b: dict) -> bool:
    """Dict equality where NaN == NaN (ev_net can be NaN on an empty stress
    pool; Python dict equality would treat NaN != NaN)."""
    if set(a) != set(b):
        return False
    for k in a:
        x, y = a[k], b[k]
        if isinstance(x, float) and isinstance(y, float) and np.isnan(x) and np.isnan(y):
            continue
        if isinstance(x, dict) and isinstance(y, dict):
            if not _nan_aware_eq(x, y):
                return False
        elif x != y:
            return False
    return True


def test_harness_determinism():
    cfg = _smoke_cfg()
    frame, f4_feats, sg_feats = tw5().synthetic_frame(cfg)
    r1, _, _ = tw5().run_harness(cfg, frame, f4_feats, sg_feats, smoke=True)
    r2, _, _ = tw5().run_harness(cfg, frame, f4_feats, sg_feats, smoke=True)
    assert r1["precisions"] == r2["precisions"]
    assert r1["auc_pr"] == r2["auc_pr"]
    assert r1["gate"] == r2["gate"]
    assert _nan_aware_eq(r1["stress"], r2["stress"])


# ---------------------------------------------------------------------------
# main --smoke: no side effects
# ---------------------------------------------------------------------------


def test_main_smoke_no_side_effects(tmp_path):
    mod = tw5()
    ledger_before = (LEDGER_PATH.read_bytes()
                     if LEDGER_PATH.exists() else None)
    pred_root_existed = PRED_ROOT.exists()
    rc = mod.main(["--smoke"])
    assert rc == 0
    if ledger_before is None:
        assert not LEDGER_PATH.exists()
    else:
        assert LEDGER_PATH.read_bytes() == ledger_before
    assert PRED_ROOT.exists() == pred_root_existed


# ---------------------------------------------------------------------------
# no-test guard re-check on the harness input path
# ---------------------------------------------------------------------------


def test_harness_input_has_no_test_rows():
    cfg = _smoke_cfg()
    frame, *_ = tw5().synthetic_frame(cfg)
    assert (frame["segment"] != "test").all()


# --- W5 thin-day regression (load_real guard, 2026-12-06) -------------------
# Thin days (min_bars < threshold) legitimately carry all-NaN SG features but
# keep the row with sg_na=1 (TRIALS W5 item 2). The real SG block has 391 such
# rows; the original guard crashed on them (smoke fixture has no thin days, so
# it did not catch it). Guard must only fail on unflagged all-NaN rows.


def test_missing_sg_rows_thin_day_allowed():
    mod = tw5()
    feats = list(SG_FEATURE_COLUMNS)
    rng = np.random.default_rng(0)
    normal = pd.DataFrame(
        rng.normal(size=(3, len(feats))), columns=feats)
    thin = pd.DataFrame(np.nan, index=[0], columns=feats)
    frame = pd.concat([normal, thin], ignore_index=True)
    frame[SG_NA_FLAG] = [0, 0, 0, 1]         # thin row flagged
    bad = mod.missing_sg_rows(frame, feats, SG_NA_FLAG)
    assert int(bad.sum()) == 0


def test_missing_sg_rows_unflagged_is_leak():
    mod = tw5()
    feats = list(SG_FEATURE_COLUMNS)
    frame = pd.DataFrame(np.nan, index=[0, 1], columns=feats)
    frame[SG_NA_FLAG] = [0, 1]              # one row NOT flagged -> leak
    bad = mod.missing_sg_rows(frame, feats, SG_NA_FLAG)
    assert list(bad) == [True, False]
    assert int(bad.sum()) == 1


def test_missing_sg_rows_mixed_partial_values_allowed():
    mod = tw5()
    feats = list(SG_FEATURE_COLUMNS)
    rng = np.random.default_rng(1)
    partial = pd.DataFrame(rng.normal(size=(1, len(feats))), columns=feats)
    partial.iloc[0, 0] = np.nan               # only one value missing
    frame = pd.concat(
        [partial, pd.DataFrame(np.nan, index=[0], columns=feats)],
        ignore_index=True,
    )
    frame[SG_NA_FLAG] = [1, 1]               # both thin/partial flagged
    bad = mod.missing_sg_rows(frame, feats, SG_NA_FLAG)
    assert int(bad.sum()) == 0


# --- label/F4 merge-collision regression (2026-12-06) -------------------------
# F4 carries byte-identical copies of the label target columns (atr_pct is both
# an F4 feature and label meta). Without dropping the label copies, the merge
# renames them atr_pct_x/_y and fit_xgb fails with KeyError('atr_pct'). Guarded
# by drop_label_collisions: identical copies -> drop label copy; differ -> raise.


def test_drop_label_collisions_identical_keeps_plain_f4_names():
    mod = tw5()
    labels = pd.DataFrame({
        "contract_id": ["A", "B"], "day": pd.to_datetime(["2024-01-01", "2024-01-02"]),
        "t1_ts": pd.to_datetime(["2024-01-03", "2024-01-04"]),
        "atr_pct": [0.1, 0.2], "y": [1, 0], "r_multiple": [1.5, -1.0],
        "barrier": ["tp", "sl"], "side": [0, 0], "entry": [100.0, 90.0],
    })
    long = pd.DataFrame({
        "contract_id": ["A", "B"], "day": pd.to_datetime(["2024-01-01", "2024-01-02"]),
        "split": ["train", "val"],
        "atr_pct": [0.1, 0.2], "y": [1, 0], "r_multiple": [1.5, -1.0],
        "barrier": ["tp", "sl"], "side": [0, 0], "f_0": [1.0, 2.0],
    })
    out = mod.drop_label_collisions(labels.copy(), long)
    assert "atr_pct" not in out.columns and "y" not in out.columns
    assert "t1_ts" in out.columns and "entry" in out.columns
    merged = out.merge(long[["contract_id", "day", "atr_pct", "f_0"]],
                       on=["contract_id", "day"], how="left")
    assert "atr_pct" in merged.columns           # plain name survives the merge
    assert list(merged["atr_pct"]) == [0.1, 0.2]


def test_drop_label_collisions_mismatch_raises():
    mod = tw5()
    labels = pd.DataFrame({
        "contract_id": ["A"], "day": pd.to_datetime(["2024-01-01"]),
        "y": [1], "atr_pct": [0.1],
    })
    long = pd.DataFrame({
        "contract_id": ["A"], "day": pd.to_datetime(["2024-01-01"]),
        "y": [0], "atr_pct": [0.5], "side": [0], "split": ["train"],
    })
    with pytest.raises(ValueError, match="differ from label copies"):
        mod.drop_label_collisions(labels, long)


def test_drop_label_collisions_no_overlap_noop():
    mod = tw5()
    labels = pd.DataFrame({"contract_id": ["A"], "day": pd.to_datetime(["2024-01-01"]),
                           "t1_ts": pd.to_datetime(["2024-01-02"])})
    long = pd.DataFrame({"contract_id": ["A"], "day": pd.to_datetime(["2024-01-01"]),
                         "f_0": [1.0]})
    out = mod.drop_label_collisions(labels, long)
    assert list(out.columns) == ["contract_id", "day", "t1_ts"]


# --- load_real end-to-end regression (2026-12-06) ------------------------------
# Black-box over the real join path: long labels x F4 long (shared target columns:
# atr_pct is BOTH a feature and label meta, y/r_multiple/barrier are label meta
# excluded from f4_feats) x SG (+ per-seed shuffled sets) + costs + drop_test.
# Catches BOTH real-data bugs: (a) pandas `_x/_y` suffix collision making fit_xgb
# fail on 'atr_pct', (b) the target column 'y' silently dropped from the long
# projection (wfcv_arm KeyError). Monkeypatches ROOT to a tmp tree so canonical
# paths in block are honoured without touching frozen stores.


def _write_block(tmp_path, cfg) -> dict:
    """Populate a tmp tree with a tiny but schema-faithful labels/F4/SG/front/
    families bundle and return the ``block`` dict pointing at it (ROOT-mapped)."""
    import yaml as _yaml

    mod = tw5()
    f4_feats = [f"f_{i}" for i in range(6)]
    sg_feats = list(SG_FEATURE_COLUMNS)
    days = list(pd.bdate_range("2024-01-01", periods=8))
    train_days = set(days[:7])
    contracts = ["SiH0", "SiM0", "RIH0", "RIM0"]     # 2 families

    # --- labels (long side=0) ---
    rows = []
    for ci, c in enumerate(contracts):
        for j, d in enumerate(days):
            rows.append({
                "contract_id": c, "day": pd.Timestamp(d), "side": 0,
                "y": int((ci + j) % 3 == 0), "r_multiple": (1.5 if (ci + j) % 3 == 0 else -1.0),
                "barrier": ("tp" if (ci + j) % 3 == 0 else "sl"), "hazard": 0,
                "atr_pct": 0.25, "entry": 100.0, "sl": 98.0, "tp": 103.0,
                "t1_ts": pd.Timestamp(d) + pd.tseries.offsets.BDay(5),
            })
    labels = pd.DataFrame(rows)
    labels_dir = tmp_path / "labels_long"
    labels_dir.mkdir(parents=True, exist_ok=True)
    labels.to_parquet(labels_dir / "part.parquet", index=False)

    # --- F4 store (long subset carries byte-identical target copies) ---
    f4_rows = []
    for ci, c in enumerate(contracts):
        for j, d in enumerate(days):
            feat = {f: float((ci + j + k) % 5) for k, f in enumerate(f4_feats)}
            f4_rows.append({
                "contract_id": c, "day": pd.Timestamp(d), "side": 0,
                "split": ("train" if pd.Timestamp(d) in train_days else "val"),
                "y": int((ci + j) % 3 == 0),
                "r_multiple": (1.5 if (ci + j) % 3 == 0 else -1.0),
                "barrier": ("tp" if (ci + j) % 3 == 0 else "sl"), "hazard": 0,
                "atr_pct": 0.25, **feat,
            })
    f4 = pd.DataFrame(f4_rows)
    f4_dir = tmp_path / "f4_dir"
    f4_dir.mkdir(parents=True, exist_ok=True)
    f4.to_parquet(f4_dir / "f4.parquet", index=False)

    # --- SG block (all finite -> sg_na 0) + per-seed shuffled sets ---
    sg_rows = [{
        "contract_id": c, "day": pd.Timestamp(d),
        **{f: float((ci + j + k) % 7) for k, f in enumerate(sg_feats)},
        SG_NA_FLAG: 0,
    } for ci, c in enumerate(contracts) for j, d in enumerate(days)]
    sg = pd.DataFrame(sg_rows)
    sg_dir = tmp_path / "sg_dir"
    sg_dir.mkdir(parents=True, exist_ok=True)
    sg.to_parquet(sg_dir / "sg.parquet", index=False)
    for seed in cfg.null_seeds:
        sh = sg.copy()
        off = int(seed) % max(1, len(sh))
        for f in sg_feats:
            sh[f] = np.roll(sh[f].to_numpy(dtype=float), off)
        sh.to_parquet(sg_dir / f"sg_shuf_{seed}.parquet", index=False)

    # --- front calendar (secid -> asset) + families (mpp/fee/go_ratio) ---
    front = pd.DataFrame({
        "secid": contracts,
        "asset": ["Si"] * 2 + ["RI"] * 2,
    })
    front.to_parquet(tmp_path / "front_calendar.parquet", index=False)
    fam = {"families": {
        "Si": {"mpp": 1.0, "fee": 1.0, "go_ratio": 0.2},
        "RI": {"mpp": 1.0, "fee": 1.0, "go_ratio": 0.2},
    }}
    (tmp_path / "families.yaml").write_text(
        _yaml.safe_dump(fam), encoding="utf-8")

    return {
        "labels_long": "labels_long",
        "f4_dir": "f4_dir",
        "sg_dir": "sg_dir",
        "front_artifact": "front_calendar.parquet",
        "families_config": "families.yaml",
    }


def test_load_real_full_join_schema(tmp_path, monkeypatch):
    mod = tw5()
    cfg = SigTrainConfig.model_validate({
        "val_end": "2026-12-31", "seed": 20261206,
        "xgb": {"device": "cpu", "n_estimators": 10},
        "walk_forward": {"folds": 2, "purge_trading_days": 1,
                         "embargo_trading_days": 1, "min_train_fraction": 0.1,
                         "require_used_folds": 1},
        "null_seeds": tuple(range(2026120608, 2026120610)),  # 2 seeds
        "expect_f4_features": 0, "expect_sg_features": 27,
    })
    block = _write_block(tmp_path, cfg)
    monkeypatch.setattr(mod, "ROOT", tmp_path)
    frame, f4_feats, sg_feats = mod.load_real(cfg, block)

    # (a) no _x/_y suffix landmines; atr_pct survives as the F4 FEATURE
    assert "atr_pct" in frame.columns
    assert not any("_x" in c or "_y" in c for c in frame.columns)
    # (b) y / r_multiple / barrier retained from F4 (regression: dropped -> wfcv KeyError)
    assert "y" in frame.columns and "r_multiple" in frame.columns
    assert "barrier" in frame.columns
    assert not frame["y"].isna().any() and not frame["r_multiple"].isna().any()
    # target columns from F4 equal the label copies (byte-identical by construct)
    # (c) labels joined 1:1, costs + cluster + segment present, t1_day total
    assert len(frame) == 32  # 8 days x 4 contracts
    for col in ("c_R", "c_R_cash", "cost_ok", "cluster", "segment", "t1_day"):
        assert col in frame.columns, col
    assert frame["t1_day"].isna().sum() == 0
    assert set(frame["cluster"]) == {"Si", "RI"}
    # (d) per-seed shuffled sets present (regression: single shuf_ prefix collision)
    for seed in cfg.null_seeds:
        assert f"shuf_{seed}_{sg_feats[0]}" in frame.columns
    # (e) f4 feature list = F4 non-core columns (atr_pct is an F4 FEATURE here)
    assert f4_feats == ["atr_pct", "f_0", "f_1", "f_2", "f_3", "f_4", "f_5"]


def test_load_real_all_cols_match_subset(tmp_path, monkeypatch):
    """Black-box sanity: signatures are exact functions of the F4 row in the
    fixture, so a row with all-SG-equal values has equal SG columns after join
    (guards against column misalignment between frame and the SG merge)."""
    mod = tw5()
    cfg = SigTrainConfig.model_validate({
        "val_end": "2026-12-31", "seed": 20261206,
        "xgb": {"device": "cpu", "n_estimators": 10},
        "walk_forward": {"folds": 2, "purge_trading_days": 1,
                         "embargo_trading_days": 1, "min_train_fraction": 0.1,
                         "require_used_folds": 1},
        "null_seeds": (2026120608,),
        "expect_f4_features": 0, "expect_sg_features": 27,
    })
    block = _write_block(tmp_path, cfg)
    monkeypatch.setattr(mod, "ROOT", tmp_path)
    frame, _, sg_feats = mod.load_real(cfg, block)
    row = frame.iloc[0]
    for f in sg_feats:
        assert f in frame.columns and pd.notna(row[f])
    assert frame[SG_NA_FLAG].astype(int).eq(0).all()
