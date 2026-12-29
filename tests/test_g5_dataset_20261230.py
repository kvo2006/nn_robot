"""G5 dataset ``g5-20261230`` fast-gate tests (PLAN-20261229 rev.4 §5.1, ADR-0071).

Задача The orchestrator builds the immutable G5 dataset; these tests guard the
fast gate (≤60 s).

Tier 1 (pure, always run): module contract — frozen feature/target lists, no
dividend features, CV constants (8 folds, purge 8 / embargo 24, fit 0.85, warm-up
fold 0), split rule, COST_BP_RT / barrier constants.

Tier 2 (immutable-artifact parity, skipped without the built cache, e.g. CI
without data): manifest invariants — max day ≤ 2025-04-23, n_test=0, val ≤15 %,
per-file SHA256 vs manifest, float32 tensors, fold-0 warm-up + non-empty
eval/train row sets for folds 1..7, no all-NaN in representative train-fold
feature columns, deterministic payload_sha256 (self-consistent, excludes
generated_utc/elapsed).

NO heavy full-tensor reads (ADR-0043): nan/fold checks use the manifest and
small memmap probes only.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nn_robot.data import hg_d2h1_features as dh1   # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
G5_SCRIPT = ROOT / "scripts" / "diag" / "g5_dataset_20261230.py"
G5_DIR = ROOT / "data/processed/datasets/g5-20261230"
LOG_DIR = ROOT / "logs/g5"
MAX_PANEL_DAY = pd.Timestamp("2025-04-23 23:00")

HAVE_G5 = (G5_DIR / "manifest.json").is_file()
needs_g5 = pytest.mark.skipif(not HAVE_G5, reason="g5-20261230 absent")

B_DIV_FEATURES = ("div_ex_days_ahead", "div_decl_yield",
                  "div_decl_yield_z", "div_days_since_decl")


@pytest.fixture(scope="module")
def g5d():
    spec = importlib.util.spec_from_file_location(
        "g5_dataset_20261230", str(G5_SCRIPT))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["g5_dataset_20261230"] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_manifest(d: Path) -> dict:
    return json.loads((d / "manifest.json").read_text("utf-8"))


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# tier 1 — module contract (pure)
# ---------------------------------------------------------------------------


def test_g5_module_frozen_counts(g5d) -> None:
    assert len(g5d.FEATURE_NAMES) == 51
    assert len(set(g5d.FEATURE_NAMES)) == 51
    assert len(g5d.TARGET_NAMES) == 13
    assert len(set(g5d.TARGET_NAMES)) == 13
    assert sorted(g5d.GROUP_ORDER) == ["cal", "cross", "own"]
    assert sum(len(list(l)) for l in (g5d._OWN, g5d._CROSS, g5d._CAL)) == 51


def test_g5_no_dividend_features_in_contract(g5d) -> None:
    bad = set(g5d.FEATURE_NAMES) & set(B_DIV_FEATURES)
    assert not bad
    # производные дивидендных фич тоже запрещены (ADR-0071)
    assert not any(("div" in f) for f in g5d.FEATURE_NAMES)


def test_g5_cv_constants(g5d) -> None:
    assert g5d.N_FOLDS == 8
    assert g5d.PURGE == 8
    assert g5d.EMBARGO == 24
    assert g5d.FIT_SHARE == 0.85
    assert g5d.SEED == 20261230
    assert g5d.COST_BP_RT == dh1.COST_BP_RT == 14.5
    assert (dh1.BARRIER_SL, dh1.BARRIER_TP) == (0.02, 0.04)
    assert dh1.FILL_DELAY_MIN == 7


def test_g5_target_names_frozen(g5d) -> None:
    assert g5d.TARGET_NAMES == [
        "ret_net_h1", "ret_net_h4", "ret_net_h8", "ret_net_h24",
        "rank_pct_h8", "rank_pct_h24",
        "tp_before_sl_8", "tp_before_sl_24",
        "barrier_outcome_8", "barrier_outcome_24",
        "trend_ret_8", "signed_path_area_8", "qv_8",
    ]


def test_g5_group_json_shape(g5d) -> None:
    # каждый признак попал ровно в одну группу
    assert sorted(g5d.GROUP_MAP) == sorted(g5d.FEATURE_NAMES)
    assert len(g5d.GROUP_MAP) == 51


# ---------------------------------------------------------------------------
# tier 2 — immutable-artifact parity (skipped without the built cache)
# ---------------------------------------------------------------------------


@needs_g5
def test_g5_manifest_schema_and_split() -> None:
    man = _load_manifest(G5_DIR)
    assert man["dataset"] == "g5-20261230"
    assert man["wave"] == "G5"
    assert man["n_features"] == 51
    assert man["n_targets"] == 13
    assert man["n_names"] == 153
    assert man["seed"] == 20261230
    assert man["split"]["n_test_read"] == 0
    assert man["cv"]["n_folds"] == 8
    assert man["cv"]["purge"] == 8 and man["cv"]["embargo"] == 24
    assert man["cv"]["fit_share"] == 0.85
    assert man["cv"]["warmup_fold"] == 0


@needs_g5
def test_g5_max_day_and_no_test() -> None:
    idx = pd.read_parquet(G5_DIR / "index.parquet",
                          columns=["day", "split"])
    day = pd.to_datetime(idx["day"])
    assert day.max() <= MAX_PANEL_DAY
    assert not (idx["split"] == "test").any()
    splits = set(idx["split"].unique())
    assert splits <= {"train", "val"}


@needs_g5
def test_g5_val_days_le_15pct() -> None:
    idx = pd.read_parquet(G5_DIR / "index.parquet", columns=["day", "split"])
    day = pd.to_datetime(idx["day"]).dt.normalize()
    days = {}
    for d, s in zip(day, idx["split"]):
        days.setdefault(d, set()).add(s)
    val_days = sum(1 for st in days.values() if "val" in st)
    assert val_days / len(days) <= 0.15 + 1e-12


@needs_g5
def test_g5_files_sha256_match_manifest() -> None:
    man = _load_manifest(G5_DIR)
    for fname, meta in man["files"].items():
        p = G5_DIR / fname
        assert p.is_file(), fname
        if "sha256" in meta:
            assert _sha256(p) == meta["sha256"], fname


@needs_g5
def test_g5_tensor_schema(g5d) -> None:
    idx = pd.read_parquet(G5_DIR / "index.parquet",
                          columns=["day", "split", "slot_row"])
    n_obs = len(idx)
    man = _load_manifest(G5_DIR)
    assert man["N_obs"] == n_obs
    assert man["files"]["features.raw"]["shape"] == [n_obs, 51]
    assert man["files"]["targets.raw"]["shape"] == [n_obs, 13]
    assert man["files"]["features.raw"]["dtype"] == "float32"
    assert man["files"]["targets.raw"]["dtype"] == "float32"
    fn = json.loads((G5_DIR / "feature_names.json").read_text("utf-8"))
    tn = json.loads((G5_DIR / "target_names.json").read_text("utf-8"))
    assert fn == g5d.FEATURE_NAMES
    assert tn == g5d.TARGET_NAMES


@needs_g5
def test_g5_fold0_warmup_and_fold_sizes() -> None:
    man = _load_manifest(G5_DIR)
    folds = {f["fold"]: f for f in man["cv"]["folds"]}
    assert 0 in folds and 7 in folds
    assert folds[0]["train_slots"] == 0
    assert folds[0]["n_train_rows"] == 0
    for fi in range(1, 8):
        assert folds[fi]["n_eval_rows"] > 0, fi
        assert folds[fi]["n_train_rows"] > 0, fi
    npz = np.load(G5_DIR / "fold_indices.npz")
    for fi in range(1, 8):
        assert len(npz[f"eval_{fi}"]) == folds[fi]["n_eval_rows"], fi
        assert len(npz[f"train_{fi}"]) == folds[fi]["n_train_rows"], fi
    assert len(npz["eval_0"]) == folds[0]["n_eval_rows"]
    assert len(npz["train_0"]) == 0


@needs_g5
def test_g5_fold_indices_in_bounds() -> None:
    idx = pd.read_parquet(G5_DIR / "index.parquet", columns=["day", "split"])
    n_obs = len(idx)
    npz = np.load(G5_DIR / "fold_indices.npz")
    for k in npz.files:
        if k.startswith(("train_", "fit_", "stop_", "eval_")) and \
                k not in ("train_days",):
            a = npz[k]
            assert a.ndim == 1 and a.dtype.kind == "i", k
            assert len(np.unique(a)) == len(a), f"dup rows in {k}"
            if len(a) > 0:
                assert a.min() >= 0 and a.max() < n_obs, k


@needs_g5
def test_g5_no_allnan_in_train_fold_columns() -> None:
    """Структурный инвариант: ни одна признак-колонка не состоит ЦЕЛИКОМ из NaN
    ни в одном train-фолде (полный memmap-пробег; полного копирования нет,
    ADR-0043)."""
    npz = np.load(G5_DIR / "fold_indices.npz")
    n_rows = _load_manifest(G5_DIR)["N_obs"]
    X = np.memmap(G5_DIR / "features.raw", dtype="float32", mode="r",
                  shape=(n_rows, 51))
    for fi in range(1, 8):
        tr = npz[f"train_{fi}"]
        assert len(tr) > 0, fi
        cols_allnan = np.all(np.isnan(X[tr]), axis=0)
        assert not cols_allnan.any(), f"fold {fi} all-NaN columns"
        assert np.isfinite(X[tr]).mean() > 0.05, f"fold {fi} too sparse"


@needs_g5
def test_g5_payload_sha256_self_consistent() -> None:
    """payload_sha256 — детерминированный хэш манифеста без него самого
    (без generated_utc/elapsed) => каждая пересборка даёт тот же байт."""
    man = _load_manifest(G5_DIR)
    payload = {k: v for k, v in man.items() if k != "payload_sha256"}
    blob = json.dumps(payload, ensure_ascii=False, sort_keys=True,
                      default=str).encode("utf-8")
    assert hashlib.sha256(blob).hexdigest() == man["payload_sha256"]


@needs_g5
def test_g5_build_log_canon_eq_rerun() -> None:
    log = json.loads((LOG_DIR / "G5_DATASET_BUILD.json").read_text("utf-8"))
    assert log["dataset"] == "g5-20261230"
    assert log["invariants"] is not None
    assert all(bool(v) for v in log["invariants"].values())
    assert bool(log["canon_eq_rerun"]) is True
