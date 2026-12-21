"""B2 ``df-b1`` dataset tests (PLAN-20261221u, pre-reg T-20261221-74, wave B2).

Tier 1 (pure, always run): module contract — the frozen target list (23),
cross-section layout (31), sequence/sub-hour lengths, cost constant, sub-hour
window mapping, and a synthetic strict-prior structural probe of
``build_hourly_seq`` (the no-lookahead property of the sequence tensor).

Tier 2 (frozen-dataset parity, skipped without the built caches, e.g. CI without
data): manifest invariants (N_obs == df-h1 rows, n_names, n_test=0, hard-cut
VAL_END), df-b1 index byte-identical to df-h1 index, split domain/chronology /
val ≤ 15 % / hard-cut, tensor file schema (dtype/shape/n_nan + spot memmap
shape), the recorded canon==RERUN ×2 / df-h1 parity / seq-prior results, and a
u247/E9 "dropped" documentation check.

Heavy full-tensor reads are NOT done here (ADR-0043): nan counts come from the
manifest, only the first row of each tensor is memmap-probed.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nn_robot.data import bm_b1_dataset as bm
from nn_robot.signal.hg_portfolio_metrics import VAL_END

ROOT = Path(__file__).resolve().parents[1]
B1_DIR = ROOT / "data/processed/datasets/df-b1-20261221"
U247_DIR = ROOT / "data/processed/datasets/df-b1-u247-20261221"
DFH1_DIR = ROOT / "data/processed/datasets/df-h1-20261220"
LOG_DIR = ROOT / "logs/b2"

HAVE_B1 = (B1_DIR / "manifest.json").is_file()
needs_b1 = pytest.mark.skipif(not HAVE_B1, reason="df-b1-20261221 absent")

SPEC_TARGETS = [
    "ret_net_h16", "ret_net_h24",
    "rank_pct_h16", "rank_pct_h24",
    "barrier_SL2_TP4_H16", "barrier_SL2_TP4_H24", "barrier_SL2_TP6_H24",
    "tp_before_sl_16", "tp_before_sl_24",
    "big_2pct_H16", "big_4pct_H16", "big_6pct_H16", "big_8pct_H16",
    "big_2pct_H24", "big_4pct_H24", "big_6pct_H24", "big_8pct_H24",
    "absret_h16", "absret_h24",
    "mfe_h24", "mae_h24",
    "dir_h16", "dir_h24",
]
TENSORS = {
    "hourly_seq.raw": (3, bm.SEQ_DTYPE),          # (N, 32, 62)
    "subhour_5m.raw": (3, bm.SH_DTYPE),           # (N, 36, 8)
    "subhour_15m.raw": (3, bm.SH_DTYPE),          # (N, 12, 8)
    "subhour_auc.raw": (2, bm.SH_DTYPE),          # (N, 4)
    "cross_section.raw": (2, bm.CS_DTYPE),        # (N, 31)
    "targets.raw": (2, bm.TG_DTYPE),              # (N, 23)
}


def _load_manifest(d: Path) -> dict:
    return json.loads((d / "manifest.json").read_text("utf-8"))


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _nan_equal(a, b) -> bool:
    a, b = np.asarray(a, float), np.asarray(b, float)
    return bool(np.array_equal(np.nan_to_num(a), np.nan_to_num(b))
                and np.array_equal(np.isnan(a), np.isnan(b)))


# ---------------------------------------------------------------------------
# tier 1 — module contract (pure)
# ---------------------------------------------------------------------------


def test_b1_module_contract() -> None:
    assert bm.TARGET_NAMES == SPEC_TARGETS
    assert len(bm.TARGET_NAMES) == 23
    assert len(bm.CS_NAMES) == 31
    assert bm.SEQ_L == 32
    assert bm.SH_N5 == 36 and bm.SH_N15 == 12 and bm.SH_NFEAT == 8
    assert bm.COST_BP_RT == 14.5
    assert bm.CS_NAMES[:5] == ["rank_ret_1h", "rank_vwap_dev", "rank_vol_z",
                               "rank_rv_1m", "rank_bvc_signed_vol"]
    # window = [T_close-3h, T_close) := 36/12 buckets ending at hour+1
    for hour in (7, 10, 13, 18, 23):
        k0 = hour * 12 - 2 * 12
        assert k0 >= 0
        assert k0 + bm.SH_N5 - 1 == (hour + 1) * 12 - 1


def test_b1_seq_strict_prior_synthetic() -> None:
    """build_hourly_seq rows only carry strictly-prior own bars (+NaN pad)."""
    rng = np.random.default_rng(1)
    X = rng.normal(size=(10, 2)).astype(np.float32)
    secids = np.array(["A", "A", "A", "A", "A", "B", "B", "B", "B", "B"])
    seq = bm.build_hourly_seq(X, secids)
    assert seq.shape == (10, bm.SEQ_L, 2) and seq.dtype == np.float16
    # build_hourly_seq contract (mirrors seq_strict_prior_qa):
    #   seq[i, t] == X16[i + t - SEQ_L] when the source is the name's own bar,
    #   else NaN lead-pad; the first SEQ_L bars of each name are all-NaN.
    X16 = np.clip(X, -bm.F16_MAX, bm.F16_MAX).astype(np.float16)
    starts = np.array([0, 5])            # per-name starts in row order
    for i in range(10):
        st = int(starts[0] if i < 5 else starts[1])
        for t in range(bm.SEQ_L):
            src = i + t - bm.SEQ_L
            exp = X16[src] if src >= st else np.full(2, np.nan, np.float16)
            assert _nan_equal(seq[i, t], np.asarray(exp, np.float16))
    # the structural probe itself must pass on this correct construction
    assert bm.seq_strict_prior_qa(X, seq, secids)["pass"]


# ---------------------------------------------------------------------------
# tier 2 — df-b1 (153u)
# ---------------------------------------------------------------------------


@needs_b1
def test_b1_153u_manifest_basics() -> None:
    m = _load_manifest(B1_DIR)
    assert m["dataset"] == "df-b1-20261221"
    assert m["N_obs"] == 1_197_785
    assert m["n_names"] == 153
    assert m["n_slots"] > 0
    assert m["n_test"] == 0
    assert m["val_end"] == str(VAL_END)


@needs_b1
def test_b1_153u_index_byte_identical_to_dfh1() -> None:
    assert (B1_DIR / "index.parquet").is_file()
    assert _sha256(B1_DIR / "index.parquet") == _sha256(DFH1_DIR / "index.parquet")


@needs_b1
def test_b1_153u_index_schema_split_domain() -> None:
    idx = pd.read_parquet(B1_DIR / "index.parquet")
    assert list(idx.columns) == ["secid", "day", "hour", "slot_row", "name_col",
                                 "split"]
    assert set(idx["split"].unique()) <= {"train", "val"}
    assert idx["split"].isin(["train", "val"]).all()
    # slot_row/name_col must lie within the panel ranges reported by the manifest
    m = _load_manifest(B1_DIR)
    assert idx["slot_row"].min() >= 0 and idx["slot_row"].max() == m["n_slots"] - 1
    assert idx["name_col"].min() >= 0 and idx["name_col"].max() == m["n_names"] - 1


@needs_b1
def test_b1_153u_split_chronological_val_le_15pct_hard_cut() -> None:
    idx = pd.read_parquet(B1_DIR / "index.parquet")
    day = pd.to_datetime(idx["day"])
    tr = day[idx["split"] == "train"]
    va = day[idx["split"] == "val"]
    assert va.max() <= pd.Timestamp(VAL_END)              # hard-cut everywhere
    assert day.max() <= pd.Timestamp(VAL_END)
    assert va.dt.normalize().min() > tr.dt.normalize().max()  # chronological
    n_val = int(va.dt.normalize().nunique())
    n_tr = int(tr.dt.normalize().nunique())
    assert n_val / (n_tr + n_val) <= 0.15 + 1e-9


@needs_b1
def test_b1_153u_tensor_schema_in_manifest() -> None:
    m = _load_manifest(B1_DIR)
    for name, (ndim, _dt) in TENSORS.items():
        f = m["files"][name]
        assert f["dtype"] == str(np.dtype(_dt))
        assert len(f["shape"]) == ndim
        assert f["shape"][0] == m["N_obs"]
        assert f["n_nan"] >= 0
    assert m["N_obs"] == m["files"]["hourly_seq.raw"]["shape"][0]


@needs_b1
def test_b1_153u_tensor_spot_shapes() -> None:
    m = _load_manifest(B1_DIR)
    for name in TENSORS:
        f = m["files"][name]
        mm = np.memmap(B1_DIR / name, dtype=f["dtype"], mode="r",
                       shape=tuple(f["shape"]))
        assert mm.shape == tuple(f["shape"])
        _ = mm[0]                      # first row readable (no full read)
        del mm


@needs_b1
def test_b1_153u_canon_rerun_and_parity_recorded() -> None:
    m = _load_manifest(B1_DIR)
    assert m["references"].get("df-h1_features.raw")
    rj = LOG_DIR / "B2-build-df-b1-20261221.json"
    if not rj.is_file():
        pytest.skip("B2 build result json absent")
    d = json.loads(rj.read_text("utf-8"))
    assert d["invariants"]["canon_eq_rerun"] is True
    assert d["invariants"]["seq_strict_prior_ok"] is True
    assert all(v is True for v in d["parity_dfh1"].values())


@needs_b1
def test_b1_target_names_file_matches_spec() -> None:
    names = json.loads((B1_DIR / "target_names.json").read_text("utf-8"))
    assert names == bm.TARGET_NAMES == SPEC_TARGETS


# ---------------------------------------------------------------------------
# u247 / E9 — DROPPED (orchestrator decision 2026-12-21, Option 1+3; kill rule §0.5)
# ---------------------------------------------------------------------------
# The `df-b1-u247-20261221` dataset artifact is deliberately NOT shipped. E9
# ("universe 153 -> 247") is falsified by the 1m lake itself: of 205 candidates
# with >= 1000 trading days <= VAL_END, only 118 survive the hhr.hourly_from_1m
# QA and those are a strict subset of the 153u core (0 new names); 87 non-core
# candidates have < 500 valid hourly bars (barely +22 names if the QA floor were
# lowered to 250), and 35 of the 153u core names have < 1000 days in the 1m lake
# (unrecoverable). Evidence log kept: logs/b2/B2-build-df-b1-u247-20261221.json.


def test_b1_u247_e9_dropped() -> None:
    # a) no shipped u247 artifact — suite stays green without it
    assert not (U247_DIR / "manifest.json").is_file()
    # b) falsification numbers locked from the kept evidence log
    ev = LOG_DIR / "B2-build-df-b1-u247-20261221.json"
    if not ev.is_file():
        return
    d = json.loads(ev.read_text("utf-8"))
    u = d["universe"]
    assert u["n_selected"] == 205          # lake candidates with >= 1000 days
    assert d["dataset"]["n_names"] == 118  # survivors of the hourly QA
    assert d["dataset"]["n_test"] == 0
    sk = u["skipped"]
    assert len(sk) == u["n_selected"] - d["dataset"]["n_names"]
    # every skip is the "too few hourly bars (<500) after QA" class
    assert all("too few hourly bars" in v for v in sk.values())
