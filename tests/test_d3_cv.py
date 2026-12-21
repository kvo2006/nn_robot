"""D3 — purged walk-forward CV / imputation / windows / slots (T-20261219-64).

Pure synthetic (no network, no GPU), CPU-only: build a small multi-name
(multi-day, multi-hour) cache index and assert the pre-registered CV/protocol
invariants:

* ``cv_folds`` — 8 blocks, chronological, disjoint eval blocks over train days,
  no val rows in eval, purge/embargo in own-bar units on the right side of each
  boundary;
* ``impute`` — median imputation from the fold-train rows only, finite output,
  z-score option;
* ``window_indices`` — causal per-name windows: newest column == the row itself,
  no future rows, no cross-name leakage, first-bar clamping;
* ``slot_groups`` — per-slot contiguous grouping.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nn_robot.data import hg_d3_cv as cvm

N = 8          # folds (pre-reg)
PURGE = 8
EMBARGO = 24


def _synthetic_index(n_names=6, n_days=120, hours=(10, 11, 12, 13, 14)):
    """Canonical (secid, day, hour) cache index with > N train days."""
    days = pd.bdate_range("2024-01-02", periods=n_days)
    rows = []
    for nm in range(n_names):
        for d in days:
            for hh in hours:
                rows.append({"secid": f"S{nm}", "day": d, "hour": hh})
    df = pd.DataFrame(rows)
    # canonical (secid, day, hour) order
    df = df.sort_values(["secid", "day", "hour"]).reset_index(drop=True)
    # slice into train/val: last 15 days -> val (by day rank)
    dv = pd.to_datetime(df["day"]).dt.strftime("%Y-%m-%d").unique()
    val_days = set(dv[int(len(dv) * 0.85):])
    df["split"] = np.where(df["day"].dt.strftime("%Y-%m-%d").isin(val_days),
                           "val", "train")
    slot = (pd.to_datetime(df["day"]).dt.strftime("%Y%m%d").astype(int) * 40
            + df["hour"])
    u, inv = np.unique(slot.to_numpy(), return_inverse=True)
    df["slot_row"] = inv
    nm = {s: i for i, s in enumerate(sorted(df["secid"].unique()))}
    df["name_col"] = df["secid"].map(nm)
    df = df[["secid", "day", "hour", "slot_row", "name_col", "split"]]
    return df.reset_index(drop=True)


@pytest.fixture(scope="module")
def idx():
    return _synthetic_index()


def test_fold_count_and_chronology(idx):
    folds = cvm.cv_folds(idx, n_folds=N, purge_own=PURGE, embargo_own=EMBARGO)
    assert len(folds) == N
    lo = [f["lo_day_iso"] for f in folds]
    hi = [f["hi_day_iso"] for f in folds]
    assert len(lo) == len(set(lo))
    # chronological block order
    starts = [f["lo_day_iso"] for f in folds]
    assert starts == sorted(starts)


def test_eval_blocks_disjoint_and_within_train(idx):
    folds = cvm.cv_folds(idx, n_folds=N, purge_own=PURGE, embargo_own=EMBARGO)
    ev = [np.flatnonzero(f["eval_mask"]).tolist() for f in folds]
    # disjoint
    seen = set()
    for e in ev:
        assert len(set(e) & seen) == 0
        seen |= set(e)
    spl = idx["split"].astype(str).to_numpy()
    for e in ev:
        assert (spl[e] == "train").all()
    # union covers some train rows; no eval in the earlier/later folds
    assert len(seen) > 0
    assert (spl[list(seen)] == "train").all()


def test_fold0_empty_train_and_no_val_in_eval(idx):
    folds = cvm.cv_folds(idx, n_folds=N, purge_own=PURGE, embargo_own=EMBARGO)
    assert folds[0]["n_train"] == 0          # warm-up by construction
    spl = idx["split"].astype(str).to_numpy()
    for f in folds:
        ev = np.flatnonzero(f["eval_mask"])
        assert not (spl[ev] == "val").any()
        tr = np.flatnonzero(f["train_mask"])
        assert not (spl[tr] == "val").any()


def test_purge_embargo_own_bar_units(idx):
    """Train rows within `purge` own-bars before the boundary and eval rows
    within `embargo` own-bars of the block must be excluded for every name."""
    folds = cvm.cv_folds(idx, n_folds=N, purge_own=PURGE, embargo_own=EMBARGO)
    pos = cvm.own_positions(idx)
    name = idx["name_col"].to_numpy()
    # 0-based trading-day rank (matches the implementation's in-variant)
    dr = np.array([int(d) - 1 for d in
                   pd.to_datetime(idx["day"]).rank(method="dense")])
    for f in folds[1:]:
        bnd = f["boundary_day"]
        tr = np.flatnonzero(f["train_mask"])
        ev = np.flatnonzero(f["eval_mask"])
        # purge side: the last `purge` own-bars before bnd of each name never
        # in train (own-bar purge = the last 8 bars of the before-segment)
        kept_pos = pos[tr]
        for nm_n in range(name.max() + 1):
            nm_tr = kept_pos[name[tr] == nm_n]
            before_bnd = pos[(dr < bnd) & (name == nm_n)]
            if len(before_bnd) == 0:
                continue
            purged_min = before_bnd.max() - PURGE + 1
            if len(nm_tr):
                assert nm_tr.max() < purged_min
        # embargo side: the first `embargo` own-bars of each name in the block
        # never in eval
        ev_pos = pos[ev]
        for nm_n in range(name.max() + 1):
            nm_ev = ev_pos[name[ev] == nm_n]
            in_blk = pos[(dr >= f["lo_day"]) & (dr < f["hi_day"])
                         & (name == nm_n)]
            if len(in_blk) == 0:
                continue
            if len(nm_ev):
                assert nm_ev.min() >= in_blk.min() + EMBARGO
    # also: every eval-adjacent train row must be purged (no leak window)
    # (covered by the per-name max check above)


def test_all_ladder_steps_share_the_same_folds(idx):
    f1 = cvm.cv_folds(idx, n_folds=N, purge_own=PURGE, embargo_own=EMBARGO)
    f2 = cvm.cv_folds(idx, n_folds=N, purge_own=PURGE, embargo_own=EMBARGO)
    for a, b2 in zip(f1, f2):
        assert np.array_equal(a["train_mask"], b2["train_mask"])
        assert np.array_equal(a["eval_mask"], b2["eval_mask"])
    # byte-reproducible fold set (module-level determinism)
    assert f1[3]["lo_day_iso"] == f2[3]["lo_day_iso"]


def test_impute_median_protocol_and_zscore(idx):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(len(idx), 5)).astype(np.float64)
    X[rng.random(X.shape) < 0.2] = np.nan
    tr_mask = idx["split"].astype(str).to_numpy() == "train"
    tr = np.flatnonzero(tr_mask)
    stats = cvm.fold_stats(X, tr_mask)
    # per-feature fold-train median is the reported stats
    for j in range(X.shape[1]):
        assert abs(float(np.nanmedian(X[tr, j])) - stats["median"][j]) < 1e-6
    Xm = cvm.impute(X, stats, standardize=False)
    assert np.isfinite(Xm).all()
    # every non-finite cell is replaced by its column's fold-train median
    bad = np.isnan(X)
    for j in range(X.shape[1]):
        maskj = bad[:, j]
        if maskj.any():
            assert np.allclose(Xm[maskj, j], stats["median"][j])
    Xz = cvm.impute(X, stats, standardize=True)
    assert np.isfinite(Xz).all()
    # z-scored fold-train rows are near zero-mean per column
    for j in range(X.shape[1]):
        assert abs(float(np.nanmean(Xz[tr, j]))) < 0.5, (j, float(np.nanmean(Xz[tr, j])))


def test_fold_stats_zscore_robust_to_inf(idx):
    """H2 df-h1 regression: genuine ±inf feature artifacts must not poison z-scores.

    ``np.nanmean`` of a column holding both +inf and -inf yields NaN
    (inf + (-inf)); the resulting ``stats['mean']`` was previously used raw in
    ``impute(standardize=True)`` => `(X - NaN) / std` made the whole column
    NaN => all-NaN NN OOF (0 finite rows, H2 df-h1 N1/softTopK smoke FAIL).
    Stats are now computed on the median-imputed matrix, so {median, mean, std}
    are finite and the z-scored output is finite, with inf cells mapped to the
    column median.

    Note (wave-closing audit): the ``±inf`` cells that originally triggered
    this fix were an *artifact of the loader dtype bug* (df-h1 float32 bytes
    read as float16 → values ≥ 65504 → ±inf), NOT feature engineering.  The
    root fix is ``load_cache`` honoring ``files.features.raw.dtype``
    (``test_load_cache_uses_manifest_dtype``); this z-score robustness fix is
    retained as defensive hardening for genuinely non-finite inputs and must
    keep its byte-behaviour for finite columns (no-op).
    """
    rng = np.random.default_rng(1)
    X = rng.normal(size=(len(idx), 4)).astype(np.float64)
    n = len(idx)
    # column 0: mix of +inf and -inf (mean would be NaN under raw nanmean)
    X[:n // 2, 0] = np.inf
    X[n // 2:, 0] = -np.inf
    # column 1: sparse inf among NaN + finite values
    X[:n // 8, 1] = np.inf
    X[n // 8:n // 4, 1] = np.nan
    # column 2: all-NaN everywhere (median -> 0, mean -> 0, std -> 1)
    X[:, 2] = np.nan
    tr_mask = idx["split"].astype(str).to_numpy() == "train"
    if not tr_mask.any():
        tr_mask = np.ones(n, bool)
    stats = cvm.fold_stats(X, tr_mask)
    assert np.isfinite(stats["median"]).all()
    assert np.isfinite(stats["mean"]).all(), (stats["mean"],)
    assert np.isfinite(stats["std"]).all()
    Xz = cvm.impute(X, stats, standardize=True)
    assert np.isfinite(Xz).all()
    # every non-finite cell (inf/NaN) maps to the z-scored column median:
    # (median - mean) / std (not the raw median — impute standardizes after)
    for j in range(X.shape[1]):
        imputed = ~np.isfinite(X[:, j])
        if imputed.any():
            z_med = (stats["median"][j] - stats["mean"][j]) / stats["std"][j]
            assert np.allclose(Xz[imputed, j], z_med), (j,)
    # finite z-scored values stay finite and bounded (mean/exact 0 not
    # guaranteed: z-score stats come from the *imputed* matrix, which differs
    # from the finite-only rows by the replaced inf/NaN cells)
    for j in range(X.shape[1]):
        fin = np.isfinite(X[:, j])
        if fin.sum():
            assert np.isfinite(Xz[fin, j]).all()
            assert abs(float(np.nanmean(Xz[fin, j]))) < 1.0, (j,)


def test_load_cache_uses_manifest_dtype(tmp_path):
    """H2 wave-closing regression: loader dtype приходит из манифеста.

    df-h1 `features.raw` — float32 (df-d2 — float16). Старый `load_cache`
    читал `features.raw` твёрдо как float16 => float32-байты читались как
    float16-пары (~74 % ячеек повреждены: cell[0,0] 63.7584 vs 0.00014) и все
    модели H2 (B1/N1/softTopK) обучались на мусоре. Тест строит два
    синтетических кэша (float16 и float32) и требует, чтобы dtype/значения
    читались по манифесту, а не по legacy-умолчанию.
    """
    import json

    n, f, t = 16, 5, 3
    rng = np.random.default_rng(7)
    X32 = rng.normal(size=(n, f)).astype(np.float32)
    X32[0, 0] = np.float32(63.7584)
    Y = rng.normal(size=(n, t)).astype(np.float32)
    idx = _synthetic_index(n_days=40).head(n).reset_index(drop=True)
    for tag, X, fdtype in (("f16", X32.astype(np.float16), "float16"),
                           ("f32", X32, "float32")):
        dd = tmp_path / tag
        dd.mkdir()
        np.asarray(X, dtype=fdtype).tofile(dd / "features.raw")
        Y.tofile(dd / "targets.raw")
        idx.to_parquet(dd / "index.parquet", index=False)
        (dd / "feature_names.json").write_text(
            json.dumps([f"f{i}" for i in range(f)]), encoding="utf-8")
        (dd / "target_names.json").write_text(
            json.dumps([f"t{i}" for i in range(t)]), encoding="utf-8")
        (dd / "manifest.json").write_text(json.dumps({
            "N_obs": n,
            "files": {"features.raw": {"dtype": fdtype},
                      "targets.raw": {"dtype": "float32"}},
        }), encoding="utf-8")
        got = cvm.load_cache(str(dd))
        L = np.asarray(got["features"])
        assert L.dtype == np.dtype(fdtype), (tag, L.dtype)
        # cell [0,0] = истинное значение (f32 — точно; f16 — с допуском)
        if fdtype == "float32":
            assert L[0, 0] == np.float32(63.7584)
        assert np.allclose(np.asarray(L[0], dtype=np.float32),
                           np.asarray(X[0], dtype=np.float32), atol=1e-3)
    # legacy-манифест без files -> fallback float16 (df-d2 поведение неизменно)
    dd = tmp_path / "legacy"
    dd.mkdir()
    X32.astype(np.float16).tofile(dd / "features.raw")
    Y.tofile(dd / "targets.raw")
    idx.to_parquet(dd / "index.parquet", index=False)
    (dd / "feature_names.json").write_text(
        json.dumps([f"f{i}" for i in range(f)]), encoding="utf-8")
    (dd / "target_names.json").write_text(
        json.dumps([f"t{i}" for i in range(t)]), encoding="utf-8")
    (dd / "manifest.json").write_text(json.dumps({"N_obs": n}), encoding="utf-8")
    got = cvm.load_cache(str(dd))
    assert np.asarray(got["features"]).dtype == np.float16



    WI = cvm.window_indices(idx, 24)
    pos = cvm.own_positions(idx)
    name = idx["name_col"].to_numpy()
    n = len(idx)
    for r in range(0, n, max(n // 7, 1)):
        w = WI[r]
        # current column == the row itself
        assert w[-1] == r
        # within the same name
        assert (name[w] == name[r]).all()
        # causal: own-position of window rows is non-increasing (oldest..current)
        p = pos[w]
        assert (np.diff(p) >= 0).all()
        # every window row is <= r chronologically (same or earlier own bar)
        assert (w <= r).all()
        # first-bar clamp: earliest window entry == name's first row eventually
        if p[0] == 0:
            assert w[0] == r - p[-1]
        else:
            assert pos[w[0]] >= 0


def test_window_width_param(idx):
    for W in (16, 24, 72):
        WI = cvm.window_indices(idx, W)
        assert WI.shape == (len(idx), W)
        assert WI.dtype == np.int32


def test_slot_groups_contiguous(idx):
    sg = cvm.slot_groups(idx)
    perm = sg["perm"]
    slot = idx["slot_row"].to_numpy()
    # permuted rows are stable-sorted by slot
    assert (slot[perm] == np.sort(slot)).all()
    n_slots = int(idx["slot_row"].max()) + 1
    # contract: starts is len G+1 ([0, b1, ..., N]), ends is len G (=[b1,...,N])
    assert len(sg["starts"]) == n_slots + 1
    assert len(sg["ends"]) == n_slots
    assert len(sg["n_by_slot"]) == n_slots
    assert int(sg["starts"][0]) == 0
    assert int(sg["starts"][-1]) == len(idx)
    assert int(sg["ends"][-1]) == len(idx)
    for i, (a, b) in enumerate(zip(sg["starts"], sg["ends"])):
        assert b > a
        assert (slot[perm[a:b]] == slot[perm[a]]).all()
        if i < n_slots - 1:
            assert b == sg["starts"][i + 1]


def test_val_mask_last_market_days(idx):
    vm = cvm.val_mask(idx)
    days = np.unique(pd.to_datetime(idx["day"]).to_numpy(dtype="datetime64[us]"))
    val_days = np.unique(pd.to_datetime(idx["day"][vm]).to_numpy(dtype="datetime64[us]"))
    share = len(val_days) / len(days)
    assert share <= 0.15 + 1e-9
    # the val slice is the *latest* days
    assert val_days[0] >= days[int(0.85 * len(days))]
