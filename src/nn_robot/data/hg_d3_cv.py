"""D3 — purged CV / imputation / sequence windows (PLAN-20261219s, pre-reg T-20261219-64).

Shared, pre-registered data plumbing for the L1–L5 model ladder on the immutable
D2 tensor cache ``df-d2-20261219`` (1,197,785 valid hourly bars, 37 features /
9 targets, 153 names, 20,087 slots, 1,589 days ≤ 2025-04-23; ``test`` ≥
2025-04-24 never read — asserted by the panel builder when a book is run).

* **Purged CV** — 8 chronological eval blocks over the *train* trading days
  (the last ≤ 15 % of days are the held ``val`` slice, used only for
  calibration / the final slice).  Purge/embargo are exact **own-bar** units
  (the pre-reg: purge = 8 own-bars of the H=8 primary target, embargo = 24
  own-bars): a train row is purged if it lies in the last ``PURGE_OWN`` own
  bars before the fold boundary, and an eval row is embargoed if it lies in the
  first ``EMBARGO_OWN`` own bars of the block.  All masks re derived here once
  and reused by every ladder step (the pre-reg "одни фолды").

* **Imputation** — one protocol for every step: per-feature median over the
  fold-train rows, applied to the full fold matrix (train + eval + windows).

* **Sequence windows** (L4/L5) — ``window_indices`` returns an ``(N, W)`` int32
  row-index matrix: ``WI[r, t]`` is the row of the ``t``-th most recent *own*
  bar of the name at row ``r`` (``t=0`` = the current bar = row ``r`` itself,
  causally clamped at the name's first bar).  Gathering the imputed features at
  ``WI`` yields the causal [N, W, F] windows without ever reading a future bar.

Pure numpy/pandas; no RNG, no I/O beyond the caller's cache load; deterministic
(row order = the cache's canonical ``(secid, day, hour)`` order, asserted).
CPU-only.  ``test`` is never read; frozen read-only; live trading forbidden.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# frozen D3 CV parameters (pre-reg T-20261219-64; do not tune)
# ---------------------------------------------------------------------------

N_FOLDS = 8                # chronological eval blocks over the train days
PURGE_OWN = 8              # own-bar purge (H=8 primary target)
EMBARGO_OWN = 24           # own-bar embargo (H+lookback margin, 24 >= 24)
SEEDS_NN = (7, 11, 15, 19, 23)      # 5 torch seeds, averaged ensemble
WINDOW_OWN = 24            # causal per-name window width for L4/L5 [24..72]
WARMUP_EVAL_DAYS = 0       # (judge-side warm-up is separate; CV has no warm-up)


def load_cache(cache_dir) -> dict:
    """Load the immutable D2 cache as (memmaps + index + names + manifest).

    Returns a dict with ``index`` (DataFrame), ``features`` (memmap N×F),
    ``targets`` (float32 memmap N×T), ``feature_names``/``target_names``
    (lists) and ``manifest`` (dict).  The coordinates / shapes are validated
    against the manifest; the per-file sha256 are *not* re-hashed here (the
    canon runner did that in D2; cheap spot-check helpers live in tests).
    The feature dtype comes from the *manifest* (``files.features.raw.dtype``):
    df-d2 = float16 (legacy), df-h1 = float32 (intentional).  Hardcoding
    float16 misread the df-h1 float32 bytes as float16 pairs (~74 % corrupted
    cells → B1/N1/softTopK trained on garbage in the first H2 run; regression
    ``test_load_cache_uses_manifest_dtype``).  Legacy manifests without the
    field fall back to float16 (features) / float32 (targets).
    """
    from pathlib import Path

    d = Path(cache_dir)
    index = pd.read_parquet(d / "index.parquet")
    fn = pd.read_json(d / "feature_names.json", typ="series").tolist()
    tn = pd.read_json(d / "target_names.json", typ="series").tolist()
    man = json_load(d / "manifest.json")
    n_rows = int(man.get("N_obs", len(index)))
    if n_rows != len(index):
        raise AssertionError(
            f"cache N_obs {n_rows} != index rows {len(index)}")
    features = np.memmap(d / "features.raw", dtype=feature_dtype(man), mode="r",
                         shape=(n_rows, len(fn)))
    targets = np.memmap(d / "targets.raw", dtype=target_dtype(man), mode="r",
                        shape=(n_rows, len(tn)))
    if not {"secid", "day", "hour", "slot_row", "name_col", "split"} <= set(index.columns):
        raise AssertionError("index.parquet missing canonical columns")
    return {
        "index": index,
        "features": features,
        "targets": targets,
        "feature_names": list(fn),
        "target_names": list(tn),
        "manifest": man,
    }


def feature_dtype(man: dict) -> np.dtype:
    """Features dtype из манифеста (files.features.raw.dtype); fallback = f16.

    df-d2 = float16 (legacy D2 canon), df-h1 = float32 (intentional; loader
    твёрдо float16 мисквалифицировал df-h1 — H2-регрессия, см. load_cache).
    """
    return _manifest_file_dtype(man, "features.raw", "float16")


def target_dtype(man: dict) -> np.dtype:
    """Targets dtype из манифеста (files.targets.raw.dtype); fallback = f32."""
    return _manifest_file_dtype(man, "targets.raw", "float32")


def _manifest_file_dtype(man: dict, fname: str, default: str) -> np.dtype:
    dtype_s = man.get("files", {}).get(fname, {}).get("dtype")
    if dtype_s:
        return np.dtype(str(dtype_s))
    return np.dtype(default)


def json_load(path):
    import json
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def own_positions(index: pd.DataFrame) -> np.ndarray:
    """(N,) 0-based own-bar position of each cache row within its name.

    The cache row order is the canonical ``(secid, day, hour)`` order (asserted
    by D2) — rows of one name are grouped and chronologically sorted, so the
    own position is the within-name cumulative count in that order.
    """
    n = len(index)
    cols = index.reset_index(drop=True)
    name = cols["name_col"].to_numpy()
    # stable per-name order: cache rows are already (day, hour)-sorted per name
    order = np.argsort(name, kind="stable")
    # verify: re-sorting by (day, hour) within a name must be identity
    day64 = pd.to_datetime(cols["day"]).to_numpy(dtype="datetime64[us]")
    chk = np.lexsort((cols["hour"].to_numpy(), day64, name))
    if not np.array_equal(chk, np.arange(n)):
        raise AssertionError("cache rows are not (secid, day, hour)-ordered")
    starts = np.flatnonzero(np.r_[True, name[1:] != name[:-1]])
    pos = np.empty(n, dtype=np.int64)
    for a, b in zip(starts, np.r_[starts[1:], n]):
        pos[a:b] = np.arange(b - a)
    return pos


def _day_rank(index: pd.DataFrame) -> np.ndarray:
    """(N,) global trading-day rank of every row (chronological, 0-based)."""
    day64 = pd.to_datetime(index["day"]).to_numpy(dtype="datetime64[us]")
    uniq, inv = np.unique(day64, return_inverse=True)
    return inv


def cv_folds(index: pd.DataFrame, *, n_folds: int = N_FOLDS,
             purge_own: int = PURGE_OWN,
             embargo_own: int = EMBARGO_OWN) -> list[dict]:
    """Vectorized purged walk-forward train/eval masks.

    Implementation: with rows sorted by ``(name, own_pos)``, for name ``j`` the
    last ``purge_own`` own bars before ``boundary`` have cumulative own count
    ``>= n_before_j - purge_own``; the first ``embargo_own`` bars of the block
    have ``n_after_j < embargo_own``.  Pure index arithmetic, deterministic.
    """
    n = len(index)
    dr = _day_rank(index)
    spl = index["split"].astype(str).to_numpy()
    pos = own_positions(index)
    name = index["name_col"].to_numpy()
    train_days = np.unique(dr[spl == "train"])
    n_tr = len(train_days)
    if n_tr < n_folds + 1:
        raise ValueError(f"needs > {n_folds} train trading days, got {n_tr}")
    c = np.array([int(round(n_tr * j / n_folds)) for j in range(n_folds + 1)],
                 dtype=np.int64)
    c = np.maximum(np.minimum(c, n_tr), 0)
    c = np.maximum.accumulate(c)
    c[-1] = n_tr

    # rows sorted by (name, own_pos): causal cum-count per name
    order = np.lexsort((pos, name))
    p_s = pos[order]
    dr_s = dr[order]
    starts = np.flatnonzero(np.r_[True, name[order][1:] != name[order][:-1]])
    ends = np.r_[starts[1:], n]

    # per-name bounds at the boundary: n_before_j = #own bars with day_rank < bnd
    # computed on the fly per fold over the (name, own_pos)-sorted axis.
    day_iso = pd.to_datetime(index["day"]).dt.strftime("%Y-%m-%d").to_numpy()
    day_of_rank = {int(r): iso for r, iso in zip(dr, day_iso)}
    folds: list[dict] = []
    for k in range(n_folds):
        lo = int(c[k])
        hi = int(c[k + 1])
        bnd = int(train_days[lo])
        lo_day = int(train_days[lo])
        hi_day = int(train_days[hi - 1]) if hi > lo else lo_day

        before = (dr_s < bnd)             # is bar before the boundary (sorted)
        after = (dr_s >= lo) & (dr_s < hi)   # is bar inside the block (sorted)
        # purge: train rows whose own-bar is in the last `purge_own` own-bars
        # before the boundary -> within-before index >= tot_before - purge_own.
        first_before = np.zeros(n, dtype=np.int64)   # own pos of the first `before` bar
        tot_before = np.zeros(n, dtype=np.int64)     # #before bars of this name
        for a, b in zip(starts, ends):
            seg = before[a:b]
            idx = np.flatnonzero(seg)
            first_before[a:b] = p_s[a + idx[0]] if len(idx) else -1
            tot_before[a:b] = int(seg.sum())
        within_before = np.where(before, p_s - np.maximum(first_before, 0), -1)
        tail = before & (within_before >= np.where(before, tot_before - purge_own, 0))
        # embargo: eval rows in the first `embargo_own` own-bars of the block.
        n_aft = np.zeros(n, dtype=np.int64)
        for a, b in zip(starts, ends):
            seg = after[a:b]
            n_aft[a:b] = np.cumsum(seg)
        within_after = np.where(after, n_aft - 1, -1)   # 0-based within block
        embo = after & (within_after < embargo_own)

        tr_mask = (spl == "train") & (dr < lo)
        # convert tail (sorted coords) -> row indices
        tail_rows = order[tail]
        tr_mask[tail_rows] = False
        ev_mask = (spl == "train") & (dr >= lo) & (dr < hi)
        embo_rows = order[embo]
        ev_mask[embo_rows] = False

        folds.append({
            "fold": int(k),
            "lo_day": int(lo_day),
            "hi_day": int(hi_day),
            "lo_day_iso": day_of_rank.get(int(lo_day)),
            "hi_day_iso": day_of_rank.get(int(hi_day)),
            "boundary_day": int(bnd),
            "boundary_iso": day_of_rank.get(int(bnd)),
            "purge_own": int(purge_own),
            "embargo_own": int(embargo_own),
            "train_mask": tr_mask,
            "eval_mask": ev_mask,
            "n_train": int(tr_mask.sum()),
            "n_eval": int(ev_mask.sum()),
            "n_train_days": int(n_tr),
            "n_eval_days": int(hi - lo),
        })
    return folds


def val_mask(index: pd.DataFrame) -> np.ndarray:
    """(N,) boolean — rows of the held-out val slice (the last ≤ 15 % days)."""
    return (index["split"].astype(str).to_numpy() == "val")


def _feature_mat(features) -> np.ndarray:
    """Materialize the features memmap as an (N, F) float32 ndarray."""
    X = np.asarray(features)
    if X.dtype != np.float32:
        X = X.astype(np.float32)
    if X.ndim != 2:
        raise AssertionError(f"features must be 2-D, got ndim={X.ndim}")
    return X


def fold_stats(features, train_mask: np.ndarray) -> dict:
    """Per-feature median (and mean/std) computed on the *fold-train* rows.

    This is the single imputation/standardization protocol (pre-reg
    T-20261219-64: "один импитный протокол — per-feature median на train-блоке
    фолда"): median imputation for every ladder step; NN steps additionally
    standardize with the same fold-train mean/std.
    """
    X = _feature_mat(features)[train_mask]
    if len(X) == 0:
        raise ValueError("empty fold-train for imputation stats")
    median = np.nanmedian(X, axis=0)
    if not np.isfinite(median).all():
        # all-NaN column (fully missing feature in fold-train) -> 0.0
        median = np.where(np.isfinite(median), median, 0.0)
    # z-score stats are computed on the *imputed* matrix (non-finite -> column
    # median) so that ±inf feature artifacts never leak into `mean`/`std`
    # (e.g. inf + (-inf) -> NaN mean => NaN z-scores, H2 df-h1 regression).
    Xi = np.where(np.isfinite(X), X, median)
    mean = np.nanmean(Xi, axis=0)
    std = np.nanstd(Xi, axis=0)
    std = np.where(np.isfinite(std) & (std >= 1e-9), std, 1.0)
    return {"median": median, "mean": mean, "std": std}


def impute(features, stats: dict, *, standardize: bool = False) -> np.ndarray:
    """Impute (median) and optionally z-score the full feature matrix.

    Returns an (N, F) float32 copy with every non-finite entry replaced by the
    fold-train median of its column; if ``standardize``, subtracts the
    fold-train mean and divides by the fold-train std.
    """
    X = _feature_mat(features).copy()
    bad = ~np.isfinite(X)
    if bad.any():
        col = np.nonzero(bad)[1]
        X[bad] = stats["median"][col]
    if standardize:
        X = (X - stats["mean"]) / stats["std"]
    return X


def window_indices(index: pd.DataFrame, window_own: int = WINDOW_OWN) -> np.ndarray:
    """(N, W) int32 row-index matrix of causal per-name windows.

    ``WI[r, j]`` (``j=0`` oldest .. ``j=W-1`` current) is the cache row id of the
    ``j``-th most recent own bar of the name at row ``r``; windows are clamped at
    the name's first bar (repeated oldest) so no index ever crosses a name
    boundary.  Gathering imputed features at ``WI`` yields the causal
    ``(N, W, F)`` tensor with no future information.
    """
    n = len(index)
    pos = own_positions(index)
    name = index["name_col"].to_numpy()
    WI = np.empty((n, window_own), dtype=np.int32)
    starts = np.flatnonzero(np.r_[True, name[1:] != name[:-1]])
    ends = np.r_[starts[1:], n]
    jj = np.arange(window_own)
    for a, b in zip(starts, ends):
        L = b - a
        t = np.arange(L)                                 # 0-based local own pos
        # most-recent window: WI[r, j] = a + max(0, t - (W-1) + j); j=W-1 is the
        # current bar, earlier columns repeat the oldest bar (causal clamp, and
        # naturally caps at the name's first bar even when L < W).
        local = np.maximum(0, t[:, None] - (window_own - 1) + jj[None, :])
        WI[a:b] = (a + local).astype(np.int32)
    return WI


def slot_groups(index: pd.DataFrame) -> dict:
    """Contiguous per-slot row grouping (stable, keyed on ``slot_row``).

    Returns ``perm`` (N,) — row ids ordered by ``(slot_row, row)`` so every
    slot's rows are contiguous; ``starts``/``ends`` (n_slots+1) segment
    boundaries; ``n_by_slot`` (n_slots,); and ``slot_of`` (N,) = slot index of
    each *permuted* row.  Used by L5 cross-sectional attention.
    """
    slot = index["slot_row"].to_numpy()
    n = len(index)
    uniq, inv = np.unique(slot, return_inverse=True)
    order = np.lexsort((np.arange(n), inv))            # stable by slot
    dp = np.flatnonzero(np.r_[True, inv[order][1:] != inv[order][:-1]])
    starts = np.r_[dp, n]
    n_by = np.diff(np.r_[dp, n])
    return {
        "perm": order.astype(np.int64),
        "starts": starts.astype(np.int64),
        "ends": np.r_[dp[1:], n].astype(np.int64),
        "n_by_slot": n_by,
        "slot_of_perm": inv[order],
    }
