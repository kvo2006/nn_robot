"""W5 (PLAN-20261206 §5) -- SG_* : log-signature / path-order features (T-20261206-05).

Hypothesis behind the block: F4 aggregates lose the *order* of the intraday
movement. The 1m lake (523 contracts) carries the day' s geometry; SG_* encodes
the *shape* of the day path -- exact (log-)signature of the 2-D path
``Z = (X, V)`` (``X`` log-price from session start, ``V`` running total
variation), running max/min, order statistics, 5-min increment autocorrelations
and cross-asset lead-lag against the per-day market path -- an incremental lift
that a *within-day* shuffle null (TRIALS item 4) removes.

PIT: bars with ``begin`` in ``[day 00:00 UTC, day + decision_utc_time)``
(strictly before the decision), exactly like M_*/G4/Q_*. Every feature is a pure
function of the day-D 5-min resampled window (no future, no cross-day
lookahead). Deterministic: no RNG/network/GPU/I-O in the feature math; same
inputs -> byte-identical values. RNG is confined to ``shuffle_signatures`` (the
pre-registered within-day permutation null, seed 2026120601..2026120621, K=21).

Signature convention. The path is the piecewise-linear interpolation of the
5-min grid points. Its (truncated) signature is computed **exactly** via the
Chen concat-exponential: ``S = exp(d_1) (x) exp(d_2) (x) ... (x) exp(d_m)`` in
the tensor algebra truncated at level 3, where ``exp(d)`` has level-1 ``d``,
level-2 ``d (x) d / 2`` and level-3 ``d (x) d (x) d / 6`` (the iterated
integrals of a single linear segment). ``(x)`` is the word-concatenation
(tensor) product: ``(A (x) B)^w = sum_{w = u|v} A^u B^v``. The object is
group-like, so the required shuffle-product identities hold exactly:
``S^{12} + S^{21} = S^1 S^2`` and ``S^1 S^{12} = 2 S^{112} + S^{121}``
(the shuffle of the word ``1`` into ``12`` gives ``{112,112,121}``, never
``211``; pre-GPU red-team audit re-verified both identities on the stored
values to machine epsilon).
(a group-like element is immediately computable and the identities pin the
implementation; the sequential fold and the closed form below are proven equal
in ``tests/test_features_signature.py::test_chen_closed_form_equivalence``).
The 14 co-ordinates are the full signature levels 1-3 of Z (2 + 4 + 8 terms);
the description "log-signature" is used loosely for the truncated signature.

Shuffle null. ``shuffle_signatures`` permutes the day' s 5-min increments with
``rng.permutation(d[1:])`` keeping ``d[0]``; the sum (hence ``X_final``/``V_final``
= level-1 terms) is invariant, while every order-dependent term changes. The
market path ``M`` is a covariate and is NOT permuted.
"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Public schema
# ---------------------------------------------------------------------------

SIGNATURE_FEATURES: list[str] = [
    # levels of the exact signature of Z=(X, V), truncated at level 3
    "sig_L1_1", "sig_L1_2",
    "sig_L2_11", "sig_L2_12", "sig_L2_21", "sig_L2_22",
    "sig_L3_111", "sig_L3_112", "sig_L3_121", "sig_L3_122",
    "sig_L3_211", "sig_L3_212", "sig_L3_221", "sig_L3_222",
    # running max / min of the log-path
    "sig_runs_max", "sig_runs_min",
    # order statistics
    "sig_tmax", "sig_tmin", "sig_up_run_len", "sig_dd_dur", "sig_recovery",
    # 5-min increment autocorrelations
    "sig_ac1", "sig_ac2",
    # cross-asset lead-lag vs the per-day market path
    "sig_corr_m", "sig_corr_mlead", "sig_corr_mlag", "sig_ll_asym",
]

SIG_FLAG = "sg_na"

# absolute 5-min bucket ids in [00:00, 16:05) -> k = 0..192 (193 buckets)
_DAY_NS = 24 * 60 * 60 * 10**9
_MINUTE_NS = 60 * 10**9
_FIVE_MIN_NS = 5 * _MINUTE_NS


def _decision_ns(hhmm: str) -> int:
    parts = hhmm.split(":")
    if len(parts) != 2:
        raise ValueError(f"decision_utc_time out of range: {hhmm!r}")
    hour, minute = int(parts[0]), int(parts[1])
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        raise ValueError(f"decision_utc_time out of range: {hhmm!r}")
    return (hour * 60 + minute) * 60 * 10**9


class SignatureConfig(BaseModel):
    """SG_* block config (``configs/features_signature.yaml`` -> ``features_signature``)."""

    feature_set: str = "F4"
    version: str = "SG/v1"
    block: str = "SG"
    decision_utc_time: str = "16:05"
    min_bars_for_features: int = Field(default=30, ge=2)
    resample_minutes: int = Field(default=5, ge=1)
    min_families_for_market: int = Field(default=2, ge=1)
    min_buckets_for_corr: int = Field(default=3, ge=2)
    grid: str = "data/processed/features_v4/F4/v1/f4.parquet"
    candles_roots: list[str] = Field(default_factory=list)
    out_root: str = "data/processed/features_v4"
    reports_root: str = "reports"
    null_marker: str = "sg_shuf"
    null_seed_start: int = 2026120601
    null_seed_end: int = 2026120621

    @classmethod
    def from_yaml(cls, path: Path | str | None = None) -> "SignatureConfig":
        import yaml

        cfg_path = Path(path) if path is not None else DEFAULT_FEATURES_SIGNATURE_YAML
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or "features_signature" not in raw:
            raise ValueError(
                f"{cfg_path}: expected a top-level 'features_signature' key")
        return cls.model_validate(raw["features_signature"])

    def null_seeds(self) -> list[int]:
        return list(range(int(self.null_seed_start), int(self.null_seed_end) + 1))


DEFAULT_FEATURES_SIGNATURE_YAML = (
    Path(__file__).resolve().parents[3] / "configs" / "features_signature.yaml")


# ---------------------------------------------------------------------------
# Exact signature (level <= 3) of the PL path with increments ``d`` (m x 2)
# ---------------------------------------------------------------------------

def _prefix_before(a: np.ndarray) -> np.ndarray:
    """``p[t] = sum_{r < t} a[r]`` (prefix sums shifted right by one)."""
    return np.concatenate(([0.0], np.cumsum(a)[:-1]))


def closed_form_signature_levels(
    d: np.ndarray,
) -> tuple[tuple[float, float], tuple[float, float, float, float], list[float]]:
    """Exact signature of a piecewise-linear 2-D path with increments ``d``.

    Returns ``(level_1, level_2, level_3)`` where level_2 is
    ``(11, 12, 21, 22)`` and level_3 the lexicographic ``111..222``.
    Proven equal to the sequential Chen concat-exponential fold in the tests.
    """
    d = np.asarray(d, dtype=np.float64)
    m = len(d)
    if m == 0:
        z = (0.0, 0.0)
        return z, z * 2, [0.0] * 8  # type: ignore[assignment]
    a0, a1 = d[:, 0], d[:, 1]

    s1 = (float(a0.sum()), float(a1.sum()))

    p0, p1 = _prefix_before(a0), _prefix_before(a1)
    s2 = (
        float(np.dot(p0, a0)) + 0.5 * float(np.dot(a0, a0)),
        float(np.dot(p0, a1)) + 0.5 * float(np.dot(a0, a1)),
        float(np.dot(p1, a0)) + 0.5 * float(np.dot(a1, a0)),
        float(np.dot(p1, a1)) + 0.5 * float(np.dot(a1, a1)),
    )

    def triple(i: int, j: int, k: int) -> float:
        a, b, c = (a0, a1)[i], (a0, a1)[j], (a0, a1)[k]
        pa = _prefix_before(a)
        # sum_{r<s<t} a_r b_s c_t = sum_t c_t * sum_{s<t} b_s * sum_{r<s} a_r
        inner = np.concatenate(([0.0], np.cumsum(b * pa)[:-1]))
        term1 = float(np.dot(c, inner))
        # 1/2 sum_{r<s} a_r b_r c_s
        term_b = 0.5 * float(np.dot(c, _prefix_before(a * b)))
        # 1/2 sum_{r<s} a_r b_s c_s
        term_c = 0.5 * float(np.dot(b * c, pa))
        # 1/6 sum_r a_r b_r c_r
        term_d = (1.0 / 6.0) * float(np.sum(a * b * c))
        return term1 + term_b + term_c + term_d

    lex = [(i, j, k) for i in (0, 1) for j in (0, 1) for k in (0, 1)]
    s3 = [triple(i, j, k) for i, j, k in lex]
    return s1, s2, s3


# word -> level-2 / level-3 feature key map
_L2_KEYS = ["11", "12", "21", "22"]
_L3_WORDS = ["".join(str(x + 1) for x in w) for w in
             [(i, j, k) for i in (0, 1) for j in (0, 1) for k in (0, 1)]]


def signature_dict_from_increments(
    d: np.ndarray,
) -> dict[str, float]:
    """14 signature co-ordinates (levels 1-3) as ``sig_L*_*`` keys."""
    s1, s2, s3 = closed_form_signature_levels(d)
    out: dict[str, float] = {
        "sig_L1_1": s1[0], "sig_L1_2": s1[1],
        **{f"sig_L2_{k}": v for k, v in zip(_L2_KEYS, s2)},
        **{f"sig_L3_{k}": v for k, v in zip(_L3_WORDS, s3)},
    }
    return out


def sequential_chen_signature(d: np.ndarray) -> dict[str, float]:
    """Reference: literal Chen concat-exponential fold (spec authoring).

    L1_new = L1 + dd;  L2_new[w] = L2 + exp2[w] + L1[first]*d[second];
    L3_new[ijk] = L3 + exp3[ijk] + L1[i]*exp2[jk] + L2[ij]*d[k].
    """
    d = np.asarray(d, dtype=np.float64)
    l1_1 = l1_2 = 0.0
    l2_11 = l2_12 = l2_21 = l2_22 = 0.0
    l3 = {"11": 0.0, "12": 0.0, "21": 0.0, "22": 0.0,
          "111": 0.0, "112": 0.0, "121": 0.0, "122": 0.0,
          "211": 0.0, "212": 0.0, "221": 0.0, "222": 0.0}
    for dx, dv in d:
        e2 = {  # exp(d) level-2 coords: d_i d_j / 2
            "11": 0.5 * dx * dx, "12": 0.5 * dx * dv,
            "21": 0.5 * dv * dx, "22": 0.5 * dv * dv}
        e3 = {  # exp(d) level-3 coords: d_i d_j d_k / 6
            "111": dx * dx * dx / 6.0, "112": dx * dx * dv / 6.0,
            "121": dx * dv * dx / 6.0, "122": dx * dv * dv / 6.0,
            "211": dv * dx * dx / 6.0, "212": dv * dx * dv / 6.0,
            "221": dv * dv * dx / 6.0, "222": dv * dv * dv / 6.0}
        n11 = l1_1 * dx + l2_11 + e2["11"]
        n12 = l1_1 * dv + l2_12 + e2["12"]
        n21 = l1_2 * dx + l2_21 + e2["21"]
        n22 = l1_2 * dv + l2_22 + e2["22"]
        n111 = l3["111"] + e3["111"] + l2_11 * dx + l1_1 * e2["11"]
        n112 = l3["112"] + e3["112"] + l2_11 * dv + l1_1 * e2["12"]
        n121 = l3["121"] + e3["121"] + l2_12 * dx + l1_1 * e2["21"]
        n122 = l3["122"] + e3["122"] + l2_12 * dv + l1_1 * e2["22"]
        n211 = l3["211"] + e3["211"] + l2_21 * dx + l1_2 * e2["11"]
        n212 = l3["212"] + e3["212"] + l2_21 * dv + l1_2 * e2["12"]
        n221 = l3["221"] + e3["221"] + l2_22 * dx + l1_2 * e2["21"]
        n222 = l3["222"] + e3["222"] + l2_22 * dv + l1_2 * e2["22"]
        l1_1, l1_2 = l1_1 + dx, l1_2 + dv
        l2_11, l2_12, l2_21, l2_22 = n11, n12, n21, n22
        l3["111"], l3["112"], l3["121"], l3["122"] = n111, n112, n121, n122
        l3["211"], l3["212"], l3["221"], l3["222"] = n211, n212, n221, n222
    out: dict[str, float] = {
        "sig_L1_1": l1_1, "sig_L1_2": l1_2,
        "sig_L2_11": l2_11, "sig_L2_12": l2_12,
        "sig_L2_21": l2_21, "sig_L2_22": l2_22,
        **{f"sig_L3_{k}": v for k, v in l3.items() if len(k) == 3},
    }
    return out


# ---------------------------------------------------------------------------
# 5-min resample of the day-D PIT window
# ---------------------------------------------------------------------------

def five_min_increments(
    close_b: Sequence[float],
    begin_off_ns: Sequence[int],
    cfg: SignatureConfig | None = None,
) -> tuple[np.ndarray, np.ndarray, int] | None:
    """5-min resample of the day-D 1m window (pure).

    ``begin_off_ns`` : per-bar offset from the day UTC midnight (ns), already
    windowed to ``[0, decision_utc_time)`` and begin-sorted. Bucket k holds the
    close of the last 1m bar in ``[k*5, (k+1)*5)`` minutes; interior empty
    buckets are forward-filled from the previous bucket. Returns ``(d, b, n1m)``
    where ``d`` are the 5-min log-return increments, ``b`` their absolute bucket
    ids (one per increment) and ``n1m`` the number of 1m bars used, or ``None``
    if the window is thin / degenerate (caller -> all-NaN row + ``sg_na=1``).
    """
    cfg = cfg if cfg is not None else SignatureConfig()
    c = np.asarray(close_b, dtype=float)
    boff = np.asarray(begin_off_ns, dtype=np.int64)
    n1m = int(len(c))
    if n1m < int(cfg.min_bars_for_features) or len(boff) != n1m:
        return None
    if not np.all(np.isfinite(c)) or np.any(c <= 0.0):
        return None
    # absolute 5-min buckets (k = 0..192 for [00:00, 16:05))
    bucket = (boff // _FIVE_MIN_NS).astype(np.int64)
    # order already begin-sorted; last close per bucket
    ub = np.unique(bucket)
    last_idx = np.searchsorted(bucket, ub, side="right") - 1
    c_last = c[last_idx]
    b_first = int(ub[0])
    b_last = int(ub[-1])
    L = b_last - b_first + 1
    # forward-fill interior empty buckets
    filled = np.full(L, np.nan)
    pos = ub - b_first
    filled[pos] = c_last
    _ff = np.nan
    for i in range(L):
        if np.isnan(filled[i]):
            filled[i] = _ff
        else:
            _ff = filled[i]
    if np.any(np.isnan(filled)) or np.any(filled <= 0.0) or L < 2:
        return None
    x = np.log(filled) - np.log(filled[0])
    d = np.diff(x)
    if not np.all(np.isfinite(d)):
        return None
    buckets_abs = np.arange(b_first + 1, b_last + 1, dtype=np.int64)
    return d, buckets_abs, n1m


# ---------------------------------------------------------------------------
# Feature maths
# ---------------------------------------------------------------------------

def _pearson(x: np.ndarray, y: np.ndarray, min_n: int) -> float:
    mask = np.isfinite(x) & np.isfinite(y)
    if int(mask.sum()) < min_n:
        return float("nan")
    xv, yv = x[mask], y[mask]
    sx, sy = float(np.std(xv)), float(np.std(yv))
    if not np.isfinite(sx) or not np.isfinite(sy) or sx <= 0.0 or sy <= 0.0:
        return float("nan")
    return float(np.corrcoef(xv, yv)[0, 1])


def _order_stats(x: np.ndarray, d: np.ndarray) -> dict[str, float]:
    """Running max/min + order statistics of the cumulative log-path ``x``."""
    n = int(len(x))
    nan = float("nan")
    out: dict[str, float] = {
        "sig_runs_max": nan, "sig_runs_min": nan,
        "sig_tmax": nan, "sig_tmin": nan, "sig_up_run_len": nan,
        "sig_dd_dur": nan, "sig_recovery": nan,
    }
    if n < 2:
        return out
    out["sig_runs_max"] = float(np.max(x))
    out["sig_runs_min"] = float(np.min(x))
    i_max = int(np.argmax(x))
    i_min = int(np.argmin(x))
    out["sig_tmax"] = float(i_max) / float(n - 1)
    out["sig_tmin"] = float(i_min) / float(n - 1)
    # max run of strictly positive increments
    m = int(len(d))
    best = 0
    cur = 0
    for i in range(m):
        if d[i] > 0.0:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 0
    out["sig_up_run_len"] = float(best)
    # max drawdown duration (bars between the running peak and the trough)
    rx = np.maximum.accumulate(x)
    dd = rx - x
    if float(np.max(dd)) <= 0.0:
        out["sig_dd_dur"] = 0.0
    else:
        trough = int(np.argmax(dd))
        peak = int(np.argmax(x[: trough + 1]))
        out["sig_dd_dur"] = float(max(0, trough - peak))
    # upward crossings of the session start level (X_0 = 0)
    crossings = int(np.sum((x[:-1] <= 0.0) & (x[1:] > 0.0)))
    out["sig_recovery"] = float(crossings)
    return out


def signature_day_features_from_increments(
    d: np.ndarray,
    buckets_abs: np.ndarray,
    market: np.ndarray | None,
    cfg: SignatureConfig | None = None,
) -> dict[str, float]:
    """All 27 SG_* features of one day from its 5-min increments (pure).

    ``buckets_abs`` : absolute 5-min bucket id of each increment (so the
    market/cross-asset arrays align). ``market`` : per-day market path over
    absolute buckets (covariate, computed elsewhere); ``None`` -> the 4 lead-lag
    features are NaN. Returns the 27 keys (missing/uncomputable -> NaN).
    """
    cfg = cfg if cfg is not None else SignatureConfig()
    nan = float("nan")
    base = {c: nan for c in SIGNATURE_FEATURES}
    d = np.asarray(d, dtype=float)
    m = int(len(d))
    if m == 0 or not np.all(np.isfinite(d)):
        return base
    buckets_abs = np.asarray(buckets_abs, dtype=np.int64)
    if len(buckets_abs) != m:
        raise ValueError(f"buckets length {len(buckets_abs)} != increments {m}")

    x = np.concatenate(([0.0], np.cumsum(d)))
    sig = signature_dict_from_increments(np.column_stack((d, np.abs(d))))
    out: dict[str, float] = {**base, **sig, **_order_stats(x, d)}

    # 5-min increment autocorrelations (lag-1 / lag-2)
    if m >= 2:
        out["sig_ac1"] = _pearson(d[1:], d[:-1], cfg.min_buckets_for_corr)
    if m >= 3:
        out["sig_ac2"] = _pearson(d[2:], d[:-2], cfg.min_buckets_for_corr)

    # cross-asset lead-lag
    if market is not None and len(market) > 0:
        M = np.asarray(market, dtype=float)
        b = buckets_abs
        out["sig_corr_m"] = _pearson(d, _take(M, b), cfg.min_buckets_for_corr)
        out["sig_corr_mlead"] = _pearson(d, _take(M, b + 1), cfg.min_buckets_for_corr)
        out["sig_corr_mlag"] = _pearson(d, _take(M, b - 1), cfg.min_buckets_for_corr)
        mlead = out["sig_corr_mlead"]
        mlag = out["sig_corr_mlag"]
        if np.isfinite(mlead) and np.isfinite(mlag):
            out["sig_ll_asym"] = float(mlead - mlag)
    else:
        out["sig_corr_m"] = nan
        out["sig_corr_mlead"] = nan
        out["sig_corr_mlag"] = nan
        out["sig_ll_asym"] = nan
    return out


def _take(M: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Gather ``M[idx]``, returning NaN for out-of-range indices."""
    out = np.full(len(idx), np.nan, dtype=np.float64)
    ok = (idx >= 0) & (idx < len(M))
    out[ok] = M[idx[ok].astype(np.int64)]
    return out


# ---------------------------------------------------------------------------
# Shuffle null (the only RNG in the module)
# ---------------------------------------------------------------------------

def shuffle_signatures(
    d: np.ndarray,
    buckets_abs: np.ndarray,
    market: np.ndarray | None,
    rng: np.random.Generator,
    cfg: SignatureConfig | None = None,
) -> dict[str, float]:
    """Within-day permutation null replicas of the 27 SG_* features.

    Permutes ``d[1:]`` (keeps ``d[0]``) so ``sum d`` and ``sum |d|`` are
    invariant (level-1 terms unchanged) while every order-dependent term
    changes. The market path is a covariate and is NOT permuted.
    """
    d = np.asarray(d, dtype=float)
    m = int(len(d))
    if m == 0:
        return {c: float("nan") for c in SIGNATURE_FEATURES}
    if m == 1:
        d_shuf = d.copy()
    else:
        d_shuf = np.concatenate((d[:1], rng.permutation(np.asarray(d[1:], dtype=float))))
    return signature_day_features_from_increments(
        d_shuf, buckets_abs, market, cfg)


# ---------------------------------------------------------------------------
# Market path (per-day mean of families)
# ---------------------------------------------------------------------------

def market_path_from_day(
    increments: Sequence[tuple[np.ndarray, np.ndarray]],
    n_buckets: int,
    min_families: int = 2,
) -> np.ndarray:
    """Per-day market path ``M`` over absolute 5-min buckets: bucket value =
    mean of the increments of the contributing front families at that bucket,
    NaN if fewer than ``min_families`` families have a finite value. ``M`` is
    the cross-asset covariate used by the lead-lag features (not permuted)."""
    if n_buckets <= 0:
        return np.zeros(0, dtype=np.float64)
    accum = np.zeros(int(n_buckets), dtype=np.float64)
    count = np.zeros(int(n_buckets), dtype=np.int64)
    for d, b in increments:
        d = np.asarray(d, dtype=float)
        b = np.asarray(b, dtype=np.int64)
        ok = (b >= 0) & (b < n_buckets) & np.isfinite(d)
        if not ok.any():
            continue
        bv = b[ok]
        np.add.at(accum, bv, d[ok])
        count[bv] += 1
    m = float(min_families)
    out = np.full(int(n_buckets), np.nan, dtype=np.float64)
    ok = count >= int(max(1, m))
    out[ok] = accum[ok] / count[ok]
    return out


# ---------------------------------------------------------------------------
# Day frame / grid attachment helpers (pure; bars + market passed in)
# ---------------------------------------------------------------------------

SIG_DAY_COLUMNS: list[str] = ["day", "n_bars", *SIGNATURE_FEATURES, SIG_FLAG]


def per_day_signature_frame(
    bars: pd.DataFrame | None,
    market_by_day: Mapping[pd.Timestamp, np.ndarray],
    cfg: SignatureConfig | None = None,
) -> pd.DataFrame:
    """One row per contract trading-day (any day present in ``bars``), the raw
    27 SG features + ``n_bars`` + ``sg_na``. Thin/invalid days are included with
    all-NaN features and ``sg_na == 1`` (a row is never dropped). Deterministic.
    ``market_by_day[day]`` : the day' s market path array (may be empty)."""
    cfg = cfg if cfg is not None else SignatureConfig()
    empty = pd.DataFrame(columns=SIG_DAY_COLUMNS)
    if bars is None or len(bars) == 0:
        return empty
    required = ("begin", "close")
    missing = [c for c in required if c not in bars.columns]
    if missing:
        raise ValueError(f"bars missing required columns {missing}")
    begin = pd.to_datetime(bars["begin"], errors="coerce", utc=True)
    keep = (~begin.isna()).to_numpy()
    if not bool(keep.any()):
        return empty
    begin = begin[keep].dt.tz_convert(None)
    cls = pd.to_numeric(bars.loc[keep, "close"], errors="coerce")
    ns = begin.astype("datetime64[ns]").to_numpy(dtype="datetime64[ns]").view("int64")
    order = np.argsort(ns, kind="stable")
    ns = ns[order]
    cs = cls.to_numpy(dtype=float)[order]
    day_ns = (ns // _DAY_NS) * _DAY_NS
    unique_days = np.unique(day_ns)
    decide_ns = _decision_ns(cfg.decision_utc_time)

    records: list[dict[str, object]] = []
    for dd in unique_days:
        lo = int(np.searchsorted(ns, dd, side="left"))
        hi = int(np.searchsorted(ns, dd + decide_ns, side="left"))
        win = ns[lo:hi] - dd
        cw = cs[lo:hi]
        m = market_by_day.get(pd.Timestamp(dd, unit="ns").normalize())
        res = five_min_increments(cw, win, cfg)
        if res is None:
            feats: dict[str, float] = {c: float("nan") for c in SIGNATURE_FEATURES}
            n_bars = int(len(win))
        else:
            d, b, n_bars = res
            feats = signature_day_features_from_increments(d, b, m, cfg)
        rec: dict[str, object] = {
            "day": pd.Timestamp(dd, unit="ns").normalize(),
            "n_bars": n_bars,
            **feats,
        }
        rec[SIG_FLAG] = 1 if not all(np.isfinite(v) for v in feats.values()) else 0
        records.append(rec)
    if not records:
        return empty
    out = pd.DataFrame(records)
    return out[SIG_DAY_COLUMNS].sort_values("day").reset_index(drop=True)


def attach_signatures_to_grid(
    keys: pd.DataFrame,
    day_frame: pd.DataFrame,
    cfg: SignatureConfig | None = None,
) -> pd.DataFrame:
    """Align the SG block to ``keys`` rows (contract_id, day) -- no drops.

    A key day absent from ``day_frame`` becomes all-NaN + ``sg_na=1`` (kept).
    Output ``contract_id, day`` + the 27 SG features + ``sg_na``; rows ==
    ``len(keys)``. Deterministic.
    """
    cfg = cfg if cfg is not None else SignatureConfig()
    if "day" not in keys.columns or "contract_id" not in keys.columns:
        raise ValueError("keys must have 'day' and 'contract_id' columns")
    need = [c for c in SIGNATURE_FEATURES + [SIG_FLAG] if c not in day_frame.columns]
    if len(day_frame) and need:
        raise ValueError(f"day_frame missing column(s) {need}")
    n = int(len(keys))
    day_v = (pd.to_datetime(keys["day"], errors="coerce", utc=True)
             .dt.tz_convert(None).dt.normalize()
             .astype("datetime64[ns]").to_numpy())
    out = pd.DataFrame(index=np.arange(n))
    out["contract_id"] = keys["contract_id"].astype(str).to_numpy()
    out["day"] = day_v

    cols = SIGNATURE_FEATURES + [SIG_FLAG]
    if len(day_frame) == 0:
        for c in cols:
            out[c] = np.nan if c != SIG_FLAG else 1
        return out[["contract_id", "day", *cols]].reset_index(drop=True)

    fdays = day_frame["day"].astype("datetime64[ns]").to_numpy()
    day_i = day_v.astype("int64")
    j = np.searchsorted(fdays.astype("int64"), day_i, side="left")
    in_frame = (j < len(fdays)) & (fdays[np.clip(j, 0, len(fdays) - 1)] == day_v)
    jj = np.clip(j, 0, len(fdays) - 1)
    for c in cols:
        vals = day_frame[c].to_numpy()
        if c == SIG_FLAG:
            out[c] = np.where(in_frame, vals[jj], 1)
        else:
            out[c] = np.where(in_frame, vals[jj].astype(float), np.nan)
    return out[["contract_id", "day", *cols]].reset_index(drop=True)


def signature_coverage_table(
    table: pd.DataFrame,
    family_of: Mapping[str, str],
) -> pd.DataFrame:
    """Per-family SG coverage over the key rows (row covered = >=1 finite
    feature). ``asset, n_rows, n_covered, coverage`` + TOTAL row."""
    if not isinstance(table, pd.DataFrame) or len(table) == 0:
        return pd.DataFrame(columns=["asset", "n_rows", "n_covered", "coverage"])
    rows = table.copy()
    rows["asset"] = rows["contract_id"].map(family_of).fillna("UNKNOWN")
    covered = rows[SIGNATURE_FEATURES].notna().any(axis=1).to_numpy()
    rows["_covered"] = covered
    g = rows.groupby("asset", sort=True).agg(
        n_rows=("day", "size"),
        n_covered=("_covered", "sum"),
    ).reset_index()
    ok_cov = g["n_rows"] > 0
    g["coverage"] = np.where(ok_cov, g["n_covered"] / g["n_rows"], np.nan)
    total = pd.DataFrame([{
        "asset": "TOTAL", "n_rows": int(len(rows)),
        "n_covered": int(covered.sum()),
        "coverage": float(covered.mean()) if len(rows) else np.nan,
    }])
    return pd.concat([g, total], ignore_index=True)
