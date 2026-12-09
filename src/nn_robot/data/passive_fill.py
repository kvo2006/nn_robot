"""R4 passive-limit fill measurement (PLAN-20261209f wave F3, ``wip/ic-first``).

Pure measurement of the economic edge of posting limit *BUY* orders below mid
on 1-minute MOEX bars, per the pre-registered protocol ``T-20261209-03``:

* universe: shares with 1m coverage >= 0.95 (QA rule of ``ingest_shares``,
  expected 142 names) + all 523 futures contracts (report-only narrow group);
* conservative fill model: limit at ``P = mid_t - h_t``, fills only when
  ``low_{t+1} < P`` (the market goes *through* the price); fill price = P;
* PIT half-spread ``h_t`` = median of per-day Roll estimates over the previous
  ``roll_window`` trading days of the same name (0 when cov >= 0 -- Roll is
  downward biased, so this understates the edge: conservative);
* per-fill edge (telescopes): ``edge = mean(mid_{t+2..t+2+W-1}) - P``
  = ``saved - adverse_selection``, reported in basis points of P;
* tiers narrow/mid/wide by the name-level median PIT h over TRAIN only; the
  gate is evaluated on the *wide* tier;
* chronological 70/15/15 split on the union 1m day calendar; test days are
  never loaded (a ``day < test_start`` filter is applied at read time);
* day-block bootstrap (B, fixed seed) 95% CI on the per-fill mean edge;
* gate (PLAN-20261209f §4.4 / §5 F3): PASS when train mean edge >= +1.65 bp
  (n_fills >= 5000) and val >= +0.5 bp; PARTIAL in [1.0, 1.65); FAIL below 1.0.

Determinism: pure computation, no RNG except the seeded bootstrap -> stable
payload sha256 excluding ``run_id/git_sha/generated_utc/canonical`` (mirrors F1).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# configuration
# ---------------------------------------------------------------------------

# gate thresholds from PLAN §4.4 (derived, not assigned) and §5 F3
GATE_EDGE_TRAIN_BP = 1.65   # +1.65 bp/fill -> lowturn-like component reaches IR 0.40
GATE_EDGE_VAL_BP = 0.5      # val confirmation
GATE_N_FILLS_TRAIN = 5000   # sample-size floor for the train estimate
PARTIAL_EDGE_BP = 1.0       # [+1.0, +1.65) = partial credit
PARTIAL_BUDGET_N = 20       # partial requires n >= 20 (budget check per plan)

# lowturn economic anchor (PLAN §2.2 / §4.4): to reach IR 0.40 from gross 0.3451
# need +0.0909 %/мес on 5.538 turnover units -> +1.65 bp/fill; sigma 1.6529
LOWTURN_TURNOVER_UNITS = 5.538
LOWTURN_SIGMA_PCT_MO = 1.6529
LOWTURN_GROSS_PCT_MO = 0.5704
IR_TARGET_0_40 = 0.40

TERCILES = ("narrow", "mid", "wide")


class PassiveFillConfig(BaseModel):
    """Measurement knobs (all defaults fixed by the pre-registration)."""

    shares_candles_root: str = Field(
        default="data/raw/moex_shares/RUN-20261207-224128-ca68936/candles")
    futures_candles_root: str = Field(
        default="data/raw/moex_iss_v2/RUN-20261130-214437-b199927/candles")
    coverage_min: float = Field(default=0.95, ge=0.0, le=1.0)
    coverage_min_bars: int = Field(default=50, ge=1)      # QA: day "covered" if >=50 bars
    roll_window: int = Field(default=20, ge=2)            # trailing trading days for PIT h
    roll_min_valid: int = Field(default=5, ge=1)          # min valid days in the window
    roll_cov_ddof: int = Field(default=1, ge=0)           # sample covariance ddof
    roll_min_pairs: int = Field(default=2, ge=1)          # min (d,d+1) pairs per day
    residual_window: int = Field(default=5, ge=1)         # bars t+2..t+1+residual_window
    residual_min_valid: int = Field(default=3, ge=1)      # min volume>0 bars for mid mean
    train_frac: float = Field(default=0.70, gt=0.0, lt=1.0)
    val_frac: float = Field(default=0.15, gt=0.0, lt=0.5)
    bootstrap_b: int = Field(default=2000, ge=2)
    bootstrap_seed: int = Field(default=20261209, ge=0)
    gate_edge_train_bp: float = Field(default=GATE_EDGE_TRAIN_BP, gt=0.0)
    gate_edge_val_bp: float = Field(default=GATE_EDGE_VAL_BP, ge=0.0)
    gate_n_fills_train: int = Field(default=GATE_N_FILLS_TRAIN, ge=1)
    partial_edge_bp: float = Field(default=PARTIAL_EDGE_BP, gt=0.0)
    partial_budget_n: int = Field(default=PARTIAL_BUDGET_N, ge=1)
    lowturn_turnover_units: float = Field(default=LOWTURN_TURNOVER_UNITS, gt=0.0)
    lowturn_sigma_pct_mo: float = Field(default=LOWTURN_SIGMA_PCT_MO, gt=0.0)
    lowturn_gross_pct_mo: float = Field(default=LOWTURN_GROSS_PCT_MO, gt=0.0)

    # internal runtime limits (not science targets)
    max_rows_per_name: int = Field(default=5_000_000, ge=1)
    max_fills_heap: int = Field(default=60_000_000, ge=1)

    @classmethod
    def from_yaml(cls, path: Any = None) -> "PassiveFillConfig":
        """Load from a YAML file with a top-level ``passive_fill`` key.

        Defaults to ``configs/passive_fill.yaml`` when ``path`` is None (mirrors
        ``LedgerConfig.from_yaml``)."""
        import yaml

        cfg_path = Path(path if path is not None
                        else "configs/passive_fill.yaml")
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or "passive_fill" not in raw:
            raise ValueError(f"{cfg_path}: expected a top-level 'passive_fill' key")
        return cls.model_validate(raw["passive_fill"])


# ---------------------------------------------------------------------------
# split
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DaySplit:
    """Chronological 70/15/15 boundaries in *date* space."""

    train_start: date
    val_start: date
    test_start: date
    n_train: int
    n_val: int
    n_test: int
    total: int

    def segment_of(self, d: date) -> str:
        if d < self.val_start:
            return "train"
        if d < self.test_start:
            return "val"
        return "test"

    def as_payload(self) -> dict:
        return {
            "train_start": str(self.train_start),
            "val_start": str(self.val_start),
            "test_start": str(self.test_start),
            "n_train": int(self.n_train),
            "n_val": int(self.n_val),
            "n_test": int(self.n_test),
            "total": int(self.total),
            "val_frac": round(self.n_val / self.total, 6),
            "test_frac": round(self.n_test / self.total, 6),
            "chronology_ok": self.chronology_ok(),
        }

    def chronology_ok(self) -> bool:
        return self.train_start <= self.val_start <= self.test_start


def split_on_days(days: Sequence[date], val_frac: float,
                  test_frac: float) -> DaySplit:
    """Chronological split on a sorted *day* axis (asserts chronology)."""
    days = sorted(set(days))
    if len(days) < 30:
        raise ValueError(f"day grid too small: {len(days)}")
    total = len(days)
    n_val = int(math.floor(val_frac * total + 1e-9))
    n_test = int(math.floor(test_frac * total + 1e-9))
    if total - n_val - n_test < 3:
        raise ValueError("train segment too small after split")
    n_train = total - n_val - n_test
    val_start = days[n_train]
    test_start = days[n_train + n_val]
    return DaySplit(train_start=days[0], val_start=val_start,
                    test_start=test_start, n_train=n_train, n_val=n_val,
                    n_test=n_test, total=total)


# ---------------------------------------------------------------------------
# universe (QA coverage rule, mirrors ingest_shares.qa_candles_coverage)
# ---------------------------------------------------------------------------

def _read_days_small(path: Path) -> pd.Series:
    """day-normalized begin for coverage (tz-aware UTC -> naive dates)."""
    df = pd.read_parquet(path, columns=["begin"])
    b = df["begin"]
    if getattr(b.dt, "tz", None) is not None:
        b = b.dt.tz_localize(None)
    return b.dt.normalize()


def coverage_of(name: str, root: str, coverage_min_bars: int) -> float:
    """One name's 1m coverage (QA rule), 0.0 when the file is missing/empty."""
    path = Path(root) / name / "1m.parquet"
    if not path.exists():
        return 0.0
    b = _read_days_small(path)
    if len(b) == 0:
        return 0.0
    counts = b.value_counts()
    covered = int((counts >= coverage_min_bars).sum())
    return covered / len(counts)


def universe_names(root: str, coverage_min: float,
                   coverage_min_bars: int,
                   limit: int | None = None) -> list[str]:
    """Sorted names with 1m coverage >= threshold (deterministic from files)."""
    root = Path(root)
    out: list[str] = []
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        cov = coverage_of(d.name, str(root), coverage_min_bars)
        if cov >= coverage_min:
            out.append(d.name)
            if limit is not None and len(out) >= limit:
                break
    return sorted(out)


# ---------------------------------------------------------------------------
# Roll PIT half-spread
# ---------------------------------------------------------------------------

def day_roll_half_spread(close: np.ndarray, day: np.ndarray, *,
                         ddof: int = 1, min_pairs: int = 2) -> dict:
    """Per-day Roll half-spread (price units) for one name.

    ``day`` is an array of normalized day ordinals (e.g. ``Timestamp.as_unit("D").view("i8")``
    or plain integers).  Per day: ``cov = cov(delta_t, delta_{t+1})`` over
    consecutive *same-day* 1m close-to-close changes; ``h = sqrt(max(0, -cov))``
    (Roll 1984).  Returns ``{day_ord: h_float}`` skipping days with too few pairs
    or NaN cov.
    """
    close = np.asarray(close, dtype=float)
    day = np.asarray(day)
    delta = np.empty_like(close)
    delta[0] = np.nan
    delta[1:] = np.diff(close)
    # nullify cross-day deltas
    cross = day[1:] != day[:-1]
    delta[1:][cross] = np.nan
    # consecutive pairs (delta_t, delta_{t+1}) within a day: need both finite and
    # delta_{t+1} not a cross-day boundary (delta_t+1 is from t+1)
    n = len(close)
    x0 = delta[:-1]
    x1 = delta[1:]
    valid = ~(np.isnan(x0) | np.isnan(x1)) & (day[1:] == day[:-1])
    pairs_day = day[:-1][valid]
    px0 = x0[valid]
    px1 = x1[valid]
    out: dict = {}
    if len(pairs_day) == 0:
        return out
    uniq, inv = np.unique(pairs_day, return_inverse=True)
    for i, u in enumerate(uniq):
        m = inv == i
        if int(m.sum()) < min_pairs:
            continue
        a = px0[m]
        b = px1[m]
        # sample covariance
        am, bm = a - a.mean(), b - b.mean()
        cov = float(am @ bm) / (len(a) - ddof)
        if not np.isfinite(cov):
            continue
        out[int(u)] = float(math.sqrt(max(0.0, -cov)))
    return out


def pit_h_per_bar(days: np.ndarray, roll_by_day: Mapping[int, float], *,
                  window: int = 20, min_valid: int = 5) -> np.ndarray:
    """PIT half-spread per bar: median of per-day Roll over the previous
    ``window`` *trading days of the same name* (uses only days strictly before
    the bar's own day).  NaN when fewer than ``min_valid`` valid prior days."""
    days = np.asarray(days)
    uniq = np.unique(days)
    pos = {int(u): i for i, u in enumerate(uniq)}
    day_idx = np.array([pos[int(d)] for d in days], dtype=np.int64)
    win_h = np.full(len(uniq), np.nan)
    for i in range(len(uniq)):
        lo = max(0, i - window)
        vals = [np.float64(roll_by_day[int(uniq[j])]) for j in range(lo, i)
                if int(uniq[j]) in roll_by_day]
        vals = [v for v in vals if np.isfinite(v)]
        if len(vals) >= min_valid:
            win_h[i] = np.median(vals)
    return win_h[day_idx]


# ---------------------------------------------------------------------------
# fill simulation
# ---------------------------------------------------------------------------

@dataclass
class NameResult:
    """Per-name measurement record (fills only; attempts/counts carried)."""

    name: str
    group: str                 # "share" | "futures"
    tier: str | None           # narrow/mid/wide for shares, "futures" for futures
    train_median_h: float | None  # name-level median PIT h over train days
    n_attempts_train: int
    n_attempts_val: int
    n_fills_train: int
    n_fills_val: int
    n_test_bars_dropped: int
    fills_day: np.ndarray      # day ordinal, one per fill (train+val)
    fills_seg: np.ndarray      # 0=train 1=val
    fills_edge_bp: np.ndarray  # mean(mid t+2..t+W) - P  in bps of P
    fills_saved_bp: np.ndarray
    fills_as_bp: np.ndarray
    fills_h_bp: np.ndarray
    fills_month: np.ndarray    # year*12+month ordinal (0-based month), for sleeve IR


def _month_ord(d64: np.ndarray) -> np.ndarray:
    """year*12+month (0-based) from a datetime64[ns] array -- deterministic."""
    d = np.asarray(d64)
    y = d.astype("datetime64[Y]").astype(np.int64) + 1970
    mo = d.astype("datetime64[M]").astype(np.int64) % 12
    return (y - 1970) * 12 + mo


def simulate_name(high, low, close, volume, h, days, day_ord, cfg,
                  split: DaySplit, group: str) -> dict:
    """Vectorised per-bar fill simulation for one name (train+val only).

    ``days``   -- naive normalized datetime64 array of bar day (month grouping);
    ``day_ord``-- plain ``date.toordinal()`` int array (segmentation).
    Returns the ``NameResult``-style dict.
    """
    high = np.asarray(high, dtype=float)
    low = np.asarray(low, dtype=float)
    close = np.asarray(close, dtype=float)
    volume = np.asarray(volume, dtype=float)
    h = np.asarray(h, dtype=float)
    days = np.asarray(days)
    day_ord = np.asarray(day_ord, dtype=np.int64)

    n = len(high)
    if n >= int(cfg.max_rows_per_name):
        raise ValueError(f"name rows {n} exceed max_rows_per_name")
    W = int(cfg.residual_window)
    k_start = 2
    k_end = k_start + W - 1
    if n - 1 < k_end:
        return _empty_result(group)

    mid = (high + low) / 2.0
    vol_pos = volume > 0

    # candidate bar t: P defined, volume>0 at t and t+1, residual window inside
    # the same day, and enough volume>0 residual bars for the mid mean
    cand = np.zeros(n, dtype=bool)
    cand[: n - k_end] = (day_ord[: n - k_end] == day_ord[k_end:])
    cand &= np.isfinite(h) & np.isfinite(mid)
    cand &= vol_pos
    cand &= np.append(vol_pos[1:], False)
    cand[-1] = False

    P = mid - h

    # residual (t+2..t+k_end) volume-positive mid mean; same day by ``cand``
    sum_mid_after = np.zeros(n)
    cnt_after = np.zeros(n, dtype=np.int32)
    for k in range(k_start, k_end + 1):
        segv = np.where(vol_pos[k:n], mid[k:n], 0.0)
        sl = n - k
        sum_mid_after[:sl] += segv
        cnt_after[:sl] += vol_pos[k:n].astype(np.int32)
    mean_mid_after = np.full(n, np.nan)
    ok_after = cnt_after >= int(cfg.residual_min_valid)
    mean_mid_after[ok_after] = sum_mid_after[ok_after] / cnt_after[ok_after]
    cand &= ok_after

    # fill: market goes *through* our limit on the next bar (strict)
    low_next = np.append(low[1:], np.nan)
    filled = cand & (low_next < P)
    filled[-1] = False

    idx = np.flatnonzero(filled)
    nf = len(idx)

    val_ord = np.int64(split.val_start.toordinal())
    seg = (day_ord >= val_ord).astype(np.int64)   # 0=train 1=val
    seg = np.minimum(seg, 1)

    def bps(v: np.ndarray) -> np.ndarray:
        out = np.full(n, np.nan)
        np.divide(v, P, out=out, where=np.isfinite(P))
        return out * 1e4

    mid_next = np.append(mid[1:], np.nan)
    saved_next = mid_next - P
    as_next = mid_next - mean_mid_after
    edge_v = mean_mid_after - P           # = saved_next - as_next (telescopes)

    n_attempts_tr = int((cand & (seg == 0)).sum())
    n_attempts_va = int((cand & (seg == 1)).sum())

    # train-day median PIT h (name-level, for tier assignment)
    h_train = h[seg == 0]
    med_h = float(np.nanmedian(h_train)) if np.isfinite(h_train).any() else None

    if nf == 0:
        r = _empty_result(group)
        r["n_attempts_train"] = n_attempts_tr
        r["n_attempts_val"] = n_attempts_va
        r["train_median_h"] = med_h
        return r

    return {
        "fills_day": day_ord[idx],
        "fills_seg": seg[idx],
        "fills_edge_bp": bps(edge_v)[idx],
        "fills_saved_bp": bps(saved_next)[idx],
        "fills_as_bp": bps(as_next)[idx],
        "fills_h_bp": bps(h)[idx],
        "fills_month": _month_ord(days[idx]),
        "n_fills_train": int((seg[idx] == 0).sum()),
        "n_fills_val": int((seg[idx] == 1).sum()),
        "n_attempts_train": n_attempts_tr,
        "n_attempts_val": n_attempts_va,
        "train_median_h": med_h,
    }


def _empty_result(group: str) -> dict:
    return {
        "fills_day": np.zeros(0, dtype=np.int64),
        "fills_seg": np.zeros(0, dtype=np.int64),
        "fills_edge_bp": np.zeros(0, dtype=float),
        "fills_saved_bp": np.zeros(0, dtype=float),
        "fills_as_bp": np.zeros(0, dtype=float),
        "fills_h_bp": np.zeros(0, dtype=float),
        "fills_month": np.zeros(0, dtype=np.int64),
        "n_fills_train": 0, "n_fills_val": 0,
        "n_attempts_train": 0, "n_attempts_val": 0,
        "train_median_h": None,
    }


# ---------------------------------------------------------------------------
# tiers
# ---------------------------------------------------------------------------

def assign_tiers(medians: Mapping[str, float | None]) -> dict[str, str]:
    """Terciles (narrow/mid/wide) over per-name train-median PIT h.

    Deterministic rule: q = np.quantile(meds, [1/3, 2/3], 'linear');
    narrow: med <= q2_low_below... precise:
        narrow if med <= q1; mid if q1 < med <= q2; wide if med > q2.
    Names with no valid median -> 'none' (excluded from the gate).
    """
    items = {k: v for k, v in medians.items() if v is not None}
    if not items:
        return {k: "none" for k in medians}
    meds = np.array(sorted(items.values()), dtype=float)
    q1 = float(np.quantile(meds, 1 / 3))
    q2 = float(np.quantile(meds, 2 / 3))
    out: dict[str, str] = {}
    for k, v in medians.items():
        if v is None:
            out[k] = "none"
        elif v <= q1:
            out[k] = "narrow"
        elif v <= q2:
            out[k] = "mid"
        else:
            out[k] = "wide"
    return out


# ---------------------------------------------------------------------------
# aggregation + gate
# ---------------------------------------------------------------------------

@dataclass
class TierStats:
    tier: str
    segment: str
    n_fills: int
    n_attempts: int
    fill_rate: float
    edge_bp_mean: float
    edge_bp_median: float
    edge_bp_ci: tuple[float, float] | None
    saved_bp_mean: float
    as_bp_mean: float
    h_bp_mean: float
    n_days: int
    n_names: int
    sleeve_ir: float | None
    n_months: int

    def as_payload(self) -> dict:
        return {
            "tier": self.tier, "segment": self.segment,
            "n_fills": int(self.n_fills),
            "n_attempts": int(self.n_attempts),
            "fill_rate": round(self.fill_rate, 6),
            "edge_bp_mean": round(self.edge_bp_mean, 6),
            "edge_bp_median": round(self.edge_bp_median, 6),
            "edge_bp_dayblock_ci": (
                [round(self.edge_bp_ci[0], 6), round(self.edge_bp_ci[1], 6)]
                if self.edge_bp_ci else None),
            "saved_bp_mean": round(self.saved_bp_mean, 6),
            "as_bp_mean": round(self.as_bp_mean, 6),
            "h_bp_mean": round(self.h_bp_mean, 6),
            "n_days": int(self.n_days),
            "n_names": int(self.n_names),
            "sleeve_ir_mo": (round(self.sleeve_ir, 6)
                             if self.sleeve_ir is not None else None),
            "n_months": int(self.n_months),
        }


def _bootstrap_ci(fills_day: np.ndarray, edge_bp: np.ndarray, *,
                  b: int, seed: int) -> tuple[float, float] | None:
    """Day-block bootstrap 95% CI on the per-fill mean edge (weighted by fills)."""
    if len(edge_bp) < 2:
        return None
    df = pd.DataFrame({"d": fills_day, "e": edge_bp})
    g = df.groupby("d", sort=True)["e"].agg(["sum", "count"])
    days = g.index.to_numpy()
    ssum = g["sum"].to_numpy()
    cnt = g["count"].to_numpy()
    rng = np.random.default_rng(seed)
    nd = len(days)
    draws = rng.integers(0, nd, size=(b, nd))
    # per sample: total edge major / total fills
    tot_sum = ssum[draws].sum(axis=1)
    tot_cnt = cnt[draws].sum(axis=1)
    means = tot_sum / tot_cnt
    return (float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975)))


def _sleeve_ir(fills_month: np.ndarray, edge_bp: np.ndarray) -> tuple[float | None, int]:
    """Monthly IR of the passive sleeve: monthly Σ edge (in %), mean/std ddof=1."""
    if len(edge_bp) < 3:
        return None, 0
    g = pd.DataFrame({"m": fills_month, "e": edge_bp
                      }).groupby("m", sort=True)["e"].sum()
    monthly_pct = g.to_numpy() / 100.0          # bps -> percent
    n_mo = len(monthly_pct)
    if n_mo < 3:
        return None, n_mo
    sd = float(monthly_pct.std(ddof=1))
    if sd <= 0 or not np.isfinite(sd):
        return None, n_mo
    return float(monthly_pct.mean() / sd), n_mo


def tier_stats(tier: str, segment: str, res: list[dict], cfg) -> TierStats:
    """Aggregate fills across names for one (tier, segment)."""
    seg_code = 0 if segment == "train" else 1
    all_day: list[np.ndarray] = []
    all_edge: list[np.ndarray] = []
    all_saved: list[np.ndarray] = []
    all_as: list[np.ndarray] = []
    all_h: list[np.ndarray] = []
    all_month: list[np.ndarray] = []
    n_fills = 0
    n_attempts = 0
    n_names = 0
    n_days = 0
    for r in res:
        m = r["fills_seg"] == seg_code
        nf = int(m.sum())
        if nf == 0:
            continue
        n_names += 1
        n_fills += nf
        n_attempts += (r["n_attempts_train"] if seg_code == 0
                       else r["n_attempts_val"])
        all_day.append(r["fills_day"][m])
        all_edge.append(r["fills_edge_bp"][m])
        all_saved.append(r["fills_saved_bp"][m])
        all_as.append(r["fills_as_bp"][m])
        all_h.append(r["fills_h_bp"][m])
        all_month.append(r["fills_month"][m])
    if n_fills == 0:
        return TierStats(tier=tier, segment=segment, n_fills=0, n_attempts=n_attempts,
                         fill_rate=0.0, edge_bp_mean=float("nan"),
                         edge_bp_median=float("nan"), edge_bp_ci=None,
                         saved_bp_mean=float("nan"), as_bp_mean=float("nan"),
                         h_bp_mean=float("nan"), n_days=0, n_names=0,
                         sleeve_ir=None, n_months=0)
    day = np.concatenate(all_day)
    edge = np.concatenate(all_edge)
    saved = np.concatenate(all_saved)
    as_ = np.concatenate(all_as)
    hh = np.concatenate(all_h)
    month = np.concatenate(all_month)
    n_days = int(np.unique(day).size)
    ci = _bootstrap_ci(day, edge, b=cfg.bootstrap_b, seed=cfg.bootstrap_seed)
    sleeve, n_mo = _sleeve_ir(month, edge)
    return TierStats(
        tier=tier, segment=segment, n_fills=n_fills, n_attempts=n_attempts,
        fill_rate=n_fills / n_attempts if n_attempts else 0.0,
        edge_bp_mean=float(np.mean(edge)),
        edge_bp_median=float(np.median(edge)),
        edge_bp_ci=ci,
        saved_bp_mean=float(np.mean(saved)),
        as_bp_mean=float(np.mean(as_)),
        h_bp_mean=float(np.mean(hh)),
        n_days=n_days, n_names=n_names, sleeve_ir=sleeve, n_months=n_mo)


def ir_equiv_lowturn(edge_bp: float, cfg) -> float:
    """Additional monthly IR if lowturn's 5.538 turnover units/month were filled
    passively at ``edge_bp`` bps/fill (PLAN §4.4 derivation)."""
    return (edge_bp * cfg.lowturn_turnover_units / 100.0) / cfg.lowturn_sigma_pct_mo


@dataclass
class GateVerdict:
    bits: dict
    verdict: str

    def as_payload(self) -> dict:
        return {"bits": self.bits, "verdict": self.verdict}


def evaluate_gate(train: TierStats, val: TierStats, cfg) -> GateVerdict:
    """PLAN §4.4 / §5 F3 gate on the *wide* tier.

    PASS      : train edge_bp_mean >= +1.65 AND n_fills_train >= 5000 AND
                val edge_bp_mean >= +0.5
    PARTIAL   : +1.0 <= train edge_bp_mean < +1.65 AND n_train >= 20 (budget)
                AND val edge_bp_mean > 0  (sign confirmed)
    FAIL      : train edge_bp_mean < +1.0
    """
    te = train.edge_bp_mean if np.isfinite(train.edge_bp_mean) else -math.inf
    ve = val.edge_bp_mean if np.isfinite(val.edge_bp_mean) else -math.inf
    bits = {
        "train_edge_ge_165": bool(te >= cfg.gate_edge_train_bp),
        "train_n_ge_5000": bool(train.n_fills >= cfg.gate_n_fills_train),
        "val_edge_ge_05": bool(ve >= cfg.gate_edge_val_bp),
        "train_edge_ge_10": bool(te >= cfg.partial_edge_bp),
        "train_n_ge_20": bool(train.n_fills >= cfg.partial_budget_n),
        "val_edge_gt_0": bool(ve > 0.0),
    }
    if bits["train_edge_ge_165"] and bits["train_n_ge_5000"] and bits["val_edge_ge_05"]:
        verdict = "PASS"
    elif bits["train_edge_ge_10"] and bits["train_n_ge_20"] and bits["val_edge_gt_0"]:
        verdict = "PARTIAL"
    else:
        verdict = "FAIL"
    return GateVerdict(bits=bits, verdict=verdict)
