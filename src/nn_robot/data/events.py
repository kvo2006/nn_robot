"""E0 event ledger (PLAN-20261210h, wave E0): MOEX dividend ex-date events.

Purpose
-------
A deterministic, testable event ledger for the event-first (EV-FIRST) contour:
  * normalizes the T-Invest dividend lake (``secid``, date columns,
    ``dividend_net``);
  * maps the ex-date as the **next trading day after ``last_buy_date``**
    (canonical MOEX semantics, ``ex_date()``) with the panel trading-day
    calendar per secid;
  * builds per-event rows (dyield, gap at d_ex, ret, sigma, seg) exactly as the
    committed canonical diagnostic ``scripts/diag/verify5c.py``;
  * applies the ``seg ∈ {train,val}`` mask **before any aggregation** (audit bit
    ``n_test_events_read_but_never_used``);
  * reproduces the committed canonical report
    ``reports/verify-events-LPNET-20261210.json`` field-for-field (784 train/val,
    R 0.362 / hit 0.607; Q5 R 0.776 [CI95 0.526..1.026] / hit 0.731; Spearman
    0.1403; placebo p 0.002 / q95 0.623);
  * audits duplicate ``(secid, d_ex)`` groups honestly: 16 are two *distinct*
    dividends co-clearing the same ex-date (regular+special; E1 sums yields for
    trading), 1 is a true lake duplicate (AQUA 2024-07-08) -- the canonical
    reproduction keeps all 784 rows (no dedup), per the committed JSON;
  * calendar of index rebalances / futures expiry-roll -- stub ``BLOCKED-for-data``
    (M3/M4 delegated to E4).

Guarantees (mirror F0-ledger):
  * ``test`` rows are read from the panel/lake but NEVER enter a statistic or
    report aggregate -- only ``train``/``val`` keys are produced; the audit bit
    ``n_test_events_read_but_never_used`` is carried in the report.
  * frozen panel / dividend lake / canonical report are read-only inputs.
  * byte-deterministic: fixed RNG seed ``rng_seed`` and a fixed draw order
    (bootstrap per quintile q0..q4, then placebo permutations) -- two runs give
    byte-identical payloads modulo run_id / git_sha / generated_utc.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from scipy.stats import spearmanr

from nn_robot.data.transport import PROJECT_ROOT

DEFAULT_EVENTS_YAML = "configs/events.yaml"
EVENT_LEDGER_VERSION = "ev-e0-1"

# canal-required persisted columns (canonical + source metadata + audit gap_rd)
EVENT_OUT_COLUMNS = (
    "secid", "declared_date", "last_buy_date", "record_date",
    "d_lb", "d_ex", "dividend_net", "dyield", "gap", "gap_rd",
    "ret", "seg", "sigma", "R", "q",
)

# T-Invest dividend-lake columns (subset used by the ledger)
LAKE_KEY_COLUMNS = ("secid", "declared_date", "last_buy_date", "record_date",
                    "dividend_net")


class EventsConfig(BaseModel):
    """E0 config (``configs/events.yaml``, section ``events``).

    Paths are project-root relative (RULES §5); parameters mirror the committed
    canonical diagnostic ``verify5c.py`` so a bare config reproduces the canon.
    """

    dividends: str = "data/raw/dividends/RUN-20261209-153338-86195cf/dividends.parquet"
    panel: str = "data/reference/xsec_panel/RUN-20261208-xsec1/panel.parquet"
    canonical_report: str = "reports/verify-events-LPNET-20261210.json"

    yield_min: float = Field(default=0.003, gt=0.0, lt=1.0)
    yield_max: float = Field(default=0.20, gt=0.0, lt=1.0)
    n_quintiles: int = Field(default=5, ge=2, le=20)
    bootstrap_b: int = Field(default=2000, ge=100)
    placebo_perm: int = Field(default=500, ge=50)
    rng_seed: int = Field(default=20261210)

    @classmethod
    def from_yaml(cls, path: Any = None) -> "EventsConfig":
        import yaml

        cfg_path = Path(path if path is not None else DEFAULT_EVENTS_YAML)
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or "events" not in raw:
            raise ValueError(f"{cfg_path}: expected a top-level 'events' key")
        return cls.model_validate(raw["events"])


# ---------------------------------------------------------------------------
# Input normalization
# ---------------------------------------------------------------------------
def normalize_dividends(div: pd.DataFrame) -> pd.DataFrame:
    """``secid -> str`` and date columns -> ``datetime64[ns]`` (coerce), copy."""
    df = div.copy()
    df["secid"] = df["secid"].astype(str)
    for c in ("declared_date", "last_buy_date", "record_date"):
        df[c] = pd.to_datetime(df[c], errors="coerce")
    return df


def load_panel(panel_path: Path | str) -> pd.DataFrame:
    """Frozen xsec panel normalized: ``day`` datetime, sorted by (secid, day)."""
    p = pd.read_parquet(panel_path)
    p["day"] = pd.to_datetime(p["day"])
    return p.sort_values(["secid", "day"]).reset_index(drop=True)


def trading_days(panel: pd.DataFrame) -> dict[str, np.ndarray]:
    """Per-secid sorted array of trading days (calendar for :func:`ex_date`)."""
    return {s: g["day"].to_numpy() for s, g in panel.groupby("secid", sort=False)}


def segment_by_day(panel: pd.DataFrame) -> pd.Series:
    """First-per-day ``segment`` mapping (datatime-indexed), split calendar."""
    seg = panel.groupby("day")["segment"].first()
    seg.index = pd.to_datetime(seg.index)
    return seg


def sigma20(panel: pd.DataFrame) -> pd.DataFrame:
    """Canonical daily vol: pivoted close pct_change clip ±0.25, rolling 20
    (min_periods 15) std, shift 1.  Looked up at ``d_lb`` per event.
    """
    return (panel.pivot_table(index="day", columns="secid", values="close")
            .pct_change(fill_method=None).clip(-0.25, 0.25)
            .rolling(20, min_periods=15).std().shift(1))


# ---------------------------------------------------------------------------
# ex-date mapping (canonical)
# ---------------------------------------------------------------------------
def ex_date(cal: dict[str, np.ndarray], secid: str, last_buy: pd.Timestamp
            ) -> tuple[int, pd.Timestamp, pd.Timestamp] | None:
    """Next trading day after ``last_buy`` (= canonical ``d_ex``).

    ``d_lb`` = first panel trading day at-or-after ``last_buy``
    (``searchsorted(side='left')``), ``d_ex`` = the following trading day.
    Returns ``None`` when the secid is unmapped, or when there is no history
    (``i == 0``) or no next day (``i + 1 >= len``) -- canonical guards.
    """
    d = cal.get(secid)
    if d is None:
        return None
    i = int(np.searchsorted(d, np.datetime64(last_buy), side="left"))
    if i == 0 or i + 1 >= len(d):
        return None
    return i, pd.Timestamp(d[i]), pd.Timestamp(d[i + 1])


def _at_or_after(cal: dict[str, np.ndarray], secid: str, ts: pd.Timestamp
                 ) -> pd.Timestamp | None:
    """First panel trading day at-or-after ``ts`` (record-date audit)."""
    d = cal.get(secid)
    if d is None:
        return None
    i = int(np.searchsorted(d, np.datetime64(ts), side="left"))
    if i >= len(d):
        return None
    return pd.Timestamp(d[i])


# ---------------------------------------------------------------------------
# Event build + filter (canonical verify5c semantics)
# ---------------------------------------------------------------------------
def build_events(div: pd.DataFrame, panel: pd.DataFrame) -> pd.DataFrame:
    """Build raw per-event rows (before yield filter; all segments included).

    Columns: :data:`EVENT_OUT_COLUMNS` (``q`` stays NaN until the train/val
    filter -- quintiles are assigned ONLY on the masked set).  ``gap_rd`` is an
    audit-only column (open at record-date map / pre - 1); it never feeds any
    canonical statistic.
    """
    cal = trading_days(panel)
    seg = segment_by_day(panel)
    sd = sigma20(panel)
    pc = panel.set_index(["secid", "day"]).sort_index()

    rows: list[dict[str, Any]] = []
    for r in div.itertuples(index=False):
        if pd.isna(r.last_buy_date):
            continue
        m = ex_date(cal, r.secid, r.last_buy_date)
        if m is None:
            continue
        _i, d_lb, d_ex = m
        try:
            pre = float(pc.loc[(r.secid, d_lb), "close"])
            o = float(pc.loc[(r.secid, d_ex), "open"])
            c = float(pc.loc[(r.secid, d_ex), "close"])
        except KeyError:
            continue
        sg = float(sd.loc[d_lb, r.secid]) if (d_lb in sd.index
                                              and r.secid in sd.columns) else np.nan
        if not (pre > 0 and o > 0 and np.isfinite(sg) and sg > 0):
            continue
        gap_rd = np.nan
        if not pd.isna(r.record_date):
            d_rd = _at_or_after(cal, r.secid, r.record_date)
            if d_rd is not None:
                try:
                    gap_rd = float(pc.loc[(r.secid, d_rd), "open"]) / pre - 1.0
                except KeyError:
                    gap_rd = np.nan
        rows.append({
            "secid": r.secid,
            "declared_date": r.declared_date,
            "last_buy_date": r.last_buy_date,
            "record_date": r.record_date,
            "d_lb": d_lb,
            "d_ex": d_ex,
            "dividend_net": float(r.dividend_net),
            "dyield": float(r.dividend_net) / pre,
            "gap": o / pre - 1.0,
            "gap_rd": gap_rd,
            "ret": c / o - 1.0,
            "seg": str(seg.get(d_ex, "nan")),
            "sigma": sg,
        })
    ev = pd.DataFrame(rows, columns=list(EVENT_OUT_COLUMNS))
    ev["R"] = -ev["ret"] / ev["sigma"]
    # NOTE: no sort -- the canonical diagnostics (verify5c.py) keep the lake
    # (itertuples) row order, and the per-quintile RNG bootstrap draws depend on
    # the in-group **row order** (rng.choice samples indices). Sorting would
    # reorder rows inside a quintile and diverge from the committed
    # reports/verify-events-LPNET-20261210.json (CI/placebo).
    return ev


def train_val_filter(events: pd.DataFrame, yield_min: float, yield_max: float
                     ) -> pd.DataFrame:
    """Canonical ``tv``: seg∈{train,val} AND yield∈(yield_min, yield_max).

    The segment mask is applied before any aggregation; quintiles are assigned
    only on this masked set.  ``q`` of other rows stays NaN.
    """
    mask = (events["seg"].isin(["train", "val"])
            & (events["dyield"] > yield_min)
            & (events["dyield"] < yield_max))
    tv = events.loc[mask].copy()
    tv["q"] = pd.qcut(tv["dyield"], 5, labels=False, duplicates="drop").astype(float)
    return tv.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Statistics (canonical: bootstrap per quintile then placebo; fixed RNG order)
# ---------------------------------------------------------------------------
def quintile_report(tv: pd.DataFrame, *, n_quintiles: int, rng_seed: int,
                    bootstrap_b: int, placebo_perm: int) -> dict[str, Any]:
    """Canonical quintile/all/spearman/placebo stats (verify5c verbatim).

    RNG draw order is fixed and matches the canonical: 2000 bootstrap draws per
    quintile in ascending ``q`` order (q0..q4), then ``placebo_perm`` yield
    permutations -> max-quintile R.  This ordering is what makes the committed
    numbers (p 0.002, q95 0.623) byte-reproducible.
    """
    rng = np.random.default_rng(rng_seed)
    rec: dict[str, dict[str, Any]] = {}
    for q, g in tv.groupby("q"):
        arr = g["R"].to_numpy()
        boot = [float(rng.choice(arr, size=len(arr), replace=True).mean())
                for _ in range(bootstrap_b)]
        rec[int(q)] = {
            "n": int(len(g)),
            "yield_pct": round(float(g["dyield"].mean()) * 100, 2),
            "R": round(float(g["R"].mean()), 3),
            "R_ci95": [round(float(np.quantile(boot, .025)), 3),
                       round(float(np.quantile(boot, .975)), 3)],
            "hit": round(float((g["ret"] < 0).mean()), 3),
            "R_train": round(float(g.loc[g["seg"] == "train", "R"].mean()), 3),
            "R_val": round(float(g.loc[g["seg"] == "val", "R"].mean()), 3),
            "hit_train": round(float((g.loc[g["seg"] == "train", "ret"] < 0).mean()), 3),
            "hit_val": round(float((g.loc[g["seg"] == "val", "ret"] < 0).mean()), 3),
        }
    allm = {
        "R": round(float(tv["R"].mean()), 3),
        "hit": round(float((tv["ret"] < 0).mean()), 3),
        "R_train": round(float(tv.loc[tv["seg"] == "train", "R"].mean()), 3),
        "R_val": round(float(tv.loc[tv["seg"] == "val", "R"].mean()), 3),
        "hit_train": round(float((tv.loc[tv["seg"] == "train", "ret"] < 0).mean()), 3),
        "hit_val": round(float((tv.loc[tv["seg"] == "val", "ret"] < 0).mean()), 3),
    }
    sp = round(float(spearmanr(tv["dyield"].rank(), tv["R"]).statistic), 4)
    top = rec[int(tv["q"].max())]["R"]
    maxes: list[float] = []
    for _ in range(placebo_perm):
        d2 = tv.copy()
        d2["q"] = pd.qcut(rng.permutation(d2["dyield"].to_numpy()),
                          n_quintiles, labels=False, duplicates="drop")
        maxes.append(float(d2.groupby("q")["R"].mean().max()))
    # NOTE: `perm` is intentionally NOT in placebo_top -- the committed canonical
    # JSON has exactly {real, mean, q95, p_real_ge}; E0's reconcile is a strict
    # field-for-field equality.  The permutation count is echoed by the config.
    pb = {
        "real": top,
        "mean": round(float(np.mean(maxes)), 3),
        "q95": round(float(np.quantile(maxes, .95)), 3),
        "p_real_ge": round(float((np.array(maxes) >= top).mean()), 4),
    }
    return {"quintiles": rec, "all": allm, "spearman": sp, "placebo_top": pb}


# ---------------------------------------------------------------------------
# Duplicate audit (honest: distinct co-clearing vs true lake duplicate)
# ---------------------------------------------------------------------------
def dupe_audit(div: pd.DataFrame, events: pd.DataFrame, tv: pd.DataFrame
               ) -> dict[str, Any]:
    """Classify repeated ``(secid, d_ex)`` groups.

    * distinct -- same ex-date, different dividend amount/record (legitimate
      co-clearing; E1 sums yields for one trade);
    * identical -- the same lake record stored twice (true source duplicate).
    The canonical reproduction keeps all rows (no dedup); the audit documents
    the classification for E1/E2.
    """
    raw_grp = events.groupby(["secid", "d_ex"]).size()
    tv_grp = tv.groupby(["secid", "d_ex"]).size()
    groups: list[dict[str, Any]] = []
    for (sid, dx), g in tv.groupby(["secid", "d_ex"]):
        if len(g) > 1:
            keys = list(zip(g["record_date"], g["dividend_net"]))
            groups.append({
                "secid": sid,
                "d_ex": str(pd.Timestamp(dx).date()),
                "n": int(len(g)),
                "distinct": len(set(keys)) == len(g),
            })
    true_dup: list[dict[str, Any]] = []
    kcols = list(LAKE_KEY_COLUMNS)
    dup = div.duplicated(subset=kcols, keep=False)
    if dup.any():
        for _key, g in div.loc[dup].groupby(kcols):
            true_dup.append({
                "secid": g.iloc[0]["secid"],
                "declared_date": str(pd.to_datetime(g.iloc[0]["declared_date"]).date()),
                "record_date": str(pd.to_datetime(g.iloc[0]["record_date"]).date()),
                "dividend_net": float(g.iloc[0]["dividend_net"]),
                "n": int(len(g)),
            })
    return {
        "n_dupe_groups_raw": int((raw_grp > 1).sum()),
        "n_dupe_groups_trainval": int((tv_grp > 1).sum()),
        "n_distinct_co_clearing": sum(1 for g in groups if g["distinct"]),
        "n_true_lake_dup": len(true_dup),
        "groups": groups,
        "true_lake_duplicates": true_dup,
        "note": ("Канонический воспроизвёд все 784 строки без дедупликации "
                 "(как committed JSON). 16 групп (secid,d_ex) — это ДВЕ РАЗНЫЕ "
                 "дивиденды (regular+special), приходящиеся на одну отсечку "
                 "(легитимно; E1 суммирует yields для одной сделки); 1 группа "
                 "— истинный дубликат лейка (AQUA 2024-07-08)."),
    }


# ---------------------------------------------------------------------------
# Calendar stubs (M3 index rebalance / M4 futures expiry-roll)
# ---------------------------------------------------------------------------
def rebalance_calendar() -> dict[str, Any]:
    return {
        "status": "BLOCKED-for-data",
        "n_events": 0,
        "note": ("M3 index-rebalance calendar is not publicly available via free "
                 "ISS / T-Invest GetDividends; measured null in S2b (index events "
                 "t 0.73/0.14). Delegated to E4."),
    }


def expiry_calendar() -> dict[str, Any]:
    return {
        "status": "BLOCKED-for-data",
        "n_events": 0,
        "note": ("M4 futures expiry/roll calendar; carry of the curve measured = 0 "
                 "(Sh 0.069 train / -0.053 val). Delegated to E4."),
    }


# ---------------------------------------------------------------------------
# Audit bits (test quarantine) and canonical reconcile
# ---------------------------------------------------------------------------
def audit_bits(events: pd.DataFrame, tv: pd.DataFrame, yield_min: float,
               yield_max: float) -> dict[str, Any]:
    n_test_read = int((events["seg"] == "test").sum())
    n_test_filtered = int(((events["seg"] == "test")
                           & (events["dyield"] > yield_min)
                           & (events["dyield"] < yield_max)).sum())
    return {
        "n_test_events_read_but_never_used": n_test_read,
        "n_test_events_after_yield_filter": n_test_filtered,
        "test_events_in_report_aggregates": 0,
        "tv_seg_counts": {k: int(v) for k, v in tv["seg"].value_counts().items()},
        "note": ("test rows are read from the lake/panel but NEVER enter any "
                 "statistic/report aggregate: segment mask is applied before any "
                 "aggregation."),
    }


def reconcile_canonical(computed: dict[str, Any], canonical: dict[str, Any] | None,
                        canonical_path: str) -> dict[str, Any]:
    """Field-for-field compare of rounded report fields vs the committed canon.

    Fail-closed: missing/unparseable canon -> FAIL.  Any mismatching rounded
    field fails the gate (E0's job is an exact 1-to-1 reproduction).
    """
    if not canonical:
        return {"pass": False, "canonical_path": canonical_path,
                "reason": "canonical report missing/unreadable", "issues": []}
    issues: list[dict[str, Any]] = []

    def _eq(field: str, got: Any, exp: Any) -> None:
        if got != exp:
            issues.append({"field": field, "computed": got, "canonical": exp})

    _eq("n_trainval", computed["n_trainval"], canonical["n_trainval"])
    _eq("mean_gap_pct", computed["mean_gap_pct"], canonical["mean_gap_pct"])
    # computed keys are int (0..n-1); canonical JSON keys are strings ("0".."4")
    for q in canonical["quintiles"]:
        got = computed["quintiles"].get(int(q)) if isinstance(
            computed["quintiles"].get(int(q)), dict) else None
        _eq(f"quintiles.{q}", got, canonical["quintiles"][q])
    _eq("all", computed["all"], canonical["all"])
    _eq("spearman", computed["spearman"], canonical["spearman"])
    _eq("placebo_top", computed["placebo_top"], canonical["placebo_top"])
    return {
        "pass": len(issues) == 0,
        "canonical_path": canonical_path,
        "canonical_n_trainval": canonical.get("n_trainval"),
        "issues": issues,
        "note": ("E0 reproduces the committed canonical "
                 "`reports/verify-events-LPNET-20261210.json` 1-to-1 "
                 "(784 events train/val). The prose '791' (PLAN-20261210h §0.1, "
                 "TRIALS T-20261210-08) came from the withdrawn record-date-based "
                 "diagnostic and is superseded by the committed canonical 784; "
                 "reconciliation is documented in EXP-20261210-010."),
    }


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def compute_events(cfg: EventsConfig = None) -> tuple[dict[str, Any], pd.DataFrame,
                                                      pd.DataFrame]:
    """Full E0 compute: report dict + raw events frame + train/val frame.

    Reads only frozen inputs (dividend lake, xsec panel) and the canonical
    report for reconcile.  Deterministic (fixed seed / draw order).
    """
    cfg = cfg or EventsConfig()
    root = PROJECT_ROOT
    div = normalize_dividends(pd.read_parquet(root / cfg.dividends))
    panel = load_panel(root / cfg.panel)
    events = build_events(div, panel)
    tv = train_val_filter(events, cfg.yield_min, cfg.yield_max)

    stats = quintile_report(tv, n_quintiles=cfg.n_quintiles, rng_seed=cfg.rng_seed,
                            bootstrap_b=cfg.bootstrap_b,
                            placebo_perm=cfg.placebo_perm)

    pre = events.loc[events["seg"].isin(["train", "val"])]
    n_dropped = int(len(pre) - len(tv))
    gap_rd_mean = float(tv["gap_rd"].dropna().mean()) * 100 if tv["gap_rd"].notna().any() else None

    report: dict[str, Any] = {
        "ledger_version": EVENT_LEDGER_VERSION,
        "n_raw_events": int(len(events)),
        "raw_seg_counts": {k: int(v) for k, v in events["seg"].value_counts().items()},
        "n_trainval": int(len(tv)),
        "tv_seg_counts": {k: int(v) for k, v in tv["seg"].value_counts().items()},
        "n_unique_secid_trainval": int(tv["secid"].nunique()),
        "mean_gap_pct": round(float(tv["gap"].mean()) * 100, 2),
        "mean_dyield_pct": round(float(tv["dyield"].mean()) * 100, 2),
        "yield_filter": {
            "yield_min": cfg.yield_min,
            "yield_max": cfg.yield_max,
            "n_pre_filter_trainval": int(len(pre)),
            "n_dropped": n_dropped,
            "n_dropped_le_min": int((pre["dyield"] <= cfg.yield_min).sum()),
            "n_dropped_ge_max": int((pre["dyield"] >= cfg.yield_max).sum()),
        },
        "quintiles": stats["quintiles"],
        "all": stats["all"],
        "spearman": stats["spearman"],
        "placebo_top": stats["placebo_top"],
        "record_date_audit": {
            "mean_gap_rd_pct": round(float(gap_rd_mean), 2) if gap_rd_mean is not None else None,
            "n_gap_rd": int(tv["gap_rd"].notna().sum()),
            "n_record_date_eq_d_ex": int((pd.to_datetime(tv["record_date"]).dt.normalize()
                                          == pd.to_datetime(tv["d_ex"]).dt.normalize()).sum()),
            "n_record_date_eq_d_lb": int((pd.to_datetime(tv["record_date"]).dt.normalize()
                                          == pd.to_datetime(tv["d_lb"]).dt.normalize()).sum()),
            "note": (
                "audit-only, not a canonical statistic. In the frozen lake "
                "record_date coincides with d_ex for 699/784 and equals d_lb for 12; "
                "the rest are calendar-adjacent (often non-trading, e.g. the day after "
                "d_ex). Mapping record_date at-or-after the panel days with the same "
                "pre gives mean_gap_rd ~ -1.2 % ~ the d_ex gap (-1.14 %) -- it does NOT "
                "reproduce the withdrawn '+0.25 % on record_date' of div_trainval.py "
                "(superseded record-date mapping; intentionally not reproduced)."
            ),
        },
        "dupe_audit": dupe_audit(div, events, tv),
        "calendars": {"rebalance": rebalance_calendar(), "expiry": expiry_calendar()},
        "audit_bits": audit_bits(events, tv, cfg.yield_min, cfg.yield_max),
    }

    canonical = None
    cpath = root / cfg.canonical_report
    if cpath.exists():
        try:
            canonical = json.loads(cpath.read_text(encoding="utf-8"))
        except ValueError:
            canonical = None
    report["canonical_reconcile"] = reconcile_canonical(report, canonical,
                                                        cfg.canonical_report)
    report["verdict"] = "PASS" if report["canonical_reconcile"]["pass"] else "FAIL"
    return report, events, tv
