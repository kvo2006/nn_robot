"""F2 implied-prior leg (PLAN-20261211i §4.3 / wave F2, T-20261211-22).

The M1 (dividend ex-date) latent is estimated twice independently and traded
only when both agree (consensus FILTER -- not a ranking feature):

  1. fundamental -- the dividend lake ``dividend_net`` / ``dyield`` (PIT, known
     long before the ex-date);
  2. implied     -- CPS (put-call) parity from the options lake: the implied
     dividend ``D̂ = S - F·exp(-rT)`` of the front expiry that *straddles* the
     ex-date (LASTDELDATE > d_ex), measured as of ``d_lb`` (PIT); ``F`` is the
     undiscounted CPS forward ``F = K + exp(rT)·(C - P)``.

Wave gate (verbatim TRIALS T-20261211-22, fail-closed):

  * coverage:      share of M1 events with a working implied estimate;
  * PASS <=> ``ΔEV ≥ +0.10R ∧ R²(impl_D̂ → gap) ≥ 0.20`` (on the options subset);
  * KILL <==      ``ΔEV < +0.05R`` -> leg off, F3 runs without it (kill-wins).

``ΔEV`` = EV of the consensus leg (traded subset) minus the blind EV on the SAME
options-covered events, in R-units of ``net_R`` (E1-identical costs).

Measurement integrity: the options lake mixes, on the same expiry, per-share and
legacy pre-split ×100-scale series (SBER/GAZP 2024 post-split).  A spot-moneyness
band ``[spot_moneyness_lo·S, spot_moneyness_hi·S]`` (default 0.25–4.0) keeps only
the spot-scale series in the CPS parity; events with only legacy-scale quotes
honestly abstain.  Gate R² is the letter-faithful ``R²(impl_D → gap)`` (absolute
implied dividend vs the relative gap column); variant regressions are reported.

Determinism: no network, no live RNG (the only RNG is the seed day-block
bootstrap in ``options_implied.gate_metrics``); identity/lake reads are fixedorder; frames are byte-identical modulo run_id/git_sha/generated_utc.  Test
events (293 M1) are read as an exclusion mask only (audit bits).

Run ONLY through ``scripts/run.ps1``:
    .\\scripts\\run.ps1 scripts\\ff_f2.py
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from nn_robot.data.event_baseline import attach_costs, attach_halves, attach_prices
from nn_robot.data.events import (
    EventsConfig,
    audit_bits,
    compute_events,
    load_panel,
)
from nn_robot.data.options_implied import (
    ASSETCODE_TO_SHARE,
    SHARE_TO_ASSETCODE,
    event_implied,
    gate_metrics,
    mixture_tail_probs,
    surface_for_event,
)
from nn_robot.data.transport import PROJECT_ROOT

LEDGER_VERSION = "ff-F2-v1"

# identity-join columns consumed by the F2 implied engine.
_IDENTITY_JOIN_COLS = ["SECID", "STRIKE", "OPTIONTYPE", "LASTDELDATE"]


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
class Ff2Config(BaseModel):
    """F2 implied-prior config (``configs/ff_f2.yaml``, section ``ff_f2``)."""

    events_config: str = "configs/events.yaml"
    panel: str = "data/reference/xsec_panel/RUN-20261208-xsec1/panel.parquet"
    shares_candles_root: str = (
        "data/raw/moex_shares/RUN-20261207-224128-ca68936/candles")
    n_quintiles: int = Field(default=5, ge=2, le=20)

    # E1-identical cost scheme (same as the book).
    commission_pct_side: float = Field(default=0.0005, gt=0.0, lt=1.0)
    roll_window_days: int = Field(default=20, ge=2)
    roll_min_valid: int = Field(default=5, ge=1)

    # Options input (frozen, same as O_*/q_rn).
    options_lake: str = (
        "data/raw/options_history/RUN-20261204-142502-dbebb05")
    option_identity: str = (
        "data/processed/options_identity/RUN-20261204-IDENT-ALL/"
        "option_identity.parquet")

    # CPS parity / consensus rule.
    r: float = Field(default=0.10, gt=0.0, lt=1.0)     # options_iv.R_DEFAULT
    min_both_strikes: int = Field(default=3, ge=2, le=20)
    # Scale-consistency guard (legacy pre-split ×100-scale series on the same
    # expiry cannot be used with the share spot): only strikes in
    # [lo·S, hi·S] participate in the CPS parity.
    spot_moneyness_lo: float = Field(default=0.25, gt=0.0, lt=1.0)
    spot_moneyness_hi: float = Field(default=4.0, gt=1.0)
    # Dividend-yield ceiling (measurement-integrity guard on top of the band):
    # per-strike parity must satisfy |D̂/S| <= max_abs_yield; strikes whose
    # implied dividend exceeds the share price (e.g. the LKOH legacy
    # pre-multiplier contract-premium scale inside the band) are scale
    # artifacts and are dropped before the median.
    max_abs_yield: float = Field(default=1.0, gt=0.0)
    q_diff_quantile: float = Field(default=0.75, gt=0.0, lt=1.0)

    # Wave gate (fixed before any run).
    gate_delta_ev: float = Field(default=0.10, gt=0.0)
    gate_r2_dhat_gap: float = Field(default=0.20, gt=0.0, lt=1.0)
    kill_delta_ev: float = Field(default=0.05, gt=0.0)

    # Deterministic day-block bootstrap for CI(delta_ev).
    bootstrap_seed: int = Field(default=20261211, ge=0)
    bootstrap_B: int = Field(default=2000, ge=100)

    @classmethod
    def from_yaml(cls, path: str | Path | None = None) -> "Ff2Config":
        if path is None:
            return cls()
        import yaml
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        if isinstance(raw, dict) and "ff_f2" in raw:
            raw = raw["ff_f2"]
        return cls.model_validate(raw)


# ---------------------------------------------------------------------------
# Options loader (identity-joined as-of rows per share asset)
# ---------------------------------------------------------------------------
def load_asset_rows(lake_root: Path | str, identity: pd.DataFrame,
                    asset: str) -> pd.DataFrame:
    """All identity-joined rows of one options ASSETCODE (all days, PIT cols).

    Reads every yearly parquet under ``<lake>/<asset>``, keeps
    ``TRADEDATE/SECID/SETTLEPRICE``, joins the identity plane on ``SECID``
    (STRIKE/OPTIONTYPE/LASTDELDATE), sorted by (TRADEDATE, SECID) for byte
    determinism.  Missing/empty asset -> empty frame.
    """
    aroot = Path(lake_root) / asset
    if not aroot.is_dir():
        return pd.DataFrame()
    parts: list[pd.DataFrame] = []
    for yf in sorted(aroot.glob("*.parquet")):
        df = pd.read_parquet(yf)
        keep = [c for c in ("TRADEDATE", "SECID", "SETTLEPRICE") if c in df.columns]
        parts.append(df[keep])
    if not parts:
        return pd.DataFrame()
    out = pd.concat(parts, ignore_index=True)
    out["TRADEDATE"] = pd.to_datetime(out["TRADEDATE"], errors="coerce").dt.normalize()
    out["SECID"] = out["SECID"].astype(str)
    out = out.dropna(subset=["TRADEDATE"])
    idf = identity[["SECID"] + list(_IDENTITY_JOIN_COLS[1:])].copy()
    idf["SECID"] = idf["SECID"].astype(str)
    idf = idf.drop_duplicates("SECID")
    out = out.merge(idf, on="SECID", how="left")
    out["STRIKE"] = pd.to_numeric(out["STRIKE"], errors="coerce")
    out["OPTIONTYPE"] = out["OPTIONTYPE"].astype(str).str.upper()
    return (out.sort_values(["TRADEDATE", "SECID"], kind="mergesort")
            .reset_index(drop=True))


def load_options_inputs(cfg: Ff2Config) -> dict[str, pd.DataFrame]:
    """``{share secid: identity-joined rows}`` for the 4 dividend-lake names."""
    root = PROJECT_ROOT
    identity = pd.read_parquet(root / cfg.option_identity)
    out: dict[str, pd.DataFrame] = {}
    for share, asset in SHARE_TO_ASSETCODE.items():
        rows = load_asset_rows(cfg.options_lake, identity, asset)
        out[share] = rows
    return out


# ---------------------------------------------------------------------------
# Implied attach + gate/verdict
# ---------------------------------------------------------------------------
def attach_implied(ev: pd.DataFrame, asset_rows: dict[str, pd.DataFrame],
                   cfg: Ff2Config) -> pd.DataFrame:
    """Per-event implied columns (NaN when asset not in the options subset).

    ``fund_yield`` = ``dyield`` (fundamental); ``impl_yield`` = ``D_hat/spot``
    (spot = ``pre`` = close at ``d_lb`` == ``dividend_net/dyield`` by algebra).
    BL-density on the SAME straddling expiry (F3 prior, report-only).
    """
    out = ev.copy()
    cols = ["impl_ok", "impl_obs_day", "impl_expiry", "impl_T", "impl_n_both",
            "impl_F", "impl_D", "impl_yield", "fund_yield",
            "p_gt_1s", "p_gt_2s", "skew", "atm_iv"]
    for c in cols:
        out[c] = pd.NaT if c in ("impl_obs_day", "impl_expiry") else np.nan
    out["impl_ok"] = False
    for i, r in enumerate(out.itertuples(index=False)):
        share = str(r.secid)
        if share not in asset_rows:
            continue
        rows = asset_rows.get(share)
        if rows is None or len(rows) == 0:
            continue
        res = event_implied(rows, r.d_lb, r.d_ex, float(r.pre),
                            r=cfg.r, min_strikes=cfg.min_both_strikes,
                            spot_moneyness_lo=cfg.spot_moneyness_lo,
                            spot_moneyness_hi=cfg.spot_moneyness_hi,
                            max_abs_yield=cfg.max_abs_yield)
        out.loc[out.index[i], "impl_ok"] = bool(res.ok)
        if not res.ok:
            continue
        row = res.as_row()
        for c in ("impl_obs_day", "impl_expiry", "impl_T", "impl_n_both",
                  "impl_F", "impl_D"):
            out.loc[out.index[i], c] = row[c]
        spot = float(r.pre)
        if spot > 0:
            out.loc[out.index[i], "impl_yield"] = res.D_hat / spot
        out.loc[out.index[i], "fund_yield"] = r.dyield
        surf = surface_for_event(rows, r.d_lb, r.d_ex, spot,
                                 r=cfg.r, min_strikes=cfg.min_both_strikes,
                                 spot_moneyness_lo=cfg.spot_moneyness_lo,
                                 spot_moneyness_hi=cfg.spot_moneyness_hi,
                                 max_abs_yield=cfg.max_abs_yield)
        tails = mixture_tail_probs(surf)
        for c in ("p_gt_1s", "p_gt_2s", "skew", "atm_iv"):
            out.loc[out.index[i], c] = tails[c]
    return out


def f2_verdict(gm: dict[str, Any], cfg: Ff2Config) -> dict[str, Any]:
    """Fail-closed verdict from the gate metrics.

    PASS <=> ΔEV ≥ gate ∧ R² ≥ gate; KILL <== ΔEV < kill (or uncomputable);
    otherwise NO_PASS (report-only, leg stays off per tree §8).
    """
    de = gm.get("delta_ev")
    r2 = gm.get("r2_dhat_gap")
    pass_bit = bool(de is not None and float(de) >= cfg.gate_delta_ev
                    and r2 is not None and float(r2) >= cfg.gate_r2_dhat_gap)
    kill_bit = bool(de is None or math_lt(float(de), cfg.kill_delta_ev))
    verdict = "PASS" if pass_bit else ("KILL" if kill_bit else "NO_PASS")
    return {
        "verdict": verdict,
        "pass_bit": pass_bit,
        "kill_bit": kill_bit,
        "gate": {"gate_delta_ev": cfg.gate_delta_ev,
                 "gate_r2_dhat_gap": cfg.gate_r2_dhat_gap,
                 "kill_delta_ev": cfg.kill_delta_ev},
    }


def math_lt(x: float, y: float) -> bool:
    return bool(x < y)


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def _limit_footprint(tv: pd.DataFrame, limit_names: int, limit_days: int
                     ) -> pd.DataFrame:
    """Dev smoke limiter (NOT used by the canonical run): keep the first N
    sorted names and/or the first N distinct ``d_ex`` dates (chronological)."""
    tv = tv.copy()
    if limit_names:
        names = sorted(tv["secid"].astype(str).unique())[:int(limit_names)]
        tv = tv[tv["secid"].astype(str).isin(names)]
    if limit_days:
        dates = sorted(pd.to_datetime(tv["d_ex"]).unique())[:int(limit_days)]
        tv = tv[pd.to_datetime(tv["d_ex"]).isin(dates)]
    return tv.reset_index(drop=True)


def compute_implied(cfg: Ff2Config | None = None, *,
                    limit_names: int = 0, limit_days: int = 0) -> dict[str, Any]:
    """Full F2 compute -> ``{"report", "events", "options_subset"}``.

    Reads only frozen inputs (dividend lake, xsec panel, 1m shares lake, options
    lake + identity, ``configs/events.yaml``).  The report payload is stable
    modulo run metadata; ``events`` is the full masked train/val frame with
    implied/cost columns, ``options_subset`` the events covered by the options
    subset (implied + finite net_R) used by the gate.
    ``limit_names``/``limit_days`` are the dev-smoke limiter (canon = 0).
    """
    cfg = cfg or Ff2Config()
    root = PROJECT_ROOT

    ev_cfg = EventsConfig.from_yaml(root / cfg.events_config)
    e0_report, _events, tv = compute_events(ev_cfg)
    if e0_report.get("verdict") != "PASS":
        raise RuntimeError(
            f"E0 canon reconcile != PASS ({e0_report.get('verdict')}): "
            "frozen event ledger diverged -- stop, do not measure F2 on it.")
    if limit_names or limit_days:
        tv = _limit_footprint(tv, limit_names, limit_days)

    panel = load_panel(root / cfg.panel)
    ev = attach_prices(tv, panel)                  # spot = pre (close @ d_lb)
    ev, _gaps = attach_halves(ev, root / cfg.shares_candles_root,
                              window_days=cfg.roll_window_days,
                              min_valid=cfg.roll_min_valid)
    ev = attach_costs(ev, commission_pct_side=cfg.commission_pct_side)

    asset_rows = load_options_inputs(cfg)
    ev = attach_implied(ev, asset_rows, cfg)

    subset = ev[ev["impl_ok"].astype(bool) & ev["net_R"].notna()].copy()
    gm = gate_metrics(subset, seed=cfg.bootstrap_seed, B=cfg.bootstrap_B,
                      q_train_threshold=cfg.q_diff_quantile)
    v = f2_verdict(gm, cfg)

    ab = audit_bits(_events, tv, ev_cfg.yield_min, ev_cfg.yield_max)
    n_total = int(len(tv))
    n_sub = int(gm.get("n_subset", 0))
    n_impl = int(gm.get("n_impl_ok", 0))

    report: dict[str, Any] = {
        "ledger_version": LEDGER_VERSION,
        "mechanism": ("M1 dividend ex-date short (continuous E1 form) + "
                      "F2 implied-prior consensus leg"),
        "configs": cfg.model_dump(),
        "footprint": {
            "n_trainval_masked": n_total,
            "n_options_asset_events": int(
                (tv["secid"].astype(str).isin(SHARE_TO_ASSETCODE)).sum()),
            "n_options_subset": n_sub,
            "coverage_pct": round(100.0 * n_sub / n_total, 2) if n_total else None,
            "tv_seg_counts": ab["tv_seg_counts"],
        },
        "audit_bits": {
            "n_test_events_read_but_never_used":
                ab["n_test_events_read_but_never_used"],
            "n_test_events_in_aggregates": 0,
        },
        "gate": v,
        "gate_metrics": gm,
        "consensus": {
            "rule": ("trade when sign(impl_yield)==sign(fund_yield) ∧ "
                     "|impl_yield - fund_yield| ≤ q_diff_threshold "
                     "(q{:.0f} percent, estimated on train subset OOF)".format(
                         round(cfg.q_diff_quantile * 100))),
            "q_diff_threshold": gm.get("q_diff_threshold"),
            "n_traded": gm.get("n_traded"),
            "n_abstain": gm.get("n_abstain"),
        },
        "bl_deliverable": {
            "note": ("Breeden-Litzenberger mixture on the SAME straddling "
                     "expiry (F3 prior on sigma-hat/lambda-hat), report-only"),
            "n_surf_ok": 0,
        },
    }
    # BL coverage on the subset (report-only).
    surf_ok = int(subset["p_gt_1s"].notna().sum())
    report["bl_deliverable"]["n_surf_ok"] = surf_ok
    return {"report": report, "events": ev, "options_subset": subset}
