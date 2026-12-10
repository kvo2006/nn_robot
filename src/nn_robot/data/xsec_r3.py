"""R3 second-tranche breadth signals (PLAN-20261209f, wave R3, ``wip/ic-first``).

Pre-registration: ``docs/experiments/TRIALS.md`` T-20261209-05 -- the list of
5 signals, their embedded signs and the gate thresholds are FIXED before any
run (exogenous public priors, not search):

    1. ``rate_load``  = -z20(beta_dRGBI)   long low-duration (OFZ/RGBI beta)
    2. ``fx_load``    = +z20(beta_dUSD)    FX-risk premium (USD/RUB beta)
    3. ``fut_load``   = +z20(beta_dFUT)    beta to the EW front-basket of 16 FORTS families
    4. ``oil_load``   = +z20(beta_dBRN)    beta to Brent (2018+)
    5. ``size_small`` = -ln(ISSUESIZE)     constant cross-sectional small-cap tilt

Beta convention (F5a ``_rate_beta_series``, pre-reg): rolling cov/var 126/63
of the stock's daily return vs the proxy's daily return, estimated at the
close of day ``t`` from data ``<= t``, then ``shift(1)`` -> the signal used on
day D only sees information up to D-1 (PIT).  Final standardization is the
canonical per-secid ``zscore(window=20, min_periods=12)`` (sd==0 -> NaN);
``size_small`` is a constant per-name tilt (no z -- a rolling z of a constant
would degenerate to NaN, pre-reg F1a correction).

Every signal is a wide ``[day x secid]`` frame aligned to the frozen share
panel; the per-day rank is taken over the non-NaN subset (the judge skips NaN
cells).  ``rate/fx/fut`` proxies start 2019+, ``oil`` 2018+ -> panel days
before that stay NaN (registered coverage-holes; tinkoff history is NOT used).

Pure + deterministic: no RNG, no network, no writes.  Reading the read-only
proxies / front calendar / daily lake / ISSUESIZE snapshot is plain I/O; the
CLI owns the paths.  ``test`` rows never enter a statistic (the report carries
the judge's audit bit ``n_test_days_read_but_never_used``).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from nn_robot.data.xsec_families import _rate_beta_series, size_signal, zscore
from nn_robot.data.xsec_ledger import (BUDGET_TARGET_IR_P, SIGMA_MAX_PCT_MO,
                                       budget_audit, required_avg_ir)

DEFAULT_R3_YAML = "configs/xsec_r3.yaml"

# --- registered construction knobs (pre-reg T-20261209-05) ------------------
BETA_WINDOW, BETA_MIN_PERIODS = 126, 63   # beta regression window (F5a convention)
BETA_Z_WINDOW, BETA_Z_MIN = 20, 12        # final per-secid z (canonical lowturn)
GATE_ABS_IR = 0.30        # |net IR_c| >= 0.30 in BOTH segments (into book)
GATE_AVG_IR = 0.30        # avg net IR_c of the selected >= 0.30
RHO_GATE = 0.15           # rho-bar (vs lowturn + F2 book) must be <= 0.15
N_BUDGET, RHO_BUDGET = 14, 0.10           # PLAN §10 14-position budget

# --- reference to the F2 canonical audit (reproduced here, not re-measured) --
# F2 report `reports/xsec-book-F2.json`: avg net IR_c @3bp val = 0.0953,
# n = 6, rho_bar = 0.102956 -> IR_p 0.1897 -> 2.09 %/quarter,
# required_avg_ir(6, 0.102956) = 0.413, gap 333.24%.
F2_REFERENCE = {"n": 6, "rho": 0.102956, "avg_net_ir_c": 0.0953,
                "gate_bp": 3.0, "pct_quarter_pct": 2.09,
                "required_avg_ir": 0.413, "gap_pct": 333.24}

R3_SIGNAL_NAMES: tuple[str, ...] = ("rate_load", "fx_load", "fut_load",
                                    "oil_load", "size_small")

R3_SIGNAL_META: dict[str, dict[str, str]] = {
    "rate_load": {"mechanism": "чувствительность к OFZ-ставкам (RGBI-β), "
                               "long low-duration: -z20(β_dRGBI)",
                  "expected_sign": "-", "proxy": "RGBI (w1_basis)",
                  "since": "2019+ (прокси-история RGBI)"},
    "fx_load": {"mechanism": "FX-риск-премия (USD/RUB-β): +z20(β_dUSD)",
                "expected_sign": "+", "proxy": "USD/RUB (w1_basis)",
                "since": "2019+ (прокси-история USD)"},
    "fut_load": {"mechanism": "β к EW front-корзине 16 семейств FORTS: +z20(β_dFUT)",
                 "expected_sign": "+", "proxy": "FORTS front EW (frozen календарь)",
                 "since": "2019+ (front-календарь)"},
    "oil_load": {"mechanism": "β к Brent (нефтяной фактор): +z20(β_dBRN)",
                 "expected_sign": "+", "proxy": "Brent (external/brn)",
                 "since": "2018+ (история Brent)"},
    "size_small": {"mechanism": "size-тильт малых: -ln(ISSUESIZE)",
                   "expected_sign": "-", "proxy": "ISSUESIZE снапшот",
                   "since": "2016+ (снапшот, константа)"},
}


class R3Config(BaseModel):
    """R3 config (``configs/xsec_r3.yaml``, section ``xsec_r3``).

    The judge knobs mirror :class:`LedgerConfig`/``XsecJudgeConfig``; the R3
    block adds the beta/z windows, the read-only source paths and the gate /
    budget thresholds fixed in the pre-registration T-20261209-05.
    """

    panel: str = "data/reference/xsec_panel/RUN-20261208-xsec1/panel.parquet"
    front_calendar: str = ("data/reference/front_v2/RUN-20261201-062645-b199927/"
                           "front_calendar.parquet")
    daily_lake_root: str = "data/raw/moex_iss_v3/RUN-20261202-114407-209a008/daily"
    rate_proxy: str = "data/raw/w1_basis/RUN-20261203-184000-w1bv/rgbi.parquet"
    fx_proxy: str = "data/raw/w1_basis/RUN-20261203-184000-w1bv/usd.parquet"
    oil_proxy: str = "data/raw/external/w_venue/RUN-20261205-w1w/brn.parquet"
    issuesize: str = ("data/raw/iss_securities/RUN-20261209-095130-8a75259/"
                      "securities_size.parquet")

    hold: int = Field(default=5, ge=1)
    cost_one_way: float = Field(default=0.0007, gt=0.0)
    min_names_per_day: int = Field(default=40, ge=2)
    min_names_for_stat: int = Field(default=20, ge=2)
    side_frac: float = Field(default=0.20, gt=0.0, lt=0.5)
    value_window: int = Field(default=20, ge=2)
    value_min_periods: int = Field(default=12, ge=1)
    costs_bp: tuple[float, ...] = (7.0, 5.0, 3.0, 2.0, 1.0, 0.0)

    # --- R3 signal construction (pre-reg T-20261209-05) ---------------------
    beta_window: int = Field(default=BETA_WINDOW, ge=2)
    beta_min_periods: int = Field(default=BETA_MIN_PERIODS, ge=1)
    beta_z_window: int = Field(default=BETA_Z_WINDOW, ge=2)
    beta_z_min: int = Field(default=BETA_Z_MIN, ge=1)

    # --- R3 gate (pre-reg T-20261209-05) ------------------------------------
    gate_abs_ir: float = Field(default=GATE_ABS_IR, gt=0.0)
    gate_avg_ir: float = Field(default=GATE_AVG_IR, gt=0.0)
    rho_gate: float = Field(default=RHO_GATE, ge=0.0, lt=1.0)

    # --- budget (PLAN §10) --------------------------------------------------
    target_ir_p: float = Field(default=BUDGET_TARGET_IR_P, gt=0.0)
    sigma_max_pct_mo: float = Field(default=SIGMA_MAX_PCT_MO, gt=0.0)
    n_budget: int = Field(default=N_BUDGET, ge=2)
    rho_budget: float = Field(default=RHO_BUDGET, ge=0.0, lt=1.0)
    f2_reference: dict[str, float] = Field(default_factory=lambda: dict(F2_REFERENCE))

    @classmethod
    def from_yaml(cls, path: Any = None) -> "R3Config":
        import yaml

        cfg_path = Path(path if path is not None else DEFAULT_R3_YAML)
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or "xsec_r3" not in raw:
            raise ValueError(f"{cfg_path}: expected a top-level 'xsec_r3' key")
        return cls.model_validate(raw["xsec_r3"])


# ---------------------------------------------------------------------------
# proxy readers (plain I/O, used by the CLI; the pure core takes Series)
# ---------------------------------------------------------------------------
def load_proxy_close(path: Any) -> pd.Series:
    """Read a ``TRADEDATE + CLOSE`` proxy parquet -> DatetimeIndex close Series.

    Days are normalized to dates (naive), duplicates keep the first, sorted by
    date.  The daily return is only well-defined on that calendar; missing days
    are handled by :func:`proxy_return_aligned` via ``reindex`` (NaN).
    """
    df = pd.read_parquet(path)
    c = pd.to_numeric(df["CLOSE"], errors="coerce")
    idx = pd.DatetimeIndex(pd.to_datetime(df["TRADEDATE"], errors="coerce")).normalize()
    s = pd.Series(c.to_numpy(), index=idx)
    return s[~s.index.duplicated(keep="first")].sort_index()


def load_issuesize(path: Any) -> pd.Series:
    """Read the ISSUESIZE snapshot parquet -> Series index=SECID, value=float."""
    df = pd.read_parquet(path)
    s = pd.to_numeric(df["ISSUESIZE"], errors="coerce")
    s.index = df["SECID"].astype(str)
    return s


# ---------------------------------------------------------------------------
# pure core (testable without file I/O)
# ---------------------------------------------------------------------------
def proxy_return_aligned(proxy_close: pd.Series, index: pd.Index) -> pd.Series:
    """Proxy daily returns reindexed (aligned) to ``index`` (NaN before history)."""
    p = proxy_close.dropna().astype(float)
    p.index = pd.DatetimeIndex(p.index).normalize()
    p = p[~p.index.duplicated(keep="first")].sort_index()
    d = p.pct_change(fill_method=None)
    return d.reindex(index)


def beta_signal_from_returns(close: pd.DataFrame, proxy_ret: pd.Series,
                             window: int = BETA_WINDOW,
                             min_periods: int = BETA_MIN_PERIODS,
                             z_window: int = BETA_Z_WINDOW,
                             z_min: int = BETA_Z_MIN) -> pd.DataFrame:
    """per-secid ``z20(beta_t)`` where ``beta_t`` is the rolling cov/var
    (126/63) of the stock's daily return vs ``proxy_ret``, shifted 1 day (PIT).

    ``proxy_ret`` must already be a daily-return series aligned to
    ``close.index`` (e.g. from :func:`proxy_return_aligned` or
    :func:`fut_basket_return`).  ``beta_t`` estimated at close of day t from
    data <= t then ``shift(1)`` -> signal on day D sees only D-1 (pre-reg).
    """
    dproxy = proxy_ret.reindex(close.index)
    a_ret = close.pct_change(fill_method=None)
    out = pd.DataFrame(index=close.index, columns=close.columns, dtype=float)
    for secid in close.columns:
        b = _rate_beta_series(a_ret[secid], dproxy, window, min_periods)
        out[secid] = b.reindex(close.index).to_numpy()
    return zscore(out, z_window, z_min)


def beta_signal(close: pd.DataFrame, proxy_close: pd.Series,
                window: int = BETA_WINDOW, min_periods: int = BETA_MIN_PERIODS,
                z_window: int = BETA_Z_WINDOW, z_min: int = BETA_Z_MIN,
                ) -> pd.DataFrame:
    """+z20(beta) of stock vs ``proxy_close`` (pct-change applied here)."""
    return beta_signal_from_returns(close,
                                    proxy_return_aligned(proxy_close,
                                                         close.index),
                                    window, min_periods, z_window, z_min)


def rate_load_signal(close: pd.DataFrame, rgbi_close: pd.Series,
                     **kw: Any) -> pd.DataFrame:
    """``-z20(beta_dRGBI)`` -- long low-duration stocks (mechanism: negative)."""
    return -beta_signal(close, rgbi_close, **kw)


def fx_load_signal(close: pd.DataFrame, usd_close: pd.Series,
                   **kw: Any) -> pd.DataFrame:
    """``+z20(beta_dUSD)`` -- FX-risk premium (mechanism: positive)."""
    return beta_signal(close, usd_close, **kw)


def oil_load_signal(close: pd.DataFrame, brn_close: pd.Series,
                    **kw: Any) -> pd.DataFrame:
    """``+z20(beta_dBRN)`` -- oil-factor beta (mechanism: positive)."""
    return beta_signal(close, brn_close, **kw)


def fut_basket_return(front_calendar: pd.DataFrame,
                      daily_lake: Mapping[str, pd.DataFrame] | None,
                      panel_index: pd.Index) -> pd.Series:
    """EW daily return of the FORTS front basket (16 families), aligned to panel.

    For every (asset, day) the *front* contract comes from the frozen front
    calendar; its daily return is ``CLOSE.pct_change()`` from the daily lake.
    The basket return is the day's equal-weight mean over families with a
    finite front return (NaN if no family has data that day).  Days before the
    first front day (2019-01-10) stay NaN -> coverage-hole for train 2016-2019.
    """
    if front_calendar is None or len(front_calendar) == 0:
        return pd.Series(np.nan, index=panel_index)
    fc = front_calendar[["day", "asset", "secid"]].dropna().copy()
    fc["day"] = pd.DatetimeIndex(pd.to_datetime(fc["day"], errors="coerce")).normalize()
    piv = fc.pivot(index="day", columns="asset", values="secid")
    if piv is None or len(piv) == 0:
        return pd.Series(np.nan, index=panel_index)
    lake = dict(daily_lake or {})
    # wide `[day x secid]` close for every distinct front contract
    secids = sorted({str(s) for s in piv.stack().astype(str).unique()})
    closes: dict[str, pd.Series] = {}
    for s in secids:
        df = lake.get(s)
        if df is None or len(df) == 0 or "CLOSE" not in df.columns:
            continue
        c = pd.to_numeric(df["CLOSE"], errors="coerce")
        c.index = pd.DatetimeIndex(pd.to_datetime(df["TRADEDATE"],
                                                  errors="coerce")).normalize()
        c = c[~c.index.duplicated(keep="first")].sort_index()
        closes[s] = c
    wide = pd.DataFrame(closes).reindex(panel_index)
    col_idx = {c: j for j, c in enumerate(wide.columns)}
    asset_cols = sorted(piv.columns)
    ret_mat: dict[str, pd.Series] = {}
    for a in asset_cols:
        s_map = piv[a].dropna().astype(str)
        out = pd.Series(np.nan, index=piv.index)
        for secid in set(s_map):
            if secid not in wide.columns:
                continue
            sel = s_map[s_map == secid].index
            out.loc[sel] = wide[secid].reindex(sel).to_numpy()
        cl = out.reindex(panel_index)
        ret_mat[a] = cl.pct_change(fill_method=None)
    if not ret_mat:
        return pd.Series(np.nan, index=panel_index)
    ret_df = pd.DataFrame(ret_mat).reindex(panel_index)
    basket = ret_df.mean(axis=1, skipna=True)
    return basket.where(ret_df.notna().any(axis=1))


def fut_load_signal(close: pd.DataFrame, front_calendar: pd.DataFrame,
                    daily_lake: Mapping[str, pd.DataFrame] | None,
                    **kw: Any) -> pd.DataFrame:
    """``+z20(beta_dFUT)`` -- beta to the EW FORTS front basket."""
    basket = fut_basket_return(front_calendar, daily_lake, close.index)
    return beta_signal_from_returns(close, basket, **kw)


def size_small_signal(issuesize: Mapping[str, float] | pd.Series,
                      close: pd.DataFrame) -> pd.DataFrame:
    """``-ln(ISSUESIZE)`` -- constant per-name small-cap tilt (no z).

    Reuses the F1a ``size_signal`` construction (ln of the current snapshot
    broadcast over days, zero/negative ISSUESIZE -> NaN) and inverts the sign
    so that a HIGH signal is a SMALL company (mechanism: negative expected
    sign -- small caps earn the tilt premium).
    """
    return -size_signal(issuesize, close)


def build_signals(close: pd.DataFrame, rgbi_close: pd.Series,
                  usd_close: pd.Series, brn_close: pd.Series,
                  front_calendar: pd.DataFrame,
                  daily_lake: Mapping[str, pd.DataFrame] | None,
                  issuesize: Mapping[str, float] | pd.Series,
                  cfg: R3Config | None = None) -> dict[str, pd.DataFrame]:
    """Assemble the 5 pre-registered R3 signals as wide frames.

    ``cfg`` supplies the beta/z windows; each signal embeds its pre-registered
    sign.  Pure + deterministic.
    """
    cfg = cfg or R3Config()
    kw = dict(window=cfg.beta_window, min_periods=cfg.beta_min_periods,
              z_window=cfg.beta_z_window, z_min=cfg.beta_z_min)
    return {
        "rate_load": rate_load_signal(close, rgbi_close, **kw),
        "fx_load": fx_load_signal(close, usd_close, **kw),
        "fut_load": fut_load_signal(close, front_calendar, daily_lake, **kw),
        "oil_load": oil_load_signal(close, brn_close, **kw),
        "size_small": size_small_signal(issuesize, close),
    }


# ---------------------------------------------------------------------------
# selection / gate (pure, testable)
# ---------------------------------------------------------------------------
def r3_selection(net_ir: Mapping[str, Mapping[str, float | None]],
                 threshold: float = GATE_ABS_IR) -> list[str]:
    """SIGNED selection into the book: net IR_c >= +threshold in BOTH segments.

    A component with a strong NEGATIVE IR_c (|IR| >= threshold, mechanism
    backwards) is NOT selected and its sign is NOT flipped -- the report shows
    both signed and |IR_c| (pre-reg T-20261209-05).  ``net_ir[name]`` maps
    ``{"net_ir_train": float|None, "net_ir_val": float|None}`` (@7bp).
    """
    sel: list[str] = []
    for name in sorted(net_ir):
        tr = net_ir[name].get("net_ir_train")
        va = net_ir[name].get("net_ir_val")
        if (tr is not None and va is not None
                and float(tr) >= threshold and float(va) >= threshold):
            sel.append(name)
    return sel


def r3_abs_ge(names: Sequence[str], net_ir: Mapping[str, Mapping[str, float | None]],
              threshold: float = GATE_ABS_IR) -> list[str]:
    """|net IR_c| >= ``threshold`` in both segments (gate-count bit, report)."""
    out: list[str] = []
    for name in sorted(names):
        tr = net_ir[name].get("net_ir_train")
        va = net_ir[name].get("net_ir_val")
        if tr is not None and va is not None:
            if abs(float(tr)) >= threshold and abs(float(va)) >= threshold:
                out.append(name)
    return out


def r3_gate(selected: Sequence[str], abs_ge: Sequence[str],
            avg_train: float | None, avg_val: float | None,
            rho_bar: float | None,
            gate_abs: float = GATE_ABS_IR, gate_avg: float = GATE_AVG_IR,
            rho_gate: float = RHO_GATE) -> tuple[dict[str, bool], bool]:
    """R3 gate bits (pre-reg T-20261209-05), all fail-closed.

    (1) >= 2 candidates with |IR_c| >= ``gate_abs`` in both segments;
    (2) avg net IR_c of the SELECTED (signed, >= +``gate_avg`` in both) >=
        ``gate_avg`` -- via the per-segment means;
    (3) rho-bar (vs lowturn + F2 book) <= ``rho_gate`` (None -> FAIL).
    """
    bits = {
        "n_abs_ge_2": bool(len(list(abs_ge)) >= 2),
        "avg_selected_ge_030": bool(
            avg_train is not None and avg_val is not None
            and min(float(avg_train), float(avg_val)) >= gate_avg),
        "rho_le_015": bool(rho_bar is not None and float(rho_bar) <= rho_gate),
    }
    return bits, bool(all(bits.values()))


def coverage_report(sig: pd.DataFrame, seg: pd.Series) -> dict[str, Any]:
    """Per-segment non-NaN day / cell coverage of a wide signal (informational)."""
    nonnan = sig.notna()
    any_day = nonnan.any(axis=1)
    out: dict[str, Any] = {"n_days_total": int(len(sig)),
                            "n_non_nan_cells": int(nonnan.sum().sum())}
    for s in ("train", "val"):
        m = seg.reindex(sig.index) == s
        out[s] = {
            "n_days": int(m.sum()),
            "n_days_with_data": int((nonnan.any(axis=1) & m).sum()),
            "n_cells_non_nan": int(nonnan[m].sum().sum()),
        }
    return out
