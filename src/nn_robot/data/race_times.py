"""Race-of-times attributes for W2 (PLAN-20261206b, T-20261206-09).

The wave replaces the (dead) static side prior with the **continuous race**
between the two symmetric 1.0-ATR barriers of the control label (1.0/1.65/H30,
ADR-0020):

* ``t_up``   = first-touch day index of ``+1.0*ATR`` (good for a long);
* ``t_down`` = first-touch day index of ``-1.0*ATR`` (good for a short);
* ``dt = t_down - t_up``; negative means the down barrier was touched first;
* ``up_first = (t_up < t_down)`` on resolved rows.

On the control label the race sign is **definitional** for the label winner
(measured: P(sign(dt) == label winner | d_y != 0) = 1.0 over the adm_30 pair
space), so predicting ``sign(dt)`` from PIT features is exactly the side
selector.  Rows where neither barrier is touched within ``h`` are censored
(missing ``dt``); a pair is ``resolved`` when either barrier is touched.

All functions are pure (no IO, no RNG without fixed seed) - the CLI in
``scripts/train_w2_race.py`` adds IO/manifests/determinism.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

RACE_TP_K = 1.0                 # symmetric race barriers (both 1.0 ATR)
RACE_SL_K = 1.0
H_CONTROL = 30                  # control horizon (frozen ADR-0020 geometry)
NOT_TOUCHED_HMAX = 61           # pool "not touched within HMAX=60" sentinel (HMAX+1)


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def to_day_indices(series: Any) -> np.ndarray:
    """Touch columns -> int day-index array; NaN -> -1 (censored marker)."""
    a = pd.to_numeric(pd.Series(series), errors="coerce").to_numpy(dtype=float)
    out = np.full(len(a), -1, dtype=np.int64)
    fin = np.isfinite(a) & (a >= 0)
    out[fin] = a[fin].astype(np.int64)
    return out


def race_attributes(
    frame: pd.DataFrame,
    *,
    h: int = H_CONTROL,
    obs_limit: int = NOT_TOUCHED_HMAX - 1,
    tp_col: str = "tp_1.00_L",
    sl_col: str = "sl_1.00_L",
) -> pd.DataFrame:
    """Per-row race attributes of the long-side 1.0-ATR race.

    ``frame`` must carry the long-side first-touch day-index columns
    (``tp_1.00_L`` / ``sl_1.00_L`` by default, e.g. from ``pair_frame``).
    Two horizons are kept apart (pure arithmetic over the touch indices):

    * the **label window** ``h`` (=30): ``resolved``/``up_first``/``t_exit``
      describe which 1.0-ATR barrier is touched within ``h`` - the quantity
      that is definitionally equal to the control-label winner on
      ``d_y != 0`` rows; ``censored`` = neither touched within ``h``;
    * the **observation window** ``obs_limit`` (=60 = pool HMAX): a pair is
      ``observed`` when *both* touches are known within ``HMAX``, so ``dt``
      is fully observed (right-censored rows ``dt=NaN`` are the Tobit-like
      censored subset, excluded from the regressor fit).

    Returns a DataFrame aligned to ``frame`` with columns:

    - ``t_up``/``t_down``: touch day indices (1-based; ``HMAX+1`` = never
      touched within the pool's 60-day window);
    - ``resolved``: either barrier touched within ``h``;
    - ``censored``: neither touched within ``h`` (label-side timeout);
    - ``up_first``: long 1.0 barrier touched before the short one within ``h``
      (bool; NaN on censored rows);
    - ``t_exit`` = ``min(t_up, t_down, h)`` - resolution day index within
      ``h`` (``h`` on timeout);
    - ``observed``: both touches known within ``obs_limit``;
    - ``dt`` = ``t_down - t_up`` on observed rows (int64; NaN on
      right-censored rows).

    Deterministic: pure arithmetic over its inputs.
    """
    if int(h) < 1:
        raise ValueError(f"h must be >= 1, got {h}")
    if int(obs_limit) < int(h):
        raise ValueError(f"obs_limit must be >= h, got {obs_limit}")
    t_up = to_day_indices(frame[tp_col])
    t_down = to_day_indices(frame[sl_col])
    # touch day indices are 1-based; <=0 means censored (NaN/-1 marker) so it
    # must not count as a touch even though it satisfies any `<= limit` test
    up_hit = (t_up >= 1) & (t_up <= h)
    down_hit = (t_down >= 1) & (t_down <= h)
    resolved = up_hit | down_hit
    censored = ~resolved
    observed = (t_up >= 1) & (t_up <= obs_limit) & (t_down >= 1) & (t_down <= obs_limit)
    # float, not bool: censored rows (neither barrier touched within h) carry NaN
    up_first = np.full(len(frame), np.nan, dtype=np.float64)
    up_first[resolved] = t_up[resolved] < t_down[resolved]
    t_exit = np.full(len(frame), h, dtype=np.int64)
    both = up_hit & down_hit
    t_exit[both] = np.minimum(t_up[both], t_down[both])
    only = resolved & ~both
    t_exit[only] = np.where(up_hit[only], t_up[only], t_down[only])
    dt = np.full(len(frame), np.nan, dtype=np.float64)
    dt[observed] = (t_down[observed] - t_up[observed]).astype(np.float64)
    return pd.DataFrame({
        "t_up": t_up.astype(np.int64),
        "t_down": t_down.astype(np.int64),
        "dt": dt,
        "up_first": up_first,
        "resolved": resolved,
        "censored": censored,
        "observed": observed,
        "t_exit": t_exit.astype(np.int64),
    }, index=frame.index)


# ---------------------------------------------------------------------------
# Summary (pure) - used by reports/tests
# ---------------------------------------------------------------------------


def race_summary(pair: pd.DataFrame, m: dict[str, np.ndarray],
                 race: pd.DataFrame, *, h: int = H_CONTROL) -> dict[str, Any]:
    """Compact population summary over the admitted race rows.

    ``pair`` is the pair frame, ``m`` the cell mask (``adm``/``y_long``/
    ``y_short``), ``race`` the race_attributes aligned to ``pair``.
    """
    adm = np.asarray(m["adm"], dtype=bool)
    dy = (np.asarray(m["y_long"]).astype(int) - np.asarray(m["y_short"]).astype(int))
    upf = race["up_first"].to_numpy(dtype=float)[adm]
    fin_up = np.isfinite(upf)
    obs = np.asarray(race["observed"])[adm]
    # definitional check: race sign == label winner on informative rows
    inf = dy[adm] != 0
    ok = inf & fin_up
    sign_ok = float(
        (np.where(upf[ok] > 0, 1, -1) == dy[adm][ok].astype(int)).mean()) \
        if ok.any() else float("nan")
    return {
        "h": int(h),
        "n_adm": int(adm.sum()),
        "n_resolved": int(np.asarray(race["resolved"])[adm].sum()),
        "n_censored": int(np.asarray(race["censored"])[adm].sum()),
        "n_observed_full": int(obs.sum()),
        "n_right_censored": int(adm.sum() - int(obs.sum())),
        "n_dy": int(inf.sum()),
        "up_first_base": float(upf[fin_up].mean()) if fin_up.any() else float("nan"),
        "p_race_sign_equals_label_winner_on_dy": sign_ok,
        "dt_min": float(np.nanmin(race["dt"].to_numpy(dtype=float)[adm])),
        "dt_max": float(np.nanmax(race["dt"].to_numpy(dtype=float)[adm])),
        "dt_median": float(np.nanmedian(race["dt"].to_numpy(dtype=float)[adm])),
    }


__all__ = [
    "RACE_TP_K", "RACE_SL_K", "H_CONTROL", "NOT_TOUCHED_HMAX",
    "sha256_bytes", "sha256_file", "to_day_indices",
    "race_attributes", "race_summary",
]
