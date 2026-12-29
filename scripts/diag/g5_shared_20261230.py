"""G5 (PLAN-20261229 rev.4, ADR-0071) — общие загрузчики + dividend-adjusted панель.

Разделяемый модуль для построения/чтения immutabled-датасета ``g5-20261230``.
Вся методика цен — v2.1 (multiplicative back-adjustment) ровно как в шаге A
``surge_g5_base_adjusted_v2_20261230.py``; маска корп. действий — канон G3
(``surge_g3_canon_20261229.py``, whitelist ``1557d99c…``); вселенная — shortable 73
(G1, freeze ``4b1f80db…``).

Функции этого модуля переиспользуют загрузчики G4 (``surge_g4_screen_20261229.py``:
``load_battery``/``load_a1``/``load_shared``/``load_universe_shortable``/
``build_mask``/``audit_panel``) и аджаст-функции шага A (``dividend_events``/
``load_fx_daily``/``build_mult_adjusted``/``scale_entry_map``) — без копирования
логики.  ``load_g5()`` возвращает готовый срез:

* ``raw`` — исходная панель 153u (включая маску G3 через ``pm``);
* ``pm`` — masked_panel_copy (G3);
* ``panel`` — dividend-adjusted masked-панель (close/high/low/open = raw × F);
* ``F`` — фактор back-adjustment (n × m);
* ``ep``, ``ep_adj`` — raw/adjusted entry-map (delay-7 fill);
* ``adj_audit``, ``shortable``, ``secids``, ``n_mask_slots``, ``whitelist_sha``.

CPI-only, детерминировано, ``test`` (≥ 2025-04-24) не читается.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
for _p in ("src", "scripts", "scripts/diag"):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

import surge_g4_screen_20261229 as g4s  # noqa: E402
import surge_g3_canon_20261229 as g3    # noqa: E402
import surge_g5_base_adjusted_v2_20261230 as g5base  # noqa: E402

# --- канонические константы данных -------------------------------------------
HOURLY_CACHE = ROOT / ".tmp" / "hg_hourly_300.parquet"
ENTRY_CACHE = ROOT / ".tmp" / "hg_hourly_entry_300.parquet"
DIV_PARQUET = g5base.DIV_PARQUET
FX_PARQUET = g5base.FX_PARQUET
EX_SWITCH = g5base.EX_SWITCH
MAX_PANEL_DAY = g4s.MAX_PANEL_DAY
TRAIN_END = g4s.TRAIN_END
FIRST_VAL_DAY = pd.Timestamp("2023-09-13")
VAL_END = pd.Timestamp("2025-04-23 23:00")
WHITELIST_SHA256 = g4s.WHITELIST_SHA256

# параметры датасета
DATASET_NAME = "g5-20261230"
SEED = 20261230
N_NAMES = 153
N_FOLDS, PURGE, EMBARGO = 8, 8, 24


def load_module(path: Path, name: str):
    """Загрузить модуль по пути (без установки пакета)."""
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def load_battery():
    return g4s.load_battery()


def load_a1():
    return g4s.load_a1()


def load_shared(b):
    """b._shared() со скор-путём gbdt70 (канон G3/G4)."""
    return g4s.load_shared(b)


def load_universe_shortable() -> list:
    return g4s.load_universe_shortable()


def build_mask(secids, panel):
    wl_sha, m_events, eslots, n_slots, pm = g4s.build_mask(g3, secids, panel)
    return wl_sha, m_events, eslots, n_slots, pm


def audit_panel(panel) -> dict:
    return g4s.audit_panel(panel)


def dividend_events(div_df, secids, panel, fx_daily=None):
    return g5base.dividend_events(div_df, secids, panel, fx_daily)


def load_fx_daily(path: Path) -> dict:
    return g5base.load_fx_daily(path)


def build_mult_adjusted(pm, panel, secids, div_df, fx_daily=None):
    return g5base.build_mult_adjusted(pm, panel, secids, div_df, fx_daily)


def scale_entry_map(ep: dict, panel, F: np.ndarray):
    return g5base.scale_entry_map(ep, panel, F)


def entry_map_matrix(panel, ep: dict) -> np.ndarray:
    """(n, m) float fill-map из dict {(secid, day, hour): fill}; NaN вне карты."""
    col_of = {str(s): i for i, s in enumerate(panel.secids)}
    slot_of: dict[tuple, int] = {}
    for s in range(panel.n):
        slot_of[(pd.Timestamp(panel.slot_day[s]), int(panel.slot_hour[s]))] = s
    out = np.full((int(panel.n), int(panel.m)), np.nan, dtype=np.float64)
    for (nm, day, hour), fill in ep.items():
        s = slot_of.get((pd.Timestamp(day), int(hour)))
        c = col_of.get(str(nm))
        if s is None or c is None:
            continue
        out[s, c] = float(fill)
    return out


def load_hourly_volume(raw_panel) -> np.ndarray:
    """(n, m) объём из часового кэша, выровнённый по raw-панели (PIT, не
    зависит от аджаста; маска OHLC объём не меняет)."""
    from nn_robot.data import hg_d2_features as _d2f
    h = pd.read_parquet(HOURLY_CACHE)
    h["day"] = pd.to_datetime(h["day"])
    n, m = int(raw_panel.n), int(raw_panel.m)
    vol = np.full((n, m), np.nan, dtype=np.float64)
    ri, ci = _d2f._coords(h, raw_panel)
    vol[ri, ci] = h["volume"].to_numpy(float)
    return vol


def load_g5() -> dict:
    """Полный срез G5: battery -> canon-ensure -> adj-панель + entry map."""
    b = load_battery()
    load_a1()
    sh = load_shared(b)

    # -- сырая панель (153u) + аудит + маска G3 --------------------------------
    panel = sh["panel"]
    secids = list(panel.secids)
    assert len(secids) == N_NAMES, f"panel names {len(secids)} != {N_NAMES}"
    audit_panel(panel)                       # assert max day <= 2025-04-23
    shortable = load_universe_shortable()
    wl_sha, m_events, eslots, n_mask_slots, pm = build_mask(secids, panel)

    # -- dividend-adjusted панель (методика v2.1) ------------------------------
    div = pd.read_parquet(DIV_PARQUET)
    div["dividend_net"] = pd.to_numeric(div["dividend_net"], errors="coerce")
    div_panel = div[div["secid"].isin([str(s) for s in secids])]
    fx_daily = load_fx_daily(FX_PARQUET)
    panel_adj, F, adj_audit = build_mult_adjusted(pm, panel, secids,
                                                  div_panel, fx_daily)

    # -- adjusted entry-map (delay-7 fill × F) для барьерных таргетов ----------
    ep_raw = sh["ep"]
    ep_adj_dict, n_ep_miss = scale_entry_map(ep_raw, panel, F)
    ep_adj = entry_map_matrix(panel_adj, ep_adj_dict)
    vol = load_hourly_volume(panel)

    return dict(
        raw=panel, pm=pm, panel=panel_adj, F=F, adj_audit=adj_audit,
        ep_raw=ep_raw, ep_adj=ep_adj, n_ep_unmapped=int(n_ep_miss),
        vol=vol,
        secids=secids, shortable=shortable, whitelist_sha=wl_sha,
        m_events=m_events, eslots=eslots, n_mask_slots=int(n_mask_slots),
        sh=sh,
    )
