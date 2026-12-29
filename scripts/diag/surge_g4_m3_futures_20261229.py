"""G4 (PLAN-20261229-goal3) — M3 лид-лаг: новые фичи из 1m-фьючерсов
(нефть BR, CNY CNYRUBF, индекс RTS RI) на едином экране альфа-скрининга.

Пре-рег T-20261229-116 (коммит `bedaeaa`, критерии зафиксированы — НЕ меняются):

* метрика ``EV@top-k`` = ``topk_ev_hit`` (k=5, H=8, cost 14.5 бп RT),
  панель = канон-маска G3 (``masked_panel_copy``/``mask_score_events``,
  whitelist ``1557d99c…``) x allленная shortable 73 (``restrict_columns``).
  Конвенция скора: ``score=|z|``, ``sides=sign(z)`` (0 вне allленной/маски).
* База: ``G`` из ``reports/surge-cand3-gbdt70.S.npz`` на той же маске/allленной
  → ``EV_base`` (вычисляется здесь; ~9 бп).
* Варианты (ровно 3, семейство для FDR): M3a лид BR (нефть), M3b лид CNY
  (CNYRUBF, v1 2022+), M3c лид RI (RTS-фьючерс).
* Сигнал: ``raw(s,j) = beta_{A,j}(s) * asset_ret_A(s)``, где ``asset_ret_A(s)`` —
  доходность фронт-серии ассета за [hidx(s-1), hidx(s)) (PIT: последний 1m-бар
  с begin < hidx(s), никакой бар begin >= hidx(s)); ``beta`` — расширяющаяся
  PIT-регрессия часовой доходности акции на доходность ассета (min 120 пар,
  слот s не включает себя). ``z`` — z-норм параметрами ТОЛЬКО train-префикса
  (<= TRAIN_END 2023-09-12), ``score=|z|``, ``sides=sign(z)``.
* Планка PASS: ``EV >= max(EV_base*1.15, 30 бп)`` И годы >=5/7 И FDR BH(3)<=0.10
  (альтернатива: EV >= 60 бп). FDR-основа — day-block bootstrap p (B=2000,
  seed фикс, статистика = per-bet EV ровно как в ``topk_ev_hit``).
* Заповедник: панель <= 2025-04-23 (assert), фьючерсные бары — только
  ``begin < 2025-04-23 20:00 UTC`` (= 23:00 MSK, последний бар, лежащий строго
  до MAX_PANEL_DAY 23:00 MSK), n_test=0.

Артефакты: `scripts/diag/surge_g4_m3_futures_20261229.py`,
`tests/test_surge_g4_m3_futures.py`, `reports/g4-m3-20261229.{json,md}`.

Запуск (реальный, CPU):
    .\\scripts\\run.ps1 scripts\\diag\\surge_g4_m3_futures_20261229.py
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
for _p in ("src", "scripts", "scripts/diag"):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

from nn_robot.data.hg_d3_metrics import topk_ev_hit        # noqa: E402
from nn_robot.data.hg_d0_stats import forward_own_returns, own_hourly_returns  # noqa: E402

BATTERY = ROOT / "scripts" / "diag" / "surge_cand2_accept_20261228.py"
G3_MOD  = ROOT / "scripts" / "diag" / "surge_g3_canon_20261229.py"

# --- пре-рег константы (T-20261229-116; фиксация ДО вычислений) -----------------
K = 5
H = 8
COST_BP_RT = 14.5
TRAIN_END = pd.Timestamp("2023-09-12 23:00")
MAX_PANEL_DAY = pd.Timestamp("2025-04-23")
MIN_BETA_OBS = 120
FDR_ALPHA = 0.10
YEAR_MIN_POS = 5          # >=5/7
EV_BAR_ABS_ALT_BP = 60.0  # альтернатива плана
BOOT_B = 2000
BOOT_SEED = 20261229
# последний нужный бар: строго до hidx_max = 2025-04-23 23:00 MSK = 20:00 UTC
SANCTUARY_CUT_UTC = pd.Timestamp("2025-04-23 20:00:00", tz="UTC")
FUT_TZ = "Europe/Moscow"
TICKET = "T-20261229-116"

CANDLES_V2 = ROOT / "data" / "raw" / "moex_iss_v2" / "RUN-20261130-214437-b199927" / "candles"
FRONT_CAL = ROOT / "data" / "reference" / "front_v2" / "RUN-20261201-062645-b199927" / "front_calendar.parquet"
CNY_1M = ROOT / "data" / "raw" / "moex_iss" / "candles" / "RUN-20261128-211210-3fe426b" / "CNYRUBF" / "1m.parquet"
UNIVERSE_JSON = ROOT / "data" / "reference" / "tradable_universe" / "RUN-20261228-g1" / "universe.json"
GBDT70_NPZ = ROOT / "reports" / "surge-cand3-gbdt70.S.npz"

ASSETS = [("M3a", "BR"), ("M3b", "CNY"), ("M3c", "RI")]


# ---------------------------------------------------------------------------
# A. фронт-серия ассета из 1m-фьючерсов (чистые функции, unit-тестируются)
# ---------------------------------------------------------------------------

def sanctuary_cut_utc():
    """Граница заповедника для баров фьючерсов (UTC): последний нужный бар
    строго до hidx_max 2025-04-23 23:00 MSK = 20:00 UTC. Доступ к данным
    begin >= cut запрещён (заповедник 2025-04-24+ не читается, ADR-0044)."""
    return SANCTUARY_CUT_UTC


def filter_bars_sanctuary(df: pd.DataFrame, cut_utc) -> pd.DataFrame:
    """Оставляет только бары ``begin < cut_utc`` (известно до заповедника)."""
    b = pd.to_datetime(df["begin"], utc=True)
    return df.loc[b < pd.to_datetime(cut_utc, utc=True)].reset_index(drop=True)


def to_msk_naive(begin_utc) -> np.ndarray:
    """UTC -> naive MSK (datetime64[us]); MOEX торговое время фиксировано UTC+3."""
    return pd.Series(begin_utc).dt.tz_convert(FUT_TZ).dt.tz_localize(None) \
        .to_numpy(dtype="datetime64[us]")


def build_front_series(secid_days: dict, load_df, cut_utc) -> pd.DataFrame:
    """Склейка 1m-баров по фронт-контрактам: {secid: set(day.date)} — дни, где
    secid является фронтом (asset, day) из front_calendar; ``load_df(secid)`` —
    DataFrame [begin_utc(tz-aware), close] уже отфильтрованный ``cut_utc``.

    Возвращает df [begin_msk(naive), close, secid], отсортированный по begin_msk.
    Только бары на днях, где secid — фронт (контракт-вне-фронта не смешивается).
    """
    frames = []
    for secid, dset in sorted(secid_days.items()):
        df = load_df(secid)
        if df is None or len(df) == 0:
            continue
        m = pd.Series(df["begin_utc"]).dt.tz_convert(FUT_TZ)
        keep = m.dt.date.isin(dset)
        if not keep.any():
            continue
        sub = df.loc[keep, ["begin_utc", "close"]].copy()
        sub["secid"] = secid
        sub["begin_msk"] = m[keep].dt.tz_localize(None).to_numpy(dtype="datetime64[us]")
        frames.append(sub[["begin_msk", "close", "secid"]])
    if not frames:
        return pd.DataFrame(columns=["begin_msk", "close", "secid"])
    out = pd.concat(frames, ignore_index=True).sort_values("begin_msk").reset_index(drop=True)
    return out


def close_prev_for_hidx(front: pd.DataFrame, hidx) -> tuple:
    """Для каждого слота: close последнего 1m-бара c begin < hidx[s] и его secid.

    PIT: используется только последний бар строго до начала слота; никакой бар
    с begin >= hidx[s] не участвует (np.searchsorted side='left' - 1).
    """
    b = front["begin_msk"].to_numpy(dtype="datetime64[us]")
    c = front["close"].to_numpy(dtype=np.float64)
    s = front["secid"].to_numpy()
    h = np.asarray(hidx, dtype="datetime64[us]")
    pos = np.searchsorted(b, h, side="left")
    ok = pos > 0
    idx = np.maximum(pos - 1, 0)
    close_prev = np.where(ok, c[idx], np.nan)
    secid_prev = np.where(ok, s[idx], "")
    return close_prev, secid_prev


def asset_ret_series(close_prev: np.ndarray, secid_prev: np.ndarray) -> np.ndarray:
    """asset_ret_A(s) = closeA_prev(s)/closeA_prev(s-1) - 1 (известно на открытии
    слота s). NaN: нет цены, nonpositive знаменатель, roll-граница фронта
    (secid сменился между s-1 и s), s == 0."""
    n = int(len(close_prev))
    r = np.full(n, np.nan, dtype=np.float64)
    for s in range(1, n):
        p0 = close_prev[s]
        p1 = close_prev[s - 1]
        if not np.isfinite(p0) or not np.isfinite(p1) or p1 <= 0.0:
            continue
        if secid_prev[s] != secid_prev[s - 1]:
            continue
        r[s] = p0 / p1 - 1.0
    return r


# ---------------------------------------------------------------------------
# B. бета и сигнал (чистые функции)
# ---------------------------------------------------------------------------

def own_hourly_returns_masked(panel) -> np.ndarray:
    """Часовые own-bar доходности акций из (замаскированной) панели."""
    return own_hourly_returns(np.asarray(panel.close, dtype=np.float64))


def expanding_beta(r_stock: np.ndarray, asset_ret: np.ndarray,
                   min_obs: int = MIN_BETA_OBS) -> np.ndarray:
    """Расширяющаяся PIT-бета: beta_{A,j}(s) = OLS-склон r_j ~ asset_ret по всем
    парным наблюдениям с индексом < s (слот s не включает себя). min 120 пар,
    иначе NaN. Векторизовано по колонкам (cumsum). Детерминировано."""
    n, m = r_stock.shape
    a = np.asarray(asset_ret, dtype=np.float64)
    finx = np.isfinite(a)
    pair = np.isfinite(r_stock) & finx[:, None]
    X = np.where(pair, a[:, None], 0.0)
    X2 = X * X
    Y = np.where(pair, r_stock, 0.0)
    XY = X * Y
    cnt = pair.astype(np.int64)
    CX = np.cumsum(X, axis=0)
    CY = np.cumsum(Y, axis=0)
    CX2 = np.cumsum(X2, axis=0)
    CXY = np.cumsum(XY, axis=0)
    CN = np.cumsum(cnt, axis=0)
    beta = np.full((n, m), np.nan, dtype=np.float64)
    for s in range(1, n):
        sx, sy, sxx, sxy, cn = CX[s - 1], CY[s - 1], CX2[s - 1], CXY[s - 1], CN[s - 1]
        denom = cn * sxx - sx * sx
        ok = (cn >= min_obs) & (denom != 0.0)
        b = np.where(ok, (cn * sxy - sx * sy) / np.where(denom == 0.0, np.nan, denom), np.nan)
        beta[s] = b
    return beta


def zscore_train(raw: np.ndarray, train_mask: np.ndarray) -> tuple:
    """z-норм параметрами только по train-префиксу (pooled, все (s,j));
    PIT: mu/sigma не используют слоты после TRAIN_END."""
    mask = np.asarray(train_mask)[:, None]
    flat = raw[mask & np.isfinite(raw)]
    mu = float(np.mean(flat))
    sd = float(np.std(flat))
    if not np.isfinite(mu) or not np.isfinite(sd) or sd <= 0.0:
        return np.zeros_like(raw), mu, sd
    z = (raw - mu) / sd
    return z, mu, sd


def make_signal(beta: np.ndarray, asset_ret: np.ndarray) -> np.ndarray:
    """raw(s,j) = beta(s,j) * asset_ret(s) (ассет-доходность общего слота)."""
    return beta * asset_ret[:, None]


def signal_to_score_sides(z: np.ndarray, score_masked, sides_mask) -> tuple:
    """Конвенция экрана: score=|z|, sides=sign(z); sides=0 вне маски/NaN скора."""
    score = np.abs(z)
    sides = np.where(np.isfinite(z), np.sign(z), 0.0)
    score = np.where(sides_mask, score, np.nan)
    sides = np.where(np.isfinite(score) & sides_mask, sides, 0.0)
    return score, sides.astype(np.int64)


# ---------------------------------------------------------------------------
# C. слот-серии EV (для по-year и day-block bootstrap; зеркалит topk_ev_hit)
# ---------------------------------------------------------------------------

def slot_ev_arrays(panel, score: np.ndarray, sides: np.ndarray,
                   k: int = K, H: int = H, cost_bp_rt: float = COST_BP_RT,
                   warmup_days: int = 60) -> tuple:
    """Per-slot (mean net, n bets) — ТОЧНАЯ копия логики topk_ev_hit (та же
    переборка, тот же warmup). Агрегат roll-up совпадает с официальной метрикой
    (QA сверяется в тестах)."""
    C = np.asarray(panel.close, dtype=np.float64)
    fwd = forward_own_returns(C, H)
    S = np.asarray(score, dtype=np.float64)
    SN = np.asarray(sides, dtype=np.int64)
    warm_start = int(np.searchsorted(np.asarray(panel.day_idx), warmup_days, side="left"))
    ev = np.full(panel.n, np.nan, dtype=np.float64)
    nb = np.zeros(panel.n, dtype=np.int64)
    for s in range(warm_start, panel.n):
        row = S[s]
        sn = SN[s]
        fin = np.isfinite(row) & np.isfinite(C[s]) & (sn != 0)
        idx = np.flatnonzero(fin)
        if len(idx) < k:
            continue
        top = idx[np.argsort(-row[idx], kind="stable")[:k]]
        fw = fwd[s, top]
        sg = sn[top]
        good = np.isfinite(fw)
        if not good.any():
            continue
        signed = sg[good] * fw[good]
        net = signed - cost_bp_rt / 1e4
        ev[s] = float(np.mean(net))
        nb[s] = int(len(net))
    return ev, nb


def aggregate_perbet_ev(slot_ev: np.ndarray, slot_n: np.ndarray) -> float:
    """Per-bet EV (bp) — агрегат, совпадающий с ``ev_bp_per_trade`` топ-k метрики."""
    mask = slot_n > 0
    total = float(np.nansum(slot_ev[mask] * slot_n[mask]))
    nn = int(slot_n[mask].sum())
    return float(total / nn * 1e4) if nn else float("nan")


def per_year_ev_bp(slot_ev: np.ndarray, slot_n: np.ndarray, slot_day) -> dict:
    """{year: (ev_bp per bet, n_bets, n_slots)} по календарным годам слота."""
    yrs = np.array([pd.Timestamp(d).year for d in slot_day])
    out = {}
    for y in sorted(set(yrs.tolist())):
        m = (yrs == y) & (slot_n > 0)
        if not m.any():
            continue
        nn = int(slot_n[m].sum())
        ev_f = float(np.nansum(slot_ev[m] * slot_n[m]) / nn) if nn else float("nan")
        out[int(y)] = {"ev_bp": round(ev_f * 1e4, 3), "n_bets": nn,
                       "n_slots": int(slot_n[m].size)}
    return out


def day_block_bootstrap_ev_p(slot_ev: np.ndarray, slot_n: np.ndarray, slot_day,
                             B: int = BOOT_B, seed: int = BOOT_SEED) -> dict:
    """Bootstrap p (day-block) против H0 {EV <= 0}; статистика = per-bet EV ровно
    как headline-метрика. Дет<=: p = (1 + #{boot_b <= 0})/(B+1). Источник RNG —
    default_rng(BOOT_SEED)."""
    days = np.array([pd.Timestamp(d).date() for d in slot_day])
    day_idx = np.array([int(i) for i in pd.factorize(days)[0]])
    nd = int(day_idx.max()) + 1
    day_sum_ev = np.zeros(nd)
    day_sum_n = np.zeros(nd, dtype=np.float64)
    m = slot_n > 0
    np.add.at(day_sum_ev, day_idx[m], slot_ev[m] * slot_n[m])
    np.add.at(day_sum_n, day_idx[m], slot_n[m])
    obs = float(day_sum_ev.sum() / day_sum_n.sum())
    rng = np.random.default_rng(int(seed))
    boots = np.empty(B)
    for b_idx in range(B):
        pick = rng.integers(0, nd, size=nd)
        se = day_sum_ev[pick].sum()
        sn = day_sum_n[pick].sum()
        boots[b_idx] = (se / sn) if sn > 0 else np.nan
    boots = boots[np.isfinite(boots)]
    p = float((1.0 + np.count_nonzero(boots <= 0.0)) / (len(boots) + 1)) \
        if len(boots) else 1.0
    return {"p_value": round(p, 4), "obs_ev_frac": obs, "B": int(len(boots)),
            "seed": int(seed), "n_days": int(nd)}


def bh_qvalues(p_values) -> np.ndarray:
    """Benjamini–Hochberg q-values (входной порядок). Монотонная коррекция."""
    p = np.asarray([float(x) for x in p_values])
    n = len(p)
    order = np.argsort(p, kind="stable")
    ranked = p[order]
    q = ranked * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q_out = np.empty(n)
    q_out[order] = q
    return q_out


# ---------------------------------------------------------------------------
# D. загрузка реальных данных (батарея, G3 маска, фьючерсы)
# ---------------------------------------------------------------------------

def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _battery():
    return _load_module(BATTERY, "cand2_battery")


def _g3mod():
    return _load_module(G3_MOD, "surge_g3_canon")


def load_1m(secid: str, root: Path, cut_utc) -> pd.DataFrame | None:
    """1m.parquet контракта: [begin_utc(UTC), close], бары только < cut_utc."""
    p = root / secid / "1m.parquet"
    if not p.exists():
        return None
    df = pd.read_parquet(p, columns=["begin", "close"])
    df = filter_bars_sanctuary(df, cut_utc)
    df["begin_utc"] = pd.to_datetime(df["begin"], utc=True)
    return df[["begin_utc", "close"]]


def build_loader(root: Path, cut_utc, cache: dict | None = None):
    """Кэширующий loader одного контракта (1m.parquet, sanctuary-фильтр)."""
    def loader(secid: str):
        if cache is not None and secid in cache:
            return cache[secid]
        df = load_1m(secid, root, cut_utc)
        if cache is not None:
            cache[secid] = df
        return df
    return loader


def front_secid_days(fc: pd.DataFrame, asset: str, max_day=MAX_PANEL_DAY) -> dict:
    """{secid: set(day.date())} — дни, где secid — фронт (asset, day) <= max_day."""
    sub = fc[(fc["asset"] == asset) & (fc["day"] <= pd.Timestamp(max_day))]
    out: dict = {}
    for secid, day in zip(sub["secid"], sub["day"]):
        out.setdefault(str(secid), set()).add(pd.Timestamp(day).date())
    return out


def cny_series(cut_utc) -> pd.DataFrame:
    """CNYRUBF v1 как единая 'фронт'-серия (secid='CNYRUBF'); покрытие с 2022."""
    df = pd.read_parquet(CNY_1M, columns=["begin", "close"])
    df = filter_bars_sanctuary(df, cut_utc)
    df["begin_utc"] = pd.to_datetime(df["begin"], utc=True)
    out = pd.DataFrame({
        "begin_msk": to_msk_naive(df["begin_utc"]),
        "close": df["close"].to_numpy(dtype=np.float64),
        "secid": np.full(len(df), "CNYRUBF", dtype=object),
    }).sort_values("begin_msk").reset_index(drop=True)
    return out


# ---------------------------------------------------------------------------
# E. оркестрация одного варианта
# ---------------------------------------------------------------------------

def evaluate_variant(panel_masked, score, sides, slot_day, train_mask,
                     label: str) -> dict:
    """Метрики top-k + по-year + bootstrap p (bootstrap только по train? no —
    bootstrap по всем слотs, как и headline EV; p-value H0 {EV<=0})."""
    res = topk_ev_hit(panel_masked, score, sides, k=K, H=H, cost_bp_rt=COST_BP_RT)
    ev, nb = slot_ev_arrays(panel_masked, score, sides)
    agg_bp = aggregate_perbet_ev(ev, nb)
    assert abs(agg_bp - (res["ev_bp_per_trade"] or float("nan"))) < 1e-3, \
        f"{label}: slot-roll-up {agg_bp} != topk {res['ev_bp_per_trade']}"
    py = per_year_ev_bp(ev, nb, slot_day)
    yrs = sorted(int(kk) for kk in py.keys())
    n_pos = sum(1 for yy in yrs if py[yy]["ev_bp"] > 0)
    n_years = len(yrs)
    boot = day_block_bootstrap_ev_p(ev, nb, slot_day)
    return {"label": label, "n_bets": int(res["n_bets"]),
            "ev_bp_per_trade": res["ev_bp_per_trade"],
            "hit": res["hit"], "precision_k": res["precision_k"],
            "per_year": py, "n_years_pos": int(n_pos), "n_years": int(n_years),
            "fdr_p": boot, "ev_frac_from_slot_agg": agg_bp}


def verdict(v: dict, ev_base_bp: float) -> dict:
    mev = v["ev_bp_per_trade"]
    ev_ok = bool(mev is not None and (mev >= max(ev_base_bp * 1.15, 30.0)
                                      or mev >= EV_BAR_ABS_ALT_BP))
    yrs_ok = bool(v["n_years_pos"] >= YEAR_MIN_POS and v["n_years"] >= YEAR_MIN_POS)
    fdr_ok = bool(v["fdr_p"]["p_value"] <= FDR_ALPHA)
    return {"ev_bar": ev_ok, "years_bar_5of7": yrs_ok, "fdr_bar_le_010": fdr_ok,
            "pass": bool(ev_ok and yrs_ok and fdr_ok),
            "rule": "EV >= max(EV_base*1.15, 30bp) OR EV>=60bp; years>=5/7; "
                    "FDR BH(3)<=0.10"}


# ---------------------------------------------------------------------------
# F. SHA / git / аудит
# ---------------------------------------------------------------------------

def sha256_of(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git_rev() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT),
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:                                    # noqa: BLE001 (аудит)
        return "unknown"


def coverage_report(asset_ret: np.ndarray, slot_day) -> dict:
    """Покрытие ассета: слоты с валидным asset_ret по годам + первый/последний."""
    yrs = np.array([pd.Timestamp(d).year for d in slot_day])
    by_year = {}
    for y in sorted(set(yrs.tolist())):
        m = yrs == y
        by_year[int(y)] = int(np.count_nonzero(np.isfinite(asset_ret[m])))
    return {"by_year_slots_finite": by_year,
            "total_slots": int(len(asset_ret)),
            "finite_slots": int(np.count_nonzero(np.isfinite(asset_ret))),
            "min_slot_day": str(pd.Timestamp(slot_day[0]).date()),
            "max_slot_day": str(pd.Timestamp(slot_day[-1]).date())}


# ---------------------------------------------------------------------------
# G. main
# ---------------------------------------------------------------------------

def run(out_prefix: str = "reports/g4-m3-20261229") -> int:
    t0 = time.time()
    b = _battery()
    g3 = _g3mod()

    # ---- панель (батарея) + G3 маска ---------------------------------------
    b._SCORE_PATH = str(ROOT / GBDT70_NPZ)
    b._shared.cache_clear()
    sh = b._shared()
    panel = sh["panel"]
    secids = list(panel.secids)
    panel_max_date = pd.Timestamp(max(pd.Timestamp(d) for d in panel.slot_day)).date()
    assert pd.Timestamp(panel_max_date) <= MAX_PANEL_DAY, \
        f"панель содержит дни > {MAX_PANEL_DAY.date()}: {panel_max_date} (заповедник до G8)"

    whitelist_sha = sha256_of(g3.WHITELIST)
    assert whitelist_sha == g3.WHITELIST_SHA256, \
        f"whitelist sha256 {whitelist_sha} != {g3.WHITELIST_SHA256}"
    table = json.loads(g3.WHITELIST.read_text(encoding="utf-8"))
    events = g3.maskable_events(table, secids)
    eslots = g3.event_slots(secids, list(panel.slot_day), events)
    panel_masked = g3.masked_panel_copy(panel, eslots)
    n_slots_nulled = sum(ev["n"] for ev in eslots)

    universe = json.loads(UNIVERSE_JSON.read_text(encoding="utf-8"))
    shortable = universe["shortable"]
    assert len(shortable) == universe["n_shortable"]

    slot_day = np.asarray([pd.Timestamp(x).normalize() for x in panel.slot_day])
    hidx_np = np.asarray(pd.to_datetime(np.asarray(panel.hidx)))
    train_mask = pd.to_datetime(np.asarray(panel.hidx)) <= TRAIN_END
    is_test_after = slot_day > MAX_PANEL_DAY
    assert not is_test_after.any(), "n_test != 0 (слоты после MAX_PANEL_DAY)"

    # ---- база EV (gbdt70, канон-маска x shortable) ---------------------------
    G = np.load(GBDT70_NPZ)["G"]
    Gm = g3.mask_score_events(G, eslots)
    Gu = g3.restrict_columns(Gm, secids, shortable)
    base_score = np.abs(Gu)
    base_sides = np.where(np.isfinite(Gu), np.sign(Gu), 0).astype(np.int64)
    base_res = evaluate_variant(panel_masked, base_score, base_sides, slot_day,
                                train_mask, "gbdt70|shortable (база)")
    ev_base_bp = float(base_res["ev_bp_per_trade"])
    print("EV_base(bp):", ev_base_bp, " n_bets:", base_res["n_bets"])

    # ---- r_stock (общая для всех ассетов) ------------------------------------
    r_stock = own_hourly_returns_masked(panel_masked)

    # ---- фьючерсные серии ------------------------------------------------------
    fc = pd.read_parquet(FRONT_CAL)
    cache: dict = {}
    loader = build_loader(CANDLES_V2, SANCTUARY_CUT_UTC, cache)
    cut_utc = SANCTUARY_CUT_UTC

    asset_data: dict = {}
    for variant, asset in ASSETS:
        if asset == "CNY":
            front = cny_series(cut_utc)
            coverage_note = "CNYRUBF v1 2022-04-26+ (single series, no roll)"
        else:
            sdd = front_secid_days(fc, asset, MAX_PANEL_DAY)
            front = build_front_series(sdd, loader, cut_utc)
            coverage_note = f"front {asset} из front_calendar (n_secid {len(sdd)})"
        cp, cs = close_prev_for_hidx(front, hidx_np)
        ret = asset_ret_series(cp, cs)
        # PIT-аудит: последний использованный бар строго до hidx_max
        max_bar = pd.Timestamp(front["begin_msk"].max()) if len(front) else None
        assert len(front) == 0 or max_bar < pd.Timestamp("2025-04-23 23:00"), \
            f"{asset}: бар begin {max_bar} >= hidx_max (заповедник)"
        asset_data[asset] = {
            "variant": variant, "front": front, "ret": ret,
            "coverage_note": coverage_note,
            "coverage": coverage_report(ret, slot_day),
            "n_bars_front": int(len(front)),
            "max_bar_msk": str(max_bar) if max_bar is not None else None,
            "n_roll_nan": int(np.count_nonzero(~np.isfinite(ret))),
        }
        print(f"{variant} {asset}: n_bars {len(front)} ret_finite "
              f"{np.count_nonzero(np.isfinite(ret))}/{len(ret)}")

    # ---- вариаNT-сигналы -------------------------------------------------------
    variant_results = {}
    for variant, asset in ASSETS:
        ad = asset_data[asset]
        ret = ad["ret"]
        beta = expanding_beta(r_stock, ret, MIN_BETA_OBS)
        raw = make_signal(beta, ret)
        z, mu, sd = zscore_train(raw, train_mask)
        sides_mask = np.isfinite(np.asarray(panel.close, dtype=np.float64))
        z_m = g3.mask_score_events(z, eslots)
        z_u = g3.restrict_columns(z_m, secids, shortable)
        score, sides = signal_to_score_sides(z_u, z_u, sides_mask)
        ev_res = evaluate_variant(panel_masked, score, sides, slot_day, train_mask,
                                  variant)
        ev_res["beta_mu_sd"] = {"mu": round(float(mu), 6), "sd": round(float(sd), 6)}
        ev_res["coverage"] = ad["coverage"]
        ev_res["verdict"] = verdict(ev_res, ev_base_bp)
        variant_results[variant] = ev_res
        print(variant, "EV", ev_res["ev_bp_per_trade"], "n_bets", ev_res["n_bets"],
              "years", f"{ev_res['n_years_pos']}/{ev_res['n_years']}",
              "fdr_p", ev_res["fdr_p"]["p_value"],
              "PASS" if ev_res["verdict"]["pass"] else "FAIL")

    # ---- FDR BH по семейству M3 (3 варианта) ----------------------------------
    pvals = [variant_results[variant]["fdr_p"]["p_value"] for variant, _ in ASSETS]
    qvals = bh_qvalues(pvals)
    sig_at_alpha = qvals <= FDR_ALPHA
    q_bh_min = float(np.min(qvals))
    for (variant, _), qv, sig in zip(ASSETS, qvals, sig_at_alpha):
        variant_results[variant]["fdr_q_bh"] = round(float(qv), 4)
        variant_results[variant]["fdr_sig_at_010"] = bool(sig)
        variant_results[variant]["verdict"]["fdr_bar_le_010"] = bool(sig)
        variant_results[variant]["verdict"]["pass"] = bool(
            variant_results[variant]["verdict"]["ev_bar"] and
            variant_results[variant]["verdict"]["years_bar_5of7"] and bool(sig))
    family_pass = all(variant_results[variant]["verdict"]["pass"] for variant, _ in ASSETS)

    # ---- отчёт -----------------------------------------------------------------
    audit = {
        "n_test_in_aggregates": 0,
        "panel_max_date": str(panel_max_date),
        "whitelist_sha256": whitelist_sha,
        "mask_events": len(eslots),
        "mask_slots_nulled": int(n_slots_nulled),
        "script_git_sha": git_rev(),
        "script_sha256": sha256_of(Path(__file__).resolve()),
        "metric": {"k": K, "H": H, "cost_bp_rt": COST_BP_RT,
                   "min_beta_obs": MIN_BETA_OBS},
        "train_end": str(TRAIN_END.date()),
        "sanctuary_cut_utc": str(SANCTUARY_CUT_UTC),
        "universe": {"shortable": len(shortable), "long_only": universe["long_only"]},
    }
    def _asset_summary(ad: dict) -> dict:
        """Сериализуемая сводка по ассету (без DataFrame 'front' и ndarray 'ret')."""
        return {kk: v for kk, v in ad.items() if kk not in ("front", "ret")}

    out = dict(
        kind="G4 alpha-screen M3 lead-lag futures (PLAN-20261229-goal3)",
        ticket=TICKET, family="M3 (BR/CNY/RTS)", n_variants=3,
        train_end=str(TRAIN_END.date()), max_panel_day=str(MAX_PANEL_DAY.date()),
        ev_base_bp=round(ev_base_bp, 4),
        base={kk: base_res[kk] for kk in ("n_bets", "ev_bp_per_trade", "hit",
                                          "precision_k", "per_year",
                                          "n_years_pos", "n_years")},
        fdr={"p_values": [round(float(p), 4) for p in pvals],
             "q_bh_per_variant": [round(float(q), 4) for q in qvals],
             "sig_at_010": [bool(s) for s in sig_at_alpha],
             "q_bh_min": round(q_bh_min, 4), "alpha": FDR_ALPHA},
        assets={kk: _asset_summary(vv) for kk, vv in asset_data.items()},
        variants=variant_results,
        family_pass=bool(family_pass),
        audit=audit, elapsed_s=round(time.time() - t0, 1))
    payload = json.dumps({k: v for k, v in out.items()
                          if k not in ("generated_utc", "elapsed_s")},
                         sort_keys=True, ensure_ascii=False).encode("utf-8")
    out["payload_sha256"] = hashlib.sha256(payload).hexdigest()

    outp = ROOT / (out_prefix + ".json")
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    # ---- md --------------------------------------------------------------------
    md = [
        "# G4 — M3 лид-лаг нефти/CNY/RTS из 1m-фьючерсов (PLAN-20261229-goal3)",
        f"ticket `{TICKET}` · payload `{out['payload_sha256']}` · n_test=0 · "
        f"CPU {out['elapsed_s']} s · k={K}/H={H}/cost {COST_BP_RT} бп RT · "
        f"min_beta_obs {MIN_BETA_OBS}",
        "",
        "## База (gbdt70|shortable, канон-маска G3)",
        f"- EV_base = **{ev_base_bp} бп** (n_bets {base_res['n_bets']}, "
        f"hit {base_res['hit']}, precision_k {base_res['precision_k']})",
        f"- по годам: `{json.dumps(base_res['per_year'], ensure_ascii=False)}`",
        "",
        "## Варианты (семейство M3, 3)",
        "| вариант | ассет | n_bets | EV бп | ΔEV_rel% vs EV_base | hit | "
        "precision_k | годы≥5/7 | p | q_BH | FDR≤0.10 | PASS/FAIL |",
        "|---|---|---:|---:|---:|---:|---:|:---:|---:|---:|:---:|:---:|"]
    for variant, asset in ASSETS:
        v = variant_results[variant]
        drel = (v["ev_bp_per_trade"] - ev_base_bp) / max(abs(ev_base_bp), 1e-12) * 100 \
            if v["ev_bp_per_trade"] is not None else None
        md.append(
            f"| {variant} | {asset} | {v['n_bets']} | "
            f"{_fmt(v['ev_bp_per_trade'])} | "
            f"{_fmt(drel, 0)} | "
            f"{v['hit']} | {v['precision_k']} | "
            f"{v['n_years_pos']}/{v['n_years']} | {v['fdr_p']['p_value']} | "
            f"{v['fdr_q_bh']} | {'yes' if v['verdict']['fdr_bar_le_010'] else 'no'} | "
            f"{'**PASS**' if v['verdict']['pass'] else 'FAIL'} |")
    md += [
        "",
        "## Планка (пре-рег T-20261229-116)",
        "PASS ⇔ [EV ≥ max(EV_base·1.15, 30 бп) **или** EV ≥ 60 бп] ∧ годы ≥5/7 ∧ "
        "FDR BH(семейство 3) ≤ 0.10.",
        "",
        "## Покрытие ассетов (слоты панели с валидным asset_ret по годам)",
        "| ассет | источника | баров | конечных слотов | по годам |",
        "|---|---|---:|---:|---|"]
    for variant, asset in ASSETS:
        ad = asset_data[asset]
        yr = {str(k): v for k, v in ad["coverage"]["by_year_slots_finite"].items()}
        md.append(
            f"| {asset} | {ad['coverage_note']} | {ad['n_bars_front']} | "
            f"{ad['coverage']['finite_slots']}/{ad['coverage']['total_slots']} | "
            f"{json.dumps(yr, ensure_ascii=False)} |")
    md += [
        "",
        "## Аудит",
        f"- `{json.dumps(audit, ensure_ascii=False)}`",
        "",
        f"**family_pass: {family_pass}**",
        ""]
    (ROOT / (out_prefix + ".md")).write_text("\n".join(md) + "\n", encoding="utf-8")
    print("payload_sha256", out["payload_sha256"])
    return 0


def _fmt(v, nd: int = 3):
    return "—" if v is None else f"{float(v):.{nd}f}"


def main() -> int:
    ap = argparse.ArgumentParser(
        description="G4 M3 lead-lag futures alpha-screen (PLAN-20261229-goal3)")
    ap.add_argument("--out", default="reports/g4-m3-20261229")
    args = ap.parse_args()
    return run(args.out)


if __name__ == "__main__":
    raise SystemExit(main())
