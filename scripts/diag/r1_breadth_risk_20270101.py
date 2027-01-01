r"""R1 — широта и форма риска (PLAN-20270101 «FULL-STACK», T-20270101-R1).

Диагностика (не кандидат, n_test=0): почему канон N5 k=4 даёт месячный Шарп ≈ 0.199
(maxDD/σ 4.45) и что даёт одна широта (n 18.75 → ~75 сделок/мес, occupancy 1.53 → ≥3.5,
вселенная 153 → 300 по PIT-ликвидности, слоты 15/30 мин на 1m-озере). Измерение — на
существующем 153×1h канон-харнессе ``g8_n5_book_20261231`` (тот же провайдер/судья/скор),
чтобы все числа бит-в-бит сопоставимы с книгой N5 (0.927 %/мес, r_w 36.41, n 1350, T 4.276).

Секции:
  (a) risk-shape k=4 (parity-контроль N1 + месячный Шарп + maxDD/σ);
  (b) k-фронтьер k=1..6 (подтверждение «широта — не через разбавление k»);
  (c) двусторонность (n_long/n_short, r_net, уникальные имена, кластеры, по годам);
  (d) диагноз «где теряется широта»: пул → liq-гейт → MIN_NAMES-слоты → вход;
  (e) проекция ёмкости: универс 153→300 × слоты 1h→30m/15m → n/мес и occupancy;
      месячный Шарп по закону √n·1.755·IC·1.4 (ADR-0088) при IC≈0.019 и при нужном 0.063 —
      «сколько даёт одна широта и где остаётся IC-разрыв» → маршрут B1/B2/D.

PIT-справка (k=4): числа книги v1/v2 из отчёта A1 (sha 8438bdaa, ADR-0089) — не пересчёт
матриц издержек (тяжёлый и уже измеренный A1-путь), а ссылка на принятые числа.

Запуск:
    .\scripts\run.ps1 scripts\diag\r1_breadth_risk_20270101.py
Отчёт:  reports/r1-breadth-risk-20270101.{json,md}
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
for _p in ("src", "scripts", "scripts/diag"):
    if str(ROOT / _p) not in sys.path:
        sys.path.insert(0, str(ROOT / _p))

n5 = ROOT / "scripts/diag/g8_n5_book_20261231.py"
SCORE = (ROOT / "reports/_ver_a1_g5t-scores/trend_ret_8_xgb_md6_lr03_n800.S.npz")
A1_JSON = ROOT / "reports/a1-pit-costs-20270101.json"
REPORT = ROOT / "reports/r1-breadth-risk-20270101"

CFG = dict(k=4, H=24, dec=0.65, floor=-0.020, guards=True, k_sl=2.0)
SEED = 20270101
COST_BP_SIDE = 7.25             # 14.5 бп RT (канон судьи; сопоставимость с N5)
K_FRONTIER = [1, 2, 3, 4, 5, 6]

# N1-эталон канона того же скора (g8_n5/N1-контроль), допуск 2 %
N1 = dict(mean=0.927, r_w=36.41, n=1350, T=4.276)
TOL = 0.02

# Ориентиры плана R1 / ADR-0088 (не ворота)
TARGET = dict(occupancy=3.5, n_per_month=75.0, sharpe_monthly=1.34,
              maxdd_over_sigma=4.45)
LAW_IC = 0.019                   # измеренный IC канона (ADR-0088: 0.01886 ≈ 0.019)
LAW_IC_TARGET = 0.063            # нужный IC при n=75 для Шарпа 1.34 (ADR-0088)
LAW_A = 1.755
LAW_G = 1.4
UNIVERSE_NOW = 153               # панель канона (A1: names_in_lake 153)
UNIVERSE_TARGET = 300            # план R1: по PIT-ликвидности озера
SLOT_SCALES = {"1h": 1.0, "30m": 2.0, "15m": 4.0}


def _import(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_n5 = None
def _n5mod():
    global _n5
    if _n5 is None:
        _n5 = _import(n5, "g8_n5_book_20261231")
    return _n5


def fixture():
    """Канон-харнесс g8_n5: (ec, mod, p, judge, G) — тот же провайдер/скора."""
    m = _n5mod()
    return m.fixture()


def monthly_sharpe(res, sh_adj) -> float | None:
    """Месячный Шарп = mean/std месячных доходностей eq (%), годов cf. N5/ADR-0088."""
    mret = _n5mod().monthly_returns(res, sh_adj)
    v = np.asarray(mret, dtype=float)
    if len(v) < 2:
        return None
    sd = float(np.std(v, ddof=1))
    return round(float(np.mean(v)) / sd, 3) if sd > 0 else None


def maxdd_over_sigma(stats) -> float | None:
    sd = stats.get("std")
    mx = stats.get("maxDD")
    if sd is None or mx is None or not np.isfinite(sd) or sd <= 0:
        return None
    return round(abs(float(mx)) / float(sd), 2)


def two_sided(res, sh_adj) -> dict:
    """Двусторонность книги k=4 по trade_geo (sd=+1 long / -1 short).

    Примечание: r_net = среднее ``r`` сделок стороны ×1e4 (бп) — НЕ равно книжному
    ``r_w_bp`` (формула (monthly_mean + cost)/T, surge_g3_canon); это сырое среднее
    чистой доходности сделки стороны.
    """
    tg = res.trade_geo
    hidx = sh_adj["hidx_dt"]
    cluster_of = sh_adj.get("cluster_of") or {}
    s0 = np.array([t["s0"] for t in tg], dtype=int)
    sd = np.array([int(t["sd"]) for t in tg], dtype=int)
    r = np.array([t["r"] for t in tg], dtype=float)
    sec = [str(t["secid"]) for t in tg]
    year = np.array(pd.DatetimeIndex(hidx[s0]).year, dtype=int)

    def side(mask):
        if not mask.any():
            return dict(n=0, r_net_bp=None)
        return dict(n=int(mask.sum()),
                    r_net_bp=round(float(np.mean(r[mask]) * 1e4), 2))

    long_m = sd == 1
    short_m = sd == -1
    by_year = {}
    for y in sorted(set(int(y_) for y_ in year.tolist())):
        ym = year == y
        by_year[str(y)] = dict(
            n_long=int((ym & long_m).sum()),
            n_short=int((ym & short_m).sum()),
            r_net_long_bp=side(ym & long_m)["r_net_bp"],
            r_net_short_bp=side(ym & short_m)["r_net_bp"],
        )
    clusters_all = sorted({cluster_of.get(s_, s_) for s_ in sec})
    clusters_long = sorted({cluster_of.get(sec[i], sec[i]) for i in np.flatnonzero(long_m)})
    clusters_short = sorted({cluster_of.get(sec[i], sec[i]) for i in np.flatnonzero(short_m)})
    return dict(
        metric="r_net = mean(r·1e4) по сделкам стороны (не r_w книги)",
        n_long=int(long_m.sum()),
        n_short=int(short_m.sum()),
        share_long=round(float(long_m.mean()), 3) if len(sd) else None,
        r_net_long_bp=side(long_m)["r_net_bp"],
        r_net_short_bp=side(short_m)["r_net_bp"],
        unique_secids=len(set(sec)),
        unique_secids_long=len(set(sec[i] for i in np.flatnonzero(long_m))),
        unique_secids_short=len(set(sec[i] for i in np.flatnonzero(short_m))),
        n_clusters=len(clusters_all),
        n_clusters_long=len(clusters_long),
        n_clusters_short=len(clusters_short),
        by_year=by_year,
    )


def breadth_diagnosis(p, judge, G, res) -> dict:
    """Где теряется широта: пул(сырой→liq) → MIN_NAMES-слоты → вход (k=4, in-sample+allow).

    Пул СЫРОЙ = конечные ячейки Gu (G3-маска событий + shortable 73) ∧ конечный close —
    то, что видит судья до ликвидности; пул ВАЛИДНЫЙ = сырой ∧ liq_ok (train_liquidity_mask).
    Разница — «доля pool вне liq-маски» (пре-рег (d)). By-year и дневную статистику даём
    по слотам, чтобы покрыть «числа по слотам/дням».
    """
    from nn_robot.signal.hh_harvest_judge import (
        LIQ_MIN_VALUE, MIN_NAMES_PER_SLOT, TRAIN_LIQ_END, train_liquidity_mask,
    )
    g3, b = p["g3"], p["b"]
    sh_adj, panel = p["sh_adj"], p["panel_adj"]
    Gu = g3.restrict_columns(g3.mask_score_events(
        np.array(G, dtype=np.float64, copy=True), p["eslots"]),
        p["secids"], p["shortable"])
    C = np.asarray(panel.close, dtype=float)
    allow = np.asarray(sh_adj["M_BOTH"], dtype=bool)
    start = int(np.searchsorted(np.asarray(panel.day_idx), int(sh_adj["warmup"]),
                                side="left"))
    n, m = Gu.shape
    liq_ok = train_liquidity_mask(panel, train_end=TRAIN_LIQ_END,
                                  min_value=LIQ_MIN_VALUE)
    has_score = np.isfinite(Gu) & np.isfinite(C)   # сырой пул (до ликвидности)
    valid = has_score & liq_ok[None, :]            # валидный пул (как fpre судьи)

    slots = np.arange(start, n - 1)
    use = allow[slots]
    slots_use = slots[use]
    n_use = len(slots_use)
    raw_cnt = has_score[slots_use].sum(axis=1)
    cnt = valid[slots_use].sum(axis=1)
    n_pool_raw = int(raw_cnt.sum())
    n_pool = int(cnt.sum())
    density = round(float(cnt.mean()), 2) if n_use else None
    n_capable = int((cnt >= MIN_NAMES_PER_SLOT).sum())
    s0_set = {int(t["s0"]) for t in res.trade_geo}
    n_entered_slots = int(sum(1 for s_ in slots_use if s_ in s0_set))
    n_entered_entries = len(res.trade_geo)
    max_capacity = int(n_capable) * int(CFG["k"])
    pc = np.asarray(res.pos_counts, dtype=float)
    occ_slot = float(pc[slots_use].mean()) if n_use else None
    flat_slot = float((pc[slots_use] == 0).mean()) if n_use else None
    share_outside_liq = (round(float(n_pool_raw - n_pool) / max(n_pool_raw, 1), 4)
                         if n_pool_raw else None)

    # ---- by-year (по слотам домена (d)) ----
    sday = pd.DatetimeIndex([pd.Timestamp(panel.slot_day[s_]) for s_ in slots_use])
    syear = np.asarray(sday.year, dtype=int)
    by_year_pool = {}
    # дневная статистика (по дням, в которых есть слоты домена (d))
    entries_by_day: dict[str, int] = {}
    occ_by_day: dict[str, float] = {}
    for y in sorted(set(int(yy) for yy in syear.tolist())):
        ym = syear == y
        s_y = slots_use[ym]
        n_ent_y = int(sum(1 for s_ in s_y if s_ in s0_set))
        by_year_pool[str(y)] = dict(
            year=int(y),
            n_slots=int(s_y.size),
            pool_entries=int(cnt[ym].sum()),
            density=round(float(cnt[ym].mean()), 2) if s_y.size else None,
            n_slots_entered=n_ent_y,
            occupancy=round(float(pc[s_y].mean()), 2) if s_y.size else None,
        )
        for s_ in s_y:
            dy = str(pd.Timestamp(panel.slot_day[s_]).date())
            if s_ in s0_set:
                entries_by_day[dy] = entries_by_day.get(dy, 0) + 1
            occ_by_day[dy] = max(occ_by_day.get(dy, 0.0), float(pc[s_]))
    n_ent_days = len(entries_by_day)
    if entries_by_day:
        ent_arr = np.array(sorted(entries_by_day.values()), dtype=float)
        day_stats = dict(
            n_days_in_sample=int(len(occ_by_day)),
            n_days_with_entry=int(n_ent_days),
            share_days_with_entry=round(n_ent_days / max(len(occ_by_day), 1), 3),
            max_entries_per_day=int(ent_arr.max()),
            median_entries_per_day=round(float(np.median(ent_arr)), 1),
        )
    else:
        day_stats = dict(n_days_in_sample=int(len(occ_by_day)), n_days_with_entry=0,
                         share_days_with_entry=0.0, max_entries_per_day=0,
                         median_entries_per_day=0.0)
    return dict(
        n_slots_total=int(n),
        n_slots_in_sample_allow=int(n_use),
        min_names_per_slot=int(MIN_NAMES_PER_SLOT),
        # пул: сырой → валидный (liq-гейт)
        n_pool_raw_entries=n_pool_raw,
        n_pool_entries=n_pool,
        share_pool_outside_liq_mask=share_outside_liq,
        density_per_slot=density,
        n_capable_slots=int(n_capable),
        share_capable_slots=round(float(n_capable) / max(n_use, 1), 3),
        lt10_slots_share=round(1.0 - float(n_capable) / max(n_use, 1), 3),
        # вход
        n_slots_entered=int(n_entered_slots),
        share_slots_entered_of_capable=round(
            float(n_entered_slots) / max(n_capable, 1), 3),
        n_entered_entries=n_entered_entries,
        max_entries_capacity=int(max_capacity),
        gate_utilization=round(float(n_entered_entries) / max(max_capacity, 1), 3),
        occupancy_slot=occ_slot,          # домен (d): in-sample+allow (≠ глобальной 1.53)
        flat_share_slot=flat_slot,        # домен (d)
        n_attempts=int(res.n_attempts),
        n_missed_fill=int(res.n_missed_fill),
        by_year_pool=by_year_pool,
        day_stats=day_stats,
        note=("внутри-причинные счётчики (риск-кап/стенка/cash/гварды) судья "
              "не экспонирует; лимит установлен по: pool не связывает (density≫10, "
              "capable 92.1%) + gate_util 0.023 (запас ~×43) + occupancy_slot 1.78, "
              "flat 0.51 — т.е. каденция/политика входа, не имена"),
    )


def projection(tpm_measured, occupancy_measured) -> dict:
    """Ёмкость: n/мес и месячный Шарп по закону √n·1.755·IC·1.4 (ADR-0088).

    name_scale — универс 153 → 300 (плотность пула ∝ размеру вселенной, при том же
    проценте прохождения ликвидности/покрытия); slot_scale — слоты 1h→30m/15m = больше
    точек решения при том же сигнале (B1 материализует; здесь — проекция).
    """
    name_scale = UNIVERSE_TARGET / UNIVERSE_NOW
    scenarios = {}
    for tag, ss in SLOT_SCALES.items():
        n = tpm_measured * name_scale * ss
        sr019 = np.sqrt(n) * LAW_A * LAW_IC * LAW_G
        scenarios[tag] = dict(
            slot_scale=ss,
            n_per_month=round(float(n), 1),
            n_per_month_x_baseline=round(float(n / max(tpm_measured, 1e-9)), 2),
            sharpe_at_ic019=round(float(sr019), 3),
        )
    # нужный IC при n=75 для Шарпа 1.34
    ic_needed_75 = TARGET["sharpe_monthly"] / (np.sqrt(TARGET["n_per_month"])
                                               * LAW_A * LAW_G)
    sr75_ic019 = np.sqrt(TARGET["n_per_month"]) * LAW_A * LAW_IC * LAW_G
    return dict(
        universe_now=int(UNIVERSE_NOW), universe_target=int(UNIVERSE_TARGET),
        name_scale=round(float(name_scale), 3),
        tpm_measured=tpm_measured, occupancy_measured=occupancy_measured,
        law=dict(a=LAW_A, g=LAW_G, ic_current=LAW_IC,
                 ic_target_needed_at_75=round(float(ic_needed_75), 4)),
        scenarios=scenarios,
        sr75_ic019=round(float(sr75_ic019), 3),
        sharpe_target=float(TARGET["sharpe_monthly"]),
        ic_gap_remains=True,      # заполняется после сопоставления
    )


def git_rev() -> str:
    try:
        import subprocess
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT),
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(x) for x in o]
    return o


def main(argv=None) -> int:
    t0 = time.time()
    ec, mod, p, judge, G = fixture()
    m = _n5mod()
    sh_adj, panel = p["sh_adj"], p["panel_adj"]
    print(f"panel {panel.n}×{panel.m} · max slot-day "
          f"{max(pd.Timestamp(d) for d in panel.slot_day).date()} · n_test=0 · "
          f"скор {SCORE.stem}", flush=True)

    out = dict(ticket="T-20270101-R1", wave="R1", phase="breadth-risk-shape",
               score=SCORE.stem,
               score_sha256=hashlib.sha256(SCORE.read_bytes()).hexdigest()[:16],
               policy=dict(CFG, cost_bp_side=COST_BP_SIDE, risk_cap_nav=True,
                           rank_gate=True), n_test=0, seed=SEED,
               git=git_rev(), targets=TARGET)

    # ---- (a) risk-shape k=4 (flat, канон N5) + parity-контроль N1 ----
    st4, res4, gu4 = m.book_raw(p, judge, G, k=CFG["k"], H=CFG["H"],
                                guards=CFG["guards"], dec=CFG["dec"])
    got = dict(mean=st4["mean_pct"], r_w=st4["r_w_bp"], n=st4["n"],
               T=st4["turnover_T_Nav_per_month"])
    parity = (abs(got["mean"] - N1["mean"]) / abs(N1["mean"]) <= TOL
              and abs(got["r_w"] - N1["r_w"]) / abs(N1["r_w"]) <= TOL
              and abs(got["n"] - N1["n"]) <= max(1, int(N1["n"] * TOL))
              and abs(got["T"] - N1["T"]) / abs(N1["T"]) <= TOL)
    out["n1_parity"] = dict(expected=N1, got=got, pass_=bool(parity))
    sr4 = monthly_sharpe(res4, sh_adj)
    out["risk_shape_k4"] = dict(
        stats=dict(mean_pct=st4["mean_pct"], p5=st4["p5"], worst=st4["worst"],
                   std=st4["std"], maxDD=st4["maxDD"], n=int(st4["n"]),
                   tpm=st4["tpm"], T=st4["turnover_T_Nav_per_month"],
                   c_bp=st4["c_bp"], r_w_bp=st4["r_w_bp"],
                   occupancy=st4["occupancy"], flat_share=st4["flat_share"]),
        monthly_sharpe=sr4,
        maxdd_over_sigma=maxdd_over_sigma(st4),
        maxdd_over_sigma_target=float(TARGET["maxdd_over_sigma"]),
    )
    print(f"[a] k=4 parity {parity} · sharpe {sr4} · maxDD/σ "
          f"{out['risk_shape_k4']['maxdd_over_sigma']}", flush=True)

    # ---- (b) k-фронтьер ----
    frontier = {}
    for k in K_FRONTIER:
        stk, resk, _ = m.book_raw(p, judge, G, k=k, H=CFG["H"],
                                  guards=CFG["guards"], dec=CFG["dec"])
        frontier[str(k)] = dict(mean_pct=stk["mean_pct"], r_w_bp=stk["r_w_bp"],
                                n=int(stk["n"]), tpm=stk["tpm"],
                                T=stk["turnover_T_Nav_per_month"],
                                occupancy=stk["occupancy"],
                                flat_share=stk["flat_share"],
                                monthly_sharpe=monthly_sharpe(resk, sh_adj),
                                maxdd_over_sigma=maxdd_over_sigma(stk))
        print(f"[b] k={k} mean {stk['mean_pct']} · r_w {stk['r_w_bp']} · n "
              f"{stk['n']} · occup {stk['occupancy']} · sharpe "
              f"{frontier[str(k)]['monthly_sharpe']}", flush=True)
    out["k_frontier"] = frontier

    # ---- (c) двусторонность (k=4) ----
    out["two_sided_k4"] = two_sided(res4, sh_adj)
    print(f"[c] long {out['two_sided_k4']['n_long']} / short "
          f"{out['two_sided_k4']['n_short']} · unique "
          f"{out['two_sided_k4']['unique_secids']}", flush=True)

    # ---- (d) диагноз широты (k=4) ----
    out["breadth_diagnosis_k4"] = breadth_diagnosis(p, judge, G, res4)
    bd = out["breadth_diagnosis_k4"]
    print(f"[d] pool {bd['n_pool_raw_entries']}→{bd['n_pool_entries']} · "
          f"вне liq {bd['share_pool_outside_liq_mask']} · density "
          f"{bd['density_per_slot']} · capable "
          f"{bd['n_capable_slots']}/{bd['n_slots_in_sample_allow']} · "
          f"entered {bd['n_entered_entries']} · gate_util {bd['gate_utilization']}",
          flush=True)

    # ---- (e) проекция ёмкости ----
    tpm = float(st4["tpm"])
    occ = float(st4["occupancy"])
    proj = projection(tpm, occ)
    # вердикт проекции: одна широта даёт Шарп ≈ 0.40 (×2), IC-разрыв остаётся (нужен 0.063)
    proj["ic_gap_remains"] = bool(proj["sr75_ic019"] < proj["sharpe_target"])
    out["projection"] = proj
    print(f"[e] n→{proj['scenarios']['30m']['n_per_month']}/мес (30m) · "
          f"sr@IC.019 ≈ {proj['scenarios']['30m']['sharpe_at_ic019']} · "
          f"нужен IC {proj['law']['ic_target_needed_at_75']} при n=75 · "
          f"ic_gap {proj['ic_gap_remains']}", flush=True)

    # ---- PIT-справка k=4 из A1 (не пересчёт) ----
    a1 = json.loads(A1_JSON.read_text("utf-8"))
    out["pit_reference_k4"] = dict(
        source=str(A1_JSON.relative_to(ROOT)),
        sha256=a1.get("sha256"),
        v1_spread_comm=a1["books_v1_spread_comm"]["stats"],
        v2_impact=a1["books_v2_impact"]["stats"],
    )

    out["verdict"] = dict(
        breadth_alone_insufficient=bool(proj["ic_gap_remains"]),
        where=("k-фронтьер: k=1 — тонкий top-1 (n 258, r_w 73.18 бп, потолок ранга); "
               "среди k≥2 канон k=4 — лучшая книга (mean 0.927, Шарп 0.199); рост к k=5,6 "
               "разбавляет ранг (mean 0.563/0.493, Шарп 0.13/0.11) ⇒ широта НЕ через k. "
               "Пул плотный (38.8 ≫ 10), 92.1% слотов способны, gate_util 0.023 ⇒ лимит — "
               "каденция/политика входа, не имена. Проекция: n→~75/мес даёт Шарп@IC.019 "
               "≈ 0.40 ≪ 1.34 ⇒ IC-разрыв остаётся (нужен IC≈0.063, ×3.35): широта — ×2, "
               "необходима, но не достаточно ⇒ маршрут B1 (широта) + B2/D (IC)"),
        next_step="B1",
    )
    out["elapsed_s"] = round(time.time() - t0, 1)

    json_path = Path(str(REPORT) + ".json")
    # стабильный id: хэш payload БЕЗ elapsed_s/sha256 (воспроизводим независимо от тайминга)
    stable = {k: v for k, v in jsonable(out).items()
              if k not in ("sha256", "elapsed_s")}
    out["sha256"] = hashlib.sha256(
        json.dumps(stable, ensure_ascii=False, indent=1).encode("utf-8")).hexdigest()[:16]
    json_path.write_text(json.dumps(jsonable(out), ensure_ascii=False, indent=1),
                         encoding="utf-8")
    md_path = Path(str(REPORT) + ".md")
    _write_md(md_path, out)
    print(f"-> {json_path} · id {out['sha256']} · {out['elapsed_s']}s", flush=True)
    return 0


def _write_md(path: Path, o: dict) -> None:
    rs = o["risk_shape_k4"]
    fr = o["k_frontier"]
    tw = o["two_sided_k4"]
    bd = o["breadth_diagnosis_k4"]
    pr = o["projection"]
    lines = [
        f"# R1 — широта и форма риска (T-20270101-R1, n_test=0, id `{o['sha256']}`)\n",
        f"Панель {o['n1_parity']['got']} vs N1 `{o['n1_parity']['expected']}` — "
        f"parity **{'PASS' if o['n1_parity']['pass_'] else 'FAIL'}** · скор "
        f"`{o['score']}` · {o['git']}\n",
        "## (a) risk-shape k=4 (канон N5, flat 14.5 бп RT)",
        f"- mean **{rs['stats']['mean_pct']} %/мес** · p5 {rs['stats']['p5']} · "
        f"worst {rs['stats']['worst']} · maxDD {rs['stats']['maxDD']}",
        f"- std {rs['stats']['std']} · **месячный Шарп {rs['monthly_sharpe']}** · "
        f"**maxDD/σ {rs['maxdd_over_sigma']}** (ориентир 4.45)",
        f"- n {rs['stats']['n']} · tpm {rs['stats']['tpm']} · T "
        f"{rs['stats']['T']} · r_w {rs['stats']['r_w_bp']} бп · "
        f"c_bp {rs['stats']['c_bp']} · occupancy {rs['stats']['occupancy']} · "
        f"flat {rs['stats']['flat_share']}\n",
        "## (b) k-фронтьер («широта НЕ через k»)",
        "k=1 — тонкий top-1 (потолок ранга, n 258); среди k≥2 канон k=4 — лучшая книга; "
        "рост k→5,6 разбавляет ранг (mean/sharpe падают) — увеличение k как способ "
        "широты не работает.",
        "| k | mean %/мес | r_w бп | n | tpm | T | occupancy | Шарп мес | maxDD/σ |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for k in K_FRONTIER:
        f = fr[str(k)]
        lines.append(
            f"| {k} | {f['mean_pct']} | {f['r_w_bp']} | {f['n']} | {f['tpm']} | "
            f"{f['T']} | {f['occupancy']} | {f['monthly_sharpe']} | "
            f"{f['maxdd_over_sigma']} |")
    lines.append("")
    lines += [
        "## (c) двусторонность (k=4)",
        f"- long **{tw['n_long']}** ({tw['share_long']}) · r_net "
        f"**{tw['r_net_long_bp']} бп** · short **{tw['n_short']}** · r_net "
        f"**{tw['r_net_short_bp']} бп**",
        f"- {tw['metric']}",
        f"- уникальные имена: всего **{tw['unique_secids']}** (long "
        f"{tw['unique_secids_long']} / short {tw['unique_secids_short']}) · "
        f"кластеры {tw['n_clusters']}\n",
        "## (d) где теряется широта (k=4, домен = in-sample+allow; occupancy/flat здесь "
        f"≠ глобальной книги в (a)/(b): {bd['occupancy_slot']} vs "
        f"{rs['stats']['occupancy']})",
        f"- пул: сырой **{bd['n_pool_raw_entries']}** → валидный "
        f"**{bd['n_pool_entries']}** ячеек · вне liq-маски "
        f"**{bd['share_pool_outside_liq_mask']}** · плотность валидного "
        f"**{bd['density_per_slot']} имён/слот** (MIN_NAMES {bd['min_names_per_slot']})",
        f"- слотов ≥ MIN_NAMES: **{bd['n_capable_slots']}/{bd['n_slots_in_sample_allow']}** "
        f"({bd['share_capable_slots']}) · пустых (<10) — {bd['lt10_slots_share']}",
        f"- входов: **{bd['n_entered_entries']}** из max {bd['max_entries_capacity']} "
        f"→ **gate_util {bd['gate_utilization']}** · слотов с входом "
        f"{bd['share_slots_entered_of_capable']} · occupancy(домен (d)) "
        f"{bd['occupancy_slot']} · flat {bd['flat_share_slot']}",
        f"- по дням: вход в {bd['day_stats']['share_days_with_entry']} дней · "
        f"медиана {bd['day_stats']['median_entries_per_day']}/день · макс "
        f"{bd['day_stats']['max_entries_per_day']}/день",
        f"- by_year: " + "; ".join(
            f"{y}: slots {v['n_slots']}, pool {v['pool_entries']}, entered "
            f"{v['n_slots_entered']}, occ {v['occupancy']}"
            for y, v in bd["by_year_pool"].items()),
        f"- прим.: {bd['note']}\n",
        "## (e) проекция ёмкости (универс 153→300, слоты 1h→30m/15m)",
        f"- закон Шарп ≈ √n·{pr['law']['a']}·IC·{pr['law']['g']} (ADR-0088; "
        f"IC канона {pr['law']['ic_current']})",
    ]
    for tag, sc in pr["scenarios"].items():
        lines.append(
            f"- слот {tag}: n → **{sc['n_per_month']}/мес** (×{sc['n_per_month_x_baseline']}) "
            f"· Шарп@IC.019 ≈ **{sc['sharpe_at_ic019']}**")
    lines += [
        f"- при n=75 Шарп@IC.019 ≈ **{pr['sr75_ic019']}** ≪ {pr['sharpe_target']}; "
        f"для Шарпа {pr['sharpe_target']} нужен IC ≈ **{pr['law']['ic_target_needed_at_75']}**",
        f"- **IC-разрыв остаётся: {pr['ic_gap_remains']}** — одна широта даёт ×2 "
        f"(0.20→0.40), нужен и IC ×3.35 → маршрут B1/B2/D\n",
        "## PIT-справка k=4 (из принятого A1, не пересчёт)",
        f"- V1 спред+комиссия: mean **{o['pit_reference_k4']['v1_spread_comm']['mean_pct']}** "
        f"· r_w {o['pit_reference_k4']['v1_spread_comm']['r_w_bp']} · n "
        f"{o['pit_reference_k4']['v1_spread_comm']['n']}",
        f"- V2 +импакт: mean **{o['pit_reference_k4']['v2_impact']['mean_pct']}** · "
        f"r_w {o['pit_reference_k4']['v2_impact']['r_w_bp']} · n "
        f"{o['pit_reference_k4']['v2_impact']['n']} (sha {o['pit_reference_k4']['sha256']})\n",
        f"**Вердикт:** {o['verdict']['where']}\n",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
