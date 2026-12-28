"""C1 — 5m-тайминг входа при часовом решении (T-20261228-110/C1, пре-рег AMEND-C1).

Вопрос: улучшает ли внутричасовой 5m-тайминг входа книгу frozen-судьи v5 против
frozen-входа T+7′/1m (ADR-0040) при ТОМ ЖЕ часовом решении (тот же скор G, тот же
конфиг политики)? Прямая проверка узкого места, закрывшего C0: конвертация
«ранг → исполнение» (fill, D@8≠книга, TP=4·sl ≈3 %).

Объект: один скор gbdt70 (сильнейший компонент C0, книга mean 1.948). test НЕ читается
(n_test=0, ADR-0044).

Варианты входа (все PIT; ключи (secid, day, hour) как build_entry_map):
  E7  — frozen T+7′/1m (delay 7): канонный ep батареи (parity-якорь).
  T10 — 5m-grid open: fill = open 1m-бара на первой 5m-границе после решение+7′(delay 10).
  C15 — 5m-confirm («5m-триггер»): окно [min+5, min+10); заполнение только если
        sign(G[s,c]) == sign(close−open)_окна (и окно валидно, d≠0); fill = open
        5m-границы min+10; иначе — абстенция (нет в ep → судья: n_missed_fill,
        без позиции и издержек).

Метод: reduced-пайплайн frozen-батареи (судья v5 не форкается — меняется только ep):
  b._shared() под gbdt70 → sh; cfg_dep FIXED из full-battery E7 (k, q из deployment);
  per variant: sh_v = dict(sh); sh_v["ep"] = ep_v; b._run_judge(...); книги + месяц-серии +
  a1.ci_bootstrap + month_block_placebo + PBO(CSCV 9 конфигов) + by_year.

Ворота C1 (pre-reg): best5m = max-mean(T10, C15) vs E7:
  1. mean_best5m > mean_E7
  2. Δ CI LB > 0 (парный месяц-блок B=2000 seed=20261228 q=0.05)
  3. PBO_best5m <= 0.2
  4. placebo_p_best5m <= 0.05 (месяц-блок n_perm=128)
  5. cost_drag_best5m <= min(0.27, cost_E7 + 0.02)
  6. n_trades_best5m >= 100
Parity-gate (гигиена): |mean_E7_reduced − mean_E7_battery| <= 0.01 и n_test=0.

Канон==RERUN: байт-в-байт payload (sha по исключённым полям elapsed/generated/payload).
CPU-джоб (RULES §6): frozen-батарея/судья — numpy-rollout (не обучаемая GPU-часть); сами
скоры обучены на GPU в EXP-005/009.

--smoke: пишет канон на 2019-срезе real-панели батареи + синтетический скор и три
«проводочных» ep (E7 / ×1.0005-искажение / детерминированное 50%-подмножество ключей):
проверяет ВАЙРИНГ (инъекция ep, reduced-метрики, канон==RERUN) без семантики 5m-карт.
Реальная семантика 5m-карт покрыта unit-тестами на синтетических свечах
(tests/test_surge_c1_timing_20261228.py) + интеграцией в реальном каноне.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys
import time

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[2]
for _p in ("src", "scripts", "scripts/diag"):
    sys.path.insert(0, str(ROOT / _p))

import surge_cand2_accept_20261228 as b                # noqa: E402  frozen-батарея T-104
import surge_a1_accept_20261227 as a1                  # noqa: E402  (ci/pbo/placebo helpers)
from nn_robot.signal import hh_harvest_judge as hhj    # noqa: E402  (build_entry_map)

# ---------------------------------------------------------------------------
# пре-рег константы (AMEND-C1)
# ---------------------------------------------------------------------------
SCORE = ROOT / "reports/surge-cand3-gbdt70.S.npz"
CANDLES_ROOT = ROOT / "data/raw/moex_shares/RUN-20261207-224128-ca68936/candles"
DEF_OUT = ROOT / "reports/surge-c1-5m-timing-20261228"
VAL_END_TS = b.VAL_END_TS                       # 2025-04-23 (test не читается)
Q_DEP = 0.85
GATE_PBO = 0.2
GATE_PLACEBO_P = 0.05
GATE_COST = 0.27
GATE_COST_DELTA = 0.02
GATE_TRADES = 100
PARITY_MAX_DMEAN = 0.01
B_BOOT = 2000
CI_SEED = 20261228
PLACEBO_N = 128
T10_DELAY = 10
C15_WIN_BACK = 5

_SHA_SKIP = ("elapsed_s", "generated_utc", "payload_sha256", "rerun")


def _sha_obj(obj):
    """Рекурсивно убирает недетерминированные поля (как C0/B1)."""
    if isinstance(obj, dict):
        return {k: _sha_obj(v) for k, v in obj.items() if k not in _SHA_SKIP}
    if isinstance(obj, list):
        return [_sha_obj(v) for v in obj]
    if isinstance(obj, tuple):
        return [_sha_obj(v) for v in obj]
    if isinstance(obj, (np.ndarray, np.generic)):
        return obj.tolist()
    return obj


def payload_sha(obj: dict) -> str:
    return hashlib.sha256(json.dumps(_sha_obj(obj), sort_keys=True,
                                     ensure_ascii=False,
                                     default=str).encode("utf-8")).hexdigest()


def _dord(d):
    """Порядковый номер дня (µs-конвенция, как hg_hourly_judge.build_hourly_entry_table)."""
    return int(np.datetime64(pd.Timestamp(d)).astype("int64") // 86_400_000_000)


# ---------------------------------------------------------------------------
# 5m-карты входа (T10 + C15) из raw-1m-свечей; зеркалит build_hourly_entry_table
# ---------------------------------------------------------------------------


def build_5m_tables(grid: pd.DataFrame, candles_root, val_end=VAL_END_TS) -> pd.DataFrame:
    """Для каждого слота сетки (secid, day, hour) — fill delay-10 (T10) и сигнал C15.

    Сетка = (secid, day, hour) канонной hourly-панели (как .tmp/hg_hourly_300.parquet).
    T10-fill: первый 1m-бар >= target (60·(h+1)+10; last-hour -> next-day 600+10),
    has = dist<=10 or overnight-roll — точная семантика build_hourly_entry_table(delay=10).
    C15-сигнал: окно [target−5, target) — 5m-граница после решение+7′; d = sign(close−open);
    d=0, если окно невалидно (нет баров на target−5 / target−1) или цены равны.

    Возвращает DataFrame rows: secid, day, hour, entry_open, entry_begin_min, has, c15_sig.
    PIT: day <= val_end (asserted), использует только бары <= target.
    """
    root = pathlib.Path(candles_root)
    trading_days = sorted({pd.Timestamp(d) for d in grid["day"].unique()})
    next_day = {d: (trading_days[i + 1] if i + 1 < len(trading_days) else None)
                for i, d in enumerate(trading_days)}
    rows: list[dict] = []
    for sid, grp0 in grid.groupby("secid", sort=True):
        grp = grp0.assign(day=pd.to_datetime(grp0["day"]))  # нормализуем день (str | Timestamp)
        f = root / sid / "1m.parquet"
        if not f.exists():
            continue
        d = pd.read_parquet(f, columns=["begin", "open", "close"])
        begin = pd.to_datetime(d["begin"], utc=True) + pd.Timedelta(hours=3)
        day = begin.dt.normalize().dt.tz_localize(None)
        d = d.assign(day=day, minute=begin.dt.hour * 60 + begin.dt.minute)
        d = d[d["day"] <= pd.Timestamp(val_end)]
        if len(d) == 0:
            continue
        dord = d["day"].to_numpy(dtype="datetime64[us]").astype("int64") // 86_400_000_000
        ts_min = dord * 1440 + d["minute"].to_numpy(dtype="int64")
        open_arr = d["open"].to_numpy(float)
        close_arr = d["close"].to_numpy(float)
        order = np.argsort(ts_min, kind="stable")
        ts_min, open_arr, close_arr = ts_min[order], open_arr[order], close_arr[order]
        n_ts = int(len(ts_min))
        sub = grp[["day", "hour"]]
        sub["day"] = pd.to_datetime(sub["day"])
        max_hour = grp.groupby("day")["hour"].max()
        for drow, hrow in zip(sub["day"], sub["hour"]):
            day = pd.Timestamp(drow)
            hour = int(hrow)
            is_last = bool(hour == int(max_hour.loc[day]))
            dd = _dord(day)
            if is_last:
                nd = next_day.get(day)
                if nd is None:
                    rows.append({"secid": sid, "day": day, "hour": hour,
                                 "entry_open": np.nan, "entry_begin_min": None,
                                 "has": False, "c15_sig": 0})
                    continue
                target_min = _dord(nd) * 1440 + 600 + T10_DELAY
                target_day_ord = _dord(nd)
            else:
                target_min = dd * 1440 + (hour + 1) * 60 + T10_DELAY
                target_day_ord = dd
            p = int(np.searchsorted(ts_min, target_min, side="left"))
            if p >= n_ts:
                rows.append({"secid": sid, "day": day, "hour": hour,
                             "entry_open": np.nan, "entry_begin_min": None,
                             "has": False, "c15_sig": 0})
                continue
            bar_day_ord = int(ts_min[p] // 1440)
            dist = int(ts_min[p] - target_min)
            same_day = bar_day_ord == target_day_ord
            has = bool(dist <= 10 or not same_day)
            # C15-окно [target−5, target): open@target−5, close@target−1 (5m-граница)
            sig = 0
            if has:
                wo = target_min - C15_WIN_BACK           # target−5
                wc = target_min - 1                      # target−1
                po = int(np.searchsorted(ts_min, wo, side="left"))
                pc = int(np.searchsorted(ts_min, wc, side="left"))
                if (po < n_ts and ts_min[po] == wo and pc < n_ts and ts_min[pc] == wc):
                    o0, c0 = open_arr[po], close_arr[pc]
                    if np.isfinite(o0) and np.isfinite(c0) and c0 != o0:
                        sig = 1 if c0 > o0 else -1
            rows.append({"secid": sid, "day": day, "hour": hour,
                         "entry_open": float(open_arr[p]),
                         "entry_begin_min": int(ts_min[p] % 1440),
                         "has": has, "c15_sig": sig})
    out = pd.DataFrame(rows)
    if len(out):
        out["day"] = pd.to_datetime(out["day"])
        out = out.sort_values(["secid", "day", "hour"]).reset_index(drop=True)
        if out["day"].max() > pd.Timestamp(val_end):
            raise AssertionError("5m entry table contains test-period days")
    return out


def t10_entry_map(t5: pd.DataFrame) -> dict:
    """ep для T10: имеет-строки delay—10 (build_entry_map)."""
    sub = t5.loc[t5["has"].to_numpy(dtype=bool)].copy()
    sub["delay_min"] = T10_DELAY
    return hhj.build_entry_map(sub, delay_min=T10_DELAY)


def c15_entry_map(sh: dict, G: np.ndarray, t5: pd.DataFrame) -> tuple[dict, dict]:
    """ep для C15 по факту знаков G (runtime): ключ включается, если окно валидно
    (c15_sig != 0) и sign(G[s,c]) == c15_sig. Возвращает (ep, stats)."""
    panel = sh["panel"]
    col_of = sh["col_of"]
    slot_of = {(pd.Timestamp(panel.slot_day[s]).date(), int(panel.slot_hour[s])): s
               for s in range(sh["n"])}
    n, m = sh["n"], sh["m"]
    price = np.full((n, m), np.nan, dtype=np.float64)
    sig = np.zeros((n, m), dtype=np.int8)
    n_mapped, n_skip = 0, 0
    has_rows = t5.loc[t5["has"].to_numpy(dtype=bool) & (t5["c15_sig"].to_numpy(dtype=int) != 0)]
    for r in has_rows.itertuples(index=False):
        s_ = slot_of.get((pd.Timestamp(r.day).date(), int(r.hour)))
        c = col_of.get(str(r.secid))
        if s_ is None or c is None:
            n_skip += 1
            continue
        price[s_, c] = float(r.entry_open)
        sig[s_, c] = int(r.c15_sig)
        n_mapped += 1
    fin = np.isfinite(G)
    keep = fin & (sig != 0) & (np.sign(G) == sig)
    rr, cc = np.nonzero(keep)
    ep = {}
    for i in range(len(rr)):
        s_, c = int(rr[i]), int(cc[i])
        ep[(str(panel.secids[c]), pd.Timestamp(panel.slot_day[s_]),
            int(panel.slot_hour[s_]))] = float(price[s_, c])
    stats = {"n_grid_rows": int(len(has_rows)), "n_mapped": n_mapped, "n_skip": n_skip,
             "n_ep": int(len(ep))}
    return ep, stats


# ---------------------------------------------------------------------------
# reduced-пайплайн (судья v5 frozen; меняется только ep) + PBO
# ---------------------------------------------------------------------------


def reduced_book(sh: dict, cfg: dict, Gdep: np.ndarray, ep, tag: str) -> dict:
    """Книга варианта: b._run_judge с инъекцией ep + месяц-серия + CI + месяц-блок placebo."""
    sh_v = dict(sh)
    sh_v["ep"] = ep
    res = b._run_judge(sh_v, cfg, Gdep, allow=sh["M_BOTH"], tag=tag)
    assert res.audit["n_test_in_aggregates"] == 0, f"n_test!=0 в {tag}"
    d0 = pd.Timestamp(np.asarray(sh["hidx_dt"]).min())
    mo = b.monthly_series(res.eq, sh["hidx_dt"], d0, b.VAL_END_TS)
    book = b.book_metrics(res, int(cfg["k"]))
    ci = a1.ci_bootstrap(mo, B=B_BOOT, seed=CI_SEED, q=0.05)
    mbp = b.month_block_placebo(mo, n_perm=PLACEBO_N)
    return {"book": book, "mo": mo, "ci": ci, "mbp": mbp,
            "n_trades": int(len(res.trade_geo)),
            "n_attempts": int(res.n_attempts), "n_missed": int(res.n_missed_fill)}


def variant_pbo(sh: dict, G: np.ndarray, thr_by_q: dict, ep, d0) -> float:
    """PBO (CSCV) варианта: 9 месяц-матриц конфигов под ep (зафиксировано по пре-регу)."""
    sh_v = dict(sh)
    sh_v["ep"] = ep
    configs = b.grid_configs_full()
    mo_mats = {}
    for c in configs:
        key = b.cfg_str(c)
        Gg = b.mask_gate(G, thr_by_q[float(c["q"])])
        res = b._run_judge(sh_v, c, Gg, allow=sh["M_BOTH"], tag=f"pbo {key}")
        mo = b.monthly_series(res.eq, sh["hidx_dt"], d0, b.VAL_END_TS)
        mo_mats[key] = mo
    idx0 = next(iter(mo_mats.values())).index
    for mo in mo_mats.values():
        if not mo.index.equals(idx0):
            idx0 = idx0.union(mo.index)
    M = np.zeros((len(configs), len(idx0)), dtype=np.float64)
    for j, c in enumerate(configs):
        M[j, :] = mo_mats[b.cfg_str(c)].reindex(idx0).fillna(0.0).to_numpy(dtype=float)
    pbo = a1._pbo_cscv(M, s_groups=b.N_PBO_S, valid_worst=b.PBO_VALID_WORST,
                       cfg_packs=np.asarray([b.cfg_pack(c) for c in configs],
                                            dtype=np.float64))
    return float(pbo["pbo"])


def by_year_map(mo: pd.Series) -> dict:
    return b.by_year_dict(mo)


# ---------------------------------------------------------------------------
# ворота C1
# ---------------------------------------------------------------------------


def evaluate_gates(e7: dict, variants: dict) -> dict:
    """Ворота C1 из reduced-книг: best5m = max-mean(T10, C15) против E7."""
    cand = {lab: v for lab, v in variants.items() if lab in ("T10", "C15")}
    best_lab = max(cand, key=lambda k: (cand[k]["book"]["mean_pct"]
                                        if cand[k]["book"]["mean_pct"] is not None else -np.inf))
    best = cand[best_lab]
    bm = best["book"].get("mean_pct")
    em = e7["book"].get("mean_pct")
    if bm is None or em is None:
        delta_ci_lb = None
    else:
        delta = best["mo"].reindex(e7["mo"].index).to_numpy(dtype=float) \
            - e7["mo"].reindex(best["mo"].index).to_numpy(dtype=float)
        ci_delta = a1.ci_bootstrap(pd.Series(delta), B=B_BOOT, seed=CI_SEED, q=0.05)
        delta_ci_lb = ci_delta["lb"]
    e7_cost = e7["book"].get("cost_drag_pct")
    best_cost = best["book"].get("cost_drag_pct")
    cost_ok = (best_cost is not None and e7_cost is not None
               and best_cost <= min(GATE_COST, e7_cost + GATE_COST_DELTA))
    gates = {
        "best5m_variant": best_lab,
        "gate_mean_best5m_gt_e7": bool(bm is not None and em is not None and bm > em),
        "mean_best5m": round(bm, 6) if bm is not None else None,
        "mean_e7": round(em, 6) if em is not None else None,
        "gate_delta_ci_lb_gt_0": bool(delta_ci_lb is not None and delta_ci_lb > 0),
        "delta_ci_lb": round(delta_ci_lb, 4) if delta_ci_lb is not None else None,
        "delta_ci_note": "парный месяц-блок bootstrap B=2000 seed=20261228 q=0.05",
        "gate_pbo_le_02": bool(best["pbo"] is not None and best["pbo"] <= GATE_PBO),
        "pbo_best5m": best.get("pbo"),
        "gate_placebo_p_le_005": bool(best["mbp"]["p_value"] is not None
                                      and best["mbp"]["p_value"] <= GATE_PLACEBO_P),
        "placebo_p_best5m": best["mbp"]["p_value"],
        "placebo_n": int(best["mbp"]["n_perm"]),
        "gate_cost_ok": cost_ok,
        "cost_best5m": best_cost,
        "cost_e7": e7_cost,
        "gate_n_trades_ge_100": bool(best["n_trades"] >= GATE_TRADES),
        "n_trades_best5m": int(best["n_trades"]),
        "n_trades_e7": int(e7["n_trades"]),
        "n_missed_best5m": int(best["n_missed"]),
        "n_attempts_best5m": int(best["n_attempts"]),
    }
    gates["gate_pass"] = bool(all(v for k, v in gates.items() if k.startswith("gate_")))
    return gates


# ---------------------------------------------------------------------------
# прогоны и канон
# ---------------------------------------------------------------------------


def run_full_battery(score_path, n_workers: int, placebo_n: int) -> dict:
    """Full frozen-батарея (E7; parity-якорь + канонический deploy-конфиг)."""
    b._shared.cache_clear()
    rep = b.run_experiment(score_path=str(score_path), n_workers=n_workers,
                           use_pool=True, placebo_n=placebo_n)
    rep["payload_sha256"] = b.a1._payload_sha(rep)
    return {
        "payload_sha256": rep["payload_sha256"],
        "deployment": b.a1._py(rep["deployment"]),
        "book": b.a1._py(rep["canon"]["book"]),
        "ci": b.a1._py(rep["canon"]["ci"]),
        "vbo_vtype": rep.get("verdict"),
        "n_test_read": int(rep["splits"]["n_test_read"]),
    }


def prepare_shared(score_path=None, fixture=None):
    b._init_worker(str(score_path) if score_path else None, fixture)
    b._shared.cache_clear()
    return b._shared()


def run_all_variants_with_eps(sh, G, ep_e7, ep_t10, ep_c15, *,
                              cfg_dep=None, c15stats=None):
    """Reduced-книги E7/T10/C15 + PBO (общая логика real/smoke)."""
    if cfg_dep is None:
        cfg_dep = b._cfg(5, Q_DEP)
    G = np.asarray(G, dtype=np.float64)
    thr0 = b.gate_threshold(sh, G, Q_DEP)
    Gdep = b.mask_gate(G, thr0)
    thr_by_q = {float(q): b.gate_threshold(sh, G, float(q)) for q in b.Q_GRID}
    d0 = pd.Timestamp(np.asarray(sh["hidx_dt"]).min())
    eps = {"E7": ep_e7, "T10": ep_t10, "C15": ep_c15}
    variants = {}
    for lab, ep in eps.items():
        r = reduced_book(sh, cfg_dep, Gdep, ep, tag=f"c1 {lab}")
        r["pbo"] = variant_pbo(sh, G, thr_by_q, ep, d0)
        variants[lab] = r
    meta = {"thr0": round(float(thr0), 6), "cfg_dep": {k: cfg_dep[k] for k in cfg_dep},
            "c15": c15stats if c15stats is not None else {}}
    return variants, meta


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(DEF_OUT))
    ap.add_argument("--smoke", action="store_true",
                    help="проводочный прогон на 2019-фикстуре батареи (синтетический скор)")
    ap.add_argument("--compare", default=None,
                    help="stem канона: RERUN байт-в-байт (payload)")
    ap.add_argument("--placebo-n", type=int, default=PLACEBO_N)
    ap.add_argument("--n-workers", type=int, default=8)
    a = ap.parse_args(argv)
    if a.placebo_n < 100:
        raise SystemExit("--placebo-n < 100 нарушает гейт placebo_n >= 100")
    out = ROOT / pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    if a.smoke:
        fx = dict(d0="2019-01-02", d1="2019-12-20", train_end="2019-06-30",
                  first_val_day="2019-07-01", val_end="2025-04-23",
                  warmup=10, seed=b.FIXTURE_SEED)
        sh = prepare_shared(None, fx)
        G = sh["G"]
        # проводочные ep: E7 (срез канона) + ×1.0005 + детерминированное 50% подмножество
        ep_e7 = sh["ep"]
        ep_t10 = {k: float(v * 1.0005) for k, v in ep_e7.items()}
        rng = np.random.default_rng(20261228)
        keys = sorted(ep_e7)
        kk = np.arange(len(keys))
        pick = set(map(int, rng.choice(kk, size=max(1, int(len(keys) * 0.5)),
                                       replace=False).tolist()))
        ep_c15 = {keys[i]: ep_e7[keys[i]] for i in pick}
        variants, meta = run_all_variants_with_eps(sh, G, ep_e7, ep_t10, ep_c15)
        e7_battery = None
        parity_gate, parity_d = True, 0.0
    else:
        if not SCORE.exists():
            raise SystemExit(f"--score отсутствует: {SCORE}")
        sh = prepare_shared(SCORE, None)
        G = np.asarray(sh["G"], dtype=np.float64)
        if (sh["n"], sh["m"]) != (20087, 153):
            raise AssertionError(f"панель {sh['n'], sh['m']} != (20087, 153)")
        n_test_days = int((np.asarray(sh["hidx_dt"]) > sh["val_end"]).sum())
        if n_test_days != 0:
            raise AssertionError(f"n_test_days={n_test_days} != 0 (test читать запрещено)")
        # 5m-карты на канонной слот-сетке
        grid = full_slot_grid()
        t5 = build_5m_tables(grid, CANDLES_ROOT, VAL_END_TS)
        ep_t10 = t10_entry_map(t5)
        ep_c15, c15stats = c15_entry_map(sh, G, t5)
        # full frozen-батарея E7: parity-якорь + канонический deploy-конфиг
        e7_battery = run_full_battery(SCORE, a.n_workers, a.placebo_n)
        cfg_dep = b._cfg(int(e7_battery["deployment"]["k"]),
                         float(e7_battery["deployment"]["q"]))
        variants, meta = run_all_variants_with_eps(sh, G, sh["ep"], ep_t10, ep_c15,
                                                   cfg_dep=cfg_dep, c15stats=c15stats)
    # итоги: parity, ворота, отчёт
    e7 = variants["E7"]
    gates = evaluate_gates(e7, variants)

    if e7_battery is not None:
        parity_d = float(e7["book"]["mean_pct"] - e7_battery["book"]["mean_pct"])
        parity_gate = abs(parity_d) <= PARITY_MAX_DMEAN
        parity = {"parity_d_mean": round(parity_d, 6), "parity_gate": bool(parity_gate),
                  "e7_reduced_mean": e7["book"]["mean_pct"],
                  "e7_battery_mean": e7_battery["book"]["mean_pct"],
                  "e7_battery_ci_lb": e7_battery["ci"].get("lb"),
                  "n_test_read": int(e7_battery["n_test_read"])}
        if not parity_gate:
            raise SystemExit(f"parity-gate FAIL: |Δ mean| {abs(parity_d):.4f} > 0.01 — "
                             "харнесс инъекции ep не воспроизводит батарею; канон не пишется")
    else:
        parity = {"smoke": True, "parity_gate": True}

    report = {
        "experiment": "surge-c1-5m-timing-20261228",
        "pre_reg_ticket": "T-20261228-110/C1 (AMEND-C1)",
        "kind": "C1 5m-тайминг входа при часовом решении (очередь дальних, L3)",
        "score": None if a.smoke else str(SCORE.relative_to(ROOT)),
        "smoke": bool(a.smoke),
        "meta": meta,
        "variants": {lab: {"book": r["book"], "ci": r["ci"], "mbp": r["mbp"],
                           "pbo": r["pbo"], "by_year": by_year_map(r["mo"]),
                           "n_trades": r["n_trades"], "n_attempts": r["n_attempts"],
                           "n_missed": r["n_missed"]}
                     for lab, r in variants.items()},
        "parity": parity,
        "c1_gates": gates,
        "gate_pass": bool(gates["gate_pass"]),
        "elapsed_s": round(time.time() - t0, 1),
    }
    report["payload_sha256"] = payload_sha(report)

    # ---- RERUN-сравнение (канон==RERUN) -----------------------------------------
    if a.compare:
        base = ROOT / pathlib.Path(a.compare)
        base_p = json.loads(base.with_suffix(".payload.json").read_text(encoding="utf-8"))
        if payload_sha(base_p) != report["payload_sha256"]:
            raise AssertionError(f"payload mismatch: {payload_sha(base_p)[:16]} "
                                 f"{report['payload_sha256'][:16]} (канон==RERUN)")
        report["rerun"] = {"base": str(base), "payload_matches": True}

    out.with_suffix(".json").write_text(json.dumps(report, ensure_ascii=False, indent=1),
                                        encoding="utf-8")
    out.with_suffix(".payload.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    md = [
        "# surge-c1-5m-timing-20261228 — C1 5m-тайминг входа (T-20261228-110/C1)",
        "",
        f"payload `{report['payload_sha256'][:8]}` · smoke {bool(a.smoke)} · "
        f"cfg_dep {meta.get('cfg_dep')} · gate_pass **{gates['gate_pass']}**",
        "",
        f"- `{json.dumps(gates, ensure_ascii=False)}`",
        f"- parity `{json.dumps(parity, ensure_ascii=False)}`",
        "",
        "## Варианты (книги reduced, судья v5 frozen, только ep различается)",
        f"- `{json.dumps({k: {'book': v['book'], 'ci_lb': v['ci']['lb'], 'mbp_p': v['mbp']['p_value'], 'pbo': v['pbo'], 'n': v['n_trades']} for k, v in variants.items()}, ensure_ascii=False)}`",
        "",
        f"## Канон==RERUN: `{json.dumps(report.get('rerun'), ensure_ascii=False)}`",
        "",
        "> test не читается (ADR-0044). Судья v5 frozen; меняется только ep входа. "
        "C1 = малый кирпич очереди дальних: ворота по AMEND-C1.",
    ]
    out.with_suffix(".md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps({"payload_sha256": report["payload_sha256"], "gate_pass": gates["gate_pass"],
                      "c1_gates": gates, "parity": parity,
                      "variants": {k: {"mean": v["book"]["mean_pct"], "pbo": v["pbo"],
                                       "n": v["n_trades"]} for k, v in variants.items()},
                      "rerun": report.get("rerun"), "elapsed_s": report["elapsed_s"]},
                     ensure_ascii=False, default=str))
    print("wrote", out.with_suffix(".json"), out.with_suffix(".payload.json"),
          out.with_suffix(".md"))
    return 0


def full_slot_grid():
    """Слот-сетка (secid, day, hour) канонной hourly-панели (как .tmp/hg_hourly_300)."""
    return pd.read_parquet(ROOT / ".tmp" / "hg_hourly_300.parquet",
                           columns=["secid", "day", "hour"])


def run_all_variants_with_eps(sh, G, ep_e7, ep_t10, ep_c15, *,
                              cfg_dep=None, t5=None, c15stats=None):
    """Reduced-книги E7/T10/C15 + PBO (общая логика real/smoke)."""
    if cfg_dep is None:
        cfg_dep = b._cfg(5, Q_DEP)
    G = np.asarray(G, dtype=np.float64)
    thr0 = b.gate_threshold(sh, G, Q_DEP)
    Gdep = b.mask_gate(G, thr0)
    thr_by_q = {float(q): b.gate_threshold(sh, G, float(q)) for q in b.Q_GRID}
    d0 = pd.Timestamp(np.asarray(sh["hidx_dt"]).min())
    eps = {"E7": ep_e7, "T10": ep_t10, "C15": ep_c15}
    variants = {}
    for lab, ep in eps.items():
        r = reduced_book(sh, cfg_dep, Gdep, ep, tag=f"c1 {lab}")
        r["pbo"] = variant_pbo(sh, G, thr_by_q, ep, d0)
        variants[lab] = r
    meta = {"thr0": round(float(thr0), 6), "cfg_dep": {k: cfg_dep[k] for k in cfg_dep},
            "c15": c15stats if c15stats is not None else {}}
    return variants, meta


if __name__ == "__main__":
    raise SystemExit(main())
