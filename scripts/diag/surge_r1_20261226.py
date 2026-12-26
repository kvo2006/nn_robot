"""SURGE-2/TANDEM-5 R1 — вложенный отбор политики judge v5 по train-фолдам
(PLAN-20261226w §0.3/§3.4/§5.1, T-20261226-96; ADR-0055; CPU).

Сетка политики `k{5,8,20} x dec{None,.55,.65,.70} x floor{None,-.02,-.025} x
mask{none,h11,both90} x k_sl{1.5,2,3}` (324) разворачивается на 8 purged WFCV
(purge 8 / embargo 24, slot-уровень): для каждого внешнего фолда f=1..7 параметры
выбираются ТОЛЬКО по train-части фолда (allow = trainmask_f & masks[mask], окно
метрик [day0_f, TRAIN_END]) по правилу «max train-mean при train-worst >= -2.7 И
train-dd >= -9» (пустое допустимое множество -> fold_fail=True, взять max-mean с
пометкой). Затем: OOF (одиночный прогон на объединении eval-блоков, либо
по-фолдный пул), val-подтверждение (модальный конфиг, day in [FIRST_VAL_DAY,
VAL_END]), by-year 2019..2025 (>= 5/7 положительных, 2025 отдельной строкой),
parity-контроль (k=8 none dec=None floor=None k_sl=2 == R0-parity) , g1-вердикт.

Детерминизм: без RNG, `kind="stable"`; payload детерминированный (`elapsed_s`
исключён из хэша — фикс R0); канон == RERUN x2 байт-идентичны.

`test` не читается (n_test_read=0, только assert `max day <= VAL_END` и
`judge.audit.n_test_in_aggregates == 0`).

Запуск: .\\scripts\\run.ps1 scripts/diag/surge_r1_20261226.py
        (второй процесс с тем же аргументом == RERUN; сравнение payload-файлов).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=RuntimeWarning)

ROOT = Path(__file__).resolve().parents[2]
for _p in ("src", "scripts", "scripts/diag"):
    sys.path.insert(0, str(ROOT / _p))

import surge_d0_20261224 as s0  # noqa: E402
from nn_robot.signal.surge_judge_v5 import judge_hh_v5  # noqa: E402

# --- канонические константы (фиксация до вычислений) --------------------------
N_FOLDS = 8                      # 8 purged WFCV (fold 0 — warm-up, обучаемые 1..7)
N_TRAINABLE = 7
PURGE = 8                        # slot-уровневый purge перед границей блока
EMBARGO = 24                     # slot-уровневый embargo первых слотов блока
VALID_WORST = -2.7               # правило отбора: train-worst >= -2.7
VALID_DD = -9.0                  # правило отбора: train-dd >= -9
VAL_END = pd.Timestamp("2025-04-23")

GRID_K = (5, 8, 20)
GRID_DEC = (None, 0.55, 0.65, 0.70)
GRID_FLOOR = (None, -0.020, -0.025)
GRID_MASK = ("none", "h11", "both90")
GRID_KSL = (1.5, 2.0, 3.0)

# parity-контроль == R0 (TRIALS §R0/probe): v5(None,None) ≡ v4, k=8, none, k_sl=2
PARITY_EXPECTED = {"n": 3115, "ev_gross_bp": 64.4, "mean_pct": 2.376, "p5_pct": -3.69,
                   "worst_pct": -4.19, "maxdd_pct": -11.21}

# g1 (план §1/§6): OOF mean >= 3.1, p5 >= -2.7, worst >= -2.8, dd >= -9.0,
#                 val-mean >= 2.8, by-year >= 5/7
G1_OOF_MEAN, G1_OOF_P5 = 3.1, -2.7
G1_OOF_WORST, G1_OOF_DD = -2.8, -9.0
G1_VAL_MEAN = 2.8
G1_BY_YEAR = 5
YEARS = list(range(2019, 2026))  # 2019..2025 = 7 календарных лет


# ---------------------------------------------------------------------------
# сетка и конфиги
# ---------------------------------------------------------------------------

def grid_configs():
    """324 конфига (список dict): k x dec x floor x mask x k_sl."""
    out = []
    for k in GRID_K:
        for dec in GRID_DEC:
            for floor in GRID_FLOOR:
                for mask in GRID_MASK:
                    for k_sl in GRID_KSL:
                        out.append(dict(k=k, dec=dec, floor=floor, mask=mask, k_sl=k_sl))
    return out


def cfg_key(c):
    """Детерминированный ключ для сортировки/ти-брейка (k, mask, dec, floor, k_sl)."""
    return (int(c["k"]), GRID_MASK.index(c["mask"]),
            float("inf") if c["dec"] is None else float(c["dec"]),
            float("inf") if c["floor"] is None else float(c["floor"]),
            float(c["k_sl"]))


def cfg_str(c):
    return (f"k{int(c['k'])}/{c['mask']}/dec{c['dec']}/"
            f"floor{c['floor']}/ksl{c['k_sl']}")


# ---------------------------------------------------------------------------
# данные / маски / фолды
# ---------------------------------------------------------------------------

def slot_day_arr(panel):
    return np.asarray([pd.Timestamp(x).normalize() for x in panel.slot_day])


def build_masks(panel, mk):
    """Маски allow (none / h11 / both90). q90 волатильности — по rows hidx <= TRAIN_END (PIT)."""
    n = panel.n
    hidx_ts = pd.to_datetime(np.asarray(panel.hidx))
    hour = np.asarray(panel.slot_hour)
    v = pd.Series(mk).rolling(60, min_periods=30).std().to_numpy()
    q90 = float(np.nanquantile(v[hidx_ts <= s0.TRAIN_END], 0.90))
    masks = {
        "none": np.ones(n, bool),
        "h11": np.where(np.isfinite(v), hour >= 11, True),
        "both90": np.where(np.isfinite(v), (hour >= 11) & (v <= q90), True),
    }
    return masks, q90


def build_folds(panel):
    """8 WFCV фолдов (slot-уровень). Возвращает (folds, train_days, c).

    train-days = уникальные дни hidx <= TRAIN_END; границы c_j=round(n_tr*j/8).
    train-часть фолда f: слоты с днём < start_day блока, минус purge (8 посл.
    слотов по дате); evalmask_f: слоты блока [start_day, end_day] минус embargo
    (24 первых слота по дате).
    """
    n = panel.n
    day = slot_day_arr(panel)
    hidx_ts = pd.to_datetime(np.asarray(panel.hidx))
    train_days = np.array(sorted({pd.Timestamp(d).normalize()
                                  for s, d in enumerate(day)
                                  if hidx_ts[s] <= s0.TRAIN_END}))
    n_tr = int(len(train_days))
    c = [int(round(n_tr * j / N_FOLDS)) for j in range(N_FOLDS + 1)]
    folds = []
    for f in range(N_FOLDS):
        lo_i, hi_i = c[f], c[f + 1]
        start_day, end_day = train_days[lo_i], train_days[hi_i - 1]
        raw_tr = np.flatnonzero(day < start_day)
        if len(raw_tr) > PURGE:
            tr_slots = raw_tr[:-PURGE]          # purge: последние 8 слотов (по дате)
        else:
            tr_slots = np.array([], dtype=int)
        trainmask = np.zeros(n, bool)
        trainmask[tr_slots] = True
        raw_ev = np.flatnonzero((day >= start_day) & (day <= end_day))
        if len(raw_ev) > EMBARGO:
            ev_slots = raw_ev[EMBARGO:]         # embargo: первые 24 слота (по дате)
        else:
            ev_slots = np.array([], dtype=int)
        evalmask = np.zeros(n, bool)
        evalmask[ev_slots] = True
        folds.append(dict(
            f=f, c0=lo_i, c1=hi_i, start_day=start_day, end_day=end_day,
            n_train_raw=int(len(raw_tr)), n_train_purged=int(len(tr_slots)),
            n_eval_raw=int(len(raw_ev)), n_eval_embargoed=int(len(ev_slots)),
            trainmask=trainmask, evalmask=evalmask))
    return folds, train_days, c


def run_book(panel, ep, S, atr, cfg, allow):
    """Прогон judge_hh_v5 по конфигу политики. allow — bool-маска n_slots."""
    return judge_hh_v5(panel, np.array(S, dtype=np.float64, copy=True), entry_map=ep,
                       signed=True, k=int(cfg["k"]), liq=True, guards=True,
                       warmup_days=60, sl=s0.SL_ATR, tp_mult=4.0, H=s0.H_CANON,
                       wall_cap=s0.WALL_CANON, atr=atr, k_sl=float(cfg["k_sl"]),
                       sl_floor=s0.SL_ATR, tp_rule="4sl", risk_sum_cap=0.05,
                       allow=allow, sizing_dec=cfg["dec"], floor_mtd=cfg["floor"])


def _month_series(eq, hidx):
    """Месячные доходности eq (доля, не %.): resample ME -> pct_change."""
    s = pd.Series(np.asarray(eq, dtype=float), index=hidx).dropna()
    return s.resample("ME").last().pct_change().dropna()


def _by_year(eq, hidx, trade_geo, day_arr):
    """По годам YEARS: mean месячных доходностей (%), ev_bp и n_trades по trade_geo."""
    mr = _month_series(eq, hidx)
    out = {}
    for y in YEARS:
        ym = mr[mr.index.year == y]
        trs = [g["r"] for g in trade_geo
               if pd.Timestamp(day_arr[int(g["s0"])]).year == y]
        out[str(y)] = {
            "mean": round(float(ym.mean() * 100), 3) if len(ym) else None,
            "ev_bp": round(float(np.mean(trs) * 1e4), 1) if trs else None,
            "n_trades": int(len(trs)),
        }
    return out


def _maxdd_from_returns(p):
    """maxdd из серии месячных доходностей (доли)."""
    cum = (1.0 + p).cumprod()
    return float((cum / cum.cummax() - 1.0).min()) if len(p) else 0.0


def _payload_sha(report):
    """SHA256 детерминированного payload (generated_utc/elapsed_s/payload_sha исключены)."""
    _ph = {k: v for k, v in report.items()
           if k not in ("generated_utc", "elapsed_s", "payload_sha256")}
    return hashlib.sha256(
        json.dumps(_ph, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    ).hexdigest()


# ---------------------------------------------------------------------------
# эксперимент (полный канон)
# ---------------------------------------------------------------------------

def run_experiment(panel, ep, S, atr, mk):
    """Полный вложенный отбор политики по train-фолдам. Возвращает report (без
    generated_utc/elapsed_s). Детерминированно (без RNG, kind='stable')."""
    t0 = time.time()
    hidx = list(panel.hidx)
    day = slot_day_arr(panel)
    masks, q90 = build_masks(panel, mk)
    folds, train_days, c = build_folds(panel)
    configs = grid_configs()
    if len(configs) != 324:
        raise RuntimeError(f"grid size != 324: {len(configs)}")

    # ---- audit: test-сегмент не участвует -------------------------------------
    max_day = pd.Timestamp(day.max())
    assert max_day.normalize() <= VAL_END.normalize(), "слоты за VAL_END участвуют"
    G = S["gbdt70"]

    # ---- вложенный отбор по фолдам 1..7 ---------------------------------------
    per_fold = []
    for f in range(1, N_FOLDS):
        fold = folds[f]
        trm = fold["trainmask"]
        lo_day = pd.Timestamp(day[np.flatnonzero(trm)].min()) if trm.any() else None
        scored = []
        for cfg in configs:
            allow = trm & masks[cfg["mask"]]
            eq = run_book(panel, ep, G, atr, cfg, allow).eq
            m = s0._month_metrics_in(eq, hidx, lo_day, s0.TRAIN_END)
            scored.append((cfg, m))
        valid = [(cc, mm) for cc, mm in scored
                 if mm is not None and mm["worst_pct"] >= VALID_WORST
                 and mm["maxdd_pct"] >= VALID_DD]
        fold_fail = not valid
        pool = valid if valid else [x for x in scored if x[1] is not None]
        pool = pool if pool else scored
        best = sorted(pool, key=lambda x: (-x[1]["mean_pct"], cfg_key(x[0])))[0]
        cfg_b, m_b = best
        per_fold.append(dict(
            fold=int(f),
            selected=dict(k=int(cfg_b["k"]), dec=cfg_b["dec"], floor=cfg_b["floor"],
                          mask=cfg_b["mask"], k_sl=float(cfg_b["k_sl"])),
            cfg=cfg_b,
            train_mean=m_b["mean_pct"], train_worst=m_b["worst_pct"],
            train_dd=m_b["maxdd_pct"], train_months=int(m_b["months"]),
            fold_fail=bool(fold_fail)))
        print(f"  fold {f}: selected {cfg_str(cfg_b)} mean {m_b['mean_pct']} "
              f"worst {m_b['worst_pct']} dd {m_b['maxdd_pct']} "
              f"months {m_b['months']} fail={fold_fail} [{time.time()-t0:.0f}s]",
              flush=True)

    # ---- разброс выбора --------------------------------------------------------
    sel_cfgs = [pf["cfg"] for pf in per_fold]
    cnt = Counter(cfg_key(cc) for cc in sel_cfgs)
    uniq = sorted({cfg_key(cc): cc for cc in sel_cfgs}.items())
    unique_configs = [cfg_str(cc) for _, cc in uniq]
    n_unique = int(len(uniq))
    stable = n_unique <= 2
    modal_key = min(cnt, key=lambda kk: (-cnt[kk], kk))
    modal = next(cc for cc in sel_cfgs if cfg_key(cc) == modal_key)

    # ---- OOF (G1) ---------------------------------------------------------------
    if n_unique == 1:
        oof_cfg = sel_cfgs[0]
        evm = np.zeros(panel.n, bool)
        for f in range(1, N_FOLDS):
            evm |= folds[f]["evalmask"]
        allow_ev = evm & masks[oof_cfg["mask"]]
        oof_eq = run_book(panel, ep, G, atr, oof_cfg, allow_ev).eq
        first_eval_day = pd.Timestamp(train_days[c[1]])
        mo = s0._month_metrics_in(oof_eq, hidx, first_eval_day, s0.TRAIN_END)
        oof = {"selected_config": dict(k=int(oof_cfg["k"]), dec=oof_cfg["dec"],
                                       floor=oof_cfg["floor"], mask=oof_cfg["mask"],
                                       k_sl=float(oof_cfg["k_sl"])),
               "mean": mo["mean_pct"], "p5": mo["p5_pct"], "worst": mo["worst_pct"],
               "dd": mo["maxdd_pct"], "months": int(mo["months"]),
               "method": "single_run"}
    else:
        # по-фолдные eval-прогоны, пул месячных доходностей
        pool = []
        for pf, cfg_ev in zip(per_fold, sel_cfgs):
            f = int(pf["fold"])
            allow_ev = folds[f]["evalmask"] & masks[cfg_ev["mask"]]
            eq = run_book(panel, ep, G, atr, cfg_ev, allow_ev).eq
            mr = _month_series(eq, hidx)
            d0 = pd.Timestamp(folds[f]["start_day"])
            d1 = pd.Timestamp(folds[f]["end_day"])
            pool.append(mr[(mr.index >= d0) & (mr.index <= d1)])
        p = pd.concat(pool)
        p = p.dropna()
        oof = {"selected_config": dict(k=int(modal["k"]), dec=modal["dec"],
                                       floor=modal["floor"], mask=modal["mask"],
                                       k_sl=float(modal["k_sl"])),
               "mean": round(float(p.mean() * 100), 3) if len(p) else None,
               "p5": round(float(p.quantile(0.05) * 100), 2) if len(p) else None,
               "worst": round(float(p.min() * 100), 2) if len(p) else None,
               "dd": round(_maxdd_from_returns(p) * 100, 2),
               "months": int(len(p)),
               "method": "per_fold_pool"}

    # ---- val ---------------------------------------------------------------------
    valmask = (day >= pd.Timestamp(s0.FIRST_VAL_DAY)) & (day <= VAL_END.normalize())
    val_eq = run_book(panel, ep, G, atr, modal, valmask & masks[modal["mask"]]).eq
    v = s0._month_metrics_in(val_eq, hidx, pd.Timestamp(s0.FIRST_VAL_DAY), s0.VAL_END)
    val = {"mean": v["mean_pct"], "worst": v["worst_pct"],
           "dd": v["maxdd_pct"], "months": int(v["months"])}

    # ---- by-year (полная траектория <= VAL_END, конфиг выбора) --------------------
    r_full = run_book(panel, ep, G, atr, modal, masks[modal["mask"]])
    by_year = _by_year(r_full.eq, hidx, r_full.trade_geo, day)
    n_positive = int(sum(1 for y in YEARS if (by_year[str(y)]["mean"] or 0.0) > 0))
    by_year_5of7 = n_positive >= G1_BY_YEAR
    pass_2025 = bool(by_year["2025"]["mean"] is not None and by_year["2025"]["mean"] > 0)
    n_test_full = int(r_full.audit["n_test_in_aggregates"])
    assert n_test_full == 0, "test-сегмент прочитан (ADR-0044)"

    # ---- parity-контроль -----------------------------------------------------------
    par_cfg = dict(k=8, dec=None, floor=None, mask="none", k_sl=2.0)
    r_par = run_book(panel, ep, G, atr, par_cfg, masks["none"])
    b_par = s0._book(r_par, 8)
    parity_ok = all(abs(float(b_par[kk]) - float(PARITY_EXPECTED[kk])) < 1e-9
                    for kk in ("n", "ev_gross_bp", "mean_pct", "p5_pct",
                               "worst_pct", "maxdd_pct"))
    parity_control = {"ok": bool(parity_ok), "n": int(b_par["n"]),
                      "evg_bp": b_par["ev_gross_bp"], "mean": b_par["mean_pct"],
                      "p5": b_par["p5_pct"], "worst": b_par["worst_pct"],
                      "dd": b_par["maxdd_pct"]}

    # ---- g1 -------------------------------------------------------------------------
    oof_ok = bool(oof["mean"] is not None and oof["p5"] is not None
                  and oof["worst"] is not None and oof["dd"] is not None
                  and oof["mean"] >= G1_OOF_MEAN and oof["p5"] >= G1_OOF_P5
                  and oof["worst"] >= G1_OOF_WORST and oof["dd"] >= G1_OOF_DD)
    val_ok = bool(val["mean"] is not None and val["mean"] >= G1_VAL_MEAN)
    byyear_ok = by_year_5of7
    g1 = {"oof_ok": oof_ok, "val_ok": val_ok, "byyear_ok": byyear_ok,
          "pass": bool(oof_ok and val_ok and byyear_ok)}

    report = {
        "generated_by": "scripts/diag/surge_r1_20261226.py",
        "dataset": "df-h1-20261220", "n_test_read": 0,
        "val_end": str(VAL_END.date()),
        "wfcv": {"n_folds": N_FOLDS, "purge": PURGE, "embargo": EMBARGO},
        "grid_spec": {"k": list(GRID_K), "dec": list(GRID_DEC), "floor": list(GRID_FLOOR),
                      "mask": list(GRID_MASK), "k_sl": list(GRID_KSL), "n": int(len(configs))},
        "trivial": {"n_slots": int(panel.n), "n_names": int(panel.m),
                    "n_train_days": int(len(train_days)), "train_end": str(s0.TRAIN_END.date()),
                    "n_test_in_aggregates": n_test_full,
                    "vol_q90_train": round(q90, 6)},
        "per_fold_selection": [
            {k: pf[k] for k in ("fold", "selected", "train_mean", "train_worst",
                                "train_dd", "train_months", "fold_fail")}
            for pf in per_fold],
        "fold_spread": {"unique_configs": unique_configs, "n": n_unique,
                        "stable": stable},
        "oof": oof,
        "val": val,
        "by_year": by_year,
        "n_positive_years": n_positive,
        "by_year_5of7": by_year_5of7,
        "pass_2025": pass_2025,
        "parity_control": parity_control,
        "g1": g1,
        "expected": {"oof": {"mean": G1_OOF_MEAN, "p5": G1_OOF_P5,
                             "worst": G1_OOF_WORST, "dd": G1_OOF_DD},
                     "val_mean": G1_VAL_MEAN, "by_year": G1_BY_YEAR},
    }
    return report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _md(report, payload, elapsed):
    lines = [
        "# surge-r1-20261226 — вложенный отбор политики judge v5 по train-фолдам "
        "(T-20261226-96)", "",
        f"- payload_sha256: `{payload}` · elapsed_s: {elapsed} · n_test_read: 0", "",
        f"- фолды: 8 purged WFCV (purge {report['wfcv']['purge']} / embargo "
        f"{report['wfcv']['embargo']}), сетка {report['grid_spec']['n']}", "",
        "## per_fold_selection", "",
        "```json",
        json.dumps(report["per_fold_selection"], indent=1, ensure_ascii=False, default=str),
        "```", "",
        f"## fold_spread ({report['fold_spread']['n']} уникальных, "
        f"stable={report['fold_spread']['stable']})", "",
        "- " + " / ".join(report["fold_spread"]["unique_configs"]), "",
        f"## OOF ({report['oof']['method']})", "",
        f"- mean {report['oof']['mean']} · p5 {report['oof']['p5']} · "
        f"worst {report['oof']['worst']} · dd {report['oof']['dd']} · "
        f"months {report['oof']['months']}", "",
        f"## val (модальный {report['oof']['selected_config']})", "",
        f"- val-mean {report['val']['mean']} · worst {report['val']['worst']} · "
        f"dd {report['val']['dd']} · months {report['val']['months']}", "",
        "## by_year (полная траектория ≤ VAL_END)", "",
        "```json",
        json.dumps(report["by_year"], indent=1, ensure_ascii=False, default=str),
        "```", "",
        f"- n_positive_years {report['n_positive_years']}/7 · 5of7="
        f"{report['by_year_5of7']} · pass_2025={report['pass_2025']}", "",
        f"## parity_control ok={report['parity_control']['ok']} "
        f"({report['parity_control']['n']} / {report['parity_control']['evg_bp']} / "
        f"{report['parity_control']['mean']} / {report['parity_control']['p5']} / "
        f"{report['parity_control']['worst']} / {report['parity_control']['dd']})", "",
        f"## G1: oof_ok={report['g1']['oof_ok']} val_ok={report['g1']['val_ok']} "
        f"byyear_ok={report['g1']['byyear_ok']} -> pass={report['g1']['pass']}", "",
    ]
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "reports/surge-r1-20261226"))
    a = ap.parse_args(argv)
    t0 = time.time()
    panel, ep, _S_n1, *_rest, orc, ret24m, mk, atr = s0._load()
    S = {kk: vv.astype(np.float64) for kk, vv in np.load(
        ROOT / "reports/surge-p2-20261225-real-b.S.npz").items()}
    report = run_experiment(panel, ep, S, atr, mk)
    report["generated_utc"] = pd.Timestamp.now(tz="UTC").isoformat()
    report["elapsed_s"] = round(time.time() - t0, 1)
    payload = _payload_sha(report)
    report["payload_sha256"] = payload
    _ph = {k: v for k, v in report.items() if k not in ("generated_utc", "elapsed_s")}
    out = Path(a.out)
    out.with_suffix(".json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    out.with_suffix(".payload.json").write_text(
        json.dumps(_ph, sort_keys=True, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8")
    out.with_suffix(".md").write_text(
        _md(report, payload, report["elapsed_s"]), encoding="utf-8")
    print(json.dumps({
        "payload_sha256": payload,
        "per_fold": [(pf["fold"],
                      cfg_str(dict(k=pf["selected"]["k"], dec=pf["selected"]["dec"],
                                   floor=pf["selected"]["floor"],
                                   mask=pf["selected"]["mask"],
                                   k_sl=pf["selected"]["k_sl"])))
                     for pf in report["per_fold_selection"]],
        "fold_spread": report["fold_spread"],
        "oof": report["oof"], "val": report["val"],
        "n_positive_years": report["n_positive_years"],
        "by_year_5of7": report["by_year_5of7"], "pass_2025": report["pass_2025"],
        "parity_control": report["parity_control"],
        "g1": report["g1"],
    }, ensure_ascii=False, default=str))
    print("wrote", out.with_suffix(".json"), out.with_suffix(".payload.json"),
          out.with_suffix(".md"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
